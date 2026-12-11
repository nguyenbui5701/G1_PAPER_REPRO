"""Held numerical and physical research. No native or optimizer call path."""
import json,math,os
from pathlib import Path
from .lf1_r3_archive import R2Archive,SLOT,P,need,sha

def density_terms(np,raw,logits):
    z=np.asarray(raw,dtype=np.float64);x=np.asarray(logits,dtype=np.float64)
    need(x.shape[:-1]==z.shape[:-1] and x.shape[-1]==2*z.shape[-1] and np.isfinite(x).all() and np.isfinite(z).all(),'density schema')
    mu,s=np.split(x,2,axis=-1);sigma=np.logaddexp(0.,s)+.001
    terms=-.5*((z-mu)/sigma)**2-.5*math.log(2*math.pi)-np.log(sigma)-2*(math.log(2)-z-np.logaddexp(0.,-2*z))
    need(np.isfinite(terms).all(),'density nonfinite')
    return terms

def density_float32_screen(np,raw,logits):
    """NumPy FP32 arithmetic screen only; not a JAX/CUDA density witness."""
    z=np.asarray(raw,np.float32);x=np.asarray(logits,np.float32)
    need(x.shape[:-1]==z.shape[:-1] and x.shape[-1]==2*z.shape[-1] and np.isfinite(x).all() and np.isfinite(z).all(),'FP32 density schema')
    mu,s=np.split(x,2,axis=-1);sigma=np.logaddexp(np.float32(0),s)+np.float32(.001)
    residual=(z-mu)/sigma
    terms=-np.float32(.5)*residual*residual-np.float32(.5)*np.log(np.float32(2*np.pi))-np.log(sigma)-np.float32(2)*(np.log(np.float32(2))-z-np.logaddexp(np.float32(0),-np.float32(2)*z))
    result=terms.sum(axis=-1,dtype=np.float32)
    need(result.dtype==np.float32 and np.isfinite(result).all(),'FP32 density nonfinite')
    return result


def projection_screen(np,target,lower,upper):
    """Held FP32 representability screen; no installed mapping or safety claim."""
    target,lo,hi=(np.asarray(a,np.float64) for a in (target,lower,upper))
    need(target.ndim==2 and target.shape==lo.shape==hi.shape and all(np.isfinite(a).all() for a in (target,lo,hi)),'projection schema')
    with np.errstate(over='raise',invalid='raise'):
        l=lo.astype(np.float32);h=hi.astype(np.float32)
        l=np.where(l.astype(np.float64)<lo,np.nextafter(l,np.float32(np.inf)),l)
        h=np.where(h.astype(np.float64)>hi,np.nextafter(h,np.float32(-np.inf)),h)
        exact=lo<=hi
        representable=exact&(l<=h)&np.isfinite(l)&np.isfinite(h)
        target32=np.minimum(np.maximum(target.astype(np.float32),l),h)
    p=target32.astype(np.float64)
    need(np.all(~representable|((p>=lo)&(p<=hi))),'projection outside analytic envelope')
    delta=np.where(representable,np.abs(p-target),0.)
    ideal=np.minimum(np.maximum(target,lo),hi)
    ideal_delta=np.where(exact,np.abs(ideal-target),0.)
    return dict(exact_infeasible=(~exact).sum(axis=0),fp32_infeasible=(exact&~representable).sum(axis=0),
                changed=(representable&(p!=target)).sum(axis=0),representable=representable.sum(axis=0),
                abs_delta_sum=delta.sum(axis=0),abs_delta_max=delta.max(axis=0,initial=0.),
                ideal_delta_sum=ideal_delta.sum(axis=0),ideal_delta_max=ideal_delta.max(axis=0,initial=0.))


def actor_candidate(np,weights,obs,*,round_layers):
    """Same parameters/formulas, float64 accumulation. Optional float32
    materialization after normalization, affine and Swish. Counterfactual only.
    """
    need(type(round_layers) is bool,'round mode')
    cast=lambda a:a.astype(np.float32).astype(np.float64) if round_layers else a
    mean=np.asarray(weights["['normalizer'].mean['state']"],np.float64)
    std=np.asarray(weights["['normalizer'].std['state']"],np.float64)
    need(mean.shape==std.shape==(103,) and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std>0),'normalizer')
    x=cast((np.asarray(obs,np.float64)-mean)/std)
    for i,(n,k) in enumerate(zip((103,512,256,64),(512,256,64,58))):
        prefix="['params'].policy['params']['hidden_%d']"%i
        w=np.asarray(weights[prefix+"['kernel']"],np.float64);b=np.asarray(weights[prefix+"['bias']"],np.float64)
        need(w.shape==(n,k) and b.shape==(k,),'actor shape')
        x=cast(x@w+b)
        if i!=3:x=cast(x*np.exp(-np.logaddexp(0.,-x)))
    need(np.isfinite(x).all(),'actor nonfinite')
    return x

def envelope(np,model,q,v,target):
    """Instantaneous position-actuator envelope + directional kinematic
    screen. Not a dynamic safety proof or installed action mapping.
    """
    q,v,target=(np.asarray(x,np.float64) for x in (q,v,target))
    need(q.shape==v.shape==target.shape and q.shape[-1]==29 and all(np.isfinite(x).all() for x in (q,v,target)),'state shape')
    rows=model['rows'];neutral=np.asarray(model['neutral'][7:],np.float64)
    need(len(rows)==29 and neutral.shape==(29,),'model shape')
    gain=np.asarray([r['gain'][0] for r in rows],np.float64)
    need(np.all(gain>0) and all(r['gear']==[1.,0.,0.,0.,0.,0.] and r['gain'][1:]==[0.]*9 and r['bias']==[0.,-r['gain'][0]]+[0.]*8 for r in rows),'unsupported transmission')
    j=np.asarray([r['joint_range'] for r in rows],np.float64)
    c=np.asarray([r['control_range'] for r in rows],np.float64)
    f=np.asarray([r['joint_force_range'] for r in rows],np.float64)
    for i,r in enumerate(rows):
        if r['actuator_force_limited']:
            f[i,0]=max(f[i,0],r['actuator_force_range'][0]);f[i,1]=min(f[i,1],r['actuator_force_range'][1])
    need(all(np.isfinite(a).all() and np.all(a[:,0]<=a[:,1]) for a in (j,c,f)),'invalid bounds')
    lo=np.maximum(np.maximum(c[:,0],j[:,0]),neutral-.5);hi=np.minimum(np.minimum(c[:,1],j[:,1]),neutral+.5)
    lo=np.maximum(lo,q+f[:,0]/gain);hi=np.minimum(hi,q+f[:,1]/gain)
    dt=10*float(model['timestep']);need(dt==.02,'control timestep')
    predicted=q+dt*v
    hi=np.where((q>=j[:,1])|(predicted>=j[:,1]),np.minimum(hi,q),hi)
    lo=np.where((q<=j[:,0])|(predicted<=j[:,0]),np.maximum(lo,q),lo)
    feasible=lo<=hi
    proposal=np.where(feasible,np.minimum(np.maximum(target,lo),hi),np.nan)
    return dict(feasible=feasible,proposal=proposal,lower=lo,upper=hi,position_excess=(q<j[:,0])|(q>j[:,1]),
                outward_risk=(predicted<j[:,0])|(predicted>j[:,1]),
                force_excess=(gain*(target-q)<f[:,0])|(gain*(target-q)>f[:,1]))

def analyze(root):
    """Archive-backed independent compact replay and held counterfactuals."""
    import numpy as np
    from .lf1_p1 import read_pre_sgd,packet_decode,exact_limits
    from .fullstate import decode_leaf_packet
    from .lf1_rollout_supervisor import model_check,r1_reference
    from .lf1_p1_transaction import gradient_warning_attribution
    from . import native_qualification as nq
    root=Path(root).resolve()
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    exact_limits(c['limits']);r1_reference(root)
    with R2Archive(root) as a:
        verified=a.verify()
        model_doc=json.loads(a.get('slot/model.json'))
        model=model_doc['model'];model_check(root,model,model_doc['identity'])
        raw=a.get(P+'manifest.json');m=json.loads(raw)
        receipt=dict(bytes=len(raw),sha256=sha(raw))
        path=root/SLOT/'candidate/rollout'
        report=read_pre_sgd(np,path,receipt,model,c['limits'],archive=a)
        original=json.loads(a.get(P+'report.json'))
        need(report==original,'archive independent report drift')
        need(report['behavior']['invalid_flat_ids']==[65606] and report['pre_sgd_measurements_pass'] is False,'original STOP mismatch')
        def packet(name):return packet_decode(np,a.get(P+name,m['artifacts'][name]),m['artifacts'][name])
        _,weights=decode_leaf_packet(np,a.get(P+'weights.leaf',m['artifacts']['weights.leaf']))
        b=packet('behavior.leaf');l=packet('logits.leaf')
        raw_action=b['raw'].reshape(-1,29);obs=b['obs'].reshape(-1,103);native=b['delivered'].reshape(-1)
        actual=l['delivered'].reshape(-1,58)
        peaks={'float64_actor':0.,'rounded_layers_vs_float64':0.,'stored_logits_density':0.}
        violations=0;fp32_screen_violations=0;fp32_screen_max=0.;fp32_density_delta_max=0.;row=None
        for i in range(0,len(obs),8192):
            sl=slice(i,i+8192)
            ref=actor_candidate(np,weights,obs[sl],round_layers=False)
            alt=actor_candidate(np,weights,obs[sl],round_layers=True)
            r=density_terms(np,raw_action[sl],ref).sum(axis=-1)
            h=density_terms(np,raw_action[sl],alt).sum(axis=-1)
            d=density_terms(np,raw_action[sl],actual[sl]).sum(axis=-1)
            for k,x in (('float64_actor',abs(r-native[sl])),('rounded_layers_vs_float64',abs(h-r)),('stored_logits_density',abs(d-native[sl]))):
                peaks[k]=max(peaks[k],float(x.max()))
            violations+=int(np.count_nonzero(abs(h-r)>c['limits']['logprob_abs']))
            fp32=density_float32_screen(np,raw_action[sl],alt).astype(np.float64)
            fp32_screen_max=max(fp32_screen_max,float(abs(fp32-r).max()))
            fp32_density_delta_max=max(fp32_density_delta_max,float(abs(fp32-h).max()))
            fp32_screen_violations+=int(np.count_nonzero(abs(fp32-r)>c['limits']['logprob_abs']))
            if i<=65606<i+8192:
                j=65606-i;row=dict(native=float(native[65606]),ref=float(r[j]),density=float(d[j]),rounded_candidate=float(h[j]),numpy_fp32_density_candidate=float(fp32[j]),actor_delta=float(r[j]-d[j]),density_delta=float(d[j]-native[65606]))
        need(row is not None and abs(row['actor_delta']-(-.00011801076892936635))<1e-10,'failed row diagnostic identity')
        del weights,b,l,raw_action,obs,native,actual
        previous=None;counts={k:[0]*29 for k in ('position_excess','outward_risk','force_excess','infeasible','target_changed')}
        compared=0;projection={}
        for t in range(32):
            p=packet('tick_%02d.leaf'%t)
            if previous is not None:
                q,v,closed=previous;keep=~closed
                result=envelope(np,model,q[keep],v[keep],p['lf0_target'][keep])
                compared+=int(keep.sum())
                screen=projection_screen(np,p['lf0_target'][keep],result['lower'],result['upper'])
                for k,x in screen.items():
                    projection[k]=x if k not in projection else (np.maximum(projection[k],x) if k.endswith('_max') else projection[k]+x)
                flags={k:result[k] for k in ('position_excess','outward_risk','force_excess')}
                flags['infeasible']=~result['feasible']
                flags['target_changed']=result['feasible']&(result['proposal']!=p['lf0_target'][keep])
                for k,x in flags.items():counts[k]=[int(a+b) for a,b in zip(counts[k],x.sum(axis=0))]
            previous=(p['endpoint_qpos'],p['endpoint_qvel'],p['lf0_closed'])
        need(compared>0 and np.all(projection['representable']+projection['exact_infeasible']+projection['fp32_infeasible']==compared),'projection conservation')
        projection={k:x.tolist() for k,x in projection.items()}
        warning=gradient_warning_attribution(a.get('slot/monitor/worker.log'))
        return dict(schema='LF1_R3_HELD_RESEARCH_1',archive=verified,
                    original_pre_sgd_pass=False,independent_compact_report_match=True,
                    numerical=dict(peaks=peaks,failed_row=row,rounded_candidate_violations=violations,rows=262144,
                                   numpy_fp32_screen=dict(max_vs_float64=fp32_screen_max,max_density_delta=fp32_density_delta_max,
                                                          violations=fp32_screen_violations,native_equivalent=False),
                                   actual_candidate_behavior_verified=False),
                    counterfactual=dict(compared_adjacent_nonreset_rows=compared,counts_by_joint=counts,
                        joints=[r['name'] for r in model['rows']],fp32_projection_by_joint=projection,dynamics_guarantee=False,action_mapping_approved=False),
                    warnings=warning,physical_measurement_validity=True,physical_safety_qualified=False,
                    scientific_acceptance=False,numerical_approved=False,production_admission=False,
                    runtime_authorized=False,zero_native=True,zero_backward=True,zero_sgd=True)

def preflight(root):
    """Fresh CPU metadata/seed verification, no synthetic or native AD."""
    from . import native_qualification as nq
    from .lf1_seed_scope import verify_lf1_seeds
    from .source_inventory import host_bootstrap_identity,inventory
    from .lf1_rollout_supervisor import r1_reference
    import sys
    root=Path(root).resolve()
    need(not host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)['reasons'],'R3 CPU bootstrap')
    need(not inventory()['reasons'],'R3 dependency inventory')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    r1_reference(root)
    with R2Archive(root) as a:
        verified=a.verify();extra=a.seed_metadata()
        seed=verify_lf1_seeds(root,c,extra=extra)
    print('LF1_R3_ARCHIVE_VERIFIED '+json.dumps(verified,sort_keys=True),flush=True)
    print('LF1_R3_SEED_VERIFIED '+json.dumps(seed,sort_keys=True,allow_nan=False),flush=True)

def static(root):
    # R15 includes actual CPU reverse-mode AD on synthetic fixtures.
    # The current explicit ZERO BACKWARD authority excludes this execution.
    raise ValueError('R3 integrated 332 suite HELD: separate CPU synthetic AD approval required')

if __name__=='__main__':
    import sys
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and 'LF0_NATIVE_ROLE' not in os.environ,'R3 CPU only')
    root=Path(__file__).resolve().parents[2]
    if sys.argv[1:]==['preflight']:preflight(root)
    elif sys.argv[1:]==['static']:static(root)
    elif sys.argv[1:]==['analyze']:print('LF1_R3_REPORT '+json.dumps(analyze(root),sort_keys=True,allow_nan=False),flush=True)
    else:raise SystemExit('R3 held: preflight/analyze only')
