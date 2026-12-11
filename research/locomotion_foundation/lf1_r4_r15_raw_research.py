"""Held R4 research using already executed R15 N4 raw evidence.
Historical observations only: never bounds for a candidate controller.
No JAX, MuJoCo, native dispatch, optimizer or artifact restoration.
"""
import json,math,os,sys,zipfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path,PurePosixPath
from .lf1_r3_archive import regular,safe_path,stream,sha,need
from .lf1_r4_candidate import model_arrays

PRODUCER_SHA='b175d8b0a7425f09eeb187c709274c97f4ccd2e9700ad49f04af03b69c5b73e6'
ARCHIVE_SHA='9b27715fe59fc2f01dc70f71e4db8bcaaf90b0bd28ecff39f97c8f0efdfb4774'
ARCHIVE_BYTES=503361785
SOURCE='3142156d640a2e7060b66e7e32ad94c920dacfb9'
CONTRACT_SHA='db248e2f2f03a5c57556ab954b890ba31d0216424ab226b2151f4539e594ff9a'
OUT='m463_runs/lf0_integrated_native_r15'
NAMES=('model.json','N4_initial.leaf','N4_rollout.json','N4_behavior.leaf')
CAP=268435456
SNAPCAP=1073741824

@contextmanager
def source_reader(root,archive=None):
    """Read only exact R15 bytes from retained files or the accepted ZIP."""
    if archive is None:
        def get(name,cap):
            path=safe_path(root,OUT+'/'+name)
            with regular(path) as (f,st):
                need(0<st.st_size<=cap,'R15 file cap '+name)
                raw=f.read(cap+1)
                need(len(raw)==st.st_size,'R15 file length '+name)
                return raw
        yield get
    else:
        path=Path(archive).absolute()
        need(not path.is_symlink(),'R15 archive symlink')
        with regular(path) as (f,st):
            need(st.st_size==ARCHIVE_BYTES and stream(f,ARCHIVE_BYTES)==(ARCHIVE_BYTES,ARCHIVE_SHA),'R15 exact archive')
            f.seek(0)
            with zipfile.ZipFile(f) as z:
                infos=z.infolist();names=[i.filename for i in infos]
                need(len(names)==len(set(names)),'R15 duplicate archive name')
                hits=[n for n in names if PurePosixPath(n).name=='producer.json']
                need(len(hits)==1,'R15 archive producer inventory')
                prefix=PurePosixPath(hits[0]).parent
                def get(name,cap):
                    key=(prefix/name).as_posix();info=z.getinfo(key)
                    need(not info.is_dir() and 0<info.file_size<=cap,'R15 archive member cap '+name)
                    raw=z.read(info);need(len(raw)==info.file_size,'R15 archive member length')
                    return raw
                yield get

def f32_json(np,x,shape):
    a=np.asarray(x)
    need(a.shape==shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),'R15 raw numeric shape')
    v=a.astype(np.float32)
    need(np.isfinite(v).all() and np.array_equal(a.astype(np.float64),v.astype(np.float64)),'R15 raw FP32 identity')
    return v

def observations(np,q,v):
    """Outward-rounded enclosing values of observed exact rational increments."""
    need(q.shape==v.shape==(11,29) and q.dtype==v.dtype==np.float32
         and np.isfinite(q).all() and np.isfinite(v).all(),'R15 raw state trace')
    dl=np.empty((10,29),np.float64);dh=dl.copy();el=dl.copy();eh=dl.copy()
    f=lambda x:Fraction.from_float(float(x))
    dt=f(.002)
    for k,i in np.ndindex(dl.shape):
        dv=f(v[k+1,i])-f(v[k,i])
        e=f(q[k+1,i])-f(q[k,i])-dt*f(v[k+1,i])
        for val,lo,hi in ((dv,dl,dh),(e,el,eh)):
            x=float(val);fx=f(x)
            lo[k,i]=math.nextafter(x,-math.inf) if fx>val else x
            hi[k,i]=math.nextafter(x,math.inf) if fx<val else x
    return dl,dh,el,eh

def state_pair(np,ex,prior_q,prior_v):
    """Bind first solver sample to current state; last sample to terminal view."""
    trace=ex['lf0_substeps']['trace'];end=ex['lf0_physical']
    q=np.concatenate((f32_json(np,trace['qpos'],(10,29)),f32_json(np,end['qpos'],(29,))[None]))
    v=np.concatenate((f32_json(np,trace['qvel'],(10,29)),f32_json(np,end['qvel'],(29,))[None]))
    need(np.array_equal(q[0],prior_q) and np.array_equal(v[0],prior_v),'R15 initial/substep state lineage')
    sq=f32_json(np,ex['lf0_successor_qpos'],(36,))[7:]
    sv=f32_json(np,ex['lf0_successor_qvel'],(35,))[6:]
    need(type(ex['lf0_closed']) is bool,'R15 boundary type')
    if not ex['lf0_closed']:
        need(np.array_equal(q[-1],sq) and np.array_equal(v[-1],sv),'R15 live endpoint lineage')
    return q,v,sq,sv

def analyze(root,archive=None):
    import numpy as np
    from .fullstate import decode_leaf_packet
    from .qualification_reader import replay_substeps,replay_physical_sample,replay_target
    from .lf1_p1 import exact_limits
    root=Path(root).resolve()
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'R4 offline only')
    raw=safe_path(root,'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes()
    need(sha(raw)==CONTRACT_SHA,'R15 frozen contract');limits=json.loads(raw)['limits'];exact_limits(limits)
    with source_reader(root,archive) as get:
        prod=get('producer.json',CAP);need(sha(prod)==PRODUCER_SHA,'R15 producer exact digest')
        p=json.loads(prod)
        need(p['optimizer_updates']==p['committed_training_transitions']==0,'R15 zero SGD')
        def artifact(name):
            need(name in NAMES,'R15 artifact allowlist')
            receipt=p['artifacts'][name]
            cap=SNAPCAP if name=='N4_initial.leaf' else CAP
            need(type(receipt['bytes']) is int and 0<receipt['bytes']<=cap,'R15 artifact receipt cap')
            raw=get(name,receipt['bytes'])
            need(dict(bytes=len(raw),sha256=sha(raw))==receipt,'R15 artifact identity '+name)
            return raw
        model=json.loads(artifact('model.json'));_,gain,j,_,force,_,_=model_arrays(np,model)
        _,initial=decode_leaf_packet(np,artifact('N4_initial.leaf'))
        def leaf(suffix):
            a=[v for k,v in initial.items() if k.startswith("['environment']") and k.endswith(suffix)]
            need(len(a)==1,'R15 initial leaf '+suffix);return a[0]
        q0=leaf('.data.qpos');v0=leaf('.data.qvel');obs0=leaf(".obs['state']")
        need(q0.shape==(16,36) and v0.shape==(16,35) and obs0.shape==(16,103)
             and q0.dtype==v0.dtype==obs0.dtype==np.float32,'R15 initial shape')
        del initial
        _,behavior=decode_leaf_packet(np,artifact('N4_behavior.leaf'))
        rows=json.loads(artifact('N4_rollout.json'))
        need(type(rows) is list and len(rows)==512,'R15 raw coverage')
        counts={k:np.zeros(29,np.int64) for k in ('initial_outside','endpoint_outside','new_crossings','hidden_substep','analytic_force_demand_excess')}
        lower=[np.full((10,29),np.inf),np.full((10,29),np.inf)]
        upper=[np.full((10,29),-np.inf),np.full((10,29),-np.inf)]
        peak=0.;reset=0;prior_q=prior_v=None
        for n,row in enumerate(rows):
            lane,t=divmod(n,32)
            need((row['lane'],row['index'])==(lane,t),'R15 row order')
            ex=row['extras'];sub=ex['lf0_substeps'];trace=sub['trace']
            replay_substeps(sub)
            if t==0:
                prior_q=q0[lane,7:];prior_v=v0[lane,6:];episode=0;tick=0
                need(np.array_equal(f32_json(np,row['observation']['state'],(103,)),obs0[lane]),'R15 initial observation')
            need((ex['lf0_episode'],ex['lf0_tick'])==(episode,tick),'R15 lifecycle')
            for key,value,shape in (('obs',row['observation']['state'],(103,)),('raw',row['policy_extras']['raw_action'],(29,)),('action',row['action'],(29,)),('delivered',row['policy_extras']['log_prob'],())):
                need(np.array_equal(behavior["['"+key+"']"][lane,t],f32_json(np,value,shape)),'R15 behavior lineage '+key)
            replay_target(np,row['action'],ex['lf0_target'],model,limits)
            target=ex['lf0_target']
            need(all(c==target for c in trace['ctrl']) and ex['lf0_physical']['ctrl']==target,'R15 constant target')
            for k in range(10):
                peak=max(peak,replay_physical_sample(np,{k0:x[k] for k0,x in trace.items()},model,limits))
            peak=max(peak,replay_physical_sample(np,ex['lf0_physical'],model,limits))
            q,v,prior_q,prior_v=state_pair(np,ex,prior_q,prior_v)
            closed=ex['lf0_closed'];episode+=int(closed);tick=0 if closed else (tick+1)%500
            need((ex['lf0_successor_episode'],ex['lf0_successor_tick'])==(episode,tick),'R15 successor lifecycle')
            reset+=int(closed)
            dl,dh,el,eh=observations(np,q,v)
            for k,a,b in ((0,dl,dh),(1,el,eh)):
                lower[k]=np.minimum(lower[k],a);upper[k]=np.maximum(upper[k],b)
            jf=j.astype(np.float32);outside=(q<jf[:,0])|(q>jf[:,1])
            counts['initial_outside']+=outside[0];counts['endpoint_outside']+=outside[-1]
            counts['new_crossings']+=(~outside[:-1]&outside[1:]).sum(axis=0)
            counts['hidden_substep']+=(~outside[0]&~outside[-1]&outside[1:-1].any(axis=0))
            demand=gain*(np.asarray(target,np.float64)-q[:-1].astype(np.float64))
            counts['analytic_force_demand_excess']+=((demand<force[:,0])|(demand>force[:,1])).sum(axis=0)
    return dict(schema='LF1_R4_R15_N4_RAW_RESEARCH_1',historical_source=SOURCE,producer_sha256=PRODUCER_SHA,
                historical_control_rows=512,solver_substeps=5120,joint_step_samples=148480,
                initial_resets=16,historical_fresh_resets=reset,force_reconstruction_max_abs=peak,
                counts_by_joint={k:v.tolist() for k,v in counts.items()},
                observed_dv_lower=lower[0].tolist(),observed_dv_upper=upper[0].tolist(),
                observed_defect_lower=lower[1].tolist(),observed_defect_upper=upper[1].tolist(),
                observation_only=True,raw_r2_reconstructed=False,per_substep_constraint_force_available=False,
                bounds_verified=False,reachability_certified=False,physical_safety_qualified=False,
                candidate_dynamics_verified=False,runtime_authorized=False,zero_native=True,zero_fit=True,zero_ppo_sgd=True)

if __name__=='__main__':
    need(len(sys.argv) in (2,3) and sys.argv[1]=='analyze','R15 raw research analyze [exact archive path]')
    print('LF1_R4_R15_RAW_REPORT '+json.dumps(analyze(Path(__file__).resolve().parents[2],sys.argv[2] if len(sys.argv)==3 else None),sort_keys=True,allow_nan=False),flush=True)
