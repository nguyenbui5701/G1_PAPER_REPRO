"""Held R4 endpoint necessary-condition research on immutable R2 data.
No simulator, JAX, optimizer, candidate dynamics or runtime authority.
Endpoint hull is hindsight, not a causal or certified reachable envelope.
"""
import json,os
from pathlib import Path
from .lf1_r4_candidate import model_arrays,need
from .lf1_r3_archive import R2Archive,P,sha

FIELDS=('initial_outside','endpoint_outside','endpoint_new_outside',
        'both_endpoints_inside_substep_excess','force_span_empty',
        'static_force_intersection_empty','fp32_interval_empty',
        'historical_target_outside_endpoint_interval')

def endpoint_screen(np,model,q0,q1,target,substep_joint_count):
    """Necessary feasibility screen for the OLD observed endpoints only."""
    _,g,j,_,f,slo,shi=model_arrays(np,model)
    q0,q1,target,count=map(np.asarray,(q0,q1,target,substep_joint_count))
    need(q0.ndim==2 and q0.shape[1]==29 and q0.shape[0]>0
         and all(x.shape==q0.shape for x in (q1,target,count))
         and all(x.dtype==np.float32 and np.isfinite(x).all() for x in (q0,q1,target))
         and count.dtype.kind in 'iu' and np.all((count>=0)&(count<=10)),'R4 endpoint inputs')
    a,b,u=(x.astype(np.float64) for x in (q0,q1,target))
    xmin=np.minimum(a,b);xmax=np.maximum(a,b)
    flo=xmax+f[:,0]/g;fhi=xmin+f[:,1]/g
    lo=np.maximum(slo,flo);hi=np.minimum(shi,fhi)
    l=lo.astype(np.float32);h=hi.astype(np.float32)
    l=np.where(l.astype(np.float64)<lo,np.nextafter(l,np.float32(np.inf)),l)
    h=np.where(h.astype(np.float64)>hi,np.nextafter(h,np.float32(-np.inf)),h)
    first=(a<j[:,0])|(a>j[:,1]);last=(b<j[:,0])|(b>j[:,1])
    # Compact historical count uses historical FP32 joint bounds. Keep this
    # comparison separate from candidate FP64 model-bound screening.
    jf=j.astype(np.float32)
    first_native=(q0<jf[:,0])|(q0>jf[:,1]);last_native=(q1<jf[:,0])|(q1>jf[:,1])
    empty=lo>hi
    flags=dict(initial_outside=first,endpoint_outside=last,
               endpoint_new_outside=~first&last,
               both_endpoints_inside_substep_excess=~first_native&~last_native&(count>0),
               force_span_empty=flo>fhi,static_force_intersection_empty=empty,
               fp32_interval_empty=~empty&(l>h),
               historical_target_outside_endpoint_interval=~empty&((u<lo)|(u>hi)))
    return flags,np.maximum(lo-hi,0.),np.maximum(hi-lo,0.)

def analyze(root):
    """Replay every compact tick, then screen only known adjacent nonreset pairs."""
    import numpy as np
    from .lf1_r3_research import preflight
    from .lf1_p1 import packet_decode,read_tick,exact_limits
    from .lf1_rollout_supervisor import model_check
    from . import native_qualification as nq
    root=Path(root).resolve()
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'R4 offline CPU only')
    preflight(root)
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()));exact_limits(c['limits'])
    counts={k:np.zeros(29,np.int64) for k in FIELDS}
    any_rows={k:0 for k in FIELDS};pairs=excluded=0
    gap=np.zeros(29,np.float64);width_sum=np.zeros(29,np.float64)
    with R2Archive(root) as arc:
        verified=arc.verify()
        doc=json.loads(arc.get('slot/model.json'));model=doc['model'];model_check(root,model,doc['identity'])
        original=json.loads(arc.get(P+'report.json'))
        need(original['pre_sgd_measurements_pass'] is False and original['behavior']['invalid_flat_ids']==[65606]
             and original['rows']==262144 and len(original['physical'])==32,'R4 historical STOP')
        m=json.loads(arc.get(P+'manifest.json'))
        need(m['schema']=='LF1_P1_PRE_SGD_1' and m['lanes']==8192 and m['unroll']==32,'R4 archive shape')
        def packet(name):
            receipt=m['artifacts'][name]
            return packet_decode(np,arc.get(P+name,receipt),receipt)
        start=packet('start.leaf');end=packet('end.leaf')
        anchor=dict(start,known=np.ones(8192,dtype=bool));previous=None
        for t in range(32):
            p=packet('tick_%02d.leaf'%t)
            anchor,actual=read_tick(np,p,anchor,model['rows'],8192)
            need(actual==original['physical'][t] and actual['range_max_error']<=c['limits']['range_abs'],'R4 compact tick identity')
            if previous is not None:
                keep=~previous['lf0_closed']
                n=int(keep.sum());pairs+=n;excluded+=8192-n
                if n:
                    flags,gap_t,width=endpoint_screen(np,model,previous['endpoint_qpos'][keep],
                        p['endpoint_qpos'][keep],p['lf0_target'][keep],p['count_joint_excess'][keep])
                    for k,v in flags.items():
                        counts[k]+=v.sum(axis=0,dtype=np.int64);any_rows[k]+=int(v.any(axis=1).sum())
                    gap=np.maximum(gap,gap_t.max(axis=0));width_sum+=width.sum(axis=0)
            previous=p
        for k in ('tick','episode','command'):
            need(np.array_equal(anchor[k],end[k]),'R4 end anchor '+k)
        for k in ('kind','slot'):
            need(np.array_equal(anchor[k][anchor['known']],end[k][anchor['known']]),'R4 end assignment '+k)
        need(pairs==252906 and pairs+excluded==31*8192,'R4 adjacent pair coverage')
        need(all(np.all((v>=0)&(v<=pairs)) for v in counts.values()),'R4 diagnostic count bounds')
        need(np.all(counts['force_span_empty']<=counts['static_force_intersection_empty']),'R4 nested infeasibility')
    return dict(schema='LF1_R4_ENDPOINT_RESEARCH_1',archive_sha256=verified['archive_sha256'],
                original_r2_stop_preserved=True,compact_ticks_reconciled=32,compact_rows=262144,
                adjacent_nonreset_pairs=pairs,excluded_first_tick=8192,excluded_post_reset_pairs=excluded,
                joint_state_pairs=pairs*29,joints=[r['name'] for r in model['rows']],
                counts_by_joint={k:v.tolist() for k,v in counts.items()},
                counts_total={k:int(v.sum()) for k,v in counts.items()},rows_with_any=any_rows,
                max_endpoint_interval_gap_rad=gap.tolist(),mean_nonnegative_interval_width_rad=(width_sum/pairs).tolist(),
                hindsight_only=True,raw_substep_states_available=False,reachability_certified=False,
                candidate_dynamics_verified=False,action_mapping_approved=False,
                physical_safety_qualified=False,scientific_acceptance=False,production_admission=False,
                zero_native=True,zero_fit=True,zero_ppo_sgd=True,runtime_authorized=False)

if __name__=='__main__':
    import sys
    need(sys.argv[1:]==['analyze'],'R4 endpoint research analyze only')
    print('LF1_R4_ENDPOINT_REPORT '+json.dumps(analyze(Path(__file__).resolve().parents[2]),sort_keys=True,allow_nan=False),flush=True)
