"""R6B.4 held mixed-lane diagnostic primitives; no entrypoint or dispatch.

Not a production adapter. Numeric treatment and native authorization remain
separate. No change to 8192-lane ABI, optimizer, reward, or scheduler.
"""
import numpy as np
from .core import lane_plan

N=128
TICKS=608
MAX_TRANSITIONS=2*N*TICKS
PARENT_SHA='1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'

def require(ok,label):
    if not bool(ok):
        raise ValueError('CAP1_R6B4_'+label)

def online_identity():
    p=lane_plan()
    ids=tuple(p['online'])
    role=np.asarray([i in p['learning'] for i in ids],dtype=np.bool_)
    require(len(ids)==len(set(ids))==N and all(p['split'][i]=='train' for i in ids)
            and np.array_equal(role,np.arange(N)>=64),'LANES')
    return ids,role

def attach_online(xp,state,ids):
    """Use only the existing fixed 128 train lanes on a separate reset path."""
    expected,role=online_identity()
    require(tuple(ids)==expected and state.done.shape==(N,)
            and np.all(np.asarray(state.done)==0)
            and np.all(np.asarray(state.info['steps'])==0)
            and state.info['steps'].shape==(N,)
            and not any(k.startswith('cap1_') for k in state.info),'RESET')
    info=dict(state.info,cap1_lane=xp.asarray(ids,dtype=xp.int32),
        cap1_learning=xp.asarray(role,dtype=xp.bool_),
        cap1_epoch=xp.ones(N,dtype=xp.int32),
        cap1_tiers=xp.ones((N,6),dtype=xp.int32),
        cap1_tier=xp.zeros(N,dtype=xp.int32),
        cap1_episode=xp.full(N,-1,dtype=xp.int32),
        cap1_bad=xp.zeros(N,dtype=xp.bool_),
        cap1_checked=xp.zeros(N,dtype=xp.int32))
    return state.replace(info=info)

def bind_pair(jax,network,params,distribution,ppo_networks,layout,*,band):
    """Held callsite for exact original and transported inference factories.

    Caller must first admit actual typed M30 and native model/DR layout.
    This helper does not itself establish either. No fit or environment step.
    """
    import jax.numpy as jp
    from .feasible_distribution import calibrate,bind_held
    c=calibrate(*layout,band=band)
    new=bind_held(network,distribution,ppo_networks,jp,c)
    old_policy=ppo_networks.make_inference_fn(network)(params,deterministic=False)
    new_policy=ppo_networks.make_inference_fn(new)(params,deterministic=False)
    old_mode=ppo_networks.make_inference_fn(network)(params,deterministic=True)
    new_mode=ppo_networks.make_inference_fn(new)(params,deterministic=True)
    return network,new,old_policy,new_policy,old_mode,new_mode,c

def same_state_witness(jax,pair,params,obs,key,layout):
    """Exact same-state witness; not evidence for divergent trajectories."""
    import jax.numpy as jp
    old,new,old_policy,new_policy,old_mode,new_mode,c=pair
    od=old.parametric_action_distribution; nd=new.parametric_action_distribution
    logits=old.policy_network.apply(*params,obs)
    logits_new=new.policy_network.apply(*params,obs)
    a,x=old_policy(obs,key); b,y=new_policy(obs,key)
    dm,_=old_mode(obs,key); dn,_=new_mode(obs,key)
    def same(u,v):
        return (u.shape==v.shape and u.dtype==v.dtype
                and bool(jp.all(jp.isfinite(u)&jp.isfinite(v)&(u==v)&(jp.signbit(u)==jp.signbit(v)))))
    require(logits.shape==(N,58) and a.shape==b.shape==dm.shape==dn.shape==(N,29)
            and a.dtype==b.dtype==jp.float32,'INFERENCE_SHAPE')
    require(same(logits,logits_new) and same(x['raw_action'],y['raw_action'])
            and same(a,od.postprocess(x['raw_action'])) and same(b,nd.postprocess(y['raw_action']))
            and same(x['log_prob'],od.log_prob(logits,x['raw_action']))
            and same(y['log_prob'],nd.log_prob(logits_new,y['raw_action']))
            and same(dm,od.mode(logits)) and same(dn,nd.mode(logits_new)),'INFERENCE')
    q,s,limits,limited=map(jp.asarray,layout)
    requested=q+s*b
    effective=jp.where(limited!=0,jp.clip(q+s*a,limits[:,0],limits[:,1]),q+s*a)
    require(jp.all(jp.where(limited!=0,(requested>=limits[:,0])&(requested<=limits[:,1]),True)),
            'SAME_STATE_SUPPORT')
    return dict(calibration_sha256=c.digest,max_effective_target_delta_rad=float(jp.max(jp.abs(requested-effective))),
                same_state_only=True)

BOOL_FIELDS=('boundary','assigned','nominal','event','repeat','terminal','timeout','changed',
             'joint','ctrl','force','foot','eligible')
INT_FIELDS=('episode','age','motion','direction','phase','attain','close_reason')
FLOAT_FIELDS=('dose','linear_error','yaw_error')

def _validate_trace(trace):
    """Independent compact-reader input contract, time major, all rows required.

    LC attain/close_reason must come from exact admitted replay, not producer
    success booleans. This function is not a native-provenance admission.
    """
    require(set(trace)==set(BOOL_FIELDS+INT_FIELDS+FLOAT_FIELDS),'TRACE_FIELDS')
    for k in BOOL_FIELDS+INT_FIELDS+FLOAT_FIELDS:
        a=trace[k]
        require(isinstance(a,np.ndarray) and a.shape==(TICKS,N),'TRACE_SHAPE_'+k)
        dtype=np.bool_ if k in BOOL_FIELDS else np.int32 if k in INT_FIELDS else np.float32
        require(a.dtype==dtype and np.isfinite(a).all(),'TRACE_DTYPE_'+k)
    x=trace
    b=x['boundary']; event=x['event']; done=x['terminal']|x['timeout']
    require(b[0].all() and np.array_equal(b[1:],done[:-1]) and not np.any(x['terminal']&x['timeout']),
            'TRACE_BOUNDARY')
    require(np.array_equal(x['episode'],np.cumsum(b,axis=0)-1)
            and np.all(x['age'][b]==0) and np.all(x['age'][1:][~b[1:]]==(x['age'][:-1]+1)[~b[1:]]),
            'TRACE_CHRONOLOGY')
    require(np.all((x['motion']>=0)&(x['motion']<6)) and np.array_equal(x['assigned'],b&~x['nominal'])
            and not np.any(x['repeat']&~event) and not np.any(x['repeat'][:,64:])
            and np.all(x['dose'][event]>0) and np.all(x['linear_error']>=0) and np.all(x['yaw_error']>=0),
            'TRACE_EVENT')
    require(np.all(((x['attain']&4)!=0)==(x['close_reason']==7)),'TRACE_COMPLETION')

def read_trace(trace):
    """Reconstruct actual event windows and first assigned episode outcomes.

    Counts are descriptive, not production mastery or independent D01-D04.
    Strict H10 requires event through event+10 inclusive; timeout, boundary
    or changed command censors. Safety and completion are separate counts.
    """
    _validate_trace(trace)
    x=trace
    unsafe=x['joint']|x['ctrl']|x['force']|x['foot']|x['terminal']
    other=x['joint']|x['force']|x['foot']|x['terminal']
    out=[]
    for lane in range(N):
        events=[]
        nominal_full=False
        if x['nominal'][0,lane]:
            nominal_full=not np.any((x['terminal']|x['timeout']|x['changed']|x['event'])[0:500,lane])
            nominal_full=nominal_full and not np.any(x['boundary'][1:500,lane])
        assigned=np.flatnonzero(x['assigned'][:,lane])
        first_status='UNASSIGNED'
        first_reached=False
        first_start=int(assigned[0]) if len(assigned) else -1
        if first_start>=0:
            first_status='NOT_REACHED'
        for t in np.flatnonzero(x['event'][:,lane]):
            t=int(t); ep=int(x['episode'][t,lane]); motion=int(x['motion'][t,lane])
            end=t+11
            full=end<=TICKS and np.all(x['episode'][t:end,lane]==ep) and not np.any(
                (x['timeout']|x['changed'])[t:end,lane])
            h10='SAFE' if full and not np.any(unsafe[t:end,lane]) else 'UNSAFE' if full else 'CENSORED'
            events.append(dict(tick=t,episode=ep,motion=motion,direction=int(x['direction'][t,lane]),
                phase=int(x['phase'][t,lane]),dose=float(x['dose'][t,lane]),repeat=bool(x['repeat'][t,lane]),h10=h10))
            if first_start<0 or ep!=int(x['episode'][first_start,lane]) or first_reached:
                continue
            first_reached=True;first_status='CENSORED'
            prechanged=np.any(x['changed'][first_start:t+1,lane]) or np.any(x['motion'][first_start:t+1,lane]!=motion)
            for u in range(t,min(t+101,TICKS)):
                if x['episode'][u,lane]!=ep:break
                if unsafe[u,lane]:
                    first_status='UNSAFE';break
                if prechanged or x['timeout'][u,lane] or x['changed'][u,lane] or x['motion'][u,lane]!=motion:break
                if u==t+1 and not x['eligible'][u,lane]:break
                if u>t and x['event'][u,lane]:break
                if u>t and x['eligible'][u,lane] and (x['attain'][u,lane]&4):
                    first_status='SUCCESS';break
                if u==t+100:first_status='INCOMPLETE'
        out.append(dict(lane=online_identity()[0][lane],learning=lane>=64,events=events,
            first_status=first_status,first_reached=first_reached,nominal_full=bool(nominal_full),
            initial_nominal=bool(x['nominal'][0,lane]),initial_motion=int(x['motion'][0,lane]),
            ctrl_rows=int(x['ctrl'][:,lane].sum()),other_unsafe_rows=int(other[:,lane].sum()),
            linear_rms=float(np.sqrt(np.mean(x['linear_error'][:500,lane].astype(np.float64)**2))) if nominal_full else None,
            yaw_rms=float(np.sqrt(np.mean(x['yaw_error'][:500,lane].astype(np.float64)**2))) if nominal_full else None))
    return dict(lanes=out,transitions=N*TICKS,qualification='DESCRIPTIVE_ONLY',
                native_provenance_verified=False,training_authorized=False)
