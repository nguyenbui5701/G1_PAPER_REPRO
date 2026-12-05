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
             'joint','ctrl','force','foot','eligible','truncation')
INT_FIELDS=('episode','age','motion','actor_motion','assign_motion','direction','phase','attain','close_reason')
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
    b=x['boundary']; event=x['event']; done=x['terminal']|x['truncation']
    require(b[0].all() and np.array_equal(b[1:],done[:-1]) and not np.any(x['terminal']&x['truncation']),
            'TRACE_BOUNDARY')
    require(np.array_equal(x['episode'],np.cumsum(b,axis=0)-1)
            and np.all(x['age'][b]==0) and np.all(x['age'][1:][~b[1:]]==(x['age'][:-1]+1)[~b[1:]]),
            'TRACE_CHRONOLOGY')
    require(np.all((x['motion']>=0)&(x['motion']<6)) and np.array_equal(x['assigned'],b&~x['nominal'])
            and np.all((x['actor_motion']>=0)&(x['actor_motion']<6))
            and np.all(x['assign_motion'][x['assigned']]==x['motion'][x['assigned']])
            and np.array_equal(x['nominal'][1:][~b[1:]],x['nominal'][:-1][~b[1:]])
            and not np.any(event&x['nominal']) and not np.any(x['repeat']&~event) and not np.any(x['repeat'][:,64:])
            and np.all((x['attain']>=0)&(x['attain']<=7)) and np.all((x['close_reason']>=0)&(x['close_reason']<=8))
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
    changed=x['changed']|(x['motion']!=x['actor_motion'])
    out=[]; ids,_=online_identity()
    for lane in range(N):
        events=[]
        nominal_survived=bool(x['nominal'][0,lane] and not np.any((x['terminal']|x['truncation'])[:500,lane])
                              and not np.any(x['boundary'][1:500,lane]))
        nominal_full=nominal_survived and not np.any((x['timeout']|changed|x['event'])[:500,lane])
        nominal_full=nominal_full and np.all(x['motion'][:500,lane]==x['motion'][0,lane])
        assigned=np.flatnonzero(x['assigned'][:,lane])
        first_status='UNASSIGNED'
        first_reached=False;first_preterminal=False
        first_start=int(assigned[0]) if len(assigned) else -1
        if first_start>=0:
            first_status='NOT_REACHED'
        for t in np.flatnonzero(x['event'][:,lane]):
            t=int(t); ep=int(x['episode'][t,lane]); motion=int(x['motion'][t,lane])
            end=t+11
            full=end<=TICKS and np.all(x['episode'][t:end,lane]==ep) and not np.any(
                (x['timeout']|changed)[t:end,lane]) and np.all(x['motion'][t:end,lane]==motion)
            # A witnessed unsafe row before censoring cannot become unknown.
            # Stop at a changed episode/command; safety on the timeout/change
            # row takes precedence, as in the existing strict census.
            observed=[]
            for u in range(t,min(end,TICKS)):
                if x['episode'][u,lane]!=ep:break
                observed.append(u)
                if x['timeout'][u,lane] or changed[u,lane] or x['motion'][u,lane]!=motion:break
            seen_unsafe=bool(np.any(unsafe[observed,lane]))
            seen_other=bool(np.any(other[observed,lane]))
            h10='UNSAFE' if seen_unsafe else 'SAFE' if full else 'CENSORED'
            events.append(dict(tick=t,episode=ep,motion=motion,direction=int(x['direction'][t,lane]),
                phase=int(x['phase'][t,lane]),dose=float(x['dose'][t,lane]),repeat=bool(x['repeat'][t,lane]),h10=h10,
                full_h10=bool(full),other_unsafe_h10=True if seen_other else False if full else None))
            if first_start<0 or ep!=int(x['episode'][first_start,lane]) or first_reached:
                continue
            first_reached=True;first_status='CENSORED'
            prechanged=np.any(changed[first_start:t+1,lane]) or np.any(x['motion'][first_start:t+1,lane]!=motion)
            for u in range(t,min(t+101,TICKS)):
                if x['episode'][u,lane]!=ep:break
                if unsafe[u,lane]:
                    first_status='UNSAFE';break
                if prechanged or x['timeout'][u,lane] or changed[u,lane] or x['motion'][u,lane]!=motion:break
                if u==t+1 and not x['eligible'][u,lane]:break
                if u>t and x['event'][u,lane]:break
                if u>t and x['eligible'][u,lane] and (x['attain'][u,lane]&4):
                    first_status='SUCCESS';break
                if u==t+100:first_status='INCOMPLETE'
        if first_start>=0 and not first_reached:
            same_episode=x['episode'][:,lane]==x['episode'][first_start,lane]
            first_preterminal=bool(np.any(same_episode&x['terminal'][:,lane]))
        out.append(dict(lane=ids[lane],learning=lane>=64,events=events,
            first_status=first_status,first_reached=first_reached,first_preterminal=first_preterminal,nominal_full=bool(nominal_full),nominal_survived=nominal_survived,
            initial_nominal=bool(x['nominal'][0,lane]),initial_motion=int(x['motion'][0,lane]),
            ctrl_rows=int(x['ctrl'][:,lane].sum()),other_unsafe_rows=int(other[:,lane].sum()),
            linear_rms=float(np.sqrt(np.mean(x['linear_error'][:500,lane].astype(np.float64)**2))) if nominal_full else None,
            yaw_rms=float(np.sqrt(np.mean(x['yaw_error'][:500,lane].astype(np.float64)**2))) if nominal_full else None))
    return dict(lanes=out,transitions=N*TICKS,qualification='DESCRIPTIVE_ONLY',
                native_provenance_verified=False,training_authorized=False)

def native_layout(environment,dr):
    """Read-only actual host/DR calibration, reusing the existing RAC checks."""
    from types import SimpleNamespace
    from ..rac.integration import layout_from_model,check_dr_layout
    import mujoco
    require(mujoco.__version__=='3.2.7','MUJOCO')
    layout=layout_from_model(environment,environment._mj_model,
                             int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL))
    proxy=SimpleNamespace(mjx_model=environment.mjx_model,_rac_layout=layout)
    fields=check_dr_layout(proxy,dr._mjx_model_v,dr._in_axes)
    return layout,fields

LC_FAILURE_MAX_BYTES=4*1024**2


class LCRowReplayError(ValueError):
    def __init__(self,witness):
        super().__init__('CAP1_R6B4_LC_ROW_REPLAY')
        self.witness=witness


def lc_replay_diff(expected,observed):
    """Exact finite, dtype, shape and signed-zero witness; no tolerance."""
    require(set(expected)==set(observed),'LC_DIFF_KEYS')
    report={}
    for k in sorted(expected):
        a,b=np.asarray(expected[k]),np.asarray(observed[k])
        if a.shape!=b.shape or a.dtype!=b.dtype:
            report[k]=dict(expected_shape=list(a.shape),observed_shape=list(b.shape),
                expected_dtype=str(a.dtype),observed_dtype=str(b.dtype))
            continue
        eq=np.isfinite(a)&np.isfinite(b)&(a==b)
        if a.dtype.kind=='f':eq&=np.signbit(a)==np.signbit(b)
        if not np.all(eq):
            indices=np.argwhere(~eq)
            report[k]=dict(elements=int(len(indices)),first_index=indices[0].tolist(),
                nonfinite=int(np.count_nonzero(~np.isfinite(a)|~np.isfinite(b))))
    return report


def capture_lc_failure(path,*,tick,arm,old,w,source,expected,observed):
    """Persist the first actual failing batch, not a new simulator transition."""
    import os
    from pathlib import Path
    path=Path(path)
    witness=dict(tick=int(tick),arm=int(arm),fields=lc_replay_diff(expected,observed),
        training_authorized=False)
    groups=dict(old=old,witness=w,source=source,expected=expected,observed=observed)
    arrays={group+'__'+k:np.asarray(v) for group,values in groups.items() for k,v in values.items()}
    require(all(a.dtype.kind in 'biuf' for a in arrays.values()),'LC_FAILURE_DTYPE')
    require(sum(a.nbytes+1024 for a in arrays.values())<=LC_FAILURE_MAX_BYTES,'LC_FAILURE_BUDGET')
    with path.open('xb') as f:
        np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    require(path.stat().st_size<=LC_FAILURE_MAX_BYTES,'LC_FAILURE_SIZE')
    witness.update(bundle=path.name,bundle_sha256=file_digest(path),bundle_bytes=path.stat().st_size)
    return witness


def lc_variant_summary(candidate,actual,eager):
    """Classify a comparison, not an authorization or alternate acceptance."""
    fields=set(actual)-{'__bad_positive'}
    require(fields==set(candidate)-{'__bad_positive'}==set(eager)-{'__bad_positive'},'LC_VARIANT_KEYS')
    diff=lambda a,b:lc_replay_diff({k:a[k] for k in fields},{k:b[k] for k in fields})
    native_bad=np.asarray(actual['bad'])
    replay_bad=np.asarray(candidate['bad'])
    eager_bad=np.asarray(eager['bad'])
    return dict(native_difference=diff(candidate,actual),eager_difference=diff(candidate,eager),
        native_bad_nonzero=int(np.count_nonzero(native_bad)),
        replay_bad_nonzero=int(np.count_nonzero(replay_bad)),
        eager_bad_nonzero=int(np.count_nonzero(eager_bad)),
        acceptance_authorized=False)


def lc_failure_differential(jax,jp,transition,old,w,source,actual,eager):
    """Same captured inputs; no extra native step, no alternative PASS path."""
    from ..v3 import config as c
    def replay(o,v,s):
        nxt,out=transition(jp,o,v,s)
        return dict(nxt,**{k:out[k] for k in c.OUTPUT},
            __reward=out['delivered'],__bad_positive=out['bad']>0)
    result={}
    actual,eager=jax.device_get((actual,eager))
    for name,fn in (('jit_batch',lambda:jax.jit(replay)),
                    ('jit_vmap_scalar',lambda:jax.jit(jax.vmap(replay)))):
        try:
            candidate=jax.device_get(jax.block_until_ready(fn()(old,w,source)))
            result[name]=lc_variant_summary(candidate,actual,eager)
        except Exception as exc:
            result[name]=dict(error=repr(exc)[:1024],acceptance_authorized=False)
    return result


def make_lc_row_replay(jax,jp,transition):
    """Fixed compiled scalar-vmapped LC replay; never an acceptance fallback."""
    return jax.jit(jax.vmap(lambda old,w,source: transition(jp,old,w,source)))


def lc_primary_diff(expected,actual):
    """Exact finite carry/output/reward and independent native bad witness."""
    diff=lc_replay_diff(expected,actual)
    for name,fields in (('expected',expected),('native',actual)):
        bad=np.asarray(fields['bad'])
        positive=np.asarray(fields['__bad_positive'])
        if (bad.dtype!=np.int32 or positive.dtype!=np.bool_
                or bad.shape!=positive.shape or np.any(bad!=0) or np.any(positive)):
            diff['__'+name+'_bad_nonzero']=int(np.count_nonzero(bad))
    return diff


RETAINED_LC_FAILURE_SHA='ae63ec0cddc3821b7775e2117ace0ed18d54fef22fd79a070d8cae39325af1d1'


def qualify_retained_lc_failure(jax,path):
    """Read-only same-input CUDA qualification; no environment or SGD.
    Requires distinct Owner qualification authority. No eager fallback.
    """
    from pathlib import Path
    import jax.numpy as jp
    from ..lc.integration import transition
    from ..v3 import config as c
    path=Path(path)
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
            and jax.local_device_count()==jax.process_count()==1,'LC_FIXTURE_DEVICE')
    require(path.is_file() and not path.is_symlink() and path.stat().st_size==182868
            and file_digest(path)==RETAINED_LC_FAILURE_SHA,'LC_FIXTURE_PIN')
    with np.load(path,allow_pickle=False) as z:
        groups={name:{k.split('__',1)[1]:z[k] for k in z.files if k.startswith(name+'__')}
                for name in ('old','witness','source','expected','observed')}
        require(sum(map(len,groups.values()))==len(z.files),'LC_FIXTURE_GROUPS')
    old,w,source,eager,actual=(groups[k] for k in ('old','witness','source','expected','observed'))
    require(set(old)==set(c.CARRY) and set(w)==set(c.WITNESS)
            and set(eager)==set(actual)==(set(c.CARRY)|set(c.OUTPUT)|{'__reward','__bad_positive'}),
            'LC_FIXTURE_SCHEMA')
    require(all(a.shape[0]==N and np.isfinite(a).all() for g in groups.values() for a in g.values()),
            'LC_FIXTURE_FINITE')
    historic=lc_replay_diff(eager,actual)
    require(set(historic)=={'trend','shadow_trend'} and historic['trend']['elements']==23
            and historic['shadow_trend']['elements']==27,'LC_FIXTURE_HISTORY')
    require(not np.any(actual['bad']) and not np.any(eager['bad']),'LC_FIXTURE_BAD')
    # R1 recorded the replay predicate twice; recover actual from native int bad.
    actual['__bad_positive']=actual['bad']>0
    nxt,out=jax.device_get(jax.block_until_ready(make_lc_row_replay(jax,jp,transition())(
        *jax.tree_util.tree_map(jp.asarray,(old,w,source)))))
    expected=dict(nxt,**{k:out[k] for k in c.OUTPUT},
                  __reward=out['delivered'],__bad_positive=out['bad']>0)
    mismatch=lc_primary_diff(expected,actual)
    require(not mismatch,'LC_FIXTURE_PRIMARY '+repr(mismatch)[:1024])
    return dict(status='RETAINED_LC_EXACT_PASS',fixture_sha256=RETAINED_LC_FAILURE_SHA,
                primary='jit_vmap_scalar',native_fields=len(actual),native_difference=mismatch,
                native_steps=0,optimizer_updates=0,training_authorized=False)


def project_tick(jax,before,after,action,layout,native_model,*,lc_replay,failure_path=None,tick=-1,arm=-1):
    """Read actual wrapper endpoints and replay the unchanged LC transition.

    No extra environment step. On done, after.data/obs are AutoReset values;
    never use them as physical terminal successors. Full original generated
    batch replay is 8192x32; this is a focused per-row diagnostic projection,
    not a substitute for its admission.
    """
    import jax.numpy as jp
    from ..lc.integration import transition
    from ..v3 import config as c
    from ..v3.instrumentation import source_row
    x=after.info; previous=before.info
    ids,role=online_identity()
    def flag(k):
        v=x[k]
        require(v.shape==(N,) and jp.all((v==0)|(v==1)),'FLAG_'+k)
        return v==1
    for a in (previous,x):
        require(jp.array_equal(a['cap1_lane'],jp.asarray(ids))
                and jp.array_equal(a['cap1_learning'],jp.asarray(role))
                and jp.all(a['cap1_epoch']==1) and jp.all(a['cap1_tiers']==1)
                and not jp.any(a['cap1_bad']),'LANE_WITNESS')
    b=flag('h4_boundary'); term=flag('h4_source_terminal'); trunc=flag('truncation')
    require(jp.array_equal(after.done==1,term|trunc)
            and jp.array_equal(b,(before.done==1)|(previous['steps']==0))
            and jp.array_equal(x['cap1_episode'],previous['cap1_episode']+b.astype(jp.int32))
            and jp.array_equal(x['cap1_checked']-previous['cap1_checked'],jp.asarray(~role,jp.int32)),
            'WRAPPER_WITNESS')
    old={k:previous[c.PREFIX+k] for k in c.CARRY}
    w={k:x[c.PREFIX+k] for k in c.WITNESS}
    source=source_row(jp,x)
    nxt,out=jax.block_until_ready(lc_replay(old,w,source))
    expected=dict(nxt,**{k:out[k] for k in c.OUTPUT},
                  __reward=out['delivered'],__bad_positive=out['bad']>0)
    actual={k:x[c.PREFIX+k] for k in (*c.CARRY,*c.OUTPUT)}
    actual=dict(actual,__reward=after.reward,__bad_positive=actual['bad']>0)
    expected_host,actual_host=jax.device_get((expected,actual))
    primary=lc_primary_diff(expected_host,actual_host)
    if primary:
        # Primary mismatch remains STOP; no alternative acceptance.
        witness=dict(tick=int(tick),arm=int(arm),training_authorized=False)
        try:
            if failure_path is None:
                witness['fields']=primary
            else:
                a,b,captured=jax.device_get((old,w,source))
                witness=capture_lc_failure(failure_path,tick=tick,arm=arm,old=a,w=b,source=captured,
                    expected=expected_host,observed=actual_host)
        except Exception as exc:
            witness['capture_error']=repr(exc)[:1024]
        witness.update(primary_replay='jit_vmap_scalar',primary_difference=primary)
        try:
            eager_nxt,eager_out=transition()(jp,old,w,source)
            eager=dict(eager_nxt,**{k:eager_out[k] for k in c.OUTPUT},
                __reward=eager_out['delivered'],__bad_positive=eager_out['bad']>0)
            witness['same_input_differential']=lc_failure_differential(
                jax,jp,transition(),old,w,source,actual,eager)
        except Exception as exc:
            witness['differential_error']=repr(exc)[:1024]
        raise LCRowReplayError(witness)
    causes=[]
    for k in ('r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot'):
        v=x[k]; require(v.shape==(N,) and jp.all(jp.isfinite(v)&(v>=0)),'SAFETY_'+k)
        causes.append(v>0)
    require(jp.array_equal(w['safe']==1,~(causes[0]|causes[1]|causes[2]|causes[3])),'NATIVE_SAFE')
    q,s,limits,limited=map(jp.asarray,layout)
    require(action.shape==(N,29) and action.dtype==jp.float32 and jp.all(jp.isfinite(action)&(jp.abs(action)<=1)),
            'ACTION')
    request=q+s*action
    expected_ctrl=jp.any((limited!=0)&((request<limits[:,0])|(request>limits[:,1])),axis=-1)
    # Actual data.ctrl is retained only on non-AutoReset rows. The source flag
    # remains available for terminal rows; no fabricated terminal force vector.
    live=~(term|trunc)
    ctrl=after.data.ctrl
    native_bad=jp.any((limited!=0)&((ctrl<limits[:,0])|(ctrl>limits[:,1])),axis=-1)
    # Accept only the two exact IEEE float32 rounding paths, no tolerance.
    aq=np.asarray(jax.device_get(action)); pose,scale,_,_=layout
    separate=pose+scale*aq
    fused=(pose.astype(np.float64)+float(scale)*aq.astype(np.float64)).astype(np.float32)
    actual=np.asarray(jax.device_get(ctrl)); mask=np.asarray(jax.device_get(live))
    require(ctrl.shape==(N,29) and actual.dtype==np.float32 and np.isfinite(actual[mask]).all()
            and np.all((actual[mask]==separate[mask])|(actual[mask]==fused[mask]))
            and jp.all(jp.where(live,native_bad==causes[1],True)),'NATIVE_CTRL')
    force=after.data.actuator_force; positions=after.data.qpos[:,7:]
    for values,ranges,limited_flags,flagged in (
        (force,native_model.actuator_forcerange,native_model.actuator_forcelimited,causes[2]),
        (positions,native_model.jnt_range[1:],native_model.jnt_limited[1:],causes[0])):
        ranges=jp.asarray(ranges); limited_flags=jp.asarray(limited_flags)
        require(values.shape==(N,29) and jp.all(jp.where(live[:,None],jp.isfinite(values),True)), 'NATIVE_RANGE_SCHEMA')
        v=jp.any((limited_flags!=0)&((values<ranges[:,0])|(values>ranges[:,1])),axis=-1)
        require(jp.all(jp.where(live,v==flagged,True)),'NATIVE_RANGE_FLAG')
    # Native tracking source is pinned privileged observation, not actor noise.
    cmd=source['command']; obs=after.obs['privileged_state']
    require(obs.shape==(N,216),'TRACKING_OBS')
    lin=jp.sqrt(jp.sum((cmd[:,:2]-obs[:,112:114])**2,axis=-1))
    yaw=jp.abs(cmd[:,2]-obs[:,105])
    changed=flag('h4_changed')|flag('h4_refresh')|flag('h4_command_mismatch')
    trace=dict(boundary=b,assigned=flag('h4_assigned'),nominal=flag('m463_no_push'),
        event=flag('m463_event'),repeat=flag('m463_repeat'),terminal=term,
        timeout=flag('r12_timeout')|trunc,truncation=trunc,changed=changed,
        joint=causes[0],ctrl=causes[1],force=causes[2],foot=causes[3],eligible=out['eligible']==1,
        episode=x['cap1_episode'],age=x['h4_age'],motion=x['h4_motion'],
        actor_motion=x['h4_actor_motion'],assign_motion=x['h4_assign_motion'],
        direction=x['m463_direction'],phase=x['m463_phase_actual'],
        attain=out['attain'],close_reason=out['close_reason'],dose=x['m463_magnitude'],
        linear_error=jp.where(live,lin,0),yaw_error=jp.where(live,yaw,0))
    host=jax.device_get(trace)
    result={}
    for k,v in host.items():
        a=np.asarray(v)
        dtype=np.bool_ if k in BOOL_FIELDS else np.int32 if k in INT_FIELDS else np.float32
        require(a.shape==(N,) and np.isfinite(a).all() and np.all(a==a.astype(dtype)),'PROJECT_'+k)
        result[k]=a.astype(dtype)
    # Capture actual endpoint arrays only where the wrapper did not auto-reset.
    # Zero placeholders are explicitly masked and never physical successors.
    raw=dict(actor_obs=before.obs['state'], command=cmd, reward=after.reward,
        previous_action=jp.where(live[:,None],after.obs['state'][:,70:99],0),
        ctrl=jp.where(live[:,None],ctrl,0),force=jp.where(live[:,None],force,0),
        joint=jp.where(live[:,None],positions,0),
        tracking=jp.where(live[:,None],jp.concatenate((obs[:,112:114],obs[:,105:106]),axis=-1),0))
    return result,dict(live_ctrl_rows=int(jp.sum(live)),terminal_ctrl_unobserved=int(jp.sum(~live)),
        source_reconstruction_discordant=int(jp.sum(expected_ctrl!=causes[1]))),jax.device_get(raw)

def compare_traces(reference,candidate):
    """Prospective R6B.3 metrics; no acceptance or numerical approval here."""
    ref=read_trace(reference); got=read_trace(candidate)
    a,b=ref['lanes'],got['lanes']
    lost=[]; windows={}; counts={}
    for u,v in zip(a,b):
        require(u['lane']==v['lane'] and u['initial_nominal']==v['initial_nominal']
                and u['initial_motion']==v['initial_motion'],'PAIRED_INITIAL')
        if u['nominal_survived'] and not v['nominal_survived']:lost.append(u['lane'])
        if u['nominal_full'] and v['nominal_full']:
            windows.setdefault(u['initial_motion'],[]).append((u['linear_rms'],v['linear_rms'],u['yaw_rms'],v['yaw_rms']))
    by_motion={str(m):dict(n=len(rows),reference_linear=float(np.mean(np.asarray(rows)[:,0])),
        candidate_linear=float(np.mean(np.asarray(rows)[:,1])),reference_yaw=float(np.mean(np.asarray(rows)[:,2])),
        candidate_yaw=float(np.mean(np.asarray(rows)[:,3]))) for m,rows in windows.items()}
    for name,rows in [('reference',a),('candidate',b)]:
        counts[name]={}
        for role in (False,True):
            q=[v for v in rows if v['learning']==role]; events=[e for v in q for e in v['events']]
            counts[name]['learning' if role else 'protected']=dict(
                assigned=sum(v['first_status']!='UNASSIGNED' for v in q),
                first_reached=sum(v['first_reached'] for v in q),
                first_preterminal=sum(v['first_preterminal'] for v in q),
                success=sum(v['first_status']=='SUCCESS' for v in q),
                unsafe=sum(v['first_status']=='UNSAFE' for v in q),
                censored=sum(v['first_status']=='CENSORED' for v in q),
                not_reached=sum(v['first_status']=='NOT_REACHED' for v in q),
                incomplete=sum(v['first_status']=='INCOMPLETE' for v in q),
                events=len(events),strict_h10=sum(e['h10']=='SAFE' for e in events),
                full_h10=sum(e['full_h10'] for e in events),
                ctrl_rows=sum(v['ctrl_rows'] for v in q),other_unsafe_rows=sum(v['other_unsafe_rows'] for v in q))
    matched=[]; discordant=[]
    for u,v in zip(a,b):
        # Exact first-event pairing only. Never force equal exposure after
        # state divergence; retain all unmatched and censored cases.
        e,f=u['events'],v['events']
        if not e and not f:continue
        same=e and f and all(e[0][k]==f[0][k] for k in ('motion','direction','phase','dose','repeat'))
        item=dict(lane=u['lane'],learning=u['learning'],reference=e[0] if e else None,candidate=f[0] if f else None)
        (matched if same else discordant).append(item)
    return dict(lost_nominal_lanes=lost,paired_nominal_windows=by_motion,counts=counts,
        matched_first_events=matched,discordant_first_events=discordant,
        physical_transitions=MAX_TRANSITIONS,qualification='DESCRIPTIVE_ONLY',
        exposure_matching_verified=False,native_provenance_verified=False,training_authorized=False)

TRACE_FIELDS=BOOL_FIELDS+INT_FIELDS+FLOAT_FIELDS
TRACE_MAX_BYTES=16*1024**2

def _load_pair_file(path,expected_sha):
    """Independently reopen complete fixed-schema compact evidence.

    A digest proves file identity only; source provenance must be admitted
    separately. Reader never accepts an incomplete/oversized trace.
    """
    from pathlib import Path
    from hashlib import sha256
    from zipfile import ZipFile
    p=Path(path)
    require(p.is_file() and not p.is_symlink() and p.stat().st_size<=TRACE_MAX_BYTES,'TRACE_FILE')
    raw=p.read_bytes()
    require(sha256(raw).hexdigest()==expected_sha,'TRACE_SHA')
    from io import BytesIO
    names={arm+'_'+k for arm in ('reference','candidate') for k in TRACE_FIELDS}
    with ZipFile(BytesIO(raw)) as z:
        entries=z.infolist()
        require(len(entries)==len(names) and {a.filename for a in entries}=={k+'.npy' for k in names}
                and sum(a.file_size for a in entries)<=TRACE_MAX_BYTES,'TRACE_ZIP')
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        require(set(z.files)==names,'TRACE_KEYS')
        arms=[{k:z[arm+'_'+k] for k in TRACE_FIELDS} for arm in ('reference','candidate')]
    return arms

def read_pair_file(path,expected_sha):
    return compare_traces(*_load_pair_file(path,expected_sha))

def persist_pair(path,reference,candidate):
    """Exclusive bounded diagnostic write plus independent readback."""
    from pathlib import Path
    from hashlib import sha256
    from io import BytesIO
    _validate_trace(reference);_validate_trace(candidate)
    p=Path(path)
    require(p.parent.is_dir() and not p.parent.is_symlink() and not p.exists() and not p.is_symlink(),
            'TRACE_PATH')
    buf=BytesIO()
    np.savez(buf,**{arm+'_'+k:v for arm,rows in [('reference',reference),('candidate',candidate)]
                    for k,v in rows.items()})
    raw=buf.getvalue()
    require(len(raw)<=TRACE_MAX_BYTES,'TRACE_CAP')
    import os
    with p.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    pin=sha256(raw).hexdigest()
    return pin,read_pair_file(p,pin)

def run_pair(root,ctx,network,payload,wrapped,initial):
    """Held private callback for a future distinct native authorization.

    No currently admitted route sets these R6B4 context fields. Do not call
    directly or create an ad hoc context. Bootstrap, numeric approval,
    resource watchdog, outer receipt and root-only release are separate.
    """
    from . import production as p
    require(p.r5f_require_context(root) is ctx
            and ctx.get('authorization',{}).get('id')=='H4IARL_CAP1_R6B4_R2_GO'
            and ctx.get('r6b4_pair') is run_pair and ctx.get('r5f_attempted') is False
            and ctx.get('training_authorized') is False
            and ctx.get('r5f_typed_parent_verified') is True
            and ctx.get('r6b4_payload') is payload and ctx.get('r6b4_network') is network
            and ctx.get('r5f_wrapper') is wrapped and ctx.get('r5f_reset_state') is initial
            and tuple(ctx.get('r5f_ids',()))==online_identity()[0],
            'PAIR_CONTEXT')
    # This exact numeric contract must be supplied by the future authenticated
    # admission; no defaults or Owner authorization inferred from this source.
    approved=ctx.get('r6b4_numeric_approval')
    require(isinstance(approved,dict) and set(approved)=={'band','sha256'}
            and approved==ctx['authorization'].get('numeric')
            and type(approved['band']) is float and 0<approved['band']<1
            and approved['sha256']==numeric_digest(approved['band']),'NUMERIC_CONTEXT')
    ctx['r5f_attempted']=True
    import jax
    import jax.numpy as jp
    from brax.training import distribution
    from brax.training.agents.ppo import networks as ppo_networks
    from flax import serialization
    from hashlib import sha256
    from mujoco_playground._src import wrapper
    from brax.envs.wrappers import training
    from .qualification import blob
    import inspect
    from pathlib import Path
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
            and jax.local_device_count()==jax.process_count()==1,'PAIR_DEVICE')
    require(blob(Path(inspect.getfile(wrapper)).read_bytes())=='62e2823b80b692befe29e4640d0b7a816e52271c'
            and blob(Path(inspect.getfile(training)).read_bytes())=='2c09c8268a29d14c832dd07050575e4541ee98af','PAIR_WRAPPER_PIN')
    env=ctx['environment']; ep=wrapped.env;dr=ep.env
    require(type(wrapped) is wrapper.BraxAutoResetWrapper and type(ep) is training.EpisodeWrapper
            and type(dr) is wrapper.BraxDomainRandomizationVmapWrapper and dr.env is env
            and wrapped.unwrapped is env and ep.episode_length==1000 and ep.action_repeat==1
            and ctx['r5f_dr_model'] is dr._mjx_model_v and ctx['r5f_dr_axes'] is dr._in_axes,'PAIR_WRAPPER')
    require(initial.obs['state'].shape==(N,103) and initial.obs['privileged_state'].shape==(N,216),'PAIR_RESET')
    p.r5f_require_concrete(jax,initial,'R6B4 reset')
    layout,dr_fields=native_layout(env,dr)
    ts=payload['training_state'];params=(ts.normalizer_params,ts.params.policy)
    identity=lambda:sha256(serialization.to_bytes(payload)).hexdigest()
    frozen=identity()
    pair=bind_pair(jax,network,params,distribution,ppo_networks,layout,band=approved['band'])
    old,new,policy_ref,policy_candidate,_,_,cal=pair
    clone=lambda a:jax.tree_util.tree_map(lambda x:x,a)
    base=attach_online(jp,clone(initial),online_identity()[0])
    states=[clone(base),clone(base)]
    # New fixed common diagnostic stream derived from the restored M30 key,
    # not a claim of exact generated PPO RNG continuation.
    local=payload['local_key']
    require(local.shape==(2,) and local.dtype==jp.uint32,'PAIR_RNG')
    bound=transport_target_bound(layout,cal)
    require(bound<=numeric_contract(approved['band'])['target_delta_rad'],'PAIR_LAYOUT_DELTA_BOUND')
    first=same_state_witness(jax,pair,params,base.obs,jax.random.fold_in(local,0),layout)
    first['layout_target_delta_bound_rad']=bound
    require(first['max_effective_target_delta_rad']<=numeric_contract(approved['band'])['target_delta_rad'],'PAIR_INITIAL_DELTA')
    def make_act(net,policy):
        d=net.parametric_action_distribution
        def act(obs,key):
            a,x=policy(obs,key); z=x['raw_action']
            l=net.policy_network.apply(*params,obs); prob=d.log_prob(l,z)
            def same(u,v):
                return jp.all(jp.isfinite(u)&jp.isfinite(v)&(u==v)&(jp.signbit(u)==jp.signbit(v)))
            ok=same(a,d.postprocess(z))&same(prob,x['log_prob'])&jp.all(jp.isfinite(l))
            return a,ok,l,z,x['log_prob']
        return jax.jit(act)
    actors=[make_act(old,policy_ref),make_act(new,policy_candidate)]
    step=jax.jit(lambda state,action:wrapped.step(clone(state),action))
    from ..lc.integration import transition
    lc_replay=make_lc_row_replay(jax,jp,transition())
    traces=[{k:[] for k in TRACE_FIELDS} for _ in range(2)]
    witnesses=[dict(live_ctrl_rows=0,terminal_ctrl_unobserved=0,source_reconstruction_discordant=0) for _ in range(2)]
    raw_path=ctx['out']/'r6b4_raw.npy'
    raw_buffer=reserve_raw(raw_path)
    raw_layout=layout_record(layout,env.mjx_model,approved['band'],cal.digest)
    for tick in range(TICKS):
        key=jax.random.fold_in(local,tick)
        for arm in (0,1):
            before=states[arm];action,ok,logits,latent,logprob=actors[arm](before.obs,key)
            require(bool(ok),'PAIR_ACTUAL_INFERENCE')
            after=p.r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(step(before,action)),'R6B4 step')
            try:
                row,w,raw=project_tick(jax,before,after,action,layout,env.mjx_model,
                    lc_replay=lc_replay,failure_path=ctx['out']/'r6b4_lc_failure.npz',tick=tick,arm=arm)
            except LCRowReplayError:
                raw_buffer.flush()
                raise
            raw.update(jax.device_get(dict(action=action,logits=logits,latent=latent,logprob=logprob)))
            raw_buffer[arm,tick]=pack_raw(raw)
            for k,v in row.items():traces[arm][k].append(v)
            for k,v in w.items():witnesses[arm][k]+=v
            states[arm]=after
        if tick==0 or (tick+1)%64==0 or tick+1==TICKS:
            print('CAP1_R6B4_PAIRED_TICK',tick+1,flush=True)
    require(identity()==frozen,'PAIR_FROZEN_M30')
    a,b=({k:np.stack(v,axis=0) for k,v in arm.items()} for arm in traces)
    pin,report=persist_pair(ctx['out']/'r6b4_trace.npz',a,b)
    raw_buffer.flush()
    del raw_buffer
    import os
    with raw_path.open('rb') as fd:os.fsync(fd.fileno())
    raw_pin=file_digest(raw_path)
    from .qualification_admission import write_once
    manifest=dict(raw_sha256=raw_pin,trace_sha256=pin,attempt_sha256=ctx['attempt_sha256'],
        release_head=ctx['release_head'],numeric_sha256=approved['sha256'],layout=raw_layout)
    manifest_pin=write_once(ctx['out']/'r6b4_raw_manifest.json',manifest)
    independent=read_raw_bundle(ctx['out'],manifest_pin,ctx['attempt_sha256'],ctx['release_head'])
    decision=diagnostic_decision(report,independent,approved['band'])
    return dict(report,status=decision['status'],diagnostic_decision=decision,scope=SCOPE.copy(),
        promotion_authorized=False,production_optimizer_updates=0,
        trace_sha256=pin,raw_manifest_sha256=manifest_pin,independent_raw=independent,
        parent_sha256=PARENT_SHA,
        typed_payload_unchanged=True,typed_payload_serialized_sha256=frozen,
        same_state=first,calibration_sha256=cal.digest,dr_fields=list(dr_fields),
        native_endpoint_witnesses=witnesses,optimizer_updates=0,normalizer_updates=0,
        production_committed_rollouts=0,qualification='DESCRIPTIVE_ONLY')


# A fixed-width raw artifact is separate from the 16 MiB outcome trace.
# 2*608*128*343*4 = 213549056 payload bytes; no additional native calls.
RAW_FIELDS=(('logits',58),('latent',29),('action',29),('logprob',1),('actor_obs',103),
    ('previous_action',29),('ctrl',29),('force',29),('joint',29),('command',3),('reward',1),('tracking',3))
RAW_WIDTH=sum(w for _,w in RAW_FIELDS)
RAW_MAX_BYTES=208*1024**2
RAW_SHAPE=(2,TICKS,N,RAW_WIDTH)


def numeric_digest(band):
    # This describes only the transport parameter; acceptance tolerances and
    # runtime authority still require a distinct Owner-approved release.
    from hashlib import sha256
    import json
    require(type(band) is float and 0<band<1,'BAND')
    return sha256((json.dumps(numeric_contract(band),sort_keys=True,separators=(',',':'),
        allow_nan=False)+'\n').encode()).hexdigest()


def file_digest(path):
    from hashlib import sha256
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def reserve_raw(path):
    require(path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink(),'RAW_PATH')
    require(int(np.prod(RAW_SHAPE))*4+4096<=RAW_MAX_BYTES,'RAW_BUDGET')
    with path.open('xb'):pass
    return np.lib.format.open_memmap(path,mode='w+',dtype='<f4',shape=RAW_SHAPE)


def pack_raw(fields):
    require(set(fields)=={k for k,_ in RAW_FIELDS},'RAW_FIELDS')
    rows=[]
    for k,w in RAW_FIELDS:
        a=np.asarray(fields[k])
        shape=(N,) if k in ('logprob','reward') else (N,w)
        require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),'RAW_FIELD_'+k)
        rows.append(a.reshape(N,w))
    return np.concatenate(rows,axis=-1)


def unpack_raw(row):
    require(row.shape==(N,RAW_WIDTH) and row.dtype==np.float32
            and np.isfinite(row).all(),'RAW_ROW')
    out={};start=0
    for k,w in RAW_FIELDS:
        out[k]=row[:,start:start+w];start+=w
    return out


def layout_record(layout,model,band,digest):
    q,s,b,m=layout
    return dict(pose=q.tolist(),scale=float(s),ctrlrange=b.tolist(),ctrllimited=m.tolist(),
        forcerange=np.asarray(model.actuator_forcerange,dtype=np.float32).tolist(),
        forcelimited=np.asarray(model.actuator_forcelimited,dtype=np.int32).tolist(),
        jointrange=np.asarray(model.jnt_range[1:],dtype=np.float32).tolist(),
        jointlimited=np.asarray(model.jnt_limited[1:],dtype=np.int32).tolist(),
        band=band,calibration_sha256=digest)


def read_layout(record):
    from .feasible_distribution import calibrate
    require(set(record)=={'pose','scale','ctrlrange','ctrllimited','forcerange','forcelimited',
        'jointrange','jointlimited','band','calibration_sha256'},'RAW_LAYOUT_FIELDS')
    q=np.asarray(record['pose'],np.float32);s=np.asarray(record['scale'],np.float32)
    pairs={}
    for key in ('ctrl','force','joint'):
        r=np.asarray(record[key+'range'],np.float32);m=np.asarray(record[key+'limited'])
        require(r.shape==(29,2) and m.shape==(29,) and np.isfinite(r).all()
                and np.all((m==0)|(m==1)) and np.all(r[m!=0,0]<r[m!=0,1]),'RAW_LAYOUT_'+key)
        pairs[key]=(r,m.astype(np.int32))
    c=calibrate(q,s,*pairs['ctrl'],band=record['band'])
    require(c.digest==record['calibration_sha256'],'RAW_CALIBRATION')
    return q,s,pairs,c


def independent_policy_math(logits,latent,calibration=None):
    # Float64 independent mathematical reconstruction, not an exact XLA
    # equivalence test. Compare residuals without choosing post-data tolerance.
    z=latent.astype(np.float64)
    loc=logits[:,:29].astype(np.float64)
    sd=np.logaddexp(0.,logits[:,29:].astype(np.float64))+.001
    t=np.tanh(z)
    jac=2*(np.log(2.)-z-np.logaddexp(0.,-2*z))
    if calibration is not None:
        lo,hi,kl,ku,sl,su=(np.asarray(v,np.float64) for v in calibration[:6])
        slope=np.where(t<kl,sl,np.where(t>ku,su,1.))
        jac+=np.log(slope)
        t=np.where(t<kl,kl+sl*(t-kl),np.where(t>ku,ku+su*(t-ku),t))
    lp=np.sum(-.5*((z-loc)/sd)**2-np.log(sd)-.5*np.log(2*np.pi)-jac,axis=-1)
    require(np.isfinite(lp).all() and np.isfinite(t).all(),'RAW_POLICY_MATH')
    return t,lp


def raw_row_metrics(row,trace,tick,record,arm):
    q,s,ranges,c=record;d=unpack_raw(row)
    live=~(trace['terminal'][tick]|trace['truncation'][tick])
    for k in ('ctrl','force','joint','previous_action','tracking'):
        require(np.all(d[k][~live]==0),'RAW_TERMINAL_PLACEHOLDER_'+k)
    a=d['action']
    require(np.all(np.abs(a)<=1),'RAW_ACTION_SUPPORT')
    t,lp=independent_policy_math(d['logits'],d['latent'],c if arm else None)
    separate=q+s*a
    fused=(q.astype(np.float64)+float(s)*a.astype(np.float64)).astype(np.float32)
    require(np.all((d['ctrl'][live]==separate[live])|(d['ctrl'][live]==fused[live])),'RAW_CTRL_VALUE')
    for k,(r,m) in ranges.items():
        bad=np.any((m!=0)&((d[k]<r[:,0])|(d[k]>r[:,1])),axis=-1)
        require(np.array_equal(bad[live],trace[k][tick,live]),'RAW_FLAG_'+k)
    r,m=ranges['ctrl']
    requested_bad=np.any((m!=0)&((separate<r[:,0])|(separate>r[:,1])|
        (fused<r[:,0])|(fused>r[:,1])),axis=-1)
    delta=d['command'].astype(np.float64)-d['tracking'].astype(np.float64)
    lin=np.sqrt(np.sum(delta[:,:2]**2,axis=-1));yaw=np.abs(delta[:,2])
    lin=np.where(live,lin,0);yaw=np.where(live,yaw,0)
    return dict(live=int(live.sum()),requested_excess_rows=int(requested_bad.sum()),
        tracking_residual=max(float(np.max(np.abs(lin-trace['linear_error'][tick]))),
                              float(np.max(np.abs(yaw-trace['yaw_error'][tick])))),
        action_residual=float(np.max(np.abs(a-t))),
        logprob_residual=float(np.max(np.abs(d['logprob'][:,0]-lp))),
        previous_action_delta=float(np.max(np.abs(d['previous_action'][live]-a[live]))) if live.any() else 0.,
        reward_sum=float(d['reward'].astype(np.float64).sum()))


def read_raw_bundle(out,manifest_sha,attempt_sha,release_head):
    """Reopen actual saved evidence, independently reconstruct flags and math.
    
    Exact native flag replay on live rows is distinct from descriptive
    cross-implementation likelihood residuals. No actor/SGD/gate acceptance.
    """
    import json
    from pathlib import Path
    out=Path(out);p=out/'r6b4_raw_manifest.json';raw=out/'r6b4_raw.npy'
    require(p.is_file() and not p.is_symlink() and p.stat().st_size<=65536
            and file_digest(p)==manifest_sha,'RAW_MANIFEST')
    m=json.loads(p.read_bytes())
    require(set(m)=={'raw_sha256','trace_sha256','attempt_sha256','release_head','numeric_sha256','layout'}
        and m['attempt_sha256']==attempt_sha and m['release_head']==release_head
        and m['numeric_sha256']==numeric_digest(m['layout']['band']),'RAW_LINEAGE')
    require(raw.is_file() and not raw.is_symlink() and raw.stat().st_size<=RAW_MAX_BYTES
        and file_digest(raw)==m['raw_sha256'],'RAW_FILE')
    arms=_load_pair_file(out/'r6b4_trace.npz',m['trace_sha256'])
    for tr in arms:_validate_trace(tr)
    data=np.load(raw,mmap_mode='r',allow_pickle=False)
    require(data.shape==RAW_SHAPE and data.dtype==np.float32 and data.flags.c_contiguous
        and raw.stat().st_size==data.offset+data.nbytes,'RAW_SHAPE')
    record=read_layout(m['layout'])
    totals=[]
    for arm,tr in enumerate(arms):
        counts=dict(live=0,requested_excess_rows=0,tracking_residual=0.,action_residual=0.,logprob_residual=0.,previous_action_delta=0.,reward_sum=0.)
        for tick in range(TICKS):
            row=raw_row_metrics(data[arm,tick],tr,tick,record,arm)
            for k,v in row.items():
                counts[k]=counts[k]+v if k in ('live','reward_sum','requested_excess_rows') else max(counts[k],v)
        counts['terminal_unobserved']=N*TICKS-counts['live']
        totals.append(counts)
    a,b=(unpack_raw(data[k,0]) for k in (0,1))
    require(all(np.array_equal(a[k].view(np.uint32),b[k].view(np.uint32))
        for k in ('actor_obs','logits','latent')),'RAW_SAME_STATE')
    q,s,ranges,_=record;limits,limited=ranges['ctrl']
    eff=np.where(limited!=0,np.clip(q+s*a['action'],limits[:,0],limits[:,1]),q+s*a['action'])
    requested=q+s*b['action']
    cmd_start=sum(w for k,w in RAW_FIELDS[:9]);cmd_end=cmd_start+3
    # Full command equality is necessary in addition to same motion label.
    cmds=data[:,:500,:,cmd_start:cmd_end]
    bits=cmds.view(np.uint32)
    same_cmd=np.all(bits[0]==bits[1],axis=(0,2)) & np.all(bits[0]==bits[0,0:1],axis=(0,2))
    lanes=[read_trace(tr)['lanes'] for tr in arms]
    matched=[];windows={}
    for i,(u,v) in enumerate(zip(*lanes)):
        if not (same_cmd[i] and u['nominal_full'] and v['nominal_full']):continue
        matched.append(v['lane'])
        windows.setdefault(str(v['initial_motion']),[]).append(
            (u['linear_rms'],v['linear_rms'],u['yaw_rms'],v['yaw_rms']))
    common={k:dict(n=len(rows),reference_linear=float(np.mean(rows,axis=0)[0]),
        candidate_linear=float(np.mean(rows,axis=0)[1]),reference_yaw=float(np.mean(rows,axis=0)[2]),
        candidate_yaw=float(np.mean(rows,axis=0)[3])) for k,rows in windows.items()}
    return dict(arms=totals,same_state_exact=True,
        same_state_target_delta=float(np.max(np.abs(requested-eff))),
        exact_command_nominal_lanes=matched,exact_command_nominal_windows=common,raw_sha256=m['raw_sha256'],
        native_live_flags_recomputed=True,likelihood_residuals_descriptive=True,
        full_actor_replay_verified=False,qualification='DESCRIPTIVE_ONLY',training_authorized=False)


# Held EDIT-FIRST projection of the existing typed R5F bootstrap. It does not
# mutate production.py, set any context, or grant runtime authority.
BOOTSTRAP_BLOB='97014e14acf0569ea80a7c5b6cb7f68cb30e35ea'


def project_bootstrap(source):
    import ast
    def edit(a,b):
        nonlocal source
        require(source.count(a)==1,'BOOTSTRAP_ANCHOR')
        source=source.replace(a,b,1)
    edit("def r5f_run(root,args,ctx,evidence):","def r6b4_bootstrap(root,args,ctx,evidence):")
    edit("    if ctx.get('r5f_revision')=='G1':\n        from .storage import check as storage_check\n        storage_check(root/OUT,t.H4X_SPEC,initial=True,extended=True)\n        import shutil\n        require(shutil.disk_usage(root/OUT.parent).free>=2*1024**3+(848+17)*1024**2,'R5G1_DISK_RESERVE')",
        "    require(ctx.get('r5f_revision')=='G1' and ctx['authorization']['id']=='H4IARL_CAP1_R6B4_R2_GO','R6B4_SCOPE')\n    import shutil\n    require(shutil.disk_usage(ctx['out']).free>=2*1024**3+(336+17)*1024**2,'R6B4_DISK')")
    edit("        full=ctx.get('r5f_revision')=='G1'\n        ids=tuple(range(8192)) if full else r5f_protected_ids(lane_plan(),offset=8 if ctx.get('r5f_revision')=='R4' else 0)",
        "        full=False\n        ids=r6b4_online_identity()[0]")
    start="        if ctx.get('r5g2_scan') is not None:"
    end="        after=r5f_check_gpu(sample_gpu())"
    require(source.count(start)==source.count(end)==1,'BOOTSTRAP_ROUTE')
    i=source.index(start);j=source.index(end)
    require(i<j,'BOOTSTRAP_ORDER')
    source=source[:i]+("        ctx.update(r6b4_payload=payload,r6b4_network=net,r6b4_pair=r6b4_run_pair)\n"
        "        result=r6b4_run_pair(root,ctx,net,payload,wrapped,initial)\n")+source[j:]
    edit('raw_budget=r5f_evidence_budget(lane_plan())','diagnostic_budget=r6b4_scope.copy()')
    tree=ast.parse(source)
    require(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
        and tree.body[0].name=='r6b4_bootstrap','BOOTSTRAP_AST')
    compile(tree,'<held R6B4 bootstrap>','exec')
    return source


def held_bootstrap():
    from . import production as p
    from .qualification import blob
    import inspect
    from pathlib import Path
    require(blob(Path(inspect.getfile(p)).read_bytes())==BOOTSTRAP_BLOB,'BOOTSTRAP_SOURCE')
    source=project_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b4_online_identity=online_identity,r6b4_run_pair=run_pair,r6b4_scope=SCOPE)
    exec(compile(source,'<held R6B4 bootstrap>','exec'),scope)
    return scope['r6b4_bootstrap']


# Prospective diagnostic thresholds from R6B.3, plus explicit numerical
# reconstruction tolerances proposed before any native evidence. This is
# neither a governance revision nor an approval. No production release.
def numeric_contract(band):
    require(type(band) is float and band==.02,'PROPOSED_BAND')
    return dict(band=band,target_delta_rad=.01001,action_residual=5e-6,
        logprob_residual=5e-4,tracking_residual=5e-6,nominal_ticks=500,nominal_common_min=12,
        nominal_motion_min=1,linear_multiplier=1.05,linear_add=.02,
        yaw_multiplier=1.05,yaw_add=.03,reached_per_role=24,
        strict_h10_per_role=1,strict_first_success=1,common_known_per_role=1)


def diagnostic_decision(report,raw,band):
    c=numeric_contract(band)
    roles=('protected','learning')
    r=report['counts']['reference'];b=report['counts']['candidate']
    win=raw['exact_command_nominal_windows']
    strata={};unknown=0
    for item in report['matched_first_events']:
        a,z=item['reference'],item['candidate']
        u,v=a['other_unsafe_h10'],z['other_unsafe_h10']
        if u is None or v is None:
            unknown+=1;continue
        role='learning' if item['learning'] else 'protected'
        key=(role,a['motion'],a['direction'],a['phase'],a['dose'],a['repeat'])
        w=strata.setdefault(key,[0,0,0])
        w[0]+=1;w[1]+=int(u);w[2]+=int(v)
    support={role:sum(w[0] for k,w in strata.items() if k[0]==role) for role in roles}
    coverage=dict(reached=all(q[role]['first_reached']>=c['reached_per_role']
        for q in (r,b) for role in roles),
        nominal_windows=sum(w['n'] for w in win.values())>=c['nominal_common_min']
            and all(win.get(str(i),{}).get('n',0)>=c['nominal_motion_min'] for i in range(6)),
        common_other_safety=all(n>=c['common_known_per_role'] for n in support.values()))
    checks=dict(request_support=raw['arms'][1]['requested_excess_rows']==0
            and all(b[role]['ctrl_rows']==0 for role in roles),
        initial_target=raw['same_state_target_delta']<=c['target_delta_rad'],
        policy_math=all(a['action_residual']<=c['action_residual']
            and a['logprob_residual']<=c['logprob_residual']
            and a['tracking_residual']<=c['tracking_residual'] for a in raw['arms']),
        nominal_survival=not report['lost_nominal_lanes'],
        nominal_tracking=all(w['candidate_linear']<=c['linear_multiplier']*w['reference_linear']+c['linear_add']
            and w['candidate_yaw']<=c['yaw_multiplier']*w['reference_yaw']+c['yaw_add'] for w in win.values()),
        common_other_safety=all(w[2]<=w[1] for w in strata.values()),
        strict_h10=all(b[role]['strict_h10']>=c['strict_h10_per_role'] for role in roles),
        strict_first_success=sum(b[role]['success'] for role in roles)>=c['strict_first_success'])
    hard=('request_support','initial_target','policy_math','nominal_survival',
          'nominal_tracking','common_other_safety')
    status=('DIAGNOSTIC_HOLD' if any(not checks[k] for k in hard) else
        'DIAGNOSTIC_INCONCLUSIVE' if not all(coverage.values()) else
        'DIRECTIONAL_EVIDENCE_ONLY' if all(checks.values()) else 'DIAGNOSTIC_HOLD')
    return dict(status=status,coverage=coverage,checks=checks,known_common_by_role=support,
        unknown_matched_first=unknown,common_safety_strata=[dict(role=k[0],motion=k[1],direction=k[2],
            phase=k[3],dose=k[4],repeat=k[5],pairs=w[0],reference_unsafe=w[1],candidate_unsafe=w[2])
            for k,w in sorted(strata.items())],learning_verified=False,production_release_ready=False)


SOURCE_BASE='0a9e9e8650fdbb829b3fc174c28d207689818c5b'
ROOT='G1_RESEARCH_RULES.md'
ROOT_BLOB='adced935f920c3a3e3e6216df6e383ad10a296e1'
OLD=b'H4IARL_CAP1_R6B4_R1_GO: '
CLOSED=b'H4IARL_CAP1_R6B4_R1_CONSUMED: '
MARKER=b'H4IARL_CAP1_R6B4_R2_GO: '
ID='H4IARL_CAP1_R6B4_R2_GO'
OUT='m463_runs/m470_h4_m42_cap_r6b4_r2'
LAUNCHER='m463_iarl_cap1_r6b4_r2_launcher.sh'
SCOPE=dict(reset_lanes=N,protected_lanes=64,learning_lanes=64,ticks=TICKS,arms=2,
    native_steps=MAX_TRANSITIONS,optimizer_updates=0,normalizer_updates=0,
    constructor_calls=1,abstract_reset_traces=1,watchdog_seconds=3600,
    raw_max_bytes=RAW_MAX_BYTES,trace_max_bytes=TRACE_MAX_BYTES,lc_failure_max_bytes=LC_FAILURE_MAX_BYTES)
SOURCE_FILES={'research/active_recovery/cap1/r6b4_diagnostic.py',
    'research/active_recovery/cap1/test_r6b4_diagnostic.py',LAUNCHER}
ALLOWED=SOURCE_FILES|{'docs/research_rules/'+k+'.md' for k in
    ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M41_IARL_RAC')}


def marker_payload(source_head,launcher_sha):
    import re
    require(re.fullmatch('[0-9a-f]{40}',source_head) and re.fullmatch('[0-9a-f]{64}',launcher_sha),
        'MARKER_PINS')
    return dict(id=ID,source_head=source_head,launcher_sha256=launcher_sha,
        parent_sha256=PARENT_SHA,output=OUT,scope=SCOPE.copy(),
        numeric=dict(band=.02,sha256=numeric_digest(.02)),training_authorized=False,
        promotion_authorized=False)


def release_marker(old,new,source_head,launcher_sha):
    import re
    from hashlib import sha1
    from .qualification_admission import canonical
    require(sha1(b'blob '+str(len(old)).encode()+b'\0'+old).hexdigest()==ROOT_BLOB,'ROOT_PIN')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old
        and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    auth=marker_payload(source_head,launcher_sha)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'ROOT_DELTA')
    return auth


def release_admission(root,head):
    import re
    from pathlib import Path
    from .qualification_admission import git
    root=Path(root).resolve()
    require(re.fullmatch('[0-9a-f]{40}',head) and git(root,'rev-parse','HEAD').decode().strip()==head
        and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
        and not git(root,'status','--porcelain','--untracked-files=no'),'RELEASE_HEAD')
    parents=git(root,'rev-list','--parents','-n','1',head).decode().split()
    require(len(parents)==2 and parents[0]==head,'RELEASE_PARENT')
    source=parents[1]
    require(git(root,'diff','--name-only',source,head).decode().splitlines()==[ROOT]
        and git(root,'rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB,'ROOT_ONLY')
    require(git(root,'merge-base',SOURCE_BASE,source).decode().strip()==SOURCE_BASE,'SOURCE_LINEAGE')
    delta=git(root,'diff','--name-status',SOURCE_BASE,source).decode().splitlines()
    changes={}
    for line in delta:
        parts=line.split('\t')
        require(len(parts)==2 and parts[0] in ('A','M') and parts[1] in ALLOWED,'SOURCE_DELTA')
        changes[parts[1]]=parts[0]
    require(SOURCE_FILES<=set(changes) and changes[LAUNCHER]=='A','SOURCE_SCOPE')
    for name in SOURCE_FILES|{ROOT}:
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve()==p,'SOURCE_PATH')
        require(p.read_bytes()==git(root,'show',head+':'+name),'SOURCE_BYTES')
        if name.endswith('.py'):compile(p.read_bytes(),name,'exec')
    old=git(root,'show',source+':'+ROOT);new=(root/ROOT).read_bytes()
    auth=release_marker(old,new,source,file_digest(root/LAUNCHER))
    return auth,dict(source_head=source,source_delta=sorted(changes),bootstrap_blob=BOOTSTRAP_BLOB)


def diagnostic_storage(out):
    from pathlib import Path
    import shutil
    out=Path(out)
    allowed={'attempt.json':65536,'r6b4_trace.npz':TRACE_MAX_BYTES,'r6b4_raw.npy':RAW_MAX_BYTES,
        'r6b4_raw_manifest.json':65536,'report.json':256*1024,'stop.json':256*1024,
        'r6b4_lc_failure.npz':LC_FAILURE_MAX_BYTES}
    total=0
    for p in out.iterdir():
        require(p.name in allowed and p.is_file() and not p.is_symlink()
            and p.stat().st_size<=allowed[p.name],'DIAGNOSTIC_FILE')
        total+=p.stat().st_size
    require(total<=336*1024**2 and shutil.disk_usage(out).free>=2*1024**3,'DIAGNOSTIC_STORAGE')
    return total


def main(argv=None):
    """Future one-use zero-SGD route. No root authorization exists yet."""
    import argparse
    import os
    import shutil
    from pathlib import Path
    from . import production as p,qualification_admission as qa,edge_admission
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in
        (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
        and t.ssrpc_static_no_native(),'ENTRY')
    auth,evidence=release_admission(root,args.expected_head)
    bootstrap=held_bootstrap()
    require(t.ssrpc_static_no_native(),'PREFLIGHT_NATIVE')
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists()
        and not out.is_symlink() and shutil.disk_usage(out.parent).free>=2*1024**3+(336+17)*1024**2,'RESERVATION')
    out.mkdir(exist_ok=False)
    pin=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    # G1 is only the existing scheduler/DR lifetime selector, not an old
    # authorization. The private projected route selects exactly online128.
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
        training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
        r5f_attempted=False,r5f_scope=SCOPE.copy(),r5f_revision='G1',r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None,r6b4_numeric_approval=auth['numeric'])
    p._R5F_CONTEXT=ctx
    try:
        result=bootstrap(root,args,ctx,evidence)
        require(result['status'] in ('DIRECTIONAL_EVIDENCE_ONLY','DIAGNOSTIC_HOLD','DIAGNOSTIC_INCONCLUSIVE')
            and result['scope']==SCOPE and result['physical_transitions']==MAX_TRANSITIONS
            and result['optimizer_updates']==result['production_optimizer_updates']==result['normalizer_updates']==0
            and result['production_committed_rollouts']==0
            and result['training_authorized'] is result['promotion_authorized'] is False
            and result['typed_payload_unchanged'] is True and p.r5f_require_context(root) is ctx,'RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin,
            diagnostic_bytes_before_report=diagnostic_storage(out))
        digest=qa.write_once(out/'report.json',result)
        diagnostic_storage(out)
        print('CAP1_R6B4_RESULT '+digest,flush=True)
    except BaseException as exc:
        stop=dict(status='STOP',release_head=args.expected_head,
            attempt_sha256=pin,error=repr(exc)[:2048],training_authorized=False)
        if isinstance(exc,LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None


def transport_target_bound(layout,c):
    """Guard-adjusted piecewise-linear bound before any paired native step."""
    q,s,b,m=layout
    q=np.asarray(q,np.float64);s=float(s);b=np.asarray(b,np.float64)
    lo,hi,kl,ku,sl,su=(np.asarray(v,np.float64) for v in c[:6])
    oldlo=np.where(m!=0,np.clip((b[:,0]-q)/s,-1,1),-1.)
    oldhi=np.where(m!=0,np.clip((b[:,1]-q)/s,-1,1),1.)
    t=np.stack((-np.ones(29),np.ones(29),kl,ku,oldlo,oldhi))
    y=np.where(t<kl,lo+sl*(t+1),np.where(t>ku,hi-su*(1-t),t))
    ref=np.clip(t,oldlo,oldhi)
    # Bound arithmetic rounding separately; endpoints were inward calibrated.
    guard=8*np.finfo(np.float32).eps*np.maximum(1.,np.maximum(np.abs(q)+s,np.max(np.abs(b),axis=1)))
    return float(np.max(s*np.abs(y-ref)+guard))
