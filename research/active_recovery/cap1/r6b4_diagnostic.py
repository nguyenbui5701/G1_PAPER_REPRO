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
    b=x['boundary']; event=x['event']; done=x['terminal']|x['truncation']
    require(b[0].all() and np.array_equal(b[1:],done[:-1]) and not np.any(x['terminal']&x['truncation']),
            'TRACE_BOUNDARY')
    require(np.array_equal(x['episode'],np.cumsum(b,axis=0)-1)
            and np.all(x['age'][b]==0) and np.all(x['age'][1:][~b[1:]]==(x['age'][:-1]+1)[~b[1:]]),
            'TRACE_CHRONOLOGY')
    require(np.all((x['motion']>=0)&(x['motion']<6)) and np.array_equal(x['assigned'],b&~x['nominal'])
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
    out=[]; ids,_=online_identity()
    for lane in range(N):
        events=[]
        nominal_survived=bool(x['nominal'][0,lane] and not np.any((x['terminal']|x['truncation'])[:500,lane])
                              and not np.any(x['boundary'][1:500,lane]))
        nominal_full=nominal_survived and not np.any((x['timeout']|x['changed']|x['event'])[:500,lane])
        nominal_full=nominal_full and np.all(x['motion'][:500,lane]==x['motion'][0,lane])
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
                phase=int(x['phase'][t,lane]),dose=float(x['dose'][t,lane]),repeat=bool(x['repeat'][t,lane]),h10=h10,
                other_unsafe_h10=bool(np.any(other[t:end,lane])) if full else None))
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
        out.append(dict(lane=ids[lane],learning=lane>=64,events=events,
            first_status=first_status,first_reached=first_reached,nominal_full=bool(nominal_full),nominal_survived=nominal_survived,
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

def project_tick(jax,before,after,action,layout,native_model):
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
    nxt,out=transition()(jp,old,w,source)
    def exact(a,b):
        return a.shape==b.shape and a.dtype==b.dtype and bool(jp.all(jp.isfinite(a)&jp.isfinite(b)&(a==b)&
            ((jp.signbit(a)==jp.signbit(b)) if jp.issubdtype(a.dtype,jp.floating) else True)))
    require(all(exact(v,x[c.PREFIX+k]) for k,v in {**nxt,**{k:out[k] for k in c.OUTPUT}}.items())
            and exact(after.reward,out['delivered']) and not jp.any(out['bad']>0),'LC_ROW_REPLAY')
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
    return result,dict(live_ctrl_rows=int(jp.sum(live)),terminal_ctrl_unobserved=int(jp.sum(~live)),
        source_reconstruction_discordant=int(jp.sum(expected_ctrl!=causes[1])))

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
                success=sum(v['first_status']=='SUCCESS' for v in q),
                unsafe=sum(v['first_status']=='UNSAFE' for v in q),
                censored=sum(v['first_status']=='CENSORED' for v in q),
                not_reached=sum(v['first_status']=='NOT_REACHED' for v in q),
                incomplete=sum(v['first_status']=='INCOMPLETE' for v in q),
                events=len(events),strict_h10=sum(e['h10']=='SAFE' for e in events),
                full_h10=sum(e['h10']!='CENSORED' for e in events),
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

def read_pair_file(path,expected_sha):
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
    return compare_traces(*arms)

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
    with p.open('xb') as f:f.write(raw)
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
            and ctx.get('authorization',{}).get('id')=='H4IARL_CAP1_R6B4_GO'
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
            and isinstance(approved['sha256'],str) and len(approved['sha256'])==64,'NUMERIC_CONTEXT')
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
    first=same_state_witness(jax,pair,params,base.obs,jax.random.fold_in(local,0),layout)
    def make_act(net,policy):
        d=net.parametric_action_distribution
        def act(obs,key):
            a,x=policy(obs,key); z=x['raw_action']
            l=net.policy_network.apply(*params,obs); prob=d.log_prob(l,z)
            def same(u,v):
                return jp.all(jp.isfinite(u)&jp.isfinite(v)&(u==v)&(jp.signbit(u)==jp.signbit(v)))
            ok=same(a,d.postprocess(z))&same(prob,x['log_prob'])&jp.all(jp.isfinite(l))
            return a,ok
        return jax.jit(act)
    actors=[make_act(old,policy_ref),make_act(new,policy_candidate)]
    step=jax.jit(lambda state,action:wrapped.step(clone(state),action))
    traces=[{k:[] for k in TRACE_FIELDS} for _ in range(2)]
    witnesses=[dict(live_ctrl_rows=0,terminal_ctrl_unobserved=0,source_reconstruction_discordant=0) for _ in range(2)]
    for tick in range(TICKS):
        key=jax.random.fold_in(local,tick)
        for arm in (0,1):
            before=states[arm];action,ok=actors[arm](before.obs,key)
            require(bool(ok),'PAIR_ACTUAL_INFERENCE')
            after=p.r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(step(before,action)),'R6B4 step')
            row,w=project_tick(jax,before,after,action,layout,env.mjx_model)
            for k,v in row.items():traces[arm][k].append(v)
            for k,v in w.items():witnesses[arm][k]+=v
            states[arm]=after
        if tick==0 or (tick+1)%64==0 or tick+1==TICKS:
            print('CAP1_R6B4_PAIRED_TICK',tick+1,flush=True)
    require(identity()==frozen,'PAIR_FROZEN_M30')
    a,b=({k:np.stack(v,axis=0) for k,v in arm.items()} for arm in traces)
    pin,report=persist_pair(ctx['out']/'r6b4_trace.npz',a,b)
    return dict(report,trace_sha256=pin,parent_sha256=PARENT_SHA,
        typed_payload_unchanged=True,typed_payload_serialized_sha256=frozen,
        same_state=first,calibration_sha256=cal.digest,dr_fields=list(dr_fields),
        native_endpoint_witnesses=witnesses,optimizer_updates=0,normalizer_updates=0,
        production_committed_rollouts=0,qualification='DESCRIPTIVE_ONLY')
