"""Actual Transition contract, M30 projection, compact reduction and held generator."""
from . import config as c
from .state import exact
from .reward import transition

def source_row(xp,x):
    return dict(base=x['ptr_clear_delivered'],
        command=xp.stack([x['ptr_pre_native_'+str(j)] for j in range(3)],axis=-1),
        event=x['m463_event']==1,repeat=x['m463_repeat']==1,
        boundary=x['h4_boundary']==1,nominal=x['m463_no_push']==1,
        terminal=x['r12_terminal']==1,timeout=x['r12_timeout']==1,
        coherent=x['ptr_coherent']==1,live=x['ptr_pre_live']==1,
        motion=x['h4_motion'],direction=x['m463_direction'],tilt=x['ptr_tilt'])

def actual_batch(xp,data,before,after,before_done,after_done):
    from m463_instrument_brax import ptr_clear_actual_batch_contract
    x=data.extras['state_extras'];f=xp.float32;i=xp.int32
    sh=c.SHAPE
    if data.reward.shape!=sh or data.reward.dtype!=f:raise RuntimeError('IARL_BATCH_SCHEMA')
    values={}
    for k in (*c.WITNESS,*c.OUTPUT,*c.CARRY):
        v=x[c.PREFIX+k];tail=c.WITNESS.get(k,(8,) if k=='anchor' else ())
        dtype=i if k in c.INTS+c.INT_WITNESS+c.INT_OUTPUT else f
        if v.shape!=sh+tail or v.dtype!=dtype:
            raise RuntimeError(f'IARL_FIELD {k}: observed shape={v.shape}, dtype={v.dtype}; expected shape={sh+tail}, dtype={xp.dtype(dtype)}')
        values[k]=v
    base=x['ptr_clear_delivered']
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    old={}
    for k in c.CARRY:
        v=values[k];b=before[c.PREFIX+k];a=after[c.PREFIX+k]
        if b.shape!=v.shape[:1]+v.shape[2:] or a.shape!=b.shape or a.dtype!=v.dtype or b.dtype!=v.dtype:
            raise RuntimeError('IARL_CARRY_SCHEMA '+k)
        old[k]=xp.concatenate((b[:,None,...],v[:,:-1,...]),axis=1)
        q=exact(xp,v[:,-1,...],a)
        if q.ndim>1:q=xp.all(q,axis=-1)
        bad=bad|~q[:,None]
    source=source_row(xp,x)
    w={k:values[k] for k in c.WITNESS}
    # Native safety flags independently constrain the sampler witness.
    unsafe=(x['r12_joint_excess']>0)|(x['r12_ctrl_excess']>0)|(x['r12_force_excess']>0)|(x['r12_foot_foot']>0)
    bad=bad|((w['safe']==1)!=~unsafe)
    # The M30 clearance witness contains the same actual post foot centers.
    for j,leg in enumerate(('left','right')):
        for k,axis in enumerate(('x','y')):
            bad=bad|~exact(xp,w['post_sample'][...,2+8*j+k],x['ptr_clear_'+leg+'_'+axis])
    # Same retained native state between adjacent live transitions; reset
    # edges are exempt (physical AutoReset data changes, carry still audited).
    mismatch=xp.any(~exact(xp,w['pre_sample'][:,1:],w['post_sample'][:,:-1]),axis=-1)
    mismatch=mismatch&~source['boundary'][:,1:]&(data.discount[:,:-1]!=0)
    bad=bad|xp.concatenate((xp.zeros((sh[0],1),xp.bool_),mismatch),axis=1)
    # Pinned privileged observation contains exact pelvis gyro and linvel.
    # Check actual tracking metrics against same-row native observation on E.
    obs=data.next_observation['privileged_state']
    if obs.shape[:2]!=sh or obs.shape[-1]<115 or obs.dtype!=f:raise RuntimeError('IARL_TRACK_OBS_SCHEMA')
    u=source['command'];lin=xp.exp(-xp.sum((u[...,:2]-obs[...,112:114])**2,axis=-1)/f(.25))
    ang=f(.75)*xp.exp(-(u[...,2]-obs[...,105])**2/f(.25))
    bad=bad|((values['eligible']==1)&((xp.abs(lin-w['track_l'])>f(2e-6))|(xp.abs(ang-w['track_a'])>f(2e-6))))
    nxt,out=transition(xp,old,w,source)
    for k,v in {**nxt,**out}.items():
        q=exact(xp,v,values[k])
        if q.ndim>2:q=xp.all(q,axis=-1)
        bad=bad|~q
    bad=bad|(out['bad']>0)|~exact(xp,data.reward,out['delivered'])
    bad=bad|((out['eligible']==0)&~exact(xp,data.reward,base))
    return bad

def reduce(xp,reward,x,bad,valid):
    from m463_instrument_brax import ptr_clear_reduce
    base=x['ptr_clear_delivered'];out=ptr_clear_reduce(xp,base,x,bad,valid)
    v=lambda k:x[c.PREFIX+k]
    count=lambda m:xp.where(valid,xp.sum(m.astype(xp.float32)),xp.float32(0))
    total=lambda a:xp.where(valid,xp.sum(a),xp.float32(0))
    E=v('eligible')==1;net=v('delta')!=0
    # Explicit audited origin survives on the closing eligible row.
    kind=v('origin_kind');motion=v('origin_motion');side=v('origin_side')
    out.update(iarl_eligible=count(E),iarl_net=count(net),iarl_delta_sum=total(v('delta')),
        iarl_bad=count(v('bad')>0),iarl_forbidden=count(net&~E),
        iarl_open=count(v('opened')>0),iarl_close=count(v('closed')>0),iarl_restart=count(v('restarted')>0),
        iarl_committed=valid.astype(xp.float32),iarl_rejected=(~valid).astype(xp.float32),
        iarl_pending_delta=total(v('active')[:,-1]-v('before_active')[:,0]),
        iarl_chain_150=count(E&(v('chain_age')==150)),
        iarl_timeout=count((v('closed')==1)&(x['r12_timeout']==1)),
        iarl_fallback=count((x['m463_event']==1)&(x['m463_fallback']==1)),
        iarl_repeat_fallback=count((x['m463_repeat']==1)&(x['m463_repeat_side_fallback']==1)),
        iarl_unsafe_eligible=count(E&(v('safe')==0)),
        iarl_confirm=count(v('confirmed')>0),iarl_complete=count(v('complete_event')>0),
        iarl_positive_transfer=count((v('marginal_placement')>0)&(v('marginal_transfer')>0)),
        iarl_completion_credit=count(v('marginal_completion')>0))
    for k in c.COMPONENTS:
        m=v('marginal_'+k);d=v(k)
        for sign,mask in [('pos',m>0),('neg',m<0)]:
            out['iarl_'+k+'_'+sign]=count(mask)
        out['iarl_'+k+'_desired_pos']=count(d>0)
        out['iarl_'+k+'_desired_neg']=count(d<0)
        out['iarl_'+k+'_desired_sum']=total(d)
        out['iarl_'+k+'_marginal_sum']=total(m)
    for m in range(6):
        for k in (1,2):
            cell=E&(motion==m)&(kind==k)
            out[f'iarl_net_motion_{m}_kind_{k}']=count(cell&net)
            out[f'iarl_eligible_motion_{m}_kind_{k}']=count(cell)
            for age in (1,10,25,50,100):
                out[f'iarl_tail_{m}_{k}_{age}']=count(cell&(v('latest_age')==age))
    for j in range(1,7):out[f'iarl_side_{j}']=count(E&(side==j))
    for j in range(4):out[f'iarl_mode_{j}']=count(E&(v('mode')==j))
    for j in range(4):out[f'iarl_risk_{j}']=count(E&(xp.minimum(3,xp.floor(v('risk_post')*4))==j))
    return out

def make_held_source(raw):
    import m463_instrument_brax as b
    base,original=b.make_ptr_clear_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS
    cap="    ptr_before={k:state.info[k] for k in ('ptr_active','ptr_age','ptr_side','ptr_kind','ptr_motion','step')}\n"
    before="    r12_bad=ptr_clear_actual_batch_contract(jnp,data,{**r12_before,**ptr_before},state.info,ptr_before_done,state.done)\n"
    carry=tuple(c.PREFIX+k for k in c.CARRY)
    edits=(( "  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n","  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n"),
        (fmt(fields),fmt(fields+c.FIELDS)),
        ('from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce',
         'from research.active_recovery.instrumentation import actual_batch,reduce'),
        ("      if k.startswith(('r12_','ptr_')):\n","      if k.startswith(('r12_','ptr_','iarl_')):\n"),
        (cap,cap+"    iarl_before={k:state.info[k] for k in "+repr(carry)+"}\n"),
        (before,"    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)\n"),
        ('coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('m470_resume_expected_steps != 15728640','m470_resume_expected_steps != 25690112'),
        ("_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'",
         "_m470_sha(m470_raw).hexdigest() != '"+c.PARENT_SHA+"'"),
        ('total_steps != 25690112','total_steps != 35651584'))
    result=base
    for a,z in edits:result=b.h4c_once(result,a,z)
    back=result
    for a,z in reversed(edits):back=b.h4c_once(back,z,a)
    if back!=base or result.count("raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')")!=1:raise RuntimeError('IARL_GENERATOR_REVERSE')
    compile(result,'<IARL held>','exec')
    return result,original


def extension_actual_batch(xp,data,before,after,before_done,after_done,*,enabled,
                           rap_spec,rec_spec,episode_cap):
    """Held successor guard: preserve independent V1 audit and audit final reward.

    Do not route the historical generated trainer here. A distinct admission
    must bind this checker, fields, carry and ledger before any native SGD.
    """
    from .reward_extension import binding_replay
    x=data.extras['state_extras']
    # Check M30 and V1 exactly as before, on the stored V1 shadow reward.
    bad=actual_batch(xp,data._replace(reward=x[c.PREFIX+'delivered']),
                     before,after,before_done,after_done)
    v1={k:x[c.PREFIX+k] for k in c.OUTPUT}
    w={k:x[c.PREFIX+k] for k in c.WITNESS}
    return binding_replay(xp,data.reward,data.discount,data.observation['privileged_state'],
                          data.next_observation['privileged_state'],x,before,after,
                          v1,w,source_row(xp,x),x['r12_ctrl_excess'],bad,enabled=enabled,
                          rap_spec=rap_spec,rec_spec=rec_spec,episode_cap=episode_cap)


def extension_reduce(xp,reward,x,bad,valid):
    """Keep the accepted V1 ledger on V1 shadow; add compact extension counts."""
    from .ledger import reduce as v1_reduce
    from .reward_extension import EXT_PREFIX
    f=xp.float32
    out=v1_reduce(xp,x[c.PREFIX+'delivered'],x,bad,valid)
    v=lambda k:x[EXT_PREFIX+k]
    count=lambda mask:xp.where(valid,xp.sum(mask.astype(f)),f(0))
    total=lambda a:xp.where(valid,xp.sum(a),f(0))
    eligible=(x[c.PREFIX+'eligible']==1)&(x[c.PREFIX+'closed']==0)
    safe=eligible&(x[c.PREFIX+'safe']==1)&v('requested_ok')&v('valid')
    marginal=(reward-x[c.PREFIX+'delivered']).astype(f)
    new=dict(eligible=count(eligible),safe=count(safe),unsafe=count(eligible&~safe),
             rap_rows=count(v('rap')>0),rec_rows=count(v('rec')>0),
             desired_rows=count(v('desired')>0),actual_rows=count(marginal>0),
             zero_actual=count((v('desired')>0)&(marginal==0)),
             rap_sum=total(v('rap')),rec_sum=total(v('rec')),
             desired_sum=total(v('desired')),actual_sum=total(marginal),
             withheld_sum=total(v('rap')+v('rec')-v('desired')),
             rounding_sum=total(marginal-v('desired')),final_sum=total(reward))
    for m in range(6):
        for k in (1,2):
            cell=eligible&(x[c.PREFIX+'origin_motion']==m)&(x[c.PREFIX+'origin_kind']==k)
            new[f'eligible_{m}_{k}']=count(cell)
            new[f'safe_{m}_{k}']=count(cell&safe)
            new[f'actual_{m}_{k}']=count(cell&(marginal>0))
    out.update({EXT_PREFIX+k:v for k,v in new.items()})
    return out


def make_extension_held_source(raw, *, enabled, rap_spec, rec_spec, episode_cap):
    """Reversible generated-source projection; ALWAYS execution-held.

    Explicit reference specs only; no defaults, authorization, parent selection,
    callback/report acceptance or runtime routing. Original generator unchanged.
    """
    import math
    import numpy as np
    import m463_instrument_brax as b
    from .reward_extension import binding_fields,RAPSpec,RecoverySpec
    if (type(enabled) is not bool or type(rap_spec) is not RAPSpec
            or type(rec_spec) is not RecoverySpec or not math.isfinite(episode_cap)
            or not 1e-9<=episode_cap<=1):
        raise ValueError('EXT_HELD_SPEC')
    base,original=make_held_source(raw)
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS
    ext=tuple(binding_fields(np))
    fmt=lambda fs:"extra_fields=('truncation', "+', '.join(repr(k) for k in fs)+'),'
    old_import='from research.active_recovery.instrumentation import actual_batch,reduce'
    line=next(v for v in base.splitlines() if old_import in v)
    indent=line[:len(line)-len(line.lstrip())]
    rp=tuple(float(v) for v in vars(rap_spec).values())
    rc=tuple(int(v) if k=='tail_ticks' else float(v) for k,v in vars(rec_spec).items())
    new_import=('from research.active_recovery.instrumentation import extension_actual_batch,extension_reduce as reduce\n'+indent+
        'from research.active_recovery.reward_extension import RAPSpec,RecoverySpec\n'+indent+
        'from functools import partial as _ext_partial\n'+indent+
        f'actual_batch=_ext_partial(extension_actual_batch,enabled={enabled!r},rap_spec=RAPSpec{rp!r},rec_spec=RecoverySpec{rc!r},episode_cap={float(episode_cap)!r})')
    prior="    iarl_before={k:state.info[k] for k in "+repr(tuple(c.PREFIX+k for k in c.CARRY))+"}\n"
    audit="    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)\n"
    edits=(("  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n","  raise RuntimeError('IARL_EXTENSION_GENERATED_EXECUTION_HOLD')\n"),
           (fmt(fields),fmt(fields+ext)),(old_import,new_import),
           ("      if k.startswith(('r12_','ptr_','iarl_')):\n","      if k.startswith(('r12_','ptr_','iarl_','iarlex_')):\n"),
           (prior,prior+"    iarlex_before={k:state.info[k] for k in "+repr(ext)+"}\n"),
           (audit,audit.replace('**iarl_before}','**iarl_before,**iarlex_before}')))
    result=base
    for a,z in edits:result=b.h4c_once(result,a,z)
    back=result
    for a,z in reversed(edits):back=b.h4c_once(back,z,a)
    if back!=base or result.count("raise RuntimeError('IARL_EXTENSION_GENERATED_EXECUTION_HOLD')")!=1:
        raise RuntimeError('EXT_GENERATOR_REVERSE')
    compile(result,'<IARL extension held>','exec')
    return result,original


def nq1_evidence(jax,xp,ppo_network,training_state,data,before,after,before_done,after_done,
                 key_sgd,*,gamma,scaling,gae_lambda,normalize_advantage,environment_finite,**spec):
    """One actual Transition batch, read-only frozen-parent GAE and bounded sample.
    Only for the separate held zero-update projection; not a PPO update.
    """
    from brax.training.agents.ppo import losses
    from .reward_extension import EXT_PREFIX
    if (data.reward.shape!=c.SHAPE or data.observation['state'].shape!=c.SHAPE+(103,)
            or data.action.shape!=c.SHAPE+(29,) or gamma!=.98 or scaling!=.1
            or gae_lambda!=.95 or normalize_advantage is not True):
        raise RuntimeError('NQ1_EFFECTIVE_CONFIG')
    bad=extension_actual_batch(xp,data,before,after,before_done,after_done,**spec)
    x=data.extras['state_extras'];base=x[c.PREFIX+'delivered']
    finite=xp.asarray(True)
    for leaf in jax.tree_util.tree_leaves((data,training_state)):
        finite=finite&xp.all(xp.isfinite(leaf))
    valid=~xp.any(bad)&finite&environment_finite
    # Same first SGD permutation and minibatch layout, without updating the
    # normalizer/critic/optimizer or taking a gradient. Parent normalizer fixed.
    _,key_perm,_=jax.random.split(key_sgd,3)
    ids=jax.random.permutation(key_perm,xp.arange(c.SHAPE[0])).reshape(8,1024)
    value=ppo_network.value_network.apply
    def one(index):
        obs=jax.tree_util.tree_map(lambda a:xp.swapaxes(a[index],0,1),data.observation)
        terminal=jax.tree_util.tree_map(lambda a:a[index,-1],data.next_observation)
        val=value(training_state.normalizer_params,training_state.params.value,obs)
        boot=value(training_state.normalizer_params,training_state.params.value,terminal)
        trunc=xp.swapaxes(x['truncation'][index],0,1)
        term=(1-xp.swapaxes(data.discount[index],0,1))*(1-trunc)
        def gae(r):
            return losses.compute_gae(truncation=trunc,termination=term,
                rewards=xp.swapaxes(r[index],0,1)*scaling,values=val,
                bootstrap_value=boot,lambda_=gae_lambda,discount=gamma)
        v0,a0=gae(base);v1,a1=gae(data.reward)
        z=lambda a:(a-a.mean())/(a.std()+1e-8)
        av=a1-a0;nv=z(a1)-z(a0)
        return xp.stack((xp.max(xp.abs(v1-v0)),xp.max(xp.abs(av)),
                         xp.max(xp.abs(nv)),xp.sqrt(xp.mean(nv*nv)),
                         xp.sum((av!=0).astype(xp.float32)),
                         xp.sum((nv!=0).astype(xp.float32)),
                         xp.all(xp.isfinite(v0)&xp.isfinite(v1)&xp.isfinite(a0)&xp.isfinite(a1)).astype(xp.float32)))
    gae=jax.lax.map(one,ids)
    valid=valid&xp.all(xp.isfinite(gae))&xp.all(gae[:,6]==1)
    # Fixed 64 lane IDs, independent of outcome; actual privileged and actor
    # observations only. Terminal next observation may be AutoReset.
    lanes=xp.arange(0,c.SHAPE[0],128,dtype=xp.int32)
    sample={k:x[k][lanes] for k in ('m463_event','m463_repeat','m463_direction','m463_magnitude',
        'h4_motion','h4_boundary','h4_refresh','r12_terminal','r12_timeout',
        'r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot',
        'iarl_pre_sample','iarl_post_sample','iarl_safe','iarl_pre_valid','iarl_post_valid',
        'iarl_risk_pre','iarl_risk_post','iarl_eligible','iarl_complete_event',
        EXT_PREFIX+'rap',EXT_PREFIX+'rec',EXT_PREFIX+'desired')}
    from .nq1_core import PHYS
    sample.update({k:x[k][lanes] for k in PHYS})
    sample.update(actor=data.observation['state'][lanes],action=data.action[lanes],
        pre_physical=data.observation['privileged_state'][lanes,:,103:115],
        post_physical=data.next_observation['privileged_state'][lanes,:,103:115],
        reward=data.reward[lanes],v1_reward=base[lanes],discount=data.discount[lanes])
    return dict(valid=valid,bad_rows=xp.sum(bad.astype(xp.int32)),gae=gae,lanes=lanes,
                ledger=extension_reduce(xp,data.reward,x,bad,valid),sample=sample)

def make_nq1_held_source(raw,**spec):
    """Read-only actual unroll projection, using the existing R7 diagnostic pattern.
    Hard HOLD is retained. No optimizer/normalizer update, eval or checkpoint.
    """
    import m463_instrument_brax as b
    from .nq1_core import PHYS
    from .reward_extension import binding_fields
    import numpy as np
    base,original=make_extension_held_source(raw,**spec)
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS+tuple(binding_fields(np))
    fmt=lambda fs:"extra_fields=('truncation', "+', '.join(repr(k) for k in fs)+'),'
    original_base=base
    base=b.h4c_once(base,fmt(fields),fmt(fields+tuple(PHYS)))
    if b.h4c_once(base,fmt(fields+tuple(PHYS)),fmt(fields))!=original_base:
        raise RuntimeError('NQ1_PHYSICAL_FIELDS_REVERSE')
    def section(a,z):
        if base.count(a)!=1 or base.count(z)!=1 or base.index(a)>=base.index(z):
            raise RuntimeError('NQ1_GENERATOR_ANCHOR '+a[:80])
        return base[base.index(a):base.index(z)]
    remove=section('  gradient_update_fn = gradients.gradient_update_fn(','  def training_step(')
    tail=section('    from research.active_recovery.instrumentation import extension_actual_batch,extension_reduce as reduce\n',
                 '  if (num_training_steps_per_epoch != 19 or num_evals != 3')
    last=base.index("  if not eval_env:\n",base.index("  h4x_audit_fn('initial',"))
    rest=base[last:]
    # Retain the exact generated checker spec imports/partial in the tail by
    # taking their existing four lines, not reintroducing a different contract.
    prefix=tail.splitlines(keepends=True)[:4]
    if len(prefix)!=4 or 'actual_batch=_ext_partial' not in prefix[3]:
        raise RuntimeError('NQ1_SPEC_ANCHOR')
    diagnostic=''.join(prefix)+"""    from research.active_recovery.instrumentation import nq1_evidence
    evidence=nq1_evidence(jax,jnp,ppo_network,training_state,data,
        {**r12_before,**ptr_before,**iarl_before,**iarlex_before},state.info,
        ptr_before_done,state.done,key_sgd,gamma=discounting,scaling=reward_scaling,
        gae_lambda=gae_lambda,normalize_advantage=normalize_advantage,
        environment_finite=pre_environment_finite&h4x_dynamic_finite(state),**actual_batch.keywords)
    return (training_state,state,new_key),evidence

  diagnostic_step=jax.pmap(training_step,axis_name=_PMAP_AXIS_NAME,in_axes=(0,None))

"""
    final="""  epoch_key, local_key = jax.random.split(local_key)
  epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
  h4x_audit_fn('epoch', keys=epoch_keys, local_key=local_key,
                training_state=training_state, env_state=env_state)
  carry=_strip_weak_type((training_state,env_state,epoch_keys))
  for nq1_index in range(6):
    carry,evidence=diagnostic_step(carry,None)
    evidence=jax.device_get(_unpmap(evidence))
    h4x_audit_fn('extension_nq1_unroll',index=nq1_index+1,evidence=evidence,
        training_state=carry[0],collected=(nq1_index+1)*262144,
        optimizer_updates=0,normalizer_updates=0)
    if not bool(evidence['valid']):
      raise RuntimeError('NQ1_INVALID_ACTUAL_BATCH')
  raise RuntimeError('IARL_EXTENSION_NQ1_TERMINAL_HOLD')
"""
    before='    training_state, state, key = carry\n'
    edits=((remove+'  def training_step(','  def training_step('),(tail,diagnostic),(rest,final),
           (before,before+'    pre_environment_finite=h4x_dynamic_finite(state)\n'))
    result=base
    for old,new in edits:result=b.h4c_once(result,old,new)
    back=result
    for old,new in reversed(edits):back=b.h4c_once(back,new,old)
    if back!=base or result.count("raise RuntimeError('IARL_EXTENSION_GENERATED_EXECUTION_HOLD')")!=1:
        raise RuntimeError('NQ1_REVERSE_OR_HOLD')
    if any(k in result for k in ('gradient_update_fn(', 'running_statistics.update (','running_statistics.update(',
                                 'evaluator.run_evaluation(', 'm470_state_checkpoint_fn(current_step')):
        raise RuntimeError('NQ1_FORBIDDEN_PATH')
    compile(result,'<IARL NQ1 held>','exec')
    return result,original


# V1-UH: held read-only qualification kernels. Not called by NQ1/R4.
def uh_shadow_batch(jax, xp, x, before, watermark, *, advance):
    """Isolated U0 and H-budget rewards on exact V1 Transition witnesses.

    watermark is a diagnostic-only per-lane carry, initialized at the typed
    reset edge and preserved across unrolls. Never replace data.reward.
    The existing actual_batch checker is mandatory before using this result.
    """
    import math
    from .state import exact
    if not math.isfinite(advance) or not 0 < advance < c.COMPLETE:
        raise ValueError('UH_ADVANCE')
    f, i = xp.float32, xp.int32
    v = lambda k: x[c.PREFIX+k]
    base = v('base'); E = v('eligible') == 1; safe = v('safe') == 1
    boundary = x['h4_boundary'] == 1
    if (base.ndim != 2 or base.dtype != f or watermark.shape != base.shape[:1]
            or watermark.dtype != i):
        raise ValueError('UH_BATCH_SCHEMA')
    def prior(k):
        return xp.concatenate((before[c.PREFIX+k][:,None],v(k)[:,:-1]),axis=1)
    old_stable = xp.where(boundary,i(0),prior('stable'))
    paid = xp.where(boundary,False,prior('completed')==1)
    done = v('complete_event')==1
    gates = (safe, v('mode')!=0, v('risk_post')<=f(.20), x['ptr_tilt']<=f(15),
             v('track_l')>=xp.exp(f(-.20**2/.25)),
             v('track_a')>=f(.75)*xp.exp(f(-.30**2/.25)))
    good=E
    for gate in gates: good=good&gate
    streak=xp.where(good,old_stable+i(1),i(0))
    expected_done=good&(v('latest_age')>=c.STABLE)&(streak>=c.STABLE)
    keep=E&~expected_done&(v('latest_age')<c.WINDOW)&(v('chain_age')<c.CHAIN)
    good_h=xp.all((done==expected_done)&(v('stable')==xp.where(keep,streak,i(0)))
                  &(v('completed')==(paid|done).astype(i))
                  &exact(xp,v('completion'),xp.where(done&~paid,f(c.COMPLETE),f(0))))
    def one(m, row):
        n,prev,eligible,safe_row,finished,was_paid,reset=row
        valid=(reset|(((m==c.STABLE)==was_paid)&(m>=prev)))&(m>=0)&(m<=c.STABLE)
        m=xp.where(reset,i(0),m)
        active=eligible&safe_row&~was_paid&~reset
        novel=xp.where(active&~finished,xp.maximum(n-m,i(0)),i(0))
        early=novel.astype(f)*f(advance/c.STABLE)
        finish=xp.where(active&finished,f(c.COMPLETE)-m.astype(f)*f(advance/c.STABLE),f(0))
        valid=valid&(~(active&finished)|(m==c.STABLE-1))
        nxt=xp.where(active&finished,i(c.STABLE),m+novel)
        return nxt,(early+finish,valid)
    rows=(v('stable'),old_stable,E,safe,done,paid,boundary)
    final,(h,valid)=jax.lax.scan(one,watermark,tuple(xp.swapaxes(a,0,1) for a in rows))
    h=xp.swapaxes(h,0,1)
    components=tuple(v(k) for k in c.COMPONENTS)
    def compose(parts):
        acc=xp.zeros_like(base)
        for a in parts: acc=(acc+a).astype(f)
        return xp.where(E&(acc!=0),base+acc,base).astype(f)
    actual=compose(components)
    u0=compose((*components[:3],xp.zeros_like(base),components[4]))
    hb=compose((*components[:4],h))
    both=compose((*components[:3],xp.zeros_like(base),h))
    ok=good_h&xp.all(valid)&xp.all(exact(xp,actual,v('delivered')))&xp.all(components[3]<=0)
    ok=ok&xp.all(xp.isfinite(u0)&xp.isfinite(hb)&xp.isfinite(both))&xp.all(u0>=actual)
    ok=ok&xp.all(E| (exact(xp,u0,actual)&exact(xp,hb,actual)&exact(xp,both,actual)))&xp.all((h==0)|(E&safe))
    # All blockers are measured independently; overlap is intentional.
    blockers=xp.stack(tuple(E&~gate for gate in gates),axis=-1)
    return dict(valid=ok,u0=u0,h_budget=hb,combined=both,h_credit=h,watermark=final,
                blockers=blockers,completion_suppressed=done&paid,
                stable_before=old_stable,paid_before=paid)


def uh_signed_gae(jax,xp,ppo_network,training_state,data,key_sgd,shadow,*,
                  compute_gae,gamma,scaling,gae_lambda,normalize_advantage,include_combined=False):
    """Fixed-critic comparison in original first-SGD minibatch order.

    compute_gae must be the pinned Brax losses.compute_gae at native admission.
    Return signed deltas in original lane/tick order, not an optimizer update.
    """
    if (data.reward.shape!=c.SHAPE or gamma!=.98 or scaling!=.1 or
            gae_lambda!=.95 or normalize_advantage is not True):
        raise ValueError('UH_GAE_CONFIG')
    x=data.extras['state_extras'];base=x[c.PREFIX+'delivered']
    _,key_perm,_=jax.random.split(key_sgd,3)
    ids=jax.random.permutation(key_perm,xp.arange(c.SHAPE[0])).reshape(8,1024)
    value=ppo_network.value_network.apply
    def one(index):
        obs=jax.tree_util.tree_map(lambda a:xp.swapaxes(a[index],0,1),data.observation)
        terminal=jax.tree_util.tree_map(lambda a:a[index,-1],data.next_observation)
        val=value(training_state.normalizer_params,training_state.params.value,obs)
        boot=value(training_state.normalizer_params,training_state.params.value,terminal)
        trunc=xp.swapaxes(x['truncation'][index],0,1)
        term=(1-xp.swapaxes(data.discount[index],0,1))*(1-trunc)
        def gae(r):
            return compute_gae(truncation=trunc,termination=term,
                rewards=xp.swapaxes(r[index],0,1)*scaling,values=val,
                bootstrap_value=boot,lambda_=gae_lambda,discount=gamma)
        v0,a0=gae(base);vu,au=gae(shadow['u0']);vh,ah=gae(shadow['h_budget'])
        z=lambda a:(a-a.mean())/(a.std()+1e-8)
        vals=(a0,z(a0),au-a0,z(au)-z(a0),ah-a0,z(ah)-z(a0),vu-v0,vh-v0)
        if include_combined:
            vb,ab=gae(shadow['combined'])
            vals+= (ab-a0,z(ab)-z(a0),vb-v0)
        signed=xp.stack(tuple(xp.swapaxes(a,0,1) for a in vals),axis=-1)
        if include_combined:
            stats=xp.stack(tuple(xp.stack((a.mean(),a.std())) for a in (a0,au,ah,ab)))
            return signed,xp.swapaxes(val,0,1),boot,stats
        return signed
    packed=jax.lax.map(one,ids)
    # Each row index is unique; inverse permutation restores physical lane IDs.
    inv=xp.argsort(ids.reshape(-1))
    if include_combined:
        signed,val,boot,stats=packed
        result=signed.reshape(c.SHAPE+(11,))[inv]
        values=val.reshape(c.SHAPE)[inv]
        bootstrap=boot.reshape((c.SHAPE[0],))[inv]
        batch_id=(inv//1024).astype(xp.int32)
        valid=shadow['valid']&xp.all(xp.isfinite(result))&xp.all(xp.isfinite(values))&xp.all(xp.isfinite(bootstrap))&xp.all(xp.isfinite(stats))
        return dict(valid=valid,signed=result,values=values,bootstrap=bootstrap,
                    batch_id=batch_id,stats=stats)
    result=packed.reshape(c.SHAPE+(8,))[inv]
    return dict(valid=shadow['valid']&xp.all(xp.isfinite(result)),signed=result)


def uh_native_evidence(jax,xp,ppo_network,training_state,data,before,after,before_done,after_done,
                       key_sgd,*,gamma,scaling,gae_lambda,normalize_advantage,
                       environment_finite,watermark,**spec):
    """V1-only actual native batch; alternatives are read-only shadow rewards."""
    from brax.training.agents.ppo import losses
    from . import nq1_core as n
    from .state import exact
    if spec['enabled'] is not False:
        raise RuntimeError('UH_EXTENSION_MUST_BE_DISABLED')
    x=data.extras['state_extras'];base=x['iarl_delivered']
    bad=extension_actual_batch(xp,data,before,after,before_done,after_done,**spec)
    bad=bad|~exact(xp,data.reward,base)|~x['uh_valid']|~x['uh_target_ctrl_match']
    for a,r,m,flag in (('uh_ctrl','uh_ctrl_range','uh_ctrl_limited','r12_ctrl_excess'),
                       ('uh_joint','uh_joint_range','uh_joint_limited','r12_joint_excess')):
        value,limits,mask=x[a],x[r],x[m];lo,hi=limits[...,0],limits[...,1]
        metadata=xp.all(xp.isfinite(value)&xp.isfinite(lo)&xp.isfinite(hi)&
                        ((mask==0)|(mask==1))&((mask==0)|(lo<=hi)),axis=-1)
        excess=xp.any((mask!=0)&((value<lo)|(value>hi)),axis=-1)
        bad=bad|~metadata|(excess!=(x[flag]==1))
    bad=bad|~xp.all(exact(xp,x['uh_targets'],x['uh_ctrl']),axis=-1)
    shadow=uh_shadow_batch(jax,xp,x,before,watermark,advance=n.UH_ADVANCE)
    gae=uh_signed_gae(jax,xp,ppo_network,training_state,data,key_sgd,shadow,
        compute_gae=losses.compute_gae,gamma=gamma,scaling=scaling,gae_lambda=gae_lambda,
        normalize_advantage=normalize_advantage,include_combined=True)
    finite=xp.asarray(True)
    for leaf in jax.tree_util.tree_leaves((data,training_state)):
        finite=finite&xp.all(xp.isfinite(leaf))
    valid=~xp.any(bad)&finite&environment_finite&gae['valid']
    ledger=extension_reduce(xp,data.reward,x,bad,valid)
    E=x['iarl_eligible']==1;safe=x['iarl_safe']==1;nominal=x['m463_no_push']==1
    masks=(nominal,~nominal&E&safe,~nominal&E&~safe,~nominal&~E)
    f=xp.float32
    for label,mask in zip(n.UH_STRATA,masks):
        ledger['uh_'+label+'_rows']=xp.sum(mask.astype(f))
        for name,k,l,reward in (('u0',2,3,shadow['u0']),('h',4,5,shadow['h_budget']),
                                ('both',8,9,shadow['combined'])):
            for suffix,val in (('reward_delta',reward-base),('raw_delta',gae['signed'][...,k]),
                               ('norm_delta',gae['signed'][...,l])):
                ledger['uh_'+label+'_'+name+'_'+suffix+'_sum']=xp.sum(xp.where(mask,val,f(0)))
                ledger['uh_'+label+'_'+name+'_'+suffix+'_positive']=xp.sum((mask&(val>0)).astype(f))
    lanes=xp.arange(0,c.SHAPE[0],128,dtype=xp.int32)
    sample={k:x[k][lanes] for k in n.UH_X_FIELDS}
    sample.update(actor=data.observation['state'][lanes],action=data.action[lanes],
        pre_physical=data.observation['privileged_state'][lanes,:,103:115],
        post_physical=data.next_observation['privileged_state'][lanes,:,103:115],
        reward=data.reward[lanes],v1_reward=base[lanes],discount=data.discount[lanes],
        uh_u0=shadow['u0'][lanes],uh_h_budget=shadow['h_budget'][lanes],
        uh_combined=shadow['combined'][lanes],uh_h_credit=shadow['h_credit'][lanes],
        uh_blockers=shadow['blockers'][lanes],uh_completion_suppressed=shadow['completion_suppressed'][lanes],
        uh_stable_before=shadow['stable_before'][lanes],uh_paid_before=shadow['paid_before'][lanes],
        uh_signed=gae['signed'][lanes],uh_values=gae['values'][lanes])
    return dict(valid=valid,bad_rows=xp.sum(bad.astype(xp.int32)),lanes=lanes,ledger=ledger,sample=sample,
                watermark=shadow['watermark'],watermark_before=watermark,
                gae_bootstrap=gae['bootstrap'][lanes],gae_batch_id=gae['batch_id'][lanes],gae_stats=gae['stats'])


def uh_project_generated(source):
    """Reversible opt-in projection of the already qualified NQ1 generator."""
    import ast
    from .nq1_core import UH_CONTROL
    line=[l for l in source.splitlines(keepends=True) if l.lstrip().startswith('extra_fields=(')]
    if len(line)!=1 or not line[0].endswith(',\n'):
        raise RuntimeError('UH_FIELDS_ANCHOR')
    old_fields=line[0]
    indent=old_fields[:len(old_fields)-len(old_fields.lstrip())]
    fields=ast.literal_eval(old_fields.strip()[len('extra_fields='):-1])
    if type(fields) is not tuple or set(fields)&set(UH_CONTROL):
        raise RuntimeError('UH_FIELDS_SCHEMA')
    new_fields=indent+'extra_fields=('+', '.join(repr(k) for k in fields+tuple(UH_CONTROL))+'),\n'
    edits=((old_fields,new_fields),
           ('    training_state, state, key = carry\n','    training_state, state, key, watermark = carry\n'),
           ('actual_batch=_ext_partial(extension_actual_batch,enabled=True,',
            'actual_batch=_ext_partial(extension_actual_batch,enabled=False,'),
           ('from research.active_recovery.instrumentation import nq1_evidence\n    evidence=nq1_evidence(',
            'from research.active_recovery.instrumentation import uh_native_evidence\n    evidence=uh_native_evidence('),
           ('environment_finite=pre_environment_finite&h4x_dynamic_finite(state),**actual_batch.keywords)',
            'environment_finite=pre_environment_finite&h4x_dynamic_finite(state),watermark=watermark,**actual_batch.keywords)'),
           ('return (training_state,state,new_key),evidence','return (training_state,state,new_key,evidence[\'watermark\']),evidence'),
           ('carry=_strip_weak_type((training_state,env_state,epoch_keys))',
            'carry=_strip_weak_type((training_state,env_state,epoch_keys,jnp.zeros((local_devices_to_use,8192),jnp.int32)))'))
    result=source
    for old,new in edits:
        if result.count(old)!=1:raise RuntimeError('UH_GENERATOR_ANCHOR '+old[:70])
        result=result.replace(old,new)
    back=result
    for old,new in reversed(edits):
        if back.count(new)!=1:raise RuntimeError('UH_REVERSE_ANCHOR '+new[:70])
        back=back.replace(new,old)
    if back!=source:raise RuntimeError('UH_GENERATOR_REVERSE')
    if any(k in result for k in ('gradient_update_fn(', 'running_statistics.update(', 'evaluator.run_evaluation(')):
        raise RuntimeError('UH_FORBIDDEN_PATH')
    compile(result,'<V1-UH projection>','exec')
    return result


# Distinct, hard-held production projection. Q1 and original V1 remain unchanged.
def uhp_actual_batch(jax,xp,data,before,after,before_done,after_done):
    from .reward import uhp_fields,uhp_row
    x=data.extras['state_extras'];sh=c.SHAPE
    if data.reward.shape!=sh or data.reward.dtype!=xp.float32:
        raise RuntimeError('UHP_REWARD_SCHEMA')
    bad=actual_batch(xp,data._replace(reward=x['iarl_delivered']),before,after,before_done,after_done)
    for k,v in uhp_fields(xp).items():
        a,b,z=before[k],after[k],x[k]
        if a.shape!=sh[:1] or b.shape!=a.shape or z.shape!=sh or any(q.dtype!=v.dtype for q in (a,b,z)):
            raise RuntimeError('UHP_FIELD_SCHEMA '+k)
        bad=bad|~exact(xp,z[:,-1],b)[:,None]
    prior=lambda k:xp.concatenate((before[k][:,None],x[k][:,:-1]),axis=1)
    q=uhp_row(xp,x,prior('uhp_watermark'),prior('iarl_stable'),prior('iarl_completed')==1,advance=.01)
    for k,a in q.items():
        bad=bad|~exact(xp,x[k],a)
    # Independent full-trajectory replay using the qualified Q1 scan.
    shadow=uh_shadow_batch(jax,xp,x,before,before['uhp_watermark'],advance=.01)
    bad=bad|~shadow['valid']|~x['uhp_valid']|~q['uhp_valid']
    bad=bad|~exact(xp,x['uhp_credit'],shadow['h_credit'])|~exact(xp,data.reward,shadow['h_budget'])
    bad=bad|~exact(xp,data.reward,x['uhp_delivered'])|~exact(xp,after['uhp_watermark'],shadow['watermark'])[:,None]
    return bad


def uhp_reduce(xp,reward,x,bad,valid):
    """Keep historical V1 ledger semantics; record actual candidate separately."""
    from .ledger import reduce as v1_reduce
    f=xp.float32;v1=x['iarl_delivered'];h=x['uhp_credit'];d=reward-v1
    out=v1_reduce(xp,v1,x,bad,valid)
    count=lambda m:xp.where(valid,xp.sum(m.astype(f)),f(0))
    total=lambda a:xp.where(valid,xp.sum(a),f(0))
    done=x['iarl_complete_event']==1
    E=x['iarl_eligible']==1; base=x['iarl_base'];acc=xp.zeros_like(base)
    for k in ('stability','placement','transfer','priority'):
        acc=(acc+x['iarl_'+k]).astype(f)
    prefix=xp.where(E&(acc!=0),base+acc,base).astype(f)
    marginal=reward-prefix;net=reward!=base
    out.update(uhp_early_marginal=count((h>0)&~done&(marginal>0)),
               uhp_finish_marginal=count((h>0)&done&(marginal>0)),uhp_net=count(net))
    for m in range(6):
        for k in (1,2):
            out[f'uhp_net_motion_{m}_{k}']=count(net&E&(x['iarl_origin_motion']==m)&(x['iarl_origin_kind']==k))
    out.update(uhp_early=count((h>0)&~done),uhp_finish=count((h>0)&done),
        uhp_credit_sum=total(h),uhp_unsafe=count((h>0)&(x['iarl_safe']!=1)),
        uhp_forbidden=count((d!=0)&(x['iarl_eligible']!=1)),
        uhp_delta_pos=count(d>0),uhp_delta_neg=count(d<0),uhp_delta_sum=total(d),
        uhp_delta_abs_sum=total(xp.abs(d)),uhp_final_sum=total(reward),
        uhp_final_abs_sum=total(xp.abs(reward)))
    return out


def make_uhp_held_source(raw):
    """Reversible V1 PPO projection; executable guard intentionally not lifted."""
    from .reward import UHP_FIELDS
    from .binding import patch
    import m463_instrument_brax as b
    held,original=make_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS
    cap="    iarl_before={k:state.info[k] for k in "+repr(tuple(c.PREFIX+k for k in c.CARRY))+"}\n"
    old="    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)\n"
    result=patch(held,(
        ("  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n","  raise RuntimeError('IARL_H_BUDGET_GENERATED_EXECUTION_HOLD')\n"),
        (fmt(fields),fmt(fields+UHP_FIELDS)),
        (cap,cap+"    uhp_before={k:state.info[k] for k in "+repr(UHP_FIELDS)+"}\n"),
        ('from research.active_recovery.instrumentation import actual_batch,reduce',
         'from research.active_recovery.instrumentation import uhp_actual_batch,uhp_reduce'),
        (old,"    r12_bad=uhp_actual_batch(jax,jnp,data,{**r12_before,**ptr_before,**iarl_before,**uhp_before},state.info,ptr_before_done,state.done)\n"),
        ('coverage.update(reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(uhp_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ("      if k.startswith(('r12_','ptr_','iarl_')):\n","      if k.startswith(('r12_','ptr_','iarl_','uhp_')):\n")))
    compile(result,'<IARL H-budget held>','exec')
    return result,original
