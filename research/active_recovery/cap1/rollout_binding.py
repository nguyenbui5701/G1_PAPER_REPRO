"""CAP1 held LC1 callsite binding. No native dispatch or checkpoint I/O."""
from typing import NamedTuple
from functools import partial
import jax
import jax.numpy as jnp


class Sidecar(NamedTuple):
    head: object
    scale: object
    rollouts: object
    census: object
    first_epoch: object
    tiers: object
    epoch_started: object
    sparse_seen: object


FLAGS = ('m463_event','h4_boundary','r12_terminal','r12_timeout',
         'h4_changed','h4_refresh','h4_command_mismatch')



def validate_training_wrapper(wrapped, environment, wrap_fn, randomization_fn,
                              episode_length, action_repeat, num_envs):
    """Exact production DR/AutoReset chain before the original native reset.

    No extra wrapper, reset, random draw or physical transition. Source
    identity and chain checks are prerequisites, not native equivalence proof.
    """
    import hashlib
    import inspect
    from pathlib import Path
    from mujoco_playground._src import wrapper
    from brax.envs.wrappers import training
    def blob(module):
        raw=Path(inspect.getfile(module)).read_bytes()
        return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if (blob(wrapper)!='62e2823b80b692befe29e4640d0b7a816e52271c'
            or blob(training)!='2c09c8268a29d14c832dd07050575e4541ee98af'):
        raise ValueError('CAP1_WRAPPER_SOURCE')
    if (wrap_fn is not wrapper.wrap_for_brax_training or not callable(randomization_fn)
            or type(wrapped) is not wrapper.BraxAutoResetWrapper
            or type(wrapped.env) is not training.EpisodeWrapper
            or type(wrapped.env.env) is not wrapper.BraxDomainRandomizationVmapWrapper):
        raise ValueError('CAP1_WRAPPER_CHAIN')
    episode=wrapped.env
    dr=episode.env
    if (dr.env is not environment or wrapped.unwrapped is not environment
            or episode.episode_length!=episode_length or episode.action_repeat!=action_repeat
            or action_repeat!=1 or num_envs!=8192):
        raise ValueError('CAP1_WRAPPER_CONFIG')
    # The actual DR wrapper owns the randomized model and its vmap axes.
    # Verify each mapped leaf without materializing or re-randomizing the model.
    axes,tree=jax.tree_util.tree_flatten(dr._in_axes,is_leaf=lambda x:x is None)
    models,model_tree=jax.tree_util.tree_flatten(dr._mjx_model_v,is_leaf=lambda x:x is None)
    if tree!=model_tree or not any(axis is not None for axis in axes):
        raise ValueError('CAP1_WRAPPER_DR_TREE')
    for axis,value in zip(axes,models):
        if axis is not None and (type(axis) is not int or axis!=0 or
                not hasattr(value,'shape') or not value.shape or value.shape[0]!=num_envs):
            raise ValueError('CAP1_WRAPPER_DR_AXIS')


def wrapped_transition_witness(xp, data, before, after):
    """Bind actual actor_step transitions to retained wrapper endpoints.

    Brax actor_step records the returned AutoReset observation, even on done.
    Compare that observation to the next input (including reset edges), and
    never treat the reset observation as the terminal physical successor.
    No extra model step, action, label, reward or transition storage.
    """
    o=data.observation['state']; n=data.next_observation['state']
    d=data.discount; ex=data.extras['state_extras']
    if o.ndim!=3 or n.shape!=o.shape or d.shape!=o.shape[:2] or o.shape[1]<1:
        raise ValueError('CAP1_WRAPPED_TRANSITION_SHAPE')
    lanes,ticks,width=o.shape
    if width!=103 or o.dtype!=xp.float32 or n.dtype!=o.dtype or d.dtype!=xp.float32:
        raise ValueError('CAP1_WRAPPED_TRANSITION_DTYPE')
    for state in (before,after):
        if (state.done.shape!=(lanes,) or state.info['steps'].shape!=(lanes,)
                or state.obs['state'].shape!=(lanes,width)
                or state.info['first_obs']['state'].shape!=(lanes,width)
                or state.obs['state'].dtype!=o.dtype
                or state.info['first_obs']['state'].dtype!=o.dtype):
            raise ValueError('CAP1_WRAPPED_ENDPOINT_SCHEMA')
    boundary=ex['h4_boundary']; terminal=ex['h4_source_terminal']; truncation=ex['truncation']
    if any(v.shape!=d.shape for v in (boundary,terminal,truncation)):
        raise ValueError('CAP1_WRAPPED_FLAG_SHAPE')
    def same(a,b):
        return (a==b)&(xp.signbit(a)==xp.signbit(b))&xp.isfinite(a)&xp.isfinite(b)
    done=d==0
    first=before.info['first_obs']['state']
    ok=xp.all((d==0)|(d==1))
    for v in (boundary,terminal,truncation,before.done,after.done):
        ok=ok&xp.all((v==0)|(v==1))
    ok=ok&xp.all(done==((terminal==1)|(truncation==1)))
    ok=ok&xp.all(~((terminal==1)&(truncation==1)))
    ok=ok&xp.all(boundary[:,0]==((before.done==1)|(before.info['steps']==0)))
    ok=ok&xp.all(boundary[:,1:]==done[:,:-1])
    ok=ok&xp.all(done[:,-1]==(after.done==1))
    ok=ok&xp.all(same(o[:,0],before.obs['state']))&xp.all(same(n[:,-1],after.obs['state']))
    ok=ok&xp.all(same(o[:,1:],n[:,:-1]))
    ok=ok&xp.all(same(first,after.info['first_obs']['state']))
    ok=ok&xp.all((~done[...,None])|same(n,first[:,None,:]))
    return ok


def protected_row_witness(xp, before, after, learning):
    """Count actual protected scheduler checks, not an assumed row total.

    The native scheduler sets a sticky mismatch bit on each protected step;
    this counts its retained endpoint increments. No counterfactual step.
    """
    if learning.shape!=(8192,) or learning.dtype!=xp.bool_:
        raise ValueError('CAP1_PROTECTED_ROLE_SCHEMA')
    x=before.info;y=after.info
    for a in (x,y):
        if (a['cap1_checked'].shape!=(8192,) or a['cap1_checked'].dtype!=xp.int32
                or a['cap1_bad'].shape!=(8192,) or a['cap1_bad'].dtype!=xp.bool_
                or a['cap1_learning'].shape!=(8192,) or a['cap1_learning'].dtype!=xp.bool_):
            raise ValueError('CAP1_PROTECTED_ENDPOINT_SCHEMA')
    delta=y['cap1_checked']-x['cap1_checked']
    expected=xp.where(learning,0,32)
    rows=xp.sum(delta,dtype=xp.int32)
    ok=(xp.sum(learning,dtype=xp.int32)==512)&(rows==245760)
    ok=ok&xp.all(x['cap1_learning']==learning)&xp.all(y['cap1_learning']==learning)
    ok=ok&xp.all(x['cap1_checked']>=0)&xp.all(y['cap1_checked']<=608)
    ok=ok&xp.all(xp.where(learning,x['cap1_checked']==0,True))
    ok=ok&xp.all(delta==expected)&xp.all(~x['cap1_bad'])&xp.all(~y['cap1_bad'])
    return xp.where(ok,rows,xp.int32(0)),ok


def row_mask(data):
    """Use actual LC-replayed source flags and observed command continuity.

    The caller must first accept the complete original LC replay, including
    native endpoint checks. Exclude AutoReset, new impulses and command changes.
    """
    o,n=data.observation['state'],data.next_observation['state']
    a=data.action; x=data.extras['state_extras']
    if o.shape!=(8192,32,103) or n.shape!=o.shape or a.shape!=(8192,32,29) or data.discount.shape!=(8192,32):
        raise ValueError('CAP1_ACTUAL_TRANSITION_SHAPE')
    if any(v.dtype!=jnp.float32 for v in (o,n,a,data.discount)):
        raise ValueError('CAP1_ACTUAL_TRANSITION_DTYPE')
    keep=(data.discount==1)&jnp.all(o[...,9:12]==n[...,9:12],axis=-1)
    ok=jnp.all((data.discount==0)|(data.discount==1))
    for k in (*FLAGS,'truncation'):
        v=x[k]
        if v.shape!=keep.shape:
            raise ValueError('CAP1_ACTUAL_FLAG '+k)
        ok=ok&jnp.all((v==0)|(v==1))
        keep=keep&(v==0)
    return keep,ok


def online_action_witness(xp,data,ids,postprocess):
    """Match actual bounded actor action to the admitted raw-action transform."""
    raw=data.extras['policy_extras']['raw_action'];action=data.action
    if raw.shape!=action.shape or action.shape!=(8192,32,29) or raw.dtype!=xp.float32 or action.dtype!=xp.float32:
        raise ValueError('CAP1_ONLINE_ACTION_SCHEMA')
    a=action[ids];r=raw[ids];expected=postprocess(r)
    if expected.shape!=a.shape or expected.dtype!=a.dtype:
        raise ValueError('CAP1_ONLINE_ACTION_TRANSFORM')
    return xp.all(xp.isfinite(r)&xp.isfinite(a)&(xp.abs(a)<=1)&
                  (expected==a)&(xp.signbit(expected)==xp.signbit(a)))


def pack_online_witness(xp,data,mask,ids):
    """Eleven 32-bit planes per selected trajectory, exact online order.

    First ten are the original validity predicates; last is the actual mask.
    This records no new observations, actions, gradients or native steps.
    """
    if ids.shape!=(128,) or ids.dtype!=xp.int32 or mask.shape!=(8192,32) or mask.dtype!=xp.bool_:
        raise ValueError('CAP1_ONLINE_WITNESS_SCHEMA')
    o=data.observation['state'][ids];n=data.next_observation['state'][ids]
    ex=data.extras['state_extras']
    planes=[data.discount[ids]==1,xp.all(o[...,9:12]==n[...,9:12],axis=-1)]
    planes.extend(ex[k][ids]==0 for k in (*FLAGS,'truncation'))
    planes.append(mask[ids])
    bits=xp.left_shift(xp.uint32(1),xp.arange(32,dtype=xp.uint32))
    return xp.stack([xp.sum(p.astype(xp.uint32)*bits,axis=-1,dtype=xp.uint32)
                     for p in planes]).astype(xp.int32)


def calibration(obs,next_obs,mask):
    """Population std of first committed selected valid residuals, float32.

    Called on selected 128 lanes only. Verify against host reference before GO.
    """
    if obs.shape!=next_obs.shape or obs.shape[-1]!=103 or mask.shape!=obs.shape[:-1] or mask.dtype!=jnp.bool_:
        raise ValueError('CAP1_CALIBRATION_SHAPE')
    m=mask[...,None]
    o=jnp.where(m,obs,0); n=jnp.where(m,next_obs,0)
    d=n-o; d=jnp.concatenate((d[...,:9],d[...,12:70]),axis=-1)
    d=d.reshape((-1,67)); m=m.reshape((-1,1)); count=jnp.sum(mask)
    den=jnp.maximum(count,1)
    mean=jnp.sum(d,axis=0)/den
    variance=jnp.sum(jnp.square(jnp.where(m,d-mean,0)),axis=0)/den
    scale=jnp.maximum(jnp.sqrt(variance),jnp.float32(1e-6))
    ok=(count>0)
    for v in (o,n,mean,variance,scale):
        ok=ok&jnp.all(jnp.isfinite(v))
    return scale,ok


def initial(head_optimizer):
    from . import learning, census
    return Sidecar(learning.init_head(head_optimizer),jnp.ones(67,jnp.float32),jnp.int32(0),
        census.initial(),census.initial(),jnp.ones(6,jnp.int32),jnp.int32(0),jnp.zeros((2048,2),jnp.bool_))


def stage(before_training,before_env,key,sidecar,*,data,derived,next_env,key_sgd,next_key,
          env_step_increment,lc_valid,normalize,minibatch,source_witness=False,action_postprocess=None):
    """Bridge actual LC replay to CAP1 transaction; sidecar survives host resets."""
    from . import transaction, census, experience
    from .core import lane_plan
    mask,flags_ok=row_mask(data)
    wrapper_ok=wrapped_transition_witness(jnp,data,before_env,next_env)
    plan=lane_plan()
    ids=jnp.asarray(plan['online'],jnp.int32)
    learn_ids=jnp.asarray(plan['learning'],jnp.int32)
    learning=jnp.zeros(8192,jnp.bool_).at[learn_ids].set(True)
    epoch=1+sidecar.rollouts//19
    boundary=sidecar.rollouts%19==0
    c0=jax.lax.cond(boundary,lambda _:census.initial(),lambda _:sidecar.census,None)
    rows,source_ok=census.project(data,derived,learn_ids)
    protected_rows,protected_ok=protected_row_witness(jnp,before_env,next_env,learning)
    identity_ok=protected_ok&census.lane_witness(before_env,next_env,data,learn_ids,learning,epoch,sidecar.tiers)
    identity_ok=identity_ok&(~boundary|jnp.all(before_env.info['cap1_episode']==-1))
    identity_ok=identity_ok&jnp.all(before_env.info['cap1_checked']==jnp.where(learning,0,32*(sidecar.rollouts%19)))
    c1=census.scan(c0,rows,(sidecar.rollouts%19)==18)
    seen_candidate,experience_payload,experience_ok=experience.collect(jnp,data,derived,before_env,sidecar.rollouts,mask,sidecar.sparse_seen)
    selected=jnp.zeros(8192,jnp.bool_).at[ids].set(True)
    expected_ids=set(lane_plan()['online'])
    expected=jnp.asarray([i in expected_ids for i in range(8192)],jnp.bool_)
    first=sidecar.rollouts==0
    new_scale,scale_ok=jax.lax.cond(first,
        lambda _:calibration(data.observation['state'][ids],data.next_observation['state'][ids],mask[ids]),
        lambda _:(sidecar.scale,jnp.asarray(True)),None)
    # Enforce the original continuation budget and calibration once only.
    valid=lc_valid&flags_ok&wrapper_ok&scale_ok&source_ok&identity_ok&experience_ok&~c1.bad&(sidecar.epoch_started==epoch)&(sidecar.rollouts>=0)&(sidecar.rollouts<38)
    if type(source_witness) is not bool or (source_witness and not callable(action_postprocess)):
        raise ValueError('CAP1_ONLINE_WITNESS_MODE')
    if source_witness:
        online_payload,online_ok=experience.collect_online(jnp,data,derived,before_env,sidecar.rollouts,mask)
        experience_payload.update(online_payload)
        valid=valid&online_ok&online_action_witness(jnp,data,ids,action_postprocess)
    import optax
    valid=valid&(env_step_increment==262144)&continuation_witness(jnp,
        before_training.env_steps,adam_count(before_training.optimizer_state,optax.ScaleByAdamState),
        before_training.normalizer_params.count,sidecar.head.count,
        adam_count(sidecar.head.optimizer,optax.ScaleByAdamState),sidecar.rollouts)
    before=transaction.Snapshot(before_training,before_env,key,sidecar.head,sidecar.scale)
    out,metrics,receipt=transaction.stage_rollout(before,data=data,row_valid=mask,selected=selected,
        expected_selected=expected,key_sgd=key_sgd,next_key=next_key,next_environment=next_env,
        next_env_steps=before_training.env_steps+env_step_increment,next_scale=new_scale,valid=valid,
        normalize=normalize,minibatch=minibatch,enabled=~first,calibrating=first,
        normalizer_ok=lambda norm:(norm.count.shape==() and norm.count.dtype==jnp.float32)&
            (norm.count==before_training.normalizer_params.count+jnp.float32(262144)),
        online_ids=ids if source_witness else None)
    committed=receipt['cap1_rollout_commit']
    accepted=jax.lax.cond(committed,lambda _:c1,lambda _:sidecar.census,None)
    first_epoch=jax.lax.cond(committed&(sidecar.rollouts==18),lambda _:c1,lambda _:sidecar.first_epoch,None)
    seen,experience_payload=experience.accept(jnp,sidecar.sparse_seen,seen_candidate,experience_payload,committed)
    following=Sidecar(out.head,out.scale,sidecar.rollouts+committed.astype(jnp.int32),
        accepted,first_epoch,sidecar.tiers,sidecar.epoch_started,seen)
    receipt=dict(receipt,cap1_protected_rows=jnp.where(identity_ok,protected_rows,0).astype(jnp.int32),
        cap1_scheduler_invalid=(~identity_ok).astype(jnp.int32),
        cap1_wrapper_invalid=(~wrapper_ok).astype(jnp.int32),
        cap1_unique_valid_rows=jnp.where(committed,jnp.sum(mask[ids],dtype=jnp.int32),0).astype(jnp.int32))
    if source_witness:
        packed=pack_online_witness(jnp,data,mask,ids)
        receipt=dict(receipt,cap1_online_bits=jnp.where(committed,packed,jnp.zeros_like(packed)))
    metrics={**metrics,**{'cap1_x_'+k:v for k,v in experience_payload.items()}}
    return out,following,metrics,receipt



def adam_count(opt_state, adam_type):
    """Exact scalar Adam counter, with no optimizer reconstruction."""
    states=[v for v in jax.tree_util.tree_leaves(opt_state,
        is_leaf=lambda x:isinstance(x,adam_type)) if isinstance(v,adam_type)]
    if len(states)!=1:
        raise ValueError('CAP1_ADAM_STATE_COUNT')
    count=states[0].count
    if count.shape!=() or count.dtype!=jnp.int32:
        raise ValueError('CAP1_ADAM_COUNTER_SCHEMA')
    return count


def checked_minibatch(mb, adam_type, carry, *args, **kwargs):
    """Bind committed updates to the real original/head Adam counters.

    No additional gradient or optimizer update. The existing transaction
    discards a whole rollout if any minibatch fails this witness.
    """
    opt,_,_,head=carry
    before=adam_count(opt,adam_type)
    hb=adam_count(head.optimizer,adam_type)
    if head.count.shape!=() or head.count.dtype!=jnp.int32:
        raise ValueError('CAP1_HEAD_COUNTER_SCHEMA')
    prior_ok=(before>=2400)&(before<3920)&(hb>=0)&(hb==head.count)
    kw=dict(kwargs,provenance_ok=kwargs['provenance_ok']&prior_ok)
    proposed,metrics=mb(carry,*args,**kw)
    after=adam_count(proposed[0],adam_type)
    ha=adam_count(proposed[3].optimizer,adam_type)
    commit=metrics['cap1_commit']
    head_update=metrics['cap1_head_update']
    expected_head=hb+head_update.astype(jnp.int32)
    ok=prior_ok&(after==before+commit.astype(jnp.int32))&(~head_update|commit)
    ok=ok&(ha==expected_head)&(proposed[3].count==expected_head)
    accepted=commit&ok
    retained=jax.lax.cond(accepted,lambda _:proposed,lambda _:carry,None)
    return retained,dict(metrics,cap1_commit=accepted,
        cap1_head_update=head_update&accepted,cap1_aux_active=metrics['cap1_aux_active']&accepted)


def continuation_witness(xp, env_steps, adam, norm, head, head_adam, rollouts):
    """Exact frozen M30 continuation counters at each actual rollout edge."""
    for v in (adam,head,head_adam,rollouts):
        if v.shape!=() or v.dtype!=xp.int32:
            raise ValueError('CAP1_CONTINUATION_COUNTER_SCHEMA')
    if env_steps.shape!=() or env_steps.dtype.kind not in 'iu' or norm.shape!=() or norm.dtype!=xp.float32:
        raise ValueError('CAP1_CONTINUATION_STATE_SCHEMA')
    return ((rollouts>=0)&(rollouts<38)&(env_steps==15728640+262144*rollouts)
            &(adam==2400+40*rollouts)&(norm==xp.float32(416808960)+xp.float32(262144)*rollouts)
            &(head==head_adam)&(head>=0)&(head<=40*xp.maximum(rollouts-1,0)))


def minibatch_support_witness(xp, row_valid, selected, enabled, metrics):
    """Recompute actual auxiliary and KL support from the shuffled masks.

    No new loss, gradient or stochastic sample. Calibration and empty support
    must leave the predictor inactive. The KL counts trajectories, not ticks.
    """
    if (row_valid.shape!=(1024,32) or row_valid.dtype!=xp.bool_ or
            selected.shape!=(1024,) or selected.dtype!=xp.bool_ or
            enabled.shape!=() or enabled.dtype!=xp.bool_):
        raise ValueError('CAP1_MINIBATCH_SUPPORT_SCHEMA')
    for k in ('cap1_valid_rows','cap1_kl_rows'):
        v=metrics[k]
        if v.shape!=() or v.dtype!=xp.int32:
            raise ValueError('CAP1_MINIBATCH_SUPPORT_COUNT '+k)
    for k in ('cap1_commit','cap1_head_update','cap1_aux_active'):
        v=metrics[k]
        if v.shape!=() or v.dtype!=xp.bool_:
            raise ValueError('CAP1_MINIBATCH_SUPPORT_FLAG '+k)
    for k in ('cap1_aux_loss','cap1_aux_norm','cap1_ppo_norm','cap1_alpha','cap1_contribution','cap1_policy_kl'):
        v=metrics[k]
        if v.shape!=() or v.dtype!=xp.float32:
            raise ValueError('CAP1_MINIBATCH_SUPPORT_FLOAT '+k)
    mask=row_valid&selected[:,None]
    n=xp.where(enabled,xp.sum(mask,dtype=xp.int32),xp.int32(0))
    kl=xp.where(enabled,xp.sum(xp.any(mask,axis=1),dtype=xp.int32),xp.int32(0))
    active=n>0
    c=metrics['cap1_contribution']
    ok=(xp.sum(selected,dtype=xp.int32)<=128)&(metrics['cap1_valid_rows']==n)&(metrics['cap1_kl_rows']==kl)
    ok=ok&(metrics['cap1_head_update']==active)&(metrics['cap1_aux_active']==(c>0))
    for k in ('cap1_aux_loss','cap1_aux_norm','cap1_ppo_norm','cap1_alpha','cap1_contribution','cap1_policy_kl'):
        v=metrics[k];ok=ok&xp.isfinite(v)&(v>=0)
    ok=ok&((metrics['cap1_alpha']<=1))&(c<=.1*metrics['cap1_ppo_norm']+1e-6*xp.maximum(1.,metrics['cap1_ppo_norm']))
    for k in ('cap1_aux_loss','cap1_aux_norm','cap1_alpha','cap1_contribution','cap1_policy_kl'):
        ok=ok&(active|(metrics[k]==0))
    return ok


def checked_learning_minibatch(mb, adam_type, carry, data, norm, **kwargs):
    """Commit only the real minibatch with exact mask support and original RNG."""
    proposed,metrics=checked_minibatch(mb,adam_type,carry,data,norm,**kwargs)
    ok=minibatch_support_witness(jnp,kwargs['row_valid'],kwargs['selected'],kwargs['enabled'],metrics)
    key_next,_=jax.random.split(carry[2])
    ok=ok&jnp.all(proposed[2]==key_next)
    accepted=metrics['cap1_commit']&ok
    retained=jax.lax.cond(accepted,lambda _:proposed,lambda _:carry,None)
    return retained,dict(metrics,cap1_commit=accepted,
        cap1_head_update=metrics['cap1_head_update']&accepted,
        cap1_aux_active=metrics['cap1_aux_active']&accepted)


def callbacks(*,loss_fn,optimizer,gradients,optax,axis,networks,ppo_networks,statistics,linen,normalize_observations,production_integrity=False):
    """Use the original LC loss/reduction/optimizer; separate head Adam."""
    from . import actor, learning
    from brax.training import distribution
    if not isinstance(loss_fn,partial) or 'ppo_network' not in loss_fn.keywords:
        raise ValueError('CAP1_KL_LOSS_BINDING')
    policy_kl=actor.bind_policy_kl(loss_fn.keywords['ppo_network'],distribution)
    latent=actor.bind_latent(networks,ppo_networks,statistics,linen,normalize_observations=normalize_observations)
    head_opt=optax.adam(1e-4,b1=.9,b2=.999,eps=1e-8)
    original_pgrad=gradients.loss_and_pgrad(loss_fn,axis,has_aux=True)
    def checked_pgrad(*args):
        (loss,metrics),g=original_pgrad(*args)
        ok=(metrics['lc_loss_nonfinite_visits']==0)&(metrics['lc_loss_shadow_nonfinite_visits']==0)
        return (jnp.where(ok,loss,jnp.nan),metrics),g
    mb=partial(learning.stage_lc_minibatch,
        loss_and_pgrad=checked_pgrad,
        shared_get=actor.shared_get,shared_put=actor.checked_shared_put,latent_apply=latent,
        ppo_optimizer=optimizer,head_optimizer=head_opt,apply_updates=optax.apply_updates,
        policy_kl_fn=policy_kl)
    if type(production_integrity) is not bool:
        raise ValueError('CAP1_LEARNING_BINDING_MODE')
    guard=checked_learning_minibatch if production_integrity else checked_minibatch
    return head_opt,partial(guard,mb,optax.ScaleByAdamState)


def epoch2_tiers(sidecar, protected_ok):
    """Host admission at exact epoch boundary, with independent half1 guard.

    Return sidecar and report; no implicit tier change on a missing guard.
    Actual native epoch reset/guard callback binding remains HOLD.
    """
    from . import census
    from .core import lane_plan
    if int(sidecar.rollouts)!=19 or type(protected_ok) is not bool:
        raise ValueError('CAP1_MASTERY_BOUNDARY')
    plan=lane_plan()
    groups=jnp.asarray([plan['groups'].get(i,-1) for i in plan['learning']],jnp.int32)
    tiers,report=census.mastery(sidecar.first_epoch,groups,jnp.asarray(protected_ok))
    return sidecar._replace(tiers=tiers),report
