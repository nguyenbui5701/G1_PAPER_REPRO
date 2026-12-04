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
          env_step_increment,lc_valid,normalize,minibatch):
    """Bridge actual LC replay to CAP1 transaction; sidecar survives host resets."""
    from . import transaction, census, experience
    from .core import lane_plan
    mask,flags_ok=row_mask(data)
    plan=lane_plan()
    ids=jnp.asarray(plan['online'],jnp.int32)
    learn_ids=jnp.asarray(plan['learning'],jnp.int32)
    learning=jnp.zeros(8192,jnp.bool_).at[learn_ids].set(True)
    epoch=1+sidecar.rollouts//19
    boundary=sidecar.rollouts%19==0
    c0=jax.lax.cond(boundary,lambda _:census.initial(),lambda _:sidecar.census,None)
    rows,source_ok=census.project(data,derived,learn_ids)
    identity_ok=census.lane_witness(before_env,next_env,data,learn_ids,learning,epoch,sidecar.tiers)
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
    valid=lc_valid&flags_ok&scale_ok&source_ok&identity_ok&experience_ok&~c1.bad&(sidecar.epoch_started==epoch)&(sidecar.rollouts>=0)&(sidecar.rollouts<38)
    valid=valid&(env_step_increment==262144)&(before_training.env_steps==15728640+262144*sidecar.rollouts)
    before=transaction.Snapshot(before_training,before_env,key,sidecar.head,sidecar.scale)
    out,metrics,receipt=transaction.stage_rollout(before,data=data,row_valid=mask,selected=selected,
        expected_selected=expected,key_sgd=key_sgd,next_key=next_key,next_environment=next_env,
        next_env_steps=before_training.env_steps+env_step_increment,next_scale=new_scale,valid=valid,
        normalize=normalize,minibatch=minibatch,enabled=~first,calibrating=first)
    committed=receipt['cap1_rollout_commit']
    accepted=jax.lax.cond(committed,lambda _:c1,lambda _:sidecar.census,None)
    first_epoch=jax.lax.cond(committed&(sidecar.rollouts==18),lambda _:c1,lambda _:sidecar.first_epoch,None)
    seen,experience_payload=experience.accept(jnp,sidecar.sparse_seen,seen_candidate,experience_payload,committed)
    following=Sidecar(out.head,out.scale,sidecar.rollouts+committed.astype(jnp.int32),
        accepted,first_epoch,sidecar.tiers,sidecar.epoch_started,seen)
    receipt=dict(receipt,cap1_protected_rows=jnp.where(identity_ok,7680*32,0).astype(jnp.int32),
        cap1_scheduler_invalid=(~identity_ok).astype(jnp.int32),
        cap1_unique_valid_rows=jnp.where(committed,jnp.sum(mask[ids],dtype=jnp.int32),0).astype(jnp.int32))
    metrics={**metrics,**{'cap1_x_'+k:v for k,v in experience_payload.items()}}
    return out,following,metrics,receipt


def callbacks(*,loss_fn,optimizer,gradients,optax,axis,networks,ppo_networks,statistics,linen,normalize_observations):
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
        shared_get=actor.shared_get,shared_put=actor.shared_put,latent_apply=latent,
        ppo_optimizer=optimizer,head_optimizer=head_opt,apply_updates=optax.apply_updates,
        policy_kl_fn=policy_kl)
    return head_opt,mb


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
