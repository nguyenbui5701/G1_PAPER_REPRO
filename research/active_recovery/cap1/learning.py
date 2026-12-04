"""Held CAP1 minibatch update kernel; no launcher or simulator imports.

Production must bind the exact LC loss, original optimizer, shared actor leaves,
normalizer, trajectory mask and rollout-level transactional commit.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .core import masked_huber, target_delta
from .diagnostics import cosine


class HeadState(NamedTuple):
    params: tuple
    optimizer: object
    count: object


def init_head(optimizer):
    keys = jax.random.split(jax.random.PRNGKey(4201), 2)
    def weight(key, ni, no):
        limit = (6. / (ni + no)) ** .5
        return jax.random.uniform(key, (ni, no), jnp.float32, -limit, limit)
    p = (weight(keys[0],93,64), jnp.zeros(64,jnp.float32),
         weight(keys[1],64,67), jnp.zeros(67,jnp.float32))
    return HeadState(p, optimizer.init(p), jnp.asarray(0,jnp.int32))


def finite(tree):
    ok = jnp.asarray(True)
    for v in jax.tree_util.tree_leaves(tree):
        ok = ok & jnp.all(jnp.isfinite(v))
    return ok


def shared_norm(tree):
    # Use a common scaling factor to avoid overflow in sum of squares.
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        raise ValueError('CAP1_EMPTY_SHARED')
    largest = jnp.max(jnp.stack([jnp.max(jnp.abs(v)) for v in leaves]))
    denom = jnp.where(largest > 0, largest, 1.)
    return largest*jnp.sqrt(sum(jnp.sum(jnp.square(v/denom)) for v in leaves))


def combine(ppo, aux, enabled):
    if jax.tree_util.tree_structure(ppo) != jax.tree_util.tree_structure(aux):
        raise ValueError('CAP1_GRAD_TREE')
    for p,a in zip(jax.tree_util.tree_leaves(ppo),jax.tree_util.tree_leaves(aux)):
        if p.shape != a.shape or p.dtype != a.dtype:
            raise ValueError('CAP1_GRAD_LEAF')
    pn,an = shared_norm(ppo),shared_norm(aux)
    scale = jnp.where(enabled & (pn>0) & (an>0),
                      jnp.minimum(1., .1*pn/jnp.where(an>0,an,1.)), 0.)
    out = jax.lax.cond(scale>0,lambda _:jax.tree_util.tree_map(lambda p,a:p+scale*a,ppo,aux),lambda _:ppo,None)
    contribution=shared_norm(jax.tree_util.tree_map(lambda x,p:x-p,out,ppo))
    ok=finite((ppo,aux,out,pn,an,scale,contribution)) & (contribution<=.1*pn+1e-6*jnp.maximum(1.,pn))
    return out, (pn,an,scale,contribution,ok)


def auxiliary(shared, head, obs, action, next_obs, valid, scale, latent_fn):
    """latents use same pre-update actor normalizer through the bound callback.

    Inputs are already selected train trajectories; valid is source-bound.
    Invalid rows sanitized BEFORE the actor encoder, not just the head.
    """
    if obs.shape != next_obs.shape or obs.shape[-1]!=103 or action.shape != obs.shape[:-1]+(29,) or valid.shape!=obs.shape[:-1] or valid.dtype!=jnp.bool_:
        raise ValueError('CAP1_AUX_SHAPE')
    mask=valid[...,None]
    o=jnp.where(mask,obs,0); a=jnp.where(mask,action,0); n=jnp.where(mask,next_obs,0)
    target,scale_ok=target_delta(jnp,o,n,scale,jax.lax.stop_gradient)
    latent=latent_fn(shared,jax.lax.stop_gradient(o))
    loss,count,ok=masked_huber(jnp,latent,a,target,valid,head,jax.lax.stop_gradient)
    return loss,(count,ok & scale_ok & finite((o,a,n)) & jnp.all(jnp.abs(a)<=1))


def update_minibatch(params, optimizer_state, head, *, ppo_grad, ppo_metrics,
                     obs, action, next_obs, valid, scale, enabled, provenance_ok,
                     shared_get, shared_put, latent_fn, ppo_optimizer,
                     head_optimizer, apply_updates, policy_kl_fn):
    """Exactly one proposed original optimizer update; separate head state.

    ppo_grad is the original already-reduced LC gradient, same pre-update params.
    shared_get/put are static source-qualified hidden-only tree selectors.
    Caller MUST preserve original gradient reduction/RNG and reject the entire
    rollout on a failed commit, including previous minibatches and normalizer.
    """
    shared=shared_get(params)
    active=enabled & jnp.any(valid)
    def learn(_):
        fn=lambda s,h:auxiliary(s,h,obs,action,next_obs,valid,scale,latent_fn)
        (loss,(count,ok)),(sg,hg)=jax.value_and_grad(fn,argnums=(0,1),has_aux=True)(shared,head.params)
        return loss,count,ok,sg,hg
    def skip(_):
        return (jnp.asarray(0.,jnp.float32),jnp.asarray(0,jnp.int32),jnp.asarray(True),
                jax.tree_util.tree_map(jnp.zeros_like,shared),jax.tree_util.tree_map(jnp.zeros_like,head.params))
    loss,count,aux_ok,sg,hg=jax.lax.cond(active,learn,skip,None)
    g,stats=combine(shared_get(ppo_grad),sg,active)
    pn,an,alpha,contribution,cap_ok=stats
    direction,direction_ok=cosine(shared_get(ppo_grad),sg,pn,an)
    mixed=shared_put(ppo_grad,g)
    good=provenance_ok & aux_ok & cap_ok & direction_ok & finite((params,optimizer_state,head,ppo_grad,ppo_metrics,hg,mixed,loss))
    def proposed(_):
        updates,opt=ppo_optimizer.update(mixed,optimizer_state)
        par=apply_updates(params,updates)
        def head_step(_):
            u,s=head_optimizer.update(hg,head.optimizer,head.params)
            return HeadState(apply_updates(head.params,u),s,head.count+1)
        new_head=jax.lax.cond(active,head_step,lambda _:head,None)
        kl,kl_rows,kl_ok=jax.lax.cond(active,
            lambda _:policy_kl_fn(params,par,obs,valid),
            lambda _:(jnp.float32(0),jnp.int32(0),jnp.asarray(True)),None)
        return par,opt,new_head,finite((par,opt,new_head))&kl_ok,kl,kl_rows
    par,opt,hs,post_ok,kl,kl_rows=jax.lax.cond(good,proposed,
        lambda _:(params,optimizer_state,head,jnp.asarray(False),jnp.float32(0),jnp.int32(0)),None)
    commit=good & post_ok
    par,opt,hs=jax.lax.cond(commit,lambda _:(par,opt,hs),lambda _:(params,optimizer_state,head),None)
    metrics=dict(cap1_commit=commit,cap1_head_update=commit & active,
                 cap1_aux_active=commit & (contribution>0),cap1_valid_rows=count,
                 cap1_aux_loss=loss,cap1_ppo_norm=pn,cap1_aux_norm=an,
                 cap1_alpha=alpha,cap1_contribution=contribution,
                 cap1_grad_cosine=direction,cap1_policy_kl=kl,cap1_kl_rows=kl_rows)
    return par,opt,hs,metrics


def gather_rows(obs, action, next_obs, row_valid, selected):
    """Gather at most 128 selected trajectories; padded slots never train."""
    if (obs.shape!=(1024,32,103) or next_obs.shape!=obs.shape or action.shape!=(1024,32,29)
            or row_valid.shape!=(1024,32) or selected.shape!=(1024,)
            or row_valid.dtype!=jnp.bool_ or selected.dtype!=jnp.bool_):
        raise ValueError('CAP1_GATHER_SHAPE')
    count=jnp.sum(selected)
    idx=jnp.nonzero(selected,size=128,fill_value=0)[0]
    mask=(jnp.arange(128)<count)[:,None] & row_valid[idx]
    return obs[idx],action[idx],next_obs[idx],mask,count<=128


def stage_lc_minibatch(carry, data, normalizer_params, *, loss_and_pgrad,
                       row_valid, selected, scale, enabled, provenance_ok,
                       shared_get, shared_put, latent_apply, ppo_optimizer,
                       head_optimizer, apply_updates, policy_kl_fn):
    """Brax minibatch-compatible staged bridge, pending generated scan binding.

    loss_and_pgrad must be pinned gradients.loss_and_pgrad(LC loss, axis,
    has_aux=True). row_valid and selected follow the same original shuffle.
    This bridge is single-device only. No original loss/GAE/action change.
    """
    opt,params,key,head=carry
    key_next,key_loss=jax.random.split(key)
    (loss,ppo_metrics),ppo_grad=loss_and_pgrad(params,normalizer_params,data,key_loss)
    o,a,n,m,gather_ok=gather_rows(data.observation['state'],data.action,data.next_observation['state'],row_valid,selected)
    par,opt_new,hs,cap=update_minibatch(params,opt,head,ppo_grad=ppo_grad,ppo_metrics=ppo_metrics,
        obs=o,action=a,next_obs=n,valid=m,scale=scale,enabled=enabled,
        provenance_ok=provenance_ok & gather_ok & jnp.isfinite(loss),shared_get=shared_get,
        shared_put=shared_put,latent_fn=lambda s,x:latent_apply(s,normalizer_params,x),
        ppo_optimizer=ppo_optimizer,head_optimizer=head_optimizer,apply_updates=apply_updates,
        policy_kl_fn=lambda old,new,o,v:policy_kl_fn(old,new,normalizer_params,o,v))
    key_out=jax.lax.cond(cap['cap1_commit'],lambda _:key_next,lambda _:key,None)
    return (opt_new,par,key_out,hs),{**ppo_metrics,**cap}
