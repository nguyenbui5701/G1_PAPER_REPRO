"""Held CAP1 transaction at the LC1 optimizer/rollout boundary.

No simulator, checkpoint load, training launcher or authorization. The native
adapter must supply the original TrainingState, committed pre-rollout carry,
source-aligned row mask, LC gradient callback and original normalizer update.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class Snapshot(NamedTuple):
    training: object
    environment: object
    key: object
    head: object
    scale: object


def shuffle_pass(data, row_valid, selected, permutation):
    """One explicit trajectory permutation for every tensor and both masks.

    Require an exact bijection. Clipped indices keep rejected traces in bounds;
    the returned witness must gate the transaction, never certify bad indices.
    """
    if permutation.shape!=(8192,) or permutation.dtype!=jnp.int32:
        raise ValueError('CAP1_PERMUTATION_SCHEMA')
    ok=jnp.all(jnp.sort(permutation)==jnp.arange(8192,dtype=jnp.int32))
    ids=jnp.clip(permutation,0,8191).reshape(8,1024)
    def gather(x):return x[ids]
    return jax.tree_util.tree_map(gather,data),gather(row_valid),gather(selected),ok


def online_minibatches(xp,permutation,ids):
    """Record actual shuffled minibatch index for each selected original lane."""
    if permutation.shape!=(8192,) or permutation.dtype!=xp.int32 or ids.shape!=(128,) or ids.dtype!=xp.int32:
        raise ValueError('CAP1_ONLINE_SHUFFLE_SCHEMA')
    # The existing permutation bijection and exact selected-lane gate decide
    # admission; clip only to keep rejected traces safe.
    pos=xp.zeros(8192,xp.int32)
    safe=xp.clip(permutation,0,8191)
    if xp is jnp:
        pos=pos.at[safe].set(xp.arange(8192,dtype=xp.int32))
    else:
        pos[safe]=xp.arange(8192,dtype=xp.int32)
    return pos[xp.clip(ids,0,8191)]//1024


def stage_rollout(before, *, data, row_valid, selected, expected_selected, key_sgd, next_key,
                  next_environment, next_env_steps, next_scale, valid,
                  normalize, minibatch, enabled, calibrating, normalizer_ok=None, online_ids=None):
    """One held 5 x 8 SGD transaction, with immutable pre-rollout snapshot.

    normalize(old_norm, original_data) must be the original Brax reducer.
    minibatch(carry, data, norm, row_valid=..., selected=..., scale=...,
              enabled=..., provenance_ok=...) must be stage_lc_minibatch bound
    to the exact LC loss, optimizers and actor. All caller inputs are held
    until native source qualification; this function cannot authorize dispatch.
    """
    if row_valid.shape != (8192,32) or row_valid.dtype != jnp.bool_ or selected.shape != (8192,) or selected.dtype != jnp.bool_ or expected_selected.shape != (8192,) or expected_selected.dtype != jnp.bool_:
        raise ValueError('CAP1_ROLLOUT_MASK')
    for leaf in jax.tree_util.tree_leaves(data):
        if leaf.shape[:2] != (8192,32):
            raise ValueError('CAP1_ROLLOUT_DATA')
    if next_scale.shape != (67,) or before.scale.shape != (67,):
        raise ValueError('CAP1_ROLLOUT_SCALE')
    valid = valid & (jnp.sum(selected)==128) & jnp.all(selected==expected_selected) & (~calibrating | ~enabled) & (calibrating | jnp.all(next_scale==before.scale)) & jnp.all(jnp.isfinite(next_scale)) & jnp.all(next_scale>=1e-6)
    if online_ids is not None:
        if online_ids.shape!=(128,) or online_ids.dtype!=jnp.int32:
            raise ValueError('CAP1_ONLINE_IDS_SCHEMA')
        safe_ids=jnp.clip(online_ids,0,8191)
        valid=valid&jnp.all((online_ids>=0)&(online_ids<8192))&jnp.all(
            selected==jnp.zeros(8192,jnp.bool_).at[safe_ids].set(True))
    t=before.training
    # Original Brax uses a new norm once per rollout, before all five passes.
    norm=jax.lax.cond(valid,lambda _:normalize(t.normalizer_params,data),lambda _:t.normalizer_params,None)
    for leaf in jax.tree_util.tree_leaves(norm):
        valid=valid & jnp.all(jnp.isfinite(leaf))
    if normalizer_ok is not None:
        valid=valid & normalizer_ok(norm)
    initial=(t.optimizer_state,t.params,key_sgd,before.head)
    def invoke(c,x,provenance_ok):
        d,m,s=x
        return minibatch(c,d,norm,row_valid=m,selected=s,scale=next_scale,
                         enabled=enabled,provenance_ok=provenance_ok)
    # Infer metric shapes without executing updates. Reject and later skipped
    # minibatches carry zero metrics, not synthetic successful visits.
    sample=jax.tree_util.tree_map(lambda x:x[:1024],data)
    meta=jax.eval_shape(invoke,initial,(sample,row_valid[:1024],selected[:1024]),jnp.asarray(True))[1]
    zero=jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)
    def sgd_pass(carry,_):
        opt,params,key,head,ok,attempted,failed=carry
        key_next,key_perm,key_grad=jax.random.split(key,3)
        permutation=jax.random.permutation(key_perm,jnp.arange(8192,dtype=jnp.int32))
        shuffled,masks,roles,permutation_ok=shuffle_pass(data,row_valid,selected,permutation)
        def step(c,x):
            state,live,n,first=c
            def run(_):
                proposed,metrics=invoke(state,x,permutation_ok)
                success=metrics['cap1_commit']&permutation_ok
                retained=jax.lax.cond(success,lambda _:proposed,lambda _:state,None)
                return (retained,success,n+1,jnp.where(success,first,n)),metrics
            return jax.lax.cond(live,run,lambda _:(c,zero),None)
        ((opt,params,_,head),ok,attempted,failed),metrics=jax.lax.scan(
            step,((opt,params,key_grad,head),ok,attempted,failed),(shuffled,masks,roles))
        # Original sgd_step returns its outer split key, not minibatch-final key.
        if online_ids is not None:
            return (opt,params,key_next,head,ok,attempted,failed),(metrics,online_minibatches(jnp,permutation,online_ids))
        return (opt,params,key_next,head,ok,attempted,failed),metrics
    start=(*initial,valid,jnp.int32(0),jnp.int32(-1))
    (opt,params,_,head,ok,attempted,failed),scanned=jax.lax.scan(sgd_pass,start,None,length=5)
    metrics,membership=scanned if online_ids is not None else (scanned,None)
    commit=ok & (attempted==40) & jnp.all(metrics['cap1_commit'])
    candidate=Snapshot(t.replace(optimizer_state=opt,params=params,normalizer_params=norm,
                                 env_steps=next_env_steps),next_environment,next_key,head,next_scale)
    result=jax.lax.cond(commit,lambda _:candidate,lambda _:before,None)
    committed=jax.tree_util.tree_map(lambda x:jnp.where(commit,x,jnp.zeros_like(x)),metrics)
    receipt=dict(cap1_rollout_commit=commit,cap1_attempted_minibatches=attempted,
                 cap1_first_failed_minibatch=failed,cap1_committed_minibatches=jnp.where(commit,40,0))
    if online_ids is not None:
        receipt=dict(receipt,cap1_online_mb=jnp.where(commit,membership,jnp.zeros_like(membership)))
    return result,committed,receipt
