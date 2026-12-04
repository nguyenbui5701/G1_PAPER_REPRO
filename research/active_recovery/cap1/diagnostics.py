"""Read-only CAP1 gradient and native policy displacement witnesses."""
import jax
import jax.numpy as jnp


def cosine(ppo, aux, pn, an):
    """Zero convention if either norm vanishes; no gradient modification."""
    p=jax.tree_util.tree_leaves(ppo);a=jax.tree_util.tree_leaves(aux)
    active=(pn>0)&(an>0)
    pd=jnp.where(pn>0,pn,1.);ad=jnp.where(an>0,an,1.)
    raw=sum(jnp.sum((x/pd)*(y/ad)) for x,y in zip(p,a))
    value=jnp.where(active,raw,jnp.float32(0))
    ok=jnp.isfinite(raw)&jnp.isfinite(pn)&jnp.isfinite(an)&(jnp.abs(value)<=1.00001)
    return jnp.clip(value,-1.,1.),ok


def normal_kl(old,new,valid):
    """D_KL(old || new), sum over 29 independent Gaussian coordinates.

    For a common tanh bijection this is the same theoretical KL after tanh.
    The distribution objects must be produced by the actual admitted policy.
    """
    m0,s0,m1,s1=(old.loc,old.scale,new.loc,new.scale)
    if any(v.shape!=valid.shape+(29,) or v.dtype!=jnp.float32 for v in (m0,s0,m1,s1)) or valid.dtype!=jnp.bool_:
        raise ValueError('CAP1_KL_SCHEMA')
    mask=valid[...,None]
    ok=jnp.all(~mask|(jnp.isfinite(m0)&jnp.isfinite(s0)&jnp.isfinite(m1)&jnp.isfinite(s1)&(s0>0)&(s1>0)))
    m0,m1=(jnp.where(mask,v,0.) for v in (m0,m1))
    s0,s1=(jnp.where(mask,v,1.) for v in (s0,s1))
    r=jnp.log(s0)-jnp.log(s1)
    # Stable near equal scales; max only removes negative roundoff of this
    # mathematically nonnegative scale contribution.
    term=jnp.maximum(.5*jnp.expm1(2*r)-r,0.)+.5*jnp.square((m0-m1)/s1)
    rows=jnp.sum(term,axis=-1);count=jnp.sum(valid,dtype=jnp.int32)
    mean=jnp.sum(jnp.where(valid,rows,0.))/jnp.maximum(count,1)
    return mean,count,ok&jnp.isfinite(mean)


def policy_displacement(before,after,obs,valid,policy,distribution):
    """Use one prospective first-valid state per gathered train trajectory.

    128 policy rows maximum, same pre-update normalizer, no new RNG or
    simulator calls. A valid row cannot disappear due to prediction quality.
    """
    if obs.shape!=valid.shape+(103,) or obs.dtype!=jnp.float32 or valid.dtype!=jnp.bool_ or valid.ndim not in (1,2) or obs.shape[0]>128:
        raise ValueError('CAP1_KL_OBS')
    if valid.ndim==2:
        if valid.shape[1]!=32:raise ValueError('CAP1_KL_TICKS')
        idx=jnp.argmax(valid,axis=1)
        obs=obs[jnp.arange(len(obs)),idx]
        valid=jnp.any(valid,axis=1)
    o=jax.lax.stop_gradient(jnp.where(valid[:,None],obs,0.))
    p=policy(jax.lax.stop_gradient(before),o)
    q=policy(jax.lax.stop_gradient(after),o)
    if p.shape!=q.shape or p.shape!=valid.shape+(58,) or p.dtype!=jnp.float32 or q.dtype!=jnp.float32:
        raise ValueError('CAP1_KL_LOGITS')
    logits_ok=jnp.all(~valid[:,None]|(jnp.isfinite(p)&jnp.isfinite(q)))
    mean,count,ok=normal_kl(distribution.create_dist(p),distribution.create_dist(q),valid)
    return mean,count,ok&logits_ok
