"""Held source-matched Brax actor binding; actual typed M30 admission required."""
import hashlib
import inspect
from pathlib import Path
import jax
import jax.numpy as jnp

PINS = {'brax.training.networks':'ee63e0b5aa964ac9800b797d095a80a628eaf00e',
        'brax.training.agents.ppo.networks':'1922bad3499988bc664c3024f9640332d66982d5',
        'brax.training.acme.running_statistics':'4361e185b49917543dfa759feb521be14aeaa487',
        'brax.training.distribution':'971a4a9abd0a9145eecec387a203ab7be8261a98'}
SHAPES=((103,512),(512,256),(256,64),(64,58))
NAMES=tuple('hidden_'+str(i) for i in range(4))


def verify_source(module):
    raw=Path(inspect.getfile(module)).read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if PINS.get(module.__name__)!=blob:
        raise ValueError('CAP1_ACTOR_SOURCE '+module.__name__)


def shared_get(params):
    p=params.policy
    if set(p)!={'params'} or set(p['params'])!=set(NAMES):
        raise ValueError('CAP1_POLICY_TREE')
    layers=p['params']
    for name,shape in zip(NAMES,SHAPES):
        layer=layers[name]
        if set(layer)!={'kernel','bias'} or layer['kernel'].shape!=shape or layer['bias'].shape!=(shape[1],) or any(v.dtype!=jnp.float32 for v in layer.values()):
            raise ValueError('CAP1_POLICY_LEAF '+name)
    return tuple(layers[n] for n in NAMES[:3])


def replace_mapping(original,updates):
    if type(original) is dict:
        return dict(original,**updates)
    # Flax FrozenDict supports copy(add_or_replace=...), not dict mutation.
    new=original.copy(add_or_replace=updates)
    if type(new) is not type(original):
        raise ValueError('CAP1_POLICY_CONTAINER')
    return new


def shared_put(params,shared):
    old=shared_get(params)
    if jax.tree_util.tree_structure(shared)!=jax.tree_util.tree_structure(old):
        raise ValueError('CAP1_SHARED_TREE')
    for x,y in zip(jax.tree_util.tree_leaves(shared),jax.tree_util.tree_leaves(old)):
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError('CAP1_SHARED_LEAF')
    p=params.policy
    new=replace_mapping(p['params'],dict(zip(NAMES[:3],shared)))
    result=params.replace(policy=replace_mapping(p,{'params':new}))
    if jax.tree_util.tree_structure(result)!=jax.tree_util.tree_structure(params):
        raise ValueError('CAP1_PPO_TREE')
    return result



def checked_shared_put(ppo_grad, shared):
    """Production raw-gradient wiring guard, before clipping/Adam.

    Preserve the exact original tracer/array objects on all forbidden leaves,
    and use the actual capped shared-gradient leaves on the permitted path.
    This is structural provenance at trace time, not an Adam-displacement test.
    """
    mixed=shared_put(ppo_grad,shared)
    permitted=jax.tree_util.tree_leaves(shared)
    received=jax.tree_util.tree_leaves(shared_get(mixed))
    original_forbidden=(ppo_grad.policy['params'][NAMES[-1]],ppo_grad.value)
    mixed_forbidden=(mixed.policy['params'][NAMES[-1]],mixed.value)
    before,old_tree=jax.tree_util.tree_flatten(original_forbidden)
    after,new_tree=jax.tree_util.tree_flatten(mixed_forbidden)
    if (len(permitted)!=6 or len(received)!=6 or
            any(a is not b for a,b in zip(permitted,received))):
        raise ValueError('CAP1_SHARED_GRADIENT_WIRING')
    if (old_tree!=new_tree or len(before)!=12 or len(after)!=12 or
            any(a is not b for a,b in zip(before,after))):
        raise ValueError('CAP1_FORBIDDEN_GRADIENT_WIRING')
    return mixed


def bind_latent(networks, ppo_networks, statistics, linen, *, normalize_observations):
    """Use the same source MLP and Swish, no approximation of Dense arithmetic.

    Caller must pass actual source modules after original dependency admission.
    Require normalized M30 policy and compare against actual full policy logits.
    """
    for module in (networks,ppo_networks,statistics): verify_source(module)
    if normalize_observations is not True:
        raise ValueError('CAP1_NORMALIZER_MODE')
    model=networks.MLP(layer_sizes=(512,256,64),activation=linen.swish,activate_final=True)
    def latent(shared,norm,obs):
        if obs.shape[-1]!=103 or norm.mean['state'].shape!=(103,) or norm.std['state'].shape!=(103,):
            raise ValueError('CAP1_NORMALIZER_SHAPE')
        x=statistics.normalize(obs,networks.normalizer_select(norm,'state'))
        return model.apply({'params':dict(zip(NAMES[:3],shared))},x)
    return latent


def logits_witness(params,norm,obs,policy_apply,latent,linen):
    """Compare against native original policy (not a self-comparison).

    Host admission must reject nonfinite or mismatch. This returns raw values;
    no tolerance or typed M30 acceptance is silently decided by this helper.
    """
    z=latent(shared_get(params),norm,obs['state'])
    tail=params.policy['params'][NAMES[3]]
    projected=linen.Dense(58).apply({'params':tail},z)
    reference=policy_apply(norm,params.policy,obs)
    if projected.shape!=reference.shape or projected.shape[-1]!=58:
        raise ValueError('CAP1_LOGITS_SHAPE')
    return reference,projected


def native_policy_observation(norm, state):
    """Supply the unused native privileged leaf with checkpoint mean, not simulator data."""
    if set(norm.mean)!={'state','privileged_state'} or set(norm.std)!=set(norm.mean):
        raise ValueError('CAP1_POLICY_OBS_TREE')
    if state.ndim<1 or state.shape[-1]!=103 or state.dtype!=jnp.float32:
        raise ValueError('CAP1_POLICY_OBS_STATE')
    for k in norm.mean:
        m,v=norm.mean[k],norm.std[k]
        if m.ndim!=1 or m.shape!=v.shape or m.dtype!=jnp.float32 or v.dtype!=jnp.float32:
            raise ValueError('CAP1_POLICY_OBS_NORM '+k)
    if norm.mean['state'].shape!=(103,) or norm.mean['privileged_state'].size==0:
        raise ValueError('CAP1_POLICY_OBS_WIDTH')
    return {'state':state,'privileged_state':jnp.broadcast_to(
        jax.lax.stop_gradient(norm.mean['privileged_state']),
        state.shape[:-1]+norm.mean['privileged_state'].shape)}


def bind_policy_kl(ppo_network, distribution):
    """Use the original admitted policy and distribution, not a second actor."""
    from .diagnostics import policy_displacement
    verify_source(distribution)
    dist=ppo_network.parametric_action_distribution
    if (type(dist) is not distribution.NormalTanhDistribution or dist.param_size!=58
            or dist._min_std!=.001 or dist._var_scale!=1
            or type(dist._postprocessor) is not distribution.TanhBijector):
        raise ValueError('CAP1_KL_DISTRIBUTION')
    def measure(old,new,norm,obs,valid):
        return policy_displacement(old.policy,new.policy,obs,valid,
            lambda p,o:ppo_network.policy_network.apply(norm,p,native_policy_observation(norm,o)),dist)
    return measure
