"""One pinned Brax stochastic collection kernel shared with held PPO source.

The preflight calls only the collector and fresh-state initialization, never
train(), losses, gradients, optimizer.update or normalizer update.
"""
from __future__ import annotations

import hashlib
import textwrap
from . import lm2, lm2_binding as tools, lm2_a_binding as binding, lm2_a_contract as a

TRAIN_SHA="e20613d42bf0868a13003e0312998816cc8d3593bb5ccaf9f1d070fd09c44bd7"
ACTING_BLOB="ec6f81d3e3c48e96a22f7df292fb1a98b63f938d"
LOSSES_BLOB="93d0b1e39a610d55a5a8ed5d5027fc8684945417"
EXTRAS=("truncation","terrain_valid")+binding.FIELDS
BEGIN="    def f(carry, unused_t):\n      current_state, current_key = carry\n"
END="    assert data.discount.shape[1:] == (unroll_length,)\n"
HOLD="LM2_A_PPO_SEPARATE_OWNER_GO_REQUIRED"


def source_block(raw):
    lm2.need(hashlib.sha256(raw).hexdigest()==TRAIN_SHA,"A_PPO_PIN")
    text=raw.decode()
    lm2.need(text.count(BEGIN)==text.count(END)==1,"A_COLLECT_ANCHORS")
    start=text.index(BEGIN);stop=text.index(END,start)+len(END)
    return text[start:stop]


def collect_source(raw, *, reward_profile=a.REWARD_PROFILE_LEGACY):
    block=source_block(raw)
    extras=("truncation","terrain_valid")+binding.reward_fields(reward_profile)
    block=tools.replace(block,"extra_fields=('truncation',),",f"extra_fields={extras!r},")
    out=("def lm2_collect(env, state, policy, key_generate_unroll, unroll_length, "
         "batch_size, num_minibatches, num_envs):\n"+
         textwrap.indent(textwrap.dedent(block),"    ")+"    return state, data\n")
    compile(out,"<LM2-A collector>","exec")
    return out


def make_collector(raw,jax,jp,acting,*,reward_profile=a.REWARD_PROFILE_LEGACY):
    ns=dict(jax=jax,jnp=jp,acting=acting)
    exec(compile(collect_source(raw,reward_profile=reward_profile),"<LM2-A collector>","exec"),ns)
    return ns["lm2_collect"]


def held_ppo_source(raw,*,reward_profile=a.REWARD_PROFILE_LEGACY):
    """Generate the future PPO structure, but fail closed at entry.

    In a separately reviewed future authorization, the source gate can be
    opened with exact fresh warm-start/checkpoint wiring. Never execute here.
    """
    from research.active_recovery.terrain_runtime import generated_ppo_source
    from m463_instrument_brax import _add_m470_fullstate_hooks
    out=generated_ppo_source(raw,_add_m470_fullstate_hooks)
    old=tools.replace(source_block(raw),"extra_fields=('truncation',),",
                      "extra_fields=('truncation','terrain_valid'),")
    out=tools.replace(out,old,
        "    state, data = lm2_collect(env, state, policy, key_generate_unroll, unroll_length,\n"
        "                              batch_size, num_minibatches, num_envs)\n")
    out=tools.replace(out,"def train(\n",collect_source(raw,reward_profile=reward_profile)+"\n\ndef train(\n")
    out=tools.replace(out,"  process_id = jax.process_index()\n",
        f"  raise RuntimeError({HOLD!r})\n  process_id = jax.process_index()\n")
    out=tools.replace(out,"    terrain_ok = jnp.all(data.extras['state_extras']['terrain_valid']==1)\n",
        """    lm2_extra = data.extras['state_extras']
    lm2_terminal = lm2_extra['lm2_terminal'] == 1
    lm2_trunc = lm2_extra['truncation'] == 1
    terrain_ok = (jnp.all(lm2_extra['terrain_valid']==1)
                  & jnp.all(lm2_extra['lm2_valid']==1)
                  & jnp.all(~(lm2_terminal & lm2_trunc))
                  & jnp.all((data.discount==0)==(lm2_terminal|lm2_trunc))
                  & jnp.all((data.discount==0)|(data.discount==1)))
""")
    if reward_profile==a.REWARD_PROFILE_HELD:
        # Fail closed on a mismatched/tampered V2 reward before any future SGD.
        # This generated function is still held at entry; no production route.
        out=tools.replace(out,"    lm2_extra = data.extras['state_extras']\n",
            "    from research.loco_manipulation import lm2_a_binding as lm2_reward_binding\n"
            "    lm2_extra = data.extras['state_extras']\n")
        out=tools.replace(out,"                  & jnp.all((data.discount==0)|(data.discount==1)))\n",
            "                  & jnp.all((data.discount==0)|(data.discount==1))\n"
            "                  & lm2_reward_binding.revision_reward_ok(jnp,lm2_extra,data.reward))\n")
    compile(out,"<LM2-A HELD PPO>","exec")
    return out


def fresh_state(jax,jp,optax,losses,params):
    """Create only zero-count Adam state; never call update or a loss."""
    norm,actor,critic=params
    p=losses.PPONetworkParams(policy=actor,value=critic)
    cfg=a.ppo_kwargs()
    tx=optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]),optax.adam(cfg["learning_rate"]))
    state=tx.init(p)
    counts=[o.count for o in jax.tree_util.tree_leaves(state,is_leaf=lambda x:isinstance(x,optax.ScaleByAdamState))
            if isinstance(o,optax.ScaleByAdamState)]
    lm2.need(len(counts)==1 and int(jax.device_get(counts[0]))==0,"A_FRESH_ADAM")
    lm2.need(float(jax.device_get(norm.count))==a.R38_NORMALIZER_COUNT,"A_PARENT_NORM")
    return state
