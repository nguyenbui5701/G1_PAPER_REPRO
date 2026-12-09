"""Held LF0 command, physical and scratch-lineage evidence contracts."""
import math


def command_hooks(jax, jp, steady, transitions):
    """Candidate array hooks; no imports, simulator, reset or dispatch here.

    Tables contain integer mm/s, mrad/s. Caller supplies exact retained stage
    tables, dedicated scheduler keys, and a separately qualified fresh reset.
    The 4:1 assignment mix is proposed, not approved; actual ticks may differ.
    """
    if not steady or not transitions:
        raise ValueError('empty command table')
    steady = jp.asarray([(c,c,c) for c in steady], dtype=jp.int32)
    transitions = jp.asarray(transitions, dtype=jp.int32)

    def command(plan, tick):
        a,b,c = plan
        first = jp.clip(tick-99, 0, 25)
        second = jp.clip(tick-299, 0, 25)
        numerator = jp.where(tick < 300, (25-first)*a+first*b,
                             (25-second)*b+second*c)
        return numerator.astype(jp.float32) / jp.float32(25000)

    def assign(key):
        key, k_kind, k_slot = jax.random.split(key, 3)
        kind = (jax.random.randint(k_kind, (), 0, 5) == 4).astype(jp.int32)
        n = jp.where(kind == 0, steady.shape[0], transitions.shape[0])
        slot = jax.random.randint(k_slot, (), 0, n, dtype=jp.int32)
        plan = jax.lax.cond(kind == 0, lambda i: steady[i],
                            lambda i: transitions[i], slot)
        state = dict(key=key, kind=kind, slot=slot, plan=plan, tick=jp.int32(0))
        return state, command(plan, state['tick'])

    def advance(info, closed):
        state = info['lf0_assignment']
        def live(s):
            def refresh(x):
                return assign(x['key'])
            def keep(x):
                x = {**x, 'tick': x['tick']+jp.int32(1)}
                return x, command(x['plan'], x['tick'])
            return jax.lax.cond(s['tick'] == 499, refresh, keep, s)
        return jax.lax.cond(closed, lambda s: (s, info['command']), live, state)

    return assign, advance


def residual_array(jp, action, neutral, lower, upper, neg_span, pos_span):
    """Array reference: no extra tanh/clamping; validity must gate native step."""
    arrays = (action, neutral, lower, upper, neg_span, pos_span)
    if any(x.shape != (29,) or x.dtype != jp.float32 for x in arrays):
        raise ValueError('29-axis float32 schema')
    lo = jp.maximum(lower, neutral-neg_span)
    hi = jp.minimum(upper, neutral+pos_span)
    edge = jp.where(action >= 0, hi, lo)
    w = jp.abs(action)
    target = (1-w)*neutral+w*edge
    valid = (jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in arrays]))
             & jp.all(lower < upper) & jp.all(lower <= neutral)
             & jp.all(neutral <= upper) & jp.all(neg_span > 0)
             & jp.all(pos_span > 0) & jp.all(lo < hi)
             & jp.all(w <= 1) & jp.all(jp.isfinite(target))
             & jp.all(target >= lo) & jp.all(target <= hi))
    return target, valid


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def scratch_receipt(record):
    """Validate reported fresh-init identity only, not actual pytree contents."""
    keys = {'actor','critic','optimizer','normalizer','actor_rng','critic_rng',
            'reset_rng','scheduler_rng','env_steps','optimizer_updates','restore','parent'}
    if type(record) is not dict or set(record) != keys:
        raise ValueError('fresh receipt schema')
    for key in ('env_steps','optimizer_updates'):
        if type(record[key]) is not int or record[key] != 0:
            raise ValueError('fresh counters')
    if record['restore'] is not None or record['parent'] is not None:
        raise ValueError('fresh lineage cannot restore')
    if not all(_digest(record[key]) for key in keys-{'env_steps','optimizer_updates','restore','parent'}):
        raise ValueError('fresh digest')
    if len({record[k] for k in ('actor_rng','critic_rng','reset_rng','scheduler_rng')}) != 4:
        raise ValueError('RNG identity reused')
    return dict(schema_pass=True, actual_init_verified=False, runtime_authorized=False)


def command_identity(expected, actor, critic, native, reward, next_expected, next_actor, next_critic):
    """Canonical integer numerators: actual extraction is a separate obligation."""
    rows=(expected,actor,critic,native,reward,next_expected,next_actor,next_critic)
    if any(type(row) is not tuple or len(row)!=3 or any(type(x) is not int for x in row) for row in rows):
        raise ValueError('command witness schema')
    return all(row==expected for row in rows[1:5]) and next_actor==next_critic==next_expected
