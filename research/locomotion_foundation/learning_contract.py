"""Held LF0 command, physical and scratch-lineage evidence contracts."""
import math


def evidence_mode(qualification_only,raw_trace):
    """Learning authority and telemetry shape are independent.
    Compact ZERO-SGD qualification is not a production learner.
    """
    if type(qualification_only) is not bool or type(raw_trace) is not bool:
        raise ValueError('evidence mode')
    if raw_trace and not qualification_only:
        raise ValueError('raw trace is qualification only')
    return raw_trace


def rollout_shape(lanes, unroll, *, qualification_only):
    """Source guard only; an approved admission must impose exact smaller caps."""
    from .foundation_contract import LANES, UNROLL
    if (type(qualification_only) is not bool or type(lanes) is not int or type(unroll) is not int
        or not 1<=lanes<=LANES or not 1<=unroll<=UNROLL
        or (not qualification_only and (lanes,unroll)!=(LANES,UNROLL))):
        raise ValueError('rollout shape/mode')
    return lanes,unroll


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


def contact_slip_array(jp, active, load, foot_velocity, surface_velocity, normal, complete, *, per_foot=False, unloaded_ok=None):
    """Fixed [2, slots] contact witness; padded inactive rows are ignored.

    Contact IDs/geom pairs, actual solver normal loads, frame and completeness
    must be established before calling. No native extraction is implied.
    """
    shape=active.shape
    if (len(shape)!=2 or shape[0]!=2 or shape[1]<1 or active.dtype!=jp.bool_
            or load.shape!=shape or load.dtype!=jp.float32
            or complete.shape!=() or complete.dtype!=jp.bool_
            or any(x.shape!=shape+(3,) or x.dtype!=jp.float32
                   for x in (foot_velocity,surface_velocity,normal))):
        raise ValueError('contact array schema')
    # Default remains strict R0 (used by reset). Only actual per-slot proof may
    # permit a geometrically active but unloaded foot during dynamics.
    # R11 caller may pass the union of R8 separation and certified approach;
    # both carry zero weight. Reset callers still pass no proof.
    if unloaded_ok is None:unloaded_ok=jp.zeros_like(active)
    if unloaded_ok.shape!=shape or unloaded_ok.dtype!=jp.bool_:
        raise ValueError('unloaded proof schema')
    unloaded=jp.all(~active|unloaded_ok,axis=-1)
    mask=active[...,None]
    f=jp.where(mask,foot_velocity,0)
    s=jp.where(mask,surface_velocity,0)
    n=jp.where(mask,normal,0)
    load=jp.where(active,load,0)
    norm=jp.linalg.norm(n,axis=-1)
    unit=n/jp.where(norm>0,norm,1)[...,None]
    rel=f-s
    tangent=rel-jp.sum(rel*unit,axis=-1)[...,None]*unit
    speed=jp.linalg.norm(tangent,axis=-1)
    scale=jp.max(load,axis=-1)
    weights=load/jp.where(scale>0,scale,1)[...,None]
    total=jp.sum(weights,axis=-1)
    average=jp.sum(weights*speed,axis=-1)/jp.where(total>0,total,1)
    cost=jp.sum(average)
    valid=(complete & jp.all(jp.isfinite(f)) & jp.all(jp.isfinite(s))
           & jp.all(jp.isfinite(n)) & jp.all(jp.isfinite(load))
           & jp.all(load>=0) & jp.all(~active | ((norm>0)&jp.isfinite(norm)))
           & jp.all(jp.isfinite(speed)) & jp.all(~jp.any(active,axis=-1)|(total>0)|unloaded)
           & jp.isfinite(cost))
    return (cost,valid,average) if per_foot else (cost,valid)


def block_continuity(previous, current):
    """Metadata-only proposed block contract, not checkpoint verification."""
    keys={'lineage','snapshot','parent','block','env_steps','optimizer_updates'}
    for row in (previous,current):
        if type(row) is not dict or set(row)!=keys:
            raise ValueError('block schema')
        if not all(_digest(row[k]) for k in ('lineage','snapshot')):
            raise ValueError('block digest')
        if any(type(row[k]) is not int or row[k]<0 for k in ('block','env_steps','optimizer_updates')):
            raise ValueError('block counters')
        if row['block']==0 and (row['parent'] is not None or row['env_steps']!=0 or row['optimizer_updates']!=0):
            raise ValueError('initial block identity')
        if row['block']>0 and not _digest(row['parent']):
            raise ValueError('parent digest')
    return (previous['lineage']==current['lineage'] and previous['snapshot']==current['parent']
            and previous['snapshot']!=current['snapshot'] and current['block']==previous['block']+1
            and current['env_steps']-previous['env_steps']==9961472
            and current['optimizer_updates']-previous['optimizer_updates']==1520)


def gae_reference(rewards, values, bootstrap, termination, truncation, *, discount, lambda_, reward_scaling):
    """Independent scalar host replay of pinned Brax compute_gae (one lane).

    No normalization or optimizer update; float64 arithmetic is diagnostic.
    Truncation masks the delta and advantage exactly as the pinned source.
    """
    n=len(rewards)
    if n<1 or any(len(x)!=n for x in (values,termination,truncation)):
        raise ValueError('GAE shape')
    if any(type(x) is not bool for x in (*termination,*truncation)) or any(a and b for a,b in zip(termination,truncation)):
        raise ValueError('boundary identity')
    scalars=(*rewards,*values,bootstrap,discount,lambda_,reward_scaling)
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in scalars) or not 0<=discount<=1 or not 0<=lambda_<=1 or reward_scaling<=0:
        raise ValueError('GAE domain')
    scaled=[x*reward_scaling for x in rewards]
    vs=[0.0]*n
    acc=0.0
    for i in range(n-1,-1,-1):
        mask=not truncation[i]
        alive=not termination[i]
        nxt=values[i+1] if i+1<n else bootstrap
        delta=(scaled[i]+discount*alive*nxt-values[i])*mask
        acc=delta+discount*alive*mask*lambda_*acc
        vs[i]=values[i]+acc
    adv=[(scaled[i]+discount*(not termination[i])*(vs[i+1] if i+1<n else bootstrap)-values[i])*(not truncation[i]) for i in range(n)]
    if any(not math.isfinite(x) for x in (*vs,*adv)):
        raise ValueError('nonfinite GAE')
    return tuple(vs),tuple(adv)
