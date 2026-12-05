"""Held reward-only reference; not imported by V1 or a runtime launcher.

All coefficients are explicit proposed parameters, never an active contract.
The future native adapter must bind pre-AutoReset observations, actual limits,
V1 event/eligibility, safety and an independent committed-reward checker.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RAPSpec:
    weight: float
    progress_cap: float
    episode_cap: float
    tilt_ref: float
    rate_ref: float
    projection_dt: float
    tilt_limit: float
    capture_limit: float

    def __post_init__(self):
        v = (self.weight, self.progress_cap, self.episode_cap, self.tilt_ref,
             self.rate_ref, self.projection_dt, self.tilt_limit, self.capture_limit)
        if not (all(math.isfinite(x) for x in v)
                and 1e-9 <= self.weight <= 1 and 1e-9 <= self.progress_cap <= 1
                and 1e-9 <= self.episode_cap <= 1
                and 1e-6 <= self.tilt_ref <= math.pi
                and 1e-6 <= self.rate_ref <= 100
                and .001 <= self.projection_dt <= .25
                and 1e-6 <= self.tilt_limit < math.pi / 2
                and 1e-6 <= self.capture_limit < 1):
            raise ValueError('RAP_SPEC')


def posture_risk(xp, down, gyro, spec):
    """Continuous short-horizon gravity-direction proxy, not a predictor.

    Rotate gravity with constant body gyro over a bounded short interval.
    This kinematic projection (angle capped at pi/2) is not a native rollout.
    down is world-down in the same body frame as gyro (rad/s).
    """
    f = xp.float32
    down, gyro = xp.asarray(down, f), xp.asarray(gyro, f)
    if down.shape != gyro.shape or down.shape[-1:] != (3,):
        raise ValueError('RAP_FRAME_SHAPE')
    norm = xp.hypot(xp.hypot(down[..., 0], down[..., 1]), down[..., 2])
    valid = (xp.all(xp.isfinite(down) & xp.isfinite(gyro), axis=-1)
             & xp.isfinite(norm) & (xp.abs(norm - f(1)) <= f(.0005)))
    # Substitute finite witnesses before computing the proxy on invalid rows.
    g = xp.where(valid[..., None], down, xp.asarray([0, 0, -1], f))
    w = xp.where(valid[..., None], gyro, f(0))
    tilt = xp.arctan2(xp.hypot(g[..., 0], g[..., 1]), -g[..., 2]).astype(f)
    speed = xp.hypot(xp.hypot(w[..., 0], w[..., 1]), w[..., 2])
    valid = valid & xp.isfinite(speed)
    speed = xp.where(valid, speed, f(0))
    w = xp.where(valid[..., None], w, f(0))
    axis = w / xp.where(speed > 0, speed, f(1))[..., None]
    phi = xp.minimum(speed, f(math.pi / (2 * spec.projection_dt))) * f(spec.projection_dt)
    cos_phi, sin_phi = xp.cos(phi)[..., None], xp.sin(phi)[..., None]
    projected = (g * cos_phi + xp.cross(g, axis) * sin_phi
                 + axis * xp.sum(g * axis, axis=-1, keepdims=True) * (f(1) - cos_phi))
    next_tilt = xp.arctan2(xp.hypot(projected[..., 0], projected[..., 1]), -projected[..., 2])
    outward = xp.maximum(f(0), next_tilt - tilt) / f(spec.projection_dt)
    risk = f(.5) * (tilt / (tilt + f(spec.tilt_ref))
                     + outward / (outward + f(spec.rate_ref)))
    valid = valid & xp.all(xp.isfinite(projected), axis=-1) & xp.isfinite(risk)
    return (xp.where(valid, risk, f(0)).astype(f),
            xp.where(valid, tilt, f(0)).astype(f), valid)


def requested_reserve(xp, ctrl, lo, hi, limited):
    """Diagnostic nearest requested-target bound; never a reward multiplier.

    Returns margin, actual requested-range feasibility, and input validity.
    This is not effective actuator force, torque or dynamic reserve.
    """
    f = xp.float32
    ctrl, lo, hi = (xp.asarray(x, f) for x in (ctrl, lo, hi))
    limited = xp.asarray(limited)
    if ctrl.shape[-1:] != (29,):
        raise ValueError('RAP_CONTROL_SHAPE')
    original_shape = ctrl.shape
    ctrl, lo, hi, limited = xp.broadcast_arrays(ctrl, lo, hi, limited)
    if ctrl.shape != original_shape:
        raise ValueError('RAP_RANGE_SHAPE')
    mask = limited == 1
    width = hi - lo
    valid = xp.all(xp.isfinite(ctrl) & ((limited == 0) | mask)
                   & (~mask | (xp.isfinite(lo) & xp.isfinite(hi)
                               & xp.isfinite(width) & (width >= 0))), axis=-1)
    # Mask unlimited axes before arithmetic; fixed limited axes have zero margin.
    a = xp.where(mask, ctrl - lo, f(0))
    b = xp.where(mask, hi - ctrl, f(0))
    variable = mask & (width > 0)
    denom = xp.where(variable, width, f(1))
    margin = xp.where(variable, xp.clip(f(2) * xp.minimum(a, b) / denom, f(0), f(1)),
                      xp.where(mask, f(0), f(1)))
    reserve = xp.min(margin, axis=-1)
    feasible = valid & xp.all(~mask | ((ctrl >= lo) & (ctrl <= hi)), axis=-1)
    return xp.where(valid, reserve, f(0)).astype(f), feasible, valid


def soft_envelope(xp, tilt, capture, tilt_ref, capture_ref):
    """Existing positive proxy references attenuate credit, not native safety."""
    f = xp.float32
    return xp.minimum(f(tilt_ref) / xp.maximum(f(tilt_ref), tilt),
                      f(capture_ref) / xp.maximum(f(capture_ref), capture))


def rap_initial(xp, shape=()):
    """Episode record; only a real boundary resets it."""
    return dict(floor=xp.ones(shape, xp.float32), used=xp.zeros(shape, xp.float32),
                armed=xp.zeros(shape, xp.bool_))


def rap_step(xp, base, floor, used, armed, *, risk_pre, risk, tilt_pre, tilt_post,
             capture_pre, capture_post, requested_ok, supported, opened, eligible,
             boundary, safe, valid, enabled, spec):
    """Reward novel, same-row, safe posture progress with a soft proxy envelope.

    Real push openings lower (never reset upward) the episode record without
    payout. Only qualified local progress can advance it thereafter. Credit
    is limited by BOTH local improvement and novel record improvement, so
    earlier blocked progress cannot be paid on a static or worsening row.
    Pre/post witnesses must be coherent native states at a common reference;
    safe must include native transition and endpoint checks. Support and
    individual pre/post proxy changes do not veto safe posture progress.
    No actuator magnitude bias; requested feasibility is retained.
    """
    f = xp.float32
    zero = xp.zeros_like(base, dtype=f)
    if not enabled:
        return dict(delivered=base, desired=zero, floor=floor, used=used,
                    armed=armed, bad=xp.zeros_like(base, dtype=xp.bool_))
    for value in (base, floor, used, risk_pre, risk, tilt_pre, tilt_post, capture_pre, capture_post):
        if value.shape != base.shape or value.dtype != f:
            raise ValueError('RAP_FLOAT_SCHEMA')
    for flag in (armed, requested_ok, supported, opened, eligible, boundary, safe, valid):
        if flag.shape != base.shape or flag.dtype != xp.bool_:
            raise ValueError('RAP_FLAG_SCHEMA')
    bounded = lambda x, high: xp.isfinite(x) & (x >= 0) & (x <= high)
    relevant = opened | eligible
    good = (xp.isfinite(base) & bounded(floor, f(1)) & bounded(used, f(spec.episode_cap))
            & ~(opened & eligible) & ~(boundary & relevant) & (~eligible | armed)
            & (~relevant | (valid & bounded(risk_pre, f(1)) & bounded(risk, f(1))
                            & bounded(tilt_pre, f(math.pi)) & bounded(tilt_post, f(math.pi))
                            & bounded(capture_pre, f(1)) & bounded(capture_post, f(1)))))
    factor = soft_envelope(xp, tilt_post, capture_post, spec.tilt_limit, spec.capture_limit)
    progress = xp.clip(xp.minimum(floor - risk, risk_pre - risk), f(0), f(spec.progress_cap))
    qualified = good & eligible & safe & requested_ok & (progress > 0)
    remaining = xp.maximum(f(0), f(spec.episode_cap) - used)
    want = xp.minimum(f(spec.weight) * progress * factor, remaining)
    desired = xp.where(qualified, want, zero).astype(f)
    delivered = xp.where(desired != 0, base + desired, base).astype(f)
    good = good & xp.isfinite(delivered)
    next_floor = xp.where(boundary, f(1), xp.where(opened | qualified, xp.minimum(floor, risk), floor))
    next_used = xp.where(boundary, zero, xp.minimum(f(spec.episode_cap), used + desired))
    return dict(delivered=xp.where(good, delivered, base).astype(f),
                desired=xp.where(good, desired, zero).astype(f),
                floor=xp.where(good, next_floor, floor).astype(f),
                used=xp.where(good, next_used, used).astype(f),
                armed=xp.where(good, relevant & ~boundary, armed), bad=~good)


@dataclass(frozen=True)
class RecoverySpec:
    """Held physical outcome credit; no production defaults."""
    tail_ticks: int
    weight: float
    progress_cap: float
    event_cap: float
    episode_cap: float
    risk_limit: float
    tilt_limit: float

    def __post_init__(self):
        v = tuple(vars(self).values())
        if not (type(self.tail_ticks) is int and 2 <= self.tail_ticks <= 100
                and all(math.isfinite(x) for x in v)
                and 1e-9 <= self.weight <= 1 and 1e-9 <= self.progress_cap <= 1
                and 1e-9 <= self.event_cap <= self.episode_cap <= 1
                and 0 < self.risk_limit <= .20
                and 0 < self.tilt_limit <= math.sin(math.radians(7.5))**2):
            raise ValueError('RECOVERY_SPEC')


# C, tilt cost=(1+down_z)/2, native linear and yaw tracking (yaw / .75).
def recovery_quality(xp, scores):
    """Physical proxy ONLY; V1 U/H and M30 own tracking."""
    f = xp.float32
    angle_fraction = f(2 / math.pi) * xp.arcsin(xp.sqrt(xp.clip(scores[..., 1], f(0), f(1))))
    return (f(.5) * (f(2) - scores[..., 0] - angle_fraction)).astype(f)


def recovery_initial(xp, shape=()):
    z = {k: xp.zeros(shape, xp.float32) for k in ('used', 'event_used', 'best')}
    z.update(worst=xp.ones(shape, xp.float32), ticks=xp.zeros(shape, xp.int32),
             armed=xp.zeros(shape, xp.bool_))
    return z


def recovery_step(xp, base, old, *, scores, supported, opened, eligible, boundary,
                  safe, valid, enabled, spec):
    """Credit sustained safe physical improvement on actual post-push rows.

    Each completed tail of consecutive qualified rows can advance the event
    record. A failed row clears the tail, not the record. No payout on opening,
    close, terminal/reset or incomplete tails. Only an actual external event
    may reanchor the record; episode cap remains across events. Endpoint
    references are V1 proxies, not a viability proof. Soft attenuation uses
    existing references at the confirming row; no tracking or per-axis anchor
    gate. Keep a loaded, safe tail as outcome evidence, not a motion rule.
    Caller binds coherent command/reference, native safety and loaded support.
    """
    f, i = xp.float32, xp.int32
    zero = xp.zeros_like(base, dtype=f)
    if not enabled:
        return dict(carry=old, desired=zero, delivered=base,
                    bad=xp.zeros_like(base, dtype=xp.bool_))
    if base.dtype != f or scores.shape != base.shape + (4,) or scores.dtype != f:
        raise ValueError('RECOVERY_SCORE_SCHEMA')
    init = recovery_initial(xp, base.shape)
    for k, v in init.items():
        if old[k].shape != v.shape or old[k].dtype != v.dtype:
            raise ValueError('RECOVERY_CARRY_SCHEMA ' + k)
    for flag in (supported, opened, eligible, boundary, safe, valid):
        if flag.shape != base.shape or flag.dtype != xp.bool_:
            raise ValueError('RECOVERY_FLAG_SCHEMA')
    bounded = lambda x, high=f(1): xp.isfinite(x) & (x >= 0) & (x <= high)
    relevant = opened | eligible
    good = (xp.isfinite(base) & bounded(old['best']) & bounded(old['worst'])
            & bounded(old['used'], f(spec.episode_cap))
            & bounded(old['event_used'], f(spec.event_cap))
            & (old['event_used'] <= old['used'])
            & (old['ticks'] >= 0) & (old['ticks'] < spec.tail_ticks)
            & (old['armed'] | (old['ticks'] == 0))
            & ~(opened & eligible) & ~(boundary & relevant)
            & (~eligible | old['armed'])
            & (~relevant | (valid & xp.all(bounded(scores), axis=-1))))
    scores = xp.where((relevant & good)[..., None], scores, f(0))
    q = recovery_quality(xp, scores)
    acceptable = good & eligible & safe & supported & (q > old['best'])
    angle = f(2) * xp.arcsin(xp.sqrt(scores[..., 1]))
    factor = soft_envelope(xp, angle, scores[..., 0],
                           2 * math.asin(math.sqrt(spec.tilt_limit)), spec.risk_limit)
    ticks = xp.where(acceptable, old['ticks'] + i(1), i(0))
    worst = xp.minimum(old['worst'], q)
    end = acceptable & (ticks == spec.tail_ticks)
    gain = xp.clip(worst - old['best'], f(0), f(spec.progress_cap))
    remaining = xp.maximum(f(0), xp.minimum(f(spec.event_cap) - old['event_used'],
                                            f(spec.episode_cap) - old['used']))
    desired = xp.where(end, xp.minimum(f(spec.weight)*gain*factor, remaining), zero).astype(f)
    delivered = xp.where(desired != 0, base + desired, base).astype(f)
    good = good & xp.isfinite(delivered)
    keep = acceptable & ~end
    carry = dict(used=xp.where(boundary, zero, xp.minimum(f(spec.episode_cap), old['used'] + desired)),
                 event_used=xp.where(boundary | opened, zero, xp.minimum(f(spec.event_cap), old['event_used'] + desired)),
                 best=xp.where(boundary, zero, xp.where(opened, q, xp.where(end, xp.maximum(old['best'], worst), old['best']))),
                 worst=xp.where(keep, worst, f(1)), ticks=xp.where(keep, ticks, i(0)), armed=relevant & ~boundary)
    carry = {k: xp.where(good, v, old[k]).astype(old[k].dtype) for k,v in carry.items()}
    return dict(carry=carry, desired=xp.where(good, desired, zero).astype(f),
                delivered=xp.where(good, delivered, base).astype(f), bad=~good)


def combined_initial(xp, shape=()):
    return {k: xp.zeros(shape, xp.float32) for k in ('rap_sum', 'rec_sum', 'used')}


def combine_step(xp, base, old, *, rap, rec, opened, eligible, boundary,
                 safe, valid, enabled, episode_cap):
    """Reference conservative overlap envelope; not a native adapter.

    Both proposals must be computed independently from the same V1 base.
    For each actual event, credit increases in max(cumulative RAP, cumulative
    REC), not their sum, and apply a shared episode budget. Never repay clipped
    credit. Do not change either candidate's internal accounting. This can
    suppress complementary credit; it is an explicit held conservative choice,
    not proof of causal overlap. Caller rejects bad rows before SGD.
    """
    f = xp.float32
    zero = xp.zeros_like(base, dtype=f)
    if not enabled:
        return dict(carry=old, desired=zero, delivered=base, bad=xp.zeros_like(base,dtype=xp.bool_))
    if not math.isfinite(episode_cap) or not 1e-9 <= episode_cap <= 1:
        raise ValueError('COMBINED_CAP')
    for x in (base, rap, rec, *old.values()):
        if x.shape != base.shape or x.dtype != f: raise ValueError('COMBINED_FLOAT_SCHEMA')
    for flag in (opened, eligible, boundary, safe, valid):
        if flag.shape != base.shape or flag.dtype != xp.bool_: raise ValueError('COMBINED_FLAG_SCHEMA')
    nonneg = lambda x: xp.isfinite(x)&(x>=0)&(x<=f(1))
    good = (xp.isfinite(base)&nonneg(rap)&nonneg(rec)&nonneg(old['rap_sum'])&nonneg(old['rec_sum'])
            &nonneg(old['used'])&(old['used']<=f(episode_cap))
            &~(opened&eligible)&~(boundary&(opened|eligible))
            &((eligible&safe&valid)|((rap==0)&(rec==0)))&(~(opened|eligible)|valid))
    reset = boundary|opened
    a = xp.where(reset, zero, old['rap_sum']+rap)
    b = xp.where(reset, zero, old['rec_sum']+rec)
    gain = xp.maximum(zero, xp.maximum(a,b)-xp.maximum(old['rap_sum'],old['rec_sum']))
    desired = xp.where(good&eligible&safe, xp.minimum(gain, xp.maximum(zero,f(episode_cap)-old['used'])),zero).astype(f)
    delivered = xp.where(desired!=0,base+desired,base).astype(f)
    good = good&nonneg(a)&nonneg(b)&xp.isfinite(delivered)
    carry = dict(rap_sum=a,rec_sum=b,used=xp.where(boundary,zero,xp.minimum(f(episode_cap),old['used']+desired)))
    carry = {k:xp.where(good,v,old[k]).astype(f) for k,v in carry.items()}
    return dict(carry=carry,desired=xp.where(good,desired,zero).astype(f),delivered=xp.where(good,delivered,base).astype(f),bad=~good)


def coordination_audit(xp, *, loads, contacts, group_hxy, total_hxy, mass, ref_height,
                       force_ratio, tracking, safe, valid, complete, resumed,
                       load_threshold, accept_load, confirm_ticks):
    """Held host-side C07/C08 evidence, not a reward or native adapter.

    Time-major event trace, from pre-push sample through actual close. Loads
    use V1 normalized units; contacts are independent physical foot contacts.
    group_hxy contains world-horizontal angular momentum about the system
    CoM for disjoint exhaustive body groups (including orbital terms).
    total_hxy is an independently computed total angular momentum witness.
    force_ratio is actual per-actuator absolute force / applicable limit;
    missing/unlimited force evidence must make valid false, not fabricate zero.
    complete and resumed require independently verified event/command history.
    A step here is a witnessed contact loss followed by sustained loaded
    recontact, not a V1 P/T confirmation. Simultaneous foot returns are reported
    separately. No count, momentum or force statistic is a reward target.
    """
    f, b = xp.float32, xp.bool_
    arrays = (loads, contacts, group_hxy, total_hxy, force_ratio, tracking, safe, valid)
    if any(not hasattr(x, 'shape') for x in arrays):
        raise ValueError('COORD_ARRAY_SCHEMA')
    n = loads.shape[0] if loads.ndim == 2 else 0
    if (n < 2 or loads.shape != (n, 2) or contacts.shape != (n, 2)
            or group_hxy.ndim != 3 or group_hxy.shape[0] != n
            or group_hxy.shape[1] < 2 or group_hxy.shape[2] != 2
            or total_hxy.shape != (n, 2) or force_ratio.shape != (n, 29) or tracking.shape != (n, 2)
            or safe.shape != (n,) or valid.shape != (n,)
            or any(x.dtype != f for x in (loads, group_hxy, total_hxy, force_ratio, tracking))
            or any(x.dtype != b for x in (contacts, safe, valid))
            or type(complete) is not bool or type(resumed) is not bool):
        raise ValueError('COORD_ARRAY_SCHEMA')
    if (type(confirm_ticks) is not int or not 1 <= confirm_ticks <= 100
            or not all(math.isfinite(x) for x in (mass, ref_height, load_threshold, accept_load))
            or mass <= 0 or ref_height <= 0 or not 0 < load_threshold <= accept_load):
        raise ValueError('COORD_SPEC')
    good = bool(xp.all(valid) and xp.all(xp.isfinite(loads) & (loads >= 0))
                and xp.all(xp.isfinite(group_hxy)) and xp.all(xp.isfinite(total_hxy))
                and xp.all(xp.isfinite(force_ratio) & (force_ratio >= 0))
                and xp.all(xp.isfinite(tracking) & (tracking >= 0) & (tracking <= 1))
                and not xp.any((loads >= load_threshold) & ~contacts))
    if not good:
        return dict(valid=False, step_class='UNKNOWN', safe_resumption=False,
                    step_count=None, reason='INVALID_WITNESS')
    loaded = contacts & (loads >= load_threshold)
    accepted = contacts & (loads >= accept_load)
    left_censored = not bool(xp.all(contacts[0]))
    ambiguous_recontact = False
    pending = [False, False]
    seen_loaded = [bool(loaded[0, j]) for j in range(2)]
    streak = [0, 0]
    counts = [0, 0]
    returns = []
    for t in range(1, n):
        row_returns = []
        for j in range(2):
            if not bool(contacts[t, j]):
                if seen_loaded[j] and bool(contacts[t-1, j]):
                    ambiguous_recontact = ambiguous_recontact or pending[j]
                    pending[j] = True
                elif not pending[j]:
                    left_censored = True
                streak[j] = 0
            elif pending[j]:
                streak[j] = streak[j] + 1 if bool(accepted[t, j]) else 0
                if streak[j] == confirm_ticks:
                    counts[j] += 1
                    row_returns.append(j)
                    pending[j], streak[j] = False, 0
            seen_loaded[j] = seen_loaded[j] or bool(loaded[t, j])
        if row_returns:
            returns.append((t, tuple(row_returns)))
    right_censored = any(pending)
    known = complete and not left_censored and not right_censored and not ambiguous_recontact
    count = sum(counts)
    step_class = ('NO_STEP' if count == 0 else 'ONE_STEP' if count == 1 else 'MULTI_STEP') if known else 'UNKNOWN'
    # Use float64 host arithmetic for the descriptive physical statistics.
    norm = mass * math.sqrt(9.81 * ref_height) * ref_height
    groups = xp.asarray(group_hxy, xp.float64)
    total = xp.asarray(total_hxy, xp.float64)
    rounding = 8 * xp.finfo(f).eps * xp.sum(xp.abs(groups), axis=1)
    if (not math.isfinite(norm) or norm <= 0
            or not bool(xp.all(xp.abs(xp.sum(groups, axis=1) - total) <= rounding))):
        return dict(valid=False, step_class='UNKNOWN', safe_resumption=False,
                    step_count=None, reason='INVALID_MOMENTUM')
    h = groups / norm
    net = xp.linalg.norm(total / norm, axis=-1)
    group = xp.linalg.norm(h, axis=-1)
    if not bool(xp.all(xp.isfinite(net)) & xp.all(xp.isfinite(group))):
        return dict(valid=False, step_class='UNKNOWN', safe_resumption=False,
                    step_count=None, reason='INVALID_MOMENTUM')
    force_exceeded = bool(xp.any(force_ratio > f(1)))
    return dict(valid=True, step_class=step_class, step_count=count if known else None,
                observed_returns=count, per_foot_returns=tuple(counts), return_rows=tuple(returns),
                simultaneous_returns=sum(len(js) == 2 for _, js in returns),
                left_censored=left_censored, right_censored=right_censored,
                ambiguous_recontact=ambiguous_recontact,
                safe_resumption=bool(complete and resumed and xp.all(safe) and xp.any(loaded[-1])
                                     and not force_exceeded),
                force_limit_exceeded=force_exceeded,
                peak_net_h=float(xp.max(net)), final_net_h=float(net[-1]),
                peak_group_h=tuple(float(x) for x in xp.max(group, axis=0)),
                peak_force_ratio=float(xp.max(force_ratio)),
                max_force_ratio_by_joint=tuple(float(x) for x in xp.max(force_ratio, axis=0)),
                airborne_rows=int(xp.sum(~xp.any(contacts, axis=1))),
                minimum_tracking=tuple(float(x) for x in xp.min(tracking, axis=0)),
                final_tracking=tuple(float(x) for x in tracking[-1]))


def integrated_initial(xp, shape=()):
    """Held reward-side state only; V1 carry stays separate and immutable."""
    return dict(rap=rap_initial(xp, shape), rec=recovery_initial(xp, shape),
                combined=combined_initial(xp, shape))


def integrated_step(xp, v1_old, old, w, source, physical, *, enabled,
                    rap_spec, rec_spec, episode_cap):
    """Host reference composition with exact V1 transition; NOT native binding.

    physical supplies coherent same-row pre/post body-frame down and gyro,
    requested-range feasibility and a boolean validity witness. Native binding
    must independently prove frame, chronology, actual limits and safety.
    WBC remains an independent trace audit; it is never a reward gate.
    The enable flag is static per run, not a dynamic policy control.
    """
    from .reward import transition
    v1_next, v1 = transition(xp, v1_old, w, source)
    out = extension_from_v1(xp, v1, old, w, source, physical, enabled=enabled,
                            rap_spec=rap_spec, rec_spec=rec_spec, episode_cap=episode_cap)
    return dict(v1_carry=v1_next, v1=v1, **out)


def extension_from_v1(xp, v1, old, w, source, physical, *, enabled,
                      rap_spec, rec_spec, episode_cap):
    """Compose once from the exact delivered V1 output; no V1 recomputation."""
    f = xp.float32
    base = v1['delivered']
    zero = xp.zeros_like(base, dtype=f)
    bad_v1 = v1['bad'] != 0
    if not enabled:
        return dict(carry=old, delivered=base,
                    rap=zero, rec=zero, desired=zero, actual_delta=zero, bad=bad_v1)
    if base.dtype != f:
        raise ValueError('INTEGRATED_BASE_SCHEMA')
    for key in ('valid', 'requested_ok'):
        x = physical[key]
        if x.shape != base.shape or x.dtype != xp.bool_:
            raise ValueError('INTEGRATED_FLAG_SCHEMA ' + key)
    for key in ('pre_down', 'post_down', 'pre_gyro', 'post_gyro'):
        x = physical[key]
        if x.shape != base.shape + (3,) or x.dtype != f:
            raise ValueError('INTEGRATED_PHYSICAL_SCHEMA ' + key)
    pre, tpre, vp = posture_risk(xp, physical['pre_down'], physical['pre_gyro'], rap_spec)
    post, tpost, vn = posture_risk(xp, physical['post_down'], physical['post_gyro'], rap_spec)
    opened = ((v1['opened'] != 0) | (v1['restarted'] != 0)) & ~bad_v1
    # A V1 completion/expiry close may still be eligible for V1. The held
    # extension explicitly excludes that closing row, not V1's H payout.
    eligible = (v1['eligible'] != 0) & (v1['closed'] == 0) & ~bad_v1
    boundary = source['boundary']
    safe = w['safe'] == 1
    supported = v1['mode'] != 0
    valid = physical['valid'] & vp & vn & ~bad_v1
    flags = dict(opened=opened, eligible=eligible, boundary=boundary,
                 safe=safe, valid=valid, enabled=True)
    a = rap_step(xp, base, **old['rap'], risk_pre=pre, risk=post,
                 tilt_pre=tpre, tilt_post=tpost, capture_pre=v1['risk_pre'],
                 capture_post=v1['risk_post'], requested_ok=physical['requested_ok'],
                 supported=supported, spec=rap_spec, **flags)
    # Same safety and requested-range feasibility for REC; preserve native
    # V1 safety rather than allowing a bad requested target to get REC credit.
    rec_flags = {**flags, 'safe': safe & physical['requested_ok']}
    scores = xp.stack((v1['risk_post'], xp.sin(tpost / f(2))**2,
                       w['track_l'], w['track_a'] / f(.75)), axis=-1).astype(f)
    b = recovery_step(xp, base, old['rec'], scores=scores, supported=supported,
                      spec=rec_spec, **rec_flags)
    z = combine_step(xp, base, old['combined'], rap=a['desired'], rec=b['desired'],
                     episode_cap=episode_cap, **rec_flags)
    bad = bad_v1 | a['bad'] | b['bad'] | z['bad']
    # One bad component rejects the whole extension row, including its carry.
    # A future actual-batch checker must reject the unroll before SGD.
    new = dict(rap={k:a[k] for k in old['rap']}, rec=b['carry'], combined=z['carry'])
    carry = {g:{k:xp.where(bad, old[g][k], v).astype(v.dtype)
                for k,v in values.items()} for g,values in new.items()}
    delivered = xp.where(bad, base, z['delivered']).astype(f)
    return dict(carry=carry, delivered=delivered,
                rap=xp.where(bad, zero, a['desired']).astype(f),
                rec=xp.where(bad, zero, b['desired']).astype(f),
                desired=xp.where(bad, zero, z['desired']).astype(f),
                actual_delta=(delivered-base).astype(f), bad=bad)


# Held native-binding schema; separate namespace, never used by historical V1.
EXT_PREFIX = 'iarlex_'
PHYSICAL_KEYS = ('pre_down', 'post_down', 'pre_gyro', 'post_gyro', 'requested_ok', 'valid')
EXT_OUTPUT = ('rap', 'rec', 'desired', 'actual_delta', 'delivered', 'bad')


def binding_fields(xp, shape=()):
    out = {EXT_PREFIX+k:xp.zeros(shape+(3,),xp.float32) for k in PHYSICAL_KEYS[:4]}
    out.update({EXT_PREFIX+k:xp.zeros(shape,xp.bool_) for k in PHYSICAL_KEYS[4:]})
    out.update({EXT_PREFIX+k:xp.zeros(shape,xp.bool_ if k=='bad' else xp.float32)
                for k in EXT_OUTPUT})
    for group, values in integrated_initial(xp,shape).items():
        out.update({EXT_PREFIX+group+'_'+k:v for k,v in values.items()})
    return out


def binding_carry(xp, fields):
    return {g:{k:fields[EXT_PREFIX+g+'_'+k] for k in values}
            for g,values in integrated_initial(xp).items()}


def binding_row(xp, v1, old, w, source, physical, *, enabled, rap_spec, rec_spec, episode_cap):
    """Pack actual native witnesses and extension output without changing V1."""
    result = extension_from_v1(xp,v1,old,w,source,physical,enabled=enabled,
                               rap_spec=rap_spec,rec_spec=rec_spec,episode_cap=episode_cap)
    fields = {EXT_PREFIX+k:physical[k] for k in PHYSICAL_KEYS}
    fields.update({EXT_PREFIX+k:result[k] for k in EXT_OUTPUT})
    for g,values in result['carry'].items():
        fields.update({EXT_PREFIX+g+'_'+k:v for k,v in values.items()})
    return fields,result['delivered']


def binding_replay(xp, reward, discount, obs, next_obs, fields, before, after,
                   v1, w, source, ctrl_excess, v1_bad, *, enabled, rap_spec,
                   rec_spec, episode_cap):
    """Held actual Transition guard; caller MUST independently validate V1 first.

    Time is axis 1. Reconstruct previous carry including unroll edges, verify
    exact output and committed reward, use the pinned privileged observation
    gyro/gravity slices as independent witnesses. Terminal next_obs can be
    AutoReset: no extension on those rows, do not compare reset to pre-reset.
    A true mask means reject the complete unroll before SGD.
    """
    from .state import exact
    f = xp.float32
    if reward.ndim!=2 or reward.dtype!=f or discount.shape!=reward.shape:
        raise ValueError('EXT_BATCH_SCHEMA')
    sh=reward.shape
    schema=binding_fields(xp,sh)
    edge=binding_fields(xp,(sh[0],))
    for mapping,expected in ((fields,schema),(before,edge),(after,edge)):
        if {k for k in mapping if k.startswith(EXT_PREFIX)}!=set(expected):
            raise ValueError('EXT_FIELD_KEYS')
        for k,v in expected.items():
            a=mapping[k]
            if a.shape!=v.shape or a.dtype!=v.dtype:
                raise ValueError('EXT_FIELD_SCHEMA '+k)
    if v1_bad.shape!=sh or v1_bad.dtype!=xp.bool_:
        raise ValueError('EXT_V1_BAD_SCHEMA')
    if (obs.shape!=next_obs.shape or obs.shape[:2]!=sh or obs.ndim!=3
            or obs.shape[-1]<115 or obs.dtype!=f or next_obs.dtype!=f):
        raise ValueError('EXT_OBSERVATION_SCHEMA')
    if ctrl_excess.shape!=sh or ctrl_excess.dtype!=xp.int32:
        raise ValueError('EXT_CONTROL_SCHEMA')
    physical={k:fields[EXT_PREFIX+k] for k in PHYSICAL_KEYS}
    old={g:{k:xp.concatenate((before[EXT_PREFIX+g+'_'+k][:,None],
                              fields[EXT_PREFIX+g+'_'+k][:,:-1]),axis=1)
            for k in values} for g,values in integrated_initial(xp).items()}
    expected,delivered=binding_row(xp,v1,old,w,source,physical,enabled=enabled,
                                   rap_spec=rap_spec,rec_spec=rec_spec,episode_cap=episode_cap)
    bad=v1_bad|expected[EXT_PREFIX+'bad']|~exact(xp,reward,delivered)
    for k in schema:
        same=exact(xp,fields[k],expected[k]); end=exact(xp,fields[k][:,-1],after[k])
        if same.ndim==3: same=xp.all(same,axis=-1); end=xp.all(end,axis=-1)
        bad=bad|~same|~end[:,None]
    active=((v1['opened']!=0)|(v1['restarted']!=0)|
            ((v1['eligible']!=0)&(v1['closed']==0))) & (v1['bad']==0)
    # Exact source gyro and gravity are appended at [103:106], [109:112].
    # This is the pelvis frame, distinct from V1's torso tilt witness.
    if enabled:
        pre_match=xp.all(exact(xp,physical['pre_gyro'],obs[...,103:106]) &
                         exact(xp,physical['pre_down'],obs[...,109:112]),axis=-1)
        post_match=xp.all(exact(xp,physical['post_gyro'],next_obs[...,103:106]) &
                          exact(xp,physical['post_down'],next_obs[...,109:112]),axis=-1)
        bad=bad|(active&(~pre_match|~post_match|~physical['valid']|
                         (discount==0)|((ctrl_excess!=0)&(ctrl_excess!=1))|
                         (physical['requested_ok']!=(ctrl_excess==0))))
    permitted=active&(v1['eligible']!=0)&(v1['closed']==0)&(w['safe']==1)&physical['requested_ok']&enabled
    bad=bad|(~permitted&~exact(xp,reward,v1['delivered']))
    return bad

# Offline evidence only. No reward, policy feature, native or optimizer change.
def recovery_outcome_audit(xp, trace, *, reward, v1_reward, command, original_command,
                           velocity, terminal):
    """Assess independent physical outcome alongside actual marginal credit.

    Caller supplies complete pre-push-to-assessment trace from independent
    native witnesses. Velocity is pelvis local vx,vy,yaw gyro; command is the
    actual native command each row. Reuse V1 tracking tolerances and duration
    as a descriptive resumption witness, NOT the frozen recovery5 evaluator.
    Incomplete/changed-command outcomes are censored, not failed successes.
    """
    from . import config as c
    f, b = xp.float32, xp.bool_
    n = trace['loads'].shape[0]
    if (reward.shape != (n,) or v1_reward.shape != (n,) or terminal.shape != (n,)
            or command.shape != (n,3) or velocity.shape != (n,3)
            or original_command.shape != (3,) or terminal.dtype != b
            or any(x.dtype != f for x in (reward,v1_reward,command,velocity,original_command))
            or not all(bool(xp.all(xp.isfinite(x))) for x in (reward,v1_reward,command,velocity,original_command))
            or bool(xp.any(terminal[:-1]))):
        raise ValueError('OUTCOME_TRACE_SCHEMA')
    delta = reward.astype(xp.float64)-v1_reward.astype(xp.float64)
    if bool(xp.any(delta<0)):
        raise ValueError('OUTCOME_NEGATIVE_EXTENSION')
    same = xp.all(command==original_command,axis=-1)
    err = velocity-original_command
    track = (xp.linalg.norm(err[:,:2],axis=-1)<=f(.20)) & (xp.abs(err[:,2])<=f(.30))
    qualified = track & same & trace['safe'] & trace['valid'] & ~terminal
    tail=0
    for ok in qualified:
        tail=tail+1 if bool(ok) else 0
    resumed = tail>=c.STABLE and bool(xp.all(same)) and bool(trace['complete'])
    wbc = coordination_audit(xp,**dict(trace,resumed=resumed))
    if not wbc['valid']:
        outcome='INVALID'
    elif bool(terminal[-1]):
        outcome='TERMINATED'
    elif not bool(trace['complete']) or not bool(xp.all(same)):
        outcome='CENSORED'
    elif not bool(xp.all(trace['safe'])) or wbc['force_limit_exceeded']:
        outcome='UNSAFE'
    elif wbc['safe_resumption']:
        outcome='SAFE_RESUMPTION'
    else:
        outcome='NOT_RESUMED'
    return dict(outcome=outcome,actual_credit=float(xp.sum(delta)),
                credited_rows=int(xp.sum(delta>0)),tracking_tail=tail,wbc=wbc)


def temporal_credit_shadow(xp, reward, v1_reward, discount, truncation, *, gamma, scaling, gae_lambda):
    """Fixed-trajectory, fixed-critic descriptive sensitivity; not actual PPO.

    Time last. Inputs are actual float32 delivered rewards, NOT proposals.
    Truncation masks the TD contribution and recursion as in masked GAE;
    termination prevents future propagation. No optimizer, no normalization,
    no critic fitting; gamma/scaling/lambda are explicit caller inputs.
    """
    f=xp.float32
    if (reward.ndim<1 or reward.shape[-1]<1 or any(x.shape!=reward.shape for x in (v1_reward,discount,truncation))
            or any(x.dtype!=f for x in (reward,v1_reward,discount,truncation))
            or not all(bool(xp.all(xp.isfinite(x))) for x in (reward,v1_reward,discount,truncation))
            or not bool(xp.all(((discount==0)|(discount==1))&((truncation==0)|(truncation==1))))
            or not all(math.isfinite(x) for x in (gamma,scaling,gae_lambda))
            or not 0<=gamma<=1 or not 0<=gae_lambda<=1 or scaling<=0):
        raise ValueError('TEMPORAL_SHADOW_SCHEMA')
    # Compute scaled reward difference AFTER the actual float32 multiply.
    dr=(reward*f(scaling)).astype(xp.float64)-(v1_reward*f(scaling)).astype(xp.float64)
    if bool(xp.any(dr<0)):raise ValueError('TEMPORAL_NEGATIVE_EXTENSION')
    mask=1-truncation.astype(xp.float64)
    continuation=1-(1-discount.astype(xp.float64))*mask
    td=dr*mask
    acc=xp.zeros(reward.shape[:-1],xp.float64); terms=[]
    for t in reversed(range(reward.shape[-1])):
        acc=td[...,t]+gamma*gae_lambda*continuation[...,t]*mask[...,t]*acc
        terms.append(acc)
    value=xp.stack(terms[::-1],axis=-1)
    following=xp.concatenate((value[...,1:],xp.zeros_like(value[...,:1])),axis=-1)
    advantage=(dr+gamma*continuation*following)*mask
    return dict(scaled_delta=dr,value_target_delta=value,raw_advantage_delta=advantage)


def actor_alias_audit(xp, obs_a, obs_b, action_a, action_b, outcome_a, outcome_b):
    """Exact paired observable/action collision; no predictor or new feature.

    Caller must match actual disturbance/command/phase and episode provenance.
    A synthetic collision demonstrates a logical limit only, not real frequency.
    Equal action/observation with different outcomes cannot prove a causal
    action ranking; unequal observations do not establish sufficiency either.
    """
    f=xp.float32
    if (obs_a.shape!=(103,) or obs_b.shape!=(103,) or action_a.shape!=(29,) or action_b.shape!=(29,)
            or any(x.dtype!=f for x in (obs_a,obs_b,action_a,action_b))
            or not all(bool(xp.all(xp.isfinite(x))) for x in (obs_a,obs_b,action_a,action_b))):
        raise ValueError('ACTOR_ALIAS_SCHEMA')
    admissible={'SAFE_RESUMPTION','NOT_RESUMED','UNSAFE','TERMINATED'}
    same_obs=bool(xp.all(obs_a==obs_b));same_action=bool(xp.all(action_a==action_b))
    known=outcome_a in admissible and outcome_b in admissible
    return dict(same_observation=same_obs,same_action=same_action,known=known,
                outcome_disagreement=bool(known and outcome_a!=outcome_b),
                alias_counterexample=bool(known and same_obs and same_action and outcome_a!=outcome_b))
