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
    tilt_slack: float
    capture_slack: float

    def __post_init__(self):
        v = (self.weight, self.progress_cap, self.episode_cap, self.tilt_ref,
             self.rate_ref, self.tilt_slack, self.capture_slack)
        if not (all(math.isfinite(x) for x in v)
                and 1e-9 <= self.weight <= 1 and 0 < self.progress_cap <= 1
                and 1e-9 <= self.episode_cap <= 1
                and 1e-6 <= self.tilt_ref <= math.pi
                and 1e-6 <= self.rate_ref <= 100
                and 0 <= self.tilt_slack <= math.pi and 0 <= self.capture_slack <= 1):
            raise ValueError('RAP_SPEC')


def posture_risk(xp, down, gyro, spec):
    """Absolute tilt (rad) and outward angular trend, not a viability model.

    down is unit WORLD-DOWN in the same body frame as gyro (rad/s).
    At upright, use the tilt speed norm (rotation about gravity is neutral).
    """
    f = xp.float32
    down, gyro = xp.asarray(down, f), xp.asarray(gyro, f)
    if down.shape != gyro.shape or down.shape[-1:] != (3,):
        raise ValueError('RAP_FRAME_SHAPE')
    valid = (xp.all(xp.isfinite(down) & xp.isfinite(gyro), axis=-1)
             & (xp.abs(xp.sum(down * down, axis=-1) - f(1)) <= f(.001)))
    sin_tilt = xp.hypot(down[..., 0], down[..., 1])
    tilt = xp.arctan2(sin_tilt, -down[..., 2]).astype(f)
    derivative = gyro[..., 1] * down[..., 0] - gyro[..., 0] * down[..., 1]
    regular = sin_tilt > f(1e-6)
    outward = xp.where(regular, xp.maximum(f(0), derivative / xp.where(regular, sin_tilt, f(1))),
                       xp.where(down[..., 2] < 0, xp.hypot(gyro[..., 0], gyro[..., 1]), f(0)))
    risk = f(.5) * (tilt / (tilt + f(spec.tilt_ref))
                     + outward / (outward + f(spec.rate_ref)))
    valid = valid & xp.isfinite(derivative) & xp.isfinite(outward) & xp.isfinite(risk)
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


def rap_step(xp, base, floor, used, armed, *, risk, tilt_pre, tilt_post,
             capture_pre, capture_post, requested_ok, opened, eligible,
             boundary, safe, valid, enabled, spec):
    """Positive complementary credit only; no penalty or action change.

    Pre/post tilt and V1 capture risk must use coherent native states and
    the SAME command/reference on each row. safe includes both endpoints and
    native safety. requested_ok is independently measured range feasibility.
    No control-magnitude preference; necessary strong safe actions can earn
    equal credit. Consume new risk lows even when no payout is allowed.
    """
    f = xp.float32
    zero = xp.zeros_like(base, dtype=f)
    if not enabled:
        return dict(delivered=base, desired=zero, floor=floor, used=used,
                    armed=armed, bad=xp.zeros_like(base, dtype=xp.bool_))
    for value in (base, floor, used, risk, tilt_pre, tilt_post, capture_pre, capture_post):
        if value.shape != base.shape or value.dtype != f:
            raise ValueError('RAP_FLOAT_SCHEMA')
    for flag in (armed, requested_ok, opened, eligible, boundary, safe, valid):
        if flag.shape != base.shape or flag.dtype != xp.bool_:
            raise ValueError('RAP_FLAG_SCHEMA')
    bounded = lambda x, high: xp.isfinite(x) & (x >= 0) & (x <= high)
    relevant = opened | eligible
    good = (xp.isfinite(base) & bounded(floor, f(1)) & bounded(used, f(spec.episode_cap))
            & ~(opened & eligible) & ~(boundary & relevant) & (~eligible | armed)
            & (~relevant | (valid & bounded(risk, f(1))
                            & bounded(tilt_pre, f(math.pi)) & bounded(tilt_post, f(math.pi))
                            & bounded(capture_pre, f(1)) & bounded(capture_post, f(1)))))
    compatible = ((tilt_post <= tilt_pre + f(spec.tilt_slack))
                  & (capture_post <= capture_pre + f(spec.capture_slack)))
    progress = xp.clip(floor - risk, f(0), f(spec.progress_cap))
    remaining = xp.maximum(f(0), f(spec.episode_cap) - used)
    want = xp.minimum(f(spec.weight) * progress, remaining)
    desired = xp.where(good & eligible & safe & requested_ok & compatible, want, zero).astype(f)
    delivered = xp.where(desired != 0, base + desired, base).astype(f)
    good = good & xp.isfinite(delivered)
    next_floor = xp.where(opened, risk, xp.where(eligible, xp.minimum(floor, risk), zero))
    next_used = xp.where(boundary, zero, xp.minimum(f(spec.episode_cap), used + desired))
    return dict(delivered=xp.where(good, delivered, base).astype(f),
                desired=xp.where(good, desired, zero).astype(f),
                floor=xp.where(good, next_floor, floor).astype(f),
                used=xp.where(good, next_used, used).astype(f),
                armed=xp.where(good, relevant & ~boundary, armed), bad=~good)


@dataclass(frozen=True)
class RecoverySpec:
    """Held outcome-credit parameters; no active defaults."""
    ticks: int
    tail_ticks: int
    weight: float
    progress_cap: float
    episode_cap: float
    risk_limit: float
    tilt_limit: float
    risk_slack: float
    tilt_slack: float

    def __post_init__(self):
        v = (self.weight, self.progress_cap, self.episode_cap,
             self.risk_limit, self.tilt_limit, self.risk_slack, self.tilt_slack)
        if not (type(self.ticks) is int and type(self.tail_ticks) is int
                and 2 <= self.tail_ticks <= self.ticks <= 100
                and all(math.isfinite(x) for x in v)
                and 1e-9 <= self.weight <= 1 and 0 < self.progress_cap <= 1
                and 1e-9 <= self.episode_cap <= 1
                and 0 < self.risk_limit <= .20 and 0 < self.tilt_limit <= math.sin(math.radians(7.5))**2
                and 0 <= self.risk_slack <= 1 and 0 <= self.tilt_slack <= 1):
            raise ValueError('RECOVERY_SPEC')


# Scores: V1 capture risk, tilt cost=(1+down_z)/2, native linear and yaw
# tracking (yaw divided by .75). Window must use a common command reference.
def recovery_quality(xp, scores):
    f = xp.float32
    angle_fraction = f(2 / math.pi) * xp.arcsin(xp.sqrt(xp.clip(scores[..., 1], f(0), f(1))))
    return (f(.25) * (f(2) - scores[..., 0] - angle_fraction
                      + scores[..., 2] + scores[..., 3])).astype(f)


def recovery_initial(xp, shape=()):
    z = {k: xp.zeros(shape, xp.float32) for k in ('used', 'best')}
    z.update(anchor=xp.zeros(shape + (4,), xp.float32),
             tail=xp.broadcast_to(xp.asarray([0, 0, 1, 1], xp.float32), shape + (4,)),
             ticks=xp.zeros(shape, xp.int32), armed=xp.zeros(shape, xp.bool_),
             block_safe=xp.zeros(shape, xp.bool_), tail_support=xp.ones(shape, xp.bool_))
    return z


def recovery_step(xp, base, old, *, scores, supported, opened, eligible, boundary,
                  safe, valid, enabled, spec):
    """Delayed reward for a safe, supported physical and tracking outcome.

    Allow temporary risk before the final tail. All rows must be safe; all
    tail rows must have actual load-qualified support. Absolute endpoint
    bounds are no looser than V1 completion proxies, not a viability proof.
    Only qualifying blocks update the episode-wide quality record. Actual
    repeats reanchor the comparison but cannot reset this record or budget.
    No future information, strategy selection, or new controller. Caller
    binds a common capture reference, native safety, support and chronology.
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
    bounded = lambda x: xp.isfinite(x) & (x >= 0) & (x <= 1)
    relevant = opened | eligible
    good = (xp.isfinite(base) & bounded(old['best'])
            & xp.isfinite(old['used']) & (old['used'] >= 0)
            & (old['used'] <= f(spec.episode_cap))
            & xp.all(bounded(old['anchor']) & bounded(old['tail']), axis=-1)
            & (old['ticks'] >= 0) & (old['ticks'] < spec.ticks)
            & (old['armed'] | (old['ticks'] == 0))
            & ~(opened & eligible) & ~(boundary & relevant)
            & (~eligible | old['armed'])
            & (~relevant | (valid & xp.all(bounded(scores), axis=-1))))
    ticks = old['ticks'] + i(1)
    end = eligible & (ticks == spec.ticks)
    tail_row = eligible & (ticks > spec.ticks - spec.tail_ticks)
    select = lambda mask, a, b: xp.where(mask[..., None], a, b)
    candidate = xp.concatenate((xp.maximum(old['tail'][..., :2], scores[..., :2]),
                                xp.minimum(old['tail'][..., 2:], scores[..., 2:])), axis=-1)
    tail = select(tail_row, candidate, old['tail'])
    tail_support = old['tail_support'] & (~tail_row | supported)
    anchor = old['anchor']
    q = recovery_quality(xp, tail)
    threshold = xp.maximum(old['best'], recovery_quality(xp, anchor))
    acceptable = ((tail[..., 0] <= f(spec.risk_limit))
                  & (tail[..., 1] <= f(spec.tilt_limit))
                  & (tail[..., 0] <= anchor[..., 0] + f(spec.risk_slack))
                  & (tail[..., 1] <= anchor[..., 1] + f(spec.tilt_slack))
                  & xp.all(tail[..., 2:] >= anchor[..., 2:], axis=-1))
    block_safe = old['block_safe'] & safe
    qualified = good & end & acceptable & block_safe & tail_support
    gain = xp.clip(q - threshold, f(0), f(spec.progress_cap))
    want = xp.minimum(f(spec.weight) * gain,
                      xp.maximum(f(0), f(spec.episode_cap) - old['used']))
    desired = xp.where(qualified, want, zero).astype(f)
    delivered = xp.where(desired != 0, base + desired, base).astype(f)
    good = good & xp.isfinite(delivered)
    keep = eligible & ~end
    carry = dict(used=xp.where(boundary, zero, xp.minimum(f(spec.episode_cap), old['used'] + desired)),
                 best=xp.where(boundary, zero, xp.where(qualified, xp.maximum(old['best'], q), old['best'])),
                 anchor=select(opened, scores, select(eligible, anchor, init['anchor'])),
                 tail=select(keep, tail, init['tail']),
                 ticks=xp.where(keep, ticks, i(0)),
                 armed=relevant & ~boundary,
                 block_safe=xp.where(opened | end, safe, keep & block_safe),
                 tail_support=xp.where(keep, tail_support, init['tail_support']))
    carry = {k: (select(good, v, old[k]) if v.ndim > good.ndim
                 else xp.where(good, v, old[k])).astype(old[k].dtype)
             for k, v in carry.items()}
    return dict(carry=carry, desired=xp.where(good, desired, zero).astype(f),
                delivered=xp.where(good, delivered, base).astype(f), bad=~good)
