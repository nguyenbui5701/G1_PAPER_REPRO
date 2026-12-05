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
    reserve_mix: float
    rate_ref: float

    def __post_init__(self):
        v = (self.weight, self.progress_cap, self.episode_cap,
             self.reserve_mix, self.rate_ref)
        if not (all(math.isfinite(x) for x in v) and self.weight > 0
                and 0 < self.progress_cap <= 1 and self.episode_cap > 0
                and 0 <= self.reserve_mix <= 1 and self.rate_ref > 0):
            raise ValueError('RAP_SPEC')


def outward_risk(xp, down, gyro, spec):
    """Dimensionless outward tilt trend: d(1+down_z)/dt, not viability.

    down is unit WORLD-DOWN expressed in the same body frame as gyro (rad/s).
    """
    f = xp.float32
    down, gyro = xp.asarray(down, f), xp.asarray(gyro, f)
    if down.shape != gyro.shape or down.shape[-1:] != (3,):
        raise ValueError('RAP_FRAME_SHAPE')
    valid = (xp.all(xp.isfinite(down) & xp.isfinite(gyro), axis=-1)
             & (xp.abs(xp.sum(down * down, axis=-1) - f(1)) <= f(.001)))
    rate = gyro[..., 1] * down[..., 0] - gyro[..., 0] * down[..., 1]
    valid = valid & xp.isfinite(rate)
    risk = xp.clip(rate / f(spec.rate_ref), f(0), f(1))
    return xp.where(valid, risk, f(0)).astype(f), valid


def requested_reserve(xp, ctrl, lo, hi, limited):
    """Nearest requested-control bound, not torque or dynamic reserve."""
    f = xp.float32
    ctrl, lo, hi = (xp.asarray(x, f) for x in (ctrl, lo, hi))
    limited = xp.asarray(limited)
    if ctrl.shape[-1:] != (29,):
        raise ValueError('RAP_CONTROL_SHAPE')
    ctrl, lo, hi, limited = xp.broadcast_arrays(ctrl, lo, hi, limited)
    if ctrl.shape[-1:] != (29,):
        raise ValueError('RAP_RANGE_SHAPE')
    mask = limited == 1
    width = hi - lo
    valid = xp.all(xp.isfinite(ctrl) & ((limited == 0) | mask)
                   & (~mask | (xp.isfinite(lo) & xp.isfinite(hi)
                               & xp.isfinite(width) & (width >= 0))), axis=-1)
    denom = xp.where(mask & (width > 0), width, f(1))
    margin = xp.clip(f(2) * xp.minimum(ctrl - lo, hi - ctrl) / denom, f(0), f(1))
    margin = xp.where(mask, xp.where(width > 0, margin, f(0)), f(1))
    reserve = xp.min(margin, axis=-1)
    return xp.where(valid, reserve, f(0)).astype(f), valid


def rap_step(xp, base, floor, used, armed, *, risk, reserve, opened,
             eligible, boundary, safe, valid, enabled, spec):
    """One V1-row extension, no additional penalty or action change.

    Open/restart only on an actual V1 push, pay only on eligible safe rows.
    Watermark drops even on unsafe rows: never pay later for their progress.
    New risk increases cannot replenish the credit; episode cap survives repeat.
    safe must describe both endpoints and native transition safety, not a proxy.
    """
    f = xp.float32
    zero = xp.zeros_like(base, dtype=f)
    if not enabled:
        return dict(delivered=base, desired=zero, floor=floor, used=used,
                    armed=armed, bad=xp.zeros_like(base, dtype=xp.bool_))
    relevant = opened | eligible
    good = (xp.isfinite(base) & xp.isfinite(floor) & xp.isfinite(used)
            & (floor >= 0) & (floor <= 1) & (used >= 0)
            & (used <= f(spec.episode_cap))
            & ~(opened & eligible) & ~(boundary & relevant)
            & (~eligible | armed)
            & (~relevant | (valid & xp.isfinite(risk) & xp.isfinite(reserve)
                            & (risk >= 0) & (risk <= 1)
                            & (reserve >= 0) & (reserve <= 1))))
    progress = xp.clip(floor - risk, f(0), f(spec.progress_cap))
    quality = f(1 - spec.reserve_mix) + f(spec.reserve_mix) * reserve
    remaining = xp.maximum(f(0), f(spec.episode_cap) - used)
    want = xp.minimum(f(spec.weight) * progress * quality, remaining)
    desired = xp.where(good & eligible & safe, want, zero).astype(f)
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
    """Proposed short-horizon outcome credit, no active defaults."""
    ticks: int
    weight: float
    progress_cap: float
    episode_cap: float
    risk_slack: float
    tilt_slack: float

    def __post_init__(self):
        v = (self.weight, self.progress_cap, self.episode_cap,
             self.risk_slack, self.tilt_slack)
        if not (type(self.ticks) is int and 2 <= self.ticks <= 100
                and all(math.isfinite(x) for x in v) and self.weight > 0
                and 0 < self.progress_cap <= 1 and self.episode_cap > 0
                and 0 <= self.risk_slack <= 1 and 0 <= self.tilt_slack <= 1):
            raise ValueError('RECOVERY_SPEC')


# Scores: V1 capture risk, normalized tilt cost, normalized native linear/yaw
# tracking rewards (yaw divided by .75). All measured at coherent native rows.
def recovery_initial(xp, shape=()):
    z = {k: xp.zeros(shape, xp.float32) for k in ('used', 'best')}
    z.update(anchor=xp.zeros(shape + (4,), xp.float32),
             prev=xp.zeros(shape + (4,), xp.float32),
             ticks=xp.zeros(shape, xp.int32), armed=xp.zeros(shape, xp.bool_),
             block_safe=xp.zeros(shape, xp.bool_))
    return z


def recovery_step(xp, base, old, *, scores, opened, eligible, boundary,
                  safe, valid, enabled, spec):
    """Credit actual short-horizon recovery, not an action prediction model.

    Nonoverlapping blocks start after actual V1 push; partial tails discarded.
    Two final samples must improve tracking relative to the event and must not
    worsen its capture/tilt proxies. Temporary intermediate risk is allowed.
    All rows including block start must be safe. No strategy/action selection
    logic, no step-count preference. Update record at every complete block,
    including unsafe/unqualified ones; never repay the same evaluated level.
    Caller must bind command/epoch coherence, native safety and valid scores.
    """
    f, i = xp.float32, xp.int32
    zero = xp.zeros_like(base, dtype=f)
    if not enabled:
        return dict(carry=old, desired=zero, delivered=base,
                    bad=xp.zeros_like(base, dtype=xp.bool_))
    if scores.shape != base.shape + (4,) or scores.dtype != f:
        raise ValueError('RECOVERY_SCORE_SCHEMA')
    init = recovery_initial(xp, base.shape)
    for k, v in init.items():
        if old[k].shape != v.shape or old[k].dtype != v.dtype:
            raise ValueError('RECOVERY_CARRY_SCHEMA ' + k)
    for flag in (opened, eligible, boundary, safe, valid):
        if flag.shape != base.shape or flag.dtype != xp.bool_:
            raise ValueError('RECOVERY_FLAG_SCHEMA')
    bounded = lambda x: xp.isfinite(x) & (x >= 0) & (x <= 1)
    relevant = opened | eligible
    good = (xp.isfinite(base) & bounded(old['best'])
            & xp.isfinite(old['used']) & (old['used'] >= 0)
            & (old['used'] <= f(spec.episode_cap))
            & xp.all(bounded(old['anchor']) & bounded(old['prev']), axis=-1)
            & (old['ticks'] >= 0) & (old['ticks'] < spec.ticks)
            & (old['armed'] | (old['ticks'] == 0))
            & ~(opened & eligible) & ~(boundary & relevant)
            & (~eligible | old['armed'])
            & (~relevant | (valid & xp.all(bounded(scores), axis=-1))))
    ticks = old['ticks'] + i(1)
    end = eligible & (ticks == spec.ticks)
    # Conservative two-row endpoint, no future observation at action time.
    worst = xp.maximum(old['prev'][..., :2], scores[..., :2])
    track = xp.minimum(old['prev'][..., 2:], scores[..., 2:])
    q = xp.min(track, axis=-1)
    anchor = old['anchor']
    acceptable = ((worst[..., 0] <= anchor[..., 0] + f(spec.risk_slack))
                  & (worst[..., 1] <= anchor[..., 1] + f(spec.tilt_slack))
                  & xp.all(track >= anchor[..., 2:], axis=-1))
    block_safe = old['block_safe'] & safe
    gain = xp.clip(q - old['best'], f(0), f(spec.progress_cap))
    want = xp.minimum(f(spec.weight) * gain,
                      xp.maximum(f(0), f(spec.episode_cap) - old['used']))
    desired = xp.where(good & end & acceptable & block_safe, want, zero).astype(f)
    delivered = xp.where(desired != 0, base + desired, base).astype(f)
    good = good & xp.isfinite(delivered)
    select = lambda mask, a, b: xp.where(mask[..., None], a, b)
    carry = dict(used=xp.where(boundary, zero, xp.minimum(f(spec.episode_cap), old['used'] + desired)),
                 best=xp.where(opened, xp.min(scores[..., 2:], axis=-1),
                               xp.where(end, xp.maximum(old['best'], q),
                                        xp.where(eligible, old['best'], zero))),
                 anchor=select(opened, scores, select(eligible, anchor, init['anchor'])),
                 prev=select(relevant, scores, init['prev']),
                 ticks=xp.where(eligible & ~end, ticks, i(0)),
                 armed=relevant & ~boundary,
                 block_safe=xp.where(opened | end, safe, eligible & block_safe))
    carry = {k: (select(good, v, old[k]) if v.ndim > good.ndim
                 else xp.where(good, v, old[k])).astype(old[k].dtype)
             for k, v in carry.items()}
    return dict(carry=carry, desired=xp.where(good, desired, zero).astype(f),
                delivered=xp.where(good, delivered, base).astype(f), bad=~good)
