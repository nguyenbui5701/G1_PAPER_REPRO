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
