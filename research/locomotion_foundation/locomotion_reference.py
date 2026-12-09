"""LF0 host-only candidate references; not native reward or PPO authority."""
import math
from .action_reference import _numbers, position_targets


def residual_targets(action, neutral, lower, upper, limited, negative_span, positive_span):
    """Use explicit per-joint residual budgets within verified control bounds."""
    q, lo, hi, neg, pos = (_numbers(x, name) for x, name in (
        (neutral, 'neutral'), (lower, 'lower'), (upper, 'upper'),
        (negative_span, 'negative span'), (positive_span, 'positive span')))
    mask = tuple(limited)
    if not len(q) == len(lo) == len(hi) == len(neg) == len(pos) == len(mask):
        raise ValueError('shape')
    if any(m is not True or not l < h or not l <= c <= h or n <= 0 or p <= 0
           for c, l, h, m, n, p in zip(q, lo, hi, mask, neg, pos)):
        raise ValueError('unqualified actuator or span')
    low = tuple(max(l, c-n) for c, l, n in zip(q, lo, neg))
    high = tuple(min(h, c+p) for c, h, p in zip(q, hi, pos))
    return position_targets(action, q, low, high, mask)


def hip_deviation_cost(error, lateral_command, *, threshold, symmetric):
    """Pinned hip index order: L roll/yaw, R roll/yaw. No new scale."""
    e = _numbers(error, 'hip error')
    v, t = _numbers((lateral_command, threshold), 'command/threshold')
    if len(e) != 4 or t < 0 or type(symmetric) is not bool:
        raise ValueError('hip schema')
    exempt = (abs(v) if symmetric else v) > t
    return sum(abs(x) for j, x in enumerate(e) if not (exempt and j in (0, 2)))


def tangential_slip(foot_velocity, surface_velocity, normal, contact):
    """Speed of contact point relative to surface, projected into tangent plane.

    Inputs must be same-frame actual contact-point witnesses, not pelvis speed.
    A no-contact row contributes zero; invalid witnesses fail closed.
    """
    f, s, n = (_numbers(x, name) for x, name in (
        (foot_velocity, 'foot'), (surface_velocity, 'surface'), (normal, 'normal')))
    if not len(f) == len(s) == len(n) == 3 or type(contact) is not bool:
        raise ValueError('contact schema')
    mag = math.hypot(*n)
    if not math.isfinite(mag) or mag <= 0:
        raise ValueError('normal')
    unit = tuple(x/mag for x in n)
    rel = tuple(x-y for x, y in zip(f, s))
    dot = sum(x*y for x, y in zip(rel, unit))
    speed = math.hypot(*(x-dot*y for x, y in zip(rel, unit)))
    if not math.isfinite(speed):
        raise ValueError('nonfinite slip')
    return speed if contact else 0.0
