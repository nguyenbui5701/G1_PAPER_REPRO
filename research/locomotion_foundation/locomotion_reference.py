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


def foot_slip_cost(feet, *, unloaded_evidence=None):
    """Held R0 aggregate; explicit complete per-foot contact inventory.

    feet maps left/right to (validated_absent, rows). Each active surface
    contact row is (contact_id, positive_or_zero_normal_load, foot_point_velocity,
    surface_point_velocity, normal). Missing inventory, duplicate identities or
    active contacts with no positive total load are invalid unless explicit
    unilateral separation and zero-multiplier row evidence is provided.
    The caller must independently establish actual inventory completeness.
    """
    if type(feet) is not dict or set(feet) != {'left', 'right'}:
        raise ValueError('foot inventory')
    # Explicit evidence is optional; absent proof preserves strict R0.
    if unloaded_evidence is None:unloaded_evidence={}
    if type(unloaded_evidence) is not dict:raise ValueError('unloaded evidence inventory')
    used = set()
    consumed=set()
    result = []
    for side in ('left', 'right'):
        absent, rows = feet[side]
        if type(absent) is not bool or type(rows) not in (list, tuple):
            raise ValueError('foot witness')
        if absent:
            if rows:
                raise ValueError('absent foot with active rows')
            result.append(0.0)
            continue
        if not rows:
            raise ValueError('missing active contact rows')
        samples = []
        for ident, load, foot, surface, normal in rows:
            if type(ident) is not int or ident < 0 or ident in used:
                raise ValueError('contact identity')
            used.add(ident)
            if type(load) not in (int, float) or not math.isfinite(load) or load < 0:
                raise ValueError('contact load')
            samples.append((load, tangential_slip(foot, surface, normal, True)))
        scale = max(load for load, _ in samples)
        if scale <= 0:
            for ident,load,foot,surface,normal in rows:
                if ident not in unloaded_evidence:
                    raise ValueError('no positive contact load')
                evidence=unloaded_evidence[ident]
                if type(evidence) is not dict or set(evidence)!={'force_rows','residual_rows','velocity_rows'}:
                    raise ValueError('unloaded evidence schema')
                force,residual,velocity=(_numbers(evidence[k],k) for k in ('force_rows','residual_rows','velocity_rows'))
                n=_numbers(normal,'normal');f=_numbers(foot,'foot');s=_numbers(surface,'surface')
                separation=sum((x-y)*z for x,y,z in zip(f,s,n))*math.copysign(1.,n[2])
                if (len(force)!=4 or len(residual)!=4 or len(velocity)!=4 or any(x!=0 for x in force)
                        or min(residual)<0 or math.fsum(velocity)<0 or n[2]==0 or separation<0):
                    raise ValueError('unilateral unloaded evidence')
                consumed.add(ident)
            result.append(0.)
            continue
        weights = [load / scale for load, _ in samples]
        total = math.fsum(weights)
        value = math.fsum((w / total) * speed for w, (_, speed) in zip(weights, samples))
        if not math.isfinite(value):
            raise ValueError('nonfinite foot slip')
        result.append(value)
    if consumed!=set(unloaded_evidence):raise ValueError('unused unloaded evidence')
    cost = math.fsum(result)
    if not math.isfinite(cost):
        raise ValueError('nonfinite slip cost')
    return cost
