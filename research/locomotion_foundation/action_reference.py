"""Host-only LF0 position-target reference; no native or training authority."""
import math


def _numbers(values, name):
    values = tuple(values)
    if not values or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError(name)
    return values


def position_targets(action, neutral, lower, upper, limited):
    """Map already normalized actions in [-1, 1], preserving neutral at zero.

    Only for verified, directly commanded position actuators with finite limits.
    This is a scalar host reference, not a PPO distribution or native adapter.
    No clipping of invalid action, inferred limits, or extra tanh is allowed.
    """
    a, q, lo, hi = (_numbers(v, n) for v, n in (
        (action, 'action'), (neutral, 'neutral'), (lower, 'lower'), (upper, 'upper')))
    mask = tuple(limited)
    if not len(a) == len(q) == len(lo) == len(hi) == len(mask):
        raise ValueError('shape')
    result = []
    for x, center, low, high, lim in zip(a, q, lo, hi, mask):
        if lim is not True or not low < high or not low <= center <= high:
            raise ValueError('unqualified actuator')
        if not -1 <= x <= 1:
            raise ValueError('action outside normalized domain')
        edge = high if x >= 0 else low
        w = abs(x)
        target = (1 - w) * center + w * edge
        if not math.isfinite(target) or not low <= target <= high:
            raise ValueError('numerical target outside range')
        result.append(target)
    return tuple(result)
