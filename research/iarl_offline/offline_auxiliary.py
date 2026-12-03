"""R8E3 NumPy reference: synthetic gradient math only, no optimizer/runtime.

Targets are detached, normalized residuals supplied by a qualified adapter.
The actual actor, sampling, normalizer, and PPO remain unbound here.
"""
import numpy as np


def residual_head(hidden, action, target, valid, weight, bias):
    """Masked Huber(delta=1) mean and explicit gradient w.r.t. hidden/head.

    The recorded action and target are constants; there is no gradient through
    either. Invalid rows are removed before any arithmetic, including NaNs.
    """
    h, a, y, w, b = map(np.asarray, (hidden, action, target, weight, bias))
    m = np.asarray(valid)
    if (h.ndim != 2 or a.ndim != 2 or y.ndim != 2 or m.dtype != np.bool_
            or m.shape != (len(h),) or len(a) != len(h) or len(y) != len(h)
            or min(h.shape[1], a.shape[1], y.shape[1]) <= 0
            or w.shape != (h.shape[1] + a.shape[1], y.shape[1])
            or b.shape != (y.shape[1],)):
        raise ValueError('R8E3_SHAPE')
    if not all(np.isfinite(v).all() for v in (h[m], a[m], y[m], w, b)):
        raise ValueError('R8E3_NONFINITE')
    gh = np.zeros(h.shape, dtype=np.float64)
    if not m.any():
        return 0., gh, np.zeros_like(w, dtype=np.float64), np.zeros_like(b, dtype=np.float64)
    x = np.concatenate((h[m], a[m]), axis=1).astype(np.float64)
    e = x @ w + b - y[m]
    ae = np.abs(e)
    loss = np.mean(np.where(ae <= 1., .5 * e * e, ae - .5))
    d = np.clip(e, -1., 1.) / e.size
    gh[m] = d @ w[:h.shape[1]].T
    gw, gb = x.T @ d, d.sum(axis=0)
    if not all(np.isfinite(v).all() for v in (loss, gh, gw, gb)):
        raise ValueError('R8E3_NONFINITE_RESULT')
    return float(loss), gh, gw, gb


def bound_shared_gradient(ppo, auxiliary, enabled, ratio=.1):
    """Cap total auxiliary norm relative to PPO on identical shared leaves.

    No optimizer step; actual Adam update is not bounded by this statement.
    Caller must leave critic and policy output leaves untouched.
    """
    p, a = tuple(map(np.asarray, ppo)), tuple(map(np.asarray, auxiliary))
    if (type(enabled) is not bool or not np.isfinite(ratio) or not 0 <= ratio <= 1
            or not p or len(p) != len(a)
            or any(x.shape != y.shape for x, y in zip(p, a))
            or not all(np.isfinite(v).all() for v in p + a)):
        raise ValueError('R8E3_GRADIENT')
    pn = np.linalg.norm(np.concatenate([v.astype(np.float64).ravel() for v in p]))
    an = np.linalg.norm(np.concatenate([v.astype(np.float64).ravel() for v in a]))
    if not np.isfinite(pn) or not np.isfinite(an):
        raise ValueError('R8E3_NORM')
    scale = min(1., ratio * pn / an) if enabled and pn > 0 and an > 0 else 0.
    out = tuple(x.copy() if scale == 0. else x + scale * y for x, y in zip(p, a))
    if not all(np.isfinite(v).all() for v in out):
        raise ValueError('R8E3_NONFINITE_RESULT')
    return out, float(scale)


def close_tick(block_end, first_latest=343, phase_wait=8, repeat_gap=30, horizon=100):
    """Conservative exclusive cohort closure, including second phase wait.

    block_end is exclusive assignment cutoff; extra tick covers anchor after
    event. No claim a closed episode survives to scheduled event.
    """
    v = (block_end, first_latest, phase_wait, repeat_gap, horizon)
    if any(type(x) is not int or x < 0 for x in v) or horizon == 0:
        raise ValueError('R8E3_CLOCK')
    return block_end + first_latest + 2 * phase_wait + repeat_gap + horizon + 1
