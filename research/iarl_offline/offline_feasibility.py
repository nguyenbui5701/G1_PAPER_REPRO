"""R6B held NumPy reference: no actor, native, fit or optimizer dispatch.

Test candidate monotone transport in real arithmetic, not production float32
admission. Band is an explicit caller choice, not an approved hyperparameter.
"""
import numpy as np


def interval(pose, scale, bounds, limited):
    q, s, b, m = map(np.asarray, (pose, scale, bounds, limited))
    if (q.shape != (29,) or s.shape != () or b.shape != (29, 2)
            or m.shape != (29,) or m.dtype != np.bool_
            or not all(np.isfinite(v).all() for v in (q, s, b))
            or s <= 0 or np.any(b[m, 0] >= b[m, 1])):
        raise ValueError('R6B_CALIBRATION')
    lo = np.where(m, np.maximum(-1., (b[:, 0]-q)/s), -1.)
    hi = np.where(m, np.minimum(1., (b[:, 1]-q)/s), 1.)
    if np.any(lo >= hi):
        raise ValueError('R6B_EMPTY_SUPPORT')
    return lo, hi


def _setup(x, lo, hi, band, inverse):
    x, lo, hi = (np.asarray(a, dtype=np.float64) for a in (x, lo, hi))
    if (x.ndim < 1 or x.shape[-1] != 29 or lo.shape != (29,) or hi.shape != (29,)
            or not all(np.isfinite(a).all() for a in (x, lo, hi))
            or not np.isfinite(band) or not 0 < band < 1
            or np.any(lo < -1) or np.any(hi > 1) or np.any(lo >= hi)):
        raise ValueError('R6B_SUPPORT')
    if np.any(x < (lo if inverse else -1.)) or np.any(x > (hi if inverse else 1.)):
        raise ValueError('R6B_INPUT')
    # Only constrained tails are changed; at most band action units of error
    # from the old clipped action, except rounding. No assumption of symmetry.
    kl = np.where(lo > -1, lo+band, -1.)
    ku = np.where(hi < 1, hi-band, 1.)
    if np.any(kl >= ku):
        raise ValueError('R6B_BAND_OVERLAP')
    sl = np.where(lo > -1, band/np.where(kl > -1, kl+1, 1.), 1.)
    su = np.where(hi < 1, band/np.where(ku < 1, 1-ku, 1.), 1.)
    return x, lo, hi, kl, ku, sl, su


def transport(t, lo, hi, band):
    """Map original tanh sample t to feasible action, with elementwise log J."""
    t, lo, hi, kl, ku, sl, su = _setup(t, lo, hi, band, False)
    y = np.where(t < kl, kl+sl*(t-kl), np.where(t > ku, ku+su*(t-ku), t))
    # Exact endpoint representation is useful for offline comparison only.
    y = np.where(t == -1., lo, np.where(t == 1., hi, y))
    logj = np.log(np.where(t < kl, sl, np.where(t > ku, su, 1.)))
    return y, logj


def inverse_transport(y, lo, hi, band):
    """Analytic inverse of the open-support transport, not tanh inverse."""
    y, lo, hi, kl, ku, sl, su = _setup(y, lo, hi, band, True)
    t = np.where(y < kl, kl+(y-kl)/sl, np.where(y > ku, ku+(y-ku)/su, y))
    return np.where(y == lo, -1., np.where(y == hi, 1., t))
