"""Held RAC1 arithmetic: no simulator imports, construction or dispatch."""
N = 29
FIELDS = ('rac_target_mask', 'rac_target_z')
MASK_MAX = (1 << N) - 1
WEIGHT = .002
ROWS = 8192 * 32
RAW_EXTRA_BYTES = 127 * 1024**2


def exact(xp, a, b):
    if a.shape != b.shape or a.dtype != xp.float32 or b.dtype != xp.float32:
        raise RuntimeError('RAC_FLOAT_SCHEMA')
    return a.view(xp.uint32) == b.view(xp.uint32)


def envelope(xp, u, bounds, limited):
    """Actual request or independent action reconstruction. Invalid -> sentinel."""
    f, i = xp.float32, xp.int32
    if u.shape[-1:] != (N,) or u.dtype != f or bounds.shape != (N, 2) or bounds.dtype != f or limited.shape != (N,):
        raise RuntimeError('RAC_ENVELOPE_SCHEMA')
    lim = limited != 0
    lo, hi = bounds[:, 0], bounds[:, 1]
    width = xp.where(lim, hi-lo, f(1))
    valid = (xp.all((limited == 0) | (limited == 1)) & xp.all(xp.isfinite(bounds)) &
             xp.all(xp.isfinite(width) & (width > 0)) & xp.all(xp.isfinite(u), axis=-1))
    # Safe operands even on invalid/unlimited branches, before division.
    den = xp.where(xp.isfinite(width) & (width > 0), width, f(1))
    safe_u = xp.where(xp.isfinite(u), u, f(0))
    safe_lo = xp.where(xp.isfinite(lo), lo, f(0))
    safe_hi = xp.where(xp.isfinite(hi), hi, f(0))
    flag = lim & ((safe_u < safe_lo) | (safe_u > safe_hi))
    e = xp.where(lim, xp.maximum(f(0), xp.maximum(safe_lo-safe_u, safe_u-safe_hi)), f(0))
    terms = e / den
    # Explicit fixed accumulation order, same function in native and replay.
    z = xp.zeros(u.shape[:-1], dtype=f)
    mask = xp.zeros(u.shape[:-1], dtype=i)
    for k in range(N):
        z = z + terms[..., k]
        mask = mask | xp.where(flag[..., k], i(1 << k), i(0))
    valid = valid & xp.isfinite(z) & xp.all(xp.isfinite(terms), axis=-1)
    z = xp.clip(z, f(0), f(1)).astype(f)
    return xp.where(valid, mask, i(-1)), xp.where(valid, z, f(float('nan'))), valid


def from_action(xp, action, pose, scale, bounds, limited):
    if action.dtype != xp.float32 or action.shape[-1:] != (N,) or pose.shape != (N,) or pose.dtype != xp.float32 or scale.shape != () or scale.dtype != xp.float32:
        raise RuntimeError('RAC_ACTION_SCHEMA')
    return envelope(xp, pose + action * scale, bounds, limited)


def apply(xp, lc_reward, eligible, good, z):
    f = xp.float32
    if lc_reward.dtype != f or z.dtype != f or not (lc_reward.shape == eligible.shape == good.shape == z.shape):
        raise RuntimeError('RAC_REWARD_SCHEMA')
    active = (eligible == 1) & good & xp.isfinite(z) & (z > 0) & (z <= 1)
    desired = xp.where(active, -f(WEIGHT)*z, f(0)).astype(f)
    actual = xp.where(active, lc_reward + desired, lc_reward).astype(f)
    return actual, desired


def audit(xp, actual, lc_reward, base, eligible, bad_lc, native_flag, mask, z, reconstructed):
    """Fail closed. A mismatch does not authorize substituting reconstructed data."""
    rm, rz, valid = reconstructed
    if mask.dtype != xp.int32 or not (mask.shape == z.shape == actual.shape == native_flag.shape == base.shape == bad_lc.shape):
        raise RuntimeError('RAC_AUDIT_SCHEMA')
    good = valid & (bad_lc == 0)
    expected, desired = apply(xp, lc_reward, eligible, good, z)
    delta = actual - lc_reward
    bad = (~good | ~xp.isfinite(actual) | ~xp.isfinite(base) | ~xp.isfinite(z) |
           (mask < 0) | (mask > MASK_MAX) | (mask != rm) | ~exact(xp, z, rz) |
           (z < 0) | (z > 1) | ((native_flag != 0) & (native_flag != 1)) |
           ((mask != 0) != (native_flag == 1)) | ((mask == 0) & (z != 0)) |
           ~exact(xp, actual, expected) | (delta > 0))
    # Preserve original LC1 aggregate bound with only the approved negative extension.
    total = actual - base
    bad = bad | ~xp.isfinite(total) | (total < xp.float32(-.010001)) | (total > xp.float32(.081501))
    bad = bad | ((eligible != 1) & ~exact(xp, actual, lc_reward))
    # Exact expected value check above is the rounding witness; report desired and actual separately.
    return bad, desired, delta
