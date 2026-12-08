"""Offline candidate CDF preview, not a treatment selector or scheduler."""
import math
import struct

TARGETS = (7, 9)
SUPPORT = tuple(range(6, 12))


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def preview(cdf, alpha):
    """One explicit hypothetical multiplier; no default or approval.

    Preserve every other row exactly, check device-rounded support, and expose
    displacement of peers. Historical gate PASS is not future exposure proof.
    """
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 1 <= alpha <= 2:
        raise ValueError('R4B73_ALPHA_DESIGN_DOMAIN')
    if len(cdf) != 6:
        raise ValueError('R4B73_ROWS')
    for p, row in enumerate(cdf):
        if len(row) != 12:
            raise ValueError('R4B73_COLUMNS')
        support = SUPPORT if p == 3 else tuple(range(6))
        prev = 0.
        for m, v in enumerate(row):
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError('R4B73_VALUE')
            now = f32(v)
            if (m in support and now <= prev) or (m not in support and now != prev):
                raise ValueError('R4B73_SUPPORT')
            prev = now
        if row[-1] != 1.:
            raise ValueError('R4B73_END')
    row = list(map(f32, cdf[3]))
    old = [row[m] - row[m-1] for m in SUPPORT]
    z = 1 + (alpha-1)*sum(old[m-6] for m in TARGETS)
    weights = [w*(alpha if m in TARGETS else 1)/z for m,w in zip(SUPPORT,old)]
    out = [0.]*6
    for j in range(6):
        out.append(1. if j == 5 else f32(math.fsum(weights[:j+1])))
    if alpha == 1:
        out = row
    new = [out[m]-out[m-1] for m in SUPPORT]
    if not all(w > 0 for w in new):
        raise ValueError('R4B73_ROUNDED_SUPPORT')
    result = [list(v) for v in cdf]
    result[3] = out
    return dict(status='R4B73_PREVIEW_ONLY_HELD', hypothetical_alpha=alpha,
                hypothetical_cdf=result, old_mass=old, new_mass=new,
                peer_ratios={str(m):new[m-6]/old[m-6] for m in SUPPORT if m not in TARGETS},
                selected_alpha=None, actual_cdf=None, gate_feasibility='UNKNOWN',
                treatment_authorized=False, production_authorized=False)
