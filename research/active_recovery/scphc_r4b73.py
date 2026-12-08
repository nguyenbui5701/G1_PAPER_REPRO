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


# Proposed identities, deliberately outside the integer legacy motion namespace.
# Values are design examples only; no runtime sampler or numerical approval.
BRIDGE_DESIGN = (
    ('LEFT_EASY', 2, 5, (0., .175, 0.)),
    ('LEFT_MID', 2, 5, (0., .2625, 0.)),
    ('RIGHT_MID', 3, 7, (.15, -.275, 0.)),
)


def bridge_descriptor(profile, motion, level, variant):
    """Hypothetical episode descriptor. Never alias a variant to a legacy ID.

    L5 (index 4) and sentinel (index 5) are both protected. The original
    diagonal-right ID9 remains original, not a bridge alias. No actual draw.
    """
    if any(type(v) is not int for v in (profile, motion, level)) or not 0 <= level < 4:
        raise ValueError('R4B73_PROTECTED_LEVEL_OR_KEY')
    for name, p, m, command in BRIDGE_DESIGN:
        if type(variant) is str and (variant, profile, motion) == (name, p, m):
            return dict(status='BRIDGE_DESIGN_ONLY_HELD', key=(p, m, level, name),
                        command=tuple(map(f32, command)), original_gate_key=None,
                        original_dose_credit=0, selected_command=None,
                        actual_assignment=None, numerical_approved=False,
                        production_authorized=False)
    raise ValueError('R4B73_BRIDGE_IDENTITY')


def bridge_window(profile, motion, level, variant, rows):
    """Offline ordered witness example; never an actual native/progression reader.

    Require all 10 usable ticks, a constant identity and exact float32 commands
    across native/actor/critic/post surfaces. Report directional and absolute
    errors separately; no new numerical threshold or mastery.
    """
    d = bridge_descriptor(profile, motion, level, variant)
    cmd = d['command']
    if len(rows) != 10:
        raise ValueError('R4B73_WINDOW_LENGTH')
    if type(rows[0]['age']) is not int or rows[0]['age'] < 0:
        raise ValueError('R4B73_WINDOW_CLOCK')
    signed, errors, yaw = [], [], []
    for i, row in enumerate(rows):
        if (type(row['age']) is not int or row['age'] != rows[0]['age']+i or
                len(row['key']) != 4 or any(type(x) is not int for x in row['key'][:3]) or
                type(row['key'][3]) is not str or tuple(row['key']) != d['key'] or row['usable'] is not True):
            raise ValueError('R4B73_WINDOW_LIFECYCLE')
        for k in ('native', 'actor', 'critic', 'post'):
            v = row[k]
            if len(v) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in v) or tuple(v) != cmd:
                raise ValueError('R4B73_COMMAND_WITNESS')
        v = row['velocity']
        if len(v) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
            raise ValueError('R4B73_VELOCITY')
        signed.append(math.copysign(1., cmd[1])*v[1])
        errors.append(math.hypot(v[0]-cmd[0], v[1]-cmd[1]))
        yaw.append(abs(v[2]-cmd[2]))
    return dict(status='BRIDGE_WINDOW_DIAGNOSTIC_HELD', key=d['key'],
                signed_lateral_mean=math.fsum(signed)/10,
                positive_lateral_ticks=sum(x>0 for x in signed),
                linear_error_mean=math.fsum(errors)/10, angular_error_mean=math.fsum(yaw)/10,
                full_target_credit=0, mastery=None, progression_authorized=False)


def bridge_budget(original, displaced):
    """Conserve planned assignment counts; never infer executed exposure.

    Exact original 24-cell x 6-level inventory. Displacement is hypothetical
    and must be nonnegative with at least one original assignment retained
    in every affected cell/level. No floor or allocation selected here.
    """
    keys = {(p, m, level) for p in (2, 3, 4, 5)
            for m in (range(6, 12) if p == 3 else range(6)) for level in range(6)}
    if (set(original) != keys or any(type(k) is not tuple or len(k) != 3 or
            any(type(x) is not int for x in k) for k in original) or
            any(type(n) is not int or n < 0 for n in original.values())):
        raise ValueError('R4B73_BUDGET_INVENTORY')
    left = dict(original)
    variants = {}
    for key, n in displaced.items():
        if type(key) is not tuple or len(key) != 4 or type(n) is not int or n < 0:
            raise ValueError('R4B73_BUDGET_SCHEMA')
        d = bridge_descriptor(*key)
        k = d['key'][:3]
        left[k] -= n
        if left[k] < 0 or (n > 0 and left[k] == 0):
            raise ValueError('R4B73_ORIGINAL_RESERVE')
        variants[key] = n
    return dict(status='BRIDGE_BUDGET_DESIGN_HELD', original_remaining=left,
                variant_assignments=variants, total=sum(original.values()),
                gate_feasibility='UNKNOWN', selected_allocation=None,
                actual_exposure=None, production_authorized=False)
