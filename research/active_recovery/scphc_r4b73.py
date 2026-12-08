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


# Unapproved engineering proposal, not a deployed numerical contract.
PROPOSED_QUOTA_DENOMINATOR = 8
PROPOSED_PROGRESS_FRACTION = .5
PROPOSED_POSITIVE_TICKS = 8


def reference_level(active, draw):
    """Independent host reconstruction of R3 level_cdf/select_level."""
    if type(active) is not int or not 0 <= active < 5 or type(draw) not in (int, float) or not math.isfinite(draw) or not 0 <= draw < 1 or f32(draw) >= 1:
        raise ValueError('R4B73_LEVEL_DRAW')
    weights = [0]*6
    for delta, weight in ((-1,16),(0,48),(1,16)):
        weights[max(0,min(4,active+delta))] += weight
    weights[5] = 20
    return next(k for k in range(6) if f32(draw) < f32(sum(weights[:k+1])/100))


def prepare_reference(profile, motion, active, level_draw, variant_draw, *,
                      left_stage, epoch, chunk, tick, lane, episode, remaining,
                      prior_opportunities, prior_variants):
    """HELD boundary-only reference, using explicit prospective draws and counters.

    One quota per anchor cell/level/macro-half; caller must provide the exact
    independently replayed counters in stable assignment order. No RNG tag,
    native call, state mutation, or approved allocation. Non-boundary calls
    must instead retain the latched identity; this is not a scheduler.
    """
    if (any(type(v) is not int for v in (profile,motion,epoch,chunk,tick,lane,episode,remaining,prior_opportunities,prior_variants)) or
            profile not in (2,3,4,5) or motion not in (range(6,12) if profile == 3 else range(6)) or
            not 1 <= epoch <= 6 or not 1 <= chunk <= 4 or not 0 <= tick < 608 or
            not 0 <= lane < 8192 or episode < 0 or remaining < 1 or
            prior_opportunities < 0 or not 0 <= prior_variants <= prior_opportunities//PROPOSED_QUOTA_DENOMINATOR or
            left_stage not in ('LEFT_EASY','LEFT_MID') or
            type(variant_draw) not in (int,float) or not math.isfinite(variant_draw) or not 0 <= variant_draw < 1 or f32(variant_draw) >= 1):
        raise ValueError('R4B73_BOUNDARY_INPUT')
    edges = (0,160,320,480,608)
    if not edges[chunk-1] <= tick < edges[chunk]:
        raise ValueError('R4B73_CHUNK_CLOCK')
    level = reference_level(active,level_draw)
    need = 485 if profile == 4 else 447
    opportunity = (profile,motion) in ((2,5),(3,7)) and level < 4 and tick+need <= 608 and remaining >= need
    count = prior_opportunities+int(opportunity)
    name = None
    if opportunity and f32(variant_draw) < f32(1/PROPOSED_QUOTA_DENOMINATOR) and prior_variants < count//PROPOSED_QUOTA_DENOMINATOR:
        name = left_stage if profile == 2 else 'RIGHT_MID'
    d = None if name is None else bridge_descriptor(profile,motion,level,name)
    return dict(status='BRIDGE_PREPARED_REFERENCE_HELD', context=(epoch,chunk,active),
                episode=(epoch,lane,episode), anchor=(profile,motion,level),
                variant=name, hypothetical_command=None if d is None else d['command'],
                quota_key=(1 if epoch <= 3 else 2,profile,motion,level),
                opportunities_after=count, variants_after=prior_variants+int(name is not None),
                hard_assignment_credit=1, original_motion_credit=int(name is None),
                actual_assignment=None, numerical_approved=False, production_authorized=False)


def bind_reference(prepared, *, native_anchor, episode, context, native_command,
                   actor_command, critic_command, original_command):
    """Boundary witness check; caller independently derives native identity.

    Original hard command must be independently resolved from pinned COMMANDS.
    No claim of native provenance, phase, or complete guard replay.
    """
    for value in (native_anchor,episode,context):
        if len(value) != 3 or any(type(v) is not int for v in value):
            raise ValueError('R4B73_BIND_SCHEMA')
    if tuple(native_anchor)!=prepared['anchor'] or tuple(episode)!=prepared['episode'] or tuple(context)!=prepared['context']:
        raise ValueError('R4B73_PREPARED_BIND')
    try:
        from .hard30_extended import COMMANDS, MOTIONS
    except ImportError:
        from hard30_extended import COMMANDS, MOTIONS
    p,m,level = native_anchor
    if p not in MOTIONS or m not in MOTIONS[p] or not 0 <= level < 6:
        raise ValueError('R4B73_BIND_SCHEMA')
    canonical = tuple(map(f32, COMMANDS[m]))
    if len(original_command)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in original_command) or tuple(map(f32,original_command))!=canonical:
        raise ValueError('R4B73_ORIGINAL_COMMAND')
    name = prepared['variant']
    cmd = canonical if name is None else bridge_descriptor(p,m,level,name)['command']
    if (prepared['hypothetical_command'] != (None if name is None else cmd) or
            type(prepared['hard_assignment_credit']) is not int or prepared['hard_assignment_credit']!=1 or
            type(prepared['original_motion_credit']) is not int or prepared['original_motion_credit']!=int(name is None) or
            prepared['actual_assignment'] is not None or prepared['numerical_approved'] is not False or
            prepared['production_authorized'] is not False):
        raise ValueError('R4B73_PREPARED_AUTHORITY_OR_COMMAND')
    for value in (cmd,native_command,actor_command,critic_command):
        if len(value)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) or f32(v)!=v for v in value) or tuple(value)!=tuple(cmd):
            raise ValueError('R4B73_PREPARED_COMMAND')
    return dict(status='BOUNDARY_WITNESS_REFERENCE_HELD', native_verified=False,
                production_authorized=False)


def progress_preview(profile,motion,level,variant,rows):
    """Nonstationary-motion diagnostic only; never substitutes P/R/C or R3.

    Engineering proposal: half commanded lateral speed on mean, at least
    eight positive ticks. No empirical approval, no progression decision.
    """
    q = bridge_window(profile,motion,level,variant,rows)
    target = abs(bridge_descriptor(profile,motion,level,variant)['command'][1])
    q.update(proposed_directional_clear=(q['signed_lateral_mean'] >= PROPOSED_PROGRESS_FRACTION*target and q['positive_lateral_ticks'] >= PROPOSED_POSITIVE_TICKS),
             numerical_approved=False, actual_progression=None)
    return q


def replay_boundaries(rows):
    """Canonical host replay of hypothetical hard-boundary rows.

    Counter state is derived here, never taken from the producer. This does
    not establish that the boundary inventory is complete or native.
    """
    fields = {'profile','motion','active','level_draw','variant_draw','left_stage',
              'epoch','chunk','tick','lane','episode','remaining'}
    counters, seen, records = {}, set(), []
    active_by_cell, cohort_counts = {}, {}
    stage = None
    previous = None
    for row in rows:
        if set(row)!=fields or any(type(row[k]) is not int for k in ('epoch','tick','lane','episode')):
            raise ValueError('R4B73_REPLAY_SCHEMA')
        order = (row['epoch'],row['tick'],row['lane'])
        episode = (row['epoch'],row['lane'],row['episode'])
        if (previous is not None and order <= previous) or episode in seen:
            raise ValueError('R4B73_REPLAY_ORDER')
        previous = order; seen.add(episode)
        level = reference_level(row['active'],row['level_draw'])
        key = (1 if row['epoch'] <= 3 else 2,row['profile'],row['motion'],level)
        n,v = counters.get(key,(0,0))
        q = prepare_reference(**row,prior_opportunities=n,prior_variants=v)
        stage = row['left_stage'] if stage is None else stage
        if row['left_stage'] != stage:
            raise ValueError('R4B73_STAGE_CHANGED')
        active_key = (row['epoch'],row['profile'],row['motion'])
        if active_by_cell.setdefault(active_key,row['active']) != row['active']:
            raise ValueError('R4B73_ACTIVE_CHANGED')
        counters[key] = (q['opportunities_after'],q['variants_after'])
        ck = (*key,row['lane']%2)
        cn,cv = cohort_counts.get(ck,(0,0))
        cohort_counts[ck] = (cn+q['opportunities_after']-n,cv+q['variants_after']-v)
        records.append(q)
    original = sum(q['original_motion_credit'] for q in records)
    return dict(status='BOUNDARY_REPLAY_REFERENCE_HELD', records=records,
                hard_total=len(records), original_total=original,
                variant_total=len(records)-original, counters=counters,
                cohort_counts=cohort_counts, cohort_balance_approved=False,
                native_inventory_verified=False, gate_feasibility='UNKNOWN',
                production_authorized=False)
