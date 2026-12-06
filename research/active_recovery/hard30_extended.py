"""Held experience kernels; no native binding or runtime authorization."""
import math

COMMANDS = ((0.,0.,0.),(.2,0.,0.),(.6,0.,0.),(.4,0.,.8),
            (.4,0.,-.8),(0.,.35,0.),(-.2,0.,0.),(0.,-.35,0.),
            (.3,.2,0.),(.3,-.2,0.),(0.,0.,.8),(0.,0.,-.8))
# 0/1 remain nominal/ordinary; 2..5 partition the old hard stratum.
PROFILES = ('nominal','ordinary','lateral_double','complex','multi','adaptive')
FRACTIONS = (.20,.48,.16,.08,.04,.04)
MOTIONS = {2: tuple(range(6)), 3: tuple(range(6,12)),
           4: tuple(range(6)), 5: tuple(range(6))}
MIN_RESOLVED = 32


def require(ok, label):
    if not ok:
        raise RuntimeError('HARD30_EXT_' + label)


def profile(xp, boundary, group, old, draw):
    """Independent uniform draw ONLY partitions group 2. Latch at boundary."""
    selected = xp.where(draw < .50, 2, xp.where(draw < .75, 3,
                        xp.where(draw < .875, 4, 5)))
    return xp.where(boundary, xp.where(group == 2, selected, group), old).astype(xp.int32)


def base_group(xp, p):
    return xp.minimum(p, 2).astype(xp.int32)


def epoch_cdf(resolved, failed):
    """Host-only prospective weights; exact completed-cell inventory, no DEV."""
    keys = {(p,m) for p,ms in MOTIONS.items() for m in ms}
    require(set(resolved) == set(failed) == keys, 'CELL_KEYS')
    out = []
    for p in range(6):
        ms = MOTIONS.get(p, tuple(range(6)))
        weights = [0.] * len(COMMANDS)
        for m in ms:
            n, f = (resolved[p,m],failed[p,m]) if p >= 2 else (0,0)
            require(type(n) is int and type(f) is int and 0 <= f <= n, 'CELL_COUNTS')
            # Keep every declared motion reachable. Stand/fast/turn emphasis.
            base = 2. if p in (2,4,5) and m in (0,2,3,4) else 1.
            rate = (f+1)/(n+2) if n >= MIN_RESOLVED else .5
            weights[m] = base*(1.+rate)
        total = sum(weights); acc = 0.; cdf = []
        for w in weights:
            acc += w/total
            cdf.append(min(acc, 1.))
        for i in range(ms[-1], len(COMMANDS)):
            cdf[i] = 1.
        out.append(tuple(cdf))
    return tuple(out)


def motion(xp, p, legacy_id, draw, cdf):
    """Input draw is independent of the original command RNG; no alias IDs."""
    row = xp.asarray(cdf, xp.float32)[p]
    draw = xp.asarray(draw,xp.float32)
    chosen = xp.sum(draw[...,None] >= row, axis=-1).astype(xp.int32)
    return xp.where(p >= 2, chosen, legacy_id).astype(xp.int32)


def command(xp, motion_id):
    return xp.asarray(COMMANDS,xp.float32)[motion_id]


def push_limit(xp, p, ordinary_limit):
    return xp.where(p == 4, 3, xp.where(p >= 2, 2, ordinary_limit)).astype(xp.int32)


def next_direction(xp, p, executed, count_before, old, draw_direction):
    """Change direction only after an actual first/second multi event."""
    return xp.where((p == 4)&executed&(count_before < 2),draw_direction,old).astype(xp.int32)


def ready(xp, p, age, due, count, matched, live, valid, risk, risk_valid):
    """Causal prestate eligibility. Invalid adaptive risk never triggers a push."""
    adaptive = (p == 5)&(count > 0)
    deadline = age == due+8
    high = risk_valid & xp.isfinite(risk) & (risk >= .6) & (risk <= 1.)
    permitted = xp.where(adaptive, risk_valid & xp.isfinite(risk) & (risk >= 0.) & (risk <= 1.) & (high | deadline), matched | deadline)
    return (p >= 2) & (p <= 5) & live & valid & (age >= due) & (age <= due+8) & permitted & (count >= 0) & (count < push_limit(xp,p,2))


def magnitude(xp, count, first, later):
    upper = xp.nextafter(xp.asarray(.60,xp.float32),xp.asarray(0.,xp.float32))
    return xp.minimum(xp.where(count == 0, first, later),upper).astype(xp.float32)


def check_scenario(p, motion_id, first_due, directions, gaps, magnitudes):
    """Host scenario descriptor. Reexecute with current policy, NOT old rows."""
    require(type(p) is int and p in MOTIONS and type(motion_id) is int and motion_id in MOTIONS[p], 'SCENARIO_MOTION')
    n = 3 if p == 4 else 2
    require(type(first_due) is int and 240 <= first_due <= 300, 'SCENARIO_DUE')
    require(len(directions) == len(magnitudes) == n and len(gaps) == n-1, 'SCENARIO_LENGTH')
    require(all(type(d) is int and 0 <= d < 6 for d in directions) and directions[0] in (2,3), 'SCENARIO_DIRECTION')
    require(p == 4 or len(set(directions)) == 1, 'SCENARIO_DIRECTION_CHANGE')
    require(all(type(g) is int and 15 <= g <= 30 for g in gaps), 'SCENARIO_GAP')
    require(all(type(v) in (float,int) and math.isfinite(v) and (.45 if i == 0 else .35) <= v < .60 for i,v in enumerate(magnitudes)), 'SCENARIO_MAG')
    return True


def check_events(p, motion_id, first_due, directions, gaps, magnitudes, ticks):
    """An actual event prefix may be empty/short (terminal or expiry)."""
    check_scenario(p,motion_id,first_due,directions,gaps,magnitudes)
    require(len(ticks) <= len(directions), 'EVENT_COUNT')
    for i,t in enumerate(ticks):
        due = first_due if i == 0 else ticks[i-1]+gaps[i-1]
        require(type(t) is int and due <= t <= due+8, 'EVENT_TICK')
    return True


def replay_descriptor(seed, p, motion_id, first_due, directions, gaps, magnitudes):
    """Scenario provenance only; never a claim of exact physical-state replay."""
    require(type(seed) is int and 0 <= seed < 2**32, 'SCENARIO_SEED')
    check_scenario(p,motion_id,first_due,directions,gaps,magnitudes)
    return dict(seed=seed,profile=p,motion_id=motion_id,first_due=first_due,
                directions=tuple(directions),gaps=tuple(gaps),magnitudes=tuple(magnitudes))
