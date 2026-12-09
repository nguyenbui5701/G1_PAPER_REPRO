"""LF0 proposed host design; no native, PPO, approval or dispatch."""
import math

SIDES = ('left', 'right')
LEG = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
ARM = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
JOINTS = tuple(f'{s}_{j}_joint' for s in SIDES for j in LEG) + (
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint') + tuple(
    f'{s}_{j}_joint' for s in SIDES for j in ARM)
NEUTRAL = (-.312, 0., 0., .669, -.363, 0.) * 2 + (0., 0., .073) + (
    .2, .2, 0., .6, 0., 0., 0., .2, -.2, 0., .6, 0., 0., 0.)
# Candidate contract only; integer mm/s and mrad/s avoid signed roundoff in IDs.
BASIC = ((0, 0, 0), (100, 0, 0), (200, 0, 0))
TIERS = ((200, 100, 100, 200), (400, 175, 175, 400), (600, 350, 200, 800))
HORIZON, WARMUP, WINDOW = 500, 100, 10
SEEDS_PER_CELL = 32
BLOCK_ROLLOUTS, LANES, UNROLL = 38, 8192, 32
BLOCK_TRANSITIONS = BLOCK_ROLLOUTS * LANES * UNROLL
BLOCK_UPDATES = BLOCK_ROLLOUTS * 8 * 5
MAX_BLOCKS = {'LF1': 16, 'LF2': 16, 'LF3': 8}


def cells(stage, tier=0):
    """Retain every earlier command; mirror-paired cells have equal mass."""
    if stage not in MAX_BLOCKS or type(tier) is not int or not 0 <= tier < 3:
        raise ValueError('stage/tier')
    if stage == 'LF1':
        if tier != 0:
            raise ValueError('LF1 tier')
        return BASIC
    if stage == 'LF3' and tier != 2:
        raise ValueError('LF3 tier')
    out = set(BASIC)
    for x, y, d, w in TIERS[:tier+1]:
        out.update(((x,0,0), (-x,0,0), (0,y,0), (0,-y,0), (0,0,w), (0,0,-w)))
        out.update((sx*d, sy*d, 0) for sx in (-1,1) for sy in (-1,1))
        out.update((sx*x, 0, sy*w) for sx in (-1,1) for sy in (-1,1))
    return tuple(sorted(out))


def sample_cell(stage, tier, slot):
    """Uniform integer draw supplied by caller, no hidden RNG or lane bias."""
    table = cells(stage, tier)
    if type(slot) is not int or not 0 <= slot < len(table):
        raise ValueError('slot')
    return table[slot]


def reset_envelope(names, neutral, ctrlrange, limited, joint_range, *, scale=(.5,1.5)):
    """Static endpoints for source multiplicative reset; not a contact test."""
    if tuple(names) != JOINTS or not all(len(v)==29 for v in (neutral,ctrlrange,limited,joint_range)):
        raise ValueError('mapping')
    if len(scale)!=2 or not all(math.isfinite(x) for x in scale) or not 0 < scale[0] <= scale[1]:
        raise ValueError('scale')
    result = []
    for name,q,c,l,j in zip(names,neutral,ctrlrange,limited,joint_range):
        if len(c)!=2 or len(j)!=2 or l is not True or not all(math.isfinite(x) for x in (q,*c,*j)) or not c[0]<c[1] or not j[0]<j[1]:
            raise ValueError('model domain')
        lo,hi = sorted((q*scale[0],q*scale[1]))
        result.append((name,lo,hi,c[0]<=lo<=hi<=c[1],j[0]<=lo<=hi<=j[1]))
    return tuple(result)


def tracking_ok(command, velocity):
    """Componentwise absolute+relative screen, not the historical strict gate."""
    if len(command)!=3 or any(type(x) is not int for x in command) or len(velocity)!=3 or not all(math.isfinite(x) for x in velocity):
        raise ValueError('tracking schema')
    u = tuple(x/1000 for x in command)
    tol = tuple(max(floor,.2*abs(x)) for floor,x in zip((.04,.04,.10),u))
    return all(abs(x-y)<=t and (x==0 or x*y>0) for x,y,t in zip(u,velocity,tol))


def round_screen(stage, tier, trials, seeds):
    """Pure screening on independently classified fixed-horizon trials.

    No approval: caller must provide actual reader-verified rows, no holdout.
    Terminal is a failed attempt, invalid/censored/hard violation block screen.
    """
    table = cells(stage,tier)
    seeds = tuple(seeds)
    if len(seeds)!=SEEDS_PER_CELL or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):
        raise ValueError('seed inventory')
    expected = {(c,s) for c in table for s in seeds}
    seen = {}
    for c,s,status,hard,strict_windows in trials:
        key=(c,s)
        if key not in expected or key in seen or status not in ('complete','terminal','invalid','censored') or type(hard) is not bool or type(strict_windows) is not int or not 0<=strict_windows<=40 or (status!='complete' and strict_windows!=0):
            raise ValueError('trial schema/inventory')
        seen[key]=(status,hard,strict_windows)
    result={}
    for c in table:
        rows=[seen[(c,s)] for s in seeds if (c,s) in seen]
        reasons=[]
        if len(rows)!=32: reasons.append('MISSING')
        if any(a in ('invalid','censored') for a,b,n in rows): reasons.append('INVALID_OR_CENSORED')
        if any(b for a,b,n in rows): reasons.append('HARD_VIOLATION')
        if sum(a=='complete' for a,b,n in rows)<31: reasons.append('SURVIVAL')
        if sum(a=='complete' and not b and n>=36 for a,b,n in rows)<29: reasons.append('QUALITY')
        result[c]=tuple(reasons)
    return dict(screen_pass=not any(result.values()), reasons=result, numerical_approved=False, actual_next=None)


def steady_trial(command, rows):
    """Reference classifier before AutoReset; one row per scheduled tick.

    Rows: tick, command, velocity, valid, coherent, terminal, censored,
    ctrl/joint/force/collision excess, loaded, tilt. Hard flags include warmup.
    Incomplete/invalid data never earn strict credit. Native binding is pending.
    """
    if len(rows)>HORIZON:
        raise ValueError('horizon')
    hard=False; strict=[]; invalid=False; status='censored'
    for tick,row in enumerate(rows):
        if len(row)!=13 or type(row[0]) is not int or row[0]!=tick:
            raise ValueError('row identity')
        _,u,v,valid,coherent,terminal,censored,ctrl,joint,force,collision,loaded,tilt=row
        if any(type(b) is not bool for b in row[3:12]) or type(tilt) not in (int,float) or not math.isfinite(tilt) or not 0<=tilt<=180 or (terminal and censored):
            raise ValueError('row schema')
        if (terminal or censored) and tick!=len(rows)-1:
            raise ValueError('row after close')
        track=tracking_ok(command,v)
        invalid |= not valid or not coherent or tuple(u)!=tuple(command)
        bad=ctrl or joint or force or collision
        hard |= bad
        if tick>=WARMUP:
            strict.append(valid and coherent and tuple(u)==tuple(command) and not bad and not terminal and not censored and loaded and tilt<=15 and track)
        if terminal: status='terminal'
    if invalid: status='invalid'
    elif len(rows)==HORIZON and not rows[-1][5] and not rows[-1][6]: status='complete'
    n=sum(all(strict[i:i+WINDOW]) for i in range(0,len(strict),WINDOW)) if status=='complete' else 0
    return status,hard,n
