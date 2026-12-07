"""SCPHC R3 prospective host reference only; never a runtime entrypoint.
No JAX, FIT, PPO, policy load, marker, or dependency on diagnostic outcomes.
Numerical defaults are HELD proposals, not an approved training contract.
"""
import math
import struct

LEVELS = ((.10,.07),(.20,.14),(.30,.21),(.40,.28),(.50,.35))
LEGACY = 5  # independent, unchanged Hard30 draw; indices 0..4 are L1..L5
FIELDS = ('assigned','exposed','nonexposed','pending_unexposed','safe',
          'live_unsafe','live_other','terminal','invalid','censored','pending_exposed')

def require(ok, label):
    if not ok:
        raise ValueError('SCPHC_R3_'+label)

def f32(v):
    return struct.unpack('<f',struct.pack('<f',v))[0]

TRACK_L = f32(math.exp(f32(-.20**2/.25)))
TRACK_A = f32(f32(.75)*f32(math.exp(f32(-.30**2/.25))))
LOAD = f32(.05)

def dose(level, ordinal, legacy_magnitude):
    """Reference for treatment only; preserve the legacy draw on sentinel."""
    require(type(level) is int and 0<=level<=LEGACY and type(ordinal) is int and 1<=ordinal<=3,'DOSE_KEY')
    if level==LEGACY:
        v=f32(legacy_magnitude)
        require(math.isfinite(v) and f32(.45 if ordinal==1 else .35)<=v<f32(.60),'LEGACY_DOSE')
        return v
    return f32(LEVELS[level][0 if ordinal==1 else 1])

def level_cdf(active):
    """Proposed 20% legacy reserve; 20/60/20 of the remaining 80%.
    Fold missing neighbors into active. Never use A2/DEV as sampler counts.
    """
    require(type(active) is int and 0<=active<LEGACY,'ACTIVE')
    weights=[0]*6
    for delta,w in ((-1,16),(0,48),(1,16)):
        weights[max(0,min(4,active+delta))]+=w
    weights[LEGACY]=20
    return tuple(sum(weights[:k+1])/100 for k in range(6))

def select_level(cdf,draw):
    require(tuple(cdf) in tuple(level_cdf(k) for k in range(5)) and math.isfinite(draw) and 0<=draw<1,'CDF')
    return next(k for k,v in enumerate(cdf) if draw<v)

def classify_tail(rows):
    """Host reference: rows strictly AFTER final event, contiguous ages 1..100.
    No success from event row, incomplete window, invalid state, or terminal.
    Caller must supply actual witnesses, not reward credit or inferred flags.
    """
    require(len(rows)<=100,'TAIL_LENGTH')
    fields={'age','terminal','censored','valid','sync','safe','left_load','right_load','tilt','track_l','track_a'}
    for i,r in enumerate(rows,1):
        require(set(r)==fields and type(r['age']) is int and r['age']==i,'TAIL_SCHEMA')
        require(all(type(r[k]) is bool for k in ('terminal','censored','valid','sync','safe')),'TAIL_FLAGS')
        require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) for k in ('left_load','right_load','tilt','track_l','track_a')),'TAIL_FINITE')
        require(r['left_load']>=0 and r['right_load']>=0 and 0<=r['tilt']<=180 and 0<=r['track_l']<=1 and 0<=r['track_a']<=.75,'TAIL_DOMAIN')
        require(not (r['terminal'] or r['censored']) or i==len(rows),'TAIL_AFTER_CLOSE')
    if rows and rows[-1]['terminal'] and not rows[-1]['censored']:
        return 'terminal'
    if len(rows)!=100 or rows[-1]['censored']:
        return 'censored'
    if not all(r['valid'] and r['sync'] for r in rows):
        return 'invalid'
    tail=rows[-10:]
    if not all(r['safe'] for r in tail):
        return 'live_unsafe'
    if not all(max(r['left_load'],r['right_load'])>=LOAD and r['tilt']<=15 and r['track_l']>=TRACK_L and r['track_a']>=TRACK_A for r in tail):
        return 'live_other'
    return 'safe'

def validate_half(x):
    require(set(x)==set(FIELDS) and all(type(v) is int and v>=0 for v in x.values()),'COUNTS')
    require(x['assigned']==x['exposed']+x['nonexposed']+x['pending_unexposed'],'ASSIGN_BALANCE')
    require(x['exposed']==sum(x[k] for k in FIELDS[4:]),'EXPOSED_BALANCE')
    return x

def propose_level(active, halves, *, calibration):
    """Pure design reference. Inputs are assignment-half cohorts closed at epoch end.
    Actual independent reader/commit provenance must be added before use.
    Calibration UNKNOWN/PROXY_LIMITED blocks promotion and demotion.
    """
    require(type(active) is int and 0<=active<LEGACY and len(halves)==2,'DECISION_KEY')
    require(calibration in ('UNKNOWN','PROXY_LIMITED','QUALIFIED'),'CALIBRATION')
    halves=[validate_half(x) for x in halves]
    total={k:sum(x[k] for x in halves) for k in FIELDS}
    def resolved(x):return sum(x[k] for k in ('safe','live_unsafe','live_other','terminal'))
    n=resolved(total);ns=[resolved(x) for x in halves]
    if n<24 or min(ns)<8:return active,'HOLD_LOW_N'
    if 5*total['exposed']<4*total['assigned'] or 5*(total['assigned']-n)>total['assigned']:
        return active,'HOLD_EXPOSURE_OR_CENSOR'
    if calibration!='QUALIFIED':return active,'HOLD_CALIBRATION'
    # Safety never waived. Low safe alone is not evidence of excessive difficulty.
    if 100*(n-total['terminal'])>=85*n and 10*total['safe']>=7*n and all(2*x['safe']>=m for x,m in zip(halves,ns)):
        return min(4,active+1),'PROMOTE' if active<4 else 'HOLD_TOP'
    if all(10*x['safe']<3*m and 100*(m-x['terminal'])<85*m for x,m in zip(halves,ns)):
        return max(0,active-1),'DEMOTE' if active>0 else 'HOLD_BOTTOM'
    return active,'HOLD_RECOVERY'
