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
    return tuple(f32(sum(weights[:k+1])/100) for k in range(6))

def select_level(cdf,draw):
    require(tuple(cdf) in tuple(level_cdf(k) for k in range(5)) and type(draw) in (int,float) and math.isfinite(draw) and 0<=draw<1,'CDF')
    draw=f32(draw)
    require(draw<1,'DRAW_F32')
    return next(k for k,v in enumerate(cdf) if draw<v)

def validate_tail_row(r,i):
    fields={'age','terminal','censored','valid','sync','safe','left_load','right_load','tilt','track_l','track_a'}
    require(set(r)==fields and type(r['age']) is int and r['age']==i,'TAIL_SCHEMA')
    require(all(type(r[k]) is bool for k in ('terminal','censored','valid','sync','safe')),'TAIL_FLAGS')
    require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) for k in ('left_load','right_load','tilt','track_l','track_a')),'TAIL_FINITE')
    require(r['left_load']>=0 and r['right_load']>=0 and 0<=r['tilt']<=180 and 0<=r['track_l']<=1 and 0<=r['track_a']<=.75,'TAIL_DOMAIN')

def classify_tail(rows):
    """Host reference: rows strictly AFTER final event, contiguous ages 1..100.
    No success from event row, incomplete window, invalid state, or terminal.
    Caller must supply actual witnesses, not reward credit or inferred flags.
    """
    require(len(rows)<=100,'TAIL_LENGTH')
    for i,r in enumerate(rows,1):
        validate_tail_row(r,i)
        require(not (r['terminal'] or r['censored']) or i==len(rows),'TAIL_AFTER_CLOSE')
    if any(not r['valid'] or (not r['sync'] and not r['censored']) for r in rows):
        return 'invalid'
    if rows and rows[-1]['terminal'] and not rows[-1]['censored']:
        return 'terminal'
    if len(rows)!=100 or rows[-1]['censored']:
        return 'censored'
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
    if total['invalid']:return active,'HOLD_INVALID'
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

# HELD integration boundary. Pure host reference, not a native/PPO dispatch.
# Legacy episode outcome and scheduler remain authoritative for their old counters.
LIVE = 'pending'
CLOSED = ('safe','live_unsafe','live_other','terminal','invalid','censored','nonexposed')
CELLS = tuple((p,m,l,h) for p in (2,3,4,5)
              for m in (range(6,12) if p==3 else range(6))
              for l in range(6) for h in (1,2))

def begin_recovery(profile,motion,level,half):
    key=(profile,motion,level,half)
    require(all(type(k) is int for k in key) and key in CELLS,'CELL_KEY')
    return dict(key=key,age=0,count=0,last=-1,streak=0,unsafe=False,outcome=LIVE)

def recovery_step(s,row):
    """One actual native row; event age is pre-step age (zero based).
    No event row counts as post-event recovery. Caller supplies independently
    checked scheduler event, actual magnitude and native witnesses. No runtime.
    """
    require(set(s)=={'key','age','count','last','streak','unsafe','outcome'},'CARRY_SCHEMA')
    p,m,l,h=s['key']; age,n,last,streak=(s[k] for k in ('age','count','last','streak'))
    limit=3 if p==4 else 2
    require(s['key'] in CELLS and all(type(k) is int for k in s['key']) and all(type(k) is int for k in (age,n,last,streak)) and age>=0 and 0<=n<=limit and 0<=streak<=10 and type(s['unsafe']) is bool and s['outcome'] in (LIVE,*CLOSED),'CARRY_DOMAIN')
    require((n==0 and last==-1) or (n>0 and 0<=last<age),'CARRY_EVENT')
    fields={'age','key','event','magnitude','legacy_magnitude','terminal','censored','valid','sync','safe','left_load','right_load','tilt','track_l','track_a'}
    require(set(row)==fields and row['key']==s['key'] and type(row['age']) is int and row['age']==age and type(row['event']) is int and 0<=row['event']<=limit,'ROW_IDENTITY')
    q={k:v for k,v in row.items() if k not in ('key','event','magnitude','legacy_magnitude')};q['age']=1
    # Validate all witness domains even on terminal/censored/event rows.
    validate_tail_row(q,1)
    require(type(row['magnitude']) in (int,float) and math.isfinite(row['magnitude']),'ROW_MAG')
    e=row['event'];out=s['outcome'];unsafe=s['unsafe']
    if out!=LIVE:
        require(e==0,'EVENT_AFTER_CLOSE')
        return dict(s,age=age+1)
    if e:
        require(e==n+1 and n<limit and f32(row['magnitude'])==dose(l,e,row['legacy_magnitude']),'ACTUAL_DOSE')
        n+=1;last=age;streak=0;unsafe=False
    # Explicit censor takes precedence over terminal only for a real censor.
    # Invalid physical evidence never hides under terminal or censor.
    if not row['valid'] or (not row['sync'] and not row['censored']):out='invalid'
    elif row['censored']:out='censored' if n else 'nonexposed'
    elif row['terminal']:out='terminal' if n else 'nonexposed'
    elif n==limit and not e:
        k=age-last;require(1<=k<=100,'TAIL_CLOCK')
        if k>=91:
            unsafe=unsafe or not row['safe']
            good=row['safe'] and max(row['left_load'],row['right_load'])>=LOAD and row['tilt']<=15 and row['track_l']>=TRACK_L and row['track_a']>=TRACK_A
            streak=min(10,streak+1) if good else 0
        if k==100:out='live_unsafe' if unsafe else 'safe' if streak==10 else 'live_other'
    return dict(s,age=age+1,count=n,last=last,streak=streak,unsafe=unsafe,outcome=out)

def close_recovery(s):
    """Budgeted host reset: unresolved exposure is never a success."""
    return dict(s,outcome=('censored' if s['count'] else 'nonexposed') if s['outcome']==LIVE else s['outcome'])

def epoch_reference(chunks,epoch,active,calibration):
    """Host arithmetic reader for proposed 4-chunk contract. Sparse cumulative
    cohort counters must be supplied by a future independent actual-row guard.
    Exact committed provenance/edge reconstruction remains HELD; no dispatch.
    """
    require(type(epoch) is int and 1<=epoch<=6 and len(chunks)==4,'EPOCH')
    keys={(p,m) for p,m,_,_ in CELLS}
    require(set(active)==set(calibration)==keys,'EPOCH_CELLS')
    prev={k:dict.fromkeys(FIELDS,0) for k in CELLS}
    for j,ch in enumerate(chunks):
        require(set(ch)=={'epoch','index','source','committed','guarded','cells'} and type(ch['epoch']) is int and ch['epoch']==epoch and type(ch['index']) is int and ch['index']==4*(epoch-1)+j+1 and ch['source']=='TRAIN' and ch['committed'] is True and ch['guarded'] is True,'CHUNK_PROVENANCE')
        require(set(ch['cells'])==set(CELLS),'CHUNK_CELLS')
        for k,x in ch['cells'].items():
            validate_half(x);old=prev[k]
            require(all(x[f]>=old[f] for f in FIELDS if not f.startswith('pending')),'COUNTER_REWIND')
            require(j>=2 or k[3]==1 or not any(x.values()),'FUTURE_COHORT')
            require(j<2 or k[3]==2 or x['assigned']==old['assigned'],'COHORT_DRIFT')
        cap=(5,5,5,4)[j]*262144
        require(sum(x['assigned']-prev[k]['assigned'] for k,x in ch['cells'].items())<=cap,'ASSIGN_CAP')
        require(sum(x['pending_unexposed']+x['pending_exposed'] for x in ch['cells'].values())<=8192,'PENDING_CAP')
        require(not any(x['invalid'] for x in ch['cells'].values()),'INVALID_COMMITTED')
        prev={k:dict(x) for k,x in ch['cells'].items()}
    result={}
    for p,m in sorted(keys):
        l=active[p,m];require(type(l) is int and 0<=l<LEGACY,'ACTIVE')
        nxt,why=propose_level(l,[prev[p,m,l,h] for h in (1,2)],calibration=calibration[p,m])
        result[p,m]=dict(active=l,next=nxt if epoch<6 else None,reason=why,cdf=level_cdf(nxt) if epoch<6 else None)
    return result

# JIT-shape-safe arithmetic helpers; xp is injected by caller. No JAX import.
def native_dose(xp,hard,event,level,ordinal,legacy):
    """Prospective splice immediately before actual body_delta. Preserve the
    original magnitude for every non-treatment row, including legacy sentinel.
    Invalid IDs are rejected separately by actual_dose_bad before any SGD.
    """
    shape=legacy.shape
    require(legacy.dtype==xp.float32 and all(v.shape==shape for v in (hard,event,level,ordinal)) and hard.dtype==event.dtype==xp.bool_ and level.dtype==ordinal.dtype==xp.int32,'DOSE_ARRAY_SCHEMA')
    table=xp.asarray(LEVELS,xp.float32)
    row=table[xp.clip(level,0,4)]
    v=xp.where(ordinal==1,row[...,0],row[...,1])
    return xp.where(hard&event&(level>=0)&(level<LEGACY),v,legacy)

def actual_dose_bad(xp,hard,event,level,ordinal,legacy,actual):
    """Check selected actual magnitude against the independently retained old
    draw. Not a substitute for scheduler, qvel-delta or direction validation.
    """
    expected=native_dose(xp,hard,event,level,ordinal,legacy)
    require(actual.shape==legacy.shape and actual.dtype==legacy.dtype,'ACTUAL_DOSE_SCHEMA')
    lower=xp.where(ordinal==1,xp.float32(.45),xp.float32(.35))
    bad=(hard&((level<0)|(level>LEGACY)))|(~hard&(level!=-1))
    bad=bad|(hard&event&((ordinal<1)|(ordinal>3)|~xp.isfinite(legacy)|(legacy<lower)|(legacy>=xp.float32(.60))))
    return bad|~xp.isfinite(actual)|(actual!=expected)|(xp.signbit(actual)!=xp.signbit(expected))

def actual_dose_masks(xp,hard,event,level,ordinal,actual):
    """Separate physically legacy-sized events from legacy-sentinel draws;
    never count light events toward the original hard-dose coverage.
    Caller must first pass actual_dose_bad and native event/direction checks.
    """
    lower=xp.where(ordinal==1,xp.float32(.45),xp.float32(.35))
    old=hard&event&xp.isfinite(actual)&(actual>=lower)&(actual<xp.float32(.60))
    return old,old&(level==LEGACY),hard&event&~old
