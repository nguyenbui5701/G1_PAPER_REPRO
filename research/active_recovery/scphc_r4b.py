"""R4-B held host reference: attribution only, no change to V1 or any gate.
No JAX, native call, checkpoint, dispatch or new numerical threshold.
Requires independently guarded actual rows before integration; fixtures are not
physical evidence. No API here returns an authorization or a new mastery label.
"""
import math
import struct


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


LOAD = f32(.05)
TRACK_L = f32(math.exp(f32(-.20**2/.25)))
TRACK_A = f32(f32(.75)*f32(math.exp(f32(-.30**2/.25))))
REASONS = ('control', 'joint', 'force', 'collision', 'load', 'tilt', 'linear', 'angular')
FLAGS = ('valid', 'sync', 'terminal', 'timeout', 'refresh', 'changed', 'ext_censored')
NUMBERS = ('left_load','right_load','tilt','track_l','track_a')


def require(ok, why):
    if not ok:
        raise ValueError('SCPHC_R4B_'+why)


def row_attribution(row):
    """Exact R3 strict components; flags are actual retained last-step witnesses.
    Four excess flags must independently match pinned native range checks. Invalid
    or censored rows cannot earn a strict-safe label. All overlapping reasons kept.
    """
    require(set(row)==set(('age','iarl_safe')+FLAGS+NUMBERS+REASONS[:4]), 'ROW_SCHEMA')
    require(type(row['age']) is int and row['age']>=0, 'AGE')
    require(all(type(row[k]) is bool for k in ('iarl_safe',)+FLAGS+REASONS[:4]), 'FLAGS')
    require(all(type(row[k]) in (float,int) and math.isfinite(row[k]) for k in NUMBERS), 'FINITE')
    l,r,t,v,w=(f32(row[k]) for k in NUMBERS)
    require(l>=0 and r>=0 and 0<=t<=180 and 0<=v<=1 and 0<=w<=.75, 'DOMAIN')
    fail=tuple(row[k] for k in REASONS[:4])+(max(l,r)<LOAD,t>15,v<TRACK_L,w<TRACK_A)
    require(row['iarl_safe']==(not any(fail[:4])), 'NATIVE_SAFE_BIND')
    usable=row['valid'] and row['sync'] and not any(row[k] for k in FLAGS[2:])
    mask=sum((1<<i) for i,x in enumerate(fail) if x)
    return dict(usable=usable,mask=mask,strict=usable and mask==0,
                no_physical_flag=usable and not any(fail[1:4]),
                request_feasible=usable and not fail[0],
                stability_proxy=usable and not any(fail[4:6]),
                tracking=usable and not any(fail[6:]))


def window_attribution(rows,phase):
    """Exactly ten relevant rows: pre age 190..199 or post-final age 91..100.
    All prior lifecycle, final ordinal and commit provenance must be bound outside
    this function. Incomplete/invalid/censored windows never count as safe.
    """
    require(phase in ('pre','post'), 'PHASE')
    start=190 if phase=='pre' else 91
    require(len(rows)<=10, 'WINDOW_LENGTH')
    vals=[]
    for i,row in enumerate(rows):
        require(row['age']==start+i, 'WINDOW_CLOCK')
        vals.append(row_attribution(row))
    union=0; hist=[0]*256; invalid=0
    for v in vals:
        if v['usable']:
            union|=v['mask']; hist[v['mask']]+=1
        else:
            invalid+=1
    complete=len(vals)==10 and invalid==0
    strict=complete and union==0
    return dict(phase=phase,complete=complete,strict=strict,
                r3_tail_label=('safe' if strict else 'live_unsafe' if union&15 else 'live_other') if complete else None,
                union=union if complete else None,usable_hist=hist,invalid=invalid,
                reasons={name:sum(hist[m] for m in range(256) if m&(1<<i)) for i,name in enumerate(REASONS)})


def control_witness(request,stored,ranges,limited,clamp_enabled):
    """Host-only control domain witness, not measured applied actuation.
    Pinned R3 adapter expects motor_targets == retained data.ctrl. A clamped
    value is a conditional prediction only, never a substitute for native force.
    """
    require(len(request)==len(stored)==len(ranges)==len(limited)==29,'CTRL_SHAPE')
    require(clamp_enabled is None or type(clamp_enabled) is bool,'CLAMP_FLAG')
    expected=[]; violations=[]
    for a,b,bounds,lim in zip(request,stored,ranges,limited):
        require(len(bounds)==2 and type(lim) is bool,'CTRL_RANGE_SCHEMA')
        require(all(type(x) in (int,float) and math.isfinite(x) for x in (a,b,*bounds)),'CTRL_FINITE')
        a,b,lo,hi=map(f32,(a,b,*bounds)); require(not lim or lo<=hi,'CTRL_RANGE')
        require(a==b,'REQUEST_STORED_BIND')
        violations.append(lim and (a<lo or a>hi))
        expected.append(min(max(a,lo),hi) if lim and clamp_enabled is True else a)
    return dict(request_excess=any(violations),violating_actuators=tuple(i for i,v in enumerate(violations) if v),
                conditional_effective=None if clamp_enabled is None else tuple(expected),
                actual_effective_verified=False)
