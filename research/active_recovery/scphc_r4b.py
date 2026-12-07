"""R4-B held host reference: attribution only, no change to V1 or any gate.
No JAX, native call, checkpoint, dispatch or new numerical threshold.
Requires independently guarded actual rows before integration; fixtures are not
physical evidence. No API here returns an authorization or a new mastery label.
"""
import math
import struct


def f32(x):
    if type(x) not in (int,float) or not math.isfinite(x):
        raise ValueError('SCPHC_R4B_F32_FINITE')
    try:
        y=struct.unpack('<f', struct.pack('<f', x))[0]
    except (OverflowError,struct.error) as e:
        raise ValueError('SCPHC_R4B_F32_RANGE') from e
    if not math.isfinite(y):
        raise ValueError('SCPHC_R4B_F32_RANGE')
    return y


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
    l,r,t,v,w=(row[k] for k in NUMBERS)
    require(l>=0 and r>=0 and 0<=t<=180 and 0<=v<=1 and 0<=w<=.75, 'RAW_DOMAIN')
    l,r,t,v,w=map(f32,(l,r,t,v,w))
    require(l>=0 and r>=0 and 0<=t<=180 and 0<=v<=1 and 0<=w<=.75, 'DOMAIN')
    fail=tuple(row[k] for k in REASONS[:4])+(max(l,r)<LOAD,t>15,v<TRACK_L,w<TRACK_A)
    require(row['iarl_safe']==(not any(fail[:4])), 'NATIVE_SAFE_BIND')
    administrative=any(row[k] for k in ('timeout','refresh','changed'))
    # R3 advance precedence: bad, administrative, terminal, E2 censor.
    status=('invalid' if not row['valid'] or (not row['sync'] and not administrative) else
            'censored' if administrative else 'terminal' if row['terminal'] else
            'censored' if row['ext_censored'] else 'usable')
    usable=status=='usable'
    mask=sum((1<<i) for i,x in enumerate(fail) if x)
    return dict(usable=usable,status=status,mask=mask,strict=usable and mask==0,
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
        require(vals[-1]['usable'] or i==len(rows)-1,'WINDOW_AFTER_CLOSE')
    union=0; hist=[0]*256; closures=dict(invalid=0,terminal=0,censored=0)
    for v in vals:
        if v['usable']:
            union|=v['mask']; hist[v['mask']]+=1
        else:
            closures[v['status']]+=1
    complete=len(vals)==10 and not any(closures.values())
    strict=complete and union==0
    return dict(phase=phase,complete=complete,strict=strict,
                r3_tail_label=('safe' if strict else 'live_unsafe' if union&15 else 'live_other') if complete and phase=='post' else None,
                union=union if complete else None,usable_hist=hist,**closures,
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
        require(struct.pack('<f',a)==struct.pack('<f',b),'REQUEST_STORED_BIND')
        violations.append(lim and (a<lo or a>hi))
        expected.append(min(max(a,lo),hi) if lim and clamp_enabled is True else a)
    return dict(request_excess=any(violations),violating_actuators=tuple(i for i,v in enumerate(violations) if v),
                conditional_effective=None if clamp_enabled is None else tuple(expected),
                actual_effective_verified=False)


# R4-B2: descriptive, prospective witness reference only. No mastery decision.
# Exact hard30_extended.COMMANDS at pinned historical source.
COMMANDS = ((0.,0.,0.),(.2,0.,0.),(.6,0.,0.),(.4,0.,.8),
            (.4,0.,-.8),(0.,.35,0.),(-.2,0.,0.),(0.,-.35,0.),
            (.3,.2,0.),(.3,-.2,0.),(0.,0.,.8),(0.,0.,-.8))


def range_diagnostics(values,ranges,limited):
    """Independent native range arithmetic. Bound occupancy is not proof of clipping.
    Unlimited and degenerate ranges do not yield invented normalized reserve.
    """
    require(len(values)==len(ranges)==len(limited)==29,'RANGE_SHAPE')
    result=[]
    for x,bounds,lim in zip(values,ranges,limited):
        require(len(bounds)==2 and type(lim) is bool,'RANGE_SCHEMA')
        x,lo,hi=map(f32,(x,*bounds));require(not lim or lo<=hi,'RANGE_ORDER')
        over=max(lo-x,x-hi,0.) if lim else None
        at_bound=(x==lo or x==hi) if lim else None
        width=hi-lo if lim else None
        result.append(dict(excess=lim and over>0,overshoot=over,at_bound=at_bound,
                           relative_overshoot=over/width if lim and width>0 else None,
                           signed_utilization=abs(x)/(hi if x>=0 else -lo) if lim and lo<0<hi else None))
    return tuple(result)


def actuator_attribution(row,*,request,stored,control_range,control_limited,
                         joint,joint_range,joint_limited,force,force_range,force_limited,
                         clamp_enabled):
    """Same retained solve epoch only; source/model/flags independently pinned later.
    No actual effective control or raw pre-clamp force inference from stored arrays.
    """
    a=row_attribution(row)
    c=control_witness(request,stored,control_range,control_limited,clamp_enabled)
    result={k:range_diagnostics(v,b,m) for k,v,b,m in (
        ('control',stored,control_range,control_limited),('joint',joint,joint_range,joint_limited),
        ('force',force,force_range,force_limited))}
    for k,axes in result.items():
        require(row[k]==any(x['excess'] for x in axes),'RANGE_FLAG_BIND_'+k)
    require(c['request_excess']==row['control'],'REQUEST_FLAG_BIND')
    return dict(usable=a['usable'],ranges=result,control=c,
                actual_effective_verified=False,raw_preclamp_force_verified=False,
                hardware_reserve_verified=False)


def motion_row(record,motion):
    """Reconstruct absolute velocity error in the pinned local frame.
    Signed components and support proxy are descriptive, not gait phase identity.
    """
    require(type(motion) is int and 0<=motion<12,'MOTION_ID')
    require(set(record)=={'row','motion','command','velocity'} and type(record['motion']) is int
            and record['motion']==motion,'MOTION_SCHEMA')
    require(len(record['command'])==len(record['velocity'])==3,'VELOCITY_SHAPE')
    u=tuple(map(f32,record['command']));v=tuple(map(f32,record['velocity']))
    require(u==tuple(map(f32,COMMANDS[motion])),'COMMAND_BIND')
    row=record['row'];a=row_attribution(row)
    delta=tuple(x-y for x,y in zip(v,u))
    linear=math.hypot(*delta[:2]);angular=abs(delta[2])
    # Historical R3 guard uses 2e-6 against retained tracking reward.
    # This host recomputation is diagnostic, not bit-identical XLA arithmetic.
    require(abs(math.exp(-linear**2/.25)-f32(row['track_l']))<=2e-6 and
            abs(.75*math.exp(-angular**2/.25)-f32(row['track_a']))<=2e-6,'TRACK_BIND')
    support=int(f32(row['left_load'])>=LOAD)+2*int(f32(row['right_load'])>=LOAD)
    return dict(usable=a['usable'],support=support,linear=linear,angular=angular,delta=delta)


def motion_comparison(pre,post,motion):
    """Compare same-command windows and loaded-foot bins; no future-based filtering.
    Caller must bind both windows to the same assignment, actual ordinal and clocks.
    No same-phase claim, no relative/absolute threshold is changed, no mastery label.
    """
    a=window_attribution([x['row'] for x in pre],'pre')
    b=window_attribution([x['row'] for x in post],'post')
    p=[motion_row(x,motion) for x in pre];q=[motion_row(x,motion) for x in post]
    def summary(rows):
        if not rows:return None
        return {k:{'mean':sum(x[k] for x in rows)/len(rows),'max':max(x[k] for x in rows)} for k in ('linear','angular')}
    bins={}
    for support in range(4):
        left=[x for x in p if x['usable'] and x['support']==support]
        right=[x for x in q if x['usable'] and x['support']==support]
        bins[support]=dict(pre_n=len(left),post_n=len(right),pre=summary(left),post=summary(right),
                           comparable=bool(left and right))
    # Complete windows only for whole-window summaries; incomplete still reported.
    complete=a['complete'] and b['complete']
    comparable=complete and all(x['comparable'] for x in bins.values() if x['pre_n'] or x['post_n'])
    return dict(motion=motion,pre_strict=a['strict'],post_strict=b['strict'],
                pre=summary(p) if complete else None,post=summary(q) if complete else None,
                support_bins=bins,support_comparable=comparable,phase_verified=False,
                baseline_status='R3_STRICT_BASELINE' if a['strict'] else 'BASELINE_UNQUALIFIED',
                mastery=None,numerical_contract='HELD')


def actuator_window(records,phase):
    """Bounded ten-row diagnostic, counts in control ticks (not substeps).
    Missing/unlimited axes remain unknown; partial windows are not successes.
    Actual same-assignment/solve provenance must be verified by a future reader.
    """
    require(all(set(x)=={'row','actuator'} for x in records),'ACTUATOR_WINDOW_SCHEMA')
    w=window_attribution([x['row'] for x in records],phase)
    rows=[actuator_attribution(x['row'],**x['actuator']) for x in records]
    result={}
    for k in ('control','joint','force'):
        axes=[]
        for i in range(29):
            observed=[r['ranges'][k][i] for r in rows if r['usable']]
            bounded=[r for r in observed if r['overshoot'] is not None]
            axes.append(dict(usable_ticks=len(observed),bounded_ticks=len(bounded),
                excess_ticks=sum(r['excess'] for r in bounded),bound_ticks=sum(r['at_bound'] for r in bounded),
                max_overshoot=max((r['overshoot'] for r in bounded),default=None)))
        result[k]=tuple(axes)
    return dict(complete=w['complete'],strict=w['strict'],status_counts={k:w[k] for k in ('invalid','terminal','censored')},
                axes=result,actual_effective_verified=False,hardware_reserve_verified=False)
