"""Prospective R4 command-competence CDF correction, source-only HELD.
No native/PPO, calibration, active-level, bridge-quota or reward authority.
"""
from collections import defaultdict
import hashlib
import json
import math
import numpy as np

MOTIONS = {2: tuple(range(6)), 3: tuple(range(6,12)), 4: tuple(range(6)), 5: tuple(range(6))}
CELLS = tuple((p,m) for p,ms in MOTIONS.items() for m in ms)
ANCHORS = ((0,5,.35),(2,7,-.35)) # learning group, original cell, lateral command
MIN_RESOLVED = 32 # inherited E2 sampler support
MIN_COHORT = 8 # inherited R3 calibration support


def req(ok, label):
    if not bool(ok): raise ValueError('R4_CURRICULUM_'+label)


def sha(row):
    return hashlib.sha256(json.dumps({k:v for k,v in row.items() if k!='sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def rates_from_physical(counts):
    z=np.asarray(counts)
    req(z.shape==(2,24,4) and z.dtype.kind in 'iu' and np.all(z>=0),'PHYSICAL_COUNTS')
    return tuple((int(s[2])+1)/(int(s[1])+int(s[2])+2) if int(s[1])+int(s[2])>=MIN_RESOLVED else .5 for s in z[0])


def cdf(rates):
    req(len(rates)==24 and all(math.isfinite(x) and 0<=x<=1 for x in rates),'RATES')
    out=[]
    for p in range(6):
        ms=MOTIONS.get(p,tuple(range(6))); weights=[0.]*12
        for m in ms:
            base=2. if p in (2,4,5) and m in (0,2,3,4) else 1.
            weights[m]=base*(1.+(rates[CELLS.index((p,m))] if p>=2 else .5))
        total=sum(weights); acc=0.; row=[]
        for w in weights:
            acc+=w/total;row.append(min(acc,1.))
        for i in range(ms[-1],12):row[i]=1.
        out.append(tuple(row))
    return tuple(out)


def complete_pre(rows, group, level):
    windows=defaultdict(list)
    for row in rows:
        for w in row['windows']:
            if w[1]==0 and w[5]==group+1 and w[6]==level+1:
                req(len(w)==12 and 0<=w[0]<8192 and 0<=w[2]<10 and math.isfinite(w[-1]),'WINDOW')
                windows[w[0],w[4]].append(w)
    out=[]
    for v in windows.values():
        v.sort(key=lambda w:w[2]); req(len({w[2] for w in v})==len(v),'DUPLICATE')
        if [w[2] for w in v]==list(range(10)) and all(w[7]&256 for w in v) and [w[3] for w in v]==list(range(v[0][3],v[0][3]+10)):
            out.append(v)
    return out


def proposal(report, *, verify_prefix):
    """Next epoch proposal from a verified same-run, completed TRAIN prefix.
    Reader callback must perform full repository replay in any future live route.
    Historical L1 replay is descriptive only, never a new run's initial CDF.
    """
    link=verify_prefix(report);h=report['r4_records'];l=report['r4_learning_records'];n=len(h)
    req(n==len(l) and n in (4,8,12,16,20),'PREFIX_LENGTH')
    req(link['receipt_count']==link['learning']['receipt_count']==n and link['learning']['last_sha256']==l[-1]['sha256'],'PREFIX_BIND')
    req(link['audited_chunks']==n,'AUDITED_EDGE')
    ph=pl=None
    for i,(a,b) in enumerate(zip(h,l),1):
        req(a['index']==b['index']==i and a['source']=='TRAIN' and a['committed'] is True and a['guarded'] is True and b['source']=='TRAIN_DIAGNOSTIC','SOURCE')
        req(a['sha256']==sha(a) and b['sha256']==sha(b) and b['host_sha256']==a['sha256'] and a['previous_sha256']==ph and b['previous_sha256']==pl,'CHAIN')
        req(b['mastery'] is None and b['production_authorized'] is False,'AUTHORITY')
        ph,pl=a['sha256'],b['sha256']
    hs=h[-4:];ls=l[-4:];active=hs[0]['active'];req(len(active)==24 and all(a['active']==active for a in hs),'ACTIVE')
    physical=sum(np.asarray(a['physical_counts'],dtype=np.int64) for a in hs)
    counts=sum(np.asarray(a['payload']['identity_counts'],dtype=np.int64) for a in hs)
    req(counts.shape==(2,24,6,2,2,2,9) and np.all(counts>=0),'IDENTITY_COUNTS')
    old=rates_from_physical(physical);new=list(old);details=[]
    for group,cell,target in ANCHORS:
        level=active[cell];req(type(level) is int and 0<=level<5,'LEVEL')
        assigned=int(counts[0,cell,level,:,:,:,0].sum())
        windows=complete_pre(ls,group,level);num=len(windows);co=[sum(w[0][0]%2==p for w in windows) for p in (0,1)]
        req(num<=assigned,'ASSIGNED_BOUND')
        blockers=[]
        if num<MIN_RESOLVED: blockers.append('LOW_COMPLETE_N')
        if min(co)<MIN_COHORT: blockers.append('LOW_COHORT_N')
        if not assigned or 5*num<4*assigned: blockers.append('LOW_COVERAGE')
        deficits=[min(1.,abs(1.-sum(w[-1] for w in x)/(10*target))) for x in windows]
        linear=[sum(bool(w[7]&64) for w in x)/10 for x in windows]
        angular=[sum(bool(w[7]&128) for w in x)/10 for x in windows]
        control=[any(w[7]&1 for w in x) for x in windows]
        avg=lambda x:sum(x)/len(x) if x else None
        rate=max(avg(deficits),avg(linear),avg(angular)) if num else None
        if not blockers: new[cell]=max(old[cell],rate)
        details.append(dict(cell=list(CELLS[cell]),level=level,assigned=assigned,complete=num,cohorts=co,
            velocity_error=avg(deficits),linear_failure=avg(linear),angular_failure=avg(angular),control_failed_windows=sum(control),
            legacy_rate=old[cell],competence_rate=rate,proposed_rate=new[cell],blockers=blockers))
    before,after=cdf(old),cdf(new)
    for p in (0,1,4,5): req(before[p]==after[p],'UNTOUCHED_PROFILE')
    for p,ms in MOTIONS.items():
        for m in ms: req(after[p][m]>(after[p][m-1] if m else 0),'MOTION_SUPPORT')
    return dict(status='PROPOSED_CDF_HELD',next_epoch=n//4+1,host_sha256=ph,learning_sha256=pl,
        original_cdf=before,proposed_cdf=after,details=details,active_levels=active,
        relative_R='BLOCKED',mastery=None,numerical_approved=False,production_authorized=False,promotion_authorized=False)


def bridge_design():
    """Distinct pure-lateral ladder proposal; never aliases historical ID 14.
    No runtime ID or quota changes are authorized by this function.
    """
    return dict(left=[(0.,.175,0.),(0.,.2625,0.),(0.,.35,0.)],right=[(0.,-.175,0.),(0.,-.2625,0.),(0.,-.35,0.)],
        historical_right=(.15,-.275,0.),new_right_ids=None,quota_change=None,stage_advance=False,
        numerical_approved=False,production_authorized=False)


def right_bridge_candidate(xp, selection):
    """Prospective selection adapter over exact old quota_step result.
    New ID 15 is deliberately incompatible with historical native readers.
    Must bind all command/latch/metric/reader paths before any runtime use.
    """
    ids=selection['variant'];counts=selection['counts'];bad=selection['bad']
    req(ids.ndim==1 and ids.dtype==xp.int32 and counts.shape==(16,2) and counts.dtype==xp.int32 and bad.shape==() and bad.dtype==xp.bool_,'BRIDGE_SCHEMA')
    invalid=xp.any((ids!=0)&(ids!=12)&(ids!=14))
    failed=bad|invalid
    proposed=xp.where(ids==14,xp.int32(15),ids)
    # Preserve the inherited quota update; any new invalid identity hard-stops.
    return dict(selection,variant=xp.where(failed,xp.zeros_like(ids),proposed),bad=failed)


def bridge_command(variant):
    """New proposal retains immutable historical command identity."""
    req(type(variant) is int and variant in (12,13,14,15),'BRIDGE_ID')
    return {12:(0.,.175,0.),13:(0.,.2625,0.),14:(.15,-.275,0.),15:(0.,-.175,0.)}[variant]


def verify_applied(plan, rows):
    """Independent expected-CDF application check; not a full legacy reader."""
    req(plan['status']=='PROPOSED_CDF_HELD' and plan['production_authorized'] is False,'PLAN_AUTHORITY')
    epoch=plan['next_epoch'];req(2<=epoch<=6 and len(rows)==4,'APPLICATION_EPOCH')
    want=np.asarray(plan['proposed_cdf'],np.float32)
    for i,r in enumerate(rows,1):
        req(r['index']==4*(epoch-1)+i and np.array_equal(np.asarray(r['cdf'],np.float32),want),'APPLICATION_CDF')
        req(r['active']==plan['active_levels'],'APPLICATION_ACTIVE')
    return True
