"""R4-B held host evidence contract. No runtime, calibration or sampler authority.
Consumes previously independently replayed B5 summaries, not native rows.
R3 labels remain immutable. Missing evidence is not success.
"""
import math
from functools import reduce
from operator import or_

REASONS = ('control','joint','force','collision','load','tilt','linear','angular')
COMPLETE = ('safe','live_unsafe','live_other')
OUTCOMES = COMPLETE + ('terminal','invalid','censored','nonexposed','pending')


def require(ok, why):
    if not ok:
        raise ValueError('SCPHC_R4_CONTRACT_'+why)


def window(w, phase):
    """Independent arithmetic checks of the retained strict-window summary."""
    h = w['usable_hist']; closes = [w[k] for k in ('invalid','terminal','censored')]
    require(w['phase']==phase and len(h)==256 and all(type(n) is int and n>=0 for n in h+closes), 'WINDOW_SCHEMA')
    require(sum(h)+sum(closes)<=10 and sum(closes)<=1, 'WINDOW_COUNT')
    complete=sum(h)==10 and not any(closes)
    union=reduce(or_,(i for i,n in enumerate(h) if n),0)
    strict=complete and union==0
    reasons={k:sum(n for i,n in enumerate(h) if i&(1<<j)) for j,k in enumerate(REASONS)}
    label=('safe' if strict else 'live_unsafe' if union&15 else 'live_other') if complete and phase=='post' else None
    require(w['complete'] is complete and w['strict'] is strict and w['union']==(union if complete else None) and w['reasons']==reasons and w['r3_tail_label']==label,'WINDOW_BIND')
    return dict(complete=complete,strict=strict,union=union if complete else None,reasons=reasons,usable=sum(h),label=label)


def describe(result):
    """Descriptive axes, not a replacement safe numerator or evidence of causality."""
    key=result['key']; require(len(key)==6 and all(type(k) is int for k in key),'KEY')
    split,seed,profile,motion,level,side=key
    require(split in (0,1) and seed==(18425001,18425003)[split],'DIAGNOSTIC_SEED')
    require(profile in (2,3,4,5) and motion in (range(6,12) if profile==3 else range(6)) and 0<=level<5 and side in (2,3),'DOMAIN')
    limit=3 if profile==4 else 2
    count=result['push_count']; out=result['outcome']
    require(type(count) is int and 0<=count<=limit and out in OUTCOMES,'LIFECYCLE')
    pre=window(result['baseline'],'pre'); post=window(result['tail'],'post')
    require((out in COMPLETE)==post['complete'] and (out not in COMPLETE or (count==limit and out==post['label'])),'TAIL_BIND')
    require(not (out=='terminal' and count==0) and not (out=='nonexposed' and count!=0),'EXPOSURE_BIND')
    require(result['mastery'] is None and all(result[k] is False for k in ('native_provenance_verified','calibration_authorized','numerical_approved')),'AUTHORITY')
    paired=pre['complete'] and post['complete']; m=result['motion']
    require((m is not None)==paired,'PAIR_BIND')
    progress=None; blockers=[]
    if paired:
        require(m['motion']==motion and m['pre_strict'] is pre['strict'] and m['post_strict'] is post['strict'] and m['phase_verified'] is False and m['mastery'] is None and m['numerical_contract']=='HELD','MOTION_BIND')
        expected_base='R3_STRICT_BASELINE' if pre['strict'] else 'BASELINE_UNQUALIFIED'
        require(m['baseline_status']==expected_base,'BASELINE_BIND')
        progress={}
        for k in ('linear','angular'):
            a,b=m['pre'][k],m['post'][k]
            require(all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in (a['mean'],a['max'],b['mean'],b['max'])) and a['mean']<=a['max'] and b['mean']<=b['max'],'ERROR_DOMAIN')
            progress[k]='IMPROVED' if b['mean']<a['mean'] else 'WORSE' if b['mean']>a['mean'] else 'EQUAL'
    if out not in COMPLETE: blockers.append(out.upper())
    if count!=limit: blockers.append('INCOMPLETE_CHAIN')
    if not pre['strict']: blockers.append('BASELINE_UNQUALIFIED' if pre['complete'] else 'BASELINE_INCOMPLETE')
    if post['complete']:
        blockers.extend('TAIL_'+k.upper() for k in REASONS if post['reasons'][k])
    blockers.extend(('PHASE_UNVERIFIED','NATIVE_PROVENANCE_UNVERIFIED','NUMERICAL_UNAPPROVED'))
    return dict(key=tuple(key),outcome=out,full_chain=count==limit,complete_tail=post['complete'],
        strict_baseline=pre['strict'],strict_tail=post['strict'],strict_pair=pre['strict'] and post['strict'],
        pre_reasons=pre['reasons'],tail_reasons=post['reasons'],
        tail_physical_flags_clear=None if not post['complete'] else not bool(post['union']&62),
        tail_request_clear=None if not post['complete'] else not bool(post['union']&1),
        tail_tracking_clear=None if not post['complete'] else not bool(post['union']&192),
        relative_mean_progress=progress,blockers=tuple(blockers),mastery=None,
        numerical_approved=False,calibration_authorized=False,promotion_authorized=False)
