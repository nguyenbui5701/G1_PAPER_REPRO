"""Held R4-B8 evidence contract; no runtime, calibration, or mastery authority."""
import collections
import hashlib
import json
import math
import sys
import zipfile

REASONS=('control','joint','force','collision','load','tilt','linear','angular')
DECISION_SHA='4cdb3c93d9c44974dcafdae05f5dafddb09bfd2704433ffcd5e1b186fe8fcfc0'
RAW_SHA='0feef68339d95b39bd922488f4900617b4c99ccecc138f536003cb6ba449f801'
SEEDS={'CAL':(18426001,18426003,18426007,18426009),'VAL':(18426011,18426013,18426017,18426019)}


def req(ok, why):
    if not ok: raise ValueError('R4B8_'+why)


def window(w, phase):
    """Reconstruct immutable R3 eight-reason union; no new threshold."""
    h=w['usable_hist']; closed=[w[k] for k in ('invalid','terminal','censored')]
    req(w['phase']==phase and len(h)==256 and all(type(n) is int and n>=0 for n in h+closed),'HIST')
    req(sum(h)+sum(closed)<=10 and sum(closed)<=1,'COUNT')
    complete=sum(h)==10 and not any(closed); union=0
    for i,n in enumerate(h):
        if n: union|=i
    reasons={k:sum(n for i,n in enumerate(h) if i&(1<<j)) for j,k in enumerate(REASONS)}
    strict=complete and union==0
    label=('safe' if strict else 'live_unsafe' if union&15 else 'live_other') if complete and phase=='post' else None
    req(w['complete'] is complete and w['strict'] is strict and w['union']==(union if complete else None) and w['reasons']==reasons and w['r3_tail_label']==label,'R3_BIND')
    return dict(complete=complete,strict=strict,label=label,reasons=reasons,physical_clear=None if not complete else not bool(union&63),tracking_clear=None if not complete else not bool(union&192))


def assess(pre, tail, off_pre, comparison, raw, outcome, push_count):
    """Separate P/C legacy flags from unapproved relative R. Never promote."""
    a=window(pre,'pre'); b=window(tail,'post'); o=window(off_pre,'pre')
    req(type(push_count) is int and 0<=push_count<=2,'ORDINAL')
    req(outcome in ('safe','live_unsafe','live_other','terminal','invalid','censored','nonexposed','pending'),'OUTCOME')
    live=outcome in ('safe','live_unsafe','live_other')
    req(live==b['complete'] and (not live or (push_count==2 and b['label']==outcome)),'LIFECYCLE')
    req(not (outcome=='terminal' and push_count==0) and not (outcome=='nonexposed' and push_count!=0),'EXPOSURE')
    req(raw['strict_tail'] is b['strict'] and raw['outcome']==outcome and len(raw['events'])==push_count,'RAW_BIND')
    matched=comparison.get('prefix_observables_match',False); complete=comparison['complete']
    req(type(matched) is bool and type(complete) is bool and raw['matched'] is matched and raw['complete'] is complete,'MATCH_BIND')
    req(not complete or (matched and live and push_count==2),'PAIR_LIFECYCLE')
    req(comparison['mastery'] is None and comparison.get('numerical_approved',False) is False and comparison.get('phase_verified',False) is False,'AUTHORITY')
    blockers=[]; delta=None; off=None; trend=None
    if not live: blockers.append(outcome.upper())
    if push_count!=2: blockers.append('INCOMPLETE_CHAIN')
    if not a['strict']: blockers.append('PUSH_PRE_UNQUALIFIED')
    if not o['strict']: blockers.append('OFF_PRE_UNQUALIFIED')
    if not matched: blockers.append('PREFIX_UNMATCHED')
    if not complete: blockers.append('PAIR_INCOMPLETE')
    if complete:
        off=window(comparison['off_tail'],'post'); q=window(comparison['push_tail'],'post')
        req(q==b and comparison['push_tail']['usable_hist']==tail['usable_hist'] and off['complete'],'TAIL_BIND')
        for k in ('off_tail','push_tail'):
            req(raw[k]['n']==10,'RAW_TAIL_COUNT')
            w=off if k=='off_tail' else b
            for f,name in [('request_union','control'),('joint_excess','joint'),('force_excess','force'),('collision','collision')]:
                req(raw[k][f]==w['reasons'][name],'RAW_PHYSICAL_BIND')
        x,y=comparison['off_mean'],comparison['push_mean']; delta=comparison['delta']
        req(len(x)==len(y)==len(delta)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in x+y+delta) and min(x+y)>=0,'ERROR_DOMAIN')
        req(all(math.isclose(j-i,k,abs_tol=1e-12,rel_tol=0) for i,j,k in zip(x,y,delta)),'DELTA_ARITHMETIC')
        trend=['IMPROVED' if v<0 else 'WORSE' if v>0 else 'EQUAL' for v in delta]
        if not off['strict']: blockers.append('OFF_TAIL_UNQUALIFIED')
    if b['complete']: blockers.extend('TAIL_'+k.upper() for k,n in b['reasons'].items() if n)
    blockers.extend(('PHASE_UNVERIFIED','NATIVE_PROVENANCE_UNVERIFIED','RELATIVE_NUMERICAL_UNAPPROVED'))
    return dict(outcome=outcome,strict_tail=b['strict'],P_legacy=b['physical_clear'],C_legacy=b['tracking_clear'],R='HELD' if complete and a['strict'] and o['strict'] and off['strict'] else 'BLOCKED',relative_delta=delta,relative_trend=trend,off_pre_strict=o['strict'],push_pre_strict=a['strict'],off_tail_strict=None if off is None else off['strict'],blockers=blockers,mastery=None,numerical_approved=False,calibration_authorized=False,promotion_authorized=False)


def replay(d, r):
    req(d['status']=='REPLAY_COMPLETE_HELD' and d['groups']==288 and d['rows']==126985 and len(d['blocks'])==96,'DECISION')
    req(r['decision_sha256']==DECISION_SHA and r['inventory_verified']==1162 and r['matched_complete']==146,'RAW_REPORT')
    req(r['mastery'] is None and r['numerical_approved'] is False and r['phase_verified'] is False and all(type(r[k]) is int and r[k]==0 for k in ('fit','native','ppo_sgd')),'RAW_AUTHORITY')
    req(all(d[k] is False for k in ('native_provenance_verified','numerical_approved','calibration_authorized','promotion_authorized')) and d['mastery'] is None,'DECISION_AUTHORITY')
    keys={(s,seed,m,side) for s,seeds in SEEDS.items() for seed in seeds for m in range(12) for side in ('LEFT','RIGHT')}
    raw={(q['split'],q['seed'],q['motion'],q['side']):q for q in r['push_pairs']}
    req(len(r['push_pairs'])==len(raw)==192 and set(raw)==keys,'RAW_KEYS')
    records=[];seen=set()
    for b in d['blocks']:
        for side in ('LEFT','RIGHT'):
            key=(*b['key'],side); req(key in keys and key not in seen,'KEY');seen.add(key)
            p=b['branches'][side];off=b['branches']['OFF'];req(p['key']==list(key) and off['key']==[*key[:3],'OFF'],'BRANCH_KEY')
            records.append(dict(key=key,**assess(p['baseline'],p['tail'],off['baseline'],b['comparisons'][side],raw[key],p['outcome'],p['push_count'])))
    req(seen==keys,'INVENTORY')
    req(sum(x['relative_delta'] is not None for x in records)==r['matched_complete'],'MATCH_INVENTORY')
    def counts(rows):
        pc=collections.Counter(str(x['P_legacy'])+'/'+str(x['C_legacy']) for x in rows)
        return dict(n=len(rows),strict=sum(x['strict_tail'] for x in rows),PC=dict(pc),matched=sum(x['relative_delta'] is not None for x in rows),both_relative_improved=sum(x['relative_trend']==['IMPROVED','IMPROVED'] for x in rows),relative_held=sum(x['R']=='HELD' for x in rows),blockers=dict(collections.Counter(k for x in rows for k in x['blockers'])))
    return dict(status='R4B8_DESCRIPTIVE_HELD',total=counts(records),by_motion={str(m):counts([x for x in records if x['key'][2]==m]) for m in range(12)},records=records,mastery=None,numerical_approved=False,calibration_authorized=False,promotion_authorized=False,fit=0,native=0,ppo_sgd=0)


if __name__=='__main__':
    req(len(sys.argv)==4,'USAGE_MTR_ZIP_RAW_REPORT_OUTPUT')
    with zipfile.ZipFile(sys.argv[1]) as z: d=z.read('m470_h4_iarl_v1_scphc_r4_mtr/decision.json')
    with open(sys.argv[2],'rb') as f:r=f.read()
    req(hashlib.sha256(d).hexdigest()==DECISION_SHA and hashlib.sha256(r).hexdigest()==RAW_SHA,'PIN')
    result=replay(json.loads(d),json.loads(r))
    with open(sys.argv[3],'x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
