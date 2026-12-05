"""Offline strict evidence replay of R6B13, not a simulator or learning gate."""
import re
from hashlib import sha256
import numpy as np
from . import r6b13_native as n,r6b13_qualification as q
from . import r6b13_integrated as i,r6b13_artifacts as a
from .r6b11_curriculum import cohorts
require=q.require

def pin(x):return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None

def prefix_replay(x,d,policy):
    from .r6b10_native import readers
    require(set(x)=={'trace','chain','delta','census','initial_sha'} and pin(x['initial_sha']),'PREFIX_SCHEMA')
    tr=x['trace'];readers(608)[0](tr);n.chain.identities(tr,x['chain'])
    delta=x['delta']
    require(delta.shape==(608,128,2) and delta.dtype==np.float32 and np.isfinite(delta).all(),'PREFIX_DELTA')
    actual=np.any(delta!=0,axis=-1)
    require(not np.any(actual&~tr['event']) and (policy=='O' or not tr['ctrl'].any()),'PREFIX_ACTUAL')
    tiers,groups=cohorts();events={};census=[]
    for l in range(128):
        assigned=np.flatnonzero(tr['assigned'][:,l])
        ep=int(tr['episode'][assigned[0],l]) if len(assigned) else None
        reached=np.flatnonzero(actual[:,l]&(tr['episode'][:,l]==ep)) if ep is not None else []
        e=None
        if len(reached):
            t=int(reached[0])
            e=dict(tick=t,episode=ep,motion=int(tr['motion'][t,l]),direction=int(tr['direction'][t,l]),
                   phase=int(tr['phase'][t,l]),dose=float(tr['dose'][t,l]))
            events[l]=e
        census.append(dict(lane=l,tier=int(tiers[l]),group=int(groups[l]),assigned_episode=ep,event=e))
    require(census==x['census'],'PREFIX_CENSUS')
    return events

def off_replay(x,prefix,event,lane,d,event_key,event_action):
    require(set(x)=={'window','strict_trace','chain_trace','keys','executed'},'OFF_SCHEMA')
    w=x['window'];tr=x['strict_trace'];carry=x['chain_trace'];t=event['tick']
    require(set(tr)==set(d.TRACE_FIELDS) and set(carry)==set(n.chain.FIELDS)
            and all(v.shape==(250,) for v in list(tr.values())+list(carry.values()))
            and w['lc_label']=='NOT_APPLICABLE' and not np.any(w['delta'])
            and np.array_equal(w['tick'],np.arange(t,t+250,dtype=np.int32))
            and all(n.exact(w[k],tr['event' if k=='scheduled' else k]) for k in set(q.BAD+q.BREAK+('episode','scheduled'))),'OFF_TRACE')
    rows=[{k:v[j:j+1] for k,v in tr.items()} for j in range(250)]
    sides=[{k:v[j:j+1] for k,v in carry.items()} for j in range(250)]
    # Verify unchanged primary chronology and LC carry; sham LC label is never exported.
    n.strict_label(d,prefix,rows,sides,lane,0,event)
    require(x['keys'].shape==(250,2) and x['keys'].dtype==np.uint32
            and x['executed'].shape==(250,29) and x['executed'].dtype==np.float32
            and n.exact(x['keys'][:1],event_key) and n.exact(x['executed'][:1],event_action)
            and np.all(np.abs(x['executed'])<=1),'OFF_PAIR_ACTION_KEYS')

def arm(x,prefix,off,metric,d,lane,event,offset,policy):
    require(set(x)=={'offset_sha','offset','result','recovery2','window','strict_trace','chain_trace',
                     'actor_obs','raw','executed','shifted','keys','unshifted_logprob'},'ARM_SCHEMA')
    require(n.exact(x['offset'],offset) and x['offset_sha']==q.offset_pin(offset),'OFFSET_REPLAY')
    t=event['tick'];w=x['window'];tr=x['strict_trace'];carry=x['chain_trace']
    require(set(tr)==set(d.TRACE_FIELDS) and set(carry)==set(n.chain.FIELDS),'TRACE_FIELDS')
    require(all(v.shape==(250,) for v in list(tr.values())+list(carry.values()))
            and all(n.exact(v[:1],prefix['trace'][k][t:t+1,lane]) for k,v in tr.items())
            and all(n.exact(v[:1],prefix['chain'][k][t:t+1,lane]) for k,v in carry.items())
            and n.exact(w['delta'][:1],prefix['delta'][t:t+1,lane]),'EVENT_REPLAY')
    rows=[{k:v[j:j+1] for k,v in tr.items()} for j in range(250)]
    sides=[{k:v[j:j+1] for k,v in carry.items()} for j in range(250)]
    label=n.strict_label(d,prefix,rows,sides,lane,0,event)
    require(w['lc_label']==label and np.array_equal(w['tick'],np.arange(t,t+250,dtype=np.int32))
            and all(n.exact(w[k],tr['event' if k=='scheduled' else k]) for k in set(q.BAD+q.BREAK+('episode','scheduled'))),'WINDOW_TRACE')
    for k,width in (('actor_obs',103),('raw',29),('executed',29),('shifted',29),('keys',2),('unshifted_logprob',None)):
        v=x[k];shape=(249,) if width is None else (249,width)
        require(v.shape==shape and v.dtype==(np.uint32 if k=='keys' else np.float32) and np.isfinite(v).all(),'ACTION_FIELD')
    pad=np.zeros_like(x['raw']);pad[:len(offset)]=offset
    require(n.exact(x['shifted'],np.where(pad==0,x['raw'],x['raw']+pad)) and np.all(np.abs(x['executed'])<=1)
            and (policy=='O' or not tr['ctrl'].any()),'ACTION_SHIFT')
    require(n.exact(x['keys'],off['keys'][1:]),'OFF_MATCHED_KEYS')
    result=q.paired_window(off['window'],w,metric)
    cut=lambda y:{k:v[:100] if isinstance(v,np.ndarray) else v for k,v in y.items()}
    two=q.paired_window(cut(off['window']),cut(w),metric,horizon=100)
    require(result==x['result'] and two==x['recovery2'],'METRIC_REPLAY')
    return result

def material_gain(base,candidate,limits,decision):
    """Prospective diagnostic screening only, not a frozen scientific gate."""
    if not q.strict_improvement(base,candidate,**limits):return False
    if candidate['linear_rms']>base['linear_rms']+decision['linear_noninferiority'] or candidate['yaw_rms']>base['yaw_rms']+decision['yaw_noninferiority']:return False
    if q.utility_key(base,**limits) is None:return True
    bt,ct=(round(x['recovery_s']/.02) for x in (base,candidate))
    return bool((bt-ct>=decision['min_recovery_gain_ticks']
                 and candidate['error']<=base['error']*(1+decision['relative_error_noninferiority']))
                or (ct<=bt and base['error']>0
                    and candidate['error']<=base['error']*(1-decision['min_relative_error_gain'])))

def transport_summary(original,feasible,decision):
    if original is None or not original['comparable'] or not feasible['comparable']:
        return dict(comparable=False,original_recovered=None,feasible_recovered=None,noninferior=None)
    o,f=original,feasible
    ok=None
    if o['physical_recovered']:
        ok=bool(f['physical_recovered'] and f['stable_tail']
            and (not o['strict_safe'] or f['strict_safe'])
            and f['linear_rms']<=o['linear_rms']+decision['linear_noninferiority']
            and f['yaw_rms']<=o['yaw_rms']+decision['yaw_noninferiority']
            and round(f['recovery_s']/.02)-round(o['recovery_s']/.02)<=decision['max_transport_delay_ticks'])
    return dict(comparable=True,original_recovered=o['physical_recovered'],feasible_recovered=f['physical_recovered'],
        noninferior=ok,original_strict_safe=o['strict_safe'],feasible_strict_safe=f['strict_safe'],
        linear_delta=f['linear_rms']-o['linear_rms'],yaw_delta=f['yaw_rms']-o['yaw_rms'],
        original_lc=o['lc_label'],feasible_lc=f['lc_label'])

def replay(sink,journal_pin,config,decision,metric):
    from . import r6b4_diagnostic as d
    require(set(sink.pins)==a.NAMES,'ARTIFACT_SET')
    o,f=sink.read('prefix_O'),sink.read('prefix_F')
    oe,fe=prefix_replay(o,d,'O'),prefix_replay(f,d,'F')
    require(o['initial_sha']==f['initial_sha'],'INITIAL_PAIR')
    tiers,groups=cohorts();selected=n.select_cells(fe,groups,tiers)
    rounds,candidates,elites,intervention=(config[k] for k in ('rounds','candidates','elites','intervention'))
    limits={k:config[k] for k in ('linear_limit','yaw_limit')}
    zero=np.zeros((intervention,29),np.float32)
    expected=i.maximum_charge(608,12,rounds,candidates,intervention)
    calls,used=a.read_journal(sink.out/'charge.jsonl',journal_pin,expected['total'])
    pos=0;charged=0
    def dispatches(policy,indices,ticks,off=False):
        nonlocal pos,charged
        for t in ticks:
            require(pos<len(calls),'MISSING_DISPATCH')
            v=calls[pos];pos+=1;charged+=len(indices)
            require(v==dict(call=pos-1,policy=policy,indices=list(indices),tick=t,off=off,used=charged),'DISPATCH_REPLAY')
    for policy in ('O','F'):dispatches(policy,range(128),range(608))
    summaries=[]
    for (g,m),lane in selected.items():
        e=sink.read('cell_%d_%d'%(g,m));before=charged
        transport=None;sequence_material=False;first_material=False;original_result=None;feasible_result=None
        require((e['group'],e['motion'],e['tier'],e['lane'])==(g,m,(g+m)%3-1,lane),'CELL_SELECTION')
        duplicate_specs=[]
        def duplicate(policy,event,count):
            dispatches(policy,[lane]*count,[event['tick']])
            duplicate_specs.append((policy,event,count))
        def off_calls(policy,event):
            dispatches(policy,[lane],range(event['tick'],event['tick']+250),True)
        def on_calls(policy,event,count):
            dispatches(policy,[lane]*count,range(event['tick']+1,event['tick']+250))
        if lane is None:
            require(e['status']=='MISSING_EVENT' and e['charged']==0 and e['duplicates']==[]
                    and set(e)=={'group','motion','tier','lane','status','charged','duplicates'},'MISSING_CELL')
        else:
            event=fe[lane];original=oe.get(lane)
            require(e['f_stratum']==event and e['matched_event_stratum']==(original==event),'STRATUM')
            if original is not None:
                require(e['o_stratum']==original,'O_STRATUM')
                duplicate('O',original,1);off_calls('O',original);on_calls('O',original,1)
                off_replay(e['original_off'],o,original,lane,d,e['o_event_key'],e['o_event_action'])
                original_result=arm(e['original'],o,e['original_off'],metric,d,lane,original,zero,'O')
            else:require('original' not in e,'MISSING_ORIGINAL')
            duplicate('F',event,1);off_calls('F',event);on_calls('F',event,1)
            off_replay(e['feasible_off'],f,event,lane,d,e['f_event_key'],e['f_event_action'])
            base=arm(e['feasible'],f,e['feasible_off'],metric,d,lane,event,zero,'F')
            feasible_result=base
            transport=transport_summary(original_result,base,decision) if original==event else dict(comparable=False,noninferior=None)
            bad=any(bool(f['trace'][k][event['tick'],lane]) for k in set(q.BAD+q.BREAK))
            winner=None;win_offset=None
            if bad or base['comparable'] is not True:
                status='EVENT_UNSAFE_OR_CENSORED' if bad else 'BASE_CENSORED'
                require(not e['discovery'] and e['confirmation'] is None,'INELIGIBLE_SEARCH')
            else:
                duplicate('F',event,candidates)
                mean=zero.copy();std=np.full_like(mean,config['initial_std'])
                batches=e['discovery']
                require(1<=len(batches)<=rounds,'ROUND_COUNT')
                for j,batch in enumerate(batches):
                    offsets=q.offsets(config['seed']+lane*rounds+j,mean,std,count=candidates,radius=config['radius'])
                    require(len(batch)==candidates,'CANDIDATE_COUNT')
                    on_calls('F',event,candidates)
                    results=[]
                    for idx,x in enumerate(batch):
                        v=arm(x,f,e['feasible_off'],metric,d,lane,event,offsets[idx],'F')
                        require(n.exact(x['keys'],e['feasible']['keys']),'DISCOVERY_KEYS')
                        results.append(v)
                        if q.strict_improvement(base,v,**limits) and (winner is None or q.strict_improvement(winner['result'],v,**limits)):
                            winner=x;win_offset=offsets[idx].copy()
                    elite=q.update_elites(offsets,results,elites=elites,radius=config['radius'],std_floor=config['std_floor'],**limits)
                    if elite is None:
                        require(j==len(batches)-1,'EXTRA_ROUND');break
                    require(j+1<len(batches) or j+1==rounds,'MISSING_ROUND')
                    mean,std=elite['mean'],elite['std']
                if winner is None:
                    status='NO_SAFE_WINNER_HOLD';require(e['confirmation'] is None,'NO_WINNER')
                else:
                    status='DIAGNOSTIC_ONLY'
                    require(n.exact(e['winner_offset'],win_offset),'WINNER_OFFSET')
                    duplicate('F',event,3);off_calls('F',event);on_calls('F',event,3)
                    off_replay(e['confirmation_off'],f,event,lane,d,e['f_event_key'],e['f_event_action'])
                    arms=e['confirmation_arms'];require(len(arms)==3,'CONFIRM_ARMS')
                    for x,off in zip(arms,(zero,win_offset,q.first_action_only(win_offset))):
                        arm(x,f,e['confirmation_off'],metric,d,lane,event,off,'F')
                        require(n.exact(x['keys'],arms[0]['keys']),'CONFIRM_KEYS')
                    require(not n.exact(arms[0]['keys'],e['feasible']['keys']),'INDEPENDENT_KEYS')
                    stamp=e['f_fullstate']['post']
                    def identity(x):
                        return dict(x,anchor_sha=stamp,key_sha=sha256(x['keys'][0].tobytes()).hexdigest())
                    confirmed=q.confirmation(identity(e['feasible']),identity(winner),
                        *(identity(x) for x in arms),win_offset,**limits)
                    require(e['confirmation']==confirmed,'CONFIRM_REPLAY')
                    sequence_material=bool(confirmed['sequence_improved'] and material_gain(arms[0]['result'],arms[1]['result'],limits,decision))
                    first_material=bool(sequence_material and confirmed['first_action_improved'] and material_gain(arms[0]['result'],arms[2]['result'],limits,decision))
            require(e['status']==status and e['charged']==charged-before,'CELL_CHARGE')
            require(len(e['duplicates'])==len(duplicate_specs),'DUPLICATE_COUNT')
            for w,(policy,ev,count) in zip(e['duplicates'],duplicate_specs):
                st=e[policy.lower()+'_fullstate']
                require(w==dict(policy=policy,lane=lane,count=count,tick=ev['tick'],
                    pre_sha=st['pre'],post_sha=st['post'],duplicate_sha=st['post'])
                    and all(pin(st[k]) for k in ('pre','post')),'DUPLICATE_WITNESS')
        summaries.append(dict(group=g,motion=m,lane=lane,status=e['status'],tier=(g+m)%3-1,
            transport=transport,original=original_result,feasible=feasible_result,
            sequence_material=sequence_material,first_action_material=first_material))
    require(pos==len(calls) and charged==used<=expected['total'],'TOTAL_REPLAY')
    winners=[x for x in summaries if x['first_action_material']]
    group_counts={str(g):sum(x['group']==g for x in winners) for g in range(2)}
    tier_counts={str(t):sum(x['tier']==t for x in winners) for t in (-1,0,1)}
    support=(len(winners)>=decision['min_material_cells_total'] and min(group_counts.values())>=decision['min_material_cells_per_group']
             and min(tier_counts.values())>=decision['min_material_cells_per_tier'])
    return dict(rows=summaries,material_first_action_cells=len(winners),material_group_counts=group_counts,
        material_tier_counts=tier_counts,diagnostic_support_floor=bool(support),
        actual_transitions=used,planned_max=expected,initial_sha=o['initial_sha'],
        original_first_events=len(oe),feasible_first_events=len(fe),
        original_assigned=sum(x['assigned_episode'] is not None for x in o['census']),
        feasible_assigned=sum(x['assigned_episode'] is not None for x in f['census']),
        **q.DENIALS)
