"""Held integrated physical utility and batched guided discovery.

No standalone launcher. All rollouts must come from the private Native binding.
No sequence result is a single-action Q label.
"""
from hashlib import sha256
import numpy as np
from . import r6b13_qualification as q, r6b13_native as n
from .r6b11_curriculum import cohorts


def maximum_charge(prefix_ticks,anchors,rounds,candidates,intervention):
    """Count actual compact axes; prefix, shape-specific duplicate, all arms.

    For O: 1 duplicate, 249 ON, 250 OFF. For F: duplicate witnesses
    in sizes 1/candidates/3; 2 OFF x250; baseline+search+3 x249.
    A 2/5s metric is computed from the same 250 rows, not another rollout.
    """
    q.require(all(type(v) is int and v>0 for v in
        (prefix_ticks,anchors,rounds,candidates,intervention))
        and anchors<=12 and candidates>=2 and intervention<250,'BUDGET')
    per=1+249+250+(1+candidates+3)+2*250+(1+rounds*candidates+3)*249
    return dict(prefix=2*n.N*prefix_ticks,per_anchor=per,anchors=anchors,
                total=2*n.N*prefix_ticks+anchors*per,runtime_authorized=False)


def evaluate(native,prefix,policy,lane,event,offsets,stream,off_window,metric):
    rows,sides,cap=native.rollout(policy,lane,event,offsets,stream)
    receipts=[]
    for i,offset in enumerate(offsets):
        label=n.strict_label(native.d,prefix,rows,sides,lane,i,event)
        win=n.window(rows,sides,i,event['tick'],label)
        q.require(n.exact(np.stack([x['keys'][i] for x in cap]),off_window['keys'][1:]),'MATCHED_OFF_KEYS')
        result=q.paired_window(off_window['window'],win,metric)
        two=q.paired_window({k:v[:100] if isinstance(v,np.ndarray) else v for k,v in off_window['window'].items()},
                            {k:v[:100] if isinstance(v,np.ndarray) else v for k,v in win.items()},metric,horizon=100)
        # Retain actual causal obs/actions plus compact native physical windows.
        # No privileged actor features or PPO sampling interpretation of shifts.
        receipts.append(dict(offset_sha=q.offset_pin(offset),offset=offset.copy(),result=result,recovery2=two,
            window=win,strict_trace={k:np.asarray([r[k][i] for r in rows]) for k in rows[0]},
            chain_trace={k:np.asarray([r[k][i] for r in sides]) for k in n.chain.FIELDS},
            actor_obs=np.stack([x['pre'][i] for x in cap]),
            raw=np.stack([x['raw'][i] for x in cap]),executed=np.stack([x['action'][i] for x in cap]),
            shifted=np.stack([x['shifted'][i] for x in cap]),keys=np.stack([x['keys'][i] for x in cap]),
            unshifted_logprob=np.stack([x['logprob'][i] for x in cap])))
    return receipts


def off(native,policy,lane,event,zero,stream):
    rows,sides,cap=native.rollout(policy,lane,event,zero[None],stream,off=True)
    return dict(window=n.window(rows,sides,0,event['tick'],'NOT_APPLICABLE'),
        strict_trace={k:np.asarray([r[k][0] for r in rows]) for k in rows[0]},
        chain_trace={k:np.asarray([r[k][0] for r in sides]) for k in n.chain.FIELDS},
        keys=np.stack([x['keys'][0] for x in cap]),executed=np.stack([x['action'][0] for x in cap]))


def run_held(native,metric,*,prefix_ticks,rounds,candidates,elites,intervention,radius,initial_std,
             std_floor,linear_limit,yaw_limit,seed,sink):
    """Actual native driver design, callable only with privately admitted Native.

    Numeric contract and exact outer artifact/receipt admission are still HOLD.
    """
    q.require(type(native) is n.Native and prefix_ticks==608 and 2<=elites<=candidates
              and 0<std_floor<=initial_std<=radius,'DRIVER_CONTRACT')
    expected=maximum_charge(prefix_ticks,12,rounds,candidates,intervention)
    q.require(native.charge.cap==expected['total'],'EXACT_CAP')
    tiers,groups=cohorts()
    o=native.prefix('O',prefix_ticks,131)
    f=native.prefix('F',prefix_ticks,131)
    q.require(o['initial_sha']==f['initial_sha'],'INITIAL_FULLSTATE_PAIR')
    selected=n.select_cells(f['events'],groups,tiers)
    zero=np.zeros((intervention,29),np.float32)
    limits=dict(linear_limit=linear_limit,yaw_limit=yaw_limit)
    def census(x):
        return [dict(lane=l,tier=int(tiers[l]),group=int(groups[l]),assigned_episode=x['assigned'].get(l),
                     event={k:x['events'][l][k] for k in ('tick','episode','motion','direction','phase','dose')}
                     if l in x['events'] else None) for l in range(n.N)]
    for policy,prefix in (('O',o),('F',f)):
        sink.write('prefix_'+policy,dict(trace=prefix['trace'],chain=prefix['chain'],delta=prefix['delta'],
            census=census(prefix),initial_sha=prefix['initial_sha']))
    report=[]
    def finish(entry,before):
        entry.update(charged=native.charge.used-before,duplicates=native.duplicates.copy())
        sink.write('cell_%d_%d'%(entry['group'],entry['motion']),entry)
        report.append(dict(group=entry['group'],motion=entry['motion'],lane=entry['lane'],status=entry['status']))
        native.duplicates.clear();native.release_compact()
    for (group,motion),lane in selected.items():
        entry=dict(group=group,motion=motion,tier=(group+motion)%3-1,lane=lane)
        before=native.charge.used
        if lane is None:
            entry['status']='MISSING_EVENT';finish(entry,before);continue
        fe=f['events'][lane];oe=o['events'].get(lane)
        entry['f_stratum']={k:fe[k] for k in ('tick','episode','motion','direction','phase','dose')}
        entry['f_fullstate']={k:n.tree_digest(native.jax,fe[k]) for k in ('pre','post')}
        entry['f_event_key']=fe['key'].copy()
        entry['f_event_action']=fe['action'].copy()
        if oe is not None:
            entry['o_stratum']={k:oe[k] for k in entry['f_stratum']}
            entry['o_fullstate']={k:n.tree_digest(native.jax,oe[k]) for k in ('pre','post')}
            entry['o_event_key']=oe['key'].copy()
            entry['o_event_action']=oe['action'].copy()
            entry['matched_event_stratum']=entry['o_stratum']==entry['f_stratum']
            native.duplicate_event('O',lane,oe,1)
            oo=off(native,'O',lane,oe,zero,132)
            entry['original']=evaluate(native,o,'O',lane,oe,zero[None],132,oo,metric)[0]
            entry['original_off']=oo
        else:entry['matched_event_stratum']=False
        # Both policies' denominator remains in the report, no substitution.
        # A first unsafe/changed/terminal event cannot become positive credit.
        native.duplicate_event('F',lane,fe,1)
        fo=off(native,'F',lane,fe,zero,132)
        base=evaluate(native,f,'F',lane,fe,zero[None],132,fo,metric)[0]
        entry.update(feasible=base,feasible_off=fo,discovery=[],confirmation=None)
        if any(bool(fe['row'][k][0]) for k in set(q.BAD+q.BREAK)):
            entry['status']='EVENT_UNSAFE_OR_CENSORED';finish(entry,before);continue
        if base['result']['comparable'] is not True:
            entry['status']='BASE_CENSORED';finish(entry,before);continue
        native.duplicate_event('F',lane,fe,candidates)
        mean=zero.copy();std=np.full_like(mean,initial_std)
        winner=None;winner_offset=None
        for r in range(rounds):
            offsets=q.offsets(seed+lane*rounds+r,mean,std,count=candidates,radius=radius)
            batch=evaluate(native,f,'F',lane,fe,offsets,132,fo,metric)
            entry['discovery'].append(batch)
            for i,c in enumerate(batch):
                if q.strict_improvement(base['result'],c['result'],**limits) and (
                    winner is None or q.strict_improvement(winner['result'],c['result'],**limits)):
                    winner=c;winner_offset=offsets[i].copy()
            elite=q.update_elites(offsets,[c['result'] for c in batch],elites=elites,
                                  radius=radius,std_floor=std_floor,**limits)
            if elite is None:break
            mean,std=elite['mean'],elite['std']
        if winner is None:entry['status']='NO_SAFE_WINNER_HOLD';finish(entry,before);continue
        native.duplicate_event('F',lane,fe,3)
        fc=off(native,'F',lane,fe,zero,133)
        arms=evaluate(native,f,'F',lane,fe,
              np.stack((zero,winner_offset,q.first_action_only(winner_offset))),133,fc,metric)
        stamp=n.tree_digest(native.jax,fe['post'])
        def identity(receipt,stream):
            return dict(receipt,anchor_sha=stamp,
                key_sha=sha256(np.asarray(native.keys(fe['tick']+1,(lane,),stream)).tobytes()).hexdigest())
        confirm=q.confirmation(identity(base,132),identity(winner,132),
                    *(identity(c,133) for c in arms),winner_offset,**limits)
        entry.update(status='DIAGNOSTIC_ONLY',confirmation=confirm,confirmation_off=fc,
                     confirmation_arms=arms,winner_offset=winner_offset)
        finish(entry,before)
    native.frozen()
    return dict(initial_sha=o['initial_sha'],dr_sha=native.modelstamp,typed_parent_sha=native.parentstamp,
                off_projection_sha=native.off_sha,rows=report,original_first_events=len(o['events']),feasible_first_events=len(f['events']),
                original_assigned=len(o['assigned']),feasible_assigned=len(f['assigned']),
                actual_transitions=native.charge.used,planned_max=expected,
                **q.DENIALS)


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_EXACT_NUMERIC_RUNTIME_ADMISSION_HOLD')
