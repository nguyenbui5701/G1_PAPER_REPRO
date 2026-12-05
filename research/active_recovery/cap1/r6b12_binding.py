"""Held event-chain identity and diagnostic causal examples; no fit or runtime."""
import numpy as np

CARRY = ('active', 'opens', 'age', 'event_kind', 'event_age')
FIELDS = tuple('chain_'+side+'_'+k for side in ('pre','post') for k in CARRY)
FIELDS += ('chain_open_reason','chain_before_active','chain_row_age','chain_step_trace',
           'chain_risk_pre','chain_risk_post')
INTS = FIELDS[:-2]
UNSAFE = ('joint','ctrl','force','foot','terminal')
BREAK = ('boundary','event','changed','timeout','truncation')


def require(ok, name):
    if not bool(ok):
        raise ValueError('R6B12_'+name)


def project_tick_source(source):
    """Extend the already replay-checked row projection, not the strict trace.

    Return source text only. No construction or execution; a distinct future
    admission must pin the exact producer and projected hash.
    """
    anchor = '    return result,dict(live_ctrl_rows=int(jp.sum(live)),terminal_ctrl_unobserved=int(jp.sum(~live)),\n'
    insert = '''    for _k in ('active','opens','age','event_kind','event_age'):
        raw['chain_pre_'+_k]=old[_k]
        raw['chain_post_'+_k]=nxt[_k]
    for _k in ('open_reason','before_active','row_age','step_trace','risk_pre','risk_post'):
        raw['chain_'+_k]=out[_k]
'''
    require(source.count(anchor)==1 and insert not in source, 'PROJECTION_ANCHOR')
    projected = source.replace(anchor, insert+anchor, 1)
    require(projected.replace(insert,'',1)==source,'PROJECTION_REVERSE')
    compile(projected,'<held event-chain row>','exec')
    return projected


def identities(trace, side):
    """Replay actual LC carry chronology; no inferred opening from eligibility."""
    shape=trace['episode'].shape
    require(len(shape)==2 and min(shape)>0 and set(side)==set(FIELDS),'SCHEMA')
    for k in FIELDS:
        v=side[k]
        require(v.shape==shape and v.dtype==(np.int32 if k in INTS else np.float32)
                and np.isfinite(v).all(),'FIELD_'+k)
    p={k:side['chain_pre_'+k] for k in CARRY}
    n={k:side['chain_post_'+k] for k in CARRY}
    for k in CARRY:
        require(np.array_equal(p[k][1:],n[k][:-1]),'CARRY_CONTINUITY_'+k)
    for c in (p,n):
        require(np.isin(c['active'],(0,1)).all() and (c['opens']>=0).all()
                and (c['age']>=0).all() and np.isin(c['event_kind'],(0,1,2)).all()
                and ((c['event_age']>=0)&(c['event_age']<=100)).all()
                and np.all((c['event_kind']!=0)|(c['event_age']==0))
                and np.all((c['active']==1)| (c['age']==0))
                and np.all((c['active']==0)|(c['opens']>0)),'CARRY_RANGE')
    o=side['chain_open_reason']; close=trace['close_reason']; b=trace['boundary']
    opened=o>0; closed=close>0; active=p['active']==1
    require(np.isin(o,(0,1,2,3,4)).all() and np.isin(close,np.arange(9)).all()
            and np.array_equal(side['chain_before_active'],p['active'])
            and not np.any(opened&(active|b|closed)) and not np.any(closed&~active)
            and not np.any(b&active&~closed),'LIFECYCLE')
    keep=active&~closed&~b
    require(np.array_equal(n['active'],(opened|keep).astype(np.int32))
            and np.array_equal(n['opens'],np.where(b,0,p['opens']+opened))
            and np.array_equal(n['age'],np.where(keep,p['age']+1,0)),'NEXT_CARRY')
    eligible=trace['eligible']
    require(not np.any(eligible&(~active|b|trace['event']))
            and np.all(~eligible|(side['chain_row_age']==p['age']+1))
            and np.array_equal((trace['attain']&4)!=0,close==7)
            and not np.any((close==7)&~eligible),'ELIGIBILITY')
    # Nonzero passive event witness must point to the actual most recent event,
    # never an earlier episode or a later event. Zero is absence, not a label.
    for l in range(shape[1]):
        last=-1; ep=None
        for t in range(shape[0]):
            if b[t,l] or trace['episode'][t,l]!=ep:
                last=-1; ep=trace['episode'][t,l]
            if trace['event'][t,l]:last=t
            if n['event_kind'][t,l]:
                require(last>=0 and n['event_age'][t,l]==t-last and
                        n['event_kind'][t,l]==(2 if trace['repeat'][last,l] else 1), 'EVENT_WITNESS')
    # IDs are only unique within the named lane and physical episode.
    return dict(pre=np.where(active,p['opens'],0), post=np.where(n['active']==1,n['opens'],0))


def bind(trace, side, rows):
    """One prospectively selected chain per reported first event; no replacement.

    Identity is temporal association only, never proof that a push caused it.
    Old labels and outcomes remain authoritative and unchanged.
    """
    ids=identities(trace,side); T,L=trace['episode'].shape
    require(len({r['lane'] for r in rows})==len(rows),'DUPLICATE_LANE')
    out=[]
    for r in rows:
        l,t=r['lane'],r['event']; ep=r['episode']; motion=r['motion']
        require(0<=l<L and -1<=t<T,'INDEX')
        if t<0:continue
        require(trace['event'][t,l] and trace['episode'][t,l]==ep,'EVENT_ID')
        chain=int(ids['pre'][t,l]); origin='PREEXISTING' if chain else 'NONE'
        chosen=t if chain else -1; anchor=-1; close=-1; completion=False
        for u in range(t,min(t+101,T)):
            if (trace['episode'][u,l]!=ep or (u>t and trace['boundary'][u,l])
                or trace['motion'][u,l]!=motion or trace['actor_motion'][u,l]!=motion
                or any(trace[k][u,l] for k in UNSAFE+('changed','timeout','truncation'))
                or (u>t and trace['event'][u,l])):break
            if not chain and side['chain_open_reason'][u,l]:
                chain=int(ids['post'][u,l]); chosen=u
                origin='AT_EVENT' if u==t else 'AFTER_EVENT'
            if chain and ids['pre'][u,l]==chain:
                if u>t and trace['eligible'][u,l] and anchor<0 and u-t<=60 and not trace['close_reason'][u,l]:
                    anchor=u+1
                if trace['close_reason'][u,l]:
                    close=u; completion=bool(trace['attain'][u,l]&4);break
        # A future invalid endpoint never moves the prospective anchor.
        valid=False
        if 0<=anchor<min(t+101,T):
            valid=bool(trace['episode'][anchor,l]==ep and ids['pre'][anchor,l]==chain
                and trace['motion'][anchor,l]==motion and trace['actor_motion'][anchor,l]==motion
                and not any(trace[k][anchor,l] for k in UNSAFE+BREAK)
                and np.array_equal(trace['pre'][anchor,l,9:12],trace['post'][anchor,l,9:12]))
        window='CENSORED'
        for u in range(t,min(t+101,T)):
            if trace['episode'][u,l]!=ep or (u>t and trace['boundary'][u,l]):break
            if any(trace[k][u,l] for k in UNSAFE):window='UNSAFE';break
            if (trace['motion'][u,l]!=motion or trace['actor_motion'][u,l]!=motion
                or any(trace[k][u,l] for k in ('changed','timeout','truncation'))
                or (u>t and trace['event'][u,l])):break
            if u==t+100:window='SAFE_WINDOW'
        require(window==r['window'],'WINDOW_REPLAY')
        label=r['label']
        # Only original strict known outcomes at the exact original anchor may
        # be exported as diagnostic supervised targets. No promotion of UNKNOWN.
        known=bool(valid and anchor==r['anchor'] and r['window']=='SAFE_WINDOW'
                   and label in ('SAFE_SUCCESS','INCOMPLETE') and
                   (completion==(label=='SAFE_SUCCESS')))
        out.append(dict(lane=l,episode=ep,event=t,chain=chain,origin=origin,selected_at=chosen,
            anchor=anchor,endpoint_valid=valid,close=close,completion=completion,
            original_label=label,diagnostic_target_known=known,
            diagnostic_target=int(label=='SAFE_SUCCESS') if known else None,
            causal_effect_verified=False,learning_credit_authorized=False))
    return out


def examples(trace, bound):
    """Pre-action observable input + executed action, separate masked target.

    Does not expose future carry, labels or privileged risk as actor features.
    These are diagnostic rows, not PPO experience or authorized fit inputs.
    """
    result=[]
    for r in bound:
        if not r['endpoint_valid']:continue
        t,l=r['anchor'],r['lane']
        o=trace['pre'][t,l]; a=trace['action'][t,l]; n=trace['post'][t,l]
        require(o.shape==n.shape==(103,) and a.shape==(29,) and
                all(v.dtype==np.float32 and np.isfinite(v).all() for v in (o,a,n))
                and np.all(np.abs(a)<=1),'EXAMPLE')
        result.append(dict(lane=l,episode=r['episode'],tick=t,obs=o.copy(),action=a.copy(),
            next_obs=n.copy(),target=r['diagnostic_target'],target_known=r['diagnostic_target_known'],
            fit_authorized=False,ppo_replay_authorized=False))
    return result


def runtime(*args, **kwargs):
    raise RuntimeError('R6B12_NATIVE_FIT_PPO_HOLD')


def pack_sidecar(raw_rows):
    """Capture only the compact additional fields from checked row projections."""
    require(len(raw_rows)>0,'EMPTY_CAPTURE')
    side={k:np.stack([r[k] for r in raw_rows]) for k in FIELDS}
    return side


def integrated_replay(arrays, strict_replay):
    """Call the frozen strict capture replay before the supplemental association.

    Caller must pin the strict reader, exact producer, source and artifact SHA.
    Missing sidecar is HOLD, never inferred from historical eligibility alone.
    """
    require(set(FIELDS)<=set(arrays),'MISSING_CHAIN_WITNESS')
    trace={k:v for k,v in arrays.items() if k not in FIELDS}
    side={k:arrays[k] for k in FIELDS}
    original=strict_replay(trace)
    require('rows' in original and 'event_chain_association' not in original,'STRICT_READER')
    bound=bind(trace,side,original['rows'])
    return dict(original,event_chain_association=bound,event_chain_learning_authorized=False)
