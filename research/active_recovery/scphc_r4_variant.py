"""Held mixed hard-episode reader; no native extraction or numerical authority."""
import math
try:
    from . import scphc_r4a as a, scphc_r4b73 as b, scphc_r4c as c
    from . import scphc_r3_held as r, hard30_extended as ext
except ImportError:
    import scphc_r4a as a
    import scphc_r4b73 as b
    import scphc_r4c as c
    import scphc_r3_held as r
    import hard30_extended as ext


def require(ok, reason):
    if not ok:
        raise ValueError('R4_VARIANT_'+reason)


def same_command(value, expected):
    return (isinstance(value,(tuple,list)) and len(value)==3 and
            all(type(v) in (int,float) for v in value) and tuple(value)==expected)


def cohort_quota_preview(rows):
    """Alternative unapproved cap per parity; same draw threshold and fraction."""
    rows=list(rows)
    old=b.replay_boundaries(rows)
    parts=[b.replay_boundaries([w for w in rows if w['lane']%2==i]) for i in (0,1)]
    for key,(n,_) in old['counters'].items():
        ns,vs=zip(*(p['counters'].get(key,(0,0)) for p in parts))
        require(sum(ns)==n and all(v<=k//8 for k,v in zip(ns,vs)) and sum(vs)<=n//8,'QUOTA')
    return dict(status='COHORT_QUOTA_PREVIEW_HELD',original_proposal=old,parity_proposal=parts,
                selected_allocation=None,numerical_approved=False,production_authorized=False)


def mixed_epoch(np, epoch, boundaries, chunks, original_witness, active, tails, *, lanes=8192):
    """Replay supplied prefix of hard boundaries and one epoch's event ledgers.

    All-hard and original witnesses use R3-shaped arrays, not exposure PASS.
    Events carry latched episode, variant and command (not post-refresh command).
    Assignment also carries first_due, gaps and initial_direction; expose carries
    direction, magnitude and legacy_magnitude. These are supplied witnesses, not
    reconstructed native RNG. Tails use R4C schema, keyed by close tick/lane.
    """
    require(type(epoch) is int and 1<=epoch<=6 and len(chunks)==len(original_witness)==4,'EPOCH')
    require(set(active)==set(a.CELLS) and all(type(v) is int and 0<=v<5 for v in active.values()),'ACTIVE')
    boundaries=list(boundaries)
    require(type(lanes) is int and 0<lanes<=8192 and all(w['epoch']<=epoch and 0<=w['lane']<lanes for w in boundaries),'PREFIX')
    replay=b.replay_boundaries(boundaries)
    expected={(w['tick'],w['lane']):(w,q) for w,q in zip(boundaries,replay['records']) if w['epoch']==epoch}
    require(all(w['active']==active[w['profile'],w['motion']] for w,q in expected.values()),'ACTIVE_BIND')
    all_ledger=a.replay_epoch(np,chunks,lanes=lanes)
    pending={}; last_close={}; used=set(); original_tails={}; variant_tails={}; original=[]; variants=[]
    dose_counts={'original_events':0,'variant_events':0,'original_legacy_events':0}
    labels={a.SAFE:'safe',a.UNSAFE:'live_unsafe',a.OTHER:'live_other'}
    for ch,ow in zip(chunks,original_witness):
        require(type(ow['index']) is int and ow['index']==ch['index'],'CHUNK')
        groups=[[],[]]
        for e in ch['records']:
            tick,lane,kind=e['tick'],e['lane'],e['kind']
            if kind=='assign':
                k=(tick,lane)
                require(k in expected and k not in used and lane not in pending and last_close.get(lane,-1)<tick,'BOUNDARY')
                w,q=expected[k]; used.add(k)
                require(type(e['episode']) is int and e['episode']==w['episode'] and
                        (e['profile'],e['motion'],e['level'])==q['anchor'] and e['remaining']==w['remaining'] and e['variant']==q['variant'],'ASSIGN_BIND')
                p,m,level=q['anchor']; name=q['variant']; cmd=tuple(map(r.f32,ext.COMMANDS[m])) if name is None else b.bridge_descriptor(p,m,level,name)['command']
                due,gaps,direction=e['first_due'],e['gaps'],e['initial_direction']
                require(type(due) is int and 240<=due<=300 and len(gaps)==(2 if p==4 else 1) and
                        all(type(g) is int and 15<=g<=30 for g in gaps) and type(direction) is int and direction in (2,3),'SCHEDULE')
                pending[lane]=dict(assigned=tick,episode=e['episode'],remaining=e['remaining'],variant=name,cmd=cmd,
                                   profile=p,level=level,due=due,gaps=tuple(gaps),direction=direction,last=-1,n=0)
            require(lane in pending,'LIFECYCLE')
            s=pending[lane]; name=s['variant']; cmd=s['cmd']
            require(type(e['episode']) is int and e['episode']==s['episode'] and e['variant']==name and
                    same_command(e['command'],cmd) and 0<=tick-s['assigned']<s['remaining'],'LATCH_OR_HORIZON')
            require(tick<=deadline(s),'OVERDUE_EVENT')
            groups[int(name is not None)].append(e)
            if kind=='expose':
                n=s['n']; due=s['assigned']+s['due'] if n==0 else s['last']+s['gaps'][n-1]
                direction=e['direction']; mag=e['magnitude']; legacy=e['legacy_magnitude']
                require(due<=tick<=due+8 and type(direction) is int and 0<=direction<6 and
                        (direction==s['direction'] or (n>0 and s['profile']==4)),'EVENT_SCHEDULE')
                require(all(type(v) in (int,float) and math.isfinite(v) and r.f32(v)==v for v in (mag,legacy)) and
                        r.f32(.45 if e['ordinal']==1 else .35)<=legacy<r.f32(.60) and
                        mag==r.dose(s['level'],e['ordinal'],legacy),'DOSE')
                old=r.f32(.45 if e['ordinal']==1 else .35)<=mag<r.f32(.60)
                require(name is None or not old,'VARIANT_LEGACY')
                dose_counts['original_events' if name is None else 'variant_events']+=1
                dose_counts['original_legacy_events']+=int(name is None and old)
                s['last']=tick; s['n']+=1
            elif kind=='close':
                if e['outcome'] in labels:
                    k=(tick,lane)
                    require(k in tails and k not in original_tails and k not in variant_tails,'TAIL_INVENTORY')
                    ws=tails[k]
                    require(len(ws)==100,'TAIL_LENGTH')
                    for age,x in enumerate(ws,1):
                        require(set(x)=={'tick','lane','assigned','command','row'} and all(type(x[z]) is int for z in ('tick','lane','assigned')) and
                                x['tick']==tick-100+age and x['lane']==lane and x['assigned']==s['assigned'] and same_command(x['command'],cmd),'TAIL_IDENTITY')
                    require(r.classify_tail([x['row'] for x in ws])==labels[e['outcome']],'TAIL_OUTCOME')
                    (original_tails if name is None else variant_tails)[k]=ws
                pending.pop(lane); last_close[lane]=tick
        check_pending(pending,sum(a.CHUNK_STEPS[:ch['index']]))
        base=dict(index=ch['index'],records=groups[0]); side=dict(index=ch['index'],records=groups[1])
        for k,shape in (('r3_counts',(288,9)),('r3_before',(288,2)),('r3_after',(288,2))):
            x=np.asarray(ch[k]); y=np.asarray(ow[k]); cap=608*lanes
            require(y.shape==shape and y.dtype.kind in 'iu' and bool(np.all((y>=0)&(y<=cap))), 'ORIGINAL_SCHEMA')
            x=x.astype(np.int64); y=y.astype(np.int64)
            require(bool(np.all(y<=x)),'PARTITION')
            base[k]=y; side[k]=x-y
        original.append(base); variants.append(side)
    require(used==set(expected) and set(tails)==set(original_tails)|set(variant_tails),'INVENTORY')
    original_report=c.describe_original_epoch(np,original,active,original_tails,lanes=lanes)
    variant_ledger=a.replay_epoch(np,variants,lanes=lanes)
    original_ledger=a.replay_epoch(np,original,lanes=lanes)
    for k in ('counts','pending'):
        require(np.array_equal(all_ledger[k],original_ledger[k]+variant_ledger[k]),'CONSERVATION')
    for ac,oc,vc in zip(all_ledger['chunks'],original_ledger['chunks'],variant_ledger['chunks']):
        for k in ('counts','before','after'):
            require(np.array_equal(ac[k],oc[k]+vc[k]),'CHUNK_CONSERVATION')
    return dict(status='MIXED_EPOCH_REFERENCE_HELD',original_report=original_report,
                original_counts=original_ledger['counts'],variant_counts=variant_ledger['counts'],
                original_pending=original_ledger['pending'],variant_pending=variant_ledger['pending'],
                dose_counts=dose_counts,variant_tail_count=len(variant_tails),
                native_verified=False,gate_feasibility='UNKNOWN',numerical_approved=False,
                mastery=None,actual_next=None,production_authorized=False)


def deadline(s):
    """Last permitted row for a pending R3 hard lifecycle, absolute epoch tick."""
    limit = 3 if s['profile'] == 4 else 2
    n = s['n']
    require(type(n) is int and 0 <= n <= limit, 'EVENT_COUNT')
    if n == limit:
        return s['last'] + 100
    return (s['assigned'] + s['due'] if n == 0 else s['last'] + s['gaps'][n-1]) + 8


def check_pending(pending, stop):
    # stop is exclusive: a missing event/close at stop-1 is already overdue.
    require(all(deadline(s) >= stop and s['assigned']+s['remaining'] > stop
                for s in pending.values()), 'OVERDUE_PENDING')


def preview_original_pre_policy(jax, xp, info, obs, done, *, active_table, half_now, expected_cdf):
    """Pure batched R3 reference from real pre-state fields; no command writes.

    Must be called AFTER chunk context installation and wrapper preparation,
    BEFORE actor. Recompute original assignment and R3 draw from the same RNG
    as native; continuation uses committed carry. No bridge/SGD authority.
    """
    try:
        from . import scphc_r3_binding as rb
    except ImportError:
        import scphc_r3_binding as rb
    i,f=xp.int32,xp.float32
    # Pinned wrapper prepares on done; inner EpisodeWrapper clears steps
    # before the next native call. Do not confuse outer and native clocks.
    require('steps' in info, 'PRE_WRAPPER_CLOCK')
    clock=info['steps']
    require(clock.ndim==1 and clock.dtype==i and done.shape==clock.shape and
            done.dtype in (i,f,xp.bool_), 'PRE_CLOCK_SCHEMA')
    n=clock.shape[0]; boundary=(clock==0)|(done!=0)
    require(info['sc3_active_table'].shape==(n,24) and info['sc3_active_table'].dtype==i and
            info['sc3_half_now'].shape==(n,) and info['sc3_half_now'].dtype==i, 'PRE_CONTEXT_SCHEMA')
    require(active_table.shape==(24,) and active_table.dtype==i and
            type(half_now) is int and half_now in (1,2), 'EXPECTED_CONTEXT_SCHEMA')
    shadow=info['ext_baseline_command']; native=info['command']
    actor,critic=obs['state'],obs['privileged_state']
    require(shadow.shape==native.shape==(n,3) and shadow.dtype==native.dtype==f and
            all(x.ndim==2 and x.shape[0]==n and x.shape[1]>=12 and x.dtype==f for x in (actor,critic)), 'PRE_COMMAND_SCHEMA')
    require(info['ext_cdf'].shape==(n,6,12) and info['ext_cdf'].dtype==f and
            expected_cdf.shape==(6,12) and expected_cdf.dtype==f, 'PRE_CDF_SCHEMA')
    for name,fields in (('ext_prepared',ext.CARRY),('ext_carry',ext.CARRY),('sc3_carry',rb.CARRY)):
        require(set(info[name])==set(fields) and all(info[name][k].shape==(n,) and info[name][k].dtype==i for k in fields), 'PRE_CARRY_SCHEMA')
    legacy=xp.argmin(xp.sum(xp.abs(xp.asarray(ext.COMMANDS[:6],f)[None,:,:]-shadow[:,None,:]),axis=-1),axis=-1).astype(i)
    new,valid=jax.vmap(lambda k,m:ext.prepare_assignment(jax,xp,k,m,expected_cdf))(info['rng'],legacy)
    source={k:xp.where(boundary,new[k],info['ext_carry'][k]) for k in ext.CARRY}
    draw=jax.vmap(lambda k:jax.random.uniform(jax.random.fold_in(jax.random.split(k,8)[1],31001),(),dtype=f))(info['rng'])
    p,m=source['profile'],source['motion']; hard=p>=2
    active=xp.where(hard,active_table[rb.cell_index(xp,p,m)],-1).astype(i)
    half=xp.full((n,),half_now,i); pre=rb.assignment(xp,info['sc3_carry'],boundary,p,m,active,half,draw)
    bad=(clock<0)|((done!=0)&(done!=1))|~xp.all(xp.isfinite(shadow),axis=-1)|~xp.all(xp.isfinite(native),axis=-1)
    delta=expected_cdf-xp.concatenate((xp.zeros((6,1),f),expected_cdf[:,:-1]),axis=1)
    support=xp.where(xp.arange(6)[:,None]==3,xp.arange(12)[None,:]>=6,xp.arange(12)[None,:]<6)
    bad=bad|~xp.all(xp.isfinite(expected_cdf))|xp.any(xp.where(support,delta<=0,delta!=0))|xp.any(expected_cdf[:,-1]!=1)
    bad=bad|xp.any(info['ext_cdf']!=expected_cdf[None,:,:],axis=(1,2))
    bad=bad|(boundary&~valid)|~ext.selection_valid(xp,p,m,xp.zeros_like(draw))|((half<1)|(half>2))
    bad=bad|xp.any((active_table<0)|(active_table>4))
    bad=bad|xp.any(info['sc3_active_table']!=active_table[None,:],axis=-1)|(info['sc3_half_now']!=half)
    bad=bad|(boundary&(info['sc3_carry']['outcome']==rb.PENDING))
    for k in ext.CARRY:
        bad=bad|(boundary&(new[k]!=info['ext_prepared'][k]))
    expected=ext.command(xp,xp.clip(m,0,11))
    # Original hard boundary only: live continuation may be censored/refreshed.
    for u in (native,actor[:,9:12],critic[:,9:12]):
        bad=bad|(boundary&hard&xp.any(u!=expected,axis=-1))
    return dict(h4_boundary=boundary.astype(i),ext_pre_profile=p,ext_pre_motion=m,
                sc3_active=active,sc3_draw=draw,sc3_pre_level=pre['level'],sc3_pre_half=pre['half'],bad=bad)


def compact_pre_policy_check(xp, expected, actual):
    """Compare actual native row fields before AutoReset; compact counters only.

    No optimizer callback or exposure PASS. One bad row rejects the whole
    reference batch; no partial credit. Caller still must bind actual row source.
    """
    fields=('h4_boundary','ext_pre_profile','ext_pre_motion','sc3_active','sc3_draw','sc3_pre_level','sc3_pre_half')
    bad=expected['bad']
    require(bad.ndim==1 and bad.dtype==xp.bool_, 'PRE_BAD_SCHEMA')
    for k in fields:
        x,y=expected[k],actual[k]
        dtype=xp.float32 if k=='sc3_draw' else xp.int32
        require(x.shape==y.shape==bad.shape and x.dtype==y.dtype==dtype,'PRE_ROW_SCHEMA '+k)
        bad=bad|(x!=y)
    hard=(expected['ext_pre_profile']>=2)&(expected['h4_boundary']==1)
    return dict(bad=bad,bad_count=xp.sum(bad.astype(xp.int32)),
                hard_boundaries=xp.sum(hard.astype(xp.int32)),
                accepted_hard_boundaries=xp.where(xp.any(bad),xp.int32(0),xp.sum(hard.astype(xp.int32))))
