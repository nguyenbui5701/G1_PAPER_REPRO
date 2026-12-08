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



def approved_boundary_replay(rows):
    """Independent parity reader of the approved initial stage, not old replay.

    Retain the global historical schema/order/active checks; split the quota
    counters by stable lane parity. The native inventory is not yet proven.
    """
    rows=list(rows)
    require(all(w['left_stage']=='LEFT_EASY' for w in rows),'APPROVED_STAGE')
    preview=cohort_quota_preview(rows)
    by_id={}
    for part in preview['parity_proposal']:
        for q in part['records']:
            require(q['episode'] not in by_id,'APPROVED_DUPLICATE')
            by_id[q['episode']]=q
    out=[by_id[(w['epoch'],w['lane'],w['episode'])] for w in rows]
    return dict(status='APPROVED_PARITY_REPLAY_HELD',records=out,
                original_total=sum(q['original_motion_credit'] for q in out),
                variant_total=sum(q['variant'] is not None for q in out),
                treatment_approved=True,native_inventory_verified=False,
                production_authorized=False)


def prepare_approved_pre_policy(jax,xp,info,obs,done,carry,*,epoch,tick,active_table,half_now,expected_cdf):
    """Transactional private adapter; do not install in original native worker."""
    from . import scphc_r4_treatment as tr
    base,invalid=tr.transaction_context(xp,carry,epoch=epoch,tick=tick)
    q=tr.prepare_held(jax,xp,info,obs,done,carry['variant'],base,tick=tick,
                      active_table=active_table,half_now=half_now,
                      expected_cdf=expected_cdf,preview=preview_original_pre_policy)
    bad=q['bad']|invalid|((tick==0)&xp.any(q['original_preview']['h4_boundary']!=1))
    return dict(q,bad=bad,command=xp.where(bad,info['command'],q['command']),
                obs={k:xp.where(bad,obs[k],z) for k,z in q['obs'].items()},
                variant=xp.where(bad,carry['variant'],q['variant']),
                counts=xp.where(bad,carry['counts'],q['counts']))


def approved_row_binding(xp,prepared,actual,actor,critic):
    """Pre-step candidate to actual-row bridge witness, before AutoReset.

    Requires the future native sidecar r4_variant; missing field fails closed.
    Does not replace native lifecycle, reward replay or global batch guard.
    """
    from . import scphc_r4_treatment as tr
    q=compact_pre_policy_check(xp,prepared['original_preview'],actual)
    ids=prepared['variant']; got=actual['r4_variant']
    require(ids.shape==got.shape==q['bad'].shape and ids.dtype==got.dtype==xp.int32,'APPROVED_ROW_ID')
    require(all(x.ndim==2 and x.shape[0]==ids.shape[0] and x.shape[1]>=12 and x.dtype==xp.float32
                for x in (actor,critic)),'APPROVED_ROW_OBS')
    fields=[actual['ptr_pre_native_'+str(i)] for i in range(3)]
    require(all(x.shape==ids.shape and x.dtype==xp.float32 for x in fields),'APPROVED_ROW_COMMAND')
    native=xp.stack(fields,axis=-1)
    mask=ids!=tr.ORIGINAL
    bad=q['bad']|(ids!=got)|prepared['bad']
    for u in (native,actor[:,9:12],critic[:,9:12]):
        bad=bad|(mask&xp.any(u!=prepared['command'],axis=-1))
    pre=actual['ext_pre_outcome']
    require(pre.shape==ids.shape and pre.dtype==xp.int32,'APPROVED_ROW_OUTCOME')
    bad=bad|(pre<ext.LIVE)|(pre>ext.CENSORED)
    live=(pre==ext.LIVE)|(actual['h4_boundary']==1)
    table=xp.asarray(ext.COMMANDS,xp.float32)
    bad=bad|tr.native_identity_bad(xp,actual['ext_pre_profile'],actual['ext_pre_motion'],got,live,
                    actual['h4_motion'],actual['h4_actor_motion'])
    bad=bad|tr.actual_identity_bad(xp,native,actor[:,9:12],actual['h4_motion'],actual['h4_actor_motion'],table)
    return bad|tr.live_command_bad(xp,actual['ext_pre_profile'],actual['ext_pre_motion'],
                    actual['sc3_pre_level'],got,live,native,actor[:,9:12],critic[:,9:12],table)


def finish_approved_transaction(jax,xp,carry,prepared,actual,actor,critic,*,epoch,tick,physical_bad):
    """Candidate actual-row carry; caller owns full guard and atomic batch commit."""
    from . import scphc_r4_treatment as tr
    bad=approved_row_binding(xp,prepared,actual,actor,critic)
    draw=actual['r4_variant_draw']; step=actual['ptr_pre_step']
    require(draw.shape==step.shape==bad.shape and draw.dtype==xp.float32 and step.dtype==xp.int32,'APPROVED_TX_WITNESS')
    require(physical_bad.shape==() and physical_bad.dtype==xp.bool_,'APPROVED_TX_GUARD')
    guard=physical_bad|xp.any(bad|(draw!=prepared['variant_draw'])|(step<0))
    result=tr.finish_transaction(jax,xp,carry,actual['ext_pre_profile'],actual['ext_pre_motion'],
                    actual['sc3_pre_level'],actual['h4_boundary']==1,xp.maximum(0,500-step).astype(xp.int32),
                    draw,actual['r4_variant'],epoch=epoch,tick=tick,guard_bad=guard)
    bad=result['bad']|xp.any(result['carry']['counts']!=prepared['counts'])
    return dict(bad=bad,carry={k:xp.where(bad,carry[k],z) for k,z in result['carry'].items()})


def mixed_epoch(np, epoch, boundaries, chunks, original_witness, active, tails, *, lanes=8192, approved=False):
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
    require(type(approved) is bool,'ALLOCATION_MODE')
    replay=approved_boundary_replay(boundaries) if approved else b.replay_boundaries(boundaries)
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
    return dict(status='MIXED_EPOCH_REFERENCE_HELD',treatment_approved=approved,original_report=original_report,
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


def outer_episode_boundary(xp, clock, done):
    """Pinned Brax wrapper clock is float32; native/transaction clocks are separate.

    Do not cast or mutate wrapper state. Static ABI mismatch raises; invalid
    dynamic values become a lane-wise rejection usable inside JAX scans.
    """
    i,f=xp.int32,xp.float32
    require(clock.ndim==1 and clock.dtype==f and done.shape==clock.shape and
            done.dtype in (i,f,xp.bool_),
            'PRE_CLOCK_SCHEMA clock='+str((clock.shape,clock.dtype))+
            ' done='+str((done.shape,done.dtype)))
    bad=(~xp.isfinite(clock))|(clock<0)|(clock>1000)|(clock!=xp.floor(clock))
    bad=bad|((done!=0)&(done!=1))
    return (clock==0)|(done!=0),bad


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
    boundary,clock_bad=outer_episode_boundary(xp,clock,done)
    n=clock.shape[0]
    require(info['sc3_active_table'].shape==(n,24) and info['sc3_active_table'].dtype==i and
            info['sc3_half_now'].shape==(n,) and info['sc3_half_now'].dtype==i, 'PRE_CONTEXT_SCHEMA')
    half_now=xp.asarray(half_now,i) if type(half_now) is int else xp.asarray(half_now)
    require(active_table.shape==(24,) and active_table.dtype==i and
            half_now.shape==() and half_now.dtype==i, 'EXPECTED_CONTEXT_SCHEMA')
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
    bad=clock_bad|~xp.all(xp.isfinite(shadow),axis=-1)|~xp.all(xp.isfinite(native),axis=-1)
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


def original_compact_guard(xp, x, before, after, *, reducer=None):
    """Device-side original-only reconciliation BEFORE the optimizer conditional.

    Use actual row masks and committed carry edges, not declared host totals.
    No extra dense one-hot tensor; original R3 reduction stays unchanged.
    The existing R3 actual_batch guard is mandatory in the caller.
    """
    try:
        from . import scphc_r3_binding as rb
    except ImportError:
        import scphc_r3_binding as rb
    i,f=xp.int32,xp.float32
    p,m=x['ext_pre_profile'],x['ext_pre_motion']; sh=p.shape
    require(len(sh)==2 and sh[0]>0 and sh[1]>0 and sh[0]*sh[1]<=8192*32,'GUARD_BATCH_SHAPE')
    names=('ext_pre_profile','ext_pre_motion','ext_pre_count','ext_post_count',
           'sc3_pre_level','sc3_pre_half','sc3_pre_outcome','sc3_post_outcome',
           'h4_boundary','m463_event','m463_direction','ext_row_executed',
           'ext_row_actual_direction','ext_row_outcome')
    require(all(x[k].shape==sh and x[k].dtype==i for k in names),'GUARD_ROW_SCHEMA')
    require(x['m463_magnitude'].shape==sh and x['m463_magnitude'].dtype==f,'GUARD_MAG_SCHEMA')
    hard=p>=2; boundary=x['h4_boundary']==1; event=x['m463_event']==1
    level,half=x['sc3_pre_level'],x['sc3_pre_half']; ordinal=x['ext_pre_count']+1
    cell=rb.cell_index(xp,p,m)
    bad=xp.any(~ext.selection_valid(xp,p,m,xp.zeros(sh,f)))
    bad=bad|xp.any(((x['h4_boundary']!=0)&(x['h4_boundary']!=1))|((x['m463_event']!=0)&(x['m463_event']!=1)))
    bad=bad|xp.any(hard&((level<0)|(level>5)|(half<1)|(half>2)))
    bad=bad|xp.any(hard&event&((ordinal<1)|(ordinal>ext.push_limit(xp,p,2))|(x['m463_direction']<0)|(x['m463_direction']>=6)|~xp.isfinite(x['m463_magnitude'])))
    hist=lambda idx,mask,size:rb.histogram(xp,idx,mask,size)
    def edge(info):
        e,z=info['ext_carry'],info['sc3_carry']; q,j,n=e['profile'],e['motion'],e['count']
        l,h,o=z['level'],z['half'],z['outcome']; live=(q>=2)&(o==rb.PENDING)
        require(all(v.shape==sh[:1] and v.dtype==i for v in (q,j,n,l,h,o)),'GUARD_EDGE_SCHEMA')
        wrong=xp.any(~ext.selection_valid(xp,q,j,xp.zeros_like(q,dtype=f)))|xp.any(live&((l<0)|(l>5)|(h<1)|(h>2)|(n<0)|(n>ext.push_limit(xp,q,2))))
        wrong=wrong|xp.any(xp.where(q>=2,(o<rb.PENDING)|(o>rb.NONEXPOSED)|(l<0)|(l>5)|(h<1)|(h>2)|(n<0)|(n>ext.push_limit(xp,q,2)),o!=rb.INACTIVE))
        idx=(rb.cell_index(xp,q,j)*6+l)*2+h-1
        return xp.stack((hist(idx,live&(n==0),288),hist(idx,live&(n>0),288)),axis=-1),wrong
    left,lb=edge(before); right,rr=edge(after);bad=bad|lb|rr
    q=(rb.compact_reduce if reducer is None else reducer)(xp,x,xp.asarray(True))
    counts,dose=q['sc3_counts'],q['sc3_dose']
    require(counts.shape==(288,9) and dose.shape==(432,3) and counts.dtype==dose.dtype==i,'GUARD_COMPACT_SCHEMA')
    bad=bad|xp.any(counts<0)|xp.any(dose<0)|xp.any(counts[:,7]!=0)
    cap=sh[0]*sh[1]
    bad=bad|xp.any(counts>cap)|xp.any(dose>cap)
    idx=(cell*6+level)*2+half-1
    pre_o,post_o=x['sc3_pre_outcome'],x['sc3_post_outcome']
    close=hard&(pre_o==rb.PENDING)&(post_o!=rb.PENDING)
    expected_counts=xp.stack([hist(idx,mask,288) for mask in
        [hard&boundary,hard&event&(ordinal==1)]+[close&(post_o==k) for k in
        (rb.NONEXPOSED,rb.SAFE,rb.UNSAFE,rb.OTHER,rb.TERMINAL,rb.INVALID,rb.CENSORED)]],axis=-1)
    bad=bad|xp.any(counts!=expected_counts)
    a0,e0,no,s,u,o,t,iv,c0=(counts[:,j] for j in range(9))
    bad=bad|xp.any(left[:,0]+a0!=e0+no+right[:,0])|xp.any(left[:,1]+e0!=s+u+o+t+iv+c0+right[:,1])
    totals=counts.reshape(24,12,9).sum(axis=1)
    executed=x['ext_row_executed']; outcome=x['ext_row_outcome']; exposed=x['ext_post_count']>0
    expected=xp.stack([hist(cell,hard&mask,24) for mask in (boundary,executed==1,outcome==ext.SUCCESS,outcome==ext.FAILED,outcome==ext.CENSORED,(outcome==ext.CENSORED)&exposed)],axis=-1)
    observed=xp.stack((totals[:,0],totals[:,1],totals[:,3:6].sum(axis=1),totals[:,6],totals[:,2]+totals[:,8],totals[:,8]),axis=-1)
    bad=bad|xp.any(expected!=observed)
    # All 432 cell/direction/ordinal entries: actual legacy/light union = E2 executed.
    actual_idx=(cell*6+x['ext_row_actual_direction'])*3+executed-1
    events=hist(actual_idx,hard&(executed>0),432)
    mag=x['m463_magnitude']; old=hard&event&xp.isfinite(mag)&(mag>=xp.where(ordinal==1,f(.45),f(.35)))&(mag<f(.60))
    dose_idx=(cell*6+x['m463_direction'])*3+ordinal-1
    expected_dose=xp.stack([hist(dose_idx,z,432) for z in (old,old&(level==5),hard&event&~old)],axis=-1)
    bad=bad|xp.any(dose!=expected_dose)|xp.any(dose[:,0]+dose[:,2]!=events)|xp.any(dose[:,1]>dose[:,0])
    bad=bad|xp.any(hard&(event!=(executed>0)))|xp.any(hard&event&((executed!=ordinal)|(x['ext_row_actual_direction']!=x['m463_direction'])))
    return bad



def project_approved_identity_sources(root,joystick_source):
    """Exact pinned private R4 identity projections; no environment imports."""
    from pathlib import Path
    from . import scphc_r3_binding as rb,hard30_e2_binding as e2,scphc_r4_treatment as tr
    steps=rb.project_sources(root,joystick_source)
    guards=e2.project_guard_sources(root)
    life=rb.project_lifecycle((Path(root)/'research/active_recovery/hard30_e2_ledger.py').read_bytes().decode('utf8'))
    return tr.project_identity_layers(steps,guards,life,rb.patch)


def bind_approved_identity_guard(root,joystick_source):
    """Private actual-row guard composition; never installed into PPO here.

    The generated collector still needs independent preparation/transaction
    witnesses and an atomic batch commit. This function supplies no worker,
    reducer credit, execution or numerical B8 authority.
    """
    import m463_instrument_brax as legacy
    from . import scphc_r3_binding as rb,hard30_e2_ledger as el,state,reward,instrumentation,scphc_r4_treatment as tr
    steps,guards,life=project_approved_identity_sources(root,joystick_source)
    sn=dict(vars(state),r4t=tr);exec(compile(steps['state'],'<R4 state>','exec'),sn)
    rn=dict(vars(reward),carry_valid=sn['carry_valid']);exec(compile(steps['reward'],'<R4 reward>','exec'),rn)
    ln=dict(vars(legacy),ext=ext,r4t=tr)
    for k in ('ptr_batch_contract','ptr_r12_actual_batch_contract','ptr_clear_actual_batch_contract'):
        exec(compile(guards['legacy_'+k],'<R4 '+k+'>','exec'),ln)
    vn=dict(vars(instrumentation),transition=rn['transition'],ptr_clear_actual_batch_contract=ln['ptr_clear_actual_batch_contract'])
    exec(compile(guards['iarl_actual_batch'],'<R4 V1 actual>','exec'),vn)
    en=dict(vars(el),r4t=tr);exec(compile(life,'<R4 lifecycle>','exec'),en)
    def guard(xp,data,before,after,before_done,after_done):
        x=data.extras['state_extras']
        bad=vn['actual_batch'](xp,data,before,after,before_done,after_done)
        bad=bad|en['lifecycle_bad'](xp,x,before,after,data.discount,data.observation['state'],data.observation['privileged_state'])
        bad=bad|rb.recovery_bad(xp,data,before,after)
        # Original compact guard here reconciles ALL-hard anchor accounting,
        # not original command credit. The mixed partition is checked separately.
        bad=bad|original_compact_guard(xp,x,before,after)
        q=rb.compact_reduce(xp,x,xp.asarray(True))
        z=tr.compact_partition(xp,x,x['r4_variant'],q['sc3_counts'])
        return bad|z['bad']|xp.any(z['original_events']+z['variant_events']!=q['sc3_dose'][:,0]+q['sc3_dose'][:,2])
    return guard



def held_approved_native_type(root,*,claim,qualification=False,qualification_gate=None):
    """Bind exact projected steps in a private class; constructor stays HELD."""
    require(type(qualification) is bool and (qualification_gate is None or (qualification and callable(qualification_gate))),'QUALIFICATION_MODE')
    if qualification_gate is not None:qualification_gate()
    from . import scphc_r4_qualification as q4
    import inspect
    import jax.numpy as jp
    import m463_coverage_env as legacy
    from pathlib import Path
    from mujoco_playground._src.locomotion.g1 import joystick
    from . import env,hard30,state,reward,hard30_e2_binding as e2,hard30_e2_ledger as el,scphc_r3_binding as rb,scphc_r4_treatment as tr
    code,_,_=project_approved_identity_sources(root,Path(inspect.getfile(joystick)).read_text())
    n=dict(vars(joystick),ext=ext);exec(compile(code['native'],'<R4 native>','exec'),n)
    sn=dict(vars(state),r4t=tr);exec(compile(code['state'],'<R4 state>','exec'),sn)
    rn=dict(vars(reward),carry_valid=sn['carry_valid']);exec(compile(code['reward'],'<R4 reward>','exec'),rn)
    ln=dict(vars(legacy),hard30=hard30,ext=ext,ext_ledger=el,sc3=rb,r4t=tr,
            COMMANDS=jp.asarray(ext.COMMANDS,jp.float32),ext_native_step=n['ext_native_step'])
    for k in ('ptr_transition','coverage','ptr','clear'):
        exec(compile(code[k],'<R4 '+k+'>','exec'),ln)
    vn=dict(vars(env),ext=ext,sc3=rb,transition=rn['transition'],hard30_clear_step=ln['hard30_clear_step'])
    exec(compile(code['v1'],'<R4 V1>','exec'),vn)
    from . import runtime as rt
    import textwrap
    defs=rt.constructor_definitions(rt.constructor_source(root))
    for name,definition in defs.items():
        require(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'R4_CONSTRUCTOR_NATIVE_PIN')
    init=rt.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)
    class HeldApprovedJoystick(env.IARLHeldCoverageJoystick):
        def __init__(self,*,config):
            if not qualification or qualification_gate is None:raise RuntimeError('SCPHC_R4_NATIVE_CONSTRUCTOR_HELD')
            qualification_gate()
            init(self,arm='ctrl',config=config)
        def reset(self,rng):
            s=super().reset(rng)
            info=rb.init_info(jp,e2.init_info(jp,{**s.info,hard30.FIELD:jp.asarray(0,jp.int32)}))
            if qualification:info.update(q4.blank_native(jp))
            return s.replace(info={**info,'r4_variant_prepared':jp.asarray(0,jp.int32),
                'r4_variant':jp.asarray(0,jp.int32),'r4_variant_draw':jp.asarray(0.,jp.float32)})
        def step(self,state,action):
            after=vn['hard30_v1_step'](self,state,action)
            return after.replace(info={**after.info,**q4.native_fields(jp,self,after)}) if qualification else after
    return HeldApprovedJoystick


def bind_approved_collector(root,joystick_source):
    """Private single-device, 32-tick candidate batch path.

    Uses pinned Brax actor_step and all existing actual physical guards.
    Eligibility payload is ALL-hard research accounting, NOT original
    progression evidence. No generated PPO, host controller or dispatch
    authority; caller must attach the exact atomic optimizer branch.
    """
    import inspect
    import jax
    import jax.numpy as xp
    from pathlib import Path
    from brax.training import acting
    from . import scphc_r3_binding as rb,scphc_r4_treatment as tr
    raw=Path(inspect.getfile(acting)).read_bytes().decode('utf8')
    require(rb.blob(raw)=='ec6f81d3e3c48e96a22f7df292fb1a98b63f938d','COLLECT_ACTING_PIN')
    physical=bind_approved_identity_guard(root,joystick_source)
    def collect(env,state,policy,key,extra_fields,carry,context):
        require(state.done.shape==(8192,) and set(carry)=={'treatment','eligible'},'COLLECT_BATCH_SCHEMA')
        require(len(set(extra_fields))==len(extra_fields),'COLLECT_DUPLICATE_FIELDS')
        fields=tuple(extra_fields)+('r4_variant','r4_variant_draw')
        require(len(set(fields))==len(fields),'COLLECT_DUPLICATE_SIDECAR')
        nxt,rows,tx,bad=tr.collect_held_unroll(jax,xp,acting.actor_step,env,state,policy,key,32,fields,
                            carry['treatment'],context,prepare_approved_pre_policy,finish_approved_transaction)
        # Match the existing Brax lane-major Transition contract (one unroll).
        data=jax.tree_util.tree_map(lambda z:xp.swapaxes(z,0,1),rows)
        x=data.extras['state_extras']
        bad=bad|xp.any(physical(xp,data,state.info,nxt.info,state.done,nxt.done))
        all_counts=rb.compact_reduce(xp,x,xp.asarray(True))['sc3_counts']
        start=context['start_tick']
        empty={k:xp.full_like(z,-1) for k,z in carry['eligible'].items()}
        eligible_in={k:xp.where(start==0,empty[k],z) for k,z in carry['eligible'].items()}
        ids=x['r4_variant']
        eligible=a.compact_eligible_batch(jax,xp,x,eligible_in,all_counts,start_tick=start,variant=ids)
        part=tr.compact_partition(xp,x,ids,all_counts)
        split=eligible['identity_counts']
        left=a.compact_partition_edge(xp,state.info,eligible_in,carry['treatment']['variant'],tick=start)
        right=a.compact_partition_edge(xp,nxt.info,eligible['carry'],tx['variant'],tick=start+xp.int32(32))
        bad=bad|eligible['bad']|part['bad']|left['bad']|right['bad']
        bad=bad|a.partition_balance_bad(xp,split,left['edge'],right['edge'])
        bad=bad|xp.any(split.sum(axis=(4,5)).reshape(2,288,9)!=xp.stack((part['original_counts'],part['variant_counts'])))
        original_packed=rb.compact_reduce(xp,x,ids==0)
        bridge_packed=rb.compact_reduce(xp,x,ids!=0)
        all_packed=rb.compact_reduce(xp,x,xp.asarray(True))
        for k in rb.PACKED:
            bad=bad|xp.any(original_packed[k]+bridge_packed[k]!=all_packed[k])
        bad=bad|xp.any(original_packed['sc3_counts']!=part['original_counts'])|xp.any(bridge_packed['sc3_counts']!=part['variant_counts'])
        bad=bad|xp.any(original_packed['sc3_dose'][:,0]+original_packed['sc3_dose'][:,2]!=part['original_events'])
        bad=bad|xp.any(bridge_packed['sc3_dose'][:,0]+bridge_packed['sc3_dose'][:,2]!=part['variant_events'])
        bad=bad|xp.any(bridge_packed['sc3_dose'][:,1]!=0)|xp.any(bridge_packed['sc3_upper']!=0)
        p,m=x['ext_pre_profile'],x['ext_pre_motion']
        cell=rb.cell_index(xp,p,m)
        physical_counts=physical_partition(xp,x,ids,cell,rb.histogram)
        bad=bad|physical_partition_bad(xp,physical_counts,split,left['edge'],right['edge'])
        candidate={'treatment':tx,'eligible':eligible['carry']}
        candidate=tr.atomic_batch_carry(jax,xp,~bad,carry,candidate)
        payload=dict(all_hard_eligible=eligible['counts'],original_counts=part['original_counts'],
                     variant_counts=part['variant_counts'],original_events=part['original_events'],
                     variant_events=part['variant_events'])
        tail=(p>=2)&(x['ext_pre_count']==2)&(x['h4_tick_kind']==2)&(x['h4_tick_age']==100)&(x['h4_tick_survived']==1)
        second_tail=xp.stack([rb.histogram(xp,cell,tail&mask,24) for mask in (ids==0,ids!=0)])
        payload.update(identity_counts=split,second_tail=second_tail,physical_counts=physical_counts)
        payload.update({'original_'+k:original_packed[k] for k in rb.PACKED if k!='sc3_counts'})
        payload.update({'variant_'+k:bridge_packed[k] for k in rb.PACKED if k!='sc3_counts'})
        payload={k:xp.where(bad,xp.zeros_like(z),z) for k,z in payload.items()}
        return dict(environment=nxt,data=data,carry=candidate,bad=bad,payload=payload)
    return collect


def guarded_original_batch(xp,data,before,after,before_done,after_done):
    """Extend (never replace) frozen R3/V1/E2 guard in a private HELD route."""
    from . import scphc_r3_binding as rb
    bad=rb.actual_batch(xp,data,before,after,before_done,after_done)
    return bad|original_compact_guard(xp,data.extras['state_extras'],before,after)


def project_original_guard_source(base):
    """Reversible compile-only R4 projection; never lift the unconditional HOLD."""
    import ast
    old='from research.active_recovery.scphc_r3_binding import actual_batch,reduce'
    new=('from research.active_recovery.scphc_r4_variant import guarded_original_batch as actual_batch\n'
         '    from research.active_recovery.scphc_r3_binding import reduce')
    hold="raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')"
    newhold="raise RuntimeError('SCPHC_R4_ORIGINAL_GENERATED_EXECUTION_HELD')"
    require(base.count(old)==base.count(hold)==1 and new not in base and newhold not in base,'GUARD_PROJECTION_ANCHOR')
    call='r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)'
    valid='r12_valid=~jnp.any(r12_bad)'; pmin='r12_valid=jax.lax.pmin(r12_valid.astype(jnp.int32),_PMAP_AXIS_NAME)==1'
    update='def r12_update(_):'; norm='norm=running_statistics.update('; cond='jax.lax.cond(r12_valid,r12_update,r12_reject,None)'
    anchors=(old,call,valid,pmin,update,norm,cond)
    require(all(base.count(k)==1 for k in anchors),'GUARD_ORDER_ANCHOR')
    require([base.index(k) for k in anchors]==sorted(base.index(k) for k in anchors),'GUARD_ORDER')
    result=base.replace(old,new,1).replace(hold,newhold,1)
    require(result.replace(new,old,1).replace(newhold,hold,1)==base,'GUARD_REVERSE')
    tree=ast.parse(result); compile(tree,'<R4 held original guard>','exec')
    # Bind the direct HOLD to the same top-level function that owns the
    # guarded update. A separate dummy function cannot authorize projection.
    def direct_hold(node):
        return [z for z in node.body if isinstance(z,ast.Raise) and ast.unparse(z)==newhold]
    owners=[n for n in tree.body if isinstance(n,ast.FunctionDef) and
            any(isinstance(z,ast.ImportFrom) and z.module=='research.active_recovery.scphc_r4_variant' and
                any(k.name=='guarded_original_batch' and k.asname=='actual_batch' for k in z.names) for z in ast.walk(n))]
    require(len(owners)==1 and len(direct_hold(owners[0]))==1,'GUARD_UNCONDITIONAL_HOLD')
    guard_nodes=[n for n in ast.walk(owners[0]) if isinstance(n,ast.FunctionDef) and
                 any(isinstance(z,ast.Assign) and any(isinstance(k,ast.Name) and k.id=='r12_bad' for k in z.targets) for z in n.body)]
    require(len(guard_nodes)==1,'GUARD_FUNCTION_SCOPE')
    g=guard_nodes[0]
    require(direct_hold(owners[0])[0].lineno<g.lineno,'GUARD_UNCONDITIONAL_HOLD')
    updates=[n for n in g.body if isinstance(n,ast.FunctionDef) and n.name=='r12_update']
    conds=[n for n in ast.walk(g) if isinstance(n,ast.Call) and ast.unparse(n.func)=='jax.lax.cond' and
           len(n.args)==4 and [ast.unparse(k) for k in n.args]==['r12_valid','r12_update','r12_reject','None']]
    require(len(updates)==len(conds)==1 and any(isinstance(n,ast.Call) and ast.unparse(n.func)=='running_statistics.update' for n in ast.walk(updates[0])),'GUARD_FUNCTION_SCOPE')
    return result


def generated_original_held_source(raw):
    from . import scphc_r3_binding as rb
    base,original=rb.generated_held_source(raw)
    return project_original_guard_source(base),original



def generated_approved_held_source(raw):
    """Private mixed generator: exact R3 parent, unconditional R4 HOLD."""
    from . import scphc_r3_binding as rb,scphc_r4_treatment as tr
    base,original=rb.generated_held_source(raw)
    project_original_guard_source(base)  # validate existing optimizer/guard order
    return project_mixed_metric_generator(tr.project_collector_generator(base,rb.patch),rb.patch),original


def bind_held_original_namespace(ns, workers, inherited_generator):
    """Bind the private generator only to the two explicitly held R3 routes."""
    import ast
    expected={'ptr_clear_lat_worker':'HARD30_WORKER_EXECUTION_HELD',
              'ptr_clear_lat_runtime_main':'HARD30_SUPERVISOR_EXECUTION_HELD'}
    require(ns.get('ptr_clear_lat_guarded_generated_source') is inherited_generator,'WORKER_GENERATOR')
    for name,marker in expected.items():
        source=workers[name];tree=ast.parse(source)
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
        require(len(functions)==1,'WORKER_SOURCE')
        holds=[z for z in functions[0].body if isinstance(z,ast.Raise) and
               ast.unparse(z)==f'raise RuntimeError({marker!r})']
        require(len(holds)==1 and ns[name].__globals__ is ns,'WORKER_HOLD')
        # These generated functions are compiled from the same exact source.
        # The namespace must retain the historical held code, not a live alias.
        import types
        codes=[z for z in compile(source,ns[name].__code__.co_filename,'exec').co_consts
               if isinstance(z,types.CodeType) and z.co_name==name]
        require(len(codes)==1 and codes[0]==ns[name].__code__,'WORKER_CODE')
    require('ptr_clear_lat_guarded_generated_source' in workers['ptr_clear_lat_worker'],'WORKER_CALLSITE')
    ns['ptr_clear_lat_guarded_generated_source']=generated_original_held_source
    return ns


def held_original_admission_manifest(root,search_path):
    """Exact target source-only extension of the existing R3 admission.

    No environment construction, PPO, normalizer, marker or dispatch. Keep
    production and numerical blockers explicit even on a static PASS.
    """
    import hashlib
    import subprocess
    from pathlib import Path
    from importlib.machinery import PathFinder
    from . import scphc_r3_binding as rb
    import m463_push_ppo_train as trainer
    root=Path(root).resolve()
    old=rb.held_admission_manifest(root,search_path)
    require(trainer.ssrpc_static_no_native(),'R4_ADMISSION_PREIMPORT')
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root,timeout=30).decode().strip()
    head=git('rev-parse','HEAD')
    require(head==old['head'] and not git('status','--porcelain','--untracked-files=no'),'R4_ADMISSION_HEAD')
    pins={}
    for name in ('scphc_r4a.py','scphc_r4b73.py','scphc_r4b8.py','scphc_r4c.py','scphc_r4_variant.py',
                 'test_scphc_r4a.py','test_scphc_r4b73.py','test_scphc_r4b8.py','test_scphc_r4c.py','test_scphc_r4_variant.py',
                 'scphc_r4_treatment.py','test_scphc_r4_treatment.py'):
        path='research/active_recovery/'+name
        raw=(root/path).read_bytes();blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        require(blob==git('rev-parse',head+':'+path),'R4_ADMISSION_SOURCE '+name)
        compile(raw,'<R4 '+name+'>','exec');pins[name]=blob
    spec=PathFinder.find_spec('brax',search_path)
    require(spec is not None and spec.origin is not None,'R4_ADMISSION_BRAX')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    acting_raw=(Path(spec.origin).resolve().parent/'training/acting.py').read_bytes()
    acting_blob=rb.blob(acting_raw.decode('utf8'))
    require(acting_blob=='ec6f81d3e3c48e96a22f7df292fb1a98b63f938d','R4_ADMISSION_ACTING_PIN')
    compile(acting_raw,'<R4 pinned acting>','exec')
    base,pin=rb.generated_held_source(raw)
    sha=lambda s:hashlib.sha256(s.encode('utf8')).hexdigest()
    require(sha(base)==old['generated_sha256'] and pin==old['brax_sha256'],'R4_ADMISSION_R3_GENERATOR')
    generated=project_original_guard_source(base)
    from . import scphc_r4_treatment as tr
    variant_generated=project_mixed_metric_generator(tr.project_collector_generator(base,rb.patch),rb.patch)
    pg=PathFinder.find_spec('mujoco_playground',search_path)
    require(pg is not None and pg.origin is not None,'R4_ADMISSION_PLAYGROUND')
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_bytes().decode('utf8')
    identity_steps,identity_guards,identity_life=project_approved_identity_sources(root,js)
    identity_hashes={k:sha(z) for k,z in {**identity_steps,**identity_guards,'dose_lifecycle':identity_life}.items()}
    metric_hashes={k:sha(z) for k,z in project_mixed_metric_sources(identity_guards,rb.patch).items()}
    from . import hard30_e2_binding as e2
    lr=(root/'research/active_recovery/hard30_e2_ledger.py').read_text()
    require(rb.blob(lr)==rb.PINS['hard30_e2_ledger.py'],'MIXED_LEGACY_PIN')
    mixed_reader=project_mixed_legacy_source(e2.extract_function(lr,'expanded_legacy_ledger'),rb.patch)
    workers=rb.held_worker_sources(root,rb.initial_levels())
    require({k:sha(v) for k,v in workers.items()}==old['workers'],'R4_ADMISSION_WORKER_PIN')
    ns=bind_held_original_namespace(rb.held_worker_namespace(root,rb.initial_levels()),workers,rb.generated_held_source)
    require(ns['ptr_clear_lat_guarded_generated_source'] is generated_original_held_source,'R4_ADMISSION_WORKER_BIND')
    # Bind callable namespaces, not just projected source hashes. No native type,
    # environment reset, policy or optimizer invocation at this admission.
    private_guard=bind_approved_identity_guard(root,js)
    private_reduce=bind_approved_metric_reducer(root)
    legacy_ns,legacy_trainer=bind_approved_legacy_reader(root)
    require(all(callable(z) for z in (private_guard,private_reduce,legacy_ns['exposure'],
            legacy_ns['check_chunk'],legacy_trainer['ptr_clear_check_rows'],
            legacy_trainer['ptr_clear_epoch_audit'])),'R4_ADMISSION_PRIVATE_BIND')
    mixed_ns,mixed_workers=held_mixed_worker_namespace(root,js)
    require(mixed_ns['ptr_clear_lat_guarded_generated_source'] is generated_approved_held_source,'MIXED_WORKER_GENERATOR')
    from . import runtime as rt
    constructor_defs=rt.constructor_definitions(rt.constructor_source(root))
    class StaticCoverage:pass
    def held_claim(*args):raise RuntimeError('SCPHC_R4_STATIC_CONSTRUCTOR_HELD')
    constructor_projection=rt.project_constructors(constructor_defs,{'CoverageJoystick':StaticCoverage},StaticCoverage,held_claim)
    require(callable(constructor_projection),'R4_CONSTRUCTOR_PROJECTION')
    ctx=mixed_ns['r4_constructor_context']
    require(ctx.environment is ctx.config is ctx.callbacks is None and not ctx.failed and
            all(mixed_ns[k].__self__ is ctx for k in ('ptr_clear_lat_prepare_environment','ptr_clear_lat_make_environment','ptr_clear_lat_bind_callbacks')),'R4_CONTEXT_NAMESPACE')
    require(trainer.ssrpc_static_no_native() and git('rev-parse','HEAD')==head and
            not git('status','--porcelain','--untracked-files=no'),'R4_ADMISSION_POST')
    return dict(status='SCPHC_R4_ORIGINAL_SOURCE_MANIFEST_HELD',head=head,source_blobs=pins,
                r3_manifest=old,generated_sha256=sha(generated),worker_generator_bound=True,
                treatment_approved=True,variant_identity_projection_sha256=identity_hashes,
                acting_blob=acting_blob,collector_source_present=True,collector_target_verified=False,
                variant_generated_sha256=sha(variant_generated),variant_worker_bound=False,
                mixed_worker_source_bound=True,mixed_worker_projection_sha256={k:sha(z) for k,z in mixed_workers.items()},
                constructor_context_source_bound=True,constructor_definition_sha256={k:sha(z) for k,z in constructor_defs.items()},
                cdf_semantics='E2_ORIGINAL_PHYSICAL_SUCCESS_FAILED',
                mixed_metric_projection_sha256=metric_hashes,mixed_legacy_reader_sha256=sha(mixed_reader),
                host_controller_source_present=True,private_guard_reducer_reader_bound=True,
                host_callback_runtime_bound=False,exposure_predicate_inventory=392,
                variant_native_verified=False,native_verified=False,full_regression_verified=False,
                numerical_approved=False,resource_verified=False,production_authorized=False,
                fit=0,native=0,ppo_sgd=0)


def read_partition_chunk(np,chunk,all_packed,payload,before,after):
    """Independent host arithmetic on compact committed payload and actual edges.

    Edges must be independently obtained from the batch-boundary state/carry,
    not summed rollout metrics. No native or full exposure-gate authority.
    """
    require(type(chunk) is int and 1<=chunk<=4,'HOST_CHUNK')
    cap=(160,160,160,128)[chunk-1]*8192
    shapes={'sc3_counts':(288,9),'sc3_dose':(432,3),'sc3_old_tail':(24,),
            'sc3_cal':(48,2),'sc3_upper':(432,)}
    keys={'all_hard_eligible','identity_counts','original_counts','variant_counts','original_events','variant_events'}|{prefix+k for prefix in ('original_','variant_') for k in shapes if k!='sc3_counts'}
    require(set(payload)==keys and set(all_packed)==set(shapes),'HOST_PAYLOAD_KEYS')
    def array(value,shape,bound):
        q=np.asarray(value);require(q.shape==shape and q.dtype.kind in 'iu' and np.all((q>=0)&(q<=bound)),'HOST_PAYLOAD_SCHEMA')
        return q.astype(np.int64)
    split=array(payload['identity_counts'],(2,)+a.SHAPE+(9,),cap)
    whole=array(payload['all_hard_eligible'],a.SHAPE+(9,),cap)
    left,right=(array(x,(2,)+a.SHAPE+(2,),8192) for x in (before,after))
    require(left.sum()<=8192 and right.sum()<=8192 and (chunk!=1 or not left.any()),'HOST_EDGE_CAP')
    require(np.array_equal(split.sum(axis=0),whole),'HOST_ELIGIBLE_SUM')
    require(not split[:,:,:,1 if chunk<=2 else 0,:,:,0].any(),'HOST_ASSIGN_HALF')
    require(not split[1,:,:, :, :,0,:].any() and not split[1,:,4:,:,:,:,:].any(),'HOST_BRIDGE_ELIGIBILITY')
    allowed=np.zeros(24,bool);allowed[[5,7]]=True
    require(not split[1,~allowed].any() and not left[1,~allowed].any() and not right[1,~allowed].any(),'HOST_BRIDGE_ANCHOR')
    for edge in (left,right):
        require(not edge[1,:,:,:,:,0,:].any() and not edge[1,:,4:].any(),'HOST_BRIDGE_EDGE')
    assigned,exposed,nonexposed,safe,unsafe,other,terminal,invalid,censored=np.moveaxis(split,-1,0)
    require(not invalid.any() and assigned.sum()<=cap,'HOST_INVALID')
    require(np.array_equal(left[...,0]+assigned,exposed+nonexposed+right[...,0]) and np.array_equal(left[...,1]+exposed,safe+unsafe+other+terminal+censored+right[...,1]),'HOST_PARTITION_BALANCE')
    for k,shape in shapes.items():
        total=array(all_packed[k],shape,cap)
        suffix='counts' if k=='sc3_counts' else k
        original,bridge=(array(payload[prefix+suffix],shape,cap) for prefix in ('original_','variant_'))
        require(np.array_equal(original+bridge,total),'HOST_PACKED_SUM '+k)
        if k=='sc3_counts':require(np.array_equal(np.stack((original,bridge)),split.sum(axis=(4,5)).reshape(2,288,9)),'HOST_COUNT_BIND')
        if k=='sc3_dose':
            require(not bridge[:,1].any(),'HOST_BRIDGE_SENTINEL')
            for name,z in (('original_events',original),('variant_events',bridge)):
                require(np.array_equal(array(payload[name],(432,),cap),z[:,0]+z[:,2]) and np.all(z[:,1]<=z[:,0]),'HOST_DOSE_BIND')
        if k=='sc3_upper':require(not bridge.any(),'HOST_BRIDGE_UPPER')
        if k=='sc3_cal':require(np.all(original[:,1]<=original[:,0]) and np.all(bridge[:,1]<=bridge[:,0]),'HOST_CAL_PARTITION')
    return dict(index=chunk,original_counts=split[0],variant_counts=split[1],before=left,after=right,
                native_verified=False,production_authorized=False)


def host_partition_edge(np,info,carry,*,tick):
    """Independent NumPy reader of replicated committed state, never next prepared assignment."""
    require(type(tick) is int and 0<=tick<=608,'HOST_TICK')
    e,z=info['ext_carry'],info['sc3_carry'];tx,el=carry['treatment'],carry['eligible']
    require(set(tx)=={'cursor','counts','variant'} and set(el)=={'assigned','remaining'},'HOST_CARRY_KEYS')
    def lane(x):
        q=np.asarray(x);require(q.shape==(1,8192) and q.dtype==np.int32,'HOST_LANE_SCHEMA');return q[0]
    p,m,n=(lane(e[k]) for k in ('profile','motion','count'))
    l,h,o=(lane(z[k]) for k in ('level','half','outcome'))
    v,assigned,remaining=(lane(x) for x in (tx['variant'],el['assigned'],el['remaining']))
    edge=np.zeros((2,)+a.SHAPE+(2,),np.int64)
    require(np.all((p>=0)&(p<=5)&np.where(p==3,(m>=6)&(m<12),(m>=0)&(m<6))),'HOST_EDGE_PROFILE')
    require(np.all(np.isin(v,(0,12,14))),'HOST_EDGE_VARIANT')
    for j in np.flatnonzero((p>=2)&(o==a.PENDING)):
        q,k,d,half,age,rem,ordinal,vid=map(int,(p[j],m[j],l[j],h[j],assigned[j],remaining[j],n[j],v[j]))
        need=485 if q==4 else 447
        require(0<=age<tick and 0<=rem<=500 and 0<=d<6 and half==(1 if age<320 else 2) and 0<=ordinal<=(3 if q==4 else 2),'HOST_PENDING_DOMAIN')
        eligible=age+need<=608 and rem>=need
        require(vid==0 or (eligible and d<4 and (q,k,vid) in ((2,5,12),(3,7,14))),'HOST_PENDING_VARIANT')
        edge[int(vid!=0),a.CELLS.index((q,k)),d,half-1,j%2,int(eligible),int(ordinal>0)]+=1
    return edge


def host_quota_delta(np,epoch,chunk,before,after,identity_counts):
    """Derive quota increments from eligible assignments, not producer totals."""
    require(type(epoch) is int and 1<=epoch<=6 and type(chunk) is int and 1<=chunk<=4,'HOST_QUOTA_CLOCK')
    q0,q1=(np.asarray(x) for x in (before,after))
    for q in (q0,q1):
        require(q.shape==(16,2) and q.dtype.kind in 'iu' and np.all((q>=0)&(q<=3*608*8192)) and np.all(q[:,1]<=q[:,0]//8),'HOST_QUOTA_SCHEMA')
    split=np.asarray(identity_counts)
    require(split.shape==(2,)+a.SHAPE+(9,) and split.dtype.kind in 'iu' and np.all((split>=0)&(split<=160*8192)),'HOST_QUOTA_COUNTS')
    q0=q0.astype(np.int64);q1=q1.astype(np.int64)
    if epoch==1 and chunk==1:require(not q0.any(),'HOST_QUOTA_INITIAL')
    if epoch==4 and chunk==1:q0=np.zeros_like(q0)
    increments=np.zeros((16,2),np.int64)
    for anchor,cell in enumerate((5,7)):
        for level in range(4):
            for cohort in (0,1):
                k=(anchor*4+level)*2+cohort
                vals=split[:,cell,level,:,cohort,1,0].sum(axis=1,dtype=np.int64)
                increments[k]=[vals.sum(),vals[1]]
    require(np.array_equal(q0+increments,q1),'HOST_QUOTA_DELTA')
    return increments


def original_epoch_report(np,records,active):
    """Original-only prospective decision. B8 remains UNKNOWN, no actual level change."""
    require(len(records)==4 and set(active)==set(a.CELLS),'HOST_EPOCH_SCHEMA')
    counts=sum((np.asarray(x['payload']['identity_counts'],np.int64)[0] for x in records),np.zeros(a.SHAPE+(9,),np.int64))
    edge=np.asarray(records[-1]['after'],np.int64)[0]
    chron=counts.sum(axis=(3,4));pending=edge.sum(axis=(3,4))
    eligible=a.progression_inputs(np,dict(counts=counts,pending=edge),active)
    out=[]
    for j,k in enumerate(a.CELLS):
        l=active[k];halves=[]
        for half in (0,1):
            z=dict(zip(a.FIELDS,map(int,chron[j,l,half])))
            z['pending_unexposed'],z['pending_exposed']=map(int,pending[j,l,half]);halves.append(z)
        out.append(c.describe_dual(l,halves,eligible[k],calibration='UNKNOWN',diagnostic_reasons=['B8_EMPIRICAL_UNAPPROVED']))
    return out


def original_hard_checks(np,records):
    """56+108 exact historical predicates: original events, all-hard mixture."""
    require(len(records)==24,'HOST_FULL_ROWS')
    old={};new={}
    for half in (1,2):
        rr=records[(half-1)*12:half*12]
        broad=lambda k:sum(x['broad'][f'm463_h4_{k}_per_rollout'] for x in rr)
        events=sum((np.asarray(x['payload']['original_events'],np.int64) for x in rr),np.zeros(432,np.int64)).reshape(24,6,3)
        tail=sum(int(np.asarray(x['second_tail'])[0].sum()) for x in rr)
        hard=sum(int(np.asarray(x['all_packed']['sc3_counts'])[:,0].sum()) for x in rr)
        nominal=broad('class_0_assign');total=nominal+broad('class_1_assign');ordinary=total-nominal-hard
        require(ordinary>=0,'HOST_ASSIGN_PARTITION')
        for g,(n,target) in enumerate(zip((nominal,ordinary,hard),(.20,.48,.32))):old[f'half_{half}_assignment_{g}']=total>0 and abs(n/total-target)<=.03
        for m in range(6):
            for d in (2,3):
                for k in (1,2):old[f'half_{half}_hard_cell_{m}_{d}_{k}']=bool(sum(events[(p-2)*6+m,d,k-1] for p in (2,4,5))>0)
        old[f'half_{half}_hard_repeat_tail100']=tail>0
        for j,(p,m) in enumerate(a.CELLS):
            for k in range(1,4 if p==4 else 3):new[f'half_{half}_profile_{p}_motion_{m}_ordinal_{k}']=bool(events[j,:,k-1].sum()>0)
    require(len(old)==56 and len(new)==108,'HOST_GATE_INVENTORY')
    return old,new


ACTUAL_MOTIONS=tuple(range(13))+(14,)


def project_mixed_metric_sources(guards,patch):
    """Only broaden partition inventories, not any frozen gate predicate."""
    out=dict(guards);domain=repr(ACTUAL_MOTIONS)
    for key in ('legacy_ptr_reduce','iarl_reduce','ledger_names','ledger_extra_reduce'):
        out[key]=patch(out[key],(('range(12)',domain),))
    return out


def project_mixed_metric_generator(source,patch):
    """Same PPO; private mixed reducer and actual-motion histograms."""
    domain=repr(ACTUAL_MOTIONS)
    return patch(source,(
        ('    r4_collect_fn=None,\n','    r4_collect_fn=None,\n    r4_reduce_fn=None,\n'),
        ('from research.active_recovery.scphc_r3_binding import actual_batch,reduce','from research.active_recovery.scphc_r3_binding import actual_batch\n    reduce=r4_reduce_fn'),
        ('for j in range(12):\n        coverage[f\'m463_h4_broad_motion_{j}_per_rollout\']',f'for j in {domain}:\n        coverage[f\'m463_h4_broad_motion_{{j}}_per_rollout\']'),
        ('for idx in range(12):\n        coverage[f\'m463_motion_{idx}_per_rollout\']',f'for idx in {domain}:\n        coverage[f\'m463_motion_{{idx}}_per_rollout\']'),
        ('(r4_collect_fn,r4_prepare_fn,r4_commit_fn)','(r4_collect_fn,r4_reduce_fn,r4_prepare_fn,r4_commit_fn)'),
    ))


def project_mixed_legacy_source(source,patch):
    """Reuse pinned E2 private host reader; expand conservation domain only."""
    domain=repr(ACTUAL_MOTIONS)
    return patch(source,(
        ("exact_replace_all(z,'range(6)','range(12)',domain_count)",f"exact_replace_all(z,'range(6)',{domain!r},domain_count)"),
        ('for m in range(6,12) for k in (1,2)',f'for m in {repr(ACTUAL_MOTIONS[6:])} for k in (1,2)'),
        ("range(12 if k=='motion' else 6)",f"({domain} if k=='motion' else range(6))"),
        ("sum(counters.get(PREFIX+f'motion_{i}_per_rollout',0) for i in range(12))",f"sum(counters.get(PREFIX+f'motion_{{i}}_per_rollout',0) for i in {domain})"),
        ("exec(compile(project_guard_sources(root)['ledger_names'],'<E2 ledger names>','exec'),ln)",f"exec(compile(exact_replace_all(project_guard_sources(root)['ledger_names'],'range(12)',{domain!r},1),'<R4 ledger names>','exec'),ln)"),
    ))


def bind_approved_metric_reducer(root):
    """Private complete metric-domain reducer; no dispatch or policy import."""
    import m463_instrument_brax as legacy
    from . import hard30_e2_binding as e2,hard30_e2_ledger as el,scphc_r3_binding as rb,instrumentation,ledger
    sources=project_mixed_metric_sources(e2.project_guard_sources(root),rb.patch)
    ln=dict(vars(legacy),ext=ext)
    for name in ('ptr_reduce','ptr_clear_reduce'):
        exec(compile(sources['legacy_'+name],'<R4 '+name+'>','exec'),ln)
    vn=dict(vars(instrumentation),ptr_clear_reduce=ln['ptr_clear_reduce'])
    exec(compile(sources['iarl_reduce'],'<R4 metric reducer>','exec'),vn)
    dn=dict(vars(ledger),core_reduce=vn['reduce'])
    for name in ('names','extra_reduce','reduce'):
        exec(compile(sources['ledger_'+name],'<R4 ledger '+name+'>','exec'),dn)
    def reduce(xp,reward,x,bad,valid):
        out=dn['reduce'](xp,reward,x,bad,valid)
        out.update(el.cell_metrics(xp,x,valid))
        out.update(rb.compact_reduce(xp,x,valid))
        return out
    return reduce


def bind_approved_legacy_reader(root):
    """Private exact frozen 64-gate reader with separate bridge bins."""
    from pathlib import Path
    from . import scphc_r3_binding as rb,hard30_e2_binding as e2,hard30_e2_ledger as el
    raw=(Path(root)/'research/active_recovery/hard30_e2_ledger.py').read_text()
    require(rb.blob(raw)==rb.PINS['hard30_e2_ledger.py'],'MIXED_LEGACY_PIN')
    code=project_mixed_legacy_source(e2.extract_function(raw,'expanded_legacy_ledger'),rb.patch)
    ns=dict(vars(el));exec(compile(code,'<R4 mixed legacy reader>','exec'),ns)
    return ns['expanded_legacy_ledger'](root)


def original_dose_rows(records):
    """Exact R3 legacy floor input; no all-hard bridge credit."""
    return [dict(dose=x['payload']['original_sc3_dose'],tail=x['payload']['original_sc3_old_tail'],
                 upper=x['payload']['original_sc3_upper']) for x in records]


def read_approved_exposure(root,np,records,epochs):
    """All 392 predicates on committed records, after independent prefix validation.
    
    This reader must only be called with validated host receipts. The generic
    V1 accounting includes all actual IDs, motion-specific original floors
    remain unchanged. No production or B8 authority.
    """
    from . import scphc_r3_binding as rb
    require(len(records)==24 and len(epochs)==6,'EXPOSURE_COMPLETE')
    require(verify_host_prefix(root,np,records)==epochs,'EXPOSURE_RECEIPT_BIND')
    ln,_=bind_approved_legacy_reader(root)
    legacy=ln['exposure']([x['legacy'] for x in records],epochs)
    old,new=original_hard_checks(np,records)
    legacy.update(hard30_checks=old,extended_checks=new)
    dose=rb.legacy_dose_report(np,original_dose_rows(records))
    return dict(legacy,combined=rb.combined_exposure(legacy,dose),checks=legacy['checks'],
                hard30_checks=old,extended_checks=new,actual_dose_checks=dose['checks'],
                empirical_b8='HOLD',production_authorized=False)


def host_receipt_sha(row):
    import hashlib,json
    return hashlib.sha256(json.dumps({k:v for k,v in row.items() if k!='sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read_host_receipt(np,row,previous):
    """Replay the committed prefix chain without a controller or device."""
    index=len(previous)+1;epoch=(index-1)//4+1;chunk=(index-1)%4+1
    require(index<=24 and row['index']==index and row['source']=='TRAIN' and row['committed'] is True and row['guarded'] is True,'HOST_RECEIPT_ORDER')
    start=(0,160,320,480)[chunk-1];end=start+(160,160,160,128)[chunk-1]
    require(row['cursor_before']==(epoch-1)*608+start and row['cursor_after']==(epoch-1)*608+end,'HOST_RECEIPT_CURSOR')
    require(row['previous_sha256']==(previous[-1]['sha256'] if previous else None) and row['sha256']==host_receipt_sha(row),'HOST_RECEIPT_SHA')
    require(np.array_equal(row['quota_before'],previous[-1]['quota_after'] if previous else np.zeros((16,2),np.int64)),'HOST_RECEIPT_QUOTA_EDGE')
    left=np.asarray(row['before']);right=np.asarray(row['after'])
    require(np.array_equal(left,previous[-1]['after'] if chunk>1 else np.zeros((2,)+a.SHAPE+(2,),np.int64)),'HOST_RECEIPT_EDGE')
    result=read_partition_chunk(np,chunk,row['all_packed'],row['payload'],left,right)
    host_quota_delta(np,epoch,chunk,row['quota_before'],row['quota_after'],row['payload']['identity_counts'])
    tails=np.asarray(row['second_tail']);cap=(end-start)*8192
    require(tails.shape==(2,24) and tails.dtype.kind in 'iu' and np.all((tails>=0)&(tails<=cap)),'HOST_SECOND_TAIL')
    for k,prefix in enumerate(('original_','variant_')):
        require(np.all(np.asarray(row['payload'][prefix+'sc3_old_tail'])<=tails[k]),'HOST_OLD_TAIL_SUBSET')
    return result


def physical_partition(xp,x,ids,cell,histogram):
    """E2 lifecycle events, not strict-recovery outcomes; additive per identity."""
    p=x['ext_pre_profile'];hard=p>=2
    assigned=xp.where((x['h4_boundary']==1)&hard,1,x['ext_row_assigned'])
    outcome=x['ext_row_outcome']
    masks=(assigned==1,outcome==ext.SUCCESS,outcome==ext.FAILED,outcome==ext.CENSORED)
    return xp.stack([xp.stack([histogram(xp,cell,hard&kind&mask,24) for mask in masks],axis=-1)
                     for kind in (ids==0,ids!=0)])


def physical_partition_bad(xp,q,strict,left,right):
    """Exact inherited E2/R3 outcome mapping per identity, not relaxed science."""
    require(q.shape==(2,24,4) and strict.shape==(2,)+a.SHAPE+(9,) and left.shape==right.shape==(2,)+a.SHAPE+(2,),'PHYSICAL_DEVICE_SCHEMA')
    z=strict.sum(axis=(2,3,4,5))
    want=xp.stack((z[:,:,0],z[:,:,3:6].sum(axis=-1),z[:,:,6],z[:,:,2]+z[:,:,8]),axis=-1)
    return xp.any(q!=want)|xp.any(left.sum(axis=(2,3,4,5,6))+q[:,:,0]!=right.sum(axis=(2,3,4,5,6))+q[:,:,1:].sum(axis=-1))


def physical_live_edges(np,carry,ids):
    """Independent E2 live inventory; preserve the inherited strict/E2 edge binding."""
    p,m,o=(np.asarray(carry[k]) for k in ('profile','motion','outcome'))
    ids=np.asarray(ids)
    require(p.shape==m.shape==o.shape==ids.shape==(8192,) and all(q.dtype==np.int32 for q in (p,m,o,ids)),'PHYSICAL_EDGE_SCHEMA')
    require(np.isin(ids,(0,12,14)).all() and np.all((ids==0)|((p==2)&(m==5)&(ids==12))|((p==3)&(m==7)&(ids==14))),'PHYSICAL_EDGE_ID')
    out=np.zeros((2,24),np.int64)
    for j,(q,k) in enumerate(a.CELLS):
        live=(p==q)&(m==k)&(o==ext.LIVE)
        out[:,j]=[np.count_nonzero(live&(ids==0)),np.count_nonzero(live&(ids!=0))]
    return out


def read_physical_partition(np,row,previous):
    """Reconcile physical assignment/closure and E2 live edges independently."""
    j=row['index'];chunk=(j-1)%4+1;cap=(160,160,160,128)[chunk-1]*8192
    def arr(x,shape,bound):
        z=np.asarray(x);require(z.shape==shape and z.dtype.kind in 'iu' and np.all((z>=0)&(z<=bound)),'PHYSICAL_SCHEMA');return z.astype(np.int64)
    q=arr(row['physical_counts'],(2,24,4),cap)
    left,right=(arr(row[k],(2,24),8192) for k in ('physical_before','physical_after'))
    require(left.sum()<=8192 and right.sum()<=8192,'PHYSICAL_EDGE_CAP')
    require(np.array_equal(left,previous[-1]['physical_after'] if chunk>1 else np.zeros((2,24),np.int64)),'PHYSICAL_CHAIN')
    require(np.array_equal(left+q[:,:,0],right+q[:,:,1:].sum(axis=-1)),'PHYSICAL_BALANCE')
    allowed=np.zeros(24,bool);allowed[[5,7]]=True
    require(not q[1,~allowed].any() and not left[1,~allowed].any() and not right[1,~allowed].any(),'PHYSICAL_BRIDGE_CELL')
    strict=arr(row['payload']['identity_counts'],(2,)+a.SHAPE+(9,),cap)
    z=strict.sum(axis=(2,3,4,5))
    require(np.array_equal(q[:,:,0],z[:,:,0]),'PHYSICAL_ASSIGN_BIND')
    require(np.array_equal(q[:,:,1:],np.stack((z[:,:,3:6].sum(axis=-1),z[:,:,6],z[:,:,2]+z[:,:,8]),axis=-1)),'PHYSICAL_STRICT_BIND')
    for k,edge in (('before',left),('after',right)):
        strict_edge=arr(row[k],(2,)+a.SHAPE+(2,),8192)
        require(np.array_equal(edge,strict_edge.sum(axis=(2,3,4,5,6))),'PHYSICAL_STRICT_EDGE')
    old=row['legacy']['extended'];names=('assigned_1','success','failed','censored')
    want=np.array([[old['metrics'][f'ext_cell_{p}_{m}_{k}'] for k in names] for p,m in a.CELLS],np.int64)
    require(np.array_equal(q.sum(axis=0),want),'PHYSICAL_E2_BIND')
    for k,z in (('before',left),('after',right)):
        require(np.array_equal(z.sum(axis=0),[old[k][f'{p}_{m}']['live'] for p,m in a.CELLS]),'PHYSICAL_E2_EDGE')
    return q


def host_epoch_cdf(np,records,initial):
    """Unchanged E2 formula on original physical SUCCESS/FAILED only."""
    require(len(records)%4==0 and len(records)<24,'HOST_CDF_PREFIX')
    if not records:return initial
    counts=sum((np.asarray(x['physical_counts'],np.int64)[0] for x in records[-4:]),np.zeros((24,4),np.int64))
    resolved={key:int(counts[j,1]+counts[j,2]) for j,key in enumerate(a.CELLS)}
    failed={key:int(counts[j,2]) for j,key in enumerate(a.CELLS)}
    return ext.epoch_cdf(resolved,failed)


def host_gpu_check(gpu):
    require(gpu['total_mib']==12288 and gpu['peak_used_mib'] is not None and
            0<gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors'],'HOST_GPU')


def verify_host_record(np,row,previous,ln,tn):
    """Check a mixed record against inherited counters, lifecycle and frozen ledger."""
    from . import hard30_e2_ledger as el,hard30_e2_binding as e2,hard30,scphc_r3_binding as rb
    result=read_host_receipt(np,row,previous)
    read_physical_partition(np,row,previous)
    j=row['index'];chunk=(j-1)%4+1;epoch=(j-1)//4+1;n=(5,5,5,4)[chunk-1]
    active=rb.initial_levels();want=[active[k] for k in a.CELLS]
    require(row['active']==want,'HOST_FIXED_ACTIVE')
    cdf=np.asarray(host_epoch_cdf(np,previous[:4*(epoch-1)],e2.initial_cdf()),np.float32)
    require(np.array_equal(np.asarray(row['cdf'],np.float32),cdf),'HOST_CDF_BIND')
    legacy=row['legacy'];old=legacy['extended']
    require(legacy['index']==j and legacy['rollouts']==n and legacy['passed'] is True and legacy['broad']==row['broad'],'HOST_LEGACY_BIND')
    expected=hard30.counters(j)
    require(all(legacy['counters'][k]==v for k,v in expected.items()) and
            legacy['counters']['training_schema']==tn['PTR_TRAIN_SCHEMA'],'HOST_COUNTERS')
    host_gpu_check(legacy['gpu'])
    for key in ('dcr','clear','iarl'):
        require(legacy[key+'_before']==(previous[-1]['legacy'][key+'_after'] if chunk>1 else 0),'HOST_LEGACY_EDGE')
    tn['ptr_clear_check_rows'](j,legacy['broad'],legacy['dcr'],legacy['clear'],legacy['dcr_before'],legacy['dcr_after'],legacy['clear_before'],legacy['clear_after'])
    ln['check_chunk'](legacy)
    require(old['index']==j and old['source']=='TRAIN' and old['committed'] is True and
            old['before']==(previous[-1]['legacy']['extended']['after'] if chunk>1 else el.empty_edge()),'HOST_E2_CHAIN')
    el.read_chunk(old['metrics'],old['before'],old['after'],n*262144)
    left,right=(np.asarray(row[k]).sum(axis=(0,4,5)).reshape(288,2) for k in ('before','after'))
    rb.bind_edges(np,left,right,old)
    packed={k:np.asarray(v) for k,v in row['all_packed'].items()}
    rb.read_chunk(np,packed['sc3_counts'],packed['sc3_dose'],packed['sc3_old_tail'],left,right,old['metrics'],n*262144,1 if chunk<=2 else 2)
    tails=np.asarray(row['second_tail'])
    require(np.array_equal(tails.sum(axis=0),[old['metrics'][f'ext_cell_{p}_{m}_tail_second_100'] for p,m in a.CELLS]),'HOST_TAIL_BIND')
    part=previous[-(chunk-1):]+[row] if chunk>1 else [row]
    original=[]
    for x in part:
        p=x['payload'];original.append(dict(index=x['index'],source='TRAIN',committed=True,guarded=True,
            counts=p['original_counts'],cal=p['original_sc3_cal'],upper=p['original_sc3_upper'],dose=p['original_sc3_dose']))
    rb.calibration_from_rows(np,original)  # accounting only; B8 remains UNKNOWN
    if chunk==4:
        ep=row['epoch_record']
        counts={k:sum(x['broad'][k] for x in part) for k in row['broad']}
        require(ep['index']==epoch and ep['counts']==counts and all(ep[k+'_closed']==legacy[k+'_after'] for k in ('dcr','clear','iarl')),'HOST_EPOCH_BIND')
        audit=tn['ptr_clear_epoch_audit'](counts,ep['pending'])
        require(ep['audit']==audit and audit['passed'] and ep['extended_reset_pending']==old['after'],'HOST_EPOCH_AUDIT')
        require(row['r4c']==original_epoch_report(np,part,active),'HOST_R4C_REPLAY')
    else:require(row['epoch_record'] is None and row['r4c'] is None,'HOST_EPOCH_EARLY')
    return result


def verify_host_prefix(root,np,records):
    """Independent replay from a durable report; no in-memory controller trust."""
    require(len(records)<=24,'HOST_PREFIX_LENGTH')
    ln,tn=bind_approved_legacy_reader(root)
    previous=[];epochs=[]
    for row in records:
        verify_host_record(np,row,previous,ln,tn)
        previous.append(row)
        if row['epoch_record'] is not None:epochs.append(row['epoch_record'])
    return epochs


def approved_project_state(state,jax,np,*,reset=False):
    """Validate/strip only R4 sidecars before inherited exact state schema."""
    from . import scphc_r3_binding as rb
    info=dict(state.info);names=('r4_variant_prepared','r4_variant','r4_variant_draw')
    require({k for k in info if k.startswith('r4_')}==set(names),'HOST_STATE_SIDECAR_KEYS')
    for k in names:
        x=np.asarray(jax.device_get(info.pop(k)))
        require(x.shape==(1,8192) and x.dtype==(np.float32 if k.endswith('draw') else np.int32),'HOST_STATE_SIDECAR')
        require(np.all((x>=0)&(x<1)) if k.endswith('draw') else np.isin(x,(0,12,14)).all(),'HOST_STATE_SIDECAR_DOMAIN')
        if reset:require(not x.any(),'HOST_STATE_RESET_SIDECAR')
    return rb.project_state(state.replace(info=info),jax,np,reset=reset)


class HeldR4HostController:
    """Private host callbacks. No marker, native constructor or worker authority.

    counter_check must be bound to the exact inherited replicated counter
    checker. publish must durably persist one complete row and return its SHA;
    any exception permanently stops this controller. B8 HOLD fixes active levels.
    """
    def __init__(self,root,np,jax,counter_check,gpu_snapshot,publish):
        from . import scphc_r3_binding as rb
        require(all(callable(x) for x in (counter_check,gpu_snapshot,publish)),'HOST_CALLBACKS')
        self.root,self.np,self.jax=root,np,jax
        self.counter_check,self.gpu_snapshot,self.publish=counter_check,gpu_snapshot,publish
        self.ln,self.tn=bind_approved_legacy_reader(root)
        self.active=rb.initial_levels();self.rows=[];self.pending=None;self.carry=None;self.failed=False
    def cdf_for_epoch(self,epoch):
        from . import hard30_e2_binding as e2
        require(not self.failed and type(epoch) is int and 1<=epoch<=6 and len(self.rows)==4*(epoch-1),'HOST_CDF_ORDER')
        return host_epoch_cdf(self.np,self.rows,e2.initial_cdf())
    def _snapshot(self,state,carry,tick):
        from . import hard30_e2_ledger as el
        np=self.np;jax=self.jax;info=jax.device_get({k:state.info[k] for k in ('ext_carry','sc3_carry')})
        raw=jax.device_get(carry);tx=raw['treatment']
        cursor=np.asarray(tx['cursor']);quota=np.asarray(tx['counts'])
        require(cursor.shape==(1,) and cursor.dtype==np.int32 and quota.shape==(1,16,2) and quota.dtype==np.int32,'HOST_SNAPSHOT_CARRY')
        def lane(k):
            x=np.asarray(jax.device_get(state.info[k]));require(x.shape==(1,8192) and x.dtype==np.int32,'HOST_STATE_FIELD '+k);return x
        counts={}
        for k in ('r12','ptr','iarl'):
            x=lane(k+'_active');require(np.isin(x,(0,1)).all(),'HOST_PENDING_ACTIVE');counts[k]=int(x.sum())
        on=lane('ptr_active')==1
        for k,allowed in (('age',range(100)),('side',range(1,7)),('kind',(1,2)),('motion',ACTUAL_MOTIONS)):
            x=lane('ptr_'+k);require(np.where(on,np.isin(x,tuple(allowed)),x==0).all(),'HOST_PTR_PENDING '+k)
        edge=host_partition_edge(np,info,raw,tick=tick)
        ext_carry={k:np.asarray(v)[0] for k,v in info['ext_carry'].items()}
        old=el.snapshot(np,ext_carry)
        physical=physical_live_edges(np,ext_carry,np.asarray(tx['variant'])[0])
        return dict(cursor=int(cursor[0]),quota=quota[0].tolist(),edge=edge.tolist(),old=old,physical=physical.tolist(),
                    dcr=counts['r12'],clear=counts['ptr'],iarl=counts['iarl'])
    def _context_check(self,state,context,epoch,tick,half,cdf):
        from . import scphc_r3_binding as rb
        np=self.np;jax=self.jax
        q=jax.device_get(context)
        for k,want in (('epoch',epoch),('start_tick',tick),('half',half)):
            x=np.asarray(q[k]);require(x.shape==(1,) and x.dtype==np.int32 and x.item()==want,'HOST_CONTEXT_CLOCK')
        table=np.asarray([self.active[k] for k in a.CELLS],np.int32)
        require(np.array_equal(q['active_table'],table[None,:]) and np.array_equal(q['cdf'],cdf[None,:,:]),'HOST_CONTEXT_VALUE')
        actual=np.asarray(jax.device_get(state.info['ext_cdf']))
        require(actual.shape==(1,8192,6,12) and actual.dtype==np.float32 and np.all(actual==cdf),'HOST_NATIVE_CDF')
        rb.context_receipt(np,jax,state,self.active,half)
    def prepare(self,state,epoch,chunk):
        from . import scphc_r3_binding as rb,hard30_e2_binding as e2
        import jax.numpy as xp
        require(not self.failed and self.pending is None and type(epoch) is int and 1<=epoch<=6 and type(chunk) is int and 1<=chunk<=4 and (epoch-1)*4+chunk==len(self.rows)+1,'HOST_PREPARE_ORDER')
        self.failed=True
        np=self.np;tick=(0,160,320,480)[chunk-1];half=1 if chunk<=2 else 2
        cdf=np.asarray(host_epoch_cdf(np,self.rows[:4*(epoch-1)],e2.initial_cdf()),np.float32)
        if self.carry is None:
            self.carry=dict(treatment=dict(cursor=xp.zeros(1,xp.int32),counts=xp.zeros((1,16,2),xp.int32),variant=xp.zeros((1,8192),xp.int32)),
                            eligible={k:xp.full((1,8192),-1,xp.int32) for k in ('assigned','remaining')})
        if chunk==1:
            # Keep macrohalf quota and global cursor; clear only reset lane latches.
            tx=self.carry['treatment'];self.carry=dict(treatment=dict(tx,variant=xp.zeros_like(tx['variant'])),
                            eligible={k:xp.full_like(x,-1) for k,x in self.carry['eligible'].items()})
        snap=self._snapshot(state,self.carry,tick)
        require(snap['cursor']==(epoch-1)*608+tick,'HOST_PREPARE_CURSOR')
        if chunk==1:
            require(not np.asarray(snap['edge']).any() and all(snap[k]==0 for k in ('dcr','clear','iarl')),'HOST_RESET_PENDING')
        else:require(snap['edge']==self.rows[-1]['after'],'HOST_PREPARE_EDGE')
        prepared=rb.context(xp,state,self.active,half)
        ctx=dict(epoch=xp.asarray([epoch],xp.int32),start_tick=xp.asarray([tick],xp.int32),half=xp.asarray([half],xp.int32),
                 active_table=xp.asarray([[self.active[k] for k in a.CELLS]],xp.int32),cdf=xp.asarray(cdf[None,:,:],xp.float32))
        self._context_check(prepared,ctx,epoch,tick,half,cdf)
        self.pending=dict(epoch=epoch,chunk=chunk,snapshot=snap,cdf=cdf.tolist())
        self.failed=False
        return prepared,dict(carry=self.carry,context=ctx)
    def commit(self,training,state,epoch,chunk,metrics,all_packed,r4_state,payload):
        from . import hard30_e2_ledger as el
        import copy
        require(not self.failed and self.pending is not None and (epoch,chunk)==(self.pending['epoch'],self.pending['chunk']),'HOST_COMMIT_ORDER')
        self.failed=True
        np,jax=self.np,self.jax;j=len(self.rows)+1;n=(5,5,5,4)[chunk-1];tick=(160,320,480,608)[chunk-1]
        prior=self.pending['snapshot'];carry=r4_state['carry'];after=self._snapshot(state,carry,tick)
        require(after['cursor']==(epoch-1)*608+tick,'HOST_COMMIT_CURSOR')
        self._context_check(state,r4_state['context'],epoch,tick,1 if chunk<=2 else 2,np.asarray(self.pending['cdf'],np.float32))
        m={}
        for k,x in metrics.items():
            z=np.asarray(jax.device_get(x));require(z.shape==() and np.isfinite(z),'HOST_METRIC '+k);m[k]=float(z)
        require(m['r12_chunk_failed']==0 and m['h4x_finite']==1 and m['iarl_committed']==n and m['iarl_rejected']==0,'HOST_COMMIT_REJECTED')
        gpu=self.gpu_snapshot();host_gpu_check(gpu)
        counters=self.counter_check(training,j)
        broad={k:self.tn['h4_integer_count'](x,rollouts=n) for k,x in m.items() if k.startswith('m463_h4_') and k.endswith('_per_rollout')}
        dcr={k[4:]:x for k,x in m.items() if k.startswith('r12_') and k!='r12_chunk_failed'}
        clear={k[4:]:x for k,x in m.items() if k.startswith('ptr_')}
        iarl={k:x for k,x in m.items() if k.startswith('iarl_')}
        ext_m={k:x for k,x in m.items() if k.startswith('ext_cell_')}
        require(all(x==int(x) for x in ext_m.values()),'HOST_E2_METRIC')
        old=dict(index=j,source='TRAIN',committed=True,metrics={k:int(x) for k,x in ext_m.items()},before=prior['old'],after=after['old'])
        legacy=dict(index=j,rollouts=n,counters=counters,gpu=gpu,broad=broad,dcr=dcr,clear=clear,iarl=iarl,extended=old,passed=True)
        for k in ('dcr','clear','iarl'):legacy.update({k+'_before':prior[k],k+'_after':after[k]})
        conv=lambda d:{k:np.asarray(jax.device_get(x)).tolist() for k,x in d.items()}
        p=conv(payload);tails=p.pop('second_tail');physical=p.pop('physical_counts')
        row=dict(index=j,source='TRAIN',committed=True,guarded=True,previous_sha256=self.rows[-1]['sha256'] if self.rows else None,
                 cursor_before=prior['cursor'],cursor_after=after['cursor'],quota_before=prior['quota'],quota_after=after['quota'],
                 before=prior['edge'],after=after['edge'],active=[self.active[k] for k in a.CELLS],cdf=self.pending['cdf'],
                 all_packed=conv(all_packed),payload=p,second_tail=tails,physical_counts=physical,
                 physical_before=prior['physical'],physical_after=after['physical'],broad=broad,legacy=legacy,epoch_record=None,r4c=None)
        if chunk==4:
            part=self.rows[-3:]+[row];counts={k:sum(x['broad'][k] for x in part) for k in broad}
            pending=self.tn['ptr_clear_pending_snapshot'](state.info,jax,np)
            audit=self.tn['ptr_clear_epoch_audit'](counts,pending)
            row['epoch_record']=dict(index=epoch,counts=counts,pending=pending,audit=audit,dcr_closed=after['dcr'],clear_closed=after['clear'],iarl_closed=after['iarl'],extended_reset_pending=after['old'])
            row['r4c']=original_epoch_report(np,part,self.active)
        row['sha256']=host_receipt_sha(row)
        verify_host_record(np,row,self.rows,self.ln,self.tn)
        require(self.publish(copy.deepcopy(row))==row['sha256'],'HOST_DURABLE_PUBLISH')
        self.rows.append(row);self.carry=carry;self.pending=None;self.failed=False
    def callbacks(self):
        return dict(r4_prepare_fn=self.prepare,r4_commit_fn=self.commit,ext_epoch_fn=self.cdf_for_epoch)


def held_approved_callback_bundle(root,ns,np,jax,optax,monitor,report,persist,joystick_source,*,report_path):
    """Private callback factory for a future mixed worker, still HELD.

    The existing report persistence must be durable and the worker's operational
    audit must be independently projected and admitted before use. This factory
    is not a worker, does not construct an environment or perform training.
    """
    import copy
    from . import scphc_r3_binding as rb
    require(ns.get('ptr_clear_lat_guarded_generated_source') is generated_approved_held_source and
            callable(ns.get('ptr_clear_lat_counters')) and callable(persist),'HOST_BUNDLE_NAMESPACE')
    workers=rb.held_worker_sources(root,rb.initial_levels())
    import types
    counter=ns['ptr_clear_lat_counters']
    codes=[x for x in compile(workers['ptr_clear_lat_counters'],counter.__code__.co_filename,'exec').co_consts
           if isinstance(x,types.CodeType) and x.co_name=='ptr_clear_lat_counters']
    require(len(codes)==1 and codes[0]==counter.__code__ and counter.__globals__ is ns,'HOST_BUNDLE_COUNTER_PIN')
    require(not any(report.get(k) for k in ('r4_records','clear_chunks','clear_epochs')),'HOST_BUNDLE_REUSE')
    report.setdefault('r4_records',[]);report.setdefault('clear_chunks',[]);report.setdefault('clear_epochs',[])
    def publish(row):
        require(row['sha256']==host_receipt_sha(row) and row['index']==len(report['r4_records'])+1,'HOST_BUNDLE_PUBLISH')
        lengths={k:len(report[k]) for k in ('r4_records','clear_chunks','clear_epochs')}
        try:
            report['r4_records'].append(copy.deepcopy(row));report['clear_chunks'].append(copy.deepcopy(row['legacy']))
            if row['epoch_record'] is not None:report['clear_epochs'].append(copy.deepcopy(row['epoch_record']))
            persist()
            return verify_persisted_receipt(report_path,report,row)
        except BaseException:
            for k,n in lengths.items():del report[k][n:]
            raise  # controller remains latched STOP; never retry or promote
    ctl=HeldR4HostController(root,np,jax,lambda ts,j:counter(ts,jax,np,optax,j,replicated=True),monitor.snapshot,publish)
    callbacks=ctl.callbacks()
    callbacks.update(r4_collect_fn=bind_approved_collector(root,joystick_source),
                     r4_reduce_fn=bind_approved_metric_reducer(root))
    return ctl,callbacks


def verify_persisted_receipt(path,report,row):
    """Sync and independently read back the existing report after atomic rename."""
    import json,os,stat
    from pathlib import Path
    path=Path(path)
    require(path.name=='report.json','HOST_REPORT_PATH')
    with path.open('rb') as stream:
        st=os.fstat(stream.fileno())
        require(stat.S_ISREG(st.st_mode),'HOST_REPORT_FILE')
        actual=json.load(stream)
        os.fsync(stream.fileno())
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    now=path.stat()
    require((st.st_dev,st.st_ino,st.st_size)==(now.st_dev,now.st_ino,now.st_size),'HOST_REPORT_REPLACED')
    require(all(actual.get(k)==report[k] for k in ('r4_records','clear_chunks','clear_epochs')),'HOST_REPORT_READBACK')
    require(actual['r4_records'][-1]==row and row['sha256']==host_receipt_sha(row),'HOST_REPORT_RECEIPT')
    return row['sha256']


def mixed_report_link(report,*,complete=False):
    """Reconcile the three persisted ledger views and operational commit edge."""
    rows=report.get('r4_records',[])
    require(type(rows) is list and len(rows)<=24,'MIXED_REPORT_LENGTH')
    require(report.get('clear_chunks',[])==[x['legacy'] for x in rows] and
            report.get('clear_epochs',[])==[x['epoch_record'] for x in rows if x['epoch_record'] is not None],'MIXED_REPORT_MIRROR')
    events=[x['event'] for x in report['operational_rows']]
    audited=events.count('chunk_ledger')
    require(0<=len(rows)-audited<=1 and (len(rows)==audited or events[-1]=='chunk_after'),'MIXED_REPORT_AUDIT_EDGE')
    prior=None
    for j,row in enumerate(rows,1):
        require(row['index']==j and row['source']=='TRAIN' and row['committed'] is True and row['guarded'] is True and
                row['previous_sha256']==prior and row['sha256']==host_receipt_sha(row),'MIXED_REPORT_CHAIN')
        prior=row['sha256']
    if complete:
        require(len(rows)==audited==24 and len(report['clear_epochs'])==6 and rows[-1]['cursor_after']==3648,'MIXED_REPORT_COMPLETE')
    return dict(receipt_count=len(rows),audited_chunks=audited,receipt_sha256=prior,production_authorized=False,promotion_authorized=False)


def mixed_checkpoint_meta(base,report):
    """Preserve inherited typed checkpoint metadata; bind final R4 receipt."""
    require(base['promotion_authorized'] is False and base['h4_resume_forbidden'] is True,'MIXED_CHECKPOINT_HOLD')
    return dict(base,r4_receipt=mixed_report_link(report,complete=True),r4_empirical_b8='HOLD')


def mixed_verified_prefix(root,report,*,complete=False):
    import numpy as np
    link=mixed_report_link(report,complete=complete)
    require(verify_host_prefix(root,np,report.get('r4_records',[]))==report.get('clear_epochs',[]),'MIXED_REPORT_EPOCHS')
    return link


def mixed_report_exposure(root,report):
    import numpy as np
    mixed_report_link(report,complete=True)
    return read_approved_exposure(root,np,report['r4_records'],report['clear_epochs'])


def mixed_cdf_from_report(np,report,epoch):
    from . import hard30_e2_binding as e2
    require(type(epoch) is int and 1<=epoch<=6 and len(report['r4_records'])>=4*(epoch-1),'MIXED_CDF_PREFIX')
    return host_epoch_cdf(np,report['r4_records'][:4*(epoch-1)],e2.initial_cdf())


def mixed_check_epoch_application(np,report):
    import hashlib
    epochs=[v for v in report['operational_rows'] if v['event']=='epoch']
    require(len(epochs)==6,'MIXED_EPOCH_COUNT')
    for j,row in enumerate(epochs,1):
        want=np.asarray(mixed_cdf_from_report(np,report,j),np.float32)
        got=np.asarray(row['extended_applied_cdf'],np.float32)
        require(want.shape==got.shape==(6,12) and np.array_equal(want,got) and
                row['extended_applied_cdf_sha256']==hashlib.sha256(want.tobytes()).hexdigest(),'MIXED_EPOCH_CDF')


def mixed_adjudicate_saved_final(root,out,report,budget,names,file_pin):
    from . import hard30_e2_ledger as el
    mixed_report_link(report,complete=True)
    el.adjudicate_saved_final(out,report,budget,names,
        lambda chunks,epochs:mixed_report_exposure(root,report),file_pin)


def mixed_sync_final_report(path,report):
    import json
    from pathlib import Path
    require(report['status']=='TECHNICAL_PASS','MIXED_FINAL_STATUS')
    mixed_report_link(report,complete=True)
    verify_persisted_receipt(path,report,report['r4_records'][-1])
    require(json.loads(Path(path).read_bytes())==json.loads(json.dumps(report,allow_nan=False)),'MIXED_FINAL_READBACK')


def project_mixed_worker_sources(base,patch):
    """EDIT-FIRST E2 worker/readers with mixed callbacks, no executable authority."""
    import ast
    out=dict(base)
    worker=patch(base['ptr_clear_lat_worker'],(
        ("raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')","raise RuntimeError('SCPHC_R4_MIXED_WORKER_EXECUTION_HELD')"),
        ("'m463_iarl_v1_hard30m_generated'","'m463_iarl_v1_scphc_r4_generated'"),
        ("    chunk_fn=ptr_clear_lat_chunk_callback(jax,np,optax,monitor,r,persist)\n",
         "    chunk_fn=r4_forbidden_legacy_callback\n    r['r4_records']=[];r['clear_chunks']=[];r['clear_epochs']=[]\n"),
        ("    cfg['ext_epoch_fn']=lambda epoch:cdf_for_epoch([z['extended'] for z in r['clear_chunks']],epoch)\n",
         "    ctl,callbacks=held_approved_callback_bundle(root,globals(),np,jax,optax,monitor,r,persist,r4_joystick_source,report_path=out/'report.json')\n    cfg.update(callbacks)\n"),
        ("epoch_application_receipt(np,jax,last_reset,v['env_state'],cdf_for_epoch([z['extended'] for z in r['clear_chunks']],n//4+1))",
         "epoch_application_receipt(np,jax,last_reset,v['env_state'],mixed_cdf_from_report(np,r,n//4+1))"),
        ('    ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)\n','    ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn,callbacks)\n'),
        ("        for name,tree,kind in ((PTR_CLEAR_LAT_POLICY,pending_policy,'policy'),(PTR_CLEAR_LAT_FULL,bundle,'fullstate')):\n",
         "        r4_checkpoint_prefix(r,complete=True)\n        for name,tree,kind in ((PTR_CLEAR_LAT_POLICY,pending_policy,'policy'),(PTR_CLEAR_LAT_FULL,bundle,'fullstate')):\n"),
        ("meta=ptr_clear_lat_checkpoint_meta(auth,r['artifacts'][PTR_CLEAR_LAT_FULL],r['artifacts'][PTR_CLEAR_LAT_POLICY])",
         "meta=mixed_checkpoint_meta(ptr_clear_lat_checkpoint_meta(auth,r['artifacts'][PTR_CLEAR_LAT_FULL],r['artifacts'][PTR_CLEAR_LAT_POLICY]),r)"),
        ("adjudicate_saved_final(out,r,budget,(PTR_CLEAR_LAT_POLICY,PTR_CLEAR_LAT_FULL,PTR_CLEAR_LAT_MANIFEST),ptr_clear_lat_read_ledgers,h4x_file_pin)",
         "r4_adjudicate_saved_final(out,r,budget,(PTR_CLEAR_LAT_POLICY,PTR_CLEAR_LAT_FULL,PTR_CLEAR_LAT_MANIFEST),h4x_file_pin)"),
        ("        ptr_clear_lat_read_complete(out,r,auth)\n        persist()\n",
         "        ptr_clear_lat_read_complete(out,r,auth)\n        persist()\n        mixed_sync_final_report(out/'report.json',r)\n"),
    ))
    final=patch(base['ptr_clear_lat_read_complete'],(
        ("check_epoch_application(np,[z['extended'] for z in r['clear_chunks']],r['operational_rows'])","mixed_check_epoch_application(np,r)"),
        ("exposure=ptr_clear_lat_read_ledgers(r['clear_chunks'],r['clear_epochs'])","exposure=r4_read_report_exposure(r)"),
        ("if manifest!=dict(authorization=auth,","if manifest!=mixed_checkpoint_meta(dict(authorization=auth,"),
        ("h4_resume_forbidden=True):raise RuntimeError('PTR_CLEAR_READER_MANIFEST')",
         "h4_resume_forbidden=True),r):raise RuntimeError('PTR_CLEAR_READER_MANIFEST')"),
    ))
    partial=patch(base['ptr_clear_lat_read_partial'],(
        ("    check_partial_prefix(r.get('clear_chunks',[]),iarl_check_chunk)\n","    prefix=r4_checkpoint_prefix(r)\n"),
        ("return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)",
         "return dict(status='STOP_PARTIAL',budget=budget.snapshot(),r4_prefix=prefix,promotion_authorized=False)"),
    ))
    out.update(ptr_clear_lat_worker=worker,ptr_clear_lat_read_complete=final,ptr_clear_lat_read_partial=partial)
    # The historical supervisor and legacy callback are not a mixed dispatch route.
    out['ptr_clear_lat_runtime_main']="def ptr_clear_lat_runtime_main(argv=None):\n    raise RuntimeError('SCPHC_R4_MIXED_SUPERVISOR_EXECUTION_HELD')\n"
    out['ptr_clear_lat_chunk_callback']="def ptr_clear_lat_chunk_callback(*args,**kwargs):\n    raise RuntimeError('SCPHC_R4_LEGACY_CHUNK_FORBIDDEN')\n"
    for name,marker in (('ptr_clear_lat_worker','SCPHC_R4_MIXED_WORKER_EXECUTION_HELD'),
                        ('ptr_clear_lat_runtime_main','SCPHC_R4_MIXED_SUPERVISOR_EXECUTION_HELD')):
        node=ast.parse(out[name]).body[0]
        body=node.body
        if ast.get_docstring(node) is not None:body=body[1:]
        require(isinstance(body[0],ast.Raise) and ast.unparse(body[0])==f'raise RuntimeError({marker!r})','MIXED_WORKER_HOLD')
    return out


class HeldR4ConstructorContext:
    """Private one-use identity binding. Inherited authorization is still HELD."""
    def __init__(self,root,out,authorize,reservation,type_factory,legacy_chunk):
        self.root,self.out=root,out
        self.authorize,self.reservation,self.type_factory,self.legacy_chunk=authorize,reservation,type_factory,legacy_chunk
        self.config=self.auth=self.environment=self.native_type=self.callbacks=None
        self.failed=False
    def prepare(self,root,out,auth,config):
        require(not self.failed and self.config is None and root==self.root and out==self.out,'CONTEXT_PREPARE')
        self.failed=True
        require(self.authorize(root)==auth,'CONTEXT_AUTH')
        self.reservation(root,out,auth,require_worker=True)
        import copy
        self.auth=copy.deepcopy(auth);self.config=config;self.failed=False
    def _check(self):
        require(not self.failed and self.config is not None and self.authorize(self.root)==self.auth,'CONTEXT_AUTH')
        self.reservation(self.root,self.out,self.auth,require_worker=True)
    def claim(self,environment,config):
        self._check()
        require(self.native_type is not None and type(environment) is self.native_type and self.environment is None and config is self.config,'CONTEXT_CLAIM')
        self.environment=environment
    def make_environment(self,config):
        self._check()
        require(config is self.config and self.environment is None and self.native_type is None,'CONTEXT_ENV')
        try:
            self.native_type=self.type_factory(claim=self.claim)
            env=self.native_type(config=config)
            require(type(env) is self.native_type and self.environment is env,'CONTEXT_ENV_ID')
            return env
        except BaseException:
            self.failed=True
            raise
    def bind_callbacks(self,environment,audit,abort,legacy_chunk,callbacks):
        self._check()
        required={'r4_prepare_fn','r4_collect_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn'}
        require(environment is self.environment and environment is not None and self.callbacks is None and legacy_chunk is self.legacy_chunk and getattr(audit,'ptr_auth',None)==self.auth and set(callbacks)==required and all(callable(x) for x in (audit,abort,*callbacks.values())),'CONTEXT_CALLBACK')
        self.callbacks=(audit,abort,legacy_chunk,dict(callbacks))


def held_mixed_worker_namespace(root,joystick_source):
    """Private namespace, with M37 typed restore and every execution HOLD intact."""
    from functools import partial
    from pathlib import Path
    from . import hard30_e2_ledger as el,scphc_r3_binding as rb
    import m463_push_ppo_train as trainer
    require(trainer.ssrpc_static_no_native(),'MIXED_NAMESPACE_PREIMPORT')
    ns=rb.held_worker_namespace(root,rb.initial_levels())
    sources=project_mixed_worker_sources(el.held_worker_sources(root),rb.patch)
    ln,tn=bind_approved_legacy_reader(root)
    q=rb.numerical_contract()
    output='m463_runs/m470_h4_iarl_v1_scphc_r4'
    def spec():
        return dict(id='H4-IARL-V1-SCPHC-R4',arm='cand',output=output,rollouts=q['rollouts'],
                    budget=q['budget'],parent_sha256=q['parent_sha256'],promotion_authorized=False)
    def forbidden(*args,**kwargs):
        raise RuntimeError('SCPHC_R4_LEGACY_CHUNK_FORBIDDEN')
    context=HeldR4ConstructorContext(Path(root).resolve(),Path(root).resolve()/output,
        ns['ptr_clear_lat_authorization'],ns['ptr_clear_lat_reservation'],partial(held_approved_native_type,root),forbidden)
    ns.update(PTR_CLEAR_LAT_OUT=Path(output),PTR_CLEAR_LAT_ROLE='IARL_V1_SCPHC_R4_CHILD_ROLE',
              PTR_CLEAR_LAT_BOOT='IARL_V1_SCPHC_R4_BOOTSTRAP_SHA256',ptr_clear_lat_spec=spec,
              ptr_clear_lat_guarded_generated_source=generated_approved_held_source,
              ptr_clear_lat_project_state=approved_project_state,ptr_clear_lat_make_environment=context.make_environment,
              ptr_clear_lat_prepare_environment=context.prepare,ptr_clear_lat_bind_callbacks=context.bind_callbacks,
              r4_constructor_context=context,r4_native_type_factory=context.type_factory,
              r4_joystick_source=joystick_source,held_approved_callback_bundle=held_approved_callback_bundle,
              r4_forbidden_legacy_callback=forbidden,mixed_cdf_from_report=mixed_cdf_from_report,
              mixed_check_epoch_application=mixed_check_epoch_application,mixed_checkpoint_meta=mixed_checkpoint_meta,
              mixed_sync_final_report=mixed_sync_final_report,r4_checkpoint_prefix=partial(mixed_verified_prefix,root),
              r4_read_report_exposure=partial(mixed_report_exposure,root),
              r4_adjudicate_saved_final=partial(mixed_adjudicate_saved_final,root),
              audit_coverage=tn['audit_coverage'],ptr_clear_check_rows=tn['ptr_clear_check_rows'],
              ptr_clear_epoch_audit=tn['ptr_clear_epoch_audit'],iarl_check_chunk=ln['check_chunk'])
    for name,code in sources.items():exec(compile(code,'<R4 held '+name+'>','exec'),ns)
    require(all(ns[k].__globals__ is ns for k in sources) and trainer.ssrpc_static_no_native(),'MIXED_NAMESPACE_POSTIMPORT')
    return ns,sources
