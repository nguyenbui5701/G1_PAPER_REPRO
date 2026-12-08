"""R4-A held temporal reference. No JAX, native calls, PPO or dispatch.
R3 exposure ledger is independent; this sidecar never changes sampling or safety.
"""
EPOCH_STEPS = 608
CHUNK_STEPS = (160, 160, 160, 128)
LANES = 8192
CELLS = tuple((p, m) for p in (2, 3, 4, 5)
              for m in (range(6, 12) if p == 3 else range(6)))
# R3 outcome/column ordering, kept for exact projection to historical counts.
PENDING, SAFE, UNSAFE, OTHER, TERMINAL, INVALID, CENSORED, NONEXPOSED, INACTIVE = range(9)
FIELDS = ('assigned', 'exposed', 'nonexposed', 'safe', 'live_unsafe',
          'live_other', 'terminal', 'invalid', 'censored')
SHAPE = (24, 6, 2, 2, 2)  # cell, level, chronological half, lane cohort, eligibility


def require(ok, reason):
    if not bool(ok):
        raise ValueError('SCPHC_R4A_' + reason)


def required_steps(profile):
    require(type(profile) is int and 2 <= profile <= 5, 'PROFILE')
    return 485 if profile == 4 else 447


def assignment_metadata(xp, tick, lane, profile, remaining):
    """Zero-based epoch tick and stable global lane ID, no RNG draw.
    remaining = independently witnessed command/episode steps available including
    assignment row; never infer remaining from successful recovery.
    Caller validates clock, lane mapping and remaining against source schedule.
    """
    need = xp.where(profile == 4, 485, 447)
    hard = (profile >= 2) & (profile <= 5)
    cohort = xp.where(hard, lane % 2, -1).astype(xp.int32)
    eligible = hard & (tick >= 0) & (tick + need <= EPOCH_STEPS) & (remaining >= need)
    return cohort, eligible


def _index(p, m, level, half, cohort, eligible):
    require((p, m) in CELLS and 0 <= level < 6 and half in (1, 2)
            and cohort in (0, 1), 'KEY')
    return CELLS.index((p, m)), level, half - 1, cohort, int(eligible)


def _bind_edge(np, edge, witness, lanes):
    old=np.asarray(witness)
    require(old.shape==(288,2) and old.dtype.kind in 'iu' and np.all((old>=0)&(old<=lanes)), 'R3_EDGE_SCHEMA')
    require(int(old.sum())<=lanes and np.array_equal(edge.sum(axis=(3,4)).reshape(288,2),old), 'R3_EDGE_BIND')


def replay_epoch(np, chunks, *, lanes=LANES):
    """Independent host event-witness replay, held fixture only.
    Four chunk dicts: index (1..4), records (ordered event dicts), r3_counts,
    r3_before and r3_after independently committed R3 edge inventories.
    Assignment record: tick,lane,kind='assign',profile,motion,level,remaining.
    Actual push: tick,lane,kind='expose',ordinal (1..3). Closure: tick,lane,
    kind='close',outcome and flags (valid, sync, terminal, timeout, refresh,
    changed, ext_censored). Tail outcome still needs R4-B row witness binding.
    Native provenance/clock/remaining and event extraction are NOT supplied here.
    A complete future extractor must bind these records to actual guarded rows.
    """
    require(type(lanes) is int and 0 < lanes <= LANES and len(chunks) == 4, 'EPOCH')
    pending = {}; total = np.zeros(SHAPE + (9,), np.int64); out = []; start = 0
    for index, (chunk, length) in enumerate(zip(chunks, CHUNK_STEPS), 1):
        require(chunk['index'] == index, 'CHUNK_ORDER')
        stop = start + length; counts = np.zeros_like(total); previous_tick = start
        def edge():
            a = np.zeros(SHAPE + (2,), np.int64)
            for key, assigned, remaining, last, n in pending.values():
                a[key + (int(n > 0),)] += 1
            return a
        before = edge()
        _bind_edge(np,before,chunk['r3_before'],lanes)
        for record in chunk['records']:
            tick, lane, kind = (record[k] for k in ('tick', 'lane', 'kind'))
            require(type(tick) is int and type(lane) is int and start <= tick < stop
                    and previous_tick <= tick and 0 <= lane < lanes, 'CLOCK_LANE')
            previous_tick = tick
            if kind == 'assign':
                require(lane not in pending, 'REASSIGN_PENDING')
                p, m, level, remaining = (record[k] for k in ('profile','motion','level','remaining'))
                require(all(type(v) is int for v in (p,m,level,remaining)) and remaining >= 0, 'ASSIGN_SCHEMA')
                eligible = tick + required_steps(p) <= EPOCH_STEPS and remaining >= required_steps(p)
                key = _index(p,m,level,1 if tick < 320 else 2,lane % 2,eligible)
                pending[lane] = (key, tick, remaining, -1, 0); counts[key + (0,)] += 1
            elif kind == 'expose':
                require(lane in pending, 'EXPOSE_ORDER')
                key, assigned, remaining, last, n = pending[lane]
                limit = 3 if CELLS[key[0]][0] == 4 else 2
                ordinal = record['ordinal']
                require(type(ordinal) is int and ordinal == n+1 <= limit, 'ORDINAL')
                require((240 <= tick-assigned <= 308) if n == 0 else (15 <= tick-last <= 38), 'PUSH_TIMING')
                require(tick-assigned < remaining, 'PUSH_HORIZON')
                pending[lane] = (key, assigned, remaining, tick, ordinal)
                if ordinal == 1: counts[key + (1,)] += 1
            elif kind == 'close':
                require(lane in pending, 'CLOSE_ORDER')
                key, assigned, remaining, last, n = pending.pop(lane); outcome = record['outcome']
                require(type(outcome) is int and outcome in (SAFE,UNSAFE,OTHER,TERMINAL,CENSORED,NONEXPOSED), 'OUTCOME')
                require((n > 0) == (outcome != NONEXPOSED), 'CLOSE_EXPOSURE')
                flags=record['flags']
                keys=('valid','sync','terminal','timeout','refresh','changed','ext_censored')
                require(set(flags)==set(keys) and all(type(flags[k]) is bool for k in keys), 'CLOSE_FLAGS')
                valid,sync,terminal,timeout,refresh,changed,cens=(flags[k] for k in keys)
                # Exact R3 advance precedence; invalid never enters committed ledger.
                require(valid and (sync or refresh or timeout or changed), 'INVALID_ROW')
                if refresh or timeout or changed:
                    want=CENSORED if n else NONEXPOSED
                elif terminal:
                    want=TERMINAL if n else NONEXPOSED
                elif cens:
                    want=CENSORED if n else NONEXPOSED
                else:
                    require(n>0 and outcome in (SAFE,UNSAFE,OTHER),'CLOSE_CAUSE')
                    want=outcome  # R4-B must independently reconstruct tail classification.
                require(outcome==want,'CLOSE_CAUSE')
                if outcome in (SAFE,UNSAFE,OTHER):
                    limit = 3 if CELLS[key[0]][0] == 4 else 2
                    require(n == limit and tick == last+100 and tick-assigned < remaining, 'RECOVERY_TAIL')
                counts[key + ({NONEXPOSED:2,SAFE:3,UNSAFE:4,OTHER:5,TERMINAL:6,CENSORED:8}[outcome],)] += 1
            else:
                raise ValueError('SCPHC_R4A_EVENT_KIND')
        after = edge(); _bind_edge(np,after,chunk['r3_after'],lanes)
        old = np.asarray(chunk['r3_counts'])
        require(old.shape == (288,9) and old.dtype.kind in 'iu' and np.all((old>=0)&(old<=length*lanes)) and not np.any(old[:,7]), 'R3_SCHEMA')
        require(np.array_equal(counts.sum(axis=(3,4)).reshape(288,9), old), 'R3_PROJECTION')
        a,e,no,s,u,o,t,iv,c = np.moveaxis(counts,-1,0)
        require(np.array_equal(before[...,0]+a,e+no+after[...,0]), 'UNEXPOSED_BALANCE')
        require(np.array_equal(before[...,1]+e,s+u+o+t+iv+c+after[...,1]), 'EXPOSED_BALANCE')
        total += counts; out.append(dict(index=index,counts=counts,before=before,after=after)); start=stop
    return dict(chunks=out,counts=total,pending=out[-1]['after'])


def progression_inputs(np, replay, active):
    """Eligible only; retain late counts in replay. Do not authorize progression.
    R4-B calibration and R4-C decision integration deliberately not implemented.
    """
    require(set(active)==set(CELLS) and all(type(v) is int and 0<=v<5 for v in active.values()), 'ACTIVE')
    counts = replay['counts'].sum(axis=2); pending = replay['pending'].sum(axis=2)
    out = {}
    for i,key in enumerate(CELLS):
        level=active[key]; halves=[]
        for cohort in (0,1):
            x=dict(zip(FIELDS,map(int,counts[i,level,cohort,1])))
            x['pending_unexposed'],x['pending_exposed']=map(int,pending[i,level,cohort,1]); halves.append(x)
        out[key]=halves
    return out


def compact_eligible_batch(jax, xp, rows, carry, old_counts, *, start_tick, variant=None):
    """HELD device replay of the R4-A assignment latch from guarded R3 rows.

    Rows are lane-major (global lane order, one device). start_tick is an
    independent controller epoch clock, NOT inferred from recovery outcomes.
    ptr_pre_step is the original Joystick command clock; at a verified R3
    boundary the episode wrapper resets its own clock to zero (1000 horizon).
    Hard command coherence requires ptr_pre_step < 500, so at assignment
    min(1000, max(0,500-ptr_pre_step)) is the usable command horizon.
    Caller must bind actual clock, lane order, boundary, prior carry, original
    command identity and R3 guard, and commit carry only on accepted batch.
    No native extraction, bridge admission or progression authority here.
    """
    i=xp.int32
    fields=('ext_pre_profile','ext_pre_motion','ext_pre_age','ext_pre_count',
            'sc3_pre_level','sc3_pre_half','sc3_pre_outcome','sc3_post_outcome',
            'h4_boundary','m463_event','ptr_pre_step')
    sh=rows[fields[0]].shape
    require(len(sh)==2 and 0<sh[0]<=LANES and 0<sh[1]<=32,'DEVICE_SHAPE')
    start=xp.asarray(start_tick)
    require(start.shape==() and start.dtype==i,'DEVICE_CLOCK')
    require(all(rows[k].shape==sh and rows[k].dtype==i for k in fields),'DEVICE_ROWS')
    require(set(carry)=={'assigned','remaining'} and all(v.shape==sh[:1] and v.dtype==i for v in carry.values()),'DEVICE_CARRY')
    require(old_counts.shape==(288,9) and old_counts.dtype==i,'DEVICE_OLD_COUNTS')
    p,m,age,count,level,half,pre,post,boundary,event,clock=(rows[k] for k in fields)
    b=boundary==1; hard=p>=2
    lane=xp.arange(sh[0],dtype=i)
    ticks=start+xp.arange(sh[1],dtype=i)
    def step(c, z):
        assigned,rem=c
        tick,pp,bb,cc=z
        ishard=pp>=2
        new_assigned=xp.where(bb,xp.where(ishard,tick,-1),assigned).astype(i)
        new_rem=xp.where(bb,xp.where(ishard,xp.maximum(0,500-cc),-1),rem).astype(i)
        return (new_assigned,new_rem),(new_assigned,new_rem)
    end,(a_t,r_t)=jax.lax.scan(step,(carry['assigned'],carry['remaining']),
                              (ticks,p.T,b.T,clock.T))
    assigned,remaining=a_t.T,r_t.T
    need=xp.where(p==4,485,447)
    eligible=hard&(assigned>=0)&(assigned+need<=EPOCH_STEPS)&(remaining>=need)
    valid_motion=xp.where(p==3,(m>=6)&(m<12),(m>=0)&(m<6))
    bad=(start<0)|(start>EPOCH_STEPS-sh[1])
    bad=bad|xp.any((p<0)|(p>5)|~valid_motion|((boundary!=0)&(boundary!=1))|((event!=0)&(event!=1)))
    bad=bad|xp.any(b&hard&(clock<0))
    bad=bad|xp.any(xp.where(hard,(assigned<0)|(assigned>ticks[None,:])|(remaining<0)|(remaining>500)|
                          (age!=ticks[None,:]-assigned)|(level<0)|(level>5)|
                          (half!=xp.where(assigned<320,1,2))|(pre<PENDING)|(pre>NONEXPOSED)|
                          (post<PENDING)|(post>NONEXPOSED),
                          (assigned!=-1)|(remaining!=-1)))
    bad=bad|xp.any((carry['assigned']<-1)|(carry['assigned']>=start)|
                   (carry['remaining']<-1)|(carry['remaining']>500)|
                   ((carry['assigned']==-1)!=(carry['remaining']==-1)))
    bad=bad|((start==0)&xp.any(~b[:,0]))
    cell=xp.clip((p-2)*6+(m%6),0,23)
    idx=(((cell*6+level)*2+half-1)*2+(lane[:,None]%2))*2+eligible.astype(i)
    close=hard&(pre==PENDING)&(post!=PENDING)
    masks=[hard&b,hard&(event==1)&(count==0)]+[close&(post==k) for k in
           (NONEXPOSED,SAFE,UNSAFE,OTHER,TERMINAL,INVALID,CENSORED)]
    def hist(mask):
        return xp.zeros((1152,),i).at[xp.clip(idx.reshape(-1),0,1151)].add(mask.reshape(-1).astype(i))
    counts=xp.stack([hist(mask) for mask in masks],axis=-1).reshape(SHAPE+(9,))
    bad=bad|xp.any(counts.sum(axis=(3,4)).reshape(288,9)!=old_counts)|xp.any(counts[...,7]!=0)
    result={}
    if variant is not None:
        require(variant.shape==sh and variant.dtype==i,'DEVICE_VARIANT_SCHEMA')
        allowed=(variant==0)|((level>=0)&(level<4)&eligible&(((variant==12)&(p==2)&(m==5))|((variant==14)&(p==3)&(m==7))))
        bad=bad|xp.any(~allowed)
        split=partition_histograms(xp,idx,masks,variant,xp.asarray(True))
        bad=bad|xp.any(split.sum(axis=0)!=counts)
        result['identity_counts']=xp.where(bad,xp.zeros_like(split),split)
    return dict(result,bad=bad,counts=xp.where(bad,xp.zeros_like(counts),counts),
                carry={k:xp.where(bad,carry[k],v) for k,v in zip(('assigned','remaining'),end)},
                native_verified=False,production_authorized=False)


def partition_histograms(xp,idx,masks,variant,valid):
    """Separate original and bridge histograms on the same eligibility bins."""
    i=xp.int32
    require(variant.shape==idx.shape and variant.dtype==i,'PARTITION_ID_SCHEMA')
    def hist(mask):
        return xp.zeros((1152,),i).at[xp.clip(idx.reshape(-1),0,1151)].add(mask.reshape(-1).astype(i))
    return xp.stack([xp.stack([hist(mask&kind&valid) for mask in masks],axis=-1).reshape(SHAPE+(9,))
                     for kind in (variant==0,variant!=0)])


def compact_partition_edge(xp,info,carry,variant,*,tick):
    """Pending edges at a batch boundary, from actual post-state and latched assignment.

    tick is the next epoch tick. At epoch reset tick=0, the native carry
    must contain no pending hard episode. No new eligibility is inferred
    from the recovery outcome. The transaction guard owns variant provenance.
    """
    i=xp.int32
    e,z=info['ext_carry'],info['sc3_carry']
    p,m,n=e['profile'],e['motion'],e['count'];l,h,o=z['level'],z['half'],z['outcome']
    assigned,remaining=carry['assigned'],carry['remaining'];sh=p.shape
    require(len(sh)==1 and 0<sh[0]<=LANES and all(v.shape==sh and v.dtype==i for v in (p,m,n,l,h,o,assigned,remaining,variant)), 'PARTITION_EDGE_SCHEMA')
    require(tick.shape==() and tick.dtype==i,'PARTITION_EDGE_CLOCK')
    hard=p>=2;pending=hard&(o==PENDING)
    need=xp.where(p==4,485,447)
    eligible=(assigned>=0)&(assigned+need<=EPOCH_STEPS)&(remaining>=need)
    domain=(p>=0)&(p<=5)&xp.where(p==3,(m>=6)&(m<12),(m>=0)&(m<6))
    identity=(variant==0)|((l>=0)&(l<4)&eligible&(((variant==12)&(p==2)&(m==5))|((variant==14)&(p==3)&(m==7))))
    bad=(tick<0)|(tick>EPOCH_STEPS)|xp.any(~domain)
    bad=bad|xp.any(pending&(~identity|(assigned<0)|(assigned>=tick)|(remaining<0)|(remaining>500)|(l<0)|(l>5)|(h!=xp.where(assigned<320,1,2))|(n<0)|(n>xp.where(p==4,3,2))))
    bad=bad|((tick==0)&xp.any(pending))
    cell=xp.clip((p-2)*6+m%6,0,23)
    idx=(((cell*6+l)*2+h-1)*2+xp.arange(sh[0],dtype=i)%2)*2+eligible.astype(i)
    def hist(mask):
        return xp.zeros((1152,),i).at[xp.clip(idx,0,1151)].add(mask.astype(i))
    edge=xp.stack([xp.stack([hist(pending&kind&mask) for mask in (n==0,n>0)],axis=-1).reshape(SHAPE+(2,)) for kind in (variant==0,variant!=0)])
    return dict(bad=bad,edge=xp.where(bad,xp.zeros_like(edge),edge))


def partition_balance_bad(xp,counts,before,after):
    """Per identity, cell, level, half, lane cohort and eligibility conservation."""
    require(counts.shape==(2,)+SHAPE+(9,) and before.shape==after.shape==(2,)+SHAPE+(2,), 'PARTITION_BALANCE_SCHEMA')
    a,e,no,s,u,o,t,iv,c=(counts[...,j] for j in range(9))
    return xp.any(before[...,0]+a!=e+no+after[...,0])|xp.any(before[...,1]+e!=s+u+o+t+iv+c+after[...,1])|xp.any(iv!=0)
