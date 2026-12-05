"""R6B11 held curriculum and event-relative replay; no runtime admission."""
import numpy as np

LANES,TICKS=128,608
CAP=128*1024**2
SCOPE=dict(lanes=LANES,ticks=TICKS,protected_lanes=64,learning_lanes=64,
           native_steps_max=LANES*TICKS,constructor_calls=1,abstract_reset_traces=1,
           actual_resets=1,probe_optimizer_updates=0,ppo_optimizer_updates=0,
           normalizer_updates=0,production_committed_rollouts=0,watchdog_seconds=3600)
# Prospective numerical contract, not permission to execute.
CONTRACT=dict(easier=[.10,.20],reference=[.20,.30],first_anchor_max_age=60,
              strict_horizon=100,nominal_horizon=500,groups=2,
              required_safe_success_per_motion_group=1,
              required_safe_success_per_tier_group=1)
DENIALS=dict(fit_authorized=False,training_authorized=False,promotion_authorized=False,
             learning_verified=False,production_release_ready=False,causal_effect_verified=False)

def require(ok,key):
    if not bool(ok):
        raise ValueError('CAP1_R6B11_'+key)

def cohorts():
    idx=np.arange(LANES)
    return np.where(idx<64,-1,(idx-64)%2).astype(np.int32),((idx%64//2)%2).astype(np.int32)

def easier_ids():
    from .r6b4_diagnostic import online_identity
    ids,_=online_identity()
    tier,_=cohorts()
    return tuple(i for i,t in zip(ids,tier) if t==0)

def easier(xp,lane):
    return xp.any(lane==xp.asarray(easier_ids(),dtype=xp.int32))

def project_ranges(source):
    """Only alter learning magnitude bounds and their own guard; reversible."""
    pairs=(
        ("    cap_mag=jax.random.uniform(jax.random.fold_in(k_mag,42012),(),dtype=jp.float32,\n"
         "        minval=jp.where(cap_tier==1,jp.float32(.20),jp.float32(.30)),\n"
         "        maxval=jp.where(cap_tier==1,jp.float32(.30),jp.float32(.40)))\n",
         "    cap_easy=cap_learning & (cap_tier==1) & _r6b11_easier(jp,info['cap1_lane'])\n"
         "    cap_low=jp.where(cap_easy,jp.float32(.10),jp.where(cap_tier==1,jp.float32(.20),jp.float32(.30)))\n"
         "    cap_high=jp.where(cap_easy,jp.float32(.20),jp.where(cap_tier==1,jp.float32(.30),jp.float32(.40)))\n"
         "    cap_mag=jax.random.uniform(jax.random.fold_in(k_mag,42012),(),dtype=jp.float32,\n"
         "        minval=cap_low,maxval=cap_high)\n"),
        ("(cap_mag<jp.where(cap_tier==1,jp.float32(.20),jp.float32(.30)))|","(cap_mag<cap_low)|"),
        ("(cap_mag>=jp.where(cap_tier==1,jp.float32(.30),jp.float32(.40)))","(cap_mag>=cap_high)"),
    )
    out=source
    for old,new in pairs:
        require(out.count(old)==1 and new not in out,'SCHEDULER_ANCHOR')
        out=out.replace(old,new,1)
    restored=out
    for old,new in reversed(pairs):
        require(restored.count(new)==1,'SCHEDULER_REVERSE_ANCHOR')
        restored=restored.replace(new,old,1)
    require(restored==source,'SCHEDULER_REVERSE')
    compile(out,'<R6B11 scheduler>','exec')
    return out

def project_scheduler(raw):
    from . import production as p
    return project_ranges(p.r5f_r1_projection(raw))

def unsafe(x):
    return np.logical_or.reduce([x[k] for k in ('joint','ctrl','force','foot','terminal')])

def first_anchors(trace):
    """Row u is observed AFTER action u; anchor u+1 uses no future row.
    First assigned episode, first event, no replacement of failures.
    """
    n=trace['episode'].shape[0]
    require(1<=n<=TICKS and trace['episode'].shape==(n,LANES),'ANCHOR_SHAPE')
    anchors=np.full(LANES,-1,np.int32);events=np.full(LANES,-1,np.int32)
    bad=unsafe(trace)
    for i in range(LANES):
        assigned=np.flatnonzero(trace['assigned'][:,i])
        if not len(assigned):continue
        start=int(assigned[0]);ep=trace['episode'][start,i];motion=trace['motion'][start,i]
        event=-1
        for u in range(start,n):
            if (trace['episode'][u,i]!=ep or (u>start and trace['boundary'][u,i])
                or bad[u,i] or trace['changed'][u,i] or trace['timeout'][u,i]
                or trace['truncation'][u,i] or trace['motion'][u,i]!=motion
                or trace['actor_motion'][u,i]!=motion):break
            if trace['event'][u,i]:
                if event>=0 or trace['repeat'][u,i]:break
                event=u;events[i]=u
            if event<0:continue
            if trace['close_reason'][u,i] or trace['attain'][u,i]&4:break
            age=u-event
            if age==1 and not trace['eligible'][u,i]:break
            if 1<=age<=CONTRACT['first_anchor_max_age'] and trace['eligible'][u,i]:
                anchors[i]=u+1;break
            if age>=CONTRACT['first_anchor_max_age']:break
    return anchors,events

def window_status(trace,lane,event,bad):
    ep=trace['episode'][event,lane];motion=trace['motion'][event,lane]
    for u in range(event,min(event+101,len(trace['episode']))):
        if trace['episode'][u,lane]!=ep or (u>event and trace['boundary'][u,lane]):return 'CENSORED'
        if bad[u,lane]:return 'UNSAFE'
        if (trace['timeout'][u,lane] or trace['truncation'][u,lane] or trace['changed'][u,lane]
            or trace['motion'][u,lane]!=motion or trace['actor_motion'][u,lane]!=motion
            or (u>event and trace['event'][u,lane])):return 'CENSORED'
        if u==event+100:return 'SAFE_WINDOW'
    return 'CENSORED'

def summarize(trace,reader):
    """Reuse frozen strict outcome reader; later unsafe/command break disqualifies success."""
    require(trace['episode'].shape==(TICKS,LANES),'FULL_TRACE')
    rows=reader(trace)['lanes'];require(len(rows)==LANES,'LANES')
    tier,group=cohorts();anchors,anchor_events=first_anchors(trace);bad=unsafe(trace)
    groups={f'{t}:{g}:{m}':dict(assigned=0,reached=0,anchor=0,strict_success=0,
               safe_success=0,unsafe=0,unknown=0,known_incomplete=0,not_reached=0)
            for t in (-1,0,1) for g in (0,1) for m in range(6)}
    detail=[];nominal=[]
    for i,r in enumerate(rows):
        if r['initial_nominal']:
            nominal.append(dict(lane=i,tier=int(tier[i]),group=int(group[i]),motion=r['initial_motion'],
                full=r['nominal_full'],survived=r['nominal_survived'],
                linear_rms=r['linear_rms'],yaw_rms=r['yaw_rms']))
        assigned=np.flatnonzero(trace['assigned'][:,i])
        if tier[i]>=0:
            doses=trace['dose'][trace['event'][:,i],i]
            lo,hi=CONTRACT['easier' if tier[i]==0 else 'reference']
            require(np.all((doses>=np.float32(lo))&(doses<np.float32(hi))) and
                    not trace['repeat'][:,i].any(),'DOSE')
        if not len(assigned):continue
        start=int(assigned[0]);ep=int(trace['episode'][start,i]);m=int(trace['motion'][start,i])
        g=groups[f'{tier[i]}:{group[i]}:{m}'];g['assigned']+=1
        ev=[e for e in r['events'] if e['episode']==ep]
        reached=bool(ev);status=r['first_status']
        require(reached==r['first_reached'],'REACHED')
        event=int(ev[0]['tick']) if reached else -1
        has_anchor=0<=anchors[i]<TICKS
        require(not has_anchor or (reached and anchor_events[i]==event and anchors[i]>event),'ANCHOR_ID')
        g['reached']+=int(reached);g['anchor']+=int(has_anchor)
        window=window_status(trace,i,event,bad) if reached else 'NOT_REACHED'
        require(not reached or status in ('SUCCESS','UNSAFE','INCOMPLETE','CENSORED'),'STRICT_STATUS')
        label=('NOT_REACHED' if not reached else 'UNSAFE' if status=='UNSAFE' or window=='UNSAFE'
               else 'UNKNOWN' if status=='CENSORED' or window=='CENSORED'
               else 'SAFE_SUCCESS' if status=='SUCCESS' and window=='SAFE_WINDOW'
               else 'INCOMPLETE')
        g['strict_success']+=int(status=='SUCCESS')
        g[{'SAFE_SUCCESS':'safe_success','UNSAFE':'unsafe','UNKNOWN':'unknown',
           'INCOMPLETE':'known_incomplete','NOT_REACHED':'not_reached'}[label]]+=1
        detail.append(dict(lane=i,tier=int(tier[i]),group=int(group[i]),motion=m,episode=ep,
             event=event,anchor=int(anchors[i]) if has_anchor else -1,strict=status,
             window=window,label=label,dose=float(ev[0]['dose']) if reached else None,
             direction=int(ev[0]['direction']) if reached else None,
             phase=int(ev[0]['phase']) if reached else None))
    for g in groups.values():
        require(g['assigned']==sum(g[k] for k in ('safe_success','unsafe','unknown','known_incomplete','not_reached'))
                and g['reached']==g['assigned']-g['not_reached'] and g['anchor']<=g['reached'],'CONSERVATION')
    successes=[r for r in detail if r['tier']>=0 and r['label']=='SAFE_SUCCESS' and r['anchor']>=0]
    mg={f'{g}:{m}':sum(r['group']==g and r['motion']==m for r in successes)
        for g in (0,1) for m in range(6)}
    tg={f'{t}:{g}':sum(r['tier']==t and r['group']==g for r in successes)
        for t in (0,1) for g in (0,1)}
    floor=(min(mg.values())>=CONTRACT['required_safe_success_per_motion_group'] and
           min(tg.values())>=CONTRACT['required_safe_success_per_tier_group'])
    return dict(status='FEASIBLE_SUPPORT_DIRECTIONAL_ONLY' if floor else 'FEASIBLE_SUPPORT_HOLD',
                diagnostic_floor_met=bool(floor),groups=groups,rows=detail,nominal=nominal,
                motion_group_safe_anchors=mg,tier_group_safe_anchors=tg,
                physical_transitions=LANES*TICKS,D01=False,D02=False,D03=False,D04=False,**DENIALS)

def runtime(*args,**kwargs):
    raise RuntimeError('CAP1_R6B11_NATIVE_ADMISSION_HOLD')
