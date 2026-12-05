"""Held CAP1 action-sequence diagnostic. No simulator, fit or optimizer entrypoint."""
import numpy as np

CHECKPOINTS = (32, 64, 96, 128, 160, 192, 224)
LANES, TAIL, INTERVENTION = 128, 100, 8
AGE_BINS = ((0, 10), (11, 30), (31, 60))
SCOPE = dict(lanes=LANES, prefix_ticks=CHECKPOINTS[-1], forks_max=len(CHECKPOINTS),
             tail_ticks=TAIL, intervention_ticks=INTERVENTION, duplicate_ticks_per_fork=1,
             native_steps_max=LANES*(CHECKPOINTS[-1]+len(CHECKPOINTS)*(2*TAIL+1)),
             constructor_calls=1, abstract_reset_traces=1, actual_resets=1,
             probe_optimizer_updates=0, ppo_optimizer_updates=0, normalizer_updates=0,
             production_committed_rollouts=0, watchdog_seconds=3600)
DENIALS = dict(fit_authorized=False, training_authorized=False, promotion_authorized=False,
               learning_verified=False, production_release_ready=False, causal_effect_verified=False)
SAFETY = ('joint', 'ctrl', 'force', 'foot', 'terminal')
OUTCOMES = ('SUCCESS', 'INCOMPLETE', 'UNSAFE', 'CENSORED')


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_R6B10_'+key)


def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def unsafe(x):
    return np.logical_or.reduce([x[k] for k in SAFETY])


def select(prefix, used, validate):
    """Only prefix ending BEFORE the sampled intervention; no arm access.

    One first-episode anchor per lane over all slots. Preassigned recovery age
    bins and nominal slot; empty cells stay empty, never backfilled.
    """
    tick = prefix['episode'].shape[0]
    require(tick in CHECKPOINTS and used.shape == (LANES,) and used.dtype == np.bool_, 'SELECTION')
    validate(prefix)
    idx = np.arange(LANES)
    role_index = idx % 64
    clean = (~prefix['boundary'][1:].any(0) & ~prefix['terminal'].any(0)
             & ~prefix['truncation'].any(0) & ~prefix['timeout'].any(0)
             & ~prefix['changed'].any(0) & (prefix['motion']==prefix['motion'][0]).all(0)
             & (prefix['motion']==prefix['actor_motion']).all(0))
    bad = unsafe(prefix)
    nominal = (clean & ~used & prefix['nominal'].all(0) & ~prefix['event'].any(0)
               & ~bad.any(0) & (role_index % len(CHECKPOINTS)==CHECKPOINTS.index(tick)))
    kind = np.full(LANES, -1, np.int32)
    event_tick = np.full(LANES, -1, np.int32)
    kind[nominal] = 0
    for i in np.flatnonzero(clean & ~used & prefix['assigned'][0]):
        event = np.flatnonzero(prefix['event'][:, i])
        if len(event) != 1:
            continue
        t = int(event[0]); age = tick-1-t
        lo, hi = AGE_BINS[role_index[i] % len(AGE_BINS)]
        if (lo <= age <= hi and not prefix['repeat'][t,i] and not bad[t:,i].any()
                and not np.any(prefix['attain'][t:,i] & 4)
                and not np.any(prefix['close_reason'][t:,i])
                and (age == 0 or prefix['eligible'][t+1,i])
                and (age == 0 or prefix['eligible'][-1,i])):
            kind[i] = 1; event_tick[i] = t
    return kind, event_tick


def key_tags(slot, step):
    """Fold tags within an independently named fork RNG stream, not native RNG."""
    require(type(slot) is int and 0 <= slot < len(CHECKPOINTS)
            and type(step) is int and 0 <= step < TAIL, 'KEY_INDEX')
    base = 1000 + slot*3*TAIL + step*3
    return (base, base+1) if step < INTERVENTION else (base+2, base+2)


def tail_status(trace, lane, episode, motion):
    bad = unsafe(trace)
    for t in range(TAIL):
        if trace['boundary'][t,lane] or trace['episode'][t,lane] != episode:
            return 'CENSORED', t, None
        if bad[t,lane]:
            return 'UNSAFE', t, '+'.join(k for k in SAFETY if trace[k][t,lane])
        if (trace['timeout'][t,lane] or trace['changed'][t,lane] or trace['truncation'][t,lane]
                or trace['event'][t,lane] or trace['motion'][t,lane] != motion
                or trace['actor_motion'][t,lane] != motion):
            return 'CENSORED', t, None
    return 'SAFE_WINDOW', TAIL, None


def summarize(prefix, arms, kind, event_tick, reader):
    """Frozen strict reader supplied by exact source adapter; no alternate PASS."""
    require(len(arms)==2 and kind.shape==event_tick.shape==(LANES,)
            and kind.dtype==event_tick.dtype==np.int32 and np.isin(kind,(-1,0,1)).all(), 'SUMMARY')
    full = [{k:np.concatenate((prefix[k], a[k])) for k in prefix} for a in arms]
    require(all(a['episode'].shape==(TAIL,LANES) for a in arms), 'TAIL')
    outcomes = [reader(x)['lanes'] for x in full]
    require(all(len(x)==LANES for x in outcomes), 'OUTCOME_COUNT')
    rows = []
    for i in np.flatnonzero(kind >= 0):
        motion = int(prefix['motion'][-1,i]); ep = int(prefix['episode'][-1,i]); t = int(event_tick[i])
        tails = [tail_status(a,i,ep,motion) for a in arms]
        strict = [x[i]['first_status'] for x in outcomes] if kind[i]==1 else [x[0] for x in tails]
        require((kind[i]==0 and t==-1) or (kind[i]==1 and 0<=t<len(prefix['episode'])
                and prefix['event'][t,i] and all(s in OUTCOMES for s in strict)), 'ANCHOR_OUTCOME')
        tracking = None
        if all(x[0]=='SAFE_WINDOW' for x in tails):
            tracking = [[float(np.sqrt(np.mean(a[k][:,i].astype(np.float64)**2)))
                         for k in ('linear_error','yaw_error')] for a in arms]
        # Censored is unknown, not a failed contrast; keep its denominator.
        useful = [None if s=='CENSORED' or x[0]=='CENSORED' else
                  s=='SUCCESS' and x[0]=='SAFE_WINDOW' for s,x in zip(strict,tails)] if kind[i]==1 else None
        rows.append(dict(lane=int(i), role=int(i>=64), partition=(int(i)%64//3)%2,
                         motion=motion, kind=int(kind[i]), episode=ep, fork=len(prefix['episode']),
                         event_tick=t, event_age=None if t<0 else len(prefix['episode'])-1-t,
                         phase=None if t<0 else int(prefix['phase'][t,i]), strict=strict,
                         tails=tails, safe_success=useful, matched_tracking=tracking))
    require(len(rows)==int((kind>=0).sum()), 'CONSERVATION')
    return rows


def census(rows):
    require(len({r['lane'] for r in rows})==len(rows), 'DUPLICATE_LANE')
    groups = {f'{k}:{m}:{r}:{b}:{p}':dict(attempted=0,strict={},safe_success_discordant=0,utility_unknown=0)
              for k in (0,1) for m in range(6) for r in (0,1)
              for b in ((-1,) if k==0 else range(3)) for p in (0,1)}
    for row in rows:
        age=row['event_age']; b=-1 if age is None else next(i for i,(lo,hi) in enumerate(AGE_BINS) if lo<=age<=hi)
        g=groups[f"{row['kind']}:{row['motion']}:{row['role']}:{b}:{row['partition']}"]
        pair=':'.join(row['strict']); g['attempted']+=1; g['strict'][pair]=g['strict'].get(pair,0)+1
        if row['safe_success'] is not None:
            if None in row['safe_success']:
                g['utility_unknown']+=1
            else:
                g['safe_success_discordant']+=int(row['safe_success'][0]!=row['safe_success'][1])
    require(sum(g['attempted'] for g in groups.values())==len(rows),'CENSUS')
    return dict(groups=groups,selected=len(rows),unselected=LANES-len(rows),
                recovery=sum(r['kind']==1 for r in rows),nominal=sum(r['kind']==0 for r in rows),
                empty_groups=sum(g['attempted']==0 for g in groups.values()),
                safe_success_discordant=sum(g['safe_success_discordant'] for g in groups.values()),
                utility_unknown=sum(g['utility_unknown'] for g in groups.values()),
                status='ACTION_SEQUENCE_DIAGNOSTIC_HOLD',D01=False,D02=False,D03=False,D04=False,**DENIALS)


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B10_NATIVE_ADMISSION_HOLD')
