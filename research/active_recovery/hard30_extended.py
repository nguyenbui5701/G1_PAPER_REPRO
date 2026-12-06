"""Held experience kernels; no native binding or runtime authorization."""
import math
import struct

COMMANDS = ((0.,0.,0.),(.2,0.,0.),(.6,0.,0.),(.4,0.,.8),
            (.4,0.,-.8),(0.,.35,0.),(-.2,0.,0.),(0.,-.35,0.),
            (.3,.2,0.),(.3,-.2,0.),(0.,0.,.8),(0.,0.,-.8))
# 0/1 remain nominal/ordinary; 2..5 partition the old hard stratum.
PROFILES = ('nominal','ordinary','lateral_double','complex','multi','adaptive')
FRACTIONS = (.20,.48,.16,.08,.04,.04)
MOTIONS = {2: tuple(range(6)), 3: tuple(range(6,12)),
           4: tuple(range(6)), 5: tuple(range(6))}
MIN_RESOLVED = 32


def require(ok, label):
    if not ok:
        raise RuntimeError('HARD30_EXT_' + label)


def profile(xp, boundary, group, old, draw):
    """Independent uniform draw ONLY partitions group 2. Latch at boundary."""
    selected = xp.where(draw < .50, 2, xp.where(draw < .75, 3,
                        xp.where(draw < .875, 4, 5)))
    return xp.where(boundary, xp.where(group == 2, selected, group), old).astype(xp.int32)


def base_group(xp, p):
    return xp.minimum(p, 2).astype(xp.int32)


def epoch_cdf(resolved, failed):
    """Host-only prospective weights; exact completed-cell inventory, no DEV."""
    keys = {(p,m) for p,ms in MOTIONS.items() for m in ms}
    require(set(resolved) == set(failed) == keys, 'CELL_KEYS')
    out = []
    for p in range(6):
        ms = MOTIONS.get(p, tuple(range(6)))
        weights = [0.] * len(COMMANDS)
        for m in ms:
            n, f = (resolved[p,m],failed[p,m]) if p >= 2 else (0,0)
            require(type(n) is int and type(f) is int and 0 <= f <= n, 'CELL_COUNTS')
            # Keep every declared motion reachable. Stand/fast/turn emphasis.
            base = 2. if p in (2,4,5) and m in (0,2,3,4) else 1.
            rate = (f+1)/(n+2) if n >= MIN_RESOLVED else .5
            weights[m] = base*(1.+rate)
        total = sum(weights); acc = 0.; cdf = []
        for w in weights:
            acc += w/total
            cdf.append(min(acc, 1.))
        for i in range(ms[-1], len(COMMANDS)):
            cdf[i] = 1.
        out.append(tuple(cdf))
    return tuple(out)


def motion(xp, p, legacy_id, draw, cdf):
    """Input draw is independent of the original command RNG; no alias IDs."""
    row = xp.asarray(cdf, xp.float32)[p]
    draw = xp.asarray(draw,xp.float32)
    chosen = xp.sum(draw[...,None] >= row, axis=-1).astype(xp.int32)
    return xp.where(p >= 2, chosen, legacy_id).astype(xp.int32)


def command(xp, motion_id):
    return xp.asarray(COMMANDS,xp.float32)[motion_id]


def push_limit(xp, p, ordinary_limit):
    return xp.where(p == 4, 3, xp.where(p >= 2, 2, ordinary_limit)).astype(xp.int32)


def next_direction(xp, p, executed, count_before, old, draw_direction):
    """Change direction only after an actual first/second multi event."""
    return xp.where((p == 4)&executed&(count_before < 2),draw_direction,old).astype(xp.int32)


def ready(xp, p, age, due, count, matched, live, valid, risk, risk_valid):
    """Causal prestate eligibility. Invalid adaptive risk never triggers a push."""
    adaptive = (p == 5)&(count > 0)
    deadline = age == due+8
    high = risk_valid & xp.isfinite(risk) & (risk >= .6) & (risk <= 1.)
    permitted = xp.where(adaptive, risk_valid & xp.isfinite(risk) & (risk >= 0.) & (risk <= 1.) & (high | deadline), matched | deadline)
    return (p >= 2) & (p <= 5) & live & valid & (age >= due) & (age <= due+8) & permitted & (count >= 0) & (count < push_limit(xp,p,2))


def magnitude(xp, count, first, later):
    upper = xp.nextafter(xp.asarray(.60,xp.float32),xp.asarray(0.,xp.float32))
    return xp.minimum(xp.where(count == 0, first, later),upper).astype(xp.float32)


def check_scenario(p, motion_id, first_due, directions, gaps, magnitudes):
    """Host scenario descriptor. Reexecute with current policy, NOT old rows."""
    require(type(p) is int and p in MOTIONS and type(motion_id) is int and motion_id in MOTIONS[p], 'SCENARIO_MOTION')
    n = 3 if p == 4 else 2
    require(type(first_due) is int and 240 <= first_due <= 300, 'SCENARIO_DUE')
    require(len(directions) == len(magnitudes) == n and len(gaps) == n-1, 'SCENARIO_LENGTH')
    require(all(type(d) is int and 0 <= d < 6 for d in directions) and directions[0] in (2,3), 'SCENARIO_DIRECTION')
    require(p == 4 or len(set(directions)) == 1, 'SCENARIO_DIRECTION_CHANGE')
    require(all(type(g) is int and 15 <= g <= 30 for g in gaps), 'SCENARIO_GAP')
    # Compare actual float32 endpoints, not a Python decimal lower bound.
    f32=lambda v:struct.unpack("f",struct.pack("f",v))[0]
    require(all(type(v) in (float,int) and math.isfinite(v) and 0 <= v < .60 and f32(.45 if i == 0 else .35) <= f32(v) < f32(.60) for i,v in enumerate(magnitudes)), 'SCENARIO_MAG')
    return True


def check_events(p, motion_id, first_due, directions, gaps, magnitudes, ticks):
    """An actual event prefix may be empty/short (terminal or expiry)."""
    check_scenario(p,motion_id,first_due,directions,gaps,magnitudes)
    require(len(ticks) <= len(directions), 'EVENT_COUNT')
    for i,t in enumerate(ticks):
        due = first_due if i == 0 else ticks[i-1]+gaps[i-1]
        require(type(t) is int and due <= t <= due+8, 'EVENT_TICK')
    return True


def replay_descriptor(seed, p, motion_id, first_due, directions, gaps, magnitudes):
    """Scenario provenance only; never a claim of exact physical-state replay."""
    require(type(seed) is int and 0 <= seed < 2**32, 'SCENARIO_SEED')
    check_scenario(p,motion_id,first_due,directions,gaps,magnitudes)
    return dict(seed=seed,profile=p,motion_id=motion_id,first_due=first_due,
                directions=tuple(directions),gaps=tuple(gaps),magnitudes=tuple(magnitudes))


# E2 held integration primitives. No source/native dispatch from these helpers.
# All lifecycle fields have a fixed scalar int32 shape per lane.
LIVE, SUCCESS, FAILED, CENSORED = range(4)
CARRY = ('profile','motion','age','count','due','last','outcome','direction')
WITNESS = ('ordinal','assigned','executed','closed','outcome','actual_direction','bad')


def validate_cdf(cdf):
    """Host-side fail-closed CDF validation before conversion to device arrays."""
    require(len(cdf)==6, 'CDF_ROWS')
    for p,row in enumerate(cdf):
        ms=MOTIONS.get(p,tuple(range(6)))
        require(len(row)==12 and all(math.isfinite(v) and 0<=v<=1 for v in row), 'CDF_VALUES')
        prev=0.
        for m,v in enumerate(row):
            require(v>prev if m in ms else v==prev,'CDF_SUPPORT')
            prev=v
        require(prev==1.,'CDF_END')
    return True


def selection_valid(xp,p,m,draw):
    return (p>=0)&(p<6)&xp.isfinite(draw)&(draw>=0)&(draw<1)&xp.where(p==3,(m>=6)&(m<12),(m>=0)&(m<6))


def deliver_command(xp,p,m,native,actor,critic):
    """Before-policy hard-lane command bridge; never overwrite cached first_obs.

    Caller must prove boundary assignment and baseline-shadow restoration when
    switching hard->ordinary. This function does not perform native reset.
    """
    require(native.shape[-1:]==(3,) and actor.shape[-1]>=12 and critic.shape[-1]>=12,'COMMAND_SHAPE')
    require(native.dtype==actor.dtype==critic.dtype==xp.float32,'COMMAND_DTYPE')
    good=selection_valid(xp,p,m,xp.zeros_like(m,dtype=xp.float32))
    hard=(p>=2)&good
    u=xp.where(hard[...,None],command(xp,xp.clip(m,0,11)),native)
    def obs(v):
        cmd=xp.where(hard[...,None],u,v[...,9:12])
        return xp.concatenate((v[...,:9],cmd,v[...,12:]),axis=-1)
    return u,obs(actor),obs(critic),good


def begin(xp,p,m,due,direction=2):
    """Hard-profile start; first pending ordinal is 1, age starts at zero."""
    i=xp.int32
    p,m,due,direction=xp.broadcast_arrays(*(xp.asarray(v,i) for v in (p,m,due,direction)))
    zero=lambda:xp.zeros_like(p,dtype=i)
    return dict(profile=p,motion=m,age=zero(),count=zero(),due=due,last=zero()-1,outcome=zero(),direction=direction)


def plan_row(xp,s,*,matched,live,coherent,risk,risk_valid):
    """Causal scheduling decision, before the single native step."""
    p=s['profile']; age=s['age']; count=s['count']; due=s['due']
    matched,live,coherent,risk_valid=(xp.asarray(v,dtype=xp.bool_) for v in (matched,live,coherent,risk_valid))
    limit=push_limit(xp,p,2)
    pending=(s['outcome']==LIVE)&(count<limit)&(due>=0)
    event=pending&ready(xp,p,age,due,count,matched,live,coherent,risk,risk_valid)
    expire=pending&~event&(age>=due+8)
    return dict(event=event,expire=expire,ordinal=xp.where(pending,count+1,0).astype(xp.int32),pending=pending,direction=s['direction'])


def finish_row(xp,s,plan,*,actual,gap,terminal,timeout,coherent,refresh,actual_direction=None,draw_direction=None):
    """Consume real event once; schedule next only if a live row executed.

    Failure/success labels are survival-based sampling outcomes, NOT V1 H credit.
    A native terminal after exposure is failure unless censored by timeout or
    command change. Before any exposure terminal is censored. A completed
    outcome is latched until real reset. No reward/physics modification.
    """
    i=xp.int32;p=s['profile'];age=s['age'];count=s['count'];due=s['due'];old=s['outcome']
    actual,terminal,timeout,coherent,refresh=(xp.asarray(v,dtype=xp.bool_) for v in (actual,terminal,timeout,coherent,refresh))
    limit=push_limit(xp,p,2); active=old==LIVE; e=actual&active
    new_count=count+e.astype(i)
    last=xp.where(e,age,s['last'])
    censor=active&(timeout|refresh|~coherent|(terminal&(new_count==0)))
    fail=active&~censor&terminal&(new_count>0)
    censor=censor|(active&~fail&plan['expire'])
    success=active&~censor&~terminal&(new_count==limit)&(last>=0)&(age-last>=100)
    outcome=xp.where(censor,CENSORED,xp.where(fail,FAILED,xp.where(success,SUCCESS,old))).astype(i)
    resolved=active&(outcome!=LIVE)
    assigned=e&(new_count<limit)&~resolved
    pending_close=plan['pending']&~e&resolved
    next_due=xp.where(assigned,age+gap,xp.where(e|resolved,-1,due)).astype(i)
    valid_profile=(p>=2)&(p<=5)&selection_valid(xp,p,s['motion'],xp.zeros_like(age,dtype=xp.float32))
    bad=(~valid_profile)|(count<0)|(count>limit)|(old<LIVE)|(old>CENSORED)|(age<0)
    bad=bad|((actual!=plan['event']))|(e&(~plan['pending']))|(assigned&((gap<15)|(gap>30)))
    bad=bad|((count==0)!=(s['last']==-1))|((old!=LIVE)&(due!=-1))
    bad=bad|((count>0)&((s['last']<240)|(s['last']>=age)))
    bad=bad|(active&(count>0)&(count<limit)&((due-s['last']<15)|(due-s['last']>30)))
    bad=bad|(active&((count<limit)!=(due>=0)))|(active&(count==0)&((due<240)|(due>300)))
    bad=bad|(plan['pending']&(plan['ordinal']!=count+1))
    direction=s['direction']
    actual_direction=direction if actual_direction is None else xp.asarray(actual_direction,i)
    draw_direction=direction if draw_direction is None else xp.asarray(draw_direction,i)
    bad=bad|((old!=LIVE)&plan['event'])|(direction<0)|(direction>=6)|((count==0)&(direction!=2)&(direction!=3))
    bad=bad|(plan['direction']!=direction)|(e&(actual_direction!=direction))|(assigned&(p==4)&((draw_direction<0)|(draw_direction>=6)))
    d=next_direction(xp,p,assigned,count,direction,draw_direction)
    nxt=dict(s,age=(age+1).astype(i),count=new_count.astype(i),last=last.astype(i),due=next_due,outcome=outcome,direction=d)
    row=dict(ordinal=xp.where(e,count+1,0).astype(i),assigned=xp.where(assigned,new_count+1,0).astype(i),
             executed=xp.where(e,count+1,0).astype(i),closed=xp.where(pending_close,count+1,0).astype(i),
             outcome=xp.where(resolved,outcome,LIVE).astype(i),actual_direction=xp.where(e,actual_direction,-1).astype(i),bad=bad)
    return nxt,row


def host_reset_pending(s):
    """Host-side edge: censor unresolved lane and close its actual pending slot."""
    require(all(type(s[k]) is int for k in CARRY),'RESET_SCHEMA')
    p,m,count,outcome,due=(s[k] for k in ('profile','motion','count','outcome','due'))
    require(p in MOTIONS and m in MOTIONS[p] and 0<=count<=(3 if p==4 else 2) and outcome in range(4) and 0<=s['direction']<6,'RESET_STATE')
    require((due>=0)==(outcome==LIVE and count<(3 if p==4 else 2)),'RESET_PENDING')
    return dict(closed=count+1 if due>=0 else 0,outcome=CENSORED if outcome==LIVE else LIVE)


def cell_counts(xp,p,m,outcome,valid):
    """Compact committed PPO row reduction; rejected batches emit zero counts."""
    out={}
    for q,ms in MOTIONS.items():
        for j in ms:
            for name,k in (('success',SUCCESS),('failed',FAILED),('censored',CENSORED)):
                out[f'{q}_{j}_{name}']=xp.where(valid,xp.sum(((p==q)&(m==j)&(outcome==k)).astype(xp.int32)),xp.int32(0))
    return out


def check_ordinal_chunk(row,cap,previous=None):
    """Independent pending-slot conservation across committed chunk edges."""
    fields=('before','assigned','executed','closed','after')
    require(set(row)==set(fields),'ORDINAL_KEYS')
    for k in fields:
        v=row[k];limit=8192 if k in ('before','after') else cap
        require(len(v)==3 and all(type(n) is int and 0<=n<=limit for n in v) and sum(v)<=limit,'ORDINAL_COUNTS '+k)
    if previous is not None:require(tuple(row['before'])==tuple(previous),'ORDINAL_CARRY')
    for i in range(3):
        require(row['before'][i]+row['assigned'][i]==row['executed'][i]+row['closed'][i]+row['after'][i],'ORDINAL_CONSERVATION')
        if i:require(row['assigned'][i]<=row['executed'][i-1],'ORDINAL_ASSIGNMENT')
    return tuple(row['after'])


def epoch_weights(chunks,epoch):
    """Independent host reader: exact preceding committed four chunks only.

    Requires producer to attest committed rows and independently checked
    lifecycle. It does not create that evidence or accept DEV counts.
    """
    require(type(epoch) is int and 1<=epoch<=6 and len(chunks)==4,'EPOCH_INDEX')
    keys={(p,m) for p,ms in MOTIONS.items() for m in ms}
    fields={f'{p}_{m}_{k}' for p,m in keys for k in ('success','failed','censored')}
    total=dict.fromkeys(fields,0);pending=(0,0,0);first_assigned=first_executed=final_events=0
    for j,row in enumerate(chunks):
        require(set(row)=={'epoch','chunk','source','committed','lifecycle_verified','counts','ordinal'} and type(row['epoch']) is int and type(row['chunk']) is int and row['epoch']==epoch and row['chunk']==(epoch-1)*4+j+1 and row['source']=='TRAIN' and row['committed'] is True and row['lifecycle_verified'] is True,'EPOCH_PROVENANCE')
        z=row['counts'];cap=(5,5,5,4)[j]*262144
        require(set(z)==fields and all(type(v) is int and 0<=v<=cap for v in z.values()) and sum(z.values())<=cap,'EPOCH_COUNTS')
        o=row['ordinal'];pending=check_ordinal_chunk(o,cap,pending)
        first_assigned+=o['assigned'][0];first_executed+=o['executed'][0];final_events+=sum(o['executed'][1:])
        for k,v in z.items():total[k]+=v
    failed={(p,m):total[f'{p}_{m}_failed'] for p,m in keys}
    resolved={(p,m):failed[p,m]+total[f'{p}_{m}_success'] for p,m in keys}
    require(sum(total.values())<=first_assigned and sum(resolved.values())<=first_executed and sum(resolved.values())-sum(failed.values())<=final_events,'EPOCH_OUTCOME_CONSERVATION')
    cdf=epoch_cdf(resolved,failed);validate_cdf(cdf)
    return dict(epoch=epoch,apply_epoch=epoch+1 if epoch<6 else None,cdf=cdf,counts=total,pending=pending)


def project_v1_motion(state_source,reward_source):
    """Exact reversible isolated projection only, not mutation of V1 modules.

    Caller supplies pinned source bytes. Reward source imports the projected
    carry checker via injected private binding; equations remain unchanged.
    """
    import hashlib
    def blob(s):
        b=s.encode('utf8');return hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()
    require(blob(state_source)=='914773fae5b9801bc9627e26f8074e902b4385cf' and blob(reward_source)=='c447a4026c4d93eeab42a22333962d6795c6ee65','V1_SOURCE_PIN')
    def project(s,a,b):
        require(s.count(a)==1,'V1_ANCHOR');z=s.replace(a,b,1)
        require(z.count(b)==1 and z.replace(b,a,1)==s,'V1_REVERSE');compile(z,'<hard30 E2 held>','exec');return z
    st=project(state_source,'kind=2,motion=5,side=6','kind=2,motion=11,side=6')
    rw=project(reward_source,'from .state import initial,carry_valid,select','from .state import initial,select\n# carry_valid is supplied by the private E2 namespace')
    return st,rw

# E2 native-facing integration: independent pre-policy preparation and
# strict per-cell evidence. Old kernel/reader remains a historical fixture.
def prepare_assignment(jax,xp,rng,legacy_motion,cdf):
    """Preview original scheduler split; do not consume or replace RNG."""
    _,ks,kd,_,kt,_,_,_=jax.random.split(rng,8)
    disabled=jax.random.bernoulli(ks,p=.20)
    g=xp.where(disabled,0,xp.where(jax.random.uniform(jax.random.fold_in(ks,30001),(),dtype=xp.float32)<.40,2,1)).astype(xp.int32)
    p=profile(xp,True,g,0,jax.random.uniform(jax.random.fold_in(ks,30006),(),dtype=xp.float32))
    d=jax.random.uniform(jax.random.fold_in(ks,30007),(),dtype=xp.float32)
    m=motion(xp,p,legacy_motion,d,cdf)
    due=jax.random.randint(jax.random.fold_in(kt,30002),(),240,301,dtype=xp.int32)
    direction=jax.random.randint(jax.random.fold_in(kd,30003),(),2,4,dtype=xp.int32)
    return begin(xp,p,m,due,direction),selection_valid(xp,p,m,d)


def pre_policy(jax,xp,info,obs,cdf,boundary):
    """Called after wrapper reset/AutoReset, before actor; committed carry untouched.

    Separate prepared fields are returned for the NEXT action. Baseline shadow
    is the command the pinned sampler would have produced without curriculum.
    No modification to data, cached first_obs, RNG or reward.
    """
    old=info['ext_prepared'];shadow=info['ext_baseline_command']
    legacy_id=xp.argmin(xp.sum(xp.abs(xp.asarray(COMMANDS[:6],xp.float32)-shadow),axis=-1)).astype(xp.int32)
    new,valid=prepare_assignment(jax,xp,info['rng'],legacy_id,cdf)
    prepared={k:xp.where(boundary,new[k],old[k]) for k in CARRY}
    # At hard->ordinary reset the wrapper has already restored cached baseline
    # observation. Restore only the native shadow, not the cached observation.
    native=xp.where(boundary,shadow,info['command'])
    u,a,c,good=deliver_command(xp,prepared['profile'],prepared['motion'],native,obs['state'],obs['privileged_state'])
    hard_boundary=boundary&(prepared['profile']>=2)
    out=dict(obs,state=xp.where(hard_boundary,a,obs['state']),privileged_state=xp.where(hard_boundary,c,obs['privileged_state']))
    out_info=dict(info,command=xp.where(hard_boundary,u,native),ext_prepared=prepared,
                  ext_prepare_bad=xp.where(boundary,~(valid&good),False))
    return out_info,out


def risk_pre(xp,packed,quat,command,valid):
    """Exact V1 geometric proxy, computed from current pre-push state."""
    from .stability import relative,risk
    shift,yok=relative(xp,quat,command)
    value,_,_,good=risk(xp,packed,shift,valid)
    good=yok&good
    return xp.where(good,value,xp.float32(0)),good


def strict_epoch_weights(chunks,epoch):
    """Per-cell ordinal conservation plus exposed/outcome bounds.

    Only accepts compact counters from the separately validated transition
    replay. This does not make producer attestations independent evidence.
    Cell pending includes an unresolved outcome even after the final push.
    """
    keys={(p,m) for p,ms in MOTIONS.items() for m in ms}
    require(len(chunks)==4,'STRICT_EPOCH_LENGTH')
    previous={k:((0,0,0),0,0) for k in keys}; base=[]
    for j,chunk in enumerate(chunks):
        require(set(chunk)=={'summary','cells'},'STRICT_CHUNK_KEYS')
        row=chunk['summary'];cells=chunk['cells'];cap=(5,5,5,4)[j]*262144
        require(set(cells)==keys,'STRICT_CELL_KEYS')
        sums={k:[0,0,0] for k in ('before','assigned','executed','closed','after')}
        for key,v in cells.items():
            p,m=key
            require(set(v)=={'ordinal','before_live','after_live','before_exposed','after_exposed','success','failed','censored','censored_exposed'},'STRICT_CELL_SCHEMA')
            vals=[v[k] for k in ('before_live','after_live','before_exposed','after_exposed','success','failed','censored','censored_exposed')]
            require(all(type(n) is int and 0<=n<=cap for n in vals),'STRICT_CELL_COUNTS')
            bl,al,be,ae,success,failed,censored,ce=vals
            require(max(bl,al)<=8192 and be<=bl and ae<=al and ce<=censored,'STRICT_CELL_PENDING')
            o=v['ordinal'];prior,pl,pe=previous[key]
            end=check_ordinal_chunk(o,cap,prior)
            require((bl,be)==(pl,pe),'STRICT_CELL_EDGE')
            if p!=4:require(all(o[k][2]==0 for k in sums),'STRICT_THIRD_PROFILE')
            require(bl+o['assigned'][0]==al+success+failed+censored,'STRICT_OUTCOME_BALANCE')
            require(be+o['executed'][0]==ae+success+failed+ce,'STRICT_EXPOSED_BALANCE')
            require(sum(o['before'])<=bl and sum(o['after'])<=al,'STRICT_PENDING_LIVE')
            # A resolved success must have reached the final event; carry of
            # exposed lanes bounds earlier final events conservatively.
            require(success<=be+o['executed'][2 if p==4 else 1],'STRICT_SUCCESS_FINAL')
            for name,n in zip(('success','failed','censored'),(success,failed,censored)):
                require(row['counts'][f'{p}_{m}_{name}']==n,'STRICT_COUNT_BIND')
            for k in sums:
                for i in range(3):sums[k][i]+=o[k][i]
            previous[key]=(end,al,ae)
        require(all(tuple(sums[k])==tuple(row['ordinal'][k]) for k in sums),'STRICT_ORDINAL_BIND')
        require(sum(v[1] for v in previous.values())<=8192,'STRICT_LIVE_CAP')
        base.append(row)
    result=epoch_weights(base,epoch)
    result['live_pending']=sum(v[1] for v in previous.values())
    result['exposed_pending']=sum(v[2] for v in previous.values())
    return result
