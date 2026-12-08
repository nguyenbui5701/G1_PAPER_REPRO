"""Owner-approved R4-B7.3 treatment kernel, execution still HELD.

No imports of JAX/native or policy at module import. Separate from the
historical unapproved host preview; original command and anchor are distinct.
"""
RNG_TAG = 34073
DENOM = 8
# Variant IDs are NOT indices of the original 12-command gate table.
ORIGINAL, LEFT_EASY, LEFT_MID, RIGHT_MID = 0, 12, 13, 14
BRIDGES = ((0., .175, 0.), (0., .2625, 0.), (.15, -.275, 0.))
BINS = 16  # two anchors x four levels x two lane cohorts; one macrohalf
MAX_OPPORTUNITIES = 3 * 608 * 8192


def require(ok, reason):
    if not ok:
        raise ValueError('R4_TREATMENT_'+reason)


def quota_step(jax, xp, profile, motion, level, boundary, remaining, draw, counts, *, tick):
    """One epoch tick in global lane order, one device. No caller eligibility flag.

    counts[:,0/1] = eligible opportunities/variants in current macrohalf.
    Prefix quota per cohort, no Python lane loop or mutation of RNG. A rejected
    batch has zero selection and unchanged counters. Caller owns tick, macrohalf
    and transactional commit; no claim of source/native provenance.
    """
    i,f=xp.int32,xp.float32
    n=profile.shape[0]; sh=(n,)
    require(0<n<=8192 and all(v.shape==sh and v.dtype==i for v in (profile,motion,level,remaining)), 'SCHEMA')
    require(boundary.shape==sh and boundary.dtype==xp.bool_ and draw.shape==sh and draw.dtype==f,'DRAW_SCHEMA')
    require(counts.shape==(BINS,2) and counts.dtype==i and tick.shape==() and tick.dtype==i,'COUNTER_SCHEMA')
    left=(profile==2)&(motion==5);right=(profile==3)&(motion==7)
    opportunity=boundary&(left|right)&(level>=0)&(level<4)&(tick+447<=608)&(remaining>=447)
    key=((right.astype(i)*4+level)*2+xp.arange(n,dtype=i)%2)
    bad=(tick<0)|(tick>=608)|xp.any((profile<0)|(profile>5)|xp.where(profile==3,(motion<6)|(motion>=12),(motion<0)|(motion>=6)))
    bad=bad|xp.any(boundary&xp.where(profile>=2,(level<0)|(level>5),level!=-1))
    bad=bad|xp.any(boundary&((remaining<0)|(remaining>500)))|xp.any(~xp.isfinite(draw)|(draw<0)|(draw>=1))
    bad=bad|xp.any((counts<0)|(counts>MAX_OPPORTUNITIES))|xp.any(counts[:,1]>counts[:,0]//DENOM)
    def per_bin(k, state):
        selected,next_counts=state
        mask=opportunity&(key==k)
        candidate=mask&(draw<f(1/DENOM))
        arrivals=xp.cumsum(candidate.astype(i),dtype=i)
        quota=(counts[k,0]+xp.cumsum(mask.astype(i),dtype=i))//DENOM-counts[k,1]
        # Rejected candidates are not queued. The prefix maximum of excess
        # arrivals gives cumulative rejection, even when capacity later grows.
        rejected=jax.lax.associative_scan(xp.maximum,xp.maximum(0,arrivals-quota))
        accepted=arrivals-rejected
        take=candidate&(accepted>xp.concatenate((xp.zeros((1,),i),accepted[:-1])))
        next_counts=next_counts.at[k].set(counts[k]+xp.stack((xp.sum(mask,dtype=i),xp.sum(take,dtype=i))))
        return selected|take,next_counts
    selected,updated=jax.lax.fori_loop(0,BINS,per_bin,(xp.zeros(sh,bool),counts))
    bad=bad|xp.any(updated[:,0]>MAX_OPPORTUNITIES)|xp.any(updated[:,1]>updated[:,0]//DENOM)
    ids=xp.where(selected,xp.where(left,LEFT_EASY,RIGHT_MID),ORIGINAL).astype(i)
    return dict(variant=xp.where(bad,xp.zeros_like(ids),ids),counts=xp.where(bad,counts,updated),
                opportunity=opportunity&~bad,bad=bad)


def replay_tick(profile,motion,level,boundary,remaining,draw,counts,tick):
    """Independent scalar quota reader for already validated rows; no JAX."""
    c=[list(x) for x in counts]; out=[]
    for lane,(p,m,l,b,r,d) in enumerate(zip(profile,motion,level,boundary,remaining,draw,strict=True)):
        v=ORIGINAL
        if b and (p,m) in ((2,5),(3,7)) and 0<=l<4 and 0<=tick<=161 and r>=447:
            k=((int(p==3)*4+l)*2+lane%2)
            c[k][0]+=1
            if d<.125 and c[k][1]<c[k][0]//8:
                c[k][1]+=1; v=LEFT_EASY if p==2 else RIGHT_MID
        out.append(v)
    return out,c


def variant_draws(jax,xp,rng):
    """Domain-separated draw on the exact R3 k_start; does not advance RNG."""
    return jax.vmap(lambda k:jax.random.uniform(jax.random.fold_in(jax.random.split(k,8)[1],RNG_TAG),(),dtype=xp.float32))(rng)


def command_binding(xp, original_command, obs, profile, motion, level, boundary, selected, prior):
    """Prepared command surfaces, distinct latch, original command untouched.

    This adapter is for the private held pre-policy route only. It must not
    be connected to the old native constructor or R3 exact-command guard.
    The caller verifies original prepared surfaces and live continuation.
    On nonboundary the command is not overwritten (refresh owns it).
    """
    i,f=xp.int32,xp.float32;sh=profile.shape
    require(len(sh)==1 and all(v.shape==sh and v.dtype==i for v in (profile,motion,level,selected,prior)), 'LATCH_SCHEMA')
    require(boundary.shape==sh and boundary.dtype==xp.bool_ and original_command.shape==sh+(3,) and original_command.dtype==f,'COMMAND_SCHEMA')
    require(all(obs[k].ndim==2 and obs[k].shape[0]==sh[0] and obs[k].shape[1]>=12 and obs[k].dtype==f for k in ('state','privileged_state')),'OBS_SCHEMA')
    ids=xp.where(boundary,selected,prior).astype(i)
    left=(profile==2)&(motion==5);right=(profile==3)&(motion==7)
    valid=(ids==ORIGINAL)|((level>=0)&(level<4)&(((ids==LEFT_EASY)&left)|((ids==RIGHT_MID)&right)))
    bad=xp.any(~valid)|xp.any(~boundary&(selected!=ORIGINAL))
    bad=bad|xp.any(boundary&(selected!=ORIGINAL)&~xp.all(xp.isfinite(original_command),axis=-1))
    mask=boundary&(ids!=ORIGINAL)
    target=xp.asarray(BRIDGES,f)[xp.clip(ids-LEFT_EASY,0,2)]
    cmd=xp.where(mask[:,None],target,original_command)
    out=dict(obs)
    for k in ('state','privileged_state'):
        out[k]=obs[k].at[:,9:12].set(xp.where(mask[:,None],target,obs[k][:,9:12]))
    return dict(command=xp.where(bad,original_command,cmd),obs={k:xp.where(bad,obs[k],v) for k,v in out.items()},
                variant=xp.where(bad,prior,ids),bad=bad)


def prepare_held(jax,xp,info,obs,done,prior,counts,*,tick,active_table,half_now,expected_cdf,preview):
    """Compose original pre-policy reference with approved treatment selection.

    preview must be the pinned original R4 preview. Invoke after controller
    context and AutoReset preparation, exactly once per tick before actor.
    Returns candidate command/obs and counters, not a mutated env state. The
    separate native identity/reward/exposure guard still has to be bound.
    """
    q=preview(jax,xp,info,obs,done,active_table=active_table,half_now=half_now,expected_cdf=expected_cdf)
    boundary=q['h4_boundary']==1
    step=info['step']
    require(step.shape==boundary.shape and step.dtype==xp.int32,'COMMAND_CLOCK')
    remaining=xp.maximum(0,500-step).astype(xp.int32)
    draw=variant_draws(jax,xp,info['rng'])
    alloc=quota_step(jax,xp,q['ext_pre_profile'],q['ext_pre_motion'],q['sc3_pre_level'],boundary,remaining,draw,counts,tick=tick)
    bind=command_binding(xp,info['command'],obs,q['ext_pre_profile'],q['ext_pre_motion'],q['sc3_pre_level'],boundary,alloc['variant'],prior)
    bad=xp.any(q['bad'])|alloc['bad']|bind['bad']|xp.any(step<0)
    return dict(command=xp.where(bad,info['command'],bind['command']),obs={k:xp.where(bad,obs[k],v) for k,v in bind['obs'].items()},
                variant=xp.where(bad,prior,bind['variant']),counts=xp.where(bad,counts,alloc['counts']),
                original_preview=q,variant_draw=draw,bad=bad)


def direction_preview(xp, variant, vy):
    """Exactly ten post-final-event ticks; not P/R/C, safety or mastery."""
    require(vy.shape[-1]==10 and vy.shape[:-1]==variant.shape and vy.dtype==xp.float32 and variant.dtype==xp.int32,'PROGRESS_SCHEMA')
    valid=(variant==LEFT_EASY)|(variant==RIGHT_MID)
    signed=xp.where((variant==RIGHT_MID)[...,None],-vy,vy)
    target=xp.where(variant==RIGHT_MID,xp.float32(.275),xp.float32(.175))
    return valid&xp.all(xp.isfinite(vy),axis=-1)&(xp.mean(signed,axis=-1)>=xp.float32(.5)*target)&(xp.sum(signed>0,axis=-1)>=8)


def compact_partition(xp, rows, variant, all_counts):
    """Partition guarded hard lifecycle/event rows, without original credit alias.

    The caller must independently bind variant to pre-policy selection, latch,
    actual command and physical witnesses. This is not a replacement R3 guard.
    """
    i=xp.int32; p=rows['ext_pre_profile'];sh=p.shape
    fields=('ext_pre_profile','ext_pre_motion','sc3_pre_level','sc3_pre_half','sc3_pre_outcome','sc3_post_outcome','h4_boundary','m463_event','ext_pre_count','m463_direction')
    require(len(sh)==2 and 0<sh[0]<=8192 and 0<sh[1]<=32 and all(rows[k].shape==sh and rows[k].dtype==i for k in fields),'PARTITION_SCHEMA')
    require(variant.shape==sh and variant.dtype==i and all_counts.shape==(288,9) and all_counts.dtype==i,'PARTITION_COUNTS')
    p,m,l,h,pre,post,b,e,n,d=(rows[k] for k in fields)
    hard=p>=2; original=variant==ORIGINAL; bridge=~original
    valid=(variant==ORIGINAL)|((l>=0)&(l<4)&(((variant==LEFT_EASY)&(p==2)&(m==5))|((variant==RIGHT_MID)&(p==3)&(m==7))))
    bad=xp.any(~valid)|xp.any((p<0)|(p>5)|xp.where(p==3,(m<6)|(m>=12),(m<0)|(m>=6)))
    bad=bad|xp.any(hard&((l<0)|(l>5)|(h<1)|(h>2)|(pre<0)|(pre>7)|(post<0)|(post>7)))
    bad=bad|xp.any(((b!=0)&(b!=1))|((e!=0)&(e!=1)))|xp.any(hard&(e==1)&((n<0)|(n>=xp.where(p==4,3,2))|(d<0)|(d>=6)))
    cell=xp.clip((p-2)*6+m%6,0,23);idx=(cell*6+l)*2+h-1
    close=hard&(pre==0)&(post!=0)
    masks=[hard&(b==1),hard&(e==1)&(n==0)]+[close&(post==k) for k in (7,1,2,3,4,5,6)]
    def hist(key,mask,size):
        return xp.zeros((size,),i).at[xp.clip(key.reshape(-1),0,size-1)].add(mask.reshape(-1).astype(i))
    a,z=(xp.stack([hist(idx,x&kind,288) for x in masks],axis=-1) for kind in (original,bridge))
    dose_idx=(cell*6+d)*3+n
    ev=[hist(dose_idx,hard&(e==1)&kind,432) for kind in (original,bridge)]
    bad=bad|xp.any(a+z!=all_counts)|xp.any(all_counts[:,7]!=0)
    return dict(original_counts=xp.where(bad,xp.zeros_like(a),a),variant_counts=xp.where(bad,xp.zeros_like(z),z),
                original_events=xp.where(bad,xp.zeros_like(ev[0]),ev[0]),variant_events=xp.where(bad,xp.zeros_like(ev[1]),ev[1]),bad=bad)
