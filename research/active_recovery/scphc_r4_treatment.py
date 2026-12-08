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


def transaction_context(xp, carry, *, epoch, tick):
    """Validate the independent global cursor and derive macrohalf quota input.

    Cursor is the next uncommitted tick (0..3648); epoch is one-based.
    No implicit retry/reset. A new epoch resets lane identity via boundary,
    not quota. Only the start of epoch 4 resets the macrohalf counters.
    """
    i=xp.int32
    require(set(carry)=={'cursor','counts','variant'},'TX_CARRY_KEYS')
    cursor,counts,variant=(carry[k] for k in ('cursor','counts','variant'))
    require(all(v.shape==() and v.dtype==i for v in (epoch,tick,cursor)), 'TX_CLOCK_SCHEMA')
    require(counts.shape==(BINS,2) and counts.dtype==i and variant.ndim==1 and
            0<variant.shape[0]<=8192 and variant.dtype==i,'TX_CARRY_SCHEMA')
    position=(epoch-1)*608+tick
    bad=(epoch<1)|(epoch>6)|(tick<0)|(tick>=608)|(cursor!=position)
    bad=bad|xp.any((counts<0)|(counts>MAX_OPPORTUNITIES))|xp.any(counts[:,1]>counts[:,0]//DENOM)
    bad=bad|xp.any((variant!=ORIGINAL)&(variant!=LEFT_EASY)&(variant!=RIGHT_MID))
    bad=bad|((position==0)&(xp.any(counts!=0)|xp.any(variant!=ORIGINAL)))
    base=xp.where((epoch==4)&(tick==0),xp.zeros_like(counts),counts)
    return base,bad


def finish_transaction(jax,xp,carry,profile,motion,level,boundary,remaining,draw,actual_variant,*,epoch,tick,guard_bad):
    """Replay selection at the actual row and stage the next committed carry.

    The caller supplies the independently bound controller clock, actual
    row fields and combined physical/semantic guard. This is pure: install
    next carry only under the SAME accepted optimizer/normalizer condition.
    No native dispatch or execution authorization.
    """
    base,bad=transaction_context(xp,carry,epoch=epoch,tick=tick)
    i=xp.int32
    require(actual_variant.shape==carry['variant'].shape==profile.shape and actual_variant.dtype==i,'TX_ACTUAL_SCHEMA')
    require(guard_bad.shape==() and guard_bad.dtype==xp.bool_,'TX_GUARD_SCHEMA')
    q=quota_step(jax,xp,profile,motion,level,boundary,remaining,draw,base,tick=tick)
    want=xp.where(boundary,q['variant'],carry['variant']).astype(i)
    allowed=(want==ORIGINAL)|((level>=0)&(level<4)&(((want==LEFT_EASY)&(profile==2)&(motion==5))|((want==RIGHT_MID)&(profile==3)&(motion==7))))
    bad=bad|guard_bad|q['bad']|xp.any(want!=actual_variant)|xp.any(~allowed)
    bad=bad|((tick==0)&xp.any(~boundary))
    proposed=dict(cursor=carry['cursor']+i(1),counts=q['counts'],variant=want)
    return dict(bad=bad,carry={k:xp.where(bad,carry[k],v) for k,v in proposed.items()})


def live_command_bad(xp, profile,motion,level,variant,live,native,actor,critic,original_commands):
    """Bind active hard rows to independent canonical commands, not each other.

    A closed lifecycle can retain its variant ID for accounting while the
    native refresh owns the live command. The caller derives live from actual
    pre-outcome/boundary; existing R3/E2 coherence and physical checks remain.
    """
    i,f=xp.int32,xp.float32; sh=profile.shape
    require(all(v.shape==sh and v.dtype==i for v in (profile,motion,level,variant)) and live.shape==sh and live.dtype==xp.bool_,'LIVE_SCHEMA')
    require(original_commands.shape==(12,3) and original_commands.dtype==f and all(v.shape==sh+(3,) and v.dtype==f for v in (native,actor,critic)),'LIVE_COMMAND_SCHEMA')
    hard=profile>=2
    domain=(profile>=0)&(profile<=5)&xp.where(profile==3,(motion>=6)&(motion<12),(motion>=0)&(motion<6))
    valid=(variant==ORIGINAL)|((level>=0)&(level<4)&(((variant==LEFT_EASY)&(profile==2)&(motion==5))|((variant==RIGHT_MID)&(profile==3)&(motion==7))))
    canonical=original_commands[xp.clip(motion,0,11)]
    target=xp.asarray(BRIDGES,f)[xp.clip(variant-LEFT_EASY,0,2)]
    expected=xp.where((variant==ORIGINAL)[...,None],canonical,target)
    bad=~domain|~valid|(live&hard&((level<0)|(level>5)))
    for u in (native,actor,critic):
        bad=bad|(hard&live&xp.any(u!=expected,axis=-1))
    return bad


def motion_valid(xp, motion):
    """Actual motion domain, not anchor domain. ID 13 remains reserved."""
    return ((motion>=0)&(motion<12))|(motion==LEFT_EASY)|(motion==RIGHT_MID)


def actual_motion(xp, command, original_commands):
    """Preserve original argmin; override only exact approved bridge vectors."""
    require(command.shape[-1:]==(3,) and command.dtype==xp.float32 and original_commands.shape==(12,3) and original_commands.dtype==xp.float32,'IDENTITY_COMMAND_SCHEMA')
    old=xp.argmin(xp.sum(xp.abs(command[...,None,:]-original_commands),axis=-1),axis=-1)
    left=xp.all(command==xp.asarray(BRIDGES[0],xp.float32),axis=-1)
    right=xp.all(command==xp.asarray(BRIDGES[2],xp.float32),axis=-1)
    return xp.where(left,LEFT_EASY,xp.where(right,RIGHT_MID,old)).astype(xp.int32)


def canonical_motion_command(xp,motion,original_commands):
    """Resolve without extending the original scheduler/CDF command table."""
    require(original_commands.shape==(12,3) and original_commands.dtype==xp.float32,'IDENTITY_TABLE_SCHEMA')
    base=original_commands[xp.clip(motion,0,11)]
    bridge=xp.asarray(BRIDGES,xp.float32)[xp.clip(motion-LEFT_EASY,0,2)]
    return xp.where((motion>=12)[...,None],bridge,base)


def native_identity_bad(xp,profile,anchor,variant,live,motion,actor_motion):
    """Reject bridge aliasing, including a closed lifecycle with a forged ID.

    After legitimate refresh the latched ID may remain for ledger closure,
    while actual motion becomes an original ID. No bridge can appear on a
    non-bridge lane. Exact command/coherence checks are separate and mandatory.
    """
    sh=profile.shape
    require(all(v.shape==sh and v.dtype==xp.int32 for v in (profile,anchor,variant,motion,actor_motion)) and live.shape==sh and live.dtype==xp.bool_,'IDENTITY_ROW_SCHEMA')
    hard=profile>=2
    anchor_ok=(profile>=0)&(profile<=5)&xp.where(profile==3,(anchor>=6)&(anchor<12),(anchor>=0)&(anchor<6))
    variant_ok=(variant==ORIGINAL)|((variant==LEFT_EASY)&(profile==2)&(anchor==5))|((variant==RIGHT_MID)&(profile==3)&(anchor==7))
    want=xp.where(variant==ORIGINAL,anchor,variant)
    bad=~anchor_ok|~variant_ok
    for actual in (motion,actor_motion):
        bad=bad|~motion_valid(xp,actual)|((actual>=12)&(actual!=variant))|(hard&live&(actual!=want))
    return bad


def actual_identity_bad(xp,native,actor,motion,actor_motion,original_commands):
    """Independent exact row command check, including closed/refresh rows."""
    sh=motion.shape
    require(actor_motion.shape==sh and motion.dtype==actor_motion.dtype==xp.int32 and all(v.shape==sh+(3,) and v.dtype==xp.float32 for v in (native,actor)),'IDENTITY_WITNESS_SCHEMA')
    bad=~motion_valid(xp,motion)|~motion_valid(xp,actor_motion)
    bad=bad|xp.any(native!=canonical_motion_command(xp,motion,original_commands),axis=-1)
    return bad|xp.any(actor!=canonical_motion_command(xp,actor_motion,original_commands),axis=-1)


def project_identity_layers(steps,guards,lifecycle,patch):
    """Private exact/reversible source projections; never construct native env.

    patch is R3's checked compiler. All unchanged functions and reward
    equations are inherited byte-for-byte. Private namespaces MUST bind
    this module as r4t. The returned code has no execution authorization.
    """
    s=dict(steps);g=dict(guards)
    s['coverage']=patch(s['coverage'],(
        ("pre_motion = jp.argmin(jp.sum(jp.abs(COMMANDS - info['command']), axis=-1))",
         "pre_motion = r4t.actual_motion(jp,info['command'],COMMANDS)"),
        ("actor_motion = jp.argmin(jp.sum(jp.abs(COMMANDS - state.obs['state'][9:12]), axis=-1))",
         "actor_motion = r4t.actual_motion(jp,state.obs['state'][9:12],COMMANDS)"),
        ("ext_bad = ext_bad|(ext_hard&boundary&(pre_motion!=ext_s['motion']))",
         "ext_bad = ext_bad|r4t.native_identity_bad(jp,ext_s['profile'],ext_s['motion'],info['r4_variant_prepared'],boundary|(ext_s['outcome']==ext.LIVE),pre_motion,actor_motion)"),
        ('jp.all(COMMANDS[pre_motion] == pre_command)', 'r4t.motion_valid(jp,pre_motion)&jp.all(r4t.canonical_motion_command(jp,pre_motion,COMMANDS)==pre_command)'),
        ("jp.all(COMMANDS[actor_motion] == state.obs['state'][9:12])", "r4t.motion_valid(jp,actor_motion)&jp.all(r4t.canonical_motion_command(jp,actor_motion,COMMANDS)==state.obs['state'][9:12])"),
        ('    out.update(sc3_fields)\n', "    out.update(sc3_fields)\n    out['r4_variant'] = info['r4_variant_prepared']\n    out['r4_variant_draw'] = jax.random.uniform(jax.random.fold_in(k_start,r4t.RNG_TAG),(),dtype=jp.float32)\n")))
    s['ptr']=patch(s['ptr'],(('jp.all(COMMANDS[motion]==pre)', 'r4t.motion_valid(jp,motion)&jp.all(r4t.canonical_motion_command(jp,motion,COMMANDS)==pre)'),))
    s['ptr_transition']=patch(s['ptr_transition'],(("(x('motion')>=0)&(x('motion')<12)","r4t.motion_valid(xp,x('motion'))"),('(motion<12)','r4t.motion_valid(xp,motion)')))
    s['state']=patch(s['state'],(('kind=2,motion=11,side=6','kind=2,motion=14,side=6'),("    p=s['positive_used']\n","    ok=ok&r4t.motion_valid(xp,s['motion'])\n    p=s['positive_used']\n")))
    g['legacy_ptr_batch_contract']=patch(g['legacy_ptr_batch_contract'],(
        ('(motion<0)|(motion>=12)','~r4t.motion_valid(xp,motion)'),
        ("(x('before_motion')<0)|(x('before_motion')>=12)","~r4t.motion_valid(xp,x('before_motion'))")))
    g['legacy_ptr_r12_actual_batch_contract']=patch(g['legacy_ptr_r12_actual_batch_contract'],(
        ('xp.all(command[xp.clip(motion,0,11)]==pn,axis=-1)','r4t.motion_valid(xp,motion)&xp.all(r4t.canonical_motion_command(xp,motion,command)==pn,axis=-1)'),))
    lifecycle=patch(lifecycle,(("    bad=bad|(hard&((pre['outcome']==e.LIVE)|boundary)&(~xp.all(command==native,axis=-1)|(x['h4_motion']!=m)))\n",
        "    live=(pre['outcome']==e.LIVE)|boundary\n    bad=bad|r4t.native_identity_bad(xp,p,m,x['r4_variant'],live,x['h4_motion'],x['h4_actor_motion'])\n    bad=bad|r4t.actual_identity_bad(xp,native,actor[...,9:12],x['h4_motion'],x['h4_actor_motion'],xp.asarray(e.COMMANDS,f))\n    bad=bad|r4t.live_command_bad(xp,p,m,x['sc3_pre_level'],x['r4_variant'],live,native,actor[...,9:12],critic[...,9:12],xp.asarray(e.COMMANDS,f))\n"),))
    return s,g,lifecycle


def collect_held_unroll(jax,xp,actor_step,env,state,policy,key,length,extra_fields,carry,context,prepare,finish):
    """Speculative collect using pinned Brax actor_step semantics and split order.

    Global treatment carry stays outside env.info. Only the per-lane ID is
    written before actor; actual witnesses are captured by native before
    AutoReset. Full batch guard/commit is separate. A rejected unroll is never
    eligible for optimizer/normalizer or exposure credit. No native call here
    except the explicitly supplied actor_step when a future caller executes it.
    """
    require(type(length) is int and 0<length<=32,'COLLECT_LENGTH')
    require(set(context)=={'epoch','start_tick','active_table','half','cdf'},'COLLECT_CONTEXT')
    require('r4_variant' in extra_fields and 'r4_variant_draw' in extra_fields,'COLLECT_FIELDS')
    i=xp.int32;epoch=context['epoch'];start=context['start_tick']
    require(all(v.shape==() and v.dtype==i for v in (epoch,start)), 'COLLECT_CLOCK_SCHEMA')
    clock_bad=(epoch<1)|(epoch>6)|(start<0)|(start>608-length)|(carry['cursor']!=(epoch-i(1))*i(608)+start)
    def body(c,offset):
        s,k,tx,bad=c
        current_key,next_key=jax.random.split(k)
        tick=start+offset
        q=prepare(jax,xp,s.info,s.obs,s.done,tx,epoch=epoch,tick=tick,
                  active_table=context['active_table'],half_now=context['half'],expected_cdf=context['cdf'])
        # Do not modify cached first_obs, baseline shadow, data or RNG.
        require('r4_variant_prepared' in s.info,'COLLECT_NATIVE_SIDECAR')
        prepared=s.replace(info={**s.info,'command':q['command'],'r4_variant_prepared':q['variant']},obs=q['obs'])
        nxt,row=actor_step(env,prepared,policy,current_key,extra_fields=extra_fields)
        z=finish(jax,xp,tx,q,row.extras['state_extras'],row.observation['state'],row.observation['privileged_state'],epoch=epoch,tick=tick,physical_bad=bad|q['bad'])
        return (nxt,next_key,z['carry'],bad|z['bad']),row
    (end,_,candidate,bad),rows=jax.lax.scan(body,(state,key,carry,clock_bad),xp.arange(length,dtype=i))
    bad=bad|(candidate['cursor']!=carry['cursor']+i(length))
    return end,rows,{k:xp.where(bad,carry[k],v) for k,v in candidate.items()},bad


def atomic_batch_carry(jax,xp,accepted,old,candidate):
    """All state leaves roll back together; accept is the final batch predicate."""
    require(accepted.shape==() and accepted.dtype==xp.bool_,'ATOMIC_PREDICATE')
    require(jax.tree_util.tree_structure(old)==jax.tree_util.tree_structure(candidate),'ATOMIC_TREE')
    for a,b in zip(jax.tree_util.tree_leaves(old),jax.tree_util.tree_leaves(candidate),strict=True):
        require(a.shape==b.shape and a.dtype==b.dtype,'ATOMIC_LEAF')
    return jax.lax.cond(accepted,lambda _:candidate,lambda _:old,None)


def guarded_update(jax,xp,bad,old,candidate,data,update):
    """Private batch commit adapter. No update on pre-guard rejection.

    update is the existing optimizer/normalizer function, not a new PPO.
    It returns a training-state candidate only. Do not use until the
    generated route binds the exact pinned update and all physical guards.
    Nonfinite update output rejects the entire candidate tree.
    """
    require(bad.shape==() and bad.dtype==xp.bool_,'UPDATE_GUARD')
    require(set(old)==set(candidate)=={'training','environment','key','carry'},'UPDATE_KEYS')
    finite=lambda tree: xp.all(xp.stack([xp.all(xp.isfinite(v)) for v in jax.tree_util.tree_leaves(tree)]))
    valid=~bad&finite((old,candidate,data))
    def attempt(_):
        new=dict(candidate,training=update(old['training'],data))
        ok=finite(new)
        return atomic_batch_carry(jax,xp,ok,old,new),ok
    return jax.lax.cond(valid,attempt,lambda _:(old,xp.asarray(False)),None)


def project_collector_generator(base,patch):
    """Compile-only projection of the pinned R3 generator, still HELD.

    Host callbacks must supply independently verified context/carry and commit
    only accepted R4 payloads. No R3 progression on mixed anchor accounting.
    The existing PPO update/normalizer branch is not replaced.
    """
    import ast
    tree=ast.parse(base)
    steps=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='training_step']
    require(len(steps)==1,'GEN_COLLECT_STEP');step=steps[0]
    inner=[n for n in step.body if isinstance(n,ast.FunctionDef) and any(isinstance(k,ast.Call) and ast.unparse(k.func)=='acting.generate_unroll' for k in ast.walk(n))]
    require(len(inner)==1,'GEN_COLLECT_INNER');inner=inner[0]
    calls=[n for n in inner.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='acting.generate_unroll']
    require(len(calls)==1,'GEN_COLLECT_CALL');node=calls[0];call=node.value
    require(len(node.targets)==1 and ast.unparse(node.targets[0])=='(next_state, data)' and len(call.args)==5 and len(call.keywords)==1 and call.keywords[0].arg=='extra_fields' and ast.unparse(call.args[4])=='unroll_length','GEN_COLLECT_SIGNATURE')
    old=ast.get_source_segment(base,node)
    args=', '.join(ast.unparse(z) for z in call.args[:4]);fields=ast.unparse(call.keywords[0].value)
    new=('r4_result=r4_collect_fn('+args+', '+fields+", r4_state['carry'], r4_state['context'])\n"
         "      next_state=r4_result['environment']\n"
         "      data=jax.tree_util.tree_map(lambda z:jnp.swapaxes(z,0,1),r4_result['data'])")
    scans=[n for n in step.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='jax.lax.scan' and n.value.args and ast.unparse(n.value.args[0])==inner.name]
    require(len(scans)==1 and ast.unparse(scans[0].targets[0])=='((state, _), data)','GEN_COLLECT_OUTER_SCAN')
    oldscan=ast.get_source_segment(base,scans[0]);require(oldscan.startswith('(state, _), data ='),'GEN_COLLECT_OUTER_TARGET')
    newscan=oldscan.replace('(state, _), data =','(state, _), (data,r4_carries,r4_bads,r4_payloads) =',1)
    newscan+=("\n    r4_candidate=jax.tree_util.tree_map(lambda z:z[0],r4_carries)\n"
              "    r4_collect_bad=jnp.any(r4_bads)\n"
              "    r4_payload=jax.tree_util.tree_map(lambda z:z[0],r4_payloads)")
    hold="raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')"
    newhold="raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')"
    before='    training_state, state, key = carry\n'
    guard='    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)\n'
    ret='    return (new_training_state, state, new_key), metrics\n'
    prep='      if sc3_controller is None: raise RuntimeError(\'SCPHC_R3_CONTROLLER_HELD\')\n      carry=(carry[0],sc3_controller.prepare(jnp,carry[1],ext_epoch_index,idx+1),carry[2])\n'
    commit='      sc3_controller.commit(carry[1],ext_epoch_index,idx+1,metrics,sc3_payload)\n'
    edits=(
        (hold,newhold),
        ('    sc3_controller=None,\n','    sc3_controller=None,\n    r4_collect_fn=None,\n    r4_prepare_fn=None,\n    r4_commit_fn=None,\n'),
        (before,"    training_state, state, key, r4_state = carry\n    r4_old=carry\n    if batch_size*num_minibatches!=num_envs or unroll_length!=32: raise RuntimeError('R4_COLLECT_SINGLE_UNROLL')\n"),
        (old,new),
        ('      return (next_state, next_key), data\n',"      return (next_state, next_key), (data,r4_result['carry'],r4_result['bad'],r4_result['payload'])\n"),
        (oldscan,newscan),
        (guard,"    r12_bad=jnp.broadcast_to(r4_collect_bad,data.discount.shape)\n"),
        (ret,"    from research.active_recovery.scphc_r4_treatment import atomic_batch_carry\n    r4_ok=r12_valid&(metrics['h4x_finite']==1)\n    r4_context=dict(r4_state['context'],start_tick=r4_state['context']['start_tick']+jnp.int32(32))\n    r4_new=(new_training_state,state,new_key,dict(carry=r4_candidate,context=r4_context))\n    metrics.update({'r4_'+k:jnp.where(r4_ok,z,jnp.zeros_like(z)) for k,z in r4_payload.items()})\n    return atomic_batch_carry(jax,jnp,r4_ok,r4_old,r4_new),metrics\n"),
        ('  def h4_chunk(training_state, state, key, chunk_rollouts):\n','  def h4_chunk(training_state, state, key, r4_state, chunk_rollouts):\n'),
        ('r12_scan, ((training_state,state,key),jnp.asarray(False)),(),length=chunk_rollouts)','r12_scan, ((training_state,state,key,r4_state),jnp.asarray(False)),(),length=chunk_rollouts)'),
        ('static_broadcasted_argnums=(3,))','static_broadcasted_argnums=(4,))'),
        ("k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_','sc3_'))","k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_','sc3_','r4_'))"),
        (prep,"      if not all(callable(f) for f in (r4_collect_fn,r4_prepare_fn,r4_commit_fn)): raise RuntimeError('R4_CALLBACKS_HELD')\n      r4_env,r4_state=r4_prepare_fn(carry[1],ext_epoch_index,idx+1)\n      carry=(carry[0],r4_env,carry[2])\n"),
        ('      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n',"      r4_result, metrics = h4_chunk(*carry,r4_state,chunk_rollouts)\n      carry=r4_result[:3]\n      r4_state=r4_result[3]\n      r4_payload={k[3:]:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith('r4_')}\n"),
        ('      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], metrics)\n', '      # Mixed anchor metrics are NOT historical original exposure.\n'),
        (commit,'      r4_commit_fn(carry[0],carry[1],ext_epoch_index,idx+1,metrics,sc3_payload,r4_state,r4_payload)\n'),
    )
    out=patch(base,edits)
    require(out.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1 and out.count(newhold)==1,'GEN_COLLECT_GUARD')
    top=[n for n in ast.parse(out).body if isinstance(n,ast.FunctionDef) and any(isinstance(k,ast.FunctionDef) and k.name=='training_step' for k in n.body)]
    require(len(top)==1 and any(isinstance(k,ast.Raise) and ast.unparse(k)==newhold for k in top[0].body),'GEN_COLLECT_HOLD')
    return out
