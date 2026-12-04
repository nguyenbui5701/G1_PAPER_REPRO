"""CAP1 learning-lane episode census, before optimizer commit (held).

Only replayed native flags are used; no labels enter actor or reward. Counts
are per lane/motion, not SGD visits. Protected/full-batch reader remains separate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

# Counts: assigned, success, unsafe, incomplete, censored, not reached,
# actual event reached, pre-event physical terminal, nominal assignments.
SUCCESS, UNSAFE, INCOMPLETE, CENSORED, NOT_REACHED = range(1,6)

class Census(NamedTuple):
    phase: object
    motion: object
    last_age: object
    event_age: object
    prebad: object
    first_motion: object
    first_status: object
    first_reached: object
    first_preterminal: object
    counts: object
    bad: object


def initial(n=512):
    z=jnp.zeros(n,jnp.int32); b=jnp.zeros(n,jnp.bool_)
    return Census(z,z,z-1,z-1,b,z-1,z,b,b,jnp.zeros((n,6,9),jnp.int32),jnp.asarray(False))


def add(s, mask, motion, category):
    n=s.phase.shape[0]
    return s._replace(counts=s.counts.at[jnp.arange(n),jnp.clip(motion,0,5),category].add(mask.astype(jnp.int32)))


def finish(s, mask, status):
    mask=mask&(s.phase>0)
    first=mask&(s.first_motion>=0)&(s.first_status==0)
    s=add(s,mask,s.motion,status)
    return s._replace(phase=jnp.where(mask,0,s.phase),first_status=jnp.where(first,status,s.first_status))


def close(s):
    """No cross-epoch recovery. Keep all unresolved assignments in denominator."""
    s=finish(s,s.phase==1,NOT_REACHED)
    return finish(s,s.phase>1,CENSORED)


class Rows(NamedTuple):
    boundary: object
    assigned: object
    nominal: object
    event: object
    repeat: object
    terminal: object
    timeout: object
    changed: object
    unsafe: object
    eligible: object
    complete: object
    completion_bad: object
    motion: object
    actor_motion: object
    assign_motion: object
    age: object


def tick(s,r):
    b=r.boundary; a=r.assigned; ev=r.event
    bad=(a!=(b&~r.nominal))|r.repeat|(r.motion<0)|(r.motion>5)|(r.actor_motion<0)|(r.actor_motion>5)
    bad=bad|jnp.where(b,r.age!=0,r.age!=s.last_age+1)|((s.last_age<0)&~b)
    bad=bad|(a&(r.assign_motion!=r.motion))|r.completion_bad
    # Close previous episode before processing the new boundary row.
    s=finish(s,b&(s.phase==1),NOT_REACHED)
    s=finish(s,b&(s.phase>1),CENSORED)
    first=a&(s.first_motion<0)
    s=add(s,a,r.motion,0); s=add(s,b&r.nominal,r.motion,8)
    s=s._replace(phase=jnp.where(a,1,s.phase),motion=jnp.where(a,r.motion,s.motion),
        prebad=jnp.where(a,False,s.prebad),first_motion=jnp.where(first,r.motion,s.first_motion),last_age=r.age)
    waiting=s.phase==1; first_pending=(s.first_motion>=0)&(s.first_status==0)
    changed=r.changed|(r.motion!=s.motion)|(r.actor_motion!=s.motion)
    s=s._replace(prebad=s.prebad|(waiting&changed))
    # The first assigned episode is never replaced after an unsuccessful outcome.
    bad=bad|(ev&~waiting)
    reached=waiting&ev
    s=add(s,reached,s.motion,6)
    s=s._replace(first_reached=s.first_reached|(first_pending&reached),
        event_age=jnp.where(reached,r.age,s.event_age))
    preterminal=waiting&~ev&r.terminal
    s=add(s,preterminal,s.motion,7)
    s=s._replace(first_preterminal=s.first_preterminal|(first_pending&preterminal))
    s=finish(s,waiting&~ev&(r.terminal|r.timeout),NOT_REACHED)
    # Event row is part of the strict safety window, never a completion anchor.
    s=s._replace(phase=jnp.where(reached,2,s.phase))
    s=finish(s,reached&(r.unsafe|r.terminal),UNSAFE)
    s=finish(s,reached&(s.prebad|r.timeout),CENSORED)
    post=(s.phase>=2)&~ev
    elapsed=r.age-s.event_age
    bad=bad|(post&((elapsed<1)|(elapsed>100)))|((s.phase==2)&post&(elapsed!=1))
    s=finish(s,post&(r.unsafe|r.terminal),UNSAFE)
    s=finish(s,post&(changed|r.timeout),CENSORED)
    anchor=(s.phase==2)&post
    s=finish(s,anchor&~r.eligible,CENSORED)
    s=s._replace(phase=jnp.where(anchor&r.eligible&(s.phase==2),3,s.phase))
    active=(s.phase==3)&post
    s=finish(s,active&r.complete&r.eligible,SUCCESS)
    s=finish(s,active&(elapsed==100),INCOMPLETE)
    return s._replace(bad=s.bad|jnp.any(bad)),None


def scan(s, rows, close_epoch):
    """Rows are time-major and are never replayed for each PPO pass."""
    if any(v.shape!=(32,s.phase.shape[0]) for v in rows):
        raise ValueError('CAP1_CENSUS_SHAPE')
    out,_=jax.lax.scan(tick,s,rows)
    return jax.lax.cond(close_epoch,close,lambda x:x,out)


def project(data, derived, ids):
    """Use actual LC replay outputs (attain is derived, not a stored extra)."""
    x=data.extras['state_extras']; o=derived[0]
    def get(src,k):
        v=src[k]
        if v.shape!=(8192,32): raise ValueError('CAP1_CENSUS_SOURCE '+k)
        return v[ids].T
    flags=('h4_boundary','h4_assigned','m463_no_push','m463_event','m463_repeat','h4_source_terminal','r12_timeout','truncation','h4_changed','h4_refresh','h4_command_mismatch')
    v={k:get(x,k) for k in flags}
    ok=jnp.asarray(True)
    for f in v.values(): ok=ok&jnp.all((f==0)|(f==1))
    unsafe=jnp.zeros_like(v['m463_event'],dtype=jnp.bool_)
    for k in ('r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot'):
        f=get(x,k);unsafe=unsafe|(f>0);ok=ok&jnp.all(jnp.isfinite(f)&(f>=0))
    eligible=get(o,'eligible');attain=get(o,'attain');reason=get(o,'close_reason')
    ok=ok&jnp.all((eligible==0)|(eligible==1))
    complete=(attain&4)!=0
    rows=Rows(v['h4_boundary']==1,v['h4_assigned']==1,v['m463_no_push']==1,v['m463_event']==1,v['m463_repeat']==1,
        v['h4_source_terminal']==1,(v['r12_timeout']==1)|(v['truncation']==1),
        (v['h4_changed']==1)|(v['h4_refresh']==1)|(v['h4_command_mismatch']==1),unsafe,eligible==1,
        complete&(reason==7),complete!=(reason==7),get(x,'h4_motion'),get(x,'h4_actor_motion'),get(x,'h4_assign_motion'),get(x,'h4_age'))
    return rows,ok


def mastery(s, groups, protected_ok):
    """Six motion strata, two fixed train-lane groups; call after epoch close.

    groups is -1 for non-train, 0/1 for the predeclared disjoint groups.
    The caller independently binds group identity and protected/half1 gates.
    """
    if groups.shape!=s.phase.shape: raise ValueError('CAP1_MASTERY_GROUP')
    n=jnp.arange(6)[None,:,None]; g=jnp.arange(2)[:,None,None]
    sel=(groups[None,None,:]==g)&(s.first_motion[None,None,:]==n)
    count=lambda q:jnp.sum(sel&q[None,None,:],axis=-1,dtype=jnp.int32)
    assigned=jnp.sum(sel,axis=-1,dtype=jnp.int32)
    reached=count(s.first_reached);success=count(s.first_status==SUCCESS);unsafe=count(s.first_status==UNSAFE)
    unknown=count((s.first_status==CENSORED)|(s.first_status==NOT_REACHED)|(s.first_status==0))
    checks=(assigned>=24)&(10*reached>=9*assigned)&(5*success>=3*assigned)&(10*unsafe<=assigned)&(10*unknown<=assigned)
    closed=(~s.bad)&jnp.all(s.phase==0)&jnp.all((s.first_motion<0)|(s.first_status>0))
    conserved=jnp.all(s.counts[...,0]==jnp.sum(s.counts[...,1:6],axis=-1))
    ok=protected_ok&closed&conserved&jnp.all((groups>=-1)&(groups<=1))
    tiers=1+(ok&jnp.all(checks,axis=0)).astype(jnp.int32)
    return tiers,dict(assigned=assigned,reached=reached,success=success,unsafe=unsafe,unknown=unknown,checks=checks,closed=closed,conserved=conserved)


def lane_witness(before, after, data, ids, learning, epoch, tiers):
    """Check immutable training-lane IDs and actual boundary counts.

    Requires the outer reset adapter. No fallback to inferred IDs from RNG.
    This does not prove protected native trajectory equivalence.
    """
    x=before.info;y=after.info
    for a in (x,y):
        for k in ('cap1_lane','cap1_learning','cap1_epoch','cap1_episode','cap1_tier','cap1_bad','cap1_checked'):
            if a[k].shape!=(8192,):raise ValueError('CAP1_CENSUS_LANE '+k)
        if a['cap1_tiers'].shape!=(8192,6):raise ValueError('CAP1_CENSUS_TIERS')
    ok=jnp.asarray(True)
    for a in (x,y):
        ok=ok&jnp.all(a['cap1_lane']==jnp.arange(8192))&jnp.all(a['cap1_learning']==learning)
        ok=ok&jnp.all(a['cap1_epoch']==epoch)&jnp.all(a['cap1_tiers']==tiers)&jnp.all(~a['cap1_bad'])
    for a in (x,y):
        if a['cap1_checked'].dtype!=jnp.int32:
            raise ValueError('CAP1_CHECKED_DTYPE')
        ok=ok&jnp.all(a['cap1_checked']>=0)&jnp.all(jnp.where(learning,a['cap1_checked']==0,True))
    ok=ok&jnp.all(y['cap1_checked']==x['cap1_checked']+32*(~learning).astype(jnp.int32))
    ex=data.extras['state_extras'];b=ex['h4_boundary'];m=ex['h4_motion']
    if b.shape!=(8192,32) or m.shape!=b.shape:raise ValueError('CAP1_CENSUS_BOUNDARY')
    ok=ok&jnp.all((b==0)|(b==1))&jnp.all((m>=0)&(m<6))
    ok=ok&jnp.all(y['cap1_episode']==x['cap1_episode']+jnp.sum(b,axis=1,dtype=jnp.int32))
    last=jnp.max(jnp.where(b==1,jnp.arange(32)[None,:],-1),axis=1)
    motion=m[jnp.arange(8192),jnp.maximum(last,0)]
    tier=jnp.where(last>=0,tiers[jnp.clip(motion,0,5)],x['cap1_tier'])
    ok=ok&jnp.all(y['cap1_tier'][ids]==tier[ids])
    return ok
