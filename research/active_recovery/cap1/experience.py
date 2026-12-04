"""Held CAP1 bounded diagnostic capture, never an actor/reward input."""
from .core import lane_plan

# Raw actor state, actual bounded sampled action, next actor state.
WIDTH = 235
META = ('lane','epoch','episode','tick','age','motion','actor_motion',
        'event_kind','event_age','flags','completion','step_trace')
# 12 int32 fields (48B); role and split are uniquely derived from pinned lane ID.
FLAGS = ('valid','boundary','event','repeat','terminal','timeout','changed',
         'nominal','joint','ctrl','force','foot','eligible','truncation')
SENTINEL = 32


def first_hits(xp, valid, kind, age, eligible, seen):
    """Prospective earliest source-valid row for each lane/stratum.

    Recovery means passive actual-event association, NOT successful recovery
    nor a fabricated binary outcome. Nonassociated active LC rows are neither.
    """
    if valid.ndim!=2 or valid.shape[1]!=32 or any(v.shape!=valid.shape for v in (kind,age,eligible)) or seen.shape!=(valid.shape[0],2):
        raise ValueError('CAP1_EXPERIENCE_FIRST_SHAPE')
    if valid.dtype!=xp.bool_ or seen.dtype!=xp.bool_:
        raise ValueError('CAP1_EXPERIENCE_FIRST_DTYPE')
    ordinary=valid&(kind==0)&(age==0)&(eligible==0)
    recovery=valid&((kind==1)|(kind==2))&(age>=1)&(age<=100)
    candidates=xp.stack((ordinary,recovery),axis=1)
    first=xp.min(xp.where(candidates,xp.arange(32,dtype=xp.int32),SENTINEL),axis=-1).astype(xp.uint8)
    selected=(first<SENTINEL)&~seen
    return first,selected,seen|selected


def _meta(xp,data,derived,before,ids,rollout,mask):
    x=data.extras['state_extras']; o,values,_=derived
    def get(src,k):
        v=src[k]
        if v.shape!=(8192,32):
            raise ValueError('CAP1_EXPERIENCE_SOURCE '+k)
        return v[ids]
    raw_flags=('h4_boundary','m463_event','m463_repeat','h4_source_terminal',
               'r12_timeout','h4_changed','h4_refresh','h4_command_mismatch',
               'm463_no_push','truncation','r12_terminal')
    f={k:get(x,k) for k in raw_flags}
    ok=xp.asarray(True)
    for v in f.values():
        ok=ok&xp.all((v==0)|(v==1))
    age=get(x,'h4_age'); motion=get(x,'h4_motion'); actor=get(x,'h4_actor_motion')
    kind=get(values,'event_kind'); event_age=get(values,'event_age')
    eligible=get(o,'eligible'); attain=get(o,'attain')
    reason=get(o,'close_reason'); step=get(o,'step_trace')
    for v in (age,motion,actor,kind,event_age,eligible,attain,reason,step):
        ok=ok&xp.all(xp.isfinite(v)&(v==v.astype(xp.int32)))
    ok=ok&xp.all((age>=0)&(age<640)&(motion>=0)&(motion<6)&(actor>=0)&(actor<6))
    ok=ok&xp.all((kind>=0)&(kind<=2)&(event_age>=0)&(event_age<=100)&((kind!=0)|(event_age==0)))
    ok=ok&xp.all(((eligible==0)|(eligible==1))&(attain>=0)&(attain<=7)&(reason>=0)&(reason<=8)&(step>=0)&(step<=4095))
    boundary=f['h4_boundary']==1
    episode=before.info['cap1_episode'][ids,None]+xp.cumsum(boundary,axis=1,dtype=xp.int32)
    ok=ok&xp.all(episode>=0)
    causes=[]
    for k in ('r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot'):
        v=get(x,k);ok=ok&xp.all(xp.isfinite(v)&(v>=0));causes.append(v>0)
    valid=mask[ids]
    event=f['m463_event']==1
    terminal=(f['h4_source_terminal']==1)|(f['r12_terminal']==1)
    timeout=(f['r12_timeout']==1)|(f['truncation']==1)
    changed=(f['h4_changed']==1)|(f['h4_refresh']==1)|(f['h4_command_mismatch']==1)
    ok=ok&xp.all(~valid|~(boundary|event|terminal|timeout|changed))
    flag_values=(valid,boundary,event,f['m463_repeat']==1,terminal,timeout,changed,
                 f['m463_no_push']==1,*causes,eligible==1,f['truncation']==1)
    bits=sum(v.astype(xp.int32)*(1<<j) for j,v in enumerate(flag_values))
    shape=valid.shape
    broad=lambda a:xp.broadcast_to(a,shape)
    meta=xp.stack((broad(ids[:,None]),broad(1+rollout//19),episode,
        broad((rollout%19)*32+xp.arange(32,dtype=xp.int32)),age,motion,actor,
        kind,event_age,bits,attain+8*reason,step),axis=-1).astype(xp.int32)
    return meta,valid,kind,event_age,eligible,ok


def _raw(xp,data,ids,ticks):
    o=data.observation['state'];a=data.action;n=data.next_observation['state']
    return xp.concatenate((o[ids,ticks],a[ids,ticks],n[ids,ticks]),axis=-1)


def collect(xp,data,derived,before,rollout,mask,seen):
    """Stage bounded dense rows and sparse first hits before the transaction.

    Gather sparse observations only at at most two ticks per fixed lane;
    never copy all 2048 x 32 observations or add raw transition extras.
    """
    if seen.shape!=(2048,2) or seen.dtype!=xp.bool_ or mask.shape!=(8192,32) or mask.dtype!=xp.bool_:
        raise ValueError('CAP1_EXPERIENCE_SCHEMA')
    plan=lane_plan()
    d=xp.asarray(plan['dense'],xp.int32);s=xp.asarray(plan['sparse'],xp.int32)
    dm,_,_,_,_,dok=_meta(xp,data,derived,before,d,rollout,mask)
    sm,v,k,a,e,sok=_meta(xp,data,derived,before,s,rollout,mask)
    first,selected,following=first_hits(xp,v,k,a,e,seen)
    ticks=xp.minimum(first.astype(xp.int32),31)
    dense=_raw(xp,data,d[:,None],xp.arange(32,dtype=xp.int32)[None,:])
    sparse=_raw(xp,data,s[:,None],ticks)
    sparse_meta=sm[xp.arange(2048)[:,None],ticks]
    sparse=xp.where(selected[...,None],sparse,0)
    sparse_meta=xp.where(selected[...,None],sparse_meta,0)
    ok=dok&sok&xp.all(xp.isfinite(dense))&xp.all(xp.isfinite(sparse))
    ok=ok&xp.all(xp.abs(dense[...,103:132])<=1)&xp.all(xp.abs(sparse[...,103:132])<=1)
    payload=dict(dense_raw=dense,dense_meta=dm,sparse_raw=sparse,
                 sparse_meta=sparse_meta,sparse_selected=selected,sparse_first=first)
    return following,payload,ok


def collect_online(xp,data,derived,before,rollout,mask):
    """Retain missing online rows, actual pre-tanh actions and source flags."""
    plan=lane_plan();dense=set(plan['dense'])
    missing=tuple(i for i in plan['online'] if i not in dense)
    if len(missing)!=118 or len(plan['online'])!=128:
        raise ValueError('CAP1_ONLINE_CAPTURE_PLAN')
    ids=xp.asarray(plan['online'],xp.int32);mid=xp.asarray(missing,xp.int32)
    meta,_,_,_,_,ok=_meta(xp,data,derived,before,mid,rollout,mask)
    raw=_raw(xp,data,mid[:,None],xp.arange(32,dtype=xp.int32)[None,:])
    a=data.extras['policy_extras']['raw_action'][ids]
    state=data.extras['state_extras']
    names=('m463_event','h4_boundary','r12_terminal','r12_timeout','h4_changed',
           'h4_refresh','h4_command_mismatch','truncation','h4_source_terminal')
    flags=[data.discount[ids]]+[state[k][ids] for k in names]
    if a.shape!=(128,32,29) or a.dtype!=xp.float32 or any(v.shape!=(128,32) for v in flags):
        raise ValueError('CAP1_ONLINE_CAPTURE_SCHEMA')
    for v in flags:ok=ok&xp.all((v==0)|(v==1))
    ok=ok&xp.all(xp.isfinite(raw))&xp.all(xp.isfinite(a))&xp.all(xp.abs(raw[...,103:132])<=1)
    return dict(online_missing_raw=raw,online_missing_meta=meta,online_raw_action=a,
                online_source_flags=xp.stack(flags,axis=-1).astype(xp.int32)),ok


def accept(xp,seen,following,payload,committed):
    """Rejected and skipped rollouts supply no diagnostic rows or first-hit credit."""
    return xp.where(committed,following,seen),{
        k:xp.where(committed,v,xp.zeros_like(v)) for k,v in payload.items()}
