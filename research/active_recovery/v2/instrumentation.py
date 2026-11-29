"""V2 exact actual-Transition replay. M30 checker preserved via reward projection."""
from . import config as c
from .state import exact
from .reward import transition
from ..instrumentation import source_row as v1_source_row

def source_row(xp,x):
    s=v1_source_row(xp,x)
    # M30 ptr_transition includes pre_step<500 separately from pre_live.
    # Preserve it for state-triggered activation and passive associations.
    clock=x['ptr_pre_step']
    s['live']=s['live']&(clock>=0)&(clock<500)
    return s

def actual_batch(xp,data,before,after,before_done,after_done):
    from m463_instrument_brax import ptr_clear_actual_batch_contract
    x=data.extras['state_extras'];f=xp.float32;i=xp.int32
    sh=c.SHAPE
    if data.reward.shape!=sh or data.reward.dtype!=f:raise RuntimeError('IARL2_BATCH_SCHEMA')
    values={}
    for k in (*c.WITNESS,*c.OUTPUT,*c.CARRY):
        v=x[c.PREFIX+k];tail=c.tail(k)
        dtype=c.dtype(xp,k)
        if v.shape!=sh+tail or v.dtype!=dtype:
            raise RuntimeError(f'IARL2_FIELD {k}: observed shape={v.shape}, dtype={v.dtype}; expected shape={sh+tail}, dtype={xp.dtype(dtype)}')
        values[k]=v
    base=x['ptr_clear_delivered']
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    old={}
    for k in c.CARRY:
        v=values[k];b=before[c.PREFIX+k];a=after[c.PREFIX+k]
        if b.shape!=v.shape[:1]+v.shape[2:] or a.shape!=b.shape or a.dtype!=v.dtype or b.dtype!=v.dtype:
            raise RuntimeError('IARL2_CARRY_SCHEMA '+k)
        old[k]=xp.concatenate((b[:,None,...],v[:,:-1,...]),axis=1)
        q=exact(xp,v[:,-1,...],a)
        if q.ndim>1:q=xp.all(q,axis=-1)
        bad=bad|~q[:,None]
    source=source_row(xp,x)
    w={k:values[k] for k in c.WITNESS}
    # Native safety flags independently constrain the sampler witness.
    unsafe=(x['r12_joint_excess']>0)|(x['r12_ctrl_excess']>0)|(x['r12_force_excess']>0)|(x['r12_foot_foot']>0)
    bad=bad|((w['safe']==1)!=~unsafe)
    # The M30 clearance witness contains the same actual post foot centers.
    for j,leg in enumerate(('left','right')):
        for k,axis in enumerate(('x','y')):
            bad=bad|~exact(xp,w['post_sample'][...,2+8*j+k],x['ptr_clear_'+leg+'_'+axis])
    # Same retained native state between adjacent live transitions; reset
    # edges are exempt (physical AutoReset data changes, carry still audited).
    mismatch=xp.any(~exact(xp,w['pre_sample'][:,1:],w['post_sample'][:,:-1]),axis=-1)
    mismatch=mismatch&~source['boundary'][:,1:]&(data.discount[:,:-1]!=0)
    bad=bad|xp.concatenate((xp.zeros((sh[0],1),xp.bool_),mismatch),axis=1)
    # Pinned privileged observation contains exact pelvis gyro and linvel.
    # Check actual tracking metrics against same-row native observation on E.
    obs=data.next_observation['privileged_state']
    if obs.shape[:2]!=sh or obs.shape[-1]<115 or obs.dtype!=f:raise RuntimeError('IARL2_TRACK_OBS_SCHEMA')
    u=source['command'];lin=xp.exp(-xp.sum((u[...,:2]-obs[...,112:114])**2,axis=-1)/f(.25))
    ang=f(.75)*xp.exp(-(u[...,2]-obs[...,105])**2/f(.25))
    bad=bad|((values['eligible']==1)&((xp.abs(lin-w['track_l'])>f(2e-6))|(xp.abs(ang-w['track_a'])>f(2e-6))))
    nxt,out=transition(xp,old,w,source)
    for k,v in {**nxt,**out}.items():
        q=exact(xp,v,values[k])
        if q.ndim>2:q=xp.all(q,axis=-1)
        bad=bad|~q
    bad=bad|(out['bad']>0)|~exact(xp,data.reward,out['delivered'])
    bad=bad|((out['eligible']==0)&~exact(xp,data.reward,base))
    return bad

def reduce(xp,reward,x,bad,valid):
    from m463_instrument_brax import ptr_clear_reduce
    from .ledger import reduce_v2
    accepted=valid&~xp.any(bad)
    out=ptr_clear_reduce(xp,x['ptr_clear_delivered'],x,bad,accepted)
    added=reduce_v2(xp,reward,x,bad,accepted)
    if set(out)&set(added):raise RuntimeError('IARL2_DUPLICATE_REDUCER')
    out.update(added)
    return out

def make_held_source(raw):
    """Reversible field/import/guard projection of the accepted held V1 generator."""
    import m463_instrument_brax as b
    from .. import config as v1
    from ..instrumentation import make_held_source as make_v1
    base,original=make_v1(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS
    pairs=(
        ("  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n","  raise RuntimeError('IARL_V2_GENERATED_EXECUTION_HOLD')\n"),
        (fmt(fields+v1.FIELDS),fmt(fields+c.FIELDS)),
        ('from research.active_recovery.instrumentation import actual_batch,reduce',
         'from research.active_recovery.v2.instrumentation import actual_batch,reduce'),
        ("      if k.startswith(('r12_','ptr_','iarl_')):\n","      if k.startswith(('r12_','ptr_','iarl2_')):\n"),
        ("    iarl_before={k:state.info[k] for k in "+repr(tuple(v1.PREFIX+k for k in v1.CARRY))+"}\n",
         "    iarl_before={k:state.info[k] for k in "+repr(tuple(c.PREFIX+k for k in c.CARRY))+"}\n"))
    result=base
    for a,z in pairs:result=b.h4c_once(result,a,z)
    back=result
    for a,z in reversed(pairs):back=b.h4c_once(back,z,a)
    if back!=base or result.count("raise RuntimeError('IARL_V2_GENERATED_EXECUTION_HOLD')")!=1:
        raise RuntimeError('IARL2_GENERATOR_REVERSE')
    compile(result,'<IARL-V2 held>','exec')
    return result,original
