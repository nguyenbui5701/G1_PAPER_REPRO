"""V3 exact actual-Transition replay. M30 checker preserved via reward projection."""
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
    s['clock']=clock
    return s

def root_endpoint(xp,native):
    """Independent retained physical endpoint, not an info/witness echo."""
    q,v=native.qpos,native.qvel
    if q.shape[-1:]!=(36,) or v.shape!=q.shape[:-1]+(35,) or q.dtype!=xp.float32 or v.dtype!=xp.float32:
        raise RuntimeError('IARL3_ROOT_ENDPOINT_SCHEMA')
    return xp.stack((q[...,2],xp.sqrt(xp.sum(v[...,3:6]**2,axis=-1))),axis=-1).astype(xp.float32)

def endpoint_mask(xp,w,before,after,before_done,after_done,discount):
    """Check independent pre and live post roots; terminal last post uses retained info.
    No additional per-transition witnesses. Last AutoReset physical state is not
    the terminal state; never compare it as if it were the terminal post.
    """
    f=xp.float32;sh=c.SHAPE
    roots=(before['iarl3_root_endpoint'],after['iarl3_root_endpoint'])
    for q in roots:
        if q.shape!=(sh[0],2) or q.dtype!=f:raise RuntimeError('IARL3_ROOT_ENDPOINT_SCHEMA')
    if before_done.shape!=(sh[0],) or after_done.shape!=(sh[0],):raise RuntimeError('IARL3_ENDPOINT_DONE_SCHEMA')
    first=xp.stack((w['pre_root_z'][:,0],w['pre_root_ang_norm'][:,0]),axis=-1)
    last=xp.stack((w['post_root_z'][:,-1],w['post_root_ang_norm'][:,-1]),axis=-1)
    a=~xp.all(exact(xp,first,roots[0])&xp.isfinite(roots[0]),axis=-1)
    live=(after_done==0)&(discount[:,-1]!=0)
    b=live&~xp.all(exact(xp,last,roots[1])&xp.isfinite(roots[1]),axis=-1)
    # Prior M30 post foot witness is an independent check on a continuing
    # rollout's first pre Z. No prior actual step exists on a fresh/reset edge.
    for j,leg in enumerate(('left','right')):
        q=before['ptr_clear_'+leg+'_z']
        if q.shape!=(sh[0],) or q.dtype!=f:raise RuntimeError('IARL3_PRE_Z_ENDPOINT_SCHEMA')
        a=a|((before_done==0)&(before['step']>0)&~exact(xp,w['pre_foot_z'][:,0,j],q))
    # Last row retained witness matches the returned wrapper info, even if
    # native root endpoint cannot be independently checked after AutoReset.
    for key in ('post_foot_z','post_root_z','post_root_ang_norm'):
        q=after[c.PREFIX+key];z=w[key][:,-1]
        if q.shape!=z.shape or q.dtype!=z.dtype:raise RuntimeError('IARL3_RETAINED_ENDPOINT_SCHEMA '+key)
        neq=~exact(xp,q,z)
        if neq.ndim==2:neq=xp.any(neq,axis=-1)
        b=b|neq
    col=xp.arange(sh[1])[None,:]
    return (a[:,None]&(col==0))|(b[:,None]&(col==sh[1]-1)),~live

def replay(xp,data,before,after,before_done,after_done):
    from m463_instrument_brax import ptr_clear_actual_batch_contract
    x=data.extras['state_extras'];f=xp.float32;i=xp.int32
    sh=c.SHAPE
    if data.reward.shape!=sh or data.reward.dtype!=f:raise RuntimeError('IARL3_BATCH_SCHEMA')
    values={}
    for k in (*c.WITNESS,*c.OUTPUT,*c.CARRY):
        v=x[c.PREFIX+k];tail=c.tail(k)
        dtype=c.dtype(xp,k)
        if v.shape!=sh+tail or v.dtype!=dtype:
            raise RuntimeError(f'IARL3_FIELD {k}: observed shape={v.shape}, dtype={v.dtype}; expected shape={sh+tail}, dtype={xp.dtype(dtype)}')
        values[k]=v
    base=x['ptr_clear_delivered']
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    old={}
    for k in c.CARRY:
        v=values[k];b=before[c.PREFIX+k];a=after[c.PREFIX+k]
        if b.shape!=v.shape[:1]+v.shape[2:] or a.shape!=b.shape or a.dtype!=v.dtype or b.dtype!=v.dtype:
            raise RuntimeError('IARL3_CARRY_SCHEMA '+k)
        old[k]=xp.concatenate((b[:,None,...],v[:,:-1,...]),axis=1)
        q=exact(xp,v[:,-1,...],a)
        if q.ndim>1:q=xp.all(q,axis=-1)
        bad=bad|~q[:,None]
    source=source_row(xp,x)
    w={k:values[k] for k in c.WITNESS}
    endpoint_bad,endpoint_exempt=endpoint_mask(xp,w,before,after,before_done,after_done,data.discount)
    bad=bad|endpoint_bad
    # Native safety flags independently constrain the sampler witness.
    unsafe=(x['r12_joint_excess']>0)|(x['r12_ctrl_excess']>0)|(x['r12_force_excess']>0)|(x['r12_foot_foot']>0)
    bad=bad|((w['safe']==1)!=~unsafe)
    # The M30 clearance witness contains the same actual post foot centers.
    for j,leg in enumerate(('left','right')):
        for k,axis in enumerate(('x','y')):
            bad=bad|~exact(xp,w['post_sample'][...,2+8*j+k],x['ptr_clear_'+leg+'_'+axis])
    # Independently bind post Z to the frozen M30 clearance witness as well.
    for j,leg in enumerate(('left','right')):
        bad=bad|~exact(xp,w['post_foot_z'][...,j],x['ptr_clear_'+leg+'_z'])
    # Same retained native state between adjacent live transitions; reset
    # edges are exempt (physical AutoReset data changes, carry still audited).
    mismatch=xp.any(~exact(xp,w['pre_sample'][:,1:],w['post_sample'][:,:-1]),axis=-1)
    mismatch=mismatch&~source['boundary'][:,1:]&(data.discount[:,:-1]!=0)
    bad=bad|xp.concatenate((xp.zeros((sh[0],1),xp.bool_),mismatch),axis=1)
    for prekey,postkey in (('pre_foot_z','post_foot_z'),('pre_root_z','post_root_z'),('pre_root_ang_norm','post_root_ang_norm')):
        q=~exact(xp,w[prekey][:,1:],w[postkey][:,:-1])
        if q.ndim==3:q=xp.any(q,axis=-1)
        q=q&~source['boundary'][:,1:]&(data.discount[:,:-1]!=0)
        bad=bad|xp.concatenate((xp.zeros((sh[0],1),xp.bool_),q),axis=1)
    # Pinned privileged observation contains exact pelvis gyro and linvel.
    # Check actual tracking metrics against same-row native observation on E.
    obs=data.next_observation['privileged_state']
    if obs.shape[:2]!=sh or obs.shape[-1]<115 or obs.dtype!=f:raise RuntimeError('IARL3_TRACK_OBS_SCHEMA')
    u=source['command'];lin=xp.exp(-xp.sum((u[...,:2]-obs[...,112:114])**2,axis=-1)/f(.25))
    ang=f(.75)*xp.exp(-(u[...,2]-obs[...,105])**2/f(.25))
    bad=bad|((values['eligible']==1)&((xp.abs(lin-w['track_l'])>f(2e-6))|(xp.abs(ang-w['track_a'])>f(2e-6))))
    nxt,out=transition(xp,old,w,source)
    for k,v in {**nxt,**{k:out[k] for k in c.OUTPUT}}.items():
        q=exact(xp,v,values[k])
        if q.ndim>2:q=xp.all(q,axis=-1)
        bad=bad|~q
    bad=bad|(out['bad']>0)|~exact(xp,data.reward,out['delivered'])
    bad=bad|((out['eligible']==0)&~exact(xp,data.reward,base))
    out['root_endpoint_exempt']=endpoint_exempt
    return bad,(out,values,old)


def actual_batch(xp,data,before,after,before_done,after_done):
    return replay(xp,data,before,after,before_done,after_done)[0]

def reduce_replay(xp,reward,x,bad,valid,derived):
    """Share one actual replay with guard; no mutation of state or SGD."""
    from m463_instrument_brax import ptr_clear_reduce
    from .ledger import reduce_v3
    o,values,old=derived
    accepted=valid&~xp.any(bad)
    metrics=ptr_clear_reduce(xp,x['ptr_clear_delivered'],x,bad,accepted)
    extra=reduce_v3(xp,reward,x,bad,accepted,o,values,old)
    if set(metrics)&set(extra):raise RuntimeError('IARL3_DUPLICATE_REDUCER')
    return dict(metrics,**extra)

def make_held_source(raw):
    """Reversible projection of V2 generator; hard execution HOLD."""
    from ..v2.instrumentation import make_held_source as v2
    from ..v2 import config as prev
    import m463_instrument_brax as b
    base,original=v2(raw)
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS
    fmt=lambda keys:"extra_fields=('truncation', "+', '.join(repr(k) for k in keys)+'),'
    pairs=(
        ("  raise RuntimeError('IARL_V2_GENERATED_EXECUTION_HOLD')\n","  raise RuntimeError('IARL_V3_GENERATED_EXECUTION_HOLD')\n"),
        (fmt(fields+prev.FIELDS),fmt(fields+c.FIELDS)),
        ('from research.active_recovery.v2.instrumentation import actual_batch,reduce',
         'from research.active_recovery.v3.instrumentation import replay,reduce_replay,root_endpoint'),
        ("      if k.startswith(('r12_','ptr_','iarl2_')):\n","      if k.startswith(('r12_','ptr_','iarl3_')):\n"),
        ("    iarl_before={k:state.info[k] for k in "+repr(tuple(prev.PREFIX+k for k in prev.CARRY))+"}\n",
         "    iarl_before={k:state.info[k] for k in "+repr(tuple(c.PREFIX+k for k in c.CARRY))+"}\n"+
         "    iarl_before.update(iarl3_root_endpoint=root_endpoint(jnp,state.data),ptr_clear_left_z=state.info[\'ptr_clear_left_z\'],ptr_clear_right_z=state.info[\'ptr_clear_right_z\'])\n"),
        ("    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)\n",
         "    r12_bad,iarl_derived=replay(jnp,data,{**r12_before,**ptr_before,**iarl_before},{**state.info,'iarl3_root_endpoint':root_endpoint(jnp,state.data)},ptr_before_done,state.done)\n"),
        ('coverage.update(reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(reduce_replay(jnp,data.reward,r12_extra,r12_bad,r12_valid,iarl_derived))'))
    result=base
    for a,z in pairs:result=b.h4c_once(result,a,z)
    back=result
    for a,z in reversed(pairs):back=b.h4c_once(back,z,a)
    if back!=base or result.count("raise RuntimeError('IARL_V3_GENERATED_EXECUTION_HOLD')")!=1:
        raise RuntimeError('IARL3_GENERATOR_REVERSE')
    compile(result,'<IARL-V3 held>','exec')
    return result,original
