"""Held R4-B5 qualification plan and independent NumPy effort replay.
No JAX, environment construction, checkpoint restore or execution authority.
Measured applied force is not interchangeable with reconstructed joint demand.
"""
import numpy as np

HORIZON=500
CELLS=tuple((p,m) for p in (2,3,4,5) for m in (range(6,12) if p==3 else range(6)))
LEVELS=((.10,.07),(.20,.14),(.30,.21),(.40,.28),(.50,.35))
# Prospective seeds, NOT approved until disjoint from exact seed registry.
SEEDS=(18425001,18425003)


def require(ok,why):
    if not bool(ok):raise ValueError('SCPHC_R4B5_'+why)


def plan(excluded_seeds):
    """Fixed diagnostic strata, not the training distribution or a seed registry.
    Caller must supply exact historical/holdout registry before admission.
    """
    require(type(excluded_seeds) in (tuple,list,set,frozenset) and len(excluded_seeds)>0 and all(type(x) is int for x in excluded_seeds),'REGISTRY')
    require(not set(SEEDS)&set(excluded_seeds),'SEED_OVERLAP')
    rows=tuple((split,seed,p,m,level,direction) for split,seed in enumerate(SEEDS)
               for p,m in CELLS for level in range(5) for direction in (2,3))
    require(len(rows)==len(set(rows))==480,'PLAN')
    return rows


def _float(x,shape,name):
    a=np.asarray(x)
    require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),'FLOAT_'+name)
    return a


def _flag(x,shape,name):
    a=np.asarray(x)
    require(a.shape==shape and a.dtype.kind in 'biu' and np.all((a==0)|(a==1)),'FLAG_'+name)
    return a.astype(bool)


def replay_effort(*,force,moment,gravcomp,applied,dof_jntid,joint_range,joint_limited,
                  joint_actgravcomp,ngravcomp,actuation_disabled):
    """Same-solve retained arrays only, one row. Actual provenance external.
    Mirrors pinned MJX 3.2.7 fwd_actuation. Reconstructed demand (not directly
    retained pre-clamp quantity); float64 reference plus bounded float32 dot
    roundoff for replay, NEVER a physical limit tolerance.
    """
    f=_float(force,(29,),'force');m=_float(moment,(29,35),'moment')
    g=_float(gravcomp,(35,),'gravcomp');a=_float(applied,(35,),'applied')
    bounds=_float(joint_range,(30,2),'range');limited=_flag(joint_limited,(30,),'limited')
    grav=_flag(joint_actgravcomp,(30,),'gravmask')
    ids=np.asarray(dof_jntid)
    require(ids.shape==(35,) and ids.dtype.kind in 'iu' and np.array_equal(ids,np.r_[np.zeros(6,dtype=int),np.arange(1,30)]),'DOF_MAP')
    require(not np.any(limited&(bounds[:,0]>bounds[:,1])),'RANGE_ORDER')
    require(type(ngravcomp) is int and ngravcomp>=0 and type(actuation_disabled) is bool,'MODEL_FLAGS')
    # Disabled actuation returns zero qfrc; stored actuator_force may be stale.
    if actuation_disabled:
        require(np.all(a==0),'DISABLED_APPLIED')
        return dict(status='ACTUATION_DISABLED',demand=None,hardware_reserve_verified=False)
    add=np.where(grav[ids],g,0).astype(np.float64) if ngravcomp else np.zeros(35)
    product=m.astype(np.float64)*f.astype(np.float64)[:,None]
    demand=product.sum(0)+add
    # Conservative rounding bound for 29 multiply-add terms and gravity add.
    u=np.finfo(np.float32).eps/2; gamma=64*u/(1-64*u)
    magnitude=np.abs(product).sum(0)+np.abs(add)
    require(np.all(magnitude<np.finfo(np.float32).max/2),'DOT_OVERFLOW_RISK')
    err=gamma*magnitude+64*np.finfo(np.float32).tiny
    lo,hi=bounds[ids,0],bounds[ids,1];mask=limited[ids]
    expected=np.where(mask,np.clip(demand,lo,hi),demand)
    require(np.all(np.abs(a.astype(np.float64)-expected)<=err),'QFRC_REPLAY')
    # Exact observed range test independent of replay error bound.
    require(not np.any(mask&((a<lo)|(a>hi))),'APPLIED_RANGE')
    definite=mask&((demand-err>hi)|(demand+err<lo))
    possible=mask&((demand+err>hi)|(demand-err<lo))
    return dict(status='REPLAY_CONSISTENT',demand=demand.tolist(),
                definite_demand_excess=definite.tolist(),possible_demand_excess=possible.tolist(),
                applied_at_bound=(mask&((a==lo)|(a==hi))).tolist(),
                measured_applied=a.tolist(),joint_limit_known=mask.tolist(),
                actual_provenance_verified=False,hardware_reserve_verified=False)


# Exact MuJoCo 3.2.7 mjmodel.h enum values; check installed enum at admission.
CLAMPCTRL_BIT=1<<7
ACTUATION_BIT=1<<10


def capture_effort(xp,model,data):
    """Read-only native field adapter; caller binds last solve before AutoReset.
    Pure array extraction, no extra forward/step. Static model flags must be
    verified against exact installed enum/source. Does not establish provenance.
    """
    require((model.nu,model.nv,model.njnt)==(29,35,30),'CAPTURE_MODEL')
    flags=int(model.opt.disableflags)
    require(flags>=0,'CAPTURE_FLAGS')
    values=dict(force=data.actuator_force,moment=data.actuator_moment,
                gravcomp=data.qfrc_gravcomp,applied=data.qfrc_actuator,
                dof_jntid=model.dof_jntid,joint_range=model.jnt_actfrcrange,
                joint_limited=model.jnt_actfrclimited,joint_actgravcomp=model.jnt_actgravcomp)
    shapes=dict(force=(29,),moment=(29,35),gravcomp=(35,),applied=(35,),
                dof_jntid=(35,),joint_range=(30,2),joint_limited=(30,),joint_actgravcomp=(30,))
    result={k:xp.asarray(v) for k,v in values.items()}
    require(all(result[k].shape==shape for k,shape in shapes.items()),'CAPTURE_SHAPE')
    require(all(result[k].dtype==xp.float32 for k in ('force','moment','gravcomp','applied','joint_range')),'CAPTURE_DTYPE')
    result.update(ngravcomp=int(model.ngravcomp),actuation_disabled=bool(flags&ACTUATION_BIT))
    return dict(effort=result,disableflags=flags,clamp_enabled=not bool(flags&CLAMPCTRL_BIT))
