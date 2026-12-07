"""Held R4-B4 historical joint effort audit; pure NumPy, no runtime route.
Unit direct hinge transmissions only. Projection of retained actuator_force is
NOT measured qfrc_actuator, pre-clamp generalized force or hardware reserve.
Gravity compensation, clamp flags and retained solve provenance remain required.
No calibration or mastery is authorized by this module.
"""
import numpy as np


def require(ok, why):
    if not bool(ok):
        raise ValueError('SCPHC_R4B4_'+why)


def _array(model, name, shape, kind):
    a=np.asarray(model[name])
    require(a.shape==shape and (a.dtype==np.float32 if kind=='f' else a.dtype.kind in kind), 'MODEL_SCHEMA_'+name)
    require(np.isfinite(a).all(), 'MODEL_FINITE_'+name)
    return a


def joint_effort_proxy(model, force, lanes):
    """Return per-actuator demand/limit diagnostics using its mapped hinge joint.
    force is retained actuator_force [lane,tick,29], not inferred PD torque.
    A ratio is known only for signed, enabled joint-level limits. Unknown is NaN
    internally, represented as None in the summary. No NaN is written to JSON.
    """
    force=np.asarray(force);lanes=np.asarray(lanes)
    require(force.ndim==3 and force.shape[-1]==29 and force.dtype==np.float32 and np.isfinite(force).all(), 'FORCE_SCHEMA')
    n,t,_=force.shape
    require(n>0 and t>0 and lanes.shape==(n,) and lanes.dtype==np.int32 and np.unique(lanes).size==n and np.all((lanes>=0)&(lanes<8192)), 'LANES')
    require(np.array_equal(_array(model,'lanes',(n,),'iu'),lanes), 'LANE_BIND')
    ids=_array(model,'actuator_trnid',(n,29,2),'iu')[...,0]
    require(np.all(np.sort(ids,axis=-1)==np.arange(1,30)) and np.all(ids==ids[:1]),'JOINT_MAP')
    require(np.all(_array(model,'actuator_trntype',(n,29),'iu')==0),'TRANSMISSION')
    gear=_array(model,'actuator_gear',(n,29,6),'f')
    require(np.all(gear==np.array([1,0,0,0,0,0],np.float32)), 'UNIT_GEAR')
    jt=_array(model,'jnt_type',(n,30),'iu');qa=_array(model,'jnt_qposadr',(n,30),'iu');da=_array(model,'jnt_dofadr',(n,30),'iu')
    require(np.all(jt[:,0]==0) and np.all(jt[:,1:]==3) and np.all(qa[:,1:]==np.arange(7,36)) and np.all(da[:,1:]==np.arange(6,35)), 'HINGE_SCHEMA')
    limits=_array(model,'jnt_actfrcrange',(n,30,2),'f');flags=_array(model,'jnt_actfrclimited',(n,30),'biu')
    require(np.all((flags==0)|(flags==1)) and np.all((flags==0)|(limits[...,0]<=limits[...,1])), 'JOINT_LIMITS')
    # Actuator and joint limit domains are separate; unlimited is not safe.
    ar=_array(model,'actuator_forcerange',(n,29,2),'f');af=_array(model,'actuator_forcelimited',(n,29),'biu')
    require(np.all((af==0)|(af==1)) and np.all((af==0)|(ar[...,0]<=ar[...,1])), 'ACTUATOR_LIMITS')
    lo=limits[np.arange(n)[:,None],ids,0][:,None,:];hi=limits[np.arange(n)[:,None],ids,1][:,None,:]
    limited=flags[np.arange(n)[:,None],ids][:,None,:]==1
    known=np.broadcast_to(limited&(lo<0)&(hi>0),force.shape)
    den=np.where(force>=0,hi,-lo).astype(np.float64)
    ratio=np.full(force.shape,np.nan,np.float64)
    np.divide(np.abs(force.astype(np.float64)),den,out=ratio,where=known)
    excess=limited&((force<lo)|(force>hi))
    actuator_excess=(af[:,None,:]==1)&((force<ar[:,None,:,0])|(force>ar[:,None,:,1]))
    return dict(rows=n*t,actuator_limited_entries=int(np.count_nonzero(af)*t),
                actuator_excess_rows=int(np.count_nonzero(actuator_excess.any(-1))),
                joint_limited_entries=int(np.count_nonzero(limited)*t),
                known_ratio_entries=int(known.sum()),
                conditional_excess_entries=int(excess.sum()),conditional_excess_rows=int(excess.any(-1).sum()),
                conditional_excess_per_axis=excess.sum((0,1)).tolist(),
                conditional_max_ratio=float(np.max(ratio[known])) if known.any() else None,
                actual_qfrc_verified=False,gravity_compensation_verified=False,
                hardware_reserve_verified=False,calibration_authorized=False)
