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


# Held prospective contract; this is not an admission marker or a native route.
M37_FULL_SHA256='e1d50ae82a1ace09ebc4c14767b51eae0adb7ff996e49050b23840d1fb54c7b7'
M37_POLICY_SHA256='1a24ea02572b57e61f809bb035ca84f7e4e8f45714dc34708ade80c54df61c66'
MJX_FORWARD_SHA256='ea072d433a40b012293781735859d67d1ceadc5b41394ec80d40272202141597'


def descriptor(key):
    """Fixed proposed due/gap; actual events still require original ready/expire.
    This is a diagnostic design, not a modification of the TRAIN sampler.
    Multi-push uses a bounded lateral alternating subset, not full direction coverage.
    """
    require(type(key) is tuple and len(key)==6 and all(type(x) is int for x in key),'DESCRIPTOR_KEY')
    split,seed,p,m,level,side=key
    require(0<=split<len(SEEDS) and seed==SEEDS[split] and (p,m) in CELLS and 0<=level<5 and side in (2,3),'DESCRIPTOR_DOMAIN')
    n=3 if p==4 else 2
    first,later=LEVELS[level]
    return dict(key=key,due=300,gaps=(30,)*(n-1),
                directions=(side,5-side,side) if n==3 else (side,side),
                magnitudes=(first,)+(later,)*(n-1),
                cap=300+8+(n-1)*(30+8)+101)


def held_contract(excluded_seeds):
    """Seed list is caller evidence, not independently authenticated registry.
    A two-seed pilot is descriptive; do not fit or approve numerical thresholds.
    """
    import hashlib,json
    keys=plan(excluded_seeds);rows=tuple(descriptor(k) for k in keys)
    reg=sorted(set(excluded_seeds))
    require(all(0<=x<2**32 for x in reg),'REGISTRY_DOMAIN')
    digest=hashlib.sha256(json.dumps(reg,separators=(',',':')).encode()).hexdigest()
    return dict(id='H4-IARL-V1-SCPHC-R4-B5',marker='H4IARL_V1_SCPHC_R4_B5_GO',
        output='m463_runs/m470_h4_iarl_v1_scphc_r4_b5',parent_sha256=M37_FULL_SHA256,
        policy_sha256=M37_POLICY_SHA256,mjx_forward_sha256=MJX_FORWARD_SHA256,
        excluded_seed_list_sha256=digest,seed_registry_verified=False,
        groups=len(rows),resets=len(rows),physical_cap=len(rows)*HORIZON,
        schedule_cap=sum(r['cap'] for r in rows),horizon=HORIZON,plan=rows,
        fit=0,ppo_sgd=0,normalizer_updates=0,deterministic_actor=True,domain_randomization=False,
        native_authorized=False,numerical_approved=False,calibration_authorized=False,
        numerical_unset=('control_overshoot','overshoot_duration','joint_reserve','relative_tracking','phase_bounds'))


def replay_bound_unit_effort(model,*,request,ctrl,force,moment,gravcomp,applied):
    """Exact unit-hinge specialization; fail closed on unsupported actual model.
    Independently bind retained moment to model transmission, not just qfrc.
    All input arrays must already be retained from the same solve. No authenticity,
    effective control measurement, raw actuator force or hardware reserve claim.
    """
    def integer(name,shape):
        a=np.asarray(model[name]);require(a.shape==shape and a.dtype.kind in 'iu','MODEL_'+name);return a
    ids=integer('actuator_joint_ids',(29,))
    require(np.array_equal(np.sort(ids),np.arange(1,30)),'JOINT_MAP')
    require(np.all(integer('actuator_trntype',(29,))==0) and
            np.array_equal(integer('jnt_type',(30,)),[0]+[3]*29) and
            np.array_equal(integer('jnt_dofadr',(30,)),[0]+list(range(6,35))),'HINGE')
    gear=_float(model['actuator_gear'],(29,6),'gear')
    require(np.all(gear==np.array([1,0,0,0,0,0],np.float32)),'GEAR')
    want=np.zeros((29,35),np.float32);want[np.arange(29),ids+5]=1
    observed=_float(moment,(29,35),'moment')
    require(np.array_equal(observed,want),'MOMENT_BIND')
    request=_float(request,(29,),'request');ctrl=_float(ctrl,(29,),'ctrl')
    require(np.array_equal(request.view(np.uint32),ctrl.view(np.uint32)),'REQUEST_BIND')
    f=_float(force,(29,),'force')
    cr=_float(model['actuator_ctrlrange'],(29,2),'ctrlrange');cl=_flag(model['actuator_ctrllimited'],(29,),'ctrllimited')
    fr=_float(model['actuator_forcerange'],(29,2),'forcerange');fl=_flag(model['actuator_forcelimited'],(29,),'forcelimited')
    require(np.all(~cl|(cr[:,0]<=cr[:,1])) and np.all(~fl|(fr[:,0]<=fr[:,1])),'ACTUATOR_RANGE')
    require(not np.any(fl&((f<fr[:,0])|(f>fr[:,1]))),'ACTUATOR_FORCE_RANGE')
    flags=model['disableflags'];require(type(flags) is int and 0<=flags<2**16,'MODEL_DISABLEFLAGS')
    require(not flags&ACTUATION_BIT,'ACTUATION_DISABLED')
    result=replay_effort(force=f,moment=observed,gravcomp=gravcomp,applied=applied,
        dof_jntid=model['dof_jntid'],joint_range=model['jnt_actfrcrange'],joint_limited=model['jnt_actfrclimited'],
        joint_actgravcomp=model['jnt_actgravcomp'],ngravcomp=model['ngravcomp'],actuation_disabled=False)
    # Unit moment has one nonzero term per actuated DOF. Avoid a generic dot
    # error interval turning exact equality at the limit into possible excess.
    d=np.zeros(35,np.float32);d[ids+5]=f
    jids=np.asarray(model['dof_jntid']);g=_float(gravcomp,(35,),'gravcomp')
    if model['ngravcomp']:
        d=d+np.where(_flag(model['jnt_actgravcomp'],(30,),'gravmask')[jids],g,np.float32(0))
    require(np.isfinite(d).all(),'UNIT_DEMAND_FINITE')
    lim=_flag(model['jnt_actfrclimited'],(30,),'limited')[jids];bounds=_float(model['jnt_actfrcrange'],(30,2),'range')[jids]
    expected=np.where(lim,np.clip(d,bounds[:,0],bounds[:,1]),d)
    require(np.array_equal(expected,_float(applied,(35,),'applied')),'UNIT_APPLIED_BIND')
    result.update(request_excess=(cl&((ctrl<cr[:,0])|(ctrl>cr[:,1]))).tolist(),
                  control_clamp_enabled=not bool(flags&CLAMPCTRL_BIT),
                  exact_unit_demand=d.tolist(),unit_demand_excess=(lim&((d<bounds[:,0])|(d>bounds[:,1]))).tolist(),
                  all_actuated_joint_limits_known=bool(np.all(lim[6:])),
                  effective_control_verified=False,mastery=None,calibration_authorized=False)
    return result
