"""LF0-R4 geometry-only reset alignment. No native imports or dispatch."""
import math
from types import SimpleNamespace

MODE='LF0_GEOMETRY_ROOT_Z_V1'
TARGET_DEPTH=.004


class Pose(SimpleNamespace):
    """Minimal local input/output for pinned smooth.kinematics (nmocap=0)."""
    def replace(self,**kwargs):
        return Pose(**dict(vars(self),**kwargs))


def foot_clearances(xp,centers,rotations,sizes,floor_z):
    return centers[...,2]-floor_z-xp.sum(xp.abs(rotations[...,2,:])*sizes,axis=-1)


def support_margin(xp,centers,rotations,sizes):
    """Depth of the highest lower-sole corner after the existing root alignment.

    A conservative bilateral footprint proxy, not a force/solver certificate.
    Lower local-z sole is meaningful only for upright foot boxes.
    """
    z=centers[...,2]
    low=z-xp.sum(xp.abs(rotations[...,2,:])*sizes,axis=-1)
    high=z+xp.sum(xp.abs(rotations[...,2,:2])*sizes[...,:2],axis=-1)-rotations[...,2,2]*sizes[...,2]
    return TARGET_DEPTH+xp.min(low,axis=-1)-xp.max(high,axis=-1)


def align_reset(jp,kinematics,model,qpos,ids):
    """FK only; no solve, full forward, RNG, reset retry or integration."""
    pose=kinematics(model,Pose(qpos=qpos))
    feet=jp.asarray(ids[1:])
    floor_z=pose.geom_xpos[ids[0],2]
    sizes=jp.asarray(model.geom_size)[feet]
    before=foot_clearances(jp,pose.geom_xpos[feet],pose.geom_xmat[feet],sizes,floor_z)
    delta=-jp.asarray(TARGET_DEPTH,dtype=qpos.dtype)-jp.min(before)
    aligned=qpos.at[2].add(delta)
    return aligned,dict(sampled_qpos=qpos,before_clearance=before,delta_z=delta)


def geometry_scope(mj,np,cpu,device,geom_ids,limits):
    ids=tuple(int(geom_ids[k]) for k in ('floor','left_foot','right_foot'))
    if (cpu.nmocap!=0 or device.nmocap!=0 or len(set(ids))!=3
        or int(cpu.geom_bodyid[ids[0]])!=0
        or int(cpu.geom_type[ids[0]])!=int(mj.mjtGeom.mjGEOM_PLANE)
        or any(int(cpu.geom_type[i])!=int(mj.mjtGeom.mjGEOM_BOX) for i in ids[1:])
        or not np.array_equal(np.asarray(cpu.geom_quat[ids[0]]),[1.,0.,0.,0.])
        or not 0<TARGET_DEPTH<limits['reset_max_penetration']):
        raise ValueError('LF0 reset geometry scope')
    for name in ('geom_size','geom_pos','geom_quat','geom_type','geom_bodyid'):
        a=np.asarray(getattr(cpu,name));b=np.asarray(getattr(device,name))
        if a.shape!=b.shape or not np.array_equal(a.astype(b.dtype),b):
            raise ValueError('LF0 geometry model '+name)
    sizes=np.asarray(cpu.geom_size)[list(ids[1:])]
    if not np.isfinite(sizes).all() or not (sizes>0).all():
        raise ValueError('LF0 foot box sizes')
    return dict(mode=MODE,ids=list(ids),foot_sizes=sizes.tolist(),
                floor_z=float(cpu.geom_pos[ids[0],2]),target_depth=TARGET_DEPTH,
                fk_only=True,root_z_only=True)


def reset_witness(jp,model,data,pre,scope,limits,load_bw):
    """Same actual forward used for normal reset; no additional forward."""
    floor,left,right=scope['ids'];feet=jp.asarray([left,right])
    centers=data.geom_xpos[feet];rotations=data.geom_xmat[feet]
    floor_z=data.geom_xpos[floor,2]
    clearance=foot_clearances(jp,centers,rotations,jp.asarray(model.geom_size)[feet],floor_z)
    c=data.contact;g=c.geom
    allowed=(((g[:,0]==floor)&((g[:,1]==left)|(g[:,1]==right)))|
             ((g[:,1]==floor)&((g[:,0]==left)|(g[:,0]==right))))
    active=c.dist<c.includemargin
    q=data.qpos;old=pre.get('pose_qpos',pre['sampled_qpos']);eps=limits['euler_abs']
    quat=q[3:7];norm=jp.linalg.norm(quat)
    tilt_cos=1-2*(quat[1]**2+quat[2]**2)/jp.maximum(norm**2,1e-15)
    valid=(jp.all(jp.isfinite(q))&jp.all(jp.isfinite(pre['before_clearance']))
           &jp.all(jp.isfinite(clearance))&jp.all(jp.isfinite(c.dist))
           &jp.all(q[:2]==old[:2])&jp.all(q[7:]==old[7:])
           &jp.all(jp.abs(q[3:7]-old[3:7])<=eps)
           &(jp.abs(q[2]-old[2]-pre['delta_z'])<=eps)
           &(jp.abs(jp.min(clearance)+scope['target_depth'])<=eps)
           &(jp.min(clearance)>=-limits['reset_max_penetration'])
           &(jp.abs(floor_z-scope['floor_z'])<=eps)
           &(q[2]>=limits['reset_min_height'])
           &(jp.abs(norm-1)<=limits['reset_quat_error'])
           &(tilt_cos>=math.cos(math.radians(limits['reset_max_tilt_deg'])))
           &jp.any(active)&jp.all(~active|allowed)
           &jp.all(~active|(c.dist>=-limits['reset_max_penetration']))
           &jp.all(jp.isfinite(load_bw))&(jp.sum(load_bw)>=limits['reset_min_load_bw']))
    extra={}
    if 'collision_pose' in scope:
        extra=collision_pose_actual(jp,model,data,pre,scope['collision_pose'])
        valid=valid&extra['pose_actual_valid']
    return dict(pre,after_clearance=clearance,centers=centers,rotations=rotations,
                load_bw=load_bw,valid=valid,**extra)


def reset_diagnostic(np,state,*,include_solver=False):
    """Read-only actual reset data, including inactive slots; no physics call.

    Nonfinite values are explicitly strings in diagnostic-only JSON so the
    STOP evidence can survive a nonfinite reset. Never used to grant PASS.
    """
    d=state.data
    c=d.contact
    def value(x):
        a=np.asarray(x)
        if a.dtype.kind in 'fc' and not np.isfinite(a).all():
            def clean(v):
                if isinstance(v,list):return [clean(y) for y in v]
                return v if math.isfinite(v) else str(v)
            return clean(a.tolist())
        return a.tolist()
    velocities=np.asarray(d.efc_J)@np.asarray(d.qvel)
    forces=np.asarray(d.efc_force)
    contacts=[]
    for i,(a,dim) in enumerate(zip(c.efc_address,c.dim)):
        a,dim=int(a),int(dim)
        n=1 if dim==1 else 2*(dim-1)
        valid=0<=a and a+n<=len(forces)
        contacts.append(dict(slot=i,geom=value(c.geom[i]),distance=value(c.dist[i]),
            margin=value(c.includemargin[i]),address=a,dim=dim,
            normal_velocity=value(np.mean(velocities[a:a+n])) if valid else None,
            normal_force=value(np.sum(forces[a:a+n])) if valid else None))
    result=dict(qpos=value(d.qpos),qvel=value(d.qvel),
        geometry={k:value(v) for k,v in state.info['lf0_reset_geometry'].items()},
        contact_valid=bool(state.info['lf0_contact_valid']),contacts=contacts)
    if include_solver:
        keys=('ctrl','qacc','qacc_smooth','qacc_warmstart','qfrc_smooth','qfrc_constraint','efc_J','efc_aref','efc_force','efc_type')
        result['solver']={k:value(getattr(d,k)) for k in keys}
    return result


def batch_reset_failure(jax,np,state,eligible,valid,*,include_solver=False):
    """Record all invalid lane IDs; bounded detailed sample, no retry."""
    eligible=np.asarray(eligible,dtype=bool);valid=np.asarray(valid,dtype=bool)
    if eligible.ndim!=1 or valid.shape!=eligible.shape:
        raise ValueError('batch reset failure mask')
    n=len(eligible);finite=np.ones(n,dtype=bool)
    for x in jax.tree_util.tree_leaves(state):
        a=np.asarray(x)
        if a.dtype.kind in 'fc':
            if a.ndim<1 or a.shape[0]!=n:
                raise ValueError('batch reset failure leaf')
            finite &= np.all(np.isfinite(a).reshape(n,-1),axis=1)
    bad=np.flatnonzero((eligible&~valid)|~finite)
    sample=[]
    for i in bad[:8]:
        one=jax.tree_util.tree_map(lambda x: x[int(i)],state)
        sample.append(dict(lane=int(i),reset=reset_diagnostic(np,one,include_solver=include_solver)))
    result=dict(eligible_lanes=np.flatnonzero(eligible).tolist(),
        invalid_lanes=bad.tolist(),nonfinite_lanes=np.flatnonzero(~finite).tolist(),
        detailed_lanes=sample,detail_limit=8)
    if include_solver:
        g=state.info['lf0_reset_geometry']
        load=np.asarray(g['load_bw']);margin=np.asarray(g['pose_actual_support_margin'])
        geom=np.asarray(g['valid']);contact=np.asarray(state.info['lf0_contact_valid'])
        idx=np.asarray(g['pose_index'])
        def number(x):return float(x) if math.isfinite(float(x)) else str(float(x))
        result['invalid_summary']=[dict(lane=int(i),load_bw=[number(v) for v in load[i]],
            support_margin=number(margin[i]),geometry_valid=bool(geom[i]),contact_valid=bool(contact[i]),
            pose_index=int(idx[i]),finite=bool(finite[i])) for i in bad]
    return result


# R9: bounded geometry-only projection, largest feasible retained deviation
# on a frozen discrete ladder. No random draws, solver, forward or integration.
POSE_MODE='LF0_COLLISION_FREE_LADDER_V1'
POSE_ALPHAS=(1.,.875,.75,.625,.5,.375,.25,.125,0.)
SELF_PAIRS=((8,55),(22,71),(17,31))


def capsule_gap(xp,p,r,s,q,t,u):
    """Exact segment distance from endpoint projections and interior candidate."""
    a=p-r[:,2]*s[1];b=p+r[:,2]*s[1]
    c=q-t[:,2]*u[1];d=q+t[:,2]*u[1]
    v=b-a;w=d-c;z=a-c
    vv=xp.sum(v*v);ww=xp.sum(w*w);vw=xp.sum(v*w)
    def pt(x,y,e):
        h=e-y
        h2=xp.sum(h*h)
        k=xp.clip(xp.sum((x-y)*h)/xp.where(h2>0,h2,1.),0.,1.)
        return xp.sum((x-y-k*h)**2)
    ds=xp.minimum(xp.minimum(pt(a,c,d),pt(b,c,d)),xp.minimum(pt(c,a,b),pt(d,a,b)))
    cross=xp.cross(v,w);den=xp.sum(cross*cross)
    # Cross-product formula avoids cancellation in vv*ww-vw**2.
    k=xp.sum(xp.cross(w,z)*cross)/xp.where(den>0,den,1.)
    l=xp.sum(xp.cross(v,z)*cross)/xp.where(den>0,den,1.)
    interior=xp.sum((z+k*v-l*w)**2)
    ds=xp.minimum(ds,xp.where((den>0)&(k>=0)&(k<=1)&(l>=0)&(l<=1),interior,ds))
    return xp.sqrt(xp.maximum(ds,0.))-s[0]-u[0]


def box_separation(xp,p,r,s,q,t,u):
    """SAT separating-axis gap certificate (not Euclidean box distance)."""
    cross=xp.cross(r.T[:,None,:],t.T[None,:,:]).reshape((9,3))
    axes=xp.concatenate((r.T,t.T,cross),axis=0)
    norm=xp.linalg.norm(axes,axis=1)
    nondegenerate=norm>1e-6  # discard near-parallel cross axes, conservative SAT
    unit=axes/xp.where(nondegenerate,norm,1.)[:,None]
    gap=xp.abs(unit@(q-p))-xp.abs(unit@r)@s-xp.abs(unit@t)@u
    # Degenerate cross axes are not separating axes.
    return xp.max(xp.where(nondegenerate,gap,-xp.inf))


def pose_gaps(xp,centers,rotations,sizes):
    # Flat geometry inventory: 8,55,22,71,17,31.
    a,b,c,d,e,f=range(6)
    def args(i,j):return centers[i],rotations[i],sizes[i],centers[j],rotations[j],sizes[j]
    return xp.stack((capsule_gap(xp,*args(a,b)),capsule_gap(xp,*args(c,d)),
                     box_separation(xp,*args(e,f))))


R13_MODE='LF0_LOCAL_MIN_DEVIATION_BANK_V1'
R13_LABELS=('sample','symmetric_full','symmetric_half','symmetric_quarter','neutral_legs',
            'symmetric_full_upper_half','neutral_legs_upper_half','symmetric_full_upper_neutral','neutral_all')
R13_LEG_NAMES=tuple(side+'_'+name+'_joint' for side in ('left','right') for name in
                    ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'))


def r13_candidates(jp,sampled,neutral):
    """Nine fixed candidates, no RNG or dynamics. Least-squares sagittal deltas.

    Match leg hip/knee deviations and preserve neutral sum of pitch angles.
    This is a finite bank, not continuous inverse kinematics or solver proof.
    """
    d=sampled-neutral
    h=(d[0]+d[6])*.5;k=(d[3]+d[9])*.5;a=(d[4]+d[10])*.5
    x=(2*h-k-a)/3;y=(2*k-h-a)/3
    leg=jp.stack((x,jp.zeros_like(x),jp.zeros_like(x),y,-x-y,jp.zeros_like(x))*2)
    def make(l,u):
        return jp.concatenate((neutral[:12]+l*leg,
                               jp.where(u==1,sampled[12:],neutral[12:]+u*d[12:])))
    return jp.stack((sampled,make(1.,1.),make(.5,1.),make(.25,1.),make(0.,1.),
                     make(1.,.5),make(0.,.5),make(1.,0.),neutral))


class ResetModelBindingError(ValueError):
    """Bounded native representation witness; does not grant qualification."""
    def __init__(self,reason,detail):
        super().__init__(reason)
        self.diagnostic=dict(schema='LF0_R14_MODEL_BINDING_FAILURE_1',stage='PRE_N1',
                             status='STOP',reason=reason,detail=detail)


def _binding_value(value):
    # Restrict diagnostics to a small JSON-safe view, even for malformed data.
    if type(value) in (tuple,list):
        return dict(container=type(value).__name__,length=len(value),
                    values=[_binding_scalar(v) for v in value[:4]])
    return _binding_scalar(value)


def _binding_scalar(value):
    if type(value) is float:
        return value if math.isfinite(value) else str(value)
    if type(value) is int:
        return value if -(2**63)<=value<2**63 else 'out_of_int64'
    if type(value) is str:return value[:128]
    if value is None or type(value) is bool:return value
    return dict(type=type(value).__name__[:64])


def r13_model_scope(np,model):
    rows=model['rows']
    if len(rows)!=29:
        raise ResetModelBindingError('R13 exact leg joint mapping',dict(row_count=len(rows),expected=29))
    axes=((0.,1.,0.),(1.,0.,0.),(0.,0.,1.),(0.,1.,0.),(0.,1.,0.),(1.,0.,0.))*2
    from .foundation_contract import JOINTS
    for i,r in enumerate(rows):
        expected=dict(name=JOINTS[i],joint=i+1,qpos=i+7,dof=i+6,actuator=i)
        actual={k:r.get(k) for k in expected}
        if (type(actual['name']) is not str or actual['name']!=expected['name']
                or any(type(actual[k]) is not int or actual[k]!=expected[k] for k in ('joint','qpos','dof','actuator'))):
            raise ResetModelBindingError('R13 joint axis/address binding',dict(index=i,field='address_or_name',
                expected=expected,actual={k:_binding_value(v) for k,v in actual.items()}))
        if i<12:
            axis=r.get('axis')
            # Actual compiled_witness uses tuple; persisted JSON uses list.
            # No casting/rounding or approximate comparison of numeric values.
            if (type(axis) not in (tuple,list) or len(axis)!=3
                or any(type(v) not in (int,float) for v in axis)
                or not np.array_equal(np.asarray(axis),np.asarray(axes[i]))):
                raise ResetModelBindingError('R13 joint axis/address binding',dict(index=i,field='axis',
                    joint_name=expected['name'],expected=list(axes[i]),actual=_binding_value(axis),
                    joint=i+1,qpos=i+7,dof=i+6,actuator=i))
    q=np.asarray(model['neutral'][7:])
    if (q.shape!=(29,) or q.dtype.kind not in 'fiu' or not np.isfinite(q).all()
        or not np.array_equal(q[:6],q[6:12]) or np.any(q[[1,2,5,7,8,11]]!=0)):
        raise ResetModelBindingError('R13 neutral symmetry',dict(shape=list(q.shape)))
    bounds=[]
    for i,r in enumerate(rows):
        ranges=[]
        for key in ('control_range','joint_range'):
            v=r.get(key)
            if (type(v) not in (list,tuple) or len(v)!=2 or any(type(x) not in (int,float) for x in v)
                    or not all(math.isfinite(x) for x in v) or v[0]>v[1]):
                raise ResetModelBindingError('R13 joint domain',dict(index=i,field=key,joint_name=r['name'],actual=_binding_value(v)))
            ranges.append(v)
        lo=max(v[0] for v in ranges);hi=min(v[1] for v in ranges)
        if not lo<=q[i]<=hi:
            raise ResetModelBindingError('R13 joint domain',dict(index=i,joint_name=r['name'],
                bounds=[lo,hi],neutral=float(q[i])))
        bounds.append([lo,hi])
    return dict(candidate_mode=R13_MODE,candidate_labels=list(R13_LABELS),joint_bounds=bounds)


def collision_pose_scope(mj,np,cpu,device,model,limits):
    ids=[i for pair in SELF_PAIRS for i in pair]
    names=('left_thigh','left_hand_collision','right_thigh','right_hand_collision','left_foot','right_foot')
    if tuple(int(cpu.geom(n).id) for n in names)!=tuple(ids):
        raise ValueError('R9 self geometry IDs')
    expected={(a,b,1) for a,b in SELF_PAIRS}
    floor=model['geom_ids']['floor']
    expected|={(floor,model['geom_ids'][k],3) for k in ('left_foot','right_foot')}
    if {(min(r['geom1'],r['geom2']),max(r['geom1'],r['geom2']),r['dim']) for r in model['explicit_contact_pairs']}!=expected or cpu.npair!=5:
        raise ValueError('R9 explicit pair inventory')
    for name in ('pair_geom1','pair_geom2','pair_dim','pair_margin','pair_gap'):
        a=np.asarray(getattr(cpu,name));b=np.asarray(getattr(device,name))
        if a.shape!=b.shape or not np.array_equal(a.astype(b.dtype),b):raise ValueError('R9 model '+name)
    if np.any(np.asarray(cpu.pair_margin)!=0) or np.any(np.asarray(cpu.pair_gap)!=0):
        raise ValueError('R9 zero margin/gap scope')
    kinds=[int(cpu.geom_type[i]) for i in ids]
    if kinds!=[int(mj.mjtGeom.mjGEOM_CAPSULE)]*4+[int(mj.mjtGeom.mjGEOM_BOX)]*2:
        raise ValueError('R9 shape scope')
    sizes=np.asarray(device.geom_size)[ids]
    if not np.isfinite(sizes).all() or not np.all(sizes[:4,:2]>0) or not np.all(sizes[4:]>0):
        raise ValueError('R9 geometry size')
    return dict(mode=POSE_MODE,ids=ids,pairs=[list(x) for x in SELF_PAIRS],
                sizes=sizes.tolist(),alphas=list(POSE_ALPHAS),clearance=limits['euler_abs'],
                support_min_depth=limits['contact_distance'],support_mode='LF0_BILATERAL_SOLE_DEPTH_V1',
                **r13_model_scope(np,model),
                model_fields={k:np.asarray(getattr(device,k)).tolist() for k in
                              ('geom_size','geom_type','pair_geom1','pair_geom2','pair_dim','pair_margin','pair_gap')})


def align_feasible_reset(jax,jp,kinematics,model,qpos,ids,scope,neutral):
    """At most nine FK candidates, no retries of the actual reset.

    Preserve the sampled pose exactly at alpha=1. For invalid samples choose
    the first certified pose on the fixed ladder, not a continuous optimum.
    """
    if scope.get('candidate_mode')==R13_MODE:
        return align_local_reset(jax,jp,kinematics,model,qpos,ids,scope,neutral)
    indices=jp.asarray(scope['ids']);sizes=jp.asarray(model.geom_size)[indices]
    alpha=jp.asarray(POSE_ALPHAS,dtype=qpos.dtype)
    neutral=jp.asarray(neutral,dtype=qpos.dtype)
    def candidate(i):
        q=qpos.at[7:].set(jp.where(i==0,qpos[7:],neutral[7:]+alpha[i]*(qpos[7:]-neutral[7:])))
        pose=kinematics(model,Pose(qpos=q))
        centers=pose.geom_xpos[indices];rot=pose.geom_xmat[indices]
        gaps=pose_gaps(jp,centers,rot,sizes)
        feet=jp.asarray(ids[1:])
        before=foot_clearances(jp,pose.geom_xpos[feet],pose.geom_xmat[feet],
                               jp.asarray(model.geom_size)[feet],pose.geom_xpos[ids[0],2])
        ok=jp.all(jp.isfinite(q))&jp.all(jp.isfinite(gaps))&jp.all(gaps>=scope['clearance'])&jp.all(jp.isfinite(before))
        if 'support_min_depth' in scope:
            margin=support_margin(jp,centers[4:],rot[4:],sizes[4:])
            ok=ok&jp.isfinite(margin)&(margin>=scope['support_min_depth']+scope['clearance'])&jp.all(rot[4:,2,2]>0)
        return q,gaps,before,centers,rot,ok
    first=candidate(jp.int32(0))
    def cond(carry):
        i,_,_,_,_,_,ok,_,_,_=carry
        return (i<len(POSE_ALPHAS)-1)&~ok
    def step(carry):
        i,_,_,_,_,_,_,history,all_centers,all_rotations=carry
        i=i+1
        q,gaps,before,centers,rot,ok=candidate(i)
        return i,q,gaps,before,centers,rot,ok,history.at[i].set(gaps),all_centers.at[i].set(centers),all_rotations.at[i].set(rot)
    # Finite zero padding is never interpreted as a tested candidate.
    h=jp.zeros((len(POSE_ALPHAS),3),qpos.dtype).at[0].set(first[1])
    hc=jp.zeros((len(POSE_ALPHAS),6,3),qpos.dtype).at[0].set(first[3])
    hr=jp.zeros((len(POSE_ALPHAS),6,3,3),qpos.dtype).at[0].set(first[4])
    i,q,gaps,before,centers,rot,ok,h,hc,hr=jax.lax.while_loop(cond,step,(jp.int32(0),*first,h,hc,hr))
    delta=-jp.asarray(TARGET_DEPTH,dtype=qpos.dtype)-jp.min(before)
    aligned=q.at[2].add(delta)
    evidence=dict(sampled_qpos=qpos,pose_qpos=q,before_clearance=before,delta_z=delta,
                        pose_index=i,pose_valid=ok,pose_gaps=h,pose_centers=hc,pose_rotations=hr)
    if 'support_min_depth' in scope:
        margins=support_margin(jp,hc[:,4:],hr[:,4:],sizes[4:])
        evidence['pose_support_margin']=jp.where(jp.arange(len(POSE_ALPHAS))<=i,margins,0.)
    return aligned,evidence


def align_local_reset(jax,jp,kinematics,model,qpos,ids,scope,neutral):
    """Evaluate nine FK-only candidates, choose minimum squared joint deviation.

    The existing physical gate is still authoritative after the one real forward.
    All candidate geometry is retained, even candidates with a larger cost.
    """
    indices=jp.asarray(scope['ids']);sizes=jp.asarray(model.geom_size)[indices]
    feet=jp.asarray(ids[1:]);bounds=jp.asarray(scope['joint_bounds'],dtype=qpos.dtype)
    bank=r13_candidates(jp,qpos[7:],jp.asarray(neutral,dtype=qpos.dtype)[7:])
    def candidate(joints):
        q=qpos.at[7:].set(joints)
        pose=kinematics(model,Pose(qpos=q))
        c=pose.geom_xpos[indices];r=pose.geom_xmat[indices]
        g=pose_gaps(jp,c,r,sizes)
        before=foot_clearances(jp,pose.geom_xpos[feet],pose.geom_xmat[feet],jp.asarray(model.geom_size)[feet],pose.geom_xpos[ids[0],2])
        margin=support_margin(jp,c[4:],r[4:],sizes[4:])
        valid=(jp.all(jp.isfinite(q))&jp.all(jp.isfinite(g))&jp.all(g>=scope['clearance'])
               &jp.all(jp.isfinite(before))&jp.isfinite(margin)
               &(margin>=scope['support_min_depth']+scope['clearance'])&jp.all(r[4:,2,2]>0)
               &jp.all((joints>=bounds[:,0])&(joints<=bounds[:,1])))
        return g,before,c,r,margin,valid
    gaps,before,centers,rot,margins,valid=jax.lax.map(candidate,bank)
    cost=jp.sum(jp.square(bank-qpos[7:]),axis=-1)
    i=jp.argmin(jp.where(valid,cost,jp.inf)).astype(jp.int32)
    i=jp.where(jp.any(valid),i,jp.int32(8))
    q=qpos.at[7:].set(bank[i]);delta=-jp.asarray(TARGET_DEPTH,dtype=qpos.dtype)-jp.min(before[i])
    return q.at[2].add(delta),dict(sampled_qpos=qpos,pose_qpos=q,before_clearance=before[i],delta_z=delta,
        pose_index=i,pose_valid=valid[i],pose_gaps=gaps,pose_centers=centers,pose_rotations=rot,pose_support_margin=margins)


def collision_pose_actual(jp,model,data,pre,scope):
    ids=jp.asarray(scope['ids'])
    centers=data.geom_xpos[ids];rot=data.geom_xmat[ids]
    gaps=pose_gaps(jp,centers,rot,jp.asarray(model.geom_size)[ids])
    result=dict(pose_actual_centers=centers,pose_actual_rotations=rot,pose_actual_gaps=gaps,
                pose_actual_valid=pre['pose_valid']&jp.all(jp.isfinite(gaps))&jp.all(gaps>=0.))
    if 'support_min_depth' in scope:
        margin=support_margin(jp,centers[4:],rot[4:],jp.asarray(model.geom_size)[ids][4:])
        result['pose_actual_support_margin']=margin
        result['pose_actual_valid']=result['pose_actual_valid']&jp.isfinite(margin)&(margin>=scope['support_min_depth'])&jp.all(rot[4:,2,2]>0)
    return result
