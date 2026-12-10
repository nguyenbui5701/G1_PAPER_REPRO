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
    q=data.qpos;old=pre['sampled_qpos'];eps=limits['euler_abs']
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
    return dict(pre,after_clearance=clearance,centers=centers,rotations=rotations,
                load_bw=load_bw,valid=valid)


def reset_diagnostic(np,state):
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
    return dict(qpos=value(d.qpos),qvel=value(d.qvel),
        geometry={k:value(v) for k,v in state.info['lf0_reset_geometry'].items()},
        contact_valid=bool(state.info['lf0_contact_valid']),
        contacts=contacts)


def batch_reset_failure(jax,np,state,eligible,valid):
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
        sample.append(dict(lane=int(i),reset=reset_diagnostic(np,one)))
    return dict(eligible_lanes=np.flatnonzero(eligible).tolist(),
        invalid_lanes=bad.tolist(),nonfinite_lanes=np.flatnonzero(~finite).tolist(),
        detailed_lanes=sample,detail_limit=8)
