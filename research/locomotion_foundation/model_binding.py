"""LF0 held model and native extraction adapters. No imports of native libraries."""
import hashlib
import math
from pathlib import Path
from .foundation_contract import JOINTS, NEUTRAL, reset_envelope
from .source_inventory import ASSET_GROUPS, asset_inventory


def verified_assets(root):
    """Read exact asset bytes, verify the bytes actually returned to compiler."""
    receipt=asset_inventory(root)
    if receipt['reasons']:
        raise ValueError('asset inventory: '+str(receipt['reasons']))
    assets={}
    for group,_,pins in ASSET_GROUPS:
        for name,(pin,size) in pins.items():
            raw=(Path(root)/group/name).read_bytes()
            if len(raw)!=size or hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=pin or name in assets:
                raise ValueError('asset changed: '+name)
            assets[name]=raw
    return assets


def compile_flat_model(mj, root):
    """Held callable, NOT a launcher. Caller must obtain native authority.
    
    Does not import Playground, download assets, or change installed files.
    Candidate explicitly uses source default restricted_joint_range=False
    (full XML joint limits).
    """
    assets=verified_assets(root)
    scene=assets['scene_mjx_feetonly_flat_terrain.xml'].decode('utf-8')
    model=mj.MjModel.from_xml_string(scene, assets=assets)
    model.opt.timestep=.002
    return model


def compiled_witness(mj, model):
    """Extract actual compiled IDs, gains, bias, gear and joint force limits."""
    def row(x): return tuple(float(v) for v in x)
    if (model.nq,model.nv,model.nu,model.njnt)!=(36,35,29,30):
        raise ValueError('compiled dimensions')
    if model.jnt_type[0]!=mj.mjtJoint.mjJNT_FREE or model.jnt_qposadr[0]!=0 or model.jnt_dofadr[0]!=0:
        raise ValueError('free root')
    q=row(model.keyframe('knees_bent').qpos)
    if len(q)!=36 or not all(math.isfinite(x) for x in q) or any(abs(a-b)>1e-8 for a,b in zip(q[7:],NEUTRAL)):
        raise ValueError('neutral keyframe')
    rows=[]
    for i,name in enumerate(JOINTS):
        j=int(model.joint(name).id)
        a=int(model.actuator(name).id)
        if j!=i+1 or a!=i or int(model.jnt_qposadr[j])!=i+7 or int(model.jnt_dofadr[j])!=i+6:
            raise ValueError('joint/actuator order '+name)
        gear=row(model.actuator_gear[a])
        gain=row(model.actuator_gainprm[a])
        bias=row(model.actuator_biasprm[a])
        if (int(model.actuator_trnid[a,0])!=j or model.actuator_trntype[a]!=mj.mjtTrn.mjTRN_JOINT
            or model.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE or gear!=(1.,0.,0.,0.,0.,0.)
            or model.actuator_dyntype[a]!=mj.mjtDyn.mjDYN_NONE
            or model.actuator_gaintype[a]!=mj.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[a]!=mj.mjtBias.mjBIAS_AFFINE
            or not all(math.isfinite(x) for x in (*gain,*bias))
            or gain[0]<=0 or bias[0]!=0 or bias[1]!=-gain[0] or bias[2]>0
            or not bool(model.jnt_limited[j]) or not bool(model.actuator_ctrllimited[a])):
            raise ValueError('unqualified position actuator '+name)
        jf=row(model.jnt_actfrcrange[j])
        if not bool(model.jnt_actfrclimited[j]) or not all(math.isfinite(x) for x in jf) or not jf[0]<0<jf[1]:
            raise ValueError('joint force range '+name)
        ar=row(model.actuator_forcerange[a])
        al=bool(model.actuator_forcelimited[a])
        if not all(math.isfinite(x) for x in ar) or (al and not ar[0]<0<ar[1]):
            raise ValueError('actuator force range '+name)
        rows.append(dict(name=name,joint=j,actuator=a,qpos=i+7,dof=i+6,gear=gear,gain=gain,bias=bias,
                         joint_range=row(model.jnt_range[j]),control_range=row(model.actuator_ctrlrange[a]),
                         joint_force_range=jf,actuator_force_range=ar,actuator_force_limited=al,
                         damping=float(model.dof_damping[i+6]),armature=float(model.dof_armature[i+6]),
                         axis=row(model.jnt_axis[j])))
    envelope=reset_envelope(JOINTS,q[7:],[x['control_range'] for x in rows],[True]*29,[x['joint_range'] for x in rows])
    if not all(x[3] and x[4] for x in envelope):
        raise ValueError('reset envelope outside compiled range')
    geoms={name:int(model.geom(name).id) for name in ('floor','left_foot','right_foot')}
    if len(set(geoms.values()))!=3 or int(model.geom_bodyid[geoms['floor']])!=0:
        raise ValueError('flat contact identity')
    mass=float(sum(model.body_mass))
    if not math.isfinite(mass) or mass<=0:
        raise ValueError('mass')
    if (model.na!=0 or int(model.opt.disableflags)&int(mj.mjtDisableBit.mjDSBL_ACTUATION|mj.mjtDisableBit.mjDSBL_CLAMPCTRL)
        or any(bool(v) for v in model.jnt_actgravcomp)):
        raise ValueError('unqualified actuator flags/gravity compensation')
    pairs=[dict(geom1=int(model.pair_geom1[i]),geom2=int(model.pair_geom2[i]),
                dim=int(model.pair_dim[i])) for i in range(model.npair)]
    if any(min(p['geom1'],p['geom2'])<0 or max(p['geom1'],p['geom2'])>=model.ngeom for p in pairs):
        raise ValueError('compiled contact pair identity')
    return dict(rows=rows,neutral=q,reset_envelope=envelope,geom_ids=geoms,mass=mass,
                explicit_contact_pairs=pairs,geom_count=int(model.ngeom),
                actuator_gravity_compensation=False,disableflags=int(model.opt.disableflags),
                geom_contype=[int(v) for v in model.geom_contype],
                geom_conaffinity=[int(v) for v in model.geom_conaffinity],
                gravity=row(model.opt.gravity),timestep=float(model.opt.timestep),
                compiled_schema_pass=True,reset_native_verified=False,runtime_authorized=False)


def cpu_reset_witness(mj, np, model, qpos, qvel):
    """Read actual reset forward state; no integration or policy step.
    No penetration/settling threshold is approved by this function.
    """
    if qpos.shape!=(36,) or qvel.shape!=(35,) or not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError('reset state')
    d=mj.MjData(model)
    d.qpos[:]=qpos
    d.qvel[:]=qvel
    d.ctrl[:]=qpos[7:]
    initial=dict(qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),
                 act=d.act.tolist(),time=float(d.time),qacc_warmstart=d.qacc_warmstart.tolist())
    mj.mj_forward(model,d)
    if mj.mj_isSparse(model):raise ValueError('LF0 CPU dense constraint witness required')
    jacobian=np.asarray(d.efc_J).reshape(d.nefc,model.nv)
    contacts=[]
    for i in range(d.ncon):
        c=d.contact[i]
        force=np.zeros(6)
        mj.mj_contactForce(model,d,i,force)
        velocities=[]; jacobians=[]
        for geom in (int(c.geom1),int(c.geom2)):
            jacp=np.zeros((3,model.nv))
            jacr=np.zeros((3,model.nv))
            mj.mj_jac(model,d,jacp,jacr,c.pos,int(model.geom_bodyid[geom]))
            velocities.append(jacp@d.qvel);jacobians.append(jacp)
        frame=np.asarray(c.frame).reshape(3,3)
        relative=velocities[1]-velocities[0]
        tangent=relative-np.dot(relative,frame[0])*frame[0]
        contacts.append(dict(id=i,geom=(int(c.geom1),int(c.geom2)),distance=float(c.dist),
                             efc_address=int(c.efc_address),force=force.tolist(),
                             point=c.pos.tolist(),frame=frame.tolist(),
                             relative_velocity=relative.tolist(),tangent_speed=float(np.linalg.norm(tangent)),
                             dim=int(c.dim),friction=c.friction.tolist(),margin=float(c.includemargin),
                             solref=c.solref.tolist(),solimp=c.solimp.tolist(),
                             jacobian_world=(jacobians[1]-jacobians[0]).tolist()))
    return dict(qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),contacts=contacts,
                initial=initial,act=d.act.tolist(),qacc_warmstart=d.qacc_warmstart.tolist(),
                qacc=d.qacc.tolist(),time=float(d.time),finite=bool(np.isfinite(d.qacc).all()),
                efc_J=jacobian.tolist(),efc_force=d.efc_force.tolist(),
                qfrc_constraint=d.qfrc_constraint.tolist(),qacc_smooth=d.qacc_smooth.tolist(),
                numerical_approved=False,reset_feasibility_pass=None)


def mjx_reset_witness(jax,np,support,model,data):
    """Same-state MJX active contact rows, including non-foot pairs."""
    c=data.contact
    d=np.asarray(c.dist)
    margin=np.asarray(c.includemargin)
    geom=np.asarray(c.geom)
    rows=[]
    if len(d)!=data.ncon or geom.shape!=(data.ncon,2):
        raise ValueError('MJX slot inventory')
    for i in range(data.ncon):
        if not np.isfinite(d[i]) or not np.isfinite(margin[i]):
            raise ValueError('MJX contact distance')
        if not d[i]<margin[i]:
            continue
        g=tuple(map(int,geom[i]))
        a=int(c.efc_address[i])
        dim=int(c.dim[i])
        width=1 if dim==1 else 2*(dim-1)
        if min(g)<0 or max(g)>=model.ngeom or dim not in (1,3,4,6) or not 0<=a<=data.efc_force.shape[0]-width:
            raise ValueError('MJX active contact address')
        point=c.pos[i]
        frame=np.asarray(c.frame[i]).reshape(3,3)
        v=[];jacobians=[]
        for k in g:
            jac,_=support.jac(model,data,point,int(model.geom_bodyid[k]))
            v.append(np.asarray(data.qvel@jac));jacobians.append(np.asarray(jac).T)
        rel=v[1]-v[0]
        tangent=rel-np.dot(rel,frame[0])*frame[0]
        force=np.asarray(support.contact_force(model,data,i))
        if not all(np.isfinite(x).all() for x in (point,frame,rel,force)):
            raise ValueError('MJX contact nonfinite')
        rows.append(dict(id=i,geom=g,distance=float(d[i]),efc_address=a,force=force.tolist(),
                         point=np.asarray(point).tolist(),frame=frame.tolist(),
                         relative_velocity=rel.tolist(),tangent_speed=float(np.linalg.norm(tangent)),
                         dim=dim,friction=np.asarray(c.friction[i]).tolist(),margin=float(margin[i]),
                         solref=np.asarray(c.solref[i]).tolist(),solimp=np.asarray(c.solimp[i]).tolist(),
                         jacobian_world=(jacobians[1]-jacobians[0]).tolist()))
    return dict(qpos=np.asarray(data.qpos).tolist(),qvel=np.asarray(data.qvel).tolist(),
                ctrl=np.asarray(data.ctrl).tolist(),act=np.asarray(data.act).tolist(),
                time=float(data.time),qacc_warmstart=np.asarray(data.qacc_warmstart).tolist(),
                qacc=np.asarray(data.qacc).tolist(),contacts=rows,
                efc_J=np.asarray(data.efc_J).tolist(),efc_force=np.asarray(data.efc_force).tolist(),
                qfrc_constraint=np.asarray(data.qfrc_constraint).tolist(),qacc_smooth=np.asarray(data.qacc_smooth).tolist(),
                slot_count=int(data.ncon),finite=bool(np.isfinite(data.qacc).all()))


def compare_model_copies(np,cpu,device):
    """Same compiled CPU model and actual transferred MJX fields."""
    fields=('jnt_qposadr','jnt_dofadr','jnt_range','jnt_limited','jnt_type',
            'actuator_trnid','actuator_trntype','actuator_gear','actuator_gainprm',
            'actuator_biasprm','actuator_ctrlrange','actuator_ctrllimited',
            'actuator_forcerange','actuator_forcelimited','jnt_actfrcrange',
            'jnt_actfrclimited','jnt_actgravcomp','dof_damping','dof_armature',
            'geom_bodyid','geom_contype','geom_conaffinity','pair_geom1','pair_geom2',
            'body_mass')
    import hashlib
    rows=[]
    for k in fields:
        a=np.asarray(getattr(cpu,k)); b=np.asarray(getattr(device,k))
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.array_equal(a.astype(b.dtype),b):
            raise ValueError('CPU/MJX model copy '+k)
        rows.append(dict(field=k,shape=list(b.shape),dtype=str(b.dtype),sha256=hashlib.sha256(b.tobytes()).hexdigest()))
    options={}
    for k in ('timestep','gravity','integrator','cone','disableflags','solver','iterations','ls_iterations','tolerance','ls_tolerance','impratio'):
        a=np.asarray(getattr(cpu.opt,k));b=np.asarray(getattr(device.opt,k))
        if a.shape!=b.shape or not np.array_equal(a.astype(b.dtype),b):
            raise ValueError('CPU/MJX option '+k)
        options[k]=b.tolist()
    return dict(fields=rows,options=options,match=True)


# LF0-only CPU-compatible plane/box corner selection; activated only in the
# authorized worker by install_plane_box_adapter after exact scope checks.
def plane_box_zero_margin_candidate(xp, plane_pos, normal, box_pos, box_mat, half_size):
    """Four static slots, CPU corner order, zero-margin flat-plane case.

    Caller must verify actual BOX/PLANE types, margin/gap and unit normal.
    No solver change and no contact-force fabrication. Invalid slots use
    distance 1 as in pinned MJX; downstream constraints must mask them.
    """
    ids=xp.arange(8,dtype=xp.int32)
    axes=xp.asarray([1,2,4],dtype=xp.int32)
    signs=xp.where((ids[:,None]&axes[None,:])!=0,1,-1).astype(half_size.dtype)
    corners=(signs*half_size)@box_mat.T
    local_dist=corners@normal
    dist=(box_pos-plane_pos)@normal+local_dist
    eligible=(dist<=0)&(local_dist<=0)
    # CPU iterates indices 0..7 and accepts at most the first four.
    order=xp.argsort(xp.where(eligible,ids,ids+8))[:4]
    valid=eligible[order]
    points=box_pos+corners[order]-.5*dist[order,None]*normal
    return dict(dist=xp.where(valid,dist[order],xp.ones_like(dist[order])),
                pos=xp.where(valid[:,None],points,box_pos),
                valid=valid,corner_index=xp.where(valid,order,-1))


COLLISION_CONVEX_BLOB='465ec2bb323b7f06d48428a1368c912417dcaf04'


def collision_source_witness(root,contract):
    """Read-only host/native source binding, no collision imports."""
    from .source_inventory import file_witness
    row=contract['extra_modules']['mujoco.mjx._src.collision_driver']
    path=(Path(root).parent/row['path']).resolve()
    convex=path.with_name('collision_convex.py')
    a=file_witness(path,row['sha256'])
    b=file_witness(convex,COLLISION_CONVEX_BLOB)
    if a['status']!='MATCH' or b['status']!='MATCH':
        raise ValueError('LF0 collision source pin')
    return dict(driver_sha256=a['sha256'],convex_sha256=b['sha256'],
                convex_blob=b['blob'],driver_path=str(path),convex_path=str(convex))


def cpu_contact_frame(xp,normal):
    """MuJoCo mju_makeFrame for the plane-box zero initial tangent."""
    n=normal/xp.linalg.norm(normal)
    axis=xp.where(xp.abs(n[1])<.5,xp.asarray([0.,1.,0.],dtype=n.dtype),
                  xp.asarray([0.,0.,1.],dtype=n.dtype))
    t=axis-xp.dot(n,axis)*n
    t=t/xp.linalg.norm(t)
    return xp.stack((n,t,xp.cross(n,t)))


def plane_box_scope(mj,np,cpu,device,driver,geom_ids):
    """Require two exact explicit flat floor/foot box pairs, zero margin/gap."""
    plane=int(mj.mjtGeom.mjGEOM_PLANE);box=int(mj.mjtGeom.mjGEOM_BOX)
    floor=int(geom_ids['floor'])
    feet=tuple(int(geom_ids[k]) for k in ('left_foot','right_foot'))
    allowed={(floor,k) for k in feet}
    if len(allowed)!=2 or floor in feet or int(cpu.geom_bodyid[floor])!=0:
        raise ValueError('LF0 adapter floor/foot scope')
    if int(cpu.geom_type[floor])!=plane or any(int(cpu.geom_type[k])!=box for k in feet):
        raise ValueError('LF0 adapter geom types')
    if int(cpu.opt.cone)!=0 or int(cpu.opt.enableflags)&int(mj.mjtEnableBit.mjENBL_OVERRIDE):
        raise ValueError('LF0 adapter cone/override')
    rows=[]
    for a,b,i in driver.geom_pairs(cpu):
        a,b,i=int(a),int(b),int(i)
        if (int(cpu.geom_type[a]),int(cpu.geom_type[b]))!=(plane,box):continue
        if (a,b) not in allowed or i<0 or int(cpu.pair_dim[i])!=3:
            raise ValueError('LF0 adapter unexpected plane-box pair')
        if float(cpu.pair_margin[i])!=0 or float(cpu.pair_gap[i])!=0:
            raise ValueError('LF0 adapter requires zero margin and gap')
        rows.append(dict(geom=[a,b],pair=i,dim=3,margin=0.,gap=0.))
    if len(rows)!=2 or {tuple(x['geom']) for x in rows}!=allowed:
        raise ValueError('LF0 adapter pair inventory')
    for name in ('geom_type','geom_size','geom_bodyid','pair_geom1','pair_geom2',
                 'pair_dim','pair_margin','pair_gap','pair_friction','pair_solref','pair_solimp'):
        a=np.asarray(getattr(cpu,name));b=np.asarray(getattr(device,name))
        if a.shape!=b.shape or not np.array_equal(a.astype(b.dtype),b):
            raise ValueError('LF0 adapter model field '+name)
    # MJX enumerator must preserve the same explicit pairs.
    actual={(int(a),int(b),int(i)) for a,b,i in driver.geom_pairs(device)
            if (int(device.geom_type[a]),int(device.geom_type[b]))==(plane,box)}
    if actual!={(x['geom'][0],x['geom'][1],x['pair']) for x in rows}:
        raise ValueError('LF0 adapter MJX pair scope')
    return sorted(rows,key=lambda x:x['geom'])


def make_plane_box_dispatch(jax,jp,original,pairs):
    """Four slots/pair; non-target IDs retain the original function."""
    def collide(m,d,key,geom):
        def one(g):
            a,b=g
            n=d.geom_xmat[a,:,2]
            w=plane_box_zero_margin_candidate(jp,d.geom_xpos[a],n,
                        d.geom_xpos[b],d.geom_xmat[b],m.geom_size[b])
            frame=jp.broadcast_to(cpu_contact_frame(jp,n),(4,3,3))
            return w['dist'],w['pos'],frame
        dist,pos,frame=jax.vmap(one)(geom)
        old_dist,old_pos,old_frame=original(m,d,key,geom)
        mask=jp.zeros((geom.shape[0],),dtype=jp.bool_)
        for a,b in pairs:
            mask=mask|((geom[:,0]==a)&(geom[:,1]==b))
        mask=jp.repeat(mask,4)
        return (jp.where(mask,dist.reshape(-1),old_dist),
                jp.where(mask[:,None],pos.reshape(-1,3),old_pos),
                jp.where(mask[:,None,None],frame.reshape(-1,3,3),old_frame))
    collide.ncon=4
    return collide


def install_plane_box_adapter(root,contract,api):
    """Only called from the already-authorized reserved native worker."""
    import os
    from mujoco.mjx._src import collision_driver as driver,collision_convex as convex
    if os.environ.get('LF0_NATIVE_ROLE')!='worker':
        raise ValueError('LF0 adapter worker role')
    receipt=collision_source_witness(root,contract)
    if (Path(driver.__file__).resolve()!=Path(receipt['driver_path']) or
        Path(convex.__file__).resolve()!=Path(receipt['convex_path'])):
        raise ValueError('LF0 adapter imported source identity')
    from mujoco.mjx._src.types import GeomType
    key=(GeomType.PLANE,GeomType.BOX)
    original=driver._COLLISION_FUNC[key]
    if original is not convex.plane_convex or original.ncon!=4:
        raise ValueError('LF0 adapter original function identity')
    env=api['env']
    rows=plane_box_scope(api['mj'],api['np'],env.mj_model,env.mjx_model,
                         driver,env.lf0_model_witness['geom_ids'])
    adapter=make_plane_box_dispatch(api['jax'],api['jp'],original,tuple(tuple(x['geom']) for x in rows))
    before=dict(driver._COLLISION_FUNC)
    driver._COLLISION_FUNC[key]=adapter
    def restore():
        intact=(driver._COLLISION_FUNC.get(key) is adapter and
                set(driver._COLLISION_FUNC)==set(before) and
                all(driver._COLLISION_FUNC[k] is v for k,v in before.items() if k!=key))
        driver._COLLISION_FUNC[key]=original
        if not intact:raise ValueError('LF0 collision dispatch drift')
    return dict(receipt,mode='LF0_CPU_PLANE_BOX_ZERO_MARGIN_V1',pairs=rows,
                static_slots_per_pair=4,process_local=True),restore
