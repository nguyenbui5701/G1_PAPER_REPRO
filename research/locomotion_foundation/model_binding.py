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
            'body_mass','body_parentid','body_rootid','geom_size','geom_type','pair_dim','pair_margin','pair_gap')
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


# LF0-R3: CPU finite-iteration search semantics, scoped to the reserved worker.
SOLVER_BLOB='6d3d4f212223afeca8a0020f9e9c9c29855cd19b'
CONSTRAINT_BLOB='e778bcd8e5076aa3a9e49ae9b8f97819d74ea884'
CPU_SOLVER_REFERENCE='29f30a2e3995deb18fcb61964110805dcdb97964'
CPU_FORWARD_REFERENCE='08f33625f8d72c4734a4b2edca8398a82fac313e'


def solver_source_witness(root,contract):
    """Exact installed MJX sources; CPU upstream blobs are references, not binary proof."""
    from .source_inventory import file_witness
    row=contract['extra_modules']['mujoco.mjx._src.collision_driver']
    directory=(Path(root).parent/row['path']).resolve().parent
    receipt=dict(cpu_solver_reference_blob=CPU_SOLVER_REFERENCE,
                 cpu_forward_reference_blob=CPU_FORWARD_REFERENCE)
    for name,pin in (('solver',SOLVER_BLOB),('constraint',CONSTRAINT_BLOB)):
        path=directory/(name+'.py')
        w=file_witness(path,pin)
        if w['status']!='MATCH':raise ValueError('LF0 solver source pin '+name)
        receipt.update({name+'_path':str(path),name+'_blob':w['blob'],name+'_sha256':w['sha256']})
    return receipt


def cpu_style_alpha(jax,jp,point,gtol,budget,zero):
    """CPU CGsearch control flow; point returns [alpha,cost,slope,curvature].

    Preserve evaluation-count semantics, including the upstream bracket-update
    evaluations after the midpoint. Not a convergence-budget expansion.
    """
    lax=jax.lax
    p0=point(zero)
    def step(p):
        return point(p[0]-p[2]/jp.where(p[3]>0,p[3],jp.asarray(1e-15,dtype=p.dtype)))
    p1=step(p0)
    p1=jp.where(p0[1]<p1[1],p0,p1)
    direction=jp.where(p1[2]<0,1,-1)
    def cond(st):
        a,b,n,moved=st
        return (n<budget)&(jp.abs(a[2])>=gtol)&(a[2]*direction<=-gtol)
    def body(st):
        a,b,n,moved=st
        return step(a),a,n+1,jp.asarray(True)
    p1,p2,count,moved=lax.while_loop(cond,body,(p1,p1,jp.asarray(2),jp.asarray(False)))
    def bracket(args):
        a,b,n=args
        an,bn=step(a),a
        def update(p,pn,cs):
            changed=jp.asarray(False)
            for c in cs:
                take=((p[2]<c[2])&(c[2]<0))|((p[2]>c[2])&(c[2]>0))
                p=jp.where(take,c,p)
                changed=changed|take
            pn=lax.cond(changed,step,lambda _:pn,p)
            return p,pn,changed
        def cond2(st):return (st[4]<budget)&~st[5]
        def body2(st):
            a,b,an,bn,n,done,alpha=st
            mid=point(.5*(a[0]+b[0]));cs=(an,bn,mid)
            valid=jp.stack([jp.abs(c[2])<gtol for c in cs]);costs=jp.stack([c[1] for c in cs])
            best=jp.argmin(jp.where(valid,costs,jp.inf));converged=jp.any(valid)
            def finish(_):return a,b,an,bn,n+1,jp.asarray(True),jp.stack(cs)[best,0]
            def advance(_):
                aa,aan,ca=update(a,an,cs);bb,bbn,cb=update(b,bn,cs)
                return aa,bb,aan,bbn,n+1+ca.astype(n.dtype)+cb.astype(n.dtype),~(ca|cb),mid[0]
            return lax.cond(converged,finish,advance,operand=None)
        a,b,an,bn,n,done,alpha=lax.while_loop(cond2,body2,(a,b,an,bn,n+1,jp.asarray(False),zero))
        best=jp.where(a[1]<=b[1],a,b)
        return jp.where(done,alpha,jp.where(best[1]<p0[1],best[0],zero))
    return lax.cond((jp.abs(p1[2])<gtol)|(count>=budget)|~moved,lambda _:p1[0],bracket,(p1,p2,count))


def make_cpu_style_linesearch(jax,jp,solver,original,nv):
    """Reuse pinned MJX objective/gradient/Hessian; replace only search control flow."""
    def search(m,d,ctx):
        if (m.nv!=nv or m.opt.solver!=solver.SolverType.NEWTON or
                m.opt.cone!=solver.ConeType.PYRAMIDAL or m.opt.iterations!=3 or m.opt.ls_iterations!=5):
            return original(m,d,ctx)
        smag=solver.math.norm(ctx.search)
        gtol=m.opt.tolerance*m.opt.ls_tolerance*smag*m.stat.meaninertia*max(1,m.nv)
        mv=solver.support.mul_m(m,d,ctx.search);jv=d.efc_J@ctx.search
        quad_gauss=jp.stack((ctx.gauss,jp.dot(ctx.search,ctx.Ma)-jp.dot(ctx.search,d.qfrc_smooth),
                            .5*jp.dot(ctx.search,mv)))
        quad=(jp.stack((.5*ctx.Jaref*ctx.Jaref,jv*ctx.Jaref,.5*jv*jv))*d.efc_D).T
        def point(a):
            p=solver._LSPoint.create(m,d,ctx,a,jv,quad,quad_gauss,0.,0.,0.,0.)
            return jp.stack((p.alpha,p.cost,p.deriv_0,p.deriv_1))
        zero=jp.asarray(0.,dtype=ctx.qacc.dtype)
        alpha=jax.lax.cond(smag<solver.mujoco.mjMINVAL,lambda _:zero,
                           lambda _:cpu_style_alpha(jax,jp,point,gtol,m.opt.ls_iterations,zero),
                           operand=None)
        return ctx.replace(qacc=ctx.qacc+ctx.search*alpha,Ma=ctx.Ma+mv*alpha,
                           Jaref=ctx.Jaref+jv*alpha)
    return search


def install_cpu_style_solver_adapter(root,contract,api):
    """Worker only: flat G1 Newton/pyramidal model, unchanged numerical settings."""
    import os
    from mujoco.mjx._src import solver,constraint,forward
    if os.environ.get('LF0_NATIVE_ROLE')!='worker':raise ValueError('LF0 solver worker role')
    receipt=solver_source_witness(root,contract)
    for module,name in ((solver,'solver'),(constraint,'constraint')):
        if Path(module.__file__).resolve()!=Path(receipt[name+'_path']):
            raise ValueError('LF0 solver imported origin '+name)
    if (forward.solver is not solver or solver.solve.__globals__.get('_linesearch') is not solver._linesearch
            or Path(solver._linesearch.__code__.co_filename).resolve()!=Path(receipt['solver_path'])):
        raise ValueError('LF0 solver callable binding')
    env=api['env'];cpu=env.mj_model;device=env.mjx_model
    if (cpu.nv!=35 or device.nv!=35 or int(cpu.opt.solver)!=2 or int(cpu.opt.cone)!=0 or
            int(cpu.opt.iterations)!=3 or int(cpu.opt.ls_iterations)!=5 or int(cpu.opt.noslip_iterations)!=0):
        raise ValueError('LF0 solver scope')
    if any(int(getattr(cpu.opt,k))!=int(getattr(device.opt,k)) for k in ('solver','cone','iterations','ls_iterations')):
        raise ValueError('LF0 solver option mismatch')
    original=solver._linesearch
    adapter=make_cpu_style_linesearch(api['jax'],api['jp'],solver,original,35)
    solver._linesearch=adapter
    def restore():
        intact=solver._linesearch is adapter
        solver._linesearch=original
        if not intact:raise ValueError('LF0 solver dispatch drift')
    return dict(receipt,mode='LF0_CPU_STYLE_NEWTON_SEARCH_V1',process_local=True,
                nv=35,iterations=3,ls_iterations=5,cone=0,solver=2),restore


# R7: deterministic reduction of the pinned MJX spatial forces.
SPATIAL_FORCE_MODE='LF0_ORDERED_RNE_FORCE_V1'
SPATIAL_FORCE_PINS={
    'smooth':'f52391ed37074424c9a95ae4cd6b8330ca2be96b',
    'sensor':'5d040052bfac7e8afc4e221bdcae6826344de2bd',
    'support':'57c9475bca1a8641f05525da15190c93102a085c',
    'forward':'07f33a90c8ed68bc545ba47bfb78d4bfb8db1f52',
    'constraint':'e778bcd8e5076aa3a9e49ae9b8f97819d74ea884',
    'collision_driver':'7b947ce103ac76b7f6d6a72b760119f1814a28b8',
    'math':'c7fffbcf1a7a679f49f4887f3782a407c292b682',
    'scan':'496ba4cd5be05366d0f5cf6a2af2f7d26d5dd392',
}


def ordered_normal_sum(jax,jp,pyramid,count):
    """One ordered addition per row; same dtype, no rounding."""
    return jax.lax.fori_loop(0,count,lambda i,s:s+pyramid[i],
                            jp.zeros((),dtype=pyramid.dtype),unroll=1)


def ordered_body_add(jax,jp,base,indices,contributions):
    """Repeated destinations serialized in contact/destination order."""
    if indices.ndim!=1 or contributions.shape!=(indices.shape[0],6) or base.ndim!=2 or base.shape[1]!=6:
        raise ValueError('LF0 spatial contribution schema')
    if not indices.shape[0]:return base
    def step(i,acc):
        idx=indices[i]
        row=jax.lax.dynamic_index_in_dim(acc,idx,axis=0,keepdims=False)+contributions[i]
        return jax.lax.dynamic_update_index_in_dim(acc,row,idx,axis=0)
    return jax.lax.fori_loop(0,indices.shape[0],step,base,unroll=1)


def ordered_body_tree(jax,jp,forces,parents,*,components=6):
    """Ordered reverse body reduction for mass, moment, force or inertia."""
    if components not in (1,3,6,10) or parents.ndim!=1 or forces.ndim!=2 or forces.shape!=(parents.shape[0],components):
        raise ValueError('LF0 spatial tree schema')
    def step(i,acc):
        child=forces.shape[0]-i
        parent=parents[child]
        row=acc[parent]+acc[child]
        return jax.lax.dynamic_update_index_in_dim(acc,row,parent,axis=0)
    return jax.lax.fori_loop(1,forces.shape[0],step,forces,unroll=1)


def ordered_dense_factor(jax,jp,mass):
    """Fixed-order upper Cholesky for the dense 35-DoF G1 mass matrix.

    Preserve dtype and upper-factor ABI. No regularization, pivot floor,
    symmetrization, library dispatch or padded lane. Invalid pivots propagate
    nonfinite values to the existing numerical acceptance gates.
    """
    if mass.shape!=(35,35) or mass.dtype not in (jp.float32,jp.float64):
        raise ValueError('WP5 dense mass matrix schema')
    n=mass.shape[0];ix=jp.arange(n)
    def step(k,state):
        a,u=state
        diag=jp.sqrt(a[k,k])
        row=jp.where(ix>k,a[k,:]/diag,jp.where(ix==k,diag,0.))
        u=jax.lax.dynamic_update_index_in_dim(u,row,k,axis=0)
        a=jp.where((ix[:,None]>k)&(ix[None,:]>k),a-row[:,None]*row[None,:],a)
        return a,u
    return jax.lax.fori_loop(0,n,step,(mass,jp.zeros_like(mass)),unroll=1)[1]


def ordered_dense_solve(jax,jp,upper,rhs):
    """Fixed-order solve U.T y=rhs, U x=y; same dense mass boundary."""
    if upper.shape!=(35,35) or rhs.shape!=(35,) or upper.dtype not in (jp.float32,jp.float64) or rhs.dtype not in (jp.float32,jp.float64):
        raise ValueError('WP5 dense solve schema')
    dtype=jp.result_type(upper,rhs)
    upper=upper.astype(dtype);rhs=rhs.astype(dtype)
    n=rhs.shape[0];ix=jp.arange(n)
    def forward(k,state):
        b,y=state
        v=b[k]/upper[k,k]
        y=jax.lax.dynamic_update_index_in_dim(y,v,k,axis=0)
        b=jp.where(ix>k,b-upper[k,:]*v,b)
        return b,y
    y=jax.lax.fori_loop(0,n,forward,(rhs,jp.zeros_like(rhs)),unroll=1)[1]
    def backward(i,state):
        k=n-1-i;b,x=state
        v=b[k]/upper[k,k]
        x=jax.lax.dynamic_update_index_in_dim(x,v,k,axis=0)
        b=jp.where(ix<k,b-upper[:,k]*v,b)
        return b,x
    return jax.lax.fori_loop(0,n,backward,(y,jp.zeros_like(y)),unroll=1)[1]


def ordered_newton_gram(jax,jp,jac,coeff,active):
    """Fixed row order for the pyramidal Newton J.T D_active J term.

    Symmetric rank-one products preserve the same mathematical Hessian.
    No regularization, changed active set, or alternate solver.
    """
    if (jac.shape!=(96,35) or coeff.shape!=(96,) or active.shape!=(96,) or
            jac.dtype not in (jp.float32,jp.float64) or coeff.dtype!=jac.dtype or active.dtype!=jp.bool_):
        raise ValueError('WP5 Newton Gram schema')
    weight=coeff*active
    def step(i,acc):
        row=jac[i]
        return acc+(row[:,None]*row[None,:])*weight[i]
    return jax.lax.fori_loop(0,96,step,jp.zeros((35,35),jac.dtype),unroll=1)


def spatial_force_projection(source,name):
    """Extract pinned function; change only exact reduction anchors."""
    import ast
    tree=ast.parse(source)
    targets=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name]
    if len(targets)!=1 or targets[0].decorator_list:
        raise ValueError('LF0 spatial source function '+name)
    original=ast.get_source_segment(source,targets[0])
    def replace_once(s,a,b):
        if s.count(a)!=1:raise ValueError('LF0 spatial source anchor '+name)
        return s.replace(a,b,1)
    if name=='_decode_pyramid':
        effective=replace_once(original,
            'pyramid[0 : 2 * (condim - 1)].sum()',
            '_lf0_ordered_normal(jax, jp, pyramid, 2 * (condim - 1))')
    elif name=='_update_gradient':
        effective=replace_once(original,
            '  grad = ctx.Ma - d.qfrc_smooth - ctx.qfrc_constraint',
            '  if (m.opt.solver!=SolverType.NEWTON or m.opt.cone!=ConeType.PYRAMIDAL or support.is_sparse(m) or m.nv!=35 or d.nefc!=96):\n    raise ValueError("WP5 ordered Newton scope")\n  grad = ctx.Ma - d.qfrc_smooth - ctx.qfrc_constraint')
        effective=replace_once(effective,
            'h = (d.efc_J.T * d.efc_D * ctx.active) @ d.efc_J',
            'h = _wp5_ordered_newton_gram(jax, jp, d.efc_J, d.efc_D, ctx.active)')
        effective=replace_once(effective,
            'h_ = jax.scipy.linalg.cho_factor(h)\n    mgrad = jax.scipy.linalg.cho_solve(h_, grad)',
            'h_ = _wp5_ordered_dense_factor(jax, jp, h)\n    mgrad = _wp5_ordered_dense_solve(jax, jp, h_, grad)')
    elif name=='factor_m':
        effective=replace_once(original,'qh, _ = jax.scipy.linalg.cho_factor(d.qM)',
                               'qh = _wp5_ordered_dense_factor(jax, jp, d.qM)')
    elif name=='solve_m':
        effective=replace_once(original,'return jax.scipy.linalg.cho_solve((d.qLD, False), x)',
                               'return _wp5_ordered_dense_solve(jax, jp, d.qLD, x)')
    elif name=='com_pos':
        effective=replace_once(original,
            "  # calculate center of mass of each subtree\n  def subtree_sum(carry, xipos, body_mass):\n    pos, mass = xipos * body_mass, body_mass\n    if carry is not None:\n      subtree_pos, subtree_mass = carry\n      pos, mass = pos + subtree_pos, mass + subtree_mass\n    return pos, mass\n\n  pos, mass = scan.body_tree(\n      m, subtree_sum, 'bb', 'bb', d.xipos, m.body_mass, reverse=True\n  )",
            "  # Ordered subtree sums; preserve position and mass dtypes separately.\n  parents = jp.asarray(m.body_parentid)\n  body_mass = jp.asarray(m.body_mass)\n  pos = _lf0_ordered_body_tree(jax, jp, d.xipos * body_mass[:, None], parents, components=3)\n  mass = _lf0_ordered_body_tree(jax, jp, body_mass[:, None], parents, components=1)[:, 0]")
    elif name=='rne':
        effective=replace_once(original,
            "  # backward scan up tree: accumulate body forces\n  def cfrc_fn(cfrc_child, cfrc):\n    if cfrc_child is not None:\n      cfrc += cfrc_child\n    return cfrc\n\n  cfrc = scan.body_tree(m, cfrc_fn, 'b', 'b', loc_cfrc, reverse=True)",
            "  # Ordered reverse body reduction, retaining original local force arithmetic.\n  cfrc = _lf0_ordered_body_tree(jax, jp, loc_cfrc, jp.asarray(m.body_parentid))")
    elif name=='crb':
        effective=replace_once(original,
            "  def crb_fn(crb_child, crb_body):\n    if crb_child is not None:\n      crb_body += crb_child\n    return crb_body\n\n  crb_body = scan.body_tree(m, crb_fn, 'b', 'b', d.cinert, reverse=True)",
            '  crb_body = _lf0_ordered_body_tree(jax, jp, d.cinert, jp.asarray(m.body_parentid), components=10)')
    elif name=='rne_postconstraint':
        effective=replace_once(original,'for dim in set(d.contact.dim):',
                               'for dim in sorted(set(d.contact.dim)):')
        effective=replace_once(effective,
            'cfrc_ext = cfrc_ext.at[cfrc_idx.reshape(-1)].add(\n        cfrc_contact.reshape((-1, 6))\n    )',
            'cfrc_ext = _lf0_ordered_body_add(jax, jp, cfrc_ext,\n        cfrc_idx.reshape(-1), cfrc_contact.reshape((-1, 6)))')
        effective=replace_once(effective,
            "cfrc_int = scan.body_tree(\n      m,\n      lambda c, p: p + c if c is not None else p,  # add child to parent\n      'b',\n      'b',\n      cfrc_int,\n      reverse=True,\n  )",
            'cfrc_int = _lf0_ordered_body_tree(jax, jp, cfrc_int, jp.asarray(m.body_parentid))')
    else:raise ValueError('LF0 unknown spatial source function')
    compile(effective,'<lf0-r7-spatial-projection>','exec')
    return original,effective


def spatial_force_source_witness(root,contract,*,deterministic_crb=False):
    """Host-only exact installed file and projection identity."""
    from .source_inventory import file_witness
    directory=(Path(root).parent/contract['extra_modules']['mujoco.mjx._src.smooth']['path']).resolve().parent
    sources={}
    for name,pin in SPATIAL_FORCE_PINS.items():
        path=directory/(name+'.py')
        w=file_witness(path,pin)
        if w['status']!='MATCH':raise ValueError('LF0 spatial source pin '+name)
        sources[name]=dict(path=str(path),blob=w['blob'],sha256=w['sha256'])
    if sources['smooth']['sha256']!=contract['extra_modules']['mujoco.mjx._src.smooth']['sha256']:
        raise ValueError('LF0 spatial frozen smooth pin')
    projections={}
    for module,name in (('support','_decode_pyramid'),('smooth','rne_postconstraint')):
        orig,eff=spatial_force_projection(Path(sources[module]['path']).read_text(),name)
        projections[name]=dict(original_sha256=hashlib.sha256(orig.encode()).hexdigest(),
                               effective_sha256=hashlib.sha256(eff.encode()).hexdigest())
    receipt=dict(mode=SPATIAL_FORCE_MODE,process_local=True,sources=sources,projections=projections,
                 force_time='LF0_ENDPOINT_EFC_PRE_SOLVER_V1')
    if deterministic_crb:
        orig,eff=spatial_force_projection(Path(sources['smooth']['path']).read_text(),'crb')
        related={}
        for name in ('com_pos','rne','factor_m','solve_m'):
            before,after=spatial_force_projection(Path(sources['smooth']['path']).read_text(),name)
            related[name]=dict(original_sha256=hashlib.sha256(before.encode()).hexdigest(),
                               effective_sha256=hashlib.sha256(after.encode()).hexdigest())
        solver_pin=solver_source_witness(root,contract)
        before,after=spatial_force_projection(Path(solver_pin['solver_path']).read_text(),'_update_gradient')
        related['_update_gradient']=dict(original_sha256=hashlib.sha256(before.encode()).hexdigest(),
            effective_sha256=hashlib.sha256(after.encode()).hexdigest())
        receipt['deterministic_crb']=dict(mode='WP5_ORDERED_DYNAMICS_NEWTON_V4',components=10,
            solver_source=dict(path=solver_pin['solver_path'],blob=solver_pin['solver_blob'],sha256=solver_pin['solver_sha256']),
            related_projections=related,
            original_sha256=hashlib.sha256(orig.encode()).hexdigest(),
            effective_sha256=hashlib.sha256(eff.encode()).hexdigest(),
            smooth_sha256=sources['smooth']['sha256'],scan_sha256=sources['scan']['sha256'],
            process_local=True)
    return receipt


def spatial_topology(np,cpu,device):
    """Bind actual compiled parent order and geometry-to-body map."""
    out={}
    for name in ('geom_bodyid','body_parentid','body_rootid'):
        a,b=(np.asarray(getattr(x,name)) for x in (cpu,device))
        if a.ndim!=1 or b.dtype.kind not in 'iu' or not np.array_equal(a,b):
            raise ValueError('LF0 spatial model '+name)
        out[name]=b.tolist()
    parents=out['body_parentid'];roots=out['body_rootid'];geom=out['geom_bodyid']
    if (cpu.nv!=35 or device.nv!=35 or int(cpu.opt.cone)!=0 or int(device.opt.cone)!=0
            or len(parents)!=cpu.nbody or len(roots)!=len(parents) or len(geom)!=cpu.ngeom
            or not parents or parents[0]!=0 or roots[0]!=0
            or any(not 0<=parents[i]<i for i in range(1,len(parents)))
            or any(roots[i]!=(i if parents[i]==0 else roots[parents[i]]) for i in range(1,len(parents)))
            or any(not 0<=x<len(parents) for x in geom)):
        raise ValueError('LF0 spatial model topology')
    return out


def install_spatial_force_adapter(root,contract,api,*,deterministic_crb=False):
    """Authorized single-model worker; restore all installed callables."""
    import os
    import inspect
    import importlib
    if os.environ.get('LF0_NATIVE_ROLE')!='worker':
        raise ValueError('LF0 spatial worker role')
    receipt=spatial_force_source_witness(root,contract,deterministic_crb=deterministic_crb)
    mods={k:importlib.import_module('mujoco.mjx._src.'+k) for k in SPATIAL_FORCE_PINS}
    for k,mod in mods.items():
        if Path(mod.__file__).resolve()!=Path(receipt['sources'][k]['path']):
            raise ValueError('LF0 spatial loaded origin '+k)
    support,smooth,sensor,forward=(mods[k] for k in ('support','smooth','sensor','forward'))
    if (api['support'] is not support or api['forward'] is not forward or
            forward.sensor is not sensor or forward.smooth is not smooth or
            forward.constraint is not mods['constraint'] or forward.collision_driver is not mods['collision_driver'] or
            sensor.smooth is not smooth or smooth.support is not support or
            smooth.scan is not mods['scan'] or smooth.math is not mods['math'] or
            support.contact_force_dim.__globals__ is not support.__dict__ or
            sensor.sensor_acc.__globals__ is not sensor.__dict__):
        raise ValueError('LF0 spatial actual dispatch binding')
    env=api['env']
    topology=spatial_topology(api['np'],env.mj_model,env.mjx_model)
    helpers=dict(_lf0_ordered_normal=ordered_normal_sum,_lf0_ordered_body_add=ordered_body_add,
                 _lf0_ordered_body_tree=ordered_body_tree,
                 _wp5_ordered_dense_factor=ordered_dense_factor,_wp5_ordered_dense_solve=ordered_dense_solve,
                 _wp5_ordered_newton_gram=ordered_newton_gram)
    changes=[]
    targets=[(support,'_decode_pyramid'),(smooth,'rne_postconstraint')]
    if deterministic_crb:
        if support.is_sparse(env.mjx_model) or env.mjx_model.ntendon!=0:
            raise ValueError('WP5 deterministic CRB requires dense tendon-free G1')
        targets.extend((smooth,name) for name in ('com_pos','crb','rne','factor_m','solve_m'))
        solver=importlib.import_module('mujoco.mjx._src.solver')
        sp=receipt['deterministic_crb']['solver_source']
        if (Path(solver.__file__).resolve()!=Path(sp['path']) or
                forward.solver is not solver or solver.smooth is not smooth or solver.support is not support or
                solver._Context.create.__func__.__globals__ is not solver.__dict__ or
                solver._Context.create.__func__.__globals__.get('_update_gradient') is not solver._update_gradient):
            raise ValueError('WP5 ordered Newton actual dispatch binding')
        targets.append((solver,'_update_gradient'))
    for module,name in targets:
        old=getattr(module,name)
        path=Path(module.__file__).resolve()
        orig,eff=spatial_force_projection(path.read_text(),name)
        if (old.__globals__ is not module.__dict__ or Path(old.__code__.co_filename).resolve()!=path
                or inspect.getsource(old).rstrip('\n')!=orig):
            raise ValueError('LF0 spatial callable drift '+name)
        ns=dict(module.__dict__,**helpers)
        if name in ('com_pos','crb','rne','factor_m','solve_m','_update_gradient'):
            pins=receipt['deterministic_crb'] if name=='crb' else receipt['deterministic_crb']['related_projections'][name]
            if (hashlib.sha256(orig.encode()).hexdigest()!=pins['original_sha256'] or
                    hashlib.sha256(eff.encode()).hexdigest()!=pins['effective_sha256']):
                raise ValueError('WP5 ordered dynamics effective source drift '+name)
        exec(compile(eff,'<lf0-r7-spatial-'+name+'>','exec'),ns)
        changes.append((module,name,old,ns[name]))
    for module,name,old,new in changes:setattr(module,name,new)
    def restore():
        intact=all(getattr(module,name) is new for module,name,old,new in changes)
        for module,name,old,new in reversed(changes):setattr(module,name,old)
        if not intact:raise ValueError('LF0 spatial dispatch drift')
    return dict(receipt,topology=topology),restore
