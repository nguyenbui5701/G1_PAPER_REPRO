"""V1 slope and physical fall/get-up/resume building blocks.

New task semantics must not change the pinned original V1 modules. These
functions are shared by prospective training and evaluation adapters.
There is no standalone PPO, simulator loop, runtime grant or legacy marker.
The native binding must supply actual same-episode pre-AutoReset operands.
"""
import math
from dataclasses import dataclass

FLAT, FALLEN, STABILIZE, RESUMED = range(4)


@dataclass(frozen=True)
class RecoverySpec:
    # Initial engineering proposal, not experimentally calibrated thresholds.
    fall_height: float = .35
    fall_up: float = .50
    upright_height: float = .65
    upright_up: float = .90
    max_stable_angular_speed: float = 1.0
    stable_ticks: int = 25
    resume_ticks: int = 50
    min_support_switches: int = 2
    tracking_error: float = .20
    min_motion_command: float = .10
    min_resume_speed: float = .08
    recovery_timeout_ticks: int = 500

    def __post_init__(self):
        if not (0 < self.fall_height < self.upright_height and
                -1 <= self.fall_up < self.upright_up <= 1 and
                self.max_stable_angular_speed > 0 and self.tracking_error > 0 and
                self.min_motion_command > 0 and self.min_resume_speed > 0 and
                all(type(x) is int and x > 0 for x in
                    (self.stable_ticks, self.resume_ticks, self.min_support_switches, self.recovery_timeout_ticks)) and
                self.stable_ticks + self.resume_ticks < self.recovery_timeout_ticks):
            raise ValueError("invalid recovery proposal")


def slope_quaternion(degrees):
    """MuJoCo wxyz plane rotation; +angle rises along world +X."""
    if not math.isfinite(degrees) or abs(degrees) > 20:
        raise ValueError("slope outside proposed development range")
    theta=math.radians(degrees)*.5
    return (math.cos(theta),0.,-math.sin(theta),0.)


def plane_height(x, x0, z0, degrees):
    slope_quaternion(degrees)
    return z0+(x-x0)*math.tan(math.radians(degrees))


def configure_slope_plane(mujoco, model, floor_id, degrees):
    """Configure a freshly constructed, caller-owned CPU model before MJX transfer.

    The underlying model must have the original horizontal world-body plane.
    Do not mutate the shared baseline, change gravity, or rotate sensor frames.
    Caller must rebuild MJX model and use actual contact-safe reset on this plane.
    No reset pose or model validity is inferred from this function alone.
    """
    import numpy as np
    if type(floor_id) is not int or not 0 <= floor_id < model.ngeom:
        raise ValueError("floor geometry id")
    if (int(model.geom_type[floor_id])!=int(mujoco.mjtGeom.mjGEOM_PLANE) or
        int(model.geom_bodyid[floor_id])!=0 or
        not np.array_equal(model.geom_quat[floor_id],np.array([1.,0.,0.,0.]))):
        raise ValueError("expected original horizontal world plane")
    model.geom_quat[floor_id]=slope_quaternion(degrees)
    # MuJoCo updates derived constants on the new model, not a legacy model.
    data=mujoco.MjData(model)
    mujoco.mj_setConst(model,data)
    return model


def recovery_initial(xp):
    """Scalar lane carry, compatible with vmap/scan."""
    i=xp.int32
    return dict(phase=xp.asarray(FLAT,i),stable=xp.asarray(0,i),
                tracking=xp.asarray(0,i),age=xp.asarray(0,i),
                seen_fall=xp.asarray(False),seeded_fall=xp.asarray(False),
                paid=xp.asarray(False),stabilized_once=xp.asarray(False),
                last_support=xp.asarray(0,i),switches=xp.asarray(0,i),curriculum=xp.asarray(False))


def recovery_phase_command(xp,carry,desired):
    """FALLEN includes the uncompleted stand/stabilize phase.
    STABILIZE means the 25-control witness was earned; now walk."""
    active=carry['seen_fall']&~carry['paid']
    return xp.where(active&(carry['phase']==FALLEN),xp.zeros_like(desired),desired)


def recovery_command_coherent(xp,obs,command):
    """Pinned Joystick ABI: privileged_state begins with actor state."""
    return (xp.all(xp.isfinite(command)) &
            xp.all(obs['state'][9:12]==command) &
            xp.all(obs['privileged_state'][9:12]==command))


def recovery_next_command(xp,old_command,refreshed_command,desired,carry,fall_event,held):
    """Resolve the next action's command, not the command of the action
    that just executed. A fall at the legacy refresh edge retains old intent."""
    desired=xp.where(fall_event,old_command,desired)
    delivered=xp.where(held,recovery_phase_command(xp,carry,desired),refreshed_command)
    return delivered,xp.where(held,desired,delivered)


def recovery_transition(xp, old, *, height, up, angular_speed, tracking_error,
                        command_norm, forward_progress, nonfoot_ground_contact, both_feet,
                        valid, reset, seeded_fallen_reset, support_side, spec=RecoverySpec(),
                        curriculum_seed=False,kneel_seed=False):
    """Post-physics event accounting, before any AutoReset.

    height is measured relative to the actual local ground plane; up is
    pelvis vertical alignment with world gravity, not a commanded pose.
    tracking_error is measured actual command tracking; command_norm must be
    nonzero for resumed walking. A reset never yields get-up credit.
    Fatal simulator/physical invalidity closes the attempt. A natural fall
    starts recovery rather than automatically counting as an episode success.
    The caller must bind actual reset/terminal and preserve native state.
    """
    i=xp.int32
    finite=(xp.isfinite(height)&xp.isfinite(up)&xp.isfinite(angular_speed)&
            xp.isfinite(tracking_error)&xp.isfinite(command_norm)&xp.isfinite(forward_progress))
    good=(valid&finite&(up>=-1)&(up<=1)&(angular_speed>=0)&
          (tracking_error>=0)&(command_norm>=0)&(support_side>=-1)&(support_side<=2))
    active=good&~reset
    fallen=(height<=spec.fall_height)&(up<=spec.fall_up)&nonfoot_ground_contact
    upright=(height>=spec.upright_height)&(up>=spec.upright_up)&both_feet&~nonfoot_ground_contact
    stable_now=upright&(angular_speed<=spec.max_stable_angular_speed)
    moving=(command_norm>=spec.min_motion_command)&(tracking_error<=spec.tracking_error)&(forward_progress>=spec.min_resume_speed)
    begin=active&fallen&(old['phase']==FLAT)&~old['paid']
    seen=old['seen_fall']|begin
    recovering=seen&~old['paid']
    age=xp.where(recovering,old['age']+1,0).astype(i)
    timeout=recovering&(age>=spec.recovery_timeout_ticks)
    eligible=active&recovering&~timeout
    stable=xp.where(eligible&stable_now,old['stable']+1,0).astype(i)
    # After stabilization, walking need not maintain double support.
    established=(old['phase']==STABILIZE)|(stable>=spec.stable_ticks)
    walk_upright=(height>=spec.upright_height)&(up>=spec.upright_up)&~nonfoot_ground_contact
    walking=eligible&(old['phase']==STABILIZE)&walk_upright&moving&(support_side>=0)
    tracking=xp.where(walking,old['tracking']+1,0).astype(i)
    # 0=double support, 1=left only, 2=right only, -1=no support.
    # Require real alternating support, not stationary standing or sliding.
    single=walking&(support_side>0)
    switches=xp.where(walking,old['switches']+
                      (single&(old['last_support']>0)&(support_side!=old['last_support'])).astype(i),0).astype(i)
    last_support=xp.where(walking,xp.where(single,support_side,old['last_support']),0).astype(i)
    success=eligible&established&walk_upright&(tracking>=spec.resume_ticks)&(switches>=spec.min_support_switches)
    phase=xp.where(old['paid']|success,RESUMED,
          xp.where(recovering,xp.where(established&walk_upright,STABILIZE,FALLEN),FLAT)).astype(i)
    # A relapsed lane must earn stabilization again.
    stable=xp.where(walk_upright,stable,0).astype(i)
    new=dict(phase=phase,stable=stable,tracking=tracking,age=age,
             seen_fall=seen,seeded_fall=old['seeded_fall'],paid=old['paid']|success,
             stabilized_once=old['stabilized_once'],last_support=last_support,switches=switches,
             curriculum=old['curriculum'])
    fresh=recovery_initial(xp)
    seeded=reset&good&seeded_fallen_reset&fallen
    crouched=curriculum_seed&(height>=.38)&(height<spec.upright_height)&(up>=.80)&both_feet&~nonfoot_ground_contact
    kneeling=kneel_seed&(height>=.20)&(height<.55)&(up>=.70)&nonfoot_ground_contact
    intermediate=reset&good&(crouched|kneeling)
    fresh['phase']=xp.where(seeded|intermediate,FALLEN,FLAT).astype(i)
    fresh['seen_fall']=seeded|intermediate
    fresh['seeded_fall']=seeded
    fresh['curriculum']=intermediate
    new={k:xp.where(reset,v,new[k]) for k,v in fresh.items()}
    out=dict(fall_event=begin,success=success,physical_fall_success=success&~old['seeded_fall']&~old['curriculum'],
             seeded_getup_success=success&old['seeded_fall'],curriculum_success=success&old['curriculum'],
             fatal=~good,timeout=active&timeout,
             keep_recovery_episode=eligible&~success,
             stable_ticks=stable,tracking_ticks=tracking,support_switches=switches)
    # Overlapping reason counts (not mutually exclusive), only within
    # the corresponding recovery phase; no reset or dummy credit.
    stand=eligible&(old['phase']==FALLEN)
    resume=eligible&(old['phase']==STABILIZE)
    out.update(stand_controls=stand,resume_controls=resume,
        stand_low_height=stand&(height<spec.upright_height),
        stand_low_up=stand&(up<spec.upright_up),
        stand_no_double_support=stand&~both_feet,
        stand_nonfoot=stand&nonfoot_ground_contact,
        stand_angular_speed=stand&(angular_speed>spec.max_stable_angular_speed),
        resume_low_height=resume&(height<spec.upright_height),
        resume_low_up=resume&(up<spec.upright_up),
        resume_nonfoot=resume&nonfoot_ground_contact,
        resume_no_support=resume&(support_side<0),
        resume_low_command=resume&(command_norm<spec.min_motion_command),
        resume_tracking_error=resume&(tracking_error>spec.tracking_error),
        resume_low_speed=resume&(forward_progress<spec.min_resume_speed),
        stable_streak_break=stand&(old['stable']>0)&~stable_now,
        tracking_streak_break=resume&(old['tracking']>0)&~walking,
        relapse=resume&~walk_upright)

    return new,out


def development_contract():
    """Proposed bounded budgets, not a live training plan or mastery gate."""
    from . import hard30
    return dict(schema="IARL_V1_SLOPE_GETUP_RESUME_DEV_1",
                parent=hard30.PARENT,policy_sha256=hard30.PINS[hard30.POLICY],
                fullstate_sha256=hard30.PINS[hard30.FULL],historical_steps=hard30.INITIAL["steps"],
                envs=8192,unroll=32,minibatch_lanes=1024,minibatches=8,epochs=5,
                steps_per_rollout=262144,updates_per_rollout=40,
                proposed_rollouts_per_stage=38,proposed_steps_per_stage=9961472,
                slope_train_deg=(0,5,-5,10,-10),slope_eval_deg=(0,5,-5,10,-10,15,-15),
                recovery_spec=vars(RecoverySpec()),optimizer_policy="fresh on changed MDP after review",
                runtime_authorized=False,scientific_acceptance=False)


def plane_normal(xp, quat):
    """World normal of a MuJoCo plane, wxyz quaternion."""
    w,x,y,z=quat
    return xp.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)))


def local_height(xp, model, floor, points):
    """Vertical height above the actual plane at each world XY point."""
    normal=plane_normal(xp,model.geom_quat[floor])
    height=xp.sum((points-model.geom_pos[floor])*normal,axis=-1)/normal[2]
    return xp.where(xp.any(model.geom_quat[floor,1:]!=0),height,points[...,2])


def rotate_reset(xp, model, floor, qpos, qvel):
    """Rigidly rotate the original randomized flat pose about the plane origin.

    Preserves the original relative robot/plane geometry. Linear root velocity
    is world-frame; free-joint angular velocity is body-frame. Gravity is not
    rotated. At zero angle preserve original arrays exactly. Actual reset
    contact and finite checks remain required before training.
    """
    w,x,y,z=model.geom_quat[floor]
    q=model.geom_quat[floor]
    v=q[1:];origin=model.geom_pos[floor]
    def rotate(p):
        t=2*xp.cross(v,p)
        return p+w*t+xp.cross(v,t)
    a=qpos[3];u=qpos[4:7]
    mul=xp.concatenate((xp.asarray([w*a-xp.dot(v,u)],qpos.dtype),
                        w*u+a*v+xp.cross(v,u)))
    pos=xp.concatenate((origin+rotate(qpos[:3]-origin),mul,qpos[7:]))
    vel=xp.concatenate((rotate(qvel[:3]),qvel[3:]))
    tilted=xp.any(q[1:]!=0)
    return xp.where(tilted,pos,qpos),xp.where(tilted,vel,qvel)


def slope_assignment(xp, n):
    """Deterministic flat-retention mixture, stable for arbitrary batch width.

    40% flat, 15% each +/-5 and +/-10 degrees (integer rounding at edges).
    """
    bucket=xp.arange(n)%20
    return xp.where(bucket<8,0.,xp.where(bucket<11,5.,
           xp.where(bucket<14,-5.,xp.where(bucket<17,10.,-10.)))).astype(xp.float32)


def slope_randomizer(jax, xp, original, floor, *, angles=None,recovery=False,cp3_pd=None):
    """Compose with the original domain randomizer, not replace it."""
    def randomize(model, rng):
        m,axes=original(model,rng)
        if cp3_pd is not None:
            if not recovery or cp3_pd['model_sha256']!=CP3_PD_SHA:raise ValueError('CP3_RANDOMIZER')
            pd=cp3_pd['pd_correction']
            ids=xp.asarray(pd['ankle_ids'])
            m=m.tree_replace({'actuator_gainprm':m.actuator_gainprm.at[...,ids,0].set(pd['kp']),
                'actuator_biasprm':m.actuator_biasprm.at[...,ids,1].set(-pd['kp']).at[...,ids,2].set(-pd['kd'])})
        n=rng.shape[0]
        # The pinned randomizer writes friction to pair indices 0:2. A
        # compiled whole-body model may sort pairs differently. Reuse its
        # sampled scalar but bind actual ground pairs by geometry ID.
        if recovery:
            import numpy as np
            indices=np.flatnonzero((model.pair_geom1==floor)|(model.pair_geom2==floor))
            if len(indices)<=2:raise ValueError('RECOVERY_GROUND_PAIR_INVENTORY')
            base=xp.broadcast_to(model.pair_friction,(n,)+model.pair_friction.shape)
            sampled=m.pair_friction[:,0,0]
            friction=base.at[:,indices,:2].set(sampled[:,None,None])
            m=m.tree_replace({'pair_friction':friction})
        if angles is None and recovery:
            bucket=xp.arange(n)%8
            degrees=xp.where(bucket<6,0.,xp.where(bucket==6,5.,-5.)).astype(xp.float32)
        else:
            degrees=slope_assignment(xp,n) if angles is None else xp.asarray(angles,xp.float32)
        if degrees.shape!=(n,):
            raise ValueError("slope lane inventory")
        theta=degrees*xp.asarray(math.pi/360,xp.float32)
        z=xp.zeros_like(theta)
        quats=xp.stack((xp.cos(theta),z,-xp.sin(theta),z),axis=-1)
        g=m.geom_quat
        if axes.geom_quat is None:
            g=xp.broadcast_to(g,(n,)+g.shape)
        elif axes.geom_quat!=0 or g.shape[0]!=n:
            raise ValueError("original geom quaternion batch axis")
        g=g.at[:,floor,:].set(quats)
        return m.tree_replace({'geom_quat':g}),axes.tree_replace({'geom_quat':0})
    return randomize



RECOVERY_CONTACT_SCHEMA='IARL_V1_WHOLE_BODY_GROUND_V1'
RECOVERY_XML_PINS={'scene_mjx_feetonly_flat_terrain.xml':'99b32be5b1a951d4ae148addcbe4ad0f4501fa25',
                   'g1_mjx_feetonly.xml':'4a7c00cdc92e245914d39b86b69b9329a26c35f5'}
RECOVERY_EXISTING_GROUND=('left_thigh','right_thigh','left_shin','right_shin',
                          'left_hand_collision','right_hand_collision')


def recovery_contact_contract():
    return dict(schema=RECOVERY_CONTACT_SCHEMA,xml_blobs=RECOVERY_XML_PINS,
                existing_ground=list(RECOVERY_EXISTING_GROUND),
                proxy_rule='body-local compiled mesh bounds; boxes pelvis/torso/head, capsule limb links',
                new_pair_condim=3,nominal_friction=.6,
                randomization='same original sampled surface friction on all ground pairs',
                fallen_qpos_reference='preserve CPU joint angles under lane qpos0 offsets',
                self_contact='original explicit pairs only',mass_change=False)


def recovery_proxy(points,kind):
    """Geometry-derived primitive, no invented mass or mesh collision."""
    import numpy as np
    p=np.asarray(points,np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
        raise ValueError('RECOVERY_PROXY_VERTICES')
    lo=p.min(axis=0);hi=p.max(axis=0);half=(hi-lo)/2;center=(hi+lo)/2
    if np.any(half<=.001) or np.any(half>.40):
        raise ValueError('RECOVERY_PROXY_EXTENT')
    def fmt(x):return ' '.join(format(float(v),'.17g') for v in np.ravel(x))
    if kind=='box':
        return dict(type='box',pos=fmt(center),size=fmt(half))
    if kind!='capsule':raise ValueError('RECOVERY_PROXY_KIND')
    axis=int(np.argmax(half))
    radial=np.delete(p-center,axis,axis=1)
    radius=float(np.max(np.linalg.norm(radial,axis=1)))
    # Capsule extends to axial mesh extrema; if short, use a sphere.
    length=max(float(half[axis])-radius,0.)
    if length<=.001:
        return dict(type='sphere',pos=fmt(center),size=fmt([radius]))
    v=np.zeros(3);v[axis]=length
    return dict(type='capsule',fromto=fmt(np.r_[center-v,center+v]),size=fmt([radius]))


def redesign_hip_roll_model(mujoco,m,gain):
    """Opt-in R2 correction after original model invariants, before MJX conversion."""
    import numpy as np
    def need(ok,label):
        if not bool(ok):raise RuntimeError('REDESIGN_MODEL_'+label)
    need(gain in (2,40),'GAIN')
    l=m.joint('left_hip_roll_joint').id;r=m.joint('right_hip_roll_joint').id
    need((l,r)==(2,8) and m.nu==29 and np.array_equal(m.actuator_trnid[:,0],np.arange(1,30)),'ABI')
    old=np.array([-.5236,2.9671]);need(np.allclose(m.jnt_range[[l,r]],old,atol=1e-6,rtol=0),'OLD_RANGE')
    # Preserve the actual left actuator interval, reflect it for the right.
    lc,rc=l-1,r-1;before=m.actuator_ctrlrange[[lc,rc]].copy()
    need(np.allclose(before[0],before[1],atol=1e-6,rtol=0) and np.all(m.jnt_limited[[l,r]]) and np.all(m.actuator_ctrllimited[[lc,rc]]),'CTRL_ABI')
    need(np.allclose(m.jnt_axis[l],m.jnt_axis[r],atol=1e-8,rtol=0) and abs(m.jnt_axis[l,0])>.999,'AXIS')
    g=np.array([m.joint(n+'_ankle_roll_joint').id-1 for n in ('left','right')]);need(np.array_equal(g,[5,11]) and np.all(m.actuator_gainprm[g,0]==2) and np.all(m.actuator_biasprm[g,1]==-2),'ANKLE_ABI')
    m.jnt_range[r]=-m.jnt_range[l,::-1];m.actuator_ctrlrange[rc]=-before[0,::-1]
    m.actuator_gainprm[g,0]=gain;m.actuator_biasprm[g,1]=-gain
    return dict(scope='derived_recovery_model_only',joint='right_hip_roll_joint',old_joint_range=old.tolist(),new_joint_range=m.jnt_range[r].tolist(),old_ctrl_range=before[1].tolist(),new_ctrl_range=m.actuator_ctrlrange[rc].tolist(),ankle_roll_kp=gain)


CP3_PD_SHA='740b857f83d386bb3333d03007a065a3f824f058188d13d3ee1383e57e6d6643'

def configure_recovery_contact(env,*,to_mjx=True,redesign_gain=None,cp3_pd=None,r3_hip_geometry=None,m1_spec=None,m1_stage1_hf_map=False,m1_stage1_hf_profile=None):
    """Compile an isolated derived model; never mutate original assets/model.

    Existing explicit pair semantics, body/joint/actuator/sensor ABI and
    physical parameters must compare exactly before any bank or training.
    """
    import hashlib,json
    import xml.etree.ElementTree as ET
    from pathlib import Path
    import numpy as np
    import mujoco
    from mujoco import mjx
    from mujoco_playground._src.locomotion.g1 import base as g1_base
    original=env.mj_model
    def need(ok,label):
        if not ok:raise RuntimeError('RECOVERY_CONTACT_'+label)
    def digest(raw):return hashlib.sha256(raw).hexdigest()
    def blob(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    scene=Path(env.xml_path)
    need(scene.name=='scene_mjx_feetonly_flat_terrain.xml','SCENE')
    assets=g1_base.get_assets()
    raw=scene.read_bytes();robot_raw=assets['g1_mjx_feetonly.xml']
    need(blob(raw)==RECOVERY_XML_PINS[scene.name] and
         blob(robot_raw)==RECOVERY_XML_PINS['g1_mjx_feetonly.xml'],'XML_PIN')
    tree=ET.fromstring(robot_raw);contact=tree.find('contact')
    need(contact is not None,'XML_CONTACT')
    floor=original.geom('floor').id
    need(floor==0 and int(original.opt.cone)==0,'FLOOR_CONE')
    obj=mujoco.mjtObj
    def name(m,t,i):return mujoco.mj_id2name(m,t,int(i))
    def pairs(m):
        result={}
        for i in range(m.npair):
            key=name(m,obj.mjOBJ_PAIR,i)
            need(key is not None and key not in result,'PAIR_NAME')
            result[key]=(i,frozenset((name(m,obj.mjOBJ_GEOM,m.pair_geom1[i]),
                                     name(m,obj.mjOBJ_GEOM,m.pair_geom2[i]))))
        return result
    prior=pairs(original)
    need({k for k,(_,g) in prior.items() if 'floor' in g}==
         {'left_foot_floor','right_foot_floor'},'BASE_GROUND_PAIRS')
    need(np.all(original.geom_contype[1:]==0) and np.all(original.geom_conaffinity[1:]==0),
         'BASE_IMPLICIT_CONTACT')
    def mesh_points(body,meshes):
        bid=original.body(body).id
        targets=set(meshes);parts=[];found=set()
        for i in range(original.ngeom):
            if original.geom_bodyid[i]!=bid or original.geom_type[i]!=mujoco.mjtGeom.mjGEOM_MESH:continue
            mid=int(original.geom_dataid[i]);mn=name(original,obj.mjOBJ_MESH,mid)
            if mn not in targets:continue
            start=int(original.mesh_vertadr[mid]);n=int(original.mesh_vertnum[mid])
            R=np.empty(9,np.float64);mujoco.mju_quat2Mat(R,original.geom_quat[i])
            parts.append(original.mesh_vert[start:start+n]@R.reshape(3,3).T+original.geom_pos[i])
            found.add(mn)
        need(found==targets,'MESH_'+body)
        return np.concatenate(parts,axis=0)
    specs=[('pelvis','pelvis',['pelvis','pelvis_contour_link'],'box'),
           ('torso','torso_link',['torso_link'],'box'),
           ('head','torso_link',['head_link'],'box')]
    # Each upper-limb moving link has its own primitive. Existing hand,
    # thigh and shin primitives are retained, not duplicated.
    for side in ('left','right'):
        for part in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch',
                     'hip_pitch','hip_yaw'):
            body=side+'_'+part+'_link'
            specs.append((side+'_'+part,body,[body],'capsule'))
    proxies=[]
    for suffix,body,meshes,kind in specs:
        nodes=tree.findall(".//body[@name='"+body+"']")
        need(len(nodes)==1 and nodes[0].find('inertial') is not None,'BODY_'+body)
        attrs=recovery_proxy(mesh_points(body,meshes),kind)
        key='recovery_'+suffix
        ET.SubElement(nodes[0],'geom',name=key,**attrs,contype='0',conaffinity='0',
                      condim='3',mass='0',group='3',rgba='.2 .6 .2 .2')
        proxies.append(dict(name=key,body=body,**attrs))
    extra=list(RECOVERY_EXISTING_GROUND)+[p['name'] for p in proxies]
    for g in extra:
        ET.SubElement(contact,'pair',name='recovery_floor_'+g,geom1=g,geom2='floor',
                      condim='3',friction='0.6 0.6')
    xml=ET.tostring(tree,encoding='utf-8')
    assets['g1_mjx_feetonly.xml']=xml
    m=mujoco.MjModel.from_xml_string(raw.decode(),assets=assets)
    # G1Env changes these three fields after loading XML. Preserve them.
    m.opt.timestep=original.opt.timestep
    m.jnt_range[:]=original.jnt_range
    m.actuator_ctrlrange[:]=original.actuator_ctrlrange
    m.vis.global_.offwidth=original.vis.global_.offwidth
    m.vis.global_.offheight=original.vis.global_.offheight
    for key in ('nq','nv','nu','nbody','njnt','nsite','nsensor','nsensordata','na','nkey'):
        need(getattr(m,key)==getattr(original,key),'ABI_'+key)
    invariant=('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat',
        'body_parentid','body_rootid','body_subtreemass','jnt_type','jnt_bodyid','jnt_qposadr',
        'jnt_dofadr','jnt_pos','jnt_axis','jnt_range','jnt_limited','jnt_actfrcrange',
        'dof_armature','dof_damping','dof_frictionloss','qpos0','key_qpos','key_qvel','key_ctrl',
        'actuator_trnid','actuator_trntype','actuator_gear','actuator_gainprm','actuator_biasprm',
        'actuator_ctrlrange','actuator_ctrllimited','actuator_forcerange','actuator_forcelimited',
        'site_bodyid','site_pos','site_quat','sensor_type','sensor_objtype','sensor_objid',
        'sensor_reftype','sensor_refid','sensor_adr','sensor_dim')
    for key in invariant:
        need(np.array_equal(getattr(m,key),getattr(original,key)),'INVARIANT_'+key)
    for key in ('timestep','gravity','cone','integrator','solver','iterations','ls_iterations',
                'disableflags','enableflags','tolerance','ls_tolerance'):
        need(np.array_equal(getattr(m.opt,key),getattr(original.opt,key)),'OPTION_'+key)
    for kind,n in ((obj.mjOBJ_BODY,m.nbody),(obj.mjOBJ_JOINT,m.njnt),
                   (obj.mjOBJ_ACTUATOR,m.nu),(obj.mjOBJ_SENSOR,m.nsensor),(obj.mjOBJ_SITE,m.nsite)):
        need([name(m,kind,i) for i in range(n)]==[name(original,kind,i) for i in range(n)],'NAME_ABI')
    ids=[i for i in range(m.ngeom) if not (name(m,obj.mjOBJ_GEOM,i) or '').startswith('recovery_')]
    need(len(ids)==original.ngeom and [name(m,obj.mjOBJ_GEOM,i) for i in ids]==
         [name(original,obj.mjOBJ_GEOM,i) for i in range(original.ngeom)],'ORIGINAL_GEOMS')
    for key in ('geom_type','geom_bodyid','geom_pos','geom_quat','geom_size','geom_contype',
                'geom_conaffinity','geom_friction','geom_condim','geom_solref','geom_solimp'):
        need(np.array_equal(getattr(m,key)[ids],getattr(original,key)),'GEOM_'+key)
    now=pairs(m);new_names={'recovery_floor_'+g for g in extra}
    need(set(now)==set(prior)|new_names and m.ngeom==original.ngeom+len(proxies),'PAIR_INVENTORY')
    for key,(i,g) in prior.items():
        j,ng=now[key];need(g==ng,'PAIR_GEOMS_'+key)
        for attr in ('pair_dim','pair_friction','pair_solref','pair_solreffriction','pair_solimp',
                     'pair_margin','pair_gap'):
            need(np.array_equal(getattr(original,attr)[i],getattr(m,attr)[j]),'PAIR_'+attr)
    for g in extra:
        j,p=now['recovery_floor_'+g]
        need(p==frozenset((g,'floor')) and m.pair_dim[j]==3 and
             np.array_equal(m.pair_friction[j,:2],np.array([.6,.6])),'NEW_PAIR_'+g)
    need(np.all(m.geom_contype[1:]==0) and np.all(m.geom_conaffinity[1:]==0),'IMPLICIT_CONTACT')
    # Bind actual compiled operands, not just the XML recipe. Model arrays
    # identical across CPU bank, MJX train and frozen evaluation.
    array_pins={}
    for key in invariant+('geom_type','geom_bodyid','geom_pos','geom_quat','geom_size',
        'geom_contype','geom_conaffinity','pair_geom1','pair_geom2','pair_dim','pair_friction',
        'pair_solref','pair_solreffriction','pair_solimp','pair_margin','pair_gap','mesh_vert'):
        a=np.asarray(getattr(m,key));array_pins[key]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=digest(a.tobytes()))
    receipt=dict(contract=recovery_contact_contract(),derived_xml_sha256=digest(xml),
        proxies=proxies,original_pairs=original.npair,recovery_pairs=m.npair,
        ground_pairs=sorted(k for k,(_,g) in now.items() if 'floor' in g),
        pair_inventory=[dict(name=k,geoms=sorted(g),index=i) for k,(i,g) in sorted(now.items())],
        array_pins=array_pins,mass_and_abi_exact=True)
    receipt['model_sha256']=digest(json.dumps(receipt,sort_keys=True,separators=(',',':')).encode())
    if redesign_gain is not None:
        legacy_sha=receipt['model_sha256']
        correction=redesign_hip_roll_model(mujoco,m,redesign_gain)
        correction['vendor_joint_range_attribute']=next((j.get('range') for j in tree.iter('joint') if j.get('name')=='right_hip_roll_joint'),None)
        correction['original_compiled_joint_range']=original.jnt_range[m.joint('right_hip_roll_joint').id].tolist()
        receipt.update(base_model_sha256=legacy_sha,redesign_correction=correction)
        for key in ('jnt_range','actuator_ctrlrange','actuator_gainprm','actuator_biasprm'):
            a=np.asarray(getattr(m,key));receipt['array_pins'][key]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=digest(a.tobytes()))
        del receipt['model_sha256']
        receipt['model_sha256']=digest(json.dumps(receipt,sort_keys=True,separators=(',',':')).encode())
    if cp3_pd is not None:
        need(redesign_gain==2 and
             receipt['model_sha256']==cp3_pd['pd_reference_model_sha256'],'CP3_REFERENCE')
        pd=cp3_pd['pd_correction']
        ids=pd['ankle_ids']
        need(ids==[5,11] and pd['kp']==10 and pd['kd']==.185198 and
             np.all(m.actuator_gear[ids,0]==1) and np.all(m.actuator_biasprm[ids,2]==0),'CP3_PD_ABI')
        m.actuator_gainprm[ids,0]=pd['kp']
        m.actuator_biasprm[ids,1]=-pd['kp']
        m.actuator_biasprm[ids,2]=-pd['kd']
        receipt['pd_reference_model_sha256']=receipt.pop('model_sha256')
        receipt['pd_correction']=pd
        for key,pin in receipt['array_pins'].items():
            pin['sha256']=digest(np.asarray(getattr(m,key)).tobytes())
        receipt['model_sha256']=digest(json.dumps(receipt,sort_keys=True,separators=(',',':')).encode())
        need(json.loads(json.dumps(receipt))==cp3_pd and receipt['model_sha256']==CP3_PD_SHA,'CP3_PD_PIN')
    # R3 is a CPU-only geometry ablation AFTER authenticating the entire CP3
    # model. No changes to the normal CP3 model, receipt or MJX route.
    if r3_hip_geometry is not None:
        need(not to_mjx and cp3_pd is not None,'R3_CPU_ONLY_CP3')
        m,env._humanup_r3_receipt=humanup_r3_hip_candidate(
            mujoco,m,tree,raw,assets,r3_hip_geometry,invariant)
    if m1_spec is not None:
        need(not to_mjx and cp3_pd is not None and r3_hip_geometry is None,'M1_ISOLATED_CP3')
        m,env._humanup_m1_receipt=humanup_m1_compile_teacher(
            mujoco,m,tree,raw,assets,m1_spec,stage1_hf_map=bool(m1_stage1_hf_map),
            stage1_hf_profile=m1_stage1_hf_profile)
    env._mj_model=m
    if to_mjx:
        env._mjx_model=mjx.put_model(m)
        # Geom indices can change after adding proxies. Rebind cached IDs.
        env._post_init()
    env._recovery_contact_receipt=receipt
    return receipt



HUMANUP_M1_STAGE1_HF_BASE_SOLREF=(.02,1.)
HUMANUP_M1_STAGE1_HF_FLOOR_SOLREF=(.01,1.)
HUMANUP_M1_STAGE1_HF_JOINT_SOLREF=(.01,1.)
# HF3 isolated Stage I dynamic contact & waist-limit response profiles (explicit whitelist ONLY).
# Default stage1_hf_profile=None or 'hf2_base' preserves 100% byte-identical HF2 XML & model hashes.
HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS=(
    'm1_left_ankle_roll_link_0','m1_left_ankle_roll_link_1',
    'm1_right_ankle_roll_link_0','m1_right_ankle_roll_link_1')
# HF4: only observed load-bearing collision regions; symmetric shoulder-yaw pair.
HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS=(
    'm1_torso_link_0','m1_left_shoulder_yaw_link_0','m1_right_shoulder_yaw_link_0')
HUMANUP_M1_STAGE1_HF3_WAIST_JOINT='waist_pitch_joint'
HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M=.003
HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M=.002
HUMANUP_M1_STAGE1_HF3_PROFILES={
    'hf2_base':dict(
        foot_floor_solref=(.01,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.01,1.),waist_pitch_margin_rad=0.,
        sim_dt=.001,decimation=20,
        conditional=False,description='HF2 baseline unchanged (foot/other floor 10ms, waist 10ms margin 0)'),
    'hf3_foot_only':dict(
        foot_floor_solref=(.004,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.01,1.),waist_pitch_margin_rad=0.,
        sim_dt=.001,decimation=20,
        conditional=False,description='P0 foot-only: 4 explicit foot-floor pairs 10ms->4ms (dampratio 1); torso/other floor & joints unchanged'),
    'hf3_waist_only':dict(
        foot_floor_solref=(.01,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.015,
        sim_dt=.001,decimation=20,
        conditional=False,description='P1 waist-only: waist_pitch_joint margin 0->0.015rad & solreflimit 10ms->5ms (dampratio 1); ranges/PD/caps/other joints/floor unchanged'),
    'hf3_combined':dict(
        foot_floor_solref=(.004,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.015,
        sim_dt=.001,decimation=20,
        conditional=False,description='P0+P1 combined: 4 foot-floor pairs 4ms + waist_pitch margin 0.015rad & 5ms'),
    # HF4 engineering hypotheses, not calibrated hardware properties; no auto-dispatch.
    'hf4_foot_moderate':dict(
        foot_floor_solref=(.006,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.015,
        sim_dt=.001,decimation=20,
        conditional=True,description='HF3 combined rebase: only foot-floor timeconst 4ms->6ms'),
    'hf4_upper_support':dict(
        foot_floor_solref=(.004,1.),other_floor_solref=(.01,1.),
        upper_floor_solref=(.007,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.015,
        sim_dt=.001,decimation=20,
        conditional=True,description='HF3 combined rebase: only torso and bilateral upper-arm floor timeconst 10ms->7ms'),
    'hf4_combined':dict(
        foot_floor_solref=(.006,1.),other_floor_solref=(.01,1.),
        upper_floor_solref=(.007,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.015,
        sim_dt=.001,decimation=20,
        conditional=True,description='Exact union of HF4 foot-moderate and upper-support, relative to HF3 combined'),
    'hf5_self_margin':dict(
        foot_floor_solref=(.004,1.),other_floor_solref=(.01,1.),
        upper_floor_solref=(.007,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.015,
        mapped_self_margin_m=HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M,
        mapped_self_gap_m=HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,
        sim_dt=.001,decimation=20,
        conditional=True,
        description='HF5 derived from hf4_upper_support: ONLY the 8 mapped cross-side foot-foot & opposing foot-shin self pairs set margin=0.003m gap=0.002m (pinned MuJoCo 3.2.7 includemargin=0.001m); all other 89 self pairs, 15 floor pairs, solref/solimp, joints, PD, caps unchanged'),
    'hf3_foot_dt05':dict(
        foot_floor_solref=(.004,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.01,1.),waist_pitch_margin_rad=0.,
        sim_dt=.0005,decimation=40,
        conditional=True,description='CONDITIONAL diagnostic only: hf3_foot_only at sim_dt=0.5ms, decimation=40 (control_dt=20ms preserved)'),
    'hf3_waist_m020':dict(
        foot_floor_solref=(.01,1.),other_floor_solref=(.01,1.),
        waist_pitch_solreflimit=(.005,1.),waist_pitch_margin_rad=.020,
        sim_dt=.001,decimation=20,
        conditional=True,description='CONDITIONAL diagnostic only: waist_pitch margin 0.020rad & solreflimit 5ms'),
}


def humanup_m1_resolve_hf_profile(stage1_hf_map,stage1_hf_profile=None):
    """Fail-closed whitelist resolver for isolated Stage I HF3 contact/joint-limit profiles."""
    if stage1_hf_profile is None:
        return None,None
    if not stage1_hf_map:
        raise RuntimeError('M1_XML_HF_PROFILE_REQUIRES_STAGE1_HF_MAP')
    if stage1_hf_profile not in HUMANUP_M1_STAGE1_HF3_PROFILES:
        raise RuntimeError('M1_XML_UNKNOWN_HF_PROFILE:'+str(stage1_hf_profile))
    return str(stage1_hf_profile),dict(HUMANUP_M1_STAGE1_HF3_PROFILES[stage1_hf_profile])
HUMANUP_M1_STAGE1_HF_MAPPED_SELF_SPEC=(
    ('left_foot_right_foot',('left_foot','right_foot'),('left_ankle_roll_link','right_ankle_roll_link'),
     (('m1_left_ankle_roll_link_0','m1_right_ankle_roll_link_0'),
      ('m1_left_ankle_roll_link_0','m1_right_ankle_roll_link_1'),
      ('m1_left_ankle_roll_link_1','m1_right_ankle_roll_link_0'),
      ('m1_left_ankle_roll_link_1','m1_right_ankle_roll_link_1'))),
    ('left_foot_right_shin',('left_foot','right_shin'),('left_ankle_roll_link','right_knee_link'),
     (('m1_left_ankle_roll_link_0','m1_right_knee_link_0'),
      ('m1_left_ankle_roll_link_1','m1_right_knee_link_0'))),
    ('right_foot_left_shin',('right_foot','left_shin'),('right_ankle_roll_link','left_knee_link'),
     (('m1_left_knee_link_0','m1_right_ankle_roll_link_0'),
      ('m1_left_knee_link_0','m1_right_ankle_roll_link_1'))),
)


def humanup_m1_verify_guard_self_coverage(primitives,self_pairs,legacy_geom_info=None):
    """Exhaustively prove whether all 3 legacy CP3 foot/shin guard pairs are covered by
    active source-inspired cross-side capsule self-collision pairs (2x2 foot-foot +
    2x1 left-foot/right-shin + 1x2 left-shin/right-foot = 8 pairs).
    Fail-closed: returns coverage_ok=False if any expected pair or body mapping is missing.
    """
    prim_by_name={p['name']:p for p in primitives}
    self_idx={frozenset(sp):i for i,sp in enumerate(self_pairs)}
    mapped_pair_names=[]
    ledger=[]
    all_ok=True
    for role,leg_names,exp_bodies,exp_pairs in HUMANUP_M1_STAGE1_HF_MAPPED_SELF_SPEC:
        matched=[]
        missing=[]
        for ga,gb in exp_pairs:
            pa=prim_by_name.get(ga);pb=prim_by_name.get(gb)
            idx=self_idx.get(frozenset((ga,gb)))
            body_ok=(pa is not None and pb is not None and {pa['body'],pb['body']}==set(exp_bodies))
            if idx is not None and body_ok:
                matched.append(dict(self_pair_index=int(idx),geom1=ga,geom2=gb,
                    body1=pa['body'],body2=pb['body'],physical_condim=3,physical_enabled=True))
                mapped_pair_names.append([ga,gb])
            else:
                missing.append(dict(geom1=ga,geom2=gb,present_in_self_pairs=(idx is not None),body_ok=body_ok))
                all_ok=False
        leg_meta=(
            {n:legacy_geom_info[n] for n in leg_names if n in legacy_geom_info}
            if legacy_geom_info is not None else None)
        ledger.append(dict(
            legacy_role=role,legacy_pair=list(leg_names),expected_bodies=list(exp_bodies),
            legacy_geom_info=leg_meta,expected_mapped_count=len(exp_pairs),
            matched_mapped_count=len(matched),matched_self_pairs=matched,missing_self_pairs=missing,
            coverage_complete=(len(missing)==0 and len(matched)==len(exp_pairs)),
            stage1_hf_legacy_pair_omitted=(len(missing)==0 and len(matched)==len(exp_pairs)),
            stage1_hf_task_fatal_semantics='retired legacy <0 boolean kill; physical condim=3 self-collision retained with conservative 3mm overlap cap + LF0 active/valid constraint check'))
    # Verify exact deduplication: 8 distinct mapped pairs
    if len({frozenset(p) for p in mapped_pair_names})!=8:
        all_ok=False
    return all_ok,mapped_pair_names,ledger


def humanup_m1_analytic_capsule_plane_gap(xp,geom_xpos,geom_xmat,geom_size,floor_z):
    """Exact signed vertical clearance between tilted capsule(s) and horizontal z=floor_z plane:
    gap = center_z - floor_z - radius - half_length * |R[2, 2]|.
    Works for single capsule (3,)/(3,3)/(2,) or batch (N,3)/(N,3,3)/(N,2+).
    """
    pos=xp.asarray(geom_xpos);mat=xp.asarray(geom_xmat);sz=xp.asarray(geom_size)
    if mat.ndim==1:
        axis_z=mat[8]
        return pos[2]-floor_z-sz[0]-sz[1]*xp.abs(axis_z)
    if mat.ndim==2 and mat.shape==(3,3):
        axis_z=mat[2,2]
        return pos[2]-floor_z-sz[0]-sz[1]*xp.abs(axis_z)
    R=mat.reshape(-1,3,3)
    return pos[:,2]-floor_z-sz[:,0]-sz[:,1]*xp.abs(R[:,2,2])


def humanup_m1_reset_bank_gap_decision(slot_min_gaps,qpos,*,pen_gate_m=.003,target_pen_m=.002,max_z_shift_m=.010):
    """LF0-inspired conditional minimal root-Z-only reset bank repair decision.
    - If ALL slots already satisfy min_gap >= -pen_gate_m (-3mm): strict NO-OP, byte-identical qpos.
    - If any slot violates min_gap < -pen_gate_m: apply smallest upward root-Z-only shift to reach
      -target_pen_m (-2mm; 1mm margin inside 3mm gate). Fail closed if required shift > max_z_shift_m.
    - Never modifies qpos[:, :2], orientation, joints, qvel, or ctrl; never intervenes mid-episode.
    """
    import numpy as np
    gaps=np.asarray(slot_min_gaps,dtype=np.float64)
    qp=np.asarray(qpos,dtype=np.float64).copy()
    if gaps.ndim!=1 or qp.ndim!=2 or qp.shape[0]!=gaps.shape[0] or qp.shape[1]<7:
        raise ValueError('M1_RESET_REPAIR_ABI')
    if not (np.isfinite(gaps).all() and np.isfinite(qp).all()):
        raise ValueError('M1_RESET_REPAIR_NONFINITE')
    viol=gaps<-float(pen_gate_m)
    if not bool(np.any(viol)):
        return qp,dict(
            correction_applied=False,status='VALID_NO_CORRECTION_NEEDED',
            pen_gate_m=float(pen_gate_m),target_pen_m=float(target_pen_m),
            max_z_shift_m=float(max_z_shift_m),
            old_min_gap_m=[float(g) for g in gaps],new_expected_min_gap_m=[float(g) for g in gaps],
            dz_per_slot_m=[0.0]*int(gaps.shape[0]),max_dz_m=0.0)
    dz=np.where(viol,np.maximum(0.0,(-float(target_pen_m))-gaps),0.0)
    if float(np.max(dz))>float(max_z_shift_m):
        raise RuntimeError(f'M1_RESET_REPAIR_EXCESSIVE_SHIFT:{float(np.max(dz)):.6f}m>{float(max_z_shift_m):.6f}m')
    qp[:,2]+=dz
    return qp,dict(
        correction_applied=True,status='MINIMAL_ROOT_Z_ONLY_APPLIED',
        pen_gate_m=float(pen_gate_m),target_pen_m=float(target_pen_m),
        max_z_shift_m=float(max_z_shift_m),
        old_min_gap_m=[float(g) for g in gaps],
        new_expected_min_gap_m=[float(g+d) for g,d in zip(gaps,dz)],
        dz_per_slot_m=[float(d) for d in dz],max_dz_m=float(np.max(dz)))


def humanup_m1_audit_and_repair_reset_bank(mj,model,bank,receipt,*,pen_gate_m=.003,target_pen_m=.002,max_z_shift_m=.010):
    """Static CPU FK audit of authenticated 5-slot reset bank against compiled floor & 15 capsules
    (0 dynamics steps). Applies conditional minimal root-Z-only repair ONLY if a slot violates
    strict 3mm gate; otherwise preserves byte-identical bank (NO-OP) with provenance receipt.
    """
    import hashlib
    import numpy as np
    def bank_sha(b):
        h=hashlib.sha256()
        for k in ('qpos','qvel','ctrl'):
            a=np.asarray(b[k],dtype=np.float64)
            h.update(k.encode()+b':'+str(a.shape).encode()+a.tobytes())
        return h.hexdigest()
    parent_sha=bank_sha(bank)
    ground=np.asarray(receipt['ground_ids'],dtype=np.int32)
    floor=int(receipt['floor_id']);floor_z=float(model.geom_pos[floor,2])
    gnames=[p['name'] for p in receipt['primitives']]
    qp_in=np.asarray(bank['qpos'],dtype=np.float64)
    qv_in=np.asarray(bank['qvel'],dtype=np.float64)
    ct_in=np.asarray(bank['ctrl'],dtype=np.float64)
    d=mj.MjData(model)
    def eval_slots(qp):
        slot_rows=[];mins=[]
        for si in range(qp.shape[0]):
            d.qpos[:]=qp[si];d.qvel[:]=qv_in[si];d.ctrl[:]=ct_in[si]
            mj.mj_forward(model,d)
            gaps=humanup_m1_analytic_capsule_plane_gap(
                np,d.geom_xpos[ground],d.geom_xmat[ground],model.geom_size[ground],floor_z)
            # Cross-check active floor & mapped self contacts in d.contact (read-only audit; never mutates bank!)
            c_dists=[];ms_at_reset=[]
            ms_id_set={tuple(sorted((int(a),int(b)))) for a,b in receipt.get('mapped_self_ids',[])}
            for ci in range(int(d.ncon)):
                g1=int(d.contact[ci].geom1);g2=int(d.contact[ci].geom2)
                if g1==floor or g2==floor:
                    c_dists.append(float(d.contact[ci].dist))
                elif tuple(sorted((g1,g2))) in ms_id_set:
                    cd=float(d.contact[ci].dist);cm=float(d.contact[ci].includemargin)
                    ms_at_reset.append(dict(geom1=g1,geom2=g2,dist_m=cd,includemargin_m=cm,
                        active=bool(cd<cm),positive_gap_active=bool(cd>0. and cd<cm),
                        efc_address=int(d.contact[ci].efc_address)))
            mg=float(np.min(gaps));mi=int(np.argmin(gaps))
            mins.append(mg)
            slot_rows.append(dict(
                slot=si,root_xyz=qp[si,:3].tolist(),
                analytic_min_gap_m=mg,deepest_geom=gnames[mi],deepest_geom_id=int(ground[mi]),
                analytic_gaps_m=[float(x) for x in gaps],
                active_floor_contacts=len(c_dists),
                active_floor_contact_min_dist_m=(min(c_dists) if c_dists else None),
                mapped_self_contacts_at_reset=ms_at_reset,
                active_mapped_self_contacts_at_reset=sum(1 for x in ms_at_reset if x['active'])))
        return mins,slot_rows
    old_mins,old_rows=eval_slots(qp_in)
    new_qp,dec=humanup_m1_reset_bank_gap_decision(
        old_mins,qp_in,pen_gate_m=pen_gate_m,target_pen_m=target_pen_m,max_z_shift_m=max_z_shift_m)
    if dec['correction_applied']:
        out_bank={**bank,'qpos':new_qp.astype(bank['qpos'].dtype)}
        new_mins,new_rows=eval_slots(new_qp)
        if any(g<-float(target_pen_m)-1e-5 for g in new_mins):
            raise RuntimeError('M1_RESET_REPAIR_POST_VERIFY_FAILED')
        derived_sha=bank_sha(out_bank)
    else:
        out_bank=bank
        new_mins,new_rows=old_mins,old_rows
        derived_sha=parent_sha
    report=dict(
        **dec,
        parent_bank_sha256=parent_sha,derived_bank_sha256=derived_sha,
        byte_identical_to_parent=(not dec['correction_applied'] and derived_sha==parent_sha),
        floor_id=floor,floor_z_m=floor_z,
        pre_audit_slots=old_rows,post_audit_slots=new_rows)
    return out_bank,report


def humanup_m1_classify_contact_lf0(xp,dist,normal,rel_vn,valid,unknown_active,*,depth_eps=5e-4,force_eps=1e-6,sep_vn_eps=1e-3):
    """Legacy heuristic shadow contact classifier (retained strictly as same-state shadow vs
    exact LF0-R8/R11 constraint-row proof humanup_m1_lf0_contact_proof):
      0 = absent_or_separated, 1 = loaded_active, 2 = proven_unloaded, 3 = invalid_or_unknown.
    """
    active=dist<=0.
    neg_force=active&(normal<-force_eps)
    deep_unloaded=active&(dist<-depth_eps)&(normal<=force_eps)&(rel_vn<=sep_vn_eps)
    invalid=unknown_active|(active&(~valid))|neg_force|deep_unloaded
    loaded=(~invalid)&active&(normal>force_eps)
    unloaded=(~invalid)&active&(~loaded)
    cls=xp.where(invalid,3,xp.where(loaded,1,xp.where(unloaded,2,0))).astype(xp.int32)
    return dict(cls=cls,loaded=loaded,proven_unloaded=unloaded,invalid=invalid)


def humanup_m1_lf0_contact_proof(xp,dist,includemargin,geom,dim,address,efc_force,efc_type,
        efc_J,efc_aref,qvel,qacc,rel_vn,valid,unknown_active,ngeom,*,cone=0):
    """Exact same-state LF0-R8 / LF0-R11 contact constraint proof reused from LF0 native_binding.py
    (blob 828562c2e20e66f6ad9b57302658d86cb76801a7), generalized safely for pinned MJX 3.2.7
    dim=1 (frictionless, 1 row, mjCNSTR_CONTACT_FRICTIONLESS=5) and dim=3 pyramidal (cone=0,
    4 rows, mjCNSTR_CONTACT_PYRAMIDAL=6). Unsupported dim/cone fails closed (class 3).
    Classes:
      0 = absent_or_separated (dist >= includemargin and not unknown_active)
      1 = loaded_active (active, valid, row_ok, exact positive normal multiplier sum > 0)
      2 = certified_zero_load_separating (LF0-R8: exact zero rows, J*qacc-aref >= 0, rel_vn >= 0 & row_mean >= 0)
      3 = invalid_or_unknown (fail-closed: unknown_active, bad/overlapping addr, wrong type, negative force, negative residual, sign mismatch)
      4 = certified_zero_load_approaching (LF0-R11: exact zero rows, J*qacc-aref >= 0, rel_vn < 0 & row_mean < 0)
    Zero-load certification NEVER waives hard 3mm geometric penetration and NEVER counts as positive foot load.
    Requires SAME-STATE mjx.forward data (not mixed pre-step/post-step residual).
    """
    dist=xp.asarray(dist);margin=xp.asarray(includemargin);geom=xp.asarray(geom)
    dim=xp.asarray(dim,dtype=xp.int32);addr=xp.asarray(address,dtype=xp.int32)
    efc_f=xp.asarray(efc_force);efc_t=xp.asarray(efc_type,dtype=xp.int32)
    efc_J=xp.asarray(efc_J);efc_a=xp.asarray(efc_aref)
    qvel=xp.asarray(qvel);qacc=xp.asarray(qacc);rel_vn=xp.asarray(rel_vn)
    nefc=efc_f.shape[0];ncon=geom.shape[0]
    geom_nonpad=xp.all(geom>=0,axis=1)
    geom_in_bounds=geom_nonpad&xp.all(geom<ngeom,axis=1)
    dm_finite=xp.isfinite(dist)&xp.isfinite(margin)
    geom_ok=geom_in_bounds&dm_finite
    # Pinned MJX 3.2.7 constraint activity is strict dist < includemargin; track exact == separately.
    active=geom_ok&(dist<margin)
    boundary_eq=geom_ok&(dist==margin)
    bad_slot=geom_nonpad&((~dm_finite)|((~geom_in_bounds)&(dist<margin)))
    n_rows=xp.where(dim==1,1,xp.where((dim==3)&(int(cone)==0),4,0)).astype(xp.int32)
    exp_type=xp.where(dim==1,5,6).astype(xp.int32)
    addr_ok=(n_rows>0)&(addr>=0)&(addr+n_rows<=nefc)
    # Pairwise non-overlapping constraint row interval check across all active slots
    use=active&addr_ok
    end=addr+n_rows
    eye_n=xp.eye(ncon,dtype=xp.bool_)
    ov_mat=(~eye_n)&use[:,None]&use[None,:]&(addr[:,None]<end[None,:])&(addr[None,:]<end[:,None])
    no_overlap=~xp.any(ov_mat,axis=1)
    # Gather up to 4 rows per contact slot cleanly without relying on clamped indexing
    offs=xp.arange(4,dtype=xp.int32)[None,:]
    m_row=offs<n_rows[:,None]
    safe_max=max(nefc-1,0)
    idx=xp.clip(addr[:,None]+offs,0,safe_max)
    res_all=efc_J@qacc-efc_a
    rv_all=efc_J@qvel
    if nefc>0:
        rows=efc_f[idx];rr=res_all[idx];rv=rv_all[idx];rt=efc_t[idx]
    else:
        z4=xp.zeros((ncon,4),dtype=efc_f.dtype)
        rows=z4;rr=z4;rv=z4;rt=xp.zeros((ncon,4),dtype=xp.int32)
    row_valid_elem=(~m_row)|(xp.isfinite(rows)&(rows>=0.)&(rt==exp_type[:,None])&xp.isfinite(rr)&xp.isfinite(rv))
    row_ok=addr_ok&no_overlap&xp.all(row_valid_elem,axis=1)&(nefc>0)
    total_normal=xp.sum(xp.where(m_row,rows,0.),axis=1)
    row_mean=xp.sum(xp.where(m_row,rv,0.),axis=1)/xp.maximum(n_rows.astype(rv.dtype),1.)
    all_exact_zero=xp.all((~m_row)|(rows==0.),axis=1)
    all_res_nonneg=xp.all((~m_row)|(rr>=0.),axis=1)
    # Exact LF0-R8 (separating) and LF0-R11 (approaching) zero-load proofs; no tolerance widening!
    zero_base=active&valid&row_ok&all_exact_zero&all_res_nonneg&xp.isfinite(rel_vn)&xp.isfinite(row_mean)
    cert_sep=zero_base&(rel_vn>=0.)&(row_mean>=0.)
    cert_app=zero_base&(rel_vn<0.)&(row_mean<0.)
    loaded=active&valid&row_ok&(total_normal>0.)
    invalid=unknown_active|bad_slot|(active&(~(loaded|cert_sep|cert_app)))
    cls=xp.where(invalid,3,xp.where(loaded,1,xp.where(cert_sep,2,xp.where(cert_app,4,0)))).astype(xp.int32)
    res_min=xp.min(xp.where(m_row,rr,xp.asarray(1e9,rr.dtype)),axis=1)
    res_max_abs=xp.max(xp.where(m_row,xp.abs(rr),xp.asarray(0.,rr.dtype)),axis=1)
    return dict(
        cls=cls,active=active,boundary_eq=boundary_eq,row_ok=row_ok,overlap=~no_overlap,
        loaded=loaded,certified_sep=cert_sep,certified_app=cert_app,invalid=invalid,
        total_normal=total_normal,row_mean_vn=row_mean,res_min=res_min,res_max_abs=res_max_abs)


def humanup_m1_analytic_capsule_capsule_gap(xp,geom_xpos,geom_xmat,geom_size,pair_ids):
    """Exact 3D capsule-capsule signed clearance reused from LF0 reset_geometry.py capsule_gap
    (blob c516668172734eb360d61847c7f972201b06fd6c): cross-product segment-to-segment distance
    minus (r1 + r2). Computes all K pairs in pair_ids (K, 2). Returns (min_gap, per_pair_gaps[K]).
    """
    pos=xp.asarray(geom_xpos);Rall=xp.asarray(geom_xmat).reshape(-1,3,3);sz=xp.asarray(geom_size)
    pids=xp.asarray(pair_ids,dtype=xp.int32)
    def one_pair(i,j):
        p=pos[i];r=Rall[i];s=sz[i];q=pos[j];t=Rall[j];u=sz[j]
        a=p-r[:,2]*s[1];b=p+r[:,2]*s[1]
        c=q-t[:,2]*u[1];d=q+t[:,2]*u[1]
        v=b-a;w=d-c;z=a-c
        def pt(x,y,e):
            h=e-y;h2=xp.sum(h*h)
            k=xp.clip(xp.sum((x-y)*h)/xp.where(h2>0,h2,1.),0.,1.)
            return xp.sum((x-y-k*h)**2)
        ds=xp.minimum(xp.minimum(pt(a,c,d),pt(b,c,d)),xp.minimum(pt(c,a,b),pt(d,a,b)))
        cross=xp.cross(v,w);den=xp.sum(cross*cross)
        k=xp.sum(xp.cross(w,z)*cross)/xp.where(den>0,den,1.)
        l=xp.sum(xp.cross(v,z)*cross)/xp.where(den>0,den,1.)
        interior=xp.sum((z+k*v-l*w)**2)
        ds=xp.minimum(ds,xp.where((den>0)&(k>=0)&(k<=1)&(l>=0)&(l<=1),interior,ds))
        return xp.sqrt(xp.maximum(ds,0.))-s[0]-u[0]
    gaps=xp.stack([one_pair(pids[k,0],pids[k,1]) for k in range(int(pids.shape[0]))])
    return xp.min(gaps),gaps


def humanup_m1_box_separation_sat(xp,p,r,s,q,t,u):
    """Exact 15-axis SAT box separation proxy reused from LF0 reset_geometry.py box_separation
    (blob c516668172734eb360d61847c7f972201b06fd6c). Separating-axis proxy, not Euclidean distance.
    """
    cross=xp.cross(r.T[:,None,:],t.T[None,:,:]).reshape((9,3))
    axes=xp.concatenate((r.T,t.T,cross),axis=0)
    norm=xp.linalg.norm(axes,axis=1)
    nondeg=norm>1e-6
    unit=axes/xp.where(nondeg,norm,1.)[:,None]
    gap=xp.abs(unit@(q-p))-xp.abs(unit@r)@s-xp.abs(unit@t)@u
    return xp.max(xp.where(nondeg,gap,xp.asarray(-1e9,gap.dtype)))


def humanup_m1_legacy_guard_geom_shadow(xp,geom_xpos,geom_xmat,geom_size,guard_ids):
    """Approximate geometric shadow proxy (ZERO physics injected) for the 3 omitted legacy CP3 guard pairs:
      [0] left_foot (box) <-> right_foot (box): 15-axis SAT separation proxy (not Euclidean distance)
      [1] left_foot (box) <-> right_shin (capsule): sampled+face-intersection segment-to-OBB distance minus radius
      [2] right_foot (box) <-> left_shin (capsule): sampled+face-intersection segment-to-OBB distance minus radius
    Returns (min_gap, per_pair_gaps[3]). Approximate proxy ONLY; never certifies legacy active-contact PASS.
    """
    pos=xp.asarray(geom_xpos);Rall=xp.asarray(geom_xmat).reshape(-1,3,3);sz=xp.asarray(geom_size)
    def box_capsule_dist(bi,ci):
        pb,pc=pos[bi],pos[ci];Rb,Rc=Rall[bi],Rall[ci];hb=sz[bi];rc,hc=sz[ci,0],sz[ci,1]
        p0=Rb.T@(pc-pb);d_loc=Rb.T@Rc[:,2]
        t_grid=xp.linspace(-hc,hc,9)
        safe_d=xp.where(xp.abs(d_loc)>1e-6,d_loc,xp.asarray(1.,pos.dtype))
        t_pos=xp.clip((hb-p0)/safe_d,-hc,hc)
        t_neg=xp.clip((-hb-p0)/safe_d,-hc,hc)
        t_zero=xp.clip(-p0/safe_d,-hc,hc)
        ts=xp.concatenate([t_grid,t_pos,t_neg,t_zero],axis=0)
        pts=p0[None,:]+ts[:,None]*d_loc[None,:]
        q=xp.abs(pts)-hb[None,:]
        out_d=xp.linalg.norm(xp.maximum(q,0.),axis=-1)
        in_d=xp.minimum(xp.max(q,axis=-1),0.)
        sd=out_d+in_d-rc
        return xp.min(sd)
    g0=humanup_m1_box_separation_sat(xp,pos[guard_ids[0,0]],Rall[guard_ids[0,0]],sz[guard_ids[0,0]],
                                        pos[guard_ids[0,1]],Rall[guard_ids[0,1]],sz[guard_ids[0,1]])
    g1=box_capsule_dist(guard_ids[1,0],guard_ids[1,1])
    g2=box_capsule_dist(guard_ids[2,0],guard_ids[2,1])
    pair_gaps=xp.stack([g0,g1,g2])
    return xp.min(pair_gaps),pair_gaps


def humanup_m1_teacher_xml(tree,scene_raw,spec,limits,caps,*,stage1_hf_map=False,stage1_hf_profile=None):
    """Isolated, authored source-geometry transfer on the CP3 skeleton.

    The input tree is a fresh, already CP3-authenticated in-memory tree.
    Map each source primitive/frame at neutral configuration to the named
    target body. Retain the target skeleton/inertia and six real fixed wrists;
    no claim of exact PhysX import or identical waist pivots. The source
    capsule replacement is an explicit straight-cylinder-section convention.
    When stage1_hf_map=True (isolated Stage I hard-fault mapping ONLY; default False
    preserves 100% historical XML bytes & receipts):
      (A) 15 floor capsule pairs get isolated solref="0.01 1" (preserving solimp/friction/margin/gap),
      (B) 23 limited hinge joints get isolated solreflimit="0.01 1" (preserving range/solimplimit/caps),
      (C) 3 redundant legacy CP3 guard pairs omitted ONLY after exhaustive 8/8 mapped cross-side
          foot/shin source self-pair coverage proof (97 source self pairs unchanged).
    When stage1_hf_profile is set (requires stage1_hf_map=True; whitelisted in
    HUMANUP_M1_STAGE1_HF3_PROFILES; 'hf2_base'/None preserves 100% byte-identical HF2 XML):
      - 'hf3_foot_only': ONLY the 4 explicit foot-floor capsule pairs get solref="0.004 1".
      - 'hf3_waist_only': ONLY waist_pitch_joint gets margin="0.015" & solreflimit="0.005 1".
      - 'hf3_combined': exact union of foot-only + waist-only.
    """
    import xml.etree.ElementTree as ET
    import numpy as np
    from scipy.spatial.transform import Rotation
    def need(ok,label):
        if not bool(ok):raise RuntimeError('M1_XML_'+label)
    prof_name,prof=humanup_m1_resolve_hf_profile(stage1_hf_map,stage1_hf_profile)
    hf3_active=(prof is not None and prof_name!='hf2_base')
    foot_set=set(HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS)
    def fmt(x):return ' '.join(format(float(v),'.17g') for v in np.ravel(x))
    def vec(attrs,key,default):return np.array(list(map(float,attrs.get(key,default).split())))
    def rot(attrs):
        return Rotation.from_euler('xyz',vec(attrs,'rpy','0 0 0')).as_matrix()
    def quat(R):
        q=Rotation.from_matrix(R).as_quat()
        return np.r_[q[3],q[:3]]
    def compose(parent,p,R):
        return parent[0]+parent[1]@p,parent[1]@R
    def map_frame(body,p,R):
        sp,sr=source[body];tp,tr=target[body]
        return tr.T@(sp+sr@p-tp),tr.T@sr@R
    tree=ET.fromstring(ET.tostring(tree))
    scene=ET.fromstring(scene_raw)
    mech=spec['source_mechanical'];joints=mech['joints']
    identity=(np.zeros(3),np.eye(3));source={'pelvis':identity};target={}
    pending=dict(joints)
    while pending:
        before=len(pending)
        for name,j in list(pending.items()):
            if j['parent'] in source:
                source[j['child']]=compose(source[j['parent']],vec(j['origin'],'xyz','0 0 0'),rot(j['origin']))
                del pending[name]
        need(len(pending)<before,'SOURCE_TREE')
    pelvis=tree.find(".//body[@name='pelvis']")
    need(pelvis is not None,'PELVIS')
    bodies={};parents={};local={}
    def walk(node,parent):
        name=node.get('name');need(name and name not in bodies,'BODY')
        p=vec(node.attrib,'pos','0 0 0');q=vec(node.attrib,'quat','1 0 0 0')
        need(not any(k in node.attrib for k in ('euler','axisangle','xyaxes','zaxis')),'BODY_ROTATION')
        R=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
        target[name]=identity if parent is None else compose(target[parent],p,R)
        bodies[name]=node;parents[name]=parent;local[name]=(p,R)
        for child in node.findall('body'):walk(child,name)
    walk(pelvis,None)
    need(set(source)<=set(target),'LINK_NAMES')
    rows=[]
    for name,j in joints.items():
        body=j['child'];node=bodies[body]
        need(parents[body]==j['parent'],'PARENT_'+name)
        tpos,trot=local[body];spos=vec(j['origin'],'xyz','0 0 0');srot=rot(j['origin'])
        translation=float(np.linalg.norm(tpos-spos))
        angle=float(Rotation.from_matrix(trot.T@srot).magnitude())
        neutral=float(np.linalg.norm(source[body][0]-target[body][0]))
        # Waist/shoulder offsets in the pinned target XML are known and
        # intentionally retained. A larger unexpected discrepancy fails.
        need(translation<=.025 and neutral<=.025 and angle<=.001,'FRAME_'+name)
        nodes=[x for x in node.findall('joint') if x.get('name')==name]
        need(len(nodes)==1,'JOINT_'+name)
        if j['type']=='fixed':
            need(translation<=1e-5 and angle<=1e-4,'WRIST_FRAME_'+name)
            node.remove(nodes[0])
        else:
            i=HUMANUP_JOINTS.index(name)
            nodes[0].set('range',fmt(limits[i]))
            nodes[0].set('actuatorfrcrange',fmt([-caps[i],caps[i]]))
            nodes[0].set('actuatorfrclimited','true')
            if stage1_hf_map:
                if hf3_active and name==HUMANUP_M1_STAGE1_HF3_WAIST_JOINT:
                    nodes[0].set('solreflimit',fmt(prof['waist_pitch_solreflimit']))
                    if float(prof['waist_pitch_margin_rad'])>0.:
                        nodes[0].set('margin',fmt([prof['waist_pitch_margin_rad']]))
                else:
                    nodes[0].set('solreflimit',fmt(HUMANUP_M1_STAGE1_HF_JOINT_SOLREF))
        rows.append(dict(joint=name,source_parent=j['parent'],target_parent=parents[body],
                         local_translation_delta_m=translation,local_rotation_delta_rad=angle,
                         neutral_translation_delta_m=neutral,fixed=j['type']=='fixed'))
    contact=tree.find('contact');actuator=tree.find('actuator')
    need(contact is not None and actuator is not None,'SECTIONS')
    # Preserve all target geoms as noncolliding visual/guard shapes; explicitly
    # replace dynamic pair topology. Retain legacy negative-gap safety pairs.
    for item in list(contact):contact.remove(item)
    for item in list(actuator):actuator.remove(item)
    for i,name in enumerate(HUMANUP_JOINTS):
        bound=fmt([-caps[i],caps[i]])
        ET.SubElement(actuator,'motor',name=name,joint=name,gear='1',ctrllimited='true',
                      ctrlrange=bound,forcelimited='true',forcerange=bound)
    for root in (tree,scene):
        for tag in ('keyframe','sensor'):
            child=root.find(tag)
            if child is not None:root.remove(child)
        need(root.find('equality') is None and root.find('tendon') is None,'EXTRA_CONSTRAINTS')
    # Floor/old shapes use only explicit pair topology, no implicit overlap.
    floor=scene.find(".//geom[@name='floor']");need(floor is not None,'FLOOR')
    floor.set('contype','0');floor.set('conaffinity','0')
    for g in tree.iter('geom'):
        g.set('contype','0');g.set('conaffinity','0')
    primitives=[]
    for body,cols in mech['active_collision'].items():
        need(body in bodies,'COLLISION_BODY')
        for i,c in enumerate(cols):
            need(c['type']=='cylinder','PRIMITIVE')
            radius=float(c['parameters']['radius']);half=float(c['parameters']['length'])/2
            need(radius>0 and half>0,'SIZE')
            p,R=map_frame(body,vec(c['origin'],'xyz','0 0 0'),rot(c['origin']))
            name='m1_'+body+'_'+str(i)
            ET.SubElement(bodies[body],'geom',name=name,type='capsule',pos=fmt(p),quat=fmt(quat(R)),
                size=fmt([radius,half]),mass='0',contype='0',conaffinity='0',condim='3',group='3')
            pair_kw=dict(name='m1_floor_'+name,geom1=name,geom2='floor',
                condim='3',friction='1 1',margin='0',gap='0')
            if stage1_hf_map:
                if hf3_active and name in foot_set:
                    pair_kw['solref']=fmt(prof['foot_floor_solref'])
                elif hf3_active and 'upper_floor_solref' in prof and name in HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS:
                    pair_kw['solref']=fmt(prof['upper_floor_solref'])
                else:
                    pair_kw['solref']=fmt(HUMANUP_M1_STAGE1_HF_FLOOR_SOLREF)
            ET.SubElement(contact,'pair',**pair_kw)
            primitives.append(dict(name=name,body=body,radius_m=radius,cylinder_half_length_m=half,
                target_local_pos=p.tolist(),target_local_quat=quat(R).tolist()))
    need(len(primitives)==15,'COLLISION_COUNT')
    # Explicit source-inspired non-adjacent body contact; true Isaac collision
    # filter unavailable. Same-body and parent-child pairs excluded. Positive
    # ground/self force is frictional (dim3); separate old guard pairs dim1.
    self_pairs=[]
    mapped_self_set={frozenset((ga,gb)) for _,_,_,eps in HUMANUP_M1_STAGE1_HF_MAPPED_SELF_SPEC for ga,gb in eps}
    has_mapped_self_mg=bool(hf3_active and ('mapped_self_margin_m' in prof or 'mapped_self_gap_m' in prof))
    mapped_self_mg_names=[]
    for i,a in enumerate(primitives):
        for b in primitives[i+1:]:
            ba,bb=a['body'],b['body']
            if ba==bb or parents[ba]==bb or parents[bb]==ba:continue
            name='m1_self_'+str(len(self_pairs))
            if has_mapped_self_mg and frozenset((a['name'],b['name'])) in mapped_self_set:
                mg_s=fmt([prof['mapped_self_margin_m']])
                gp_s=fmt([prof['mapped_self_gap_m']])
                mapped_self_mg_names.append([name,a['name'],b['name']])
            else:
                mg_s='0';gp_s='0'
            ET.SubElement(contact,'pair',name=name,geom1=a['name'],geom2=b['name'],
                          condim='3',friction='1 1',margin=mg_s,gap=gp_s)
            self_pairs.append([a['name'],b['name']])
    if has_mapped_self_mg:
        need(len(mapped_self_mg_names)==8,'HF5_MAPPED_SELF_MARGIN_PAIR_COUNT')
    guards=[['left_foot','right_foot'],['left_foot','right_shin'],['right_foot','left_shin']]
    guard_cov_ok=False;mapped_self_pairs=[];guard_ledger=[]
    if stage1_hf_map:
        guard_cov_ok,mapped_self_pairs,guard_ledger=humanup_m1_verify_guard_self_coverage(primitives,self_pairs)
        need(guard_cov_ok,'HOLD_MAPPING_EVIDENCE_INCOMPLETE_GUARD_SELF_COVERAGE')
    else:
        for i,(a,b) in enumerate(guards):
            ET.SubElement(contact,'pair',name='m1_guard_'+str(i),geom1=a,geom2=b,condim='1',margin='0',gap='0')
    # Source head URDF link origin is near pelvis. Record both link origin
    # and inertial center: actual Isaac fixed-link body-state ABI unavailable.
    # The inertial center is an explicitly selected teacher proxy because
    # source height targets 1.3/1.1 refer to a physically elevated head.
    h=spec['head_frame'];need(h['parent']=='torso_link','HEAD_PARENT')
    p=vec(h['joint_origin'],'xyz','0 0 0');R=rot(h['joint_origin'])
    com=p+R@vec(h['inertial_origin'],'xyz','0 0 0')
    for name,xyz in (('m1_head_origin',p),('m1_head_com',com)):
        q,_=map_frame('torso_link',xyz,np.eye(3))
        ET.SubElement(bodies['torso_link'],'site',name=name,pos=fmt(q),size='.005')
    # Source link-frame orientation/linear velocity resolved via mapped sites.
    for side in ('left','right'):
        body=side+'_ankle_roll_link';p,R=map_frame(body,np.zeros(3),np.eye(3))
        ET.SubElement(bodies[body],'site',name='m1_'+side+'_foot_frame',pos=fmt(p),
                      quat=fmt(quat(R)),size='.005')
    receipt=dict(frame_rows=rows,primitives=primitives,self_pairs=self_pairs,guard_pairs=guards,
        shape_rule='capsule radius=URDF radius, straight segment=URDF cylinder length; PhysX import not measured',
        head_choice='URDF head inertial COM proxy, link origin also measured; Isaac collapse/body-state semantics unverified',
        friction=1.,self_filter='explicit all named active primitive pairs except same link/direct parent',
        physical_wrist='remove six hinges/actuators; retain fixed inertial bodies at verified neutral local transforms',
        removed_old_ground_pairs=True,guard_pairs_active=(not stage1_hf_map))
    if stage1_hf_map:
        receipt.update(
            stage1_hf_map=True,
            floor_pair_solref=list(HUMANUP_M1_STAGE1_HF_FLOOR_SOLREF),
            joint_limit_solref=list(HUMANUP_M1_STAGE1_HF_JOINT_SOLREF),
            self_pair_solref=list(HUMANUP_M1_STAGE1_HF_BASE_SOLREF),
            legacy_guards_remapped=True,
            guard_self_coverage_verified=guard_cov_ok,
            mapped_self_pairs=mapped_self_pairs,
            guard_mapping_ledger=guard_ledger)
        if hf3_active:
            foot_pairs_found=['m1_floor_'+p['name'] for p in primitives if p['name'] in foot_set]
            need(len(foot_pairs_found)==4,'HF3_FOOT_PAIR_COUNT')
            receipt.update(
                stage1_hf_profile=prof_name,
                hf3_profile_spec=prof,
                foot_floor_pair_names=foot_pairs_found,
                foot_floor_solref=list(prof['foot_floor_solref']),
                other_floor_solref=list(prof['other_floor_solref']),
                waist_pitch_joint_name=HUMANUP_M1_STAGE1_HF3_WAIST_JOINT,
                waist_pitch_solreflimit=list(prof['waist_pitch_solreflimit']),
                waist_pitch_margin_rad=float(prof['waist_pitch_margin_rad']))
            if 'upper_floor_solref' in prof:
                upper_names=['m1_floor_'+p['name'] for p in primitives if p['name'] in HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS]
                need(len(upper_names)==3 and len(set(upper_names))==3,'HF4_UPPER_PAIR_COUNT')
                receipt.update(upper_floor_pair_names=upper_names,upper_floor_solref=list(prof['upper_floor_solref']))
            if has_mapped_self_mg:
                receipt.update(
                    mapped_self_margin_m=float(prof['mapped_self_margin_m']),
                    mapped_self_gap_m=float(prof['mapped_self_gap_m']),
                    mapped_self_includemargin_m=float(prof['mapped_self_margin_m']-prof['mapped_self_gap_m']),
                    mapped_self_margin_pair_names=mapped_self_mg_names)
    return ET.tostring(tree,encoding='utf-8'),ET.tostring(scene,encoding='utf-8'),receipt


def humanup_m1_compile_teacher(mj,base,tree,scene_raw,assets,spec,*,stage1_hf_map=False,stage1_hf_profile=None):
    """Compile new 23 motor derivative only after exact CP3 receipt.
    Never mutate base, source repository, or CP3 assets. No forward/step.
    When stage1_hf_map=True (default False preserves 100% historical model/hashes):
    verifies base jnt_solref == [0.02, 1.0] before applying isolated [0.01, 1.0] on
    the 15 floor pairs and 23 limited hinges, and verifies 8/8 mapped cross-side
    foot/shin self-pair coverage before omitting the 3 redundant legacy guard pairs.
    When stage1_hf_profile is set (whitelisted in HUMANUP_M1_STAGE1_HF3_PROFILES):
    verifies compiled pair_solref for the 4 explicit foot-floor pairs vs 11 other floor pairs
    vs 97 self pairs, and compiled jnt_solref/jnt_margin for waist_pitch_joint vs other 22 hinges.
    """
    import numpy as np
    import hashlib
    def need(ok,label):
        if not bool(ok):raise RuntimeError('M1_MODEL_'+label)
    prof_name,prof=humanup_m1_resolve_hf_profile(stage1_hf_map,stage1_hf_profile)
    hf3_active=(prof is not None and prof_name!='hf2_base')
    sim_dt=float(prof['sim_dt']) if hf3_active else float(HUMANUP_M1_PHYSICS_DT)
    decim=int(prof['decimation']) if hf3_active else int(HUMANUP_M1_DECIMATION)
    need(abs(sim_dt*decim-HUMANUP_M1_CONTROL_DT)<1e-12,'HF3_CLOCK_PRODUCT')
    source=spec['source_mechanical'];rows={r['name']:r for r in spec['mechanical_comparison']['joints']}
    ids=np.array([base.joint(n).id for n in HUMANUP_JOINTS])
    orig_a=np.array([int(np.flatnonzero(base.actuator_trnid[:,0]==i)[0]) for i in ids])
    need(base.nu==29 and np.all(base.actuator_gear[orig_a,0]==1) and
         np.all(base.actuator_gear[orig_a,1:]==0),'GEAR')
    need(np.allclose(base.jnt_axis[ids],[source['joints'][n]['axis'] for n in HUMANUP_JOINTS],atol=1e-6,rtol=0),'AXES')
    need(np.all(base.jnt_qposadr[ids]>=7) and np.all(base.jnt_dofadr[ids]>=6),'ADDRESSES')
    hard=np.array([[source['joints'][n]['limit'][k] for k in ('lower','upper')] for n in HUMANUP_JOINTS])
    limits=np.stack((np.maximum.reduce([base.jnt_range[ids,0],base.actuator_ctrlrange[orig_a,0],hard[:,0]]),
                     np.minimum.reduce([base.jnt_range[ids,1],base.actuator_ctrlrange[orig_a,1],hard[:,1]])),axis=1)
    default=np.asarray(HUMANUP_M1_DEFAULT)
    need(np.all(limits[:,0]<limits[:,1]) and np.all(default>=limits[:,0]) and np.all(default<=limits[:,1]),'TARGET_BOUNDS')
    caps=np.array([rows[n]['proposed_isolated_cap_nm'] for n in HUMANUP_JOINTS])
    need(np.all(caps>0) and np.all(caps<=base.jnt_actfrcrange[ids,1]) and np.all(caps<=-base.jnt_actfrcrange[ids,0]),'CAPS')
    if stage1_hf_map:
        # Mandatory pre-override baseline audit: refuse to overwrite specialized non-[0.02, 1.0] joint solref or nonzero margin!
        need(np.allclose(base.jnt_solref[ids],HUMANUP_M1_STAGE1_HF_BASE_SOLREF,atol=1e-9,rtol=0),
             'UNEXPECTED_BASE_JNT_SOLREF')
        if hf3_active:
            need(np.allclose(base.jnt_margin[ids],0.,atol=1e-12,rtol=0),'UNEXPECTED_BASE_JNT_MARGIN')
    robot,scene,receipt=humanup_m1_teacher_xml(tree,scene_raw,spec,limits,caps,
        stage1_hf_map=stage1_hf_map,stage1_hf_profile=stage1_hf_profile)
    new_assets=dict(assets);new_assets['g1_mjx_feetonly.xml']=robot
    m=mj.MjModel.from_xml_string(scene.decode(),assets=new_assets)
    # R1: source clock on isolated derivative only (CP3 stays 2 ms).
    need(base.opt.timestep==.002,'CP3_CLOCK')
    m.opt.timestep=sim_dt
    need((m.nq,m.nv,m.nu,m.njnt)==(30,29,23,24) and m.nbody==base.nbody,'23_DOF')
    names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,int(j)) for j in m.actuator_trnid[:,0]]
    need(tuple(names)==HUMANUP_JOINTS and np.array_equal(m.actuator_trnid[:,0],np.arange(1,24)) and
         np.array_equal(m.jnt_qposadr[1:],np.arange(7,30)) and np.array_equal(m.jnt_dofadr[1:],np.arange(6,29)),'ORDER')
    need(np.all(m.actuator_gear[:,0]==1) and np.all(m.actuator_gear[:,1:]==0) and
         np.all(m.actuator_gainprm[:,0]==1) and np.all(m.actuator_biasprm==0) and
         np.all(m.actuator_trntype==mj.mjtTrn.mjTRN_JOINT) and
         np.all(m.actuator_gaintype==mj.mjtGain.mjGAIN_FIXED) and
         np.all(m.actuator_biastype==mj.mjtBias.mjBIAS_NONE) and
         np.all(m.actuator_dyntype==mj.mjtDyn.mjDYN_NONE) and
         np.array_equal(m.jnt_axis[1:],base.jnt_axis[ids]) and
         np.all(m.actuator_ctrllimited) and np.all(m.actuator_forcelimited) and
         np.all(m.jnt_actfrclimited[1:]) and np.all(m.jnt_limited[1:]),'MOTOR_ABI')
    target=np.stack((-caps,caps),axis=1)
    need(np.allclose(m.actuator_ctrlrange,target,rtol=0,atol=1e-8) and
         np.allclose(m.actuator_forcerange,target,rtol=0,atol=1e-8) and
         np.allclose(m.jnt_actfrcrange[1:],target,rtol=0,atol=1e-8) and
         np.allclose(m.jnt_range[1:],limits,rtol=0,atol=1e-8),'LIMITS')
    for k in ('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat','body_parentid'):
        need(np.array_equal(getattr(m,k),getattr(base,k)),'INERTIA_'+k)
    for k in ('dof_armature','dof_damping','dof_frictionloss'):
        need(np.array_equal(getattr(m,k)[6:],getattr(base,k)[base.jnt_dofadr[ids]]),'DOF_'+k)
    for k in ('gravity','cone','integrator','solver','iterations','ls_iterations','disableflags','enableflags'):
        need(np.array_equal(getattr(m.opt,k),getattr(base.opt,k)),'SOLVER_'+k)
    expected_npair=15+len(receipt['self_pairs'])+(0 if stage1_hf_map else 3)
    need(m.opt.timestep==sim_dt and int(m.opt.cone)==0 and m.npair==expected_npair,'PAIR_COUNT')
    need(np.all(m.geom_contype==0) and np.all(m.geom_conaffinity==0),'NO_IMPLICIT_CONTACT')
    ground=[m.geom(x['name']).id for x in receipt['primitives']]
    floor=m.geom('floor').id
    guards=[sorted([m.geom(a).id,m.geom(b).id]) for a,b in receipt['guard_pairs']]
    pairs={tuple(sorted([int(a),int(b)])):i for i,(a,b) in enumerate(zip(m.pair_geom1,m.pair_geom2))}
    if stage1_hf_map:
        need(all(tuple(x) not in pairs for x in guards),'LEGACY_GUARD_PAIR_STILL_ACTIVE')
    else:
        # All three old negative-gap witnesses are explicitly in the new model.
        need(all(tuple(x) in pairs and m.pair_dim[pairs[tuple(x)]]==1 for x in guards),'GUARD_PAIRS')
    need(all(tuple(sorted([floor,g])) in pairs and m.pair_dim[pairs[tuple(sorted([floor,g]))]]==3 and
             np.all(m.pair_friction[pairs[tuple(sorted([floor,g]))],:2]==1.) for g in ground),'GROUND_PAIRS')
    need(int(m.geom_type[floor])==int(mj.mjtGeom.mjGEOM_PLANE) and np.allclose(m.geom_quat[floor],[1,0,0,0]),'FLOOR_FRAME')
    for g,row in zip(ground,receipt['primitives']):
        need(int(m.geom_type[g])==int(mj.mjtGeom.mjGEOM_CAPSULE) and
             int(m.geom_bodyid[g])==int(m.body(row['body']).id) and
             np.allclose(m.geom_size[g,:2],[row['radius_m'],row['cylinder_half_length_m']],atol=1e-8,rtol=0) and
             np.allclose(m.geom_pos[g],row['target_local_pos'],atol=1e-8,rtol=0) and
             abs(float(m.geom_quat[g]@np.asarray(row['target_local_quat'])))>=1-1e-8,'COMPILED_PRIMITIVE')
    for a,b in receipt['self_pairs']:
        pair=tuple(sorted([int(m.geom(a).id),int(m.geom(b).id)]))
        need(pair in pairs and m.pair_dim[pairs[pair]]==3 and np.all(m.pair_friction[pairs[pair],:2]==1.),'SELF_PAIR')
    has_mapped_self_mg=bool(hf3_active and ('mapped_self_margin_m' in prof or 'mapped_self_gap_m' in prof))
    if has_mapped_self_mg:
        need(np.all(m.geom_margin==0) and np.all(m.geom_gap==0),'HF5_NO_GEOM_LEVEL_MARGIN')
        mapped_pidx=[pairs[tuple(sorted([int(m.geom(ga).id),int(m.geom(gb).id)]))] for ga,gb in receipt['mapped_self_pairs']]
        need(len(mapped_pidx)==8 and len(set(mapped_pidx))==8,'HF5_MAPPED_SELF_PAIR_INDICES')
        mapped_pidx_set=set(mapped_pidx)
        other_pidx=[i for i in range(int(m.npair)) if i not in mapped_pidx_set]
        need(len(other_pidx)==int(m.npair)-8,'HF5_OTHER_PAIR_COUNT')
        need(np.allclose(m.pair_margin[mapped_pidx],float(prof['mapped_self_margin_m']),atol=1e-12,rtol=0)
             and np.allclose(m.pair_gap[mapped_pidx],float(prof['mapped_self_gap_m']),atol=1e-12,rtol=0),
             'HF5_MAPPED_SELF_PAIR_MARGIN_GAP')
        need(np.all(m.pair_margin[other_pidx]==0) and np.all(m.pair_gap[other_pidx]==0),'HF5_OTHER_PAIR_MARGIN_ZERO')
        receipt['mapped_self_pair_indices']=[int(i) for i in mapped_pidx]
    else:
        need(np.all(m.pair_margin==0) and np.all(m.pair_gap==0),'PAIR_MARGIN')
    if stage1_hf_map:
        fl_pidx=[pairs[tuple(sorted([floor,g]))] for g in ground]
        sl_pidx=[pairs[tuple(sorted([int(m.geom(a).id),int(m.geom(b).id)]))] for a,b in receipt['self_pairs']]
        if hf3_active:
            foot_set=set(HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS)
            foot_fl_pidx=[pairs[tuple(sorted([floor,int(m.geom(p['name']).id)]))] for p in receipt['primitives'] if p['name'] in foot_set]
            other_fl_pidx=[pairs[tuple(sorted([floor,int(m.geom(p['name']).id)]))] for p in receipt['primitives'] if p['name'] not in foot_set]
            need(len(foot_fl_pidx)==4 and len(other_fl_pidx)==11,'HF3_FLOOR_SPLIT')
            need(np.allclose(m.pair_solref[foot_fl_pidx],prof['foot_floor_solref'],atol=1e-9,rtol=0),'HF3_FOOT_FLOOR_SOLREF')
            if 'upper_floor_solref' in prof:
                upper_fl_pidx=[pairs[tuple(sorted([floor,int(m.geom(p['name']).id)]))]
                               for p in receipt['primitives'] if p['name'] in HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS]
                need(len(upper_fl_pidx)==3 and len(set(upper_fl_pidx))==3 and
                     set(upper_fl_pidx)<=set(other_fl_pidx),'HF4_UPPER_FLOOR_SPLIT')
                remaining_fl_pidx=[i for i in other_fl_pidx if i not in upper_fl_pidx]
                need(len(remaining_fl_pidx)==8,'HF4_OTHER_FLOOR_SPLIT')
                need(np.allclose(m.pair_solref[upper_fl_pidx],prof['upper_floor_solref'],atol=1e-9,rtol=0),'HF4_UPPER_FLOOR_SOLREF')
                need(np.allclose(m.pair_solref[remaining_fl_pidx],prof['other_floor_solref'],atol=1e-9,rtol=0),'HF4_OTHER_FLOOR_SOLREF')
            else:
                need(np.allclose(m.pair_solref[other_fl_pidx],prof['other_floor_solref'],atol=1e-9,rtol=0),'HF3_OTHER_FLOOR_SOLREF')
        else:
            need(np.allclose(m.pair_solref[fl_pidx],HUMANUP_M1_STAGE1_HF_FLOOR_SOLREF,atol=1e-9,rtol=0),'FLOOR_SOLREF')
        need(np.allclose(m.pair_solref[sl_pidx],HUMANUP_M1_STAGE1_HF_BASE_SOLREF,atol=1e-9,rtol=0),'SELF_SOLREF')
        need(np.allclose(m.pair_solimp,[.9,.95,.001,.5,2.],atol=1e-9,rtol=0),'PAIR_SOLIMP')
        if hf3_active:
            wp_i=names.index(HUMANUP_M1_STAGE1_HF3_WAIST_JOINT)
            other_j=[ji for ji in range(len(names)) if ji!=wp_i]
            need(np.allclose(m.jnt_solref[1+wp_i],prof['waist_pitch_solreflimit'],atol=1e-9,rtol=0),'HF3_WAIST_SOLREF')
            need(np.allclose(m.jnt_solref[1+np.asarray(other_j)],HUMANUP_M1_STAGE1_HF_JOINT_SOLREF,atol=1e-9,rtol=0),'HF3_OTHER_JNT_SOLREF')
            need(abs(float(m.jnt_margin[1+wp_i])-float(prof['waist_pitch_margin_rad']))<=1e-9,'HF3_WAIST_MARGIN')
            need(np.array_equal(m.jnt_margin[1+np.asarray(other_j)],base.jnt_margin[ids[other_j]]),'HF3_OTHER_JNT_MARGIN')
        else:
            need(np.allclose(m.jnt_solref[1:],HUMANUP_M1_STAGE1_HF_JOINT_SOLREF,atol=1e-9,rtol=0),'JNT_SOLREF')
            need(np.array_equal(m.jnt_margin[1:],base.jnt_margin[ids]),'JNT_MARGIN')
        need(np.array_equal(m.jnt_solimp[1:],base.jnt_solimp[ids]),'JNT_SOLIMP')
        # Verify legacy foot=box, shin=capsule geom types for geometric shadow kernel
        for fn in ('left_foot','right_foot'):
            need(int(m.geom_type[m.geom(fn).id])==int(mj.mjtGeom.mjGEOM_BOX),'LEGACY_FOOT_TYPE')
        for sn in ('left_shin','right_shin'):
            need(int(m.geom_type[m.geom(sn).id])==int(mj.mjtGeom.mjGEOM_CAPSULE),'LEGACY_SHIN_TYPE')
        legacy_geom_info={}
        for gname in ('left_foot','right_foot','left_shin','right_shin'):
            gid=int(m.geom(gname).id);bid=int(m.geom_bodyid[gid])
            legacy_geom_info[gname]=dict(
                geom_id=gid,body_id=bid,body_name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,bid),
                geom_type=int(m.geom_type[gid]),size=m.geom_size[gid].tolist(),
                pos=m.geom_pos[gid].tolist(),quat=m.geom_quat[gid].tolist())
        cov_ok,_,full_ledger=humanup_m1_verify_guard_self_coverage(
            receipt['primitives'],receipt['self_pairs'],legacy_geom_info=legacy_geom_info)
        need(cov_ok,'COMPILED_GUARD_COVERAGE')
        mapped_self_ids=[sorted([int(m.geom(a).id),int(m.geom(b).id)]) for a,b in receipt['mapped_self_pairs']]
        need(all(tuple(x) in pairs for x in mapped_self_ids),'COMPILED_MAPPED_SELF_IDS')
        joint_audit_table=[]
        for ji,jname in enumerate(names):
            lo_j,hi_j=float(limits[ji,0]),float(limits[ji,1]);span_j=hi_j-lo_j;mid_j=.5*(lo_j+hi_j)
            jrow=dict(
                index=ji,joint=jname,urdf_range=[float(hard[ji,0]),float(hard[ji,1])],
                compiled_range=[lo_j,hi_j],
                soft_reward_bounds=[mid_j-.475*span_j,mid_j+.475*span_j],
                target_bounds=[lo_j,hi_j],
                hard_abort_rad=float(min(.020,.015*span_j)),
                old_solreflimit=base.jnt_solref[ids[ji]].tolist(),
                new_solreflimit=m.jnt_solref[1+ji].tolist(),
                solimplimit=m.jnt_solimp[1+ji].tolist(),
                axis=m.jnt_axis[1+ji].tolist(),limited=bool(m.jnt_limited[1+ji]),
                cap_nm=float(caps[ji]))
            if hf3_active:
                jrow.update(old_margin_rad=float(base.jnt_margin[ids[ji]]),new_margin_rad=float(m.jnt_margin[1+ji]))
            joint_audit_table.append(jrow)
        if hf3_active:
            receipt.update(
                foot_floor_pair_ids=[int(x) for x in foot_fl_pidx],
                other_floor_pair_ids=[int(x) for x in other_fl_pidx],
                waist_pitch_joint_id=int(1+wp_i))
            if 'upper_floor_solref' in prof:
                receipt.update(upper_floor_pair_ids=[int(x) for x in upper_fl_pidx],
                               remaining_floor_pair_ids=[int(x) for x in remaining_fl_pidx])
        receipt.update(
            mapped_self_ids=mapped_self_ids,
            legacy_guard_ordered_ids=[[int(m.geom(a).id),int(m.geom(b).id)] for a,b in receipt['guard_pairs']],
            legacy_guard_geom_info=legacy_geom_info,
            guard_mapping_ledger=full_ledger,
            joint_audit_table=joint_audit_table,
            solver_options=dict(
                integrator=int(m.opt.integrator),solver=int(m.opt.solver),
                iterations=int(m.opt.iterations),ls_iterations=int(m.opt.ls_iterations),
                disableflags=int(m.opt.disableflags),enableflags=int(m.opt.enableflags),
                refsafe_enabled=(not bool(int(m.opt.disableflags)&int(mj.mjtDisableBit.mjDSBL_REFSAFE)))))

    receipt.update(robot_sha256=hashlib.sha256(robot).hexdigest(),scene_sha256=hashlib.sha256(scene).hexdigest(),
        joints=names,limits=limits.tolist(),source_reward_limits=hard.tolist(),caps=caps.tolist(),
        kp=[rows[n]['source_kp'] for n in names],kd=[rows[n]['source_kd'] for n in names],
        archived_qpos_addresses=base.jnt_qposadr[ids].tolist(),archived_qvel_addresses=base.jnt_dofadr[ids].tolist(),
        ground_ids=[int(g) for g in ground],floor_id=int(floor),guard_ids=[[int(g) for g in pair] for pair in guards],
        bodyweight_n=float(m.body_mass.sum()*abs(m.opt.gravity[2])),
        head_sites=[int(m.site(n).id) for n in ('m1_head_origin','m1_head_com')],
        foot_sites=[int(m.site('m1_'+s+'_foot_frame').id) for s in ('left','right')],
        foot_bodies=[int(m.body(s+'_ankle_roll_link').id) for s in ('left','right')],
        pelvis_body=int(m.body('pelvis').id),model_arrays={},
        physics_clock=dict(cp3_dt=float(base.opt.timestep),sim_dt=float(m.opt.timestep),
            decimation=decim,control_dt=HUMANUP_M1_CONTROL_DT))
    array_keys=('qpos0','body_mass','body_inertia','body_pos','body_quat','jnt_range','jnt_axis','jnt_qposadr',
                'jnt_dofadr','actuator_gear','actuator_ctrlrange','actuator_forcerange','geom_pos','geom_quat',
                'geom_size','geom_type','geom_bodyid','pair_geom1','pair_geom2','pair_dim','pair_friction',
                'pair_margin','pair_gap','pair_solref','pair_solimp','actuator_trntype','actuator_gaintype',
                'actuator_biastype','actuator_dyntype','site_pos','site_quat','site_bodyid','dof_armature','dof_damping','dof_frictionloss')
    if stage1_hf_map:
        array_keys=array_keys+('jnt_solref','jnt_solimp','jnt_limited','jnt_margin')
    for key in array_keys:
        a=np.asarray(getattr(m,key));receipt['model_arrays'][key]=dict(shape=list(a.shape),dtype=str(a.dtype),
            sha256=hashlib.sha256(a.tobytes()).hexdigest())
    return m,receipt


def humanup_r3_expected_hip(side):
    """Active collision only in the pinned Stage I custom-collision URDF."""
    if side not in ('left','right'):raise ValueError('R3_SOURCE_SIDE')
    return dict(link=side+'_hip_yaw_link',xyz=[-.025,0.,-.1],rpy=[0.,.52,0.],
                radius=.03,length=.2,active_collision='cylinder',mesh_collision=False)


def humanup_r3_hip_xml(tree,specs):
    """Change only two existing ground collision proxies in place in XML.
    The HumanUP mesh collision is commented out on BOTH sides. Never enable
    visual meshes or add/remove any pair for this source-fidelity ablation."""
    import math
    def need(ok,label):
        if not ok:raise RuntimeError('R3_HIP_XML_'+label)
    need(set(specs)=={'left','right'},'SIDES')
    contact=tree.find('contact');need(contact is not None,'CONTACT')
    changes=[]
    for side in ('left','right'):
        z=specs[side];body=side+'_hip_yaw_link';proxy='recovery_'+side+'_hip_yaw'
        need(z==humanup_r3_expected_hip(side),'SOURCE_SPEC')
        nodes=tree.findall(".//body[@name='"+body+"']");need(len(nodes)==1,'BODY')
        node=nodes[0];primitives=node.findall("./geom[@name='"+proxy+"']")
        need(len(primitives)==1,'GEOM')
        g=primitives[0]
        need(g.get('type') in ('capsule','sphere') and g.get('mass')=='0','PROXY')
        # Prove the existing geometry has one explicit floor pair only.
        prior=[x for x in contact.findall('pair') if proxy in (x.get('geom1'),x.get('geom2'))]
        need(len(prior)==1 and prior[0].get('name')=='recovery_floor_'+proxy and
             {prior[0].get('geom1'),prior[0].get('geom2')}=={'floor',proxy},'FLOOR_PAIR')
        before=dict(g.attrib)
        for k in ('fromto','pos','quat','size','type','euler','axisangle','xyaxes','zaxis'):
            g.attrib.pop(k,None)
        # URDF RPY has only a Y rotation; explicit quaternion avoids Euler ABI ambiguity.
        g.attrib.update(type='cylinder',pos='-.025 0 -.1',size='.03 .1',
                        quat=' '.join(format(v,'.17g') for v in (math.cos(.26),0.,math.sin(.26),0.)))
        changes.append(dict(side=side,proxy=proxy,old_proxy=before,new_proxy=dict(g.attrib),
                            pair=prior[0].get('name'),mesh_collision=False))
    return changes


def humanup_r3_hip_candidate(mj,base,tree,scene_raw,assets,specs,invariant):
    """Recompile (rather than mutate collision bounds in-place). Exact
    rigid-body/actuator/solver invariants and original pair properties."""
    import hashlib,json
    import xml.etree.ElementTree as ET
    import numpy as np
    def need(ok,label):
        if not bool(ok):raise RuntimeError('R3_CANDIDATE_'+label)
    def sha(x):return hashlib.sha256(x).hexdigest()
    changes=humanup_r3_hip_xml(tree,specs)
    xml=ET.tostring(tree,encoding='utf-8')
    new_assets=dict(assets);new_assets['g1_mjx_feetonly.xml']=xml
    m=mj.MjModel.from_xml_string(scene_raw.decode(),assets=new_assets)
    # Exactly the already-authenticated CP3 compiled corrections, no change
    # to force, inertia, solver, wrist, floor or original source assets.
    m.opt.timestep=base.opt.timestep
    m.vis.global_.offwidth=base.vis.global_.offwidth
    m.vis.global_.offheight=base.vis.global_.offheight
    for k in ('jnt_range','actuator_ctrlrange','actuator_gainprm','actuator_biasprm'):
        getattr(m,k)[:]=getattr(base,k)
    for k in ('nq','nv','nu','nbody','njnt','nsite','nsensor','nsensordata','na','nkey','ngeom'):
        need(getattr(m,k)==getattr(base,k),'ABI_'+k)
    for k in invariant+('jnt_actfrclimited','mesh_vert','geom_bodyid','geom_dataid','geom_contype',
                         'geom_conaffinity','geom_friction','geom_condim','geom_solref','geom_solimp'):
        need(np.array_equal(getattr(m,k),getattr(base,k)),'INVARIANT_'+k)
    for k in ('timestep','gravity','cone','integrator','solver','iterations','ls_iterations',
              'disableflags','enableflags','tolerance','ls_tolerance'):
        need(np.array_equal(getattr(m.opt,k),getattr(base.opt,k)),'OPTION_'+k)
    obj=mj.mjtObj
    def name(mod,kind,i):return mj.mj_id2name(mod,kind,int(i))
    altered=set()
    for c in changes:
        i=base.geom(c['proxy']).id;need(i==m.geom(c['proxy']).id,'PROXY_ID')
        altered.add(i)
        # A compiled cylinder has radius then half length. Its AABB/rbound
        # must come from compilation, not the old capsule. Validate the link-local frame too.
        need(m.geom_type[i]==mj.mjtGeom.mjGEOM_CYLINDER and
             np.allclose(m.geom_size[i,:2],[.03,.1],rtol=0,atol=1e-12) and
             np.allclose(m.geom_pos[i],[-.025,0.,-.1],rtol=0,atol=1e-12),'CYLINDER')
        expect=np.fromstring(c['new_proxy']['quat'],sep=' ')
        need(abs(float(np.dot(m.geom_quat[i],expect)))>=1-1e-12,'CYLINDER_ORIENTATION')
        c.update(proxy_id=int(i))
    need(len(altered)==2,'TWO_HIPS')
    same=[i for i in range(m.ngeom) if i not in altered]
    for k in ('geom_type','geom_pos','geom_quat','geom_size'):
        need(np.array_equal(getattr(m,k)[same],getattr(base,k)[same]),'UNCHANGED_'+k)
    for i in range(m.ngeom):
        need(name(m,obj.mjOBJ_GEOM,i)==name(base,obj.mjOBJ_GEOM,i),'GEOM_NAME_ORDER')
    for kind,n in ((obj.mjOBJ_BODY,m.nbody),(obj.mjOBJ_JOINT,m.njnt),
                   (obj.mjOBJ_ACTUATOR,m.nu),(obj.mjOBJ_SITE,m.nsite),(obj.mjOBJ_SENSOR,m.nsensor)):
        need([name(m,kind,i) for i in range(n)]==[name(base,kind,i) for i in range(n)],'NAME_ABI')
    # Identical pair names/order, geom IDs and physical properties. No new
    # visual-mesh collision or self-contact is allowed in R3-R1.
    need(m.npair==base.npair and
         [name(m,obj.mjOBJ_PAIR,i) for i in range(m.npair)]==
         [name(base,obj.mjOBJ_PAIR,i) for i in range(base.npair)],'PAIR_COUNT_ORDER')
    props=('pair_geom1','pair_geom2','pair_dim','pair_friction','pair_solref','pair_solreffriction',
           'pair_solimp','pair_margin','pair_gap')
    for k in props:
        need(np.array_equal(getattr(m,k),getattr(base,k)),'PAIR_'+k)
    for c in changes:
        ids=[i for i in range(m.npair) if c['proxy_id'] in (m.pair_geom1[i],m.pair_geom2[i])]
        need(len(ids)==1 and {int(m.pair_geom1[ids[0]]),int(m.pair_geom2[ids[0]])}==
             {m.geom('floor').id,c['proxy_id']},'HIP_FLOOR_ONLY')
    receipt=dict(schema='HUMANUP_R3_HIP_CYLINDER_ONLY_CPU_V2',
                 parent_model=CP3_PD_SHA,xml_sha256=sha(xml),changes=changes,
                 native_self_pairs_unchanged=True,all_pairs_unchanged=True,physical_arrays_exact=True,
                 geometry_scope='two hip-yaw proxies only; cylinder-only active source collision; no mesh enabled',
                 array_pins={k:sha(np.asarray(getattr(m,k)).tobytes()) for k in invariant+
                             ('geom_type','geom_size','geom_pos','geom_quat','mesh_vert','pair_geom1','pair_geom2','pair_dim','pair_friction')})
    receipt['model_sha256']=sha(json.dumps(receipt,sort_keys=True,separators=(',',':')).encode())
    return m,receipt

def progressive_target(xp,default,action,joint_range,ctrl_range,height,up,active,*,full_range=False):
    """Bounded asymmetric target expansion, exact legacy mapping outside recovery."""
    legacy=default+action*.5
    lo=xp.maximum(joint_range[:,0],ctrl_range[:,0])
    hi=xp.minimum(joint_range[:,1],ctrl_range[:,1])
    blend=xp.clip(xp.maximum((.65-height)/.12,(.90-up)/.40),0.,1.)
    span=.5+.75*blend
    a=xp.clip(action,-1.,1.)
    upper=xp.maximum(hi-default,0.)
    lower=xp.maximum(default-lo,0.)
    if not full_range:
        upper=xp.minimum(span,upper)
        lower=xp.minimum(span,lower)
    target=xp.clip(default+xp.where(a>=0,a*upper,a*lower),lo,hi)
    return xp.where(active,target,legacy)


def progressive_potential(xp,w):
    # Full signed orientation range; foot support and lifting are useful
    # even before standing. No repeated positive reward for remaining still.
    support=(w['support_side']>=0).astype(xp.float32)
    return (.55*xp.clip(w['height']/.65,0.,1.)+
            .35*xp.clip((w['up']+1.)*.5,0.,1.)+
            .10*support*xp.clip(w['height']/.65,0.,1.))


A3_GAIT_EVENTS=('gait_controls','raw_left','raw_right','raw_double','raw_air',
                'raw_switch','loaded_switch','loaded_support','gait_credit')
A3_GAIT_VALUES=('left_load_bw','right_load_bw','resume_slip','resume_ctrl_excess',
                'resume_reward_delta','forward_progress','linear_error2','yaw_error2')


def a3_gait_initial(xp):
    return dict(raw_last=xp.asarray(0,xp.int32),loaded_last=xp.asarray(0,xp.int32),
                dwell_side=xp.asarray(0,xp.int32),dwell=xp.asarray(0,xp.int32),
                credits=xp.asarray(0,xp.int32))


def a3_resume_terms(xp,old,*,active,support_side,foot_loads,bodyweight,
                    tracking_x2,tracking_y2,tracking_yaw2,forward_progress,slip,ctrl_excess,
                    strict_ticks,previous_ticks,strict_switches,previous_switches,phase_active=None):
    """Resume shaping and raw gait observation, independent of strict success.

    Ground contact alternations are counted independently of tracking. A
    second witness requires exclusive loaded support for three controls.
    Bonus is capped at two qualified switches per episode (not per relapse).
    Dense penalties remain nonpositive to avoid rewarding delayed success.
    """
    i=xp.int32
    if phase_active is None:phase_active=active
    operands=xp.stack((bodyweight,tracking_x2,tracking_y2,tracking_yaw2,
                      forward_progress,slip,ctrl_excess,foot_loads[0],foot_loads[1]))
    valid=xp.all(xp.isfinite(operands))&(bodyweight>0)&xp.all(foot_loads>=0)&(
        tracking_x2>=0)&(tracking_y2>=0)&(tracking_yaw2>=0)&(slip>=0)&(ctrl_excess>=0)
    fraction=foot_loads/xp.maximum(bodyweight,1e-6)
    lin=tracking_x2+tracking_y2
    valid=valid&xp.all(xp.isfinite(fraction))&xp.isfinite(lin)
    active=active&valid
    loaded=fraction>.01
    single=active&(support_side>0)
    raw_switch=single&(old['raw_last']>0)&(support_side!=old['raw_last'])
    raw_last=xp.where(active&(support_side>=0),xp.where(single,support_side,old['raw_last']),0).astype(i)
    exclusive=xp.where(loaded[0]&~loaded[1],1,xp.where(loaded[1]&~loaded[0],2,0)).astype(i)
    qualified=single&(exclusive==support_side)
    dwell=xp.where(qualified,xp.where(old['dwell_side']==exclusive,old['dwell']+1,1),0).astype(i)
    confirmed=qualified&(dwell>=3)
    loaded_switch=confirmed&(old['loaded_last']>0)&(exclusive!=old['loaded_last'])
    loaded_last=xp.where(active&(support_side>=0),xp.where(confirmed,exclusive,old['loaded_last']),0).astype(i)
    credit=loaded_switch&(old['credits']<2)&(forward_progress>=.08)&(slip<=.25)
    carry=dict(raw_last=raw_last,loaded_last=loaded_last,
               dwell_side=xp.where(qualified,exclusive,0).astype(i),dwell=dwell,
               credits=(old['credits']+credit.astype(i)).astype(i))
    # Explicit linear/angular scales for shaping only; strict legacy norm
    # and success counters are NOT modified.
    penalties=(.012*xp.clip(lin/.04,0.,1.)+
               .016*xp.clip(tracking_yaw2/.04,0.,1.)+
               .008*xp.clip((.08-forward_progress)/.08,0.,1.)+
               .008*xp.clip(slip/.25,0.,1.)+
               .004*xp.clip(ctrl_excess/.05,0.,1.)+
               .006*(~xp.any(loaded)).astype(xp.float32))
    # A relapse or terminal cancels the accumulated strict progress
    # potential. No reward cycling by repeatedly abandoning Resume.
    next_ticks=xp.where(active,strict_ticks,0)
    next_switches=xp.where(active,strict_switches,0)
    progress=.25*(.98*xp.clip(next_ticks/50.,0.,1.)-xp.clip(previous_ticks/50.,0.,1.))
    progress+=.10*(.98*xp.clip(next_switches/2.,0.,1.)-xp.clip(previous_switches/2.,0.,1.))
    delta=xp.where(phase_active&valid,progress-xp.where(active,penalties,0.)+
                   .04*credit.astype(xp.float32),0.).astype(xp.float32)
    metrics=dict(gait_controls=active,raw_left=active&(support_side==1),
        raw_right=active&(support_side==2),raw_double=active&(support_side==0),
        raw_air=active&(support_side<0),raw_switch=raw_switch,
        loaded_switch=loaded_switch,loaded_support=active&xp.any(loaded),gait_credit=credit,
        left_load_bw=fraction[0],right_load_bw=fraction[1],resume_slip=slip,
        resume_ctrl_excess=ctrl_excess,resume_reward_delta=delta,forward_progress=forward_progress,
        linear_error2=lin,yaw_error2=tracking_yaw2)
    metrics={k:xp.where(active,v,0.) for k,v in metrics.items()}
    metrics['resume_reward_delta']=delta
    return carry,metrics,delta,valid


def a3_resume_contract():
    return dict(schema='IARL_V1_RESUME_SHAPING_1',phase='upright eligible Resume only',
                linear_error_scale_mps=.2,yaw_error_scale_radps=.2,
                linear_penalty=.012,yaw_penalty=.016,low_speed_penalty=.008,
                slip_penalty=.008,slip_scale_mps=.25,ctrl_penalty=.004,ctrl_scale_rad=.05,
                unloaded_penalty=.006,load_fraction=.01,dwell_ticks=3,
                switch_bonus=.04,max_switch_credits=2,switch_slip_cap_mps=.25,
                cancel_progress_on_relapse_or_terminal=True,strict_tick_potential=.25,
                strict_switch_potential=.10,potential_discount=.98,
                strict_success_unchanged=True)


A4_TRACE_FIELDS=('valid','done','truncation','fatal','timeout','stabilized','resume','upright',
    'nonfoot','support_side','left_load_bw','right_load_bw','tracking_norm',
    'vx_error','vy_error','yaw_error','forward_progress','slip','ctrl_excess',
    'joint_excess','world_dx','command_x','command_y','command_yaw',
    'native_reward','legacy_a3_reward','aligned_reward')


def a4_contract():
    # Provisional engineering criteria, frozen before observing A4 traces.
    # Functional motion is NOT a strict physical-safety certification.
    return dict(schema='IARL_V1_A4_GAIT_WINDOW_1',control_dt=.02,window_ticks=100,
        primary_windows=2,nominal_start_tick=0,command=[.2,0.,0.],
        linear_rmse_mps=[.15,.15],yaw_rmse_radps=.30,minimum_world_dx_m=.20,
        minimum_mean_forward_mps=.10,mean_slip_cap_mps=.15,
        load_fraction=.01,loaded_coverage=.95,minimum_loaded_switches=2,
        loaded_dwell_ticks=3,physical_excess_tolerance=1e-6,
        strict_legacy_unchanged=True,not_mastery=True)


def a4_aligned_reward(xp,legacy,native,*,phase_active,terminal,relapse,success,
                      previous_ticks,next_ticks,previous_switches,next_switches):
    """Resume uses the existing locomotion objective plus bounded,
    signed progress and event shaping. Outside Resume reward is exact A3.
    No extra per-control survival bonus or saturated tracking penalty."""
    t=xp.where(terminal|relapse,0,next_ticks)
    sw=xp.where(terminal|relapse,0,next_switches)
    delta=.10*(.98*xp.clip(t/50.,0.,1.)-xp.clip(previous_ticks/50.,0.,1.))
    delta+=.05*(.98*xp.clip(sw/2.,0.,1.)-xp.clip(previous_switches/2.,0.,1.))
    delta+=.4*(success&~terminal).astype(xp.float32)-.20*terminal.astype(xp.float32)-.10*(relapse&~terminal).astype(xp.float32)
    return xp.where(phase_active,native+delta,legacy)


def a4_trace_report(np,trace,mode):
    """Independent host reader of retained per-control operands.
    No retrospective window search: primary windows begin at command onset.
    Later complete windows are descriptive only. Invalid/dummy rows cannot pass."""
    c=a4_contract()
    a=np.asarray(trace,np.float64)
    if a.ndim!=2 or a.shape[1]!=len(A4_TRACE_FIELDS):raise ValueError('A4_TRACE_SHAPE')
    if not np.isfinite(a).all():raise ValueError('A4_TRACE_NONFINITE')
    d={k:a[:,i] for i,k in enumerate(A4_TRACE_FIELDS)}
    for k in ('valid','done','truncation','fatal','timeout','stabilized','resume','upright','nonfoot'):
        if not np.isin(d[k],[0,1]).all():raise ValueError('A4_TRACE_BOOLEAN_'+k)
    valid=d['valid']>0
    if not np.array_equal(valid,np.arange(len(a))<int(valid.sum())):raise ValueError('A4_TRACE_PREFIX')
    if not np.isin(d['support_side'][valid],[-1,0,1,2]).all():raise ValueError('A4_TRACE_SUPPORT')
    error_norm=np.sqrt(sum(d[k][valid]**2 for k in ('vx_error','vy_error','yaw_error')))
    if not np.allclose(error_norm,d['tracking_norm'][valid],rtol=2e-6,atol=2e-6):raise ValueError('A4_TRACE_TRACKING_IDENTITY')
    for k in ('left_load_bw','right_load_bw','tracking_norm','slip','ctrl_excess','joint_excess'):
        if np.any(d[k][valid]<0):raise ValueError('A4_TRACE_NEGATIVE_'+k)
    onset=np.flatnonzero(valid&(d['stabilized']>0))
    start=(int(onset[0])+1 if len(onset) else None) if mode in ('crouch','kneel') else c['nominal_start_tick']
    command=np.stack([d['command_x'],d['command_y'],d['command_yaw']],axis=1)
    cmd=np.all(np.abs(command-np.asarray(c['command']))<=1e-6,axis=1)
    eligible=valid&cmd&(d['upright']>0)&(d['nonfoot']==0)&(d['fatal']==0)&(d['timeout']==0)
    # Last EpisodeWrapper truncation is not a physical failure, but the
    # window must contain all actual controls. Physical terminal is excluded.
    eligible&=(d['done']==0)|((np.arange(len(a))==len(a)-1)&(d['truncation']>0)&(d['fatal']==0)&(d['timeout']==0))
    streak=sw=last=best=best_sw=0;strict=False
    if start is not None:
        for i in range(start,len(a)):
            if eligible[i] and d['tracking_norm'][i]<=.20 and d['forward_progress'][i]>=.08 and d['support_side'][i]>=0:
                streak+=1
                side=int(d['support_side'][i])
                if side>0:
                    sw+=int(last>0 and last!=side);last=side
                best=max(best,streak);best_sw=max(best_sw,sw)
                strict|=streak>=50 and sw>=2
            else:streak=sw=last=0
    windows=[]
    if start is not None:
        for lo in range(start,len(a)-c['window_ticks']+1,c['window_ticks']):
            hi=lo+c['window_ticks']; sl=slice(lo,hi)
            if not np.all(valid[sl]):break
            loaded=np.stack([d['left_load_bw'][sl],d['right_load_bw'][sl]],axis=1)>c['load_fraction']
            side=d['support_side'][sl].astype(int)
            coverage=float(np.mean(np.any(loaded,axis=1)))
            switches=last=dwell_side=dwell=0
            for j in range(len(side)):
                x=1 if loaded[j,0] and not loaded[j,1] else (2 if loaded[j,1] and not loaded[j,0] else 0)
                if not eligible[lo+j] or side[j]<0:
                    last=dwell_side=dwell=0
                elif x>0 and side[j]==x:
                    dwell=dwell+1 if dwell_side==x else 1;dwell_side=x
                    if dwell>=c['loaded_dwell_ticks']:
                        switches+=int(last>0 and last!=x);last=x
                else:dwell_side=dwell=0
            rmse=[float(np.sqrt(np.mean(d[k][sl]**2))) for k in ('vx_error','vy_error','yaw_error')]
            dx=float(d['world_dx'][sl].sum());forward=float(d['forward_progress'][sl].mean())
            slip=float(d['slip'][sl].mean())
            excess=[float(d[k][sl].max()) for k in ('ctrl_excess','joint_excess')]
            gates=dict(continuous_upright_command=bool(np.all(eligible[sl])),
                linear_tracking=bool(np.all(np.asarray(rmse[:2])<=c['linear_rmse_mps'])),
                yaw_tracking=rmse[2]<=c['yaw_rmse_radps'],travel=dx>=c['minimum_world_dx_m'],
                forward=forward>=c['minimum_mean_forward_mps'],slip=slip<=c['mean_slip_cap_mps'],
                loaded_coverage=coverage>=c['loaded_coverage'],alternation=switches>=c['minimum_loaded_switches'])
            motion=all(gates.values());physical=all(v<=c['physical_excess_tolerance'] for v in excess)
            windows.append(dict(start=lo,end_exclusive=hi,rmse=rmse,world_dx=dx,mean_forward=forward,
                mean_slip=slip,loaded_coverage=coverage,loaded_switches=switches,max_excess=excess,
                gates=gates,functional_motion=motion,zero_excess=physical,
                functional_and_zero_excess=motion and physical))
    primary=windows[:c['primary_windows']]
    resume=valid&(d['resume']>0)
    rewards={k:(float(d[k][resume].mean()) if np.any(resume) else None) for k in
             ('native_reward','legacy_a3_reward','aligned_reward')}
    return dict(start_tick=start,valid_controls=int(valid.sum()),resume_reward_means=rewards,strict_tracking_max=best,
        strict_switches_max=best_sw,strict_motion_witness=bool(strict),
        primary_functional=len(primary)==c['primary_windows'] and all(w['functional_motion'] for w in primary),
        primary_functional_and_zero_excess=len(primary)==c['primary_windows'] and all(w['functional_and_zero_excess'] for w in primary),
        windows=windows)


A5_EVENTS=('functional_handoff','post_handoff_control','post_handoff_fall')


def a5_window_initial(xp):
    i=xp.int32
    return dict(started=xp.asarray(False),finished=xp.asarray(False),accepted=xp.asarray(False),
        tick=xp.asarray(0,i),windows=xp.asarray(0,i),passed=xp.asarray(True),
        good=xp.asarray(True),sums=xp.zeros(6,xp.float32),loaded=xp.asarray(0,i),
        last=xp.asarray(0,i),dwell_side=xp.asarray(0,i),dwell=xp.asarray(0,i),switches=xp.asarray(0,i))


def a5_window_step(xp,old,*,start,valid,terminal,upright,nonfoot,command,
                   errors2,dx,forward,slip,excess,loads_bw,support_side):
    """Fixed first two A4 windows, online. No strict success credit.
    Start event is not itself a walking control. Failed windows cannot retry."""
    i=xp.int32
    collecting=old['started']&~old['finished']
    eligible=(valid&~terminal&upright&~nonfoot&
              xp.all(xp.abs(command-xp.asarray([.2,0.,0.],xp.float32))<=1e-6))
    operands=xp.concatenate((errors2,xp.stack((dx,forward,slip)),excess,loads_bw))
    good=eligible&xp.all(xp.isfinite(operands))&xp.all(excess<=1e-6)&xp.all(excess>=0)&xp.all(loads_bw>=0)
    loaded=loads_bw>.01
    side=xp.where(loaded[0]&~loaded[1],1,xp.where(loaded[1]&~loaded[0],2,0)).astype(i)
    single=eligible&(side>0)&(support_side==side)
    dwell=xp.where(single,xp.where(old['dwell_side']==side,old['dwell']+1,1),0).astype(i)
    confirmed=single&(dwell>=3)
    last=xp.where(eligible&(support_side>=0),xp.where(confirmed,side,old['last']),0).astype(i)
    switches=old['switches']+(confirmed&(old['last']>0)&(side!=old['last'])).astype(i)
    sums=old['sums']+xp.concatenate((errors2,xp.stack((dx,forward,slip))))
    coverage=old['loaded']+xp.any(loaded).astype(i)
    tick=old['tick']+1
    complete=collecting&(tick==100)
    window_ok=(old['good']&good&xp.all(xp.isfinite(sums))&
        xp.all(sums[:3]<=xp.asarray([2.25,2.25,9.],xp.float32))&
        (sums[3]>=.20)&(sums[4]>=10.)&(sums[5]<=15.)&(coverage>=95)&(switches>=2))
    passed=old['passed']&window_ok
    finished=complete&(old['windows']==1)
    pulse=finished&passed
    new=dict(started=old['started']|start,finished=old['finished']|finished,
        accepted=old['accepted']|pulse,tick=xp.where(complete,0,tick).astype(i),
        windows=old['windows']+complete.astype(i),
        passed=xp.where(complete,passed,old['passed']),
        good=xp.where(complete,True,old['good']&good),
        sums=xp.where(complete,xp.zeros_like(sums),sums),loaded=xp.where(complete,0,coverage).astype(i),
        last=xp.where(complete,0,last).astype(i),dwell_side=xp.where(complete|~single,0,side).astype(i),
        dwell=xp.where(complete,0,dwell).astype(i),switches=xp.where(complete,0,switches).astype(i))
    new={k:(v if k=='started' else xp.where(collecting,v,old[k])) for k,v in new.items()}
    return new,pulse

def retry_window_step(xp,old,*,start,valid,terminal,upright,nonfoot,command,
                   errors2,dx,forward,slip,excess,loads_bw,support_side):
    """Fixed first two A4 windows, online. No strict success credit.
    Start event is not itself a walking control. Failed windows cannot retry."""
    i=xp.int32
    collecting=old['started']&~old['finished']
    eligible=(valid&~terminal&upright&~nonfoot&
              xp.all(xp.abs(command-xp.asarray([.2,0.,0.],xp.float32))<=1e-6))
    operands=xp.concatenate((errors2,xp.stack((dx,forward,slip)),excess,loads_bw))
    good=eligible&xp.all(xp.isfinite(operands))&xp.all(excess<=1e-6)&xp.all(excess>=0)&xp.all(loads_bw>=0)
    loaded=loads_bw>.01
    side=xp.where(loaded[0]&~loaded[1],1,xp.where(loaded[1]&~loaded[0],2,0)).astype(i)
    single=eligible&(side>0)&(support_side==side)
    dwell=xp.where(single,xp.where(old['dwell_side']==side,old['dwell']+1,1),0).astype(i)
    confirmed=single&(dwell>=3)
    last=xp.where(eligible&(support_side>=0),xp.where(confirmed,side,old['last']),0).astype(i)
    switches=old['switches']+(confirmed&(old['last']>0)&(side!=old['last'])).astype(i)
    sums=old['sums']+xp.concatenate((errors2,xp.stack((dx,forward,slip))))
    coverage=old['loaded']+xp.any(loaded).astype(i)
    tick=old['tick']+1
    complete=collecting&(tick==100)
    window_ok=(old['good']&good&xp.all(xp.isfinite(sums))&
        xp.all(sums[:3]<=xp.asarray([2.25,2.25,9.],xp.float32))&
        (sums[3]>=.20)&(sums[4]>=10.)&(sums[5]<=15.)&(coverage>=95)&(switches>=2))
    passed=window_ok
    finished=complete&(old['windows']>=1)&old['passed']&window_ok
    pulse=finished
    new=dict(started=old['started']|start,finished=old['finished']|finished,
        accepted=old['accepted']|pulse,tick=xp.where(complete,0,tick).astype(i),
        windows=old['windows']+complete.astype(i),
        passed=xp.where(complete,passed,old['passed']),
        good=xp.where(complete,True,old['good']&good),
        sums=xp.where(complete,xp.zeros_like(sums),sums),loaded=xp.where(complete,0,coverage).astype(i),
        last=xp.where(complete,0,last).astype(i),dwell_side=xp.where(complete|~single,0,side).astype(i),
        dwell=xp.where(complete,0,dwell).astype(i),switches=xp.where(complete,0,switches).astype(i))
    new={k:(v if k=='started' else xp.where(collecting,v,old[k])) for k,v in new.items()}
    return new,pulse


B_EVENTS=('b_kneel_control','b_crouch_control','b_nominal_control','b_kneel_stabilized',
          'b_kneel_handoff','b_joint_excess_control','b_kneel_joint_excess_control',
          'b_kneel_loaded_feet','b_kneel_shin_unloaded')
B_VALUES=('b_joint_excess_rad','b_kneel_height','b_stand_delta','b_joint_penalty')


def b_contract():
    return dict(schema='IARL_V1_B_KNEEL_LEARNING_1',gamma=.98,
        height_weight=.40,foot_weight=.30,unload_weight=.20,up_weight=.10,
        potential_scale=.50,foot_fraction_per_side=.25,transfer_fraction=.50,
        joint_penalty_scale=.04,joint_penalty_reference_rad=.05,
        joint_excess_witness_tolerance=1e-6,physics_unchanged=True,
        extra_stand_shaping='before first stabilization only; no relapse bonus cycling',
        mixed_flat_seed_probability=2/3,kneel_given_seed=.75)


def b_kneel_potential(xp,height,up,feet,shins,bw):
    """Measured load-transfer potential; unloading alone cannot earn credit."""
    f=xp.maximum(feet,0.)/xp.maximum(bw,1e-6)
    sh=xp.maximum(shins,0.)/xp.maximum(bw,1e-6)
    foot=xp.clip(xp.min(f)/.25,0.,1.)
    transfer=xp.clip(xp.sum(f)/.50,0.,1.)*foot
    unload=transfer*(1.-xp.clip(xp.sum(sh)/.50,0.,1.))
    return (.40*xp.clip((height-.20)/.45,0.,1.)+.30*foot+
            .20*unload+.10*xp.clip((up+1.)*.5,0.,1.))


def b_state_potential(xp,w,loads):
    return b_kneel_potential(xp,w['height'],w['up'],
        xp.stack((loads['terrain_left_normal_n'],loads['terrain_right_normal_n'])),
        xp.stack((loads['terrain_left_shin_n'],loads['terrain_right_shin_n'])),
        loads['terrain_bodyweight_n'])


def b_reward_terms(xp,*,active,terminal,pre_potential,post_potential,joint_excess):
    """Signed bounded stand progress, plus actual state excess penalty.
    No pose edits or new hard torque thresholds."""
    delta=xp.where(active,.50*(.98*xp.where(terminal,0.,post_potential)-pre_potential),0.)
    e=xp.maximum(joint_excess,0.)
    penalty=.04*(e/(.05+e))
    return delta,penalty


def b2_contract():
    return dict(schema='IARL_V1_B2_REACHABILITY_1',target_slew_rad_per_control=.10,
        action_ramp_controls=10,anchor_height_m=.55,standing_height_m=.65,
        height_weight=.35,first_foot_weight=.20,bilateral_weight=.20,
        unload_weight=.15,up_weight=.10,progress_scale=.50,gamma=.98,
        joint_penalty='unchanged B',physics_changed=False)


def b2_target(xp,default,anchor,previous,action,joint_range,ctrl_range,height,up,tick):
    """Kneel-local experimental target mapping, not a new physical limit.
    At reset, exactly hold the admitted settled ctrl; then ramp action authority.
    The center approaches the old standing center as measured height rises."""
    lo=xp.maximum(joint_range[:,0],ctrl_range[:,0])
    hi=xp.minimum(joint_range[:,1],ctrl_range[:,1])
    blend=xp.clip((.65-height)/.10,0.,1.)
    center=xp.clip(default+blend*(anchor-default),lo,hi)
    ramp=xp.clip(tick/10.,0.,1.)
    raw=progressive_target(xp,center,action*ramp,joint_range,ctrl_range,height,up,xp.asarray(True))
    target=xp.clip(previous+xp.clip(raw-previous,-.10,.10),lo,hi)
    return xp.where(tick==0,xp.clip(anchor,lo,hi),target)


def b2_wrist_pitch_target(xp,target,anchor,previous,joint_range,ctrl_range):
    """Keep only wrist pitch at nominal +/- .5 rad authority about settled ctrl.
    Preserve other 27 targets exactly, physical limits and existing .10 slew.
    A smaller action envelope is a testable hypothesis, not a state-limit guarantee.
    """
    lo=xp.maximum(joint_range[:,0],ctrl_range[:,0])
    hi=xp.minimum(joint_range[:,1],ctrl_range[:,1])
    desired=xp.clip(target,xp.maximum(lo,anchor-.5),xp.minimum(hi,anchor+.5))
    wrist=xp.clip(previous+xp.clip(desired-previous,-.10,.10),lo,hi)
    ix=xp.arange(29)
    return xp.where(((ix==20)|(ix==27))&(desired!=target),wrist,target)


def b3_bridge_limit_target(xp,target,anchor,previous,qpos,qvel,joint_range,ctrl_range,tick):
    """Bridge-local predictive target braking, not a physical state guarantee.

    Preserve the first settled action and the existing .10 rad slew. Avoid
    driving into narrow joint ranges; when the projected actual position
    approaches an endpoint, prefer an inward PD target. Preserve the R4
    wrist-pitch envelope. A contact impulse can still exceed state limits,
    so the independent native admission gate remains mandatory.
    """
    lo=xp.maximum(joint_range[:,0],ctrl_range[:,0])
    hi=xp.minimum(joint_range[:,1],ctrl_range[:,1])
    # Margin scales with range width; never change compiled model limits.
    margin=xp.minimum(.06,.20*(hi-lo))
    il=lo+margin;iu=hi-margin
    desired=xp.clip(target,il,iu)
    projected=qpos+.04*qvel
    band=xp.minimum(.10,.30*(hi-lo))
    near_lo=xp.clip((lo+band-projected)/xp.maximum(band,1e-6),0.,1.)
    near_hi=xp.clip((projected-hi+band)/xp.maximum(band,1e-6),0.,1.)
    brake=xp.clip(qpos-.04*qvel,il,iu)
    # At an outward boundary, request at least an interior braking target.
    inward_lo=xp.clip(lo+band,il,iu)
    inward_hi=xp.clip(hi-band,il,iu)
    desired=desired+near_lo*xp.maximum(xp.maximum(brake,inward_lo)-desired,0.)
    desired=desired-near_hi*xp.maximum(desired-xp.minimum(brake,inward_hi),0.)
    ix=xp.arange(29);wrist=(ix==20)|(ix==27)
    el=xp.where(wrist,xp.maximum(lo,anchor-.5),lo)
    eu=xp.where(wrist,xp.minimum(hi,anchor+.5),hi)
    desired=xp.clip(desired,el,eu)
    # Slew is a harder contract than interior margin: approach it gradually
    # if the preceding target was closer to the physical endpoint.
    result=xp.clip(previous+xp.clip(desired-previous,-.10,.10),lo,hi)
    return xp.where(tick==0,xp.clip(anchor,lo,hi),result)


def b3_support_transfer_target(xp,default,anchor,previous,action,qpos,qvel,joint_range,ctrl_range,
                               height,up,tick,feet,shins,bw,root_lin,root_ang,*,exploration=False):
    """Bridge-only residual authority about the inverse-static PD preload.

    The nonzero residual remains learnable after the first control. Reduce
    early target excursion and slew when support or root motion is unfavorable.
    Expand toward standing mapping only with height and bilateral foot load.
    No claim of physical state invariance; native gates remain authoritative.
    """
    lo=xp.maximum(joint_range[:,0],ctrl_range[:,0])
    hi=xp.minimum(joint_range[:,1],ctrl_range[:,1])
    f=xp.maximum(feet,0.)/xp.maximum(bw,1e-6)
    k=xp.maximum(shins,0.)/xp.maximum(bw,1e-6)
    support=xp.clip((xp.sum(f)+xp.sum(k))/.75,0.,1.)
    planted=xp.clip(xp.max(f)/.15,0.,1.)
    bilateral=xp.clip(xp.min(f)/.10,0.,1.)
    motion=1./(1.+(xp.linalg.norm(root_lin)/.40)**2+(xp.linalg.norm(root_ang)/1.)**2)
    quality=xp.clip(support*planted*motion,0.,1.)
    progress=xp.clip((height-.55)/.10,0.,1.)*bilateral
    time=xp.clip(tick/50.,0.,1.)
    cap=(.12+.48*time+(.88-.48*time)*progress if exploration else
         .12+.23*time+(.88-.23*time)*progress)
    authority=.04+(cap-.04)*quality
    blend=xp.clip((.65-height)/.10,0.,1.)
    center=xp.clip(default+blend*(anchor-default),lo,hi)
    raw=progressive_target(xp,center,action*xp.clip(tick/10.,0.,1.),
                           joint_range,ctrl_range,height,up,xp.asarray(True))
    desired=xp.clip(anchor+authority*(raw-anchor),lo,hi)
    guarded=b3_bridge_limit_target(xp,desired,anchor,previous,qpos,qvel,
                                  joint_range,ctrl_range,tick)
    slew=.02+.08*(xp.maximum(progress,.5*time) if exploration else progress)*quality
    result=xp.clip(previous+xp.clip(guarded-previous,-slew,slew),lo,hi)
    return xp.where(tick==0,xp.clip(anchor,lo,hi),result)


def b2_kneel_potential(xp,height,up,feet,shins,bw,*,kneel=True):
    f=xp.maximum(feet,0.)/xp.maximum(bw,1e-6)
    sh=xp.maximum(shins,0.)/xp.maximum(bw,1e-6)
    first=xp.clip(xp.max(f)/.25,0.,1.)
    both=xp.clip(xp.min(f)/.25,0.,1.)
    load=xp.clip(xp.sum(f)/.50,0.,1.)
    unloaded=1.-xp.clip(xp.sum(sh)/.50,0.,1.)
    h=xp.clip((height-.20)/.45,0.,1.)
    a=xp.clip((up+1.)*.5,0.,1.)
    # Reuse normalized loads; preserve the Stage B potential and arithmetic
    # on every non-kneel lane, including its existing finite-state witness.
    legacy=.40*h+.30*both+.20*(load*both*unloaded)+.10*a
    changed=.35*h+.20*first+.20*both+.15*(load*first*unloaded)+.10*a
    return xp.where(kneel,changed,legacy)


def b2_state_potential(xp,w,loads,*,kneel=True):
    return b2_kneel_potential(xp,w['height'],w['up'],
        xp.stack((loads['terrain_left_normal_n'],loads['terrain_right_normal_n'])),
        xp.stack((loads['terrain_left_shin_n'],loads['terrain_right_shin_n'])),
        loads['terrain_bodyweight_n'],kneel=kneel)


B3_EVENTS=('b3_bridge_control','b3_bilateral_control','b3_bridge_stabilized','b3_bilateral_stabilized',
           'b3_bridge_handoff','b3_bilateral_handoff')
BCL_OPPORTUNITY_EVENTS=tuple('bcl_'+g+'_'+k for g in ('bridge','kneel') for k in ('before_loss_supported','before_loss_other','after_loss','loss_confirmed','supported_after_loss','first_control'))
BCL_FAILURE_EVENTS=('bcl_bridge_failure_terminal','bcl_kneel_failure_terminal')
BCL_EVENTS=('bcl_original_crouch_control','bcl_deep_crouch_control','bcl_bridge_supported','bcl_kneel_supported','bcl_bridge_loaded','bcl_kneel_loaded','bcl_bridge_unloaded','bcl_kneel_unloaded')+BCL_OPPORTUNITY_EVENTS+BCL_FAILURE_EVENTS+('b2r_asymmetric_control','b2r_near_control','b2r_left_control','b2r_right_control')


def b3_bridge_side(xp,feet,shins,bw):
    """Measured half-kneel: one planted foot and opposite loaded shin."""
    f=feet/xp.maximum(bw,1e-6)
    k=shins/xp.maximum(bw,1e-6)
    left=(f[0]>=.10)&(f[1]<.10)&(k[1]>.01)&(k[0]<=.01)
    right=(f[1]>=.10)&(f[0]<.10)&(k[0]>.01)&(k[1]<=.01)
    return xp.where(left,0,xp.where(right,1,-1))


def b3_kneel_potential(xp,height,up,feet,shins,bw,*,kneel=True,foot_up=None):
    """Support-conditioned progress; preserve exact B2 outside kneel."""
    f=xp.maximum(feet,0.)/xp.maximum(bw,1e-6)
    if foot_up is not None:
        # Only the bridge training call supplies orientation. Contact on a
        # reversed foot must not raise either the load or support potential.
        f=f*xp.clip(foot_up,0.,1.)
    sh=xp.maximum(shins,0.)/xp.maximum(bw,1e-6)
    first=xp.clip(xp.max(f)/.25,0.,1.)
    both=xp.clip(xp.min(f)/.25,0.,1.)
    load=xp.clip(xp.sum(f)/.50,0.,1.)
    unloaded=1.-xp.clip(xp.sum(sh)/.50,0.,1.)
    support=xp.clip((xp.sum(f)+xp.sum(sh))/.50,0.,1.)
    h=xp.clip((height-.20)/.45,0.,1.)
    a=xp.clip((up+1.)*.5,0.,1.)
    changed=.35*h*support+.20*first+.20*both+.15*(load*first*unloaded)+.10*a*support
    return xp.where(kneel,changed,b2_kneel_potential(xp,height,up,feet,shins,bw,kneel=False))


def b3_state_potential(xp,w,loads,*,kneel=True,foot_up=None):
    return b3_kneel_potential(xp,w['height'],w['up'],
        xp.stack((loads['terrain_left_normal_n'],loads['terrain_right_normal_n'])),
        xp.stack((loads['terrain_left_shin_n'],loads['terrain_right_shin_n'])),
        loads['terrain_bodyweight_n'],kneel=kneel,foot_up=foot_up)


B3_CREDIT_CAPS=dict(rise=.10,turn=.05,placement=.10,unloading=.05,shift=.025,clearance=.05,approach=.05,reach=.05)
B3_RETREAT_CAP=.025


def b3_transfer_credit(xp,history,*,active,height,previous_height,up,feet,shins,foot_up,plant,support,
                       shin_gap,shin_radius,shin_speed,com_xy,stance_xy,knee_z,dt,free_xyz,com_first=False):
    """Return separate increments of sustained records, in bodyweight units for loads."""
    initial,start_up,previous,peak,baseline,origin,last_dist=history
    start_xy,start_dist,start_knee,targets,start_error,lateral,start_lat,width=origin
    # Both distances must improve. Sliding the foot under a stationary COM
    # cannot earn approach credit. Positive rate means closing in m/s.
    dist=xp.stack((xp.linalg.norm(com_xy-start_xy),xp.linalg.norm(com_xy-stance_xy)))
    inward=xp.min(last_dist-dist)/dt
    approach=xp.clip((start_dist-xp.max(dist))/xp.maximum(start_dist,.01),0.,1.)
    # Use the same linear speed scale as b3_support_transfer_target.
    approach=xp.where(inward>=0,approach*(.5+.5*xp.clip(inward/.40,0.,1.)),0.)
    free=1-plant
    valid=active&support&(feet[plant]>.01)&(foot_up[plant]>0)&(up>=.70)&(height>=initial)
    oriented=xp.all((feet<=.01)|(foot_up>0))
    # Keep the existing 0.25 BW stance scale for foot rotation and clearance.
    stance=xp.clip(feet[plant]/.25,0.,1.)
    start_foot,start_shin=baseline
    maintained=xp.clip(feet[plant]/xp.maximum(start_foot,.01),0.,1.)
    # A sliding stance foot cannot drag the target toward the other foot.
    # Use the same training reference for the fixed and live distances.
    slip=stance_xy-start_xy
    delta=free_xyz-targets
    live=delta-xp.concatenate((slip,xp.zeros_like(slip[:1])))
    fixed=xp.linalg.norm(delta,axis=1)
    error=xp.min(xp.maximum(fixed,xp.linalg.norm(live,axis=1)))
    gain=xp.maximum(start_error-error,0.)
    # Use the foot half-width as a length scale, not a contact threshold.
    drift=xp.maximum(xp.abs((com_xy-start_xy)@lateral)-start_lat,0.)
    balance=width/(width+drift+xp.linalg.norm(slip)+dt*xp.maximum(-inward,0.))
    approach=approach*maintained*balance
    reach=maintained*balance*xp.clip(gain/xp.maximum(start_error,width),0.,1.)
    progress=xp.maximum(gain,xp.maximum(start_dist-xp.max(dist),0.))
    coordination=balance*xp.clip(progress/width,0.,1.)
    # A rising pelvis alone can rotate the thigh over a stationary knee.
    common_lift=xp.minimum(height-initial,knee_z-start_knee)
    rise=maintained*xp.clip(common_lift/xp.maximum(.65-initial,.01),0.,1.)
    turn=xp.where(feet[free]<=.01,stance*xp.clip(
        (foot_up[free]-start_up)/xp.maximum(1.-start_up,.01),0.,1.),0.)
    # The new foot can accept load while the opposite support pair still
    # includes a shin. Only credit unloading with retained bilateral load.
    placement=xp.where(xp.min(feet)>.01,
        xp.clip(xp.min(feet)/.25,0.,1.)*xp.clip(xp.min(foot_up),0.,1.),0.)
    unloading=xp.where(xp.sum(shins)<=.01,placement,0.)
    # Before the second foot lands, require a measured increase on the
    # original stance foot as well as unloading of the opposite shin.
    shifted=xp.minimum(feet[plant]-start_foot,start_shin-shins[free])
    shift=xp.where(shins[plant]<=.01,xp.clip(shifted/xp.maximum(start_shin,.01),0.,1.),0.)
    # During outward drift pay only actual reach, not three more bonuses
    # for the same small foot displacement.
    steady=(inward>=0)&(xp.max(dist)<=start_dist)
    shift=shift*balance*steady
    rise=rise*coordination*steady
    turn=turn*coordination*steady
    # Require real separation. Limit the speed term to the measured gap,
    # so a fast near-contact transient cannot substitute for lifting.
    gap=xp.maximum(shin_gap,0.)
    lift=gap+xp.clip(shin_speed*dt,-gap,gap)
    clearance=xp.where((xp.sum(shins)<=.01)&(xp.sum(feet)>=.5),
                       stance*xp.clip(lift/shin_radius,0.,1.),0.)
    score=xp.where(valid&oriented&(height>=previous_height),
                   xp.stack((rise,turn,placement,unloading,shift,clearance,approach,reach)),0.).astype(xp.float32)
    # Charge only new sustained records of simultaneous retreat before
    # landing. A moving support foot alone cannot create this cost.
    retreat=xp.maximum(0.,xp.minimum(xp.min(dist)-start_dist,xp.min(fixed)-start_error))
    exposed=active&support&oriented&(feet[plant]>.01)&(feet[free]<=.01)
    # Optional R3 shadow only: a closer free foot must not conceal COM
    # recession accompanied by load moving FROM stance TO the free shin.
    # A transient outward excursion, pure foot slip or unloaded shin
    # without stance loss does not add this term. Same three-row record
    # and absolute .025 cap; default production path is unchanged.
    if com_first:
        wrong_load=xp.clip(xp.minimum(start_foot-feet[plant],shins[free]-start_shin)
                           /xp.maximum(start_foot,.01),0.,1.)
        retreat=xp.maximum(retreat,xp.maximum(xp.min(dist)-start_dist,0.)*wrong_load)
    cost=xp.where(exposed,retreat/(width+retreat),0.)
    score=xp.concatenate((score,xp.asarray([cost],xp.float32)))
    best=xp.maximum(peak,xp.minimum(score,xp.min(previous,axis=0)))
    increments=(best-peak)*xp.asarray((*B3_CREDIT_CAPS.values(),B3_RETREAT_CAP),xp.float32)
    return (initial,start_up,xp.stack((previous[1],score)),best,baseline,origin,dist),(increments[:-1],increments[-1])


def b3_sample_bank_index(jax,xp,k3,k4,*,transfer=False):
    if transfer:
        # 0:4 crouch, 4:8 near, 8:16 asymmetric, 16:20 bridge.
        group=jax.random.randint(k4,(),0,8)
        return 4*xp.minimum(group,4)+jax.random.randint(k3,(),0,4)
    # Cached resets: fixed 1:1:2 stratification of the seeded flat lanes.
    group=xp.minimum(jax.random.randint(k4,(),0,4),2)
    return 4*group+jax.random.randint(k3,(),0,4)


def r4_resume_bonus(xp,mode,*,active,forward,tracking,slip):
    progress=xp.clip(forward/.20,0.,1.)
    track=xp.clip(1.-tracking/.20,0.,1.)
    traction=xp.clip(1.-slip/.15,0.,1.)
    quality={'forward':progress,'tracking':progress*track,'slip':progress*traction,'combined':progress*track*traction,'forward_005':progress,'forward_010':progress,'forward_020':progress}[mode]
    beta={'forward_005':.005,'forward_010':.01,'forward_020':.02}.get(mode,.02)
    return xp.where(active,beta*quality,0.)



# HumanUP Stage II: reference is a joint-space motion, never a simulated reset
# or a policy output. Keep source and target actuation conventions separate.
# Source configuration and URDF enumerate these 23 DOFs in the same order;
# the published pickle does not itself contain DOF-name metadata.
HUMANUP_JOINTS=tuple(f'{side}_{joint}_joint' for side in ('left','right')
    for joint in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'))+(
    'waist_yaw_joint','waist_roll_joint','waist_pitch_joint')+tuple(
        f'{side}_{joint}_joint' for side in ('left','right')
        for joint in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow'))
HUMANUP_METRICS=('humanup_score','humanup_tracking','humanup_regularization','humanup_foot_reward',
    'humanup_joint_error2','humanup_head_error','humanup_head_height','humanup_phase',
    'humanup_stable','humanup_terminal')
HUMANUP_WRISTS=tuple(f'{side}_wrist_{axis}_joint' for side in ('left','right')
    for axis in ('roll','pitch','yaw'))


def humanup_reference_table(payload,mode,target_names,lower,upper):
    """Validate named source reference; interpolate exactly at policy 50 Hz.

    Preserve unclipped source positions for tracking (they are measurements).
    Report limit excess, and provide bounded target coordinates separately.
    Never use these rows as full-state, torque or dynamics evidence.
    """
    import numpy as np
    if payload['schema']!='IARL_HUMANUP_REFERENCE_V1' or tuple(payload['joint_names'])!=HUMANUP_JOINTS:
        raise ValueError('HUMANUP_REFERENCE_SCHEMA')
    if mode not in ('getup','rollover'):
        raise ValueError('HUMANUP_REFERENCE_MODE')
    names=list(target_names)
    if len(names)!=29 or len(set(names))!=29 or set(names)!=set(HUMANUP_JOINTS+HUMANUP_WRISTS):
        raise ValueError('HUMANUP_REFERENCE_TARGET_NAMES')
    ids=np.asarray([names.index(n) for n in HUMANUP_JOINTS],np.int32)
    wrists=np.asarray([names.index(n) for n in HUMANUP_WRISTS],np.int32)
    lower,upper=np.asarray(lower,float),np.asarray(upper,float)
    if lower.shape!=(29,) or upper.shape!=(29,) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or not np.all(lower<upper):
        raise ValueError('HUMANUP_REFERENCE_LIMIT_ABI')
    if np.any(lower[wrists]>0) or np.any(upper[wrists]<0):
        raise ValueError('HUMANUP_REFERENCE_WRIST_ZERO')
    r=payload[mode];n=58 if mode=='getup' else 61
    ticks=400 if mode=='getup' else 200
    q=np.asarray(r['q'],np.float32);head=np.asarray(r['head'],np.float32)
    g=np.asarray(r['gravity'],np.float32) if mode=='rollover' else None
    if q.shape!=(n,23) or head.shape!=(n,1) or not np.isfinite(q).all() or not np.isfinite(head).all():
        raise ValueError('HUMANUP_REFERENCE_SHAPE')
    if g is not None and (g.shape!=(n,3) or not np.isfinite(g).all() or not np.allclose(np.linalg.norm(g,axis=1),1.,atol=1e-5,rtol=0)):
        raise ValueError('HUMANUP_REFERENCE_GRAVITY')
    def interp(x):
        old=np.linspace(0.,1.,n);new=np.linspace(0.,1.,ticks+1)
        return np.stack([np.interp(new,old,x[:,i]) for i in range(x.shape[1])],axis=-1).astype(np.float32)
    qi=interp(q);hi=interp(head)[:,0];gi=None if g is None else interp(g)
    excess=np.maximum(np.maximum(lower[ids]-q,q-upper[ids]),0.)
    target=np.zeros((ticks+1,29),np.float32)
    target[:,ids]=np.clip(qi,lower[ids],upper[ids])
    return dict(q=qi,head=hi,gravity=gi,target=target,ids=ids,wrists=wrists,ticks=ticks,
        max_raw_excess_rad=float(np.max(excess)),raw_excess_samples=int(np.sum(excess>1e-6)))


def humanup_tracking_term(xp,physical_q,table,ids,tick):
    """HumanUP Stage II get-up joint tracking term, source sigma=.2.

    Source indexes by elapsed control count, not the PPO unroll counter.
    Returned term is source unscaled reward component (weight 8); dt
    scaling is applied by the caller when composing the teacher reward.
    """
    i=xp.clip(tick,0,table.shape[0]-1).astype(xp.int32)
    error=xp.sum(xp.square(physical_q[ids]-table[i]))
    score=xp.exp(-error/4.)
    return score,8.*score,error




def humanup_getup_reward(xp,*,q,qd,tau,limits,torque_limits,action,previous_action,
                        base_linear,base_angular,foot_xy,foot_up_xy,table,ids,tick,terminal):
    """Stage II get-up reward terms from the pinned HumanUP source.

    Use actual post-physics target-model joint forces/limits and the 23 source
    DOFs. Fixed curriculum multiplier 1.0 for initial transfer admission;
    no locomotion/resume reward, no external assistance. Deliberately report
    head height separately until the source simulator's frame is reconciled.
    """
    score,track,e2=humanup_tracking_term(xp,q,table,ids,tick)
    q=q[ids];qd=qd[ids];tau=tau[ids];a=action[ids];prev=previous_action[ids]
    lim=limits[ids];mid=xp.mean(lim,axis=1);half=(lim[:,1]-lim[:,0])*.475
    excess=xp.maximum(xp.abs(q-mid)-half,0.)
    tor=xp.maximum(xp.abs(tau)/torque_limits[ids]-.95,0.)
    ank=xp.asarray([4,5,10,11],xp.int32)
    regular=(
        -.1*xp.linalg.norm(base_linear)-.1*xp.sum(xp.square(base_angular))
        -.001*xp.sum(xp.square(qd))-.1*xp.linalg.norm(a-prev)
        -.003*xp.linalg.norm(tau)-5.*xp.sum(excess)-5.*xp.sum(tor)
        -.0001*xp.linalg.norm(xp.abs(tau*qd))-5.*xp.sum(excess[ank])
        -5.*xp.sum(excess[15:])-5.*xp.sum(tor[15:])
        -.01*xp.linalg.norm(tau[ank])-.01*xp.linalg.norm(tau[15:]))
    dist=xp.linalg.norm(foot_xy[0]-foot_xy[1])
    feet=.5*(xp.exp(-100.*xp.abs(xp.clip(dist-.25,-.5,0.)))+
             xp.exp(-100.*xp.abs(xp.clip(dist-1.,0.,1.))))
    foot_term=2.*feet-.5*xp.sum(xp.linalg.norm(foot_up_xy,axis=1))
    # The source scales all nonzero reward weights by policy dt.
    reward=.02*(track+regular+foot_term-50.*terminal.astype(q.dtype))
    return reward,dict(humanup_score=score,humanup_tracking=.02*track,
        humanup_regularization=.02*regular,humanup_foot_reward=.02*foot_term,
        humanup_joint_error2=e2)



# HumanUP-R3 M1: pinned Stage I source contract (held, no native dispatch).
# HumanUP 7516e0f: g1waist_up_config.py, g1waist_up.py, humanoid.py,
# humanoid_config.py, legged_robot.py, running_mean_std.py. Source equations
# are expressed independently below. Do not route Stage II through these.
HUMANUP_M1_PHYSICS_DT=.001
HUMANUP_M1_DECIMATION=20
HUMANUP_M1_CONTROL_DT=.02
HUMANUP_M1_CHATTER_EDGES=8
HUMANUP_M1_DEFAULT=(-.1,0.,0.,.3,-.2,0.)*2+(0.,)*11
HUMANUP_M1_STD=(.3,.3,.3,.4,.2,.2)*2+(.1,)*3+(.2,)*8
HUMANUP_M1_WEIGHTS=dict(base_height_exp=5.,head_height_exp=5.,delta_base_height=1.,
    feet_contact_forces_increase=1.,stand_on_feet=2.5,orientation=-1.,body_up_exp=.25,
    feet_height=2.5,feet_distance=2.,soft_symmetry_body=-1.,soft_symmetry_waist=-1.,
    feet_orientation=-.5,foot_slip=-1.,termination=-500.,dof_error=-.03,
    base_lin_vel=-.1,ang_vel=-.1,dof_vel=-.0001,action_rate=-.1,torques=-.000001,
    dof_pos_limits=-5.,dof_torque_limits=-.1,energy=-.0001,dof_acc=-.0000001)
HUMANUP_M1_REGULARIZED=frozenset(('stand_on_feet','orientation','feet_height','dof_error',
    'dof_vel','dof_pos_limits','dof_torque_limits'))


def humanup_m1_actuator_contract(names,joint_limits,control_limits):
    """One-time host validation. Named source order, no implicit permutation.

    Neutral wrist target and physical target limits are explicit adaptations.
    Native fixed-wrist equivalence, axes, transmissions and contact model
    are separate requirements, not certified by this function.
    """
    import numpy as np
    names=tuple(names)
    if len(names)!=29 or set(names)!=set(HUMANUP_JOINTS+HUMANUP_WRISTS):
        raise ValueError('M1_JOINT_NAMES')
    ids=np.asarray([names.index(k) for k in HUMANUP_JOINTS],np.int32)
    wrists=np.asarray([names.index(k) for k in HUMANUP_WRISTS],np.int32)
    jl=np.asarray(joint_limits);cl=np.asarray(control_limits)
    if jl.shape!=(29,2) or cl.shape!=(29,2) or not np.isfinite(jl).all() or not np.isfinite(cl).all():
        raise ValueError('M1_LIMIT_ABI')
    low=np.maximum(jl[:,0],cl[:,0]);high=np.minimum(jl[:,1],cl[:,1])
    default=np.zeros(29,np.float32);default[ids]=HUMANUP_M1_DEFAULT
    if np.any(low>=high) or np.any(default<low) or np.any(default>high):
        raise ValueError('M1_DEFAULT_OR_LIMIT')
    return dict(ids=ids,wrists=wrists,default=default,low=low,high=high)


def humanup_m1_action(xp,raw,default,ids,low,high):
    """Humanoid.step clips raw +/-10, then P-control multiplies by .5.

    Keep raw for source observation, clipped action for reward and PD.
    Return the pre-bound target and excess to expose the local safety
    adaptation rather than silently equating bounded target with source PD.
    """
    raw=xp.asarray(raw);default=xp.asarray(default);ids=xp.asarray(ids)
    if raw.shape!=(23,) or default.shape!=(29,) or ids.shape!=(23,):
        raise ValueError('M1_ACTION_ABI')
    clipped=xp.clip(raw,-10.,10.)
    projection=(xp.arange(29)[:,None]==ids[None,:]).astype(default.dtype)
    unbounded=default+.5*(projection@clipped)
    target=xp.clip(unbounded,low,high)
    return dict(raw=raw,clipped=clipped,source_target=unbounded,target=target,
                clamp_excess=xp.abs(unbounded-target))


def humanup_m1_pd_torque(xp,target,q,qd,kp,kd,cap):
    """Source P-control substep oracle for 23 active physical joints.
    Feed verified source gains and effort*0.8 caps (or recorded lower local
    safety caps), not the old 29-axis R2/M0 PD. No wrist approximation here.
    """
    if any(x.shape!=(23,) for x in (target,q,qd,kp,kd,cap)):
        raise ValueError('M1_PD_ABI')
    raw=kp*(target-q)-kd*qd
    return xp.clip(raw,-cap,cap),raw


def humanup_m1_chatter_update(xp,previous_tau,tau,previous_qd,qd,cap,run):
    """Consecutive saturated sign changes AND velocity reversals at actual
    substeps. Do not call ordinary saturation or a lone small reversal a fault.
    R1 detects the reproduced numerical limit cycle, not recovery failure.
    """
    alternating=(xp.abs(previous_tau)>=.99*cap)&(xp.abs(tau)>=.99*cap)&(
        previous_tau*tau<0)&(previous_qd*qd<0)
    return xp.where(alternating,run+1,0)


def humanup_m1_pitch(xp,qpos):
    w,x,y,z=qpos[...,3],qpos[...,4],qpos[...,5],qpos[...,6]
    return xp.arcsin(xp.clip(2.*(w*y-z*x),-1.,1.))


def humanup_m1_hold_action(xp,qpos,qvel,reference_action,reference_pitch,pitch_gain,limits):
    """Diagnostic-only sagittal hold through ordinary raw source action.
    Inverse statics provides the bias action. Small ankle target feedback
    from real root pitch/rate stabilizes the standing witness; no external
    force, no state edits, never called by stochastic actor/learner.
    """
    pitch=humanup_m1_pitch(xp,qpos)
    # Positive forward pitch => positive relative ankle target (restoring
    # reaction moment on the body). Bound total extra target to +/- .18 rad.
    correction=xp.clip(pitch_gain*(pitch-reference_pitch)+1.0*qvel[...,4],-.18,.18)
    mask=xp.asarray([1. if i in (4,10) else 0. for i in range(23)],dtype=qpos.dtype)
    raw=reference_action+2.*correction[...,None]*mask
    default=xp.asarray(HUMANUP_M1_DEFAULT,dtype=qpos.dtype)
    return xp.clip(raw,xp.maximum(-10.,2.*(limits[:,0]-default)),
        xp.minimum(10.,2.*(limits[:,1]-default)))


def humanup_m1_observation(xp,*,gyro,quaternion_wxyz,q,qd,default,ids,raw_action,history,tick):
    """Source physical 74 + nominal latent 54 + OLD history 740.

    Caller supplies body-frame gyro and physical (not qpos0-offset) joints.
    Reset history is initially zero; output precedes history update. Keep
    unclipped proprio in the FIFO, exactly as source compute_observations.
    """
    if (gyro.shape!=(3,) or quaternion_wxyz.shape!=(4,) or q.shape!=(29,) or
            qd.shape!=(29,) or default.shape!=(29,) or ids.shape!=(23,) or
            raw_action.shape!=(23,) or history.shape!=(10,74)):
        raise ValueError('M1_OBSERVATION_ABI')
    w,x,y,z=quaternion_wxyz
    roll=xp.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=xp.arcsin(xp.clip(2*(w*y-z*x),-1.,1.))
    proprio=xp.concatenate((.25*gyro,xp.stack((roll,pitch)),(q-default)[ids],
                            .05*qd[ids],raw_action))
    obs=xp.concatenate((proprio,xp.zeros(54,dtype=proprio.dtype),history.reshape(-1)))
    next_history=xp.where(tick<=1,xp.broadcast_to(proprio,(10,74)),
                           xp.concatenate((history[1:],proprio[None,:]),axis=0))
    return xp.clip(obs,-100.,100.),next_history


def humanup_m1_normalize(xp,obs,mean,var):
    """RunningMeanStd.forward (frozen stats), source eps=1e-5, clip +/-5."""
    if obs.shape[-1]!=868 or mean.shape!=(868,) or var.shape!=(868,):
        raise ValueError('M1_NORMALIZER_ABI')
    return xp.clip((obs-mean.astype(obs.dtype))/xp.sqrt(var.astype(obs.dtype)+1e-5),-5.,5.)


def humanup_m1_moments(xp,mean,var,count,batch):
    """Source parallel moments; sample variance uses ddof=1 (torch default).
    Source accumulation fp64; fp32 deployment needs separately measured parity.
    No single-sample training update (source variance is undefined there).
    """
    if batch.ndim!=2 or batch.shape[0]<2 or batch.shape[1]!=868 or mean.shape!=(868,) or var.shape!=(868,):
        raise ValueError('M1_MOMENT_ABI')
    n=batch.shape[0];total=count+n
    delta=xp.mean(batch,axis=0)-mean
    return (mean+delta*n/total,
            (var*count+xp.var(batch,axis=0,ddof=1)*n+delta**2*count*n/total)/total,total)


def humanup_m1_curriculum(xp,scale,termination_heights,control_counter):
    """Global batch schedule, not per-lane or per-update regularization.
    Standing fraction applies only at legitimate episode reset, to fixed
    env indices. Termination heights persist until that lane next ends.
    """
    avg=xp.mean(termination_heights)
    scale=xp.clip(scale*xp.where(avg>.65,1.0001,xp.where(avg<.1,.9999,1.)),.8,2.)
    cycle=(control_counter//24)%50000
    standing=.1+.1*xp.cos(cycle/50000.*(math.pi/2))
    return scale,standing


def humanup_m1_terminal(xp,*,root_height,root_linear,tick,physical_fault):
    """Source checks (empty termination_contact_names) plus local safety.
    Source timeout is >500; existing target EpisodeWrapper ends at 500.
    Never hide physical fault as time-limit truncation at the boundary.
    """
    source_fault=(xp.linalg.norm(root_linear)>2.5)|(root_height<0.)|(root_height>1.2)
    fatal=source_fault|physical_fault
    timeout=(tick>=500)&~fatal
    return dict(source_fault=source_fault,physical_fault=physical_fault,
                fatal=fatal,timeout=timeout,done=fatal|timeout)


def humanup_m1_reward(xp,*,q,qd,last_qd,tau,limits,torque_limits,default,
        action,last_action,base_z,last_base_z,head_z,gravity,base_linear,base_angular,
        feet_xyz,feet_gravity,feet_velocity,feet_force,last_feet_force,regularization,fatal):
    """Stage I on the 23 source DOFs, real body-frame and net force inputs.

    Foot forces are world-frame NET 3-vectors (N), not scalar normal load/BW.
    Caller must reject unmeasured contact, NaN, penetration/interleg/control
    violations; reward alone is not a physical witness. Terminal is fatal,
    not wrapper truncation. No reference, phase, external assistance or
    recovery credit term. All source scales multiply policy dt=.02.
    """
    if (any(v.shape!=(23,) for v in (q,qd,last_qd,tau,torque_limits,default,action,last_action)) or
            limits.shape!=(23,2) or any(v.shape!=(3,) for v in (gravity,base_linear,base_angular)) or
            any(v.shape!=(2,3) for v in (feet_xyz,feet_gravity,feet_velocity,feet_force,last_feet_force))):
        raise ValueError('M1_REWARD_ABI')
    norm=xp.linalg.norm
    dtype=q.dtype
    standing=head_z>1.1
    feet_dist=norm(feet_xyz[0,:2]-feet_xyz[1,:2])
    mid=xp.mean(limits,axis=1);half=.475*(limits[:,1]-limits[:,0])
    left=xp.asarray([0,1,2,3,4,5,15,16,17,18],dtype=xp.int32)
    right=xp.asarray([6,7,8,9,10,11,19,20,21,22],dtype=xp.int32)
    sign=xp.asarray([1,-1,-1,1,1,-1,1,-1,-1,1],dtype=dtype)
    raw=dict(
        base_height_exp=xp.exp(xp.clip(base_z,0.,.728))-1.,
        head_height_exp=xp.exp(xp.clip(head_z,0.,1.3))-1.,
        delta_base_height=xp.asarray(base_z>last_base_z,dtype=dtype),
        feet_contact_forces_increase=xp.asarray(norm(feet_force[:,2])>norm(last_feet_force[:,2]),dtype=dtype),
        stand_on_feet=xp.asarray(xp.all(norm(feet_force,axis=1)>2.)&xp.all(feet_xyz[:,2]<.1),dtype=dtype),
        orientation=xp.sum(gravity[:2]**2),
        body_up_exp=xp.exp(-gravity[2]),
        feet_height=xp.exp(-10.*xp.mean(feet_xyz[:,2])),
        feet_distance=.5*(xp.exp(-100.*xp.abs(xp.clip(feet_dist-.25,-.5,0.)))+
                          xp.exp(-100.*xp.abs(xp.clip(feet_dist-1.,0.,1.)))),
        soft_symmetry_body=xp.where(standing,0.,norm(action[left]*sign-action[right])),
        soft_symmetry_waist=xp.where(standing,0.,norm(action[12:14])),
        feet_orientation=xp.sum(norm(feet_gravity[:,:2],axis=1)),
        foot_slip=xp.sum(xp.where(feet_force[:,2]>5.,xp.sqrt(norm(feet_velocity[:,:2],axis=1)),0.)),
        termination=xp.asarray(fatal,dtype=dtype),
        dof_error=xp.where(standing,xp.sum((q-default)**2),0.),
        base_lin_vel=norm(base_linear),ang_vel=xp.sum(base_angular**2),
        dof_vel=xp.sum(qd**2),action_rate=norm(last_action-action),torques=norm(tau),
        dof_pos_limits=xp.sum(xp.maximum(xp.abs(q-mid)-half,0.)),
        dof_torque_limits=xp.sum(xp.maximum(xp.abs(tau)/torque_limits-.95,0.)),
        energy=norm(xp.abs(tau*qd)),dof_acc=xp.sum(((last_qd-qd)/.02)**2))
    weighted={k:raw[k]*(.02*w)*(regularization if k in HUMANUP_M1_REGULARIZED else 1.)
              for k,w in HUMANUP_M1_WEIGHTS.items()}
    return sum(weighted.values()),raw,weighted


def build_native_environment(root,config,claim,*,recovery=False,evaluation=None,fallen_bank=None,recovery_mode='mixed',progressive=False,expanded=True,phase_commands=False,resume_learning=False,objective_alignment=False,functional_handoff=False,bounded_nominal=False,kneel_learning=False,b2_mapping=False,b2_reward=False,b2_probe_mode=False,b2_wrist_authority=False,b3_support=False,b3_limit_guard=False,b3_transfer_guard=False,b_consolidated=False,b_consolidated_authority=False,b_consolidated_failure=False,redesign_gain=None,redesign_legacy_bank=False,redesign_b1=False,redesign_b2=False,redesign_b2_handoff=False,redesign_a5_retry=False,redesign_a5_dual_probe=False,redesign_r4_reward=None,cp3_pd=None,cp3_transfer=False,transfer_reward=False,humanup_reference=None):
    """Original V1 call chain with isolated, reversible slope task projection.

    Construct only in the new authorized runtime; preserve all historical
    source blobs. This method never grants execution by itself.
    """
    import inspect
    from pathlib import Path
    import jax
    import jax.numpy as jp
    import mujoco
    import m463_coverage_env as legacy
    from mujoco_playground._src.locomotion.g1 import joystick
    from . import env,runtime,hard30 as h
    from .hard30_e2_binding import blob,JOYSTICK_BLOB,extract_method,patch
    from .hard30_admission import source
    root=Path(root)
    h.require(callable(claim) and type(recovery) is bool,'TERRAIN_CONSTRUCTOR')
    old={p:source(root,p,b) for p,b in h.SOURCE_BLOBS.items()}
    raw=Path(inspect.getfile(joystick)).read_text()
    h.require(blob(raw)==JOYSTICK_BLOB,'TERRAIN_JOYSTICK_PIN')
    h.require(recovery_mode in ('mixed','seeded','prone','supine','left','right','upright','fall_exposure','crouch','kneel'),
              'RECOVERY_MODE')
    h.require((not recovery and fallen_bank is None) or (recovery and fallen_bank is not None),
              'TERRAIN_RECOVERY_SEED_BANK')
    h.require(not b2_probe_mode or (recovery and kneel_learning and b2_mapping and not b2_reward
              and recovery_mode=='kneel' and evaluation is not None),'B2_PROBE_ONLY_MODE')
    h.require(not b2_wrist_authority or (recovery and kneel_learning and b2_mapping),'B2_WRIST_SCOPE')
    h.require(not b3_support or (recovery and kneel_learning and b2_mapping and b2_wrist_authority),'B3_SCOPE')
    h.require(not b3_limit_guard or b3_support,'B3_LIMIT_SCOPE')
    h.require(not b3_transfer_guard or (b3_support and b3_limit_guard),'B3_TRANSFER_SCOPE')
    h.require(not (b_consolidated or b_consolidated_authority) or (b3_support and b3_transfer_guard),'B_CONSOLIDATED_SCOPE')
    h.require(not b_consolidated_failure or (b_consolidated and recovery and recovery_mode=='mixed' and evaluation is None),'BCL_FAILURE_TRAIN_SCOPE')
    h.require(not redesign_b1 or (redesign_gain is not None and b_consolidated and kneel_learning),'REDESIGN_B1_SCOPE')
    h.require(not redesign_b2 or redesign_b1,'REDESIGN_B2_SCOPE')
    h.require(not redesign_legacy_bank or (redesign_gain is not None and evaluation is not None),'REDESIGN_LEGACY_EVAL_ONLY')
    h.require(not cp3_transfer or (cp3_pd is not None and b_consolidated and b3_transfer_guard
              and redesign_b2_handoff and not b_consolidated_failure),'CP3_TRANSFER_SCOPE')
    h.require(not transfer_reward or (cp3_transfer and recovery_mode=='mixed' and evaluation is None),
              'CP3_TRANSFER_TRAIN_ONLY')
    humanup=humanup_reference is not None
    h.require(not humanup or (recovery and cp3_pd is not None and redesign_gain==2 and
        recovery_mode=='supine' and progressive and not (kneel_learning or b2_mapping or
        b3_support or functional_handoff or phase_commands or resume_learning or cp3_transfer or
        objective_alignment or redesign_b1 or redesign_b2)), 'HUMANUP_TEACHER_SCOPE')

    if recovery:
        import numpy as np
        qbank,vbank=map(np.asarray,(fallen_bank['qpos'],fallen_bank['qvel']))
        h.require(qbank.ndim==2 and qbank.shape[1]==36 and vbank.shape==(len(qbank),35)
                  and len(qbank)>=4 and qbank.dtype==vbank.dtype==np.float32
                  and np.isfinite(qbank).all() and np.isfinite(vbank).all()
                  and (set(fallen_bank['posture'])=={'prone','supine','left','right'} or
                       humanup and set(fallen_bank['posture'])=={'supine'} or
                       progressive and set(fallen_bank['posture']) in ({'crouch'},{'kneel'},{'crouch','kneel'},{'prone','supine','left','right','crouch'}))
                  and len(fallen_bank['posture'])==len(qbank),'RECOVERY_BANK_SCHEMA')
        postures=list(fallen_bank['posture'])
        handoff_bank=np.asarray(fallen_bank.get('b2_handoff_mask',[False]*len(postures)),bool)
        h.require(handoff_bank.shape==(len(postures),),'B2_HANDOFF_BANK_MASK')
        bridge_sides=np.asarray(fallen_bank.get('bridge_side',[-1]*len(postures)),np.int32)
        h.require(bridge_sides.shape==(len(postures),) and np.all(np.isin(bridge_sides,[-1,0,1]))
                  and all(v<0 or p=='kneel' for v,p in zip(bridge_sides,postures))
                  and (b3_support or np.all(bridge_sides<0)),'B3_BANK_METADATA')
        ctrl_bank=np.asarray(fallen_bank.get('ctrl',qbank[:,7:]))
        h.require(ctrl_bank.shape==(len(qbank),29) and ctrl_bank.dtype==np.float32 and
                  np.isfinite(ctrl_bank).all() and
                  (not any(p in ('crouch','kneel') for p in postures) or 'ctrl' in fallen_bank),'RECOVERY_BANK_CTRL')
        if recovery_mode in ('prone','supine','left','right','crouch','kneel'):
            idx=[i for i,p in enumerate(postures) if p==recovery_mode]
            qbank,vbank=qbank[idx],vbank[idx]
            ctrl_bank=ctrl_bank[idx]
            bridge_sides=bridge_sides[idx]
            handoff_bank=handoff_bank[idx]
            postures=[postures[i] for i in idx]
        crouch_bank=np.asarray([p=='crouch' for p in postures],dtype=bool)
        kneel_bank=np.asarray([p=='kneel' for p in postures],dtype=bool)
        if kneel_learning and recovery_mode=='mixed':
            if cp3_transfer:
                h.require(fallen_bank['reference_model_sha256']==cp3_pd['pd_reference_model_sha256'] and
                          postures==['crouch']*16+['kneel']*4 and
                          np.array_equal(bridge_sides,[-1]*16+[0,1,0,1]) and
                          np.array_equal(handoff_bank,[False]*8+[True]*8+[False]*4),'CP3_TRANSFER_BANK')
            elif cp3_pd is not None:
                h.require(postures==['kneel']*4 and np.array_equal(bridge_sides,[0,1,0,1]),'CP3_TRAIN_BANK')
            elif redesign_b1:
                h.require(postures==['crouch']*(16 if redesign_b2 else 8) and np.all(bridge_sides<0),'REDESIGN_B1_BANK')
            elif b3_support:
                extra=4 if b_consolidated and len(postures)==16 else 0
                h.require(postures==['crouch']*4+['kneel']*8+['crouch']*extra and
                    np.array_equal(bridge_sides,[-1]*8+[0,1,0,1]+[-1]*extra),'B3_MIXED_TRAIN_BANK')
            else:h.require(postures==['crouch']*4+['kneel']*4,'B_MIXED_TRAIN_BANK')
    h.require(evaluation is None or (type(evaluation) is tuple and len(evaluation)==2 and
              evaluation[0] in (0.,math.pi) and evaluation[1] in (.2,.6)),'TERRAIN_EVAL_SCOPE')
    scope=dict(vars(joystick),terrain_height=local_height,terrain_reset=rotate_reset)
    def project(name,edits):
        text=extract_method(raw,'Joystick',name)
        projected=patch(text,edits)
        exec(compile(projected,'<V1 terrain '+name+'>','exec'),scope)
        return scope[name]
    reset_ctrl='  ctrl = self._terrain_seed_ctrl(qpos,seeded,seed_index)\n' if progressive else '  ctrl = qpos[7:]\n'
    reset=project('reset',(('  quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)',
        '  yaw = self._terrain_heading(yaw)\n'
        '  quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)'),
        ('  data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])',
        '  qpos,qvel,seeded,seed_index = self._terrain_seed_pose(qpos,qvel,rng)\n'
        '  qpos,qvel = terrain_reset(jp,self.mjx_model,self._floor_geom_id,qpos,qvel)\n'
        +reset_ctrl+'  data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=ctrl)'),
        ('  cmd = self.sample_command(cmd_rng)',
         '  cmd = self._terrain_seed_command(self.sample_command(cmd_rng),seeded)'),
        ('  metrics = {}','  info["terrain_seeded_start"] = seeded\n'
         '  info["terrain_seed_index"] = seed_index\n  metrics = {}')))
    native_edits=[('  p_fz = p_f[..., -1]',
        '  p_fz = terrain_height(jp,self.mjx_model,self._floor_geom_id,p_f)')]
    if recovery:
        # Keep the pre-fall command across an actual get-up attempt; the
        # source still consumes exactly the original refresh RNG draw.
        native_edits.extend((
            ('  state.info["command"] = jp.where(\n      state.info["step"] > 500,',
             '  state.info["command"] = jp.where(\n      (state.info["step"] > 500) & self._terrain_allow_refresh(state.info),'),
            ('done | (state.info["step"] > 500),',
             'done | ((state.info["step"] > 500) & self._terrain_allow_refresh(state.info)),')))
    if progressive:
        native_edits.append(('  motor_targets = self._default_pose + action * self._config.action_scale',
                             '  motor_targets = self._progressive_target(state,action)'))
    native_step=project('step',tuple(native_edits))
    termination=joystick.Joystick._get_termination
    if recovery:
        termination=project('_get_termination',(('  fall_termination = self.get_gravity(data, "torso")[-1] < 0.0',
                                                  '  fall_termination = jp.asarray(False)'),))
    obs=project('_get_obs',(('  root_height = data.qpos[2]',
        '  root_height = terrain_height(jp,self.mjx_model,self._floor_geom_id,data.qpos[:3])'),))
    feet_phase=project('_reward_feet_phase',(('  foot_z = foot_pos[..., -1]',
        '  foot_z = terrain_height(jp,self.mjx_model,self._floor_geom_id,foot_pos)'),))
    clearance=project('_cost_feet_clearance',(('  foot_z = foot_pos[..., -1]',
        '  foot_z = terrain_height(jp,self.mjx_model,self._floor_geom_id,foot_pos)'),))
    # Preserve the original XY support proxy and vertical body-weight scale,
    # but compare contact normal with the real plane normal, not world Z.
    # This remains a heuristic on slope, not a slope capture theorem.
    text=old['m463_coverage_env.py']
    import ast
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='r11_sample')
    sample='\n'.join(text.splitlines()[node.lineno-1:node.end_lineno])+'\n'
    sample=patch(sample,(('        up=xp.where(fwd,frame[:,0,2],-frame[:,0,2])',
        '        alignment=frame[:,0,:]@terrain_normal(xp,m.geom_quat[floor])\n'
        '        alignment=xp.where(xp.any(m.geom_quat[floor,1:]!=0),alignment,frame[:,0,2])\n'
        '        up=xp.where(fwd,alignment,-alignment)'),))
    ln=dict(vars(legacy),terrain_normal=plane_normal,terrain_native_reset=reset)
    exec(compile(sample,'<V1 terrain R11>','exec'),ln)
    cov=h.method(text,'CoverageJoystick','step')
    cov=patch(cov,(('    # 0 = any, 1 = one foot contact, 2 = both foot contacts.',
        '    disabled = disabled | self._terrain_eval_off | self._terrain_suppress_push(info)\n'
        '    # 0 = any, 1 = one foot contact, 2 = both foot contacts.'),
        ('    after = super().step(state, action)',
                    '    after = self._terrain_native_step(state,action)'),
                   ('def step(', 'def terrain_coverage_step(')))
    exec(compile(cov,'<V1 terrain coverage>','exec'),ln)
    for label,cls,child,call in (
        ('ptr','PTRHeldCoverageJoystick','coverage','super().step(state,action)'),
        ('clear','PTRClearHeldCoverageJoystick','ptr','super().step(state, action)')):
        text_step=patch(h.method(text,cls,'step'),((call,'terrain_'+child+'_step(self,state,action)'),
                       ('def step(', 'def terrain_'+label+'_step(')))
        if label=='ptr':
            # The extracted method runs outside its original class body.
            text_step=patch(text_step,(('arm=self.__ptr_arm,',
                'arm=self._PTRHeldCoverageJoystick__ptr_arm,'),))
        exec(compile(text_step,'<V1 terrain '+label+'>','exec'),ln)
    # Project the reset call chain too: one native init, not two solves.
    for label,cls,child,call in (
        ('coverage','CoverageJoystick','native','super().reset(rng)'),
        ('ptr','PTRHeldCoverageJoystick','coverage','super().reset(rng)'),
        ('clear','PTRClearHeldCoverageJoystick','ptr','super().reset(rng)')):
        text_reset=patch(h.method(text,cls,'reset'),((call,'terrain_'+child+'_reset(self,rng)'),
            ('def reset(', 'def terrain_'+label+'_reset(')))
        exec(compile(text_reset,'<V1 terrain '+label+' reset>','exec'),ln)
    vn=dict(vars(env),r11_sample=ln['r11_sample'],terrain_clear_step=ln['terrain_clear_step'],
            terrain_clear_reset=ln['terrain_clear_reset'])
    v1_reset=patch(h.method(old['research/active_recovery/env.py'],'IARLHeldCoverageJoystick','reset'),
        (('super().reset(rng)','terrain_clear_reset(self,rng)'),
         ('def reset(', 'def terrain_v1_reset(')))
    exec(compile(v1_reset,'<V1 terrain reset>','exec'),vn)
    v1=patch(h.method(old['research/active_recovery/env.py'],'IARLHeldCoverageJoystick','step'),
        (('super().step(state,action)','terrain_clear_step(self,state,action)'),
         ('def step(', 'def terrain_v1_step(')))
    exec(compile(v1,'<V1 terrain reward>','exec'),vn)
    defs=runtime.constructor_definitions(runtime.constructor_source(root))
    init=runtime.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)

    class TerrainJoystick(env.IARLHeldCoverageJoystick):
        def __init__(self):
            self._terrain_eval_off=evaluation is not None
            init(self,arm='ctrl',config=config)
            floor=self._floor_geom_id
            h.require(int(self.mj_model.geom_type[floor])==int(mujoco.mjtGeom.mjGEOM_PLANE)
                and int(self.mj_model.geom_bodyid[floor])==0
                and tuple(self.mj_model.geom_quat[floor])==(1.,0.,0.,0.)
                and tuple(self.mj_model.geom_pos[floor])==(0.,0.,0.)
                and self.action_size==29 and float(self.dt)==.02,
                'TERRAIN_ORIGINAL_MODEL')
            if recovery:
                if cp3_pd is not None:
                    h.require(humanup or (((evaluation==(0.,.2) and (recovery_mode in ('kneel','upright') or (cp3_transfer and recovery_mode=='crouch'))) or
                               (evaluation is None and recovery_mode=='mixed')) and b3_support
                              and not redesign_legacy_bank and not b2_probe_mode),'CP3_BRIDGE_SCOPE')
                model_receipt=configure_recovery_contact(self,redesign_gain=redesign_gain,cp3_pd=cp3_pd)
                if cp3_pd is not None:
                    for key in ('actuator_gainprm','actuator_biasprm','jnt_range','actuator_ctrlrange'):
                        device=np.asarray(getattr(self.mjx_model,key))
                        h.require(np.array_equal(device,getattr(self.mj_model,key).astype(device.dtype)),
                                  'CP3_MJX_'+key)
                if humanup:
                    m=self.mj_model
                    names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,int(j))
                           for j in m.actuator_trnid[:,0]]
                    tab=humanup_reference_table(humanup_reference,'getup',names,
                        m.jnt_range[1:,0],m.jnt_range[1:,1])
                    h.require(np.array_equal(m.actuator_trnid[:,0],np.arange(1,30)) and
                        np.array_equal(m.jnt_qposadr[1:],np.arange(7,36)) and
                        np.all(m.jnt_actfrcrange[1:,1]>0),'HUMANUP_TARGET_ABI')
                    self._humanup_ref=jp.asarray(tab['q'])
                    self._humanup_head=jp.asarray(tab['head'])
                    self._humanup_torque_limits=jp.asarray(m.jnt_actfrcrange[1:,1])
                    self._humanup_ids=jp.asarray(tab['ids'])
                    self._humanup_wrists=jp.asarray(tab['wrists'])
                    self._humanup_foot_body=jp.asarray([m.body(side+'_ankle_roll_link').id
                                                       for side in ('left','right')])
                    self._humanup_head_geom=m.geom('recovery_head').id
                if transfer_reward:
                    self._bridge_knees=jp.asarray([self.mj_model.joint(side+'_knee_joint').id
                                                   for side in ('left','right')])
                    # Same-side asymmetric starts from the pinned mixed training bank.
                    model=self.mj_model
                    ref=mujoco.MjData(model)
                    ids=np.asarray(self._feet_geom_id)
                    offsets=np.empty((2,4,3),np.float32)
                    for i,q in enumerate(qbank[8:16]):
                        side=i//4
                        ref.qpos[:]=q
                        mujoco.mj_kinematics(model,ref)
                        delta=ref.geom_xpos[ids[1-side]]-ref.geom_xpos[ids[side]]
                        axis=ref.geom_xmat[ids[side]].reshape(3,3)[:2,0]
                        x,y=axis/np.linalg.norm(axis)
                        offsets[side,i%4]=(x*delta[0]+y*delta[1],x*delta[1]-y*delta[0],delta[2])
                    h.require(np.isfinite(offsets).all() and np.all(offsets[0,:,1]<0)
                              and np.all(offsets[1,:,1]>0),'CP3_TRAIN_FOOT_OFFSETS')
                    self._bridge_offsets=jp.asarray(offsets)
                bank_match=fallen_bank.get('model_sha256')==model_receipt['model_sha256']
                if cp3_transfer and recovery_mode=='crouch':
                    bank_match=fallen_bank.get('model_sha256')==model_receipt['pd_reference_model_sha256']
                if redesign_legacy_bank:bank_match=bank_match or fallen_bank.get('model_sha256')==model_receipt.get('base_model_sha256')
                h.require(bank_match,
                          'RECOVERY_BANK_MODEL_DRIFT')
            if b2_wrist_authority:
                m=self.mj_model
                h.require(float(config.action_scale)==.5 and all(
                    int(m.actuator_trnid[i,0])==i+1 and int(m.jnt_qposadr[i+1])==i+7 and
                    mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i+1)==name
                    for i,name in ((20,'left_wrist_pitch_joint'),(27,'right_wrist_pitch_joint'))),
                    'B2_WRIST_JOINT_ABI')
        _terrain_native_step=native_step
        _get_obs=obs
        _reward_feet_phase=feet_phase
        _cost_feet_clearance=clearance
        _get_termination=termination

        def _terrain_heading(self,yaw):
            return yaw if evaluation is None else jp.full_like(yaw,evaluation[0])

        def sample_command(self,rng):
            return (super().sample_command(rng) if evaluation is None else
                    jp.asarray([evaluation[1],0.,0.],jp.float32))

        def _terrain_suppress_push(self,info):
            return ~self._terrain_allow_refresh(info) if recovery else jp.asarray(False)

        def _progressive_target(self,state,action):
            if humanup:
                low=jp.maximum(self.mjx_model.jnt_range[1:,0],self.mjx_model.actuator_ctrlrange[:,0])
                high=jp.minimum(self.mjx_model.jnt_range[1:,1],self.mjx_model.actuator_ctrlrange[:,1])
                delta=self.mjx_model.qpos0[7:]-jp.asarray(self.mj_model.qpos0[7:])
                # Brax tanh actions cannot span the source Gaussian target
                # range under the nominal +/-0.5 rad offset. Reuse bounded
                # asymmetric mapping over full physical ranges, teacher only.
                target=progressive_target(jp,self._default_pose,action,self.mjx_model.jnt_range[1:],
                    self.mjx_model.actuator_ctrlrange,jp.asarray(0.),jp.asarray(0.),jp.asarray(True),full_range=True)
                # Do not drive the reference as a controller. The Actor is
                # sole source of active targets; extra wrists target neutral.
                return jp.clip(target.at[self._humanup_wrists].set(delta[self._humanup_wrists]),low,high)
            if not expanded:return self._default_pose+action*self._config.action_scale
            carry=state.info['terrain_recovery']
            w=recovery_witness(jp,self,state,state.info['command'])
            active=carry['seen_fall']&~carry['paid']
            if functional_handoff:active=active&~state.info['terrain_a5_window']['accepted']
            target=progressive_target(jp,self._default_pose,action,self.mjx_model.jnt_range[1:],
                self.mjx_model.actuator_ctrlrange,w['height'],w['up'],active)
            if bounded_nominal:
                nominal=progressive_target(jp,self._default_pose,action,self.mjx_model.jnt_range[1:],
                    self.mjx_model.actuator_ctrlrange,jp.asarray(.65),jp.asarray(.90),jp.asarray(True))
                target=jp.where(active,target,nominal)
            if b2_mapping:
                kneel=state.info['terrain_b_kneel']&active&~carry['stabilized_once']
                if b2_probe_mode:kneel=kneel&state.info['terrain_b2_probe_anchored']
                corrected=b2_target(jp,self._default_pose,state.info['terrain_b2_anchor'],state.data.ctrl,
                    action,self.mjx_model.jnt_range[1:],self.mjx_model.actuator_ctrlrange,
                    w['height'],w['up'],state.info['terrain_recovery_tick'])
                if b2_wrist_authority:
                    corrected=b2_wrist_pitch_target(jp,corrected,state.info['terrain_b2_anchor'],state.data.ctrl,
                        self.mjx_model.jnt_range[1:],self.mjx_model.actuator_ctrlrange)
                if b3_limit_guard:
                    if b3_transfer_guard:
                        m=state.metrics
                        guarded=b3_support_transfer_target(jp,self._default_pose,state.info['terrain_b2_anchor'],
                            state.data.ctrl,action,state.data.qpos[7:],state.data.qvel[6:],
                            self.mjx_model.jnt_range[1:],self.mjx_model.actuator_ctrlrange,
                            w['height'],w['up'],state.info['terrain_recovery_tick'],
                            jp.stack((m['terrain_left_normal_n'],m['terrain_right_normal_n'])),
                            jp.stack((m['terrain_left_shin_n'],m['terrain_right_shin_n'])),
                            m['terrain_bodyweight_n'],state.data.qvel[:3],state.data.qvel[3:6],
                            exploration=b_consolidated_authority)
                    else:
                        guarded=b3_bridge_limit_target(jp,corrected,state.info['terrain_b2_anchor'],
                            state.data.ctrl,state.data.qpos[7:],state.data.qvel[6:],
                            self.mjx_model.jnt_range[1:],self.mjx_model.actuator_ctrlrange,
                            state.info['terrain_recovery_tick'])
                    corrected=jp.where(state.info['terrain_b3_bridge'],guarded,corrected)
                target=jp.where(kneel,corrected,target)
            if redesign_b2_handoff and recovery:
                tick=state.info['terrain_recovery_tick']
                ix=jp.maximum(state.info['terrain_seed_index'],0)
                use=state.info['terrain_seeded_start']&jp.asarray(handoff_bank)[ix]&(tick<12)&active
                lo=jp.maximum(self.mjx_model.jnt_range[1:,0],self.mjx_model.actuator_ctrlrange[:,0])
                hi=jp.minimum(self.mjx_model.jnt_range[1:,1],self.mjx_model.actuator_ctrlrange[:,1])
                # Only B2 reset handoff; gradually introduce Actor target with a bounded slew.
                ramp=jp.minimum(1.,(tick+1)/12.)
                limited=jp.clip(state.data.ctrl+jp.clip(ramp*(target-state.data.ctrl),-.12,.12),lo,hi)
                target=jp.where(use,limited,target)
            return target

        def _terrain_seed_pose(self,qpos,qvel,rng):
            if not recovery:
                return qpos,qvel,jp.asarray(False),jp.asarray(-1,jp.int32)
            k1,k2=jax.random.split(jax.random.fold_in(rng,2601603))
            flat=jp.all(self.mjx_model.geom_quat[self._floor_geom_id,1:]==0)
            seeded=(jax.random.bernoulli(k1,.5)&flat if recovery_mode=='mixed'
                    else jp.asarray(recovery_mode in ('seeded','prone','supine','left','right','crouch','kneel'))&flat)
            if kneel_learning and recovery_mode=='mixed':
                # 75% flat lanes; 2/3 of flat lanes seeded, 3/4 of seeded kneel.
                # Expectations, not exact realized reset counts.
                k3,k4=jax.random.split(k2)
                seeded=jax.random.bernoulli(k1,2/3)&flat
                if cp3_transfer:
                    ix=b3_sample_bank_index(jax,jp,k3,k4,transfer=True)
                elif cp3_pd is not None:
                    ix=jax.random.randint(k3,(),0,4)
                elif redesign_b2:
                    seeded=jax.random.bernoulli(k1,14/15)&flat  # keep 5% flat nominal, 25% slope nominal
                    u=jax.random.uniform(k4)
                    ix=jp.where(u<1/7,jax.random.randint(k3,(),0,4),jp.where(u<.5,4+jax.random.randint(k3,(),0,4),8+jax.random.randint(k3,(),0,8)))
                elif redesign_b1:
                    seeded=jax.random.bernoulli(k1,14/15)&flat
                    group=jax.random.bernoulli(k4,5/7).astype(jp.int32)
                    ix=4*group+jax.random.randint(k3,(),0,4)
                elif b_consolidated:
                    from .stage_b_consolidated import group_draws
                    group=jp.asarray(group_draws(len(qbank)==16),jp.int32)[jax.random.randint(k4,(),0,8)]
                    ix=4*group+jax.random.randint(k3,(),0,4)
                else:
                    ix=(b3_sample_bank_index(jax,jp,k3,k4) if b3_support else
                        jax.random.randint(k3,(),0,4)+4*jax.random.bernoulli(k4,.75).astype(jp.int32))
            else:ix=jax.random.randint(k2,(),0,len(qbank))
            fallen=jp.asarray(qbank)[ix].at[:2].add(qpos[:2])
            # MJX kinematics uses qpos - qpos0. Transport the settled CPU
            # joint angles into the lane's randomized reference coordinates.
            reference_delta=self.mjx_model.qpos0[7:]-jp.asarray(self.mj_model.qpos0[7:],qpos.dtype)
            fallen=fallen.at[7:].add(reference_delta)
            return (jp.where(seeded,fallen,qpos),jp.where(seeded,jp.asarray(vbank)[ix],qvel),seeded,
                    jp.where(seeded,ix,jp.asarray(-1,jp.int32)))

        def _terrain_seed_command(self,command,seeded):
            if humanup:return jp.zeros_like(command)
            desired=jp.asarray([.2,0.,0.],jp.float32)
            return jp.where(seeded,jp.zeros_like(desired) if phase_commands else desired,command)

        def _terrain_seed_ctrl(self,qpos,seeded,index):
            index=jp.maximum(index,0)
            # qpos has already been moved into the randomized lane frame;
            # transport the settled target by the same offset, preserving PD load.
            error=jp.asarray(ctrl_bank)[index]-jp.asarray(qbank)[index,7:]
            crouched=seeded&(jp.asarray(crouch_bank)[index]|jp.asarray(kneel_bank)[index])
            return jp.where(crouched,qpos[7:]+error,qpos[7:])

        def _terrain_allow_refresh(self,info):
            if humanup:return jp.asarray(False)
            carry=info['terrain_recovery']
            completed=info['terrain_a5_window']['accepted'] if functional_handoff else jp.asarray(False)
            return ~carry['seen_fall']|carry['paid']|completed

        def reset(self,rng):
            s=vn['terrain_v1_reset'](self,rng)
            metrics=terrain_metrics(jp,self,s,s.info['command'])
            if recovery:
                w=recovery_witness(jp,self,s,s.info['command'])
                intermediate=s.info['terrain_seeded_start']&jp.asarray(crouch_bank)[jp.maximum(s.info['terrain_seed_index'],0)]
                kneeling=s.info['terrain_seeded_start']&jp.asarray(kneel_bank)[jp.maximum(s.info['terrain_seed_index'],0)]
                carry,events=recovery_transition(jp,recovery_initial(jp),**w,
                    reset=jp.asarray(True),seeded_fallen_reset=s.info['terrain_seeded_start']&~intermediate&~kneeling,
                    curriculum_seed=intermediate,kneel_seed=kneeling)
                seeded_ok=~s.info['terrain_seeded_start']|carry['seeded_fall']|carry['curriculum']
                seeded_ok=seeded_ok&(~s.info['terrain_seeded_start']|~self._get_termination(s.data))
                loads=recovery_contact_loads(jp,self,s.data,kneel=functional_handoff,shin_gap=cp3_transfer)
                if functional_handoff:
                    bw=loads['terrain_bodyweight_n']
                    shin_ok=(loads['terrain_left_shin_n']>.01*bw)&(loads['terrain_right_shin_n']>.01*bw)
                    if b3_support:
                        expected_side=jp.asarray(bridge_sides)[jp.maximum(s.info['terrain_seed_index'],0)]
                        measured_side=b3_bridge_side(jp,
                            jp.stack((loads['terrain_left_normal_n'],loads['terrain_right_normal_n'])),
                            jp.stack((loads['terrain_left_shin_n'],loads['terrain_right_shin_n'])),bw)
                        shin_ok=jp.where(expected_side>=0,measured_side==expected_side,shin_ok)
                    seeded_ok=seeded_ok&(~kneeling|(shin_ok&(loads['terrain_other_ground_n']<=.01*bw)&
                        (loads['terrain_ground_normal_n']>.5*bw)&(loads['terrain_other_ground_active']==0.)))
                seeded_ok=seeded_ok&(~s.info['terrain_seeded_start']|jp.where(intermediate,
                     (loads['terrain_ground_normal_n']>.5*loads['terrain_bodyweight_n'])&
                     (loads['terrain_nonfoot_normal_n']<=.01*loads['terrain_bodyweight_n']),
                     loads['terrain_nonfoot_normal_n']>.01*loads['terrain_bodyweight_n']))
                metrics.update(loads)
                metrics['terrain_valid']*=seeded_ok.astype(jp.float32)*loads['terrain_contact_load_valid']
                s=s.replace(info={**s.info,'terrain_recovery_tick':jp.asarray(0,jp.int32)})
                if phase_commands:
                    desired=jp.where(s.info['terrain_seeded_start'],
                                     jp.asarray([.2,0.,0.],jp.float32),s.info['command'])
                    expected=recovery_phase_command(jp,carry,desired)
                    coherent=jp.all(s.info['command']==expected)&recovery_command_coherent(jp,s.obs,expected)
                    metrics['terrain_valid']*=coherent.astype(jp.float32)
                    s=s.replace(info={**s.info,'terrain_desired_command':desired})
                if resume_learning:
                    s=s.replace(info={**s.info,'terrain_a3_gait':a3_gait_initial(jp)})
                    events.update({k:jp.asarray(0.,jp.float32) for k in A3_GAIT_EVENTS+A3_GAIT_VALUES})
                if objective_alignment:
                    events.update({k:jp.asarray(0.,jp.float32) for k in
                        ('a4_nonfoot','a4_support','a4_tracking','a4_forward','a4_native_reward','a4_legacy_reward',
                         'a4_vx_error','a4_vy_error','a4_yaw_error')})
                if functional_handoff:
                    s=s.replace(info={**s.info,'terrain_a5_window':a5_window_initial(jp)})
                    if redesign_a5_dual_probe:
                        s=s.replace(info={**s.info,'terrain_a5_fixed_shadow':a5_window_initial(jp),'terrain_a5_retry_shadow':a5_window_initial(jp),'terrain_a5_retry_mode':jp.asarray(False)})
                    events.update({k:jp.asarray(0.,jp.float32) for k in A5_EVENTS})
                if kneel_learning:
                    foot_up=None
                    if transfer_reward:
                        foot_up=s.data.geom_xmat[jp.asarray(self._feet_geom_id)].reshape(2,3,3)[:,2,2]
                    phi=(b3_state_potential(jp,w,loads,kneel=kneeling,foot_up=foot_up) if b2_reward and b3_support else
                         b2_state_potential(jp,w,loads,kneel=kneeling) if b2_reward else b_state_potential(jp,w,loads))
                    metrics['terrain_valid']*=jp.isfinite(phi).astype(jp.float32)
                    s=s.replace(info={**s.info,'terrain_b_kneel':kneeling,'terrain_b_potential':phi})
                    if b2_mapping:s=s.replace(info={**s.info,'terrain_b2_anchor':s.data.ctrl})
                    if b2_probe_mode:s=s.replace(info={**s.info,'terrain_b2_probe_anchored':jp.asarray(False)})
                    events.update({k:jp.asarray(0.,jp.float32) for k in B_EVENTS+B_VALUES})
                    if b3_support:
                        bridge=kneeling&(jp.asarray(bridge_sides)[jp.maximum(s.info['terrain_seed_index'],0)]>=0)
                        s=s.replace(info={**s.info,'terrain_b3_bridge':bridge})
                        events.update({k:jp.asarray(0.,jp.float32) for k in B3_EVENTS})
                        if transfer_reward:
                            free=1-jp.maximum(expected_side,0)
                            baseline=jp.stack((
                                jp.stack((loads['terrain_left_normal_n'],loads['terrain_right_normal_n']))[1-free],
                                jp.stack((loads['terrain_left_shin_n'],loads['terrain_right_shin_n']))[free]
                            ))/loads['terrain_bodyweight_n']
                            ids=jp.asarray(self._feet_geom_id)
                            stance=ids[1-free]
                            anchor=s.data.geom_xpos[stance]
                            axis=s.data.geom_xmat[stance].reshape(3,3)[:2,0]
                            x,y=axis/jp.maximum(jp.linalg.norm(axis),1e-6)
                            lateral=jp.stack((-y,x))
                            ref=self._bridge_offsets[1-free]
                            targets=anchor+jp.stack((x*ref[:,0]-y*ref[:,1],y*ref[:,0]+x*ref[:,1],ref[:,2]),axis=1)
                            error=jp.min(jp.linalg.norm(s.data.geom_xpos[ids[free]]-targets,axis=1))
                            rel=s.data.subtree_com[0,:2]-anchor[:2]
                            distance=jp.linalg.norm(rel)
                            origin=(anchor[:2],distance,s.data.xanchor[self._bridge_knees[free],2],
                                    targets,error,lateral,jp.abs(rel@lateral),self.mjx_model.geom_size[stance,1])
                            n_credit=len(B3_CREDIT_CAPS)+1
                            credit=(w['height'],foot_up[free],jp.zeros((2,n_credit),jp.float32),
                                    jp.zeros(n_credit,jp.float32),baseline,origin,jp.stack((distance,distance)))
                            events.update({'b3_'+k+'_bonus':jp.asarray(0.,jp.float32) for k in B3_CREDIT_CAPS})
                            s=s.replace(info={**s.info,'terrain_transfer_credit':credit})
                            events['b3_transfer_bonus']=jp.asarray(0.,jp.float32)
                            events['b3_retreat_cost']=jp.asarray(0.,jp.float32)
                            events['b3_pose']=jp.asarray(0.,jp.float32)
                        if b_consolidated:
                            events.update({k:jp.asarray(0.,jp.float32) for k in BCL_EVENTS})
                            s=s.replace(info={**s.info,'terrain_bcl_loss_streak':jp.asarray(0,jp.int32),'terrain_bcl_loss_seen':jp.asarray(False),'terrain_bcl_stall_streak':jp.asarray(0,jp.int32),'terrain_bcl_stall_bottom':jp.asarray(0.,jp.float32)})
                    metrics['terrain_valid']*=((metrics['terrain_ctrl_excess']<=1e-6)&
                        (metrics['terrain_joint_excess']<=1e-6)).astype(jp.float32) if recovery_mode=='mixed' else 1.
                if humanup:
                    events.update({k:jp.asarray(0.,jp.float32) for k in HUMANUP_METRICS})
                    s=s.replace(info={**s.info,'terrain_humanup_previous_action':jp.zeros((29,),jp.float32)})
                ev=recovery_metrics(jp,events)
                s=s.replace(info={**s.info,'terrain_recovery':carry,
                                  **{k:v for k,v in ev.items()}},
                            metrics={**s.metrics,**ev})
            return s.replace(metrics={**s.metrics,**metrics},
                             info={**s.info,'terrain_valid':metrics['terrain_valid']})

        def step(self,state,action):
            command=state.info['command']
            if recovery:
                # The recovery AutoReset adapter restores all reset history.
                # No lifecycle reinitialization on an ordinary control.
                prior=state.info['terrain_recovery']
                post_functional=state.info['terrain_a5_window']['accepted'] if functional_handoff else jp.asarray(False)
                if phase_commands:
                    desired=state.info['terrain_desired_command']
                    active=prior['seen_fall']&~prior['paid']&~post_functional
                    expected=recovery_phase_command(jp,prior,desired)
                    coherent=recovery_command_coherent(jp,state.obs,command)&((~active)|jp.all(command==expected))
                tick=state.info['terrain_recovery_tick']
                # Fixed matched evaluation perturbation only, not a pose
                # injection. A fall is counted only from measured contact.
                pushed=(tick==50)&(recovery_mode=='fall_exposure')
                v=state.data.qvel.at[1].add(jp.where(pushed,1.0,0.))
                state=state.replace(data=state.data.replace(qvel=v))
                pre=recovery_witness(jp,self,state,command)
            s=vn['terrain_v1_step'](self,state,action)
            metrics=terrain_metrics(jp,self,s,command)
            if recovery:
                metrics.update(recovery_contact_loads(jp,self,s.data,kneel=functional_handoff,shin_gap=cp3_transfer))
                metrics['terrain_valid']*=metrics['terrain_contact_load_valid']
                if phase_commands:metrics['terrain_valid']*=coherent.astype(jp.float32)
                post=recovery_witness(jp,self,s,command)
                carry,events=recovery_transition(jp,prior,**post,reset=jp.asarray(False),
                                                 seeded_fallen_reset=jp.asarray(False))
                if humanup:
                    # Isolated get-up task; no locomotion tracking requirement
                    # or B3 shaping. The teacher timebase crosses unrolls.
                    d=s.data;m=self.mjx_model
                    delta=m.qpos0[7:]-jp.asarray(self.mj_model.qpos0[7:])
                    physical=d.qpos[7:]-delta
                    finite=(metrics['terrain_valid']==1)&post['valid']
                    root_speed=jp.linalg.norm(d.qvel[:3])
                    terminal=(s.done!=0)|~finite|(root_speed>2.5)|(post['height']>1.2)|(post['height']<0.)
                    target_i=jp.minimum(tick+1,self._humanup_ref.shape[0]-1)
                    feet=d.xpos[self._humanup_foot_body,:2]
                    upxy=d.xmat[self._humanup_foot_body].reshape(2,3,3)[:,2,:2]
                    reward,terms=humanup_getup_reward(jp,q=physical,qd=d.qvel[6:],
                        tau=d.qfrc_actuator[6:],limits=m.jnt_range[1:]-delta[:,None],
                        torque_limits=self._humanup_torque_limits,action=action,
                        previous_action=state.info['terrain_humanup_previous_action'],
                        base_linear=self.get_local_linvel(d,'pelvis'),base_angular=self.get_gyro(d,'pelvis'),
                        foot_xy=feet,foot_up_xy=upxy,table=self._humanup_ref,
                        ids=self._humanup_ids,tick=target_i,terminal=terminal)
                    head=local_height(jp,m,self._floor_geom_id,d.geom_xpos[self._humanup_head_geom])
                    herror=jp.abs(head-self._humanup_head[target_i])
                    finite=finite&jp.isfinite(reward)&jp.isfinite(herror)
                    metrics['terrain_valid']*=finite.astype(jp.float32)
                    terminal=terminal|~finite
                    stable=(carry['stable']>=RecoverySpec().stable_ticks)&~terminal
                    events.update(terms,humanup_head_error=herror,humanup_head_height=head,
                        humanup_phase=target_i/400.,humanup_stable=stable,humanup_terminal=terminal,
                        fatal=terminal,fatal_native=(s.done!=0),fatal_witness=~post['valid'],
                        fatal_invalid=~finite,stabilized=stable&~prior['stabilized_once'],
                        upright=(post['height']>=RecoverySpec().upright_height)&
                                (post['up']>=RecoverySpec().upright_up)&~post['nonfoot_ground_contact'],
                        pelvis_height=post['height'],up_alignment=post['up'],
                        target_span=jp.max(jp.abs(d.ctrl-self._default_pose)))
                    carry['stabilized_once']=prior['stabilized_once']|stable
                    ev=recovery_metrics(jp,events)
                    s=s.replace(reward=reward.astype(s.reward.dtype),done=terminal.astype(s.done.dtype),
                        obs={k:v.at[9:12].set(jp.zeros_like(command)) for k,v in s.obs.items()},
                        info={**s.info,'command':jp.zeros_like(command),'terrain_recovery':carry,
                              'terrain_recovery_tick':tick+1,'terrain_humanup_previous_action':action,
                              **ev},metrics={**s.metrics,**ev})
                    return s.replace(metrics={**s.metrics,**metrics},
                        info={**s.info,'terrain_valid':metrics['terrain_valid']})
                if functional_handoff:
                    # Freeze the legacy attempt at handoff, never forge paid.
                    # A4 historical strict evidence remains the comparator.
                    carry={k:jp.where(post_functional,prior[k],v) for k,v in carry.items()}
                    events={k:jp.where(post_functional,jp.zeros_like(v),v) for k,v in events.items()}
                # Finite physical data remains mandatory. Original forbidden
                # inter-limb collision is a terminal failure, not a reset-as-success.
                fatal=events['fatal']|(s.done!=0)|(metrics['terrain_valid']!=1)
                relapsed=(prior['paid']|post_functional)&(post['height']<=RecoverySpec().fall_height)&post['nonfoot_ground_contact']
                terminal=fatal|events['timeout']|relapsed
                eligible=((prior['seen_fall']&~prior['paid'])|events['fall_event'])&~post_functional
                success=events['success']&~terminal
                # Signed progress discourages repeated posture oscillation.
                potential=lambda w:jp.clip(w['height']/.65,0.,1.)+jp.clip(w['up'],0.,1.)
                progress=(.98*progressive_potential(jp,post)-progressive_potential(jp,pre)
                          if progressive else .20*(potential(post)-potential(pre)))
                # Bounded, signed progress through commanded walking.
                resume_potential=lambda ticks:jp.clip(ticks/RecoverySpec().resume_ticks,0.,1.)
                progress+=.10*(resume_potential(carry['tracking'])-resume_potential(prior['tracking']))
                stabilized=(prior['phase']==FALLEN)&(carry['phase']==STABILIZE)&~terminal&~post_functional
                # Pay stabilization at most once, even after relapse.
                first_stabilized=stabilized&~prior['stabilized_once']
                carry['stabilized_once']=prior['stabilized_once']|first_stabilized
                shaping=progress-.002+(.6 if progressive else .10)*first_stabilized.astype(jp.float32)+(1. if progressive else .40)*success.astype(jp.float32)-1.0*events['fall_event'].astype(jp.float32)
                shaping=jp.where(terminal,shaping-.20,shaping)
                native_reward=s.reward
                reward=jp.where(eligible,shaping,native_reward).astype(s.reward.dtype)
                carry['paid']=jp.where(terminal,prior['paid'],carry['paid'])
                events.update(success=success,physical_fall_success=events['physical_fall_success']&success,
                              seeded_getup_success=events['seeded_getup_success']&success,
                              curriculum_success=events['curriculum_success']&success,
                              fatal_native=(s.done!=0),fatal_witness=events['fatal'],
                              fatal_invalid=(metrics['terrain_valid']!=1),
                              fatal_forbidden=(joystick.collision.geoms_colliding(s.data,self._left_foot_geom_id,self._right_foot_geom_id)|
                                  joystick.collision.geoms_colliding(s.data,self._left_foot_geom_id,self._right_shin_geom_id)|
                                  joystick.collision.geoms_colliding(s.data,self._right_foot_geom_id,self._left_shin_geom_id)),
                              pelvis_height=post['height'],up_alignment=post['up'],
                              target_span=jp.max(jp.abs(s.data.ctrl-self._default_pose)),
                              fatal=fatal,stabilized=stabilized,perturbation=pushed,
                              upright=(post['height']>=RecoverySpec().upright_height)&
                                  (post['up']>=RecoverySpec().upright_up)&~post['nonfoot_ground_contact'])
                held=eligible&~terminal
                # A refresh coincident with the initial fall is not allowed
                # to change the command of the new recovery attempt.
                if phase_commands:
                    # Capture pre-fall intent once, not the possibly refreshed
                    # command returned by the legacy step. Success also gets
                    # the desired command before ordinary refresh resumes.
                    next_cmd,next_desired=recovery_next_command(jp,command,s.info['command'],
                        desired,carry,events['fall_event'],held)
                    # Native Joystick constructs obs before refreshing its
                    # command. Synchronize the command slice also on return
                    # to ordinary locomotion, without another noise/RNG draw.
                    next_obs={k:v.at[9:12].set(next_cmd) for k,v in s.obs.items()}
                    next_coherent=recovery_command_coherent(jp,next_obs,next_cmd)
                    protocol_fault=~coherent|~next_coherent
                    events['command_protocol_fault']=protocol_fault
                    metrics['terrain_valid']*=(~protocol_fault).astype(jp.float32)
                    terminal=terminal|protocol_fault
                    events['fatal']=events['fatal']|protocol_fault
                    events['fatal_invalid']=events['fatal_invalid']|protocol_fault
                    for key in ('success','physical_fall_success','seeded_getup_success',
                                'curriculum_success','stabilized'):
                        events[key]=events[key]&~protocol_fault
                    carry['paid']=jp.where(protocol_fault,prior['paid'],carry['paid'])
                    s=s.replace(info={**s.info,'terrain_desired_command':next_desired})
                else:
                    next_cmd=jp.where(held,command,s.info['command'])
                    next_obs={k:v.at[9:12].set(jp.where(held,command,v[9:12])) for k,v in s.obs.items()}
                if resume_learning:
                    gait,gait_metrics,delta,gait_valid=a3_resume_terms(jp,state.info['terrain_a3_gait'],
                        active=events['resume_controls']&~terminal&~events['relapse'],
                        phase_active=events['resume_controls']|(events['timeout']&(prior['phase']==STABILIZE)),
                        support_side=post['support_side'],
                        foot_loads=jp.stack((metrics['terrain_left_normal_n'],metrics['terrain_right_normal_n'])),
                        bodyweight=metrics['terrain_bodyweight_n'],
                        tracking_x2=metrics['terrain_tracking_x2'],tracking_y2=metrics['terrain_tracking_y2'],
                        tracking_yaw2=metrics['terrain_tracking_yaw2'],forward_progress=post['forward_progress'],
                        slip=metrics['terrain_slip'],ctrl_excess=metrics['terrain_ctrl_excess'],
                        strict_ticks=carry['tracking'],previous_ticks=prior['tracking'],
                        strict_switches=carry['switches'],previous_switches=prior['switches'])
                    gait_valid=gait_valid&jp.isfinite(reward+delta)&jp.all(jp.isfinite(action))
                    gait_valid=gait_valid&jp.all(jp.stack(tuple(jp.isfinite(v) for v in metrics.values())))
                    metrics['terrain_valid']*=gait_valid.astype(jp.float32)
                    terminal=terminal|~gait_valid
                    events['fatal']=events['fatal']|~gait_valid
                    events['fatal_invalid']=events['fatal_invalid']|~gait_valid
                    for key in ('success','physical_fall_success','seeded_getup_success','curriculum_success','stabilized'):
                        events[key]=events[key]&gait_valid
                    carry['paid']=jp.where(gait_valid,carry['paid'],prior['paid'])
                    reward=(reward+jp.where(gait_valid,delta,0.)).astype(s.reward.dtype)
                    events.update(gait_metrics)
                    s=s.replace(info={**s.info,'terrain_a3_gait':gait})
                if objective_alignment:
                    legacy_reward=reward
                    # Preserve the actual native locomotion reward during
                    # Resume. No observation, action, or termination change.
                    phase=prior['seen_fall']&~prior['paid']&(prior['phase']==STABILIZE)&~post_functional
                    reward=a4_aligned_reward(jp,legacy_reward,native_reward,phase_active=phase,
                        terminal=terminal,relapse=events['relapse'],success=events['success'],
                        previous_ticks=prior['tracking'],next_ticks=carry['tracking'],
                        previous_switches=prior['switches'],next_switches=carry['switches']).astype(s.reward.dtype)
                    velocity=self.get_local_linvel(s.data,'pelvis')
                    yaw=self.get_gyro(s.data,'pelvis')[2]
                    events.update(a4_nonfoot=post['nonfoot_ground_contact'],a4_support=post['support_side'],
                        a4_tracking=post['tracking_error'],a4_forward=post['forward_progress'],
                        a4_native_reward=native_reward,a4_legacy_reward=legacy_reward,
                        a4_vx_error=velocity[0]-command[0],a4_vy_error=velocity[1]-command[1],
                        a4_yaw_error=yaw-command[2])
                if functional_handoff:
                    bw=metrics['terrain_bodyweight_n']
                    a5kw=dict(start=events['stabilized']&state.info['terrain_seeded_start'],
                        valid=(metrics['terrain_valid']==1)&jp.isfinite(reward),terminal=terminal,
                        upright=events['upright'],nonfoot=post['nonfoot_ground_contact'],command=command,
                        errors2=jp.stack(tuple(metrics[k] for k in ('terrain_tracking_x2','terrain_tracking_y2','terrain_tracking_yaw2'))),
                        dx=s.data.qpos[0]-state.data.qpos[0],forward=post['forward_progress'],slip=metrics['terrain_slip'],
                        excess=jp.stack((metrics['terrain_ctrl_excess'],metrics['terrain_joint_excess'])),
                        loads_bw=jp.stack((metrics['terrain_left_normal_n'],metrics['terrain_right_normal_n']))/bw,
                        support_side=post['support_side'])
                    prior_window=state.info['terrain_a5_window']
                    if redesign_a5_dual_probe:
                        fixed,fp=a5_window_step(jp,state.info['terrain_a5_fixed_shadow'],**a5kw)
                        retry,rp=retry_window_step(jp,state.info['terrain_a5_retry_shadow'],**a5kw)
                        mode=state.info['terrain_a5_retry_mode']
                        window={k:jp.where(mode,retry[k],v) for k,v in fixed.items()}
                        pulse=jp.where(mode,rp,fp)
                        s=s.replace(info={**s.info,'terrain_a5_fixed_shadow':fixed,'terrain_a5_retry_shadow':retry,'terrain_a5_retry_mode':mode})
                    elif redesign_a5_retry and recovery_mode=='mixed':
                        fixed,fp=a5_window_step(jp,prior_window,**a5kw)
                        retry,rp=retry_window_step(jp,prior_window,**a5kw)
                        mode=state.info['terrain_seeded_start']&(state.info['terrain_seed_index']>=8)
                        window={k:jp.where(mode,retry[k],v) for k,v in fixed.items()}
                        pulse=jp.where(mode,rp,fp)
                    else:
                        window,pulse=a5_window_step(jp,prior_window,**a5kw)
                    events.update(functional_handoff=pulse,post_handoff_control=post_functional,
                                  post_handoff_fall=post_functional&relapsed)
                    s=s.replace(info={**s.info,'terrain_a5_window':window})
                if kneel_learning:
                    kneel=state.info['terrain_b_kneel']
                    seeded=state.info['terrain_seeded_start']
                    stand=kneel&~post_functional&~prior['paid']&~prior['stabilized_once']&(prior['phase']==FALLEN)
                    # Last actual post-control potential is cached in info;
                    # the pinned AutoReset restores it with the reset state.
                    # Avoid a second contact-force reduction every control.
                    pp=state.info['terrain_b_potential']
                    foot_up=None
                    if transfer_reward:
                        foot_up=s.data.geom_xmat[jp.asarray(self._feet_geom_id)].reshape(2,3,3)[:,2,2]
                    pn=(b3_state_potential(jp,post,metrics,kneel=kneel,foot_up=foot_up) if b2_reward and b3_support else
                        b2_state_potential(jp,post,metrics,kneel=kneel) if b2_reward else b_state_potential(jp,post,metrics))
                    s=s.replace(info={**s.info,'terrain_b_potential':pn})
                    delta,penalty=b_reward_terms(jp,active=stand,terminal=terminal,
                        pre_potential=pp,post_potential=pn,joint_excess=metrics['terrain_joint_excess'])
                    reward=(reward+delta-penalty).astype(s.reward.dtype)
                    bvalid=jp.isfinite(pp)&jp.isfinite(pn)&jp.isfinite(reward)
                    metrics['terrain_valid']*=bvalid.astype(jp.float32)
                    terminal=terminal|~bvalid
                    events['fatal']=events['fatal']|~bvalid;events['fatal_invalid']=events['fatal_invalid']|~bvalid
                    for key in ('success','physical_fall_success','seeded_getup_success','curriculum_success','stabilized','functional_handoff'):
                        events[key]=events[key]&bvalid
                    carry['paid']=jp.where(bvalid,carry['paid'],prior['paid'])
                    # A nonfinite B transition cannot latch functional completion.
                    s=s.replace(info={**s.info,'terrain_a5_window':{
                        k:jp.where(bvalid,v,state.info['terrain_a5_window'][k])
                        for k,v in s.info['terrain_a5_window'].items()}})
                    excess=metrics['terrain_joint_excess'];bw=metrics['terrain_bodyweight_n']
                    events.update(b_kneel_control=kneel,b_crouch_control=seeded&~kneel,b_nominal_control=~seeded,
                        b_kneel_stabilized=kneel&events['stabilized'],b_kneel_handoff=kneel&events['functional_handoff'],
                        b_joint_excess_control=excess>1e-6,b_kneel_joint_excess_control=kneel&(excess>1e-6),
                        b_kneel_loaded_feet=kneel&(metrics['terrain_left_normal_n']>.01*bw)&(metrics['terrain_right_normal_n']>.01*bw),
                        b_kneel_shin_unloaded=kneel&(metrics['terrain_left_shin_n']+metrics['terrain_right_shin_n']<=.01*bw),
                        b_joint_excess_rad=excess,b_kneel_height=jp.where(kneel,post['height'],0.),
                        b_stand_delta=delta,b_joint_penalty=penalty)
                    if b3_support:
                        bridge=state.info['terrain_b3_bridge']
                        bilateral=kneel&~bridge
                        events.update(b3_bridge_control=bridge,b3_bilateral_control=bilateral,
                            b3_bridge_stabilized=bridge&events['stabilized'],
                            b3_bilateral_stabilized=bilateral&events['stabilized'],
                            b3_bridge_handoff=bridge&events['functional_handoff'],
                            b3_bilateral_handoff=bilateral&events['functional_handoff'])
                        if b_consolidated:
                            deep=seeded&~kneel&(state.info['terrain_seed_index']>=(4 if redesign_b1 or cp3_transfer else 12))&(recovery_mode=='mixed')
                            support=(metrics['terrain_ground_normal_n']>=.5*bw)&(metrics['terrain_other_ground_n']<=.01*bw)&(metrics['terrain_other_ground_active']==0)
                            loaded=(metrics['terrain_left_normal_n']>.01*bw)&(metrics['terrain_right_normal_n']>.01*bw)
                            unloaded=loaded&(metrics['terrain_left_shin_n']+metrics['terrain_right_shin_n']<=.01*bw)
                            events.update(bcl_original_crouch_control=seeded&~kneel&~deep,bcl_deep_crouch_control=deep,
                                bcl_bridge_supported=bridge&support,bcl_kneel_supported=bilateral&support,
                                bcl_bridge_loaded=bridge&loaded,bcl_kneel_loaded=bilateral&loaded,
                                bcl_bridge_unloaded=bridge&unloaded,bcl_kneel_unloaded=bilateral&unloaded)
                            asym=deep&(state.info['terrain_seed_index']>=8)&(redesign_b2 or cp3_transfer)
                            if transfer_reward:
                                plant=jp.asarray(bridge_sides)[jp.maximum(state.info['terrain_seed_index'],0)]
                                clean=stand&bridge&~terminal&(metrics['terrain_valid']==1)&(
                                    metrics['terrain_joint_excess']<=1e-6)&(metrics['terrain_ctrl_excess']<=1e-6)
                                free=1-jp.maximum(plant,0)
                                shin_id=jp.asarray((self._left_shin_geom_id,self._right_shin_geom_id))[free]
                                credit,(parts,cost)=b3_transfer_credit(jp,state.info['terrain_transfer_credit'],
                                    active=clean,height=post['height'],previous_height=pre['height'],
                                    up=post['up'],support=support,
                                    plant=jp.maximum(plant,0),
                                    feet=jp.stack((metrics['terrain_left_normal_n'],metrics['terrain_right_normal_n']))/bw,
                                    shins=jp.stack((metrics['terrain_left_shin_n'],metrics['terrain_right_shin_n']))/bw,
                                    free_xyz=s.data.geom_xpos[jp.asarray(self._feet_geom_id)[free]],
                                    com_xy=s.data.subtree_com[0,:2],
                                    stance_xy=s.data.geom_xpos[jp.asarray(self._feet_geom_id)[1-free],:2],
                                    knee_z=s.data.xanchor[self._bridge_knees[free],2],
                                    dt=jp.where(tick==0,self.dt-self.mjx_model.opt.timestep,self.dt),
                                    shin_speed=jp.stack((metrics['terrain_left_shin_speed'],metrics['terrain_right_shin_speed']))[free],
                                    foot_up=foot_up,shin_radius=self.mjx_model.geom_size[shin_id,0],
                                    shin_gap=jp.stack((metrics['terrain_left_shin_gap'],metrics['terrain_right_shin_gap']))[free])
                                bonus=jp.sum(parts)
                                events.update({'b3_'+k+'_bonus':parts[i] for i,k in enumerate(B3_CREDIT_CAPS)})
                                s=s.replace(info={**s.info,'terrain_transfer_credit':credit})
                                events['b3_transfer_bonus']=bonus
                                events['b3_retreat_cost']=cost
                                events['b3_pose']=jp.where(bridge,state.info['terrain_seed_index']-15,0)
                                reward=(reward+bonus-cost).astype(s.reward.dtype)
                            events.update(b2r_asymmetric_control=asym,b2r_near_control=deep&~asym,b2r_left_control=asym&(state.info['terrain_seed_index']<12),b2r_right_control=asym&(state.info['terrain_seed_index']>=12))
                            from .stage_b_consolidated import opportunity_step, PHASES
                            streak,seen,pulse,phases=opportunity_step(jp,state.info['terrain_bcl_loss_streak'],state.info['terrain_bcl_loss_seen'],kneel,metrics['terrain_valid']==1,post['height'],support)
                            s=s.replace(info={**s.info,'terrain_bcl_loss_streak':streak,'terrain_bcl_loss_seen':seen})
                            for group,mask in (('bridge',bridge),('kneel',bilateral)):
                                events.update({'bcl_'+group+'_'+k:mask&v for k,v in zip(PHASES,phases)})
                                events.update({'bcl_'+group+'_loss_confirmed':mask&pulse,'bcl_'+group+'_supported_after_loss':mask&seen&support,'bcl_'+group+'_first_control':mask&(tick==0)})
                            from .stage_b_consolidated import failure_step
                            # Only unsuccessful seeded kneel/bridge attempts; never cut a
                            # stabilized/paid/handoff state or an original terminal.
                            can_fail=stand&~carry['stabilized_once']&~carry['paid']&~events['functional_handoff']&~events['success']&~terminal
                            n,bottom,cut=failure_step(jp,state.info['terrain_bcl_stall_streak'],state.info['terrain_bcl_stall_bottom'],can_fail,metrics['terrain_valid']==1,post['height'],support)
                            cut=cut&b_consolidated_failure
                            s=s.replace(info={**s.info,'terrain_bcl_stall_streak':n,'terrain_bcl_stall_bottom':bottom})
                            events.update(bcl_bridge_failure_terminal=bridge&cut,bcl_kneel_failure_terminal=bilateral&cut)
                            # Training-MDP terminal; keep this transition's delivered reward
                            # exactly as R3. No fake success, fatal, timeout or invalid flag.
                            terminal=terminal|cut
                if redesign_r4_reward is not None:
                    # No change to command, contact model, lifecycle, terminal or evaluator.
                    active=(state.info['terrain_seeded_start'] & (state.info['terrain_seed_index']>=8) & (events['resume_controls']|post_functional)
                            & events['upright'] & ~terminal & (metrics['terrain_valid']==1)
                            & ~post['nonfoot_ground_contact'] & (metrics['terrain_joint_excess']<=1e-6)
                            & (metrics['terrain_ctrl_excess']<=1e-6)
                            & jp.all(jp.abs(command-jp.asarray([.2,0.,0.],jp.float32))<=1e-6))
                    reward=(reward+r4_resume_bonus(jp,redesign_r4_reward,active=active,
                        forward=post['forward_progress'],tracking=post['tracking_error'],slip=metrics['terrain_slip'])).astype(s.reward.dtype)
                ev=recovery_metrics(jp,events)
                s=s.replace(reward=reward,done=terminal.astype(s.done.dtype),obs=next_obs,
                    info={**s.info,'command':next_cmd,'terrain_recovery':carry,
                          'step':jp.where(terminal,0,s.info['step']),
                          'terrain_recovery_tick':tick+1,**ev},
                    metrics={**s.metrics,**ev})
            return s.replace(metrics={**s.metrics,**metrics},
                             info={**s.info,'terrain_valid':metrics['terrain_valid']})

    return TerrainJoystick()


def terrain_metrics(xp,env,state,command):
    """Actual physical operands, measured before external autoreset."""
    d=state.data;m=env.mjx_model;floor=env._floor_geom_id
    velocity=env.get_local_linvel(d,'pelvis')
    world=env.get_global_linvel(d,'pelvis')
    yaw=env.get_gyro(d,'pelvis')[2]
    tracking=xp.concatenate((velocity[:2],xp.reshape(yaw,(1,))))-command
    co=d.contact;geom=co.geom
    pair=((geom[:,0]==floor)|(geom[:,1]==floor))&xp.all(geom>=0,axis=-1)
    distance=xp.min(xp.where(pair,co.dist,0.))
    contact=xp.stack(tuple(xp.any(pair&((geom[:,0]==foot)|(geom[:,1]==foot))&(co.dist<=co.includemargin))
                            for foot in env._feet_geom_id))
    foot_velocity=d.sensordata[env._foot_linvel_sensor_adr]
    normal=plane_normal(xp,m.geom_quat[floor])
    tangential=foot_velocity-xp.sum(foot_velocity*normal,axis=-1,keepdims=True)*normal
    slip=xp.sum(xp.where(contact,xp.linalg.norm(tangential,axis=-1),0.))
    ctrl_excess=xp.max(xp.where(m.actuator_ctrllimited,
        xp.maximum(xp.maximum(m.actuator_ctrlrange[:,0]-d.ctrl,
                              d.ctrl-m.actuator_ctrlrange[:,1]),0.),0.))
    joint_excess=xp.max(xp.where(m.jnt_limited[1:],
        xp.maximum(xp.maximum(m.jnt_range[1:,0]-d.qpos[7:],
                              d.qpos[7:]-m.jnt_range[1:,1]),0.),0.))
    finite=xp.all(xp.isfinite(d.qpos))&xp.all(xp.isfinite(d.qvel))&xp.all(xp.isfinite(d.ctrl))
    finite=finite&xp.all(xp.isfinite(d.actuator_force))&xp.all(xp.isfinite(tracking))&xp.isfinite(distance)&xp.isfinite(state.reward)
    finite=finite&xp.all(xp.isfinite(state.obs['state']))&xp.all(xp.isfinite(state.obs['privileged_state']))
    return dict(terrain_tracking_x2=tracking[0]**2,terrain_tracking_y2=tracking[1]**2,
                terrain_tracking_yaw2=tracking[2]**2,terrain_world_vx=world[0],
                terrain_height=local_height(xp,m,floor,d.qpos[:3]),
                terrain_slip=slip,terrain_ctrl_excess=ctrl_excess,
                terrain_joint_excess=joint_excess,terrain_min_plane_dist=distance,
                terrain_valid=finite.astype(xp.float32))


def recovery_contact_loads(xp,env,data,*,kneel=False,shin_gap=False):
    """Same pyramidal dim3 normal-load reduction as the pinned R11 reader."""
    c=data.contact;m=env.mjx_model;floor=env._floor_geom_id
    g=xp.asarray(c.geom);adr=xp.asarray(c.efc_address);dim=xp.asarray(c.dim)
    pair=((g[:,0]==floor)|(g[:,1]==floor))&xp.all(g>=0,axis=-1)
    ix=xp.clip(adr,0,data.efc_force.shape[0]-4)
    edges=data.efc_force[ix[:,None]+xp.arange(4)]
    active=pair&(adr>=0)&(adr<=data.efc_force.shape[0]-4)&(dim==3)&(c.dist<=c.includemargin)
    normal=xp.where(active,xp.sum(edges,axis=1),0.)
    foot=xp.zeros(pair.shape,xp.bool_)
    for gid in env._feet_geom_id:foot=foot|((g[:,0]==gid)|(g[:,1]==gid))
    bw=xp.sum(m.body_mass)*xp.abs(m.opt.gravity[2])
    good=xp.all(~active|xp.all(xp.isfinite(edges)&(edges>=0),axis=1))
    good=good&xp.isfinite(bw)&(bw>0)&xp.all(~pair|xp.isfinite(c.dist))
    foot_loads=xp.stack(tuple(xp.sum(xp.where((g[:,0]==gid)|(g[:,1]==gid),normal,0.)) for gid in env._feet_geom_id))
    out=dict(terrain_ground_normal_n=xp.sum(normal),
                terrain_left_normal_n=foot_loads[0],terrain_right_normal_n=foot_loads[1],
                terrain_nonfoot_normal_n=xp.sum(xp.where(foot,0.,normal)),
                terrain_bodyweight_n=bw,terrain_contact_load_valid=good.astype(xp.float32))
    if kneel:
        shin=xp.stack(tuple((g[:,0]==gid)|(g[:,1]==gid) for gid in
                           (env._left_shin_geom_id,env._right_shin_geom_id)))
        other=~foot&~xp.any(shin,axis=0)
        out.update(terrain_left_shin_n=xp.sum(xp.where(shin[0],normal,0.)),
                   terrain_right_shin_n=xp.sum(xp.where(shin[1],normal,0.)),
                   terrain_other_ground_n=xp.sum(xp.where(other,normal,0.)),
                   terrain_other_ground_active=xp.any(pair&(adr>=0)&(c.dist<=c.includemargin)&other).astype(xp.float32))
        if shin_gap:
            # Use geometry from the same forward pass as the contact forces.
            ids=xp.asarray((env._left_shin_geom_id,env._right_shin_geom_id))
            n=plane_normal(xp,m.geom_quat[floor])
            axis=data.geom_xmat[ids].reshape(2,3,3)[:,:,2]
            radius,half=m.geom_size[ids,0],m.geom_size[ids,1]
            gap=(data.geom_xpos[ids]-m.geom_pos[floor])@n-half*xp.abs(axis@n)-radius
            # cvel is a world-frame twist about the root subtree COM.
            # Differentiate the lower capsule endpoint along the floor normal.
            bodies=xp.asarray(m.geom_bodyid)[ids]
            twist=data.cvel[bodies]
            offset=data.geom_xpos[ids]-data.subtree_com[xp.asarray(m.body_rootid)[bodies]]
            center_rate=(twist[:,3:]+xp.cross(twist[:,:3],offset))@n
            axis_rate=xp.cross(twist[:,:3],axis)@n
            rate=center_rate-half*xp.where(axis@n==0,xp.abs(axis_rate),xp.sign(axis@n)*axis_rate)
            good=good&xp.all(xp.isfinite(rate))
            out.update(terrain_left_shin_gap=gap[0],terrain_right_shin_gap=gap[1],
                       terrain_left_shin_speed=rate[0],terrain_right_shin_speed=rate[1])
            out['terrain_contact_load_valid']=(good&xp.all(xp.isfinite(gap))&xp.all(radius>0)).astype(xp.float32)
    return out


def recovery_witness(xp,env,state,command):
    d=state.data;floor=env._floor_geom_id;m=env.mjx_model
    geom=d.contact.geom
    active=((geom[:,0]==floor)|(geom[:,1]==floor))&xp.all(geom>=0,axis=-1)&(d.contact.efc_address>=0)&(d.contact.dist<=d.contact.includemargin)
    foot=xp.stack(tuple(active&((geom[:,0]==g)|(geom[:,1]==g)) for g in env._feet_geom_id))
    nonfoot=xp.any(active&~xp.any(foot,axis=0))
    feet=xp.any(foot,axis=1)
    support_side=xp.where(feet[0],xp.where(feet[1],0,1),xp.where(feet[1],2,-1)).astype(xp.int32)
    velocity=env.get_local_linvel(d,'pelvis')[:2];yaw=env.get_gyro(d,'pelvis')[2]
    tracking=xp.linalg.norm(xp.concatenate((velocity,xp.reshape(yaw,(1,))))-command)
    magnitude=xp.linalg.norm(command[:2])
    direction=xp.sum(velocity*command[:2])/xp.maximum(magnitude,xp.asarray(1e-6,xp.float32))
    # The compiled rotation can drift by one ULP at upright. Measure a
    # cosine from its vertical row; zero or nonfinite rows still fail.
    vertical=d.site_xmat[env._pelvis_imu_site_id][2]
    up=xp.clip(vertical[2]/xp.linalg.norm(vertical),-1.,1.)
    return dict(height=local_height(xp,m,floor,d.qpos[:3]),
                up=up,
                angular_speed=xp.linalg.norm(env.get_gyro(d,'pelvis')),
                tracking_error=tracking,command_norm=magnitude,forward_progress=direction,
                nonfoot_ground_contact=nonfoot,both_feet=xp.all(feet),support_side=support_side,
                valid=xp.all(xp.isfinite(d.qpos))&xp.all(xp.isfinite(d.qvel))&
                    xp.all(xp.isfinite(vertical)))


def recovery_metrics(xp,events):
    defaults=dict(stabilized=False,perturbation=False,upright=False,
                  fatal_native=False,fatal_witness=False,fatal_invalid=False,fatal_forbidden=False,
                  pelvis_height=0.,up_alignment=0.,target_span=0.,command_protocol_fault=False)
    return {'getup_'+k:xp.asarray(v,xp.float32) for k,v in {**defaults,**events}.items()}


def build_fallen_bank(mujoco,model,*,seed=2601630,per_posture=2,model_sha256=None,postures=None,seed_joints=None):
    """Generate real settled fallen poses in CPU MuJoCo, not teleport success.

    Seeded starts are a separate training stratum. They cannot count as
    successful physical falls. Fail if any target posture lacks valid
    naturally settled states. Does not mutate the model or train a policy.
    """
    import numpy as np
    if type(per_posture) is not int or not 1<=per_posture<=8:
        raise ValueError('fallen bank size')
    rng=np.random.default_rng(seed)
    floor=model.geom('floor').id
    site=model.site('imu_in_pelvis').id
    feet=(model.geom('left_foot').id,model.geom('right_foot').id)
    forbidden=(feet,(feet[0],model.geom('right_shin').id),
                    (feet[1],model.geom('left_shin').id))
    if tuple(model.geom_quat[floor])!=(1.,0.,0.,0.):
        raise ValueError('fallen bank initially flat only')
    pose=model.keyframe('knees_bent').qpos.copy()
    if seed_joints is not None:
        q=np.asarray(seed_joints,float)
        if q.shape!=(29,) or not np.isfinite(q).all() or np.any(q<model.jnt_range[1:,0]-1e-6) or np.any(q>model.jnt_range[1:,1]+1e-6):
            raise ValueError('HUMANUP_BANK_REFERENCE')
        pose[7:]=np.clip(q,model.jnt_range[1:,0],model.jnt_range[1:,1])
    if not isinstance(model_sha256,str) or len(model_sha256)!=64:
        raise ValueError('RECOVERY_BANK_MODEL_PIN')
    ground_geoms=np.asarray([b if a==floor else a
        for a,b in zip(model.pair_geom1,model.pair_geom2) if floor in (a,b)])
    if len(ground_geoms)<=2:
        raise ValueError('RECOVERY_BANK_FEET_ONLY_MODEL')
    kinds=model.geom_type[ground_geoms]
    box=kinds==mujoco.mjtGeom.mjGEOM_BOX
    capsule=kinds==mujoco.mjtGeom.mjGEOM_CAPSULE
    if not np.all(box|capsule|(kinds==mujoco.mjtGeom.mjGEOM_SPHERE)):
        raise ValueError('RECOVERY_BANK_GROUND_PRIMITIVE')
    sizes=model.geom_size[ground_geoms]
    results=[];witnesses=[]
    starts=(('prone',np.array([0.,1.,0.])),('supine',np.array([0.,-1.,0.])),
            ('left',np.array([-1.,0.,0.])),('right',np.array([1.,0.,0.])))
    if postures is not None:
        if not postures or len(set(postures))!=len(postures) or not set(postures)<={n for n,_ in starts}:
            raise ValueError('RECOVERY_BANK_POSTURE_SCOPE')
        starts=tuple((n,a) for n,a in starts if n in postures)
    for name,axis in starts:
        # The neutral, high drop rolls onto the back. Start lateral
        # releases near their actual collision surfaces with reachable
        # motor targets that can produce distinct support configurations.
        lateral=name in ('left','right')
        tilt=.35 if lateral else .10
        spread=.5 if lateral else .04
        count=0
        for attempt in range(per_posture*(24 if lateral else 12)):
            d=mujoco.MjData(model)
            q=pose.copy()
            angle=math.pi/2+rng.uniform(-tilt,tilt)
            q[3:7]=np.r_[math.cos(angle/2),axis*math.sin(angle/2)]
            q[:2]=0.;q[2]=.80
            q[7:]=np.clip(q[7:]+rng.uniform(-spread,spread,29),model.jnt_range[1:,0],model.jnt_range[1:,1])
            d.qpos[:]=q;d.qvel[:]=0.
            d.ctrl[:]=np.clip(q[7:],model.actuator_ctrlrange[:,0],model.actuator_ctrlrange[:,1])
            if lateral:
                mujoco.mj_kinematics(model,d)
                z_axis=d.geom_xmat[ground_geoms].reshape(-1,3,3)[:,2,:]
                extent=np.where(box,np.sum(np.abs(z_axis)*sizes,axis=1),
                                sizes[:,0]+np.where(capsule,np.abs(z_axis[:,2])*sizes[:,1],0.))
                clearance=np.min(d.geom_xpos[ground_geoms,2]-extent)
                d.qpos[2]+=.005-clearance
            mujoco.mj_forward(model,d)
            for _ in range(round(1.5/model.opt.timestep)):
                mujoco.mj_step(model,d)
            mujoco.mj_forward(model,d)
            rotation=d.site_xmat[site].reshape(3,3)
            down=rotation[2,:]
            actual=('prone' if down[0]<0 else 'supine') if abs(down[0])>=abs(down[1]) else ('left' if down[1]<0 else 'right')
            loads=[];force=np.zeros(6,np.float64)
            for ci,c in enumerate(d.contact):
                if floor not in (c.geom1,c.geom2):continue
                mujoco.mj_contactForce(model,d,ci,force)
                other=c.geom2 if c.geom1==floor else c.geom1
                loads.append(dict(geom=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,other),
                    nonfoot=other not in feet,dist=float(c.dist),normal_n=float(force[0])))
            nonfoot_n=sum(x['normal_n'] for x in loads if x['nonfoot'])
            total_n=sum(x['normal_n'] for x in loads)
            bw=float(model.body_mass.sum()*abs(model.opt.gravity[2]))
            contact=nonfoot_n>.01*bw and total_n>.5*bw and np.isfinite([nonfoot_n,total_n]).all()
            # The active contact list omits near-touching pairs, including
            # disabled self-pairs. Measure the existing clearance directly.
            forbidden_gap=min(mujoco.mj_geomDistance(model,d,a,b,1.,None) for a,b in forbidden)
            bad_contact=forbidden_gap<=.005
            min_dist=min((float(c.dist) for c in d.contact if floor in (c.geom1,c.geom2)),default=0.)
            accepted=bool(actual==name and contact and not bad_contact and min_dist>=-.08 and
                0.<=d.qpos[2]<=.35 and down[2]<=.50 and np.isfinite(d.qpos).all() and
                np.isfinite(d.qvel).all() and np.linalg.norm(d.qvel[:6])<=1. and
                np.max(np.abs(d.qvel[6:]))<=3.)
            row=dict(posture=name,attempt=attempt,actual=actual,pelvis_z=float(d.qpos[2]),
                     up=float(down[2]),normal_n=total_n,nonfoot_normal_n=nonfoot_n,
                     min_dist=min_dist,forbidden_contact=bool(bad_contact),
                     min_forbidden_gap_m=float(forbidden_gap),
                     root_speed=float(np.linalg.norm(d.qvel[:6])),
                     max_joint_speed=float(np.max(np.abs(d.qvel[6:]))),accepted=accepted)
            print('RECOVERY_BANK_ATTEMPT',seed,row,flush=True)
            if not accepted:continue
            witnesses.append(dict(**row,loads=loads))
            q=d.qpos.copy();q[:2]=0.
            results.append((name,q.astype(np.float32),d.qvel.astype(np.float32)));count+=1
            if count==per_posture:break
        if count!=per_posture:raise RuntimeError('MISSING_PHYSICAL_FALLEN_POSTURE_'+name)
    return dict(posture=[a for a,_,_ in results],qpos=np.stack([q for _,q,_ in results]),
                qvel=np.stack([v for _,_,v in results]),seed=seed,physical_settle=True,
                model_sha256=model_sha256,contact_witnesses=witnesses)


def b3_seed_bounds(np,lo,hi):
    """Interior seed only; do not change compiled physical ranges."""
    lo=np.asarray(lo);hi=np.asarray(hi)
    if lo.shape!=(29,) or hi.shape!=(29,) or not np.all(np.isfinite(lo)&np.isfinite(hi)):
        raise ValueError('B3_SEED_RANGE')
    margin=np.minimum(.12,.25*(hi-lo))
    if np.any(margin<.05):raise ValueError('B3_SEED_INTERIOR')
    return lo+margin,hi-margin


def b3_bridge_order(sides):
    """Exactly two poses per side, in the existing mixed-bank ABI order."""
    a=[i for i,v in enumerate(sides) if v==0]
    b=[i for i,v in enumerate(sides) if v==1]
    if len(sides)!=4 or len(a)!=2 or len(b)!=2:raise ValueError('B3_BRIDGE_BALANCE')
    return [a[0],b[0],a[1],b[1]]


# Diagnostic half-kneel priors: reference geometry, not production limits.
# Use sagittal/lateral pelvis heading, independent of initial world translation.
def b3_natural_bridge_geometry(model,d,feet,shins,plant):
    import numpy as np
    p=plant;f=1-p
    root=int(model.jnt_bodyid[0]);R=d.xmat[root].reshape(3,3)
    heading=R[:2,0];heading=heading/max(np.linalg.norm(heading),1e-12)
    lat=np.array([-heading[1],heading[0]])
    delta=d.geom_xpos[feet[p],:2]-d.geom_xpos[feet[f],:2]
    axis=d.geom_xmat[shins[f]].reshape(3,3)[:,2]
    rear_bottom=d.geom_xpos[feet[f],2]-abs(d.geom_xmat[feet[f]].reshape(3,3)[2])@model.geom_size[feet[f]]
    shin_bottom=d.geom_xpos[shins[f],2]-model.geom_size[shins[f],0]-abs(axis[2])*model.geom_size[shins[f],1]
    return dict(step_m=float(heading@delta),width_m=float((1 if p==0 else -1)*(lat@delta)),
                rear_foot_above_shin_m=float(rear_bottom-shin_bottom),rear_shin_vertical=float(abs(axis[2])))


def b3_natural_bridge_residual(model,d,feet,shins,plant):
    import numpy as np
    g=b3_natural_bridge_geometry(model,d,feet,shins,plant)
    return np.asarray([(g['step_m']-.55)/.12,(g['width_m']-.22)/.08,
        (g['rear_foot_above_shin_m']-.035)/.025,g['rear_shin_vertical']/.15])


def b3_natural_bridge_bounds(np,low,high,plant):
    # Seed bounds only. Both sides use identical magnitude limits.
    low=low.copy();high=high.copy()
    for j in (1,2,7,8):
        low[j]=max(low[j],-.40);high[j]=min(high[j],.40)
    j=6*(1-plant)+3
    low[j]=max(low[j],1.20);high[j]=min(high[j],2.05)
    if np.any(low>=high):raise RuntimeError('B3_NATURAL_BRIDGE_BOUNDS')
    return low,high


def b3_balanced_bridge_seed(mujoco,model,d,q,lo,hi,feet,shins,plant,rng,*,natural=False):
    """Bounded CPU FK fit, not a dynamic equilibrium or admission proof.

    Fit the planted sole and opposite shin to a common support plane and
    place projected COM between them. All variables stay inside the original
    joint/ctrl intersection with an interior seed buffer. Native settling
    still determines acceptance; no state/control modification after it.
    """
    import numpy as np
    from scipy.optimize import least_squares
    low,high=b3_seed_bounds(np,lo,hi)
    if natural:low,high=b3_natural_bridge_bounds(np,low,high,plant)
    q=q.copy();q[7:]=np.clip(q[7:],low,high)
    sides=('left','right')
    names=[s+'_'+j+'_joint' for s in sides for j in
           ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
    names+=['waist_pitch_joint']
    ids=np.asarray([int(model.joint(n).qposadr[0]) for n in names])
    if np.any(ids<7) or len(set(ids.tolist()))!=len(ids):raise ValueError('B3_SEED_JOINT_ABI')
    foot=feet[plant];shin=shins[1-plant]
    for g in feet:
        if int(model.geom_type[g])!=int(mujoco.mjtGeom.mjGEOM_BOX):raise ValueError('B3_FOOT_GEOMETRY')
    for g in shins:
        if int(model.geom_type[g])!=int(mujoco.mjtGeom.mjGEOM_CAPSULE):raise ValueError('B3_SHIN_GEOMETRY')
    # The geometric target is randomized, while the side schedule is balanced.
    fraction=float(rng.uniform(.55,.80))
    flex=float(rng.uniform(.8,1.75));ratio=float(rng.uniform(.40,.65))
    q[ids[6*plant]]=-ratio*flex;q[ids[6*plant+3]]=flex
    q[ids[6*plant+4]]=-(1.-ratio)*flex
    other=1-plant
    q[ids[6*other]]=rng.uniform(-.40,.15)
    q[ids[6*other+3]]=rng.uniform(1.45,2.20)
    q[ids[6*other+4]]=rng.uniform(-.20,.40)
    if natural:
        # Deterministic-seeded lunge family, not wide side split.
        q[ids[6*plant]]=rng.uniform(-1.25,-.95)
        q[ids[6*plant+3]]=rng.uniform(1.45,1.75)
        q[ids[6*plant+4]]=rng.uniform(-.40,-.20)
        q[ids[6*other]]=rng.uniform(-.10,.15)
        q[ids[6*other+3]]=rng.uniform(1.45,1.80)
        q[ids[6*other+4]]=rng.uniform(.10,.35)
        q[ids[[1,2,7,8]]]=0.
    q[7:]=np.clip(q[7:],low,high)
    lb=np.r_[[-.25,-.30],low[ids-7]]
    ub=np.r_[[.25,.30],high[ids-7]]
    x0=np.clip(np.r_[0.,0.,q[ids]],lb,ub)
    def geometry(x):
        d.qpos[:]=q
        roll,pitch=x[:2];cr,sr=np.cos(roll*.5),np.sin(roll*.5)
        cp,sp=np.cos(pitch*.5),np.sin(pitch*.5)
        d.qpos[3:7]=(cr*cp,sr*cp,cr*sp,-sr*sp)
        d.qpos[ids]=x[2:]
        mujoco.mj_kinematics(model,d);mujoco.mj_comPos(model,d)
        def box_bottom(g):
            R=d.geom_xmat[g].reshape(3,3)
            return float(d.geom_xpos[g,2]-np.abs(R[2])@model.geom_size[g])
        def capsule_bottom(g):
            R=d.geom_xmat[g].reshape(3,3)
            return float(d.geom_xpos[g,2]-model.geom_size[g,0]-abs(R[2,2])*model.geom_size[g,1])
        fl=box_bottom(foot);sl=capsule_bottom(shin)
        foot_R=d.geom_xmat[foot].reshape(3,3)
        foot_xy=d.geom_xpos[foot,:2]-foot_R[:2,2]*model.geom_size[foot,2]
        axis=d.geom_xmat[shin].reshape(3,3)[:,2]
        # Smooth endpoint selection near a horizontal capsule.
        shin_xy=d.geom_xpos[shin,:2]-axis[:2]*model.geom_size[shin,1]*np.tanh(axis[2]/.08)
        support=fraction*foot_xy+(1.-fraction)*shin_xy
        com=d.subtree_com[0,:2]-support
        unwanted=np.array([box_bottom(feet[1-plant]),capsule_bottom(shins[plant])])-min(fl,sl)
        height=float(d.qpos[2]+.002-min(fl,sl))
        return fl,sl,foot_R[:,2],com,unwanted,height
    def residual(x):
        fl,sl,normal,com,unwanted,height=geometry(x)
        # SI-scaled soft geometric objectives, not new physical pass gates.
        residual=np.r_[(fl-sl)/.015,normal[:2]/.10,max(0.,.95-normal[2])/.10,
                     com/.025,np.maximum(.015-unwanted,0.)/.015,
                     max(0.,.32-height)/.04,max(0.,height-.52)/.04,
                     .08*(x-x0)]
        if natural:residual=np.r_[residual,b3_natural_bridge_residual(model,d,feet,shins,plant)]
        return residual
    fit=least_squares(residual,x0,bounds=(lb,ub),max_nfev=32,
                      ftol=1e-5,xtol=1e-5,gtol=1e-5)
    fl,sl,normal,com,unwanted,height=geometry(fit.x)
    if not np.isfinite(d.qpos).all() or not np.isfinite(fit.fun).all():
        raise RuntimeError('B3_SEED_NONFINITE')
    return dict(fk_cost=float(fit.cost),fk_nfev=int(fit.nfev),fk_support_height_delta_m=float(fl-sl),
                fk_com_error_m=float(np.linalg.norm(com)),fk_foot_up=float(normal[2]),
                fk_unwanted_clearance_m=unwanted.tolist(),fk_estimated_pelvis_z=height,
                initial_margin_rad=float(min(np.min(d.qpos[7:]-lo),np.min(hi-d.qpos[7:]))))


def b3_static_target(np,tau,gear,gain,bias,length,velocity,lo,hi):
    """Invert the pinned affine joint actuator, with interior control bounds.

    No force is applied directly. Saturation is accounted for separately by
    native mj_fwdActuation, not assumed absent from the analytical target.
    """
    tau,gear,gain,length,velocity,lo,hi=map(np.asarray,(tau,gear,gain,length,velocity,lo,hi))
    bias=np.asarray(bias)
    if (any(v.shape!=(29,) for v in (tau,gear,gain,length,velocity,lo,hi)) or
        bias.shape!=(29,3) or not all(np.isfinite(v).all() for v in
            (tau,gear,gain,bias,length,velocity,lo,hi)) or
        np.any(np.abs(gear)<1e-12) or np.any(gain<=0) or np.any(hi-lo<=.12)):
        raise ValueError('B3_STATIC_ACTUATOR_OPERANDS')
    raw=(tau/gear-bias[:,0]-bias[:,1]*length-bias[:,2]*velocity)/gain
    return np.clip(raw,lo+.06,hi-.06)


def b3_static_actuator_abi(mujoco,model):
    import numpy as np
    if not (model.nu==29 and model.nq==36 and model.nv==35 and model.na==0 and
        np.array_equal(model.jnt_qposadr[1:],np.arange(7,36)) and
        np.array_equal(model.jnt_dofadr[1:],np.arange(6,35)) and
        np.array_equal(model.actuator_trnid[:,0],np.arange(1,30)) and
        np.all(model.actuator_trntype==int(mujoco.mjtTrn.mjTRN_JOINT)) and
        np.all(model.actuator_dyntype==int(mujoco.mjtDyn.mjDYN_NONE)) and
        np.all(model.actuator_gaintype==int(mujoco.mjtGain.mjGAIN_FIXED)) and
        np.all(model.actuator_biastype==int(mujoco.mjtBias.mjBIAS_AFFINE)) and
        np.all(model.actuator_gear[:,1:]==0)):
        raise RuntimeError('B3_STATIC_ACTUATOR_ABI')
    return (model.actuator_gear[:,0].copy(),model.actuator_gainprm[:,0].copy(),
            model.actuator_biasprm[:,:3].copy())


def b3_static_bridge_seed(mujoco,model,d,lo,hi,feet,shins,plant,actuator,*,height_target=None,height_sigma=.006,height_weight=1.5,load_target=None,foot_delta_target=None,com_target=None,natural=False):
    """Fit a contact-aware approximate static equilibrium at the FK seed.

    Inverse dynamics requests zero acceleration; unactuated root wrench and
    unrealizable joint torques are residuals, never externally applied.
    Only seed pose/PD target change before native settling. Contact topology
    and solver regularization can make this fit imperfect; no PASS is inferred.
    """
    import numpy as np
    from scipy.optimize import least_squares
    gear,gain,bias=actuator
    low,high=b3_seed_bounds(np,lo,hi)
    if natural:
        if plant not in (0,1):raise ValueError("B3_NATURAL_BRIDGE_SIDE")
        low,high=b3_natural_bridge_bounds(np,low,high,plant)
    q0=d.qpos.copy()
    # Start near the actual contact plane, not above it. Bounded seed-only
    # displacement; the unchanged forward settle determines admissibility.
    q0[2]-=.003
    ids=np.r_[np.arange(7,19),21]
    if any(int(model.jnt_qposadr[i])!=i+6 for i in range(1,30)):
        raise RuntimeError('B3_STATIC_JOINT_ABI')
    n=len(ids)
    lower=np.r_[q0[2]-.025,[-.12,-.12],np.maximum(low[ids-7],q0[ids]-.18)]
    upper=np.r_[q0[2]+.020,[.12,.12],np.minimum(high[ids-7],q0[ids]+.18)]
    if np.any(lower>=upper):
        raise RuntimeError('B3_STATIC_SEED_BOUNDS')
    if height_target is not None:
        if plant is not None or not (.40<=height_target<=.66 and height_sigma>0 and height_weight>0):raise ValueError('R3_HEIGHT_SCOPE')
        lower[0]=max(lower[0],height_target-.010)
        upper[0]=min(upper[0],height_target+.010)
        if lower[0]>=upper[0]:raise RuntimeError('R3_HEIGHT_BOUNDS')
    x0=np.clip(np.r_[q0[2],0.,0.,q0[ids]],lower,upper)
    bw=float(model.body_mass.sum()*abs(model.opt.gravity[2]))
    foot,shin=feet if plant is None else (feet[plant],shins[1-plant])
    floor=model.geom('floor').id
    root=int(model.jnt_bodyid[0])
    if load_target is not None:
        if plant is not None or height_target is None:raise ValueError('B2_STATIC_SCOPE')
        load_target=np.asarray(load_target,float);foot_delta_target=np.asarray(foot_delta_target,float);com_target=np.asarray(com_target,float)
        if load_target.shape!=(2,) or foot_delta_target.shape!=(2,) or com_target.shape!=(2,):raise ValueError('B2_STATIC_TARGET')
    calls=0
    def evaluate(x):
        nonlocal calls
        calls+=1
        d.qpos[:]=q0;d.qpos[2]=x[0];d.qpos[ids]=x[3:]
        # Compose a small roll/pitch correction with the FK seed quaternion.
        cr,sr=np.cos(x[1]*.5),np.sin(x[1]*.5)
        cp,sp=np.cos(x[2]*.5),np.sin(x[2]*.5)
        dq=np.array([cr*cp,sr*cp,cr*sp,-sr*sp])
        mujoco.mju_mulQuat(d.qpos[3:7],q0[3:7],dq)
        d.qvel[:]=0.;d.qacc[:]=0.;d.qacc_warmstart[:]=0.
        d.ctrl[:]=d.qpos[7:]
        mujoco.mj_inverse(model,d)
        required=d.qfrc_inverse.copy()
        loads=np.zeros(3)
        for i,c in enumerate(d.contact):
            if floor not in (c.geom1,c.geom2) or c.efc_address<0:continue
            g=c.geom2 if c.geom1==floor else c.geom1
            force=np.zeros(6);mujoco.mj_contactForce(model,d,i,force)
            loads[0 if g==foot else 1 if g==shin else 2]+=max(0.,float(force[0]))
        d.ctrl[:]=b3_static_target(np,required[6:],gear,gain,bias,d.actuator_length,
                                  d.actuator_velocity,lo,hi)
        mujoco.mj_fwdActuation(model,d)
        actual=d.qfrc_actuator.copy()
        residual=required-actual
        normal=d.geom_xmat[foot].reshape(3,3)[:,2]
        if plant is None:
            peer=d.geom_xmat[shin].reshape(3,3)[:,2]
            r=np.r_[4.*residual[:3]/bw,4.*residual[3:6]/(.25*bw),residual[6:]/10.,2.*(loads[:2]/bw-(np.array([.5,.5]) if load_target is None else load_target)),4.*loads[2]/bw,normal[:2]/.15,peer[:2]/.15,max(0.,.95-normal[2])/.1,max(0.,.95-peer[2])/.1,.10*(x-x0)/np.r_[.025,.12,.12,np.full(n,.18)]]
        else:r=np.r_[4.*residual[:3]/bw,4.*residual[3:6]/(.25*bw),
                residual[6:]/10.,2.*(loads[:2]/bw-np.array([.65,.35])),
                4.*loads[2]/bw,normal[:2]/.15,max(0.,.95-normal[2])/.1,
                max(0.,.32-x[0])/.04,max(0.,x[0]-.52)/.04,
                .10*(x-x0)/np.r_[.025,.12,.12,np.full(n,.18)]]
        if natural:r=np.r_[r,b3_natural_bridge_residual(model,d,feet,shins,plant)]
        if height_target is not None:r=np.r_[r,height_weight*(x[0]-height_target)/height_sigma]
        if load_target is not None:
            # Actual inverse-contact load and support geometry; COM goal is only a soft guide.
            centers=d.geom_xpos[list(feet),:2];delta=centers[1]-centers[0]
            com_rel=d.subtree_com[root,:2]-centers.mean(0)
            r=np.r_[r,6.*(loads[:2]/bw-load_target),(delta-foot_delta_target)/.025,.5*(com_rel-com_target)/.035]
        if not np.isfinite(r).all():raise RuntimeError('B3_STATIC_NONFINITE')
        return r,required,actual,loads
    r0,required0,_,_=evaluate(x0)
    fit=least_squares(lambda x:evaluate(x)[0],x0,bounds=(lower,upper),
                      max_nfev=96 if load_target is not None else 64 if height_target is not None else 24,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    r,required,actual,loads=evaluate(fit.x)
    # Validate the actual forward acceleration of the seed using only native
    # control. This is a diagnostic, not a replacement for physical settling.
    if np.any(d.qfrc_applied!=0) or np.any(d.xfrc_applied!=0):
        raise RuntimeError('B3_STATIC_EXTERNAL_FORCE')
    d.qacc_warmstart[:]=0.
    mujoco.mj_forward(model,d)
    if not np.isfinite(d.qacc).all():raise RuntimeError('B3_STATIC_FORWARD_NONFINITE')
    return dict(static_nfev=int(fit.nfev),static_calls=calls,
        static_initial_cost=float(.5*r0@r0),static_cost=float(.5*r@r),
        static_initial_root_wrench=required0[:6].tolist(),
        static_root_wrench=required[:6].tolist(),
        static_joint_torque_error_max=float(np.max(np.abs(required[6:]-actual[6:]))),
        static_inverse_loads_n=loads.tolist(),
        static_forward_qacc_root=d.qacc[:6].tolist(),
        static_forward_qacc_joint_max=float(np.max(np.abs(d.qacc[6:]))),
        static_seed_position_margin=float(np.min(np.minimum(d.qpos[7:]-lo,hi-d.qpos[7:]))),
        static_seed_control_margin=float(np.min(np.minimum(d.ctrl-lo,hi-d.ctrl))),
        static_seed_qpos=d.qpos.tolist(),static_seed_ctrl=d.ctrl.tolist())


def build_crouch_bank(mujoco,model,*,seed,model_sha256,per_posture=4,posture='crouch',
                      crouch_bend_range=(.16,.60),crouch_height_range=(.38,.65),strict_settle=False,redesign_b1=False):
    """Physical crouch or bilateral shin-supported kneel starts.
    Same native PD settling; no reference motion or reset earns success."""
    import numpy as np
    if posture not in ('crouch','kneel','bridge'):raise ValueError('INTERMEDIATE_POSTURE')
    bridge=posture=='bridge'
    if bridge and per_posture!=4:raise ValueError('B3_BRIDGE_COUNT')
    if strict_settle and posture!='crouch':raise ValueError('STRICT_SETTLE_SCOPE')
    if redesign_b1 and not strict_settle:raise ValueError('REDESIGN_STRICT_SETTLE')
    if not (0<crouch_bend_range[0]<crouch_bend_range[1]<=1.0 and .38<=crouch_height_range[0]<crouch_height_range[1]<=.65):raise ValueError('CROUCH_SEARCH_RANGE')
    kneel=posture in ('kneel','bridge')
    rng=np.random.default_rng(seed)
    floor=model.geom('floor').id
    feet=(model.geom('left_foot').id,model.geom('right_foot').id)
    shins=(model.geom('left_shin').id,model.geom('right_shin').id)
    site=model.site('imu_in_pelvis').id
    forbidden=(feet,(feet[0],model.geom('right_shin').id),(feet[1],model.geom('left_shin').id))
    base=model.keyframe('knees_bent').qpos.copy()
    lo=np.maximum(model.jnt_range[1:,0],model.actuator_ctrlrange[:,0])
    hi=np.minimum(model.jnt_range[1:,1],model.actuator_ctrlrange[:,1])
    if np.any(lo>=hi):raise RuntimeError('CROUCH_TARGET_BOUNDS')
    actuator=b3_static_actuator_abi(mujoco,model) if bridge or redesign_b1 else None
    joints={name:model.joint(name).qposadr[0] for name in
        [side+'_'+part+'_joint' for side in ('left','right') for part in ('hip_pitch','knee','ankle_pitch')]}
    qs=[];vs=[];ctrls=[];rows=[];bridge_sides=[]
    bw=float(model.body_mass.sum()*abs(model.opt.gravity[2]))
    waist=model.joint('waist_pitch_joint').qposadr[0]
    shoulders=[model.joint(side+'_shoulder_pitch_joint').qposadr[0] for side in ('left','right')]
    reference_jitter=.05  # Maximum offset from the pinned V1 randomizer.
    seen_seed=set()
    for attempt in range(per_posture*(96 if kneel else 32)):
        # Equal independent search budget per side; one failure cannot starve the other.
        plant=attempt%2 if bridge else -1
        if bridge and bridge_sides.count(plant)>=2:continue
        q=base.copy()
        bend=rng.uniform(*crouch_bend_range) if not kneel else rng.uniform(1.45,2.20)
        q[waist]+=rng.uniform(0.,.28)
        q[shoulders]-=.65
        d=mujoco.MjData(model)
        seed_fit={}
        if bridge:
            seed_fit=b3_balanced_bridge_seed(mujoco,model,d,q,lo,hi,feet,shins,plant,rng)
        else:
            # Balance the initial center of mass within the foot boxes. The
            # opposite hip/ankle offsets keep the initial foot pitch unchanged.
            lower,upper=-.35,.35
            for _ in range(12 if not kneel else 1):
                balance=(lower+upper)*.5
                d.qpos[:]=q
                for side in ('left','right'):
                    if kneel:
                        # Deep knee flexion, upright-ish thigh, plantarflexion.
                        # Candidate is only a geometric seed; admit measured load after settling.
                        d.qpos[joints[side+'_hip_pitch_joint']]=rng.uniform(-.45,.15)
                        d.qpos[joints[side+'_knee_joint']]=bend+rng.uniform(-.035,.035)
                        d.qpos[joints[side+'_ankle_pitch_joint']]=rng.uniform(-.25,.45)
                    else:
                        d.qpos[joints[side+'_hip_pitch_joint']]-=bend*.5-balance
                        d.qpos[joints[side+'_knee_joint']]+=bend
                        d.qpos[joints[side+'_ankle_pitch_joint']]-=bend*.5+balance
                mujoco.mj_kinematics(model,d)
                mujoco.mj_comPos(model,d)
                support_x=(d.geom_xpos[feet[0],0]+d.geom_xpos[feet[1],0])*.5-.025
                if d.subtree_com[0,0]>support_x:upper=balance
                else:lower=balance
        d.qpos[7:]=np.clip(d.qpos[7:],lo,hi)
        d.ctrl[:]=d.qpos[7:]
        mujoco.mj_kinematics(model,d)
        clearance=min(float(d.geom_xpos[g,2]-np.abs(d.geom_xmat[g].reshape(3,3)[2])@model.geom_size[g]) for g in feet)
        if kneel:
            for g in shins:
                if int(model.geom_type[g])!=int(mujoco.mjtGeom.mjGEOM_CAPSULE):raise RuntimeError('KNEEL_SHIN_GEOMETRY')
                low=float(d.geom_xpos[g,2]-model.geom_size[g,0]-abs(d.geom_xmat[g].reshape(3,3)[2,2])*model.geom_size[g,1])
                clearance=min(clearance,low)
        d.qpos[2]+=.002-clearance
        if bridge or redesign_b1:
            try:seed_fit.update(b3_static_bridge_seed(mujoco,model,d,lo,hi,feet,shins,plant if bridge else None,actuator))
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                if not redesign_b1:raise
                print('REDESIGN_STATIC_REJECT',seed,attempt,str(exc),flush=True);continue
        else:mujoco.mj_forward(model,d)
        if strict_settle:
            key=d.qpos.tobytes()+d.qvel.tobytes()+d.ctrl.tobytes()
            if key in seen_seed:continue
            seen_seed.add(key)
        settle_ok=True;substeps=0
        for _ in range(round((1.6 if redesign_b1 else .8)/model.opt.timestep)):
            mujoco.mj_step(model,d);substeps+=1
            if strict_settle:
                qj=d.qpos[7:];jr=model.jnt_range[1:];cr=model.actuator_ctrlrange;fr=model.actuator_forcerange
                violation=lambda a,r,mask:np.any(mask&((a<r[:,0]-1e-6)|(a>r[:,1]+1e-6)))
                if (redesign_b1 and violation(d.qfrc_actuator[6:],model.jnt_actfrcrange[1:],model.jnt_actfrclimited[1:].astype(bool))) or (not all(np.isfinite(a).all() for a in (d.qpos,d.qvel,d.ctrl,d.actuator_force)) or
                    violation(qj,jr,model.jnt_limited[1:].astype(bool)) or
                    violation(d.ctrl,cr,model.actuator_ctrllimited.astype(bool)) or
                    violation(d.actuator_force,fr,model.actuator_forcelimited.astype(bool)) or any(w.number for w in d.warning)):
                    settle_ok=False;break
        if not settle_ok:
            print('RECOVERY_INTERMEDIATE_STRICT_REJECT',seed,attempt,substeps,flush=True);continue
        mujoco.mj_forward(model,d)
        loads={g:0. for g in feet};shin_loads={g:0. for g in shins}
        other=0.;total=0.;dist=0.;nonfoot_active=False;other_active=False;other_ground=0.
        for ci,c in enumerate(d.contact):
            if floor not in (c.geom1,c.geom2):continue
            force=np.zeros(6);mujoco.mj_contactForce(model,d,ci,force)
            g=c.geom2 if c.geom1==floor else c.geom1
            total+=float(force[0]);dist=min(dist,float(c.dist))
            if g in loads:loads[g]+=float(force[0])
            else:
                other+=float(force[0])
                nonfoot_active|=c.efc_address>=0
                if g in shin_loads:shin_loads[g]+=float(force[0])
                else:
                    other_ground+=float(force[0]);other_active|=c.efc_address>=0
        gap=min(mujoco.mj_geomDistance(model,d,a,b,1.,None) for a,b in forbidden)
        up=float(d.site_xmat[site].reshape(3,3)[2,2]);z=float(d.qpos[2])
        root_speed=float(np.linalg.norm(d.qvel[:6]))
        joint_speed=float(np.max(np.abs(d.qvel[6:])))
        range_margin=float(min(np.min(d.qpos[7:]-lo),np.min(hi-d.qpos[7:]),
                               np.min(d.ctrl-lo),np.min(hi-d.ctrl)))
        posture_ok=(.20<=z<.55 and up>=.70 and min(shin_loads.values())>.01*bw and
                     not other_active and other_ground<=.01*bw) if kneel else (
                    crouch_height_range[0]<=z<crouch_height_range[1] and up>=.80 and min(loads.values())>.01*bw and
                    not nonfoot_active and other<=.01*bw)
        if bridge:
            side=b3_bridge_side(np,np.asarray(list(loads.values())),np.asarray(list(shin_loads.values())),bw)
            posture_ok=(.20<=z<.55 and up>=.70 and int(side)==plant and
                        not other_active and other_ground<=.01*bw)
        ok=bool(posture_ok and total>.5*bw and range_margin>=reference_jitter and
                dist>=-.08 and gap>.005 and np.isfinite(d.qpos).all() and
                np.isfinite(d.qvel).all() and np.isfinite(d.ctrl).all() and root_speed<=.5 and joint_speed<=2.)
        if redesign_b1:
            ok=ok and root_speed<=.12 and joint_speed<=.5 and min(loads.values())>=.1*bw and .85*bw<=total<=1.15*bw and min(d.geom_xmat[g].reshape(3,3)[2,2] for g in feet)>=.95
        row=dict(posture=posture,attempt=attempt,pelvis_z=z,up=up,normal_n=total,
                 nonfoot_normal_n=other,min_dist=dist,min_forbidden_gap_m=float(gap),
                 foot_normal_n=list(loads.values()),shin_normal_n=list(shin_loads.values()),
                 other_ground_n=other_ground,other_ground_active=bool(other_active),bodyweight_n=bw,root_speed=root_speed,
                 max_joint_speed=joint_speed,min_target_position_margin_rad=range_margin,accepted=ok)
        if bridge:
            q_margin=np.minimum(d.qpos[7:]-lo,hi-d.qpos[7:])
            ctrl_margin=np.minimum(d.ctrl-lo,hi-d.ctrl)
            row.update(requested_side=plant,measured_side=int(side),**seed_fit,
                position_margin_rad=float(np.min(q_margin)),position_margin_joint=int(np.argmin(q_margin)),
                control_margin_rad=float(np.min(ctrl_margin)),control_margin_joint=int(np.argmin(ctrl_margin)),
                settled_qpos=d.qpos.tolist(),settled_qvel=d.qvel.tolist(),settled_ctrl=d.ctrl.tolist())
        print('RECOVERY_INTERMEDIATE_ATTEMPT',seed,row,flush=True)
        if ok:
            q=d.qpos.copy();q[:2]=0.
            qs.append(q.astype(np.float32));vs.append(d.qvel.astype(np.float32))
            ctrls.append(d.ctrl.astype(np.float32));rows.append(row)
            if bridge:bridge_sides.append(plant)
            if len(qs)==per_posture:break
    if len(qs)!=per_posture:raise RuntimeError('MISSING_PHYSICAL_'+posture.upper())
    if bridge:
        order=b3_bridge_order(bridge_sides)
        qs,vs,ctrls,rows=([values[i] for i in order] for values in (qs,vs,ctrls,rows))
    bank=dict(posture=['kneel' if bridge else posture]*per_posture,qpos=np.stack(qs),qvel=np.stack(vs),ctrl=np.stack(ctrls),
                seed=seed,physical_settle=True,model_sha256=model_sha256,contact_witnesses=rows)
    if bridge:bank['bridge_side']=[0,1,0,1]
    return bank
