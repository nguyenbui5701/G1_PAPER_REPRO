"""LM2 held geometry, pose adapter and empty-tray qualification contract.

Only host NumPy/XML work is authorized here. No MuJoCo/MJX import, training,
runtime claim, or hardware access. All source assets are read, not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from . import interface as abi, runtime as rt
from research.active_recovery import terrain_runtime as terrain

PARENT = "249c9ce3dfd620cb42e84e5d555eee94daba084a"
PARENT_TREE = "fbe7b8c9ce52a6cd4a8128c80c7b87ffdd6ccb04"
FILES = {"research/loco_manipulation/"+n for n in ("lm2.py","test_lm2.py","LM2_DESIGN.md","launch.sh")}
GOVERNANCE = {"AGENTS.md", *("docs/research_rules/"+n+".md" for n in
    ("CORE_RULES","CURRENT_STATE","ACTIVE_EXPERIMENT","TASK_LEDGER","CHANGELOG","EVIDENCE_INDEX"))}
CONFIRM_PINS = {
    "typed_restore.json": (98, "70e37c606ca746456db5ba181840fb0017d503741e9a28f8c40251363de40902"),
    "terminal.json": (379, "9bd58ab0a3d2a2535fef29a6cd2cada6a19930dfabe618ae49fea7ab19231f68"),
    "compiled_inventory.json": (8539, "972e46bb6e4c570790e48cf820172ebaf9bdedef3f337099207165f596ef982d"),
    "plan.json": (44476, "02f235b188022af66c9b435bc45e9fd096341ae7ad4a572cf53fa682eab896d9"),
    "host_plan.json": (30174, rt.HOST_SHA),
    "worker_complete.json": (188, "d44a172a3c91f06463d62b9e362cd153577b0a90466dc5cee330595d9bcf2304"),
    "executables.json": (174, "ac16f806c20f5ad8e1a950cd6994ed05b4706b7c98c497a1abbaeb180ba1bf1d"),
    "evaluation.json": (372441, "3dc2d86ff427a7961a135efc79a7ed6467cc9f3259ee9a4def567aaf134bd3e2"),
}
SCENE = abi.G1_DIR/"xmls/scene_mjx_feetonly_flat_terrain.xml"
ROBOT = abi.G1_DIR/"xmls/g1_mjx_feetonly.xml"
ARM_INDICES = np.arange(15,29)
TRAY_CENTER = np.array([.310,0.,.130])  # pelvis coordinates, at reset
TRAY_SIZE = np.array([.254,.352,.018])   # SteadyTray cuboid dimensions
TRAY_MASS = .30                         # lower edge of upstream training mass range
TRAY_MU = .8                            # conservative pilot, not calibrated material
PAD_HALF = np.array([.035,.025,.006])
PAD_CENTER = np.array([.080,0.,.056])    # wrist-yaw-link frame
PAD_TOP = PAD_CENTER+np.array([0.,0.,PAD_HALF[2]])
SUPPORT_Y = .115
SUPPORT_X = -.010                       # relative to tray center
GAP = .001                              # no penetration at the initial keyframe
ARM_DELTA_LIMIT = .4                    # rad = 80% original normalized envelope
POSE_RAMP = 50                          # future unloaded transition, not loaded pilot
PILOT_SEED = 2602103                    # prospective, distinct from LM1 seeds
TRAY = "lm2_empty_tray"
PAD_NAMES = ("lm2_left_holder","lm2_right_holder")
FORBIDDEN = ("left_hand_collision","right_hand_collision",
    "left_thigh","right_thigh","left_shin","right_shin","left_foot","right_foot",
    "lm2_torso_guard","lm2_left_forearm_guard","lm2_right_forearm_guard",
    "lm2_left_upperarm_guard","lm2_right_upperarm_guard")


def need(ok,label):
    if not ok: raise RuntimeError("LM2_"+label)


def pin(raw,path):
    need(abi.blob(raw)==abi.SOURCE_PINS[path],"UPSTREAM_"+path.name)


def vec(s,default):
    v=np.asarray([float(x) for x in s.split()] if s else default,np.float64)
    need(np.isfinite(v).all(),"XML_FINITE")
    return v


def quat_matrix(q):
    q=np.asarray(q,np.float64)
    need(q.shape==(4,) and abs(np.linalg.norm(q)-1)<1e-4,"QUATERNION")
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def axis_rotation(a,t):
    a=np.asarray(a,np.float64)
    need(a.shape==(3,) and abs(np.linalg.norm(a)-1)<1e-6,"AXIS")
    x,y,z=a
    k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(t)*k+(1-np.cos(t))*(k@k)


def rotation_error_deg(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))


class Kinematics:
    """Exact declared body transforms/hinge axes for the pinned G1 XML.

    Root evaluated in pelvis coordinates; no collision solver or dynamics.
    """
    def __init__(self,scene,robot):
        pin(scene,SCENE);pin(robot,ROBOT)
        self.inv=abi.xml_inventory(scene,robot)
        self.default=np.array(self.inv["default_pose"],np.float64)
        self.limits=np.array([j["joint_range_rad"] for j in self.inv["joints_declared"]])
        self.axes=np.array([j["axis"] for j in self.inv["joints_declared"]])
        self.nodes={}
        indices={n:i for i,n in enumerate(abi.JOINTS)}
        def walk(b,parent):
            need(set(b.attrib)<={"name","pos","quat","childclass"},"BODY_TRANSFORM")
            name=b.get("name");j=b.find("joint")
            need(name not in self.nodes,"DUPLICATE_BODY")
            self.nodes[name]=(parent,vec(b.get("pos"),[0,0,0]),quat_matrix(vec(b.get("quat"),[1,0,0,0])),
                indices[j.get("name")] if j is not None else None)
            if j is not None:need(set(j.attrib)<={"name","class","range"},"JOINT_FRAME")
            for c in b.findall("body"):walk(c,name)
        root=ET.fromstring(robot).find("./worldbody/body")
        need(root.get("name")=="pelvis","ROOT")
        walk(root,None)
        self.chains={}
        for side in ("left","right"):
            name=side+"_wrist_yaw_link";chain=[]
            while name:
                node=self.nodes[name];chain.append(node);name=node[0]
            self.chains[side]=chain[::-1]

    def frame(self,q,side):
        q=np.asarray(q,np.float64)
        need(q.shape==(29,) and np.isfinite(q).all(),"FK_Q")
        p=np.zeros(3);r=np.eye(3)
        for parent,v,rot,j in self.chains[side]:
            if parent is None:continue
            p=p+r@v;r=r@rot
            if j is not None:r=r@axis_rotation(self.axes[j],q[j])
        return p,r

    def holder(self,q,side):
        p,r=self.frame(q,side)
        return p+r@PAD_TOP,r

    def target(self,side):
        return TRAY_CENTER+np.array([SUPPORT_X,SUPPORT_Y if side=="left" else -SUPPORT_Y,
            -TRAY_SIZE[2]/2-GAP])

    def solve(self):
        q=self.default.copy()
        report=[]
        for side,start in (("left",15),("right",22)):
            ids=np.arange(start,start+7)
            low=np.maximum(self.limits[ids,0]+.08,self.default[ids]-ARM_DELTA_LIMIT)
            high=np.minimum(self.limits[ids,1]-.08,self.default[ids]+ARM_DELTA_LIMIT)
            x=self.default[ids].copy()
            target=self.target(side)
            def residual(a):
                trial=q.copy();trial[ids]=a
                p,r=self.holder(trial,side)
                return np.r_[p-target,.06*(r-np.eye(3)).ravel(),.002*(a-self.default[ids])]
            # Deterministic projected damped least-squares; no scipy dependency.
            for _ in range(150):
                f=residual(x)
                jac=np.column_stack([(residual(x+np.eye(7)[j]*1e-5)-
                    residual(x-np.eye(7)[j]*1e-5))/(2e-5) for j in range(7)])
                dx=np.linalg.solve(jac.T@jac+1e-5*np.eye(7),-jac.T@f)
                accepted=False
                for scale in (1.,.5,.25,.125,.0625):
                    y=np.clip(x+scale*dx,low,high)
                    if np.linalg.norm(residual(y))<np.linalg.norm(f):
                        accepted=True;break
                if not accepted or np.linalg.norm(y-x)<1e-8:break
                x=y
            q[ids]=x
            p,r=self.holder(q,side);p0,r0=self.holder(self.default,side)
            err=float(np.linalg.norm(p-target));angle=rotation_error_deg(r)
            need(err<.0003 and angle<.5,"IK_UNREACHABLE")
            # Incremental gravity-only load torque at holder center, equal share;
            # not total actuator torque or a simulation force-cap test.
            jac=np.column_stack([(self.holder(q+np.eye(29)[j]*1e-5,side)[0]-
                self.holder(q-np.eye(29)[j]*1e-5,side)[0])/(2e-5) for j in ids])
            tau=jac.T@np.array([0.,0.,-TRAY_MASS*9.81/2])
            report.append(dict(side=side,default_holder_top_pelvis_m=p0.tolist(),
                default_holder_angle_deg=rotation_error_deg(r0),holder_top_pelvis_m=p.tolist(),
                target_pelvis_m=target.tolist(),position_error_m=err,orientation_error_deg=angle,
                joint_target_rad=x.tolist(),normalized_target=((x-self.default[ids])/.5).tolist(),
                incremental_equal_share_gravity_torque_nm=tau.tolist()))
        need(np.array_equal(q[:15],self.default[:15]),"IK_LOWER_UNCHANGED")
        return q,report


def pose_action(base,pose,default,alpha):
    """Host oracle for the deterministic pose adapter; only the 14 arms.

    No added observation, new default pose, global clipping or gain change.
    Alpha zero returns the original action object without arithmetic.
    """
    a=np.asarray(base);p=np.asarray(pose,np.float32);d=np.asarray(default,np.float32)
    need(a.shape[-1:]==(29,) and a.dtype==np.float32 and np.isfinite(a).all() and
         p.shape==d.shape==(29,) and np.isfinite(p).all() and np.isfinite(d).all() and
         0<=alpha<=1 and np.array_equal(p[:15],d[:15]),"POSE_ABI")
    need(np.max(np.abs(a))<=1.000001,"BASE_ACTION_ENVELOPE")
    normalized=(p-d)/np.float32(.5)
    need(np.max(np.abs(normalized[15:]))<=.800001,"POSE_TARGET_ENVELOPE")
    if alpha==0:return base
    out=a.copy()
    out[...,15:]=a[...,15:]+np.float32(alpha)*(normalized[15:]-a[...,15:])
    need(np.max(np.abs(out))<=1.000001 and out[...,:15].tobytes()==a[...,:15].tobytes(),"POSE_PRESERVATION")
    return out


def ramp(control):
    need(type(control) is int and control>=0,"CONTROL_INDEX")
    t=min(control/POSE_RAMP,1.)
    return t*t*(3-2*t)


def robot_projection(qpos,qvel):
    """Preserve robot prefix; tray free joint is tail, never actor input."""
    need(qpos.shape[-1:]==(43,) and qvel.shape[-1:]==(41,),"TRAY_STATE_SHAPE")
    return qpos[...,:36],qvel[...,:35],qpos[...,36:],qvel[...,35:]


def _attr(x):return " ".join(format(float(a),".10g") for a in np.ravel(x))


def derive_scene(scene_raw,robot_raw,kin,q):
    """Create separate XML strings. No edits in Playground, no weld or actuator.

    Existing foot/body collision pairs unchanged; added tray pairs explicit.
    Guard shapes are coarse and massless; they are not a hardware model.
    """
    pin(scene_raw,SCENE);pin(robot_raw,ROBOT)
    scene=ET.fromstring(scene_raw);robot=ET.fromstring(robot_raw)
    world=robot.find("worldbody");bodies={b.get("name"):b for b in world.iter("body")}
    contacts=robot.find("contact")
    for side,pad in zip(("left","right"),PAD_NAMES):
        b=bodies[side+"_wrist_yaw_link"]
        ET.SubElement(b,"geom",name=pad,type="box",pos=_attr(PAD_CENTER),size=_attr(PAD_HALF),
            mass="0",contype="0",conaffinity="0",condim="3",rgba=".15 .6 .8 1")
        ET.SubElement(b,"site",name=pad+"_top",pos=_attr(PAD_TOP),size=".006")
        ET.SubElement(bodies[side+"_elbow_link"],"geom",name="lm2_"+side+"_forearm_guard",
            type="capsule",fromto=".01 0 0 .13 0 0",size=".035",mass="0",contype="0",conaffinity="0",rgba=".8 .3 .15 .15")
        ET.SubElement(bodies[side+"_shoulder_yaw_link"],"geom",name="lm2_"+side+"_upperarm_guard",
            type="capsule",fromto="0 0 0 0 0 -.075",size=".04",mass="0",contype="0",conaffinity="0",rgba=".8 .3 .15 .15")
    ET.SubElement(bodies["torso_link"],"geom",name="lm2_torso_guard",type="box",
        pos="0 0 .14",size=".11 .13 .15",mass="0",contype="0",conaffinity="0",rgba=".8 .3 .15 .15")
    tray=ET.SubElement(world,"body",name=TRAY,pos="1.2 0 1.0")
    ET.SubElement(tray,"freejoint",name=TRAY+"_joint")
    ET.SubElement(tray,"geom",name=TRAY+"_geom",type="box",size=_attr(TRAY_SIZE/2),
        mass=str(TRAY_MASS),contype="0",conaffinity="0",condim="3",rgba=".75 .25 .1 1")
    ET.SubElement(tray,"site",name=TRAY+"_site",size=".006")
    # Pair friction is explicit: feet unchanged, tray contact only via named real surfaces.
    for i,g in enumerate((*PAD_NAMES,"floor",*FORBIDDEN)):
        ET.SubElement(contacts,"pair",name=f"lm2_tray_contact_{i:02d}",geom1=TRAY+"_geom",geom2=g,
            condim="3",friction=f"{TRAY_MU} {TRAY_MU} .005 .0001 .0001",margin="0",gap="0")
    scene.find("include").set("file","lm2_robot.xml")
    kf=scene.find("keyframe")
    for k in kf.findall("key"):
        qpos=vec(k.get("qpos"),[])
        need(qpos.shape==(36,) and vec(k.get("ctrl"),[]).shape==(29,),"KEYFRAME_PREFIX")
        k.set("qpos",_attr(np.r_[qpos,[1.2,0,1.,1.,0.,0.,0.]]))
    base=np.array([0.,0.,.755,1.,0.,0.,0.])
    init=np.r_[base,q]
    supported=np.r_[base[:3]+TRAY_CENTER,[1.,0.,0.,0.]]
    ET.SubElement(kf,"key",name="lm2_supported",qpos=_attr(np.r_[init,supported]),ctrl=_attr(q))
    ET.SubElement(kf,"key",name="lm2_unsupported",qpos=_attr(np.r_[init,[1.2,0,1.,1.,0.,0.,0.]]),ctrl=_attr(q))
    need(len(list(world.iter("freejoint")))==2 and len(list(world.iter("joint")))==29 and
        len(robot.find("actuator"))==29 and robot.find("equality") is None and scene.find("equality") is None,
        "MODEL_STATIC_LAYOUT")
    return {"lm2_scene.xml":ET.tostring(scene,encoding="utf-8"),
            "lm2_robot.xml":ET.tostring(robot,encoding="utf-8")}


def static_plan(scene,robot):
    kin=Kinematics(scene,robot);q,ik=kin.solve()
    # Pad top corners relative to intended horizontal tray center, initial gap.
    corners=[]
    for side in ("left","right"):
        p,r=kin.holder(q,side)
        c=np.stack([p+r@np.array([x,y,0.]) for x in (-PAD_HALF[0],PAD_HALF[0])
            for y in (-PAD_HALF[1],PAD_HALF[1])])
        corners.append(c-TRAY_CENTER)
    xy=np.concatenate(corners)[:,:2]
    edge=np.min(TRAY_SIZE[:2]/2-np.abs(xy))
    support_x_margin=min(-max(c[:,0].min() for c in corners),min(c[:,0].max() for c in corners))
    need(edge>.02 and support_x_margin>.015 and np.max(np.concatenate(corners)[:,2])< -TRAY_SIZE[2]/2,
         "STATIC_SUPPORT_GEOMETRY")
    artifacts=derive_scene(scene,robot,kin,q)
    inertia=(TRAY_MASS/12*(np.sum(TRAY_SIZE**2)-TRAY_SIZE**2)).tolist()
    report=dict(geometry=dict(tray_dimensions_m=TRAY_SIZE.tolist(),tray_mass_kg=TRAY_MASS,
        tray_inertia_kg_m2=inertia,center_pelvis_m=TRAY_CENTER.tolist(),support_span_m=2*SUPPORT_Y,
        pad_dimensions_m=(PAD_HALF*2).tolist(),holder_mass_model="idealized_massless_geometry",
        tray_pair_mu=TRAY_MU,unverified_material=True,gap_m=GAP,
        minimum_pad_corner_xy_edge_clearance_m=float(edge),static_support_x_margin_m=float(support_x_margin),
        estimated_equal_share_load_n=TRAY_MASS*9.81/2),
        joint_order=list(abi.JOINTS),base_default_pose=kin.default.tolist(),pose_target=q.tolist(),
        pose_adapter_normalized_target=((q-kin.default)/.5).tolist(),
        max_abs_arm_action=float(np.max(np.abs((q-kin.default)/.5))),ik=ik,
        declared_layout=dict(nq=43,nv=41,nu=29,robot_qpos=[0,36],robot_qvel=[0,35],
        tray_qpos=[36,43],tray_qvel=[35,41],original_actor_obs=103,original_privileged_obs=216),
        static_fk_only=True,compiled_verified=False,contact_qualified=False,
        files={k:dict(bytes=len(v),sha256=terrain.sha(v)) for k,v in artifacts.items()})
    return report,artifacts


def pose_metrics(holder_xyz,holder_rotation,target_xyz):
    """Host metrics in pelvis frame. Reward proposal, not in learner."""
    p=np.asarray(holder_xyz,np.float64);r=np.asarray(holder_rotation,np.float64);g=np.asarray(target_xyz,np.float64)
    need(p.shape==g.shape==(2,3) and r.shape==(2,3,3) and np.isfinite([p,g]).all() and
        np.isfinite(r).all(),"POSE_METRIC_SHAPE")
    need(all(np.allclose(x.T@x,np.eye(3),atol=1e-5) and np.linalg.det(x)>0 for x in r),"POSE_ROTATION")
    error=np.linalg.norm(p-g,axis=-1)
    tilt=np.degrees(np.arccos(np.clip(r[:,2,2],-1,1)))
    return dict(position_error_m=error.tolist(),tilt_deg=tilt.tolist(),
        reward_position=float(np.exp(-np.mean(error**2)/.05**2)),
        reward_upright=float(np.exp(-np.mean(np.radians(tilt)**2)/.2**2)))


def task_sample(tray_up,center_delta,linear_z,omega_xy,holder_load_n,forbidden_contact,floor_contact):
    """Measure only actual contact-force witnesses (not geometric proximity).

    Per-sample feasibility flags are not an episode success decision.
    """
    up=np.asarray(tray_up,np.float64);delta=np.asarray(center_delta,np.float64)
    om=np.asarray(omega_xy,np.float64);force=np.asarray(holder_load_n,np.float64)
    need(up.shape==delta.shape==(3,) and om.shape==force.shape==(2,) and
        all(np.isfinite(v).all() for v in (up,delta,om,force,linear_z)) and
        abs(np.linalg.norm(up)-1)<1e-5 and np.all(force>=0),"TASK_WITNESS")
    tilt=float(np.degrees(np.arccos(np.clip(up[2],-1,1))))
    support=bool(np.all(force>=.1))
    drift=float(np.linalg.norm(delta[:2]))
    bad=bool(floor_contact or forbidden_contact or tilt>20 or abs(delta[2])>.05 or drift>.04)
    return dict(tilt_deg=tilt,planar_error_m=drift,height_error_m=float(abs(delta[2])),
        bilateral_support=support,holder_load_n=force.tolist(),support_force_over_weight=float(force.sum()/(TRAY_MASS*9.81)),
        forbidden_contact=bool(forbidden_contact),floor_contact=bool(floor_contact),task_violation=bad,
        diagnostics=dict(upright=float(np.exp(-4*(1-up[2]**2))) if up[2]>0 else 0.,
            vertical_velocity=float(np.exp(-2*float(linear_z)**2)),roll_pitch=float(np.exp(-np.dot(om,om)))))


def empty_tray_episode(samples,robot_survived,technical_valid):
    """Proposed 500-control measured gate, no reset/drop concealment.

    Initial 50 controls settle; floor/forbidden contact and gross physical
    violations are never excluded. All 500 controls must be measured.
    """
    if not technical_valid:
        return dict(status="STOP_TECHNICAL",success=False)
    if not robot_survived or len(samples)!=500:
        return dict(status="FAIL_ROBOT_OR_SHORT_HORIZON",success=False)
    need(all(isinstance(x,dict) for x in samples),"EPISODE_SAMPLE_SCHEMA")
    all_tilt=np.array([x["tilt_deg"] for x in samples],np.float64)
    measured=samples[50:]
    bilateral=np.array([x["bilateral_support"] for x in measured],bool)
    streak=longest=0
    for ok in bilateral:
        streak=0 if ok else streak+1
        longest=max(streak,longest)
    result=dict(tilt_p95_deg=float(np.quantile(all_tilt[50:],.95)),
        tilt_peak_deg=float(all_tilt.max()),bilateral_support_fraction=float(bilateral.mean()),
        max_consecutive_no_support_controls=longest,
        peak_planar_error_m=max(x["planar_error_m"] for x in samples),
        peak_height_error_m=max(x["height_error_m"] for x in samples),
        forbidden_or_floor=any(x["forbidden_contact"] or x["floor_contact"] for x in samples))
    passed=(result["tilt_p95_deg"]<=10 and result["tilt_peak_deg"]<=20 and
        result["bilateral_support_fraction"]>=.9 and longest<=10 and
        result["peak_planar_error_m"]<=.04 and result["peak_height_error_m"]<=.05 and
        not result["forbidden_or_floor"])
    return dict(**result,success=passed,status="CANDIDATE_PASS_REVIEW" if passed else "FAIL_TRAY")


def tracking_retention(reference,candidate):
    """Compare matched per-command RMSE vectors; retain original LM1 margin."""
    a,b=map(lambda x:np.asarray(x,np.float64),(reference,candidate))
    need(a.shape==b.shape==(3,) and np.isfinite([a,b]).all() and np.all(a>=0) and np.all(b>=0),
         "TRACKING_WITNESS")
    margin=np.maximum([.02,.02,.03],.10*a)
    return dict(reference=a.tolist(),candidate=b.tolist(),margin=margin.tolist(),
        pass_gate=bool(np.all(b-a<=margin)))


def pilot_contract():
    return dict(stage="LM2",scope="source_host_only",parent_policy_sha256=rt.R38_POLICY,
        parent_fullstate_sha256=rt.R38_FULL,parent_status="conditional_LM1_scientific_HOLD",
        runtime_authorized=False,native_controls_authorized=0,optimizer_updates_authorized=0,
        flat=True,empty_tray_only=True,push=False,crouch=False,physics_dt=.002,control_dt=.02,
        proposal=dict(seed=PILOT_SEED,
          reset=dict(robot_pose="knees_bent_legs_waist_plus_IK_arms",root_velocity="zero",
                     joint_velocity="zero",varied="root_xy_yaw_and_observation_rng_only",
                     identical_robot_state_for_pose_and_tray=True,reset_only_no_teleport=True),
          physics_sanity=dict(cases=[dict(mode="unsupported",lanes=4,horizon=100),
                                    dict(mode="supported",lanes=4,horizon=150)],controls=1000),
          pose=dict(commands=[list(c) for c in rt.COMMANDS],seeds_per_command=4,
                    modes=["frozen_R38","arm_pose_blend"],horizon=500,controls=16000,
                    alpha_enabled_at_pose_seeded_reset=1.,future_unloaded_ramp_controls=POSE_RAMP,measurement_start_control=51,
                    position_rmse_max_m=.05,holder_tilt_p95_max_deg=10),
          empty_tray=dict(commands=[list(c) for c in rt.COMMANDS],seeds_per_command=4,
                          modes=["qualified_pose_base"],alpha_enabled_at_pose_seeded_reset=1.,horizon=500,controls=8000,
                          tilt_p95_max_deg=10,tilt_peak_max_deg=20,
                          bilateral_support_fraction_min=.90,max_consecutive_no_support_controls=10,
                          max_planar_center_error_m=.04,max_height_error_m=.05,
                          floor_or_forbidden_contact_allowed=False),
          sequential=True,max_charged_controls=25000,zero_sgd=True,
          tracking_preservation=dict(linear_absolute_margin=.02,yaw_absolute_margin=.03,relative=.10),
          technical_gates=["finite","same_29_targets","original_actuator_caps","robot_survival",
                           "real_contact_force","unsupported_falls","supported_gravity_load","no_teleport","no_weld"],
          next_runtime_requires_separate_GO=True,hardware_authorized=False,LM3_authorized=False))


def source_check(expected):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH and
         rt.git(root,"rev-parse","HEAD")==expected and
         rt.git(root,"rev-parse","HEAD^")==PARENT and
         rt.git(root,"rev-parse",PARENT+"^{tree}")==PARENT_TREE and
         not rt.git(root,"status","--porcelain","--untracked-files=no"),"SOURCE")
    changed=set(rt.git(root,"diff","--name-only",PARENT,"HEAD").splitlines())
    need(FILES<=changed<=FILES|GOVERNANCE,"SOURCE_DIFF")
    for path in FILES:
        f=root/path
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==rt.git(root,"rev-parse","HEAD:"+path),"SOURCE_BLOB")
    for path,sha in rt.LEGACY_PINS.items():
        need(abi.blob((root/path).read_bytes())==sha,"LEGACY_BLOB")
    return dict(head=expected,tree=rt.git(root,"rev-parse","HEAD^{tree}"))


def retained_confirmation(slot=None):
    """Pin immutable LM1-CONFIRM receipts; never reopen or rerun it."""
    slot=rt.CONFIRM_SLOT if slot is None else Path(slot)
    pins={k:dict(bytes=n,sha256=s) for k,(n,s) in CONFIRM_PINS.items()}
    raw={k:terrain.read_pinned(slot/k,v) for k,v in pins.items()}
    p,t,e,w=(json.loads(raw[k]) for k in ("plan.json","terminal.json","evaluation.json","worker_complete.json"))
    c=e["confirmation"]
    need(p["source"]==dict(head=PARENT,tree=PARENT_TREE) and
         t["status"]==w["status"]==e["status"]=="COMPLETE_CONFIRMATION" and
         t["charged_controls"]==48000 and t["worker_rc"]==0 and
         t["plan_sha256"]==pins["plan.json"]["sha256"] and w["evaluation"]==pins["evaluation.json"] and
         e["typed_restore_verified"] and e["parent_selected"] is None and e["scientific_acceptance"] is False and
         c["hard_gates_pass"] and c["evidence_gate"]=="HOLD_REPEATABILITY_AWARE_EQUIVALENCE" and
         all(c["survival"][m]==32 for m in rt.CONFIRM_MODES) and
         all(x["excess_pass"] for x in c["metrics"].values()) and
         sum(x["signed_pass"] for x in c["metrics"].values())==7 and
         len(e["rows"])==96 and all(x["boundary_exact"] and x["survived"] and not x["invalid"] for x in e["rows"]) and
         e["optimizer_updates"]==e["training_transitions"]==0,"RETAINED_CONFIRM")
    # Verify every trace digest and shared reset against the pinned evaluation.
    ordered=[]
    for i in range(12):
        name=f"batch_{i:02d}"
        b=json.loads((slot/(name+"_result.json")).read_bytes())
        dispatch=json.loads((slot/(name+"_dispatch.json")).read_bytes())
        ci,mi=divmod(i,3)
        need(dispatch["policy"]==rt.CONFIRM_ORDER[ci][mi] and
             dispatch["command"]==list(rt.COMMANDS[ci]) and dispatch["episodes"]==8 and
             dispatch["charged_controls"]==4000 and b["shared_reset_exact"] and
             b["trace"]==terrain.receipt(slot/(name+"_trace.npz")),"RETAINED_BATCH")
        ordered.extend(b["rows"])
    need(ordered==e["rows"],"RETAINED_ROWS")
    return dict(receipts=pins,source=p["source"],scientific_acceptance=False,hard_gates_pass=True,
        evidence_gate=c["evidence_gate"],signed_pass=7,excess_pass=10,survival=c["survival"])


def host_plan(host_path,expected_head):
    rt.assert_host()
    source=source_check(expected_head)
    old,_=rt.host_receipt(host_path)
    playground=Path(old["playground_path"])
    menagerie=playground/"mujoco_playground/external_deps/mujoco_menagerie"
    need(rt.git(playground,"rev-parse","HEAD")==abi.PLAYGROUND_PIN and not rt.git(playground,"status","--porcelain") and
        rt.git(menagerie,"rev-parse","HEAD")==rt.MENAGERIE_PIN and
        not rt.git(menagerie,"status","--porcelain","--untracked-files=no"),"UPSTREAM_CLEAN")
    mechanics=abi.inspect_playground(playground)
    need(mechanics==old["mechanics"],"MECHANICS_DRIFT")
    parents=rt.checkpoint_inventory(Path(old["checkpoints"]["m37_root"]),np.asarray(mechanics["default_pose"],np.float32))
    need(parents==old["checkpoints"],"PARENT_DRIFT")
    evidence=retained_confirmation()
    geometry,artifacts=static_plan((playground/SCENE).read_bytes(),(playground/ROBOT).read_bytes())
    rt.assert_host()
    return dict(schema="IARL_LM2_HOST_1",source=source,contract=pilot_contract(),
        retained_confirmation=evidence,host_sha256=rt.HOST_SHA,geometry=geometry,
        physics_model_compiled=False,pose_native_tested=False,actual_tray_tested=False),artifacts


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--contract",action="store_true")
    group.add_argument("--host-plan",type=Path)
    parser.add_argument("--expected-head")
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.contract:
        print(terrain.canonical(pilot_contract()).decode(),end="");return
    need(args.expected_head and len(args.expected_head)==40,"EXACT_HEAD_REQUIRED")
    plan,files=host_plan(args.host_plan,args.expected_head)
    # Fresh host-only slot; no native marker or claim. No historical mutation.
    slot=Path(tempfile.mkdtemp(prefix="iarl_lm2_host_",dir=terrain.STORAGE))
    for k,raw in files.items():terrain.write(slot/k,raw)
    receipt=terrain.record(slot/"host_plan.json",plan)
    print("LM2_HOST_SLOT="+str(slot))
    print(terrain.canonical(dict(status="HOST_PLAN_COMPLETE",runtime_authorized=False,
        native_controls=0,optimizer_updates=0,receipt=receipt)).decode(),end="")


if __name__=="__main__":main()
