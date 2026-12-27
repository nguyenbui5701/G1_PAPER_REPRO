"""UL2-B CPU backend, not a distinct launcher or PPO runner.

Source: pinned ULTRA sim2sim_teacher.py (motor PD, body order, MJCF),
ultra_g1_retarget.py (full unmasked no-DR teacher observation and stop),
utils/obs.py (MuJoCo extraction). No PyTorch, Isaac Gym or CUDA required.
"""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from . import host_audit as h

# Filled from the public Git tree at exact ULTRA commit, not from local guesses.
PINS = {
    "ultra/data/assets/g1/g1_29dof.xml": "a28ae00332e3f4f93122fa76484cb8ebaf8f204b",
    "ultra/data/assets/g1/meshes/head_link.STL": "2ee5fba15de3ccd4c31774bc7a66de7aeefab770",
    "ultra/data/assets/g1/meshes/left_ankle_pitch_link.STL": "69de8490184afc698f633e34bb74e65351bd4689",
    "ultra/data/assets/g1/meshes/left_ankle_roll_link.STL": "8864e9f98103190883d1ba027aba5469925f2bca",
    "ultra/data/assets/g1/meshes/left_elbow_link.STL": "1a96d99ba469960173129084ab6dd3bf8a732a71",
    "ultra/data/assets/g1/meshes/left_hip_pitch_link.STL": "5b751c767ecf03b29c707b19f1faf5367e8d33d2",
    "ultra/data/assets/g1/meshes/left_hip_roll_link.STL": "778437ffe61731915fa4cb7cf2390e9cbe738c43",
    "ultra/data/assets/g1/meshes/left_hip_yaw_link.STL": "383093ab96ed3a099ab79f5d6ed144fc0b7067a9",
    "ultra/data/assets/g1/meshes/left_knee_link.STL": "f2e98e54e8f1980eb62ad25c7a838044c23bbadf",
    "ultra/data/assets/g1/meshes/left_rubber_hand.STL": "c44830f1fd519ee28750cad04d7d0adb209c265f",
    "ultra/data/assets/g1/meshes/left_shoulder_pitch_link.STL": "e698311fb12d3f22f018b668c40dab667c39b8d3",
    "ultra/data/assets/g1/meshes/left_shoulder_roll_link.STL": "80bca84aca41137f8270fb35e263dcc5d9658e43",
    "ultra/data/assets/g1/meshes/left_shoulder_yaw_link.STL": "281e699055ffafe094f52a440547eb4b64f83bfa",
    "ultra/data/assets/g1/meshes/left_wrist_pitch_link.STL": "82cc224a8e41251d879502f9809e31d0988ec7f9",
    "ultra/data/assets/g1/meshes/left_wrist_roll_link.STL": "f3c263a7ab3fc1e902bf2513064d4bc666c6b59f",
    "ultra/data/assets/g1/meshes/left_wrist_yaw_link.STL": "31be4fd45fa18987b35b3386fdce2ce98c798774",
    "ultra/data/assets/g1/meshes/logo_link.STL": "e9792098504b64b359fbffa983373e5e6fa1b50a",
    "ultra/data/assets/g1/meshes/pelvis.STL": "691a779b9c9f4c97f48eaa9edf9eb336ca3b4411",
    "ultra/data/assets/g1/meshes/pelvis_contour_link.STL": "42434339abf5a0a3816f890389e3e61af3b1e03c",
    "ultra/data/assets/g1/meshes/right_ankle_pitch_link.STL": "e77d8a2fe1e5d56fac049833d254d6ffa4f6b350",
    "ultra/data/assets/g1/meshes/right_ankle_roll_link.STL": "d4261dd7ccf39dd9c54cad37c1982f1d50e6fccc",
    "ultra/data/assets/g1/meshes/right_elbow_link.STL": "f259e3812efb9985d6463c04d3e8a4b53793a699",
    "ultra/data/assets/g1/meshes/right_hip_pitch_link.STL": "998a0a0f5c248b217cf82c5088d6d365d9654ecd",
    "ultra/data/assets/g1/meshes/right_hip_roll_link.STL": "47b2eebdd36c7289679eebb9583c65a15514e194",
    "ultra/data/assets/g1/meshes/right_hip_yaw_link.STL": "371856427c7cc31ae7463c83f00ef6652c72d672",
    "ultra/data/assets/g1/meshes/right_knee_link.STL": "76d21a3d81e4e34520c5d6b3f28d7e43c1874364",
    "ultra/data/assets/g1/meshes/right_rubber_hand.STL": "0aacffbb8168f0bb588f8cba3f37f9e2c6e0421a",
    "ultra/data/assets/g1/meshes/right_shoulder_pitch_link.STL": "3f5b4ed47ade68e83f617ef3fd65cb810e9b0e07",
    "ultra/data/assets/g1/meshes/right_shoulder_roll_link.STL": "179d61753d48b3a55165b81ded2c14e84deb81c2",
    "ultra/data/assets/g1/meshes/right_shoulder_yaw_link.STL": "2ba6076a8853edac5e3e17cffd2c256318e88d92",
    "ultra/data/assets/g1/meshes/right_wrist_pitch_link.STL": "da194543c40df9d492abb0553c06cc614a78caae",
    "ultra/data/assets/g1/meshes/right_wrist_roll_link.STL": "26868d2282b7e38c2ba40e00968d2c92c421fbd2",
    "ultra/data/assets/g1/meshes/right_wrist_yaw_link.STL": "d788902867014c5984e6029fce822508579f73dc",
    "ultra/data/assets/g1/meshes/torso_link_rev_1_0.STL": "8a759a709750ad97e1f372db0ebbff246daedcc1",
    "ultra/data/assets/g1/meshes/waist_roll_link_rev_1_0.STL": "a64f330c592582dc31cdf38f4d08cfff06681c5f",
    "ultra/data/assets/g1/meshes/waist_yaw_link_rev_1_0.STL": "0fabb63d37627cb77f64c5d2a46cf25d4acc66fc",
    "ultra/data/assets/objects/gxml.py": "22006e5c2de813d1ca37a59a43676bf7fa9d8f62",
    "ultra/data/assets/objects/smallbox.xml": "ac1e4799b3ed2faa4a40db81a894ffdbfad7c35f",
    "ultra/utils/obs.py": "5be2b09d39178cfc25bb86515fd4a808ddccdfa6",
    "ultra/utils/torch_utils_mujoco.py": "02c3745ad3a5c4fcd8fa2821c0ebda4ec5b584b9"
}
MODE = "FULL_NO_DR_TEACHER_MJ"
OBJECT = h.OBJ_NAME
BODY_NAMES = ("pelvis","imu_in_pelvis","left_hip_pitch_link","left_hip_roll_link","left_hip_yaw_link","left_knee_link","left_ankle_pitch_link","left_ankle_roll_link","pelvis_contour_link","right_hip_pitch_link","right_hip_roll_link","right_hip_yaw_link","right_knee_link","right_ankle_pitch_link","right_ankle_roll_link","waist_yaw_link","waist_roll_link","torso_link","d435_link","head_link","imu_in_torso","left_shoulder_pitch_link","left_shoulder_roll_link","left_shoulder_yaw_link","left_elbow_link","left_wrist_roll_link","left_wrist_pitch_link","left_wrist_yaw_link","left_rubber_hand","logo_link","mid360_link","right_shoulder_pitch_link","right_shoulder_roll_link","right_shoulder_yaw_link","right_elbow_link","right_wrist_roll_link","right_wrist_pitch_link","right_wrist_yaw_link","right_rubber_hand")
HANDS=(28,38)
FEET=(BODY_NAMES.index("left_ankle_roll_link"),BODY_NAMES.index("right_ankle_roll_link"))
CONTACT_IDS=(6,7,13,14,28,38)
DT=.001
SUB=17
HORIZON=207
CAP=828
KP=np.array([40.179238,99.098428,40.179238,99.098428,28.501246,28.501246,40.179238,99.098428,40.179238,99.098428,28.501246,28.501246,40.179238,28.501246,28.501246,14.250623,14.250623,14.250623,14.250623,14.250623,16.778327,16.778327,14.250623,14.250623,14.250623,14.250623,14.250623,16.778327,16.778327],np.float32)
KD=np.array([2.557890,6.308802,2.557890,6.308802,1.814446,1.814446,2.557890,6.308802,2.557890,6.308802,1.814446,1.814446,2.557890,1.814446,1.814446,.907223,.907223,.907223,.907223,.907223,1.068142,1.068142,.907223,.907223,.907223,.907223,.907223,1.068142,1.068142],np.float32)
ARMATURE=np.array([.010178,.025102,.010178,.025102,.007219,.007219,.010178,.025102,.010178,.025102,.007219,.007219,.010178,.007219,.007219,.003610,.003610,.003610,.003610,.003610,.004250,.004250,.003610,.003610,.003610,.003610,.003610,.004250,.004250],np.float32)
# Explicitly held new backend, old CM2 and UL2-A receipt unchanged.
def contract():
    return dict(schema="IARL_UL2B_MJ_NATIVE_1",upstream="146ddd5f63987f9b41304b368e40f69990e63ec2",
                parent_host_sha256="066af231e5388ebedf4bab31627aa159051c9a4bfe3cd08c2bfd30d5fe3d1094",
                teacher_sha256=h.WEIGHT_SHA,clip_sha256=h.CLIP_SHA,source_pins=PINS,
                mode=MODE,mujoco="3.2.7",trimesh="4.5.3",object=OBJECT,
                controls_cap=CAP,episodes=4,horizon=HORIZON,substeps=SUB,physics_dt=DT,
                seeds_inherited=True,replicate_same_reset=True,action_scale=3.,torque_scale=.8,
                kp=KP.tolist(),kd=KD.tolist(),reset_object_z_offset=.1,reset_noise=False,
                padded_frames=20,lookahead=[1,16],obs_shape=4052,object_points=256,point_seed=2024,
                contact_indices=list(CONTACT_IDS),torque_obs="zero_source",teacher_mask="full_no_dr",
                offline_mask_ablation=True,object_density=25.,object_friction=[.6,.01,.01],
                points_sha256="f02896550d352517e8ff6f1927fb7b0f166ea59b012a524a37191f209fe878ff",
                robot_physics="official_sim2sim_mjcf_unchanged",object_geometry="exact_scaled_OBJ_native_convex_hull",
                source_termination="ported_kinematic_ig_and_contact_plus_independent_guard",
                guard=dict(root_min=.30,tilt_max=70.,joint_excess=.005,force_excess=.05,net_body_force_max=500.),
                pair_label_normal_n=1.,bilateral_dwell_controls=10,
                optimizer_updates=0,training_transitions=0,runtime_authorized=False)

def contract_sha():return h.sha(h.canonical(contract()))

# R1 is a distinct contract; the historical B contract/digest remains unchanged.
R1_MODES=("ORIGINAL","JOINT_AWARE_TARGET","JOINT_AWARE_BRAKE","JOINT_AWARE_RATE")
R1_HORIZON=64
R1_MARGIN=.02  # rad inward; prospective diagnostic, not a modified physical limit
R1_BRAKE_TIME=.05  # seconds of outward-velocity lookahead
R1_SLEW=5.  # rad/s, per-control slew in the rate-only ablation

def r1_contract():
    return dict(schema="IARL_UL2B_MJ_NATIVE_R1",parent=contract_sha(),
                modes=list(R1_MODES),horizon=R1_HORIZON,episodes=16,controls_cap=1024,
                position_margin_rad=R1_MARGIN,brake_lookahead_s=R1_BRAKE_TIME,
                target_slew_rad_s=R1_SLEW,rate_independent_of_brake=True,
                target_update="control_boundary",history="effective_target_div_3; original_raw",
                initial_previous_target="actual_reset_q",replicate_same_reset=True,
                guard=contract()["guard"],optimizer_updates=0,training_transitions=0,
                runtime_authorized=False)

def r1_contract_sha():return h.sha(h.canonical(r1_contract()))

R2_MODES=("SIM_RESET_FULL_OBS","SIM_RESET_MASKED_HISTORY")
R2_DT=1/(60*SUB)
R3_MODE="SIM_RESET_SOURCE_DEMO_REF_POS"
R3_R2_OBS_SHA="75f79a8bc17379bbc15490d72d6042e7fc5f571e6b3786ec75d59a5f97eca4f9"

def r2_contract():
    return dict(schema="IARL_UL2B_MJ_NATIVE_R2",parent=r1_contract_sha(),
        r1_archive_sha256="ac0bc115b168bd1a2d50c9469f830dde2b710f95b27344bdab2519ffdacb9d6f",
        modes=list(R2_MODES),horizon=64,episodes=2,controls_cap=128,
        sim2sim_source="146ddd5f63987f9b41304b368e40f69990e63ec2",
        reset_root_z_offset_m=.01,reset_object_z_offset_m=0.,zero_velocities=True,noise=False,
        physics_dt=R2_DT,control_dt=1/60,substeps=SUB,
        target_mapping="original_3x_raw_no_new_projection",history_second_lookahead="current_q_qd_in_masked_mode",
        teacher_mask="none_in_full; source_sim2sim_in_masked",guard=contract()["guard"],
        optimizer_updates=0,training_transitions=0,runtime_authorized=False)

def r2_contract_sha():return h.sha(h.canonical(r2_contract()))

def r3_contract():
    return dict(r2_contract(),schema="IARL_UL2B_MJ_NATIVE_R3",parent=r2_contract_sha(),
        r2_archive_sha256="4a56c15606dcdbbf46dba0824247a82647913db85b4b7e7e79f3ec9bf312c43b",
        r2_masked_obs_sha256=R3_R2_OBS_SHA,modes=[R3_MODE],episodes=1,controls_cap=64,
        local_reference_body_pos="source_demo_current_body_234_features",
        teacher_mask="source_sim2sim_only",history_second_lookahead="current_q_qd")

def r3_contract_sha():return h.sha(h.canonical(r3_contract()))

R4_MODES=("ISAAC_MECH_REF_VEL_OBJ0","ISAAC_MECH_GROUNDED_ZERO_VEL_OBJ0")
R4_R3_OBS_SHA="c1e9e5d24f6f4ce221522dfeb7d1bb562ec46f55530fbf841020f436561f38d2"
R4_GROUNDED_CLEARANCE_M=1e-4

def r4_contract():
    return dict(schema="IARL_UL2B_MJ_NATIVE_R4",parent=r3_contract_sha(),
        r3_archive_sha256="2563d19d1005a54419d1404af8f0f096b7d7d59aa5ae1df296f8b651e9535346",
        r3_obs_sha256=R4_R3_OBS_SHA,modes=list(R4_MODES),horizon=64,episodes=2,controls_cap=128,
        upstream_source="146ddd5f63987f9b41304b368e40f69990e63ec2",
        physics_dt=DT,control_dt=DT*SUB,substeps=SUB,
        dof_armature=ARMATURE.tolist(),dof_damping=0.,dof_frictionloss=0.,
        reset_object_z_offset_m=0.,grounded_target_foot_clearance_m=R4_GROUNDED_CLEARANCE_M,
        noise=False,target_mapping="original_3x_raw_no_new_projection",
        teacher_mask="full_no_dr",history_second_lookahead="consistent_prev_q_qd",
        guard=contract()["guard"],optimizer_updates=0,training_transitions=0,runtime_authorized=False)

def r4_contract_sha():return h.sha(h.canonical(r4_contract()))

R5_MODES=("ISAAC_MECH_STIFF_LIMIT_REF_VEL","ISAAC_MECH_STIFF_LIMIT_GROUNDED")
R5_JNT_SOLREF=[.003,1.]
R5_JNT_SOLIMP=[.99,.999,.0005,.5,2.]

def r5_contract():
    return dict(r4_contract(),schema="IARL_UL2B_MJ_NATIVE_R5",parent=r4_contract_sha(),
        r4_archive_sha256="6d9816b9211ab7bf4e3e7b3a7563cfb7c1d7cf5b3b56b3f2f9044dcf5b2c7fbb",
        r4_ep0_obs_sha256="d844369a7cbdf5baa49c36f49a3ca097aaed8e1fd053c7d4075a5e7e24f0033b",
        r4_ep1_obs_sha256="e0f2662f9d127a29e05001201f0955d63bf5bd8b1aec8b7e10e644ab0c8a00a9",
        modes=list(R5_MODES),jnt_solref_limit=list(R5_JNT_SOLREF),jnt_solimp_limit=list(R5_JNT_SOLIMP))

def r5_contract_sha():return h.sha(h.canonical(r5_contract()))

R6_MODES=("ISAAC_STIFF_LIMIT_GRF_REF_VEL","ISAAC_STIFF_LIMIT_GRF_GROUNDED")
R6_FOOT_FORCE_MAX=1200.

def r6_contract():
    return dict(r5_contract(),schema="IARL_UL2B_MJ_NATIVE_R6",parent=r5_contract_sha(),
        r5_archive_sha256="fc31e5be8d3c6d162df94d8284df521e40cdf686fe3e8c0263986adc6fd316df",
        modes=list(R6_MODES),
        foot_bodies=[BODY_NAMES[i] for i in FEET],
        guard=dict(contract()["guard"],foot_ground_force_max=R6_FOOT_FORCE_MAX))

def r6_contract_sha():return h.sha(h.canonical(r6_contract()))

R7_MODES=("ISAAC_PELVIS_EXCLUDE_REF_VEL","ISAAC_PELVIS_EXCLUDE_GROUNDED")
R7_PELVIS_HIP_EXCLUDES=tuple(("pelvis_contour_link",f"{s}_hip_{a}_link") for s in ("left","right") for a in ("pitch","roll","yaw"))

def r7_contract():
    return dict(r6_contract(),schema="IARL_UL2B_MJ_NATIVE_R7",parent=r6_contract_sha(),
        r6_archive_sha256="54958a25d98447e61514be22a4ac0404f463ebe5fe332e30412c7748083e6af5",
        modes=list(R7_MODES),
        pelvis_hip_excludes=[list(p) for p in R7_PELVIS_HIP_EXCLUDES],
        exclude_rationale="single_convex_hull_pelvis_contour_vs_isaac_vhacd_5_hulls")

def r7_contract_sha():return h.sha(h.canonical(r7_contract()))

R8_MODES=("ISAAC_TORSO_EXCLUDE_REF_VEL","ISAAC_TORSO_EXCLUDE_GROUNDED")
R8_TORSO_SHOULDER_EXCLUDES=tuple(("torso_link",f"{s}_shoulder_{a}_link") for s in ("left","right") for a in ("pitch","roll","yaw"))
R8_EXCLUDES=R7_PELVIS_HIP_EXCLUDES+R8_TORSO_SHOULDER_EXCLUDES

def r8_contract():
    return dict(r7_contract(),schema="IARL_UL2B_MJ_NATIVE_R8",parent=r7_contract_sha(),
        r7_archive_sha256="6bd64cda91ec51e3bd0f917922c9b788bdf71f442135af8b728e8c9c15180830",
        modes=list(R8_MODES),
        torso_shoulder_excludes=[list(p) for p in R8_TORSO_SHOULDER_EXCLUDES],
        exclude_rationale="single_convex_hull_pelvis_hip_and_adjacent_torso_shoulder_pinch")

def r8_contract_sha():return h.sha(h.canonical(r8_contract()))

R9_MODES=("ISAAC_FULL207_REF_VEL","ISAAC_FULL207_GROUNDED")

def r9_contract():
    return dict(r8_contract(),schema="IARL_UL2B_MJ_NATIVE_R9",parent=r8_contract_sha(),
        r8_archive_sha256="eb8201f0d225f68d09b3e4a9e55aaf893c38e8d43397c040f3460a04ae66b56f",
        modes=list(R9_MODES),horizon=HORIZON,episodes=2,controls_cap=2*HORIZON,
        journal_cap_bytes=32*1024**2)

def r9_contract_sha():return h.sha(h.canonical(r9_contract()))

def mapped_target(mode,raw,q,qd,previous,lim):
    """Pure position treatment; no changes to actual joint state, gains or caps.
    Dynamic prediction is an empirical braking heuristic, not a viability proof.
    """
    raw,q,qd,previous,lim=map(lambda x:np.asarray(x,dtype=np.float64),(raw,q,qd,previous,lim))
    need(mode in R1_MODES and raw.shape==q.shape==qd.shape==previous.shape==(29,)
         and lim.shape==(29,2) and np.all(lim[:,1]-lim[:,0]>2*R1_MARGIN)
         and all(np.isfinite(v).all() for v in (raw,q,qd,previous,lim)),"R1_MAP_ABI")
    if mode=="ORIGINAL":return raw.copy()
    lo,hi=lim[:,0]+R1_MARGIN,lim[:,1]-R1_MARGIN
    target=np.clip(raw,lo,hi)
    if mode=="JOINT_AWARE_BRAKE":
        # Pull the target back from the approaching edge before contact.
        # Bound asymmetric inward distance using measured outward velocity.
        upper=np.maximum(lo,hi-R1_BRAKE_TIME*np.maximum(qd,0.))
        lower=np.minimum(hi,lo+R1_BRAKE_TIME*np.maximum(-qd,0.))
        target=np.clip(target,lower,upper)
        at_upper=(hi-q)<=R1_BRAKE_TIME*np.maximum(qd,0.)
        at_lower=(q-lo)<=R1_BRAKE_TIME*np.maximum(-qd,0.)
        target=np.where(at_upper&(qd>0.),np.minimum(target,q-R1_BRAKE_TIME*qd),target)
        target=np.where(at_lower&(qd<0.),np.maximum(target,q-R1_BRAKE_TIME*qd),target)
        target=np.clip(target,lo,hi)
    elif mode=="JOINT_AWARE_RATE":
        # Starting outside the soft margin is possible. Hard physical range
        # takes priority; otherwise limit the change relative to previous target.
        reach=R1_SLEW*DT*SUB
        target=np.clip(np.clip(target,previous-reach,previous+reach),lim[:,0],lim[:,1])
    return target

def need(ok,label):
    if not ok:raise RuntimeError("UL2B_"+label)

def qmul(q,r):
    q,r=np.asarray(q),np.asarray(r);a,b=q[...,:3],r[...,:3];w,v=q[...,3:],r[...,3:]
    return np.concatenate((w*b+v*a+np.cross(a,b),w*v-np.sum(a*b,axis=-1,keepdims=True)),axis=-1)
def qinv(q):return np.asarray(q)*np.array([-1,-1,-1,1],dtype=np.float32)
def qnorm(q):return q/np.linalg.norm(q,axis=-1,keepdims=True)
def rotate(q,x):
    q=np.asarray(q);x=np.asarray(x);a=q[...,:3];w=q[...,3:]
    t=2*np.cross(a,x)
    return x+w*t+np.cross(a,t)
def heading(q):
    v=rotate(q,np.array([1,0,0],np.float32));a=np.arctan2(v[1],v[0])/2
    return np.array([0,0,np.sin(a),np.cos(a)],np.float32)
def tan(q):
    return np.concatenate((rotate(q,np.array([1,0,0],np.float32)),rotate(q,np.array([0,0,1],np.float32))),axis=-1)
def relative_rot(q,ref,H):
    return tan(qmul(qmul(qinv(H),qnorm(qmul(qinv(ref),q))),H))
def object_world(v,points):return rotate(v[74:78],points)+v[71:74]
def nearest(body,points):
    dis=body[:,None,:]-points[None,:,:]
    return dis[np.arange(39),np.argmin(np.sum(dis*dis,axis=-1),axis=1)]
def graph(v,points):
    d=rotate(qinv(heading(v[3:7])),nearest(v[84:201].reshape(39,3),object_world(v,points)))
    mag=np.linalg.norm(d,axis=1,keepdims=True)
    return (d/(mag+1e-6)*np.exp(-5*mag)).reshape(-1)
def contact_labels(net):return (np.abs(net).sum(axis=-1)>.1).astype(np.float32)

def observation(v,net,ref1,ref16,action,prev_q,prev_qd,points,*,sim2sim=False,source_ref_pos=False):
    """Pure full-observation port of pinned retarget teacher; same history for both lookaheads."""
    need(not source_ref_pos or sim2sim,"R3_SOURCE_DEMO_MODE")
    v=np.asarray(v,np.float32);net=np.asarray(net,np.float32)
    need(v.shape==(630,) and net.shape==(39,3) and np.isfinite(v).all() and np.isfinite(net).all(),"OBS_STATE")
    b=v[84:201].reshape(39,3);q=v[201:357].reshape(39,4);vel=v[357:474].reshape(39,3);ang=v[474:591].reshape(39,3)
    H=heading(q[0]);g=qinv(H); contact=contact_labels(net)
    sel=np.zeros(39,np.float32);sel[list(CONTACT_IDS)]=1
    nowig=graph(v,points)
    def pack(ref,history_q,history_qd):
        ref=np.asarray(ref,np.float32);bp=ref[84:201].reshape(39,3);br=ref[201:357].reshape(39,4)
        Hobj=heading(v[3:7]);go=qinv(Hobj)
        prop=[b[0,2:3],rotate(g,b-b[0])[1:],tan(qmul(g,q)),rotate(g,vel),rotate(g,ang),contact*sel,
              rotate(g,bp-b),relative_rot(q,br,H),(ref[591:630]-contact)*sel,rotate(g,(b if source_ref_pos else bp)-b[0]),
              tan(qmul(g,br)),rotate(g,ref[357:474].reshape(39,3)-vel),rotate(g,ref[474:591].reshape(39,3)-ang),
              action,v[13:42],v[42:71],np.zeros(29,np.float32),history_q,history_qd]
        obj=[rotate(go,v[78:81]),rotate(go,v[81:84]),rotate(go,ref[71:74]-v[71:74]),
             relative_rot(v[74:78],ref[74:78],Hobj),rotate(go,ref[78:81]-v[78:81]),rotate(go,ref[81:84]-v[81:84])]
        a=np.concatenate([np.asarray(x).reshape(-1) for x in prop]);b0=np.concatenate([np.asarray(x).reshape(-1) for x in obj])
        need(a.shape==(1771,) and b0.shape==(21,),"OBS_LAYOUT")
        return np.concatenate((a,b0,nowig,graph(ref,points)-nowig))
    result=np.concatenate((pack(ref1,prev_q,prev_qd),
        pack(ref16,v[13:42] if sim2sim else prev_q,v[42:71] if sim2sim else prev_qd))).astype(np.float32)
    if sim2sim:result=masked_ablation(result)
    need(result.shape==(4052,) and np.isfinite(result).all(),"OBS_ABI")
    return result

def masked_ablation(obs):
    # Source-inspired mask only; not a claim of exact original demo due to its reference/history differences.
    out=obs.copy()
    for k in (0,2026):
        out[k+583:k+622]=0  # contact
        out[k+973:k+1012]=0 # diff contact
        out[k+1771:k+2026]=0
    return out

def actor64(model,norm,obs):
    """Separate double precision actor forward, used only for readback/parity."""
    z=np.clip((np.asarray(obs,dtype=np.float64)-norm["running_mean"])/np.sqrt(norm["running_var"]+1e-5),-5,5)
    for i in (0,2,4):
        p="a2c_network.actor_mlp.%d"%i
        z=np.maximum(model[p+".weight"].astype(np.float64)@z+model[p+".bias"],0)
    return np.clip(model["a2c_network.mu.weight"].astype(np.float64)@z+model["a2c_network.mu.bias"],-1,1)

def source_stop(v,net,ref,points,miss,frame):
    # Source reward's actual reset criteria, not a reconstructed reward or a training objective.
    bp=v[84:201].reshape(39,3);rp=ref[84:201].reshape(39,3).copy()
    rp[[2,5],2]+=np.linalg.norm(ref[357:474].reshape(39,3)[[2,5],:2],axis=1)*.1
    op=object_world(v,points);rop=object_world(ref,points)
    ig=bp[:,None,:]-op[None,:,:];rig=rp[:,None,:]-rop[None,:,:]
    diff=np.linalg.norm(ig-rig,axis=-1)
    kin=max(np.linalg.norm(bp-rp,axis=1).max(),np.linalg.norm(op-rop,axis=1).max())
    igr=max((diff/np.maximum(np.linalg.norm(ig,axis=-1),.5)).max(),(diff/np.maximum(np.linalg.norm(rig,axis=-1),.5)).max())
    missing=(ref[591:630][list(HANDS)]>.1)&(contact_labels(net)[list(HANDS)]==0)
    miss=(miss+missing)*missing
    reason=None
    if frame>20:
        if kin>.5 or igr>1:reason="SOURCE_KINEMATIC_IG"
        elif np.any(miss>20):reason="SOURCE_CONTACT_DWELL"
    return reason,miss,dict(kinematic_max_m=float(kin),ig_ratio_max=float(igr),missing_hand_controls=miss.tolist())

def pinned_material(args,plan,*,native=True):
    from . import native_eval as n
    material=n.ul_inputs(args,plan,native=native);u=args.ul_source.resolve()
    for name,blob in PINS.items():h.pinned(u/name,blob)
    # Source constants and body order verified by AST from official files.
    obs_source=(u/"ultra/utils/obs.py").read_bytes()
    need(h.literal_assignment(obs_source,"human_body_names")==list(BODY_NAMES),"BODY_ORDER")
    robot_source=(u/"ultra/sim2sim_teacher.py").read_text()
    need("scaled_actions = raw_action * 3.0" in robot_source and "self.torque_limits.astype(np.float32) * 0.8" in robot_source,"PD_SOURCE")
    src=(u/"ultra/env/tasks/humanoid_g1.py").read_bytes()
    need(np.allclose(h.literal_assignment(src,"stiffness"),KP,rtol=0,atol=1e-5)
         and np.allclose(h.literal_assignment(src,"damping"),KD,rtol=0,atol=1e-5)
         and np.allclose(h.literal_assignment(src,"armature"),ARMATURE,rtol=0,atol=1e-6),"PD_GAINS")
    if getattr(args,"phase",None) in ("ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9"):
        urdf_root=ET.fromstring((u/"ultra/data/assets/g1/g1_29dof.urdf").read_bytes())
        need(all(j.find("dynamics") is None for j in urdf_root.findall("joint") if j.get("type")=="revolute"),"URDF_ZERO_DYNAMICS")
    return material

def build_model(args,material):
    import mujoco as mj
    import trimesh
    need(mj.__version__=="3.2.7" and trimesh.__version__=="4.5.3","DEPENDENCY_VERSIONS")
    u=args.ul_source.resolve();robot=u/"ultra/data/assets/g1/g1_29dof.xml";x=ET.parse(robot).getroot()
    x.find("compiler").attrib.pop("meshdir",None)
    for e in x.findall(".//asset/mesh"):
        p=robot.parent/"meshes"/e.get("file");need(str(p.relative_to(u)) in PINS,"MESH_PIN");e.set("file",str(p))
    # Official MuJoCo robot model; exact scaled OMOMO asset (not the generic smallbox.xml).
    opath=u/"ultra/data/assets/objects/diverse"/OBJECT/(OBJECT+".obj")
    ET.SubElement(x.find("asset"),"mesh",dict(name="ul2b_object_mesh",file=str(opath),scale="1 1 1"))
    b=ET.SubElement(x.find("worldbody"),"body",dict(name=OBJECT,pos="0 0 0.9"))
    ET.SubElement(b,"freejoint",dict(name="ul2b_object_free"))
    ET.SubElement(b,"geom",dict(name="ul2b_object_geom",type="mesh",mesh="ul2b_object_mesh",contype="1",conaffinity="1",
                  density="25",friction="0.6 0.01 0.01",solimp="0.99 0.99 0.01",solref="0.01 1"))
    clip,model,norm,amp,order,lim,eff=material
    phase=getattr(args,"phase",None);r9=phase=="ul2b-r9";r8=phase in ("ul2b-r8","ul2b-r9");r7=phase in ("ul2b-r7","ul2b-r8","ul2b-r9");r6=phase in ("ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r5=phase in ("ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r4=phase in ("ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9")
    dt=R2_DT if phase in ("ul2b-r2","ul2b-r3") else DT
    if dt!=DT:x.find("option").set("timestep",repr(dt))
    if r5:
        sr=" ".join(repr(v) for v in R5_JNT_SOLREF);si=" ".join(repr(v) for v in R5_JNT_SOLIMP)
        order_set=set(order)
        jels=[je for je in x.findall(".//worldbody//joint") if je.get("name") in order_set]
        need(len(jels)==29,"R5_JOINT_COUNT")
        for je in jels:je.set("solreflimit",sr);je.set("solimplimit",si)
    excl_pairs=R8_EXCLUDES if r8 else R7_PELVIS_HIP_EXCLUDES if r7 else ()
    if excl_pairs:
        ce=x.find("contact")
        if ce is None:ce=ET.SubElement(x,"contact")
        for b1,b2 in excl_pairs:
            ET.SubElement(ce,"exclude",dict(body1=b1,body2=b2))
    xml=ET.tostring(x,encoding="unicode");m=mj.MjModel.from_xml_string(xml)
    ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,k) for k in BODY_NAMES]);obj=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,OBJECT)
    jids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,k) for k in order]);jpos=m.jnt_qposadr[jids];jvel=m.jnt_dofadr[jids]
    root=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,"pelvis");obji=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,"ul2b_object_free")
    need((m.nq,m.nv,m.nu,m.nbody)==(43,41,29,41) and set(ids)==set(range(1,40)) and obj==40 and np.all(jids>0),"MODEL_ABI")
    need(root==0 and obji==30 and np.array_equal(jpos,np.arange(7,36)) and np.array_equal(jvel,np.arange(6,35)),"JOINT_ADDRESS")
    need(np.array_equal(m.actuator_trnid[:,0],jids) and np.allclose(m.actuator_gear[:,0],1) and np.allclose(m.actuator_gear[:,1:],0)
         and np.allclose(m.actuator_gainprm[:,0],1) and np.allclose(m.actuator_biasprm,0),"MOTOR_ABI")
    native_lim=m.jnt_range[jids];cap=eff*.8
    need(np.allclose(native_lim,lim,rtol=0,atol=5e-6) and np.allclose(m.jnt_actfrcrange[jids,1],eff,rtol=0,atol=1e-6)
         and np.all(m.jnt_limited[jids]) and np.all(m.jnt_actfrclimited[jids]) and np.all(m.actuator_ctrllimited)
         and np.all(m.actuator_ctrlrange[:,1]>=cap) and np.all(m.actuator_ctrlrange[:,0]<=-cap)
         and m.opt.timestep==dt and m.opt.gravity[2]==-9.81,"NATIVE_LIMITS_CLOCK")
    if r4:
        m.dof_armature[jvel]=ARMATURE.astype(np.float64)
        m.dof_damping[jvel]=0.
        m.dof_frictionloss[jvel]=0.
        mj.mj_setConst(m,mj.MjData(m))
        need(np.allclose(m.dof_armature[jvel],ARMATURE,rtol=0,atol=1e-7)
             and np.all(m.dof_damping[jvel]==0) and np.all(m.dof_frictionloss[jvel]==0),"R4_ISAAC_JOINT_MECHANICS")
        if r5:
            need(np.allclose(m.jnt_solref[jids],R5_JNT_SOLREF,rtol=0,atol=1e-9)
                 and np.allclose(m.jnt_solimp[jids],R5_JNT_SOLIMP,rtol=0,atol=1e-9),"R5_STIFF_LIMIT_SOLVER")
        if excl_pairs:
            exp_sigs=sorted(min(a,b)*65536+max(a,b) for a,b in
                            ((int(mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,b1)),int(mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,b2)))
                             for b1,b2 in excl_pairs))
            need(m.nexclude==len(excl_pairs) and sorted(int(v) for v in m.exclude_signature)==exp_sigs,"R7_PELVIS_HIP_EXCLUDES_COMPILED")
    mesh=trimesh.load(opath,process=False,force="mesh");points,_=trimesh.sample.sample_surface_even(mesh,count=256,seed=2024)
    need(0<len(points)<=256,"SURFACE_POINTS")
    points=(points-np.mean(mesh.vertices,axis=0)).astype(np.float32)
    if len(points)<256:points=np.concatenate((points,points[:256-len(points)]))
    need(points.shape==(256,3) and np.isfinite(points).all() and m.body_mass[obj]>0 and h.sha(points.astype("<f4").tobytes())==contract()["points_sha256"],"OBJECT_MASS_POINTS")
    # Explicit geom→body IDs used to replay pair forces, not name or net-force guess.
    lookup={int(b):i for i,b in enumerate(ids)}
    gbody=[lookup.get(int(v),39 if int(v)==obj else -1) for v in m.geom_bodyid]
    need(all(x>=-1 for x in gbody) and sum(v==39 for v in gbody)==1,"GEOM_MAP")
    hand_geoms=[i for i,b in enumerate(gbody) if b in HANDS and m.geom_contype[i]!=0]
    need(len(hand_geoms)==2,"HAND_COLLISION_GEOMETRY")
    r4_meta={}
    if r4:
        ground_gid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"ground")
        foot_gids=[i for i,b in enumerate(gbody) if b in (6,7,13,14) and (m.geom_contype[i]!=0 or m.geom_conaffinity[i]!=0)]
        need(ground_gid>=0 and len(foot_gids)>=2,"R4_FOOT_GEOMS")
        d0=mj.MjData(m);reset(mj,m,d0,clip,jpos,jvel,native_lim,r4_mode=R4_MODES[0]);fromto=np.zeros(6,np.float64)
        foot_clear=min(float(mj.mj_geomDistance(m,d0,int(ground_gid),int(g),1.,fromto)) for g in foot_gids)
        need(0.<foot_clear<.05,"R4_INITIAL_FOOT_CLEARANCE")
        grounded_offset=-(foot_clear-R4_GROUNDED_CLEARANCE_M)
        reset(mj,m,d0,clip,jpos,jvel,native_lim,r4_mode=R4_MODES[1],grounded_offset=grounded_offset)
        grounded_clear=min(float(mj.mj_geomDistance(m,d0,int(ground_gid),int(g),1.,fromto)) for g in foot_gids)
        need(5e-5<=grounded_clear<=2e-4 and not contacts(mj,m,d0,gbody)[0],"R4_GROUNDED_FOOT_CLEARANCE")
        r4_meta=dict(dof_frictionloss=m.dof_frictionloss[jvel].tolist(),
                     initial_foot_clearance_m=foot_clear,grounded_root_z_offset_m=float(grounded_offset),
                     grounded_foot_clearance_m=grounded_clear,
                     **(dict(jnt_solref_limit=m.jnt_solref[jids].tolist(),jnt_solimp_limit=m.jnt_solimp[jids].tolist()) if r5 else {}),
                     **(dict(pelvis_hip_excludes=[list(p) for p in R7_PELVIS_HIP_EXCLUDES]) if r7 else {}),
                     **(dict(torso_shoulder_excludes=[list(p) for p in R8_TORSO_SHOULDER_EXCLUDES]) if r8 else {}))
    inv=dict(mujoco=mj.__version__,trimesh=trimesh.__version__,model_sha256=h.sha(xml.encode()),body_names=list(BODY_NAMES),
             geom_body=gbody,geom_names=[m.geom(i).name for i in range(m.ngeom)],joint_names=order,joint_ranges=native_lim.tolist(),
             effort=eff.tolist(),kp=KP.tolist(),kd=KD.tolist(),object_mass=float(m.body_mass[obj]),object_inertia=m.body_inertia[obj].tolist(),
             object_com=m.body_ipos[obj].tolist(),object_points_sha256=h.sha(points.astype("<f4").tobytes()),physics_dt=dt,
             robot_mass=float(m.body_mass[ids].sum()),dof_damping=m.dof_damping[jvel].tolist(),dof_armature=m.dof_armature[jvel].tolist(),
             body_mass=m.body_mass[ids].tolist(),object=OBJECT,hand_geoms=hand_geoms,control_dt=dt*SUB,object_geom=int(gbody.index(39)),**r4_meta)
    return mj,m,ids,obj,jpos,jvel,points,inv,xml

def pose_state(mj,m,d,ids,obj,jpos,jvel,net):
    # mj_jacBody is body-frame origin (not COM); Isaac frame 39 body poses/order.
    b=np.concatenate((ids,[obj]));p=d.xpos[b];rot=d.xquat[b][:,[1,2,3,0]]
    lv=[];av=[]
    for i in b:
        jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mj.mj_jacBody(m,d,jp,jr,int(i))
        lv.append(jp@d.qvel);av.append(jr@d.qvel)
    lv=np.asarray(lv);av=np.asarray(av)
    r=np.concatenate((p[0],rot[0],lv[0],av[0],d.qpos[jpos],d.qvel[jvel],p[-1],rot[-1],lv[-1],av[-1],
                      p[:-1].ravel(),rot[:-1].ravel(),lv[:-1].ravel(),av[:-1].ravel(),np.any(np.abs(net)>.1,axis=1))).astype(np.float32)
    need(r.shape==(630,) and np.isfinite(r).all(),"ACTUAL_STATE")
    return r

def reset(mj,m,d,clip,jpos,jvel,lim,*,sim_reset=False,r4_mode=None,grounded_offset=0.):
    need(not (sim_reset and r4_mode is not None),"RESET_MODE_CONFLICT")
    ref=clip[0]
    mj.mj_resetData(m,d)
    d.qpos[:3]=ref[:3];d.qpos[3:7]=ref[3:7][[3,0,1,2]]
    d.qvel[:3]=ref[7:10];d.qvel[3:6]=rotate(qinv(ref[3:7]),ref[10:13])
    d.qpos[jpos]=np.clip(ref[13:42],lim[:,0],lim[:,1]);d.qvel[jvel]=ref[42:71]
    d.qpos[36:39]=ref[71:74];d.qpos[38]+=.1;d.qpos[39:43]=ref[74:78][[3,0,1,2]]
    d.qvel[35:38]=ref[78:81];d.qvel[38:41]=rotate(qinv(ref[74:78]),ref[81:84])
    if sim_reset:
        d.qpos[2]+=.01;d.qpos[38]=ref[73];d.qvel[:]=0.
    elif r4_mode is not None:
        need(r4_mode in R4_MODES+R5_MODES+R6_MODES+R7_MODES+R8_MODES+R9_MODES and math.isfinite(grounded_offset),"R4_RESET_MODE")
        d.qpos[38]=ref[73]
        if r4_mode in (R4_MODES[1],R5_MODES[1],R6_MODES[1],R7_MODES[1],R8_MODES[1],R9_MODES[1]):
            need(-.05<=grounded_offset<0.,"R4_GROUNDED_OFFSET")
            d.qpos[2]+=grounded_offset;d.qvel[:]=0.
    d.ctrl[:]=0.;mj.mj_forward(m,d)
    need(d.time==0 and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),"RESET")

def reset_reference_matches(v,ref,lim,sim_reset=False,*,r4_mode=None,grounded_offset=0.):
    need(not (sim_reset and r4_mode is not None),"RESET_MATCH_CONFLICT")
    root=ref[:13].copy();obj=ref[71:84].copy();qvel=ref[42:71]
    if sim_reset:
        root[2]+=.01;root[7:13]=0.;obj[7:13]=0.;qvel=np.zeros(29)
    elif r4_mode is not None:
        need(r4_mode in R4_MODES+R5_MODES+R6_MODES+R7_MODES+R8_MODES+R9_MODES and math.isfinite(grounded_offset),"R4_RESET_MATCH_MODE")
        if r4_mode in (R4_MODES[1],R5_MODES[1],R6_MODES[1],R7_MODES[1],R8_MODES[1],R9_MODES[1]):
            need(-.05<=grounded_offset<0.,"R4_GROUNDED_MATCH_OFFSET")
            root[2]+=grounded_offset;root[7:13]=0.;obj[7:13]=0.;qvel=np.zeros(29)
    else:obj[2]+=.1
    return (np.allclose(v[:13],root,atol=1e-4,rtol=0)
        and np.allclose(v[13:42],np.clip(ref[13:42],lim[:,0],lim[:,1]),atol=1e-5,rtol=0)
        and np.allclose(v[42:71],qvel,atol=1e-5,rtol=0)
        and np.allclose(v[71:74],obj[:3],atol=1e-5,rtol=0)
        and np.allclose(v[74:84],obj[3:13],atol=1e-4,rtol=0))

def contact_summary(records,gbody):
    net=np.zeros((40,3));pair=np.zeros(2);floor=0.;other=0.
    for row in records:
        g1,g2,f,world=row
        need(type(g1)==int and type(g2)==int and 0<=g1<len(gbody) and 0<=g2<len(gbody) and g1!=g2 and math.isfinite(f) and f>=0,"CONTACT_RECORD")
        world=np.asarray(world);need(world.shape==(3,) and np.isfinite(world).all() and np.linalg.norm(world)+1e-6>=f,"CONTACT_VECTOR")
        b1,b2=gbody[g1],gbody[g2]
        if b1>=0:net[b1]-=world
        if b2>=0:net[b2]+=world
        if 39 in (b1,b2):
            b=b2 if b1==39 else b1
            if b in HANDS:pair[HANDS.index(b)]+=f
            elif b==-1:floor+=f
            else:other+=f
    return net,pair,floor,other

def contacts(mj,m,d,gbody):
    records=[];tmp=np.zeros(6)
    for i in range(d.ncon):
        c=d.contact[i]
        if c.efc_address<0:continue
        mj.mj_contactForce(m,d,i,tmp)
        need(np.isfinite(tmp).all() and tmp[0]>=-1e-8,"CONTACT_FORCE")
        records.append([int(c.geom1),int(c.geom2),float(max(0,tmp[0])),(c.frame.reshape(3,3).T@tmp[:3]).tolist()])
    return records,contact_summary(records,gbody)

def guard(root,q,lim,torque,cap,net,*,foot_force_max=None):
    from . import native_eval as n
    tilt=n.tilt_deg(root[3:7],xyzw=True)
    reason,gap,force=n.violation("ul2",root[2],tilt,q,lim,torque,cap)
    norms=np.linalg.norm(net,axis=1)
    if foot_force_max is None:
        if norms.max()>500:reason=reason or "NET_FORCE_CAP"
    else:
        non_foot=np.delete(norms,FEET)
        if non_foot.max()>500 or norms[list(FEET)].max()>foot_force_max:reason=reason or "NET_FORCE_CAP"
    return reason,gap,force,tilt

def r3_archived_actor_preview(args,model,norm,order,lim,eff):
    """Compare only 234 observation components on exact R2 masked prestates.
    This is teacher-forward evidence, NOT a counterfactual physics rollout.
    """
    from . import native_eval as n
    path=n.slot_path(args.output_root,"ul2b-r2")/"episode_01"/"observations.npz"
    need(path.is_file() and n.raw_sha(path)==R3_R2_OBS_SHA,"R3_RETAINED_R2_OBS_PIN")
    with np.load(path,allow_pickle=False) as z:
        obs=z["obs"];saved=z["action"];pre=z["pre_state"]
    need(obs.shape==(8,4052) and saved.shape==(8,29) and pre.shape==(8,630)
         and all(x.dtype==np.float32 and np.isfinite(x).all() for x in (obs,saved,pre)),"R3_RETAINED_R2_ABI")
    fixed=obs.copy()
    for off in (0,2026):
        fixed[:,off+1012:off+1015]=0.
        fixed[:,off+1015:off+1129]=obs[:,off+1:off+115]
    original=np.stack([h.forward(model,norm,o[None])[1][0] for o in obs])
    new=np.stack([h.forward(model,norm,o[None])[1][0] for o in fixed])
    need(np.allclose(original,saved,atol=2e-6,rtol=0),"R3_RETAINED_R2_ACTOR_REPLAY")
    parity=max(float(np.max(np.abs(a-actor64(model,norm,o)))) for a,o in zip(new,fixed))
    need(parity<=2e-4,"R3_NEW_ACTOR_REPLAY")
    target_old=3.*original.astype(float);target_new=3.*new.astype(float)
    q=pre[:,13:42];qd=pre[:,42:71]
    torque_old=(target_old-q)*KP-qd*KD;torque_new=(target_new-q)*KP-qd*KD
    joint_ids=[order.index(x) for x in ("waist_pitch_joint","waist_roll_joint")]
    def excess(t):return float(max(0.,np.max(lim[:,0]-t),np.max(t-lim[:,1])))
    return dict(archive_obs_sha256=R3_R2_OBS_SHA,controls=8,changed_feature_count=234,
        old_actor_max_abs=float(np.max(np.abs(original-saved))),new_actor64_max_abs=parity,
        action_delta_rms_by_control=np.sqrt(np.mean((new-original)**2,axis=1)).tolist(),
        target_excess_rad_before=excess(target_old),target_excess_rad_after=excess(target_new),
        waist_joints=[order[i] for i in joint_ids],waist_target_before=target_old[:,joint_ids].tolist(),
        waist_target_after=target_new[:,joint_ids].tolist(),
        waist_applied_pd_estimate_before=np.clip(torque_old,-eff*.8,eff*.8)[:,joint_ids].tolist(),
        waist_applied_pd_estimate_after=np.clip(torque_new,-eff*.8,eff*.8)[:,joint_ids].tolist(),
        counterfactual_physics=False)

def r4_archived_actor_preview(args,model,norm,order,lim,eff,points,clip):
    """Compare unmasked full teacher obs vs archived R3 masked source-demo obs on R3 prestates.
    Teacher-forward evidence only, NOT a counterfactual physics rollout.
    """
    from . import native_eval as n
    path=n.slot_path(args.output_root,"ul2b-r3")/"episode_00"/"observations.npz"
    need(path.is_file() and n.raw_sha(path)==R4_R3_OBS_SHA,"R4_RETAINED_R3_OBS_PIN")
    with np.load(path,allow_pickle=False) as z:
        obs=z["obs"];saved=z["action"];pre=z["pre_state"];pre_net=z["pre_net"]
    need(obs.shape==(8,4052) and saved.shape==(8,29) and pre.shape==(8,630) and pre_net.shape==(8,39,3)
         and all(x.dtype==np.float32 and np.isfinite(x).all() for x in (obs,saved,pre,pre_net)),"R4_RETAINED_R3_ABI")
    original=np.stack([h.forward(model,norm,o[None])[1][0] for o in obs])
    need(np.allclose(original,saved,atol=2e-6,rtol=0),"R4_RETAINED_R3_ACTOR_REPLAY")
    prev_q=np.zeros(29,np.float32);prev_qd=prev_q.copy();last_act=prev_q.copy();full_obs=[]
    for k in range(8):
        full_obs.append(observation(pre[k],pre_net[k],clip[k+1],clip[k+16],last_act,prev_q,prev_qd,points,sim2sim=False))
        prev_q=pre[k,13:42].copy();prev_qd=pre[k,42:71].copy();last_act=saved[k].copy()
    full_obs=np.stack(full_obs)
    new=np.stack([h.forward(model,norm,o[None])[1][0] for o in full_obs])
    parity=max(float(np.max(np.abs(a-actor64(model,norm,o)))) for a,o in zip(new,full_obs))
    need(parity<=2e-4,"R4_NEW_ACTOR_REPLAY")
    target_old=3.*original.astype(float);target_new=3.*new.astype(float)
    q=pre[:,13:42];qd=pre[:,42:71]
    torque_old=(target_old-q)*KP-qd*KD;torque_new=(target_new-q)*KP-qd*KD
    joint_ids=[order.index(x) for x in ("waist_pitch_joint","waist_roll_joint")]
    def excess(t):return float(max(0.,np.max(lim[:,0]-t),np.max(t-lim[:,1])))
    return dict(archive_obs_sha256=R4_R3_OBS_SHA,controls=8,
        changed_feature_count=int(np.any(np.abs(full_obs-obs)>1e-8,axis=0).sum()),
        old_actor_max_abs=float(np.max(np.abs(original-saved))),new_actor64_max_abs=parity,
        action_delta_rms_by_control=np.sqrt(np.mean((new-original)**2,axis=1)).tolist(),
        target_excess_rad_before=excess(target_old),target_excess_rad_after=excess(target_new),
        waist_joints=[order[i] for i in joint_ids],waist_target_before=target_old[:,joint_ids].tolist(),
        waist_target_after=target_new[:,joint_ids].tolist(),
        waist_applied_pd_estimate_before=np.clip(torque_old,-eff*.8,eff*.8)[:,joint_ids].tolist(),
        waist_applied_pd_estimate_after=np.clip(torque_new,-eff*.8,eff*.8)[:,joint_ids].tolist(),
        counterfactual_physics=False)

def preflight(args,plan,*,native=True):
    mat=pinned_material(args,plan,native=native)
    pack=build_model(args,mat);mj,m,ids,obj,jpos,jvel,points,inv,xml=pack
    phase=getattr(args,"phase",None)
    r2=phase in ("ul2b-r2","ul2b-r3");r3=phase=="ul2b-r3";r4=phase=="ul2b-r4";r5=phase=="ul2b-r5";r6=phase=="ul2b-r6";r7=phase=="ul2b-r7";r8=phase=="ul2b-r8";r9=phase=="ul2b-r9"
    d=mj.MjData(m)
    mode_gnd=R9_MODES[1] if r9 else R8_MODES[1] if r8 else R7_MODES[1] if r7 else R6_MODES[1] if r6 else R5_MODES[1] if r5 else R4_MODES[1] if r4 else None
    reset(mj,m,d,mat[0],jpos,jvel,np.asarray(inv["joint_ranges"]),sim_reset=r2,
          r4_mode=mode_gnd,grounded_offset=inv.get("grounded_root_z_offset_m",0.))
    _,(net,pair,floor,other)=contacts(mj,m,d,inv["geom_body"])
    v=pose_state(mj,m,d,ids,obj,jpos,jvel,net[:39])
    clip,model,norm,_,order,lim,eff=mat
    need(reset_reference_matches(v,clip[0],lim,r2,r4_mode=mode_gnd,
         grounded_offset=inv.get("grounded_root_z_offset_m",0.)),"RESET_REFERENCE")
    zeros=np.zeros(29,np.float32)
    need(guard(v[:13],v[13:42],np.asarray(inv["joint_ranges"]),zeros,eff*.8,net,foot_force_max=R6_FOOT_FORCE_MAX if (r6 or r7 or r8 or r9) else None)[0] is None,"PRECHECK_RESET_GUARD")
    obs=observation(v,net[:39],clip[1],clip[16],zeros,zeros,zeros,points)
    action=h.forward(model,norm,obs[None])[1][0]
    error=float(np.max(np.abs(action-actor64(model,norm,obs))))
    need(error<=2e-4 and d.time==0,"PRECHECK_ACTOR")
    masked=h.forward(model,norm,masked_ablation(obs)[None])[1][0]
    if r2:
        masked_obs=observation(v,net[:39],clip[1],clip[16],zeros,zeros,zeros,points,sim2sim=True,source_ref_pos=r3)
        masked=h.forward(model,norm,masked_obs[None])[1][0]
        error=max(error,float(np.max(np.abs(masked-actor64(model,norm,masked_obs)))))
        need(error<=2e-4,"R2_MASKED_PRECHECK_ACTOR")
    return dict(compiled=inv,preview_actor_max_abs=error,masked_action_delta_rms=float(np.sqrt(np.mean((action-masked)**2))),
                native_controls=0,optimizer_updates=0,physics_substeps=0,model_compiled=True,
                **(dict(reset_velocity_max=float(np.abs(d.qvel).max()),
                    root_z_offset_m=float(v[2]-clip[0,2]),object_z_offset_m=float(v[73]-clip[0,73]),
                    r2_observation_modes=[R3_MODE] if r3 else list(R2_MODES),exact_control_dt=float(m.opt.timestep*SUB)) if r2 else {}),
                **(dict(archived_actor_preview=r3_archived_actor_preview(args,model,norm,order,lim,eff)) if r3 else {}),
                **(dict(r4_modes=list(R4_MODES),isaac_armature_verified=True,
                    grounded_root_z_offset_m=inv["grounded_root_z_offset_m"],
                    initial_foot_clearance_m=inv["initial_foot_clearance_m"],
                    grounded_foot_clearance_m=inv["grounded_foot_clearance_m"],
                    archived_actor_preview=r4_archived_actor_preview(args,model,norm,order,lim,eff,points,clip)) if r4 else {}),
                **(dict(r5_modes=list(R5_MODES),isaac_armature_verified=True,stiff_limit_solver_verified=True,
                    jnt_solref_limit=R5_JNT_SOLREF,jnt_solimp_limit=R5_JNT_SOLIMP,
                    grounded_root_z_offset_m=inv["grounded_root_z_offset_m"],
                    initial_foot_clearance_m=inv["initial_foot_clearance_m"],
                    grounded_foot_clearance_m=inv["grounded_foot_clearance_m"]) if r5 else {}),
                **(dict(r6_modes=list(R6_MODES),isaac_armature_verified=True,stiff_limit_solver_verified=True,
                    jnt_solref_limit=R5_JNT_SOLREF,jnt_solimp_limit=R5_JNT_SOLIMP,
                    foot_ground_force_max_N=R6_FOOT_FORCE_MAX,non_foot_net_force_max_N=500.,
                    grounded_root_z_offset_m=inv["grounded_root_z_offset_m"],
                    initial_foot_clearance_m=inv["initial_foot_clearance_m"],
                    grounded_foot_clearance_m=inv["grounded_foot_clearance_m"]) if r6 else {}),
                **(dict(r7_modes=list(R7_MODES),isaac_armature_verified=True,stiff_limit_solver_verified=True,
                    jnt_solref_limit=R5_JNT_SOLREF,jnt_solimp_limit=R5_JNT_SOLIMP,
                    foot_ground_force_max_N=R6_FOOT_FORCE_MAX,non_foot_net_force_max_N=500.,
                    pelvis_hip_excludes=inv["pelvis_hip_excludes"],
                    grounded_root_z_offset_m=inv["grounded_root_z_offset_m"],
                    initial_foot_clearance_m=inv["initial_foot_clearance_m"],
                    grounded_foot_clearance_m=inv["grounded_foot_clearance_m"]) if r7 else {}),
                **(dict(r8_modes=list(R8_MODES),isaac_armature_verified=True,stiff_limit_solver_verified=True,
                    jnt_solref_limit=R5_JNT_SOLREF,jnt_solimp_limit=R5_JNT_SOLIMP,
                    foot_ground_force_max_N=R6_FOOT_FORCE_MAX,non_foot_net_force_max_N=500.,
                    pelvis_hip_excludes=inv["pelvis_hip_excludes"],
                    torso_shoulder_excludes=inv["torso_shoulder_excludes"],
                    grounded_root_z_offset_m=inv["grounded_root_z_offset_m"],
                    initial_foot_clearance_m=inv["initial_foot_clearance_m"],
                    grounded_foot_clearance_m=inv["grounded_foot_clearance_m"]) if r8 else {}),
                **(dict(r9_modes=list(R9_MODES),full_horizon=HORIZON,isaac_armature_verified=True,stiff_limit_solver_verified=True,
                    jnt_solref_limit=R5_JNT_SOLREF,jnt_solimp_limit=R5_JNT_SOLIMP,
                    foot_ground_force_max_N=R6_FOOT_FORCE_MAX,non_foot_net_force_max_N=500.,
                    pelvis_hip_excludes=inv["pelvis_hip_excludes"],
                    torso_shoulder_excludes=inv["torso_shoulder_excludes"],
                    grounded_root_z_offset_m=inv["grounded_root_z_offset_m"],
                    initial_foot_clearance_m=inv["initial_foot_clearance_m"],
                    grounded_foot_clearance_m=inv["grounded_foot_clearance_m"]) if r9 else {}),
                reset_body_position_rmse_m=float(np.sqrt(np.mean(np.sum((v[84:201].reshape(39,3)-clip[0,84:201].reshape(39,3))**2,axis=1)))))

def reader_material(args,plan):
    mat=pinned_material(args,plan)
    *_,points,inv,xml=build_model(args,mat)
    return mat,points,inv

def episode(args,plan,ep):
    from . import native_eval as n
    mat=pinned_material(args,plan)
    clip,model,norm,amp,order,lim,eff=mat
    mj,m,ids,obj,jpos,jvel,points,inv,xml=build_model(args,mat)
    lim=np.asarray(inv["joint_ranges"]);cap=eff*.8
    r9=args.phase=="ul2b-r9";r8=args.phase in ("ul2b-r8","ul2b-r9");r7=args.phase in ("ul2b-r7","ul2b-r8","ul2b-r9");r6=args.phase in ("ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r5=args.phase in ("ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r4=args.phase in ("ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r3=args.phase=="ul2b-r3";r2=args.phase=="ul2b-r2" or r3;dt=R2_DT if r2 else DT
    foot_cap=R6_FOOT_FORCE_MAX if r6 else None
    grounded_off=inv.get("grounded_root_z_offset_m",0.)
    d=mj.MjData(m);reset(mj,m,d,clip,jpos,jvel,lim,sim_reset=r2,r4_mode=args.mode if r4 else None,grounded_offset=grounded_off)
    init_records,(net,pair,floor,other)=contacts(mj,m,d,inv["geom_body"])
    v=pose_state(mj,m,d,ids,obj,jpos,jvel,net[:39])
    reason,_,_,_=guard(v[:13],v[13:42],lim,np.zeros(29),cap,net,foot_force_max=foot_cap)
    need(reason is None,"INITIAL_GUARD")
    n.write_new(ep/"compiled.json",inv)
    reset_info=dict(state=v.tolist(),net=net.tolist(),contacts=init_records,qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),clock=0,
                    source_reset_object_z_offset_m=0. if (r2 or r4) else .1,reference_frame=0,
                    **(dict(root_z_offset_m=grounded_off if args.mode in (R4_MODES[1],R5_MODES[1],R6_MODES[1],R7_MODES[1],R8_MODES[1],R9_MODES[1]) else 0.) if r4 else {}))
    n.episode_init(ep)
    last_action=np.zeros(29,np.float32);prev_q=last_action.copy();prev_qd=last_action.copy()
    miss=np.zeros(2,np.int64);snapshots=[];end="HORIZON"
    gbody=inv["geom_body"]
    r1=args.phase=="ul2b-r1";diag=r1 or r2 or r4
    mode=args.mode if diag else "ORIGINAL"
    previous=v[13:42].astype(np.float64).copy()
    # Final real frame 207 is last post-state; lookahead past the real clip holds final reference exactly.
    for k in range(HORIZON if r9 else (R1_HORIZON if diag else HORIZON)):
        pre=v.copy();pre_net=net[:39].astype(np.float32)
        obs=observation(pre,pre_net,clip[min(k+1,207)],clip[min(k+16,207)],last_action,prev_q,prev_qd,points,sim2sim=r2 and (mode==R2_MODES[1] or r3),source_ref_pos=r3)
        raw,aa,_=h.forward(model,norm,obs[None]);a=aa[0]
        parity=float(np.max(np.abs(a-actor64(model,norm,obs))))
        need(parity<=2e-4 and np.max(np.abs(a))<=1,"ACTOR_PARITY")
        masked=h.forward(model,norm,masked_ablation(obs)[None])[1][0]
        mask_delta=float(np.sqrt(np.mean((a-masked)**2)))
        raw_target=3.*a.astype(np.float64)
        target=mapped_target(mode,raw_target,pre[13:42],pre[42:71],previous,lim) if r1 else raw_target
        effective=(target/3.).astype(np.float32) if r1 and mode!="ORIGINAL" else a.copy()
        treatment=dict(raw_target=raw_target.tolist(),mapped_target=target.tolist(),
                       previous_target=previous.tolist(),effective_action=effective.tolist(),
                       intervened=(np.abs(target-raw_target)>1e-8).tolist()) if diag else {}
        n.step_begin(ep,k,a)
        tr=[];term=None;stop_stats=None
        for sub in range(SUB):
            qb=d.qpos[jpos].copy();qdb=d.qvel[jvel].copy()
            requested=(target-qb)*KP-qdb*KD
            torque=np.clip(requested,-cap,cap);d.ctrl[:]=torque
            before=float(d.time)
            mj.mj_step(m,d)
            need(abs(d.time-before-dt)<1e-8 and all(w.number==0 for w in d.warning)
                 and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),"PHYSICS_STEP")
            # Contact and actuator force from this integration substep, before refreshing poststate.
            actual=d.qfrc_actuator[jvel].copy()
            rec,(net,pair,floor,other)=contacts(mj,m,d,gbody)
            need(np.allclose(actual,torque,rtol=0,atol=1e-5),"ACTUATOR_APPLIED")
            root=np.r_[d.qpos[:3],d.qpos[3:7][[1,2,3,0]]]
            qafter=d.qpos[jpos].copy();qdafter=d.qvel[jvel].copy()
            term,gap,fx,tilt=guard(root,qafter,lim,actual,cap,net,foot_force_max=foot_cap)
            tr.append(dict(time=float(d.time),root=root.tolist(),q_before=qb.tolist(),qd_before=qdb.tolist(),
                           q=qafter.tolist(),qd=qdafter.tolist(),torque=actual.tolist(),contact_records=rec,
                           pair_normal_N=pair.tolist(),object_floor_normal_N=float(floor),object_other_normal_N=float(other),
                           root_height=float(root[2]),root_tilt=tilt,joint_excess=gap,force_excess=fx,
                           **(dict(requested_torque=requested.tolist()) if diag else {})))
            if term:break
        mj.mj_forward(m,d)
        v=pose_state(mj,m,d,ids,obj,jpos,jvel,net[:39])
        if term is None:
            term,miss,stop_stats=source_stop(v,net[:39],clip[k+1],points,miss,k+1)
        snapshots.append(dict(pre_state=pre,post_state=v,pre_net=pre_net,post_net=net[:39].astype(np.float32),obs=obs,action=a))
        n.step_end(ep,k,dict(substeps=len(tr),trace=tr,terminal=term,source_stop=stop_stats,
                   frame_after=k+1 if len(tr)==SUB else None,reference_sha256=h.sha(np.ascontiguousarray(clip[k+1],dtype="<f4").tobytes()) if len(tr)==SUB else None,
                   actor_parity_max=parity,masked_action_delta_rms=mask_delta,
                   target_excess=float(max(0,np.max(lim[:,0]-target),np.max(target-lim[:,1]))),**treatment))
        prev_q=pre[13:42].copy();prev_qd=pre[42:71].copy();last_action=effective;previous=target.copy()
        if term:end=term;break
    path=ep/"observations.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**{k:np.stack([s[k] for s in snapshots]) for k in snapshots[0]})
        f.flush();os.fsync(f.fileno())
    jcap=32*1024**2 if r9 else n.LOG_CAP
    n.episode_end(ep,end,reset_info,dict(observations_sha256=n.raw_sha(path),clip_sha256=h.CLIP_SHA,contract_sha256=r9_contract_sha() if r9 else r8_contract_sha() if r8 else r7_contract_sha() if r7 else r6_contract_sha() if r6 else r5_contract_sha() if r5 else r4_contract_sha() if r4 else r3_contract_sha() if r3 else r2_contract_sha() if r2 else r1_contract_sha() if r1 else contract_sha(),
                   hand_object_pair_force_available=True,physics_time_s=sum(r["substeps"] for r in n.read_journal(ep,max_bytes=jcap))*dt),max_journal_bytes=jcap)

def replay_episode(ep,dispatch,rows,res,summary,material):
    from . import native_eval as n
    import zipfile
    mat,points,inv=material;clip,model,norm,amp,order,lim,eff=mat
    lim=np.asarray(inv["joint_ranges"]);cap=eff*.8
    import json
    need(json.loads((ep/"compiled.json").read_bytes())==inv,"COMPILED_REPLAY")
    r1=dispatch["mode"] in R1_MODES;r9=dispatch["mode"] in R9_MODES;r8=dispatch["mode"] in R8_MODES or r9;r7=dispatch["mode"] in R7_MODES or r8;r6=dispatch["mode"] in R6_MODES or r7;r5=dispatch["mode"] in R5_MODES or r6;r4=dispatch["mode"] in R4_MODES or r5
    r3=dispatch["mode"]==R3_MODE;r2=dispatch["mode"] in R2_MODES or r3;dt=R2_DT if r2 else DT
    foot_cap=R6_FOOT_FORCE_MAX if r6 else None
    diag=r1 or r2 or r4
    mode=dispatch["mode"] if diag else "ORIGINAL"
    need(res["extra"]["contract_sha256"]==(r9_contract_sha() if r9 else r8_contract_sha() if r8 else r7_contract_sha() if r7 else r6_contract_sha() if r6 else r5_contract_sha() if r5 else r4_contract_sha() if r4 else r3_contract_sha() if r3 else r2_contract_sha() if r2 else r1_contract_sha() if r1 else contract_sha()) and res["extra"]["clip_sha256"]==h.CLIP_SHA,"CONTRACT_REPLAY")
    path=ep/"observations.npz"
    need(n.raw_sha(path)==res["extra"]["observations_sha256"],"OBS_PIN")
    with zipfile.ZipFile(path) as z:need(sum(x.file_size for x in z.infolist())<=16*1024**2,"TRACE_SIZE")
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)=={"pre_state","post_state","pre_net","post_net","obs","action"},"TRACE_KEYS")
        a={k:z[k] for k in z.files}
    N=len(rows)
    for name,shape in {"pre_state":(N,630),"post_state":(N,630),"pre_net":(N,39,3),"post_net":(N,39,3),"obs":(N,4052),"action":(N,29)}.items():
        need(a[name].shape==shape and a[name].dtype==np.float32 and np.isfinite(a[name]).all(),"TRACE_"+name)
    reset=res["reset"];q0=np.asarray(reset["state"],np.float32);net,*_=contact_summary(reset["contacts"],inv["geom_body"])
    need(np.array_equal(net,np.asarray(reset["net"])) and np.array_equal(q0,a["pre_state"][0])
         and np.array_equal(net[:39].astype(np.float32),a["pre_net"][0]) and reset["clock"]==0,"RESET_LEDGER")
    grounded_off=inv.get("grounded_root_z_offset_m",0.)
    if r4:
        need(reset.get("root_z_offset_m")==(grounded_off if mode in (R4_MODES[1],R5_MODES[1],R6_MODES[1],R7_MODES[1],R8_MODES[1],R9_MODES[1]) else 0.),"R4_RESET_OFFSET_LEDGER")
    need(reset_reference_matches(q0,clip[0],lim,r2,r4_mode=mode if r4 else None,grounded_offset=grounded_off),"RESET_REFERENCE")
    need(guard(q0[:13],q0[13:42],lim,np.zeros(29),cap,net,foot_force_max=foot_cap)[0] is None,"RESET_REPLAY_GUARD")
    prev_q=np.zeros(29,np.float32);prev_qd=prev_q.copy();last_action=prev_q.copy();miss=np.zeros(2,np.int64)
    clocks=0;holds=[];bilat_expected=bilat_actual=0;peak=np.zeros(2);mask_d=[];object_errors=[];orient=[];body=[];root=[];joint=[];floor_counts=0;target_excess_max=0.;n_full=0
    max_foot_net=0.;max_non_foot_net=0.
    post_prev=None;net_prev=None
    previous=q0[13:42].astype(np.float64).copy()
    interventions=np.zeros(29,np.int64);raw_excess_max=0.;frame_errors=[]
    for k,r in enumerate(rows):
        pre,post=a["pre_state"][k],a["post_state"][k]
        if k:need(np.array_equal(pre,post_prev) and np.array_equal(a["pre_net"][k],net_prev),"STATE_CONTINUITY")
        o=observation(pre,a["pre_net"][k],clip[min(k+1,207)],clip[min(k+16,207)],last_action,prev_q,prev_qd,points,sim2sim=r2 and (mode==R2_MODES[1] or r3),source_ref_pos=r3)
        expected=h.forward(model,norm,o[None])[1][0];action=a["action"][k]
        need(np.array_equal(o,a["obs"][k]) and np.allclose(expected,action,atol=2e-6,rtol=0)
             and np.allclose(actor64(model,norm,o),action,atol=2e-4,rtol=0)
             and np.array_equal(action,np.asarray(r["action"],np.float32)),"ACTOR_REPLAY")
        mask_delta=float(np.sqrt(np.mean((h.forward(model,norm,masked_ablation(o)[None])[1][0]-action)**2)))
        need(abs(mask_delta-r["masked_action_delta_rms"])<2e-6,"MASK_ABLATION")
        mask_d.append(mask_delta)
        raw_target=3*action.astype(np.float64)
        target=mapped_target(mode,raw_target,pre[13:42],pre[42:71],previous,lim) if r1 else raw_target
        effective=(target/3.).astype(np.float32) if r1 and mode!="ORIGINAL" else action
        if diag:
            changed=np.abs(target-raw_target)>1e-8
            need(np.array_equal(raw_target,r["raw_target"]) and np.array_equal(previous,r["previous_target"])
                 and np.allclose(target,r["mapped_target"],atol=1e-12,rtol=0)
                 and np.array_equal(effective,np.asarray(r["effective_action"],np.float32))
                 and np.array_equal(changed,r["intervened"]),"R1_TARGET_HISTORY_REPLAY")
            interventions+=changed
            raw_excess_max=max(raw_excess_max,float(max(0,np.max(lim[:,0]-raw_target),np.max(raw_target-lim[:,1]))))
        excess=float(max(0,np.max(lim[:,0]-target),np.max(target-lim[:,1])))
        need(abs(excess-r["target_excess"])<1e-6 and abs(float(np.max(np.abs(action-actor64(model,norm,o))))-r["actor_parity_max"])<2e-6,"ACTION_LEDGER")
        target_excess_max=max(target_excess_max,excess)
        pair_ok=[];floor_ok=[];qbefore=pre[13:42];qdbefore=pre[42:71];actual_stop=None
        for j,s in enumerate(r["trace"]):
            qb=np.asarray(s["q_before"]);qd=np.asarray(s["qd_before"])
            need(np.allclose(qb,qbefore,atol=2e-6,rtol=0) and np.allclose(qd,qdbefore,atol=2e-5,rtol=0),"SUBSTEP_CONTINUITY")
            qbefore=np.asarray(s["q"]);qdbefore=np.asarray(s["qd"])
            need(np.isfinite(qbefore).all() and np.isfinite(qdbefore).all(),"SUBSTEP_FINITE")
            requested=(target-qb)*KP-qd*KD
            if diag:need(np.allclose(requested,s["requested_torque"],rtol=0,atol=1e-10),"R1_REQUESTED_TORQUE_REPLAY")
            tau=np.asarray(s["torque"]);need(np.allclose(tau,np.clip(requested,-cap,cap),rtol=0,atol=1e-5),"PD_REPLAY")
            net,pair,floor,other=contact_summary(s["contact_records"],inv["geom_body"])
            need(np.allclose(np.r_[pair,floor,other],np.r_[s["pair_normal_N"],s["object_floor_normal_N"],s["object_other_normal_N"]],atol=1e-8,rtol=0),"PAIR_REPLAY")
            actual_stop,gap,fx,tilt=guard(np.asarray(s["root"]),qbefore,lim,tau,cap,net,foot_force_max=foot_cap)
            norms=np.linalg.norm(net,axis=1)
            max_foot_net=max(max_foot_net,float(norms[list(FEET)].max()))
            max_non_foot_net=max(max_non_foot_net,float(np.delete(norms,FEET).max()))
            need(abs(gap-s["joint_excess"])<1e-7 and abs(fx-s["force_excess"])<1e-6 and abs(tilt-s["root_tilt"])<1e-8
                 and s["root_height"]==s["root"][2],"GUARD_REPLAY")
            need(actual_stop is None or j==r["substeps"]-1,"STOP_SUBSTEP")
            clocks+=1;need(abs(s["time"]-clocks*dt)<1e-7,"CLOCK")
            peak=np.maximum(peak,pair);pair_ok.append(bool(np.all(pair>=1)));floor_ok.append(floor<1)
        need(np.allclose(post[13:42],qbefore,rtol=0,atol=2e-6) and np.allclose(post[42:71],qdbefore,rtol=0,atol=2e-5)
             and np.allclose(post[:3],r["trace"][-1]["root"][:3],rtol=0,atol=2e-6)
             and np.array_equal(net[:39].astype(np.float32),a["post_net"][k]),"POSTSTATE")
        if actual_stop is None:
            need(r["substeps"]==SUB,"NONTERMINAL_SUBSTEP")
            actual_stop,miss,metrics=source_stop(post,net[:39],clip[k+1],points,miss,k+1)
            need(h.canonical(metrics)==h.canonical(r["source_stop"]),"SOURCE_RESET_REPLAY")
        else:need(r["source_stop"] is None,"TERMINAL_PRIORITY")
        need(actual_stop==r["terminal"] and r["frame_after"]==(k+1 if r["substeps"]==SUB else None) and r["reference_sha256"]==(h.sha(np.ascontiguousarray(clip[k+1],dtype="<f4").tobytes()) if r["substeps"]==SUB else None),"TERMINAL_REFERENCE")
        if r["substeps"]==SUB:
            ref=clip[k+1];n_full+=1
            wanted=bool(np.all(ref[591:630][list(HANDS)]>.1))
            bilat_expected+=wanted;bilat_actual+=int(wanted and all(pair_ok))
            floor_counts+=int(not all(floor_ok));holds.append(wanted and all(pair_ok) and all(floor_ok))
            object_errors.append(float(np.linalg.norm(post[71:74]-ref[71:74])))
            orient.append(float(np.degrees(2*np.arccos(np.clip(abs(np.dot(post[74:78],ref[74:78])),0,1)))))
            root.append(float(np.linalg.norm(post[:3]-ref[:3])))
            body.append(float(np.mean(np.sum((post[84:201].reshape(39,3)-ref[84:201].reshape(39,3))**2,axis=1))))
            joint.append(float(np.mean((post[13:42]-ref[13:42])**2)))
            if diag:frame_errors.append(dict(frame=k+1,body_sq=body[-1],joint_sq=joint[-1],
                                           root_sq=root[-1]**2,object_sq=object_errors[-1]**2))
        prev_q=pre[13:42];prev_qd=pre[42:71];last_action=effective;previous=target.copy();post_prev=post;net_prev=a["post_net"][k]
    rms=lambda x:math.sqrt(float(np.mean(np.square(x)))) if x else None
    summary.update(valid_full_controls=n_full,hand_object_pair_force_available=True,pair_peak_normal_N=peak.tolist(),
                   both_hands_reference_contact_controls=bilat_expected,both_hands_actual_pair_controls_during_reference=bilat_actual,
                   bilateral_reference_pair_no_floor_dwell_controls=n.longest(holds),object_floor_controls=floor_counts,
                   object_position_rmse_m=rms(object_errors),object_orientation_rmse_deg=rms(orient),root_position_rmse_m=rms(root),
                   body_position_rmse_m=math.sqrt(float(np.mean(body))) if body else None,joint_position_rmse_rad=math.sqrt(float(np.mean(joint))) if joint else None,
                   object_displacement_m=float(np.linalg.norm(a["post_state"][-1,71:74]-q0[71:74])),
                   object_height_max_m=float(a["post_state"][:,73].max()),max_action_target_excess_rad=target_excess_max,
                   mean_offline_mask_action_delta_rms=float(np.mean(mask_d)),actor_parity_verified=True,observation_recomputed=True,
                   grasp_success=None)
    if diag:
        hist_sem=(("raw_full_isaac_full207_grounded" if mode==R9_MODES[1] else "raw_full_isaac_full207_ref_vel") if r9 else
                  ("raw_full_isaac_torso_exclude_grounded" if mode==R8_MODES[1] else "raw_full_isaac_torso_exclude_ref_vel") if r8 else
                  ("raw_full_isaac_pelvis_exclude_grounded" if mode==R7_MODES[1] else "raw_full_isaac_pelvis_exclude_ref_vel") if r7 else
                  ("raw_full_isaac_stiff_limit_grf_grounded" if mode==R6_MODES[1] else "raw_full_isaac_stiff_limit_grf_ref_vel") if r6 else
                  ("raw_full_isaac_stiff_limit_grounded" if mode==R5_MODES[1] else "raw_full_isaac_stiff_limit_ref_vel") if r5 else
                  ("raw_full_isaac_mech_grounded_zero_vel" if mode==R4_MODES[1] else "raw_full_isaac_mech_ref_vel") if r4 else
                  ("raw_sim2sim_source_demo_ref_pos" if r3 else "raw_sim2sim_second_current" if mode==R2_MODES[1] else "raw_full_history") if r2 else
                  "effective_target_div_3" if mode!="ORIGINAL" else "raw_original")
        summary.update(raw_target_excess_max_rad=raw_excess_max,intervention_controls_by_joint=dict(zip(order,interventions.tolist())),
                       matched_frame_errors=frame_errors,history_semantics=hist_sem,
                       **(dict(max_foot_net_force_N=max_foot_net,max_non_foot_net_force_N=max_non_foot_net) if r6 else {}))
    return summary
