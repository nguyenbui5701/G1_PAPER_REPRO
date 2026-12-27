"""CM2/UL2 one-use native diagnostics. No learning, no change to LM/Recovery.
Host functions import no simulator. Only an explicit run command may claim a slot.
ULTRA uses its original player and task, with observation-only hooks and early stop.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import time
import tempfile
import zipfile
from types import MethodType
import xml.etree.ElementTree as ET

import numpy as np
from . import host_audit as h

BRANCH = "experiment/iarl-v1-cm-ul-native"
BASE = "92f6f435af823e716d3fc2e7911e7f23053662b4"
HOST_SHA = "066af231e5388ebedf4bab31627aa159051c9a4bfe3cd08c2bfd30d5fe3d1094"
AUDIT_SHA = "68d35a6b5420c30b04ac9cf0d97fd9e4c2010e284e682dc22021b5826e733c40"
UPSTREAM = "146ddd5f63987f9b41304b368e40f69990e63ec2"
ROOT = Path(__file__).resolve().parents[2]
PLAN = Path(__file__).with_name("host_plan.json")
CAP = {"cm2":3072, "ul2":828, "ul2b":828, "cm2-r1":640, "ul2b-r1":1024}
HORIZON = {"cm2":128, "ul2":207, "ul2b":207, "cm2-r1":128, "ul2b-r1":64}
PERMISSION = {"cm2":"CM2_3072_0SGD", "ul2":"UL2_828_0SGD", "ul2b":"UL2B_828_0SGD", "cm2-r1":"CM2R1_WORKER_FIX_640_0SGD", "ul2b-r1":"UL2BR1_1024_0SGD"}
CM_MODES = ("NO_OBJECT","CONTACT_OFF","CONTACT_ON","WRONG_PART")
CM_R1_MODES=("R38_STANCE","R38_REACH_NO_OBJECT","R38_CONTACT_OFF","R38_CONTACT_ON","R38_WRONG_PART")
CM_R1_FREQ=1.375
CM_R1_RESIDUAL=.08   # rad; equal to historical fixture reach magnitude
CM_R1_SLEW=.5        # rad/s, residual only
CM_R1_CLEAR=.015     # m, stop approach earlier in OFF
CM_R1_SLOW=.025      # m, approach taper
CM_R1_FORCE=4.       # N, feedback regulation target, BELOW unchanged hard 20 N cap
SUBSTEPS = {"cm2":10,"ul2":17,"ul2b":17,"cm2-r1":10,"ul2b-r1":17}
DT = {"cm2":.002,"ul2":.001,"ul2b":.001,"cm2-r1":.002,"ul2b-r1":.001}
DEADLINE = {"cm2":900,"ul2":2400,"ul2b":1800,"cm2-r1":900,"ul2b-r1":1800}
FREE_RESERVE = 2*1024**3
OUTPUT_CAP = 128*1024**2
LOG_CAP = 16*1024**2
GPU_CAP = 11673
# Prospective independent simulation-only hard monitors, not hardware ratings.
# UL reference tilt reaches 55.39 deg and z falls to .458 m; CM stands still.
GUARDS = {"cm2":dict(root_min=.55, tilt_max=35., joint_excess=.001, force_excess=.05, unsupported_s=.10),
          "ul2":dict(root_min=.30, tilt_max=70., joint_excess=.005, force_excess=.05, net_body_force_max=500.)}
GUARDS["ul2b"]=dict(GUARDS["ul2"])
GUARDS["ul2b-r1"]=dict(GUARDS["ul2"])
GUARDS["cm2-r1"]=dict(GUARDS["cm2"])
CAP.update({"cm2-r2":512,"ul2b-r2":128})
HORIZON.update({"cm2-r2":128,"ul2b-r2":64})
SUBSTEPS.update({"cm2-r2":10,"ul2b-r2":17})
DT.update({"cm2-r2":.002,"ul2b-r2":1/(60*17)})
DEADLINE.update({"cm2-r2":900,"ul2b-r2":1800})
PERMISSION.update({"cm2-r2":"CM2R2_512_0SGD","ul2b-r2":"UL2BR2_128_0SGD"})
GUARDS["cm2-r2"]=dict(GUARDS["cm2"])
GUARDS["ul2b-r2"]=dict(GUARDS["ul2"])
# New diagnostics do not change the historical R1/R2/R3/R4 contracts or slots.
for new,old,cap,permission in (("cm2-r3","cm2-r2",512,"CM2R3_512_0SGD"),
                              ("ul2b-r3","ul2b-r2",64,"UL2BR3_64_0SGD"),
                              ("cm2-r4","cm2-r3",512,"CM2R4_512_0SGD"),
                              ("ul2b-r4","ul2b-r1",128,"UL2BR4_128_0SGD"),
                              ("cm2-r5","cm2-r4",512,"CM2R5_512_0SGD"),
                              ("ul2b-r5","ul2b-r4",128,"UL2BR5_128_0SGD"),
                              ("cm2-r6","cm2-r5",640,"CM2R6_640_0SGD"),
                              ("ul2b-r6","ul2b-r5",128,"UL2BR6_128_0SGD"),
                              ("cm2-r7","cm2-r6",640,"CM2R7_640_0SGD"),
                              ("ul2b-r7","ul2b-r6",128,"UL2BR7_128_0SGD"),
                              ("cm2-r8","cm2-r7",640,"CM2R8_640_0SGD"),
                              ("ul2b-r8","ul2b-r7",128,"UL2BR8_128_0SGD"),
                              ("cm2-r9","cm2-r8",640,"CM2R9_640_0SGD"),
                              ("cm2-r10","cm2-r9",640,"CM2R10_640_0SGD"),
                              ("cm2-r11","cm2-r10",640,"CM2R11_640_0SGD"),
                              ("ul2b-r9","ul2b-r8",414,"UL2BR9_414_0SGD")):
    CAP[new]=cap; HORIZON[new]=HORIZON[old]; SUBSTEPS[new]=SUBSTEPS[old]
    DT[new]=DT[old]; DEADLINE[new]=DEADLINE[old]; PERMISSION[new]=permission
    GUARDS[new]=dict(GUARDS[old])
HORIZON["ul2b-r9"]=207
GUARDS["ul2b-r6"]["foot_ground_force_max"]=1200.
GUARDS["ul2b-r7"]["foot_ground_force_max"]=1200.
GUARDS["ul2b-r8"]["foot_ground_force_max"]=1200.
GUARDS["ul2b-r9"]["foot_ground_force_max"]=1200.
CM_R38_PHASES=("cm2-r1","cm2-r2","cm2-r3","cm2-r4","cm2-r5")
CM_LP1_PHASES=("cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11")
CM_POLICY_PHASES=CM_R38_PHASES+CM_LP1_PHASES
UL_B_PHASES=("ul2b","ul2b-r1","ul2b-r2","ul2b-r3","ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9")
CM_PHASES=("cm2",)+CM_POLICY_PHASES
CM_R2_MAX=.18
CM_R3_MAX=.28 # prospective, simulation-only: archived FK estimate plus bounded reserve
CM_R2_ELBOW_RATIO=.6
CM_R4_ELBOW_RATIO=.75
CM_R4_GAIN=.65
CM_R4_ON_GAP=-.0035
CM_R4_LOOKAHEAD=.02
CM_R4_TOUCH_GAP=.004
CM_R4_TOUCH_STEP=.003
CM_R4_FORCE=5.
CM_R4_KF_IN=.0011
CM_R4_KF_OUT=.00035
CM_R5_PRESS_START=60
CM_R5_HOVER_ON=.006
CM_R5_HOVER_REACH=.005
CM_R5_TOUCH_STEP=.004
CM_R5_RELEASE_SLEW=.25
CM_R5_FORCE_LO=5.
CM_R5_FORCE_HI=7.5
CM_R5_PEAK_RETREAT=11.
CM_LP1_PIN=dict(run="iarl_lateral_push_train_cd9XRY9Q",file="policy_0058097664.npz",
    bytes=1706192,sha256="878ffc141e800ecf4f7591ba3bcaf752ffd605a94c34e8e0b87274e210a45ad6",
    steps=58097664,parent="V1_TERRAIN")
CM_R6_MODES=("LP1_STANCE","LP1_REACH_NO_OBJECT","LP1_CONTACT_OFF","LP1_CONTACT_ON","LP1_WRONG_PART")
CM_R6_PRESS_START=54
CM_R6_HOVER_ON=.004
CM_R6_HOVER_REACH=.004
CM_R6_TOUCH_STEP=.006
CM_R7_MODES=("LP1_HOLD_STANCE","LP1_HOLD_REACH_NO_OBJECT","LP1_HOLD_CONTACT_OFF","LP1_HOLD_CONTACT_ON","LP1_HOLD_WRONG_PART")
CM_R7_DEAD_XY=.005
CM_R7_DEAD_YAW=.015
CM_R7_KP=(2.5,2.,2.)
CM_R7_KD=(.25,.2,.15)
CM_R7_CMD_MAX=(.18,.12,.30)
CM_R8_MODES=("LP1_HOLD2_STANCE","LP1_HOLD2_REACH_NO_OBJECT","LP1_HOLD2_CONTACT_OFF","LP1_HOLD2_CONTACT_ON","LP1_HOLD2_WRONG_PART")
CM_R8_DEAD_XY=.002
CM_R8_DEAD_YAW=.005
CM_R8_KP=(4.5,3.,3.)
CM_R8_KD=(.35,.25,.20)
CM_R8_CMD_MAX=(.28,.14,.35)
CM_R9_MODES=("LP1_HOLD3_STANCE","LP1_HOLD3_REACH_NO_OBJECT","LP1_HOLD3_CONTACT_OFF","LP1_HOLD3_CONTACT_ON","LP1_HOLD3_WRONG_PART")
CM_R9_KI=(3.5,1.5,1.5)
CM_R9_INT_LEAK=.985
CM_R9_INT_MAX=(.06,.03,.08)
CM_R9_TOUCH_GAP=.012
CM_R9_TOUCH_STEP=.0035
CM_R9_FORCE_HI=8.
CM_R9_PEAK_RETREAT=12.
CM_R10_MODES=("LP1_HOLD4_STANCE","LP1_HOLD4_REACH_NO_OBJECT","LP1_HOLD4_CONTACT_OFF","LP1_HOLD4_CONTACT_ON","LP1_HOLD4_WRONG_PART")
CM_R10_KI=(5.,1.5,1.5)
CM_R10_INT_MAX=(.08,.03,.08)
CM_R10_CMD_MAX=(.36,.14,.35)
CM_R11_MODES=("LP1_HOLD5_STANCE","LP1_HOLD5_REACH_NO_OBJECT","LP1_HOLD5_CONTACT_OFF","LP1_HOLD5_CONTACT_ON","LP1_HOLD5_WRONG_PART")
CM_R11_SOLVER_ITER=50
CM_R11_SOLVER_LS_ITER=20
CM_R11_HOLD_JOINTS=("waist_yaw_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint")
# Frozen independently reviewed R1 stance, same deterministic seed; no rerun.
CM_R2_STANCE=dict(survived=True,mode="R38_STANCE",root_tilt_max=3.3448086114182414,
    root_height_min=.7524744045294277,hold_mean_gap_A_m=.06347852243308355,
    supported_foot_slip_rmse_m_s=.004169045010125606)
UL_EXTRA = {
    "ultra/env/tasks/base_task.py":"8eac93229e1bf8cd518d83b65e1455e1f3ddee84",
    "ultra/env/tasks/vec_task.py":"ac2d65544a7ab1c26c413bc45a44af6637f7e073",
    "ultra/env/tasks/vec_task_wrappers.py":"82ce45ea758554d95872dce7cfa8be33e8187b91",
    "ultra/learning/common_player.py":"4cf9562b82dbfe2ffa32449f6e4a84bb754b687b",
    "ultra/run.py":"8988976fa8531042d7be9756286abafcbe1194d0",
    "ultra/utils/config.py":"9eb08aca739082ba71b756ff6cf8c7bdbac2a8a0",
    "ultra/utils/parse_task.py":"c51c24aca3db6ac733e06d4821d4254eedbd37e7",
    "ultra/data/assets/g1/g1_29dof.urdf":h.ART_PINS["g1_29dof.urdf"],
    "ultra/data/cfg/g1_teacher_no_dr.yaml":h.ART_PINS["g1_teacher_no_dr.yaml"],
    "ultra/learning/ultra_models.py":h.ART_PINS["ultra_models.py"],
    "ultra/learning/ultra_network_builder.py":h.ART_PINS["ultra_network_builder.py"],
}

def need(ok, label):
    if not ok: raise RuntimeError("CMUL_"+label)

def raw_sha(path):
    need(path.is_file() and not path.is_symlink(), "FILE_"+path.name)
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):digest.update(data)
    return digest.hexdigest()

def write_new(path, obj):
    data=h.canonical(obj)
    with path.open("xb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)

def append_event(path, row):
    with path.open("ab") as f:
        f.write(h.canonical(row));f.flush();os.fsync(f.fileno())

def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True,timeout=30).strip()

def source_admission(head):
    need(len(head)==40 and all(c in "0123456789abcdef" for c in head),"HEAD_FORMAT")
    need(git(ROOT,"rev-parse","HEAD")==head and git(ROOT,"branch","--show-current")==BRANCH,"BRANCH_HEAD")
    need(not git(ROOT,"status","--porcelain","--untracked-files=normal"),"DIRTY_WORKTREE")
    need(git(ROOT,"merge-base",BASE,head)==BASE,"ANCESTRY")
    for name in ("native_eval.py","host_audit.py","host_plan.json","launch.sh","ul2b.py"):
        p=Path(__file__).with_name(name)
        need(git(ROOT,"hash-object",str(p))==git(ROOT,"rev-parse",f"HEAD:research/cmul/{name}"),"SOURCE_FILE_"+name)

def frozen_plan():
    need(raw_sha(PLAN)==HOST_SHA and raw_sha(Path(h.__file__))==AUDIT_SHA,"HOST_PINS")
    d=json.loads(PLAN.read_bytes())
    need(d["schema"]=="IARL_CM2_UL2_HOST_PLAN_1" and d["runtime_authorized"] is False
         and d["script_sha256"]=="5158ebc73270892a6ccbfe17dd98c7e420718295ba529e125e2f059c50c9cd0f"
         and d["native_controls"]==d["optimizer_updates"]==d["training_transitions"]==0
         and d["total_prospective_controls"]==3900,"HELD_PLAN")
    for p in ("cm2","ul2"):
        need(d[p]["controls_cap"]==CAP[p] and d[p]["horizon"]==HORIZON[p] and d[p]["runtime_authorized"] is False,"CAP")
    return d

def cm_r1_contract():
    return dict(schema="IARL_CM2_R38_CPU_R1",parent_host_sha256=HOST_SHA,
                execution_revision="worker_joint_index_fix",
                supersedes_failed_slot_sha256="e3bfa5a48ff17994dec441aac22fef44ea5d7abf1dad353ffc38f7e452a47359",
                r38_policy_sha256="360cba6a3db68c785f453091aa6d0d0a901a8d8cd27b1b71639874dbc3bde2f4",
                r38_fullstate_sha256="2991ca3ec18dfab1f03470917ffe08950321096745651b2cbcebabb463048067",
                normalizer_count=446693376,modes=list(CM_R1_MODES),controls_cap=640,
                horizon=128,replicate_same_reset=True,frequency_hz=CM_R1_FREQ,
                command=[0.,0.,0.],observation_noise="disabled_diagnostic",actor_obs=103,
                action_scale=.5,history="source_preupdate_effective_action",
                target_mapping="native_ctrlrange_explicit_joint_projection",
                residual_rad=CM_R1_RESIDUAL,residual_slew_rad_s=CM_R1_SLEW,
                off_clearance_m=CM_R1_CLEAR,approach_taper_m=CM_R1_SLOW,contact_regulation_n=CM_R1_FORCE,
                gate="stance_then_no_object_reach_then_off_then_on_and_wrong_label",
                reach_gate=dict(max_tilt_regression_deg=3.,max_height_loss_m=.03,max_slip_regression_m_s=.03,min_hold_gap_improvement_m=.005),
                guard=GUARDS["cm2"],optimizer_updates=0,training_transitions=0,runtime_authorized=False)

def cm_r2_contract():
    return dict(schema="IARL_CM2_R38_CPU_R2",parent=phase_sha("cm2-r1"),
        r1_archive_sha256="ccf8e95bcb9640dd8b530c64991ec1bf552c73139937acb111615d1e12a6c59f",
        stance_trace_sha256="204c106ae2c7c401da9ed129bb5aee83ebfbc08ef85e804f315e69f9afdb926c",
        stance=CM_R2_STANCE,modes=list(CM_R1_MODES[1:]),controls_cap=512,horizon=128,
        shoulder_max_rad=CM_R2_MAX,elbow_ratio=CM_R2_ELBOW_RATIO,slew_rad_s=CM_R1_SLEW,
        gap_sensitivity_m_per_rad=.43+.25*CM_R2_ELBOW_RATIO,gap_feedback_gain=.25,
        reach_gap_m=.002,on_gap_m=-.002,off_gap_m=CM_R1_CLEAR,closing_lookahead_s=.04,
        force_target_N=CM_R1_FORCE,release_after_control=95,reach_hold_gap_max_m=.010,guard=GUARDS["cm2"],
        optimizer_updates=0,training_transitions=0,runtime_authorized=False)

def cm_r3_contract():
    return dict(cm_r2_contract(),schema="IARL_CM2_R38_CPU_R3",parent=phase_sha("cm2-r2"),
        r2_archive_sha256="c190caec0222f6bdbff45cc2d2d1dcea27f8a786daadb20fd6bed352c575399d",
        shoulder_max_rad=CM_R3_MAX,target_reference="last_settle_applied_shoulder_elbow",
        treatment_controls=[16,95],release="slew_to_live_R38_raw_after_95",
        max_treated_target_slew_rad_s=[CM_R1_SLEW,CM_R1_SLEW*CM_R2_ELBOW_RATIO])

def cm_r4_contract():
    return dict(cm_r3_contract(),schema="IARL_CM2_R38_CPU_R4",parent=phase_sha("cm2-r3"),
        r3_archive_sha256="b50798ccb12a70b069526f0affddca2cd0f6c114140e9a12bd770cf253fc1248",
        r3_reach_trace_sha256="fb33a6ea6757e7dc574c6a6ac0ab634c577fa27f6e408a08f6a2a7dcfbbe4748",
        r3_contact_on_trace_sha256="aa0e7f90ab11f4dadd8b95e4f8a5fcf9419215022f59e3c498f1d874c1d2d288",
        shoulder_max_rad=CM_R3_MAX,elbow_ratio=CM_R4_ELBOW_RATIO,
        gap_sensitivity_m_per_rad=.43+.25*CM_R4_ELBOW_RATIO,gap_feedback_gain=CM_R4_GAIN,
        on_gap_m=CM_R4_ON_GAP,closing_lookahead_s=CM_R4_LOOKAHEAD,
        precontact_touch_gap_m=CM_R4_TOUCH_GAP,precontact_touch_step_rad=CM_R4_TOUCH_STEP,
        force_target_N=CM_R4_FORCE,force_feedback_measurement="control_substep_mean_pair_A",
        force_admittance_in_out_rad_per_N=[CM_R4_KF_IN,CM_R4_KF_OUT],
        force_derivative_prediction_gain=1.,
        max_treated_target_slew_rad_s=[CM_R1_SLEW,CM_R1_SLEW*CM_R4_ELBOW_RATIO])

def cm_r5_contract():
    return dict(cm_r4_contract(),schema="IARL_CM2_R38_CPU_R5",parent=phase_sha("cm2-r4"),
        r4_archive_sha256="87530a1eb7fc7e05ce77f6d0b3a9f8344d295263bc2c5f017d7051e9de4f5b5b",
        r4_reach_trace_sha256="9be2656047bd28855f3728901c0231e46d4f30684a63c9d882310ec42220ada8",
        r4_contact_on_trace_sha256="08aa71eb6f4a9c25b3672591ee6201b28611ce68182ed3e7ac93b12476f10bec",
        press_start_control=CM_R5_PRESS_START,hover_clearance_m=CM_R5_HOVER_ON,
        reach_hover_clearance_m=CM_R5_HOVER_REACH,precontact_touch_step_rad=CM_R5_TOUCH_STEP,
        release_slew_rad_s=[CM_R5_RELEASE_SLEW,CM_R5_RELEASE_SLEW*CM_R4_ELBOW_RATIO],
        force_deadband_N=[CM_R5_FORCE_LO,CM_R5_FORCE_HI],force_peak_retreat_N=CM_R5_PEAK_RETREAT,
        force_feedback_measurement="control_substep_mean_peak_and_count_pair_A")

def cm_r6_contract():
    return dict(cm_r5_contract(),schema="IARL_CM2_LP1_CPU_R6",parent=phase_sha("cm2-r5"),
        parent_policy="LP1_LATERAL_PUSH_WALKER",lp1_pin=dict(CM_LP1_PIN),
        modes=list(CM_R6_MODES),episodes=5,controls_cap=640,
        r5_archive_sha256="16b0ee14a4d761f042e968462ef62361d03ae907589648bbf1ed64ba8ddb8848",
        r5_contact_on_trace_sha256="335b907ec3b0f47ceffe42936767fd7928cef39c966a1ef38f3fd2f01bae6130",
        press_start_control=CM_R6_PRESS_START,hover_clearance_m=CM_R6_HOVER_ON,
        reach_hover_clearance_m=CM_R6_HOVER_REACH,precontact_touch_step_rad=CM_R6_TOUCH_STEP,
        stance_reused_from_r1=False,pure_numpy_lp1_actor=True)

def cm_r7_contract():
    return dict(cm_r6_contract(),schema="IARL_CM2_LP1_HOLD_CPU_R7",parent=phase_sha("cm2-r6"),
        modes=list(CM_R7_MODES),
        r6_archive_sha256="acf5db205aa65c88ecf389086b61a28148d13454d112d77bc90cffa68c2fe410",
        root_hold_deadband_xy_m=CM_R7_DEAD_XY,root_hold_deadband_yaw_rad=CM_R7_DEAD_YAW,
        root_hold_kp=list(CM_R7_KP),root_hold_kd=list(CM_R7_KD),root_hold_cmd_max=list(CM_R7_CMD_MAX),
        root_hold_applied_to_all_modes=True)

def cm_r8_contract():
    return dict(cm_r7_contract(),schema="IARL_CM2_LP1_HOLD_CPU_R8",parent=phase_sha("cm2-r7"),
        modes=list(CM_R8_MODES),
        r7_archive_sha256="9adf6872b2e4211c2abcdf29269c863e5ff6e8e1c3b3dfc151128227a0c5506f",
        root_hold_deadband_xy_m=CM_R8_DEAD_XY,root_hold_deadband_yaw_rad=CM_R8_DEAD_YAW,
        root_hold_kp=list(CM_R8_KP),root_hold_kd=list(CM_R8_KD),root_hold_cmd_max=list(CM_R8_CMD_MAX))

def cm_r9_contract():
    return dict(cm_r8_contract(),schema="IARL_CM2_LP1_HOLD_CPU_R9",parent=phase_sha("cm2-r8"),
        modes=list(CM_R9_MODES),
        r8_archive_sha256="16482c069d9c56fdaaf84c979b2321bd55246e79d18c59ae3f4fef527c7779f5",
        r8_contact_on_trace_sha256="4d107ceec91ef2dd363d4c694f9c18059fa95a4b44d12b5c21380eef5aa205e7",
        root_hold_ki=list(CM_R9_KI),root_hold_int_leak=CM_R9_INT_LEAK,root_hold_int_max=list(CM_R9_INT_MAX),
        precontact_touch_gap_m=CM_R9_TOUCH_GAP,precontact_touch_step_rad=CM_R9_TOUCH_STEP,
        force_deadband_N=[CM_R5_FORCE_LO,CM_R9_FORCE_HI],force_peak_retreat_N=CM_R9_PEAK_RETREAT)

def cm_r10_contract():
    return dict(cm_r9_contract(),schema="IARL_CM2_LP1_HOLD_CPU_R10",parent=phase_sha("cm2-r9"),
        modes=list(CM_R10_MODES),
        r9_archive_sha256="520b919426a87ed6361eaa7273388cd6ef647d3bd97eddb9e0680695549d1c23",
        r9_contact_on_trace_sha256="f1d78200d800cea7b730606935bf58cbaef73850cab5c8209e3792dfb2aaf50c",
        root_hold_ki=list(CM_R10_KI),root_hold_int_max=list(CM_R10_INT_MAX),
        root_hold_cmd_max=list(CM_R10_CMD_MAX))

def cm_r11_contract():
    return dict(cm_r10_contract(),schema="IARL_CM2_LP1_HOLD_CPU_R11",parent=phase_sha("cm2-r10"),
        modes=list(CM_R11_MODES),
        r10_archive_sha256="2a7d64e965a1226af2b89a7cb0b0b98959f3a04f73a460870ec9bde1d33a4597",
        r10_contact_on_trace_sha256="44a2a8c50fcce7827001e6ec4c96a4a82c680fb83aaf46a09d622ab19a16ad0a",
        root_hold_ki=list(CM_R9_KI),root_hold_int_max=list(CM_R9_INT_MAX),
        root_hold_cmd_max=list(CM_R8_CMD_MAX),
        solver_iterations=CM_R11_SOLVER_ITER,solver_ls_iterations=CM_R11_SOLVER_LS_ITER,
        anchored_hold_joints=list(CM_R11_HOLD_JOINTS))

def schedule(phase, plan):
    if phase=="cm2-r11":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R11_MODES)]
    if phase=="cm2-r10":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R10_MODES)]
    if phase=="cm2-r9":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R9_MODES)]
    if phase=="cm2-r8":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R8_MODES)]
    if phase=="cm2-r7":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R7_MODES)]
    if phase=="cm2-r6":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R6_MODES)]
    if phase in ("cm2-r2","cm2-r3","cm2-r4","cm2-r5"):
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R1_MODES[1:])]
    if phase in ("ul2b-r2","ul2b-r3","ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9"):
        from . import ul2b
        modes=ul2b.R9_MODES if phase=="ul2b-r9" else ul2b.R8_MODES if phase=="ul2b-r8" else ul2b.R7_MODES if phase=="ul2b-r7" else ul2b.R6_MODES if phase=="ul2b-r6" else ul2b.R5_MODES if phase=="ul2b-r5" else ul2b.R4_MODES if phase=="ul2b-r4" else ul2b.R2_MODES if phase=="ul2b-r2" else (ul2b.R3_MODE,)
        return [dict(index=i,seed=plan["ul2"]["seeds"][0],mode=m,horizon=ul2b.HORIZON if phase=="ul2b-r9" else 64) for i,m in enumerate(modes)]
    if phase=="cm2-r1":
        return [dict(index=i,seed=plan["cm2"]["seeds"][0],mode=m,horizon=128) for i,m in enumerate(CM_R1_MODES)]
    if phase=="ul2b-r1":
        from . import ul2b
        return [dict(index=i*len(ul2b.R1_MODES)+j,seed=s,mode=m,horizon=ul2b.R1_HORIZON)
                for i,s in enumerate(plan["ul2"]["seeds"]) for j,m in enumerate(ul2b.R1_MODES)]
    if phase=="cm2":
        # Interleaved matched quartets, SAME initial pose and control in ON/WRONG.
        return [dict(index=i*4+j,seed=s,mode=m,horizon=128) for i,s in enumerate(plan["cm2"]["seeds"]) for j,m in enumerate(CM_MODES)]
    mode="RELEASED_TEACHER"
    if phase=="ul2b":
        from . import ul2b
        mode=ul2b.MODE
    return [dict(index=i,seed=s,mode=mode,horizon=207) for i,s in enumerate(plan["ul2"]["seeds"])]

def phase_sha(phase):
    if phase=="cm2-r11":return h.sha(h.canonical(cm_r11_contract()))
    if phase=="cm2-r10":return h.sha(h.canonical(cm_r10_contract()))
    if phase=="cm2-r9":return h.sha(h.canonical(cm_r9_contract()))
    if phase=="cm2-r8":return h.sha(h.canonical(cm_r8_contract()))
    if phase=="ul2b-r9":
        from . import ul2b
        return ul2b.r9_contract_sha()
    if phase=="ul2b-r8":
        from . import ul2b
        return ul2b.r8_contract_sha()
    if phase=="cm2-r7":return h.sha(h.canonical(cm_r7_contract()))
    if phase=="ul2b-r7":
        from . import ul2b
        return ul2b.r7_contract_sha()
    if phase=="cm2-r6":return h.sha(h.canonical(cm_r6_contract()))
    if phase=="ul2b-r6":
        from . import ul2b
        return ul2b.r6_contract_sha()
    if phase=="cm2-r5":return h.sha(h.canonical(cm_r5_contract()))
    if phase=="ul2b-r5":
        from . import ul2b
        return ul2b.r5_contract_sha()
    if phase=="cm2-r4":return h.sha(h.canonical(cm_r4_contract()))
    if phase=="ul2b-r4":
        from . import ul2b
        return ul2b.r4_contract_sha()
    if phase=="cm2-r3":return h.sha(h.canonical(cm_r3_contract()))
    if phase=="ul2b-r3":
        from . import ul2b
        return ul2b.r3_contract_sha()
    if phase=="cm2-r2":return h.sha(h.canonical(cm_r2_contract()))
    if phase=="ul2b-r2":
        from . import ul2b
        return ul2b.r2_contract_sha()
    if phase=="cm2-r1":return h.sha(h.canonical(cm_r1_contract()))
    if phase=="ul2b-r1":
        from . import ul2b
        return ul2b.r1_contract_sha()
    if phase=="ul2b":
        from . import ul2b
        return ul2b.contract_sha()
    return HOST_SHA

def slot_path(root, phase):
    return root / ("iarl_"+phase+"_native_once_"+phase_sha(phase))

def cm_inputs(args, plan):
    d1=args.d1.resolve(strict=True)
    m,c=h.r38_plan(d1)
    held=plan["cm2"]
    need(c["joints"]==held["joint_names"] and m["substeps"]==10 and m["control_dt"]==.02 and m["physics_dt"]==.002,"CM_MECHANICS")
    # Generate the exact fixture data from the immutable host plan, not an unpinned new optimization.
    variants={k:h.cm_fixture_xml(d1,held,k=="object") for k in ("object","no_object")}
    for k,d in variants.items():
        need({n:h.sha(v) for n,v in d.items()}==held["fixture_xml_sha256"][k],"CM_XML_PIN")
    mesh={}
    for name,r in m["mesh_receipts"].items():
        p=args.playground.resolve(strict=True)/name
        need(p.is_file() and not p.is_symlink() and p.stat().st_size==r["bytes"] and raw_sha(p)==r["sha256"],"CM_MESH_"+p.name)
        need(p.name not in mesh,"CM_MESH_BASENAME");mesh[p.name]=p
    # Compare the static FK reference using exact old geometry/pose; no recalc-based change.
    q0=np.asarray(held["qpos_reset"]);q1=q0.copy();q1[7:]=held["q_target_reach"]
    original=ET.parse(d1/"lm2_robot.xml").getroot()
    a=np.asarray(held["fixture"]["center_A_m"]);b=np.asarray(held["fixture"]["center_B_m"]);rad=held["fixture"]["radius_m"]
    path=[h.cm_fk(original,m,q0+(q1-q0)*t) for t in np.linspace(0,1,65)]
    actual=[h.cm_gap(a,path[0]["left_hand_collision"],rad),h.cm_gap(a,path[-1]["left_hand_collision"],rad),
            min(h.cm_gap(a,g,rad) for f in path for n,g in f.items() if n!="left_hand_collision"),
            min(h.cm_gap(b,g,rad) for f in path for g in f.values())]
    expected=[held["fixture"][k] for k in ("initial_gap_A_m","planned_end_gap_A_m","min_other_geom_gap_A_m","min_all_geom_gap_B_m")]
    need(np.allclose(actual,expected,rtol=0,atol=1e-9),"CM_STATIC_FK")
    return m,c,mesh,variants

def ul_inputs(args, plan, *, native=True):
    u=args.ul_source.resolve(strict=True)
    if native:
        need(git(u,"rev-parse","HEAD")==UPSTREAM and not git(u,"status","--porcelain","--untracked-files=normal"),"UL_UPSTREAM_CLEAN_PIN")
    for name,blob in {**h.UL_PINS,**h.UL2_EXTRA,**UL_EXTRA}.items():h.pinned(u/name,blob)
    clip,info=h.load_clip(args.clip.resolve(strict=True))
    obj=h.object_asset(u/"ultra/data/assets/objects/diverse"/h.OBJ_NAME)
    need(info["sha256"]==plan["ul2"]["motion"]["sha256"] and obj["name"]==plan["ul2"]["object"]["name"] and obj["file_sha256"]==plan["ul2"]["object"]["file_sha256"] and obj["git_blobs"]==plan["ul2"]["object"]["git_blobs"] and np.allclose(obj["aabb_span_m"],plan["ul2"]["object"]["aabb_span_m"],atol=1e-10,rtol=0),"UL_HOST_ASSET")
    weights=args.teacher.resolve(strict=True)
    need(raw_sha(weights)==h.WEIGHT_SHA,"UL_WEIGHT_SHA")
    model,norm,amp,desc=h.load_teacher(weights)
    joints,_=h.urdf_inventory((u/"ultra/data/assets/g1/g1_29dof.urdf").read_bytes())
    order=list(joints)
    need(order==h.literal_assignment((u/"ultra/sim2sim_teacher.py").read_bytes(),"JOINT_NAMES_29"),"UL_ORDER")
    lim=np.asarray([joints[n]["range"] for n in order]);eff=np.asarray([joints[n]["effort"] for n in order])
    return clip,model,norm,amp,order,lim,eff

def admission(args, plan):
    backend={}
    if args.phase in CM_PHASES:
        cm_inputs(args,plan)
        if args.phase in CM_POLICY_PHASES:
            material=cm_parent_material(args)
            backend=dict(backend_contract=cm_r11_contract() if args.phase=="cm2-r11" else cm_r10_contract() if args.phase=="cm2-r10" else cm_r9_contract() if args.phase=="cm2-r9" else cm_r8_contract() if args.phase=="cm2-r8" else cm_r7_contract() if args.phase=="cm2-r7" else cm_r6_contract() if args.phase=="cm2-r6" else cm_r5_contract() if args.phase=="cm2-r5" else cm_r4_contract() if args.phase=="cm2-r4" else cm_r3_contract() if args.phase=="cm2-r3" else cm_r2_contract() if args.phase=="cm2-r2" else cm_r1_contract(),parent=material["receipt"],static_preflight=cm_r1_preflight(args,plan,material))
    elif args.phase in UL_B_PHASES:
        from . import ul2b
        backend=dict(backend_contract=ul2b.r9_contract() if args.phase=="ul2b-r9" else ul2b.r8_contract() if args.phase=="ul2b-r8" else ul2b.r7_contract() if args.phase=="ul2b-r7" else ul2b.r6_contract() if args.phase=="ul2b-r6" else ul2b.r5_contract() if args.phase=="ul2b-r5" else ul2b.r4_contract() if args.phase=="ul2b-r4" else ul2b.r3_contract() if args.phase=="ul2b-r3" else ul2b.r2_contract() if args.phase=="ul2b-r2" else ul2b.r1_contract() if args.phase=="ul2b-r1" else ul2b.contract(),static_preflight=ul2b.preflight(args,plan))
    else:ul_inputs(args,plan)
    return dict(schema="IARL_CMUL_NATIVE_ONCE_1",phase=args.phase,head=args.expected_head,host_sha256=phase_sha(args.phase),
                episode_schedule=schedule(args.phase,plan),controls_cap=CAP[args.phase],optimizer_updates=0,training_transitions=0,
                dt=DT[args.phase],substeps=SUBSTEPS[args.phase],guards=GUARDS[args.phase],
                source_sha256=raw_sha(Path(__file__)),python=sys.executable,
                wall_seconds=DEADLINE[args.phase],output_cap=OUTPUT_CAP,log_cap=LOG_CAP,
                gpu_memory_cap_mib=GPU_CAP if args.phase=="ul2" else None,
                gpu_scheduling="cpu_only" if args.phase in UL_B_PHASES+CM_R38_PHASES else "owner_manual_no_busy_process_probe",runtime_authorized=False,**backend)

def array(x):
    # CPU values only, exact tensor capture after upstream refresh.
    return x.detach().cpu().numpy().copy() if hasattr(x,"detach") else np.asarray(x).copy()

def tilt_deg(q, *, xyzw=False):
    q=np.asarray(q,dtype=float)
    need(q.shape==(4,) and np.isfinite(q).all() and abs(np.linalg.norm(q)-1)<.01,"QUATERNION")
    x,y=(q[0],q[1]) if xyzw else (q[1],q[2])
    return float(np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1))))

def violation(phase,root,tilt,q,limits,forces,effort):
    for name,x in (("root",root),("tilt",tilt),("q",q),("forces",forces)):
        need(np.isfinite(x).all(),"NONFINITE_"+name)
    gap=float(max(0.,np.max(limits[:,0]-q),np.max(q-limits[:,1])))
    excess=float(max(0.,np.max(np.abs(forces)-effort)))
    g=GUARDS[phase]
    reason=None
    if root<g["root_min"] or tilt>g["tilt_max"]:reason="ROOT_GUARD"
    elif gap>g["joint_excess"]:reason="JOINT_LIMIT"
    elif excess>g["force_excess"]:reason="TORQUE_LIMIT"
    return reason,gap,excess

def cm_target(plan,mode,t):
    need(mode in CM_MODES and 0<=t<128,"CM_TARGET_INDEX")
    nominal=np.asarray(plan["q_target_nominal"])
    reach=np.asarray(plan["q_target_reach"])
    if mode=="CONTACT_OFF" or t<16:alpha=0.
    elif t<64:alpha=(t-15)/48
    elif t<96:alpha=1.
    else:alpha=(127-t)/32
    alpha=alpha*alpha*(3-2*alpha)
    return nominal+alpha*(reach-nominal)

def episode_init(ep):
    need(not (ep/"journal.jsonl").exists(),"JOURNAL_EXISTS")
    with (ep/"journal.jsonl").open("xb") as f:f.flush();os.fsync(f.fileno())

def step_begin(ep,k,action):
    append_event(ep/"journal.jsonl",dict(event="dispatch",control=k,action=np.asarray(action).tolist()))

def step_end(ep,k,row):
    append_event(ep/"journal.jsonl",dict(event="result",control=k,**row))

def episode_end(ep, reason, reset_info, extra=None, *, max_journal_bytes=LOG_CAP):
    rows=read_journal(ep, max_bytes=max_journal_bytes)
    write_new(ep/"result.json",dict(reason=reason,reset=reset_info,steps=len(rows),
        physics_substeps=sum(x["substeps"] for x in rows),journal_sha256=raw_sha(ep/"journal.jsonl"),
        extra=extra or {},compiled_sha256=raw_sha(ep/"compiled.json"),optimizer_updates=0,training_transitions=0))
    return rows

def read_journal(ep, *, max_bytes=LOG_CAP):
    path=ep/"journal.jsonl"
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=max_bytes,"JOURNAL_FILE")
    events=[json.loads(s) for s in path.read_text().splitlines()]
    need(len(events)%2==0,"PENDING_CONTROL")
    rows=[]
    for i in range(0,len(events),2):
        d,r=events[i:i+2];k=i//2
        need(d["event"]=="dispatch" and r["event"]=="result" and d["control"]==r["control"]==k,"JOURNAL_ORDER")
        need(np.asarray(d["action"]).shape==(29,) and np.isfinite(d["action"]).all(),"ACTION_ABI")
        need(not rows or rows[-1]["terminal"] is None,"POST_TERMINAL_CONTROL")
        rows.append(dict(r,action=d["action"]))
    return rows

def cm_compile(args,plan,ep):
    import mujoco
    need(mujoco.__version__=="3.2.7","CM_MUJOCO_VERSION")
    m,c,mesh,variants=cm_inputs(args,plan)
    presence=args.mode not in ("NO_OBJECT","R38_STANCE","R38_REACH_NO_OBJECT","LP1_STANCE","LP1_REACH_NO_OBJECT","LP1_HOLD_STANCE","LP1_HOLD_REACH_NO_OBJECT","LP1_HOLD2_STANCE","LP1_HOLD2_REACH_NO_OBJECT","LP1_HOLD3_STANCE","LP1_HOLD3_REACH_NO_OBJECT","LP1_HOLD4_STANCE","LP1_HOLD4_REACH_NO_OBJECT","LP1_HOLD5_STANCE","LP1_HOLD5_REACH_NO_OBJECT")
    files=variants["object" if presence else "no_object"]
    # Use an absolute, verified mesh path for each unchanged mesh basename.
    # No mesh asset bytes are copied to the evidence output.
    robot=ET.fromstring(files["cm2_robot.xml"])
    for el in robot.findall(".//asset/mesh"):
        name=Path(el.get("file")).name
        need(name in mesh,"CM_MESH_MAPPING");el.set("file",str(mesh[name]))
    for n,b in (("cm2_robot.xml",ET.tostring(robot,encoding="utf-8")),("cm2_scene.xml",files["cm2_scene.xml"])):
        with (ep/n).open("xb") as f:f.write(b)
    model=mujoco.MjModel.from_xml_path(str(ep/"cm2_scene.xml"))
    def id_(kind,name):
        i=mujoco.mj_name2id(model,kind,name);need(i>=0,"CM_NATIVE_NAME_"+name);return i
    ji=[id_(mujoco.mjtObj.mjOBJ_JOINT,n) for n in c["joints"]]
    ai=[id_(mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in c["actuators"]]
    need((model.nq,model.nv,model.nu)==(36,35,29) and ji==list(range(1,30)) and ai==list(range(29)),"CM_NATIVE_DIMENSIONS")
    need(model.jnt_type[0]==mujoco.mjtJoint.mjJNT_FREE and abs(model.opt.timestep-.002)<1e-12,"CM_NATIVE_FREE_CLOCK")
    fields=("jnt_range","jnt_axis","jnt_actfrclimited","jnt_actfrcrange","dof_armature","dof_damping",
           "actuator_biasprm","actuator_ctrllimited","actuator_ctrlrange","actuator_forcelimited","actuator_forcerange",
           "actuator_gainprm","actuator_gear","actuator_trntype")
    for field in fields:need(np.allclose(getattr(model,field),c[field],atol=1e-8,rtol=0),"CM_COMPILED_"+field)
    need(np.array_equal(model.jnt_qposadr[ji],c["qposadr"]) and np.array_equal(model.jnt_dofadr[ji],c["dofadr"])
         and np.array_equal(model.actuator_trnid[:,0],c["trnid"]),"CM_NATIVE_ADDRESS")
    # Compile a no-tray model; verify robot inertial descriptors against original D1 XML
    # by also compiling original D1 scene with same verified absolute mesh path.
    source=ET.parse(args.d1/"lm2_robot.xml").getroot()
    for el in source.findall(".//asset/mesh"):el.set("file",str(mesh[Path(el.get("file")).name]))
    base_scene=ET.parse(args.d1/"lm2_scene.xml").getroot()
    base_scene.find("include").set("file","base_robot.xml")
    for name,blob in (("base_robot.xml",ET.tostring(source,encoding="utf-8")),("base_scene.xml",ET.tostring(base_scene,encoding="utf-8"))):
        with (ep/name).open("xb") as f:f.write(blob)
    base=mujoco.MjModel.from_xml_path(str(ep/"base_scene.xml"))
    for i in range(1,model.nbody):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i)
        j=mujoco.mj_name2id(base,mujoco.mjtObj.mjOBJ_BODY,name);need(j>=0,"CM_BODY_IDENTITY")
        for field in ("body_mass","body_inertia","body_ipos","body_iquat","body_pos","body_quat"):
            need(np.allclose(getattr(model,field)[i],getattr(base,field)[j],atol=1e-9,rtol=0),"CM_INERTIA_"+name)
    gid=lambda n:id_(mujoco.mjtObj.mjOBJ_GEOM,n)
    floor=gid("floor");hands={gid("left_hand_collision"):"left",gid("right_hand_collision"):"right"}
    feet={gid("left_foot"),gid("right_foot")}
    parts={gid("cm2_part_"+k):k for k in ("A","B")} if presence else {}
    actual={frozenset((int(g),int(j))) for g,j in zip(model.pair_geom1,model.pair_geom2)}
    # Source original pairs compared by names, not model geom integer positions.
    names=lambda md,x:mujoco.mj_id2name(md,mujoco.mjtObj.mjOBJ_GEOM,int(x))
    old_pairs={frozenset((names(base,g),names(base,j))) for g,j in zip(base.pair_geom1,base.pair_geom2)
               if "lm2_empty_tray_geom" not in (names(base,g),names(base,j)) and not any("holder" in n for n in (names(base,g),names(base,j)))}
    expected={frozenset((gid(n),gid(j))) for n,j in [tuple(x) for x in old_pairs]}
    if presence:
        expected|={frozenset((gid("cm2_part_"+p["part"]),gid(p["robot_geom"]))) for p in plan["cm2"]["fixture"]["explicitly_pair_with"]}
    need(actual==expected and len(old_pairs)==5 and len(actual)==(31 if presence else 5),"CM_PAIR_COMPILE")
    if args.phase=="cm2-r11":
        # Fix MJX-inherited 3-iteration solver cap post-compile so 3-6N hand contact converges cleanly alongside ~327N foot contacts.
        model.opt.iterations=CM_R11_SOLVER_ITER
        model.opt.ls_iterations=CM_R11_SOLVER_LS_ITER
        need(int(model.opt.iterations)==CM_R11_SOLVER_ITER and int(model.opt.ls_iterations)==CM_R11_SOLVER_LS_ITER,"CM_R11_SOLVER_OPT")
    write_new(ep/"compiled.json",dict(mujoco=mujoco.__version__,nq=36,nv=35,nu=29,pairs=len(actual),
              body_masses=model.body_mass.tolist(),robot_inertia_parity=True,compiled_limits=c,
              original_mesh_count=len(mesh),scene_sha256=raw_sha(ep/"cm2_scene.xml"),robot_sha256=raw_sha(ep/"cm2_robot.xml"),
              **(dict(solver_iterations=int(model.opt.iterations),solver_ls_iterations=int(model.opt.ls_iterations)) if args.phase=="cm2-r11" else {})))
    return mujoco,model,parts,hands,feet,floor,np.asarray(c["jnt_range"])[1:],np.asarray(c["jnt_actfrcrange"])[1:,1]

def cm_contacts(mj,model,data,parts,hands,feet,floor):
    pairs={"A":0.,"B":0.};unexpected=0.;all_part=0.;supported=set();self_force=0.
    tmp=np.zeros(6);records=[]
    for n in range(data.ncon):
        c=data.contact[n];g1,g2=int(c.geom1),int(c.geom2)
        if c.efc_address<0:continue
        mj.mj_contactForce(model,data,n,tmp);need(np.isfinite(tmp).all(),"CM_FORCE_FINITE")
        force=max(0.,float(tmp[0]))
        records.append(dict(geom1=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,g1),geom2=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,g2),normal_N=force))
        if g1 in parts or g2 in parts:
            pid,other=(g1,g2) if g1 in parts else (g2,g1)
            all_part+=force
            if hands.get(other)=="left":pairs[parts[pid]]+=force
            else:unexpected+=force
        elif floor in (g1,g2):
            other=g2 if g1==floor else g1
            if other in feet and force>=1:supported.add(other)
            elif other not in feet:unexpected+=force
        else:self_force+=force
    return pairs,all_part,unexpected,len(supported),self_force,records

def cm_numpy_actor(parts,obs):
    """Independent float32 forward of the retained Brax SiLU/tanh actor."""
    norm,actor,_=parts
    z=(np.asarray(obs,np.float32)-norm["mean"]["state"])/norm["std"]["state"]
    for i in range(4):
        layer=actor["params"][f"hidden_{i}"]
        z=z@layer["kernel"]+layer["bias"]
        if i<3:z=z/(1.+np.exp(-np.clip(z,-80.,80.)))
    return np.tanh(z[:29]).astype(np.float32)

def cm_r38_cpu_cuda_path():
    """Avoid JAX 0.4.35's Path(None) on the installed CUDA namespace."""
    # JAX consults CUDA_ROOT before importing nvidia.cuda_nvcc. Retain a
    # configured value and leave ordinary packages / clean CPU venvs alone.
    if "CUDA_ROOT" in os.environ:
        return
    from importlib.util import find_spec
    try:
        spec=find_spec("nvidia.cuda_nvcc")
    except ModuleNotFoundError as e:
        if e.name not in ("nvidia","nvidia.cuda_nvcc"):
            raise
        return
    if spec is None or spec.origin is not None or spec.submodule_search_locations is None:
        return
    # A namespace has no __file__, but its actual installation paths exist.
    roots={Path(x).resolve() for x in spec.submodule_search_locations if Path(x).is_dir()}
    need(len(roots)==1,"CM_R38_CUDA_NAMESPACE_PATH_SET_CUDA_ROOT")
    os.environ["CUDA_ROOT"]=str(next(iter(roots)))

def cm_r38_material(args):
    """Read-only existing ledger + exact typed Brax restore on CPU; never restore Adam."""
    from research.loco_manipulation import runtime as rt, interface as abi
    from research.active_recovery import terrain_runtime as terrain
    from types import SimpleNamespace
    r=terrain.retained_training()
    entry=r["checkpoints"][1]; root=Path(r["slot"])
    c=cm_r1_contract()
    need(entry["policy"]["sha256"]==c["r38_policy_sha256"] and entry["fullstate"]["sha256"]==c["r38_fullstate_sha256"]
         and entry["normalizer_count"]==c["normalizer_count"] and entry["steps"]==9961472,"CM_R38_LEDGER_PIN")
    path=root/entry["policy"]["name"]
    parts=rt.policy_schema(terrain.read_pinned(path,entry["policy"]),c["normalizer_count"])
    rt.fullstate_policy(terrain.read_pinned(root/entry["fullstate"]["name"],entry["fullstate"]),parts,entry["steps"])
    old=json.loads((root/"plan.json").read_bytes())
    mechanics=abi.inspect_playground(args.playground.resolve(strict=True))
    m,inv=h.r38_plan(args.d1.resolve(strict=True))
    need(all(mechanics[k]==m[k] for k in ("joints","actuators","default_pose","joints_declared","contact_pairs",
                                        "mesh_receipts","control_dt","physics_dt","substeps")),"CM_R38_MECHANICS")
    # Reuse the exact historical typed loader (architecture and normalizer).
    # CPU inference only; no environment dispatch, vendor patch, or optimizer.
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("JAX_PLATFORMS")=="cpu","CM_R38_CPU_ENV")
    cm_r38_cpu_cuda_path()
    import jax
    import jax.numpy as jp
    import brax
    import jaxlib
    from flax import serialization
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks
    from m463_gate3_cp_eval import h4_shared_frozen_loader
    need(jax.__version__==jaxlib.__version__=="0.4.35" and brax.__version__=="0.12.1" and jax.default_backend()=="cpu"
         and not jax.config.x64_enabled and jax.process_count()==1,"CM_R38_CPU_BACKEND")
    net,typed=h4_shared_frozen_loader(29,SimpleNamespace(network_factory=old["parent_config"]["network_factory"]),
        networks,running_statistics,serialization,jax,jp,np,typed=True)(path)
    for a,b in zip(parts,typed):rt.tree_exact(a,serialization.to_state_dict(b),"CM_R38_TYPED")
    policy=jax.jit(networks.make_inference_fn(net)((typed[0],typed[1]),deterministic=True))
    def act(obs):
        obs=np.asarray(obs,np.float32)
        need(obs.shape==(103,) and np.isfinite(obs).all(),"CM_R38_OBS")
        action,_=policy({"state":jp.asarray(obs),"privileged_state":jp.zeros(216,jp.float32)},jax.random.PRNGKey(0))
        a=np.asarray(action,np.float32)
        need(a.shape==(29,) and np.isfinite(a).all() and np.max(np.abs(a))<=1.,"CM_R38_ACTION")
        need(np.allclose(a,cm_numpy_actor(parts,obs),rtol=0,atol=5e-6),"CM_R38_ACTOR_ORACLE")
        return a
    for x in (np.zeros(103,np.float32),np.linspace(-.2,.2,103,dtype=np.float32)):act(x)
    return dict(act=act,parts=parts,default=np.asarray(mechanics["default_pose"],np.float32),
                receipt=dict(policy_sha256=entry["policy"]["sha256"],fullstate_sha256=entry["fullstate"]["sha256"],
                    normalizer_count=entry["normalizer_count"],typed_restore=True,fullstate_policy_exact=True,
                    retained_training_plan=r["plan_sha256"],source_blobs=mechanics["source_blobs"],
                    cpu_actor_reference_max_tolerance=5e-6,physics_substeps=0))

def cm_lp1_material(args):
    """Load the pinned LP1 lateral-push walking policy (.npz) in pure NumPy.
    Same 103D actor observation, 29D action, 0.5 scale and default_pose as R38;
    no JAX/Brax/overlay imports or optimizer updates.
    """
    p=args.lp1_policy.resolve(strict=True)
    need(p.is_file() and not p.is_symlink(),"CM_LP1_POLICY_MISSING")
    raw=p.read_bytes()
    need(len(raw)==CM_LP1_PIN["bytes"] and h.sha(raw)==CM_LP1_PIN["sha256"],"CM_LP1_POLICY_PIN")
    m,_=h.r38_plan(args.d1.resolve(strict=True))
    default=np.asarray(m["default_pose"],np.float32)
    need(default.shape==(29,) and np.isfinite(default).all(),"CM_LP1_DEFAULT_POSE")
    with np.load(p,allow_pickle=False) as z:
        mean=np.asarray(z["mean_state"],np.float32)
        std=np.asarray(z["std_state"],np.float32)
        need(mean.shape==std.shape==(103,) and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std>0),"CM_LP1_NORM")
        knames=[k for k in z.files if k.startswith("policy__hidden_") and k.endswith("__kernel")]
        n_layers=1+max(int(k.split("__")[1][7:]) for k in knames)
        need(n_layers>=2,"CM_LP1_LAYERS")
        layers=[(np.asarray(z[f"policy__hidden_{i}__kernel"],np.float32),
                 np.asarray(z[f"policy__hidden_{i}__bias"],np.float32)) for i in range(n_layers)]
    dim=103
    for i,(k,b) in enumerate(layers):
        need(k.ndim==2 and b.ndim==1 and k.shape[0]==dim and k.shape[1]==b.shape[0]
             and np.isfinite(k).all() and np.isfinite(b).all(),"CM_LP1_SHAPE_"+str(i))
        dim=k.shape[1]
    need(dim==58,"CM_LP1_OUTPUT_DIM")
    def _fwd(obs,dtype):
        x=(obs.astype(dtype)-mean.astype(dtype))/std.astype(dtype)
        for i,(k,b) in enumerate(layers):
            x=x@k.astype(dtype)+b.astype(dtype)
            if i<len(layers)-1:x=x/(dtype(1.)+np.exp(-np.clip(x,dtype(-60.),dtype(60.))))
        return np.tanh(x[:29])
    def act(obs):
        obs=np.asarray(obs,np.float32)
        need(obs.shape==(103,) and np.isfinite(obs).all(),"CM_LP1_OBS")
        a=_fwd(obs,np.float32).astype(np.float32)
        need(a.shape==(29,) and np.isfinite(a).all() and np.max(np.abs(a))<=1.,"CM_LP1_ACTION")
        need(np.allclose(a,_fwd(obs,np.float64),rtol=0,atol=1e-5),"CM_LP1_ACTOR_ORACLE")
        return a
    for x in (np.zeros(103,np.float32),np.linspace(-.2,.2,103,dtype=np.float32)):act(x)
    return dict(act=act,default=default,
                receipt=dict(policy_kind="LP1_NPZ",policy_file=CM_LP1_PIN["file"],
                    policy_sha256=CM_LP1_PIN["sha256"],policy_bytes=CM_LP1_PIN["bytes"],
                    steps=CM_LP1_PIN["steps"],parent=CM_LP1_PIN["parent"],
                    layer_shapes=[[list(k.shape),list(b.shape)] for k,b in layers],
                    cpu_actor_reference_max_tolerance=1e-5,physics_substeps=0))

def cm_parent_material(args):
    return cm_lp1_material(args) if args.phase in CM_LP1_PHASES else cm_r38_material(args)

def cm_yaw(quat):
    w,x,y,z=quat
    return float(math.atan2(2.*(w*z+x*y),1.-2.*(y*y+z*z)))

def cm_r7_cmd(qpos,sensors,ref_xy,ref_yaw,*,dead_xy=CM_R7_DEAD_XY,dead_yaw=CM_R7_DEAD_YAW,kp=CM_R7_KP,kd=CM_R7_KD,cmd_max=CM_R7_CMD_MAX):
    """Bounded local-frame root-position hold command for LP1 so arm reach does not trigger backward drift."""
    qpos=np.asarray(qpos,float);ref_xy=np.asarray(ref_xy,float)
    need(qpos.shape==(36,) and ref_xy.shape==(2,) and np.isfinite(qpos).all() and np.isfinite(ref_xy).all() and math.isfinite(ref_yaw),"CM_R7_CMD_ABI")
    yaw=cm_yaw(qpos[3:7]);cy,sy=math.cos(yaw),math.sin(yaw)
    dx_w,dy_w=float(ref_xy[0]-qpos[0]),float(ref_xy[1]-qpos[1])
    ex_raw=cy*dx_w+sy*dy_w;ey_raw=-sy*dx_w+cy*dy_w
    eyaw_raw=math.atan2(math.sin(ref_yaw-yaw),math.cos(ref_yaw-yaw))
    dz=lambda v,d:math.copysign(max(0.,abs(v)-d),v)
    lv=np.asarray(sensors["linvel"],float);gy=np.asarray(sensors["gyro"],float)
    vx=float(np.clip(kp[0]*dz(ex_raw,dead_xy)-kd[0]*lv[0],-cmd_max[0],cmd_max[0]))
    vy=float(np.clip(kp[1]*dz(ey_raw,dead_xy)-kd[1]*lv[1],-cmd_max[1],cmd_max[1]))
    vyaw=float(np.clip(kp[2]*dz(eyaw_raw,dead_yaw)-kd[2]*gy[2],-cmd_max[2],cmd_max[2]))
    return np.array([vx,vy,vyaw],dtype=np.float32)

def cm_r8_cmd(qpos,sensors,ref_xy,ref_yaw):
    return cm_r7_cmd(qpos,sensors,ref_xy,ref_yaw,dead_xy=CM_R8_DEAD_XY,dead_yaw=CM_R8_DEAD_YAW,kp=CM_R8_KP,kd=CM_R8_KD,cmd_max=CM_R8_CMD_MAX)

def cm_r9_cmd(qpos,sensors,ref_xy,ref_yaw,integral,*,ki=CM_R9_KI,int_max=CM_R9_INT_MAX,cmd_max=CM_R8_CMD_MAX):
    """Leaky-integral + PD local-frame root hold so LP1 holds ~-25mm steady-state without .28 rad saturation."""
    qpos=np.asarray(qpos,float);ref_xy=np.asarray(ref_xy,float);integral=np.asarray(integral,float)
    need(qpos.shape==(36,) and ref_xy.shape==(2,) and integral.shape==(3,) and np.isfinite(qpos).all()
         and np.isfinite(ref_xy).all() and np.isfinite(integral).all() and math.isfinite(ref_yaw),"CM_R9_CMD_ABI")
    yaw=cm_yaw(qpos[3:7]);cy,sy=math.cos(yaw),math.sin(yaw)
    dx_w,dy_w=float(ref_xy[0]-qpos[0]),float(ref_xy[1]-qpos[1])
    ex_raw=cy*dx_w+sy*dy_w;ey_raw=-sy*dx_w+cy*dy_w
    eyaw_raw=math.atan2(math.sin(ref_yaw-yaw),math.cos(ref_yaw-yaw))
    dz=lambda v,d:math.copysign(max(0.,abs(v)-d),v)
    ex,ey,eyaw=dz(ex_raw,CM_R8_DEAD_XY),dz(ey_raw,CM_R8_DEAD_XY),dz(eyaw_raw,CM_R8_DEAD_YAW)
    im=np.asarray(int_max,float)
    new_int=np.clip(CM_R9_INT_LEAK*integral+.02*np.array([ex,ey,eyaw],float),-im,im)
    lv=np.asarray(sensors["linvel"],float);gy=np.asarray(sensors["gyro"],float)
    vx=float(np.clip(CM_R8_KP[0]*ex+ki[0]*new_int[0]-CM_R8_KD[0]*lv[0],-cmd_max[0],cmd_max[0]))
    vy=float(np.clip(CM_R8_KP[1]*ey+ki[1]*new_int[1]-CM_R8_KD[1]*lv[1],-cmd_max[1],cmd_max[1]))
    vyaw=float(np.clip(CM_R8_KP[2]*eyaw+ki[2]*new_int[2]-CM_R8_KD[2]*gy[2],-cmd_max[2],cmd_max[2]))
    return np.array([vx,vy,vyaw],dtype=np.float32),new_int

def cm_r10_cmd(qpos,sensors,ref_xy,ref_yaw,integral):
    return cm_r9_cmd(qpos,sensors,ref_xy,ref_yaw,integral,ki=CM_R10_KI,int_max=CM_R10_INT_MAX,cmd_max=CM_R10_CMD_MAX)

def cm_r38_observation(q,v,sensors,default,phase,history,*,command=None):
    # Port of m457_sim2sim_cpu.cpu_observation (actor only), no observation
    # noise for the matched fixture diagnostic. Source post-observation clock
    # update is preserved; previous *effective* action is recorded separately.
    cmd=np.zeros(3,np.float32) if command is None else np.asarray(command,np.float32)
    need(np.asarray(q).shape==(36,) and np.asarray(v).shape==(35,) and np.asarray(default).shape==(29,)
         and np.asarray(history).shape==(29,) and np.asarray(phase).shape==(2,) and cmd.shape==(3,)
         and np.isfinite(cmd).all() and all(np.asarray(sensors[k]).shape==(3,) for k in ("linvel","gyro")),"CM_OBS_COMPONENTS")
    g=np.asarray(sensors["imu_matrix"],float).reshape(3,3)
    need(np.allclose(g.T@g,np.eye(3),atol=1e-6,rtol=0),"CM_IMU_MATRIX")
    obs=np.hstack((sensors["linvel"],sensors["gyro"],g.T@np.array([0.,0.,-1.]),
                   cmd,np.asarray(q)[7:]-default,np.asarray(v)[6:],
                   history,np.cos(phase),np.sin(phase))).astype(np.float32)
    need(obs.shape==(103,) and np.isfinite(obs).all(),"CM_R38_OBSERVATION")
    return obs

def cm_sensors(mj,model,data):
    def sensor(name):
        i=mj.mj_name2id(model,mj.mjtObj.mjOBJ_SENSOR,name);need(i>=0 and model.sensor_dim[i]==3,"CM_R38_SENSOR_"+name)
        a=model.sensor_adr[i];return data.sensordata[a:a+3].tolist()
    site=mj.mj_name2id(model,mj.mjtObj.mjOBJ_SITE,"imu_in_pelvis");need(site>=0,"CM_R38_IMU")
    return dict(linvel=sensor("local_linvel_pelvis"),gyro=sensor("gyro_pelvis"),imu_matrix=data.site_xmat[site].tolist())

def cm_hand_gap(plan,center,axis):
    # The pinned left hand is a .05-m radius capsule, half-length .025 m.
    center,axis=np.asarray(center,float),np.asarray(axis,float)
    need(center.shape==axis.shape==(3,) and np.isfinite(center).all() and
         abs(np.linalg.norm(axis)-1)<1e-6,"CM_GAP_GEOM")
    c=np.asarray(plan["fixture"]["center_A_m"],float)
    nearest=center+axis*np.clip(np.dot(c-center,axis),-.025,.025)
    return float(np.linalg.norm(c-nearest)-.05-plan["fixture"]["radius_m"])

def cm_r1_target(mode,control,raw,default,lim,previous,gap,old_gap,force,joint_idx):
    """Bound a single shoulder residual; protect the actual balance action.
    No contact force is applied externally. Force feedback affects only target.
    """
    need(mode in CM_R1_MODES and np.isfinite([previous,gap,old_gap,force]).all() and force>=0,"CM_R1_MAP")
    need(isinstance(joint_idx,(int,np.integer)) and not isinstance(joint_idx,(bool,np.bool_)) and 0<=joint_idx<29,"CM_R1_JOINT_INDEX")
    alpha=(0. if control<16 else (control-15)/48 if control<64 else 1. if control<96 else (127-control)/32)
    desired=CM_R1_RESIDUAL*alpha*alpha*(3.-2.*alpha)
    if mode=="R38_STANCE":desired=0.
    step=CM_R1_SLEW*.02
    if mode in ("R38_CONTACT_OFF","R38_CONTACT_ON","R38_WRONG_PART"):
        # Same reach schedule in OFF and ON; OFF has positive clearance.
        clearance=CM_R1_CLEAR if mode=="R38_CONTACT_OFF" else -.002
        approaching=max(0.,(old_gap-gap)/.02)
        margin=gap-clearance-.04*approaching
        if desired>previous:desired=min(desired,previous+step*np.clip(margin/CM_R1_SLOW,0.,1.))
        if margin<0.:desired=min(desired,max(0.,previous-step))
        if force>CM_R1_FORCE:desired=min(desired,max(0.,previous-step*np.clip((force-CM_R1_FORCE)/CM_R1_FORCE,0.,1.)))
    residual=float(np.clip(desired,max(0.,previous-step),min(CM_R1_RESIDUAL,previous+step)))
    raw_target=(default+np.float32(.5)*raw).astype(np.float64)
    requested=raw_target.copy();requested[joint_idx]-=residual
    target=np.clip(requested,lim[:,0],lim[:,1])
    effective=((target-default)/.5).astype(np.float32)
    # No clipping beyond the already native control-range semantics.
    return target,effective,residual,raw_target

def cm_r2_target(mode,control,raw,default,lim,previous,gap,old_gap,force,joint_idx,elbow_idx,*,max_residual=CM_R2_MAX):
    """Measured-gap feedback; fixed allocation from archived local FK sensitivity.
    No external force, no change to lower-body action. Scalar residual state is
    replayable; cap and slew are diagnostic, not hardware-qualified limits.
    """
    need(mode in CM_R1_MODES and np.isfinite([previous,gap,old_gap,force]).all()
         and 0<=previous<=max_residual and force>=0 and joint_idx!=elbow_idx
         and all(isinstance(i,(int,np.integer)) and 0<=i<29 for i in (joint_idx,elbow_idx)),"CM_R2_MAP")
    step=CM_R1_SLEW*.02
    clearance=CM_R1_CLEAR if mode=="R38_CONTACT_OFF" else .002 if mode=="R38_REACH_NO_OBJECT" else -.002
    margin=gap-clearance-.04*max(0.,(old_gap-gap)/.02)
    delta=float(np.clip(.25*margin/(.43+.25*CM_R2_ELBOW_RATIO),-step,step))
    if mode!="R38_REACH_NO_OBJECT" and force>=1.:
        delta=float(np.clip(step*(CM_R1_FORCE-force)/CM_R1_FORCE,-step,step))
        if mode=="R38_CONTACT_OFF":delta=-step
    if control<16 or control>=96 or mode=="R38_STANCE":delta=-step
    residual=float(np.clip(previous+delta,0.,max_residual))
    raw_target=(default+np.float32(.5)*raw).astype(np.float64)
    requested=raw_target.copy()
    requested[joint_idx]-=residual
    requested[elbow_idx]-=CM_R2_ELBOW_RATIO*residual
    target=np.clip(requested,lim[:,0],lim[:,1])
    return target,((target-default)/.5).astype(np.float32),residual,raw_target

def cm_r3_target(mode,control,raw,default,lim,previous,gap,old_gap,force,joint_idx,elbow_idx,anchor,prior):
    """Same R2 gap/force feedback, but on a settle-anchored absolute pair.
    Replay reconstructs the anchor and last target from earlier journal rows.
    All other 27 targets keep the live raw R38 mapping. Never bypass joint limits.
    """
    t,_,residual,raw_target=cm_r2_target(mode,control,raw,default,lim,previous,gap,old_gap,force,
                                        joint_idx,elbow_idx,max_residual=CM_R3_MAX)
    if control>=16:
        ids=[joint_idx,elbow_idx]
        need(anchor is not None and prior is not None and np.isfinite(anchor).all()
             and np.isfinite(prior).all(),"CM_R3_ANCHOR")
        scale=np.array([1.,CM_R2_ELBOW_RATIO]);step=.02*CM_R1_SLEW*scale
        desired=anchor-scale*residual if control<96 else raw_target[ids]
        t[ids]=np.clip(np.clip(desired,prior-step,prior+step),lim[ids,0],lim[ids,1])
    return t,((t-default)/.5).astype(np.float32),residual,raw_target

def cm_r4_target(mode,control,raw,default,lim,previous,gap,old_gap,force,old_force,joint_idx,elbow_idx,anchor,prior):
    """Damped PD force-admittance and approach on the settle-anchored pair.
    Shoulder residual cap (.28 rad), slew (.5 rad/s) and all guards unchanged.
    """
    need(mode in CM_R1_MODES and np.isfinite([previous,gap,old_gap,force,old_force]).all()
         and 0<=previous<=CM_R3_MAX and force>=0 and old_force>=0 and joint_idx!=elbow_idx
         and all(isinstance(i,(int,np.integer)) and 0<=i<29 for i in (joint_idx,elbow_idx)),"CM_R4_MAP")
    step=CM_R1_SLEW*.02
    sens=.43+.25*CM_R4_ELBOW_RATIO
    clearance=CM_R1_CLEAR if mode=="R38_CONTACT_OFF" else .002 if mode=="R38_REACH_NO_OBJECT" else CM_R4_ON_GAP
    approaching=max(0.,(old_gap-gap)/.02)
    margin=gap-clearance-CM_R4_LOOKAHEAD*approaching
    delta=float(np.clip(CM_R4_GAIN*margin/sens,-step,step))
    if mode in ("R38_CONTACT_ON","R38_WRONG_PART") and force==0. and gap<CM_R4_TOUCH_GAP:
        delta=min(delta,CM_R4_TOUCH_STEP)
    if mode!="R38_REACH_NO_OBJECT" and force>0.:
        if mode=="R38_CONTACT_OFF":delta=-step
        else:
            f_pred=max(0.,2.*force-old_force)
            kf=CM_R4_KF_IN if f_pred<CM_R4_FORCE else CM_R4_KF_OUT
            delta=float(np.clip(kf*(CM_R4_FORCE-f_pred),-step,step))
    if control<16 or control>=96 or mode=="R38_STANCE":delta=-step
    residual=float(np.clip(previous+delta,0.,CM_R3_MAX))
    raw_target=(default+np.float32(.5)*raw).astype(np.float64)
    requested=raw_target.copy()
    requested[joint_idx]-=residual
    requested[elbow_idx]-=CM_R4_ELBOW_RATIO*residual
    t=np.clip(requested,lim[:,0],lim[:,1])
    if control>=16:
        ids=[joint_idx,elbow_idx]
        need(anchor is not None and prior is not None and np.isfinite(anchor).all()
             and np.isfinite(prior).all(),"CM_R4_ANCHOR")
        scale=np.array([1.,CM_R4_ELBOW_RATIO]);t_step=.02*CM_R1_SLEW*scale
        desired=anchor-scale*residual if control<96 else raw_target[ids]
        t[ids]=np.clip(np.clip(desired,prior-t_step,prior+t_step),lim[ids,0],lim[ids,1])
    return t,((t-default)/.5).astype(np.float32),residual,raw_target

def cm_r5_target(mode,control,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior):
    """Hover-then-press staged contact with deadband admittance and gentle release.
    Prevents premature pre-hold pushback and post-hold release tilt; .28 cap and guards unchanged.
    """
    need(mode in CM_R1_MODES and np.isfinite([previous,gap,old_gap,force,old_force,force_peak]).all()
         and 0<=previous<=CM_R3_MAX and force>=0 and old_force>=0 and force_peak>=0
         and isinstance(contact_substeps,(int,np.integer)) and not isinstance(contact_substeps,(bool,np.bool_))
         and 0<=contact_substeps<=10 and joint_idx!=elbow_idx
         and all(isinstance(i,(int,np.integer)) and 0<=i<29 for i in (joint_idx,elbow_idx)),"CM_R5_MAP")
    step=CM_R1_SLEW*.02
    sens=.43+.25*CM_R4_ELBOW_RATIO
    if control<16 or mode=="R38_STANCE":delta=-step
    elif control>=96:delta=-CM_R5_RELEASE_SLEW*.02
    else:
        in_press=control>=CM_R5_PRESS_START
        if mode=="R38_CONTACT_OFF":clearance=CM_R1_CLEAR
        elif mode=="R38_REACH_NO_OBJECT":clearance=.002 if in_press else CM_R5_HOVER_REACH
        else:clearance=CM_R4_ON_GAP if in_press else CM_R5_HOVER_ON
        approaching=max(0.,(old_gap-gap)/.02)
        margin=gap-clearance-CM_R4_LOOKAHEAD*approaching
        delta=float(np.clip(CM_R4_GAIN*margin/sens,-step,step))
        if mode in ("R38_CONTACT_ON","R38_WRONG_PART"):
            if not in_press:
                if force_peak>0.:delta=-.004
            else:
                if force_peak==0. and gap<CM_R4_TOUCH_GAP:
                    delta=min(delta,CM_R5_TOUCH_STEP)
                elif force_peak>0.:
                    f_pred=max(0.,2.*force-old_force)
                    f_eff=min(force,f_pred)
                    if force_peak>CM_R5_PEAK_RETREAT:
                        delta=float(np.clip(-.0008*(force_peak-CM_R5_PEAK_RETREAT),-.006,0.))
                    elif force>CM_R5_FORCE_HI:
                        delta=float(np.clip(-.0005*(force-CM_R5_FORCE_HI),-.003,0.))
                    elif contact_substeps<10:
                        delta=float(np.clip(.0025+.001*(CM_R5_FORCE_LO-force),0.,.0055))
                    elif f_eff<CM_R5_FORCE_LO:
                        delta=float(np.clip(.0016*(CM_R5_FORCE_LO-f_eff),0.,.0055))
                    else:delta=0.
        elif mode=="R38_CONTACT_OFF" and force_peak>0.:delta=-step
    residual=float(np.clip(previous+delta,0.,CM_R3_MAX))
    raw_target=(default+np.float32(.5)*raw).astype(np.float64)
    requested=raw_target.copy()
    requested[joint_idx]-=residual
    requested[elbow_idx]-=CM_R4_ELBOW_RATIO*residual
    t=np.clip(requested,lim[:,0],lim[:,1])
    if control>=16:
        ids=[joint_idx,elbow_idx]
        need(anchor is not None and prior is not None and np.isfinite(anchor).all()
             and np.isfinite(prior).all(),"CM_R5_ANCHOR")
        scale=np.array([1.,CM_R4_ELBOW_RATIO])
        t_step=.02*(CM_R5_RELEASE_SLEW if control>=96 else CM_R1_SLEW)*scale
        desired=anchor-scale*residual if control<96 else raw_target[ids]
        t[ids]=np.clip(np.clip(desired,prior-t_step,prior+t_step),lim[ids,0],lim[ids,1])
    return t,((t-default)/.5).astype(np.float32),residual,raw_target

def cm_r6_target(mode,control,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior):
    """LP1 parent Hover-then-Press with earlier seating (c=54), 4mm hover, 0.006 touch cap,
    [5.0,7.5] N deadband, >11 N peak retreat, and gentle 0.25 rad/s release; .28 cap unchanged.
    """
    need(mode in CM_R6_MODES and np.isfinite([previous,gap,old_gap,force,old_force,force_peak]).all()
         and 0<=previous<=CM_R3_MAX and force>=0 and old_force>=0 and force_peak>=0
         and isinstance(contact_substeps,(int,np.integer)) and not isinstance(contact_substeps,(bool,np.bool_))
         and 0<=contact_substeps<=10 and joint_idx!=elbow_idx
         and all(isinstance(i,(int,np.integer)) and 0<=i<29 for i in (joint_idx,elbow_idx)),"CM_R6_MAP")
    step=CM_R1_SLEW*.02
    sens=.43+.25*CM_R4_ELBOW_RATIO
    if control<16 or mode=="LP1_STANCE":delta=-step
    elif control>=96:delta=-CM_R5_RELEASE_SLEW*.02
    else:
        in_press=control>=CM_R6_PRESS_START
        if mode=="LP1_CONTACT_OFF":clearance=CM_R1_CLEAR
        elif mode=="LP1_REACH_NO_OBJECT":clearance=.002 if in_press else CM_R6_HOVER_REACH
        else:clearance=CM_R4_ON_GAP if in_press else CM_R6_HOVER_ON
        approaching=max(0.,(old_gap-gap)/.02)
        margin=gap-clearance-CM_R4_LOOKAHEAD*approaching
        delta=float(np.clip(CM_R4_GAIN*margin/sens,-step,step))
        if mode in ("LP1_CONTACT_ON","LP1_WRONG_PART"):
            if not in_press:
                if force_peak>0.:delta=-.004
            else:
                if force_peak==0. and gap<CM_R4_TOUCH_GAP:
                    delta=min(delta,CM_R6_TOUCH_STEP)
                elif force_peak>0.:
                    f_pred=max(0.,2.*force-old_force)
                    f_eff=min(force,f_pred)
                    if force_peak>CM_R5_PEAK_RETREAT:
                        delta=float(np.clip(-.0008*(force_peak-CM_R5_PEAK_RETREAT),-.006,0.))
                    elif force>CM_R5_FORCE_HI:
                        delta=float(np.clip(-.0005*(force-CM_R5_FORCE_HI),-.003,0.))
                    elif contact_substeps<10:
                        delta=float(np.clip(.003+.001*(CM_R5_FORCE_LO-force),0.,.006))
                    elif f_eff<CM_R5_FORCE_LO:
                        delta=float(np.clip(.0016*(CM_R5_FORCE_LO-f_eff),0.,.006))
                    else:delta=0.
        elif mode=="LP1_CONTACT_OFF" and force_peak>0.:delta=-step
    residual=float(np.clip(previous+delta,0.,CM_R3_MAX))
    raw_target=(default+np.float32(.5)*raw).astype(np.float64)
    requested=raw_target.copy()
    requested[joint_idx]-=residual
    requested[elbow_idx]-=CM_R4_ELBOW_RATIO*residual
    t=np.clip(requested,lim[:,0],lim[:,1])
    if control>=16 and mode!="LP1_STANCE":
        ids=[joint_idx,elbow_idx]
        need(anchor is not None and prior is not None and np.isfinite(anchor).all()
             and np.isfinite(prior).all(),"CM_R6_ANCHOR")
        scale=np.array([1.,CM_R4_ELBOW_RATIO])
        t_step=.02*(CM_R5_RELEASE_SLEW if control>=96 else CM_R1_SLEW)*scale
        desired=anchor-scale*residual if control<96 else raw_target[ids]
        t[ids]=np.clip(np.clip(desired,prior-t_step,prior+t_step),lim[ids,0],lim[ids,1])
    return t,((t-default)/.5).astype(np.float32),residual,raw_target

def cm_r7_target(mode,*rest):
    need(mode in CM_R7_MODES,"CM_R7_MODE")
    return cm_r6_target(mode.replace("LP1_HOLD_","LP1_"),*rest)

def cm_r8_target(mode,*rest):
    need(mode in CM_R8_MODES,"CM_R8_MODE")
    return cm_r6_target(mode.replace("LP1_HOLD2_","LP1_"),*rest)

def cm_r9_target(mode,control,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior):
    """Soft pre-contact approach (gap<12mm capped at 0.0035 rad/ctrl to eliminate 19N impact bounce)
    with [5.0,8.0] N deadband, >12 N peak retreat, and unchanged 0.28 rad cap and guards.
    """
    need(mode in CM_R9_MODES and np.isfinite([previous,gap,old_gap,force,old_force,force_peak]).all()
         and 0<=previous<=CM_R3_MAX and force>=0 and old_force>=0 and force_peak>=0
         and isinstance(contact_substeps,(int,np.integer)) and not isinstance(contact_substeps,(bool,np.bool_))
         and 0<=contact_substeps<=10 and joint_idx!=elbow_idx
         and all(isinstance(i,(int,np.integer)) and 0<=i<29 for i in (joint_idx,elbow_idx)),"CM_R9_MAP")
    base_mode=mode.replace("LP1_HOLD3_","LP1_")
    step=CM_R1_SLEW*.02
    sens=.43+.25*CM_R4_ELBOW_RATIO
    if control<16 or base_mode=="LP1_STANCE":delta=-step
    elif control>=96:delta=-CM_R5_RELEASE_SLEW*.02
    else:
        in_press=control>=CM_R6_PRESS_START
        if base_mode=="LP1_CONTACT_OFF":clearance=CM_R1_CLEAR
        elif base_mode=="LP1_REACH_NO_OBJECT":clearance=.002 if in_press else CM_R6_HOVER_REACH
        else:clearance=CM_R4_ON_GAP if in_press else CM_R6_HOVER_ON
        approaching=max(0.,(old_gap-gap)/.02)
        margin=gap-clearance-CM_R4_LOOKAHEAD*approaching
        delta=float(np.clip(CM_R4_GAIN*margin/sens,-step,step))
        if base_mode in ("LP1_CONTACT_ON","LP1_WRONG_PART"):
            if not in_press:
                if force_peak>0.:delta=-.004
            else:
                if force_peak==0. and gap<CM_R9_TOUCH_GAP:
                    delta=min(delta,CM_R9_TOUCH_STEP)
                elif force_peak>0.:
                    f_pred=max(0.,2.*force-old_force)
                    f_eff=min(force,f_pred)
                    if force_peak>CM_R9_PEAK_RETREAT:
                        delta=float(np.clip(-.0007*(force_peak-CM_R9_PEAK_RETREAT),-.005,0.))
                    elif force>CM_R9_FORCE_HI:
                        delta=float(np.clip(-.0005*(force-CM_R9_FORCE_HI),-.003,0.))
                    elif contact_substeps<10:
                        delta=float(np.clip(.003+.001*(CM_R5_FORCE_LO-force),0.,.0055))
                    elif f_eff<CM_R5_FORCE_LO:
                        delta=float(np.clip(.0016*(CM_R5_FORCE_LO-f_eff),0.,.0055))
                    else:delta=0.
        elif base_mode=="LP1_CONTACT_OFF" and force_peak>0.:delta=-step
    residual=float(np.clip(previous+delta,0.,CM_R3_MAX))
    raw_target=(default+np.float32(.5)*raw).astype(np.float64)
    requested=raw_target.copy()
    requested[joint_idx]-=residual
    requested[elbow_idx]-=CM_R4_ELBOW_RATIO*residual
    t=np.clip(requested,lim[:,0],lim[:,1])
    if control>=16 and base_mode!="LP1_STANCE":
        ids=[joint_idx,elbow_idx]
        need(anchor is not None and prior is not None and np.isfinite(anchor).all()
             and np.isfinite(prior).all(),"CM_R9_ANCHOR")
        scale=np.array([1.,CM_R4_ELBOW_RATIO])
        t_step=.02*(CM_R5_RELEASE_SLEW if control>=96 else CM_R1_SLEW)*scale
        desired=anchor-scale*residual if control<96 else raw_target[ids]
        t[ids]=np.clip(np.clip(desired,prior-t_step,prior+t_step),lim[ids,0],lim[ids,1])
    return t,((t-default)/.5).astype(np.float32),residual,raw_target

def cm_r10_target(mode,*rest):
    need(mode in CM_R10_MODES,"CM_R10_MODE")
    return cm_r9_target(mode.replace("LP1_HOLD4_","LP1_HOLD3_"),*rest)

def cm_r11_target(mode,control,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,hold_ids,anchor5,prior5):
    """R9 soft touch & force deadband + settle-anchored waist_yaw / left_shoulder_roll / left_shoulder_yaw
    to eliminate LP1's 1.375 Hz walking-gait torso twist (-14.8mm X) and lateral off-center slide (-38mm Y).
    All 12 leg joints, waist_roll, waist_pitch, all 3 wrists, 0.28 rad shoulder cap, and guards unchanged.
    """
    need(mode in CM_R11_MODES and len(hold_ids)==3 and len(set([joint_idx,elbow_idx,*hold_ids]))==5
         and all(isinstance(i,(int,np.integer)) and 0<=i<29 for i in hold_ids),"CM_R11_MAP")
    a2=None if anchor5 is None else anchor5[:2]
    p2=None if prior5 is None else prior5[:2]
    t,_,residual,raw_target=cm_r9_target(mode.replace("LP1_HOLD5_","LP1_HOLD3_"),control,raw,default,lim,
        previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,a2,p2)
    if control>=16 and mode!="LP1_HOLD5_STANCE":
        need(anchor5 is not None and prior5 is not None and anchor5.shape==(5,) and prior5.shape==(5,)
             and np.isfinite(anchor5).all() and np.isfinite(prior5).all(),"CM_R11_ANCHOR")
        h_ids=list(hold_ids)
        h_step=.02*(CM_R5_RELEASE_SLEW if control>=96 else CM_R1_SLEW)
        desired_h=anchor5[2:] if control<96 else raw_target[h_ids]
        t[h_ids]=np.clip(np.clip(desired_h,prior5[2:]-h_step,prior5[2:]+h_step),lim[h_ids,0],lim[h_ids,1])
    return t,((t-default)/.5).astype(np.float32),residual,raw_target

def cm_r1_preflight(args,plan,parent):
    # Compile and perform static reset FK/sensor/actor checks only, no mj_step.
    from types import SimpleNamespace
    previews=[]
    for mode in (("LP1_HOLD5_STANCE","LP1_HOLD5_CONTACT_ON") if args.phase=="cm2-r11" else ("LP1_HOLD4_STANCE","LP1_HOLD4_CONTACT_ON") if args.phase=="cm2-r10" else ("LP1_HOLD3_STANCE","LP1_HOLD3_CONTACT_ON") if args.phase=="cm2-r9" else ("LP1_HOLD2_STANCE","LP1_HOLD2_CONTACT_ON") if args.phase=="cm2-r8" else ("LP1_HOLD_STANCE","LP1_HOLD_CONTACT_ON") if args.phase=="cm2-r7" else ("LP1_STANCE","LP1_CONTACT_ON") if args.phase=="cm2-r6" else ("R38_STANCE","R38_CONTACT_ON")):
        a=SimpleNamespace(**dict(vars(args),mode=mode))
        with tempfile.TemporaryDirectory() as tmp:
            mj,m,parts,hands,feet,floor,lim,eff=cm_compile(a,plan,Path(tmp))
            d=mj.MjData(m);d.qpos[:]=plan["cm2"]["qpos_reset"];d.qvel[:]=0
            d.ctrl[:]=plan["cm2"]["q_target_nominal"];mj.mj_forward(m,d)
            need(d.time==0 and np.allclose(m.actuator_ctrlrange,lim,atol=1e-9,rtol=0)
                 and np.all(m.actuator_ctrllimited),"CM_R1_PREFLIGHT_CTRL")
            contact,total,unwanted,_,_,_=cm_contacts(mj,m,d,parts,hands,feet,floor)
            need(total<1 and unwanted<1 and violation("cm2",d.qpos[2],tilt_deg(d.qpos[3:7]),
                 d.qpos[7:],lim,d.qfrc_actuator[6:],eff)[0] is None,"CM_R1_PREFLIGHT_RESET")
            hand=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"left_hand_collision")
            need(hand>=0 and m.geom_type[hand]==mj.mjtGeom.mjGEOM_CAPSULE and
                 np.allclose(m.geom_size[hand,:2],[.05,.025],rtol=0,atol=1e-9),"CM_R1_PREFLIGHT_CAPSULE")
            gap=cm_hand_gap(plan["cm2"],d.geom_xpos[hand],d.geom_xmat[hand].reshape(3,3)[:,2])
            need(abs(gap-plan["cm2"]["fixture"]["initial_gap_A_m"])<1e-6,"CM_R1_PREFLIGHT_GAP")
            obs=cm_r38_observation(d.qpos,d.qvel,cm_sensors(mj,m,d),parent["default"],np.array([0.,np.pi],np.float32),np.zeros(29,np.float32))
            action=parent["act"](obs)
            previews.append(dict(mode=mode,actor_sha256=h.sha(action.tobytes()),observation_sha256=h.sha(obs.tobytes()),gap_A_m=gap,
                                 compiled=json.loads((Path(tmp)/"compiled.json").read_bytes()),native_controls=0,physics_substeps=0))
    need(previews[0]["actor_sha256"]==previews[1]["actor_sha256"],"CM_R1_STATIC_MATCH")
    return dict(previews=previews,model_compiled=True,physics_substeps=0,optimizer_updates=0)

def cm_r1_gate(rows):
    """A valid scientific prefix is complete; never launch later stages after failure."""
    if not rows:return True
    last=rows[-1]
    if last["mode"] in ("R38_STANCE","LP1_STANCE","LP1_HOLD_STANCE","LP1_HOLD2_STANCE","LP1_HOLD3_STANCE","LP1_HOLD4_STANCE","LP1_HOLD5_STANCE"):return last["survived"]
    if last["mode"] in ("R38_REACH_NO_OBJECT","LP1_REACH_NO_OBJECT","LP1_HOLD_REACH_NO_OBJECT","LP1_HOLD2_REACH_NO_OBJECT","LP1_HOLD3_REACH_NO_OBJECT","LP1_HOLD4_REACH_NO_OBJECT","LP1_HOLD5_REACH_NO_OBJECT"):
        ref=rows[0]
        return (last["survived"] and last["root_tilt_max"]<=ref["root_tilt_max"]+3.
                and last["root_height_min"]>=ref["root_height_min"]-.03
                and last["hold_mean_gap_A_m"] is not None and ref["hold_mean_gap_A_m"] is not None
                and last["hold_mean_gap_A_m"]<=ref["hold_mean_gap_A_m"]-.005
                and last["supported_foot_slip_rmse_m_s"] is not None and ref["supported_foot_slip_rmse_m_s"] is not None
                and last["supported_foot_slip_rmse_m_s"]<=ref["supported_foot_slip_rmse_m_s"]+.03)
    if last["mode"] in ("R38_CONTACT_OFF","LP1_CONTACT_OFF","LP1_HOLD_CONTACT_OFF","LP1_HOLD2_CONTACT_OFF","LP1_HOLD3_CONTACT_OFF","LP1_HOLD4_CONTACT_OFF","LP1_HOLD5_CONTACT_OFF"):return last["survived"] and last["false_positive_controls"]==0
    # Always attempt the matched label control after ON, even if ON fails.
    return True

def cm_episode(args,plan,ep):
    mj,model,parts,hands,feet,floor,lim,eff=cm_compile(args,plan,ep)
    data=mj.MjData(model);data.qpos[:]=plan["cm2"]["qpos_reset"];data.qvel[:]=0
    data.ctrl[:]=plan["cm2"]["q_target_nominal"];mj.mj_forward(model,data)
    need(data.time==0 and np.allclose(data.qpos,plan["cm2"]["qpos_reset"],atol=1e-12),"CM_RESET")
    contact,total,unwanted,_,_,_=cm_contacts(mj,model,data,parts,hands,feet,floor)
    need(total<1. and unwanted<1.,"CM_INITIAL_TARGET_CONTACT")
    reason,_,_=violation("cm2",data.qpos[2],tilt_deg(data.qpos[3:7]),data.qpos[7:],lim,data.qfrc_actuator[6:],eff)
    need(reason is None,"CM_RESET_GUARD")
    reset=dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),clock=float(data.time))
    episode_init(ep);unsupported=0;end="HORIZON"
    r1=args.phase in CM_POLICY_PHASES
    if r1:
        parent=cm_parent_material(args);default=parent["default"]
        need(np.allclose(model.actuator_ctrlrange,lim,rtol=0,atol=1e-9) and np.all(model.actuator_ctrllimited),"CM_R38_NATIVE_CTRL_RANGE")
        joint_idx=plan["cm2"]["joint_names"].index(plan["cm2"]["changed_joint"])
        hand=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,"left_hand_collision")
        need(hand>=0 and model.geom_type[hand]==mj.mjtGeom.mjGEOM_CAPSULE and
             np.allclose(model.geom_size[hand,:2],[.05,.025],atol=1e-9,rtol=0),"CM_R1_HAND_GEOM")
        phase=np.array([0.,np.pi],np.float32);previous_history=np.zeros(29,np.float32)
        obs_phase=phase.copy();obs_history=previous_history.copy()
        previous=0.;old_gap=None;force=0.;old_force=0.;force_peak=0.;contact_substeps=0;anchor=None;prior=None
        ref_xy=np.asarray(plan["cm2"]["qpos_reset"][:2],float);ref_yaw=cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        hold_int=np.zeros(3,float)
    for k in range(128):
        detail={}
        if r1:
            sensors=cm_sensors(mj,model,data)
            if args.phase=="cm2-r10":
                cmd,hold_int=cm_r10_cmd(data.qpos,sensors,ref_xy,ref_yaw,hold_int)
            elif args.phase in ("cm2-r9","cm2-r11"):
                cmd,hold_int=cm_r9_cmd(data.qpos,sensors,ref_xy,ref_yaw,hold_int)
            else:
                cmd=cm_r8_cmd(data.qpos,sensors,ref_xy,ref_yaw) if args.phase=="cm2-r8" else cm_r7_cmd(data.qpos,sensors,ref_xy,ref_yaw) if args.phase=="cm2-r7" else None
            obs=cm_r38_observation(data.qpos,data.qvel,sensors,default,obs_phase,obs_history,command=cmd)
            raw=parent["act"](obs)
            center=data.geom_xpos[hand].copy();axis=data.geom_xmat[hand].reshape(3,3)[:,2].copy()
            gap=cm_hand_gap(plan["cm2"],center,axis)
            if old_gap is None:old_gap=gap
            elbow_idx=plan["cm2"]["joint_names"].index("left_elbow_joint")
            hold_ids=[plan["cm2"]["joint_names"].index(jn) for jn in CM_R11_HOLD_JOINTS]
            target,effective,residual,raw_target=(
                cm_r11_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,hold_ids,anchor,prior)
                    if args.phase=="cm2-r11" else
                cm_r10_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r10" else
                cm_r9_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r9" else
                cm_r8_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r8" else
                cm_r7_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r7" else
                cm_r6_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r6" else
                cm_r5_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,force_peak,contact_substeps,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r5" else
                cm_r4_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,old_force,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r4" else
                cm_r3_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,joint_idx,elbow_idx,anchor,prior)
                    if args.phase=="cm2-r3" else
                cm_r2_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,joint_idx,
                    plan["cm2"]["joint_names"].index("left_elbow_joint")) if args.phase=="cm2-r2"
                else cm_r1_target(args.mode,k,raw,default,lim,previous,gap,old_gap,force,joint_idx))
            if args.phase=="cm2-r11":
                prior=target[[joint_idx,elbow_idx,*hold_ids]].copy()
                if k<16:anchor=prior.copy()
            elif args.phase in ("cm2-r3","cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10"):
                prior=target[[joint_idx,elbow_idx]].copy()
                if k<16:anchor=prior.copy()
            detail=dict(sensors=sensors,obs=obs.tolist(),phase=obs_phase.tolist(),history=obs_history.tolist(),
                        raw_action=raw.tolist(),raw_target=raw_target.tolist(),effective_action=effective.tolist(),
                        residual_rad=residual,previous_residual_rad=previous,hand_center=center.tolist(),hand_axis=axis.tolist(),
                        gap_A_m=gap,previous_gap_A_m=old_gap,feedback_force_N=force,
                        **(dict(previous_feedback_force_N=old_force) if args.phase in ("cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11") else {}),
                        **(dict(feedback_peak_force_N=force_peak,feedback_contact_substeps=contact_substeps) if args.phase in ("cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11") else {}),
                        **(dict(command=cmd.tolist()) if args.phase in ("cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11") else {}),
                        **(dict(root_hold_integral=hold_int.tolist()) if args.phase in ("cm2-r9","cm2-r10","cm2-r11") else {}))
        else:target=cm_target(plan["cm2"],args.mode,k)
        need(np.all(target>=lim[:,0]) and np.all(target<=lim[:,1]),"CM_TARGET_LIMIT")
        step_begin(ep,k,target);data.ctrl[:]=target
        tr=[];term=None
        for sub in range(10):
            before=float(data.time);mj.mj_step(model,data)
            need(abs(float(data.time)-before-.002)<1e-8 and all(w.number==0 for w in data.warning),"CM_STEP_CLOCK_WARNING")
            need(np.isfinite(data.qvel).all(),"CM_NONFINITE_VELOCITY")
            tilt=tilt_deg(data.qpos[3:7]);reason,joint_excess,torque=violation("cm2",data.qpos[2],tilt,data.qpos[7:],lim,data.qfrc_actuator[6:],eff)
            pair,total,unwanted,support,self_force,records=cm_contacts(mj,model,data,parts,hands,feet,floor)
            slip=[]
            for name in ("left_foot","right_foot"):
                sid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_SITE,name);need(sid>=0,"CM_FOOT_SITE")
                vel=np.zeros(6);mj.mj_objectVelocity(model,data,mj.mjtObj.mjOBJ_SITE,sid,vel,0);need(np.isfinite(vel).all(),"CM_FOOT_VEL")
                slip.append(float(np.linalg.norm(vel[3:5])))
            unsupported=0 if support else unsupported+1
            # Wrong-part labels never modify force gates or trajectory.
            if total>20:reason=reason or "CONTACT_FORCE_CAP"
            if unwanted>1 or pair["B"]>1 or (args.mode in ("CONTACT_OFF","R38_CONTACT_OFF","LP1_CONTACT_OFF","LP1_HOLD_CONTACT_OFF","LP1_HOLD2_CONTACT_OFF","LP1_HOLD3_CONTACT_OFF","LP1_HOLD4_CONTACT_OFF","LP1_HOLD5_CONTACT_OFF") and pair["A"]>1) or self_force>1:
                reason=reason or "UNINTENDED_CONTACT"
            if unsupported*.002>=GUARDS["cm2"]["unsupported_s"]:reason=reason or "FOOT_SUPPORT_LOST"
            tr.append(dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),torque=data.qfrc_actuator[6:].tolist(),
                           time=float(data.time),pair_A=pair["A"],pair_B=pair["B"],total_part_force=total,
                           unwanted=unwanted,self_force=self_force,foot_support=support,contact_records=records,foot_xy_speed=slip,
                           root_height=float(data.qpos[2]),root_tilt=tilt,joint_excess=joint_excess,force_excess=torque))
            if reason:term=reason;break
        step_end(ep,k,dict(substeps=len(tr),terminal=term,trace=tr,**detail))
        if term:end=term;break
        if r1:
            old_force=force
            force=float(np.mean([s["pair_A"] for s in tr])) if args.phase in ("cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11") else tr[-1]["pair_A"]
            force_peak=float(max(s["pair_A"] for s in tr))
            contact_substeps=int(sum(s["pair_A"]>=1. for s in tr))
            previous=residual;old_gap=gap
            # Refresh source-style observation at the actual control boundary.
            mj.mj_forward(model,data)
            obs_phase=phase.copy();obs_history=previous_history.copy()
            phase=np.fmod(phase+np.float32(2*np.pi*.02*CM_R1_FREQ)+np.float32(np.pi),np.float32(2*np.pi))-np.float32(np.pi)
            previous_history=effective.copy()
    episode_end(ep,end,reset,dict(contract_sha256=phase_sha(args.phase),parent=parent["receipt"]) if r1 else None)

class PhysicalStop(Exception):
    """Only episode-level guard stop; never cures a state or changes the action."""

def ul_actual(task):
    root=array(task._humanoid_root_states)[0];obj=array(task._target_states)[0]
    q=array(task._dof_pos)[0];qd=array(task._dof_vel)[0];net=array(task._contact_forces)[0]
    objnet=array(task._tar_contact_forces)[0]
    need(root.shape==obj.shape==(13,) and q.shape==qd.shape==(29,) and net.shape==(39,3) and objnet.shape==(3,),"UL_NATIVE_SHAPE")
    need(all(np.isfinite(z).all() for z in (root,obj,q,qd,net,objnet)),"UL_NONFINITE_STATE")
    return root,obj,q,qd,net,objnet

def ul_episode(args,plan,ep):
    clip,model,norm,amp,order,lim,eff=ul_inputs(args,plan)
    source=args.ul_source.resolve()
    private=tempfile.TemporaryDirectory(prefix="cmul_ul2_private_",dir=str(args.output_root))
    private_dir=Path(private.name);motion_dir=private_dir/"motion";motion_dir.mkdir()
    private_clip=motion_dir/h.CLIP_NAME;private_teacher=private_dir/"teacher_ultra_inference.pth"
    shutil.copyfile(args.clip,private_clip);shutil.copyfile(args.teacher,private_teacher)
    need(raw_sha(private_clip)==h.CLIP_SHA and raw_sha(private_teacher)==h.WEIGHT_SHA,"UL_PRIVATE_COPY_PIN")
    # The official task's imports require Isaac Gym before torch.
    sys.path.insert(0,str(source/"ultra"))
    os.chdir(source)
    import isaacgym
    import torch
    import runpy
    from learning import ultra_players
    from env.tasks.base_task import BaseTask
    from isaacgym import gymapi
    from rl_games.torch_runner import Runner
    def forbidden_train(*_args, **_kwargs):
        raise RuntimeError("CMUL_TRAIN_FORBIDDEN")
    Runner.run_train=forbidden_train

    # No uncontrolled step (including startup resets through a wrapper).
    # Original source reset writes the initial state, but does not call step.
    original_step=BaseTask.step
    permit={"task":None,"armed":False,"count":0}
    def guarded_step(task,actions):
        need(permit["armed"] and task is permit["task"] and permit["count"]==0,"UL_UNCHARGED_STEP")
        permit["count"]+=1
        return original_step(task,actions)
    BaseTask.step=guarded_step
    completed={"run":False}

    def run_teacher(player):
        need(not completed["run"],"UL_DUPLICATE_RUN")
        task=player.env.task
        permit["task"]=task
        need(type(task).__name__=="UltraG1Retarget" and task.num_envs==1 and task.num_dof==29 and task.num_bodies==39
             and task.num_obs==4052 and task.num_actions==29 and task.control_freq_inv==17
             and abs(task.dt-.017)<1e-9 and abs(task.sim_params.dt-.001)<1e-9 and task.sim_params.substeps==1
             and task.sim_params.use_gpu_pipeline and task.physics_engine==gymapi.SIM_PHYSX,"UL_NATIVE_ABI")
        need(task._enable_early_termination and task.cfg["env"]["enableEarlyTermination"] and task.rollout_length==300 and
             task.cfg["env"]["stateInit"]=="Start" and not task.cfg["domain_rand"]["domain_rand_general"]
             and not task.cfg["noise"]["add_noise"] and not task.cfg["env"].get("retargetPositionControl",False)
             and task.cfg["control"]["control_type"]=="P" and task.cfg["control"]["action_scale"]==3 and
             task.obs_task_keep_prob==task.obs_ig_keep_prob==1 and not task.play_dataset and not task.dr_randomizations,
             "UL_NATIVE_CONFIG")
        need(len(task.motion_file)==1 and Path(task.motion_file[0]).resolve()==private_clip
             and list(task.object_name)==[h.OBJ_NAME] and int(array(task.max_episode_length)[0])==228,"UL_NATIVE_MOTION")
        env=task.envs[0];handle=task.humanoid_handles[0];objhandle=task._target_handles[0]
        jnames=list(task.gym.get_actor_dof_names(env,handle))
        bn=list(task.gym.get_actor_rigid_body_names(env,handle))
        need(jnames==order and len(bn)==39 and bn[28]=="left_rubber_hand" and bn[38]=="right_rubber_hand","UL_NATIVE_JOINT_BODY_ORDER")
        # Verify actor and object identities and source physical limits, not R38.
        props=task.gym.get_actor_dof_properties(env,handle)
        native_lim=np.column_stack((props["lower"],props["upper"]))
        need(np.allclose(native_lim,lim,atol=1e-5,rtol=0) and np.allclose(array(task.dof_limits_lower),lim[:,0],atol=1e-5,rtol=0)
             and np.allclose(array(task.dof_limits_upper),lim[:,1],atol=1e-5,rtol=0),"UL_NATIVE_LIMITS")
        need(np.array_equal(array(task._initial_dof_pos),np.zeros((1,29),np.float32)),"UL_INITIAL_PD_OFFSET")
        native_eff=array(task.torque_limits);need(np.allclose(native_eff,eff*.8,rtol=0,atol=1e-5),"UL_NATIVE_TORQUE_CAP")
        source_hum=(source/"ultra/env/tasks/humanoid_g1.py").read_bytes()
        need(np.allclose(array(task.p_gains),h.literal_assignment(source_hum,"stiffness"),atol=1e-5,rtol=0)
             and np.allclose(array(task.d_gains),h.literal_assignment(source_hum,"damping"),atol=1e-5,rtol=0),"UL_NATIVE_GAINS")
        need(task.gym.get_actor_rigid_body_count(env,objhandle)==1 and
             task.gym.get_actor_rigid_shape_count(env,objhandle)>0,"UL_NATIVE_OBJECT_SHAPE")
        objprops=task.gym.get_actor_rigid_body_properties(env,objhandle)
        need(len(objprops)==1 and math.isfinite(objprops[0].mass) and objprops[0].mass>0,"UL_NATIVE_OBJECT_MASS")
        # Exact released typed weights and RMS; native official player, not replacement CPU actor.
        def exact_state(native,expected,label):
            need(set(native)==set(expected),label+"_KEYS")
            for n,x in expected.items():need(array(native[n]).dtype==x.dtype and np.array_equal(array(native[n]),x),label+"_"+n)
        need(not player.is_rnn and player.normalize_input and not player.model.training and not player.running_mean_std.training,"UL_PLAYER_EVAL")
        exact_state(player.model.state_dict(),model,"UL_NATIVE_MODEL")
        exact_state(player.running_mean_std.state_dict(),norm,"UL_NATIVE_RMS")
        exact_state(player._amp_input_mean_std.state_dict(),amp,"UL_NATIVE_AMP_RMS")
        # Verify real source loader content, padded frame convention and untouched body reference.
        ref=array(task.hoi_data)[0]
        need(ref.shape==(228,747) and np.array_equal(ref[:208,:630],clip)
             and np.array_equal(ref[208:,:630],np.repeat(clip[-1:],20,axis=0)),"UL_NATIVE_REFERENCE")
        write_new(ep/"compiled.json",dict(source_commit=UPSTREAM,weights=h.WEIGHT_SHA,body_names=bn,joint_names=jnames,
                  joint_ranges=native_lim.tolist(),torque_cap=native_eff.tolist(),kp=array(task.p_gains).tolist(),
                  kd=array(task.d_gains).tolist(),object_name=h.OBJ_NAME,object_mass=float(objprops[0].mass),
                  object_shapes=int(task.gym.get_actor_rigid_shape_count(env,objhandle)),dt=float(task.dt),
                  physics_dt=float(task.sim_params.dt),early_termination=True,source_rollout_length=int(task.rollout_length),
                  pair_force_available=False,contact_measurement="net rigid body forces; NOT pairwise",
                  torch_version=torch.__version__,normalizer_exact=True,model_exact=True))
        with torch.no_grad():
            obs=player.env_reset()
            player.get_batch_size(obs["obs"],1)
            root,obj,q,qd,net,objnet=ul_actual(task)
            # Official no-DR Start adds +0.10m to object z even without noise.
            expected_obj=clip[0,71:74].copy();expected_obj[2]+=.1
            need(int(array(task.progress_buf)[0])==int(array(task.start_times)[0])==0 and int(array(task.data_id)[0])==0
                 and not bool(array(task.is_stand_still)[0]) and bool(array(task.keep_task_obs_mask)[0])
                 and bool(array(task.keep_ig_mask)[0]),"UL_RESET_CLOCK_MASK")
            need(np.allclose(root[:3],clip[0,:3],atol=1e-4,rtol=0) and np.allclose(root[3:7],clip[0,3:7],atol=1e-4,rtol=0)
                 and np.allclose(root[7:13],clip[0,7:13],atol=1e-4,rtol=0)
                 and np.allclose(q,np.clip(clip[0,13:42],lim[:,0],lim[:,1]),atol=1e-4,rtol=0)
                 and np.allclose(qd,clip[0,42:71],atol=1e-4,rtol=0)
                 and np.allclose(obj[:3],expected_obj,atol=1e-4,rtol=0) and np.allclose(obj[3:13],clip[0,74:84],atol=1e-4,rtol=0),
                 "UL_RESET_REFERENCE")
            reason,_,_=violation("ul2",root[2],tilt_deg(root[3:7],xyzw=True),q,lim,np.zeros(29),native_eff)
            need(reason is None,"UL_RESET_GUARD")
            reset=dict(root=root.tolist(),object=obj.tolist(),q=q.tolist(),qd=qd.tolist(),reference_frame=0,
                       source_object_z_offset_m=.1,reference_root=clip[0,:13].tolist(),reference_object=clip[0,71:84].tolist())
            episode_init(ep)
            snapshots=[];active={"physics":False,"trace":[],"terminal":None,"snapshot":None,"reset_calls":0,"k":-1}
            refresh=task._refresh_sim_tensors
            physics=task._physics_step
            compute_reset=task._compute_reset
            reset_method=task.reset
            def no_reset(self,*a,**kw):
                raise RuntimeError("CMUL_UL_RESET_AFTER_START")
            def capture_refresh(self):
                refresh()
                if not active["physics"]:return
                root,obj,q,qd,net,objnet=ul_actual(self)
                torque=array(self.torques)[0]
                tilt=tilt_deg(root[3:7],xyzw=True)
                reason,joint,force=violation("ul2",root[2],tilt,q,lim,torque,native_eff)
                obsmax=float(np.max(np.linalg.norm(net,axis=-1)))
                objforce=float(np.linalg.norm(objnet))
                if max(obsmax,objforce)>GUARDS["ul2"]["net_body_force_max"]:reason=reason or "NET_FORCE_CAP"
                # This is net force, never object-specific left/right contact.
                active["trace"].append(dict(root=root.tolist(),object=obj.tolist(),q=q.tolist(),qd=qd.tolist(),
                    applied_torque=torque.tolist(),root_height=float(root[2]),root_tilt=tilt,joint_excess=joint,
                    force_excess=force,net_contact_max=obsmax,net_object_force=objforce,
                    net_body_force=net.tolist(),object_net_force=objnet.tolist(),hand_net_force=np.linalg.norm(net[[28,38]],axis=-1).tolist(),
                    hand_net_label=np.any(np.abs(net[[28,38]])>.1,axis=-1).tolist()))
                if reason:active["terminal"]=reason;raise PhysicalStop(reason)
            def capture_physics(self):
                need(not active["physics"],"UL_PHYSICS_REENTRY")
                active["physics"]=True
                try:return physics()
                finally:active["physics"]=False
            def capture_reset(self):
                # Observe actual source poststate BEFORE source clears action/history;
                # call source termination unchanged, then read done/terminate flags.
                active["reset_calls"]+=1
                need(active["reset_calls"]==1,"UL_RESET_COMPUTE_COUNT")
                snap=dict(post_raw=array(self.obs_buf)[0],hoi=array(self._curr_obs)[0],
                          ref=array(self._curr_ref_obs)[0],applied_action=array(self.actions)[0],
                          action_history=array(self.action_history_buf)[0])
                compute_reset()
                snap["source_done"]=bool(array(self.reset_buf)[0]);snap["source_terminated"]=bool(array(self._terminate_buf)[0])
                active["snapshot"]=snap
            task._refresh_sim_tensors=MethodType(capture_refresh,task)
            task._physics_step=MethodType(capture_physics,task)
            task._compute_reset=MethodType(capture_reset,task)
            task.reset=MethodType(no_reset,task)
            end="HORIZON"
            for k in range(207):
                need(int(array(task.progress_buf)[0])==k,"UL_PRE_FRAME")
                pre=array(task.obs_buf)[0];inp=array(obs["obs"] if isinstance(obs,dict) else obs).reshape(-1)
                need(pre.shape==inp.shape==(4052,) and np.isfinite(pre).all() and np.isfinite(inp).all(),"UL_OBS_INPUT")
                # Exact wrapper clipping (np.inf is permitted if upstream has no clipping).
                oc=float(player.env.clip_obs)
                need(np.array_equal(np.clip(pre,-oc,oc),inp),"UL_OBS_WRAPPER")
                action=player.get_action(obs if isinstance(obs,dict) else {"obs":obs},True)
                action_np=array(action).reshape(-1)
                raw,expected,_=h.forward(model,norm,inp[None,:])
                need(action_np.shape==(29,) and np.isfinite(action_np).all() and
                     np.allclose(action_np,expected[0],rtol=1e-4,atol=2e-4),"UL_NATIVE_ACTOR_PARITY")
                need(np.max(np.abs(action_np))<=1.000001 and float(player.env.clip_actions)==1.,"UL_ACTION_BOUNDS")
                target=array(task._initial_dof_pos)[0]+3*action_np
                target_excess=float(max(0.,np.max(lim[:,0]-target),np.max(target-lim[:,1])))
                step_begin(ep,k,action_np)
                active.update(trace=[],terminal=None,snapshot=None,reset_calls=0,k=k)
                permit.update(armed=True,count=0)
                try:
                    next_obs,reward,done,_=player.env_step(player.env,action)
                    need(permit["count"]==1 and len(active["trace"])==17 and active["reset_calls"]==1 and active["snapshot"] is not None,"UL_CONTROL_SUBSTEPS")
                    snap=active["snapshot"]
                    need(np.array_equal(snap["applied_action"],action_np) and np.array_equal(snap["action_history"][-1],action_np) and np.isfinite(snap["post_raw"]).all()
                         and snap["hoi"].shape==snap["ref"].shape==(747,) and np.isfinite(snap["hoi"]).all() and np.isfinite(snap["ref"]).all(),"UL_POSTSTATE")
                    need(int(array(task.progress_buf)[0])==k+1 and bool(array(done).reshape(-1)[0])==snap["source_done"],"UL_POST_CLOCK_DONE")
                    need(np.array_equal(snap["ref"][:630],clip[k+1]),"UL_POST_REFERENCE_FRAME")
                    if snap["source_done"] or snap["source_terminated"]:active["terminal"]="SOURCE_TERMINATED" if snap["source_terminated"] else "SOURCE_DONE"
                    snapshots.append(dict(pre_raw=pre,pre_input=inp,action=action_np,post_raw=snap["post_raw"],
                        observed_hoi=snap["hoi"],applied_action=snap["applied_action"],
                        action_history=snap["action_history"],source_terminal=np.array([snap["source_done"],snap["source_terminated"]],np.int8),
                        post_valid=np.array(True)))
                    row=dict(substeps=17,terminal=active["terminal"],trace=active["trace"],frame_after=k+1,
                             source_done=snap["source_done"],source_terminated=snap["source_terminated"],
                             reference_sha256=h.sha(np.ascontiguousarray(snap["ref"][:630],dtype="<f4").tobytes()),target_excess=target_excess,actor_parity_max=float(np.max(np.abs(action_np-expected[0]))),
                             reward=float(array(reward).reshape(-1)[0]),post_valid=True)
                    need(math.isfinite(row["reward"]),"UL_REWARD_FINITE")
                    obs=next_obs if isinstance(next_obs,dict) else {"obs":next_obs}
                except PhysicalStop:
                    need(permit["count"]==1 and 1<=len(active["trace"])<=17 and active["snapshot"] is None and active["terminal"],"UL_GUARD_EDGE")
                    # No fabricated post observation/reward/terminal from an unfinished control.
                    snapshots.append(dict(pre_raw=pre,pre_input=inp,action=action_np,post_raw=np.zeros(4052,np.float32),
                        observed_hoi=np.zeros(747,np.float32),applied_action=action_np,
                        action_history=np.zeros_like(array(task.action_history_buf)[0]),source_terminal=np.zeros(2,np.int8),post_valid=np.array(False)))
                    row=dict(substeps=len(active["trace"]),terminal=active["terminal"],trace=active["trace"],
                             frame_after=None,source_done=None,source_terminated=None,reference_sha256=None,target_excess=target_excess,
                             actor_parity_max=float(np.max(np.abs(action_np-expected[0]))),reward=None,post_valid=False)
                finally:permit["armed"]=False
                step_end(ep,k,row)
                if row["terminal"]:end=row["terminal"];break
            need(snapshots,"UL_NO_CONTROLS")
            path=ep/"observations.npz"
            with path.open("xb") as f:
                np.savez_compressed(f,**{key:np.stack([s[key] for s in snapshots]) for key in snapshots[0]})
                f.flush();os.fsync(f.fileno())
            episode_end(ep,end,reset,dict(observations_sha256=raw_sha(path),clip_sha256=h.CLIP_SHA,
                       hand_object_pair_force_available=False,physics_time_s=sum(r["substeps"] for r in read_journal(ep))*.001))
            completed["run"]=True
    ultra_players.UltraPlayerContinuous.run=run_teacher
    # Private verified one-file motion directory; never archive clip or checkpoint.
    os.environ["WANDB_DISABLED"]="true"
    # Official inference flags only; no demo launcher (it removes early termination).
    sys.argv=[str(source/"ultra/run.py"),"--task","UltraG1Retarget","--cfg_env","ultra/data/cfg/g1_teacher_no_dr.yaml",
              "--cfg_train","ultra/data/cfg/train/rlg/g1_teacher.yaml","--test","--headless","--num_envs","1",
              "--seed",str(args.seed),"--checkpoint",str(private_teacher),"--motion_file",str(motion_dir),
              "--output_path",str(ep/"rlgames"),"--sim_device","cuda:0","--pipeline","gpu"]
    try:runpy.run_path(str(source/"ultra/run.py"),run_name="__main__")
    finally:
        private.cleanup()
        BaseTask.step=original_step
    need(completed["run"] and (ep/"result.json").is_file(),"UL_PLAYER_NOT_COMPLETED")

def longest(flags):
    best=run=0
    for x in flags:
        run=run+1 if x else 0;best=max(best,run)
    return best

def replay_episode(phase,ep,dispatch,plan,ul_material=None,cm_inventory=None):
    res=json.loads((ep/"result.json").read_bytes()); rows=read_journal(ep,max_bytes=32*1024**2 if phase=="ul2b-r9" else LOG_CAP)
    need(raw_sha(ep/"journal.jsonl")==res["journal_sha256"] and raw_sha(ep/"compiled.json")==res["compiled_sha256"] and res["steps"]==len(rows) and
         res["optimizer_updates"]==res["training_transitions"]==0 and 0<len(rows)<=dispatch["horizon"],"RESULT_LEDGER")
    total=0
    for i,r in enumerate(rows):
        n=r["substeps"];total+=n
        need(type(n)==int and 1<=n<=SUBSTEPS[phase] and len(r["trace"])==n,"TRACE_SUBSTEPS")
        need(n==SUBSTEPS[phase] or r["terminal"] is not None,"PARTIAL_NONTERMINAL")
        need(r["terminal"] is None or i==len(rows)-1,"TERMINAL_LAST")
    need(res["physics_substeps"]==total,"SUBSTEP_ACCOUNT")
    need((len(rows)==dispatch["horizon"] and rows[-1]["terminal"] is None and res["reason"]=="HORIZON")
         or (rows[-1]["terminal"] is not None and res["reason"]==rows[-1]["terminal"]),"RESULT_TERMINAL")
    trace=[s for r in rows for s in r["trace"]]
    summary=dict(mode=dispatch["mode"],seed=dispatch["seed"],charged_controls=dispatch["horizon"],
                 actual_controls=len(rows),physics_substeps=total,reason=res["reason"],
                 survived=res["reason"]=="HORIZON",max_joint_excess=max(s["joint_excess"] for s in trace),
                 max_force_excess=max(s["force_excess"] for s in trace),root_height_min=min(s["root_height"] for s in trace),
                 root_tilt_max=max(s["root_tilt"] for s in trace))
    if phase in UL_B_PHASES:
        from . import ul2b
        return ul2b.replay_episode(ep,dispatch,rows,res,summary,ul_material)
    if phase in CM_PHASES:
        # Recompute safety, targets and dwell from saved trace. No learned claim.
        compiled_doc=json.loads((ep/"compiled.json").read_bytes())
        compiled=compiled_doc["compiled_limits"]
        if phase=="cm2-r11":
            need(compiled_doc.get("solver_iterations")==CM_R11_SOLVER_ITER and compiled_doc.get("solver_ls_iterations")==CM_R11_SOLVER_LS_ITER,"CM_R11_SOLVER_REPLAY")
        r1=phase in CM_POLICY_PHASES
        if r1:
            cm_inventory,parent=cm_inventory
            need(res["extra"]==dict(contract_sha256=phase_sha(phase),parent=parent["receipt"]),"CM_R38_PARENT_REPLAY")
        need(cm_inventory is not None and compiled==cm_inventory,"CM_READER_COMPILED_PIN")
        limits=np.asarray(compiled["jnt_range"])[1:];eff=np.asarray(compiled["jnt_actfrcrange"])[1:,1]
        need(np.allclose(res["reset"]["qpos"],plan["cm2"]["qpos_reset"],atol=1e-12,rtol=0) and
             np.allclose(res["reset"]["qvel"],0) and res["reset"]["clock"]==0,"CM_REPLAY_RESET")
        source_mode=dispatch["mode"]
        if r1:
            mode=dict(R38_STANCE="NO_OBJECT",R38_REACH_NO_OBJECT="NO_OBJECT",
                      R38_CONTACT_OFF="CONTACT_OFF",R38_CONTACT_ON="CONTACT_ON",R38_WRONG_PART="WRONG_PART",
                      LP1_STANCE="NO_OBJECT",LP1_REACH_NO_OBJECT="NO_OBJECT",
                      LP1_CONTACT_OFF="CONTACT_OFF",LP1_CONTACT_ON="CONTACT_ON",LP1_WRONG_PART="WRONG_PART",
                      LP1_HOLD_STANCE="NO_OBJECT",LP1_HOLD_REACH_NO_OBJECT="NO_OBJECT",
                      LP1_HOLD_CONTACT_OFF="CONTACT_OFF",LP1_HOLD_CONTACT_ON="CONTACT_ON",LP1_HOLD_WRONG_PART="WRONG_PART",
                      LP1_HOLD2_STANCE="NO_OBJECT",LP1_HOLD2_REACH_NO_OBJECT="NO_OBJECT",
                      LP1_HOLD2_CONTACT_OFF="CONTACT_OFF",LP1_HOLD2_CONTACT_ON="CONTACT_ON",LP1_HOLD2_WRONG_PART="WRONG_PART",
                      LP1_HOLD3_STANCE="NO_OBJECT",LP1_HOLD3_REACH_NO_OBJECT="NO_OBJECT",
                      LP1_HOLD3_CONTACT_OFF="CONTACT_OFF",LP1_HOLD3_CONTACT_ON="CONTACT_ON",LP1_HOLD3_WRONG_PART="WRONG_PART",
                      LP1_HOLD4_STANCE="NO_OBJECT",LP1_HOLD4_REACH_NO_OBJECT="NO_OBJECT",
                      LP1_HOLD4_CONTACT_OFF="CONTACT_OFF",LP1_HOLD4_CONTACT_ON="CONTACT_ON",LP1_HOLD4_WRONG_PART="WRONG_PART",
                      LP1_HOLD5_STANCE="NO_OBJECT",LP1_HOLD5_REACH_NO_OBJECT="NO_OBJECT",
                      LP1_HOLD5_CONTACT_OFF="CONTACT_OFF",LP1_HOLD5_CONTACT_ON="CONTACT_ON",LP1_HOLD5_WRONG_PART="WRONG_PART")[source_mode]
            default=parent["default"];phase_vec=np.array([0.,np.pi],np.float32)
            previous_history=np.zeros(29,np.float32)
            obs_phase=phase_vec.copy();obs_history=previous_history.copy()
            old_gap=None;previous=0.;feedback=0.;old_feedback=0.;feedback_peak=0.;feedback_substeps=0;anchor=None;prior=None
            pre_q=np.asarray(res["reset"]["qpos"]);pre_v=np.asarray(res["reset"]["qvel"])
            ref_xy=np.asarray(plan["cm2"]["qpos_reset"][:2],float);ref_yaw=cm_yaw(plan["cm2"]["qpos_reset"][3:7])
            hold_int=np.zeros(3,float)
            joint=plan["cm2"]["joint_names"].index(plan["cm2"]["changed_joint"])
            min_gap=float("inf");first_force=None;max_raw_excess=0.;reach_delta=0.;hold_gaps=[]
        else:mode=source_mode
        wanted=plan["cm2"]["modes"][mode]["expected_part"]
        unst=0;step_count=0;errors=[];hold=[];false_positive=0;tp=fp=fn=0;slip=[]
        for k,r in enumerate(rows):
            if r1:
                if phase in ("cm2-r9","cm2-r10","cm2-r11"):
                    cmd,hold_int=(cm_r10_cmd if phase=="cm2-r10" else cm_r9_cmd)(pre_q,r["sensors"],ref_xy,ref_yaw,hold_int)
                    need(np.allclose(hold_int,np.asarray(r["root_hold_integral"],float),rtol=0,atol=1e-10),"CM_R9_INT_REPLAY")
                else:
                    cmd=cm_r8_cmd(pre_q,r["sensors"],ref_xy,ref_yaw) if phase=="cm2-r8" else cm_r7_cmd(pre_q,r["sensors"],ref_xy,ref_yaw) if phase=="cm2-r7" else None
                if phase in ("cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11"):
                    need(np.allclose(cmd,np.asarray(r["command"],np.float32),rtol=0,atol=1e-7),"CM_R7_CMD_REPLAY")
                obs=cm_r38_observation(pre_q,pre_v,r["sensors"],default,obs_phase,obs_history,command=cmd)
                need(np.array_equal(obs,np.asarray(r["obs"],np.float32))
                     and np.array_equal(obs_phase,np.asarray(r["phase"],np.float32))
                     and np.array_equal(obs_history,np.asarray(r["history"],np.float32)),"CM_R38_OBS_HISTORY_REPLAY")
                raw=np.asarray(r["raw_action"],np.float32)
                need(np.allclose(raw,parent["act"](obs),rtol=0,atol=5e-6),"CM_R38_ACTOR_REPLAY")
                hand_gap=cm_hand_gap(plan["cm2"],r["hand_center"],r["hand_axis"])
                if old_gap is None:old_gap=hand_gap
                elbow_idx=plan["cm2"]["joint_names"].index("left_elbow_joint")
                hold_ids=[plan["cm2"]["joint_names"].index(jn) for jn in CM_R11_HOLD_JOINTS]
                target,effective,residual,raw_target=(
                    cm_r11_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,hold_ids,anchor,prior)
                        if phase=="cm2-r11" else
                    cm_r10_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r10" else
                    cm_r9_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r9" else
                    cm_r8_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r8" else
                    cm_r7_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r7" else
                    cm_r6_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r6" else
                    cm_r5_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,feedback_peak,feedback_substeps,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r5" else
                    cm_r4_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,old_feedback,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r4" else
                    cm_r3_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,joint,elbow_idx,anchor,prior)
                        if phase=="cm2-r3" else
                    cm_r2_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,joint,
                        plan["cm2"]["joint_names"].index("left_elbow_joint")) if phase=="cm2-r2"
                    else cm_r1_target(source_mode,k,raw,default,limits,previous,hand_gap,old_gap,feedback,joint))
                if phase=="cm2-r11":
                    prior=target[[joint,elbow_idx,*hold_ids]].copy()
                    if k<16:anchor=prior.copy()
                elif phase in ("cm2-r3","cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10"):
                    prior=target[[joint,elbow_idx]].copy()
                    if k<16:anchor=prior.copy()
                if phase in ("cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11"):
                    need(np.allclose(old_feedback,r["previous_feedback_force_N"],rtol=0,atol=1e-12),"CM_R4_FORCE_HISTORY_REPLAY")
                if phase in ("cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11"):
                    need(np.allclose(feedback_peak,r["feedback_peak_force_N"],rtol=0,atol=1e-12)
                         and feedback_substeps==r["feedback_contact_substeps"],"CM_R5_CONTACT_STATS_REPLAY")
                need(np.array_equal(raw_target,r["raw_target"]) and np.array_equal(effective,np.asarray(r["effective_action"],np.float32))
                     and np.allclose([hand_gap,old_gap,feedback,previous,residual],
                        [r["gap_A_m"],r["previous_gap_A_m"],r["feedback_force_N"],r["previous_residual_rad"],r["residual_rad"]],rtol=0,atol=1e-12),
                     "CM_R1_MAP_REPLAY")
                min_gap=min(min_gap,hand_gap);max_raw_excess=max(max_raw_excess,float(max(0.,np.max(limits[:,0]-raw_target),np.max(raw_target-limits[:,1]))))
                reach_delta=max(reach_delta,residual)
            else:target=cm_target(plan["cm2"],mode,k)
            need(np.array_equal(target,np.asarray(r["action"])),"CM_REPLAY_TARGET")
            for j,s in enumerate(r["trace"]):
                q=np.asarray(s["qpos"]);f=np.asarray(s["torque"])
                need(q.shape==(36,) and f.shape==(29,) and abs(s["time"]-(step_count+1)*.002)<1e-7,"CM_REPLAY_CLOCK")
                tilt=tilt_deg(q[3:7])
                need(abs(q[2]-s["root_height"])<1e-10 and abs(tilt-s["root_tilt"])<1e-10,"CM_REPLAY_ROOT")
                pair={"A":0.,"B":0.};totalf=unwanted=self_force=0.;support=set()
                for con in s["contact_records"]:
                    g1,g2=con["geom1"],con["geom2"];fr=con["normal_N"]
                    need(isinstance(g1,str) and isinstance(g2,str) and math.isfinite(fr) and fr>=0,"CM_REPLAY_CONTACT")
                    if g1.startswith("cm2_part_") or g2.startswith("cm2_part_"):
                        part,other=(g1,g2) if g1.startswith("cm2_part_") else (g2,g1)
                        need(mode!="NO_OBJECT" and part[-1] in pair and other in h.CM_GEOMS,"CM_REPLAY_PAIR")
                        totalf+=fr
                        if other=="left_hand_collision":pair[part[-1]]+=fr
                        else:unwanted+=fr
                    elif "floor" in (g1,g2):
                        other=g2 if g1=="floor" else g1
                        if other in ("left_foot","right_foot") and fr>=1:support.add(other)
                        elif other not in ("left_foot","right_foot"):unwanted+=fr
                    else:self_force+=fr
                need(np.allclose([pair["A"],pair["B"],totalf,unwanted,self_force,len(support)],
                     [s["pair_A"],s["pair_B"],s["total_part_force"],s["unwanted"],s["self_force"],s["foot_support"]],rtol=0,atol=1e-8),"CM_REPLAY_PAIR_SUM")
                for name,v in zip(("left_foot","right_foot"),s["foot_xy_speed"]):
                    if name in support:slip.append(v)
                reason,gap,force=violation("cm2",q[2],tilt,q[7:],limits,f,eff)
                need(abs(gap-s["joint_excess"])<1e-10 and abs(force-s["force_excess"])<1e-10,"CM_REPLAY_LIMITS")
                unst=0 if s["foot_support"] else unst+1
                if s["total_part_force"]>20:reason=reason or "CONTACT_FORCE_CAP"
                if s["unwanted"]>1 or s["pair_B"]>1 or (mode=="CONTACT_OFF" and s["pair_A"]>1) or s["self_force"]>1:reason=reason or "UNINTENDED_CONTACT"
                if unst*.002>=GUARDS["cm2"]["unsupported_s"]:reason=reason or "FOOT_SUPPORT_LOST"
                need(reason==(r["terminal"] if j==r["substeps"]-1 else None),"CM_REPLAY_GUARD")
                if r1 and first_force is None and totalf>=1.:first_force=totalf
                step_count+=1
            if r1:
                pre_q=np.asarray(r["trace"][-1]["qpos"]);pre_v=np.asarray(r["trace"][-1]["qvel"])
                need(pre_v.shape==(35,) and np.isfinite(pre_v).all(),"CM_R1_REPLAY_VELOCITY")
                old_feedback=feedback
                feedback=float(np.mean([s["pair_A"] for s in r["trace"]])) if phase in ("cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11") else r["trace"][-1]["pair_A"]
                feedback_peak=float(max(s["pair_A"] for s in r["trace"]))
                feedback_substeps=int(sum(s["pair_A"]>=1. for s in r["trace"]))
                previous=residual;old_gap=hand_gap
                if 64<=k<96 and r["substeps"]==10:hold_gaps.append(hand_gap)
                obs_phase=phase_vec.copy();obs_history=previous_history.copy()
                phase_vec=np.fmod(phase_vec+np.float32(2*np.pi*.02*CM_R1_FREQ)+np.float32(np.pi),np.float32(2*np.pi))-np.float32(np.pi)
                previous_history=effective.copy()
            labels={p:all(s["pair_"+p]>=1. for s in r["trace"]) and r["substeps"]==10 for p in ("A","B")}
            inhold=64<=k<96
            if r1 and r["substeps"]!=10:continue
            for p,label in labels.items():
                expected=inhold and wanted==p
                tp+=int(expected and label);fp+=int(not expected and label);fn+=int(expected and not label)
            if inhold:hold.append(bool(wanted and labels[wanted]))
            if wanted is None:false_positive+=int(any(labels.values()))
            errors.append(float(np.mean(np.square(np.asarray(r["trace"][-1]["qpos"])[7:]-target))))
        summary.update(hold_dwell_controls=longest(hold),pair_A_peak=max(s["pair_A"] for s in trace),pair_B_peak=max(s["pair_B"] for s in trace),
                       max_fixture_force=max(s["total_part_force"] for s in trace),false_positive_controls=false_positive,
                       pair_tp=tp,pair_fp=fp,pair_fn=fn,pose_rmse_rad=math.sqrt(float(np.mean(errors))) if errors else None,supported_foot_slip_rmse_m_s=math.sqrt(float(np.mean(np.square(slip)))) if slip else None,
                       contact_gate=(res["reason"]=="HORIZON" and longest(hold)>=10 and wanted is not None),
                       trace_sha256=h.sha(h.canonical(rows)))
        if r1:
            summary.update(valid_full_controls=sum(r["substeps"]==10 for r in rows),
                           reference_valid_hold_controls=sum(64<=k<96 and r["substeps"]==10 for k,r in enumerate(rows)),
                           max_residual_rad=reach_delta,min_gap_A_m=min_gap,first_fixture_contact_N=first_force,
                           hold_mean_gap_A_m=float(np.mean(hold_gaps)) if hold_gaps else None,
                           max_raw_target_excess_rad=max_raw_excess,actor_parity_verified=True,
                           label_precision=tp/(tp+fp) if tp+fp else None,label_recall=tp/(tp+fn) if tp+fn else None)
    else:
        need(ul_material is not None,"UL_READER_MATERIAL")
        clip,model,norm,amp,order,lim,eff=ul_material
        path=ep/"observations.npz"
        need(raw_sha(path)==res["extra"]["observations_sha256"] and path.stat().st_size<32*1024**2,"UL_OBSERVATION_PIN")
        with zipfile.ZipFile(path) as archive:
            need(sum(i.file_size for i in archive.infolist())<=64*1024**2,"UL_TRACE_UNCOMPRESSED_CAP")
        with np.load(path,allow_pickle=False) as z:
            need(set(z.files)=={"pre_raw","pre_input","action","post_raw","observed_hoi","applied_action","action_history","source_terminal","post_valid"},"UL_TRACE_FIELDS")
            a={n:z[n] for n in z.files}
        n=len(rows);need(a["pre_raw"].shape==a["pre_input"].shape==a["post_raw"].shape==(n,4052)
             and a["action"].shape==a["applied_action"].shape==(n,29) and a["observed_hoi"].shape==(n,747)
             and a["source_terminal"].shape==(n,2) and a["post_valid"].shape==(n,)
             and a["action_history"].ndim==3 and a["action_history"].shape[0]==n and a["action_history"].shape[-1]==29
             and np.array_equal(a["action_history"][a["post_valid"].astype(bool),-1,:],a["action"][a["post_valid"].astype(bool)])
             and all(np.isfinite(x).all() for x in a.values()),"UL_READER_ABI")
        _,expected,_=h.forward(model,norm,a["pre_input"])
        need(np.allclose(expected,a["action"],atol=2e-4,rtol=1e-4) and np.array_equal(a["action"],a["applied_action"])
             and np.array_equal(a["action"],np.asarray([r["action"] for r in rows],np.float32)),"UL_READER_ACTOR")
        # Inspect actual state/force on every substep without claiming pair contact.
        errors=[];root_errors=[];angles=[];vel_errors=[];joint_errors=[];body_errors=[];tp=fp=fn=0;target_excess=0.
        for k,r in enumerate(rows):
            need(bool(a["post_valid"][k])==r["post_valid"],"UL_POST_VALID")
            target=3*a["action"][k];excess=float(max(0.,np.max(lim[:,0]-target),np.max(target-lim[:,1])))
            need(abs(excess-r["target_excess"])<1e-6,"UL_REPLAY_TARGET_EXCESS")
            target_excess=max(target_excess,r["target_excess"])
            for j,s in enumerate(r["trace"]):
                root=np.asarray(s["root"]);q=np.asarray(s["q"]);f=np.asarray(s["applied_torque"])
                reason,gap,force=violation("ul2",root[2],tilt_deg(root[3:7],xyzw=True),q,lim,f,eff*.8)
                nf=np.asarray(s["net_body_force"]);of=np.asarray(s["object_net_force"])
                need(nf.shape==(39,3) and of.shape==(3,) and np.isfinite(nf).all() and np.isfinite(of).all(),"UL_REPLAY_CONTACT_ABI")
                need(abs(float(np.linalg.norm(nf,axis=-1).max())-s["net_contact_max"])<1e-3 and abs(float(np.linalg.norm(of))-s["net_object_force"])<1e-3,"UL_REPLAY_CONTACT_NORMS")
                if max(s["net_contact_max"],s["net_object_force"])>500.:reason=reason or "NET_FORCE_CAP"
                expected_reason=r["terminal"] if j==r["substeps"]-1 and not r["post_valid"] else None
                need(reason==expected_reason and abs(gap-s["joint_excess"])<1e-7 and abs(force-s["force_excess"])<1e-4,"UL_REPLAY_GUARD")
            if r["post_valid"]:
                need(r["frame_after"]==k+1 and r["reference_sha256"]==h.sha(np.ascontiguousarray(clip[k+1],dtype="<f4").tobytes())
                     and np.array_equal(a["source_terminal"][k],[r["source_done"],r["source_terminated"]]),"UL_READER_FRAME")
                v=a["observed_hoi"][k];ref=clip[k+1]
                errors.append(float(np.linalg.norm(v[71:74]-ref[71:74])))
                root_errors.append(float(np.linalg.norm(v[:3]-ref[:3])))
                angles.append(float(np.degrees(2*np.arccos(np.clip(abs(np.dot(v[74:78],ref[74:78])),0,1)))))
                vel_errors.append(float(np.linalg.norm(v[78:81]-ref[78:81])))
                joint_errors.append(float(np.mean((v[13:42]-ref[13:42])**2)))
                body_errors.append(float(np.mean(np.sum((v[84:201].reshape(39,3)-ref[84:201].reshape(39,3))**2,axis=1))))
                actual=v[[619,629]]>.1;want=ref[[619,629]]>.1
                tp+=int(np.sum(actual&want));fp+=int(np.sum(actual&~want));fn+=int(np.sum(~actual&want))
            else:need(r["terminal"] is not None and k==n-1,"UL_UNFINISHED_EDGE")
        rms=lambda v:math.sqrt(float(np.mean(np.square(v)))) if v else None
        summary.update(valid_transitions=len(errors),object_position_rmse_m=rms(errors),object_orientation_rmse_deg=rms(angles),
                       object_velocity_rmse_m_s=rms(vel_errors),root_position_rmse_m=rms(root_errors),
                       body_position_rmse_m=math.sqrt(float(np.mean(body_errors))) if body_errors else None,
                       joint_position_rmse_rad=math.sqrt(float(np.mean(joint_errors))) if joint_errors else None,
                       hand_net_contact_tp=tp,hand_net_contact_fp=fp,hand_net_contact_fn=fn,
                       hand_net_contact_precision=tp/(tp+fp) if tp+fp else None,hand_net_contact_recall=tp/(tp+fn) if tp+fn else None,
                       max_action_target_excess_rad=target_excess,hand_object_pair_force_available=False,
                       actor_parity_verified=True,grasp_success=None)
    return summary

def ul_r1_comparison(rows,*,r2=False,r4=False,r5=False,r6=False,r7=False,r8=False,r9=False):
    from . import ul2b
    modes=ul2b.R9_MODES if r9 else ul2b.R8_MODES if r8 else ul2b.R7_MODES if r7 else ul2b.R6_MODES if r6 else ul2b.R5_MODES if r5 else ul2b.R4_MODES if r4 else ul2b.R2_MODES if r2 else ul2b.R1_MODES
    pairs=[]
    for seed in sorted({r["seed"] for r in rows}):
        by={r["mode"]:r for r in rows if r["seed"]==seed}
        need(set(by)==set(modes) and sum(r["seed"]==seed for r in rows)==len(modes),"UL_MATCHED_MODES")
        original=by[modes[0]]
        for mode in modes[1:]:
            candidate=by[mode]
            common=min(original["valid_full_controls"],candidate["valid_full_controls"])
            a=original["matched_frame_errors"][:common];b=candidate["matched_frame_errors"][:common]
            need(len(a)==len(b)==common and [r["frame"] for r in a]==[r["frame"] for r in b]==list(range(1,common+1)),"UL_R1_COMMON_WINDOW")
            def rms(x,key):return math.sqrt(float(np.mean([r[key+"_sq"] for r in x]))) if x else None
            pairs.append(dict(seed=seed,mode=mode,overlap_full_controls=common,
                              original_full_controls=original["valid_full_controls"],candidate_full_controls=candidate["valid_full_controls"],
                              original_rmse={k:rms(a,k) for k in ("joint","body","root","object")},
                              candidate_rmse={k:rms(b,k) for k in ("joint","body","root","object")},
                              original_reason=original["reason"],candidate_reason=candidate["reason"],
                              **(dict(baseline_mode=modes[0]) if (r2 or r4 or r5 or r6 or r7 or r8 or r9) else {})))
    return pairs

def cm_prefix_gate(phase,rows):
    if phase in CM_LP1_PHASES:
        if rows and rows[-1]["mode"] in ("LP1_REACH_NO_OBJECT","LP1_HOLD_REACH_NO_OBJECT","LP1_HOLD2_REACH_NO_OBJECT","LP1_HOLD3_REACH_NO_OBJECT","LP1_HOLD4_REACH_NO_OBJECT","LP1_HOLD5_REACH_NO_OBJECT"):
            gap=rows[-1]["hold_mean_gap_A_m"]
            if gap is None or gap>.010:return False
        return cm_r1_gate(rows)
    if phase in ("cm2-r2","cm2-r3","cm2-r4","cm2-r5"):
        if rows and rows[-1]["mode"]=="R38_REACH_NO_OBJECT":
            gap=rows[-1]["hold_mean_gap_A_m"]
            if gap is None or gap>.010:return False
        return cm_r1_gate([CM_R2_STANCE]+rows)
    return cm_r1_gate(rows)

def disposition(phase,rows):
    if phase in CM_LP1_PHASES:
        if len(rows)<5 or not all(r["survived"] for r in rows):
            return "HOLD_CM_LP1_STANCE" if len(rows)==1 else ("HOLD_CM_LP1_REACH" if len(rows)==2 else "HOLD_CONTACT_FEASIBILITY")
        on,wrong=rows[-2:]
        ok=(on["contact_gate"] and not wrong["contact_gate"] and on["trace_sha256"]==wrong["trace_sha256"]
            and rows[2]["false_positive_controls"]==0 and rows[1]["hold_mean_gap_A_m"] is not None and rows[1]["hold_mean_gap_A_m"]<=.010)
        tag="R11" if phase=="cm2-r11" else "R10" if phase=="cm2-r10" else "R9" if phase=="cm2-r9" else "R8" if phase=="cm2-r8" else "R7" if phase=="cm2-r7" else "R6"
        return f"{tag}_CONTACT_FEASIBILITY_REVIEW" if ok else "HOLD_CONTACT_FEASIBILITY_OR_MATCH"
    if phase=="ul2b-r9":
        return disposition("ul2b-r2",rows).replace("R2","R9")
    if phase=="ul2b-r8":
        return disposition("ul2b-r2",rows).replace("R2","R8")
    if phase=="ul2b-r7":
        return disposition("ul2b-r2",rows).replace("R2","R7")
    if phase=="ul2b-r6":
        return disposition("ul2b-r2",rows).replace("R2","R6")
    if phase=="cm2-r5":
        return disposition("cm2-r2",rows).replace("R2","R5")
    if phase=="ul2b-r5":
        return disposition("ul2b-r2",rows).replace("R2","R5")
    if phase=="cm2-r4":
        return disposition("cm2-r2",rows).replace("R2","R4")
    if phase=="ul2b-r4":
        return disposition("ul2b-r2",rows).replace("R2","R4")
    if phase=="cm2-r3":
        result=disposition("cm2-r2",rows)
        return result.replace("R2","R3")
    if phase=="ul2b-r3":
        return disposition("ul2b-r2",rows).replace("R2","R3")
    if phase=="cm2-r2":
        if len(rows)<4 or not all(r["survived"] for r in rows):
            return "HOLD_CM_R2_REACH_OR_SAFETY"
        result=disposition("cm2-r1",[CM_R2_STANCE]+rows)
        return "R2_CONTACT_FEASIBILITY_REVIEW" if result=="R1_CONTACT_FEASIBILITY_REVIEW" else result
    if phase=="ul2b-r2":
        reached=[r for r in rows if r["survived"] and r["both_hands_reference_contact_controls"]>0]
        if any(r["bilateral_reference_pair_no_floor_dwell_controls"]>=10 for r in reached):
            return "R2_PAIR_CONTACT_SCREEN_REVIEW"
        return "R2_TRACKING_REVIEW" if reached else "HOLD_TRACKING_OR_SAFETY"
    if phase=="cm2-r1":
        if len(rows)<5 or not all(r["survived"] for r in rows):
            return "HOLD_CM_R38_STANCE" if len(rows)==1 else ("HOLD_CM_R38_REACH" if len(rows)==2 else "HOLD_CONTACT_FEASIBILITY")
        on,wrong=rows[-2:]
        ok=(on["contact_gate"] and not wrong["contact_gate"] and on["trace_sha256"]==wrong["trace_sha256"]
            and rows[2]["false_positive_controls"]==0)
        return "R1_CONTACT_FEASIBILITY_REVIEW" if ok else "HOLD_CONTACT_FEASIBILITY_OR_MATCH"
    if phase=="ul2b-r1":
        candidates=[r for r in rows if r["mode"]!="ORIGINAL"]
        modes={r["mode"] for r in candidates}
        reached=[m for m in modes if all(r["survived"] and r["both_hands_reference_contact_controls"]>0 for r in candidates if r["mode"]==m)]
        contact=[m for m in reached if all(r["bilateral_reference_pair_no_floor_dwell_controls"]>=10 for r in candidates if r["mode"]==m)]
        return "R1_PAIR_CONTACT_SCREEN_REVIEW" if contact else ("R1_TRACKING_REVIEW" if reached else "HOLD_TRACKING_OR_SAFETY")
    if phase=="ul2b":
        if not all(r["survived"] for r in rows):return "HOLD_TRACKING_OR_SAFETY"
        if all(r["bilateral_reference_pair_no_floor_dwell_controls"]>=10 for r in rows):return "PAIR_CONTACT_SCREEN_REVIEW"
        return "HOLD_BILATERAL_CONTACT"
    if phase=="ul2":
        return "HOLD_PAIR_CONTACT_EVIDENCE" if all(r["survived"] for r in rows) else "HOLD_TRACKING_OR_SAFETY"
    groups={m:[r for r in rows if r["mode"]==m] for m in CM_MODES}
    same=all(a["trace_sha256"]==b["trace_sha256"] for a,b in zip(groups["CONTACT_ON"],groups["WRONG_PART"]))
    ok=(same and all(r["survived"] for r in rows) and all(r["contact_gate"] for r in groups["CONTACT_ON"])
        and all(not r["contact_gate"] for r in groups["WRONG_PART"]) and
        all(r["false_positive_controls"]==0 for m in ("NO_OBJECT","CONTACT_OFF") for r in groups[m]))
    return "PASS_SCRIPTED_CONTACT_SCREEN" if ok else "HOLD_CONTACT_FEASIBILITY_OR_MATCH"

def size_tree(slot):
    total=0
    for p in slot.rglob("*"):
        if p.is_symlink():continue
        if p.is_file():total+=p.stat().st_size
    return total

def gpu_memory():
    # No process query or idle/busy admission. Owner schedules GPU manually.
    out=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.used,memory.total","--format=csv,noheader,nounits"],
                               text=True,timeout=5).strip().splitlines()
    need(len(out)==1,"UL_SINGLE_GPU")
    uuid,used,total=(s.strip() for s in out[0].split(","))
    need(int(total)>=GPU_CAP,"UL_GPU_CAPACITY")
    return dict(uuid=uuid,used_mib=int(used),total_mib=int(total))

def child_command(args,ep,d,nonce):
    return [sys.executable,"-B","-m","research.cmul.native_eval","worker",args.phase,
            "--expected-head",args.expected_head,"--output-root",str(args.output_root),
            "--episode",str(d["index"]),"--seed",str(d["seed"]),"--mode",d["mode"]]+(
            (["--d1",str(args.d1),"--playground",str(args.playground)]+(["--lp1-policy",str(args.lp1_policy)] if args.phase in CM_LP1_PHASES else [])) if args.phase in CM_PHASES else
            ["--ul-source",str(args.ul_source),"--clip",str(args.clip),"--teacher",str(args.teacher)])

def child_environment(phase,nonce):
    env=os.environ.copy()
    # The CM R38 CPU route now receives the pinned historical repair overlays
    # from launch.sh. Keep exactly those paths for worker import parity.
    if phase not in CM_R38_PHASES:env.pop("PYTHONPATH",None)
    env.pop("PYTHONHOME",None)
    for key in ("RANK","LOCAL_RANK","WORLD_SIZE","MASTER_ADDR","MASTER_PORT"):env.pop(key,None)
    if phase in UL_B_PHASES+CM_POLICY_PHASES:
        env["CUDA_VISIBLE_DEVICES"]="";env["JAX_PLATFORMS"]="cpu"
    env.update(CMUL_CLAIM_NONCE=nonce,PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",WANDB_DISABLED="true")
    return env

def kill_child(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()

def supervise(args,plan):
    need(args.approve==PERMISSION[args.phase],"EXPLICIT_OWNER_EVAL_GO")
    if args.phase=="ul2":need(sys.version_info[:2]==(3,8),"UL_OFFICIAL_PYTHON38")
    source_admission(args.expected_head)
    material=admission(args,plan)
    root=args.output_root
    need(root.is_dir() and not root.is_symlink() and shutil.disk_usage(root).free>=FREE_RESERVE+OUTPUT_CAP,"STORAGE")
    slot=slot_path(root,args.phase)
    slot.mkdir(mode=0o700,exist_ok=False)
    nonce=secrets.token_hex(32)
    write_new(slot/"claim.json",dict(phase=args.phase,head=args.expected_head,nonce=nonce,host_sha256=phase_sha(args.phase),
                                    permission=args.approve,optimizer_updates=0,training_transitions=0))
    write_new(slot/"admission.json",material)
    started=time.monotonic();charged=0;rows=[];error=None;dispatched=0;peak=0;p=None;uuid=None
    comparison={}
    try:
        ul_material=ul_inputs(args,plan) if args.phase=="ul2" else None
        if args.phase in UL_B_PHASES:
            from . import ul2b
            ul_material=ul2b.reader_material(args,plan)
        cm_inventory=h.r38_plan(args.d1)[1] if args.phase in CM_PHASES else None
        if args.phase in CM_POLICY_PHASES:cm_inventory=(cm_inventory,cm_parent_material(args))
        for d in material["episode_schedule"]:
            if args.phase in CM_POLICY_PHASES and not cm_prefix_gate(args.phase,rows):break
            need(charged+d["horizon"]<=CAP[args.phase],"BUDGET")
            ep=slot/f"episode_{d['index']:02d}";ep.mkdir(mode=0o700)
            write_new(ep/"dispatch.json",dict(d,charge=d["horizon"],optimizer_updates=0,training_transitions=0))
            charged+=d["horizon"];dispatched+=1
            env=child_environment(args.phase,nonce)
            with (ep/"worker.log").open("xb") as log:
                p=subprocess.Popen(child_command(args,ep,d,nonce),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while p.poll() is None:
                    need(time.monotonic()-started<DEADLINE[args.phase],"WATCHDOG")
                    need(shutil.disk_usage(root).free>=FREE_RESERVE and size_tree(slot)<OUTPUT_CAP and (ep/"worker.log").stat().st_size<LOG_CAP,"OUTPUT_GUARD")
                    if args.phase=="ul2":
                        g=gpu_memory();peak=max(peak,g["used_mib"])
                        if uuid is None:uuid=g["uuid"]
                        need(uuid==g["uuid"] and g["used_mib"]<GPU_CAP,"GPU_MEMORY_CAP")
                        append_event(slot/"gpu.jsonl",dict(g,elapsed_s=time.monotonic()-started))
                    time.sleep(.5)
                if p.returncode!=0:
                    # Surface the cause in the outer log as well as the immutable
                    # per-episode log; no retry or change to the failure ledger.
                    print(f"CMUL_WORKER_LOG={ep/'worker.log'}",file=sys.stderr,flush=True)
                    try:
                        with (ep/"worker.log").open("rb") as failed_log:
                            failed_log.seek(max(0,(ep/"worker.log").stat().st_size-4096))
                            print(failed_log.read(4096).decode("utf-8",errors="replace"),file=sys.stderr,flush=True)
                    except OSError:
                        pass
                need(p.returncode==0,"WORKER_FAILED_"+str(p.returncode));p=None
            need(size_tree(slot)<OUTPUT_CAP and (ep/"worker.log").stat().st_size<LOG_CAP,"OUTPUT_POST_GUARD")
            row=replay_episode(args.phase,ep,d,plan,ul_material,cm_inventory)
            rows.append(row);print(json.dumps(row,sort_keys=True),flush=True)
        if args.phase in ("ul2b-r1","ul2b-r2","ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9"):comparison=dict(matched_overlap=ul_r1_comparison(rows,r2=args.phase=="ul2b-r2",r4=args.phase=="ul2b-r4",r5=args.phase=="ul2b-r5",r6=args.phase=="ul2b-r6",r7=args.phase=="ul2b-r7",r8=args.phase=="ul2b-r8",r9=args.phase=="ul2b-r9"))
    except BaseException as exc:
        error=type(exc).__name__+": "+str(exc)
        if p is not None:kill_child(p)
    gated_prefix=(args.phase in CM_POLICY_PHASES and bool(rows) and not cm_prefix_gate(args.phase,rows)
                  and dispatched==len(rows)<len(material["episode_schedule"]) and charged==128*len(rows))
    complete=error is None and (gated_prefix or (dispatched==len(material["episode_schedule"])==len(rows) and charged==CAP[args.phase]))
    journal_dispatches=journal_results=0
    for ep in slot.glob("episode_*"):
        j=ep/"journal.jsonl"
        if not j.is_file():continue
        for line in j.read_bytes().splitlines():
            try:
                rec=json.loads(line)
                journal_dispatches+=int(rec.get("event")=="dispatch")
                journal_results+=int(rec.get("event")=="result")
            except (ValueError,AttributeError,TypeError):pass
    if complete and (journal_dispatches!=sum(r["actual_controls"] for r in rows) or journal_results!=journal_dispatches):
        complete=False;error="CMUL_GLOBAL_JOURNAL_ACCOUNTING"
    term=dict(status="COMPLETE_EVALUATION" if complete else "STOP_TECHNICAL",phase=args.phase,
              complete=complete,accounting_verified=complete,charged_controls=charged,completed_episodes=len(rows),
              dispatched_episodes=dispatched,actual_controls=sum(r["actual_controls"] for r in rows),
              actual_controls_scope="verified_completed_episodes_only",observed_journal_dispatches=journal_dispatches,
              observed_journal_results=journal_results,partial_worker_controls_unverified=not complete,
              physics_substeps=sum(r["physics_substeps"] for r in rows),optimizer_updates=0,training_transitions=0,
              scientific_acceptance=False,continuation_authorized=False,disposition=disposition(args.phase,rows) if complete else "HOLD_TECHNICAL",
              error=error,elapsed_seconds=time.monotonic()-started,peak_sampled_gpu_mib=peak if args.phase=="ul2" else None)
    if args.phase in CM_POLICY_PHASES+("ul2b-r1","ul2b-r2","ul2b-r3","ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9"):
        term.update(controls_cap=CAP[args.phase],undispatched_controls=CAP[args.phase]-charged)
        if args.phase in CM_POLICY_PHASES:term["scientific_prefix_stop"]=bool(gated_prefix)
    write_new(slot/"evaluation.json",dict(episodes=rows,**term,**(comparison if complete else {})))
    write_new(slot/"terminal.json",term)
    print(json.dumps(term,sort_keys=True),flush=True);need(complete,"NATIVE_STOP")

def worker(args,plan):
    source_admission(args.expected_head)
    slot=slot_path(args.output_root,args.phase);claim=json.loads((slot/"claim.json").read_bytes())
    need(claim["head"]==args.expected_head and claim["phase"]==args.phase and claim["host_sha256"]==phase_sha(args.phase)
         and claim["permission"]==PERMISSION[args.phase] and secrets.compare_digest(claim["nonce"],os.environ.pop("CMUL_CLAIM_NONCE","")),"WORKER_CLAIM")
    ep=slot/f"episode_{args.episode:02d}";d=json.loads((ep/"dispatch.json").read_bytes())
    schedule_row=schedule(args.phase,plan)[args.episode]
    need(d==dict(schedule_row,charge=HORIZON[args.phase],optimizer_updates=0,training_transitions=0)
         and d["seed"]==args.seed and d["mode"]==args.mode,"WORKER_DISPATCH")
    # Exclusive worker claim even if someone separately re-invokes internal route.
    write_new(ep/"worker_claim.json",dict(pid=os.getpid(),phase=args.phase,episode=args.episode))
    resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,32*1024**2))
    if args.phase in CM_PHASES:cm_episode(args,plan,ep)
    elif args.phase in UL_B_PHASES:
        from . import ul2b
        ul2b.episode(args,plan,ep)
    else:ul_episode(args,plan,ep)

def replay(args,plan):
    source_admission(args.expected_head)
    slot=slot_path(args.output_root,args.phase)
    term=json.loads((slot/"terminal.json").read_bytes());old=json.loads((slot/"evaluation.json").read_bytes())
    need(term["complete"] and term["status"]=="COMPLETE_EVALUATION","REPLAY_COMPLETE_ONLY")
    ul=ul_inputs(args,plan) if args.phase=="ul2" else None
    if args.phase in UL_B_PHASES:
        from . import ul2b
        ul=ul2b.reader_material(args,plan)
    cm_inventory=h.r38_plan(args.d1)[1] if args.phase in CM_PHASES else None
    if args.phase in CM_POLICY_PHASES:cm_inventory=(cm_inventory,cm_parent_material(args))
    rows=[]
    for d in schedule(args.phase,plan):
        if args.phase in CM_POLICY_PHASES and not cm_prefix_gate(args.phase,rows):break
        ep=slot/f"episode_{d['index']:02d}"
        need(json.loads((ep/"dispatch.json").read_bytes())==dict(d,charge=d["horizon"],optimizer_updates=0,training_transitions=0),"REPLAY_DISPATCH")
        rows.append(replay_episode(args.phase,ep,d,plan,ul,cm_inventory))
    charged=sum(x["charged_controls"] for x in rows)
    if args.phase in CM_POLICY_PHASES:
        need(len(list(slot.glob("episode_*")))==len(rows) and charged<=CAP[args.phase]
             and term["controls_cap"]==CAP[args.phase] and term["undispatched_controls"]==CAP[args.phase]-charged
             and term["scientific_prefix_stop"]==(charged<CAP[args.phase]),"CM_R1_PREFIX_REPLAY")
    else:need(charged==CAP[args.phase],"REPLAY_CAP")
    need(h.canonical(rows)==h.canonical(old["episodes"]) and term["charged_controls"]==charged
         and term["actual_controls"]==sum(x["actual_controls"] for x in rows) and term["disposition"]==disposition(args.phase,rows),"REPLAY_ACCOUNTING")
    if args.phase in ("ul2b-r1","ul2b-r2","ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9"):need(old["matched_overlap"]==ul_r1_comparison(rows,r2=args.phase=="ul2b-r2",r4=args.phase=="ul2b-r4",r5=args.phase=="ul2b-r5",r6=args.phase=="ul2b-r6",r7=args.phase=="ul2b-r7",r8=args.phase=="ul2b-r8",r9=args.phase=="ul2b-r9"),"UL_COMPARISON_REPLAY")
    print(json.dumps(dict(status="INDEPENDENT_REPLAY_PASS",phase=args.phase,episodes=len(rows),charged_controls=term["charged_controls"],
                          actual_controls=term["actual_controls"],optimizer_updates=0,disposition=term["disposition"]),sort_keys=True))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("plan","run","worker","read"))
    ap.add_argument("phase",choices=tuple(CAP))
    ap.add_argument("--expected-head",required=True);ap.add_argument("--output-root",type=Path,default=Path("/data/nguyenbui/iarl"))
    for name in ("d1","playground","ul-source","clip","teacher","lp1-policy"):ap.add_argument("--"+name,type=Path)
    ap.add_argument("--approve");ap.add_argument("--episode",type=int);ap.add_argument("--seed",type=int);ap.add_argument("--mode")
    args=ap.parse_args()
    required=(("d1","playground","lp1_policy") if args.phase in CM_LP1_PHASES else ("d1","playground")) if args.phase in CM_PHASES else ("ul_source","clip","teacher")
    for name in required:
        p=getattr(args,name);need(p is not None,"ARG_"+name);setattr(args,name,p.absolute())
    args.output_root=args.output_root.absolute()
    plan=frozen_plan()
    if args.command=="plan":
        source_admission(args.expected_head);print(json.dumps(admission(args,plan),sort_keys=True))
    elif args.command=="run":supervise(args,plan)
    elif args.command=="worker":worker(args,plan)
    else:replay(args,plan)

if __name__=="__main__":main()
