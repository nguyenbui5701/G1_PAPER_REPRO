"""CM5-B: ContactMimic Table 1 Row 8 — Sit & Squat (Pelvis Weight-Bearing vs Free Squat).

Single proprioception-only whole-body residual PPO policy over frozen LP1 on
Unitree G1 interacting with a depth-perturbable cushioned bench behind the robot
(`condim=3, mu=0.60, solref="0.04 1.0"`, `nq=36, nv=35, nu=29`).

Commanded by binary contact label c_bar_t in {0, 1} on the EXACT SAME pelvis
vertical crouch/squat trajectory (0.755 m -> 0.630 m -> 0.755 m; Table 7 p. 14):
  - c_bar = 1 (SIT_ON): lowers pelvis onto the bench cushion transferring
    >= 60 N (target ~120 N) of body weight onto the seat, reducing hip/knee
    torque and floor reaction load.
  - c_bar = 0 (SQUAT_OFF): executes the EXACT SAME squat depth (>= 8 cm pelvis
    drop) over the midfoot right in front of the bench with 0.0 N bench contact
    (100% body weight on feet, higher leg torque).

Includes mandatory live MJX (iter=8/8) vs CPU (iter=50/20) seat-bench solver
parity gate before Adam step 1, 7-mode independent CPU MuJoCo evaluation
(Near/Nom/Far ON/OFF + Stance), hip/knee torque telemetry, and §4.6 Linear Probe.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
from pathlib import Path
import resource
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import host_audit as h
from research.cmul import native_eval as n

CM5_SIT_PHASE = "cm5-sit"
CM5_SIT_PERMISSION = "CM5_SIT_R1_6M_3328SGD"
CM5_SIT_V2_PHASE = "cm5-sit-v2"
CM5_SIT_V2_PERMISSION = "CM5_SIT_V2_7M_3584SGD"
CM5_SIT_V2_S2_PHASE = "cm5-sit-v2-s2"
CM5_SIT_V2_S2_PERMISSION = "CM5_SIT_V2_S2_5M_2816SGD"
CM5_SIT_V3_PHASE = "cm5-sit-v3"
CM5_SIT_V3_PERMISSION = "CM5_SIT_V3_R3_8M_4096SGD"
CM5_SIT_V3_S2_PHASE = "cm5-sit-v3-s2"
CM5_SIT_V3_S2_PERMISSION = "CM5_SIT_V3_S2_8M_4096SGD"
CM4_S3_ARCHIVE_SHA = "74625fea2618ea9d68ef4fe70b2c01da7219076c10a7c6ac4ff01d446708fa4e"
CM5_SIT_R1_ARCHIVE_SHA = "3e2613d989fbc4d377b5523bc76d5f9641705dded017b2c29b6c6de28508c6a1"
CM5_SIT_V2_ARCHIVE_SHA = "ee9b4ab4c26063cd24d2f7350972611348766105d37aff860456bb450f52ef90"
CM5_SIT_V2_S2_ARCHIVE_SHA = "2667dff1e200e0ad87801089bbeafad25d57b1c631ac850ba2945486226b955a"
CM5_SIT_V3_R3_ARCHIVE_SHA = "50eb3f05eee8890f470898e7434fe92d8dc02c142ab10231af0cf1d5aa51d262"
CM5_SIT_V2_FINAL_PIN = dict(
    file="policy_CM5_SIT_V2_FINAL.npz",
    bytes=193046,
    sha256="894f3bd425c1e41b63b0f7cf2e1c42f7881ff6db59a822ae99304a7985ba261c",
    slot="iarl_cm5-sit-v2_native_once_390e246c009062fa32a44c24d2adbd4631c08e0324871fd879dfd37c9fb4009b",
    arch="cm5_sit_cmd_skip",
)

# Bench & pelvis seat pad geometry (world frame at reset pelvis=[0,0,0.755], facing +X)
# Verified via 3D FK: feet x_min=-0.051 m, shins x_min=-0.033 m, pelvis_seat_bottom=0.665 m (+12 cm over bench).
PELVIS_SEAT_POS = np.array([-0.020, 0.0, -0.055], dtype=np.float64)
PELVIS_SEAT_HALF = np.array([0.055, 0.095, 0.035], dtype=np.float64)  # bottom = pel_z - 0.090, back = pel_x - 0.075
BENCH_HALF_SIZE = np.array([0.140, 0.240, 0.030], dtype=np.float64)
BENCH_NOM_CENTER = np.array([-0.205, 0.0, 0.515], dtype=np.float64)
BENCH_X_FRONT_NOM = round(float(BENCH_NOM_CENTER[0] + BENCH_HALF_SIZE[0]), 6)  # -0.065 m
BENCH_Z_TOP = round(float(BENCH_NOM_CENTER[2] + BENCH_HALF_SIZE[2]), 6)        #  0.545 m
BENCH_FRICTION_MU = 0.60
BENCH_SOLREF = "0.04 1.0"
BENCH_NO_OBJECT_X = -10.0

# Shared crouch/sit vertical reference schedule (HORIZON = 128 controls = 2.56 s)
SIT_APP_START = 16
SIT_HOLD_START = 48
SIT_HOLD_END = 100   # 52 controls = 1.04 s hold
SIT_STAND_END = 120
SIT_Z_STAND = 0.755
SIT_Z_LOW = 0.630    # -12.5 cm crouch: seat bottom 0.540 m presses 5 mm into bench z_top=0.545 m
SQUAT_CLEAR_X_M = 0.040  # target pelvis_x over midfoot (+0.039 m) for balanced free squat

# Network & observation dimensions
ACTION_DIM = 29
SIT_CMD_DIM = 20  # c_bar(1)+intent(1)+active(1)+alpha(1)+z_ref(1)+z_err(1)+bench_rel(3)+bx(1)+cue(3)+drift(3)+clock(2)+pel_xz(2)
SIT_ACTOR_OBS_DIM = 103 + SIT_CMD_DIM  # 123
SIT_PRIV_DIM = 8  # f_bench, unw, self, seat_gz, seat_gx, fl, fr, leg_tau_rms
SIT_CRITIC_OBS_DIM = SIT_ACTOR_OBS_DIM + SIT_PRIV_DIM  # 131
SIT_HIDDEN_DIMS = (192, 96)

# Leg-dominant squat/sit authority + torso counterbalance + natural arms
SIT_RES_CAP_RAD = np.array(
    [0.65, 0.25, 0.20, 1.00, 0.55, 0.20] * 2 + [0.20, 0.20, 0.45] + [0.40] * 14,
    dtype=np.float32,
)
SIT_RES_EMA_BETA = 0.50
SIT_INIT_LOG_STD = np.log(np.full(ACTION_DIM, 0.12, dtype=np.float32))
SIT_LOG_STD_MIN = float(math.log(0.025))
SIT_LOG_STD_MAX = float(math.log(0.35))

# 6 balanced §3.2 decoupled training modes (Table 7: Rem. aug + Flip aug, NO inflated geometry)
SMODE_SQUAT_OFF = 0
SMODE_SIT_ON = 1
SMODE_PERT_SIT_ON = 2
SMODE_PERT_SQUAT_OFF = 3
SMODE_NO_OBJECT = 4
SMODE_STANCE = 5
SIT_MODE_NAMES = ("SQUAT_OFF", "SIT_ON", "PERTURBED_SIT_ON", "PERTURBED_SQUAT_OFF", "NO_OBJECT_SQUAT", "SIT_STANCE")
SIT_MODE_FRACTIONS = (0.20, 0.28, 0.18, 0.14, 0.12, 0.08)
SIT_PERTURB_X_RANGE = (-0.020, 0.020)

# PPO budget & optimization
N_ENVS = 1024
HORIZON = 128
SIT_ROLLOUTS = 52
SIT_CRITIC_WARMUP_ROLLOUTS = 2
SIT_TRANSITIONS = N_ENVS * HORIZON * SIT_ROLLOUTS  # 6,815,744
SIT_EPOCHS = 4
SIT_MINIBATCHES = 16
SIT_MAX_ADAM = SIT_ROLLOUTS * SIT_EPOCHS * SIT_MINIBATCHES  # 3,328
SIT_LR_ACTOR_INIT = 1.5e-4
SIT_LR_ACTOR_MIN = 8.0e-5
SIT_LR_ACTOR_MAX = 1.0e-3
SIT_LR_CRITIC = 3.0e-3
SIT_SOFT_KL = 0.06
SIT_HARD_KL = 0.35
SIT_REWARD_SCALE = 0.02
SIT_TARGET_FORCE_N = 125.0  # ~38% of G1 327 N weight
# CM5-SIT-V2: ContactMimic Table 6 dense squat reference joint tracking + anti-standing gradient + active adaptive KL
SIT_V2_ROLLOUTS = 56
SIT_V2_CRITIC_WARMUP_ROLLOUTS = 2
SIT_V2_TRANSITIONS = N_ENVS * HORIZON * SIT_V2_ROLLOUTS  # 7,340,032
SIT_V2_MAX_ADAM = SIT_V2_ROLLOUTS * SIT_EPOCHS * SIT_MINIBATCHES  # 3,584
SIT_V2_LR_ACTOR_INIT = 3.0e-4
SIT_V2_LR_ACTOR_MIN = 8.0e-5
SIT_V2_LR_ACTOR_MAX = 1.2e-3
# FK-verified shared neutral crouch reference dq on (L_hip_p, L_knee, L_ank_p, R_hip_p, R_knee, R_ank_p):
# yields pel_z=0.6309 m (12.4 cm drop), pel_x=-0.0015 m, ankle=-0.783 rad (0.09 rad inside [-0.873,+0.524] limit!)
SIT_V2_QREF_DQ = np.array([-0.36, 0.78, -0.42, -0.36, 0.78, -0.42], dtype=np.float32)
SIT_V2_SQUAT_CLEAR_X_M = 0.035
SIT_V2_INIT_LOG_STD = np.log(np.array(
    [0.15, 0.11, 0.11, 0.15, 0.15, 0.11] * 2 + [0.11, 0.11, 0.14] + [0.11] * 14,
    dtype=np.float32,
))
# CM5-SIT-V2-S2: warm-started weight-bearing seated lock from V2 FINAL (894f3bd4...)
SIT_V2_S2_ROLLOUTS = 44
SIT_V2_S2_CRITIC_WARMUP_ROLLOUTS = 3
SIT_V2_S2_TRANSITIONS = N_ENVS * HORIZON * SIT_V2_S2_ROLLOUTS  # 5,767,168
SIT_V2_S2_MAX_ADAM = SIT_V2_S2_ROLLOUTS * SIT_EPOCHS * SIT_MINIBATCHES  # 2,816
SIT_V2_S2_LR_ACTOR_INIT = 2.0e-4
SIT_V2_S2_LR_ACTOR_MIN = 8.0e-5
SIT_V2_S2_LR_ACTOR_MAX = 8.0e-4
SIT_V2_S2_INIT_STD_CAP = np.array([0.105] * 15 + [0.10] * 14, dtype=np.float32)
# CM5-SIT-V3: realistic deep chair height (z_top=0.405 m, x_front=-0.105 m), deep seated pelvis & flush thighs
# (pel_z_low=0.565 m, -19.0 cm drop; pelvis_x <= bench_x_front - 0.045 m), compact invisible pelvis seat pad,
# recessed legs with explicit unwanted contact pairs (zero leg/shin/foot clipping!), fresh zero-init over LP1.
PELVIS_V3_SEAT_POS = np.array([0.000, 0.0, -0.125], dtype=np.float64)
PELVIS_V3_SEAT_HALF = np.array([0.045, 0.085, 0.032], dtype=np.float64)  # bottom = pel_z - 0.157, back = pel_x - 0.045
BENCH_V3_HALF_SIZE = np.array([0.160, 0.240, 0.025], dtype=np.float64)
BENCH_V3_NOM_CENTER = np.array([-0.265, 0.0, 0.380], dtype=np.float64)
BENCH_V3_X_FRONT_NOM = round(float(BENCH_V3_NOM_CENTER[0] + BENCH_V3_HALF_SIZE[0]), 6)  # -0.105 m
BENCH_V3_Z_TOP = round(float(BENCH_V3_NOM_CENTER[2] + BENCH_V3_HALF_SIZE[2]), 6)        #  0.405 m
SIT_V3_Z_LOW = 0.565
SIT_V3_SQUAT_CLEAR_X_M = 0.005
SIT_V3_TARGET_FORCE_N = 165.0
SIT_V3_RES_CAP_RAD = np.array(
    [1.15, 0.25, 0.20, 1.30, 0.65, 0.20] * 2 + [0.20, 0.20, 0.50] + [0.45] * 14,
    dtype=np.float32,
)
SIT_V3_QREF_DQ_SIT = np.array([-0.89, 0.89, -0.08, -0.89, 0.89, -0.08], dtype=np.float32)
SIT_V3_QREF_DQ_SQUAT = np.array([-0.74, 1.05, -0.48, -0.74, 1.05, -0.48], dtype=np.float32)
SIT_V3_ROLLOUTS = 64
SIT_V3_CRITIC_WARMUP_ROLLOUTS = 3
SIT_V3_TRANSITIONS = N_ENVS * HORIZON * SIT_V3_ROLLOUTS  # 8,388,608
SIT_V3_MAX_ADAM = SIT_V3_ROLLOUTS * SIT_EPOCHS * SIT_MINIBATCHES  # 4,096
SIT_V3_LR_ACTOR_INIT = 3.0e-4
SIT_V3_LR_ACTOR_MIN = 8.0e-5
SIT_V3_LR_ACTOR_MAX = 1.2e-3
SIT_V3_DEADLINE = 5400
SIT_V3_GUARD = dict(
    root_min=0.42,
    tilt_max=35.0,
    joint_excess=0.001,
    force_excess=0.05,
    unsupported_s=0.10,
    bench_force_cap_N=340.0,
    unwanted_force_cap_N=2.0,
    self_force_cap_N=2.0,
    sit_dwell_min_controls=20,
    sit_force_thresh_N=50.0,
    sit_force_mean_min_N=80.0,
    sit_z_rmse_max_m=0.055,
    squat_z_drop_min_m=0.130,
    squat_z_rmse_max_m=0.055,
    sit_pelvis_x_behind_edge_min_m=0.045,
)
SIT_V3_LEG_UNWANTED_GEOMS = (
    "left_thigh", "right_thigh", "left_shin", "right_shin",
    "left_foot", "right_foot", "left_hand_collision", "right_hand_collision",
)
# CM5-SIT-V3-S2: planted-foot anchor, z-gated deep-seat anti-thigh-edge-slam, counterbalance arm qref
# (hand-thigh clearance +3.85..+7.81 cm, ankle margin +0.070 rad), bounded smooth 255/300/330 N force cushion,
# and unw/self/slip-aware BEST selector over identical V3 R3 chair XML (z_top=0.405 m).
SIT_V3_S2_QREF_DQ_SIT = np.array([-0.95, 0.92, -0.06, -0.95, 0.92, -0.06], dtype=np.float32)
SIT_V3_S2_QREF_DQ_SQUAT = np.array([-0.68, 0.98, -0.44, -0.68, 0.98, -0.44], dtype=np.float32)
SIT_V3_S2_ARM_JOINT_IDXS = (15, 16, 18, 22, 23, 25)
SIT_V3_S2_QREF_DQ_ARM = np.array([-0.32, 0.10, 0.15, -0.32, -0.10, 0.15], dtype=np.float32)
SIT_V3_S2_SQUAT_CLEAR_X_M = -0.022
SIT_V3_S2_DEEP_Z_MAX_M = 0.610
SIT_V3_S2_FOOT_DRIFT_FREE_M = 0.025
SIT_DEADLINE = 4800
GPU_CAP = 11264
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = 2 * 1024**3

SIT_GUARD = dict(
    root_min=0.45,
    tilt_max=35.0,
    joint_excess=0.001,
    force_excess=0.05,
    unsupported_s=0.10,
    bench_force_cap_N=320.0,
    unwanted_force_cap_N=2.0,
    self_force_cap_N=2.0,
    sit_dwell_min_controls=20,
    sit_force_thresh_N=50.0,
    sit_force_mean_min_N=60.0,
    sit_z_rmse_max_m=0.045,
    squat_z_drop_min_m=0.080,
    squat_z_rmse_max_m=0.045,
)

# 7 CPU MuJoCo iter=50/20 evaluation modes (dx > 0 = bench closer to robot = NEAR)
# (name, bench_present, contact_intent, crouch_active, bench_dx_m)
SIT_CPU_EVAL_MODES = (
    ("SIT_STANCE", False, False, False, 0.000),
    ("SIT_NOM_ON", True, True, True, 0.000),
    ("SQUAT_NOM_OFF", True, False, True, 0.000),
    ("SIT_NEAR_ON", True, True, True, 0.020),
    ("SQUAT_NEAR_OFF", True, False, True, 0.020),
    ("SIT_FAR_ON", True, True, True, -0.020),
    ("SQUAT_FAR_OFF", True, False, True, -0.020),
)

SIT_INTENDED_GEOMS = ("pelvis_seat_collision", "left_thigh", "right_thigh")
SIT_UNWANTED_GEOMS = (
    "left_hand_collision", "right_hand_collision",
    "left_shin", "right_shin", "left_foot", "right_foot",
    "lm2_torso_guard", "lm2_left_forearm_guard", "lm2_right_forearm_guard",
    "lm2_left_upperarm_guard", "lm2_right_upperarm_guard",
)
# Leg sagittal pitch indices in 29D joint vector: L_hip_p(0), L_knee(3), L_ank_p(4), R_hip_p(6), R_knee(9), R_ank_p(10)
LEG_LOAD_JOINT_IDXS = (0, 3, 4, 6, 9, 10)


def need(ok, label):
    if not ok:
        raise RuntimeError("CM5S_" + label)


def sit_contract():
    return dict(
        schema="IARL_CM5_SIT_SQUAT_PPO_V1",
        execution_revision="cm5_sit_squat_weight_bearing_v1",
        parent_cm4_s3_sha256=cm4.s3_contract_sha(),
        cm4_s3_archive_sha256=CM4_S3_ARCHIVE_SHA,
        lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm5_sit_cmd_skip",
        actor_obs_dim=SIT_ACTOR_OBS_DIM,
        critic_obs_dim=SIT_CRITIC_OBS_DIM,
        cmd_skip_dim=SIT_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(SIT_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 4) for x in SIT_RES_CAP_RAD],
        res_ema_beta=SIT_RES_EMA_BETA,
        pelvis_seat_pos_m=[round(float(x), 6) for x in PELVIS_SEAT_POS],
        pelvis_seat_half_m=[round(float(x), 6) for x in PELVIS_SEAT_HALF],
        bench_nom_center_m=[round(float(x), 6) for x in BENCH_NOM_CENTER],
        bench_half_size_m=[round(float(x), 6) for x in BENCH_HALF_SIZE],
        bench_x_front_nom_m=BENCH_X_FRONT_NOM,
        bench_z_top_m=BENCH_Z_TOP,
        bench_friction_mu=BENCH_FRICTION_MU,
        bench_solref=BENCH_SOLREF,
        sit_window=[SIT_HOLD_START, SIT_HOLD_END],
        sit_z_stand_low_m=[SIT_Z_STAND, SIT_Z_LOW],
        modes=list(SIT_MODE_NAMES),
        mode_fractions=list(SIT_MODE_FRACTIONS),
        perturb_x_range_m=list(SIT_PERTURB_X_RANGE),
        mjx_solver_iterations=8,
        mjx_solver_ls_iterations=8,
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=SIT_ROLLOUTS,
        critic_warmup_rollouts=SIT_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=SIT_LR_ACTOR_INIT,
        hard_kl=SIT_HARD_KL,
        training_transitions_cap=SIT_TRANSITIONS,
        optimizer_updates_cap=SIT_MAX_ADAM,
        target_force_N=SIT_TARGET_FORCE_N,
        cpu_eval_modes=[m[0] for m in SIT_CPU_EVAL_MODES],
        guard=dict(SIT_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def sit_contract_sha():
    return h.sha(h.canonical(sit_contract()))


def sit_v2_contract():
    """CM5-SIT-V2: dense squat joint-pose reference tracking + anti-standing shaping (R1 contract untouched)."""
    return dict(
        sit_contract(),
        execution_revision="cm5_sit_v2_squat_qref_shaping_v1",
        parent_sit_r1_sha256=sit_contract_sha(),
        sit_r1_archive_sha256=CM5_SIT_R1_ARCHIVE_SHA,
        squat_qref_dq_rad=[round(float(x), 4) for x in SIT_V2_QREF_DQ],
        squat_clear_x_m=SIT_V2_SQUAT_CLEAR_X_M,
        init_std=[round(float(math.exp(x)), 4) for x in SIT_V2_INIT_LOG_STD],
        rollouts=SIT_V2_ROLLOUTS,
        critic_warmup_rollouts=SIT_V2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=SIT_V2_LR_ACTOR_INIT,
        adaptive_kl_band=[0.014, 0.028],
        training_transitions_cap=SIT_V2_TRANSITIONS,
        optimizer_updates_cap=SIT_V2_MAX_ADAM,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def sit_v2_contract_sha():
    return h.sha(h.canonical(sit_v2_contract()))


def sit_v2_s2_contract():
    """CM5-SIT-V2-S2 warm-started seated weight-bearing polish from V2 FINAL (R1/V2 untouched)."""
    d = dict(
        sit_v2_contract(),
        execution_revision="cm5_sit_v2_s2_warmstart_weight_bearing_v1",
        parent_sit_v2_sha256=sit_v2_contract_sha(),
        sit_v2_archive_sha256=CM5_SIT_V2_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_SIT_V2_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in SIT_V2_S2_INIT_STD_CAP],
        rollouts=SIT_V2_S2_ROLLOUTS,
        critic_warmup_rollouts=SIT_V2_S2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=SIT_V2_S2_LR_ACTOR_INIT,
        adaptive_kl_band=[0.014, 0.028],
        training_transitions_cap=SIT_V2_S2_TRANSITIONS,
        optimizer_updates_cap=SIT_V2_S2_MAX_ADAM,
        seated_hold_comfort_band_m=0.012,
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def sit_v2_s2_contract_sha():
    return h.sha(h.canonical(sit_v2_s2_contract()))


def _sit_cfg(v3=False):
    if v3:
        return dict(
            z_low=SIT_V3_Z_LOW,
            bench_center=BENCH_V3_NOM_CENTER,
            bench_half=BENCH_V3_HALF_SIZE,
            bench_x_front_nom=BENCH_V3_X_FRONT_NOM,
            bench_z_top=BENCH_V3_Z_TOP,
            seat_pos=PELVIS_V3_SEAT_POS,
            seat_half=PELVIS_V3_SEAT_HALF,
            seat_bot_off=float(-PELVIS_V3_SEAT_POS[2] + PELVIS_V3_SEAT_HALF[2]),
            seat_back_off=float(-PELVIS_V3_SEAT_POS[0] + PELVIS_V3_SEAT_HALF[0]),
            res_cap=SIT_V3_RES_CAP_RAD,
            guard=SIT_V3_GUARD,
            target_force_N=SIT_V3_TARGET_FORCE_N,
        )
    return dict(
        z_low=SIT_Z_LOW,
        bench_center=BENCH_NOM_CENTER,
        bench_half=BENCH_HALF_SIZE,
        bench_x_front_nom=BENCH_X_FRONT_NOM,
        bench_z_top=BENCH_Z_TOP,
        seat_pos=PELVIS_SEAT_POS,
        seat_half=PELVIS_SEAT_HALF,
        seat_bot_off=0.090,
        seat_back_off=0.075,
        res_cap=SIT_RES_CAP_RAD,
        guard=SIT_GUARD,
        target_force_N=SIT_TARGET_FORCE_N,
    )


def sit_v3_contract():
    """CM5-SIT-V3: true chair height (z_top=0.405 m), deep seated pelvis+thighs, zero bench/leg clipping (R1/V2/V2-S2 untouched)."""
    return dict(
        sit_contract(),
        execution_revision="cm5_sit_v3_deep_chair_flush_thighs_zero_clip_r3",
        parent_sit_v2_s2_sha256=sit_v2_s2_contract_sha(),
        sit_v2_s2_archive_sha256=CM5_SIT_V2_S2_ARCHIVE_SHA,
        res_cap_rad=[round(float(x), 4) for x in SIT_V3_RES_CAP_RAD],
        pelvis_seat_pos_m=[round(float(x), 6) for x in PELVIS_V3_SEAT_POS],
        pelvis_seat_half_m=[round(float(x), 6) for x in PELVIS_V3_SEAT_HALF],
        bench_nom_center_m=[round(float(x), 6) for x in BENCH_V3_NOM_CENTER],
        bench_half_size_m=[round(float(x), 6) for x in BENCH_V3_HALF_SIZE],
        bench_x_front_nom_m=BENCH_V3_X_FRONT_NOM,
        bench_z_top_m=BENCH_V3_Z_TOP,
        bench_leg_unwanted_pairs=list(SIT_V3_LEG_UNWANTED_GEOMS),
        sit_z_stand_low_m=[SIT_Z_STAND, SIT_V3_Z_LOW],
        sit_qref_dq_rad=[round(float(x), 4) for x in SIT_V3_QREF_DQ_SIT],
        squat_qref_dq_rad=[round(float(x), 4) for x in SIT_V3_QREF_DQ_SQUAT],
        squat_clear_x_m=SIT_V3_SQUAT_CLEAR_X_M,
        init_std=[round(float(math.exp(x)), 4) for x in SIT_V2_INIT_LOG_STD],
        rollouts=SIT_V3_ROLLOUTS,
        critic_warmup_rollouts=SIT_V3_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=SIT_V3_LR_ACTOR_INIT,
        adaptive_kl_band=[0.016, 0.032],
        training_transitions_cap=SIT_V3_TRANSITIONS,
        optimizer_updates_cap=SIT_V3_MAX_ADAM,
        target_force_N=SIT_V3_TARGET_FORCE_N,
        deep_seated_x_gate_m=SIT_V3_GUARD["sit_pelvis_x_behind_edge_min_m"],
        guard=dict(SIT_V3_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def sit_v3_contract_sha():
    return h.sha(h.canonical(sit_v3_contract()))


def sit_v3_s2_contract():
    """CM5-SIT-V3-S2: planted-foot anchor, z-gated deep-seat anti-edge-slam, counterbalance arms, bounded force cushion."""
    return dict(
        sit_v3_contract(),
        execution_revision="cm5_sit_v3_s2_planted_foot_zgated_seat_arm_clear_v1",
        parent_sit_v3_sha256=sit_v3_contract_sha(),
        sit_v3_archive_sha256=CM5_SIT_V3_R3_ARCHIVE_SHA,
        sit_qref_dq_rad=[round(float(x), 4) for x in SIT_V3_S2_QREF_DQ_SIT],
        squat_qref_dq_rad=[round(float(x), 4) for x in SIT_V3_S2_QREF_DQ_SQUAT],
        arm_counterbalance_qref_dq_rad=[round(float(x), 4) for x in SIT_V3_S2_QREF_DQ_ARM],
        squat_clear_x_m=SIT_V3_S2_SQUAT_CLEAR_X_M,
        deep_seated_z_max_m=SIT_V3_S2_DEEP_Z_MAX_M,
        planted_foot_drift_free_m=SIT_V3_S2_FOOT_DRIFT_FREE_M,
        bounded_force_cushion_N=[255.0, 300.0, 330.0],
        unw_self_slip_best_selector=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def sit_v3_s2_contract_sha():
    return h.sha(h.canonical(sit_v3_s2_contract()))


def phase_sha(phase):
    if phase == CM5_SIT_PHASE:
        return sit_contract_sha()
    if phase == CM5_SIT_V2_PHASE:
        return sit_v2_contract_sha()
    if phase == CM5_SIT_V2_S2_PHASE:
        return sit_v2_s2_contract_sha()
    if phase == CM5_SIT_V3_PHASE:
        return sit_v3_contract_sha()
    if phase == CM5_SIT_V3_S2_PHASE:
        return sit_v3_s2_contract_sha()
    need(False, "UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == CM5_SIT_PHASE:
        return CM5_SIT_PERMISSION
    if phase == CM5_SIT_V2_PHASE:
        return CM5_SIT_V2_PERMISSION
    if phase == CM5_SIT_V2_S2_PHASE:
        return CM5_SIT_V2_S2_PERMISSION
    if phase == CM5_SIT_V3_PHASE:
        return CM5_SIT_V3_PERMISSION
    if phase == CM5_SIT_V3_S2_PHASE:
        return CM5_SIT_V3_S2_PERMISSION
    need(False, "UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm4exp.source_admission(head)
    p = Path(__file__).resolve()
    need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", "HEAD:research/cmul/cm5_sit.py"), "SOURCE_FILE_cm5_sit.py")


# ---------------------------------------------------------------------------
# Pure-NumPy Sit & Squat Reference Schedule, Obs, Actor, Contact, & Reward
# ---------------------------------------------------------------------------

def sit_alpha_np(step_t, crouch_active):
    """Smooth crouch envelope alpha in [0, 1] (0=stand, 1=lowered crouch/sit)."""
    if not bool(crouch_active):
        return 0.0
    t = float(step_t)
    if t < float(SIT_APP_START):
        return 0.0
    if t < float(SIT_HOLD_START):
        u = max(0.0, min(1.0, (t - float(SIT_APP_START)) / float(SIT_HOLD_START - SIT_APP_START)))
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if t < float(SIT_HOLD_END):
        return 1.0
    if t < float(SIT_STAND_END):
        u = max(0.0, min(1.0, (t - float(SIT_HOLD_END)) / float(SIT_STAND_END - SIT_HOLD_END)))
        return 0.5 * (1.0 + math.cos(math.pi * u))
    return 0.0


def sit_z_ref_np(step_t, crouch_active, *, v3=False):
    a = sit_alpha_np(step_t, crouch_active)
    z_low = SIT_V3_Z_LOW if v3 else SIT_Z_LOW
    return float(SIT_Z_STAND + a * (z_low - SIT_Z_STAND))


def sit_cue_np(step_t, crouch_active):
    if not bool(crouch_active):
        return np.zeros(3, dtype=np.float32)
    a = sit_alpha_np(step_t, True)
    in_hold = 1.0 if (SIT_HOLD_START <= step_t < SIT_HOLD_END) else 0.0
    in_act = 1.0 if (SIT_APP_START <= step_t < SIT_STAND_END) else 0.0
    return np.array([a, in_hold, in_act], dtype=np.float32)


def build_sit_actor_obs_np(
    obs_103, lp1_mean, lp1_std, contact_intent, crouch_active, obj_present, step_t,
    pelvis_pos, imu_mat_9, bench_x_front,
    qpos_root_xy, yaw, ref_xy, ref_yaw, *, v3=False,
):
    """Build 123D proprioception-only actor observation (103D LP1 + 20D sit cmd_skip)."""
    cfg = _sit_cfg(v3)
    norm_103 = (np.asarray(obs_103, dtype=np.float32) - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    R = np.asarray(imu_mat_9, dtype=np.float64).reshape(3, 3)
    pel = np.asarray(pelvis_pos, dtype=np.float64)
    op = bool(obj_present)
    ci = bool(contact_intent) and op
    ca = bool(crouch_active)
    in_hold = SIT_HOLD_START <= int(step_t) < SIT_HOLD_END

    c_bar = 1.0 if (ci and in_hold) else 0.0
    intent_f = 1.0 if ci else 0.0
    act_f = 1.0 if ca else 0.0
    alpha = sit_alpha_np(step_t, ca)
    z_ref = sit_z_ref_np(step_t, ca, v3=v3)
    z_err = float((z_ref - pel[2]) / 0.15)
    z_ref_n = float((z_ref - cfg["z_low"]) / (SIT_Z_STAND - cfg["z_low"]))
    x_bf = float(bench_x_front) if op else cfg["bench_x_front_nom"]
    bench_edge_w = np.array([x_bf, 0.0, cfg["bench_z_top"]], dtype=np.float64)
    b_rel = ((R.T @ (bench_edge_w - pel)) / 0.5).astype(np.float32) if ca else np.zeros(3, dtype=np.float32)
    bx_obs = float(np.clip((x_bf - cfg["bench_x_front_nom"]) / 0.05, -2.0, 2.0)) if op else 0.0
    cue = sit_cue_np(step_t, ca)

    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(step_t / float(HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)
    pel_xz = np.array([(float(pel[0]) - float(ref_xy[0])) / 0.1, (float(pel[2]) - SIT_Z_STAND) / 0.15], dtype=np.float32)

    cmd_20 = np.concatenate([
        np.array([c_bar, intent_f, act_f, alpha, z_ref_n, z_err], dtype=np.float32),
        b_rel, np.array([bx_obs], dtype=np.float32), cue, drift, clock, pel_xz,
    ])
    return np.concatenate([norm_103, cmd_20]).astype(np.float32)


def init_sit_params_np(seed=26022201, *, v2=False, v3=False):
    rng = np.random.default_rng(seed)

    def _lin(din, dout, scale):
        w = rng.normal(0.0, scale / math.sqrt(din), size=(din, dout)).astype(np.float32)
        return dict(w=w, b=np.zeros(dout, dtype=np.float32))

    pol = dict(
        layers={
            "0": _lin(SIT_ACTOR_OBS_DIM, SIT_HIDDEN_DIMS[0], math.sqrt(2.0)),
            "1": _lin(SIT_HIDDEN_DIMS[0] + SIT_CMD_DIM, SIT_HIDDEN_DIMS[1], math.sqrt(2.0)),
            "2": dict(w=np.zeros((SIT_HIDDEN_DIMS[1] + SIT_CMD_DIM, ACTION_DIM), dtype=np.float32), b=np.zeros(ACTION_DIM, dtype=np.float32)),
        },
        log_std=(SIT_V2_INIT_LOG_STD if (v2 or v3) else SIT_INIT_LOG_STD).astype(np.float32).copy(),
    )
    val = {
        "0": _lin(SIT_CRITIC_OBS_DIM, SIT_HIDDEN_DIMS[0], math.sqrt(2.0)),
        "1": _lin(SIT_HIDDEN_DIMS[0], SIT_HIDDEN_DIMS[1], math.sqrt(2.0)),
        "2": _lin(SIT_HIDDEN_DIMS[1], 1, 1.0),
    }
    return dict(policy=pol, value=val)


def sit_actor_with_hidden_np(policy_params, actor_obs_123):
    x = np.asarray(actor_obs_123, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), SIT_LOG_STD_MIN, SIT_LOG_STD_MAX)
    return mu, ls.astype(np.float32), h0, h1


def load_sit_checkpoint_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == "cm5_sit_cmd_skip", "CKPT_ARCH")
        shapes = (
            (SIT_ACTOR_OBS_DIM, SIT_HIDDEN_DIMS[0]),
            (SIT_HIDDEN_DIMS[0] + SIT_CMD_DIM, SIT_HIDDEN_DIMS[1]),
            (SIT_HIDDEN_DIMS[1] + SIT_CMD_DIM, ACTION_DIM),
        )
        layers = {}
        for i, (din, dout) in enumerate(shapes):
            w = np.asarray(z[f"w_{i}"], dtype=np.float32)
            b = np.asarray(z[f"b_{i}"], dtype=np.float32)
            need(w.shape == (din, dout) and b.shape == (dout,) and np.isfinite(w).all() and np.isfinite(b).all(), f"CKPT_L{i}")
            layers[str(i)] = dict(w=w, b=b)
        log_std = np.asarray(z["log_std"], dtype=np.float32)
        need(log_std.shape == (ACTION_DIM,) and np.isfinite(log_std).all(), "CKPT_LOG_STD")
    return dict(layers=layers, log_std=log_std), meta


def load_sit_init_policy(args, pin=CM5_SIT_V2_FINAL_PIN):
    p = getattr(args, "sit_init_policy", None)
    need(p is not None, "MISSING_SIT_INIT_POLICY")
    p = Path(p)
    need(p.is_file() and not p.is_symlink(), "SIT_INIT_POLICY_FILE")
    b_len = int(p.stat().st_size)
    sha_v = n.raw_sha(p)
    need(b_len == int(pin["bytes"]) and sha_v == pin["sha256"], "SIT_INIT_POLICY_PIN")
    pol, meta = load_sit_checkpoint_npz(p)
    need(meta.get("arch") == pin["arch"], "SIT_INIT_POLICY_ARCH")
    return pol, meta, dict(file=p.name, bytes=b_len, sha256=sha_v, arch=meta.get("arch"))


def mjx_bench_contacts(
    xp, geom, address, dim, dist, margin, efc_force,
    bench_gid, seat_gid, lt_gid, rt_gid, floor_gid, lf_gid, rf_gid,
    leg_l_gid=-1, leg_r_gid=-1,
):
    """Exact pyramidal condim=1/3 contact decoder for bench <-> {pelvis_seat, thighs} vs legs/unwanted/self/feet."""
    g0 = geom[:, 0]; g1 = geom[:, 1]
    active = (address >= 0) & (dist < margin) & (g0 >= 0) & (g1 >= 0)
    efc_len = efc_force.shape[0]
    idx = xp.maximum(address, 0)
    a0 = xp.minimum(idx, efc_len - 1); a1 = xp.minimum(idx + 1, efc_len - 1)
    a2 = xp.minimum(idx + 2, efc_len - 1); a3 = xp.minimum(idx + 3, efc_len - 1)
    f1 = xp.maximum(efc_force[a0], 0.0)
    f3 = xp.maximum(efc_force[a0], 0.0) + xp.maximum(efc_force[a1], 0.0) + xp.maximum(efc_force[a2], 0.0) + xp.maximum(efc_force[a3], 0.0)
    valid_dim = (dim == 1) | (dim == 3)
    normal_f = xp.where(active & (dim == 3), f3, xp.where(active & (dim == 1), f1, 0.0))
    ok = xp.all(xp.isfinite(efc_force)) & xp.all((~active) | valid_dim)

    is_bench = (g0 == bench_gid) | (g1 == bench_gid)
    is_leg = (g0 == leg_l_gid) | (g1 == leg_l_gid) | (g0 == leg_r_gid) | (g1 == leg_r_gid)
    is_seat_set = (
        (g0 == seat_gid) | (g1 == seat_gid)
        | (g0 == lt_gid) | (g1 == lt_gid)
        | (g0 == rt_gid) | (g1 == rt_gid)
    )
    is_floor = (g0 == floor_gid) | (g1 == floor_gid)
    is_lf = (g0 == lf_gid) | (g1 == lf_gid)
    is_rf = (g0 == rf_gid) | (g1 == rf_gid)

    m_intended = active & is_bench & is_seat_set
    m_unw = active & ((is_bench & (~is_seat_set)) | is_leg)
    m_self = active & (~is_bench) & (~is_leg) & (~is_floor)
    m_fl = active & is_floor & is_lf
    m_fr = active & is_floor & is_rf

    f_bench = xp.sum(xp.where(m_intended, normal_f, 0.0))
    f_unw = xp.sum(xp.where(m_unw, normal_f, 0.0))
    f_self = xp.sum(xp.where(m_self, normal_f, 0.0))
    f_fl = xp.sum(xp.where(m_fl, normal_f, 0.0))
    f_fr = xp.sum(xp.where(m_fr, normal_f, 0.0))
    sup = (f_fl > 1.0).astype(xp.int32) + (f_fr > 1.0).astype(xp.int32)
    return f_bench, f_unw, f_self, f_fl, f_fr, sup, ok


def make_sit_env_specs(n_envs=N_ENVS):
    """Balanced 6-mode §3.2 assignment returning (modes, contact_intent, crouch_active, obj_present)."""
    counts = [int(round(f * n_envs)) for f in SIT_MODE_FRACTIONS]
    counts[-1] = n_envs - sum(counts[:-1])
    modes = np.empty(n_envs, dtype=np.int32)
    ci = np.zeros(n_envs, dtype=np.int32)
    ca = np.ones(n_envs, dtype=np.int32)
    op = np.ones(n_envs, dtype=np.int32)
    pos = 0
    for m_id, cnt in enumerate(counts):
        sl = slice(pos, pos + cnt)
        modes[sl] = m_id
        if m_id in (SMODE_SIT_ON, SMODE_PERT_SIT_ON):
            ci[sl] = 1
        elif m_id == SMODE_NO_OBJECT:
            op[sl] = 0
        elif m_id == SMODE_STANCE:
            ca[sl] = 0
            op[sl] = 0
        pos += cnt
    return modes, ci, ca, op


def sit_step_reward_np(
    contact_intent, crouch_active, obj_present, step_t,
    pelvis_x, pelvis_z, bench_x_front, f_mean, f_max, n_ge50, dwell_cur,
    unwanted_max, self_max, foot_sup_min, foot_slip_rmse,
    root_z_min, tilt_max_deg, jnt_ex_max, fex_max, dy_l, dyaw, leg_tau_rms, delta_q, prev_delta_q,
    *, v2=False, v2_s2=False, v3=False, v3_s2=False, leg_q_rms=0.0, arm_q_rms=0.0, foot_drift_max=0.0,
):
    """Pure-NumPy CM5-B Sit & Squat reward (matching JAX step_single bit-for-bit)."""
    v3 = bool(v3 or v3_s2)
    cfg = _sit_cfg(v3)
    use_v2 = bool(v2 or v2_s2)
    ci = bool(contact_intent) and bool(obj_present)
    ca = bool(crouch_active)
    op = bool(obj_present)
    in_desc = SIT_APP_START <= step_t < SIT_HOLD_START
    in_hold = SIT_HOLD_START <= step_t < SIT_HOLD_END
    in_rise = SIT_HOLD_END <= step_t < SIT_STAND_END
    z_ref = sit_z_ref_np(step_t, ca, v3=v3)
    z_err = abs(float(pelvis_z) - z_ref)
    seat_x_back = float(pelvis_x) - cfg["seat_back_off"]
    clear_x = seat_x_back - float(bench_x_front)  # >0 = clear in front of bench; <0 = overlapping bench
    if v3_s2:
        z_eff = max(0.0, z_err - 0.015) if (ci and in_hold) else z_err
        qref_w = 3.0 if (ci and in_hold) else 8.0
        r_z = (
            5.0 * math.exp(-z_eff / 0.080)
            + 3.5 * (1.0 - float(np.clip(z_eff / 0.20, 0.0, 1.0)))
            + qref_w * math.exp(-float(leg_q_rms) / 0.38)
            + 2.0 * math.exp(-float(arm_q_rms) / 0.30)
            - (8.0 * float(np.clip((float(pelvis_z) - 0.615) / 0.145, 0.0, 1.1)) if (ca and in_hold) else 0.0)
        )
    elif v3:
        z_eff = max(0.0, z_err - 0.015) if (ci and in_hold) else z_err
        qref_w = 3.0 if (ci and in_hold) else 6.0
        r_z = (
            5.0 * math.exp(-z_eff / 0.085)
            + 3.0 * (1.0 - float(np.clip(z_eff / 0.20, 0.0, 1.0)))
            + qref_w * math.exp(-float(leg_q_rms) / 0.40)
            - (6.0 * float(np.clip((float(pelvis_z) - 0.655) / 0.095, 0.0, 1.0)) if (ca and in_hold) else 0.0)
        )
    elif use_v2:
        z_eff = max(0.0, z_err - 0.012) if (v2_s2 and ci and in_hold) else z_err
        qref_w = 2.5 if (v2_s2 and ci and in_hold) else 6.0
        r_z = (
            5.0 * math.exp(-z_eff / 0.075)
            + 3.0 * (1.0 - float(np.clip(z_eff / 0.15, 0.0, 1.0)))
            + qref_w * math.exp(-float(leg_q_rms) / 0.35)
            - (6.0 * float(np.clip((float(pelvis_z) - 0.695) / 0.060, 0.0, 1.0)) if (ca and in_hold) else 0.0)
        )
    else:
        r_z = 3.5 * math.exp(-z_err / 0.030) + 1.5 * (1.0 - float(np.clip(z_err / 0.15, 0.0, 1.0)))

    r_task = 0.0
    if not ca:
        r_task = 2.0 * math.exp(-z_err / 0.025) + 1.5 * math.exp(-(pelvis_x * pelvis_x + dy_l * dy_l) / (0.03 * 0.03)) - 0.2 * float(np.mean(np.square(delta_q)))
    elif not op:
        # NO_OBJECT_SQUAT: exact same vertical squat profile centered over midfoot
        if v3_s2:
            a = sit_alpha_np(step_t, True)
            sq_cx = SIT_V3_S2_SQUAT_CLEAR_X_M
            r_task = (
                r_z + 2.0 * math.exp(-((pelvis_x - a * sq_cx) / 0.045) ** 2)
                + (3.5 * float(np.clip((SIT_Z_STAND - float(pelvis_z)) / 0.170, 0.0, 1.05)) if in_hold else 0.0)
            )
        else:
            sq_cx = SIT_V3_SQUAT_CLEAR_X_M if v3 else (SIT_V2_SQUAT_CLEAR_X_M if use_v2 else SQUAT_CLEAR_X_M)
            r_task = r_z + 1.5 * math.exp(-((pelvis_x - sq_cx) / (0.045 if v3 else 0.04)) ** 2)
    elif ci:
        # SIT_ON: descend deeply onto bench, transfer body weight onto seat & thighs, then stand back up cleanly
        if v3_s2:
            a = sit_alpha_np(step_t, True)
            z_prog = math.sqrt(float(np.clip((0.750 - float(pelvis_z)) / 0.185, 0.0, 1.0)))
            x_gate = min(math.sqrt(max(0.0, a)), z_prog)
            x_sit_tgt = float(bench_x_front) - 0.070
            x_ref = x_gate * x_sit_tgt
            clean_c = (float(unwanted_max) < 1.0) and (float(self_max) < 1.0)
            deep_seated = (float(pelvis_x) <= (float(bench_x_front) - 0.045)) and (float(pelvis_z) <= SIT_V3_S2_DEEP_Z_MAX_M) and clean_c
            deep_f = 1.0 if deep_seated else 0.0
            high_slam_pen = (10.0 + 8.0 * float(np.clip(float(f_max) / 80.0, 0.0, 2.5))) if (float(pelvis_z) > 0.625 and float(f_max) >= 2.0) else 0.0
            if in_desc:
                r_task = (
                    r_z
                    + 2.5 * math.exp(-abs(pelvis_x - x_ref) / 0.050)
                    + 1.5 * (1.0 - float(np.clip(abs(pelvis_x - x_ref) / 0.18, 0.0, 1.0)))
                    - high_slam_pen
                )
            elif in_hold:
                all_ge50_deep = 1.0 if (n_ge50 >= 10 and deep_seated) else 0.0
                any_ge50_deep = 1.0 if (n_ge50 > 0 and deep_seated) else 0.0
                r_task = (
                    r_z
                    + 3.5 * math.exp(-abs(pelvis_x - x_ref) / 0.050)
                    + 2.0 * (1.0 - float(np.clip(abs(pelvis_x - x_ref) / 0.18, 0.0, 1.0)))
                    - 4.0 * float(np.clip((float(pelvis_x) - (float(bench_x_front) - 0.045)) / 0.080, 0.0, 1.0)) * z_prog
                    + 3.5 * float(np.clip(f_mean / 80.0, 0.0, 1.6)) * deep_f
                    + 4.0 * (float(n_ge50) / 10.0) * deep_f
                    + 4.5 * all_ge50_deep
                    + 3.5 * math.exp(-((f_mean - SIT_V3_TARGET_FORCE_N) / 75.0) ** 2) * any_ge50_deep
                    + 0.25 * float(min(int(dwell_cur), 40)) * all_ge50_deep
                    - 0.020 * float(leg_tau_rms) * any_ge50_deep
                    - high_slam_pen
                )
            elif in_rise:
                r_task = r_z + 2.0 * math.exp(-abs(pelvis_x - x_ref) / 0.050) - high_slam_pen
            else:
                pen = 6.0 * (1.0 if f_max >= 2.0 else 0.0) if (step_t < SIT_APP_START or step_t >= SIT_STAND_END) else 0.0
                r_task = r_z + 1.0 * math.exp(-(pelvis_x / 0.05) ** 2) - pen - high_slam_pen
        elif v3:
            x_sit_tgt = float(bench_x_front) - 0.070
            deep_seated = float(pelvis_x) <= (float(bench_x_front) - 0.040)
            deep_f = 1.0 if deep_seated else 0.0
            if in_desc:
                a = sit_alpha_np(step_t, True)
                x_ref = a * x_sit_tgt
                r_task = (
                    r_z
                    + 2.5 * math.exp(-abs(pelvis_x - x_ref) / 0.055)
                    + 1.5 * (1.0 - float(np.clip(abs(pelvis_x - x_ref) / 0.20, 0.0, 1.0)))
                    - 1.5 * max(0.0, f_max - 280.0) / 80.0
                )
            elif in_hold:
                all_ge50_deep = 1.0 if (n_ge50 >= 10 and deep_seated) else 0.0
                any_ge50_deep = 1.0 if (n_ge50 > 0 and deep_seated) else 0.0
                r_task = (
                    r_z
                    + 3.5 * math.exp(-abs(pelvis_x - x_sit_tgt) / 0.055)
                    + 2.0 * (1.0 - float(np.clip(abs(pelvis_x - x_sit_tgt) / 0.20, 0.0, 1.0)))
                    - 4.0 * float(np.clip((float(pelvis_x) - (float(bench_x_front) - 0.045)) / 0.080, 0.0, 1.0))
                    + 3.0 * float(np.clip(f_mean / 80.0, 0.0, 1.5)) * deep_f
                    + 4.0 * (float(n_ge50) / 10.0) * deep_f
                    + 4.5 * all_ge50_deep
                    + 3.5 * math.exp(-((f_mean - SIT_V3_TARGET_FORCE_N) / 75.0) ** 2) * any_ge50_deep
                    + 0.25 * float(min(int(dwell_cur), 40)) * all_ge50_deep
                    - 0.020 * float(leg_tau_rms) * any_ge50_deep
                    - 2.0 * max(0.0, f_max - 290.0) / 60.0
                )
            elif in_rise:
                a = sit_alpha_np(step_t, True)
                x_ref = a * x_sit_tgt
                r_task = r_z + 2.0 * math.exp(-abs(pelvis_x - x_ref) / 0.055)
            else:
                pen = 6.0 * (1.0 if f_max >= 2.0 else 0.0) if (step_t < SIT_APP_START or step_t >= SIT_STAND_END) else 0.0
                r_task = r_z + 1.0 * math.exp(-(pelvis_x / 0.05) ** 2) - pen
        else:
            x_sit_tgt = float(bench_x_front) + 0.020  # seat_x_back = bench_x_front - 0.055 (5.5 cm overlap on bench)
            if in_desc:
                a = sit_alpha_np(step_t, True)
                x_ref = a * x_sit_tgt
                r_task = r_z + 2.0 * math.exp(-abs(pelvis_x - x_ref) / 0.040) - 1.5 * max(0.0, f_max - 240.0) / 80.0
            elif in_hold:
                all_ge50 = 1.0 if n_ge50 >= 10 else 0.0
                any_ge50 = 1.0 if n_ge50 > 0 else 0.0
                if v2_s2:
                    r_task = (
                        r_z
                        + 1.5 * math.exp(-abs(pelvis_x - x_sit_tgt) / 0.045)
                        + 3.0 * float(np.clip(f_mean / 60.0, 0.0, 1.5))
                        + 4.0 * (float(n_ge50) / 10.0)
                        + 4.5 * all_ge50
                        + 3.5 * math.exp(-((f_mean - SIT_TARGET_FORCE_N) / 55.0) ** 2) * any_ge50
                        + 0.25 * float(min(int(dwell_cur), 40)) * all_ge50
                        - 0.025 * float(leg_tau_rms) * any_ge50
                        - 2.0 * max(0.0, f_max - 260.0) / 60.0
                    )
                else:
                    r_task = (
                        r_z
                        + 1.5 * math.exp(-abs(pelvis_x - x_sit_tgt) / 0.045)
                        + 2.0 * float(np.clip(f_mean / 60.0, 0.0, 1.2))
                        + 3.0 * (float(n_ge50) / 10.0)
                        + 3.5 * all_ge50
                        + 2.5 * math.exp(-((f_mean - SIT_TARGET_FORCE_N) / 60.0) ** 2) * any_ge50
                        + 0.18 * float(min(int(dwell_cur), 32)) * all_ge50
                        - 0.015 * float(leg_tau_rms) * any_ge50
                        - 2.0 * max(0.0, f_max - 260.0) / 60.0
                    )
            elif in_rise:
                a = sit_alpha_np(step_t, True)
                x_ref = a * x_sit_tgt
                r_task = r_z + 1.5 * math.exp(-abs(pelvis_x - x_ref) / 0.045)
            else:
                pen = 6.0 * (1.0 if f_max >= 2.0 else 0.0) if (step_t < SIT_APP_START or step_t >= SIT_STAND_END) else 0.0
                r_task = r_z + 1.0 * math.exp(-(pelvis_x / 0.05) ** 2) - pen
    else:
        # SQUAT_OFF: EXACT SAME crouch z_ref over midfoot with ZERO bench contact!
        if v3_s2:
            x_sq_tgt = max(SIT_V3_S2_SQUAT_CLEAR_X_M, float(bench_x_front) + 0.063)
            a = sit_alpha_np(step_t, True)
            x_ref = a * x_sq_tgt
            r_task = (
                r_z
                + 2.5 * math.exp(-abs(pelvis_x - x_ref) / 0.045)
                + 1.5 * float(np.clip((clear_x + 0.015) / 0.035, 0.0, 1.0))
                + (3.5 * float(np.clip((SIT_Z_STAND - float(pelvis_z)) / 0.170, 0.0, 1.05)) if in_hold else 0.0)
                - 8.0 * (1.0 if f_max >= 0.5 else 0.0)
                - 16.0 * (1.0 if f_max >= 2.0 else 0.0)
            )
        elif v3:
            x_sq_tgt = max(SIT_V3_SQUAT_CLEAR_X_M, float(bench_x_front) + 0.095)
            a = sit_alpha_np(step_t, True)
            x_ref = a * x_sq_tgt
            r_task = (
                r_z
                + 2.5 * math.exp(-abs(pelvis_x - x_ref) / 0.040)
                + 1.5 * float(np.clip(clear_x / 0.035, 0.0, 1.0))
                - 5.0 * (1.0 if f_max >= 0.5 else 0.0)
                - 10.0 * (1.0 if f_max >= 2.0 else 0.0)
            )
        else:
            x_sq_tgt = max(SIT_V2_SQUAT_CLEAR_X_M, float(bench_x_front) + 0.095) if use_v2 else max(SQUAT_CLEAR_X_M, float(bench_x_front) + 0.105)
            a = sit_alpha_np(step_t, True)
            x_ref = a * x_sq_tgt
            r_task = (
                r_z
                + 2.0 * math.exp(-abs(pelvis_x - x_ref) / 0.035)
                + 1.2 * float(np.clip(clear_x / 0.030, 0.0, 1.0))
                - 5.0 * (1.0 if f_max >= 0.5 else 0.0)
                - 10.0 * (1.0 if f_max >= 2.0 else 0.0)
            )

    if v3_s2:
        r_stab = (
            0.6 * math.exp(-(dy_l * dy_l) / (0.04 * 0.04))
            + 0.6 * math.exp(-((tilt_max_deg / 20.0) ** 2))
            + 0.2 * math.exp(-((dyaw / 0.12) ** 2))
            + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
            - 4.5 * float(foot_slip_rmse)
            - 10.0 * float(np.clip((float(foot_drift_max) - SIT_V3_S2_FOOT_DRIFT_FREE_M) / 0.065, 0.0, 1.6))
            - 1.0 * max(0.0, float(tilt_max_deg) - 18.0) / 10.0
            - 0.03 * float(np.sum(np.square(delta_q - prev_delta_q)))
            - 0.002 * float(np.sum(np.square(delta_q)))
        )
    elif v3:
        r_stab = (
            0.6 * math.exp(-(dy_l * dy_l) / (0.04 * 0.04))
            + 0.6 * math.exp(-((tilt_max_deg / 20.0) ** 2))
            + 0.2 * math.exp(-((dyaw / 0.12) ** 2))
            + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
            - 0.8 * float(foot_slip_rmse)
            - 1.0 * max(0.0, float(tilt_max_deg) - 18.0) / 10.0
            - 0.03 * float(np.sum(np.square(delta_q - prev_delta_q)))
            - 0.002 * float(np.sum(np.square(delta_q)))
        )
    elif use_v2:
        r_stab = (
            0.6 * math.exp(-(dy_l * dy_l) / (0.04 * 0.04))
            + 0.6 * math.exp(-((tilt_max_deg / 14.0) ** 2))
            + 0.2 * math.exp(-((dyaw / 0.12) ** 2))
            + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
            - 0.8 * float(foot_slip_rmse)
            - 1.2 * max(0.0, float(tilt_max_deg) - 12.0) / 8.0
            - 0.03 * float(np.sum(np.square(delta_q - prev_delta_q)))
            - 0.003 * float(np.sum(np.square(delta_q)))
        )
    else:
        r_stab = (
            1.0 * math.exp(-(dy_l * dy_l) / (0.04 * 0.04))
            + 0.8 * math.exp(-((tilt_max_deg / 12.0) ** 2))
            + 0.3 * math.exp(-((dyaw / 0.12) ** 2))
            + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
            - 1.5 * float(foot_slip_rmse)
            - 1.5 * max(0.0, float(tilt_max_deg) - 10.0) / 8.0
            - 0.03 * float(np.sum(np.square(delta_q - prev_delta_q)))
            - 0.004 * float(np.sum(np.square(delta_q)))
        )
    if v3_s2:
        f_pen = (
            4.0 * float(np.clip((float(f_max) - 255.0) / 45.0, 0.0, 1.0))
            + 12.0 * float(np.clip((float(f_max) - 300.0) / 30.0, 0.0, 1.0))
            + 18.0 * float(np.clip((float(f_max) - 330.0) / 30.0, 0.0, 1.5))
        )
        unw_pen = (12.0 + 18.0 * float(np.clip(float(unwanted_max) / 20.0, 0.0, 1.0))) if unwanted_max >= 1.0 else 0.0
        sf_pen = (14.0 + 14.0 * float(np.clip(float(self_max) / 10.0, 0.0, 1.5))) if self_max >= 1.0 else 0.0
        r_safe = (
            -unw_pen - sf_pen - f_pen
            - 12.0 * (1.0 if (root_z_min < cfg["guard"]["root_min"] or tilt_max_deg > 35.0) else 0.0)
            - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
            - 6.0 * (1.0 if fex_max > 0.05 else 0.0)
        )
    else:
        r_safe = (
            -8.0 * (1.0 if unwanted_max >= 1.0 else 0.0)
            - 8.0 * (1.0 if self_max >= 1.0 else 0.0)
            - 12.0 * (1.0 if (root_z_min < cfg["guard"]["root_min"] or tilt_max_deg > 35.0) else 0.0)
            - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
            - 6.0 * (1.0 if fex_max > 0.05 else 0.0)
        )
    return float(r_task + r_stab + r_safe)


def sit_cpu_eval_disposition(rows, *, phase=CM5_SIT_PHASE):
    by = {r["mode"]: r for r in rows}
    req = tuple(m[0] for m in SIT_CPU_EVAL_MODES)
    if not all(k in by for k in req):
        return "HOLD_CM5_SIT"
    if not all(by[k]["survived"] for k in req):
        return "HOLD_CM5_SIT"
    on = by["SIT_NOM_ON"]; off = by["SQUAT_NOM_OFF"]
    if phase in (CM5_SIT_V3_PHASE, CM5_SIT_V3_S2_PHASE):
        ok = (
            on["hold_dwell"] >= SIT_V3_GUARD["sit_dwell_min_controls"]
            and on["bench_force_hold_mean_N"] >= SIT_V3_GUARD["sit_force_mean_min_N"]
            and on["bench_force_peak_N"] <= SIT_V3_GUARD["bench_force_cap_N"]
            and on["pelvis_z_rmse_m"] <= SIT_V3_GUARD["sit_z_rmse_max_m"]
            and on.get("pelvis_x_hold_mean_m", 0.0) <= (BENCH_V3_X_FRONT_NOM - SIT_V3_GUARD["sit_pelvis_x_behind_edge_min_m"])
            and off["fp_controls"] == 0
            and off["bench_force_peak_N"] < 1.0
            and off["pelvis_z_drop_m"] >= SIT_V3_GUARD["squat_z_drop_min_m"]
            and off["pelvis_z_rmse_m"] <= SIT_V3_GUARD["squat_z_rmse_max_m"]
        )
        pass_lbl = "CM5_SIT_V3_S2_PASS_REVIEW" if phase == CM5_SIT_V3_S2_PHASE else "CM5_SIT_V3_PASS_REVIEW"
        return pass_lbl if ok else "HOLD_CM5_SIT"
    ok = (
        on["hold_dwell"] >= SIT_GUARD["sit_dwell_min_controls"]
        and on["bench_force_hold_mean_N"] >= SIT_GUARD["sit_force_mean_min_N"]
        and on["bench_force_peak_N"] <= SIT_GUARD["bench_force_cap_N"]
        and on["pelvis_z_rmse_m"] <= SIT_GUARD["sit_z_rmse_max_m"]
        and off["fp_controls"] == 0
        and off["bench_force_peak_N"] < 1.0
        and off["pelvis_z_drop_m"] >= SIT_GUARD["squat_z_drop_min_m"]
        and off["pelvis_z_rmse_m"] <= SIT_GUARD["squat_z_rmse_max_m"]
    )
    if phase == CM5_SIT_V2_S2_PHASE:
        pass_lbl = "CM5_SIT_V2_S2_PASS_REVIEW"
    elif phase == CM5_SIT_V2_PHASE:
        pass_lbl = "CM5_SIT_V2_PASS_REVIEW"
    else:
        pass_lbl = "CM5_SIT_PASS_REVIEW"
    return pass_lbl if ok else "HOLD_CM5_SIT"


# ---------------------------------------------------------------------------
# MuJoCo XML Builder (Pelvis Seat Pad + Mocap Bench, nq=36, nv=35, nu=29)
# ---------------------------------------------------------------------------

def build_cm5_sit_xml_blobs(args, plan, *, presence=True, v3=False):
    """Build cm5_sit_robot.xml & cm5_sit_scene.xml with pelvis seat pad & mocap bench."""
    cfg = _sit_cfg(v3)
    _, compiled, meshes, variants = n.cm_inputs(args, plan)
    vkey = "object" if presence else "no_object"
    rob = ET.fromstring(variants[vkey]["cm2_robot.xml"])
    scn = ET.fromstring(variants[vkey]["cm2_scene.xml"])

    for m_el in rob.findall(".//asset/mesh"):
        name = Path(m_el.get("file")).name
        need(name in meshes, "MESH_MAPPING")
        m_el.set("file", str(meshes[name]))

    wb = rob.find("worldbody")
    for g in list(wb.findall("geom")):
        if g.get("name") in ("cm2_part_A", "cm2_part_B"):
            wb.remove(g)
    contact = rob.find("contact")
    if contact is not None:
        for pr in list(contact.findall("pair")):
            if (pr.get("name") or "").startswith("cm2_pair_"):
                contact.remove(pr)

    # Zero-mass explicit pelvis seat pad inside <body name="pelvis"> (preserves LP1 inertia exactly!)
    pelvis_b = wb.find("body[@name='pelvis']")
    need(pelvis_b is not None, "MISSING_PELVIS_BODY")
    seat_attr = dict(
        name="pelvis_seat_collision", type="box", mass="0",
        pos=" ".join(f"{v:.6f}" for v in cfg["seat_pos"]),
        size=" ".join(f"{v:.6f}" for v in cfg["seat_half"]),
        contype="0", conaffinity="0",
        rgba=("0.25 0.52 0.85 0.0" if v3 else "0.25 0.52 0.85 0.35"),
    )
    if v3:
        seat_attr["group"] = "3"
    ET.SubElement(pelvis_b, "geom", seat_attr)

    if presence:
        bctr = cfg["bench_center"]
        bhlf = cfg["bench_half"]
        bpos = " ".join(f"{v:.6f}" for v in bctr)
        bsz = " ".join(f"{v:.6f}" for v in bhlf)
        bench_body = ET.SubElement(wb, "body", dict(name="cm5_bench_body", mocap="true", pos=bpos))
        ET.SubElement(bench_body, "geom", dict(
            name="cm5_bench", type="box", size=bsz, contype="0", conaffinity="0",
            rgba="0.62 0.44 0.28 0.96",
        ))
        # Bench legs reaching the floor cleanly; in v3 recessed & protected with explicit unwanted <contact><pair>
        leg_hz = (bctr[2] - bhlf[2]) * 0.5
        leg_x_loc = -0.020 if v3 else -0.080
        leg_w = 0.028 if v3 else 0.025
        for side_y in (-0.19, 0.19):
            ET.SubElement(bench_body, "geom", dict(
                name=f"cm5_bench_leg_{'L' if side_y > 0 else 'R'}", type="box",
                size=f"{leg_w:.3f} {leg_w:.3f} {leg_hz:.6f}",
                pos=f"{leg_x_loc:.3f} {side_y:.3f} {-(bhlf[2] + leg_hz):.6f}",
                contype="0", conaffinity="0", rgba="0.25 0.27 0.30 1",
            ))
        if contact is None:
            contact = ET.SubElement(rob, "contact")
        fric = f"{BENCH_FRICTION_MU:.2f} {BENCH_FRICTION_MU:.2f} .005 .0001 .0001"
        p_idx = 0
        for gname in SIT_INTENDED_GEOMS:
            ET.SubElement(contact, "pair", dict(
                name=f"cm5_sit_pair_{p_idx}", geom1="cm5_bench", geom2=gname,
                condim="3", friction=fric, solref=BENCH_SOLREF, margin="0", gap="0",
            ))
            p_idx += 1
        for gname in SIT_UNWANTED_GEOMS:
            ET.SubElement(contact, "pair", dict(
                name=f"cm5_sit_pair_{p_idx}", geom1="cm5_bench", geom2=gname,
                condim="3", friction=fric, margin="0", gap="0",
            ))
            p_idx += 1
        if v3:
            for leg_name in ("cm5_bench_leg_L", "cm5_bench_leg_R"):
                for gname in SIT_V3_LEG_UNWANTED_GEOMS:
                    ET.SubElement(contact, "pair", dict(
                        name=f"cm5_sit_pair_{p_idx}", geom1=leg_name, geom2=gname,
                        condim="3", friction=fric, margin="0", gap="0",
                    ))
                    p_idx += 1

    for inc in scn.findall("include"):
        if inc.get("file") == "cm2_robot.xml":
            inc.set("file", "cm5_sit_robot.xml")
    return ET.tostring(rob, encoding="utf-8"), ET.tostring(scn, encoding="utf-8"), compiled


def _dry_compile_sit_xml(args, plan, *, v3=False):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "PLAN_MUJOCO_VERSION")
    out = {}
    with tempfile.TemporaryDirectory(prefix="cm5_sit_xml_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("bench" if presence else "no_bench")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_cm5_sit_xml_blobs(args, plan, presence=presence, v3=v3)
            (sub / "cm5_sit_robot.xml").write_bytes(rob_b)
            (sub / "cm5_sit_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "cm5_sit_scene.xml"))
            need(int(m.nq) == 36 and int(m.nv) == 35 and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pelvis_seat_collision") >= 0, "PLAN_SEAT_GEOM")
            if presence:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cm5_bench_body")
                need(bid >= 0 and int(m.body_mocapid[bid]) == 0, "PLAN_MOCAP_ID")
                if v3:
                    need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_L") >= 0, "PLAN_LEG_L")
                    need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_R") >= 0, "PLAN_LEG_R")
            out["bench" if presence else "no_bench"] = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nmocap=int(m.nmocap))
    return out


# ---------------------------------------------------------------------------
# Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Evaluation
# ---------------------------------------------------------------------------

def sit_cpu_contacts(mj, model, data, bench_gid, seat_gids, feet, floor_gid, *, leg_gids=()):
    f_bench = f_unw = f_self = f_fl = f_fr = 0.0
    foot_seen = set()
    has_seat_bench = False
    w = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if bench_gid >= 0 and (g1 == bench_gid or g2 == bench_gid):
            other = g2 if g1 == bench_gid else g1
            if other in seat_gids:
                has_seat_bench = True
        mj.mj_contactForce(model, data, i, w)
        fn = float(max(0.0, w[0]))
        if fn <= 0.0:
            continue
        if bench_gid >= 0 and (g1 == bench_gid or g2 == bench_gid):
            other = g2 if g1 == bench_gid else g1
            if other in seat_gids:
                f_bench += fn
            else:
                f_unw += fn
        elif leg_gids and (g1 in leg_gids or g2 in leg_gids):
            f_unw += fn
        elif g1 == floor_gid or g2 == floor_gid:
            other = g2 if g1 == floor_gid else g1
            if other == feet[0]:
                f_fl += fn
                if fn > 1.0: foot_seen.add(other)
            elif other == feet[1]:
                f_fr += fn
                if fn > 1.0: foot_seen.add(other)
        else:
            f_self += fn
    return f_bench, f_unw, len(foot_seen), f_self, f_fl, f_fr, has_seat_bench


def compile_sit_cpu_eval(args, plan, ep, *, presence=True, v3=False):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_EVAL_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_sit_xml_blobs(args, plan, presence=presence, v3=v3)
    (ep / "cm5_sit_robot.xml").write_bytes(rob_b)
    (ep / "cm5_sit_scene.xml").write_bytes(scn_b)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm5_sit_scene.xml"))
    model.opt.iterations = 50
    model.opt.ls_iterations = 20
    ids = dict(
        bench=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench") if presence else -1,
        bench_mocap=int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cm5_bench_body")]) if presence else -1,
        leg_l=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_L") if (presence and v3) else -1,
        leg_r=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_R") if (presence and v3) else -1,
        seat=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pelvis_seat_collision"),
        left_thigh=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_thigh"),
        right_thigh=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_thigh"),
        left_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
    )
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_sit_cpu_eval_episode(args, plan, ep, lp1_mat, sit_policy, mode_spec, *, collect_probe=False, v3=False):
    cfg = _sit_cfg(v3)
    guard = cfg["guard"]
    mode_name, presence, contact_intent, crouch_active, bench_dx = mode_spec
    mj, model, ids, lim, eff = compile_sit_cpu_eval(args, plan, ep, presence=presence, v3=v3)
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    if presence:
        data.mocap_pos[ids["bench_mocap"]] = cfg["bench_center"] + np.array([bench_dx, 0.0, 0.0])
        data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    bench_x_front = cfg["bench_x_front_nom"] + float(bench_dx)
    lp1_mean = lp1_mat["norm"]["mean"]["state"]; lp1_std = lp1_mat["norm"]["std"]["state"]
    default = lp1_mat["default"]
    seat_gids = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
    leg_gids = ({ids["leg_l"], ids["leg_r"]} if (presence and v3) else ())
    foot_ids = (ids["left_foot"], ids["right_foot"])
    vel6 = np.zeros(6)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0; end_reason = "HORIZON"
    obs_l, h0_l, h1_l, ref_l, gt_l = [], [], [], [], []
    dw_cur = dw_max = fp_ctrls = 0
    bench_peak = unw_peak = self_peak = tilt_peak = 0.0
    rz_min = 10.0; slip_sq_sum = 0.0; slip_n = 0
    impulse_Ns = 0.0; hold_f_means = []; hold_floor_loads = []; hold_leg_taus = []; hold_pel_xs = []; z_errs = []
    ctrl_done = 0

    for k in range(HORIZON):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, default, phase_vec, history, command=None)
        base_raw = lp1_mat["act"](obs_103)
        pelvis_pos = data.qpos[:3].copy()
        yaw = n.cm_yaw(data.qpos[3:7])

        actor_obs = build_sit_actor_obs_np(
            obs_103, lp1_mean, lp1_std, contact_intent, crouch_active, presence, k,
            pelvis_pos, sens["imu_matrix"], bench_x_front,
            data.qpos[:2], yaw, ref_xy, ref_yaw, v3=v3,
        )
        mu, _, h0, h1 = sit_actor_with_hidden_np(sit_policy, actor_obs)
        target, effective, delta_q = cm3.cm3_apply_action_np(
            base_raw, mu, default, lim, res_cap=cfg["res_cap"], prev_dq=prev_dq, ema_beta=SIT_RES_EMA_BETA
        )
        prev_dq = delta_q.copy()

        sub_fb, sub_fl, sub_tau = [], [], []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fb, unw, sup, sf, f_fl, f_fr, _ = sit_cpu_contacts(
                mj, model, data, ids["bench"], seat_gids, foot_ids, ids["floor"], leg_gids=leg_gids
            )
            tilt = n.tilt_deg(data.qpos[3:7])
            rz = float(data.qpos[2])
            jex = float(max(0.0, float(np.max(lim[:, 0] - data.qpos[7:36])), float(np.max(data.qpos[7:36] - lim[:, 1]))))
            fex = float(max(0.0, float(np.max(np.abs(data.qfrc_actuator[6:35]) - eff))))
            reason = None
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                reason = "NONFINITE"
            elif rz < guard["root_min"]:
                reason = "ROOT_HEIGHT_MIN"
            elif tilt > guard["tilt_max"]:
                reason = "TILT_MAX"
            elif jex > guard["joint_excess"]:
                reason = "JOINT_LIMIT"
            elif fex > guard["force_excess"]:
                reason = "TORQUE_LIMIT"
            unst = 0 if (sup > 0 or fb > 20.0) else unst + 1
            if fb > guard["bench_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            if unw > guard["unwanted_force_cap_N"] or sf > guard["self_force_cap_N"] or ((not contact_intent) and fb > 2.0):
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= guard["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                if sup > 0:
                    slip_sq_sum += float(np.sum(vel6[3:5] ** 2))
                    slip_n += 1
            sub_fb.append(fb); sub_fl.append(f_fl + f_fr)
            sub_tau.append(float(np.sqrt(np.mean(np.square(data.qfrc_actuator[6 + np.asarray(LEG_LOAD_JOINT_IDXS)])))))
            bench_peak = max(bench_peak, fb); unw_peak = max(unw_peak, unw)
            self_peak = max(self_peak, sf); tilt_peak = max(tilt_peak, tilt)
            rz_min = min(rz_min, rz)
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        fb_mean = float(np.mean(sub_fb)) if sub_fb else 0.0
        n_ge50 = sum(1 for v in sub_fb if v >= guard["sit_force_thresh_N"])
        in_hold = SIT_HOLD_START <= k < SIT_HOLD_END
        z_ref = sit_z_ref_np(k, crouch_active, v3=v3)

        if collect_probe:
            obs_l.append(actor_obs); h0_l.append(h0); h1_l.append(h1)
            ref_l.append(1 if (contact_intent and in_hold) else 0)
            gt_l.append(1 if fb_mean >= 10.0 else 0)

        if in_hold:
            z_errs.append(float(data.qpos[2]) - z_ref)
            hold_f_means.append(fb_mean)
            hold_floor_loads.append(float(np.mean(sub_fl)) if sub_fl else 0.0)
            hold_leg_taus.append(float(np.mean(sub_tau)) if sub_tau else 0.0)
            hold_pel_xs.append(float(data.qpos[0]))
            impulse_Ns += float(np.sum(sub_fb)) * 0.002
            deep_ok = (float(data.qpos[0]) <= (bench_x_front - guard["sit_pelvis_x_behind_edge_min_m"])) if v3 else True
            dw_cur = dw_cur + 1 if (n_ge50 == 10 and deep_ok) else 0
            dw_max = max(dw_max, dw_cur)

        if (not contact_intent) and any(v >= 2.0 for v in sub_fb):
            fp_ctrls += 1

        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    summary = dict(
        mode=mode_name,
        presence=bool(presence),
        contact_intent=bool(contact_intent),
        crouch_active=bool(crouch_active),
        bench_dx_m=float(bench_dx),
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=ctrl_done,
        hold_dwell=int(dw_max),
        bench_force_hold_mean_N=float(np.mean(hold_f_means)) if hold_f_means else 0.0,
        bench_force_peak_N=float(bench_peak),
        floor_load_hold_mean_N=float(np.mean(hold_floor_loads)) if hold_floor_loads else 0.0,
        leg_torque_hold_rms_Nm=float(np.mean(hold_leg_taus)) if hold_leg_taus else 0.0,
        pelvis_x_hold_mean_m=float(np.mean(hold_pel_xs)) if hold_pel_xs else 0.0,
        contact_impulse_Ns=float(impulse_Ns),
        pelvis_z_min_m=float(rz_min),
        pelvis_z_drop_m=float(SIT_Z_STAND - rz_min),
        pelvis_z_rmse_m=float(math.sqrt(float(np.mean(np.square(z_errs))))) if z_errs else 0.0,
        fp_controls=int(fp_ctrls),
        unwanted_peak=float(unw_peak),
        self_force_peak=float(self_peak),
        root_tilt_max=float(tilt_peak),
        foot_slip_rmse=float(math.sqrt(slip_sq_sum / max(1, slip_n))),
    )
    pdata = None
    if collect_probe:
        pdata = dict(
            mode=mode_name,
            obs_123=np.asarray(obs_l, dtype=np.float32),
            h0_192=np.asarray(h0_l, dtype=np.float32),
            h1_96=np.asarray(h1_l, dtype=np.float32),
            ref=np.asarray(ref_l, dtype=np.int32),
            gt=np.asarray(gt_l, dtype=np.int32),
        )
    return summary, pdata


def run_sit_linear_probe(probe_eps):
    """§4.6 Table 4 Linear Probe on Sit & Squat CPU evaluation trajectories."""
    active_eps = [e for e in probe_eps if e["mode"] != "SIT_STANCE"]
    buckets = {}
    for ep in active_eps:
        buckets.setdefault(int(np.any(ep["gt"] > 0)), []).append(ep)
    tr, te = [], []
    for k in sorted(buckets.keys()):
        for j, ep in enumerate(buckets[k]):
            (tr if j % 2 == 0 else te).append(ep)
    if not tr or not te:
        return {}
    _cat = lambda eps, k: np.concatenate([e[k] for e in eps], axis=0)
    ytr, yte = _cat(tr, "gt"), _cat(te, "gt")
    ref_te = _cat(te, "ref")
    return dict(
        chance_pos_pct=float(100.0 * np.mean(yte)),
        ref_label=cm4exp.binary_f1_np(yte, ref_te),
        obs_proprio_103=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_123")[:, :103], ytr, _cat(te, "obs_123")[:, :103], yte),
        obs_123=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_123"), ytr, _cat(te, "obs_123"), yte),
        layer2_96=cm4exp.fit_eval_linear_probe_np(_cat(tr, "h1_96"), ytr, _cat(te, "h1_96"), yte),
        n_train=int(len(ytr)),
        n_test=int(len(yte)),
    )


# ---------------------------------------------------------------------------
# MJX Model Compilation, Live Solver Parity Gate, & JAX PPO Engine
# ---------------------------------------------------------------------------

def _compile_mjx_sit_model(args, plan, work_dir, *, v3=False):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_sit_xml_blobs(args, plan, presence=True, v3=v3)
    (work_dir / "cm5_sit_robot.xml").write_bytes(rob_b)
    (work_dir / "cm5_sit_scene.xml").write_bytes(scn_b)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm5_sit_scene.xml"))
    mj_model.opt.iterations = 8
    mj_model.opt.ls_iterations = 8
    mjx_model = mjx.put_model(mj_model)
    s_lin = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "local_linvel_pelvis")
    s_gyr = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro_pelvis")
    s_lf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_global_linvel")
    s_rf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_global_linvel")
    ids = dict(
        bench=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench"),
        bench_mocap=int(mj_model.body_mocapid[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cm5_bench_body")]),
        leg_l=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_L") if v3 else -1,
        leg_r=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_R") if v3 else -1,
        seat=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "pelvis_seat_collision"),
        left_thigh=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_thigh"),
        right_thigh=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_thigh"),
        left_foot=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
        linvel_adr=int(mj_model.sensor_adr[s_lin]),
        gyro_adr=int(mj_model.sensor_adr[s_gyr]),
        lf_vel_adr=int(mj_model.sensor_adr[s_lf]),
        rf_vel_adr=int(mj_model.sensor_adr[s_rf]),
    )
    return mujoco, mjx, mj_model, mjx_model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def _make_jax_sit_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, *, v2=False, v2_s2=False, v3=False, v3_s2=False):
    v3 = bool(v3 or v3_s2)
    cfg = _sit_cfg(v3)
    guard = cfg["guard"]
    use_v2 = bool(v2 or v2_s2)
    z_low_f = float(cfg["z_low"])
    bx_front_nom = float(cfg["bench_x_front_nom"])
    bench_z_top = float(cfg["bench_z_top"])
    seat_bot_off = float(cfg["seat_bot_off"])
    seat_back_off = float(cfg["seat_back_off"])
    leg_l_gid = int(ids.get("leg_l", -1))
    leg_r_gid = int(ids.get("leg_r", -1))
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((35,), dtype=jp.float32)
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(cfg["res_cap"], dtype=jp.float32)
    leg_idx = jp.asarray([6 + i for i in LEG_LOAD_JOINT_IDXS], dtype=jp.int32)
    leg_qpos_idx = jp.asarray([7 + i for i in LEG_LOAD_JOINT_IDXS], dtype=jp.int32)
    q0_leg = qpos0[leg_qpos_idx]
    qref_dq_sit = jp.asarray(SIT_V3_S2_QREF_DQ_SIT if v3_s2 else (SIT_V3_QREF_DQ_SIT if v3 else SIT_V2_QREF_DQ), dtype=jp.float32)
    qref_dq_sq = jp.asarray(SIT_V3_S2_QREF_DQ_SQUAT if v3_s2 else (SIT_V3_QREF_DQ_SQUAT if v3 else SIT_V2_QREF_DQ), dtype=jp.float32)
    arm_qpos_idx = jp.asarray([7 + i for i in SIT_V3_S2_ARM_JOINT_IDXS], dtype=jp.int32)
    q0_arm = qpos0[arm_qpos_idx]
    qref_dq_arm = jp.asarray(SIT_V3_S2_QREF_DQ_ARM, dtype=jp.float32)
    ref_xy = qpos0[:2]
    ref_yaw = jp.float32(n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
    bench_nom = jp.asarray(cfg["bench_center"], dtype=jp.float32)
    base_data = mjx.make_data(mj_model)
    base_data = mjx.forward(mjx_model, base_data.replace(
        qpos=qpos0, qvel=qvel0, ctrl=default_pose,
        mocap_pos=bench_nom.reshape(1, 3),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    ))
    lf_xy0 = base_data.geom_xpos[ids["left_foot"]][:2]
    rf_xy0 = base_data.geom_xpos[ids["right_foot"]][:2]

    def lp1_forward(obs_103):
        z = (obs_103 - lp1_mean) / lp1_std
        for idx_l, (w, b) in enumerate(lp1_layers):
            z = z @ w + b
            if idx_l < len(lp1_layers) - 1:
                z = jax.nn.silu(z)
        return jax.lax.stop_gradient(jp.tanh(z[:ACTION_DIM]))

    def actor_dist(pol, a_obs):
        ly = pol["layers"]; cmd = a_obs[..., 103:]
        h0 = jp.tanh(a_obs @ ly["0"]["w"] + ly["0"]["b"])
        h1 = jp.tanh(jp.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
        mu = jp.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
        ls = jp.clip(pol["log_std"], SIT_LOG_STD_MIN, SIT_LOG_STD_MAX)
        return mu, jp.broadcast_to(ls, mu.shape)

    def critic_val(val_p, c_obs):
        z = c_obs
        for i in range(3):
            z = z @ val_p[str(i)]["w"] + val_p[str(i)]["b"]
            if i < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def _alpha_jax(step_t, ca_b):
        t = step_t.astype(jp.float32)
        u_dn = jp.clip((t - float(SIT_APP_START)) / float(SIT_HOLD_START - SIT_APP_START), 0.0, 1.0)
        a_dn = 0.5 * (1.0 - jp.cos(math.pi * u_dn))
        u_up = jp.clip((t - float(SIT_HOLD_END)) / float(SIT_STAND_END - SIT_HOLD_END), 0.0, 1.0)
        a_up = 0.5 * (1.0 + jp.cos(math.pi * u_up))
        v = jp.where(t < float(SIT_APP_START), 0.0, jp.where(t < float(SIT_HOLD_START), a_dn, jp.where(t < float(SIT_HOLD_END), 1.0, jp.where(t < float(SIT_STAND_END), a_up, 0.0))))
        return jp.where(ca_b, v, jp.float32(0.0))

    def _build_obs(d, ci, ca, op, bx_front, step_t, ph, hist, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:36] - default_pose, d.qvel[6:35], hist, jp.cos(ph), jp.sin(ph),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        op_b = op > 0; ci_b = (ci > 0) & op_b; ca_b = ca > 0
        in_hold = (step_t >= SIT_HOLD_START) & (step_t < SIT_HOLD_END)
        c_bar = (ci_b & in_hold).astype(jp.float32)
        alpha = _alpha_jax(step_t, ca_b)
        z_ref = jp.float32(SIT_Z_STAND) + alpha * jp.float32(z_low_f - SIT_Z_STAND)
        pel = d.qpos[:3]
        z_ref_n = (z_ref - jp.float32(z_low_f)) / jp.float32(SIT_Z_STAND - z_low_f)
        z_err = (z_ref - pel[2]) / 0.15
        x_bf = jp.where(op_b, bx_front, jp.float32(bx_front_nom))
        b_edge = jp.stack([x_bf, jp.float32(0.0), jp.float32(bench_z_top)])
        b_rel = jp.where(ca_b, (R.T @ (b_edge - pel)) / 0.5, jp.zeros(3, dtype=jp.float32))
        bx_obs = jp.where(op_b, jp.clip((x_bf - bx_front_nom) / 0.05, -2.0, 2.0), jp.float32(0.0))
        cue = jp.where(ca_b, jp.stack([alpha, in_hold.astype(jp.float32), ((step_t >= SIT_APP_START) & (step_t < SIT_STAND_END)).astype(jp.float32)]), jp.zeros(3, dtype=jp.float32))
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        drift = jp.stack([(cy * dx_w + sy * dy_w) / 0.1, (-sy * dx_w + cy * dy_w) / 0.1, jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw)) / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        pel_xz = jp.stack([(pel[0] - ref_xy[0]) / 0.1, (pel[2] - jp.float32(SIT_Z_STAND)) / 0.15])
        a_obs = jp.concatenate([
            norm_103, jp.stack([c_bar, ci_b.astype(jp.float32), ca_b.astype(jp.float32), alpha, z_ref_n, z_err]),
            b_rel, jp.stack([bx_obs]), cue, drift, clock, pel_xz,
        ])
        if cached_c is None:
            fb, unw, sf, fl, fr, _, _ = mjx_bench_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["bench"], ids["seat"], ids["left_thigh"], ids["right_thigh"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
                leg_l_gid=leg_l_gid, leg_r_gid=leg_r_gid,
            )
        else:
            fb, unw, sf, fl, fr = cached_c
        seat_gz = jp.clip(((pel[2] - jp.float32(seat_bot_off)) - jp.float32(bench_z_top)) / 0.1, -1.0, 3.0)
        seat_gx = jp.clip(((pel[0] - jp.float32(seat_back_off)) - x_bf) / 0.1, -2.0, 3.0)
        tau_rms = jp.sqrt(jp.mean(d.qfrc_actuator[leg_idx] ** 2) + 1e-8)
        priv = jp.stack([fb / 100.0, unw / 10.0, sf / 10.0, seat_gz, seat_gx, fl / 300.0, fr / 300.0, tau_rms / 50.0])
        return obs_103, a_obs, jp.concatenate([a_obs, priv])

    def reset_single(key, mode_id, ci, ca, op):
        pert_x = jax.random.uniform(key, (), minval=SIT_PERTURB_X_RANGE[0], maxval=SIT_PERTURB_X_RANGE[1])
        is_pert = (mode_id == SMODE_PERT_SIT_ON) | (mode_id == SMODE_PERT_SQUAT_OFF)
        dx = jp.where(op == 0, jp.float32(BENCH_NO_OBJECT_X), jp.where(is_pert, pert_x, jp.float32(0.0)))
        bpos = (bench_nom + jp.array([dx, 0.0, 0.0], dtype=jp.float32)).reshape(1, 3)
        bx_front = jp.float32(bx_front_nom) + jp.where(op == 0, jp.float32(0.0), jp.where(is_pert, pert_x, jp.float32(0.0)))
        d = mjx.forward(mjx_model, base_data.replace(mocap_pos=bpos))
        ph = jp.array([0.0, math.pi], dtype=jp.float32)
        hist = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        obs103, a_obs, c_obs = _build_obs(d, ci, ca, op, bx_front, jp.int32(0), ph, hist)
        return dict(
            data=d, mode_id=mode_id, ci=ci, ca=ca, op=op, bx_front=bx_front,
            step_t=jp.int32(0), phase=ph, history=hist, prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            dw_cur=jp.int32(0), dw_max=jp.int32(0), pel_z_min=jp.float32(SIT_Z_STAND),
            pel_x_hold_sum=jp.float32(0.0),
            obs_103=obs103, actor_obs=a_obs, critic_obs=c_obs,
        )

    def step_single(env_st, z_act):
        base_raw = lp1_forward(env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_act)
        delta_q = SIT_RES_EMA_BETA * dq_raw + (1.0 - SIT_RES_EMA_BETA) * env_st["prev_dq"]
        target = jp.clip(default_pose + jp.float32(0.5) * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(0.5)
        step_t = env_st["step_t"]
        d0 = env_st["data"].replace(ctrl=target)

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur)
            fb, unw, sf, fl, fr, sup, ok = mjx_bench_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim,
                d_nxt.contact.dist, d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["bench"], ids["seat"], ids["left_thigh"], ids["right_thigh"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
                leg_l_gid=leg_l_gid, leg_r_gid=leg_r_gid,
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:36]), jp.max(d_nxt.qpos[7:36] - lim_hi)))
            fex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            tau_rms = jp.sqrt(jp.mean(d_nxt.qfrc_actuator[leg_idx] ** 2) + 1e-8)
            fin = ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (fb, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jex, fex, tau_rms, fin)

        d_post, sub = jax.lax.scan(substep, d0, None, length=10)
        fb_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, tau_s, fin_s = sub
        f_mean = jp.mean(fb_s); f_max = jp.max(fb_s)
        n_ge50 = jp.sum((fb_s >= jp.float32(guard["sit_force_thresh_N"])).astype(jp.int32))
        unw_max = jp.max(unw_s); sf_max = jp.max(sf_s); sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s); fex_max = jp.max(fex_s)
        leg_tau_rms = jp.mean(tau_s); all_fin = jp.all(fin_s)

        op_b = env_st["op"] > 0; ci_b = (env_st["ci"] > 0) & op_b; ca_b = env_st["ca"] > 0
        bx_front = env_st["bx_front"]
        in_desc = (step_t >= SIT_APP_START) & (step_t < SIT_HOLD_START)
        in_hold = (step_t >= SIT_HOLD_START) & (step_t < SIT_HOLD_END)
        in_rise = (step_t >= SIT_HOLD_END) & (step_t < SIT_STAND_END)
        alpha = _alpha_jax(step_t, ca_b)
        z_ref = jp.float32(SIT_Z_STAND) + alpha * jp.float32(z_low_f - SIT_Z_STAND)
        pel_x = d_post.qpos[0]; pel_z = d_post.qpos[2]
        z_err = jp.abs(pel_z - z_ref)
        clear_x = (pel_x - jp.float32(seat_back_off)) - bx_front
        if v3_s2:
            clean_c = (unw_max < 1.0) & (sf_max < 1.0)
            deep_seated = (pel_x <= (bx_front - jp.float32(0.045))) & (pel_z <= jp.float32(SIT_V3_S2_DEEP_Z_MAX_M)) & clean_c
            deep_dw_ok = (
                (pel_x <= (bx_front - jp.float32(SIT_V3_GUARD["sit_pelvis_x_behind_edge_min_m"])))
                & (pel_z <= jp.float32(SIT_V3_S2_DEEP_Z_MAX_M))
                & (unw_max < jp.float32(guard["unwanted_force_cap_N"]))
                & (sf_max < jp.float32(guard["self_force_cap_N"]))
            )
        else:
            deep_seated = pel_x <= (bx_front - jp.float32(0.040))
            deep_dw_ok = (pel_x <= (bx_front - jp.float32(SIT_V3_GUARD["sit_pelvis_x_behind_edge_min_m"]))) if v3 else jp.bool_(True)

        dw_cur = jp.where(in_hold & (n_ge50 >= 10) & deep_dw_ok, env_st["dw_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_cur"]))
        dw_max = jp.maximum(env_st["dw_max"], dw_cur)
        pel_z_min = jp.minimum(env_st["pel_z_min"], rz_min)
        pel_x_hold_sum = env_st["pel_x_hold_sum"] + jp.where(in_hold, pel_x, jp.float32(0.0))
        pel_x_hold_mean = pel_x_hold_sum / jp.float32(max(1, SIT_HOLD_END - SIT_HOLD_START))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))

        if v3_s2:
            qref_sel = jp.where(ci_b, qref_dq_sit, qref_dq_sq)
            leg_q_rms = jp.sqrt(jp.mean((d_post.qpos[leg_qpos_idx] - (q0_leg + alpha * qref_sel)) ** 2) + 1e-12)
            arm_q_rms = jp.sqrt(jp.mean((d_post.qpos[arm_qpos_idx] - (q0_arm + alpha * qref_dq_arm)) ** 2) + 1e-12)
            sit_hold_m = ci_b & in_hold
            z_eff = jp.where(sit_hold_m, jp.maximum(0.0, z_err - 0.015), z_err)
            qref_w = jp.where(sit_hold_m, jp.float32(3.0), jp.float32(8.0))
            r_z = (
                5.0 * jp.exp(-z_eff / 0.080)
                + 3.5 * (1.0 - jp.clip(z_eff / 0.20, 0.0, 1.0))
                + qref_w * jp.exp(-leg_q_rms / 0.38)
                + 2.0 * jp.exp(-arm_q_rms / 0.30)
                - 8.0 * jp.clip((pel_z - 0.615) / 0.145, 0.0, 1.1) * (ca_b & in_hold).astype(jp.float32)
            )
        elif v3:
            qref_sel = jp.where(ci_b, qref_dq_sit, qref_dq_sq)
            leg_q_rms = jp.sqrt(jp.mean((d_post.qpos[leg_qpos_idx] - (q0_leg + alpha * qref_sel)) ** 2) + 1e-12)
            sit_hold_m = ci_b & in_hold
            z_eff = jp.where(sit_hold_m, jp.maximum(0.0, z_err - 0.015), z_err)
            qref_w = jp.where(sit_hold_m, jp.float32(3.0), jp.float32(6.0))
            r_z = (
                5.0 * jp.exp(-z_eff / 0.085)
                + 3.0 * (1.0 - jp.clip(z_eff / 0.20, 0.0, 1.0))
                + qref_w * jp.exp(-leg_q_rms / 0.40)
                - 6.0 * jp.clip((pel_z - 0.655) / 0.095, 0.0, 1.0) * (ca_b & in_hold).astype(jp.float32)
            )
        elif use_v2:
            leg_q_rms = jp.sqrt(jp.mean((d_post.qpos[leg_qpos_idx] - (q0_leg + alpha * qref_dq_sit)) ** 2) + 1e-12)
            sit_hold_m = (ci_b & in_hold)
            z_eff = jp.where(sit_hold_m, jp.maximum(0.0, z_err - 0.012), z_err) if v2_s2 else z_err
            qref_w = jp.where(sit_hold_m, jp.float32(2.5), jp.float32(6.0)) if v2_s2 else jp.float32(6.0)
            r_z = (
                5.0 * jp.exp(-z_eff / 0.075)
                + 3.0 * (1.0 - jp.clip(z_eff / 0.15, 0.0, 1.0))
                + qref_w * jp.exp(-leg_q_rms / 0.35)
                - 6.0 * jp.clip((pel_z - 0.695) / 0.060, 0.0, 1.0) * (ca_b & in_hold).astype(jp.float32)
            )
        else:
            r_z = 3.5 * jp.exp(-z_err / 0.030) + 1.5 * (1.0 - jp.clip(z_err / 0.15, 0.0, 1.0))

        is_end_idle = (step_t < SIT_APP_START) | (step_t >= SIT_STAND_END)
        if v3_s2:
            z_prog = jp.sqrt(jp.clip((jp.float32(0.750) - pel_z) / jp.float32(0.185), 0.0, 1.0))
            x_gate = jp.minimum(jp.sqrt(jp.maximum(0.0, alpha)), z_prog)
            x_sit_tgt = bx_front - jp.float32(0.070)
            x_sit_ref = x_gate * x_sit_tgt
            deep_f = deep_seated.astype(jp.float32)
            all_ge50_deep = ((n_ge50 >= 10) & deep_seated).astype(jp.float32)
            any_ge50_deep = ((n_ge50 > 0) & deep_seated).astype(jp.float32)
            high_slam_pen = (
                (10.0 + 8.0 * jp.clip(f_max / 80.0, 0.0, 2.5))
                * ((pel_z > 0.625) & (f_max >= 2.0)).astype(jp.float32)
            )
            r_sit_desc = (
                r_z + 2.5 * jp.exp(-jp.abs(pel_x - x_sit_ref) / 0.050)
                + 1.5 * (1.0 - jp.clip(jp.abs(pel_x - x_sit_ref) / 0.18, 0.0, 1.0))
                - high_slam_pen
            )
            r_sit_hold = (
                r_z + 3.5 * jp.exp(-jp.abs(pel_x - x_sit_ref) / 0.050)
                + 2.0 * (1.0 - jp.clip(jp.abs(pel_x - x_sit_ref) / 0.18, 0.0, 1.0))
                - 4.0 * jp.clip((pel_x - (bx_front - jp.float32(0.045))) / 0.080, 0.0, 1.0) * z_prog
                + 3.5 * jp.clip(f_mean / 80.0, 0.0, 1.6) * deep_f
                + 4.0 * (n_ge50.astype(jp.float32) / 10.0) * deep_f
                + 4.5 * all_ge50_deep
                + 3.5 * jp.exp(-((f_mean - jp.float32(SIT_V3_TARGET_FORCE_N)) / 75.0) ** 2) * any_ge50_deep
                + 0.25 * jp.minimum(dw_cur.astype(jp.float32), 40.0) * all_ge50_deep
                - 0.020 * leg_tau_rms * any_ge50_deep
                - high_slam_pen
            )
            r_sit_rise = r_z + 2.0 * jp.exp(-jp.abs(pel_x - x_sit_ref) / 0.050) - high_slam_pen
            r_sit_idle = (
                r_z + 1.0 * jp.exp(-((pel_x / 0.05) ** 2))
                - 6.0 * (is_end_idle & (f_max >= 2.0)).astype(jp.float32)
                - high_slam_pen
            )
        elif v3:
            x_sit_tgt = bx_front - jp.float32(0.070)
            deep_f = deep_seated.astype(jp.float32)
            all_ge50_deep = ((n_ge50 >= 10) & deep_seated).astype(jp.float32)
            any_ge50_deep = ((n_ge50 > 0) & deep_seated).astype(jp.float32)
            r_sit_desc = (
                r_z + 2.5 * jp.exp(-jp.abs(pel_x - alpha * x_sit_tgt) / 0.055)
                + 1.5 * (1.0 - jp.clip(jp.abs(pel_x - alpha * x_sit_tgt) / 0.20, 0.0, 1.0))
                - 1.5 * jp.maximum(0.0, f_max - 280.0) / 80.0
            )
            r_sit_hold = (
                r_z + 3.5 * jp.exp(-jp.abs(pel_x - x_sit_tgt) / 0.055)
                + 2.0 * (1.0 - jp.clip(jp.abs(pel_x - x_sit_tgt) / 0.20, 0.0, 1.0))
                - 4.0 * jp.clip((pel_x - (bx_front - jp.float32(0.045))) / 0.080, 0.0, 1.0)
                + 3.0 * jp.clip(f_mean / 80.0, 0.0, 1.5) * deep_f
                + 4.0 * (n_ge50.astype(jp.float32) / 10.0) * deep_f
                + 4.5 * all_ge50_deep
                + 3.5 * jp.exp(-((f_mean - jp.float32(SIT_V3_TARGET_FORCE_N)) / 75.0) ** 2) * any_ge50_deep
                + 0.25 * jp.minimum(dw_cur.astype(jp.float32), 40.0) * all_ge50_deep
                - 0.020 * leg_tau_rms * any_ge50_deep
                - 2.0 * jp.maximum(0.0, f_max - 290.0) / 60.0
            )
            r_sit_rise = r_z + 2.0 * jp.exp(-jp.abs(pel_x - alpha * x_sit_tgt) / 0.055)
            r_sit_idle = r_z + 1.0 * jp.exp(-((pel_x / 0.05) ** 2)) - 6.0 * (is_end_idle & (f_max >= 2.0)).astype(jp.float32)
        else:
            x_sit_tgt = bx_front + 0.020
            all_ge50 = (n_ge50 >= 10).astype(jp.float32); any_ge50 = (n_ge50 > 0).astype(jp.float32)
            r_sit_desc = r_z + 2.0 * jp.exp(-jp.abs(pel_x - alpha * x_sit_tgt) / 0.040) - 1.5 * jp.maximum(0.0, f_max - 240.0) / 80.0
            if v2_s2:
                r_sit_hold = (
                    r_z + 1.5 * jp.exp(-jp.abs(pel_x - x_sit_tgt) / 0.045)
                    + 3.0 * jp.clip(f_mean / 60.0, 0.0, 1.5)
                    + 4.0 * (n_ge50.astype(jp.float32) / 10.0) + 4.5 * all_ge50
                    + 3.5 * jp.exp(-((f_mean - SIT_TARGET_FORCE_N) / 55.0) ** 2) * any_ge50
                    + 0.25 * jp.minimum(dw_cur.astype(jp.float32), 40.0) * all_ge50
                    - 0.025 * leg_tau_rms * any_ge50
                    - 2.0 * jp.maximum(0.0, f_max - 260.0) / 60.0
                )
            else:
                r_sit_hold = (
                    r_z + 1.5 * jp.exp(-jp.abs(pel_x - x_sit_tgt) / 0.045)
                    + 2.0 * jp.clip(f_mean / 60.0, 0.0, 1.2)
                    + 3.0 * (n_ge50.astype(jp.float32) / 10.0) + 3.5 * all_ge50
                    + 2.5 * jp.exp(-((f_mean - SIT_TARGET_FORCE_N) / 60.0) ** 2) * any_ge50
                    + 0.18 * jp.minimum(dw_cur.astype(jp.float32), 32.0) * all_ge50
                    - 0.015 * leg_tau_rms * any_ge50
                    - 2.0 * jp.maximum(0.0, f_max - 260.0) / 60.0
                )
            r_sit_rise = r_z + 1.5 * jp.exp(-jp.abs(pel_x - alpha * x_sit_tgt) / 0.045)
            r_sit_idle = r_z + 1.0 * jp.exp(-((pel_x / 0.05) ** 2)) - 6.0 * (is_end_idle & (f_max >= 2.0)).astype(jp.float32)
        r_sit = jp.where(in_desc, r_sit_desc, jp.where(in_hold, r_sit_hold, jp.where(in_rise, r_sit_rise, r_sit_idle)))

        if v3_s2:
            sq_cx = jp.float32(SIT_V3_S2_SQUAT_CLEAR_X_M)
            x_sq_tgt = jp.maximum(sq_cx, bx_front + jp.float32(0.063))
            sq_drop_b = 3.5 * jp.clip((jp.float32(SIT_Z_STAND) - pel_z) / 0.170, 0.0, 1.05) * in_hold.astype(jp.float32)
            r_squat = (
                r_z + 2.5 * jp.exp(-jp.abs(pel_x - alpha * x_sq_tgt) / 0.045)
                + 1.5 * jp.clip((clear_x + 0.015) / 0.035, 0.0, 1.0)
                + sq_drop_b
                - 8.0 * (f_max >= 0.5).astype(jp.float32) - 16.0 * (f_max >= 2.0).astype(jp.float32)
            )
            r_no_obj = r_z + 2.0 * jp.exp(-(((pel_x - alpha * sq_cx) / 0.045) ** 2)) + sq_drop_b
        elif v3:
            sq_cx = jp.float32(SIT_V3_SQUAT_CLEAR_X_M)
            x_sq_tgt = jp.maximum(sq_cx, bx_front + jp.float32(0.095))
            r_squat = (
                r_z + 2.5 * jp.exp(-jp.abs(pel_x - alpha * x_sq_tgt) / 0.040)
                + 1.5 * jp.clip(clear_x / 0.035, 0.0, 1.0)
                - 5.0 * (f_max >= 0.5).astype(jp.float32) - 10.0 * (f_max >= 2.0).astype(jp.float32)
            )
            r_no_obj = r_z + 1.5 * jp.exp(-(((pel_x - sq_cx) / 0.045) ** 2))
        else:
            sq_cx = jp.float32(SIT_V2_SQUAT_CLEAR_X_M if use_v2 else SQUAT_CLEAR_X_M)
            x_sq_tgt = jp.maximum(sq_cx, bx_front + (0.095 if use_v2 else 0.105))
            r_squat = (
                r_z + 2.0 * jp.exp(-jp.abs(pel_x - alpha * x_sq_tgt) / 0.035)
                + 1.2 * jp.clip(clear_x / 0.030, 0.0, 1.0)
                - 5.0 * (f_max >= 0.5).astype(jp.float32) - 10.0 * (f_max >= 2.0).astype(jp.float32)
            )
            r_no_obj = r_z + 1.5 * jp.exp(-(((pel_x - sq_cx) / 0.04) ** 2))
        r_stance = 2.0 * jp.exp(-z_err / 0.025) + 1.5 * jp.exp(-(pel_x * pel_x + dy_l * dy_l) / (0.03 * 0.03)) - 0.2 * jp.mean(delta_q * delta_q)
        r_task = jp.where(~ca_b, r_stance, jp.where(~op_b, r_no_obj, jp.where(ci_b, r_sit, r_squat)))

        lf_drift = jp.linalg.norm(d_post.geom_xpos[ids["left_foot"]][:2] - lf_xy0)
        rf_drift = jp.linalg.norm(d_post.geom_xpos[ids["right_foot"]][:2] - rf_xy0)
        foot_drift_max = jp.maximum(lf_drift, rf_drift)
        if v3_s2:
            r_stab = (
                0.6 * jp.exp(-(dy_l * dy_l) / (0.04 * 0.04))
                + 0.6 * jp.exp(-((tilt_max / 20.0) ** 2))
                + 0.2 * jp.exp(-((dyaw / 0.12) ** 2))
                + 0.4 * (sup_min >= 2).astype(jp.float32) - 4.5 * slip_rmse
                - 10.0 * jp.clip((foot_drift_max - jp.float32(SIT_V3_S2_FOOT_DRIFT_FREE_M)) / 0.065, 0.0, 1.6)
                - 1.0 * jp.maximum(0.0, tilt_max - 18.0) / 10.0
                - 0.03 * jp.sum((delta_q - env_st["prev_dq"]) ** 2) - 0.002 * jp.sum(delta_q * delta_q)
            )
        elif v3:
            r_stab = (
                0.6 * jp.exp(-(dy_l * dy_l) / (0.04 * 0.04))
                + 0.6 * jp.exp(-((tilt_max / 20.0) ** 2))
                + 0.2 * jp.exp(-((dyaw / 0.12) ** 2))
                + 0.4 * (sup_min >= 2).astype(jp.float32) - 0.8 * slip_rmse
                - 1.0 * jp.maximum(0.0, tilt_max - 18.0) / 10.0
                - 0.03 * jp.sum((delta_q - env_st["prev_dq"]) ** 2) - 0.002 * jp.sum(delta_q * delta_q)
            )
        elif use_v2:
            r_stab = (
                0.6 * jp.exp(-(dy_l * dy_l) / (0.04 * 0.04))
                + 0.6 * jp.exp(-((tilt_max / 14.0) ** 2))
                + 0.2 * jp.exp(-((dyaw / 0.12) ** 2))
                + 0.4 * (sup_min >= 2).astype(jp.float32) - 0.8 * slip_rmse
                - 1.2 * jp.maximum(0.0, tilt_max - 12.0) / 8.0
                - 0.03 * jp.sum((delta_q - env_st["prev_dq"]) ** 2) - 0.003 * jp.sum(delta_q * delta_q)
            )
        else:
            r_stab = (
                1.0 * jp.exp(-(dy_l * dy_l) / (0.04 * 0.04))
                + 0.8 * jp.exp(-((tilt_max / 12.0) ** 2))
                + 0.3 * jp.exp(-((dyaw / 0.12) ** 2))
                + 0.4 * (sup_min >= 2).astype(jp.float32) - 1.5 * slip_rmse
                - 1.5 * jp.maximum(0.0, tilt_max - 10.0) / 8.0
                - 0.03 * jp.sum((delta_q - env_st["prev_dq"]) ** 2) - 0.004 * jp.sum(delta_q * delta_q)
            )
        hard_fail = (~all_fin) | (rz_min < jp.float32(guard["root_min"])) | (tilt_max > 35.0)
        if v3_s2:
            f_pen = (
                4.0 * jp.clip((f_max - 255.0) / 45.0, 0.0, 1.0)
                + 12.0 * jp.clip((f_max - 300.0) / 30.0, 0.0, 1.0)
                + 18.0 * jp.clip((f_max - 330.0) / 30.0, 0.0, 1.5)
            )
            unw_pen = (12.0 + 18.0 * jp.clip(unw_max / 20.0, 0.0, 1.0)) * (unw_max >= 1.0).astype(jp.float32)
            sf_pen = (14.0 + 14.0 * jp.clip(sf_max / 10.0, 0.0, 1.5)) * (sf_max >= 1.0).astype(jp.float32)
            r_safe = (
                -unw_pen - sf_pen - f_pen
                - 12.0 * hard_fail.astype(jp.float32)
                - 6.0 * (jex_max > 0.001).astype(jp.float32) - 6.0 * (fex_max > 0.05).astype(jp.float32)
            )
        else:
            r_safe = (
                -8.0 * (unw_max >= 1.0).astype(jp.float32) - 8.0 * (sf_max >= 1.0).astype(jp.float32)
                - 12.0 * hard_fail.astype(jp.float32)
                - 6.0 * (jex_max > 0.001).astype(jp.float32) - 6.0 * (fex_max > 0.05).astype(jp.float32)
            )
        rew = jp.where(all_fin, r_task + r_stab + r_safe, jp.float32(-50.0))

        next_t = step_t + 1
        truncated = (next_t >= HORIZON) & (~hard_fail)
        ph_next = jp.fmod(env_st["phase"] + jp.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + jp.float32(np.pi), jp.float32(2.0 * np.pi)) - jp.float32(np.pi)
        cached_c = (fb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        obs103_n, a_obs_n, c_obs_n = _build_obs(d_post, env_st["ci"], env_st["ca"], env_st["op"], bx_front, next_t, ph_next, effective, cached_c=cached_c)
        nxt = dict(
            data=d_post, mode_id=env_st["mode_id"], ci=env_st["ci"], ca=env_st["ca"], op=env_st["op"],
            bx_front=bx_front, step_t=next_t, phase=ph_next, history=effective, prev_dq=delta_q,
            dw_cur=dw_cur, dw_max=dw_max, pel_z_min=pel_z_min, pel_x_hold_sum=pel_x_hold_sum,
            obs_103=obs103_n, actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        info = dict(
            reward=rew, terminated=hard_fail.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), z_err=z_err, f_mean=f_mean,
            dw_max=dw_max.astype(jp.float32), pel_z_drop=(jp.float32(SIT_Z_STAND) - pel_z_min),
            pel_x_hold_mean=pel_x_hold_mean,
            off_fp=((~ci_b) & (f_max >= 2.0)).astype(jp.float32),
            over_cap=(f_max > jp.float32(guard["bench_force_cap_N"])).astype(jp.float32),
            unw_hit=(unw_max > jp.float32(guard["unwanted_force_cap_N"])).astype(jp.float32),
            self_hit=(sf_max > jp.float32(guard["self_force_cap_N"])).astype(jp.float32),
            slip_mps=slip_rmse,
            tilt_max=tilt_max, all_fin=all_fin.astype(jp.float32),
        )
        return nxt, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0, 0, 0, 0)))
    step_batch = jax.jit(jax.vmap(step_single, in_axes=(0, 0)))

    def make_collector(horizon):
        @jax.jit
        def collect(params, init_st, rng):
            def body(carry, _):
                st, key = carry
                key, k_act = jax.random.split(key)
                mu, ls = jax.vmap(actor_dist, in_axes=(None, 0))(params["policy"], st["actor_obs"])
                std = jp.exp(ls)
                z = mu + std * jax.random.normal(k_act, mu.shape)
                lp = jp.sum(-0.5 * (((z - mu) / std) ** 2 + 2.0 * ls + math.log(2.0 * math.pi)), axis=-1)
                val = jax.vmap(critic_val, in_axes=(None, 0))(params["value"], st["critic_obs"])
                nxt_raw, info = step_batch(st, z)
                done = (info["terminated"] > 0.5) | (info["truncated"] > 0.5)
                nxt = jax.tree_util.tree_map(lambda a, b: jp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), init_st, nxt_raw)
                return (nxt, key), dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"], z=z, old_lp=lp, value=val,
                    reward=info["reward"], terminated=info["terminated"], truncated=info["truncated"],
                    in_hold=info["in_hold"], z_err=info["z_err"], f_mean=info["f_mean"],
                    dw_max=info["dw_max"], pel_z_drop=info["pel_z_drop"], pel_x_hold_mean=info["pel_x_hold_mean"],
                    off_fp=info["off_fp"], over_cap=info["over_cap"],
                    unw_hit=info["unw_hit"], self_hit=info["self_hit"], slip_mps=info["slip_mps"],
                    tilt_max=info["tilt_max"], all_fin=info["all_fin"],
                )
            (fin_st, _), traj = jax.lax.scan(body, (init_st, rng), None, length=horizon)
            boot_v = jax.vmap(critic_val, in_axes=(None, 0))(params["value"], fin_st["critic_obs"])
            return fin_st, traj, boot_v
        return collect

    @jax.jit
    def compute_gae(rewards, values, boot_v, terminated, truncated):
        scaled_r = rewards * jp.float32(SIT_REWARD_SCALE)
        nv_all = jp.concatenate([values[1:], boot_v[None, :]], axis=0)
        def scan_fn(gae, xs):
            r, v, nv, tm, tr = xs
            non_done = (1.0 - tm) * (1.0 - tr)
            delta = r + 0.99 * nv * non_done - v
            gae = delta + 0.99 * 0.95 * non_done * gae
            return gae, gae
        _, adv = jax.lax.scan(scan_fn, jp.zeros_like(boot_v), (scaled_r, values, nv_all, terminated, truncated), reverse=True)
        return adv + values, adv

    tx_actor = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam())
    tx_critic = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

    @jax.jit
    def grad_step(pol_p, val_p, batch):
        adv_n = (batch["adv"] - jp.mean(batch["adv"])) / (jp.std(batch["adv"]) + 1e-8)
        def a_loss_fn(pp):
            mu, ls = jax.vmap(actor_dist, in_axes=(None, 0))(pp, batch["actor_obs"])
            std = jp.exp(ls)
            lp = jp.sum(-0.5 * (((batch["z"] - mu) / std) ** 2 + 2.0 * ls + math.log(2.0 * math.pi)), axis=-1)
            lr = jp.clip(lp - batch["old_lp"], -20.0, 20.0)
            rat = jp.exp(lr)
            pl = -jp.mean(jp.minimum(rat * adv_n, jp.clip(rat, 0.8, 1.2) * adv_n))
            ent = jp.mean(jp.sum(ls + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1))
            kl = jp.mean(jp.expm1(lr) - lr)
            return pl - 5e-4 * ent, dict(policy_loss=pl, approx_kl=kl)
        def c_loss_fn(vp):
            v = jax.vmap(critic_val, in_axes=(None, 0))(vp, batch["critic_obs"])
            return 0.5 * jp.mean((v - batch["ret"]) ** 2)
        (_, am), ag = jax.value_and_grad(a_loss_fn, has_aux=True)(pol_p)
        vl, vg = jax.value_and_grad(c_loss_fn)(val_p)
        fin = jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves((ag, vg, am["policy_loss"], vl))]))
        return ag, vg, am, vl, fin

    @jax.jit
    def apply_adam(pol_p, val_p, opt_a, opt_c, ag, vg, lr_a, lr_c):
        au, nxt_oa = tx_actor.update(ag, opt_a)
        au = jax.tree_util.tree_map(lambda u: -lr_a * u, au)
        nxt_p = optax.apply_updates(pol_p, au)
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], SIT_LOG_STD_MIN, SIT_LOG_STD_MAX))
        cu, nxt_oc = tx_critic.update(vg, opt_c)
        cu = jax.tree_util.tree_map(lambda u: -lr_c * u, cu)
        nxt_v = optax.apply_updates(val_p, cu)
        return nxt_p, nxt_v, nxt_oa, nxt_oc

    @jax.jit
    def apply_critic_only(val_p, opt_c, vg, lr_c):
        cu, nxt_oc = tx_critic.update(vg, opt_c)
        cu = jax.tree_util.tree_map(lambda u: -lr_c * u, cu)
        return optax.apply_updates(val_p, cu), nxt_oc

    @jax.jit
    def mjx_single_substep(d_in, target_ctrl, bpos_1x3):
        d1 = mjx.step(mjx_model, d_in.replace(ctrl=target_ctrl, mocap_pos=bpos_1x3))
        fb, unw, sf, fl, fr, sup, ok = mjx_bench_contacts(
            jp, d1.contact.geom, d1.contact.efc_address, d1.contact.dim,
            d1.contact.dist, d1.contact.includemargin, d1.efc_force,
            ids["bench"], ids["seat"], ids["left_thigh"], ids["right_thigh"],
            ids["floor"], ids["left_foot"], ids["right_foot"],
            leg_l_gid=leg_l_gid, leg_r_gid=leg_r_gid,
        )
        return d1, fb, ok

    return dict(
        base_data=base_data, mjx_single_substep=mjx_single_substep,
        lp1_forward=lp1_forward, actor_dist=actor_dist, critic_val=critic_val,
        reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector,
        compute_gae=compute_gae, grad_step=grad_step, apply_adam=apply_adam,
        apply_critic_only=apply_critic_only, tx_actor=tx_actor, tx_critic=tx_critic,
    )


def _run_sit_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, *, v3=False):
    """Live pelvis_seat/thigh <-> bench solver parity gate: CPU (50/20) vs MJX (8/8)."""
    cfg = _sit_cfg(v3)
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = compile_sit_cpu_eval(args, plan, cpu_dir, presence=True, v3=v3)
    cpu_d = mj.MjData(cpu_m)
    cpu_d.qpos[:] = plan["cm2"]["qpos_reset"]; cpu_d.qvel[:] = 0.0
    # Slide bench gently behind thighs (+4 cm in v3 keeps >10 cm shin & >12 cm thigh clearance at reset!)
    probe_bpos = cfg["bench_center"] + np.array([0.040 if v3 else 0.080, 0.0, 0.0], dtype=np.float64)
    cpu_d.mocap_pos[cids["bench_mocap"]] = probe_bpos
    cpu_d.mocap_quat[cids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(cpu_m, cpu_d)

    d_mjx = engine["base_data"]
    bench_pos_err = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["bench"]], float) - cfg["bench_center"])))
    need(bench_pos_err < 1e-5, f"PARITY_BENCH_POS_{bench_pos_err:.6g}")

    jnames = plan["cm2"]["joint_names"]
    l_hp = jnames.index("left_hip_pitch_joint"); r_hp = jnames.index("right_hip_pitch_joint")
    l_kn = jnames.index("left_knee_joint"); r_kn = jnames.index("right_knee_joint")
    l_ap = jnames.index("left_ankle_pitch_joint"); r_ap = jnames.index("right_ankle_pitch_joint")
    default = lp1_mat["default"]
    seat_gids = {cids["seat"], cids["left_thigh"], cids["right_thigh"]}
    leg_gids = ({cids["leg_l"], cids["leg_r"]} if v3 else ())
    foot_ids = (cids["left_foot"], cids["right_foot"])
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
    phase_v = np.array([0.0, np.pi], dtype=np.float32)
    hist = np.zeros(ACTION_DIM, dtype=np.float32)
    hold_int = np.zeros(3, float)
    probe_bpos_32 = probe_bpos.astype(np.float32).reshape(1, 3)

    cpu_act = mjx_act = cpu_zero = mjx_zero = 0
    diffs = []; cpu_f_max = mjx_f_max = 0.0; min_rz = 10.0; squat_s = 0.0; last_fb = 0.0

    for k in range(85):
        sens = n.cm_sensors(mj, cpu_m, cpu_d)
        if v3:
            cmd = None
        else:
            cmd, hold_int = n.cm_r9_cmd(cpu_d.qpos, sens, ref_xy, ref_yaw, hold_int)
        obs = n.cm_r38_observation(cpu_d.qpos, cpu_d.qvel, sens, default, phase_v, hist, command=cmd)
        raw = lp1_mat["act"](obs)
        min_rz = min(min_rz, float(cpu_d.qpos[2]))
        if 8 <= k < 72:
            if last_fb < 80.0:
                squat_s = min(1.00 if v3 else 0.90, squat_s + (0.025 if v3 else 0.035))
            elif last_fb > (160.0 if v3 else 200.0):
                squat_s = max(0.0, squat_s - (0.018 if v3 else 0.015))
        else:
            squat_s = max(0.0, squat_s - 0.04)
        dq = np.zeros(ACTION_DIM, dtype=np.float64)
        if v3:
            dq[l_hp] = dq[r_hp] = float(SIT_V3_QREF_DQ_SIT[0]) * squat_s
            dq[l_kn] = dq[r_kn] = float(SIT_V3_QREF_DQ_SIT[1]) * squat_s
            dq[l_ap] = dq[r_ap] = float(SIT_V3_QREF_DQ_SIT[2]) * squat_s
        else:
            dq[l_kn] = dq[r_kn] = squat_s
            dq[l_hp] = dq[r_hp] = -0.55 * squat_s
            dq[l_ap] = dq[r_ap] = -0.45 * squat_s
        target = np.clip((default + 0.5 * raw).astype(np.float64) + dq, lim[:, 0], lim[:, 1])
        hist = ((target - default.astype(np.float64)) / 0.5).astype(np.float32)

        near = (float(cpu_d.qpos[2]) < (0.635 if v3 else 0.675)) or (last_fb > 0.0)
        ctrl_fb_max = 0.0
        for _ in range(10):
            if near:
                d_sync = d_mjx.replace(
                    qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                    qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                    qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
                )
                _, fb_m, ok_m = engine["mjx_single_substep"](d_sync, target.astype(np.float32), probe_bpos_32)
                need(bool(ok_m), "PARITY_MJX_NONFINITE")
                fb_mv = float(fb_m)
            else:
                fb_mv = None
            cpu_d.ctrl[:] = target
            mj.mj_step(cpu_m, cpu_d)
            fb_c, _, _, _, _, _, has_sb = sit_cpu_contacts(
                mj, cpu_m, cpu_d, cids["bench"], seat_gids, foot_ids, cids["floor"], leg_gids=leg_gids
            )
            cpu_f_max = max(cpu_f_max, fb_c); ctrl_fb_max = max(ctrl_fb_max, fb_c)
            if fb_mv is not None:
                mjx_f_max = max(mjx_f_max, fb_mv)
            if has_sb:
                cpu_act += 1
                if fb_c == 0.0: cpu_zero += 1
                if fb_mv is not None:
                    mjx_act += 1
                    if fb_mv == 0.0: mjx_zero += 1
                    diffs.append(abs(fb_c - fb_mv))
        last_fb = ctrl_fb_max
        phase_v = np.fmod(phase_v + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)

    mean_diff = float(np.mean(diffs)) if diffs else 999.0
    cpu_zero_rate = float(cpu_zero / max(1, cpu_act))
    mjx_zero_rate = float(mjx_zero / max(1, mjx_act))
    zero_ok = (cpu_zero_rate <= 0.10 and abs(mjx_zero_rate - cpu_zero_rate) <= 0.05) if v3 else (cpu_zero == 0)
    diff_cap = max(15.0, 0.05 * cpu_f_max) if v3 else 15.0
    passed = (
        bench_pos_err < 1e-5 and cpu_act >= 10 and mjx_act >= 10 and zero_ok
        and mjx_zero_rate <= 0.10 and mean_diff <= diff_cap and cpu_f_max >= 20.0
    )
    return dict(
        bench_pos_err_m=bench_pos_err, min_pelvis_z_m=min_rz, cpu_active=cpu_act, cpu_zero=cpu_zero,
        cpu_zero_rate=cpu_zero_rate, mjx_active=mjx_act, mjx_zero=mjx_zero, mjx_zero_rate=mjx_zero_rate,
        same_state_diff_mean_N=mean_diff, cpu_force_max_N=cpu_f_max, mjx_force_max_N=mjx_f_max,
        parity_pass=bool(passed),
    )


def run_worker(args, plan):
    phase = args.phase
    need(phase in (CM5_SIT_PHASE, CM5_SIT_V2_PHASE, CM5_SIT_V2_S2_PHASE, CM5_SIT_V3_PHASE, CM5_SIT_V3_S2_PHASE), "EXPECTED_SIT_PHASE")
    v3_s2 = phase == CM5_SIT_V3_S2_PHASE
    v3 = phase in (CM5_SIT_V3_PHASE, CM5_SIT_V3_S2_PHASE)
    v2_s2 = phase == CM5_SIT_V2_S2_PHASE
    v2 = phase in (CM5_SIT_V2_PHASE, CM5_SIT_V2_S2_PHASE)
    tag = "CM5_SIT_V3_S2" if v3_s2 else ("CM5_SIT_V3" if v3 else ("CM5_SIT_V2_S2" if v2_s2 else ("CM5_SIT_V2" if v2 else "CM5_SIT")))
    source_admission(args.expected_head)
    slot = slot_path(args.output_root, phase)
    claim = json.loads((slot / "claim.json").read_bytes())
    need(claim["nonce"] == os.environ.get("CMUL_CLAIM_NONCE") and claim["phase"] == phase, "CLAIM_NONCE")
    n.write_new(slot / "worker_claim.json", dict(pid=os.getpid(), phase=phase))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))

    cm3._bootstrap_nvcc()
    import jax
    import jax.numpy as jp
    import optax

    lp1_mat = cm3._load_lp1_raw(args)
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    args._work_dir = work_dir
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_sit_model(args, plan, work_dir, v3=v3)
    engine = _make_jax_sit_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, v2=v2, v2_s2=v2_s2, v3=v3, v3_s2=v3_s2)

    seed_v = 26022205 if v3_s2 else (26022204 if v3 else (26022203 if v2_s2 else (26022202 if v2 else 26022201)))
    params_np = init_sit_params_np(seed=seed_v, v2=v2, v3=v3)
    init_receipt = None
    if v2_s2:
        init_pol_np, _, init_receipt = load_sit_init_policy(args, pin=CM5_SIT_V2_FINAL_PIN)
        init_pol_np["log_std"] = np.minimum(
            np.asarray(init_pol_np["log_std"], dtype=np.float32),
            np.log(SIT_V2_S2_INIT_STD_CAP).astype(np.float32),
        )
        params_np["policy"] = init_pol_np
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes_np, ci_np, ca_np, op_np = make_sit_env_specs(N_ENVS)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    ci_j = jp.asarray(ci_np, dtype=jp.int32); ca_j = jp.asarray(ca_np, dtype=jp.int32); op_j = jp.asarray(op_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes, ci_j, ca_j, op_j)
    jax.block_until_ready(init_st)

    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _, _, _ = sit_actor_with_hidden_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    if v2_s2:
        need(bool(np.isfinite(mu0_jx_np).all()) and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-5, "WARMSTART_PARITY")
    else:
        need(float(np.max(np.abs(mu0_jx_np))) == 0.0 and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-6, "ZERO_INIT")

    parity = _run_sit_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, v3=v3)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    n_rollouts = SIT_V3_ROLLOUTS if v3 else (SIT_V2_S2_ROLLOUTS if v2_s2 else (SIT_V2_ROLLOUTS if v2 else SIT_ROLLOUTS))
    n_transitions = SIT_V3_TRANSITIONS if v3 else (SIT_V2_S2_TRANSITIONS if v2_s2 else (SIT_V2_TRANSITIONS if v2 else SIT_TRANSITIONS))
    max_adam = SIT_V3_MAX_ADAM if v3 else (SIT_V2_S2_MAX_ADAM if v2_s2 else (SIT_V2_MAX_ADAM if v2 else SIT_MAX_ADAM))
    warmup_r = SIT_V3_CRITIC_WARMUP_ROLLOUTS if v3 else (SIT_V2_S2_CRITIC_WARMUP_ROLLOUTS if v2_s2 else (SIT_V2_CRITIC_WARMUP_ROLLOUTS if v2 else SIT_CRITIC_WARMUP_ROLLOUTS))
    lr_actor = float(SIT_V3_LR_ACTOR_INIT if v3 else (SIT_V2_S2_LR_ACTOR_INIT if v2_s2 else (SIT_V2_LR_ACTOR_INIT if v2 else SIT_LR_ACTOR_INIT)))
    lr_min = float(SIT_V3_LR_ACTOR_MIN if v3 else (SIT_V2_S2_LR_ACTOR_MIN if v2_s2 else (SIT_V2_LR_ACTOR_MIN if v2 else SIT_LR_ACTOR_MIN)))
    lr_max = float(SIT_V3_LR_ACTOR_MAX if v3 else (SIT_V2_S2_LR_ACTOR_MAX if v2_s2 else (SIT_V2_LR_ACTOR_MAX if v2 else SIT_LR_ACTOR_MAX)))
    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_critic = float(SIT_LR_CRITIC)
    rollout_logs = []; best_score = -1e9; best_policy_np = None; best_rollout = -1
    m_on = (modes_np == SMODE_SIT_ON) | (modes_np == SMODE_PERT_SIT_ON)
    m_off = (modes_np == SMODE_SQUAT_OFF) | (modes_np == SMODE_PERT_SQUAT_OFF)

    for r_idx in range(1, n_rollouts + 1):
        in_warmup = r_idx <= warmup_r
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes, ci_j, ca_j, op_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        in_h_np = np.asarray(traj["in_hold"]) > 0.5
        zerr_arr = np.asarray(traj["z_err"])
        f_arr = np.asarray(traj["f_mean"])
        dw_end = np.asarray(traj["dw_max"][-1])
        drop_end = np.asarray(traj["pel_z_drop"][-1])
        off_fp = float(np.mean(np.sum(np.asarray(traj["off_fp"]), axis=0)[m_off] > 0.5))
        over_cap = float(np.mean(np.sum(np.asarray(traj["over_cap"]), axis=0)[m_on] > 0.5))
        unw_rate = float(np.mean(np.sum(np.asarray(traj["unw_hit"]), axis=0) > 0.5))
        self_rate = float(np.mean(np.sum(np.asarray(traj["self_hit"]), axis=0) > 0.5))
        on_slip_cms = 100.0 * float(np.mean(np.asarray(traj["slip_mps"])[:, m_on]))
        on_dw = float(np.mean(dw_end[m_on]))
        on_ge20 = float(np.mean(dw_end[m_on] >= 20.0))
        on_f_mean = float(np.mean(f_arr[:, m_on][in_h_np[:, m_on]]))
        on_z_cm = 100.0 * float(np.mean(zerr_arr[:, m_on][in_h_np[:, m_on]]))
        off_z_cm = 100.0 * float(np.mean(zerr_arr[:, m_off][in_h_np[:, m_off]]))
        off_drop_cm = 100.0 * float(np.mean(drop_end[m_off]))
        on_pel_x_cm = 100.0 * float(np.mean(np.asarray(traj["pel_x_hold_mean"][-1])[m_on]))
        if v3_s2:
            score = (
                6.0 * on_ge20 + 0.16 * on_dw + 3.0 * min(on_f_mean / 130.0, 1.4)
                + 0.30 * min(off_drop_cm, 19.0) - 0.30 * (on_z_cm + off_z_cm)
                - 0.30 * max(0.0, on_pel_x_cm - 100.0 * (BENCH_V3_X_FRONT_NOM - 0.045))
                - 6.0 * off_fp - 4.5 * over_cap - 8.0 * unw_rate - 8.0 * self_rate
                - 0.08 * max(0.0, on_slip_cms - 8.0)
            )
        elif v3:
            score = (
                5.0 * on_ge20 + 0.14 * on_dw + 3.0 * min(on_f_mean / 120.0, 1.5)
                + 0.25 * min(off_drop_cm, 20.0) - 0.30 * (on_z_cm + off_z_cm)
                - 0.30 * max(0.0, on_pel_x_cm - 100.0 * (BENCH_V3_X_FRONT_NOM - 0.045))
                - 5.0 * off_fp - 1.5 * over_cap
            )
        else:
            score = (
                4.0 * on_ge20 + 0.10 * on_dw + 3.0 * min(on_f_mean / 100.0, 1.5)
                + (0.25 if v2 else 0.20) * min(off_drop_cm, 15.0) - 0.30 * (on_z_cm + off_z_cm)
                - 5.0 * off_fp - (0.5 if v2 else 3.0) * over_cap
            )
        pol_before = pol_p

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = HORIZON * N_ENVS; mb_size = n_total // SIT_MINIBATCHES
        kl_vals, vl_vals = [], []; soft_stopped = False
        for ep_i in range(SIT_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(SIT_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                ag, vg, am, vl, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                if in_warmup:
                    val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vg, jp.float32(lr_critic))
                    adam_updates += 1; kl_vals.append(0.0); vl_vals.append(float(vl))
                else:
                    kl = float(am["approx_kl"])
                    need(kl <= SIT_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                    if kl >= SIT_SOFT_KL:
                        soft_stopped = True
                        break
                    pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                        pol_p, val_p, opt_a, opt_c, ag, vg, jp.float32(lr_actor), jp.float32(lr_critic)
                    )
                    adam_updates += 1; kl_vals.append(kl); vl_vals.append(float(vl))
            if soft_stopped:
                break
        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        lr_used = 0.0 if in_warmup else lr_actor
        if not in_warmup:
            kl_hi = 0.032 if v3 else (0.028 if v2 else 0.025)
            kl_lo = 0.016 if v3 else (0.014 if v2 else 0.008)
            if soft_stopped or mean_kl > kl_hi:
                lr_actor = max(lr_min, lr_actor * 0.75)
            elif mean_kl < kl_lo and not soft_stopped:
                lr_actor = min(lr_max, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, warmup=in_warmup, adam_updates=adam_updates, lr_actor=lr_used, mean_kl=mean_kl,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=float(np.mean(np.sum(np.asarray(traj["reward"]), axis=0))),
            on_dw=on_dw, on_ge20=on_ge20, on_f_mean_N=on_f_mean, on_z_cm=on_z_cm,
            off_z_cm=off_z_cm, off_drop_cm=off_drop_cm, off_fp=off_fp, over_cap=over_cap,
            tilt_max=float(np.max(np.asarray(traj["tilt_max"]))),
            fall_rate=float(np.mean(np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5)),
            score=score,
        )
        if v3:
            log_row["on_pel_x_cm"] = on_pel_x_cm
        if v3_s2:
            log_row["unw_rate"] = unw_rate
            log_row["self_rate"] = self_rate
            log_row["on_slip_cms"] = on_slip_cms
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)
        if (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score; best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np; best_rollout = n_rollouts
    ckpts_dir = slot / "checkpoints"; ckpts_dir.mkdir(mode=0o700)
    best_rec = cm3.save_checkpoint_npz(ckpts_dir / f"policy_{tag}_BEST.npz", best_policy_np, dict(arch="cm5_sit_cmd_skip", phase=phase, role="BEST", rollout=best_rollout, score=best_score))
    final_rec = cm3.save_checkpoint_npz(ckpts_dir / f"policy_{tag}_FINAL.npz", final_policy_np, dict(arch="cm5_sit_cmd_skip", phase=phase, role="FINAL", rollout=n_rollouts, adam=adam_updates))

    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / f"policy_{tag}_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / f"policy_{tag}_FINAL.npz", final_rec))
    pass_lbl = (
        "CM5_SIT_V3_S2_PASS_REVIEW" if v3_s2 else (
            "CM5_SIT_V3_PASS_REVIEW" if v3 else (
                "CM5_SIT_V2_S2_PASS_REVIEW" if v2_s2 else (
                    "CM5_SIT_V2_PASS_REVIEW" if v2 else "CM5_SIT_PASS_REVIEW"
                )
            )
        )
    )
    for role, cpath, crec in unique_ckpts:
        pol, _ = load_sit_checkpoint_npz(cpath)
        rdir = slot / f"cpu_eval_{role.lower()}"; rdir.mkdir(mode=0o700)
        ep_rows, probe_eps = [], []
        for idx_e, spec in enumerate(SIT_CPU_EVAL_MODES):
            ep_dir = rdir / f"episode_{idx_e:02d}"; ep_dir.mkdir(mode=0o700)
            row, pdata = run_sit_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec, collect_probe=True, v3=v3)
            ep_rows.append(row); probe_eps.append(pdata)
            print(f"{tag}_CPU_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = sit_cpu_eval_disposition(ep_rows, phase=phase)
        lp_tab = run_sit_linear_probe(probe_eps)
        eval_results[role] = dict(checkpoint=crec, disposition=disp, episodes=ep_rows, linear_probe=lp_tab)

    overall = pass_lbl if any(v["disposition"] == pass_lbl for v in eval_results.values()) else "HOLD_CM5_SIT"
    report = dict(
        phase=phase, contract_sha256=phase_sha(phase), lp1_pin=dict(n.CM_LP1_PIN),
        init_policy_receipt=init_receipt,
        lp1_jax_numpy_max_diff=lp1_parity, solver_parity=parity,
        training_transitions=n_transitions, optimizer_updates=adam_updates, optimizer_updates_cap=max_adam,
        rollouts=rollout_logs, checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results, disposition=overall, scientific_acceptance=False, continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall, adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    v3_s2 = args.phase == CM5_SIT_V3_S2_PHASE
    v3 = args.phase in (CM5_SIT_V3_PHASE, CM5_SIT_V3_S2_PHASE)
    v2_s2 = args.phase == CM5_SIT_V2_S2_PHASE
    xml_check = _dry_compile_sit_xml(args, plan, v3=v3)
    init_rec = None
    if v2_s2:
        _, _, init_rec = load_sit_init_policy(args, pin=CM5_SIT_V2_FINAL_PIN)
    return dict(
        schema="IARL_CM5_SIT_ADMISSION_1", phase=args.phase, head=args.expected_head,
        host_sha256=phase_sha(args.phase), source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"], lp1_receipt=lp1_mat["receipt"],
        init_policy_receipt=init_rec,
        xml_preflight=xml_check,
        backend_contract=(
            sit_v3_s2_contract() if v3_s2 else (
                sit_v3_contract() if v3 else (
                    sit_v2_s2_contract() if v2_s2 else (
                        sit_v2_contract() if args.phase == CM5_SIT_V2_PHASE else sit_contract()
                    )
                )
            )
        ),
        runtime_authorized=False,
    )


def supervise(args, plan):
    phase = args.phase
    need(args.approve == permission_token(phase), "EXPLICIT_OWNER_APPROVAL")
    source_admission(args.expected_head)
    material = admission(args, plan)
    root = args.output_root
    need(root.is_dir() and not root.is_symlink() and shutil.disk_usage(root).free >= FREE_RESERVE + OUTPUT_CAP, "STORAGE")
    slot = slot_path(root, phase)
    slot.mkdir(mode=0o700, exist_ok=False)
    nonce = secrets.token_hex(32)
    n.write_new(slot / "claim.json", dict(phase=phase, head=args.expected_head, nonce=nonce, host_sha256=phase_sha(phase), permission=args.approve))
    n.write_new(slot / "admission.json", material)

    deadline = SIT_V3_DEADLINE if phase in (CM5_SIT_V3_PHASE, CM5_SIT_V3_S2_PHASE) else SIT_DEADLINE
    started = time.monotonic()
    peak_gpu = 0; gpu_uuid = None; proc = None; error = None
    try:
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "JAX_PLATFORMS", "JAX_PLATFORM_NAME", "XLA_FLAGS", "LD_LIBRARY_PATH"):
            env.pop(k, None)
        env.update(
            CMUL_CLAIM_NONCE=nonce, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_ENABLE_X64="0", JAX_DEFAULT_MATMUL_PRECISION="highest",
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_DISABLED="true",
        )
        cmd = [
            sys.executable, "-B", "-m", "research.cmul.cm5_sit", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        if phase == CM5_SIT_V2_S2_PHASE:
            cmd.extend(["--sit-init-policy", str(args.sit_init_policy)])
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < deadline, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None: gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM5S_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
                try:
                    with (slot / "worker.log").open("rb") as fl:
                        fl.seek(max(0, (slot / "worker.log").stat().st_size - 4096))
                        print(fl.read(4096).decode("utf-8", errors="replace"), file=sys.stderr, flush=True)
                except OSError:
                    pass
            need(proc.returncode == 0, "WORKER_FAILED_" + str(proc.returncode))
            proc = None
        need(n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_POST_GUARD")
        need((slot / "evaluation.json").is_file(), "MISSING_EVALUATION")
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)
        if proc is not None:
            n.kill_child(proc)

    complete = error is None
    ev = json.loads((slot / "evaluation.json").read_bytes()) if complete else {}
    term = dict(
        status="COMPLETE_EVALUATION" if complete else "STOP_TECHNICAL",
        phase=phase, complete=complete,
        optimizer_updates=int(ev.get("optimizer_updates", 0)) if complete else 0,
        training_transitions=int(ev.get("training_transitions", 0)) if complete else 0,
        disposition=ev.get("disposition", "HOLD_TECHNICAL") if complete else "HOLD_TECHNICAL",
        scientific_acceptance=False, continuation_authorized=False,
        error=error, elapsed_seconds=time.monotonic() - started, peak_sampled_gpu_mib=peak_gpu,
    )
    n.write_new(slot / "terminal.json", term)
    print(json.dumps(term, sort_keys=True), flush=True)
    need(complete, "NATIVE_STOP")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("plan", "run", "worker"))
    ap.add_argument("phase", choices=(CM5_SIT_PHASE, CM5_SIT_V2_PHASE, CM5_SIT_V2_S2_PHASE, CM5_SIT_V3_PHASE, CM5_SIT_V3_S2_PHASE))
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--output-root", type=Path, default=Path("/data/nguyenbui/iarl"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--sit-init-policy", type=Path)
    ap.add_argument("--approve")
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "output_root"):
        setattr(args, nm, getattr(args, nm).absolute())
    if args.sit_init_policy is not None:
        args.sit_init_policy = args.sit_init_policy.absolute()
    plan = n.frozen_plan()
    if args.command == "plan":
        source_admission(args.expected_head)
        print(json.dumps(admission(args, plan), sort_keys=True))
    elif args.command == "run":
        supervise(args, plan)
    else:
        run_worker(args, plan)


if __name__ == "__main__":
    main()
