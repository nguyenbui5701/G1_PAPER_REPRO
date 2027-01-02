"""Locomotion-Grounded Multi-Directional Humanoid Soccer Kicking over Frozen LP1.

Implements Option A (MoCap-faithful) reproduction of:
  "Locomotion-Grounded Humanoid Soccer: Task-Gated Reinforcement Learning of a
   Multi-Directional Kicking Library" (arXiv:2609.38852v1, KAIST 2026)
as a single task-gated whole-body residual PPO policy over our frozen LP1
locomotion backbone (`policy_0058097664.npz`, SHA256 `878ffc14...`) in MJX
(`MuJoCo 3.2.7`, `nq=43, nv=41, nu=29` with free 6-DOF FIFA soccer ball).

Key paper mechanisms preserved faithfully:
  1. Hard-Zero Task-Mode Gating (Eq. 2): when `m_t = LOCO`, residual action is
     multiplied by exact `0.0` (0.000000 rad MAE degradation to frozen LP1),
     all kick observations except `mode_onehot` are masked to `0.0`, and all
     kick rewards are `0.0`. Smooth cosine ramp-out handles `KICK -> LOCO`
     handoff and mid-swing aborts without torque shocks.
  2. Multi-Directional Reference Library + Target Conditioning (Eq. 3-4):
     6 symmetric FK-verified 50 Hz kicking skills (`0, +-35, +-60 deg`, with
     drop-in external holosoma `.npz` MoCap loader) paired with continuous
     target azimuth `theta in [-15, +15] deg` at `D = 5.0 m` (`150 deg` span).
  3. Potential-Based Capture-Point Balance Shaping (Eq. 5): exact
     `F(s, s') = gamma * Phi(s') - Phi(s)` with `gamma = 0.99` matching PPO
     GAE, smooth exponential margin `exp(-d/r)`, and `Phi = 0` ONLY on true
     fall terminals (never on horizon truncations or mode teleports).
  4. Full Shooting, Tracking, Safety & Recovery Reward Suite: incorporates
     the authors' measured fixes from day 1 (`~has_kicked` proximity/orient
     gate, latched peak `max_ball_speed` with `v_ref = 2.5 m/s`, `has_kicked`
     predicted-ray & over-line gates, `10x` pre-contact alive attenuation,
     narrow impact-window tracking relaxation `0.35x` for ball/aim adaptation,
     clamped squared safety penalties, and post-strike recovery posture).
  5. Mandatory Live MJX (iter=12/10) vs CPU (iter=50/20) Ball-Strike + LP1
     Solver Parity Gate before Adam step 1, plus 11-episode independent CPU
     MuJoCo (iter=50/20) evaluation covering pure locomotion, multi-directional
     & aim-shifted kicks, in-motion `Loco -> Kick -> Loco`, and mid-swing abort.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from research.cmul import cm3
from research.cmul import host_audit as h
from research.cmul import native_eval as n
from research.soccer import kick_motions as km

SOCCER_BRANCH = "experiment/iarl-v1-soccer-kick"
SOCCER_BASE = "b9d9af962764931cae84b29d29064aa766fd35ab"
SOCCER_S1_PHASE = "soccer-s1"
SOCCER_S1_PERMISSION = "SOCCER_S1_9M_3584SGD"
SOCCER_S2_PHASE = "soccer-s2"
SOCCER_S2_PERMISSION = "SOCCER_S2_10M_4096SGD"
SOCCER_S1_SLOT_SHA = "f3f4a1d8a7d10ac35eab8d5ee1f98d72f9f81ab838439cc44c2d0bc0bfbc8b7d"
SOCCER_S1_FINAL_SHA = "0258b4a689bd77ea9dc34f0e6125adb8208d275df5721f292d4e4b36b3b18933"
SOCCER_ARCH = "soccer_task_gated_cmd_skip"

# Physics & FIFA soccer ball constants
ACTION_DIM = 29
BALL_RADIUS_M = km.BALL_RADIUS_M
BALL_MASS_KG = km.BALL_MASS_KG
BALL_PARK_POS = np.array([12.0, 0.0, BALL_RADIUS_M], dtype=np.float64)
BALL_FLOOR_FRICTION = "0.45 0.45 0.005 0.0002 0.0002"
BALL_FLOOR_SOLREF = "0.018 0.70"
BALL_FOOT_FRICTION = "0.80 0.80 0.005 0.0001 0.0001"
BALL_FOOT_SOLREF = "0.015 0.55"
BALL_FOOT_SOLIMP = "0.95 0.99 0.001 0.5 2"
TARGET_DIST_M = 5.0
AIM_RANGE_DEG = 15.0
BALL_JITTER_XY_M = 0.06
BALL_OBS_NOISE_XY_M = 0.015
G1_BODYWEIGHT_N = 33.34 * 9.81

# Observation & network dimensions
SOCCER_CMD_DIM = 79  # q_err(29)+qd_ref(29)+rot6d(6)+ball_pos_h(3)+ball_vel_h(3)+aim(2)+foot_sgn(1)+phase(4)+mode_oh(2)
SOCCER_ACTOR_OBS_DIM = 103 + SOCCER_CMD_DIM  # 182
SOCCER_PRIV_DIM = 14  # base_lin_w(3)+ball_p_h(3)+ball_v_h(3)+kicked(1)+min_d(1)+vmax(1)+fl(1)+fr(1)
SOCCER_CRITIC_OBS_DIM = SOCCER_ACTOR_OBS_DIM + SOCCER_PRIV_DIM  # 196
SOCCER_HIDDEN_DIMS = (256, 128)

# Residual authority (covers 100% of verified 3D FK kick excursions with headroom)
SOCCER_RES_CAP_RAD = np.array(
    [1.15, 0.65, 0.70, 1.25, 0.90, 0.25] * 2
    + [0.55, 0.25, 0.25]
    + [0.80, 0.65, 0.50, 0.50, 0.20, 0.20, 0.20] * 2,
    dtype=np.float32,
)
SOCCER_RES_EMA_BETA = 0.60
SOCCER_INIT_LOG_STD = np.log(np.array(
    [0.14, 0.10, 0.10, 0.15, 0.12, 0.06] * 2
    + [0.10, 0.07, 0.07]
    + [0.12, 0.10, 0.08, 0.10, 0.04, 0.04, 0.04] * 2,
    dtype=np.float32,
))
SOCCER_LOG_STD_MIN = float(math.log(0.025))
SOCCER_LOG_STD_MAX = float(math.log(0.35))

# Task-mode schedule & training mix
SMODE_KICK_STANCE = 0
SMODE_KICK_FROM_WALK = 1
SMODE_KICK_ABORT = 2
SMODE_LOCO_PURE = 3
SOCCER_MODE_NAMES = ("KICK_STANCE", "KICK_FROM_WALK", "KICK_ABORT", "LOCO_PURE")
SOCCER_MODE_FRACTIONS = (0.55, 0.20, 0.10, 0.15)
KICK_START_STANCE = 10
KICK_START_WALK = 20
KICK_RAMP_OUT_STEPS = 8
KICK_ABORT_RAMP_STEPS = 6

# PPO budget & optimization
N_ENVS = 1024
HORIZON = 160  # 3.20 s @ 50 Hz (approach/settle + 1.44 s kick + ~1.5 s ball flight & LP1 handoff)
SOCCER_ROLLOUTS = 56
SOCCER_CRITIC_WARMUP_ROLLOUTS = 4
SOCCER_TRANSITIONS = N_ENVS * HORIZON * SOCCER_ROLLOUTS  # 9,175,040
SOCCER_EPOCHS = 4
SOCCER_MINIBATCHES = 16
SOCCER_MAX_ADAM = SOCCER_ROLLOUTS * SOCCER_EPOCHS * SOCCER_MINIBATCHES  # 3,584
SOCCER_S2_ROLLOUTS = 64
SOCCER_S2_MIRROR_CLONE_ROLLOUTS = 2
SOCCER_S2_CRITIC_WARMUP_ROLLOUTS = 4
SOCCER_S2_TRANSITIONS = N_ENVS * HORIZON * SOCCER_S2_ROLLOUTS  # 10,485,760
SOCCER_S2_MAX_ADAM = SOCCER_S2_ROLLOUTS * SOCCER_EPOCHS * SOCCER_MINIBATCHES  # 4,096
SOCCER_S2_LR_CLONE = (1.5e-3, 8.0e-4)
SOCCER_S2_LR_ACTOR_INIT = 2.0e-4
SOCCER_S2_LR_ACTOR_MAX = 5.0e-4
SOCCER_S2_SYM_REG_WEIGHT = 0.08
WALK_BALL_LEAD_S = 0.35
SOCCER_GAMMA = 0.99
SOCCER_GAE_LAMBDA = 0.95
SOCCER_LR_ACTOR_INIT = 2.4e-4
SOCCER_LR_ACTOR_MIN = 8.0e-5
SOCCER_LR_ACTOR_MAX = 6.0e-4
SOCCER_LR_CRITIC = 3.0e-3
SOCCER_SOFT_KL = 0.06
SOCCER_HARD_KL = 0.35
SOCCER_REWARD_SCALE = 0.02
SOCCER_DEADLINE = 6000
GPU_CAP = 11264
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = 2 * 1024**3

# Capture-point & termination guards
SOCCER_FALL_HEIGHT_M = 0.45
SOCCER_NOM_HEIGHT_M = 0.755
SOCCER_FOOT_RADIUS_M = 0.09
SOCCER_SUCCESS_RADIUS_M = 0.65
SOCCER_GUARD = dict(
    root_min=SOCCER_FALL_HEIGHT_M,
    tilt_max=45.0,
    joint_excess=0.08,
    force_excess=0.05,
    unsupported_s=0.30,
    loco_residual_max_rad=1e-7,
    min_kick_hit_rate=0.75,
    min_kick_survival_rate=0.875,
    min_mean_ball_speed_mps=2.0,
    max_mean_target_dist_m=1.25,
)

# 11-episode independent CPU MuJoCo (iter=50/20) evaluation suite
# (name, mode_id, skill_idx, aim_deg, pre_cmd_3, post_cmd_3, abort_clip_t)
SOCCER_CPU_EVAL_MODES = (
    ("LOCO_WALK_FWD", SMODE_LOCO_PURE, 0, 0.0, (0.35, 0.0, 0.0), (0.35, 0.0, 0.0), -1),
    ("LOCO_WALK_TURN", SMODE_LOCO_PURE, 0, 0.0, (0.20, 0.0, 0.30), (0.20, 0.0, 0.30), -1),
    ("KICK_R_FWD_0", SMODE_KICK_STANCE, 0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_FWD_P10", SMODE_KICK_STANCE, 0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_FWD_M10", SMODE_KICK_STANCE, 0, -10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_L_FWD_0", SMODE_KICK_STANCE, 1, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_DIAG_0", SMODE_KICK_STANCE, 2, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_L_DIAG_0", SMODE_KICK_STANCE, 3, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_LAT_0", SMODE_KICK_STANCE, 4, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("HANDOFF_IN_MOTION", SMODE_KICK_FROM_WALK, 0, 0.0, (0.25, 0.0, 0.0), (0.25, 0.0, 0.0), -1),
    ("HANDOFF_MID_SWING_ABORT", SMODE_KICK_ABORT, 0, 0.0, (0.0, 0.0, 0.0), (0.15, 0.0, 0.0), 26),
)

# 12-episode bilaterally symmetric CPU MuJoCo (iter=50/20) evaluation suite for soccer-s2
SOCCER_S2_CPU_EVAL_MODES = (
    ("LOCO_WALK_FWD", SMODE_LOCO_PURE, 0, 0.0, (0.35, 0.0, 0.0), (0.35, 0.0, 0.0), -1),
    ("LOCO_WALK_TURN", SMODE_LOCO_PURE, 0, 0.0, (0.20, 0.0, 0.30), (0.20, 0.0, 0.30), -1),
    ("KICK_R_FWD_0", SMODE_KICK_STANCE, 0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_FWD_P10", SMODE_KICK_STANCE, 0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_FWD_M10", SMODE_KICK_STANCE, 0, -10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_L_FWD_0", SMODE_KICK_STANCE, 1, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_DIAG_0", SMODE_KICK_STANCE, 2, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_L_DIAG_0", SMODE_KICK_STANCE, 3, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_R_LAT_0", SMODE_KICK_STANCE, 4, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("KICK_L_LAT_0", SMODE_KICK_STANCE, 5, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1),
    ("HANDOFF_IN_MOTION", SMODE_KICK_FROM_WALK, 0, 0.0, (0.25, 0.0, 0.0), (0.25, 0.0, 0.0), -1),
    ("HANDOFF_MID_SWING_ABORT", SMODE_KICK_ABORT, 0, 0.0, (0.0, 0.0, 0.0), (0.15, 0.0, 0.0), 26),
)

# Exact bilateral Left <-> Right reflection tables (involution M(M(x)) == x) for 29-DoF G1 & 182D actor obs
MIRROR_J_PERM = np.array([
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12, 13, 14,
    22, 23, 24, 25, 26, 27, 28,
    15, 16, 17, 18, 19, 20, 21,
], dtype=np.int32)
MIRROR_J_SIGN = np.array([
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
], dtype=np.float32)


def _build_mirror_obs_tables():
    perm = np.arange(SOCCER_ACTOR_OBS_DIM, dtype=np.int32)
    sign = np.ones(SOCCER_ACTOR_OBS_DIM, dtype=np.float32)
    sign[0:3] = [1.0, -1.0, 1.0]    # linvel_pelvis
    sign[3:6] = [-1.0, 1.0, -1.0]   # gyro_pelvis
    sign[6:9] = [1.0, -1.0, 1.0]    # grav_pelvis
    sign[9:12] = [1.0, -1.0, -1.0]  # live_cmd (vx, -vy, -wz)
    for off in (12, 41, 70):        # q-default, qd, history
        perm[off : off + 29] = off + MIRROR_J_PERM
        sign[off : off + 29] = MIRROR_J_SIGN
    perm[99:101] = [100, 99]        # cos(ph_L) <-> cos(ph_R)
    perm[101:103] = [102, 101]      # sin(ph_L) <-> sin(ph_R)
    for off in (103, 132):          # q_err, qd_ref
        perm[off : off + 29] = off + MIRROR_J_PERM
        sign[off : off + 29] = MIRROR_J_SIGN
    sign[161:167] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]  # rot6d
    sign[167:170] = [1.0, -1.0, 1.0]  # ball_p_h
    sign[170:173] = [1.0, -1.0, 1.0]  # ball_v_h
    sign[173:175] = [-1.0, -1.0]      # aim, bearing
    sign[175] = -1.0                  # foot_sgn
    return perm, sign


MIRROR_OBS_PERM, MIRROR_OBS_SIGN = _build_mirror_obs_tables()


def mirror_actor_obs_np(a_obs, lp1_mean, lp1_std):
    """Exact Y-axis reflection of 182D actor observation (un-normalizes LP1 103D before reflection)."""
    a = np.asarray(a_obs, dtype=np.float32)
    m = np.asarray(lp1_mean, dtype=np.float32)
    s = np.asarray(lp1_std, dtype=np.float32)
    raw103 = a[..., :103] * s + m
    raw103_m = raw103[..., MIRROR_OBS_PERM[:103]] * MIRROR_OBS_SIGN[:103]
    norm103_m = (raw103_m - m) / s
    cmd_m = a[..., MIRROR_OBS_PERM[103:]] * MIRROR_OBS_SIGN[103:]
    return np.concatenate([norm103_m, cmd_m], axis=-1).astype(np.float32)


def mirror_action_np(z):
    return (np.asarray(z, dtype=np.float32)[..., MIRROR_J_PERM] * MIRROR_J_SIGN).astype(np.float32)


BALL_BODY_UNW_GEOMS = ("left_shin_ball", "right_shin_ball", "left_thigh", "right_thigh", "lm2_torso_guard")
BOOT_INSTEP_POS = "0.050 0 -0.002"
BOOT_INSTEP_SIZE = "0.090 0.038 0.026"
SHIN_BALL_FROMTO = "0.00 0 -0.03 0.00 0 -0.19"
SHIN_BALL_RADIUS = "0.040"


def need(ok, label):
    if not ok:
        raise RuntimeError("SOCCER_" + label)


def soccer_s1_contract():
    lib = km.build_kick_library()
    return dict(
        schema="IARL_SOCCER_TASK_GATED_KICK_PPO_V1",
        execution_revision="soccer_s1_optionA_mocap_faithful_6skill_v3",
        paper_reference="arXiv:2609.38852v1",
        branch=SOCCER_BRANCH,
        base_head=SOCCER_BASE,
        lp1_pin=dict(n.CM_LP1_PIN),
        arch=SOCCER_ARCH,
        actor_obs_dim=SOCCER_ACTOR_OBS_DIM,
        critic_obs_dim=SOCCER_CRITIC_OBS_DIM,
        cmd_skip_dim=SOCCER_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(SOCCER_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 4) for x in SOCCER_RES_CAP_RAD],
        res_ema_beta=SOCCER_RES_EMA_BETA,
        hard_zero_loco_gating=True,
        actor_loss_kick_masked=True,
        capture_point_potential_shaping=True,
        capture_point_gamma=SOCCER_GAMMA,
        ball_radius_m=BALL_RADIUS_M,
        ball_mass_kg=BALL_MASS_KG,
        ball_mass_verified=True,
        proximal_distal_kick_timing=True,
        boot_instep_collision_geom=True,
        anatomical_shin_ball_geom=True,
        auto_reset_on_done_in_collect=True,
        boot_instep_box_pos_size=[0.050, 0.0, -0.002, 0.090, 0.038, 0.026],
        shin_ball_capsule_z_r=[-0.03, -0.19, 0.040],
        ball_foot_solref=BALL_FOOT_SOLREF,
        ball_floor_solref=BALL_FLOOR_SOLREF,
        target_dist_m=TARGET_DIST_M,
        aim_range_deg=AIM_RANGE_DEG,
        ball_jitter_xy_m=BALL_JITTER_XY_M,
        ball_obs_noise_xy_m=BALL_OBS_NOISE_XY_M,
        skill_names=list(lib["skill_names"]),
        skill_bearings_deg=[float(c["nominal_bearing_deg"]) for c in lib["clips"]],
        skill_ball_nom_pos=[[round(float(v), 4) for v in c["ball_nom_pos"]] for c in lib["clips"]],
        clip_len=km.CLIP_LEN,
        clip_milestones=[km.CLIP_STRIKE_START, km.CLIP_IMPACT_FRAME, km.CLIP_STRIKE_END, km.CLIP_RECOVERY_END],
        modes=list(SOCCER_MODE_NAMES),
        mode_fractions=list(SOCCER_MODE_FRACTIONS),
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=SOCCER_ROLLOUTS,
        critic_warmup_rollouts=SOCCER_CRITIC_WARMUP_ROLLOUTS,
        actor_coldstart_two_rollout_ramp=[0.30, 0.65],
        training_transitions_cap=SOCCER_TRANSITIONS,
        optimizer_updates_cap=SOCCER_MAX_ADAM,
        lr_actor_init=SOCCER_LR_ACTOR_INIT,
        lr_actor_max=SOCCER_LR_ACTOR_MAX,
        adaptive_kl_band=[0.020, 0.036],
        hard_kl=SOCCER_HARD_KL,
        mjx_solver_iterations=12,
        mjx_solver_ls_iterations=10,
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        cpu_eval_modes=[m[0] for m in SOCCER_CPU_EVAL_MODES],
        guard=dict(SOCCER_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def soccer_s1_contract_sha():
    return h.sha(h.canonical(soccer_s1_contract()))


def soccer_s2_contract():
    c = dict(soccer_s1_contract())
    c.update(
        execution_revision="soccer_s2_bilateral_sym_directional_v1",
        parent_s1_slot_sha256=SOCCER_S1_SLOT_SHA,
        parent_s1_final_sha256=SOCCER_S1_FINAL_SHA,
        warm_start_from="policy_SOCCER_S1_FINAL.npz",
        random_init_lp1_phase=True,
        mirror_clone_rollouts=SOCCER_S2_MIRROR_CLONE_ROLLOUTS,
        mirror_clone_lr=list(SOCCER_S2_LR_CLONE),
        critic_warmup_rollouts=SOCCER_S2_CRITIC_WARMUP_ROLLOUTS,
        sym_reg_weight=SOCCER_S2_SYM_REG_WEIGHT,
        directional_ball_vel_weights=[0.20, 0.80],
        multiscale_target_kernels_m=[1.8, 0.75],
        target_reward_weights=[8.0, 12.0],
        cp_shaping_weight=4.0,
        impact_track_mod=0.55,
        walk_ball_lead_s=WALK_BALL_LEAD_S,
        rollouts=SOCCER_S2_ROLLOUTS,
        training_transitions_cap=SOCCER_S2_TRANSITIONS,
        optimizer_updates_cap=SOCCER_S2_MAX_ADAM,
        lr_actor_init=SOCCER_S2_LR_ACTOR_INIT,
        lr_actor_max=SOCCER_S2_LR_ACTOR_MAX,
        adaptive_kl_band=[0.018, 0.034],
        cpu_eval_modes=[m[0] for m in SOCCER_S2_CPU_EVAL_MODES],
        runtime_authorized=False,
    )
    return c


@functools.lru_cache(maxsize=1)
def soccer_s2_contract_sha():
    return h.sha(h.canonical(soccer_s2_contract()))


def phase_contract(phase):
    if phase == SOCCER_S1_PHASE:
        return soccer_s1_contract()
    if phase == SOCCER_S2_PHASE:
        return soccer_s2_contract()
    need(False, "UNKNOWN_PHASE_" + str(phase))


def phase_sha(phase):
    if phase == SOCCER_S1_PHASE:
        return soccer_s1_contract_sha()
    if phase == SOCCER_S2_PHASE:
        return soccer_s2_contract_sha()
    need(False, "UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == SOCCER_S1_PHASE:
        return SOCCER_S1_PERMISSION
    if phase == SOCCER_S2_PHASE:
        return SOCCER_S2_PERMISSION
    need(False, "UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    need(len(head) == 40 and all(c in "0123456789abcdef" for c in head), "HEAD_FORMAT")
    need(n.git(n.ROOT, "rev-parse", "HEAD") == head and n.git(n.ROOT, "branch", "--show-current") == SOCCER_BRANCH, "BRANCH_HEAD")
    need(not n.git(n.ROOT, "status", "--porcelain", "--untracked-files=normal"), "DIRTY_WORKTREE")
    need(n.git(n.ROOT, "merge-base", SOCCER_BASE, head) == SOCCER_BASE, "ANCESTRY")
    for rel in (
        "research/soccer/__init__.py",
        "research/soccer/kick_motions.py",
        "research/soccer/soccer_kick.py",
        "research/soccer/launch_soccer.sh",
        "research/soccer/render_soccer_videos.py",
        "research/cmul/native_eval.py",
        "research/cmul/host_audit.py",
        "research/cmul/host_plan.json",
        "research/cmul/cm3.py",
    ):
        p = n.ROOT / rel
        need(p.is_file() and n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", f"HEAD:{rel}"), "SOURCE_FILE_" + p.name)


# ---------------------------------------------------------------------------
# Pure-NumPy Task-Gating, Observation, Network, Capture-Point & Contact Kernels
# ---------------------------------------------------------------------------

def kick_gate_and_phase_np(step_t: int, k_start: int, k_end_kick: int, ramp_steps: int, lib: dict, skill_idx: int):
    """Exact Eq. 2 hard-zero residual gate + clip frame & phase indicators."""
    t = int(step_t)
    ks = int(k_start)
    ke = int(k_end_kick)
    rs = max(1, int(ramp_steps))
    if t < ks:
        return 0.0, False, 0, False, False, False
    clip_t = min(max(0, t - ks), int(lib["n_frames"]) - 1)
    if t < ke:
        g_act = 1.0
        kick_on = True
    elif t < ke + rs:
        u = float(t - ke + 1) / float(rs)
        g_act = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, u))))
        kick_on = True
    else:
        g_act = 0.0
        kick_on = False
    s_st = int(lib["strike_start"][skill_idx])
    s_en = int(lib["strike_end"][skill_idx])
    in_strike = (t >= ks) and (t < ke) and (s_st <= clip_t < s_en)
    in_recovery = (t >= ks) and (t < ke + rs) and (clip_t >= s_en)
    post_trigger = (t >= ks) and (clip_t >= s_st)
    return float(g_act), bool(kick_on), int(clip_t), bool(in_strike), bool(in_recovery), bool(post_trigger)


def compute_capture_point_phi_np(pelvis_pos, pelvis_vel_w, foot_l_xy, foot_r_xy, f_fl, f_fr):
    """Exact Capture-Point balance potential Phi(s) in [0, 1] (balance_potential.py, Eq. 5)."""
    com_z = max(float(pelvis_pos[2]), 1e-3)
    omega = math.sqrt(com_z / 9.81)
    xi = np.asarray(pelvis_pos[:2], dtype=np.float64) + np.asarray(pelvis_vel_w[:2], dtype=np.float64) * omega
    c_l = 1.0 if float(f_fl) > 1.0 else 0.0
    c_r = 1.0 if float(f_fr) > 1.0 else 0.0
    n_c = c_l + c_r
    fl = np.asarray(foot_l_xy[:2], dtype=np.float64)
    fr = np.asarray(foot_r_xy[:2], dtype=np.float64)
    if n_c > 0.5:
        center = (c_l * fl + c_r * fr) / n_c
    else:
        center = 0.5 * (fl + fr)
    half_span = 0.5 * float(np.linalg.norm(fl - fr))
    if n_c >= 1.5:
        r_sup = SOCCER_FOOT_RADIUS_M + half_span
    elif n_c <= 0.5:
        r_sup = 0.5 * SOCCER_FOOT_RADIUS_M
    else:
        r_sup = SOCCER_FOOT_RADIUS_M
    d = float(np.linalg.norm(xi - center))
    balance = math.exp(-d / max(r_sup, 1e-3))
    height = float(np.clip((float(pelvis_pos[2]) - SOCCER_FALL_HEIGHT_M) / (SOCCER_NOM_HEIGHT_M - SOCCER_FALL_HEIGHT_M), 0.0, 1.0))
    return float(balance * height)


def build_soccer_actor_obs_np(
    obs_103, lp1_mean, lp1_std, kick_on: bool, clip_t: int, skill_idx: int, aim_rad: float,
    in_strike: bool, in_recovery: bool, q29, pelvis_pos, yaw: float,
    ball_pos_w, ball_vel_w, lib: dict, ball_noise_xy=(0.0, 0.0),
):
    """Build 182D task-gated actor observation (103D LP1 + 79D kick cmd_skip; Sec. III-A masked in LOCO)."""
    norm_103 = (np.asarray(obs_103, dtype=np.float32) - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    m_f = 1.0 if bool(kick_on) else 0.0
    s = int(skill_idx)
    t_c = min(max(0, int(clip_t)), int(lib["n_frames"]) - 1)
    q_err = (lib["q_ref"][s, t_c] - np.asarray(q29, dtype=np.float32)) * m_f
    qd_ref = (0.1 * lib["qd_ref"][s, t_c]) * m_f
    rot6d = lib["root_rot6d"][s, t_c] * m_f

    cy, sy = math.cos(float(yaw)), math.sin(float(yaw))
    bp = np.asarray(ball_pos_w, dtype=np.float64)
    bv = np.asarray(ball_vel_w, dtype=np.float64)
    pel = np.asarray(pelvis_pos, dtype=np.float64)
    rel_p = bp - pel
    bx_h = cy * rel_p[0] + sy * rel_p[1] + float(ball_noise_xy[0])
    by_h = -sy * rel_p[0] + cy * rel_p[1] + float(ball_noise_xy[1])
    bz_h = rel_p[2]
    ball_p_h = np.array([bx_h, by_h, bz_h], dtype=np.float32) * m_f
    bvx_h = (cy * bv[0] + sy * bv[1]) / 5.0
    bvy_h = (-sy * bv[0] + cy * bv[1]) / 5.0
    bvz_h = bv[2] / 5.0
    ball_v_h = np.array([bvx_h, bvy_h, bvz_h], dtype=np.float32) * m_f

    aim_cmd = np.array([
        float(aim_rad) / (math.pi / 4.0),
        float(lib["nominal_bearing_rad"][s]) / (math.pi / 2.0),
    ], dtype=np.float32) * m_f
    foot_sgn = np.array([(1.0 if int(lib["kick_foot_is_left"][s]) > 0 else -1.0) * m_f], dtype=np.float32)
    prog = float(t_c) / float(max(1, int(lib["n_frames"]) - 1))
    phase_cues = np.array([
        math.sin(math.pi * prog),
        math.cos(math.pi * prog),
        1.0 if in_strike else 0.0,
        1.0 if in_recovery else 0.0,
    ], dtype=np.float32) * m_f
    mode_oh = np.array([1.0 - m_f, m_f], dtype=np.float32)  # NEVER masked (Sec. III-A)

    cmd_79 = np.concatenate([q_err, qd_ref, rot6d, ball_p_h, ball_v_h, aim_cmd, foot_sgn, phase_cues, mode_oh])
    return np.concatenate([norm_103, cmd_79]).astype(np.float32)


def init_soccer_params_np(seed: int = 26093885):
    rng = np.random.default_rng(seed)

    def _lin(din, dout, scale):
        w = rng.normal(0.0, scale / math.sqrt(din), size=(din, dout)).astype(np.float32)
        return dict(w=w, b=np.zeros(dout, dtype=np.float32))

    pol = dict(
        layers={
            "0": _lin(SOCCER_ACTOR_OBS_DIM, SOCCER_HIDDEN_DIMS[0], math.sqrt(2.0)),
            "1": _lin(SOCCER_HIDDEN_DIMS[0] + SOCCER_CMD_DIM, SOCCER_HIDDEN_DIMS[1], math.sqrt(2.0)),
            "2": dict(
                w=np.zeros((SOCCER_HIDDEN_DIMS[1] + SOCCER_CMD_DIM, ACTION_DIM), dtype=np.float32),
                b=np.zeros(ACTION_DIM, dtype=np.float32),
            ),
        },
        log_std=SOCCER_INIT_LOG_STD.astype(np.float32).copy(),
    )
    val = {
        "0": _lin(SOCCER_CRITIC_OBS_DIM, SOCCER_HIDDEN_DIMS[0], math.sqrt(2.0)),
        "1": _lin(SOCCER_HIDDEN_DIMS[0], SOCCER_HIDDEN_DIMS[1], math.sqrt(2.0)),
        "2": _lin(SOCCER_HIDDEN_DIMS[1], 1, 1.0),
    }
    return dict(policy=pol, value=val)


def soccer_actor_np(policy_params, actor_obs_182):
    x = np.asarray(actor_obs_182, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), SOCCER_LOG_STD_MIN, SOCCER_LOG_STD_MAX)
    return mu, ls.astype(np.float32)


def soccer_apply_gated_action_np(base_raw, z_act, g_act: float, default, lim, prev_dq):
    """Eq. 2 hard-zero gated residual over frozen LP1: g_act==0.0 yields exact 0.000000 residual."""
    dq_raw = SOCCER_RES_CAP_RAD.astype(np.float64) * np.tanh(np.asarray(z_act, dtype=np.float64))
    dq_ema = SOCCER_RES_EMA_BETA * dq_raw + (1.0 - SOCCER_RES_EMA_BETA) * np.asarray(prev_dq, dtype=np.float64)
    delta_q = float(g_act) * dq_ema
    base = np.asarray(default, dtype=np.float64) + 0.5 * np.asarray(base_raw, dtype=np.float64)
    target = np.clip(base + delta_q, lim[:, 0], lim[:, 1])
    effective = ((target - np.asarray(default, dtype=np.float64)) / 0.5).astype(np.float32)
    return target, effective, delta_q.astype(np.float32)


def load_soccer_checkpoint_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == SOCCER_ARCH, "CKPT_ARCH")
        shapes = (
            (SOCCER_ACTOR_OBS_DIM, SOCCER_HIDDEN_DIMS[0]),
            (SOCCER_HIDDEN_DIMS[0] + SOCCER_CMD_DIM, SOCCER_HIDDEN_DIMS[1]),
            (SOCCER_HIDDEN_DIMS[1] + SOCCER_CMD_DIM, ACTION_DIM),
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


def mjx_soccer_contacts(
    xp, geom, address, dim, dist, margin, efc_force,
    ball_gid, lf_gid, rf_gid, floor_gid, lfi_gid=-1, rfi_gid=-1,
):
    """Exact pyramidal condim=1/3/4 normal force decoder for FIFA ball <-> feet/body & floor <-> feet."""
    g0 = geom[:, 0]
    g1 = geom[:, 1]
    active = (address >= 0) & (dist < margin) & (g0 >= 0) & (g1 >= 0)
    efc_len = efc_force.shape[0]
    idx = xp.maximum(address, 0)
    a0 = xp.minimum(idx, efc_len - 1)
    a1 = xp.minimum(idx + 1, efc_len - 1)
    a2 = xp.minimum(idx + 2, efc_len - 1)
    a3 = xp.minimum(idx + 3, efc_len - 1)
    a4 = xp.minimum(idx + 4, efc_len - 1)
    a5 = xp.minimum(idx + 5, efc_len - 1)
    f1 = xp.maximum(efc_force[a0], 0.0)
    f3 = xp.maximum(efc_force[a0], 0.0) + xp.maximum(efc_force[a1], 0.0) + xp.maximum(efc_force[a2], 0.0) + xp.maximum(efc_force[a3], 0.0)
    f4 = f3 + xp.maximum(efc_force[a4], 0.0) + xp.maximum(efc_force[a5], 0.0)
    valid_dim = (dim == 1) | (dim == 3) | (dim == 4)
    normal_f = xp.where(active & (dim == 4), f4, xp.where(active & (dim == 3), f3, xp.where(active & (dim == 1), f1, 0.0)))
    ok = xp.all(xp.isfinite(efc_force)) & xp.all((~active) | valid_dim)

    is_ball = (g0 == ball_gid) | (g1 == ball_gid)
    is_lf_sole = (g0 == lf_gid) | (g1 == lf_gid)
    is_rf_sole = (g0 == rf_gid) | (g1 == rf_gid)
    is_lf_kick = is_lf_sole | (g0 == lfi_gid) | (g1 == lfi_gid)
    is_rf_kick = is_rf_sole | (g0 == rfi_gid) | (g1 == rfi_gid)
    is_floor = (g0 == floor_gid) | (g1 == floor_gid)

    f_ball_l = xp.sum(xp.where(active & is_ball & is_lf_kick, normal_f, 0.0))
    f_ball_r = xp.sum(xp.where(active & is_ball & is_rf_kick, normal_f, 0.0))
    f_ball_unw = xp.sum(xp.where(active & is_ball & (~is_lf_kick) & (~is_rf_kick) & (~is_floor), normal_f, 0.0))
    f_fl = xp.sum(xp.where(active & is_floor & is_lf_sole, normal_f, 0.0))
    f_fr = xp.sum(xp.where(active & is_floor & is_rf_sole, normal_f, 0.0))
    f_self = xp.sum(xp.where(active & (~is_ball) & (~is_floor), normal_f, 0.0))
    sup = (f_fl > 1.0).astype(xp.int32) + (f_fr > 1.0).astype(xp.int32)
    return f_ball_l, f_ball_r, f_ball_unw, f_fl, f_fr, f_self, sup, ok


def make_soccer_env_specs(n_envs: int = N_ENVS):
    """Balanced 4-mode task assignment covering stance kick, in-motion handoff, mid-swing abort, and pure loco."""
    counts = [int(round(f * n_envs)) for f in SOCCER_MODE_FRACTIONS]
    counts[-1] = n_envs - sum(counts[:-1])
    modes = np.empty(n_envs, dtype=np.int32)
    skills = np.empty(n_envs, dtype=np.int32)
    pos = 0
    for m_id, cnt in enumerate(counts):
        modes[pos : pos + cnt] = m_id
        for j in range(cnt):
            skills[pos + j] = j % km.N_KICK_SKILLS
        pos += cnt
    return modes, skills


def soccer_cpu_eval_disposition(rows, *, phase: str = SOCCER_S1_PHASE):
    modes_spec = SOCCER_S2_CPU_EVAL_MODES if phase == SOCCER_S2_PHASE else SOCCER_CPU_EVAL_MODES
    pass_lbl = "SOCCER_S2_PASS_REVIEW" if phase == SOCCER_S2_PHASE else "SOCCER_S1_PASS_REVIEW"
    hold_lbl = "HOLD_SOCCER_S2" if phase == SOCCER_S2_PHASE else "HOLD_SOCCER_S1"
    by = {r["mode"]: r for r in rows}
    req = tuple(m[0] for m in modes_spec)
    if not all(k in by for k in req):
        return hold_lbl
    # 1. Pure locomotion hard-zero guarantee + abort survival
    for m_loco in ("LOCO_WALK_FWD", "LOCO_WALK_TURN"):
        if (not by[m_loco]["survived"]) or (by[m_loco]["residual_max_abs_rad"] > SOCCER_GUARD["loco_residual_max_rad"]):
            return hold_lbl
    if not by["HANDOFF_MID_SWING_ABORT"]["survived"]:
        return hold_lbl

    # 2. Multi-directional kicks + in-motion handoff performance
    kick_modes = [m[0] for m in modes_spec if m[1] in (SMODE_KICK_STANCE, SMODE_KICK_FROM_WALK)]
    k_rows = [by[k] for k in kick_modes]
    surv_rate = float(np.mean([1.0 if r["survived"] else 0.0 for r in k_rows]))
    hit_rows = [r for r in k_rows if r["has_kicked"]]
    hit_rate = float(len(hit_rows) / max(1, len(k_rows)))
    mean_spd = float(np.mean([r["ball_peak_speed_mps"] for r in hit_rows])) if hit_rows else 0.0
    mean_dist = float(np.mean([r["min_target_dist_m"] for r in hit_rows])) if hit_rows else 999.0
    bilateral_ok = (
        by["KICK_R_FWD_0"]["survived"] and by["KICK_R_FWD_0"]["has_kicked"]
        and by["KICK_L_FWD_0"]["survived"] and by["KICK_L_FWD_0"]["has_kicked"]
    )
    ok = (
        surv_rate >= SOCCER_GUARD["min_kick_survival_rate"]
        and hit_rate >= SOCCER_GUARD["min_kick_hit_rate"]
        and mean_spd >= SOCCER_GUARD["min_mean_ball_speed_mps"]
        and mean_dist <= SOCCER_GUARD["max_mean_target_dist_m"]
        and bilateral_ok
    )
    return pass_lbl if ok else hold_lbl


# ---------------------------------------------------------------------------
# MuJoCo XML Builder (Untouched LP1 G1 + Free 6-DOF FIFA Soccer Ball, nq=43, nv=41)
# ---------------------------------------------------------------------------

def build_soccer_xml_blobs(args, plan, *, presence: bool = True):
    """Build soccer_robot.xml & soccer_scene.xml preserving 100% of LP1 G1 physics."""
    _, compiled, meshes, variants = n.cm_inputs(args, plan)
    rob = ET.fromstring(variants["no_object"]["cm2_robot.xml"])
    scn = ET.fromstring(variants["no_object"]["cm2_scene.xml"])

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

    # Cross-check exact G1 kinematic tree parity before adding ball!
    km.G1KinematicTree().verify_matches_xml(ET.tostring(rob, encoding="utf-8"))

    if presence:
        lib = km.build_kick_library()
        b0 = lib["ball_nom_pos"][0]
        ball_qpos_str = f"{b0[0]:.6f} {b0[1]:.6f} {BALL_RADIUS_M:.6f} 1 0 0 0"
        for k_el in list(rob.findall(".//keyframe/key")) + list(scn.findall(".//keyframe/key")):
            if k_el.get("qpos"):
                k_el.set("qpos", k_el.get("qpos").strip() + " " + ball_qpos_str)
            if k_el.get("qvel"):
                k_el.set("qvel", k_el.get("qvel").strip() + " 0 0 0 0 0 0")

        ball_body = ET.SubElement(wb, "body", dict(
            name="soccer_ball_body",
            pos=f"{b0[0]:.6f} {b0[1]:.6f} {BALL_RADIUS_M:.6f}",
        ))
        ET.SubElement(ball_body, "freejoint", dict(name="soccer_ball_free"))
        ET.SubElement(ball_body, "geom", dict(
            name="soccer_ball", type="sphere", size=f"{BALL_RADIUS_M:.4f}",
            mass=f"{BALL_MASS_KG:.4f}", contype="0", conaffinity="0",
            rgba="0.96 0.96 0.96 1.0",
        ))
        # Massless visual soccer bands (density="0", group="2", zero mass/inertia/collision cost!)
        ET.SubElement(ball_body, "geom", dict(
            name="soccer_ball_stripe_x", type="cylinder", size="0.042 0.106",
            euler="0 1.5708 0", group="2", density="0", contype="0", conaffinity="0",
            rgba="0.12 0.14 0.18 1.0",
        ))
        ET.SubElement(ball_body, "geom", dict(
            name="soccer_ball_stripe_z", type="cylinder", size="0.042 0.106",
            group="2", density="0", contype="0", conaffinity="0",
            rgba="0.12 0.14 0.18 1.0",
        ))

        # Massless boot-instep & anatomical ball-only shin geoms (density="0", group="3", zero LP1 impact!)
        # Existing G1 left_foot/right_foot (1.6 cm sole) and left_shin/right_shin (r=8 cm) remain 100% untouched.
        for side in ("left", "right"):
            b_ankle = rob.find(f".//body[@name='{side}_ankle_roll_link']")
            b_knee = rob.find(f".//body[@name='{side}_knee_link']")
            need(b_ankle is not None and b_knee is not None, f"MISSING_LEG_BODY_{side}")
            ET.SubElement(b_ankle, "geom", dict(
                name=f"{side}_foot_instep", type="box", pos=BOOT_INSTEP_POS, size=BOOT_INSTEP_SIZE,
                group="3", density="0", contype="0", conaffinity="0", rgba="0.2 0.6 0.2 0.3",
            ))
            ET.SubElement(b_knee, "geom", dict(
                name=f"{side}_shin_ball", type="capsule", fromto=SHIN_BALL_FROMTO, size=SHIN_BALL_RADIUS,
                group="3", density="0", contype="0", conaffinity="0", rgba="0.8 0.3 0.15 0.15",
            ))

        if contact is None:
            contact = ET.SubElement(rob, "contact")
        ET.SubElement(contact, "pair", dict(
            name="soccer_ball_floor", geom1="soccer_ball", geom2="floor",
            condim="3", friction=BALL_FLOOR_FRICTION, solref=BALL_FLOOR_SOLREF, margin="0", gap="0",
        ))
        for fname in ("left_foot", "right_foot", "left_foot_instep", "right_foot_instep"):
            ET.SubElement(contact, "pair", dict(
                name=f"soccer_ball_{fname}", geom1="soccer_ball", geom2=fname,
                condim="3", friction=BALL_FOOT_FRICTION, solref=BALL_FOOT_SOLREF,
                solimp=BALL_FOOT_SOLIMP, margin="0", gap="0",
            ))
        for gname in BALL_BODY_UNW_GEOMS:
            ET.SubElement(contact, "pair", dict(
                name=f"soccer_ball_{gname}", geom1="soccer_ball", geom2=gname,
                condim="3", friction="0.55 0.55 0.005 0.0001 0.0001", solref="0.02 0.80", margin="0", gap="0",
            ))

    for inc in scn.findall("include"):
        if inc.get("file") == "cm2_robot.xml":
            inc.set("file", "soccer_robot.xml")
    return ET.tostring(rob, encoding="utf-8"), ET.tostring(scn, encoding="utf-8"), compiled


def _dry_compile_soccer_xml(args, plan):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "PLAN_MUJOCO_VERSION")
    out = {}
    rob_masses = {}
    with tempfile.TemporaryDirectory(prefix="soccer_xml_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("ball" if presence else "no_ball")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_soccer_xml_blobs(args, plan, presence=presence)
            (sub / "soccer_robot.xml").write_bytes(rob_b)
            (sub / "soccer_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "soccer_scene.xml"))
            exp_nq, exp_nv = (43, 41) if presence else (36, 35)
            need(int(m.nq) == exp_nq and int(m.nv) == exp_nv and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            if presence:
                ball_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_free")
                ball_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "soccer_ball_body")
                need(ball_jid >= 0 and ball_bid >= 0, "PLAN_BALL_FREEJOINT")
                for gnm in ("soccer_ball", "left_foot_instep", "right_foot_instep", "left_shin_ball", "right_shin_ball"):
                    need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gnm) >= 0, f"PLAN_GEOM_{gnm}")
                need(int(m.jnt_qposadr[ball_jid]) == 36 and int(m.jnt_dofadr[ball_jid]) == 35, "PLAN_BALL_ADR")
                ball_m = float(m.body_mass[ball_bid])
                need(abs(ball_m - BALL_MASS_KG) < 1e-4, f"PLAN_BALL_MASS_{ball_m:.4f}")
                rob_masses["ball"] = float(np.sum(m.body_mass)) - ball_m
            else:
                rob_masses["no_ball"] = float(np.sum(m.body_mass))
            out["ball" if presence else "no_ball"] = dict(
                nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nmocap=int(m.nmocap),
                **(dict(ball_mass_kg=round(float(m.body_mass[ball_bid]), 6)) if presence else {}),
            )
    need(abs(rob_masses["ball"] - rob_masses["no_ball"]) < 1e-6, "PLAN_ROBOT_MASS_INVARIANCE")
    return out


# ---------------------------------------------------------------------------
# Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Evaluation
# ---------------------------------------------------------------------------

def soccer_cpu_contacts(mj, model, data, ball_gid, lf_gid, rf_gid, floor_gid, lfi_gid=-1, rfi_gid=-1):
    f_bl = f_br = f_bunw = f_fl = f_fr = f_self = 0.0
    has_bl = has_br = False
    w = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if ball_gid >= 0 and (g1 == ball_gid or g2 == ball_gid):
            other = g2 if g1 == ball_gid else g1
            if other == lf_gid or (lfi_gid >= 0 and other == lfi_gid):
                has_bl = True
            elif other == rf_gid or (rfi_gid >= 0 and other == rfi_gid):
                has_br = True
        mj.mj_contactForce(model, data, i, w)
        fn = float(max(0.0, w[0]))
        if fn <= 0.0:
            continue
        if ball_gid >= 0 and (g1 == ball_gid or g2 == ball_gid):
            other = g2 if g1 == ball_gid else g1
            if other == lf_gid or (lfi_gid >= 0 and other == lfi_gid):
                f_bl += fn
            elif other == rf_gid or (rfi_gid >= 0 and other == rfi_gid):
                f_br += fn
            elif other != floor_gid:
                f_bunw += fn
        elif g1 == floor_gid or g2 == floor_gid:
            other = g2 if g1 == floor_gid else g1
            if other == lf_gid:
                f_fl += fn
            elif other == rf_gid:
                f_fr += fn
        else:
            f_self += fn
    sup = (1 if f_fl > 1.0 else 0) + (1 if f_fr > 1.0 else 0)
    return f_bl, f_br, f_bunw, f_fl, f_fr, f_self, sup, has_bl, has_br


def compile_soccer_cpu_eval(args, plan, ep, *, presence: bool = True):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_EVAL_MUJOCO_VERSION")
    rob_b, scn_b, c = build_soccer_xml_blobs(args, plan, presence=presence)
    (ep / "soccer_robot.xml").write_bytes(rob_b)
    (ep / "soccer_scene.xml").write_bytes(scn_b)
    model = mujoco.MjModel.from_xml_path(str(ep / "soccer_scene.xml"))
    model.opt.iterations = 50
    model.opt.ls_iterations = 20
    ids = dict(
        ball=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "soccer_ball") if presence else -1,
        left_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        left_foot_instep=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_instep") if presence else -1,
        right_foot_instep=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_instep") if presence else -1,
        floor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
        l_ankle_body=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"),
        r_ankle_body=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"),
    )
    if presence:
        need(ids["left_foot_instep"] >= 0 and ids["right_foot_instep"] >= 0, "CPU_EVAL_INSTEP_GIDS")
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_soccer_cpu_eval_episode(args, plan, ep, lp1_mat, soccer_policy, mode_spec, *, lib=None, is_s2: bool = False):
    """Run one deterministic CPU MuJoCo 3.2.7 (iter=50/20) evaluation episode."""
    if lib is None:
        lib = km.build_kick_library(getattr(args, "motion_npz_dir", None))
    mode_name, mode_id, skill_idx, aim_deg, pre_cmd, post_cmd, abort_clip_t = mode_spec
    aim_rad = math.radians(float(aim_deg))
    mj, model, ids, lim, eff = compile_soccer_cpu_eval(args, plan, ep, presence=True)
    data = mj.MjData(model)
    data.qpos[:36] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0

    k_start = (HORIZON + 10) if mode_id == SMODE_LOCO_PURE else (KICK_START_WALK if mode_id == SMODE_KICK_FROM_WALK else KICK_START_STANCE)
    ramp_steps = KICK_ABORT_RAMP_STEPS if mode_id == SMODE_KICK_ABORT else KICK_RAMP_OUT_STEPS
    k_end_kick = (k_start + int(abort_clip_t)) if (mode_id == SMODE_KICK_ABORT and abort_clip_t > 0) else (k_start + int(lib["n_frames"]))

    anchor_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], dtype=np.float64).copy()
    anchor_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    def _spawn_ball_for_anchor(axy, ayaw):
        bn = lib["ball_nom_pos"][skill_idx]
        ca, sa = math.cos(ayaw), math.sin(ayaw)
        bx = float(axy[0]) + ca * float(bn[0]) - sa * float(bn[1])
        by = float(axy[1]) + sa * float(bn[0]) + ca * float(bn[1])
        bpos = np.array([bx, by, BALL_RADIUS_M], dtype=np.float64)
        tot_ang = ayaw + float(lib["nominal_bearing_rad"][skill_idx]) + aim_rad
        tgt = bpos[:2] + TARGET_DIST_M * np.array([math.cos(tot_ang), math.sin(tot_ang)], dtype=np.float64)
        return bpos, tgt

    if mode_id in (SMODE_KICK_STANCE, SMODE_KICK_ABORT):
        ball_spawn, target_xy = _spawn_ball_for_anchor(anchor_xy, anchor_yaw)
    else:
        ball_spawn = BALL_PARK_POS.copy()
        target_xy = BALL_PARK_POS[:2] + np.array([TARGET_DIST_M, 0.0])

    data.qpos[36:39] = ball_spawn
    data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    lp1_mean = lp1_mat["norm"]["mean"]["state"]
    lp1_std = lp1_mat["norm"]["std"]["state"]
    default = lp1_mat["default"]
    kick_is_left = bool(int(lib["kick_foot_is_left"][skill_idx]) > 0)

    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)

    unst = 0
    end_reason = "HORIZON"
    ctrl_done = 0
    foot_contact_ever = False
    has_kicked = False
    max_ball_speed = 0.0
    min_tgt_dist = float(np.linalg.norm(ball_spawn[:2] - target_xy))
    ball_kick_f_peak = 0.0
    ball_weak_f_peak = 0.0
    foot_f_peak = 0.0
    self_f_peak = 0.0
    tilt_peak = 0.0
    rz_min = 10.0
    residual_max_abs = 0.0
    loco_vx_list = []
    launch_dir_err_deg = None

    for k in range(HORIZON):
        if mode_id == SMODE_KICK_FROM_WALK and k == k_start:
            anchor_xy = data.qpos[:2].copy()
            anchor_yaw = n.cm_yaw(data.qpos[3:7])
            if is_s2:
                x_lead = WALK_BALL_LEAD_S * max(0.0, float(pre_cmd[0]))
                anchor_xy = anchor_xy + np.array([math.cos(anchor_yaw) * x_lead, math.sin(anchor_yaw) * x_lead], dtype=np.float64)
            ball_spawn, target_xy = _spawn_ball_for_anchor(anchor_xy, anchor_yaw)
            data.qpos[36:39] = ball_spawn
            data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
            data.qvel[35:41] = 0.0
            mj.mj_forward(model, data)
            min_tgt_dist = float(np.linalg.norm(ball_spawn[:2] - target_xy))

        g_act, kick_on, clip_t, in_strike, in_rec, _ = kick_gate_and_phase_np(
            k, k_start, k_end_kick, ramp_steps, lib, skill_idx
        )
        live_cmd = np.zeros(3, dtype=np.float32) if kick_on else np.asarray(pre_cmd if k < k_start else post_cmd, dtype=np.float32)

        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=live_cmd)
        base_raw = lp1_mat["act"](obs_103)
        yaw = n.cm_yaw(data.qpos[3:7])
        pelvis_pos = data.qpos[:3].copy()

        actor_obs = build_soccer_actor_obs_np(
            obs_103, lp1_mean, lp1_std, kick_on, clip_t, skill_idx, aim_rad,
            in_strike, in_rec, data.qpos[7:36], pelvis_pos, yaw,
            data.qpos[36:39], data.qvel[35:38], lib,
        )
        mu, _ = soccer_actor_np(soccer_policy, actor_obs)
        target, effective, delta_q = soccer_apply_gated_action_np(base_raw, mu, g_act, default, lim, prev_dq)
        prev_dq = delta_q.copy()
        residual_max_abs = max(residual_max_abs, float(np.max(np.abs(delta_q))))

        term = None
        sub_fk = 0.0
        sub_fw = 0.0
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            f_bl, f_br, f_bunw, f_fl, f_fr, f_self, sup, _, _ = soccer_cpu_contacts(
                mj, model, data, ids["ball"], ids["left_foot"], ids["right_foot"], ids["floor"],
                ids["left_foot_instep"], ids["right_foot_instep"],
            )
            f_kick = f_bl if kick_is_left else f_br
            f_weak = f_br if kick_is_left else f_bl
            sub_fk = max(sub_fk, f_kick)
            sub_fw = max(sub_fw, f_weak)
            ball_kick_f_peak = max(ball_kick_f_peak, f_kick)
            ball_weak_f_peak = max(ball_weak_f_peak, f_weak)
            foot_f_peak = max(foot_f_peak, f_fl, f_fr)
            self_f_peak = max(self_f_peak, f_self)
            tilt = n.tilt_deg(data.qpos[3:7])
            tilt_peak = max(tilt_peak, tilt)
            rz = float(data.qpos[2])
            rz_min = min(rz_min, rz)
            unst = 0 if sup > 0 else unst + 1
            jex = float(max(0.0, np.max(lim[:, 0] - data.qpos[7:36]), np.max(data.qpos[7:36] - lim[:, 1])))
            fex = float(max(0.0, np.max(np.abs(data.qfrc_actuator[6:35]) - eff)))
            if (not np.isfinite(data.qpos).all()) or (not np.isfinite(data.qvel).all()):
                term = "NONFINITE"
            elif rz < SOCCER_GUARD["root_min"] or tilt > SOCCER_GUARD["tilt_max"]:
                term = "FALL"
            elif jex > SOCCER_GUARD["joint_excess"]:
                term = "JOINT_LIMIT"
            elif fex > SOCCER_GUARD["force_excess"]:
                term = "TORQUE_LIMIT"
            elif unst * 0.002 >= SOCCER_GUARD["unsupported_s"]:
                term = "FLIGHT_GUARD"
            if term is not None:
                break

        ctrl_done += 1
        if mode_id == SMODE_LOCO_PURE:
            loco_vx_list.append(float(sens["linvel"][0]))

        bp = data.qpos[36:39].copy()
        bv = data.qvel[35:38].copy()
        bspd = float(np.linalg.norm(bv[:2]))
        bdisp = float(np.linalg.norm(bp[:2] - ball_spawn[:2]))
        if in_strike and sub_fk >= 1.5:
            foot_contact_ever = True
        if in_strike and ((sub_fk >= 1.5) or (foot_contact_ever and (bdisp > 0.05 or bspd > 0.25))):
            if not has_kicked and bspd > 0.25:
                u_t = (target_xy - ball_spawn[:2]) / max(1e-6, float(np.linalg.norm(target_xy - ball_spawn[:2])))
                u_b = bv[:2] / bspd
                launch_dir_err_deg = float(math.degrees(math.acos(float(np.clip(np.dot(u_t, u_b), -1.0, 1.0)))))
            has_kicked = True
        if has_kicked:
            if launch_dir_err_deg is None and bspd > 0.5:
                u_t = (target_xy - ball_spawn[:2]) / max(1e-6, float(np.linalg.norm(target_xy - ball_spawn[:2])))
                u_b = bv[:2] / bspd
                launch_dir_err_deg = float(math.degrees(math.acos(float(np.clip(np.dot(u_t, u_b), -1.0, 1.0)))))
            max_ball_speed = max(max_ball_speed, bspd)
            min_tgt_dist = min(min_tgt_dist, float(np.linalg.norm(bp[:2] - target_xy)))

        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    return dict(
        mode=mode_name,
        mode_id=int(mode_id),
        skill_name=str(lib["skill_names"][skill_idx]),
        aim_deg=float(aim_deg),
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=int(ctrl_done),
        has_kicked=bool(has_kicked),
        ball_peak_speed_mps=float(max_ball_speed),
        min_target_dist_m=float(min_tgt_dist),
        goal_success=bool(has_kicked and (min_tgt_dist <= SOCCER_SUCCESS_RADIUS_M)),
        launch_dir_err_deg=None if launch_dir_err_deg is None else round(launch_dir_err_deg, 2),
        ball_kick_force_peak_N=float(ball_kick_f_peak),
        ball_weak_force_peak_N=float(ball_weak_f_peak),
        foot_force_peak_N=float(foot_f_peak),
        self_force_peak_N=float(self_f_peak),
        root_tilt_max_deg=float(tilt_peak),
        root_height_min_m=float(rz_min),
        residual_max_abs_rad=float(residual_max_abs),
        loco_vx_mean_mps=float(np.mean(loco_vx_list)) if loco_vx_list else 0.0,
    )


# ---------------------------------------------------------------------------
# MJX Model Compilation, Live Solver Parity Gate, & JAX PPO Engine
# ---------------------------------------------------------------------------

def _compile_mjx_soccer_model(args, plan, work_dir):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_soccer_xml_blobs(args, plan, presence=True)
    (work_dir / "soccer_robot.xml").write_bytes(rob_b)
    (work_dir / "soccer_scene.xml").write_bytes(scn_b)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "soccer_scene.xml"))
    mj_model.opt.iterations = 12
    mj_model.opt.ls_iterations = 10
    mjx_model = mjx.put_model(mj_model)
    s_lin = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "local_linvel_pelvis")
    s_gyr = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro_pelvis")
    s_glin = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "global_linvel_pelvis")
    s_lf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_global_linvel")
    s_rf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_global_linvel")
    ids = dict(
        ball=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "soccer_ball"),
        left_foot=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        left_foot_instep=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_instep"),
        right_foot_instep=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_instep"),
        floor=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
        l_ankle_body=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"),
        r_ankle_body=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"),
        torso_body=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"),
        linvel_adr=int(mj_model.sensor_adr[s_lin]),
        gyro_adr=int(mj_model.sensor_adr[s_gyr]),
        glinvel_adr=int(mj_model.sensor_adr[s_glin]),
        lf_vel_adr=int(mj_model.sensor_adr[s_lf]),
        rf_vel_adr=int(mj_model.sensor_adr[s_rf]),
    )
    need(ids["left_foot_instep"] >= 0 and ids["right_foot_instep"] >= 0, "MJX_INSTEP_GIDS")
    return mujoco, mjx, mj_model, mjx_model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def _make_jax_soccer_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, lib, *, is_s2: bool = False):
    rob_qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    b0 = lib["ball_nom_pos"][0]
    ball_qpos0 = jp.asarray([b0[0], b0[1], BALL_RADIUS_M, 1.0, 0.0, 0.0, 0.0], dtype=jp.float32)
    qpos0 = jp.concatenate([rob_qpos0, ball_qpos0])
    qvel0 = jp.zeros((41,), dtype=jp.float32)
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(SOCCER_RES_CAP_RAD, dtype=jp.float32)
    soft_lo = 0.5 * (lim_lo + lim_hi) - 0.475 * (lim_hi - lim_lo)
    soft_hi = 0.5 * (lim_lo + lim_hi) + 0.475 * (lim_hi - lim_lo)
    mir_j_perm = jp.asarray(MIRROR_J_PERM, dtype=jp.int32)
    mir_j_sign = jp.asarray(MIRROR_J_SIGN, dtype=jp.float32)
    mir_obs_perm_103 = jp.asarray(MIRROR_OBS_PERM[:103], dtype=jp.int32)
    mir_obs_sign_103 = jp.asarray(MIRROR_OBS_SIGN[:103], dtype=jp.float32)
    mir_obs_perm_cmd = jp.asarray(MIRROR_OBS_PERM[103:], dtype=jp.int32)
    mir_obs_sign_cmd = jp.asarray(MIRROR_OBS_SIGN[103:], dtype=jp.float32)
    sym_reg_w = jp.float32(SOCCER_S2_SYM_REG_WEIGHT if is_s2 else 0.0)

    def mirror_obs_batch(a_obs):
        raw103 = a_obs[..., :103] * lp1_std + lp1_mean
        raw103_m = raw103[..., mir_obs_perm_103] * mir_obs_sign_103
        norm103_m = (raw103_m - lp1_mean) / lp1_std
        cmd_m = a_obs[..., mir_obs_perm_cmd] * mir_obs_sign_cmd
        return jp.concatenate([norm103_m, cmd_m], axis=-1)

    def mirror_act_batch(z):
        return z[..., mir_j_perm] * mir_j_sign

    # Pre-baked 6-skill motion reference library on device
    q_ref_t = jp.asarray(lib["q_ref"], dtype=jp.float32)                 # (S, T, 29)
    qd_ref_t = jp.asarray(lib["qd_ref"], dtype=jp.float32)               # (S, T, 29)
    rpos_ref_t = jp.asarray(lib["root_pos"], dtype=jp.float32)           # (S, T, 3)
    rquat_ref_t = jp.asarray(lib["root_quat"], dtype=jp.float32)         # (S, T, 4)
    rot6d_ref_t = jp.asarray(lib["root_rot6d"], dtype=jp.float32)        # (S, T, 6)
    fpos_ref_t = jp.asarray(lib["feet_pos"], dtype=jp.float32)           # (S, T, 2, 3)
    fvel_ref_t = jp.asarray(lib["feet_vel"], dtype=jp.float32)           # (S, T, 2, 3)
    bnom_t = jp.asarray(lib["ball_nom_pos"], dtype=jp.float32)           # (S, 3)
    bearing_t = jp.asarray(lib["nominal_bearing_rad"], dtype=jp.float32) # (S,)
    is_left_t = jp.asarray(lib["kick_foot_is_left"], dtype=jp.int32)     # (S,)
    s_start_t = jp.asarray(lib["strike_start"], dtype=jp.int32)          # (S,)
    s_imp_t = jp.asarray(lib["impact_frame"], dtype=jp.int32)            # (S,)
    s_end_t = jp.asarray(lib["strike_end"], dtype=jp.int32)              # (S,)
    n_frames_c = int(lib["n_frames"])
    instep_loc = jp.asarray(km.FOOT_INSTEP_LOCAL, dtype=jp.float32)
    park_pos = jp.asarray(BALL_PARK_POS, dtype=jp.float32)

    base_data = mjx.make_data(mj_model)
    base_data = mjx.forward(mjx_model, base_data.replace(qpos=qpos0, qvel=qvel0, ctrl=default_pose))

    def _quat_yaw(q):
        return jp.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))

    def _quat_rot(q, v):
        u = q[1:4]
        return v + 2.0 * jp.cross(u, jp.cross(u, v) + q[0] * v)

    def _rot2d(yaw, xy):
        c, s = jp.cos(yaw), jp.sin(yaw)
        return jp.stack([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])

    def _inv_rot2d(yaw, xy):
        c, s = jp.cos(yaw), jp.sin(yaw)
        return jp.stack([c * xy[0] + s * xy[1], -s * xy[0] + c * xy[1]])

    def lp1_forward(obs_103):
        z = (obs_103 - lp1_mean) / lp1_std
        for idx_l, (w, b) in enumerate(lp1_layers):
            z = z @ w + b
            if idx_l < len(lp1_layers) - 1:
                z = jax.nn.silu(z)
        return jax.lax.stop_gradient(jp.tanh(z[:ACTION_DIM]))

    def actor_dist(pol, a_obs):
        ly = pol["layers"]
        cmd = a_obs[..., 103:]
        h0 = jp.tanh(a_obs @ ly["0"]["w"] + ly["0"]["b"])
        h1 = jp.tanh(jp.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
        mu = jp.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
        ls = jp.clip(pol["log_std"], SOCCER_LOG_STD_MIN, SOCCER_LOG_STD_MAX)
        return mu, jp.broadcast_to(ls, mu.shape)

    def critic_val(val_p, c_obs):
        z = c_obs
        for i in range(3):
            z = z @ val_p[str(i)]["w"] + val_p[str(i)]["b"]
            if i < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def _gate_and_phase(step_t, k_start, k_end_kick, ramp_steps, s_idx):
        clip_t = jp.clip(step_t - k_start, 0, n_frames_c - 1)
        u_ramp = jp.clip((step_t - k_end_kick + 1).astype(jp.float32) / jp.maximum(ramp_steps.astype(jp.float32), 1.0), 0.0, 1.0)
        g_ramp = 0.5 * (1.0 + jp.cos(math.pi * u_ramp))
        in_main = (step_t >= k_start) & (step_t < k_end_kick)
        in_ramp = (step_t >= k_end_kick) & (step_t < k_end_kick + ramp_steps)
        g_act = jp.where(in_main, jp.float32(1.0), jp.where(in_ramp, g_ramp, jp.float32(0.0)))
        kick_on = in_main | in_ramp
        in_strike = in_main & (clip_t >= s_start_t[s_idx]) & (clip_t < s_end_t[s_idx])
        in_rec = kick_on & (clip_t >= s_end_t[s_idx])
        post_trig = (step_t >= k_start) & (clip_t >= s_start_t[s_idx])
        return g_act, kick_on, clip_t, in_strike, in_rec, post_trig

    def _compute_phi(d, f_fl, f_fr):
        pel = d.qpos[:3]
        pvel = d.sensordata[ids["glinvel_adr"] : ids["glinvel_adr"] + 3]
        omega = jp.sqrt(jp.maximum(pel[2], 1e-3) / 9.81)
        xi = pel[:2] + pvel[:2] * omega
        fl_xy = d.xpos[ids["l_ankle_body"]][:2]
        fr_xy = d.xpos[ids["r_ankle_body"]][:2]
        cl = (f_fl > 1.0).astype(jp.float32)
        cr = (f_fr > 1.0).astype(jp.float32)
        nc = cl + cr
        center = jp.where(nc > 0.5, (cl * fl_xy + cr * fr_xy) / jp.maximum(nc, 1e-6), 0.5 * (fl_xy + fr_xy))
        half_span = 0.5 * jp.sqrt(jp.sum((fl_xy - fr_xy) ** 2) + 1e-12)
        r_sup = jp.where(nc >= 1.5, SOCCER_FOOT_RADIUS_M + half_span, jp.where(nc <= 0.5, 0.5 * SOCCER_FOOT_RADIUS_M, SOCCER_FOOT_RADIUS_M))
        dist = jp.sqrt(jp.sum((xi - center) ** 2) + 1e-12)
        bal = jp.exp(-dist / jp.maximum(r_sup, 1e-3))
        h_m = jp.clip((pel[2] - SOCCER_FALL_HEIGHT_M) / (SOCCER_NOM_HEIGHT_M - SOCCER_FALL_HEIGHT_M), 0.0, 1.0)
        return bal * h_m

    def _build_obs(d, kick_on, clip_t, s_idx, aim_rad, in_strike, in_rec, live_cmd, ph, hist, noise_xy, has_kicked, min_d, vmax, f_fl, f_fr):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, live_cmd,
            d.qpos[7:36] - default_pose, d.qvel[6:35], hist, jp.cos(ph), jp.sin(ph),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        m_f = kick_on.astype(jp.float32)
        q_err = (q_ref_t[s_idx, clip_t] - d.qpos[7:36]) * m_f
        qd_ref = (0.1 * qd_ref_t[s_idx, clip_t]) * m_f
        rot6d = rot6d_ref_t[s_idx, clip_t] * m_f

        yaw = _quat_yaw(d.qpos[3:7])
        rel_p = d.qpos[36:39] - d.qpos[:3]
        bp_h_xy = _inv_rot2d(yaw, rel_p[:2])
        bp_h_true = jp.stack([bp_h_xy[0], bp_h_xy[1], rel_p[2]])
        bp_h_noisy = jp.stack([bp_h_xy[0] + noise_xy[0], bp_h_xy[1] + noise_xy[1], rel_p[2]]) * m_f
        bv_h_xy = _inv_rot2d(yaw, d.qvel[35:37])
        bv_h_true = jp.stack([bv_h_xy[0], bv_h_xy[1], d.qvel[37]]) / 5.0
        bv_h_obs = bv_h_true * m_f

        aim_c = jp.stack([aim_rad / (math.pi / 4.0), bearing_t[s_idx] / (math.pi / 2.0)]) * m_f
        f_sgn = jp.where(is_left_t[s_idx] > 0, jp.float32(1.0), jp.float32(-1.0)) * m_f
        prog = clip_t.astype(jp.float32) / float(max(1, n_frames_c - 1))
        pcues = jp.stack([jp.sin(math.pi * prog), jp.cos(math.pi * prog), in_strike.astype(jp.float32), in_rec.astype(jp.float32)]) * m_f
        mode_oh = jp.stack([1.0 - m_f, m_f])

        a_obs = jp.concatenate([
            norm_103, q_err, qd_ref, rot6d, bp_h_noisy, bv_h_obs, aim_c, jp.stack([f_sgn]), pcues, mode_oh,
        ])
        glin = d.sensordata[ids["glinvel_adr"] : ids["glinvel_adr"] + 3] / 2.0
        priv = jp.concatenate([
            glin, bp_h_true, bv_h_true,
            jp.stack([has_kicked.astype(jp.float32), jp.clip(min_d / 5.0, 0.0, 3.0), jp.clip(vmax / 5.0, 0.0, 3.0), f_fl / 400.0, f_fr / 400.0]),
        ])
        return obs_103, a_obs, jp.concatenate([a_obs, priv])

    def reset_single(key, mode_id, skill_idx):
        k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
        k3a, k3b, k3c = jax.random.split(k3, 3)
        k4a, k4b, k4c = jax.random.split(k4, 3)
        aim_rad = jax.random.uniform(k1, (), minval=-math.radians(AIM_RANGE_DEG), maxval=math.radians(AIM_RANGE_DEG))
        jitter = jax.random.uniform(k2, (2,), minval=-BALL_JITTER_XY_M, maxval=BALL_JITTER_XY_M)
        # Independent randomized velocity commands for LOCO segments (pre-walk & post-kick walk-away)
        walk_pre = jp.stack([
            jax.random.uniform(k3a, (), minval=0.10, maxval=0.30),
            jax.random.uniform(k3b, (), minval=-0.08, maxval=0.08),
            jax.random.uniform(k3c, (), minval=-0.16, maxval=0.16),
        ])
        loco_cmd_rand = jp.stack([
            jax.random.uniform(k4a, (), minval=-0.20, maxval=0.45),
            jax.random.uniform(k4b, (), minval=-0.15, maxval=0.15),
            jax.random.uniform(k4c, (), minval=-0.30, maxval=0.30),
        ])
        pre_cmd = jp.where(mode_id == SMODE_LOCO_PURE, loco_cmd_rand, jp.where(mode_id == SMODE_KICK_FROM_WALK, walk_pre, jp.zeros(3, dtype=jp.float32)))
        post_cmd = jp.where(mode_id == SMODE_LOCO_PURE, loco_cmd_rand, jp.where(jax.random.uniform(k5, ()) < 0.5, walk_pre, jp.zeros(3, dtype=jp.float32)))

        k_start = jp.where(mode_id == SMODE_LOCO_PURE, jp.int32(HORIZON + 10), jp.where(mode_id == SMODE_KICK_FROM_WALK, jp.int32(KICK_START_WALK), jp.int32(KICK_START_STANCE)))
        abort_frame = jax.random.randint(k6, (), 20, 35)
        k_end_kick = jp.where(mode_id == SMODE_KICK_ABORT, k_start + abort_frame, k_start + jp.int32(n_frames_c))
        ramp_steps = jp.where(mode_id == SMODE_KICK_ABORT, jp.int32(KICK_ABORT_RAMP_STEPS), jp.int32(KICK_RAMP_OUT_STEPS))

        anchor_xy = rob_qpos0[:2]
        anchor_yaw = jp.float32(0.0)
        b_rel = bnom_t[skill_idx][:2] + jitter
        b_spawn_init = jp.where(
            (mode_id == SMODE_KICK_STANCE) | (mode_id == SMODE_KICK_ABORT),
            jp.stack([anchor_xy[0] + b_rel[0], anchor_xy[1] + b_rel[1], jp.float32(BALL_RADIUS_M)]),
            park_pos,
        )
        tot_ang = anchor_yaw + bearing_t[skill_idx] + aim_rad
        tgt_xy = b_spawn_init[:2] + jp.float32(TARGET_DIST_M) * jp.stack([jp.cos(tot_ang), jp.sin(tot_ang)])

        qp = qpos0.at[36:39].set(b_spawn_init)
        d = mjx.forward(mjx_model, base_data.replace(qpos=qp, qvel=qvel0))
        _, _, _, f_fl, f_fr, _, _, _ = mjx_soccer_contacts(
            jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist, d.contact.includemargin, d.efc_force,
            ids["ball"], ids["left_foot"], ids["right_foot"], ids["floor"],
            ids["left_foot_instep"], ids["right_foot_instep"],
        )
        phi0 = _compute_phi(d, f_fl, f_fr)
        if is_s2:
            ph0 = jax.random.uniform(k7, (), minval=-math.pi, maxval=math.pi)
            ph = jp.stack([ph0, jp.arctan2(jp.sin(ph0 + math.pi), jp.cos(ph0 + math.pi))])
        else:
            ph = jp.array([0.0, math.pi], dtype=jp.float32)
        hist = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        g_act, kick_on, clip_t, in_st, in_rec, _ = _gate_and_phase(jp.int32(0), k_start, k_end_kick, ramp_steps, skill_idx)
        live_cmd = jp.where(kick_on, jp.zeros(3, dtype=jp.float32), pre_cmd)
        min_d0 = jp.sqrt(jp.sum((b_spawn_init[:2] - tgt_xy) ** 2) + 1e-12)
        obs103, a_obs, c_obs = _build_obs(
            d, kick_on, clip_t, skill_idx, aim_rad, in_st, in_rec, live_cmd, ph, hist,
            jp.zeros(2, dtype=jp.float32), jp.bool_(False), min_d0, jp.float32(0.0), f_fl, f_fr,
        )
        return dict(
            data=d, mode_id=mode_id, skill_idx=skill_idx, aim_rad=aim_rad, jitter=jitter,
            pre_cmd=pre_cmd, post_cmd=post_cmd, k_start=k_start, k_end_kick=k_end_kick, ramp_steps=ramp_steps,
            anchor_xy=anchor_xy, anchor_yaw=anchor_yaw, ball_spawn=b_spawn_init, target_xy=tgt_xy,
            step_t=jp.int32(0), phase=ph, history=hist,
            prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            prev_prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            g_act=g_act, phi_prev=phi0, phi_valid=jp.bool_(False),
            prev_foot_con=jp.array([True, True], dtype=jp.bool_),
            foot_contact_ever=jp.bool_(False), has_kicked=jp.bool_(False),
            success_latched=jp.bool_(False), burst_rem=jp.int32(0),
            max_ball_speed=jp.float32(0.0), max_proj_speed=jp.float32(0.0), min_tgt_dist=min_d0,
            unst_steps=jp.int32(0),
            obs_103=obs103, actor_obs=a_obs, critic_obs=c_obs,
        )

    def step_single(env_st, z_act, noise_key):
        step_t = env_st["step_t"]
        s_idx = env_st["skill_idx"]
        g_act, kick_on, clip_t, in_strike, in_rec, post_trig = _gate_and_phase(
            step_t, env_st["k_start"], env_st["k_end_kick"], env_st["ramp_steps"], s_idx
        )
        base_raw = lp1_forward(env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_act)
        dq_ema = SOCCER_RES_EMA_BETA * dq_raw + (1.0 - SOCCER_RES_EMA_BETA) * env_st["prev_dq"]
        delta_q = g_act * dq_ema
        target = jp.clip(default_pose + jp.float32(0.5) * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(0.5)
        d0 = env_st["data"].replace(ctrl=target)

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur)
            f_bl, f_br, f_bunw, f_fl, f_fr, f_sf, sup, ok = mjx_soccer_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim,
                d_nxt.contact.dist, d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["ball"], ids["left_foot"], ids["right_foot"], ids["floor"],
                ids["left_foot_instep"], ids["right_foot_instep"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            jex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:36]), jp.max(d_nxt.qpos[7:36] - lim_hi)))
            fex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            fin = ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (f_bl, f_br, f_bunw, f_fl, f_fr, f_sf, sup, d_nxt.qpos[2], tilt, jex, fex, fin)

        d_post, sub = jax.lax.scan(substep, d0, None, length=10)
        f_bl_s, f_br_s, f_bunw_s, f_fl_s, f_fr_s, f_sf_s, sup_s, rz_s, tilt_s, jex_s, fex_s, fin_s = sub
        f_bl_max = jp.max(f_bl_s)
        f_br_max = jp.max(f_br_s)
        f_bunw_max = jp.max(f_bunw_s)
        f_fl_max = jp.max(f_fl_s)
        f_fr_max = jp.max(f_fr_s)
        f_fl_end = f_fl_s[-1]
        f_fr_end = f_fr_s[-1]
        f_sf_max = jp.max(f_sf_s)
        sup_min = jp.min(sup_s)
        rz_min = jp.min(rz_s)
        tilt_max = jp.max(tilt_s)
        jex_max = jp.max(jex_s)
        fex_max = jp.max(fex_s)
        all_fin = jp.all(fin_s)

        unst_steps = jp.where(sup_min == 0, env_st["unst_steps"] + 1, jp.int32(0))
        fell = (~all_fin) | (rz_min < SOCCER_FALL_HEIGHT_M) | (tilt_max > SOCCER_GUARD["tilt_max"]) | (unst_steps >= 15) | (jex_max > 0.08)

        # True kick-foot vs weak-foot contact detection (shooting.py _detect_kick + direct MJX contact force!)
        k_is_left = is_left_t[s_idx] > 0
        f_kick_max = jp.where(k_is_left, f_bl_max, f_br_max)
        f_weak_max = jp.where(k_is_left, f_br_max, f_bl_max)
        bp = d_post.qpos[36:39]
        bv = d_post.qvel[35:38]
        b_speed = jp.sqrt(bv[0] ** 2 + bv[1] ** 2 + 1e-12)
        b_disp = jp.sqrt(jp.sum((bp[:2] - env_st["ball_spawn"][:2]) ** 2) + 1e-12)
        foot_touch_now = in_strike & (f_kick_max >= 1.5)
        foot_contact_ever = env_st["foot_contact_ever"] | foot_touch_now
        ball_moved = (b_disp > 0.05) | (b_speed > 0.25)
        new_kick = in_strike & (foot_touch_now | (ball_moved & foot_contact_ever))
        has_kicked = env_st["has_kicked"] | new_kick

        tgt_vec = env_st["target_xy"] - bp[:2]
        cur_tgt_dist = jp.sqrt(jp.sum(tgt_vec ** 2) + 1e-12)
        min_tgt_dist = jp.where(has_kicked, jp.minimum(env_st["min_tgt_dist"], cur_tgt_dist), env_st["min_tgt_dist"])
        max_ball_speed = jp.where(has_kicked, jp.maximum(env_st["max_ball_speed"], b_speed), env_st["max_ball_speed"])
        s2t = env_st["target_xy"] - env_st["ball_spawn"][:2]
        s2t_u = s2t / jp.maximum(jp.sqrt(jp.sum(jp.square(s2t)) + 1e-12), 1e-6)
        v_proj = jp.maximum(0.0, jp.sum(bv[:2] * s2t_u))
        v_lat = jp.abs(bv[0] * (-s2t_u[1]) + bv[1] * s2t_u[0])
        v_eff_dir = jp.maximum(0.0, v_proj - jp.float32(0.5) * v_lat)
        max_proj_speed = jp.where(has_kicked, jp.maximum(env_st["max_proj_speed"], v_eff_dir), env_st["max_proj_speed"])

        newly_succ = has_kicked & (~env_st["success_latched"]) & (min_tgt_dist <= SOCCER_SUCCESS_RADIUS_M)
        success_latched = env_st["success_latched"] | newly_succ
        burst_rem_in = jp.where(newly_succ, jp.int32(10), env_st["burst_rem"])
        burst_active = burst_rem_in > 0
        burst_rem = jp.maximum(burst_rem_in - 1, jp.int32(0))

        # World-frame kick foot instep pos, velocity, and toe pitch
        l_pos = d_post.xpos[ids["l_ankle_body"]]
        r_pos = d_post.xpos[ids["r_ankle_body"]]
        l_quat = d_post.xquat[ids["l_ankle_body"]]
        r_quat = d_post.xquat[ids["r_ankle_body"]]
        kk_pos = jp.where(k_is_left, l_pos, r_pos)
        kk_quat = jp.where(k_is_left, l_quat, r_quat)
        wk_pos = jp.where(k_is_left, r_pos, l_pos)
        instep_w = kk_pos + _quat_rot(kk_quat, instep_loc)
        lf_vel = d_post.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 3]
        rf_vel = d_post.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 3]
        kk_vel_xy = jp.where(k_is_left, lf_vel[:2], rf_vel[:2])
        st_vel_xy = jp.where(k_is_left, rf_vel[:2], lf_vel[:2])
        toe_w = _quat_rot(kk_quat, jp.array([1.0, 0.0, 0.0], dtype=jp.float32))
        foot_pitch_sig = -toe_w[2]

        # ------------------------------------------------------------------
        # 1) Motion-Guided Reference Tracking (wbt_rewards.py)
        #    Relaxed smoothly to 0.35x ONLY inside +-6 frames around impact
        #    so foot adapts freely to +-6 cm ball jitter & +-15 deg aim!
        # ------------------------------------------------------------------
        imp_f = s_imp_t[s_idx]
        near_imp = (jp.abs(clip_t - imp_f) <= 6) & in_strike
        w_track_mod = jp.where(near_imp, jp.float32(0.55 if is_s2 else 0.35), jp.float32(1.0))
        q_diff = q_ref_t[s_idx, clip_t] - d_post.qpos[7:36]
        qd_diff = qd_ref_t[s_idx, clip_t] - d_post.qvel[6:35]
        # Per-joint exp then mean (MotionStrikeDofPosErrorExp: prevents one blown-up joint hiding!)
        r_dof_pos = jp.mean(jp.exp(-jp.square(q_diff) / (0.45 ** 2)))
        r_dof_vel = jp.exp(-jp.mean(jp.square(qd_diff)) / (6.0 ** 2))
        # StrikeDofDivergencePenalty: linear deadband beyond 0.35 rad (20 deg)
        p_dof_div = jp.mean(jp.maximum(0.0, jp.abs(q_diff) - 0.35)) * in_strike.astype(jp.float32)

        # Reference root pos/ori & feet pos/vel transformed into live anchor frame
        a_xy = env_st["anchor_xy"]
        a_yaw = env_st["anchor_yaw"]
        rpos_ref_loc = rpos_ref_t[s_idx, clip_t]
        rpos_ref_xy_w = a_xy + _rot2d(a_yaw, rpos_ref_loc[:2])
        r_root_z = jp.exp(-jp.square(d_post.qpos[2] - rpos_ref_loc[2]) / (0.12 ** 2))
        r_root_xy = jp.exp(-jp.sum(jp.square(d_post.qpos[:2] - rpos_ref_xy_w)) / (0.30 ** 2))
        fl_ref_w = jp.concatenate([a_xy + _rot2d(a_yaw, fpos_ref_t[s_idx, clip_t, 0, :2]), fpos_ref_t[s_idx, clip_t, 0, 2:3]])
        fr_ref_w = jp.concatenate([a_xy + _rot2d(a_yaw, fpos_ref_t[s_idx, clip_t, 1, :2]), fpos_ref_t[s_idx, clip_t, 1, 2:3]])
        feet_pos_err = 0.5 * (jp.sum(jp.square(l_pos - fl_ref_w)) + jp.sum(jp.square(r_pos - fr_ref_w)))
        r_feet_pos = jp.exp(-feet_pos_err / (0.20 ** 2))
        fl_v_ref_w = jp.concatenate([_rot2d(a_yaw, fvel_ref_t[s_idx, clip_t, 0, :2]), fvel_ref_t[s_idx, clip_t, 0, 2:3]])
        fr_v_ref_w = jp.concatenate([_rot2d(a_yaw, fvel_ref_t[s_idx, clip_t, 1, :2]), fvel_ref_t[s_idx, clip_t, 1, 2:3]])
        feet_vel_err = 0.5 * (jp.sum(jp.square(lf_vel - fl_v_ref_w)) + jp.sum(jp.square(rf_vel - fr_v_ref_w)))
        r_feet_vel = jp.exp(-feet_vel_err / (1.5 ** 2))

        r_track = w_track_mod * (3.5 * r_dof_pos + 1.0 * r_dof_vel + 1.5 * r_root_z + 0.8 * r_root_xy + 2.5 * r_feet_pos + 1.5 * r_feet_vel) - 2.5 * p_dof_div

        # ------------------------------------------------------------------
        # 2) Full Paper Shooting Suite (shooting.py + authors' measured fixes)
        # ------------------------------------------------------------------
        is_st_f = in_strike.astype(jp.float32)
        post_f = post_trig.astype(jp.float32)
        not_kicked_f = (~has_kicked).astype(jp.float32)
        kicked_f = has_kicked.astype(jp.float32)
        not_abort_f = (env_st["mode_id"] != SMODE_KICK_ABORT).astype(jp.float32)

        d_foot_ball = jp.sqrt(jp.sum(jp.square(instep_w - bp)) + 1e-12)
        gap_fb = jp.maximum(0.0, d_foot_ball - BALL_RADIUS_M)
        # Gaussian ball_proximity gated to in_strike & ~has_kicked (no post-contact loitering)
        r_ball_prox = jp.exp(-jp.square(gap_fb) / (0.35 ** 2)) * is_st_f * not_kicked_f
        # contact_orientation gated to in_strike & ~has_kicked (no dribbling)
        u_b2t = tgt_vec / jp.maximum(cur_tgt_dist, 1e-6)
        kk_spd = jp.sqrt(jp.sum(jp.square(kk_vel_xy)) + 1e-12)
        align = jp.maximum(0.0, jp.sum(kk_vel_xy * u_b2t) / jp.maximum(kk_spd, 1e-6))
        prox_exp = jp.exp(-gap_fb / 0.35)
        r_contact_ori = align * prox_exp * is_st_f * not_kicked_f
        # foot_strike_pitch (toe-down instep presentation near contact)
        r_foot_pitch = jp.clip(foot_pitch_sig, -0.5, 0.7) * prox_exp * is_st_f

        # Outcome terms (gated to post_trig & has_kicked, active through full horizon while ball travels!)
        r_ball_hit = kicked_f * post_f
        # Latched peak ball speed with v_ref=2.5 m/s over full post-strike window!
        # In s2: 80% directional target-aligned speed + 20% raw speed (eliminates off-angle speed farming!)
        v2 = jp.square(max_ball_speed)
        vp2 = jp.square(max_proj_speed)
        if is_s2:
            r_ball_vel = kicked_f * (0.20 * (v2 / (v2 + 2.5 ** 2)) + 0.80 * (vp2 / (vp2 + 2.5 ** 2))) * post_f
            r_err_tgt = kicked_f * (0.5 * jp.exp(-min_tgt_dist / 1.8) + 0.5 * jp.exp(-jp.square(min_tgt_dist) / (0.75 ** 2))) * post_f
        else:
            r_ball_vel = kicked_f * (v2 / (v2 + 2.5 ** 2)) * post_f
            r_err_tgt = kicked_f * jp.exp(-jp.square(min_tgt_dist) / (1.0 ** 2)) * post_f
        # Predicted ray closest-approach error (gated by moving & has_kicked)
        moving_f = (b_speed > 0.25).astype(jp.float32)
        t_star = jp.maximum(0.0, jp.sum(tgt_vec * bv[:2]) / jp.maximum(jp.sum(jp.square(bv[:2])), 1e-6))
        pred_miss = jp.sqrt(jp.sum(jp.square(bv[:2] * t_star - tgt_vec)) + 1e-12)
        if is_s2:
            r_pred_tgt = moving_f * kicked_f * (0.5 * jp.exp(-pred_miss / 1.8) + 0.5 * jp.exp(-jp.square(pred_miss) / (0.75 ** 2))) * post_f
        else:
            r_pred_tgt = moving_f * kicked_f * jp.exp(-jp.square(pred_miss) / (1.0 ** 2)) * post_f
        r_goal_burst = burst_active.astype(jp.float32) * post_f
        # ball_over_line (has_kicked gated)
        proj = jp.sum((bp[:2] - env_st["ball_spawn"][:2]) * s2t_u)
        r_ball_line = kicked_f * (2.0 * (proj > 6.0).astype(jp.float32) - (proj < -0.5).astype(jp.float32))
        # CoM/torso proximity during approach+strike (pinned at floor once kicked)
        d_com_b = jp.where(has_kicked, jp.float32(0.25), jp.sqrt(jp.sum(jp.square(d_post.qpos[:2] - bp[:2])) + 1e-12))
        r_com_ball = (1.0 / (1.0 + jp.square(jp.maximum(d_com_b, 0.25) - 0.25) / (0.5 ** 2))) * is_st_f
        # Weak-foot & self-feet penalties
        d_wk_b = jp.sqrt(jp.sum(jp.square(wk_pos - bp)) + 1e-12)
        p_weak = jp.exp(-jp.square(d_wk_b - 0.14) / (0.10 ** 2)) + 2.0 * (f_weak_max >= 1.5).astype(jp.float32) + 2.0 * (f_bunw_max >= 1.5).astype(jp.float32)
        d_feet = jp.sqrt(jp.sum(jp.square(l_pos - r_pos)) + 1e-12)
        p_self_feet = jp.where(d_feet < 0.18, 10.0 * (1.0 - jp.exp(-jp.square(d_feet - 0.18) / (0.05 ** 2))), jp.float32(0.0))

        kick_f = kick_on.astype(jp.float32)
        w_err_t = 8.0 if is_s2 else 6.0
        w_pred_t = 12.0 if is_s2 else 10.0
        r_shoot = not_abort_f * (
            4.0 * r_ball_prox + 2.5 * r_contact_ori + 1.2 * r_foot_pitch
            + 3.0 * r_ball_hit + 14.0 * r_ball_vel + w_err_t * r_err_tgt + w_pred_t * r_pred_tgt
            + 25.0 * r_goal_burst + 1.0 * r_ball_line + 1.0 * r_com_ball
            - 1.0 * kick_f * p_weak - 0.25 * kick_f * p_self_feet
        )

        # ------------------------------------------------------------------
        # 3) Potential-Based Capture-Point Balance Shaping (Eq. 5)
        #    gamma = 0.99 exact match to PPO GAE; Phi_next = 0 ONLY on fall!
        # ------------------------------------------------------------------
        phi_now = _compute_phi(d_post, f_fl_end, f_fr_end)
        phi_next = jp.where(fell, jp.float32(0.0), phi_now)
        r_cp = jp.where(env_st["phi_valid"], jp.float32(SOCCER_GAMMA) * phi_next - env_st["phi_prev"], jp.float32(0.0))

        # ------------------------------------------------------------------
        # 4) Kick Safety (kick_safety.py) + Post-Strike Recovery Posture
        # ------------------------------------------------------------------
        ex_fl = jp.clip((f_fl_max - 3.0 * G1_BODYWEIGHT_N) / G1_BODYWEIGHT_N, 0.0, 100.0)
        ex_fr = jp.clip((f_fr_max - 3.0 * G1_BODYWEIGHT_N) / G1_BODYWEIGHT_N, 0.0, 100.0)
        p_foot_f = jp.square(ex_fl) + jp.square(ex_fr)
        cur_fcon = jp.stack([f_fl_max > 30.0, f_fr_max > 30.0])
        new_fcon = cur_fcon & (~env_st["prev_foot_con"]) & (step_t > 1)
        fl_spd = jp.sqrt(jp.sum(jp.square(lf_vel)) + 1e-12)
        fr_spd = jp.sqrt(jp.sum(jp.square(rf_vel)) + 1e-12)
        p_hard_land = (
            jp.square(jp.clip(fl_spd - 2.0, 0.0, 100.0)) * new_fcon[0].astype(jp.float32)
            + jp.square(jp.clip(fr_spd - 2.0, 0.0, 100.0)) * new_fcon[1].astype(jp.float32)
        )
        base_vxy = jp.sqrt(jp.sum(jp.square(d_post.sensordata[ids["glinvel_adr"] : ids["glinvel_adr"] + 2])) + 1e-12)
        p_base_vel = jp.square(jp.clip(base_vxy - 1.0, 0.0, 100.0))
        p_st_slip = jp.sum(jp.square(st_vel_xy)) * is_st_f
        p_no_fly = (sup_min == 0).astype(jp.float32)
        p_soft_lim = jp.sum(jp.maximum(0.0, soft_lo - d_post.qpos[7:36]) + jp.maximum(0.0, d_post.qpos[7:36] - soft_hi))
        d1 = delta_q - env_st["prev_dq"]
        d2 = d1 - (env_st["prev_dq"] - env_st["prev_prev_dq"])
        p_act_rate = jp.sum(jp.square(d1))
        p_act_sm2 = jp.clip(jp.sum(jp.square(d2)), 0.0, 10.0)

        # Post-strike recovery posture (unified_reward_cfg.py, ramped over recovery window)
        rec_u = jp.clip((clip_t - s_end_t[s_idx]).astype(jp.float32) / 20.0, 0.0, 1.0) * in_rec.astype(jp.float32)
        p_rec_h = jp.maximum(0.0, jp.abs(d_post.qpos[2] - SOCCER_NOM_HEIGHT_M) - 0.02)
        p_rec_tilt = jp.maximum(0.0, tilt_max - 5.0) / 20.0
        p_rec_w = jp.maximum(0.0, jp.abs(d_feet - 0.24) - 0.04)
        p_rec_yaw = jp.abs(d_post.qvel[5])
        p_rec = rec_u * (6.0 * p_rec_h + 3.0 * p_rec_tilt + 4.0 * p_rec_w + 1.5 * p_rec_yaw)

        # Alive bonus attenuated 10x pre-contact to eliminate standing-still local optimum!
        r_alive = jp.where(has_kicked | (env_st["mode_id"] == SMODE_KICK_ABORT), jp.float32(1.0), jp.float32(0.1))
        r_safe = (
            r_alive
            - 2.0 * p_foot_f - 2.0 * p_hard_land - 4.0 * p_base_vel
            - 1.5 * p_st_slip - 2.0 * p_no_fly - 3.0 * p_soft_lim
            - 0.08 * p_act_rate - 0.04 * p_act_sm2 - 2.0 * (f_sf_max > 2.0).astype(jp.float32)
            - p_rec
            - 15.0 * fell.astype(jp.float32)
        )

        # Hard-zero task-mode reward gating (Eq. 2):
        #   - Kick tracking, safety, recovery, CP shaping active whenever kick_on
        #   - Shooting outcome terms remain active post-kick through end of episode
        #     so ball flight to the 5.0 m target credits the kick cleanly!
        #   - Pure LOCO envs receive exact 0.0 kick reward (0.00 MAE to frozen LP1).
        not_loco_pure = (env_st["mode_id"] != SMODE_LOCO_PURE).astype(jp.float32)
        w_cp = 4.0 if is_s2 else 12.0
        raw_reward = (
            kick_f * (r_track + w_cp * r_cp + r_safe)
            + not_loco_pure * r_shoot
            - not_loco_pure * (1.0 - kick_f) * 15.0 * fell.astype(jp.float32)
        )
        reward = jp.where(all_fin, jp.float32(SOCCER_REWARD_SCALE) * raw_reward, jp.float32(-1.0))

        # Advance step & handle in-motion LOCO->KICK ball spawn at next_t == k_start
        next_t = step_t + 1
        terminated = fell.astype(jp.float32)
        truncated = ((next_t >= HORIZON) & (~fell)).astype(jp.float32)

        do_walk_spawn = (env_st["mode_id"] == SMODE_KICK_FROM_WALK) & (next_t == env_st["k_start"]) & (~fell)
        cur_xy = d_post.qpos[:2]
        cur_yaw = _quat_yaw(d_post.qpos[3:7])
        x_lead = jp.float32(WALK_BALL_LEAD_S if is_s2 else 0.0) * jp.maximum(0.0, env_st["pre_cmd"][0])
        lead_w = _rot2d(cur_yaw, jp.stack([x_lead, jp.float32(0.0)]))
        new_a_xy = jp.where(do_walk_spawn, cur_xy + lead_w, env_st["anchor_xy"])
        new_a_yaw = jp.where(do_walk_spawn, cur_yaw, env_st["anchor_yaw"])
        b_rel_w = _rot2d(cur_yaw, bnom_t[s_idx][:2] + env_st["jitter"])
        new_b_spawn = jp.where(
            do_walk_spawn,
            jp.stack([new_a_xy[0] + b_rel_w[0], new_a_xy[1] + b_rel_w[1], jp.float32(BALL_RADIUS_M)]),
            env_st["ball_spawn"],
        )
        tot_ang_n = new_a_yaw + bearing_t[s_idx] + env_st["aim_rad"]
        new_tgt_xy = jp.where(
            do_walk_spawn,
            new_b_spawn[:2] + jp.float32(TARGET_DIST_M) * jp.stack([jp.cos(tot_ang_n), jp.sin(tot_ang_n)]),
            env_st["target_xy"],
        )
        qp_spawn = d_post.qpos.at[36:39].set(new_b_spawn).at[39:43].set(jp.array([1.0, 0.0, 0.0, 0.0], dtype=jp.float32))
        qv_spawn = d_post.qvel.at[35:41].set(0.0)
        d_next = jax.lax.cond(
            do_walk_spawn,
            lambda dp: mjx.forward(mjx_model, dp.replace(qpos=qp_spawn, qvel=qv_spawn)),
            lambda dp: dp,
            d_post,
        )
        min_tgt_next = jp.where(do_walk_spawn, jp.float32(TARGET_DIST_M), min_tgt_dist)

        ph_next = jp.fmod(env_st["phase"] + jp.float32(2.0 * math.pi * 0.02 * n.CM_R1_FREQ) + jp.float32(math.pi), jp.float32(2.0 * math.pi)) - jp.float32(math.pi)
        g_nxt, k_on_nxt, ct_nxt, ist_nxt, irec_nxt, _ = _gate_and_phase(next_t, env_st["k_start"], env_st["k_end_kick"], env_st["ramp_steps"], s_idx)
        live_cmd_nxt = jp.where(k_on_nxt, jp.zeros(3, dtype=jp.float32), jp.where(next_t < env_st["k_start"], env_st["pre_cmd"], env_st["post_cmd"]))
        noise_xy = jax.random.normal(noise_key, (2,), dtype=jp.float32) * jp.float32(BALL_OBS_NOISE_XY_M)
        obs103_n, a_obs_n, c_obs_n = _build_obs(
            d_next, k_on_nxt, ct_nxt, s_idx, env_st["aim_rad"], ist_nxt, irec_nxt, live_cmd_nxt,
            ph_next, effective, noise_xy, has_kicked, min_tgt_next, max_ball_speed, f_fl_end, f_fr_end,
        )
        phi_valid_n = (~do_walk_spawn) & (~fell) & (k_on_nxt == kick_on)
        next_st = dict(
            env_st,
            data=d_next, anchor_xy=new_a_xy, anchor_yaw=new_a_yaw, ball_spawn=new_b_spawn, target_xy=new_tgt_xy,
            step_t=next_t, phase=ph_next, history=effective,
            prev_dq=delta_q, prev_prev_dq=env_st["prev_dq"], g_act=g_nxt,
            phi_prev=phi_now, phi_valid=phi_valid_n, prev_foot_con=cur_fcon,
            foot_contact_ever=foot_contact_ever, has_kicked=has_kicked,
            success_latched=success_latched, burst_rem=burst_rem,
            max_ball_speed=max_ball_speed, max_proj_speed=max_proj_speed, min_tgt_dist=min_tgt_next,
            unst_steps=unst_steps,
            obs_103=obs103_n, actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        metrics = dict(
            reward=reward, terminated=terminated, truncated=truncated,
            act_mask=(g_act > 1e-3).astype(jp.float32),
            all_fin=all_fin.astype(jp.float32),
            has_kicked=has_kicked.astype(jp.float32),
            goal_success=success_latched.astype(jp.float32),
            max_ball_speed=max_ball_speed,
            min_tgt_dist=min_tgt_next,
            tilt_max=tilt_max,
            f_kick_max=f_kick_max,
            f_foot_max=jp.maximum(f_fl_max, f_fr_max),
        )
        return next_st, metrics

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0, 0)))
    step_batch = jax.jit(jax.vmap(step_single, in_axes=(0, 0, 0)))

    def make_collector(horizon_len):
        @jax.jit
        def collect(params, init_st, key):
            def scan_body(carry, _):
                st, k_cur = carry
                k_cur, k_act, k_ns = jax.random.split(k_cur, 3)
                mu, ls = actor_dist(params["policy"], st["actor_obs"])
                val = critic_val(params["value"], st["critic_obs"])
                std = jp.exp(ls)
                z = mu + std * jax.random.normal(k_act, mu.shape, dtype=jp.float32)
                lp = -0.5 * jp.sum(jp.square((z - mu) / std) + 2.0 * ls + math.log(2.0 * math.pi), axis=-1)
                n_keys = jax.random.split(k_ns, mu.shape[0])
                nxt_raw, met = step_batch(st, z, n_keys)
                done = (met["terminated"] > 0.5) | (met["truncated"] > 0.5)
                nxt = jax.tree_util.tree_map(
                    lambda a, b: jp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
                    init_st, nxt_raw,
                )
                item = dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"],
                    z=z, old_lp=lp, value=val, **met,
                )
                return (nxt, k_cur), item

            (fin_st, _), traj = jax.lax.scan(scan_body, (init_st, key), None, length=horizon_len)
            boot_v = critic_val(params["value"], fin_st["critic_obs"])
            return fin_st, traj, boot_v
        return collect

    @jax.jit
    def compute_gae(rewards, values, boot_v, terminated, truncated):
        def body(carry, x):
            gae, next_v = carry
            r, v, term, trunc = x
            not_term = 1.0 - term
            not_done = 1.0 - jp.maximum(term, trunc)
            delta = r + jp.float32(SOCCER_GAMMA) * next_v * not_term - v
            gae = delta + jp.float32(SOCCER_GAMMA * SOCCER_GAE_LAMBDA) * not_done * gae
            return (gae, v), gae
        _, adv = jax.lax.scan(body, (jp.zeros_like(boot_v), boot_v), (rewards, values, terminated, truncated), reverse=True)
        return adv + values, adv

    tx_actor = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam())
    tx_critic = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

    @jax.jit
    def grad_step(pol_p, val_p, mb):
        # Mask actor PPO objective by act_mask (g_act > 1e-3) so pure-LOCO noise never corrupts actor gradients!
        amask = mb["act_mask"]
        amask_sum = jp.maximum(jp.sum(amask), jp.float32(1.0))
        adv_mean = jp.sum(mb["adv"] * amask) / amask_sum
        adv_var = jp.sum(jp.square(mb["adv"] - adv_mean) * amask) / amask_sum
        adv_n = (mb["adv"] - adv_mean) / (jp.sqrt(adv_var + 1e-8))

        def actor_loss_fn(p):
            mu, ls = jax.vmap(actor_dist, in_axes=(None, 0))(p, mb["actor_obs"])
            std = jp.exp(ls)
            lp = -0.5 * jp.sum(jp.square((mb["z"] - mu) / std) + 2.0 * ls + math.log(2.0 * math.pi), axis=-1)
            lr = jp.clip(lp - mb["old_lp"], -20.0, 20.0)
            ratio = jp.exp(lr)
            s1 = ratio * adv_n
            s2 = jp.clip(ratio, 0.8, 1.2) * adv_n
            p_loss = -jp.sum(jp.minimum(s1, s2) * amask) / amask_sum
            ent = jp.sum(jp.sum(ls + 0.5 * math.log(2.0 * math.pi * math.e), axis=-1) * amask) / amask_sum
            kl = jp.sum((jp.expm1(lr) - lr) * amask) / amask_sum
            x_mir = mirror_obs_batch(mb["actor_obs"])
            mu_mir, _ = jax.vmap(actor_dist, in_axes=(None, 0))(p, x_mir)
            sym_err = jp.mean(jp.square(mu_mir - mirror_act_batch(mu)), axis=-1)
            sym_mse = jp.sum(sym_err * amask) / amask_sum
            return p_loss - 0.004 * ent + sym_reg_w * sym_mse, dict(
                policy_loss=p_loss, approx_kl=kl, entropy=ent, sym_mse=sym_mse,
            )

        def critic_loss_fn(v):
            pred = jax.vmap(critic_val, in_axes=(None, 0))(v, mb["critic_obs"])
            return 0.5 * jp.mean(jp.square(pred - mb["ret"]))

        (_, am), ag = jax.value_and_grad(actor_loss_fn, has_aux=True)(pol_p)
        vl, vg = jax.value_and_grad(critic_loss_fn)(val_p)
        fin = jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves((ag, vg, am["approx_kl"], vl))]))
        return ag, vg, am, vl, fin

    @jax.jit
    def mirror_clone_step(pol_p, teacher_pol_p, val_p, mb):
        """One-way LEFT (frozen teacher) -> RIGHT bilateral distillation + critic warmup."""
        amask = mb["act_mask"]
        left_mask = amask * (mb["actor_obs"][:, 175] > 0.5).astype(jp.float32)
        l_sum = jp.maximum(jp.sum(left_mask), jp.float32(1.0))
        x_l = mb["actor_obs"]
        x_r_mir = mirror_obs_batch(x_l)
        mu_t_l, _ = jax.vmap(actor_dist, in_axes=(None, 0))(teacher_pol_p, x_l)
        mu_t_l = jax.lax.stop_gradient(mu_t_l)
        tgt_r = jax.lax.stop_gradient(mirror_act_batch(mu_t_l))

        def clone_loss_fn(p):
            mu_r, _ = jax.vmap(actor_dist, in_axes=(None, 0))(p, x_r_mir)
            mu_l, _ = jax.vmap(actor_dist, in_axes=(None, 0))(p, x_l)
            l_clone = jp.sum(jp.mean(jp.square(mu_r - tgt_r), axis=-1) * left_mask) / l_sum
            l_anchor = jp.sum(jp.mean(jp.square(mu_l - mu_t_l), axis=-1) * left_mask) / l_sum
            return l_clone + jp.float32(0.5) * l_anchor, dict(clone_mse=l_clone, anchor_mse=l_anchor)

        def critic_loss_fn(v):
            pred = jax.vmap(critic_val, in_axes=(None, 0))(v, mb["critic_obs"])
            return 0.5 * jp.mean(jp.square(pred - mb["ret"]))

        (_, cm), ag = jax.value_and_grad(clone_loss_fn, has_aux=True)(pol_p)
        vl, vg = jax.value_and_grad(critic_loss_fn)(val_p)
        fin = jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves((ag, vg, cm["clone_mse"], vl))]))
        return ag, vg, cm, vl, fin

    @jax.jit
    def apply_adam(pol_p, val_p, opt_a, opt_c, ag, vg, lr_a, lr_c):
        ua, opt_a = tx_actor.update(ag, opt_a)
        ua = jax.tree_util.tree_map(lambda u: -lr_a * u, ua)
        pol_p = optax.apply_updates(pol_p, ua)
        pol_p = dict(pol_p, log_std=jp.clip(pol_p["log_std"], SOCCER_LOG_STD_MIN, SOCCER_LOG_STD_MAX))
        uc, opt_c = tx_critic.update(vg, opt_c)
        uc = jax.tree_util.tree_map(lambda u: -lr_c * u, uc)
        val_p = optax.apply_updates(val_p, uc)
        return pol_p, val_p, opt_a, opt_c

    @jax.jit
    def apply_critic_only(val_p, opt_c, vg, lr_c):
        uc, opt_c = tx_critic.update(vg, opt_c)
        uc = jax.tree_util.tree_map(lambda u: -lr_c * u, uc)
        return optax.apply_updates(val_p, uc), opt_c

    @jax.jit
    def mjx_ball_strike_ten_substeps(d_in, target_ctrl, root_pos_ref, root_quat_ref):
        d0_c = d_in.replace(ctrl=target_ctrl)

        def _sub(dc, _):
            dn = mjx.step(mjx_model, dc)
            f_bl, f_br, f_bunw, _, _, _, _, ok = mjx_soccer_contacts(
                jp, dn.contact.geom, dn.contact.efc_address, dn.contact.dim,
                dn.contact.dist, dn.contact.includemargin, dn.efc_force,
                ids["ball"], ids["left_foot"], ids["right_foot"], ids["floor"],
                ids["left_foot_instep"], ids["right_foot_instep"],
            )
            fin = ok & jp.all(jp.isfinite(dn.qpos)) & jp.all(jp.isfinite(dn.qvel))
            dn = dn.replace(
                qpos=dn.qpos.at[:3].set(root_pos_ref).at[3:7].set(root_quat_ref),
                qvel=dn.qvel.at[:6].set(0.0),
                qacc_warmstart=dn.qacc_warmstart.at[:6].set(0.0),
            )
            return dn, (f_bl, f_br, f_bunw, fin)

        d_out, (fbl_a, fbr_a, fbunw_a, fin_a) = jax.lax.scan(_sub, d0_c, None, length=10)
        return d_out, jp.max(fbl_a), jp.max(fbr_a), jp.max(fbunw_a), jp.all(fin_a)

    @jax.jit
    def mjx_lp1_ten_substeps(d_in, target_ctrl):
        d0_c = d_in.replace(ctrl=target_ctrl)

        def _sub(dc, _):
            dn = mjx.step(mjx_model, dc)
            qx, qy = dn.qpos[4], dn.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            fin = jp.all(jp.isfinite(dn.qpos)) & jp.all(jp.isfinite(dn.qvel))
            return dn, (dn.qpos[2], tilt, fin)

        d_out, (rz_a, tilt_a, fin_a) = jax.lax.scan(_sub, d0_c, None, length=10)
        return d_out, jp.min(rz_a), jp.max(tilt_a), jp.all(fin_a)

    return dict(
        base_data=base_data, lp1_forward=lp1_forward, actor_dist=actor_dist, critic_val=critic_val,
        reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector,
        compute_gae=compute_gae, grad_step=grad_step, mirror_clone_step=mirror_clone_step,
        apply_adam=apply_adam, apply_critic_only=apply_critic_only, tx_actor=tx_actor, tx_critic=tx_critic,
        mjx_ball_strike_ten_substeps=mjx_ball_strike_ten_substeps,
        mjx_lp1_ten_substeps=mjx_lp1_ten_substeps,
    )


def _run_soccer_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, lib):
    """Mandatory live MJX (iter=12/10) vs CPU (iter=50/20) ball-strike & free-base LP1 solver parity gate."""
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = compile_soccer_cpu_eval(args, plan, cpu_dir, presence=True)
    cpu_d = mj.MjData(cpu_m)
    b0 = lib["ball_nom_pos"][0]
    cpu_d.qpos[:36] = plan["cm2"]["qpos_reset"]
    cpu_d.qpos[36:39] = b0
    cpu_d.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
    cpu_d.qvel[:] = 0.0
    mj.mj_forward(cpu_m, cpu_d)

    d_mjx = engine["base_data"]
    ball_pos_err = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["ball"]], float) - np.asarray(cpu_d.geom_xpos[cids["ball"]], float))))
    need(ball_pos_err < 1e-5, f"PARITY_BALL_POS_{ball_pos_err:.6g}")

    # Probe A: Free-running RIGHT_FWD reference strike against live 0.43 kg 6-DOF FIFA ball (pelvis guided on ref)
    # Executed independently on CPU (50/20) and MJX (12/10) verifying real foot<->ball impulse & launch speed!
    ball_bid = mj.mj_name2id(cpu_m, mj.mjtObj.mjOBJ_BODY, "soccer_ball_body")
    ball_mass_actual = float(cpu_m.body_mass[ball_bid])
    need(abs(ball_mass_actual - BALL_MASS_KG) < 1e-4, f"PARITY_BALL_MASS_{ball_mass_actual:.4f}")
    q_ref = lib["q_ref"][0]
    rpos_ref = lib["root_pos"][0]
    rquat_ref = lib["root_quat"][0]

    cpu_f_max = 0.0
    cpu_unw_f_max = 0.0
    cpu_spd_max = 0.0
    cpu_hit_k = -1
    cpu_foot_z_min = 9.0
    for k in range(46):
        tgt = np.clip(q_ref[k].astype(np.float64), lim[:, 0], lim[:, 1])
        for _ in range(10):
            cpu_d.ctrl[:] = tgt
            mj.mj_step(cpu_m, cpu_d)
            _, f_br, f_bunw, _, _, _, _, _, _ = soccer_cpu_contacts(
                mj, cpu_m, cpu_d, cids["ball"], cids["left_foot"], cids["right_foot"], cids["floor"],
                cids["left_foot_instep"], cids["right_foot_instep"],
            )
            if f_br >= 5.0 and cpu_hit_k < 0:
                cpu_hit_k = k
            cpu_f_max = max(cpu_f_max, f_br)
            cpu_unw_f_max = max(cpu_unw_f_max, f_bunw)
            cpu_d.qpos[:3] = rpos_ref[k]
            cpu_d.qpos[3:7] = rquat_ref[k]
            cpu_d.qvel[:6] = 0.0
            cpu_d.qacc_warmstart[:6] = 0.0
        if 10 <= k <= 40:
            cpu_foot_z_min = min(cpu_foot_z_min, float(cpu_d.geom_xpos[cids["right_foot"]][2]))
        cpu_spd_max = max(cpu_spd_max, float(np.linalg.norm(cpu_d.qvel[35:37])))
    cpu_bpos_end = cpu_d.qpos[36:38].copy()
    cpu_bdisp = float(np.linalg.norm(cpu_bpos_end - b0[:2]))

    dm = d_mjx
    mjx_f_max = 0.0
    mjx_unw_f_max = 0.0
    mjx_spd_max = 0.0
    for k in range(46):
        tgt = np.clip(q_ref[k].astype(np.float32), lim[:, 0].astype(np.float32), lim[:, 1].astype(np.float32))
        dm, _, f_br_m, f_unw_m, fin_m = engine["mjx_ball_strike_ten_substeps"](dm, tgt, rpos_ref[k], rquat_ref[k])
        need(bool(fin_m), "PARITY_STRIKE_MJX_NONFINITE")
        mjx_f_max = max(mjx_f_max, float(f_br_m))
        mjx_unw_f_max = max(mjx_unw_f_max, float(f_unw_m))
        qv_m = np.asarray(dm.qvel, float)
        mjx_spd_max = max(mjx_spd_max, float(np.linalg.norm(qv_m[35:37])))
    mjx_bpos_end = np.asarray(dm.qpos[36:38], float)
    mjx_bdisp = float(np.linalg.norm(mjx_bpos_end - b0[:2]))

    # Probe B: Free-base LP1 walking parity (g_act == 0.0, vx = 0.25 m/s, ball parked) on BOTH CPU & MJX
    mj.mj_resetData(cpu_m, cpu_d)
    cpu_d.qpos[:36] = plan["cm2"]["qpos_reset"]
    cpu_d.qpos[36:39] = BALL_PARK_POS
    cpu_d.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
    cpu_d.qvel[:] = 0.0
    mj.mj_forward(cpu_m, cpu_d)
    default = lp1_mat["default"]
    walk_cmd = np.array([0.25, 0.0, 0.0], dtype=np.float32)
    ph_c = np.array([0.0, np.pi], dtype=np.float32)
    hist_c = np.zeros(ACTION_DIM, dtype=np.float32)
    lp1_cpu_rz_min = 10.0
    lp1_cpu_tilt_max = 0.0
    for _ in range(40):
        sens = n.cm_sensors(mj, cpu_m, cpu_d)
        obs = n.cm_r38_observation(cpu_d.qpos[:36], cpu_d.qvel[:35], sens, default, ph_c, hist_c, command=walk_cmd)
        raw = lp1_mat["act"](obs)
        tgt, eff_a, _ = soccer_apply_gated_action_np(raw, np.zeros(ACTION_DIM), 0.0, default, lim, np.zeros(ACTION_DIM))
        for _ in range(10):
            cpu_d.ctrl[:] = tgt
            mj.mj_step(cpu_m, cpu_d)
            lp1_cpu_rz_min = min(lp1_cpu_rz_min, float(cpu_d.qpos[2]))
            lp1_cpu_tilt_max = max(lp1_cpu_tilt_max, n.tilt_deg(cpu_d.qpos[3:7]))
        ph_c = np.fmod(ph_c + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        hist_c = eff_a

    dm_w = d_mjx.replace(qpos=d_mjx.qpos.at[36:39].set(BALL_PARK_POS.astype(np.float32)), qvel=d_mjx.qvel.at[:].set(0.0))
    ph_m = np.array([0.0, np.pi], dtype=np.float32)
    hist_m = np.zeros(ACTION_DIM, dtype=np.float32)
    lp1_mjx_rz_min = 10.0
    lp1_mjx_tilt_max = 0.0
    for _ in range(40):
        sd = np.asarray(dm_w.sensordata, float)
        R_m = np.asarray(dm_w.site_xmat[ids["imu_site"]], float).reshape(3, 3)
        sens_m = dict(
            linvel=sd[ids["linvel_adr"] : ids["linvel_adr"] + 3],
            gyro=sd[ids["gyro_adr"] : ids["gyro_adr"] + 3],
            imu_matrix=R_m.reshape(9),
        )
        obs = n.cm_r38_observation(np.asarray(dm_w.qpos[:36], float), np.asarray(dm_w.qvel[:35], float), sens_m, default, ph_m, hist_m, command=walk_cmd)
        raw = lp1_mat["act"](obs)
        tgt, eff_a, _ = soccer_apply_gated_action_np(raw, np.zeros(ACTION_DIM), 0.0, default, lim, np.zeros(ACTION_DIM))
        dm_w, rz_m, tilt_m, fin_w = engine["mjx_lp1_ten_substeps"](dm_w, tgt.astype(np.float32))
        need(bool(fin_w), "PARITY_LP1_MJX_NONFINITE")
        lp1_mjx_rz_min = min(lp1_mjx_rz_min, float(rz_m))
        lp1_mjx_tilt_max = max(lp1_mjx_tilt_max, float(tilt_m))
        ph_m = np.fmod(ph_m + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        hist_m = eff_a

    spd_diff = abs(cpu_spd_max - mjx_spd_max)
    passed = (
        ball_pos_err < 1e-5
        and cpu_f_max >= 5.0 and mjx_f_max >= 5.0
        and cpu_spd_max >= 1.2 and mjx_spd_max >= 1.2
        and spd_diff <= 1.5
        and lp1_cpu_rz_min >= 0.60 and lp1_mjx_rz_min >= 0.60
        and lp1_cpu_tilt_max <= 20.0 and lp1_mjx_tilt_max <= 20.0
    )
    return dict(
        ball_pos_err_m=ball_pos_err,
        ball_mass_kg=round(ball_mass_actual, 6),
        strike_cpu_hit_k=int(cpu_hit_k),
        strike_cpu_foot_z_min_m=round(cpu_foot_z_min, 4),
        strike_cpu_force_max_N=round(cpu_f_max, 2),
        strike_mjx_force_max_N=round(mjx_f_max, 2),
        strike_cpu_unw_force_max_N=round(cpu_unw_f_max, 2),
        strike_mjx_unw_force_max_N=round(mjx_unw_f_max, 2),
        strike_cpu_ball_speed_mps=round(cpu_spd_max, 3),
        strike_mjx_ball_speed_mps=round(mjx_spd_max, 3),
        strike_speed_diff_mps=round(spd_diff, 3),
        strike_cpu_ball_disp_m=round(cpu_bdisp, 3),
        strike_mjx_ball_disp_m=round(mjx_bdisp, 3),
        strike_cpu_ball_end_xy=[round(float(v), 3) for v in cpu_bpos_end],
        strike_mjx_ball_end_xy=[round(float(v), 3) for v in mjx_bpos_end],
        lp1_walk_cpu_rz_min_m=round(lp1_cpu_rz_min, 4),
        lp1_walk_mjx_rz_min_m=round(lp1_mjx_rz_min, 4),
        lp1_walk_cpu_tilt_max_deg=round(lp1_cpu_tilt_max, 2),
        lp1_walk_mjx_tilt_max_deg=round(lp1_mjx_tilt_max, 2),
        parity_pass=bool(passed),
    )


# ---------------------------------------------------------------------------
# Worker, Admission, Supervisor, & CLI
# ---------------------------------------------------------------------------

def _load_init_policy_receipt(args):
    p = getattr(args, "init_policy", None)
    need(p is not None and Path(p).is_file(), "INIT_POLICY_MISSING")
    p = Path(p)
    sha = n.raw_sha(p)
    need(sha == SOCCER_S1_FINAL_SHA, f"INIT_POLICY_SHA_{sha[:12]}")
    pol, meta = load_soccer_checkpoint_npz(p)
    rec = dict(file=p.name, bytes=p.stat().st_size, sha256=sha, meta=meta)
    return pol, rec


def run_worker(args, plan):
    phase = args.phase
    need(phase in (SOCCER_S1_PHASE, SOCCER_S2_PHASE), "EXPECTED_SOCCER_PHASE")
    is_s2 = (phase == SOCCER_S2_PHASE)
    tag = "SOCCER_S2" if is_s2 else "SOCCER_S1"
    source_admission(args.expected_head)
    slot = slot_path(args.output_root, phase)
    claim = json.loads((slot / "claim.json").read_bytes())
    need(claim["nonce"] == os.environ.get("CMUL_CLAIM_NONCE") and claim["phase"] == phase, "CLAIM_NONCE")
    n.write_new(slot / "worker_claim.json", dict(pid=os.getpid(), phase=phase))
    if resource is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))

    cm3._bootstrap_nvcc()
    import jax
    import jax.numpy as jp
    import optax

    lp1_mat = cm3._load_lp1_raw(args)
    lib = km.build_kick_library(getattr(args, "motion_npz_dir", None))
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_soccer_model(args, plan, work_dir)
    engine = _make_jax_soccer_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, lib, is_s2=is_s2)

    params_np = init_soccer_params_np(seed=26093885)
    init_rec = None
    if is_s2:
        init_pol_np, init_rec = _load_init_policy_receipt(args)
        params_np["policy"] = init_pol_np
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    teacher_pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes_np, skills_np = make_soccer_env_specs(N_ENVS)
    modes_j = jp.asarray(modes_np, dtype=jp.int32)
    skills_j = jp.asarray(skills_np, dtype=jp.int32)

    key = jax.random.PRNGKey(26093885 + (200 if is_s2 else 0))
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes_j, skills_j)
    jax.block_until_ready(init_st)

    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _ = soccer_actor_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    need(float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-6, "ACTOR_PARITY")
    if not is_s2:
        need(float(np.max(np.abs(mu0_jx_np))) == 0.0, "ZERO_INIT")

    parity = _run_soccer_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, lib)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    total_rollouts = SOCCER_S2_ROLLOUTS if is_s2 else SOCCER_ROLLOUTS
    clone_rollouts = SOCCER_S2_MIRROR_CLONE_ROLLOUTS if is_s2 else 0
    warmup_end = clone_rollouts + (SOCCER_S2_CRITIC_WARMUP_ROLLOUTS if is_s2 else SOCCER_CRITIC_WARMUP_ROLLOUTS)
    lr_actor = float(SOCCER_S2_LR_ACTOR_INIT if is_s2 else SOCCER_LR_ACTOR_INIT)
    lr_actor_max = float(SOCCER_S2_LR_ACTOR_MAX if is_s2 else SOCCER_LR_ACTOR_MAX)
    kl_lo, kl_hi = (0.018, 0.034) if is_s2 else (0.020, 0.036)
    lr_critic = float(SOCCER_LR_CRITIC)
    rollout_logs = []
    best_score = -1e9
    best_policy_np = None
    best_rollout = -1

    m_kick = (modes_np == SMODE_KICK_STANCE) | (modes_np == SMODE_KICK_FROM_WALK)
    m_abort = (modes_np == SMODE_KICK_ABORT)
    m_loco = (modes_np == SMODE_LOCO_PURE)
    is_left_env = (lib["kick_foot_is_left"][skills_np] > 0)
    m_kick_l = m_kick & is_left_env
    m_kick_r = m_kick & (~is_left_env)

    for r_idx in range(1, total_rollouts + 1):
        in_clone = is_s2 and (r_idx <= clone_rollouts)
        in_warmup = (not in_clone) and (r_idx <= warmup_end)
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes_j, skills_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        ep_fell = np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5
        kicked_end = np.asarray(traj["has_kicked"][-1]) > 0.5
        succ_end = np.asarray(traj["goal_success"][-1]) > 0.5
        vmax_end = np.asarray(traj["max_ball_speed"][-1])
        mind_end = np.asarray(traj["min_tgt_dist"][-1])

        kick_surv = float(np.mean(~ep_fell[m_kick]))
        abort_surv = float(np.mean(~ep_fell[m_abort]))
        loco_surv = float(np.mean(~ep_fell[m_loco]))
        hit_rate = float(np.mean(kicked_end[m_kick]))
        hit_rate_l = float(np.mean(kicked_end[m_kick_l]))
        hit_rate_r = float(np.mean(kicked_end[m_kick_r]))
        succ_rate = float(np.mean(succ_end[m_kick]))
        hit_mask = m_kick & kicked_end
        hit_mask_l = m_kick_l & kicked_end
        hit_mask_r = m_kick_r & kicked_end
        mean_spd = float(np.mean(vmax_end[hit_mask])) if np.any(hit_mask) else 0.0
        mean_spd_l = float(np.mean(vmax_end[hit_mask_l])) if np.any(hit_mask_l) else 0.0
        mean_spd_r = float(np.mean(vmax_end[hit_mask_r])) if np.any(hit_mask_r) else 0.0
        mean_dist = float(np.mean(mind_end[hit_mask])) if np.any(hit_mask) else 5.0
        mean_dist_l = float(np.mean(mind_end[hit_mask_l])) if np.any(hit_mask_l) else 5.0
        mean_dist_r = float(np.mean(mind_end[hit_mask_r])) if np.any(hit_mask_r) else 5.0
        score = (
            18.0 * succ_rate + 12.0 * hit_rate + 10.0 * min(hit_rate_l, hit_rate_r)
            + 3.0 * min(mean_spd, 6.0) - 2.5 * min(mean_dist, 5.0)
            + 12.0 * kick_surv + 6.0 * abort_surv
        )
        pol_before = pol_p

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]),
            ret=flat(ret), adv=flat(adv), act_mask=flat(traj["act_mask"]),
        )
        n_total = HORIZON * N_ENVS
        mb_size = n_total // SOCCER_MINIBATCHES
        kl_vals, vl_vals, sym_vals = [], [], []
        soft_stopped = False
        cold_actor = r_idx in (warmup_end + 1, warmup_end + 2)
        if in_clone:
            lr_step = float(SOCCER_S2_LR_CLONE[min(r_idx - 1, len(SOCCER_S2_LR_CLONE) - 1)])
        elif r_idx == warmup_end + 1:
            lr_step = 0.30 * lr_actor
        elif r_idx == warmup_end + 2:
            lr_step = 0.65 * lr_actor
        else:
            lr_step = lr_actor

        for ep_i in range(SOCCER_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(SOCCER_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                if in_clone:
                    ag, vg, cm_m, vl, fin = engine["mirror_clone_step"](pol_p, teacher_pol_p, val_p, mb)
                    need(bool(fin), f"CLONE_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                    pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                        pol_p, val_p, opt_a, opt_c, ag, vg, jp.float32(lr_step), jp.float32(lr_critic)
                    )
                    adam_updates += 1
                    kl_vals.append(0.0)
                    vl_vals.append(float(vl))
                    sym_vals.append(float(cm_m["clone_mse"]))
                else:
                    ag, vg, am, vl, fin = engine["grad_step"](pol_p, val_p, mb)
                    need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                    sym_vals.append(float(am["sym_mse"]))
                    if in_warmup:
                        val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vg, jp.float32(lr_critic))
                        adam_updates += 1
                        kl_vals.append(0.0)
                        vl_vals.append(float(vl))
                    else:
                        kl = float(am["approx_kl"])
                        need(kl <= SOCCER_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                        if kl >= SOCCER_SOFT_KL:
                            soft_stopped = True
                            break
                        pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                            pol_p, val_p, opt_a, opt_c, ag, vg, jp.float32(lr_step), jp.float32(lr_critic)
                        )
                        adam_updates += 1
                        kl_vals.append(kl)
                        vl_vals.append(float(vl))
            if soft_stopped:
                break

        if in_clone and r_idx == clone_rollouts:
            # Symmetrize log_std and cleanly reset actor Adam moments before PPO starts!
            ls_cur = pol_p["log_std"]
            ls_sym = 0.5 * (ls_cur + ls_cur[jp.asarray(MIRROR_J_PERM, dtype=jp.int32)])
            pol_p = dict(pol_p, log_std=jp.clip(ls_sym, SOCCER_LOG_STD_MIN, SOCCER_LOG_STD_MAX))
            opt_a = engine["tx_actor"].init(pol_p)

        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        lr_used = 0.0 if in_warmup else lr_step
        if (not in_clone) and (not in_warmup) and (not cold_actor):
            if soft_stopped or mean_kl > kl_hi:
                lr_actor = max(SOCCER_LR_ACTOR_MIN, lr_actor * 0.75)
            elif mean_kl < kl_lo and not soft_stopped:
                lr_actor = min(lr_actor_max, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, clone=in_clone, warmup=in_warmup, adam_updates=adam_updates,
            lr_actor=lr_used, mean_kl=mean_kl, sym_mse=float(np.mean(sym_vals)) if sym_vals else 0.0,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=float(np.mean(np.sum(np.asarray(traj["reward"]), axis=0))),
            kick_surv=kick_surv, abort_surv=abort_surv, loco_surv=loco_surv,
            hit_rate=hit_rate, hit_rate_L=hit_rate_l, hit_rate_R=hit_rate_r,
            goal_success_rate=succ_rate,
            ball_speed_mps=mean_spd, ball_speed_L=mean_spd_l, ball_speed_R=mean_spd_r,
            min_tgt_dist_m=mean_dist, min_tgt_dist_L=mean_dist_l, min_tgt_dist_R=mean_dist_r,
            tilt_max=float(np.max(np.asarray(traj["tilt_max"]))),
            score=score,
        )
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)
        if (not in_clone) and (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score
            best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np
        best_rollout = total_rollouts
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    best_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_BEST.npz", best_policy_np,
        dict(arch=SOCCER_ARCH, phase=phase, role="BEST", rollout=best_rollout, score=best_score),
    )
    final_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_FINAL.npz", final_policy_np,
        dict(arch=SOCCER_ARCH, phase=phase, role="FINAL", rollout=total_rollouts, adam=adam_updates),
    )

    eval_modes = SOCCER_S2_CPU_EVAL_MODES if is_s2 else SOCCER_CPU_EVAL_MODES
    pass_lbl = "SOCCER_S2_PASS_REVIEW" if is_s2 else "SOCCER_S1_PASS_REVIEW"
    hold_lbl = "HOLD_SOCCER_S2" if is_s2 else "HOLD_SOCCER_S1"
    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / f"policy_{tag}_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / f"policy_{tag}_FINAL.npz", final_rec))
    for role, cpath, crec in unique_ckpts:
        pol, _ = load_soccer_checkpoint_npz(cpath)
        rdir = slot / f"cpu_eval_{role.lower()}"
        rdir.mkdir(mode=0o700)
        ep_rows = []
        for idx_e, spec in enumerate(eval_modes):
            ep_dir = rdir / f"episode_{idx_e:02d}"
            ep_dir.mkdir(mode=0o700)
            row = run_soccer_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec, lib=lib, is_s2=is_s2)
            ep_rows.append(row)
            print(f"{tag}_CPU_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = soccer_cpu_eval_disposition(ep_rows, phase=phase)
        eval_results[role] = dict(checkpoint=crec, disposition=disp, episodes=ep_rows)

    overall = pass_lbl if any(v["disposition"] == pass_lbl for v in eval_results.values()) else hold_lbl
    report = dict(
        phase=phase, contract_sha256=phase_sha(phase), lp1_pin=dict(n.CM_LP1_PIN),
        init_policy_receipt=init_rec,
        lp1_jax_numpy_max_diff=lp1_parity, solver_parity=parity,
        training_transitions=(SOCCER_S2_TRANSITIONS if is_s2 else SOCCER_TRANSITIONS),
        optimizer_updates=adam_updates,
        optimizer_updates_cap=(SOCCER_S2_MAX_ADAM if is_s2 else SOCCER_MAX_ADAM),
        rollouts=rollout_logs, checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results, disposition=overall,
        scientific_acceptance=False, continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall, adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    xml_check = _dry_compile_soccer_xml(args, plan)
    lib = km.build_kick_library(getattr(args, "motion_npz_dir", None))
    init_rec = None
    if args.phase == SOCCER_S2_PHASE:
        _, init_rec = _load_init_policy_receipt(args)
    return dict(
        schema="IARL_SOCCER_ADMISSION_1", phase=args.phase, head=args.expected_head,
        host_sha256=phase_sha(args.phase), source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"], lp1_receipt=lp1_mat["receipt"],
        init_policy_receipt=init_rec,
        xml_preflight=xml_check,
        motion_sources=list(lib["sources"]),
        backend_contract=phase_contract(args.phase),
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

    started = time.monotonic()
    peak_gpu = 0
    gpu_uuid = None
    proc = None
    error = None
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
            sys.executable, "-B", "-m", "research.soccer.soccer_kick", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        if getattr(args, "init_policy", None):
            cmd.extend(["--init-policy", str(args.init_policy)])
        if getattr(args, "motion_npz_dir", None):
            cmd.extend(["--motion-npz-dir", str(args.motion_npz_dir)])
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < SOCCER_DEADLINE, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None:
                    gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"SOCCER_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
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
    ap.add_argument("command", choices=("plan", "run", "worker", "read"))
    ap.add_argument("phase", choices=(SOCCER_S1_PHASE, SOCCER_S2_PHASE))
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--output-root", type=Path, default=Path("/data/nguyenbui/iarl"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--init-policy", type=Path, default=None)
    ap.add_argument("--motion-npz-dir", type=str, default=None)
    ap.add_argument("--approve")
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "output_root"):
        setattr(args, nm, getattr(args, nm).absolute())
    if args.init_policy is not None:
        args.init_policy = args.init_policy.absolute()
    plan = n.frozen_plan()
    if args.command == "plan":
        source_admission(args.expected_head)
        print(json.dumps(admission(args, plan), sort_keys=True))
    elif args.command == "read":
        slot = slot_path(args.output_root, args.phase)
        need((slot / "evaluation.json").is_file(), "NO_EVALUATION")
        print((slot / "evaluation.json").read_text(encoding="utf-8"))
    elif args.command == "run":
        supervise(args, plan)
    else:
        run_worker(args, plan)


if __name__ == "__main__":
    main()
