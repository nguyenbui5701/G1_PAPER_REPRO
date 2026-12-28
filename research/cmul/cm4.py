"""CM4 — Multi-Part Bimanual ContactMimic + Dynamic Object Push PPO on Unitree G1.

Builds directly on the CM3-S4 PASS_REVIEW whole-body residual ContactMimic stack
and frozen LP1 locomotion/recovery parent (policy_0058097664.npz), extending from
single-part static contact to:
  1. Multi-part bimanual contact-command switching c_bar_t in {[0,0],[1,0],[0,1],[1,1]}
     (left_hand <-> Part A, right_hand <-> Part B, cross-hand contacts rejected as unwanted);
  2. Real dynamic sliding object interaction (passive 2.0 kg, 60 N*s/m damped push-bar
     mounted on a world X-axis slide joint with symmetric bimanual handles Part A/B);
  3. Mandatory live bimanual MJX-vs-CPU dynamic solver parity check before Adam update 1;
  4. Independent native CPU MuJoCo 3.2.7 (iterations=50, ls_iterations=20) evaluation across
     STANCE, CONTACT_OFF, LEFT_PUSH, RIGHT_PUSH, BOTH_PUSH, and +/-2 cm OOD bimanual pushes.

Host functions import no simulator/JAX. Native GPU execution requires an explicit
owner approval token on an exact clean reviewed HEAD and claims a one-use slot.
"""
from __future__ import annotations

import argparse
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

from . import cm3
from . import host_audit as h
from . import native_eval as n

NVCC_PATH = cm3.NVCC_PATH

# Stage & contract pins
CM4_S1_PHASE = "cm4-s1"
CM4_S1_PERMISSION = "CM4S1_R3_8M_4096SGD"
CM4_S2_PHASE = "cm4-s2"
CM4_S2_PERMISSION = "CM4S2_WARM_5M_2560SGD"
CM4_S3_PHASE = "cm4-s3"
CM4_S3_PERMISSION = "CM4S3_UPRIGHT_3M_1792SGD"
CM3_S4_ARCHIVE_SHA = "8da71fe62fd3859e863789aaf5985f73dc159c1450a4c0466d57f8e4b45dccf4"
CM4_S1_ARCHIVE_SHA = "2c8dde1862aee2a7bf7386e09ec882f788b51016940e5b9eaa47254f0601225d"
CM4_S2_ARCHIVE_SHA = "83e181b6107099f9c492a768e715618f9a059e9a039a133fd0925667c8425218"
CM4_S1_FINAL_PIN = dict(
    file="policy_CM4_S1_FINAL.npz",
    bytes=203082,
    sha256="577bba1d7af2102c241ebcb1066d9a703149a528d639a12c7a3fc84f09c25769",
    slot="iarl_cm4-s1_native_once_d630b277bb3775bed8eecf5a966c1703024252748e3eee0520e12fda340a59fa",
    arch="cm4_cmd_skip",
)
CM4_S2_FINAL_PIN = dict(
    file="policy_CM4_S2_FINAL.npz",
    bytes=203158,
    sha256="04e970cfdd0da09687f455f61b8af1f19727d5cb8ca25e71a71a989d47ef2b94",
    slot="iarl_cm4-s2_native_once_bd947e9a986ad4580ba9910107f754e026cf61b17b2d08ff700ea7ca247e3641",
    arch="cm4_cmd_skip",
)

# CM4-S2 warm-start bilateral-lock PPO constants (S1 constants above stay untouched)
CM4_S2_MODE_FRACTIONS = (0.14, 0.18, 0.18, 0.28, 0.14, 0.08)
CM4_S2_ROLLOUTS = 40
CM4_S2_TRANSITIONS = 1024 * 128 * CM4_S2_ROLLOUTS  # 5,242,880
CM4_S2_MAX_ADAM = CM4_S2_ROLLOUTS * 4 * 16  # 2,560
CM4_S2_CRITIC_WARMUP_ROLLOUTS = 3
CM4_S2_LR_ACTOR_INIT = 3.0e-4
CM4_S2_LR_ACTOR_MIN = 1.0e-4
CM4_S2_LR_ACTOR_MAX = 1.2e-3
CM4_S2_LOG_STD_MIN = float(math.log(0.03))
CM4_S2_TARGET_FORCE_N = 6.5
CM4_S2_SOFT_PART_N = 13.0
CM4_S2_SOFT_TOT_N = 19.0
CM4_S2_APP_SOFT_N = 8.0

# CM4-S3 upright post-hold lock PPO constants (warm-started from S2 FINAL; S1/S2 stay untouched)
CM4_S3_ROLLOUTS = 28
CM4_S3_TRANSITIONS = 1024 * 128 * CM4_S3_ROLLOUTS  # 3,670,016
CM4_S3_MAX_ADAM = CM4_S3_ROLLOUTS * 4 * 16  # 1,792
CM4_S3_CRITIC_WARMUP_ROLLOUTS = 4
CM4_S3_LR_ACTOR_INIT = 2.0e-4
CM4_S3_LR_ACTOR_MIN = 8.0e-5
CM4_S3_LR_ACTOR_MAX = 6.0e-4
CM4_S3_TARGET_FORCE_N = 6.0
CM4_S3_BOTH_DISP_CAP_M = 0.085
CM4_S3_BOTH_VX_CAP_M_S = 0.15
CM4_S3_TILT_SOFT_DEG = 4.5
CM4_S3_DRIFT_SOFT_M = 0.045

# Symmetric bimanual handle geometry on dynamic sliding cart (m)
# Part A matches CM2/CM3 left-hand target verbatim; Part B mirrors Y for G1 right hand.
PART_A_LOCAL = np.array([0.25864405252503236, 0.21734466330332114, 0.6848042174799355], dtype=np.float64)
PART_B_LOCAL = np.array([0.25864405252503236, -0.21734466330332114, 0.6848042174799355], dtype=np.float64)
PART_RADIUS_M = 0.025
CART_MASS_KG = 2.0
CART_DAMPING_NS_M = 60.0
NO_OBJECT_CART_X = 10.0

# Network & observation dimensions
ACTION_DIM = 29
CM4_CMD_DIM = 28  # c_bar(2)+intent(2)+app_alpha(2)+pA(3)+hLA(3)+pB(3)+hRB(3)+cart(2)+cue(3)+drift(3)+clock(2)
CM4_ACTOR_OBS_DIM = 103 + CM4_CMD_DIM  # 131
CM4_PRIV_DIM = 10  # pair_LA, pair_RB, unwanted, self, gap_LA, gap_RB, foot_L, foot_R, cart_x, cart_vx
CM4_CRITIC_OBS_DIM = CM4_ACTOR_OBS_DIM + CM4_PRIV_DIM  # 141
CM4_HIDDEN_DIMS = (192, 96)

# Symmetric bimanual residual authority + causal EMA filter (proven in CM3-S4)
CM4_RES_CAP_RAD = np.array([0.15] * 12 + [0.20] * 3 + [0.45] * 7 + [0.45] * 7, dtype=np.float32)
CM4_RES_EMA_BETA = 0.40
CM4_INIT_LOG_STD = np.log(np.array([0.10] * 12 + [0.12] * 3 + [0.16] * 7 + [0.16] * 7, dtype=np.float32))
CM4_LOG_STD_MIN = float(math.log(0.02))
CM4_LOG_STD_MAX = float(math.log(0.35))

# 6 balanced training modes decoupling L/R contact channels + dynamic OOD push
MODE_OFF = 0
MODE_LEFT_ONLY = 1
MODE_RIGHT_ONLY = 2
MODE_BOTH_PUSH = 3
MODE_PERTURBED_MULTI = 4
MODE_NO_OBJECT = 5
CM4_MODE_NAMES = ("CONTACT_OFF", "LEFT_ONLY", "RIGHT_ONLY", "BOTH_PUSH", "PERTURBED_MULTI", "NO_OBJECT")
CM4_MODE_FRACTIONS = (0.18, 0.20, 0.20, 0.20, 0.12, 0.10)
CM4_PERTURB_X_RANGE = (-0.025, 0.020)

# Solver, PPO budget & guards
CM4_MJX_SOLVER_ITER = 8
CM4_MJX_SOLVER_LS_ITER = 8
CPU_EVAL_SOLVER_ITER = 50
CPU_EVAL_SOLVER_LS_ITER = 20

N_ENVS = 1024
HORIZON = 128
CM4_ROLLOUTS = 64
CM4_TRANSITIONS = N_ENVS * HORIZON * CM4_ROLLOUTS  # 8,388,608
CM4_EPOCHS = 4
CM4_MINIBATCHES = 16
CM4_MAX_ADAM = CM4_ROLLOUTS * CM4_EPOCHS * CM4_MINIBATCHES  # 4,096

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.20
CM4_REWARD_SCALE = 0.02
CM4_VALUE_COEF = 0.50
CM4_ENTROPY_COEF = 0.0005
CM4_ACTOR_GRAD_NORM = 0.5
CM4_CRITIC_GRAD_NORM = 1.0
CM4_LR_ACTOR_INIT = 6e-4
CM4_LR_ACTOR_MIN = 1.5e-4
CM4_LR_ACTOR_MAX = 2.0e-3
CM4_LR_CRITIC = 3e-3
CM4_TARGET_KL_LO = 0.008
CM4_TARGET_KL_HI = 0.025
CM4_SOFT_KL = 0.06
CM4_HARD_KL = 0.20

CM4_DEADLINE = 5400
GPU_CAP = n.GPU_CAP
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = n.FREE_RESERVE

CM4_GUARD = dict(
    n.GUARDS["cm2"],
    per_part_force_cap_N=20.0,
    total_bimanual_force_cap_N=25.0,
    unwanted_force_cap_N=1.0,
    self_force_cap_N=1.0,
    single_push_disp_min_m=0.025,
    bimanual_push_disp_min_m=0.050,
    off_disp_max_m=0.002,
    hold_dwell_min_controls=10,
)

# 7 independent native CPU MuJoCo evaluation modes:
# (mode_name, presence, intent_L, intent_R, active_sched, init_cart_x_m)
CM4_CPU_EVAL_MODES = (
    ("CM4_STANCE", False, False, False, False, 0.0),
    ("CM4_CONTACT_OFF", True, False, False, True, 0.0),
    ("CM4_LEFT_PUSH", True, True, False, True, 0.0),
    ("CM4_RIGHT_PUSH", True, False, True, True, 0.0),
    ("CM4_BOTH_PUSH", True, True, True, True, 0.0),
    ("CM4_OOD_BOTH_PLUS", True, True, True, True, 0.02),
    ("CM4_OOD_BOTH_MINUS", True, True, True, True, -0.02),
)


def need(ok, label):
    if not ok:
        raise RuntimeError("CM4_" + label)


def s1_contract():
    return dict(
        schema="IARL_CM4_BIMANUAL_DYNAMIC_PUSH_PPO_S1",
        execution_revision="cm4_parity_disp_gate_fix",
        parent_cm3_s4_sha256=cm3.s4_contract_sha(),
        cm3_s4_archive_sha256=CM3_S4_ARCHIVE_SHA,
        parent_cm2_r11_sha256=n.phase_sha("cm2-r11"),
        lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm4_cmd_skip",
        actor_obs_dim=CM4_ACTOR_OBS_DIM,
        critic_obs_dim=CM4_CRITIC_OBS_DIM,
        cmd_skip_dim=CM4_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(CM4_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 6) for x in CM4_RES_CAP_RAD],
        res_ema_beta=CM4_RES_EMA_BETA,
        fall_only_training_termination=True,
        part_A_local_m=[round(float(x), 8) for x in PART_A_LOCAL],
        part_B_local_m=[round(float(x), 8) for x in PART_B_LOCAL],
        part_radius_m=PART_RADIUS_M,
        cart_mass_kg=CART_MASS_KG,
        cart_damping_Ns_m=CART_DAMPING_NS_M,
        modes=list(CM4_MODE_NAMES),
        mode_fractions=list(CM4_MODE_FRACTIONS),
        perturb_x_range_m=list(CM4_PERTURB_X_RANGE),
        mjx_solver_iterations=CM4_MJX_SOLVER_ITER,
        mjx_solver_ls_iterations=CM4_MJX_SOLVER_LS_ITER,
        cpu_eval_solver_iterations=CPU_EVAL_SOLVER_ITER,
        cpu_eval_solver_ls_iterations=CPU_EVAL_SOLVER_LS_ITER,
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=CM4_ROLLOUTS,
        training_transitions_cap=CM4_TRANSITIONS,
        ppo_epochs=CM4_EPOCHS,
        ppo_minibatches=CM4_MINIBATCHES,
        optimizer_updates_cap=CM4_MAX_ADAM,
        reward_scale=CM4_REWARD_SCALE,
        separate_actor_critic_opt=True,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_eps=CLIP_EPS,
        value_coef=CM4_VALUE_COEF,
        entropy_coef=CM4_ENTROPY_COEF,
        actor_max_grad_norm=CM4_ACTOR_GRAD_NORM,
        critic_max_grad_norm=CM4_CRITIC_GRAD_NORM,
        lr_actor_bounds=[CM4_LR_ACTOR_MIN, CM4_LR_ACTOR_INIT, CM4_LR_ACTOR_MAX],
        lr_critic=CM4_LR_CRITIC,
        target_kl_band=[CM4_TARGET_KL_LO, CM4_TARGET_KL_HI],
        soft_kl=CM4_SOFT_KL,
        hard_kl=CM4_HARD_KL,
        cpu_eval_modes=[m[0] for m in CM4_CPU_EVAL_MODES],
        cpu_eval_controls_per_ckpt=len(CM4_CPU_EVAL_MODES) * HORIZON,
        guard=dict(CM4_GUARD),
        runtime_authorized=False,
    )


def s1_contract_sha():
    return h.sha(h.canonical(s1_contract()))


def s2_contract():
    return dict(
        s1_contract(),
        schema="IARL_CM4_BIMANUAL_DYNAMIC_PUSH_PPO_S2",
        execution_revision="cm4_s2_warmstart_bilateral_lock",
        parent_cm4_s1_sha256=s1_contract_sha(),
        cm4_s1_archive_sha256=CM4_S1_ARCHIVE_SHA,
        init_policy_pin=dict(CM4_S1_FINAL_PIN),
        critic_warmup_rollouts=CM4_S2_CRITIC_WARMUP_ROLLOUTS,
        mode_fractions=list(CM4_S2_MODE_FRACTIONS),
        perturbed_split="1/4_L_1/4_R_2/4_BOTH",
        rollouts=CM4_S2_ROLLOUTS,
        training_transitions_cap=CM4_S2_TRANSITIONS,
        optimizer_updates_cap=CM4_S2_MAX_ADAM,
        lr_actor_bounds=[CM4_S2_LR_ACTOR_MIN, CM4_S2_LR_ACTOR_INIT, CM4_S2_LR_ACTOR_MAX],
        log_std_min=round(CM4_S2_LOG_STD_MIN, 6),
        target_force_N=CM4_S2_TARGET_FORCE_N,
        soft_part_force_N=CM4_S2_SOFT_PART_N,
        soft_total_force_N=CM4_S2_SOFT_TOT_N,
        approach_soft_force_N=CM4_S2_APP_SOFT_N,
        bilateral_min_substep_credit=True,
        bilateral_force_balance_and_waist_yaw=True,
        runtime_authorized=False,
    )


def s2_contract_sha():
    return h.sha(h.canonical(s2_contract()))


def s3_contract():
    return dict(
        s2_contract(),
        schema="IARL_CM4_BIMANUAL_DYNAMIC_PUSH_PPO_S3",
        execution_revision="cm4_s3_upright_posthold_lock",
        parent_cm4_s2_sha256=s2_contract_sha(),
        cm4_s2_archive_sha256=CM4_S2_ARCHIVE_SHA,
        init_policy_pin=dict(CM4_S2_FINAL_PIN),
        critic_warmup_rollouts=CM4_S3_CRITIC_WARMUP_ROLLOUTS,
        rollouts=CM4_S3_ROLLOUTS,
        training_transitions_cap=CM4_S3_TRANSITIONS,
        optimizer_updates_cap=CM4_S3_MAX_ADAM,
        lr_actor_bounds=[CM4_S3_LR_ACTOR_MIN, CM4_S3_LR_ACTOR_INIT, CM4_S3_LR_ACTOR_MAX],
        target_force_N=CM4_S3_TARGET_FORCE_N,
        both_disp_cap_m=CM4_S3_BOTH_DISP_CAP_M,
        both_vx_cap_m_s=CM4_S3_BOTH_VX_CAP_M_S,
        tilt_soft_deg=CM4_S3_TILT_SOFT_DEG,
        drift_soft_m=CM4_S3_DRIFT_SOFT_M,
        post_recontact_penalty=8.0,
        post_retract_clearance_m=0.040,
        runtime_authorized=False,
    )


def s3_contract_sha():
    return h.sha(h.canonical(s3_contract()))


def phase_sha(phase):
    if phase == CM4_S1_PHASE:
        return s1_contract_sha()
    if phase == CM4_S2_PHASE:
        return s2_contract_sha()
    if phase == CM4_S3_PHASE:
        return s3_contract_sha()
    raise RuntimeError("CM4_UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == CM4_S1_PHASE:
        return CM4_S1_PERMISSION
    if phase == CM4_S2_PHASE:
        return CM4_S2_PERMISSION
    if phase == CM4_S3_PHASE:
        return CM4_S3_PERMISSION
    raise RuntimeError("CM4_UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm3.source_admission(head)
    p = Path(__file__).resolve()
    need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", "HEAD:research/cmul/cm4.py"), "SOURCE_FILE_cm4.py")


# ---------------------------------------------------------------------------
# Pure-NumPy Bimanual Multi-Part Observation, Actor, Contact, & Reward Kernels
# ---------------------------------------------------------------------------

def build_cm4_actor_obs_np(
    obs_103,
    lp1_mean,
    lp1_std,
    intent_l,
    intent_r,
    step_t,
    pelvis_pos,
    imu_matrix,
    hand_l_pos,
    hand_r_pos,
    part_a_pos,
    part_b_pos,
    cart_x,
    cart_vx,
    cue_3,
    qpos_root_xy,
    yaw,
    ref_xy,
    ref_yaw,
    *,
    mask_target=False,
):
    """Build 131D proprioception + bimanual multi-part ContactMimic actor observation.

    No privileged contact forces enter the actor. c_bar_t = [c_L, c_R] is active ONLY
    during [64, 96) for the commanded hand(s). Tracks live dynamic cart part positions.
    """
    obs_103 = np.asarray(obs_103, dtype=np.float32)
    need(obs_103.shape == (103,) and np.isfinite(obs_103).all(), "OBS103_SHAPE")
    norm_103 = (obs_103 - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    il = bool(intent_l)
    ir = bool(intent_r)
    in_hold = 64 <= int(step_t) < 96
    c_bar = np.array([1.0 if (il and in_hold) else 0.0, 1.0 if (ir and in_hold) else 0.0], dtype=np.float32)
    intent = np.array([1.0 if il else 0.0, 1.0 if ir else 0.0], dtype=np.float32)
    app = np.array([cm3.s4_approach_alpha(step_t, il), cm3.s4_approach_alpha(step_t, ir)], dtype=np.float32)
    R = np.asarray(imu_matrix, dtype=np.float64).reshape(3, 3)
    cue = np.asarray(cue_3, dtype=np.float32).reshape(3)
    if mask_target:
        p_a = np.zeros(3, dtype=np.float32)
        h_la = np.zeros(3, dtype=np.float32)
        p_b = np.zeros(3, dtype=np.float32)
        h_rb = np.zeros(3, dtype=np.float32)
        cart_f = np.zeros(2, dtype=np.float32)
    else:
        pp = np.asarray(pelvis_pos, float)
        pa = np.asarray(part_a_pos, float)
        pb = np.asarray(part_b_pos, float)
        p_a = (R.T @ (pa - pp) / 0.5).astype(np.float32)
        h_la = (R.T @ (pa - np.asarray(hand_l_pos, float)) / 0.3).astype(np.float32)
        p_b = (R.T @ (pb - pp) / 0.5).astype(np.float32)
        h_rb = (R.T @ (pb - np.asarray(hand_r_pos, float)) / 0.3).astype(np.float32)
        cart_f = np.array([np.clip(float(cart_x) / 0.10, -2.0, 4.0), np.clip(float(cart_vx) / 0.30, -3.0, 3.0)], dtype=np.float32)
    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(float(step_t) / float(HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)
    out = np.concatenate([norm_103, c_bar, intent, app, p_a, h_la, p_b, h_rb, cart_f, cue, drift, clock]).astype(np.float32)
    need(out.shape == (CM4_ACTOR_OBS_DIM,) and np.isfinite(out).all(), "ACTOR_OBS_131")
    return out


def build_cm4_critic_obs_np(actor_obs_131, pair_la, pair_rb, unwanted, self_f, gap_la, gap_rb, foot_l, foot_r, cart_x, cart_vx):
    """Build 141D privileged critic observation (training only)."""
    priv = np.array(
        [
            pair_la / 10.0, pair_rb / 10.0, unwanted / 10.0, self_f / 10.0,
            np.clip(gap_la / 0.1, -1.0, 5.0), np.clip(gap_rb / 0.1, -1.0, 5.0),
            foot_l / 300.0, foot_r / 300.0,
            np.clip(cart_x / 0.10, -2.0, 4.0), np.clip(cart_vx / 0.30, -3.0, 3.0),
        ],
        dtype=np.float32,
    )
    out = np.concatenate([np.asarray(actor_obs_131, dtype=np.float32), priv]).astype(np.float32)
    need(out.shape == (CM4_CRITIC_OBS_DIM,) and np.isfinite(out).all(), "CRITIC_OBS_141")
    return out


def init_cm4_params_np(seed=26021901):
    """Initialize CM4 28D bimanual command-skip actor (zero-init head) + 141D critic."""
    rng = np.random.default_rng(seed)

    def _w(din, dout, zero=False):
        return np.zeros((din, dout), dtype=np.float32) if zero else (
            rng.standard_normal((din, dout)).astype(np.float32) / math.sqrt(din)
        )

    def _b(dout):
        return np.zeros((dout,), dtype=np.float32)

    policy_layers = {
        "0": dict(w=_w(CM4_ACTOR_OBS_DIM, CM4_HIDDEN_DIMS[0]), b=_b(CM4_HIDDEN_DIMS[0])),
        "1": dict(w=_w(CM4_HIDDEN_DIMS[0] + CM4_CMD_DIM, CM4_HIDDEN_DIMS[1]), b=_b(CM4_HIDDEN_DIMS[1])),
        "2": dict(w=_w(CM4_HIDDEN_DIMS[1] + CM4_CMD_DIM, ACTION_DIM, zero=True), b=_b(ACTION_DIM)),
    }
    value_layers = {
        "0": dict(w=_w(CM4_CRITIC_OBS_DIM, CM4_HIDDEN_DIMS[0]), b=_b(CM4_HIDDEN_DIMS[0])),
        "1": dict(w=_w(CM4_HIDDEN_DIMS[0], CM4_HIDDEN_DIMS[1]), b=_b(CM4_HIDDEN_DIMS[1])),
        "2": dict(w=_w(CM4_HIDDEN_DIMS[1], 1, zero=True), b=_b(1)),
    }
    return dict(
        policy=dict(layers=policy_layers, log_std=CM4_INIT_LOG_STD.copy()),
        value=value_layers,
    )


def cm4_actor_np(policy_params, actor_obs_131):
    """Pure-NumPy 28D command-skip forward matching JAX CM4 actor bit-for-bit."""
    x = np.asarray(actor_obs_131, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"])
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
    mu = np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), CM4_LOG_STD_MIN, CM4_LOG_STD_MAX)
    return mu.astype(np.float32), ls.astype(np.float32)


def load_cm4_checkpoint_npz(path):
    """Load and validate pure-NumPy CM4 bimanual command-skip checkpoint."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == "cm4_cmd_skip", "CKPT_ARCH")
        layer_shapes = (
            (CM4_ACTOR_OBS_DIM, CM4_HIDDEN_DIMS[0]),
            (CM4_HIDDEN_DIMS[0] + CM4_CMD_DIM, CM4_HIDDEN_DIMS[1]),
            (CM4_HIDDEN_DIMS[1] + CM4_CMD_DIM, ACTION_DIM),
        )
        layers = {}
        for i, (din, dout) in enumerate(layer_shapes):
            w = np.asarray(z[f"w_{i}"], dtype=np.float32)
            b = np.asarray(z[f"b_{i}"], dtype=np.float32)
            need(w.shape == (din, dout) and b.shape == (dout,) and np.isfinite(w).all() and np.isfinite(b).all(), f"CKPT_L{i}")
            layers[str(i)] = dict(w=w, b=b)
        log_std = np.asarray(z["log_std"], dtype=np.float32)
        need(log_std.shape == (ACTION_DIM,) and np.isfinite(log_std).all(), "CKPT_LOG_STD")
    return dict(layers=layers, log_std=log_std), meta


def mjx_bimanual_contacts(
    xp, geom, address, dim, dist, margin, efc_force,
    part_a, part_b, hand_l, hand_r, floor, left_foot, right_foot,
):
    """Vectorized pyramidal condim=1/3 normal-force decoder for bimanual Part A/B contacts.

    Intended pairs: left_hand <-> part_A (pair_la) and right_hand <-> part_B (pair_rb).
    Cross-hand contacts (left_hand <-> part_B, right_hand <-> part_A) and any other
    body <-> part or non-foot <-> floor contacts are strictly classified as unwanted.
    """
    n_efc = efc_force.shape[0]
    efc_pad = xp.concatenate([efc_force, xp.zeros((4,), dtype=efc_force.dtype)], axis=0)
    idx = xp.clip(address, 0, n_efc)
    edges = efc_pad[idx[:, None] + xp.arange(4)]
    normal_3 = xp.maximum(0.0, xp.sum(edges, axis=1))
    normal_1 = xp.maximum(0.0, edges[:, 0])
    normal = xp.where(dim == 1, normal_1, normal_3)
    valid_geom = (geom[:, 0] >= 0) & (geom[:, 1] >= 0)
    valid_dim = ((dim == 3) & (address <= n_efc - 4)) | ((dim == 1) & (address <= n_efc - 1))
    active = valid_geom & (dist <= margin) & (address >= 0) & valid_dim
    finite_ok = xp.all((~active) | xp.where(dim == 1, xp.isfinite(edges[:, 0]), xp.all(xp.isfinite(edges), axis=1)))
    f = xp.where(active, normal, 0.0)

    g0, g1 = geom[:, 0], geom[:, 1]
    is_a = (g0 == part_a) | (g1 == part_a)
    is_b = (g0 == part_b) | (g1 == part_b)
    is_part = is_a | is_b
    is_hl = (g0 == hand_l) | (g1 == hand_l)
    is_hr = (g0 == hand_r) | (g1 == hand_r)
    is_floor = (g0 == floor) | (g1 == floor)
    is_lf = (g0 == left_foot) | (g1 == left_foot)
    is_rf = (g0 == right_foot) | (g1 == right_foot)

    intended_la = is_a & is_hl
    intended_rb = is_b & is_hr
    pair_la = xp.sum(xp.where(intended_la, f, 0.0))
    pair_rb = xp.sum(xp.where(intended_rb, f, 0.0))
    total_part = xp.sum(xp.where(is_part, f, 0.0))
    unwanted_part = xp.sum(xp.where(is_part & (~intended_la) & (~intended_rb), f, 0.0))
    foot_l = xp.sum(xp.where(is_floor & is_lf, f, 0.0))
    foot_r = xp.sum(xp.where(is_floor & is_rf, f, 0.0))
    unwanted_floor = xp.sum(xp.where(is_floor & (~is_lf) & (~is_rf) & (~is_part), f, 0.0))
    self_f = xp.sum(xp.where((~is_part) & (~is_floor), f, 0.0))
    unwanted = unwanted_part + unwanted_floor
    foot_support = (foot_l >= 1.0).astype(xp.int32) + (foot_r >= 1.0).astype(xp.int32)
    return pair_la, pair_rb, total_part, unwanted, self_f, foot_l, foot_r, foot_support, finite_ok


def cm4_hand_reward_np(intent, obj_present, step_t, gap, f_mean, f_max, n_ge1, dwell_cur):
    """Symmetric per-hand contact-following reward (matches JAX CM4 exactly)."""
    if not bool(obj_present):
        return 0.0
    in_app = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    all_ge1 = 1.0 if n_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_ge1 > 0 else 0.0
    if bool(intent):
        if in_app:
            g_ref = 0.035 - 0.032 * float(np.clip((step_t - 16.0) / 38.0, 0.0, 1.0))
            return (
                1.5 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 1.5 * math.exp(-abs(gap - g_ref) / 0.025)
                - 1.5 * max(0.0, f_max - 10.0) / 10.0
            )
        if in_hold:
            return (
                2.0 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 2.0 * math.exp(-max(0.0, gap) / 0.015)
                + 0.8 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                + 2.5 * (float(n_ge1) / 10.0)
                + 2.5 * all_ge1
                + 1.5 * math.exp(-((f_mean - 5.5) / 3.0) ** 2) * any_ge1
                + 0.20 * float(min(int(dwell_cur), 16)) * all_ge1
                - 2.0 * max(0.0, f_max - 14.0) / 6.0
            )
        pen_idle = (step_t < 16) or (step_t >= 100)
        return 0.8 * float(np.clip(gap / 0.020, 0.0, 1.0)) - 2.0 * (1.0 if (pen_idle and f_max >= 0.5) else 0.0)
    # Uncommanded hand when object is present: clear separation & zero false positives
    return (
        1.2 * float(np.clip(gap / 0.025, 0.0, 1.0))
        - 3.0 * (1.0 if f_max >= 0.2 else 0.0)
        - 5.0 * (1.0 if f_max >= 1.0 else 0.0)
    )


def cm4_step_reward_np(
    intent_l,
    intent_r,
    obj_present,
    step_t,
    gap_la,
    f_la_mean,
    f_la_max,
    n_la_ge1,
    dwell_l_cur,
    gap_rb,
    f_rb_mean,
    f_rb_max,
    n_rb_ge1,
    dwell_r_cur,
    bilat_dwell_cur,
    cart_disp,
    cart_vx,
    unwanted_max,
    self_max,
    total_part_max,
    foot_sup_min,
    foot_slip_rmse,
    root_z_min,
    tilt_max_deg,
    jnt_ex_max,
    dx_l,
    dy_l,
    dyaw,
    delta_q,
    prev_delta_q,
):
    """Pure-NumPy reference of CM4 bimanual + dynamic-push reward (matches JAX CM4 exactly)."""
    il = bool(intent_l)
    ir = bool(intent_r)
    op = bool(obj_present)
    in_hold = 64 <= step_t < 96

    r_l = cm4_hand_reward_np(il, op, step_t, gap_la, f_la_mean, f_la_max, n_la_ge1, dwell_l_cur)
    r_r = cm4_hand_reward_np(ir, op, step_t, gap_rb, f_rb_mean, f_rb_max, n_rb_ge1, dwell_r_cur)
    r_contact = r_l + r_r

    if not op:
        r_contact += 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * float(np.mean(np.square(delta_q)))
    elif (il or ir) and in_hold:
        both_all = 1.0 if (il and ir and n_la_ge1 >= 10 and n_rb_ge1 >= 10) else 0.0
        any_cmd_touch = 1.0 if ((il and n_la_ge1 > 0) or (ir and n_rb_ge1 > 0)) else 0.0
        v_ref = 0.15 if (il and ir) else 0.08
        x_ref = 0.09 if (il and ir) else 0.05
        r_contact += 2.5 * both_all + 0.25 * float(min(int(bilat_dwell_cur), 16)) * both_all
        r_contact += 2.0 * float(np.clip(cart_vx / v_ref, 0.0, 1.2)) * any_cmd_touch
        r_contact += 2.0 * float(np.clip(cart_disp / x_ref, 0.0, 1.2))
    elif (not il) and (not ir):
        r_contact -= 3.0 * (1.0 if abs(cart_disp) > 0.002 else 0.0)

    r_stab = (
        1.2 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 0.04 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.005 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 6.0 * (1.0 if f_la_max > 20.0 else 0.0)
        - 6.0 * (1.0 if f_rb_max > 20.0 else 0.0)
        - 6.0 * (1.0 if total_part_max > 25.0 else 0.0)
        - 4.0 * float(np.clip((total_part_max - 25.0) / 20.0, 0.0, 2.0))
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
    )
    return float(r_contact + r_stab + r_safe)


def cm4_s2_hand_reward_np(intent, obj_present, step_t, gap, f_mean, f_max, n_ge1, dwell_cur):
    """CM4-S2 per-hand reward: 6.5 N flicker-free target + tight 8 N approach / 13 N hold soft caps."""
    if not bool(obj_present):
        return 0.0
    in_app = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    all_ge1 = 1.0 if n_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_ge1 > 0 else 0.0
    if bool(intent):
        if in_app:
            g_ref = 0.035 - 0.032 * float(np.clip((step_t - 16.0) / 38.0, 0.0, 1.0))
            return (
                1.5 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 1.5 * math.exp(-abs(gap - g_ref) / 0.025)
                - 2.0 * max(0.0, f_max - CM4_S2_APP_SOFT_N) / 8.0
            )
        if in_hold:
            return (
                2.0 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 2.0 * math.exp(-max(0.0, gap) / 0.015)
                + 0.8 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                + 2.5 * (float(n_ge1) / 10.0)
                + 2.5 * all_ge1
                + 1.8 * math.exp(-((f_mean - CM4_S2_TARGET_FORCE_N) / 2.5) ** 2) * any_ge1
                + 0.20 * float(min(int(dwell_cur), 16)) * all_ge1
                - 2.5 * max(0.0, f_max - CM4_S2_SOFT_PART_N) / 5.0
            )
        pen_idle = (step_t < 16) or (step_t >= 100)
        return 0.8 * float(np.clip(gap / 0.020, 0.0, 1.0)) - 2.0 * (1.0 if (pen_idle and f_max >= 0.5) else 0.0)
    return (
        1.2 * float(np.clip(gap / 0.025, 0.0, 1.0))
        - 3.0 * (1.0 if f_max >= 0.2 else 0.0)
        - 5.0 * (1.0 if f_max >= 1.0 else 0.0)
    )


def cm4_s2_step_reward_np(
    intent_l, intent_r, obj_present, step_t,
    gap_la, f_la_mean, f_la_max, n_la_ge1, dwell_l_cur,
    gap_rb, f_rb_mean, f_rb_max, n_rb_ge1, dwell_r_cur, bilat_dwell_cur,
    cart_disp, cart_vx, waist_yaw,
    unwanted_max, self_max, total_part_max,
    foot_sup_min, foot_slip_rmse, root_z_min, tilt_max_deg, jnt_ex_max,
    dx_l, dy_l, dyaw, delta_q, prev_delta_q,
):
    """Pure-NumPy CM4-S2 reward: min(n_L,n_R) bilateral credit, L/R force balance, waist_yaw alignment."""
    il = bool(intent_l); ir = bool(intent_r); op = bool(obj_present)
    in_hold = 64 <= step_t < 96
    r_l = cm4_s2_hand_reward_np(il, op, step_t, gap_la, f_la_mean, f_la_max, n_la_ge1, dwell_l_cur)
    r_r = cm4_s2_hand_reward_np(ir, op, step_t, gap_rb, f_rb_mean, f_rb_max, n_rb_ge1, dwell_r_cur)
    r_contact = r_l + r_r

    if not op:
        r_contact += 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * float(np.mean(np.square(delta_q)))
    elif il and ir and in_hold:
        min_sub = float(min(int(n_la_ge1), int(n_rb_ge1))) / 10.0
        both_all = 1.0 if (n_la_ge1 >= 10 and n_rb_ge1 >= 10) else 0.0
        both_any = 1.0 if (n_la_ge1 > 0 and n_rb_ge1 > 0) else 0.0
        r_contact += (
            2.5 * min_sub + 2.5 * both_all + 0.30 * float(min(int(bilat_dwell_cur), 16)) * both_all
            + 1.2 * math.exp(-((f_la_mean - f_rb_mean) / 2.5) ** 2) * both_any
            + 2.0 * float(np.clip(cart_vx / 0.18, 0.0, 1.2)) * min_sub
            + 2.0 * float(np.clip(cart_disp / 0.10, 0.0, 1.2)) * min_sub
            - 1.5 * float(waist_yaw) * float(waist_yaw)
        )
    elif (il or ir) and in_hold:
        touch_frac = float(n_la_ge1 if il else n_rb_ge1) / 10.0
        r_contact += (
            2.0 * float(np.clip(cart_vx / 0.08, 0.0, 1.2)) * touch_frac
            + 2.0 * float(np.clip(cart_disp / 0.05, 0.0, 1.2)) * (1.0 if touch_frac > 0.0 else 0.0)
        )
    elif (not il) and (not ir):
        r_contact -= 3.0 * (1.0 if abs(cart_disp) > 0.002 else 0.0)

    r_stab = (
        1.2 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 0.04 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.005 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 6.0 * (1.0 if f_la_max > 20.0 else 0.0)
        - 6.0 * (1.0 if f_rb_max > 20.0 else 0.0)
        - 2.5 * max(0.0, total_part_max - CM4_S2_SOFT_TOT_N) / 6.0
        - 6.0 * (1.0 if total_part_max > 25.0 else 0.0)
        - 4.0 * float(np.clip((total_part_max - 25.0) / 20.0, 0.0, 2.0))
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
    )
    return float(r_contact + r_stab + r_safe)


def cm4_s3_hand_reward_np(intent, obj_present, step_t, gap, f_mean, f_max, n_ge1, dwell_cur):
    """CM4-S3 per-hand reward: 6.0 N balanced target + strong post-hold 40 mm retract & -8 recontact guard."""
    if not bool(obj_present):
        return 0.0
    in_app = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    all_ge1 = 1.0 if n_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_ge1 > 0 else 0.0
    if bool(intent):
        if in_app:
            g_ref = 0.035 - 0.032 * float(np.clip((step_t - 16.0) / 38.0, 0.0, 1.0))
            return (
                1.5 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 1.5 * math.exp(-abs(gap - g_ref) / 0.025)
                - 2.0 * max(0.0, f_max - CM4_S2_APP_SOFT_N) / 8.0
            )
        if in_hold:
            return (
                2.0 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 2.0 * math.exp(-max(0.0, gap) / 0.015)
                + 0.8 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                + 2.5 * (float(n_ge1) / 10.0)
                + 2.5 * all_ge1
                + 1.8 * math.exp(-((f_mean - CM4_S3_TARGET_FORCE_N) / 2.5) ** 2) * any_ge1
                + 0.20 * float(min(int(dwell_cur), 16)) * all_ge1
                - 2.5 * max(0.0, f_max - CM4_S2_SOFT_PART_N) / 5.0
            )
        if step_t >= 100:
            return 1.2 * float(np.clip(gap / 0.040, 0.0, 1.0)) - 8.0 * (1.0 if f_max >= 0.5 else 0.0)
        pen_pre = step_t < 16
        return 0.8 * float(np.clip(gap / 0.020, 0.0, 1.0)) - 2.0 * (1.0 if (pen_pre and f_max >= 0.5) else 0.0)
    return (
        1.2 * float(np.clip(gap / 0.025, 0.0, 1.0))
        - 3.0 * (1.0 if f_max >= 0.2 else 0.0)
        - 5.0 * (1.0 if f_max >= 1.0 else 0.0)
    )


def cm4_s3_step_reward_np(
    intent_l, intent_r, obj_present, step_t,
    gap_la, f_la_mean, f_la_max, n_la_ge1, dwell_l_cur,
    gap_rb, f_rb_mean, f_rb_max, n_rb_ge1, dwell_r_cur, bilat_dwell_cur,
    cart_disp, cart_vx, waist_yaw,
    unwanted_max, self_max, total_part_max,
    foot_sup_min, foot_slip_rmse, root_z_min, tilt_max_deg, jnt_ex_max,
    dx_l, dy_l, dyaw, delta_q, prev_delta_q,
):
    """Pure-NumPy CM4-S3 reward: 8.5 cm push cap + >4.5 deg tilt / >4.5 cm drift braking + -8 post-recontact."""
    il = bool(intent_l); ir = bool(intent_r); op = bool(obj_present)
    in_hold = 64 <= step_t < 96
    r_l = cm4_s3_hand_reward_np(il, op, step_t, gap_la, f_la_mean, f_la_max, n_la_ge1, dwell_l_cur)
    r_r = cm4_s3_hand_reward_np(ir, op, step_t, gap_rb, f_rb_mean, f_rb_max, n_rb_ge1, dwell_r_cur)
    r_contact = r_l + r_r

    if not op:
        r_contact += 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * float(np.mean(np.square(delta_q)))
    elif il and ir and in_hold:
        min_sub = float(min(int(n_la_ge1), int(n_rb_ge1))) / 10.0
        both_all = 1.0 if (n_la_ge1 >= 10 and n_rb_ge1 >= 10) else 0.0
        both_any = 1.0 if (n_la_ge1 > 0 and n_rb_ge1 > 0) else 0.0
        r_contact += (
            2.5 * min_sub + 2.5 * both_all + 0.30 * float(min(int(bilat_dwell_cur), 16)) * both_all
            + 1.2 * math.exp(-((f_la_mean - f_rb_mean) / 2.5) ** 2) * both_any
            + 1.5 * float(np.clip(cart_vx / CM4_S3_BOTH_VX_CAP_M_S, 0.0, 1.0)) * min_sub
            + 2.0 * float(np.clip(cart_disp / CM4_S3_BOTH_DISP_CAP_M, 0.0, 1.0)) * min_sub
            - 1.5 * float(waist_yaw) * float(waist_yaw)
        )
    elif (il or ir) and in_hold:
        touch_frac = float(n_la_ge1 if il else n_rb_ge1) / 10.0
        r_contact += (
            2.0 * float(np.clip(cart_vx / 0.08, 0.0, 1.2)) * touch_frac
            + 2.0 * float(np.clip(cart_disp / 0.05, 0.0, 1.2)) * (1.0 if touch_frac > 0.0 else 0.0)
        )
    elif (not il) and (not ir):
        r_contact -= 3.0 * (1.0 if abs(cart_disp) > 0.002 else 0.0)

    drift_m = math.sqrt(dx_l * dx_l + dy_l * dy_l)
    r_stab = (
        1.2 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 2.0 * max(0.0, float(tilt_max_deg) - CM4_S3_TILT_SOFT_DEG) / 4.5
        - 2.5 * max(0.0, drift_m - CM4_S3_DRIFT_SOFT_M) / 0.05
        - 0.04 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.005 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 6.0 * (1.0 if f_la_max > 20.0 else 0.0)
        - 6.0 * (1.0 if f_rb_max > 20.0 else 0.0)
        - 2.5 * max(0.0, total_part_max - CM4_S2_SOFT_TOT_N) / 6.0
        - 6.0 * (1.0 if total_part_max > 25.0 else 0.0)
        - 4.0 * float(np.clip((total_part_max - 25.0) / 20.0, 0.0, 2.0))
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
    )
    return float(r_contact + r_stab + r_safe)


def make_cm4_env_specs(n_envs=N_ENVS, *, s2=False):
    """Deterministic balanced 6-mode assignment returning (modes, intent_l, intent_r, obj_present)."""
    fracs = CM4_S2_MODE_FRACTIONS if s2 else CM4_MODE_FRACTIONS
    counts = [int(round(f * n_envs)) for f in fracs]
    counts[-1] = n_envs - sum(counts[:-1])
    need(all(c > 0 for c in counts) and sum(counts) == n_envs, "MODE_COUNTS")
    modes = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])
    il = np.zeros(n_envs, dtype=np.int32)
    ir = np.zeros(n_envs, dtype=np.int32)
    op = np.ones(n_envs, dtype=np.int32)
    il[modes == MODE_LEFT_ONLY] = 1
    ir[modes == MODE_RIGHT_ONLY] = 1
    il[modes == MODE_BOTH_PUSH] = 1
    ir[modes == MODE_BOTH_PUSH] = 1
    op[modes == MODE_NO_OBJECT] = 0
    # S1: 1/3 L, 1/3 R, 1/3 B; S2: 1/4 L, 1/4 R, 2/4 B (higher bimanual OOD push exposure)
    p_idx = np.where(modes == MODE_PERTURBED_MULTI)[0]
    mod = 4 if s2 else 3
    for k, idx in enumerate(p_idx):
        rem = k % mod
        if rem == 0:
            il[idx] = 1
        elif rem == 1:
            ir[idx] = 1
        else:
            il[idx] = 1
            ir[idx] = 1
    return modes, il, ir, op


def cm4_cpu_eval_disposition(rows, *, phase=CM4_S1_PHASE):
    """Strict multi-part bimanual + dynamic-push falsifier on CPU MuJoCo iter=50/20."""
    by = {r["mode"]: r for r in rows}
    required = ("CM4_STANCE", "CM4_CONTACT_OFF", "CM4_LEFT_PUSH", "CM4_RIGHT_PUSH", "CM4_BOTH_PUSH")
    if not all(m in by for m in required):
        return "HOLD_CM4_BIMANUAL_PUSH"
    if not all(by[m]["survived"] for m in required):
        return "HOLD_CM4_BIMANUAL_PUSH"
    off = by["CM4_CONTACT_OFF"]
    lp = by["CM4_LEFT_PUSH"]
    rp = by["CM4_RIGHT_PUSH"]
    bp = by["CM4_BOTH_PUSH"]
    ok = (
        off["fp_left_controls"] == 0
        and off["fp_right_controls"] == 0
        and off["pair_LA_peak"] < 1.0
        and off["pair_RB_peak"] < 1.0
        and abs(off["cart_disp_m"]) < CM4_GUARD["off_disp_max_m"]
        and lp["hold_dwell_L"] >= CM4_GUARD["hold_dwell_min_controls"]
        and lp["fp_right_controls"] == 0
        and lp["pair_RB_peak"] < 1.0
        and lp["cart_disp_m"] >= CM4_GUARD["single_push_disp_min_m"]
        and lp["pair_LA_peak"] <= CM4_GUARD["per_part_force_cap_N"]
        and rp["hold_dwell_R"] >= CM4_GUARD["hold_dwell_min_controls"]
        and rp["fp_left_controls"] == 0
        and rp["pair_LA_peak"] < 1.0
        and rp["cart_disp_m"] >= CM4_GUARD["single_push_disp_min_m"]
        and rp["pair_RB_peak"] <= CM4_GUARD["per_part_force_cap_N"]
        and bp["hold_dwell_both"] >= CM4_GUARD["hold_dwell_min_controls"]
        and bp["cart_disp_m"] >= CM4_GUARD["bimanual_push_disp_min_m"]
        and bp["pair_LA_peak"] <= CM4_GUARD["per_part_force_cap_N"]
        and bp["pair_RB_peak"] <= CM4_GUARD["per_part_force_cap_N"]
        and bp["max_fixture_force"] <= CM4_GUARD["total_bimanual_force_cap_N"]
    )
    pass_label = (
        "CM4_S3_BIMANUAL_PUSH_PASS_REVIEW" if phase == CM4_S3_PHASE
        else ("CM4_S2_BIMANUAL_PUSH_PASS_REVIEW" if phase == CM4_S2_PHASE else "CM4_S1_BIMANUAL_PUSH_PASS_REVIEW")
    )
    return pass_label if ok else "HOLD_CM4_BIMANUAL_PUSH"


# ---------------------------------------------------------------------------
# Dynamic Sliding Bimanual Cart XML Builder (shared by CPU eval & MJX training)
# ---------------------------------------------------------------------------

def build_cm4_xml_blobs(args, plan, *, presence=True):
    """Build cm4_robot.xml and cm4_scene.xml with passive 1-DOF sliding bimanual push-bar.

    Preserves all robot bodies, inertias, PD actuators, joint limits, and all 26
    explicit Part A/B contact pairs verbatim; moves cm2_part_A and symmetric
    cm2_part_B onto a passive world-X slide body cm4_cart (2.0 kg, 60 N*s/m).
    """
    _, c, mesh, variants = n.cm_inputs(args, plan)
    files = variants["object" if presence else "no_object"]
    robot = ET.fromstring(files["cm2_robot.xml"])
    for el in robot.findall(".//asset/mesh"):
        name = Path(el.get("file")).name
        need(name in mesh, "MESH_MAPPING")
        el.set("file", str(mesh[name]))

    if presence:
        wb = robot.find("worldbody")
        part_els = {el.get("name"): el for el in list(wb) if el.tag == "geom" and el.get("name") in ("cm2_part_A", "cm2_part_B")}
        need(set(part_els.keys()) == {"cm2_part_A", "cm2_part_B"}, "CM4_FIXTURE_PARTS")
        cart = ET.SubElement(wb, "body", dict(name="cm4_cart", pos="0 0 0"))
        ET.SubElement(
            cart, "inertial",
            dict(
                pos=f"{PART_A_LOCAL[0]:.8f} 0.0 {PART_A_LOCAL[2]:.8f}",
                mass=str(CART_MASS_KG),
                diaginertia="0.02 0.02 0.02",
            ),
        )
        ET.SubElement(
            cart, "joint",
            dict(
                name="cm4_slide_x",
                type="slide",
                axis="1 0 0",
                limited="false",
                damping=str(CART_DAMPING_NS_M),
                frictionloss="0",
                armature="0",
            ),
        )
        for nm, pos_v in (("cm2_part_A", PART_A_LOCAL), ("cm2_part_B", PART_B_LOCAL)):
            el = part_els[nm]
            wb.remove(el)
            el.set("pos", " ".join(repr(float(v)) for v in pos_v))
            cart.append(el)
        # Non-colliding visual crossbar linking Part A & Part B
        ET.SubElement(
            cart, "geom",
            dict(
                name="cm4_bar_visual",
                type="capsule",
                size="0.012",
                fromto=f"{PART_A_LOCAL[0]:.6f} {PART_A_LOCAL[1]:.6f} {PART_A_LOCAL[2]:.6f} {PART_B_LOCAL[0]:.6f} {PART_B_LOCAL[1]:.6f} {PART_B_LOCAL[2]:.6f}",
                contype="0",
                conaffinity="0",
                rgba=".3 .5 .8 .7",
            ),
        )

    scene = ET.fromstring(files["cm2_scene.xml"])
    inc = scene.find("include")
    need(inc is not None, "CM4_SCENE_INCLUDE")
    inc.set("file", "cm4_robot.xml")
    if presence:
        # Adding passive 1-DOF cm4_slide_x extends nq 36->37 and nv 35->36; update all keyframes.
        for xml_root in (robot, scene):
            for key_el in xml_root.findall(".//keyframe/key"):
                qpos_s = key_el.get("qpos")
                if qpos_s is not None:
                    qpos_toks = qpos_s.split()
                    need(len(qpos_toks) == 36, "CM4_KEYFRAME_QPOS36")
                    key_el.set("qpos", " ".join(qpos_toks + ["0"]))
                qvel_s = key_el.get("qvel")
                if qvel_s is not None:
                    qvel_toks = qvel_s.split()
                    need(len(qvel_toks) == 35, "CM4_KEYFRAME_QVEL35")
                    key_el.set("qvel", " ".join(qvel_toks + ["0"]))
    return ET.tostring(robot, encoding="utf-8"), ET.tostring(scene, encoding="utf-8"), c


def cm4_cpu_contacts(mj, model, data, part_a, part_b, hand_l, hand_r, feet, floor):
    """Exact MuJoCo CPU contact force decomposition matching mjx_bimanual_contacts."""
    f6 = np.zeros(6)
    pair_la = 0.0
    pair_rb = 0.0
    total_part = 0.0
    unwanted = 0.0
    self_f = 0.0
    fl = 0.0
    fr = 0.0
    records = []
    lf_id, rf_id = feet
    for i in range(int(data.ncon)):
        con = data.contact[i]
        mj.mj_contactForce(model, data, i, f6)
        fn = float(max(0.0, f6[0]))
        g1, g2 = int(con.geom1), int(con.geom2)
        n1 = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g1) or str(g1)
        n2 = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g2) or str(g2)
        is_a = (g1 == part_a) or (g2 == part_a)
        is_b = (g1 == part_b) or (g2 == part_b)
        is_part = is_a or is_b
        is_hl = (g1 == hand_l) or (g2 == hand_l)
        is_hr = (g1 == hand_r) or (g2 == hand_r)
        is_floor = (g1 == floor) or (g2 == floor)
        if is_a and is_hl:
            pair_la += fn
            total_part += fn
        elif is_b and is_hr:
            pair_rb += fn
            total_part += fn
        elif is_part:
            unwanted += fn
            total_part += fn
        elif is_floor and ((g1 == lf_id) or (g2 == lf_id)):
            fl += fn
        elif is_floor and ((g1 == rf_id) or (g2 == rf_id)):
            fr += fn
        elif is_floor:
            unwanted += fn
        else:
            self_f += fn
        if fn > 0.0 or is_part:
            records.append(dict(geom1=n1, geom2=n2, normal_N=fn))
    support = int(fl >= 1.0) + int(fr >= 1.0)
    return pair_la, pair_rb, total_part, unwanted, support, self_f, records


def cm4_compile_cpu_eval(args, plan, ep, *, presence=True):
    """Compile independent CPU MuJoCo 3.2.7 model with iter=50/20 and dynamic slide cart."""
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm4_xml_blobs(args, plan, presence=presence)
    for fn, blob in (("cm4_robot.xml", rob_b), ("cm4_scene.xml", scn_b)):
        with (ep / fn).open("xb") as f:
            f.write(blob)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm4_scene.xml"))
    model.opt.iterations = CPU_EVAL_SOLVER_ITER
    model.opt.ls_iterations = CPU_EVAL_SOLVER_LS_ITER
    need(int(model.opt.iterations) == CPU_EVAL_SOLVER_ITER and int(model.opt.ls_iterations) == CPU_EVAL_SOLVER_LS_ITER, "CPU_SOLVER_OPT")
    expected_nq = 37 if presence else 36
    expected_nv = 36 if presence else 35
    need(int(model.nq) == expected_nq and int(model.nv) == expected_nv and int(model.nu) == ACTION_DIM, "CPU_MODEL_DIMS")
    if presence:
        slide_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cm4_slide_x")
        need(slide_jid >= 0 and int(model.jnt_qposadr[slide_jid]) == 36 and int(model.jnt_dofadr[slide_jid]) == 35, "CPU_SLIDE_ADR")
    gid = lambda nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
    ids = dict(
        part_a=gid("cm2_part_A") if presence else -1,
        part_b=gid("cm2_part_B") if presence else -1,
        hand_l=gid("left_hand_collision"),
        hand_r=gid("right_hand_collision"),
        left_foot=gid("left_foot"),
        right_foot=gid("right_foot"),
        floor=gid("floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
    )
    n.write_new(
        ep / "compiled.json",
        dict(
            mujoco=mujoco.__version__,
            nq=int(model.nq), nv=int(model.nv), nu=int(model.nu),
            solver_iterations=int(model.opt.iterations),
            solver_ls_iterations=int(model.opt.ls_iterations),
            presence=presence,
            cart_mass_kg=CART_MASS_KG if presence else None,
            cart_damping_Ns_m=CART_DAMPING_NS_M if presence else None,
            compiled_limits=c,
        ),
    )
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def _capsule_sphere_gap(geom_xpos, geom_xmat, hand_gid, target_c):
    hc = geom_xpos[hand_gid]
    ax = geom_xmat[hand_gid].reshape(3, 3)[:, 2]
    nearest = hc + ax * float(np.clip(np.dot(target_c - hc, ax), -0.025, 0.025))
    return float(np.linalg.norm(target_c - nearest) - 0.05 - PART_RADIUS_M)


def run_cm4_cpu_eval_episode(args, plan, ep, lp1_material, cm4_policy, mode_spec):
    """Run one deterministic 128-control CM4 episode on CPU MuJoCo iter=50/20."""
    mode_name, presence, intent_l, intent_r, active_sched, init_cart_x = mode_spec
    mj, model, ids, lim, eff = cm4_compile_cpu_eval(args, plan, ep, presence=presence)
    data = mj.MjData(model)
    data.qpos[:36] = plan["cm2"]["qpos_reset"]
    if presence:
        data.qpos[36] = float(init_cart_x)
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    lp1_mean = lp1_material["norm"]["mean"]["state"]
    lp1_std = lp1_material["norm"]["std"]["state"]
    default = lp1_material["default"]
    foot_ids = (ids["left_foot"], ids["right_foot"])
    vel6 = np.zeros(6)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    n.episode_init(ep)
    reset_info = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), clock=0, init_cart_x=float(init_cart_x))
    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0
    end_reason = "HORIZON"

    for k in range(HORIZON):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=None)
        base_raw = lp1_material["act"](obs_103)
        cue = cm3.schedule_cue(k, active=active_sched)
        pelvis_pos = data.site_xpos[ids["imu_site"]].copy()
        hl_pos = data.geom_xpos[ids["hand_l"]].copy()
        hr_pos = data.geom_xpos[ids["hand_r"]].copy()
        pa_pos = data.geom_xpos[ids["part_a"]].copy() if presence else PART_A_LOCAL
        pb_pos = data.geom_xpos[ids["part_b"]].copy() if presence else PART_B_LOCAL
        cart_x = float(data.qpos[36]) if presence else 0.0
        cart_vx = float(data.qvel[35]) if presence else 0.0
        yaw = n.cm_yaw(data.qpos[3:7])

        actor_obs = build_cm4_actor_obs_np(
            obs_103, lp1_mean, lp1_std, intent_l, intent_r, k,
            pelvis_pos, sens["imu_matrix"], hl_pos, hr_pos, pa_pos, pb_pos,
            cart_x, cart_vx, cue, data.qpos[:2], yaw, ref_xy, ref_yaw,
            mask_target=(not presence),
        )
        mu, _ = cm4_actor_np(cm4_policy, actor_obs)
        target, effective, delta_q = cm3.cm3_apply_action_np(
            base_raw, mu, default, lim, res_cap=CM4_RES_CAP_RAD, prev_dq=prev_dq, ema_beta=CM4_RES_EMA_BETA
        )
        prev_dq = delta_q.copy()
        n.step_begin(ep, k, target)

        trace = []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            pla, prb, tot_f, unw, sup, sf, recs = cm4_cpu_contacts(
                mj, model, data, ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"], foot_ids, ids["floor"]
            )
            tilt = n.tilt_deg(data.qpos[3:7])
            reason, jnt_ex, frc_ex = n.violation("cm2", float(data.qpos[2]), tilt, data.qpos[7:36], lim, data.qfrc_actuator[6:35], eff)
            unst = 0 if sup else unst + 1
            if pla > CM4_GUARD["per_part_force_cap_N"] or prb > CM4_GUARD["per_part_force_cap_N"] or tot_f > CM4_GUARD["total_bimanual_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            unw_hand = ((not intent_l) and pla > 1.0) or ((not intent_r) and prb > 1.0)
            if unw > 1.0 or sf > 1.0 or unw_hand:
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= CM4_GUARD["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            fvel = []
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                fvel.append(float(np.linalg.norm(vel6[3:5])))
            trace.append(dict(
                qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), torque=data.qfrc_actuator[6:35].tolist(),
                time=float(data.time), pair_LA=pla, pair_RB=prb, total_part_force=tot_f,
                unwanted=unw, self_force=sf, foot_support=sup, contact_records=recs,
                foot_xy_speed=fvel, root_height=float(data.qpos[2]), root_tilt=tilt,
                joint_excess=jnt_ex, force_excess=frc_ex,
                cart_x=float(data.qpos[36]) if presence else 0.0,
                cart_vx=float(data.qvel[35]) if presence else 0.0,
            ))
            if reason is not None:
                term = reason
                break

        pa_now = data.geom_xpos[ids["part_a"]] if presence else PART_A_LOCAL
        pb_now = data.geom_xpos[ids["part_b"]] if presence else PART_B_LOCAL
        gap_la = _capsule_sphere_gap(data.geom_xpos, data.geom_xmat, ids["hand_l"], pa_now) if presence else 0.5
        gap_rb = _capsule_sphere_gap(data.geom_xpos, data.geom_xmat, ids["hand_r"], pb_now) if presence else 0.5
        n.step_end(ep, k, dict(
            substeps=len(trace), terminal=term, trace=trace,
            gap_LA_m=gap_la, gap_RB_m=gap_rb,
            cart_x_m=float(data.qpos[36]) if presence else 0.0,
            delta_q_max_abs=float(np.max(np.abs(delta_q))),
        ))
        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    rows = n.episode_end(ep, end_reason, reset_info, dict(mode=mode_name, intent_l=intent_l, intent_r=intent_r, init_cart_x=init_cart_x))
    return summarize_cm4_cpu_eval_episode(mode_name, intent_l, intent_r, init_cart_x, presence, rows, end_reason)


def summarize_cm4_cpu_eval_episode(mode_name, intent_l, intent_r, init_cart_x, presence, rows, end_reason):
    trace = [s for r in rows for s in r["trace"]]
    hold_l, hold_r, hold_b = [], [], []
    hold_gap_l, hold_gap_r = [], []
    fp_l = 0
    fp_r = 0
    slip = []
    for k, r in enumerate(rows):
        in_hold = 64 <= k < 96
        if r["substeps"] == 10:
            la = all(s["pair_LA"] >= 1.0 for s in r["trace"])
            rb = all(s["pair_RB"] >= 1.0 for s in r["trace"])
            any_la = any(s["pair_LA"] >= 1.0 for s in r["trace"])
            any_rb = any(s["pair_RB"] >= 1.0 for s in r["trace"])
            if in_hold:
                hold_l.append(bool(la))
                hold_r.append(bool(rb))
                hold_b.append(bool(la and rb))
                hold_gap_l.append(float(r["gap_LA_m"]))
                hold_gap_r.append(float(r["gap_RB_m"]))
            if not intent_l and any_la:
                fp_l += 1
            if not intent_r and any_rb:
                fp_r += 1
        for s in r["trace"]:
            if s["foot_support"]:
                slip.extend(s["foot_xy_speed"])
    final_cart_x = float(rows[-1]["cart_x_m"]) if (presence and rows) else float(init_cart_x)
    cart_disp = (final_cart_x - float(init_cart_x)) if presence else 0.0
    return dict(
        mode=mode_name,
        intent_l=bool(intent_l),
        intent_r=bool(intent_r),
        init_cart_x_m=float(init_cart_x),
        final_cart_x_m=final_cart_x,
        cart_disp_m=cart_disp,
        charged_controls=HORIZON,
        actual_controls=len(rows),
        physics_substeps=sum(r["substeps"] for r in rows),
        reason=end_reason,
        survived=(end_reason == "HORIZON"),
        hold_dwell_L=n.longest(hold_l),
        hold_dwell_R=n.longest(hold_r),
        hold_dwell_both=n.longest(hold_b),
        fp_left_controls=fp_l,
        fp_right_controls=fp_r,
        hold_mean_gap_LA_m=float(np.mean(hold_gap_l)) if hold_gap_l else None,
        hold_mean_gap_RB_m=float(np.mean(hold_gap_r)) if hold_gap_r else None,
        pair_LA_peak=float(max(s["pair_LA"] for s in trace)) if trace else 0.0,
        pair_RB_peak=float(max(s["pair_RB"] for s in trace)) if trace else 0.0,
        max_fixture_force=float(max(s["total_part_force"] for s in trace)) if trace else 0.0,
        unwanted_peak=float(max(s["unwanted"] for s in trace)) if trace else 0.0,
        self_force_peak=float(max(s["self_force"] for s in trace)) if trace else 0.0,
        root_height_min=float(min(s["root_height"] for s in trace)) if trace else 0.0,
        root_tilt_max=float(max(s["root_tilt"] for s in trace)) if trace else 0.0,
        max_joint_excess=float(max(s["joint_excess"] for s in trace)) if trace else 0.0,
        max_force_excess=float(max(s["force_excess"] for s in trace)) if trace else 0.0,
        supported_foot_slip_rmse_m_s=math.sqrt(float(np.mean(np.square(slip)))) if slip else None,
        trace_sha256=h.sha(h.canonical(rows)),
    )


# ---------------------------------------------------------------------------
# Native GPU MJX Dynamic Bimanual Push Engine, Solver Parity Probe & PPO
# ---------------------------------------------------------------------------

def _compile_mjx_cm4_model(args, plan, work_dir):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm4_xml_blobs(args, plan, presence=True)
    for fn, blob in (("cm4_robot.xml", rob_b), ("cm4_scene.xml", scn_b)):
        with (work_dir / fn).open("wb") as f:
            f.write(blob)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm4_scene.xml"))
    mj_model.opt.iterations = CM4_MJX_SOLVER_ITER
    mj_model.opt.ls_iterations = CM4_MJX_SOLVER_LS_ITER
    need(int(mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL), "MJX_PYRAMIDAL_CONE")
    need(int(mj_model.nq) == 37 and int(mj_model.nv) == 36 and int(mj_model.nu) == ACTION_DIM, "MJX_CM4_DIMS")
    slide_jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "cm4_slide_x")
    need(slide_jid >= 0 and int(mj_model.jnt_qposadr[slide_jid]) == 36 and int(mj_model.jnt_dofadr[slide_jid]) == 35, "MJX_SLIDE_ADR")
    mjx_model = mjx.put_model(mj_model)

    gid = lambda nm: mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, nm)
    sid = lambda nm: mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, nm)
    sadr = lambda nm: int(mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, nm)])
    ids = dict(
        part_a=gid("cm2_part_A"),
        part_b=gid("cm2_part_B"),
        hand_l=gid("left_hand_collision"),
        hand_r=gid("right_hand_collision"),
        floor=gid("floor"),
        left_foot=gid("left_foot"),
        right_foot=gid("right_foot"),
        imu_site=sid("imu_in_pelvis"),
        linvel_adr=sadr("local_linvel_pelvis"),
        gyro_adr=sadr("gyro_pelvis"),
        lf_vel_adr=sadr("left_foot_global_linvel"),
        rf_vel_adr=sadr("right_foot_global_linvel"),
    )
    need(all(v >= 0 for v in ids.values()), "MJX_CM4_IDS")
    return mujoco, mjx, mj_model, mjx_model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def _make_jax_cm4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, *, s2=False, s3=False):
    need(plan["cm2"]["joint_names"][12] == "waist_yaw_joint", "WAIST_YAW_IDX")
    s2_plus = s2 or s3
    log_std_min = CM4_S2_LOG_STD_MIN if s2_plus else CM4_LOG_STD_MIN
    qpos0_rob = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qpos0 = jp.concatenate([qpos0_rob, jp.zeros((1,), dtype=jp.float32)])
    qvel0 = jp.zeros((36,), dtype=jp.float32)
    base_data = mjx.make_data(mj_model).replace(qpos=qpos0, qvel=qvel0)
    base_data = mjx.forward(mjx_model, base_data)

    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(CM4_RES_CAP_RAD, dtype=jp.float32)
    ema_beta = jp.float32(CM4_RES_EMA_BETA)
    ref_xy = qpos0_rob[:2]
    q0_w, q0_x, q0_y, q0_z = qpos0_rob[3], qpos0_rob[4], qpos0_rob[5], qpos0_rob[6]
    ref_yaw = jp.arctan2(2.0 * (q0_w * q0_z + q0_x * q0_y), 1.0 - 2.0 * (q0_y * q0_y + q0_z * q0_z))
    phase_dt = jp.float32(2.0 * math.pi * 0.02 * n.CM_R1_FREQ)

    def lp1_forward(obs_103):
        z = (obs_103 - lp1_mean) / lp1_std
        n_l = len(lp1_layers)
        for idx_l, (w, b) in enumerate(lp1_layers):
            z = z @ w + b
            if idx_l < n_l - 1:
                z = jax.nn.silu(z)
        return jax.lax.stop_gradient(jp.tanh(z[:ACTION_DIM]))

    def actor_dist(policy_params, actor_obs):
        ly = policy_params["layers"]
        cmd = actor_obs[..., 103:]
        h0 = jp.tanh(actor_obs @ ly["0"]["w"] + ly["0"]["b"])
        h1 = jp.tanh(jp.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
        mu = jp.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
        log_std = jp.clip(policy_params["log_std"], log_std_min, CM4_LOG_STD_MAX)
        return mu, jp.broadcast_to(log_std, mu.shape)

    def critic_val(value_params, critic_obs):
        z = critic_obs
        for idx_l in range(3):
            ly = value_params[str(idx_l)]
            z = z @ ly["w"] + ly["b"]
            if idx_l < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def gaussian_log_prob(z, mu, log_std):
        std = jp.exp(log_std)
        return -0.5 * jp.sum(((z - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi), axis=-1)

    def cue_jax(t_i, active_b):
        t = t_i.astype(jp.float32)
        u_up = jp.clip((t - 15.0) / 48.0, 0.0, 1.0)
        a_up = u_up * u_up * (3.0 - 2.0 * u_up)
        u_dn = jp.clip((127.0 - t) / 32.0, 0.0, 1.0)
        a_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
        alpha = jp.where(t < 16.0, 0.0, jp.where(t < 64.0, a_up, jp.where(t < 96.0, 1.0, a_dn)))
        is_hold = ((t >= 64.0) & (t < 96.0)).astype(jp.float32)
        is_act = ((t >= 16.0) & (t < 96.0)).astype(jp.float32)
        return jp.where(active_b, jp.stack([alpha, is_hold, is_act]), jp.zeros(3, dtype=jp.float32))

    def app_alpha_jax(t_i, on_b):
        t = t_i.astype(jp.float32)
        u_up = jp.clip((t - 15.0) / 40.0, 0.0, 1.0)
        a_up = u_up * u_up * (3.0 - 2.0 * u_up)
        u_dn = jp.clip((127.0 - t) / 32.0, 0.0, 1.0)
        a_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
        val = jp.where(t < 16.0, 0.0, jp.where(t < 56.0, a_up, jp.where(t < 96.0, 1.0, a_dn)))
        return jp.where(on_b, val, jp.float32(0.0))

    def hand_gap_jax(d, hand_gid, part_gid):
        hc = d.geom_xpos[hand_gid]
        tc = d.geom_xpos[part_gid]
        ax = d.geom_xmat[hand_gid].reshape(3, 3)[:, 2]
        nearest = hc + ax * jp.clip(jp.dot(tc - hc, ax), -0.025, 0.025)
        return jp.linalg.norm(tc - nearest) - 0.05 - PART_RADIUS_M

    def build_obs_single(d, intent_l, intent_r, obj_pres, step_t, phase_v, history, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:36] - default_pose, d.qvel[6:35], history, jp.cos(phase_v), jp.sin(phase_v),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        il_b = intent_l > 0
        ir_b = intent_r > 0
        op_b = obj_pres > 0
        in_hold = (step_t >= 64) & (step_t < 96)
        c_bar = jp.stack([(il_b & in_hold).astype(jp.float32), (ir_b & in_hold).astype(jp.float32)])
        intent = jp.stack([il_b.astype(jp.float32), ir_b.astype(jp.float32)])
        app = jp.stack([app_alpha_jax(step_t, il_b), app_alpha_jax(step_t, ir_b)])

        pelvis_pos = d.site_xpos[ids["imu_site"]]
        hl_pos = d.geom_xpos[ids["hand_l"]]
        hr_pos = d.geom_xpos[ids["hand_r"]]
        pa_pos = d.geom_xpos[ids["part_a"]]
        pb_pos = d.geom_xpos[ids["part_b"]]
        p_a = jp.where(op_b, (R.T @ (pa_pos - pelvis_pos)) / 0.5, jp.zeros(3, dtype=jp.float32))
        h_la = jp.where(op_b, (R.T @ (pa_pos - hl_pos)) / 0.3, jp.zeros(3, dtype=jp.float32))
        p_b = jp.where(op_b, (R.T @ (pb_pos - pelvis_pos)) / 0.5, jp.zeros(3, dtype=jp.float32))
        h_rb = jp.where(op_b, (R.T @ (pb_pos - hr_pos)) / 0.3, jp.zeros(3, dtype=jp.float32))
        cx = jp.where(op_b, d.qpos[36], jp.float32(0.0))
        cvx = jp.where(op_b, d.qvel[35], jp.float32(0.0))
        cart_f = jp.stack([jp.clip(cx / 0.10, -2.0, 4.0), jp.clip(cvx / 0.30, -3.0, 3.0)])
        cue = cue_jax(step_t, op_b)

        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift = jp.stack([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        actor_obs = jp.concatenate([norm_103, c_bar, intent, app, p_a, h_la, p_b, h_rb, cart_f, cue, drift, clock])

        if cached_c is None:
            pla, prb, _, unw, sf, fl, fr, _, _ = mjx_bimanual_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            pla, prb, unw, sf, fl, fr = cached_c
        gla = jp.where(op_b, hand_gap_jax(d, ids["hand_l"], ids["part_a"]), jp.float32(0.5))
        grb = jp.where(op_b, hand_gap_jax(d, ids["hand_r"], ids["part_b"]), jp.float32(0.5))
        priv = jp.stack([
            pla / 10.0, prb / 10.0, unw / 10.0, sf / 10.0,
            jp.clip(gla / 0.1, -1.0, 5.0), jp.clip(grb / 0.1, -1.0, 5.0),
            fl / 300.0, fr / 300.0,
            jp.clip(cx / 0.10, -2.0, 4.0), jp.clip(cvx / 0.30, -3.0, 3.0),
        ])
        critic_obs = jp.concatenate([actor_obs, priv])
        return obs_103, actor_obs, critic_obs

    def reset_single(key, mode_id, intent_l, intent_r, obj_pres):
        pert_x = jax.random.uniform(key, (), minval=CM4_PERTURB_X_RANGE[0], maxval=CM4_PERTURB_X_RANGE[1])
        init_cx = jp.where(
            obj_pres == 0, jp.float32(NO_OBJECT_CART_X),
            jp.where(mode_id == MODE_PERTURBED_MULTI, pert_x, jp.float32(0.0)),
        )
        qp = qpos0.at[36].set(init_cx)
        d = mjx.forward(mjx_model, base_data.replace(qpos=qp, qvel=qvel0))
        phase_v = jp.array([0.0, math.pi], dtype=jp.float32)
        history = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        prev_dq = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        step_t = jp.int32(0)
        obs_103, a_obs, c_obs = build_obs_single(d, intent_l, intent_r, obj_pres, step_t, phase_v, history)
        return dict(
            data=d, mode_id=mode_id, intent_l=intent_l, intent_r=intent_r, obj_pres=obj_pres,
            init_cx=init_cx, step_t=step_t, phase=phase_v, history=history, prev_dq=prev_dq,
            obs_103=obs_103, actor_obs=a_obs, critic_obs=c_obs,
            dw_l_cur=jp.int32(0), dw_l_max=jp.int32(0),
            dw_r_cur=jp.int32(0), dw_r_max=jp.int32(0),
            dw_b_cur=jp.int32(0), dw_b_max=jp.int32(0),
        )

    def hand_rew_jax(intent_b, op_b, step_t, gap, f_mean, f_max, n_ge1, dw_cur):
        in_app = (step_t >= 16) & (step_t < 64)
        in_hold = (step_t >= 64) & (step_t < 96)
        all_ge1 = (n_ge1 >= 10).astype(jp.float32)
        any_ge1 = (n_ge1 > 0).astype(jp.float32)
        g_ref = 0.035 - 0.032 * jp.clip((step_t.astype(jp.float32) - 16.0) / 38.0, 0.0, 1.0)
        if s2_plus:
            f_tgt = CM4_S3_TARGET_FORCE_N if s3 else CM4_S2_TARGET_FORCE_N
            r_app = (
                1.5 * (1.0 - jp.clip(jp.maximum(0.0, gap) / 0.12, 0.0, 1.0))
                + 1.5 * jp.exp(-jp.abs(gap - g_ref) / 0.025)
                - 2.0 * jp.maximum(0.0, f_max - CM4_S2_APP_SOFT_N) / 8.0
            )
            r_hold = (
                2.0 * (1.0 - jp.clip(jp.maximum(0.0, gap) / 0.12, 0.0, 1.0))
                + 2.0 * jp.exp(-jp.maximum(0.0, gap) / 0.015)
                + 0.8 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 2.5 * (n_ge1.astype(jp.float32) / 10.0)
                + 2.5 * all_ge1
                + 1.8 * jp.exp(-((f_mean - f_tgt) / 2.5) ** 2) * any_ge1
                + 0.20 * jp.minimum(dw_cur.astype(jp.float32), 16.0) * all_ge1
                - 2.5 * jp.maximum(0.0, f_max - CM4_S2_SOFT_PART_N) / 5.0
            )
        else:
            r_app = (
                1.5 * (1.0 - jp.clip(jp.maximum(0.0, gap) / 0.12, 0.0, 1.0))
                + 1.5 * jp.exp(-jp.abs(gap - g_ref) / 0.025)
                - 1.5 * jp.maximum(0.0, f_max - 10.0) / 10.0
            )
            r_hold = (
                2.0 * (1.0 - jp.clip(jp.maximum(0.0, gap) / 0.12, 0.0, 1.0))
                + 2.0 * jp.exp(-jp.maximum(0.0, gap) / 0.015)
                + 0.8 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 2.5 * (n_ge1.astype(jp.float32) / 10.0)
                + 2.5 * all_ge1
                + 1.5 * jp.exp(-((f_mean - 5.5) / 3.0) ** 2) * any_ge1
                + 0.20 * jp.minimum(dw_cur.astype(jp.float32), 16.0) * all_ge1
                - 2.0 * jp.maximum(0.0, f_max - 14.0) / 6.0
            )
        if s3:
            r_post = 1.2 * jp.clip(gap / 0.040, 0.0, 1.0) - 8.0 * (f_max >= 0.5).astype(jp.float32)
            r_pre = 0.8 * jp.clip(gap / 0.020, 0.0, 1.0) - 2.0 * ((step_t < 16) & (f_max >= 0.5)).astype(jp.float32)
            r_idle = jp.where(step_t >= 100, r_post, r_pre)
        else:
            pen_idle = (step_t < 16) | (step_t >= 100)
            r_idle = 0.8 * jp.clip(gap / 0.020, 0.0, 1.0) - 2.0 * (pen_idle & (f_max >= 0.5)).astype(jp.float32)
        r_on = jp.where(in_app, r_app, jp.where(in_hold, r_hold, r_idle))
        r_off = (
            1.2 * jp.clip(gap / 0.025, 0.0, 1.0)
            - 3.0 * (f_max >= 0.2).astype(jp.float32)
            - 5.0 * (f_max >= 1.0).astype(jp.float32)
        )
        return jp.where(op_b, jp.where(intent_b, r_on, r_off), jp.float32(0.0))

    def step_single(env_st, init_st, z_29):
        d = env_st["data"]
        mode_id = env_st["mode_id"]
        il = env_st["intent_l"]
        ir = env_st["intent_r"]
        op = env_st["obj_pres"]
        init_cx = env_st["init_cx"]
        step_t = env_st["step_t"]
        base_raw = lp1_forward(env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_29)
        delta_q = (jp.float32(1.0) - ema_beta) * env_st["prev_dq"] + ema_beta * dq_raw
        target = jp.clip(default_pose + 0.5 * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / 0.5

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur.replace(ctrl=target))
            pla, prb, tp, unw, sf, fl, fr, sup, f_ok = mjx_bimanual_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim, d_nxt.contact.dist,
                d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jnt_ex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:36]), jp.max(d_nxt.qpos[7:36] - lim_hi)))
            frc_ex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            finite_s = f_ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (pla, prb, tp, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jnt_ex, frc_ex, finite_s)

        d_post, sub = jax.lax.scan(substep, d, None, length=10)
        pla_s, prb_s, tp_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, fin_s = sub

        f_la_mean = jp.mean(pla_s); f_la_max = jp.max(pla_s); n_la_ge1 = jp.sum((pla_s >= 1.0).astype(jp.int32))
        f_rb_mean = jp.mean(prb_s); f_rb_max = jp.max(prb_s); n_rb_ge1 = jp.sum((prb_s >= 1.0).astype(jp.int32))
        unw_max = jp.max(unw_s); self_max = jp.max(sf_s); tot_max = jp.max(tp_s)
        sup_min = jp.min(sup_s); slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s); all_fin = jp.all(fin_s)

        op_b = op > 0; il_b = il > 0; ir_b = ir > 0
        gap_la = jp.where(op_b, hand_gap_jax(d_post, ids["hand_l"], ids["part_a"]), jp.float32(0.5))
        gap_rb = jp.where(op_b, hand_gap_jax(d_post, ids["hand_r"], ids["part_b"]), jp.float32(0.5))
        cart_disp = jp.where(op_b, d_post.qpos[36] - init_cx, jp.float32(0.0))
        cart_vx = jp.where(op_b, d_post.qvel[35], jp.float32(0.0))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))

        in_hold = (step_t >= 64) & (step_t < 96)
        dw_l_cur = jp.where(in_hold & (n_la_ge1 >= 10), env_st["dw_l_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_l_cur"]))
        dw_r_cur = jp.where(in_hold & (n_rb_ge1 >= 10), env_st["dw_r_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_r_cur"]))
        dw_b_cur = jp.where(in_hold & (n_la_ge1 >= 10) & (n_rb_ge1 >= 10), env_st["dw_b_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_b_cur"]))
        dw_l_max = jp.maximum(env_st["dw_l_max"], dw_l_cur)
        dw_r_max = jp.maximum(env_st["dw_r_max"], dw_r_cur)
        dw_b_max = jp.maximum(env_st["dw_b_max"], dw_b_cur)

        r_l = hand_rew_jax(il_b, op_b, step_t, gap_la, f_la_mean, f_la_max, n_la_ge1, dw_l_cur)
        r_r = hand_rew_jax(ir_b, op_b, step_t, gap_rb, f_rb_mean, f_rb_max, n_rb_ge1, dw_r_cur)
        r_contact = r_l + r_r

        r_no_obj = 1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * jp.mean(delta_q * delta_q)
        both_cmd = il_b & ir_b
        any_cmd = il_b | ir_b
        both_all = (both_cmd & (n_la_ge1 >= 10) & (n_rb_ge1 >= 10)).astype(jp.float32)
        min_sub_lr = jp.minimum(n_la_ge1, n_rb_ge1).astype(jp.float32)
        if s2_plus:
            min_sub = min_sub_lr / 10.0
            both_any = ((n_la_ge1 > 0) & (n_rb_ge1 > 0)).astype(jp.float32)
            waist_yaw = d_post.qpos[19]
            if s3:
                r_both = (
                    2.5 * min_sub + 2.5 * both_all + 0.30 * jp.minimum(dw_b_cur.astype(jp.float32), 16.0) * both_all
                    + 1.2 * jp.exp(-((f_la_mean - f_rb_mean) / 2.5) ** 2) * both_any
                    + 1.5 * jp.clip(cart_vx / CM4_S3_BOTH_VX_CAP_M_S, 0.0, 1.0) * min_sub
                    + 2.0 * jp.clip(cart_disp / CM4_S3_BOTH_DISP_CAP_M, 0.0, 1.0) * min_sub
                    - 1.5 * waist_yaw * waist_yaw
                )
            else:
                r_both = (
                    2.5 * min_sub + 2.5 * both_all + 0.30 * jp.minimum(dw_b_cur.astype(jp.float32), 16.0) * both_all
                    + 1.2 * jp.exp(-((f_la_mean - f_rb_mean) / 2.5) ** 2) * both_any
                    + 2.0 * jp.clip(cart_vx / 0.18, 0.0, 1.2) * min_sub
                    + 2.0 * jp.clip(cart_disp / 0.10, 0.0, 1.2) * min_sub
                    - 1.5 * waist_yaw * waist_yaw
                )
            single_touch = jp.where(il_b, n_la_ge1, n_rb_ge1).astype(jp.float32) / 10.0
            r_single = (
                2.0 * jp.clip(cart_vx / 0.08, 0.0, 1.2) * single_touch
                + 2.0 * jp.clip(cart_disp / 0.05, 0.0, 1.2) * (single_touch > 0.0).astype(jp.float32)
            )
            r_push = jp.where(both_cmd, r_both, r_single)
        else:
            any_touch = ((il_b & (n_la_ge1 > 0)) | (ir_b & (n_rb_ge1 > 0))).astype(jp.float32)
            v_ref = jp.where(both_cmd, jp.float32(0.15), jp.float32(0.08))
            x_ref = jp.where(both_cmd, jp.float32(0.09), jp.float32(0.05))
            r_push = (
                2.5 * both_all + 0.25 * jp.minimum(dw_b_cur.astype(jp.float32), 16.0) * both_all
                + 2.0 * jp.clip(cart_vx / v_ref, 0.0, 1.2) * any_touch
                + 2.0 * jp.clip(cart_disp / x_ref, 0.0, 1.2)
            )
        r_off_still = -3.0 * (jp.abs(cart_disp) > 0.002).astype(jp.float32)
        r_extra = jp.where(~op_b, r_no_obj, jp.where(any_cmd & in_hold, r_push, jp.where(~any_cmd, r_off_still, jp.float32(0.0))))
        r_contact = r_contact + r_extra

        drift_m = jp.sqrt(dx_l * dx_l + dy_l * dy_l)
        s3_upright = (
            -2.0 * jp.maximum(0.0, tilt_max - CM4_S3_TILT_SOFT_DEG) / 4.5
            - 2.5 * jp.maximum(0.0, drift_m - CM4_S3_DRIFT_SOFT_M) / 0.05
        ) if s3 else jp.float32(0.0)
        r_stab = (
            1.2 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
            + 0.8 * jp.exp(-((tilt_max / 10.0) ** 2))
            + 0.3 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.4 * (sup_min >= 2).astype(jp.float32)
            - 1.5 * slip_rmse
            + s3_upright
            - 0.04 * jp.sum((delta_q - env_st["prev_dq"]) ** 2)
            - 0.005 * jp.sum(delta_q * delta_q)
        )
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0)
        tot_soft = (-2.5 * jp.maximum(0.0, tot_max - CM4_S2_SOFT_TOT_N) / 6.0) if s2_plus else jp.float32(0.0)
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32)
            - 8.0 * (self_max >= 0.5).astype(jp.float32)
            - 6.0 * (f_la_max > 20.0).astype(jp.float32)
            - 6.0 * (f_rb_max > 20.0).astype(jp.float32)
            + tot_soft
            - 6.0 * (tot_max > 25.0).astype(jp.float32)
            - 4.0 * jp.clip((tot_max - 25.0) / 20.0, 0.0, 2.0)
            - 12.0 * ((rz_min < 0.55) | (tilt_max > 35.0)).astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32)
        )
        reward = jp.where(all_fin, r_contact + r_stab + r_safe, jp.float32(-20.0))

        next_t = step_t + jp.int32(1)
        truncated = (~hard_fail) & (next_t >= HORIZON)
        terminated = hard_fail
        done = terminated | truncated

        next_phase = jp.fmod(env_st["phase"] + phase_dt + jp.float32(math.pi), jp.float32(2.0 * math.pi)) - jp.float32(math.pi)
        cached_c = (pla_s[-1], prb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        n_obs103, n_aobs, n_cobs = build_obs_single(d_post, il, ir, op, next_t, next_phase, effective, cached_c=cached_c)
        cont_st = dict(
            data=d_post, mode_id=mode_id, intent_l=il, intent_r=ir, obj_pres=op, init_cx=init_cx,
            step_t=next_t, phase=next_phase, history=effective, prev_dq=delta_q,
            obs_103=n_obs103, actor_obs=n_aobs, critic_obs=n_cobs,
            dw_l_cur=dw_l_cur, dw_l_max=dw_l_max, dw_r_cur=dw_r_cur, dw_r_max=dw_r_max,
            dw_b_cur=dw_b_cur, dw_b_max=dw_b_max,
        )
        next_st = jax.tree_util.tree_map(lambda a, b_: a if isinstance(a, np.ndarray) else jp.where(done, a, b_), init_st, cont_st)
        info = dict(
            reward=reward, terminated=terminated.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), gap_la=gap_la, gap_rb=gap_rb,
            f_la_mean=f_la_mean, f_la_max=f_la_max, f_rb_mean=f_rb_mean, f_rb_max=f_rb_max,
            cart_disp=cart_disp,
            over_cap=((f_la_max > 20.0) | (f_rb_max > 20.0) | (tot_max > 25.0)).astype(jp.float32),
            unw_hit=(unw_max >= 1.0).astype(jp.float32), self_hit=(self_max >= 1.0).astype(jp.float32),
            fp_unwanted_hand=(((~il_b) & (f_la_max >= 1.0)) | ((~ir_b) & (f_rb_max >= 1.0))).astype(jp.float32),
            root_drift_m=drift_m, tilt_max=tilt_max,
            post_recontact=((step_t >= 100) & ((f_la_max >= 0.5) | (f_rb_max >= 0.5))).astype(jp.float32),
            dw_l_max=dw_l_max.astype(jp.float32), dw_r_max=dw_r_max.astype(jp.float32), dw_b_max=dw_b_max.astype(jp.float32),
            min_sub_lr=min_sub_lr,
            all_fin=all_fin.astype(jp.float32),
        )
        return next_st, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0, 0, 0, 0)))

    def make_collector(steps):
        @jax.jit
        def collect(params, init_st, key):
            def tick(carry, _):
                st, k = carry
                k, k_act = jax.random.split(k)
                mu, ls = actor_dist(params["policy"], st["actor_obs"])
                z = mu + jp.exp(ls) * jax.random.normal(k_act, mu.shape, dtype=jp.float32)
                lp = gaussian_log_prob(z, mu, ls)
                val = critic_val(params["value"], st["critic_obs"])
                nxt, info = jax.vmap(step_single)(st, init_st, z)
                row = dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"], z=z, old_lp=lp, value=val,
                    reward=info["reward"], terminated=info["terminated"], truncated=info["truncated"],
                    in_hold=info["in_hold"], gap_la=info["gap_la"], gap_rb=info["gap_rb"],
                    f_la_mean=info["f_la_mean"], f_la_max=info["f_la_max"],
                    f_rb_mean=info["f_rb_mean"], f_rb_max=info["f_rb_max"],
                    cart_disp=info["cart_disp"], over_cap=info["over_cap"],
                    unw_hit=info["unw_hit"], self_hit=info["self_hit"],
                    fp_unwanted_hand=info["fp_unwanted_hand"],
                    root_drift_m=info["root_drift_m"], tilt_max=info["tilt_max"],
                    post_recontact=info["post_recontact"],
                    dw_l_max=info["dw_l_max"], dw_r_max=info["dw_r_max"], dw_b_max=info["dw_b_max"],
                    min_sub_lr=info["min_sub_lr"],
                    all_fin=info["all_fin"],
                )
                return (nxt, k), row

            (st_end, _), traj = jax.lax.scan(tick, (init_st, key), None, length=steps)
            boot_v = critic_val(params["value"], st_end["critic_obs"])
            return st_end, traj, boot_v
        return collect

    @jax.jit
    def compute_gae_cm4(rewards, values, boot_v, terminated, truncated):
        scaled_r = rewards * jp.float32(CM4_REWARD_SCALE)
        next_vals = jp.concatenate([values[1:], boot_v[None, :]], axis=0)

        def body(last_gae, xs):
            r, v, nv, tm, tr = xs
            non_done = (1.0 - tm) * (1.0 - tr)
            delta = r + GAMMA * nv * non_done - v
            gae = delta + GAMMA * GAE_LAMBDA * non_done * last_gae
            return gae, gae

        _, adv = jax.lax.scan(body, jp.zeros_like(boot_v), (scaled_r, values, next_vals, terminated, truncated), reverse=True)
        return adv + values, adv

    tx_actor = optax.chain(optax.clip_by_global_norm(CM4_ACTOR_GRAD_NORM), optax.scale_by_adam())
    tx_critic = optax.chain(optax.clip_by_global_norm(CM4_CRITIC_GRAD_NORM), optax.scale_by_adam())

    def actor_loss_fn(pol_params, batch):
        mu, ls = actor_dist(pol_params, batch["actor_obs"])
        lp = gaussian_log_prob(batch["z"], mu, ls)
        logratio = lp - batch["old_lp"]
        ratio = jp.exp(logratio)
        adv = batch["adv"]
        adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)
        pl = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv))
        ent = jp.mean(jp.sum(ls + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1))
        loss = pl - CM4_ENTROPY_COEF * ent
        approx_kl = jp.mean(jp.expm1(logratio) - logratio)
        clip_frac = jp.mean((jp.abs(ratio - 1.0) > CLIP_EPS).astype(jp.float32))
        return loss, dict(policy_loss=pl, entropy=ent, approx_kl=approx_kl, clip_frac=clip_frac)

    def critic_loss_fn(val_params, batch):
        val = critic_val(val_params, batch["critic_obs"])
        return CM4_VALUE_COEF * jp.mean((val - batch["ret"]) ** 2)

    @jax.jit
    def grad_step(pol_params, val_params, batch):
        (aloss, am), agrads = jax.value_and_grad(actor_loss_fn, has_aux=True)(pol_params, batch)
        vloss, vgrads = jax.value_and_grad(critic_loss_fn)(val_params, batch)
        agn = optax.global_norm(agrads)
        vgn = optax.global_norm(vgrads)
        afin = jp.all(jp.isfinite(aloss)) & jp.isfinite(agn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(agrads)]))
        vfin = jp.all(jp.isfinite(vloss)) & jp.isfinite(vgn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(vgrads)]))
        return agrads, vgrads, am, vloss, agn, vgn, afin & vfin

    @jax.jit
    def apply_adam(pol_params, val_params, opt_a, opt_c, agrads, vgrads, lr_a, lr_c):
        ua, nxt_oa = tx_actor.update(agrads, opt_a)
        ua = jax.tree_util.tree_map(lambda u: -lr_a * u, ua)
        nxt_p = optax.apply_updates(pol_params, ua)
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], log_std_min, CM4_LOG_STD_MAX))
        uc, nxt_oc = tx_critic.update(vgrads, opt_c)
        uc = jax.tree_util.tree_map(lambda u: -lr_c * u, uc)
        nxt_v = optax.apply_updates(val_params, uc)
        return nxt_p, nxt_v, nxt_oa, nxt_oc

    @jax.jit
    def apply_critic_only(val_params, opt_c, vgrads, lr_c):
        uc, nxt_oc = tx_critic.update(vgrads, opt_c)
        uc = jax.tree_util.tree_map(lambda u: -lr_c * u, uc)
        return optax.apply_updates(val_params, uc), nxt_oc

    @jax.jit
    def mjx_single_substep(d, ctrl):
        d_n = mjx.step(mjx_model, d.replace(ctrl=ctrl))
        pla, prb, tp, unw, sf, fl, fr, sup, f_ok = mjx_bimanual_contacts(
            jp, d_n.contact.geom, d_n.contact.efc_address, d_n.contact.dim, d_n.contact.dist,
            d_n.contact.includemargin, d_n.efc_force,
            ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"],
            ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d_n, pla, prb, tp, unw, sf, fl, fr, sup, f_ok

    return dict(
        base_data=base_data, reset_batch=reset_batch, make_collector=make_collector,
        compute_gae=compute_gae_cm4, grad_step=grad_step, apply_adam=apply_adam,
        apply_critic_only=apply_critic_only,
        tx_actor=tx_actor, tx_critic=tx_critic, lp1_forward=jax.jit(lp1_forward),
        actor_dist=jax.jit(actor_dist), mjx_single_substep=mjx_single_substep,
    )


def _run_cm4_solver_parity_check(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim):
    """Verify bimanual dynamic push-cart physics & contact force parity on CPU (iter=50) vs MJX (iter=8)."""
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = cm4_compile_cpu_eval(args, plan, cpu_dir, presence=True)
    cpu_d = mj.MjData(cpu_m)
    cpu_d.qpos[:36] = plan["cm2"]["qpos_reset"]
    cpu_d.qpos[36] = 0.0
    cpu_d.qvel[:] = 0.0
    mj.mj_forward(cpu_m, cpu_d)

    d_mjx = engine["base_data"]
    err_a = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["part_a"]], float) - np.asarray(cpu_d.geom_xpos[cids["part_a"]], float))))
    err_b = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["part_b"]], float) - np.asarray(cpu_d.geom_xpos[cids["part_b"]], float))))
    need(err_a < 1e-5 and err_b < 1e-5, f"PARITY_PART_POS_{err_a:.6g}_{err_b:.6g}")

    # Scripted symmetric bimanual forward reach on CPU to push the dynamic cart with BOTH hands
    jnames = plan["cm2"]["joint_names"]
    l_sp = jnames.index("left_shoulder_pitch_joint"); l_el = jnames.index("left_elbow_joint")
    r_sp = jnames.index("right_shoulder_pitch_joint"); r_el = jnames.index("right_elbow_joint")
    default = lp1_mat["default"]
    foot_ids = (cids["left_foot"], cids["right_foot"])
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
    phase_v = np.array([0.0, np.pi], dtype=np.float32)
    hist = np.zeros(ACTION_DIM, dtype=np.float32)
    hold_int = np.zeros(3, float)

    cpu_act_l = cpu_z_l = mjx_act_l = mjx_z_l = 0
    cpu_act_r = cpu_z_r = mjx_act_r = mjx_z_r = 0
    diffs_l, diffs_r, cart_step_diffs = [], [], []
    cpu_la_max = cpu_rb_max = mjx_la_max = mjx_rb_max = 0.0
    d_mjx_roll = engine["base_data"]

    for k in range(HORIZON):
        sens = n.cm_sensors(mj, cpu_m, cpu_d)
        cmd, hold_int = n.cm_r9_cmd(cpu_d.qpos[:36], sens, ref_xy, ref_yaw, hold_int)
        obs = n.cm_r38_observation(cpu_d.qpos[:36], cpu_d.qvel[:35], sens, default, phase_v, hist, command=cmd)
        raw = lp1_mat["act"](obs)
        u = float(np.clip((k - 15.0) / 55.0, 0.0, 1.0)) if k < 96 else float(np.clip((127.0 - k) / 32.0, 0.0, 1.0))
        a = u * u * (3.0 - 2.0 * u)
        dq = np.zeros(ACTION_DIM, dtype=np.float64)
        dq[l_sp] = -0.28 * a; dq[l_el] = -0.14 * a
        dq[r_sp] = -0.28 * a; dq[r_el] = -0.14 * a
        target = np.clip((default + 0.5 * raw).astype(np.float64) + dq, lim[:, 0], lim[:, 1])
        eff_a = ((target - default.astype(np.float64)) / 0.5).astype(np.float32)

        gl = _capsule_sphere_gap(cpu_d.geom_xpos, cpu_d.geom_xmat, cids["hand_l"], cpu_d.geom_xpos[cids["part_a"]])
        gr = _capsule_sphere_gap(cpu_d.geom_xpos, cpu_d.geom_xmat, cids["hand_r"], cpu_d.geom_xpos[cids["part_b"]])
        near = (gl < 0.008) or (gr < 0.008)

        for _ in range(10):
            if near:
                d_sync = engine["base_data"].replace(
                    qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                    qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                    qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
                )
                d_sn, pla_m, prb_m, *_ = engine["mjx_single_substep"](d_sync, target.astype(np.float32))
                pla_mv, prb_mv, cx_mv = float(pla_m), float(prb_m), float(d_sn.qpos[36])
            else:
                pla_mv = prb_mv = cx_mv = None

            cpu_d.ctrl[:] = target
            mj.mj_step(cpu_m, cpu_d)
            pla_c, prb_c, _, _, _, _, recs = cm4_cpu_contacts(
                mj, cpu_m, cpu_d, cids["part_a"], cids["part_b"], cids["hand_l"], cids["hand_r"], foot_ids, cids["floor"]
            )
            cpu_la_max = max(cpu_la_max, pla_c); cpu_rb_max = max(cpu_rb_max, prb_c)
            has_l = any(((r["geom1"] == "cm2_part_A" and r["geom2"] == "left_hand_collision") or (r["geom2"] == "cm2_part_A" and r["geom1"] == "left_hand_collision")) for r in recs)
            has_r = any(((r["geom1"] == "cm2_part_B" and r["geom2"] == "right_hand_collision") or (r["geom2"] == "cm2_part_B" and r["geom1"] == "right_hand_collision")) for r in recs)
            if has_l:
                cpu_act_l += 1
                if pla_c == 0.0: cpu_z_l += 1
            if has_r:
                cpu_act_r += 1
                if prb_c == 0.0: cpu_z_r += 1
            if pla_mv is not None:
                mjx_la_max = max(mjx_la_max, pla_mv); mjx_rb_max = max(mjx_rb_max, prb_mv)
                cart_step_diffs.append(abs(cx_mv - float(cpu_d.qpos[36])))
                if has_l:
                    mjx_act_l += 1
                    if pla_mv == 0.0: mjx_z_l += 1
                    diffs_l.append(abs(pla_mv - pla_c))
                if has_r:
                    mjx_act_r += 1
                    if prb_mv == 0.0: mjx_z_r += 1
                    diffs_r.append(abs(prb_mv - prb_c))
            d_mjx_roll, *_ = engine["mjx_single_substep"](d_mjx_roll, target.astype(np.float32))

        phase_v = np.fmod(phase_v + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        hist = eff_a.copy()

    cpu_cart_disp = float(cpu_d.qpos[36])
    mjx_cart_disp = float(d_mjx_roll.qpos[36])
    zl_rate = (mjx_z_l / mjx_act_l) if mjx_act_l > 0 else 1.0
    zr_rate = (mjx_z_r / mjx_act_r) if mjx_act_r > 0 else 1.0
    mean_dl = float(np.mean(diffs_l)) if diffs_l else 999.0
    mean_dr = float(np.mean(diffs_r)) if diffs_r else 999.0
    max_cx_diff = float(np.max(cart_step_diffs)) if cart_step_diffs else 999.0
    return dict(
        part_a_pos_err_m=err_a,
        part_b_pos_err_m=err_b,
        cpu_active_L=cpu_act_l, cpu_zero_L=cpu_z_l, mjx_active_L=mjx_act_l, mjx_zero_L=mjx_z_l, mjx_zero_L_rate=zl_rate,
        cpu_active_R=cpu_act_r, cpu_zero_R=cpu_z_r, mjx_active_R=mjx_act_r, mjx_zero_R=mjx_z_r, mjx_zero_R_rate=zr_rate,
        cpu_pair_LA_max_N=cpu_la_max, mjx_pair_LA_max_N=mjx_la_max,
        cpu_pair_RB_max_N=cpu_rb_max, mjx_pair_RB_max_N=mjx_rb_max,
        same_state_diff_L_mean_N=mean_dl, same_state_diff_R_mean_N=mean_dr,
        same_state_cart_x_max_diff_m=max_cx_diff,
        cpu_cart_disp_m=cpu_cart_disp,
        mjx_cart_disp_m=mjx_cart_disp,
        mjx_rollout_finite=bool(np.all(np.isfinite(np.asarray(d_mjx_roll.qpos)))),
        parity_pass=(
            cpu_z_l == 0 and cpu_z_r == 0
            and mjx_act_l > 0 and mjx_act_r > 0
            and zl_rate <= 0.10 and zr_rate <= 0.10
            and mjx_la_max >= 1.0 and mjx_rb_max >= 1.0
            and mean_dl <= 2.5 and mean_dr <= 2.5
            and max_cx_diff <= 1e-3
            and cpu_cart_disp >= 0.002
        ),
    )


def load_cm4_init_policy(args, pin):
    """Load and SHA256-verify pinned parent CM4 checkpoint for warm-start."""
    need(getattr(args, "cm4_init_policy", None) is not None, "MISSING_CM4_INIT_POLICY")
    p = Path(args.cm4_init_policy).resolve(strict=True)
    need(p.is_file(), "CM4_INIT_POLICY_FILE")
    sz = p.stat().st_size
    digest = n.raw_sha(p)
    need(sz == pin["bytes"] and digest == pin["sha256"], "CM4_INIT_POLICY_PIN")
    pol_np, meta = load_cm4_checkpoint_npz(p)
    receipt = dict(file=p.name, path=str(p), bytes=sz, sha256=digest, meta=meta)
    return pol_np, meta, receipt


def load_cm4_s1_init_policy(args):
    return load_cm4_init_policy(args, CM4_S1_FINAL_PIN)


def load_cm4_s2_init_policy(args):
    return load_cm4_init_policy(args, CM4_S2_FINAL_PIN)


def run_worker(args, plan):
    """Execute authenticated CM4-S1/S2/S3 preflight + bounded bimanual dynamic-push PPO + CPU eval."""
    phase = args.phase
    need(phase in (CM4_S1_PHASE, CM4_S2_PHASE, CM4_S3_PHASE), "EXPECTED_CM4_PHASE")
    s2 = phase == CM4_S2_PHASE
    s3 = phase == CM4_S3_PHASE
    warm = s2 or s3
    tag = "CM4_S3" if s3 else ("CM4_S2" if s2 else "CM4_S1")
    source_admission(args.expected_head)
    slot = slot_path(args.output_root, phase)
    claim = json.loads((slot / "claim.json").read_bytes())
    need(
        claim["head"] == args.expected_head
        and claim["phase"] == phase
        and claim["host_sha256"] == phase_sha(phase)
        and claim["permission"] == permission_token(phase)
        and secrets.compare_digest(claim["nonce"], os.environ.pop("CMUL_CLAIM_NONCE", "")),
        "WORKER_CLAIM",
    )
    n.write_new(slot / "worker_claim.json", dict(pid=os.getpid(), phase=phase))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))

    cm3._bootstrap_nvcc()
    import jax
    import jax.numpy as jp
    import optax

    lp1_mat = cm3._load_lp1_raw(args)
    init_receipt = None
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_cm4_model(args, plan, work_dir)
    engine = _make_jax_cm4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, s2=s2, s3=s3)

    seed_v = 26021903 if s3 else (26021902 if s2 else 26021901)
    params_np = init_cm4_params_np(seed=seed_v)
    if s2:
        init_pol_np, _, init_receipt = load_cm4_s1_init_policy(args)
        params_np["policy"] = init_pol_np
    elif s3:
        init_pol_np, _, init_receipt = load_cm4_s2_init_policy(args)
        params_np["policy"] = init_pol_np
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes_np, il_np, ir_np, op_np = make_cm4_env_specs(N_ENVS, s2=warm)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    il_j = jp.asarray(il_np, dtype=jp.int32)
    ir_j = jp.asarray(ir_np, dtype=jp.int32)
    op_j = jp.asarray(op_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes, il_j, ir_j, op_j)
    jax.block_until_ready(init_st)

    # 1. Fail-closed preflight parity checks (0 Adam updates)
    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _ = cm4_actor_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    zero_init_max = float(np.max(np.abs(mu0_jx_np)))
    actor_np_jx_diff = float(np.max(np.abs(mu0_jx_np - mu0_np)))
    if warm:
        need(bool(np.isfinite(mu0_jx_np).all()) and actor_np_jx_diff < 1e-5, "WARMSTART_ACTOR_PARITY")
    else:
        need(zero_init_max == 0.0 and actor_np_jx_diff < 1e-6, "ZERO_INIT_AND_PARITY")

    parity = _run_cm4_solver_parity_check(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    # 2. Bounded bimanual dynamic-push PPO
    n_rollouts = CM4_S3_ROLLOUTS if s3 else (CM4_S2_ROLLOUTS if s2 else CM4_ROLLOUTS)
    n_transitions = CM4_S3_TRANSITIONS if s3 else (CM4_S2_TRANSITIONS if s2 else CM4_TRANSITIONS)
    max_adam = CM4_S3_MAX_ADAM if s3 else (CM4_S2_MAX_ADAM if s2 else CM4_MAX_ADAM)
    lr_min = CM4_S3_LR_ACTOR_MIN if s3 else (CM4_S2_LR_ACTOR_MIN if s2 else CM4_LR_ACTOR_MIN)
    lr_max = CM4_S3_LR_ACTOR_MAX if s3 else (CM4_S2_LR_ACTOR_MAX if s2 else CM4_LR_ACTOR_MAX)
    warmup_r = CM4_S3_CRITIC_WARMUP_ROLLOUTS if s3 else (CM4_S2_CRITIC_WARMUP_ROLLOUTS if s2 else 0)

    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_actor = float(CM4_S3_LR_ACTOR_INIT if s3 else (CM4_S2_LR_ACTOR_INIT if s2 else CM4_LR_ACTOR_INIT))
    lr_critic = float(CM4_LR_CRITIC)
    rollout_logs = []
    best_score = -1e9
    best_policy_np = None
    best_rollout = -1

    m_off = modes_np == MODE_OFF
    m_left = modes_np == MODE_LEFT_ONLY
    m_right = modes_np == MODE_RIGHT_ONLY
    m_both = modes_np == MODE_BOTH_PUSH
    m_active = (il_np > 0) | (ir_np > 0)

    for r_idx in range(1, n_rollouts + 1):
        in_warmup = warm and (r_idx <= warmup_r)
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes, il_j, ir_j, op_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))

        rew_np = np.asarray(traj["reward"])
        dw_l = np.asarray(traj["dw_l_max"][-1])
        dw_r = np.asarray(traj["dw_r_max"][-1])
        dw_b = np.asarray(traj["dw_b_max"][-1])
        disp_end = np.asarray(traj["cart_disp"][-1])
        fp_uh = np.sum(np.asarray(traj["fp_unwanted_hand"]), axis=0) > 0.5
        over_cap = np.sum(np.asarray(traj["over_cap"]), axis=0) > 0.5
        post_rec = np.sum(np.asarray(traj["post_recontact"]), axis=0) > 0.5
        tilt_max_env = np.max(np.asarray(traj["tilt_max"]), axis=0)
        fall_rate = float(np.mean(np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5))
        unw_rate = float(np.mean(np.sum(np.asarray(traj["unw_hit"]), axis=0) > 0.5))
        self_rate = float(np.mean(np.sum(np.asarray(traj["self_hit"]), axis=0) > 0.5))
        in_hold_np = np.asarray(traj["in_hold"]) > 0.5
        gap_la = np.asarray(traj["gap_la"]); gap_rb = np.asarray(traj["gap_rb"])
        min_sub_arr = np.asarray(traj["min_sub_lr"])

        left_dw = float(np.mean(dw_l[m_left])); left_ge10 = float(np.mean(dw_l[m_left] >= 10.0))
        right_dw = float(np.mean(dw_r[m_right])); right_ge10 = float(np.mean(dw_r[m_right] >= 10.0))
        both_dw = float(np.mean(dw_b[m_both])); both_ge10 = float(np.mean(dw_b[m_both] >= 10.0))
        both_min_sub = float(np.mean(min_sub_arr[:, m_both][in_hold_np[:, m_both]]))
        left_disp = float(np.mean(disp_end[m_left]))
        right_disp = float(np.mean(disp_end[m_right]))
        both_disp = float(np.mean(disp_end[m_both]))
        off_fp = float(np.mean(fp_uh[m_off]))
        lr_cross_fp = float(np.mean(fp_uh[m_left | m_right]))
        active_over_cap = float(np.mean(over_cap[m_active]))
        post_recontact_rate = float(np.mean(post_rec[m_active]))
        tilt_over8_rate = float(np.mean(tilt_max_env[m_both] > 8.0))
        both_gap_mm = 500.0 * (float(np.mean(gap_la[:, m_both][in_hold_np[:, m_both]])) + float(np.mean(gap_rb[:, m_both][in_hold_np[:, m_both]])))
        mean_ret = float(np.mean(np.sum(rew_np, axis=0)))
        if s3:
            score = (
                1.5 * left_ge10 + 1.5 * right_ge10 + 3.5 * both_ge10
                + 0.05 * (left_dw + right_dw) + 0.12 * both_dw + 0.25 * both_min_sub
                + 4.0 * min(both_disp, 0.09) + 2.0 * min(left_disp, 0.07) + 2.0 * min(right_disp, 0.07)
                - 3.0 * off_fp - 3.0 * lr_cross_fp - 3.0 * active_over_cap
                - 4.0 * post_recontact_rate - 2.0 * tilt_over8_rate
                - 2.0 * min(max(0.0, both_gap_mm / 1000.0), 0.10)
            )
        elif s2:
            score = (
                1.5 * left_ge10 + 1.5 * right_ge10 + 3.5 * both_ge10
                + 0.05 * (left_dw + right_dw) + 0.12 * both_dw + 0.25 * both_min_sub
                + 4.0 * min(both_disp, 0.12) + 2.0 * min(left_disp, 0.07) + 2.0 * min(right_disp, 0.07)
                - 3.0 * off_fp - 3.0 * lr_cross_fp - 2.5 * active_over_cap
                - 2.0 * min(max(0.0, both_gap_mm / 1000.0), 0.10)
            )
        else:
            score = (
                1.5 * left_ge10 + 1.5 * right_ge10 + 2.5 * both_ge10
                + 0.05 * (left_dw + right_dw + both_dw)
                + 4.0 * min(both_disp, 0.12) + 2.0 * min(left_disp, 0.07) + 2.0 * min(right_disp, 0.07)
                - 3.0 * off_fp - 3.0 * lr_cross_fp - 2.5 * active_over_cap
                - 2.0 * min(max(0.0, both_gap_mm / 1000.0), 0.10)
            )

        pol_before_sgd = pol_p
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = HORIZON * N_ENVS
        mb_size = n_total // CM4_MINIBATCHES

        kl_vals, pl_vals, vl_vals, agn_vals, vgn_vals = [], [], [], [], []
        soft_stopped = False
        for ep_i in range(CM4_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(CM4_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                agrads, vgrads, am, vloss, agn, vgn, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                if in_warmup:
                    val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vgrads, jp.float32(lr_critic))
                    adam_updates += 1
                    kl_vals.append(0.0); pl_vals.append(float(am["policy_loss"])); vl_vals.append(float(vloss))
                    agn_vals.append(0.0); vgn_vals.append(float(vgn))
                else:
                    kl = float(am["approx_kl"])
                    need(kl <= CM4_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                    if kl >= CM4_SOFT_KL:
                        soft_stopped = True
                        break
                    pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                        pol_p, val_p, opt_a, opt_c, agrads, vgrads, jp.float32(lr_actor), jp.float32(lr_critic)
                    )
                    adam_updates += 1
                    kl_vals.append(kl); pl_vals.append(float(am["policy_loss"])); vl_vals.append(float(vloss))
                    agn_vals.append(float(agn)); vgn_vals.append(float(vgn))
            if soft_stopped:
                break

        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        lr_used = 0.0 if in_warmup else lr_actor
        if not in_warmup:
            if soft_stopped or mean_kl > CM4_TARGET_KL_HI:
                lr_actor = max(lr_min, lr_actor * 0.75)
            elif mean_kl < CM4_TARGET_KL_LO and not soft_stopped:
                lr_actor = min(lr_max, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, warmup=in_warmup, adam_updates=adam_updates, lr_actor=lr_used, lr_critic=lr_critic,
            mean_return=mean_ret, explained_var=ev_score,
            both_gap_mm=both_gap_mm, both_min_sub=both_min_sub,
            left_dw=left_dw, left_ge10=left_ge10, left_disp_cm=left_disp * 100.0,
            right_dw=right_dw, right_ge10=right_ge10, right_disp_cm=right_disp * 100.0,
            both_dw=both_dw, both_ge10=both_ge10, both_disp_cm=both_disp * 100.0,
            off_fp=off_fp, lr_cross_fp=lr_cross_fp, active_over_cap=active_over_cap,
            post_recontact_rate=post_recontact_rate, tilt_over8_rate=tilt_over8_rate,
            root_drift_mm=float(np.mean(np.asarray(traj["root_drift_m"]))) * 1000.0,
            tilt_max_deg=float(np.max(np.asarray(traj["tilt_max"]))),
            fall_rate=fall_rate, unw_rate=unw_rate, self_rate=self_rate,
            std_arms_mean=float(np.mean(np.exp(np.asarray(pol_p["log_std"])[15:]))),
            policy_loss=float(np.mean(pl_vals)) if pl_vals else 0.0,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            actor_gn=float(np.mean(agn_vals)) if agn_vals else 0.0,
            critic_gn=float(np.mean(vgn_vals)) if vgn_vals else 0.0,
            mean_kl=mean_kl, soft_stopped=soft_stopped, score=score,
        )
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)

        if (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score
            best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before_sgd)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np
        best_rollout = n_rollouts
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    best_name = f"policy_{tag}_BEST.npz"
    final_name = f"policy_{tag}_FINAL.npz"
    best_rec = cm3.save_checkpoint_npz(ckpts_dir / best_name, best_policy_np, dict(arch="cm4_cmd_skip", phase=phase, role="BEST", rollout=best_rollout, score=best_score))
    final_rec = cm3.save_checkpoint_npz(ckpts_dir / final_name, final_policy_np, dict(arch="cm4_cmd_skip", phase=phase, role="FINAL", rollout=n_rollouts, adam=adam_updates))

    # 3. Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Evaluation
    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / best_name, best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / final_name, final_rec))

    pass_label = (
        "CM4_S3_BIMANUAL_PUSH_PASS_REVIEW" if s3
        else ("CM4_S2_BIMANUAL_PUSH_PASS_REVIEW" if s2 else "CM4_S1_BIMANUAL_PUSH_PASS_REVIEW")
    )
    for role, ckpt_path, ckpt_rec in unique_ckpts:
        pol, _ = load_cm4_checkpoint_npz(ckpt_path)
        role_dir = slot / f"cpu_eval_{role.lower()}"
        role_dir.mkdir(mode=0o700)
        ep_rows = []
        for idx_e, spec in enumerate(CM4_CPU_EVAL_MODES):
            ep_dir = role_dir / f"episode_{idx_e:02d}"
            ep_dir.mkdir(mode=0o700)
            row = run_cm4_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec)
            ep_rows.append(row)
            print(f"{tag}_CPU_EVAL_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = cm4_cpu_eval_disposition(ep_rows, phase=phase)
        eval_results[role] = dict(checkpoint=ckpt_rec, disposition=disp, episodes=ep_rows)

    overall_disp = (
        pass_label
        if any(v["disposition"] == pass_label for v in eval_results.values())
        else "HOLD_CM4_BIMANUAL_PUSH"
    )
    report = dict(
        phase=phase,
        contract_sha256=phase_sha(phase),
        lp1_pin=dict(n.CM_LP1_PIN),
        init_policy_receipt=init_receipt,
        lp1_jax_numpy_max_diff=lp1_parity,
        zero_init_max_abs=zero_init_max,
        actor_np_jx_diff=actor_np_jx_diff,
        solver_parity=parity,
        training_transitions=n_transitions,
        optimizer_updates=adam_updates,
        optimizer_updates_cap=max_adam,
        rollouts=rollout_logs,
        checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results,
        disposition=overall_disp,
        scientific_acceptance=False,
        continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall_disp, adam=adam_updates, transitions=n_transitions), sort_keys=True), flush=True)


def _dry_compile_cm4_xml(args, plan):
    """CPU-only MuJoCo 3.2.7 XML compile verification for plan admission (0 GPU, 0 SGD)."""
    import mujoco
    need(mujoco.__version__ == "3.2.7", "PLAN_MUJOCO_VERSION")
    out = {}
    with tempfile.TemporaryDirectory(prefix="cm4_xml_check_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("object" if presence else "no_object")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_cm4_xml_blobs(args, plan, presence=presence)
            (sub / "cm4_robot.xml").write_bytes(rob_b)
            (sub / "cm4_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "cm4_scene.xml"))
            exp_nq, exp_nv = (37, 36) if presence else (36, 35)
            need(int(m.nq) == exp_nq and int(m.nv) == exp_nv and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            if presence:
                sj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cm4_slide_x")
                need(sj >= 0 and int(m.jnt_qposadr[sj]) == 36 and int(m.jnt_dofadr[sj]) == 35, "PLAN_SLIDE_ADR")
            out["object" if presence else "no_object"] = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nkey=int(m.nkey))
    return out


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    xml_check = _dry_compile_cm4_xml(args, plan)
    init_receipt = None
    if args.phase == CM4_S2_PHASE:
        _, _, init_receipt = load_cm4_s1_init_policy(args)
    elif args.phase == CM4_S3_PHASE:
        _, _, init_receipt = load_cm4_s2_init_policy(args)
    contract = s3_contract() if args.phase == CM4_S3_PHASE else (s2_contract() if args.phase == CM4_S2_PHASE else s1_contract())
    return dict(
        schema="IARL_CM4_ADMISSION_1",
        phase=args.phase,
        head=args.expected_head,
        host_sha256=phase_sha(args.phase),
        source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"],
        lp1_receipt=lp1_mat["receipt"],
        init_policy_receipt=init_receipt,
        xml_preflight=xml_check,
        backend_contract=contract,
        gpu_memory_cap_mib=GPU_CAP,
        wall_seconds=CM4_DEADLINE,
        output_cap=OUTPUT_CAP,
        log_cap=LOG_CAP,
        gpu_scheduling="owner_manual_no_busy_process_probe",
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
    n.write_new(slot / "claim.json", dict(
        phase=phase, head=args.expected_head, nonce=nonce, host_sha256=phase_sha(phase), permission=args.approve,
    ))
    n.write_new(slot / "admission.json", material)

    started = time.monotonic()
    peak_gpu = 0
    gpu_uuid = None
    proc = None
    error = None
    try:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "JAX_PLATFORMS", "JAX_PLATFORM_NAME", "XLA_FLAGS", "LD_LIBRARY_PATH"):
            env.pop(k, None)
        env.update(
            CMUL_CLAIM_NONCE=nonce,
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            JAX_ENABLE_X64="0",
            JAX_DEFAULT_MATMUL_PRECISION="highest",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            WANDB_DISABLED="true",
        )
        cmd = [
            sys.executable, "-B", "-m", "research.cmul.cm4", "worker", phase,
            "--expected-head", args.expected_head,
            "--output-root", str(args.output_root),
            "--d1", str(args.d1),
            "--playground", str(args.playground),
            "--lp1-policy", str(args.lp1_policy),
        ]
        if phase in (CM4_S2_PHASE, CM4_S3_PHASE):
            cmd.extend(["--cm4-init-policy", str(args.cm4_init_policy)])
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < CM4_DEADLINE, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None:
                    gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM4_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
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
        phase=phase,
        complete=complete,
        optimizer_updates=int(ev.get("optimizer_updates", 0)) if complete else 0,
        training_transitions=int(ev.get("training_transitions", 0)) if complete else 0,
        disposition=ev.get("disposition", "HOLD_TECHNICAL") if complete else "HOLD_TECHNICAL",
        scientific_acceptance=False,
        continuation_authorized=False,
        error=error,
        elapsed_seconds=time.monotonic() - started,
        peak_sampled_gpu_mib=peak_gpu,
    )
    n.write_new(slot / "terminal.json", term)
    print(json.dumps(term, sort_keys=True), flush=True)
    need(complete, "NATIVE_STOP")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("plan", "run", "worker"))
    ap.add_argument("phase", choices=(CM4_S1_PHASE, CM4_S2_PHASE, CM4_S3_PHASE))
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--output-root", type=Path, default=Path("/data/nguyenbui/iarl"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--cm4-init-policy", type=Path)
    ap.add_argument("--approve")
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "output_root"):
        setattr(args, nm, getattr(args, nm).absolute())
    if args.cm4_init_policy is not None:
        args.cm4_init_policy = args.cm4_init_policy.absolute()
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
