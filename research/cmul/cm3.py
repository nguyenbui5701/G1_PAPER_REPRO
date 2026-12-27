"""CM3 — ContactMimic Whole-Body Contact-Conditioned Residual PPO on Unitree G1.

Host functions import no simulator/JAX. Native MJX GPU execution and PPO updates
require an explicit owner approval token on an exact clean reviewed HEAD and
claim a unique one-use slot without automatic retries.

Architecture (anchored to ContactMimic arXiv:2607.08742 & CM2-R11 evidence):
  - Frozen LP1 locomotion parent (policy_0058097664.npz, 103D -> 29D tanh).
  - Whole-body 29D residual actor (117D proprioception + explicit part-level
    binary contact command c_bar_t -> 128 -> 64 -> 29, zero-initialized head,
    bounded per-group rad caps: legs 0.12, waist 0.15, arms 0.35).
  - Privileged critic (125D = 117D actor + 8D privileged forces/gaps -> 128 -> 64 -> 1).
  - 4 balanced rollout modes decoupling binary contact command from kinematics:
    CONTACT_ON (35%), CONTACT_OFF (30%, identical object/pose, c_bar=[0,0]),
    NO_OBJECT (15%), PERTURBED_FIXTURE_ON (20%, fixture +/-3 cm in X/Y/Z).
  - Mandatory MJX-vs-CPU (iterations=50, ls_iterations=20) solver parity gate in
    CM3-S1 (0 SGD) and independent native CPU MuJoCo evaluation in CM3-S2.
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
import xml.etree.ElementTree as ET

import numpy as np

from . import host_audit as h
from . import native_eval as n

NVCC_PATH = Path("/home/labrobot/nguyenbui/humanoid/G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1/nvcc_compat.py")

# Stage constants (immutable contract pins)
S1_PHASE = "cm3-s1"
S2_PHASE = "cm3-s2"
S3_PHASE = "cm3-s3"
S4_PHASE = "cm3-s4"
S1_PERMISSION = "CM3S1_R2_65536_0SGD"
S2_PERMISSION = "CM3S2_R2_4M_512SGD"
S3_PERMISSION = "CM3S3_5M_2560SGD"
S4_PERMISSION = "CM3S4_7M_3840SGD"
FAILED_S2_SLOT_SHA = "4f2a584c5d28afb3600244cc83f55147907c436b47e76109dcea11d8a3c272f4"
FAILED_S2_ARCHIVE_SHA = "e474b571446a2119950fa881ad252e13c9927eaa989cb50f251061636c67c28c"
S2_R2_ARCHIVE_SHA = "a02a9097cac5e26f2af2616d2184507f20f03b6614f748473fe91968e915c749"
S3_ARCHIVE_SHA = "ae874bfac5a8b5e2f9a5574c849df975b46e30ecfa7ef3bb0c63ce53eaa32080"

ACTOR_OBS_DIM = 117
CRITIC_PRIV_DIM = 8
CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_PRIV_DIM
ACTION_DIM = 29
HIDDEN_DIMS = (128, 64)

# Per-group residual angle bounds (rad): 12 legs, 3 waist, 14 arms
RES_CAP_RAD = np.array([0.12] * 12 + [0.15] * 3 + [0.35] * 14, dtype=np.float32)
INIT_LOG_STD = np.log(np.array([0.15] * 12 + [0.20] * 3 + [0.30] * 14, dtype=np.float32))
LOG_STD_MIN = float(math.log(0.05))
LOG_STD_MAX = float(math.log(0.50))

# Mode IDs for balanced 4-mode MJX training batches
MODE_CONTACT_ON = 0
MODE_CONTACT_OFF = 1
MODE_NO_OBJECT = 2
MODE_PERTURBED_ON = 3
MODE_NAMES = ("CONTACT_ON", "CONTACT_OFF", "NO_OBJECT", "PERTURBED_FIXTURE_ON")
MODE_FRACTIONS = (0.35, 0.30, 0.15, 0.20)
PERTURB_RANGE_M = 0.03
NO_OBJECT_OFFSET = np.array([10.0, 0.0, 0.0], dtype=np.float32)

# Solver settings (CM2-R11 proven CPU fix + MJX GPU convergence budget)
MJX_SOLVER_ITER = 10
MJX_SOLVER_LS_ITER = 10
CPU_EVAL_SOLVER_ITER = 50
CPU_EVAL_SOLVER_LS_ITER = 20

# Budgets & PPO hyperparameters
N_ENVS = 1024
S1_STEPS = 64
S1_CONTROLS = N_ENVS * S1_STEPS  # 65,536
S2_HORIZON = 128
S2_ROLLOUTS = 32
S2_TRANSITIONS = N_ENVS * S2_HORIZON * S2_ROLLOUTS  # 4,194,304
S2_EPOCHS = 4
S2_MINIBATCHES = 4
S2_MAX_ADAM = S2_ROLLOUTS * S2_EPOCHS * S2_MINIBATCHES  # 512

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.20
VALUE_COEF = 0.25
ENTROPY_COEF = 0.003
MAX_GRAD_NORM = 1.0
LR_INIT = 5e-4
LR_FINAL = 1e-4
SOFT_KL = 0.05
HARD_KL = 0.15

S1_DEADLINE = 900
S2_DEADLINE = 1800
GPU_CAP = n.GPU_CAP
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = n.FREE_RESERVE

# CM3-S3 architectural & optimization fixes (fixing all 6 S2 root causes)
S3_CMD_DIM = 17  # c_bar_t(2) + mode_intent(1) + p_tgt(3) + p_h2t(3) + cue(3) + drift(3) + clock(2)
S3_ACTOR_OBS_DIM = 103 + S3_CMD_DIM  # 120
S3_CRITIC_OBS_DIM = S3_ACTOR_OBS_DIM + CRITIC_PRIV_DIM  # 128
S3_RES_CAP_RAD = np.array([0.15] * 12 + [0.18] * 3 + [0.40] * 14, dtype=np.float32)
S3_INIT_LOG_STD = np.log(np.array([0.15] * 12 + [0.20] * 3 + [0.35] * 14, dtype=np.float32))
S3_LOG_STD_MIN = float(math.log(0.05))
S3_LOG_STD_MAX = float(math.log(0.60))
S3_MODE_FRACTIONS = (0.35, 0.25, 0.15, 0.25)
S3_PERTURB_X_RANGE = (-0.045, 0.025)
S3_PERTURB_YZ_RANGE = (-0.025, 0.025)
S3_MJX_SOLVER_ITER = 8
S3_MJX_SOLVER_LS_ITER = 8
S3_ROLLOUTS = 40
S3_TRANSITIONS = N_ENVS * S2_HORIZON * S3_ROLLOUTS  # 5,242,880
S3_EPOCHS = 4
S3_MINIBATCHES = 16
S3_MAX_ADAM = S3_ROLLOUTS * S3_EPOCHS * S3_MINIBATCHES  # 2,560
S3_REWARD_SCALE = 0.02
S3_VALUE_COEF = 0.50
S3_ENTROPY_COEF = 0.002
S3_ACTOR_GRAD_NORM = 0.5
S3_CRITIC_GRAD_NORM = 1.0
S3_LR_ACTOR_INIT = 8e-4
S3_LR_ACTOR_MIN = 1.5e-4
S3_LR_ACTOR_MAX = 2.0e-3
S3_LR_CRITIC = 3e-3
S3_TARGET_KL_LO = 0.008
S3_TARGET_KL_HI = 0.025
S3_SOFT_KL = 0.06
S3_HARD_KL = 0.20
S3_DEADLINE = 3600

S3_CPU_EVAL_MODES = (
    ("CM3_STANCE", "NO_OBJECT", False, False, (0.0, 0.0, 0.0)),
    ("CM3_REACH_NO_OBJECT", "NO_OBJECT", True, True, (0.0, 0.0, 0.0)),
    ("CM3_CONTACT_OFF", "CONTACT_OFF", False, True, (0.0, 0.0, 0.0)),
    ("CM3_CONTACT_ON", "CONTACT_ON", True, True, (0.0, 0.0, 0.0)),
    ("CM3_WRONG_PART", "WRONG_PART", True, True, (0.0, 0.0, 0.0)),
    ("CM3_OOD_PERTURB_PLUS", "CONTACT_ON", True, True, (0.02, -0.01, 0.01)),
    ("CM3_OOD_PERTURB_MINUS", "CONTACT_ON", True, True, (-0.02, 0.01, -0.01)),
)
# tuple format: (mode_name, eval_kind, mode_intent, active_schedule, fixture_offset_xyz)

# CM3-S4 fixes for S3's 21.4 mm standoff wall:
# (1) Fall-only hard_fail (no lethal episode death on contact force spikes during stochastic PPO);
# (2) Causal EMA residual filter (beta=0.40) + gentle exploration std (left arm 0.18, min 0.02) + entropy 5e-4;
# (3) Non-penetrating PERTURBED_ON X in [-2.8, +2.5] cm (gap_0 >= 9.6 mm) + ON-only approach alpha in 18D cmd_skip;
# (4) Continuous 0->1.5->5.5 N contact bridge + 4-ctrl release grace + 60 rollouts (7.86M, 3,840 Adam) + factorized logs.
S4_CMD_DIM = 18  # c_bar_t(2) + mode_intent(1) + on_approach_alpha(1) + p_tgt(3) + p_h2t(3) + cue(3) + drift(3) + clock(2)
S4_ACTOR_OBS_DIM = 103 + S4_CMD_DIM  # 121
S4_CRITIC_OBS_DIM = S4_ACTOR_OBS_DIM + CRITIC_PRIV_DIM  # 129
S4_RES_CAP_RAD = np.array([0.15] * 12 + [0.18] * 3 + [0.40] * 7 + [0.25] * 7, dtype=np.float32)
S4_RES_EMA_BETA = 0.40
S4_INIT_LOG_STD = np.log(np.array([0.10] * 12 + [0.12] * 3 + [0.18] * 7 + [0.12] * 7, dtype=np.float32))
S4_LOG_STD_MIN = float(math.log(0.02))
S4_LOG_STD_MAX = float(math.log(0.40))
S4_MODE_FRACTIONS = (0.35, 0.25, 0.15, 0.25)
S4_PERTURB_X_RANGE = (-0.028, 0.025)
S4_PERTURB_YZ_RANGE = (-0.025, 0.025)
S4_MJX_SOLVER_ITER = 8
S4_MJX_SOLVER_LS_ITER = 8
S4_ROLLOUTS = 60
S4_TRANSITIONS = N_ENVS * S2_HORIZON * S4_ROLLOUTS  # 7,864,320
S4_EPOCHS = 4
S4_MINIBATCHES = 16
S4_MAX_ADAM = S4_ROLLOUTS * S4_EPOCHS * S4_MINIBATCHES  # 3,840
S4_REWARD_SCALE = 0.02
S4_VALUE_COEF = 0.50
S4_ENTROPY_COEF = 0.0005
S4_ACTOR_GRAD_NORM = 0.5
S4_CRITIC_GRAD_NORM = 1.0
S4_LR_ACTOR_INIT = 8e-4
S4_LR_ACTOR_MIN = 1.5e-4
S4_LR_ACTOR_MAX = 2.0e-3
S4_LR_CRITIC = 3e-3
S4_TARGET_KL_LO = 0.008
S4_TARGET_KL_HI = 0.025
S4_SOFT_KL = 0.06
S4_HARD_KL = 0.20
S4_DEADLINE = 4500

# Independent CPU MuJoCo evaluation schedule (5 matched CM2 modes + 2 OOD +/-2 cm perturbations)
CPU_EVAL_MODES = (
    ("CM3_STANCE", "NO_OBJECT", (0.0, 0.0, 0.0), False, (0.0, 0.0, 0.0)),
    ("CM3_REACH_NO_OBJECT", "NO_OBJECT", (0.0, 0.0, 0.0), True, (0.0, 0.0, 0.0)),
    ("CM3_CONTACT_OFF", "CONTACT_OFF", (0.0, 0.0, 0.0), True, (0.0, 0.0, 0.0)),
    ("CM3_CONTACT_ON", "CONTACT_ON", (1.0, 0.0, 0.0), True, (0.0, 0.0, 0.0)),
    ("CM3_WRONG_PART", "WRONG_PART", (1.0, 0.0, 0.0), True, (0.0, 0.0, 0.0)),
    ("CM3_OOD_PERTURB_PLUS", "CONTACT_ON", (1.0, 0.0, 0.0), True, (0.02, -0.01, 0.01)),
    ("CM3_OOD_PERTURB_MINUS", "CONTACT_ON", (1.0, 0.0, 0.0), True, (-0.02, 0.01, -0.01)),
)
# tuple format: (mode_name, cm2_eval_kind, c_bar_2d_plus_unused, active_schedule, fixture_offset_xyz)

CM2_R11_ARCHIVE_SHA = "ef3a1c5b1acde1e916dc5b627e41ccc4519759314591ec141faf20277a1c3f01"


def need(ok, label):
    if not ok:
        raise RuntimeError("CM3_" + label)


def s1_contract():
    return dict(
        schema="IARL_CM3_CONTACTMIMIC_MJX_PREFLIGHT_S1",
        execution_revision="mocap_quat_identity_fix",
        supersedes_failed_s2_slot_sha256=FAILED_S2_SLOT_SHA,
        failed_s2_archive_sha256=FAILED_S2_ARCHIVE_SHA,
        parent_cm2_r11_sha256=n.phase_sha("cm2-r11"),
        cm2_r11_archive_sha256=CM2_R11_ARCHIVE_SHA,
        lp1_pin=dict(n.CM_LP1_PIN),
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 6) for x in RES_CAP_RAD],
        modes=list(MODE_NAMES),
        mode_fractions=list(MODE_FRACTIONS),
        perturb_range_m=PERTURB_RANGE_M,
        mjx_solver_iterations=MJX_SOLVER_ITER,
        mjx_solver_ls_iterations=MJX_SOLVER_LS_ITER,
        cpu_eval_solver_iterations=CPU_EVAL_SOLVER_ITER,
        cpu_eval_solver_ls_iterations=CPU_EVAL_SOLVER_LS_ITER,
        n_envs=N_ENVS,
        steps=S1_STEPS,
        controls_cap=S1_CONTROLS,
        optimizer_updates=0,
        training_transitions=0,
        guard=dict(n.GUARDS["cm2"]),
        runtime_authorized=False,
    )


def s1_contract_sha():
    return h.sha(h.canonical(s1_contract()))


def s2_contract():
    return dict(
        s1_contract(),
        schema="IARL_CM3_CONTACTMIMIC_PPO_PILOT_S2",
        parent_s1_sha256=s1_contract_sha(),
        horizon=S2_HORIZON,
        rollouts=S2_ROLLOUTS,
        training_transitions_cap=S2_TRANSITIONS,
        ppo_epochs=S2_EPOCHS,
        ppo_minibatches=S2_MINIBATCHES,
        optimizer_updates_cap=S2_MAX_ADAM,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_eps=CLIP_EPS,
        value_coef=VALUE_COEF,
        entropy_coef=ENTROPY_COEF,
        max_grad_norm=MAX_GRAD_NORM,
        lr_init=LR_INIT,
        lr_final=LR_FINAL,
        soft_kl=SOFT_KL,
        hard_kl=HARD_KL,
        cpu_eval_modes=[m[0] for m in CPU_EVAL_MODES],
        cpu_eval_controls_per_ckpt=len(CPU_EVAL_MODES) * S2_HORIZON,
        runtime_authorized=False,
    )


def s2_contract_sha():
    return h.sha(h.canonical(s2_contract()))


def s3_contract():
    return dict(
        schema="IARL_CM3_CONTACTMIMIC_PPO_PILOT_S3",
        parent_s2_sha256=s2_contract_sha(),
        s2_r2_archive_sha256=S2_R2_ARCHIVE_SHA,
        parent_cm2_r11_sha256=n.phase_sha("cm2-r11"),
        cm2_r11_archive_sha256=CM2_R11_ARCHIVE_SHA,
        lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm3_s3_cmd_skip",
        actor_obs_dim=S3_ACTOR_OBS_DIM,
        critic_obs_dim=S3_CRITIC_OBS_DIM,
        cmd_skip_dim=S3_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 6) for x in S3_RES_CAP_RAD],
        modes=list(MODE_NAMES),
        mode_fractions=list(S3_MODE_FRACTIONS),
        perturb_x_range_m=list(S3_PERTURB_X_RANGE),
        perturb_yz_range_m=list(S3_PERTURB_YZ_RANGE),
        mjx_solver_iterations=S3_MJX_SOLVER_ITER,
        mjx_solver_ls_iterations=S3_MJX_SOLVER_LS_ITER,
        cpu_eval_solver_iterations=CPU_EVAL_SOLVER_ITER,
        cpu_eval_solver_ls_iterations=CPU_EVAL_SOLVER_LS_ITER,
        n_envs=N_ENVS,
        horizon=S2_HORIZON,
        rollouts=S3_ROLLOUTS,
        training_transitions_cap=S3_TRANSITIONS,
        ppo_epochs=S3_EPOCHS,
        ppo_minibatches=S3_MINIBATCHES,
        optimizer_updates_cap=S3_MAX_ADAM,
        reward_scale=S3_REWARD_SCALE,
        separate_actor_critic_opt=True,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_eps=CLIP_EPS,
        value_coef=S3_VALUE_COEF,
        entropy_coef=S3_ENTROPY_COEF,
        actor_max_grad_norm=S3_ACTOR_GRAD_NORM,
        critic_max_grad_norm=S3_CRITIC_GRAD_NORM,
        lr_actor_bounds=[S3_LR_ACTOR_MIN, S3_LR_ACTOR_INIT, S3_LR_ACTOR_MAX],
        lr_critic=S3_LR_CRITIC,
        target_kl_band=[S3_TARGET_KL_LO, S3_TARGET_KL_HI],
        soft_kl=S3_SOFT_KL,
        hard_kl=S3_HARD_KL,
        cpu_eval_modes=[m[0] for m in S3_CPU_EVAL_MODES],
        cpu_eval_controls_per_ckpt=len(S3_CPU_EVAL_MODES) * S2_HORIZON,
        guard=dict(n.GUARDS["cm2"]),
        runtime_authorized=False,
    )


def s3_contract_sha():
    return h.sha(h.canonical(s3_contract()))


def s4_contract():
    return dict(
        schema="IARL_CM3_CONTACTMIMIC_PPO_PILOT_S4",
        parent_s3_sha256=s3_contract_sha(),
        s3_archive_sha256=S3_ARCHIVE_SHA,
        parent_cm2_r11_sha256=n.phase_sha("cm2-r11"),
        cm2_r11_archive_sha256=CM2_R11_ARCHIVE_SHA,
        lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm3_s4_cmd_skip",
        actor_obs_dim=S4_ACTOR_OBS_DIM,
        critic_obs_dim=S4_CRITIC_OBS_DIM,
        cmd_skip_dim=S4_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 6) for x in S4_RES_CAP_RAD],
        res_ema_beta=S4_RES_EMA_BETA,
        fall_only_training_termination=True,
        modes=list(MODE_NAMES),
        mode_fractions=list(S4_MODE_FRACTIONS),
        perturb_x_range_m=list(S4_PERTURB_X_RANGE),
        perturb_yz_range_m=list(S4_PERTURB_YZ_RANGE),
        mjx_solver_iterations=S4_MJX_SOLVER_ITER,
        mjx_solver_ls_iterations=S4_MJX_SOLVER_LS_ITER,
        cpu_eval_solver_iterations=CPU_EVAL_SOLVER_ITER,
        cpu_eval_solver_ls_iterations=CPU_EVAL_SOLVER_LS_ITER,
        n_envs=N_ENVS,
        horizon=S2_HORIZON,
        rollouts=S4_ROLLOUTS,
        training_transitions_cap=S4_TRANSITIONS,
        ppo_epochs=S4_EPOCHS,
        ppo_minibatches=S4_MINIBATCHES,
        optimizer_updates_cap=S4_MAX_ADAM,
        reward_scale=S4_REWARD_SCALE,
        separate_actor_critic_opt=True,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_eps=CLIP_EPS,
        value_coef=S4_VALUE_COEF,
        entropy_coef=S4_ENTROPY_COEF,
        actor_max_grad_norm=S4_ACTOR_GRAD_NORM,
        critic_max_grad_norm=S4_CRITIC_GRAD_NORM,
        lr_actor_bounds=[S4_LR_ACTOR_MIN, S4_LR_ACTOR_INIT, S4_LR_ACTOR_MAX],
        lr_critic=S4_LR_CRITIC,
        target_kl_band=[S4_TARGET_KL_LO, S4_TARGET_KL_HI],
        soft_kl=S4_SOFT_KL,
        hard_kl=S4_HARD_KL,
        cpu_eval_modes=[m[0] for m in S3_CPU_EVAL_MODES],
        cpu_eval_controls_per_ckpt=len(S3_CPU_EVAL_MODES) * S2_HORIZON,
        guard=dict(n.GUARDS["cm2"]),
        runtime_authorized=False,
    )


def s4_contract_sha():
    return h.sha(h.canonical(s4_contract()))


def phase_sha(phase):
    if phase == S1_PHASE:
        return s1_contract_sha()
    if phase == S2_PHASE:
        return s2_contract_sha()
    if phase == S3_PHASE:
        return s3_contract_sha()
    if phase == S4_PHASE:
        return s4_contract_sha()
    raise RuntimeError("CM3_UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == S1_PHASE:
        return S1_PERMISSION
    if phase == S2_PHASE:
        return S2_PERMISSION
    if phase == S3_PHASE:
        return S3_PERMISSION
    if phase == S4_PHASE:
        return S4_PERMISSION
    raise RuntimeError("CM3_UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    n.source_admission(head)
    p = Path(__file__).resolve()
    need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", "HEAD:research/cmul/cm3.py"), "SOURCE_FILE_cm3.py")


# ---------------------------------------------------------------------------
# Pure-NumPy ContactMimic observation, residual actor, reward, and GAE kernels
# (shared reference semantics for host tests, CPU MuJoCo eval, and replay)
# ---------------------------------------------------------------------------

def schedule_cue(t, active=True):
    """Smooth ContactMimic reach-hold-release cue: (alpha_t, is_hold_t, is_active_t)."""
    if not active:
        return np.zeros(3, dtype=np.float32)
    t_f = float(t)
    if t_f < 16.0:
        a = 0.0
    elif t_f < 64.0:
        u = (t_f - 15.0) / 48.0
        a = u * u * (3.0 - 2.0 * u)
    elif t_f < 96.0:
        a = 1.0
    else:
        u = max(0.0, (127.0 - t_f) / 32.0)
        a = u * u * (3.0 - 2.0 * u)
    is_hold = 1.0 if 64.0 <= t_f < 96.0 else 0.0
    is_act = 1.0 if 16.0 <= t_f < 96.0 else 0.0
    return np.array([a, is_hold, is_act], dtype=np.float32)


def build_actor_obs_np(
    obs_103,
    lp1_mean,
    lp1_std,
    c_bar_2,
    pelvis_pos,
    imu_matrix,
    hand_pos,
    target_pos,
    cue_3,
    qpos_root_xy,
    yaw,
    ref_xy,
    ref_yaw,
    *,
    mask_target=False,
):
    """Build 117D normalized proprioception-only ContactMimic actor observation.

    No privileged contact forces enter the actor. Normalized obs_103 uses LP1's
    frozen statistics; the 14D ContactMimic tail is naturally O(1).
    """
    obs_103 = np.asarray(obs_103, dtype=np.float32)
    need(obs_103.shape == (103,) and np.isfinite(obs_103).all(), "OBS103_SHAPE")
    norm_103 = (obs_103 - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    R = np.asarray(imu_matrix, dtype=np.float64).reshape(3, 3)
    c_bar = np.asarray(c_bar_2, dtype=np.float32).reshape(2)
    cue = np.asarray(cue_3, dtype=np.float32).reshape(3)
    if mask_target:
        p_tgt_loc = np.zeros(3, dtype=np.float32)
        p_h2t_loc = np.zeros(3, dtype=np.float32)
    else:
        p_tgt_loc = (R.T @ (np.asarray(target_pos, float) - np.asarray(pelvis_pos, float)) / 0.5).astype(np.float32)
        p_h2t_loc = (R.T @ (np.asarray(target_pos, float) - np.asarray(hand_pos, float)) / 0.3).astype(np.float32)
    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    out = np.concatenate([norm_103, c_bar, p_tgt_loc, p_h2t_loc, cue, drift]).astype(np.float32)
    need(out.shape == (ACTOR_OBS_DIM,) and np.isfinite(out).all(), "ACTOR_OBS_117")
    return out


def build_critic_obs_np(actor_obs_117, pair_a, pair_b, unwanted, self_f, gap_a, gap_b, foot_l, foot_r):
    """Build privileged critic observation (125D for S1/S2 or 128D for S3, training only)."""
    priv = np.array(
        [pair_a / 10.0, pair_b / 10.0, unwanted / 10.0, self_f / 10.0,
         np.clip(gap_a / 0.1, -1.0, 5.0), np.clip(gap_b / 0.1, -1.0, 5.0),
         foot_l / 300.0, foot_r / 300.0],
        dtype=np.float32,
    )
    a_obs = np.asarray(actor_obs_117, dtype=np.float32)
    out = np.concatenate([a_obs, priv]).astype(np.float32)
    need(out.shape in ((CRITIC_OBS_DIM,), (S3_CRITIC_OBS_DIM,), (S4_CRITIC_OBS_DIM,)) and np.isfinite(out).all(), "CRITIC_OBS_SHAPE")
    return out


def build_s3_actor_obs_np(
    obs_103,
    lp1_mean,
    lp1_std,
    mode_intent,
    step_t,
    pelvis_pos,
    imu_matrix,
    hand_pos,
    target_pos,
    cue_3,
    qpos_root_xy,
    yaw,
    ref_xy,
    ref_yaw,
    *,
    mask_target=False,
):
    """Build 120D CM3-S3 proprioception + time-varying ContactMimic c_bar_t observation.

    c_bar_t = [1, 0] ONLY during [64, 96) hold when mode_intent=True (0 otherwise).
    No privileged contact forces enter the actor.
    """
    obs_103 = np.asarray(obs_103, dtype=np.float32)
    need(obs_103.shape == (103,) and np.isfinite(obs_103).all(), "S3_OBS103_SHAPE")
    norm_103 = (obs_103 - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    in_hold = 64 <= int(step_t) < 96
    c_bar_a = 1.0 if (bool(mode_intent) and in_hold) else 0.0
    c_bar = np.array([c_bar_a, 0.0], dtype=np.float32)
    intent = np.array([1.0 if bool(mode_intent) else 0.0], dtype=np.float32)
    R = np.asarray(imu_matrix, dtype=np.float64).reshape(3, 3)
    cue = np.asarray(cue_3, dtype=np.float32).reshape(3)
    if mask_target:
        p_tgt_loc = np.zeros(3, dtype=np.float32)
        p_h2t_loc = np.zeros(3, dtype=np.float32)
    else:
        p_tgt_loc = (R.T @ (np.asarray(target_pos, float) - np.asarray(pelvis_pos, float)) / 0.5).astype(np.float32)
        p_h2t_loc = (R.T @ (np.asarray(target_pos, float) - np.asarray(hand_pos, float)) / 0.3).astype(np.float32)
    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(float(step_t) / float(S2_HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)
    out = np.concatenate([norm_103, c_bar, intent, p_tgt_loc, p_h2t_loc, cue, drift, clock]).astype(np.float32)
    need(out.shape == (S3_ACTOR_OBS_DIM,) and np.isfinite(out).all(), "S3_ACTOR_OBS_120")
    return out


def init_s3_params_np(seed=26021803):
    """Initialize CM3-S3 command-skip actor (zero-init head) + 128D critic."""
    rng = np.random.default_rng(seed)

    def _w(din, dout, zero=False):
        return np.zeros((din, dout), dtype=np.float32) if zero else (
            rng.standard_normal((din, dout)).astype(np.float32) / math.sqrt(din)
        )

    def _b(dout):
        return np.zeros((dout,), dtype=np.float32)

    policy_layers = {
        "0": dict(w=_w(S3_ACTOR_OBS_DIM, HIDDEN_DIMS[0]), b=_b(HIDDEN_DIMS[0])),
        "1": dict(w=_w(HIDDEN_DIMS[0] + S3_CMD_DIM, HIDDEN_DIMS[1]), b=_b(HIDDEN_DIMS[1])),
        "2": dict(w=_w(HIDDEN_DIMS[1] + S3_CMD_DIM, ACTION_DIM, zero=True), b=_b(ACTION_DIM)),
    }
    value_layers = {
        "0": dict(w=_w(S3_CRITIC_OBS_DIM, HIDDEN_DIMS[0]), b=_b(HIDDEN_DIMS[0])),
        "1": dict(w=_w(HIDDEN_DIMS[0], HIDDEN_DIMS[1]), b=_b(HIDDEN_DIMS[1])),
        "2": dict(w=_w(HIDDEN_DIMS[1], 1, zero=True), b=_b(1)),
    }
    return dict(
        policy=dict(layers=policy_layers, log_std=S3_INIT_LOG_STD.copy()),
        value=value_layers,
    )


def cm3_s3_actor_np(policy_params, actor_obs_120):
    """Pure-NumPy command-skip forward matching JAX S3 actor bit-for-bit."""
    x = np.asarray(actor_obs_120, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"])
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
    mu = np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), S3_LOG_STD_MIN, S3_LOG_STD_MAX)
    return mu.astype(np.float32), ls.astype(np.float32)


def cm3_s3_step_reward_np(
    mode_id,
    step_t,
    gap_a,
    f_a_mean,
    f_a_max,
    n_a_ge1,
    dwell_cur,
    f_b_max,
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
    """Pure-NumPy reference of CM3-S3 dense ContactMimic reward (matches JAX S3 exactly)."""
    is_on = mode_id in (MODE_CONTACT_ON, MODE_PERTURBED_ON)
    is_off = mode_id == MODE_CONTACT_OFF
    in_app = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    all_ge1 = 1.0 if n_a_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_a_ge1 > 0 else 0.0

    r_contact = 0.0
    if is_on:
        if in_app:
            g_ref = 0.040 - 0.037 * float(np.clip((step_t - 16.0) / 47.0, 0.0, 1.0))
            r_contact += 2.0 * (1.0 - float(np.clip(max(0.0, gap_a) / 0.12, 0.0, 1.0)))
            r_contact += 2.0 * math.exp(-abs(gap_a - g_ref) / 0.025)
            r_contact -= 1.5 * max(0.0, f_a_max - 12.0) / 8.0
        elif in_hold:
            r_contact += 2.5 * (1.0 - float(np.clip(max(0.0, gap_a) / 0.12, 0.0, 1.0)))
            r_contact += 2.5 * math.exp(-max(0.0, gap_a) / 0.015)
            r_contact += 3.0 * (float(n_a_ge1) / 10.0)
            r_contact += 3.0 * all_ge1
            r_contact += 2.0 * math.exp(-((f_a_mean - 5.5) / 3.0) ** 2) * any_ge1
            r_contact += 0.20 * float(min(int(dwell_cur), 15)) * all_ge1
            r_contact -= 2.5 * max(0.0, total_part_max - 13.0) / 7.0
        else:
            r_contact += 1.0 * float(np.clip(gap_a / 0.020, 0.0, 1.0))
            r_contact -= 2.0 * (1.0 if f_a_max >= 0.5 else 0.0)
    elif is_off:
        r_contact += 1.5 * float(np.clip(gap_a / 0.025, 0.0, 1.0))
        r_contact -= 3.0 * (1.0 if f_a_max >= 0.2 else 0.0)
        r_contact -= 5.0 * (1.0 if f_a_max >= 1.0 else 0.0)
    else:
        r_contact += 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025))
        r_contact -= 0.2 * float(np.mean(np.square(delta_q)))

    r_stab = (
        1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 0.04 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.005 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if f_b_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 12.0 * (1.0 if total_part_max > 20.0 else 0.0)
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
    )
    return float(r_contact + r_stab + r_safe)


def s4_approach_alpha(step_t, mode_intent):
    """ON-only smooth approach envelope: 0 in OFF/t<16, 0->1 over [16,56), 1 in [56,96), 1->0 over [96,128)."""
    if not bool(mode_intent):
        return 0.0
    t_f = float(step_t)
    if t_f < 16.0:
        return 0.0
    if t_f < 56.0:
        u = float(np.clip((t_f - 15.0) / 40.0, 0.0, 1.0))
        return u * u * (3.0 - 2.0 * u)
    if t_f < 96.0:
        return 1.0
    u = float(np.clip((127.0 - t_f) / 32.0, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def build_s4_actor_obs_np(
    obs_103,
    lp1_mean,
    lp1_std,
    mode_intent,
    step_t,
    pelvis_pos,
    imu_matrix,
    hand_pos,
    target_pos,
    cue_3,
    qpos_root_xy,
    yaw,
    ref_xy,
    ref_yaw,
    *,
    mask_target=False,
):
    """Build 121D CM3-S4 actor observation (103D LP1 + 18D cmd with ON-only approach alpha)."""
    obs_103 = np.asarray(obs_103, dtype=np.float32)
    need(obs_103.shape == (103,) and np.isfinite(obs_103).all(), "S4_OBS103_SHAPE")
    norm_103 = (obs_103 - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    in_hold = 64 <= int(step_t) < 96
    c_bar_a = 1.0 if (bool(mode_intent) and in_hold) else 0.0
    c_bar = np.array([c_bar_a, 0.0], dtype=np.float32)
    intent = np.array([1.0 if bool(mode_intent) else 0.0], dtype=np.float32)
    on_app = np.array([s4_approach_alpha(step_t, mode_intent)], dtype=np.float32)
    R = np.asarray(imu_matrix, dtype=np.float64).reshape(3, 3)
    cue = np.asarray(cue_3, dtype=np.float32).reshape(3)
    if mask_target:
        p_tgt_loc = np.zeros(3, dtype=np.float32)
        p_h2t_loc = np.zeros(3, dtype=np.float32)
    else:
        p_tgt_loc = (R.T @ (np.asarray(target_pos, float) - np.asarray(pelvis_pos, float)) / 0.5).astype(np.float32)
        p_h2t_loc = (R.T @ (np.asarray(target_pos, float) - np.asarray(hand_pos, float)) / 0.3).astype(np.float32)
    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(float(step_t) / float(S2_HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)
    out = np.concatenate([norm_103, c_bar, intent, on_app, p_tgt_loc, p_h2t_loc, cue, drift, clock]).astype(np.float32)
    need(out.shape == (S4_ACTOR_OBS_DIM,) and np.isfinite(out).all(), "S4_ACTOR_OBS_121")
    return out


def init_s4_params_np(seed=26021804):
    """Initialize CM3-S4 18D command-skip actor (zero-init head) + 129D critic."""
    rng = np.random.default_rng(seed)

    def _w(din, dout, zero=False):
        return np.zeros((din, dout), dtype=np.float32) if zero else (
            rng.standard_normal((din, dout)).astype(np.float32) / math.sqrt(din)
        )

    def _b(dout):
        return np.zeros((dout,), dtype=np.float32)

    policy_layers = {
        "0": dict(w=_w(S4_ACTOR_OBS_DIM, HIDDEN_DIMS[0]), b=_b(HIDDEN_DIMS[0])),
        "1": dict(w=_w(HIDDEN_DIMS[0] + S4_CMD_DIM, HIDDEN_DIMS[1]), b=_b(HIDDEN_DIMS[1])),
        "2": dict(w=_w(HIDDEN_DIMS[1] + S4_CMD_DIM, ACTION_DIM, zero=True), b=_b(ACTION_DIM)),
    }
    value_layers = {
        "0": dict(w=_w(S4_CRITIC_OBS_DIM, HIDDEN_DIMS[0]), b=_b(HIDDEN_DIMS[0])),
        "1": dict(w=_w(HIDDEN_DIMS[0], HIDDEN_DIMS[1]), b=_b(HIDDEN_DIMS[1])),
        "2": dict(w=_w(HIDDEN_DIMS[1], 1, zero=True), b=_b(1)),
    }
    return dict(
        policy=dict(layers=policy_layers, log_std=S4_INIT_LOG_STD.copy()),
        value=value_layers,
    )


def cm3_s4_actor_np(policy_params, actor_obs_121):
    """Pure-NumPy 18D command-skip forward matching JAX S4 actor bit-for-bit."""
    x = np.asarray(actor_obs_121, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"])
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
    mu = np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), S4_LOG_STD_MIN, S4_LOG_STD_MAX)
    return mu.astype(np.float32), ls.astype(np.float32)


def cm3_s4_step_reward_np(
    mode_id,
    step_t,
    gap_a,
    f_a_mean,
    f_a_max,
    n_a_ge1,
    dwell_cur,
    f_b_max,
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
    """Pure-NumPy reference of CM3-S4 smooth ContactMimic reward (matches JAX S4 exactly)."""
    is_on = mode_id in (MODE_CONTACT_ON, MODE_PERTURBED_ON)
    is_off = mode_id == MODE_CONTACT_OFF
    in_app = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    all_ge1 = 1.0 if n_a_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_a_ge1 > 0 else 0.0

    r_contact = 0.0
    if is_on:
        if in_app:
            g_ref = 0.035 - 0.032 * float(np.clip((step_t - 16.0) / 38.0, 0.0, 1.0))
            r_contact += 2.0 * (1.0 - float(np.clip(max(0.0, gap_a) / 0.12, 0.0, 1.0)))
            r_contact += 2.0 * math.exp(-abs(gap_a - g_ref) / 0.025)
            r_contact -= 2.0 * max(0.0, f_a_max - 10.0) / 10.0
        elif in_hold:
            r_contact += 2.5 * (1.0 - float(np.clip(max(0.0, gap_a) / 0.12, 0.0, 1.0)))
            r_contact += 2.5 * math.exp(-max(0.0, gap_a) / 0.015)
            r_contact += 1.0 * float(np.clip(f_a_mean / 1.5, 0.0, 1.0))
            r_contact += 3.0 * (float(n_a_ge1) / 10.0)
            r_contact += 3.0 * all_ge1
            r_contact += 2.0 * math.exp(-((f_a_mean - 5.5) / 3.0) ** 2) * any_ge1
            r_contact += 0.25 * float(min(int(dwell_cur), 16)) * all_ge1
            r_contact -= 2.5 * max(0.0, total_part_max - 14.0) / 6.0
        else:
            pen_idle = (step_t < 16) or (step_t >= 100)
            r_contact += 1.0 * float(np.clip(gap_a / 0.020, 0.0, 1.0))
            r_contact -= 2.0 * (1.0 if (pen_idle and f_a_max >= 0.5) else 0.0)
    elif is_off:
        r_contact += 1.5 * float(np.clip(gap_a / 0.025, 0.0, 1.0))
        r_contact -= 3.0 * (1.0 if f_a_max >= 0.2 else 0.0)
        r_contact -= 5.0 * (1.0 if f_a_max >= 1.0 else 0.0)
    else:
        r_contact += 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025))
        r_contact -= 0.2 * float(np.mean(np.square(delta_q)))

    r_stab = (
        1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 0.04 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.005 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if f_b_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 6.0 * (1.0 if total_part_max > 20.0 else 0.0)
        - 4.0 * float(np.clip((total_part_max - 20.0) / 20.0, 0.0, 2.0))
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
    )
    return float(r_contact + r_stab + r_safe)


def init_residual_params_np(seed=26021801):
    """Zero-initialized output head residual actor + critic in pure NumPy float32."""
    rng = np.random.default_rng(seed)

    def make_mlp(widths):
        layers = {}
        for i, (din, dout) in enumerate(zip(widths, widths[1:])):
            last = i == len(widths) - 2
            w = np.zeros((din, dout), dtype=np.float32) if last else (
                rng.standard_normal((din, dout)).astype(np.float32) / math.sqrt(din)
            )
            b = np.zeros((dout,), dtype=np.float32)
            layers[str(i)] = dict(w=w, b=b)
        return layers

    return dict(
        policy=dict(layers=make_mlp((ACTOR_OBS_DIM, *HIDDEN_DIMS, ACTION_DIM)), log_std=INIT_LOG_STD.copy()),
        value=make_mlp((CRITIC_OBS_DIM, *HIDDEN_DIMS, 1)),
    )


def mlp_forward_np(layers, x):
    z = np.asarray(x, dtype=np.float32)
    for i in range(len(layers)):
        ly = layers[str(i)]
        z = z @ ly["w"] + ly["b"]
        if i < len(layers) - 1:
            z = np.tanh(z)
    return z


def cm3_residual_actor_np(policy_params, actor_obs):
    mu = mlp_forward_np(policy_params["layers"], actor_obs)
    log_std = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), LOG_STD_MIN, LOG_STD_MAX)
    return mu.astype(np.float32), log_std.astype(np.float32)


def cm3_apply_action_np(base_raw_29, z_29, default_pose_29, jnt_limits_29x2, *, res_cap=None, prev_dq=None, ema_beta=1.0):
    """Combine frozen LP1 raw action with bounded 29D tanh residual (optional causal EMA smoothing)."""
    base_raw = np.asarray(base_raw_29, dtype=np.float32)
    z = np.asarray(z_29, dtype=np.float32)
    default = np.asarray(default_pose_29, dtype=np.float32)
    lim = np.asarray(jnt_limits_29x2, dtype=np.float64)
    cap = RES_CAP_RAD if res_cap is None else np.asarray(res_cap, dtype=np.float32)
    dq_raw = (cap * np.tanh(z)).astype(np.float64)
    if prev_dq is not None and float(ema_beta) < 1.0:
        b = float(ema_beta)
        delta_q = (1.0 - b) * np.asarray(prev_dq, dtype=np.float64) + b * dq_raw
    else:
        delta_q = dq_raw
    raw_target = (default + np.float32(0.5) * base_raw).astype(np.float64)
    target = np.clip(raw_target + delta_q, lim[:, 0], lim[:, 1])
    effective = ((target - default.astype(np.float64)) / 0.5).astype(np.float32)
    return target, effective, delta_q.astype(np.float32)


def cm3_step_reward_np(
    mode_id,
    step_t,
    gap_a,
    f_a_mean,
    f_a_max,
    n_a_ge1,
    f_b_max,
    unwanted_max,
    self_max,
    total_part_max,
    foot_sup_min,
    foot_slip_rmse,
    root_z_min,
    tilt_max_deg,
    dx_l,
    dy_l,
    dyaw,
    delta_q,
    prev_delta_q,
):
    """Pure-NumPy reference of the ContactMimic whole-body step reward (matches JAX exactly)."""
    is_on = mode_id in (MODE_CONTACT_ON, MODE_PERTURBED_ON)
    is_off = mode_id == MODE_CONTACT_OFF
    in_approach = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    all_ge1 = 1.0 if n_a_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_a_ge1 > 0 else 0.0

    r_contact = 0.0
    if is_on:
        if in_approach:
            r_contact += 0.8 * math.exp(-max(0.0, gap_a - 0.005) / 0.04)
            r_contact -= 1.0 * max(0.0, f_a_max - 12.0) / 8.0
        elif in_hold:
            r_contact += 1.0 * math.exp(-max(0.0, gap_a) / 0.03)
            r_contact += 2.5 * (float(n_a_ge1) / 10.0)
            r_contact += 2.0 * all_ge1
            r_contact += 1.5 * math.exp(-((f_a_mean - 5.5) / 3.0) ** 2) * any_ge1
            r_contact -= 2.0 * max(0.0, total_part_max - 13.0) / 7.0
        else:
            r_contact += 0.5 * math.exp(-((gap_a - 0.03) / 0.02) ** 2)
            r_contact -= 1.5 * (1.0 if f_a_max >= 0.5 else 0.0)
    elif is_off:
        r_contact += 1.0 * float(np.clip(gap_a / 0.025, 0.0, 1.0))
        r_contact -= 6.0 * (1.0 if f_a_max >= 0.2 else 0.0)
        r_contact -= 10.0 * (1.0 if f_a_max >= 1.0 else 0.0)
        r_contact -= 0.2 * float(np.mean(np.square(delta_q)))
    else:
        r_contact += 1.0 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03))
        r_contact -= 0.5 * float(np.mean(np.square(delta_q)))

    r_stab = (
        0.5 * math.exp(-((tilt_max_deg / 12.0) ** 2))
        + 0.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03))
        + 0.25 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.3 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 0.08 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.02 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if f_b_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 10.0 * (1.0 if total_part_max > 20.0 else 0.0)
        - 10.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
    )
    return float(r_contact + r_stab + r_safe)


def mjx_pyramidal_contacts(xp, geom, address, dim, dist, margin, efc_force, part_a, part_b, hand, floor, left_foot, right_foot):
    """Vectorized pyramidal condim=1 and condim=3 normal-force decoder for MJX 3.2.7."""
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
    is_hand = (g0 == hand) | (g1 == hand)
    is_floor = (g0 == floor) | (g1 == floor)
    is_lf = (g0 == left_foot) | (g1 == left_foot)
    is_rf = (g0 == right_foot) | (g1 == right_foot)

    pair_a = xp.sum(xp.where(is_a & is_hand, f, 0.0))
    pair_b = xp.sum(xp.where(is_b & is_hand, f, 0.0))
    total_part = xp.sum(xp.where(is_part, f, 0.0))
    unwanted_part = xp.sum(xp.where(is_part & (~is_hand), f, 0.0))
    foot_l = xp.sum(xp.where(is_floor & is_lf, f, 0.0))
    foot_r = xp.sum(xp.where(is_floor & is_rf, f, 0.0))
    unwanted_floor = xp.sum(xp.where(is_floor & (~is_lf) & (~is_rf) & (~is_part), f, 0.0))
    self_f = xp.sum(xp.where((~is_part) & (~is_floor), f, 0.0))
    unwanted = unwanted_part + unwanted_floor
    foot_support = (foot_l >= 1.0).astype(xp.int32) + (foot_r >= 1.0).astype(xp.int32)
    return pair_a, pair_b, total_part, unwanted, self_f, foot_l, foot_r, foot_support, finite_ok


def compute_gae_np(rewards, values, bootstrap_value, terminated, truncated, gamma=GAMMA, lam=GAE_LAMBDA, *, finite_horizon=False):
    """Time-major (T, N) GAE with strict termination vs timeout truncation handling.

    When finite_horizon=True (CM3-S3 with explicit clock [t/128, 1-t/128]), episode
    horizon end (truncated=1) is a true terminal horizon boundary so V(s_128) is
    never extrapolated out-of-distribution, while mid-episode rollouts (done=0)
    still bootstrap cleanly from bootstrap_value.
    """
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros((N,), dtype=np.float32)
    for t in range(T - 1, -1, -1):
        next_val = bootstrap_value if t == T - 1 else values[t + 1]
        non_done = (1.0 - terminated[t]) * (1.0 - truncated[t])
        non_boot = non_done if finite_horizon else (1.0 - terminated[t])
        delta = rewards[t] + gamma * next_val * non_boot - values[t]
        last_gae = delta + gamma * lam * non_done * last_gae
        adv[t] = last_gae
    returns = adv + values
    return returns.astype(np.float32), adv.astype(np.float32)


def explained_variance_np(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    var_y = float(np.var(yt))
    if var_y < 1e-12:
        return 0.0
    return float(1.0 - np.var(yt - yp) / var_y)


def save_checkpoint_npz(path, policy_params, meta):
    """Save self-contained pure-NumPy CM3 residual policy checkpoint."""
    arrays = {
        "log_std": np.asarray(policy_params["log_std"], dtype=np.float32),
        "meta_json": np.array(json.dumps(meta, sort_keys=True), dtype=np.str_),
    }
    for i in range(len(policy_params["layers"])):
        ly = policy_params["layers"][str(i)]
        arrays[f"w_{i}"] = np.asarray(ly["w"], dtype=np.float32)
        arrays[f"b_{i}"] = np.asarray(ly["b"], dtype=np.float32)
    path = Path(path)
    with path.open("xb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    return dict(name=path.name, bytes=path.stat().st_size, sha256=n.raw_sha(path))


def load_checkpoint_npz(path):
    """Load and validate pure-NumPy CM3 residual policy checkpoint (S1/S2, S3, or S4 cmd_skip)."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        arch = meta.get("arch", "cm3_s2_mlp")
        if arch == "cm3_s4_cmd_skip":
            layer_shapes = (
                (S4_ACTOR_OBS_DIM, HIDDEN_DIMS[0]),
                (HIDDEN_DIMS[0] + S4_CMD_DIM, HIDDEN_DIMS[1]),
                (HIDDEN_DIMS[1] + S4_CMD_DIM, ACTION_DIM),
            )
        elif arch == "cm3_s3_cmd_skip":
            layer_shapes = (
                (S3_ACTOR_OBS_DIM, HIDDEN_DIMS[0]),
                (HIDDEN_DIMS[0] + S3_CMD_DIM, HIDDEN_DIMS[1]),
                (HIDDEN_DIMS[1] + S3_CMD_DIM, ACTION_DIM),
            )
        else:
            layer_shapes = (
                (ACTOR_OBS_DIM, HIDDEN_DIMS[0]),
                (HIDDEN_DIMS[0], HIDDEN_DIMS[1]),
                (HIDDEN_DIMS[1], ACTION_DIM),
            )
        layers = {}
        for i, (din, dout) in enumerate(layer_shapes):
            w = np.asarray(z[f"w_{i}"], dtype=np.float32)
            b = np.asarray(z[f"b_{i}"], dtype=np.float32)
            need(w.shape == (din, dout) and b.shape == (dout,) and np.isfinite(w).all() and np.isfinite(b).all(), f"CKPT_LAYER_{i}")
            layers[str(i)] = dict(w=w, b=b)
        log_std = np.asarray(z["log_std"], dtype=np.float32)
        need(log_std.shape == (ACTION_DIM,) and np.isfinite(log_std).all(), "CKPT_LOG_STD")
    return dict(layers=layers, log_std=log_std), meta


def make_mode_assignment(n_envs, *, fractions=None):
    """Deterministic balanced mode IDs matching MODE_FRACTIONS."""
    fracs = MODE_FRACTIONS if fractions is None else fractions
    counts = [int(round(f * n_envs)) for f in fracs]
    counts[-1] = n_envs - sum(counts[:-1])
    need(all(c > 0 for c in counts) and sum(counts) == n_envs, "MODE_COUNTS")
    arr = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])
    return arr


def cpu_eval_disposition(rows, *, pass_label="CM3_S2_CONTACT_PASS_REVIEW"):
    """Strict falsifier disposition on independent CPU MuJoCo iterations=50 evaluation."""
    by = {r["mode"]: r for r in rows}
    required = ("CM3_STANCE", "CM3_REACH_NO_OBJECT", "CM3_CONTACT_OFF", "CM3_CONTACT_ON", "CM3_WRONG_PART")
    if not all(m in by for m in required):
        return "HOLD_CM3_CONTACT_PPO"
    if not all(by[m]["survived"] for m in required):
        return "HOLD_CM3_CONTACT_PPO"
    on, wrong, off = by["CM3_CONTACT_ON"], by["CM3_WRONG_PART"], by["CM3_CONTACT_OFF"]
    ok = (
        on["contact_gate"]
        and not wrong["contact_gate"]
        and on["trace_sha256"] == wrong["trace_sha256"]
        and off["false_positive_controls"] == 0
        and off["pair_A_peak"] < 1.0
        and on["pair_B_peak"] < 1.0
        and on["max_fixture_force"] <= 20.0
    )
    return pass_label if ok else "HOLD_CM3_CONTACT_PPO"


# ---------------------------------------------------------------------------
# Independent CPU MuJoCo 3.2.7 evaluator (iterations=50, ls_iterations=20)
# ---------------------------------------------------------------------------

def cm3_compile_cpu_eval(args, plan, ep, *, presence=True, fixture_offset=(0.0, 0.0, 0.0)):
    """Compile CPU MuJoCo model with exact CM2-R11 solver=50/20 and optional OOD offset."""
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_MUJOCO_VERSION")
    m, c, mesh, variants = n.cm_inputs(args, plan)
    files = variants["object" if presence else "no_object"]
    robot = ET.fromstring(files["cm2_robot.xml"])
    for el in robot.findall(".//asset/mesh"):
        name = Path(el.get("file")).name
        need(name in mesh, "MESH_MAPPING")
        el.set("file", str(mesh[name]))
    if presence and any(abs(v) > 0.0 for v in fixture_offset):
        off = np.asarray(fixture_offset, float)
        moved = 0
        for g in robot.findall(".//geom"):
            if g.get("name") in ("cm2_part_A", "cm2_part_B"):
                pos = np.fromstring(g.get("pos"), sep=" ") + off
                g.set("pos", " ".join(repr(float(x)) for x in pos))
                moved += 1
        need(moved == 2, "CPU_OOD_FIXTURE_PARTS")
    for fn, blob in (("cm2_robot.xml", ET.tostring(robot, encoding="utf-8")), ("cm2_scene.xml", files["cm2_scene.xml"])):
        with (ep / fn).open("xb") as f:
            f.write(blob)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm2_scene.xml"))
    model.opt.iterations = CPU_EVAL_SOLVER_ITER
    model.opt.ls_iterations = CPU_EVAL_SOLVER_LS_ITER
    need(int(model.opt.iterations) == CPU_EVAL_SOLVER_ITER and int(model.opt.ls_iterations) == CPU_EVAL_SOLVER_LS_ITER, "CPU_SOLVER_OPT")
    gid = lambda nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
    floor = gid("floor")
    hands = {gid("left_hand_collision"): "left", gid("right_hand_collision"): "right"}
    feet = {gid("left_foot"), gid("right_foot")}
    parts = {gid("cm2_part_" + k): k for k in ("A", "B")} if presence else {}
    n.write_new(
        ep / "compiled.json",
        dict(
            mujoco=mujoco.__version__,
            nq=int(model.nq),
            nv=int(model.nv),
            nu=int(model.nu),
            solver_iterations=int(model.opt.iterations),
            solver_ls_iterations=int(model.opt.ls_iterations),
            presence=presence,
            fixture_offset=list(fixture_offset),
            compiled_limits=c,
        ),
    )
    return mujoco, model, parts, hands, feet, floor, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_cpu_eval_episode(args, plan, ep, lp1_material, cm3_policy, mode_spec, *, s3=False, s4=False):
    """Run one deterministic 128-control episode on CPU MuJoCo iter=50 with strict CM2 guards."""
    mode_name, eval_kind, cmd_spec, active_sched, fix_off = mode_spec
    presence = eval_kind != "NO_OBJECT"
    mj, model, parts, hands, feet, floor, lim, eff = cm3_compile_cpu_eval(
        args, plan, ep, presence=presence, fixture_offset=fix_off
    )
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    lp1_mean = lp1_material["norm"]["mean"]["state"]
    lp1_std = lp1_material["norm"]["std"]["state"]
    default = lp1_material["default"]
    hand_gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "left_hand_collision")
    imu_sid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "imu_in_pelvis")
    foot_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, x) for x in ("left_foot", "right_foot")]
    vel6 = np.zeros(6)
    center_a = np.asarray(plan["cm2"]["fixture"]["center_A_m"], float) + np.asarray(fix_off, float)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    n.episode_init(ep)
    reset_info = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), clock=0)
    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0
    end_reason = "HORIZON"
    c_bar_2 = None if (s3 or s4) else np.array([cmd_spec[0], cmd_spec[1]], dtype=np.float32)

    for k in range(S2_HORIZON):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, default, phase_vec, history, command=None)
        base_raw = lp1_material["act"](obs_103)
        cue = schedule_cue(k, active=active_sched)
        hand_pos = data.geom_xpos[hand_gid].copy()
        pelvis_pos = data.site_xpos[imu_sid].copy()
        yaw = n.cm_yaw(data.qpos[3:7])
        if s4:
            actor_obs = build_s4_actor_obs_np(
                obs_103, lp1_mean, lp1_std, bool(cmd_spec), k, pelvis_pos, sens["imu_matrix"],
                hand_pos, center_a, cue, data.qpos[:2], yaw, ref_xy, ref_yaw,
                mask_target=(mode_name == "CM3_STANCE"),
            )
            mu, _ = cm3_s4_actor_np(cm3_policy, actor_obs)
            target, effective, delta_q = cm3_apply_action_np(
                base_raw, mu, default, lim, res_cap=S4_RES_CAP_RAD, prev_dq=prev_dq, ema_beta=S4_RES_EMA_BETA
            )
        elif s3:
            actor_obs = build_s3_actor_obs_np(
                obs_103, lp1_mean, lp1_std, bool(cmd_spec), k, pelvis_pos, sens["imu_matrix"],
                hand_pos, center_a, cue, data.qpos[:2], yaw, ref_xy, ref_yaw,
                mask_target=(mode_name == "CM3_STANCE"),
            )
            mu, _ = cm3_s3_actor_np(cm3_policy, actor_obs)
            target, effective, delta_q = cm3_apply_action_np(base_raw, mu, default, lim, res_cap=S3_RES_CAP_RAD)
        else:
            actor_obs = build_actor_obs_np(
                obs_103, lp1_mean, lp1_std, c_bar_2, pelvis_pos, sens["imu_matrix"],
                hand_pos, center_a, cue, data.qpos[:2], yaw, ref_xy, ref_yaw,
                mask_target=(mode_name == "CM3_STANCE"),
            )
            mu, _ = cm3_residual_actor_np(cm3_policy, actor_obs)
            target, effective, delta_q = cm3_apply_action_np(base_raw, mu, default, lim)
        prev_dq = delta_q.copy()
        n.step_begin(ep, k, target)

        trace = []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            pairs, total_f, unwanted, support, self_f, records = n.cm_contacts(mj, model, data, parts, hands, feet, floor)
            tilt = n.tilt_deg(data.qpos[3:7])
            reason, jnt_ex, frc_ex = n.violation("cm2", float(data.qpos[2]), tilt, data.qpos[7:], lim, data.qfrc_actuator[6:35], eff)
            unst = 0 if support else unst + 1
            if total_f > 20.0:
                reason = reason or "CONTACT_FORCE_CAP"
            if unwanted > 1.0 or pairs["B"] > 1.0 or (eval_kind == "CONTACT_OFF" and pairs["A"] > 1.0) or self_f > 1.0:
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= n.GUARDS["cm2"]["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            fvel = []
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                fvel.append(float(np.linalg.norm(vel6[3:5])))
            trace.append(dict(
                qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), torque=data.qfrc_actuator[6:35].tolist(),
                time=float(data.time), pair_A=pairs["A"], pair_B=pairs["B"], total_part_force=total_f,
                unwanted=unwanted, self_force=self_f, foot_support=support, contact_records=records,
                foot_xy_speed=fvel, root_height=float(data.qpos[2]), root_tilt=tilt,
                joint_excess=jnt_ex, force_excess=frc_ex,
            ))
            if reason is not None:
                term = reason
                break

        hand_axis = data.geom_xmat[hand_gid].reshape(3, 3)[:, 2]
        nearest = data.geom_xpos[hand_gid] + hand_axis * float(np.clip(np.dot(center_a - data.geom_xpos[hand_gid], hand_axis), -0.025, 0.025))
        gap_a = float(np.linalg.norm(center_a - nearest) - 0.05 - plan["cm2"]["fixture"]["radius_m"])
        n.step_end(ep, k, dict(
            substeps=len(trace), terminal=term, trace=trace, gap_A_m=gap_a,
            delta_q_max_abs=float(np.max(np.abs(delta_q))),
        ))
        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    rows = n.episode_end(ep, end_reason, reset_info, dict(mode=mode_name, eval_kind=eval_kind, fixture_offset=list(fix_off)))
    return summarize_cpu_eval_episode(mode_name, eval_kind, rows, end_reason)


def summarize_cpu_eval_episode(mode_name, eval_kind, rows, end_reason):
    wanted = "A" if eval_kind == "CONTACT_ON" else ("B" if eval_kind == "WRONG_PART" else None)
    trace = [s for r in rows for s in r["trace"]]
    hold_flags = []
    hold_gaps = []
    fp = 0
    slip = []
    for k, r in enumerate(rows):
        in_hold = 64 <= k < 96
        if r["substeps"] == 10:
            if in_hold:
                hold_gaps.append(float(r["gap_A_m"]))
            la = all(s["pair_A"] >= 1.0 for s in r["trace"])
            lb = all(s["pair_B"] >= 1.0 for s in r["trace"])
            if in_hold:
                hold_flags.append(bool((wanted == "A" and la) or (wanted == "B" and lb)))
            if wanted is None and (la or lb):
                fp += 1
        for s in r["trace"]:
            if s["foot_support"]:
                slip.extend(s["foot_xy_speed"])
    dwell = n.longest(hold_flags)
    return dict(
        mode=mode_name,
        eval_kind=eval_kind,
        charged_controls=S2_HORIZON,
        actual_controls=len(rows),
        physics_substeps=sum(r["substeps"] for r in rows),
        reason=end_reason,
        survived=(end_reason == "HORIZON"),
        hold_dwell_controls=dwell,
        contact_gate=(end_reason == "HORIZON" and dwell >= 10 and wanted is not None),
        false_positive_controls=fp,
        hold_mean_gap_A_m=float(np.mean(hold_gaps)) if hold_gaps else None,
        min_gap_A_m=float(min(r["gap_A_m"] for r in rows)) if rows else None,
        pair_A_peak=float(max(s["pair_A"] for s in trace)) if trace else 0.0,
        pair_B_peak=float(max(s["pair_B"] for s in trace)) if trace else 0.0,
        max_fixture_force=float(max(s["total_part_force"] for s in trace)) if trace else 0.0,
        root_height_min=float(min(s["root_height"] for s in trace)) if trace else 0.0,
        root_tilt_max=float(max(s["root_tilt"] for s in trace)) if trace else 0.0,
        max_joint_excess=float(max(s["joint_excess"] for s in trace)) if trace else 0.0,
        max_force_excess=float(max(s["force_excess"] for s in trace)) if trace else 0.0,
        supported_foot_slip_rmse_m_s=math.sqrt(float(np.mean(np.square(slip)))) if slip else None,
        trace_sha256=h.sha(h.canonical(rows)),
    )


# ---------------------------------------------------------------------------
# Native GPU MJX Environment, Preflight (CM3-S1), and PPO Pilot (CM3-S2)
# ---------------------------------------------------------------------------

def _bootstrap_nvcc():
    if NVCC_PATH.is_file():
        sys.path.insert(0, str(NVCC_PATH.parent))
        from nvcc_compat import apply
        print("CM3_NVCC", apply(), flush=True)


def _load_lp1_raw(args):
    """Load pinned LP1 policy (.npz) using exact native_eval.cm_lp1_material schema."""
    mat = n.cm_lp1_material(args)
    p = args.lp1_policy.resolve(strict=True)
    with np.load(p, allow_pickle=False) as z:
        mean = np.asarray(z["mean_state"], dtype=np.float32)
        std = np.asarray(z["std_state"], dtype=np.float32)
        knames = [k for k in z.files if k.startswith("policy__hidden_") and k.endswith("__kernel")]
        n_layers = 1 + max(int(k.split("__")[1][7:]) for k in knames)
        layers = [
            (np.asarray(z[f"policy__hidden_{i}__kernel"], dtype=np.float32),
             np.asarray(z[f"policy__hidden_{i}__bias"], dtype=np.float32))
            for i in range(n_layers)
        ]
    return dict(
        norm=dict(mean=dict(state=mean), std=dict(state=std)),
        layers=layers,
        default=mat["default"],
        act=mat["act"],
        receipt=mat["receipt"],
    )


def _compile_mjx_training_model(args, plan, work_dir, *, solver_iter=MJX_SOLVER_ITER, solver_ls_iter=MJX_SOLVER_LS_ITER):
    """Build MuJoCo model with mocap-wrapped fixture for batched MJX training."""
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    m, c, mesh, variants = n.cm_inputs(args, plan)
    files = variants["object"]
    robot = ET.fromstring(files["cm2_robot.xml"])
    for el in robot.findall(".//asset/mesh"):
        name = Path(el.get("file")).name
        need(name in mesh, "MJX_MESH_MAP")
        el.set("file", str(mesh[name]))
    wb = robot.find("worldbody")
    part_els = [el for el in list(wb) if el.tag == "geom" and el.get("name") in ("cm2_part_A", "cm2_part_B")]
    need(len(part_els) == 2, "MJX_FIXTURE_PARTS")
    mocap_body = ET.SubElement(wb, "body", dict(name="cm2_fixture_mocap", mocap="true", pos="0 0 0"))
    for el in part_els:
        wb.remove(el)
        mocap_body.append(el)
    scene = ET.fromstring(files["cm2_scene.xml"])
    inc = scene.find("include")
    need(inc is not None, "MJX_SCENE_INCLUDE")
    inc.set("file", "cm3_robot.xml")
    for fn, blob in (("cm3_robot.xml", ET.tostring(robot, encoding="utf-8")), ("cm3_scene.xml", ET.tostring(scene, encoding="utf-8"))):
        with (work_dir / fn).open("wb") as f:
            f.write(blob)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm3_scene.xml"))
    mj_model.opt.iterations = int(solver_iter)
    mj_model.opt.ls_iterations = int(solver_ls_iter)
    need(int(mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL), "MJX_PYRAMIDAL_CONE")
    need(mj_model.nmocap == 1, "MJX_MOCAP_COUNT")
    mjx_model = mjx.put_model(mj_model)

    gid = lambda nm: mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, nm)
    sid = lambda nm: mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, nm)
    sadr = lambda nm: int(mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, nm)])
    ids = dict(
        part_a=gid("cm2_part_A"),
        part_b=gid("cm2_part_B"),
        hand=gid("left_hand_collision"),
        floor=gid("floor"),
        left_foot=gid("left_foot"),
        right_foot=gid("right_foot"),
        imu_site=sid("imu_in_pelvis"),
        linvel_adr=sadr("local_linvel_pelvis"),
        gyro_adr=sadr("gyro_pelvis"),
        lf_vel_adr=sadr("left_foot_global_linvel"),
        rf_vel_adr=sadr("right_foot_global_linvel"),
    )
    need(all(v >= 0 for v in ids.values()), "MJX_IDS")
    return mujoco, mjx, mj_model, mjx_model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def _make_jax_cm3_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff):
    """Construct pure-JAX vectorized MJX env, frozen LP1, residual PPO, and solver parity kernels."""
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((int(mj_model.nv),), dtype=jp.float32)
    base_data = mjx.make_data(mj_model).replace(
        qpos=qpos0,
        qvel=qvel0,
        mocap_pos=jp.zeros((1, 3), dtype=jp.float32),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    )
    base_data = mjx.forward(mjx_model, base_data)

    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple(
        (jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32))
        for w, b in lp1_mat["layers"]
    )
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(RES_CAP_RAD, dtype=jp.float32)
    center_a0 = jp.asarray(plan["cm2"]["fixture"]["center_A_m"], dtype=jp.float32)
    center_b0 = jp.asarray(plan["cm2"]["fixture"]["center_B_m"], dtype=jp.float32)
    radius_m = float(plan["cm2"]["fixture"]["radius_m"])
    ref_xy = qpos0[:2]
    q0_w, q0_x, q0_y, q0_z = qpos0[3], qpos0[4], qpos0[5], qpos0[6]
    ref_yaw = jp.arctan2(2.0 * (q0_w * q0_z + q0_x * q0_y), 1.0 - 2.0 * (q0_y * q0_y + q0_z * q0_z))
    phase_dt = jp.float32(2.0 * math.pi * 0.02 * n.CM_R1_FREQ)
    no_obj_off = jp.asarray(NO_OBJECT_OFFSET, dtype=jp.float32)

    def lp1_forward(obs_103):
        z = (obs_103 - lp1_mean) / lp1_std
        n_l = len(lp1_layers)
        for idx_l, (w, b) in enumerate(lp1_layers):
            z = z @ w + b
            if idx_l < n_l - 1:
                z = jax.nn.silu(z)
        return jax.lax.stop_gradient(jp.tanh(z[:ACTION_DIM]))

    def mlp_forward(layers, x):
        z = x
        for idx_l in range(3):
            ly = layers[str(idx_l)]
            z = z @ ly["w"] + ly["b"]
            if idx_l < 2:
                z = jp.tanh(z)
        return z

    def actor_dist(policy_params, actor_obs):
        mu = mlp_forward(policy_params["layers"], actor_obs)
        log_std = jp.clip(policy_params["log_std"], LOG_STD_MIN, LOG_STD_MAX)
        return mu, jp.broadcast_to(log_std, mu.shape)

    def critic_val(value_params, critic_obs):
        return mlp_forward(value_params, critic_obs)[..., 0]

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

    def hand_gap_jax(d, target_c):
        hc = d.geom_xpos[ids["hand"]]
        ax = d.geom_xmat[ids["hand"]].reshape(3, 3)[:, 2]
        nearest = hc + ax * jp.clip(jp.dot(target_c - hc, ax), -0.025, 0.025)
        return jp.linalg.norm(target_c - nearest) - 0.05 - radius_m

    def build_obs_single(d, mode_id, step_t, phase_v, history, fix_off):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:] - default_pose, d.qvel[6:], history, jp.cos(phase_v), jp.sin(phase_v),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        cmd_a = ((mode_id == MODE_CONTACT_ON) | (mode_id == MODE_PERTURBED_ON)).astype(jp.float32)
        c_bar = jp.stack([cmd_a, jp.float32(0.0)])
        target_a = center_a0 + fix_off
        target_b = center_b0 + fix_off
        pelvis_pos = d.site_xpos[ids["imu_site"]]
        hand_pos = d.geom_xpos[ids["hand"]]
        mask_tgt = mode_id == MODE_NO_OBJECT
        p_tgt_loc = jp.where(mask_tgt, jp.zeros(3, dtype=jp.float32), (R.T @ (target_a - pelvis_pos)) / 0.5)
        p_h2t_loc = jp.where(mask_tgt, jp.zeros(3, dtype=jp.float32), (R.T @ (target_a - hand_pos)) / 0.3)
        cue = cue_jax(step_t, ~mask_tgt)
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift = jp.stack([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2])
        actor_obs = jp.concatenate([norm_103, c_bar, p_tgt_loc, p_h2t_loc, cue, drift])

        pa, pb, _, unw, sf, fl, fr, _, _ = mjx_pyramidal_contacts(
            jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
            d.contact.includemargin, d.efc_force,
            ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        ga = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d, target_a))
        gb = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d, target_b))
        priv = jp.stack([
            pa / 10.0, pb / 10.0, unw / 10.0, sf / 10.0,
            jp.clip(ga / 0.1, -1.0, 5.0), jp.clip(gb / 0.1, -1.0, 5.0),
            fl / 300.0, fr / 300.0,
        ])
        critic_obs = jp.concatenate([actor_obs, priv])
        return obs_103, actor_obs, critic_obs, dx_l, dy_l, dyaw

    def reset_single(key, mode_id):
        pert = jax.random.uniform(key, (3,), minval=-PERTURB_RANGE_M, maxval=PERTURB_RANGE_M)
        fix_off = jp.where(mode_id == MODE_PERTURBED_ON, pert, jp.zeros(3, dtype=jp.float32))
        mocap_p = jp.where(mode_id == MODE_NO_OBJECT, no_obj_off, fix_off)[None, :]
        d = mjx.forward(mjx_model, base_data.replace(mocap_pos=mocap_p))
        phase_v = jp.array([0.0, math.pi], dtype=jp.float32)
        history = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        prev_dq = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        step_t = jp.int32(0)
        obs_103, a_obs, c_obs, _, _, _ = build_obs_single(d, mode_id, step_t, phase_v, history, fix_off)
        return dict(
            data=d, mode_id=mode_id, step_t=step_t, phase=phase_v, history=history,
            prev_dq=prev_dq, fix_off=fix_off, obs_103=obs_103, actor_obs=a_obs, critic_obs=c_obs,
            hold_dwell_cur=jp.int32(0), hold_dwell_max=jp.int32(0),
        )

    def step_single(env_st, z_29, reset_key):
        d = env_st["data"]
        mode_id = env_st["mode_id"]
        step_t = env_st["step_t"]
        fix_off = env_st["fix_off"]
        base_raw = lp1_forward(env_st["obs_103"])
        delta_q = res_cap * jp.tanh(z_29)
        target = jp.clip(default_pose + 0.5 * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / 0.5

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur.replace(ctrl=target))
            pa, pb, tp, unw, sf, fl, fr, sup, f_ok = mjx_pyramidal_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim, d_nxt.contact.dist,
                d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jnt_ex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:]), jp.max(d_nxt.qpos[7:] - lim_hi)))
            frc_ex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            finite_s = f_ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (pa, pb, tp, unw, sf, sup, slip_sq, d_nxt.qpos[2], tilt, jnt_ex, frc_ex, finite_s)

        d_post, sub = jax.lax.scan(substep, d, None, length=10)
        pa_s, pb_s, tp_s, unw_s, sf_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, fin_s = sub

        f_a_mean = jp.mean(pa_s)
        f_a_max = jp.max(pa_s)
        n_a_ge1 = jp.sum((pa_s >= 1.0).astype(jp.int32))
        f_b_max = jp.max(pb_s)
        unw_max = jp.max(unw_s)
        self_max = jp.max(sf_s)
        tot_max = jp.max(tp_s)
        sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s)
        tilt_max = jp.max(tilt_s)
        all_fin = jp.all(fin_s)

        target_a = center_a0 + fix_off
        mask_tgt = mode_id == MODE_NO_OBJECT
        gap_a = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d_post, target_a))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))

        is_on = (mode_id == MODE_CONTACT_ON) | (mode_id == MODE_PERTURBED_ON)
        is_off = mode_id == MODE_CONTACT_OFF
        in_app = (step_t >= 16) & (step_t < 64)
        in_hold = (step_t >= 64) & (step_t < 96)
        all_ge1 = (n_a_ge1 >= 10).astype(jp.float32)
        any_ge1 = (n_a_ge1 > 0).astype(jp.float32)

        r_on_app = 0.8 * jp.exp(-jp.maximum(0.0, gap_a - 0.005) / 0.04) - 1.0 * jp.maximum(0.0, f_a_max - 12.0) / 8.0
        r_on_hold = (
            1.0 * jp.exp(-jp.maximum(0.0, gap_a) / 0.03)
            + 2.5 * (n_a_ge1.astype(jp.float32) / 10.0)
            + 2.0 * all_ge1
            + 1.5 * jp.exp(-((f_a_mean - 5.5) / 3.0) ** 2) * any_ge1
            - 2.0 * jp.maximum(0.0, tot_max - 13.0) / 7.0
        )
        r_on_rel = 0.5 * jp.exp(-((gap_a - 0.03) / 0.02) ** 2) - 1.5 * (f_a_max >= 0.5).astype(jp.float32)
        r_on = jp.where(in_app, r_on_app, jp.where(in_hold, r_on_hold, r_on_rel))

        r_off = (
            1.0 * jp.clip(gap_a / 0.025, 0.0, 1.0)
            - 6.0 * (f_a_max >= 0.2).astype(jp.float32)
            - 10.0 * (f_a_max >= 1.0).astype(jp.float32)
            - 0.2 * jp.mean(delta_q * delta_q)
        )
        r_no = 1.0 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03)) - 0.5 * jp.mean(delta_q * delta_q)
        r_contact = jp.where(is_on, r_on, jp.where(is_off, r_off, r_no))

        r_stab = (
            0.5 * jp.exp(-((tilt_max / 12.0) ** 2))
            + 0.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03))
            + 0.25 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.3 * (sup_min >= 2).astype(jp.float32)
            - 1.5 * slip_rmse
            - 0.08 * jp.sum((delta_q - env_st["prev_dq"]) ** 2)
            - 0.02 * jp.sum(delta_q * delta_q)
        )
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0) | (tot_max > 25.0) | (unw_max > 5.0) | (f_b_max > 5.0) | (self_max > 5.0)
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32)
            - 8.0 * (f_b_max >= 0.5).astype(jp.float32)
            - 8.0 * (self_max >= 0.5).astype(jp.float32)
            - 10.0 * (tot_max > 20.0).astype(jp.float32)
            - 10.0 * ((rz_min < 0.55) | (tilt_max > 35.0)).astype(jp.float32)
        )
        reward = jp.where(all_fin, r_contact + r_stab + r_safe, jp.float32(-20.0))

        next_t = step_t + jp.int32(1)
        truncated = (~hard_fail) & (next_t >= S2_HORIZON)
        terminated = hard_fail
        done = terminated | truncated

        dwell_cur = jp.where(in_hold & (n_a_ge1 >= 10), env_st["hold_dwell_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["hold_dwell_cur"]))
        dwell_max = jp.maximum(env_st["hold_dwell_max"], dwell_cur)

        next_phase = jp.fmod(env_st["phase"] + phase_dt + jp.float32(math.pi), jp.float32(2.0 * math.pi)) - jp.float32(math.pi)
        n_obs103, n_aobs, n_cobs, _, _, _ = build_obs_single(d_post, mode_id, next_t, next_phase, effective, fix_off)
        cont_st = dict(
            data=d_post, mode_id=mode_id, step_t=next_t, phase=next_phase, history=effective,
            prev_dq=delta_q, fix_off=fix_off, obs_103=n_obs103, actor_obs=n_aobs, critic_obs=n_cobs,
            hold_dwell_cur=dwell_cur, hold_dwell_max=dwell_max,
        )
        fresh_st = reset_single(reset_key, mode_id)
        next_st = jax.tree_util.tree_map(lambda a, b_: a if isinstance(a, np.ndarray) else jp.where(done, a, b_), fresh_st, cont_st)
        info = dict(
            reward=reward, terminated=terminated.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), f_a_mean=f_a_mean, f_a_max=f_a_max, all_ge1=all_ge1,
            off_fp=(is_off & (f_a_max >= 1.0)).astype(jp.float32),
            root_drift_m=jp.sqrt(dx_l * dx_l + dy_l * dy_l), tilt_max=tilt_max,
            hold_dwell_max=dwell_max.astype(jp.float32), all_fin=all_fin.astype(jp.float32),
        )
        return next_st, n_cobs, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0)))

    def make_collector(steps):
        @jax.jit
        def collect(params, env_st, key):
            def tick(carry, _):
                st, k = carry
                k, k_act, k_rst = jax.random.split(k, 3)
                mu, ls = actor_dist(params["policy"], st["actor_obs"])
                z = mu + jp.exp(ls) * jax.random.normal(k_act, mu.shape, dtype=jp.float32)
                lp = gaussian_log_prob(z, mu, ls)
                val = critic_val(params["value"], st["critic_obs"])
                rkeys = jax.random.split(k_rst, st["mode_id"].shape[0])
                nxt, post_cobs, info = jax.vmap(step_single)(st, z, rkeys)
                row = dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"], z=z, old_lp=lp, value=val,
                    reward=info["reward"], terminated=info["terminated"], truncated=info["truncated"],
                    post_cobs=post_cobs, in_hold=info["in_hold"], f_a_mean=info["f_a_mean"],
                    f_a_max=info["f_a_max"], all_ge1=info["all_ge1"], off_fp=info["off_fp"],
                    root_drift_m=info["root_drift_m"], tilt_max=info["tilt_max"],
                    hold_dwell_max=info["hold_dwell_max"], all_fin=info["all_fin"],
                )
                return (nxt, k), row

            (st_end, _), traj = jax.lax.scan(tick, (env_st, key), None, length=steps)
            boot_v = critic_val(params["value"], traj["post_cobs"][-1])
            return st_end, traj, boot_v
        return collect

    def compute_gae_jax(rewards, values, boot_v, terminated, truncated):
        def body(last_gae, xs):
            r, v, nv, tm, tr = xs
            non_term = 1.0 - tm
            non_done = (1.0 - tm) * (1.0 - tr)
            delta = r + GAMMA * nv * non_term - v
            gae = delta + GAMMA * GAE_LAMBDA * non_done * last_gae
            return gae, gae
        next_vals = jp.concatenate([values[1:], boot_v[None, :]], axis=0)
        _, adv = jax.lax.scan(body, jp.zeros_like(boot_v), (rewards, values, next_vals, terminated, truncated), reverse=True)
        return adv + values, adv

    tx = optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM), optax.scale_by_adam())

    def ppo_loss(params, batch):
        mu, ls = actor_dist(params["policy"], batch["actor_obs"])
        lp = gaussian_log_prob(batch["z"], mu, ls)
        logratio = lp - batch["old_lp"]
        ratio = jp.exp(logratio)
        adv = batch["adv"]
        adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)
        pl = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv))
        val = critic_val(params["value"], batch["critic_obs"])
        vl = VALUE_COEF * jp.mean((val - batch["ret"]) ** 2)
        ent = jp.mean(jp.sum(ls + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1))
        loss = pl + vl - ENTROPY_COEF * ent
        approx_kl = jp.mean(jp.expm1(logratio) - logratio)
        clip_frac = jp.mean((jp.abs(ratio - 1.0) > CLIP_EPS).astype(jp.float32))
        return loss, dict(
            loss=loss, policy_loss=pl, value_loss=vl, entropy=ent,
            approx_kl=approx_kl, clip_frac=clip_frac,
            log_std_min=jp.min(ls), log_std_max=jp.max(ls),
        )

    @jax.jit
    def grad_step(params, batch):
        (loss, metrics), grads = jax.value_and_grad(ppo_loss, has_aux=True)(params, batch)
        gn = optax.global_norm(grads)
        fin = jp.all(jp.isfinite(loss)) & jp.isfinite(gn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(grads)]))
        head_g = grads["policy"]["layers"]["2"]
        ch_norms = jp.sqrt(jp.sum(head_g["w"] ** 2, axis=0) + head_g["b"] ** 2)
        return grads, metrics, gn, fin, ch_norms

    @jax.jit
    def apply_adam(params, opt_st, grads, lr):
        updates, nxt_opt = tx.update(grads, opt_st)
        updates = jax.tree_util.tree_map(lambda u: -lr * u, updates)
        nxt_p = optax.apply_updates(params, updates)
        nxt_p = dict(nxt_p, policy=dict(nxt_p["policy"], log_std=jp.clip(nxt_p["policy"]["log_std"], LOG_STD_MIN, LOG_STD_MAX)))
        return nxt_p, nxt_opt

    @jax.jit
    def mjx_single_substep(d, ctrl):
        d_n = mjx.step(mjx_model, d.replace(ctrl=ctrl))
        pa, pb, tp, unw, sf, fl, fr, sup, f_ok = mjx_pyramidal_contacts(
            jp, d_n.contact.geom, d_n.contact.efc_address, d_n.contact.dim, d_n.contact.dist,
            d_n.contact.includemargin, d_n.efc_force,
            ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d_n, pa, pb, tp, unw, sf, fl, fr, sup, f_ok

    return dict(
        base_data=base_data, reset_batch=reset_batch, make_collector=make_collector,
        compute_gae=jax.jit(compute_gae_jax), grad_step=grad_step, apply_adam=apply_adam,
        tx=tx, lp1_forward=jax.jit(lp1_forward), actor_dist=jax.jit(actor_dist),
        mjx_single_substep=mjx_single_substep,
    )


def _run_solver_parity_check(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim):
    """Run 128-control scripted reach-and-touch on CPU (iter=50) vs MJX (iter=10) and verify parity."""
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, parts, hands, feet, floor, _, _ = cm3_compile_cpu_eval(args, plan, cpu_dir, presence=True)
    cpu_d = mj.MjData(cpu_m)
    cpu_d.qpos[:] = plan["cm2"]["qpos_reset"]
    cpu_d.qvel[:] = 0.0
    mj.mj_forward(cpu_m, cpu_d)

    # Check static world position identity of mocap=[0,0,0], quat=[1,0,0,0] vs static cm2_scene.xml
    d_mjx = engine["base_data"]
    mjx_pa_pos = np.asarray(d_mjx.geom_xpos[ids["part_a"]], float)
    cpu_pa_pos = np.asarray(cpu_d.geom_xpos[mj.mj_name2id(cpu_m, mj.mjtObj.mjOBJ_GEOM, "cm2_part_A")], float)
    mocap_a_err = float(np.max(np.abs(mjx_pa_pos - cpu_pa_pos)))
    print("CM3_MOCAP_CHECK", json.dumps(dict(mjx_part_a=mjx_pa_pos.tolist(), cpu_part_a=cpu_pa_pos.tolist(), err=mocap_a_err)), flush=True)
    need(mocap_a_err < 1e-5, f"PARITY_MOCAP_POS_{mocap_a_err:.6g}")

    # Scripted reach-and-press (same as CM2-R9/R11 target logic) on CPU to collect active hand-contact states
    hand_gid = mj.mj_name2id(cpu_m, mj.mjtObj.mjOBJ_GEOM, "left_hand_collision")
    jnames = plan["cm2"]["joint_names"]
    sp_idx = jnames.index(plan["cm2"]["changed_joint"])
    el_idx = jnames.index("left_elbow_joint")
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
    default = lp1_mat["default"]

    phase_v = np.array([0.0, np.pi], dtype=np.float32)
    hist = np.zeros(ACTION_DIM, dtype=np.float32)
    hold_int = np.zeros(3, float)
    prev_res = 0.0; fb = 0.0; old_fb = 0.0; fb_pk = 0.0; fb_sub = 0; old_gap = None; anchor = None; prior = None

    cpu_active_sub = 0; cpu_zero_f = 0
    mjx_active_sub = 0; mjx_zero_f = 0
    same_state_diffs = []
    cpu_pa_max = 0.0; mjx_pa_max = 0.0
    d_mjx_roll = engine["base_data"]

    for k in range(S2_HORIZON):
        sens = n.cm_sensors(mj, cpu_m, cpu_d)
        cmd, hold_int = n.cm_r9_cmd(cpu_d.qpos, sens, ref_xy, ref_yaw, hold_int)
        obs = n.cm_r38_observation(cpu_d.qpos, cpu_d.qvel, sens, default, phase_v, hist, command=cmd)
        raw = lp1_mat["act"](obs)
        hc = cpu_d.geom_xpos[hand_gid]; ha = cpu_d.geom_xmat[hand_gid].reshape(3, 3)[:, 2]
        gap = n.cm_hand_gap(plan["cm2"], hc, ha)
        if old_gap is None:
            old_gap = gap
        target, eff_a, res, _ = n.cm_r9_target("LP1_HOLD3_CONTACT_ON", k, raw, default, lim, prev_res, gap, old_gap, fb, old_fb, fb_pk, fb_sub, sp_idx, el_idx, anchor, prior)
        prior = target[[sp_idx, el_idx]].copy()
        if k < 16:
            anchor = prior.copy()
        pa_list = []
        for _ in range(10):
            # Same-prestate 1-substep MJX vs CPU contact force check when near contact
            if gap < 0.005:
                d_sync = engine["base_data"].replace(
                    qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                    qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                    qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
                )
                d_sync_n, pa_m, _, _, _, _, _, _, _, _ = engine["mjx_single_substep"](d_sync, target.astype(np.float32))
                pa_m_val = float(pa_m)
            else:
                pa_m_val = None
            cpu_d.ctrl[:] = target
            mj.mj_step(cpu_m, cpu_d)
            pairs, _, _, _, _, recs = n.cm_contacts(mj, cpu_m, cpu_d, parts, hands, feet, floor)
            pa_c = float(pairs["A"])
            pa_list.append(pa_c)
            cpu_pa_max = max(cpu_pa_max, pa_c)
            has_a = any((r["geom1"] == "cm2_part_A" or r["geom2"] == "cm2_part_A") and (r["geom1"] == "left_hand_collision" or r["geom2"] == "left_hand_collision") for r in recs)
            if has_a:
                cpu_active_sub += 1
                if pa_c == 0.0:
                    cpu_zero_f += 1
            if pa_m_val is not None:
                mjx_pa_max = max(mjx_pa_max, pa_m_val)
                if has_a:
                    mjx_active_sub += 1
                    if pa_m_val == 0.0:
                        mjx_zero_f += 1
                    same_state_diffs.append(abs(pa_m_val - pa_c))
            # Also advance free MJX rollout for stability check
            d_mjx_roll, _, _, _, _, _, _, _, _, _ = engine["mjx_single_substep"](d_mjx_roll, target.astype(np.float32))
        old_fb = fb; fb = float(np.mean(pa_list)); fb_pk = float(max(pa_list)); fb_sub = int(sum(x >= 1.0 for x in pa_list))
        prev_res = res; old_gap = gap
        phase_v = np.fmod(phase_v + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        hist = eff_a.copy()

    mjx_zero_frac = (mjx_zero_f / mjx_active_sub) if mjx_active_sub > 0 else 0.0
    mean_diff = float(np.mean(same_state_diffs)) if same_state_diffs else 0.0
    max_diff = float(np.max(same_state_diffs)) if same_state_diffs else 0.0
    return dict(
        mocap_part_a_pos_err_m=mocap_a_err,
        cpu_active_part_a_substeps=cpu_active_sub,
        cpu_zero_force_substeps=cpu_zero_f,
        mjx_active_part_a_substeps=mjx_active_sub,
        mjx_zero_force_substeps=mjx_zero_f,
        mjx_zero_force_rate=mjx_zero_frac,
        cpu_pair_a_max_N=cpu_pa_max,
        mjx_pair_a_max_N=mjx_pa_max,
        same_state_force_diff_mean_N=mean_diff,
        same_state_force_diff_max_N=max_diff,
        mjx_rollout_finite=bool(np.all(np.isfinite(np.asarray(d_mjx_roll.qpos)))),
        parity_pass=(cpu_zero_f == 0 and mjx_zero_frac <= 0.10 and mjx_active_sub > 0 and mjx_pa_max >= 1.0 and mean_diff <= 2.5),
    )


def _make_jax_cm3_s3_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff):
    """CM3-S3 pure-JAX engine fixing all 6 S2 flaws:
    (1) Reward scaling 0.02 + explicit clock + separate actor/critic optimizers & LRs;
    (2) Time-varying c_bar_t + mode_intent + 17D command-skip actor architecture;
    (3) Two-scale dense approach/hold reward + consecutive dwell bonus + asymmetric [-4.5,+2.5] cm contact discovery;
    (4) Cached init_st autoreset (zero mjx.forward inside step_single) + single contact decode per step;
    (5) Full-step post_cobs GAE bootstrap;
    (6) 16 minibatches x 4 epochs (64 Adam/rollout) + KL-adaptive actor LR.
    """
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((int(mj_model.nv),), dtype=jp.float32)
    base_data = mjx.make_data(mj_model).replace(
        qpos=qpos0,
        qvel=qvel0,
        mocap_pos=jp.zeros((1, 3), dtype=jp.float32),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    )
    base_data = mjx.forward(mjx_model, base_data)

    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(S3_RES_CAP_RAD, dtype=jp.float32)
    center_a0 = jp.asarray(plan["cm2"]["fixture"]["center_A_m"], dtype=jp.float32)
    center_b0 = jp.asarray(plan["cm2"]["fixture"]["center_B_m"], dtype=jp.float32)
    radius_m = float(plan["cm2"]["fixture"]["radius_m"])
    ref_xy = qpos0[:2]
    q0_w, q0_x, q0_y, q0_z = qpos0[3], qpos0[4], qpos0[5], qpos0[6]
    ref_yaw = jp.arctan2(2.0 * (q0_w * q0_z + q0_x * q0_y), 1.0 - 2.0 * (q0_y * q0_y + q0_z * q0_z))
    phase_dt = jp.float32(2.0 * math.pi * 0.02 * n.CM_R1_FREQ)
    no_obj_off = jp.asarray(NO_OBJECT_OFFSET, dtype=jp.float32)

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
        log_std = jp.clip(policy_params["log_std"], S3_LOG_STD_MIN, S3_LOG_STD_MAX)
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

    def hand_gap_jax(d, target_c):
        hc = d.geom_xpos[ids["hand"]]
        ax = d.geom_xmat[ids["hand"]].reshape(3, 3)[:, 2]
        nearest = hc + ax * jp.clip(jp.dot(target_c - hc, ax), -0.025, 0.025)
        return jp.linalg.norm(target_c - nearest) - 0.05 - radius_m

    def build_obs_single(d, mode_id, step_t, phase_v, history, fix_off, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:] - default_pose, d.qvel[6:], history, jp.cos(phase_v), jp.sin(phase_v),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        is_on = (mode_id == MODE_CONTACT_ON) | (mode_id == MODE_PERTURBED_ON)
        in_hold = (step_t >= 64) & (step_t < 96)
        c_bar = jp.stack([(is_on & in_hold).astype(jp.float32), jp.float32(0.0)])
        intent = jp.stack([is_on.astype(jp.float32)])
        target_a = center_a0 + fix_off
        target_b = center_b0 + fix_off
        pelvis_pos = d.site_xpos[ids["imu_site"]]
        hand_pos = d.geom_xpos[ids["hand"]]
        mask_tgt = mode_id == MODE_NO_OBJECT
        p_tgt_loc = jp.where(mask_tgt, jp.zeros(3, dtype=jp.float32), (R.T @ (target_a - pelvis_pos)) / 0.5)
        p_h2t_loc = jp.where(mask_tgt, jp.zeros(3, dtype=jp.float32), (R.T @ (target_a - hand_pos)) / 0.3)
        cue = cue_jax(step_t, ~mask_tgt)
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift = jp.stack([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(S2_HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        actor_obs = jp.concatenate([norm_103, c_bar, intent, p_tgt_loc, p_h2t_loc, cue, drift, clock])

        if cached_c is None:
            pa, pb, _, unw, sf, fl, fr, _, _ = mjx_pyramidal_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            pa, pb, unw, sf, fl, fr = cached_c
        ga = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d, target_a))
        gb = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d, target_b))
        priv = jp.stack([
            pa / 10.0, pb / 10.0, unw / 10.0, sf / 10.0,
            jp.clip(ga / 0.1, -1.0, 5.0), jp.clip(gb / 0.1, -1.0, 5.0),
            fl / 300.0, fr / 300.0,
        ])
        critic_obs = jp.concatenate([actor_obs, priv])
        return obs_103, actor_obs, critic_obs, dx_l, dy_l, dyaw

    def reset_single(key, mode_id):
        kx, kyz = jax.random.split(key)
        px = jax.random.uniform(kx, (1,), minval=S3_PERTURB_X_RANGE[0], maxval=S3_PERTURB_X_RANGE[1])
        pyz = jax.random.uniform(kyz, (2,), minval=S3_PERTURB_YZ_RANGE[0], maxval=S3_PERTURB_YZ_RANGE[1])
        pert = jp.concatenate([px, pyz])
        fix_off = jp.where(mode_id == MODE_PERTURBED_ON, pert, jp.zeros(3, dtype=jp.float32))
        mocap_p = jp.where(mode_id == MODE_NO_OBJECT, no_obj_off, fix_off)[None, :]
        d = mjx.forward(mjx_model, base_data.replace(mocap_pos=mocap_p))
        phase_v = jp.array([0.0, math.pi], dtype=jp.float32)
        history = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        prev_dq = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        step_t = jp.int32(0)
        obs_103, a_obs, c_obs, _, _, _ = build_obs_single(d, mode_id, step_t, phase_v, history, fix_off)
        return dict(
            data=d, mode_id=mode_id, step_t=step_t, phase=phase_v, history=history,
            prev_dq=prev_dq, fix_off=fix_off, obs_103=obs_103, actor_obs=a_obs, critic_obs=c_obs,
            hold_dwell_cur=jp.int32(0), hold_dwell_max=jp.int32(0),
        )

    def step_single(env_st, init_st, z_29):
        d = env_st["data"]
        mode_id = env_st["mode_id"]
        step_t = env_st["step_t"]
        fix_off = env_st["fix_off"]
        base_raw = lp1_forward(env_st["obs_103"])
        delta_q = res_cap * jp.tanh(z_29)
        target = jp.clip(default_pose + 0.5 * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / 0.5

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur.replace(ctrl=target))
            pa, pb, tp, unw, sf, fl, fr, sup, f_ok = mjx_pyramidal_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim, d_nxt.contact.dist,
                d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jnt_ex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:]), jp.max(d_nxt.qpos[7:] - lim_hi)))
            frc_ex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            finite_s = f_ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (pa, pb, tp, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jnt_ex, frc_ex, finite_s)

        d_post, sub = jax.lax.scan(substep, d, None, length=10)
        pa_s, pb_s, tp_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, fin_s = sub

        f_a_mean = jp.mean(pa_s)
        f_a_max = jp.max(pa_s)
        n_a_ge1 = jp.sum((pa_s >= 1.0).astype(jp.int32))
        f_b_max = jp.max(pb_s)
        unw_max = jp.max(unw_s)
        self_max = jp.max(sf_s)
        tot_max = jp.max(tp_s)
        sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s)
        tilt_max = jp.max(tilt_s)
        jex_max = jp.max(jex_s)
        all_fin = jp.all(fin_s)

        target_a = center_a0 + fix_off
        mask_tgt = mode_id == MODE_NO_OBJECT
        gap_a = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d_post, target_a))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))

        is_on = (mode_id == MODE_CONTACT_ON) | (mode_id == MODE_PERTURBED_ON)
        is_off = mode_id == MODE_CONTACT_OFF
        in_app = (step_t >= 16) & (step_t < 64)
        in_hold = (step_t >= 64) & (step_t < 96)
        all_ge1 = (n_a_ge1 >= 10).astype(jp.float32)
        any_ge1 = (n_a_ge1 > 0).astype(jp.float32)

        dwell_cur = jp.where(in_hold & (n_a_ge1 >= 10), env_st["hold_dwell_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["hold_dwell_cur"]))
        dwell_max = jp.maximum(env_st["hold_dwell_max"], dwell_cur)

        g_ref = 0.040 - 0.037 * jp.clip((step_t.astype(jp.float32) - 16.0) / 47.0, 0.0, 1.0)
        r_on_app = (
            2.0 * (1.0 - jp.clip(jp.maximum(0.0, gap_a) / 0.12, 0.0, 1.0))
            + 2.0 * jp.exp(-jp.abs(gap_a - g_ref) / 0.025)
            - 1.5 * jp.maximum(0.0, f_a_max - 12.0) / 8.0
        )
        r_on_hold = (
            2.5 * (1.0 - jp.clip(jp.maximum(0.0, gap_a) / 0.12, 0.0, 1.0))
            + 2.5 * jp.exp(-jp.maximum(0.0, gap_a) / 0.015)
            + 3.0 * (n_a_ge1.astype(jp.float32) / 10.0)
            + 3.0 * all_ge1
            + 2.0 * jp.exp(-((f_a_mean - 5.5) / 3.0) ** 2) * any_ge1
            + 0.20 * jp.minimum(dwell_cur.astype(jp.float32), 15.0) * all_ge1
            - 2.5 * jp.maximum(0.0, tot_max - 13.0) / 7.0
        )
        r_on_idle = 1.0 * jp.clip(gap_a / 0.020, 0.0, 1.0) - 2.0 * (f_a_max >= 0.5).astype(jp.float32)
        r_on = jp.where(in_app, r_on_app, jp.where(in_hold, r_on_hold, r_on_idle))

        r_off = (
            1.5 * jp.clip(gap_a / 0.025, 0.0, 1.0)
            - 3.0 * (f_a_max >= 0.2).astype(jp.float32)
            - 5.0 * (f_a_max >= 1.0).astype(jp.float32)
        )
        r_no = 1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * jp.mean(delta_q * delta_q)
        r_contact = jp.where(is_on, r_on, jp.where(is_off, r_off, r_no))

        r_stab = (
            1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025))
            + 0.8 * jp.exp(-((tilt_max / 10.0) ** 2))
            + 0.3 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.4 * (sup_min >= 2).astype(jp.float32)
            - 1.5 * slip_rmse
            - 0.04 * jp.sum((delta_q - env_st["prev_dq"]) ** 2)
            - 0.005 * jp.sum(delta_q * delta_q)
        )
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0) | (tot_max > 25.0) | (unw_max > 5.0) | (f_b_max > 5.0) | (self_max > 5.0)
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32)
            - 8.0 * (f_b_max >= 0.5).astype(jp.float32)
            - 8.0 * (self_max >= 0.5).astype(jp.float32)
            - 12.0 * (tot_max > 20.0).astype(jp.float32)
            - 12.0 * ((rz_min < 0.55) | (tilt_max > 35.0)).astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32)
        )
        reward = jp.where(all_fin, r_contact + r_stab + r_safe, jp.float32(-20.0))

        next_t = step_t + jp.int32(1)
        truncated = (~hard_fail) & (next_t >= S2_HORIZON)
        terminated = hard_fail
        done = terminated | truncated

        next_phase = jp.fmod(env_st["phase"] + phase_dt + jp.float32(math.pi), jp.float32(2.0 * math.pi)) - jp.float32(math.pi)
        cached_c = (pa_s[-1], pb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        n_obs103, n_aobs, n_cobs, _, _, _ = build_obs_single(d_post, mode_id, next_t, next_phase, effective, fix_off, cached_c=cached_c)
        cont_st = dict(
            data=d_post, mode_id=mode_id, step_t=next_t, phase=next_phase, history=effective,
            prev_dq=delta_q, fix_off=fix_off, obs_103=n_obs103, actor_obs=n_aobs, critic_obs=n_cobs,
            hold_dwell_cur=dwell_cur, hold_dwell_max=dwell_max,
        )
        next_st = jax.tree_util.tree_map(lambda a, b_: a if isinstance(a, np.ndarray) else jp.where(done, a, b_), init_st, cont_st)
        info = dict(
            reward=reward, terminated=terminated.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), gap_a=gap_a, f_a_mean=f_a_mean, f_a_max=f_a_max, all_ge1=all_ge1,
            off_fp=(is_off & (f_a_max >= 1.0)).astype(jp.float32),
            root_drift_m=jp.sqrt(dx_l * dx_l + dy_l * dy_l), tilt_max=tilt_max,
            hold_dwell_max=dwell_max.astype(jp.float32), all_fin=all_fin.astype(jp.float32),
        )
        return next_st, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0)))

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
                    in_hold=info["in_hold"], gap_a=info["gap_a"], f_a_mean=info["f_a_mean"],
                    f_a_max=info["f_a_max"], all_ge1=info["all_ge1"], off_fp=info["off_fp"],
                    root_drift_m=info["root_drift_m"], tilt_max=info["tilt_max"],
                    hold_dwell_max=info["hold_dwell_max"], all_fin=info["all_fin"],
                )
                return (nxt, k), row

            (st_end, _), traj = jax.lax.scan(tick, (init_st, key), None, length=steps)
            boot_v = critic_val(params["value"], st_end["critic_obs"])
            return st_end, traj, boot_v
        return collect

    @jax.jit
    def compute_gae_s3(rewards, values, boot_v, terminated, truncated):
        """Finite-horizon GAE matching clock=[t/128, 1-t/128]: horizon end pins V=0, mid-episode resets bootstrap boot_v."""
        scaled_r = rewards * jp.float32(S3_REWARD_SCALE)
        next_vals = jp.concatenate([values[1:], boot_v[None, :]], axis=0)

        def body(last_gae, xs):
            r, v, nv, tm, tr = xs
            non_done = (1.0 - tm) * (1.0 - tr)
            delta = r + GAMMA * nv * non_done - v
            gae = delta + GAMMA * GAE_LAMBDA * non_done * last_gae
            return gae, gae

        _, adv = jax.lax.scan(body, jp.zeros_like(boot_v), (scaled_r, values, next_vals, terminated, truncated), reverse=True)
        return adv + values, adv

    tx_actor = optax.chain(optax.clip_by_global_norm(S3_ACTOR_GRAD_NORM), optax.scale_by_adam())
    tx_critic = optax.chain(optax.clip_by_global_norm(S3_CRITIC_GRAD_NORM), optax.scale_by_adam())

    def actor_loss_fn(pol_params, batch):
        mu, ls = actor_dist(pol_params, batch["actor_obs"])
        lp = gaussian_log_prob(batch["z"], mu, ls)
        logratio = lp - batch["old_lp"]
        ratio = jp.exp(logratio)
        adv = batch["adv"]
        adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)
        pl = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv))
        ent = jp.mean(jp.sum(ls + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1))
        loss = pl - S3_ENTROPY_COEF * ent
        approx_kl = jp.mean(jp.expm1(logratio) - logratio)
        clip_frac = jp.mean((jp.abs(ratio - 1.0) > CLIP_EPS).astype(jp.float32))
        return loss, dict(
            policy_loss=pl, entropy=ent, approx_kl=approx_kl, clip_frac=clip_frac,
            log_std_min=jp.min(ls), log_std_max=jp.max(ls),
        )

    def critic_loss_fn(val_params, batch):
        val = critic_val(val_params, batch["critic_obs"])
        return S3_VALUE_COEF * jp.mean((val - batch["ret"]) ** 2)

    @jax.jit
    def s3_grad_step(pol_params, val_params, batch):
        (aloss, am), agrads = jax.value_and_grad(actor_loss_fn, has_aux=True)(pol_params, batch)
        vloss, vgrads = jax.value_and_grad(critic_loss_fn)(val_params, batch)
        agn = optax.global_norm(agrads)
        vgn = optax.global_norm(vgrads)
        afin = jp.all(jp.isfinite(aloss)) & jp.isfinite(agn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(agrads)]))
        vfin = jp.all(jp.isfinite(vloss)) & jp.isfinite(vgn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(vgrads)]))
        return agrads, vgrads, am, vloss, agn, vgn, afin & vfin

    @jax.jit
    def s3_apply_adam(pol_params, val_params, opt_a, opt_c, agrads, vgrads, lr_a, lr_c):
        ua, nxt_oa = tx_actor.update(agrads, opt_a)
        ua = jax.tree_util.tree_map(lambda u: -lr_a * u, ua)
        nxt_p = optax.apply_updates(pol_params, ua)
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], S3_LOG_STD_MIN, S3_LOG_STD_MAX))
        uc, nxt_oc = tx_critic.update(vgrads, opt_c)
        uc = jax.tree_util.tree_map(lambda u: -lr_c * u, uc)
        nxt_v = optax.apply_updates(val_params, uc)
        return nxt_p, nxt_v, nxt_oa, nxt_oc

    @jax.jit
    def mjx_single_substep(d, ctrl):
        d_n = mjx.step(mjx_model, d.replace(ctrl=ctrl))
        pa, pb, tp, unw, sf, fl, fr, sup, f_ok = mjx_pyramidal_contacts(
            jp, d_n.contact.geom, d_n.contact.efc_address, d_n.contact.dim, d_n.contact.dist,
            d_n.contact.includemargin, d_n.efc_force,
            ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d_n, pa, pb, tp, unw, sf, fl, fr, sup, f_ok

    return dict(
        base_data=base_data, reset_batch=reset_batch, make_collector=make_collector,
        compute_gae_s3=compute_gae_s3, grad_step=s3_grad_step, apply_adam=s3_apply_adam,
        tx_actor=tx_actor, tx_critic=tx_critic, lp1_forward=jax.jit(lp1_forward),
        actor_dist=jax.jit(actor_dist), mjx_single_substep=mjx_single_substep,
    )


def _run_s3_worker(args, plan, slot, jax, jp, optax, lp1_mat):
    """Execute CM3-S3 fail-closed preflight + 40-rollout ContactMimic PPO + independent CPU iter=50 eval."""
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_training_model(
        args, plan, work_dir, solver_iter=S3_MJX_SOLVER_ITER, solver_ls_iter=S3_MJX_SOLVER_LS_ITER
    )
    engine = _make_jax_cm3_s3_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff)

    params_np = init_s3_params_np(seed=26021803)
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes = jp.asarray(make_mode_assignment(N_ENVS, fractions=S3_MODE_FRACTIONS), dtype=jp.int32)
    key = jax.random.PRNGKey(26021803)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes)
    jax.block_until_ready(init_st)

    # 1. Fail-closed preflight checks (0 Adam updates)
    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "S3_LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _ = cm3_s3_actor_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    zero_init_max = float(np.max(np.abs(np.asarray(mu0_jx))))
    actor_np_jx_diff = float(np.max(np.abs(np.asarray(mu0_jx) - mu0_np)))
    need(zero_init_max == 0.0 and actor_np_jx_diff < 1e-6, "S3_ZERO_INIT_AND_PARITY")

    parity = _run_solver_parity_check(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim)
    n.write_new(slot / "solver_parity.json", parity)
    print("CM3_S3_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "S3_SOLVER_PARITY_FAIL")

    # 2. Bounded 40-rollout ContactMimic PPO with separate actor/critic optimizers & KL-adaptive actor LR
    collector = engine["make_collector"](S2_HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_actor = float(S3_LR_ACTOR_INIT)
    lr_critic = float(S3_LR_CRITIC)
    rollout_logs = []
    best_score = -1e9
    best_policy_np = None
    best_rollout = -1
    modes_np = np.asarray(modes)
    on_mask = modes_np == MODE_CONTACT_ON
    off_mask = modes_np == MODE_CONTACT_OFF
    pert_mask = modes_np == MODE_PERTURBED_ON

    for r_idx in range(1, S3_ROLLOUTS + 1):
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"S3_NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae_s3"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))

        rew_np = np.asarray(traj["reward"])
        dwell_np = np.asarray(traj["hold_dwell_max"][-1])
        off_fp_np = np.sum(np.asarray(traj["off_fp"]), axis=0)
        hard_fail_rate = float(np.mean(np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5))
        in_hold_np = np.asarray(traj["in_hold"]) > 0.5
        gap_np = np.asarray(traj["gap_a"])
        fa_mean_np = np.asarray(traj["f_a_mean"])
        fa_max_np = np.asarray(traj["f_a_max"])

        on_hold_gap_m = float(np.mean(gap_np[:, on_mask][in_hold_np[:, on_mask]]))
        pert_hold_gap_m = float(np.mean(gap_np[:, pert_mask][in_hold_np[:, pert_mask]]))
        off_min_gap_m = float(np.mean(np.min(gap_np[:, off_mask], axis=0)))
        fa_hold_on = fa_mean_np[:, on_mask][in_hold_np[:, on_mask]]
        fa_max_hold_on = fa_max_np[:, on_mask][in_hold_np[:, on_mask]]
        on_dwell_mean = float(np.mean(dwell_np[on_mask]))
        on_ge10 = float(np.mean(dwell_np[on_mask] >= 10.0))
        pert_dwell_mean = float(np.mean(dwell_np[pert_mask]))
        pert_ge10 = float(np.mean(dwell_np[pert_mask] >= 10.0))
        off_fp_rate = float(np.mean(off_fp_np[off_mask] > 0.0))
        mean_ret = float(np.mean(np.sum(rew_np, axis=0)))
        score = 2.0 * on_ge10 + 0.5 * pert_ge10 + 0.05 * on_dwell_mean - 3.0 * off_fp_rate - 2.0 * min(max(0.0, on_hold_gap_m), 0.10)

        pol_before_sgd = pol_p
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = S2_HORIZON * N_ENVS
        mb_size = n_total // S3_MINIBATCHES

        kl_vals = []; pl_vals = []; vl_vals = []; agn_vals = []; vgn_vals = []; soft_stopped = False
        for ep_i in range(S3_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(S3_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                agrads, vgrads, am, vloss, agn, vgn, fin = engine["grad_step"](pol_p, val_p, mb)
                kl = float(am["approx_kl"])
                need(bool(fin), f"S3_GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                need(kl <= S3_HARD_KL, f"S3_HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                if kl >= S3_SOFT_KL:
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
        lr_used = lr_actor
        if soft_stopped or mean_kl > S3_TARGET_KL_HI:
            lr_actor = max(S3_LR_ACTOR_MIN, lr_actor * 0.75)
        elif mean_kl < S3_TARGET_KL_LO and not soft_stopped:
            lr_actor = min(S3_LR_ACTOR_MAX, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, adam_updates=adam_updates, lr_actor=lr_used, lr_critic=lr_critic,
            mean_return=mean_ret, explained_var=ev_score,
            on_hold_gap_mm=on_hold_gap_m * 1000.0, pert_hold_gap_mm=pert_hold_gap_m * 1000.0,
            off_min_gap_mm=off_min_gap_m * 1000.0,
            on_dwell_mean=on_dwell_mean, on_ge10_frac=on_ge10,
            pert_dwell_mean=pert_dwell_mean, pert_ge10_frac=pert_ge10,
            off_fp_rate=off_fp_rate,
            on_hold_force_mean_N=float(np.mean(fa_hold_on)) if fa_hold_on.size else 0.0,
            on_hold_force_max_N=float(np.max(fa_max_hold_on)) if fa_max_hold_on.size else 0.0,
            root_drift_mean_m=float(np.mean(np.asarray(traj["root_drift_m"]))),
            tilt_max_deg=float(np.max(np.asarray(traj["tilt_max"]))),
            hard_fail_rate=hard_fail_rate,
            std_arms_mean=float(np.mean(np.exp(np.asarray(pol_p["log_std"])[15:]))),
            policy_loss=float(np.mean(pl_vals)) if pl_vals else 0.0,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            actor_gn=float(np.mean(agn_vals)) if agn_vals else 0.0,
            critic_gn=float(np.mean(vgn_vals)) if vgn_vals else 0.0,
            mean_kl=mean_kl, soft_stopped=soft_stopped, score=score,
        )
        rollout_logs.append(log_row)
        print("CM3_S3_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)

        if score > best_score or best_policy_np is None:
            best_score = score
            best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before_sgd)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    best_rec = save_checkpoint_npz(ckpts_dir / "policy_CM3_S3_BEST.npz", best_policy_np, dict(arch="cm3_s3_cmd_skip", role="BEST", rollout=best_rollout, score=best_score))
    final_rec = save_checkpoint_npz(ckpts_dir / "policy_CM3_S3_FINAL.npz", final_policy_np, dict(arch="cm3_s3_cmd_skip", role="FINAL", rollout=S3_ROLLOUTS, adam=adam_updates))

    # 3. Independent Native CPU MuJoCo 3.2.7 (iterations=50, ls_iterations=20) Evaluation
    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / "policy_CM3_S3_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / "policy_CM3_S3_FINAL.npz", final_rec))

    for role, ckpt_path, ckpt_rec in unique_ckpts:
        pol, _ = load_checkpoint_npz(ckpt_path)
        role_dir = slot / f"cpu_eval_{role.lower()}"
        role_dir.mkdir(mode=0o700)
        ep_rows = []
        for idx_e, spec in enumerate(S3_CPU_EVAL_MODES):
            ep_dir = role_dir / f"episode_{idx_e:02d}"
            ep_dir.mkdir(mode=0o700)
            row = run_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec, s3=True)
            ep_rows.append(row)
            print(f"CM3_S3_CPU_EVAL_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = cpu_eval_disposition(ep_rows, pass_label="CM3_S3_CONTACT_PASS_REVIEW")
        eval_results[role] = dict(checkpoint=ckpt_rec, disposition=disp, episodes=ep_rows)

    overall_disp = (
        "CM3_S3_CONTACT_PASS_REVIEW"
        if any(v["disposition"] == "CM3_S3_CONTACT_PASS_REVIEW" for v in eval_results.values())
        else "HOLD_CM3_CONTACT_PPO"
    )
    report = dict(
        phase=S3_PHASE,
        contract_sha256=s3_contract_sha(),
        lp1_pin=dict(n.CM_LP1_PIN),
        lp1_jax_numpy_max_diff=lp1_parity,
        zero_init_max_abs=zero_init_max,
        actor_np_jx_diff=actor_np_jx_diff,
        solver_parity=parity,
        training_transitions=S3_TRANSITIONS,
        optimizer_updates=adam_updates,
        optimizer_updates_cap=S3_MAX_ADAM,
        rollouts=rollout_logs,
        checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results,
        disposition=overall_disp,
        scientific_acceptance=False,
        continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print("CM3_S3_COMPLETE", json.dumps(dict(disposition=overall_disp, adam=adam_updates, transitions=S3_TRANSITIONS), sort_keys=True), flush=True)


def _make_jax_cm3_s4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff):
    """CM3-S4 pure-JAX engine breaking S3's 21.4 mm standoff wall:
    (1) Fall-only training termination (no lethal episode death on >25 N contact force spikes);
    (2) Causal EMA residual filter (beta=0.40) + gentle std (left arm 0.18 -> min 0.02) + entropy 5e-4;
    (3) Non-penetrating PERTURBED_ON X in [-2.8, +2.5] cm + ON-only approach alpha in 18D cmd_skip;
    (4) Continuous 0->1.5->5.5 N force bridge + 4-ctrl release grace + factorized physical telemetry.
    """
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((int(mj_model.nv),), dtype=jp.float32)
    base_data = mjx.make_data(mj_model).replace(
        qpos=qpos0,
        qvel=qvel0,
        mocap_pos=jp.zeros((1, 3), dtype=jp.float32),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    )
    base_data = mjx.forward(mjx_model, base_data)

    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(S4_RES_CAP_RAD, dtype=jp.float32)
    ema_beta = jp.float32(S4_RES_EMA_BETA)
    center_a0 = jp.asarray(plan["cm2"]["fixture"]["center_A_m"], dtype=jp.float32)
    center_b0 = jp.asarray(plan["cm2"]["fixture"]["center_B_m"], dtype=jp.float32)
    radius_m = float(plan["cm2"]["fixture"]["radius_m"])
    ref_xy = qpos0[:2]
    q0_w, q0_x, q0_y, q0_z = qpos0[3], qpos0[4], qpos0[5], qpos0[6]
    ref_yaw = jp.arctan2(2.0 * (q0_w * q0_z + q0_x * q0_y), 1.0 - 2.0 * (q0_y * q0_y + q0_z * q0_z))
    phase_dt = jp.float32(2.0 * math.pi * 0.02 * n.CM_R1_FREQ)
    no_obj_off = jp.asarray(NO_OBJECT_OFFSET, dtype=jp.float32)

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
        log_std = jp.clip(policy_params["log_std"], S4_LOG_STD_MIN, S4_LOG_STD_MAX)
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

    def s4_app_alpha_jax(t_i, is_on_b):
        t = t_i.astype(jp.float32)
        u_up = jp.clip((t - 15.0) / 40.0, 0.0, 1.0)
        a_up = u_up * u_up * (3.0 - 2.0 * u_up)
        u_dn = jp.clip((127.0 - t) / 32.0, 0.0, 1.0)
        a_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
        val = jp.where(t < 16.0, 0.0, jp.where(t < 56.0, a_up, jp.where(t < 96.0, 1.0, a_dn)))
        return jp.where(is_on_b, val, jp.float32(0.0))

    def hand_gap_jax(d, target_c):
        hc = d.geom_xpos[ids["hand"]]
        ax = d.geom_xmat[ids["hand"]].reshape(3, 3)[:, 2]
        nearest = hc + ax * jp.clip(jp.dot(target_c - hc, ax), -0.025, 0.025)
        return jp.linalg.norm(target_c - nearest) - 0.05 - radius_m

    def build_obs_single(d, mode_id, step_t, phase_v, history, fix_off, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:] - default_pose, d.qvel[6:], history, jp.cos(phase_v), jp.sin(phase_v),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        is_on = (mode_id == MODE_CONTACT_ON) | (mode_id == MODE_PERTURBED_ON)
        in_hold = (step_t >= 64) & (step_t < 96)
        c_bar = jp.stack([(is_on & in_hold).astype(jp.float32), jp.float32(0.0)])
        intent = jp.stack([is_on.astype(jp.float32)])
        on_app = jp.stack([s4_app_alpha_jax(step_t, is_on)])
        target_a = center_a0 + fix_off
        target_b = center_b0 + fix_off
        pelvis_pos = d.site_xpos[ids["imu_site"]]
        hand_pos = d.geom_xpos[ids["hand"]]
        mask_tgt = mode_id == MODE_NO_OBJECT
        p_tgt_loc = jp.where(mask_tgt, jp.zeros(3, dtype=jp.float32), (R.T @ (target_a - pelvis_pos)) / 0.5)
        p_h2t_loc = jp.where(mask_tgt, jp.zeros(3, dtype=jp.float32), (R.T @ (target_a - hand_pos)) / 0.3)
        cue = cue_jax(step_t, ~mask_tgt)
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift = jp.stack([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(S2_HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        actor_obs = jp.concatenate([norm_103, c_bar, intent, on_app, p_tgt_loc, p_h2t_loc, cue, drift, clock])

        if cached_c is None:
            pa, pb, _, unw, sf, fl, fr, _, _ = mjx_pyramidal_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            pa, pb, unw, sf, fl, fr = cached_c
        ga = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d, target_a))
        gb = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d, target_b))
        priv = jp.stack([
            pa / 10.0, pb / 10.0, unw / 10.0, sf / 10.0,
            jp.clip(ga / 0.1, -1.0, 5.0), jp.clip(gb / 0.1, -1.0, 5.0),
            fl / 300.0, fr / 300.0,
        ])
        critic_obs = jp.concatenate([actor_obs, priv])
        return obs_103, actor_obs, critic_obs, dx_l, dy_l, dyaw

    def reset_single(key, mode_id):
        kx, kyz = jax.random.split(key)
        px = jax.random.uniform(kx, (1,), minval=S4_PERTURB_X_RANGE[0], maxval=S4_PERTURB_X_RANGE[1])
        pyz = jax.random.uniform(kyz, (2,), minval=S4_PERTURB_YZ_RANGE[0], maxval=S4_PERTURB_YZ_RANGE[1])
        pert = jp.concatenate([px, pyz])
        fix_off = jp.where(mode_id == MODE_PERTURBED_ON, pert, jp.zeros(3, dtype=jp.float32))
        mocap_p = jp.where(mode_id == MODE_NO_OBJECT, no_obj_off, fix_off)[None, :]
        d = mjx.forward(mjx_model, base_data.replace(mocap_pos=mocap_p))
        phase_v = jp.array([0.0, math.pi], dtype=jp.float32)
        history = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        prev_dq = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        step_t = jp.int32(0)
        obs_103, a_obs, c_obs, _, _, _ = build_obs_single(d, mode_id, step_t, phase_v, history, fix_off)
        return dict(
            data=d, mode_id=mode_id, step_t=step_t, phase=phase_v, history=history,
            prev_dq=prev_dq, fix_off=fix_off, obs_103=obs_103, actor_obs=a_obs, critic_obs=c_obs,
            hold_dwell_cur=jp.int32(0), hold_dwell_max=jp.int32(0),
        )

    def step_single(env_st, init_st, z_29):
        d = env_st["data"]
        mode_id = env_st["mode_id"]
        step_t = env_st["step_t"]
        fix_off = env_st["fix_off"]
        base_raw = lp1_forward(env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_29)
        delta_q = (jp.float32(1.0) - ema_beta) * env_st["prev_dq"] + ema_beta * dq_raw
        target = jp.clip(default_pose + 0.5 * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / 0.5

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur.replace(ctrl=target))
            pa, pb, tp, unw, sf, fl, fr, sup, f_ok = mjx_pyramidal_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim, d_nxt.contact.dist,
                d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jnt_ex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:]), jp.max(d_nxt.qpos[7:] - lim_hi)))
            frc_ex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            finite_s = f_ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (pa, pb, tp, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jnt_ex, frc_ex, finite_s)

        d_post, sub = jax.lax.scan(substep, d, None, length=10)
        pa_s, pb_s, tp_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, fin_s = sub

        f_a_mean = jp.mean(pa_s)
        f_a_max = jp.max(pa_s)
        n_a_ge1 = jp.sum((pa_s >= 1.0).astype(jp.int32))
        f_b_max = jp.max(pb_s)
        unw_max = jp.max(unw_s)
        self_max = jp.max(sf_s)
        tot_max = jp.max(tp_s)
        sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s)
        tilt_max = jp.max(tilt_s)
        jex_max = jp.max(jex_s)
        all_fin = jp.all(fin_s)

        target_a = center_a0 + fix_off
        mask_tgt = mode_id == MODE_NO_OBJECT
        gap_a = jp.where(mask_tgt, jp.float32(0.5), hand_gap_jax(d_post, target_a))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))

        is_on = (mode_id == MODE_CONTACT_ON) | (mode_id == MODE_PERTURBED_ON)
        is_off = mode_id == MODE_CONTACT_OFF
        in_app = (step_t >= 16) & (step_t < 64)
        in_hold = (step_t >= 64) & (step_t < 96)
        all_ge1 = (n_a_ge1 >= 10).astype(jp.float32)
        any_ge1 = (n_a_ge1 > 0).astype(jp.float32)

        dwell_cur = jp.where(in_hold & (n_a_ge1 >= 10), env_st["hold_dwell_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["hold_dwell_cur"]))
        dwell_max = jp.maximum(env_st["hold_dwell_max"], dwell_cur)

        g_ref = 0.035 - 0.032 * jp.clip((step_t.astype(jp.float32) - 16.0) / 38.0, 0.0, 1.0)
        r_on_app = (
            2.0 * (1.0 - jp.clip(jp.maximum(0.0, gap_a) / 0.12, 0.0, 1.0))
            + 2.0 * jp.exp(-jp.abs(gap_a - g_ref) / 0.025)
            - 2.0 * jp.maximum(0.0, f_a_max - 10.0) / 10.0
        )
        r_on_hold = (
            2.5 * (1.0 - jp.clip(jp.maximum(0.0, gap_a) / 0.12, 0.0, 1.0))
            + 2.5 * jp.exp(-jp.maximum(0.0, gap_a) / 0.015)
            + 1.0 * jp.clip(f_a_mean / 1.5, 0.0, 1.0)
            + 3.0 * (n_a_ge1.astype(jp.float32) / 10.0)
            + 3.0 * all_ge1
            + 2.0 * jp.exp(-((f_a_mean - 5.5) / 3.0) ** 2) * any_ge1
            + 0.25 * jp.minimum(dwell_cur.astype(jp.float32), 16.0) * all_ge1
            - 2.5 * jp.maximum(0.0, tot_max - 14.0) / 6.0
        )
        pen_idle = (step_t < 16) | (step_t >= 100)
        r_on_idle = 1.0 * jp.clip(gap_a / 0.020, 0.0, 1.0) - 2.0 * (pen_idle & (f_a_max >= 0.5)).astype(jp.float32)
        r_on = jp.where(in_app, r_on_app, jp.where(in_hold, r_on_hold, r_on_idle))

        r_off = (
            1.5 * jp.clip(gap_a / 0.025, 0.0, 1.0)
            - 3.0 * (f_a_max >= 0.2).astype(jp.float32)
            - 5.0 * (f_a_max >= 1.0).astype(jp.float32)
        )
        r_no = 1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * jp.mean(delta_q * delta_q)
        r_contact = jp.where(is_on, r_on, jp.where(is_off, r_off, r_no))

        r_stab = (
            1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025))
            + 0.8 * jp.exp(-((tilt_max / 10.0) ** 2))
            + 0.3 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.4 * (sup_min >= 2).astype(jp.float32)
            - 1.5 * slip_rmse
            - 0.04 * jp.sum((delta_q - env_st["prev_dq"]) ** 2)
            - 0.005 * jp.sum(delta_q * delta_q)
        )
        # Fall/NaN-only hard termination during stochastic training (no lethal contact-spike cliff)
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0)
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32)
            - 8.0 * (f_b_max >= 0.5).astype(jp.float32)
            - 8.0 * (self_max >= 0.5).astype(jp.float32)
            - 6.0 * (tot_max > 20.0).astype(jp.float32)
            - 4.0 * jp.clip((tot_max - 20.0) / 20.0, 0.0, 2.0)
            - 12.0 * ((rz_min < 0.55) | (tilt_max > 35.0)).astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32)
        )
        reward = jp.where(all_fin, r_contact + r_stab + r_safe, jp.float32(-20.0))

        next_t = step_t + jp.int32(1)
        truncated = (~hard_fail) & (next_t >= S2_HORIZON)
        terminated = hard_fail
        done = terminated | truncated

        next_phase = jp.fmod(env_st["phase"] + phase_dt + jp.float32(math.pi), jp.float32(2.0 * math.pi)) - jp.float32(math.pi)
        cached_c = (pa_s[-1], pb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        n_obs103, n_aobs, n_cobs, _, _, _ = build_obs_single(d_post, mode_id, next_t, next_phase, effective, fix_off, cached_c=cached_c)
        cont_st = dict(
            data=d_post, mode_id=mode_id, step_t=next_t, phase=next_phase, history=effective,
            prev_dq=delta_q, fix_off=fix_off, obs_103=n_obs103, actor_obs=n_aobs, critic_obs=n_cobs,
            hold_dwell_cur=dwell_cur, hold_dwell_max=dwell_max,
        )
        next_st = jax.tree_util.tree_map(lambda a, b_: a if isinstance(a, np.ndarray) else jp.where(done, a, b_), init_st, cont_st)
        info = dict(
            reward=reward, terminated=terminated.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), gap_a=gap_a, f_a_mean=f_a_mean, f_a_max=f_a_max,
            tot_over20=(tot_max > 20.0).astype(jp.float32),
            unw_hit=(unw_max >= 1.0).astype(jp.float32),
            self_hit=(self_max >= 1.0).astype(jp.float32),
            all_ge1=all_ge1, any_ge1=any_ge1,
            off_fp=(is_off & (f_a_max >= 1.0)).astype(jp.float32),
            root_drift_m=jp.sqrt(dx_l * dx_l + dy_l * dy_l), tilt_max=tilt_max,
            hold_dwell_max=dwell_max.astype(jp.float32), all_fin=all_fin.astype(jp.float32),
        )
        return next_st, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0)))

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
                    in_hold=info["in_hold"], gap_a=info["gap_a"], f_a_mean=info["f_a_mean"],
                    f_a_max=info["f_a_max"], tot_over20=info["tot_over20"],
                    unw_hit=info["unw_hit"], self_hit=info["self_hit"],
                    all_ge1=info["all_ge1"], any_ge1=info["any_ge1"], off_fp=info["off_fp"],
                    root_drift_m=info["root_drift_m"], tilt_max=info["tilt_max"],
                    hold_dwell_max=info["hold_dwell_max"], all_fin=info["all_fin"],
                )
                return (nxt, k), row

            (st_end, _), traj = jax.lax.scan(tick, (init_st, key), None, length=steps)
            boot_v = critic_val(params["value"], st_end["critic_obs"])
            return st_end, traj, boot_v
        return collect

    @jax.jit
    def compute_gae_s4(rewards, values, boot_v, terminated, truncated):
        scaled_r = rewards * jp.float32(S4_REWARD_SCALE)
        next_vals = jp.concatenate([values[1:], boot_v[None, :]], axis=0)

        def body(last_gae, xs):
            r, v, nv, tm, tr = xs
            non_done = (1.0 - tm) * (1.0 - tr)
            delta = r + GAMMA * nv * non_done - v
            gae = delta + GAMMA * GAE_LAMBDA * non_done * last_gae
            return gae, gae

        _, adv = jax.lax.scan(body, jp.zeros_like(boot_v), (scaled_r, values, next_vals, terminated, truncated), reverse=True)
        return adv + values, adv

    tx_actor = optax.chain(optax.clip_by_global_norm(S4_ACTOR_GRAD_NORM), optax.scale_by_adam())
    tx_critic = optax.chain(optax.clip_by_global_norm(S4_CRITIC_GRAD_NORM), optax.scale_by_adam())

    def actor_loss_fn(pol_params, batch):
        mu, ls = actor_dist(pol_params, batch["actor_obs"])
        lp = gaussian_log_prob(batch["z"], mu, ls)
        logratio = lp - batch["old_lp"]
        ratio = jp.exp(logratio)
        adv = batch["adv"]
        adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)
        pl = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv))
        ent = jp.mean(jp.sum(ls + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1))
        loss = pl - S4_ENTROPY_COEF * ent
        approx_kl = jp.mean(jp.expm1(logratio) - logratio)
        clip_frac = jp.mean((jp.abs(ratio - 1.0) > CLIP_EPS).astype(jp.float32))
        return loss, dict(
            policy_loss=pl, entropy=ent, approx_kl=approx_kl, clip_frac=clip_frac,
            log_std_min=jp.min(ls), log_std_max=jp.max(ls),
        )

    def critic_loss_fn(val_params, batch):
        val = critic_val(val_params, batch["critic_obs"])
        return S4_VALUE_COEF * jp.mean((val - batch["ret"]) ** 2)

    @jax.jit
    def s4_grad_step(pol_params, val_params, batch):
        (aloss, am), agrads = jax.value_and_grad(actor_loss_fn, has_aux=True)(pol_params, batch)
        vloss, vgrads = jax.value_and_grad(critic_loss_fn)(val_params, batch)
        agn = optax.global_norm(agrads)
        vgn = optax.global_norm(vgrads)
        afin = jp.all(jp.isfinite(aloss)) & jp.isfinite(agn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(agrads)]))
        vfin = jp.all(jp.isfinite(vloss)) & jp.isfinite(vgn) & jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(vgrads)]))
        return agrads, vgrads, am, vloss, agn, vgn, afin & vfin

    @jax.jit
    def s4_apply_adam(pol_params, val_params, opt_a, opt_c, agrads, vgrads, lr_a, lr_c):
        ua, nxt_oa = tx_actor.update(agrads, opt_a)
        ua = jax.tree_util.tree_map(lambda u: -lr_a * u, ua)
        nxt_p = optax.apply_updates(pol_params, ua)
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], S4_LOG_STD_MIN, S4_LOG_STD_MAX))
        uc, nxt_oc = tx_critic.update(vgrads, opt_c)
        uc = jax.tree_util.tree_map(lambda u: -lr_c * u, uc)
        nxt_v = optax.apply_updates(val_params, uc)
        return nxt_p, nxt_v, nxt_oa, nxt_oc

    @jax.jit
    def mjx_single_substep(d, ctrl):
        d_n = mjx.step(mjx_model, d.replace(ctrl=ctrl))
        pa, pb, tp, unw, sf, fl, fr, sup, f_ok = mjx_pyramidal_contacts(
            jp, d_n.contact.geom, d_n.contact.efc_address, d_n.contact.dim, d_n.contact.dist,
            d_n.contact.includemargin, d_n.efc_force,
            ids["part_a"], ids["part_b"], ids["hand"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d_n, pa, pb, tp, unw, sf, fl, fr, sup, f_ok

    return dict(
        base_data=base_data, reset_batch=reset_batch, make_collector=make_collector,
        compute_gae_s4=compute_gae_s4, grad_step=s4_grad_step, apply_adam=s4_apply_adam,
        tx_actor=tx_actor, tx_critic=tx_critic, lp1_forward=jax.jit(lp1_forward),
        actor_dist=jax.jit(actor_dist), mjx_single_substep=mjx_single_substep,
    )


def _run_s4_worker(args, plan, slot, jax, jp, optax, lp1_mat):
    """Execute CM3-S4 preflight + 60-rollout smooth-EMA ContactMimic PPO + independent CPU iter=50 eval."""
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_training_model(
        args, plan, work_dir, solver_iter=S4_MJX_SOLVER_ITER, solver_ls_iter=S4_MJX_SOLVER_LS_ITER
    )
    engine = _make_jax_cm3_s4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff)

    params_np = init_s4_params_np(seed=26021804)
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes = jp.asarray(make_mode_assignment(N_ENVS, fractions=S4_MODE_FRACTIONS), dtype=jp.int32)
    key = jax.random.PRNGKey(26021804)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes)
    jax.block_until_ready(init_st)

    # 1. Fail-closed preflight checks (0 Adam updates)
    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "S4_LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _ = cm3_s4_actor_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    zero_init_max = float(np.max(np.abs(np.asarray(mu0_jx))))
    actor_np_jx_diff = float(np.max(np.abs(np.asarray(mu0_jx) - mu0_np)))
    need(zero_init_max == 0.0 and actor_np_jx_diff < 1e-6, "S4_ZERO_INIT_AND_PARITY")

    parity = _run_solver_parity_check(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim)
    n.write_new(slot / "solver_parity.json", parity)
    print("CM3_S4_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "S4_SOLVER_PARITY_FAIL")

    # 2. Bounded 60-rollout smooth ContactMimic PPO
    collector = engine["make_collector"](S2_HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_actor = float(S4_LR_ACTOR_INIT)
    lr_critic = float(S4_LR_CRITIC)
    rollout_logs = []
    best_score = -1e9
    best_policy_np = None
    best_rollout = -1
    modes_np = np.asarray(modes)
    on_mask = modes_np == MODE_CONTACT_ON
    off_mask = modes_np == MODE_CONTACT_OFF
    pert_mask = modes_np == MODE_PERTURBED_ON

    for r_idx in range(1, S4_ROLLOUTS + 1):
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"S4_NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae_s4"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))

        rew_np = np.asarray(traj["reward"])
        dwell_np = np.asarray(traj["hold_dwell_max"][-1])
        off_fp_np = np.sum(np.asarray(traj["off_fp"]), axis=0)
        fall_rate = float(np.mean(np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5))
        unw_rate = float(np.mean(np.sum(np.asarray(traj["unw_hit"]), axis=0) > 0.5))
        self_rate = float(np.mean(np.sum(np.asarray(traj["self_hit"]), axis=0) > 0.5))
        on_over20_frac = float(np.mean(np.sum(np.asarray(traj["tot_over20"])[:, on_mask], axis=0) > 0.5))
        in_hold_np = np.asarray(traj["in_hold"]) > 0.5
        gap_np = np.asarray(traj["gap_a"])
        fa_mean_np = np.asarray(traj["f_a_mean"])
        fa_max_np = np.asarray(traj["f_a_max"])
        any_ge1_np = np.asarray(traj["any_ge1"])

        on_hold_gap_m = float(np.mean(gap_np[:, on_mask][in_hold_np[:, on_mask]]))
        pert_hold_gap_m = float(np.mean(gap_np[:, pert_mask][in_hold_np[:, pert_mask]]))
        off_min_gap_m = float(np.mean(np.min(gap_np[:, off_mask], axis=0)))
        on_touch_frac = float(np.mean(np.sum(any_ge1_np[:, on_mask] * in_hold_np[:, on_mask], axis=0) > 0.5))
        fa_hold_on = fa_mean_np[:, on_mask][in_hold_np[:, on_mask]]
        fa_max_hold_on = fa_max_np[:, on_mask][in_hold_np[:, on_mask]]
        on_dwell_mean = float(np.mean(dwell_np[on_mask]))
        on_ge10 = float(np.mean(dwell_np[on_mask] >= 10.0))
        pert_dwell_mean = float(np.mean(dwell_np[pert_mask]))
        pert_ge10 = float(np.mean(dwell_np[pert_mask] >= 10.0))
        off_fp_rate = float(np.mean(off_fp_np[off_mask] > 0.0))
        mean_ret = float(np.mean(np.sum(rew_np, axis=0)))
        score = (
            3.0 * on_ge10 + 1.0 * pert_ge10 + 0.08 * on_dwell_mean + 0.02 * pert_dwell_mean
            - 3.0 * off_fp_rate - 3.0 * on_over20_frac - 2.0 * min(max(0.0, on_hold_gap_m), 0.10)
        )

        pol_before_sgd = pol_p
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = S2_HORIZON * N_ENVS
        mb_size = n_total // S4_MINIBATCHES

        kl_vals = []; pl_vals = []; vl_vals = []; agn_vals = []; vgn_vals = []; soft_stopped = False
        for ep_i in range(S4_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(S4_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                agrads, vgrads, am, vloss, agn, vgn, fin = engine["grad_step"](pol_p, val_p, mb)
                kl = float(am["approx_kl"])
                need(bool(fin), f"S4_GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                need(kl <= S4_HARD_KL, f"S4_HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                if kl >= S4_SOFT_KL:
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
        lr_used = lr_actor
        if soft_stopped or mean_kl > S4_TARGET_KL_HI:
            lr_actor = max(S4_LR_ACTOR_MIN, lr_actor * 0.75)
        elif mean_kl < S4_TARGET_KL_LO and not soft_stopped:
            lr_actor = min(S4_LR_ACTOR_MAX, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, adam_updates=adam_updates, lr_actor=lr_used, lr_critic=lr_critic,
            mean_return=mean_ret, explained_var=ev_score,
            on_hold_gap_mm=on_hold_gap_m * 1000.0, pert_hold_gap_mm=pert_hold_gap_m * 1000.0,
            off_min_gap_mm=off_min_gap_m * 1000.0,
            on_touch_frac=on_touch_frac, on_over20_frac=on_over20_frac,
            on_dwell_mean=on_dwell_mean, on_ge10_frac=on_ge10,
            pert_dwell_mean=pert_dwell_mean, pert_ge10_frac=pert_ge10,
            off_fp_rate=off_fp_rate,
            on_hold_force_mean_N=float(np.mean(fa_hold_on)) if fa_hold_on.size else 0.0,
            on_hold_force_max_N=float(np.max(fa_max_hold_on)) if fa_max_hold_on.size else 0.0,
            root_drift_mean_m=float(np.mean(np.asarray(traj["root_drift_m"]))),
            tilt_max_deg=float(np.max(np.asarray(traj["tilt_max"]))),
            fall_rate=fall_rate, unw_rate=unw_rate, self_rate=self_rate,
            std_larm_mean=float(np.mean(np.exp(np.asarray(pol_p["log_std"])[15:22]))),
            policy_loss=float(np.mean(pl_vals)) if pl_vals else 0.0,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            actor_gn=float(np.mean(agn_vals)) if agn_vals else 0.0,
            critic_gn=float(np.mean(vgn_vals)) if vgn_vals else 0.0,
            mean_kl=mean_kl, soft_stopped=soft_stopped, score=score,
        )
        rollout_logs.append(log_row)
        print("CM3_S4_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)

        if score > best_score or best_policy_np is None:
            best_score = score
            best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before_sgd)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    best_rec = save_checkpoint_npz(ckpts_dir / "policy_CM3_S4_BEST.npz", best_policy_np, dict(arch="cm3_s4_cmd_skip", role="BEST", rollout=best_rollout, score=best_score))
    final_rec = save_checkpoint_npz(ckpts_dir / "policy_CM3_S4_FINAL.npz", final_policy_np, dict(arch="cm3_s4_cmd_skip", role="FINAL", rollout=S4_ROLLOUTS, adam=adam_updates))

    # 3. Independent Native CPU MuJoCo 3.2.7 (iterations=50, ls_iterations=20) Evaluation
    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / "policy_CM3_S4_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / "policy_CM3_S4_FINAL.npz", final_rec))

    for role, ckpt_path, ckpt_rec in unique_ckpts:
        pol, _ = load_checkpoint_npz(ckpt_path)
        role_dir = slot / f"cpu_eval_{role.lower()}"
        role_dir.mkdir(mode=0o700)
        ep_rows = []
        for idx_e, spec in enumerate(S3_CPU_EVAL_MODES):
            ep_dir = role_dir / f"episode_{idx_e:02d}"
            ep_dir.mkdir(mode=0o700)
            row = run_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec, s4=True)
            ep_rows.append(row)
            print(f"CM3_S4_CPU_EVAL_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = cpu_eval_disposition(ep_rows, pass_label="CM3_S4_CONTACT_PASS_REVIEW")
        eval_results[role] = dict(checkpoint=ckpt_rec, disposition=disp, episodes=ep_rows)

    overall_disp = (
        "CM3_S4_CONTACT_PASS_REVIEW"
        if any(v["disposition"] == "CM3_S4_CONTACT_PASS_REVIEW" for v in eval_results.values())
        else "HOLD_CM3_CONTACT_PPO"
    )
    report = dict(
        phase=S4_PHASE,
        contract_sha256=s4_contract_sha(),
        lp1_pin=dict(n.CM_LP1_PIN),
        lp1_jax_numpy_max_diff=lp1_parity,
        zero_init_max_abs=zero_init_max,
        actor_np_jx_diff=actor_np_jx_diff,
        solver_parity=parity,
        training_transitions=S4_TRANSITIONS,
        optimizer_updates=adam_updates,
        optimizer_updates_cap=S4_MAX_ADAM,
        rollouts=rollout_logs,
        checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results,
        disposition=overall_disp,
        scientific_acceptance=False,
        continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print("CM3_S4_COMPLETE", json.dumps(dict(disposition=overall_disp, adam=adam_updates, transitions=S4_TRANSITIONS), sort_keys=True), flush=True)


def run_worker(args, plan):
    """Execute authenticated CM3-S1 (0 SGD preflight), CM3-S2, CM3-S3, or CM3-S4 (PPO pilot + CPU eval)."""
    phase = args.phase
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

    _bootstrap_nvcc()
    import jax
    import jax.numpy as jp
    import optax

    lp1_mat = _load_lp1_raw(args)
    if phase == S3_PHASE:
        return _run_s3_worker(args, plan, slot, jax, jp, optax, lp1_mat)
    if phase == S4_PHASE:
        return _run_s4_worker(args, plan, slot, jax, jp, optax, lp1_mat)
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_training_model(args, plan, work_dir)
    engine = _make_jax_cm3_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff)

    # 1. Zero-init identity check: JAX vs NumPy LP1 & zero-residual CM3
    params_np = init_residual_params_np(seed=26021801)
    params = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np)
    modes = jp.asarray(make_mode_assignment(N_ENVS), dtype=jp.int32)
    key = jax.random.PRNGKey(26021801)
    key, k_rst = jax.random.split(key)
    env_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes)
    jax.block_until_ready(env_st)

    obs0_np = np.asarray(env_st["obs_103"][0])
    lp1_np = lp1_mat["act"](obs0_np)
    lp1_jx = np.asarray(engine["lp1_forward"](env_st["obs_103"][0]))
    lp1_parity = float(np.max(np.abs(lp1_np - lp1_jx)))
    need(lp1_parity < 1e-5, "LP1_JAX_NUMPY_PARITY")

    mu0, _ = engine["actor_dist"](params["policy"], env_st["actor_obs"][0])
    zero_init_max = float(np.max(np.abs(np.asarray(mu0))))
    need(zero_init_max == 0.0, "ZERO_INIT_IDENTITY")

    # 2. Solver parity check (always run in S1; logged in both S1 and S2)
    parity = _run_solver_parity_check(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim)
    n.write_new(slot / "solver_parity.json", parity)
    print("CM3_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    if phase == S1_PHASE:
        collector = engine["make_collector"](S1_STEPS)
        key, k_col = jax.random.split(key)
        env_st, traj, boot_v = collector(params, env_st, k_col)
        jax.block_until_ready(traj)
        all_fin = bool(np.all(np.asarray(traj["all_fin"]) > 0.5))
        need(all_fin, "S1_TRAJ_NONFINITE")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        batch = dict(
            actor_obs=flat(traj["actor_obs"])[:16384],
            critic_obs=flat(traj["critic_obs"])[:16384],
            z=flat(traj["z"])[:16384],
            old_lp=flat(traj["old_lp"])[:16384],
            ret=flat(ret)[:16384],
            adv=flat(adv)[:16384],
        )
        grads, metrics, gn, fin, ch_norms = engine["grad_step"](params, batch)
        jax.block_until_ready(grads)
        need(bool(fin) and float(gn) > 0.0, "S1_GRAD_FINITE")
        ch = np.asarray(ch_norms)
        modes_np = np.asarray(modes)
        rew_np = np.asarray(traj["reward"])  # (T, N)
        report = dict(
            phase=S1_PHASE,
            contract_sha256=s1_contract_sha(),
            lp1_jax_numpy_max_diff=lp1_parity,
            zero_init_max_abs=zero_init_max,
            solver_parity=parity,
            charged_controls=S1_CONTROLS,
            actual_controls=S1_CONTROLS,
            optimizer_updates=0,
            training_transitions=0,
            mode_counts={MODE_NAMES[i]: int(np.sum(modes_np == i)) for i in range(4)},
            mode_mean_return={MODE_NAMES[i]: float(np.mean(np.sum(rew_np[:, modes_np == i], axis=0))) for i in range(4)},
            dry_grad_norm=float(gn),
            dry_grad_finite=bool(fin),
            dry_grad_leg_mean=float(np.mean(ch[:12])),
            dry_grad_waist_mean=float(np.mean(ch[12:15])),
            dry_grad_arm_mean=float(np.mean(ch[15:])),
            dry_metrics={k: float(v) for k, v in metrics.items()},
            disposition="CM3_S1_PREFLIGHT_PASS",
            scientific_acceptance=False,
            continuation_authorized=False,
        )
        n.write_new(slot / "evaluation.json", report)
        print("CM3_S1_COMPLETE", json.dumps(report, sort_keys=True), flush=True)
        return

    # ---------------- CM3-S2 Bounded ContactMimic PPO Pilot ----------------
    need(phase == S2_PHASE, "EXPECTED_S2")
    collector = engine["make_collector"](S2_HORIZON)
    opt_st = engine["tx"].init(params)
    adam_updates = 0
    rollout_logs = []
    best_score = -1e9
    best_policy_np = None
    best_rollout = -1
    modes_np = np.asarray(modes)
    on_mask = (modes_np == MODE_CONTACT_ON)
    off_mask = (modes_np == MODE_CONTACT_OFF)
    pert_mask = (modes_np == MODE_PERTURBED_ON)

    for r_idx in range(1, S2_ROLLOUTS + 1):
        # Fresh synchronized start at t=0 for every rollout with randomized perturbations
        key, k_r, k_c = jax.random.split(key, 3)
        env_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes)
        env_st, traj, boot_v = collector(params, env_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"S2_NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        # Rollout metrics before SGD
        rew_np = np.asarray(traj["reward"])
        dwell_np = np.asarray(traj["hold_dwell_max"][-1])
        off_fp_np = np.sum(np.asarray(traj["off_fp"]), axis=0)
        in_hold_np = np.asarray(traj["in_hold"]) > 0.5
        fa_hold_on = np.asarray(traj["f_a_mean"])[:, on_mask][in_hold_np[:, on_mask]]
        on_ge10 = float(np.mean(dwell_np[on_mask] >= 10.0))
        pert_ge10 = float(np.mean(dwell_np[pert_mask] >= 10.0))
        off_fp_rate = float(np.mean(off_fp_np[off_mask] > 0.0))
        mean_ret = float(np.mean(np.sum(rew_np, axis=0)))
        score = on_ge10 - 2.0 * off_fp_rate + 0.3 * pert_ge10 + 1e-4 * mean_ret

        # Flatten (T, N) -> (T*N,) for PPO minibatches
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = S2_HORIZON * N_ENVS
        mb_size = n_total // S2_MINIBATCHES
        frac = (r_idx - 1) / max(1, S2_ROLLOUTS - 1)
        lr_cur = float(LR_FINAL + 0.5 * (LR_INIT - LR_FINAL) * (1.0 + math.cos(math.pi * frac)))

        kl_vals = []; loss_vals = []; gn_vals = []; soft_stopped = False
        pol_before_sgd = params["policy"]
        for ep_i in range(S2_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(S2_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                grads, metrics, gn, fin, _ = engine["grad_step"](params, mb)
                kl = float(metrics["approx_kl"])
                need(bool(fin), f"S2_GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                need(kl <= HARD_KL, f"S2_HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                if kl >= SOFT_KL:
                    soft_stopped = True
                    break
                params, opt_st = engine["apply_adam"](params, opt_st, grads, jp.float32(lr_cur))
                adam_updates += 1
                kl_vals.append(kl); loss_vals.append(float(metrics["loss"])); gn_vals.append(float(gn))
            if soft_stopped:
                break

        log_row = dict(
            rollout=r_idx,
            adam_updates=adam_updates,
            lr=lr_cur,
            mean_return=mean_ret,
            on_dwell_mean=float(np.mean(dwell_np[on_mask])),
            on_ge10_frac=on_ge10,
            pert_dwell_mean=float(np.mean(dwell_np[pert_mask])),
            pert_ge10_frac=pert_ge10,
            off_fp_rate=off_fp_rate,
            on_hold_force_mean_N=float(np.mean(fa_hold_on)) if fa_hold_on.size else 0.0,
            root_drift_mean_m=float(np.mean(np.asarray(traj["root_drift_m"]))),
            tilt_max_deg=float(np.max(np.asarray(traj["tilt_max"]))),
            mean_loss=float(np.mean(loss_vals)) if loss_vals else 0.0,
            mean_kl=float(np.mean(kl_vals)) if kl_vals else 0.0,
            mean_grad_norm=float(np.mean(gn_vals)) if gn_vals else 0.0,
            soft_stopped=soft_stopped,
            score=score,
        )
        rollout_logs.append(log_row)
        print("CM3_S2_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)

        if score > best_score or best_policy_np is None:
            best_score = score
            best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before_sgd)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), params["policy"])
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    best_rec = save_checkpoint_npz(ckpts_dir / "policy_CM3_BEST.npz", best_policy_np, dict(role="BEST", rollout=best_rollout, score=best_score))
    final_rec = save_checkpoint_npz(ckpts_dir / "policy_CM3_FINAL.npz", final_policy_np, dict(role="FINAL", rollout=S2_ROLLOUTS, adam=adam_updates))

    # Independent Native CPU MuJoCo 3.2.7 (iterations=50, ls_iterations=20) Evaluation on unique checkpoints
    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / "policy_CM3_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / "policy_CM3_FINAL.npz", final_rec))

    for role, ckpt_path, ckpt_rec in unique_ckpts:
        pol, _ = load_checkpoint_npz(ckpt_path)
        role_dir = slot / f"cpu_eval_{role.lower()}"
        role_dir.mkdir(mode=0o700)
        ep_rows = []
        for idx_e, spec in enumerate(CPU_EVAL_MODES):
            ep_dir = role_dir / f"episode_{idx_e:02d}"
            ep_dir.mkdir(mode=0o700)
            row = run_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec)
            ep_rows.append(row)
            print(f"CM3_CPU_EVAL_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = cpu_eval_disposition(ep_rows)
        eval_results[role] = dict(checkpoint=ckpt_rec, disposition=disp, episodes=ep_rows)

    overall_disp = (
        "CM3_S2_CONTACT_PASS_REVIEW"
        if any(v["disposition"] == "CM3_S2_CONTACT_PASS_REVIEW" for v in eval_results.values())
        else "HOLD_CM3_CONTACT_PPO"
    )
    report = dict(
        phase=S2_PHASE,
        contract_sha256=s2_contract_sha(),
        lp1_pin=dict(n.CM_LP1_PIN),
        lp1_jax_numpy_max_diff=lp1_parity,
        zero_init_max_abs=zero_init_max,
        solver_parity=parity,
        training_transitions=S2_TRANSITIONS,
        optimizer_updates=adam_updates,
        optimizer_updates_cap=S2_MAX_ADAM,
        rollouts=rollout_logs,
        checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results,
        disposition=overall_disp,
        scientific_acceptance=False,
        continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print("CM3_S2_COMPLETE", json.dumps(dict(disposition=overall_disp, adam=adam_updates, transitions=S2_TRANSITIONS), sort_keys=True), flush=True)


# ---------------------------------------------------------------------------
# Admission, Supervisor, and CLI (host-only until authenticated worker launch)
# ---------------------------------------------------------------------------

def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = _load_lp1_raw(args)
    c = (
        s1_contract() if args.phase == S1_PHASE
        else s2_contract() if args.phase == S2_PHASE
        else s3_contract() if args.phase == S3_PHASE
        else s4_contract()
    )
    dl = (
        S1_DEADLINE if args.phase == S1_PHASE
        else S2_DEADLINE if args.phase == S2_PHASE
        else S3_DEADLINE if args.phase == S3_PHASE
        else S4_DEADLINE
    )
    return dict(
        schema="IARL_CM3_ADMISSION_1",
        phase=args.phase,
        head=args.expected_head,
        host_sha256=phase_sha(args.phase),
        source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"],
        lp1_receipt=lp1_mat["receipt"],
        backend_contract=c,
        gpu_memory_cap_mib=GPU_CAP,
        wall_seconds=dl,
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
        phase=phase, head=args.expected_head, nonce=nonce, host_sha256=phase_sha(phase),
        permission=args.approve,
    ))
    n.write_new(slot / "admission.json", material)

    deadline = (
        S1_DEADLINE if phase == S1_PHASE
        else S2_DEADLINE if phase == S2_PHASE
        else S3_DEADLINE if phase == S3_PHASE
        else S4_DEADLINE
    )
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
            sys.executable, "-B", "-m", "research.cmul.cm3", "worker", phase,
            "--expected-head", args.expected_head,
            "--output-root", str(args.output_root),
            "--d1", str(args.d1),
            "--playground", str(args.playground),
            "--lp1-policy", str(args.lp1_policy),
        ]
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < deadline, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None:
                    gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM3_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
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
    ap.add_argument("phase", choices=(S1_PHASE, S2_PHASE, S3_PHASE, S4_PHASE))
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--output-root", type=Path, default=Path("/data/nguyenbui/iarl"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--approve")
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "output_root"):
        setattr(args, nm, getattr(args, nm).absolute())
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
