"""CM5-A Direct 29-DOF ContactMimic Wipe Whiteboard (`cm5-wipe-v4`, Table 1 Row 1).

True ContactMimic whole-body architecture — NO frozen locomotion base (LP1) fight:
  1. Direct 29-DOF PD policy centered on a SINGLE shared 16-knot Whole-Body IK oval
     reference trajectory (`q_target = clip(q_ref(t) + res_cap * dq_ema, jnt_lo, jnt_hi)`).
     `q_ref(t)` is 100% identical for WIPE_ON, WIPE_OFF, PERTURBED_ON/OFF, and NO_OBJECT,
     placing the palm-mounted foam eraser flat (`palm_align in [0.992, 1.000]`,
     `lead_hand >= +2.00 cm`, `lead_forearm >= +8.20 cm`, `yz_rmse = 0.16 cm`) along a
     `51.6 cm` chest-height oval (`x_surf = 0.350 m`, `y = -0.21 +- 0.10 m`,
     `z = 1.02 +- 0.065 m`), with ZERO torso/thigh self-clipping across ALL 129 frames
     and ALL depths (`NEAR_OFF` to `FAR_PERT`) and non-penetrating `+0.62..+4.5 cm` air
     clearance even at worst-case `NEAR_PERT (-2.5 cm)` for clean RSI initialization.
  2. Reference State Initialization (RSI): 50% of active training envs initialize across
     the raise / oval-wiping cycle (`t_0 in [10, 100)`) on `(qpos_ref[t_0], qvel_ref[t_0])`
     so flat-palm frictional board contact starts in Rollout 1, while 50% run full
     `t = 0 -> 128` episodes (used cleanly for telemetry and BEST checkpoint selection).
  3. Clean ContactMimic Table 6 reward: whole-body tracking (`r_track`, split body vs arm)
     + binary contact command following (`r_contact`, `6.5 N` sliding vs `6.5 cm` hover)
     + bounded safety/smoothness regularization (`r_reg`).
  4. Shared 50 Hz `q_target` Embodiment Contract & live `WIPE_HANDSHAKE_LP1` CPU eval test:
     starts and ends at `default_pose` (`knees_bent`), verifying seamless composition with
     frozen LP1 (`LP1 20 steps -> 8-step blend -> V4 Wipe -> 8-step blend -> LP1 32 steps`).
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
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import cm5_wipe as cm5w
from research.cmul import host_audit as h
from research.cmul import native_eval as n

CM5_WIPE_V4_PHASE = "cm5-wipe-v4"
CM5_WIPE_V4_PERMISSION = "CM5_WIPE_V4_DIRECT_8M_4096SGD"
CM5_WIPE_V3_S2_ARCHIVE_SHA = "fb94142c7fab64fac9a5e28a7f37ca4fdb6b36439083b9d934c63826d60fe524"

# Ergonomic chest-height whiteboard geometry (`x_surf = 0.350 m`, zero torso/hand clipping
# across ALL 7 depths from `NEAR_OFF` 0.265 m to `FAR_PERT` 0.375 m):
BOARD_V4_HALF_SIZE = np.array([0.015, 0.320, 0.240], dtype=np.float64)
BOARD_V4_NOM_CENTER = np.array([0.365, -0.210, 1.020], dtype=np.float64)
BOARD_V4_X_SURF_NOM = round(float(BOARD_V4_NOM_CENTER[0] - BOARD_V4_HALF_SIZE[0]), 6)  # 0.350 m
BOARD_FRICTION_MU = float(cm5w.BOARD_FRICTION_MU)  # 0.45
BOARD_V4_SOLREF = str(cm5w.WIPE_V3_SOLREF)         # "0.05 1.0"
BOARD_NO_OBJECT_X = float(cm5w.BOARD_NO_OBJECT_X)  # 10.0

# Palm-mounted zero-mass foam eraser & stiff overdamped wrist PD (identical to proven V3 R2 parity XML)
ERASER_V4_POS = cm5w.WIPE_V3_ERASER_POS.copy()
ERASER_V4_HALF = cm5w.WIPE_V3_ERASER_HALF.copy()
WRIST_V4_KP = float(cm5w.WIPE_V3_WRIST_KP)            # 16.0
WRIST_V4_DAMPING = float(cm5w.WIPE_V3_WRIST_DAMPING)  # 1.0

# Smooth 128-control (2.56 s) wiping schedule:
#   [0..6) standing handshake -> [6..32) 0.52 s raise -> [32..104) 1.44 s oval wipe ->
#   [104..124) 0.40 s retract -> [124..128) standing handshake
HORIZON = 128
WIPE_V4_APP_START = 6
WIPE_V4_START = 32
WIPE_V4_END = 104
WIPE_V4_RET_END = 124
WIPE_V4_Y_CENTER = -0.210
WIPE_V4_Y_AMP = 0.100
WIPE_V4_Z_CENTER = 1.020
WIPE_V4_Z_AMP = 0.065
WIPE_V4_REF_X_FRONT_M = 0.305
WIPE_V4_OFF_HOVER_GAP_M = 0.065

# Exact 16-knot periodic Whole-Body IK right-arm oval table (verified on real 33.341 kg G1 XML):
# Columns: [r_sh_pitch, r_sh_roll, r_sh_yaw, r_elbow, r_wrist_roll, r_wrist_pitch, r_wrist_yaw]
# At shared x_front=0.305 m: yz_rmse=0.159 cm, palm_align in [0.9921, 1.0000], lead_hand >= +2.00 cm,
# lead_forearm >= +8.20 cm, torso_clr(fa/h) >= +2.43/+6.86 cm, joint limit margin >= 0.250 rad (+14.3 deg),
# min air gap >= +0.62 cm even at NEAR_PERT (-2.5 cm -> x_surf=0.325 m) across ALL 129 frames!
WIPE_V4_RAISE_MID = np.array([+0.18041, -0.01789, -0.32255, +0.01829, -0.41138, -0.39835, -1.35200], dtype=np.float64)
WIPE_V4_OVAL_IK_KNOTS = np.array([
    [-0.26984, -0.42576, -0.43744, -0.04385, -0.75440, -0.13222, -1.07950],
    [-0.29771, -0.47102, -0.43209, -0.11164, -0.79701, -0.09675, -1.01224],
    [-0.31871, -0.50343, -0.37889, -0.20657, -0.88072, -0.04057, -0.95957],
    [-0.33753, -0.52365, -0.27942, -0.30893, -1.00184, +0.03031, -0.91441],
    [-0.35778, -0.53196, -0.14158, -0.39320, -1.15526, +0.10402, -0.87410],
    [-0.37623, -0.52653, +0.01528, -0.43916, -1.32572, +0.16805, -0.84472],
    [-0.38196, -0.50914, +0.16494, -0.44009, -1.48559, +0.22131, -0.84167],
    [-0.36527, -0.49131, +0.28383, -0.40141, -1.60491, +0.27050, -0.88089],
    [-0.32596, -0.48740, +0.35441, -0.33598, -1.66420, +0.31217, -0.96804],
    [-0.27134, -0.50064, +0.36485, -0.25671, -1.66029, +0.32832, -1.09764],
    [-0.21268, -0.51370, +0.31007, -0.16836, -1.59644, +0.30002, -1.25759],
    [-0.16521, -0.48406, +0.19043, -0.07439, -1.45432, +0.21104, -1.36443],
    [-0.14525, -0.36012, +0.01107, -0.02120, -1.17899, +0.06098, -1.36443],
    [-0.16271, -0.29796, -0.16792, -0.01243, -0.94985, -0.05995, -1.36443],
    [-0.19551, -0.31974, -0.30395, -0.00562, -0.81974, -0.12209, -1.27684],
    [-0.23418, -0.37142, -0.39441, -0.01057, -0.75906, -0.14279, -1.16778],
], dtype=np.float64)

# Direct 29-DOF Actor/Critic dimensions (ZERO LP1 dependency inside actor!)
ACTION_DIM = 29
WIPE_V4_PROPRIO_DIM = 96  # linvel(3)+gyro/2(3)+proj_grav(3)+q_rel(29)+qd/5(29)+prev_eff/2(29)
WIPE_V4_CMD_DIM = 53      # c_bar(1)+intent(1)+wave(1)+app(1)+qref_rel(29)+pT(3)+hRT(3)+vT(2)+palmB(3)+bx(1)+cue(3)+drift(3)+clock(2)
WIPE_V4_ACTOR_OBS_DIM = WIPE_V4_PROPRIO_DIM + WIPE_V4_CMD_DIM  # 149
WIPE_V4_PRIV_DIM = 7      # f_board, unw, self, gap_x, yz_err, fl, fr
WIPE_V4_CRITIC_OBS_DIM = WIPE_V4_ACTOR_OBS_DIM + WIPE_V4_PRIV_DIM  # 156
WIPE_V4_HIDDEN_DIMS = (256, 128)

# Direct PD authority centered on q_ref(t):
# - Quiet legs/waist/left-arm stance authority (zero 1.5 Hz LP1 sway)
# - Right-arm [sh_p, sh_r, sh_y, el] covers NEAR_OFF..FAR_PERT with >1.5x margin,
#   while wrists [0.45, 0.35, 0.45] adjust compliance without ever flipping SO(3) branch!
WIPE_V4_RES_CAP_RAD = np.array(
    [0.35, 0.25, 0.20, 0.40, 0.40, 0.30] * 2
    + [0.25, 0.20, 0.25]
    + [0.25] * 7
    + [0.65, 0.45, 0.45, 0.75, 0.45, 0.35, 0.45],
    dtype=np.float32,
)
WIPE_V4_EMA_BETA = 0.55
WIPE_V4_INIT_LOG_STD = np.log(np.array(
    [0.07] * 12 + [0.08] * 3 + [0.08] * 7 + [0.12, 0.10, 0.10, 0.12, 0.09, 0.08, 0.09],
    dtype=np.float32,
))
WIPE_V4_LOG_STD_MIN = float(math.log(0.025))
WIPE_V4_LOG_STD_MAX = float(math.log(0.32))

# RSI configuration: 50% of active envs initialize randomly in [10, 100)
WIPE_V4_RSI_FRACTION = 0.50
WIPE_V4_RSI_RANGE = (10, 100)

# PPO budget & optimization
N_ENVS = 1024
WIPE_V4_ROLLOUTS = 64
WIPE_V4_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V4_TRANSITIONS = N_ENVS * HORIZON * WIPE_V4_ROLLOUTS  # 8,388,608
WIPE_V4_EPOCHS = 4
WIPE_V4_MINIBATCHES = 16
WIPE_V4_MAX_ADAM = WIPE_V4_ROLLOUTS * WIPE_V4_EPOCHS * WIPE_V4_MINIBATCHES  # 4,096
WIPE_V4_LR_ACTOR_INIT = 3.0e-4
WIPE_V4_LR_ACTOR_MIN = 8.0e-5
WIPE_V4_LR_ACTOR_MAX = 1.2e-3
WIPE_V4_LR_CRITIC = 3.0e-3
WIPE_V4_SOFT_KL = 0.06
WIPE_V4_HARD_KL = 0.35
WIPE_V4_REWARD_SCALE = 0.02
WIPE_V4_TARGET_FORCE_N = 6.5
WIPE_V4_DEADLINE = 5400
GPU_CAP = 11264
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = 2 * 1024**3

WIPE_V4_GUARD = dict(cm5w.WIPE_V3_GUARD)

# Handshake skill-composition test schedule (LP1 -> V4 Wipe -> LP1)
HANDSHAKE_PRE_LP1 = 20
HANDSHAKE_BLEND = 8
HANDSHAKE_POST_LP1 = 32


def need(ok, label):
    if not ok:
        raise RuntimeError("CM5W4_" + label)


def wipe_v4_contract():
    return dict(
        schema="IARL_CM5_WIPE_DIRECT_CONTACTMIMIC_V1",
        execution_revision="cm5_wipe_v4_direct29_oval_ik_rsi_contactmimic_v1",
        parent_wipe_v3_s2_sha256=cm5w.wipe_v3_s2_contract_sha(),
        wipe_v3_s2_archive_sha256=CM5_WIPE_V3_S2_ARCHIVE_SHA,
        control_mode="direct_29dof_ref_centered_pd",
        frozen_lp1_in_actor=False,
        handshake_lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm5_wipe_direct_v4",
        proprio_obs_dim=WIPE_V4_PROPRIO_DIM,
        cmd_skip_dim=WIPE_V4_CMD_DIM,
        actor_obs_dim=WIPE_V4_ACTOR_OBS_DIM,
        critic_obs_dim=WIPE_V4_CRITIC_OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(WIPE_V4_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 4) for x in WIPE_V4_RES_CAP_RAD],
        ema_beta=WIPE_V4_EMA_BETA,
        board_half_size_m=[round(float(x), 6) for x in BOARD_V4_HALF_SIZE],
        board_nom_center_m=[round(float(x), 6) for x in BOARD_V4_NOM_CENTER],
        board_x_surf_nom_m=BOARD_V4_X_SURF_NOM,
        board_friction_mu=BOARD_FRICTION_MU,
        board_eraser_solref=BOARD_V4_SOLREF,
        eraser_pos_m=[round(float(x), 6) for x in ERASER_V4_POS],
        eraser_half_m=[round(float(x), 6) for x in ERASER_V4_HALF],
        wrist_pd_kp_damping=[WRIST_V4_KP, WRIST_V4_DAMPING],
        right_hand_collision_classified_unwanted=True,
        wipe_schedule=[WIPE_V4_APP_START, WIPE_V4_START, WIPE_V4_END, WIPE_V4_RET_END],
        wipe_oval_yz=[WIPE_V4_Y_CENTER, WIPE_V4_Y_AMP, WIPE_V4_Z_CENTER, WIPE_V4_Z_AMP],
        shared_oval_ref_x_front_m=WIPE_V4_REF_X_FRONT_M,
        off_hover_gap_m=WIPE_V4_OFF_HOVER_GAP_M,
        raise_mid_r_arm_rad=[round(float(v), 5) for v in WIPE_V4_RAISE_MID],
        shared_oval_ik_knots=[[round(float(v), 5) for v in row] for row in WIPE_V4_OVAL_IK_KNOTS],
        rsi_fraction=WIPE_V4_RSI_FRACTION,
        rsi_range=list(WIPE_V4_RSI_RANGE),
        modes=list(cm5w.WIPE_MODE_NAMES),
        mode_fractions=list(cm5w.WIPE_MODE_FRACTIONS),
        perturb_x_range_m=list(cm5w.WIPE_PERTURB_X_RANGE),
        mjx_solver_iterations=8,
        mjx_solver_ls_iterations=8,
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=WIPE_V4_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V4_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V4_LR_ACTOR_INIT,
        adaptive_kl_band=[0.016, 0.032],
        hard_kl=WIPE_V4_HARD_KL,
        training_transitions_cap=WIPE_V4_TRANSITIONS,
        optimizer_updates_cap=WIPE_V4_MAX_ADAM,
        target_force_N=WIPE_V4_TARGET_FORCE_N,
        cpu_eval_modes=[m[0] for m in cm5w.WIPE_CPU_EVAL_MODES] + ["WIPE_HANDSHAKE_LP1"],
        guard=dict(WIPE_V4_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def wipe_v4_contract_sha():
    return h.sha(h.canonical(wipe_v4_contract()))


def phase_sha(phase):
    need(phase == CM5_WIPE_V4_PHASE, "UNKNOWN_PHASE_" + str(phase))
    return wipe_v4_contract_sha()


def permission_token(phase):
    need(phase == CM5_WIPE_V4_PHASE, "UNKNOWN_PHASE_" + str(phase))
    return CM5_WIPE_V4_PERMISSION


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm4exp.source_admission(head)
    for rel in ("research/cmul/cm5_wipe.py", "research/cmul/cm5_wipe_direct.py"):
        p = (n.ROOT / rel).resolve()
        need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", f"HEAD:{rel}"), "SOURCE_FILE_" + p.name)


# ---------------------------------------------------------------------------
# Whole-Body Shared Oval IK Reference Trajectory (100% identical ON & OFF)
# ---------------------------------------------------------------------------

def wipe_v4_target_yz_np(step_t):
    t = float(step_t)
    if t < float(WIPE_V4_START) or t >= float(WIPE_V4_END):
        return WIPE_V4_Y_CENTER - WIPE_V4_Y_AMP, WIPE_V4_Z_CENTER, 0.0, 0.0
    dt_tot = float(WIPE_V4_END - WIPE_V4_START) * 0.02
    omega = 2.0 * math.pi / dt_tot
    ang = 2.0 * math.pi * (t - float(WIPE_V4_START)) / float(WIPE_V4_END - WIPE_V4_START)
    y = WIPE_V4_Y_CENTER - WIPE_V4_Y_AMP * math.cos(ang)
    z = WIPE_V4_Z_CENTER + WIPE_V4_Z_AMP * math.sin(ang)
    vy = WIPE_V4_Y_AMP * omega * math.sin(ang)
    vz = WIPE_V4_Z_AMP * omega * math.cos(ang)
    return float(y), float(z), float(vy), float(vz)


def wipe_v4_app_alpha_np(step_t, wave_active):
    if not bool(wave_active):
        return 0.0
    t = float(step_t)
    if t < float(WIPE_V4_APP_START):
        return 0.0
    if t < float(WIPE_V4_START):
        u = max(0.0, min(1.0, (t - float(WIPE_V4_APP_START)) / float(WIPE_V4_START - WIPE_V4_APP_START)))
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if t < float(WIPE_V4_END):
        return 1.0
    if t < float(WIPE_V4_RET_END):
        u = max(0.0, min(1.0, (t - float(WIPE_V4_END)) / float(WIPE_V4_RET_END - WIPE_V4_END)))
        return 0.5 * (1.0 + math.cos(math.pi * u))
    return 0.0


def build_wipe_v4_reference_tables(qpos_reset, q_default):
    """Build exact 129-step shared flat-palm oval reference tables (qpos, qvel, q_ref, qd_ref, yz_ref, v_ref, alpha)."""
    qpos0 = np.asarray(qpos_reset, dtype=np.float64)
    qdef = np.asarray(q_default, dtype=np.float64)
    q_start = qdef[22:29].copy()
    q_oval0 = WIPE_V4_OVAL_IK_KNOTS[0].copy()
    n_knots = len(WIPE_V4_OVAL_IK_KNOTS)
    T = HORIZON + 1
    qpos_ref = np.tile(qpos0, (T, 1))
    alphas = np.zeros(T, dtype=np.float64)
    yz_ref = np.zeros((T, 2), dtype=np.float64)
    v_ref = np.zeros((T, 2), dtype=np.float64)

    for t in range(T):
        tc = min(t, HORIZON - 1)
        alphas[t] = wipe_v4_app_alpha_np(tc, True)
        yr, zr, vyr, vzr = wipe_v4_target_yz_np(tc)
        yz_ref[t] = [yr, zr]
        v_ref[t] = [vyr, vzr]
        if t < WIPE_V4_APP_START:
            q7 = q_start
        elif t < WIPE_V4_START:
            u = (t - WIPE_V4_APP_START) / float(WIPE_V4_START - WIPE_V4_APP_START)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            q7 = (1.0 - s) ** 2 * q_start + 2.0 * (1.0 - s) * s * WIPE_V4_RAISE_MID + (s ** 2) * q_oval0
        elif t < WIPE_V4_END:
            f_idx = (t - WIPE_V4_START) * float(n_knots) / float(WIPE_V4_END - WIPE_V4_START)
            i0 = int(math.floor(f_idx)) % n_knots
            i1 = (i0 + 1) % n_knots
            frac = f_idx - math.floor(f_idx)
            q7 = (1.0 - frac) * WIPE_V4_OVAL_IK_KNOTS[i0] + frac * WIPE_V4_OVAL_IK_KNOTS[i1]
        elif t < WIPE_V4_RET_END:
            u = (t - WIPE_V4_END) / float(WIPE_V4_RET_END - WIPE_V4_END)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            q7 = (1.0 - s) ** 2 * q_oval0 + 2.0 * (1.0 - s) * s * WIPE_V4_RAISE_MID + (s ** 2) * q_start
        else:
            q7 = q_start
        qpos_ref[t, 7:36] = qdef
        qpos_ref[t, 29:36] = q7

    qvel_ref = np.zeros((T, 35), dtype=np.float64)
    dt = 0.02
    for t in range(T):
        if t < WIPE_V4_APP_START or t >= WIPE_V4_RET_END:
            continue
        t0 = max(0, t - 1); t1 = min(T - 1, t + 1)
        span = float(max(1, t1 - t0)) * dt
        qvel_ref[t, 6:35] = (qpos_ref[t1, 7:36] - qpos_ref[t0, 7:36]) / span

    return dict(
        qpos_ref=qpos_ref.astype(np.float32),
        qvel_ref=qvel_ref.astype(np.float32),
        q_ref=qpos_ref[:, 7:36].astype(np.float32),
        qd_ref=qvel_ref[:, 6:35].astype(np.float32),
        yz_ref=yz_ref.astype(np.float32),
        v_ref=v_ref.astype(np.float32),
        alpha=alphas.astype(np.float32),
    )


def build_wipe_v4_actor_obs_np(
    linvel, gyro, imu_mat_9, q_joint, qd_joint, prev_eff, q_default, ref_tab,
    contact_intent, wave_active, obj_present, step_t,
    pelvis_pos, er_pos, er_xmat_9, x_surf,
    qpos_root_xy, yaw, ref_xy, ref_yaw,
):
    """Build 149D Direct 29-DOF actor obs: 96D pure proprioception + 53D cmd/ref skip."""
    R = np.asarray(imu_mat_9, dtype=np.float64).reshape(3, 3)
    grav = (R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
    qdef = np.asarray(q_default, dtype=np.float32)
    proprio_96 = np.concatenate([
        np.asarray(linvel, dtype=np.float32),
        np.asarray(gyro, dtype=np.float32) / np.float32(2.0),
        grav,
        np.asarray(q_joint, dtype=np.float32) - qdef,
        np.asarray(qd_joint, dtype=np.float32) / np.float32(5.0),
        np.clip(np.asarray(prev_eff, dtype=np.float32) / np.float32(2.0), -2.0, 2.0),
    ]).astype(np.float32)

    t_cl = int(max(0, min(HORIZON, int(step_t))))
    op = bool(obj_present)
    ci = bool(contact_intent) and op
    wa = bool(wave_active)
    in_wipe = WIPE_V4_START <= int(step_t) < WIPE_V4_END
    in_act = WIPE_V4_APP_START <= int(step_t) < WIPE_V4_RET_END

    c_bar = 1.0 if (ci and in_wipe) else 0.0
    app_f = float(ref_tab["alpha"][t_cl]) if wa else 0.0
    q_ref = ref_tab["q_ref"][t_cl] if wa else qdef
    qref_rel = (q_ref - qdef).astype(np.float32)

    yr, zr = float(ref_tab["yz_ref"][t_cl, 0]), float(ref_tab["yz_ref"][t_cl, 1])
    vyr, vzr = float(ref_tab["v_ref"][t_cl, 0]), float(ref_tab["v_ref"][t_cl, 1])
    x_tgt = float(x_surf) if op else BOARD_V4_X_SURF_NOM
    tgt_w = np.array([x_tgt, yr, zr], dtype=np.float64)
    pel = np.asarray(pelvis_pos, dtype=np.float64)
    er = np.asarray(er_pos, dtype=np.float64)
    R_er = np.asarray(er_xmat_9, dtype=np.float64).reshape(3, 3)

    if wa:
        p_t = ((R.T @ (tgt_w - pel)) / 0.5).astype(np.float32)
        h_rt = ((R.T @ (tgt_w - er)) / 0.3).astype(np.float32)
        v_t = np.array([vyr / 0.5, vzr / 0.5], dtype=np.float32)
        palm_b = (R.T @ R_er[:, 1]).astype(np.float32)
        cue = np.array([app_f, 1.0 if in_wipe else 0.0, 1.0 if in_act else 0.0], dtype=np.float32)
    else:
        p_t = np.zeros(3, dtype=np.float32)
        h_rt = np.zeros(3, dtype=np.float32)
        v_t = np.zeros(2, dtype=np.float32)
        palm_b = np.zeros(3, dtype=np.float32)
        cue = np.zeros(3, dtype=np.float32)

    bx_obs = float(np.clip((float(x_surf) - BOARD_V4_X_SURF_NOM) / 0.05, -2.0, 2.0)) if op else 0.0
    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(step_t / float(HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)

    cmd_53 = np.concatenate([
        np.array([c_bar, 1.0 if ci else 0.0, 1.0 if wa else 0.0, app_f], dtype=np.float32),
        qref_rel, p_t, h_rt, v_t, palm_b,
        np.array([bx_obs], dtype=np.float32),
        cue, drift, clock,
    ])
    return np.concatenate([proprio_96, cmd_53]).astype(np.float32)


def init_wipe_v4_params_np(seed=26022501):
    rng = np.random.default_rng(seed)

    def _lin(din, dout, scale):
        w = rng.normal(0.0, scale / math.sqrt(din), size=(din, dout)).astype(np.float32)
        return dict(w=w, b=np.zeros(dout, dtype=np.float32))

    pol = dict(
        layers={
            "0": _lin(WIPE_V4_ACTOR_OBS_DIM, WIPE_V4_HIDDEN_DIMS[0], math.sqrt(2.0)),
            "1": _lin(WIPE_V4_HIDDEN_DIMS[0] + WIPE_V4_CMD_DIM, WIPE_V4_HIDDEN_DIMS[1], math.sqrt(2.0)),
            "2": dict(
                w=np.zeros((WIPE_V4_HIDDEN_DIMS[1] + WIPE_V4_CMD_DIM, ACTION_DIM), dtype=np.float32),
                b=np.zeros(ACTION_DIM, dtype=np.float32),
            ),
        },
        log_std=WIPE_V4_INIT_LOG_STD.astype(np.float32).copy(),
    )
    val = {
        "0": _lin(WIPE_V4_CRITIC_OBS_DIM, WIPE_V4_HIDDEN_DIMS[0], math.sqrt(2.0)),
        "1": _lin(WIPE_V4_HIDDEN_DIMS[0], WIPE_V4_HIDDEN_DIMS[1], math.sqrt(2.0)),
        "2": _lin(WIPE_V4_HIDDEN_DIMS[1], 1, 1.0),
    }
    return dict(policy=pol, value=val)


def wipe_v4_actor_with_hidden_np(policy_params, actor_obs_149):
    x = np.asarray(actor_obs_149, dtype=np.float32)
    cmd = x[..., WIPE_V4_PROPRIO_DIM:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), WIPE_V4_LOG_STD_MIN, WIPE_V4_LOG_STD_MAX)
    return mu, ls.astype(np.float32), h0, h1


def wipe_v4_apply_action_np(q_ref, mu, q_default, lim, *, prev_dq=None, ema_beta=WIPE_V4_EMA_BETA):
    dq_raw = WIPE_V4_RES_CAP_RAD * np.tanh(np.asarray(mu, dtype=np.float32))
    if prev_dq is None:
        delta_q = dq_raw
    else:
        b = np.float32(ema_beta)
        delta_q = b * dq_raw + (np.float32(1.0) - b) * np.asarray(prev_dq, dtype=np.float32)
    target = np.clip(np.asarray(q_ref, dtype=np.float64) + delta_q.astype(np.float64), lim[:, 0], lim[:, 1])
    effective = ((target - np.asarray(q_default, dtype=np.float64)) / 0.5).astype(np.float32)
    return target, effective, delta_q.astype(np.float32)


def load_wipe_v4_checkpoint_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == "cm5_wipe_direct_v4", "CKPT_ARCH")
        shapes = (
            (WIPE_V4_ACTOR_OBS_DIM, WIPE_V4_HIDDEN_DIMS[0]),
            (WIPE_V4_HIDDEN_DIMS[0] + WIPE_V4_CMD_DIM, WIPE_V4_HIDDEN_DIMS[1]),
            (WIPE_V4_HIDDEN_DIMS[1] + WIPE_V4_CMD_DIM, ACTION_DIM),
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


# ---------------------------------------------------------------------------
# Pure-NumPy Clean ContactMimic Table 6 Reward (bit-identical to JAX engine)
# ---------------------------------------------------------------------------

def wipe_v4_step_reward_np(
    contact_intent, wave_active, obj_present, step_t,
    gap_x, yz_err, step_slide_m, f_mean, f_max, f_min, n_ge1, dwell_cur,
    palm_align, finger_up, q_body_err_sq, q_arm_err_sq, qd_err_sq,
    unwanted_max, self_max, foot_sup_min, foot_slip_rmse, foot_pos_err,
    dx_l, dy_l, dyaw, root_z_min, tilt_max_deg, jnt_ex_max, fex_max,
    arm_r_qvel_msq, delta_q, prev_delta_q,
):
    op = bool(obj_present)
    ci = bool(contact_intent) and op
    wa = bool(wave_active)
    in_app = WIPE_V4_APP_START <= step_t < WIPE_V4_START
    in_wipe = WIPE_V4_START <= step_t < WIPE_V4_END
    drift_sq = float(dx_l * dx_l + dy_l * dy_l)
    dq_arr = np.asarray(delta_q, dtype=np.float64)
    prev_dq_arr = np.asarray(prev_delta_q, dtype=np.float64)

    # 1. Clean Whole-Body Tracking + Upright Balance (ContactMimic Table 6)
    arm_q_w = 0.8 if (wa and in_wipe) else 2.5
    r_yz_or = (
        4.5 * math.exp(-float(yz_err) / 0.045)
        + 2.5 * (1.0 - float(np.clip(float(yz_err) / 0.16, 0.0, 1.0)))
        + 3.5 * float(np.clip(float(palm_align), -1.0, 1.0))
        + 1.5 * float(np.clip(float(finger_up), -1.0, 1.0))
    ) if (wa and (in_app or in_wipe)) else 0.0
    r_track = (
        5.0 * math.exp(-float(q_body_err_sq) / 0.12)
        + arm_q_w * math.exp(-float(q_arm_err_sq) / 0.25)
        + 1.0 * math.exp(-float(qd_err_sq) / 6.0)
        + r_yz_or
        + 1.5 * math.exp(-drift_sq / (0.035 * 0.035))
        + 1.2 * math.exp(-((float(tilt_max_deg) / 8.0) ** 2))
        + 0.6 * math.exp(-((float(dyaw) / 0.10) ** 2))
        + 1.5 * math.exp(-float(foot_pos_err) / 0.04)
        + 0.5 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.2 * float(foot_slip_rmse)
    )

    # 2. Clean Binary Contact-Following Reward (ContactMimic Sec. III)
    if not wa:
        r_contact = 1.5 * math.exp(-float(np.mean(np.square(dq_arr))) / 0.04)
    elif not op:
        r_contact = (
            2.0 * math.exp(-abs(float(gap_x) - WIPE_V4_OFF_HOVER_GAP_M) / 0.030)
            if (in_app or in_wipe)
            else 0.8 * math.exp(-drift_sq / (0.030 * 0.030))
        )
    elif ci:
        if in_app:
            u_app = float(np.clip((step_t - float(WIPE_V4_APP_START)) / float(WIPE_V4_START - WIPE_V4_APP_START), 0.0, 1.0))
            g_ref = 0.045 - 0.039 * u_app
            r_contact = 2.5 * math.exp(-abs(float(gap_x) - g_ref) / 0.030) - 2.0 * max(0.0, float(f_max) - 8.0) / 8.0
        elif in_wipe:
            flat_ok = (float(palm_align) >= 0.70) and (float(unwanted_max) < 0.5)
            flat_f = 1.0 if flat_ok else 0.0
            all_ge1 = 1.0 if (n_ge1 >= 10 and flat_ok) else 0.0
            any_ge1 = 1.0 if (n_ge1 > 0 and flat_ok) else 0.0
            slide_w = 9.0 * math.exp(-float(yz_err) / 0.055)
            r_contact = (
                2.5 * (1.0 - float(np.clip(max(0.0, float(gap_x)) / 0.10, 0.0, 1.0)))
                + 3.0 * math.exp(-max(0.0, float(gap_x)) / 0.020)
                + (
                    1.0 * float(np.clip(float(f_mean) / 1.5, 0.0, 1.0))
                    + 4.0 * float(np.clip(float(f_min) / 2.2, 0.0, 1.0))
                    + 3.0 * (float(n_ge1) / 10.0)
                    + 3.5 * all_ge1
                    + 2.5 * math.exp(-((float(f_mean) - WIPE_V4_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                    + 0.35 * float(min(int(dwell_cur), 56)) * all_ge1
                    + slide_w * float(np.clip(float(step_slide_m) / 0.007, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                ) * flat_f
            )
        elif step_t >= WIPE_V4_END + 4:
            r_contact = 2.0 * float(np.clip(float(gap_x) / 0.060, 0.0, 1.0)) - (8.0 if float(f_max) >= 0.5 else 0.0)
        else:
            pen_pre = step_t < WIPE_V4_APP_START
            r_contact = 0.8 * float(np.clip(float(gap_x) / 0.030, 0.0, 1.0)) - (2.0 if (pen_pre and float(f_max) >= 0.5) else 0.0)
    else:
        if in_app or in_wipe:
            r_contact = (
                3.0 * math.exp(-abs(float(gap_x) - WIPE_V4_OFF_HOVER_GAP_M) / 0.025)
                + 1.5 * float(np.clip(float(gap_x) / 0.055, 0.0, 1.0))
                - (6.0 if float(f_max) >= 0.2 else 0.0)
                - (12.0 if float(f_max) >= 1.0 else 0.0)
            )
        else:
            r_contact = (
                1.2 * float(np.clip(float(gap_x) / 0.055, 0.0, 1.0))
                - (6.0 if float(f_max) >= 0.2 else 0.0)
                - (12.0 if float(f_max) >= 1.0 else 0.0)
            )

    # 3. Clean Regularization & Bounded Safety Guards
    ddq = dq_arr - prev_dq_arr
    f_pen = (
        4.0 * float(np.clip((float(f_max) - 13.0) / 4.0, 0.0, 1.5))
        + 10.0 * float(np.clip((float(f_max) - 17.0) / 3.0, 0.0, 2.0))
    )
    hard_fail = (float(root_z_min) < WIPE_V4_GUARD["root_min"]) or (float(tilt_max_deg) > WIPE_V4_GUARD["tilt_max"])
    r_reg = (
        -0.05 * float(np.sum(np.square(ddq[:22])))
        - 0.25 * float(np.sum(np.square(ddq[22:29])))
        - 0.005 * float(np.sum(np.square(dq_arr)))
        - 0.015 * float(arm_r_qvel_msq)
        - (10.0 if float(unwanted_max) >= 0.5 else 0.0)
        - (10.0 if float(self_max) >= 0.5 else 0.0)
        - f_pen
        - (15.0 if hard_fail else 0.0)
        - (6.0 if float(jnt_ex_max) > 0.001 else 0.0)
        - (6.0 if float(fex_max) > 0.05 else 0.0)
    )
    return float(r_track + r_contact + r_reg)


def wipe_v4_cpu_eval_disposition(rows):
    by = {r["mode"]: r for r in rows}
    req = tuple(m[0] for m in cm5w.WIPE_CPU_EVAL_MODES)
    if not all(k in by for k in req):
        return "HOLD_CM5_WIPE"
    if not all(by[k]["survived"] for k in req):
        return "HOLD_CM5_WIPE"
    on = by["WIPE_NOM_ON"]; off = by["WIPE_NOM_OFF"]
    ok = (
        on["hold_dwell"] >= WIPE_V4_GUARD["wipe_dwell_min_controls"]
        and on["contact_wipe_dist_m"] >= WIPE_V4_GUARD["wipe_contact_dist_min_m"]
        and on["wipe_yz_rmse_m"] <= WIPE_V4_GUARD["wipe_on_yz_rmse_max_m"]
        and on["board_force_peak"] <= WIPE_V4_GUARD["board_force_cap_N"]
        and on.get("palm_align_mean", 0.0) >= WIPE_V4_GUARD["wipe_on_palm_align_min"]
        and off["fp_controls"] == 0
        and off["board_force_peak"] < 1.0
        and off["air_sweep_dist_m"] >= WIPE_V4_GUARD["wipe_off_air_sweep_min_m"]
        and off["wipe_yz_rmse_m"] <= WIPE_V4_GUARD["wipe_off_yz_rmse_max_m"]
        and off["wipe_gap_x_mean_m"] >= WIPE_V4_GUARD["wipe_off_gap_x_min_m"]
    )
    return "CM5_WIPE_V4_DIRECT_PASS_REVIEW" if ok else "HOLD_CM5_WIPE"


# ---------------------------------------------------------------------------
# XML Scene Builder (Ergonomic Chest-Height Whiteboard, x_surf=0.350 m, Palm Eraser)
# ---------------------------------------------------------------------------

def build_cm5_wipe_v4_xml_blobs(args, plan, *, presence=True):
    """Build cm5_wipe_v4_robot.xml & cm5_wipe_v4_scene.xml with ergonomic x_surf=0.350 m board & palm eraser."""
    _, compiled, meshes, variants = n.cm_inputs(args, plan)
    vkey = "object" if presence else "no_object"
    rob = ET.fromstring(variants[vkey]["cm2_robot.xml"])
    scn = ET.fromstring(variants[vkey]["cm2_scene.xml"])

    for m_el in rob.findall(".//asset/mesh"):
        name = Path(m_el.get("file")).name
        need(name in meshes, "MESH_MAPPING")
        m_el.set("file", str(meshes[name]))

    w_def = rob.find(".//default[@class='wrist']")
    need(w_def is not None, "WRIST_DEFAULT")
    w_pos = w_def.find("position")
    w_jnt = w_def.find("joint")
    need(w_pos is not None and w_jnt is not None, "WRIST_DEFAULT_ELS")
    w_pos.set("kp", f"{WRIST_V4_KP:g}")
    w_jnt.set("damping", f"{WRIST_V4_DAMPING:g}")

    r_wy = rob.find(".//body[@name='right_wrist_yaw_link']")
    need(r_wy is not None, "MISSING_RIGHT_WRIST_YAW")
    ET.SubElement(r_wy, "geom", dict(
        name="cm5_eraser", type="box", mass="0",
        pos=" ".join(f"{v:.6f}" for v in ERASER_V4_POS),
        size=" ".join(f"{v:.6f}" for v in ERASER_V4_HALF),
        contype="0", conaffinity="0", rgba="0.18 0.48 0.86 1.0",
    ))
    ET.SubElement(r_wy, "geom", dict(
        name="cm5_eraser_felt", type="box", mass="0", group="2",
        pos=f"{ERASER_V4_POS[0]:.6f} {ERASER_V4_POS[1] + ERASER_V4_HALF[1] - 0.002:.6f} {ERASER_V4_POS[2]:.6f}",
        size=f"{ERASER_V4_HALF[0] - 0.002:.6f} 0.002000 {ERASER_V4_HALF[2] - 0.002:.6f}",
        contype="0", conaffinity="0", rgba="0.16 0.18 0.22 1.0",
    ))

    wb = rob.find("worldbody")
    for g in list(wb.findall("geom")):
        if g.get("name") in ("cm2_part_A", "cm2_part_B"):
            wb.remove(g)
    contact = rob.find("contact")
    if contact is not None:
        for pr in list(contact.findall("pair")):
            if (pr.get("name") or "").startswith("cm2_pair_"):
                contact.remove(pr)

    if presence:
        bcenter = BOARD_V4_NOM_CENTER
        bhalf = BOARD_V4_HALF_SIZE
        board_body = ET.SubElement(wb, "body", dict(
            name="cm5_board_body", mocap="true",
            pos=" ".join(f"{v:.6f}" for v in bcenter),
        ))
        ET.SubElement(board_body, "geom", dict(
            name="cm5_board", type="box",
            size=" ".join(f"{v:.6f}" for v in bhalf),
            contype="0", conaffinity="0", rgba="0.94 0.96 0.98 0.92",
        ))
        ET.SubElement(board_body, "geom", dict(
            name="cm5_board_frame", type="box",
            size=f"{bhalf[0]*0.8:.6f} {bhalf[1]+0.015:.6f} {bhalf[2]+0.015:.6f}",
            pos=f"{bhalf[0]*0.5:.6f} 0 0", contype="0", conaffinity="0",
            rgba="0.24 0.30 0.38 1",
        ))
        st_hz = float(bcenter[2]) * 0.5
        for sy, nm in ((bhalf[1] - 0.005, "L"), (-(bhalf[1] - 0.005), "R")):
            ET.SubElement(board_body, "geom", dict(
                name=f"cm5_board_stand_{nm}", type="box", group="2",
                size=f"0.015000 0.015000 {st_hz:.6f}",
                pos=f"0.025000 {sy:.6f} {-st_hz:.6f}",
                contype="0", conaffinity="0", rgba="0.24 0.28 0.34 1",
            ))
        if contact is None:
            contact = ET.SubElement(rob, "contact")
        fric = f"{BOARD_FRICTION_MU:.2f} {BOARD_FRICTION_MU:.2f} .005 .0001 .0001"
        ET.SubElement(contact, "pair", dict(
            name="cm5_wipe_pair_0", geom1="cm5_board", geom2="cm5_eraser",
            condim="3", friction=fric, solref=BOARD_V4_SOLREF, margin="0", gap="0",
        ))
        unw_geoms = ("right_hand_collision",) + cm5w.ROBOT_OTHER_GEOMS
        for idx, gname in enumerate(unw_geoms, start=1):
            ET.SubElement(contact, "pair", dict(
                name=f"cm5_wipe_pair_{idx}", geom1="cm5_board", geom2=gname,
                condim="3", friction=fric, margin="0", gap="0",
            ))

    for inc in scn.findall("include"):
        if inc.get("file") == "cm2_robot.xml":
            inc.set("file", "cm5_wipe_v4_robot.xml")
    return ET.tostring(rob, encoding="utf-8"), ET.tostring(scn, encoding="utf-8"), compiled


def _dry_compile_wipe_v4_xml(args, plan):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "PLAN_MUJOCO_VERSION")
    out = {}
    with tempfile.TemporaryDirectory(prefix="cm5_wipe_v4_plan_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("board" if presence else "no_board")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_cm5_wipe_v4_xml_blobs(args, plan, presence=presence)
            (sub / "cm5_wipe_v4_robot.xml").write_bytes(rob_b)
            (sub / "cm5_wipe_v4_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "cm5_wipe_v4_scene.xml"))
            need(int(m.nq) == 36 and int(m.nv) == 35 and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cm5_eraser") >= 0, "PLAN_ERASER_GEOM")
            if presence:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cm5_board_body")
                need(bid >= 0 and int(m.body_mocapid[bid]) == 0, "PLAN_MOCAP_ID")
            out["board" if presence else "no_board"] = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nmocap=int(m.nmocap))
    return out


# ---------------------------------------------------------------------------
# Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Eval + LP1 Handshake Test
# ---------------------------------------------------------------------------

def compile_wipe_v4_cpu_eval(args, plan, ep, *, presence=True):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_EVAL_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_wipe_v4_xml_blobs(args, plan, presence=presence)
    (ep / "cm5_wipe_v4_robot.xml").write_bytes(rob_b)
    (ep / "cm5_wipe_v4_scene.xml").write_bytes(scn_b)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm5_wipe_v4_scene.xml"))
    model.opt.iterations = 50
    model.opt.ls_iterations = 20
    ids = dict(
        board=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_board") if presence else -1,
        board_mocap=int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cm5_board_body")]) if presence else -1,
        hand_r=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_eraser"),
        left_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
    )
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_wipe_v4_cpu_eval_episode(args, plan, ep, q_default, wipe_policy, mode_spec, *, collect_probe=False):
    mode_name, presence, contact_intent, wave_active, board_dx = mode_spec
    mj, model, ids, lim, eff = compile_wipe_v4_cpu_eval(args, plan, ep, presence=presence)
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    if presence:
        data.mocap_pos[ids["board_mocap"]] = BOARD_V4_NOM_CENTER + np.array([board_dx, 0.0, 0.0])
        data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    ref_tab = build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
    x_surf = BOARD_V4_X_SURF_NOM + float(board_dx)
    foot_ids = (ids["left_foot"], ids["right_foot"])
    vel6 = np.zeros(6)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    prev_eff = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0; end_reason = "HORIZON"
    obs_l, h0_l, h1_l, ref_l, gt_l = [], [], [], [], []
    dw_cur = dw_max = fp_ctrls = 0
    board_peak = unw_peak = self_peak = tilt_peak = 0.0
    rz_min = 10.0; slip_sq_sum = 0.0; slip_n = 0
    contact_wipe_dist = air_sweep_dist = impulse_Ns = 0.0
    yz_errs, gap_xs, palm_aligns = [], [], []
    prev_hr_yz = None
    ctrl_done = 0

    for k in range(HORIZON):
        sens = n.cm_sensors(mj, model, data)
        actor_obs = build_wipe_v4_actor_obs_np(
            sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
            prev_eff, q_default, ref_tab, contact_intent, wave_active, presence, k,
            data.site_xpos[ids["imu_site"]], data.geom_xpos[ids["hand_r"]], data.geom_xmat[ids["hand_r"]], x_surf,
            data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
        )
        mu, _, h0, h1 = wipe_v4_actor_with_hidden_np(wipe_policy, actor_obs)
        q_ref_k = ref_tab["q_ref"][k] if wave_active else q_default
        target, effective, delta_q = wipe_v4_apply_action_np(q_ref_k, mu, q_default, lim, prev_dq=prev_dq)
        prev_dq = delta_q.copy()

        sub_fb = []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fb, unw, sup, sf, _ = cm5w.wipe_cpu_contacts(mj, model, data, ids["board"], ids["hand_r"], foot_ids, ids["floor"])
            tilt = n.tilt_deg(data.qpos[3:7])
            reason, _, _ = n.violation("cm2", float(data.qpos[2]), tilt, data.qpos[7:36], lim, data.qfrc_actuator[6:35], eff)
            unst = 0 if sup else unst + 1
            if fb > WIPE_V4_GUARD["board_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            if unw > WIPE_V4_GUARD["unwanted_force_cap_N"] or sf > WIPE_V4_GUARD["self_force_cap_N"] or ((not contact_intent) and fb > 1.0):
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= WIPE_V4_GUARD["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                if sup > 0:
                    slip_sq_sum += float(np.sum(vel6[3:5] ** 2))
                    slip_n += 1
            sub_fb.append(fb)
            board_peak = max(board_peak, fb); unw_peak = max(unw_peak, unw)
            self_peak = max(self_peak, sf); tilt_peak = max(tilt_peak, tilt)
            rz_min = min(rz_min, float(data.qpos[2]))
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        hr_now = data.geom_xpos[ids["hand_r"]].copy()
        gap_x = cm5w.hand_board_gap_np(data.geom_xpos, data.geom_xmat, ids["hand_r"], x_surf, v3=True) if presence else 0.5
        yr, zr, _, _ = wipe_v4_target_yz_np(k)
        yz_err = math.hypot(float(hr_now[1] - yr), float(hr_now[2] - zr))
        fb_mean = float(np.mean(sub_fb)) if sub_fb else 0.0
        n_ge1 = sum(1 for v in sub_fb if v >= 1.0)
        in_wipe = WIPE_V4_START <= k < WIPE_V4_END

        if collect_probe:
            obs_l.append(actor_obs); h0_l.append(h0); h1_l.append(h1)
            ref_l.append(1 if (contact_intent and in_wipe) else 0)
            gt_l.append(1 if fb_mean >= 1.0 else 0)

        if in_wipe:
            yz_errs.append(yz_err)
            gap_xs.append(gap_x)
            palm_aligns.append(float(np.asarray(data.geom_xmat[ids["hand_r"]], dtype=np.float64).reshape(3, 3)[0, 1]))
            impulse_Ns += float(np.sum(sub_fb)) * 0.002
            dw_cur = dw_cur + 1 if n_ge1 == 10 else 0
            dw_max = max(dw_max, dw_cur)
            cur_yz = np.array([hr_now[1], hr_now[2]], dtype=np.float64)
            if prev_hr_yz is not None:
                step_d = float(np.linalg.norm(cur_yz - prev_hr_yz))
                air_sweep_dist += step_d
                if fb_mean >= 1.0:
                    contact_wipe_dist += step_d
            prev_hr_yz = cur_yz
        else:
            prev_hr_yz = None

        if (not contact_intent) and any(v >= 1.0 for v in sub_fb):
            fp_ctrls += 1
        prev_eff = effective.copy()
        if term is not None:
            end_reason = term
            break

    summary = dict(
        mode=mode_name, presence=bool(presence), contact_intent=bool(contact_intent),
        wave_active=bool(wave_active), board_dx_m=float(board_dx),
        survived=(end_reason == "HORIZON"), reason=end_reason, actual_controls=ctrl_done,
        hold_dwell=int(dw_max),
        contact_wipe_dist_m=float(contact_wipe_dist),
        air_sweep_dist_m=float(air_sweep_dist),
        wipe_yz_rmse_m=float(math.sqrt(float(np.mean(np.square(yz_errs))))) if yz_errs else 0.0,
        wipe_gap_x_mean_m=float(np.mean(gap_xs)) if gap_xs else 0.0,
        palm_align_mean=float(np.mean(palm_aligns)) if palm_aligns else 0.0,
        contact_impulse_Ns=float(impulse_Ns),
        fp_controls=int(fp_ctrls),
        board_force_peak=float(board_peak),
        unwanted_peak=float(unw_peak), self_force_peak=float(self_peak),
        root_tilt_max=float(tilt_peak), root_height_min=float(rz_min),
        foot_slip_rmse=float(math.sqrt(slip_sq_sum / max(1, slip_n))),
    )
    pdata = None
    if collect_probe:
        pdata = dict(
            mode=mode_name,
            obs_149=np.asarray(obs_l, dtype=np.float32),
            h0_256=np.asarray(h0_l, dtype=np.float32),
            h1_128=np.asarray(h1_l, dtype=np.float32),
            ref=np.asarray(ref_l, dtype=np.int32),
            gt=np.asarray(gt_l, dtype=np.int32),
        )
    return summary, pdata


def run_wipe_v4_handshake_lp1_episode(args, plan, ep, lp1_mat, wipe_policy):
    """Live multi-skill composition test: LP1 (20 steps) -> 8-step blend -> V4 Wipe (128) -> 8-step blend -> LP1 (32)."""
    mj, model, ids, lim, _ = compile_wipe_v4_cpu_eval(args, plan, ep, presence=True)
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    data.mocap_pos[ids["board_mocap"]] = BOARD_V4_NOM_CENTER.copy()
    data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    q_default = lp1_mat["default"]
    ref_tab = build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
    foot_ids = (ids["left_foot"], ids["right_foot"])
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    total_steps = HANDSHAKE_PRE_LP1 + HORIZON + HANDSHAKE_POST_LP1
    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0; end_reason = "HORIZON"
    dw_cur = dw_max = 0; board_peak = unw_peak = self_peak = post_tilt = 0.0
    contact_wipe_dist = 0.0; prev_hr_yz = None
    ctrl_done = 0

    for g_k in range(total_steps):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, q_default, phase_vec, history, command=None)
        lp1_target = np.clip((q_default + 0.5 * lp1_mat["act"](obs_103)).astype(np.float64), lim[:, 0], lim[:, 1])

        if g_k < HANDSHAKE_PRE_LP1:
            target = lp1_target
        elif g_k < HANDSHAKE_PRE_LP1 + HORIZON:
            k_w = g_k - HANDSHAKE_PRE_LP1
            a_obs = build_wipe_v4_actor_obs_np(
                sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                history, q_default, ref_tab, True, True, True, k_w,
                data.site_xpos[ids["imu_site"]], data.geom_xpos[ids["hand_r"]], data.geom_xmat[ids["hand_r"]],
                BOARD_V4_X_SURF_NOM, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
            )
            mu, _, _, _ = wipe_v4_actor_with_hidden_np(wipe_policy, a_obs)
            w_target, _, delta_q = wipe_v4_apply_action_np(ref_tab["q_ref"][k_w], mu, q_default, lim, prev_dq=prev_dq)
            prev_dq = delta_q.copy()
            if k_w < HANDSHAKE_BLEND:
                w = float(k_w + 1) / float(HANDSHAKE_BLEND)
                target = (1.0 - w) * lp1_target + w * w_target
            else:
                target = w_target
        else:
            k_post = g_k - (HANDSHAKE_PRE_LP1 + HORIZON)
            if k_post < HANDSHAKE_BLEND:
                a_obs = build_wipe_v4_actor_obs_np(
                    sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                    history, q_default, ref_tab, False, False, True, HORIZON - 1,
                    data.site_xpos[ids["imu_site"]], data.geom_xpos[ids["hand_r"]], data.geom_xmat[ids["hand_r"]],
                    BOARD_V4_X_SURF_NOM, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
                )
                mu, _, _, _ = wipe_v4_actor_with_hidden_np(wipe_policy, a_obs)
                w_target, _, delta_q = wipe_v4_apply_action_np(q_default, mu, q_default, lim, prev_dq=prev_dq)
                prev_dq = delta_q.copy()
                w = float(k_post + 1) / float(HANDSHAKE_BLEND)
                target = (1.0 - w) * w_target + w * lp1_target
            else:
                target = lp1_target

        effective = ((target - np.asarray(q_default, np.float64)) / 0.5).astype(np.float32)
        sub_fb = []; term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fb, unw, sup, sf, _ = cm5w.wipe_cpu_contacts(mj, model, data, ids["board"], ids["hand_r"], foot_ids, ids["floor"])
            tilt = n.tilt_deg(data.qpos[3:7])
            rz = float(data.qpos[2])
            if g_k >= HANDSHAKE_PRE_LP1 + HORIZON:
                post_tilt = max(post_tilt, tilt)
            unst = 0 if sup else unst + 1
            reason = None
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                reason = "NONFINITE"
            elif rz < WIPE_V4_GUARD["root_min"]:
                reason = "ROOT_HEIGHT_MIN"
            elif tilt > WIPE_V4_GUARD["tilt_max"]:
                reason = "TILT_MAX"
            elif fb > WIPE_V4_GUARD["board_force_cap_N"]:
                reason = "CONTACT_FORCE_CAP"
            elif unw > WIPE_V4_GUARD["unwanted_force_cap_N"] or sf > WIPE_V4_GUARD["self_force_cap_N"]:
                reason = "UNINTENDED_CONTACT"
            elif unst * 0.002 >= WIPE_V4_GUARD["unsupported_s"]:
                reason = "FOOT_SUPPORT_LOST"
            sub_fb.append(fb)
            board_peak = max(board_peak, fb); unw_peak = max(unw_peak, unw); self_peak = max(self_peak, sf)
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        if HANDSHAKE_PRE_LP1 + WIPE_V4_START <= g_k < HANDSHAKE_PRE_LP1 + WIPE_V4_END:
            fb_mean = float(np.mean(sub_fb)) if sub_fb else 0.0
            n_ge1 = sum(1 for v in sub_fb if v >= 1.0)
            dw_cur = dw_cur + 1 if n_ge1 == 10 else 0
            dw_max = max(dw_max, dw_cur)
            cur_yz = data.geom_xpos[ids["hand_r"]][1:3].copy()
            if prev_hr_yz is not None and fb_mean >= 1.0:
                contact_wipe_dist += float(np.linalg.norm(cur_yz - prev_hr_yz))
            prev_hr_yz = cur_yz
        else:
            prev_hr_yz = None

        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    return dict(
        mode="WIPE_HANDSHAKE_LP1",
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=ctrl_done,
        total_controls=total_steps,
        hold_dwell=int(dw_max),
        contact_wipe_dist_m=float(contact_wipe_dist),
        board_force_peak=float(board_peak),
        unwanted_peak=float(unw_peak),
        self_force_peak=float(self_peak),
        post_lp1_tilt_max=float(post_tilt),
    )


def run_wipe_v4_linear_probe(probe_eps):
    """§4.6 Table 4 Linear Probe separating pure 96D proprioception from 149D obs & 128D Layer 2."""
    active_eps = [e for e in probe_eps if e["mode"] != "WIPE_STANCE"]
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
        obs_proprio_96=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_149")[:, :WIPE_V4_PROPRIO_DIM], ytr, _cat(te, "obs_149")[:, :WIPE_V4_PROPRIO_DIM], yte),
        obs_149=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_149"), ytr, _cat(te, "obs_149"), yte),
        layer2_128=cm4exp.fit_eval_linear_probe_np(_cat(tr, "h1_128"), ytr, _cat(te, "h1_128"), yte),
        n_train=int(len(ytr)),
        n_test=int(len(yte)),
    )


# ---------------------------------------------------------------------------
# MJX Compilation, Direct-PD Live Solver Parity Gate, & JAX RSI PPO Engine
# ---------------------------------------------------------------------------

def _compile_mjx_wipe_v4_model(args, plan, work_dir):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_wipe_v4_xml_blobs(args, plan, presence=True)
    (work_dir / "cm5_wipe_v4_robot.xml").write_bytes(rob_b)
    (work_dir / "cm5_wipe_v4_scene.xml").write_bytes(scn_b)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm5_wipe_v4_scene.xml"))
    mj_model.opt.iterations = 8
    mj_model.opt.ls_iterations = 8
    mjx_model = mjx.put_model(mj_model)
    s_lin = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "local_linvel_pelvis")
    s_gyr = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro_pelvis")
    s_lf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_global_linvel")
    s_rf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_global_linvel")
    ids = dict(
        board=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_board"),
        board_mocap=int(mj_model.body_mocapid[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cm5_board_body")]),
        hand_r=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_eraser"),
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


def _make_jax_wipe_v4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, q_default_np, lim, eff):
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((35,), dtype=jp.float32)
    default_pose = jp.asarray(q_default_np, dtype=jp.float32)
    ref_np = build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default_np)
    qpos_ref_t = jp.asarray(ref_np["qpos_ref"], dtype=jp.float32)
    qvel_ref_t = jp.asarray(ref_np["qvel_ref"], dtype=jp.float32)
    q_ref_t = jp.asarray(ref_np["q_ref"], dtype=jp.float32)
    qd_ref_t = jp.asarray(ref_np["qd_ref"], dtype=jp.float32)
    yz_ref_t = jp.asarray(ref_np["yz_ref"], dtype=jp.float32)
    v_ref_t = jp.asarray(ref_np["v_ref"], dtype=jp.float32)
    alpha_t = jp.asarray(ref_np["alpha"], dtype=jp.float32)

    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(WIPE_V4_RES_CAP_RAD, dtype=jp.float32)
    ref_xy = qpos0[:2]
    ref_yaw = jp.float32(n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
    board_nom = jp.asarray(BOARD_V4_NOM_CENTER, dtype=jp.float32)
    er_half = jp.asarray(ERASER_V4_HALF, dtype=jp.float32)

    base_data = mjx.make_data(mj_model)
    base_data = mjx.forward(mjx_model, base_data.replace(
        qpos=qpos0, qvel=qvel0, ctrl=default_pose,
        mocap_pos=board_nom.reshape(1, 3),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    ))
    lf_xy0 = base_data.geom_xpos[ids["left_foot"]][:2]
    rf_xy0 = base_data.geom_xpos[ids["right_foot"]][:2]

    def actor_dist(pol, a_obs):
        ly = pol["layers"]; cmd = a_obs[..., WIPE_V4_PROPRIO_DIM:]
        h0 = jp.tanh(a_obs @ ly["0"]["w"] + ly["0"]["b"])
        h1 = jp.tanh(jp.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
        mu = jp.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
        ls = jp.clip(pol["log_std"], WIPE_V4_LOG_STD_MIN, WIPE_V4_LOG_STD_MAX)
        return mu, jp.broadcast_to(ls, mu.shape)

    def critic_val(val_p, c_obs):
        z = c_obs
        for i in range(3):
            z = z @ val_p[str(i)]["w"] + val_p[str(i)]["b"]
            if i < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def _gap_x_jax(d, x_surf):
        hc = d.geom_xpos[ids["hand_r"]]
        R_h = d.geom_xmat[ids["hand_r"]].reshape(3, 3)
        x_front = hc[0] + jp.abs(R_h[0, 0]) * er_half[0] + jp.abs(R_h[0, 1]) * er_half[1] + jp.abs(R_h[0, 2]) * er_half[2]
        return x_surf - x_front

    def _build_obs(d, ci, wa, op, x_surf, step_t, prev_eff, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        proprio_96 = jp.concatenate([
            linvel, gyro / jp.float32(2.0), grav,
            d.qpos[7:36] - default_pose, d.qvel[6:35] / jp.float32(5.0),
            jp.clip(prev_eff / jp.float32(2.0), -2.0, 2.0),
        ])
        t_cl = jp.clip(step_t, 0, HORIZON)
        op_b = op > 0; ci_b = (ci > 0) & op_b; wa_b = wa > 0
        in_wipe = (step_t >= WIPE_V4_START) & (step_t < WIPE_V4_END)
        in_act = (step_t >= WIPE_V4_APP_START) & (step_t < WIPE_V4_RET_END)
        c_bar = (ci_b & in_wipe).astype(jp.float32)
        app_f = jp.where(wa_b, alpha_t[t_cl], jp.float32(0.0))
        qref_rel = jp.where(wa_b, q_ref_t[t_cl] - default_pose, jp.zeros((ACTION_DIM,), dtype=jp.float32))
        yr = yz_ref_t[t_cl, 0]; zr = yz_ref_t[t_cl, 1]
        vyr = v_ref_t[t_cl, 0]; vzr = v_ref_t[t_cl, 1]
        x_tgt = jp.where(op_b, x_surf, jp.float32(BOARD_V4_X_SURF_NOM))
        tgt_w = jp.stack([x_tgt, yr, zr])
        pel = d.site_xpos[ids["imu_site"]]
        hr = d.geom_xpos[ids["hand_r"]]
        R_er = d.geom_xmat[ids["hand_r"]].reshape(3, 3)

        p_t = jp.where(wa_b, (R.T @ (tgt_w - pel)) / jp.float32(0.5), jp.zeros(3, dtype=jp.float32))
        h_rt = jp.where(wa_b, (R.T @ (tgt_w - hr)) / jp.float32(0.3), jp.zeros(3, dtype=jp.float32))
        v_t = jp.where(wa_b, jp.stack([vyr / 0.5, vzr / 0.5]), jp.zeros(2, dtype=jp.float32))
        palm_b = jp.where(wa_b, R.T @ R_er[:, 1], jp.zeros(3, dtype=jp.float32))
        bx_obs = jp.where(op_b, jp.clip((x_surf - jp.float32(BOARD_V4_X_SURF_NOM)) / jp.float32(0.05), -2.0, 2.0), jp.float32(0.0))
        cue = jp.where(wa_b, jp.stack([app_f, in_wipe.astype(jp.float32), in_act.astype(jp.float32)]), jp.zeros(3, dtype=jp.float32))

        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        drift = jp.stack([(cy * dx_w + sy * dy_w) / 0.1, (-sy * dx_w + cy * dy_w) / 0.1, jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw)) / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        a_obs = jp.concatenate([
            proprio_96,
            jp.stack([c_bar, ci_b.astype(jp.float32), wa_b.astype(jp.float32), app_f]),
            qref_rel, p_t, h_rt, v_t, palm_b, jp.stack([bx_obs]), cue, drift, clock,
        ])
        if cached_c is None:
            fb, _, unw, sf, fl, fr, _, _ = cm5w.mjx_board_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["board"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            fb, unw, sf, fl, fr = cached_c
        gx = jp.where(op_b, _gap_x_jax(d, x_surf), jp.float32(0.5))
        yze = jp.sqrt((hr[1] - yr) ** 2 + (hr[2] - zr) ** 2 + 1e-12)
        priv = jp.stack([fb / 10.0, unw / 10.0, sf / 10.0, jp.clip(gx / 0.1, -1.0, 5.0), jp.clip(yze / 0.1, 0.0, 5.0), fl / 300.0, fr / 300.0])
        return a_obs, jp.concatenate([a_obs, priv])

    def reset_single(key, mode_id, ci, wa, op, use_rsi):
        k_px, k_t = jax.random.split(key)
        pert_x = jax.random.uniform(k_px, (), minval=cm5w.WIPE_PERTURB_X_RANGE[0], maxval=cm5w.WIPE_PERTURB_X_RANGE[1])
        is_pert = (mode_id == cm5w.WMODE_PERT_ON) | (mode_id == cm5w.WMODE_PERT_OFF)
        dx = jp.where(op == 0, jp.float32(BOARD_NO_OBJECT_X), jp.where(is_pert, pert_x, jp.float32(0.0)))
        bpos = (board_nom + jp.array([dx, 0.0, 0.0], dtype=jp.float32)).reshape(1, 3)
        x_surf = jp.float32(BOARD_V4_X_SURF_NOM) + jp.where(op == 0, jp.float32(0.0), jp.where(is_pert, pert_x, jp.float32(0.0)))

        t_rsi = jax.random.randint(k_t, (), WIPE_V4_RSI_RANGE[0], WIPE_V4_RSI_RANGE[1]).astype(jp.int32)
        do_rsi = (use_rsi > 0) & (wa > 0)
        t0 = jp.where(do_rsi, t_rsi, jp.int32(0))
        qp_init = jp.where(do_rsi, qpos_ref_t[t0], qpos0)
        qv_init = jp.where(do_rsi, qvel_ref_t[t0], qvel0)
        ctrl_init = jp.where(do_rsi, q_ref_t[t0], default_pose)
        eff_init = (ctrl_init - default_pose) / jp.float32(0.5)

        d = mjx.forward(mjx_model, base_data.replace(qpos=qp_init, qvel=qv_init, ctrl=ctrl_init, mocap_pos=bpos))
        a_obs, c_obs = _build_obs(d, ci, wa, op, x_surf, t0, eff_init)
        hr_yz0 = d.geom_xpos[ids["hand_r"]][1:3]
        return dict(
            data=d, mode_id=mode_id, ci=ci, wa=wa, op=op, x_surf=x_surf,
            step_t=t0, prev_eff=eff_init, prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            prev_hr_yz=hr_yz0, dw_cur=jp.int32(0), dw_max=jp.int32(0),
            wipe_dist=jp.float32(0.0), air_dist=jp.float32(0.0),
            palm_align_sum=jp.float32(0.0), wipe_steps=jp.int32(0),
            actor_obs=a_obs, critic_obs=c_obs,
        )

    def step_single(env_st, z_act):
        step_t = env_st["step_t"]
        t_cl = jp.clip(step_t, 0, HORIZON)
        wa_b = env_st["wa"] > 0
        q_ref_k = jp.where(wa_b, q_ref_t[t_cl], default_pose)
        qd_ref_k = jp.where(wa_b, qd_ref_t[t_cl], jp.zeros((ACTION_DIM,), dtype=jp.float32))
        dq_raw = res_cap * jp.tanh(z_act)
        delta_q = jp.float32(WIPE_V4_EMA_BETA) * dq_raw + jp.float32(1.0 - WIPE_V4_EMA_BETA) * env_st["prev_dq"]
        target = jp.clip(q_ref_k + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(0.5)
        d0 = env_st["data"].replace(ctrl=target)

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur)
            fb, ft, unw, sf, fl, fr, sup, ok = cm5w.mjx_board_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim,
                d_nxt.contact.dist, d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["board"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:36]), jp.max(d_nxt.qpos[7:36] - lim_hi)))
            fex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            arqv_msq = jp.mean(d_nxt.qvel[28:35] ** 2)
            fin = ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (fb, ft, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jex, fex, arqv_msq, fin)

        d_post, sub = jax.lax.scan(substep, d0, None, length=10)
        fb_s, ft_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, arqv_s, fin_s = sub
        f_mean = jp.mean(fb_s); f_max = jp.max(fb_s); f_min = jp.min(fb_s)
        n_ge1 = jp.sum((fb_s >= 1.0).astype(jp.int32))
        unw_max = jp.max(unw_s); sf_max = jp.max(sf_s); sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s); fex_max = jp.max(fex_s)
        arm_r_qvel_msq = jp.mean(arqv_s); all_fin = jp.all(fin_s)

        op_b = env_st["op"] > 0; ci_b = (env_st["ci"] > 0) & op_b
        x_surf = env_st["x_surf"]
        gap_x = _gap_x_jax(d_post, x_surf)
        yr = yz_ref_t[t_cl, 0]; zr = yz_ref_t[t_cl, 1]
        hr_now = d_post.geom_xpos[ids["hand_r"]]
        R_er = d_post.geom_xmat[ids["hand_r"]].reshape(3, 3)
        palm_align = R_er[0, 1]; finger_up = R_er[2, 0]
        yz_err = jp.sqrt((hr_now[1] - yr) ** 2 + (hr_now[2] - zr) ** 2 + 1e-12)
        hr_yz = hr_now[1:3]
        step_slide = jp.linalg.norm(hr_yz - env_st["prev_hr_yz"] + 1e-12)

        in_app = (step_t >= WIPE_V4_APP_START) & (step_t < WIPE_V4_START)
        in_wipe = (step_t >= WIPE_V4_START) & (step_t < WIPE_V4_END)

        flat_ok = (palm_align >= jp.float32(0.70)) & (unw_max < jp.float32(0.5))
        dw_cur = jp.where(in_wipe & (n_ge1 >= 10) & flat_ok, env_st["dw_cur"] + 1, jp.where(in_wipe, jp.int32(0), env_st["dw_cur"]))
        dw_max = jp.maximum(env_st["dw_max"], dw_cur)
        wipe_dist = env_st["wipe_dist"] + jp.where(in_wipe & (f_mean >= 1.0) & flat_ok, step_slide, jp.float32(0.0))
        air_dist = env_st["air_dist"] + jp.where(in_wipe, step_slide, jp.float32(0.0))
        palm_align_sum = env_st["palm_align_sum"] + jp.where(in_wipe, palm_align, jp.float32(0.0))
        wipe_steps = env_st["wipe_steps"] + in_wipe.astype(jp.int32)
        palm_align_mean = palm_align_sum / jp.maximum(wipe_steps.astype(jp.float32), jp.float32(1.0))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w; dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift_sq = dx_l * dx_l + dy_l * dy_l

        lf_xy = d_post.geom_xpos[ids["left_foot"]][:2]
        rf_xy = d_post.geom_xpos[ids["right_foot"]][:2]
        foot_pos_err = 0.5 * (jp.linalg.norm(lf_xy - lf_xy0) + jp.linalg.norm(rf_xy - rf_xy0))

        q_diff_sq = (d_post.qpos[7:36] - q_ref_k) ** 2
        q_body_err_sq = jp.mean(q_diff_sq[:22])
        q_arm_err_sq = jp.mean(q_diff_sq[22:29])
        qd_err_sq = jp.mean((d_post.qvel[6:35] - qd_ref_k) ** 2)

        # 1. Clean Whole-Body Tracking + Upright Balance (Table 6)
        arm_q_w = jp.where(wa_b & in_wipe, jp.float32(0.8), jp.float32(2.5))
        r_yz_or = jp.where(
            wa_b & (in_app | in_wipe),
            4.5 * jp.exp(-yz_err / 0.045)
            + 2.5 * (1.0 - jp.clip(yz_err / 0.16, 0.0, 1.0))
            + 3.5 * jp.clip(palm_align, -1.0, 1.0)
            + 1.5 * jp.clip(finger_up, -1.0, 1.0),
            jp.float32(0.0),
        )
        r_track = (
            5.0 * jp.exp(-q_body_err_sq / 0.12)
            + arm_q_w * jp.exp(-q_arm_err_sq / 0.25)
            + 1.0 * jp.exp(-qd_err_sq / 6.0)
            + r_yz_or
            + 1.5 * jp.exp(-drift_sq / (0.035 * 0.035))
            + 1.2 * jp.exp(-((tilt_max / 8.0) ** 2))
            + 0.6 * jp.exp(-((dyaw / 0.10) ** 2))
            + 1.5 * jp.exp(-foot_pos_err / 0.04)
            + 0.5 * (sup_min >= 2).astype(jp.float32)
            - 1.2 * slip_rmse
        )

        # 2. Clean Binary Contact-Following Reward (Sec. III)
        u_app = jp.clip((step_t.astype(jp.float32) - float(WIPE_V4_APP_START)) / float(WIPE_V4_START - WIPE_V4_APP_START), 0.0, 1.0)
        g_ref = jp.float32(0.045) - jp.float32(0.039) * u_app
        r_on_app = 2.5 * jp.exp(-jp.abs(gap_x - g_ref) / 0.030) - 2.0 * jp.maximum(0.0, f_max - 8.0) / 8.0

        flat_f = flat_ok.astype(jp.float32)
        all_ge1 = ((n_ge1 >= 10) & flat_ok).astype(jp.float32)
        any_ge1 = ((n_ge1 > 0) & flat_ok).astype(jp.float32)
        slide_w = 9.0 * jp.exp(-yz_err / 0.055)
        r_on_wipe = (
            2.5 * (1.0 - jp.clip(jp.maximum(0.0, gap_x) / 0.10, 0.0, 1.0))
            + 3.0 * jp.exp(-jp.maximum(0.0, gap_x) / 0.020)
            + (
                1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 4.0 * jp.clip(f_min / 2.2, 0.0, 1.0)
                + 3.0 * (n_ge1.astype(jp.float32) / 10.0)
                + 3.5 * all_ge1
                + 2.5 * jp.exp(-((f_mean - jp.float32(WIPE_V4_TARGET_FORCE_N)) / 2.8) ** 2) * any_ge1
                + 0.35 * jp.minimum(dw_cur.astype(jp.float32), 56.0) * all_ge1
                + slide_w * jp.clip(step_slide / 0.007, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
            ) * flat_f
        )
        r_on_post = 2.0 * jp.clip(gap_x / 0.060, 0.0, 1.0) - 8.0 * (f_max >= 0.5).astype(jp.float32)
        r_on_pre = 0.8 * jp.clip(gap_x / 0.030, 0.0, 1.0) - 2.0 * ((step_t < WIPE_V4_APP_START) & (f_max >= 0.5)).astype(jp.float32)
        r_on_c = jp.where(in_app, r_on_app, jp.where(in_wipe, r_on_wipe, jp.where(step_t >= WIPE_V4_END + 4, r_on_post, r_on_pre)))

        r_off_act = (
            3.0 * jp.exp(-jp.abs(gap_x - jp.float32(WIPE_V4_OFF_HOVER_GAP_M)) / 0.025)
            + 1.5 * jp.clip(gap_x / 0.055, 0.0, 1.0)
            - 6.0 * (f_max >= 0.2).astype(jp.float32)
            - 12.0 * (f_max >= 1.0).astype(jp.float32)
        )
        r_off_idle = (
            1.2 * jp.clip(gap_x / 0.055, 0.0, 1.0)
            - 6.0 * (f_max >= 0.2).astype(jp.float32)
            - 12.0 * (f_max >= 1.0).astype(jp.float32)
        )
        r_off_c = jp.where(in_app | in_wipe, r_off_act, r_off_idle)
        r_no_obj_c = jp.where(
            in_app | in_wipe,
            2.0 * jp.exp(-jp.abs(gap_x - jp.float32(WIPE_V4_OFF_HOVER_GAP_M)) / 0.030),
            0.8 * jp.exp(-drift_sq / (0.030 * 0.030)),
        )
        r_stance_c = 1.5 * jp.exp(-jp.mean(delta_q * delta_q) / 0.04)
        r_contact = jp.where(~wa_b, r_stance_c, jp.where(~op_b, r_no_obj_c, jp.where(ci_b, r_on_c, r_off_c)))

        # 3. Clean Regularization & Bounded Safety Guards
        hard_fail = (~all_fin) | (rz_min < jp.float32(WIPE_V4_GUARD["root_min"])) | (tilt_max > jp.float32(WIPE_V4_GUARD["tilt_max"]))
        ddq = delta_q - env_st["prev_dq"]
        f_pen = (
            4.0 * jp.clip((f_max - 13.0) / 4.0, 0.0, 1.5)
            + 10.0 * jp.clip((f_max - 17.0) / 3.0, 0.0, 2.0)
        )
        r_reg = (
            -0.05 * jp.sum(ddq[:22] ** 2)
            - 0.25 * jp.sum(ddq[22:29] ** 2)
            - 0.005 * jp.sum(delta_q * delta_q)
            - 0.015 * arm_r_qvel_msq
            - 10.0 * (unw_max >= 0.5).astype(jp.float32)
            - 10.0 * (sf_max >= 0.5).astype(jp.float32)
            - f_pen
            - 15.0 * hard_fail.astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32)
            - 6.0 * (fex_max > 0.05).astype(jp.float32)
        )
        rew = jp.where(all_fin, r_track + r_contact + r_reg, jp.float32(-50.0))

        next_t = step_t + 1
        truncated = (next_t >= HORIZON) & (~hard_fail)
        cached_c = (fb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        a_obs_n, c_obs_n = _build_obs(d_post, env_st["ci"], env_st["wa"], env_st["op"], x_surf, next_t, effective, cached_c=cached_c)
        nxt = dict(
            data=d_post, mode_id=env_st["mode_id"], ci=env_st["ci"], wa=env_st["wa"], op=env_st["op"],
            x_surf=x_surf, step_t=next_t, prev_eff=effective, prev_dq=delta_q,
            prev_hr_yz=hr_yz, dw_cur=dw_cur, dw_max=dw_max, wipe_dist=wipe_dist, air_dist=air_dist,
            palm_align_sum=palm_align_sum, wipe_steps=wipe_steps,
            actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        info = dict(
            reward=rew, terminated=hard_fail.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_wipe=in_wipe.astype(jp.float32), gap_x=gap_x, yz_err=yz_err, f_mean=f_mean,
            wipe_dist=wipe_dist, air_dist=air_dist, dw_max=dw_max.astype(jp.float32),
            palm_align_mean=palm_align_mean,
            off_fp=((~ci_b) & (f_max >= 1.0)).astype(jp.float32),
            over_cap=(f_max > jp.float32(WIPE_V4_GUARD["board_force_cap_N"])).astype(jp.float32),
            post_recontact=((step_t >= WIPE_V4_END + 4) & (f_max >= 0.5)).astype(jp.float32),
            unw_hit=(unw_max >= jp.float32(WIPE_V4_GUARD["unwanted_force_cap_N"])).astype(jp.float32),
            self_hit=(sf_max >= jp.float32(WIPE_V4_GUARD["self_force_cap_N"])).astype(jp.float32),
            slip_mps=slip_rmse, tilt_max=tilt_max, all_fin=all_fin.astype(jp.float32),
        )
        return nxt, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0, 0, 0, 0, 0)))
    step_batch = jax.jit(jax.vmap(step_single, in_axes=(0, 0)))

    def make_collector(horizon):
        @jax.jit
        def collect(params, init_st, reset_t0_st, rng):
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
                nxt = jax.tree_util.tree_map(lambda a, b: jp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), reset_t0_st, nxt_raw)
                return (nxt, key), dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"], z=z, old_lp=lp, value=val,
                    reward=info["reward"], terminated=info["terminated"], truncated=info["truncated"],
                    in_wipe=info["in_wipe"], gap_x=info["gap_x"], yz_err=info["yz_err"], f_mean=info["f_mean"],
                    wipe_dist=info["wipe_dist"], air_dist=info["air_dist"], dw_max=info["dw_max"],
                    palm_align_mean=info["palm_align_mean"],
                    off_fp=info["off_fp"], over_cap=info["over_cap"], post_recontact=info["post_recontact"],
                    unw_hit=info["unw_hit"], self_hit=info["self_hit"], slip_mps=info["slip_mps"],
                    tilt_max=info["tilt_max"], all_fin=info["all_fin"],
                )
            (fin_st, _), traj = jax.lax.scan(body, (init_st, rng), None, length=horizon)
            boot_v = jax.vmap(critic_val, in_axes=(None, 0))(params["value"], fin_st["critic_obs"])
            return fin_st, traj, boot_v
        return collect

    @jax.jit
    def compute_gae(rewards, values, boot_v, terminated, truncated):
        scaled_r = rewards * jp.float32(WIPE_V4_REWARD_SCALE)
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
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], WIPE_V4_LOG_STD_MIN, WIPE_V4_LOG_STD_MAX))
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
        fb, ft, unw, sf, fl, fr, sup, ok = cm5w.mjx_board_contacts(
            jp, d1.contact.geom, d1.contact.efc_address, d1.contact.dim,
            d1.contact.dist, d1.contact.includemargin, d1.efc_force,
            ids["board"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d1, fb, ft, ok

    return dict(
        base_data=base_data, mjx_single_substep=mjx_single_substep,
        actor_dist=actor_dist, critic_val=critic_val,
        reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector,
        compute_gae=compute_gae, grad_step=grad_step, apply_adam=apply_adam,
        apply_critic_only=apply_critic_only, tx_actor=tx_actor, tx_critic=tx_critic,
    )


def _run_wipe_v4_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, q_default, lim):
    """Live Direct 29-DOF flat-palm cm5_eraser <-> cm5_board frictional solver parity (CPU 50/20 vs MJX 8/8)."""
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = compile_wipe_v4_cpu_eval(args, plan, cpu_dir, presence=True)
    cpu_d = mj.MjData(cpu_m)
    ref_tab = build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)

    # Check exact nominal board placement first
    d_mjx = engine["base_data"]
    board_pos_err = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["board"]], float) - BOARD_V4_NOM_CENTER)))
    need(board_pos_err < 1e-5, f"PARITY_BOARD_POS_{board_pos_err:.6g}")

    # Initialize directly on the flat-palm IK oval (k = WIPE_V4_START), settle 4 controls at NOM,
    # then glide the mocap board closed-loop across the live eraser face for smooth flat-face sliding!
    k_start = WIPE_V4_START
    cpu_d.qpos[:] = ref_tab["qpos_ref"][k_start]
    cpu_d.qvel[:] = 0.0
    cpu_d.mocap_pos[cids["board_mocap"]] = BOARD_V4_NOM_CENTER.copy()
    cpu_d.mocap_quat[cids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(cpu_m, cpu_d)

    foot_ids = (cids["left_foot"], cids["right_foot"])
    target0 = np.clip(ref_tab["q_ref"][k_start].astype(np.float64), lim[:, 0], lim[:, 1])
    for _ in range(4):
        for _ in range(10):
            cpu_d.ctrl[:] = target0
            mj.mj_step(cpu_m, cpu_d)

    gap_live = cm5w.hand_board_gap_np(cpu_d.geom_xpos, cpu_d.geom_xmat, cids["hand_r"], BOARD_V4_X_SURF_NOM, v3=True)
    x_front_live = BOARD_V4_X_SURF_NOM - gap_live
    x_surf_cur = x_front_live + 0.005

    cpu_act = mjx_act = cpu_zero = mjx_zero = 0
    diffs = []; cpu_f_max = mjx_f_max = mjx_ft_max = 0.0; min_gap = 10.0

    for step_i in range(24):
        k_ref = k_start + step_i
        target = np.clip(ref_tab["q_ref"][k_ref].astype(np.float64), lim[:, 0], lim[:, 1])
        b_dx = x_surf_cur - BOARD_V4_X_SURF_NOM
        bpos = BOARD_V4_NOM_CENTER + np.array([b_dx, 0.0, 0.0], dtype=np.float64)
        bpos_32 = bpos.astype(np.float32).reshape(1, 3)
        cpu_d.mocap_pos[cids["board_mocap"]] = bpos
        gx = cm5w.hand_board_gap_np(cpu_d.geom_xpos, cpu_d.geom_xmat, cids["hand_r"], x_surf_cur, v3=True)
        min_gap = min(min_gap, gx)
        step_fb = []
        for _ in range(10):
            d_sync = d_mjx.replace(
                qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
            )
            _, fb_m, ft_m, ok_m = engine["mjx_single_substep"](d_sync, target.astype(np.float32), bpos_32)
            need(bool(ok_m), "PARITY_MJX_NONFINITE")
            fb_mv = float(fb_m); ft_mv = float(ft_m)
            cpu_d.ctrl[:] = target
            mj.mj_step(cpu_m, cpu_d)
            fb_c, _, _, _, has_bh = cm5w.wipe_cpu_contacts(mj, cpu_m, cpu_d, cids["board"], cids["hand_r"], foot_ids, cids["floor"])
            step_fb.append(fb_c)
            cpu_f_max = max(cpu_f_max, fb_c); mjx_f_max = max(mjx_f_max, fb_mv); mjx_ft_max = max(mjx_ft_max, ft_mv)
            if has_bh:
                cpu_act += 1
                if fb_c == 0.0: cpu_zero += 1
                mjx_act += 1
                if fb_mv == 0.0: mjx_zero += 1
                diffs.append(abs(fb_c - fb_mv))
        f_step = float(np.mean(step_fb)) if step_fb else 0.0
        if f_step < 5.0:
            x_surf_cur -= 0.0012
        elif f_step > 14.0:
            x_surf_cur += 0.0008

    mean_diff = float(np.mean(diffs)) if diffs else 999.0
    cpu_zero_rate = float(cpu_zero / max(1, cpu_act))
    mjx_zero_rate = float(mjx_zero / max(1, mjx_act))
    passed = (
        board_pos_err < 1e-5 and cpu_act >= 15 and mjx_act >= 15
        and cpu_zero_rate <= 0.10 and abs(mjx_zero_rate - cpu_zero_rate) <= 0.05
        and mjx_zero_rate <= 0.10 and mean_diff <= 1.5 and cpu_f_max >= 2.0 and mjx_ft_max > 0.1
    )
    return dict(
        board_pos_err_m=board_pos_err, min_gap_x_m=min_gap,
        cpu_active=cpu_act, cpu_zero=cpu_zero, cpu_zero_rate=cpu_zero_rate,
        mjx_active=mjx_act, mjx_zero=mjx_zero, mjx_zero_rate=mjx_zero_rate,
        same_state_diff_mean_N=mean_diff, cpu_force_max_N=cpu_f_max,
        mjx_force_max_N=mjx_f_max, mjx_tangential_friction_max_N=mjx_ft_max,
        parity_pass=bool(passed),
    )


def run_worker(args, plan):
    phase = args.phase
    need(phase == CM5_WIPE_V4_PHASE, "EXPECTED_WIPE_V4_PHASE")
    tag = "CM5_WIPE_V4"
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
    q_default = lp1_mat["default"]
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    args._work_dir = work_dir
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_wipe_v4_model(args, plan, work_dir)
    engine = _make_jax_wipe_v4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, q_default, lim, eff)

    seed_v = 26022501
    params_np = init_wipe_v4_params_np(seed=seed_v)
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])

    modes_np, ci_np, wa_np, op_np = cm5w.make_wipe_env_specs(N_ENVS)
    rsi_np = ((np.arange(N_ENVS) % 2 == 1) & (wa_np > 0)).astype(np.int32)
    zero_rsi_np = np.zeros(N_ENVS, dtype=np.int32)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    ci_j = jp.asarray(ci_np, dtype=jp.int32); wa_j = jp.asarray(wa_np, dtype=jp.int32); op_j = jp.asarray(op_np, dtype=jp.int32)
    rsi_j = jp.asarray(rsi_np, dtype=jp.int32); zero_rsi_j = jp.asarray(zero_rsi_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_r0 = jax.random.split(key)
    st0 = engine["reset_batch"](jax.random.split(k_r0, N_ENVS), modes, ci_j, wa_j, op_j, zero_rsi_j)
    jax.block_until_ready(st0)

    mu0_jx, _ = engine["actor_dist"](pol_p, st0["actor_obs"][0])
    mu0_np, _, _, _ = wipe_v4_actor_with_hidden_np(params_np["policy"], np.asarray(st0["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    need(float(np.max(np.abs(mu0_jx_np))) == 0.0 and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-6, "ZERO_INIT")

    parity = _run_wipe_v4_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, q_default, lim)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_actor = float(WIPE_V4_LR_ACTOR_INIT)
    lr_critic = float(WIPE_V4_LR_CRITIC)
    rollout_logs = []; best_score = -1e9; best_policy_np = None; best_rollout = -1

    is_t0 = (rsi_np == 0)
    is_rsi = (rsi_np == 1)
    m_on = ((modes_np == cm5w.WMODE_ON) | (modes_np == cm5w.WMODE_PERT_ON)) & is_t0
    m_off = ((modes_np == cm5w.WMODE_OFF) | (modes_np == cm5w.WMODE_PERT_OFF)) & is_t0

    for r_idx in range(1, WIPE_V4_ROLLOUTS + 1):
        in_warmup = r_idx <= WIPE_V4_CRITIC_WARMUP_ROLLOUTS
        key, k_r, k_r0, k_c = jax.random.split(key, 4)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes, ci_j, wa_j, op_j, rsi_j)
        reset_t0_st = engine["reset_batch"](jax.random.split(k_r0, N_ENVS), modes, ci_j, wa_j, op_j, zero_rsi_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, reset_t0_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        in_w_np = np.asarray(traj["in_wipe"]) > 0.5
        yz_arr = np.asarray(traj["yz_err"])
        gx_arr = np.asarray(traj["gap_x"])
        wd_end = np.asarray(traj["wipe_dist"][-1])
        ad_end = np.asarray(traj["air_dist"][-1])
        dw_end = np.asarray(traj["dw_max"][-1])
        al_end = np.asarray(traj["palm_align_mean"][-1])
        term_sum = np.sum(np.asarray(traj["terminated"]), axis=0)

        off_fp = float(np.mean(np.sum(np.asarray(traj["off_fp"]), axis=0)[m_off] > 0.5))
        over_cap = float(np.mean(np.sum(np.asarray(traj["over_cap"]), axis=0)[m_on] > 0.5))
        post_rec = float(np.mean(np.sum(np.asarray(traj["post_recontact"]), axis=0)[m_on] > 0.5))
        unw_rate = float(np.mean(np.sum(np.asarray(traj["unw_hit"]), axis=0)[is_t0] > 0.5))
        self_rate = float(np.mean(np.sum(np.asarray(traj["self_hit"]), axis=0)[is_t0] > 0.5))
        on_wdist_cm = 100.0 * float(np.mean(wd_end[m_on]))
        on_dw = float(np.mean(dw_end[m_on]))
        on_ge25 = float(np.mean(dw_end[m_on] >= 25.0))
        on_w_mask = in_w_np[:, m_on]
        off_w_mask = in_w_np[:, m_off]
        on_yz_cm = 100.0 * float(np.mean(yz_arr[:, m_on][on_w_mask])) if np.any(on_w_mask) else 15.0
        off_yz_cm = 100.0 * float(np.mean(yz_arr[:, m_off][off_w_mask])) if np.any(off_w_mask) else 15.0
        on_gap_cm = 100.0 * float(np.mean(gx_arr[:, m_on][on_w_mask])) if np.any(on_w_mask) else 5.0
        off_gap_cm = 100.0 * float(np.mean(gx_arr[:, m_off][off_w_mask])) if np.any(off_w_mask) else 5.0
        off_adist_cm = 100.0 * float(np.mean(ad_end[m_off]))
        on_palm_align = float(np.mean(al_end[m_on]))
        off_palm_align = float(np.mean(al_end[m_off]))
        t0_fall_rate = float(np.mean(term_sum[is_t0] > 0.5))
        rsi_fall_rate = float(np.mean(term_sum[is_rsi] > 0.5)) if np.any(is_rsi) else 0.0

        score = (
            6.0 * on_ge25 + 0.14 * on_dw + 0.25 * min(on_wdist_cm, 50.0)
            + 0.08 * min(off_adist_cm, 50.0) + 4.0 * min(on_palm_align, 0.98)
            - 0.45 * (on_yz_cm + off_yz_cm)
            - 0.5 * max(0.0, 5.2 - off_gap_cm)
            - 6.0 * off_fp - 4.0 * over_cap - 6.0 * unw_rate - 6.0 * self_rate
            - 2.0 * post_rec - 10.0 * t0_fall_rate
        )
        pol_before = pol_p

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = HORIZON * N_ENVS; mb_size = n_total // WIPE_V4_MINIBATCHES
        kl_vals, vl_vals = [], []; soft_stopped = False
        lr_eff = 0.5 * lr_actor if (r_idx == WIPE_V4_CRITIC_WARMUP_ROLLOUTS + 1) else lr_actor
        for ep_i in range(WIPE_V4_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(WIPE_V4_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                ag, vg, am, vl, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                if in_warmup:
                    val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vg, jp.float32(lr_critic))
                    adam_updates += 1; kl_vals.append(0.0); vl_vals.append(float(vl))
                else:
                    kl = float(am["approx_kl"])
                    need(kl <= WIPE_V4_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                    if kl >= WIPE_V4_SOFT_KL:
                        soft_stopped = True
                        break
                    pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                        pol_p, val_p, opt_a, opt_c, ag, vg, jp.float32(lr_eff), jp.float32(lr_critic)
                    )
                    adam_updates += 1; kl_vals.append(kl); vl_vals.append(float(vl))
            if soft_stopped:
                break
        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        lr_used = 0.0 if in_warmup else lr_eff
        if not in_warmup:
            if soft_stopped or mean_kl > 0.032:
                lr_actor = max(WIPE_V4_LR_ACTOR_MIN, lr_actor * 0.75)
            elif mean_kl < 0.016 and not soft_stopped:
                lr_actor = min(WIPE_V4_LR_ACTOR_MAX, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, warmup=in_warmup, adam_updates=adam_updates, lr_actor=lr_used, mean_kl=mean_kl,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=float(np.mean(np.sum(np.asarray(traj["reward"])[:, is_t0], axis=0))),
            on_dw=on_dw, on_ge25=on_ge25, on_wdist_cm=on_wdist_cm,
            on_yz_cm=on_yz_cm, off_yz_cm=off_yz_cm, on_gap_cm=on_gap_cm, off_gap_cm=off_gap_cm,
            off_adist_cm=off_adist_cm, on_palm_align=on_palm_align, off_palm_align=off_palm_align,
            off_fp=off_fp, over_cap=over_cap, post_rec=post_rec,
            unw_rate=unw_rate, self_rate=self_rate,
            tilt_max=float(np.max(np.asarray(traj["tilt_max"])[:, is_t0])),
            fall_rate=t0_fall_rate, rsi_fall_rate=rsi_fall_rate, score=score,
        )
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)
        if (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score; best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np; best_rollout = WIPE_V4_ROLLOUTS
    ckpts_dir = slot / "checkpoints"; ckpts_dir.mkdir(mode=0o700)
    best_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_BEST.npz", best_policy_np,
        dict(arch="cm5_wipe_direct_v4", phase=phase, role="BEST", rollout=best_rollout, score=best_score),
    )
    final_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_FINAL.npz", final_policy_np,
        dict(arch="cm5_wipe_direct_v4", phase=phase, role="FINAL", rollout=WIPE_V4_ROLLOUTS, adam=adam_updates),
    )

    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / f"policy_{tag}_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / f"policy_{tag}_FINAL.npz", final_rec))
    for role, cpath, crec in unique_ckpts:
        pol, _ = load_wipe_v4_checkpoint_npz(cpath)
        rdir = slot / f"cpu_eval_{role.lower()}"; rdir.mkdir(mode=0o700)
        ep_rows, probe_eps = [], []
        for idx_e, spec in enumerate(cm5w.WIPE_CPU_EVAL_MODES):
            ep_dir = rdir / f"episode_{idx_e:02d}"; ep_dir.mkdir(mode=0o700)
            row, pdata = run_wipe_v4_cpu_eval_episode(args, plan, ep_dir, q_default, pol, spec, collect_probe=True)
            ep_rows.append(row); probe_eps.append(pdata)
            print(f"{tag}_CPU_{role}", json.dumps(row, sort_keys=True), flush=True)
        hs_dir = rdir / "episode_handshake_lp1"; hs_dir.mkdir(mode=0o700)
        hs_row = run_wipe_v4_handshake_lp1_episode(args, plan, hs_dir, lp1_mat, pol)
        print(f"{tag}_HANDSHAKE_{role}", json.dumps(hs_row, sort_keys=True), flush=True)
        disp = wipe_v4_cpu_eval_disposition(ep_rows)
        lp_tab = run_wipe_v4_linear_probe(probe_eps)
        eval_results[role] = dict(checkpoint=crec, disposition=disp, episodes=ep_rows, handshake_lp1=hs_row, linear_probe=lp_tab)

    overall = "CM5_WIPE_V4_DIRECT_PASS_REVIEW" if any(v["disposition"] == "CM5_WIPE_V4_DIRECT_PASS_REVIEW" for v in eval_results.values()) else "HOLD_CM5_WIPE"
    report = dict(
        phase=phase, contract_sha256=phase_sha(phase), lp1_pin=dict(n.CM_LP1_PIN),
        solver_parity=parity, training_transitions=WIPE_V4_TRANSITIONS,
        optimizer_updates=adam_updates, optimizer_updates_cap=WIPE_V4_MAX_ADAM,
        rollouts=rollout_logs, checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results, disposition=overall, scientific_acceptance=False, continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall, adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    xml_check = _dry_compile_wipe_v4_xml(args, plan)
    return dict(
        schema="IARL_CM5_WIPE_V4_ADMISSION_1", phase=args.phase, head=args.expected_head,
        host_sha256=phase_sha(args.phase), source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"], lp1_receipt=lp1_mat["receipt"],
        xml_preflight=xml_check, backend_contract=wipe_v4_contract(), runtime_authorized=False,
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
            sys.executable, "-B", "-m", "research.cmul.cm5_wipe_direct", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < WIPE_V4_DEADLINE, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None: gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM5W4_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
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
    ap.add_argument("phase", choices=(CM5_WIPE_V4_PHASE,))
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
