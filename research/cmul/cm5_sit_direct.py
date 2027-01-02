"""CM5-B Direct 29-DOF ContactMimic Sit & Squat (`cm5-sit-v4`, Table 1 Row 8).

True ContactMimic whole-body architecture — NO frozen locomotion base (LP1) fight:
  1. Direct 29-DOF PD policy centered on a SINGLE shared Whole-Body CoM-balanced IK
     reference trajectory (`q_target = clip(q_ref(t) + res_cap * dq_ema, jnt_lo, jnt_hi)`).
     `q_ref(t)` is 100% identical for SIT_ON, SQUAT_OFF, PERTURBED_ON/OFF, and NO_OBJECT,
     keeping CoM_x in [+0.03507, +0.03518] m (dead center of foot [-0.051, +0.129] m),
     planted flat feet (< 0.8 mm error), ankle >= -0.609 rad (+15 deg margin), and
     hand/forearm/shin clearances >= +4.3..+32.0 cm across all 128 frames on the true
     0.405 m chair height (`z_top = 0.405 m`, `x_front = -0.135 m`).
  2. Reference State Initialization (RSI): 50% of training envs initialize across the
     descent / hold / stand-up cycle (`t_0 in [10, 105)`) on `(qpos_ref[t_0], qvel_ref[t_0])`
     (verified non-penetrating even at NEAR +2 cm) while 50% run full `t=0 -> 128` episodes
     (used cleanly for full-episode rollout telemetry and BEST checkpoint selection).
  3. Clean ContactMimic Table 6 reward: whole-body tracking (`r_track`) + binary contact
     command following (`r_contact`) + bounded safety/smoothness regularization (`r_reg`).
  4. Shared 50 Hz `q_target` Embodiment Contract & live `SIT_HANDSHAKE_LP1` CPU eval test:
     starts and ends at `default_pose` (`knees_bent`), verifying seamless composition with
     frozen LP1 (`LP1 20 steps -> 8-step blend -> V4 Sit -> 8-step blend -> LP1 32 steps`).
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
from research.cmul import cm5_sit as cm5s
from research.cmul import host_audit as h
from research.cmul import native_eval as n

CM5_SIT_V4_PHASE = "cm5-sit-v4"
CM5_SIT_V4_PERMISSION = "CM5_SIT_V4_DIRECT_9M_4608SGD"
CM5_SIT_V3_S2_ARCHIVE_SHA = "06ff64a55694f74d8df7b01bc49b44a6732d61ed45e5253f847f148456978dfa"

# True chair geometry (`z_top = 0.405 m`, `x_front = -0.135 m`) — verified on real 33.341 kg G1 XML:
# - SQUAT_NEAR_OFF (+2 cm -> x_front=-0.115 m) stays clear at full -18.9 cm balanced squat depth.
# - SIT_NOM/FAR_ON sits deeply on chair (`pelvis_x <= x_front - 0.035 m`, thighs flush, shins > +14 cm clear).
PELVIS_V4_SEAT_POS = np.array([0.000, 0.0, -0.125], dtype=np.float64)
PELVIS_V4_SEAT_HALF = np.array([0.045, 0.085, 0.032], dtype=np.float64)  # invisible compact butt pad
BENCH_V4_HALF_SIZE = np.array([0.160, 0.240, 0.025], dtype=np.float64)
BENCH_V4_NOM_CENTER = np.array([-0.295, 0.0, 0.380], dtype=np.float64)
BENCH_V4_X_FRONT_NOM = round(float(BENCH_V4_NOM_CENTER[0] + BENCH_V4_HALF_SIZE[0]), 6)  # -0.135 m
BENCH_V4_Z_TOP = round(float(BENCH_V4_NOM_CENTER[2] + BENCH_V4_HALF_SIZE[2]), 6)        #  0.405 m
BENCH_FRICTION_MU = 0.60
BENCH_SOLREF = "0.04 1.0"
BENCH_NO_OBJECT_X = -10.0

# Smooth human-paced 128-control (2.56 s) schedule:
#   [0..8) standing handshake -> [8..44) 0.72 s descent -> [44..92) 0.96 s hold ->
#   [92..120) 0.56 s stand-up -> [120..128) standing handshake
HORIZON = 128
SIT_V4_APP_START = 8
SIT_V4_HOLD_START = 44
SIT_V4_HOLD_END = 92
SIT_V4_STAND_END = 120
SIT_Z_STAND = 0.755
SIT_V4_Z_LOW = 0.565

# Exact 9-knot Whole-Body CoM-Balanced IK table (verified on 33.341 kg G1 XML):
# Columns: [pelvis_pitch, hip_p, knee, ankle_p, waist_p, sh_p, sh_r, elbow, pel_x, pel_z]
# CoM_x in [+0.03507, +0.03518] m (0.11 mm deviation from standing CoM, foot span [-0.051, +0.129] m),
# foot error <= 0.80 mm, hand-thigh >= +4.32 cm, forearm-thigh >= +7.15 cm, shin-bench >= +14.32 cm,
# non-penetrating seat/thigh even at NEAR (+2 cm) for clean RSI initialization.
SIT_V4_IK_ALPHAS = np.linspace(0.0, 1.0, 9, dtype=np.float64)
SIT_V4_IK_KNOTS = np.array([
    [0.00000, -0.31200, 0.66900, -0.36300, 0.07300,  0.20000, 0.20000, 0.60000,  0.00000, 0.75500],
    [0.01875, -0.45708, 0.86684, -0.43332, 0.11138,  0.05625, 0.20500, 0.57500, -0.01774, 0.73125],
    [0.03750, -0.58268, 1.02506, -0.48373, 0.14975, -0.08750, 0.21000, 0.55000, -0.03362, 0.70750],
    [0.05625, -0.69762, 1.16022, -0.52189, 0.18812, -0.23125, 0.21500, 0.52500, -0.04823, 0.68375],
    [0.07500, -0.80582, 1.27970, -0.55120, 0.22650, -0.37500, 0.22000, 0.50000, -0.06180, 0.66000],
    [0.09375, -0.90944, 1.38757, -0.57355, 0.26487, -0.51875, 0.22500, 0.47500, -0.07445, 0.63625],
    [0.11250, -1.00982, 1.48634, -0.59010, 0.30325, -0.66250, 0.23000, 0.45000, -0.08620, 0.61250],
    [0.13125, -1.10790, 1.57774, -0.60162, 0.34163, -0.80625, 0.23500, 0.42500, -0.09707, 0.58875],
    [0.15000, -1.20433, 1.66297, -0.60866, 0.38000, -0.95000, 0.24000, 0.40000, -0.10706, 0.56500],
], dtype=np.float64)

# Direct 29-DOF Actor/Critic dimensions (ZERO LP1 dependency inside actor!)
ACTION_DIM = 29
SIT_V4_PROPRIO_DIM = 96   # linvel(3)+gyro(3)+proj_grav(3)+q_rel(29)+qd(29)+prev_eff(29)
SIT_V4_CMD_DIM = 49       # c_bar(1)+intent(1)+active(1)+alpha(1)+z_ref_n(1)+z_err(1)+qref_rel(29)+b_rel(3)+bx(1)+cue(3)+drift(3)+clock(2)+pel_xz(2)
SIT_V4_ACTOR_OBS_DIM = SIT_V4_PROPRIO_DIM + SIT_V4_CMD_DIM  # 145
SIT_V4_PRIV_DIM = 8       # f_bench, unw, self, seat_gz, seat_gx, fl, fr, leg_tau_rms
SIT_V4_CRITIC_OBS_DIM = SIT_V4_ACTOR_OBS_DIM + SIT_V4_PRIV_DIM  # 153
SIT_V4_HIDDEN_DIMS = (256, 128)

# Direct PD authority around q_ref(t): accounts for gravity sag on kp=75 legs & kp=20 ankle
# plus full dynamic balance, +/-6 cm SIT_ON vs SQUAT_OFF horizontal shift, and stand-up push-off.
SIT_V4_RES_CAP_RAD = np.array(
    [0.85, 0.35, 0.25, 1.05, 0.85, 0.35] * 2 + [0.30, 0.30, 0.55] + [0.55] * 14,
    dtype=np.float32,
)
SIT_V4_EMA_BETA = 0.65
SIT_V4_INIT_LOG_STD = np.log(np.full(ACTION_DIM, 0.12, dtype=np.float32))
SIT_V4_LOG_STD_MIN = float(math.log(0.025))
SIT_V4_LOG_STD_MAX = float(math.log(0.35))

# Joint tracking weight vector (29D): balanced emphasis across legs, waist, and arms
SIT_V4_Q_WEIGHTS = np.array(
    [1.4, 0.8, 0.6, 1.5, 1.2, 0.7] * 2 + [0.7, 0.8, 1.3] + [0.9, 0.8, 0.5, 0.9, 0.3, 0.3, 0.3] * 2,
    dtype=np.float32,
)
SIT_V4_Q_WEIGHTS = (SIT_V4_Q_WEIGHTS / float(np.mean(SIT_V4_Q_WEIGHTS))).astype(np.float32)

# RSI configuration: 50% of active envs initialize randomly in [10, 105)
SIT_V4_RSI_FRACTION = 0.50
SIT_V4_RSI_RANGE = (10, 105)

# PPO budget & optimization
N_ENVS = 1024
SIT_V4_ROLLOUTS = 72
SIT_V4_CRITIC_WARMUP_ROLLOUTS = 3
SIT_V4_TRANSITIONS = N_ENVS * HORIZON * SIT_V4_ROLLOUTS  # 9,437,184
SIT_V4_EPOCHS = 4
SIT_V4_MINIBATCHES = 16
SIT_V4_MAX_ADAM = SIT_V4_ROLLOUTS * SIT_V4_EPOCHS * SIT_V4_MINIBATCHES  # 4,608
SIT_V4_LR_ACTOR_INIT = 3.0e-4
SIT_V4_LR_ACTOR_MIN = 8.0e-5
SIT_V4_LR_ACTOR_MAX = 1.2e-3
SIT_V4_LR_CRITIC = 3.0e-3
SIT_V4_SOFT_KL = 0.06
SIT_V4_HARD_KL = 0.35
SIT_V4_REWARD_SCALE = 0.02
SIT_V4_TARGET_FORCE_N = 165.0
SIT_V4_DEEP_X_BEHIND_M = 0.035
SIT_V4_DEEP_Z_MAX_M = 0.615
SIT_V4_DEADLINE = 6000
GPU_CAP = 11264
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = 2 * 1024**3

SIT_V4_GUARD = dict(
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
    sit_pelvis_x_behind_edge_min_m=SIT_V4_DEEP_X_BEHIND_M,
)

# Handshake skill-composition test schedule (LP1 -> V4 Sit -> LP1)
HANDSHAKE_PRE_LP1 = 20
HANDSHAKE_BLEND = 8
HANDSHAKE_POST_LP1 = 32


def need(ok, label):
    if not ok:
        raise RuntimeError("CM5S4_" + label)


def sit_v4_contract():
    return dict(
        schema="IARL_CM5_SIT_DIRECT_CONTACTMIMIC_V1",
        execution_revision="cm5_sit_v4_direct29_com_ik_rsi_contactmimic_v1",
        parent_sit_v3_s2_sha256=cm5s.sit_v3_s2_contract_sha(),
        sit_v3_s2_archive_sha256=CM5_SIT_V3_S2_ARCHIVE_SHA,
        control_mode="direct_29dof_ref_centered_pd",
        frozen_lp1_in_actor=False,
        handshake_lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm5_sit_direct_v4",
        proprio_obs_dim=SIT_V4_PROPRIO_DIM,
        cmd_skip_dim=SIT_V4_CMD_DIM,
        actor_obs_dim=SIT_V4_ACTOR_OBS_DIM,
        critic_obs_dim=SIT_V4_CRITIC_OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(SIT_V4_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 4) for x in SIT_V4_RES_CAP_RAD],
        ema_beta=SIT_V4_EMA_BETA,
        pelvis_seat_pos_m=[round(float(x), 6) for x in PELVIS_V4_SEAT_POS],
        pelvis_seat_half_m=[round(float(x), 6) for x in PELVIS_V4_SEAT_HALF],
        bench_nom_center_m=[round(float(x), 6) for x in BENCH_V4_NOM_CENTER],
        bench_half_size_m=[round(float(x), 6) for x in BENCH_V4_HALF_SIZE],
        bench_x_front_nom_m=BENCH_V4_X_FRONT_NOM,
        bench_z_top_m=BENCH_V4_Z_TOP,
        bench_friction_mu=BENCH_FRICTION_MU,
        bench_solref=BENCH_SOLREF,
        bench_leg_unwanted_pairs=list(cm5s.SIT_V3_LEG_UNWANTED_GEOMS),
        sit_schedule=[SIT_V4_APP_START, SIT_V4_HOLD_START, SIT_V4_HOLD_END, SIT_V4_STAND_END],
        sit_z_stand_low_m=[SIT_Z_STAND, SIT_V4_Z_LOW],
        shared_com_ik_knots=[[round(float(v), 5) for v in row] for row in SIT_V4_IK_KNOTS],
        rsi_fraction=SIT_V4_RSI_FRACTION,
        rsi_range=list(SIT_V4_RSI_RANGE),
        modes=list(cm5s.SIT_MODE_NAMES),
        mode_fractions=list(cm5s.SIT_MODE_FRACTIONS),
        perturb_x_range_m=list(cm5s.SIT_PERTURB_X_RANGE),
        mjx_solver_iterations=8,
        mjx_solver_ls_iterations=8,
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=SIT_V4_ROLLOUTS,
        critic_warmup_rollouts=SIT_V4_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=SIT_V4_LR_ACTOR_INIT,
        adaptive_kl_band=[0.016, 0.032],
        hard_kl=SIT_V4_HARD_KL,
        training_transitions_cap=SIT_V4_TRANSITIONS,
        optimizer_updates_cap=SIT_V4_MAX_ADAM,
        target_force_N=SIT_V4_TARGET_FORCE_N,
        deep_seated_x_gate_m=SIT_V4_DEEP_X_BEHIND_M,
        deep_seated_z_max_m=SIT_V4_DEEP_Z_MAX_M,
        cpu_eval_modes=[m[0] for m in cm5s.SIT_CPU_EVAL_MODES] + ["SIT_HANDSHAKE_LP1"],
        guard=dict(SIT_V4_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def sit_v4_contract_sha():
    return h.sha(h.canonical(sit_v4_contract()))


def phase_sha(phase):
    need(phase == CM5_SIT_V4_PHASE, "UNKNOWN_PHASE_" + str(phase))
    return sit_v4_contract_sha()


def permission_token(phase):
    need(phase == CM5_SIT_V4_PHASE, "UNKNOWN_PHASE_" + str(phase))
    return CM5_SIT_V4_PERMISSION


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm4exp.source_admission(head)
    for rel in ("research/cmul/cm5_sit.py", "research/cmul/cm5_sit_direct.py"):
        p = (n.ROOT / rel).resolve()
        need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", f"HEAD:{rel}"), "SOURCE_FILE_" + p.name)


# ---------------------------------------------------------------------------
# Whole-Body CoM-Balanced Shared Reference Trajectory (100% identical ON & OFF)
# ---------------------------------------------------------------------------

def sit_v4_alpha_np(step_t, crouch_active):
    if not bool(crouch_active):
        return 0.0
    t = float(step_t)
    if t < float(SIT_V4_APP_START):
        return 0.0
    if t < float(SIT_V4_HOLD_START):
        u = max(0.0, min(1.0, (t - float(SIT_V4_APP_START)) / float(SIT_V4_HOLD_START - SIT_V4_APP_START)))
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if t < float(SIT_V4_HOLD_END):
        return 1.0
    if t < float(SIT_V4_STAND_END):
        u = max(0.0, min(1.0, (t - float(SIT_V4_HOLD_END)) / float(SIT_V4_STAND_END - SIT_V4_HOLD_END)))
        return 0.5 * (1.0 + math.cos(math.pi * u))
    return 0.0


def build_sit_v4_reference_tables(qpos_reset, q_default):
    """Build exact 129-step shared CoM-balanced reference arrays (qpos, qvel, q_ref, qd_ref, z_ref, alpha).

    Length HORIZON + 1 (indices 0..128) so `t = 128` post-step obs lookup is always in-bounds.
    """
    qpos0 = np.asarray(qpos_reset, dtype=np.float64)
    qdef = np.asarray(q_default, dtype=np.float64)
    T = HORIZON + 1
    qpos_ref = np.tile(qpos0, (T, 1))
    alphas = np.zeros(T, dtype=np.float64)
    z_refs = np.full(T, SIT_Z_STAND, dtype=np.float64)
    pitches = np.zeros(T, dtype=np.float64)

    for t in range(T):
        a = sit_v4_alpha_np(min(t, HORIZON - 1), True)
        alphas[t] = a
        row = np.array([np.interp(a, SIT_V4_IK_ALPHAS, SIT_V4_IK_KNOTS[:, j]) for j in range(10)], dtype=np.float64)
        pp, hp, kn, ap, wp, sp, sr, el, px, pz = row
        pitches[t] = pp
        z_refs[t] = pz
        q = qdef.copy()
        q[0] = q[6] = hp
        q[3] = q[9] = kn
        q[4] = q[10] = ap
        q[14] = wp
        q[15] = q[22] = sp
        q[16] = sr
        q[23] = -sr
        q[18] = q[25] = el
        qpos_ref[t, 0] = px
        qpos_ref[t, 1] = float(qpos0[1])
        qpos_ref[t, 2] = pz
        qpos_ref[t, 3:7] = [math.cos(0.5 * pp), 0.0, math.sin(0.5 * pp), 0.0]
        qpos_ref[t, 7:36] = q

    qvel_ref = np.zeros((T, 35), dtype=np.float64)
    dt = 0.02
    for t in range(T):
        if t < SIT_V4_APP_START or (SIT_V4_HOLD_START <= t < SIT_V4_HOLD_END) or t >= SIT_V4_STAND_END:
            continue
        t0 = max(0, t - 1); t1 = min(T - 1, t + 1)
        span = float(max(1, t1 - t0)) * dt
        qvel_ref[t, 0:3] = (qpos_ref[t1, 0:3] - qpos_ref[t0, 0:3]) / span
        qvel_ref[t, 4] = (pitches[t1] - pitches[t0]) / span
        qvel_ref[t, 6:35] = (qpos_ref[t1, 7:36] - qpos_ref[t0, 7:36]) / span

    return dict(
        qpos_ref=qpos_ref.astype(np.float32),
        qvel_ref=qvel_ref.astype(np.float32),
        q_ref=qpos_ref[:, 7:36].astype(np.float32),
        qd_ref=qvel_ref[:, 6:35].astype(np.float32),
        z_ref=z_refs.astype(np.float32),
        alpha=alphas.astype(np.float32),
    )


def build_sit_v4_actor_obs_np(
    linvel, gyro, imu_mat_9, q_joint, qd_joint, prev_eff, q_default, ref_tab,
    contact_intent, crouch_active, obj_present, step_t,
    pelvis_pos, bench_x_front, qpos_root_xy, yaw, ref_xy, ref_yaw,
):
    """Build 145D Direct 29-DOF actor obs: 96D pure proprioception + 49D cmd/ref skip."""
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
    ca = bool(crouch_active)
    in_hold = SIT_V4_HOLD_START <= int(step_t) < SIT_V4_HOLD_END
    in_act = SIT_V4_APP_START <= int(step_t) < SIT_V4_STAND_END

    c_bar = 1.0 if (ci and in_hold) else 0.0
    alpha = float(ref_tab["alpha"][t_cl]) if ca else 0.0
    z_ref = float(ref_tab["z_ref"][t_cl]) if ca else float(SIT_Z_STAND)
    q_ref = ref_tab["q_ref"][t_cl] if ca else qdef
    qref_rel = (q_ref - qdef).astype(np.float32)

    pel = np.asarray(pelvis_pos, dtype=np.float64)
    z_ref_n = float((z_ref - SIT_V4_Z_LOW) / (SIT_Z_STAND - SIT_V4_Z_LOW))
    z_err = float((z_ref - pel[2]) / 0.15)
    x_bf = float(bench_x_front) if op else BENCH_V4_X_FRONT_NOM
    bench_edge_w = np.array([x_bf, 0.0, BENCH_V4_Z_TOP], dtype=np.float64)
    b_rel = ((R.T @ (bench_edge_w - pel)) / 0.5).astype(np.float32) if ca else np.zeros(3, dtype=np.float32)
    bx_obs = float(np.clip((x_bf - BENCH_V4_X_FRONT_NOM) / 0.05, -2.0, 2.0)) if op else 0.0
    cue = np.array([alpha, 1.0 if in_hold else 0.0, 1.0 if in_act else 0.0], dtype=np.float32) if ca else np.zeros(3, dtype=np.float32)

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

    cmd_49 = np.concatenate([
        np.array([c_bar, 1.0 if ci else 0.0, 1.0 if ca else 0.0, alpha, z_ref_n, z_err], dtype=np.float32),
        qref_rel,
        b_rel,
        np.array([bx_obs], dtype=np.float32),
        cue, drift, clock, pel_xz,
    ])
    return np.concatenate([proprio_96, cmd_49]).astype(np.float32)


def init_sit_v4_params_np(seed=26022401):
    rng = np.random.default_rng(seed)

    def _lin(din, dout, scale):
        w = rng.normal(0.0, scale / math.sqrt(din), size=(din, dout)).astype(np.float32)
        return dict(w=w, b=np.zeros(dout, dtype=np.float32))

    pol = dict(
        layers={
            "0": _lin(SIT_V4_ACTOR_OBS_DIM, SIT_V4_HIDDEN_DIMS[0], math.sqrt(2.0)),
            "1": _lin(SIT_V4_HIDDEN_DIMS[0] + SIT_V4_CMD_DIM, SIT_V4_HIDDEN_DIMS[1], math.sqrt(2.0)),
            "2": dict(
                w=np.zeros((SIT_V4_HIDDEN_DIMS[1] + SIT_V4_CMD_DIM, ACTION_DIM), dtype=np.float32),
                b=np.zeros(ACTION_DIM, dtype=np.float32),
            ),
        },
        log_std=SIT_V4_INIT_LOG_STD.astype(np.float32).copy(),
    )
    val = {
        "0": _lin(SIT_V4_CRITIC_OBS_DIM, SIT_V4_HIDDEN_DIMS[0], math.sqrt(2.0)),
        "1": _lin(SIT_V4_HIDDEN_DIMS[0], SIT_V4_HIDDEN_DIMS[1], math.sqrt(2.0)),
        "2": _lin(SIT_V4_HIDDEN_DIMS[1], 1, 1.0),
    }
    return dict(policy=pol, value=val)


def sit_v4_actor_with_hidden_np(policy_params, actor_obs_145):
    x = np.asarray(actor_obs_145, dtype=np.float32)
    cmd = x[..., SIT_V4_PROPRIO_DIM:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), SIT_V4_LOG_STD_MIN, SIT_V4_LOG_STD_MAX)
    return mu, ls.astype(np.float32), h0, h1


def sit_v4_apply_action_np(q_ref, mu, q_default, lim, *, prev_dq=None, ema_beta=SIT_V4_EMA_BETA):
    dq_raw = SIT_V4_RES_CAP_RAD * np.tanh(np.asarray(mu, dtype=np.float32))
    if prev_dq is None:
        delta_q = dq_raw
    else:
        b = np.float32(ema_beta)
        delta_q = b * dq_raw + (np.float32(1.0) - b) * np.asarray(prev_dq, dtype=np.float32)
    target = np.clip(np.asarray(q_ref, dtype=np.float64) + delta_q.astype(np.float64), lim[:, 0], lim[:, 1])
    effective = ((target - np.asarray(q_default, dtype=np.float64)) / 0.5).astype(np.float32)
    return target, effective, delta_q.astype(np.float32)


def load_sit_v4_checkpoint_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == "cm5_sit_direct_v4", "CKPT_ARCH")
        shapes = (
            (SIT_V4_ACTOR_OBS_DIM, SIT_V4_HIDDEN_DIMS[0]),
            (SIT_V4_HIDDEN_DIMS[0] + SIT_V4_CMD_DIM, SIT_V4_HIDDEN_DIMS[1]),
            (SIT_V4_HIDDEN_DIMS[1] + SIT_V4_CMD_DIM, ACTION_DIM),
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

def sit_v4_step_reward_np(
    contact_intent, crouch_active, obj_present, step_t,
    pelvis_x, pelvis_z, bench_x_front, f_mean, f_max, n_ge50, dwell_cur,
    unwanted_max, self_max, foot_sup_min, foot_slip_rmse, foot_pos_err, foot_back_m,
    q_err_sq, qd_err_sq, dy_l, dyaw, roll_deg, pitch_deg,
    root_z_min, tilt_max_deg, jnt_ex_max, fex_max, leg_tau_rms,
    delta_q, prev_delta_q,
):
    op = bool(obj_present)
    ci = bool(contact_intent) and op
    ca = bool(crouch_active)
    in_desc = SIT_V4_APP_START <= step_t < SIT_V4_HOLD_START
    in_hold = SIT_V4_HOLD_START <= step_t < SIT_V4_HOLD_END
    in_rise = SIT_V4_HOLD_END <= step_t < SIT_V4_STAND_END
    a = sit_v4_alpha_np(step_t, ca)
    z_ref = float(SIT_Z_STAND + a * (SIT_V4_Z_LOW - SIT_Z_STAND))
    z_err = abs(float(pelvis_z) - z_ref)
    z_eff = max(0.0, z_err - 0.015) if (ci and in_hold) else z_err
    z_depth = float(np.clip((SIT_Z_STAND - float(pelvis_z)) / 0.180, 0.0, 1.05))

    # 1. Clean Whole-Body Tracking (BeyondMimic / ContactMimic Table 6)
    q_w = 2.5 if (ci and in_hold) else 6.0
    r_track = (
        q_w * math.exp(-float(q_err_sq) / 0.25)
        + 1.2 * math.exp(-float(qd_err_sq) / 4.0)
        + 4.5 * math.exp(-z_eff / 0.085)
        + 3.0 * (1.0 - float(np.clip(z_eff / 0.21, 0.0, 1.0)))
        + 1.0 * math.exp(-(float(dy_l) / 0.04) ** 2)
        + 0.8 * math.exp(-(float(dyaw) / 0.12) ** 2)
        + 0.8 * math.exp(-(float(roll_deg) / 12.0) ** 2)
        + 0.6 * math.exp(-(max(0.0, abs(float(pitch_deg)) - 18.0) / 14.0) ** 2)
        + 1.5 * math.exp(-float(foot_pos_err) / 0.05)
        + 0.5 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 0.8 * float(foot_slip_rmse)
        - 3.5 * float(np.clip((float(foot_back_m) - 0.040) / 0.080, 0.0, 1.5))
    )

    # 2. Clean Binary Contact-Following Reward (ContactMimic Sec. III)
    if not ca:
        r_contact = 2.0 * math.exp(-(float(pelvis_x) / 0.03) ** 2)
    elif not op:
        r_contact = 2.5 * z_depth if in_hold else 0.0
    elif ci:
        x_sit_tgt = float(bench_x_front) - 0.065
        clean_c = (float(unwanted_max) < 1.5) and (float(self_max) < 1.5)
        deep_seated = (
            (float(pelvis_x) <= (float(bench_x_front) - SIT_V4_DEEP_X_BEHIND_M))
            and (float(pelvis_z) <= SIT_V4_DEEP_Z_MAX_M)
            and clean_c
        )
        deep_f = 1.0 if deep_seated else 0.0
        all_ge50 = 1.0 if (n_ge50 >= 10 and deep_seated) else 0.0
        any_ge50 = 1.0 if (n_ge50 > 0 and deep_seated) else 0.0
        high_slam_pen = (
            (10.0 + 6.0 * float(np.clip(float(f_max) / 80.0, 0.0, 2.5)))
            if (float(pelvis_z) > 0.635 and float(f_max) >= 2.0)
            else 0.0
        )
        if in_hold:
            r_sit_x = z_depth * (
                3.0 * math.exp(-abs(float(pelvis_x) - x_sit_tgt) / 0.065)
                + 1.5 * (1.0 - float(np.clip(abs(float(pelvis_x) - x_sit_tgt) / 0.22, 0.0, 1.0)))
            )
            r_contact = (
                r_sit_x
                + 3.5 * float(np.clip(float(f_mean) / 80.0, 0.0, 1.6)) * deep_f
                + 4.0 * (float(n_ge50) / 10.0) * deep_f
                + 4.5 * all_ge50
                + 3.5 * math.exp(-((float(f_mean) - SIT_V4_TARGET_FORCE_N) / 75.0) ** 2) * any_ge50
                + 0.25 * float(min(int(dwell_cur), 40)) * all_ge50
                - 0.015 * float(leg_tau_rms) * any_ge50
                - high_slam_pen
            )
        elif in_desc or in_rise:
            r_contact = z_depth * 1.5 * math.exp(-abs(float(pelvis_x) - a * x_sit_tgt) / 0.075) - high_slam_pen
        else:
            r_contact = 1.0 * math.exp(-(float(pelvis_x) / 0.05) ** 2) - (6.0 if float(f_max) >= 2.0 else 0.0) - high_slam_pen
    else:
        seat_back_off = float(-PELVIS_V4_SEAT_POS[0] + PELVIS_V4_SEAT_HALF[0])
        clear_x = (float(pelvis_x) - seat_back_off) - float(bench_x_front)
        r_contact = (
            (2.5 * z_depth if in_hold else 0.0)
            + 1.5 * float(np.clip((clear_x + 0.010) / 0.045, 0.0, 1.0))
            - (8.0 if float(f_max) >= 0.5 else 0.0)
            - (16.0 if float(f_max) >= 2.0 else 0.0)
        )

    # 3. Clean Regularization & Bounded Safety Guards
    f_pen = (
        4.0 * float(np.clip((float(f_max) - 260.0) / 45.0, 0.0, 1.0))
        + 10.0 * float(np.clip((float(f_max) - 305.0) / 30.0, 0.0, 1.0))
        + 16.0 * float(np.clip((float(f_max) - 335.0) / 30.0, 0.0, 1.5))
    )
    unw_pen = (10.0 + 12.0 * float(np.clip(float(unwanted_max) / 20.0, 0.0, 1.0))) if float(unwanted_max) >= 1.0 else 0.0
    sf_pen = (10.0 + 10.0 * float(np.clip(float(self_max) / 10.0, 0.0, 1.5))) if float(self_max) >= 1.0 else 0.0
    hard_fail = (float(root_z_min) < SIT_V4_GUARD["root_min"]) or (float(tilt_max_deg) > SIT_V4_GUARD["tilt_max"])
    da_sq = float(np.sum(np.square(np.asarray(delta_q, float) - np.asarray(prev_delta_q, float))))
    a_sq = float(np.sum(np.square(np.asarray(delta_q, float))))
    r_reg = (
        -0.05 * da_sq
        - 0.004 * a_sq
        - 0.0002 * (float(leg_tau_rms) ** 2)
        - unw_pen - sf_pen - f_pen
        - (15.0 if hard_fail else 0.0)
        - (6.0 if float(jnt_ex_max) > 0.001 else 0.0)
        - (6.0 if float(fex_max) > 0.05 else 0.0)
    )
    return float(r_track + r_contact + r_reg)


def sit_v4_cpu_eval_disposition(rows):
    by = {r["mode"]: r for r in rows}
    req = tuple(m[0] for m in cm5s.SIT_CPU_EVAL_MODES)
    if not all(k in by for k in req):
        return "HOLD_CM5_SIT"
    if not all(by[k]["survived"] for k in req):
        return "HOLD_CM5_SIT"
    on = by["SIT_NOM_ON"]; off = by["SQUAT_NOM_OFF"]
    ok = (
        on["hold_dwell"] >= SIT_V4_GUARD["sit_dwell_min_controls"]
        and on["bench_force_hold_mean_N"] >= SIT_V4_GUARD["sit_force_mean_min_N"]
        and on["bench_force_peak_N"] <= SIT_V4_GUARD["bench_force_cap_N"]
        and on["pelvis_z_rmse_m"] <= SIT_V4_GUARD["sit_z_rmse_max_m"]
        and on.get("pelvis_x_hold_mean_m", 0.0) <= (BENCH_V4_X_FRONT_NOM - SIT_V4_GUARD["sit_pelvis_x_behind_edge_min_m"])
        and off["fp_controls"] == 0
        and off["bench_force_peak_N"] < 1.0
        and off["pelvis_z_drop_m"] >= SIT_V4_GUARD["squat_z_drop_min_m"]
        and off["pelvis_z_rmse_m"] <= SIT_V4_GUARD["squat_z_rmse_max_m"]
    )
    return "CM5_SIT_V4_DIRECT_PASS_REVIEW" if ok else "HOLD_CM5_SIT"


# ---------------------------------------------------------------------------
# XML Scene Builder (True 0.405 m Chair, x_front = -0.135 m, Zero-Clip Legs)
# ---------------------------------------------------------------------------

def build_cm5_sit_v4_xml_blobs(args, plan, *, presence=True):
    _, compiled, mesh_map, variants = n.cm_inputs(args, plan)
    src = variants["no_object"]
    rob = ET.fromstring(src["cm2_robot.xml"])
    scn = ET.fromstring(src["cm2_scene.xml"])
    mesh_by_name = {Path(k).name: v for k, v in mesh_map.items()}
    for m_el in rob.findall(".//asset/mesh"):
        f = m_el.get("file")
        if f and Path(f).name in mesh_by_name:
            m_el.set("file", str(mesh_by_name[Path(f).name]))
    for inc in scn.findall("include"):
        if inc.get("file") == "cm2_robot.xml":
            inc.set("file", "cm5_sit_v4_robot.xml")

    wb = rob.find("worldbody")
    need(wb is not None, "XML_WORLDBODY")
    pel = wb.find("body[@name='pelvis']")
    need(pel is not None, "XML_PELVIS")
    ET.SubElement(pel, "geom", {
        "name": "pelvis_seat_collision",
        "type": "box",
        "pos": " ".join(f"{v:.6f}" for v in PELVIS_V4_SEAT_POS),
        "size": " ".join(f"{v:.6f}" for v in PELVIS_V4_SEAT_HALF),
        "mass": "0",
        "group": "3",
        "contype": "0",
        "conaffinity": "0",
        "rgba": "0.25 0.52 0.85 0.0",
    })

    if presence:
        bb = ET.SubElement(wb, "body", {
            "name": "cm5_bench_body",
            "mocap": "true",
            "pos": " ".join(f"{v:.6f}" for v in BENCH_V4_NOM_CENTER),
        })
        ET.SubElement(bb, "geom", {
            "name": "cm5_bench",
            "type": "box",
            "size": " ".join(f"{v:.6f}" for v in BENCH_V4_HALF_SIZE),
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.62 0.42 0.24 1.0",
        })
        for lname, ly in (("cm5_bench_leg_L", 0.215), ("cm5_bench_leg_R", -0.215)):
            ET.SubElement(bb, "geom", {
                "name": lname,
                "type": "box",
                "pos": f"-0.115 {ly:.3f} -0.205",
                "size": "0.022 0.022 0.180",
                "contype": "0",
                "conaffinity": "0",
                "rgba": "0.28 0.30 0.34 1.0",
            })
        con = rob.find("contact")
        if con is None:
            con = ET.SubElement(rob, "contact")
        for idx_p, gnm in enumerate(cm5s.SIT_INTENDED_GEOMS):
            ET.SubElement(con, "pair", {
                "name": f"cm5_sit_pair_{idx_p}",
                "geom1": "cm5_bench",
                "geom2": gnm,
                "condim": "3",
                "friction": f"{BENCH_FRICTION_MU:.4f} 0.005 0.0001",
                "solref": BENCH_SOLREF,
            })
        for idx_u, gnm in enumerate(cm5s.SIT_UNWANTED_GEOMS):
            ET.SubElement(con, "pair", {
                "name": f"cm5_sit_unw_{idx_u}",
                "geom1": "cm5_bench",
                "geom2": gnm,
                "condim": "1",
            })
        for leg_nm in ("cm5_bench_leg_L", "cm5_bench_leg_R"):
            for idx_lu, gnm in enumerate(cm5s.SIT_V3_LEG_UNWANTED_GEOMS):
                ET.SubElement(con, "pair", {
                    "name": f"cm5_sit_{leg_nm}_unw_{idx_lu}",
                    "geom1": leg_nm,
                    "geom2": gnm,
                    "condim": "1",
                })
    return ET.tostring(rob, encoding="utf-8"), ET.tostring(scn, encoding="utf-8"), compiled


def _dry_compile_sit_v4_xml(args, plan):
    import mujoco
    out = {}
    with tempfile.TemporaryDirectory(prefix="cm5_sit_v4_plan_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("bench" if presence else "no_bench")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_cm5_sit_v4_xml_blobs(args, plan, presence=presence)
            (sub / "cm5_sit_v4_robot.xml").write_bytes(rob_b)
            (sub / "cm5_sit_v4_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "cm5_sit_v4_scene.xml"))
            need(int(m.nq) == 36 and int(m.nv) == 35 and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pelvis_seat_collision") >= 0, "PLAN_SEAT_GEOM")
            if presence:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cm5_bench_body")
                need(bid >= 0 and int(m.body_mocapid[bid]) == 0, "PLAN_MOCAP_ID")
                need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_L") >= 0, "PLAN_LEG_L")
                need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_R") >= 0, "PLAN_LEG_R")
            out["bench" if presence else "no_bench"] = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nmocap=int(m.nmocap))
    return out


# ---------------------------------------------------------------------------
# Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Eval + LP1 Handshake Test
# ---------------------------------------------------------------------------

def compile_sit_v4_cpu_eval(args, plan, ep, *, presence=True):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_EVAL_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_sit_v4_xml_blobs(args, plan, presence=presence)
    (ep / "cm5_sit_v4_robot.xml").write_bytes(rob_b)
    (ep / "cm5_sit_v4_scene.xml").write_bytes(scn_b)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm5_sit_v4_scene.xml"))
    model.opt.iterations = 50
    model.opt.ls_iterations = 20
    ids = dict(
        bench=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench") if presence else -1,
        bench_mocap=int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cm5_bench_body")]) if presence else -1,
        leg_l=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_L") if presence else -1,
        leg_r=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_R") if presence else -1,
        seat=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pelvis_seat_collision"),
        left_thigh=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_thigh"),
        right_thigh=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_thigh"),
        left_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
    )
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_sit_v4_cpu_eval_episode(args, plan, ep, q_default, sit_policy, mode_spec, *, collect_probe=False):
    mode_name, presence, contact_intent, crouch_active, bench_dx = mode_spec
    mj, model, ids, lim, eff = compile_sit_v4_cpu_eval(args, plan, ep, presence=presence)
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    if presence:
        data.mocap_pos[ids["bench_mocap"]] = BENCH_V4_NOM_CENTER + np.array([bench_dx, 0.0, 0.0])
        data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    ref_tab = build_sit_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
    bench_x_front = BENCH_V4_X_FRONT_NOM + float(bench_dx)
    seat_gids = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
    leg_gids = ({ids["leg_l"], ids["leg_r"]} if presence else ())
    foot_ids = (ids["left_foot"], ids["right_foot"])
    vel6 = np.zeros(6)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    prev_eff = np.zeros(ACTION_DIM, dtype=np.float32)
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
        actor_obs = build_sit_v4_actor_obs_np(
            sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
            prev_eff, q_default, ref_tab, contact_intent, crouch_active, presence, k,
            data.qpos[:3], bench_x_front, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
        )
        mu, _, h0, h1 = sit_v4_actor_with_hidden_np(sit_policy, actor_obs)
        q_ref_k = ref_tab["q_ref"][k] if crouch_active else q_default
        target, effective, delta_q = sit_v4_apply_action_np(q_ref_k, mu, q_default, lim, prev_dq=prev_dq)
        prev_dq = delta_q.copy()

        sub_fb, sub_fl, sub_tau = [], [], []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fb, unw, sup, sf, f_fl, f_fr, _ = cm5s.sit_cpu_contacts(
                mj, model, data, ids["bench"], seat_gids, foot_ids, ids["floor"], leg_gids=leg_gids
            )
            tilt = n.tilt_deg(data.qpos[3:7])
            rz = float(data.qpos[2])
            jex = float(max(0.0, float(np.max(lim[:, 0] - data.qpos[7:36])), float(np.max(data.qpos[7:36] - lim[:, 1]))))
            fex = float(max(0.0, float(np.max(np.abs(data.qfrc_actuator[6:35]) - eff))))
            reason = None
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                reason = "NONFINITE"
            elif rz < SIT_V4_GUARD["root_min"]:
                reason = "ROOT_HEIGHT_MIN"
            elif tilt > SIT_V4_GUARD["tilt_max"]:
                reason = "TILT_MAX"
            elif jex > SIT_V4_GUARD["joint_excess"]:
                reason = "JOINT_LIMIT"
            elif fex > SIT_V4_GUARD["force_excess"]:
                reason = "TORQUE_LIMIT"
            unst = 0 if (sup > 0 or fb > 20.0) else unst + 1
            if fb > SIT_V4_GUARD["bench_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            if unw > SIT_V4_GUARD["unwanted_force_cap_N"] or sf > SIT_V4_GUARD["self_force_cap_N"] or ((not contact_intent) and fb > 2.0):
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= SIT_V4_GUARD["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                if sup > 0:
                    slip_sq_sum += float(np.sum(vel6[3:5] ** 2))
                    slip_n += 1
            sub_fb.append(fb); sub_fl.append(f_fl + f_fr)
            sub_tau.append(float(np.sqrt(np.mean(np.square(data.qfrc_actuator[6 + np.asarray(cm5s.LEG_LOAD_JOINT_IDXS)])))))
            bench_peak = max(bench_peak, fb); unw_peak = max(unw_peak, unw)
            self_peak = max(self_peak, sf); tilt_peak = max(tilt_peak, tilt)
            rz_min = min(rz_min, rz)
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        fb_mean = float(np.mean(sub_fb)) if sub_fb else 0.0
        n_ge50 = sum(1 for v in sub_fb if v >= SIT_V4_GUARD["sit_force_thresh_N"])
        in_hold = SIT_V4_HOLD_START <= k < SIT_V4_HOLD_END
        z_ref = float(ref_tab["z_ref"][k]) if crouch_active else float(SIT_Z_STAND)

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
            deep_ok = float(data.qpos[0]) <= (bench_x_front - SIT_V4_GUARD["sit_pelvis_x_behind_edge_min_m"])
            dw_cur = dw_cur + 1 if (n_ge50 == 10 and deep_ok) else 0
            dw_max = max(dw_max, dw_cur)

        if (not contact_intent) and any(v >= 2.0 for v in sub_fb):
            fp_ctrls += 1
        prev_eff = effective.copy()
        if term is not None:
            end_reason = term
            break

    summary = dict(
        mode=mode_name, presence=bool(presence), contact_intent=bool(contact_intent),
        crouch_active=bool(crouch_active), bench_dx_m=float(bench_dx),
        survived=(end_reason == "HORIZON"), reason=end_reason, actual_controls=ctrl_done,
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
        unwanted_peak=float(unw_peak), self_force_peak=float(self_peak),
        root_tilt_max=float(tilt_peak),
        foot_slip_rmse=float(math.sqrt(slip_sq_sum / max(1, slip_n))),
    )
    pdata = None
    if collect_probe:
        pdata = dict(
            mode=mode_name,
            obs_145=np.asarray(obs_l, dtype=np.float32),
            h0_256=np.asarray(h0_l, dtype=np.float32),
            h1_128=np.asarray(h1_l, dtype=np.float32),
            ref=np.asarray(ref_l, dtype=np.int32),
            gt=np.asarray(gt_l, dtype=np.int32),
        )
    return summary, pdata


def run_sit_v4_handshake_lp1_episode(args, plan, ep, lp1_mat, sit_policy):
    """Live multi-skill composition test: LP1 (20 steps) -> 8-step blend -> V4 Sit (128) -> 8-step blend -> LP1 (32)."""
    mj, model, ids, lim, eff = compile_sit_v4_cpu_eval(args, plan, ep, presence=True)
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    data.mocap_pos[ids["bench_mocap"]] = BENCH_V4_NOM_CENTER.copy()
    data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    q_default = lp1_mat["default"]
    ref_tab = build_sit_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
    seat_gids = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
    leg_gids = {ids["leg_l"], ids["leg_r"]}
    foot_ids = (ids["left_foot"], ids["right_foot"])
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    total_steps = HANDSHAKE_PRE_LP1 + HORIZON + HANDSHAKE_POST_LP1
    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0; end_reason = "HORIZON"
    dw_cur = dw_max = 0; hold_fs = []; post_tilt = 0.0; bench_peak = unw_peak = self_peak = 0.0
    ctrl_done = 0

    for g_k in range(total_steps):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, q_default, phase_vec, history, command=None)
        lp1_target = np.clip((q_default + 0.5 * lp1_mat["act"](obs_103)).astype(np.float64), lim[:, 0], lim[:, 1])

        if g_k < HANDSHAKE_PRE_LP1:
            target = lp1_target
        elif g_k < HANDSHAKE_PRE_LP1 + HORIZON:
            k_sit = g_k - HANDSHAKE_PRE_LP1
            a_obs = build_sit_v4_actor_obs_np(
                sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                history, q_default, ref_tab, True, True, True, k_sit,
                data.qpos[:3], BENCH_V4_X_FRONT_NOM, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
            )
            mu, _, _, _ = sit_v4_actor_with_hidden_np(sit_policy, a_obs)
            sit_target, _, delta_q = sit_v4_apply_action_np(ref_tab["q_ref"][k_sit], mu, q_default, lim, prev_dq=prev_dq)
            prev_dq = delta_q.copy()
            if k_sit < HANDSHAKE_BLEND:
                w = float(k_sit + 1) / float(HANDSHAKE_BLEND)
                target = (1.0 - w) * lp1_target + w * sit_target
            else:
                target = sit_target
        else:
            k_post = g_k - (HANDSHAKE_PRE_LP1 + HORIZON)
            if k_post < HANDSHAKE_BLEND:
                a_obs = build_sit_v4_actor_obs_np(
                    sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                    history, q_default, ref_tab, False, False, True, HORIZON - 1,
                    data.qpos[:3], BENCH_V4_X_FRONT_NOM, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
                )
                mu, _, _, _ = sit_v4_actor_with_hidden_np(sit_policy, a_obs)
                sit_target, _, delta_q = sit_v4_apply_action_np(q_default, mu, q_default, lim, prev_dq=prev_dq)
                prev_dq = delta_q.copy()
                w = float(k_post + 1) / float(HANDSHAKE_BLEND)
                target = (1.0 - w) * sit_target + w * lp1_target
            else:
                target = lp1_target

        effective = ((target - np.asarray(q_default, np.float64)) / 0.5).astype(np.float32)
        sub_fb = []; term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fb, unw, sup, sf, _, _, _ = cm5s.sit_cpu_contacts(
                mj, model, data, ids["bench"], seat_gids, foot_ids, ids["floor"], leg_gids=leg_gids
            )
            tilt = n.tilt_deg(data.qpos[3:7])
            rz = float(data.qpos[2])
            if g_k >= HANDSHAKE_PRE_LP1 + HORIZON:
                post_tilt = max(post_tilt, tilt)
            unst = 0 if (sup > 0 or fb > 20.0) else unst + 1
            reason = None
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                reason = "NONFINITE"
            elif rz < SIT_V4_GUARD["root_min"]:
                reason = "ROOT_HEIGHT_MIN"
            elif tilt > SIT_V4_GUARD["tilt_max"]:
                reason = "TILT_MAX"
            elif fb > SIT_V4_GUARD["bench_force_cap_N"]:
                reason = "CONTACT_FORCE_CAP"
            elif unw > SIT_V4_GUARD["unwanted_force_cap_N"] or sf > SIT_V4_GUARD["self_force_cap_N"]:
                reason = "UNINTENDED_CONTACT"
            elif unst * 0.002 >= SIT_V4_GUARD["unsupported_s"]:
                reason = "FOOT_SUPPORT_LOST"
            sub_fb.append(fb)
            bench_peak = max(bench_peak, fb); unw_peak = max(unw_peak, unw); self_peak = max(self_peak, sf)
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        if HANDSHAKE_PRE_LP1 + SIT_V4_HOLD_START <= g_k < HANDSHAKE_PRE_LP1 + SIT_V4_HOLD_END:
            hold_fs.append(float(np.mean(sub_fb)) if sub_fb else 0.0)
            n_ge50 = sum(1 for v in sub_fb if v >= SIT_V4_GUARD["sit_force_thresh_N"])
            deep_ok = float(data.qpos[0]) <= (BENCH_V4_X_FRONT_NOM - SIT_V4_DEEP_X_BEHIND_M)
            dw_cur = dw_cur + 1 if (n_ge50 == 10 and deep_ok) else 0
            dw_max = max(dw_max, dw_cur)

        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    return dict(
        mode="SIT_HANDSHAKE_LP1",
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=ctrl_done,
        total_controls=total_steps,
        hold_dwell=int(dw_max),
        bench_force_hold_mean_N=float(np.mean(hold_fs)) if hold_fs else 0.0,
        bench_force_peak_N=float(bench_peak),
        unwanted_peak=float(unw_peak),
        self_force_peak=float(self_peak),
        post_lp1_tilt_max=float(post_tilt),
    )


def run_sit_v4_linear_probe(probe_eps):
    """§4.6 Table 4 Linear Probe separating pure 96D proprioception from 145D obs & 128D Layer 2."""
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
        obs_proprio_96=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_145")[:, :SIT_V4_PROPRIO_DIM], ytr, _cat(te, "obs_145")[:, :SIT_V4_PROPRIO_DIM], yte),
        obs_145=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_145"), ytr, _cat(te, "obs_145"), yte),
        layer2_128=cm4exp.fit_eval_linear_probe_np(_cat(tr, "h1_128"), ytr, _cat(te, "h1_128"), yte),
        n_train=int(len(ytr)),
        n_test=int(len(yte)),
    )


# ---------------------------------------------------------------------------
# MJX Compilation, Direct-PD Live Solver Parity Gate, & JAX RSI PPO Engine
# ---------------------------------------------------------------------------

def _compile_mjx_sit_v4_model(args, plan, work_dir):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_sit_v4_xml_blobs(args, plan, presence=True)
    (work_dir / "cm5_sit_v4_robot.xml").write_bytes(rob_b)
    (work_dir / "cm5_sit_v4_scene.xml").write_bytes(scn_b)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm5_sit_v4_scene.xml"))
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
        leg_l=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_L"),
        leg_r=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_bench_leg_R"),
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


def _make_jax_sit_v4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, q_default_np, lim, eff):
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((35,), dtype=jp.float32)
    default_pose = jp.asarray(q_default_np, dtype=jp.float32)
    ref_np = build_sit_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default_np)
    qpos_ref_t = jp.asarray(ref_np["qpos_ref"], dtype=jp.float32)
    qvel_ref_t = jp.asarray(ref_np["qvel_ref"], dtype=jp.float32)
    q_ref_t = jp.asarray(ref_np["q_ref"], dtype=jp.float32)
    qd_ref_t = jp.asarray(ref_np["qd_ref"], dtype=jp.float32)
    z_ref_t = jp.asarray(ref_np["z_ref"], dtype=jp.float32)
    alpha_t = jp.asarray(ref_np["alpha"], dtype=jp.float32)

    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(SIT_V4_RES_CAP_RAD, dtype=jp.float32)
    q_weights = jp.asarray(SIT_V4_Q_WEIGHTS, dtype=jp.float32)
    leg_idx = jp.asarray([6 + i for i in cm5s.LEG_LOAD_JOINT_IDXS], dtype=jp.int32)
    seat_bot_off = float(-PELVIS_V4_SEAT_POS[2] + PELVIS_V4_SEAT_HALF[2])
    seat_back_off = float(-PELVIS_V4_SEAT_POS[0] + PELVIS_V4_SEAT_HALF[0])
    ref_xy = qpos0[:2]
    ref_yaw = jp.float32(n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
    bench_nom = jp.asarray(BENCH_V4_NOM_CENTER, dtype=jp.float32)
    leg_l_gid = int(ids["leg_l"]); leg_r_gid = int(ids["leg_r"])

    base_data = mjx.make_data(mj_model)
    base_data = mjx.forward(mjx_model, base_data.replace(
        qpos=qpos0, qvel=qvel0, ctrl=default_pose,
        mocap_pos=bench_nom.reshape(1, 3),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    ))
    lf_xy0 = base_data.geom_xpos[ids["left_foot"]][:2]
    rf_xy0 = base_data.geom_xpos[ids["right_foot"]][:2]

    def actor_dist(pol, a_obs):
        ly = pol["layers"]; cmd = a_obs[..., SIT_V4_PROPRIO_DIM:]
        h0 = jp.tanh(a_obs @ ly["0"]["w"] + ly["0"]["b"])
        h1 = jp.tanh(jp.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
        mu = jp.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
        ls = jp.clip(pol["log_std"], SIT_V4_LOG_STD_MIN, SIT_V4_LOG_STD_MAX)
        return mu, jp.broadcast_to(ls, mu.shape)

    def critic_val(val_p, c_obs):
        z = c_obs
        for i in range(3):
            z = z @ val_p[str(i)]["w"] + val_p[str(i)]["b"]
            if i < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def _build_obs(d, ci, ca, op, bx_front, step_t, prev_eff, cached_c=None):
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
        op_b = op > 0; ci_b = (ci > 0) & op_b; ca_b = ca > 0
        in_hold = (step_t >= SIT_V4_HOLD_START) & (step_t < SIT_V4_HOLD_END)
        in_act = (step_t >= SIT_V4_APP_START) & (step_t < SIT_V4_STAND_END)
        c_bar = (ci_b & in_hold).astype(jp.float32)
        alpha = jp.where(ca_b, alpha_t[t_cl], jp.float32(0.0))
        z_ref = jp.where(ca_b, z_ref_t[t_cl], jp.float32(SIT_Z_STAND))
        qref_rel = jp.where(ca_b, q_ref_t[t_cl] - default_pose, jp.zeros((ACTION_DIM,), dtype=jp.float32))
        pel = d.qpos[:3]
        z_ref_n = (z_ref - jp.float32(SIT_V4_Z_LOW)) / jp.float32(SIT_Z_STAND - SIT_V4_Z_LOW)
        z_err = (z_ref - pel[2]) / jp.float32(0.15)
        x_bf = jp.where(op_b, bx_front, jp.float32(BENCH_V4_X_FRONT_NOM))
        b_edge = jp.stack([x_bf, jp.float32(0.0), jp.float32(BENCH_V4_Z_TOP)])
        b_rel = jp.where(ca_b, (R.T @ (b_edge - pel)) / jp.float32(0.5), jp.zeros(3, dtype=jp.float32))
        bx_obs = jp.where(op_b, jp.clip((x_bf - jp.float32(BENCH_V4_X_FRONT_NOM)) / jp.float32(0.05), -2.0, 2.0), jp.float32(0.0))
        cue = jp.where(ca_b, jp.stack([alpha, in_hold.astype(jp.float32), in_act.astype(jp.float32)]), jp.zeros(3, dtype=jp.float32))

        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        drift = jp.stack([(cy * dx_w + sy * dy_w) / 0.1, (-sy * dx_w + cy * dy_w) / 0.1, jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw)) / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        pel_xz = jp.stack([(pel[0] - ref_xy[0]) / 0.1, (pel[2] - jp.float32(SIT_Z_STAND)) / 0.15])
        a_obs = jp.concatenate([
            proprio_96,
            jp.stack([c_bar, ci_b.astype(jp.float32), ca_b.astype(jp.float32), alpha, z_ref_n, z_err]),
            qref_rel, b_rel, jp.stack([bx_obs]), cue, drift, clock, pel_xz,
        ])
        if cached_c is None:
            fb, unw, sf, fl, fr, _, _ = cm5s.mjx_bench_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["bench"], ids["seat"], ids["left_thigh"], ids["right_thigh"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
                leg_l_gid=leg_l_gid, leg_r_gid=leg_r_gid,
            )
        else:
            fb, unw, sf, fl, fr = cached_c
        seat_gz = jp.clip(((pel[2] - jp.float32(seat_bot_off)) - jp.float32(BENCH_V4_Z_TOP)) / 0.1, -1.0, 3.0)
        seat_gx = jp.clip(((pel[0] - jp.float32(seat_back_off)) - x_bf) / 0.1, -2.0, 3.0)
        tau_rms = jp.sqrt(jp.mean(d.qfrc_actuator[leg_idx] ** 2) + 1e-8)
        priv = jp.stack([fb / 100.0, unw / 10.0, sf / 10.0, seat_gz, seat_gx, fl / 300.0, fr / 300.0, tau_rms / 50.0])
        return a_obs, jp.concatenate([a_obs, priv])

    def reset_single(key, mode_id, ci, ca, op, use_rsi):
        k_px, k_t = jax.random.split(key)
        pert_x = jax.random.uniform(k_px, (), minval=cm5s.SIT_PERTURB_X_RANGE[0], maxval=cm5s.SIT_PERTURB_X_RANGE[1])
        is_pert = (mode_id == cm5s.SMODE_PERT_SIT_ON) | (mode_id == cm5s.SMODE_PERT_SQUAT_OFF)
        dx = jp.where(op == 0, jp.float32(BENCH_NO_OBJECT_X), jp.where(is_pert, pert_x, jp.float32(0.0)))
        bpos = (bench_nom + jp.array([dx, 0.0, 0.0], dtype=jp.float32)).reshape(1, 3)
        bx_front = jp.float32(BENCH_V4_X_FRONT_NOM) + jp.where(op == 0, jp.float32(0.0), jp.where(is_pert, pert_x, jp.float32(0.0)))

        t_rsi = jax.random.randint(k_t, (), SIT_V4_RSI_RANGE[0], SIT_V4_RSI_RANGE[1]).astype(jp.int32)
        do_rsi = (use_rsi > 0) & (ca > 0)
        t0 = jp.where(do_rsi, t_rsi, jp.int32(0))
        qp_init = jp.where(do_rsi, qpos_ref_t[t0], qpos0)
        qv_init = jp.where(do_rsi, qvel_ref_t[t0], qvel0)
        ctrl_init = jp.where(do_rsi, q_ref_t[t0], default_pose)
        eff_init = (ctrl_init - default_pose) / jp.float32(0.5)

        d = mjx.forward(mjx_model, base_data.replace(qpos=qp_init, qvel=qv_init, ctrl=ctrl_init, mocap_pos=bpos))
        a_obs, c_obs = _build_obs(d, ci, ca, op, bx_front, t0, eff_init)
        return dict(
            data=d, mode_id=mode_id, ci=ci, ca=ca, op=op, bx_front=bx_front,
            step_t=t0, prev_eff=eff_init, prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            dw_cur=jp.int32(0), dw_max=jp.int32(0), pel_z_min=qp_init[2],
            pel_x_hold_sum=jp.float32(0.0), hold_steps=jp.int32(0),
            actor_obs=a_obs, critic_obs=c_obs,
        )

    def step_single(env_st, z_act):
        step_t = env_st["step_t"]
        t_cl = jp.clip(step_t, 0, HORIZON)
        ca_b = env_st["ca"] > 0
        q_ref_k = jp.where(ca_b, q_ref_t[t_cl], default_pose)
        qd_ref_k = jp.where(ca_b, qd_ref_t[t_cl], jp.zeros((ACTION_DIM,), dtype=jp.float32))
        dq_raw = res_cap * jp.tanh(z_act)
        delta_q = jp.float32(SIT_V4_EMA_BETA) * dq_raw + jp.float32(1.0 - SIT_V4_EMA_BETA) * env_st["prev_dq"]
        target = jp.clip(q_ref_k + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(0.5)
        d0 = env_st["data"].replace(ctrl=target)

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur)
            fb, unw, sf, fl, fr, sup, ok = cm5s.mjx_bench_contacts(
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
        n_ge50 = jp.sum((fb_s >= jp.float32(SIT_V4_GUARD["sit_force_thresh_N"])).astype(jp.int32))
        unw_max = jp.max(unw_s); sf_max = jp.max(sf_s); sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s); fex_max = jp.max(fex_s)
        leg_tau_rms = jp.mean(tau_s); all_fin = jp.all(fin_s)

        op_b = env_st["op"] > 0; ci_b = (env_st["ci"] > 0) & op_b
        bx_front = env_st["bx_front"]
        in_desc = (step_t >= SIT_V4_APP_START) & (step_t < SIT_V4_HOLD_START)
        in_hold = (step_t >= SIT_V4_HOLD_START) & (step_t < SIT_V4_HOLD_END)
        in_rise = (step_t >= SIT_V4_HOLD_END) & (step_t < SIT_V4_STAND_END)
        alpha = jp.where(ca_b, alpha_t[t_cl], jp.float32(0.0))
        z_ref = jp.where(ca_b, z_ref_t[t_cl], jp.float32(SIT_Z_STAND))
        pel_x = d_post.qpos[0]; pel_z = d_post.qpos[2]
        z_err = jp.abs(pel_z - z_ref)
        z_eff = jp.where(ci_b & in_hold, jp.maximum(0.0, z_err - 0.015), z_err)
        z_depth = jp.clip((jp.float32(SIT_Z_STAND) - pel_z) / jp.float32(0.180), 0.0, 1.05)

        clean_c = (unw_max < 1.5) & (sf_max < 1.5)
        deep_seated = (pel_x <= (bx_front - jp.float32(SIT_V4_DEEP_X_BEHIND_M))) & (pel_z <= jp.float32(SIT_V4_DEEP_Z_MAX_M)) & clean_c
        deep_dw_ok = (
            (pel_x <= (bx_front - jp.float32(SIT_V4_GUARD["sit_pelvis_x_behind_edge_min_m"])))
            & (pel_z <= jp.float32(SIT_V4_DEEP_Z_MAX_M))
            & (unw_max < jp.float32(SIT_V4_GUARD["unwanted_force_cap_N"]))
            & (sf_max < jp.float32(SIT_V4_GUARD["self_force_cap_N"]))
        )
        dw_cur = jp.where(in_hold & (n_ge50 >= 10) & deep_dw_ok, env_st["dw_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_cur"]))
        dw_max = jp.maximum(env_st["dw_max"], dw_cur)
        pel_z_min = jp.minimum(env_st["pel_z_min"], rz_min)
        pel_x_hold_sum = env_st["pel_x_hold_sum"] + jp.where(in_hold, pel_x, jp.float32(0.0))
        hold_steps = env_st["hold_steps"] + in_hold.astype(jp.int32)
        pel_x_hold_mean = pel_x_hold_sum / jp.maximum(hold_steps.astype(jp.float32), jp.float32(1.0))

        # Orientation (roll, pitch, yaw) & foot tracking
        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        roll_deg = jp.degrees(jp.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)))
        pitch_deg = jp.degrees(jp.arcsin(jp.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)))
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))

        lf_xy = d_post.geom_xpos[ids["left_foot"]][:2]
        rf_xy = d_post.geom_xpos[ids["right_foot"]][:2]
        foot_pos_err = 0.5 * (jp.linalg.norm(lf_xy - lf_xy0) + jp.linalg.norm(rf_xy - rf_xy0))
        foot_back_m = jp.maximum(jp.float32(0.0), jp.maximum(lf_xy0[0] - lf_xy[0], rf_xy0[0] - rf_xy[0]))

        q_err_sq = jp.mean(q_weights * ((d_post.qpos[7:36] - q_ref_k) ** 2))
        qd_err_sq = jp.mean(q_weights * ((d_post.qvel[6:35] - qd_ref_k) ** 2))

        # 1. Clean Whole-Body Tracking (Table 6)
        q_w = jp.where(ci_b & in_hold, jp.float32(2.5), jp.float32(6.0))
        r_track = (
            q_w * jp.exp(-q_err_sq / 0.25)
            + 1.2 * jp.exp(-qd_err_sq / 4.0)
            + 4.5 * jp.exp(-z_eff / 0.085)
            + 3.0 * (1.0 - jp.clip(z_eff / 0.21, 0.0, 1.0))
            + 1.0 * jp.exp(-((dy_l / 0.04) ** 2))
            + 0.8 * jp.exp(-((dyaw / 0.12) ** 2))
            + 0.8 * jp.exp(-((roll_deg / 12.0) ** 2))
            + 0.6 * jp.exp(-((jp.maximum(0.0, jp.abs(pitch_deg) - 18.0) / 14.0) ** 2))
            + 1.5 * jp.exp(-foot_pos_err / 0.05)
            + 0.5 * (sup_min >= 2).astype(jp.float32)
            - 0.8 * slip_rmse
            - 3.5 * jp.clip((foot_back_m - jp.float32(0.040)) / jp.float32(0.080), 0.0, 1.5)
        )

        # 2. Clean Binary Contact-Following Reward (Sec. III)
        x_sit_tgt = bx_front - jp.float32(0.065)
        deep_f = deep_seated.astype(jp.float32)
        all_ge50 = ((n_ge50 >= 10) & deep_seated).astype(jp.float32)
        any_ge50 = ((n_ge50 > 0) & deep_seated).astype(jp.float32)
        high_slam_pen = (10.0 + 6.0 * jp.clip(f_max / 80.0, 0.0, 2.5)) * ((pel_z > 0.635) & (f_max >= 2.0)).astype(jp.float32)
        r_sit_hold = (
            z_depth * (
                3.0 * jp.exp(-jp.abs(pel_x - x_sit_tgt) / 0.065)
                + 1.5 * (1.0 - jp.clip(jp.abs(pel_x - x_sit_tgt) / 0.22, 0.0, 1.0))
            )
            + 3.5 * jp.clip(f_mean / 80.0, 0.0, 1.6) * deep_f
            + 4.0 * (n_ge50.astype(jp.float32) / 10.0) * deep_f
            + 4.5 * all_ge50
            + 3.5 * jp.exp(-((f_mean - jp.float32(SIT_V4_TARGET_FORCE_N)) / 75.0) ** 2) * any_ge50
            + 0.25 * jp.minimum(dw_cur.astype(jp.float32), 40.0) * all_ge50
            - 0.015 * leg_tau_rms * any_ge50
            - high_slam_pen
        )
        r_sit_trans = z_depth * 1.5 * jp.exp(-jp.abs(pel_x - alpha * x_sit_tgt) / 0.075) - high_slam_pen
        r_sit_idle = 1.0 * jp.exp(-((pel_x / 0.05) ** 2)) - 6.0 * (f_max >= 2.0).astype(jp.float32) - high_slam_pen
        r_sit_c = jp.where(in_hold, r_sit_hold, jp.where(in_desc | in_rise, r_sit_trans, r_sit_idle))

        clear_x = (pel_x - jp.float32(seat_back_off)) - bx_front
        r_sq_c = (
            2.5 * z_depth * in_hold.astype(jp.float32)
            + 1.5 * jp.clip((clear_x + 0.010) / 0.045, 0.0, 1.0)
            - 8.0 * (f_max >= 0.5).astype(jp.float32)
            - 16.0 * (f_max >= 2.0).astype(jp.float32)
        )
        r_no_obj_c = 2.5 * z_depth * in_hold.astype(jp.float32)
        r_stance_c = 2.0 * jp.exp(-((pel_x / 0.03) ** 2))
        r_contact = jp.where(~ca_b, r_stance_c, jp.where(~op_b, r_no_obj_c, jp.where(ci_b, r_sit_c, r_sq_c)))

        # 3. Clean Regularization & Bounded Safety Guards
        hard_fail = (~all_fin) | (rz_min < jp.float32(SIT_V4_GUARD["root_min"])) | (tilt_max > jp.float32(SIT_V4_GUARD["tilt_max"]))
        f_pen = (
            4.0 * jp.clip((f_max - 260.0) / 45.0, 0.0, 1.0)
            + 10.0 * jp.clip((f_max - 305.0) / 30.0, 0.0, 1.0)
            + 16.0 * jp.clip((f_max - 335.0) / 30.0, 0.0, 1.5)
        )
        unw_pen = (10.0 + 12.0 * jp.clip(unw_max / 20.0, 0.0, 1.0)) * (unw_max >= 1.0).astype(jp.float32)
        sf_pen = (10.0 + 10.0 * jp.clip(sf_max / 10.0, 0.0, 1.5)) * (sf_max >= 1.0).astype(jp.float32)
        r_reg = (
            -0.05 * jp.sum((delta_q - env_st["prev_dq"]) ** 2)
            - 0.004 * jp.sum(delta_q * delta_q)
            - 0.0002 * (leg_tau_rms * leg_tau_rms)
            - unw_pen - sf_pen - f_pen
            - 15.0 * hard_fail.astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32)
            - 6.0 * (fex_max > 0.05).astype(jp.float32)
        )
        rew = jp.where(all_fin, r_track + r_contact + r_reg, jp.float32(-50.0))

        next_t = step_t + 1
        truncated = (next_t >= HORIZON) & (~hard_fail)
        cached_c = (fb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        a_obs_n, c_obs_n = _build_obs(d_post, env_st["ci"], env_st["ca"], env_st["op"], bx_front, next_t, effective, cached_c=cached_c)
        nxt = dict(
            data=d_post, mode_id=env_st["mode_id"], ci=env_st["ci"], ca=env_st["ca"], op=env_st["op"],
            bx_front=bx_front, step_t=next_t, prev_eff=effective, prev_dq=delta_q,
            dw_cur=dw_cur, dw_max=dw_max, pel_z_min=pel_z_min,
            pel_x_hold_sum=pel_x_hold_sum, hold_steps=hold_steps,
            actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        info = dict(
            reward=rew, terminated=hard_fail.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), z_err=z_err, f_mean=f_mean,
            dw_max=dw_max.astype(jp.float32), pel_z_drop=(jp.float32(SIT_Z_STAND) - pel_z_min),
            pel_x_hold_mean=pel_x_hold_mean,
            off_fp=((~ci_b) & (f_max >= 2.0)).astype(jp.float32),
            over_cap=(f_max > jp.float32(SIT_V4_GUARD["bench_force_cap_N"])).astype(jp.float32),
            unw_hit=(unw_max > jp.float32(SIT_V4_GUARD["unwanted_force_cap_N"])).astype(jp.float32),
            self_hit=(sf_max > jp.float32(SIT_V4_GUARD["self_force_cap_N"])).astype(jp.float32),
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
        scaled_r = rewards * jp.float32(SIT_V4_REWARD_SCALE)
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
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], SIT_V4_LOG_STD_MIN, SIT_V4_LOG_STD_MAX))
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
        fb, unw, sf, fl, fr, sup, ok = cm5s.mjx_bench_contacts(
            jp, d1.contact.geom, d1.contact.efc_address, d1.contact.dim,
            d1.contact.dist, d1.contact.includemargin, d1.efc_force,
            ids["bench"], ids["seat"], ids["left_thigh"], ids["right_thigh"],
            ids["floor"], ids["left_foot"], ids["right_foot"],
            leg_l_gid=leg_l_gid, leg_r_gid=leg_r_gid,
        )
        return d1, fb, ok

    return dict(
        base_data=base_data, mjx_single_substep=mjx_single_substep,
        actor_dist=actor_dist, critic_val=critic_val,
        reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector,
        compute_gae=compute_gae, grad_step=grad_step, apply_adam=apply_adam,
        apply_critic_only=apply_critic_only, tx_actor=tx_actor, tx_critic=tx_critic,
    )


def _run_sit_v4_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, q_default, lim):
    """Live Direct 29-DOF pelvis_seat/thigh <-> 0.405 m bench solver parity gate (CPU 50/20 vs MJX 8/8)."""
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = compile_sit_v4_cpu_eval(args, plan, cpu_dir, presence=True)
    cpu_d = mj.MjData(cpu_m)
    ref_tab = build_sit_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
    # Initialize directly at mid-hold balanced CoM-IK state with bench nudged +5 cm under seat to guarantee clean weight-bearing contact!
    k_start = SIT_V4_HOLD_START
    cpu_d.qpos[:] = ref_tab["qpos_ref"][k_start]
    cpu_d.qvel[:] = 0.0
    probe_bpos = BENCH_V4_NOM_CENTER + np.array([0.055, 0.0, 0.0], dtype=np.float64)
    cpu_d.mocap_pos[cids["bench_mocap"]] = probe_bpos
    cpu_d.mocap_quat[cids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(cpu_m, cpu_d)

    d_mjx = engine["base_data"]
    bench_pos_err = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["bench"]], float) - BENCH_V4_NOM_CENTER)))
    need(bench_pos_err < 1e-5, f"PARITY_BENCH_POS_{bench_pos_err:.6g}")

    seat_gids = {cids["seat"], cids["left_thigh"], cids["right_thigh"]}
    leg_gids = {cids["leg_l"], cids["leg_r"]}
    foot_ids = (cids["left_foot"], cids["right_foot"])
    probe_bpos_32 = probe_bpos.astype(np.float32).reshape(1, 3)

    cpu_act = mjx_act = cpu_zero = mjx_zero = 0
    diffs = []; cpu_f_max = mjx_f_max = 0.0; min_rz = 10.0

    target = np.clip(ref_tab["q_ref"][k_start].astype(np.float64), lim[:, 0], lim[:, 1])
    for _ in range(30):
        min_rz = min(min_rz, float(cpu_d.qpos[2]))
        for _ in range(10):
            d_sync = d_mjx.replace(
                qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
            )
            _, fb_m, ok_m = engine["mjx_single_substep"](d_sync, target.astype(np.float32), probe_bpos_32)
            need(bool(ok_m), "PARITY_MJX_NONFINITE")
            fb_mv = float(fb_m)
            cpu_d.ctrl[:] = target
            mj.mj_step(cpu_m, cpu_d)
            fb_c, _, _, _, _, _, has_sb = cm5s.sit_cpu_contacts(
                mj, cpu_m, cpu_d, cids["bench"], seat_gids, foot_ids, cids["floor"], leg_gids=leg_gids
            )
            cpu_f_max = max(cpu_f_max, fb_c); mjx_f_max = max(mjx_f_max, fb_mv)
            if has_sb:
                cpu_act += 1
                if fb_c == 0.0: cpu_zero += 1
                mjx_act += 1
                if fb_mv == 0.0: mjx_zero += 1
                diffs.append(abs(fb_c - fb_mv))

    mean_diff = float(np.mean(diffs)) if diffs else 999.0
    cpu_zero_rate = float(cpu_zero / max(1, cpu_act))
    mjx_zero_rate = float(mjx_zero / max(1, mjx_act))
    diff_cap = max(15.0, 0.05 * cpu_f_max)
    passed = (
        bench_pos_err < 1e-5 and cpu_act >= 15 and mjx_act >= 15
        and cpu_zero_rate <= 0.10 and abs(mjx_zero_rate - cpu_zero_rate) <= 0.05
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
    need(phase == CM5_SIT_V4_PHASE, "EXPECTED_SIT_V4_PHASE")
    tag = "CM5_SIT_V4"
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
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_sit_v4_model(args, plan, work_dir)
    engine = _make_jax_sit_v4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, q_default, lim, eff)

    seed_v = 26022401
    params_np = init_sit_v4_params_np(seed=seed_v)
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])

    modes_np, ci_np, ca_np, op_np = cm5s.make_sit_env_specs(N_ENVS)
    # Alternate 50% RSI / 50% t=0 inside every active mode (STANCE always t=0)
    rsi_np = ((np.arange(N_ENVS) % 2 == 1) & (ca_np > 0)).astype(np.int32)
    zero_rsi_np = np.zeros(N_ENVS, dtype=np.int32)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    ci_j = jp.asarray(ci_np, dtype=jp.int32); ca_j = jp.asarray(ca_np, dtype=jp.int32); op_j = jp.asarray(op_np, dtype=jp.int32)
    rsi_j = jp.asarray(rsi_np, dtype=jp.int32); zero_rsi_j = jp.asarray(zero_rsi_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_r0 = jax.random.split(key)
    st0 = engine["reset_batch"](jax.random.split(k_r0, N_ENVS), modes, ci_j, ca_j, op_j, zero_rsi_j)
    jax.block_until_ready(st0)

    mu0_jx, _ = engine["actor_dist"](pol_p, st0["actor_obs"][0])
    mu0_np, _, _, _ = sit_v4_actor_with_hidden_np(params_np["policy"], np.asarray(st0["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    need(float(np.max(np.abs(mu0_jx_np))) == 0.0 and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-6, "ZERO_INIT")

    parity = _run_sit_v4_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, q_default, lim)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_actor = float(SIT_V4_LR_ACTOR_INIT)
    lr_critic = float(SIT_V4_LR_CRITIC)
    rollout_logs = []; best_score = -1e9; best_policy_np = None; best_rollout = -1

    # Full-episode (t=0) masks for honest BEST checkpoint selection & telemetry
    is_t0 = (rsi_np == 0)
    is_rsi = (rsi_np == 1)
    m_on = ((modes_np == cm5s.SMODE_SIT_ON) | (modes_np == cm5s.SMODE_PERT_SIT_ON)) & is_t0
    m_off = ((modes_np == cm5s.SMODE_SQUAT_OFF) | (modes_np == cm5s.SMODE_PERT_SQUAT_OFF)) & is_t0

    for r_idx in range(1, SIT_V4_ROLLOUTS + 1):
        in_warmup = r_idx <= SIT_V4_CRITIC_WARMUP_ROLLOUTS
        key, k_r, k_r0, k_c = jax.random.split(key, 4)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes, ci_j, ca_j, op_j, rsi_j)
        reset_t0_st = engine["reset_batch"](jax.random.split(k_r0, N_ENVS), modes, ci_j, ca_j, op_j, zero_rsi_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, reset_t0_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        in_h_np = np.asarray(traj["in_hold"]) > 0.5
        zerr_arr = np.asarray(traj["z_err"])
        f_arr = np.asarray(traj["f_mean"])
        dw_end = np.asarray(traj["dw_max"][-1])
        drop_end = np.asarray(traj["pel_z_drop"][-1])
        term_sum = np.sum(np.asarray(traj["terminated"]), axis=0)

        off_fp = float(np.mean(np.sum(np.asarray(traj["off_fp"]), axis=0)[m_off] > 0.5))
        over_cap = float(np.mean(np.sum(np.asarray(traj["over_cap"]), axis=0)[m_on] > 0.5))
        unw_rate = float(np.mean(np.sum(np.asarray(traj["unw_hit"]), axis=0)[is_t0] > 0.5))
        self_rate = float(np.mean(np.sum(np.asarray(traj["self_hit"]), axis=0)[is_t0] > 0.5))
        on_slip_cms = 100.0 * float(np.mean(np.asarray(traj["slip_mps"])[:, m_on]))
        on_dw = float(np.mean(dw_end[m_on]))
        on_ge20 = float(np.mean(dw_end[m_on] >= 20.0))
        on_h_mask = in_h_np[:, m_on]
        off_h_mask = in_h_np[:, m_off]
        on_f_mean = float(np.mean(f_arr[:, m_on][on_h_mask])) if np.any(on_h_mask) else 0.0
        on_z_cm = 100.0 * float(np.mean(zerr_arr[:, m_on][on_h_mask])) if np.any(on_h_mask) else 19.0
        off_z_cm = 100.0 * float(np.mean(zerr_arr[:, m_off][off_h_mask])) if np.any(off_h_mask) else 19.0
        off_drop_cm = 100.0 * float(np.mean(drop_end[m_off]))
        on_pel_x_cm = 100.0 * float(np.mean(np.asarray(traj["pel_x_hold_mean"][-1])[m_on]))
        t0_fall_rate = float(np.mean(term_sum[is_t0] > 0.5))
        rsi_fall_rate = float(np.mean(term_sum[is_rsi] > 0.5)) if np.any(is_rsi) else 0.0

        score = (
            6.0 * on_ge20 + 0.16 * on_dw + 3.0 * min(on_f_mean / 130.0, 1.4)
            + 0.30 * min(off_drop_cm, 19.0) - 0.30 * (on_z_cm + off_z_cm)
            - 0.30 * max(0.0, on_pel_x_cm - 100.0 * (BENCH_V4_X_FRONT_NOM - SIT_V4_DEEP_X_BEHIND_M))
            - 6.0 * off_fp - 4.0 * over_cap - 7.0 * unw_rate - 7.0 * self_rate - 10.0 * t0_fall_rate
        )
        pol_before = pol_p

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = HORIZON * N_ENVS; mb_size = n_total // SIT_V4_MINIBATCHES
        kl_vals, vl_vals = [], []; soft_stopped = False
        # Cold-start Adam step protection on first actor rollout after critic warmup
        lr_eff = 0.5 * lr_actor if (r_idx == SIT_V4_CRITIC_WARMUP_ROLLOUTS + 1) else lr_actor
        for ep_i in range(SIT_V4_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(SIT_V4_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                ag, vg, am, vl, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                if in_warmup:
                    val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vg, jp.float32(lr_critic))
                    adam_updates += 1; kl_vals.append(0.0); vl_vals.append(float(vl))
                else:
                    kl = float(am["approx_kl"])
                    need(kl <= SIT_V4_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                    if kl >= SIT_V4_SOFT_KL:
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
                lr_actor = max(SIT_V4_LR_ACTOR_MIN, lr_actor * 0.75)
            elif mean_kl < 0.016 and not soft_stopped:
                lr_actor = min(SIT_V4_LR_ACTOR_MAX, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, warmup=in_warmup, adam_updates=adam_updates, lr_actor=lr_used, mean_kl=mean_kl,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=float(np.mean(np.sum(np.asarray(traj["reward"])[:, is_t0], axis=0))),
            on_dw=on_dw, on_ge20=on_ge20, on_f_mean_N=on_f_mean, on_z_cm=on_z_cm,
            off_z_cm=off_z_cm, off_drop_cm=off_drop_cm, on_pel_x_cm=on_pel_x_cm,
            off_fp=off_fp, over_cap=over_cap, unw_rate=unw_rate, self_rate=self_rate,
            on_slip_cms=on_slip_cms, tilt_max=float(np.max(np.asarray(traj["tilt_max"])[:, is_t0])),
            fall_rate=t0_fall_rate, rsi_fall_rate=rsi_fall_rate, score=score,
        )
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)
        if (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score; best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np; best_rollout = SIT_V4_ROLLOUTS
    ckpts_dir = slot / "checkpoints"; ckpts_dir.mkdir(mode=0o700)
    best_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_BEST.npz", best_policy_np,
        dict(arch="cm5_sit_direct_v4", phase=phase, role="BEST", rollout=best_rollout, score=best_score),
    )
    final_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_FINAL.npz", final_policy_np,
        dict(arch="cm5_sit_direct_v4", phase=phase, role="FINAL", rollout=SIT_V4_ROLLOUTS, adam=adam_updates),
    )

    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / f"policy_{tag}_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / f"policy_{tag}_FINAL.npz", final_rec))
    for role, cpath, crec in unique_ckpts:
        pol, _ = load_sit_v4_checkpoint_npz(cpath)
        rdir = slot / f"cpu_eval_{role.lower()}"; rdir.mkdir(mode=0o700)
        ep_rows, probe_eps = [], []
        for idx_e, spec in enumerate(cm5s.SIT_CPU_EVAL_MODES):
            ep_dir = rdir / f"episode_{idx_e:02d}"; ep_dir.mkdir(mode=0o700)
            row, pdata = run_sit_v4_cpu_eval_episode(args, plan, ep_dir, q_default, pol, spec, collect_probe=True)
            ep_rows.append(row); probe_eps.append(pdata)
            print(f"{tag}_CPU_{role}", json.dumps(row, sort_keys=True), flush=True)
        hs_dir = rdir / "episode_handshake_lp1"; hs_dir.mkdir(mode=0o700)
        hs_row = run_sit_v4_handshake_lp1_episode(args, plan, hs_dir, lp1_mat, pol)
        print(f"{tag}_HANDSHAKE_{role}", json.dumps(hs_row, sort_keys=True), flush=True)
        disp = sit_v4_cpu_eval_disposition(ep_rows)
        lp_tab = run_sit_v4_linear_probe(probe_eps)
        eval_results[role] = dict(checkpoint=crec, disposition=disp, episodes=ep_rows, handshake_lp1=hs_row, linear_probe=lp_tab)

    overall = "CM5_SIT_V4_DIRECT_PASS_REVIEW" if any(v["disposition"] == "CM5_SIT_V4_DIRECT_PASS_REVIEW" for v in eval_results.values()) else "HOLD_CM5_SIT"
    report = dict(
        phase=phase, contract_sha256=phase_sha(phase), lp1_pin=dict(n.CM_LP1_PIN),
        solver_parity=parity, training_transitions=SIT_V4_TRANSITIONS,
        optimizer_updates=adam_updates, optimizer_updates_cap=SIT_V4_MAX_ADAM,
        rollouts=rollout_logs, checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results, disposition=overall, scientific_acceptance=False, continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall, adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    xml_check = _dry_compile_sit_v4_xml(args, plan)
    return dict(
        schema="IARL_CM5_SIT_V4_ADMISSION_1", phase=args.phase, head=args.expected_head,
        host_sha256=phase_sha(args.phase), source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"], lp1_receipt=lp1_mat["receipt"],
        xml_preflight=xml_check, backend_contract=sit_v4_contract(), runtime_authorized=False,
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
            sys.executable, "-B", "-m", "research.cmul.cm5_sit_direct", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < SIT_V4_DEADLINE, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None: gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM5S4_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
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
    ap.add_argument("phase", choices=(CM5_SIT_V4_PHASE,))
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
