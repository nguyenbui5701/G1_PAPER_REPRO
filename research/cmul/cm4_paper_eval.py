"""ContactMimic Paper Scientific Verification Suite on Frozen CM4 Platform.

Implements §4.2 (Fig. 4 near/far controllability), §4.4 (Table 3 BeyondMimic
keypoint-only baseline), §4.5 (Fig. 5 No-Augmentation ablation), and §4.6
(Table 4 Linear Probe on proprioception & Layer-2 representations) strictly
reusing frozen `research/cmul/cm4.py` physics, LP1 parent, and MuJoCo 3.2.7
CPU/MJX stack without modifying any frozen CM4/CM3/UL2-B/CM2 contract.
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
import time

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import host_audit as h
from research.cmul import native_eval as n

CM4_PROBE_PHASE = "cm4-probe"
CM4_PROBE_PERMISSION = "CM4_PROBE_0SGD"
CM4_BM_PHASE = "cm4-bm"
CM4_BM_PERMISSION = "CM4_BM_R2_5M_2560SGD"
CM4_NOAUG_PHASE = "cm4-noaug"
CM4_NOAUG_PERMISSION = "CM4_NOAUG_5M_2560SGD"

CM4_S3_ARCHIVE_SHA = "74625fea2618ea9d68ef4fe70b2c01da7219076c10a7c6ac4ff01d446708fa4e"
CM4_S3_FINAL_PIN = dict(
    file="policy_CM4_S3_FINAL.npz",
    bytes=203158,
    sha256="d4ad5286b6cdbed4da0e8026e0d9cab870934d31b63fd8c4668e01e9c3e0b78f",
    slot="iarl_cm4-s3_native_once_aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389",
    arch="cm4_cmd_skip",
)

ABL_ROLLOUTS = 40
ABL_TRANSITIONS = cm4.N_ENVS * cm4.HORIZON * ABL_ROLLOUTS  # 5,242,880
ABL_MAX_ADAM = ABL_ROLLOUTS * cm4.CM4_EPOCHS * cm4.CM4_MINIBATCHES  # 2,560
PROBE_DEADLINE = 1800
PROBE_OUTPUT_CAP = 64 * 1024**2

# Fig. 4 Controllability Suite: (name, presence, intent_l, intent_r, active_sched, init_cart_x)
FIG4_EVAL_MODES = (
    ("T_NEAR_ON", True, True, True, True, -0.020),
    ("T_NEAR_OFF", True, False, False, False, -0.020),
    ("T_NOM_ON", True, True, True, True, 0.000),
    ("T_NOM_OFF", True, False, False, False, 0.000),
    ("T_FAR_ON", True, True, True, True, 0.020),
    ("T_FAR_OFF", True, False, False, False, 0.020),
    ("LEFT_ON", True, True, False, True, 0.000),
    ("RIGHT_ON", True, False, True, True, 0.000),
)

# Additional 16 diverse perturbation episodes for §4.6 Linear Probe (even=train, odd=test)
PROBE_EXTRA_MODES = (
    ("P_OFF_N22", True, False, False, False, -0.022),
    ("P_OFF_N10", True, False, False, False, -0.010),
    ("P_OFF_P08", True, False, False, False, 0.008),
    ("P_OFF_P18", True, False, False, False, 0.018),
    ("P_L_N20", True, True, False, True, -0.020),
    ("P_L_N08", True, True, False, True, -0.008),
    ("P_L_P08", True, True, False, True, 0.008),
    ("P_L_P18", True, True, False, True, 0.018),
    ("P_R_N20", True, False, True, True, -0.020),
    ("P_R_N08", True, False, True, True, -0.008),
    ("P_R_P08", True, False, True, True, 0.008),
    ("P_R_P18", True, False, True, True, 0.018),
    ("P_B_N16", True, True, True, True, -0.016),
    ("P_B_N06", True, True, True, True, -0.006),
    ("P_B_P06", True, True, True, True, 0.006),
    ("P_B_P16", True, True, True, True, 0.016),
)


def need(ok, label):
    if not ok:
        raise RuntimeError("CM4EXP_" + label)


def probe_contract():
    return dict(
        schema="IARL_CM4_PAPER_PROBE_AND_FIG4_V1",
        parent_cm4_s3_sha256=cm4.s3_contract_sha(),
        cm4_s3_archive_sha256=CM4_S3_ARCHIVE_SHA,
        policy_pin=dict(CM4_S3_FINAL_PIN),
        lp1_pin=dict(n.CM_LP1_PIN),
        fig4_modes=[m[0] for m in FIG4_EVAL_MODES],
        probe_extra_modes=[m[0] for m in PROBE_EXTRA_MODES],
        total_cpu_episodes=len(FIG4_EVAL_MODES) + len(PROBE_EXTRA_MODES),
        total_cpu_controls=(len(FIG4_EVAL_MODES) + len(PROBE_EXTRA_MODES)) * cm4.HORIZON,
        probe_split="stratified_episode_grouped_train_test",
        probe_predictors=["chance", "ref_label", "obs_proprio_103", "obs_131", "layer1_192", "layer2_96"],
        probe_targets=["left_contact", "right_contact", "any_contact"],
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        optimizer_updates_cap=0,
        runtime_authorized=False,
    )


def bm_contract():
    """§4.4 Table 3 BeyondMimic keypoint-only baseline (NO contact cmd, NO contact reward)."""
    return dict(
        cm4.s1_contract(),
        schema="IARL_CM4_PAPER_BEYONDMIMIC_BASELINE_V1",
        execution_revision="cm4_beyondmimic_keypoint_only_r2",
        parent_cm4_s3_sha256=cm4.s3_contract_sha(),
        contact_conditioning_enabled=False,
        contact_reward_enabled=False,
        modes=["BOTH_PUSH", "PERTURBED_BOTH"],
        mode_fractions=[0.70, 0.30],
        rollouts=ABL_ROLLOUTS,
        training_transitions_cap=ABL_TRANSITIONS,
        optimizer_updates_cap=ABL_MAX_ADAM,
        runtime_authorized=False,
    )


def noaug_contract():
    """§4.5 Fig. 5 No-Augmentation ablation (contact cmd + S3 reward, ZERO OFF/NO_OBJ/PERTURBED)."""
    return dict(
        cm4.s3_contract(),
        schema="IARL_CM4_PAPER_NOAUG_ABLATION_V1",
        execution_revision="cm4_no_augmentation_ablation",
        parent_cm4_s3_sha256=cm4.s3_contract_sha(),
        init_policy_pin=None,
        critic_warmup_rollouts=0,
        data_augmentation_enabled=False,
        modes=["LEFT_ONLY", "RIGHT_ONLY", "BOTH_PUSH"],
        mode_fractions=[0.33, 0.33, 0.34],
        rollouts=ABL_ROLLOUTS,
        training_transitions_cap=ABL_TRANSITIONS,
        optimizer_updates_cap=ABL_MAX_ADAM,
        lr_actor_bounds=[cm4.CM4_LR_ACTOR_MIN, cm4.CM4_LR_ACTOR_INIT, cm4.CM4_LR_ACTOR_MAX],
        runtime_authorized=False,
    )


def probe_contract_sha():
    return h.sha(h.canonical(probe_contract()))


def bm_contract_sha():
    return h.sha(h.canonical(bm_contract()))


def noaug_contract_sha():
    return h.sha(h.canonical(noaug_contract()))


def phase_sha(phase):
    if phase == CM4_PROBE_PHASE:
        return probe_contract_sha()
    if phase == CM4_BM_PHASE:
        return bm_contract_sha()
    if phase == CM4_NOAUG_PHASE:
        return noaug_contract_sha()
    raise RuntimeError("CM4EXP_UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == CM4_PROBE_PHASE:
        return CM4_PROBE_PERMISSION
    if phase == CM4_BM_PHASE:
        return CM4_BM_PERMISSION
    if phase == CM4_NOAUG_PHASE:
        return CM4_NOAUG_PERMISSION
    raise RuntimeError("CM4EXP_UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm4.source_admission(head)
    p = Path(__file__).resolve()
    need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", "HEAD:research/cmul/cm4_paper_eval.py"), "SOURCE_FILE_cm4_paper_eval.py")


# ---------------------------------------------------------------------------
# Pure-NumPy hidden-layer extraction, §4.6 linear probe, & ablation kernels
# ---------------------------------------------------------------------------

def cm4_actor_with_hidden_np(policy_params, actor_obs_131):
    """Exact CM4 actor forward returning (mu, log_std, h0_192, h1_96)."""
    x = np.asarray(actor_obs_131, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), cm4.CM4_LOG_STD_MIN, cm4.CM4_LOG_STD_MAX)
    return mu, ls.astype(np.float32), h0, h1


def mask_bm_actor_obs_np(actor_obs_131):
    """Zero out contact command c_bar (103:105) and mode_intent (105:107) for §4.4 keypoint-only baseline."""
    out = np.asarray(actor_obs_131, dtype=np.float32).copy()
    out[..., 103:107] = 0.0
    return out


def make_ablation_env_specs(n_envs=cm4.N_ENVS, *, kind="bm"):
    """Deterministic mode assignment for §4.4 BeyondMimic or §4.5 No-Aug ablation."""
    modes = np.empty(n_envs, dtype=np.int32)
    il = np.zeros(n_envs, dtype=np.int32)
    ir = np.zeros(n_envs, dtype=np.int32)
    op = np.ones(n_envs, dtype=np.int32)
    if kind == "bm":
        n_nom = int(round(0.70 * n_envs))
        modes[:n_nom] = cm4.MODE_BOTH_PUSH
        modes[n_nom:] = cm4.MODE_PERTURBED_MULTI
        il[:] = 1
        ir[:] = 1
    elif kind == "noaug":
        n_l = int(round(0.33 * n_envs))
        n_r = int(round(0.33 * n_envs))
        modes[:n_l] = cm4.MODE_LEFT_ONLY
        il[:n_l] = 1
        modes[n_l : n_l + n_r] = cm4.MODE_RIGHT_ONLY
        ir[n_l : n_l + n_r] = 1
        modes[n_l + n_r :] = cm4.MODE_BOTH_PUSH
        il[n_l + n_r :] = 1
        ir[n_l + n_r :] = 1
    else:
        raise RuntimeError("CM4EXP_BAD_ABL_KIND_" + str(kind))
    return modes, il, ir, op


def cm4_bm_step_reward_np(
    step_t, gap_la, gap_rb, unwanted_max, self_max, f_la_max, f_rb_max, total_part_max,
    foot_sup_min, foot_slip_rmse, root_z_min, tilt_max_deg, jnt_ex_max,
    dx_l, dy_l, dyaw, delta_q, prev_delta_q,
):
    """Pure-NumPy §4.4 BeyondMimic keypoint-only reward (ZERO contact force/dwell/push terms)."""
    in_app = 16 <= step_t < 64
    in_hold = 64 <= step_t < 96
    r_kp = 0.0
    for gap in (gap_la, gap_rb):
        if in_app:
            g_ref = 0.035 - 0.032 * float(np.clip((step_t - 16.0) / 38.0, 0.0, 1.0))
            r_kp += (
                1.5 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 1.5 * math.exp(-abs(gap - g_ref) / 0.025)
            )
        elif in_hold:
            r_kp += (
                2.5 * (1.0 - float(np.clip(max(0.0, gap) / 0.12, 0.0, 1.0)))
                + 3.5 * math.exp(-max(0.0, gap) / 0.015)
            )
        elif step_t >= 100:
            r_kp += 1.2 * float(np.clip(gap / 0.040, 0.0, 1.0))
        else:
            r_kp += 0.8 * float(np.clip(gap / 0.020, 0.0, 1.0))

    drift_m = math.sqrt(dx_l * dx_l + dy_l * dy_l)
    r_stab = (
        1.2 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 2.0 * max(0.0, float(tilt_max_deg) - cm4.CM4_S3_TILT_SOFT_DEG) / 4.5
        - 2.5 * max(0.0, drift_m - cm4.CM4_S3_DRIFT_SOFT_M) / 0.05
        - 0.04 * float(np.sum(np.square(delta_q - prev_delta_q)))
        - 0.005 * float(np.sum(np.square(delta_q)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - 6.0 * (1.0 if f_la_max > 20.0 else 0.0)
        - 6.0 * (1.0 if f_rb_max > 20.0 else 0.0)
        - 6.0 * (1.0 if total_part_max > 25.0 else 0.0)
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
    )
    return float(r_kp + r_stab + r_safe)


def binary_f1_np(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    yp = np.asarray(y_pred, dtype=np.int32).ravel()
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    acc = float(np.mean(yt == yp)) if yt.size > 0 else 0.0
    return dict(f1=float(f1), precision=float(prec), recall=float(rec), accuracy=acc, tp=tp, fp=fp, fn=fn, n=int(yt.size))


def fit_eval_linear_probe_np(X_tr, y_tr, X_te, y_te, l2_grid=(0.1, 1.0, 10.0, 100.0)):
    """Pure-NumPy L2-regularized logistic linear probe (damped IRLS Newton), zero sklearn dependency."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64).ravel()
    yte = np.asarray(y_te, dtype=np.float64).ravel()
    mu = np.mean(Xtr, axis=0, keepdims=True)
    sd = np.std(Xtr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Ztr = np.concatenate([(Xtr - mu) / sd, np.ones((Xtr.shape[0], 1))], axis=1)
    Zte = np.concatenate([(Xte - mu) / sd, np.ones((Xte.shape[0], 1))], axis=1)
    n_tr, d = Ztr.shape
    if np.sum(ytr) == 0 or np.sum(ytr) == n_tr:
        pred = np.full(yte.shape, int(np.mean(ytr) >= 0.5), dtype=np.int32)
        return dict(binary_f1_np(yte, pred), best_l2=0.0, train_f1=binary_f1_np(ytr, np.full(ytr.shape, int(np.mean(ytr) >= 0.5)))["f1"])

    reg_mask = np.ones(d, dtype=np.float64)
    reg_mask[-1] = 0.0  # do not regularize bias

    def _loss(Z, y, w, l2):
        lg = np.clip(Z @ w, -30.0, 30.0)
        nll = np.mean(np.logaddexp(0.0, lg) - y * lg)
        return float(nll + 0.5 * (l2 / len(y)) * np.sum(reg_mask * w * w))

    def _solve(Z, y, l2, max_iter=25):
        n_s = len(y)
        w = np.zeros(d, dtype=np.float64)
        cur_l = _loss(Z, y, w, l2)
        for _ in range(max_iter):
            lg = np.clip(Z @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-lg))
            g = (Z.T @ (p - y)) / n_s + (l2 / n_s) * (reg_mask * w)
            sw = np.maximum(p * (1.0 - p), 1e-4)
            H = (Z.T * sw) @ Z / n_s + np.diag((l2 / n_s) * reg_mask + 1e-4)
            step = np.linalg.solve(H, g)
            # Backtracking line search for guaranteed convex decrease
            alpha = 1.0
            while alpha >= 1.0 / 64.0:
                w_try = w - alpha * step
                l_try = _loss(Z, y, w_try, l2)
                if l_try <= cur_l + 1e-12:
                    w = w_try
                    cur_l = l_try
                    break
                alpha *= 0.5
            if float(np.max(np.abs(alpha * step))) < 1e-5:
                break
        return w

    # Select best l2 using internal interleaved 2-fold split on training set ONLY (zero test leakage)
    idx_a = np.arange(0, n_tr, 2)
    idx_b = np.arange(1, n_tr, 2)
    best_l2 = l2_grid[0]
    best_val_f1 = -1.0
    for l2 in l2_grid:
        Za, ya = Ztr[idx_a], ytr[idx_a]
        Zb, yb = Ztr[idx_b], ytr[idx_b]
        if np.sum(ya) == 0 or np.sum(ya) == len(ya) or len(yb) == 0:
            val_f1 = 0.0
        else:
            w = _solve(Za, ya, l2, max_iter=18)
            val_f1 = binary_f1_np(yb, (Zb @ w) >= 0.0)["f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_l2 = l2

    w_final = _solve(Ztr, ytr, best_l2, max_iter=25)
    tr_res = binary_f1_np(ytr, (Ztr @ w_final) >= 0.0)
    te_res = binary_f1_np(yte, (Zte @ w_final) >= 0.0)
    return dict(te_res, best_l2=float(best_l2), train_f1=float(tr_res["f1"]))


def run_linear_probe_suite(episodes_data):
    """Run §4.6 Table 4 linear probes across stratified episode-grouped train/test split (no leakage)."""
    buckets = {}
    for ep in episodes_data:
        key = (int(np.any(ep["gt_L"] > 0)), int(np.any(ep["gt_R"] > 0)))
        buckets.setdefault(key, []).append(ep)
    tr_eps, te_eps = [], []
    for k in sorted(buckets.keys()):
        for j, ep in enumerate(buckets[k]):
            (tr_eps if j % 2 == 0 else te_eps).append(ep)
    need(len(tr_eps) >= 2 and len(te_eps) >= 2, "PROBE_MIN_EPISODES")

    def _cat(eps, key):
        return np.concatenate([e[key] for e in eps], axis=0)

    X_tr = dict(
        obs_proprio_103=_cat(tr_eps, "obs_131")[:, :103],
        obs_131=_cat(tr_eps, "obs_131"),
        layer1_192=_cat(tr_eps, "h0_192"),
        layer2_96=_cat(tr_eps, "h1_96"),
    )
    X_te = dict(
        obs_proprio_103=_cat(te_eps, "obs_131")[:, :103],
        obs_131=_cat(te_eps, "obs_131"),
        layer1_192=_cat(te_eps, "h0_192"),
        layer2_96=_cat(te_eps, "h1_96"),
    )
    ref_L_te = _cat(te_eps, "ref_L")
    ref_R_te = _cat(te_eps, "ref_R")
    ref_any_te = ((ref_L_te > 0.5) | (ref_R_te > 0.5)).astype(np.int32)

    targets = dict(
        left_contact=(_cat(tr_eps, "gt_L"), _cat(te_eps, "gt_L"), ref_L_te),
        right_contact=(_cat(tr_eps, "gt_R"), _cat(te_eps, "gt_R"), ref_R_te),
        any_contact=(_cat(tr_eps, "gt_any"), _cat(te_eps, "gt_any"), ref_any_te),
    )
    table4 = {}
    for tname, (ytr, yte, ref_te) in targets.items():
        chance_pct = float(100.0 * np.mean(yte))
        chance_f1 = binary_f1_np(yte, np.ones_like(yte))["f1"]
        ref_res = binary_f1_np(yte, ref_te)
        row = dict(
            chance_pos_pct=chance_pct,
            chance_all_pos_f1=float(chance_f1),
            ref_label=ref_res,
            n_train=int(len(ytr)),
            n_test=int(len(yte)),
            train_pos_pct=float(100.0 * np.mean(ytr)),
        )
        for pname in ("obs_proprio_103", "obs_131", "layer1_192", "layer2_96"):
            row[pname] = fit_eval_linear_probe_np(X_tr[pname], ytr, X_te[pname], yte)
        table4[tname] = row
    return table4


# ---------------------------------------------------------------------------
# Diagnostic CPU MuJoCo 3.2.7 (iter=50/20) Evaluator for Fig. 4, Table 3, Fig. 5, Table 4
# ---------------------------------------------------------------------------

def run_cm4_paper_episode(
    args, plan, ep, lp1_material, cm4_policy, mode_spec,
    *, mask_contact_cmd=False, collect_probe=False, terminate_on_unintended_hand=False,
):
    """Run one 128-control CPU MuJoCo iter=50/20 episode returning Fig. 4 / Table 3 / Fig. 5 metrics + optional probe features."""
    mode_name, presence, intent_l, intent_r, active_sched, init_cart_x = mode_spec
    mj, model, ids, lim, eff = cm4.cm4_compile_cpu_eval(args, plan, ep, presence=presence)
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
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(cm4.ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(cm4.ACTION_DIM, dtype=np.float32)
    unst = 0
    end_reason = "HORIZON"

    obs_list, h0_list, h1_list = [], [], []
    refL_list, refR_list, gtL_list, gtR_list = [], [], [], []
    hold_cb_list, hold_imp_la, hold_imp_rb = [], 0.0, 0.0
    hold_gap_l, hold_gap_r = [], []
    hold_sh_tau, hold_wp_tau = [], []
    dw_l_cur = dw_l_max = dw_r_cur = dw_r_max = dw_b_cur = dw_b_max = 0
    fp_l = fp_r = 0
    la_peak = rb_peak = tot_peak = unw_peak = self_peak = 0.0
    tilt_peak = 0.0
    ctrl_done = 0

    for k in range(cm4.HORIZON):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=None)
        base_raw = lp1_material["act"](obs_103)
        cue = cm3.schedule_cue(k, active=active_sched)
        pelvis_pos = data.site_xpos[ids["imu_site"]].copy()
        hl_pos = data.geom_xpos[ids["hand_l"]].copy()
        hr_pos = data.geom_xpos[ids["hand_r"]].copy()
        pa_pos = data.geom_xpos[ids["part_a"]].copy() if presence else cm4.PART_A_LOCAL
        pb_pos = data.geom_xpos[ids["part_b"]].copy() if presence else cm4.PART_B_LOCAL
        cart_x = float(data.qpos[36]) if presence else 0.0
        cart_vx = float(data.qvel[35]) if presence else 0.0
        yaw = n.cm_yaw(data.qpos[3:7])

        actor_obs = cm4.build_cm4_actor_obs_np(
            obs_103, lp1_mean, lp1_std, intent_l, intent_r, k,
            pelvis_pos, sens["imu_matrix"], hl_pos, hr_pos, pa_pos, pb_pos,
            cart_x, cart_vx, cue, data.qpos[:2], yaw, ref_xy, ref_yaw,
            mask_target=(not presence),
        )
        if mask_contact_cmd:
            actor_obs = mask_bm_actor_obs_np(actor_obs)
        mu, _, h0, h1 = cm4_actor_with_hidden_np(cm4_policy, actor_obs)
        target, effective, delta_q = cm3.cm3_apply_action_np(
            base_raw, mu, default, lim, res_cap=cm4.CM4_RES_CAP_RAD, prev_dq=prev_dq, ema_beta=cm4.CM4_RES_EMA_BETA
        )
        prev_dq = delta_q.copy()

        sub_la, sub_rb, sub_tot = [], [], []
        sub_sh, sub_wp = [], []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            pla, prb, tot_f, unw, sup, sf, _ = cm4.cm4_cpu_contacts(
                mj, model, data, ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"], foot_ids, ids["floor"]
            )
            tilt = n.tilt_deg(data.qpos[3:7])
            reason, _, _ = n.violation("cm2", float(data.qpos[2]), tilt, data.qpos[7:36], lim, data.qfrc_actuator[6:35], eff)
            unst = 0 if sup else unst + 1
            if pla > cm4.CM4_GUARD["per_part_force_cap_N"] or prb > cm4.CM4_GUARD["per_part_force_cap_N"] or tot_f > cm4.CM4_GUARD["total_bimanual_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            if unw > 1.0 or sf > 1.0:
                reason = reason or "UNINTENDED_CONTACT"
            if terminate_on_unintended_hand and (((not intent_l) and pla > 1.0) or ((not intent_r) and prb > 1.0)):
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= cm4.CM4_GUARD["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"

            sub_la.append(pla); sub_rb.append(prb); sub_tot.append(tot_f)
            tau = data.qfrc_actuator[6:35]
            sub_sh.append(0.5 * (abs(float(tau[15])) + abs(float(tau[22]))))  # L/R shoulder pitch
            sub_wp.append(float(tau[14]))  # waist pitch torque (signed)
            la_peak = max(la_peak, pla); rb_peak = max(rb_peak, prb); tot_peak = max(tot_peak, tot_f)
            unw_peak = max(unw_peak, unw); self_peak = max(self_peak, sf); tilt_peak = max(tilt_peak, tilt)
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        pa_now = data.geom_xpos[ids["part_a"]] if presence else cm4.PART_A_LOCAL
        pb_now = data.geom_xpos[ids["part_b"]] if presence else cm4.PART_B_LOCAL
        gap_la = cm4._capsule_sphere_gap(data.geom_xpos, data.geom_xmat, ids["hand_l"], pa_now) if presence else 0.5
        gap_rb = cm4._capsule_sphere_gap(data.geom_xpos, data.geom_xmat, ids["hand_r"], pb_now) if presence else 0.5
        la_mean = float(np.mean(sub_la)) if sub_la else 0.0
        rb_mean = float(np.mean(sub_rb)) if sub_rb else 0.0
        n_l = sum(1 for v in sub_la if v >= 1.0)
        n_r = sum(1 for v in sub_rb if v >= 1.0)
        in_hold = 64 <= k < 96
        if collect_probe:
            obs_list.append(actor_obs)
            h0_list.append(h0)
            h1_list.append(h1)
            refL_list.append(1 if (intent_l and in_hold) else 0)
            refR_list.append(1 if (intent_r and in_hold) else 0)
            gtL_list.append(1 if la_mean >= 1.0 else 0)
            gtR_list.append(1 if rb_mean >= 1.0 else 0)

        if in_hold:
            cb_step = int(la_mean >= 1.0) + int(rb_mean >= 1.0)
            hold_cb_list.append(cb_step)
            hold_imp_la += float(np.sum(sub_la)) * 0.002
            hold_imp_rb += float(np.sum(sub_rb)) * 0.002
            hold_gap_l.append(max(0.0, gap_la))
            hold_gap_r.append(max(0.0, gap_rb))
            hold_sh_tau.append(float(np.mean(sub_sh)))
            hold_wp_tau.append(float(np.mean(sub_wp)))
            dw_l_cur = dw_l_cur + 1 if n_l == 10 else 0
            dw_r_cur = dw_r_cur + 1 if n_r == 10 else 0
            dw_b_cur = dw_b_cur + 1 if (n_l == 10 and n_r == 10) else 0
            dw_l_max = max(dw_l_max, dw_l_cur)
            dw_r_max = max(dw_r_max, dw_r_cur)
            dw_b_max = max(dw_b_max, dw_b_cur)

        if (not intent_l) and any(v >= 1.0 for v in sub_la):
            fp_l += 1
        if (not intent_r) and any(v >= 1.0 for v in sub_rb):
            fp_r += 1

        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    final_x = float(data.qpos[36]) if presence else 0.0
    cart_disp = (final_x - float(init_cart_x)) if presence else 0.0
    summary = dict(
        mode=mode_name,
        intent_l=bool(intent_l),
        intent_r=bool(intent_r),
        init_cart_x_m=float(init_cart_x),
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=ctrl_done,
        contact_bodies_mean=float(np.mean(hold_cb_list)) if hold_cb_list else 0.0,
        contact_impulse_LA_Ns=float(hold_imp_la),
        contact_impulse_RB_Ns=float(hold_imp_rb),
        contact_impulse_total_Ns=float(hold_imp_la + hold_imp_rb),
        cart_disp_m=float(cart_disp),
        hand_mpjpe_cm=float(50.0 * (np.mean(hold_gap_l) + np.mean(hold_gap_r))) if hold_gap_l else 0.0,
        shoulder_pitch_torque_abs_mean_Nm=float(np.mean(hold_sh_tau)) if hold_sh_tau else 0.0,
        waist_pitch_torque_mean_Nm=float(np.mean(hold_wp_tau)) if hold_wp_tau else 0.0,
        hold_dwell_L=int(dw_l_max),
        hold_dwell_R=int(dw_r_max),
        hold_dwell_both=int(dw_b_max),
        fp_left_controls=int(fp_l),
        fp_right_controls=int(fp_r),
        pair_LA_peak=float(la_peak),
        pair_RB_peak=float(rb_peak),
        max_fixture_force=float(tot_peak),
        unwanted_peak=float(unw_peak),
        self_force_peak=float(self_peak),
        root_tilt_max=float(tilt_peak),
    )
    probe_data = None
    if collect_probe:
        gtL = np.asarray(gtL_list, dtype=np.int32)
        gtR = np.asarray(gtR_list, dtype=np.int32)
        probe_data = dict(
            mode=mode_name,
            obs_131=np.asarray(obs_list, dtype=np.float32),
            h0_192=np.asarray(h0_list, dtype=np.float32),
            h1_96=np.asarray(h1_list, dtype=np.float32),
            ref_L=np.asarray(refL_list, dtype=np.int32),
            ref_R=np.asarray(refR_list, dtype=np.int32),
            gt_L=gtL,
            gt_R=gtR,
            gt_any=((gtL > 0) | (gtR > 0)).astype(np.int32),
        )
    return summary, probe_data


def summarize_fig4_pairs(rows):
    by = {r["mode"]: r for r in rows}
    out = {}
    for tag, on_k, off_k in (
        ("near_m2cm", "T_NEAR_ON", "T_NEAR_OFF"),
        ("nom_0cm", "T_NOM_ON", "T_NOM_OFF"),
        ("far_p2cm", "T_FAR_ON", "T_FAR_OFF"),
    ):
        a, b = by[on_k], by[off_k]
        out[tag] = dict(
            contact_bodies_on=a["contact_bodies_mean"],
            contact_bodies_off=b["contact_bodies_mean"],
            contact_bodies_drop=a["contact_bodies_mean"] - b["contact_bodies_mean"],
            impulse_on_Ns=a["contact_impulse_total_Ns"],
            impulse_off_Ns=b["contact_impulse_total_Ns"],
            impulse_drop_Ns=a["contact_impulse_total_Ns"] - b["contact_impulse_total_Ns"],
            cart_disp_on_cm=a["cart_disp_m"] * 100.0,
            cart_disp_off_cm=b["cart_disp_m"] * 100.0,
            waist_torque_on_Nm=a["waist_pitch_torque_mean_Nm"],
            waist_torque_off_Nm=b["waist_pitch_torque_mean_Nm"],
            controllable=(a["contact_bodies_mean"] >= 1.0 and b["contact_bodies_mean"] <= 0.05 and a["cart_disp_m"] >= 0.05 and abs(b["cart_disp_m"]) < 0.002),
        )
    return out


# ---------------------------------------------------------------------------
# JAX Ablation Engine (§4.4 BeyondMimic & §4.5 No-Augmentation)
# ---------------------------------------------------------------------------

def _make_jax_ablation_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, *, kind="bm"):
    """JAX/MJX PPO engine for §4.4 (bm: keypoint-only) or §4.5 (noaug: S3 reward w/o aug)."""
    if kind == "noaug":
        return cm4._make_jax_cm4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, s2=False, s3=True)

    # kind == "bm": reuse frozen cm4 S1 engine components with exact CM4 obs layout,
    # masking c_bar + mode_intent ([103:107]=0) & pure kinematic keypoint distance reward.
    need(kind == "bm", "EXPECTED_BM_KIND")
    base_eng = cm4._make_jax_cm4_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, s2=False, s3=False)

    qpos0_rob = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qpos0 = jp.concatenate([qpos0_rob, jp.zeros((1,), dtype=jp.float32)])
    qvel0 = jp.zeros((36,), dtype=jp.float32)
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    res_cap = jp.asarray(cm4.CM4_RES_CAP_RAD, dtype=jp.float32)
    ref_xy = qpos0_rob[:2]
    ref_yaw = jp.float32(n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
    base_data = mjx.make_data(mjx_model)
    base_data = base_data.replace(qpos=qpos0, qvel=qvel0, ctrl=default_pose)

    def _cue_jax(t_i, active_b):
        t = t_i.astype(jp.float32)
        u_up = jp.clip((t - 15.0) / 48.0, 0.0, 1.0)
        a_up = u_up * u_up * (3.0 - 2.0 * u_up)
        u_dn = jp.clip((127.0 - t) / 32.0, 0.0, 1.0)
        a_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
        alpha = jp.where(t < 16.0, 0.0, jp.where(t < 64.0, a_up, jp.where(t < 96.0, 1.0, a_dn)))
        is_hold = ((t >= 64.0) & (t < 96.0)).astype(jp.float32)
        is_act = ((t >= 16.0) & (t < 96.0)).astype(jp.float32)
        return jp.where(active_b, jp.stack([alpha, is_hold, is_act]), jp.zeros(3, dtype=jp.float32))

    def _app_alpha_jax(t_i):
        t = t_i.astype(jp.float32)
        u_up = jp.clip((t - 15.0) / 40.0, 0.0, 1.0)
        a_up = u_up * u_up * (3.0 - 2.0 * u_up)
        u_dn = jp.clip((127.0 - t) / 32.0, 0.0, 1.0)
        a_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
        return jp.where(t < 16.0, 0.0, jp.where(t < 56.0, a_up, jp.where(t < 96.0, 1.0, a_dn)))

    def _hand_gap_jax(d, hand_gid, part_gid):
        hc = d.geom_xpos[hand_gid]
        tc = d.geom_xpos[part_gid]
        ax = d.geom_xmat[hand_gid].reshape(3, 3)[:, 2]
        nearest = hc + ax * jp.clip(jp.dot(tc - hc, ax), -0.025, 0.025)
        return jp.linalg.norm(tc - nearest) - 0.05 - cm4.PART_RADIUS_M

    def _build_bm_obs(d, step_t, phase_v, history, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:36] - default_pose, d.qvel[6:35], history, jp.cos(phase_v), jp.sin(phase_v),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        # BeyondMimic: NO contact command c_bar (2D) or mode_intent (2D)
        c_zero = jp.zeros(4, dtype=jp.float32)
        aa = _app_alpha_jax(step_t)
        app = jp.stack([aa, aa])
        pelvis_pos = d.site_xpos[ids["imu_site"]]
        hl_pos = d.geom_xpos[ids["hand_l"]]
        hr_pos = d.geom_xpos[ids["hand_r"]]
        pa_pos = d.geom_xpos[ids["part_a"]]
        pb_pos = d.geom_xpos[ids["part_b"]]
        p_a = (R.T @ (pa_pos - pelvis_pos)) / 0.5
        h_la = (R.T @ (pa_pos - hl_pos)) / 0.3
        p_b = (R.T @ (pb_pos - pelvis_pos)) / 0.5
        h_rb = (R.T @ (pb_pos - hr_pos)) / 0.3
        cx = d.qpos[36]; cvx = d.qvel[35]
        cart_f = jp.stack([jp.clip(cx / 0.10, -2.0, 4.0), jp.clip(cvx / 0.30, -3.0, 3.0)])
        cue = _cue_jax(step_t, jp.bool_(True))
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w
        dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift = jp.stack([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(cm4.HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        a_obs = jp.concatenate([norm_103, c_zero, app, p_a, h_la, p_b, h_rb, cart_f, cue, drift, clock])
        if cached_c is None:
            pla, prb, _, unw, sf, fl, fr, _, _ = cm4.mjx_bimanual_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            pla, prb, unw, sf, fl, fr = cached_c
        gla = _hand_gap_jax(d, ids["hand_l"], ids["part_a"])
        grb = _hand_gap_jax(d, ids["hand_r"], ids["part_b"])
        priv = jp.stack([
            pla / 10.0, prb / 10.0, unw / 10.0, sf / 10.0,
            jp.clip(gla / 0.1, -1.0, 5.0), jp.clip(grb / 0.1, -1.0, 5.0),
            fl / 300.0, fr / 300.0, jp.clip(cx / 0.10, -2.0, 4.0), jp.clip(cvx / 0.30, -3.0, 3.0),
        ])
        return obs_103, a_obs, jp.concatenate([a_obs, priv])

    def _reset_single(rng, mode, il, ir, op):
        rng, k1 = jax.random.split(rng)
        cart_x0 = jp.where(mode == cm4.MODE_PERTURBED_MULTI, jax.random.uniform(k1, (), minval=-0.025, maxval=0.020), jp.float32(0.0))
        q = qpos0.at[36].set(cart_x0)
        d = mjx.forward(mjx_model, base_data.replace(qpos=q, qvel=qvel0, ctrl=default_pose))
        ph = jp.array([0.0, math.pi], dtype=jp.float32)
        hist = jp.zeros((cm4.ACTION_DIM,), dtype=jp.float32)
        obs103, a_obs, c_obs = _build_bm_obs(d, jp.int32(0), ph, hist)
        return dict(
            data=d, phase=ph, hist=hist, prev_dq=jp.zeros((cm4.ACTION_DIM,), dtype=jp.float32),
            step_t=jp.int32(0), mode=mode, il=il, ir=ir, op=op, cart_x0=cart_x0,
            dw_l_cur=jp.int32(0), dw_l_max=jp.int32(0), dw_r_cur=jp.int32(0), dw_r_max=jp.int32(0),
            dw_b_cur=jp.int32(0), dw_b_max=jp.int32(0), obs_103=obs103, actor_obs=a_obs, critic_obs=c_obs,
        )

    def _step_single(env_st, z_act):
        base_raw = base_eng["lp1_forward"](env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_act)
        delta_q = cm4.CM4_RES_EMA_BETA * dq_raw + (1.0 - cm4.CM4_RES_EMA_BETA) * env_st["prev_dq"]
        target = jp.clip(default_pose + base_raw * jp.float32(n.CM_R1_SCALE) + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(n.CM_R1_SCALE)
        step_t = env_st["step_t"]
        d0 = env_st["data"].replace(ctrl=target)

        def _sub(d, _):
            d1 = mjx.step(mjx_model, d)
            pla, prb, tot, unw, sf, fl, fr, sup, ok = cm4.mjx_bimanual_contacts(
                jp, d1.contact.geom, d1.contact.efc_address, d1.contact.dim,
                d1.contact.dist, d1.contact.includemargin, d1.efc_force,
                ids["part_a"], ids["part_b"], ids["hand_l"], ids["hand_r"],
                ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d1.qpos[4], d1.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d1.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d1.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            j_ex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d1.qpos[7:36]), jp.max(d1.qpos[7:36] - lim_hi)))
            fin = ok & jp.all(jp.isfinite(d1.qpos)) & jp.all(jp.isfinite(d1.qvel))
            return d1, (pla, prb, tot, unw, sf, fl, fr, sup, slip_sq, d1.qpos[2], tilt, j_ex, fin)

        d_post, outs = jax.lax.scan(_sub, d0, None, length=10)
        pla_s, prb_s, tot_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fin_s = outs
        all_fin = jp.all(fin_s)
        f_la_max = jp.max(pla_s); f_rb_max = jp.max(prb_s); tot_max = jp.max(tot_s)
        unw_max = jp.max(unw_s); sf_max = jp.max(sf_s)
        n_la_ge1 = jp.sum((pla_s >= 1.0).astype(jp.int32))
        n_rb_ge1 = jp.sum((prb_s >= 1.0).astype(jp.int32))
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s)
        sup_min = jp.min(sup_s); slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        gap_la = _hand_gap_jax(d_post, ids["hand_l"], ids["part_a"])
        gap_rb = _hand_gap_jax(d_post, ids["hand_r"], ids["part_b"])
        cart_disp = d_post.qpos[36] - env_st["cart_x0"]

        in_app = (step_t >= 16) & (step_t < 64)
        in_hold = (step_t >= 64) & (step_t < 96)
        dw_l_cur = jp.where(in_hold & (n_la_ge1 >= 10), env_st["dw_l_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_l_cur"]))
        dw_r_cur = jp.where(in_hold & (n_rb_ge1 >= 10), env_st["dw_r_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_r_cur"]))
        dw_b_cur = jp.where(in_hold & (n_la_ge1 >= 10) & (n_rb_ge1 >= 10), env_st["dw_b_cur"] + 1, jp.where(in_hold, jp.int32(0), env_st["dw_b_cur"]))
        dw_l_max = jp.maximum(env_st["dw_l_max"], dw_l_cur)
        dw_r_max = jp.maximum(env_st["dw_r_max"], dw_r_cur)
        dw_b_max = jp.maximum(env_st["dw_b_max"], dw_b_cur)

        # Pure kinematic keypoint distance tracking reward (ZERO contact force/dwell/push terms!)
        g_ref = 0.035 - 0.032 * jp.clip((step_t.astype(jp.float32) - 16.0) / 38.0, 0.0, 1.0)
        def _kp_hand(gap):
            ra = 1.5 * (1.0 - jp.clip(jp.maximum(0.0, gap) / 0.12, 0.0, 1.0)) + 1.5 * jp.exp(-jp.abs(gap - g_ref) / 0.025)
            rh = 2.5 * (1.0 - jp.clip(jp.maximum(0.0, gap) / 0.12, 0.0, 1.0)) + 3.5 * jp.exp(-jp.maximum(0.0, gap) / 0.015)
            rp = 1.2 * jp.clip(gap / 0.040, 0.0, 1.0)
            ri = 0.8 * jp.clip(gap / 0.020, 0.0, 1.0)
            return jp.where(in_app, ra, jp.where(in_hold, rh, jp.where(step_t >= 100, rp, ri)))

        r_kp = _kp_hand(gap_la) + _kp_hand(gap_rb)
        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w; dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift_m = jp.sqrt(dx_l * dx_l + dy_l * dy_l)
        r_stab = (
            1.2 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
            + 0.8 * jp.exp(-((tilt_max / 10.0) ** 2))
            + 0.3 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.4 * (sup_min >= 2).astype(jp.float32)
            - 1.5 * slip_rmse
            - 2.0 * jp.maximum(0.0, tilt_max - cm4.CM4_S3_TILT_SOFT_DEG) / 4.5
            - 2.5 * jp.maximum(0.0, drift_m - cm4.CM4_S3_DRIFT_SOFT_M) / 0.05
            - 0.04 * jp.sum((delta_q - env_st["prev_dq"]) ** 2)
            - 0.005 * jp.sum(delta_q * delta_q)
        )
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0)
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32) - 8.0 * (sf_max >= 0.5).astype(jp.float32)
            - 6.0 * (f_la_max > 20.0).astype(jp.float32) - 6.0 * (f_rb_max > 20.0).astype(jp.float32)
            - 6.0 * (tot_max > 25.0).astype(jp.float32) - 12.0 * hard_fail.astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32)
        )
        rew = jp.where(all_fin, r_kp + r_stab + r_safe, jp.float32(-50.0))

        next_t = step_t + 1
        truncated = (next_t >= cm4.HORIZON) & (~hard_fail)
        ph_next = jp.fmod(env_st["phase"] + jp.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + jp.float32(np.pi), jp.float32(2.0 * np.pi)) - jp.float32(np.pi)
        cached_c = (pla_s[-1], prb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        obs103_n, a_obs_n, c_obs_n = _build_bm_obs(d_post, next_t, ph_next, effective, cached_c=cached_c)
        nxt = dict(
            data=d_post, phase=ph_next, hist=effective, prev_dq=delta_q,
            step_t=next_t, mode=env_st["mode"], il=env_st["il"], ir=env_st["ir"], op=env_st["op"],
            cart_x0=env_st["cart_x0"], dw_l_cur=dw_l_cur, dw_l_max=dw_l_max, dw_r_cur=dw_r_cur,
            dw_r_max=dw_r_max, dw_b_cur=dw_b_cur, dw_b_max=dw_b_max,
            obs_103=obs103_n, actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        info = dict(
            reward=rew, terminated=hard_fail.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_hold=in_hold.astype(jp.float32), gap_la=gap_la, gap_rb=gap_rb, cart_disp=cart_disp,
            over_cap=((f_la_max > 20.0) | (f_rb_max > 20.0) | (tot_max > 25.0)).astype(jp.float32),
            unw_hit=(unw_max >= 1.0).astype(jp.float32), self_hit=(sf_max >= 1.0).astype(jp.float32),
            fp_unwanted_hand=jp.float32(0.0), root_drift_m=drift_m, tilt_max=tilt_max,
            post_recontact=((step_t >= 100) & ((f_la_max >= 0.5) | (f_rb_max >= 0.5))).astype(jp.float32),
            dw_l_max=dw_l_max.astype(jp.float32), dw_r_max=dw_r_max.astype(jp.float32), dw_b_max=dw_b_max.astype(jp.float32),
            min_sub_lr=jp.minimum(n_la_ge1, n_rb_ge1).astype(jp.float32), all_fin=all_fin.astype(jp.float32),
        )
        return nxt, info

    reset_batch = jax.jit(jax.vmap(_reset_single, in_axes=(0, 0, 0, 0, 0)))
    step_batch = jax.jit(jax.vmap(_step_single, in_axes=(0, 0)))

    def _critic_val(val_params, c_obs):
        z = c_obs
        for idx_l in range(3):
            ly = val_params[str(idx_l)]
            z = z @ ly["w"] + ly["b"]
            if idx_l < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def make_collector(horizon):
        @jax.jit
        def collect(params, init_st, rng):
            def body(carry, _):
                st, key = carry
                key, k_act = jax.random.split(key)
                mu, ls = jax.vmap(base_eng["actor_dist"], in_axes=(None, 0))(params["policy"], st["actor_obs"])
                std = jp.exp(ls)
                z = mu + std * jax.random.normal(k_act, mu.shape)
                lp = jp.sum(-0.5 * (((z - mu) / std) ** 2 + 2.0 * ls + jp.log(2.0 * jp.pi)), axis=-1)
                val = _critic_val(params["value"], st["critic_obs"])
                nxt_raw, info = step_batch(st, z)
                done = (info["terminated"] > 0.5) | (info["truncated"] > 0.5)
                nxt = jax.tree_util.tree_map(lambda a, b: jp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), init_st, nxt_raw)
                return (nxt, key), dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"], z=z, old_lp=lp, value=val,
                    reward=info["reward"], terminated=info["terminated"], truncated=info["truncated"],
                    in_hold=info["in_hold"], gap_la=info["gap_la"], gap_rb=info["gap_rb"], cart_disp=info["cart_disp"],
                    over_cap=info["over_cap"], unw_hit=info["unw_hit"], self_hit=info["self_hit"],
                    fp_unwanted_hand=info["fp_unwanted_hand"], root_drift_m=info["root_drift_m"],
                    tilt_max=info["tilt_max"], post_recontact=info["post_recontact"],
                    dw_l_max=info["dw_l_max"], dw_r_max=info["dw_r_max"], dw_b_max=info["dw_b_max"],
                    min_sub_lr=info["min_sub_lr"], all_fin=info["all_fin"],
                )
            (fin_st, _), traj = jax.lax.scan(body, (init_st, rng), None, length=horizon)
            boot_v = _critic_val(params["value"], fin_st["critic_obs"])
            return fin_st, traj, boot_v
        return collect

    return dict(base_eng, reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector)


# ---------------------------------------------------------------------------
# Worker & Supervisor
# ---------------------------------------------------------------------------

def load_cm4_s3_final_policy(args):
    return cm4.load_cm4_init_policy(args, CM4_S3_FINAL_PIN)


def run_probe_worker(args, plan):
    """CPU-only §4.2 Fig. 4 + §4.6 Table 4 Linear Probe on pinned CM4-S3 FINAL (0 SGD)."""
    phase = args.phase
    need(phase == CM4_PROBE_PHASE, "EXPECTED_PROBE_PHASE")
    source_admission(args.expected_head)
    slot = slot_path(args.output_root, phase)
    claim = json.loads((slot / "claim.json").read_bytes())
    need(claim["nonce"] == os.environ.get("CMUL_CLAIM_NONCE") and claim["phase"] == phase, "CLAIM_NONCE")
    n.write_new(slot / "worker_claim.json", dict(pid=os.getpid(), phase=phase))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))

    lp1_mat = cm3._load_lp1_raw(args)
    pol_np, _, pol_receipt = load_cm4_s3_final_policy(args)

    fig4_rows = []
    probe_episodes = []
    eval_dir = slot / "cpu_probe"
    eval_dir.mkdir(mode=0o700)
    all_specs = list(FIG4_EVAL_MODES) + list(PROBE_EXTRA_MODES)
    for idx, spec in enumerate(all_specs):
        ep_dir = eval_dir / f"ep_{idx:02d}_{spec[0].lower()}"
        ep_dir.mkdir(mode=0o700)
        summary, pdata = run_cm4_paper_episode(
            args, plan, ep_dir, lp1_mat, pol_np, spec,
            mask_contact_cmd=False, collect_probe=True, terminate_on_unintended_hand=False,
        )
        if idx < len(FIG4_EVAL_MODES):
            fig4_rows.append(summary)
        probe_episodes.append(pdata)
        print("CM4_PROBE_EP", json.dumps(summary, sort_keys=True), flush=True)

    fig4_pairs = summarize_fig4_pairs(fig4_rows)
    table4 = run_linear_probe_suite(probe_episodes)
    all_ctrl_pass = all(v["controllable"] for v in fig4_pairs.values())
    l2_f1 = table4["any_contact"]["layer2_96"]["f1"]
    ref_f1 = table4["any_contact"]["ref_label"]["f1"]
    prop_f1 = table4["any_contact"]["obs_proprio_103"]["f1"]
    disp = "CM4_PROBE_PAPER_PASS" if (all_ctrl_pass and l2_f1 >= 0.85 and prop_f1 >= 0.80) else "HOLD_CM4_PROBE"

    report = dict(
        phase=phase,
        contract_sha256=phase_sha(phase),
        policy_receipt=pol_receipt,
        fig4_episodes=fig4_rows,
        fig4_controllability_pairs=fig4_pairs,
        table4_linear_probe=table4,
        optimizer_updates=0,
        training_transitions=0,
        disposition=disp,
        scientific_acceptance=False,
        continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print("CM4_PROBE_COMPLETE", json.dumps(dict(
        disposition=disp, all_fig4_controllable=all_ctrl_pass,
        any_layer2_f1=round(l2_f1, 4), any_proprio103_f1=round(prop_f1, 4), any_ref_f1=round(ref_f1, 4),
    ), sort_keys=True), flush=True)


def run_ablation_worker(args, plan):
    """GPU PPO + CPU iter=50/20 evaluation for §4.4 (cm4-bm) or §4.5 (cm4-noaug)."""
    phase = args.phase
    need(phase in (CM4_BM_PHASE, CM4_NOAUG_PHASE), "EXPECTED_ABLATION_PHASE")
    kind = "bm" if phase == CM4_BM_PHASE else "noaug"
    tag = "CM4_BM" if kind == "bm" else "CM4_NOAUG"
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
    mj, mjx, mj_model, mjx_model, ids, lim, eff = cm4._compile_mjx_cm4_model(args, plan, work_dir)
    engine = _make_jax_ablation_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, kind=kind)

    seed_v = 26022001 if kind == "bm" else 26022002
    params_np = cm4.init_cm4_params_np(seed=seed_v)
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes_np, il_np, ir_np, op_np = make_ablation_env_specs(cm4.N_ENVS, kind=kind)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    il_j = jp.asarray(il_np, dtype=jp.int32)
    ir_j = jp.asarray(ir_np, dtype=jp.int32)
    op_j = jp.asarray(op_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, cm4.N_ENVS), modes, il_j, ir_j, op_j)
    jax.block_until_ready(init_st)

    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _ = cm4.cm4_actor_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    need(float(np.max(np.abs(np.asarray(mu0_jx)))) == 0.0 and float(np.max(np.abs(np.asarray(mu0_jx) - mu0_np))) < 1e-6, "ZERO_INIT")

    collector = engine["make_collector"](cm4.HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_actor = float(cm4.CM4_LR_ACTOR_INIT)
    lr_critic = float(cm4.CM4_LR_CRITIC)
    rollout_logs = []
    m_both = (il_np > 0) & (ir_np > 0)

    for r_idx in range(1, ABL_ROLLOUTS + 1):
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, cm4.N_ENVS), modes, il_j, ir_j, op_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        in_hold_np = np.asarray(traj["in_hold"]) > 0.5
        gap_la = np.asarray(traj["gap_la"]); gap_rb = np.asarray(traj["gap_rb"])
        both_gap_mm = 500.0 * (float(np.mean(gap_la[:, m_both][in_hold_np[:, m_both]])) + float(np.mean(gap_rb[:, m_both][in_hold_np[:, m_both]])))
        both_dw = float(np.mean(np.asarray(traj["dw_b_max"][-1])[m_both]))
        both_disp = float(np.mean(np.asarray(traj["cart_disp"][-1])[m_both]))
        mean_ret = float(np.mean(np.sum(np.asarray(traj["reward"]), axis=0)))

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = cm4.HORIZON * cm4.N_ENVS
        mb_size = n_total // cm4.CM4_MINIBATCHES
        kl_vals, vl_vals = [], []
        soft_stopped = False
        for ep_i in range(cm4.CM4_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(cm4.CM4_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                agrads, vgrads, am, vloss, _, _, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                kl = float(am["approx_kl"])
                need(kl <= cm4.CM4_HARD_KL, f"HARD_KL_R{r_idx}")
                if kl >= cm4.CM4_SOFT_KL:
                    soft_stopped = True
                    break
                pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                    pol_p, val_p, opt_a, opt_c, agrads, vgrads, jp.float32(lr_actor), jp.float32(lr_critic)
                )
                adam_updates += 1
                kl_vals.append(kl); vl_vals.append(float(vloss))
            if soft_stopped:
                break
        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        if soft_stopped or mean_kl > cm4.CM4_TARGET_KL_HI:
            lr_actor = max(cm4.CM4_LR_ACTOR_MIN, lr_actor * 0.75)
        elif mean_kl < cm4.CM4_TARGET_KL_LO and not soft_stopped:
            lr_actor = min(cm4.CM4_LR_ACTOR_MAX, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, adam_updates=adam_updates, lr_actor=lr_actor, mean_kl=mean_kl,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=mean_ret, both_gap_mm=both_gap_mm, both_dw=both_dw, both_disp_cm=both_disp * 100.0,
            tilt_max_deg=float(np.max(np.asarray(traj["tilt_max"]))),
            fall_rate=float(np.mean(np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5)),
        )
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)

    final_pol_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    final_rec = cm3.save_checkpoint_npz(
        ckpts_dir / f"policy_{tag}_FINAL.npz", final_pol_np,
        dict(arch="cm4_cmd_skip", phase=phase, role="FINAL", rollout=ABL_ROLLOUTS, adam=adam_updates),
    )

    # Independent CPU MuJoCo iter=50/20 Fig. 4 / Table 3 / Fig. 5 diagnostic evaluation
    eval_dir = slot / "cpu_eval_paper"
    eval_dir.mkdir(mode=0o700)
    paper_rows = []
    for idx_e, spec in enumerate(FIG4_EVAL_MODES):
        ep_dir = eval_dir / f"ep_{idx_e:02d}_{spec[0].lower()}"
        ep_dir.mkdir(mode=0o700)
        row, _ = run_cm4_paper_episode(
            args, plan, ep_dir, lp1_mat, final_pol_np, spec,
            mask_contact_cmd=(kind == "bm"), collect_probe=False, terminate_on_unintended_hand=False,
        )
        paper_rows.append(row)
        print(f"{tag}_CPU_PAPER", json.dumps(row, sort_keys=True), flush=True)

    fig4_pairs = summarize_fig4_pairs(paper_rows)
    report = dict(
        phase=phase,
        contract_sha256=phase_sha(phase),
        lp1_pin=dict(n.CM_LP1_PIN),
        training_transitions=ABL_TRANSITIONS,
        optimizer_updates=adam_updates,
        optimizer_updates_cap=ABL_MAX_ADAM,
        rollouts=rollout_logs,
        checkpoint=final_rec,
        paper_eval_episodes=paper_rows,
        fig4_controllability_pairs=fig4_pairs,
        disposition=f"{tag}_ABLATION_COMPLETE",
        scientific_acceptance=False,
        continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=report["disposition"], adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    xml_check = cm4._dry_compile_cm4_xml(args, plan)
    pol_receipt = None
    if args.phase == CM4_PROBE_PHASE:
        _, _, pol_receipt = load_cm4_s3_final_policy(args)
    contract = probe_contract() if args.phase == CM4_PROBE_PHASE else (bm_contract() if args.phase == CM4_BM_PHASE else noaug_contract())
    return dict(
        schema="IARL_CM4_PAPER_ADMISSION_1",
        phase=args.phase,
        head=args.expected_head,
        host_sha256=phase_sha(args.phase),
        source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"],
        lp1_receipt=lp1_mat["receipt"],
        policy_receipt=pol_receipt,
        xml_preflight=xml_check,
        backend_contract=contract,
        runtime_authorized=False,
    )


def supervise(args, plan):
    phase = args.phase
    need(args.approve == permission_token(phase), "EXPLICIT_OWNER_APPROVAL")
    source_admission(args.expected_head)
    material = admission(args, plan)
    is_cpu = phase == CM4_PROBE_PHASE
    out_cap = PROBE_OUTPUT_CAP if is_cpu else cm4.OUTPUT_CAP
    deadline = PROBE_DEADLINE if is_cpu else cm4.CM4_DEADLINE
    root = args.output_root
    need(root.is_dir() and not root.is_symlink() and shutil.disk_usage(root).free >= cm4.FREE_RESERVE + out_cap, "STORAGE")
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
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_DISABLED="true",
        )
        if is_cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_ENABLE_X64="0", JAX_DEFAULT_MATMUL_PRECISION="highest")
        cmd = [
            sys.executable, "-B", "-m", "research.cmul.cm4_paper_eval", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        if is_cpu:
            cmd.extend(["--cm4-init-policy", str(args.cm4_init_policy)])
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < deadline, "WATCHDOG")
                need(shutil.disk_usage(root).free >= cm4.FREE_RESERVE and n.size_tree(slot) < out_cap and (slot / "worker.log").stat().st_size < cm4.LOG_CAP, "OUTPUT_GUARD")
                if not is_cpu:
                    g = n.gpu_memory()
                    peak_gpu = max(peak_gpu, g["used_mib"])
                    if gpu_uuid is None:
                        gpu_uuid = g["uuid"]
                    need(gpu_uuid == g["uuid"] and g["used_mib"] < cm4.GPU_CAP, "GPU_MEMORY_CAP")
                    n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM4EXP_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
                try:
                    with (slot / "worker.log").open("rb") as fl:
                        fl.seek(max(0, (slot / "worker.log").stat().st_size - 4096))
                        print(fl.read(4096).decode("utf-8", errors="replace"), file=sys.stderr, flush=True)
                except OSError:
                    pass
            need(proc.returncode == 0, "WORKER_FAILED_" + str(proc.returncode))
            proc = None
        need(n.size_tree(slot) < out_cap and (slot / "worker.log").stat().st_size < cm4.LOG_CAP, "OUTPUT_POST_GUARD")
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
    ap.add_argument("phase", choices=(CM4_PROBE_PHASE, CM4_BM_PHASE, CM4_NOAUG_PHASE))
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
    elif args.phase == CM4_PROBE_PHASE:
        run_probe_worker(args, plan)
    else:
        run_ablation_worker(args, plan)


if __name__ == "__main__":
    main()
