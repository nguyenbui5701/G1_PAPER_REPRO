"""Standalone Offscreen CPU MuJoCo 3.2.7 Video Renderer for Multi-Directional Humanoid Soccer Kicking.

Renders three showcase MP4 videos directly from frozen CPU MuJoCo 3.2.7 (iter=50/20) rollouts:
  1. `soccer_multidir_grid.mp4`   — 2x2 grid (`RIGHT_FWD 0°`, `LEFT_FWD 0°`, `RIGHT_DIAG +35°`, `RIGHT_LAT +60°`)
  2. `soccer_aim_comparison.mp4`  — 1x3 strip (`θ = -10°`, `θ = 0°`, `θ = +10°` continuous azimuth control)
  3. `soccer_loco_kick_handoff.mp4` — side-by-side (`HANDOFF_IN_MOTION` Loco→Kick→Loco vs `HANDOFF_MID_SWING_ABORT`)

Pure read-only visualization tool reusing zero-dependency ffmpeg/PIL/PNG fallback from `render_cm_videos.py`.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from research.cmul import cm3
from research.cmul import native_eval as n
from research.cmul import render_cm_videos as rcm
from research.soccer import kick_motions as km
from research.soccer import soccer_kick as sk


def render_soccer_episode_frames(
    args, plan, lp1_mat, pol, mode_spec, *, lib=None, is_s2: bool = False, width=640, height=480, azimuth=145.0, distance=2.6,
):
    """Roll out one deterministic CPU MuJoCo 3.2.7 soccer episode and capture 50 Hz RGB frames."""
    if lib is None:
        lib = km.build_kick_library(getattr(args, "motion_npz_dir", None))
    mode_name, mode_id, skill_idx, aim_deg, pre_cmd, post_cmd, abort_clip_t = mode_spec
    aim_rad = math.radians(float(aim_deg))
    with tempfile.TemporaryDirectory(prefix="render_soccer_") as td:
        mj, model, ids, lim, _ = sk.compile_soccer_cpu_eval(args, plan, Path(td), presence=True)
        data = mj.MjData(model)
        data.qpos[:36] = plan["cm2"]["qpos_reset"]
        data.qvel[:] = 0.0

        k_start = (sk.HORIZON + 10) if mode_id == sk.SMODE_LOCO_PURE else (sk.KICK_START_WALK if mode_id == sk.SMODE_KICK_FROM_WALK else sk.KICK_START_STANCE)
        ramp_steps = sk.KICK_ABORT_RAMP_STEPS if mode_id == sk.SMODE_KICK_ABORT else sk.KICK_RAMP_OUT_STEPS
        k_end_kick = (k_start + int(abort_clip_t)) if (mode_id == sk.SMODE_KICK_ABORT and abort_clip_t > 0) else (k_start + int(lib["n_frames"]))

        def _spawn_ball(axy, ayaw):
            bn = lib["ball_nom_pos"][skill_idx]
            ca, sa = math.cos(ayaw), math.sin(ayaw)
            bx = float(axy[0]) + ca * float(bn[0]) - sa * float(bn[1])
            by = float(axy[1]) + sa * float(bn[0]) + ca * float(bn[1])
            return np.array([bx, by, sk.BALL_RADIUS_M], dtype=np.float64)

        if mode_id in (sk.SMODE_KICK_STANCE, sk.SMODE_KICK_ABORT):
            ball_spawn = _spawn_ball(plan["cm2"]["qpos_reset"][:2], n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
        else:
            ball_spawn = sk.BALL_PARK_POS.copy()

        data.qpos[36:39] = ball_spawn
        data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        lp1_mean = lp1_mat["norm"]["mean"]["state"]
        lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        phase_vec = np.array([0.0, np.pi], dtype=np.float32)
        history = np.zeros(sk.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(sk.ACTION_DIM, dtype=np.float32)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = rcm._make_camera(mj, lookat=(0.75, 0.0, 0.60), distance=distance, azimuth=azimuth, elevation=-22.0)
        frames = []

        for k in range(sk.HORIZON):
            if mode_id == sk.SMODE_KICK_FROM_WALK and k == k_start:
                axy = data.qpos[:2].copy()
                ayaw = n.cm_yaw(data.qpos[3:7])
                if is_s2:
                    x_lead = sk.WALK_BALL_LEAD_S * max(0.0, float(pre_cmd[0]))
                    axy = axy + np.array([math.cos(ayaw) * x_lead, math.sin(ayaw) * x_lead], dtype=np.float64)
                ball_spawn = _spawn_ball(axy, ayaw)
                data.qpos[36:39] = ball_spawn
                data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
                data.qvel[35:41] = 0.0
                mj.mj_forward(model, data)

            g_act, kick_on, clip_t, in_strike, in_rec, _ = sk.kick_gate_and_phase_np(
                k, k_start, k_end_kick, ramp_steps, lib, skill_idx
            )
            live_cmd = np.zeros(3, dtype=np.float32) if kick_on else np.asarray(pre_cmd if k < k_start else post_cmd, dtype=np.float32)

            # Smooth camera tracking halfway between robot pelvis and ball (clamped within 3 m)
            mid_x = float(np.clip(0.65 * data.qpos[0] + 0.35 * min(data.qpos[36], data.qpos[0] + 3.5), -1.0, 4.0))
            mid_y = float(np.clip(0.65 * data.qpos[1] + 0.35 * np.clip(data.qpos[37], -2.5, 2.5), -2.5, 2.5))
            cam.lookat[:] = (mid_x, mid_y, 0.58)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            # Color indicator bar: blue = LOCO (hard-zero LP1), green = KICK active, amber = ramp handoff
            if g_act >= 0.99:
                accent = (46, 204, 113)
            elif g_act > 0.0:
                accent = (241, 196, 15)
            else:
                accent = (52, 152, 219)
            frames.append(rcm._add_banner(rgb, mode_name, f"k={k} g={g_act:.2f}", accent_rgb=accent))

            sens = n.cm_sensors(mj, model, data)
            obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=live_cmd)
            base_raw = lp1_mat["act"](obs_103)
            actor_obs = sk.build_soccer_actor_obs_np(
                obs_103, lp1_mean, lp1_std, kick_on, clip_t, skill_idx, aim_rad,
                in_strike, in_rec, data.qpos[7:36], data.qpos[:3], n.cm_yaw(data.qpos[3:7]),
                data.qpos[36:39], data.qvel[35:38], lib,
            )
            mu, _ = sk.soccer_actor_np(pol, actor_obs)
            target, effective, delta_q = sk.soccer_apply_gated_action_np(base_raw, mu, g_act, default, lim, prev_dq)
            prev_dq = delta_q.copy()

            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)

            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()

        renderer.close()
        return frames


def main():
    os.environ.setdefault("MUJOCO_GL", "egl")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--soccer-ckpt", type=Path, required=True)
    ap.add_argument("--motion-npz-dir", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "soccer_ckpt", "output_dir"):
        setattr(args, nm, getattr(args, nm).absolute())

    plan = n.frozen_plan()
    lp1_mat = cm3._load_lp1_raw(args)
    pol, ckpt_meta = sk.load_soccer_checkpoint_npz(args.soccer_ckpt)
    is_s2 = (ckpt_meta.get("phase") == sk.SOCCER_S2_PHASE)
    lib = km.build_kick_library(args.motion_npz_dir)
    by_mode = {m[0]: m for m in (sk.SOCCER_S2_CPU_EVAL_MODES if is_s2 else sk.SOCCER_CPU_EVAL_MODES)}

    # 1. 2x2 Multi-Directional Kicking Grid
    grid_keys = ("KICK_R_FWD_0", "KICK_L_FWD_0", "KICK_R_DIAG_0", "KICK_R_LAT_0")
    g_frames = [render_soccer_episode_frames(args, plan, lp1_mat, pol, by_mode[k], lib=lib, is_s2=is_s2, width=480, height=360) for k in grid_keys]
    n_f = min(len(fr) for fr in g_frames)
    grid_out = [
        np.concatenate([
            np.concatenate([g_frames[0][i], g_frames[1][i]], axis=1),
            np.concatenate([g_frames[2][i], g_frames[3][i]], axis=1),
        ], axis=0)
        for i in range(n_f)
    ]
    rcm._write_mp4(args.output_dir / "soccer_multidir_grid.mp4", grid_out, fps=50)

    # 2. 1x3 Azimuth Aim Conditioning (-10 deg vs 0 deg vs +10 deg)
    aim_keys = ("KICK_R_FWD_M10", "KICK_R_FWD_0", "KICK_R_FWD_P10")
    a_frames = [render_soccer_episode_frames(args, plan, lp1_mat, pol, by_mode[k], lib=lib, is_s2=is_s2, width=420, height=360, azimuth=180.0, distance=3.0) for k in aim_keys]
    n_a = min(len(fr) for fr in a_frames)
    aim_out = [np.concatenate([a_frames[0][i], a_frames[1][i], a_frames[2][i]], axis=1) for i in range(n_a)]
    rcm._write_mp4(args.output_dir / "soccer_aim_comparison.mp4", aim_out, fps=50)

    # 3. Side-by-Side Loco <-> Kick Handoff & Mid-Swing Abort Survival
    h_in = render_soccer_episode_frames(args, plan, lp1_mat, pol, by_mode["HANDOFF_IN_MOTION"], lib=lib, is_s2=is_s2, width=540, height=400)
    h_ab = render_soccer_episode_frames(args, plan, lp1_mat, pol, by_mode["HANDOFF_MID_SWING_ABORT"], lib=lib, is_s2=is_s2, width=540, height=400)
    n_h = min(len(h_in), len(h_ab))
    handoff_out = [np.concatenate([h_in[i], h_ab[i]], axis=1) for i in range(n_h)]
    rcm._write_mp4(args.output_dir / "soccer_loco_kick_handoff.mp4", handoff_out, fps=50)


if __name__ == "__main__":
    main()
