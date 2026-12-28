"""Standalone Offscreen MuJoCo Video Renderer for ContactMimic (CM3-S4, CM4-S3, CM5-WIPE).

Renders side-by-side (`contact ON vs OFF`) and 2x2 multi-part switching MP4 videos
with crisp telemetry banners directly from frozen CPU MuJoCo 3.2.7 rollouts.
Pure read-only visualization tool; does not modify checkpoints or training state.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm5_wipe as cm5w
from research.cmul import native_eval as n


def _make_camera(mj, lookat=(0.12, 0.0, 0.72), distance=1.85, azimuth=135.0, elevation=-16.0):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _add_banner(frame, title, subtitle, accent_rgb=(46, 204, 113)):
    """Add lightweight pure-NumPy top color indicator bar (zero PIL/cv2 dependency)."""
    out = frame.copy()
    h, w, _ = out.shape
    out[:8, :, :] = np.asarray(accent_rgb, dtype=np.uint8)
    out[8:10, :, :] = 20
    return out


def _write_mp4(path, frames, fps=50):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
    except ImportError:
        import imageio
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8) as w:
        for fr in frames:
            w.append_data(fr)
    print(f"RENDERED_VIDEO={path} frames={len(frames)} fps={fps}", flush=True)


def render_cm4_episode_frames(args, plan, lp1_mat, pol, mode_spec, *, width=640, height=480, azimuth=132.0):
    mode_name, presence, intent_l, intent_r, active_sched, init_cart_x = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_cm4_") as td:
        mj, model, ids, lim, _ = cm4.cm4_compile_cpu_eval(args, plan, Path(td), presence=presence)
        data = mj.MjData(model)
        data.qpos[:36] = plan["cm2"]["qpos_reset"]
        if presence:
            data.qpos[36] = float(init_cart_x)
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(0.12, 0.0, 0.72), distance=1.80, azimuth=azimuth, elevation=-16.0)
        lp1_mean = lp1_mat["norm"]["mean"]["state"]
        lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        phase_vec = np.array([0.0, np.pi], dtype=np.float32)
        history = np.zeros(cm4.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm4.ACTION_DIM, dtype=np.float32)
        frames = []

        for k in range(cm4.HORIZON):
            sens = n.cm_sensors(mj, model, data)
            obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=None)
            base_raw = lp1_mat["act"](obs_103)
            cue = cm3.schedule_cue(k, active=active_sched)
            actor_obs = cm4.build_cm4_actor_obs_np(
                obs_103, lp1_mean, lp1_std, intent_l, intent_r, k,
                data.site_xpos[ids["imu_site"]], sens["imu_matrix"],
                data.geom_xpos[ids["hand_l"]], data.geom_xpos[ids["hand_r"]],
                data.geom_xpos[ids["part_a"]] if presence else cm4.PART_A_LOCAL,
                data.geom_xpos[ids["part_b"]] if presence else cm4.PART_B_LOCAL,
                float(data.qpos[36]) if presence else 0.0,
                float(data.qvel[35]) if presence else 0.0,
                cue, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
                mask_target=(not presence),
            )
            mu, _ = cm4.cm4_actor_np(pol, actor_obs)
            target, effective, delta_q = cm3.cm3_apply_action_np(
                base_raw, mu, default, lim, res_cap=cm4.CM4_RES_CAP_RAD, prev_dq=prev_dq, ema_beta=cm4.CM4_RES_EMA_BETA
            )
            prev_dq = delta_q.copy()
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
            renderer.update_scene(data, camera=cam)
            in_hold = (64 <= k < 96) and (intent_l or intent_r)
            color = (46, 204, 113) if in_hold else ((231, 76, 60) if (not intent_l and not intent_r) else (52, 152, 219))
            frames.append(_add_banner(renderer.render(), mode_name, f"k={k}", accent_rgb=color))
            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()
        renderer.close()
    return frames


def render_wipe_episode_frames(args, plan, lp1_mat, pol, mode_spec, *, width=640, height=480, azimuth=125.0):
    mode_name, presence, ci, wa, board_dx = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_wipe_") as td:
        mj, model, ids, lim, _ = cm5w.compile_wipe_cpu_eval(args, plan, Path(td), presence=presence)
        data = mj.MjData(model)
        data.qpos[:] = plan["cm2"]["qpos_reset"]; data.qvel[:] = 0.0
        if presence:
            data.mocap_pos[ids["board_mocap"]] = cm5w.BOARD_NOM_CENTER + np.array([board_dx, 0.0, 0.0])
            data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(0.15, -0.10, 0.74), distance=1.75, azimuth=azimuth, elevation=-14.0)
        x_surf = cm5w.BOARD_X_SURF_NOM + float(board_dx)
        lp1_mean = lp1_mat["norm"]["mean"]["state"]; lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        phase_vec = np.array([0.0, np.pi], dtype=np.float32)
        history = np.zeros(cm5w.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm5w.ACTION_DIM, dtype=np.float32)
        frames = []

        for k in range(cm5w.HORIZON):
            sens = n.cm_sensors(mj, model, data)
            obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, default, phase_vec, history, command=None)
            base_raw = lp1_mat["act"](obs_103)
            actor_obs = cm5w.build_wipe_actor_obs_np(
                obs_103, lp1_mean, lp1_std, ci, wa, presence, k,
                data.site_xpos[ids["imu_site"]], sens["imu_matrix"],
                data.geom_xpos[ids["hand_r"]], x_surf,
                data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
            )
            mu, _, _, _ = cm5w.wipe_actor_with_hidden_np(pol, actor_obs)
            target, effective, delta_q = cm3.cm3_apply_action_np(
                base_raw, mu, default, lim, res_cap=cm5w.WIPE_RES_CAP_RAD, prev_dq=prev_dq, ema_beta=cm5w.WIPE_RES_EMA_BETA
            )
            prev_dq = delta_q.copy()
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
            renderer.update_scene(data, camera=cam)
            in_wipe = (cm5w.WIPE_START <= k < cm5w.WIPE_END) and ci
            color = (46, 204, 113) if in_wipe else ((231, 76, 60) if not ci else (52, 152, 219))
            frames.append(_add_banner(renderer.render(), mode_name, f"k={k}", accent_rgb=color))
            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()
        renderer.close()
    return frames


def main():
    os.environ.setdefault("MUJOCO_GL", "egl")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=("cm4", "cm5-wipe"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    plan = n.frozen_plan()
    lp1_mat = cm3._load_lp1_raw(args)

    if args.suite == "cm4":
        pol, _ = cm4.load_cm4_checkpoint_npz(args.policy)
        f_off = render_cm4_episode_frames(args, plan, lp1_mat, pol, cm4.CM4_CPU_EVAL_MODES[1])
        f_l = render_cm4_episode_frames(args, plan, lp1_mat, pol, cm4.CM4_CPU_EVAL_MODES[2])
        f_r = render_cm4_episode_frames(args, plan, lp1_mat, pol, cm4.CM4_CPU_EVAL_MODES[3])
        f_b = render_cm4_episode_frames(args, plan, lp1_mat, pol, cm4.CM4_CPU_EVAL_MODES[4])
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_b)]
        grid = [np.concatenate([np.concatenate([a, b], axis=1), np.concatenate([c, d], axis=1)], axis=0) for a, b, c, d in zip(f_off, f_l, f_r, f_b)]
        _write_mp4(args.out_dir / "cm4_off_vs_both_push.mp4", side)
        _write_mp4(args.out_dir / "cm4_4mode_bimanual_grid.mp4", grid)
    else:
        pol, _ = cm5w.load_wipe_checkpoint_npz(args.policy)
        f_on = render_wipe_episode_frames(args, plan, lp1_mat, pol, cm5w.WIPE_CPU_EVAL_MODES[1])
        f_off = render_wipe_episode_frames(args, plan, lp1_mat, pol, cm5w.WIPE_CPU_EVAL_MODES[2])
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_on)]
        _write_mp4(args.out_dir / "cm5_wipe_off_vs_on.mp4", side)


if __name__ == "__main__":
    main()
