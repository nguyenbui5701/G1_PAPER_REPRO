"""Standalone Offscreen MuJoCo Video Renderer for ContactMimic (CM3-S4, CM4-S3, CM5-WIPE, CM5-SIT, CM5-PICKUP).

Renders side-by-side (`contact ON vs OFF`) and 2x2 multi-part switching MP4 videos
with crisp telemetry indicator bars directly from frozen CPU MuJoCo 3.2.7 rollouts.
Pure read-only visualization tool; does not modify checkpoints or training state.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import zlib

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm5_pickup as cm5p
from research.cmul import cm5_sit as cm5s
from research.cmul import cm5_sit_direct as cm5s4
from research.cmul import cm5_wipe as cm5w
from research.cmul import cm5_wipe_direct as cm5w4
from research.cmul import native_eval as n


def _make_camera(mj, lookat=(0.12, 0.0, 0.72), distance=1.85, azimuth=135.0, elevation=-16.0):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


_GUARD_VIS_GEOMS = (
    "lm2_torso_guard",
    "lm2_left_forearm_guard",
    "lm2_right_forearm_guard",
    "lm2_left_upperarm_guard",
    "lm2_right_upperarm_guard",
    "pelvis_seat_collision",
)

_FONT_5X7 = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    ":": (0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ",": (0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
}


def _style_visual_model(mj, model, *, hide_guards=True, whiteboard_look=False):
    """Purely visual styling (geom RGBA only; zero physics/collision change)."""
    saved = {}
    for gname in _GUARD_VIS_GEOMS:
        gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            saved[gid] = model.geom_rgba[gid].copy()
            if hide_guards:
                model.geom_rgba[gid, 3] = 0.0
    if whiteboard_look:
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "cm5_board")
        if bid >= 0:
            model.geom_rgba[bid] = np.array([0.92, 0.94, 0.97, 0.85], dtype=np.float32)
    return saved


def _draw_text_5x7(img, x, y, text, color=(255, 255, 255), scale=2):
    """Crisp pure-NumPy 5x7 pixel bitmap text renderer (zero PIL/cv2 dependency)."""
    h, w, _ = img.shape
    rgb = np.asarray(color, dtype=np.uint8)
    cx = int(x)
    for ch in str(text).upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            py0 = int(y) + row_idx * scale
            if py0 >= h or py0 + scale <= 0:
                continue
            for col_idx in range(5):
                if bits & (1 << (4 - col_idx)):
                    px0 = cx + col_idx * scale
                    if px0 >= w or px0 + scale <= 0:
                        continue
                    img[max(0, py0):min(h, py0 + scale), max(0, px0):min(w, px0 + scale)] = rgb
        cx += 6 * scale


def _add_banner(frame, title, subtitle, accent_rgb=(46, 204, 113)):
    """Add crisp pure-NumPy status strip + dark HUD header with bitmap text."""
    out = frame.copy()
    h, w, _ = out.shape
    out[:6, :, :] = np.asarray(accent_rgb, dtype=np.uint8)
    out[6:30, :, :] = np.array([18, 22, 28], dtype=np.uint8)
    out[30:31, :, :] = np.array([55, 62, 74], dtype=np.uint8)
    scale = 2 if w >= 520 else 1
    ty = 11 if scale == 2 else 14
    _draw_text_5x7(out, 10, ty, title, color=(248, 250, 252), scale=scale)
    sub_s = str(subtitle)
    sub_w = len(sub_s) * 6 * scale
    _draw_text_5x7(out, max(10, w - 10 - sub_w), ty, sub_s, color=(203, 213, 225), scale=scale)
    return out


def _find_ffmpeg():
    env_ff = os.environ.get("CMUL_FFMPEG")
    if env_ff and Path(env_ff).is_file():
        return env_ff
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(cand).is_file():
            return cand
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and Path(ff).is_file():
            return ff
    except Exception:
        pass
    return None


def _write_png_rgb(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=6)) + _chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def _write_mp4(path, frames, fps=50):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames to write")
    arrs = [np.ascontiguousarray(fr, dtype=np.uint8) for fr in frames]
    h, w = arrs[0].shape[:2]
    errors = []

    # 1. System ffmpeg CLI (zero Python video-package dependency, universal yuv420p MP4)
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin is not None:
        codecs = (
            ("libx264", ["-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]),
            ("libopenh264", ["-vcodec", "libopenh264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
            ("mpeg4", ["-vcodec", "mpeg4", "-pix_fmt", "yuv420p", "-q:v", "4", "-movflags", "+faststart"]),
        )
        for cname, cargs in codecs:
            if path.exists():
                path.unlink()
            cmd = [
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "-", "-an", *cargs, str(path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                assert proc.stdin is not None
                for fr in arrs:
                    proc.stdin.write(fr.tobytes())
            except OSError:
                pass
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr is not None else ""
            if proc.stderr is not None:
                proc.stderr.close()
            rc = proc.wait()
            if rc == 0 and path.is_file() and path.stat().st_size > 0:
                print(f"RENDERED_VIDEO={path} frames={len(arrs)} fps={fps} backend=ffmpeg:{cname}", flush=True)
                return
            if path.exists():
                path.unlink()
            errors.append(f"ffmpeg:{cname}(rc={rc}): {err_msg[:200]}")

    # 2. imageio (if installed)
    try:
        try:
            import imageio.v2 as imageio
        except ImportError:
            import imageio
        with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8) as wtr:
            for fr in arrs:
                wtr.append_data(fr)
        print(f"RENDERED_VIDEO={path} frames={len(arrs)} fps={fps} backend=imageio", flush=True)
        return
    except Exception as exc:
        if path.exists():
            path.unlink()
        errors.append(f"imageio: {exc}")

    # 3. mediapy (if installed)
    try:
        import mediapy
        mediapy.write_video(str(path), arrs, fps=fps)
        print(f"RENDERED_VIDEO={path} frames={len(arrs)} fps={fps} backend=mediapy", flush=True)
        return
    except Exception as exc:
        if path.exists():
            path.unlink()
        errors.append(f"mediapy: {exc}")

    # 4. OpenCV cv2.VideoWriter (if installed)
    try:
        import cv2
        for fourcc_str in ("avc1", "mp4v"):
            if path.exists():
                path.unlink()
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w, h))
            if not vw.isOpened():
                vw.release()
                continue
            for fr in arrs:
                vw.write(np.ascontiguousarray(fr[..., ::-1]))
            vw.release()
            if path.is_file() and path.stat().st_size > 0:
                print(f"RENDERED_VIDEO={path} frames={len(arrs)} fps={fps} backend=cv2:{fourcc_str}", flush=True)
                return
            if path.exists():
                path.unlink()
        errors.append("cv2: VideoWriter failed to produce non-empty mp4")
    except Exception as exc:
        if path.exists():
            path.unlink()
        errors.append(f"cv2: {exc}")

    # 5. PIL animated GIF fallback (if Pillow is installed)
    try:
        from PIL import Image
        gif_path = path.with_suffix(".gif")
        imgs = [Image.fromarray(fr) for fr in arrs]
        imgs[0].save(str(gif_path), save_all=True, append_images=imgs[1:], duration=max(10, int(round(1000.0 / fps))), loop=0)
        print(f"RENDERED_VIDEO={gif_path} frames={len(arrs)} fps={fps} backend=pil:gif (install ffmpeg for mp4)", flush=True)
        return
    except Exception as exc:
        errors.append(f"pil: {exc}")

    # 6. Pure-stdlib PNG frame sequence fallback (zero external dependencies)
    fdir = path.parent / f"{path.stem}_frames"
    fdir.mkdir(parents=True, exist_ok=True)
    for idx, fr in enumerate(arrs):
        _write_png_rgb(fdir / f"frame_{idx:04d}.png", fr)
    print(f"RENDERED_FRAMES={fdir} frames={len(arrs)} fps={fps} backend=stdlib:png (no mp4 encoder found: {'; '.join(errors)})", flush=True)


def render_cm4_episode_frames(args, plan, lp1_mat, pol, mode_spec, *, width=640, height=480, azimuth=108.0):
    mode_name, presence, intent_l, intent_r, active_sched, init_cart_x = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_cm4_") as td:
        mj, model, ids, lim, _ = cm4.cm4_compile_cpu_eval(args, plan, Path(td), presence=presence)
        _style_visual_model(mj, model, hide_guards=True)
        data = mj.MjData(model)
        data.qpos[:36] = plan["cm2"]["qpos_reset"]
        if presence:
            data.qpos[36] = float(init_cart_x)
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(0.14, 0.0, 0.72), distance=1.78, azimuth=azimuth, elevation=-15.0)
        lp1_mean = lp1_mat["norm"]["mean"]["state"]
        lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        phase_vec = np.array([0.0, np.pi], dtype=np.float32)
        history = np.zeros(cm4.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm4.ACTION_DIM, dtype=np.float32)
        frames = []
        tag = f"{mode_name} [{int(intent_l)},{int(intent_r)}]"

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
            dx_cm = (float(data.qpos[36]) - float(init_cart_x)) * 100.0 if presence else 0.0
            frames.append(_add_banner(renderer.render(), tag, f"K={k:03d} DX={dx_cm:+5.1f}CM", accent_rgb=color))
            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()
        renderer.close()
    return frames


def render_wipe_episode_frames(args, plan, lp1_mat, pol, mode_spec, *, width=640, height=480, azimuth=70.0, v2=False, v3=False):
    cfg = cm5w._wipe_cfg(v2=v2, v3=v3)
    mode_name, presence, ci, wa, board_dx = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_wipe_") as td:
        mj, model, ids, lim, _ = cm5w.compile_wipe_cpu_eval(args, plan, Path(td), presence=presence, v2=v2, v3=v3)
        _style_visual_model(mj, model, hide_guards=True, whiteboard_look=True)
        data = mj.MjData(model)
        data.qpos[:] = plan["cm2"]["qpos_reset"]; data.qvel[:] = 0.0
        if presence:
            data.mocap_pos[ids["board_mocap"]] = cfg["board_center"] + np.array([board_dx, 0.0, 0.0])
            data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(
            mj,
            lookat=(0.18, -0.16, 0.96) if v3 else (0.18, -0.14, 0.76),
            distance=1.68 if v3 else 1.65,
            azimuth=azimuth,
            elevation=-12.0 if v3 else -14.0,
        )
        x_surf = cfg["x_surf_nom"] + float(board_dx)
        lp1_mean = lp1_mat["norm"]["mean"]["state"]; lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        foot_ids = (ids["left_foot"], ids["right_foot"])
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
                data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw, v2=v2, v3=v3,
            )
            mu, _, _, _ = cm5w.wipe_actor_with_hidden_np(pol, actor_obs)
            target, effective, delta_q = cm3.cm3_apply_action_np(
                base_raw, mu, default, lim, res_cap=cfg["res_cap"], prev_dq=prev_dq, ema_beta=cfg["ema_beta"]
            )
            prev_dq = delta_q.copy()
            fb_sum = 0.0
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
                if presence:
                    fb_s, _, _, _, _ = cm5w.wipe_cpu_contacts(mj, model, data, ids["board"], ids["hand_r"], foot_ids, ids["floor"])
                    fb_sum += float(fb_s)
            renderer.update_scene(data, camera=cam)
            in_wipe = (cfg["start"] <= k < cfg["end"]) and ci
            color = (46, 204, 113) if in_wipe else ((231, 76, 60) if not ci else (52, 152, 219))
            frames.append(_add_banner(renderer.render(), mode_name, f"K={k:03d} F={fb_sum / 10.0:4.1f}N", accent_rgb=color))
            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()
        renderer.close()
    return frames


def render_wipe_v4_episode_frames(args, plan, q_default, pol, mode_spec, *, width=640, height=480, azimuth=70.0):
    mode_name, presence, ci, wa, board_dx = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_wipe_v4_") as td:
        mj, model, ids, lim, _ = cm5w4.compile_wipe_v4_cpu_eval(args, plan, Path(td), presence=presence)
        _style_visual_model(mj, model, hide_guards=True, whiteboard_look=True)
        data = mj.MjData(model)
        data.qpos[:] = plan["cm2"]["qpos_reset"]; data.qvel[:] = 0.0
        if presence:
            data.mocap_pos[ids["board_mocap"]] = cm5w4.BOARD_V4_NOM_CENTER + np.array([board_dx, 0.0, 0.0])
            data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(0.20, -0.18, 0.98), distance=1.72, azimuth=azimuth, elevation=-12.0)
        ref_tab = cm5w4.build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
        x_surf = cm5w4.BOARD_V4_X_SURF_NOM + float(board_dx)
        foot_ids = (ids["left_foot"], ids["right_foot"])
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        prev_eff = np.zeros(cm5w4.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm5w4.ACTION_DIM, dtype=np.float32)
        frames = []

        for k in range(cm5w4.HORIZON):
            sens = n.cm_sensors(mj, model, data)
            actor_obs = cm5w4.build_wipe_v4_actor_obs_np(
                sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                prev_eff, q_default, ref_tab, ci, wa, presence, k,
                data.site_xpos[ids["imu_site"]], data.geom_xpos[ids["hand_r"]], data.geom_xmat[ids["hand_r"]], x_surf,
                data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
            )
            mu, _, _, _ = cm5w4.wipe_v4_actor_with_hidden_np(pol, actor_obs)
            q_ref_k = ref_tab["q_ref"][k] if wa else q_default
            target, effective, delta_q = cm5w4.wipe_v4_apply_action_np(q_ref_k, mu, q_default, lim, prev_dq=prev_dq)
            prev_dq = delta_q.copy()
            fb_sum = 0.0
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
                if presence:
                    fb_s, _, _, _, _ = cm5w.wipe_cpu_contacts(mj, model, data, ids["board"], ids["hand_r"], foot_ids, ids["floor"])
                    fb_sum += float(fb_s)
            renderer.update_scene(data, camera=cam)
            in_wipe = (cm5w4.WIPE_V4_START <= k < cm5w4.WIPE_V4_END) and ci
            color = (46, 204, 113) if in_wipe else ((231, 76, 60) if not ci else (52, 152, 219))
            frames.append(_add_banner(renderer.render(), mode_name, f"K={k:03d} F={fb_sum / 10.0:4.1f}N", accent_rgb=color))
            prev_eff = effective.copy()
        renderer.close()
    return frames


def render_sit_episode_frames(args, plan, lp1_mat, pol, mode_spec, *, width=640, height=480, azimuth=118.0, v3=False):
    cfg = cm5s._sit_cfg(v3)
    mode_name, presence, ci, ca, bench_dx = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_sit_") as td:
        mj, model, ids, lim, _ = cm5s.compile_sit_cpu_eval(args, plan, Path(td), presence=presence, v3=v3)
        _style_visual_model(mj, model, hide_guards=True)
        data = mj.MjData(model)
        data.qpos[:] = plan["cm2"]["qpos_reset"]; data.qvel[:] = 0.0
        if presence:
            data.mocap_pos[ids["bench_mocap"]] = cfg["bench_center"] + np.array([bench_dx, 0.0, 0.0])
            data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(-0.10, 0.0, 0.54) if v3 else (-0.06, 0.0, 0.62), distance=1.95, azimuth=azimuth, elevation=-12.0)
        bx_front = cfg["bench_x_front_nom"] + float(bench_dx)
        lp1_mean = lp1_mat["norm"]["mean"]["state"]; lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        seat_gids = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
        leg_gids = ({ids["leg_l"], ids["leg_r"]} if (presence and v3) else ())
        foot_ids = (ids["left_foot"], ids["right_foot"])
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        phase_vec = np.array([0.0, np.pi], dtype=np.float32)
        history = np.zeros(cm5s.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm5s.ACTION_DIM, dtype=np.float32)
        frames = []

        for k in range(cm5s.HORIZON):
            sens = n.cm_sensors(mj, model, data)
            obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, default, phase_vec, history, command=None)
            base_raw = lp1_mat["act"](obs_103)
            actor_obs = cm5s.build_sit_actor_obs_np(
                obs_103, lp1_mean, lp1_std, ci, ca, presence, k,
                data.qpos[:3], sens["imu_matrix"], bx_front,
                data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw, v3=v3,
            )
            mu, _, _, _ = cm5s.sit_actor_with_hidden_np(pol, actor_obs)
            target, effective, delta_q = cm3.cm3_apply_action_np(
                base_raw, mu, default, lim, res_cap=cfg["res_cap"], prev_dq=prev_dq, ema_beta=cm5s.SIT_RES_EMA_BETA
            )
            prev_dq = delta_q.copy()
            fb_sum = 0.0
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
                if presence:
                    fb_s, _, _, _, _, _, _ = cm5s.sit_cpu_contacts(mj, model, data, ids["bench"], seat_gids, foot_ids, ids["floor"], leg_gids=leg_gids)
                    fb_sum += float(fb_s)
            renderer.update_scene(data, camera=cam)
            in_hold = (cm5s.SIT_HOLD_START <= k < cm5s.SIT_HOLD_END) and ci
            color = (46, 204, 113) if in_hold else ((231, 76, 60) if not ci else (52, 152, 219))
            frames.append(_add_banner(renderer.render(), mode_name, f"K={k:03d} F={fb_sum / 10.0:5.1f}N", accent_rgb=color))
            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()
        renderer.close()
    return frames


def render_sit_v4_episode_frames(args, plan, q_default, pol, mode_spec, *, width=640, height=480, azimuth=118.0):
    mode_name, presence, ci, ca, bench_dx = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_sit_v4_") as td:
        mj, model, ids, lim, _ = cm5s4.compile_sit_v4_cpu_eval(args, plan, Path(td), presence=presence)
        _style_visual_model(mj, model, hide_guards=True)
        data = mj.MjData(model)
        data.qpos[:] = plan["cm2"]["qpos_reset"]; data.qvel[:] = 0.0
        if presence:
            data.mocap_pos[ids["bench_mocap"]] = cm5s4.BENCH_V4_NOM_CENTER + np.array([bench_dx, 0.0, 0.0])
            data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(-0.11, 0.0, 0.54), distance=1.95, azimuth=azimuth, elevation=-12.0)
        ref_tab = cm5s4.build_sit_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
        bx_front = cm5s4.BENCH_V4_X_FRONT_NOM + float(bench_dx)
        seat_gids = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
        leg_gids = ({ids["leg_l"], ids["leg_r"]} if presence else ())
        foot_ids = (ids["left_foot"], ids["right_foot"])
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        prev_eff = np.zeros(cm5s4.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm5s4.ACTION_DIM, dtype=np.float32)
        frames = []

        for k in range(cm5s4.HORIZON):
            sens = n.cm_sensors(mj, model, data)
            actor_obs = cm5s4.build_sit_v4_actor_obs_np(
                sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                prev_eff, q_default, ref_tab, ci, ca, presence, k,
                data.qpos[:3], bx_front, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
            )
            mu, _, _, _ = cm5s4.sit_v4_actor_with_hidden_np(pol, actor_obs)
            q_ref_k = ref_tab["q_ref"][k] if ca else q_default
            target, effective, delta_q = cm5s4.sit_v4_apply_action_np(q_ref_k, mu, q_default, lim, prev_dq=prev_dq)
            prev_dq = delta_q.copy()
            fb_sum = 0.0
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
                if presence:
                    fb_s, _, _, _, _, _, _ = cm5s.sit_cpu_contacts(mj, model, data, ids["bench"], seat_gids, foot_ids, ids["floor"], leg_gids=leg_gids)
                    fb_sum += float(fb_s)
            renderer.update_scene(data, camera=cam)
            in_hold = (cm5s4.SIT_V4_HOLD_START <= k < cm5s4.SIT_V4_HOLD_END) and ci
            color = (46, 204, 113) if in_hold else ((231, 76, 60) if not ci else (52, 152, 219))
            frames.append(_add_banner(renderer.render(), mode_name, f"K={k:03d} F={fb_sum / 10.0:5.1f}N", accent_rgb=color))
            prev_eff = effective.copy()
        renderer.close()
    return frames


def render_pickup_episode_frames(args, plan, lp1_mat, pol, mode_spec, *, width=640, height=480, azimuth=126.0, v3=False, v4=False, v4_s2=False, v5=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    cfg = cm5p._pick_cfg(v3, v4, v4_s2, v5, v5_s4=v5_s4, v5_s5=v5_s5, v5_s7=v5_s7)
    mode_name, presence, ci, la, box_dx = mode_spec
    with tempfile.TemporaryDirectory(prefix="render_pickup_") as td:
        mj, model, ids, lim, _ = cm5p.compile_pickup_cpu_eval(args, plan, Path(td), presence=presence, v4=(v4 or v4_s2), v5=(v5 or v5_s4 or v5_s5))
        _style_visual_model(mj, model, hide_guards=True)
        data = mj.MjData(model)
        data.qpos[:36] = plan["cm2"]["qpos_reset"]; data.qvel[:] = 0.0
        bx0 = float(cm5p.BOX_NOM_POS[0]) + float(box_dx)
        if presence:
            data.mocap_pos[ids["table_mocap"]] = cfg["table_center"] + np.array([box_dx, 0.0, 0.0])
            data.mocap_quat[ids["table_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
            data.qpos[36:39] = np.array([bx0, 0.0, cm5p.PICK_Z_START])
            data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(model, data)

        renderer = mj.Renderer(model, height=height, width=width)
        cam = _make_camera(mj, lookat=(0.14, 0.0, 0.74), distance=1.78, azimuth=azimuth, elevation=-15.0)
        lp1_mean = lp1_mat["norm"]["mean"]["state"]; lp1_std = lp1_mat["norm"]["std"]["state"]
        default = lp1_mat["default"]
        foot_ids = (ids["left_foot"], ids["right_foot"])
        ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
        ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
        phase_vec = np.array([0.0, np.pi], dtype=np.float32)
        history = np.zeros(cm5p.ACTION_DIM, dtype=np.float32)
        prev_dq = np.zeros(cm5p.ACTION_DIM, dtype=np.float32)
        frames = []

        for k in range(cm5p.HORIZON):
            sens = n.cm_sensors(mj, model, data)
            obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=None)
            base_raw = lp1_mat["act"](obs_103)
            actor_obs = cm5p.build_pickup_actor_obs_np(
                obs_103, lp1_mean, lp1_std, ci, la, presence, k,
                data.site_xpos[ids["imu_site"]], sens["imu_matrix"],
                data.geom_xpos[ids["hand_l"]], data.geom_xpos[ids["hand_r"]], bx0,
                data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s4=v5_s4, v5_s5=v5_s5, v5_s7=v5_s7,
            )
            mu, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol, actor_obs)
            target, effective, delta_q = cm3.cm3_apply_action_np(
                base_raw, mu, default, lim, res_cap=cfg["res_cap"], prev_dq=prev_dq, ema_beta=cfg["ema_beta"]
            )
            prev_dq = delta_q.copy()
            fh_sum = 0.0
            for _ in range(10):
                data.ctrl[:] = target
                mj.mj_step(model, data)
                if presence:
                    fl_s, fr_s, _, _, _, _, _ = cm5p.pickup_cpu_contacts(
                        mj, model, data, ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], foot_ids, ids["floor"]
                    )
                    fh_sum += 0.5 * (float(fl_s) + float(fr_s))
            renderer.update_scene(data, camera=cam)
            in_grasp = (cfg["clamp_start"] <= k < cfg["hold_end"]) and ci
            color = (46, 204, 113) if in_grasp else ((231, 76, 60) if not ci else (52, 152, 219))
            lift_cm = (float(data.qpos[38]) - float(cm5p.PICK_Z_START)) * 100.0 if presence else 0.0
            frames.append(_add_banner(renderer.render(), mode_name, f"K={k:03d} F={fh_sum / 10.0:4.1f}N Z={lift_cm:+5.1f}CM", accent_rgb=color))
            phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
            history = effective.copy()
        renderer.close()
    return frames


def _resolve_pickup_flags(suite, meta):
    v5_s7 = (suite == "cm5-pickup-v5-s7") or (meta.get("phase") == cm5p.CM5_PICK_V5_S7_PHASE)
    v5_s6 = v5_s7 or (suite == "cm5-pickup-v5-s6") or (meta.get("phase") == cm5p.CM5_PICK_V5_S6_PHASE)
    v5_s5 = v5_s6 or (suite == "cm5-pickup-v5-s5") or (meta.get("phase") == cm5p.CM5_PICK_V5_S5_PHASE)
    v5_s4 = (not v5_s5) and ((suite == "cm5-pickup-v5-s4") or (meta.get("phase") == cm5p.CM5_PICK_V5_S4_PHASE))
    v5 = v5_s5 or v5_s4 or (suite in ("cm5-pickup-v5", "cm5-pickup-v5-s2", "cm5-pickup-v5-s3")) or (meta.get("phase") in (cm5p.CM5_PICK_V5_PHASE, cm5p.CM5_PICK_V5_S2_PHASE, cm5p.CM5_PICK_V5_S3_PHASE))
    v4_s2 = (not v5) and ((suite == "cm5-pickup-v4-s2") or (meta.get("phase") == cm5p.CM5_PICK_V4_S2_PHASE))
    v4 = (not v5) and (not v4_s2) and ((suite == "cm5-pickup-v4") or (meta.get("phase") == cm5p.CM5_PICK_V4_PHASE))
    v3 = (not v5) and (not v4_s2) and (not v4) and ((suite == "cm5-pickup-v3") or (meta.get("phase") == cm5p.CM5_PICK_V3_PHASE))
    return dict(v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)


def run_interactive_viewer(args, plan, lp1_mat):
    """Interactive live 3D MuJoCo GUI viewer (mujoco.viewer.launch_passive) for CM4/CM5."""
    if os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("GRAPHICAL_DESKTOP_REQUIRED: run on Ubuntu Desktop GUI (DISPLAY/WAYLAND_DISPLAY), not headless SSH")
    import mujoco.viewer

    lp1_mean = lp1_mat["norm"]["mean"]["state"]
    lp1_std = lp1_mat["norm"]["std"]["state"]
    default = lp1_mat["default"]
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    if args.suite == "cm4":
        kind = "cm4"
        pol, _ = cm4.load_cm4_checkpoint_npz(args.policy)
        modes = cm4.CM4_CPU_EVAL_MODES
        horizon = cm4.HORIZON
        act_dim = cm4.ACTION_DIM
        default_mode = 4  # CM4_BOTH_PUSH
        cam_cfg = ((0.14, 0.0, 0.72), 1.85, 108.0, -15.0)
        extra = {}
    elif args.suite == "cm5-wipe-v4":
        kind = "wipe_v4"
        pol, _ = cm5w4.load_wipe_v4_checkpoint_npz(args.policy)
        modes = cm5w.WIPE_CPU_EVAL_MODES
        horizon = cm5w4.HORIZON
        act_dim = cm5w4.ACTION_DIM
        default_mode = 1  # WIPE_NOM_ON
        cam_cfg = ((0.20, -0.18, 0.98), 1.72, 70.0, -12.0)
        extra = dict(ref_tab=cm5w4.build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], default))
    elif args.suite in ("cm5-wipe", "cm5-wipe-v2", "cm5-wipe-v2-s2", "cm5-wipe-v2-s3", "cm5-wipe-v2-s4", "cm5-wipe-v2-s5", "cm5-wipe-v2-s6", "cm5-wipe-v3", "cm5-wipe-v3-s2"):
        kind = "wipe"
        pol, meta = cm5w.load_wipe_checkpoint_npz(args.policy)
        v3 = (args.suite in ("cm5-wipe-v3", "cm5-wipe-v3-s2")) or (meta.get("phase") in (cm5w.CM5_WIPE_V3_PHASE, cm5w.CM5_WIPE_V3_S2_PHASE))
        v2 = (not v3) and ((args.suite != "cm5-wipe") or (meta.get("phase") in (cm5w.CM5_WIPE_V2_PHASE, cm5w.CM5_WIPE_V2_S2_PHASE, cm5w.CM5_WIPE_V2_S3_PHASE, cm5w.CM5_WIPE_V2_S4_PHASE, cm5w.CM5_WIPE_V2_S5_PHASE, cm5w.CM5_WIPE_V2_S6_PHASE)))
        modes = cm5w.WIPE_CPU_EVAL_MODES
        horizon = cm5w.HORIZON
        act_dim = cm5w.ACTION_DIM
        default_mode = 1  # WIPE_NOM_ON
        cam_cfg = ((0.18, -0.16, 0.96), 1.68, 70.0, -12.0) if v3 else ((0.18, -0.14, 0.76), 1.70, 70.0, -14.0)
        extra = dict(v2=v2, v3=v3, cfg=cm5w._wipe_cfg(v2=v2, v3=v3))
    elif args.suite == "cm5-sit-v4":
        kind = "sit_v4"
        pol, _ = cm5s4.load_sit_v4_checkpoint_npz(args.policy)
        modes = cm5s.SIT_CPU_EVAL_MODES
        horizon = cm5s4.HORIZON
        act_dim = cm5s4.ACTION_DIM
        default_mode = 1  # SIT_NOM_ON
        cam_cfg = ((-0.11, 0.0, 0.54), 1.95, 118.0, -12.0)
        extra = dict(ref_tab=cm5s4.build_sit_v4_reference_tables(plan["cm2"]["qpos_reset"], default))
    elif args.suite in ("cm5-sit", "cm5-sit-v2", "cm5-sit-v2-s2", "cm5-sit-v3", "cm5-sit-v3-s2"):
        kind = "sit"
        pol, meta = cm5s.load_sit_checkpoint_npz(args.policy)
        v3 = (args.suite in ("cm5-sit-v3", "cm5-sit-v3-s2")) or (meta.get("phase") in (cm5s.CM5_SIT_V3_PHASE, cm5s.CM5_SIT_V3_S2_PHASE))
        modes = cm5s.SIT_CPU_EVAL_MODES
        horizon = cm5s.HORIZON
        act_dim = cm5s.ACTION_DIM
        default_mode = 1  # SIT_NOM_ON
        cam_cfg = ((-0.10, 0.0, 0.54), 1.95, 118.0, -12.0) if v3 else ((-0.06, 0.0, 0.62), 1.95, 118.0, -12.0)
        extra = dict(v3=v3, cfg=cm5s._sit_cfg(v3))
    else:
        kind = "pickup"
        pol, meta = cm5p.load_pickup_checkpoint_npz(args.policy)
        pf = _resolve_pickup_flags(args.suite, meta)
        modes = cm5p.PICK_CPU_EVAL_MODES
        horizon = cm5p.HORIZON
        act_dim = cm5p.ACTION_DIM
        default_mode = 1  # PICK_NOM_ON
        cam_cfg = ((0.14, 0.0, 0.74), 1.85, 126.0, -15.0)
        extra = dict(pf=pf, cfg=cm5p._pick_cfg(pf["v3"], pf["v4"], pf["v4_s2"], pf["v5"], v5_s4=pf["v5_s4"], v5_s5=pf["v5_s5"], v5_s7=pf["v5_s7"]))

    mode_idx = default_mode if args.mode is None else int(args.mode)
    if not (0 <= mode_idx < len(modes)):
        raise ValueError(f"--mode must be in 0..{len(modes) - 1}")
    presence = bool(modes[mode_idx][1])
    valid_switch = [i for i, m in enumerate(modes) if bool(m[1]) == presence]

    with tempfile.TemporaryDirectory(prefix=f"viewer_{kind}_") as td:
        if kind == "cm4":
            mj, model, ids, lim, _ = cm4.cm4_compile_cpu_eval(args, plan, Path(td), presence=presence)
            saved_guards = _style_visual_model(mj, model, hide_guards=True)
        elif kind == "wipe_v4":
            mj, model, ids, lim, _ = cm5w4.compile_wipe_v4_cpu_eval(args, plan, Path(td), presence=presence)
            saved_guards = _style_visual_model(mj, model, hide_guards=True, whiteboard_look=True)
        elif kind == "wipe":
            mj, model, ids, lim, _ = cm5w.compile_wipe_cpu_eval(args, plan, Path(td), presence=presence, v2=extra["v2"], v3=extra["v3"])
            saved_guards = _style_visual_model(mj, model, hide_guards=True, whiteboard_look=True)
        elif kind == "sit_v4":
            mj, model, ids, lim, _ = cm5s4.compile_sit_v4_cpu_eval(args, plan, Path(td), presence=presence)
            saved_guards = _style_visual_model(mj, model, hide_guards=True)
            extra["seat_gids"] = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
            extra["leg_gids"] = ({ids["leg_l"], ids["leg_r"]} if presence else ())
        elif kind == "sit":
            mj, model, ids, lim, _ = cm5s.compile_sit_cpu_eval(args, plan, Path(td), presence=presence, v3=extra["v3"])
            saved_guards = _style_visual_model(mj, model, hide_guards=True)
            extra["seat_gids"] = {ids["seat"], ids["left_thigh"], ids["right_thigh"]}
            extra["leg_gids"] = ({ids["leg_l"], ids["leg_r"]} if (presence and extra["v3"]) else ())
        else:
            pf = extra["pf"]
            mj, model, ids, lim, _ = cm5p.compile_pickup_cpu_eval(args, plan, Path(td), presence=presence, v4=(pf["v4"] or pf["v4_s2"]), v5=(pf["v5"] or pf["v5_s4"] or pf["v5_s5"]))
            saved_guards = _style_visual_model(mj, model, hide_guards=True)

        data = mj.MjData(model)
        foot_ids = (ids["left_foot"], ids["right_foot"]) if "left_foot" in ids else ()

        def _reset_mode(idx):
            spec = modes[idx]
            data.qpos[:36] = plan["cm2"]["qpos_reset"]
            data.qvel[:] = 0.0
            if kind == "cm4" and presence:
                data.qpos[36] = float(spec[5])
            elif kind == "wipe_v4" and presence:
                data.mocap_pos[ids["board_mocap"]] = cm5w4.BOARD_V4_NOM_CENTER + np.array([spec[4], 0.0, 0.0])
                data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
            elif kind == "wipe" and presence:
                data.mocap_pos[ids["board_mocap"]] = extra["cfg"]["board_center"] + np.array([spec[4], 0.0, 0.0])
                data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
            elif kind == "sit_v4" and presence:
                data.mocap_pos[ids["bench_mocap"]] = cm5s4.BENCH_V4_NOM_CENTER + np.array([spec[4], 0.0, 0.0])
                data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
            elif kind == "sit" and presence:
                data.mocap_pos[ids["bench_mocap"]] = extra["cfg"]["bench_center"] + np.array([spec[4], 0.0, 0.0])
                data.mocap_quat[ids["bench_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
            elif kind == "pickup" and presence:
                bx0 = float(cm5p.BOX_NOM_POS[0]) + float(spec[4])
                data.mocap_pos[ids["table_mocap"]] = extra["cfg"]["table_center"] + np.array([spec[4], 0.0, 0.0])
                data.mocap_quat[ids["table_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
                data.qpos[36:39] = np.array([bx0, 0.0, cm5p.PICK_Z_START])
                data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
            mj.mj_forward(model, data)
            return spec, np.array([0.0, np.pi], dtype=np.float32), np.zeros(act_dim, dtype=np.float32), np.zeros(act_dim, dtype=np.float32), 0

        speeds = (0.25, 0.5, 1.0, 1.5, 2.0)
        ctrl = dict(paused=False, reset=False, quit=False, next_mode=None, mode_idx=mode_idx, toggle_guards=False, guards_hidden=True, speed=float(args.speed))
        lock = threading.Lock()

        def on_key(keycode):
            try:
                ch = chr(keycode).lower()
            except (ValueError, OverflowError):
                ch = ""
            with lock:
                if keycode == 32:
                    ctrl["paused"] = not ctrl["paused"]
                elif ch == "r":
                    ctrl["reset"] = True
                elif ch == "q":
                    ctrl["quit"] = True
                elif ch == "h":
                    ctrl["toggle_guards"] = True
                elif ch == "n" and len(valid_switch) > 1:
                    base_idx = ctrl["next_mode"] if ctrl["next_mode"] is not None else ctrl["mode_idx"]
                    cur = valid_switch.index(base_idx) if base_idx in valid_switch else 0
                    ctrl["next_mode"] = valid_switch[(cur + 1) % len(valid_switch)]
                elif ch in ("1", "2", "3", "4", "5", "6"):
                    cand = int(ch)
                    if cand in valid_switch:
                        ctrl["next_mode"] = cand
                elif ch in ("[", "-"):
                    smaller = [s for s in speeds if s < ctrl["speed"] - 1e-6]
                    ctrl["speed"] = smaller[-1] if smaller else speeds[0]
                    print(f"VIEWER_SPEED={ctrl['speed']:.2f}x", flush=True)
                elif ch in ("]", "="):
                    larger = [s for s in speeds if s > ctrl["speed"] + 1e-6]
                    ctrl["speed"] = larger[0] if larger else speeds[-1]
                    print(f"VIEWER_SPEED={ctrl['speed']:.2f}x", flush=True)

        spec, phase_vec, history, prev_dq, k = _reset_mode(mode_idx)
        mode_menu = "  ".join(f"[{i}]={modes[i][0]}" for i in valid_switch)
        print(f"CMUL_MUJOCO_VIEWER suite={args.suite} mode={spec[0]} speed={args.speed:.2f}x loop={not args.no_loop}", flush=True)
        print(f"MODES: {mode_menu}", flush=True)
        print("KEYS: 1-6=switch mode | N=next mode | Space=pause | R=reset | [/]=speed | H=toggle guards | Q=quit | Mouse=orbit/zoom", flush=True)

        with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=True, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = cam_cfg[0]
                viewer.cam.distance = cam_cfg[1]
                viewer.cam.azimuth = cam_cfg[2]
                viewer.cam.elevation = cam_cfg[3]
            viewer.sync()
            hold_until = None

            while viewer.is_running():
                with lock:
                    if ctrl["quit"]:
                        break
                    paused = ctrl["paused"]
                    do_reset = ctrl["reset"]
                    ctrl["reset"] = False
                    req_mode = ctrl["next_mode"]
                    ctrl["next_mode"] = None
                    if req_mode is not None:
                        ctrl["mode_idx"] = req_mode
                    do_guards = ctrl["toggle_guards"]
                    ctrl["toggle_guards"] = False
                    if do_guards:
                        ctrl["guards_hidden"] = not ctrl["guards_hidden"]
                    guards_hidden = ctrl["guards_hidden"]
                    speed = ctrl["speed"]

                if do_guards:
                    with viewer.lock():
                        for gid, orig_rgba in saved_guards.items():
                            model.geom_rgba[gid, 3] = 0.0 if guards_hidden else orig_rgba[3]
                    viewer.sync()
                if req_mode is not None:
                    mode_idx = req_mode
                    do_reset = True
                if do_reset:
                    with viewer.lock():
                        spec, phase_vec, history, prev_dq, k = _reset_mode(mode_idx)
                    hold_until = None
                    viewer.sync()
                    print(f"VIEWER_MODE={spec[0]} (k=0)", flush=True)
                    continue
                if paused:
                    viewer.sync()
                    time.sleep(0.03)
                    continue
                if k >= horizon:
                    if args.no_loop:
                        viewer.sync()
                        time.sleep(0.04)
                        continue
                    now = time.perf_counter()
                    if hold_until is None:
                        hold_until = now + 1.2
                    if now < hold_until:
                        viewer.sync()
                        time.sleep(0.03)
                        continue
                    with viewer.lock():
                        spec, phase_vec, history, prev_dq, k = _reset_mode(mode_idx)
                    hold_until = None
                    viewer.sync()
                    continue

                t0 = time.perf_counter()
                with viewer.lock():
                    sens = n.cm_sensors(mj, model, data)
                    obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=None)
                    base_raw = lp1_mat["act"](obs_103)
                    if kind == "cm4":
                        _, _, intent_l, intent_r, active_sched, init_cart_x = spec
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
                    elif kind == "wipe_v4":
                        _, _, ci, wa, board_dx = spec
                        x_surf = cm5w4.BOARD_V4_X_SURF_NOM + float(board_dx)
                        actor_obs = cm5w4.build_wipe_v4_actor_obs_np(
                            sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                            history, default, extra["ref_tab"], ci, wa, presence, k,
                            data.site_xpos[ids["imu_site"]], data.geom_xpos[ids["hand_r"]], data.geom_xmat[ids["hand_r"]], x_surf,
                            data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
                        )
                        mu, _, _, _ = cm5w4.wipe_v4_actor_with_hidden_np(pol, actor_obs)
                        q_ref_k = extra["ref_tab"]["q_ref"][k] if wa else default
                        target, effective, delta_q = cm5w4.wipe_v4_apply_action_np(q_ref_k, mu, default, lim, prev_dq=prev_dq)
                    elif kind == "wipe":
                        _, _, ci, wa, board_dx = spec
                        x_surf = extra["cfg"]["x_surf_nom"] + float(board_dx)
                        actor_obs = cm5w.build_wipe_actor_obs_np(
                            obs_103, lp1_mean, lp1_std, ci, wa, presence, k,
                            data.site_xpos[ids["imu_site"]], sens["imu_matrix"],
                            data.geom_xpos[ids["hand_r"]], x_surf,
                            data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw, v2=extra["v2"], v3=extra["v3"],
                        )
                        mu, _, _, _ = cm5w.wipe_actor_with_hidden_np(pol, actor_obs)
                        target, effective, delta_q = cm3.cm3_apply_action_np(
                            base_raw, mu, default, lim, res_cap=extra["cfg"]["res_cap"], prev_dq=prev_dq, ema_beta=extra["cfg"]["ema_beta"]
                        )
                    elif kind == "sit_v4":
                        _, _, ci, ca, bench_dx = spec
                        bx_front = cm5s4.BENCH_V4_X_FRONT_NOM + float(bench_dx)
                        actor_obs = cm5s4.build_sit_v4_actor_obs_np(
                            sens["linvel"], sens["gyro"], sens["imu_matrix"], data.qpos[7:36], data.qvel[6:35],
                            history, default, extra["ref_tab"], ci, ca, presence, k,
                            data.qpos[:3], bx_front, data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
                        )
                        mu, _, _, _ = cm5s4.sit_v4_actor_with_hidden_np(pol, actor_obs)
                        q_ref_k = extra["ref_tab"]["q_ref"][k] if ca else default
                        target, effective, delta_q = cm5s4.sit_v4_apply_action_np(q_ref_k, mu, default, lim, prev_dq=prev_dq)
                    elif kind == "sit":
                        _, _, ci, ca, bench_dx = spec
                        bx_front = extra["cfg"]["bench_x_front_nom"] + float(bench_dx)
                        actor_obs = cm5s.build_sit_actor_obs_np(
                            obs_103, lp1_mean, lp1_std, ci, ca, presence, k,
                            data.qpos[:3], sens["imu_matrix"], bx_front,
                            data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw, v3=extra["v3"],
                        )
                        mu, _, _, _ = cm5s.sit_actor_with_hidden_np(pol, actor_obs)
                        target, effective, delta_q = cm3.cm3_apply_action_np(
                            base_raw, mu, default, lim, res_cap=extra["cfg"]["res_cap"], prev_dq=prev_dq, ema_beta=cm5s.SIT_RES_EMA_BETA
                        )
                    else:
                        _, _, ci, la, box_dx = spec
                        bx0 = float(cm5p.BOX_NOM_POS[0]) + float(box_dx)
                        pf = extra["pf"]
                        actor_obs = cm5p.build_pickup_actor_obs_np(
                            obs_103, lp1_mean, lp1_std, ci, la, presence, k,
                            data.site_xpos[ids["imu_site"]], sens["imu_matrix"],
                            data.geom_xpos[ids["hand_l"]], data.geom_xpos[ids["hand_r"]], bx0,
                            data.qpos[:2], n.cm_yaw(data.qpos[3:7]), ref_xy, ref_yaw,
                            v3=pf["v3"], v4=pf["v4"], v4_s2=pf["v4_s2"], v5=pf["v5"], v5_s4=pf["v5_s4"], v5_s5=pf["v5_s5"], v5_s7=pf["v5_s7"],
                        )
                        mu, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol, actor_obs)
                        target, effective, delta_q = cm3.cm3_apply_action_np(
                            base_raw, mu, default, lim, res_cap=extra["cfg"]["res_cap"], prev_dq=prev_dq, ema_beta=extra["cfg"]["ema_beta"]
                        )
                    prev_dq = delta_q.copy()
                    f_acc = 0.0
                    for _ in range(10):
                        data.ctrl[:] = target
                        mj.mj_step(model, data)
                        if presence and kind in ("wipe", "wipe_v4"):
                            fb_s, _, _, _, _ = cm5w.wipe_cpu_contacts(mj, model, data, ids["board"], ids["hand_r"], foot_ids, ids["floor"])
                            f_acc += float(fb_s)
                        elif presence and kind in ("sit", "sit_v4"):
                            fb_s, _, _, _, _, _, _ = cm5s.sit_cpu_contacts(mj, model, data, ids["bench"], extra["seat_gids"], foot_ids, ids["floor"], leg_gids=extra["leg_gids"])
                            f_acc += float(fb_s)
                        elif presence and kind == "pickup":
                            fl_s, fr_s, _, _, _, _, _ = cm5p.pickup_cpu_contacts(mj, model, data, ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], foot_ids, ids["floor"])
                            f_acc += 0.5 * (float(fl_s) + float(fr_s))
                    phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
                    history = effective.copy()
                    k += 1
                viewer.sync()
                if k == 1 or k % 16 == 0 or k == horizon:
                    if kind == "cm4" and presence:
                        msg = f"dx={(float(data.qpos[36]) - float(spec[5])) * 100.0:+.2f}cm"
                    elif kind == "pickup" and presence:
                        msg = f"F={f_acc / 10.0:5.1f}N box_lift={(float(data.qpos[38]) - float(cm5p.PICK_Z_START)) * 100.0:+.2f}cm"
                    else:
                        msg = f"F={f_acc / 10.0:5.1f}N rz={float(data.qpos[2]):.3f}m"
                    print(f"VIEWER {spec[0]} k={k:03d}/{horizon} {msg}", flush=True)
                delay = (0.02 / max(0.05, speed)) - (time.perf_counter() - t0)
                if delay > 0:
                    time.sleep(delay)
        print("CMUL_MUJOCO_VIEWER_CLOSED", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=("cm4", "cm5-wipe", "cm5-wipe-v2", "cm5-wipe-v2-s2", "cm5-wipe-v2-s3", "cm5-wipe-v2-s4", "cm5-wipe-v2-s5", "cm5-wipe-v2-s6", "cm5-wipe-v3", "cm5-wipe-v3-s2", "cm5-wipe-v4", "cm5-sit", "cm5-sit-v2", "cm5-sit-v2-s2", "cm5-sit-v3", "cm5-sit-v3-s2", "cm5-sit-v4", "cm5-pickup", "cm5-pickup-v2", "cm5-pickup-v3", "cm5-pickup-v4", "cm5-pickup-v4-s2", "cm5-pickup-v5", "cm5-pickup-v5-s2", "cm5-pickup-v5-s3", "cm5-pickup-v5-s4", "cm5-pickup-v5-s5", "cm5-pickup-v5-s6", "cm5-pickup-v5-s7"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for MP4 rendering (required unless --viewer)")
    ap.add_argument("--viewer", action="store_true", help="Launch live interactive 3D MuJoCo GUI viewer (requires desktop DISPLAY)")
    ap.add_argument("--mode", type=int, default=None, help="Initial CPU eval mode index for --viewer (default: 4 BOTH for cm4, 1 NOM_ON for cm5)")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier for --viewer (default: 1.0, e.g. 0.5 for slow-motion)")
    ap.add_argument("--no-loop", action="store_true", help="Pause at end of episode in --viewer instead of auto-looping")
    args = ap.parse_args()
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")
        if args.out_dir is None:
            ap.error("--out-dir is required unless --viewer is set")
    plan = n.frozen_plan()
    lp1_mat = cm3._load_lp1_raw(args)

    if args.viewer:
        run_interactive_viewer(args, plan, lp1_mat)
        return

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
    elif args.suite == "cm5-wipe-v4":
        pol, _ = cm5w4.load_wipe_v4_checkpoint_npz(args.policy)
        f_on = render_wipe_v4_episode_frames(args, plan, lp1_mat["default"], pol, cm5w.WIPE_CPU_EVAL_MODES[1])
        f_off = render_wipe_v4_episode_frames(args, plan, lp1_mat["default"], pol, cm5w.WIPE_CPU_EVAL_MODES[2])
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_on)]
        _write_mp4(args.out_dir / "cm5_wipe_v4_off_vs_on.mp4", side)
    elif args.suite in ("cm5-wipe", "cm5-wipe-v2", "cm5-wipe-v2-s2", "cm5-wipe-v2-s3", "cm5-wipe-v2-s4", "cm5-wipe-v2-s5", "cm5-wipe-v2-s6", "cm5-wipe-v3", "cm5-wipe-v3-s2"):
        pol, meta = cm5w.load_wipe_checkpoint_npz(args.policy)
        v3 = (args.suite in ("cm5-wipe-v3", "cm5-wipe-v3-s2")) or (meta.get("phase") in (cm5w.CM5_WIPE_V3_PHASE, cm5w.CM5_WIPE_V3_S2_PHASE))
        v2 = (not v3) and ((args.suite in ("cm5-wipe-v2", "cm5-wipe-v2-s2", "cm5-wipe-v2-s3", "cm5-wipe-v2-s4", "cm5-wipe-v2-s5", "cm5-wipe-v2-s6")) or (meta.get("phase") in (cm5w.CM5_WIPE_V2_PHASE, cm5w.CM5_WIPE_V2_S2_PHASE, cm5w.CM5_WIPE_V2_S3_PHASE, cm5w.CM5_WIPE_V2_S4_PHASE, cm5w.CM5_WIPE_V2_S5_PHASE, cm5w.CM5_WIPE_V2_S6_PHASE)))
        f_on = render_wipe_episode_frames(args, plan, lp1_mat, pol, cm5w.WIPE_CPU_EVAL_MODES[1], v2=v2, v3=v3)
        f_off = render_wipe_episode_frames(args, plan, lp1_mat, pol, cm5w.WIPE_CPU_EVAL_MODES[2], v2=v2, v3=v3)
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_on)]
        fname = "cm5_wipe_v3_off_vs_on.mp4" if v3 else ("cm5_wipe_v2_off_vs_on.mp4" if v2 else "cm5_wipe_off_vs_on.mp4")
        _write_mp4(args.out_dir / fname, side)
    elif args.suite == "cm5-sit-v4":
        pol, _ = cm5s4.load_sit_v4_checkpoint_npz(args.policy)
        f_on = render_sit_v4_episode_frames(args, plan, lp1_mat["default"], pol, cm5s.SIT_CPU_EVAL_MODES[1])
        f_off = render_sit_v4_episode_frames(args, plan, lp1_mat["default"], pol, cm5s.SIT_CPU_EVAL_MODES[2])
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_on)]
        _write_mp4(args.out_dir / "cm5_sit_v4_squat_off_vs_sit_on.mp4", side)
    elif args.suite in ("cm5-sit", "cm5-sit-v2", "cm5-sit-v2-s2", "cm5-sit-v3", "cm5-sit-v3-s2"):
        pol, meta = cm5s.load_sit_checkpoint_npz(args.policy)
        v3 = (args.suite in ("cm5-sit-v3", "cm5-sit-v3-s2")) or (meta.get("phase") in (cm5s.CM5_SIT_V3_PHASE, cm5s.CM5_SIT_V3_S2_PHASE))
        f_on = render_sit_episode_frames(args, plan, lp1_mat, pol, cm5s.SIT_CPU_EVAL_MODES[1], v3=v3)
        f_off = render_sit_episode_frames(args, plan, lp1_mat, pol, cm5s.SIT_CPU_EVAL_MODES[2], v3=v3)
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_on)]
        fname = "cm5_sit_v3_squat_off_vs_sit_on.mp4" if v3 else "cm5_sit_squat_off_vs_sit_on.mp4"
        _write_mp4(args.out_dir / fname, side)
    else:
        pol, meta = cm5p.load_pickup_checkpoint_npz(args.policy)
        pf = _resolve_pickup_flags(args.suite, meta)
        f_on = render_pickup_episode_frames(args, plan, lp1_mat, pol, cm5p.PICK_CPU_EVAL_MODES[1], **pf)
        f_off = render_pickup_episode_frames(args, plan, lp1_mat, pol, cm5p.PICK_CPU_EVAL_MODES[2], **pf)
        side = [np.concatenate([a, b], axis=1) for a, b in zip(f_off, f_on)]
        fname = "cm5_pickup_v5_s7_airlift_off_vs_grasp_on.mp4" if pf["v5_s7"] else "cm5_pickup_airlift_off_vs_grasp_on.mp4"
        _write_mp4(args.out_dir / fname, side)


if __name__ == "__main__":
    main()
