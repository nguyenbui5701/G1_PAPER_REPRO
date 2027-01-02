"""Pure-CPU unit tests, 3D FK verification, AST audit, & mock E2E MJX/PPO verification for research/soccer."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

# Allow pure-CPU tests to run identically on both Linux (Lab) and Windows dev machines
sys.modules.setdefault("resource", SimpleNamespace(RLIMIT_FSIZE=0, setrlimit=lambda *a: None))

import numpy as np

from research.cmul import cm3
from research.cmul import host_audit as h
from research.cmul import native_eval as n
from research.cmul import render_cm_videos as rcm
from research.soccer import kick_motions as km
from research.soccer import render_soccer_videos as rsv
from research.soccer import soccer_kick as sk


def _build_minimal_g1_xml_bytes() -> bytes:
    """Construct a valid minimal G1 robot XML matching G1_XML_KINEMATICS verbatim (for XML parity tests)."""
    rob = ET.Element("mujoco")
    asset = ET.SubElement(rob, "asset")
    ET.SubElement(asset, "mesh", dict(file="../../a/pelvis.STL"))
    wb = ET.SubElement(rob, "worldbody")
    body_els = {}
    for idx, (bn, par, lpos, lquat, jn, jaxis, jrange, _) in enumerate(km.G1_XML_KINEMATICS):
        parent_el = wb if par < 0 else body_els[par]
        attrs = dict(name=bn, pos=" ".join(str(x) for x in lpos), quat=" ".join(str(x) for x in lquat))
        b_el = ET.SubElement(parent_el, "body", attrs)
        if jn is not None:
            ET.SubElement(b_el, "joint", dict(
                name=jn,
                axis=" ".join(str(x) for x in jaxis),
                range=" ".join(str(x) for x in jrange),
            ))
        body_els[idx] = b_el
    ET.SubElement(rob, "contact")
    kf = ET.SubElement(rob, "keyframe")
    ET.SubElement(kf, "key", dict(
        name="home",
        qpos=" ".join("0" for _ in range(36)),
        qvel=" ".join("0" for _ in range(35)),
    ))
    return ET.tostring(rob, encoding="utf-8")


class SoccerKickUnitTests(unittest.TestCase):
    def test_contract_pins_and_launcher(self):
        c = sk.soccer_s1_contract()
        sha = sk.soccer_s1_contract_sha()
        self.assertEqual(c["schema"], "IARL_SOCCER_TASK_GATED_KICK_PPO_V1")
        self.assertEqual(c["paper_reference"], "arXiv:2609.38852v1")
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(c["branch"], "experiment/iarl-v1-soccer-kick")
        self.assertEqual(c["actor_obs_dim"], 182)
        self.assertEqual(c["critic_obs_dim"], 196)
        self.assertEqual(c["cmd_skip_dim"], 79)
        self.assertEqual(c["action_dim"], 29)
        self.assertTrue(c["hard_zero_loco_gating"])
        self.assertTrue(c["actor_loss_kick_masked"])
        self.assertTrue(c["capture_point_potential_shaping"])
        self.assertEqual(c["capture_point_gamma"], 0.99)
        self.assertEqual(c["ball_radius_m"], 0.11)
        self.assertEqual(c["ball_mass_kg"], 0.43)
        self.assertEqual(c["target_dist_m"], 5.0)
        self.assertEqual(c["aim_range_deg"], 15.0)
        self.assertEqual(len(c["skill_names"]), 6)
        self.assertEqual(c["training_transitions_cap"], 9_175_040)
        self.assertEqual(c["optimizer_updates_cap"], 3_584)
        self.assertEqual(sk.phase_sha("soccer-s1"), sha)
        self.assertEqual(sk.permission_token("soccer-s1"), "SOCCER_S1_9M_3584SGD")
        self.assertEqual(sha, "f3f4a1d8a7d10ac35eab8d5ee1f98d72f9f81ab838439cc44c2d0bc0bfbc8b7d")
        self.assertTrue(c["ball_mass_verified"])
        self.assertTrue(c["proximal_distal_kick_timing"])
        self.assertTrue(c["boot_instep_collision_geom"])
        self.assertTrue(c["anatomical_shin_ball_geom"])
        self.assertTrue(c["auto_reset_on_done_in_collect"])

        # soccer-s2 bilateral symmetry + directional reward contract
        c2 = sk.soccer_s2_contract()
        sha2 = sk.soccer_s2_contract_sha()
        self.assertFalse(c2["runtime_authorized"])
        self.assertEqual(c2["parent_s1_slot_sha256"], sha)
        self.assertEqual(c2["parent_s1_final_sha256"], sk.SOCCER_S1_FINAL_SHA)
        self.assertEqual(c2["training_transitions_cap"], 10_485_760)
        self.assertEqual(c2["optimizer_updates_cap"], 4_096)
        self.assertEqual(len(c2["cpu_eval_modes"]), 12)
        self.assertIn("KICK_L_LAT_0", c2["cpu_eval_modes"])
        self.assertTrue(c2["random_init_lp1_phase"])
        self.assertEqual(sk.phase_sha("soccer-s2"), sha2)
        self.assertEqual(sk.permission_token("soccer-s2"), "SOCCER_S2_10M_4096SGD")
        self.assertEqual(sha2, "90eca12f1a1d3cb61c8f9d4283ba076d56db5b3b5bf407acc4064f0e32d9258a")

        launch_txt = (n.ROOT / "research/soccer/launch_soccer.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn(sha2, launch_txt)
        self.assertIn("SOCCER_S1_9M_3584SGD", launch_txt)
        self.assertIn("SOCCER_S2_10M_4096SGD", launch_txt)
        self.assertIn("--init-policy", launch_txt)
        self.assertNotIn("\r\n", launch_txt)

    def test_6skill_fk_library_safety_symmetry_and_npz_loader(self):
        tree = km.G1KinematicTree()
        lib = km.build_kick_library()
        self.assertEqual(lib["n_skills"], 6)
        self.assertEqual(lib["q_ref"].shape, (6, 72, 29))
        self.assertEqual(lib["qd_ref"].shape, (6, 72, 29))
        self.assertEqual(lib["root_pos"].shape, (6, 72, 3))
        self.assertEqual(lib["root_rot6d"].shape, (6, 72, 6))
        self.assertEqual(lib["key_body_pos_rel"].shape, (6, 72, 6, 3))
        self.assertEqual(lib["feet_pos"].shape, (6, 72, 2, 3))
        self.assertEqual(lib["feet_vel"].shape, (6, 72, 2, 3))
        self.assertEqual(lib["ball_nom_pos"].shape, (6, 3))

        for c in lib["clips"]:
            # Zero joint limit excess across ALL 29 joints & 72 frames (post-mirror!)
            q = c["q_ref"]
            lo = tree.dof_limits[:, 0][None, :]
            hi = tree.dof_limits[:, 1][None, :]
            self.assertEqual(float(np.max(np.maximum(0.0, lo - q))), 0.0, msg=c["name"])
            self.assertEqual(float(np.max(np.maximum(0.0, q - hi))), 0.0, msg=c["name"])
            # Biomechanical clearance, velocity alignment, impact height, & balance invariants
            self.assertGreaterEqual(c["min_sole_z_swing_m"], 0.045, msg=c["name"])
            self.assertGreaterEqual(c["min_toe_z_swing_m"], 0.020, msg=c["name"])
            self.assertGreaterEqual(c["min_feet_dist_m"], 0.18, msg=c["name"])
            self.assertLessEqual(c["com_xy_err_impact_m"], 0.065, msg=c["name"])
            self.assertGreaterEqual(c["impact_speed_mps"], 3.0, msg=c["name"])
            self.assertLessEqual(abs(c["achieved_vel_bearing_deg"] - c["nominal_bearing_deg"]), 2.5, msg=c["name"])
            self.assertGreaterEqual(float(c["impact_instep_pos"][2]), 0.078, msg=c["name"])
            self.assertLessEqual(float(c["impact_instep_pos"][2]), 0.120, msg=c["name"])
            self.assertGreater(c["impact_pitch"], 0.15, msg=c["name"])
            self.assertAlmostEqual(float(c["ball_nom_pos"][2]), km.BALL_RADIUS_M, places=5)

        # Verify exact bilateral symmetry between RIGHT and LEFT pairs
        for r_i, l_i in ((0, 1), (2, 3), (4, 5)):
            rc, lc = lib["clips"][r_i], lib["clips"][l_i]
            self.assertAlmostEqual(rc["impact_speed_mps"], lc["impact_speed_mps"], places=3)
            self.assertAlmostEqual(rc["achieved_vel_bearing_deg"], -lc["achieved_vel_bearing_deg"], places=3)
            self.assertAlmostEqual(float(rc["ball_nom_pos"][0]), float(lc["ball_nom_pos"][0]), places=3)
            self.assertAlmostEqual(float(rc["ball_nom_pos"][1]), -float(lc["ball_nom_pos"][1]), places=3)

        # Verify drop-in external Holosoma `.npz` MoCap clip loader + override directory
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            c0 = lib["clips"][0]
            ext_path = td_p / "right_fwd.npz"
            body_pos_w = np.zeros((72, 2, 3), dtype=np.float32)
            body_pos_w[:, 0, :] = c0["root_pos"] + np.array([1.5, -0.7, 0.0], dtype=np.float32)
            body_quat_w = np.zeros((72, 2, 4), dtype=np.float32)
            body_quat_w[:, 0, :] = c0["root_quat"]
            np.savez(ext_path, fps=np.float32(50.0), joint_pos=c0["q_ref"], body_pos_w=body_pos_w, body_quat_w=body_quat_w)
            loaded = km.load_holosoma_motion_npz(ext_path, name="RIGHT_FWD", kick_foot="right", bearing_deg=0.0, ankle_pitch_offset_rad=0.05)
            self.assertEqual(loaded["q_ref"].shape, (72, 29))
            self.assertAlmostEqual(float(loaded["root_pos"][0, 0]), 0.0, places=4)
            self.assertAlmostEqual(float(loaded["root_pos"][0, 1]), 0.0, places=4)
            self.assertTrue(loaded["source"].startswith("external_npz:"))
            lib_ov = km.build_kick_library(str(td_p))
            self.assertEqual(lib_ov["sources"][0], "external_npz:right_fwd.npz")
            self.assertEqual(lib_ov["sources"][1], "parametric_fk_v1")

    def test_hard_zero_gating_obs_masking_and_capture_point(self):
        lib = km.build_kick_library()
        default = km.G1_Q_NOM.astype(np.float32)
        lim = km.G1KinematicTree().dof_limits
        base_raw = np.linspace(-0.4, 0.4, 29, dtype=np.float32)
        huge_z = np.full(29, 3.0, dtype=np.float32)
        prev_dq = np.full(29, 0.4, dtype=np.float32)

        # Eq. 2 hard-zero guarantee: g_act == 0.0 -> EXACT 0.000000 residual & bit-identical LP1 target!
        tgt_loco, _, dq_loco = sk.soccer_apply_gated_action_np(base_raw, huge_z, 0.0, default, lim, prev_dq)
        tgt_lp1_pure = np.clip(default.astype(np.float64) + 0.5 * base_raw.astype(np.float64), lim[:, 0], lim[:, 1])
        self.assertEqual(float(np.max(np.abs(dq_loco))), 0.0)
        np.testing.assert_array_equal(tgt_loco, tgt_lp1_pure)

        # Smooth ramp-out check: 1.0 in main kick -> monotonic decay -> exact 0.0 after ramp
        gates = [sk.kick_gate_and_phase_np(k, 10, 82, 8, lib, 0)[0] for k in range(8, 93)]
        self.assertEqual(gates[0], 0.0)
        self.assertEqual(gates[2], 1.0)
        self.assertGreater(gates[74], 0.8)
        self.assertLess(gates[78], 0.35)
        self.assertLess(gates[79], 0.20)
        self.assertEqual(gates[-1], 0.0)

        # Sec. III-A observation masking: all 77 kick dims zero in LOCO, mode_onehot NEVER masked
        obs_loco = sk.build_soccer_actor_obs_np(
            np.zeros(103, np.float32), np.zeros(103, np.float32), np.ones(103, np.float32),
            False, 27, 2, 0.2, True, False, default, np.array([0, 0, 0.755]), 0.0,
            np.array([0.4, 0.0, 0.11]), np.array([3.0, 0.0, 0.0]), lib,
        )
        self.assertEqual(obs_loco.shape, (182,))
        self.assertEqual(float(np.max(np.abs(obs_loco[103:180]))), 0.0)
        np.testing.assert_array_equal(obs_loco[180:182], np.array([1.0, 0.0], np.float32))
        obs_kick = sk.build_soccer_actor_obs_np(
            np.zeros(103, np.float32), np.zeros(103, np.float32), np.ones(103, np.float32),
            True, 27, 2, 0.2, True, False, default, np.array([0, 0, 0.755]), 0.0,
            np.array([0.4, 0.0, 0.11]), np.array([3.0, 0.0, 0.0]), lib,
        )
        self.assertGreater(float(np.max(np.abs(obs_kick[103:180]))), 0.1)
        np.testing.assert_array_equal(obs_kick[180:182], np.array([0.0, 1.0], np.float32))

        # Exact mirror-symmetry involution M(M(x)) == x even with asymmetric LP1 mean/std
        rng = np.random.default_rng(7)
        x_rand = rng.normal(size=(8, 182)).astype(np.float32)
        m_asym = rng.normal(scale=0.1, size=(103,)).astype(np.float32)
        s_asym = rng.uniform(0.5, 2.0, size=(103,)).astype(np.float32)
        self.assertLess(float(np.max(np.abs(sk.mirror_actor_obs_np(sk.mirror_actor_obs_np(x_rand, m_asym, s_asym), m_asym, s_asym) - x_rand))), 1e-5)
        z_rand = rng.normal(size=(8, 29)).astype(np.float32)
        np.testing.assert_array_equal(sk.mirror_action_np(sk.mirror_action_np(z_rand)), z_rand)
        # Bilateral FWD clip obs must mirror identically (0.000000 error!)
        obs_r0 = sk.build_soccer_actor_obs_np(
            np.zeros(103, np.float32), np.zeros(103, np.float32), np.ones(103, np.float32),
            True, 27, 0, 0.12, True, False, default, np.array([0, 0, 0.755]), 0.0,
            lib["ball_nom_pos"][0], np.array([3.0, 0.4, 0.1]), lib,
        )
        obs_l0 = sk.build_soccer_actor_obs_np(
            np.zeros(103, np.float32), np.zeros(103, np.float32), np.ones(103, np.float32),
            True, 27, 1, -0.12, True, False, default, np.array([0, 0, 0.755]), 0.0,
            lib["ball_nom_pos"][1], np.array([3.0, -0.4, 0.1]), lib,
        )
        self.assertLess(float(np.max(np.abs(sk.mirror_actor_obs_np(obs_r0, np.zeros(103, np.float32), np.ones(103, np.float32)) - obs_l0))), 1e-5)

        # Eq. 5 Capture-Point Potential properties: bounded, single-support tighter than double-support, 0 on fall
        phi_ds = sk.compute_capture_point_phi_np([0.0, 0.0, 0.755], [0.0, 0.0, 0.0], [0.0, 0.12], [0.0, -0.12], 160.0, 160.0)
        phi_ss_center = sk.compute_capture_point_phi_np([0.0, 0.12, 0.755], [0.0, 0.0, 0.0], [0.0, 0.12], [0.0, -0.12], 320.0, 0.0)
        phi_ss_off = sk.compute_capture_point_phi_np([0.0, 0.0, 0.755], [0.0, -0.5, 0.0], [0.0, 0.12], [0.0, -0.12], 320.0, 0.0)
        phi_flight = sk.compute_capture_point_phi_np([0.0, 0.0, 0.755], [0.5, 0.0, 0.0], [0.0, 0.12], [0.0, -0.12], 0.0, 0.0)
        phi_fall = sk.compute_capture_point_phi_np([0.0, 0.0, 0.44], [0.0, 0.0, 0.0], [0.0, 0.12], [0.0, -0.12], 160.0, 160.0)
        self.assertAlmostEqual(phi_ds, 1.0, places=5)
        self.assertAlmostEqual(phi_ss_center, 1.0, places=5)
        self.assertLess(phi_ss_off, 0.35)
        self.assertLess(phi_flight, phi_ds)
        self.assertEqual(phi_fall, 0.0)

    def test_xml_builder_contacts_and_disposition_falsifiers(self):
        fake_rob = _build_minimal_g1_xml_bytes()
        fake_scn = b"<mujoco><include file='cm2_robot.xml'/><keyframe><key name='scn_home' qpos='" + b" ".join([b"0"] * 36) + b"'/></keyframe></mujoco>"
        fake_vars = dict(no_object={"cm2_robot.xml": fake_rob, "cm2_scene.xml": fake_scn})
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)):
            rob_b, scn_b, _ = sk.build_soccer_xml_blobs(None, n.frozen_plan(), presence=True)
        rt = ET.fromstring(rob_b)
        st = ET.fromstring(scn_b)
        self.assertEqual(len(rt.find(".//keyframe/key[@name='home']").get("qpos").split()), 43)
        self.assertEqual(len(rt.find(".//keyframe/key[@name='home']").get("qvel").split()), 41)
        self.assertEqual(len(st.find(".//keyframe/key[@name='scn_home']").get("qpos").split()), 43)
        self.assertIsNotNone(rt.find("worldbody/body[@name='soccer_ball_body']/freejoint[@name='soccer_ball_free']"))
        self.assertEqual(rt.find(".//geom[@name='soccer_ball_stripe_x']").get("density"), "0")
        self.assertEqual(rt.find(".//geom[@name='soccer_ball_stripe_z']").get("density"), "0")
        for gnm in ("left_foot_instep", "right_foot_instep", "left_shin_ball", "right_shin_ball"):
            gel = rt.find(f".//geom[@name='{gnm}']")
            self.assertIsNotNone(gel, msg=gnm)
            self.assertEqual(gel.get("density"), "0")
            self.assertEqual(gel.get("group"), "3")
            self.assertEqual(gel.get("contype"), "0")
            self.assertEqual(gel.get("conaffinity"), "0")
        self.assertEqual(rt.find(".//contact/pair[@name='soccer_ball_right_foot']").get("solref"), sk.BALL_FOOT_SOLREF)
        self.assertEqual(rt.find(".//contact/pair[@name='soccer_ball_right_foot_instep']").get("solref"), sk.BALL_FOOT_SOLREF)
        self.assertEqual(rt.find(".//contact/pair[@name='soccer_ball_left_foot_instep']").get("solref"), sk.BALL_FOOT_SOLREF)
        self.assertIsNotNone(rt.find(".//contact/pair[@name='soccer_ball_right_shin_ball']"))
        self.assertIsNone(rt.find(".//contact/pair[@name='soccer_ball_right_shin']"))
        self.assertIsNone(rt.find(".//contact/pair[@name='soccer_ball_left_shin']"))
        self.assertEqual(rt.find(".//contact/pair[@name='soccer_ball_floor']").get("solref"), sk.BALL_FLOOR_SOLREF)
        self.assertEqual(st.find("include").get("file"), "soccer_robot.xml")

        # MJX pyramidal contact decoder sanity (both sole & boot-instep geoms count for kick foot; floor counts sole only!)
        geom = np.array([[5, 1], [5, 7], [5, 8], [0, 1], [0, 2], [0, 8], [5, 6]], dtype=np.int32)
        adr = np.array([0, 4, 8, 12, 16, 20, 24], dtype=np.int32)
        dim = np.array([3, 3, 3, 3, 3, 3, 3], dtype=np.int32)
        dist = np.array([-0.001] * 7, dtype=np.float32)
        margin = np.zeros(7, dtype=np.float32)
        efc = np.array([5.0] * 4 + [10.0] * 4 + [15.0] * 4 + [40.0] * 4 + [45.0] * 4 + [99.0] * 4 + [1.0] * 4, dtype=np.float32)
        f_bl, f_br, f_bunw, f_fl, f_fr, f_sf, sup, ok = sk.mjx_soccer_contacts(
            np, geom, adr, dim, dist, margin, efc, 5, 1, 2, 0, lfi_gid=7, rfi_gid=8
        )
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(f_bl), 60.0, places=4)   # 20 (sole) + 40 (instep)
        self.assertAlmostEqual(float(f_br), 60.0, places=4)   # 60 (right_foot_instep)
        self.assertAlmostEqual(float(f_bunw), 4.0, places=4)  # only geom 6 (shin_ball)
        self.assertAlmostEqual(float(f_fl), 160.0, places=4)
        self.assertAlmostEqual(float(f_fr), 180.0, places=4)  # floor<->instep (99*4) NOT counted in floor sole!
        self.assertEqual(int(sup), 2)

        # Disposition pass + anti-cheat falsifiers
        good11 = [
            dict(
                mode=m[0], survived=True,
                has_kicked=(m[1] in (sk.SMODE_KICK_STANCE, sk.SMODE_KICK_FROM_WALK)),
                ball_peak_speed_mps=3.5 if m[1] in (sk.SMODE_KICK_STANCE, sk.SMODE_KICK_FROM_WALK) else 0.0,
                min_target_dist_m=0.55 if m[1] in (sk.SMODE_KICK_STANCE, sk.SMODE_KICK_FROM_WALK) else 5.0,
                residual_max_abs_rad=0.0 if m[1] == sk.SMODE_LOCO_PURE else 0.85,
            )
            for m in sk.SOCCER_CPU_EVAL_MODES
        ]
        self.assertEqual(sk.soccer_cpu_eval_disposition(good11), "SOCCER_S1_PASS_REVIEW")
        # Falsifier 1: non-zero residual during LOCO
        bad_loco = [dict(r, residual_max_abs_rad=1e-4) if r["mode"] == "LOCO_WALK_FWD" else r for r in good11]
        self.assertEqual(sk.soccer_cpu_eval_disposition(bad_loco), "HOLD_SOCCER_S1")
        # Falsifier 2: mid-swing abort falls
        bad_abort = [dict(r, survived=False) if r["mode"] == "HANDOFF_MID_SWING_ABORT" else r for r in good11]
        self.assertEqual(sk.soccer_cpu_eval_disposition(bad_abort), "HOLD_SOCCER_S1")
        # Falsifier 3: weak shot speed
        bad_spd = [dict(r, ball_peak_speed_mps=1.1) if r["has_kicked"] else r for r in good11]
        self.assertEqual(sk.soccer_cpu_eval_disposition(bad_spd), "HOLD_SOCCER_S1")
        # Falsifier 4: bilateral left-foot miss
        bad_left = [dict(r, has_kicked=False) if r["mode"] == "KICK_L_FWD_0" else r for r in good11]
        self.assertEqual(sk.soccer_cpu_eval_disposition(bad_left), "HOLD_SOCCER_S1")
        # soccer-s2 12-mode disposition (requires KICK_L_LAT_0!)
        self.assertEqual(sk.soccer_cpu_eval_disposition(good11, phase="soccer-s2"), "HOLD_SOCCER_S2")
        good12 = good11 + [dict(mode="KICK_L_LAT_0", survived=True, has_kicked=True, ball_peak_speed_mps=3.4, min_target_dist_m=0.60, residual_max_abs_rad=0.80)]
        self.assertEqual(sk.soccer_cpu_eval_disposition(good12, phase="soccer-s2"), "SOCCER_S2_PASS_REVIEW")

    def test_ast_attributes_and_mock_e2e_jax_mjx_ppo_cpu_eval(self):
        # 1. Static AST attribute check across all research/soccer/*.py
        mod_map = {"n": n, "h": h, "cm3": cm3, "km": km, "sk": sk, "rcm": rcm}
        for fname in (
            "research/soccer/kick_motions.py",
            "research/soccer/soccer_kick.py",
            "research/soccer/render_soccer_videos.py",
        ):
            src = (n.ROOT / fname).read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                    self.assertTrue(
                        hasattr(mod_map[node.value.id], node.attr),
                        f"Missing {node.value.id}.{node.attr} in {fname}:L{node.lineno}",
                    )

        # 2. Pure-NumPy mock JAX + MJX + Optax + MuJoCo E2E pipeline verification
        class _At:
            def __init__(self, a): self._a = a
            def __getitem__(self, idx): self._i = idx; return self
            def set(self, v):
                o = np.array(self._a, copy=True)
                o[self._i] = np.asarray(v, dtype=o.dtype)
                return _Arr(o)

        class _Arr(np.ndarray):
            def __new__(cls, a): return np.asarray(a).view(cls)
            @property
            def at(self): return _At(self)

        wrap = lambda x: x if isinstance(x, _Arr) else (_Arr(x) if isinstance(x, (np.ndarray, float, int, bool, np.generic)) else x)

        class _JP:
            float32 = np.float32; int32 = np.int32; bool_ = np.bool_; pi = np.pi
            def __getattr__(self, k): return lambda *a, **kw: wrap(getattr(np, k)(*a, **kw))
            def asarray(self, x, dtype=None): return _Arr(np.asarray(x, dtype=dtype))
            def array(self, x, dtype=None): return _Arr(np.array(x, dtype=dtype))
            def zeros(self, s, dtype=np.float32): return _Arr(np.zeros(s, dtype=dtype))
            def zeros_like(self, x): return _Arr(np.zeros_like(x))
            def broadcast_to(self, x, s): return _Arr(np.broadcast_to(x, s).copy())
            def concatenate(self, xs, axis=0): return _Arr(np.concatenate([np.asarray(x) for x in xs], axis=axis))
            def stack(self, xs, axis=0): return _Arr(np.stack([np.asarray(x) for x in xs], axis=axis))
            def where(self, c, a, b): return _Arr(np.where(c, a, b))
            def clip(self, x, lo, hi): return _Arr(np.clip(x, lo, hi))
            def fmod(self, a, b): return _Arr(np.fmod(a, b))
            def expm1(self, x): return _Arr(np.expm1(x))
            def cross(self, a, b): return _Arr(np.cross(np.asarray(a), np.asarray(b)))
            linalg = SimpleNamespace(norm=lambda x, axis=None: _Arr(np.linalg.norm(x, axis=axis)))

        jp = _JP()

        def tmap(f, t, *rs):
            if isinstance(t, dict): return {k: tmap(f, t[k], *(r[k] for r in rs)) for k in t}
            if isinstance(t, tuple): return tuple(tmap(f, t[i], *(r[i] for r in rs)) for i in range(len(t)))
            if isinstance(t, list): return [tmap(f, t[i], *(r[i] for r in rs)) for i in range(len(t))]
            if hasattr(t, "_f"): return type(t)(**{k: tmap(f, getattr(t, k), *(getattr(r, k) for r in rs)) for k in t._f})
            return f(t, *rs)

        def tleaves(t):
            if isinstance(t, dict): return [x for v in t.values() for x in tleaves(v)]
            if isinstance(t, (tuple, list)): return [x for v in t for x in tleaves(v)]
            if hasattr(t, "_f"): return [x for k in t._f for x in tleaves(getattr(t, k))]
            return [t]

        idxt = lambda t, i: tmap(lambda x: wrap(x[i]), t)
        stkt = lambda ts: tmap(lambda *xs: _Arr(np.stack([np.asarray(x) for x in xs], axis=0)), *ts)

        class _Jax:
            tree_util = SimpleNamespace(tree_map=tmap, tree_leaves=tleaves)
            jit = staticmethod(lambda f: f)
            nn = SimpleNamespace(silu=lambda x: _Arr(np.asarray(x, np.float32) / (1.0 + np.exp(-np.asarray(x, np.float32)))))
            class lax:
                stop_gradient = staticmethod(lambda x: x)
                @staticmethod
                def cond(pred, true_fn, false_fn, operand):
                    return true_fn(operand) if bool(np.asarray(pred)) else false_fn(operand)
                @staticmethod
                def scan(f, init, xs, length=None, reverse=False):
                    c, ys = init, []
                    if xs is None:
                        for _ in range(length):
                            c, y = f(c, None)
                            ys.append(y)
                        return c, stkt(ys)
                    n_s = len(tleaves(xs)[0])
                    for i in (range(n_s - 1, -1, -1) if reverse else range(n_s)):
                        c, y = f(c, idxt(xs, i))
                        ys.append(y)
                    if reverse:
                        ys.reverse()
                    return c, stkt(ys)
            class random:
                PRNGKey = staticmethod(lambda s: _Arr(np.array([0, s], np.uint32)))
                split = staticmethod(lambda k, num=2: _Arr(np.stack([np.array([i, int(np.asarray(k).ravel()[-1]) + i + 1], np.uint32) for i in range(num)])))
                uniform = staticmethod(lambda k, sh, minval=0.0, maxval=1.0: _Arr(np.full(sh, 0.5 * (minval + maxval), np.float32)))
                randint = staticmethod(lambda k, sh, minval=0, maxval=1: _Arr(np.full(sh, minval, np.int32)))
                normal = staticmethod(lambda k, sh, dtype=np.float32: _Arr(np.zeros(sh, dtype)))
            @staticmethod
            def vmap(f, in_axes=0):
                def _v(*a):
                    axs = in_axes if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(a)
                    B = next(tleaves(x)[0].shape[0] for x, ax in zip(a, axs) if ax is not None)
                    return stkt([f(*[(idxt(x, i) if ax is not None else x) for x, ax in zip(a, axs)]) for i in range(B)])
                return _v
            @staticmethod
            def value_and_grad(f, has_aux=False):
                return lambda p, *a: (f(p, *a), tmap(lambda x: _Arr(np.zeros_like(x, np.float32)), p))

        class _Opt:
            clip_by_global_norm = staticmethod(lambda v: v)
            scale_by_adam = staticmethod(lambda: None)
            apply_updates = staticmethod(lambda p, u: tmap(lambda a, b: _Arr(np.asarray(a, np.float32) + np.asarray(b, np.float32)), p, u))
            @staticmethod
            def chain(*_):
                return SimpleNamespace(
                    init=lambda p: tmap(lambda x: _Arr(np.zeros_like(x, np.float32)), p),
                    update=lambda g, s, p=None: (g, s),
                )

        class _Con:
            _f = ("geom", "efc_address", "dim", "dist", "includemargin")
            def __init__(self, **kw):
                for k in self._f:
                    setattr(self, k, kw[k])

        class _Dat:
            _f = ("qpos", "qvel", "ctrl", "qacc_warmstart", "geom_xpos", "xpos", "xquat", "site_xmat", "sensordata", "qfrc_actuator", "contact", "efc_force")
            def __init__(self, **kw):
                for k in self._f:
                    setattr(self, k, kw[k])
            def replace(self, **kw):
                d = {k: getattr(self, k) for k in self._f}
                d.update(kw)
                return _Dat(**d)

        lib = km.build_kick_library()
        plan = n.frozen_plan()
        b0 = lib["ball_nom_pos"][0]

        def _mk_d(_):
            qp0 = np.zeros(43, np.float32)
            qp0[:36] = np.asarray(plan["cm2"]["qpos_reset"], np.float32)
            qp0[36:39] = b0.astype(np.float32)
            qp0[39] = 1.0
            gx = np.zeros((4, 3), np.float32)
            gx[1] = [0.0, 0.12, 0.03]
            gx[2] = [0.0, -0.12, 0.03]
            gx[3] = b0.astype(np.float32)
            xp_b = np.array([[0.0, 0.12, 0.03], [0.0, -0.12, 0.03], [0.0, 0.0, 0.95]], np.float32)
            xq_b = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (3, 1))
            return _Dat(
                qpos=_Arr(qp0), qvel=_Arr(np.zeros(41, np.float32)), ctrl=_Arr(np.zeros(29, np.float32)),
                qacc_warmstart=_Arr(np.zeros(41, np.float32)),
                geom_xpos=_Arr(gx), xpos=_Arr(xp_b), xquat=_Arr(xq_b),
                site_xmat=_Arr(np.eye(3, dtype=np.float32).reshape(1, 9)),
                sensordata=_Arr(np.zeros(20, np.float32)),
                qfrc_actuator=_Arr(np.zeros(41, np.float32)),
                contact=_Con(
                    geom=_Arr(np.array([[3, 5], [0, 1], [0, 2]], np.int32)),
                    efc_address=_Arr(np.array([0, 4, 8], np.int32)),
                    dim=_Arr(np.full(3, 3, np.int32)),
                    dist=_Arr(np.full(3, -0.001, np.float32)),
                    includemargin=_Arr(np.zeros(3, np.float32)),
                ),
                efc_force=_Arr(np.array([10.0] * 4 + [40.0] * 4 + [40.0] * 4, np.float32)),
            )

        def _mjx_step_mock(m, d):
            # Simulate realistic ball launch impulse when right hip pitch swings forward during strike!
            if float(d.ctrl[6]) < -0.60:
                qv = d.qvel.at[35].set(np.float32(3.2))
                qp = d.qpos.at[36].set(np.float32(float(d.qpos[36]) + 0.006))
                return d.replace(qpos=qp, qvel=qv)
            return d

        mjx_m = SimpleNamespace(make_data=_mk_d, forward=lambda m, d: d, step=_mjx_step_mock, put_model=lambda m: m)

        class _MjM:
            def __init__(self, nq=43, nv=41):
                self.nq = nq; self.nv = nv; self.nu = 29; self.nmocap = 0
                self.opt = SimpleNamespace(iterations=0, ls_iterations=0)
                self.sensor_adr = [0, 3, 6, 9, 12]
                self.body_mass = np.array([1.0, 1.0, 1.0, sk.BALL_MASS_KG] if nq == 43 else [1.0, 1.0, 1.0], dtype=np.float64)
                self.jnt_qposadr = np.array([36], dtype=np.int32)
                self.jnt_dofadr = np.array([35], dtype=np.int32)

        class _MjD:
            def __init__(self, _):
                self.qpos = np.zeros(43)
                self.qpos[:36] = plan["cm2"]["qpos_reset"]
                self.qpos[36:39] = b0
                self.qpos[39] = 1.0
                self.qvel = np.zeros(41)
                self.ctrl = np.zeros(29)
                self.qacc_warmstart = np.zeros(41)
                self.qfrc_actuator = np.zeros(41)
                self.geom_xpos = np.zeros((4, 3))
                self.geom_xpos[3] = b0
                self.ncon = 3
                self.contact = [SimpleNamespace(geom1=3, geom2=5), SimpleNamespace(geom1=0, geom2=1), SimpleNamespace(geom1=0, geom2=2)]

        def _cpu_step(m, d):
            if d.ctrl[6] < -0.60:
                d.qvel[35] = 3.1
                d.qpos[36] += 0.006

        name_map = {
            "floor": 0, "left_foot": 1, "right_foot": 2, "soccer_ball": 3,
            "left_foot_instep": 4, "right_foot_instep": 5, "left_shin_ball": 6, "right_shin_ball": 7,
            "imu_in_pelvis": 0, "left_ankle_roll_link": 0, "right_ankle_roll_link": 1, "torso_link": 2, "soccer_ball_body": 3,
            "local_linvel_pelvis": 0, "gyro_pelvis": 1, "global_linvel_pelvis": 2,
            "left_foot_global_linvel": 3, "right_foot_global_linvel": 4,
            "soccer_ball_free": 0,
        }

        class _Mj:
            __version__ = "3.2.7"
            mjtObj = SimpleNamespace(mjOBJ_GEOM=0, mjOBJ_BODY=1, mjOBJ_SITE=2, mjOBJ_SENSOR=3, mjOBJ_JOINT=4)
            MjModel = SimpleNamespace(from_xml_path=staticmethod(lambda p: _MjM(36, 35) if "no_ball" in str(p) else _MjM(43, 41)))
            MjData = _MjD
            mj_name2id = staticmethod(lambda m, k, nm: name_map[nm])
            mj_resetData = staticmethod(lambda m, d: None)
            mj_forward = staticmethod(lambda m, d: None)
            mj_step = staticmethod(_cpu_step)
            mj_contactForce = staticmethod(lambda m, d, i, out: out.__setitem__(slice(None), [40.0 if i == 0 else 160.0, 0, 0, 0, 0, 0]))
            mjx = mjx_m

        fake_rob = _build_minimal_g1_xml_bytes()
        fake_scn = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_vars = dict(no_object={"cm2_robot.xml": fake_rob, "cm2_scene.xml": fake_scn})
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        lp1_mat = dict(
            default=np.asarray(plan["cm2"]["q_target_nominal"], np.float32),
            norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
            layers=[
                (np.zeros((103, 512), np.float32), np.zeros(512, np.float32)),
                (np.zeros((512, 256), np.float32), np.zeros(256, np.float32)),
                (np.zeros((256, 64), np.float32), np.zeros(64, np.float32)),
                (np.zeros((64, 58), np.float32), np.zeros(58, np.float32)),
            ],
            act=lambda o: np.zeros(29, np.float32),
        )

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(sys.modules, {"mujoco": _Mj, "mujoco.mjx": mjx_m}), \
             mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)), \
             mock.patch.object(n, "cm_sensors", return_value=dict(linvel=np.zeros(3), gyro=np.zeros(3), imu_matrix=np.eye(3).reshape(9))):
            td_p = Path(td)
            # Compile MJX model + verify dry-compile XML
            dry = sk._dry_compile_soccer_xml(None, plan)
            self.assertEqual(dry["ball"]["nq"], 43)
            self.assertAlmostEqual(dry["ball"]["ball_mass_kg"], sk.BALL_MASS_KG, places=4)
            _, _, mjm, mjxm, ids, lim, eff = sk._compile_mjx_soccer_model(None, plan, td_p)
            eng = sk._make_jax_soccer_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff, lib)
            # Mandatory live ball-strike + LP1 walking solver parity gate
            par = sk._run_soccer_solver_parity(None, plan, td_p, _Mj, mjx_m, mjm, mjxm, ids, eng, lp1_mat, lim, lib)
            self.assertTrue(par["parity_pass"])
            self.assertGreaterEqual(par["strike_cpu_force_max_N"], 35.0)
            self.assertGreaterEqual(par["strike_mjx_force_max_N"], 35.0)
            self.assertEqual(par["strike_cpu_unw_force_max_N"], 0.0)
            self.assertEqual(par["strike_mjx_unw_force_max_N"], 0.0)
            self.assertGreaterEqual(par["strike_cpu_ball_speed_mps"], 3.0)
            self.assertGreaterEqual(par["strike_mjx_ball_speed_mps"], 3.0)

            # Collect rollout across ALL 4 training modes (including in-motion walk-spawn at step 20!)
            p = sk.init_soccer_params_np(seed=26093885)
            pol = tmap(lambda x: jp.asarray(x, np.float32), p["policy"])
            val = tmap(lambda x: jp.asarray(x, np.float32), p["value"])
            modes_np, skills_np = sk.make_soccer_env_specs(12)
            # Ensure all 4 modes present
            self.assertEqual(set(modes_np.tolist()), {0, 1, 2, 3})
            st = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(1), 12), jp.asarray(modes_np), jp.asarray(skills_np))
            # Collect 22 steps so KICK_STANCE (k=10) AND KICK_FROM_WALK (k=20 teleport!) BOTH execute!
            _, traj, boot = eng["make_collector"](22)(dict(policy=pol, value=val), st, _Jax.random.PRNGKey(2))
            self.assertTrue(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)))
            # Pure LOCO envs must have exact 0.0 act_mask & 0.0 reward across ALL 22 steps!
            loco_idx = np.where(modes_np == sk.SMODE_LOCO_PURE)[0]
            self.assertEqual(float(np.max(np.asarray(traj["act_mask"])[:, loco_idx])), 0.0)
            self.assertEqual(float(np.max(np.abs(np.asarray(traj["reward"])[:, loco_idx]))), 0.0)
            # KICK_STANCE envs must activate at k=10 and stay 0.0 for k<10
            st_idx = np.where(modes_np == sk.SMODE_KICK_STANCE)[0]
            self.assertEqual(float(np.max(np.asarray(traj["act_mask"])[:10, st_idx])), 0.0)
            self.assertEqual(float(np.min(np.asarray(traj["act_mask"])[10:22, st_idx])), 1.0)

            ret, adv = eng["compute_gae"](traj["reward"], traj["value"], boot, traj["terminated"], traj["truncated"])
            fl = lambda x: x.reshape((-1,) + x.shape[2:])
            ag, vg, am, vl, fin = eng["grad_step"](pol, val, dict(
                actor_obs=fl(traj["actor_obs"]), critic_obs=fl(traj["critic_obs"]),
                z=fl(traj["z"]), old_lp=fl(traj["old_lp"]),
                ret=fl(ret), adv=fl(adv), act_mask=fl(traj["act_mask"]),
            ))
            self.assertTrue(bool(fin))
            oa = eng["tx_actor"].init(pol)
            oc = eng["tx_critic"].init(val)
            val_w, oc_w = eng["apply_critic_only"](val, oc, vg, jp.float32(3e-3))
            eng["apply_adam"](pol, val_w, oa, oc_w, ag, vg, jp.float32(2.4e-4), jp.float32(3e-3))

            # Checkpoint save / load round-trip
            ckpt_p = td_p / "policy_SOCCER_S1_TEST.npz"
            rec = cm3.save_checkpoint_npz(ckpt_p, p["policy"], dict(arch=sk.SOCCER_ARCH, phase="soccer-s1"))
            pol_ld, meta_ld = sk.load_soccer_checkpoint_npz(ckpt_p)
            self.assertEqual(meta_ld["arch"], sk.SOCCER_ARCH)
            self.assertEqual(rec["bytes"], ckpt_p.stat().st_size)
            np.testing.assert_array_equal(pol_ld["log_std"], p["policy"]["log_std"])

            # CPU evaluation across LOCO, KICK_STANCE, HANDOFF_IN_MOTION, and HANDOFF_MID_SWING_ABORT
            for idx_e in (0, 2, 9, 10):
                ep_d = td_p / f"cpu_ep_{idx_e}"
                ep_d.mkdir()
                row = sk.run_soccer_cpu_eval_episode(None, plan, ep_d, lp1_mat, pol_ld, sk.SOCCER_CPU_EVAL_MODES[idx_e], lib=lib)
                self.assertTrue(row["survived"], msg=row)
                if sk.SOCCER_CPU_EVAL_MODES[idx_e][1] == sk.SMODE_LOCO_PURE:
                    self.assertEqual(row["residual_max_abs_rad"], 0.0)

            # Verify soccer-s2 engine (randomized LP1 phase, directional rewards, mirror_clone_step, sym_reg_w, 12-mode eval)
            eng2 = sk._make_jax_soccer_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff, lib, is_s2=True)
            st2 = eng2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(11), 12), jp.asarray(modes_np), jp.asarray(skills_np))
            _, traj2, boot2 = eng2["make_collector"](22)(dict(policy=pol, value=val), st2, _Jax.random.PRNGKey(12))
            self.assertTrue(bool(np.all(np.asarray(traj2["all_fin"]) > 0.5)))
            ret2, adv2 = eng2["compute_gae"](traj2["reward"], traj2["value"], boot2, traj2["terminated"], traj2["truncated"])
            mb2 = dict(
                actor_obs=fl(traj2["actor_obs"]), critic_obs=fl(traj2["critic_obs"]),
                z=fl(traj2["z"]), old_lp=fl(traj2["old_lp"]),
                ret=fl(ret2), adv=fl(adv2), act_mask=fl(traj2["act_mask"]),
            )
            ag_c, vg_c, cm_c, vl_c, fin_c = eng2["mirror_clone_step"](pol, pol, val, mb2)
            self.assertTrue(bool(fin_c))
            self.assertIn("clone_mse", cm_c)
            ag2, vg2, am2, vl2, fin2 = eng2["grad_step"](pol, val, mb2)
            self.assertTrue(bool(fin2))
            self.assertIn("sym_mse", am2)
            for idx_e in (9, 10):
                ep_d2 = td_p / f"cpu_s2_ep_{idx_e}"
                ep_d2.mkdir()
                row2 = sk.run_soccer_cpu_eval_episode(None, plan, ep_d2, lp1_mat, pol_ld, sk.SOCCER_S2_CPU_EVAL_MODES[idx_e], lib=lib, is_s2=True)
                self.assertTrue(row2["survived"], msg=row2)


if __name__ == "__main__":
    unittest.main()
