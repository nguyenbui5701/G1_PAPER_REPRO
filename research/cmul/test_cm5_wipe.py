"""Pure-CPU unit tests for CM5-A Wipe Whiteboard (Table 1 Row 1)."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm5_wipe as cm5w
from research.cmul import native_eval as n


class CM5WipeUnitTests(unittest.TestCase):
    def test_contract_pins_and_launcher(self):
        c = cm5w.wipe_contract()
        sha = cm5w.wipe_contract_sha()
        self.assertEqual(c["schema"], "IARL_CM5_WIPE_WHITEBOARD_PPO_V1")
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(c["actor_obs_dim"], 124)
        self.assertEqual(c["critic_obs_dim"], 131)
        self.assertEqual(c["cmd_skip_dim"], 21)
        self.assertEqual(c["board_x_surf_nom_m"], 0.260)
        self.assertEqual(c["board_friction_mu"], 0.45)
        self.assertEqual(c["training_transitions_cap"], 6_291_456)
        self.assertEqual(c["optimizer_updates_cap"], 3_072)
        self.assertEqual(cm5w.phase_sha("cm5-wipe"), sha)
        self.assertEqual(cm5w.permission_token("cm5-wipe"), "CM5_WIPE_R2_6M_3072SGD")
        # Historical CM4/CM3 contracts untouched
        self.assertEqual(cm4.s3_contract_sha(), "aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn("CM5_WIPE_R2_6M_3072SGD", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            r = subprocess.run(
                ["bash", str(n.ROOT / "research/cmul/launch.sh"), "cm5-wipe", "status"],
                capture_output=True, text=True, env=env, check=True,
            )
            self.assertIn(f"iarl_cm5-wipe_native_once_{sha}", r.stdout)
            self.assertIn("UNCLAIMED", r.stdout)

    def test_oval_wipe_trajectory_arc_and_obs_decoupling(self):
        pts = [cm5w.wipe_target_yz_np(k)[:2] for k in range(cm5w.WIPE_START, cm5w.WIPE_END + 1)]
        arc = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        self.assertGreater(arc, 0.40)
        self.assertLess(arc, 0.48)
        # Same-trajectory ON vs OFF observation differs ONLY in c_bar(103) and intent(104)!
        obs103 = np.linspace(-0.2, 0.2, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32); std = np.ones(103, dtype=np.float32)
        kw = dict(
            wave_active=True, obj_present=True, step_t=75,
            pelvis_pos=[0.0, 0.0, 0.755], imu_mat_9=np.eye(3), hand_r_pos=[0.20, -0.17, 0.72],
            x_surf=cm5w.BOARD_X_SURF_NOM, qpos_root_xy=[0.0, 0.0], yaw=0.0, ref_xy=[0.0, 0.0], ref_yaw=0.0,
        )
        o_on = cm5w.build_wipe_actor_obs_np(obs103, mean, std, True, **kw)
        o_off = cm5w.build_wipe_actor_obs_np(obs103, mean, std, False, **kw)
        self.assertEqual(o_on.shape, (124,))
        np.testing.assert_array_equal(o_on[103:106], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(o_off[103:106], [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(o_on[105:], o_off[105:])
        # Zero-init identity & checkpoint roundtrip
        p = cm5w.init_wipe_params_np(seed=5)
        mu0, ls0, h0, h1 = cm5w.wipe_actor_with_hidden_np(p["policy"], o_on)
        np.testing.assert_array_equal(mu0, np.zeros(29, dtype=np.float32))
        self.assertEqual(h0.shape, (192,)); self.assertEqual(h1.shape, (96,))
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM5_WIPE_TEST.npz"
            cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm5_wipe_cmd_skip", role="TEST"))
            pol2, meta2 = cm5w.load_wipe_checkpoint_npz(ck)
            self.assertEqual(meta2["arch"], "cm5_wipe_cmd_skip")
            np.testing.assert_array_equal(pol2["log_std"], p["policy"]["log_std"])

    def test_board_contact_decoder_and_reward_ordering(self):
        # Geoms: 0=floor, 1=lf, 2=rf, 3=hand_r, 4=board, 5=hand_l
        geom = np.array([
            [4, 3],  # board <-> right_hand (intended, condim=3, sliding friction)
            [4, 5],  # board <-> left_hand (unwanted!)
            [0, 1],  # floor <-> lf
            [0, 2],  # floor <-> rf
        ], dtype=np.int32)
        address = np.array([0, 4, 8, 12], dtype=np.int32)
        dim = np.array([3, 3, 3, 3], dtype=np.int32)
        dist = np.full(4, -0.001, dtype=np.float32)
        margin = np.zeros(4, dtype=np.float32)
        efc = np.array([
            3.0, 1.0, 1.5, 0.5,     # normal=6.0 N, |3-1|+|1.5-0.5|=3.0 -> tang=0.45*3=1.35 N
            1.0, 1.0, 0.5, 0.5,     # unwanted=3.0 N
            45.0, 45.0, 45.0, 45.0, # lf=180 N
            45.0, 45.0, 45.0, 45.0, # rf=180 N
        ], dtype=np.float32)
        fb, ft, unw, sf, fl, fr, sup, ok = cm5w.mjx_board_contacts(np, geom, address, dim, dist, margin, efc, 4, 3, 0, 1, 2)
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(fb), 6.0, places=5)
        self.assertAlmostEqual(float(ft), 1.35, places=5)
        self.assertAlmostEqual(float(unw), 3.0, places=5)
        self.assertEqual(int(sup), 2)

        # Reward ordering
        dq0 = np.zeros(29, dtype=np.float32)
        base = dict(
            wave_active=True, obj_present=True, step_t=80,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.004,
            root_z_min=0.75, tilt_max_deg=3.0, jnt_ex_max=0.0, dx_l=0.0, dy_l=0.0, dyaw=0.0,
            delta_q=dq0, prev_delta_q=dq0,
        )
        # WIPE_ON: sliding contact > static contact > hovering off board
        r_slide = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.01, step_slide_m=0.008, f_mean=6.0, f_max=7.0, n_ge1=10, dwell_cur=15, **base)
        r_static = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.01, step_slide_m=0.0, f_mean=6.0, f_max=7.0, n_ge1=10, dwell_cur=15, **base)
        r_hover = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.04, yz_err=0.01, step_slide_m=0.008, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, **base)
        self.assertGreater(r_slide, r_static + 2.5)
        self.assertGreater(r_static, r_hover + 6.0)
        # WIPE_OFF: tracking wave at 4.5 cm hover > frozen away from yz > touching board
        r_off_wave = cm5w.wipe_step_reward_np(contact_intent=False, gap_x=0.045, yz_err=0.01, step_slide_m=0.008, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, **base)
        r_off_still = cm5w.wipe_step_reward_np(contact_intent=False, gap_x=0.045, yz_err=0.14, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, **base)
        r_off_touch = cm5w.wipe_step_reward_np(contact_intent=False, gap_x=0.0, yz_err=0.01, step_slide_m=0.008, f_mean=4.0, f_max=5.0, n_ge1=10, dwell_cur=0, **base)
        self.assertGreater(r_off_wave, r_off_still + 2.5)
        self.assertGreater(r_off_wave, r_off_touch + 10.0)

    def test_xml_builder_and_pass_disposition_falsifiers(self):
        fake_robot = (
            "<mujoco><asset><mesh file='../../mujoco_menagerie/unitree_g1/assets/pelvis.STL'/></asset>"
            "<worldbody><body name='pelvis' pos='0 0 0.793'/>"
            "<geom name='cm2_part_A' type='sphere' size='0.025' pos='0.25 0.21 0.68'/>"
            "<geom name='cm2_part_B' type='sphere' size='0.025' pos='0.25 0.36 0.68'/></worldbody>"
            "<contact><pair name='cm2_pair_0' geom1='cm2_part_A' geom2='left_hand_collision' condim='3'/></contact>"
            "</mujoco>"
        ).encode("utf-8")
        fake_scene = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_variants = dict(
            object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene},
            no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene},
        )
        with mock.patch.object(n, "cm_inputs", return_value=(None, {}, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_variants)):
            rob_b, scn_b, _ = cm5w.build_cm5_wipe_xml_blobs(None, None, presence=True)
        root = ET.fromstring(rob_b)
        self.assertEqual(Path(root.find(".//asset/mesh").get("file")).name, "pelvis.STL")
        self.assertNotIn("..", root.find(".//asset/mesh").get("file"))
        bd = root.find("worldbody/body[@name='cm5_board_body']")
        self.assertIsNotNone(bd)
        self.assertEqual(bd.get("mocap"), "true")
        self.assertEqual(len(root.findall(".//contact/pair")), 1 + len(cm5w.ROBOT_OTHER_GEOMS))
        self.assertEqual(ET.fromstring(scn_b).find("include").get("file"), "cm5_wipe_robot.xml")

        # Disposition pass + anti-cheat falsifier (OFF must actually wave >= 15 cm!)
        good = [
            dict(mode="WIPE_STANCE", survived=True, hold_dwell=0, contact_wipe_dist_m=0.0, air_sweep_dist_m=0.0, wipe_yz_rmse_m=0.0, fp_controls=0, board_force_peak=0.0),
            dict(mode="WIPE_NOM_ON", survived=True, hold_dwell=35, contact_wipe_dist_m=0.32, air_sweep_dist_m=0.35, wipe_yz_rmse_m=0.025, fp_controls=0, board_force_peak=8.5),
            dict(mode="WIPE_NOM_OFF", survived=True, hold_dwell=0, contact_wipe_dist_m=0.0, air_sweep_dist_m=0.30, wipe_yz_rmse_m=0.030, fp_controls=0, board_force_peak=0.0),
        ]
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good), "CM5_WIPE_PASS_REVIEW")
        # Falsifier: OFF freezes arm (air_sweep_dist = 0.02 m < 0.15 m) -> MUST HOLD!
        cheat_off = [dict(r, air_sweep_dist_m=0.02) if r["mode"] == "WIPE_NOM_OFF" else r for r in good]
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(cheat_off), "HOLD_CM5_WIPE")
        # Falsifier: ON presses statically without sliding (contact_wipe_dist = 0.05 m < 0.20 m) -> MUST HOLD!
        static_on = [dict(r, contact_wipe_dist_m=0.05) if r["mode"] == "WIPE_NOM_ON" else r for r in good]
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(static_on), "HOLD_CM5_WIPE")


if __name__ == "__main__":
    unittest.main()
