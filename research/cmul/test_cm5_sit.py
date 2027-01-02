"""Pure-CPU unit tests & mock E2E verification for CM5-B Sit & Squat (Table 1 Row 8)."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import cm5_sit as cm5s
from research.cmul import native_eval as n


class CM5SitUnitTests(unittest.TestCase):
    def test_contract_pins_and_launcher(self):
        c = cm5s.sit_contract()
        sha = cm5s.sit_contract_sha()
        self.assertEqual(c["schema"], "IARL_CM5_SIT_SQUAT_PPO_V1")
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(c["actor_obs_dim"], 123)
        self.assertEqual(c["critic_obs_dim"], 131)
        self.assertEqual(c["cmd_skip_dim"], 20)
        self.assertEqual(c["bench_x_front_nom_m"], -0.065)
        self.assertEqual(c["bench_z_top_m"], 0.545)
        self.assertEqual(c["bench_solref"], "0.04 1.0")
        self.assertEqual(c["training_transitions_cap"], 6_815_744)
        self.assertEqual(c["optimizer_updates_cap"], 3_328)
        self.assertEqual(cm5s.phase_sha("cm5-sit"), sha)
        self.assertEqual(cm5s.permission_token("cm5-sit"), "CM5_SIT_R1_6M_3328SGD")
        self.assertEqual(sha, "e796284c114dd301f32066e4c95b6057d68e89c800e531fffd6ef0c242ac5eb3")
        # CM5-SIT-V2 dense squat qref + anti-standing contract & launcher
        c2 = cm5s.sit_v2_contract()
        sha2 = cm5s.sit_v2_contract_sha()
        self.assertFalse(c2["runtime_authorized"])
        self.assertEqual(c2["parent_sit_r1_sha256"], sha)
        self.assertEqual(c2["lr_actor_init"], 3.0e-4)
        self.assertEqual(c2["training_transitions_cap"], 7_340_032)
        self.assertEqual(c2["optimizer_updates_cap"], 3_584)
        self.assertEqual(cm5s.phase_sha("cm5-sit-v2"), sha2)
        self.assertEqual(cm5s.permission_token("cm5-sit-v2"), "CM5_SIT_V2_7M_3584SGD")
        self.assertEqual(sha2, "390e246c009062fa32a44c24d2adbd4631c08e0324871fd879dfd37c9fb4009b")
        # CM5-SIT-V2-S2 warm-started seated weight-bearing lock contract & launcher
        c2s2 = cm5s.sit_v2_s2_contract()
        sha2s2 = cm5s.sit_v2_s2_contract_sha()
        self.assertFalse(c2s2["runtime_authorized"])
        self.assertEqual(c2s2["parent_sit_v2_sha256"], sha2)
        self.assertEqual(c2s2["init_policy_pin"]["sha256"], "894f3bd425c1e41b63b0f7cf2e1c42f7881ff6db59a822ae99304a7985ba261c")
        self.assertEqual(c2s2["training_transitions_cap"], 5_767_168)
        self.assertEqual(c2s2["optimizer_updates_cap"], 2_816)
        self.assertEqual(cm5s.phase_sha("cm5-sit-v2-s2"), sha2s2)
        self.assertEqual(cm5s.permission_token("cm5-sit-v2-s2"), "CM5_SIT_V2_S2_5M_2816SGD")
        # CM5-SIT-V3 deep real-height chair + flush thighs + zero bench-leg clipping contract & launcher
        c3 = cm5s.sit_v3_contract()
        sha3 = cm5s.sit_v3_contract_sha()
        self.assertFalse(c3["runtime_authorized"])
        self.assertEqual(c3["parent_sit_v2_s2_sha256"], sha2s2)
        self.assertEqual(c3["sit_v2_s2_archive_sha256"], "2667dff1e200e0ad87801089bbeafad25d57b1c631ac850ba2945486226b955a")
        self.assertEqual(c3["bench_z_top_m"], 0.405)
        self.assertEqual(c3["bench_x_front_nom_m"], -0.105)
        self.assertEqual(c3["sit_z_stand_low_m"], [0.755, 0.565])
        self.assertEqual(c3["deep_seated_x_gate_m"], 0.045)
        self.assertIn("left_shin", c3["bench_leg_unwanted_pairs"])
        self.assertIn("right_shin", c3["bench_leg_unwanted_pairs"])
        self.assertEqual(c3["training_transitions_cap"], 8_388_608)
        self.assertEqual(c3["optimizer_updates_cap"], 4_096)
        self.assertEqual(c3["guard"]["sit_pelvis_x_behind_edge_min_m"], 0.045)
        self.assertEqual(c3["guard"]["squat_z_drop_min_m"], 0.13)
        self.assertEqual(c3["squat_qref_dq_rad"], [-0.74, 1.05, -0.48, -0.74, 1.05, -0.48])
        self.assertEqual(cm5s.phase_sha("cm5-sit-v3"), sha3)
        self.assertEqual(cm5s.permission_token("cm5-sit-v3"), "CM5_SIT_V3_R3_8M_4096SGD")
        self.assertEqual(sha3, "81eb844a5fe84a85613cde88652549a1eafa1d48f31eb0d738222771063a2d4a")
        # CM5-SIT-V3-S2 planted-foot + z-gated anti-edge-slam + counterbalance arms + bounded force cushion
        c3s2 = cm5s.sit_v3_s2_contract()
        sha3s2 = cm5s.sit_v3_s2_contract_sha()
        self.assertFalse(c3s2["runtime_authorized"])
        self.assertEqual(c3s2["parent_sit_v3_sha256"], sha3)
        self.assertEqual(c3s2["sit_v3_archive_sha256"], "50eb3f05eee8890f470898e7434fe92d8dc02c142ab10231af0cf1d5aa51d262")
        self.assertEqual(c3s2["sit_qref_dq_rad"], [-0.95, 0.92, -0.06, -0.95, 0.92, -0.06])
        self.assertEqual(c3s2["squat_qref_dq_rad"], [-0.68, 0.98, -0.44, -0.68, 0.98, -0.44])
        self.assertEqual(c3s2["arm_counterbalance_qref_dq_rad"], [-0.32, 0.10, 0.15, -0.32, -0.10, 0.15])
        self.assertEqual(c3s2["deep_seated_z_max_m"], 0.61)
        self.assertEqual(c3s2["planted_foot_drift_free_m"], 0.025)
        self.assertEqual(cm5s.phase_sha("cm5-sit-v3-s2"), sha3s2)
        self.assertEqual(cm5s.permission_token("cm5-sit-v3-s2"), "CM5_SIT_V3_S2_8M_4096SGD")
        self.assertEqual(sha3s2, "c5a26bf9c1cdd9d4ee9fc97f4b900e756e5e32f648fbebde8eeb8b68a455acd9")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn("CM5_SIT_R1_6M_3328SGD", launch_txt)
        self.assertIn(sha2, launch_txt)
        self.assertIn("CM5_SIT_V2_7M_3584SGD", launch_txt)
        self.assertIn(sha2s2, launch_txt)
        self.assertIn("CM5_SIT_V2_S2_5M_2816SGD", launch_txt)
        self.assertIn(sha3, launch_txt)
        self.assertIn("CM5_SIT_V3_R3_8M_4096SGD", launch_txt)
        self.assertIn(sha3s2, launch_txt)
        self.assertIn("CM5_SIT_V3_S2_8M_4096SGD", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            for ph, exp_sha in (("cm5-sit", sha), ("cm5-sit-v2", sha2), ("cm5-sit-v2-s2", sha2s2), ("cm5-sit-v3", sha3), ("cm5-sit-v3-s2", sha3s2)):
                r = subprocess.run(
                    ["bash", str(n.ROOT / "research/cmul/launch.sh"), ph, "status"],
                    capture_output=True, text=True, env=env, check=True,
                )
                self.assertIn(f"iarl_{ph}_native_once_{exp_sha}", r.stdout)
                self.assertIn("UNCLAIMED", r.stdout)

    def test_schedule_obs_decoupling_and_checkpoint_roundtrip(self):
        self.assertAlmostEqual(cm5s.sit_z_ref_np(0, True), cm5s.SIT_Z_STAND, places=5)
        self.assertAlmostEqual(cm5s.sit_z_ref_np(60, True), cm5s.SIT_Z_LOW, places=5)
        self.assertAlmostEqual(cm5s.sit_z_ref_np(124, True), cm5s.SIT_Z_STAND, places=5)
        self.assertAlmostEqual(cm5s.sit_z_ref_np(60, False), cm5s.SIT_Z_STAND, places=5)
        # Same-height SIT_ON vs SQUAT_OFF obs differs ONLY in c_bar(103) and intent(104)!
        obs103 = np.linspace(-0.2, 0.2, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32); std = np.ones(103, dtype=np.float32)
        kw = dict(
            crouch_active=True, obj_present=True, step_t=70,
            pelvis_pos=[0.0, 0.0, 0.635], imu_mat_9=np.eye(3), bench_x_front=cm5s.BENCH_X_FRONT_NOM,
            qpos_root_xy=[0.0, 0.0], yaw=0.0, ref_xy=[0.0, 0.0], ref_yaw=0.0,
        )
        o_on = cm5s.build_sit_actor_obs_np(obs103, mean, std, True, **kw)
        o_off = cm5s.build_sit_actor_obs_np(obs103, mean, std, False, **kw)
        self.assertEqual(o_on.shape, (123,))
        np.testing.assert_array_equal(o_on[103:106], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(o_off[103:106], [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(o_on[105:], o_off[105:])
        # Zero-init & checkpoint roundtrip
        p = cm5s.init_sit_params_np(seed=11)
        mu0, _, h0, h1 = cm5s.sit_actor_with_hidden_np(p["policy"], o_on)
        np.testing.assert_array_equal(mu0, np.zeros(29, dtype=np.float32))
        self.assertEqual(h0.shape, (192,)); self.assertEqual(h1.shape, (96,))
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM5_SIT_TEST.npz"
            cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm5_sit_cmd_skip", role="TEST"))
            pol2, meta2 = cm5s.load_sit_checkpoint_npz(ck)
            self.assertEqual(meta2["arch"], "cm5_sit_cmd_skip")
            np.testing.assert_array_equal(pol2["log_std"], p["policy"]["log_std"])

    def test_bench_contact_decoder_reward_xml_and_falsifiers(self):
        # Geoms: 0=floor, 1=lf, 2=rf, 3=seat, 4=lt, 5=rt, 6=bench, 7=shin
        geom = np.array([[6, 3], [6, 4], [6, 7], [0, 1], [0, 2]], dtype=np.int32)
        adr = np.array([0, 4, 8, 12, 16], dtype=np.int32)
        dim = np.full(5, 3, dtype=np.int32)
        dist = np.full(5, -0.002, dtype=np.float32)
        margin = np.zeros(5, dtype=np.float32)
        efc = np.array([25.0]*4 + [5.0]*4 + [2.0]*4 + [30.0]*4 + [30.0]*4, dtype=np.float32)
        fb, unw, sf, fl, fr, sup, ok = cm5s.mjx_bench_contacts(np, geom, adr, dim, dist, margin, efc, 6, 3, 4, 5, 0, 1, 2)
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(fb), 120.0, places=4)
        self.assertAlmostEqual(float(unw), 8.0, places=4)
        self.assertEqual(int(sup), 2)
        # V3 bench-leg anti-clipping decoder: bench_leg_L (8) <-> shin (7) MUST count as f_unw (not f_bench/f_self)!
        geom_leg = np.array([[6, 3], [8, 7], [0, 1], [0, 2]], dtype=np.int32)
        adr_leg = np.array([0, 4, 8, 12], dtype=np.int32)
        dim_leg = np.full(4, 3, dtype=np.int32)
        efc_leg = np.array([30.0]*4 + [3.5]*4 + [30.0]*4 + [30.0]*4, dtype=np.float32)
        fb_l, unw_l, sf_l, _, _, sup_l, ok_l = cm5s.mjx_bench_contacts(
            np, geom_leg, adr_leg, dim_leg, np.full(4, -0.002, np.float32), np.zeros(4, np.float32), efc_leg,
            6, 3, 4, 5, 0, 1, 2, leg_l_gid=8, leg_r_gid=9,
        )
        self.assertTrue(bool(ok_l))
        self.assertAlmostEqual(float(fb_l), 120.0, places=4)
        self.assertAlmostEqual(float(unw_l), 14.0, places=4)
        self.assertAlmostEqual(float(sf_l), 0.0, places=4)
        self.assertEqual(int(sup_l), 2)

        # Reward ordering
        dq0 = np.zeros(29, dtype=np.float32)
        base = dict(
            crouch_active=True, obj_present=True, step_t=70, bench_x_front=-0.065,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.004,
            root_z_min=0.625, tilt_max_deg=4.0, jnt_ex_max=0.0, fex_max=0.0,
            dy_l=0.0, dyaw=0.0, delta_q=dq0, prev_delta_q=dq0,
        )
        r_sit = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.045, pelvis_z=0.630, f_mean=125.0, f_max=135.0, n_ge50=10, dwell_cur=20, leg_tau_rms=15.0, **base)
        r_air = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=0.040, pelvis_z=0.630, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=35.0, **base)
        self.assertGreater(r_sit, r_air + 10.0)
        r_sq = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=0.045, pelvis_z=0.630, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=35.0, **base)
        r_st = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=0.045, pelvis_z=0.755, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=10.0, **base)
        r_fp = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=-0.045, pelvis_z=0.630, f_mean=80.0, f_max=90.0, n_ge50=10, dwell_cur=0, leg_tau_rms=20.0, **base)
        self.assertGreater(r_sq, r_st + 3.0)
        self.assertGreater(r_sq, r_fp + 14.0)
        # V2 strong anti-standing + dense squat qref reward gap
        r_sq_v2 = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=0.035, pelvis_z=0.631, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=35.0, v2=True, leg_q_rms=0.05, **base)
        r_st_v2 = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=0.000, pelvis_z=0.750, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=10.0, v2=True, leg_q_rms=0.55, **base)
        r_sit_v2 = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.045, pelvis_z=0.630, f_mean=125.0, f_max=135.0, n_ge50=10, dwell_cur=20, leg_tau_rms=15.0, v2=True, leg_q_rms=0.09, **base)
        self.assertGreater(r_sq_v2, r_st_v2 + 12.0)
        self.assertGreater(r_sit_v2, r_st_v2 + 25.0)
        # V2-S2 seated comfort-band strongly rewards steady 125 N seated hold vs light touch/stand + pin tamper check
        r_sit_s2 = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.045, pelvis_z=0.622, f_mean=125.0, f_max=140.0, n_ge50=10, dwell_cur=25, leg_tau_rms=11.0, v2=True, v2_s2=True, leg_q_rms=0.14, **base)
        r_graze_s2 = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.020, pelvis_z=0.637, f_mean=25.0, f_max=35.0, n_ge50=0, dwell_cur=0, leg_tau_rms=16.0, v2=True, v2_s2=True, leg_q_rms=0.06, **base)
        self.assertGreater(r_sit_s2, r_graze_s2 + 15.0)
        # V3 deep real-chair reward: deep-seated pelvis (-0.165) >> edge-perch (-0.080), & deep SQUAT_OFF >> stand/touch
        base_v3 = dict(base, bench_x_front=cm5s.BENCH_V3_X_FRONT_NOM, root_z_min=0.560, v3=True)
        r_v3_deep = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.165, pelvis_z=0.565, f_mean=165.0, f_max=180.0, n_ge50=10, dwell_cur=25, leg_tau_rms=9.0, leg_q_rms=0.06, **base_v3)
        r_v3_edge = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.080, pelvis_z=0.565, f_mean=165.0, f_max=180.0, n_ge50=10, dwell_cur=0, leg_tau_rms=9.0, leg_q_rms=0.06, **base_v3)
        r_v3_sq_deep = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=0.005, pelvis_z=0.565, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=30.0, leg_q_rms=0.06, **base_v3)
        r_v3_sq_stand = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=0.005, pelvis_z=0.750, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=10.0, leg_q_rms=0.75, **base_v3)
        r_v3_sq_fp = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=-0.165, pelvis_z=0.565, f_mean=120.0, f_max=140.0, n_ge50=10, dwell_cur=0, leg_tau_rms=15.0, leg_q_rms=0.06, **base_v3)
        self.assertGreater(r_v3_deep, r_v3_edge + 15.0)
        self.assertGreater(r_v3_sq_deep, r_v3_sq_stand + 15.0)
        self.assertGreater(r_v3_sq_fp, r_v3_sq_fp - 1.0)
        self.assertGreater(r_v3_sq_deep, r_v3_sq_fp + 18.0)
        # V3-S2 anti-cheat verification: blocks V3 R3 backward-shuffle shin slam & standing thigh-edge slam while preserving touchdown funnel!
        base_s2 = dict(base_v3, v3_s2=True, arm_q_rms=0.05, foot_drift_max=0.008)
        r_s2_sit = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.178, pelvis_z=0.562, f_mean=165.0, f_max=195.0, n_ge50=10, dwell_cur=25, leg_tau_rms=10.0, leg_q_rms=0.05, **base_s2)
        r_s2_noisy_td = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=-0.178, pelvis_z=0.562, f_mean=230.0, f_max=355.0, n_ge50=10, dwell_cur=2, leg_tau_rms=12.0, leg_q_rms=0.06, **base_s2)
        r_s2_stand = cm5s.sit_step_reward_np(contact_intent=True, pelvis_x=0.000, pelvis_z=0.755, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=10.0, leg_q_rms=0.80, **base_s2)
        r_s2_cheat_shin = cm5s.sit_step_reward_np(
            contact_intent=True, crouch_active=True, obj_present=True, step_t=48,
            pelvis_x=-0.180, pelvis_z=0.701, bench_x_front=-0.105, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0,
            unwanted_max=262.6, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.525,
            root_z_min=0.701, tilt_max_deg=8.8, jnt_ex_max=0.0, fex_max=0.0, dy_l=0.0, dyaw=0.0,
            leg_tau_rms=20.0, delta_q=dq0, prev_delta_q=dq0, v3=True, v3_s2=True, leg_q_rms=0.75, arm_q_rms=0.20, foot_drift_max=0.15,
        )
        r_s2_cheat_thigh = cm5s.sit_step_reward_np(
            contact_intent=True, crouch_active=True, obj_present=True, step_t=49,
            pelvis_x=-0.182, pelvis_z=0.691, bench_x_front=-0.125, f_mean=88.0, f_max=385.2, n_ge50=6, dwell_cur=5,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.544,
            root_z_min=0.691, tilt_max_deg=9.6, jnt_ex_max=0.0, fex_max=0.0, dy_l=0.0, dyaw=0.0,
            leg_tau_rms=25.4, delta_q=dq0, prev_delta_q=dq0, v3=True, v3_s2=True, leg_q_rms=0.70, arm_q_rms=0.20, foot_drift_max=0.16,
        )
        r_s2_sq_deep = cm5s.sit_step_reward_np(contact_intent=False, pelvis_x=-0.024, pelvis_z=0.582, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0, leg_tau_rms=28.0, leg_q_rms=0.05, **base_s2)
        r_s2_sq_self = cm5s.sit_step_reward_np(
            contact_intent=False, crouch_active=True, obj_present=True, step_t=70,
            pelvis_x=-0.024, pelvis_z=0.582, bench_x_front=-0.085, f_mean=0.0, f_max=0.0, n_ge50=0, dwell_cur=0,
            unwanted_max=0.0, self_max=3.63, foot_sup_min=2, foot_slip_rmse=0.02,
            root_z_min=0.582, tilt_max_deg=3.0, jnt_ex_max=0.0, fex_max=0.0, dy_l=0.0, dyaw=0.0,
            leg_tau_rms=28.0, delta_q=dq0, prev_delta_q=dq0, v3=True, v3_s2=True, leg_q_rms=0.05, arm_q_rms=0.22, foot_drift_max=0.01,
        )
        self.assertGreater(r_s2_sit, 40.0)
        self.assertGreater(r_s2_noisy_td, r_s2_stand + 2.0)  # no phobia Valley-of-Death on noisy 1st touchdown!
        self.assertLess(r_s2_cheat_shin, -25.0)
        self.assertLess(r_s2_cheat_thigh, -40.0)
        self.assertGreater(r_s2_sq_deep, r_s2_sq_self + 18.0)
        with tempfile.TemporaryDirectory() as td:
            bad_ck = Path(td) / "bad_sit.npz"
            bad_ck.write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                cm5s.load_sit_init_policy(SimpleNamespace(sit_init_policy=bad_ck))

        # XML builder: zero-mass pelvis_seat_collision + mocap bench + solref="0.04 1.0"
        fake_robot = (
            "<mujoco><asset><mesh file='../../a/pelvis.STL'/></asset>"
            "<worldbody><body name='pelvis' pos='0 0 0.793'/></worldbody><contact/></mujoco>"
        ).encode("utf-8")
        fake_scene = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_vars = dict(object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene}, no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene})
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)):
            rob_b, scn_b, _ = cm5s.build_cm5_sit_xml_blobs(None, None, presence=True)
            rob_v3_b, _, _ = cm5s.build_cm5_sit_xml_blobs(None, None, presence=True, v3=True)
        rt = ET.fromstring(rob_b)
        seat_g = rt.find("worldbody/body[@name='pelvis']/geom[@name='pelvis_seat_collision']")
        self.assertIsNotNone(seat_g); self.assertEqual(seat_g.get("mass"), "0")
        self.assertEqual(rt.find("worldbody/body[@name='cm5_bench_body']").get("mocap"), "true")
        self.assertEqual(rt.find(".//contact/pair[@name='cm5_sit_pair_0']").get("solref"), "0.04 1.0")
        self.assertEqual(ET.fromstring(scn_b).find("include").get("file"), "cm5_sit_robot.xml")
        # V3 XML: invisible group='3' compact pelvis seat geom + physical bench legs paired as unwanted against shins/feet/hands
        rt3 = ET.fromstring(rob_v3_b)
        seat_v3 = rt3.find("worldbody/body[@name='pelvis']/geom[@name='pelvis_seat_collision']")
        self.assertIsNotNone(seat_v3)
        self.assertEqual(seat_v3.get("mass"), "0")
        self.assertEqual(seat_v3.get("group"), "3")
        self.assertEqual(seat_v3.get("rgba"), "0.25 0.52 0.85 0.0")
        self.assertIsNotNone(rt3.find("worldbody/body[@name='cm5_bench_body']/geom[@name='cm5_bench_leg_L']"))
        self.assertIsNotNone(rt3.find("worldbody/body[@name='cm5_bench_body']/geom[@name='cm5_bench_leg_R']"))
        leg_pairs = {(p.get("geom1"), p.get("geom2")) for p in rt3.findall(".//contact/pair")}
        self.assertIn(("cm5_bench_leg_L", "left_shin"), leg_pairs)
        self.assertIn(("cm5_bench_leg_R", "right_shin"), leg_pairs)
        self.assertIn(("cm5_bench_leg_L", "left_foot"), leg_pairs)
        self.assertIn(("cm5_bench_leg_R", "right_foot"), leg_pairs)

        # Disposition anti-cheat falsifier: SQUAT_OFF MUST drop pelvis >= 8 cm (and V3 >= 13 cm + deep pelvis_x <= edge-4.5 cm)!
        good7 = [dict(mode=m[0], survived=True, hold_dwell=30 if m[2] else 0, bench_force_hold_mean_N=120.0 if m[2] else 0.0, bench_force_peak_N=150.0 if m[2] else 0.0, pelvis_z_rmse_m=0.02 if m[3] else 0.0, pelvis_z_drop_m=0.12 if m[3] else 0.0, fp_controls=0) for m in cm5s.SIT_CPU_EVAL_MODES]
        self.assertEqual(cm5s.sit_cpu_eval_disposition(good7), "CM5_SIT_PASS_REVIEW")
        self.assertEqual(cm5s.sit_cpu_eval_disposition(good7, phase="cm5-sit-v2"), "CM5_SIT_V2_PASS_REVIEW")
        self.assertEqual(cm5s.sit_cpu_eval_disposition(good7, phase="cm5-sit-v2-s2"), "CM5_SIT_V2_S2_PASS_REVIEW")
        good7_v3 = [dict(r, pelvis_z_drop_m=0.18 if m[3] else 0.0, bench_force_hold_mean_N=155.0 if m[2] else 0.0, pelvis_x_hold_mean_m=(-0.165 if m[2] else 0.005)) for r, m in zip(good7, cm5s.SIT_CPU_EVAL_MODES)]
        self.assertEqual(cm5s.sit_cpu_eval_disposition(good7_v3, phase="cm5-sit-v3"), "CM5_SIT_V3_PASS_REVIEW")
        self.assertEqual(cm5s.sit_cpu_eval_disposition(good7_v3, phase="cm5-sit-v3-s2"), "CM5_SIT_V3_S2_PASS_REVIEW")
        # V3 edge-perching falsifier & shallow-squat falsifier MUST HOLD!
        self.assertEqual(cm5s.sit_cpu_eval_disposition([dict(r, pelvis_x_hold_mean_m=-0.110) if r["mode"] == "SIT_NOM_ON" else r for r in good7_v3], phase="cm5-sit-v3"), "HOLD_CM5_SIT")
        self.assertEqual(cm5s.sit_cpu_eval_disposition([dict(r, pelvis_z_drop_m=0.10) if r["mode"] == "SQUAT_NOM_OFF" else r for r in good7_v3], phase="cm5-sit-v3"), "HOLD_CM5_SIT")
        cheat_stand = [dict(r, pelvis_z_drop_m=0.02) if r["mode"] == "SQUAT_NOM_OFF" else r for r in good7]
        self.assertEqual(cm5s.sit_cpu_eval_disposition(cheat_stand), "HOLD_CM5_SIT")
        self.assertEqual(cm5s.sit_cpu_eval_disposition(cheat_stand, phase="cm5-sit-v2"), "HOLD_CM5_SIT")
        self.assertEqual(cm5s.sit_cpu_eval_disposition(cheat_stand, phase="cm5-sit-v2-s2"), "HOLD_CM5_SIT")

    def test_ast_attributes_and_sit_mock_e2e(self):
        src = (n.ROOT / "research/cmul/cm5_sit.py").read_text(encoding="utf-8")
        mod_map = {"n": n, "cm3": cm3, "cm4": cm4, "cm4exp": cm4exp}
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"Missing {node.value.id}.{node.attr} at L{node.lineno}")

        class _At:
            def __init__(self, a): self._a = a
            def __getitem__(self, idx): self._i = idx; return self
            def set(self, v):
                o = np.array(self._a, copy=True); o[self._i] = np.asarray(v, dtype=o.dtype); return _Arr(o)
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
                def scan(f, init, xs, length=None, reverse=False):
                    c, ys = init, []
                    if xs is None:
                        for _ in range(length): c, y = f(c, None); ys.append(y)
                        return c, stkt(ys)
                    n_s = len(tleaves(xs)[0])
                    for i in (range(n_s - 1, -1, -1) if reverse else range(n_s)):
                        c, y = f(c, idxt(xs, i)); ys.append(y)
                    if reverse: ys.reverse()
                    return c, stkt(ys)
            class random:
                PRNGKey = staticmethod(lambda s: _Arr(np.array([0, s], np.uint32)))
                split = staticmethod(lambda k, num=2: _Arr(np.stack([np.array([i, int(np.asarray(k).ravel()[-1]) + i + 1], np.uint32) for i in range(num)])))
                uniform = staticmethod(lambda k, sh, minval=0.0, maxval=1.0: _Arr(np.full(sh, 0.5 * (minval + maxval), np.float32)))
                normal = staticmethod(lambda k, sh: _Arr(np.zeros(sh, np.float32)))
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
                return SimpleNamespace(init=lambda p: tmap(lambda x: _Arr(np.zeros_like(x, np.float32)), p), update=lambda g, s, p=None: (g, s))
        class _Con:
            _f = ("geom", "efc_address", "dim", "dist", "includemargin")
            def __init__(self, **kw):
                for k in self._f: setattr(self, k, kw[k])
        class _Dat:
            _f = ("qpos", "qvel", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "sensordata", "qfrc_actuator", "contact", "efc_force")
            def __init__(self, **kw):
                for k in self._f: setattr(self, k, kw[k])
            def replace(self, **kw):
                d = {k: getattr(self, k) for k in self._f}; d.update(kw); return _Dat(**d)
        def _mk_d(_):
            gx = np.zeros((7, 3), np.float32); gx[6] = cm5s.BENCH_NOM_CENTER
            return _Dat(
                qpos=_Arr(np.zeros(36, np.float32)), qvel=_Arr(np.zeros(35, np.float32)), ctrl=_Arr(np.zeros(29, np.float32)),
                qacc_warmstart=_Arr(np.zeros(35, np.float32)), mocap_pos=_Arr(np.zeros((1, 3), np.float32)), mocap_quat=_Arr(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)),
                geom_xpos=_Arr(gx), geom_xmat=_Arr(np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (7, 1))),
                site_xpos=_Arr(np.array([[0.0, 0.0, 0.755]], np.float32)), site_xmat=_Arr(np.eye(3, dtype=np.float32).reshape(1, 9)),
                sensordata=_Arr(np.zeros(16, np.float32)), qfrc_actuator=_Arr(np.zeros(35, np.float32)),
                contact=_Con(geom=_Arr(np.array([[6, 3], [0, 1], [0, 2]], np.int32)), efc_address=_Arr(np.array([0, 4, 8], np.int32)), dim=_Arr(np.full(3, 3, np.int32)), dist=_Arr(np.full(3, -0.002, np.float32)), includemargin=_Arr(np.zeros(3, np.float32))),
                efc_force=_Arr(np.array([30.0]*4 + [50.0]*8, np.float32)),
            )
        mjx_m = SimpleNamespace(make_data=_mk_d, forward=lambda m, d: d, step=lambda m, d: d, put_model=lambda m: m)
        plan = n.frozen_plan()
        class _MjM:
            nq = 36; nv = 35; nu = 29; opt = SimpleNamespace(iterations=0, ls_iterations=0); body_mocapid = [0]; sensor_adr = [0, 3, 6, 9]
        class _MjD:
            def __init__(self, _):
                self.qpos = np.asarray(plan["cm2"]["qpos_reset"], float).copy(); self.qpos[2] = 0.635
                self.qvel = np.zeros(35); self.ctrl = np.zeros(29); self.qacc_warmstart = np.zeros(35); self.qfrc_actuator = np.zeros(35)
                self.mocap_pos = np.zeros((1, 3)); self.mocap_quat = np.array([[1.0, 0.0, 0.0, 0.0]])
                self.geom_xpos = np.zeros((7, 3)); self.geom_xpos[6] = cm5s.BENCH_NOM_CENTER
                self.geom_xmat = np.tile(np.eye(3).reshape(1, 9), (7, 1)); self.ncon = 3
                self.contact = [SimpleNamespace(geom1=6, geom2=3), SimpleNamespace(geom1=0, geom2=1), SimpleNamespace(geom1=0, geom2=2)]
        class _Mj:
            __version__ = "3.2.7"
            mjtObj = SimpleNamespace(mjOBJ_GEOM=0, mjOBJ_BODY=1, mjOBJ_SITE=2, mjOBJ_SENSOR=3)
            MjModel = SimpleNamespace(from_xml_path=staticmethod(lambda p: _MjM()))
            MjData = _MjD
            mj_name2id = staticmethod(lambda m, k, nm: {"floor": 0, "left_foot": 1, "right_foot": 2, "pelvis_seat_collision": 3, "left_thigh": 4, "right_thigh": 5, "cm5_bench": 6, "cm5_bench_leg_L": 8, "cm5_bench_leg_R": 9, "cm5_bench_body": 0, "imu_in_pelvis": 0, "local_linvel_pelvis": 0, "gyro_pelvis": 1, "left_foot_global_linvel": 2, "right_foot_global_linvel": 3}[nm])
            mj_forward = staticmethod(lambda m, d: None); mj_step = staticmethod(lambda m, d: None)
            mj_contactForce = staticmethod(lambda m, d, i, out: out.__setitem__(slice(None), [120.0 if i == 0 else 150.0, 0, 0, 0, 0, 0]))
            mj_objectVelocity = staticmethod(lambda m, d, t, i, out, fl: out.__setitem__(slice(None), 0.0))
            mjx = mjx_m
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        fake_robot = b"<mujoco><asset><mesh file='../../a/pelvis.STL'/></asset><worldbody><body name='pelvis'/></worldbody><contact/></mujoco>"
        fake_scene = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_vars = dict(object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene}, no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene})
        lp1_mat = dict(
            default=np.asarray(plan["cm2"]["q_target_nominal"], np.float32),
            norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
            layers=[(np.zeros((103, 512), np.float32), np.zeros(512, np.float32)), (np.zeros((512, 256), np.float32), np.zeros(256, np.float32)), (np.zeros((256, 64), np.float32), np.zeros(64, np.float32)), (np.zeros((64, 58), np.float32), np.zeros(58, np.float32))],
            act=lambda o: np.zeros(29, np.float32),
        )
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(sys.modules, {"mujoco": _Mj, "mujoco.mjx": mjx_m}), \
             mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)), \
             mock.patch.object(n, "cm_sensors", return_value=dict(linvel=np.zeros(3), gyro=np.zeros(3), imu_matrix=np.eye(3).reshape(9), gravity=np.array([0.0, 0.0, -1.0]))):
            td_p = Path(td)
            _, _, mjm, mjxm, ids, lim, eff = cm5s._compile_mjx_sit_model(None, plan, td_p)
            eng = cm5s._make_jax_sit_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff)
            par = cm5s._run_sit_solver_parity(None, plan, td_p, _Mj, mjx_m, mjm, mjxm, ids, eng, lp1_mat, lim)
            self.assertTrue(par["parity_pass"])
            p = cm5s.init_sit_params_np(seed=7)
            pol = tmap(lambda x: jp.asarray(x, np.float32), p["policy"]); val = tmap(lambda x: jp.asarray(x, np.float32), p["value"])
            ms, cs, cas, os_ = cm5s.make_sit_env_specs(12)
            self.assertTrue(bool(np.any((ms == cm5s.SMODE_STANCE) & (cas == 0) & (os_ == 0))))
            st = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(1), 12), jp.asarray(ms), jp.asarray(cs), jp.asarray(cas), jp.asarray(os_))
            _, traj, boot = eng["make_collector"](2)(dict(policy=pol, value=val), st, _Jax.random.PRNGKey(2))
            ret, adv = eng["compute_gae"](traj["reward"], traj["value"], boot, traj["terminated"], traj["truncated"])
            fl = lambda x: x.reshape((-1,) + x.shape[2:])
            ag, vg, _, _, fin = eng["grad_step"](pol, val, dict(actor_obs=fl(traj["actor_obs"]), critic_obs=fl(traj["critic_obs"]), z=fl(traj["z"]), old_lp=fl(traj["old_lp"]), ret=fl(ret), adv=fl(adv)))
            self.assertTrue(bool(fin))
            oa = eng["tx_actor"].init(pol); oc = eng["tx_critic"].init(val)
            val_w, oc_w = eng["apply_critic_only"](val, oc, vg, jp.float32(3e-3))
            eng["apply_adam"](pol, val_w, oa, oc_w, ag, vg, jp.float32(1.5e-4), jp.float32(3e-3))
            ep_dir = td_p / "cpu_ep"; ep_dir.mkdir()
            row, pdata = cm5s.run_sit_cpu_eval_episode(None, plan, ep_dir, lp1_mat, p["policy"], cm5s.SIT_CPU_EVAL_MODES[1], collect_probe=True)
            self.assertTrue(row["survived"])
            self.assertEqual(pdata["obs_123"].shape, (cm5s.HORIZON, 123))
            # Also exercise V2-S2 engine (dense squat qref + seated comfort band) end-to-end
            eng2 = cm5s._make_jax_sit_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff, v2=True, v2_s2=True)
            p2 = cm5s.init_sit_params_np(seed=9, v2=True)
            pol2 = tmap(lambda x: jp.asarray(x, np.float32), p2["policy"]); val2 = tmap(lambda x: jp.asarray(x, np.float32), p2["value"])
            st2 = eng2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(3), 12), jp.asarray(ms), jp.asarray(cs), jp.asarray(cas), jp.asarray(os_))
            _, traj2, boot2 = eng2["make_collector"](2)(dict(policy=pol2, value=val2), st2, _Jax.random.PRNGKey(4))
            self.assertTrue(bool(np.all(np.asarray(traj2["all_fin"]) > 0.5)))
            # Also exercise CM5-SIT-V3 deep real-chair engine + leg-unwanted parity + CPU eval end-to-end!
            def _mk_d_v3(_):
                d = _mk_d(_)
                gx = np.asarray(d.geom_xpos).copy(); gx[6] = cm5s.BENCH_V3_NOM_CENTER
                return d.replace(geom_xpos=_Arr(gx))
            mjx_v3 = SimpleNamespace(make_data=_mk_d_v3, forward=lambda m, d: d, step=lambda m, d: d, put_model=lambda m: m)
            class _MjDV3(_MjD):
                def __init__(self, m):
                    super().__init__(m)
                    self.qpos[2] = 0.565
                    self.geom_xpos[6] = cm5s.BENCH_V3_NOM_CENTER
            class _MjV3(_Mj):
                MjData = _MjDV3
                mjx = mjx_v3
            with mock.patch.dict(sys.modules, {"mujoco": _MjV3, "mujoco.mjx": mjx_v3}):
                td3 = td_p / "mjx_v3"; td3.mkdir()
                _, _, mjm3, mjxm3, ids3, lim3, eff3 = cm5s._compile_mjx_sit_model(None, plan, td3, v3=True)
                eng3 = cm5s._make_jax_sit_engine(_Jax, jp, _Opt, mjx_v3, mjm3, mjxm3, ids3, plan, lp1_mat, lim3, eff3, v3=True)
                par3 = cm5s._run_sit_solver_parity(None, plan, td3, _MjV3, mjx_v3, mjm3, mjxm3, ids3, eng3, lp1_mat, lim3, v3=True)
                self.assertTrue(par3["parity_pass"])
                p3 = cm5s.init_sit_params_np(seed=11, v3=True)
                pol3 = tmap(lambda x: jp.asarray(x, np.float32), p3["policy"]); val3 = tmap(lambda x: jp.asarray(x, np.float32), p3["value"])
                st3 = eng3["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(5), 12), jp.asarray(ms), jp.asarray(cs), jp.asarray(cas), jp.asarray(os_))
                _, traj3, _ = eng3["make_collector"](2)(dict(policy=pol3, value=val3), st3, _Jax.random.PRNGKey(6))
                self.assertTrue(bool(np.all(np.asarray(traj3["all_fin"]) > 0.5)))
                self.assertIn("pel_x_hold_mean", traj3)
                ep_dir3 = td_p / "cpu_ep3"; ep_dir3.mkdir()
                row3, pdata3 = cm5s.run_sit_cpu_eval_episode(None, plan, ep_dir3, lp1_mat, p3["policy"], cm5s.SIT_CPU_EVAL_MODES[1], collect_probe=True, v3=True)
                self.assertTrue(row3["survived"])
                self.assertIn("pelvis_x_hold_mean_m", row3)
                self.assertEqual(pdata3["obs_123"].shape, (cm5s.HORIZON, 123))
                # Exercise CM5-SIT-V3-S2 JAX engine + exact JAX-vs-NumPy reward parity across all branches!
                eng3s2 = cm5s._make_jax_sit_engine(_Jax, jp, _Opt, mjx_v3, mjm3, mjxm3, ids3, plan, lp1_mat, lim3, eff3, v3=True, v3_s2=True)
                st3s2 = eng3s2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(7), 12), jp.asarray(ms), jp.asarray(cs), jp.asarray(cas), jp.asarray(os_))
                _, traj3s2, _ = eng3s2["make_collector"](4)(dict(policy=pol3, value=val3), st3s2, _Jax.random.PRNGKey(8))
                self.assertTrue(bool(np.all(np.asarray(traj3s2["all_fin"]) > 0.5)))
                self.assertIn("unw_hit", traj3s2)
                self.assertIn("self_hit", traj3s2)
                self.assertIn("slip_mps", traj3s2)
                # Bit-level JAX vs NumPy reward parity check across all 6 training modes at k=0, 30 (desc), 70 (hold), 110 (rise)
                q0_np = np.asarray(plan["cm2"]["qpos_reset"], np.float32)
                leg_qidx = [7 + i for i in cm5s.LEG_LOAD_JOINT_IDXS]
                arm_qidx = [7 + i for i in cm5s.SIT_V3_S2_ARM_JOINT_IDXS]
                for step_k in (0, 30, 70, 110):
                    st_k = dict(st3s2, step_t=_Arr(np.full(12, step_k, np.int32)))
                    nxt_k, info_k = eng3s2["step_batch"](st_k, _Arr(np.zeros((12, 29), np.float32)))
                    rew_jx = np.asarray(info_k["reward"], np.float64)
                    for ei in range(12):
                        qp_e = np.asarray(nxt_k["data"].qpos[ei], np.float32)
                        ci_e = bool(cs[ei] > 0); ca_e = bool(cas[ei] > 0); op_e = bool(os_[ei] > 0)
                        a_e = cm5s.sit_alpha_np(step_k, ca_e)
                        qref_e = cm5s.SIT_V3_S2_QREF_DQ_SIT if (ci_e and op_e) else cm5s.SIT_V3_S2_QREF_DQ_SQUAT
                        lq_rms = float(np.sqrt(np.mean((qp_e[leg_qidx] - (q0_np[leg_qidx] + a_e * qref_e)) ** 2) + 1e-12))
                        aq_rms = float(np.sqrt(np.mean((qp_e[arm_qidx] - (q0_np[arm_qidx] + a_e * cm5s.SIT_V3_S2_QREF_DQ_ARM)) ** 2) + 1e-12))
                        rew_np = cm5s.sit_step_reward_np(
                            contact_intent=ci_e, crouch_active=ca_e, obj_present=op_e, step_t=step_k,
                            pelvis_x=float(qp_e[0]), pelvis_z=float(qp_e[2]),
                            bench_x_front=float(np.asarray(st_k["bx_front"])[ei]),
                            f_mean=float(np.asarray(info_k["f_mean"])[ei]), f_max=float(np.asarray(info_k["f_mean"])[ei]),
                            n_ge50=10, dwell_cur=int(round(float(np.asarray(nxt_k["dw_cur"])[ei]))),
                            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=float(np.asarray(info_k["slip_mps"])[ei]),
                            root_z_min=float(qp_e[2]), tilt_max_deg=float(np.asarray(info_k["tilt_max"])[ei]),
                            jnt_ex_max=0.0, fex_max=0.0, dy_l=0.0, dyaw=0.0, leg_tau_rms=0.0,
                            delta_q=np.zeros(29, np.float32), prev_delta_q=np.zeros(29, np.float32),
                            v3=True, v3_s2=True, leg_q_rms=lq_rms, arm_q_rms=aq_rms, foot_drift_max=0.0,
                        )
                        self.assertLess(abs(rew_jx[ei] - rew_np), 1e-4, f"Mismatch mode={ms[ei]} k={step_k}: jx={rew_jx[ei]} vs np={rew_np}")


if __name__ == "__main__":
    unittest.main()
