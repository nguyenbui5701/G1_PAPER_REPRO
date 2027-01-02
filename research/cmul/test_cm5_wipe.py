"""Pure-CPU unit tests for CM5-A Wipe Whiteboard (Table 1 Row 1)."""
from __future__ import annotations

import ast
import math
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
        self.assertEqual(cm5w.permission_token("cm5-wipe"), "CM5_WIPE_R5_6M_3072SGD")
        self.assertEqual(c["critic_warmup_rollouts"], 1)
        self.assertEqual(c["lr_actor_init"], 3.0e-4)
        self.assertEqual(c["hard_kl"], 0.35)
        self.assertIn("WIPE_STANCE", c["modes"])
        # Historical CM4/CM3/CM5-WIPE-R5 contracts untouched
        self.assertEqual(sha, "a3089de8ab88b818410343a390e04e9babe97be6400fde9bb349eb9409cfc0ae")
        self.assertEqual(cm4.s3_contract_sha(), "aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389")
        # CM5-WIPE-S2 warm-start contract & launcher
        c2 = cm5w.wipe_s2_contract()
        sha2 = cm5w.wipe_s2_contract_sha()
        self.assertFalse(c2["runtime_authorized"])
        self.assertEqual(c2["parent_wipe_r5_sha256"], sha)
        self.assertEqual(c2["init_policy_pin"]["sha256"], "35020293f829a6717e2a1a473995e5a2096597d9e0314a892aa33d558753d0c2")
        self.assertEqual(c2["critic_warmup_rollouts"], 3)
        self.assertEqual(c2["training_transitions_cap"], 5_767_168)
        self.assertEqual(c2["optimizer_updates_cap"], 2_816)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-s2"), sha2)
        self.assertEqual(cm5w.permission_token("cm5-wipe-s2"), "CM5_WIPE_S2_5M_2816SGD")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn("CM5_WIPE_R5_6M_3072SGD", launch_txt)
        self.assertIn(sha2, launch_txt)
        self.assertIn("CM5_WIPE_S2_5M_2816SGD", launch_txt)
        # CM5-WIPE-V2 compliant eraser + CAND_B geometry contract & launcher
        cv2 = cm5w.wipe_v2_contract()
        shav2 = cm5w.wipe_v2_contract_sha()
        self.assertFalse(cv2["runtime_authorized"])
        self.assertEqual(cv2["parent_wipe_s2_sha256"], sha2)
        self.assertEqual(cv2["board_x_surf_nom_m"], 0.280)
        self.assertEqual(cv2["board_eraser_solref"], "0.05 1.0")
        self.assertEqual(cv2["wipe_window"], [44, 116])
        self.assertEqual(cv2["res_ema_beta"], 0.55)
        self.assertEqual(cv2["training_transitions_cap"], 7_340_032)
        self.assertEqual(cv2["optimizer_updates_cap"], 3_584)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v2"), shav2)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v2"), "CM5_WIPE_V2_7M_3584SGD")
        self.assertEqual(shav2, "00aa7bfa51e67fb4c883474bc6dbada8c339e26cbef5a5645881c0ce023e2d32")
        self.assertIn(shav2, launch_txt)
        self.assertIn("CM5_WIPE_V2_7M_3584SGD", launch_txt)
        # CM5-WIPE-V2-S2 warm-start polish contract & launcher
        cv2s2 = cm5w.wipe_v2_s2_contract()
        shav2s2 = cm5w.wipe_v2_s2_contract_sha()
        self.assertFalse(cv2s2["runtime_authorized"])
        self.assertEqual(cv2s2["parent_wipe_v2_sha256"], shav2)
        self.assertEqual(cv2s2["init_policy_pin"]["sha256"], "06d405b3c0259a321fef472aeeebefef4a029a07c6fc0e802676bfb617dc50ca")
        self.assertEqual(cv2s2["critic_warmup_rollouts"], 3)
        self.assertEqual(cv2s2["training_transitions_cap"], 6_291_456)
        self.assertEqual(cv2s2["optimizer_updates_cap"], 3_072)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v2-s2"), shav2s2)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v2-s2"), "CM5_WIPE_V2_S2_6M_3072SGD")
        self.assertEqual(shav2s2, "05dfeefbfd72cc898f3a8d698878ff62daa21159f456e7335137b230e83da6dd")
        self.assertIn(shav2s2, launch_txt)
        self.assertIn("CM5_WIPE_V2_S2_6M_3072SGD", launch_txt)
        # CM5-WIPE-V2-S3 oval-tracking & continuous-wipe polish contract & launcher
        cv2s3 = cm5w.wipe_v2_s3_contract()
        shav2s3 = cm5w.wipe_v2_s3_contract_sha()
        self.assertFalse(cv2s3["runtime_authorized"])
        self.assertEqual(cv2s3["parent_wipe_v2_s2_sha256"], shav2s2)
        self.assertEqual(cv2s3["init_policy_pin"]["sha256"], "4d218ef7e03ef31111ef664f4e9dc46af14242a0cc410224defa7c8af7c6ad9b")
        self.assertEqual(cv2s3["training_transitions_cap"], 7_340_032)
        self.assertEqual(cv2s3["optimizer_updates_cap"], 3_584)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v2-s3"), shav2s3)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v2-s3"), "CM5_WIPE_V2_S3_7M_3584SGD")
        self.assertEqual(shav2s3, "45c320ec070932211fd2b92e91fbb7cd3506a616f0df9544c222a19e2eeb0aa8")
        self.assertIn(shav2s3, launch_txt)
        self.assertIn("CM5_WIPE_V2_S3_7M_3584SGD", launch_txt)
        # CM5-WIPE-V2-S4 final-closure global smooth force-cap guard contract & launcher
        cv2s4 = cm5w.wipe_v2_s4_contract()
        shav2s4 = cm5w.wipe_v2_s4_contract_sha()
        self.assertFalse(cv2s4["runtime_authorized"])
        self.assertEqual(cv2s4["parent_wipe_v2_s3_sha256"], shav2s3)
        self.assertEqual(cv2s4["init_policy_pin"]["sha256"], "f8598826471b332c34f6c347ecbae12af34538a45a76e259d40e1e55e296efd0")
        self.assertTrue(cv2s4["global_smooth_force_guard"])
        self.assertEqual(cv2s4["training_transitions_cap"], 5_767_168)
        self.assertEqual(cv2s4["optimizer_updates_cap"], 2_816)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v2-s4"), shav2s4)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v2-s4"), "CM5_WIPE_V2_S4_5M_2816SGD")
        self.assertEqual(shav2s4, "c684f043c68532ad50da71743b94bdb45422ec7a6b562ebb8361a9643647b3dd")
        self.assertIn(shav2s4, launch_txt)
        self.assertIn("CM5_WIPE_V2_S4_5M_2816SGD", launch_txt)
        # CM5-WIPE-V2-S5 substep-min-force floor closure contract & launcher
        cv2s5 = cm5w.wipe_v2_s5_contract()
        shav2s5 = cm5w.wipe_v2_s5_contract_sha()
        self.assertFalse(cv2s5["runtime_authorized"])
        self.assertEqual(cv2s5["parent_wipe_v2_s4_sha256"], shav2s4)
        self.assertEqual(cv2s5["init_policy_pin"]["sha256"], "6f3dcf790fe926558def5d21e5b79b275f04c4b31720769b11ff938ab47093a4")
        self.assertTrue(cv2s5["global_smooth_force_guard"])
        self.assertTrue(cv2s5["substep_min_force_floor_reward"])
        self.assertEqual(cv2s5["target_force_N"], 7.5)
        self.assertEqual(cv2s5["training_transitions_cap"], 5_242_880)
        self.assertEqual(cv2s5["optimizer_updates_cap"], 2_560)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v2-s5"), shav2s5)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v2-s5"), "CM5_WIPE_V2_S5_5M_2560SGD")
        self.assertEqual(shav2s5, "5e0bce12ee31c8cd77304704621f67b1d2e15265c8db6f6a629af57c1e95c360")
        self.assertIn(shav2s5, launch_txt)
        self.assertIn("CM5_WIPE_V2_S5_5M_2560SGD", launch_txt)
        # CM5-WIPE-V2-S6 tight force-envelope closure contract & launcher
        cv2s6 = cm5w.wipe_v2_s6_contract()
        shav2s6 = cm5w.wipe_v2_s6_contract_sha()
        self.assertFalse(cv2s6["runtime_authorized"])
        self.assertEqual(cv2s6["parent_wipe_v2_s5_sha256"], shav2s5)
        self.assertEqual(cv2s6["init_policy_pin"]["sha256"], "f7ba1f2366a3e649c76cf4dae64c577b0b035a0850f4b32cd7dc62cfa9ea76df")
        self.assertEqual(cv2s6["tight_force_ceiling_knees_N"], [12.0, 16.0])
        self.assertEqual(cv2s6["target_force_N"], 6.2)
        self.assertEqual(cv2s6["training_transitions_cap"], 4_718_592)
        self.assertEqual(cv2s6["optimizer_updates_cap"], 2_304)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v2-s6"), shav2s6)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v2-s6"), "CM5_WIPE_V2_S6_4M_2304SGD")
        self.assertIn(shav2s6, launch_txt)
        self.assertIn("CM5_WIPE_V2_S6_4M_2304SGD", launch_txt)
        # CM5-WIPE-V3 chest-height wide flat-palm foam eraser + zero hand/limb clipping contract & launcher
        cv3 = cm5w.wipe_v3_contract()
        shav3 = cm5w.wipe_v3_contract_sha()
        self.assertFalse(cv3["runtime_authorized"])
        self.assertEqual(cv3["parent_wipe_v2_s6_sha256"], shav2s6)
        self.assertEqual(cv3["wipe_v2_s6_archive_sha256"], "2977b02c5ac50831be4a47a9499a3dcadfce559a37dded2461f0b8317537be2f")
        self.assertEqual(cv3["board_x_surf_nom_m"], 0.31)
        self.assertEqual(cv3["board_nom_center_m"], [0.325, -0.18, 1.03])
        self.assertEqual(cv3["wipe_oval_yz"], [-0.18, 0.11, 1.03, 0.07])
        self.assertEqual(cv3["off_hover_gap_m"], 0.075)
        self.assertEqual(cv3["wrist_pd_kp_damping"], [16.0, 1.0])
        self.assertTrue(cv3["right_hand_collision_classified_unwanted"])
        self.assertTrue(cv3["flat_palm_orientation_reward"])
        self.assertEqual(cv3["guard"]["wipe_on_palm_align_min"], 0.8)
        self.assertEqual(cv3["guard"]["wipe_off_gap_x_min_m"], 0.05)
        self.assertEqual(cv3["training_transitions_cap"], 8_388_608)
        self.assertEqual(cv3["optimizer_updates_cap"], 4_096)
        self.assertEqual(cv3["qref_r_arm_rad"], [-0.09, -0.11, -0.15, -0.56, -1.4, -0.04, -0.98])
        self.assertEqual(cv3["res_cap_rad"][25], 1.45)
        self.assertEqual(cv3["res_cap_rad"][26], 1.92)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v3"), shav3)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v3"), "CM5_WIPE_V3_R2_8M_4096SGD")
        self.assertEqual(shav3, "9333fa9f30b7494c526be7f760af0f57948d8fbd04ff30701aebb9b5e5a2da21")
        self.assertIn(shav3, launch_txt)
        self.assertIn("CM5_WIPE_V3_R2_8M_4096SGD", launch_txt)
        # CM5-WIPE-V3-S2 warm-started SO(3) flat-palm & contact closure contract & launcher
        cv3s2 = cm5w.wipe_v3_s2_contract()
        shav3s2 = cm5w.wipe_v3_s2_contract_sha()
        self.assertFalse(cv3s2["runtime_authorized"])
        self.assertEqual(cv3s2["parent_wipe_v3_sha256"], shav3)
        self.assertEqual(cv3s2["wipe_v3_archive_sha256"], "aae1351dd202554a8803a40fbd451eef3928d5ff47ae536636650541a40aea6a")
        self.assertEqual(cv3s2["init_policy_pin"]["sha256"], "b5acbbd5e2b0635342edbb56aacc2ef512942e576ff2eba1d7c117fab0ddf6c9")
        self.assertEqual(cv3s2["qref_r_arm_rad"], [-0.02, -0.32, -0.03, -0.62, -1.11, 0.07, -0.99])
        self.assertEqual(cv3s2["wrist_flat_palm_band_rad"], [-0.8, 0.4, -0.45])
        self.assertTrue(cv3s2["smooth_log_tail_yz_reward"])
        self.assertTrue(cv3s2["palm_align_gated_approach_and_contact"])
        self.assertEqual(cv3s2["adaptive_kl_band"], [0.02, 0.038])
        self.assertEqual(cv3s2["training_transitions_cap"], 8_388_608)
        self.assertEqual(cv3s2["optimizer_updates_cap"], 4_096)
        self.assertEqual(cm5w.phase_sha("cm5-wipe-v3-s2"), shav3s2)
        self.assertEqual(cm5w.permission_token("cm5-wipe-v3-s2"), "CM5_WIPE_V3_S2_8M_4096SGD")
        self.assertEqual(shav3s2, "ff0773b00b723e2f27598f2e56364ef3b7ba89390331508f00ca9cd67eb6be3e")
        self.assertIn(shav3s2, launch_txt)
        self.assertIn("CM5_WIPE_V3_S2_8M_4096SGD", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            for ph, exp_sha in (("cm5-wipe", sha), ("cm5-wipe-s2", sha2), ("cm5-wipe-v2", shav2), ("cm5-wipe-v2-s2", shav2s2), ("cm5-wipe-v2-s3", shav2s3), ("cm5-wipe-v2-s4", shav2s4), ("cm5-wipe-v2-s5", shav2s5), ("cm5-wipe-v2-s6", shav2s6), ("cm5-wipe-v3", shav3), ("cm5-wipe-v3-s2", shav3s2)):
                r = subprocess.run(
                    ["bash", str(n.ROOT / "research/cmul/launch.sh"), ph, "status"],
                    capture_output=True, text=True, env=env, check=True,
                )
                self.assertIn(f"iarl_{ph}_native_once_{exp_sha}", r.stdout)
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
            "<mujoco><default><default class='wrist'><position kp='2'/><joint damping='.2'/></default></default>"
            "<asset><mesh file='../../mujoco_menagerie/unitree_g1/assets/pelvis.STL'/></asset>"
            "<worldbody><body name='pelvis' pos='0 0 0.793'><body name='right_wrist_yaw_link'/></body>"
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
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_variants)):
            rob_b, scn_b, comp = cm5w.build_cm5_wipe_xml_blobs(None, None, presence=True)
        self.assertIn("jnt_range", comp)
        self.assertIn("jnt_actfrcrange", comp)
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
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good, phase="cm5-wipe-s2"), "CM5_WIPE_S2_PASS_REVIEW")
        # S2 smooth force regulation & warm-start pin tamper rejection
        dq0 = np.zeros(29, dtype=np.float32)
        b2 = dict(wave_active=True, obj_present=True, step_t=80, unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.004, root_z_min=0.75, tilt_max_deg=2.5, jnt_ex_max=0.0, dx_l=0.0, dy_l=0.0, dyaw=0.0, delta_q=dq0, prev_delta_q=dq0, s2=True)
        r_h = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.005, yz_err=0.03, step_slide_m=0.008, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, **b2)
        r_s = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.03, step_slide_m=0.008, f_mean=6.5, f_max=8.5, n_ge1=10, dwell_cur=20, **b2)
        r_p = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.03, step_slide_m=0.008, f_mean=10.0, f_max=22.0, n_ge1=10, dwell_cur=20, **b2)
        self.assertGreater(r_s, r_p)
        self.assertGreater(r_p, r_h + 10.0)
        with tempfile.TemporaryDirectory() as td:
            bad_ck = Path(td) / "bad.npz"
            bad_ck.write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_ck))
        # V2 XML solref & CAND_B center + all-7-modes survival gate
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_variants)):
            rob_v2, _, _ = cm5w.build_cm5_wipe_xml_blobs(None, None, presence=True, v2=True)
        rv2 = ET.fromstring(rob_v2)
        self.assertEqual(rv2.find(".//contact/pair[@name='cm5_wipe_pair_0']").get("solref"), "0.05 1.0")
        self.assertIn("0.295000 -0.180000 0.800000", rv2.find("worldbody/body[@name='cm5_board_body']").get("pos"))
        good7 = [dict(mode=m[0], survived=True, hold_dwell=35 if m[2] else 0, contact_wipe_dist_m=0.30 if m[2] else 0.0, air_sweep_dist_m=0.30 if m[3] else 0.0, wipe_yz_rmse_m=0.028 if m[3] else 0.0, fp_controls=0, board_force_peak=9.0 if m[2] else 0.0) for m in cm5w.WIPE_CPU_EVAL_MODES]
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7, phase="cm5-wipe-v2"), "CM5_WIPE_V2_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7, phase="cm5-wipe-v2-s2"), "CM5_WIPE_V2_S2_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7, phase="cm5-wipe-v2-s3"), "CM5_WIPE_V2_S3_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7, phase="cm5-wipe-v2-s4"), "CM5_WIPE_V2_S4_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7, phase="cm5-wipe-v2-s5"), "CM5_WIPE_V2_S5_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7, phase="cm5-wipe-v2-s6"), "CM5_WIPE_V2_S6_PASS_REVIEW")
        bad_near_off = [dict(r, survived=False) if r["mode"] == "WIPE_NEAR_OFF" else r for r in good7]
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(bad_near_off, phase="cm5-wipe-v2"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(bad_near_off, phase="cm5-wipe-v2-s2"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(bad_near_off, phase="cm5-wipe-v2-s3"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(bad_near_off, phase="cm5-wipe-v2-s4"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(bad_near_off, phase="cm5-wipe-v2-s5"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(bad_near_off, phase="cm5-wipe-v2-s6"), "HOLD_CM5_WIPE")
        # V2-S3 wide r_yz + oval-gated slide strongly beats off-oval sliding
        b3 = dict(b2, s2=False, v2=True, v2_s3=True)
        r_on_oval = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.025, step_slide_m=0.006, f_mean=6.5, f_max=8.5, n_ge1=10, dwell_cur=20, **b3)
        r_off_oval = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.080, step_slide_m=0.006, f_mean=6.5, f_max=8.5, n_ge1=10, dwell_cur=20, **b3)
        self.assertGreater(r_on_oval, r_off_oval + 8.0)
        # V2-S4 global smooth force-cap guard penalizes k=116 retract 23 N spike strongly
        b4_ret = dict(b2, s2=False, v2=True, v2_s4=True, step_t=116)
        r_ret_clean = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.01, yz_err=0.03, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, **b4_ret)
        r_ret_spike = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=-0.002, yz_err=0.03, step_slide_m=0.0, f_mean=15.0, f_max=23.0, n_ge1=10, dwell_cur=0, **b4_ret)
        self.assertGreater(r_ret_clean, r_ret_spike + 14.0)
        # V2-S5 substep-min-force floor strongly prefers firm f_min=3.0N over 1-substep micro-dip f_min=0.7N
        b5 = dict(b2, s2=False, v2=True, v2_s5=True)
        r_firm = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.03, step_slide_m=0.006, f_mean=7.5, f_max=11.0, f_min=3.0, n_ge1=10, dwell_cur=25, **b5)
        r_dip = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.03, step_slide_m=0.006, f_mean=7.5, f_max=11.0, f_min=0.7, n_ge1=10, dwell_cur=25, **b5)
        self.assertGreater(r_firm, r_dip + 3.0)
        # V2-S6 tight force-envelope strongly prefers 13.5N/f_min=2.5N over BOTH 22.4N spike AND 0.6N dip
        b6 = dict(b2, s2=False, v2=True, v2_s6=True)
        r_s6_ok = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.03, step_slide_m=0.006, f_mean=6.5, f_max=13.5, f_min=2.5, n_ge1=10, dwell_cur=25, **b6)
        r_s6_sp = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=-0.003, yz_err=0.03, step_slide_m=0.006, f_mean=9.0, f_max=22.4, f_min=2.5, n_ge1=10, dwell_cur=25, **b6)
        r_s6_dp = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.03, step_slide_m=0.006, f_mean=6.5, f_max=13.5, f_min=0.6, n_ge1=9, dwell_cur=0, **b6)
        self.assertGreater(r_s6_ok, r_s6_sp + 25.0)
        self.assertGreater(r_s6_ok, r_s6_dp + 12.0)
        with tempfile.TemporaryDirectory() as td:
            bad_ck2 = Path(td) / "bad_v2.npz"
            bad_ck2.write_bytes(b"tampered_v2")
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_ck2), pin=cm5w.CM5_WIPE_V2_FINAL_PIN)
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_ck2), pin=cm5w.CM5_WIPE_V2_S2_FINAL_PIN)
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_ck2), pin=cm5w.CM5_WIPE_V2_S3_FINAL_PIN)
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_ck2), pin=cm5w.CM5_WIPE_V2_S4_FINAL_PIN)
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_ck2), pin=cm5w.CM5_WIPE_V2_S5_FINAL_PIN)
        # V2 oval arc length ~40.0 cm
        pts_v2 = [cm5w.wipe_target_yz_np(k, v2=True)[:2] for k in range(cm5w.WIPE_V2_START, cm5w.WIPE_V2_END + 1)]
        arc_v2 = sum(math.hypot(pts_v2[i + 1][0] - pts_v2[i][0], pts_v2[i + 1][1] - pts_v2[i][1]) for i in range(len(pts_v2) - 1))
        self.assertGreater(arc_v2, 0.38); self.assertLess(arc_v2, 0.42)
        # V3 XML (wrist kp=16/kd=1, foam eraser on right_wrist_yaw_link, right_hand_collision classified UNWANTED!), oriented-box gap, wide 57 cm oval, flat-palm reward & falsifiers
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_variants)):
            rob_v3, _, _ = cm5w.build_cm5_wipe_xml_blobs(None, None, presence=True, v3=True)
        rv3 = ET.fromstring(rob_v3)
        self.assertAlmostEqual(float(rv3.find(".//default[@class='wrist']/position").get("kp")), 16.0)
        self.assertAlmostEqual(float(rv3.find(".//default[@class='wrist']/joint").get("damping")), 1.0)
        er_g = rv3.find(".//body[@name='right_wrist_yaw_link']/geom[@name='cm5_eraser']")
        self.assertIsNotNone(er_g); self.assertEqual(er_g.get("mass"), "0")
        self.assertIsNotNone(rv3.find(".//body[@name='right_wrist_yaw_link']/geom[@name='cm5_eraser_felt']"))
        self.assertEqual(rv3.find(".//contact/pair[@name='cm5_wipe_pair_0']").get("geom2"), "cm5_eraser")
        self.assertEqual(rv3.find(".//contact/pair[@name='cm5_wipe_pair_0']").get("solref"), "0.05 1.0")
        unw_g2 = {p.get("geom2") for p in rv3.findall(".//contact/pair") if p.get("name") != "cm5_wipe_pair_0"}
        self.assertIn("right_hand_collision", unw_g2)  # ONLY cm5_eraser may touch the board!
        self.assertIn("lm2_right_forearm_guard", unw_g2)
        # Oriented-box gap_x for eraser: identity R -> extent_x = half[0] = 0.048 m; rotated 90 deg around Z -> extent_x = half[1] = 0.022 m
        gx_id = cm5w.hand_board_gap_np(np.array([[0.25, -0.18, 1.03]]), np.eye(3).reshape(1, 9), 0, 0.310, v3=True)
        self.assertAlmostEqual(gx_id, 0.310 - (0.25 + cm5w.WIPE_V3_ERASER_HALF[0]), places=6)
        r90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], float).reshape(1, 9)
        gx_r90 = cm5w.hand_board_gap_np(np.array([[0.25, -0.18, 1.03]]), r90, 0, 0.310, v3=True)
        self.assertAlmostEqual(gx_r90, 0.310 - (0.25 + cm5w.WIPE_V3_ERASER_HALF[1]), places=6)
        # V3 wide chest-height oval arc ~57 cm
        pts_v3 = [cm5w.wipe_target_yz_np(k, v3=True)[:2] for k in range(cm5w.WIPE_V3_START, cm5w.WIPE_V3_END + 1)]
        arc_v3 = sum(math.hypot(pts_v3[i + 1][0] - pts_v3[i][0], pts_v3[i + 1][1] - pts_v3[i][1]) for i in range(len(pts_v3) - 1))
        self.assertGreater(arc_v3, 0.54); self.assertLess(arc_v3, 0.62)
        # V3 flat-palm reward strongly beats sideways palm & 22 N spike; OFF hover 7.5 cm beats close hover/touch
        bv3 = dict(b2, s2=False, v3=True)
        r_v3_flat = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.02, step_slide_m=0.008, f_mean=6.5, f_max=11.0, f_min=2.5, n_ge1=10, dwell_cur=30, palm_align=0.98, finger_up=0.95, arm_q_rms=0.10, **bv3)
        r_v3_side = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.02, step_slide_m=0.008, f_mean=6.5, f_max=11.0, f_min=2.5, n_ge1=10, dwell_cur=30, palm_align=0.10, finger_up=0.10, arm_q_rms=0.80, **bv3)
        r_v3_sp = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=-0.003, yz_err=0.02, step_slide_m=0.008, f_mean=10.0, f_max=22.0, f_min=2.5, n_ge1=10, dwell_cur=30, palm_align=0.98, finger_up=0.95, arm_q_rms=0.10, **bv3)
        self.assertGreater(r_v3_flat, r_v3_side + 6.0)
        self.assertGreater(r_v3_flat, r_v3_sp + 20.0)
        # V3 disposition pass + palm_align & OFF hover-gap falsifiers!
        good7_v3 = [dict(r, hold_dwell=32 if m[2] else 0, contact_wipe_dist_m=0.38 if m[2] else 0.0, air_sweep_dist_m=0.36 if m[3] else 0.0, palm_align_mean=0.92, wipe_gap_x_mean_m=0.001 if m[2] else 0.072) for r, m in zip(good7, cm5w.WIPE_CPU_EVAL_MODES)]
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7_v3, phase="cm5-wipe-v3"), "CM5_WIPE_V3_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition(good7_v3, phase="cm5-wipe-v3-s2"), "CM5_WIPE_V3_S2_PASS_REVIEW")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition([dict(r, palm_align_mean=0.55) if r["mode"] == "WIPE_NOM_ON" else r for r in good7_v3], phase="cm5-wipe-v3"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition([dict(r, palm_align_mean=0.55) if r["mode"] == "WIPE_NOM_ON" else r for r in good7_v3], phase="cm5-wipe-v3-s2"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition([dict(r, wipe_gap_x_mean_m=0.025) if r["mode"] == "WIPE_NOM_OFF" else r for r in good7_v3], phase="cm5-wipe-v3"), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w.wipe_cpu_eval_disposition([dict(r, wipe_gap_x_mean_m=0.025) if r["mode"] == "WIPE_NOM_OFF" else r for r in good7_v3], phase="cm5-wipe-v3-s2"), "HOLD_CM5_WIPE")
        # V3-S2 reward tests: SO(3) wrist-band breaks R64 trap, zero-conflict inside valid band,
        # palm_align-gated gap_x pull & contact anti-hack, smooth log-tail r_yz, & palm-gated approach!
        bv3s2 = dict(b2, s2=False, v3=True, v3_s2=True)
        q_flat = np.array([-0.02, -0.32, -0.03, -0.62, -1.11, 0.07, -0.99], dtype=np.float32)
        q_flat_edge = np.array([-0.02, -0.32, -0.03, -0.62, -0.84, -0.35, -0.50], dtype=np.float32)
        q_r64 = np.array([0.018, -0.216, 0.302, -0.334, 0.177, -0.649, 0.281], dtype=np.float32)
        # 1. Zero-conflict inside valid wrist band vs huge penalty on wrong-wrist R64
        r_s2_flat_hov = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.057, yz_err=0.06, step_slide_m=0.008, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **bv3s2)
        r_s2_edge_hov = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.057, yz_err=0.06, step_slide_m=0.008, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat_edge, **bv3s2)
        r_s2_r64_hov = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.057, yz_err=0.06, step_slide_m=0.008, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.144, finger_up=0.71, arm_q_rms=0.82, q_r_arm=q_r64, **bv3s2)
        self.assertAlmostEqual(r_s2_flat_hov, r_s2_edge_hov, places=6)
        self.assertGreater(r_s2_flat_hov, r_s2_r64_hov + 25.0)
        # 2. Flat-palm contact crushes tilted edge-contact hack (palm_align=0.55)
        r_s2_flat_con = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.02, step_slide_m=0.008, f_mean=6.5, f_max=10.5, f_min=2.5, n_ge1=10, dwell_cur=30, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **bv3s2)
        r_s2_tilt_con = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.02, step_slide_m=0.008, f_mean=6.5, f_max=10.5, f_min=2.5, n_ge1=10, dwell_cur=30, palm_align=0.55, finger_up=0.80, arm_q_rms=0.45, q_r_arm=np.array([0,0,0,0,-0.50,-0.50,-0.25]), **bv3s2)
        self.assertGreater(r_s2_flat_con, r_s2_tilt_con + 30.0)
        # 3. Non-saturating gap_x pull at 5.7cm when flat (2.5cm beats 5.7cm by >1.5/step), suppressed when sideways
        r_s2_flat_close = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.025, yz_err=0.06, step_slide_m=0.008, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **bv3s2)
        self.assertGreater(r_s2_flat_close, r_s2_flat_hov + 1.5)
        # 4. Smooth log-tail r_yz stays monotonic at 35cm (30cm > 35cm) without -24/step cliff!
        r_s2_yz30 = cm5w.wipe_step_reward_np(contact_intent=False, gap_x=0.075, yz_err=0.30, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **bv3s2)
        r_s2_yz35 = cm5w.wipe_step_reward_np(contact_intent=False, gap_x=0.075, yz_err=0.35, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **bv3s2)
        self.assertGreater(r_s2_yz30, r_s2_yz35 + 0.25)
        self.assertGreater(r_s2_yz35, 8.0)  # no -24 cliff drowning r_orient!
        # 5. Approach g_ref stays at hover 7.5cm when palm is sideways (al=0.14), approaches 0.8cm when flat (al=0.95)
        b_app = dict(bv3s2, step_t=38)
        r_app_side_75 = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.075, yz_err=0.04, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, palm_align=0.14, finger_up=0.71, arm_q_rms=0.82, q_r_arm=q_r64, **b_app)
        r_app_side_10 = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.010, yz_err=0.04, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, palm_align=0.14, finger_up=0.71, arm_q_rms=0.82, q_r_arm=q_r64, **b_app)
        self.assertGreater(r_app_side_75, r_app_side_10 + 2.5)
        r_app_flat_10 = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.010, yz_err=0.04, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **b_app)
        r_app_flat_75 = cm5w.wipe_step_reward_np(contact_intent=True, gap_x=0.075, yz_err=0.04, step_slide_m=0.0, f_mean=0.0, f_max=0.0, n_ge1=0, dwell_cur=0, palm_align=0.95, finger_up=0.95, arm_q_rms=0.10, q_r_arm=q_flat, **b_app)
        self.assertGreater(r_app_flat_10, r_app_flat_75 + 2.5)
        with tempfile.TemporaryDirectory() as td:
            bad_v3 = Path(td) / "bad_v3.npz"
            bad_v3.write_bytes(b"tampered_v3")
            with self.assertRaises(RuntimeError):
                cm5w.load_wipe_init_policy(SimpleNamespace(wipe_init_policy=bad_v3), pin=cm5w.CM5_WIPE_V3_FINAL_PIN)

    def test_ast_attributes_and_wipe_compile_engine_parity_mock_e2e(self):
        # Static AST guard: every n.*, cm3.*, cm4.*, cm4exp.* attribute in cm5_wipe.py must exist
        from research.cmul import cm4_paper_eval as cm4exp
        src = (n.ROOT / "research/cmul/cm5_wipe.py").read_text(encoding="utf-8")
        mod_map = {"n": n, "cm3": cm3, "cm4": cm4, "cm4exp": cm4exp}
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"Missing {node.value.id}.{node.attr} at L{node.lineno}")

        # Exercise _compile_mjx_wipe_model + _make_jax_wipe_engine + _run_wipe_solver_parity end-to-end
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
            gx = np.zeros((5, 3), np.float32); gx[3] = [0.205, -0.17, 0.72]; gx[4] = cm5w.BOARD_NOM_CENTER
            return _Dat(
                qpos=_Arr(np.zeros(36, np.float32)), qvel=_Arr(np.zeros(35, np.float32)), ctrl=_Arr(np.zeros(29, np.float32)),
                qacc_warmstart=_Arr(np.zeros(35, np.float32)), mocap_pos=_Arr(np.zeros((1, 3), np.float32)), mocap_quat=_Arr(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)),
                geom_xpos=_Arr(gx), geom_xmat=_Arr(np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (5, 1))),
                site_xpos=_Arr(np.array([[0.0, 0.0, 0.755]], np.float32)), site_xmat=_Arr(np.eye(3, dtype=np.float32).reshape(1, 9)),
                sensordata=_Arr(np.zeros(16, np.float32)), qfrc_actuator=_Arr(np.zeros(35, np.float32)),
                contact=_Con(geom=_Arr(np.array([[4, 3], [0, 1], [0, 2]], np.int32)), efc_address=_Arr(np.array([0, 4, 8], np.int32)), dim=_Arr(np.full(3, 3, np.int32)), dist=_Arr(np.full(3, -0.001, np.float32)), includemargin=_Arr(np.zeros(3, np.float32))),
                efc_force=_Arr(np.array([1.5]*4 + [50.0]*8, np.float32)),
            )
        mjx_m = SimpleNamespace(make_data=_mk_d, forward=lambda m, d: d, step=lambda m, d: d, put_model=lambda m: m)
        plan = n.frozen_plan()
        class _MjM:
            nq = 36; nv = 35; nu = 29; opt = SimpleNamespace(iterations=0, ls_iterations=0); body_mocapid = [0]; sensor_adr = [0, 3, 6, 9]
        class _MjD:
            def __init__(self, _):
                self.qpos = np.asarray(plan["cm2"]["qpos_reset"], float).copy(); self.qvel = np.zeros(35); self.ctrl = np.zeros(29); self.qacc_warmstart = np.zeros(35)
                self.mocap_pos = np.zeros((1, 3)); self.mocap_quat = np.array([[1.0, 0.0, 0.0, 0.0]])
                self.geom_xpos = np.zeros((5, 3)); self.geom_xpos[3] = [0.205, -0.17, 0.72]; self.geom_xpos[4] = cm5w.BOARD_NOM_CENTER
                self.geom_xmat = np.tile(np.eye(3).reshape(1, 9), (5, 1)); self.ncon = 3
                self.contact = [SimpleNamespace(geom1=4, geom2=3), SimpleNamespace(geom1=0, geom2=1), SimpleNamespace(geom1=0, geom2=2)]
        class _Mj:
            __version__ = "3.2.7"
            mjtObj = SimpleNamespace(mjOBJ_GEOM=0, mjOBJ_BODY=1, mjOBJ_SITE=2, mjOBJ_SENSOR=3)
            MjModel = SimpleNamespace(from_xml_path=staticmethod(lambda p: _MjM()))
            MjData = _MjD
            mj_name2id = staticmethod(lambda m, k, nm: {"floor": 0, "left_foot": 1, "right_foot": 2, "right_hand_collision": 3, "cm5_eraser": 3, "cm5_board": 4, "cm5_board_body": 0, "imu_in_pelvis": 0, "local_linvel_pelvis": 0, "gyro_pelvis": 1, "left_foot_global_linvel": 2, "right_foot_global_linvel": 3}[nm])
            mj_forward = staticmethod(lambda m, d: None); mj_step = staticmethod(lambda m, d: None)
            mj_contactForce = staticmethod(lambda m, d, i, out: out.__setitem__(slice(None), [6.0 if i == 0 else 150.0, 0, 0, 0, 0, 0]))
            mjx = mjx_m
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        fake_robot = b"<mujoco><default><default class='wrist'><position kp='2'/><joint damping='.2'/></default></default><asset><mesh file='../../a/pelvis.STL'/></asset><worldbody><body name='pelvis'><body name='right_wrist_yaw_link'/></body></worldbody><contact/></mujoco>"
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
            _, _, mjm, mjxm, ids, lim, eff = cm5w._compile_mjx_wipe_model(None, plan, td_p)
            self.assertEqual(lim.shape, (29, 2)); self.assertEqual(eff.shape, (29,))
            eng = cm5w._make_jax_wipe_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff)
            par = cm5w._run_wipe_solver_parity(None, plan, td_p, _Mj, mjx_m, mjm, mjxm, ids, eng, lp1_mat, lim)
            self.assertTrue(par["parity_pass"])
            self.assertIn("min_gap_x_m", par)
            p = cm5w.init_wipe_params_np(seed=7)
            pol = tmap(lambda x: jp.asarray(x, np.float32), p["policy"]); val = tmap(lambda x: jp.asarray(x, np.float32), p["value"])
            mw, cw, ww, ow = cm5w.make_wipe_env_specs(12)
            self.assertTrue(bool(np.any((mw == cm5w.WMODE_STANCE) & (ww == 0) & (ow == 0))))
            st = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(1), 12), jp.asarray(mw), jp.asarray(cw), jp.asarray(ww), jp.asarray(ow))
            _, traj, boot = eng["make_collector"](2)(dict(policy=pol, value=val), st, _Jax.random.PRNGKey(2))
            ret, adv = eng["compute_gae"](traj["reward"], traj["value"], boot, traj["terminated"], traj["truncated"])
            fl = lambda x: x.reshape((-1,) + x.shape[2:])
            ag, vg, _, _, fin = eng["grad_step"](pol, val, dict(actor_obs=fl(traj["actor_obs"]), critic_obs=fl(traj["critic_obs"]), z=fl(traj["z"]), old_lp=fl(traj["old_lp"]), ret=fl(ret), adv=fl(adv)))
            self.assertTrue(bool(fin))
            oa = eng["tx_actor"].init(pol); oc = eng["tx_critic"].init(val)
            val_w, oc_w = eng["apply_critic_only"](val, oc, vg, jp.float32(3e-3))
            eng["apply_adam"](pol, val_w, oa, oc_w, ag, vg, jp.float32(3e-4), jp.float32(3e-3))
            # Also exercise V2-S6 engine end-to-end (tight force-envelope + substep-min-force floor)
            td_v2 = td_p / "v2"; td_v2.mkdir()
            _, _, mjm2, mjxm2, ids2, lim2, eff2 = cm5w._compile_mjx_wipe_model(None, plan, td_v2, v2=True)
            eng2 = cm5w._make_jax_wipe_engine(_Jax, jp, _Opt, mjx_m, mjm2, mjxm2, ids2, plan, lp1_mat, lim2, eff2, v2=True, v2_s6=True)
            p2 = cm5w.init_wipe_params_np(seed=9, v2=True)
            pol2 = tmap(lambda x: jp.asarray(x, np.float32), p2["policy"]); val2 = tmap(lambda x: jp.asarray(x, np.float32), p2["value"])
            st2 = eng2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(3), 12), jp.asarray(mw), jp.asarray(cw), jp.asarray(ww), jp.asarray(ow))
            _, traj2, boot2 = eng2["make_collector"](2)(dict(policy=pol2, value=val2), st2, _Jax.random.PRNGKey(4))
            self.assertTrue(bool(np.all(np.asarray(traj2["all_fin"]) > 0.5)))
            # Also exercise CM5-WIPE-V3 chest-height flat-palm eraser engine + parity + CPU eval end-to-end!
            b_ctr_v3 = cm5w._wipe_cfg(v3=True)["board_center"]
            def _mk_d_v3(_):
                d = _mk_d(_)
                gx = np.asarray(d.geom_xpos).copy(); gx[3] = [0.260, -0.18, 1.03]; gx[4] = b_ctr_v3
                return d.replace(geom_xpos=_Arr(gx))
            mjx_v3 = SimpleNamespace(make_data=_mk_d_v3, forward=lambda m, d: d, step=lambda m, d: d, put_model=lambda m: m)
            class _MjDV3(_MjD):
                def __init__(self, m):
                    super().__init__(m)
                    self.qfrc_actuator = np.zeros(35)
                    self.site_xpos = np.array([[0.0, 0.0, 0.755]])
                    self.geom_xpos[3] = [0.260, -0.18, 1.03]; self.geom_xpos[4] = b_ctr_v3
            class _MjV3(_Mj):
                MjData = _MjDV3
                mj_objectVelocity = staticmethod(lambda m, d, t, i, out, fl: out.__setitem__(slice(None), 0.0))
                mjx = mjx_v3
            with mock.patch.dict(sys.modules, {"mujoco": _MjV3, "mujoco.mjx": mjx_v3}):
                td_v3 = td_p / "v3"; td_v3.mkdir()
                _, _, mjm3, mjxm3, ids3, lim3, eff3 = cm5w._compile_mjx_wipe_model(None, plan, td_v3, v3=True)
                eng3 = cm5w._make_jax_wipe_engine(_Jax, jp, _Opt, mjx_v3, mjm3, mjxm3, ids3, plan, lp1_mat, lim3, eff3, v3=True)
                par3 = cm5w._run_wipe_solver_parity(None, plan, td_v3, _MjV3, mjx_v3, mjm3, mjxm3, ids3, eng3, lp1_mat, lim3, v3=True)
                self.assertTrue(par3["parity_pass"])
                p3 = cm5w.init_wipe_params_np(seed=11, v3=True)
                pol3 = tmap(lambda x: jp.asarray(x, np.float32), p3["policy"]); val3 = tmap(lambda x: jp.asarray(x, np.float32), p3["value"])
                st3 = eng3["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(5), 12), jp.asarray(mw), jp.asarray(cw), jp.asarray(ww), jp.asarray(ow))
                _, traj3, _ = eng3["make_collector"](2)(dict(policy=pol3, value=val3), st3, _Jax.random.PRNGKey(6))
                self.assertTrue(bool(np.all(np.asarray(traj3["all_fin"]) > 0.5)))
                self.assertIn("palm_align_mean", traj3)
                ep_dir3 = td_p / "cpu_ep3"; ep_dir3.mkdir()
                row3, pdata3 = cm5w.run_wipe_cpu_eval_episode(None, plan, ep_dir3, lp1_mat, p3["policy"], cm5w.WIPE_CPU_EVAL_MODES[1], collect_probe=True, v3=True)
                self.assertTrue(row3["survived"])
                self.assertIn("palm_align_mean", row3)
                self.assertEqual(pdata3["obs_124"].shape, (cm5w.HORIZON, 124))
                # Also exercise CM5-WIPE-V3-S2 warm-started SO(3) flat-palm engine end-to-end!
                eng3s2 = cm5w._make_jax_wipe_engine(_Jax, jp, _Opt, mjx_v3, mjm3, mjxm3, ids3, plan, lp1_mat, lim3, eff3, v3=True, v3_s2=True)
                st3s2 = eng3s2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(7), 12), jp.asarray(mw), jp.asarray(cw), jp.asarray(ww), jp.asarray(ow))
                _, traj3s2, boot3s2 = eng3s2["make_collector"](2)(dict(policy=pol3, value=val3), st3s2, _Jax.random.PRNGKey(8))
                self.assertTrue(bool(np.all(np.asarray(traj3s2["all_fin"]) > 0.5)))
                ret3s2, adv3s2 = eng3s2["compute_gae"](traj3s2["reward"], traj3s2["value"], boot3s2, traj3s2["terminated"], traj3s2["truncated"])
                ag3, vg3, _, _, fin3 = eng3s2["grad_step"](pol3, val3, dict(actor_obs=fl(traj3s2["actor_obs"]), critic_obs=fl(traj3s2["critic_obs"]), z=fl(traj3s2["z"]), old_lp=fl(traj3s2["old_lp"]), ret=fl(ret3s2), adv=fl(adv3s2)))
                self.assertTrue(bool(fin3))


if __name__ == "__main__":
    unittest.main()
