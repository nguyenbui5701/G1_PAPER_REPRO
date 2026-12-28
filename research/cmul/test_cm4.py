"""Pure-CPU unit tests for CM4-S1 Multi-Part Bimanual ContactMimic + Dynamic Push."""
from __future__ import annotations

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
from research.cmul import native_eval as n


class CM4UnitTests(unittest.TestCase):
    def test_cm4_contract_and_historical_pins(self):
        c = cm4.s1_contract()
        sha = cm4.s1_contract_sha()
        self.assertEqual(c["schema"], "IARL_CM4_BIMANUAL_DYNAMIC_PUSH_PPO_S1")
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(c["arch"], "cm4_cmd_skip")
        self.assertEqual(c["actor_obs_dim"], 131)
        self.assertEqual(c["critic_obs_dim"], 141)
        self.assertEqual(c["cmd_skip_dim"], 28)
        self.assertEqual(c["action_dim"], 29)
        self.assertEqual(c["training_transitions_cap"], 8_388_608)
        self.assertEqual(c["optimizer_updates_cap"], 4_096)
        self.assertEqual(c["cart_mass_kg"], 2.0)
        self.assertEqual(c["cart_damping_Ns_m"], 60.0)
        self.assertTrue(c["fall_only_training_termination"])
        self.assertEqual(c["parent_cm3_s4_sha256"], cm3.s4_contract_sha())
        self.assertEqual(cm4.phase_sha("cm4-s1"), sha)
        self.assertEqual(cm4.permission_token("cm4-s1"), "CM4S1_R3_8M_4096SGD")
        self.assertEqual(c["execution_revision"], "cm4_parity_disp_gate_fix")
        # Symmetry of Part A / Part B and symmetric residual caps for left & right arms
        self.assertAlmostEqual(c["part_A_local_m"][0], c["part_B_local_m"][0], places=7)
        self.assertAlmostEqual(c["part_A_local_m"][1], -c["part_B_local_m"][1], places=7)
        self.assertAlmostEqual(c["part_A_local_m"][2], c["part_B_local_m"][2], places=7)
        self.assertEqual(c["res_cap_rad"][15:22], c["res_cap_rad"][22:29])
        # Verify launch.sh pins exact CM4-S1 SHA & permission token
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn("CM4S1_R3_8M_4096SGD", launch_txt)
        # Verify historical contracts untouched
        self.assertEqual(cm3.s4_contract_sha(), "6ae03036c3449e676e102d1a8fa7040d5dd4824abd48d5c502c15da30135a05b")
        self.assertEqual(n.phase_sha("cm2-r11"), "8725a729e51d5e5e9b58d0cec5d7c55ee5cda77896e53deedeebcf079764893e")
        self.assertEqual(n.phase_sha("ul2b-r9"), "e2cccdc032fd5966e63ad1d59eb559f5e3ca031983a0777580690a7ab923b835")

    def test_cm4_obs_bimanual_symmetry_and_cmd_skip_decoupling(self):
        obs103 = np.linspace(-0.3, 0.3, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32)
        std = np.ones(103, dtype=np.float32)
        pelvis = np.array([0.0, 0.0, 0.755])
        imu = np.eye(3)
        hl = np.array([0.14, 0.22, 0.67])
        hr = np.array([0.14, -0.22, 0.67])
        pa = cm4.PART_A_LOCAL
        pb = cm4.PART_B_LOCAL
        cue = cm3.schedule_cue(70, active=True)

        kw = dict(cart_x=0.03, cart_vx=0.10, cue_3=cue, qpos_root_xy=[0.0, 0.0], yaw=0.0, ref_xy=[0.0, 0.0], ref_yaw=0.0)
        o_off = cm4.build_cm4_actor_obs_np(obs103, mean, std, False, False, 70, pelvis, imu, hl, hr, pa, pb, **kw)
        o_l = cm4.build_cm4_actor_obs_np(obs103, mean, std, True, False, 70, pelvis, imu, hl, hr, pa, pb, **kw)
        o_r = cm4.build_cm4_actor_obs_np(obs103, mean, std, False, True, 70, pelvis, imu, hl, hr, pa, pb, **kw)
        o_b = cm4.build_cm4_actor_obs_np(obs103, mean, std, True, True, 70, pelvis, imu, hl, hr, pa, pb, **kw)
        o_no = cm4.build_cm4_actor_obs_np(obs103, mean, std, False, False, 70, pelvis, imu, hl, hr, pa, pb, mask_target=True, **kw)

        for arr in (o_off, o_l, o_r, o_b, o_no):
            self.assertEqual(arr.shape, (131,))
        # At k=70 (inside hold [64, 96)), c_bar(103:105), intent(105:107), app_alpha(107:109)
        np.testing.assert_array_equal(o_off[103:109], [0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(o_l[103:109], [1, 0, 1, 0, 1, 0])
        np.testing.assert_array_equal(o_r[103:109], [0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(o_b[103:109], [1, 1, 1, 1, 1, 1])
        # Everything outside 103:109 is identical across OFF/L/R/BOTH
        np.testing.assert_array_equal(o_off[109:], o_l[109:])
        np.testing.assert_array_equal(o_l[109:], o_r[109:])
        np.testing.assert_array_equal(o_r[109:], o_b[109:])
        # NO_OBJECT masks pA(3)+hLA(3)+pB(3)+hRB(3)+cart(2) = 14 dims at [109:123]
        np.testing.assert_array_equal(o_no[109:123], np.zeros(14, dtype=np.float32))
        # Outside hold (k=35): c_bar is [0,0], intent persists, app_alpha smoothly ramps only on commanded hand
        o_l_app = cm4.build_cm4_actor_obs_np(obs103, mean, std, True, False, 35, pelvis, imu, hl, hr, pa, pb, **kw)
        np.testing.assert_array_equal(o_l_app[103:107], [0, 0, 1, 0])
        self.assertGreater(float(o_l_app[107]), 0.3)
        self.assertEqual(float(o_l_app[108]), 0.0)
        # Critic obs = 141D
        c_obs = cm4.build_cm4_critic_obs_np(o_b, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 180.0, 180.0, 0.03, 0.10)
        self.assertEqual(c_obs.shape, (141,))
        # Zero-init identity & decoupled 28D cmd-skip steering of left vs right arm
        p = cm4.init_cm4_params_np(seed=42)
        mu_zero, ls = cm4.cm4_actor_np(p["policy"], o_b)
        np.testing.assert_array_equal(mu_zero, np.zeros(29, dtype=np.float32))
        self.assertEqual(ls.shape, (29,))
        # Put +1 on c_bar_L skip -> left_shoulder_pitch(15), +1 on c_bar_R skip -> right_shoulder_pitch(22)
        p["policy"]["layers"]["2"]["w"][96 + 0, 15] = -0.5
        p["policy"]["layers"]["2"]["w"][96 + 1, 22] = -0.5
        mu_l, _ = cm4.cm4_actor_np(p["policy"], o_l)
        mu_r, _ = cm4.cm4_actor_np(p["policy"], o_r)
        mu_b, _ = cm4.cm4_actor_np(p["policy"], o_b)
        self.assertAlmostEqual(float(mu_l[15]), -0.5, places=5)
        self.assertAlmostEqual(float(mu_l[22]), 0.0, places=5)
        self.assertAlmostEqual(float(mu_r[15]), 0.0, places=5)
        self.assertAlmostEqual(float(mu_r[22]), -0.5, places=5)
        self.assertAlmostEqual(float(mu_b[15]), -0.5, places=5)
        self.assertAlmostEqual(float(mu_b[22]), -0.5, places=5)

    def test_cm4_bimanual_contact_decoder_cross_hand_rejection(self):
        # Geoms: 0=floor, 1=left_foot, 2=right_foot, 3=hand_l, 4=hand_r, 5=part_a, 6=part_b, 7=torso
        geom = np.array([
            [3, 5],  # intended left_hand <-> part_A -> 6.0 N
            [4, 6],  # intended right_hand <-> part_B -> 7.0 N
            [3, 6],  # CROSS-HAND left_hand <-> part_B -> 2.5 N (MUST be unwanted!)
            [4, 5],  # CROSS-HAND right_hand <-> part_A -> 1.5 N (MUST be unwanted!)
            [0, 1],  # floor <-> left_foot -> 180.0 N
            [0, 2],  # floor <-> right_foot -> 170.0 N
            [3, 7],  # self-collision hand_l <-> torso -> 3.0 N (condim=1)
        ], dtype=np.int32)
        address = np.array([0, 4, 8, 12, 16, 20, 24], dtype=np.int32)
        dim = np.array([3, 3, 3, 3, 3, 3, 1], dtype=np.int32)
        dist = np.full(7, -0.001, dtype=np.float32)
        margin = np.zeros(7, dtype=np.float32)
        efc = np.array([
            1.5, 1.5, 1.5, 1.5,     # 6.0
            2.0, 2.0, 1.5, 1.5,     # 7.0
            1.0, 0.5, 0.5, 0.5,     # 2.5
            0.5, 0.5, 0.25, 0.25,   # 1.5
            45.0, 45.0, 45.0, 45.0, # 180.0
            42.5, 42.5, 42.5, 42.5, # 170.0
            3.0,                    # 3.0
        ], dtype=np.float32)
        pla, prb, tp, unw, sf, fl, fr, sup, ok = cm4.mjx_bimanual_contacts(
            np, geom, address, dim, dist, margin, efc,
            part_a=5, part_b=6, hand_l=3, hand_r=4, floor=0, left_foot=1, right_foot=2,
        )
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(pla), 6.0, places=5)
        self.assertAlmostEqual(float(prb), 7.0, places=5)
        self.assertAlmostEqual(float(tp), 17.0, places=5)
        self.assertAlmostEqual(float(unw), 4.0, places=5)  # 2.5 + 1.5 cross-hand strictly unwanted
        self.assertAlmostEqual(float(sf), 3.0, places=5)
        self.assertAlmostEqual(float(fl), 180.0, places=5)
        self.assertAlmostEqual(float(fr), 170.0, places=5)
        self.assertEqual(int(sup), 2)
        # NaN detection fails closed
        efc_nan = efc.copy(); efc_nan[2] = np.nan
        *_, ok_nan = cm4.mjx_bimanual_contacts(
            np, geom, address, dim, dist, margin, efc_nan,
            part_a=5, part_b=6, hand_l=3, hand_r=4, floor=0, left_foot=1, right_foot=2,
        )
        self.assertFalse(bool(ok_nan))

    def test_cm4_reward_monotonicity_and_env_specs(self):
        modes, il, ir, op = cm4.make_cm4_env_specs(1024)
        self.assertEqual(modes.shape, (1024,))
        self.assertEqual(int(np.sum(modes == cm4.MODE_OFF)), 184)
        self.assertEqual(int(np.sum(modes == cm4.MODE_LEFT_ONLY)), 205)
        self.assertEqual(int(np.sum(modes == cm4.MODE_RIGHT_ONLY)), 205)
        self.assertEqual(int(np.sum(modes == cm4.MODE_BOTH_PUSH)), 205)
        self.assertEqual(int(np.sum(modes == cm4.MODE_PERTURBED_MULTI)), 123)
        self.assertEqual(int(np.sum(modes == cm4.MODE_NO_OBJECT)), 102)
        # Perturbed mode splits evenly into 1/3 L, 1/3 R, 1/3 BOTH
        p_mask = modes == cm4.MODE_PERTURBED_MULTI
        self.assertEqual(int(np.sum((il == 1) & (ir == 0) & p_mask)), 41)
        self.assertEqual(int(np.sum((il == 0) & (ir == 1) & p_mask)), 41)
        self.assertEqual(int(np.sum((il == 1) & (ir == 1) & p_mask)), 41)
        # NO_OBJECT has op=0 and both intents 0
        no_mask = modes == cm4.MODE_NO_OBJECT
        self.assertTrue(bool(np.all(op[no_mask] == 0) and np.all(il[no_mask] == 0) and np.all(ir[no_mask] == 0)))

        # Reward ordering in BOTH_PUSH during hold (k=75): clean push > hover > slam > over-cap
        dq0 = np.zeros(29, dtype=np.float32)
        base_kw = dict(
            intent_l=True, intent_r=True, obj_present=True, step_t=75,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.005,
            root_z_min=0.75, tilt_max_deg=3.0, jnt_ex_max=0.0, dx_l=0.0, dy_l=0.0, dyaw=0.0,
            delta_q=dq0, prev_delta_q=dq0,
        )
        r_push = cm4.cm4_step_reward_np(
            gap_la=0.0, f_la_mean=5.5, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=8,
            gap_rb=0.0, f_rb_mean=5.5, f_rb_max=7.0, n_rb_ge1=10, dwell_r_cur=8, bilat_dwell_cur=8,
            cart_disp=0.06, cart_vx=0.14, total_part_max=14.0, **base_kw,
        )
        r_hover = cm4.cm4_step_reward_np(
            gap_la=0.015, f_la_mean=0.0, f_la_max=0.0, n_la_ge1=0, dwell_l_cur=0,
            gap_rb=0.015, f_rb_mean=0.0, f_rb_max=0.0, n_rb_ge1=0, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.0, cart_vx=0.0, total_part_max=0.0, **base_kw,
        )
        r_over = cm4.cm4_step_reward_np(
            gap_la=0.0, f_la_mean=18.0, f_la_max=24.0, n_la_ge1=10, dwell_l_cur=2,
            gap_rb=0.0, f_rb_mean=18.0, f_rb_max=24.0, n_rb_ge1=10, dwell_r_cur=2, bilat_dwell_cur=2,
            cart_disp=0.04, cart_vx=0.10, total_part_max=40.0, **base_kw,
        )
        self.assertGreater(r_push, r_hover)
        self.assertGreater(r_push, r_over)
        # LEFT_ONLY strictly penalizes right-hand touch
        lo_kw = dict(base_kw, intent_l=True, intent_r=False)
        r_l_clean = cm4.cm4_step_reward_np(
            gap_la=0.0, f_la_mean=5.5, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=8,
            gap_rb=0.04, f_rb_mean=0.0, f_rb_max=0.0, n_rb_ge1=0, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.04, cart_vx=0.08, total_part_max=7.0, **lo_kw,
        )
        r_l_fp_r = cm4.cm4_step_reward_np(
            gap_la=0.0, f_la_mean=5.5, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=8,
            gap_rb=0.0, f_rb_mean=2.0, f_rb_max=3.0, n_rb_ge1=5, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.04, cart_vx=0.08, total_part_max=10.0, **lo_kw,
        )
        self.assertGreater(r_l_clean, r_l_fp_r + 8.0)
        # CONTACT_OFF strictly penalizes cart movement
        off_kw = dict(base_kw, intent_l=False, intent_r=False)
        r_off_still = cm4.cm4_step_reward_np(
            gap_la=0.04, f_la_mean=0.0, f_la_max=0.0, n_la_ge1=0, dwell_l_cur=0,
            gap_rb=0.04, f_rb_mean=0.0, f_rb_max=0.0, n_rb_ge1=0, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.0, cart_vx=0.0, total_part_max=0.0, **off_kw,
        )
        r_off_moved = cm4.cm4_step_reward_np(
            gap_la=0.04, f_la_mean=0.0, f_la_max=0.0, n_la_ge1=0, dwell_l_cur=0,
            gap_rb=0.04, f_rb_mean=0.0, f_rb_max=0.0, n_rb_ge1=0, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.01, cart_vx=0.0, total_part_max=0.0, **off_kw,
        )
        self.assertGreater(r_off_still, r_off_moved + 2.5)

    def test_cm4_xml_builder_and_checkpoint_roundtrip(self):
        fake_robot = (
            "<mujoco><asset><mesh file='pelvis.stl'/></asset>"
            "<worldbody>"
            "<body name='pelvis' pos='0 0 0.793'/>"
            "<geom name='cm2_part_A' type='sphere' size='0.025' pos='0.25 0.21 0.68' contype='0' conaffinity='0'/>"
            "<geom name='cm2_part_B' type='sphere' size='0.025' pos='0.25 0.36 0.68' contype='0' conaffinity='0'/>"
            "</worldbody>"
            "<contact><pair name='cm2_pair_0' geom1='cm2_part_A' geom2='left_hand_collision' condim='3'/>"
            "<pair name='cm2_pair_14' geom1='cm2_part_B' geom2='right_hand_collision' condim='3'/></contact>"
            "</mujoco>"
        ).encode("utf-8")
        q36 = " ".join(["0"] * 36)
        c29 = " ".join(["0"] * 29)
        fake_scene = (
            "<mujoco><include file='cm2_robot.xml'/>"
            f"<keyframe><key name='home' qpos='{q36}' ctrl='{c29}'/>"
            f"<key name='knees_bent' qpos='{q36}' ctrl='{c29}'/></keyframe></mujoco>"
        ).encode("utf-8")
        fake_variants = dict(
            object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene},
            no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene},
        )
        with mock.patch.object(n, "cm_inputs", return_value=(None, {}, {"pelvis.stl": Path("/tmp/pelvis.stl")}, fake_variants)):
            rob_b, scn_b, _ = cm4.build_cm4_xml_blobs(None, None, presence=True)
            _, scn_no_b, _ = cm4.build_cm4_xml_blobs(None, None, presence=False)
        root = ET.fromstring(rob_b)
        wb = root.find("worldbody")
        # Both parts moved out of worldbody directly into cm4_cart body
        self.assertEqual([g.get("name") for g in wb.findall("geom")], [])
        cart = wb.find("body[@name='cm4_cart']")
        self.assertIsNotNone(cart)
        jnt = cart.find("joint[@name='cm4_slide_x']")
        self.assertIsNotNone(jnt)
        self.assertEqual(jnt.get("type"), "slide")
        self.assertEqual(jnt.get("axis"), "1 0 0")
        self.assertEqual(jnt.get("damping"), "60.0")
        self.assertEqual(jnt.get("frictionloss"), "0")
        pa = cart.find("geom[@name='cm2_part_A']")
        pb = cart.find("geom[@name='cm2_part_B']")
        pa_pos = np.fromstring(pa.get("pos"), sep=" ")
        pb_pos = np.fromstring(pb.get("pos"), sep=" ")
        np.testing.assert_allclose(pa_pos, cm4.PART_A_LOCAL, atol=1e-12)
        np.testing.assert_allclose(pb_pos, cm4.PART_B_LOCAL, atol=1e-12)
        # Contact pairs preserved verbatim, scene include rewritten, and keyframes extended 36->37 on presence=True
        self.assertEqual(len(root.findall(".//contact/pair")), 2)
        scn_xml = ET.fromstring(scn_b)
        self.assertEqual(scn_xml.find("include").get("file"), "cm4_robot.xml")
        for key_el in scn_xml.findall(".//keyframe/key"):
            self.assertEqual(len(key_el.get("qpos").split()), 37)
            self.assertEqual(len(key_el.get("ctrl").split()), 29)
        for key_el in ET.fromstring(scn_no_b).findall(".//keyframe/key"):
            self.assertEqual(len(key_el.get("qpos").split()), 36)

        # Checkpoint save/load roundtrip
        p = cm4.init_cm4_params_np(seed=7)
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM4_S1_TEST.npz"
            rec = cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm4_cmd_skip", role="TEST"))
            self.assertEqual(len(rec["sha256"]), 64)
            pol2, meta2 = cm4.load_cm4_checkpoint_npz(ck)
            self.assertEqual(meta2["arch"], "cm4_cmd_skip")
            for k in ("0", "1", "2"):
                np.testing.assert_array_equal(pol2["layers"][k]["w"], p["policy"]["layers"][k]["w"])
                np.testing.assert_array_equal(pol2["layers"][k]["b"], p["policy"]["layers"][k]["b"])
            np.testing.assert_array_equal(pol2["log_std"], p["policy"]["log_std"])

    def test_cm4_synthetic_cpu_eval_pass_and_falsifiers(self):
        def _mk(mode, *, survived=True, dw_l=0, dw_r=0, dw_b=0, fp_l=0, fp_r=0, pla=0.0, prb=0.0, tot=0.0, disp=0.0):
            return dict(
                mode=mode, survived=survived,
                hold_dwell_L=dw_l, hold_dwell_R=dw_r, hold_dwell_both=dw_b,
                fp_left_controls=fp_l, fp_right_controls=fp_r,
                pair_LA_peak=pla, pair_RB_peak=prb, max_fixture_force=tot,
                cart_disp_m=disp,
            )

        passing = [
            _mk("CM4_STANCE"),
            _mk("CM4_CONTACT_OFF", disp=0.0001),
            _mk("CM4_LEFT_PUSH", dw_l=18, pla=8.5, tot=8.5, disp=0.045),
            _mk("CM4_RIGHT_PUSH", dw_r=17, prb=8.2, tot=8.2, disp=0.043),
            _mk("CM4_BOTH_PUSH", dw_l=16, dw_r=16, dw_b=15, pla=9.0, prb=9.1, tot=18.1, disp=0.085),
            _mk("CM4_OOD_BOTH_PLUS", dw_l=12, dw_r=12, dw_b=12, pla=10.0, prb=10.0, tot=20.0, disp=0.065),
            _mk("CM4_OOD_BOTH_MINUS", dw_l=14, dw_r=14, dw_b=14, pla=11.0, prb=11.0, tot=22.0, disp=0.075),
        ]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(passing), "CM4_S1_BIMANUAL_PUSH_PASS_REVIEW")
        # Falsifier 1: OFF cart moved > 2mm
        bad_off = [dict(r, cart_disp_m=0.004) if r["mode"] == "CM4_CONTACT_OFF" else r for r in passing]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(bad_off), "HOLD_CM4_BIMANUAL_PUSH")
        # Falsifier 2: LEFT_PUSH right-hand false positive
        bad_lp_fp = [dict(r, fp_right_controls=1, pair_RB_peak=2.0) if r["mode"] == "CM4_LEFT_PUSH" else r for r in passing]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(bad_lp_fp), "HOLD_CM4_BIMANUAL_PUSH")
        # Falsifier 3: RIGHT_PUSH insufficient cart push (< 2.5 cm)
        bad_rp_disp = [dict(r, cart_disp_m=0.015) if r["mode"] == "CM4_RIGHT_PUSH" else r for r in passing]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(bad_rp_disp), "HOLD_CM4_BIMANUAL_PUSH")
        # Falsifier 4: BOTH_PUSH bilateral dwell < 10
        bad_bp_dw = [dict(r, hold_dwell_both=8) if r["mode"] == "CM4_BOTH_PUSH" else r for r in passing]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(bad_bp_dw), "HOLD_CM4_BIMANUAL_PUSH")
        # Falsifier 5: BOTH_PUSH total force > 25 N
        bad_bp_f = [dict(r, max_fixture_force=26.5) if r["mode"] == "CM4_BOTH_PUSH" else r for r in passing]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(bad_bp_f), "HOLD_CM4_BIMANUAL_PUSH")

    def test_cm4_synthetic_cpu_eval_episode_loop(self):
        """Exercise run_cm4_cpu_eval_episode + summarize end-to-end for presence=False and presence=True."""
        plan = n.frozen_plan()
        p = cm4.init_cm4_params_np(seed=11)
        lim = np.column_stack([np.full(29, -3.0), np.full(29, 3.0)])
        eff = np.full(29, 100.0)
        lp1 = dict(
            norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
            default=np.asarray(plan["cm2"]["q_target_nominal"], np.float32),
            act=lambda obs: np.zeros(29, np.float32),
        )

        class FakeData:
            def __init__(self, nq, nv):
                self.qpos = np.zeros(nq, float)
                self.qvel = np.zeros(nv, float)
                self.ctrl = np.zeros(29, float)
                self.qfrc_actuator = np.zeros(nv, float)
                self.time = 0.0
                self.ncon = 0
                self.contact = []
                self.site_xpos = np.array([[0.0, 0.0, 0.755]])
                self.geom_xpos = np.array([
                    [0.0, 0.0, 0.0],          # 0 floor
                    [0.0, 0.1, 0.0],          # 1 left_foot
                    [0.0, -0.1, 0.0],         # 2 right_foot
                    [0.14, 0.22, 0.67],       # 3 hand_l
                    [0.14, -0.22, 0.67],      # 4 hand_r
                    cm4.PART_A_LOCAL.copy(),  # 5 part_a
                    cm4.PART_B_LOCAL.copy(),  # 6 part_b
                ])
                self.geom_xmat = np.tile(np.eye(3).reshape(1, 9), (7, 1))

        class FakeMJ:
            class mjtObj:
                mjOBJ_GEOM = 0

            def MjData(self, m):
                return FakeData(m["nq"], m["nv"])

            def mj_forward(self, m, d):
                pass

            def mj_step(self, m, d):
                d.time += 0.002
                if m["nq"] == 37 and 64 <= int(round(d.time / 0.02)) < 96:
                    d.qpos[36] += 0.00025
                    d.qvel[35] = 0.125

            def mj_objectVelocity(self, m, d, obj, fid, vel6, flg):
                vel6[:] = 0.0

        def _fake_compile(args, plan_, ep_, *, presence=True):
            n.write_new(ep_ / "compiled.json", dict(solver_iterations=50, solver_ls_iterations=20, presence=presence))
            ids = dict(part_a=5 if presence else -1, part_b=6 if presence else -1, hand_l=3, hand_r=4, left_foot=1, right_foot=2, floor=0, imu_site=0)
            return FakeMJ(), dict(nq=37 if presence else 36, nv=36 if presence else 35), ids, lim, eff

        def _fake_contacts(mj, m, d, pa, pb, hl, hr, feet, fl):
            in_hold = m["nq"] == 37 and 64 <= int(round(d.time / 0.02)) < 96
            f = 6.0 if in_hold else 0.0
            return f, f, 2.0 * f, 0.0, 2, 0.0, []

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(cm4, "cm4_compile_cpu_eval", side_effect=_fake_compile), \
             mock.patch.object(cm4, "cm4_cpu_contacts", side_effect=_fake_contacts), \
             mock.patch.object(n, "cm_sensors", return_value=dict(linvel=[0.0, 0.0, 0.0], gyro=[0.0, 0.0, 0.0], imu_matrix=np.eye(3).reshape(9).tolist())):
            for idx, spec in enumerate((cm4.CM4_CPU_EVAL_MODES[0], cm4.CM4_CPU_EVAL_MODES[4])):
                ep = Path(td) / f"ep_{idx}"
                ep.mkdir()
                row = cm4.run_cm4_cpu_eval_episode(None, plan, ep, lp1, p["policy"], spec)
                self.assertTrue(row["survived"])
                self.assertEqual(row["actual_controls"], 128)
                if spec[0] == "CM4_BOTH_PUSH":
                    self.assertGreaterEqual(row["hold_dwell_both"], 10)
                    self.assertGreaterEqual(row["cart_disp_m"], 0.05)

    def test_cm4_s2_contract_immutability_and_launcher(self):
        c2 = cm4.s2_contract()
        sha2 = cm4.s2_contract_sha()
        self.assertEqual(c2["schema"], "IARL_CM4_BIMANUAL_DYNAMIC_PUSH_PPO_S2")
        self.assertFalse(c2["runtime_authorized"])
        self.assertEqual(c2["critic_warmup_rollouts"], 3)
        self.assertEqual(c2["training_transitions_cap"], 5_242_880)
        self.assertEqual(c2["optimizer_updates_cap"], 2_560)
        self.assertEqual(c2["init_policy_pin"]["sha256"], "577bba1d7af2102c241ebcb1066d9a703149a528d639a12c7a3fc84f09c25769")
        self.assertEqual(cm4.phase_sha("cm4-s2"), sha2)
        self.assertEqual(cm4.permission_token("cm4-s2"), "CM4S2_WARM_5M_2560SGD")
        # S1 contract SHA strictly unchanged
        self.assertEqual(cm4.s1_contract_sha(), "d630b277bb3775bed8eecf5a966c1703024252748e3eee0520e12fda340a59fa")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha2, launch_txt)
        self.assertIn("CM4S2_WARM_5M_2560SGD", launch_txt)
        self.assertIn("policy_CM4_S1_FINAL.npz", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            r = subprocess.run(
                ["bash", str(n.ROOT / "research/cmul/launch.sh"), "cm4-s2", "status"],
                capture_output=True, text=True, env=env, check=True,
            )
            self.assertIn(f"iarl_cm4-s2_native_once_{sha2}", r.stdout)
            self.assertIn("UNCLAIMED", r.stdout)

    def test_cm4_s2_bilateral_reward_and_env_specs(self):
        modes, il, ir, op = cm4.make_cm4_env_specs(1024, s2=True)
        self.assertEqual(int(np.sum(modes == cm4.MODE_BOTH_PUSH)), 287)
        p_mask = modes == cm4.MODE_PERTURBED_MULTI
        n_p = int(np.sum(p_mask))
        self.assertEqual(n_p, 143)
        # 2/4 of PERTURBED_MULTI are BOTH_PUSH
        self.assertGreaterEqual(int(np.sum((il == 1) & (ir == 1) & p_mask)), n_p // 2 - 1)

        dq0 = np.zeros(29, dtype=np.float32)
        base = dict(
            intent_l=True, intent_r=True, obj_present=True, step_t=78,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.005,
            root_z_min=0.75, tilt_max_deg=3.0, jnt_ex_max=0.0, dx_l=0.0, dy_l=0.0, dyaw=0.0,
            delta_q=dq0, prev_delta_q=dq0,
        )
        # Balanced 6.5/6.5 N 10/10 > imbalanced 3.0/7.0 N 8/10 > single-hand cheating (L=0, R=8.4 N)
        r_bal10 = cm4.cm4_s2_step_reward_np(
            gap_la=0.0, f_la_mean=6.5, f_la_max=7.5, n_la_ge1=10, dwell_l_cur=10,
            gap_rb=0.0, f_rb_mean=6.5, f_rb_max=7.5, n_rb_ge1=10, dwell_r_cur=10, bilat_dwell_cur=10,
            cart_disp=0.08, cart_vx=0.16, waist_yaw=0.0, total_part_max=15.0, **base,
        )
        r_imb8 = cm4.cm4_s2_step_reward_np(
            gap_la=0.0, f_la_mean=3.0, f_la_max=4.0, n_la_ge1=8, dwell_l_cur=0,
            gap_rb=0.0, f_rb_mean=7.0, f_rb_max=8.0, n_rb_ge1=10, dwell_r_cur=10, bilat_dwell_cur=0,
            cart_disp=0.08, cart_vx=0.16, waist_yaw=0.0, total_part_max=12.0, **base,
        )
        r_cheat = cm4.cm4_s2_step_reward_np(
            gap_la=0.02, f_la_mean=0.0, f_la_max=0.0, n_la_ge1=0, dwell_l_cur=0,
            gap_rb=0.0, f_rb_mean=8.4, f_rb_max=9.0, n_rb_ge1=10, dwell_r_cur=10, bilat_dwell_cur=0,
            cart_disp=0.08, cart_vx=0.13, waist_yaw=0.07, total_part_max=9.0, **base,
        )
        r_twist = cm4.cm4_s2_step_reward_np(
            gap_la=0.0, f_la_mean=6.5, f_la_max=7.5, n_la_ge1=10, dwell_l_cur=10,
            gap_rb=0.0, f_rb_mean=6.5, f_rb_max=7.5, n_rb_ge1=10, dwell_r_cur=10, bilat_dwell_cur=10,
            cart_disp=0.08, cart_vx=0.16, waist_yaw=0.15, total_part_max=15.0, **base,
        )
        self.assertGreater(r_bal10, r_imb8 + 5.0)
        self.assertGreater(r_imb8, r_cheat + 8.0)
        self.assertGreater(r_bal10, r_twist)

    def test_cm4_s2_warmstart_pin_rejection_and_disposition(self):
        p = cm4.init_cm4_params_np(seed=9)
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM4_S1_FINAL.npz"
            cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm4_cmd_skip", role="FINAL"))
            from types import SimpleNamespace
            with self.assertRaises(RuntimeError) as ctx:
                cm4.load_cm4_s1_init_policy(SimpleNamespace(cm4_init_policy=ck))
            self.assertIn("CM4_INIT_POLICY_PIN", str(ctx.exception))
        rows = [
            dict(mode="CM4_STANCE", survived=True, hold_dwell_L=0, hold_dwell_R=0, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=0.0, pair_RB_peak=0.0, max_fixture_force=0.0, cart_disp_m=0.0),
            dict(mode="CM4_CONTACT_OFF", survived=True, hold_dwell_L=0, hold_dwell_R=0, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=0.0, pair_RB_peak=0.0, max_fixture_force=0.0, cart_disp_m=0.0),
            dict(mode="CM4_LEFT_PUSH", survived=True, hold_dwell_L=15, hold_dwell_R=0, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=9.0, pair_RB_peak=0.0, max_fixture_force=9.0, cart_disp_m=0.06),
            dict(mode="CM4_RIGHT_PUSH", survived=True, hold_dwell_L=0, hold_dwell_R=28, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=0.0, pair_RB_peak=9.5, max_fixture_force=9.5, cart_disp_m=0.07),
            dict(mode="CM4_BOTH_PUSH", survived=True, hold_dwell_L=18, hold_dwell_R=20, hold_dwell_both=15, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=10.0, pair_RB_peak=10.5, max_fixture_force=18.0, cart_disp_m=0.09),
        ]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(rows, phase="cm4-s2"), "CM4_S2_BIMANUAL_PUSH_PASS_REVIEW")

    def test_cm4_s3_contract_immutability_and_launcher(self):
        c3 = cm4.s3_contract()
        sha3 = cm4.s3_contract_sha()
        self.assertEqual(c3["schema"], "IARL_CM4_BIMANUAL_DYNAMIC_PUSH_PPO_S3")
        self.assertFalse(c3["runtime_authorized"])
        self.assertEqual(c3["critic_warmup_rollouts"], 4)
        self.assertEqual(c3["rollouts"], 28)
        self.assertEqual(c3["training_transitions_cap"], 3_670_016)
        self.assertEqual(c3["optimizer_updates_cap"], 1_792)
        self.assertEqual(c3["target_force_N"], 6.0)
        self.assertEqual(c3["both_disp_cap_m"], 0.085)
        self.assertEqual(c3["both_vx_cap_m_s"], 0.15)
        self.assertEqual(c3["tilt_soft_deg"], 4.5)
        self.assertEqual(c3["drift_soft_m"], 0.045)
        self.assertEqual(c3["post_recontact_penalty"], 8.0)
        self.assertEqual(c3["init_policy_pin"]["sha256"], "04e970cfdd0da09687f455f61b8af1f19727d5cb8ca25e71a71a989d47ef2b94")
        self.assertEqual(cm4.phase_sha("cm4-s3"), sha3)
        self.assertEqual(cm4.permission_token("cm4-s3"), "CM4S3_UPRIGHT_3M_1792SGD")
        # S1 & S2 contract SHAs strictly unchanged
        self.assertEqual(cm4.s1_contract_sha(), "d630b277bb3775bed8eecf5a966c1703024252748e3eee0520e12fda340a59fa")
        self.assertEqual(cm4.s2_contract_sha(), "bd947e9a986ad4580ba9910107f754e026cf61b17b2d08ff700ea7ca247e3641")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha3, launch_txt)
        self.assertIn("CM4S3_UPRIGHT_3M_1792SGD", launch_txt)
        self.assertIn("policy_CM4_S2_FINAL.npz", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            r = subprocess.run(
                ["bash", str(n.ROOT / "research/cmul/launch.sh"), "cm4-s3", "status"],
                capture_output=True, text=True, env=env, check=True,
            )
            self.assertIn(f"iarl_cm4-s3_native_once_{sha3}", r.stdout)
            self.assertIn("UNCLAIMED", r.stdout)

    def test_cm4_s3_upright_and_post_recontact_reward(self):
        dq0 = np.zeros(29, dtype=np.float32)
        base = dict(
            intent_l=True, intent_r=True, obj_present=True,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.004,
            root_z_min=0.75, jnt_ex_max=0.0, dy_l=0.0, dyaw=0.0,
            delta_q=dq0, prev_delta_q=dq0,
        )
        # During HOLD (k=80): upright 8.5 cm push (tilt 4.0 deg, dx 3.5 cm) strictly beats leaning 11 cm push (tilt 9.5 deg, dx 8.0 cm)
        r_upright = cm4.cm4_s3_step_reward_np(
            step_t=80, gap_la=0.0, f_la_mean=6.0, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=12,
            gap_rb=0.0, f_rb_mean=6.0, f_rb_max=7.0, n_rb_ge1=10, dwell_r_cur=12, bilat_dwell_cur=12,
            cart_disp=0.085, cart_vx=0.15, waist_yaw=0.0, total_part_max=14.0,
            tilt_max_deg=4.0, dx_l=0.035, **base,
        )
        r_overlean = cm4.cm4_s3_step_reward_np(
            step_t=80, gap_la=0.0, f_la_mean=6.0, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=12,
            gap_rb=0.0, f_rb_mean=6.0, f_rb_max=7.0, n_rb_ge1=10, dwell_r_cur=12, bilat_dwell_cur=12,
            cart_disp=0.110, cart_vx=0.20, waist_yaw=0.0, total_part_max=14.0,
            tilt_max_deg=9.5, dx_l=0.080, **base,
        )
        self.assertGreater(r_upright, r_overlean + 4.0)
        # No extra reward for pushing beyond 8.5 cm / 0.15 m/s cap at same posture
        r_cap85 = cm4.cm4_s3_step_reward_np(
            step_t=80, gap_la=0.0, f_la_mean=6.0, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=12,
            gap_rb=0.0, f_rb_mean=6.0, f_rb_max=7.0, n_rb_ge1=10, dwell_r_cur=12, bilat_dwell_cur=12,
            cart_disp=0.085, cart_vx=0.15, waist_yaw=0.0, total_part_max=14.0,
            tilt_max_deg=4.0, dx_l=0.035, **base,
        )
        r_over11 = cm4.cm4_s3_step_reward_np(
            step_t=80, gap_la=0.0, f_la_mean=6.0, f_la_max=7.0, n_la_ge1=10, dwell_l_cur=12,
            gap_rb=0.0, f_rb_mean=6.0, f_rb_max=7.0, n_rb_ge1=10, dwell_r_cur=12, bilat_dwell_cur=12,
            cart_disp=0.115, cart_vx=0.22, waist_yaw=0.0, total_part_max=14.0,
            tilt_max_deg=4.0, dx_l=0.035, **base,
        )
        self.assertAlmostEqual(r_cap85, r_over11, places=6)
        # Post-hold (k=120): clean 40 mm retract strictly beats drifting recontact by >12 reward points
        r_post_clean = cm4.cm4_s3_step_reward_np(
            step_t=120, gap_la=0.045, f_la_mean=0.0, f_la_max=0.0, n_la_ge1=0, dwell_l_cur=0,
            gap_rb=0.045, f_rb_mean=0.0, f_rb_max=0.0, n_rb_ge1=0, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.085, cart_vx=0.0, waist_yaw=0.0, total_part_max=0.0,
            tilt_max_deg=3.5, dx_l=0.035, **base,
        )
        r_post_rehit = cm4.cm4_s3_step_reward_np(
            step_t=120, gap_la=0.0, f_la_mean=8.0, f_la_max=12.0, n_la_ge1=10, dwell_l_cur=0,
            gap_rb=0.045, f_rb_mean=0.0, f_rb_max=0.0, n_rb_ge1=0, dwell_r_cur=0, bilat_dwell_cur=0,
            cart_disp=0.085, cart_vx=0.0, waist_yaw=0.0, total_part_max=12.0,
            tilt_max_deg=14.0, dx_l=0.140, **base,
        )
        self.assertGreater(r_post_clean, r_post_rehit + 15.0)

    def test_cm4_s3_warmstart_pin_rejection_and_disposition(self):
        p = cm4.init_cm4_params_np(seed=13)
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM4_S2_FINAL.npz"
            cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm4_cmd_skip", role="FINAL"))
            from types import SimpleNamespace
            with self.assertRaises(RuntimeError) as ctx:
                cm4.load_cm4_s2_init_policy(SimpleNamespace(cm4_init_policy=ck))
            self.assertIn("CM4_INIT_POLICY_PIN", str(ctx.exception))
        rows = [
            dict(mode="CM4_STANCE", survived=True, hold_dwell_L=0, hold_dwell_R=0, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=0.0, pair_RB_peak=0.0, max_fixture_force=0.0, cart_disp_m=0.0),
            dict(mode="CM4_CONTACT_OFF", survived=True, hold_dwell_L=0, hold_dwell_R=0, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=0.0, pair_RB_peak=0.0, max_fixture_force=0.0, cart_disp_m=0.0),
            dict(mode="CM4_LEFT_PUSH", survived=True, hold_dwell_L=31, hold_dwell_R=0, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=10.5, pair_RB_peak=0.0, max_fixture_force=10.5, cart_disp_m=0.075),
            dict(mode="CM4_RIGHT_PUSH", survived=True, hold_dwell_L=0, hold_dwell_R=32, hold_dwell_both=0, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=0.0, pair_RB_peak=9.9, max_fixture_force=9.9, cart_disp_m=0.081),
            dict(mode="CM4_BOTH_PUSH", survived=True, hold_dwell_L=23, hold_dwell_R=31, hold_dwell_both=23, fp_left_controls=0, fp_right_controls=0, pair_LA_peak=8.5, pair_RB_peak=8.5, max_fixture_force=16.0, cart_disp_m=0.085),
        ]
        self.assertEqual(cm4.cm4_cpu_eval_disposition(rows, phase="cm4-s3"), "CM4_S3_BIMANUAL_PUSH_PASS_REVIEW")

    def test_cm4_launcher_status(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            r = subprocess.run(
                ["bash", str(n.ROOT / "research/cmul/launch.sh"), "cm4-s1", "status"],
                capture_output=True, text=True, env=env, check=True,
            )
            self.assertIn(f"iarl_cm4-s1_native_once_{cm4.s1_contract_sha()}", r.stdout)
            self.assertIn("UNCLAIMED", r.stdout)


if __name__ == "__main__":
    unittest.main()
