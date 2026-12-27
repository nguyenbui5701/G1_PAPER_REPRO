"""CPU-only unit tests for CM3 (ContactMimic Whole-Body Residual PPO).

Zero simulator, JAX, GPU, or PPO execution. Validates contracts, observation
symmetry/masking, zero-init identity, residual bounds, ContactMimic rewards,
MJX pyramidal contact decoding (condim=1 and condim=3), GAE termination vs
truncation, checkpoint round-trip, synthetic CPU evaluation loop, and launcher.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from . import cm3
from . import native_eval as n


class CM3ContractAndMathTests(unittest.TestCase):
    def setUp(self):
        self.plan = n.frozen_plan()

    def test_contracts_immutable_and_held(self):
        c1 = cm3.s1_contract()
        c2 = cm3.s2_contract()
        self.assertFalse(c1["runtime_authorized"])
        self.assertFalse(c2["runtime_authorized"])
        self.assertEqual(c1["optimizer_updates"], 0)
        self.assertEqual(c1["training_transitions"], 0)
        self.assertEqual(c1["controls_cap"], 65536)
        self.assertEqual(c2["training_transitions_cap"], 4194304)
        self.assertEqual(c2["optimizer_updates_cap"], 512)
        self.assertEqual(c2["parent_s1_sha256"], cm3.s1_contract_sha())
        self.assertEqual(c1["parent_cm2_r11_sha256"], n.phase_sha("cm2-r11"))
        self.assertEqual(c1["guard"], n.GUARDS["cm2"])
        self.assertEqual(cm3.permission_token("cm3-s1"), "CM3S1_R2_65536_0SGD")
        self.assertEqual(cm3.permission_token("cm3-s2"), "CM3S2_R2_4M_512SGD")
        self.assertNotEqual(cm3.s2_contract_sha(), cm3.FAILED_S2_SLOT_SHA)
        self.assertEqual(c1["supersedes_failed_s2_slot_sha256"], cm3.FAILED_S2_SLOT_SHA)
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(cm3.s1_contract_sha(), launch_txt)
        self.assertIn(cm3.s2_contract_sha(), launch_txt)
        # Ensure historical CM2-R11 and UL2-B-R9 SHAs untouched
        self.assertEqual(n.phase_sha("cm2-r11"), "8725a729e51d5e5e9b58d0cec5d7c55ee5cda77896e53deedeebcf079764893e")
        self.assertEqual(n.phase_sha("ul2b-r9"), "e2cccdc032fd5966e63ad1d59eb559f5e3ca031983a0777580690a7ab923b835")

    def test_obs_contact_command_decoupling_and_masking(self):
        obs103 = np.linspace(-0.5, 0.5, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32)
        std = np.ones(103, dtype=np.float32)
        pelvis = np.array([0.0, 0.0, 0.75])
        hand = np.array([0.20, 0.20, 0.70])
        tgt = np.array([0.26, 0.22, 0.68])
        cue = cm3.schedule_cue(70, active=True)
        self.assertEqual(tuple(cue.tolist()), (1.0, 1.0, 1.0))

        # CONTACT_ON vs CONTACT_OFF at IDENTICAL state & fixture: ONLY c_bar[0] differs!
        o_on = cm3.build_actor_obs_np(obs103, mean, std, [1.0, 0.0], pelvis, np.eye(3), hand, tgt, cue, [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_off = cm3.build_actor_obs_np(obs103, mean, std, [0.0, 0.0], pelvis, np.eye(3), hand, tgt, cue, [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        self.assertEqual(o_on.shape, (117,))
        diff_idx = np.where(np.abs(o_on - o_off) > 0)[0]
        self.assertEqual(diff_idx.tolist(), [103])
        self.assertEqual(float(o_on[103]), 1.0)
        self.assertEqual(float(o_off[103]), 0.0)

        # STANCE masks target geometry & phase cue
        o_st = cm3.build_actor_obs_np(obs103, mean, std, [0.0, 0.0], pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(70, active=False), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0, mask_target=True)
        np.testing.assert_array_equal(o_st[105:114], np.zeros(9, dtype=np.float32))

        # Critic adds 8D privileged state cleanly
        c_obs = cm3.build_critic_obs_np(o_on, 5.0, 0.0, 0.0, 0.0, 0.002, 0.15, 160.0, 165.0)
        self.assertEqual(c_obs.shape, (125,))
        np.testing.assert_array_equal(c_obs[:117], o_on)
        self.assertAlmostEqual(float(c_obs[117]), 0.5, places=6)

    def test_zero_init_identity_and_action_caps(self):
        params = cm3.init_residual_params_np(seed=123)
        obs = np.linspace(-1.0, 1.0, 117, dtype=np.float32)
        mu, ls = cm3.cm3_residual_actor_np(params["policy"], obs)
        np.testing.assert_array_equal(mu, np.zeros(29, dtype=np.float32))
        self.assertTrue(np.all(ls >= cm3.LOG_STD_MIN - 1e-6))
        self.assertTrue(np.all(ls <= cm3.LOG_STD_MAX + 1e-6))

        base_raw = np.linspace(-0.4, 0.4, 29, dtype=np.float32)
        default = np.zeros(29, dtype=np.float32)
        lim = np.tile([-2.0, 2.0], (29, 1))
        t0, eff0, dq0 = cm3.cm3_apply_action_np(base_raw, mu, default, lim)
        np.testing.assert_array_equal(dq0, np.zeros(29, dtype=np.float32))
        np.testing.assert_allclose(t0, 0.5 * base_raw, rtol=0, atol=1e-7)
        np.testing.assert_allclose(eff0, base_raw, rtol=0, atol=1e-6)

        # Extreme latent z saturates cleanly at per-group RES_CAP_RAD
        _, _, dq_hi = cm3.cm3_apply_action_np(base_raw, np.full(29, 10.0, np.float32), default, lim)
        np.testing.assert_allclose(dq_hi[:12], 0.12, atol=1e-5)
        np.testing.assert_allclose(dq_hi[12:15], 0.15, atol=1e-5)
        np.testing.assert_allclose(dq_hi[15:], 0.35, atol=1e-5)

        # Hard joint limit clipping always respected
        tight_lim = np.tile([-0.05, 0.05], (29, 1))
        t_clip, _, _ = cm3.cm3_apply_action_np(base_raw, np.full(29, 5.0, np.float32), default, tight_lim)
        self.assertTrue(np.all((t_clip >= -0.05 - 1e-12) & (t_clip <= 0.05 + 1e-12)))

    def test_contact_following_reward_ordering(self):
        z = np.zeros(29, dtype=np.float32)
        # During CONTACT_ON hold: 10/10 at 5.5N > 5/10 partial > hover 10mm no touch > slam >20N
        r_10 = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 5.5, 6.0, 10, 0.0, 0.0, 0.0, 6.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        r_5 = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.001, 3.0, 4.0, 5, 0.0, 0.0, 0.0, 4.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        r_hov = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.010, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        r_slam = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 22.0, 24.0, 10, 0.0, 0.0, 0.0, 24.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        self.assertGreater(r_10, r_5)
        self.assertGreater(r_5, r_hov)
        self.assertGreater(r_10, r_slam)

        # During CONTACT_OFF: clearance 25mm strongly preferred over touching >= 1N
        r_off_clear = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_OFF, 75, 0.025, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        r_off_touch = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_OFF, 75, 0.0, 2.0, 2.5, 10, 0.0, 0.0, 0.0, 2.5, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        self.assertGreater(r_off_clear - r_off_touch, 15.0)

        # Unwanted / Part B / self-collision heavily penalized
        r_wrong_b = cm3.cm3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 5.5, 6.0, 10, 2.0, 0.0, 0.0, 8.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, z, z)
        self.assertAlmostEqual(r_10 - r_wrong_b, 8.0, places=5)

    def test_mjx_pyramidal_contacts_condim1_and_condim3(self):
        # Geoms: floor=0, lf=1, rf=2, hand=3, part_a=4, part_b=5, thigh=6
        geom = np.array([
            [4, 3],   # active part_A <-> hand (condim=3, adr=0 -> sum 5.0 N)
            [0, 1],   # active floor <-> left_foot (condim=3, adr=4 -> sum 160.0 N)
            [0, 2],   # active floor <-> right_foot (condim=3, adr=8 -> sum 165.0 N)
            [3, 6],   # active self hand <-> thigh (condim=1, adr=12 -> 3.5 N)
            [5, 3],   # inactive part_B <-> hand (dist > margin -> 0.0 N)
            [4, 6],   # active unwanted part_A <-> thigh (condim=3, adr=13 -> sum 2.0 N)
        ], dtype=np.int32)
        adr = np.array([0, 4, 8, 12, 17, 13], dtype=np.int32)
        dim = np.array([3, 3, 3, 1, 3, 3], dtype=np.int32)
        dist = np.array([-0.001, -0.002, -0.002, -0.001, 0.020, -0.001], dtype=np.float32)
        margin = np.zeros(6, dtype=np.float32)
        efc = np.array([
            1.0, 1.5, 1.0, 1.5,          # 0..3: 5.0 N
            40.0, 40.0, 40.0, 40.0,      # 4..7: 160.0 N
            45.0, 40.0, 40.0, 40.0,      # 8..11: 165.0 N
            3.5,                         # 12: 3.5 N (condim=1)
            0.5, 0.5, 0.5, 0.5,          # 13..16: 2.0 N
            9.0, 9.0, 9.0, 9.0,          # 17..20: ignored (dist > margin)
        ], dtype=np.float32)
        pa, pb, tp, unw, sf, fl, fr, sup, ok = cm3.mjx_pyramidal_contacts(
            np, geom, adr, dim, dist, margin, efc, 4, 5, 3, 0, 1, 2
        )
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(pa), 5.0, places=5)
        self.assertAlmostEqual(float(pb), 0.0, places=5)
        self.assertAlmostEqual(float(tp), 7.0, places=5)
        self.assertAlmostEqual(float(unw), 2.0, places=5)
        self.assertAlmostEqual(float(sf), 3.5, places=5)
        self.assertAlmostEqual(float(fl), 160.0, places=5)
        self.assertAlmostEqual(float(fr), 165.0, places=5)
        self.assertEqual(int(sup), 2)

        # Non-finite force in active row trips finite_ok=False
        efc_bad = efc.copy(); efc_bad[1] = np.nan
        *_, ok_bad = cm3.mjx_pyramidal_contacts(np, geom, adr, dim, dist, margin, efc_bad, 4, 5, 3, 0, 1, 2)
        self.assertFalse(bool(ok_bad))

    def test_gae_termination_vs_truncation(self):
        rew = np.ones((4, 2), dtype=np.float32)
        val = np.full((4, 2), 10.0, dtype=np.float32)
        boot = np.full((2,), 10.0, dtype=np.float32)
        term = np.zeros((4, 2), dtype=np.float32)
        trunc = np.zeros((4, 2), dtype=np.float32)
        # Lane 0 terminates at t=1 (zero bootstrap); Lane 1 truncates at t=1 (bootstraps value[2]=10)
        term[1, 0] = 1.0
        trunc[1, 1] = 1.0
        ret, adv = cm3.compute_gae_np(rew, val, boot, term, trunc, gamma=0.9, lam=0.95)
        # At t=1: lane 0 delta = 1 + 0 - 10 = -9; lane 1 delta = 1 + 0.9*10 - 10 = 0
        self.assertAlmostEqual(float(adv[1, 0]), -9.0, places=5)
        self.assertAlmostEqual(float(adv[1, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(ret[1, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(ret[1, 1]), 10.0, places=5)

    def test_checkpoint_save_load_roundtrip_and_mode_assignment(self):
        params = cm3.init_residual_params_np(seed=7)
        params["policy"]["layers"]["2"]["w"][:] = 0.05
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy_CM3_BEST.npz"
            rec = cm3.save_checkpoint_npz(p, params["policy"], dict(role="BEST", rollout=12))
            self.assertGreater(rec["bytes"], 1000)
            loaded, meta = cm3.load_checkpoint_npz(p)
            self.assertEqual(meta["rollout"], 12)
            for i in range(3):
                np.testing.assert_array_equal(loaded["layers"][str(i)]["w"], params["policy"]["layers"][str(i)]["w"])
                np.testing.assert_array_equal(loaded["layers"][str(i)]["b"], params["policy"]["layers"][str(i)]["b"])
            np.testing.assert_array_equal(loaded["log_std"], params["policy"]["log_std"])
        modes = cm3.make_mode_assignment(cm3.N_ENVS)
        self.assertEqual(modes.shape, (cm3.N_ENVS,))
        self.assertEqual([int(np.sum(modes == i)) for i in range(4)], [358, 307, 154, 205])

    def test_synthetic_cpu_eval_loop_and_disposition(self):
        plan = self.plan
        inv = dict(jnt_range=[[-4.0, 4.0]] * 30, jnt_actfrcrange=[[-1000.0, 1000.0]] * 30)
        lim = np.asarray(inv["jnt_range"])[1:]
        eff = np.asarray(inv["jnt_actfrcrange"])[1:, 1]
        default = np.asarray(plan["cm2"]["q_target_nominal"], np.float32)
        lp1 = dict(
            norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
            default=default,
            act=lambda _: np.zeros(29, np.float32),
        )
        pol = cm3.init_residual_params_np(seed=9)["policy"]
        center_a = np.asarray(plan["cm2"]["fixture"]["center_A_m"], float)
        sens = dict(linvel=[0.0, 0.0, 0.0], gyro=[0.0, 0.0, 0.0], imu_matrix=np.eye(3).ravel().tolist())

        def make_data(_):
            return NS(
                qpos=np.asarray(plan["cm2"]["qpos_reset"], float).copy(),
                qvel=np.zeros(35, float),
                ctrl=np.zeros(29, float),
                time=0.0,
                qfrc_actuator=np.zeros(35, float),
                geom_xpos=center_a[None, :].copy(),
                geom_xmat=np.eye(3).reshape(1, 9).copy(),
                site_xpos=np.array([[0.0, 0.0, 0.75]]),
            )

        def step(_m, d):
            d.time += 0.002

        mj = NS(
            MjData=make_data, mj_forward=lambda *_: None, mj_step=step,
            mj_name2id=lambda *_: 0, mjtObj=NS(mjOBJ_GEOM=1, mjOBJ_SITE=2),
            mj_objectVelocity=lambda *_: None,
        )

        def fake_compile(_args, _plan, ep, *, presence=True, fixture_offset=(0.0, 0.0, 0.0)):
            n.write_new(ep / "compiled.json", dict(solver_iterations=50, solver_ls_iterations=20, presence=presence))
            return mj, NS(), {}, {}, {}, 0, lim, eff

        # Simulate passing contacts in CONTACT_ON/WRONG_PART during hold [64, 96) and 0 in OFF
        def fake_contacts(_mj, _m, data, parts, _h, _f, _fl):
            k_approx = int(round(data.time / 0.02))
            is_on_hold = (64 <= k_approx < 96) and bool(parts)
            fa = 5.0 if is_on_hold else 0.0
            recs = [dict(geom1="floor", geom2="left_foot", normal_N=160.0), dict(geom1="floor", geom2="right_foot", normal_N=160.0)]
            if fa > 0.0:
                recs.append(dict(geom1="cm2_part_A", geom2="left_hand_collision", normal_N=fa))
            return {"A": fa, "B": 0.0}, fa, 0.0, 2, 0.0, recs

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(cm3, "cm3_compile_cpu_eval", side_effect=fake_compile), \
             mock.patch.object(n, "cm_sensors", return_value=sens), \
             mock.patch.object(n, "cm_contacts", side_effect=fake_contacts):
            rows = []
            for i, spec in enumerate(cm3.CPU_EVAL_MODES[:5]):
                ep = Path(td) / f"ep_{i}"
                ep.mkdir()
                # Override parts non-empty ONLY for CONTACT_ON / WRONG_PART to simulate clean OFF separation
                def _comp(_a, _p, ep_, *, presence=True, fixture_offset=(0.0, 0.0, 0.0), s=spec):
                    n.write_new(ep_ / "compiled.json", dict(solver_iterations=50, solver_ls_iterations=20))
                    parts_d = {1: "A"} if s[0] in ("CM3_CONTACT_ON", "CM3_WRONG_PART") else {}
                    return mj, NS(), parts_d, {}, {}, 0, lim, eff
                with mock.patch.object(cm3, "cm3_compile_cpu_eval", side_effect=_comp):
                    rows.append(cm3.run_cpu_eval_episode(NS(), plan, ep, lp1, pol, spec))
            self.assertEqual(rows[3]["trace_sha256"], rows[4]["trace_sha256"])
            self.assertTrue(rows[3]["contact_gate"])
            self.assertFalse(rows[4]["contact_gate"])
            self.assertEqual(rows[2]["false_positive_controls"], 0)
            self.assertEqual(cm3.cpu_eval_disposition(rows), "CM3_S2_CONTACT_PASS_REVIEW")
            # Any false positive in OFF flips disposition to HOLD
            bad_rows = [dict(r) for r in rows]
            bad_rows[2]["false_positive_controls"] = 1
            self.assertEqual(cm3.cpu_eval_disposition(bad_rows), "HOLD_CM3_CONTACT_PPO")

    def test_load_lp1_raw_exact_npz_schema(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy_0058097664.npz"
            rng = np.random.default_rng(42)
            # Test 5-layer LP1 schema (mean_state, std_state, policy__hidden_0..4__kernel/bias)
            widths = (103, 64, 64, 64, 32, 58)
            arrays = dict(
                mean_state=np.zeros(103, dtype=np.float32),
                std_state=np.ones(103, dtype=np.float32),
            )
            for i, (din, dout) in enumerate(zip(widths, widths[1:])):
                arrays[f"policy__hidden_{i}__kernel"] = (rng.standard_normal((din, dout)) * 0.05).astype(np.float32)
                arrays[f"policy__hidden_{i}__bias"] = np.zeros(dout, dtype=np.float32)
            np.savez(p, **arrays)
            raw = p.read_bytes()
            fake_pin = dict(n.CM_LP1_PIN, bytes=len(raw), sha256=n.h.sha(raw))
            fake_plan = (dict(default_pose=np.zeros(29, dtype=np.float32)), {})
            with mock.patch.dict(n.CM_LP1_PIN, fake_pin), mock.patch.object(n.h, "r38_plan", return_value=fake_plan):
                mat = cm3._load_lp1_raw(NS(lp1_policy=p, d1=Path(td)))
            self.assertEqual(len(mat["layers"]), 5)
            self.assertEqual(mat["norm"]["mean"]["state"].shape, (103,))
            self.assertEqual(mat["norm"]["std"]["state"].shape, (103,))
            self.assertEqual(mat["default"].shape, (29,))
            out = mat["act"](np.zeros(103, dtype=np.float32))
            self.assertEqual(out.shape, (29,))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_launcher_cm3_routes_and_status(self):
        launcher = n.ROOT / "research/cmul/launch.sh"
        with tempfile.TemporaryDirectory() as td:
            for phase in ("cm3-s1", "cm3-s2", "cm3-s3", "cm3-s4"):
                out = subprocess.check_output(
                    ["bash", str(launcher), phase, "status"],
                    env=dict(os.environ, CMUL_STORAGE=td),
                    text=True,
                )
                self.assertIn(cm3.phase_sha(phase), out)
                self.assertIn("UNCLAIMED", out)

    def test_s3_contract_and_historical_pins(self):
        c3 = cm3.s3_contract()
        self.assertFalse(c3["runtime_authorized"])
        self.assertEqual(c3["arch"], "cm3_s3_cmd_skip")
        self.assertEqual(c3["actor_obs_dim"], 120)
        self.assertEqual(c3["critic_obs_dim"], 128)
        self.assertEqual(c3["cmd_skip_dim"], 17)
        self.assertEqual(c3["training_transitions_cap"], 5242880)
        self.assertEqual(c3["optimizer_updates_cap"], 2560)
        self.assertEqual(c3["mjx_solver_iterations"], 8)
        self.assertEqual(c3["mjx_solver_ls_iterations"], 8)
        self.assertEqual(c3["reward_scale"], 0.02)
        self.assertTrue(c3["separate_actor_critic_opt"])
        self.assertEqual(c3["parent_s2_sha256"], cm3.s2_contract_sha())
        self.assertEqual(c3["s2_r2_archive_sha256"], cm3.S2_R2_ARCHIVE_SHA)
        self.assertEqual(cm3.permission_token("cm3-s3"), "CM3S3_5M_2560SGD")
        # Historical S1/S2/CM2-R11/UL2B-R9 pins immutable
        self.assertEqual(cm3.s1_contract_sha(), "a73213aeb434737e5113b96c1f80aec4d3992900a03445ae3b125fa6f82ef347")
        self.assertEqual(cm3.s2_contract_sha(), "40d95883310a2aa69e1a023f8f301647c282a1be4aa05aeb542e9782284a7e11")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(cm3.s3_contract_sha(), launch_txt)
        modes_s3 = cm3.make_mode_assignment(cm3.N_ENVS, fractions=cm3.S3_MODE_FRACTIONS)
        self.assertEqual([int(np.sum(modes_s3 == i)) for i in range(4)], [358, 256, 154, 256])

    def test_s3_time_varying_obs_and_cmd_skip_decoupling(self):
        obs103 = np.linspace(-0.5, 0.5, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32)
        std = np.ones(103, dtype=np.float32)
        pelvis = np.array([0.0, 0.0, 0.75])
        hand = np.array([0.20, 0.20, 0.70])
        tgt = np.array([0.26, 0.22, 0.68])

        # Time-varying c_bar_t: [0,0] before hold (t=10) & after hold (t=100), [1,0] during hold (t=70)
        o_on_10 = cm3.build_s3_actor_obs_np(obs103, mean, std, True, 10, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(10, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_on_70 = cm3.build_s3_actor_obs_np(obs103, mean, std, True, 70, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(70, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_on_100 = cm3.build_s3_actor_obs_np(obs103, mean, std, True, 100, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(100, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_off_70 = cm3.build_s3_actor_obs_np(obs103, mean, std, False, 70, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(70, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        self.assertEqual(o_on_70.shape, (120,))
        self.assertEqual(float(o_on_10[103]), 0.0)
        self.assertEqual(float(o_on_10[105]), 1.0)
        self.assertEqual(float(o_on_70[103]), 1.0)
        self.assertEqual(float(o_on_70[105]), 1.0)
        self.assertEqual(float(o_on_100[103]), 0.0)
        # ON vs OFF at t=70 differ ONLY on c_bar_a (idx 103) and mode_intent (idx 105)
        diff_idx = np.where(np.abs(o_on_70 - o_off_70) > 0)[0]
        self.assertEqual(diff_idx.tolist(), [103, 105])
        # Explicit clock at indices 118, 119 sums to 1.0
        self.assertAlmostEqual(float(o_on_70[118]), 70.0 / 128.0, places=6)
        self.assertAlmostEqual(float(o_on_70[119]), 58.0 / 128.0, places=6)
        # Critic obs = 128D
        c_obs = cm3.build_critic_obs_np(o_on_70, 5.5, 0.0, 0.0, 0.0, 0.0, 0.15, 160.0, 165.0)
        self.assertEqual(c_obs.shape, (128,))

        # Zero-init command-skip actor produces exact 0 residual, and skip weight immediately decouples ON vs OFF
        params = cm3.init_s3_params_np(seed=26021803)
        mu0, ls0 = cm3.cm3_s3_actor_np(params["policy"], o_on_70)
        np.testing.assert_array_equal(mu0, np.zeros(29, dtype=np.float32))
        self.assertTrue(np.all((ls0 >= cm3.S3_LOG_STD_MIN - 1e-6) & (ls0 <= cm3.S3_LOG_STD_MAX + 1e-6)))
        # Set skip weight on mode_intent (cmd index 2 -> layer 2 row 64+2=66) for left_shoulder_pitch (col 15)
        params["policy"]["layers"]["2"]["w"][64 + 2, 15] = -0.25
        mu_on, _ = cm3.cm3_s3_actor_np(params["policy"], o_on_70)
        mu_off, _ = cm3.cm3_s3_actor_np(params["policy"], o_off_70)
        self.assertAlmostEqual(float(mu_on[15]), -0.25, places=6)
        self.assertAlmostEqual(float(mu_off[15]), 0.0, places=6)

        # Action caps match S3_RES_CAP_RAD (0.15 legs, 0.18 waist, 0.40 arms)
        base_raw = np.zeros(29, dtype=np.float32)
        lim = np.tile([-2.0, 2.0], (29, 1))
        _, _, dq_hi = cm3.cm3_apply_action_np(base_raw, np.full(29, 10.0, np.float32), base_raw, lim, res_cap=cm3.S3_RES_CAP_RAD)
        np.testing.assert_allclose(dq_hi[:12], 0.15, atol=1e-5)
        np.testing.assert_allclose(dq_hi[12:15], 0.18, atol=1e-5)
        np.testing.assert_allclose(dq_hi[15:], 0.40, atol=1e-5)

    def test_s3_dense_reward_finite_horizon_gae_and_ev(self):
        z = np.zeros(29, dtype=np.float32)
        # Strong dense approach gradient at large 75mm -> 55mm gap (fixing S2 flat exp gradient)
        r_app_75 = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 40, 0.075, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_app_55 = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 40, 0.055, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        self.assertGreater(r_app_55 - r_app_75, 0.5)

        # Hold ordering: dwell 12 > dwell 1 > partial 5/10 > hover 10mm > slam 22N
        r_d12 = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 5.5, 6.0, 10, 12, 0.0, 0.0, 0.0, 6.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_d1 = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 5.5, 6.0, 10, 1, 0.0, 0.0, 0.0, 6.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_part = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.001, 3.0, 4.0, 5, 0, 0.0, 0.0, 0.0, 4.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_hov = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.010, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_slam = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 22.0, 24.0, 10, 1, 0.0, 0.0, 0.0, 24.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        self.assertGreater(r_d12, r_d1)
        self.assertGreater(r_d1, r_part)
        self.assertGreater(r_part, r_hov)
        self.assertGreater(r_d1, r_slam)

        # OFF clearance strongly beats OFF touch without excessive -16 spike
        r_off_c = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_OFF, 75, 0.025, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_off_t = cm3.cm3_s3_step_reward_np(cm3.MODE_CONTACT_OFF, 75, 0.0, 2.0, 2.5, 10, 0, 0.0, 0.0, 0.0, 2.5, 2, 0.005, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        self.assertAlmostEqual(r_off_c - r_off_t, 9.5, places=5)

        # Finite-horizon GAE: horizon end (trunc=1) pins ret[T-1]=r[T-1] (zero OOD V(s_128)); mid-episode cutoff (done=0) bootstraps boot_v
        rew = np.ones((3, 2), dtype=np.float32)
        val = np.full((3, 2), 5.0, dtype=np.float32)
        boot = np.full((2,), 8.0, dtype=np.float32)
        term = np.zeros((3, 2), dtype=np.float32)
        trunc = np.zeros((3, 2), dtype=np.float32)
        trunc[2, 0] = 1.0  # lane 0 ends at finite horizon; lane 1 is mid-episode cutoff
        ret, adv = cm3.compute_gae_np(rew, val, boot, term, trunc, gamma=0.9, lam=0.95, finite_horizon=True)
        self.assertAlmostEqual(float(ret[2, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(ret[2, 1]), 1.0 + 0.9 * 8.0, places=5)
        # Explained variance sanity
        self.assertAlmostEqual(cm3.explained_variance_np([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0, places=6)
        self.assertAlmostEqual(cm3.explained_variance_np([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]), 0.0, places=6)

    def test_s3_checkpoint_roundtrip_and_synthetic_cpu_eval(self):
        params = cm3.init_s3_params_np(seed=99)
        params["policy"]["layers"]["2"]["w"][64 + 2, 15] = -0.15
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy_CM3_S3_BEST.npz"
            rec = cm3.save_checkpoint_npz(p, params["policy"], dict(arch="cm3_s3_cmd_skip", role="BEST", rollout=20))
            self.assertGreater(rec["bytes"], 1000)
            loaded, meta = cm3.load_checkpoint_npz(p)
            self.assertEqual(meta["arch"], "cm3_s3_cmd_skip")
            for i in range(3):
                np.testing.assert_array_equal(loaded["layers"][str(i)]["w"], params["policy"]["layers"][str(i)]["w"])
                np.testing.assert_array_equal(loaded["layers"][str(i)]["b"], params["policy"]["layers"][str(i)]["b"])

            # Synthetic 5-mode S3 CPU eval loop & disposition
            plan = self.plan
            lim = np.asarray([[-4.0, 4.0]] * 29)
            eff = np.asarray([1000.0] * 29)
            default = np.asarray(plan["cm2"]["q_target_nominal"], np.float32)
            lp1 = dict(
                norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
                default=default,
                act=lambda _: np.zeros(29, np.float32),
            )
            center_a = np.asarray(plan["cm2"]["fixture"]["center_A_m"], float)
            sens = dict(linvel=[0.0, 0.0, 0.0], gyro=[0.0, 0.0, 0.0], imu_matrix=np.eye(3).ravel().tolist())
            mj = NS(
                MjData=lambda _: NS(
                    qpos=np.asarray(plan["cm2"]["qpos_reset"], float).copy(),
                    qvel=np.zeros(35, float), ctrl=np.zeros(29, float), time=0.0,
                    qfrc_actuator=np.zeros(35, float), geom_xpos=center_a[None, :].copy(),
                    geom_xmat=np.eye(3).reshape(1, 9).copy(), site_xpos=np.array([[0.0, 0.0, 0.75]]),
                ),
                mj_forward=lambda *_: None,
                mj_step=lambda _m, d: setattr(d, "time", d.time + 0.002),
                mj_name2id=lambda *_: 0,
                mjtObj=NS(mjOBJ_GEOM=1, mjOBJ_SITE=2),
                mj_objectVelocity=lambda *_: None,
            )

            def fake_contacts(_mj, _m, data, parts, _h, _f, _fl):
                k_approx = int(round(data.time / 0.02))
                fa = 5.5 if (64 <= k_approx < 96) and bool(parts) else 0.0
                recs = [dict(geom1="floor", geom2="left_foot", normal_N=160.0), dict(geom1="floor", geom2="right_foot", normal_N=160.0)]
                if fa > 0.0:
                    recs.append(dict(geom1="cm2_part_A", geom2="left_hand_collision", normal_N=fa))
                return {"A": fa, "B": 0.0}, fa, 0.0, 2, 0.0, recs

            with mock.patch.object(n, "cm_sensors", return_value=sens), \
                 mock.patch.object(n, "cm_contacts", side_effect=fake_contacts):
                rows = []
                for idx_e, spec in enumerate(cm3.S3_CPU_EVAL_MODES[:5]):
                    ep = Path(td) / f"s3_ep_{idx_e}"
                    ep.mkdir()
                    def _comp(_a, _p, ep_, *, presence=True, fixture_offset=(0.0, 0.0, 0.0), s=spec):
                        n.write_new(ep_ / "compiled.json", dict(solver_iterations=50, solver_ls_iterations=20))
                        parts_d = {1: "A"} if s[0] in ("CM3_CONTACT_ON", "CM3_WRONG_PART") else {}
                        return mj, NS(), parts_d, {}, {}, 0, lim, eff
                    with mock.patch.object(cm3, "cm3_compile_cpu_eval", side_effect=_comp):
                        rows.append(cm3.run_cpu_eval_episode(NS(), plan, ep, lp1, loaded, spec, s3=True))
                self.assertEqual(rows[3]["trace_sha256"], rows[4]["trace_sha256"])
                self.assertTrue(rows[3]["contact_gate"])
                self.assertFalse(rows[4]["contact_gate"])
                self.assertEqual(rows[2]["false_positive_controls"], 0)
                self.assertEqual(cm3.cpu_eval_disposition(rows, pass_label="CM3_S3_CONTACT_PASS_REVIEW"), "CM3_S3_CONTACT_PASS_REVIEW")

    def test_s4_contract_and_historical_pins(self):
        c4 = cm3.s4_contract()
        self.assertFalse(c4["runtime_authorized"])
        self.assertEqual(c4["arch"], "cm3_s4_cmd_skip")
        self.assertEqual(c4["actor_obs_dim"], 121)
        self.assertEqual(c4["critic_obs_dim"], 129)
        self.assertEqual(c4["cmd_skip_dim"], 18)
        self.assertEqual(c4["res_ema_beta"], 0.40)
        self.assertTrue(c4["fall_only_training_termination"])
        self.assertEqual(c4["perturb_x_range_m"], [-0.028, 0.025])
        self.assertEqual(c4["training_transitions_cap"], 7864320)
        self.assertEqual(c4["optimizer_updates_cap"], 3840)
        self.assertEqual(c4["entropy_coef"], 0.0005)
        self.assertEqual(c4["parent_s3_sha256"], cm3.s3_contract_sha())
        self.assertEqual(c4["s3_archive_sha256"], cm3.S3_ARCHIVE_SHA)
        self.assertEqual(cm3.permission_token("cm3-s4"), "CM3S4_7M_3840SGD")
        # Historical S1/S2/S3 pins immutable
        self.assertEqual(cm3.s1_contract_sha(), "a73213aeb434737e5113b96c1f80aec4d3992900a03445ae3b125fa6f82ef347")
        self.assertEqual(cm3.s2_contract_sha(), "40d95883310a2aa69e1a023f8f301647c282a1be4aa05aeb542e9782284a7e11")
        self.assertEqual(cm3.s3_contract_sha(), "1cf0db621ee7f5cb7e59a41d1135bc9519312dc3dacf848c9d543beb21b5e65b")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(cm3.s4_contract_sha(), launch_txt)

    def test_s4_obs_on_approach_alpha_ema_and_reward_landscape(self):
        obs103 = np.linspace(-0.5, 0.5, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32)
        std = np.ones(103, dtype=np.float32)
        pelvis = np.array([0.0, 0.0, 0.75])
        hand = np.array([0.20, 0.20, 0.70])
        tgt = np.array([0.26, 0.22, 0.68])

        # ON approach alpha: 0 at t=10, ramps 0->1 over [16,56), 1 at t=56..95, strictly 0 in OFF
        self.assertEqual(cm3.s4_approach_alpha(10, True), 0.0)
        self.assertGreater(cm3.s4_approach_alpha(35, True), 0.4)
        self.assertEqual(cm3.s4_approach_alpha(56, True), 1.0)
        self.assertEqual(cm3.s4_approach_alpha(70, False), 0.0)

        o_on_40 = cm3.build_s4_actor_obs_np(obs103, mean, std, True, 40, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(40, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_off_40 = cm3.build_s4_actor_obs_np(obs103, mean, std, False, 40, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(40, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_on_70 = cm3.build_s4_actor_obs_np(obs103, mean, std, True, 70, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(70, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        o_off_70 = cm3.build_s4_actor_obs_np(obs103, mean, std, False, 70, pelvis, np.eye(3), hand, tgt, cm3.schedule_cue(70, True), [0.0, 0.0], 0.0, [0.0, 0.0], 0.0)
        self.assertEqual(o_on_70.shape, (121,))
        # At t=40 (approach), ON vs OFF differ ONLY on mode_intent (105) and on_approach_alpha (106)
        self.assertEqual(np.where(np.abs(o_on_40 - o_off_40) > 0)[0].tolist(), [105, 106])
        # At t=70 (hold), ON vs OFF differ ONLY on c_bar_a (103), mode_intent (105), on_approach_alpha (106)
        self.assertEqual(np.where(np.abs(o_on_70 - o_off_70) > 0)[0].tolist(), [103, 105, 106])
        self.assertEqual(cm3.build_critic_obs_np(o_on_70, 5.5, 0.0, 0.0, 0.0, 0.0, 0.15, 160.0, 165.0).shape, (129,))

        # Zero-init + causal EMA smoothing parity
        params = cm3.init_s4_params_np(seed=26021804)
        mu0, ls0 = cm3.cm3_s4_actor_np(params["policy"], o_on_70)
        np.testing.assert_array_equal(mu0, np.zeros(29, dtype=np.float32))
        self.assertTrue(np.all((ls0 >= cm3.S4_LOG_STD_MIN - 1e-6) & (ls0 <= cm3.S4_LOG_STD_MAX + 1e-6)))
        base_raw = np.zeros(29, dtype=np.float32)
        lim = np.tile([-2.0, 2.0], (29, 1))
        _, _, dq1 = cm3.cm3_apply_action_np(base_raw, np.full(29, 10.0, np.float32), base_raw, lim, res_cap=cm3.S4_RES_CAP_RAD, prev_dq=np.zeros(29, np.float32), ema_beta=cm3.S4_RES_EMA_BETA)
        np.testing.assert_allclose(dq1[15:22], 0.40 * 0.40, atol=1e-5)
        np.testing.assert_allclose(dq1[22:], 0.40 * 0.25, atol=1e-5)

        # Monotonic S4 contact landscape: hover 20mm < hover 5mm < kiss 0.3N < partial 1.5N < steady 5.5N dwell >> over-cap 22N >> slam 40N
        z = np.zeros(29, dtype=np.float32)
        r_hov20 = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.020, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_hov5 = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.005, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_kiss = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 0.3, 0.5, 0, 0, 0.0, 0.0, 0.0, 0.5, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_part = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 1.5, 2.0, 5, 0, 0.0, 0.0, 0.0, 2.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_good = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 5.5, 6.0, 10, 10, 0.0, 0.0, 0.0, 6.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_over22 = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 18.0, 22.0, 10, 1, 0.0, 0.0, 0.0, 22.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_slam40 = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 75, 0.0, 30.0, 40.0, 10, 1, 0.0, 0.0, 0.0, 40.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        self.assertLess(r_hov20, r_hov5)
        self.assertLess(r_hov5, r_kiss)
        self.assertLess(r_kiss, r_part)
        self.assertLess(r_part, r_good)
        self.assertGreater(r_good, r_over22)
        self.assertGreater(r_hov5, r_over22)
        self.assertGreater(r_over22, r_slam40)
        # Release grace at t=97 has no early-touch penalty vs t=105
        r_rel97 = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 97, 0.0, 1.0, 1.0, 5, 0, 0.0, 0.0, 0.0, 1.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        r_rel105 = cm3.cm3_s4_step_reward_np(cm3.MODE_CONTACT_ON, 105, 0.0, 1.0, 1.0, 5, 0, 0.0, 0.0, 0.0, 1.0, 2, 0.004, 0.75, 2.0, 0.0, 0.0, 0.0, 0.0, z, z)
        self.assertAlmostEqual(r_rel97 - r_rel105, 2.0, places=5)

    def test_s4_checkpoint_roundtrip_and_synthetic_cpu_eval(self):
        params = cm3.init_s4_params_np(seed=104)
        params["policy"]["layers"]["2"]["w"][64 + 3, 15] = -0.20  # on_approach_alpha skip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy_CM3_S4_BEST.npz"
            rec = cm3.save_checkpoint_npz(p, params["policy"], dict(arch="cm3_s4_cmd_skip", role="BEST", rollout=45))
            self.assertGreater(rec["bytes"], 1000)
            loaded, meta = cm3.load_checkpoint_npz(p)
            self.assertEqual(meta["arch"], "cm3_s4_cmd_skip")
            for i in range(3):
                np.testing.assert_array_equal(loaded["layers"][str(i)]["w"], params["policy"]["layers"][str(i)]["w"])
                np.testing.assert_array_equal(loaded["layers"][str(i)]["b"], params["policy"]["layers"][str(i)]["b"])

            plan = self.plan
            lim = np.asarray([[-4.0, 4.0]] * 29)
            eff = np.asarray([1000.0] * 29)
            default = np.asarray(plan["cm2"]["q_target_nominal"], np.float32)
            lp1 = dict(
                norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
                default=default, act=lambda _: np.zeros(29, np.float32),
            )
            center_a = np.asarray(plan["cm2"]["fixture"]["center_A_m"], float)
            sens = dict(linvel=[0.0, 0.0, 0.0], gyro=[0.0, 0.0, 0.0], imu_matrix=np.eye(3).ravel().tolist())
            mj = NS(
                MjData=lambda _: NS(
                    qpos=np.asarray(plan["cm2"]["qpos_reset"], float).copy(),
                    qvel=np.zeros(35, float), ctrl=np.zeros(29, float), time=0.0,
                    qfrc_actuator=np.zeros(35, float), geom_xpos=center_a[None, :].copy(),
                    geom_xmat=np.eye(3).reshape(1, 9).copy(), site_xpos=np.array([[0.0, 0.0, 0.75]]),
                ),
                mj_forward=lambda *_: None,
                mj_step=lambda _m, d: setattr(d, "time", d.time + 0.002),
                mj_name2id=lambda *_: 0,
                mjtObj=NS(mjOBJ_GEOM=1, mjOBJ_SITE=2),
                mj_objectVelocity=lambda *_: None,
            )

            def fake_contacts(_mj, _m, data, parts, _h, _f, _fl):
                k_approx = int(round(data.time / 0.02))
                fa = 5.5 if (64 <= k_approx < 96) and bool(parts) else 0.0
                recs = [dict(geom1="floor", geom2="left_foot", normal_N=160.0), dict(geom1="floor", geom2="right_foot", normal_N=160.0)]
                if fa > 0.0:
                    recs.append(dict(geom1="cm2_part_A", geom2="left_hand_collision", normal_N=fa))
                return {"A": fa, "B": 0.0}, fa, 0.0, 2, 0.0, recs

            with mock.patch.object(n, "cm_sensors", return_value=sens), \
                 mock.patch.object(n, "cm_contacts", side_effect=fake_contacts):
                rows = []
                for idx_e, spec in enumerate(cm3.S3_CPU_EVAL_MODES[:5]):
                    ep = Path(td) / f"s4_ep_{idx_e}"
                    ep.mkdir()
                    def _comp(_a, _p, ep_, *, presence=True, fixture_offset=(0.0, 0.0, 0.0), s=spec):
                        n.write_new(ep_ / "compiled.json", dict(solver_iterations=50, solver_ls_iterations=20))
                        parts_d = {1: "A"} if s[0] in ("CM3_CONTACT_ON", "CM3_WRONG_PART") else {}
                        return mj, NS(), parts_d, {}, {}, 0, lim, eff
                    with mock.patch.object(cm3, "cm3_compile_cpu_eval", side_effect=_comp):
                        rows.append(cm3.run_cpu_eval_episode(NS(), plan, ep, lp1, loaded, spec, s4=True))
                self.assertEqual(rows[3]["trace_sha256"], rows[4]["trace_sha256"])
                self.assertTrue(rows[3]["contact_gate"])
                self.assertFalse(rows[4]["contact_gate"])
                self.assertEqual(rows[2]["false_positive_controls"], 0)
                self.assertEqual(cm3.cpu_eval_disposition(rows, pass_label="CM3_S4_CONTACT_PASS_REVIEW"), "CM3_S4_CONTACT_PASS_REVIEW")


if __name__ == "__main__":
    unittest.main()
