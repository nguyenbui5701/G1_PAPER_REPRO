"""Pure-CPU unit tests for ContactMimic Paper Verification Suite (§4.2/4.4/4.5/4.6)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import native_eval as n


class CM4PaperEvalUnitTests(unittest.TestCase):
    def test_contracts_pins_and_launcher(self):
        c_p = cm4exp.probe_contract()
        c_b = cm4exp.bm_contract()
        c_n = cm4exp.noaug_contract()
        self.assertFalse(c_p["runtime_authorized"])
        self.assertFalse(c_b["runtime_authorized"])
        self.assertFalse(c_n["runtime_authorized"])
        self.assertEqual(c_p["optimizer_updates_cap"], 0)
        self.assertEqual(c_p["policy_pin"]["sha256"], "d4ad5286b6cdbed4da0e8026e0d9cab870934d31b63fd8c4668e01e9c3e0b78f")
        self.assertFalse(c_b["contact_conditioning_enabled"])
        self.assertFalse(c_b["contact_reward_enabled"])
        self.assertFalse(c_n["data_augmentation_enabled"])
        self.assertEqual(c_n["critic_warmup_rollouts"], 0)
        self.assertIsNone(c_n["init_policy_pin"])
        # Frozen CM4 contracts strictly untouched
        self.assertEqual(cm4.s1_contract_sha(), "d630b277bb3775bed8eecf5a966c1703024252748e3eee0520e12fda340a59fa")
        self.assertEqual(cm4.s2_contract_sha(), "bd947e9a986ad4580ba9910107f754e026cf61b17b2d08ff700ea7ca247e3641")
        self.assertEqual(cm4.s3_contract_sha(), "aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389")

        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        for ph, tok in (
            ("cm4-probe", "CM4_PROBE_0SGD"),
            ("cm4-bm", "CM4_BM_R2_5M_2560SGD"),
            ("cm4-noaug", "CM4_NOAUG_5M_2560SGD"),
        ):
            sha = cm4exp.phase_sha(ph)
            self.assertIn(sha, launch_txt)
            self.assertIn(tok, launch_txt)
            with tempfile.TemporaryDirectory() as td:
                env = dict(os.environ, CMUL_STORAGE=td)
                r = subprocess.run(
                    ["bash", str(n.ROOT / "research/cmul/launch.sh"), ph, "status"],
                    capture_output=True, text=True, env=env, check=True,
                )
                self.assertIn(f"iarl_{ph}_native_once_{sha}", r.stdout)
                self.assertIn("UNCLAIMED", r.stdout)

    def test_hidden_forward_parity_and_bm_masking(self):
        p = cm4.init_cm4_params_np(seed=17)
        rng = np.random.default_rng(17)
        p["policy"]["layers"]["2"]["w"] = rng.normal(0.0, 0.1, size=p["policy"]["layers"]["2"]["w"].shape).astype(np.float32)
        obs = rng.normal(0.0, 0.5, size=(131,)).astype(np.float32)
        obs[103:107] = [1.0, 1.0, 1.0, 1.0]
        mu1, ls1 = cm4.cm4_actor_np(p["policy"], obs)
        mu2, ls2, h0, h1 = cm4exp.cm4_actor_with_hidden_np(p["policy"], obs)
        np.testing.assert_allclose(mu1, mu2, atol=1e-6)
        np.testing.assert_allclose(ls1, ls2, atol=1e-6)
        self.assertEqual(h0.shape, (192,))
        self.assertEqual(h1.shape, (96,))
        bm_obs = cm4exp.mask_bm_actor_obs_np(obs)
        np.testing.assert_array_equal(bm_obs[103:107], np.zeros(4, dtype=np.float32))
        np.testing.assert_array_equal(bm_obs[:103], obs[:103])
        np.testing.assert_array_equal(bm_obs[107:], obs[107:])

    def test_ablation_specs_and_bm_reward_has_zero_contact_term(self):
        m_bm, il_b, ir_b, op_b = cm4exp.make_ablation_env_specs(1024, kind="bm")
        self.assertTrue(bool(np.all(il_b == 1) and np.all(ir_b == 1) and np.all(op_b == 1)))
        self.assertEqual(int(np.sum(m_bm == cm4.MODE_OFF)), 0)
        m_na, il_n, ir_n, op_n = cm4exp.make_ablation_env_specs(1024, kind="noaug")
        self.assertEqual(int(np.sum(m_na == cm4.MODE_OFF)), 0)
        self.assertEqual(int(np.sum(m_na == cm4.MODE_NO_OBJECT)), 0)
        self.assertEqual(int(np.sum(m_na == cm4.MODE_PERTURBED_MULTI)), 0)
        self.assertTrue(bool(np.all(op_n == 1)))
        # BM reward must depend on gap (closer > farther) and NOT reward contact force within cap
        dq0 = np.zeros(29, dtype=np.float32)
        kw = dict(
            step_t=80, unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.004,
            root_z_min=0.75, tilt_max_deg=3.0, jnt_ex_max=0.0, dx_l=0.0, dy_l=0.0, dyaw=0.0,
            delta_q=dq0, prev_delta_q=dq0,
        )
        r_close_0N = cm4exp.cm4_bm_step_reward_np(gap_la=0.002, gap_rb=0.002, f_la_max=0.0, f_rb_max=0.0, total_part_max=0.0, **kw)
        r_close_8N = cm4exp.cm4_bm_step_reward_np(gap_la=0.002, gap_rb=0.002, f_la_max=8.0, f_rb_max=8.0, total_part_max=16.0, **kw)
        r_far_0N = cm4exp.cm4_bm_step_reward_np(gap_la=0.060, gap_rb=0.060, f_la_max=0.0, f_rb_max=0.0, total_part_max=0.0, **kw)
        self.assertAlmostEqual(r_close_0N, r_close_8N, places=6)
        self.assertGreater(r_close_0N, r_far_0N + 4.0)

    def test_linear_probe_episode_grouped_f1(self):
        rng = np.random.default_rng(123)
        eps = []
        # 2 episodes per stratum (OFF, LEFT, RIGHT, BOTH) -> stratified split puts 1 per stratum in train & test
        strata = [(0, 0), (0, 0), (1, 0), (1, 0), (0, 1), (0, 1), (1, 1), (1, 1)]
        for i, (has_l, has_r) in enumerate(strata):
            T = 128
            gtL = np.zeros(T, dtype=np.int32)
            gtR = np.zeros(T, dtype=np.int32)
            if has_l: gtL[64:96] = 1
            if has_r: gtR[64:96] = 1
            obs = rng.normal(0.0, 0.3, size=(T, 131)).astype(np.float32)
            obs[:, 10] += 2.5 * gtL
            obs[:, 11] += 2.5 * gtR
            h0 = rng.normal(0.0, 0.2, size=(T, 192)).astype(np.float32)
            h0[:, 0] += 3.0 * gtL; h0[:, 1] += 3.0 * gtR
            h1 = rng.normal(0.0, 0.2, size=(T, 96)).astype(np.float32)
            h1[:, 0] += 3.5 * gtL; h1[:, 1] += 3.5 * gtR
            # Shifted ref label so learned probe strictly beats ref_label
            refL = np.roll(gtL, 6); refR = np.roll(gtR, 6)
            eps.append(dict(
                mode=f"ep_{i}", obs_131=obs, h0_192=h0, h1_96=h1,
                ref_L=refL, ref_R=refR, gt_L=gtL, gt_R=gtR, gt_any=((gtL > 0) | (gtR > 0)).astype(np.int32),
            ))
        tab = cm4exp.run_linear_probe_suite(eps)
        for tgt in ("left_contact", "right_contact", "any_contact"):
            self.assertGreater(tab[tgt]["layer2_96"]["f1"], 0.95)
            self.assertGreater(tab[tgt]["obs_proprio_103"]["f1"], 0.92)
            self.assertGreater(tab[tgt]["layer2_96"]["f1"], tab[tgt]["ref_label"]["f1"])

    def test_fig4_summary_controllable_vs_noncontrollable(self):
        def _r(mode, cb, imp, disp):
            return dict(
                mode=mode, contact_bodies_mean=cb, contact_impulse_total_Ns=imp,
                cart_disp_m=disp, waist_pitch_torque_mean_Nm=5.0,
            )
        good = [
            _r("T_NEAR_ON", 1.8, 7.0, 0.10), _r("T_NEAR_OFF", 0.0, 0.0, 0.0),
            _r("T_NOM_ON", 1.9, 7.5, 0.10), _r("T_NOM_OFF", 0.0, 0.0, 0.0),
            _r("T_FAR_ON", 1.7, 6.5, 0.09), _r("T_FAR_OFF", 0.0, 0.0, 0.0),
        ]
        p_good = cm4exp.summarize_fig4_pairs(good)
        self.assertTrue(all(v["controllable"] for v in p_good.values()))
        bad = [dict(r, contact_bodies_mean=1.6, cart_disp_m=0.08) if r["mode"] == "T_NOM_OFF" else r for r in good]
        p_bad = cm4exp.summarize_fig4_pairs(bad)
        self.assertFalse(p_bad["nom_0cm"]["controllable"])


if __name__ == "__main__":
    unittest.main()
