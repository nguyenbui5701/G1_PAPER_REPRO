"""Pure-CPU unit tests for ContactMimic Paper Verification Suite (§4.2/4.4/4.5/4.6)."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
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
            ("cm4-bm", "CM4_BM_R3_5M_2560SGD"),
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

    def test_ast_module_attributes_and_bm_engine_mock_e2e(self):
        # Static AST guard: every n.*, cm3.*, cm4.* attribute referenced in cm4_paper_eval.py must exist
        src = (n.ROOT / "research/cmul/cm4_paper_eval.py").read_text(encoding="utf-8")
        mod_map = {"n": n, "cm3": cm3, "cm4": cm4}
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"Missing {node.value.id}.{node.attr} at L{node.lineno}")

        # Exercise _make_jax_ablation_engine(kind='bm') end-to-end with synthetic NumPy JAX/MJX/Optax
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
            def dot(self, a, b): return _Arr(np.dot(a, b))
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
            global_norm = staticmethod(lambda t: _Arr(np.float32(0.1)))
            @staticmethod
            def chain(*_):
                return SimpleNamespace(init=lambda p: tmap(lambda x: _Arr(np.zeros_like(x, np.float32)), p), update=lambda g, s, p=None: (g, s))
        class _Con:
            _f = ("geom", "efc_address", "dim", "dist", "includemargin")
            def __init__(self, **kw):
                for k in self._f: setattr(self, k, kw[k])
        class _Dat:
            _f = ("qpos", "qvel", "ctrl", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "sensordata", "qfrc_actuator", "contact", "efc_force")
            def __init__(self, **kw):
                for k in self._f: setattr(self, k, kw[k])
            def replace(self, **kw):
                d = {k: getattr(self, k) for k in self._f}; d.update(kw); return _Dat(**d)
        def _mk_d(_):
            gx = np.zeros((7, 3), np.float32); gx[3] = [0.2, 0.21, 0.68]; gx[4] = [0.2, -0.21, 0.68]; gx[5] = cm4.PART_A_LOCAL; gx[6] = cm4.PART_B_LOCAL
            return _Dat(
                qpos=_Arr(np.zeros(37, np.float32)), qvel=_Arr(np.zeros(36, np.float32)), ctrl=_Arr(np.zeros(29, np.float32)),
                geom_xpos=_Arr(gx), geom_xmat=_Arr(np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (7, 1))),
                site_xpos=_Arr(np.array([[0.0, 0.0, 0.755]], np.float32)), site_xmat=_Arr(np.eye(3, dtype=np.float32).reshape(1, 9)),
                sensordata=_Arr(np.zeros(16, np.float32)), qfrc_actuator=_Arr(np.zeros(36, np.float32)),
                contact=_Con(geom=_Arr(np.array([[5, 3], [6, 4], [0, 1], [0, 2]], np.int32)), efc_address=_Arr(np.array([0, 4, 8, 12], np.int32)), dim=_Arr(np.full(4, 3, np.int32)), dist=_Arr(np.full(4, -0.001, np.float32)), includemargin=_Arr(np.zeros(4, np.float32))),
                efc_force=_Arr(np.array([1.5]*8 + [50.0]*8, np.float32)),
            )
        mjx_m = SimpleNamespace(make_data=_mk_d, forward=lambda m, d: d, step=lambda m, d: d)
        plan = n.frozen_plan()
        lp1_mat = dict(
            default=np.asarray(plan["cm2"]["q_target_nominal"], np.float32),
            norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
            layers=[(np.zeros((103, 512), np.float32), np.zeros(512, np.float32)), (np.zeros((512, 256), np.float32), np.zeros(256, np.float32)), (np.zeros((256, 64), np.float32), np.zeros(64, np.float32)), (np.zeros((64, 58), np.float32), np.zeros(58, np.float32))],
        )
        ids = dict(floor=0, left_foot=1, right_foot=2, hand_l=3, hand_r=4, part_a=5, part_b=6, imu_site=0, linvel_adr=0, gyro_adr=3, lf_vel_adr=6, rf_vel_adr=9)
        eng = cm4exp._make_jax_ablation_engine(_Jax, jp, _Opt, mjx_m, object(), object(), ids, plan, lp1_mat, np.stack([np.full(29, -3.0), np.full(29, 3.0)], 1), np.full(29, 80.0), kind="bm")
        p = cm4.init_cm4_params_np(seed=9)
        pol = tmap(lambda x: jp.asarray(x, np.float32), p["policy"]); val = tmap(lambda x: jp.asarray(x, np.float32), p["value"])
        m_b, il_b, ir_b, op_b = cm4exp.make_ablation_env_specs(2, kind="bm")
        st = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(1), 2), jp.asarray(m_b), jp.asarray(il_b), jp.asarray(ir_b), jp.asarray(op_b))
        _, traj, boot = eng["make_collector"](2)(dict(policy=pol, value=val), st, _Jax.random.PRNGKey(2))
        ret, adv = eng["compute_gae"](traj["reward"], traj["value"], boot, traj["terminated"], traj["truncated"])
        fl = lambda x: x.reshape((-1,) + x.shape[2:])
        ag, vg, _, _, _, _, fin = eng["grad_step"](pol, val, dict(actor_obs=fl(traj["actor_obs"]), critic_obs=fl(traj["critic_obs"]), z=fl(traj["z"]), old_lp=fl(traj["old_lp"]), ret=fl(ret), adv=fl(adv)))
        self.assertTrue(bool(fin))
        oa = eng["tx_actor"].init(pol); oc = eng["tx_critic"].init(val)
        eng["apply_adam"](pol, val, oa, oc, ag, vg, jp.float32(3e-4), jp.float32(3e-3))


if __name__ == "__main__":
    unittest.main()
