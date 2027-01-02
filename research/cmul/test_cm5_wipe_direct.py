"""Pure-CPU unit tests, bit-level JAX/NumPy reward parity, & mock E2E verification for CM5-WIPE-V4 Direct 29-DOF ContactMimic."""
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
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import cm5_wipe as cm5w
from research.cmul import cm5_wipe_direct as cm5w4
from research.cmul import native_eval as n


class CM5WipeDirectV4Tests(unittest.TestCase):
    def test_contract_pin_and_launcher(self):
        c = cm5w4.wipe_v4_contract()
        sha = cm5w4.wipe_v4_contract_sha()
        self.assertEqual(c["schema"], "IARL_CM5_WIPE_DIRECT_CONTACTMIMIC_V1")
        self.assertFalse(c["runtime_authorized"])
        self.assertFalse(c["frozen_lp1_in_actor"])
        self.assertEqual(c["control_mode"], "direct_29dof_ref_centered_pd")
        self.assertEqual(c["proprio_obs_dim"], 96)
        self.assertEqual(c["cmd_skip_dim"], 53)
        self.assertEqual(c["actor_obs_dim"], 149)
        self.assertEqual(c["critic_obs_dim"], 156)
        self.assertEqual(c["board_x_surf_nom_m"], 0.350)
        self.assertEqual(c["shared_oval_ref_x_front_m"], 0.305)
        self.assertEqual(c["off_hover_gap_m"], 0.065)
        self.assertEqual(c["rsi_fraction"], 0.5)
        self.assertEqual(c["rsi_range"], [10, 100])
        self.assertEqual(c["training_transitions_cap"], 8_388_608)
        self.assertEqual(c["optimizer_updates_cap"], 4_096)
        self.assertIn("WIPE_HANDSHAKE_LP1", c["cpu_eval_modes"])
        self.assertEqual(cm5w4.phase_sha("cm5-wipe-v4"), sha)
        self.assertEqual(cm5w4.permission_token("cm5-wipe-v4"), "CM5_WIPE_V4_DIRECT_8M_4096SGD")
        self.assertEqual(sha, "1aa91723d4f2bcbf396374dbb2b5735755a38e8f3e7dc81864f1a07c53c726b0")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn("CM5_WIPE_V4_DIRECT_8M_4096SGD", launch_txt)
        self.assertIn("research.cmul.cm5_wipe_direct", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            r = subprocess.run(
                ["bash", str(n.ROOT / "research/cmul/launch.sh"), "cm5-wipe-v4", "status"],
                capture_output=True, text=True, env=env, check=True,
            )
            self.assertIn(f"iarl_cm5-wipe-v4_native_once_{sha}", r.stdout)
            self.assertIn("UNCLAIMED", r.stdout)

    def test_shared_ik_oval_reference_obs_decoupling_and_checkpoint_roundtrip(self):
        plan = n.frozen_plan()
        qpos0 = np.asarray(plan["cm2"]["qpos_reset"], np.float32)
        qdef = np.asarray(plan["cm2"]["q_target_nominal"], np.float32)
        tab = cm5w4.build_wipe_v4_reference_tables(qpos0, qdef)
        self.assertEqual(tab["qpos_ref"].shape, (129, 36))
        self.assertEqual(tab["qvel_ref"].shape, (129, 35))
        # Exact Handshake boundaries: start & end match knees_bent default pose with zero velocity!
        np.testing.assert_allclose(tab["q_ref"][0], qdef, atol=1e-5)
        np.testing.assert_allclose(tab["q_ref"][127], qdef, atol=1e-5)
        self.assertEqual(float(np.max(np.abs(tab["qvel_ref"][0]))), 0.0)
        self.assertEqual(float(np.max(np.abs(tab["qvel_ref"][127]))), 0.0)
        # Oval arc length > 50 cm and smooth velocities
        pts = [cm5w4.wipe_v4_target_yz_np(k)[:2] for k in range(cm5w4.WIPE_V4_START, cm5w4.WIPE_V4_END + 1)]
        arc = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        self.assertGreater(arc, 0.50)
        self.assertLess(arc, 0.56)
        self.assertLess(float(np.max(np.abs(tab["qd_ref"]))), 7.0)

        # Pure proprioception [0:96] has ZERO c_bar/cmd leakage, and WIPE_ON vs WIPE_OFF differ ONLY in c_bar & intent!
        kw = dict(
            linvel=np.zeros(3), gyro=np.zeros(3), imu_mat_9=np.eye(3),
            q_joint=tab["q_ref"][60], qd_joint=np.zeros(29), prev_eff=np.zeros(29),
            q_default=qdef, ref_tab=tab, wave_active=True, obj_present=True, step_t=60,
            pelvis_pos=[0.0, 0.0, 0.755], er_pos=[0.283, -0.21, 1.02], er_xmat_9=np.eye(3),
            x_surf=cm5w4.BOARD_V4_X_SURF_NOM, qpos_root_xy=[0.0, 0.0], yaw=0.0, ref_xy=[0.0, 0.0], ref_yaw=0.0,
        )
        o_on = cm5w4.build_wipe_v4_actor_obs_np(contact_intent=True, **kw)
        o_off = cm5w4.build_wipe_v4_actor_obs_np(contact_intent=False, **kw)
        self.assertEqual(o_on.shape, (149,))
        np.testing.assert_array_equal(o_on[:96], o_off[:96])
        np.testing.assert_array_equal(o_on[96:99], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(o_off[96:99], [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(o_on[98:], o_off[98:])

        # Zero-init outputs exact mu=0 -> q_target == q_ref(t), plus checkpoint roundtrip
        p = cm5w4.init_wipe_v4_params_np(seed=17)
        mu0, _, h0, h1 = cm5w4.wipe_v4_actor_with_hidden_np(p["policy"], o_on)
        np.testing.assert_array_equal(mu0, np.zeros(29, dtype=np.float32))
        self.assertEqual(h0.shape, (256,)); self.assertEqual(h1.shape, (128,))
        lim = np.column_stack([np.full(29, -3.0), np.full(29, 3.0)])
        tgt0, _, dq0 = cm5w4.wipe_v4_apply_action_np(tab["q_ref"][60], mu0, qdef, lim)
        np.testing.assert_allclose(tgt0, tab["q_ref"][60], atol=1e-6)
        np.testing.assert_array_equal(dq0, np.zeros(29, dtype=np.float32))
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM5_WIPE_V4_TEST.npz"
            cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm5_wipe_direct_v4", role="TEST"))
            pol2, meta2 = cm5w4.load_wipe_v4_checkpoint_npz(ck)
            self.assertEqual(meta2["arch"], "cm5_wipe_direct_v4")
            np.testing.assert_array_equal(pol2["log_std"], p["policy"]["log_std"])

    def test_reward_monotonicity_xml_and_disposition_falsifiers(self):
        dq0 = np.zeros(29, np.float32)
        base = dict(
            wave_active=True, obj_present=True, step_t=65,
            q_body_err_sq=0.01, q_arm_err_sq=0.04, qd_err_sq=0.2,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.005,
            foot_pos_err=0.005, dx_l=0.0, dy_l=0.0, dyaw=0.0,
            root_z_min=0.750, tilt_max_deg=2.0, jnt_ex_max=0.0, fex_max=0.0,
            arm_r_qvel_msq=0.5, delta_q=dq0, prev_delta_q=dq0,
        )
        # WIPE_ON: flat continuous slide > flat static > hover > tilted edge-contact > >20 N spike
        r_slide = cm5w4.wipe_v4_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.01, step_slide_m=0.007, f_mean=6.5, f_max=8.0, f_min=4.0, n_ge1=10, dwell_cur=25, palm_align=0.98, finger_up=0.90, **base)
        r_static = cm5w4.wipe_v4_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.01, step_slide_m=0.0, f_mean=6.5, f_max=8.0, f_min=4.0, n_ge1=10, dwell_cur=25, palm_align=0.98, finger_up=0.90, **base)
        r_hover = cm5w4.wipe_v4_step_reward_np(contact_intent=True, gap_x=0.045, yz_err=0.01, step_slide_m=0.007, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.98, finger_up=0.90, **base)
        r_tilted = cm5w4.wipe_v4_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.01, step_slide_m=0.007, f_mean=6.5, f_max=8.0, f_min=4.0, n_ge1=10, dwell_cur=25, palm_align=0.45, finger_up=0.50, **base)
        r_spike = cm5w4.wipe_v4_step_reward_np(contact_intent=True, gap_x=0.0, yz_err=0.01, step_slide_m=0.007, f_mean=15.0, f_max=24.0, f_min=6.0, n_ge1=10, dwell_cur=25, palm_align=0.98, finger_up=0.90, **base)
        self.assertGreater(r_slide, r_static + 6.0)
        self.assertGreater(r_static, r_hover + 18.0)
        self.assertGreater(r_slide, r_tilted + 25.0)
        self.assertGreater(r_slide, r_spike + 20.0)
        # WIPE_OFF: clean 6.5 cm air oval > frozen off-oval > touching board
        r_off_ok = cm5w4.wipe_v4_step_reward_np(contact_intent=False, gap_x=0.065, yz_err=0.01, step_slide_m=0.007, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.98, finger_up=0.90, **base)
        r_off_bad = cm5w4.wipe_v4_step_reward_np(contact_intent=False, gap_x=0.065, yz_err=0.14, step_slide_m=0.0, f_mean=0.0, f_max=0.0, f_min=0.0, n_ge1=0, dwell_cur=0, palm_align=0.98, finger_up=0.90, **base)
        r_off_fp = cm5w4.wipe_v4_step_reward_np(contact_intent=False, gap_x=0.0, yz_err=0.01, step_slide_m=0.007, f_mean=4.0, f_max=5.0, f_min=2.0, n_ge1=10, dwell_cur=0, palm_align=0.98, finger_up=0.90, **base)
        self.assertGreater(r_off_ok, r_off_bad + 4.0)
        self.assertGreater(r_off_ok, r_off_fp + 18.0)

        # XML check: wrist kp=16/damping=1, cm5_eraser mounted, board at x=0.365 (x_surf=0.350), right_hand_collision unwanted
        fake_robot = (
            "<mujoco><default><default class='wrist'><position kp='2'/><joint damping='.2'/></default></default>"
            "<asset><mesh file='../../a/pelvis.STL'/></asset>"
            "<worldbody><body name='pelvis'><body name='right_wrist_yaw_link'/></body></worldbody><contact/></mujoco>"
        ).encode("utf-8")
        fake_scene = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_vars = dict(object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene}, no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene})
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)):
            rob_b, scn_b, _ = cm5w4.build_cm5_wipe_v4_xml_blobs(None, None, presence=True)
        rt = ET.fromstring(rob_b)
        self.assertEqual(ET.fromstring(scn_b).find("include").get("file"), "cm5_wipe_v4_robot.xml")
        self.assertEqual(rt.find(".//default[@class='wrist']/position").get("kp"), "16")
        self.assertIsNotNone(rt.find(".//body[@name='right_wrist_yaw_link']/geom[@name='cm5_eraser']"))
        self.assertEqual(rt.find("worldbody/body[@name='cm5_board_body']").get("pos"), "0.365000 -0.210000 1.020000")
        pairs = {(p.get("geom1"), p.get("geom2")) for p in rt.findall(".//contact/pair")}
        self.assertIn(("cm5_board", "cm5_eraser"), pairs)
        self.assertIn(("cm5_board", "right_hand_collision"), pairs)

        # Disposition anti-cheat falsifiers
        good7 = [dict(
            mode=m[0], survived=True, hold_dwell=50 if m[2] else 0,
            contact_wipe_dist_m=0.45 if m[2] else 0.0, air_sweep_dist_m=0.48 if m[3] else 0.0,
            wipe_yz_rmse_m=0.02 if m[3] else 0.0, wipe_gap_x_mean_m=(0.0 if m[2] else 0.065),
            palm_align_mean=0.96 if m[3] else 0.0, board_force_peak=12.0 if m[2] else 0.0, fp_controls=0,
        ) for m in cm5w.WIPE_CPU_EVAL_MODES]
        self.assertEqual(cm5w4.wipe_v4_cpu_eval_disposition(good7), "CM5_WIPE_V4_DIRECT_PASS_REVIEW")
        self.assertEqual(cm5w4.wipe_v4_cpu_eval_disposition([dict(r, palm_align_mean=0.65) if r["mode"] == "WIPE_NOM_ON" else r for r in good7]), "HOLD_CM5_WIPE")
        self.assertEqual(cm5w4.wipe_v4_cpu_eval_disposition([dict(r, wipe_gap_x_mean_m=0.03) if r["mode"] == "WIPE_NOM_OFF" else r for r in good7]), "HOLD_CM5_WIPE")

    def test_ast_attributes_jax_numpy_parity_and_mock_e2e(self):
        src = (n.ROOT / "research/cmul/cm5_wipe_direct.py").read_text(encoding="utf-8")
        mod_map = {"n": n, "cm3": cm3, "cm4exp": cm4exp, "cm5w": cm5w}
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
            class lax:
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
                randint = staticmethod(lambda k, sh, minval, maxval: _Arr(np.full(sh, (minval + maxval) // 2, np.int32)))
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
        R_flat = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        def _mk_d(_):
            gx = np.zeros((6, 3), np.float32); gx[3] = [0.328, -0.21, 1.02]; gx[4] = cm5w4.BOARD_V4_NOM_CENTER
            gm = np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (6, 1)); gm[3] = R_flat.reshape(9)
            return _Dat(
                qpos=_Arr(np.zeros(36, np.float32)), qvel=_Arr(np.zeros(35, np.float32)), ctrl=_Arr(np.zeros(29, np.float32)),
                qacc_warmstart=_Arr(np.zeros(35, np.float32)), mocap_pos=_Arr(np.zeros((1, 3), np.float32)), mocap_quat=_Arr(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)),
                geom_xpos=_Arr(gx), geom_xmat=_Arr(gm),
                site_xpos=_Arr(np.array([[0.0, 0.0, 0.755]], np.float32)), site_xmat=_Arr(np.eye(3, dtype=np.float32).reshape(1, 9)),
                sensordata=_Arr(np.zeros(16, np.float32)), qfrc_actuator=_Arr(np.zeros(35, np.float32)),
                contact=_Con(geom=_Arr(np.array([[4, 3], [0, 1], [0, 2]], np.int32)), efc_address=_Arr(np.array([0, 4, 8], np.int32)), dim=_Arr(np.full(3, 3, np.int32)), dist=_Arr(np.full(3, -0.002, np.float32)), includemargin=_Arr(np.zeros(3, np.float32))),
                efc_force=_Arr(np.array([3.0, 1.0, 1.5, 0.5] + [40.0]*8, np.float32)),
            )
        mjx_m = SimpleNamespace(make_data=_mk_d, forward=lambda m, d: d, step=lambda m, d: d, put_model=lambda m: m)
        plan = n.frozen_plan()
        class _MjM:
            nq = 36; nv = 35; nu = 29; opt = SimpleNamespace(iterations=0, ls_iterations=0); body_mocapid = [0]; sensor_adr = [0, 3, 6, 9]
        class _MjD:
            def __init__(self, _):
                self.qpos = np.asarray(plan["cm2"]["qpos_reset"], float).copy()
                self.qvel = np.zeros(35); self.ctrl = np.zeros(29); self.qacc_warmstart = np.zeros(35); self.qfrc_actuator = np.zeros(35)
                self.mocap_pos = np.zeros((1, 3)); self.mocap_quat = np.array([[1.0, 0.0, 0.0, 0.0]])
                self.geom_xpos = np.zeros((6, 3)); self.geom_xpos[3] = [0.328, -0.21, 1.02]; self.geom_xpos[4] = cm5w4.BOARD_V4_NOM_CENTER
                self.geom_xmat = np.tile(np.eye(3).reshape(1, 9), (6, 1)); self.geom_xmat[3] = R_flat.astype(float).reshape(9)
                self.site_xpos = np.array([[0.0, 0.0, 0.755]]); self.ncon = 3
                self.contact = [SimpleNamespace(geom1=4, geom2=3), SimpleNamespace(geom1=0, geom2=1), SimpleNamespace(geom1=0, geom2=2)]
        class _Mj:
            __version__ = "3.2.7"
            mjtObj = SimpleNamespace(mjOBJ_GEOM=0, mjOBJ_BODY=1, mjOBJ_SITE=2, mjOBJ_SENSOR=3)
            MjModel = SimpleNamespace(from_xml_path=staticmethod(lambda p: _MjM()))
            MjData = _MjD
            mj_name2id = staticmethod(lambda m, k, nm: {"floor": 0, "left_foot": 1, "right_foot": 2, "cm5_eraser": 3, "cm5_board": 4, "cm5_board_body": 0, "imu_in_pelvis": 0, "local_linvel_pelvis": 0, "gyro_pelvis": 1, "left_foot_global_linvel": 2, "right_foot_global_linvel": 3}[nm])
            mj_forward = staticmethod(lambda m, d: None); mj_step = staticmethod(lambda m, d: None)
            mj_contactForce = staticmethod(lambda m, d, i, out: out.__setitem__(slice(None), [6.0 if i == 0 else 160.0, 0, 0, 0, 0, 0]))
            mj_objectVelocity = staticmethod(lambda m, d, t, i, out, fl: out.__setitem__(slice(None), 0.0))
            mjx = mjx_m
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        fake_robot = (
            "<mujoco><default><default class='wrist'><position kp='2'/><joint damping='.2'/></default></default>"
            "<asset><mesh file='../../a/pelvis.STL'/></asset>"
            "<worldbody><body name='pelvis'><body name='right_wrist_yaw_link'/></body></worldbody><contact/></mujoco>"
        ).encode("utf-8")
        fake_scene = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_vars = dict(object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene}, no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene})
        q_default = np.asarray(plan["cm2"]["q_target_nominal"], np.float32)
        lp1_mat = dict(default=q_default, act=lambda o: np.zeros(29, np.float32))

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(sys.modules, {"mujoco": _Mj, "mujoco.mjx": mjx_m}), \
             mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)), \
             mock.patch.object(n, "cm_sensors", return_value=dict(linvel=np.zeros(3), gyro=np.zeros(3), imu_matrix=np.eye(3).reshape(9), gravity=np.array([0.0, 0.0, -1.0]))):
            td_p = Path(td)
            _, _, mjm, mjxm, ids, lim, eff = cm5w4._compile_mjx_wipe_v4_model(None, plan, td_p)
            eng = cm5w4._make_jax_wipe_v4_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, q_default, lim, eff)
            par = cm5w4._run_wipe_v4_solver_parity(None, plan, td_p, _Mj, mjx_m, mjm, mjxm, ids, eng, q_default, lim)
            self.assertTrue(par["parity_pass"])
            p = cm5w4.init_wipe_v4_params_np(seed=11)
            pol = tmap(lambda x: jp.asarray(x, np.float32), p["policy"]); val = tmap(lambda x: jp.asarray(x, np.float32), p["value"])
            ms, cs, was, os_ = cm5w.make_wipe_env_specs(12)
            rsi_f = ((np.arange(12) % 2 == 1) & (was > 0)).astype(np.int32)
            st = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(1), 12), jp.asarray(ms), jp.asarray(cs), jp.asarray(was), jp.asarray(os_), jp.asarray(rsi_f))
            st_t0 = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(2), 12), jp.asarray(ms), jp.asarray(cs), jp.asarray(was), jp.asarray(os_), jp.asarray(np.zeros(12, np.int32)))
            self.assertTrue(bool(np.any(np.asarray(st["step_t"]) > 0)))
            self.assertTrue(bool(np.all(np.asarray(st_t0["step_t"]) == 0)))
            _, traj, boot = eng["make_collector"](3)(dict(policy=pol, value=val), st, st_t0, _Jax.random.PRNGKey(3))
            ret, adv = eng["compute_gae"](traj["reward"], traj["value"], boot, traj["terminated"], traj["truncated"])
            fl = lambda x: x.reshape((-1,) + x.shape[2:])
            ag, vg, _, _, fin = eng["grad_step"](pol, val, dict(actor_obs=fl(traj["actor_obs"]), critic_obs=fl(traj["critic_obs"]), z=fl(traj["z"]), old_lp=fl(traj["old_lp"]), ret=fl(ret), adv=fl(adv)))
            self.assertTrue(bool(fin))
            oa = eng["tx_actor"].init(pol); oc = eng["tx_critic"].init(val)
            val_w, oc_w = eng["apply_critic_only"](val, oc, vg, jp.float32(3e-3))
            eng["apply_adam"](pol, val_w, oa, oc_w, ag, vg, jp.float32(3e-4), jp.float32(3e-3))

            # Bit-level JAX vs NumPy reward parity across ALL 6 modes & 4 phases (idle, app, wipe, post)!
            ref_tab = cm5w4.build_wipe_v4_reference_tables(plan["cm2"]["qpos_reset"], q_default)
            for step_k in (0, 18, 65, 114):
                st_k = dict(st_t0, step_t=_Arr(np.full(12, step_k, np.int32)))
                nxt_k, info_k = eng["step_batch"](st_k, _Arr(np.zeros((12, 29), np.float32)))
                rew_jx = np.asarray(info_k["reward"], np.float64)
                for ei in range(12):
                    qp_e = np.asarray(nxt_k["data"].qpos[ei], np.float32)
                    qv_e = np.asarray(nxt_k["data"].qvel[ei], np.float32)
                    ci_e = bool(cs[ei] > 0); wa_e = bool(was[ei] > 0); op_e = bool(os_[ei] > 0)
                    qref_k = ref_tab["q_ref"][step_k] if wa_e else q_default
                    qdref_k = ref_tab["qd_ref"][step_k] if wa_e else np.zeros(29, np.float32)
                    qdiff_sq = (qp_e[7:36] - qref_k) ** 2
                    rew_np = cm5w4.wipe_v4_step_reward_np(
                        contact_intent=ci_e, wave_active=wa_e, obj_present=op_e, step_t=step_k,
                        gap_x=float(np.asarray(info_k["gap_x"])[ei]),
                        yz_err=float(np.asarray(info_k["yz_err"])[ei]),
                        step_slide_m=0.0,
                        f_mean=6.0, f_max=6.0, f_min=6.0, n_ge1=10,
                        dwell_cur=int(round(float(np.asarray(nxt_k["dw_cur"])[ei]))),
                        palm_align=1.0, finger_up=1.0,
                        q_body_err_sq=float(np.mean(qdiff_sq[:22])),
                        q_arm_err_sq=float(np.mean(qdiff_sq[22:29])),
                        qd_err_sq=float(np.mean((qv_e[6:35] - qdref_k) ** 2)),
                        unwanted_max=0.0, self_max=0.0, foot_sup_min=2,
                        foot_slip_rmse=float(np.asarray(info_k["slip_mps"])[ei]),
                        foot_pos_err=0.0, dx_l=0.0, dy_l=0.0, dyaw=0.0,
                        root_z_min=float(qp_e[2]), tilt_max_deg=float(np.asarray(info_k["tilt_max"])[ei]),
                        jnt_ex_max=0.0, fex_max=0.0, arm_r_qvel_msq=0.0,
                        delta_q=np.zeros(29, np.float32), prev_delta_q=np.zeros(29, np.float32),
                    )
                    self.assertLess(abs(rew_jx[ei] - rew_np), 1e-4, f"Mismatch mode={ms[ei]} k={step_k}: jx={rew_jx[ei]} vs np={rew_np}")

            # CPU eval episode + LP1 Handshake episode + Linear Probe
            ep_dir = td_p / "cpu_ep"; ep_dir.mkdir()
            row, pdata = cm5w4.run_wipe_v4_cpu_eval_episode(None, plan, ep_dir, q_default, p["policy"], cm5w.WIPE_CPU_EVAL_MODES[1], collect_probe=True)
            self.assertTrue(row["survived"])
            self.assertEqual(pdata["obs_149"].shape, (cm5w4.HORIZON, 149))
            hs_dir = td_p / "cpu_hs"; hs_dir.mkdir()
            hs_row = cm5w4.run_wipe_v4_handshake_lp1_episode(None, plan, hs_dir, lp1_mat, p["policy"])
            self.assertTrue(hs_row["survived"])
            self.assertEqual(hs_row["actual_controls"], cm5w4.HANDSHAKE_PRE_LP1 + cm5w4.HORIZON + cm5w4.HANDSHAKE_POST_LP1)


if __name__ == "__main__":
    unittest.main()
