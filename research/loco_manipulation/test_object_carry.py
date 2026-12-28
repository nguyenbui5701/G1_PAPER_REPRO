"""Tests of the V7.0 object stage.  TRAY_LP1, TRAY_SCENE and TRAY_V62 (frozen base policy) also run the physics tests."""
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from research.loco_manipulation import object_carry as O
T = O.T
LP1, SCENE, V62 = (os.getenv(k) for k in ('TRAY_LP1', 'TRAY_SCENE', 'TRAY_V62')); PHYSICS = unittest.skipUnless(LP1 and SCENE and V62, 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62')


def fake():
    r = np.random.default_rng(0); w = (103, 512, 256, 64, 58); base = [(r.normal(size=(a, b)).astype(np.float32) * .05, np.zeros(b, np.float32)) for a, b in zip(w, w[1:])]
    b = T.init_params(base); O.ESTIMATOR = np.zeros((O.FRAMES * 67 + O.ACTIONS * 29 + 1, 67), np.float32); return b, O.init_params(b), np.zeros(103, np.float32), np.ones(103, np.float32)


class Host(unittest.TestCase):
    def test_start_equals_frozen_base(self):
        b, p, m, s = fake(); o = np.random.default_rng(1).normal(size=(5, 123)).astype(np.float32)
        np.testing.assert_allclose(O.latent(np, p, o, m, s), T.latent(np, b, o[:, :103], m, s), atol=1e-6); self.assertEqual(float(O.keep_loss(np, lambda x: x, p, O.latent(np, p, o, m, s), None, o, m, s)) < 1e-10, True)
        self.assertEqual(sum(O.UNITS), sum(w.shape[1] for n in ('base', 'arm') for w, _ in p[n][:-1])); self.assertEqual(p['value'][0][0].shape[0], T.PRIV + O.OBJ)
        p['film'][-1][0][:] = .1; self.assertGreater(np.abs(O.latent(np, p, o, m, s) - T.latent(np, b, o[:, :103], m, s)).max(), 1e-4)

    def test_objects(self):
        x = O.objects(64, 0); self.assertTrue((np.diff(x[:, 1] / x[:, 0]) >= 0).all())
        for i, a in enumerate((O.RADIUS, O.HEIGHT, O.MASS, O.FRICTION)): self.assertTrue(a[0] <= x[:, i].min() and x[:, i].max() <= a[1] and np.ptp(x[:, i]) > .9 * (a[1] - a[0]) - (.05 if i == 2 else 0))

    def test_history(self):
        h = O.History(2); o = np.ones((2, 103), np.float32); x = h.see(o); self.assertEqual(x.shape[1], O.FRAMES * 67 + O.ACTIONS * 29 + 1); np.testing.assert_array_equal(x[:, :O.FRAMES * 67], 1.)   # first frame fills the history
        h.acted(np.full((2, 29), 3.)); x = h.see(2 * o); self.assertEqual((x[0, 0], x[0, 67], x[0, O.FRAMES * 67]), (2., 1., 3.)); h.forget(np.array([True, False])); x = h.see(5 * o); self.assertEqual((x[0, 67], x[1, 67], x[0, O.FRAMES * 67]), (5., 2., 0.))
        same = O.estimate(np.zeros((x.shape[1], 67), np.float32), O.History(2), o)[0]; np.testing.assert_array_equal(same, o)     # sensor values until the history is full

    def test_policy_file_and_gates(self):
        _, p, m, s = fake()
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'p.npz'; O.save_policy(f, p, m, s, dict(steps=1)); q = O.load_policy(f); a, b = T.flatten(p), T.flatten(q); self.assertEqual(set(a), set(b)); [np.testing.assert_array_equal(a[k], b[k]) for k in a]
            with self.assertRaisesRegex(RuntimeError, 'BASE_CHANGED'): O.load_base(f)
        good = {k: dict(lanes=100, held=100, stable=[70, 70], falls=0, mean_error=[0, 0, 0]) for k in O.SUITES}; self.assertTrue(O.accept(good)['passed']); good['kick']['stable'] = [50, 70]; self.assertFalse(O.accept(good)['passed'])


@PHYSICS
class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = T.load_scene(SCENE); _, cls.m, cls.s = T.load_lp1(LP1); O.set_base(V62, cls.m, cls.s); O.ESTIMATOR = O.fit_estimator(cls.files, O.SETTLE, 2, n=48, steps=300, rounds=2)

    def test_object_tips_and_slides_where_statics_says(self):
        """Object on a slowly tilted plate: tips at atan(r / centre height), slides at atan(friction)."""
        import mujoco as mj, xml.etree.ElementTree as ET
        for r, h, mu, want in ((.035, .12, .95, 30.3), (.045, .10, .95, 42.), (.045, .08, .5, 26.6)):
            root = ET.fromstring('<mujoco><option timestep="0.002" iterations="10" ls_iterations="10"/><worldbody><geom name="floor" type="plane" size="1 1 .1" contype="0" conaffinity="0" pos="0 0 -9"/><geom name="lm2_empty_tray_geom" type="box" size="2 2 .009" contype="0" conaffinity="0"/></worldbody><contact/></mujoco>')
            O.add_object((r, h, .3, mu, 0, 0, 0))(root); m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')); d = mj.MjData(m); d.qpos[:3] = 0, 0, .009 + h / 2
            for k in range(30000):
                a = np.radians(k * .002); m.opt.gravity[:] = 9.81 * np.sin(a), 0, -9.81 * np.cos(a); mj.mj_step(m, d)     # 1 deg/s
                if O.up_vector(d.qpos[None, 3:7])[0, 2] < .9 or abs(d.qvel[0]) > .05: break
            self.assertAlmostEqual(np.degrees(a), want, delta=2.5)

    def test_estimator_calms_tray_and_keeps_robot_up(self):
        def shake(W):
            E = T.Carry(self.files, 24, 2, 3, tray=(.3, .3), vary=False, reset_vel=.05); E.fixed = np.zeros((24, 3)); E.reset(np.ones(24, bool)); h = O.History(24); V = []
            for _ in range(250): a = O.SETTLE(O.estimate(W, h, E.observe()[0])[0]); h.acted(a); _, l, f, _, _ = E.step(a); self.assertFalse((l | f).any()); V.append(E.v[:, 35:37].copy())
            return np.sqrt((np.diff(np.array(V)[100:], axis=0) ** 2).mean()) / .02
        self.assertLess(shake(O.ESTIMATOR), .5 * shake(None))

    def test_reset_puts_object_on_a_standing_robots_tray(self):
        E = O.Carry(self.files, 32, 2, 4); f = E.features(); self.assertLess(np.abs(f['orel'][:, 2] - .009).max(), .004); self.assertGreater(np.abs(E.last).max(), .01); o, p = E.observe(f); self.assertEqual((o.shape[1], p.shape[1]), (T.OBS + O.OBJ, T.PRIV + O.OBJ))
        pol = O.numpy_policy(O.init_params(T.load_policy(V62)), self.m, self.s); r, lost, fall, late, k = E.step(pol(o)); self.assertFalse((lost | fall).any()); self.assertLess(k['otilt'].max(), 12.); self.assertTrue(np.isfinite(r).all())
        E.q[0, 43] += .3; _, lost, _, _, k = E.step(pol(E.observe()[0])); self.assertTrue(lost[0] and k['gone'][0])

    def test_command_line_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'run'; p = subprocess.run([sys.executable, O.__file__, 'check', '--lp1', LP1, '--scene', SCENE, '--base', V62, '--out', str(out), '--threads', '2'], env=dict(os.environ, JAX_PLATFORMS='cpu'), capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:]); r = json.loads((out / 'result.json').read_text()); self.assertEqual(set(r['final']), set(O.SUITES)); self.assertEqual(r['schema'], O.SCHEMA); a, b = (O.load_policy(x) for x in sorted(out.glob('tray_*.npz')))
            for k in O.FROZEN: [np.testing.assert_array_equal(x, y) for l, n in zip(a[k], b[k]) for x, y in zip(l, n)]
            self.assertGreater(np.abs(a['film'][-1][0] - b['film'][-1][0]).max(), 0)


if __name__ == '__main__': unittest.main()
