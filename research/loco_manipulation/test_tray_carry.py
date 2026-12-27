"""Tests of the V6.1 tray trainer.  TRAY_LP1=<policy npz> TRAY_SCENE=<dir with lm2_*.xml> also run the physics tests."""
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from research.loco_manipulation import tray_carry as T

LP1, SCENE = os.getenv('TRAY_LP1'), os.getenv('TRAY_SCENE'); PHYSICS = unittest.skipUnless(LP1 and SCENE, 'needs TRAY_LP1 and TRAY_SCENE')


def fake():
    r = np.random.default_rng(0); w = (103, 512, 256, 64, 58)
    base = [(r.normal(size=(a, b)).astype(np.float32) * .05, np.zeros(b, np.float32)) for a, b in zip(w, w[1:])]
    return T.init_params(base), np.zeros(103, np.float32), np.ones(103, np.float32)


def feat(**k):
    f = dict(o=np.zeros((1, 70)), rel=np.array([[.01, 0, .01]]), up=np.array([[0, 0, 1.]]), tv=np.zeros((1, 3)), tw=np.zeros((1, 3)),
             pads=np.array([[0, 0, 1., 0, 0, 1.]]), torso=np.ones(1), h=np.array([.75]), below=np.array([-.01]), err=np.zeros((1, 3))); f.update(k); return f


class Host(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(T.DEFAULT.shape, (29,)); self.assertEqual(T.PEAK.shape, (29,))
        for x in (T.ARM_POSE, T.ARM_TARGET, T.LP1_ARM_Q, T.LP1_ARM_A): self.assertEqual(x.shape, (14,))
        self.assertLess(np.abs(T.ARM_TARGET - T.ARM_POSE).max(), .35); self.assertEqual(set(T.LIMITS) - set(T.SUITES), set())

    def test_start_is_lp1_legs_with_fixed_arms(self):
        p, m, s = fake(); o = np.random.default_rng(1).normal(size=(6, 103)).astype(np.float32); z = T.latent(np, p, o, m, s)
        self.assertEqual(np.abs(z[:, 15:]).max(), 0.)
        q = o.copy(); q[:, 27:41] += 1; q[:, 56:70] -= 2; q[:, 85:99] *= 3   # tray arms are hidden from the leg network
        np.testing.assert_allclose(T.latent(np, p, q, m, s)[:, :15], z[:, :15], atol=1e-6)
        q = o.copy(); q[:, 6] += 1; self.assertGreater(np.abs(T.latent(np, p, q, m, s)[:, :15] - z[:, :15]).max(), 1e-4)
        u = T.joint_target(np.zeros((2, 29))); np.testing.assert_allclose(u[0], np.r_[T.BODY, T.ARM_TARGET])

    def test_command_shown_to_legs(self):
        p, m, s = fake(); got = []
        def spy(xp, w, x): got.append(x); return T_mlp(xp, w, x)
        T_mlp, o = T.mlp, np.zeros((4, 103), np.float32); o[1, 9:12] = .4, .2, .4; o[2, 9:12] = -.2, -.2, -.4; o[3, 9:12] = 9, 9, 9
        T.mlp = spy
        try: T.latent(np, p, o, m, s)
        finally: T.mlp = T_mlp
        legs, arms = got[0][:, 9:12], got[1][:, 9:12]; np.testing.assert_array_equal(arms, o[:, 9:12]); self.assertEqual(np.abs(legs[0]).max(), 0.)
        np.testing.assert_allclose(legs[1], [.68, .65, .91], atol=1e-3); np.testing.assert_allclose(legs[2], [-.34, -.65, -.91], atol=1e-3); np.testing.assert_allclose(legs[3], T.CMD_MAX)

    def test_reward_and_failures(self):
        z = np.zeros((1, 29)); r, lost, fall, k = T.reward(feat(), z, z); self.assertGreater(r[0], .1); self.assertFalse(lost[0] or fall[0])
        for c, want in ((dict(rel=np.array([[.2, 0, 0]])), (1, 0)), (dict(below=np.array([.1])), (1, 0)), (dict(up=np.array([[1., 0, 0]])), (1, 0)),
                        (dict(h=np.array([.4])), (0, 1)), (dict(torso=np.array([.3])), (0, 1))):
            _, l, f, _ = T.reward(feat(**c), z, z); self.assertEqual((bool(l[0]), bool(f[0])), tuple(map(bool, want)))
        o = np.zeros((1, 70)); o[0, 9] = .4; slow = T.reward(feat(o=o, err=np.array([[-.4, 0, 0]])), z, z)[0][0]; o = o.copy(); o[0, 0] = .4; self.assertGreater(T.reward(feat(o=o), z, z)[0][0], slow + .03)
        for axis in range(3):   # ignoring a small command must cost clearly more than sway does
            e = np.zeros((1, 3)); e[0, axis] = .15; self.assertLess(T.reward(feat(err=e), z, z)[0][0], r[0] - .01)

    def test_policy_file(self):
        p, m, s = fake()
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'p.npz'; T.save_policy(f, p, m, s, dict(steps=1)); q = T.load_policy(f); a, b = T.flatten(p), T.flatten(q); self.assertEqual(set(a), set(b))
            for k in a: np.testing.assert_array_equal(a[k], b[k])
            z = dict(np.load(f)); z['meta'] = json.dumps(dict(schema=T.SCHEMA_V61)); z['value__0__w'] = z['value__0__w'][:122]; g = Path(d) / 'v61.npz'; np.savez(g, **z); v = T.load_policy(g)
            self.assertEqual(v['value'][0][0].shape, (T.PRIV, 256)); np.testing.assert_array_equal(v['value'][0][0][:122], p['value'][0][0][:122]); self.assertEqual(np.abs(v['value'][0][0][122:]).max(), 0)
            with self.assertRaises(FileExistsError): T.save_policy(f, p, m, s, {})
            with self.assertRaisesRegex(RuntimeError, 'LP1_FILE_CHANGED'): T.load_lp1(f)

    def test_acceptance(self):
        good = {k: dict(lanes=100, held=100, falls=0, tilt_p95=8., mean_error=[0, 0, 0]) for k in T.SUITES}; self.assertTrue(T.accept(good)['passed'])
        for k, v in (('held', 50), ('falls', 9), ('tilt_p95', 40.)):
            bad = json.loads(json.dumps(good)); bad['walk04'][k] = v; self.assertFalse(T.accept(bad)['passed'])
        still = json.loads(json.dumps(good)); still['side']['mean_error'][1] = -.2; self.assertFalse(T.accept(still)['passed']); self.assertLess(T.score({k: dict(v, tilt_mean=1.) for k, v in still.items()}), T.score({k: dict(v, tilt_mean=1.) for k, v in good.items()}))
        back = json.loads(json.dumps(good)); back['back']['held'] = 0; self.assertTrue(T.accept(back)['passed'])


@PHYSICS
class Physics(unittest.TestCase):
    def setUp(self): self.files = T.load_scene(SCENE); self.base, self.m, self.s = T.load_lp1(LP1); self.pol = T.numpy_policy(T.init_params(self.base), self.m, self.s)

    def test_model(self):
        a, b = T.build_model(self.files), T.build_model(self.files, tray=.5, grip=.6); np.testing.assert_array_equal(a.body_mass[:31], b.body_mass[:31])
        self.assertAlmostEqual(b.body_mass[31], .5); self.assertEqual(int((a.pair_friction[:, 0] != b.pair_friction[:, 0]).sum()), 16)
        self.assertEqual(a.neq, 0); np.testing.assert_array_equal(a.jnt_actfrcrange[1:30, 1], T.PEAK)

    def test_reset_step_and_time_shift(self):
        E = T.Carry(self.files, 8, 2, tray=(.3, .3), vary=False); E.fixed = np.zeros((8, 3)); E.reset(np.ones(8, bool)); _, l, f, k = T.reward(E.features(), np.zeros((8, 29)), np.zeros((8, 29)))
        self.assertFalse(l.any() or f.any()); self.assertLess(k['tilt'].max(), 5.); a = np.full((8, 29), .1); E.step(a); self.assertEqual(np.abs(E.observe()[0][:, 70:99]).max(), 0.)
        E.step(2 * a); np.testing.assert_allclose(E.observe()[0][:, 70:99], a, atol=1e-6)   # action history arrives one control late, as in the parent task

    def test_untrained_start_holds_tray(self):
        r = T.evaluate(self.files, self.pol, 2, lanes=16, T=300, suites=dict(stand=T.SUITES['stand']))['stand']; self.assertGreaterEqual(r['held'], 10); self.assertLess(r['tilt_p95'], 15.)

    def test_tray_is_not_attached(self):
        """With almost no holder friction the tray must slide off once the robot walks."""
        E = T.Carry(self.files, 4, 2, tray=(.3, .3), grip=(1e-4, 1e-4), vary=False); E.fixed = np.tile((.4, 0., 0.), (4, 1)); E.reset(np.ones(4, bool)); gone = np.zeros(4, bool)
        for _ in range(400): gone |= E.step(self.pol(E.observe()[0]))[1]
        self.assertTrue(gone.all())

    @unittest.skipUnless(os.getenv('TRAY_V61'), 'needs TRAY_V61')
    def test_v61_start_follows_commands(self):
        r = T.evaluate(self.files, T.numpy_policy(T.load_policy(os.environ['TRAY_V61']), self.m, self.s), 2, lanes=8, T=400, suites={k: T.SUITES[k] for k in ('walk04', 'side')})
        self.assertGreaterEqual(r['walk04']['held'], 7); self.assertLess(abs(r['walk04']['mean_error'][0]), .08); self.assertLess(abs(r['side']['mean_error'][1]), .12)

    def test_command_line_end_to_end(self):
        """The Lab entry point itself: training, evaluation, files."""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'run'; p = subprocess.run([sys.executable, T.__file__, 'check', '--lp1', LP1, '--scene', SCENE, '--out', str(out), '--threads', '2'], env=dict(os.environ, JAX_PLATFORMS='cpu'), capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:]); r = json.loads((out / 'result.json').read_text()); self.assertEqual(r['steps'], 6144); self.assertIn('acceptance', r)
            self.assertEqual(r['best_sha256'], T.sha(out / r['best'])); self.assertEqual(set(r['final']), set(T.SUITES)); a, b = (T.load_policy(x) for x in sorted(out.glob('tray_*.npz'))[::1][:2])
            self.assertGreater(np.abs(a['value'][0][0] - b['value'][0][0]).max(), 0); self.assertGreater(np.abs(a['base'][3][0] - b['base'][3][0]).max(), 0)


if __name__ == '__main__': unittest.main()
