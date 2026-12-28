import os, sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lateral_push as L, upper_body as U

DATA = os.environ.get('IARL_LATERAL_DATA', '/data/nguyenbui/iarl/lateral_push_data.npz')


class Curriculum(unittest.TestCase):
    def test_homie_equation_3(self):
        u = np.linspace(0, 1, 1001)[:, None]
        for r in (0., .5, 1.):
            x = U.homie_amplitude(r, u); self.assertTrue((x >= -1e-9).all() and (x <= 1 + 1e-9).all() and (np.diff(x[:, 0]) > 0).all())
        self.assertLess(U.homie_amplitude(0., u).mean(), .06); self.assertAlmostEqual(U.homie_amplitude(1., u).mean(), .5, delta=.03)


@unittest.skipUnless(Path(DATA).is_file(), 'data file not on this machine')
class Env(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.z, c.meta = L.load_data(DATA); c.W = L.Walkers(c.z, c.meta, 64, 2, variants=4); c.norm = L.parent_params(c.z)[1]; c.E = U.UpperEnv(c.W, c.norm, 0)

    def test_joint_split_and_mirror(self):
        n = self.meta['joint_names']; self.assertTrue(all(any(k in x for k in ('shoulder', 'elbow', 'wrist')) for x in n[15:]))
        self.assertFalse(any(any(k in x for k in ('shoulder', 'elbow', 'wrist')) for x in n[:15])); self.assertEqual([x.replace('left', 'right') for x in n[15:22]], n[22:])

    def test_commands_stay_in_range_and_move_smoothly(self):
        A = U.ArmCommand(self.W, 256, 3); A.ratio = 1.; p = A.cur.copy()
        for _ in range(400):
            x = A.step().copy(); self.assertTrue((x >= A.lo - 1e-6).all() and (x <= A.hi + 1e-6).all()); self.assertLess(np.abs((x - p) / (A.hi - A.lo)).max(), .0201); p = x

    def test_applied_arms_and_hand_back(self):
        E = self.E; E.want[:] = 1; E.w[:] = 1; act = np.full((64, 29), .3, np.float32)
        out, own = E.apply(act); np.testing.assert_allclose(out[:, 15:], (E.arms.cur - self.W.qdef[15:]) / .5, atol=1e-5); np.testing.assert_array_equal(out[:, :15], act[:, :15]); self.assertFalse(own.any())
        E.want[:] = 0; last = out; E.arms.step = lambda c=E.arms.cur.copy(): c
        try:
            for _ in range(55):
                out, own = E.apply(act); self.assertLess(np.abs(out - last).max(), .2); last = out
        finally: del E.arms.step
        self.assertTrue(own.all()); np.testing.assert_allclose(out, act, atol=1e-6)

    def test_arm_view(self):
        x = np.random.default_rng(0).normal(size=(2, L.PRIV)).astype(np.float32); c = self.norm['mean_privileged_state']; y = U.arm_view(x, np.array([0., 1.]), c); np.testing.assert_allclose(y[0], x[0], atol=1e-6)
        arms = [i for k in (12, 70, 118) for i in range(k + 15, k + 29)]; rest = np.setdiff1d(np.arange(L.PRIV), arms)
        np.testing.assert_allclose(y[1, arms] - c[arms], .1 * (x[1, arms] - c[arms]), atol=1e-6); np.testing.assert_array_equal(y[1, rest], x[1, rest])
        self.E.reset(np.ones(64, bool)); self.E.w[:] = 0; o, p = L.PushEnv.observe(self.E, 0.); np.testing.assert_allclose(p[:, 118:147], o[:, 12:41], atol=1e-6)

    def test_step_is_finite_and_history_is_applied_action(self):
        E = self.E; E.reset(np.ones(64, bool)); r, *_ = E.step(np.zeros((64, 29), np.float32)); self.assertTrue(np.isfinite(r).all()); o, p = E.observe(0.)
        self.assertEqual((o.shape[1], p.shape[1]), (L.OBS, L.PRIV)); np.testing.assert_allclose(o[:, 70:99], U.arm_view(np.pad(E.last, ((0, 0), (70, 4))), E.w, self.norm['mean_state'])[:, 70:99], atol=1e-6)


if __name__ == '__main__': unittest.main()
