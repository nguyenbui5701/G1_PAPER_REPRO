"""Dex3 hands: model bookkeeping. Needs IARL_TEST_DATA (lateral_push_data.npz) and IARL_TEST_HANDS (dex3_hands.npz)."""
import os, sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
D, H = os.environ.get('IARL_TEST_DATA'), os.environ.get('IARL_TEST_HANDS')


@unittest.skipUnless(D and H, 'needs data files')
class Dex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import dex as X, lateral_push as L
        cls.X = X; cls.z, cls.meta = L.load_data(D); cls.h = X.load_hands(H); cls.W = X.World(cls.z, cls.meta, [X.scene(hand=0), X.scene(hand=1)], 1, cls.h)

    def test_layout(self):
        e = self.W.engine[0]; self.assertEqual((e.nq, e.nv, e.nu), (57, 55, 43)); self.assertEqual(sorted(self.W.iq), list(range(57))); self.assertEqual(sorted(self.W.iv), list(range(55))); self.assertEqual(sorted(self.W.ia), list(range(43)))

    def test_weight(self):
        a, b = self.W.engine[0], self.W.m; self.assertAlmostEqual(a.body_subtreemass[1], b.body_subtreemass[1], 6); self.assertAlmostEqual(b.body_subtreemass[1] - 33.341142, 2 * (.7811226 - .254576), 4)

    def test_same_hand_position_in_both_models(self):
        import mujoco as mj
        x = np.zeros(43); x[2] = .8; x[3] = x[39] = 1; x[7:36] = self.W.qdef; x[36:39] = 5; p = []
        for m, q in ((self.W.engine[0], None), (self.W.m, x)):
            d = mj.MjData(m)
            if q is None: d.qpos[self.W.iq] = np.concatenate([x, np.zeros(14)])
            else: d.qpos[:] = q
            mj.mj_kinematics(m, d); p.append(d.body('left_wrist_yaw_link').xpos.copy())
        np.testing.assert_allclose(*p, atol=1e-9)

    def test_fingers_close_within_limits(self):
        W = self.W; W.x[:, 2] = 1.5; W.x[:, 7:36] = W.qdef; W.x[:, 36:39] = (5, 5, 5); W.xv[:] = 0; W.ft[:] = np.concatenate([self.X.SHUT, self.X.SHUT * self.X.SIGN])
        for _ in range(12): W.step(np.tile(W.qdef, (2, 1)))
        for i, k in enumerate(self.h['joints']): lo, hi = W.engine[0].joint(k).range; self.assertTrue(np.all((W.f[:, i] > lo - .05) & (W.f[:, i] < hi + .05)), k)
        self.assertGreater(W.f[0, 2], .4); self.assertLess(W.f[0, 3], -.4); np.testing.assert_allclose(W.f[0, :7], W.f[0, 7:] * self.X.SIGN, atol=.08)


    def test_a_task_does_not_depend_on_its_neighbours(self):
        import os, lateral_push as L
        X = self.X; q = os.environ.get('IARL_TEST_POLICY')
        if not q: self.skipTest('needs a policy')
        p, n = L.load_policy(q); S = X.scenes(5, 1, True); out = []   # tables, floor, shelf and basket together
        for s, th in ((S[:1], 1), (S, 2)):
            T = X.Task(self.z, self.meta, p, n, s, self.h, th)
            for _ in range(150): T.step()
            out.append(T.W.x[0].copy())
        np.testing.assert_array_equal(*out)


if __name__ == '__main__': unittest.main()
