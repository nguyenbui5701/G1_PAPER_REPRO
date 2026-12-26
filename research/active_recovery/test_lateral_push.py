"""Host tests of the lateral-push trainer. The physics tests need the data file (IARL_LATERAL_DATA)."""
import os, unittest
import numpy as np
from research.active_recovery import lateral_push as lp

NAMES = [s + j for s in ('left_', 'right_') for j in ('hip_pitch_joint', 'hip_roll_joint', 'hip_yaw_joint', 'knee_joint', 'ankle_pitch_joint', 'ankle_roll_joint')] \
    + ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'] \
    + [s + j for s in ('left_', 'right_') for j in ('shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint', 'elbow_joint', 'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint')]
DATA = os.environ.get('IARL_LATERAL_DATA', '')


class LateralPushTest(unittest.TestCase):
    def test_mirror_is_an_involution(self):
        i, s = lp.mirror_maps(NAMES); self.assertEqual(sorted(i.tolist()), list(range(29)))
        o = np.random.default_rng(0).normal(size=(3, lp.OBS)).astype(np.float32); m = lp.mirror_obs(o, i, s)
        np.testing.assert_allclose(lp.mirror_obs(m, i, s), o); np.testing.assert_allclose(m[:, 1], -o[:, 1]); np.testing.assert_allclose(m[:, 99], o[:, 100])

    @unittest.skipUnless(os.path.isfile(DATA), 'lateral push data file unavailable')
    def test_env_pushes_falls_and_shapes(self):
        z, meta = lp.load_data(DATA); W = lp.Walkers(z, meta, 32, 2, variants=3); E = lp.PushEnv(W, 0); W.step(np.tile(W.qdef, (32, 1)), 1)
        params, norm = lp.parent_params(z); pol = lp.np_policy(params, norm); E.limit = 1.5; E.t[:] = 0; falls = 0
        for _ in range(220):
            o, p = E.observe(); self.assertEqual((o.shape, p.shape), ((32, lp.OBS), (32, lp.PRIV))); r, fall, tout, free = E.step(pol(o))
            self.assertTrue(np.isfinite(r).all() and np.isfinite(W.q).all()); self.assertLessEqual(float(np.abs(W.force / W.peak).max()), 1.0001); falls += fall.sum(); E.reset(fall | tout)
        self.assertGreater(len(E.stats), 20); self.assertGreater(falls, 0)

    @unittest.skipUnless(os.path.isfile(DATA), 'lateral push data file unavailable')
    def test_policy_file_round_trip(self):
        import tempfile
        z, _ = lp.load_data(DATA); params, norm = lp.parent_params(z); f = os.path.join(tempfile.mkdtemp(), 'p.npz'); lp.save_policy(f, params, norm); q, m = lp.load_policy(f)
        o = np.zeros((1, lp.OBS), np.float32); np.testing.assert_array_equal(lp.np_policy(params, norm)(o), lp.np_policy(q, m)(o))


if __name__ == '__main__': unittest.main()
