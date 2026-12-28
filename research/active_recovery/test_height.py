import os, sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lateral_push as L, upper_body as U, height as H

DATA = os.environ.get('IARL_LATERAL_DATA', '/data/nguyenbui/iarl/lateral_push_data.npz')


@unittest.skipUnless(Path(DATA).is_file(), 'data file not on this machine')
class Height(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.z, c.meta = L.load_data(DATA); c.names = c.meta['joint_names']; c.params, c.norm = H.extend(*L.parent_params(c.z)); c.W = L.Walkers(c.z, c.meta, 64, 2, variants=4)

    def test_table_is_a_balanced_flat_footed_squat(self):
        import mujoco as mj
        T = H.pose_table(self.names); m = self.W.m; d = mj.MjData(m); hs = np.linspace(H.H_MIN, H.H0, 27); q, _, lean = H.lookup(T, hs)
        self.assertLess(float(np.abs(H.lookup(T, [H.H0])[0]).max()), 1e-5); self.assertLess(np.abs(np.diff(q, axis=0)).max(), .2)
        for h, dq, p in zip(hs, q, lean):
            d.qpos[:] = 0; d.qpos[2] = h; d.qpos[3], d.qpos[5] = np.cos(p / 2), np.sin(p / 2); d.qpos[7:] = self.W.qdef + dq; mj.mj_forward(m, d); f = d.site('left_foot')
            self.assertTrue((d.qpos[7:] >= self.W.lo).all() and (d.qpos[7:] <= self.W.hi).all()); self.assertLess(abs(f.xpos[2] - .038), .02); self.assertLess(abs(f.xmat[2]), .06)
            self.assertTrue(-.01 < d.subtree_com[1][0] - f.xpos[0] < .08)   # foot reaches from -0.05 to +0.13 m

    def test_new_input_changes_nothing_at_standing_height(self):
        o = np.random.default_rng(0).normal(size=(5, L.OBS)).astype(np.float32); p0, n0 = L.parent_params(self.z); w = np.array([0., 0, 1, 1, .5]); z = np.zeros(5)
        a = L.np_policy(p0, n0)(U.arm_view(o, w, n0['mean_state'])); x = H.view(o, np.zeros((5, 29), np.float32), z, w, self.norm['mean_state'], np.full(5, H.H0))
        np.testing.assert_allclose(L.np_policy(self.params, self.norm)(x), a, atol=1e-6); p1, n1 = H.standing(self.params, self.norm); np.testing.assert_array_equal(p1['policy'][0][0], p0['policy'][0][0]); self.assertEqual(n1['mean_state'].shape, (103,))

    def test_env_reference_moves_smoothly_and_walking_waits(self):
        E = H.HeightEnv(self.W, self.norm, 0); m = np.ones(64, bool); E.reset(m); E.depth = 1.; E.goal_h[:] = .3; E.goal_cmd[:] = (.4, 0, 0); h0 = E.h.copy(); E.cmd_t[:] = 0
        for _ in range(60): r, fall, *_ = E.step(np.zeros((64, 29), np.float32)); self.assertTrue(np.isfinite(r).all()); self.assertLessEqual(np.abs(E.h - h0).max(), H.RATE * H.DT + 1e-9); h0 = E.h.copy()
        self.assertTrue((E.cmd[E.h < .45] == 0).all()); self.assertLess(E.h.min(), .45); o, p = E.observe(0.); self.assertEqual((o.shape[1], p.shape[1]), (L.OBS + 1, L.PRIV + 1))
        idx, sign = L.mirror_maps(self.names); t = H.HeightTask(); np.testing.assert_allclose(t.mirror(t.mirror(o, idx, sign, np), idx, sign, np), o, atol=1e-6)

    def test_precise_commands_and_penalty(self):
        E = H.HeightEnv(self.W, self.norm, 0, precise=True); E.depth = 1.; m = np.ones(64, bool); c = []
        for _ in range(20): E.resample(m, 64); c.append(E.goal_cmd.copy())
        c = np.concatenate(c); self.assertGreater(((c != 0).sum(1) == 1).mean(), .25); self.assertGreater((np.abs(c).sum(1) == 0).mean(), .2)
        E.since[:] = 999; E.con[:] = True; E.h[:] = H.H0; z = np.full(64, H.H0); E.cmd[:] = 0; E.ema[:] = 0; r0 = E.extra_reward(z); E.cmd[:] = (0, .2, 0); r1 = E.extra_reward(z); E.ema[:] = E.cmd; E.con[:] = False
        np.testing.assert_allclose(r0, 2., atol=1e-6); self.assertLess(r1.max(), 1.1); np.testing.assert_allclose(E.extra_reward(z), 2., atol=1e-6)


if __name__ == '__main__': unittest.main()
