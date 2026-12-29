import os, sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lateral_push as L, upper_body as U, height as H, carry as C

DATA = os.environ.get('IARL_LATERAL_DATA', '/data/nguyenbui/iarl/lateral_push_data.npz')


@unittest.skipUnless(Path(DATA).is_file(), 'data file not on this machine')
class Carry(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.z, c.meta = L.load_data(DATA); c.params, c.norm = H.extend(*L.parent_params(c.z)); c.scene = C.scene(.4, 0., mass=1.)

    def test_rebuilt_robot_is_the_same_robot(self):
        import mujoco as mj
        a = L.Walkers(self.z, self.meta, 1, 1).m; b = C.rebuild(a, None, ()); da, db = mj.MjData(a), mj.MjData(b); r = np.random.default_rng(0)
        for d in (da, db): d.qpos[:] = a.key('knees_bent').qpos
        for _ in range(300):
            u = da.qpos[7:] + r.normal(0, .1, 29); da.ctrl[:] = db.ctrl[:] = u; mj.mj_step(a, da); mj.mj_step(b, db)
        np.testing.assert_allclose(da.qpos, db.qpos, atol=1e-9)

    def test_box_rests_and_slides_to_a_stop(self):
        import mujoco as mj
        W = C.World(self.z, self.meta, [self.scene], 1); m = W.m; b = m.body('box'); np.testing.assert_array_equal(b.ipos, 0); d = mj.MjData(m); d.qpos[:36] = m.key('knees_bent').qpos[:36]; d.qpos[0] = 20; d.qpos[36:43] = (0, 0, .1, 1, 0, 0, 0); d.qvel[35] = 1; d.ctrl[:] = W.qdef
        for _ in range(1000): mj.mj_step(m, d)
        self.assertLess(np.abs(d.qvel[35:]).max(), .01); self.assertAlmostEqual(d.qpos[38], .1, delta=.003); self.assertTrue(.03 < d.qpos[36] < .15)   # v^2 / (2 mu g) = 0.085 m

    def test_arm_solution_reaches_both_sides(self):
        W = C.World(self.z, self.meta, [self.scene], 1); hs, qs, sh = C.arm_bank(W, H.pose_table(W.names), n=20); self.assertTrue((sh[:, 0] > 0).all()); self.assertEqual(qs.shape, (20, 14)); self.assertTrue((qs >= W.lo[U.ARM] - 1e-6).all() and (qs <= W.hi[U.ARM] + 1e-6).all()); self.assertTrue((hs >= .3).all())

    def test_operator_starts_and_scenes_are_fixed(self):
        a, b = C.scenes(8), C.scenes(8); self.assertEqual(repr(a), repr(b)); tops = [s['box_pose'][2] - s['box'][0][2] for s in a]; self.assertTrue(min(tops) < .01 and max(tops) > .2)
        T = C.Task(self.z, self.meta, self.params, self.norm, a, 2)
        for _ in range(60): T.step()
        self.assertFalse(T.dead.any()); self.assertGreater(np.mean([o.v[0] for o in T.op]), .2); self.assertTrue(all(o.phase == 'approach' for o in T.op))

    def test_lean_moves_the_balance_point_back_with_flat_feet(self):
        import mujoco as mj
        W = L.Walkers(self.z, self.meta, 1, 1); m = W.m; d = mj.MjData(m); A = C.Arms(W, 0); T = H.pose_table(W.names); i = [k for k, n in enumerate(W.names) if 'ankle_pitch' in n]; x = []
        for h in (.3, .76):
            for a in (0., .1):
                dq, _, lean = H.lookup(T, [h]); dq = dq[0].copy(); dq[i] += a; d.qpos[:] = A.nominal(dq, float(lean[0]) - a, h); mj.mj_forward(m, d); f = d.site('left_foot'); self.assertLess(abs(f.xmat[6]), .02); x.append(d.subtree_com[1][0] - f.xpos[0])
        self.assertLess(x[1], x[0] - .015); self.assertLess(x[3], x[2] - .04)

    def test_operator_sees_what_the_scene_says(self):
        s = dict(self.scene, sense=(.01, 0., 0., .05, 0.), mass_guess=1.3); W = C.World(self.z, self.meta, [s], 1); o = C.Operator(W, 0, s); b = np.array([1., 2., .3, 1., 0., 0., 0.])
        np.testing.assert_allclose(o.see(b)[:3], (1.01, 2., .3)); self.assertAlmostEqual(C.yaw_of(o.see(b)[3:7]), .05); self.assertAlmostEqual(o.mass, 1.3); self.assertEqual(b[0], 1.)
        self.assertEqual([len(C.stressed([self.scene], k)) for k in C.STRESS], [1] * 5); self.assertEqual(self.scene['box'][1], 1.)

    def test_success_needs_an_upright_box_that_was_let_go(self):
        r = C.evaluate(self.z, self.meta, self.params, self.norm, 1, scene_list=[self.scene], ticks=5); self.assertEqual((r['success'], r['lifted'], r['falls']), (0, 0, 0))

    def test_load_env(self):
        W = L.Walkers(self.z, self.meta, 32, 2, variants=8); E = C.LoadEnv(W, self.norm, 0); m = np.ones(32, bool); E.reset(m); n = len({id(x) for x in E.pool}); self.assertGreater(n, 4); before = [id(x) for x in W.models]
        E.reload(range(32)); self.assertNotEqual(before, [id(x) for x in W.models])
        hand = W.m.body('left_wrist_yaw_link').id; self.assertGreater(max(x.body_mass[hand] for x in E.pool) - W.m.body_mass[hand], .4)
        self.assertEqual(E.extra(W.models.index(E.pool[0])) if E.pool[0] in W.models else 0., 0.)
        for _ in range(60): r, fall, *_ = E.step(np.zeros((32, 29), np.float32)); self.assertTrue(np.isfinite(r).all())


if __name__ == '__main__': unittest.main()
