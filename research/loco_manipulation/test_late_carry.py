"""Tests of V9.0.  TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T (teacher) and TRAY_V80S (student with the estimator) are needed."""
import os, tempfile, types, unittest
import numpy as np
from research.loco_manipulation import late_carry as L
O, T, C, D, S = L.O, L.T, L.C, L.D, L.S
P = dict(lp1=os.getenv('TRAY_LP1'), scene=os.getenv('TRAY_SCENE'), base=os.getenv('TRAY_V62'), teacher=os.getenv('TRAY_V80T'), policy=os.getenv('TRAY_V80S'))


@unittest.skipUnless(all(P.values()), 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T, TRAY_V80S')
class Late(unittest.TestCase):
    def setUp(self): self.a = types.SimpleNamespace(**P, command='check', threads=2, seed=0, envs=0, out=None); self.files, self.m, self.s, self.t = L.configure(self.a)
    def tearDown(self): L.FIXED = None; L.use(False)

    def test_view_has_the_age_of_the_camera_and_the_critic_the_truth(self):
        E = L.Carry(self.files, 16, 2, 3); E.reset(np.ones(16, bool)); true = []; pol = C.teacher_policy(self.t, self.m, self.s)
        for _ in range(20): o, p = E.observe(); true.append(E.object_view(E.features())); E.step(pol(o)); last = o, p, E.delay.copy()
        o, p, age = last; self.assertTrue(set(age) <= {2, 3, 4, 5} and len(set(age)) > 1); np.testing.assert_allclose(p[:, -20:], true[-1], atol=1e-5); v = o[:, T.OBS:T.OBS + 160].reshape(16, 8, 20)
        for i in range(16):
            for k in range(8): np.testing.assert_allclose(v[i, k], true[-1 - age[i] - k][i], atol=1e-5)
        np.testing.assert_allclose(o[:, T.OBS + O.OBJ - 1], .2 * age, atol=1e-6); self.assertEqual(o.shape[1], T.OBS + O.OBJ + C.WIDTH); self.assertLessEqual(E.late.max(), 1)

    def test_without_delay_it_is_the_old_teacher(self):
        L.FIXED = 0; E = L.Carry(self.files, 8, 2, 3); E.reset(np.ones(8, bool)); o = E.observe()[0]; q = O.load_policy(P['teacher']); x = np.concatenate([o[:, :T.OBS], E.object_view(E.features())], 1)
        np.testing.assert_allclose(C.teacher_policy(self.t, self.m, self.s)(o), np.tanh(O.latent(np, q, x, self.m, self.s)), atol=1e-5)

    def test_student_does_not_read_the_view(self):
        E = L.Carry(self.files, 8, 2, 3); o = E.observe()[0]; pol = C.student_policy(*C.load_policy(P['policy']), self.m, self.s); u = pol(o); o[:, T.OBS:T.OBS + O.OBJ] = 3.; np.testing.assert_array_equal(u, pol(o))

    def test_foreseeing_beats_the_late_view(self):
        with tempfile.TemporaryDirectory() as d:
            self.a.out = d; self.a.command = 'train'; g = L.foresee(self.files, self.a, self.m, self.s, rounds=2, n=192, steps=200); self.a.steps_per_episode = 400
            new = L.tasks(self.files, C.teacher_policy(L.load(g), self.m, self.s), self.a, 48, ('command',)); old = L.tasks(self.files, C.teacher_policy(self.t, self.m, self.s), self.a, 48, ('command',)); self.assertGreater(new['command']['success'], old['command']['success'] + 20)

    def test_free_teacher_changes_only_the_reward(self):
        A, B = (k(self.files, 12, 2, 4) for k in (L.Teacher, L.FreeTeacher)); [E.reset(np.ones(12, bool)) for E in (A, B)]; u = np.random.default_rng(0).normal(size=(12, T.ACT)).astype(np.float32) * .3; x, y = A.step(u), B.step(u); np.testing.assert_array_equal(A.q, B.q); self.assertGreater(np.abs(x[0] - y[0]).max(), 0)


if __name__ == '__main__': unittest.main()
