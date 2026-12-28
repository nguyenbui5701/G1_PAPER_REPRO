"""Tests of the V7.1 student.  TRAY_LP1, TRAY_SCENE, TRAY_V62 and TRAY_V70 also run the physics tests."""
import json, os, subprocess, sys, tempfile, types, unittest
from pathlib import Path
import numpy as np
from research.loco_manipulation import student_carry as C
O, T = C.O, C.T
P = dict(lp1=os.getenv('TRAY_LP1'), scene=os.getenv('TRAY_SCENE'), base=os.getenv('TRAY_V62'), teacher=os.getenv('TRAY_V70'))


@unittest.skipUnless(all(P.values()), 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V70')
class Student(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.files, cls.m, cls.s, cls.t = C.configure(types.SimpleNamespace(**P)); cls.teach = staticmethod(C.teacher_policy(cls.t, cls.m, cls.s))

    def test_teacher_unchanged_by_code_split(self):
        o = np.random.default_rng(0).normal(size=(4, T.OBS + O.OBJ + C.WIDTH)).astype(np.float32); np.testing.assert_allclose(self.teach(o), O.numpy_policy(self.t, self.m, self.s)(o[:, :T.OBS + O.OBJ]), atol=1e-6)

    def test_torso_frame_matches_mujoco(self):
        import mujoco as mj
        E = C.Carry(self.files, 6, 2, 3); E.q[:, 19:22] += E.rng.uniform(-.3, .3, (6, 3)); p, R = C.torso(E.q); d = mj.MjData(E.m); b = E.m.body('torso_link').id
        for i in range(6): d.qpos[:] = E.q[i]; mj.mj_forward(E.m, d); np.testing.assert_allclose(d.xpos[b], p[i], atol=1e-6); np.testing.assert_allclose(d.xmat[b].reshape(3, 3), R[i], atol=1e-6)

    def test_student_never_sees_truth(self):
        """Changing the 20 true object/tray values must not change the student's action."""
        q = C.init_student(1); f = C.student_policy(q, self.t, self.m, self.s); o = np.random.default_rng(0).normal(size=(4, T.OBS + O.OBJ + C.WIDTH)).astype(np.float32); x = o.copy(); x[:, T.OBS:T.OBS + O.OBJ] += 9
        np.testing.assert_array_equal(f(o), f(x)); x = o.copy(); x[:, T.OBS + O.OBJ] += 9; self.assertGreater(np.abs(f(o) - f(x)).max(), 0)

    def test_camera_is_late_and_held(self):
        E = C.Carry(self.files, 64, 2, 5); E.fixed = np.zeros((64, 3)); E.noise = 0.; E.reset(np.ones(64, bool)); E.bias[:] = 0; o = E.observe()[0]; before = E.shown.copy(); seen = np.zeros(64, int)
        real = C.Carry.truth
        try:
            for k in range(1, 12):
                E.truth = lambda m=slice(None): real(E, m) + [1., 0, 0, 0, 0, 0]     # the object jumps by 1 m
                E.step(self.teach(o)); o = E.observe()[0]; new = (E.shown[:, 0] - before[:, 0] > .5) & (seen == 0); seen[new] = k
        finally: del E.truth
        self.assertTrue((seen > C.DELAY[0]).all()); self.assertLessEqual(np.median(seen), C.DELAY[1] + 3); self.assertGreater((np.diff(E.hist[:, :10, 6], axis=1) != 0).mean(), .5)     # the first 10 of 32 frames are recent
        np.testing.assert_array_equal(o[:, -C.WIDTH:].reshape(64, C.FRAMES, -1), E.hist)

    def test_command_line_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'run'; a = [x for k, v in P.items() for x in ('--' + k, v)]; r = subprocess.run([sys.executable, C.__file__, 'check', *a, '--out', str(out), '--threads', '2'], env=dict(os.environ, JAX_PLATFORMS='cpu'), capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = json.loads((out / 'result.json').read_text()); self.assertEqual((r['schema'], r['teacher_sha256']), (C.SCHEMA, T.sha(P['teacher']))); q, t = C.load_policy(out / r['best'])
            for k in ('film', 'residual', 'base', 'arm'): [np.testing.assert_array_equal(x, y) for l, n in zip(self.t[k], t[k]) for x, y in zip(l, n)]
            self.assertGreater(np.abs(q['student'][2][0] - C.init_student(0)['student'][2][0]).max(), 0); self.assertIn('teacher_final', r)


if __name__ == '__main__': unittest.main()
