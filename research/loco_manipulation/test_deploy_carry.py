"""Tests of V8.0.  TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V71T (teacher) and TRAY_V71S (student) are needed."""
import json, os, subprocess, sys, tempfile, types, unittest
from pathlib import Path
import numpy as np
from research.loco_manipulation import deploy_carry as D
O, T, C = D.O, D.T, D.C
P = dict(lp1=os.getenv('TRAY_LP1'), scene=os.getenv('TRAY_SCENE'), base=os.getenv('TRAY_V62'), teacher=os.getenv('TRAY_V71T'), policy=os.getenv('TRAY_V71S'))


@unittest.skipUnless(all(P.values()), 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V71T, TRAY_V71S')
class Deploy(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.files, cls.m, cls.s, cls.t = D.configure(types.SimpleNamespace(**P, command='check', threads=2, seed=0, envs=256)); cls.linear = D.LINEAR; cls.teach = staticmethod(C.teacher_policy(cls.t, cls.m, cls.s))

    def tearDown(self): D.LINEAR = self.linear

    def test_sensors_hold_no_linear_velocity(self): self.assertFalse(set(D.SENSED) & {0, 1, 2}); self.assertEqual(sorted(np.r_[0:3, D.SENSED]), sorted(D.SEEN)); self.assertEqual([w.shape for w, _ in self.linear], [(D.FRAMES * D.ROW, 67)] * 3)

    def test_policy_input_ignores_the_true_state(self):
        """The robot's true speed is changed after the sensors were read: the policy input must stay the same, the critic's not."""
        E = D.Carry(self.files, 12, 2, 5); f = E.features(); keep = E.raw.copy(), E.hist.copy(), E.rng.bit_generator.state, E.sent.copy(); a, p = E.observe(f); E.raw, E.hist, E.sent = keep[0], keep[1], keep[3]; E.rng.bit_generator.state = keep[2]
        g = dict(f, o=f['o'].copy()); g['o'][:, :3] += 5.; b, q = E.observe(g); np.testing.assert_array_equal(np.delete(a, np.s_[T.OBS:T.OBS + O.OBJ], 1), np.delete(b, np.s_[T.OBS:T.OBS + O.OBJ], 1)); self.assertGreater(np.abs(p - q).max(), 1.)

    def test_rows_are_late_and_actions_are_not(self):
        D.LINEAR = None; E = D.Carry(self.files, 24, 2, 5); E.fixed = np.zeros((24, 3)); E.noise = 0.; E.reset(np.ones(24, bool)); truth, sent = [], []; norm = lambda x: (x[:, D.SENSED] - self.m[D.SENSED]) / self.s[D.SENSED]; o = E.observe()[0]; truth.append(norm(o))
        for _ in range(20): a = self.teach(o); sent.append(a); E.step(a); o = E.observe()[0]; truth.append(norm(o))
        x = E.rows.reshape(24, D.FRAMES, D.ROW); self.assertEqual(set(E.late), {0, 1, 2})
        for i in range(24):
            for k in (0, 5): np.testing.assert_allclose(x[i, k, :64], truth[-1 - k - E.late[i]][i].clip(-8, 8), atol=1e-4); np.testing.assert_allclose(x[i, k, 64:], sent[-1 - k][i], atol=1e-6)

    def test_history_survives_reset(self):
        E = D.Carry(self.files, 16, 2, 6); E.observe(); x = E.rows.reshape(16, D.FRAMES, D.ROW); self.assertGreater(np.abs(np.diff(x[:, :, 64:], axis=1)).max(), 1e-3); self.assertGreater(np.abs(x[:, -1, :64]).max(), .1)

    def test_command_line_both_stages(self):
        with tempfile.TemporaryDirectory() as d:
            for stage in ('teacher', 'student'):
                out = Path(d) / stage; a = [x for k, v in P.items() for x in ('--' + k, v)]; r = subprocess.run([sys.executable, D.__file__, 'check', '--stage', stage, *a, '--out', str(out), '--threads', '2'], env=dict(os.environ, JAX_PLATFORMS='cpu'), capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = json.loads((Path(d) / 'student/result.json').read_text()); self.assertEqual((r['schema'], r['teacher_sha256'], set(r['by_delay'])), (D.SCHEMA, T.sha(P['teacher']), {'0ms', '20ms', '40ms'}))
            z = np.load(Path(d) / 'student' / r['best']); self.assertEqual(z['linear__2__w'].shape, (D.FRAMES * D.ROW, 67)); q = O.load_policy(sorted((Path(d) / 'teacher').glob('tray_*.npz'))[-1])
            for k in ('base', 'arm'): [np.testing.assert_array_equal(x, y) for l, n in zip(self.t[k], q[k]) for x, y in zip(l, n)]
            self.assertTrue((Path(d) / 'teacher/estimator.npz').exists())


if __name__ == '__main__': unittest.main()
