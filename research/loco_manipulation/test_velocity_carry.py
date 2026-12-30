"""Tests of V8.2.  TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T (teacher), TRAY_V81S (start, uncalibrated) are needed."""
import json, os, subprocess, sys, tempfile, types, unittest
from pathlib import Path
import numpy as np
from research.loco_manipulation import velocity_carry as V, compare_carry as Q
F, D, O, T, C = V.F, V.D, V.O, V.T, V.C
P = dict(lp1=os.getenv('TRAY_LP1'), scene=os.getenv('TRAY_SCENE'), base=os.getenv('TRAY_V62'), teacher=os.getenv('TRAY_V80T'), policy=os.getenv('TRAY_V81S'))


@unittest.skipUnless(all(P.values()), 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T, TRAY_V81S')
class Velocity(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.a = types.SimpleNamespace(**P, command='eval', threads=2, seed=0, envs=0); cls.files, cls.m, cls.s, _ = V._configure(cls.a); cls.linear = list(D.LINEAR)

    def test_only_the_velocity_estimate_changes(self):
        """A network that returns a constant changes three values of the present and of the history, nothing else; without a network it is V8.0."""
        k = D.FRAMES * D.ROW + D.DELAYS; net = [(np.zeros((k, 4), np.float32), np.zeros(4, np.float32)), (np.zeros((4, 3), np.float32), np.array([.1, .2, .3], np.float32))]; out = []
        for make, lin in ((D.Carry, self.linear), (V.Carry, self.linear), (V.Carry, V.Maps(self.linear, net))):
            D.LINEAR = lin; E = make(self.files, 6, 2, 3); out.append(E.observe())
        D.LINEAR = self.linear; np.testing.assert_array_equal(out[0][0], out[1][0]); a, b = out[1][0], out[2][0]; np.testing.assert_allclose(b[:, :3], [[.1, .2, .3]] * 6, atol=1e-6)
        h = lambda o: o[:, T.OBS + O.OBJ:].reshape(6, C.FRAMES, -1); np.testing.assert_array_equal(np.delete(a[:, :T.OBS + O.OBJ], [0, 1, 2], 1), np.delete(b[:, :T.OBS + O.OBJ], [0, 1, 2], 1)); w = np.r_[C.SEE:C.SEE + 3]; np.testing.assert_array_equal(np.delete(h(a), w, 2), np.delete(h(b), w, 2)); np.testing.assert_allclose(h(b)[:, 0, w], [[.1, .2, .3]] * 6, atol=1e-6); np.testing.assert_array_equal(out[1][1], out[2][1])

    def test_fit_beats_the_linear_maps_after_a_push(self):
        D.LINEAR = list(self.linear); p = F.load(P['policy']); r = V.fit(self.files, F.bind(p, self.m, self.s), np.exp(p['log_std']), 2, n=192, steps=300, rounds=1, updates=1500, batch=512); D.LINEAR = list(self.linear)
        for k in ('all', '100ms', '200ms'): self.assertLess(r['network'][k], .9 * r['linear'][k], (k, r))

    def test_command_lines(self):
        with tempfile.TemporaryDirectory() as d:
            a = [x for k, v in P.items() for x in ('--' + k, v)]; env = dict(os.environ, JAX_PLATFORMS='cpu'); out = Path(d) / 's'; r = subprocess.run([sys.executable, V.__file__, 'check', *a, '--out', str(out), '--threads', '2'], env=env, capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:]); self.assertIn('VELOCITY_TEST', r.stdout)
            r = json.loads((out / 'result.json').read_text()); new = out / r['best']; x, y = np.load(P['policy']), np.load(new); self.assertEqual((new.name, r['start'], y['velocity__2__w'].shape[1]), ('student.npz', T.sha(P['policy']), 3))
            for k in x.files:
                if k.split('__')[0] in ('base', 'arm', 'encoder', 'linear', 'mean', 'std'): np.testing.assert_array_equal(x[k], y[k])
            first = np.load(out / 'tray_0000000000.npz'); [np.testing.assert_array_equal(first[k], y[k]) for k in y.files if k.startswith('velocity')]
            a[-1] = str(new); r = subprocess.run([sys.executable, Q.__file__, *a, '--before', P['policy'], '--out', d + '/c.json', '--threads', '2', '--lanes', '8', '--sweep-lanes', '1', '--quick'], env=env, capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:]); self.assertEqual(set(json.loads(Path(d, 'c.json').read_text())['table']), {'base', 'teacher', 'student', 'student_before'})
            r = subprocess.run([sys.executable, V.__file__, 'eval', *a, '--threads', '2', '--eval-lanes', '4'], env=env, capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:]); self.assertNotIn('VELOCITY_FIT', r.stdout)


if __name__ == '__main__': unittest.main()
