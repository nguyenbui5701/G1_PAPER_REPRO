"""Tests of V8.1 and of the comparison.  TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T (teacher) and TRAY_V80S (student) are needed."""
import json, os, subprocess, sys, tempfile, types, unittest
from pathlib import Path
import numpy as np
from research.loco_manipulation import finetune_carry as F, compare_carry as Q
D, O, T, C = F.D, F.O, F.T, F.C
P = dict(lp1=os.getenv('TRAY_LP1'), scene=os.getenv('TRAY_SCENE'), base=os.getenv('TRAY_V62'), teacher=os.getenv('TRAY_V80T'), policy=os.getenv('TRAY_V80S'))


@unittest.skipUnless(all(P.values()), 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T, TRAY_V80S')
class Finetune(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.a = types.SimpleNamespace(**P, command='eval', threads=2, seed=0, envs=256); cls.X = F.task(cls.a); cls.files = T.load_scene(P['scene']); _, cls.m, cls.s = T.load_lp1(P['lp1']); cls.linear = D.LINEAR

    def setUp(self): D.LINEAR = self.linear

    def test_start_is_the_v80_student(self):
        p, h = self.X.start_params(self.a, None); self.assertEqual(h, T.sha(P['policy'])); E = D.Carry(self.files, 12, 2, 5); o, s = E.observe(); u = self.X.numpy_policy(p, self.m, self.s)(o)
        q = o.copy(); q[:, 10] += np.where(q[:, 10] > 0, .09, .05) * np.tanh(q[:, 10] / .03); old = C.student_policy(*C.load_policy(P['policy']), self.m, self.s); np.testing.assert_allclose(u, old(o), atol=1e-6); np.testing.assert_allclose(F.bind(dict(p, side=[(np.array([.09, .05]), np.zeros(2))]), self.m, self.s)(o), old(q), atol=1e-5); np.testing.assert_allclose(u, F.policy(P['policy'], self.m, self.s)(o), atol=1e-6); o[:, T.OBS:T.OBS + O.OBJ] = 9.; np.testing.assert_array_equal(u, self.X.numpy_policy(p, self.m, self.s)(o)); self.assertEqual(p['value'][0][0].shape[0], s.shape[1])

    def test_estimator_comes_from_the_student_file(self): z = np.load(P['policy']); [np.testing.assert_array_equal(D.LINEAR[k][0], z[f'linear__{k}__w']) for k in range(3)]

    def test_comparison_protocol(self):
        """Zero command in the first second, pushes only in their task, success only without a loss."""
        seen = []; pol = F.policy(P['policy'], self.m, self.s)
        def spy(o): seen.append(o[:, 9:12].copy()); return pol(o)
        why, K, spec, late = Q.run(self.files, spy, self.linear, 16, 2, 'command', steps=80); self.assertEqual(np.abs(np.array(seen)[:50]).max(), np.abs(np.array(seen)[0]).max()); self.assertGreater(np.abs(np.array(seen)[55] - np.array(seen)[0]).max(), .05); self.assertEqual((len(why), len(spec)), (16, 16)); self.assertLessEqual(set(why), {0, 1, 2})
        a = Q.run(self.files, pol, self.linear, 16, 2, None, steps=300, shove=(np.full(16, 2.5), np.zeros(16)))[0]; b = Q.run(self.files, pol, self.linear, 16, 2, None, steps=300, shove=(np.zeros(16), np.zeros(16)))[0]; self.assertGreater((a > 0).sum(), (b > 0).sum() + 5)

    def test_command_lines(self):
        with tempfile.TemporaryDirectory() as d:
            a = [x for k, v in P.items() for x in ('--' + k, v)]; env = dict(os.environ, JAX_PLATFORMS='cpu'); out = Path(d) / 's'; r = subprocess.run([sys.executable, F.__file__, 'check', *a, '--out', str(out), '--threads', '2'], env=env, capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = json.loads((out / 'result.json').read_text()); self.assertEqual((r['schema'], r['start'], set(r['by_delay'])), (D.SCHEMA, T.sha(P['policy']), {'0ms', '20ms', '40ms'})); new = out / r['best']; self.assertEqual((new.name, r['best_sha256'], 'uncalibrated' in r), ('student.npz', T.sha(new), True)); self.assertEqual(F.load(new)['side'][0][0].tolist(), r['side']); x, y = np.load(P['policy']), np.load(new)
            for k in x.files:
                if k.split('__')[0] in ('base', 'arm', 'encoder', 'linear', 'mean', 'std'): np.testing.assert_array_equal(x[k], y[k])
            last = np.load(sorted(out.glob('tray_*.npz'))[-1]); [self.assertGreater(np.abs(x[k] - last[k]).max(), 0) for k in ('frame__0__w', 'student__0__w', 'film__0__w', 'residual__0__w')]; a[-1] = str(new); r = subprocess.run([sys.executable, Q.__file__, *a, '--before', P['policy'], '--out', d + '/c.json', '--threads', '2', '--lanes', '8', '--sweep-lanes', '1', '--quick'], env=env, capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = json.loads(Path(d, 'c.json').read_text()); self.assertEqual(set(r['table']), {'base', 'teacher', 'student', 'student_before'}); self.assertEqual(set(r['sweep']), {'base', 'teacher', 'student'})


if __name__ == '__main__': unittest.main()
