"""Tests of V8.3.  TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T, TRAY_V81D and TRAY_V82D (student folders of V8.1 and V8.2) are needed."""
import json, os, tempfile, types, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from research.loco_manipulation import sprint_carry as S
F, D, O, T, C, V = S.F, S.D, S.O, S.T, S.C, S.V
P = dict(lp1=os.getenv('TRAY_LP1'), scene=os.getenv('TRAY_SCENE'), base=os.getenv('TRAY_V62'), teacher=os.getenv('TRAY_V80T'), v81=os.getenv('TRAY_V81D'), v82=os.getenv('TRAY_V82D'))
EV = {k: dict(lanes=4, held=4, falls=0, stable=[4, 4], mean_error=[0, 0, 0], tilt_mean=1.) for k in O.SUITES}


@unittest.skipUnless(all(P.values()), 'needs TRAY_LP1, TRAY_SCENE, TRAY_V62, TRAY_V80T, TRAY_V81D, TRAY_V82D')
class Sprint(unittest.TestCase):
    def setUp(self):
        self.a = types.SimpleNamespace(**P, policy=str(Path(P['v82']) / 'tray_0000000000.npz'), command='train', out=None, threads=2, seed=0, envs=64, unroll=4, minibatches=2, epochs=1, steps=0, eval_every=256, eval_lanes=4, final_lanes=4, max_hours=1., margin=30, gamma=.99, lam=.95, entropy=1e-3, keep=.02, critic_warmup=1, level=1., raise_below=4.)
        p = mock.patch.object(D, 'configure', V.configure); p.start(); self.addCleanup(p.stop)

    def test_blend_is_the_mean_and_keeps_the_frozen_parts(self):
        c = S.candidates(self.a); self.assertEqual({k: len(v) for k, v in c.items()}, dict(v82_start=1, v82_best=1, v82_mean=13, v82_early=4, v81_mean=7, both=14)); q = [F.load(p) for p in c['v82_early']]; b = S.blend(c['v82_early'])
        np.testing.assert_allclose(b['student'][1][0], np.mean([x['student'][1][0] for x in q], 0), atol=1e-6); np.testing.assert_array_equal(b['base'][0][0], q[0]['base'][0][0])
        for p in c['both']: np.testing.assert_array_equal(F.load(p)['base'][0][0], q[0]['base'][0][0])

    def trial(self, name, values, limit=1e9, trial=True):
        """`values`: points of the blocks after the start (100). The training itself is real, only the evaluation is replaced."""
        with tempfile.TemporaryDirectory() as d:
            self.a.out = d; left = iter(values)
            with mock.patch.object(C, 'evaluate', lambda *q, **k: EV), mock.patch.object(S, 'points', lambda ev: next(left)): best, top, seen = S.sprint(self.a, self.a.policy, name, limit, dict(points=100., ev=EV), trial=trial)
            z = np.load(best); first = np.load(Path(d) / name / 'tray_0000000000.npz'); last = np.load(sorted((Path(d) / name).glob('tray_*.npz'))[-1]); np.testing.assert_array_equal(z['velocity__0__w'], first['velocity__0__w']); return Path(best).name, seen, np.abs(last['student__0__w'] - first['student__0__w']).max(), np.exp(last['log_std'])

    def test_a_trial_is_one_block(self): self.assertEqual(self.trial('large', [0, 110.] * 9)[1], [100., 110.])

    def test_a_continuation_stops_after_two_blocks_without_a_new_best(self):
        seq = [140., 150., 145., 149., 170.]; name, seen, moved, _ = self.trial('pushes', [x for v in seq for x in (v, v)], trial=False); self.assertEqual(seen, [100.] + seq[:4]); self.assertGreater(moved, 0)

    def test_quiet_noise(self): T_ = self.trial('quiet', [0.] * 9); self.assertEqual(T_[1], [100., 0.])

    def test_free_tray_changes_only_the_price_of_moving_the_tray(self):
        files, *_ = D.configure(self.a); A, B = (k(files, 16, 2, 4) for k in (V.Carry, S.FreeTray)); u = np.random.default_rng(0).normal(size=(16, T.ACT)).astype(np.float32) * .3
        for E in (A, B): E.reset(np.ones(16, bool))
        for _ in range(3): b = A.before[:, :2].copy(); x, y = A.step(u), B.step(u)
        np.testing.assert_array_equal(A.q, B.q); f = A.features(); ok = ~(x[1] | x[2]); gain = .3 * S.hub(((A.v[:, 35:37] - b) ** 2).sum(1) / T.DT ** 2) + .2 * S.hub((f['tv'][:, :2] ** 2).sum(1) / .15 ** 2) - .3 * np.exp(-(f['tw'][:, :2] ** 2).sum(1)); self.assertTrue(ok.any())
        np.testing.assert_allclose((y[0] - x[0])[ok], T.DT * gain[ok], atol=1e-5); np.testing.assert_array_equal(x[0][~ok], y[0][~ok])

    def test_pushes_come_twice_as_often(self): files, *_ = D.configure(self.a); self.assertEqual(S.Pushed(files, 4, 2, 1).push_every, (50, 100)); self.assertEqual(V.Carry(files, 4, 2, 1).push_every, (100, 200))


if __name__ == '__main__': unittest.main()
