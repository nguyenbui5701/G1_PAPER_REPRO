"""Host tests of the GU1 get-up trainer. They need IARL_LATERAL_DATA and IARL_GETUP_MOTION."""
import os, unittest
import numpy as np
from research.active_recovery import getup as gu, lateral_push as lp

DATA, MOTION = os.environ.get('IARL_LATERAL_DATA', ''), os.environ.get('IARL_GETUP_MOTION', '')


@unittest.skipUnless(os.path.isfile(DATA) and os.path.isfile(MOTION), 'data files unavailable')
class GetupTest(unittest.TestCase):
    def test_env_shapes_reference_and_termination(self):
        z, meta = lp.load_data(DATA); M = np.load(MOTION); W = gu.Bodies(z, meta, 24, 2, variants=2); W.step(W.q[:, 7:], 1); E = gu.GetupEnv(W, M, 0); ends = 0
        self.assertLess(M['z'][0], .25); self.assertGreater(M['z'][-1], .7); self.assertLess(np.abs(np.gradient(M['q'], .02, axis=0)).max(), 5.)
        for _ in range(150):
            o, p = E.observe(); self.assertEqual((o.shape, p.shape), ((24, gu.OBS), (24, gu.PRIV))); r, f, d = E.step(np.zeros((24, 29)))
            self.assertTrue(np.isfinite(o).all() and np.isfinite(p).all() and np.isfinite(r).all()); self.assertLessEqual(float(np.abs(W.force / W.peak).max()), 1.0001); ends += (f | d).sum(); E.reset(f | d)
        self.assertGreater(ends, 0)

    def test_clock_and_final_reference(self):
        z, meta = lp.load_data(DATA); W = gu.Bodies(z, meta, 2, 1); W.step(W.q[:, 7:], 1); E = gu.GetupEnv(W, np.load(MOTION), 0)
        E.t[:] = 0; np.testing.assert_allclose(E.ref()[0][0], E.q0[0]); E.t[:] = gu.EASE; np.testing.assert_allclose(E.ref()[0][0], E.rq[0], atol=1e-6); E.t[:] = gu.PRE + E.T + 40; np.testing.assert_allclose(E.ref()[0][0], W.qdef, atol=1e-6)


if __name__ == '__main__': unittest.main()
