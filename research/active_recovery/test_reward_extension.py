"""Focused pure NumPy reference checks, no simulator or optimizer."""
import unittest
import numpy as np
from .reward_extension import RAPSpec, outward_risk, requested_reserve, rap_step

F = np.float32
# Illustrative fixture parameters only; not an approved production treatment.
SPEC = RAPSpec(.002, .25, .01, .10, 1.)


def row(floor=.8, used=0., armed=True, **kw):
    args = dict(risk=F(.6), reserve=F(.5), opened=False, eligible=True,
                boundary=False, safe=True, valid=True, enabled=True, spec=SPEC)
    args.update(kw)
    args = {k: np.bool_(v) if isinstance(v, bool) else v for k, v in args.items()}
    return rap_step(np, F(-0.), F(floor), F(used), np.bool_(armed), **args)


class RAPTests(unittest.TestCase):
    def test_direction(self):
        d = F([.6, 0, -.8])
        self.assertAlmostEqual(float(outward_risk(np, d, F([0, 1, 0]), SPEC)[0]), .6, places=6)
        self.assertEqual(outward_risk(np, d, F([0, -1, 0]), SPEC)[0], 0)
        self.assertEqual(outward_risk(np, d, F([0, 0, 9]), SPEC)[0], 0)
        self.assertFalse(outward_risk(np, F([0, 0, -2]), F([0, 0, 0]), SPEC)[1])

    def test_reserve(self):
        ctrl = np.zeros(29, F); ctrl[0] = .8
        r, ok = requested_reserve(np, ctrl, -np.ones(29, F), np.ones(29, F), np.ones(29, int))
        self.assertTrue(ok); self.assertAlmostEqual(float(r), .2, places=6)
        ctrl[0] = 1.2
        self.assertEqual(requested_reserve(np, ctrl, -np.ones(29, F), np.ones(29, F), np.ones(29, int))[0], 0)

    def test_open_no_credit(self):
        r = row(armed=False, opened=True, eligible=False, risk=F(.9))
        self.assertTrue(r['armed']); self.assertEqual(r['floor'], F(.9)); self.assertEqual(r['desired'], 0)

    def test_safe_progress_and_reserve(self):
        a, b = row(reserve=F(0)), row(reserve=F(1))
        self.assertGreater(a['desired'], 0); self.assertGreater(b['desired'], a['desired'])
        self.assertLessEqual(b['desired'], F(.0005)); self.assertFalse(b['bad'])

    def test_oscillation_no_recredit(self):
        a = row(); b = row(floor=a['floor'], used=a['used'], risk=F(.9))
        c = row(floor=b['floor'], used=b['used'], risk=F(.6))
        self.assertEqual(b['desired'], 0); self.assertEqual(c['desired'], 0)

    def test_unsafe_progress_not_paid_later(self):
        a = row(safe=False); b = row(floor=a['floor'], used=a['used'])
        self.assertEqual(a['desired'], 0); self.assertEqual(b['desired'], 0)

    def test_disabled_and_ineligible_signed_zero(self):
        for a in (row(enabled=False, risk=F(np.nan)), row(eligible=False)):
            self.assertEqual(a['delivered'].tobytes(), F(-0.).tobytes())
            self.assertEqual(a['desired'], 0)

    def test_cap_repeat_boundary(self):
        a = row(used=.0099); self.assertLessEqual(a['used'], F(.01))
        b = row(used=a['used'], opened=True, eligible=False)
        self.assertEqual(b['used'], a['used'])
        c = row(used=b['used'], boundary=True, eligible=False)
        self.assertEqual(c['used'], 0); self.assertFalse(c['armed'])

    def test_invalid_fails_closed(self):
        for a in (row(risk=F(np.nan)), row(armed=False), row(opened=True), row(valid=False)):
            self.assertTrue(a['bad']); self.assertEqual(a['delivered'].tobytes(), F(-0.).tobytes())

    def test_vector_scalar_identity(self):
        a = rap_step(np, F([-0., -0.]), F([.8, .8]), F([0,0]), np.array([True,True]),
                     risk=F([.6,.6]), reserve=F([.5,.5]), opened=np.array([False,False]),
                     eligible=np.array([True,True]), boundary=np.array([False,False]),
                     safe=np.array([True,False]), valid=np.array([True,True]), enabled=True, spec=SPEC)
        for key in a:
            np.testing.assert_array_equal(a[key], np.asarray([row()[key],row(safe=False)[key]]))


if __name__ == '__main__':
    unittest.main()
