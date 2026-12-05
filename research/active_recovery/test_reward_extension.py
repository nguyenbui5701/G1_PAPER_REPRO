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


from .reward_extension import RecoverySpec, recovery_initial, recovery_step

# Short illustrative block; no production constants approved.
REC = RecoverySpec(3, .002, .25, .01, 0., 0.)


def rec(old=None, scores=(.6, .2, .3, .4), **kw):
    args = dict(opened=False, eligible=True, boundary=False, safe=True,
                valid=True, enabled=True, spec=REC)
    args.update(kw)
    args = {k: np.asarray(v, np.bool_) if isinstance(v, bool) else v for k, v in args.items()}
    return recovery_step(np, F(-0.), recovery_initial(np) if old is None else old,
                         scores=F(scores), **args)


def opening(**kw):
    return rec(opened=True, eligible=False, **kw)['carry']


def block(old, rows, **kw):
    out = None
    for s in rows:
        out = rec(old, s, **kw); old = out['carry']
    return out


class RecoveryTests(unittest.TestCase):
    def test_delayed_useful_progress(self):
        old = opening()
        a = rec(old, (.9, .3, .1, .2))  # necessary transient allowed
        b = rec(a['carry'], (.5, .1, .6, .7))
        c = rec(b['carry'], (.5, .1, .6, .7))
        self.assertEqual(a['desired'], 0); self.assertEqual(b['desired'], 0)
        self.assertGreater(c['desired'], 0); self.assertFalse(c['bad'])
        self.assertLessEqual(c['desired'], F(.0005))

    def test_nonpersistent_or_harmful_no_credit(self):
        for rows in [[(.5,.1,.6,.7),(.5,.1,.3,.4),(.5,.1,.6,.7)],
                     [(.7,.1,.6,.7)]*3, [(.5,.3,.6,.7)]*3,
                     [(.5,.1,.8,.35)]*3]:
            a = block(opening(), rows)
            self.assertEqual(a['desired'], 0); self.assertFalse(a['bad'])

    def test_unsafe_block_consumes_record(self):
        a = rec(opening(), safe=False)
        b = block(a['carry'], [(.5,.1,.6,.7)]*2)
        c = block(b['carry'], [(.5,.1,.6,.7)]*3)
        self.assertEqual(b['desired'], 0); self.assertEqual(c['desired'], 0)
        self.assertEqual(b['carry']['best'], F(.6))

    def test_no_recredit(self):
        a = block(opening(), [(.5,.1,.6,.7)]*3)
        b = block(a['carry'], [(.6,.2,.3,.4)]*3)
        c = block(b['carry'], [(.5,.1,.6,.7)]*3)
        self.assertGreater(a['desired'], 0)
        self.assertEqual(b['desired'], 0); self.assertEqual(c['desired'], 0)

    def test_partial_repeat_boundary(self):
        a = rec(opening(), (.5,.1,.6,.7))
        b = rec(a['carry'], opened=True, eligible=False)
        self.assertEqual(b['desired'], 0); self.assertEqual(b['carry']['ticks'], 0)
        c = rec(b['carry'], eligible=False, boundary=True)
        self.assertFalse(c['carry']['armed']); self.assertEqual(c['carry']['used'], 0)
        self.assertTrue(rec(c['carry'])['bad'])

    def test_disabled_invalid_identity(self):
        for a in (rec(enabled=False, scores=(np.nan,0,0,0)),
                  rec(opening(), scores=(np.nan,0,0,0)),
                  rec(opening(), valid=False)):
            self.assertEqual(a['delivered'].tobytes(), F(-0.).tobytes())
        self.assertTrue(rec(opening(), valid=False)['bad'])

    def test_cap(self):
        old = opening(); old['used'] = np.asarray(.0099, F)
        a = block(old, [(.5,.1,.6,.7)]*3)
        self.assertLessEqual(a['carry']['used'], F(.01))
        b = rec(a['carry'], opened=True, eligible=False)
        self.assertEqual(b['carry']['used'], a['carry']['used'])

    def test_vector_scalar(self):
        old = opening(); bat = {k: np.stack([v,v]) for k,v in old.items()}
        a = recovery_step(np, F([-0.,-0.]), bat, scores=F([[.5,.1,.6,.7]]*2),
                          opened=np.array([False,False]), eligible=np.array([True,True]),
                          boundary=np.array([False,False]), safe=np.array([True,False]),
                          valid=np.array([True,True]), enabled=True, spec=REC)
        b = rec(old, (.5,.1,.6,.7)); c = rec(old, (.5,.1,.6,.7), safe=False)
        for k in a['carry']:
            np.testing.assert_array_equal(a['carry'][k], np.stack([b['carry'][k],c['carry'][k]]))
        np.testing.assert_array_equal(a['desired'], [b['desired'],c['desired']])


if __name__ == '__main__':
    unittest.main()
