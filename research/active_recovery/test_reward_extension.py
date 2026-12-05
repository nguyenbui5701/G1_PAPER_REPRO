"""Focused pure NumPy reference checks, no simulator or optimizer."""
import unittest
import numpy as np
from .reward_extension import RAPSpec, posture_risk, requested_reserve, rap_step

F = np.float32
# Illustrative fixture parameters only; not an approved production treatment.
SPEC = RAPSpec(.002, .25, .01, .35, 1., 0., 0.)


def row(floor=.8, used=0., armed=True, **kw):
    args = dict(risk=F(.6), tilt_pre=F(.3), tilt_post=F(.2),
                capture_pre=F(.5), capture_post=F(.4), requested_ok=True,
                opened=False, eligible=True, boundary=False, safe=True,
                valid=True, enabled=True, spec=SPEC)
    args.update(kw)
    args = {k: np.bool_(v) if isinstance(v, bool) else v for k, v in args.items()}
    return rap_step(np, F(-0.), F(floor), F(used), np.bool_(armed), **args)


class RAPTests(unittest.TestCase):
    def test_static_tilt_and_direction(self):
        d = F([.6, 0, -.8]); zero = F([0,0,0])
        r, theta, ok = posture_risk(np, d, zero, SPEC)
        self.assertTrue(ok); self.assertGreater(r, 0)
        self.assertAlmostEqual(float(theta), np.arccos(.8), places=6)
        self.assertGreater(posture_risk(np, d, F([0,1,0]), SPEC)[0], r)
        self.assertEqual(posture_risk(np, d, F([0,-1,0]), SPEC)[0], r)
        self.assertEqual(posture_risk(np, d, F([0,0,9]), SPEC)[0], r)
        self.assertFalse(posture_risk(np, F([0,0,-2]), zero, SPEC)[2])

    def test_upright_onset_and_world_yaw(self):
        d = F([0,0,-1]); zero = F([0,0,0])
        self.assertEqual(posture_risk(np, d, zero, SPEC)[0], 0)
        self.assertGreater(posture_risk(np, d, F([1,0,0]), SPEC)[0], 0)
        self.assertEqual(posture_risk(np, d, F([0,0,9]), SPEC)[0], 0)
        self.assertFalse(posture_risk(np, d, F([np.nan,0,0]), SPEC)[2])
        self.assertGreater(posture_risk(np, -d, zero, SPEC)[0], 0)

    def test_reserve_and_feasible(self):
        ctrl = np.zeros(29, F); ctrl[0] = .8
        lo, hi, mask = -np.ones(29,F), np.ones(29,F), np.ones(29,int)
        r, feasible, ok = requested_reserve(np, ctrl, lo, hi, mask)
        self.assertTrue(ok and feasible); self.assertAlmostEqual(float(r), .2, places=6)
        ctrl[0] = 1.
        r, feasible, ok = requested_reserve(np, ctrl, lo, hi, mask)
        self.assertEqual(r, 0); self.assertTrue(ok and feasible)
        ctrl[0] = 1.2
        r, feasible, ok = requested_reserve(np, ctrl, lo, hi, mask)
        self.assertEqual(r, 0); self.assertTrue(ok); self.assertFalse(feasible)

    def test_range_masks_and_fixed_bound(self):
        ctrl = np.zeros(29,F); lo = -np.ones(29,F); hi = np.ones(29,F); mask = np.ones(29,int)
        lo[0] = hi[0] = .2; ctrl[0] = .2
        self.assertTrue(requested_reserve(np, ctrl, lo, hi, mask)[1])
        ctrl[0] = .3; self.assertFalse(requested_reserve(np, ctrl, lo, hi, mask)[1])
        mask[0] = 0; self.assertTrue(requested_reserve(np, ctrl, lo, hi, mask)[1])
        mask[1] = 2; self.assertFalse(requested_reserve(np, ctrl, lo, hi, mask)[2])

    def test_open_no_credit(self):
        r = row(armed=False, opened=True, eligible=False, risk=F(.9))
        self.assertTrue(r['armed']); self.assertEqual(r['floor'], F(.9)); self.assertEqual(r['desired'], 0)

    def test_strong_safe_control_no_bias(self):
        lo, hi, mask = -np.ones(29,F), np.ones(29,F), np.ones(29,int)
        a = requested_reserve(np, np.zeros(29,F), lo, hi, mask)
        b = requested_reserve(np, np.ones(29,F), lo, hi, mask)
        self.assertNotEqual(a[0], b[0])
        x, y = row(requested_ok=a[1]), row(requested_ok=b[1])
        self.assertGreater(x['desired'], 0); self.assertEqual(x['desired'], y['desired'])
        self.assertLessEqual(y['desired'], F(.0005)); self.assertFalse(y['bad'])

    def test_worsening_no_credit_and_no_delayed_recredit(self):
        for kw in (dict(tilt_post=F(.4)), dict(capture_post=F(.6)), dict(requested_ok=False)):
            a = row(**kw); self.assertEqual(a['desired'], 0); self.assertFalse(a['bad'])
            self.assertEqual(row(floor=a['floor'], used=a['used'])['desired'], 0)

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
        for a in (row(risk=F(np.nan)), row(armed=False), row(opened=True), row(valid=False),
                  row(tilt_post=F(-.1)), row(capture_post=F(1.1))):
            self.assertTrue(a['bad']); self.assertEqual(a['delivered'].tobytes(), F(-0.).tobytes())
        with self.assertRaises(ValueError): row(requested_ok=np.int32(1))
        with self.assertRaises(ValueError): row(risk=np.float64(.5))

    def test_vector_scalar_identity(self):
        a = rap_step(np, F([-0., -0.]), F([.8,.8]), F([0,0]), np.array([True,True]),
                     risk=F([.6,.6]), tilt_pre=F([.3,.3]), tilt_post=F([.2,.2]),
                     capture_pre=F([.5,.5]), capture_post=F([.4,.4]),
                     requested_ok=np.array([True,True]), opened=np.array([False,False]),
                     eligible=np.array([True,True]), boundary=np.array([False,False]),
                     safe=np.array([True,False]), valid=np.array([True,True]), enabled=True, spec=SPEC)
        for key in a:
            np.testing.assert_array_equal(a[key], np.asarray([row()[key],row(safe=False)[key]]))


from .reward_extension import RecoverySpec, recovery_initial, recovery_step

# Illustrative only; absolute caps reuse V1 completion proxy limits.
REC = RecoverySpec(5, 3, .002, .25, .01, .20, np.sin(np.deg2rad(7.5))**2, 0., 0.)
GOOD = (.1, .01, .6, .7)


def rec(old=None, scores=(.6, .2, .3, .4), **kw):
    args = dict(supported=True, opened=False, eligible=True, boundary=False,
                safe=True, valid=True, enabled=True, spec=REC)
    args.update(kw)
    args = {k: np.asarray(v, np.bool_) if isinstance(v, bool) else v for k, v in args.items()}
    return recovery_step(np, F(-0.), recovery_initial(np) if old is None else old,
                         scores=F(scores), **args)


def opening(**kw):
    return rec(opened=True, eligible=False, **kw)['carry']


def block(old, rows=None, **kw):
    out = None
    for s in [GOOD]*REC.ticks if rows is None else rows:
        out = rec(old, s, **kw); old = out['carry']
    return out


class RecoveryTests(unittest.TestCase):
    def test_delayed_useful_progress(self):
        old = opening()
        for s in [(.9,.3,.1,.2)]*2 + [GOOD]*2:
            a = rec(old, s); old = a['carry']; self.assertEqual(a['desired'], 0)
        c = rec(old, GOOD)
        self.assertGreater(c['desired'], 0); self.assertFalse(c['bad'])
        self.assertLessEqual(c['desired'], F(.0005))

    def test_high_risk_no_tracking_windfall(self):
        a = block(opening(scores=(1,.8,.2,.2)), [(1,.8,.8,.8)]*5)
        self.assertEqual(a['desired'], 0); self.assertEqual(a['carry']['best'], 0)

    def test_physical_progress_when_tracking_already_max(self):
        a = block(opening(scores=(.8,.4,1,1)), [(.1,.01,1,1)]*5)
        self.assertGreater(a['desired'], 0)

    def test_single_tracking_axis_improvement(self):
        a = block(opening(scores=(.1,.01,.2,.4)), [(.1,.01,.2,.9)]*5)
        self.assertGreater(a['desired'], 0)

    def test_tail_persistence_and_absolute_bounds(self):
        for rows in [[GOOD]*2+[(.3,.01,.6,.7)]+[GOOD]*2,
                     [(.1,.02,.6,.7)]*5, [(.1,.01,.8,.35)]*5]:
            a = block(opening(), rows)
            self.assertEqual(a['desired'], 0); self.assertFalse(a['bad'])

    def test_loaded_support_tail_only(self):
        old = opening()
        for n in range(5):
            a = rec(old, GOOD, supported=n != 2); old = a['carry']
        self.assertEqual(a['desired'], 0)
        old = opening()
        for n in range(5):
            a = rec(old, GOOD, supported=n >= 2); old = a['carry']
        self.assertGreater(a['desired'], 0)

    def test_unsafe_does_not_consume_safe_opportunity(self):
        a = rec(opening(), GOOD, safe=False)
        b = block(a['carry'], [GOOD]*4)
        self.assertEqual(b['desired'], 0); self.assertEqual(b['carry']['best'], 0)
        c = block(b['carry']); self.assertGreater(c['desired'], 0)
        self.assertEqual(block(c['carry'])['desired'], 0)

    def test_unsafe_open_and_end(self):
        a = block(opening(safe=False)); self.assertEqual(a['desired'], 0)
        old = block(opening(), [GOOD]*4)['carry']
        b = rec(old, GOOD, safe=False); self.assertEqual(b['desired'], 0)
        c = block(b['carry']); self.assertEqual(c['desired'], 0)

    def test_repeat_no_recredit_episode_record(self):
        a = block(opening()); self.assertGreater(a['desired'], 0)
        b = rec(a['carry'], opened=True, eligible=False)
        self.assertEqual(b['carry']['best'], a['carry']['best'])
        self.assertEqual(b['carry']['used'], a['carry']['used'])
        self.assertEqual(block(b['carry'])['desired'], 0)
        self.assertGreater(block(b['carry'], [(.05,.005,.9,.9)]*5)['desired'], 0)

    def test_partial_close_and_reset(self):
        a = rec(opening(), GOOD)
        b = rec(a['carry'], opened=True, eligible=False)
        self.assertEqual(b['desired'], 0); self.assertEqual(b['carry']['ticks'], 0)
        paid = block(b['carry'])['carry']
        c = rec(paid, eligible=False)
        self.assertEqual(c['carry']['best'], paid['best'])
        d = rec(c['carry'], eligible=False, boundary=True)
        self.assertFalse(d['carry']['armed']); self.assertEqual(d['carry']['used'], 0)
        self.assertEqual(d['carry']['best'], 0); self.assertTrue(rec(d['carry'])['bad'])

    def test_disabled_invalid_identity(self):
        for a in (rec(enabled=False, scores=(np.nan,0,0,0)),
                  rec(opening(), scores=(np.nan,0,0,0)), rec(opening(), valid=False),
                  rec(opening(), boundary=True)):
            self.assertEqual(a['delivered'].tobytes(), F(-0.).tobytes())
        self.assertTrue(rec(opening(), valid=False)['bad'])
        with self.assertRaises(ValueError): rec(opening(), supported=np.int32(1))

    def test_cap_and_spec(self):
        old = opening(); old['used'] = np.asarray(.0099, F)
        a = block(old); self.assertLessEqual(a['carry']['used'], F(.01))
        self.assertLessEqual(a['desired'], F(.000101))
        with self.assertRaises(ValueError): RecoverySpec(5,3,.002,.25,.01,1,.8,0,0)

    def test_vector_scalar(self):
        old = block(opening(), [GOOD]*4)['carry']
        bat = {k: np.stack([v,v]) for k,v in old.items()}
        a = recovery_step(np, F([-0.,-0.]), bat, scores=F([GOOD,GOOD]),
                          supported=np.array([True,True]), opened=np.array([False,False]),
                          eligible=np.array([True,True]), boundary=np.array([False,False]),
                          safe=np.array([True,False]), valid=np.array([True,True]), enabled=True, spec=REC)
        b = rec(old, GOOD); c = rec(old, GOOD, safe=False)
        for k in a['carry']:
            np.testing.assert_array_equal(a['carry'][k], np.stack([b['carry'][k],c['carry'][k]]))
        np.testing.assert_array_equal(a['desired'], [b['desired'],c['desired']])


if __name__ == '__main__':
    unittest.main()
