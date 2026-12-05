"""Focused pure NumPy reference checks, no simulator or optimizer."""
import unittest
import numpy as np
from .reward_extension import RAPSpec, posture_risk, requested_reserve, rap_step, rap_initial

F = np.float32
# Illustrative fixture parameters only; not an approved production treatment.
SPEC = RAPSpec(.002, .25, .01, .35, 1., .06, np.deg2rad(30), .5, 0., 0.)


def row(floor=.8, used=0., armed=True, **kw):
    args = dict(risk_pre=F(.8), risk=F(.6), tilt_pre=F(.3), tilt_post=F(.2),
                capture_pre=F(.5), capture_post=F(.4), requested_ok=True, supported=True,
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
        self.assertAlmostEqual(float(posture_risk(np, d, F([0,0,9]), SPEC)[0]), float(r), places=6)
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
        r = row(floor=1., armed=False, opened=True, eligible=False, risk=F(.9))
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
            self.assertEqual(row(floor=a['floor'], used=a['used'], risk_pre=F(.6))['desired'], 0)

    def test_oscillation_no_recredit(self):
        a = row(); b = row(floor=a['floor'], used=a['used'], risk=F(.9))
        c = row(floor=b['floor'], used=b['used'], risk=F(.6))
        self.assertEqual(b['desired'], 0); self.assertEqual(c['desired'], 0)

    def test_unsafe_progress_not_paid_later(self):
        a = row(safe=False); b = row(floor=a['floor'], used=a['used'], risk_pre=F(.6))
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
        self.assertEqual(c['used'], 0); self.assertEqual(c['floor'], 1); self.assertFalse(c['armed'])

    def test_invalid_fails_closed(self):
        for a in (row(risk=F(np.nan)), row(armed=False), row(opened=True), row(valid=False),
                  row(tilt_post=F(-.1)), row(capture_post=F(1.1))):
            self.assertTrue(a['bad']); self.assertEqual(a['delivered'].tobytes(), F(-0.).tobytes())
        with self.assertRaises(ValueError): row(requested_ok=np.int32(1))
        with self.assertRaises(ValueError): row(risk=np.float64(.5))

    def test_vector_scalar_identity(self):
        a = rap_step(np, F([-0., -0.]), F([.8,.8]), F([0,0]), np.array([True,True]),
                     risk_pre=F([.8,.8]), risk=F([.6,.6]), tilt_pre=F([.3,.3]), tilt_post=F([.2,.2]),
                     capture_pre=F([.5,.5]), capture_post=F([.4,.4]),
                     requested_ok=np.array([True,True]), supported=np.array([True,True]), opened=np.array([False,False]),
                     eligible=np.array([True,True]), boundary=np.array([False,False]),
                     safe=np.array([True,False]), valid=np.array([True,True]), enabled=True, spec=SPEC)
        for key in a:
            np.testing.assert_array_equal(a[key], np.asarray([row()[key],row(safe=False)[key]]))


    def test_continuous_upright_crossing(self):
        angles = np.linspace(-2e-5, 2e-5, 4097, dtype=F)
        g = np.stack([np.sin(angles), np.zeros_like(angles), -np.cos(angles)], axis=-1)
        w = np.broadcast_to(F([0,-1,0]), g.shape)
        risk, _, valid = posture_risk(np, g, w, SPEC)
        self.assertTrue(valid.all())
        self.assertLess(float(np.max(np.abs(np.diff(risk)))), 1e-6)
        self.assertLess(float(np.ptp(risk)), 1e-3)

    def test_random_pitch_projection_and_yaw_invariance(self):
        rng = np.random.default_rng(60203)
        angle = rng.uniform(-1.2, 1.2, 4096).astype(F)
        speed = rng.uniform(-8, 8, 4096).astype(F)
        g = np.stack([np.sin(angle), np.zeros_like(angle), -np.cos(angle)], axis=-1)
        w = np.stack([np.zeros_like(speed), speed, np.zeros_like(speed)], axis=-1)
        actual, tilt, valid = posture_risk(np, g, w, SPEC)
        # Independent analytic rotation in the pitch plane, below angle cap.
        t0 = np.abs(angle.astype(np.float64)); t1 = np.abs(angle.astype(np.float64) + SPEC.projection_dt * speed)
        outward = np.maximum(0, t1-t0) / SPEC.projection_dt
        expected = .5*(t0/(t0+SPEC.tilt_ref)+outward/(outward+SPEC.rate_ref))
        self.assertTrue(valid.all()); np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
        yaw = (rng.uniform(-20,20,4096).astype(F)[:,None] * g)
        stationary = posture_risk(np, g, np.zeros_like(g), SPEC)[0]
        np.testing.assert_allclose(posture_risk(np,g,yaw,SPEC)[0], stationary, atol=2e-6, rtol=1e-5)

    def test_absolute_envelope_and_support(self):
        for kw in (dict(tilt_pre=F(1),tilt_post=F(1)), dict(capture_pre=F(1),capture_post=F(1)),
                   dict(supported=False), dict(risk_pre=F(.5))):
            self.assertEqual(row(**kw)['desired'], 0)
        self.assertGreater(row(tilt_pre=F(.7),tilt_post=F(.3),capture_pre=F(.8),capture_post=F(.4))['desired'], 0)

    def test_blocked_progress_not_repaid_but_next_safe_delta_credited(self):
        a = row(safe=False, risk=F(.4))
        self.assertEqual(a['desired'],0); self.assertEqual(a['floor'],F(.8))
        b = row(floor=a['floor'],used=a['used'],risk_pre=F(.4),risk=F(.4))
        self.assertEqual(b['desired'],0)
        c = row(floor=b['floor'],used=b['used'],risk_pre=F(.4),risk=F(.35))
        self.assertAlmostEqual(float(c['desired']), .002*.05, places=9)
        self.assertEqual(c['floor'],F(.35))

    def test_episode_record_repeat_close_and_real_reset(self):
        a = row(); b = row(floor=a['floor'],used=a['used'],eligible=False)
        self.assertEqual(b['floor'],a['floor']); self.assertFalse(b['armed'])
        c = row(floor=b['floor'],used=b['used'],armed=False,opened=True,eligible=False,risk=F(.9))
        self.assertEqual(c['floor'],a['floor']); self.assertEqual(c['desired'],0)
        d = row(floor=c['floor'],used=c['used'],risk_pre=F(.9),risk=F(.6))
        self.assertEqual(d['desired'],0)
        e = row(floor=d['floor'],used=d['used'],risk_pre=F(.6),risk=F(.5))
        self.assertGreater(e['desired'],0)
        f = row(floor=e['floor'],used=e['used'],eligible=False,boundary=True)
        for k,v in rap_initial(np).items(): np.testing.assert_array_equal(f[k],v)

    def test_zero_open_no_deliberate_instability_credit(self):
        a = row(floor=1.,armed=False,opened=True,eligible=False,risk=F(0))
        b = row(floor=a['floor'],used=a['used'],risk_pre=F(.5),risk=F(.01))
        self.assertEqual(b['desired'],0)  # intentionally conservative, no new record

    def test_randomized_batched_sequences(self):
        rng = np.random.default_rng(602031); n = 256
        state = rap_initial(np,(n,)); base=F(np.full(n,-0.))
        total=np.zeros(n,np.float64); prev=F(rng.uniform(0,1,n))
        for t in range(128):
            boundary = np.full(n,t==127); opened=np.full(n,t in (0,64)); eligible=~(boundary|opened)
            post=F(rng.uniform(0,1,n)); safe=rng.random(n)>.15; supported=rng.random(n)>.15
            requested_ok=rng.random(n)>.15; valid=np.ones(n,bool)
            tilt_pre=F(rng.uniform(0,.9,n)); tilt_post=F(rng.uniform(0,.9,n))
            capture_pre=F(rng.uniform(0,1,n)); capture_post=F(rng.uniform(0,1,n))
            old=state; out=rap_step(np,base,**old,risk_pre=prev,risk=post,
                tilt_pre=tilt_pre,tilt_post=tilt_post,capture_pre=capture_pre,capture_post=capture_post,
                requested_ok=requested_ok,supported=supported,opened=opened,eligible=eligible,
                boundary=boundary,safe=safe,valid=valid,enabled=True,spec=SPEC)
            self.assertFalse(out['bad'].any()); reward=out['desired']; total+=reward
            permitted=eligible&safe&supported&requested_ok&(tilt_post<=tilt_pre)&(capture_post<=capture_pre)&(tilt_post<=F(SPEC.tilt_limit))&(capture_post<=F(SPEC.capture_limit))
            self.assertTrue(np.all(reward[~permitted]==0)); self.assertTrue(np.all(reward>=0))
            ceiling=F(SPEC.weight)*np.maximum(0,np.minimum(np.minimum(old['floor']-post,prev-post),F(SPEC.progress_cap)))
            self.assertTrue(np.all(reward<=ceiling+1e-9)); self.assertTrue(np.all(total<=SPEC.episode_cap+1e-8))
            self.assertTrue(np.all(np.signbit(out['delivered'][reward==0])))
            if not boundary.any(): self.assertTrue(np.all(out['floor']<=old['floor']))
            state={k:out[k] for k in old}; prev=post
        self.assertTrue(np.any(total>0))

    def test_nonfinite_and_shape_errors(self):
        for g,w in [(F([0,0,0]),F([0,0,0])),(F([0,0,-1]),F([np.inf,0,0])),(F([np.nan,0,-1]),F([0,0,0]))]:
            r,theta,ok=posture_risk(np,g,w,SPEC); self.assertFalse(ok); self.assertEqual(r,0); self.assertEqual(theta,0)
        with self.assertRaises(ValueError): posture_risk(np,F([0,0,-1]),F([0,0]),SPEC)
        with self.assertRaises(ValueError): row(supported=np.int32(1))
        self.assertTrue(row(risk_pre=F(np.nan))['bad'])


from .reward_extension import (RecoverySpec, recovery_initial, recovery_step,
                               combined_initial, combine_step)

REC = RecoverySpec(3,.002,.25,.002,.01,.20,np.sin(np.deg2rad(7.5))**2,0.,0.,.2,.03)
GOOD = (.1,.01,.6,.7)


def rec(old=None, scores=(.6,.2,.3,.4), **kw):
    args = dict(supported=True,opened=False,eligible=True,boundary=False,safe=True,valid=True,enabled=True,spec=REC)
    args.update(kw)
    args = {k:np.asarray(v,np.bool_) if isinstance(v,bool) else v for k,v in args.items()}
    return recovery_step(np,F(-0.),recovery_initial(np) if old is None else old,scores=F(scores),**args)


def opening(**kw): return rec(opened=True,eligible=False,**kw)['carry']


def tail(old, scores=GOOD, **kw):
    for _ in range(REC.tail_ticks):
        out=rec(old,scores,**kw); old=out['carry']
    return out


def combined(old=None, rap=0., rec=0., **kw):
    args=dict(opened=False,eligible=True,boundary=False,safe=True,valid=True,enabled=True,episode_cap=.01)
    args.update(kw)
    args={k:np.bool_(v) if isinstance(v,bool) and k!='enabled' else v for k,v in args.items()}
    return combine_step(np,F(-0.),combined_initial(np) if old is None else old,rap=F(rap),rec=F(rec),**args)


class RecoveryTests(unittest.TestCase):
    def test_transient_and_short_tail(self):
        old=opening()
        a=rec(old,(.9,.3,.1,.2)); self.assertEqual(a['desired'],0)
        b=tail(a['carry']); self.assertGreater(b['desired'],0) # paid at tick 4, before old K=5
        self.assertEqual(rec(b['carry'],eligible=False)['desired'],0)

    def test_high_risk_unsupported_and_weak_tracking(self):
        for scores,kw in [((1,.8,.8,.8),{}),((.1,.02,.8,.8),{}),(GOOD,dict(supported=False)),((.1,.01,.02,.02),{})]:
            a=tail(opening(scores=(.9,.3,.01,.01)),scores,**kw)
            self.assertEqual(a['desired'],0); self.assertFalse(a['bad'])

    def test_physical_progress_and_tracking_sacrifice(self):
        for track in [(.94,.95),(1.,1.)]:
            a=tail(opening(scores=(.8,.3,.95,.95)),(.05,.002,*track))
            self.assertGreater(a['desired'],0)
        self.assertEqual(tail(opening(scores=(.8,.3,.95,.95)),(.05,.002,.91,.95))['desired'],0)

    def test_tracking_only_no_credit(self):
        self.assertEqual(tail(opening(scores=(.1,.01,.2,.2)),(.1,.01,.9,.9))['desired'],0)

    def test_tail_break_and_recovery(self):
        for kw in [dict(safe=False),dict(supported=False)]:
            old=rec(opening(),GOOD)['carry']; a=rec(old,GOOD,**kw)
            self.assertEqual(a['carry']['ticks'],0); self.assertEqual(a['desired'],0)
            b=rec(a['carry'],GOOD); c=rec(b['carry'],GOOD)
            self.assertEqual(c['desired'],0); self.assertGreater(rec(c['carry'],GOOD)['desired'],0)

    def test_no_oscillation_or_static_credit(self):
        a=tail(opening()); b=tail(a['carry'],(.18,.015,.6,.7)); c=tail(b['carry'])
        self.assertGreater(a['desired'],0); self.assertEqual(b['desired'],0); self.assertEqual(c['desired'],0)

    def test_harder_repeat_and_event_cap(self):
        a=tail(opening(scores=(.9,.3,.1,.1)),(.01,.001,.99,.99))
        b=rec(a['carry'],scores=(.95,.3,.05,.05),opened=True,eligible=False)
        c=tail(b['carry'],(.1,.01,.85,.85))
        self.assertGreater(a['desired'],0); self.assertGreater(c['desired'],0)
        self.assertEqual(b['carry']['event_used'],0); self.assertEqual(b['carry']['used'],a['carry']['used'])
        self.assertEqual(tail(c['carry'],(.1,.01,.85,.85))['desired'],0)

    def test_partial_and_boundary_no_windfall(self):
        a=rec(opening(),GOOD); b=rec(a['carry'],GOOD); c=rec(b['carry'],eligible=False)
        self.assertEqual(c['desired'],0); self.assertEqual(c['carry']['ticks'],0)
        d=rec(c['carry'],eligible=False,boundary=True)
        for k,v in recovery_initial(np).items(): np.testing.assert_array_equal(d['carry'][k],v)
        self.assertTrue(rec(d['carry'])['bad'])

    def test_invalid_and_disabled_identity(self):
        for a in [rec(enabled=False,scores=(np.nan,0,0,0)),rec(opening(),scores=(np.nan,0,0,0)),rec(opening(),valid=False),rec(opening(),boundary=True)]:
            self.assertEqual(a['delivered'].tobytes(),F(-0.).tobytes())
        self.assertTrue(rec(opening(),valid=False)['bad'])
        with self.assertRaises(ValueError): rec(opening(),supported=np.int32(1))

    def test_caps(self):
        old=opening(); old['used']=np.asarray(.00995,F); old['event_used']=np.asarray(.00198,F)
        a=tail(old); self.assertLessEqual(a['carry']['used'],F(.01)); self.assertLessEqual(a['carry']['event_used'],F(.002)); self.assertLessEqual(a['desired'],F(.000021))
        with self.assertRaises(ValueError): RecoverySpec(3,.002,.25,.002,.01,1,.8,0,0,.2,.03)

    def test_vector_scalar(self):
        old=rec(rec(opening(),GOOD)['carry'],GOOD)['carry']; bat={k:np.stack([v,v]) for k,v in old.items()}
        a=recovery_step(np,F([-0.,-0.]),bat,scores=F([GOOD,GOOD]),supported=np.ones(2,bool),opened=np.zeros(2,bool),eligible=np.ones(2,bool),boundary=np.zeros(2,bool),safe=np.array([True,False]),valid=np.ones(2,bool),enabled=True,spec=REC)
        b=rec(old,GOOD); c=rec(old,GOOD,safe=False)
        for k in a['carry']: np.testing.assert_array_equal(a['carry'][k],np.stack([b['carry'][k],c['carry'][k]]))
        np.testing.assert_array_equal(a['desired'],[b['desired'],c['desired']])

    def test_random_trace_against_independent_oracle(self):
        rng=np.random.default_rng(60406); n=128; old=recovery_initial(np,(n,)); base=F(np.full(n,-0.))
        anchor=np.zeros((n,4)); best=np.zeros(n); used=np.zeros(n); event_used=np.zeros(n); runs=[[] for _ in range(n)]; positives=0
        quality=lambda z: (2-z[0]-2/np.pi*np.arcsin(np.sqrt(z[1])))/2
        for t in range(128):
            op=t in (0,42,84); bd=t==127; el=not(op or bd)
            scores=F(np.column_stack([rng.uniform(.3,.9,n),rng.uniform(.03,.4,n),rng.uniform(.05,.4,n),rng.uniform(.05,.4,n)])) if op else F(np.column_stack([rng.uniform(0,.24,n),rng.uniform(0,.021,n),rng.uniform(.18,1,n),rng.uniform(.18,1,n)]))
            safe=rng.random(n)>.04; supported=rng.random(n)>.06
            out=recovery_step(np,base,old,scores=scores,supported=supported,opened=np.full(n,op),eligible=np.full(n,el),boundary=np.full(n,bd),safe=safe,valid=np.ones(n,bool),enabled=True,spec=REC)
            expected=np.zeros(n)
            for j,z in enumerate(scores.astype(np.float64)):
                if op: anchor[j]=z; best[j]=quality(z); event_used[j]=0; runs[j]=[]
                elif bd: best[j]=used[j]=event_used[j]=0; runs[j]=[]
                else:
                    ok=safe[j] and supported[j] and z[0]<=F(REC.risk_limit) and z[1]<=F(REC.tilt_limit) and z[0]<=anchor[j,0] and z[1]<=anchor[j,1] and np.all(z[2:]>=np.maximum(F(REC.track_floor),anchor[j,2:]-F(REC.track_slack)))
                    if not ok: runs[j]=[]; continue
                    runs[j].append(quality(z))
                    if len(runs[j])==REC.tail_ticks:
                        q=min(runs[j]); expected[j]=min(REC.weight*max(0,min(q-best[j],REC.progress_cap)),max(0,min(REC.event_cap-event_used[j],REC.episode_cap-used[j])))
                        best[j]=max(best[j],q); used[j]+=expected[j]; event_used[j]+=expected[j]; runs[j]=[]
            self.assertFalse(out['bad'].any()); np.testing.assert_allclose(out['desired'],expected,atol=3e-9,rtol=1e-5)
            np.testing.assert_allclose(out['carry']['best'],best,atol=2e-7,rtol=1e-6)
            self.assertTrue(np.all(np.signbit(out['delivered'][out['desired']==0]))); positives+=np.count_nonzero(out['desired']>0); old=out['carry']
        self.assertGreater(positives,0)


class CombinedTests(unittest.TestCase):
    def test_overlap_across_time(self):
        a=combined(rap=.0004); b=combined(a['carry'],rec=.0003); c=combined(b['carry'],rec=.0003)
        self.assertAlmostEqual(float(a['desired']),.0004,places=9); self.assertEqual(b['desired'],0)
        self.assertAlmostEqual(float(c['desired']),.0002,places=9); self.assertAlmostEqual(float(c['carry']['used']),.0006,places=9)

    def test_same_row_and_shared_cap(self):
        a=combined(rap=.0005,rec=.0004,episode_cap=.0006); b=combined(a['carry'],rap=.0005,rec=.0008,episode_cap=.0006)
        self.assertAlmostEqual(float(a['desired']),.0005,places=9); self.assertLessEqual(b['carry']['used'],F(.0006))
        c=combined(b['carry'],rec=.0002,episode_cap=.0006); self.assertEqual(c['desired'],0)

    def test_repeat_budget_reset_only_boundary(self):
        a=combined(rap=.0005); b=combined(a['carry'],opened=True,eligible=False); c=combined(b['carry'],rec=.0005)
        self.assertEqual(b['carry']['used'],a['carry']['used']); self.assertGreater(c['desired'],0)
        d=combined(c['carry'],boundary=True,eligible=False)
        for k,v in combined_initial(np).items(): np.testing.assert_array_equal(d['carry'][k],v)

    def test_invalid_unsafe_disabled(self):
        for kw in [dict(safe=False),dict(valid=False),dict(eligible=False),dict(opened=True,eligible=False),dict(boundary=True,eligible=False)]:
            a=combined(rap=.0004,**kw); self.assertTrue(a['bad']); self.assertEqual(a['delivered'].tobytes(),F(-0.).tobytes())
        a=combined(rap=np.nan,enabled=False); self.assertFalse(a['bad']); self.assertEqual(a['delivered'].tobytes(),F(-0.).tobytes())

    def test_joint_physical_trace(self):
        angles=[.4,.3,.24,.19,.16,.12]; speeds=[1.5,1.,.5,.2,.1,0.]; captures=[.6,.4,.18,.14,.12,.1]; track=[.3,.32,.45,.55,.6,.7]
        def risk(th,w): return posture_risk(np,F([np.sin(th),0,-np.cos(th)]),F([0,w,0]),SPEC)[0]
        state=rap_initial(np); recstate=recovery_initial(np); joint=combined_initial(np); sums=np.zeros(3)
        flags={k:np.bool_(v) for k,v in dict(requested_ok=True,supported=True,boundary=False,safe=True,valid=True).items()}
        for i in range(6):
            j=max(0,i-1); th=angles[i]; op=np.bool_(i==0); el=~op
            rr=rap_step(np,F(-0.),**state,risk_pre=risk(angles[j],speeds[j]),risk=risk(th,speeds[i]),tilt_pre=F(angles[j]),tilt_post=F(th),capture_pre=F(captures[j]),capture_post=F(captures[i]),opened=op,eligible=el,**flags,enabled=True,spec=SPEC)
            state={k:rr[k] for k in state}; rc=rec(recstate,(captures[i],np.sin(th/2)**2,track[i],track[i]),opened=op,eligible=el); recstate=rc['carry']
            z=combined(joint,rap=rr['desired'],rec=rc['desired'],opened=op,eligible=el); joint=z['carry']; self.assertFalse(z['bad']); sums+=[rr['desired'],rc['desired'],z['desired']]
        self.assertTrue(np.all(sums[:2]>0)); self.assertAlmostEqual(sums[2],max(sums[:2]),places=8); self.assertLess(sums[2],sum(sums[:2]))

    def test_randomized_shared_envelope(self):
        rng=np.random.default_rng(10102); n=256; old=combined_initial(np,(n,)); base=F(np.full(n,-0.)); a=np.zeros(n); b=np.zeros(n); used=np.zeros(n)
        for t in range(128):
            op=t in (0,40,80); bd=t==127; el=not(op or bd); safe=rng.random(n)>.1
            rap=F(rng.uniform(0,.0005,n)*safe*el); rec=F(rng.uniform(0,.0005,n)*safe*el)
            prev=np.maximum(a,b); a=np.zeros(n) if op or bd else a+rap; b=np.zeros(n) if op or bd else b+rec
            expected=np.minimum(np.maximum(0,np.maximum(a,b)-prev),np.maximum(0,.01-used)); used=np.zeros(n) if bd else used+expected
            out=combine_step(np,base,old,rap=rap,rec=rec,opened=np.full(n,op),eligible=np.full(n,el),boundary=np.full(n,bd),safe=safe,valid=np.ones(n,bool),enabled=True,episode_cap=.01)
            self.assertFalse(out['bad'].any()); np.testing.assert_allclose(out['desired'],expected,atol=2e-8,rtol=1e-4); self.assertTrue(np.all(out['carry']['used']<=F(.01))); self.assertTrue(np.all(np.signbit(out['delivered'][out['desired']==0]))); old=out['carry']


    def test_randomized_coupled_rap_rec(self):
        rng=np.random.default_rng(708); n=128; base=F(np.full(n,-0.)); rs=rap_initial(np,(n,)); cs=recovery_initial(np,(n,)); js=combined_initial(np,(n,))
        a=np.zeros(n); b=np.zeros(n); total=np.zeros(n); positives=np.zeros(3,int); overlaps=0
        theta=F(np.zeros(n)); risk=F(np.zeros(n)); capture=F(np.zeros(n))
        for t in range(100):
            op=t in (0,35,70); bd=t==99; el=not(op or bd); flags=dict(opened=np.full(n,op),eligible=np.full(n,el),boundary=np.full(n,bd),safe=rng.random(n)>.04,valid=np.ones(n,bool)); supported=rng.random(n)>.06
            age=t-max(x for x in (0,35,70) if x<=t); factor=np.exp(-age/4)
            th=F(.08+.42*factor+rng.uniform(0,.025,n)); cp=F(.04+.65*factor+rng.uniform(0,.025,n)); tr=F(.25+.65*(1-factor)+rng.uniform(0,.04,n)); g=np.stack([np.sin(th),np.zeros(n,F),-np.cos(th)],axis=-1); w=np.stack([np.zeros(n,F),F(1.5*factor*np.ones(n)),np.zeros(n,F)],axis=-1); rp=posture_risk(np,g,w,SPEC)[0]
            rr=rap_step(np,base,**rs,risk_pre=risk,risk=rp,tilt_pre=theta,tilt_post=th,capture_pre=capture,capture_post=cp,requested_ok=np.ones(n,bool),supported=supported,**flags,enabled=True,spec=SPEC)
            rc=recovery_step(np,base,cs,scores=F(np.stack([cp,np.sin(th/2)**2,tr,tr],axis=-1)),supported=supported,**flags,enabled=True,spec=REC)
            out=combine_step(np,base,js,rap=rr['desired'],rec=rc['desired'],**flags,enabled=True,episode_cap=.01)
            self.assertFalse(np.any(rr['bad']|rc['bad']|out['bad'])); prev=np.maximum(a,b); a=np.zeros(n) if op or bd else a+rr['desired']; b=np.zeros(n) if op or bd else b+rc['desired']; expected=np.minimum(np.maximum(0,np.maximum(a,b)-prev),np.maximum(0,.01-total)); total=np.zeros(n) if bd else total+expected
            np.testing.assert_allclose(out['desired'],expected,atol=5e-9,rtol=1e-4); self.assertTrue(np.all(out['desired'][~flags['safe']]==0)); self.assertTrue(np.all(out['carry']['used']<=F(.01))); positives += [np.count_nonzero(x['desired']>0) for x in (rr,rc,out)]; overlaps+=np.count_nonzero((rr['desired']>0)&(rc['desired']>0))
            rs={k:rr[k] for k in rs}; cs=rc['carry']; js=out['carry']; theta,risk,capture=th,rp,cp
        self.assertTrue(np.all(positives>0)); self.assertGreater(overlaps,0)


if __name__=='__main__': unittest.main()
