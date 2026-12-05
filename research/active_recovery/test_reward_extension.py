"""Focused pure NumPy reference checks, no simulator or optimizer."""
import unittest
import numpy as np
from .reward_extension import RAPSpec, posture_risk, requested_reserve, rap_step, rap_initial

F = np.float32
# Illustrative fixture parameters only; not an approved production treatment.
SPEC = RAPSpec(.002, .25, .01, .35, 1., .06, np.deg2rad(30), .5)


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

    def test_proxy_tradeoff_and_no_delayed_recredit(self):
        for kw in (dict(tilt_post=F(.4)), dict(capture_post=F(.6))):
            a = row(**kw); self.assertGreater(a['desired'], 0); self.assertFalse(a['bad'])
            self.assertLessEqual(a['desired'], row()['desired'])
            self.assertEqual(row(floor=a['floor'], used=a['used'], risk_pre=F(.6))['desired'], 0)
        for kw in (dict(requested_ok=False), dict(risk=F(.9))):
            self.assertEqual(row(**kw)['desired'], 0)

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

    def test_soft_envelope_and_support(self):
        for kw in (dict(tilt_pre=F(1),tilt_post=F(1)), dict(capture_pre=F(1),capture_post=F(1)),
                   dict(supported=False)):
            self.assertGreater(row(**kw)['desired'], 0)
            self.assertLessEqual(row(**kw)['desired'], row()['desired'])
        self.assertEqual(row(risk_pre=F(.5))['desired'], 0)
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
            permitted=eligible&safe&requested_ok
            self.assertTrue(np.all(reward[~permitted]==0)); self.assertTrue(np.all(reward>=0))
            ceiling=F(SPEC.weight)*np.maximum(0,np.minimum(np.minimum(old['floor']-post,prev-post),F(SPEC.progress_cap)))
            factor=np.minimum(SPEC.tilt_limit/np.maximum(SPEC.tilt_limit,tilt_post.astype(float)),SPEC.capture_limit/np.maximum(SPEC.capture_limit,capture_post.astype(float)))
            expected=np.minimum(ceiling*factor,np.maximum(0,SPEC.episode_cap-old['used'].astype(float)))*permitted
            np.testing.assert_allclose(reward,expected,atol=3e-9,rtol=1e-5)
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

REC = RecoverySpec(3,.002,.25,.002,.01,.20,np.sin(np.deg2rad(7.5))**2)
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

    def test_soft_physical_envelope_and_unsupported(self):
        for scores,kw in [((1,.8,.8,.8),{}),(GOOD,dict(supported=False)),(GOOD,dict(safe=False))]:
            a=tail(opening(scores=(.9,.3,.01,.01)),scores,**kw)
            self.assertEqual(a['desired'],0); self.assertFalse(a['bad'])
        a=tail(opening(scores=(.9,.3,.01,.01)),(.4,.04,.1,.1))
        b=tail(opening(scores=(.9,.3,.01,.01)),(.1,.01,.1,.1))
        self.assertGreater(a['desired'],0); self.assertLess(a['desired'],b['desired'])

    def test_physical_progress_and_tracking_independence(self):
        values=[tail(opening(scores=(.8,.3,.95,.95)),(.05,.002,*track))['desired']
                for track in [(0.,0.),(.02,.02),(.7,.7),(.94,.95),(1.,1.)]]
        self.assertGreater(values[0],0)
        np.testing.assert_array_equal(values,np.full(len(values),values[0],F))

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
        with self.assertRaises(ValueError): RecoverySpec(3,.002,.25,.002,.01,1,.8)

    def test_vector_scalar(self):
        old=rec(rec(opening(),GOOD)['carry'],GOOD)['carry']; bat={k:np.stack([v,v]) for k,v in old.items()}
        a=recovery_step(np,F([-0.,-0.]),bat,scores=F([GOOD,GOOD]),supported=np.ones(2,bool),opened=np.zeros(2,bool),eligible=np.ones(2,bool),boundary=np.zeros(2,bool),safe=np.array([True,False]),valid=np.ones(2,bool),enabled=True,spec=REC)
        b=rec(old,GOOD); c=rec(old,GOOD,safe=False)
        for k in a['carry']: np.testing.assert_array_equal(a['carry'][k],np.stack([b['carry'][k],c['carry'][k]]))
        np.testing.assert_array_equal(a['desired'],[b['desired'],c['desired']])

    def test_random_trace_against_independent_oracle(self):
        rng=np.random.default_rng(60406); n=128; old=recovery_initial(np,(n,)); base=F(np.full(n,-0.))
        best=np.zeros(n); used=np.zeros(n); event_used=np.zeros(n); runs=[[] for _ in range(n)]; positives=0
        quality=lambda z: (2-z[0]-2/np.pi*np.arcsin(np.sqrt(z[1])))/2
        for t in range(128):
            op=t in (0,42,84); bd=t==127; el=not(op or bd)
            scores=F(np.column_stack([rng.uniform(.3,.9,n),rng.uniform(.03,.4,n),rng.uniform(.05,.4,n),rng.uniform(.05,.4,n)])) if op else F(np.column_stack([rng.uniform(0,.24,n),rng.uniform(0,.021,n),rng.uniform(.18,1,n),rng.uniform(.18,1,n)]))
            safe=rng.random(n)>.04; supported=rng.random(n)>.06
            out=recovery_step(np,base,old,scores=scores,supported=supported,opened=np.full(n,op),eligible=np.full(n,el),boundary=np.full(n,bd),safe=safe,valid=np.ones(n,bool),enabled=True,spec=REC)
            expected=np.zeros(n)
            for j,z in enumerate(scores.astype(np.float64)):
                if op: best[j]=quality(z); event_used[j]=0; runs[j]=[]
                elif bd: best[j]=used[j]=event_used[j]=0; runs[j]=[]
                else:
                    ok=safe[j] and supported[j] and quality(z)>best[j]
                    if not ok: runs[j]=[]; continue
                    runs[j].append(quality(z))
                    if len(runs[j])==REC.tail_ticks:
                        q=min(runs[j]); angle=2*np.arcsin(np.sqrt(z[1])); ref=2*np.arcsin(np.sqrt(REC.tilt_limit))
                        factor=min(ref/max(ref,angle),REC.risk_limit/max(REC.risk_limit,z[0]))
                        expected[j]=min(REC.weight*max(0,min(q-best[j],REC.progress_cap))*factor,max(0,min(REC.event_cap-event_used[j],REC.episode_cap-used[j])))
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




from .reward_extension import coordination_audit
RAP = RAPSpec(.002,.25,.01,.35,1.,.06,np.deg2rad(30),.5)

def trace(n=24, swings=()):
    contacts=np.ones((n,2),bool)
    for j,a,z in swings: contacts[a:z,j]=False
    loads=F(contacts)*F(.5)
    h=np.zeros((n,4,2),F); h[:,0,0]=np.linspace(4,0,n,dtype=F); h[:,1,0]=-h[:,0,0]*F(.5)
    return dict(loads=loads, contacts=contacts, group_hxy=h,total_hxy=h.sum(1),mass=35.,ref_height=.7,
                force_ratio=np.full((n,29),.5,F),tracking=np.full((n,2),.8,F),safe=np.ones(n,bool),
                valid=np.ones(n,bool),complete=True,resumed=True,load_threshold=.05,accept_load=.20,confirm_ticks=3)

class CoordinationTests(unittest.TestCase):
    def test_step_classes(self):
        for swings,count,label in [((),0,'NO_STEP'), ([(0,3,6)],1,'ONE_STEP'), ([(0,3,6),(1,10,13)],2,'MULTI_STEP'), ([(1,3,6),(1,11,14)],2,'MULTI_STEP')]:
            z=coordination_audit(np,**trace(swings=swings)); self.assertEqual((z['step_count'],z['step_class']),(count,label)); self.assertTrue(z['safe_resumption'])
    def test_no_step_without_loading_change_or_p_t(self):
        a=trace(); a['loads'][2:8,1]=.01; z=coordination_audit(np,**a); self.assertEqual(z['step_class'],'NO_STEP')
    def test_censored(self):
        for a in [trace(swings=[(0,0,3)]),trace(swings=[(0,21,23)]),dict(trace(),complete=False),trace(swings=[(0,4,24)])]:
            z=coordination_audit(np,**a); self.assertEqual(z['step_class'],'UNKNOWN'); self.assertIsNone(z['step_count'])
    def test_interrupted_recontact_is_not_known_step_count(self):
        a=trace(swings=[(0,3,6),(0,7,10)]); z=coordination_audit(np,**a)
        self.assertTrue(z['ambiguous_recontact']); self.assertEqual(z['step_class'],'UNKNOWN')
    def test_simultaneous_and_airborne(self):
        z=coordination_audit(np,**trace(swings=[(0,3,6),(1,3,6)])); self.assertEqual(z['simultaneous_returns'],1); self.assertEqual(z['airborne_rows'],3)
    def test_contact_not_acceptance(self):
        a=trace(swings=[(0,3,6)]); a['loads'][6:,0]=.1; z=coordination_audit(np,**a); self.assertTrue(z['right_censored']); self.assertEqual(z['observed_returns'],0)
    def test_safety_and_resumption(self):
        for kind in ('unsafe','no_resume','no_load','force'):
            a=trace()
            if kind=='unsafe': a['safe'][7]=False
            elif kind=='no_resume': a['resumed']=False
            elif kind=='no_load': a['loads'][-1]=0
            else: a['force_ratio'][7,13]=1.1
            self.assertFalse(coordination_audit(np,**a)['safe_resumption'])
    def test_invalid(self):
        for key,idx,value in [('loads',(2,0),-1),('group_hxy',(2,0,0),np.nan),('total_hxy',(2,0),99),('force_ratio',(2,0),np.inf),('tracking',(2,0),1.1),('valid',2,False),('contacts',(2,0),False)]:
            a=trace(); a[key][idx]=value; z=coordination_audit(np,**a); self.assertFalse(z['valid']); self.assertIsNone(z['step_count'])
    def test_momentum_cancellation_not_zero_effort(self):
        a=trace(); a['group_hxy'][:,1]=-a['group_hxy'][:,0]; a['total_hxy']=a['group_hxy'].sum(1); z=coordination_audit(np,**a); self.assertEqual(z['peak_net_h'],0); self.assertGreater(z['peak_group_h'][0],0)
    def test_shape_dtype(self):
        for key,val in [('contacts',np.ones((24,2),np.int32)),('force_ratio',np.ones((24,28),F)),('group_hxy',np.ones((24,4,3),F))]:
            with self.assertRaises(ValueError): coordination_audit(np,**dict(trace(),**{key:val}))
    def test_random_known_cycles(self):
        rng=np.random.default_rng(708); counts=np.zeros(3,int)
        for _ in range(512):
            swings=[]; expected=int(rng.integers(0,5))
            for k in range(expected):
                start=2+6*k; swings.append((int(rng.integers(0,2)),start,start+int(rng.integers(1,3))))
            z=coordination_audit(np,**trace(n=32,swings=swings)); self.assertEqual(z['step_count'],expected); counts[min(expected,2)]+=1
        self.assertTrue(np.all(counts>0))


def reward_trace(a, enabled=True, base_value=-0.):
    n=len(a['loads']); rs=rap_initial(np); cs=recovery_initial(np); js=combined_initial(np)
    theta=F(.4*np.exp(-np.arange(n)/4)+.06); cp=F(.65*np.exp(-np.arange(n)/4)+.04)
    if 'theta' in a: theta=a['theta']
    if 'capture' in a: cp=a['capture']
    track=a['tracking']; rp=np.array([posture_risk(np,F([np.sin(x),0,-np.cos(x)]),F([0,0,0]),RAP)[0] for x in theta],F)
    out=[]
    for t in range(n):
        j=max(t-1,0); base=F(base_value); bd=t==n-1; op=t==0; el=not(op or bd)
        flags={k:np.bool_(v) for k,v in dict(opened=op,eligible=el,boundary=bd,safe=a['safe'][t],valid=a['valid'][t]).items()}
        supported=np.bool_(np.any(a['contacts'][t] & (a['loads'][t]>=.05)))
        rr=rap_step(np,base,**rs,risk_pre=rp[j],risk=rp[t],tilt_pre=theta[j],tilt_post=theta[t],capture_pre=cp[j],capture_post=cp[t],requested_ok=np.bool_(True),supported=supported,**flags,enabled=enabled,spec=RAP)
        rc=recovery_step(np,base,cs,scores=F([cp[t],np.sin(theta[t]/2)**2,*track[t]]),supported=supported,**flags,enabled=enabled,spec=REC)
        z=combine_step(np,base,js,rap=rr['desired'],rec=rc['desired'],**flags,enabled=enabled,episode_cap=.01)
        assert not bool(rr['bad']|rc['bad']|z['bad'])
        rs={k:rr[k] for k in rs}; cs=rc['carry']; js=z['carry']; out.append((rr['desired'],rc['desired'],z['desired'],z['delivered']))
    return F(out)

class CoupledCoordinationTests(unittest.TestCase):
    def test_same_trace_three_strategies_and_shared_cap(self):
        for swings in [(),[(0,3,6)],[(0,3,6),(1,10,13)]]:
            a=trace(swings=swings); before=reward_trace(a); audit=coordination_audit(np,**a); after=reward_trace(a)
            self.assertEqual(before.tobytes(),after.tobytes()); self.assertTrue(audit['safe_resumption']); s=before[:,:3].sum(0)
            self.assertTrue(np.all(s>0)); self.assertAlmostEqual(float(s[2]),float(max(s[:2])),places=8); self.assertLessEqual(s[2],.01)
    def test_counterexample_proxy_good_momentum_bad(self):
        a=trace(); b=trace(); b['group_hxy'][-4:,2,0]=100; b['total_hxy']=b['group_hxy'].sum(1)
        self.assertEqual(reward_trace(a).tobytes(),reward_trace(b).tobytes()); self.assertGreater(coordination_audit(np,**b)['final_net_h'],coordination_audit(np,**a)['final_net_h'])
    def test_tracking_sacrifice_keeps_credit(self):
        a=trace(); a['tracking'][0]=.95; a['tracking'][1:-1]=.7; a['tracking'][-1]=.95
        z=reward_trace(a); self.assertGreater(float(z[:,1].sum()),0); self.assertTrue(coordination_audit(np,**a)['safe_resumption'])
    def test_wbc_reports_tracking_without_reward_interference(self):
        a=trace(); b=trace(); b['tracking'][1:-1]=0
        np.testing.assert_array_equal(reward_trace(a),reward_trace(b))
        self.assertNotEqual(coordination_audit(np,**a)['minimum_tracking'],coordination_audit(np,**b)['minimum_tracking'])

    def test_safety_and_disabled_exact(self):
        a=trace(swings=[(0,3,6),(1,3,6)]); a['safe'][8]=False; z=reward_trace(a); self.assertTrue(np.all(z[8,:3]==0)); self.assertFalse(coordination_audit(np,**a)['safe_resumption'])
        z=reward_trace(a,False); self.assertTrue(np.all(z[:,:3]==0)); self.assertTrue(np.signbit(z[:,3]).all())
    def test_float32_reward_rounding(self):
        a=trace(); z=reward_trace(a,base_value=1e6); self.assertGreater(float(z[:,2].sum()),0); self.assertTrue(np.all(z[:,3]==F(1e6)))
    def test_randomized_no_interference(self):
        rng=np.random.default_rng(90708)
        for _ in range(128):
            j=int(rng.integers(0,2)); a=trace(swings=[(j,3,6),(1-j,10,13)] if rng.random()>.5 else [(j,3,6)])
            a['safe'][1:-1]=rng.random(22)>.07; a['tracking'][1:-1]=rng.uniform(.2,1,(22,2)).astype(F)
            a['group_hxy']+=rng.normal(0,.5,a['group_hxy'].shape).astype(F); a['total_hxy']=a['group_hxy'].sum(1)
            z=reward_trace(a); d=coordination_audit(np,**a); self.assertTrue(d['valid']); self.assertEqual(z.tobytes(),reward_trace(a).tobytes()); self.assertTrue(np.all(z[~a['safe'],:3]==0)); self.assertTrue(np.signbit(z[z[:,2]==0,3]).all()); self.assertLessEqual(float(z[:,2].sum()),.01)

import unittest
import numpy as np
from .reward import transition
from .state import initial
from .reward_extension import (RAPSpec, RecoverySpec, integrated_initial, integrated_step,
                               coordination_audit)
F=np.float32
RAP=RAPSpec(.002,.25,.01,.35,1.,.06,np.deg2rad(30),.5)
REC=RecoverySpec(3,.002,.25,.002,.01,.20,np.sin(np.deg2rad(7.5))**2)

def pack(x, loads=(.5,.5)):
    return F([*loads,-.1,0,1,0,0,1,.08,.06,.1,0,1,0,0,1,.08,.06,x,0])

def fixture(x0,x1,t0,t1,*,event=False,repeat=False,nominal=False,boundary=False,
            terminal=False,timeout=False,safe=True,valid=True,requested=True,track=.6,
            motion=0,enabled=True,base=-0.,coherent=True,loads=(.5,.5)):
    down=lambda a:F([np.sin(a),0,-np.cos(a)])
    w=dict(pre_sample=pack(x0),post_sample=pack(x1,loads),quat=F([1,0,0,0]),
           pre_valid=np.int32(1),post_valid=np.int32(1),safe=np.int32(safe),
           track_l=F(track),track_a=F(.75*track))
    s=dict(base=F(base),boundary=np.bool_(boundary),event=np.bool_(event),
           repeat=np.bool_(repeat),nominal=np.bool_(nominal),terminal=np.bool_(terminal),
           timeout=np.bool_(timeout),coherent=np.bool_(coherent),live=np.bool_(True),
           command=F([0,0,0]),motion=np.int32(motion),direction=np.int32(0),tilt=F(np.rad2deg(t1)))
    p=dict(pre_down=down(t0),post_down=down(t1),pre_gyro=F([0,0,0]),post_gyro=F([0,0,0]),
           requested_ok=np.bool_(requested),valid=np.bool_(valid))
    return w,s,p

def run(v1,old,row,enabled=True):
    w,s,p=row
    return integrated_step(np,v1,old,w,s,p,enabled=enabled,rap_spec=RAP,rec_spec=REC,episode_cap=.01)

def fresh(): return initial(np),integrated_initial(np)

def advance(out): return out['v1_carry'],out['carry']

class IntegratedTests(unittest.TestCase):
    def test_exact_v1_disabled(self):
        v,e=fresh()
        for row in [fixture(.4,.4,.5,.5,event=True),fixture(.4,.3,.5,.3),fixture(.3,.3,.3,.3,terminal=True),fixture(.3,.3,.3,.3,boundary=True)]:
            n,b=transition(np,v,*row[:2]); out=run(v,e,row,False)
            for k in n: np.testing.assert_array_equal(n[k],out['v1_carry'][k])
            for k in b: np.testing.assert_array_equal(b[k],out['v1'][k])
            self.assertEqual(out['delivered'].tobytes(),b['delivered'].tobytes())
            self.assertEqual(out['actual_delta'],0); self.assertFalse(out['bad']); v,e=advance(out)

    def test_nominal_open_and_terminal_identity(self):
        for kw in [dict(nominal=True),dict(event=True),dict(terminal=True),dict(timeout=True),dict(boundary=True),dict(coherent=False)]:
            v,e=fresh(); o=run(v,e,fixture(.4,.2,.4,.2,**kw)); self.assertFalse(o['bad']); self.assertEqual(o['desired'],0)
            self.assertEqual(o['delivered'].tobytes(),o['v1']['delivered'].tobytes())

    def test_repeat_retains_episode_budget(self):
        v,e=fresh(); totals=[]
        for i,xx,tt in [(0,.45,.65),(1,.50,.70)]:
            o=run(v,e,fixture(xx,xx,tt,tt,event=True,repeat=bool(i))); self.assertFalse(o['bad']);self.assertEqual(o['desired'],0);v,e=advance(o)
            prior=e['combined']['used']; d=[];a=[];b=[]
            end=.22 if i==0 else .30; et=.15 if i==0 else .28
            for x,t in [(end,et)]*3:
                o=run(v,e,fixture(xx,x,tt,t));self.assertFalse(o['bad']);d.append(float(o['desired']));a.append(float(o['rap']));b.append(float(o['rec']));v,e=advance(o);xx,tt=x,t
            self.assertGreater(sum(d),0); self.assertGreater(sum(b),0); self.assertGreaterEqual(e['combined']['used'],prior);totals.append((sum(a),sum(b),sum(d)))
        self.assertEqual(totals[1][0],0); self.assertLessEqual(e['combined']['used'],F(.01)); print('repeat totals:',totals)

    def test_v1_completion_close_no_extension(self):
        v,e=fresh();o=run(v,e,fixture(.4,.4,.4,.4,event=True,track=.99));v,e=advance(o)
        prev=.4; tilt=.4
        for k in range(10):
            x=.1; t=.05
            o=run(v,e,fixture(prev,x,tilt,t,track=.99));self.assertFalse(o['bad']);v,e=advance(o);prev=x;tilt=t
        self.assertEqual(o['v1']['complete_event'],1);self.assertGreater(o['v1']['completion'],0)
        self.assertEqual(o['desired'],0);self.assertEqual(o['delivered'].tobytes(),o['v1']['delivered'].tobytes());self.assertFalse(e['rap']['armed']);self.assertFalse(e['rec']['armed'])

    def test_unsafe_and_invalid_atomic(self):
        o=run(*fresh(),fixture(.4,.4,.5,.5,event=True));v,e=advance(o)
        for kw in [dict(safe=False),dict(requested=False)]:
            z=run(v,e,fixture(.4,.2,.5,.1,**kw));self.assertEqual(z['desired'],0);self.assertFalse(z['bad']);self.assertEqual(z['rap'],0);self.assertEqual(z['rec'],0)
        z=run(v,e,fixture(.4,.2,.5,.1,valid=False));self.assertTrue(z['bad']); self.assertEqual(z['delivered'].tobytes(),z['v1']['delivered'].tobytes())
        for g in e:
            for k in e[g]:np.testing.assert_array_equal(e[g][k],z['carry'][g][k])

    def test_batch_and_rounding(self):
        rng=np.random.default_rng(61206); n=8;v=initial(np,(n,));e=integrated_initial(np,(n,));sv=[fresh() for _ in range(n)];xx=np.full(n,.4);tt=np.full(n,.5)
        for i in range(36):
            rows=[]
            for j in range(n):
                event=i in (0,18);boundary=i==35;x=float(rng.uniform(.18,.50));t=float(rng.uniform(.08,.65));rows.append(fixture(xx[j],x,tt[j],t,event=event,repeat=i==18,boundary=boundary,safe=rng.random()>.15,track=.6,base=[-0.,.01,1.,1e6][j%4]));xx[j],tt[j]=x,t
            batch=tuple({k:np.stack([r[h][k] for r in rows]) for k in rows[0][h]} for h in range(3));o=run(v,e,batch);self.assertFalse(o['bad'].any())
            for j in range(n):
                z=run(*sv[j],rows[j]);sv[j]=advance(z)
                for k in ('delivered','actual_delta','desired','rap','rec','bad'):np.testing.assert_array_equal(o[k][j],z[k])
                self.assertEqual(o['delivered'][j].tobytes(),F(o['v1']['delivered'][j]+o['desired'][j] if o['desired'][j]!=0 else o['v1']['delivered'][j]).tobytes())
            v,e=advance(o)
        self.assertTrue(np.all(e['combined']['used']==0))

    def test_wbc_no_reward_gate(self):
        o=run(*fresh(),fixture(.4,.4,.5,.5,event=True));v,e=advance(o)
        a=run(v,e,fixture(.4,.2,.5,.1)); b=run(v,e,fixture(.4,.2,.5,.1)); self.assertEqual(a['delivered'].tobytes(),b['delivered'].tobytes())
        trace=dict(loads=np.full((4,2),.5,F),contacts=np.ones((4,2),bool),group_hxy=np.zeros((4,2,2),F),total_hxy=np.zeros((4,2),F),mass=35.,ref_height=.7,force_ratio=np.full((4,29),.8,F),tracking=np.ones((4,2),F),safe=np.ones(4,bool),valid=np.ones(4,bool),complete=True,load_threshold=.05,accept_load=.2,confirm_ticks=3)
        good=coordination_audit(np,**trace,resumed=True);bad=coordination_audit(np,**trace,resumed=False);self.assertTrue(good['safe_resumption']);self.assertFalse(bad['safe_resumption'])



"""Host-only reference binding tests: no native physics or SGD."""
import unittest
from collections import namedtuple
from dataclasses import dataclass,replace
from types import SimpleNamespace,ModuleType
import ast,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import config as c
from .reward import transition
from .state import initial
from .reward_extension import (binding_fields,binding_carry,binding_row,binding_replay,
                               EXT_PREFIX,PHYSICAL_KEYS)
def extract_held(name,functions):
    path=Path(__file__).with_name(name+'.py')
    module=ModuleType(__package__+'._held_'+name);module.__package__=__package__;module.c=c
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in functions]
    if {n.name for n in nodes}!=set(functions):raise RuntimeError('HELD_AST')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),module.__dict__)
    return module

ins=extract_held('instrumentation',('source_row','extension_actual_batch','extension_reduce','make_extension_held_source'))
held_env=extract_held('env',('extension_native_step','extension_reset'))
extension_native_step,extension_reset=held_env.extension_native_step,held_env.extension_reset

BIND_SPEC=dict(rap_spec=RAP,rec_spec=REC,episode_cap=.01)
I=np.int32
T=namedtuple('Transition','reward discount extras observation next_observation')


def build_batch(enabled=True):
    rows=[fixture(.45,.45,.65,.65,event=True),fixture(.45,.25,.65,.20),
          fixture(.25,.24,.20,.18),fixture(.24,.22,.18,.15),
          fixture(.22,.22,.15,.15,terminal=True),fixture(.3,.3,.1,.1,boundary=True,nominal=True),
          fixture(.3,.3,.1,.1,nominal=True)]
    initial_fields=binding_fields(np);f=initial_fields;v=initial(np)
    record=[];rewards=[];ws=[];ss=[];vs=[];ob=[];nb=[];discount=[];control=[]
    for w,s,p in rows:
        v,out=transition(np,v,w,s)
        f,r=binding_row(np,out,binding_carry(np,f),w,s,p,enabled=enabled,**BIND_SPEC)
        obs=np.zeros(115,F);nxt=obs.copy();obs[103:106]=p['pre_gyro'];obs[109:112]=p['pre_down']
        nxt[103:106]=p['post_gyro'];nxt[109:112]=p['post_down']
        if s['terminal']:nxt[109:112]=F([1,0,0]) # hypothetical AutoReset
        record.append(f);rewards.append(r);ws.append(w);ss.append(s);vs.append(out);ob.append(obs);nb.append(nxt)
        discount.append(F(not s['terminal']));control.append(I(not p['requested_ok']))
    stack=lambda rs:{k:np.stack([r[k] for r in rs])[None,...] for k in rs[0]}
    fields=stack(record);v1=stack(vs);w=stack(ws);s=stack(ss)
    before={k:x[None,...] for k,x in initial_fields.items()};after={k:x[None,...] for k,x in f.items()}
    return dict(reward=F(rewards)[None,:],discount=F(discount)[None,:],obs=F(ob)[None,:],next_obs=F(nb)[None,:],fields=fields,before=before,after=after,v1=v1,w=w,source=s,ctrl_excess=I(control)[None,:],v1_bad=np.zeros((1,len(rows)),bool))


def check(z,enabled=True): return binding_replay(np,**z,enabled=enabled,**BIND_SPEC)


class BindingReplayTests(unittest.TestCase):
    def test_actual_reward_and_v1_shadow(self):
        z=build_batch();self.assertFalse(check(z).any());self.assertTrue(np.any(z['reward']!=z['v1']['delivered']))
        for j in [0,4,5,6]:self.assertEqual(z['reward'][0,j].tobytes(),z['v1']['delivered'][0,j].tobytes())
        # Exercise held wrapper's actual_batch handoff (legacy checker mocked).
        s=z['source'];ex={**z['fields'],**{c.PREFIX+k:v for k,v in z['v1'].items()},**{c.PREFIX+k:v for k,v in z['w'].items()}}
        for dst,k in [('ptr_clear_delivered','base'),('m463_event','event'),('m463_repeat','repeat'),('h4_boundary','boundary'),('m463_no_push','nominal'),('r12_terminal','terminal'),('r12_timeout','timeout'),('ptr_coherent','coherent'),('ptr_pre_live','live'),('h4_motion','motion'),('m463_direction','direction'),('ptr_tilt','tilt')]:ex[dst]=s[k]
        for j in range(3):ex['ptr_pre_native_'+str(j)]=s['command'][...,j]
        ex['r12_ctrl_excess']=z['ctrl_excess'];d=T(z['reward'],z['discount'],{'state_extras':ex},{'privileged_state':z['obs']},{'privileged_state':z['next_obs']})
        def legacy(xp,data,*args):
            self.assertEqual(data.reward.tobytes(),z['v1']['delivered'].tobytes());return z['v1_bad']
        with patch.object(ins,'actual_batch',legacy,create=True):
            self.assertFalse(ins.extension_actual_batch(np,d,z['before'],z['after'],None,None,enabled=True,**BIND_SPEC).any())
            z['v1_bad'][0,2]=True;self.assertTrue(ins.extension_actual_batch(np,d,z['before'],z['after'],None,None,enabled=True,**BIND_SPEC)[0,2])

    def test_reject_reward_and_telemetry_mutations(self):
        for field in ['rap','rec','desired','actual_delta','delivered','rap_floor','rec_best','combined_used']:
            z=build_batch();z['fields'][EXT_PREFIX+field][0,1]+=F(.0001);self.assertTrue(check(z).any(),field)
        z=build_batch();z['reward'][0,1]+=F(.0001);self.assertTrue(check(z)[0,1])
        z=build_batch();z['after'][EXT_PREFIX+'combined_used'][0]+=F(.0001);self.assertTrue(check(z).all())
        z=build_batch();z['fields'][EXT_PREFIX+'bad'][0,1]=True;self.assertTrue(check(z)[0,1])

    def test_reject_actual_imu_control_witness_mutations(self):
        for location in ['obs','next_obs']:
            for idx in [103,109]:
                z=build_batch();z[location][0,1,idx]+=F(.01);self.assertTrue(check(z)[0,1])
        z=build_batch();z['ctrl_excess'][0,1]=1;self.assertTrue(check(z)[0,1])
        z=build_batch();z['fields'][EXT_PREFIX+'valid'][0,1]=False;self.assertTrue(check(z)[0,1])
        z=build_batch();z['discount'][0,1]=0;self.assertTrue(check(z)[0,1])

    def test_disabled_no_witness_dependency(self):
        z=build_batch(False);self.assertFalse(check(z,False).any());self.assertEqual(z['reward'].tobytes(),z['v1']['delivered'].tobytes())
        z['obs'][...,103:112]=np.nan;z['next_obs'][...,103:112]=np.nan
        self.assertFalse(check(z,False).any())
        z['reward'][0,6]=F(.01);self.assertTrue(check(z,False)[0,6])

    def test_schema_reject(self):
        z=build_batch();z['fields'][EXT_PREFIX+'pre_gyro']=np.zeros((1,7,3),np.float64)
        with self.assertRaises(ValueError):check(z)
        z=build_batch();z['before'].pop(EXT_PREFIX+'rap_floor')
        with self.assertRaises(ValueError):check(z)


@dataclass
class State:
    data:object;obs:object;reward:object;done:object;metrics:object;info:dict
    def replace(self,**kw):return replace(self,**kw)


def native_data(theta):
    co,si=F(np.cos(theta)),F(np.sin(theta));rot=F([[co,0,si],[0,1,0],[-si,0,co]])
    return SimpleNamespace(site_xmat=rot[None,...],gyro=F([0,0,0]),ctrl=np.zeros(29,F))


def native_fixture(row,*,corrupt=False,nominal=False):
    w,s,p=row;theta0=float(np.arctan2(p['pre_down'][0],-p['pre_down'][2]));theta1=float(np.arctan2(p['post_down'][0],-p['post_down'][2]))
    before=extension_reset(np,State(native_data(theta0),object(),F(-0.),F(0),object(),{}))
    _,v1=transition(np,initial(np),w,s)
    info={**{c.PREFIX+k:v for k,v in v1.items()},**{c.PREFIX+k:v for k,v in w.items()},'motor_targets':np.zeros(29,F),'r12_ctrl_excess':I(0)}
    for dst,k in [('ptr_clear_delivered','base'),('m463_event','event'),('m463_repeat','repeat'),('h4_boundary','boundary'),('m463_no_push','nominal'),('r12_terminal','terminal'),('r12_timeout','timeout'),('ptr_coherent','coherent'),('ptr_pre_live','live'),('h4_motion','motion'),('m463_direction','direction'),('ptr_tilt','tilt')]:info[dst]=s[k]
    for j in range(3):info['ptr_pre_native_'+str(j)]=s['command'][j]
    after=State(native_data(theta1),object(),v1['delivered'],F(0),object(),info)
    if corrupt:after.data.ctrl[0]=F(.1)
    env=SimpleNamespace(_pelvis_imu_site_id=0,get_gyro=lambda data,frame:data.gyro,mjx_model=SimpleNamespace(actuator_ctrlrange=F([[-1,1]]*29),actuator_ctrllimited=np.ones(29,I)))
    return before,after,env


class NativeAdapterHostTests(unittest.TestCase):
    def test_one_v1_step_and_unchanged_state(self):
        for enabled in [True,False]:
            before,after,env=native_fixture(fixture(.2,.2,.1,.1,nominal=True));action=F(np.arange(29));calls=[]
            def step(state,a):calls.append((state,a));return after
            out=extension_native_step(np,env,before,action,step,enabled=enabled,**BIND_SPEC)
            self.assertEqual(len(calls),1);self.assertIs(calls[0][0],before);self.assertIs(calls[0][1],action)
            for k in ['data','obs','done','metrics']:self.assertIs(getattr(out,k),getattr(after,k))
            self.assertEqual(out.reward.tobytes(),after.reward.tobytes());self.assertFalse(out.info[EXT_PREFIX+'bad'])
            for k,x in after.info.items():self.assertIs(out.info[k],x)
            self.assertEqual(set(out.info)-set(after.info),set(binding_fields(np)))
    def test_requested_target_disagreement_fails_closed(self):
        before,after,env=native_fixture(fixture(.45,.45,.6,.6,event=True),corrupt=True)
        out=extension_native_step(np,env,before,np.zeros(29,F),lambda *args:after,enabled=True,**BIND_SPEC)
        self.assertTrue(out.info[EXT_PREFIX+'bad']);self.assertEqual(out.reward.tobytes(),after.reward.tobytes())
    def test_disabled_bypasses_extra_sensor_reads(self):
        before,after,env=native_fixture(fixture(.45,.45,.6,.6,event=True))
        out=extension_native_step(np,object(),before,np.zeros(29,F),lambda *args:after,enabled=False,**BIND_SPEC)
        self.assertEqual(out.reward.tobytes(),after.reward.tobytes())


class BindingEdgeTests(unittest.TestCase):
    def test_cross_unroll_carry(self):
        z=build_batch();split=2
        edge={k:v[:,split-1].copy() for k,v in z['fields'].items()}
        tail={k:({kk:vv[:,split:].copy() for kk,vv in v.items()} if k in ('fields','v1','w','source') else v[:,split:].copy() if k in ('reward','discount','obs','next_obs','ctrl_excess','v1_bad') else v) for k,v in z.items()}
        tail['before']=edge;self.assertFalse(check(tail).any())
        edge[EXT_PREFIX+'rec_ticks'][0]=I(0);self.assertTrue(check(tail).any())

    def test_moving_nominal_preservation(self):
        for motion,command in [(3,[.6,0,0]),(4,[0,0,.5]),(5,[0,0,-.5])]:
            row=fixture(.2,.21,.1,.12,nominal=True,motion=motion);row[1]['command']=F(command)
            before,after,env=native_fixture(row);action=F(np.linspace(-1,1,29));calls=[]
            def step(s,a):calls.append(a);return after
            out=extension_native_step(np,env,before,action,step,enabled=True,**BIND_SPEC)
            self.assertEqual(len(calls),1);self.assertIs(calls[0],action);self.assertIs(out.obs,after.obs);self.assertIs(out.data,after.data)
            self.assertEqual(out.reward.tobytes(),after.reward.tobytes())
            self.assertEqual(out.info[EXT_PREFIX+'desired'],0)
            for k,v in after.info.items():self.assertIs(out.info[k],v)

    def test_shadow_reduction_and_marginal_accounting(self):
        z=build_batch();x={**z['fields'],**{c.PREFIX+k:v for k,v in z['v1'].items()},**{c.PREFIX+k:v for k,v in z['w'].items()}}
        def legacy(xp,reward,*args):
            self.assertEqual(reward.tobytes(),z['v1']['delivered'].tobytes());return {'iarl_keep':F(3)}
        fake=ModuleType(__package__+'.ledger');fake.reduce=legacy
        with patch.dict(sys.modules,{fake.__name__:fake}):
            d=ins.extension_reduce(np,z['reward'],x,z['v1_bad'],np.bool_(True))
            self.assertEqual(d['iarl_keep'],3)
            self.assertAlmostEqual(float(d['iarlex_actual_sum']),float(np.sum(z['reward']-z['v1']['delivered'])),places=9)
            self.assertAlmostEqual(float(d['iarlex_withheld_sum']+d['iarlex_desired_sum']),float(d['iarlex_rap_sum']+d['iarlex_rec_sum']),places=9)
            self.assertTrue(d['iarlex_actual_rows']>0)
            d=ins.extension_reduce(np,z['reward'],x,z['v1_bad'],np.bool_(False));self.assertTrue(all(v==0 for k,v in d.items() if k.startswith(EXT_PREFIX)))

    def test_generated_projection_keeps_execution_hold(self):
        fake=ModuleType('m463_instrument_brax')
        for k in ('EXT_FIELDS','H4_EXT_FIELDS','R12_FIELDS','PTR_FIELDS','PTR_CLEAR_FIELDS'):setattr(fake,k,(k.lower(),))
        def once(s,a,b):
            if s.count(a)!=1:raise RuntimeError('ANCHOR')
            return s.replace(a,b,1)
        fake.h4c_once=once
        fs=fake.EXT_FIELDS+fake.H4_EXT_FIELDS+fake.R12_FIELDS+fake.PTR_FIELDS+fake.PTR_CLEAR_FIELDS+c.FIELDS
        base=("def train():\n  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n  def unroll():\n"
              "    from research.active_recovery.instrumentation import actual_batch,reduce\n"
              "    foo(extra_fields=('truncation', "+', '.join(repr(k) for k in fs)+"),)\n"
              "    iarl_before={k:state.info[k] for k in "+repr(tuple(c.PREFIX+k for k in c.CARRY))+"}\n"
              "    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)\n"
              "    for k in state.info:\n      if k.startswith(('r12_','ptr_','iarl_')):\n        pass\n")
        with patch.dict(sys.modules,{'m463_instrument_brax':fake}),patch.object(ins,'make_held_source',lambda raw:(base,'pin'),create=True):
            source,pin=ins.make_extension_held_source(b'',enabled=True,**BIND_SPEC)
            self.assertEqual(pin,'pin');self.assertIn('IARL_EXTENSION_GENERATED_EXECUTION_HOLD',source);self.assertNotIn('IARL_V1_GENERATED_EXECUTION_HOLD',source)
            self.assertIn('**iarlex_before',source);self.assertIn('extension_actual_batch',source)
            namespace={};exec(compile(source,'<held fixture>','exec'),namespace)
            with self.assertRaisesRegex(RuntimeError,'IARL_EXTENSION_GENERATED_EXECUTION_HOLD'):namespace['train']()


import unittest
import numpy as np
from .reward_extension import recovery_outcome_audit,temporal_credit_shadow,actor_alias_audit
F=np.float32

class RiskEvidenceTests(unittest.TestCase):
    def outcome(self, a=None, velocity=None, command=None, terminal=None):
        a=trace() if a is None else a;n=len(a['loads']);z=reward_trace(a)
        cmd=np.tile(F([.6,0,0]),(n,1));vel=cmd.copy() if velocity is None else velocity
        return recovery_outcome_audit(np,a,reward=z[:,3],v1_reward=np.full(n,F(-0.)),
            command=cmd if command is None else command,original_command=cmd[0],velocity=vel,
            terminal=np.zeros(n,bool) if terminal is None else terminal)
    def test_actual_credit_not_physical_outcome(self):
        a=self.outcome();b=self.outcome(velocity=np.zeros((24,3),F))
        self.assertEqual(a['outcome'],'SAFE_RESUMPTION');self.assertEqual(b['outcome'],'NOT_RESUMED')
        self.assertEqual(a['actual_credit'],b['actual_credit']);self.assertGreater(a['actual_credit'],0)
    def test_unsafe_and_terminal_separate_from_censor(self):
        a=trace();a['force_ratio'][7,0]=F(1.1);self.assertEqual(self.outcome(a)['outcome'],'UNSAFE')
        t=np.zeros(24,bool);t[-1]=True;self.assertEqual(self.outcome(terminal=t)['outcome'],'TERMINATED')
        a=trace();a['complete']=False;self.assertEqual(self.outcome(a)['outcome'],'CENSORED')
        cmd=np.tile(F([.6,0,0]),(24,1));cmd[-3:]=0;self.assertEqual(self.outcome(command=cmd)['outcome'],'CENSORED')
    def test_tracking_tail_uses_existing_duration(self):
        v=np.zeros((24,3),F);v[-9:,0]=.6;self.assertEqual(self.outcome(velocity=v)['outcome'],'NOT_RESUMED')
        v[-10:,0]=.6;self.assertEqual(self.outcome(velocity=v)['outcome'],'SAFE_RESUMPTION')
    def test_credit_uses_delivered_and_scaling(self):
        z=build_batch();r=z['reward'];b=z['v1']['delivered'];d=z['discount'];t=np.zeros_like(d)
        s=temporal_credit_shadow(np,r,b,d,t,gamma=.98,scaling=.1,gae_lambda=.95)
        self.assertGreater(s['raw_advantage_delta'].max(),0)
        self.assertEqual(s['raw_advantage_delta'][0,4],0)
        zero=temporal_credit_shadow(np,b,b,d,t,gamma=.98,scaling=.1,gae_lambda=.95)
        self.assertTrue(all(np.all(x==0) for x in zero.values()))
    def test_temporal_analytic_impulse_and_boundary(self):
        r=F([0,0,.001,0]);b=F([0,0,0,0]);d=F([1,1,1,1]);t=F([0,0,0,0]);kw=dict(gamma=.98,scaling=.1,gae_lambda=.95)
        s=temporal_credit_shadow(np,r,b,d,t,**kw);x=float(s['scaled_delta'][2]);np.testing.assert_allclose(s['value_target_delta'],[x*(.98*.95)**2,x*.98*.95,x,0]);np.testing.assert_allclose(s['raw_advantage_delta'],[x*.98**2*.95,x*.98,x,0])
        d[1]=0;s=temporal_credit_shadow(np,r,b,d,t,**kw);self.assertTrue(np.all(s['raw_advantage_delta'][:2]==0))
        d[1]=1;t[1]=1;s=temporal_credit_shadow(np,r,b,d,t,**kw);self.assertTrue(np.all(s['raw_advantage_delta'][:2]==0))
    def test_rounding_and_truncation(self):
        b=F([1e6,1e6]);r=(b+F(.0005)).astype(F);d=F([1,1]);t=F([0,1]);s=temporal_credit_shadow(np,r,b,d,t,gamma=.98,scaling=.1,gae_lambda=.95);self.assertTrue(all(np.all(x==0) for x in s.values()))
        r=F([0,.001]);b=F([0,0]);s=temporal_credit_shadow(np,r,b,d,t,gamma=.98,scaling=.1,gae_lambda=.95);self.assertTrue(np.all(s['raw_advantage_delta']==0))
    def test_actor_alias_independent_outcome(self):
        a=np.zeros(103,F);a[9]=.6;u=np.zeros(29,F)
        s=actor_alias_audit(np,a,a.copy(),u,u.copy(),'SAFE_RESUMPTION','NOT_RESUMED');self.assertTrue(s['alias_counterexample'])
        b=a.copy();b[3]=.01;self.assertFalse(actor_alias_audit(np,a,b,u,u,'SAFE_RESUMPTION','NOT_RESUMED')['alias_counterexample'])
        self.assertFalse(actor_alias_audit(np,a,a,u,u,'SAFE_RESUMPTION','CENSORED')['alias_counterexample'])
    def test_bad_schema(self):
        with self.assertRaises(ValueError): actor_alias_audit(np,np.zeros(104,F),np.zeros(103,F),np.zeros(29,F),np.zeros(29,F),'SAFE_RESUMPTION','NOT_RESUMED')
        with self.assertRaises(ValueError): temporal_credit_shadow(np,F([1]),F([0]),F([.5]),F([0]),gamma=.98,scaling=.1,gae_lambda=.95)

if __name__=='__main__': unittest.main()
