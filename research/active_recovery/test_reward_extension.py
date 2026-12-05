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

class RecoveryAuditTests(unittest.TestCase):
    """Read-only REC probes; expected limitations are not capability passes."""
    def test_known_tracking_and_repeat_limitations(self):
        weak = block(opening(scores=(.9,.3,.01,.01)),[(.1,.01,.02,.02)]*5)
        self.assertGreater(weak['desired'],0)  # poor absolute tracking still qualifies
        sacrifice = block(opening(scores=(.8,.3,.95,.95)),[(.05,.002,.94,.95)]*5)
        self.assertEqual(sacrifice['desired'],0)  # even small tracking loss blocks reward
        first = block(opening(scores=(.9,.3,.1,.1)),[(.01,.001,.99,.99)]*5)
        second = rec(first['carry'],scores=(.95,.3,.05,.05),opened=True,eligible=False)
        harder = block(second['carry'],[(.1,.01,.85,.85)]*5)
        self.assertGreater(first['desired'],0); self.assertEqual(harder['desired'],0)
        old=opening()
        for _ in range(4): old=rec(old,GOOD)['carry']
        self.assertEqual(rec(old,GOOD,eligible=False)['desired'],0)  # censored tail
        tracking_only=block(opening(scores=(.1,.01,.2,.2)),[(.1,.01,.8,.8)]*5)
        self.assertGreater(tracking_only['desired'],0)  # overlaps native tracking

    def test_randomized_rec_trace_against_independent_oracle(self):
        rng=np.random.default_rng(40406); n=128
        old=recovery_initial(np,(n,)); base=F(np.full(n,-0.))
        best=np.zeros(n); used=np.zeros(n); anchor=np.zeros((n,4))
        block_rows=[]; block_safe=np.ones(n,bool); supported_rows=[]; count=0; positives=0
        quality=lambda z: (2-z[:,0]-2/np.pi*np.arcsin(np.sqrt(z[:,1]))+z[:,2]+z[:,3])/4
        for t in range(100):
            op=t in (0,50); bd=t==99; el=not(op or bd)
            if op: scores=F(np.column_stack([rng.uniform(.3,.9,n),rng.uniform(.03,.4,n),rng.uniform(.05,.4,n),rng.uniform(.05,.4,n)]))
            else: scores=F(np.column_stack([rng.uniform(0,.24,n),rng.uniform(0,.021,n),rng.uniform(.3,1,n),rng.uniform(.3,1,n)]))
            safe=rng.random(n)>.06; supported=rng.random(n)>.08
            out=recovery_step(np,base,old,scores=scores,supported=supported,opened=np.full(n,op),eligible=np.full(n,el),boundary=np.full(n,bd),safe=safe,valid=np.ones(n,bool),enabled=True,spec=REC)
            self.assertFalse(out['bad'].any()); expected=np.zeros(n)
            if op:
                anchor=scores.astype(np.float64); block_rows=[]; supported_rows=[]; block_safe=safe.copy(); count=0
            elif bd:
                best[:]=0; used[:]=0; count=0
            else:
                count+=1; block_rows.append(scores.astype(np.float64)); supported_rows.append(supported.copy()); block_safe &= safe
                if count==REC.ticks:
                    tail=np.stack(block_rows[-REC.tail_ticks:]); z=np.concatenate([tail[:,:,:2].max(0),tail[:,:,2:].min(0)],axis=-1)
                    q=quality(z); ok=block_safe & np.stack(supported_rows[-REC.tail_ticks:]).all(0)
                    ok &= (z[:,0]<=F(REC.risk_limit))&(z[:,1]<=F(REC.tilt_limit))&(z[:,0]<=anchor[:,0])&(z[:,1]<=anchor[:,1])&(z[:,2:]>=anchor[:,2:]).all(-1)
                    expected=np.where(ok,np.minimum(REC.weight*np.clip(q-np.maximum(best,quality(anchor)),0,REC.progress_cap),np.maximum(0,REC.episode_cap-used)),0)
                    best=np.where(ok,np.maximum(best,q),best); used+=expected
                    count=0; block_rows=[]; supported_rows=[]; block_safe=safe.copy()
            np.testing.assert_allclose(out['desired'],expected,atol=3e-9,rtol=1e-5)
            np.testing.assert_allclose(out['carry']['best'],best,atol=2e-7,rtol=1e-6)
            self.assertTrue(np.all(out['carry']['used']<=F(REC.episode_cap)))
            self.assertTrue(np.all(np.signbit(out['delivered'][out['desired']==0])))
            positives+=np.count_nonzero(out['desired']>0); old=out['carry']
        self.assertGreater(positives,0)

    def test_rap_rec_overlap_probe(self):
        angles=[.4,.3,.24,.19,.16,.12]; speeds=[1.5,1.,.5,.2,.1,0.]
        captures=[.6,.4,.18,.14,.12,.1]; track=[.3,.32,.45,.55,.6,.7]
        def risk(th,w): return posture_risk(np,F([np.sin(th),0,-np.cos(th)]),F([0,w,0]),SPEC)[0]
        old=opening(scores=(captures[0],np.sin(angles[0]/2)**2,track[0],track[0])); state=rap_initial(np)
        flags={k:np.bool_(v) for k,v in dict(requested_ok=True,supported=True,boundary=False,safe=True,valid=True).items()}
        for i in range(6):
            j=max(0,i-1); th=angles[i]
            rr=rap_step(np,F(-0.),**state,risk_pre=risk(angles[j],speeds[j]),risk=risk(th,speeds[i]),tilt_pre=F(angles[j]),tilt_post=F(th),capture_pre=F(captures[j]),capture_post=F(captures[i]),opened=np.bool_(i==0),eligible=np.bool_(i!=0),**flags,enabled=True,spec=SPEC)
            state={k:rr[k] for k in state}
            if i: out=rec(old,(captures[i],np.sin(th/2)**2,track[i],track[i])); old=out['carry']
        self.assertGreater(rr['desired'],0); self.assertGreater(out['desired'],0)
        self.assertGreater(float(rr['desired'])+float(out['desired']),.0005)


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
