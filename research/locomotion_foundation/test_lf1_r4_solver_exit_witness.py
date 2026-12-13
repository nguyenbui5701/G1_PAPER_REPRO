import unittest
import numpy as np
from . import lf1_r4_solver_exit_witness as w

class SolverExitHeldTest(unittest.TestCase):
    def test_wp5_cross_lane_reference_exact(self):
        rng=np.random.default_rng(18426011)
        for group in range(96):
            ps=[];starts=[];trials=[];returns=[]
            count=1+group%6
            for lane in range(8):
                a=rng.normal(size=(35,35));m=a.T@a+np.eye(35)
                j=rng.normal(size=(96,35));d=rng.uniform(.01,3.,96)
                if group>=48:
                    m=np.asfortranarray(m);j=np.asfortranarray(j)
                fr=(np.arange(96)<(group+lane)%25)&(np.arange(96)%3==0)
                fl=np.where(fr,rng.uniform(.01,2.,96),0.);fs=rng.normal(size=35)
                p=dict(m=m,j=j,d=d,fl=fl,fr=fr,bilateral=np.arange(96)<30,
                       aref=rng.normal(size=96),fs=fs,sm=rng.normal(size=35),
                       center=np.linalg.solve(m,fs))
                x=rng.normal(size=35)*10.**(group%5-2)
                y=x+rng.normal(size=(count,35))*10.**(group%7-5)
                if count>1:y[0]=x
                ps.append(p);starts.append(x);trials.append(y)
                returns.append(dict(efc_force=rng.normal(size=96),qfrc_constraint=rng.normal(size=35)))
            a=np.stack(starts);b=np.stack(trials)
            expected=np.stack([w.reference_objective_delta(p,x,y,batch=True) if count>1 else
                               np.array([w.reference_objective_delta(p,x,y[0])])
                               for p,x,y in zip(ps,a,b)])
            actual=w.reference_objective_delta(tuple(ps),a,b,batch=True)
            self.assertEqual(actual.tobytes(),expected.tobytes(),(group,count,'objective_delta'))
            refs=w.reference_eval(tuple(ps),a,returned=tuple(returns))
            for lane,(p,x,ret,got) in enumerate(zip(ps,a,returns,refs)):
                ref=w.reference_eval(p,x,returned=ret)
                for k in ('objective','source_cost'):
                    self.assertEqual(np.float64(ref[k]).tobytes(),np.float64(got[k]).tobytes(),(group,lane,k))
                for k in ('gradient','hessian','force','constraint_force','active'):
                    self.assertEqual(ref[k].tobytes(),got[k].tobytes(),(group,lane,k))
                for k in ('returned_balance','transmission_error','constitutive_error'):
                    self.assertEqual(ref['boundary'][k].tobytes(),got['boundary'][k].tobytes(),(group,lane,'boundary',k))
        a[-1,0]=np.nan
        with self.assertRaises(ValueError):w.reference_eval(tuple(ps),a)
        with self.assertRaises(ValueError):w.reference_objective_delta(tuple(ps),a,b,batch=True)

    def test_exit_cap_and_cost_are_not_convergence(self):
        r=w.exit_flags(3,1.,10.,.001)
        self.assertTrue(r['flags']['iteration_cap'])
        self.assertFalse(r['solver_convergence_verified'])
        r=w.exit_flags(1,-.1,10.,.001)
        self.assertTrue(r['flags']['improvement_stop'])
        self.assertTrue(r['negative_improvement'])

    def test_initial_gradient_and_multiple_predicates(self):
        r=w.exit_flags(0,float('inf'),0.,.001)
        self.assertTrue(r['flags']['gradient_stop'])
        r=w.exit_flags(3,0.,0.,.001)
        self.assertTrue(all(r['flags'].values()))
        for args in ((4,0.,0.,.001),(1,1.,1.,.001),(1,float('inf'),0.,.001),(0,0.,-1.,.001)):
            with self.assertRaises(ValueError):w.exit_flags(*args)

    def fixture(self):
        z=lambda *s:np.zeros(s,np.float32)
        s=lambda x:np.array(x,np.float32)
        a={k:z(35) for k in ('warm_input','initial_qacc','initial_grad','qacc','Ma','grad','qfrc_constraint')}
        a.update({k:z(96) for k in ('Jaref','efc_force','efc_D','efc_frictionloss')})
        a.update(active=np.zeros(96,bool),warm_cost=s(2),smooth_cost=s(1),initial_cost=s(1),
                 cost=s(1),prev_cost=s(2),solver_niter=np.array(3,np.int32),
                 scaled_improvement=s(1/35),scaled_gradient=s(0),tolerance=s(.001),meaninertia=s(1),
                 iteration_cap=np.array(True),improvement_stop=np.array(False),gradient_stop=np.array(True))
        t={k:a[k].copy() for k in ('qacc','qfrc_constraint','efc_force')}
        t.update(qacc_smooth=z(35),qfrc_smooth=z(35),efc_J=z(96,35),efc_aref=z(96))
        return a,np.eye(35,dtype=np.float32),t

    def test_same_solve_binding_and_gradient(self):
        a,m,t=self.fixture()
        r=w.read_exit_witness(a,m,t)
        self.assertEqual(r['force_gradient_max'],0.)
        self.assertFalse(r['warmstart_selected'])
        a['qacc'][0]=1.
        with self.assertRaises(ValueError):w.read_exit_witness(a,m,t)

    def test_warmstart_or_exit_predicate_tamper(self):
        a,m,t=self.fixture();a['warm_cost'][...]=0.;a['warm_input'][0]=1.
        with self.assertRaises(ValueError):w.read_exit_witness(a,m,t)
        a,m,t=self.fixture();a['gradient_stop'][...]=False
        with self.assertRaises(ValueError):w.read_exit_witness(a,m,t)

    def test_source_pin_fail_closed(self):
        with self.assertRaises(ValueError):w.project_solve(b'def solve(): pass')

    def reference_fixture(self,ne=0,nf=0,friction=False):
        z=lambda *s:np.zeros(s,np.float32)
        t=dict(qfrc_smooth=z(35),qacc_smooth=z(35),efc_J=z(96,35),efc_aref=z(96))
        a=dict(efc_D=z(96),efc_frictionloss=z(96))
        meta=dict(ne=np.array(ne,np.int32),nf=np.array(nf,np.int32),cone=np.array(0,np.int32),
                  friction_enabled=np.array(friction,np.bool_))
        return np.eye(35,dtype=np.float32),t,a,meta

    def test_reference_unilateral_active_and_inactive(self):
        m,t,a,meta=self.reference_fixture()
        t['efc_J'][0,0]=1.;t['efc_aref'][0]=2.;a['efc_D'][0]=3.
        p=w.reference_problem(m,t,a,meta)
        r=w.solve_reference(p,np.zeros(35))
        self.assertAlmostEqual(r['acceleration'][0],1.5,places=12)
        self.assertAlmostEqual(r['evaluation']['force'][0],1.5,places=12)
        self.assertLess(r['gradient_norm'],1e-10)
        x=np.zeros(35);x[0]=3.
        self.assertEqual(w.reference_eval(p,x)['force'][0],0.)
        self.assertFalse(r['interval_certified'])

    def test_reference_equality_positive_residual(self):
        m,t,a,meta=self.reference_fixture(ne=1)
        t['efc_J'][0,0]=1.;t['efc_aref'][0]=-2.;a['efc_D'][0]=3.
        p=w.reference_problem(m,t,a,meta)
        r=w.solve_reference(p,np.zeros(35))
        self.assertAlmostEqual(r['acceleration'][0],-1.5,places=12)
        self.assertAlmostEqual(r['evaluation']['force'][0],-1.5,places=12)

    def test_reference_friction_huber_and_disabled_branch(self):
        m,t,a,meta=self.reference_fixture(nf=1,friction=True)
        t['qfrc_smooth'][0]=4.;t['qacc_smooth'][0]=4.;t['efc_J'][0,0]=1.
        a['efc_D'][0]=2.;a['efc_frictionloss'][0]=1.
        p=w.reference_problem(m,t,a,meta)
        r=w.solve_reference(p,np.zeros(35))
        self.assertAlmostEqual(r['acceleration'][0],3.,places=12)
        self.assertAlmostEqual(r['evaluation']['force'][0],-1.,places=12)
        self.assertFalse(r['evaluation']['active'][0])
        meta['friction_enabled'][...]=False
        r=w.solve_reference(w.reference_problem(m,t,a,meta),np.zeros(35))
        self.assertAlmostEqual(r['acceleration'][0],4/3,places=12)
        # Regression: FP32 displacement can be smaller than one FP64 ulp of
        # the row residual; retain it in the same Huber region.
        from fractions import Fraction
        for sign in (-1,1):
            for threshold in (.5,2048.):
                m,t,a,meta=self.reference_fixture(nf=1,friction=True)
                x=np.zeros(35,np.float32);x[:2]=[sign*1024,2**-20]
                y=x.copy();y[1]=np.nextafter(x[1],np.float32(np.inf))
                t['qfrc_smooth'][:]=x;t['qacc_smooth'][:]=x
                t['efc_J'][0,:2]=1.;a['efc_D'][0]=2.;a['efc_frictionloss'][0]=2*threshold
                p=w.reference_problem(m,t,a,meta)
                dx=Fraction(float(y[1]))-Fraction(float(x[1]))
                r0=Fraction(float(x[0]))+Fraction(float(x[1]))
                th=Fraction(threshold)
                def penalty(z):
                    u=abs(z)
                    return u*u if u<=th else 2*th*(u-th/2)
                exact=float(dx*dx/2+penalty(r0+dx)-penalty(r0))
                np.testing.assert_array_max_ulp(w.reference_objective_delta(p,x,y),exact,maxulp=2)
                self.assertEqual(w.reference_objective_delta(p,x,x),0.)

    def test_reference_gradient_and_smooth_cost_distinction(self):
        m,t,a,meta=self.reference_fixture(ne=1)
        t['qfrc_smooth'][0]=1.;t['qacc_smooth'][0]=.75;t['efc_J'][0,0]=1.;a['efc_D'][0]=2.
        p=w.reference_problem(m,t,a,meta);x=np.zeros(35);x[0]=.5
        e=w.reference_eval(p,x);h=1e-5;v=np.zeros(35);v[0]=h
        fd=(w.reference_eval(p,x+v)['objective']-w.reference_eval(p,x-v)['objective'])/(2*h)
        self.assertAlmostEqual(fd,e['gradient'][0],places=9)
        self.assertNotEqual(e['objective'],e['source_cost'])

    def test_reference_rejects_unsupported_and_invalid_inputs(self):
        m,t,a,meta=self.reference_fixture(nf=1,friction=True)
        a['efc_frictionloss'][0]=1.
        with self.assertRaises(ValueError):w.reference_problem(m,t,a,meta)
        a['efc_D'][0]=1.;meta['cone'][...]=1
        with self.assertRaises(ValueError):w.reference_problem(m,t,a,meta)
        meta['cone'][...]=0;m[0,0]=-1.
        with self.assertRaises(ValueError):w.reference_problem(m,t,a,meta)
        m[0,0]=1.;t['efc_J'][0,0]=np.nan
        with self.assertRaises(ValueError):w.reference_problem(m,t,a,meta)

    def test_reference_gap_bound_on_coupled_problem(self):
        m,t,a,meta=self.reference_fixture(ne=1)
        m[0,1]=m[1,0]=.25;t['efc_J'][0,:2]=[1.,-1.]
        t['efc_aref'][0]=2.;a['efc_D'][0]=4.
        p=w.reference_problem(m,t,a,meta);x=np.zeros(35)
        r=w.solve_reference(p,x);e=w.reference_eval(p,x)
        h=p['m']+(p['j'].T*p['d'])@p['j']
        expected=np.linalg.solve(h,p['j'].T@(p['d']*p['aref']))
        np.testing.assert_allclose(r['acceleration'],expected,rtol=0,atol=1e-12)
        gap=e['objective']-r['evaluation']['objective']
        self.assertGreater(gap,0.)
        self.assertLessEqual(gap,float(e['gradient']@e['gradient'])/(2*p['lambda_min']))
        self.assertLess(r['objective_gap_upper_estimate'],1e-18)


    def iteration_fixture(self,n=1):
        a,m,t=self.fixture()
        _,_,_,meta=self.reference_fixture()
        # Consistent zero-objective fixture; explicit termination predicates.
        for k in ('initial_cost','cost','warm_cost','smooth_cost','scaled_improvement'):
            a[k][...]=0.
        a['solver_niter'][...]=n
        a['prev_cost'][...]=0. if n else np.inf
        a['scaled_improvement'][...]=0. if n else np.inf
        a['iteration_cap'][...]=(n==3)
        a['improvement_stop'][...]=(n>0)
        history={k:np.zeros((4,)+a[k].shape,np.float32) for k in
                 ('qacc','Ma','Jaref','grad','efc_force','qfrc_constraint','cost')}
        history['search']=np.zeros((4,35),np.float32)
        history['alpha']=np.zeros(3,np.float32);history['valid']=np.arange(3)<n
        return history,a,m,t,meta

    def test_iteration_zero_one_three_prefix(self):
        for n in (0,1,3):
            h,a,m,t,meta=self.iteration_fixture(n)
            r=w.read_iteration_trace(h,a,m,t,meta)
            self.assertEqual(r['iterations'],n)
            self.assertEqual(len(r['states']),n+1)
            self.assertEqual(len(r['steps']),n)
            self.assertFalse(r['causal_attribution_verified'])

    def test_iteration_boundary_padding_and_mask_rejected(self):
        for key,index,value in (('qacc',(1,0),1.),('cost',0,1.),('alpha',2,1.),
                                ('grad',(3,0),1.),('valid',2,True)):
            h,a,m,t,meta=self.iteration_fixture()
            h[key][index]=value
            with self.assertRaises(ValueError):w.read_iteration_trace(h,a,m,t,meta)

    def test_iteration_nonzero_alpha_and_cost_diagnostic(self):
        h,a,m,t,meta=self.iteration_fixture()
        h['search'][0,0]=2.;h['alpha'][0]=.5
        h['qacc'][1,0]=1.;a['qacc'][0]=1.;t['qacc'][0]=1.
        h['Ma'][1,0]=1.;a['Ma'][0]=1.
        h['grad'][1,0]=1.;a['grad'][0]=1.
        h['cost'][1]=.5;a['cost'][...]=.5
        a['scaled_improvement'][...]=-.5/35
        a['scaled_gradient'][...]=1./35;a['gradient_stop'][...]=False
        r=w.read_iteration_trace(h,a,m,t,meta)
        self.assertEqual(r['steps'][0]['step_residual_max'],0.)
        self.assertEqual(r['steps'][0]['cost_change'],.5)
        self.assertEqual(r['states'][1]['source_cost_difference'],0.)
        self.assertTrue(r['exit']['negative_improvement'])

    def test_reference_cost_mismatch_is_reported(self):
        h,a,m,t,meta=self.iteration_fixture()
        r=w.compare_reference(a,m,t,meta)
        self.assertEqual(r['source_cost_difference'],0.)
        a['cost'][...]=1.
        self.assertEqual(w.compare_reference(a,m,t,meta)['source_cost_difference'],1.)
        self.assertFalse(r['scientific_acceptance'])

    def test_alpha_adapter_pin_rejects_other_source(self):
        with self.assertRaises(ValueError):w.project_alpha_adapter(b'def make_cpu_style_linesearch(): pass')

    def test_actual_r3_discarded_point_and_bounded_reference(self):
        # Exact branch crossing: saturated friction into quadratic region,
        # unilateral active to inactive, and reversed/zero steps.
        m,t,a,meta=self.reference_fixture(nf=1,friction=True)
        t['efc_J'][0,0]=t['efc_J'][1,1]=1.
        a['efc_D'][:2]=[2.,3.];a['efc_frictionloss'][0]=1.
        p=w.reference_problem(m,t,a,meta)
        x=np.zeros(35);y=np.zeros(35);x[:2]=[1.,-2.];y[:2]=[-.25,1.]
        self.assertEqual(w.reference_objective_delta(p,x,y),-8.65625)
        self.assertEqual(w.reference_objective_delta(p,y,x),8.65625)
        self.assertEqual(w.reference_objective_delta(p,x,x),0.)
        self.assertEqual(w.reference_eval(p,y)['objective']-w.reference_eval(p,x)['objective'],-8.65625)
        for bad in (np.zeros(34),np.full(35,np.nan)):
            with self.assertRaises(ValueError):w.reference_objective_delta(p,x,bad)
        m,t,a,meta=self.reference_fixture()
        t['qfrc_smooth'][0]=t['qacc_smooth'][0]=1.
        p=w.reference_problem(m,t,a,meta)
        x=np.zeros(35);direction=np.eye(35)[0]
        # Actual lane 4/tick 0/substep 1 six-point trace. The quadratic
        # problem is synthetic; full frozen G1 inputs are in retained 00.leaf.
        points=np.array([[0.,21238.30859375,-39880.265625,39880.26171875],
            [1.,618028.9375,1464042.625,1902036.625],
            [1.,618028.9375,1464042.625,1902036.625],
            [.23027634620666504,32047.15234375,151358.421875,929531.5],
            [.5,117543.921875,540890.5,1839338.125],
            [.06744332611560822,19626.599609375,2252.859375,902452.0]],np.float32)
        result=w.evaluated_descent_candidate(p,x,direction,points,np.float32(0))
        self.assertEqual(result['candidate']['index'],5)
        self.assertTrue(result['candidate']['independently_improves'])
        self.assertFalse(result['runtime_authorized'])
        self.assertIsNone(w.evaluated_descent_candidate(p,x,direction,points,np.float32(1))['candidate'])
        self.assertIsNone(w.evaluated_descent_candidate(p,x,-direction,points,np.float32(0))['candidate'])
        bad=points.copy();bad[-1,0]=4.
        self.assertFalse(w.evaluated_descent_candidate(p,x,direction,bad,np.float32(0))['candidate']['independently_improves'])
        for q,alpha in ((points[:0],0.),(points,.25),(np.vstack([points,points]),0.)):
            with self.assertRaises(ValueError):w.evaluated_descent_candidate(p,x,direction,q,alpha)
        old=w.solve_reference(p,x)
        bounded=w.solve_reference(p,x,step_cap=3,trial_cap=6)
        np.testing.assert_array_equal(old['acceleration'],bounded['acceleration'])
        self.assertNotIn('line_search_points',old)
        self.assertEqual(bounded['line_search_points'],[2])
        self.assertNotIn('trajectory',bounded)
        from unittest.mock import patch
        with patch.object(w,'reference_eval',wraps=w.reference_eval) as measured:
            cap=w.solve_reference(p,x,step_cap=1,trial_cap=6)
            count=measured.call_count
            measured.reset_mock()
            traced=w.solve_reference(p,x,step_cap=1,trial_cap=6,trace_metrics=True)
            self.assertEqual(measured.call_count,count)
        np.testing.assert_array_equal(cap['acceleration'],traced['acceleration'])
        self.assertEqual(traced['stop_reason'],'ITERATION_CAP')
        self.assertTrue(traced['final_gradient_target_reached'])
        self.assertEqual(traced['line_search_points'],[2])
        self.assertEqual(traced['trajectory'],[dict(iteration=1,objective=0.,gradient_norm=0.,
                                                   force_residual_max=0.,points=2)])
        stationary=w.solve_reference(p,traced['acceleration'],trace_metrics=True)
        self.assertEqual(stationary['trajectory'],[])
        self.assertEqual(stationary['line_search_points'],[])
        self.assertTrue(stationary['final_gradient_target_reached'])
        with self.assertRaises(ValueError):w.solve_reference(p,x,trace_metrics=1)
        for steps,trials in ((0,6),(65,6),(3,0),(3,61),(True,6)):
            with self.assertRaises(ValueError):w.solve_reference(p,x,step_cap=steps,trial_cap=trials)
