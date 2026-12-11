import unittest
import numpy as np
from . import lf1_r4_solver_exit_witness as w

class SolverExitHeldTest(unittest.TestCase):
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
