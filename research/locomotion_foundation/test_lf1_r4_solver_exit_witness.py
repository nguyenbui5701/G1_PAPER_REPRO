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
