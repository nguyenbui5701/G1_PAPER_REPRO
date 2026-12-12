import unittest
import numpy as np
from . import lf1_r4_r3_held as r
from . import lf1_r4_solver_exit_witness as w
from . import test_lf1_r4_solver_exit_witness as fixtures

class R3HeldTest(unittest.TestCase):
    def fixture(self,n=0):
        h,a,m,t,meta=fixtures.SolverExitHeldTest().iteration_fixture(n)
        if n:
            # Reachable prefix: initial positive gradient, then zero gradient.
            a['initial_grad'][0]=1.;h['grad'][0,0]=1.
        h.update(improvement=np.zeros(4,np.float32),initial_inf=np.array([True,False,False,False]),
                 scaled_gradient=np.zeros(4,np.float32),points=np.zeros((3,7,4),np.float32),
                 point_count=np.zeros(3,np.int32),gtol=np.zeros(3,np.float32),tiny=np.arange(3)<n,
                 smag=np.zeros(3,np.float32),ls_tol=(np.arange(3)<n).astype(np.float32))
        if n:h['scaled_gradient'][0]=np.float32(1/35)
        return dict(exit=r.pack_exit(np,a),metadata=meta,history=h),m,t

    def test_zero_iteration_finite_transport(self):
        a,m,t=self.fixture()
        self.assertTrue(all(np.isfinite(v).all() for v in a['exit'].values()))
        report=r.read_solve(a,m,t)
        self.assertEqual(report['iteration']['iterations'],0)
        self.assertEqual(report['chronology'][0]['flags'],[False,False,True])
        self.assertFalse(report['scientific_acceptance'])

    def test_reachable_and_unreachable_prefix(self):
        a,m,t=self.fixture(1)
        self.assertEqual(len(r.read_solve(a,m,t)['searches']),1)
        a['history']['scaled_gradient'][0]=0.
        with self.assertRaises(ValueError):r.read_solve(a,m,t)

    def test_bad_inf_flag_or_payload(self):
        a,m,t=self.fixture()
        a['exit']['prev_cost_initial_inf']=np.array(False)
        with self.assertRaises(ValueError):r.read_solve(a,m,t)
        a,m,t=self.fixture();a['exit']['prev_cost']=np.array(1.,np.float32)
        with self.assertRaises(ValueError):r.read_solve(a,m,t)

    def test_search_replay_and_corruption(self):
        p=np.zeros((7,4),np.float32);p[:2]=[[0.,.5,-1.,1.],[1.,0.,0.,1.]]
        self.assertEqual(r.replay_alpha(p,2,np.float32(.001),np.float32(1.),False)['evaluations'],2)
        with self.assertRaises(ValueError):r.replay_alpha(p,2,.001,0.,False)
        with self.assertRaises(ValueError):r.replay_alpha(p,1,.001,1.,False)

    def test_line_search_jax_synthetic_parity(self):
        import jax
        import jax.numpy as jp
        from .model_binding import cpu_style_alpha
        self.assertEqual(jax.default_backend(),'cpu')
        zero=jp.asarray(0.,jp.float32)
        def run(params):
            def point(a):
                x=a-params[0];z=jp.maximum(a-params[1],0.)
                return jp.stack((a,.5*x*x+.5*params[2]*z*z,x+params[2]*z,1.+params[2]*(z>0)))
            gtol=jp.asarray(.001,jp.float32)
            return cpu_style_alpha(jax,jp,point,gtol,5,zero),r.traced_alpha(jax,jp,point,gtol,5,zero)
        fn=jax.jit(run)
        for p in ([1.,10.,0.],[-2.,0.,1.],[3.,.1,20.],[.2,-.1,100.],[0.,0.,0.]):
            old,(alpha,points,count)=jax.block_until_ready(fn(jp.asarray(p,jp.float32)))
            self.assertEqual(np.asarray(old).tobytes(),np.asarray(alpha).tobytes())
            r.replay_alpha(np.asarray(points),int(count),np.float32(.001),np.asarray(alpha),False)

    def test_forward_pin_rejects(self):
        with self.assertRaises(ValueError):r.project_forward(b'def forward():pass')
