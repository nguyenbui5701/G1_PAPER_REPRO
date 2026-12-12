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


    def test_line_search_bracket_budget_overshoot(self):
        import jax
        import jax.numpy as jp
        from .model_binding import cpu_style_alpha
        self.assertEqual(jax.default_backend(),'cpu')
        table=jp.asarray([[0.,10.,-1.,1.],[1.,8.,-.5,1.],[1.5,7.,.8,1.],
                          [.7,6.,.6,1.],[1.25,5.,-.2,1.],[.1,4.,.4,1.],[1.45,4.,-.1,1.]],jp.float32)
        def point(a):
            ix=jp.argmin(jp.abs(table[:,0]-a))
            return table[ix].at[0].set(a)
        zero=jp.asarray(0.,jp.float32);gtol=jp.asarray(.001,jp.float32)
        old,(alpha,points,count)=jax.jit(lambda:(cpu_style_alpha(jax,jp,point,gtol,5,zero),
                                      r.traced_alpha(jax,jp,point,gtol,5,zero)))()
        self.assertEqual(int(count),7)
        self.assertEqual(np.asarray(old).tobytes(),np.asarray(alpha).tobytes())
        self.assertEqual(r.replay_alpha(np.asarray(points),int(count),np.float32(.001),np.asarray(alpha),False)['evaluations'],7)

    def test_control_capture_calls_and_finite_binary_roundtrip(self):
        import jax
        from types import SimpleNamespace
        from .fullstate import leaf_packet
        from .lf1_r4_solver_attribution import FIELDS
        class State(SimpleNamespace):
            def replace(self,**changes):return State(**{**vars(self),**changes})
        values={k:np.zeros(1,np.float32) for k in FIELDS}
        values.update(qpos=np.zeros(36,np.float32),qvel=np.zeros(35,np.float32),
                      qM=np.eye(35,dtype=np.float32),warm=np.array(0,np.int32))
        state=State(**values)
        target=np.zeros(29,np.float32)
        raw,m,t=self.fixture()
        ex=r.unpack_exit(raw['exit']);counts={'forward':0,'euler':0}
        def f(model,data):
            counts['forward']+=1
            return data.replace(warm=data.warm+np.int32(1)),ex,raw['metadata'],raw['history']
        def e(model,data):
            counts['euler']+=1
            return data.replace(qpos=data.qpos+np.float32(1.))
        def scan(body,carry,unused,length):
            rows=[]
            for _ in range(length):
                carry,row=body(carry,None);rows.append(row)
            return carry,jax.tree_util.tree_map(lambda *x:np.stack(x),*rows)
        final,record=r.control_capture(scan,f,e,lambda m,d:d.qM,
                 lambda d:dict(warm=d.warm),lambda d:dict(dummy=np.array(0,np.int32)),
                 np,None,state,target)
        self.assertEqual(counts,dict(forward=11,euler=10))
        self.assertEqual(final.warm,10)
        self.assertEqual(record['physics']['endpoint_physical']['warm'],11)
        packet=leaf_packet(jax,np,record,r.PACKET_CAP)
        decoded=r.decode_packet(packet)
        np.testing.assert_array_equal(decoded['physics']['integrated_qpos'],final.qpos)
        self.assertEqual(decoded['solver']['exit']['prev_cost'].shape,(10,))
        self.assertTrue(decoded['solver']['exit']['prev_cost_initial_inf'].all())
        self.assertEqual(decoded['endpoint_solver']['exit']['prev_cost'].item(),0.)

    def test_warning_provenance_is_not_operand_proof(self):
        import warnings
        with warnings.catch_warnings(record=True) as emitted:
            with r.WarningWitness() as witness:
                warnings.warn('overflow encountered in cast',RuntimeWarning)
            report=witness.receipt()
        self.assertEqual(len(emitted),1)
        self.assertEqual(report['warning_count'],1)
        self.assertEqual(report['warnings'][0]['category'],'RuntimeWarning')
        self.assertFalse(report['overflow_operand_verified'])
        self.assertFalse(report['warning_origin_verified'])


def run_focused_cpu(root):
    """Fresh-process CPU-only interface qualification, not native admission."""
    import os
    import sys
    from pathlib import Path
    from importlib import metadata
    from .source_inventory import host_bootstrap_identity
    from .lf1_r4_cpu import bootstrap_cpu
    root = Path(root).resolve()
    if root != Path(__file__).resolve().parents[2]:
        raise RuntimeError('R3 focused root binding')
    boot = host_bootstrap_identity(root, executable=sys.executable,
                                   prefix=sys.prefix, environ=os.environ)
    if boot['reasons']:
        raise RuntimeError('R3 focused host bootstrap ' + str(boot['reasons']))
    for name, version in (('numpy', '1.26.4'), ('jax', '0.4.35'),
                          ('jaxlib', '0.4.35'), ('mujoco', '3.2.7'),
                          ('mujoco-mjx', '3.2.7')):
        if metadata.version(name) != version:
            raise RuntimeError('R3 focused dependency ' + name)
    # Existing SHA-pinned process-local shim BEFORE first JAX import.
    # A partially initialized interpreter is rejected; never retry import.
    bootstrap_cpu(root)
    prefix = 'research.locomotion_foundation.'
    modules = ('test_lf1_r4_r2_stop_forensics',
               'test_lf1_r4_serial_measurement',
               'test_lf1_r4_solver_exit_witness',
               'test_lf1_r4_r3_held')
    suites = [unittest.defaultTestLoader.loadTestsFromName(prefix + name)
              for name in modules]
    if [s.countTestCases() for s in suites] != [3, 5, 16, 9]:
        raise RuntimeError('R3 focused exact inventory')
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(
        unittest.TestSuite(suites))
    if (not result.wasSuccessful() or result.testsRun != 33
            or result.skipped or result.expectedFailures or result.unexpectedSuccesses):
        raise RuntimeError('R3 focused test result not exact PASS')
    print('R3_FOCUSED_CPU_EXACT_33_PASS', flush=True)
