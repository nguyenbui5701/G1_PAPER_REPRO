"""Focused actual-source projection tests; no target admission or native execution."""
import inspect,sys,unittest
from . import scphc_r4b6_runtime as rt
from . import scphc_r4b5_runtime as old
from . import scphc_r4_matched_runtime as mt

class RuntimeTests(unittest.TestCase):
    def test_worker_projection(self):
        src=rt.worker_source(inspect.getsource(old.worker));compile(src,'<B6 test>','exec')
        self.assertNotIn('path=root/h.PARENT/h.POLICY',src)
        self.assertNotIn('nets,params=loader(path)',src)
        self.assertEqual(src.count('capture(root,auth,out,inp,env,code,wrap,loader,networks,'),1)
        self.assertEqual(src.count('h4_shared_frozen_loader('),1)
        self.assertIn('audit_tree(jax,np,p,t)',src)
    def test_private_namespace_isolation(self):
        orig=(old.OUT,old.MARKER,old.ROLE,mt.OUT,mt.MARKER,mt.ROLE)
        ns=rt.private_namespace()
        self.assertEqual((ns['OUT'],ns['MARKER'],ns['ROLE']),(rt.OUT,rt.MARKER,rt.ROLE))
        self.assertIs(ns['authorize'],rt.authorize)
        self.assertEqual((old.OUT,old.MARKER,old.ROLE,mt.OUT,mt.MARKER,mt.ROLE),orig)
        self.assertFalse(any(k.split('.')[0] in ('jax','jaxlib','mujoco','brax','mujoco_playground') for k in sys.modules))
    def test_dynamic_actor_and_normalizer(self):
        from types import SimpleNamespace
        seen=[]
        def make(nets):
            seen.append(nets)
            def inference(params,deterministic):
                self.assertTrue(deterministic)
                return lambda obs,key: (params[0]+params[1]+obs,None)
            return inference
        step=rt.build_policy_step(SimpleNamespace(jit=lambda f:f),None,None,None,
            SimpleNamespace(make_inference_fn=make),'shared',lambda xp,jax,env,wrap,policy,s:policy(s,None)[0])
        self.assertEqual(step((2,3),10),15)
        self.assertEqual(step((7,11),10),28)
        self.assertEqual(seen,['shared'])
        src=inspect.getsource(rt.capture)
        self.assertIn('step(actor_params,s)',src)
        self.assertIn('actor_params=(params[0],params[1])',src)
    def test_reference_semantics_before_worker(self):
        src=inspect.getsource(rt.supervisor)
        self.assertLess(src.index('admit_reference('),src.index("run(out,'worker.log'"))
        self.assertIn('canonical_json(result[0])==j.canonical_json(historical)',inspect.getsource(rt.reference_replay))
    def test_threshold_parity(self):
        from . import scphc_r4b as b3
        self.assertEqual(float(rt.anc.TRACK_L),b3.TRACK_L)
        self.assertEqual(float(rt.anc.TRACK_A),b3.TRACK_A)
    def test_current_marker_not_b6(self):
        self.assertNotEqual(rt.MARKER,mt.MARKER);self.assertNotEqual(rt.OUT,mt.OUT)
        self.assertNotIn(rt.MARKER,rt.anc.PINS)
        self.assertEqual(rt.anc.plan()['groups'],192)
if __name__=='__main__':unittest.main()
