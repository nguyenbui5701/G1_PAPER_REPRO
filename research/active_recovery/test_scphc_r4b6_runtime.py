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
    def test_current_marker_not_b6(self):
        self.assertNotEqual(rt.MARKER,mt.MARKER);self.assertNotEqual(rt.OUT,mt.OUT)
        self.assertNotIn(rt.MARKER,rt.anc.PINS)
        self.assertEqual(rt.anc.plan()['groups'],192)
if __name__=='__main__':unittest.main()
