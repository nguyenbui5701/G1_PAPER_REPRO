import tempfile, unittest, sys, types, importlib.util
from pathlib import Path
from unittest.mock import patch
from . import scphc_r4_ndc2_held as h

class T(unittest.TestCase):
    def fixture(self, root):
        p = root/'collision_convex.py'; p.write_bytes(b'x = 1\n')
        (root/'collision_driver.py').write_bytes(b'pass\n')
        old=p.read_bytes(); new=b'x = 2\n'
        return p, old, new
    def test_preimport(self):
        h.preimport_check({'jax':None})
        with self.assertRaisesRegex(ValueError,'ALREADY_IMPORTED'):h.preimport_check({'mujoco.mjx':None})
    def test_loader(self):
        with tempfile.TemporaryDirectory() as d:
            p,old,new=self.fixture(Path(d))
            with patch.multiple(h, ORIGINAL_SHA=h.sha(old),CANDIDATE_SHA=h.sha(new),DRIVER_BLOB=h.blob((p.parent/'collision_driver.py').read_bytes())):
                f=h.prepare_finder(p,lambda raw:(new.decode(),{'candidate_sha256':h.sha(new)}),gate=lambda:True)
                self.assertNotIn(f,sys.meta_path)
                self.assertIsNone(f.find_spec('unrelated'))
                spec=f.find_spec(h.COLLISION,[str(p.parent)])
                m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
                self.assertEqual(m.x,2);self.assertEqual(p.read_bytes(),old)
                self.assertFalse((p.parent/'__pycache__').exists())
                with self.assertRaisesRegex(ValueError,'RELOAD_OR_REPEAT'):f.find_spec(h.COLLISION,[str(p.parent)])
    def test_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p,old,new=self.fixture(Path(d));f=h.CollisionFinder(p,old,new,lambda:False)
            with self.assertRaisesRegex(ValueError,'LIVE_GATE'):f.find_spec(h.COLLISION,[str(p.parent)])
    def test_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            p,old,new=self.fixture(Path(d));f=h.CollisionFinder(p,old,new,lambda:True)
            p.write_bytes(b'x = 3\n')
            with self.assertRaisesRegex(ValueError,'IMPORT_SOURCE'):f.find_spec(h.COLLISION,[str(p.parent)])
    def test_storage(self):
        r=h.storage_estimate(10603802,20)
        self.assertEqual(r['projected_report_bytes'],12724563);self.assertEqual(r['projected_other_bytes'],94655142)
        self.assertFalse(r['future_storage_certified'])
        self.assertLess(r['projected_other_bytes'],r['other_cap_bytes'])
        self.assertLess(r['projected_total_bytes'],r['total_cap_bytes'])
        with self.assertRaisesRegex(ValueError,'STORAGE_INPUT'):h.storage_estimate(1,0)

    def test_binding_and_mutations(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'collision_convex.py'
            old=b'pass\n'
            new=b'def _box_box(): return 1\ndef _convex_convex(): return 2\ndef box_box(): return _box_box()\ndef convex_convex(): return _convex_convex()\ndef hfield_convex(): return _convex_convex()\n'
            p.write_bytes(old);dp=p.parent/'collision_driver.py';dp.write_bytes(b'pass\n')
            with patch.multiple(h, ORIGINAL_SHA=h.sha(old),CANDIDATE_SHA=h.sha(new),DRIVER_BLOB=h.blob(dp.read_bytes())):
                f=h.prepare_finder(p,lambda raw:(new.decode(),{'candidate_sha256':h.sha(new)}),gate=lambda:True)
                spec=f.find_spec(h.COLLISION,[str(p.parent)])
                m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
                driver=types.ModuleType(h.DRIVER);driver.__file__=str(dp)
                g=types.SimpleNamespace(BOX=1,MESH=2,HFIELD=3);driver.GeomType=g
                for name in ('box_box','convex_convex','hfield_convex'):setattr(driver,name,getattr(m,name))
                driver._COLLISION_FUNC={(1,1):m.box_box,(1,2):m.convex_convex,(2,2):m.convex_convex,
                    (3,1):m.hfield_convex,(3,2):m.hfield_convex}
                mods={h.COLLISION:m,h.DRIVER:driver}
                self.assertEqual(h.verify_binding(f,mods)['candidate_sha256'],h.sha(new))
                driver._COLLISION_FUNC[(1,2)]=m.box_box
                with self.assertRaisesRegex(ValueError,'DRIVER_IDENTITY'):h.verify_binding(f,mods)
                driver._COLLISION_FUNC[(1,2)]=m.convex_convex
                exec('def _box_box(): return 99',vars(m))
                with self.assertRaisesRegex(ValueError,'PRIVATE_CODE_IDENTITY'):h.verify_binding(f,mods)

if __name__=='__main__':unittest.main(verbosity=2)
