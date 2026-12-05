import inspect
import unittest
import numpy as np
from . import r6b13r1_native as r
from . import r6b13_native as old

class TestR1(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(128*100+128+1+1,r.CAP)
        self.assertEqual((r.LANE,r.TICKS,r.STREAM),(5,100,131))
    def test_exact_fields(self):
        a=np.array([0.],np.float32)
        self.assertEqual(r.compare_fields({'x':a},{'x':a.copy()}),[])
        self.assertEqual(r.compare_fields({'x':a},{'x':-a}),['x'])
        with self.assertRaises(ValueError):r.compare_fields({'x':a},{})
    def test_classification(self):
        self.assertEqual(r.classify(False,False,False,False),'SAME_SHAPE_MISMATCH_HOLD')
        self.assertEqual(r.classify(True,False,True,False),'INFERENCE_PATH_ISOLATED_HOLD')
        self.assertEqual(r.classify(True,False,True,True),'COMPACT_NATIVE_OR_CAPTURE_MISMATCH_HOLD')
        self.assertEqual(r.classify(True,True,True,True),'DUPLICATE_REPRODUCED_EXACT_HOLD')
    def test_projection_and_denial(self):
        code=r.project_native(inspect.getsource(old.Native))
        self.assertIn('R1_FIXED_SCOPE',code)
        self.assertIn('cap==12930',code)
        self.assertLess(code.index("ctx['r5f_attempted']=True"),code.index('from . import actor'))
        with self.assertRaisesRegex(RuntimeError,'OWNER_NATIVE_GO_HOLD'):r.runtime()

if __name__=='__main__':unittest.main()
