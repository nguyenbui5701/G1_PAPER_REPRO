import unittest
import numpy as np
from . import lf1_r4_r2_stop_forensics as f

class R4R2StopForensicsTest(unittest.TestCase):
    def test_exact_difference_and_signed_zero(self):
        a=np.array([[0.,1.],[-0.,2.]],np.float32)
        r=f.difference(a,[[0.,1.],[0.,3.]])
        self.assertEqual(r['bitwise_mismatches'],2)
        self.assertEqual(r['first']['index'],[1,0])
        self.assertEqual(r['max_abs'],1.)
        self.assertNotEqual(r['first']['actual_bytes'],r['first']['historical_bytes'])
        self.assertEqual(f.difference(a,a.tolist())['bitwise_mismatches'],0)
        with self.assertRaises(ValueError):f.difference(a,[1.,2.])
        with self.assertRaises(ValueError):f.difference(a,[[0.,1.],[0.,2.000000001]])

    def test_integer_bool_and_scalar(self):
        self.assertEqual(f.difference(np.array(3,np.int32),3)['bitwise_mismatches'],0)
        self.assertEqual(f.difference(np.array(True),False)['first']['index'],[])
        with self.assertRaises(ValueError):f.difference(np.array(3,np.int32),2**40)
        with self.assertRaises(ValueError):f.difference(np.array(True),1)
        # Per-substep scalar extraction must canonicalize rank-zero arrays.
        for value in (np.array([True]),np.array([3],np.int32),np.array([-0.],np.float32)):
            self.assertEqual(f.difference(np.asarray(value[0]),value.tolist()[0])['bitwise_mismatches'],0)

    def test_canonical_pending_stop_reconciliation(self):
        import json
        p=dict(counts=dict(reserved_controls=1,completed_controls=0,reserved_integrations=10,
            reserved_forwards=11,completed_integrations=0,completed_forwards=0,pending=(4,0),stopped=True),
            pending_packet=dict(bytes=f.PINS[f.SLOT+'/controls/00.leaf'][0],
                sha256=f.PINS[f.SLOT+'/controls/00.leaf'][1],validated=False))
        child=dict(group_quiescent=True)
        stop=dict(child=child,retry_allowed=False,actual_completion=None,prefix_error=None,
            prefix=json.loads(f.b.canon(p)))
        self.assertNotEqual(stop['prefix'],p)
        self.assertTrue(f.reconcile_prefix(stop,child,p)['prefix_reconciled'])
        p['counts']['pending']=(4,1)
        with self.assertRaises(ValueError):f.reconcile_prefix(stop,child,p)
