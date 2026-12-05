"""Focused zero-native fixtures for compact cohort, budget and fail-closed entry."""
import unittest
import numpy as np
from . import r6b13_native as n,r6b13_integrated as i

class TestIntegrated(unittest.TestCase):
    def test_prospective_no_replacement(self):
        groups=np.zeros(128,np.int32);groups[6]=1
        events={5:dict(tick=10,motion=2),3:dict(tick=10,motion=2),
                2:dict(tick=11,motion=2),6:dict(tick=20,motion=2)}
        tiers=np.ones(128,np.int32);tiers[6]=-1
        cells=n.select_cells(events,groups,tiers)
        self.assertEqual(len(cells),12)
        self.assertEqual(cells[0,2],3)
        self.assertEqual(cells[1,2],6)
        self.assertIsNone(cells[0,1])

    def test_budget_includes_shape_witness_and_original_tail(self):
        d=i.maximum_charge(608,12,2,8,8)
        self.assertEqual(d['prefix'],155648)
        self.assertEqual(d['per_anchor'],5992)
        self.assertEqual(d['total'],227552)
        self.assertFalse(d['runtime_authorized'])
        with self.assertRaises(ValueError):i.maximum_charge(608,13,2,8,8)

    def test_exact_signed_zero(self):
        self.assertFalse(n.exact(np.array([0],np.float32),np.array([-0.],np.float32)))
        self.assertTrue(n.exact(np.array([1],np.float32),np.array([1],np.float32)))

    def test_runtime_denied(self):
        for module in (n,i):
            with self.assertRaises(RuntimeError):module.runtime()

if __name__=='__main__':unittest.main()
