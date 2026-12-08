import copy
import math
import unittest
try:
    from .scphc_r4b73 import preview
except ImportError:
    from scphc_r4b73 import preview

def fixture():
    return [[(m+1)/6 if m<6 else 1. for m in range(12)] if p!=3
            else [0.]*6+[(j+1)/6 for j in range(6)] for p in range(6)]

class TestR4B73(unittest.TestCase):
    def test_identity_and_immutability(self):
        c=fixture();before=copy.deepcopy(c)
        q=preview(c,1)
        self.assertEqual(q['old_mass'],q['new_mass'])
        self.assertEqual(c,before)
        self.assertIsNone(q['actual_cdf'])
    def test_only_profile3(self):
        c=fixture();q=preview(c,1.25)
        for p in (0,1,2,4,5):
            self.assertEqual(q['hypothetical_cdf'][p],c[p])
        self.assertGreater(q['new_mass'][1],q['old_mass'][1])
        self.assertGreater(q['new_mass'][3],q['old_mass'][3])
        self.assertTrue(all(v<1 for v in q['peer_ratios'].values()))
        self.assertEqual(math.fsum(q['new_mass']),1.)
        self.assertIsNone(q['selected_alpha'])
        self.assertEqual(q['gate_feasibility'],'UNKNOWN')
    def test_reject_invalid_alpha(self):
        for x in (True,float('nan'),.5,3):
            with self.assertRaises(ValueError):preview(fixture(),x)
    def test_reject_lost_support(self):
        c=fixture();c[3][7]=c[3][6]+1e-12
        with self.assertRaisesRegex(ValueError,'SUPPORT'):preview(c,1.25)
    def test_reject_leakage(self):
        c=fixture();c[3][5]=.001
        with self.assertRaisesRegex(ValueError,'SUPPORT'):preview(c,1.25)

if __name__=='__main__':unittest.main()
