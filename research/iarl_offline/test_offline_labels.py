import unittest
from offline_labels import Outcome as O, recovery_label as R, dynamics_valid as D, lane_split as S

class Tests(unittest.TestCase):
    def test_complete(self): self.assertEqual(R([O('a',2),O('a',3,complete=True)],5),(1,2,'strict_complete'))
    def test_unsafe_precedence(self): self.assertEqual(R([O('a',2,unsafe=True,complete=True)],5),(0,1,'unsafe_or_terminal'))
    def test_terminal(self): self.assertEqual(R([O('a',2,terminal=True)],5),(0,1,'unsafe_or_terminal'))
    def test_timeout(self): self.assertEqual(R([O('a',2,timeout=True,complete=True)],5),(None,0,'timeout_or_command'))
    def test_command(self): self.assertEqual(R([O('a',2,command_change=True)],5),(None,0,'timeout_or_command'))
    def test_boundary(self): self.assertEqual(R([O('a',2),O('b',0,complete=True)],5),(None,1,'boundary_or_gap'))
    def test_gap(self): self.assertEqual(R([O('a',2),O('a',4,complete=True)],5),(None,1,'boundary_or_gap'))
    def test_repeat(self): self.assertEqual(R([O('a',2),O('a',3,push=True),O('a',4,complete=True)],5),(1,3,'strict_complete'))
    def test_short(self): self.assertEqual(R([O('a',2)],5),(None,1,'insufficient_followup'))
    def test_horizon(self): self.assertEqual(R([O('a',2),O('a',3,complete=True)],1),(0,1,'horizon_without_completion'))
    def test_dynamics(self):
        self.assertTrue(D(O('a',2)))
        for k in ('push','boundary','terminal','timeout','command_change'):
            self.assertFalse(D(O('a',2,**{k:True})))
    def test_split(self):
        a=[S('r8e',i) for i in range(128)]
        self.assertEqual(a,[S('r8e',i) for i in range(128)])
        self.assertEqual(set(a),{'train','validation','test'})
    def test_invalid(self):
        with self.assertRaises(ValueError): R([],5)
        with self.assertRaises(ValueError): R([O('a',2)],0)
        with self.assertRaises(ValueError): S('r8e',-1)

if __name__=='__main__': unittest.main()
