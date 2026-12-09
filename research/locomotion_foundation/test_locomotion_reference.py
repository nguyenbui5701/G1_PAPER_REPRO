"""Synthetic host checks; no physics, training, or threshold admission."""
import math
import unittest
from .locomotion_reference import residual_targets, hip_deviation_cost, tangential_slip


class LocomotionReferenceTest(unittest.TestCase):
    def test_residual_bounds(self):
        for a in (-1., 0., 1.):
            q = residual_targets([a, a], [0., .2], [-.2618, -2.], [.2618, 3.], [True]*2, [.5, .3], [.5, .4])
            self.assertAlmostEqual(q[0], a*.2618)
            self.assertAlmostEqual(q[1], .2+a*(.4 if a >= 0 else .3))

    def test_residual_invalid(self):
        for span in (0., -1., float('nan')):
            with self.assertRaises(ValueError): residual_targets([0.], [0.], [-1.], [1.], [True], [span], [1.])
        with self.assertRaises(ValueError): residual_targets([0.], [2.], [-1.], [1.], [True], [1.], [1.])

    def test_legacy_hip_asymmetry(self):
        e = (.2, .1, .3, .4)
        self.assertAlmostEqual(hip_deviation_cost(e, .35, threshold=.1, symmetric=False), .5)
        self.assertAlmostEqual(hip_deviation_cost(e, -.35, threshold=.1, symmetric=False), 1.)

    def test_symmetric_hip(self):
        e = (.2, .1, .3, .4)
        for v in (-.35, -.175, .175, .35):
            self.assertAlmostEqual(hip_deviation_cost(e, v, threshold=.1, symmetric=True), .5)
        for v in (-.1, 0., .1):
            self.assertAlmostEqual(hip_deviation_cost(e, v, threshold=.1, symmetric=True), 1.)

    def test_hip_schema(self):
        with self.assertRaises(ValueError): hip_deviation_cost([1.], .35, threshold=.1, symmetric=True)
        with self.assertRaises(ValueError): hip_deviation_cost([0.]*4, float('nan'), threshold=.1, symmetric=True)

    def test_stationary_contact_and_normal_motion(self):
        self.assertEqual(tangential_slip([0,0,0], [0,0,0], [0,0,1], True), 0)
        self.assertEqual(tangential_slip([0,0,2], [0,0,0], [0,0,1], True), 0)
        self.assertEqual(tangential_slip([1,2,3], [1,2,3], [0,0,1], True), 0)

    def test_inclined_and_swing(self):
        self.assertAlmostEqual(tangential_slip([1,0,0], [0,0,0], [1,0,1], True), math.sqrt(.5))
        self.assertEqual(tangential_slip([1,0,0], [0,0,0], [1,0,1], False), 0)

    def test_slip_bad_witness(self):
        for n in ([0,0,0], [1,2], [0,0,float('inf')]):
            with self.assertRaises(ValueError): tangential_slip([0,0,0], [0,0,0], n, True)


if __name__ == '__main__':
    unittest.main()
