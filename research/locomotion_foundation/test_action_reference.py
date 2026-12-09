"""Synthetic host fixtures only; not G1/MJX admission."""
import unittest
from .action_reference import position_targets


class ActionReferenceTest(unittest.TestCase):
    def map(self, x, q=0., lo=-.2618, hi=.2618, limited=True):
        return position_targets([x], [q], [lo], [hi], [limited])[0]

    def test_endpoints(self):
        self.assertEqual(self.map(-1), -.2618)
        self.assertEqual(self.map(1), .2618)

    def test_neutral_and_asymmetric_range(self):
        self.assertEqual(self.map(0, .2, -.5, 1.), .2)
        self.assertAlmostEqual(self.map(-.5, .2, -.5, 1.), -.15)
        self.assertAlmostEqual(self.map(.5, .2, -.5, 1.), .6)

    def test_grid(self):
        for i in range(-100, 101):
            self.assertTrue(-.2618 <= self.map(i / 100) <= .2618)

    def test_multiple_actuators(self):
        self.assertEqual(position_targets([-1, 0, 1], [0, .1, 0], [-1, -1, -2], [1, 1, 2], [True]*3), (-1, .1, 2))

    def test_outside_action(self):
        for x in (-1.01, 1.01, float('nan'), float('inf')):
            with self.assertRaises(ValueError): self.map(x)

    def test_bad_model(self):
        for q, lo, hi, lim in ((0, 1, -1, True), (0, 0, 0, True), (2, -1, 1, True), (0, -1, 1, False), (0, -1, 1, 1)):
            with self.assertRaises(ValueError): self.map(0, q, lo, hi, lim)

    def test_shape(self):
        with self.assertRaises(ValueError): position_targets([0, 1], [0], [-1], [1], [True])

    def test_nonfinite_model(self):
        with self.assertRaises(ValueError): self.map(0, hi=float('inf'))


if __name__ == '__main__':
    unittest.main()
