"""Focused host-only tests; no native simulation or PPO."""
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    from . import hard30 as h
except ImportError:
    import hard30 as h


class Hard30Test(unittest.TestCase):
    def test_budget(self):
        c = h.contract()
        self.assertEqual(sum(c['rollouts']), 114)
        self.assertEqual(c['training'], 114 * 8192 * 32)
        self.assertEqual(c['optimizer'], 114 * 40)
        self.assertEqual(h.counters(0), h.INITIAL)
        self.assertEqual(h.counters(8)['steps'], 45613056)
        self.assertEqual(h.counters(16)['steps'], 55574528)
        self.assertEqual(h.counters(24), dict(steps=65536000, adam=10000, normalizer=466616320))
        for n in (-1, 25, True, 0.5):
            with self.assertRaises(RuntimeError):
                h.counters(n)

    def test_assignment_partition(self):
        disabled = np.repeat([True, False, False, False, False], 100)
        draw = np.tile((np.arange(100) + .5) / 100, 5)
        group = h.stratum(np, True, disabled, 0, draw)
        self.assertEqual(np.bincount(group).tolist(), [100, 240, 160])
        self.assertEqual(group.dtype, np.dtype('int32'))

    def test_boundary_and_threshold(self):
        np.testing.assert_array_equal(h.stratum(np, True, [True, False, False], 0,
                                                np.array([.1, .3999, .4])), [0, 2, 1])
        old = np.array([0, 1, 2], np.int32)
        np.testing.assert_array_equal(h.stratum(np, False, False, old, .99), old)

    def test_timing_and_direction(self):
        group = np.array([0, 1, 2, 2]); boundary = np.array([True, True, True, False])
        step, direction = h.schedule(np, group, boundary, np.array([12, 343, 21, 259]),
                                     np.array([0, 5, 4, 2]), np.array([240, 300, 300, 240]),
                                     np.array([3, 2, 3, 3]))
        np.testing.assert_array_equal(step, [12, 343, 300, 259])
        np.testing.assert_array_equal(direction, [0, 5, 3, 2])

    def test_magnitudes_and_repeat(self):
        group = np.array([0, 1, 2, 2]); count = np.array([0, 1, 0, 1])
        np.testing.assert_allclose(h.magnitude(np, group, count, np.array([.2, .59, .2, .2]),
                                               .45, .35), [.2, .59, .45, .35])
        np.testing.assert_array_equal(h.repeat_allowed(np, group, np.array([False, True, False, False])),
                                      [False, True, True, True])

    def test_pin(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'test'; p.write_bytes(b'parent')
            self.assertEqual(h.pin(p, hashlib.sha256(b'parent').hexdigest()), b'parent')
            with self.assertRaises(RuntimeError):
                h.pin(p, '0' * 64)
            with self.assertRaises(RuntimeError):
                h.parent_evidence(d)

    def test_exact_anchor(self):
        self.assertEqual(h.once('abc', 'b', 'x'), 'axc')
        for src in ('ac', 'abbc'):
            with self.assertRaises(RuntimeError):
                h.once(src, 'b', 'x')

    def test_projection_fixture(self):
        src = '''class CoverageJoystick:
    def step(self, state, action):
        age = (
	        0)
        # 0 = any, 1 = one foot contact, 2 = both foot contacts.
        body_delta = PUSH_UNIT_BODY[direction] * magnitude
        after = super().step(state, action)
        # H4M36_SPRE_REPEAT_HOOK_BEGIN
        return after.replace(info=out)
'''
        original = h.method(src, 'CoverageJoystick', 'step')
        projected = h.project_coverage(original)
        self.assertIn('hard30.repeat_allowed', projected)
        self.assertIn('super(CoverageJoystick, self).step', projected)
        self.assertIn('out[hard30.FIELD] = hard30_group', projected)
        with self.assertRaises(RuntimeError):
            h.project_coverage(original.replace('body_delta =', 'other ='))


if __name__ == '__main__':
    unittest.main()
