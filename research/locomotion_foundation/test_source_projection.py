"""Host-only tests for exact-anchor rejection, no native imports."""
import unittest
from .source_projection import ANCHORS, project_joystick, replace_unique


class SourceProjectionTest(unittest.TestCase):
    def test_unique_anchor_and_rejection(self):
        self.assertEqual(replace_unique('abc', 'b', 'B'), 'aBc')
        for text in ('ac', 'abbc'):
            with self.assertRaises(ValueError):
                replace_unique(text, 'b', 'B')

    def test_reject_wrong_source(self):
        for value in (b'', b'def fake(): pass', 'not bytes'):
            with self.assertRaises(ValueError):
                project_joystick(value)

    def test_projection_anchor_inventory(self):
        self.assertEqual(len(ANCHORS), 12)
        self.assertEqual(len({a for a,b in ANCHORS}), 12)
        self.assertTrue(all(a != b for a,b in ANCHORS))
        self.assertIn('jp.abs(cmd[1]) > 0.1', ANCHORS[10][1])


    def test_ppo_wrong_source(self):
        from .source_projection import audit_ppo, PPO_AUDIT_ANCHORS
        self.assertEqual(len(PPO_AUDIT_ANCHORS),9)
        with self.assertRaises(ValueError):
            audit_ppo(b'def train(): pass')
