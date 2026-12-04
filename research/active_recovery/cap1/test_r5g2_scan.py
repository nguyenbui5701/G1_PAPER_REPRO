import unittest
from . import r5g2_scan as s


class R5G2ScanTests(unittest.TestCase):
    def test_unpinned_generated_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'SCAN_SOURCE_PIN'):
            s.project_scan('def train(): pass')

    def test_unbound_closure_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'UNBOUND'):
            s.bind('def f():\n    return missing()\n',{},'f')
        self.assertEqual(s.bind('def f():\n    return x+1\n',{'x':2},'f')(),3)

    def test_zero_update_scope(self):
        self.assertEqual(s.SCOPE['optimizer_updates'],0)
        self.assertEqual(s.SCOPE['native_steps'],8192*32)

    def test_precheck_cut_required(self):
        with self.assertRaisesRegex(RuntimeError,'PRECHECK_CUT'):
            s.project_precheck('def stage(): pass')
