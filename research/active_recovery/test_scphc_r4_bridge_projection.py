import unittest, struct, os
from unittest.mock import patch
try:
    from . import scphc_r4_bridge_projection as b
except ImportError:
    import scphc_r4_bridge_projection as b

class BridgeProjectionTests(unittest.TestCase):
    def test_reversible_multiple(self):
        self.assertEqual(b.checked_edit('a xx b xx c new', 'xx', 'new', 2), 'a new b new c new')
    def test_anchor_failure(self):
        with self.assertRaisesRegex(ValueError,'ANCHOR'): b.checked_edit('a xx','xx','new',2)
    def test_inventory(self):
        with self.assertRaisesRegex(ValueError,'INVENTORY'): b.project_sources({})
    def test_pin_failure(self):
        with self.assertRaisesRegex(ValueError,'PIN'): b.project_sources({k:b'forged' for k in b.PINS})
    def test_compiler_rejects_bad_patch(self):
        raw=b'x=1\n'; name='fixture.py'
        with patch.object(b,'PINS',{name:b.git_blob(raw)}), patch.object(b,'EDITS',{name:(('x=1','x=',1),)}):
            with self.assertRaises(SyntaxError): b.project_sources({name:raw})
    def test_compile_only(self):
        raw=b"raise RuntimeError('never execute')\nx=1\n"; name='fixture.py'
        with patch.object(b,'PINS',{name:b.git_blob(raw)}),patch.object(b,'EDITS',{name:(('x=1','x=2',1),)}):
            self.assertIn('x=2',b.project_sources({name:raw})[name])
    def test_bridge_identity(self):
        f32=lambda v:struct.unpack('f',struct.pack('f',v))[0]
        right=(0.,f32(-.175),0.);left=(0.,f32(.175),0.)
        self.assertEqual(b.bridge_witness(3,7,1,15,right,right,right)['original_dose_credit'],0)
        self.assertEqual(b.bridge_witness(2,5,1,12,left,left,left)['variant'],12)
        for args in [(3,7,1,14,right,right,right),(3,7,4,15,right,right,right),(3,7,1,15,right,left,right)]:
            with self.assertRaises(ValueError):b.bridge_witness(*args)
    @unittest.skipUnless(os.getenv('R4_EXACT_REPO_ROOT'),'exact repository checkout not mounted')
    def test_exact_source_bundle(self):
        p=b.read_pinned_sources(os.environ['R4_EXACT_REPO_ROOT']);self.assertEqual(set(p),set(b.PINS));self.assertIn('RIGHT_EASY = 0, 12, 13, 15',p['scphc_r4_treatment.py'])
if __name__=='__main__':unittest.main()
