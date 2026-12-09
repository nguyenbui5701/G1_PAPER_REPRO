import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from . import scphc_r4_inventory as i

class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.out=Path(self.tmp.name)
        self.names=('final_policy.msgpack','final_state.msgpack','final_manifest.json')
        self.r={'status':'TECHNICAL_PASS','artifacts':{n:i.repair.digest(b'x') for n in self.names}}
        self.link={'receipt_count':24,'audited_chunks':24,'learning':{'receipt_count':24}}
        for n in i.BASE|set(self.names)|{i.snapshot.POLICY,i.snapshot.MANIFEST}:(self.out/n).write_bytes(b'x')
        (self.out/'report.json').write_bytes(i.repair.compact(self.r))
    def check(self):
        with patch.object(i.snapshot,'read',return_value={'policy_sha256':'a'*64}):
            return i.final_inventory(self.out,self.r,final_names=self.names,verify_prefix=lambda r,**k:self.link)
    def test_exact(self):self.assertEqual(len(self.check()['files']),17)
    def test_orphan(self):
        (self.out/i.snapshot.MANIFEST).unlink()
        with self.assertRaisesRegex(ValueError,'EXACT_FILES'):self.check()
    def test_extra(self):
        (self.out/'report.json.tmp').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError,'EXACT_FILES'):self.check()
    def test_final_tamper(self):
        (self.out/self.names[0]).write_bytes(b'y')
        with self.assertRaisesRegex(ValueError,'FINAL_SHA'):self.check()
    def test_uncommitted_edge(self):
        self.link['audited_chunks']=23
        self.assertIsNone(i.stop_disposition({},publication_uncertain=False,verify_prefix=lambda r:self.link)['credited_chunks'])
    def test_uncertain(self):
        d=i.stop_disposition({},publication_uncertain=True,verify_prefix=lambda r:self.fail('must not read uncertain prefix'))
        self.assertEqual(d['status'],'STOP_PREFIX_QUARANTINED');self.assertIsNone(d['credited_chunks'])
    def test_research_prefix(self):
        d=i.stop_disposition({},publication_uncertain=False,verify_prefix=lambda r:self.link)
        self.assertEqual(d['credited_chunks'],24);self.assertFalse(d['snapshot_credit'])
