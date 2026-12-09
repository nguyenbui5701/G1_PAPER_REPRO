import json, tempfile, unittest, warnings, zipfile, os
from pathlib import Path
from unittest.mock import patch
try:
    from . import scphc_r4_l1_repair as r
except ImportError:
    import scphc_r4_l1_repair as r

class RepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'report.json'
    def guard(self,p,n,kind='other'):
        if sum(x.stat().st_size for x in p.iterdir() if x.is_file())+n+16*r.MIB>128*r.MIB:
            raise ValueError('CAP')
    def test_roundtrip(self):
        x={'z':[0,1.2], 'a':False}; r.write_report(self.path,x,storage_guard=self.guard)
        self.assertEqual(json.loads(self.path.read_bytes()),x)
        self.assertEqual(self.path.read_bytes(),r.compact(x))
    def test_guard_preserves_old(self):
        self.path.write_bytes(b'old')
        def no(*a,**k): raise ValueError('CAP')
        with self.assertRaises(ValueError): r.write_report(self.path,{},storage_guard=no)
        self.assertEqual(self.path.read_bytes(),b'old')
    def test_stale_temp(self):
        p=self.path.with_name('report.json.tmp');p.write_bytes(b'stale')
        with self.assertRaises(ValueError): r.write_report(self.path,{},storage_guard=self.guard)
        self.assertEqual(p.read_bytes(),b'stale')
    def test_nan(self):
        with self.assertRaises(ValueError): r.write_report(self.path,{'x':float('nan')},storage_guard=self.guard)
        self.assertFalse(self.path.exists())
    def test_symlink(self):
        p=self.path.parent/'target';p.write_bytes(b'old');self.path.symlink_to(p)
        with self.assertRaises(ValueError): r.write_report(self.path,{},storage_guard=self.guard)
        self.assertEqual(p.read_bytes(),b'old')
    def test_no_overwrite(self):
        p=self.path.parent/'snapshot';r.write_atomic(p,b'one',storage_guard=self.guard)
        with self.assertRaises(ValueError): r.write_atomic(p,b'two',storage_guard=self.guard)
        self.assertEqual(p.read_bytes(),b'one')
    def test_fsync_failure(self):
        self.path.write_bytes(b'old')
        with patch.object(r.os,'fsync',side_effect=OSError('io')):
            with self.assertRaises(OSError): r.write_report(self.path,{},storage_guard=self.guard)
        self.assertEqual(self.path.read_bytes(),b'old')
        self.assertFalse(self.path.with_name('report.json.tmp').exists())
    def test_projection(self):
        src='def worker():\n'+r.HOLD+'    def persist():\n'+r.PERSIST
        new=r.project_held_worker(src)
        self.assertIn(r.HOLD,new); self.assertIn(r.REPLACEMENT,new)
        with self.assertRaises(ValueError): r.project_held_worker(new)
        ns={};exec(new,ns)
        with self.assertRaisesRegex(RuntimeError,'HELD'):ns['worker']()
    def test_snapshot_authority(self):
        h='a'*64; m=r.research_policy_manifest(epoch=3,report_sha256=h,host_sha256=h,learning_sha256=h,policy_sha256=h)
        self.assertEqual(m['committed_chunks'],12); self.assertFalse(m['resume_authorized']);self.assertFalse(m['promotion_authorized'])
        with self.assertRaises(ValueError):r.research_policy_manifest(epoch=2,report_sha256=h,host_sha256=h,learning_sha256=h,policy_sha256=h)
    def test_overflow(self):
        rows=[]
        with self.assertRaises(RuntimeWarning):
            with r.overflow_trace_guard(rows.append):warnings.warn('overflow encountered in cast',RuntimeWarning)
        self.assertEqual(rows[0]['status'],'STOP_OVERFLOW_CAST');self.assertIn('warnings.warn',rows[0]['traceback'])
    @unittest.skipUnless(os.getenv('R4_L1_ZIP'),'actual fixture not configured')
    def test_actual_report(self):
        with zipfile.ZipFile(os.environ['R4_L1_ZIP']) as z:
            old=z.read(next(x for x in z.namelist() if x.endswith('/report.json')))
        self.assertEqual(r.digest(old),'226682347735e314e181188604f51219d51ea705547d19aa53ce51911a00a819')
        self.path.write_bytes(old);report=json.loads(old)
        r.write_report(self.path,report,storage_guard=self.guard)
        self.assertEqual(json.loads(self.path.read_bytes()),report)
        self.assertLess(self.path.stat().st_size,len(old)//4)
        self.assertTrue(r.capacity_projection(report,100000,additional_receipt_bound=2*r.MIB,writes_remaining=4)['fits_other_cap'])
if __name__=='__main__':unittest.main()
