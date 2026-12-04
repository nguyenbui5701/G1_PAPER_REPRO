import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from . import storage as s

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)/'run';self.spec=dict(s.LEGACY)
        self.free=self.spec['disk_reserve']+self.spec['output_cap']+s.CAP
    def file(self,n,size):
        with (self.out/n).open('xb') as f:f.truncate(size)
    def check(self,**kw):return s.check(self.out,self.spec,free=self.free,**kw)
    def test_initial(self):
        self.check(initial=True)
        with self.assertRaisesRegex(RuntimeError,'DISK_INITIAL'):s.check(self.out,self.spec,initial=True,free=self.free-1)
    def test_additive(self):
        self.out.mkdir()
        for j in range(1,8):self.file(f'cap1_experience_{j:02d}.npz',22*s.MIB)
        self.file('report.json',s.MIB)
        self.assertEqual(self.check(),dict(cap1=154*s.MIB,legacy=17*s.MIB))
        self.file('cap1_experience_08.npz',7*s.MIB)
        with self.assertRaisesRegex(RuntimeError,'CAP1_STORAGE_CAP'):self.check()
    def test_legacy_cap(self):
        self.out.mkdir();self.file('report.json',113*s.MIB)
        with self.assertRaisesRegex(RuntimeError,'CAP1_STORAGE_CAP'):self.check()
    def test_each_file(self):
        self.out.mkdir();self.file('cap1_sidecar_01.npz',512*1024+1)
        with self.assertRaisesRegex(RuntimeError,'CAP1_FILE'):self.check()
    def test_names(self):
        self.out.mkdir();self.file('cap1_experience_09.npz',1)
        with self.assertRaisesRegex(RuntimeError,'CAP1_NAME'):self.check()
    def test_symlink(self):
        self.out.mkdir();(self.out/'cap1_chunk_01.json').symlink_to('/tmp')
        with self.assertRaisesRegex(RuntimeError,'SYMLINK'):self.check()
    def test_legacy_spec_pin(self):
        self.out.mkdir();self.spec['other_cap']+=1
        with self.assertRaisesRegex(RuntimeError,'LEGACY_PIN'):self.check()
    def test_reserve(self):
        self.out.mkdir();self.free=self.spec['disk_reserve']+self.spec['external_log_reserve']+s.CAP-1
        with self.assertRaisesRegex(RuntimeError,'DISK_RESERVE'):self.check()

    def test_bind(self):
        def old_storage(*a,**kw):raise AssertionError('legacy only')
        scope=dict(h4x_storage=old_storage)
        exec('def write(path,value,exclusive=False):\n    h4x_storage(path.parent)\n',scope)
        original=scope['write'];ns=dict(h4x_write_json=original,H4X_SPEC=self.spec)
        s.bind(ns);self.out.mkdir()
        ns['h4x_write_json'](self.out/'report.json',{})
        self.assertIs(ns['h4x_write_json'].__code__,original.__code__)
        self.assertIs(scope['h4x_storage'],old_storage)
        with self.assertRaises(AssertionError):original(self.out/'report.json',{})

    def test_r5f_extended_envelope(self):
        free=self.spec['disk_reserve']+self.spec['output_cap']+s.EXTENDED_CAP
        self.assertEqual(s.EXTENDED_CAP,336*s.MIB)
        self.assertEqual(s.EXTENDED_LIMITS['experience'],48*s.MIB)
        self.assertEqual(s.EXTENDED_PAYLOAD,320*s.MIB)
        s.check(self.out,self.spec,initial=True,free=free,extended=True)
        with self.assertRaisesRegex(RuntimeError,'DISK_INITIAL'):
            s.check(self.out,self.spec,initial=True,free=free-1,extended=True)
        self.out.mkdir()
        for j in range(1,8):self.file(f'cap1_experience_{j:02d}.npz',48*s.MIB)
        self.assertEqual(s.check(self.out,self.spec,free=free,extended=True)['cap1'],336*s.MIB)
        self.file('cap1_chunk_01.json',1)
        with self.assertRaisesRegex(RuntimeError,'CAP1_STORAGE_CAP'):
            s.check(self.out,self.spec,free=free,extended=True)
        with self.assertRaisesRegex(RuntimeError,'CAP1_FILE'):
            s.check(self.out,self.spec,free=free)
        with self.assertRaisesRegex(RuntimeError,'EXTENDED_MODE'):
            s.check(self.out,self.spec,free=free,extended=1)

if __name__=='__main__':unittest.main()
