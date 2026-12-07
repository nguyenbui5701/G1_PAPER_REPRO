import tempfile
import unittest
from pathlib import Path
import numpy as np
import scphc_r4b5_journal as j

class TestTransport(unittest.TestCase):
    def rows(self):
        x=np.zeros(3,dtype=j.ROW); x['age']=np.arange(3); return x
    def test_budget(self):
        self.assertEqual(j.ROW.itemsize,5116)
        self.assertLessEqual(240000*j.ROW.itemsize,j.ARCHIVE_CAP)
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            x=self.rows();r=j.write_group(d,0,x,447)
            self.assertEqual(j.read_group(d,r,0,447).tobytes(),x.tobytes())
            with self.assertRaises(FileExistsError):j.write_group(d,0,x,447)
    def test_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            x=self.rows();r=j.write_group(d,0,x,447);p=Path(d)/r['name']
            raw=bytearray(p.read_bytes());raw[-1]^=1;p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'DIGEST'):j.read_group(d,r,0,447)
    def test_bad_row(self):
        for name,value,err in [('age',4,'CLOCK'),('flags',2,'FLAGS'),('risk',np.nan,'FINITE')]:
            x=self.rows();x[name][1]=value
            with self.assertRaisesRegex(ValueError,err):j.validate_rows(x,447)
    def test_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            x=self.rows();r=j.write_group(d,0,x,447);p=Path(d)/r['name'];q=p.with_suffix('.other');p.rename(q);p.symlink_to(q)
            with self.assertRaises(OSError):j.read_group(d,r,0,447)
    def test_cap(self):
        with self.assertRaisesRegex(ValueError,'SCHEMA'):j.validate_rows(self.rows(),2)

if __name__=='__main__':unittest.main()
