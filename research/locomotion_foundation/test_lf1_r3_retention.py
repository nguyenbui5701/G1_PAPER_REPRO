import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from .lf1_r3_archive import P,sha
from .lf1_r3_retention import remove_verified_leaf

class RetentionTest(unittest.TestCase):
    def fixture(self,root,raw):
        name=P+'start.leaf';p=root/'start.leaf';p.write_bytes(raw)
        a=SimpleNamespace(verified=True,check=Mock(),local=lambda n:p,
            z=SimpleNamespace(getinfo=lambda n:SimpleNamespace(file_size=len(raw))),pins={name:sha(raw)})
        return a,name,p
    def test_exact_duplicate_remove(self):
        with tempfile.TemporaryDirectory() as d:
            a,n,p=self.fixture(Path(d),b'archive duplicate')
            self.assertEqual(remove_verified_leaf(a,n),17)
            self.assertFalse(p.exists())
    def test_mutation_refuses_remove(self):
        with tempfile.TemporaryDirectory() as d:
            a,n,p=self.fixture(Path(d),b'original')
            p.write_bytes(b'mutation')
            with self.assertRaises(ValueError):remove_verified_leaf(a,n)
            self.assertEqual(p.read_bytes(),b'mutation')
    def test_scope_and_verification_required(self):
        with tempfile.TemporaryDirectory() as d:
            a,n,p=self.fixture(Path(d),b'original')
            with self.assertRaises(ValueError):remove_verified_leaf(a,'slot/stop.json')
            a.verified=False
            with self.assertRaises(ValueError):remove_verified_leaf(a,n)
            self.assertTrue(p.exists())
