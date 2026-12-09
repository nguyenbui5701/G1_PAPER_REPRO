import hashlib
import tempfile
import unittest
from pathlib import Path
from .source_inventory import file_witness


class InventoryTest(unittest.TestCase):
    def test_file_hashes_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.py'; p.write_bytes(b'abc')
            blob=hashlib.sha1(b'blob 3\0abc').hexdigest()
            sha=hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(file_witness(p,blob)['status'],'MATCH')
            self.assertEqual(file_witness(p,sha)['status'],'MATCH')
            self.assertEqual(file_witness(p,'0'*40)['status'],'MISMATCH')
            self.assertEqual(file_witness(p,None)['status'],'UNPINNED')
            self.assertEqual(file_witness(p/'missing',None)['status'],'MISSING_OR_UNREADABLE')
