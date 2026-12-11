"""Host-only exact LF1 scope regression; no GPU/SGD."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import lf1_seed_scope as s


class LF1SeedScopeTest(unittest.TestCase):
    def test_lf1_scope_exact_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,(size,_) in s.POST_LF0.items():
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(b'x'*size)
            historical='old.json'
            unknown=s.SLOT+'unreviewed.json'
            expected={historical:{}}
            pins={name:(size,hashlib.sha256(b'x'*size).hexdigest())
                  for name,(size,_) in s.POST_LF0.items()}
            with patch.object(s,'POST_LF0',pins),patch.object(s.nq,'seed_scope_paths',
                    return_value=[*pins,historical,unknown]):
                paths,report=s.classify_scope(root,expected)
                self.assertEqual(paths,sorted([historical,unknown]))
                self.assertEqual(report['unknown'],[unknown])
                self.assertEqual(len(report['reviewed_post_lf0']),12)
                with self.assertRaisesRegex(ValueError,'historical seed scope drift'):
                    s.nq.verify_seed_scope(paths,expected,set())
                p=root/next(iter(pins))
                p.write_bytes(b'y'*p.stat().st_size)
                with self.assertRaisesRegex(ValueError,'post-LF0 evidence drift'):
                    s.classify_scope(root,expected)

    def test_lf1_scope_collision_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(s.nq,'seed_scope_paths',return_value=['old.json']):
                with self.assertRaisesRegex(ValueError,'disjointness'):
                    s.classify_scope(Path(d),{next(iter(s.POST_LF0)):{}})
                paths,report=s.classify_scope(Path(d),{'old.json':{}})
                self.assertEqual(paths,['old.json'])
                self.assertEqual(len(report['missing_post_lf0']),12)

    def test_lf1_scope_private_r15_binding(self):
        original=s.nq.seed_scope_paths
        verifier=s._r15_function(s.nq.verify_seeds,seed_scope_paths=lambda p:[])
        self.assertIs(verifier.__code__,s.nq.verify_seeds.__code__)
        self.assertIsNot(verifier.__globals__,s.nq.verify_seeds.__globals__)
        self.assertIs(s.nq.seed_scope_paths,original)
        self.assertEqual(len(s.POST_LF0),12)
