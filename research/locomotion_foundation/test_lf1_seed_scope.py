"""Host-only exact LF1 scope regression; no GPU/SGD."""
import hashlib
import io
from contextlib import redirect_stdout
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

    def test_retired_rollout_exact_metadata_and_unknown_rejection(self):
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            root=Path(d)
            pins={name:(size,hashlib.sha256(b'x'*size).hexdigest())
                  for name,(size,_) in s.RETIRED_ROLLOUT.items()}
            for name,(size,_) in pins.items():
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(b'x'*size)
            unknown=s.ROLLOUT_STOP_SLOT+'unreviewed.json'
            with patch.object(s,'RETIRED_ROLLOUT',pins),patch.object(s.nq,'seed_scope_paths',
                    return_value=[*pins,'old.json',unknown]):
                paths,report=s.classify_scope(root,{'old.json':{}})
                self.assertEqual(paths,sorted(['old.json',unknown]))
                self.assertEqual(report['reviewed_retired_rollout'],sorted(pins))
                self.assertFalse(report['missing_retired_rollout'])
                with self.assertRaisesRegex(ValueError,'historical seed scope drift'):
                    s.nq.verify_seed_scope(paths,{'old.json':{}},set())
                with self.assertRaisesRegex(ValueError,'current metadata disjointness'):
                    s.classify_scope(root,{},extra={next(iter(pins)):b'{}'})
                p=root/next(iter(pins));p.write_bytes(b'y'*p.stat().st_size)
                with self.assertRaisesRegex(ValueError,'retired rollout evidence drift'):
                    s.classify_scope(root,{})
