import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
try:
    from . import r6b13r1_duplicate as d
except ImportError:
    import r6b13r1_duplicate as d


class TestExactDuplicate(unittest.TestCase):
    def test_signed_zero_and_ulp(self):
        a = np.array([0., 1.], np.float32)
        b = np.array([-0., np.nextafter(np.float32(1), np.float32(2))], np.float32)
        w = d.array_witness(a, b)
        self.assertFalse(w['exact'])
        self.assertEqual(w['different_elements'], 2)
        self.assertTrue(d.array_witness(a, a.copy())['exact'])
        self.assertFalse(d.array_witness(a, a.astype(np.float64))['exact'])

    def test_all_groups_and_exclusive_receipt(self):
        util = SimpleNamespace(tree_flatten_with_path=lambda t: (list(t.items()), tuple(t)), keystr=str)
        j = SimpleNamespace(tree_util=util)
        digest = lambda j, t: hashlib.sha256(b''.join(v.tobytes() for v in t.values())).hexdigest()
        gather = lambda j, t, ix, n: {k:v[ix] for k,v in t.items()}
        a = np.array([[1.]], np.float32)
        b = np.array([[2.]], np.float32)
        event = dict(post={'qpos':a}, row={'safe':a}, action=a,
                     side={'frames':a, 'delta':a, 'carry':a})
        args = (j, gather, digest, event)
        ok = d.audit_duplicate(*args, {'qpos':a}, event['row'], event['side'], {'action':a}, 1, ('carry',))
        self.assertTrue(ok['exact'])
        bad = d.audit_duplicate(*args, {'qpos':b}, {'safe':b}, {'frames':a,'delta':a,'carry':b}, {'action':b}, 1, ('carry',))
        self.assertFalse(bad['exact'])
        self.assertEqual({x['group'] for x in bad['lanes'][0]['details']}, {'state','row','action','side'})
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'failure.json'
            self.assertEqual(d.write_failure(p, bad), hashlib.sha256(p.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError): d.write_failure(p, bad)
            with self.assertRaises(ValueError): d.write_failure(Path(t)/'pass.json', ok)

    def test_structure_mismatch(self):
        util = SimpleNamespace(tree_flatten_with_path=lambda t: (list(t.items()), tuple(t)), keystr=str)
        j = SimpleNamespace(tree_util=util)
        a = np.array([[1.]], np.float32)
        event = dict(post={'x':a}, row={}, action=a, side={'frames':a,'delta':a})
        out = d.audit_duplicate(j, lambda j,t,ix,n:t, lambda j,t:'same', event, {'y':a}, {}, event['side'], {'action':a}, 1, ())
        self.assertFalse(out['exact'])
        self.assertFalse(out['lanes'][0]['paths_exact'])

if __name__ == '__main__': unittest.main()
