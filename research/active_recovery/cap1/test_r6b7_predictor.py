"""Host-only regression for R6B7 held data path; no fit/native/SGD."""
import unittest
from unittest.mock import patch
import numpy as np
from . import r6b7_predictor as q


class R6B7Test(unittest.TestCase):
    def test_train_slice_and_hold(self):
        n = 3105
        raw = np.zeros((n, 235), np.float32)
        z = np.zeros((n, 64), np.float32)
        target = np.zeros((n, 67), np.float32)
        split = np.asarray(['train']*1562+['validation']*779+['test']*764)
        z[1562:] = 99
        raw[1562:, 103:132] = 99
        a, b, c = q.train_inputs(raw, split, z, target)
        self.assertEqual((a.shape, b.shape, c.shape), ((1562, 64), (1562, 29), (1562, 67)))
        self.assertFalse(a.any() or b.any() or c.any())
        with self.assertRaises(ValueError):
            q.train_inputs(raw, np.asarray(['train']*n), z, target)
        with self.assertRaises(RuntimeError):
            q.runtime()

    def test_admission_denial(self):
        n = 3105
        raw = np.zeros((n, 235), np.float32)
        meta = np.zeros((n, 12), np.int32)
        split = np.asarray(['train']*n)
        role = np.zeros(n, bool)
        scale = np.ones(67, np.float32)
        a = dict(report_sha256=q.REPORT_SHA, D01=False, fit_authorized=True,
                 production_release_ready=False)
        with patch.object(q.support, 'diagnostic_learning_inputs',
                          return_value=(raw, meta, split, role, scale, a)):
            with self.assertRaises(ValueError):
                q.prepare('unused')


if __name__ == '__main__':
    unittest.main()
