import unittest
from . import r5g2_admission as a


class R5G2AdmissionTests(unittest.TestCase):
    def test_invalid_evidence_set(self):
        with self.assertRaisesRegex(RuntimeError, 'EVIDENCE_SET'):
            a.review_bytes({})

    def test_mutation_rejected_before_native_import(self):
        for b in (b'x', b''):
            with self.assertRaisesRegex(RuntimeError, 'PIN'):
                a.review_bytes(dict.fromkeys(a.PINS, b))
