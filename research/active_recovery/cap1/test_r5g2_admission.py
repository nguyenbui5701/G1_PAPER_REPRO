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


    def test_r3_evidence_set(self):
        with self.assertRaisesRegex(RuntimeError, 'R3_EVIDENCE_SET'):
            a.r3_check_pins({})

    def test_r3_pin_mutation(self):
        for value in (b'', b'corrupt'):
            with self.assertRaisesRegex(RuntimeError, 'R3_PIN'):
                a.r3_check_pins(dict.fromkeys(a.R3_PINS,value))

    def test_r3_missing_artifacts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, 'R3_FILE'):
                a.read_r3_evidence(root)
