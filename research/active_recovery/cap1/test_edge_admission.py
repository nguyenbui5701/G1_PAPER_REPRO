import unittest
from . import edge_admission as a

class Tests(unittest.TestCase):
    def test_marker(self):
        old=b'# Rules\n'+a.OLD+b'{}\n'
        auth=a.expected_marker('a'*40,'b'*64)
        new=old.replace(a.OLD,a.CLOSED)+a.MARKER+a.canonical(auth)
        self.assertEqual(a.validate_marker(old,new,'a'*40,'b'*64),auth)
        self.assertEqual(auth['scope'],dict(constructor_calls=1,reset_lanes=1,native_steps=24,optimizer_updates=0))
        self.assertFalse(auth['training_authorized'])
        self.assertEqual(auth['id'],'H4-M42-CAP1-NATIVE-EDGE-R1')
        self.assertEqual(auth['output'],str(a.OUT))
        self.assertNotEqual(a.OUT,a.STOP_OUT)
        self.assertNotEqual(a.OLD,a.MARKER)
        for bad in (old,new+b'x',new.replace(b'"native_steps":24',b'"native_steps":25'),
                    new.replace(b'"training_authorized":false',b'"training_authorized":true')):
            with self.assertRaisesRegex(RuntimeError,'ROOT_DELTA'):a.validate_marker(old,bad,'a'*40,'b'*64)
        with self.assertRaisesRegex(RuntimeError,'OLD_MARKER'):
            a.validate_marker(old+b'OTHER_GO: {}\n',new,'a'*40,'b'*64)
    def test_invalid_pins(self):
        for source,launcher in (('a'*39,'b'*64),('a'*40,'b'*63)):
            with self.assertRaisesRegex(RuntimeError,'CAP1_EDGE_PIN'):
                a.expected_marker(source,launcher)
    def test_missing_consumed_stop(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError,'CAP1_EDGE_STOP_DIR'):
                a.read_consumed_stop(root)
    def test_no_context(self):
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):a.require_context(None)

if __name__=='__main__':unittest.main()
