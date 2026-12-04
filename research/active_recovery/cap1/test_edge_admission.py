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
        for bad in (old,new+b'x',new.replace(b'"native_steps":24',b'"native_steps":25'),
                    new.replace(b'"training_authorized":false',b'"training_authorized":true')):
            with self.assertRaisesRegex(RuntimeError,'ROOT_DELTA'):a.validate_marker(old,bad,'a'*40,'b'*64')
        with self.assertRaisesRegex(RuntimeError,'OLD_MARKER'):
            a.validate_marker(old+b'OTHER_GO: {}\n',new,'a'*40,'b'*64')
    def test_no_context(self):
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):a.require_context(None)

if __name__=='__main__':unittest.main()
