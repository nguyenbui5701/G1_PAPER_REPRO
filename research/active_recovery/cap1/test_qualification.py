import unittest
from unittest.mock import patch
from . import qualification as q


class Tests(unittest.TestCase):
    def setUp(self):
        self.delta={q.PREFIX+'modified.py':b'x=2\n',q.PREFIX+'added.py':b'y=3\n'}
        self.new={q.PREFIX+k:b'z=4\n' for k in q.NEW}
        self.old={'old.py':q.sha(b'x=1\n'),q.PREFIX+'modified.py':q.sha(b'x=0\n')}
        self.files={'old.py':b'x=1\n',**self.delta,**self.new}
        self.tracked={k:q.blob(v) for k,v in self.files.items()}
        self.changed=set(self.delta)|set(self.new)|set(q.DOCS)|set(q.ARCHIVE)
        p=patch.object(q,'DELTA',{k[len(q.PREFIX):]:q.blob(v) for k,v in self.delta.items()});p.start();self.addCleanup(p.stop)
    def verify(self):return q.verify_sources(self.old,self.changed,self.files.__getitem__,self.tracked.__getitem__)
    def test_exact(self):self.assertEqual(self.verify(),{k:q.sha(v) for k,v in self.files.items()})
    def test_unknown_change(self):
        self.changed.add('train.py')
        with self.assertRaisesRegex(RuntimeError,'DELTA_INVENTORY'):self.verify()
    def test_missing_change(self):
        self.changed.remove(q.PREFIX+'added.py')
        with self.assertRaisesRegex(RuntimeError,'DELTA_INVENTORY'):self.verify()
    def test_old_mutation(self):
        self.files['old.py']=b'x=9\n'
        with self.assertRaisesRegex(RuntimeError,'OLD_PIN'):self.verify()
    def test_delta_mutation(self):
        self.files[q.PREFIX+'modified.py']=b'x=9\n'
        with self.assertRaisesRegex(RuntimeError,'DELTA_PIN'):self.verify()
    def test_untracked_mutation(self):
        self.files[q.PREFIX+q.NEW[0]]=b'z=9\n'
        with self.assertRaisesRegex(RuntimeError,'TRACKED_PIN'):self.verify()
    def test_compile(self):
        k=q.PREFIX+q.NEW[0];self.files[k]=b'def :\n';self.tracked[k]=q.blob(self.files[k])
        with self.assertRaises(SyntaxError):self.verify()

    def test_learning_context_hold(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        for ctx in ({},dict(qualification_role='CAP1_DISPOSABLE_LEARNING',training_authorized=True,learning_qualification_attempted=False),dict(qualification_role='CAP1_DISPOSABLE_LEARNING',training_authorized=False,learning_qualification_attempted=True)):
            mock=Mock(return_value=ctx)
            with patch.dict(sys.modules,{q.__package__+'.production':SimpleNamespace(require_context=mock)}):
                with self.assertRaisesRegex(RuntimeError,'QUAL_CONTEXT'):q.qualify_learning(None,None)
            mock.assert_called_once_with(None)

if __name__=='__main__':unittest.main()
