import unittest
from unittest.mock import patch
from . import qualification as q


class Tests(unittest.TestCase):
    def setUp(self):
        self.delta={q.PREFIX+'modified.py':b'x=2\n',q.PREFIX+'added.py':b'y=3\n'}
        self.new={q.PREFIX+k:b'z=4\n' for k in q.NEW}
        self.new.update({k:b'#!/bin/bash\n' for k in q.EXTRA})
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

    def test_template_projection(self):
        raw=b"def train():\n  key = jax.random.PRNGKey(seed)\n  env_state = reset_fn(key_envs)\n  loss_fn = functools.partial(\n      f)\n  # Initialize model params and training state.\n  training_state = make_state()\n  if (\n      restore_checkpoint_path is not None\n  ):\n    raise RuntimeError('restore')\n"
        with patch.object(q,'TRAIN_BLOB',q.blob(raw)):
            out=q.template_source(raw)
            self.assertIn('env_state = jax.eval_shape(reset_fn,key_envs)',out)
            self.assertIn('env_steps=jnp.asarray(training_state.env_steps)',out)
            self.assertNotIn('restore_checkpoint_path',out)
            self.assertNotIn('loss_fn =',out)
        with self.assertRaisesRegex(RuntimeError,'TEMPLATE_TRAIN_PIN'):q.template_source(raw)
        bad=raw.replace(b'  env_state = reset_fn(key_envs)\n',b'  env_state = other()\n')
        with patch.object(q,'TRAIN_BLOB',q.blob(bad)):
            with self.assertRaisesRegex(RuntimeError,'TEMPLATE_RESET_ANCHOR'):q.template_source(bad)
    def test_reset_schema(self):
        from types import SimpleNamespace as S
        def fixture():return S(done=S(shape=(1,8192)),obs={'state':S(shape=(1,8192,103),dtype='float32'),'privileged_state':S(shape=(1,8192,201),dtype='float32')},info={})
        self.assertEqual(q.validate_reset_schema(fixture()),{'state':103,'privileged_state':201})
        s=fixture();s.info['cap1_lane']=None
        with self.assertRaisesRegex(RuntimeError,'TEMPLATE_PREMATURE_LANES'):q.validate_reset_schema(s)
        s=fixture();s.obs['state'].shape=(1,8192,104)
        with self.assertRaisesRegex(RuntimeError,'TEMPLATE_STATE_WIDTH'):q.validate_reset_schema(s)
        s=fixture();s.obs['state'].dtype='float64'
        with self.assertRaisesRegex(RuntimeError,'TEMPLATE_OBS'):q.validate_reset_schema(s)
    def test_template_context_hold(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        ctx=dict(qualification_role='CAP1_DISPOSABLE_LEARNING',training_authorized=False,template_attempted=False,args=object(),template=None,constructor_attempted=False,environment=None,env_type=None)
        with patch.dict(sys.modules,{q.__package__+'.production':SimpleNamespace(require_context=Mock(return_value=ctx))}):
            with self.assertRaisesRegex(RuntimeError,'TEMPLATE_CONTEXT'):q.qualify_native_template(None,object())
        self.assertFalse(ctx['template_attempted'])
    def test_learning_template_identity(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        ctx=dict(qualification_role='CAP1_DISPOSABLE_LEARNING',training_authorized=False,learning_qualification_attempted=False,template_attempted=True,template=object())
        with patch.dict(sys.modules,{q.__package__+'.production':SimpleNamespace(require_context=Mock(return_value=ctx))}):
            with self.assertRaisesRegex(RuntimeError,'LEARNING_TEMPLATE_IDENTITY'):q.qualify_learning(None,object())
        self.assertFalse(ctx['learning_qualification_attempted'])

    def test_pretraining_context_hold(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        args=object();ctx=dict(qualification_role='CAP1_DISPOSABLE_LEARNING',training_authorized=False,pretraining_attempted=True,args=args)
        with patch.dict(sys.modules,{q.__package__+'.production':SimpleNamespace(require_context=Mock(return_value=ctx))}):
            with self.assertRaisesRegex(RuntimeError,'PRETRAIN_CONTEXT'):q.qualify_pretraining(None,args)

if __name__=='__main__':unittest.main()
