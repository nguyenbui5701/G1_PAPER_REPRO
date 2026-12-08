import unittest
import numpy as np
try:
    from . import scphc_r4q_r3_qualification as q
except ImportError:
    import scphc_r4q_r3_qualification as q

class TestQualification(unittest.TestCase):
    def fixture(self):
        x={k:np.zeros((2,32)+q.NATIVE.get(k,(20,) if k=='iarl_post_sample' else ()),np.int32 if k in q.INTS else np.float32) for k in q.FIELDS}
        x['ext_pre_profile'][:]=2;x['ext_pre_motion'][:]=5;x['r4_variant'][1]=12
        x['ptr_pre_native_1'][0]=.35;x['ptr_pre_native_1'][1]=.175
        x['ptr_coherent'][:]=1;x['iarl_post_valid'][:]=1;x['iarl_safe'][:]=1
        x['ext_pre_age'][:]=np.arange(32)+190;x['iarl_post_sample'][...,:2]=.1
        x['iarl_track_l'][:]=1;x['iarl_track_a'][:]=.75
        return x
    def test_complete_selection(self):
        x=self.fixture();raw=q.compact_rows(np,x,1,lanes=2);self.assertEqual(q.read_rows(np,raw,1,lanes=2),64)
        raw['lane'][0]=1
        with self.assertRaisesRegex(ValueError,'RAW_SELECTION'):q.read_rows(np,raw,1,lanes=2)
    def test_no_identity_alias(self):
        x=self.fixture();x['r4_variant'][1,0]=13
        with self.assertRaisesRegex(ValueError,'IDENTITY'):q.compact_rows(np,x,1,lanes=2)
        x=self.fixture();x['ptr_pre_native_1'][1,0]=.35;raw=q.compact_rows(np,x,1,lanes=2)
        with self.assertRaisesRegex(ValueError,'RAW_COMMAND'):q.read_rows(np,raw,1,lanes=2)
    def test_b8_is_not_mastery(self):
        x=self.fixture();x['ext_pre_age'][:]=np.arange(32)+291;x['ext_post_count'][:]=2;x['ext_post_last'][:]=200;x['sc3_post_outcome'][:,9]=1
        x['q4_velocity'][...,1]=.2;x['q4_request'][1,:,0]=.4
        raw=q.compact_rows(np,x,1,lanes=2);r=q.b8_report(np,[raw],np.tile([-.2618,.2618],(29,1)),np.ones(29,bool),load=.05,track_l=.85214376,track_a=.52325726,pending=0)
        self.assertEqual(r['cells']['(2, 5, 12, 0)']['tail_directional_progress'],1)
        self.assertEqual(r['cells']['(2, 5, 12, 0)']['request_excess'],32)
        self.assertEqual(r['cells']['(2, 5, 12, 0)']['stored_ctrl_excess'],0)
        self.assertEqual(r['relative_R'],'BLOCKED');self.assertIsNone(r['mastery'])
    def test_b8_native_unsafe(self):
        x=self.fixture();x['ext_pre_age'][:]=np.arange(32)+291;x['ext_post_count'][:]=2;x['ext_post_last'][:]=200
        x['iarl_safe'][1]=0;x['sc3_post_outcome'][0,9]=1;x['sc3_post_outcome'][1,9]=2
        raw=q.compact_rows(np,x,1,lanes=2)
        report=q.b8_report(np,[raw],np.tile([-.2618,.2618],(29,1)),np.ones(29,bool),load=.05,track_l=.85214376,track_a=.52325726,pending=0)
        g=report['cells']['(2, 5, 12, 0)']
        self.assertEqual(g['tail_complete'],1);self.assertEqual(g['tail_strict'],0);self.assertEqual(g['tail_P_clear'],0)
        self.assertGreater(g['native_unsafe_without_four_flags'],0);self.assertIsNone(report['mastery'])
    def test_runtime_clock_abi(self):
        from types import SimpleNamespace
        f,i=np.float32,np.int32
        s=SimpleNamespace(info={'steps':np.zeros((1,4),f),'step':np.zeros((1,4),i)},done=np.zeros((1,4),f))
        self.assertEqual(q.runtime_clock_abi(np,s,lanes=4,initial=True)['outer'],'float32')
        s.info['steps'][0,0]=1
        with self.assertRaisesRegex(ValueError,'CLOCK_INITIAL'):q.runtime_clock_abi(np,s,lanes=4,initial=True)
        q.runtime_clock_abi(np,s,lanes=4)
        s.info['steps'][0,0]=.5
        with self.assertRaisesRegex(ValueError,'CLOCK_VALUES'):q.runtime_clock_abi(np,s,lanes=4)
        s.info['steps']=np.zeros((1,4),f);s.info['step']=np.zeros((1,4),f)
        with self.assertRaisesRegex(ValueError,'CLOCK_VALUES'):q.runtime_clock_abi(np,s,lanes=4)

    def test_projection(self):
        base='''def train():
  raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')
  gradient_update_fn = gradients.gradient_update_fn(fn)
  def training_step(carry,unused):
    r12_bad=jnp.broadcast_to(r4_collect_bad,data.discount.shape)
    return gradient_update_fn(data)
  if (num_training_steps_per_epoch != 19 or num_evals != 7):raise RuntimeError('budget')
  h4x_audit_fn('initial', training_state=training_state)
  if not eval_env:
    evaluator.run_evaluation()
'''
        def patch(s,edits):
            old=s
            for a,b in edits:
                self.assertEqual(s.count(a),1);self.assertNotIn(b,s);s=s.replace(a,b,1)
            back=s
            for a,b in reversed(edits):back=back.replace(b,a,1)
            self.assertEqual(back,old);compile(s,'<fixture>','exec');return s
        s=q.project_qualification(base,patch);self.assertNotIn('gradient_update_fn(',s);self.assertNotIn('evaluator.run_evaluation(',s)
        self.assertIn('q4_index*262144',s);self.assertIn('SCPHC_R4_QUALIFICATION_EXECUTION_HELD',s)
        self.assertEqual(q.CAP,4980736)
        self.assertIn('prepared_env_state,r4_state=r4_prepare_fn',s)
        self.assertIn('carry=(carry[0],prepared_env_state,carry[2],r4_state)',s)
        def shadow_environment(s,edits):
            return patch(s,edits).replace('prepared_env_state','env')
        with self.assertRaisesRegex(ValueError,'ENV_BINDING'):
            q.project_qualification(base,shadow_environment)
        # Equivalent formatting must pass across Python AST unparser versions.
        def parenthesized(s,edits):
            return patch(s,edits).replace('prepared_env_state,r4_state=r4_prepare_fn',
                                          '(prepared_env_state, r4_state) = r4_prepare_fn')
        self.assertIn('(prepared_env_state, r4_state)',q.project_qualification(base,parenthesized))
        # Verify the guard rejects semantic changes, not formatting.
        for original,replacement,label in (
            ('r4_prepare_fn(carry[1],1,chunk)','r4_prepare_fn(carry[0],1,chunk)','PREPARED_STATE_BINDING'),
            ('r4_prepare_fn(carry[1],1,chunk)','r4_prepare_fn(carry[1],2,chunk)','PREPARED_STATE_BINDING'),
            ('r4_prepare_fn(carry[1],1,chunk)','r4_prepare_fn(carry[1],1,n)','PREPARED_STATE_BINDING'),
            ('carry=(carry[0],prepared_env_state,carry[2],r4_state)','carry=(carry[0],carry[1],carry[2],r4_state)','PREPARED_STATE_BINDING'),
            ('carry=(carry[0],prepared_env_state,carry[2],r4_state)','carry=(carry[0],prepared_env_state,carry[0],r4_state)','PREPARED_STATE_BINDING'),
            ('for chunk,n in enumerate','for n,chunk in enumerate','ENV_BINDING'),
        ):
            with self.subTest(replacement=replacement):
                def mutated(s,edits):
                    z=patch(s,edits);self.assertEqual(z.count(original),1)
                    return z.replace(original,replacement,1)
                with self.assertRaisesRegex(ValueError,label):
                    q.project_qualification(base,mutated)
    def test_file_sha(self):
        import tempfile
        from pathlib import Path
        x={k:np.zeros((8192,32)+q.NATIVE.get(k,(20,) if k=='iarl_post_sample' else ()),np.int32 if k in q.INTS else np.float32) for k in q.FIELDS}
        raw=q.compact_rows(np,x,1)
        with tempfile.TemporaryDirectory() as d:
            r=q.save_rows(np,d,1,raw,0);self.assertEqual(len(list(q.replay_rows(np,d,[r]))),1)
            p=Path(d)/r['file'];data=bytearray(p.read_bytes());data[-1]^=1;p.write_bytes(data)
            with self.assertRaisesRegex(ValueError,'FILE_SHA'):list(q.replay_rows(np,d,[r]))

class TestFrozenAudit(unittest.TestCase):
    def test_fingerprint(self):
        from types import SimpleNamespace as NS
        j=NS(device_get=lambda x:x,tree_util=NS(tree_flatten_with_path=lambda x:([((i,),a) for i,a in enumerate(x)],None)))
        tree=[np.array([1,2],np.float32),np.array(5440,np.int32)]
        a=q.frozen_fingerprint(j,np,tree)
        self.assertEqual(a,q.frozen_fingerprint(j,np,[x.copy() for x in tree]))
        tree[1]=np.array(5441,np.int32);self.assertNotEqual(a,q.frozen_fingerprint(j,np,tree))
        with self.assertRaisesRegex(ValueError,'FROZEN_NONFINITE'):q.frozen_fingerprint(j,np,[np.array([np.nan])])
    def test_reset_and_model_inventory(self):
        from types import SimpleNamespace as NS
        j=NS(device_get=lambda x:x);ranges=np.zeros((29,2),np.float32);limited=np.ones(29,bool)
        model=NS(actuator_ctrlrange=np.broadcast_to(ranges,(8192,29,2)),actuator_ctrllimited=limited)
        x,y=q.model_ranges(np,j,model);np.testing.assert_array_equal(x,ranges);np.testing.assert_array_equal(y,limited)
        model.actuator_ctrlrange=model.actuator_ctrlrange.copy();model.actuator_ctrlrange[1,0,1]=.1
        with self.assertRaisesRegex(ValueError,'MODEL_RANGE_NONUNIFORM'):q.model_ranges(np,j,model)
        self.assertEqual(q.contract()['initial_reset_lanes'],16384)


class TestRuntimeClosure(unittest.TestCase):
    def test_root_exact_only(self):
        import hashlib
        prior=b'Rules\nH4IARL_V1_SCPHC_R4Q_R2_GO: {}\n';closed=b'Rules\n'
        draft={'prior_root_sha256':hashlib.sha256(prior).hexdigest(),'id':'H4-IARL-V1-SCPHC-R4Q-R3'}
        opened=closed+(q.Q4_MARKER+': ').encode()+q.canonical(draft)+b'\n'
        self.assertTrue(q.root_transition(prior,closed,opened,draft))
        with self.assertRaisesRegex(ValueError,'ROOT_CLOSURE'):q.root_transition(prior,closed+b'changed\n',opened,draft)
        with self.assertRaisesRegex(ValueError,'ROOT_OPEN'):q.root_transition(prior,closed,opened+b'changed\n',draft)
        with self.assertRaisesRegex(RuntimeError,'HELD'):q.authorization_held(None)
    def test_worker_projection(self):
        base='''def ptr_clear_lat_worker(a,auth,root,out):
    """fixture"""
    raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')
    ptr_clear_lat_validate_inputs(root,auth)
    h4x_write_json(out/'worker.started.json',{'authorization':auth,'pid':os.getpid()},exclusive=True)
    ev=api['locomotion'].load(api['env_name'],config=source_cfg)
    modname='m463_iarl_v1_hard30m_generated'
    budget=PTRClearBudget()
    save_full()
'''
        def patch(s,edits):
            old=s
            for a,b in edits:
                self.assertEqual(s.count(a),1);self.assertNotIn(b,s);s=s.replace(a,b,1)
            back=s
            for a,b in reversed(edits):back=back.replace(b,a,1)
            self.assertEqual(back,old);compile(s,'<fixture>','exec');return s
        s=q.project_runtime_worker(base,patch);self.assertNotIn('save_full()',s);self.assertNotIn("locomotion'].load",s)
        self.assertIn('eval_env=None',s);self.assertIn('q4_bind_runtime',s)
        ns={};exec(s,ns)
        with self.assertRaisesRegex(RuntimeError,'R4Q_WORKER_EXECUTION_HELD'):ns['q4_worker'](None,None,None,None)
    def test_next_key_not_producer(self):
        from types import SimpleNamespace as NS
        j=NS(random=NS(split=lambda k,n:np.array([[1,2],[3,4],[5,6]],np.uint32)))
        np.testing.assert_array_equal(q.next_unroll_key(j,np.array([[0,1]],np.uint32)),[[5,6]])
        with self.assertRaisesRegex(ValueError,'KEY_SHAPE'):q.next_unroll_key(j,np.array([0,1],np.uint32))
    def test_receipt_digest(self):
        row={'index':1,'previous_sha256':None,'bytes':32};row['record_sha256']=q.record_digest(row)
        self.assertEqual(row['record_sha256'],q.record_digest(row))
        row['bytes']=33;self.assertNotEqual(row['record_sha256'],q.record_digest(row))
    def test_attempt_before_dispatch(self):
        import inspect
        s=inspect.getsource(q.project_qualification)
        self.assertLess(s.index("h4x_audit_fn('q4_before'"),s.index('carry,evidence=q4_step'))


class TestRuntimeNamespaceABI(unittest.TestCase):
    def fixture(self):
        from types import ModuleType
        pkg=ModuleType('r4q_abi_fixture');pkg.__path__=[]
        v=ModuleType(pkg.__name__+'.scphc_r4_variant')
        rb=ModuleType(pkg.__name__+'.scphc_r3_binding')
        el=ModuleType(pkg.__name__+'.hard30_e2_ledger')
        trainer=ModuleType('m463_push_ppo_train');trainer.ssrpc_static_no_native=lambda:True
        inherited={'r4_constructor_context':object(),'r4_native_type_factory':object()}
        v.held_mixed_worker_namespace=lambda root,js:(inherited,{'ptr_clear_lat_worker':'fixture'})
        class Context:
            def __init__(self,root,out,authorize,reservation,type_factory,legacy_chunk):
                self.root,self.out,self.type_factory=root,out,type_factory
                self.environment=self.config=self.callbacks=None
            def prepare(self,*args):raise AssertionError('unexpected prepare')
            def make_environment(self,*args):raise AssertionError('unexpected constructor')
        v.HeldR4ConstructorContext=Context
        v.held_approved_native_type=lambda **kw:None
        v.bind_approved_metric_reducer=lambda root:None
        v.host_gpu_check=lambda gpu:None
        rb.patch=lambda *args:None
        el.held_worker_sources=lambda root:{'ptr_clear_lat_worker':'fixture'}
        modules={m.__name__:m for m in (pkg,v,rb,el,trainer)}
        return modules,v,inherited
    def test_tuple_namespace_and_context(self):
        from unittest.mock import patch
        from pathlib import Path
        import sys
        modules,v,inherited=self.fixture()
        old=inherited['r4_constructor_context']
        code="def q4_worker(a,auth,root,out):\n    raise RuntimeError('R4Q_WORKER_EXECUTION_HELD')\n"
        with patch.dict(sys.modules,modules),patch.object(q,'__package__','r4q_abi_fixture'),patch.object(q,'project_runtime_worker',return_value=code):
            ns,source=q.held_runtime_namespace(Path.cwd(),'joystick')
        self.assertIs(ns,inherited);self.assertEqual(source,code)
        self.assertIs(ns['q4_worker'].__globals__,ns)
        ctx=ns['r4_constructor_context'];self.assertIsNot(ctx,old)
        self.assertIs(ns['ptr_clear_lat_make_environment'].__self__,ctx)
        self.assertIs(ns['ptr_clear_lat_prepare_environment'].__self__,ctx)
        self.assertIs(ns['r4_native_type_factory'],ctx.type_factory)
        self.assertIs(ns['ptr_clear_lat_project_state'],q.strip_state_sidecars)
        with self.assertRaisesRegex(RuntimeError,'R4Q_FORBIDDEN_CALLBACK'):ns['ptr_clear_lat_bind_callbacks']()
        with self.assertRaisesRegex(RuntimeError,'R4Q_WORKER_EXECUTION_HELD'):ns['q4_worker'](None,None,None,None)
    def test_reject_malformed_parent_abi(self):
        from unittest.mock import patch
        import sys
        modules,v,inherited=self.fixture()
        v.held_mixed_worker_namespace=lambda root,js:(inherited,[])
        with patch.dict(sys.modules,modules),patch.object(q,'__package__','r4q_abi_fixture'):
            with self.assertRaisesRegex(ValueError,'MIXED_NAMESPACE_ABI'):q.held_runtime_namespace('.', 'joystick')
        self.assertNotIn('q4_worker',inherited)

if __name__=='__main__':unittest.main()
