import sys
import unittest
try:
    from . import scphc_r4_private_graph as g
except ImportError:
    import scphc_r4_private_graph as g

class TestPrivateGraph(unittest.TestCase):
    def fixture(self):
        return {'a.py':'VALUE=15\ndef old_route(): return 14\n',
                'b.py':'from . import a as first\ndef late():\n    from . import a as second\n    return first is second, second.VALUE\ndef absolute():\n    from research.active_recovery.a import VALUE as v\n    return v\ndef fallback():\n    import a as third\n    return third.VALUE\n'}
    def bind(self):return g.bind_projected(self.fixture(),order=('a','b'),blocked={'a':{'old_route'}})
    def test_late_and_top_import(self):
        m,e=self.bind();self.assertEqual(m['b'].late(),(True,15));self.assertIs(m['b'].first,m['a']);self.assertEqual(len(e['b']['edges']),4)
    def test_absolute(self):self.assertEqual(self.bind()[0]['b'].absolute(),15)
    def test_fallback(self):self.assertEqual(self.bind()[0]['b'].fallback(),15)
    def test_no_global_mutation(self):
        before={k:v for k,v in sys.modules.items() if k.startswith(g.PACKAGE)};m,_=self.bind();self.assertEqual(before,{k:v for k,v in sys.modules.items() if k.startswith(g.PACKAGE)});self.assertIsNot(m['a'],self.bind()[0]['a'])
    def test_hold(self):
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HELD'):self.bind()[0]['a'].old_route()
    def test_missing_hold(self):
        with self.assertRaisesRegex(ValueError,'HOLD_INVENTORY'):g.bind_projected(self.fixture(),order=('a','b'),blocked={'a':{'missing'}})
    def test_early_dependency(self):
        with self.assertRaisesRegex(ValueError,'EARLY_DEPENDENCY'):g.bind_projected(self.fixture(),order=('b','a'),blocked={})
    def test_unknown_inventory(self):
        with self.assertRaisesRegex(ValueError,'INVENTORY'):g.bind_projected({'a.py':'x=1'},order=('a','b'),blocked={})
    def test_dynamic_import(self):
        with self.assertRaisesRegex(ValueError,'DYNAMIC_IMPORT'):g.compile_bound('a','def x(): return __import__("a")',names=('a',),blocked=())
    def test_unaliased_absolute(self):
        with self.assertRaisesRegex(ValueError,'UNALIASED_ABSOLUTE'):g.compile_bound('a','import research.active_recovery.a',names=('a',),blocked=())
    def test_star(self):
        with self.assertRaisesRegex(ValueError,'IMPORT_FROM'):g.compile_bound('a','from .a import *',names=('a',),blocked=())
    def test_generated_binding(self):
        src="def train():\n    "+g.GEN_HOLD+"\n    def training_step():\n        "+g.GEN_IMPORT+"\n        return atomic_batch_carry\n"
        out=g.bind_generated(src);self.assertIn(g.GEN_BIND,out);self.assertNotIn(g.GEN_IMPORT,out)
        ns={};exec(out,ns)
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HELD'):ns['train']()
    def test_generated_legacy_import(self):
        src="def train():\n    "+g.GEN_HOLD+"\n    def training_step():\n        "+g.GEN_IMPORT+"\n        from research.active_recovery.scphc_r4_variant import require\n"
        with self.assertRaisesRegex(ValueError,'GENERATED_LEGACY_IMPORT'):g.bind_generated(src)
    def test_worker_binding(self):
        src="def worker():\n    raise RuntimeError('EXECUTION_HELD')\n"+g.WORKER_LOAD
        out=g.bind_worker_load(src);self.assertIn(g.WORKER_BIND,out)
        ns={};exec(out,ns)
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HELD'):ns['worker']()
    def test_worker_no_hold(self):
        with self.assertRaisesRegex(ValueError,'WORKER_LOAD_HOLD'):g.bind_worker_load('def worker():\n'+g.WORKER_LOAD)
    @unittest.skipUnless(__import__('os').environ.get('R4_EXACT_REPO_ROOT') and
                         __import__('os').environ.get('R4_JOYSTICK_SOURCE') and
                         __import__('os').environ.get('R4_BRAX_TRAIN_SOURCE'),
                         'exact target source checkout not available')
    def test_exact_held_namespace(self):
        # Static-only, isolated interpreter before importing JAX/MuJoCo.
        import os, subprocess, sys
        from pathlib import Path
        root=Path(os.environ['R4_EXACT_REPO_ROOT']).resolve()
        script="""from pathlib import Path
import os,sys
from research.active_recovery import scphc_r4_private_graph as g
root=Path(os.environ['R4_EXACT_REPO_ROOT']).resolve()
ns,sources,evidence=g.held_repair_namespace(root,Path(os.environ['R4_JOYSTICK_SOURCE']).read_text())
generated,_=ns['ptr_clear_lat_guarded_generated_source'](Path(os.environ['R4_BRAX_TRAIN_SOURCE']).read_bytes())
assert g.GEN_BIND in generated and g.GEN_IMPORT not in generated
assert evidence['production_authorized'] is False and evidence['native_authorized'] is False
assert not any(k.split('.')[0] in ('jax','mujoco','brax','flax') for k in sys.modules)
assert ns['r4_constructor_context'].environment is None
print('R4_EXACT_PRIVATE_NAMESPACE_HELD_PASS')
"""
        p=subprocess.run([sys.executable,'-c',script],cwd=root,capture_output=True,text=True,timeout=120)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('R4_EXACT_PRIVATE_NAMESPACE_HELD_PASS',p.stdout)
    def test_generated_late_hold(self):
        src="def train():\n    side_effect()\n    "+g.GEN_HOLD+"\n    def training_step():\n        "+g.GEN_IMPORT+"\n"
        with self.assertRaisesRegex(ValueError,'GENERATED_HOLD'):g.bind_generated(src)
    def test_generated_wrong_carry_scope(self):
        src="def train():\n    "+g.GEN_HOLD+"\n    "+g.GEN_IMPORT+"\n    def training_step(): pass\n"
        with self.assertRaisesRegex(ValueError,'GENERATED_CARRY_SCOPE'):g.bind_generated(src)
    def test_generated_package_alias(self):
        src="def train():\n    "+g.GEN_HOLD+"\n    def training_step():\n        "+g.GEN_IMPORT+"\n        from research.active_recovery import scphc_r4_treatment as old\n"
        with self.assertRaisesRegex(ValueError,'GENERATED_LEGACY_IMPORT'):g.bind_generated(src)
    def test_generated_dynamic_import(self):
        src="def train():\n    "+g.GEN_HOLD+"\n    def training_step():\n        "+g.GEN_IMPORT+"\n        __import__('legacy')\n"
        with self.assertRaisesRegex(ValueError,'GENERATED_DYNAMIC_IMPORT'):g.bind_generated(src)
    def test_nominal_dependency_opt_in(self):
        names=('scphc_r4_variant','scphc_r4_learning')
        src={n+'.py':'def dependency(): return _r4_nominal\n' for n in names}
        marker=object()
        modules,_=g.bind_projected(src,order=names,blocked={},nominal_module=marker)
        self.assertTrue(all(m.dependency() is marker for m in modules.values()))
        modules,_=g.bind_projected(src,order=names,blocked={})
        self.assertTrue(all('_r4_nominal' not in vars(m) for m in modules.values()))
    def guard_fixture(self):
        from types import SimpleNamespace
        steps={k:'x=1' for k in ('native','coverage','ptr','state','reward','v1')}
        guards={k:'x=1' for k in ('legacy_ptr_batch_contract','legacy_ptr_r12_actual_batch_contract','legacy_ptr_clear_actual_batch_contract','iarl_actual_batch')}
        def forbidden(*args,**kwargs):self.fail('static admission executed a bound callback')
        v=SimpleNamespace(project_approved_identity_sources=lambda *args:(steps,guards,'x=1'),
                          bind_approved_identity_guard=lambda *args:forbidden,
                          bind_approved_metric_reducer=lambda *args:forbidden,
                          bind_approved_legacy_reader=lambda *args:({'exposure':forbidden,'check_chunk':forbidden},{'ptr_clear_check_rows':forbidden,'ptr_clear_epoch_audit':forbidden}))
        return v,steps,guards
    def test_static_guard_binding(self):
        v,_,_=self.guard_fixture();r=g.static_guard_evidence(v,'.','fixture')
        self.assertEqual(len(r['source_sha256']),11);self.assertTrue(r['physical_guard_bound']);self.assertFalse(r['native_verified'])
    def test_static_guard_missing(self):
        v,_,guards=self.guard_fixture();guards.pop('iarl_actual_batch')
        with self.assertRaisesRegex(ValueError,'PHYSICAL_SOURCE_INVENTORY'):g.static_guard_evidence(v,'.','fixture')
    def test_static_guard_bad_compile(self):
        v,steps,_=self.guard_fixture();steps['native']='x='
        with self.assertRaises(SyntaxError):g.static_guard_evidence(v,'.','fixture')
    def test_static_guard_unbound_reader(self):
        v,_,_=self.guard_fixture();v.bind_approved_legacy_reader=lambda *args:({'exposure':None,'check_chunk':lambda:None},{'ptr_clear_check_rows':lambda:None,'ptr_clear_epoch_audit':lambda:None})
        with self.assertRaisesRegex(ValueError,'PHYSICAL_BIND'):g.static_guard_evidence(v,'.','fixture')
if __name__=='__main__':unittest.main()
