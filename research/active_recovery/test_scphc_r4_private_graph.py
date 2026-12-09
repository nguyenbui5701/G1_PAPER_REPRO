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
if __name__=='__main__':unittest.main()
