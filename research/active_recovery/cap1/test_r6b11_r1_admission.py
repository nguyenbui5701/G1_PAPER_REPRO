"""Focused source-only admission checks. No constructor, fit, or native dispatch."""
import inspect
from pathlib import Path
import subprocess
import unittest
from . import r6b11_r1_admission as a,r6b11_curriculum as q,r6b11_r1_native as n
from . import production as p,r6b10_native as prior

class Admission(unittest.TestCase):
    def test_root_lifecycle(self):
        root=Path(__file__).resolve().parents[3]
        old=subprocess.check_output(['git','-C',str(root),'show',a.BASE+':'+a.ROOT])
        closed=a.closed_root(old)
        auth=a.marker_payload('a'*40,'b'*64)
        new=closed+a.MARKER+a.canonical(auth)
        self.assertEqual(a.release_marker(old,closed,new,auth),auth)
        for bad in (new+b'\n',old+a.MARKER+a.canonical(auth),
                    closed+a.MARKER+a.canonical(dict(auth,training_authorized=True))):
            with self.assertRaises(ValueError):a.release_marker(old,closed,bad,auth)
        self.assertFalse(auth['fit_authorized'] or auth['training_authorized'])
        self.assertEqual(auth['scope']['native_steps_max'],77824)

    def test_generated_binding(self):
        boot,callback,pins=n.held_bindings()
        self.assertEqual(set(pins),{'environment','make','env_bootstrap','callback','bootstrap'})
        self.assertIs(boot.__globals__['r6b11_callback'],callback)
        self.assertIs(callback.__globals__['native_callback'],callback)
        self.assertEqual(callback.__globals__['SCOPE'],q.SCOPE)
        self.assertEqual(callback.__globals__['CURRICULUM'],q.CONTRACT)
        self.assertIs(callback.__globals__['replay_capture'],n.replay_capture)
        self.assertIsNone(p._R5F_CONTEXT)
        self.assertIsNone(p._PRODUCTION_CONTEXT)
        source=n.project_callback(inspect.getsource(prior.native_callback))
        self.assertNotIn("read_artifact(",source)
        self.assertNotIn("r6b10_admitted",source)
        self.assertIn("ctx.get('r6b11_scale') is scale",source)
        self.assertIn("CAP1R6B11HeldEnvironment",source)
        with self.assertRaises(ValueError):n.project_callback(source)
        self.assertEqual(a.forbidden_modules(),[])
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_R5F_CONTEXT'):
            callback(Path.cwd(),{},None,None,None,None,None)
        self.assertEqual(a.forbidden_modules(),[])

    def test_source_inventory(self):
        self.assertEqual(len(a.FILES),4)
        self.assertNotIn(a.ROOT,a.FILES)
        self.assertGreaterEqual(a.CAPS['r6b11_experience.npz'],q.LANES*q.TICKS*(265*4+62)+q.TICKS*8)
        self.assertEqual(a.PRIOR_RELEASE,'b62d7c888e5b614228d31e962009d808012cbe57')
        self.assertTrue(all(v is False for v in q.DENIALS.values()))

    def test_import_guard_order(self):
        import ast
        from . import r6b11_native as frozen
        raw=inspect.getsource(prior.native_callback)
        before=frozen.project_callback(raw)
        after=n.project_callback(raw)
        def order(code):
            fn=ast.parse(code).body[0]
            ix=next(i for i,x in enumerate(fn.body) if isinstance(x,ast.ImportFrom)
                    and any(y.name=='actor' for y in x.names))
            guard=next(i for i,x in enumerate(fn.body) if isinstance(x,ast.Expr)
                       and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Name)
                       and x.value.func.id=='require')
            return ix,guard
        a0,g0=order(before);a1,g1=order(after)
        self.assertLess(a0,g0)
        self.assertGreater(a1,g1)
        self.assertEqual(a.forbidden_modules(),[])
