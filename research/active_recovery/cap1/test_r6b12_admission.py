"""Focused held-source checks; no native construction or optimizer imports."""
import ast
import inspect
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
from . import r6b12_admission as a, r6b12_native as n, r6b12_binding as b
from . import r6b11_native as base, r6b11_curriculum as q, r6b10_native as prev
from . import production as p, r6b4_diagnostic as d
from .test_r6b12_binding import fixture


class Admission(unittest.TestCase):
    def test_root_lifecycle(self):
        root=Path(__file__).resolve().parents[3]
        old=subprocess.check_output(['git','-C',str(root),'show',a.BASE+':'+a.ROOT])
        closed=a.closed_root(old)
        auth=a.marker_payload('a'*40,'b'*64)
        new=closed+a.MARKER+a.canonical(auth)
        self.assertEqual(a.release_marker(old,closed,new,auth),auth)
        self.assertEqual(auth['event_chain_fields'],list(b.FIELDS))
        self.assertEqual(auth['scope'],q.SCOPE)
        for bad in (new+b'\n',old+a.MARKER+a.canonical(auth),
                    closed+a.MARKER+a.canonical(dict(auth,training_authorized=True))):
            with self.assertRaises(ValueError):a.release_marker(old,closed,bad,auth)

    def test_generated_binding(self):
        boot,callback,pins=n.held_bindings()
        self.assertEqual(set(pins),{'environment','make','env_bootstrap','callback','bootstrap','project_tick','binding_factory'})
        self.assertIs(boot.__globals__['r6b11_callback'],callback)
        g=callback.__globals__
        self.assertIs(g['native_callback'],callback)
        self.assertIs(g['replay_capture'],n.replay_capture)
        self.assertIs(g['read_capture'],n.read_capture)
        self.assertIsNot(g['_r6b12_project_tick'],d.project_tick)
        self.assertEqual(g['CHAIN_FIELDS'],b.FIELDS)
        self.assertEqual(g['ID'],n.ID)
        self.assertEqual(g['SCOPE'],q.SCOPE)
        self.assertIsNone(p._R5F_CONTEXT)
        self.assertIsNone(p._PRODUCTION_CONTEXT)
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_R5F_CONTEXT'):
            callback(Path.cwd(),{},None,None,None,None,None)
        self.assertEqual(a.r1.forbidden_modules(),[])

    def test_projection_and_import_guard(self):
        raw=inspect.getsource(prev.native_callback)
        code=n.project_callback(raw)
        fn=ast.parse(code).body[0]
        ix=next(i for i,x in enumerate(fn.body) if isinstance(x,ast.ImportFrom) and any(y.name=='actor' for y in x.names))
        guard=next(i for i,x in enumerate(fn.body) if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call)
                   and isinstance(x.value.func,ast.Name) and x.value.func.id=='require')
        self.assertGreater(ix,guard)
        self.assertIn('arrays.update(pack_sidecar(sidecar))',code)
        self.assertIn(n.ARTIFACT,code)
        self.assertIn(n.FAILURE,code)
        self.assertNotIn('read_artifact(',code)
        self.assertEqual(code.count('wrapped.step('),1)
        with self.assertRaises(ValueError):n.project_callback(code)
        original=inspect.getsource(d.project_tick)
        projected=b.project_tick_source(original)
        self.assertLess(projected.index('if primary:'),projected.index("raw['chain_pre_'+_k]"))
        with self.assertRaises(ValueError):b.project_tick_source(projected)

    def test_source_inventory(self):
        self.assertEqual(len(a.FILES),4)
        self.assertNotIn(a.ROOT,a.FILES)
        self.assertEqual(a.CAPS[n.ARTIFACT],q.CAP)
        self.assertGreaterEqual(q.CAP,q.LANES*q.TICKS*(265*4+62+len(b.FIELDS)*4)+q.TICKS*8)
        self.assertTrue(all(v is False for v in q.DENIALS.values()))

    def test_replay_census_digest_and_mask(self):
        x,s,r=fixture();r[0].update(tier=0,group=0)
        original=dict(rows=r,diagnostic_floor_met=False)
        with patch.object(base,'replay_capture',return_value=original) as strict:
            a1=n.replay_capture(dict(x,**s));a2=n.replay_capture(dict(x,**s))
            self.assertEqual(a1,a2)
            self.assertEqual(set(strict.call_args.args[0]),set(x))
            self.assertEqual(a1['rows'],r)
            self.assertEqual(a1['diagnostic_positive_targets'],1)
            self.assertFalse(a1['event_chain_learning_authorized'])
            self.assertEqual(sum(a1['chain_census'].values()),1)
            x['action'][5,0,0]=np.float32(.25)
            self.assertNotEqual(a1['diagnostic_examples_sha256'],n.replay_capture(dict(x,**s))['diagnostic_examples_sha256'])
            with self.assertRaisesRegex(ValueError,'MISSING_CHAIN_WITNESS'):n.replay_capture(x)
        x,s,r=fixture(start=7,finish=12);r[0].update(tier=0,group=0,anchor=-1,label='UNKNOWN')
        with patch.object(base,'replay_capture',return_value=dict(rows=r)):
            report=n.replay_capture(dict(x,**s))
            self.assertEqual(report['diagnostic_example_count'],1)
            self.assertEqual(report['diagnostic_known_targets'],0)
            self.assertEqual(report['diagnostic_positive_targets'],0)

    def test_runtime_denial(self):
        with self.assertRaises(RuntimeError):n.runtime()

if __name__=='__main__':unittest.main()
