import unittest
from dataclasses import dataclass, replace
import numpy as np
from .adapters import (attach_training_lanes, lane_integrity, minibatch_lanes,
                       online_mask, _project, project_step, EDITS)
from .core import lane_plan
from pathlib import Path
import ast
import textwrap

@dataclass
class State:
    done: object
    info: dict
    def replace(self, **kw):
        return replace(self, **kw)

class Tests(unittest.TestCase):
    def test_reset_identity(self):
        s=State(np.zeros(8192),{'rng':object()})
        out=attach_training_lanes(np,s,1,[1]*6)
        self.assertIs(out.info['rng'],s.info['rng'])
        self.assertEqual(len(s.info),1)
        self.assertTrue(lane_integrity(np,out,1,[1]*6))
        self.assertEqual(out.info['cap1_learning'].sum(),512)
        self.assertTrue(np.all(out.info['cap1_episode']==-1))
        out.info['cap1_lane'][0]=1
        self.assertFalse(lane_integrity(np,out,1,[1]*6))
    def test_epoch_and_eval_guard(self):
        with self.assertRaises(ValueError): attach_training_lanes(np,State(np.zeros(2),{}),1,[1]*6)
        with self.assertRaises(ValueError): attach_training_lanes(np,State(np.zeros(8192),{}),1,[2]*6)
        s=attach_training_lanes(np,State(np.zeros(8192),{}),2,[1,2,1,2,1,1])
        self.assertTrue(lane_integrity(np,s,2,[1,2,1,2,1,1]))
        self.assertFalse(lane_integrity(np,s,2,[1]*6))
        with self.assertRaises(ValueError): attach_training_lanes(np,s,2,[1]*6)
    def test_shuffle(self):
        rng=np.random.default_rng(42); perm=rng.permutation(8192)
        batches,ok=minibatch_lanes(np,perm); self.assertTrue(ok)
        self.assertEqual(batches.shape,(8,1024))
        selected=[]
        for ids in batches:
            mask,ok=online_mask(np,ids); self.assertTrue(ok); selected.extend(ids[mask])
        self.assertEqual(set(selected),set(lane_plan()['online']))
        self.assertEqual(len(selected),128)
        self.assertTrue(np.array_equal(batches.ravel(),perm))
        perm[0]=perm[1]; self.assertFalse(minibatch_lanes(np,perm)[1])
    def test_bad_lane(self):
        a=np.arange(1024); a[0]=-1
        mask,ok=online_mask(np,a); self.assertFalse(ok); self.assertFalse(mask.any())
    def test_real_pinned_scheduler(self):
        # Static only: never import or execute the legacy environment.
        raw = (Path(__file__).resolve().parents[3] / 'm463_coverage_env.py').read_bytes()
        source = raw.decode('utf-8')
        cls, = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'CoverageJoystick']
        fn, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'step']
        method = ''.join(source.splitlines(keepends=True)[fn.lineno-1:fn.end_lineno])
        self.assertIn('\t', method)
        with self.assertRaises(IndentationError):
            compile(textwrap.dedent(method), '<R1 regression>', 'exec')
        projected = project_step(raw)
        compile(projected, '<R2 real scheduler>', 'exec')
        restored = projected
        for before, after in reversed(EDITS):
            self.assertEqual(restored.count(after), 1)
            restored = restored.replace(after, before, 1)
        self.assertEqual(ast.dump(ast.parse(restored).body[0], include_attributes=False),
                         ast.dump(fn, include_attributes=False))
        with self.assertRaisesRegex(ValueError, 'CAP1_COVERAGE_PIN'):
            project_step(raw + b'\\n')

    def test_projection_anchors(self):
        # Minimal synthetic scaffold exercises reversible source edits, not native code.
        old='def step(self,state,action):\n'+''.join(a+('    ])\n' if a.endswith('jp.asarray([\n') else '                        next_step)\n' if a.endswith('age + gap,\n') else '') for a,b in EDITS)
        new=_project(old); self.assertIn('super(CoverageJoystick,self)',new)
        self.assertIn('cap1_episode',new)
        with self.assertRaises(ValueError): _project(old.replace(EDITS[1][0], '    pass\n'))
        with self.assertRaises(ValueError): project_step(old.encode())

if __name__=='__main__': unittest.main()
