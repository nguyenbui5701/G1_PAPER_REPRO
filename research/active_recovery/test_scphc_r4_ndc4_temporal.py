"""Regression: actual R4-A guards on approved Right Bridge and private binding."""
import sys
import unittest
import types
from pathlib import Path

from . import scphc_r4a as historical
from . import scphc_r4_ndc4_graph as repair

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'research/active_recovery/scphc_r4a.py'

class TestNdc4Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as xp
        cls.jax,cls.xp=jax,xp
        cls.original=historical
        cls.fixed=types.ModuleType('ndc4_temporal_fixture')
        exec(compile(repair.project_temporal(SOURCE.read_bytes()),str(SOURCE),'exec'),cls.fixed.__dict__)

    def fixture(self, right=15, level=0, clock=0, motion=7):
        x=self.xp; i=x.int32
        p=x.array([[2],[3],[3]],i); m=x.array([[5],[motion],[7]],i)
        z=x.zeros((3,1),i); one=x.ones((3,1),i)
        levels=x.array([[0],[level],[0]],i)
        rows=dict(ext_pre_profile=p,ext_pre_motion=m,ext_pre_age=z,ext_pre_count=z,
            sc3_pre_level=levels,sc3_pre_half=one,sc3_pre_outcome=z,sc3_post_outcome=z,
            h4_boundary=one,m463_event=z,ptr_pre_step=x.array([[0],[clock],[0]],i))
        counts=x.zeros((288,9),i)
        for profile,mo,lv in [(2,5,0),(3,motion,level),(3,7,0)]:
            idx=((profile-2)*6+mo%6)*12+lv*2
            counts=counts.at[idx,0].add(1)
        carry=dict(assigned=x.full((3,),-1,i),remaining=x.full((3,),-1,i))
        info=dict(ext_carry=dict(profile=p[:,0],motion=m[:,0],count=z[:,0]),
                  sc3_carry=dict(level=levels[:,0],half=one[:,0],outcome=z[:,0]))
        return rows,counts,carry,info,x.array([[12],[right],[0]],i)

    def check_pair(self,module,right=15,level=0,clock=0,motion=7):
        x=self.xp; j=self.jax
        rows,counts,carry,info,variant=self.fixture(right,level,clock,motion)
        result=module.compact_eligible_batch(j,x,rows,carry,counts,start_tick=x.int32(0),variant=variant)
        post=dict(assigned=x.zeros((3,),x.int32),remaining=500-rows['ptr_pre_step'][:,0])
        edge=module.compact_partition_edge(x,info,post,variant=variant[:,0],tick=x.int32(1))
        return result,edge,carry

    def test_actual_old_guard_reproduces_failure(self):
        a,b,carry=self.check_pair(self.original)
        self.assertTrue(bool(a['bad'])); self.assertTrue(bool(b['bad']))
        self.assertEqual(int(a['counts'].sum()),0); self.assertEqual(int(b['edge'].sum()),0)
        self.assertTrue(bool(self.xp.all(a['carry']['assigned']==carry['assigned'])))

    def test_fixed_accepts_id15_and_conserves_counts(self):
        a,b,_=self.check_pair(self.fixed)
        self.assertFalse(bool(a['bad'])); self.assertFalse(bool(b['bad']))
        self.assertEqual(int(a['counts'].sum()),3); self.assertEqual(int(b['edge'].sum()),3)
        self.assertEqual(int(a['identity_counts'][1].sum()),2)
        self.assertEqual(int(b['edge'][1].sum()),2)
        self.assertFalse(bool(self.fixed.partition_balance_bad(self.xp,a['identity_counts'],
            self.xp.zeros_like(b['edge']),b['edge'])))

    def test_retired_identity_and_invalid_context_rejected(self):
        for args in (dict(right=14),dict(right=13),dict(level=4),dict(clock=54),dict(motion=8)):
            with self.subTest(args=args):
                a,b,_=self.check_pair(self.fixed,**args)
                self.assertTrue(bool(a['bad'])); self.assertTrue(bool(b['bad']))
        a,b,_=self.check_pair(self.original,right=14)
        self.assertFalse(bool(a['bad'])); self.assertFalse(bool(b['bad']))

    def test_exact_projection_and_private_binding(self):
        raw=SOURCE.read_bytes(); s=repair.project_temporal(raw)
        self.assertEqual(s.replace(repair.NEW,repair.OLD).encode(),raw)
        with self.assertRaisesRegex(ValueError,'TEMPORAL_PIN'):
            repair.project_temporal(raw+b'\n')
        modules,manifest=repair.bind(ROOT)
        a=modules['scphc_r4a']; v=modules['scphc_r4_variant']
        self.assertIs(v.a,a); self.assertIsNot(a,self.original)
        self.assertIs(sys.modules[self.original.__name__],self.original)
        self.assertIs(v.bind_approved_collector.__globals__['a'],a)
        self.assertEqual(manifest['temporal_edits'],2)
        b,e,_=self.check_pair(a)
        self.assertFalse(bool(b['bad'])); self.assertFalse(bool(e['bad']))

    def test_jitted_approved_pair(self):
        j,x=self.jax,self.xp
        rows,counts,carry,info,variant=self.fixture()
        a=j.jit(lambda r,c,n,v:self.fixed.compact_eligible_batch(j,x,r,c,n,start_tick=x.int32(0),variant=v))(rows,carry,counts,variant)
        b=j.jit(lambda r,c,v:self.fixed.compact_partition_edge(x,r,c,v,tick=x.int32(1)))(info,a['carry'],variant[:,0])
        self.assertFalse(bool(a['bad'])); self.assertFalse(bool(b['bad']))
        self.assertEqual(int(a['counts'].sum()),3); self.assertEqual(int(b['edge'].sum()),3)

if __name__=='__main__':
    unittest.main()
