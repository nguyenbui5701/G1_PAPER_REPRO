import unittest
from pathlib import Path
import numpy as np
from . import r6b11_curriculum as q,r6b11_native as n
from . import r6b4_diagnostic as d,r6b10_native as old

def trace():
    x={k:np.zeros((q.TICKS,q.LANES),np.bool_) for k in d.BOOL_FIELDS}
    x.update({k:np.zeros((q.TICKS,q.LANES),np.int32) for k in d.INT_FIELDS})
    x.update({k:np.zeros((q.TICKS,q.LANES),np.float32) for k in d.FLOAT_FIELDS})
    x['boundary'][0]=True;x['nominal'][:]=True
    x['age'][:]=np.arange(q.TICKS)[:,None]
    tier,_=q.cohorts()
    for i in (64,65,66,67):
        x['nominal'][:,i]=False;x['assigned'][0,i]=True
        x['event'][10,i]=True;x['dose'][10,i]=.15 if tier[i]==0 else .25
        x['eligible'][11:31,i]=True
    return x

class Curriculum(unittest.TestCase):
    def test_cohorts(self):
        tier,group=q.cohorts()
        self.assertEqual((int((tier==-1).sum()),int((tier==0).sum()),int((tier==1).sum())),(64,32,32))
        for t in (0,1):
            for g in (0,1):self.assertEqual(int(((tier==t)&(group==g)).sum()),16)
        self.assertEqual(len(set(q.easier_ids())),32)

    def test_causal_anchor_and_no_outcome_selection(self):
        x=trace();a,_=q.first_anchors(x)
        self.assertEqual(a[64],12)
        prefix={k:v[:12] for k,v in x.items()}
        self.assertEqual(q.first_anchors(prefix)[0][64],12)
        x['foot'][12,64]=True
        self.assertEqual(q.first_anchors(x)[0][64],12)
        x['foot'][11,64]=True
        self.assertEqual(q.first_anchors(x)[0][64],-1)

    def test_strict_and_late_unsafe_censor(self):
        x=trace()
        for i in (64,65,66):
            x['attain'][30,i]=4;x['close_reason'][30,i]=7
        x['foot'][40,65]=True;x['changed'][40,66]=True
        _,reader=old.readers(q.TICKS)
        r=q.summarize(x,reader);by={row['lane']:row for row in r['rows']}
        self.assertEqual([by[i]['label'] for i in (64,65,66,67)],
                         ['SAFE_SUCCESS','UNSAFE','UNKNOWN','INCOMPLETE'])
        self.assertFalse(r['diagnostic_floor_met']);self.assertFalse(r['production_release_ready'])
        x['dose'][10,64]=.25
        with self.assertRaisesRegex(ValueError,'DOSE'):q.summarize(x,reader)

    def test_no_replacement_and_event_boundary(self):
        x=trace();x['eligible'][11,64]=False
        self.assertEqual(q.first_anchors(x)[0][64],-1)
        x['eligible'][11,64]=True;x['close_reason'][11,64]=7;x['attain'][11,64]=4
        self.assertEqual(q.first_anchors(x)[0][64],-1)

    def test_source_projection_and_bindings(self):
        root=Path(__file__).resolve().parents[3]
        source=q.project_scheduler((root/'m463_coverage_env.py').read_bytes())
        self.assertIn('minval=cap_low,maxval=cap_high',source)
        with self.assertRaisesRegex(ValueError,'SCHEDULER_ANCHOR'):q.project_ranges(source)
        boot,callback,pins=n.held_bindings()
        self.assertTrue(callable(boot) and callable(callback))
        self.assertEqual(len(pins),5)

    def test_runtime_denied(self):
        with self.assertRaisesRegex(RuntimeError,'NATIVE_ADMISSION_HOLD'):n.runtime()
