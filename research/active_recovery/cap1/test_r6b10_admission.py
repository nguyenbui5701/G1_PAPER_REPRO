"""Target integration fixtures: actual historical reader and source projection, zero native."""
from pathlib import Path
import inspect
import unittest
import numpy as np
from . import r6b10_qualification as q,r6b10_native as n,r6b10_admission as a
from .test_r6b10_qualification import trace


class Admission(unittest.TestCase):
    def test_closed_root_and_exact_release(self):
        from . import qualification_admission as qa,r6b4_diagnostic as d
        root=Path(__file__).resolve().parents[3]
        closed=qa.git(root,'show',a.BASE+':'+a.ROOT)
        auth=a.marker_payload('1'*40,'2'*64,dict(band=.02,sha256=d.numeric_digest(.02)),d.PARENT_SHA)
        good=closed+a.MARKER+a.canonical(auth)
        self.assertEqual(a.release_marker(closed,good,auth),auth)
        for bad in (closed,good+b'\n',good.replace(b'"training_authorized":false',b'"training_authorized":true')):
            with self.assertRaises(ValueError):a.release_marker(closed,bad,auth)

    def test_actual_projection(self):
        from . import production as p
        code=n.project_bootstrap(inspect.getsource(p.r5f_run))
        self.assertIn("ctx['authorization']['id']=='H4IARL_CAP1_R6B10_NATIVE_GO'",code)
        self.assertIn("ctx['r6b10_scale']",code)
        self.assertNotIn("r6b9_callback",code)
        with self.assertRaises(ValueError):n.project_bootstrap('def missing(): pass')
        with self.assertRaises(RuntimeError):n.runtime()

    def test_actual_strict_reader(self):
        prefix=trace(32);prefix['age'][:]=np.arange(32,dtype=np.int32)[:,None]
        prefix['nominal'][:,0]=False;prefix['assigned'][0,0]=True
        prefix['event'][31,0]=True;prefix['dose'][31,0]=np.float32(.5)
        first,second=trace(q.TAIL),trace(q.TAIL)
        for arm in (first,second):
            arm['boundary'][0]=False;arm['age'][:]=np.arange(32,32+q.TAIL,dtype=np.int32)[:,None]
            arm['nominal'][:,0]=False;arm['eligible'][:,0]=True
        first['attain'][9,0]=4;first['close_reason'][9,0]=7
        kind,event=q.select(prefix,np.zeros(q.LANES,bool),n.readers(32)[0])
        rows=q.summarize(prefix,[first,second],kind,event,n.readers(32+q.TAIL)[1])
        row=next(x for x in rows if x['lane']==0)
        self.assertEqual(row['strict'],['SUCCESS','INCOMPLETE'])
        self.assertEqual(row['safe_success'],[True,False])
        second['terminal'][0,0]=second['truncation'][0,0]=True
        with self.assertRaises(ValueError):q.summarize(prefix,[first,second],kind,event,n.readers(32+q.TAIL)[1])
