import inspect
import unittest
import numpy as np
from . import r6b9_admission as a,r6b9_qualification as q,r6b4_diagnostic as d,production as p


class Admission(unittest.TestCase):
    def test_marker_separate_closure(self):
        old=b'header\n'+a.OLD+b'{}\n'; closed=a.closure(old)
        auth=a.marker_payload('a'*40,'b'*64,{},'c'*64)
        new=closed+a.MARKER+a.canonical(auth)
        self.assertEqual(a.release_marker(old,closed,new,auth),auth)
        for c,n in ((old,new),(closed,new+b'x'),(closed+b'x',new)):
            with self.assertRaises(ValueError):a.release_marker(old,c,n,auth)

    def test_bootstrap_exact_projection(self):
        code=a.project_bootstrap(inspect.getsource(p.r5f_run))
        self.assertIn("ids=r6b4_online_identity()[0]",code)
        self.assertIn("result=r6b9_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b9_scale'])",code)
        self.assertNotIn("result=r5g1_full_shape",code)
        self.assertNotIn("result=r5g2_scan.run",code)
        with self.assertRaises(ValueError):a.project_bootstrap(inspect.getsource(p.r5f_run).replace('full=ctx.get','full =ctx.get'))

    def test_real_reader_strict_terminal_and_success(self):
        T=q.FORK_TICKS;n=q.LANES
        x={k:np.zeros((T,n),np.bool_) for k in d.BOOL_FIELDS}
        x.update({k:np.zeros((T,n),np.int32) for k in d.INT_FIELDS})
        x.update({k:np.zeros((T,n),np.float32) for k in d.FLOAT_FIELDS})
        x['boundary'][0]=True;x['assigned'][0]=True;x['age'][:]=np.arange(T)[:,None]
        x['event'][20]=True;x['dose'][20]=.2;x['eligible'][21:]=True
        x['attain'][100,0]=4;x['close_reason'][100,0]=7
        x['force'][98,1]=True
        read=a.outcome_reader()
        got=read(x)['lanes']
        self.assertEqual(got[0]['first_status'],'SUCCESS')
        self.assertEqual(got[1]['first_status'],'UNSAFE')
        self.assertEqual(got[2]['first_status'],'INCOMPLETE')
        x['age'][25,0]=26
        with self.assertRaises(ValueError):read(x)
