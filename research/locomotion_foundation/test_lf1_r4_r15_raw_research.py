import unittest
import numpy as np
from fractions import Fraction
from .lf1_r4_r15_raw_research import observations,state_pair,f32_json

class R4HistoricalRawTest(unittest.TestCase):
    def test_exact_observed_increment_and_defect(self):
        q=np.zeros((11,29),np.float32);v=q.copy();v[1,0]=.3;q[1,0]=.0006
        dl,dh,el,eh=observations(np,q,v)
        f=lambda x:Fraction.from_float(float(x))
        dv=f(v[1,0])-f(v[0,0]);e=f(q[1,0])-f(q[0,0])-f(.002)*f(v[1,0])
        self.assertLessEqual(f(dl[0,0]),dv);self.assertGreaterEqual(f(dh[0,0]),dv)
        self.assertLessEqual(f(el[0,0]),e);self.assertGreaterEqual(f(eh[0,0]),e)

    def test_terminal_before_reset_and_live_lineage(self):
        q=np.zeros((10,29),np.float32);v=q.copy();z=q[0].copy()
        ex=dict(lf0_substeps=dict(trace=dict(qpos=q.tolist(),qvel=v.tolist())),
                lf0_physical=dict(qpos=z.tolist(),qvel=z.tolist()),lf0_closed=False,
                lf0_successor_qpos=[0.]*36,lf0_successor_qvel=[0.]*35)
        state_pair(np,ex,z,z)
        ex['lf0_successor_qpos'][7]=1.
        with self.assertRaises(ValueError):state_pair(np,ex,z,z)
        ex['lf0_closed']=True
        a,b,sq,sv=state_pair(np,ex,z,z)
        self.assertEqual(a[-1,0],0.);self.assertEqual(sq[0],1.)
        with self.assertRaises(ValueError):state_pair(np,ex,z+1,z)

    def test_invalid_fp32_representation_and_trace(self):
        with self.assertRaises(ValueError):f32_json(np,[.1],(1,))
        q=np.zeros((11,29),np.float64)
        with self.assertRaises(ValueError):observations(np,q,q)
        q=q.astype(np.float32);q[1,0]=np.inf
        with self.assertRaises(ValueError):observations(np,q,q)
