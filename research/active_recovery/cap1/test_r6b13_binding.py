"""Held orchestration tests, synthetic backend only."""
import unittest
import numpy as np
from . import r6b13_binding as b
from . import r6b13_qualification as q
from .test_r6b13_qualification import result,window,metric


class TestBinding(unittest.TestCase):
    def test_transport(self):
        def pair(anchor,stratum):
            return dict(initial_sha='i',on_anchor_sha=anchor,off_anchor_sha=anchor,
                        on_key_sha='k',off_key_sha='k',on=window(),off=window(True),stratum=stratum)
        x,y=pair('a',(0,1)),pair('b',(0,2))
        o=b.paired_transport(x,y,metric)
        self.assertFalse(o['event_stratum_matched']);self.assertFalse(o['m30_preservation_verified'])
        y['off_anchor_sha']='bad'
        with self.assertRaises(ValueError):b.paired_transport(x,y,metric)

    def search(self,unsafe=False,cap=10000):
        count=b.Charge(cap);attempts=[]
        def evaluate(off,key):
            attempts.append(off.copy())
            delay=60 if not off.any() else 10 if np.any(off[1:]) else 60
            return dict(anchor_sha='a'*64,key_sha=key,offset_sha=q.offset_pin(off),result=result(delay,unsafe))
        out=b.guided_search(evaluate,anchor_sha='a'*64,discovery_key='b'*64,confirm_key='c'*64,
            seed=3,horizon=250,intervention=8,rounds=2,candidates=8,elites=2,radius=.2,
            initial_std=.1,std_floor=.01,linear_limit=1,yaw_limit=1,charge=count,branch_lanes=1)
        return out,count,attempts

    def test_integrated_search(self):
        out,charge,attempts=self.search()
        self.assertEqual(len(attempts),20);self.assertEqual(charge.used,5000)
        self.assertTrue(out['confirmation']['sequence_improved']);self.assertFalse(out['confirmation']['single_action_support'])
        self.assertFalse(out['fit_authorized'])

    def test_abstain(self):
        out,charge,attempts=self.search(True)
        self.assertEqual(out['status'],'NO_SAFE_WINNER_HOLD');self.assertEqual(len(attempts),9)
        self.assertEqual(charge.used,2250)

    def test_guided_action(self):
        class Dist:
            def postprocess(self,z):return np.tanh(z)
        raw=np.zeros((2,29),np.float32);raw[0,0]=-0.
        offset=np.zeros_like(raw)
        action,shifted=b.guided_action(np,Dist(),raw,offset)
        self.assertEqual(raw.tobytes(),shifted.tobytes());self.assertEqual(action.tobytes(),np.tanh(raw).tobytes())
        offset[1,0]=.2
        action,shifted=b.guided_action(np,Dist(),raw,offset)
        self.assertAlmostEqual(float(action[1,0]),float(np.tanh(.2)),places=6)

    def test_cap_and_hold(self):
        with self.assertRaisesRegex(ValueError,'CHARGE'):self.search(cap=100)
        with self.assertRaises(RuntimeError):b.runtime()


if __name__=='__main__':unittest.main()
