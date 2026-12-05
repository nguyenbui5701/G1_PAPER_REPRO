import unittest
import numpy as np
from . import r6b12_binding as q


def fixture(start=1, finish=6, event=3, second=None):
    shape=(110,1)
    x={k:np.zeros(shape,bool) for k in set(q.UNSAFE+q.BREAK+('eligible','repeat'))}
    for k in ('episode','motion','actor_motion','close_reason','attain'):
        x[k]=np.zeros(shape,np.int32)
    for k in ('pre','post','action'):
        x[k]=np.zeros(shape+(29 if k=='action' else 103,),np.float32)
    x['event'][event,0]=True
    side={k:np.zeros(shape,np.int32 if k in q.INTS else np.float32) for k in q.FIELDS}
    active=opens=age=kind=ea=0
    for u in range(shape[0]):
        old=(active,opens,age,kind,ea)
        if u==event:kind,ea=1,0
        elif kind:
            ea+=1
            if ea>100:kind=ea=0
        side['chain_before_active'][u,0]=active
        if u==start or (second is not None and u==second):
            active=1;opens+=1;age=0;side['chain_open_reason'][u,0]=1
        elif active:
            age+=1;side['chain_row_age'][u,0]=age
            x['eligible'][u,0]=u!=event
            if u==finish or (second is not None and u==second+3):
                x['close_reason'][u,0]=7;x['attain'][u,0]=4;active=age=0
        for k,v,w in zip(q.CARRY,old,(active,opens,age,kind,ea)):
            side['chain_pre_'+k][u,0]=v;side['chain_post_'+k][u,0]=w
    rows=[dict(lane=0,episode=0,event=event,motion=0,anchor=event+2,label='SAFE_SUCCESS',window='SAFE_WINDOW')]
    return x,side,rows


class Binding(unittest.TestCase):
    def test_preexisting(self):
        x,s,r=fixture(); b=q.bind(x,s,r)[0]
        self.assertEqual((b['origin'],b['anchor'],b['close']),('PREEXISTING',5,6))
        self.assertTrue(b['diagnostic_target_known'])
        e=q.examples(x,[b])[0];self.assertFalse(e['fit_authorized']);self.assertFalse(e['ppo_replay_authorized'])
    def test_delayed_no_relabel(self):
        x,s,r=fixture(start=7,finish=12);r[0].update(anchor=-1,label='UNKNOWN')
        b=q.bind(x,s,r)[0];self.assertEqual((b['origin'],b['anchor']),('AFTER_EVENT',9))
        self.assertTrue(b['completion']);self.assertIsNone(b['diagnostic_target'])
    def test_no_replacement(self):
        x,s,r=fixture(start=1,finish=4,second=7)
        b=q.bind(x,s,r)[0];self.assertEqual((b['chain'],b['close'],b['anchor']),(1,4,-1))
    def test_invalid_endpoint(self):
        x,s,r=fixture();x['post'][5,0,9]=1
        b=q.bind(x,s,r)[0];self.assertEqual(b['anchor'],5);self.assertFalse(b['endpoint_valid']);self.assertEqual(q.examples(x,[b]),[])
    def test_mutations(self):
        for k,i in [('chain_pre_opens',4),('chain_post_event_age',8),('chain_open_reason',5),('chain_before_active',6)]:
            x,s,r=fixture();s[k][i,0]+=1
            with self.assertRaises(ValueError):q.bind(x,s,r)
    def test_boundary_and_repeat(self):
        x,s,r=fixture(start=7,finish=12);x['event'][6,0]=True
        with self.assertRaises(ValueError):q.bind(x,s,r)
    def test_denial(self):
        with self.assertRaises(RuntimeError):q.runtime()

if __name__=='__main__':unittest.main()


class Integration(unittest.TestCase):
    def test_strict_replay_first_and_unchanged(self):
        x,s,r=fixture(); original=dict(rows=r,diagnostic_floor_met=False)
        calls=[]
        def strict(trace):
            self.assertEqual(set(trace),set(x));calls.append(1);return original
        report=q.integrated_replay(dict(x,**s),strict)
        self.assertEqual(calls,[1]);self.assertEqual(report['rows'],original['rows'])
        self.assertFalse(report['diagnostic_floor_met']);self.assertFalse(report['event_chain_learning_authorized'])
        self.assertNotIn('event_chain_association',original)
        with self.assertRaisesRegex(ValueError,'MISSING_CHAIN_WITNESS'):q.integrated_replay(x,strict)
        self.assertEqual(calls,[1])
    def test_compact_capture(self):
        _,s,_=fixture(); rows=[{k:v[i] for k,v in s.items()} for i in range(110)]
        packed=q.pack_sidecar(rows)
        self.assertTrue(all(np.array_equal(packed[k],v) for k,v in s.items()))
