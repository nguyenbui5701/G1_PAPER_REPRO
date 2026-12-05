import unittest
import numpy as np
from . import r6b10_qualification as q


def trace(n):
    x={k:np.zeros((n,q.LANES),bool) for k in ('boundary','assigned','nominal','event','repeat','terminal','timeout','changed','joint','ctrl','force','foot','eligible','truncation')}
    x.update({k:np.zeros((n,q.LANES),np.int32) for k in ('episode','age','motion','actor_motion','assign_motion','direction','phase','attain','close_reason')})
    x.update({k:np.zeros((n,q.LANES),np.float32) for k in ('dose','linear_error','yaw_error')})
    x['nominal'][:]=True; x['boundary'][0]=True
    return x


class TestR6B10(unittest.TestCase):
    def test_preonly_and_used(self):
        x=trace(32); x['nominal'][:,0]=False; x['assigned'][0,0]=True; x['event'][31,0]=True
        used=np.zeros(q.LANES,bool)
        a,e=q.select(x,used,lambda t:None); self.assertEqual((a[0],e[0]),(1,31)); self.assertEqual(a[7],0)
        used[0]=True; self.assertEqual(q.select(x,used,lambda t:None)[0][0],-1)
        used[0]=False; x['joint'][31,0]=True; self.assertEqual(q.select(x,used,lambda t:None)[0][0],-1)

    def test_age_bin_and_prior_completion(self):
        x=trace(64); x['nominal'][:,1]=False; x['assigned'][0,1]=True; x['event'][43,1]=True; x['eligible'][44:,1]=True
        u=np.zeros(q.LANES,bool); self.assertEqual(q.select(x,u,lambda t:None)[0][1],1)
        x['attain'][50,1]=4; self.assertEqual(q.select(x,u,lambda t:None)[0][1],-1)
        x['attain'][50,1]=0; x['close_reason'][-1,1]=8
        self.assertEqual(q.select(x,u,lambda t:None)[0][1],-1)
        x['close_reason'][-1,1]=0; x['eligible'][-1,1]=False; self.assertEqual(q.select(x,u,lambda t:None)[0][1],-1)

    def test_key_scope(self):
        seen=set()
        for s in range(7):
            for t in range(q.TAIL):
                a,b=q.key_tags(s,t); self.assertEqual(a==b,t>=q.INTERVENTION)
                self.assertFalse({a,b}&seen); seen.update((a,b))
        self.assertEqual(q.SCOPE['native_steps_max'],208768)
        with self.assertRaises(ValueError):q.key_tags(7,0)

    def test_tail_safety_censor(self):
        x=trace(q.TAIL); x['boundary'][0]=False; x['joint'][3,0]=True; x['timeout'][3,0]=True
        self.assertEqual(q.tail_status(x,0,0,0),('UNSAFE',3,'joint'))
        x['boundary'][3,0]=True; self.assertEqual(q.tail_status(x,0,0,0)[0],'CENSORED')

    def test_pair_conservation_and_no_unsafe_utility(self):
        x=trace(32); x['nominal'][:,0]=False; x['assigned'][0,0]=True; x['event'][31,0]=True
        a,b=trace(q.TAIL),trace(q.TAIL); a['boundary'][0]=b['boundary'][0]=False
        b['joint'][5,0]=True
        k,e=q.select(x,np.zeros(q.LANES,bool),lambda t:None); k[1:]=-1; e[1:]=-1
        reader=lambda t:dict(lanes=[dict(first_status='SUCCESS') for _ in range(q.LANES)])
        rows=q.summarize(x,[a,b],k,e,reader); self.assertEqual(rows[0]['safe_success'],[True,False])
        c=q.census(rows); self.assertEqual(c['safe_success_discordant'],1); self.assertFalse(c['training_authorized'])
        with self.assertRaises(ValueError):q.census(rows+rows)
        b['joint'][5,0]=False; b['timeout'][5,0]=True
        rows=q.summarize(x,[a,b],k,e,reader); c=q.census(rows)
        self.assertEqual(rows[0]['safe_success'],[True,None])
        self.assertEqual((c['safe_success_discordant'],c['utility_unknown']),(0,1))

    def test_runtime_denied(self):
        with self.assertRaises(RuntimeError):q.runtime()
