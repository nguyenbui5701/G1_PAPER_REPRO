"""Synthetic normalization and optimizer-edge evidence; no Adam call."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
from . import lf1_p1_transaction as t

class LF1TransactionTest(unittest.TestCase):
    def norm(self,count,mean=0.,variance=0.,std=1.):
        a={"['normalizer'].count":np.array(count,np.float32)}
        for k,d in t.OBS.items():
            for name,v in [('mean',mean),('summed_variance',variance),('std',std)]:
                a["['normalizer']."+name+"['"+k+"']"]=np.full(d,v,np.float32)
        return a

    def test_normalizer_welford_diagnostic_and_count(self):
        obs={k:np.stack([np.zeros((2,d),np.float32),np.full((2,d),2,np.float32)])
             for k,d in t.OBS.items()}
        r=t.normalizer_reference(np,self.norm(0),self.norm(4,1,4,1),obs,rows=4,previous_count=0)
        self.assertEqual(r['count_after'],4)
        self.assertTrue(all(v==0 for x in r['errors'].values() for v in x.values()))
        self.assertIsNone(r['independent_numeric_gate'])
        with self.assertRaises(ValueError):
            t.normalizer_reference(np,self.norm(0),self.norm(5),obs,rows=4)

    def test_normalizer_nonfresh_and_schema(self):
        obs={k:np.full((2,2,d),3,np.float32) for k,d in t.OBS.items()}
        r=t.normalizer_reference(np,self.norm(4,1,4,1),
                                 self.norm(8,2,12,np.sqrt(1.5)),obs,rows=4,previous_count=4)
        self.assertEqual(r['count_after'],8)
        self.assertEqual(r['errors']['state']['mean'],0)
        with self.assertRaises(ValueError):
            t.normalizer_reference(np,self.norm(4),self.norm(8),obs,rows=4,previous_count=0)
        with self.assertRaises(ValueError):
            t.normalizer_reference(np,self.norm(4),self.norm(8,std=0),obs,rows=4)

    def test_loss_input_identity_and_tamper(self):
        def z(*s):return np.zeros(s,np.float32)
        b=dict(obs=z(2,3,103),raw=z(2,3,29),action=z(2,3,29),delivered=z(2,3))
        g=dict(obs=z(2,3,216),last_obs=z(2,216),reward=z(2,3),discount=z(2,3),truncation=z(2,3))
        d=NS(observation={'state':b['obs'].copy(),'privileged_state':g['obs'].copy()},
             next_observation={'privileged_state':g['obs'].copy()},action=b['action'].copy(),
             reward=g['reward'].copy(),discount=g['discount'].copy(),
             extras={'policy_extras':{'raw_action':b['raw'].copy(),'log_prob':b['delivered'].copy()},
                     'state_extras':{'truncation':g['truncation'].copy()}})
        self.assertTrue(t.bind_loss_inputs(np,d,b,g,lanes=2,unroll=3))
        d.observation['state'][0,0,0]=-0.
        with self.assertRaises(ValueError):t.bind_loss_inputs(np,d,b,g,lanes=2,unroll=3)
        d.observation['state'][0,0,0]=0.
        d.next_observation['privileged_state'][0,-1,0]=1.
        with self.assertRaises(ValueError):t.bind_loss_inputs(np,d,b,g,lanes=2,unroll=3)

    def test_optimizer_edge_schema_count_and_no_false_commit(self):
        p="['params'].policy";c="['optimizer'][1][0].count";m="['optimizer'][1][0].mu"
        arr=lambda x:np.array([x],np.float32)
        a={p:arr(1),c:np.array(0,np.int32),m:arr(0)}
        b={p:arr(1.25),c:np.array(1,np.int32),m:arr(.1)}
        r=t.bind_optimizer_edge(np,a,b,{p:arr(.5)},{p:arr(.25)})
        self.assertEqual(r['adam_count'],1)
        self.assertEqual(r['parameter_add_max_error'],0)
        self.assertFalse(r['adam_arithmetic_verified'])
        self.assertFalse(r['committed'])
        b[c]=np.array(2,np.int32)
        with self.assertRaises(ValueError):t.bind_optimizer_edge(np,a,b,{p:arr(.5)},{p:arr(.25)})

    def test_optimizer_edge_reject_nonfinite_and_missing_gradient(self):
        p="['params'].policy";c="['optimizer'][1][0].count";m="['optimizer'][1][0].mu"
        arr=lambda x:np.array([x],np.float32)
        a={p:arr(1),c:np.array(0,np.int32),m:arr(0)}
        b={p:arr(1),c:np.array(1,np.int32),m:arr(0)}
        with self.assertRaises(ValueError):t.bind_optimizer_edge(np,a,b,{}, {p:arr(0)})
        with self.assertRaises(ValueError):t.bind_optimizer_edge(np,a,b,{p:arr(np.inf)},{p:arr(0)})

    def test_actual_transaction_hard_held(self):
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._candidate_rollout(None,None,None,None,None,None,None,None,None,
                root=None,rollout_path=None,manifest_receipt=None,model=None,limits=None,
                journal=None,local_rollout=0)
