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


    def test_adam_reference_clipped_and_moment_tamper(self):
        p="['params'].policy";prefix="['optimizer'][1][0]"
        c=prefix+'.count';m=prefix+'.mu.policy';v=prefix+'.nu.policy'
        arr=lambda x:np.array([x],np.float32)
        before={p:arr(1),c:np.array(0,np.int32),m:arr(0),v:arr(0)}
        after={p:arr(.9999),c:np.array(1,np.int32),m:arr(.1),v:arr(.001)}
        result=t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)})
        self.assertEqual(result['clip_scale'],.5)
        self.assertLess(result['max_abs_errors']['mu'],1e-7)
        self.assertIsNone(result['independent_numeric_gate'])
        self.assertFalse(result['adam_arithmetic_verified'])
        after[m]=arr(.4)
        self.assertGreater(t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)})['max_abs_errors']['mu'],.29)
        after[v]=arr(-1)
        with self.assertRaises(ValueError):t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)})

    def test_loss_reference_reports_normalized_advantage_and_ratio_tamper(self):
        z=np.zeros((2,2),np.float32)
        w=dict(raw_advantages=z.copy(),advantages=z.copy(),target_logp=z.copy(),
               behavior_logp=z.copy(),ratio=z+1,vs=z.copy(),baseline=z.copy())
        metrics={"['metrics']['"+k+"']":np.array(0,np.float32)
                 for k in ('policy_loss','v_loss','entropy_loss','total_loss')}
        r=t.loss_reference(np,w,metrics)
        self.assertEqual(r['ratio_max_error'],0)
        self.assertEqual(r['advantage_max_error'],0)
        w['ratio'][0,0]=2
        w['advantages'][0,0]=1
        r=t.loss_reference(np,w,metrics)
        self.assertEqual(r['ratio_max_error'],1)
        self.assertEqual(r['advantage_max_error'],1)
        self.assertIsNone(r['independent_numeric_gate'])

    def test_block_hard_held_before_collection(self):
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._candidate_block(None,None,None,None,None,None,None,None,root=None,
                header=None,audit_rollout=None,collect=None,model=None,limits=None,operation_events=None)

    def test_block_inventory_reject_missing(self):
        import tempfile
        from pathlib import Path
        self.assertEqual(len(t.block_inventory()),80)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'block artifact inventory'):
                t.read_block_candidate(None,np,Path(d),None,None,None,None)
