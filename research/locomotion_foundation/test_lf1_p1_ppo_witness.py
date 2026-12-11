"""CPU pure-array PPO witness regressions, ZERO optimizer updates."""
import unittest
import numpy as np
from . import lf1_p1_ppo_witness as w

class LF1PPOWitnessTest(unittest.TestCase):
    def test_exact_production_schedule(self):
        import jax
        key=jax.random.PRNGKey(123)
        rows,end=w.schedule(jax,np,key)
        self.assertEqual(len(rows),40)
        for i in range(5):
            ids=np.concatenate([r['indices'] for r in rows[i*8:(i+1)*8]])
            np.testing.assert_array_equal(np.sort(ids),np.arange(8192))
        self.assertTrue(w.replay_schedule(jax,np,key,rows,end)['rng_schedule_replayed'])
        rows[3]['indices'][0]=rows[3]['indices'][1]
        with self.assertRaises(ValueError):w.replay_schedule(jax,np,key,rows,end)

    def test_schedule_key_and_order_tamper(self):
        import jax
        key=jax.random.PRNGKey(7)
        rows,end=w.schedule(jax,np,key)
        rows[0]['loss_key'][0]^=np.uint32(1)
        with self.assertRaises(ValueError):w.replay_schedule(jax,np,key,rows,end)
        rows,end=w.schedule(jax,np,key)
        with self.assertRaises(ValueError):w.replay_schedule(jax,np,key,rows,end^np.uint32(1))
        with self.assertRaises(ValueError):w.replay_schedule(jax,np,key,rows[:-1],end)

    def test_exact_pinned_loss_projection_and_time_first_witness(self):
        import jax
        import jax.numpy as jp
        from types import SimpleNamespace as NS
        from brax.training import types
        from brax.training.agents.ppo import losses
        # Nonzero rewards/critic, actual pinned objective, fake small networks
        # only; no optimizer, native model, or production gradient.
        params=losses.PPONetworkParams(policy=jp.float32(.1),value=jp.float32(.2))
        obs=jp.arange(6,dtype=jp.float32).reshape(2,3,1)*.1
        nxt=obs+.1
        reward=jp.ones((2,3),jp.float32)
        disc=jp.asarray([[1,1,0],[1,1,0]],jp.float32)
        tr=jp.asarray([[0,0,0],[0,0,1]],jp.float32)
        raw=jp.zeros((2,3,29),jp.float32)
        data=types.Transition(obs,raw,reward,disc,nxt,
                {'state_extras':{'truncation':tr},'policy_extras':{'raw_action':raw,'log_prob':jp.zeros((2,3),jp.float32)}})
        def actor(n,p,o):return jp.broadcast_to(o*p+n,o.shape[:-1]+(58,))
        def critic(n,p,o):return (o[...,0]+n)*p
        dist=NS(log_prob=lambda logits,raw:logits[...,0],
                entropy=lambda logits,key:jp.ones(logits.shape[:-1],jp.float32))
        net=NS(policy_network=NS(apply=actor),value_network=NS(apply=critic),parametric_action_distribution=dist)
        key=jax.random.PRNGKey(1)
        norm=jp.float32(.3)
        ref,rm=losses.compute_ppo_loss(params,norm,data,key,net,**w.PPO)
        f=w.project_loss(losses)
        val,(metrics,aux)=f(params,norm,data,key,net,**w.PPO)
        np.testing.assert_array_equal(val,ref)
        self.assertEqual(set(metrics),set(rm))
        for k in rm:np.testing.assert_array_equal(metrics[k],rm[k])
        np.testing.assert_array_equal(aux['truncation'],tr.T)
        np.testing.assert_array_equal(aux['baseline'],critic(norm,params.value,obs).T)
        np.testing.assert_array_equal(aux['ratio'],jp.exp(aux['target_logp']-aux['behavior_logp']))
        self.assertEqual(w.check_witness(np,aux,lanes=2,unroll=3)['rows'],6)
        old=f(params,jp.float32(0),data,key,net,**w.PPO)[1][1]
        self.assertFalse(np.array_equal(old['baseline'],aux['baseline']))
        self.assertFalse(np.array_equal(old['ratio'],aux['ratio']))
        aux['ratio']=jp.full((3,2),jp.inf,jp.float32)
        with self.assertRaises(ValueError):w.check_witness(np,aux,lanes=2,unroll=3)

    def test_reject_modified_loss_callable(self):
        from types import SimpleNamespace
        from brax.training.agents.ppo import losses
        # No monkeypatch of installed module.
        fake=SimpleNamespace(compute_ppo_loss=lambda *a:None)
        with self.assertRaises((ValueError,TypeError)):w.project_loss(fake)
