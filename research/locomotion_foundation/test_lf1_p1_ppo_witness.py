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
        pilot,final=w.schedule(jax,np,key,pilot_held=True)
        self.assertEqual(len(pilot),40)
        self.assertTrue(all(x['indices'].shape==(32,) for x in pilot))
        for i in range(5):
            ids=np.concatenate([r['indices'] for r in pilot[i*8:(i+1)*8]])
            np.testing.assert_array_equal(np.sort(ids),np.arange(256))
        self.assertTrue(w.replay_schedule(jax,np,key,pilot,final,pilot_held=True)['rng_schedule_replayed'])
        with self.assertRaises(ValueError):w.replay_schedule(jax,np,key,pilot,final)
        pilot[3]['indices'][0]=pilot[3]['indices'][1]
        with self.assertRaises(ValueError):w.replay_schedule(jax,np,key,pilot,final,pilot_held=True)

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
        (actual,(am,aw)),grad=w.compiled_gradient(jax,losses,net)(params,norm,data,key)
        self.assertTrue(bool(jp.isfinite(actual)))
        self.assertEqual(set(aw),set(aux))
        self.assertEqual(jax.tree_util.tree_structure(grad),jax.tree_util.tree_structure(params))
        self.assertTrue(all(bool(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(grad)))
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


    def test_selected_rollout_current_actor_critic_gae(self):
        import math
        from .test_lf1_p1 import critic,gae
        weights=critic()
        weights["['normalizer'].mean['state']"]=np.zeros(103,np.float32)
        weights["['normalizer'].std['state']"]=np.ones(103,np.float32)
        sizes=(103,512,256,64,58)
        for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
            pre="['params'].policy['params']['hidden_"+str(i)+"']"
            weights[pre+"['kernel']"]=np.zeros((a,b),np.float32)
            weights[pre+"['bias']"]=np.zeros(b,np.float32)
        b=dict(obs=np.zeros((2,3,103),np.float32),raw=np.zeros((2,3,29),np.float32),
               delivered=np.full((2,3),-20.,np.float32))
        g=gae();n=2;t=3
        density=np.float32(-29*(.5*math.log(2*math.pi)+math.log(math.log(2)+.001)))
        z=np.zeros((t,n),np.float32)
        aux={k:z.copy() for k in ('baseline','vs','raw_advantages','advantages','rewards',
                                      'truncation','termination')}
        aux.update(logits=np.zeros((t,n,58),np.float32),bootstrap=np.zeros(n,np.float32),
                   target_logp=z+density,behavior_logp=b['delivered'].T.copy(),
                   ratio=np.exp(z+density-b['delivered'].T))
        lim=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,
                 critic_abs=1e-4,gae_abs=1e-4,euler_abs=1e-6)
        ids=np.array([1,0],np.int32)
        result=w.replay_minibatch(np,aux,weights,b,g,ids,lim,unroll=3)
        self.assertTrue(result['existing_numerical_limits_pass'])
        with self.assertRaisesRegex(ValueError,'pilot minibatch shape'):
            w.replay_minibatch(np,aux,weights,b,g,ids,lim,unroll=3,pilot_held=True)
        self.assertFalse(result['current_weights_bound'])
        self.assertFalse(result['committed'])
        aux['target_logp'][0,0]+=.01
        self.assertFalse(w.replay_minibatch(np,aux,weights,b,g,ids,lim,unroll=3)['existing_numerical_limits_pass'])
        aux['behavior_logp'][0,0]+=1.
        with self.assertRaises(ValueError):w.replay_minibatch(np,aux,weights,b,g,ids,lim,unroll=3)
        with self.assertRaises(ValueError):w.replay_minibatch(np,aux,weights,b,g,np.array([0,0]),lim,unroll=3)

    def test_gradient_helper_has_no_optimizer_call(self):
        import ast,inspect
        tree=ast.parse(inspect.getsource(w.gradient_witness)+ '\n'+inspect.getsource(w.compiled_gradient))
        attrs={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
        self.assertIn('value_and_grad',attrs)
        self.assertFalse(attrs&{'update','apply_updates'})
