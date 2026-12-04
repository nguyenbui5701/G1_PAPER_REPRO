import unittest
import jax
import jax.numpy as jnp
import numpy as np
from .learning import init_head, combine, update_minibatch, gather_rows, auxiliary, stage_lc_minibatch

class FixtureOptimizer:
    """Synthetic arithmetic only, not Brax/Optax or PPO training."""
    def init(self,p): return jnp.int32(0)
    def update(self,g,s,p=None): return jax.tree.map(lambda x:-.01*x,g),s+1

def apply(p,u): return jax.tree.map(lambda x,y:x+y,p,u)
def get(p): return p['hidden']
def put(p,h): return dict(p,hidden=h)
def latent(h,o): return jnp.tanh(o@h)
def kl(old,new,o,v):
    # Synthetic witness only; actual Gaussian math tested separately.
    return jnp.float32(.25),jnp.sum(v if v.ndim==1 else jnp.any(v,axis=1),dtype=jnp.int32),jnp.asarray(True)

class Tests(unittest.TestCase):
    def setUp(self):
        self.opt=FixtureOptimizer(); self.head=init_head(self.opt)
        self.p=dict(hidden=jnp.full((103,64),.01),output=jnp.ones((64,58)),critic=jnp.ones(2))
        self.g=jax.tree.map(jnp.ones_like,self.p)
        self.obs=jnp.ones((2,103));self.a=jnp.full((2,29),.2);self.n=self.obs+.1
        self.valid=jnp.array([True,False]);self.scale=jnp.ones(67)
    def run_update(self,enabled=True,ok=True,kl_fn=kl):
        return update_minibatch(self.p,jnp.int32(0),self.head,ppo_grad=self.g,ppo_metrics={'loss':jnp.float32(1)},obs=self.obs,action=self.a,next_obs=self.n,valid=self.valid,scale=self.scale,enabled=jnp.asarray(enabled),provenance_ok=jnp.asarray(ok),shared_get=get,shared_put=put,latent_fn=latent,ppo_optimizer=self.opt,head_optimizer=self.opt,apply_updates=apply,policy_kl_fn=kl_fn)
    def test_active(self):
        p,o,h,m=self.run_update(); self.assertTrue(m['cap1_commit']);self.assertTrue(m['cap1_aux_active']);self.assertEqual(int(o),1);self.assertEqual(int(h.count),1)
        ref=apply(self.p,jax.tree.map(lambda x:-.01*x,self.g))
        np.testing.assert_array_equal(p['critic'],ref['critic']);np.testing.assert_array_equal(p['output'],ref['output']); self.assertFalse(np.array_equal(p['hidden'],ref['hidden']))
    def test_diagnostic_reject(self):
        p,o,h,m=self.run_update(kl_fn=lambda *args:(jnp.float32(0),jnp.int32(1),jnp.asarray(False)))
        self.assertFalse(m['cap1_commit']);self.assertEqual(int(o),0);self.assertEqual(int(h.count),0)
        for x,y in zip(jax.tree.leaves(p),jax.tree.leaves(self.p)):np.testing.assert_array_equal(x,y)
    def test_diagnostic_metrics(self):
        m=self.run_update()[3];self.assertEqual(int(m['cap1_kl_rows']),1);self.assertEqual(float(m['cap1_policy_kl']),.25)
        self.assertLessEqual(abs(float(m['cap1_grad_cosine'])),1.)
        m=self.run_update(False)[3];self.assertEqual(int(m['cap1_kl_rows']),0);self.assertEqual(float(m['cap1_policy_kl']),0.);self.assertEqual(float(m['cap1_grad_cosine']),0.)
    def test_real_diagnostic_bridge(self):
        from .diagnostics import policy_displacement
        from .test_diagnostics import Distribution
        def policy(p,o):return latent(p['hidden'],o)@p['output']
        def measure(old,new,o,v):return policy_displacement(old,new,o,v,policy,Distribution())
        p,o,h,m=self.run_update(kl_fn=measure)
        self.assertTrue(m['cap1_commit']);self.assertGreater(float(m['cap1_policy_kl']),0.)
        expected=measure(self.p,p,self.obs,self.valid)
        np.testing.assert_allclose(m['cap1_policy_kl'],expected[0],rtol=2e-6)
        self.assertEqual(int(m['cap1_kl_rows']),int(expected[1]))
    def test_disabled(self):
        p,o,h,m=self.run_update(False);self.assertTrue(m['cap1_commit']);self.assertEqual(int(h.count),0);self.assertEqual(int(o),1)
        for x,y in zip(jax.tree.leaves(p),jax.tree.leaves(apply(self.p,jax.tree.map(lambda x:-.01*x,self.g)))):np.testing.assert_array_equal(x,y)
    def test_reject(self):
        p,o,h,m=self.run_update(ok=False);self.assertFalse(m['cap1_commit']);self.assertEqual(int(o),0);self.assertEqual(int(h.count),0)
        for x,y in zip(jax.tree.leaves(p),jax.tree.leaves(self.p)):np.testing.assert_array_equal(x,y)
    def test_invalid(self):
        self.obs=self.obs.at[0,0].set(jnp.nan);self.assertFalse(self.run_update()[3]['cap1_commit'])
    def test_mask(self):
        ref=self.run_update();self.obs=self.obs.at[1,0].set(jnp.nan);self.a=self.a.at[1,0].set(jnp.nan);self.n=self.n.at[1,0].set(jnp.nan)
        got=self.run_update();self.assertTrue(got[3]['cap1_commit']);np.testing.assert_array_equal(ref[0]['hidden'],got[0]['hidden'])
    def test_empty(self):
        self.valid=jnp.zeros(2,dtype=bool);p,o,h,m=self.run_update();self.assertTrue(m['cap1_commit']);self.assertEqual(int(h.count),0)
    def test_cap(self):
        p=(jnp.array([3.,4.]),);a=(jnp.array([-30.,-40.]),);out,s=combine(p,a,jnp.asarray(True));self.assertAlmostEqual(float(s[2]),.01,places=6);self.assertAlmostEqual(float(s[3]),.5,places=6)
    def test_gather(self):
        o=jnp.broadcast_to(jnp.arange(1024)[:,None,None],(1024,32,103));a=jnp.zeros((1024,32,29));m=jnp.ones((1024,32),bool);sel=jnp.zeros(1024,bool).at[7].set(True).at[100].set(True)
        x,_,_,v,ok=gather_rows(o,a,o,m,sel);self.assertTrue(ok);self.assertEqual(int(v.sum()),64);self.assertEqual(int(x[0,0,0]),7);self.assertEqual(int(x[1,0,0]),100);self.assertFalse(gather_rows(o,a,o,m,jnp.ones(1024,bool))[-1])
    def test_detached_action(self):
        f=lambda a:auxiliary(self.p['hidden'],self.head.params,self.obs,a,self.n,self.valid,self.scale,latent)[0]
        np.testing.assert_array_equal(jax.grad(f)(self.a),np.zeros_like(self.a))

    def test_stage_bridge(self):
        from types import SimpleNamespace
        o=jnp.zeros((1024,32,103));a=jnp.zeros((1024,32,29))
        data=SimpleNamespace(observation={'state':o},action=a,next_observation={'state':o})
        key=jax.random.PRNGKey(12); key_next,key_loss=jax.random.split(key)
        def pgrad(p,n,d,k):
            np.testing.assert_array_equal(k,key_loss)
            return (jnp.float32(1),{'loss':jnp.float32(1)}),self.g
        kw=dict(loss_and_pgrad=pgrad,row_valid=jnp.ones((1024,32),bool),selected=jnp.zeros(1024,bool),scale=self.scale,enabled=jnp.asarray(False),shared_get=get,shared_put=put,latent_apply=lambda h,n,x:latent(h,x),ppo_optimizer=self.opt,head_optimizer=self.opt,apply_updates=apply,policy_kl_fn=lambda old,new,n,o,v:kl(old,new,o,v))
        carry=(jnp.int32(0),self.p,key,self.head)
        got,met=stage_lc_minibatch(carry,data,None,provenance_ok=jnp.asarray(True),**kw)
        self.assertTrue(met['cap1_commit']);np.testing.assert_array_equal(got[2],key_next)
        got,met=stage_lc_minibatch(carry,data,None,provenance_ok=jnp.asarray(False),**kw)
        self.assertFalse(met['cap1_commit']);np.testing.assert_array_equal(got[2],key)

if __name__=='__main__': unittest.main()
