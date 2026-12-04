import unittest
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from . import diagnostics as d


class Distribution:
    def create_dist(self,p):
        m,s=jnp.split(p,2,axis=-1)
        return SimpleNamespace(loc=m,scale=jax.nn.softplus(s)+.001)


def policy(p,o):
    return jnp.concatenate((jnp.broadcast_to(o[:,:1]*p,(len(o),29)),jnp.zeros((len(o),29))),axis=-1)


class Tests(unittest.TestCase):
    def test_cosine(self):
        p=(jnp.array([3.,4.]),);pn=jnp.float32(5)
        for a,an,want in [(p,pn,1),((-p[0],),pn,-1),((jnp.array([-4.,3.]),),pn,0),((jnp.zeros(2),),jnp.float32(0),0)]:
            x,ok=jax.jit(d.cosine)(p,a,pn,an);self.assertTrue(ok);self.assertAlmostEqual(float(x),want,places=6)
    def test_cosine_large_and_bad(self):
        p=(jnp.array([1e30]),)
        x,ok=d.cosine(p,p,jnp.float32(1e30),jnp.float32(1e30));self.assertTrue(ok);self.assertEqual(float(x),1.)
        self.assertFalse(d.cosine(p,p,jnp.float32(float('inf')),jnp.float32(1e30))[1])
    def test_gaussian_formula(self):
        rng=np.random.default_rng(42);m0,m1=[rng.normal(size=(4,29)).astype(np.float32) for _ in range(2)];s0,s1=[np.exp(rng.normal(size=(4,29))).astype(np.float32) for _ in range(2)]
        a=SimpleNamespace(loc=jnp.array(m0),scale=jnp.array(s0));b=SimpleNamespace(loc=jnp.array(m1),scale=jnp.array(s1));v=jnp.array([True,False,True,True]);m,n,ok=d.normal_kl(a,b,v)
        x,y,u,w=[z.astype(np.float64) for z in (m0,m1,s0,s1)];ref=(np.log(w/u)+(u*u+(x-y)**2)/(2*w*w)-.5).sum(axis=-1)
        self.assertTrue(ok);self.assertEqual(int(n),3);np.testing.assert_allclose(m,ref[[0,2,3]].mean(),rtol=2e-6)
        self.assertEqual(float(d.normal_kl(a,a,v)[0]),0.)
        self.assertNotAlmostEqual(float(m),float(d.normal_kl(b,a,v)[0]),places=4)
    def test_first_valid_jit(self):
        obs=jnp.zeros((128,32,103),jnp.float32).at[0,3,0].set(2).at[0,4,0].set(99).at[1,17,0].set(4).at[2,:,0].set(jnp.nan)
        valid=jnp.zeros((128,32),bool).at[0,3:5].set(True).at[1,17].set(True)
        f=jax.jit(lambda a,b,o,v:d.policy_displacement(a,b,o,v,policy,Distribution()))
        m,n,ok=f(jnp.float32(1),jnp.float32(2),obs,valid);self.assertTrue(ok);self.assertEqual(int(n),2)
        ref=29*.5*10/(float(jax.nn.softplus(0.))+.001)**2;np.testing.assert_allclose(m,ref,rtol=2e-6)
        m,n,ok=f(jnp.float32(1),jnp.float32(1),obs,valid);self.assertEqual(float(m),0.);self.assertTrue(ok)
        m,n,ok=f(jnp.float32(1),jnp.float32(2),obs,jnp.zeros_like(valid));self.assertEqual(int(n),0);self.assertEqual(float(m),0.);self.assertTrue(ok)
        self.assertFalse(f(jnp.float32(1),jnp.float32(2),obs,valid.at[2,0].set(True))[2])
    def test_no_gradient(self):
        o=jnp.ones((2,103),jnp.float32);v=jnp.ones(2,bool)
        f=lambda x:d.policy_displacement(jnp.float32(1),x,o,v,policy,Distribution())[0]
        self.assertEqual(float(jax.grad(f)(jnp.float32(2))),0.)
    def test_bad_scale(self):
        a=SimpleNamespace(loc=jnp.zeros((2,29)),scale=jnp.ones((2,29)));b=SimpleNamespace(loc=a.loc,scale=a.scale.at[0,0].set(0.))
        self.assertFalse(d.normal_kl(a,b,jnp.ones(2,bool))[2]);self.assertTrue(d.normal_kl(a,b,jnp.array([False,True]))[2])

if __name__=='__main__':unittest.main()
