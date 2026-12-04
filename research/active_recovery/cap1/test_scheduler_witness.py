import unittest
import jax
import jax.numpy as jnp
from .adapters import protected_reference, same_values


def info(age=0,count=0,target=12,direction=0,phase=0,disabled=0,boundary=False):
    return dict(rng=jax.random.PRNGKey(41),steps=jnp.int32(0 if boundary else age+1),
        m463_age=jnp.int32(age),m463_push_count=jnp.int32(count),m463_next=jnp.int32(target),
        m463_direction=jnp.int32(direction),m463_phase_target=jnp.int32(phase),m463_no_push=jnp.int32(disabled))


class Tests(unittest.TestCase):
    def ref(self,x,phase=0,support=0,p=.25):
        return protected_reference(jnp,jax.random,x,jnp.int32(phase),jnp.int32(support),.20,.60,p)
    def test_boundary_draws(self):
        x=info(age=90,count=2,target=99,boundary=True);r=self.ref(x)
        keys=jax.random.split(x['rng'],8)
        self.assertTrue(jnp.all(r[0]==keys[0]));self.assertEqual(int(r[1]),int(jax.random.randint(keys[4],(),12,344)))
        self.assertEqual(bool(r[2]),bool(jax.random.bernoulli(keys[1],.20)))
        self.assertEqual(int(r[3]),int(jax.random.randint(keys[2],(),0,6)));self.assertEqual(int(r[4]),int(jax.random.randint(keys[3],(),0,3)))
        self.assertFalse(r[5]);self.assertEqual(int(r[10]),0)
    def test_first_phase_and_fallback(self):
        self.assertFalse(self.ref(info(age=12,phase=2),phase=1)[5])
        self.assertFalse(self.ref(info(age=19,phase=2),phase=1)[5])
        r=self.ref(info(age=20,phase=2),phase=1,p=1.)
        self.assertTrue(r[5]);self.assertFalse(r[-1]);self.assertEqual(int(r[9]),20+int(r[7]));self.assertEqual(int(r[10]),1)
        r=self.ref(info(age=12),p=0.);self.assertTrue(r[5]);self.assertEqual(int(r[9]),2**30);self.assertEqual(int(r[10]),2)
    def test_repeat_side_and_nominal(self):
        x=info(age=50,count=1,target=50,direction=2,phase=0)
        self.assertFalse(self.ref(x,support=2)[5]);self.assertTrue(self.ref(x,support=1)[-1])
        self.assertTrue(self.ref(info(age=58,count=1,target=50,direction=2),support=2)[-1])
        self.assertFalse(self.ref(info(age=50,count=1,target=50,disabled=1))[5]);self.assertFalse(self.ref(info(age=50,count=2,target=50))[5])
    def test_mismatch_and_jit(self):
        x=info(age=12);r=jax.jit(self.ref)(x);self.assertTrue(same_values(jnp,r,r))
        for i,v in enumerate(r):
            changed=list(r);changed[i]=~v if v.dtype.kind=='b' else v+jnp.ones_like(v)
            self.assertFalse(same_values(jnp,r,changed),i)
        self.assertFalse(same_values(jnp,(jnp.float32(0),),(jnp.float32(-0.),)))
        with self.assertRaises(ValueError):same_values(jnp,(jnp.int32(0),),(jnp.float32(0),))

if __name__=='__main__':unittest.main()
