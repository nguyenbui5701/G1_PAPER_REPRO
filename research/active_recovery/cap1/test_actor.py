import unittest
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from actor import shared_get,shared_put,SHAPES,NAMES,verify_source

class Params(NamedTuple):
    policy: object
    value: object
    def replace(self,**kw): return self._replace(**kw)

class Tests(unittest.TestCase):
    def setUp(self):
        self.p=Params({'params':{n:{'kernel':jnp.zeros(s,jnp.float32),'bias':jnp.zeros(s[1],jnp.float32)} for n,s in zip(NAMES,SHAPES)}},jnp.ones(2))
    def test_shared_only(self):
        shared=shared_get(self.p); self.assertEqual(len(shared),3)
        out=shared_put(self.p,jax.tree_util.tree_map(lambda x:x+1,shared));self.assertEqual(jax.tree_util.tree_structure(self.p),jax.tree_util.tree_structure(out))
        for n in NAMES[:3]:self.assertTrue(np.all(out.policy['params'][n]['kernel']==1))
        self.assertIs(out.policy['params'][NAMES[-1]],self.p.policy['params'][NAMES[-1]]);self.assertIs(out.value,self.p.value)
    def test_wrong_tree(self):
        with self.assertRaises(ValueError):shared_get(Params({'params':{}},self.p.value))
        with self.assertRaises(ValueError):shared_put(self.p,shared_get(self.p)[:2])
    def test_source_rejection(self):
        import actor
        with self.assertRaises(ValueError):verify_source(actor)

if __name__=='__main__':unittest.main()
