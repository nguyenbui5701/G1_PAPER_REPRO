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
    def test_native_policy_observation(self):
        from types import SimpleNamespace
        from actor import native_policy_observation
        norm=SimpleNamespace(mean={'state':jnp.ones(103),'privileged_state':jnp.arange(7,dtype=jnp.float32)},
                             std={'state':jnp.ones(103),'privileged_state':jnp.ones(7)})
        state=jnp.zeros((2,3,103),jnp.float32)
        full=jax.jit(lambda x:native_policy_observation(norm,x))(state)
        self.assertEqual(set(full),set(norm.mean))
        self.assertEqual(full['privileged_state'].shape,(2,3,7))
        np.testing.assert_array_equal(full['state'],state)
        np.testing.assert_array_equal(full['privileged_state'],np.broadcast_to(np.arange(7),(2,3,7)))
        def strict(obs):
            return jax.tree_util.tree_map(lambda x,m,v:(x-m)/v,obs,norm.mean,norm.std)
        with self.assertRaises(ValueError):strict({'state':state})
        np.testing.assert_array_equal(strict(full)['privileged_state'],np.zeros((2,3,7)))
        with self.assertRaisesRegex(ValueError,'CAP1_POLICY_OBS_STATE'):
            native_policy_observation(norm,state[...,:102])
        with self.assertRaisesRegex(ValueError,'CAP1_POLICY_OBS_TREE'):
            native_policy_observation(SimpleNamespace(mean={'state':jnp.ones(103)},std=norm.std),state)
    def test_source_rejection(self):
        import actor
        with self.assertRaises(ValueError):verify_source(actor)

if __name__=='__main__':unittest.main()
