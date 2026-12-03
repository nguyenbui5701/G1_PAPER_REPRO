import unittest
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from transaction import Snapshot,stage_rollout

class Training(NamedTuple):
    optimizer_state: object
    params: object
    normalizer_params: object
    env_steps: object
    def replace(self,**kw): return self._replace(**kw)

class Tests(unittest.TestCase):
    def setUp(self):
        self.before=Snapshot(Training(jnp.int32(0),jnp.int32(0),jnp.int32(5),jnp.int32(100)),jnp.int32(7),jax.random.PRNGKey(10),jnp.int32(0),jnp.ones(67))
        self.data=jnp.broadcast_to(jnp.arange(8192,dtype=jnp.int32)[:,None],(8192,32))
        self.mask=(self.data%2)==0; self.selected=jnp.arange(8192)<128
        self.key=jax.random.PRNGKey(91)
    def run_stage(self, fail=-1, valid=True, calibrating=False, wrong_selection=False):
        def mb(c,data,norm,*,row_valid,selected,scale,enabled,provenance_ok):
            opt,params,key,head=c
            ok=(opt!=fail)&jnp.all(row_valid==((data%2)==0))&jnp.all(selected==(data[:,0]<128))&(norm==6)&provenance_ok
            return (opt+1,params+2,jax.random.split(key)[0],head+enabled.astype(jnp.int32)),dict(cap1_commit=ok,rows=jnp.sum(row_valid&selected[:,None]),key=key)
        return stage_rollout(self.before,data=self.data,row_valid=self.mask,selected=self.selected,expected_selected=jnp.roll(self.selected,1) if wrong_selection else self.selected,key_sgd=self.key,next_key=jax.random.PRNGKey(11),next_environment=jnp.int32(8),next_env_steps=jnp.int32(100+8192*32),next_scale=jnp.full(67,2.) if calibrating else self.before.scale,valid=jnp.asarray(valid),normalize=lambda n,d:n+1,minibatch=mb,enabled=jnp.asarray(not calibrating),calibrating=jnp.asarray(calibrating))
    def test_commit(self):
        out,m,r=self.run_stage();self.assertTrue(r['cap1_rollout_commit']);self.assertEqual(int(out.training.optimizer_state),40);self.assertEqual(int(out.head),40);self.assertEqual(int(out.training.params),80);self.assertEqual(int(out.training.normalizer_params),6);self.assertEqual(int(out.environment),8);self.assertEqual(int(out.training.env_steps),262244);self.assertEqual(int(m['rows'].sum()),5*64*32);np.testing.assert_array_equal(out.scale,self.before.scale)
    def test_original_keys(self):
        _,m,_=self.run_stage();k=self.key
        for i in range(5):
            k,_,g=jax.random.split(k,3)
            for j in range(8):
                np.testing.assert_array_equal(m['key'][i,j],g);g=jax.random.split(g)[0]
    def assert_reject(self,out,m,r,n,fail):
        self.assertFalse(r['cap1_rollout_commit']);self.assertEqual(int(r['cap1_attempted_minibatches']),n);self.assertEqual(int(r['cap1_first_failed_minibatch']),fail);self.assertEqual(int(r['cap1_committed_minibatches']),0)
        for x,y in zip(jax.tree_util.tree_leaves(out),jax.tree_util.tree_leaves(self.before)):np.testing.assert_array_equal(x,y)
        for x in jax.tree_util.tree_leaves(m):self.assertFalse(np.any(x))
    def test_mid_failure(self):self.assert_reject(*self.run_stage(fail=13),14,13)
    def test_last_failure(self):self.assert_reject(*self.run_stage(fail=39),40,39)
    def test_pre_reject(self):self.assert_reject(*self.run_stage(valid=False),0,-1)
    def test_calibration(self):
        out,_,r=self.run_stage(calibrating=True);self.assertTrue(r['cap1_rollout_commit']);self.assertEqual(int(out.head),0);np.testing.assert_array_equal(out.scale,jnp.full(67,2.))
    def test_wrong_selection(self):self.assert_reject(*self.run_stage(wrong_selection=True),0,-1)
    def test_bad_mask(self):
        self.mask=~self.mask;self.assert_reject(*self.run_stage(),1,0)

if __name__=='__main__': unittest.main()
