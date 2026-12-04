import unittest
from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
from .rollout_binding import calibration, row_mask, FLAGS
from .projection import _project, OLD_HOLD, HOLD, OLD_UPDATE

# Scaffold of exact LC generator anchors. Does not execute generated training.
SOURCE='def train(\n    r12_abort_fn=None,\n):\n'+OLD_HOLD+'''  training_walltime=0
  def training_step(carry):
    training_state, state, key = carry
'''+OLD_UPDATE+'''    return (new_training_state, state, new_key), metrics
  def h4_chunk(training_state, state, key, chunk_rollouts):
    (carry,failed), metrics = jax.lax.scan(
        r12_scan, ((training_state,state,key),jnp.asarray(False)),(),length=chunk_rollouts)
    reduced = jax.tree_util.tree_map(jnp.mean,metrics)
    for k,v in metrics.items():
      if k.startswith(('iarl3_','lc_')):
        reduced[k] = v
      elif k.startswith(('r12_','ptr_')):
        reduced[k] = jnp.sum(v,axis=0)
    return carry, metrics
  h4_chunk = jax.pmap(h4_chunk, axis_name=_PMAP_AXIS_NAME, static_broadcasted_argnums=(3,))
  def training_epoch_with_timing(training_state,env_state,key):
    nonlocal training_walltime
    carry = (training_state, env_state, key)
    for idx in range(4):
      h4x_audit_fn('chunk_before', index=idx+1, carry=carry)
      carry,metrics=h4_chunk(*carry,5)
      iarl_rollouts={k:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith(('iarl3_','lc_'))}
      if float(metrics['r12_chunk_failed']) != 0.:
        if r12_abort_fn is not None:
          r12_abort_fn(idx+1,carry,metrics)
      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)
      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], {**metrics,**iarl_rollouts})
    training_state, env_state, _ = _strip_weak_type(carry)
'''

class Tests(unittest.TestCase):
    def test_projection(self):
        p=_project(SOURCE)
        self.assertEqual(p.count(HOLD),1);self.assertNotIn(OLD_HOLD,p)
        self.assertIn('cap_out,cap_sidecar_next,metrics,cap_receipt=cap1_stage(',p)
        self.assertIn('_, cap_host_sidecar = _strip_weak_type(carry)',p)
        self.assertIn('static_broadcasted_argnums=(4,)',p)
        self.assertIn("if k.startswith(('iarl3_','lc_','cap1_')):",p)
        self.assertIn("{**cap_legacy_metrics(metrics),**iarl_rollouts}",p)
        self.assertIn("status='STOP'",p);self.assertIn("status='COMMITTED'",p)
        self.assertIn("experience=cap_experience",p)
        for k in ('grad_cosine','policy_kl','kl_rows'):
            self.assertIn('cap1_mb_'+k,p)
        self.assertIn("elif carry is not cap_raw_carry:",p)
        self.assertIn("h4x_audit_fn('chunk_before', index=idx+1, carry=cap_legacy_view)",p)
        self.assertIn("h4x_audit_fn('chunk_after', index=idx+1, carry=cap_legacy_view",p)
        self.assertIn("reduced.update({k:v for k,v in metrics.items() if k.startswith('cap1_x_')})",p)
    def test_anchor_reject(self):
        with self.assertRaises(ValueError):_project(SOURCE.replace(OLD_UPDATE,'    pass\n'))
        with self.assertRaises(ValueError):_project(SOURCE+OLD_HOLD)
    def test_calibration(self):
        o=jnp.zeros((3,103));n=jnp.stack([jnp.zeros(103),jnp.full(103,2.),jnp.full(103,jnp.nan)])
        scale,ok=calibration(o,n,jnp.array([True,True,False]));self.assertTrue(ok)
        np.testing.assert_array_equal(scale,np.ones(67))
    def test_calibration_floor_and_reject(self):
        o=jnp.zeros((2,103));m=jnp.ones(2,bool)
        scale,ok=calibration(o,o,m);self.assertTrue(ok);np.testing.assert_array_equal(scale,jnp.full(67,1e-6))
        self.assertFalse(calibration(o,o,~m)[1]);self.assertFalse(calibration(o,o.at[0,0].set(jnp.nan),m)[1])
    def test_row_mask(self):
        shape=(8192,32);o=np.broadcast_to(np.zeros(103,np.float32),shape+(103,));a=np.broadcast_to(np.zeros(29,np.float32),shape+(29,))
        flags={k:np.zeros(shape,np.int32) for k in (*FLAGS,'truncation')}
        for i,k in enumerate(flags):flags[k][i,0]=1
        d=np.ones(shape,np.float32);d[20,0]=0
        data=SimpleNamespace(observation={'state':o},next_observation={'state':o},action=a,discount=d,extras={'state_extras':flags})
        mask,ok=row_mask(data);self.assertTrue(ok);self.assertEqual(int(mask.sum()),8192*32-len(flags)-1)
        flags['m463_event'][0,0]=2;self.assertFalse(row_mask(data)[1])

if __name__=='__main__':unittest.main()
