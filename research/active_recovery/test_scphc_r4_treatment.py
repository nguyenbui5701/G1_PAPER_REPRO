import unittest
import numpy as np
try:
    from . import scphc_r4_treatment as t
except ImportError:
    import scphc_r4_treatment as t

class TestApprovedTreatment(unittest.TestCase):
    def fixture(self,n=16):
        return [np.full(n,2,np.int32),np.full(n,5,np.int32),np.ones(n,np.int32),np.ones(n,bool),np.full(n,500,np.int32),np.zeros(n,np.float32),np.zeros((16,2),np.int32)]
    def runq(self,x,tick=0):
        import jax
        import jax.numpy as xp
        with jax.default_device(jax.devices('cpu')[0]):
            q=jax.jit(lambda *a:t.quota_step(jax,xp,*a[:-1],tick=a[-1]))(*map(xp.asarray,x),xp.int32(tick))
            return jax.device_get(q)
    def test_parity(self):
        q=self.runq(self.fixture());self.assertFalse(q['bad']);self.assertEqual(np.flatnonzero(q['variant']).tolist(),[14,15]);self.assertEqual(q['counts'][2:4].tolist(),[[8,1],[8,1]])
    def test_prefix_random_replay(self):
        rng=np.random.default_rng(73); x=self.fixture(256)
        x[0][::3]=3;x[1][::3]=7;x[2][:]=rng.integers(0,6,256);x[3][:]=rng.random(256)<.8
        x[4][:]=rng.integers(430,501,256);x[5][:]=rng.random(256,dtype=np.float32)
        for k in range(5):
            q=self.runq(x,k);self.assertFalse(q['bad']);v,c=t.replay_tick(*x,k);np.testing.assert_array_equal(q['variant'],v);np.testing.assert_array_equal(q['counts'],c);x[-1]=q['counts']
    def test_no_queue_of_rejected_candidates(self):
        x=self.fixture(32);x[5][14:]=.9
        q=self.runq(x);self.assertEqual(np.count_nonzero(q['variant']),0)
        x[5][30:]=0.;q=self.runq(x);self.assertEqual(np.flatnonzero(q['variant']).tolist(),[30,31])
    def test_protected_and_temporal(self):
        for level in (4,5):
            x=self.fixture();x[2][:]=level;self.assertEqual(self.runq(x)['counts'].sum(),0)
        x=self.fixture();self.assertEqual(np.count_nonzero(self.runq(x,161)['variant']),2);self.assertEqual(np.count_nonzero(self.runq(x,162)['variant']),0)
        x[4][:]=446;self.assertEqual(self.runq(x)['counts'].sum(),0)
    def test_invalid_no_credit(self):
        x=self.fixture();x[-1][0]=[0,1];q=self.runq(x);self.assertTrue(q['bad']);self.assertEqual(q['variant'].sum(),0);np.testing.assert_array_equal(q['counts'],x[-1])
        x=self.fixture();x[5][0]=np.nan;self.assertTrue(self.runq(x)['bad'])
    def test_rng_domain(self):
        import jax
        import jax.numpy as xp
        keys=jax.random.split(jax.random.PRNGKey(1),16);d=t.variant_draws(jax,xp,keys)
        for k,v in zip(keys,d):
            ks=jax.random.split(k,8)[1];self.assertEqual(float(v),float(jax.random.uniform(jax.random.fold_in(ks,34073),(),dtype=xp.float32)))
    def test_latch_and_protection(self):
        import jax.numpy as xp
        x=self.fixture(2);p,m,l,b=map(xp.asarray,x[:4]);cmd=xp.array([[0.,.35,0.],[0.,.35,0.]],xp.float32);o=xp.zeros((2,12),xp.float32).at[:,9:12].set(cmd);obs=dict(state=o,privileged_state=o)
        q=t.command_binding(xp,cmd,obs,p,m,l,b,xp.array([12,0],xp.int32),xp.zeros(2,xp.int32));self.assertFalse(q['bad']);self.assertAlmostEqual(float(q['command'][0,1]),.175);np.testing.assert_array_equal(q['obs']['state'][:,9:12],q['command'])
        z=t.command_binding(xp,q['command'],q['obs'],p,m,l,xp.zeros(2,bool),xp.zeros(2,xp.int32),q['variant']);np.testing.assert_array_equal(z['variant'],[12,0]);np.testing.assert_array_equal(z['command'],q['command'])
        z=t.command_binding(xp,cmd,obs,p,m,l,b,xp.array([13,0],xp.int32),q['variant']);self.assertTrue(z['bad']);np.testing.assert_array_equal(z['command'],cmd)
    def test_direction(self):
        import jax.numpy as xp
        ids=xp.array([12,12,14,14,13],xp.int32);vy=xp.asarray([[.1]*10,[.01]*10,[-.15]*10,[.15]*10,[.2]*10],xp.float32)
        np.testing.assert_array_equal(t.direction_preview(xp,ids,vy),[True,False,True,False,False])
        vy=vy.at[0].set(xp.array([1.]+[0.]*9,xp.float32));self.assertFalse(bool(t.direction_preview(xp,ids,vy)[0]))

    def test_partition_excludes_bridge(self):
        import jax
        import jax.numpy as xp
        i=xp.int32
        fields=('ext_pre_profile','ext_pre_motion','sc3_pre_level','sc3_pre_half','sc3_pre_outcome','sc3_post_outcome','h4_boundary','m463_event','ext_pre_count','m463_direction')
        x={k:xp.zeros((2,2),i) for k in fields}
        for k,value in zip(fields[:4],(2,5,1,1)):x[k]=xp.full((2,2),value,i)
        x['h4_boundary']=x['h4_boundary'].at[:,0].set(1);x['m463_event']=x['m463_event'].at[:,1].set(1)
        x['m463_direction']=x['m463_direction'].at[:,1].set(2)
        ids=xp.array([[0,0],[12,12]],i);all_counts=xp.zeros((288,9),i).at[62,0:2].set(2)
        fn=jax.jit(lambda rows,v,c:t.compact_partition(xp,rows,v,c))
        q=fn(x,ids,all_counts);self.assertFalse(q['bad']);self.assertEqual(int(q['original_counts'].sum()),2);self.assertEqual(int(q['variant_counts'].sum()),2)
        self.assertEqual(int(q['original_events'].sum()),1);self.assertEqual(int(q['variant_events'].sum()),1)
        z=fn(x,ids.at[1,1].set(13),all_counts);self.assertTrue(z['bad']);self.assertEqual(int(z['original_events'].sum()),0)
        self.assertTrue(fn(x,ids,all_counts.at[62,0].add(1))['bad'])

if __name__=='__main__':unittest.main()
