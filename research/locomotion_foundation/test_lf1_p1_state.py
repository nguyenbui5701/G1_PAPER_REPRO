"""Held state-edge regressions using actual typed packet serialization."""
import unittest
import numpy as np
from . import lf1_p1_state as s
from .fullstate import leaf_packet

class LF1StateTest(unittest.TestCase):
    def fixture(self,mutation=None):
        import jax
        def state(r,env,key):
            return dict(params={'p':np.array([0.,1.],np.float32)},
                        optimizer={'m':np.zeros(2,np.float32)},
                        normalizer={'mean':np.zeros(2,np.float32)},
                        environment={'q':np.array([env],np.float32)},
                        collector_key=np.array([key,2],np.uint32),
                        sgd_key=np.array([3,4],np.uint32),
                        rollouts=r,env_steps=r*s.ROWS,optimizer_updates=r*s.UPDATES)
        b,c,a=state(0,0,1),state(0,1,2),state(1,1,2)
        a['params']['p'][1]=2.
        a['optimizer']['m'][1]=1.
        w=dict(params=b['params'].copy(),normalizer=b['normalizer'].copy())
        if mutation:mutation(b,c,a,w)
        raw=[leaf_packet(jax,np,v,65536) for v in (b,c,a,w)]
        return raw,dict(zip(('before','collected','after','weights'),map(s.sha,raw)))
    def test_actual_typed_state_edges(self):
        raw,h=self.fixture()
        result=s.bind_rollout(np,*raw,rollout=0,expected=h)
        self.assertTrue(result['typed_state_edges_verified'])
        self.assertFalse(result['fullstate_parent_bound'])
        self.assertFalse(result['committed'])
    def test_pilot_typed_state_edges_do_not_use_production_counters(self):
        def mutate(b,c,a,w):a['env_steps']=8192
        raw,h=self.fixture(mutate)
        self.assertTrue(s.bind_rollout(np,*raw,rollout=0,expected=h,pilot_held=True)['typed_state_edges_verified'])
        with self.assertRaises(ValueError):s.bind_rollout(np,*raw,rollout=0,expected=h)
        raw,h=self.fixture()
        with self.assertRaises(ValueError):s.bind_rollout(np,*raw,rollout=0,expected=h,pilot_held=True)

    def test_collection_must_not_change_optimizer_or_weights(self):
        for name in ('params','optimizer','normalizer','sgd_key'):
            def mutate(b,c,a,w):
                if name=='sgd_key':c[name][0]+=1
                else:next(iter(c[name].values()))[0]=1.
            raw,h=self.fixture(mutate)
            with self.assertRaises(ValueError):s.bind_rollout(np,*raw,rollout=0,expected=h)
    def test_optimizer_must_not_change_environment_or_collector_rng(self):
        for name in ('environment','collector_key'):
            def mutate(b,c,a,w):
                if name=='collector_key':a[name][0]+=1
                else:a[name]['q'][0]+=1.
            raw,h=self.fixture(mutate)
            with self.assertRaises(ValueError):s.bind_rollout(np,*raw,rollout=0,expected=h)
    def test_weight_and_counter_and_signed_zero_tamper(self):
        def weight(b,c,a,w):w['params']['p']=np.array([2.,1.],np.float32)
        def counter(b,c,a,w):a['optimizer_updates']-=1
        def signed(b,c,a,w):c['params']['p'][0]=-0.
        for change in (weight,counter,signed):
            raw,h=self.fixture(change)
            with self.assertRaises(ValueError):s.bind_rollout(np,*raw,rollout=0,expected=h)
        raw,h=self.fixture()
        h['before']='0'*64
        with self.assertRaises(ValueError):s.bind_rollout(np,*raw,rollout=0,expected=h)


    def test_scientific_policy_projection_device_identity(self):
        import jax
        raw,h=self.fixture()
        template=dict(params={'p':jax.ShapeDtypeStruct((2,),np.float32)},
                      normalizer={'mean':jax.ShapeDtypeStruct((2,),np.float32)})
        out=s.restore_policy_projection(jax,np,raw[2],h['after'],1,template,jax.devices('cpu')[0])
        self.assertEqual(set(out),{'params','normalizer'})
        np.testing.assert_array_equal(np.asarray(out['params']['p']),[0.,2.])
        np.testing.assert_array_equal(np.asarray(out['normalizer']['mean']),[0.,0.])
        self.assertEqual(s.sha(raw[2]),h['after'])

    def test_scientific_policy_projection_rejects_schema_and_source(self):
        import jax
        raw,h=self.fixture()
        good=dict(params={'p':jax.ShapeDtypeStruct((2,),np.float32)},
                  normalizer={'mean':jax.ShapeDtypeStruct((2,),np.float32)})
        dev=jax.devices('cpu')[0]
        for bad in (dict(good,params={'p':jax.ShapeDtypeStruct((1,),np.float32)}),
                    dict(good,normalizer={'mean':jax.ShapeDtypeStruct((2,),np.int32)}),
                    dict(good,environment={})):
            with self.assertRaises(ValueError):
                s.restore_policy_projection(jax,np,raw[2],h['after'],1,bad,dev)
        for digest,rollout in (('0'*64,1),(h['after'],0)):
            with self.assertRaises(ValueError):
                s.restore_policy_projection(jax,np,raw[2],digest,rollout,good,dev)


    def test_training_fullstate_exact_device_restore_and_host_counters(self):
        import jax
        raw,h=self.fixture()
        template=dict(params={'p':jax.ShapeDtypeStruct((2,),np.float32)},
                      optimizer={'m':jax.ShapeDtypeStruct((2,),np.float32)},
                      normalizer={'mean':jax.ShapeDtypeStruct((2,),np.float32)},
                      environment={'q':jax.ShapeDtypeStruct((1,),np.float32)},
                      collector_key=jax.ShapeDtypeStruct((2,),np.uint32),
                      sgd_key=jax.ShapeDtypeStruct((2,),np.uint32),
                      rollouts=0,env_steps=0,optimizer_updates=0)
        out=s.restore_training_fullstate(jax,np,raw[2],h['after'],1,template,jax.devices('cpu')[0])
        self.assertEqual(leaf_packet(jax,np,out,s.CAP),raw[2])
        self.assertTrue(all(type(out[k]) is int for k in ('rollouts','env_steps','optimizer_updates')))
        self.assertEqual(out['rollouts'],1)
        self.assertEqual(out['env_steps'],s.ROWS)
        self.assertEqual(out['optimizer_updates'],s.UPDATES)
        for bad in (dict(template,environment={'q':jax.ShapeDtypeStruct((2,),np.float32)}),
                    dict(template,optimizer={'m':jax.ShapeDtypeStruct((2,),np.int32)}),
                    dict(template,rollouts=jax.ShapeDtypeStruct((),np.int32))):
            with self.assertRaises(ValueError):
                s.restore_training_fullstate(jax,np,raw[2],h['after'],1,bad,jax.devices('cpu')[0])
        with self.assertRaises(ValueError):
            s.restore_training_fullstate(jax,np,raw[2],h['after'],0,template,jax.devices('cpu')[0])
