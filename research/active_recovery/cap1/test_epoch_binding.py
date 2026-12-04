import unittest
from typing import NamedTuple
import numpy as np
import jax.numpy as jnp
from .epoch_binding import enter_epoch,legacy_state,legacy_carry,legacy_metrics,half1_checks
from .rollout_binding import Sidecar
from .core import lane_plan,physical_gates
from . import census

class State(NamedTuple):
    done: object
    info: dict
    obs: object
    def replace(self,**kw): return self._replace(**kw)

class Tests(unittest.TestCase):
    def setUp(self):
        self.env=State(jnp.zeros((1,8192)),{'rng':jnp.arange(16384).reshape(1,8192,2)},jnp.ones((1,8192,3)))
        c=census.initial();self.side=Sidecar(jnp.int32(7),jnp.ones(67),jnp.int32(0),c,c,jnp.ones(6,jnp.int32),jnp.int32(0),jnp.zeros((2048,2),jnp.bool_))
    def second(self):
        s=census.initial();counts=s.counts.at[:,0,0].set(1).at[:,0,1].set(1).at[:,0,6].set(1)
        s=s._replace(first_motion=jnp.zeros(512,jnp.int32),first_status=jnp.ones(512,jnp.int32),first_reached=jnp.ones(512,bool),counts=counts)
        return self.side._replace(rollouts=jnp.int32(19),epoch_started=jnp.int32(1),first_epoch=s)
    def test_first(self):
        e,s,r=enter_epoch(self.env,self.side,lambda _:self.fail('early guard'))
        self.assertEqual(int(s.epoch_started),1);self.assertIsNone(r);self.assertEqual(int(e.info['cap1_learning'].sum()),512)
        np.testing.assert_array_equal(e.info['cap1_lane'][0],np.arange(8192));np.testing.assert_array_equal(e.info['cap1_episode'],np.full((1,8192),-1))
        old=legacy_state(e);self.assertEqual(set(old.info),{'rng'});np.testing.assert_array_equal(old.info['rng'],self.env.info['rng']);np.testing.assert_array_equal(old.obs,self.env.obs)
        self.assertEqual(set(legacy_metrics({'cap1_a':1,'lc_a':2})),{'lc_a'});self.assertEqual(legacy_carry((3,e,4,s))[0],3)
    def test_second(self):
        start=self.second();e,s,r=enter_epoch(self.env,start,lambda _:True)
        np.testing.assert_array_equal(s.tiers,[2,1,1,1,1,1]);np.testing.assert_array_equal(e.info['cap1_tiers'][0,0],s.tiers);self.assertEqual(int(s.head),7);self.assertEqual(int(s.rollouts),19);self.assertEqual(int(s.epoch_started),2)
        self.assertEqual(int(r['assigned'][:,0].sum()),374)
        _,s,_=enter_epoch(self.env,start,lambda _:False);np.testing.assert_array_equal(s.tiers,np.ones(6))
    def test_reentry_and_schema(self):
        e,s,_=enter_epoch(self.env,self.side,lambda _:True)
        with self.assertRaises(ValueError): enter_epoch(self.env,s,lambda _:True)
        with self.assertRaises(ValueError): enter_epoch(e,self.side,lambda _:True)
        with self.assertRaises(ValueError): enter_epoch(self.env,self.side,None)
        with self.assertRaises(ValueError): enter_epoch(self.env,self.second(),lambda _:1)
        with self.assertRaises(ValueError): legacy_state(self.env)
    def rows(self):
        i=dict(iarl3_eligible=450000,iarl3_unsafe_eligible=270000,iarl3_cycle_starts=6500,iarl3_confirmed=3500,iarl3_cycle_safe=1,iarl3_positive_transfer=1,iarl3_bad=0,iarl3_forbidden=0,iarl3_rejected=0,iarl3_rejected_bad_rows=0,iarl3_test=1)
        l=dict(lc_safety_eligible_2=250000,lc_native_first_1_count=5500,lc_pending_test=1)
        b={}
        for kind,name in ((1,'first'),(2,'repeat')):
            for (lo,hi),v in zip(((0,32),(33,239),(240,308),(309,348),(349,639)),(2,6,2,0,0)):b[f'm463_h4_age_{kind}_{lo}_{hi}_per_rollout']=v
            b[f'm463_h4_{name}_events_per_rollout']=10
        return [dict(index=j,rollouts=n,passed=True,iarl3=dict(i),lc=dict(l),broad=dict(b),dcr={'nonzero_consumed':250},clear={'nonzero_consumed':250}) for j,n in enumerate((5,5,5,4),1)]
    def guard(self,r,p=True):
        calls=[]
        ok,checks=half1_checks(r,{},prefix_validator=lambda x:calls.append(x),epoch_validator=lambda x,y:calls.append(y),half_nonzero=lambda:('test','pending_test'),physical_gates=physical_gates,protected_ok=p)
        self.assertEqual(len(calls),2)
        return ok,checks
    def test_half1(self):
        r=self.rows();ok,c=self.guard(r);self.assertTrue(ok);self.assertFalse(self.guard(r,False)[0]);r[0]['iarl3']['iarl3_cycle_safe']=0;r[0]['iarl3']['iarl3_positive_transfer']=0;self.assertFalse(self.guard(r)[1]['rac_safe_half_1'])
    def test_half1_partition(self):
        r=self.rows();r[0]['broad']['m463_h4_first_events_per_rollout']=11
        with self.assertRaises(ValueError):self.guard(r)
        r=self.rows();r[0]['passed']=False
        with self.assertRaises(ValueError):self.guard(r)

if __name__=='__main__':unittest.main()
