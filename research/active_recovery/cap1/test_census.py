import unittest
import jax
import jax.numpy as jnp
import numpy as np
from .census import *


def row(age, **kw):
    b=age==0
    fields=dict(boundary=b,assigned=b,nominal=False,event=False,repeat=False,terminal=False,timeout=False,changed=False,unsafe=False,eligible=True,complete=False,completion_bad=False,motion=0,actor_motion=0,assign_motion=0,age=age)
    fields.update(kw)
    return Rows(*(jnp.array([v]) for v in fields.values()))


def run(rows,s=None):
    s=initial(1) if s is None else s
    for r in rows:s,_=tick(s,r)
    return s

class Tests(unittest.TestCase):
    def test_success_and_no_refill(self):
        s=run([row(0),row(1,event=True),row(2),row(3,complete=True)])
        self.assertEqual(int(s.first_status[0]),SUCCESS);self.assertTrue(s.first_reached[0]);self.assertFalse(s.bad)
        s=run([row(0),row(1,event=True,unsafe=True)],s)
        self.assertEqual(int(s.first_status[0]),SUCCESS);self.assertEqual(int(s.counts[0,0,UNSAFE]),1)
    def test_event_unsafe_over_completion(self):
        s=run([row(0),row(1,event=True,unsafe=True,complete=True)])
        self.assertEqual(int(s.first_status[0]),UNSAFE)
    def test_preterminal(self):
        s=run([row(0),row(1,terminal=True,unsafe=True)])
        self.assertEqual(int(s.first_status[0]),NOT_REACHED);self.assertTrue(s.first_preterminal[0]);self.assertFalse(s.first_reached[0])
    def test_censor_and_reached(self):
        s=run([row(0),row(1,changed=True),row(2,event=True)])
        self.assertEqual(int(s.first_status[0]),CENSORED);self.assertTrue(s.first_reached[0])
        s=run([row(0),row(1,event=True),row(2,eligible=False)])
        self.assertEqual(int(s.first_status[0]),CENSORED)
    def test_horizon_and_epoch_close(self):
        s=run([row(0),row(1,event=True)])
        self.assertEqual(int(close(s).first_status[0]),CENSORED)
        s=run([row(i) for i in range(2,102)],s);self.assertEqual(int(s.first_status[0]),INCOMPLETE)
        self.assertEqual(int(close(run([row(0)])).first_status[0]),NOT_REACHED)
    def test_nominal_gap_and_repeat(self):
        s=run([row(0,assigned=False,nominal=True),row(1,nominal=True)])
        self.assertEqual(int(s.counts[0,0,8]),1);self.assertEqual(int(s.first_motion[0]),-1)
        self.assertTrue(run([row(0),row(2)]).bad);self.assertTrue(run([row(0),row(1,event=True,repeat=True)]).bad)
    def test_mastery_groups(self):
        s=initial(50);g=jnp.arange(50)%2
        counts=s.counts.at[:,0,0].set(1).at[:,0,1].set(1).at[:,0,6].set(1)
        s=s._replace(first_motion=jnp.zeros(50,jnp.int32),first_status=jnp.ones(50,jnp.int32),first_reached=jnp.ones(50,bool),counts=counts)
        tiers,report=mastery(s,g,jnp.asarray(True));np.testing.assert_array_equal(tiers,[2,1,1,1,1,1]);self.assertTrue(report['conserved'])
        np.testing.assert_array_equal(mastery(s,g,jnp.asarray(False))[0],np.ones(6))
        s=s._replace(first_reached=s.first_reached.at[:8].set(False));self.assertEqual(int(mastery(s,g,jnp.asarray(True))[0][0]),1)
    def test_jit_scan(self):
        rs=[row(0),row(1,event=True),row(2),row(3,complete=True)]+[row(i) for i in range(4,32)]
        rows=jax.tree_util.tree_map(lambda *v:jnp.stack(v),*rs)
        s=jax.jit(scan)(initial(1),rows,jnp.asarray(True));self.assertFalse(s.bad);self.assertEqual(int(s.first_status[0]),SUCCESS)

    def test_source_projection(self):
        from types import SimpleNamespace
        shape=(8192,32); z=np.zeros(shape,np.int32)
        flags={k:z.copy() for k in ('h4_boundary','h4_assigned','m463_no_push','m463_event','m463_repeat','h4_source_terminal','r12_timeout','truncation','h4_changed','h4_refresh','h4_command_mismatch','h4_motion','h4_actor_motion','h4_assign_motion','h4_age','r12_joint_excess','r12_ctrl_excess','r12_force_excess','r12_foot_foot')}
        flags['r12_ctrl_excess'][1,0]=1
        o={'eligible':z.copy(),'attain':z.copy(),'close_reason':z.copy()}
        o['attain'][1,1]=4;o['close_reason'][1,1]=7
        data=SimpleNamespace(extras={'state_extras':flags})
        rows,ok=project(data,(o,),jnp.array([1]));self.assertTrue(ok);self.assertTrue(rows.unsafe[0,0]);self.assertTrue(rows.complete[1,0]);self.assertFalse(rows.completion_bad[1,0])
        o['close_reason'][1,1]=0;self.assertTrue(project(data,(o,),jnp.array([1]))[0].completion_bad[1,0])
        flags['m463_event'][1,0]=2;self.assertFalse(project(data,(o,),jnp.array([1]))[1])
    def test_lane_witness(self):
        from types import SimpleNamespace
        ids=jnp.arange(512);roles=jnp.arange(8192)<512;tiers=jnp.ones(6,jnp.int32)
        x=dict(cap1_lane=jnp.arange(8192),cap1_learning=roles,cap1_epoch=jnp.ones(8192,jnp.int32),cap1_episode=jnp.full(8192,-1),cap1_tier=jnp.zeros(8192,jnp.int32),cap1_bad=jnp.zeros(8192,bool),cap1_checked=jnp.zeros(8192,jnp.int32),cap1_tiers=jnp.broadcast_to(tiers,(8192,6)))
        y=dict(x,cap1_episode=jnp.zeros(8192,jnp.int32),cap1_tier=jnp.ones(8192,jnp.int32),cap1_checked=32*(~roles).astype(jnp.int32))
        b=jnp.zeros((8192,32),jnp.int32).at[:,0].set(1);m=jnp.zeros_like(b)
        data=SimpleNamespace(extras={'state_extras':{'h4_boundary':b,'h4_motion':m}})
        before=SimpleNamespace(info=x);after=SimpleNamespace(info=y)
        self.assertTrue(lane_witness(before,after,data,ids,roles,1,tiers))
        y['cap1_episode']=y['cap1_episode'].at[1].set(1);self.assertFalse(lane_witness(before,after,data,ids,roles,1,tiers))

if __name__=='__main__':unittest.main()
