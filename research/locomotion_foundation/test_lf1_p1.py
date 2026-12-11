"""LF1-P1 host/array tests. No simulator, learner execution or optimizer update."""
import ast
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from . import lf1_p1 as p


def critic():
    w={"['normalizer'].mean['privileged_state']":np.zeros(216,np.float32),
       "['normalizer'].std['privileged_state']":np.ones(216,np.float32)}
    sizes=(216,256,256,256,256,1)
    for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
        key="['params'].value['params']['hidden_"+str(i)+"']"
        w[key+"['kernel']"]=np.zeros((a,b),np.float32)
        w[key+"['bias']"]=np.zeros(b,np.float32)
    return w


def gae():
    return dict(obs=np.zeros((2,3,216),np.float32),last_obs=np.zeros((2,216),np.float32),
                reward=np.zeros((2,3),np.float32),discount=np.ones((2,3),np.float32),
                truncation=np.zeros((2,3),np.float32),values=np.zeros((2,3),np.float32),
                bootstrap=np.zeros(2,np.float32),vs=np.zeros((2,3),np.float32),
                advantages=np.zeros((2,3),np.float32))


def physical(tick=499,episode=7):
    n=2;z=lambda *s:np.zeros((n,*s),np.float32);i=lambda *s:np.zeros((n,*s),np.int32)
    a={k:i() for k in ('lf0_kind','lf0_slot','lf0_tick','lf0_episode','lf0_successor_episode','lf0_successor_tick')}
    a.update(lf0_tick=i()+tick,lf0_episode=i()+episode,lf0_successor_episode=i()+episode,
             lf0_successor_tick=i()+((tick+1)%500),discount=z()+1,reward=z(),truncation=z(),
             count=i()+10,finite=np.ones(n,bool),lf0_valid=np.ones(n,bool))
    for k in ('lf0_closed','lf0_terminal'):a[k]=np.zeros(n,bool)
    for k in ('lf0_command','lf0_next_command','lf0_successor_command','actor_command','critic_command','next_actor_command','next_critic_command'):a[k]=z(3)
    for k in ('lf0_load_bw','slip'):a[k]=z(2)
    for k in ('lf0_contact_state','lf0_contact_active_count','lf0_contact_proof_count','lf0_contact_approach_count'):a[k]=i(2)
    for k in ('ctrl','lf0_target'):a[k]=z(29)
    for k in ('qpos','qvel','requested_force','actuator_force','joint_applied_force','transmission_force',*p.AXES):a['endpoint_'+k]=z(29)
    for k in p.AXES:a['max_'+k]=z(29);a['count_'+k]=i(29)
    for k in p.CONTACTS:a[k]=i()
    anchor=dict(kind=i(),slot=i(),tick=i()+tick,episode=i()+episode,command=z(3),known=np.ones(n,bool))
    rows=[dict(control_range=[-1.,1.],joint_range=[-1.,1.],actuator_force_range=[-1.,1.],
               joint_force_range=[-1.,1.],actuator_force_limited=True) for _ in range(29)]
    return a,anchor,rows


class LF1P1Test(unittest.TestCase):
    def test_all_lane_gae_and_boundary(self):
        w=critic();g=gae();lim=dict(critic_abs=1e-4,gae_abs=1e-4)
        g['reward'][0,-1]=1.
        g['discount'][0,-1]=0.
        # Independent closed-form nonzero reward, terminal bootstrap mask.
        g['vs'][0]=[.1*(.98*.95)**2,.1*.98*.95,.1]
        g['advantages'][0]=[.98*g['vs'][0,1],.98*g['vs'][0,2],.1]
        r=p.replay_gae(np,w,g,2,3,lim)
        self.assertTrue(r['pass_gate']);self.assertEqual(r['rows'],6)
        g['vs'][1,1]=.001
        self.assertEqual(p.replay_gae(np,w,g,2,3,lim)['failed_lanes'],[1])
        g['truncation'][1,0]=1
        with self.assertRaises(ValueError):p.replay_gae(np,w,g,2,3,lim)

    def test_critic_independent_nonzero_and_tamper(self):
        w=critic();g=gae();lim=dict(critic_abs=1e-4,gae_abs=1e-4)
        w["['params'].value['params']['hidden_4']['bias']"][0]=.25
        self.assertTrue(np.all(p.critic_reference(np,w,g['obs'])==.25))
        self.assertFalse(p.replay_gae(np,w,g,2,3,lim)['pass_gate'])
        w["['normalizer'].std['privileged_state']"][0]=0
        with self.assertRaises(ValueError):p.critic_reference(np,w,g['obs'])

    def test_continuation_refresh_without_reset(self):
        a,anchor,rows=physical()
        end,r=p.read_tick(np,a,anchor,rows,2)
        self.assertTrue(np.all(end['episode']==7));self.assertTrue(np.all(end['tick']==0))
        self.assertFalse(end['known'].any());self.assertEqual(r['reset_count'],0)
        b,_,_=physical(0,7)
        b['lf0_slot'][1]=1
        for k in ('lf0_command','lf0_next_command','lf0_successor_command','actor_command','critic_command','next_actor_command','next_critic_command'):
            b[k][1,0]=.1
        # Refresh selects a different legitimate command: previous successor
        # must already have carried that exact command, never silently replace it.
        with self.assertRaises(ValueError):p.read_tick(np,b,end,rows,2)

    def test_continuation_terminal_and_tamper(self):
        a,anchor,rows=physical(33,9)
        a['lf0_closed'][0]=a['lf0_terminal'][0]=True
        a['discount'][0]=0.;a['lf0_successor_episode'][0]=10;a['lf0_successor_tick'][0]=0
        end,r=p.read_tick(np,a,anchor,rows,2)
        self.assertEqual(end['episode'].tolist(),[10,9]);self.assertEqual(r['reset_count'],1)
        a['lf0_successor_episode'][0]=9
        with self.assertRaises(ValueError):p.read_tick(np,a,anchor,rows,2)

    def test_physical_excess_is_not_measurement_failure(self):
        a,anchor,rows=physical(15)
        a['endpoint_qpos'][0,0]=1.2
        a['endpoint_joint_excess'][0,0]=np.float32(1.2)-np.float32(1.)
        a['max_joint_excess'][0,0]=.25;a['count_joint_excess'][0,0]=2
        _,r=p.read_tick(np,a,anchor,rows,2)
        self.assertEqual(r['excess_substep_axis_counts']['joint_excess'],2)
        self.assertEqual(r['range_max_error'],0.)
        a['count_joint_excess'][0,0]=0
        with self.assertRaises(ValueError):p.read_tick(np,a,anchor,rows,2)

    def test_operation_partial_and_no_extra_reset(self):
        b=lambda k,n:dict(edge='begin',kind=k,n=n)
        e=lambda k,n:dict(edge='end',kind=k,n=n)
        r=p.operation_report(1,[b('reset',p.LANES),e('reset',p.LANES),b('control',p.LANES)],[],complete=False)
        self.assertEqual(r['charged']['control'],p.LANES);self.assertEqual(r['completed']['control'],0)
        self.assertEqual(r['pending'],('control',p.LANES))
        with self.assertRaises(ValueError):p.operation_report(2,[b('reset',p.LANES)],[],complete=False)
        with self.assertRaises(ValueError):p.operation_report(2,[b('control',p.LANES),e('control',p.LANES),b('reset',1)],[0],complete=False)

    def test_operation_complete_block_counts(self):
        ev=[dict(edge=edge,kind='control',n=p.LANES) for _ in range(p.ROLLOUTS*p.UNROLL) for edge in ('begin','end')]
        r=p.operation_report(2,ev,[0]*(p.ROLLOUTS*p.UNROLL),complete=True)
        self.assertEqual(r['completed']['control'],9961472)
        self.assertEqual(r['integrations_completed'],99614720)
        self.assertEqual(r['forwards_completed'],109576192)
        self.assertFalse(r['committed'])
        with self.assertRaises(ValueError):p.operation_report(2,ev[:-1],[0]*(p.ROLLOUTS*p.UNROLL),complete=True)

    def test_gait_bilateral_alternation_and_unsupported(self):
        rows=[]
        for t in range(500):
            l,r=((1.,0.) if t%20<10 else (0.,1.))
            if 40<=t<45:l=r=0.
            if t==100:l=r=1.
            rows.append((l,r,0.,0.,[0. if t<250 else .1]*29))
        result=p.gait_diagnostics(rows)
        self.assertEqual(result['longest_unsupported_ticks'],5)
        self.assertGreater(result['alternating_touchdowns'],0)
        self.assertGreater(result['single_support_by_foot'][0],0)
        self.assertGreater(result['single_support_by_foot'][1],0)
        self.assertAlmostEqual(result['peak_target_rate_rad_s'],5.)
        self.assertFalse(result['thresholds_approved'])

    def test_cast_witness_does_not_suppress(self):
        x=np.asarray([1.,1e40,np.nan],np.float64)
        r=p.cast_witness(np,x,np.float32,active=True)
        self.assertEqual((r['outside'],r['nonfinite']),(1,1));self.assertFalse(r['valid'])
        self.assertTrue(p.cast_witness(np,x,np.float32,active=False)['valid'])
        self.assertEqual(x[1],1e40)

    def test_exact_limits_and_held_authority(self):
        lim=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,critic_abs=1e-4,gae_abs=1e-4,euler_abs=1e-6)
        p.exact_limits(lim)
        lim['logprob_abs']=1e-3
        with self.assertRaises(ValueError):p.exact_limits(lim)
        r=p.held_admission()
        self.assertFalse(r['runtime_authorized']);self.assertFalse(r['production_admission'])
        self.assertEqual(r['optimizer_updates'],0)

    def test_audit_only_source_has_no_optimizer_update(self):
        root=Path(__file__).parent
        source=(root/'lf1_p1_learner.py').read_text()
        tree=ast.parse(source)
        calls={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
        self.assertFalse(calls&{'update','apply_updates','value_and_grad'})
        self.assertIn('capture(state,env,data,behavior,matched',source)
        self.assertIn('native_gae(jax,jp,network,losses,state,data)',source)
        self.assertNotIn('qualification_only and',source)
        compile((root/'lf1_p1.py').read_bytes(),str(root/'lf1_p1.py'),'exec')

    def test_packet_exclusive_typed_readback(self):
        # Existing pinned JAX test bootstrap has run before this module.
        import jax
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'x.leaf';value=dict(a=np.arange(9,dtype=np.float32))
            receipt=p.packet_write(path,jax,np,value,65536)
            np.testing.assert_array_equal(p.packet_read(path,np,receipt,65536)['a'],value['a'])
            with self.assertRaises(FileExistsError):p.packet_write(path,jax,np,value,65536)
            raw=path.read_bytes();path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            with self.assertRaises(ValueError):p.packet_read(path,np,receipt,65536)
