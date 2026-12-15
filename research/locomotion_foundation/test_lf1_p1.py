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

    def test_m37_matched_pair_contract(self):
        from copy import deepcopy
        from .lf1_r4_candidate import WP5_PILOT_SCOPE,wp5_contract,validate_m37_evaluation_pair
        arms=('M37_CORRECTED','LF1_SCRATCH_CORRECTED')
        first=dict(schema=WP5_PILOT_SCOPE,contract=wp5_contract(pilot_native=True),
                   seed=2367729101,optimizer_updates_cap=0,new_training_rows_cap=0,
                   runtime_authorized=False,production_authorized=False,retry_allowed=False,
                   source='a'*40,projection={'binding':'b'*64},
                   evaluation=dict(schema='M37_MATCHED_ZERO_SGD_V1',arm=arms[0],
                       policy_projections={arms[0]:'c'*64,arms[1]:'d'*64},
                       reset_seed=2367729101,policy_seed=2367729102,
                       mode='deterministic',horizon=32))
        second=dict(first,evaluation=dict(first['evaluation'],arm=arms[1]))
        self.assertTrue(validate_m37_evaluation_pair(first,second))
        for kind in ('arm','scope','seed','weights','updates','source','projection'):
            bad=deepcopy(second)
            if kind=='arm':bad['evaluation']['arm']=arms[0]
            elif kind=='scope':bad['evaluation']['mode']='stochastic'
            elif kind=='seed':bad['evaluation']['reset_seed']+=1
            elif kind=='weights':bad['evaluation']['policy_projections'][arms[0]]='e'*64
            elif kind=='updates':bad['optimizer_updates_cap']=1
            elif kind=='source':bad['source']='f'*40
            else:bad['projection']['binding']='f'*64
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                validate_m37_evaluation_pair(first,bad)

    def test_m37_evaluation_elapsed_and_target_summary(self):
        n=3
        count=np.array([10,4,0],np.int32)
        mask=np.arange(10)[None,:]<count[:,None]
        target=np.zeros((n,29),np.float32)
        applied=np.zeros((n,10,29),np.float32)
        applied[0,2,0]=.25
        applied[1,3,0]=.5
        initial=np.zeros((n,29),np.float32);initial[2,0]=.75
        final=np.stack((applied[0,9],applied[1,3],initial[2]))
        q=np.zeros((n,36),np.float32);q[:,3]=1.
        v=np.zeros((n,35),np.float32);v[:,0]=[1.,2.,100.]
        terminal=np.array([False,True,True])
        packet=dict(count=count,terminal_at=np.array([-1,4,0],np.int32),
                    accepted_mask=mask,elapsed_seconds=count.astype(np.float32)*np.float32(.002),
                    lf0_terminal=terminal,lf0_closed=terminal.copy(),
                    lf0_episode=np.array([0,0,1],np.int32),
                    truncation=np.zeros(n,np.float32),discount=(~terminal).astype(np.float32),
                    lf0_valid=np.ones(n,bool),finite=np.ones(n,bool),
                    lf0_target=target,wp5_applied_targets=applied,wp5_initial_ctrl=initial,ctrl=final,
                    lf0_command=np.zeros((n,3),np.float32),lf0_load_bw=np.ones((n,2),np.float32),
                    slip=np.zeros((n,2),np.float32),reward=np.zeros(n,np.float32))
        limits={'reset_quat_error':.00001}
        summary=p.wp5_evaluation_tick_summary(np,packet,q,v,limits)
        self.assertEqual(summary['integrated_substeps'],14)
        self.assertEqual(summary['first_episode_rows'],2)
        self.assertEqual(summary['first_episode_integrated_substeps'],14)
        self.assertEqual(summary['first_episode_terminal_count'],1)
        self.assertEqual(summary['tracking_error_sq_substep_weighted'],[26.,0.,0.])
        self.assertEqual(summary['requested_applied_different_substeps'],2)
        self.assertEqual(summary['zero_duration_terminal_count'],1)
        self.assertEqual(summary['partial_terminal_count'],2)
        self.assertEqual(summary['terminal_count'],2)
        self.assertEqual(summary['reset_count'],2)
        self.assertFalse(summary['scientific_acceptance'])
        from copy import deepcopy
        for kind in ('duration','mask','inactive','endpoint','discount','valid'):
            bad=deepcopy(packet)
            if kind=='duration':bad['elapsed_seconds'][1]=.02
            elif kind=='mask':bad['accepted_mask'][2,0]=True
            elif kind=='inactive':bad['wp5_applied_targets'][2,0,0]=1.
            elif kind=='endpoint':bad['ctrl'][2,0]=0.
            elif kind=='discount':bad['discount'][1]=1.
            else:bad['lf0_valid'][0]=False
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                p.wp5_evaluation_tick_summary(np,bad,q,v,limits)


    def test_m37_exact_legacy_projection_bridge(self):
        import jax
        from flax import serialization
        from copy import deepcopy
        from .lf1_p1_state import _restore_legacy_policy_dict
        saved=dict(params=dict(policy={'kernel':np.array([1.,-0.],np.float32)},
                               value={'bias':np.array([2.],np.float32)}),
                   normalizer={'mean':np.zeros(2,np.float32),'count':np.array(40.,np.float32)})
        template=jax.tree_util.tree_map(lambda x:jax.ShapeDtypeStruct(x.shape,x.dtype),saved)
        device=jax.devices('cpu')[0]
        restored=_restore_legacy_policy_dict(jax,np,serialization,saved,template,device)
        self.assertEqual(np.asarray(restored['params']['policy']['kernel']).tobytes(),
                         saved['params']['policy']['kernel'].tobytes())
        for kind in ('extra','missing','dtype','shape','nonfinite'):
            bad=deepcopy(saved)
            if kind=='extra':bad['params']['policy']['extra']=np.zeros(1,np.float32)
            elif kind=='missing':del bad['params']['value']['bias']
            elif kind=='dtype':bad['params']['policy']['kernel']=np.zeros(2,np.float64)
            elif kind=='shape':bad['params']['policy']['kernel']=np.zeros(3,np.float32)
            else:bad['params']['policy']['kernel'][0]=np.nan
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                _restore_legacy_policy_dict(jax,np,serialization,bad,template,device)

    def test_m37_shared_inference_factory(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .lf1_p1_learner import m37_policy_inference
        network=object();maker=Mock();networks=SimpleNamespace(make_inference_fn=maker)
        projection=dict(params=SimpleNamespace(policy=object()),normalizer=object())
        for deterministic in (True,False):
            m37_policy_inference(network,networks,projection,deterministic=deterministic)
            maker.assert_called_with(network)
            maker.return_value.assert_called_with(
                (projection['normalizer'],projection['params'].policy),deterministic=deterministic)
        with self.assertRaises(ValueError):
            m37_policy_inference(network,networks,projection,deterministic=1)
        with self.assertRaises(ValueError):
            m37_policy_inference(network,networks,dict(projection,optimizer=object()),deterministic=True)


    def test_wp5_assemble_trained_pilot_parent(self):
        import jax
        from .fullstate import leaf_packet
        from .lf1_p1_state import assemble_pilot_parent,CAP,sha,read_state
        from .lf1_p0 import UPDATES
        n=256;plan='ab'*32
        anchors=dict(lf0_assignment={k:np.arange(n,dtype=np.int32) for k in ('kind','slot','tick')},
                     episodes=np.arange(n,dtype=np.int32),command=np.zeros((n,3),np.float32))
        full=dict(anchors,reset_keys=np.zeros((n,2),np.uint32),qpos=np.ones((n,36),np.float32))
        index=dict(anchors,plan_sha256=np.frombuffer(bytes.fromhex(plan),np.uint8),
                   shard_sha256=np.zeros((4,32),np.uint8))
        state=dict(params={'w':np.zeros(2,np.float32)},optimizer={'count':np.array(0,np.int32)},
                   normalizer={'mean':np.zeros(2,np.float32)},environment=full,
                   collector_key=np.array([1,2],np.uint32),sgd_key=np.array([3,4],np.uint32),
                   env_steps=0,optimizer_updates=0,rollouts=0)
        next_state=dict(state,params={'w':np.ones(2,np.float32)},optimizer={'count':np.array(UPDATES,np.int32)},
                        normalizer={'mean':np.ones(2,np.float32)},sgd_key=np.array([5,6],np.uint32),
                        env_steps=8192,optimizer_updates=UPDATES,rollouts=1)
        pack=lambda x:leaf_packet(jax,np,x,CAP)
        recovered=pack(state);indexed=pack(dict(state,environment=index))
        trained=pack(dict(next_state,environment=index))
        def assemble(r,c,a,original=plan):
            receipts={k:dict(bytes=len(v),sha256=sha(v)) for k,v in
                      (('recovered',r),('indexed',c),('trained',a))}
            return assemble_pilot_parent(np,r,c,a,receipts=receipts,original_plan=original)
        full=assemble(recovered,indexed,trained)
        self.assertEqual(full,pack(next_state))
        from .lf1_p1_state import restore_policy_projection
        policy=dict(params=next_state['params'],normalizer=next_state['normalizer'])
        template=jax.tree_util.tree_map(lambda x:jax.ShapeDtypeStruct(x.shape,x.dtype),policy)
        projection=restore_policy_projection(jax,np,full,sha(full),1,template,
                                            jax.devices('cpu')[0],pilot_held=True)
        self.assertEqual(pack(projection),pack(policy))
        for tamper in (dict(next_state,environment=dict(index,episodes=index['episodes']+1)),
                       dict(next_state,environment=index,collector_key=np.array([9,9],np.uint32))):
            with self.assertRaises(ValueError):assemble(recovered,indexed,pack(tamper))
        with self.assertRaises(ValueError):assemble(recovered,indexed,trained,'cd'*32)
        with self.assertRaises(ValueError):
            assemble(pack(dict(state,sgd_key=np.array([9,9],np.uint32))),indexed,trained)
        with self.assertRaises(ValueError):
            assemble(recovered,indexed,pack(dict(next_state,environment=index,rollouts=0)))

    def test_wp5_exact_strided_learner_binding(self):
        from .lf1_p1_state import exact
        # verify_tick consumes [lane, time, ...] leaf slices, not dense rows.
        for width in (None,29,103,216):
            shape=(256,32) if width is None else (256,32,width)
            parent=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
            for shard in range(4):
                for tick in (0,7,31):
                    v=parent[shard*64:(shard+1)*64,tick]
                    self.assertFalse(v.flags.c_contiguous)
                    exact({'v':v},{'v':v.copy()},'WP5 physical learner binding')
                    exact({'v':v.copy()},{'v':v},'reverse layout')
                    bad=v.copy();bad.flat[-1]+=1
                    with self.assertRaises(ValueError):
                        exact({'v':v},{'v':bad},'tamper')
        v=np.zeros((64,32),np.float32)[:,0];bad=v.copy();bad[0]=-0.
        with self.assertRaises(ValueError):exact({'v':v},{'v':bad},'signed zero')
        a=np.array([0x7fc00001,0x7fc00002],np.uint32).view(np.float32)
        exact({'v':a},{'v':a.copy()},'NaN payload')
        with self.assertRaises(ValueError):exact({'v':a},{'v':a[::-1]},'NaN payload tamper')
        for a,b in ((np.zeros((0,2)),np.zeros((0,2))),
                    (np.array(1),np.array(1)),
                    (np.arange(12).reshape(3,4).T,np.arange(12).reshape(3,4).T.copy()),
                    (np.arange(10)[::-1],np.arange(10)[::-1].copy())):
            exact({'v':a},{'v':b},'layout')
        for a,b in ((np.array([1],np.int32),np.array([1],np.float32)),
                    (np.array([1]),np.array([[1]]))):
            with self.assertRaises(ValueError):exact({'v':a},{'v':b},'schema')
        with self.assertRaises(ValueError):
            exact({'v':np.array(1)},{'w':np.array(1)},'inventory')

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
        # A partial control is a true terminal, not a timeout. Later reset
        # rewards cannot propagate into its advantage or value target.
        mixed=gae();mixed['discount'][0,1]=0.;mixed['reward'][0,1]=-.2; mixed['reward'][0,2]=1.
        mixed['vs'][0]=[-.02*.98*.95,-.02,.1]
        mixed['advantages'][0]=[-.02*.98,-.02,.1]
        self.assertTrue(p.replay_gae(np,w,mixed,2,3,lim)['pass_gate'])
        mixed['vs'][0,1]+=.098
        self.assertFalse(p.replay_gae(np,w,mixed,2,3,lim)['pass_gate'])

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

    def test_wp5_projected_tick_target_transport(self):
        # Reuse the existing C1 model fixture and independent reader, no solve.
        from .test_lf1_r4_candidate import model
        from .lf1_r4_candidate import wp4_target
        from types import SimpleNamespace
        import copy
        m=model();a,anchor,_=physical(15)
        action=np.ones((2,29),np.float32)
        q=np.zeros((2,36),np.float32);q[:,3]=1
        v=np.zeros((2,35),np.float32)
        requested=np.full((2,29),.3,np.float32)
        limits=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,
                    critic_abs=1e-4,gae_abs=1e-4,euler_abs=1e-6)
        proposal=wp4_target(np,m,action,requested,q,v,limits,research_batch=True)
        a['lf0_target']=requested.copy();a['ctrl']=proposal['applied'].copy()
        a['endpoint_requested_force']=(75*a['ctrl']).astype(np.float32)
        a['endpoint_actuator_force']=a['endpoint_requested_force'].copy()
        a['endpoint_joint_applied_force']=a['endpoint_requested_force'].copy()
        a['endpoint_transmission_force']=a['endpoint_requested_force'].copy()
        a.update(wp5_start_qpos=q,wp5_start_qvel=v)
        a.update({'wp5_'+k:x for k,x in proposal.items() if isinstance(x,np.ndarray)})
        def review(packet,act=action):
            return p.read_tick(np,packet,anchor,m['rows'],2,
                               projected_model=m,action=act,limits=limits)
        # Capture transport uses the same flat on-disk field inventory.
        ex={k:x[:,None,...] for k,x in a.items() if k in p.META}
        ex['lf0_physical']={'ctrl':a['ctrl'][:,None,:],**{
            k[len('endpoint_'):]:x[:,None,...] for k,x in a.items() if k.startswith('endpoint_')}}
        ex['lf0_substeps']=dict(count=a['count'][:,None],finite=a['finite'][:,None],
            maxima={k:a['max_'+k][:,None,:] for k in p.AXES},
            positive_counts={k:a['count_'+k][:,None,:] for k in p.AXES},
            **{k:a[k][:,None] for k in p.CONTACTS})
        ex['lf0_slip_by_foot']=a['slip'][:,None,:]
        ex['lf0_wp5_target']=dict(start_qpos=q[:,None,:],start_qvel=v[:,None,:],
            proposal={k:x[:,None,:] for k,x in proposal.items() if isinstance(x,np.ndarray)})
        obs={'state':np.zeros((2,1,103),np.float32),'privileged_state':np.zeros((2,1,216),np.float32)}
        data=SimpleNamespace(extras={'state_extras':ex},observation=obs,next_observation=obs,
                             reward=a['reward'][:,None],discount=a['discount'][:,None])
        packet=p.tick_packet(np,data,0,research_projection=True)
        self.assertEqual(set(packet),set(a))
        for k in a:np.testing.assert_array_equal(packet[k],a[k])
        with self.assertRaises(ValueError):p.tick_packet(np,data,0)
        _,report=review(packet)
        self.assertTrue(report['requested_applied_replay'])
        self.assertFalse(report['same_solve_viability_verified'])
        self.assertFalse(report['projection_start_provenance_verified'])
        self.assertFalse(report['runtime_authorized'])
        # A distinct C2 compact packet keeps the original point proposal,
        # but its endpoint is the actual last integrated substep target.
        c2=copy.deepcopy(a)
        sequence=np.repeat(c2['wp5_applied'][:,None,:],10,axis=1)
        sequence[:,5:,:]*=np.float32(.9)
        c2['wp5_applied_targets']=sequence
        c2['ctrl']=sequence[:,-1].copy()
        for key in ('requested_force','actuator_force','joint_applied_force','transmission_force'):
            c2['endpoint_'+key]=(75*c2['ctrl']).astype(np.float32)
        ex['lf0_wp5_target']['applied_targets']=sequence[:,None,:,:]
        ex['lf0_physical']['ctrl']=c2['ctrl'][:,None,:]
        for key in ('requested_force','actuator_force','joint_applied_force','transmission_force'):
            ex['lf0_physical'][key]=c2['endpoint_'+key][:,None,:]
        transported=p.tick_packet(np,data,0,research_projection=True,c2_held=True)
        for key in c2:np.testing.assert_array_equal(transported[key],c2[key])
        _,c2report=p.read_tick(np,transported,anchor,m['rows'],2,projected_model=m,
                              action=action,limits=limits,c2_held=True)
        self.assertFalse(c2report['same_solve_viability_verified'] or c2report['runtime_authorized'])
        with self.assertRaises(ValueError):review(transported)
        with self.assertRaises(ValueError):p.tick_packet(np,data,0,research_projection=True)
        wrong=copy.deepcopy(transported);wrong['wp5_applied_targets'][:,-1,0]+=.01
        with self.assertRaisesRegex(ValueError,'requested/applied target identity'):
            p.read_tick(np,wrong,anchor,m['rows'],2,projected_model=m,action=action,limits=limits,c2_held=True)
        # Mixed-duration compact transport: a true terminal with no Euler
        # keeps initial ctrl; a live lane keeps all ten accepted targets.
        partial=copy.deepcopy(transported)
        n=np.asarray([10,0],np.int32);mask=np.arange(10)[None,:]<n[:,None]
        partial.update(count=n,accepted_mask=mask,terminal_at=np.asarray([-1,0],np.int32),
            elapsed_seconds=n.astype(np.float32)*np.float32(.002),wp5_initial_ctrl=partial['ctrl'].copy())
        partial['wp5_applied_targets'][1]=0
        partial['lf0_closed'][1]=partial['lf0_terminal'][1]=True
        partial['discount'][1]=0;partial['lf0_successor_episode'][1]+=1;partial['lf0_successor_tick'][1]=0
        def partial_review(packet):
            return p.read_tick(np,packet,anchor,m['rows'],2,projected_model=m,action=action,
                limits=limits,c2_held=True,lane_local=True)
        _,report=partial_review(partial)
        self.assertEqual(report['lane_integrations'],10)
        self.assertEqual(report['partial_terminal_count'],1)
        for key in ('discount','elapsed_seconds','wp5_initial_ctrl','accepted_mask'):
            bad=copy.deepcopy(partial);bad[key][1]=1 if key!='accepted_mask' else True
            with self.assertRaises(ValueError):partial_review(bad)
        with self.assertRaises(ValueError):p.read_tick(np,a,anchor,m['rows'],2)
        for key in ('wp5_applied','wp5_start_qpos','wp5_lower','ctrl','lf0_target'):
            bad=copy.deepcopy(a);bad[key][1,-1]+=.01
            with self.assertRaises(ValueError):review(bad)
        bad=copy.deepcopy(a);bad['wp5_lower']=np.concatenate((bad['wp5_lower'],bad['wp5_lower'][:1]))
        with self.assertRaises(ValueError):review(bad)
        bad_action=action.copy();bad_action[1,0]=0
        with self.assertRaises(ValueError):review(a,bad_action)
        # Legacy schema cannot be relabelled as a projected record.
        legacy={k:x for k,x in a.items() if not k.startswith('wp5_')}
        with self.assertRaises(ValueError):review(legacy)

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

    def test_wp5_resident_carry_preserves_collection_order(self):
        import jax,jax.numpy as jp
        from collections import namedtuple
        from types import SimpleNamespace
        from unittest.mock import patch
        from . import lf1_p1_transaction as t
        from .lf1_p1 import META,RESET_FIELDS
        State=namedtuple('State','obs marker')
        Data=namedtuple('Data','reward extras')
        lanes,width,ticks=8,2,3
        carry=dict(state=State(jp.zeros((lanes,2),jp.float32),
                               jp.arange(lanes,dtype=jp.int32)),
                   episode=jp.arange(lanes,dtype=jp.int32))
        def policy(obs,key):
            a=jax.random.uniform(key,(lanes,29),dtype=jp.float32)
            return a,dict(marker=obs[:,0])
        def step(incoming,sampled,source,*,evidence,stream_tick):
            _,draw=jax.random.split(source)
            action,extra=sampled(incoming['state'].obs,draw)
            state=incoming['state']
            successor=dict(incoming,state=State(state.obs+action[:,:2],
                                                state.marker+1))
            z=jp.zeros((width,1),jp.float32)
            ex={k:z for k in set(META)|set(RESET_FIELDS.values())|
                {'lf0_physical','lf0_slip_by_foot','lf0_wp5_target'}}
            ex['lf0_substeps']=dict(count=z,trace=z)
            data=Data(action[:,0:1],dict(state_extras=ex,
                       policy_extras=dict(marker=extra['marker'][:,None])))
            return successor,data,jp.ones((width,1),jp.bool_)
        def run(resident):
            r=t.WP5Rollout.__new__(t.WP5Rollout)
            r.jax,r.jp,r.np=jax,jp,np
            r.lanes,r.size,r.pilot_native=lanes,width,resident
            r.parts=[(SimpleNamespace(failed=False,pending=None),None,step)
                     for _ in range(lanes//width)]
            r.check_deadline=lambda:None
            r.check_resources=lambda:None
            return r._collect(carry,policy,jax.random.PRNGKey(17))
        with patch.object(t,'UNROLL',ticks):
            old,new=run(False),run(True)
        self.assertEqual(old[2].shape,(lanes,ticks))
        self.assertEqual(t.pack(jax,np,old),t.pack(jax,np,new))

    def test_wp5_lossless_optimizer_witness_and_prefetch(self):
        import jax,jax.numpy as jp
        from .fullstate import leaf_packet
        from .lf1_p1_transaction import pack
        from .lf1_p1_chain import (encode_wp5_packet,read_wp5_packet,write_packet,PACKET_CAP)
        # Deliberate repeated payload, signed zero and Python scalar metadata.
        data=np.zeros((32,32,58),np.float32);data.flat[0]=-0.
        value=dict(logits=jax.device_put(data),same=jax.device_put(data),
                   mask=jp.ones((32,32),jp.bool_),counter=40)
        raw=leaf_packet(jax,np,value,PACKET_CAP)
        self.assertEqual(pack(jax,np,value,PACKET_CAP),raw)
        stored=encode_wp5_packet(raw,PACKET_CAP)
        self.assertLess(len(stored),len(raw))
        with tempfile.TemporaryDirectory() as d:
            for name,payload in (('raw',raw),('compact',stored)):
                path=Path(d)/name
                receipt=write_packet(path,payload,PACKET_CAP)
                self.assertEqual(read_wp5_packet(path,receipt,PACKET_CAP),raw)
                self.assertIs(read_wp5_packet(path,receipt,PACKET_CAP,expected=raw),raw)
                path.write_bytes(payload[:-1]+bytes([payload[-1]^1]))
                with self.assertRaises(ValueError):
                    read_wp5_packet(path,receipt,PACKET_CAP)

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


    def test_integrated_synthetic_capture_readback_and_tamper(self):
        """Actual writer/reader wiring, with synthetic continued data only."""
        import jax,json
        from collections import namedtuple
        from types import SimpleNamespace as NS
        Params=namedtuple('Params','policy value')
        Norm=namedtuple('Norm','mean std')
        lanes,unroll=2,3
        def network(sizes):
            return {'params':{'hidden_'+str(i):dict(kernel=np.zeros((a,b),np.float32),
                          bias=np.zeros(b,np.float32)) for i,(a,b) in enumerate(zip(sizes,sizes[1:]))}}
        params=Params(network((103,512,256,64,58)),network((216,256,256,256,256,1)))
        norm=Norm({'state':np.zeros(103,np.float32),'privileged_state':np.zeros(216,np.float32)},
                  {'state':np.ones(103,np.float32),'privileged_state':np.ones(216,np.float32)})
        def env(t):
            return dict(state=NS(info=dict(lf0_assignment=dict(kind=np.zeros(lanes,np.int32),
                        slot=np.zeros(lanes,np.int32),tick=np.full(lanes,t,np.int32)),
                        command=np.zeros((lanes,3),np.float32))),episodes=np.full(lanes,7,np.int32))
        state=dict(params=params,normalizer=norm,environment=env(7))
        ticks=[physical(7+t,7)[0] for t in range(unroll)]
        def stack(k):return np.stack([x[k] for x in ticks],axis=1)
        ex={k:stack(k) for k in p.META}
        ex['lf0_substeps']=dict(count=stack('count'),finite=stack('finite'),
               maxima={k:stack('max_'+k) for k in p.AXES},
               positive_counts={k:stack('count_'+k) for k in p.AXES},
               **{k:stack(k) for k in p.CONTACTS})
        ex['lf0_physical']=dict(ctrl=stack('ctrl'),**{k:stack('endpoint_'+k) for k in
             ('qpos','qvel','requested_force','actuator_force','joint_applied_force','transmission_force',*p.AXES)})
        ex['lf0_slip_by_foot']=stack('slip')
        for key in p.RESET_FIELDS.values():ex[key]=np.zeros((lanes,unroll),np.float32)
        obs={'state':np.zeros((lanes,unroll,103),np.float32),
             'privileged_state':np.zeros((lanes,unroll,216),np.float32)}
        raw=np.zeros((lanes,unroll,29),np.float32)
        logp=np.full((lanes,unroll),-29*(.5*math.log(2*math.pi)+math.log(math.log(2)+.001)),np.float32)
        logits=np.zeros((lanes,unroll,58),np.float32)
        data=NS(observation=obs,next_observation=obs,reward=stack('reward'),discount=stack('discount'),
                action=raw,extras=dict(state_extras=ex,policy_extras=dict(raw_action=raw,log_prob=logp)))
        model=dict(rows=physical()[2],neutral=[0.]*36,
                   reset_geometry=dict(collision_pose=dict(support_min_depth=.001)))
        lim=dict(action_abs=1e-6,range_abs=1e-6,logprob_abs=1e-4,critic_abs=1e-4,gae_abs=1e-4,
                 euler_abs=1e-6,reset_min_load_bw=.05,reset_max_penetration=.005)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'rollout'
            cap=p.PreSGDCapture(out,jax,np,model,lim,lanes=lanes,unroll=unroll)
            self.assertTrue(cap(state,env(10),data,logp,logp,logits,logits,logits,gae()))
            raw_manifest=(out/'manifest.json').read_bytes()
            receipt=dict(bytes=len(raw_manifest),sha256=p.sha(raw_manifest))
            report=p.read_pre_sgd(np,out,receipt,model,lim,lanes=lanes,unroll=unroll)
            self.assertEqual(report['rows'],6)
            self.assertTrue(report['pre_sgd_measurements_pass'])
            self.assertFalse(report['parent_fullstate_bound'])
            self.assertFalse(report['committed'])
            # Existing writer/reader, distinct held WP5 schema. The raw
            # stochastic action and old log-probability are unchanged.
            from .test_lf1_r4_candidate import model as c1_model
            from .lf1_r4_candidate import wp4_target
            projected=c1_model()
            projected['reset_geometry']=model['reset_geometry']
            q=np.zeros((lanes,36),np.float32);q[:,3]=1.
            v=np.zeros((lanes,35),np.float32)
            proposal=wp4_target(np,projected,raw[:,0],raw[:,0],q,v,lim,research_batch=True)
            expand=lambda x:np.repeat(x[:,None,...],unroll,axis=1)
            ex['lf0_wp5_target']=dict(start_qpos=expand(q),start_qvel=expand(v),
                proposal={k:expand(x) for k,x in proposal.items() if isinstance(x,np.ndarray)})
            wp5=Path(d)/'wp5_rollout'
            held=p.PreSGDCapture(wp5,jax,np,projected,lim,lanes=lanes,unroll=unroll,
                                 research_projection=True)
            self.assertFalse(held(state,env(10),data,logp,logp,logits,logits,logits,gae()))
            raw_wp5=(wp5/'manifest.json').read_bytes()
            wp5_id=dict(bytes=len(raw_wp5),sha256=p.sha(raw_wp5))
            self.assertEqual(json.loads(raw_wp5)['schema'],'LF1_P1_PRE_SGD_WP5_RESEARCH_1')
            verified=p.read_pre_sgd(np,wp5,wp5_id,projected,lim,lanes=lanes,unroll=unroll,
                                    research_projection=True)
            self.assertTrue(verified['research_projected_numeric_transport_pass'])
            self.assertFalse(verified['pre_sgd_measurements_pass'])
            self.assertFalse(verified['production_admission'])
            # Exercise the live two-read path using the existing synthetic
            # projection fixture, not a fake native authority or physics call.
            from unittest.mock import patch,Mock
            from .lf1_p1_transaction import WP5Rollout
            from .lf1_r4_solver_exit_witness import _wp5_live
            from . import qualification_reader as qr
            synthetic=WP5Rollout.__new__(WP5Rollout)
            synthetic.lanes=synthetic.size=lanes
            synthetic.parts=[None]
            synthetic.inputs={'model':projected}
            synthetic.limits=lim
            synthetic.plan='ab'*32
            synthetic.pilot_held=synthetic.pilot_native=synthetic.c2_held=synthetic.lane_local=False
            synthetic.verify_tick=Mock()
            def read_live():
                return p.read_pre_sgd(np,wp5,wp5_id,projected,lim,lanes=lanes,unroll=unroll,
                                      research_projection=True,wp5=synthetic)
            with (patch.object(p,'LANES',lanes),patch.object(p,'UNROLL',unroll),
                  patch.object(qr,'replay_behavior_packet',wraps=qr.replay_behavior_packet) as beh,
                  patch.object(qr,'replay_behavior_logits',wraps=qr.replay_behavior_logits) as log,
                  patch.object(p,'replay_gae',wraps=p.replay_gae) as gae_read):
                ledger={};token=_wp5_live.set(ledger)
                try:
                    first=read_live();self.assertTrue(first['pre_sgd_measurements_pass'])
                    second=read_live();self.assertEqual(first,second)
                    self.assertEqual((beh.call_count,log.call_count,gae_read.call_count),(1,1,1))
                    self.assertEqual(synthetic.verify_tick.call_count,2*unroll)
                    self.assertEqual(ledger['pre_sgd_numeric']['reads'],2)
                    with self.assertRaisesRegex(ValueError,'numeric reuse identity'):read_live()
                finally:_wp5_live.reset(token)
                # Cold read must independently recompute, not inherit a PASS.
                self.assertEqual(read_live(),first)
                self.assertEqual((beh.call_count,log.call_count,gae_read.call_count),(2,2,2))
                token=_wp5_live.set({})
                try:
                    read_live()
                    path=wp5/'logits.leaf';saved=path.read_bytes()
                    try:
                        path.write_bytes(saved[:-1]+bytes([saved[-1]^1]))
                        with self.assertRaises(ValueError):read_live()
                    finally:path.write_bytes(saved)
                finally:_wp5_live.reset(token)
            with self.assertRaises(ValueError):
                p.read_pre_sgd(np,wp5,wp5_id,projected,lim,lanes=lanes,unroll=unroll)
            with self.assertRaises(ValueError):
                p.read_pre_sgd(np,out,receipt,model,lim,lanes=lanes,unroll=unroll,
                               research_projection=True)
            del ex['lf0_wp5_target']
            with self.assertRaises(FileExistsError):
                p.PreSGDCapture(out,jax,np,model,lim,lanes=lanes,unroll=unroll)
            path=out/'tick_01.leaf';raw_tick=path.read_bytes()
            path.write_bytes(raw_tick[:-1]+bytes([raw_tick[-1]^1]))
            with self.assertRaises(ValueError):
                p.read_pre_sgd(np,out,receipt,model,lim,lanes=lanes,unroll=unroll)


    def test_scientific_trial_rejects_disconnected_gait_and_identity(self):
        import json
        identity=dict(kind='steady',case=(0,0,0),seed=4,snapshot='a'*64,block=2)
        row=[0,[0,0,0],[0.,0.,0.],True,True,True,False,False,False,False,False,True,0.]
        packet=dict(identity=identity,rows=[[row,[1.,1.,0.,0.,[0.]*29]]])
        packet=json.loads(p.canonical(packet))
        case,tracking,gait,status,hard=p.scientific_trial_rows(packet,identity)
        self.assertEqual((case,status,hard),((0,0,0),'terminal',False))
        self.assertIsNone(gait)
        packet['rows'][0][1][0:2]=[0.,0.]
        with self.assertRaisesRegex(ValueError,'loaded support mismatch'):
            p.scientific_trial_rows(packet,identity)
        with self.assertRaisesRegex(ValueError,'trial identity'):
            p.scientific_trial_rows(packet,dict(identity,seed=5))

    def test_scientific_round_exact_inventory_and_no_false_success(self):
        import json
        from .lf1_p0 import target_plan
        from .foundation_contract import transition_numerator
        from .lf1_p1_chain import write_packet,MANIFEST_CAP
        seed_plan=target_plan(Path(__file__).resolve().parents[2])['seed_plan']
        snapshot='a'*64
        inventory=p.scientific_round_inventory(2,snapshot,seed_plan)
        self.assertEqual(len(inventory),160)
        self.assertEqual(sum(x['kind']=='steady' for x in inventory.values()),96)
        with self.assertRaises(ValueError):p.scientific_round_inventory(1,snapshot,seed_plan)
        with self.assertRaises(ValueError):
            p.scientific_round_inventory(2,snapshot,dict(seed_plan,train_root=0))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);artifacts={}
            for name,identity in inventory.items():
                case=identity['case']
                u=case if identity['kind']=='steady' else transition_numerator(case,0)
                row=[0,list(u),[0.,0.,0.],True,True,True,False,False,False,False,False,True,0.]
                raw=p.canonical(dict(identity=identity,rows=[[row,[1.,1.,0.,0.,[0.]*29]]]))
                artifacts[name]=write_packet(root/name,raw,MANIFEST_CAP)
            m=dict(schema='LF1_P1_SCIENTIFIC_ROUND_1',block=2,snapshot=snapshot,
                   seed_sha=p.sha(p.canonical(seed_plan)),artifacts=artifacts)
            receipt=write_packet(root/'manifest.json',p.canonical(m),MANIFEST_CAP)
            result=p.read_scientific_round(root,receipt,block=2,snapshot=snapshot,seed_plan=seed_plan)
            self.assertEqual(result['recorded_control_rows'],160)
            self.assertFalse(result['screen']['screen_pass'])
            self.assertFalse(result['runtime_authorized'])
            self.assertFalse(result['native_measurement_origin_verified'])
            self.assertEqual(result['gait_diagnostics'],{})
            with self.assertRaises(ValueError):
                p.read_scientific_round(root,receipt,block=2,snapshot='b'*64,seed_plan=seed_plan)
            name=next(iter(inventory));path=root/name
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                p.read_scientific_round(root,receipt,block=2,snapshot=snapshot,seed_plan=seed_plan)


    def test_scientific_raw_contact_gait_bridge(self):
        # Synthetic one-foot pyramidal solver witness. Actual independent R15
        # replay executes; no simulator or mocked PASS. 40N/80N BW, 0.3m/s.
        zeros=lambda *shape:np.zeros(shape).tolist()
        w=dict(geom=[[0,1]],dist=[-.001],margin=[0.],qpos=zeros(36),
               qvel=zeros(35),ctrl=zeros(29),time=0.,active=[[True],[False]],
               proof=[[False],[False]],approach_proof=[[False],[False]],
               load=[[40.],[0.]],foot_velocity=[[[.3,0.,0.]],[[0.,0.,0.]]],
               surface_velocity=zeros(2,1,3),normal=[[[0.,0.,1.]],[[0.,0.,0.]]],
               efc_address=[0],dim=[3],efc_force=[10.]*4,efc_type=[6]*4,
               frame=[[[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]],point=zeros(1,3),
               pyramid_J=zeros(1,4,35),pyramid_aref=zeros(1,4),qacc=zeros(35),
               pyramid_residual=zeros(1,4),pyramid_velocity=zeros(1,4),
               normal_velocity=zeros(2,1),row_mean_velocity=zeros(1),
               valid=True,reset_valid=True,body_weight=80.,contact_state=[1,0],
               active_count=[1,0],proof_count=[0,0],approach_count=[0,0],
               min_normal_velocity=[0.,0.],min_row_velocity=[0.,0.],
               min_residual=[0.,0.],slip_by_foot=[.3,0.],load_bw=[.5,0.],slip=.3)
        physical=dict(contact_geom=w['geom'],contact_dist=w['dist'],contact_margin=w['margin'],
                      qpos=zeros(29),qvel=zeros(29),ctrl=zeros(29))
        ex=dict(lf0_contact_detail=w,lf0_physical=physical,lf0_target=zeros(29),
                lf0_slip_by_foot=[.3,0.],lf0_load_bw=[.5,0.],lf0_reward_raw={'feet_slip':.3})
        model=dict(geom_ids={'floor':0,'left_foot':1,'right_foot':2},
                   geom_count=3,mass=8.,gravity=[0.,0.,-10.])
        limits=dict(force_abs=.001,contact_load_bw=.05,contact_tangent=.01)
        row=p.scientific_gait_from_raw(np,ex,model,limits)
        self.assertEqual(row[:4],[.5,0.,.3,0.])
        with self.assertRaises(ValueError):
            p.scientific_gait_from_raw(np,dict(ex,lf0_target=[.1]*29),model,limits)
        w['efc_force'][0]=9.
        with self.assertRaises(ValueError):p.scientific_gait_from_raw(np,ex,model,limits)

    def test_scientific_round_writer_positive_and_history(self):
        import json
        from .lf1_p0 import target_plan
        from .foundation_contract import transition_numerator
        seed_plan=target_plan(Path(__file__).resolve().parents[2])['seed_plan']
        def packets(block,snapshot,terminal=False):
            for name,identity in p.scientific_round_inventory(block,snapshot,seed_plan).items():
                case=identity['case'];rows=[]
                for t in range(1 if terminal else 500):
                    if identity['kind']=='steady':
                        u=case;v=[x/1000 for x in u];moving=case!=(0,0,0)
                    else:
                        u=transition_numerator(case,t);v=[x/25000 for x in u];moving=any(u)
                    l,r=(1.,1.)
                    if moving:
                        phase=t%20
                        if 0<=phase<7:l,r=1.,0.
                        elif 10<=phase<17:l,r=0.,1.
                    row=[t,list(u),v,True,True,terminal,False,False,False,False,False,True,0.]
                    rows.append([row,[l,r,0.,0.,[0.]*29]])
                yield name,dict(identity=identity,rows=rows)
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);rounds=[]
            for block,snapshot in ((2,'a'*64),(3,'b'*64)):
                root=base/str(block)
                receipt=p.write_scientific_round(root,block=block,snapshot=snapshot,
                        seed_plan=seed_plan,trials=packets(block,snapshot))
                rounds.append(dict(root=root,receipt=receipt,block=block,snapshot=snapshot))
            result=p.read_scientific_history(rounds,seed_plan=seed_plan)
            self.assertTrue(result['two_rounds_pass'])
            self.assertTrue(result['retention'][0]['retention_pass'])
            self.assertEqual(set(result['screens'][0]['quality'].values()),{32})
            self.assertEqual(set(result['screens'][0]['gait_quality'].values()),{32})
            self.assertIsNone(result['actual_next'])
            self.assertFalse(result['runtime_authorized'])
            with self.assertRaises(ValueError):
                p.read_scientific_history([rounds[0],dict(rounds[1],snapshot='a'*64)],seed_plan=seed_plan)
            with self.assertRaises(FileExistsError):
                p.write_scientific_round(base/'2',block=2,snapshot='a'*64,seed_plan=seed_plan,trials=[])
            with self.assertRaisesRegex(ValueError,'incomplete inventory'):
                p.write_scientific_round(base/'partial',block=4,snapshot='c'*64,seed_plan=seed_plan,trials=[])
            self.assertTrue((base/'partial').is_dir())
            self.assertFalse((base/'partial'/'manifest.json').exists())


    def test_scientific_fixed_assignment_and_endpoint_frame(self):
        import jax
        import jax.numpy as jp
        from .learning_contract import command_hooks
        from .foundation_contract import cells,transition_cases,transition_numerator
        assign,_=command_hooks(jax,jp,cells('LF1',0),transition_cases('LF1',0))
        case=transition_cases('LF1',0)[1]
        reset,advance=p.scientific_fixed_hooks(jax,jp,assign,dict(kind='transition',case=case))
        key=jax.random.PRNGKey(7)
        state,u=jax.jit(reset)(key)
        original,_=assign(key)
        self.assertEqual(state['key'].tolist(),original['key'].tolist())
        self.assertEqual(state['plan'].tolist(),[list(c) for c in case])
        fn=jax.jit(advance)
        for tick in range(500):
            expected=np.asarray(transition_numerator(case,tick),np.float32)/np.float32(25000)
            np.testing.assert_allclose(u,expected,rtol=0,atol=1e-7)
            self.assertEqual(int(state['tick']),tick)
            state,u=fn(dict(lf0_assignment=state,command=u),jp.array(False))
        self.assertEqual(int(state['tick']),499)
        self.assertEqual(state['key'].tolist(),original['key'].tolist())
        s2,u2=fn(dict(lf0_assignment=state,command=u),jp.array(True))
        np.testing.assert_array_equal(s2['tick'],state['tick'])
        np.testing.assert_array_equal(u2,u)
        q=np.zeros(36);v=np.zeros(35);q[3:7]=[2**-.5,0.,0.,2**-.5]
        v[:3]=[0.,.2,0.];v[5]=.3
        velocity,tilt=p.scientific_base_kinematics(np,q,v,dict(reset_quat_error=.00001))
        np.testing.assert_allclose(velocity,[.2,0.,.3],atol=1e-14)
        self.assertAlmostEqual(tilt,0.)
        q[3:7]=0.
        with self.assertRaises(ValueError):
            p.scientific_base_kinematics(np,q,v,dict(reset_quat_error=.00001))
