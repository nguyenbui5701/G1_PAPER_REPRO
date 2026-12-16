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

    def test_progressive_curriculum_and_evaluation_inventory(self):
        from .lf1_p0 import (CURRICULUM_STAGES,progressive_curriculum,
            continuation_block_contract,continuation_retention_schedule,target_plan)
        from .foundation_contract import cells,transition_cases
        seeds=target_plan(Path(__file__).resolve().parents[2])['seed_plan']
        for stage,tier in CURRICULUM_STAGES:
            c=progressive_curriculum(stage,tier)
            self.assertEqual(c['lanes'],8192)
            self.assertFalse(c['runtime_authorized'])
            self.assertEqual(c['current_engineering_scope'],stage=='LF1')
            for k in ('steady','transition'):
                table=c[k];weights=table['weights'];old=table['retained']
                self.assertEqual(len(weights),len(table['cases']))
                if not all(old):
                    self.assertEqual(4*sum(w for w,v in zip(weights,old) if v),sum(weights))
                self.assertEqual(len(set(table['cases'])),len(weights))
            inv=p.scientific_round_inventory(2,'a'*64,seeds,stage=stage,tier=tier)
            self.assertEqual(len(inv),32*(len(cells(stage,tier))+len(transition_cases(stage,tier))))
            self.assertTrue(all(x['stage']==stage and x['tier']==tier for x in inv.values()))
        self.assertEqual(len(p.scientific_round_inventory(2,'a'*64,seeds)),160)
        with self.assertRaises(ValueError):progressive_curriculum('LF8',0)
        block=continuation_block_contract(1)
        self.assertEqual(block['new_initial_lanes'],7936)
        self.assertEqual(block['fresh_rows'],9961472)
        self.assertEqual(block['final']['env_steps'],9969664)
        self.assertEqual(block['final']['optimizer_updates'],1560)
        self.assertEqual(continuation_block_contract(2)['new_initial_lanes'],0)
        self.assertFalse(block['runtime_authorized'])
        for n in (0,1,10,19,38):
            ret=continuation_retention_schedule(n)
            a=set(ret['protected_complete_raw_rollouts'])
            c=set(ret['review_for_future_compaction'])
            self.assertEqual(a|c,set(range(1,n+1)))
            self.assertFalse(a&c)
            self.assertTrue(set(range(max(1,n-1),n+1))<=a)
            self.assertFalse(ret['delete_authorized'])

    def test_fullwidth_continuation_projection_stays_distinct(self):
        from .lf1_r4_candidate import wp4_host_projection
        raw=(Path(__file__).parent/'native_binding.py').read_bytes()
        kwargs=dict(research_batch=True,viability_terminal=True,
            viability_rule='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',lane_local=True)
        pilot=wp4_host_projection(raw,pilot_held=True,**kwargs)['binding']
        wide=wp4_host_projection(raw,continuation_held=True,**kwargs)['binding']
        compile(wide,'<held continuation projection>','exec')
        self.assertIn('WP5_CONTINUATION_SCOPE',wide)
        self.assertIn('width=8192',wide)
        self.assertNotIn('WP5_CONTINUATION_SCOPE',pilot)
        self.assertNotEqual(pilot,wide)
        with self.assertRaises(ValueError):
            wp4_host_projection(raw,pilot_held=True,continuation_held=True,**kwargs)

    def test_hardware_profile_scope_and_comparison(self):
        from unittest.mock import patch
        from . import lf1_p1_transaction as t,lf1_r4_solver_exit_witness as w
        from .lf1_p1_chain import write_packet
        from .lf1_r4_diagnostic_binding import canon,sha
        from .lf1_r4_candidate import _wp5_argv
        from .lf1_r4_solver_exit_witness import compare_wp5_hardware_profiles,read_wp5_hardware_profile
        argv=_wp5_argv('wp5_native_worker',continuation_sha256='a'*64,profile_window=1)
        self.assertIn("profile_window=1",argv[-1])
        compile(argv[-1],'<hardware profile argv>','exec')
        self.assertNotIn('profile_window',_wp5_argv('wp5_native_worker',continuation_sha256='a'*64)[-1])
        with self.assertRaises(ValueError):
            _wp5_argv('wp5_native_worker',pilot_sha256='a'*64,profile_window=1)
        with self.assertRaises(ValueError):
            _wp5_argv('wp5_native_worker',continuation_sha256='a'*64,profile_window=3)
        mem=dict(argument_size_in_bytes=100,output_size_in_bytes=100,
                 temp_size_in_bytes=100,alias_size_in_bytes=0)
        row=dict(profile_pass=True,matched_workload_sha256='b'*64,source='c'*40,gpu_uuid='gpu',
                 total_vram_mib=12288,total_vram_target_mib=9830,physical_kernel_lanes=64,
                 logical_lanes=8192,production_sps_measured=False,optimizer_updates=0,
                 training_authorized=False,resident_shards=1,warm_control_sps=100.,sampled_peak_mib=6000,
                 backward_compile=dict(memory_analysis=mem,executed=False,adam_executed=False,minibatch_rows=32768))
        second=dict(row,resident_shards=4,warm_control_sps=104.,sampled_peak_mib=8000)
        best=compare_wp5_hardware_profiles([row,second])
        self.assertEqual(best['suggested_window'],1)
        self.assertFalse(best['training_authorized'])
        self.assertFalse(best['actual_backward_peak_verified'])
        self.assertEqual(compare_wp5_hardware_profiles([row,dict(second,warm_control_sps=120.)])['suggested_window'],4)
        with self.assertRaises(ValueError):
            compare_wp5_hardware_profiles([row,dict(second,matched_workload_sha256='d'*64)])
        with self.assertRaises(ValueError):
            compare_wp5_hardware_profiles([row,dict(second,sampled_peak_mib=10000)])
        with self.assertRaises(ValueError):
            compare_wp5_hardware_profiles([row,row])
        bad=dict(row['backward_compile'],memory_analysis={})
        self.assertIsNone(compare_wp5_hardware_profiles([dict(row,backward_compile=bad),
                         dict(second,backward_compile=bad)])['suggested_window'])
        profile=dict(controls=2,total_vram_target_mib=9830,deadline_seconds=10800,storage_cap=128<<30)
        seal=dict(hardware_profile=profile,contract=dict(lanes=8192,shard_lanes=64,
                  minibatch_rows=32768,packet_cap=4096))
        digest=sha(canon(seal))
        auth=dict(plan_sha256=digest,hardware_profile=True,optimizer_updates=0)
        carry=b'synthetic carry'
        record=dict(row,schema='LF1_HARDWARE_PROFILE_RESULT_1',auth=auth,profile=profile,
            backward_attempts=0,training_rows=0,initial_carry_sha256=[sha(carry)]*128,
            successor_carry_sha256=[sha(carry)]*128,transition_artifact_sha256=[sha(b'accepted')]*256)
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d)/('lf1_wp5_continuation_'+digest)
            monitor=slot/'monitor';monitor.mkdir(parents=True)
            (slot/'claim.json').write_bytes(canon(dict(auth=auth)))
            (slot/'plan.json').write_bytes(canon(seal))
            (slot/'warnings.json').write_bytes(canon(dict(warnings=[])))
            receipt=write_packet(slot/'hardware_profile.json',canon(record),65536)
            marker=b'WP5_HARDWARE_PROFILE_RECEIPT '+canon(dict(auth=auth,receipt=receipt))
            log=write_packet(monitor/'worker.log',marker,4096)
            for name in ('dispatch.json','child_result.json'):(monitor/name).write_bytes(b'{}')
            child=dict(group_quiescent=True,status='CHILD_EXIT_ZERO',worker_rc=0,
                       artifacts={'worker.log':log})
            part=slot/'physical_00'
            for i in range(128):(part/('shard_%03d'%i)).mkdir(parents=True)
            shard=part/'shard_000'
            for tick in range(2):(shard/('control_%02d.operations'%tick)).mkdir()
            for name,raw in (('initial_restore_post_-1.leaf',carry),('post_01.leaf',carry),
                             ('transition_00.leaf',b'tampered transition with matching sidecar')):
                pin=write_packet(shard/name,raw,4096)
                (shard/(name+'.receipt')).write_bytes(canon(pin))
            resources=dict(sampled_peak_mib=0,last_elapsed=1,peak_allocated_bytes=0,peak_serialized_bytes=0)
            with patch.object(t,'read_gradient_monitor',return_value=dict(resources=resources)), \
                    patch.object(w,'read_wp2_operations',return_value=dict(
                        operation_sequence_complete=True,pending=None,lane_integrations=640)):
                with self.assertRaisesRegex(ValueError,'WP5 hardware profile transition identity'):
                    read_wp5_hardware_profile(slot,auth,seal,child,{},argv)

    def test_continuation_resource_contract_and_cache(self):
        from .lf1_r4_candidate import wp5_contract,_wp5_argv,WP5_CONTINUATION_SCOPE
        from .lf1_p1_transaction import WP5EvidenceCapture
        from .lf1_p0 import ROWS,UPDATES,ROLLOUTS
        c=wp5_contract(continuation=True)
        self.assertEqual((c['scope'],c['lanes'],c['rollouts']),
                         (WP5_CONTINUATION_SCOPE,8192,38))
        self.assertEqual((c['block_controls'],c['block_updates']),(ROWS*ROLLOUTS,UPDATES*ROLLOUTS))
        self.assertEqual(c['learner_acceptance'],wp5_contract(pilot_held=True,scale_aware_ratio=True)['learner_acceptance'])
        self.assertFalse(c['retention_delete_authorized'])
        self.assertIn("continuation_sha256=",_wp5_argv('wp5_native_worker',continuation_sha256='a'*64)[-1])
        with self.assertRaises(ValueError):
            _wp5_argv('wp5_native_worker',pilot_sha256='b'*64,continuation_sha256='a'*64)
        with self.assertRaises(ValueError):wp5_contract(continuation=True,pilot_native=True)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'checkpoints').mkdir()
            for kind in ('physical','rollout','optimizer'):
                sub=root/(kind+'_00');sub.mkdir();(sub/'row').write_bytes(b'x'*4096)
            cache={}
            self.assertEqual(WP5EvidenceCapture.continuation_allocation(root,cache),
                             WP5EvidenceCapture.allocation(root))
            self.assertFalse(cache)
            (root/'checkpoints'/'reviewed_01.json').write_text('{}')
            self.assertEqual(WP5EvidenceCapture.continuation_allocation(root,cache),
                             WP5EvidenceCapture.allocation(root))
            self.assertEqual(set(cache),{'physical_00','rollout_00','optimizer_00'})
            active=root/'physical_01';active.mkdir();(active/'row').write_bytes(b'y'*8192)
            self.assertEqual(WP5EvidenceCapture.continuation_allocation(root,cache),
                             WP5EvidenceCapture.allocation(root))

    def test_continuation_counters_and_journal(self):
        from .lf1_p0 import header,record,replay,ROWS,UPDATES,ROLLOUTS,CONTINUATION_JOURNAL
        from .lf1_p1_state import continuation_counters,read_state,CAP,sha
        from .fullstate import leaf_packet
        import jax
        self.assertEqual(continuation_counters(1),dict(rollouts=1,env_steps=8192,optimizer_updates=40))
        self.assertEqual(continuation_counters(2),dict(rollouts=2,env_steps=270336,optimizer_updates=80))
        h=header(1,'a'*64,'b'*64,'c'*40,'d'*64,'e'*64,continuation=True)
        self.assertEqual(h['schema'],CONTINUATION_JOURNAL)
        rows=[]
        def append(e):rows.append(record(rows[-1] if rows else None,e))
        append(dict(kind='header',value=h));state=h['initial']
        for r in range(ROLLOUTS):
            append(dict(kind='collect_begin',rollout=r,before=state))
            append(dict(kind='pre_sgd',rollout=r,controls=ROWS,behavior_packet='a'*64,
                        physical_packet='c'*64,gae_packet='d'*64))
            for u in range(UPDATES):
                append(dict(kind='sgd_begin',rollout=r,update=u))
                append(dict(kind='sgd_end',rollout=r,update=u,metrics='e'*64))
            state=('%064x'%(r+1))
            append(dict(kind='rollout_end',rollout=r,after=state))
        end=continuation_counters(1+ROLLOUTS)
        bad=dict(kind='snapshot',sha256=state,env_steps=ROLLOUTS*ROWS,optimizer_updates=ROLLOUTS*UPDATES)
        with self.assertRaises(ValueError):replay(h,rows+[record(rows[-1],bad)])
        append(dict(kind='snapshot',sha256=state,env_steps=end['env_steps'],optimizer_updates=end['optimizer_updates']))
        report=replay(h,rows)
        self.assertTrue(report['structural_complete'])
        self.assertEqual(report['completed_collection_controls'],ROLLOUTS*ROWS)
        self.assertEqual(report['cumulative_counters'],end)
        self.assertFalse(report['committed'])
        packet=dict(params={'w':np.ones(1,np.float32)},optimizer={'x':np.ones(1,np.float32)},
                    normalizer={'x':np.ones(1,np.float32)},environment={'x':np.ones((64,1),np.float32)},
                    collector_key=np.array([1,2],np.uint32),sgd_key=np.array([3,4],np.uint32),**end)
        raw=leaf_packet(jax,np,packet,CAP)
        read_state(np,raw,sha(raw),end['rollouts'],continuation=True)
        with self.assertRaises(ValueError):read_state(np,raw,sha(raw),end['rollouts'])

    def test_wp5_restored_origin_is_not_reset(self):
        import jax
        from .lf1_p1_transaction import WP5EvidenceCapture,pack
        from .lf1_p1_chain import read_restored_carry,PACKET_CAP
        from .lf1_p0 import sha
        from .lf1_r4_candidate import WP5_R5_SEARCH_RULE
        from .lf1_r4_solver_exit_witness import read_wp5_reset_lineage
        carry=dict(state={'obs':np.zeros((64,3),np.float32)},
                   reset_keys=np.arange(128,dtype=np.uint32).reshape(64,2),
                   episodes=np.arange(64,dtype=np.int32))
        raw=pack(jax,np,carry);expected=sha(raw)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            sink=WP5EvidenceCapture(out,jax,np,attempt_bytes=16<<20,
                  reserve_bytes=1,packet_cap=PACKET_CAP,compact=True)
            sink('initial_restore_post',-1,carry)
            self.assertEqual(read_restored_carry(out,sink.receipts,expected),raw)
            from .lf1_p1_chain import read_wp5_packet,WP5_PRE_ALIAS_MAGIC
            sink('pre',0,carry)
            self.assertTrue((out/'pre_00.leaf').read_bytes().startswith(WP5_PRE_ALIAS_MAGIC))
            self.assertEqual(read_wp5_packet(out/'pre_00.leaf',sink.receipts['pre_00.leaf'],PACKET_CAP),raw)
            review=read_wp5_reset_lineage(jax,np,out,sink.receipts,0,'a'*64,{},{},{},
                initial_only=True,search_rule=WP5_R5_SEARCH_RULE,restored_sha256=expected)
            self.assertTrue(review['restored_origin_verified'])
            self.assertEqual((review['reset_count'],review['reset_batches']), (0,0))
            self.assertFalse((out/'reset_00.operations').exists())
            with self.assertRaises(ValueError):read_restored_carry(out,sink.receipts,'b'*64)
            ambiguous=dict(sink.receipts,**{'initial_reset_post_-1.leaf':sink.receipts['initial_restore_post_-1.leaf']})
            with self.assertRaises(ValueError):read_restored_carry(out,ambiguous,expected)
            # A modified local file cannot be admitted as the inherited state.
            target=out/'initial_restore_post_-1.leaf'
            saved=target.read_bytes();target.write_bytes(saved[:-1]+bytes([saved[-1]^1]))
            with self.assertRaises(ValueError):read_restored_carry(out,sink.receipts,expected)

    def test_continuation_sharded_checkpoint_and_width_migration(self):
        import jax
        from collections import namedtuple
        from .lf1_p1_state import continuation_counters,expand_continuation_carry
        from .lf1_p1_chain import write_continuation_state,restore_continuation_state,manifest,MANIFEST_CAP
        from .fullstate import leaf_packet
        Norm=namedtuple('Norm','count mean')
        Adam=namedtuple('Adam','count mu')
        def carry(i):
            keys=np.stack((np.arange(i*64,(i+1)*64,dtype=np.uint32),
                           np.full(64,27,np.uint32)),axis=1)
            return dict(state={'obs':np.full((64,3),i,np.float32)},
                        reset_keys=keys,episodes=np.zeros(64,np.int32))
        initial=tuple(carry(i) for i in range(4))
        fresh=tuple(carry(i) for i in range(4,128))
        shards=expand_continuation_carry(jax,np,initial,fresh)
        self.assertTrue(all(shards[i] is initial[i] for i in range(4)))
        with self.assertRaises(ValueError):
            expand_continuation_carry(jax,np,initial,(initial[0],)+fresh[1:])
        counters=continuation_counters(2)
        learner=dict(params={'w':np.array([1.,-0.],np.float32)},
                     optimizer=(Adam(np.array(80,np.int32),np.zeros(2,np.float32)),),
                     normalizer=Norm(np.array(270336,np.float32),np.zeros(2,np.float32)),
                     collector_key=np.array([5,6],np.uint32),sgd_key=np.array([7,8],np.uint32),
                     **counters)
        def template(tree):
            return jax.tree_util.tree_map(lambda x: x if type(x) is int else
                jax.ShapeDtypeStruct(x.shape,x.dtype),tree)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state'
            kwargs=dict(lanes=8192,plan='a'*64,parent='b'*64)
            receipt=write_continuation_state(path,jax,np,learner,shards,
                        storage_cap=16<<20,reserve_bytes=1,**kwargs)
            m=manifest(path/'manifest.json',receipt,MANIFEST_CAP)
            self.assertEqual(len(m['shards']),128)
            self.assertEqual(len(list(path.glob('learner.leaf'))),1)
            restored,parts=restore_continuation_state(path,jax,np,receipt,
                template(learner),template(shards[0]),jax.devices('cpu')[0],rollout=2,**kwargs)
            pack=lambda x:leaf_packet(jax,np,x,1<<20)
            self.assertEqual(pack(restored),pack(learner))
            self.assertTrue(all(pack(a)==pack(b) for a,b in zip(parts,shards)))
            from .lf1_p0 import sha
            indexed=dict(learner,environment=dict(
                shard_sha256=np.stack([np.frombuffer(bytes.fromhex(row['logical_sha256']),np.uint8)
                                       for row in m['shards']]),
                plan_sha256=np.frombuffer(bytes.fromhex(kwargs['plan']),np.uint8)))
            boundary=pack(indexed)
            restored2,parts2=restore_continuation_state(path,jax,np,receipt,
                template(learner),template(shards[0]),jax.devices('cpu')[0],
                rollout=2,boundary_raw=boundary,boundary_sha256=sha(boundary),**kwargs)
            self.assertEqual(pack(restored2),pack(learner))
            self.assertEqual(len(parts2),128)
            proof=restore_continuation_state(path,jax,np,receipt,None,None,None,
                rollout=2,boundary_raw=boundary,boundary_sha256=sha(boundary),
                verify_only=True,**kwargs)
            self.assertTrue(proof['full_carry_hashes_verified'])
            self.assertTrue(proof['shared_learner_exact'])
            self.assertFalse(proof['typed_device_restore_verified'])
            self.assertFalse(proof['committed'])
            wrong=dict(indexed,params={'w':np.array([2.,-0.],np.float32)})
            bad=pack(wrong)
            with self.assertRaises(ValueError):
                restore_continuation_state(path,jax,np,receipt,None,None,None,
                    rollout=2,boundary_raw=bad,boundary_sha256=sha(bad),verify_only=True,**kwargs)
            with self.assertRaises(ValueError):
                restore_continuation_state(path,jax,np,receipt,template(learner),template(shards[0]),
                    jax.devices('cpu')[0],rollout=2,boundary_raw=bad,boundary_sha256=sha(bad),**kwargs)
            with self.assertRaises(ValueError):
                restore_continuation_state(path,jax,np,receipt,template(learner),template(shards[0]),
                    jax.devices('cpu')[0],rollout=2,**dict(kwargs,parent='c'*64))
            tampered=path/'carry_127.leaf';raw=tampered.read_bytes()
            tampered.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            with self.assertRaises(ValueError):
                restore_continuation_state(path,jax,np,receipt,template(learner),template(shards[0]),
                    jax.devices('cpu')[0],rollout=2,**kwargs)
            with self.assertRaises(ValueError):
                write_continuation_state(Path(d)/'bad',jax,np,
                    dict(learner,optimizer=(Adam(np.array(40,np.int32),np.zeros(2,np.float32)),)),
                    shards,storage_cap=16<<20,reserve_bytes=1,**kwargs)

    def test_wp5_lossless_predecessor_alias(self):
        import jax
        from .lf1_p1_transaction import WP5EvidenceCapture,pack
        from .lf1_p1_chain import read_wp5_packet,WP5_PRE_ALIAS_MAGIC,PACKET_CAP
        # Cover the existing capture writer, not only an isolated encoder.
        with tempfile.TemporaryDirectory() as d:
            sink=WP5EvidenceCapture(Path(d),jax,np,attempt_bytes=16<<20,
                  reserve_bytes=1,packet_cap=PACKET_CAP,compact=True)
            value=dict(carry=np.arange(64*256,dtype=np.float32).reshape(64,256))
            raw=pack(jax,np,value)
            first=sink._persist('initial_reset_post_-1.leaf',raw)
            pre=sink._persist('pre_00.leaf',raw)
            target=Path(d)/'initial_reset_post_-1.leaf'
            alias=Path(d)/'pre_00.leaf'
            self.assertTrue(alias.read_bytes().startswith(WP5_PRE_ALIAS_MAGIC))
            self.assertLess(pre['bytes'],first['bytes'])
            self.assertEqual(read_wp5_packet(alias,pre,PACKET_CAP),raw)
            self.assertIs(read_wp5_packet(alias,pre,PACKET_CAP,expected=raw),raw)
            altered=value['carry'].copy();altered.flat[0]=-0.
            changed=pack(jax,np,dict(carry=altered))
            sink._persist('post_00.leaf',raw)
            different=sink._persist('pre_01.leaf',changed)
            self.assertFalse((Path(d)/'pre_01.leaf').read_bytes().startswith(WP5_PRE_ALIAS_MAGIC))
            self.assertEqual(read_wp5_packet(Path(d)/'pre_01.leaf',different,PACKET_CAP),changed)
            saved=target.read_bytes();target.write_bytes(saved[:-1]+bytes([saved[-1]^1]))
            with self.assertRaises(ValueError):read_wp5_packet(alias,pre,PACKET_CAP)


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
        self.assertEqual(assemble(recovered,indexed,trained),pack(next_state))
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
        def run(resident,window=None):
            r=t.WP5Rollout.__new__(t.WP5Rollout)
            r.jax,r.jp,r.np=jax,jp,np
            r.lanes,r.size,r.pilot_native=lanes,width,resident and window is None
            if window is not None:
                r.continuation_native=True
                r._hardware_profile=dict(resident_shards=window,controls=2)
                r._hardware_ticks=[]
            r.parts=[(SimpleNamespace(failed=False,pending=None),None,step)
                     for _ in range(lanes//width)]
            r.check_deadline=lambda:None
            r.check_resources=lambda:None
            return r._collect(carry,policy,jax.random.PRNGKey(17))
        with patch.object(t,'UNROLL',ticks):
            old,new=run(False),run(True)
        self.assertEqual(old[2].shape,(lanes,ticks))
        self.assertEqual(t.pack(jax,np,old),t.pack(jax,np,new))
        baseline=run(True,0)
        self.assertEqual(baseline[2].shape,(lanes,2))
        for window in (1,2,4,8):
            self.assertEqual(t.pack(jax,np,baseline),t.pack(jax,np,run(True,window)))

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
