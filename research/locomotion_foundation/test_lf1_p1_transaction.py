"""Synthetic normalization and optimizer-edge evidence; no Adam call."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
from . import lf1_p1_transaction as t

class LF1TransactionTest(unittest.TestCase):
    def norm(self,count,mean=0.,variance=0.,std=1.):
        a={"['normalizer'].count":np.array(count,np.float32)}
        for k,d in t.OBS.items():
            for name,v in [('mean',mean),('summed_variance',variance),('std',std)]:
                a["['normalizer']."+name+"['"+k+"']"]=np.full(d,v,np.float32)
        return a

    def test_wp5_direct_live_packet_identity(self):
        import copy,json,struct
        import jax
        from .fullstate import LEAF_MAGIC
        value=dict(a=np.array([-0.,1.],np.float32),b=np.array([0x7fc00000],np.uint32),
                   c=np.arange(12,dtype=np.int32).reshape(3,4).T,
                   scalar=np.array(3,np.int32),empty=np.empty((0,3),np.float64))
        raw=t.pack(jax,np,value)
        t.exact(t.flat(np,raw),t.flat(np,raw,jax=jax,expected=value),'direct identity')
        for changed in (dict(value,a=np.array([0.,1.],np.float32)),
                        dict(value,a=value['a'].astype(np.float64)),
                        dict(value,a=value['a'].reshape(1,2)),dict(value,other=1),
                        dict(value,a=np.array([-0.,2.],np.float32)),
                        dict(value,a=np.array([np.nan,1.],np.float32))):
            with self.assertRaises(ValueError):t.flat(np,raw,jax=jax,expected=changed)
        with self.assertRaises(ValueError):t.flat(np,raw,jax=jax,expected=value,cap=len(raw)-1)
        for bad in (raw[:-1]+bytes([raw[-1]^1]),raw+b'x'):
            with self.assertRaises(ValueError):t.flat(np,bad,jax=jax,expected=value)
        start=len(LEAF_MAGIC)+8
        end=start+int.from_bytes(raw[len(LEAF_MAGIC):start],'big')
        header=json.loads(raw[start:end]);payload=raw[end:]
        for kind in ('structure','dtype alias','leaf order'):
            h=copy.deepcopy(header);p=payload
            if kind=='structure':h['structure_sha256']='0'*64
            elif kind=='dtype alias':h['leaves'][0]['dtype']='float32'
            else:
                rows=h['leaves'];k=rows[0]['bytes'];l=rows[1]['bytes']
                p=payload[k:k+l]+payload[:k]+payload[k+l:];rows[0],rows[1]=rows[1],rows[0]
            meta=json.dumps(h,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            bad=LEAF_MAGIC+struct.pack('>Q',len(meta))+meta+p
            with self.assertRaises(ValueError):t.flat(np,bad,jax=jax,expected=value)

    def test_wp5_durable_evidence_budget_and_stop(self):
        import tempfile
        import jax
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'capture';p.mkdir()
            value=dict(bits=np.array([0x7fc00000,1],np.uint32))
            w=t.WP5EvidenceCapture(p,jax,np,attempt_bytes=65536,reserve_bytes=1,packet_cap=65536)
            w('physical_packet',0,value)
            name='physical_packet_00.leaf';receipt=w.receipts[name]
            raw=t.read_packet(p/name,receipt,65536)
            self.assertEqual(raw,t.pack(jax,np,value,65536))
            self.assertEqual((p/(name+'.receipt')).read_bytes(),t.canonical(receipt))
            self.assertEqual(w.used,len(raw)+len(t.canonical(receipt)))
            with self.assertRaises(ValueError):w('physical_packet',0,value)
            self.assertTrue(w.failed)
            with self.assertRaises(ValueError):w('physical_post',0,value)
            self.assertFalse((p/'physical_post_00.leaf').exists())
            q=Path(d)/'cap';q.mkdir()
            w=t.WP5EvidenceCapture(q,jax,np,attempt_bytes=1,reserve_bytes=1,packet_cap=65536)
            with self.assertRaises(ValueError):w('physical_packet',0,value)
            self.assertFalse(any(q.iterdir()))

    def test_wp5_lossless_compact_evidence_and_allocation(self):
        import tempfile
        import jax
        from pathlib import Path
        from .lf1_p1_chain import read_wp5_packet,WP5_COMPACT_MAGIC
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'capture';out.mkdir()
            w=t.WP5EvidenceCapture(out,jax,np,attempt_bytes=1048576,reserve_bytes=1,
                                   packet_cap=65536,compact=True)
            value=dict(bits=np.full(8192,0x7fc00000,np.uint32))
            w('physical_packet',0,value)
            name='physical_packet_00.leaf';raw=t.pack(jax,np,value,65536)
            receipt=w.receipts[name];stored=t.read_packet(out/name,receipt,65536)
            self.assertTrue(stored.startswith(WP5_COMPACT_MAGIC))
            self.assertLess(len(stored),len(raw))
            self.assertEqual(read_wp5_packet(out/name,receipt,65536),raw)
            self.assertIs(read_wp5_packet(out/name,receipt,65536,expected=raw),raw)
            report=w.resource_report()
            self.assertEqual(report['logical_leaf_bytes'],len(raw))
            self.assertEqual(report['stored_leaf_bytes'],len(stored))
            self.assertEqual(report['files'],2)
            self.assertGreaterEqual(report['allocated_bytes'],0)
            self.assertFalse(report['resource_qualified'])
            for i,bad in enumerate((stored+b'x',stored[:-1],stored[:16]+b'x'*32+stored[48:])):
                p=out/('bad_%d'%i)
                r=t.write_packet(p,bad,65536)
                with self.assertRaises(ValueError):read_wp5_packet(p,r,65536)
            with self.assertRaises(ValueError):read_wp5_packet(out/name,receipt,4096)
            with self.assertRaises(ValueError):read_wp5_packet(out/name,dict(receipt,sha256='0'*64),65536)

    def test_wp5_distinct_leaf_spans_reconstruct_failed_bits(self):
        import tempfile,jax,zlib,struct
        from pathlib import Path
        from .lf1_p1_chain import WP5_DISTINCT_MAGIC,encode_wp5_packet,read_wp5_packet
        cap=1<<20
        bits=np.arange(64*1024,dtype=np.uint32).reshape(64,-1)
        bits[-1,:3]=[0x7fc00001,0x80000000,0]
        other=bits.copy();other[-1,1]=0
        raw=t.pack(jax,np,dict(failed=dict(data=bits,solver=bits.copy(),near=other)),cap)
        stored=encode_wp5_packet(raw,cap)
        self.assertTrue(stored.startswith(WP5_DISTINCT_MAGIC))
        self.assertLess(len(stored),len(zlib.compress(raw,1)))
        with tempfile.TemporaryDirectory() as td:
            def read(name,packet):
                path=Path(td)/name
                return read_wp5_packet(path,t.write_packet(path,packet,cap),cap)
            self.assertEqual(read('ok',stored),raw)
            for name,payload in (('dense',raw),('compact',stored)):
                path=Path(td)/name
                receipt=t.write_packet(path,payload,cap)
                self.assertIs(read_wp5_packet(path,receipt,cap,expected=raw),raw)
                with self.assertRaises(ValueError):
                    read_wp5_packet(path,receipt,cap,expected=raw[:-1]+bytes([raw[-1]^1]))
            body=zlib.decompress(stored[48:])
            for i,(offset,value) in enumerate(((0,8193),(4,cap+1),(8,1),(12,cap),(16,0))):
                altered=bytearray(body)
                struct.pack_into('>I',altered,offset,value)
                with self.assertRaises(ValueError):read(str(i),stored[:48]+zlib.compress(altered))
            for i,packet in enumerate((stored[:-1],stored+b'x',stored[:16]+bytes(32)+stored[48:])):
                with self.assertRaises(ValueError):read('bad%d'%i,packet)

    def test_wp5_scoped_durable_journal_readback(self):
        import tempfile
        import jax
        from pathlib import Path
        from .lf1_r4_solver_exit_witness import read_wp2_operations
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'capture';p.mkdir()
            plan='a'*64
            w=t.WP5EvidenceCapture(p,jax,np,attempt_bytes=1048576,reserve_bytes=1,packet_cap=65536)
            w('physical_pre',0,dict(q=np.zeros((2,36),np.float32)))
            before=w.used
            j=w.operation_journal(0,plan,2)
            self.assertEqual(w.used-before,42*4096)
            for seq in range(21):
                kind='forward' if seq%2==0 else 'euler'
                j('BEGIN',kind,seq//2,2,{})
                j('END',kind,seq//2,2,dict(attempts=2,positive_trials=3) if kind=='forward' else {})
            report=read_wp2_operations(p/'control_00.operations',plan,0,full_control=True,wp5_lanes=2)
            self.assertEqual((report['lane_forwards'],report['lane_integrations'],report['solver_attempts'],
                              report['positive_trials']),(22,20,22,33))
            self.assertTrue(report['operation_sequence_complete'])
            self.assertFalse(report['runtime_authorized'] or report['retry_allowed'])
            with self.assertRaises(ValueError):
                read_wp2_operations(p/'control_00.operations',plan,0,full_control=True,wp5_lanes=1)
            with self.assertRaises(ValueError):
                read_wp2_operations(p/'control_00.operations',plan,0,full_control=True,wp4=True)
            w('reset_pre',0,dict(q=np.zeros(36,np.float32)))
            reset=w.operation_journal(0,plan,1,reset_only=True)
            reset('BEGIN','forward',0,1,{})
            pending=read_wp2_operations(p/'reset_00.operations',plan,0,horizon=0,wp5_lanes=1,wp5_reset=True)
            self.assertFalse(pending['actual_completion_known'] or pending['retry_allowed'])
            self.assertEqual(pending['host_forwards'],0)
            reset('END','forward',0,1,dict(attempts=1,positive_trials=1))
            complete=read_wp2_operations(p/'reset_00.operations',plan,0,horizon=0,wp5_lanes=1,wp5_reset=True)
            self.assertTrue(complete['operation_sequence_complete'])
            self.assertEqual((complete['lane_forwards'],complete['lane_integrations']),(1,0))
            with self.assertRaises(FileExistsError):w.operation_journal(0,plan,1,reset_only=True)
            self.assertTrue(w.failed)
            q=Path(d)/'cap';q.mkdir()
            small=t.WP5EvidenceCapture(q,jax,np,attempt_bytes=8191,reserve_bytes=1,packet_cap=65536)
            small('reset_pre',0,dict(q=np.zeros(36,np.float32)))
            with self.assertRaises(ValueError):small.operation_journal(0,plan,1,reset_only=True)
            self.assertFalse((q/'reset_00.operations').exists())

    def test_wp5_compact_last_tick_and_pending_append(self):
        import jax,tempfile
        from pathlib import Path
        from .lf1_r4_candidate import wp5_contract,wp4_cpu_argv
        from .lf1_r4_solver_exit_witness import read_wp2_operations
        plan=wp5_contract()
        self.assertEqual((plan['control_batches'],plan['max_reset_batches']),(4096,4224))
        self.assertEqual((plan['lanes'],plan['unroll'],plan['updates'],plan['reader_workers'],plan['deadline_seconds']),
                         (8192,32,40,16,10800))
        self.assertEqual(plan['reference_budget_seconds'],8400)
        self.assertFalse(plan['numerical_approved'] or plan['resource_qualified'] or plan['runtime_authorized'])
        from types import SimpleNamespace
        from unittest.mock import patch
        r=t.WP5Rollout.__new__(t.WP5Rollout)
        r.parts=[(SimpleNamespace(external=True),None,None)]
        with patch('time.monotonic',return_value=5000.):
            with self.assertRaises(ValueError):r.check_deadline()
            for deadline in (float('nan'),float('inf'),True,4999.,5000.):
                r.deadline=deadline
                with self.assertRaises(ValueError):r.check_deadline()
            r.deadline=5000.001
            r.check_deadline()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            argv=wp4_cpu_argv(p,p,p,None,p,'static',wp5=True)
            self.assertEqual(t.json.loads(argv[-1]),dict(run_static=True,wp5=True))
            sink=t.WP5EvidenceCapture(p,jax,np,attempt_bytes=1048576,reserve_bytes=1,
                packet_cap=65536,compact=True)
            n=plan['shard_lanes']
            sink('physical_pre',31,dict(ctrl=np.zeros((n,29),np.float32)))
            log=sink.operation_journal(31,'a'*64,n)
            path=p/'control_31.operations'
            def read():return read_wp2_operations(path,'a'*64,31,full_control=True,wp5_lanes=n)
            for i in range(21):
                kind=('forward','euler')[i%2]
                log('BEGIN',kind,i//2,n,{})
                if i==20:self.assertFalse(read()['actual_completion_known'])
                log('END',kind,i//2,n,{} if i%2 else dict(attempts=n,positive_trials=2*n))
            self.assertEqual(read()['lane_forwards'],11*n)
            self.assertEqual([x.name for x in path.iterdir()],['events.jsonl'])
            file=path/'events.jsonl'
            raw=file.read_bytes()
            for bad in (raw[:-1],raw+raw,raw.replace(b'"lanes":64',b'"lanes":63',1)):
                file.write_bytes(bad)
                with self.assertRaises(ValueError):read()

    def test_wp5_stop_reopen_pending_torn_and_durable_counts(self):
        import jax,tempfile
        from pathlib import Path
        from .lf1_r4_solver_exit_witness import read_wp5_stop
        from .lf1_r4_candidate import wp5_contract
        plan='7'*64
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d)/('lf1_wp5_once_'+plan)
            root=slot/'shard_000';root.mkdir(parents=True)
            s=t.WP5EvidenceCapture(root,jax,np,attempt_bytes=1048576,reserve_bytes=1,
                                   packet_cap=65536,compact=True)
            s('physical_pre',0,dict(ctrl=np.zeros((64,29),np.float32)))
            j=s.operation_journal(0,plan,64)
            j('BEGIN','forward',0,64,{})
            pending=read_wp5_stop(slot,plan)
            self.assertEqual(pending['pending'][0]['kind'],'forward')
            self.assertEqual(pending['missing_shards'],127)
            self.assertEqual(pending['recorded_complete_counts']['lane_forwards'],0)
            self.assertEqual(pending['charged_caps']['lane_forwards'],wp5_contract()['max_lane_forwards'])
            j('END','forward',0,64,dict(attempts=8,positive_trials=40))
            s('physical_packet',0,dict(bits=np.array([0x7fc00000],np.uint32)))
            r=read_wp5_stop(slot,plan)
            self.assertEqual(r['recorded_complete_counts'],dict(lane_forwards=64,lane_integrations=0,
                             solver_attempts=8,positive_trials=40))
            self.assertEqual(r['serialized_bytes'],s.resource_report()['serialized_bytes'])
            self.assertFalse(r['actual_completion_known'] or r['retry_allowed'])
            with self.assertRaises(ValueError):read_wp5_stop(slot,'e'*64)
            log=root/'control_00.operations'/'events.jsonl'
            log.write_bytes(log.read_bytes()[:-1])
            bad=read_wp5_stop(slot,plan)
            self.assertEqual(bad['issues'],['shard_000/control_00.operations'])
            self.assertFalse(bad['runtime_authorized'])

            from .lf1_p0 import JournalWriter,header
            h=header(1,'1'*64,'2'*64,'3'*40,plan,'4'*64)
            writer=JournalWriter(slot/'journal.jsonl',h)
            writer.append(dict(kind='collect_begin',rollout=0,before=h['initial']))
            writer.append(dict(kind='pre_sgd',rollout=0,controls=t.ROWS,behavior_packet=plan,
                               physical_packet=plan,gae_packet=plan))
            writer.append(dict(kind='sgd_begin',rollout=0,update=0))
            writer.close()
            review=read_wp5_stop(slot,plan)
            self.assertEqual(review['training_prefix']['attempted_updates'],1)
            self.assertEqual(review['training_prefix']['completed_updates'],0)
            self.assertIn('physical/collection mismatch',review['issues'])
            writer.path.write_bytes(writer.path.read_bytes()[:-1])
            review=read_wp5_stop(slot,plan)
            self.assertIsNone(review['training_prefix'])
            self.assertEqual(review['charged_optimizer_cap'],40)
            self.assertIn('journal.jsonl',review['issues'])
        # C2 variable-forward cold accounting, including an incomplete
        # correction BEGIN, must not be interpreted as historical R5.
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d)/('lf1_wp5_once_'+plan)
            root=slot/'shard_000';root.mkdir(parents=True)
            s=t.WP5EvidenceCapture(root,jax,np,attempt_bytes=1048576,reserve_bytes=1,
                                   packet_cap=65536,compact=True)
            s('physical_pre',0,dict(ctrl=np.zeros((64,29),np.float32)))
            j=s.operation_journal(0,plan,64,c2_held=True)
            j('BEGIN','forward',0,64,{})
            j('END','forward',0,64,dict(attempts=64,positive_trials=64))
            j('BEGIN','forward',1,2,{},lane_ids=[1,3])
            pending=read_wp5_stop(slot,plan,c2_held=True)
            self.assertEqual(pending['recorded_complete_counts']['lane_forwards'],64)
            self.assertEqual(pending['c2_completed_correction_lane_forwards'],0)
            self.assertEqual(pending['c2_pending_correction_lane_forwards'],2)
            self.assertEqual(pending['charged_caps']['lane_forwards'],wp5_contract(c2_held=True)['worst_case_lane_forwards'])
            self.assertIn('shard_000/control_00.operations',read_wp5_stop(slot,plan)['issues'])
            j('END','forward',1,2,dict(attempts=2,positive_trials=2),lane_ids=[1,3])
            settled=read_wp5_stop(slot,plan,c2_held=True)
            self.assertEqual(settled['recorded_complete_counts']['lane_forwards'],66)
            self.assertEqual(settled['c2_completed_correction_lane_forwards'],2)
            self.assertEqual(settled['c2_pending_correction_lane_forwards'],0)
            self.assertFalse(settled['runtime_authorized'] or settled['retry_allowed'])
            # A segment without its final root must be visible to cold STOP.
            s._persist('c2_group_00_00.leaf',t.pack(jax,np,dict(bits=np.zeros(2,np.uint32)),65536))
            self.assertIn('shard_000/c2_group_00_00.leaf',read_wp5_stop(slot,plan,c2_held=True)['issues'])

    def test_wp5_incremental_empty_reset_never_certifies_root(self):
        import jax,tempfile
        from pathlib import Path
        from .lf1_r4_solver_exit_witness import read_wp5_reset_lineage
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            s=t.WP5EvidenceCapture(root,jax,np,attempt_bytes=1048576,reserve_bytes=1,
                                   packet_cap=65536,compact=True)
            s('terminal',31,dict(closed=np.zeros(64,np.bool_),reset_keys=np.zeros((64,2),np.uint32)))
            for phase in ('reset_key','reset_pre','reset_packet','reset_post','reset_delivery'):
                s(phase,0,dict(old=np.array(0)))
            def review(**kw):
                return read_wp5_reset_lineage(jax,np,root,s.receipts,31,'a'*64,{},{},{},**kw)
            live=review(reset_start=1)
            self.assertEqual(live['reset_batches'],1)
            self.assertEqual(live['reset_count'],0)
            self.assertFalse(live['reset_key_Data_lineage_verified'])
            with self.assertRaises(KeyError):review()
            with self.assertRaises(ValueError):review(reset_start=2)

    def test_wp5_wide_actor_fp32_normalizer_abstract(self):
        import jax,jax.numpy as jp,optax
        from brax.training.agents.ppo import losses,networks
        from brax.training.acme import running_statistics as stats,specs
        from brax.training import types
        from .lf1_p1_learner import make_production_audit
        with jax.experimental.enable_x64():
            _,_,network=make_production_audit(jax,jp,optax,networks,losses,stats,specs,
                                              return_network=True,wp5=True)
            result=t.wp5_learner_abstract(jax,jp,optax,stats,losses,network,types,specs)
            self.assertTrue(jax.config.x64_enabled)
            self.assertEqual(result['policy_shape'],[8192,29])
            self.assertEqual(result['rollout_shape'],[8192,32])
            self.assertEqual(result['minibatch_shape'],[1024,32])
            self.assertEqual(result['numerical_optimizer_updates'],0)
            self.assertFalse(result['runtime_authorized'])
            initialize,_,_=make_production_audit(jax,jp,optax,networks,losses,stats,specs,
                                               return_network=True,wp5=True,pilot_held=True)
            # Observation-only fixture, no G1 state or optimizer update.
            from collections import namedtuple
            Fixture=namedtuple('Fixture','obs')
            state=initialize(123,lambda key:dict(state=Fixture({k:jp.zeros((256,d),jp.float32) for k,d in t.OBS.items()})))
            self.assertEqual(state['optimizer_updates'],0)
            self.assertEqual(state['env_steps'],0)
            obs={k:jp.zeros((256,32,d),jp.float32) for k,d in t.OBS.items()}
            _,report=t.bind_normalizer(jax,np,stats,state['normalizer'],obs,0,pilot_held=True)
            self.assertEqual(report['rows'],8192)
            self.assertEqual(report['count_after'],8192)
            with self.assertRaises(ValueError):t.bind_normalizer(jax,np,stats,state['normalizer'],obs,0)
            with self.assertRaises(ValueError):make_production_audit(jax,jp,optax,networks,losses,stats,specs,pilot_held=True)

    def test_wp5_independent_reset_packet_before_delivery(self):
        # Fixture tests provenance/acceptance routing, not native dynamics.
        import tempfile
        import jax
        from pathlib import Path
        from collections import namedtuple
        from unittest.mock import patch
        from .lf1_r4_solver_exit_witness import read_wp5_reset_packet
        D=namedtuple('ResetData',['qpos','qvel','ctrl']+['spare%03d'%i for i in range(119)])
        q=np.zeros(36,np.float32);q[3]=1
        v=np.zeros(35,np.float32);u=q[7:].copy()
        data=D(q,v,u,*[np.zeros((),np.float32) for i in range(119)])
        counter=lambda x:np.array(x,np.int32)
        tol=np.array(1e-6,np.float32)
        packet=dict(mode=counter(1),stage=counter(0),forwards=counter(1),
            integrations=counter(0),prefix=(),failed={},endpoint=dict(qpos=q,qvel=v,
            trace=dict(ctrl=u),solver=dict(exit=dict(tolerance=tol),history=dict(attempts=counter(1),
            history=dict(count=counter(1)))),mass=np.eye(35),physical=dict(ctrl=u),contact=dict(reset_valid=np.array(True))))
        inputs=dict(model={},identity=dict(model_copy=dict(options=dict(tolerance=float(tol)))))
        limits=dict(reset_quat_error=1e-5,range_abs=1e-6,force_abs=1e-5)
        sr=dict(measurement_valid=True,decision_agreement=True,frozen_gradient_comparison=True,
                frozen_returned_balance_comparison=True,attempts=1,positive_trials=1,boundary_residual_max=dict(force=0.))
        pr=dict(contact_measurement_valid=True,strict_contact_screen=True,range_error_max=0.,
                force_error_max=0.,range_excess_max=dict(ctrl=0.))
        module='research.locomotion_foundation.lf1_r4_solver_exit_witness.'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'capture';p.mkdir();plan='a'*64
            w=t.WP5EvidenceCapture(p,jax,np,attempt_bytes=1048576,reserve_bytes=1,packet_cap=65536)
            w('reset_pre',0,data)
            journal=w.operation_journal(0,plan,1,reset_only=True)
            journal('BEGIN','forward',0,1,{})
            journal('END','forward',0,1,dict(attempts=1,positive_trials=1))
            w('reset_packet',0,packet)
            def read(**kw):return read_wp5_reset_packet(p,0,w.receipts,plan,inputs,limits,dict(layout={}),**kw)
            with patch(module+'read_wp2_solve',return_value=sr),patch(module+'read_wp2_physical',return_value=pr):
                # All lanes in one journal and one endpoint, including a
                # negative case where only the final contact flag is false.
                for bad in (False,True):
                    out=Path(d)/('batch'+str(bad));out.mkdir()
                    sink=t.WP5EvidenceCapture(out,jax,np,attempt_bytes=1048576,reserve_bytes=1,
                        packet_cap=65536,compact=True)
                    tile=lambda tree:jax.tree_util.tree_map(lambda v:np.stack([v]*3),tree)
                    batch=tile(data)
                    end=tile(packet['endpoint'])
                    end['contact']['reset_valid'][2]=not bad
                    sink('reset_pre',0,batch)
                    log=sink.operation_journal(0,plan,3,reset_only=True)
                    log('BEGIN','forward',0,3,{})
                    log('END','forward',0,3,dict(attempts=3,positive_trials=3))
                    sink('reset_packet',0,dict(packet,endpoint=end))
                    result=read_wp5_reset_packet(out,0,sink.receipts,plan,inputs,limits,dict(layout={}))
                    self.assertIs(result['accepted_reset'],not bad)
                    if not bad:
                        sink('reset_post',0,batch)
                        self.assertTrue(read_wp5_reset_packet(out,0,sink.receipts,plan,inputs,limits,
                            dict(layout={}),post=True)['post_transport_verified'])
                self.assertTrue(read()['accepted_reset'])
                self.assertFalse(read()['reset_sampling_verified'])
                with patch(module+'read_wp2_solve',return_value=dict(sr,frozen_gradient_comparison=False)):
                    self.assertFalse(read()['accepted_reset'])
                w('reset_post',0,data)
                self.assertTrue(read(post=True)['post_transport_verified'])
                with self.assertRaises(ValueError):read()
                with patch(module+'read_wp2_solve',return_value=dict(sr,frozen_gradient_comparison=False)):
                    with self.assertRaises(ValueError):read(post=True)

    def test_wp5_preaccept_before_successor(self):
        import tempfile
        import jax
        from pathlib import Path
        from collections import namedtuple
        from unittest.mock import patch
        from .lf1_r4_solver_exit_witness import read_wp5_physical_edge
        D=namedtuple('BatchData',['qpos','qvel','ctrl']+['spare%03d'%i for i in range(119)])
        S=namedtuple('BatchState','data')
        q=np.zeros((2,36),np.float32);q[:,3]=1
        v=np.zeros((2,35),np.float32);u=q[:,7:].copy()
        d=D(q,v,u,*[np.zeros(2,np.float32) for i in range(119)])
        carry=dict(state=S(d),reset_keys=np.zeros((2,2),np.uint32),episodes=np.zeros(2,np.int32))
        fields=('requested','applied','lower','upper','correction','neutral_conflict',
                'initial_outside','outward_risk','reach_within_joint','force_rounding_bound')
        proposal={k:u.copy() for k in fields}
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'capture';out.mkdir();plan='a'*64
            w=t.WP5EvidenceCapture(out,jax,np,attempt_bytes=1048576,reserve_bytes=1,packet_cap=65536)
            w('initial_reset_post',-1,carry);w('pre',0,carry)
            w('physical_pre',0,dict(state=d,action=u,requested=u,proposal=proposal))
            j=w.operation_journal(0,plan,2)
            for seq in range(21):
                kind='forward' if seq%2==0 else 'euler'
                j('BEGIN',kind,seq//2,2,{})
                j('END',kind,seq//2,2,dict(attempts=2,positive_trials=2) if kind=='forward' else {})
            w('physical_packet',0,dict(fixture=np.zeros((),np.int32)))
            module='research.locomotion_foundation.lf1_r4_solver_exit_witness.'
            def read(ops=None,**kw):
                return read_wp5_physical_edge(jax,out,0,w.receipts,ops,{},{},{},
                                              journal_plan_sha256=plan,preaccept=True,**kw)
            with patch(module+'reconcile_wp2_packet',return_value=dict(stage=0,accepted_control=True)) as ref:
                report=read()
                self.assertTrue(report['preaccept_only'] and report['journal_origin_verified'])
                self.assertFalse(report['learning_transport_verified'])
                self.assertEqual(ref.call_args.args[1]['lane_forwards'],22)
                with self.assertRaises(ValueError):read({})
                w('terminal',0,carry)
                with self.assertRaises(ValueError):read()

    def test_wp5_live_edge_reuse_and_cold_replay(self):
        """Isolate reader lifecycle from solver math with a typed transport fixture."""
        import jax,tempfile
        from pathlib import Path
        from collections import namedtuple
        from unittest.mock import patch
        from . import lf1_r4_solver_exit_witness as reader
        from .lf1_r4_candidate import WP5_SHARD as n
        D=namedtuple('Data',['qpos','qvel','ctrl']+['spare%d'%i for i in range(119)])
        S=namedtuple('State','data obs info metrics reward done')
        T=namedtuple('Transition','action extras')
        z=np.zeros(n,np.float32)
        q=np.zeros((n,36),np.float32);v=q[:,:35];u=q[:,:29]
        data=D(q,v,u,*([z]*119))
        state=S(data,dict(state=z),dict(lf0_reward_raw=dict(x=z)),{'reward/x':z},z,z)
        carry=dict(state=state,reset_keys=np.zeros((n,2),np.uint32),episodes=z)
        proposal=dict.fromkeys(('requested','applied','lower','upper','correction','neutral_conflict',
            'initial_outside','outward_risk','reach_within_joint','force_rounding_bound'),u)
        ex=dict(lf0_target=u,lf0_applied_target=u,lf0_physical=dict(ctrl=u),
            lf0_wp5_target=dict(proposal=proposal,start_qpos=q,start_qvel=v),
            lf0_substeps=dict(trace=dict(x=z[:,None]),maxima=dict(x=z),positive_counts=dict(x=z.astype(np.int32))),
            lf0_wp4_learner_boundary=dict(x=z))
        inputs=dict(model={},identity=dict(model_copy=dict(options=dict(tolerance=1e-8))))
        limits={'test':1}
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        entered=Event()
        def reconcile(*args,decoded_out,**kw):
            entered.set()
            decoded_out.update(prefix=[dict(physics=dict(input_qpos=q,input_qvel=v,physical=dict(x=z),
                trace=dict(post_qpos=q,post_qvel=v)))],endpoint=dict(qpos=q,qvel=v,
                trace=dict(ctrl=u),physical=dict(ctrl=u)))
            return dict(accepted_control=True,reports=[{}]*n)
        plan='a'*64
        with tempfile.TemporaryDirectory() as d, patch.object(reader,'read_wp4_learner_boundary'), \
                patch.object(reader,'read_wp5_reset_edge',return_value=dict(closed_lanes=0)), \
                patch.object(reader,'read_wp5_reset_lineage',return_value=dict(current_group_verified=True,reset_count=0)), \
                patch.object(reader,'reconcile_wp2_packet',side_effect=reconcile) as ref:
            root=Path(d)
            w=t.WP5EvidenceCapture(root,jax,np,attempt_bytes=1<<23,reserve_bytes=1,packet_cap=1<<21,compact=True)
            w('initial_reset_post',-1,carry)
            def begin(tick):
                w('pre',tick,carry)
                w('physical_pre',tick,dict(state=data,action=u,requested=u,proposal=proposal))
                j=w.operation_journal(tick,plan,n)
                for i in range(21):
                    kind='forward' if i%2==0 else 'euler'
                    j('BEGIN',kind,i//2,n,{})
                    j('END',kind,i//2,n,dict(attempts=n,positive_trials=n) if kind=='forward' else {})
            begin(0)
            def edge(tick=0,**kw):
                return reader.read_wp5_physical_edge(jax,root,tick,w.receipts,None,inputs,limits,
                    dict(layout={}),journal_plan_sha256=plan,**kw)
            writer=ThreadPoolExecutor(max_workers=1)
            self.addCleanup(writer.shutdown)
            ledger=dict(pending=None,writing=None,writer=writer,edges={},cap=4096)
            token=reader._wp5_live.set(ledger)
            try:
                persist=w._persist
                def after_replay_starts(name,raw):
                    if not entered.wait(5):raise TimeoutError('serialized evidence')
                    return persist(name,raw)
                with patch.object(w,'_persist',side_effect=after_replay_starts):
                    w('physical_packet',0,dict(x=z))
                    payload=ledger['writing'][2]
                    edge(preaccept=True)
                self.assertIs(ref.call_args.args[0],payload)
                self.assertIsNone(ledger['writing'])
                self.assertIsNotNone(ledger['pending'])
                with self.assertRaises(ValueError):edge(preaccept=True)
                w('physical_post',0,dict(raw=data,evaluated=data))
                w('terminal',0,carry);w('post',0,carry)
                w('transition',0,T(u,dict(state_extras=ex)))
                limits['test']=2
                with self.assertRaisesRegex(ValueError,'preaccepted physical identity'):edge(reset_start=1)
                limits['test']=1
                edge(reset_start=1)
                # End-of-rollout sentinel is checked separately by the full reader.
                w.receipts['transition_31.leaf']=w.receipts['transition_00.leaf']
                edge(completed_rollout=True)
                path=root/'physical_packet_00.leaf'
                old=path.read_bytes();path.write_bytes(old[:-1]+bytes([old[-1]^1]))
                with self.assertRaisesRegex(ValueError,'artifact digest'):edge(completed_rollout=True)
                path.write_bytes(old)
                edge(completed_rollout=True)
                with self.assertRaises(ValueError):edge(completed_rollout=True)
                self.assertEqual(ref.call_count,1)
            finally:reader._wp5_live.reset(token)
            # Cold reader may overlap only this authenticated packet read
            # with metadata. The same independent reference still executes.
            from . import lf1_p1_chain as chain
            started=Event();released=Event();actual_read=chain.read_wp5_packet
            def overlap(path,*args,**kw):
                if path.name=='physical_packet_00.leaf':
                    started.set()
                    if not released.wait(5):raise TimeoutError('cold read not overlapped')
                if path.name=='physical_pre_00.leaf':
                    if not started.wait(5):raise TimeoutError('cold read not started')
                    released.set()
                return actual_read(path,*args,**kw)
            group_token=reader._wp5_workers.set((None,None,16,writer))
            try:
                with patch.object(chain,'read_wp5_packet',side_effect=overlap):
                    edge(completed_rollout=True)
                self.assertTrue(started.is_set() and released.is_set())
                path=root/'physical_packet_00.leaf'
                old=path.read_bytes();path.write_bytes(old[:-1]+bytes([old[-1]^1]))
                try:
                    with self.assertRaisesRegex(ValueError,'artifact digest'):edge(completed_rollout=True)
                finally:path.write_bytes(old)
            finally:reader._wp5_workers.reset(group_token)
            self.assertEqual(ref.call_count,2)
            # New isolated scope, fail durable I/O even with successful arithmetic.
            ledger=dict(pending=None,writing=None,writer=writer,edges={},cap=4096)
            token=reader._wp5_live.set(ledger)
            try:
                begin(1)
                with patch.object(t,'write_packet',side_effect=OSError('disk full')):
                    w('physical_packet',1,dict(x=z))
                    with self.assertRaisesRegex(OSError,'disk full'):edge(1,preaccept=True)
                self.assertEqual(ref.call_count,3)
                self.assertIsNone(ledger['writing'])
                self.assertTrue(w.failed)
                self.assertIsNone(ledger['pending'])
                self.assertNotIn('physical_packet_01.leaf',w.receipts)
                with self.assertRaises(ValueError):w('terminal',1,carry)
            finally:reader._wp5_live.reset(token)

    def test_wp5_transaction_deadline_and_authority(self):
        from .lf1_r4_candidate import wp5_contract
        from .lf1_r4_solver_exit_witness import wp5_replay_projection
        contract=wp5_contract()
        a=dict(elapsed_ns=1,parallel_ns=1,write_readback_ns=1,read_ns=1,recheck_ns=1,
               pack_ns=1,post_replay_ns=1,post_scalar_identity=True,
               packet_bytes=20,stored_bytes=10,device='8:2')
        def review(b):return wp5_replay_projection([a,b],contract,'8:2')
        self.assertFalse(review(a)['replay_deadline_risk'])
        self.assertEqual(review(a)['transaction_replay_projection_ns'],5*contract['control_batches'])
        # 4096 groups times 1 s is below the reference screen, not an actual native PASS.
        self.assertFalse(review(dict(a,parallel_ns=10**9))['replay_deadline_risk'])
        over=contract['reference_budget_seconds']*10**9//contract['control_batches']+1
        for k in ('recheck_ns','parallel_ns','read_ns','post_replay_ns','pack_ns'):
            self.assertTrue(review(dict(a,**{k:over}))['replay_deadline_risk'])
        for k in ('write_readback_ns','elapsed_ns'):
            with self.assertRaises(ValueError):review(dict(a,**{k:2}))
        self.assertTrue(review(dict(a,device='8:3'))['replay_deadline_risk'])
        combined=wp5_replay_projection([a,a],contract,'8:2',
            learner_probe=dict(fused_ns=[60*10**9,60*10**9]))
        self.assertEqual(combined['learner_reference_projection_ns'],4800*10**9)
        self.assertFalse(combined['replay_deadline_risk'])
        self.assertFalse(combined['native_overhead_measured'])
        exact=(contract['reference_budget_seconds']*10**9-5*contract['control_batches'])//(2*contract['updates'])
        for delta,risk in ((-1,False),(0,True),(1,True)):
            edge=wp5_replay_projection([a,a],contract,'8:2',
                learner_probe=dict(fused_ns=[exact+delta,exact+delta]))
            self.assertEqual(edge['replay_deadline_risk'],risk)
        with self.assertRaisesRegex(ValueError,'resource margin'):
            wp5_replay_projection([a,a],dict(contract,reference_budget_seconds=contract['deadline_seconds']),'8:2')
        warm=[dict(a,control=i) for i in (0,1,0,1)]
        first=[dict(a,control=i,parallel_ns=10**9) for i in (0,1)]
        timing=dict(startup_ns=100,shutdown_ns=200,workers=contract['reader_workers'])
        adjusted=wp5_replay_projection(warm,contract,'8:2',pool_timing=timing,warmup_probes=first)
        self.assertEqual(adjusted['reader_pool_and_warmup_projection_ns'],2*(300+2*(10**9+4)))
        self.assertEqual(adjusted['transaction_replay_projection_ns'],
                         5*contract['control_batches']+adjusted['reader_pool_and_warmup_projection_ns'])
        self.assertEqual(adjusted['steady_state_samples'],4)
        self.assertFalse(adjusted['full_rollout_measured'])
        with self.assertRaises(ValueError):
            wp5_replay_projection(warm,contract,'8:2',pool_timing=dict(timing,workers=1),warmup_probes=first)
        with self.assertRaises(ValueError):
            wp5_replay_projection(warm[:2],contract,'8:2',pool_timing=timing,warmup_probes=first)
        self.assertTrue(wp5_replay_projection(warm,contract,'8:2',pool_timing=timing,
            warmup_probes=[dict(first[0],device='8:3'),first[1]])['replay_deadline_risk'])
        from .lf1_r4_solver_exit_witness import read_wp5_exit
        with self.assertRaises((ValueError,KeyError)):
            read_wp5_exit('.',dict(plan_sha256='a'*64),{},dict(plan_sha256='a'*64,within_limits=False))
        with self.assertRaises(ValueError):review(dict(a,elapsed_ns=True))
        with self.assertRaises(ValueError):review(dict(a,post_scalar_identity=False))
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t.WP5Rollout.transaction(None,None,None,None)
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t.require_production_authority()

    def test_scoped_rollout_admission_operation_budget(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl'
            w=t.OperationJournal(p,1,max_rollouts=1)
            w('reset',t.LANES,'begin');w('reset',t.LANES,'end')
            for _ in range(t.UNROLL):
                w('control',t.LANES,'begin');w('control',t.LANES,'end')
            w.verify_rollout(0,[0]*t.UNROLL)
            before=p.read_bytes()
            with self.assertRaisesRegex(ValueError,'scoped operation cap'):
                w('control',t.LANES,'begin')
            self.assertTrue(w.closed)
            self.assertEqual(p.read_bytes(),before)
            with self.assertRaises(ValueError):w.receipt()
            q=Path(d)/'complete.jsonl'
            w=t.OperationJournal(q,1,max_rollouts=1)
            w('reset',t.LANES,'begin');w('reset',t.LANES,'end')
            for _ in range(t.UNROLL):
                w('control',t.LANES,'begin');w('control',t.LANES,'end')
            w.verify_rollout(0,[0]*t.UNROLL);w.close()
            self.assertEqual(w.receipt()['sha256'],t.sha(q.read_bytes()))

    def test_pre_sgd_fullstate_frozen_learner_and_anchor(self):
        import jax
        from .lf1_p1_chain import anchor_from_state
        raw=self.fresh_state_packet()
        collected=self.fresh_state_packet(1)
        _,_,b=t.read_state(np,raw,t.sha(raw),0)
        _,_,c=t.read_state(np,collected,t.sha(collected),0)
        def anchor(g):
            return t.pack(jax,np,{k[2:-2]:v for k,v in anchor_from_state(g).items()})
        # A minimal packet with the exact typed params/normalizer paths.
        weights=t.pack(jax,np,dict(params={'p':np.zeros(2,np.float32)},
                                    normalizer={'mean':np.zeros(2,np.float32)}))
        r=t.bind_pre_sgd_fullstate(np,raw,collected,weights,anchor(b),anchor(c),rollout=0)
        self.assertTrue(r['typed_collection_edge_verified'])
        self.assertFalse(r['committed'])
        with self.assertRaises(ValueError):
            t.bind_pre_sgd_fullstate(np,raw,collected,weights,anchor(b),anchor(b),rollout=0)
        bad=t.pack(jax,np,dict(params={'p':np.ones(2,np.float32)},
                                normalizer={'mean':np.zeros(2,np.float32)}))
        with self.assertRaises(ValueError):
            t.bind_pre_sgd_fullstate(np,raw,collected,bad,anchor(b),anchor(c),rollout=0)

    def test_distinct_rollout_admission_hard_hold_and_budget(self):
        import inspect
        p=t.rollout_admission_contract()
        self.assertEqual(p['shape'],[8192,32])
        self.assertEqual(p['control_cap'],262144)
        self.assertEqual(p['reset_cap'],270336)
        self.assertEqual(p['backward_cap'],0)
        self.assertEqual(p['optimizer_updates'],0)
        self.assertFalse(p['runtime_authorized'])
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._rollout_admission_candidate(None,None,None)
        loader=t.prepare_rollout_admission_loader()
        with self.assertRaisesRegex(RuntimeError,'rollout admission HELD'):
            loader(None,None,None)
        source=inspect.getsource(t._rollout_admission_candidate)
        self.assertNotIn('_candidate_rollout(',source)
        self.assertNotIn('compiled_gradient(',source)
        self.assertIn('max_rollouts=1',source)

    def test_normalizer_welford_diagnostic_and_count(self):
        obs={k:np.stack([np.zeros((2,d),np.float32),np.full((2,d),2,np.float32)])
             for k,d in t.OBS.items()}
        r=t.normalizer_reference(np,self.norm(0),self.norm(4,1,4,1),obs,rows=4,previous_count=0)
        self.assertEqual(r['count_after'],4)
        self.assertTrue(all(v==0 for x in r['errors'].values() for v in x.values()))
        self.assertIsNone(r['independent_numeric_gate'])
        with self.assertRaises(ValueError):
            t.normalizer_reference(np,self.norm(0),self.norm(5),obs,rows=4)

    def test_normalizer_nonfresh_and_schema(self):
        obs={k:np.full((2,2,d),3,np.float32) for k,d in t.OBS.items()}
        r=t.normalizer_reference(np,self.norm(4,1,4,1),
                                 self.norm(8,2,12,np.sqrt(1.5)),obs,rows=4,previous_count=4)
        self.assertEqual(r['count_after'],8)
        self.assertEqual(r['errors']['state']['mean'],0)
        with self.assertRaises(ValueError):
            t.normalizer_reference(np,self.norm(4),self.norm(8),obs,rows=4,previous_count=0)
        with self.assertRaises(ValueError):
            t.normalizer_reference(np,self.norm(4),self.norm(8,std=0),obs,rows=4)

    def test_loss_input_identity_and_tamper(self):
        def z(*s):return np.zeros(s,np.float32)
        b=dict(obs=z(2,3,103),raw=z(2,3,29),action=z(2,3,29),delivered=z(2,3))
        g=dict(obs=z(2,3,216),last_obs=z(2,216),reward=z(2,3),discount=z(2,3),truncation=z(2,3))
        d=NS(observation={'state':b['obs'].copy(),'privileged_state':g['obs'].copy()},
             next_observation={'privileged_state':g['obs'].copy()},action=b['action'].copy(),
             reward=g['reward'].copy(),discount=g['discount'].copy(),
             extras={'policy_extras':{'raw_action':b['raw'].copy(),'log_prob':b['delivered'].copy()},
                     'state_extras':{'truncation':g['truncation'].copy()}})
        self.assertTrue(t.bind_loss_inputs(np,d,b,g,lanes=2,unroll=3))
        d.observation['state'][0,0,0]=-0.
        with self.assertRaises(ValueError):t.bind_loss_inputs(np,d,b,g,lanes=2,unroll=3)
        d.observation['state'][0,0,0]=0.
        d.next_observation['privileged_state'][0,-1,0]=1.
        with self.assertRaises(ValueError):t.bind_loss_inputs(np,d,b,g,lanes=2,unroll=3)

    def test_optimizer_edge_schema_count_and_no_false_commit(self):
        p="['params'].policy";c="['optimizer'][1][0].count";m="['optimizer'][1][0].mu"
        arr=lambda x:np.array([x],np.float32)
        a={p:arr(1),c:np.array(0,np.int32),m:arr(0)}
        b={p:arr(1.25),c:np.array(1,np.int32),m:arr(.1)}
        r=t.bind_optimizer_edge(np,a,b,{p:arr(.5)},{p:arr(.25)})
        self.assertEqual(r['adam_count'],1)
        self.assertEqual(r['parameter_add_max_error'],0)
        self.assertFalse(r['adam_arithmetic_verified'])
        self.assertFalse(r['committed'])
        b[c]=np.array(2,np.int32)
        with self.assertRaises(ValueError):t.bind_optimizer_edge(np,a,b,{p:arr(.5)},{p:arr(.25)})

    def test_optimizer_edge_reject_nonfinite_and_missing_gradient(self):
        p="['params'].policy";c="['optimizer'][1][0].count";m="['optimizer'][1][0].mu"
        arr=lambda x:np.array([x],np.float32)
        a={p:arr(1),c:np.array(0,np.int32),m:arr(0)}
        b={p:arr(1),c:np.array(1,np.int32),m:arr(0)}
        with self.assertRaises(ValueError):t.bind_optimizer_edge(np,a,b,{}, {p:arr(0)})
        with self.assertRaises(ValueError):t.bind_optimizer_edge(np,a,b,{p:arr(np.inf)},{p:arr(0)})

    def test_actual_transaction_hard_held(self):
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._candidate_rollout(None,None,None,None,None,None,None,None,None,
                root=None,rollout_path=None,manifest_receipt=None,model=None,limits=None,
                journal=None,local_rollout=0)


    def test_wp5_proposed_learner_gate_fail_closed(self):
        from .lf1_r4_candidate import wp5_contract
        leaf=dict(elements=1,reference_l2=0.,error_l2=0.,max_abs_error=0.)
        leaves={str(i):dict(leaf) for i in range(18)}
        leaves['17']['elements']=457979-17
        g=dict(gradient_leaves=18,gradient_elements=457979,
               clip_relevant_tie_rows=0,clip_branch_mismatch_rows=0,
               advantage_normalization_max_error=0.,ratio_max_error=0.,
               comparison=dict(comparison_complete=True,leaves=leaves))
        loss=dict(advantage_max_error=0.,ratio_max_error=0.,metric_errors=
                  dict(policy_loss=0.,v_loss=0.,entropy_loss=0.,total_loss=0.))
        adam=dict(proposal_scaled_errors=dict(mu=0.,nu=0.,update=0.,param=0.))
        acceptance=wp5_contract()['learner_acceptance']
        self.assertEqual(wp5_contract(pilot_held=True)['learner_acceptance'],acceptance)
        self.assertEqual(wp5_contract(pilot_native=True)['learner_acceptance'],acceptance)
        self.assertTrue(t.wp5_learning_gate(np,dict(g,rows=32768))['gradient_proposal_pass'])
        with self.assertRaisesRegex(ValueError,'WP5 C2 planning scope'):
            t.wp5_learning_gate(np,dict(g,rows=1024),pilot_held=1)
        for pilot,rows,other in ((False,32768,1024),(True,1024,32768)):
            with self.subTest(pilot=pilot):
                gradient=dict(g,rows=rows)
                report=t.wp5_learning_gate(np,gradient,adam=adam,loss=loss,pilot_held=pilot)
                for key in ('gradient_proposal_pass','adam_proposal_pass','loss_proposal_pass'):
                    self.assertTrue(report[key])
                self.assertFalse(report['accepted'] or report['numerical_approved'] or report['runtime_authorized'])
                for tampered in (dict(gradient,rows=other),dict(gradient,rows=float(rows)),
                                 dict(gradient,gradient_leaves=17),dict(gradient,gradient_elements=457978)):
                    with self.assertRaisesRegex(ValueError,'WP5 gradient gate inventory'):
                        t.wp5_learning_gate(np,tampered,pilot_held=pilot)
                for key,value in (('clip_relevant_tie_rows',1),('clip_branch_mismatch_rows',1),
                                  ('ratio_max_error',2.2514797073824866e-4)):
                    bad=dict(gradient,**{key:value})
                    self.assertFalse(t.wp5_learning_gate(np,bad,pilot_held=pilot)['gradient_proposal_pass'])
                for key,value in (('error_l2',1e-6),('max_abs_error',float('nan'))):
                    bad_leaves=dict(leaves,**{'0':dict(leaf,**{key:value})})
                    bad=dict(gradient,comparison=dict(comparison_complete=True,leaves=bad_leaves))
                    self.assertFalse(t.wp5_learning_gate(np,bad,pilot_held=pilot)['gradient_proposal_pass'])
                bad_adam=dict(proposal_scaled_errors=dict(adam['proposal_scaled_errors'],mu=1.01))
                self.assertFalse(t.wp5_learning_gate(np,gradient,adam=bad_adam,pilot_held=pilot)['adam_proposal_pass'])
                bad_loss=dict(loss,metric_errors=dict(loss['metric_errors'],total_loss=2*acceptance['loss_abs']))
                self.assertFalse(t.wp5_learning_gate(np,gradient,loss=bad_loss,pilot_held=pilot)['loss_proposal_pass'])

        mixed=dict(pilot_held=True,scale_aware_ratio=True)
        threshold=wp5_contract(**mixed)['learner_acceptance']
        self.assertEqual((threshold['ratio_abs'],threshold['ratio_rel']),(1e-4,1e-5))
        self.assertEqual({k:v for k,v in threshold.items() if k not in ('rule','ratio_rel')},
                         {k:v for k,v in acceptance.items() if k!='rule'})
        ref=np.array([1.,104.09659965968949])
        actual=np.array([1.,104.09637451171875])
        stats=t.wp5_ratio_error(np,actual,ref,scale_aware_ratio=True)
        gradient=dict(g,rows=1024,**stats)
        self.assertGreater(stats['ratio_max_error'],threshold['ratio_abs'])
        self.assertLess(stats['ratio_scaled_max_error'],1.)
        report=t.wp5_learning_gate(np,gradient,loss=dict(loss,**stats),**mixed)
        self.assertTrue(report['gradient_proposal_pass'] and report['loss_proposal_pass'])
        # A large ratio's allowance must never cover another row's error.
        actual[0]+=.0002
        bad=t.wp5_ratio_error(np,actual,ref,scale_aware_ratio=True)
        self.assertLessEqual(bad['ratio_max_error'],stats['ratio_max_error'])
        self.assertGreater(bad['ratio_scaled_max_error'],1.)
        report=t.wp5_learning_gate(np,dict(gradient,**bad),loss=dict(loss,**bad),**mixed)
        self.assertFalse(report['gradient_proposal_pass'] or report['loss_proposal_pass'])
        self.assertFalse(t.wp5_learning_gate(np,dict(g,rows=1024),**mixed)['gradient_proposal_pass'])
        with self.assertRaisesRegex(ValueError,'WP5 ratio reference schema'):
            t.wp5_ratio_error(np,np.array([np.nan,1.]),ref,scale_aware_ratio=True)

    def test_adam_reference_clipped_and_moment_tamper(self):
        p="['params'].policy";prefix="['optimizer'][1][0]"
        c=prefix+'.count';m=prefix+'.mu.policy';v=prefix+'.nu.policy'
        arr=lambda x:np.array([x],np.float32)
        before={p:arr(1),c:np.array(0,np.int32),m:arr(0),v:arr(0)}
        after={p:arr(.9999),c:np.array(1,np.int32),m:arr(.1),v:arr(.001)}
        result=t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)})
        self.assertEqual(result['clip_scale'],.5)
        self.assertLess(result['max_abs_errors']['mu'],1e-7)
        self.assertIsNone(result['independent_numeric_gate'])
        self.assertFalse(result['adam_arithmetic_verified'])
        proposed=t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)},wp5=True)
        self.assertTrue(all(x<=1 for x in proposed['proposal_scaled_errors'].values()))
        after[m]=arr(.4)
        proposed=t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)},wp5=True)
        self.assertGreater(proposed['proposal_scaled_errors']['mu'],1.)
        self.assertGreater(t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)})['max_abs_errors']['mu'],.29)
        after[v]=arr(-1)
        with self.assertRaises(ValueError):t.adam_reference(np,before,after,{p:arr(2)},{p:arr(-.0001)})

    def test_loss_reference_reports_normalized_advantage_and_ratio_tamper(self):
        z=np.zeros((2,2),np.float32)
        w=dict(raw_advantages=z.copy(),advantages=z.copy(),target_logp=z.copy(),
               behavior_logp=z.copy(),ratio=z+1,vs=z.copy(),baseline=z.copy())
        metrics={"['metrics']['"+k+"']":np.array(0,np.float32)
                 for k in ('policy_loss','v_loss','entropy_loss','total_loss')}
        r=t.loss_reference(np,w,metrics)
        self.assertEqual(r['ratio_max_error'],0)
        self.assertEqual(r['advantage_max_error'],0)
        w['ratio'][0,0]=2
        w['advantages'][0,0]=1
        r=t.loss_reference(np,w,metrics)
        self.assertEqual(r['ratio_max_error'],1)
        self.assertEqual(r['advantage_max_error'],1)
        self.assertIsNone(r['independent_numeric_gate'])

    def test_block_hard_held_before_collection(self):
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._candidate_block(None,None,None,None,None,None,None,None,root=None,
                header=None,audit_rollout=None,collect=None,model=None,limits=None,operation_events=None)

    def test_block_inventory_reject_missing(self):
        import tempfile
        from pathlib import Path
        self.assertEqual(len(t.block_inventory()),80)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'block artifact inventory'):
                t.read_block_candidate(None,np,Path(d),None,None,None,None)


    def test_durable_operation_callback_and_rollout_reconciliation(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl'
            w=t.OperationJournal(p,1)
            w('reset',t.LANES,'begin');w('reset',t.LANES,'end')
            self.assertEqual(w.verify_initial()['completed']['reset'],t.LANES)
            counts=[0]*t.UNROLL
            counts[3]=2
            for n in counts:
                w('control',t.LANES,'begin');w('control',t.LANES,'end')
                if n:w('reset',n,'begin');w('reset',n,'end')
            result=w.verify_rollout(0,counts)
            self.assertEqual(result['completed']['control'],t.ROWS)
            self.assertEqual(result['completed']['reset'],t.LANES+2)
            self.assertEqual(w.verified_rollouts,1)
            w.close()
            with self.assertRaises(ValueError):w.receipt()
            with self.assertRaises(FileExistsError):t.OperationJournal(p,1)

    def test_partial_operation_begin_charged_without_completion(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl'
            w=t.OperationJournal(p,2)
            w.verify_initial()
            w('control',t.LANES,'begin')
            w.close()
            raw=p.read_bytes()
            r=t.read_partial_operations(2,p,dict(bytes=len(raw),sha256=t.sha(raw)))
            self.assertEqual(r['charged']['control'],t.LANES)
            self.assertEqual(r['completed']['control'],0)
            self.assertEqual(r['pending'],('control',t.LANES))
            self.assertFalse(r['committed'])
            with self.assertRaises(ValueError):t.decode_operations(raw[:-1])

    def test_operation_reset_order_and_poison(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl'
            w=t.OperationJournal(p,2)
            with self.assertRaises(ValueError):w('reset',1,'begin')
            self.assertTrue(w.closed)
            self.assertEqual(p.read_bytes(),b'')
            with self.assertRaises(ValueError):w('control',t.LANES,'begin')
        with self.assertRaises(ValueError):
            t.account_operation_prefix(1,[dict(edge='begin',kind='control',n=t.LANES)])

    def test_operation_closure_mismatch_blocks_sgd_boundary(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl'
            w=t.OperationJournal(p,2)
            w.verify_initial()
            for _ in range(t.UNROLL):
                w('control',t.LANES,'begin');w('control',t.LANES,'end')
            with self.assertRaises(ValueError):
                w.verify_rollout(0,[1]+[0]*(t.UNROLL-1))
            self.assertTrue(w.closed)
            self.assertEqual(w.verified_rollouts,0)

    def test_bound_collector_remains_hard_held(self):
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t.make_bound_collector(None,None,None,None,None)


    def stop_header(self,block=2):
        from .lf1_p0 import header,LF0_CONTRACT
        return header(block,'1'*64,'2'*64,'3'*40,LF0_CONTRACT,'4'*64)

    def test_empty_operation_prefix(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl'
            w=t.OperationJournal(p,2);w.close()
            r=t.read_partial_operations(2,p,dict(bytes=0,sha256=t.sha(b'')))
            self.assertEqual(r['charged'],dict(control=0,reset=0))
            self.assertFalse(r['committed'])

    def test_stop_partial_reserved_and_receipt(self):
        import tempfile
        from pathlib import Path
        from .lf1_p0 import JournalWriter
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);h=self.stop_header()
            w=t.OperationJournal(root/'operations.jsonl',2)
            j=JournalWriter(root/'journal.jsonl',h)
            j.append(dict(kind='collect_begin',rollout=0,before=h['initial']))
            w('control',t.LANES,'begin');w.close();j.close()
            receipt=t.seal_stop_accounting(root,h)
            r=t.read_stop_accounting(root,h,receipt)
            self.assertEqual(r['operation_prefix']['charged']['control'],t.LANES)
            self.assertEqual(r['operation_prefix']['completed']['control'],0)
            self.assertEqual(r['reserved_train_budget']['control'],t.ROWS)
            self.assertEqual(r['committed_training_transitions'],0)
            self.assertFalse(r['retry_allowed'])
            with self.assertRaises(FileExistsError):t.seal_stop_accounting(root,h)
            with (root/'operations.jsonl').open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):t.read_stop_accounting(root,h,receipt)

    def test_stop_missing_and_torn_journal_full_reservation(self):
        import tempfile
        from pathlib import Path
        from .lf1_p0 import budget
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);h=self.stop_header(1)
            p=root/'operations.jsonl';p.write_bytes(b'{"edge":')
            r=t.stop_accounting(root,h)
            self.assertEqual(set(r['errors']),{'operations.jsonl','journal.jsonl'})
            self.assertIsNone(r['operation_prefix'])
            self.assertEqual(r['artifacts']['operations.jsonl']['sha256'],t.sha(p.read_bytes()))
            self.assertEqual(r['reserved_train_budget']['reset'],budget(1)['train']['reset_cap'])
            self.assertEqual(r['reserved_train_budget']['optimizer'],1520)
            self.assertEqual(r['committed_optimizer_updates'],0)

    def test_stop_cross_journal_mismatch(self):
        import tempfile
        from pathlib import Path
        from .lf1_p0 import JournalWriter,budget
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);h=self.stop_header()
            w=t.OperationJournal(root/'operations.jsonl',2)
            j=JournalWriter(root/'journal.jsonl',h)
            w('control',t.LANES,'begin');w.close();j.close()
            r=t.stop_accounting(root,h)
            self.assertIn('cross_journal',r['errors'])
            self.assertEqual(r['reserved_train_budget']['control'],budget(2)['train']['control_transitions'])

    def test_operation_same_totals_reordered_rejected(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'operations.jsonl';w=t.OperationJournal(p,2)
            for n in (1,2):
                w('control',t.LANES,'begin');w('control',t.LANES,'end')
                w('reset',n,'begin');w('reset',n,'end')
            rows=p.read_bytes().splitlines(keepends=True)
            rows[2:4],rows[6:8]=rows[6:8],rows[2:4]
            p.write_bytes(b''.join(rows))
            try:
                with self.assertRaisesRegex(ValueError,'readback digest'):w.events()
            finally:w.close()

    def test_invalid_rollout_identity_poison(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            w=t.OperationJournal(Path(d)/'operations.jsonl',2)
            with self.assertRaisesRegex(ValueError,'rollout identity'):
                w.verify_rollout(1,[0]*t.UNROLL)
            self.assertTrue(w.closed)
            with self.assertRaises(ValueError):w('control',t.LANES,'begin')


    def stage_fixture(self,parent):
        plan=t.stage_plan('1'*64,'2'*40,'3'*40,'4'*64,'5'*64)
        root,receipt=t.prepare_held_stage(parent,plan)
        return root,plan,receipt

    def test_stage_full_budget_and_first_reservation(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root,p,r=self.stage_fixture(Path(d))
            before=t.read_held_stage(root,p,r)
            self.assertEqual(before['consumed_blocks'],[])
            self.assertEqual(before['stage_cap']['train']['control'],16*t.ROLLOUTS*t.ROWS)
            self.assertEqual(before['stage_cap']['train']['optimizer'],24320)
            self.assertEqual(before['stage_cap']['evaluation']['trials'],2400)
            self.assertEqual(before['stage_cap']['evaluation']['control'],1200000)
            candidate,claim=t.reserve_held_block(root,p,r,1)
            self.assertEqual(list(candidate.iterdir()),[])
            self.assertEqual(candidate.name,'candidate')
            report=t.read_held_stage(root,p,r)
            self.assertEqual(report['consumed_blocks'],[1])
            self.assertEqual(report['reserved']['train']['reset'],t.LANES+t.ROLLOUTS*t.ROWS)
            self.assertEqual(report['unreserved']['train']['optimizer'],22800)
            self.assertEqual(report['errors'],{})
            self.assertFalse(report['continuation_allowed'])
            self.assertFalse(report['runtime_authorized'])
            self.assertEqual(report['committed_training_transitions'],0)

    def test_stage_duplicate_and_later_block_hard_held(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root,p,r=self.stage_fixture(Path(d))
            with self.assertRaises(FileExistsError):t.prepare_held_stage(Path(d),p)
            with self.assertRaisesRegex(ValueError,'committed parent'):
                t.reserve_held_block(root,p,r,2)
            t.reserve_held_block(root,p,r,1)
            with self.assertRaisesRegex(ValueError,'stage already consumed'):
                t.reserve_held_block(root,p,r,1)
            with self.assertRaisesRegex(ValueError,'committed parent'):
                t.reserve_held_block(root,p,r,2)

    def test_stage_failed_claim_write_consumes_namespace(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root,p,r=self.stage_fixture(Path(d))
            with patch.object(t,'write_packet',side_effect=OSError('injected write failure')):
                with self.assertRaises(OSError):t.reserve_held_block(root,p,r,1)
            report=t.read_held_stage(root,p,r)
            self.assertEqual(report['consumed_blocks'],[1])
            self.assertIn('block_01',report['errors'])
            self.assertEqual(report['reserved']['train']['optimizer'],1520)
            self.assertFalse(report['retry_allowed'])
            with self.assertRaisesRegex(ValueError,'stage already consumed'):
                t.reserve_held_block(root,p,r,1)

    def test_stage_claim_identity_and_unsupported_slot(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root,p,r=self.stage_fixture(Path(d))
            candidate,claim=t.reserve_held_block(root,p,r,1)
            (candidate.parent/'claim.json').write_bytes(b'{}')
            (root/'block_03').mkdir()
            report=t.read_held_stage(root,p,r)
            self.assertEqual(report['consumed_blocks'],[1,3])
            self.assertEqual(set(report['errors']),{'sequence','block_01','block_03'})
            self.assertEqual(report['reserved']['train']['optimizer'],3040)
            self.assertEqual(report['reserved']['evaluation']['trials'],160)
            self.assertEqual(report['committed_optimizer_updates'],0)

    def test_stage_external_plan_identity(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root,p,r=self.stage_fixture(Path(d))
            altered=dict(p,source='6'*40)
            with self.assertRaisesRegex(ValueError,'stage plan binding'):
                t.read_held_stage(root,altered,r)
            (root/'unexpected').mkdir()
            with self.assertRaisesRegex(ValueError,'unknown stage artifact'):
                t.read_held_stage(root,p,r)

    def test_operation_fsync_failure_poison(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            w=t.OperationJournal(Path(d)/'operations.jsonl',2)
            with patch.object(t.os,'fsync',side_effect=OSError('injected fsync failure')):
                with self.assertRaises(OSError):w('control',t.LANES,'begin')
            self.assertTrue(w.closed)
            with self.assertRaises(ValueError):w('control',t.LANES,'begin')
            with self.assertRaises(ValueError):w.events()


    def fresh_fixture(self,parent):
        plan=t.fresh_stage_plan('1'*40,'2'*40,'3'*64)
        candidate,pr,cr=t.reserve_fresh_stage(parent,plan)
        return candidate,plan,pr,cr

    def fresh_state_packet(self,tick=0):
        import jax
        from .fullstate import leaf_packet
        a=np.zeros(t.LANES,np.int32)
        state=dict(params={'p':np.zeros(2,np.float32)},
                   optimizer={'m':np.zeros(2,np.float32)},
                   normalizer={'mean':np.zeros(2,np.float32)},
                   environment={'episodes':a.copy(),'state':{'info':{
                       'lf0_assignment':{'kind':a.copy(),'slot':a.copy(),'tick':a+tick},
                       'command':np.zeros((t.LANES,3),np.float32)}}},
                   collector_key=np.array([1,2],np.uint32),
                   sgd_key=np.array([3,4],np.uint32),
                   env_steps=0,optimizer_updates=0,rollouts=0)
        return leaf_packet(jax,np,state,t.CAP)

    def test_fresh_lineage_stable_across_source_and_no_initial_digest(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            candidate,p,pr,cr=self.fresh_fixture(parent)
            self.assertNotIn('initial',p)
            self.assertEqual(t.read_fresh_claim(candidate,p,pr,cr)['reserved'],t._stage_caps(1))
            changed=t.fresh_stage_plan('4'*40,'5'*40,'6'*64)
            self.assertEqual(p['lineage'],changed['lineage'])
            with self.assertRaises(FileExistsError):t.reserve_fresh_stage(parent,changed)
            self.assertEqual(list(candidate.iterdir()),[])

    def test_fresh_exact_reset_then_typed_initial_binding(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            candidate,p,pr,cr=self.fresh_fixture(Path(d))
            w=t.OperationJournal(candidate/'operations.jsonl',1)
            try:
                w('reset',t.LANES,'begin');w('reset',t.LANES,'end')
                raw=self.fresh_state_packet()
                h,ir=t.bind_fresh_initial(np,candidate,p,pr,cr,w,raw)
                self.assertEqual(h['initial'],t.sha(raw))
                self.assertEqual(h['lineage'],p['lineage'])
                self.assertFalse(t.read_fresh_initial(np,candidate,p,pr,cr,ir)['runtime_authorized'])
                self.assertEqual({q.name for q in candidate.iterdir()},{'operations.jsonl'})
                with self.assertRaises(ValueError):t.bind_fresh_initial(np,candidate,p,pr,cr,w,raw)
                w('control',t.LANES,'begin');w('control',t.LANES,'end')
                self.assertEqual(t.read_fresh_initial(np,candidate,p,pr,cr,ir)['header'],h)
                with (candidate.parent/'initial.leaf').open('ab') as f:f.write(b'x')
                with self.assertRaises(ValueError):t.read_fresh_initial(np,candidate,p,pr,cr,ir)
            finally:w.close()

    def test_fresh_initial_reject_incomplete_reset_and_nonzero_clock(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            candidate,p,pr,cr=self.fresh_fixture(Path(d))
            w=t.OperationJournal(candidate/'operations.jsonl',1)
            try:
                w('reset',t.LANES,'begin')
                with self.assertRaises(ValueError):
                    t.bind_fresh_initial(np,candidate,p,pr,cr,w,self.fresh_state_packet())
                self.assertFalse((candidate.parent/'initial.leaf').exists())
            finally:w.close()
        with tempfile.TemporaryDirectory() as d:
            candidate,p,pr,cr=self.fresh_fixture(Path(d))
            w=t.OperationJournal(candidate/'operations.jsonl',1)
            try:
                w('reset',t.LANES,'begin');w('reset',t.LANES,'end')
                with self.assertRaisesRegex(ValueError,'nonzero tick'):
                    t.bind_fresh_initial(np,candidate,p,pr,cr,w,self.fresh_state_packet(1))
                self.assertFalse((candidate.parent/'initial.leaf').exists())
            finally:w.close()

    def test_fresh_claim_write_failure_consumes_stable_lineage(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p=t.fresh_stage_plan('1'*40,'2'*40,'3'*64)
            parent=Path(d)
            with patch.object(t,'write_packet',side_effect=OSError('injected write failure')):
                with self.assertRaises(OSError):t.reserve_fresh_stage(parent,p)
            self.assertTrue((parent/('lf1_stage_'+p['lineage'])).is_dir())
            with self.assertRaises(FileExistsError):t.reserve_fresh_stage(parent,p)

    def test_fresh_claim_reject_wrong_receipt(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            candidate,p,pr,cr=self.fresh_fixture(Path(d))
            with self.assertRaises(ValueError):
                t.read_fresh_claim(candidate,p,pr,dict(cr,sha256='0'*64))

    def test_exact_r15_loader_projection_held_and_compact(self):
        import ast
        from pathlib import Path
        raw=Path(t.__file__).with_name('native_qualification.py').read_bytes()
        projected=t.project_production_loader(raw)
        node=ast.parse(projected).body[0]
        self.assertEqual(node.name,'load_production_native')
        self.assertEqual(node.body[0].value.func.id,'require_production_authority')
        self.assertIn('qualification_only=False,raw_trace=False',projected)
        self.assertIn('compare_model_copies',projected)
        self.assertIn('collision_source_witness',projected)
        self.assertNotIn('authorize(root)',projected)
        self.assertNotIn('LF0_NATIVE_ROLE',projected)
        with self.assertRaises(ValueError):t.project_production_loader(raw+b'\n')
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t.load_production_native(None,None,None)


    def static_identity_fixture(self):
        from pathlib import Path
        from .lf1_p0 import target_plan,LF0_CONTRACT
        from .lf1_p1 import held_admission
        source='1'*40;tree='2'*40;count=1
        p0=target_plan(Path(t.__file__).resolve().parents[2])
        def marker(tag,v):return tag+' '+t.canonical(v).decode()
        metric=dict(first_failures=[],max_error=0.,nonfinite=0,p99_error=0.,violations=0)
        archived={k:dict(rows=n,pass_=True,invalid_flat_ids=[],action_domain=True,
                         action_max_error=0.,independent=metric,matched=metric,stacked=metric)
                  for k,n in [('N4',512),('N5',262144)]}
        for row in archived.values():row['pass']=row.pop('pass_')
        lines=['test_fixture (synthetic.Case) ... ok','Ran 1 test in 0.001s','OK',
               marker('LF0_STATIC_ADMISSION_PASS',dict(source_head=source,source_tree=tree,
                      contract_sha256=LF0_CONTRACT,focused_count=count)),
               marker('LF0_R15_ARCHIVED_CPU_REPLAY',archived),
               marker('LF1_P0_HELD_PLAN',p0),marker('LF1_P1_HELD_PLAN',held_admission()),
               '===== LF1-P1 STATIC RETURNED ZERO =====']
        log=('\n'.join(lines)+'\n').encode()
        fields=dict(SOURCE_HEAD=source,SOURCE_TREE=tree,CONTRACT_SHA256=LF0_CONTRACT,
                    BODY_RC=0,TEE_RC=0,FOCUSED_EXPECTED=count,FOCUSED_UNIQUE_PASS=count,
                    STRUCTURED_STATIC_PASS=1,ARCHIVED_CPU_REPLAY_PASS=1,
                    P0_HELD_PLAN_PASS=1,P0_PLAN_SHA256=t.sha(t.canonical(p0)),P1_HELD_PLAN_PASS=1,
                    LOG_BYTES=len(log),LOG_SHA256=t.sha(log),ZERO_NATIVE=1,ZERO_GPU_RESET=1,
                    ZERO_INTEGRATION=1,ZERO_FIT=1,ZERO_PPO_SGD=1,LF1_AUTHORIZED=0,
                    PRODUCTION_ADMISSION=0,STATUS='COMPLETE',REASONS='none')
        receipt=''.join(f'{k}={v}\n' for k,v in fields.items()).encode()
        return log,receipt,t.fresh_stage_plan(source,tree,t.sha(receipt))

    def test_static_identity_replay_and_stale_receipt(self):
        log,receipt,p=self.static_identity_fixture()
        result=t.verify_static_identity(log,receipt,p,1)
        self.assertEqual(result['archived_rows'],262656)
        self.assertFalse(result['runtime_authorized'])
        with self.assertRaises(ValueError):t.verify_static_identity(log+b'x',receipt,p,1)
        with self.assertRaises(ValueError):t.verify_static_identity(log,receipt,p,2)

    def test_static_identity_reject_rehashed_authorization_and_duplicates(self):
        log,receipt,p=self.static_identity_fixture()
        for raw in (receipt.replace(b'ZERO_PPO_SGD=1',b'ZERO_PPO_SGD=0'),
                    receipt+b'BODY_RC=0\n'):
            plan=t.fresh_stage_plan(p['source'],p['tree'],t.sha(raw))
            with self.assertRaises(ValueError):t.verify_static_identity(log,raw,plan,1)

    def test_canonical_evidence_parent_exact_checkout(self):
        import subprocess
        from pathlib import Path
        root=Path(t.__file__).resolve().parents[2]
        def git(*args):return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
        p=t.fresh_stage_plan(git('rev-parse','HEAD'),git('rev-parse','HEAD^{tree}'),'3'*64)
        self.assertEqual(t.canonical_evidence_parent(root,p),root/'m463_runs')
        with self.assertRaises(ValueError):t.canonical_evidence_parent(root,dict(p,source='0'*40))

    def test_fresh_stop_before_header_and_sealed_tamper(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d);candidate,p,pr,cr=self.fresh_fixture(parent)
            w=t.OperationJournal(candidate/'operations.jsonl',1)
            w('reset',t.LANES,'begin');w.close()
            receipt=t.seal_fresh_stop(np,parent,p)
            report=t.read_fresh_stop(np,parent,p,receipt)
            self.assertEqual(report['operation_prefix']['charged']['reset'],t.LANES)
            self.assertEqual(report['operation_prefix']['completed']['reset'],0)
            self.assertIsNone(report['transaction'])
            self.assertEqual(report['reserved'],t._stage_caps(1))
            self.assertFalse(report['retry_allowed'])
            with self.assertRaises(FileExistsError):t.seal_fresh_stop(np,parent,p)
            with (candidate/'operations.jsonl').open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):t.read_fresh_stop(np,parent,p,receipt)

    def test_fresh_stop_incomplete_stage_full_reservation(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d);p=t.fresh_stage_plan('1'*40,'2'*40,'3'*64)
            (parent/('lf1_stage_'+p['lineage'])).mkdir()
            receipt=t.seal_fresh_stop(np,parent,p)
            report=t.read_fresh_stop(np,parent,p,receipt)
            self.assertIn('namespace',report['errors'])
            self.assertEqual(report['reserved']['train']['optimizer'],1520)
            self.assertEqual(report['committed_training_transitions'],0)

    def test_fresh_stop_after_header_reconciles_transaction(self):
        import tempfile
        from pathlib import Path
        from .lf1_p0 import JournalWriter
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d);candidate,p,pr,cr=self.fresh_fixture(parent)
            w=t.OperationJournal(candidate/'operations.jsonl',1)
            w('reset',t.LANES,'begin');w('reset',t.LANES,'end')
            h,ir=t.bind_fresh_initial(np,candidate,p,pr,cr,w,self.fresh_state_packet())
            j=JournalWriter(candidate/'journal.jsonl',h)
            j.append(dict(kind='collect_begin',rollout=0,before=h['initial']))
            w('control',t.LANES,'begin');w.close();j.close()
            receipt=t.seal_fresh_stop(np,parent,p)
            report=t.read_fresh_stop(np,parent,p,receipt)
            self.assertEqual(report['transaction']['header'],h)
            self.assertEqual(report['transaction']['reserved_train_budget']['control'],t.ROWS)
            self.assertEqual(report['reserved'],t._stage_caps(1))
            self.assertEqual(report['errors'],{})
            with self.assertRaises(ValueError):t.read_fresh_claim(candidate,p,pr,cr)

    def test_materialized_production_loader_and_supervisor_hard_hold(self):
        fn=t.prepare_production_loader()
        self.assertEqual(fn.__name__,'load_production_native')
        with self.assertRaisesRegex(RuntimeError,'HELD'):fn(None,None,None)
        with self.assertRaisesRegex(RuntimeError,'HELD'):t.supervise_production(None)


    def run_child_fixture(self,out,code,*,deadline=10.,cap=65536,sample=None,exit_grace_seconds=0.):
        import os,sys
        if sample is None:sample=lambda:dict(fixture=True)
        # CPU-only Python subprocess, no simulation, CUDA or optimizer imports.
        return t._run_monitored_child(out,[sys.executable,'-B','-c',code],
                  cwd=out,environ=dict(os.environ,JAX_PLATFORMS='cpu'),sample=sample,
                  deadline_seconds=deadline,interval_seconds=.05,log_cap=cap,
                  exit_grace_seconds=exit_grace_seconds)

    def test_monitored_child_actual_stdout_stderr_and_no_retry(self):
        import tempfile,json,time
        from pathlib import Path
        from unittest.mock import patch
        real_clock=time.monotonic
        read=t._stop_log_bytes
        expired=[False]
        def late_read(path):
            raw=read(path)
            expired[0]=True
            return raw
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            with patch.object(t,'_stop_log_bytes',side_effect=late_read), \
                 patch('time.monotonic',side_effect=lambda:real_clock()+(20. if expired[0] else 0.)):
                r=self.run_child_fixture(out,"print('completed',flush=True)")
            self.assertEqual(r['status'],'STOP')
            self.assertEqual(r['worker_rc'],0)
            self.assertIs(r['group_quiescent'],True)
            self.assertIn('final evidence exceeded deadline',r['error'])
            self.assertEqual(json.loads((out/'child_result.json').read_bytes()),r)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            r=self.run_child_fixture(out,"import sys; print('stdout',flush=True); print('stderr',file=sys.stderr,flush=True)")
            self.assertEqual(r['status'],'CHILD_EXIT_ZERO')
            self.assertEqual(r['worker_rc'],0)
            self.assertIs(r['group_quiescent'],True)
            self.assertIsNone(r['cleanup_error'])
            self.assertGreaterEqual(r['samples'],2)
            self.assertFalse(r['committed'])
            raw=(out/'worker.log').read_bytes()
            self.assertEqual(raw,b'stdout\nstderr\n')
            self.assertEqual(r['artifacts']['worker.log'],dict(bytes=len(raw),sha256=t.sha(raw)))
            self.assertEqual(json.loads((out/'child_result.json').read_bytes()),r)
            with self.assertRaises(ValueError):self.run_child_fixture(out,"raise SystemExit(0)")

    def test_monitored_child_nonzero_and_bounded_log(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            r=self.run_child_fixture(out,"print('failure',flush=True); raise SystemExit(7)")
            self.assertEqual(r['status'],'STOP')
            self.assertEqual(r['worker_rc'],7)
            self.assertIn('nonzero exit',r['error'])
            self.assertEqual((out/'worker.log').read_bytes(),b'failure\n')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            r=self.run_child_fixture(out,"print('x'*1000,flush=True)",cap=32)
            self.assertEqual(r['status'],'STOP')
            self.assertIn('child log cap',r['error'])
            self.assertEqual((out/'worker.log').stat().st_size,32)

    def test_monitored_child_watchdog_terminates_own_worker(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            r=self.run_child_fixture(out,"import time; time.sleep(30)",deadline=.3)
            self.assertEqual(r['status'],'STOP')
            self.assertIn('watchdog',r['error'])
            self.assertIsNotNone(r['worker_rc'])
            self.assertNotEqual(r['worker_rc'],0)

    def test_monitored_child_eof_does_not_stop_resource_sampling(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            def sample():
                if (out/'closed').exists():raise ValueError('fixture post-EOF resource failure')
                return dict(fixture=True)
            code="import os,time; os.close(1); os.close(2); open('closed','w').close(); time.sleep(30)"
            r=self.run_child_fixture(out,code,deadline=5.,sample=sample)
            self.assertEqual(r['status'],'STOP')
            self.assertIn('post-EOF resource failure',r['error'])
            self.assertNotEqual(r['worker_rc'],0)
            self.assertIs(r['group_quiescent'],True)

    def test_monitored_child_zero_exit_with_lingering_group_is_stop(self):
        import tempfile,os
        from pathlib import Path
        from unittest.mock import patch
        # Simulate two transient group observations after actual zero leader
        # exit, then use the real group check. No cleanup signal is permitted.
        with tempfile.TemporaryDirectory() as d:
            calls=[];real_killpg=os.killpg
            def transient(pgid,sig):
                calls.append(sig)
                if sig==0 and len(calls)<=2:return None
                return real_killpg(pgid,sig)
            with patch.object(t.os,'killpg',side_effect=transient):
                r=self.run_child_fixture(Path(d),"print('natural teardown',flush=True)",
                                         deadline=5.,exit_grace_seconds=2.)
            self.assertEqual(r['status'],'CHILD_EXIT_ZERO')
            self.assertEqual(r['worker_rc'],0)
            self.assertIs(r['group_quiescent'],True)
            self.assertIsNone(r['cleanup_error'])
            self.assertGreaterEqual(len(calls),3)
            self.assertTrue(all(sig==0 for sig in calls))
            self.assertFalse(r['committed'])
        for grace in (0.,.2):
            with self.subTest(exit_grace_seconds=grace), tempfile.TemporaryDirectory() as d:
                out=Path(d)
                code=("import subprocess,sys; subprocess.Popen([sys.executable,'-c',"
                      "'import time; time.sleep(30)'],stdout=subprocess.DEVNULL,"
                      "stderr=subprocess.DEVNULL)")
                r=self.run_child_fixture(out,code,deadline=5.,exit_grace_seconds=grace)
                self.assertEqual(r['status'],'STOP')
                self.assertEqual(r['worker_rc'],0)
                self.assertIn('process group',r['error'])
                if grace:self.assertIn('exit grace',r['error'])
                self.assertFalse(r['committed'])
                # An orphan zombie may keep its process group alive until reaped.
                if not r['group_quiescent']:self.assertIsNotNone(r['cleanup_error'])

    def test_monitored_child_sample_failure_prevents_dispatch(self):
        import tempfile
        from pathlib import Path
        def fail():raise ValueError('fixture GPU cap')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            r=self.run_child_fixture(out,"raise SystemExit(0)",sample=fail)
            self.assertEqual(r['status'],'STOP')
            self.assertIn('fixture GPU cap',r['error'])
            self.assertIsNone(r['worker_rc'])
            self.assertEqual(r['samples'],0)
            self.assertTrue((out/'dispatch.json').is_file())

    def test_fresh_worker_same_network_source_and_hard_hold(self):
        import ast,inspect
        from .lf1_p1_learner import make_production_audit
        text=inspect.getsource(t._fresh_worker_candidate)
        node=ast.parse(text).body[0]
        self.assertEqual(node.body[1].value.func.id,'require_production_authority')
        self.assertIn('return_network=True',text)
        self.assertIn("api['losses'],network,state",text)
        self.assertIn('return initialize,audit_rollout,network',inspect.getsource(make_production_audit))
        with self.assertRaisesRegex(RuntimeError,'HELD'):t._fresh_worker_candidate(None,None,None,None)
        with self.assertRaisesRegex(RuntimeError,'HELD'):t.load_production_native(None,None,None)

    def test_production_gpu_sample_binds_frozen_lf1_cap(self):
        from unittest.mock import patch
        from . import native_qualification as nq
        c=dict(resources=dict(gpu_uuid='GPU-fixture'))
        with patch.object(nq,'validate_contract',return_value=c),patch.object(nq,'gpu_sample',return_value={'fixture':True}) as sample:
            self.assertEqual(t.production_gpu_sample(c),{'fixture':True})
            sample.assert_called_once_with(dict(gpu_uuid='GPU-fixture',gpu_total_mib=12288,gpu_used_mib_exclusive=11673))


    def test_distinct_scientific_loader_and_native_round_hard_hold(self):
        import inspect,ast
        loader=t.prepare_scientific_loader()
        self.assertEqual(loader.__name__,'load_scientific_native')
        self.assertEqual(t.prepare_production_loader().__name__,'load_production_native')
        with self.assertRaisesRegex(RuntimeError,'HELD'):loader(None,None,None)
        with self.assertRaisesRegex(RuntimeError,'HELD'):t.load_scientific_native(None,None,None)
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._scientific_round_candidate(None,None,None,api=None,block=2,snapshot=None,seed_plan=None,
                                          state=None,network=None,operation=None)
        source=inspect.getsource(t._scientific_round_candidate)
        node=ast.parse(source).body[0]
        self.assertEqual(node.body[1].value.func.id,'require_production_authority')
        self.assertIn('parametric_action_distribution.mode(logits)',source)
        self.assertNotIn('reset_closed(',source)


    def test_scientific_operation_round_readback_and_tamper(self):
        import tempfile
        from pathlib import Path
        from .lf1_p0 import target_plan
        from .lf1_p1 import scientific_round_inventory,write_scientific_round
        from .foundation_contract import transition_numerator
        seed=target_plan(Path(t.__file__).resolve().parents[2])['seed_plan']
        snapshot='a'*64
        inventory=scientific_round_inventory(2,snapshot,seed)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            with t.ScientificOperationJournal(out/'evaluation_operations.jsonl',
                    block=2,snapshot=snapshot,seed_plan=seed) as op:
                def packets():
                    for name,identity in inventory.items():
                        for kind in ('reset','control'):
                            for edge in ('begin','end'):op(name,0,kind,edge)
                        op.finish(name,True)
                        case=identity['case']
                        u=case if identity['kind']=='steady' else transition_numerator(case,0)
                        row=[0,list(u),[0.,0.,0.],True,True,True,False,False,False,False,False,True,0.]
                        yield name,dict(identity=identity,rows=[[row,[1.,1.,0.,0.,[0.]*29]]])
                rr=write_scientific_round(out/'trials',block=2,snapshot=snapshot,
                                          seed_plan=seed,trials=packets())
                receipt=op.seal()
            def read(r):
                return t.read_scientific_operations(out,r,rr,block=2,snapshot=snapshot,seed_plan=seed)
            report=read(receipt)
            self.assertEqual((report['reset_calls'],report['control_calls']),(160,160))
            self.assertEqual(report['logical_integration_envelope'],1600)
            self.assertFalse(report['native_measurement_origin_verified'])
            self.assertFalse(report['runtime_authorized'])
            path=out/'evaluation_operations.jsonl'
            lines=path.read_bytes().splitlines(keepends=True)
            changed=b''.join([lines[0],lines[2],lines[1],*lines[3:]])
            path.write_bytes(changed)
            with self.assertRaises(ValueError):read(receipt)
            with self.assertRaises(ValueError):read(dict(bytes=len(changed),sha256=t.sha(changed)))

    def test_scientific_operation_partial_and_poison(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from .lf1_p0 import target_plan
        from .lf1_p1 import scientific_round_inventory
        seed=target_plan(Path(t.__file__).resolve().parents[2])['seed_plan']
        snapshot='a'*64
        name=next(iter(scientific_round_inventory(2,snapshot,seed)))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'evaluation_operations.jsonl'
            def new():return t.ScientificOperationJournal(path,block=2,snapshot=snapshot,seed_plan=seed)
            with new() as op:
                op(name,0,'reset','begin')
                with self.assertRaises(ValueError):op.seal()
                with self.assertRaises(ValueError):op(name,0,'control','begin')
                with self.assertRaises(ValueError):op(name,0,'reset','end')
            with self.assertRaises(FileExistsError):new()
            header=dict(schema='LF1_SCIENTIFIC_OPERATIONS_1',block=2,snapshot=snapshot,
                        seed_sha=t.sha(t.canonical(seed)))
            self.assertEqual(path.read_bytes(),t.canonical(header)+b'\n'+
                             t.canonical([name,0,'reset','begin'])+b'\n')
            path=Path(d)/'failed.jsonl'
            with new() as op:
                with patch.object(t.os,'fsync',side_effect=OSError('fixture')):
                    with self.assertRaises(OSError):op(name,0,'reset','begin')
                self.assertTrue(op.failed)
                with self.assertRaises(ValueError):op(name,0,'reset','end')
            with self.assertRaises(FileExistsError):new()


    def test_scientific_worker_pinned_network_and_no_reset_projection(self):
        import inspect
        from .lf1_p1_learner import make_production_audit,make_production_network,scientific_parameter_template
        source=inspect.getsource(t._scientific_round_candidate)
        self.assertIn('make_production_network(',source)
        self.assertIn('restore_policy_projection(',source)
        self.assertIn('network is None',source)
        self.assertIn('make_production_network(',inspect.getsource(make_production_audit))
        self.assertIn('make_ppo_networks(',inspect.getsource(make_production_network))
        self.assertIn('jax.eval_shape(shape)',inspect.getsource(scientific_parameter_template))
        self.assertNotIn('reset(',inspect.getsource(scientific_parameter_template))
        # Exercise the actual pinned network and abstract template on CPU,
        # not merely a source string. Fixture keys are not LF1 training seeds.
        import jax
        import jax.numpy as jp
        from brax.training.agents.ppo import networks,losses
        from brax.training.acme import running_statistics as stats,specs
        from .lf1_p1_state import restore_policy_projection
        network=make_production_network(jax,jp,networks,stats)
        template=scientific_parameter_template(jax,jp,network,losses,stats,specs)
        params=losses.PPONetworkParams(
            policy=network.policy_network.init(jax.random.PRNGKey(0)),
            value=network.value_network.init(jax.random.PRNGKey(1)))
        normalizer=stats.init_state({'state':specs.Array((103,),jp.float32),
                                     'privileged_state':specs.Array((216,),jp.float32)})
        fixture=dict(params=params,normalizer=normalizer,
                     environment={'fixture':np.zeros(1,np.float32)},
                     optimizer={'fixture':np.zeros(1,np.float32)},
                     collector_key=np.array([1,2],np.uint32),
                     sgd_key=np.array([3,4],np.uint32),
                     env_steps=0,optimizer_updates=0,rollouts=0)
        raw=t.pack(jax,np,fixture)
        restored=restore_policy_projection(jax,np,raw,t.sha(raw),0,template,jax.devices('cpu')[0])
        obs={'state':jp.zeros((103,),jp.float32),
             'privileged_state':jp.zeros((216,),jp.float32)}
        original=network.policy_network.apply(normalizer,params.policy,obs)
        replay=network.policy_network.apply(restored['normalizer'],restored['params'].policy,obs)
        self.assertEqual(original.shape,(58,))
        self.assertTrue(bool(jp.all(jp.isfinite(original))))
        self.assertEqual(np.asarray(original).tobytes(),np.asarray(replay).tobytes())
        self.assertEqual(np.asarray(network.parametric_action_distribution.mode(replay)).shape,(29,))
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._scientific_worker_candidate(None,None,None,block=2,snapshot=None,seed_plan=None,
                                           snapshot_path=None,snapshot_receipt=None)


    def test_training_fullstate_abstract_carry_and_pinned_optimizer(self):
        import jax
        import jax.numpy as jp
        import optax
        from typing import NamedTuple
        from brax.training.agents.ppo import networks,losses
        from brax.training.acme import running_statistics as stats,specs
        from .lf1_p1_learner import (make_production_network,make_production_optimizer,
                                    training_fullstate_template)
        from .lf1_p1_state import restore_training_fullstate
        class State(NamedTuple):
            obs:dict
            q:object
        class Env:
            lf0_qualification_only=False
            lf0_raw_trace=False
            lf0_stage='LF1'
            lf0_tier=0
            def reset(self,key):
                # Tracing the abstract schema must not execute this callback.
                def fail(_):raise AssertionError('actual reset executed')
                jax.debug.callback(fail,key)
                return State({'state':jp.zeros(103,jp.float32),
                              'privileged_state':jp.zeros(216,jp.float32)},jp.zeros(36,jp.float32))
        env=Env()
        network=make_production_network(jax,jp,networks,stats)
        template=training_fullstate_template(jax,jp,optax,network,losses,stats,specs,env)
        self.assertEqual(template['environment']['state'].q.shape,(t.LANES,36))
        self.assertEqual(template['environment']['reset_keys'].shape,(t.LANES,2))
        self.assertEqual(template['environment']['episodes'].shape,(t.LANES,))
        params=losses.PPONetworkParams(policy=network.policy_network.init(jax.random.PRNGKey(0)),
                                      value=network.value_network.init(jax.random.PRNGKey(1)))
        optimizer=make_production_optimizer(optax).init(params)
        normalizer=stats.init_state({'state':specs.Array((103,),jp.float32),
                                     'privileged_state':specs.Array((216,),jp.float32)})
        carry=dict(state=State({'state':jp.zeros((t.LANES,103),jp.float32),
                                'privileged_state':jp.zeros((t.LANES,216),jp.float32)},
                               jp.zeros((t.LANES,36),jp.float32)),
                   reset_keys=jp.zeros((t.LANES,2),jp.uint32),episodes=jp.ones(t.LANES,jp.int32))
        fixture=dict(params=params,optimizer=optimizer,normalizer=normalizer,environment=carry,
                     collector_key=jp.array([1,2],jp.uint32),sgd_key=jp.array([3,4],jp.uint32),
                     rollouts=0,env_steps=0,optimizer_updates=0)
        raw=t.pack(jax,np,fixture,t.CAP)
        out=restore_training_fullstate(jax,np,raw,t.sha(raw),0,template,jax.devices('cpu')[0])
        self.assertEqual(t.pack(jax,np,out,t.CAP),raw)
        self.assertTrue(bool(jp.all(out['environment']['episodes']==1)))
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._restore_training_candidate(None,None,None,block=2,snapshot_path=None,snapshot_receipt=None)


    def test_supervisor_preflight_read_only_manifest_and_consumed_lineage(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        log,receipt,p=self.static_identity_fixture()
        raw=(t.sha(log)+'  static.log\n'+t.sha(receipt)+'  static.receipt\n').encode()
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            with patch.object(t,'canonical_evidence_parent',return_value=parent):
                report=t.supervisor_preflight(parent,p,log=log,receipt=receipt,manifest_raw=raw,expected_count=1)
                self.assertFalse(report['owner_authority_verified'])
                self.assertFalse(report['dispatched'])
                self.assertFalse(report['runtime_authorized'])
                self.assertFalse(report['storage_floor']['resource_qualified'])
                floor=t.production_evidence_floor(5*1024**3)
                self.assertEqual(floor['parameters'],457979)
                self.assertEqual(floor['rollout_bytes'],1436790080)
                self.assertEqual(floor['block_bytes'],54598023040)
                self.assertFalse(floor['free_bytes_meet_payload_floor'])
                pilot=floor['proposed_one_rollout']
                self.assertEqual(pilot['controls'],262144)
                self.assertEqual(pilot['optimizer_updates'],40)
                self.assertEqual(pilot['control_forwards'],2883584)
                self.assertEqual(pilot['control_integrations'],2621440)
                self.assertEqual(pilot['control_solver_attempts'],34603008)
                self.assertEqual(pilot['control_positive_trials'],207618048)
                self.assertEqual(pilot['naive_scalar_packet_projection_bytes'],452332093440)
                physical=pilot['physical_summary_payload']
                self.assertEqual(physical['per_control_f32'],1405)
                self.assertEqual(physical['per_control_f64'],2101)
                self.assertEqual(physical['all_rows_f64_with_split'],t.ROWS*2109)
                self.assertTrue(physical['excludes_raw_trace_and_solver_witness'])
                self.assertFalse(physical['independent_physical_proof'] or physical['retention_approved'])
                self.assertIsNone(pilot['reset_solver_budget'])
                reset=pilot['prospective_single_forward_reset_bound']
                self.assertEqual(reset['forwards'],270336)
                self.assertEqual(reset['solver_attempts'],3244032)
                self.assertEqual(reset['positive_trials'],19464192)
                self.assertEqual(reset['total_forwards'],3153920)
                self.assertEqual(reset['total_solver_attempts'],37847040)
                self.assertEqual(reset['total_positive_trials'],227082240)
                self.assertFalse(reset['numerical_approved'] or reset['runtime_authorized'])
                self.assertFalse(pilot['numerical_approved'] or pilot['runtime_authorized'])
                self.assertTrue(floor['packet_payloads_fit_individual_cap'])
                self.assertFalse(floor['explicit_attempt_cap_present'] or floor['explicit_free_reserve_present'])
                exact=t.production_evidence_floor(floor['block_bytes'])
                self.assertTrue(exact['free_bytes_meet_payload_floor'])
                self.assertFalse(exact['resource_qualified'] or exact['runtime_authorized'])
                self.assertFalse(t.production_evidence_floor(floor['block_bytes']-1)['free_bytes_meet_payload_floor'])
                for bad in (True,-1,1.0,None):
                    with self.assertRaises(ValueError):t.production_evidence_floor(bad)
                self.assertFalse(any(parent.iterdir()))
                with self.assertRaises(ValueError):
                    t.supervisor_preflight(parent,p,log=log,receipt=receipt,manifest_raw=raw+b'x',expected_count=1)
                (parent/('lf1_stage_'+p['lineage'])).symlink_to(parent/'missing')
                with self.assertRaises(ValueError):
                    t.supervisor_preflight(parent,p,log=log,receipt=receipt,manifest_raw=raw,expected_count=1)

    def test_gradient_fixture_production_shape_and_held_probe(self):
        import jax
        import jax.numpy as jp
        import inspect
        from brax.training import types
        # Pure synthetic contract fixture; the separate pinned small CPU
        # regression exercises actual shared PPO backward. No GPU/Adam here.
        policy=object()
        normalizer=object()
        params=NS(policy=policy,value=object())
        seen=[]
        def apply(n,p,o):
            self.assertIs(n,normalizer)
            self.assertIs(p,policy)
            self.assertEqual(set(o),{'state','privileged_state'})
            self.assertEqual(o['state'].shape,(1024,32,103))
            self.assertEqual(o['privileged_state'].shape,(1024,32,216))
            seen.append('policy')
            return o['state'][...,:58]
        class Distribution:
            def postprocess(self,raw):return jp.tanh(raw)
            def log_prob(self,logits,raw):
                return jp.sum(logits[...,:29]*raw,axis=-1)
        net=NS(policy_network=NS(apply=apply),parametric_action_distribution=Distribution())
        data=t.gradient_fixture(jax,jp,types,net,params,normalizer)
        from pathlib import Path
        limits=t.json.loads((Path(t.__file__).resolve().parents[2]/'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes())['limits']
        actual=t.gradient_fixture_identity(np,jax.tree_util.tree_map(np.asarray,data),
                                           np.asarray(jax.random.PRNGKey(2)),limits)
        self.assertEqual(actual['rows'],32768)
        self.assertEqual(seen,['policy'])
        self.assertEqual(data.reward.shape,(1024,32))
        self.assertTrue(all(x.shape[:2]==(1024,32) and x.dtype==jp.float32
                            for x in jax.tree_util.tree_leaves(data)))
        raw=data.extras['policy_extras']['raw_action']
        old_logp=data.extras['policy_extras']['log_prob']
        tr=data.extras['state_extras']['truncation']
        i=jp.arange(1024*32,dtype=jp.int32).reshape(1024,32)
        expected_tr=i%127==0
        expected_terminal=(i%113==0)&~expected_tr
        self.assertEqual(raw.shape,(1024,32,29))
        self.assertTrue(bool(jp.array_equal(data.action,jp.tanh(raw))))
        self.assertTrue(bool(jp.array_equal(old_logp,jp.sum(data.observation['state'][...,:29]*raw,axis=-1))))
        self.assertTrue(bool(jp.any(old_logp!=0)))
        self.assertTrue(bool(jp.array_equal(tr,expected_tr.astype(jp.float32))))
        self.assertTrue(bool(jp.array_equal(data.discount,(~(expected_terminal|expected_tr)).astype(jp.float32))))
        self.assertTrue(bool(jp.any(expected_terminal)))
        self.assertTrue(bool(jp.any(expected_tr)))
        self.assertTrue(bool(jp.any(data.reward!=0)))
        self.assertTrue(bool(jp.any(data.next_observation['state']!=data.observation['state'])))
        self.assertIn('compiled_gradient(',inspect.getsource(t._candidate_rollout))
        with self.assertRaisesRegex(RuntimeError,'HELD'):
            t._gradient_feasibility_candidate(None,None)

    def test_gradient_reader_template_and_full_packet(self):
        import tempfile
        from pathlib import Path
        import jax
        from brax.training import types
        # WP4 R3 native failure: Python fullstate counters are legitimate
        # host scalar leaves, not JAX arrays. Preserve exact counter values
        # and host types, while retaining strict abstract array schemas.
        counters=dict(env_steps=0,optimizer_updates=0,rollouts=0)
        mixed=dict(learner=counters,key=np.array([0,2],np.uint32),
                   reward=np.array([[-.022384069859981537,-.039420586079359055]],np.float32))
        packet=t.pack(jax,np,mixed)
        restored=t._gradient_typed_packet(jax,np,packet,mixed)
        self.assertEqual(t.pack(jax,np,restored),packet)
        self.assertTrue(all(type(x) is int for x in restored['learner'].values()))
        for bad in (1,np.int32(0),np.float64(0),np.array([0],np.int64),True):
            altered=dict(mixed,learner=dict(counters,env_steps=bad))
            with self.assertRaisesRegex(ValueError,'gradient packet host counter'):
                t._gradient_typed_packet(jax,np,t.pack(jax,np,altered),mixed)
        arrays={k:mixed[k] for k in ('key','reward')}
        abstract={k:jax.ShapeDtypeStruct(v.shape,v.dtype) for k,v in arrays.items()}
        self.assertEqual(t.pack(jax,np,t._gradient_typed_packet(jax,np,t.pack(jax,np,arrays),abstract)),
                         t.pack(jax,np,arrays))
        # Host-only synthetic evidence. No backward, environment, or Adam.
        # Deliberately small parameter mock; production caller must derive its
        # trusted template independently from the actual pinned network.
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            def put(name,value):
                return t.write_packet(out/name,t.pack(jax,np,value),t.PACKET_CAP)
            template=t.gradient_input_template(jax,types)
            inp=jax.tree_util.tree_map(lambda x:np.zeros(x.shape,x.dtype),template)
            shape=(t.BATCH,t.UNROLL)
            i=np.arange(t.BATCH*t.UNROLL,dtype=np.int32).reshape(shape)
            tr=i%127==0;te=(i%113==0)&~tr
            data=inp['data']
            # Construct a Transition using the same public type, not the
            # producer fixture or the producer's self-reported PASS.
            data=types.Transition(data.observation,data.action,np.ones(shape,np.float32),
                (~(tr|te)).astype(np.float32),data.next_observation,
                {'policy_extras':{'raw_action':data.action,'log_prob':np.zeros(shape,np.float32)},
                 'state_extras':{'truncation':tr.astype(np.float32)}})
            inp=dict(data=data,key=inp['key'])
            weights=dict(params={'p':np.ones((3,),np.float32)},normalizer={'n':np.zeros((),np.float32)})
            a=dict(weights=put('weights.leaf',weights),weights_after=put('weights_after.leaf',weights),
                   inputs=put('inputs.leaf',inp))
            a['begin']=t.write_packet(out/'backward_begin.json',t.canonical(dict(
                weights=a['weights'],inputs=a['inputs'],shape=list(shape),fixture='SYNTHETIC_RESOURCE_ONLY')),
                t.MANIFEST_CAP)
            w={k:np.zeros(shape[::-1],np.float32) for k in ('baseline','target_logp','behavior_logp',
                'vs','raw_advantages','advantages','ratio','rewards','truncation','termination')}
            w.update(logits=np.zeros(shape[::-1]+(58,),np.float32),
                     bootstrap=np.zeros(t.BATCH,np.float32),ratio=np.ones(shape[::-1],np.float32),
                     rewards=(data.reward*np.float32(t.PPO['reward_scaling'])).T,truncation=tr.T.astype(np.float32),termination=te.T.astype(np.float32))
            a['witness']=put('witness.leaf',w)
            a['gradient']=put('gradient.leaf',dict(params={'p':np.ones((3,),np.float32)}))
            zero=np.zeros((),np.float32)
            a['metrics']=put('metrics.leaf',dict(loss=zero,metrics={k:zero for k in
                                      ('total_loss','policy_loss','v_loss','entropy_loss')}))
            result=dict(schema='LF1_P1_GRADIENT_PROBE_1',fixture='SYNTHETIC_RESOURCE_ONLY',
                shape=list(shape),artifacts=a,elapsed_seconds=0.,python_warnings=[],
                witness_report=t.check_witness(np,w,lanes=t.BATCH,unroll=t.UNROLL),
                backward_attempts=1,backward_completed=1,optimizer_updates=0,native_resets=0,
                integrations=0,committed_training_transitions=0,resource_qualified=False,
                independent_gradient_origin_verified=False,numerical_approved=False,runtime_authorized=False)
            def receipt():
                raw=t.canonical(result)
                (out/'gradient_result.json').write_bytes(raw)
                return dict(bytes=len(raw),sha256=t.sha(raw))
            got=t.read_gradient_probe(jax,np,types,out,receipt(),weights)
            self.assertTrue(got['input_witness_bound'])
            self.assertFalse(got['independent_gradient_origin_verified'])
            self.assertFalse(got['resource_qualified'])
            result['optimizer_updates']=1
            with self.assertRaisesRegex(ValueError,'operation count'):
                t.read_gradient_probe(jax,np,types,out,receipt(),weights)
            result['optimizer_updates']=0
            result['artifacts']['weights_after']=a['gradient']
            with self.assertRaises(ValueError):
                t.read_gradient_probe(jax,np,types,out,receipt(),weights)

    def test_gradient_loader_distinct_hard_hold(self):
        from unittest.mock import patch
        with patch.object(t,'_stop_log_bytes',side_effect=FileNotFoundError), \
             patch.object(t,'gradient_dependency_inventory',side_effect=AssertionError('unexpected preflight')):
            with self.assertRaisesRegex(RuntimeError,'HELD'):
                t.load_gradient_only(None)

    def test_optimizer_dependency_witness_actual_defaults(self):
        import optax
        from unittest.mock import patch
        # Inspect the actual installed package, without constructing or
        # applying an optimizer. Source pin approval is a later decision.
        r=t.optimizer_dependency_witness(optax)
        self.assertTrue(r['python_files'])
        self.assertEqual(r['python_inventory_sha256'],t.sha(t.canonical(r['python_files'])))
        self.assertEqual(r['optimizer_updates'],0)
        self.assertFalse(r['source_approved'])
        self.assertFalse(r['runtime_authorized'])
        def bad_adam(learning_rate,b1=.8,b2=.999,eps=1e-8,eps_root=0.,mu_dtype=None):
            raise AssertionError('must not execute')
        with patch.object(optax,'adam',bad_adam):
            with self.assertRaises(ValueError):
                t.optimizer_dependency_witness(optax)

    def test_gradient_qualification_reservation_and_preflight(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        log,receipt,fresh=self.static_identity_fixture()
        plan=t.gradient_qualification_plan(fresh['source'],fresh['tree'],fresh['static_receipt'])
        revised=t.gradient_qualification_plan('3'*40,'4'*40,'5'*64)
        self.assertEqual(plan['lineage'],revised['lineage'])
        self.assertNotEqual(plan['lineage'],fresh['lineage'])
        raw=(t.sha(log)+'  static.log\n'+t.sha(receipt)+'  static.receipt\n').encode()
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            with self.assertRaisesRegex(ValueError,'Optax candidate marker'):
                t.gradient_supervisor_preflight(parent,plan,log=log,receipt=receipt,
                        manifest_raw=raw,expected_count=1)
            with patch.object(t,'canonical_evidence_parent',return_value=parent), \
                 patch.object(t,'verify_gradient_static',return_value={}):
                report=t.gradient_supervisor_preflight(parent,plan,log=log,receipt=receipt,
                        manifest_raw=raw,expected_count=1)
                self.assertFalse(report['dispatched'])
                self.assertFalse(any(parent.iterdir()))
                with self.assertRaises(ValueError):
                    t.gradient_supervisor_preflight(parent,plan,log=log,receipt=receipt,
                            manifest_raw=raw+b'x',expected_count=1)
                candidate,pr,cr=t.reserve_gradient_qualification(parent,plan)
                self.assertFalse(any(candidate.iterdir()))
                self.assertFalse((parent/('lf1_stage_'+fresh['lineage'])).exists())
                with self.assertRaises(ValueError):
                    t.gradient_supervisor_preflight(parent,plan,log=log,receipt=receipt,
                            manifest_raw=raw,expected_count=1)
                with self.assertRaises((ValueError,FileExistsError)):
                    t.reserve_gradient_qualification(parent,revised)
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            with patch.object(t,'write_packet',side_effect=OSError('injected write failure')):
                with self.assertRaises(OSError):
                    t.reserve_gradient_qualification(parent,plan)
            self.assertTrue((parent/('lf1_gradient_'+plan['lineage'])).is_dir())
            with self.assertRaises((ValueError,FileExistsError)):
                t.reserve_gradient_qualification(parent,plan)

    def test_gradient_warning_attribution_and_supervisor_hold(self):
        from unittest.mock import patch
        raw=b'ordinary line\nRuntimeWarning: overflow encountered\nCUDA_ERROR_OUT_OF_MEMORY\nNaN detected\n'
        r=t.gradient_warning_attribution(raw)
        self.assertEqual(r['log_sha256'],t.sha(raw))
        self.assertEqual(r['categories'],dict(overflow=1,nonfinite=1,resource=1,warning=1))
        self.assertEqual([x['line'] for x in r['first_matches']],[2,3,4])
        self.assertFalse(r['warning_origin_verified'])
        self.assertFalse(r['resource_qualified'])
        self.assertFalse(t.gradient_warning_attribution(b'')['resource_qualified'])
        with patch.object(t,'_stop_log_bytes',side_effect=FileNotFoundError), \
             patch.object(t,'gradient_supervisor_preflight',side_effect=AssertionError('unexpected dispatch')):
            with self.assertRaisesRegex(RuntimeError,'HELD'):
                t.supervise_gradient_only(None)

    def test_lf1_nvcc_compat_reject_late_import(self):
        import sys
        from unittest.mock import patch
        # The actual pinned shim is exercised in a fresh CPU subprocess by
        # the optimizer inventory launcher. A late import must fail before IO.
        with patch.dict(sys.modules,{'jax':object()}):
            with patch.dict(t.os.environ,{'JAX_PLATFORMS':'cpu'}):
                with self.assertRaisesRegex(ValueError,'before JAX/Optax import'):
                    t.apply_lf1_nvcc_compat(None)

    def test_installed_optimizer_exact_source_pin(self):
        import optax
        import copy
        candidate=t.optimizer_dependency_witness(optax)
        self.assertTrue(t.bind_installed_optimizer(optax)['source_identity_matched'])
        log=b'LF1_OPTAX_CANDIDATE '+t.canonical(candidate)+b'\n'
        self.assertEqual(t.verify_optimizer_static_log(log),t.verify_optimizer_candidate(candidate))
        for key,value in [('version','0.0'),('source_approved',True)]:
            altered=copy.deepcopy(candidate);altered[key]=value
            with self.assertRaises(ValueError):t.verify_optimizer_candidate(altered)
        altered=copy.deepcopy(candidate)
        altered['python_files'][next(iter(altered['python_files']))]='0'*64
        with self.assertRaises(ValueError):t.verify_optimizer_candidate(altered)
        with self.assertRaises(ValueError):t.verify_optimizer_static_log(log+log)

    def test_gradient_resource_reader_exact_limits(self):
        from unittest.mock import patch
        from . import native_qualification as nq
        contract={'resources':{'gpu_uuid':'GPU-test'}}
        def row(elapsed,used):
            return t.canonical(dict(elapsed=elapsed,sample=dict(uuid='GPU-test',
                         total_mib=12288,used_mib=used)))+b'\n'
        with patch.object(nq,'validate_contract',return_value=contract):
            raw=row(.1,100)+row(2.2,11672)
            report=t.gradient_resource_reader(raw,contract)
            self.assertEqual(report['sampled_peak_mib'],11672)
            self.assertFalse(report['resource_qualified'])
            self.assertFalse(report['instantaneous_peak_verified'])
            for bad in (row(.1,100),row(.1,100)+row(2.2,11673),
                        row(.1,100)+row(.1,100),row(.1,100)+row(3600,100),
                        row(.1,100)+row(2.2,True)):
                with self.assertRaises(ValueError):t.gradient_resource_reader(bad,contract)

    def test_gradient_stop_reservation_without_completion(self):
        import tempfile
        from pathlib import Path
        plan=t.gradient_qualification_plan('1'*40,'2'*40,'3'*64)
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            candidate,_,_=t.reserve_gradient_qualification(parent,plan)
            report=t.gradient_stop_accounting(parent,plan)
            self.assertEqual(report['reserved_backward'],1)
            self.assertIsNone(report['actual_backward_completed'])
            self.assertFalse(report['retry_allowed'])
            self.assertFalse(report['begin_bytes_present'])
            (candidate/'backward_begin.json').write_bytes(b'partial')
            report=t.gradient_stop_accounting(parent,plan)
            self.assertTrue(report['begin_bytes_present'])
            self.assertIsNone(report['actual_backward_completed'])
            self.assertEqual(report['committed_training_transitions'],0)

    def test_gradient_pin_markers_and_typed_plan(self):
        from unittest.mock import patch
        plan=t.gradient_qualification_plan('1'*40,'2'*40,'3'*64)
        for k in ('backward_cap','integrations','runtime_authorized'):
            with self.assertRaises(ValueError):
                t._gradient_claim(dict(plan,**{k:True if k=='backward_cap' else 0 if k=='runtime_authorized' else False}))
        pin=dict(source_identity_matched=True)
        a=b'LF1_OPTAX_PIN_MATCH '+t.canonical(pin)+b'\n'
        b=b'LF1_OPTAX_CPU_PIN_PASS '+t.canonical(dict(backend='cpu',jax='0.4.35',jaxlib='0.4.35'))+b'\n'
        with patch.object(t,'verify_optimizer_static_log',return_value=pin):
            self.assertEqual(t.verify_gradient_static(a+b),pin)
            for bad in (a,b,a+a+b,a+b+b,a+b.replace(b'cpu',b'gpu')):
                with self.assertRaises(ValueError):t.verify_gradient_static(bad)

    def test_wp5_resource_reader_deadline_scope(self):
        from unittest.mock import patch
        from . import native_qualification as nq
        from .lf1_p0 import budget
        res=budget(1)['resources']
        contract={'resources':{'gpu_uuid':'GPU-test'}}
        sample=dict(uuid='GPU-test',total_mib=res['gpu_total_mib'],used_mib=0)
        def raw(last):
            return b''.join(t.canonical(dict(elapsed=x,sample=sample))+b'\n' for x in (0.,last))
        with patch.object(nq,'validate_contract',return_value=contract):
            self.assertEqual(t.gradient_resource_reader(raw(10799.),contract,wp5=True)['last_elapsed'],10799.)
            self.assertEqual(t.gradient_resource_reader(raw(4100.),contract,wp5=True)['last_elapsed'],4100.)
            for last,wp5 in ((3600.,False),(10800.,True),(10801.,True)):
                with self.assertRaisesRegex(ValueError,'gradient sample clock'):
                    t.gradient_resource_reader(raw(last),contract,wp5=wp5)
            with self.assertRaises(ValueError):t.gradient_resource_reader(raw(1.),contract,wp5=1)

    def test_gradient_monitor_cpu_replay_and_tamper(self):
        import tempfile,sys,os
        from pathlib import Path
        from unittest.mock import patch
        from . import native_qualification as nq
        contract={'resources':{'gpu_uuid':'GPU-test'}}
        argv=[sys.executable,'-B','-c','print("warning overflow")']
        with tempfile.TemporaryDirectory() as d,patch.object(nq,'validate_contract',return_value=contract):
            out=Path(d)
            report=t._run_monitored_child(out,argv,cwd=out,environ=dict(os.environ),
                sample=lambda:dict(uuid='GPU-test',total_mib=12288,used_mib=500),
                deadline_seconds=10,interval_seconds=.1,log_cap=65536)
            dispatch=t.sha((out/'dispatch.json').read_bytes())
            def read(args=argv):
                return t.read_gradient_monitor(out,args,contract,dispatch,t.sha(t.canonical(report)))
            self.assertEqual(read()['warnings']['categories']['overflow'],1)
            with self.assertRaises(ValueError):read(argv+['extra'])
            for name in ('worker.log','child_result.json','dispatch.json','resource.jsonl'):
                path=out/name
                raw=path.read_bytes()
                path.write_bytes(raw+b'\n')
                with self.assertRaises(ValueError):read()
                path.write_bytes(raw)
            report['group_quiescent']=False
            (out/'child_result.json').write_bytes(t.canonical(report))
            with self.assertRaises(ValueError):read()

    def test_gradient_authority_isolated_and_terminal_requires_exit(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        plan=t.gradient_qualification_plan('1'*40,'2'*40,'3'*64)
        with tempfile.TemporaryDirectory() as d,patch.object(t,'require_production_authority',return_value=None), \
             patch.object(t,'_stop_log_bytes',side_effect=FileNotFoundError):
            parent=Path(d)
            with self.assertRaisesRegex(RuntimeError,'gradient HELD'):t.supervise_gradient_only(parent,plan)
            with self.assertRaisesRegex(RuntimeError,'gradient HELD'):t._gradient_worker()
            with self.assertRaisesRegex(RuntimeError,'gradient HELD'):t.review_gradient_exit(parent,None)
            self.assertFalse(any(parent.iterdir()))
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            candidate,_,_=t.reserve_gradient_qualification(parent,plan)
            with self.assertRaises(FileNotFoundError):t.gradient_terminal_candidate(parent,plan,[],{},None,None)
            (candidate.parent/'claim.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'terminal plan'):
                t.gradient_terminal_candidate(parent,plan,[],{},None,None)

    def test_gradient_historical_grant_lifecycle(self):
        from pathlib import Path
        from unittest.mock import patch
        from . import native_qualification as nq
        root=Path(t.__file__).resolve().parents[2]
        head='a'*40;seal='b'*40;old='c'*40
        grant=t.canonical(dict(schema='LF1_GRADIENT_OWNER_ONCE_1',seal_commit=seal))
        with patch.object(nq,'git',return_value=(head+' '+seal+'\n').encode()) as git:
            self.assertEqual(t._gradient_grant_head(root,grant),head)
            for parents in ([head,old],[head],[head,seal,old]):
                git.return_value=(' '.join(parents)+'\n').encode()
                with self.assertRaisesRegex(RuntimeError,'gradient HELD'):
                    t._gradient_grant_head(root,grant)
            with self.assertRaisesRegex(ValueError,'grant identity'):
                t._gradient_grant_head(root,grant+b' ')
            git.return_value=(head+' '+old+'\n').encode()
            with patch.object(t.Path,'cwd',return_value=root), \
                 patch.object(t,'_stop_log_bytes',side_effect=lambda p:grant if p.name.endswith('OWNER_ONCE.json') else b'{}'), \
                 patch.object(t,'gradient_git_edges',side_effect=AssertionError('stale grant edge')), \
                 patch.object(t,'_gradient_remote_head',side_effect=AssertionError('stale grant publication')), \
                 patch.object(t,'reserve_gradient_qualification',side_effect=AssertionError('stale grant reservation')), \
                 patch.object(t,'gradient_dependency_inventory',side_effect=AssertionError('stale grant native inventory')):
                for call in (lambda:t.supervise_gradient_only(root), t._gradient_worker,
                             lambda:t.review_gradient_exit(root,None),lambda:t.load_gradient_only(root)):
                    with self.assertRaisesRegex(RuntimeError,'gradient HELD'):call()

    def test_gradient_git_edges_exclusive_additions(self):
        import tempfile,subprocess
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def git(*args):
                return subprocess.check_output(['git','-c','user.name=Fixture','-c',
                    'user.email=fixture@example.invalid','-c','commit.gpgsign=false',*args],cwd=root).decode().strip()
            git('init','-q')
            git('commit','-qm','fixture','--allow-empty')
            plan=t.gradient_qualification_plan(git('rev-parse','HEAD'),git('rev-parse','HEAD^{tree}'),'3'*64)
            base=root/'docs/research_rules'
            base.mkdir(parents=True)
            digest=t.sha(t.canonical(plan))
            body=t.canonical(dict(schema='LF1_GRADIENT_SEAL_1',plan_sha256=digest,
                static={},manifest_sha256='4'*64,optax_sha256=t.OPTAX_CANDIDATE_SHA))
            (base/'LF1_GRADIENT_STATIC_SEAL.json').write_bytes(body)
            git('add','.');git('commit','-qm','synthetic seal')
            grant=t.canonical(dict(schema='LF1_GRADIENT_OWNER_ONCE_1',seal_commit=git('rev-parse','HEAD'),
                gates_sha256=t.sha(t.canonical(t.gradient_gate_proposal())),
                seal_sha256=t.sha(body),plan_sha256=digest,scope='SYNTHETIC_RESOURCE_ONLY',
                backward_cap=1,optimizer_updates=0,integrations=0,native_resets=0,production_admission=False))
            path=base/'LF1_GRADIENT_OWNER_ONCE.json'
            path.write_bytes(grant)
            git('add','.');git('commit','-qm','synthetic edge')
            with patch.object(t,'canonical_evidence_parent',return_value=root):
                def read():return t.gradient_git_edges(root,plan,{},'4'*64)
                self.assertEqual(read(),(root,git('rev-parse','HEAD')))
                path.write_bytes(grant+b' ')
                with self.assertRaises(ValueError):read()
                path.write_bytes(grant)
                (root/'extra').write_bytes(b'x')
                git('add','.');git('commit','--amend','-qm','extra file')
                with self.assertRaisesRegex(ValueError,'exclusive Git edge'):read()

    def test_gradient_held_lifecycle_cpu_fixture(self):
        import tempfile,sys
        from pathlib import Path
        from unittest.mock import patch
        from . import native_qualification as nq,lf1_p1_learner as learner
        plan=t.gradient_qualification_plan('1'*40,'2'*40,'3'*64)
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d)
            pre=dict(evidence_parent=d,plan_sha256=t.sha(t.canonical(plan)),owner_authority_verified=False)
            verified=dict(pre,owner_authority_verified=True)
            slot=parent/('lf1_gradient_'+plan['lineage'])
            # Substitute a CPU-only child, never the real worker or gradient loader.
            code="""import hashlib,json,os,sys
from pathlib import Path
slot=Path(sys.argv[1])
dispatch=hashlib.sha256((slot/'monitor/dispatch.json').read_bytes()).hexdigest()
(slot/'worker_once.json').write_text(json.dumps(dict(pid=os.getpid(),dispatch=dispatch,
    plan_sha256=sys.argv[2]),sort_keys=True,separators=(',',':')))
(slot/'candidate/gradient_result.json').write_bytes(b'{}')
"""
            argv=[sys.executable,'-B','-c',code,str(slot),pre['plan_sha256']]
            root=Path(t.__file__).resolve().parents[2]
            c=nq.validate_contract(t.json.loads((root/nq.CONTRACT).read_bytes()))
            sample=dict(uuid=c['resources']['gpu_uuid'],total_mib=12288,used_mib=1024)
            with patch.object(t,'require_gradient_authority',return_value=(plan,verified)), \
                 patch.object(t,'gradient_supervisor_preflight',return_value=pre), \
                 patch.object(t,'_gradient_cmdline'),patch.object(t,'review_reserved_gradient',return_value=slot), \
                 patch.object(t,'gradient_dependency_inventory'),patch.object(t,'_gradient_argv',return_value=argv), \
                 patch.object(t,'production_gpu_sample',return_value=sample):
                receipt=t.supervise_gradient_only(root,plan,log=b'fixture',receipt=b'fixture',manifest_raw=b'fixture')
                with self.assertRaises(FileExistsError):t.supervise_gradient_only(root,plan)
            api=dict(jax=NS(default_backend=lambda:'cpu',config=NS(jax_enable_x64=False)),
                     jp=None,np=np,types=None,stats=None,networks=None,losses=None,specs=None)
            with patch.object(learner,'make_production_network'),patch.object(learner,'scientific_parameter_template'), \
                 patch.object(t,'read_gradient_probe',return_value={'forward_review':{'fixture':True}}):
                review=t.gradient_terminal_candidate(parent,plan,argv,c,api,receipt)
                self.assertFalse(review['runtime_authorized'] or review['resource_qualified'])
                self.assertTrue(review['review_required'])
                (slot/'exit.json').write_bytes(b'{}')
                with self.assertRaises(ValueError):t.gradient_terminal_candidate(parent,plan,argv,c,api,receipt)

    def test_gradient_reserved_static_readback(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        log,receipt,fresh=self.static_identity_fixture()
        plan=t.gradient_qualification_plan(fresh['source'],fresh['tree'],fresh['static_receipt'])
        manifest=(t.sha(log)+'  static.log\n'+t.sha(receipt)+'  static.receipt\n').encode()
        evidence=dict(log=log,receipt=receipt,manifest_raw=manifest,expected_count=1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            parent=root/'m463_runs'
            parent.mkdir()
            with patch.object(t,'gradient_git_edges',return_value=(parent,'a'*40)), \
                 patch.object(t,'gradient_test_inventory',return_value=1), \
                 patch.object(t,'verify_gradient_static',return_value={}):
                pre=t.gradient_supervisor_preflight(root,plan,inspect_edges=True,**evidence)
                verified=dict(pre,owner_authority_verified=True)
                out,_,_=t.reserve_gradient_qualification(parent,plan)
                slot=out.parent
                t.write_packet(slot/'preflight.json',t.canonical(verified),t.MANIFEST_CAP)
                t._persist_gradient_static(slot,evidence)
                self.assertEqual(t.review_reserved_gradient(root,plan,verified),slot)
                with self.assertRaisesRegex(ValueError,'already reserved'):
                    t.gradient_supervisor_preflight(root,plan,inspect_edges=True,**evidence)
                for name in ('static/static.log','static/static.receipt','static/SHA256SUMS',
                             'claim.json','plan.json','preflight.json'):
                    path=slot/name
                    raw=path.read_bytes()
                    path.write_bytes(raw+b' ')
                    with self.assertRaises(ValueError):t.review_reserved_gradient(root,plan,verified)
                    path.write_bytes(raw)
                self.assertFalse(any(out.iterdir()))

    def test_gradient_norm_diagnostic_float64(self):
        got=t.gradient_norm_evidence(np,[np.array([0.,3.],np.float32),np.array([4.],np.float32)])
        self.assertEqual((got['l2_float64'],got['nonzero'],got['elements']),(5.,2,3))
        self.assertTrue(got['diagnostic_only'] and got['exceeds_clip_norm'])
        for bad in ([],[np.array([np.inf],np.float32)],[np.array([1.],np.float64)]):
            with self.assertRaises(ValueError):t.gradient_norm_evidence(np,bad)

    def test_gradient_cuda_observed_reciprocal_97_exact(self):
        from unittest.mock import patch
        from pathlib import Path
        limits=t.json.loads((Path(t.__file__).resolve().parents[2]/'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes())['limits']
        n=32
        c=np.array(0x3c28e840,dtype=np.uint32).view(np.float32)
        def series(width,offset):
            i=np.arange(n*32*width,dtype=np.int32).reshape(n,32,width)
            return ((i+offset)%97-48).astype(np.float32)*c
        def obs(offset):
            return dict(state=series(103,offset),privileged_state=series(216,13+offset))
        raw=series(29,7)
        i=np.arange(n*32,dtype=np.int32).reshape(n,32)
        reward=(i%31-15).astype(np.float32)/np.float32(31)
        data=NS(observation=obs(0),next_observation=obs(1),action=np.tanh(raw),
                reward=reward,extras=dict(policy_extras=dict(raw_action=raw)))
        with patch.object(t,'BATCH',n):
            def run():
                return t.gradient_fixture_identity(np,data,np.array([0,2],np.uint32),limits)
            actual=run()
            self.assertEqual(actual['arithmetic']['reward'],'division')
            self.assertTrue(all(v=='cuda_observed_reciprocal_97'
                                for k,v in actual['arithmetic'].items() if k!='reward'))
            x=data.observation['state'].reshape(-1)
            # A different allowed mode in only one element must not pass,
            # even if the mismatch occurs in the second validation chunk.
            j=65536
            saved=x[j]
            x[j]=np.float32(j%97-48)/np.float32(97)
            self.assertNotEqual(saved,x[j])
            with self.assertRaisesRegex(ValueError,'gradient synthetic sequence'):run()
            x[j]=saved
            saved=raw.flat[0]
            raw.flat[0]=saved+np.float32(1.)
            with self.assertRaisesRegex(ValueError,'gradient synthetic sequence'):run()
            raw.flat[0]=saved
            self.assertEqual(run(),actual)

    def test_gradient_independent_forward_reconstruction(self):
        from unittest.mock import patch
        from pathlib import Path
        from .test_lf1_p1 import critic
        limits=t.json.loads((Path(t.__file__).resolve().parents[2]/'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes())['limits']
        weights=critic()
        weights["['normalizer'].mean['state']"]=np.zeros(103,np.float32)
        weights["['normalizer'].std['state']"]=np.ones(103,np.float32)
        for i,(a,b) in enumerate([(103,512),(512,256),(256,64),(64,58)]):
            prefix="['params'].policy['params']['hidden_"+str(i)+"']"
            weights[prefix+"['kernel']"]=np.zeros((a,b),np.float32)
            weights[prefix+"['bias']"]=np.zeros(b,np.float32)
        n=5
        def series(width,offset):
            x=np.arange(n*32*width).reshape(n,32,width)
            return ((x+offset)%97-48).astype(np.float32)/np.float32(97)
        def obs(offset):
            return dict(state=series(103,offset),privileged_state=series(216,13+offset))
        raw=series(29,7)
        z=raw.astype(np.float64)
        std=np.log(2.)+.001
        old=np.sum(-.5*(z/std)**2-.5*np.log(2*np.pi)-np.log(std)+2*np.log(np.cosh(z)),axis=-1).astype(np.float32)
        i=np.arange(n*32).reshape(n,32)
        reward=(i%31-15).astype(np.float32)/np.float32(31)
        tr=i%127==0
        term=(i%113==0)&~tr
        data=NS(observation=obs(0),next_observation=obs(1),action=np.tanh(raw),reward=reward,
                discount=(~(term|tr)).astype(np.float32),extras=dict(policy_extras=dict(raw_action=raw,
                log_prob=old),state_extras=dict(truncation=tr.astype(np.float32))))
        inp=dict(data=data,key=np.array([0,2],np.uint32))
        zero=np.zeros((32,n),np.float32)
        vs=zero.copy()
        adv=zero.copy()
        for k in reversed(range(32)):
            future=(vs[k+1] if k<31 else 0)*data.discount[:,k]*.98
            vs[k]=(.1*reward[:,k]+.95*future)*(~tr[:,k])
            adv[k]=(.1*reward[:,k]+future)*(~tr[:,k])
        w=dict(target_logp=old.T.copy(),behavior_logp=old.T,ratio=zero+1,baseline=zero,vs=vs,
               bootstrap=zero[0],logits=np.zeros((32,n,58),np.float32),advantages=zero,
               raw_advantages=adv,rewards=reward.T*np.float32(.1),truncation=tr.T.astype(np.float32),
               termination=term.T.astype(np.float32))
        with patch.object(t,'BATCH',n):
            def run():return t.gradient_forward_review(np,inp,w,weights,limits)
            self.assertTrue(run()['replay']['existing_numerical_limits_pass'])
            for x in (inp['key'],data.observation['state'],data.next_observation['privileged_state'],
                      raw,data.action,reward,w['target_logp'],w['raw_advantages']):
                saved=x.flat[0]
                x.flat[0]=saved+1
                with self.assertRaises(ValueError):run()
                x.flat[0]=saved

    def test_gradient_publication_precedes_reservation(self):
        from pathlib import Path
        from unittest.mock import patch
        import subprocess
        plan=t.gradient_qualification_plan('1'*40,'2'*40,'3'*64)
        head='a'*40
        verified=dict(edge_head=head)
        ref='refs/heads/research/iarl-foundation-first'
        exact=(head+'\t'+ref+'\n').encode()
        with patch.object(t,'_gradient_local_grant',return_value=(plan,verified)), \
             patch.object(subprocess,'check_output',return_value=exact) as run, \
             patch.object(t,'reserve_gradient_qualification',side_effect=AssertionError('reservation')):
            self.assertEqual(t.require_gradient_authority(),(plan,verified))
            self.assertEqual(run.call_args[0][0][-2:],
                             ['https://github.com/nguyenbui5701/G1_PAPER_REPRO.git',ref])
            for raw in (b'',exact+exact,exact.replace(b'aaaa',b'bbbb'),exact.replace(b'heads',b'tags')):
                run.return_value=raw
                with self.assertRaisesRegex(ValueError,'published branch mismatch'):
                    t.supervise_gradient_only(Path.cwd(),plan)
            run.side_effect=subprocess.TimeoutExpired('git',30)
            with self.assertRaises(subprocess.TimeoutExpired):t.supervise_gradient_only(Path.cwd(),plan)

    def test_gradient_exact_inventory_reject_identity_substitution(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from . import native_qualification as nq
        with tempfile.TemporaryDirectory() as d:
            path='research/locomotion_foundation/test_synthetic.py'
            p=Path(d)/path
            p.parent.mkdir(parents=True)
            p.write_text('class Held:\n    def test_a(self):pass\n    def test_b(self):pass\n')
            first=b'test_a (research.locomotion_foundation.test_synthetic.Held) ... ok\n'
            second=b'test_b (research.locomotion_foundation.test_synthetic.Held)\nDocstring. ... ok\n'
            with patch.object(nq,'git',return_value=path.encode()):
                self.assertEqual(t.gradient_test_inventory(d,second+first),2)
                for raw in (first+first,first+second.replace(b'Held',b'Other'),first,second+first+first):
                    with self.assertRaises(ValueError):t.gradient_test_inventory(d,raw)

    def test_gradient_live_process_reject_stale_worker(self):
        import tempfile,os
        from pathlib import Path
        from unittest.mock import patch
        plan=t.gradient_qualification_plan('1'*40,'2'*40,'3'*64)
        with tempfile.TemporaryDirectory() as d,patch.object(t.os,'getsid',return_value=os.getpid()), \
             patch.object(t,'_gradient_cmdline'),patch.object(t.os,'getppid',return_value=os.getpid()):
            parent=Path(d)
            out,_,_=t.reserve_gradient_qualification(parent,plan)
            slot=out.parent
            monitor=slot/'monitor'
            monitor.mkdir()
            (slot/'static').mkdir()
            (slot/'preflight.json').write_bytes(b'{}')
            for name in ('resource.jsonl','worker.log'):(monitor/name).touch()
            dispatch=t.canonical(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=os.getpid(),
                argv_sha256=t.sha(t.canonical(t._gradient_argv())),runtime_authorized=False))
            (monitor/'dispatch.json').write_bytes(dispatch)
            record=dict(pid=os.getpid(),dispatch=t.sha(dispatch),plan_sha256=t.sha(t.canonical(plan)))
            claim=slot/'worker_once.json'
            claim.write_bytes(t.canonical(dict(record,pid=0)))
            with self.assertRaises(ValueError):t._gradient_process_binding(slot,plan)
            claim.write_bytes(t.canonical(record))
            t._gradient_process_binding(slot,plan)
            (out/'backward_begin.json').touch()
            with self.assertRaises(ValueError):t._gradient_process_binding(slot,plan)

    def test_gradient_capture_and_process_identity(self):
        import tempfile,os
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            plan=t.gradient_qualification_plan('1'*40,'2'*40,t.sha(b'original'))
            prefix='lf1_p1_gradient_admission_static_'+plan['source'][:12]+'_'
            def capture(name,raw):
                out=root/(prefix+name)
                out.mkdir()
                (out/'static.receipt').write_bytes(raw)
                (out/'static.log').write_bytes(b'log')
                (out/'SHA256SUMS').write_bytes(b'manifest')
            capture('00000001',b'other')
            with self.assertRaises(ValueError):t._gradient_static_inputs(root,plan,1)
            capture('00000002',b'original')
            self.assertEqual(t._gradient_static_inputs(root,plan,1)['receipt'],b'original')
            capture('00000003',b'original')
            with self.assertRaises(ValueError):t._gradient_static_inputs(root,plan,1)
        argv=Path('/proc/self/cmdline').read_bytes().split(b'\0')[:-1]
        t._gradient_cmdline(os.getpid(),argv)
        with self.assertRaises(ValueError):t._gradient_cmdline(os.getpid(),argv+[b'extra'])
        with self.assertRaises(ValueError):t._gradient_cmdline(os.getpid(),t._gradient_supervisor_argv())
