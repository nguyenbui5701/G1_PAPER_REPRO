"""LF1-P0 host-only prospective contracts and negative transaction tests."""
import json
import tempfile
import unittest
from pathlib import Path
from . import lf1_p0 as p


def h(block=1,initial='1'*64):
    return p.header(block,'2'*64,initial,'3'*40,'4'*64,'5'*64)


def rows(head,final=None):
    events=[dict(kind='header',value=head)]
    state=head['initial']
    for r in range(p.ROLLOUTS):
        events.append(dict(kind='collect_begin',rollout=r,before=state))
        events.append(dict(kind='pre_sgd',rollout=r,controls=p.ROWS,behavior_packet='a'*64,
                           physical_packet='b'*64,gae_packet='c'*64))
        for u in range(p.UPDATES):
            events.append(dict(kind='sgd_begin',rollout=r,update=u))
            events.append(dict(kind='sgd_end',rollout=r,update=u,metrics='d'*64))
        state=final if r==p.ROLLOUTS-1 and final else p.sha(str(r).encode())
        events.append(dict(kind='rollout_end',rollout=r,after=state))
    events.append(dict(kind='snapshot',sha256=state,env_steps=head['block']*p.ROLLOUTS*p.ROWS,
                       optimizer_updates=head['block']*p.ROLLOUTS*p.UPDATES))
    result=[]
    for event in events:
        result.append(p.record(result[-1] if result else None,event))
    return result


class LF1P0Test(unittest.TestCase):
    def test_scientific_candidate_preserves_inherited_gates(self):
        from .qualification_reader import validate_scientific_limits
        from .numerical_proposal import scientific_limits_proposal
        limits=p.scientific_candidate()
        self.assertEqual(validate_scientific_limits(limits),limits)
        self.assertEqual(limits['motion']['min_touchdowns_per_foot'],3)
        self.assertEqual(limits['max_settle_ticks'],75)
        self.assertEqual(limits['min_consecutive_rounds'],2)
        with self.assertRaises(ValueError):validate_scientific_limits(scientific_limits_proposal())

    def test_exact_prospective_budgets(self):
        from .foundation_contract import BLOCK_TRANSITIONS,BLOCK_UPDATES
        a,b=p.budget(1),p.budget(2)
        self.assertEqual((BLOCK_TRANSITIONS,BLOCK_UPDATES),(9961472,1520))
        self.assertEqual(a['train']['control_transitions'],BLOCK_TRANSITIONS)
        self.assertEqual(a['train']['optimizer_updates'],BLOCK_UPDATES)
        self.assertEqual(a['train']['reset_cap'],9969664)
        self.assertEqual(a['train']['forward_cap'],119545856)
        self.assertEqual(a['train']['integration_cap'],99614720)
        self.assertEqual(b['train']['initial_resets'],0)
        self.assertEqual(a['evaluation']['trials'],0)
        self.assertEqual(b['evaluation']['control_cap'],80000)
        self.assertEqual(b['evaluation']['forward_cap'],880160)
        self.assertEqual(sum(p.budget(i)['evaluation']['control_cap'] for i in range(1,17)),1200000)
        self.assertFalse(a['runtime_authorized'])
        with self.assertRaises(ValueError):p.budget(17)

    def test_seed_plan_deterministic_and_disjoint(self):
        old=list(range(159));q=list(range(200,222))
        a=p.seed_plan(old,q)
        self.assertEqual(a,p.seed_plan(old[::-1],q[::-1]))
        selected=[a['train_root']]+sum(a['evaluation_rounds'].values(),[])
        self.assertEqual(len(selected),481)
        self.assertEqual(len(set(selected)),481)
        self.assertFalse(set(selected)&set(old+q))
        self.assertFalse(a['holdout'])
        self.assertFalse(a['complete_registry_approved'])

    def test_seed_plan_rejects_invalid_inventory(self):
        old=list(range(159));q=list(range(200,222))
        for bad in (old[:-1],old[:-1]+[True],old[:-1]+[0],old[:-1]+[2**32]):
            with self.assertRaises(ValueError):p.seed_plan(bad,q)
        with self.assertRaises(ValueError):p.seed_plan(old,q[:-1]+[1])

    def test_full_journal_is_candidate_not_commit(self):
        head=h();r=rows(head);out=p.replay(head,r)
        self.assertTrue(out['structural_complete'])
        self.assertEqual(out['completed_rollouts'],38)
        self.assertEqual(out['charged_control_cap'],9961472)
        self.assertEqual(out['completed_collection_controls'],9961472)
        self.assertEqual(out['attempted_updates'],1520)
        self.assertEqual(out['completed_updates'],1520)
        self.assertIsNotNone(out['candidate'])
        self.assertFalse(out['committed'])
        self.assertFalse(out['raw_evidence_verified'])
        self.assertFalse(out['runtime_authorized'])

    def test_pilot_journal_single_rollout_and_scope(self):
        head=p.header(1,'2'*64,'1'*64,'3'*40,'4'*64,'5'*64,pilot_held=True)
        events=[x['event'] for x in rows(h())[:84]]
        events[0]=dict(kind='header',value=head)
        events[2]=dict(events[2],controls=8192)
        # One header, collect, pre-SGD, 40 begin/end pairs and rollout_end.
        self.assertEqual(events[-1]['kind'],'rollout_end')
        events.append(dict(kind='snapshot',sha256=events[-1]['after'],env_steps=8192,optimizer_updates=40))
        records=[]
        for e in events:records.append(p.record(records[-1] if records else None,e))
        out=p.replay(head,records)
        self.assertEqual((out['completed_collection_controls'],out['completed_updates']),(8192,40))
        self.assertEqual(p.replay(head,records[:-1])['pending'],'snapshot')
        self.assertTrue(out['structural_complete'])
        self.assertFalse(out['runtime_authorized'])
        with self.assertRaises(ValueError):p.replay(h(),records)
        with self.assertRaises(ValueError):p.replay(head,records[:2]+[p.record(records[1],dict(events[2],controls=p.ROWS))])
        with self.assertRaises(ValueError):p.header(2,'2'*64,'1'*64,'3'*40,'4'*64,'5'*64,pilot_held=True)

        recovered=p.header(1,'2'*64,'1'*64,'3'*40,'4'*64,'5'*64,pilot_held=True,recovered=True)
        resumed=[dict(kind='header',value=recovered),
                 dict(kind='recover_begin',rollout=0,before=recovered['initial'],original_plan=recovered['lineage']),
                 *events[2:-1]]
        records=[]
        for e in resumed:records.append(p.record(records[-1] if records else None,e))
        out=p.replay(recovered,records)
        self.assertEqual((out['charged_control_cap'],out['completed_collection_controls'],
                          out['recovered_training_rows'],out['completed_updates']),(0,0,8192,40))
        self.assertEqual(out['pending'],'snapshot')
        with self.assertRaises(ValueError):p.replay(recovered,[records[0],p.record(records[0],events[1])])
        with self.assertRaises(ValueError):p.header(1,'4'*64,'1'*64,'3'*40,'4'*64,'5'*64,
                                                   pilot_held=True,recovered=True)

    def test_partial_collection_and_sgd_are_not_committed(self):
        head=h();r=rows(head)
        a=p.replay(head,r[:2]);b=p.replay(head,r[:4])
        self.assertEqual((a['charged_control_cap'],a['completed_collection_controls']),(p.ROWS,0))
        self.assertEqual((b['attempted_updates'],b['completed_updates']),(1,0))
        self.assertEqual(b['pending'],'sgd_end')
        for o in (a,b):
            self.assertFalse(o['structural_complete'])
            self.assertIsNone(o['candidate'])
            self.assertFalse(o['committed'])

    def test_journal_rejects_reordering_and_counter_tamper(self):
        head=h();r=rows(head)
        with self.assertRaises(ValueError):p.replay(head,r[:2]+r[3:4])
        with self.assertRaises(ValueError):p.replay(head,r[:3]+[p.record(r[2],dict(kind='sgd_begin',rollout=False,update=0))])
        event=dict(r[-1]['event'],env_steps=1)
        with self.assertRaises(ValueError):p.replay(head,r[:-1]+[p.record(r[-2],event)])
        with self.assertRaises(ValueError):p.replay(h(2),r)
        with self.assertRaises(ValueError):p.replay(head,r+[p.record(r[-1],dict(kind='collect_begin'))])

    def test_exclusive_journal_writer_and_reader(self):
        head=h();r=rows(head)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'journal.log'
            w=p.JournalWriter(path,head)
            try:
                w.append(r[1]['event'])
                with self.assertRaises(ValueError):w.append(r[3]['event'])
            finally:w.close()
            self.assertEqual(p.read_journal(path),r[:2])
            with self.assertRaises(FileExistsError):p.JournalWriter(path,head)
            raw=path.read_bytes()
            path.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):p.read_journal(path)
            path.write_bytes(raw.replace(b'\n',b'\r\n'))
            with self.assertRaises(ValueError):p.read_journal(path)

    def test_typed_snapshot_binding_without_update(self):
        import numpy as np
        import struct
        def packet(block):
            arrays={f"['{k}']":np.asarray(v,dtype=np.int64) for k,v in
                    dict(env_steps=block*p.ROLLOUTS*p.ROWS,optimizer_updates=block*p.ROLLOUTS*p.UPDATES,
                         rollouts=block*p.ROLLOUTS).items()}
            for k in ('params','optimizer','normalizer','environment'):
                arrays[f"['{k}']['synthetic']"]=np.asarray([block],dtype=np.float32)
            for k in ('collector_key','sgd_key'):
                arrays[f"['{k}']"]=np.asarray([0,block],dtype=np.uint32)
            leaves=[];chunks=[]
            for path,a in sorted(arrays.items()):
                raw=a.tobytes();chunks.append(raw)
                leaves.append(dict(path=path,dtype=a.dtype.str,shape=list(a.shape),bytes=len(raw),sha256=p.sha(raw)))
            meta=p.canonical(dict(structure_sha256='0'*64,leaves=leaves))
            return b'LF0LEAF1\n'+struct.pack('>Q',len(meta))+meta+b''.join(chunks)
        a,b=packet(0),packet(1);head=h(initial=p.sha(a));r=rows(head,final=p.sha(b))
        out=p.check_candidate_snapshot(np,a,b,head,r)
        self.assertFalse(out['committed'])
        self.assertEqual(out['end']['env_steps'],9961472)
        with self.assertRaises(ValueError):p.check_candidate_snapshot(np,a,b,head,r[:-1])
        with self.assertRaises(ValueError):p.check_candidate_snapshot(np,a,b[:-1]+bytes([b[-1]^1]),head,r)
        with self.assertRaises(ValueError):p.inspect_snapshot(np,b,p.sha(b),0)

    def test_actual_r15_closure_and_warning_receipt(self):
        root=Path(__file__).resolve().parents[2]
        old=root/'m463_runs'/'lf0_integrated_native_r15'
        raw=(old/'reader.json').read_bytes()
        self.assertEqual(p.sha(raw),p.R15_RECEIPT)
        r=json.loads(raw)
        self.assertEqual(r['status'],'LF0_NATIVE_TECHNICAL_EVIDENCE_REPLAYED')
        self.assertFalse(r['lf1_authorized'])
        self.assertEqual(r['optimizer_updates'],0)
        self.assertEqual(r['committed_training_transitions'],0)
        self.assertEqual(r['results']['N5_behavior']['invalid_flat_ids'],[])
        worker=(old/'worker.log').read_bytes()
        self.assertEqual(p.sha(worker),'8179093def26702ef6ca1305ab166ef820156e32535cd727c2c7889494eaab6d')
        self.assertEqual(worker.count(b'RuntimeWarning: overflow encountered in cast'),51)
        self.assertEqual(worker.count(b'Failed to parse int literal:'),1)
