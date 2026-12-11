"""Host-only admission supervisor regressions, no native imports or dispatch."""
import tempfile
import os
import io
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from unittest.mock import patch
from . import lf1_rollout_supervisor as r
from . import lf1_p1_transaction as t
from . import lf1_seed_scope as seeds


class LF1RolloutSupervisorTest(unittest.TestCase):
    def test_rollout_reservation_consumes_stable_namespace(self):
        p=r.plan('1'*40,'2'*40,'3'*64)
        body=r.seal_body(p,{},'4'*64)
        grant=r.grant_body('5'*40,body)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            evidence={k:b'fixture' for k in ('static.log','static.receipt','SHA256SUMS')}
            slot=r.reserve(root,p,body,grant,'6'*40,evidence)
            self.assertEqual(slot.name,r.SLOT)
            self.assertEqual(r.exact_doc(slot/'claim.json'),r.claim(p))
            self.assertEqual(r.claim(p)['reservation']['backward_cap'],0)
            self.assertEqual(r.claim(p)['reservation']['optimizer_updates'],0)
            changed=r.plan('7'*40,'8'*40,'9'*64)
            with self.assertRaises(FileExistsError):
                r.reserve(root,changed,body,grant,'6'*40,evidence)
            stop=r.stop_accounting(slot,p)
            self.assertIsNone(stop['operation_prefix'])
            self.assertFalse(stop['retry_allowed'])

    def test_rollout_current_scope_exact_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=root/'current.json';path.write_bytes(b'{}')
            with redirect_stdout(io.StringIO()), patch.object(seeds.nq,'seed_scope_paths',return_value=['current.json','unknown.json']):
                paths,report=seeds.classify_scope(root,{},extra={'current.json':b'{}'})
                self.assertEqual(paths,['unknown.json'])
                self.assertEqual(report['current_metadata'],['current.json'])
                with self.assertRaises(ValueError):
                    seeds.classify_scope(root,{},extra={'current.json':b'[]'})
                with self.assertRaises(ValueError):
                    seeds.classify_scope(root,{'current.json':{}},extra={'current.json':b'{}'})

    def test_rollout_model_exact_reference_and_adapter_cleanup(self):
        with patch.object(r,'r15_reference',return_value=({'rows':[1]},{'copy':True})):
            self.assertTrue(r.model_check(None,{'rows':[1]},{'copy':True}))
            with self.assertRaises(ValueError):r.model_check(None,{'rows':[2]},{'copy':True})
            with self.assertRaises(ValueError):r.model_check(None,{'rows':[1]},{'copy':False})
        from . import model_binding as m
        restored=[]
        def install(*args):return {},lambda:restored.append('collision')
        with patch.dict(os.environ,{},clear=True), \
             patch.object(r,'live_worker',return_value=Path('/fixture')), \
             patch.object(m,'install_plane_box_adapter',side_effect=install), \
             patch.object(m,'install_cpu_style_solver_adapter',side_effect=ValueError('solver STOP')):
            with self.assertRaisesRegex(ValueError,'solver STOP'):r.adapters(None,None,{})
        self.assertEqual(restored,['collision'])

    def test_rollout_missing_authority_precedes_reservation(self):
        with patch.object(r,'exact_doc',side_effect=FileNotFoundError), \
             patch.object(r,'reserve',side_effect=AssertionError('unexpected reservation')), \
             patch.object(t,'_run_monitored_child',side_effect=AssertionError('unexpected worker')):
            for call in (r.supervise,r.worker,t.require_rollout_admission_authority):
                with self.assertRaisesRegex(RuntimeError,'HELD'):call()
        with self.assertRaisesRegex(RuntimeError,'production transaction HELD'):
            t.require_production_authority()

    def test_rollout_stop_preserves_partial_native_charge(self):
        p=r.plan('1'*40,'2'*40,'3'*64)
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);candidate=slot/'candidate';candidate.mkdir()
            ledger=t.OperationJournal(candidate/'operations.jsonl',1,max_rollouts=1)
            ledger('reset',t.LANES,'begin');ledger.close()
            report=r.stop_accounting(slot,p)
            self.assertEqual(report['operation_prefix']['charged']['reset'],t.LANES)
            self.assertEqual(report['operation_prefix']['completed']['reset'],0)
            self.assertFalse(report['actual_completion_verified'])
            self.assertFalse(report['retry_allowed'])

    def test_rollout_git_edges_exact_and_inactive(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def git(*args):
                return subprocess.check_output(['git','-c','user.name=Fixture','-c',
                    'user.email=fixture@example.invalid','-c','commit.gpgsign=false',*args],cwd=root).decode().strip()
            git('init','-q')
            (root/'G1_RESEARCH_RULES.md').write_text('fixture')
            git('add','.');git('commit','-qm','source')
            p=r.plan(git('rev-parse','HEAD'),git('rev-parse','HEAD^{tree}'),'3'*64)
            body=r.seal_body(p,{},'4'*64)
            (root/r.SEAL).parent.mkdir(parents=True)
            (root/r.SEAL).write_bytes(r.canonical(body))
            git('add','.');git('commit','-qm','seal')
            grant=r.grant_body(git('rev-parse','HEAD'),body)
            (root/r.GRANT).write_bytes(r.canonical(grant))
            git('add','.');git('commit','-qm','grant')
            head=git('rev-parse','HEAD')
            module=root/'research/locomotion_foundation/lf1_rollout_supervisor.py'
            with patch.object(r,'__file__',str(module)),patch.object(r.Path,'cwd',return_value=root), \
                 patch.object(r.nq,'ROOT_BLOB',git('rev-parse','HEAD:G1_RESEARCH_RULES.md')), \
                 patch.object(t,'canonical_evidence_parent',return_value=root):
                self.assertEqual(r.local_authority(root),(p,body,grant,head,root))
                (root/r.GRANT).write_bytes(r.canonical(dict(grant,optimizer_updates=1)))
                with self.assertRaises(ValueError):r.local_authority(root)
                (root/r.GRANT).write_bytes(r.canonical(grant))
                (root/'extra').write_text('unexpected')
                git('add','.');git('commit','-qm','inactive')
                with self.assertRaisesRegex(RuntimeError,'HELD'):r.local_authority(root)

    def test_rollout_adapter_role_requires_live_child_and_cleans(self):
        slot=Path('/fixture')
        with patch.dict(os.environ,{},clear=True):
            with patch.object(r,'live_worker',side_effect=RuntimeError('HELD')):
                with self.assertRaisesRegex(RuntimeError,'HELD'):
                    with r._r15_adapter_install_role():self.fail('role entered')
                self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
            with patch.object(r,'live_worker',return_value=slot):
                with r._r15_adapter_install_role() as p:
                    self.assertEqual(p,slot)
                    self.assertEqual(os.environ['LF0_NATIVE_ROLE'],'worker')
                self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
                with self.assertRaisesRegex(ValueError,'fixture STOP'):
                    with r._r15_adapter_install_role():raise ValueError('fixture STOP')
                self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
                with self.assertRaisesRegex(ValueError,'role drift'):
                    with r._r15_adapter_install_role():os.environ['LF0_NATIVE_ROLE']='reader'
                self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
                os.environ['LF0_NATIVE_ROLE']='worker'
                with self.assertRaisesRegex(ValueError,'inherited LF0 role'):
                    with r._r15_adapter_install_role():self.fail('inherited role accepted')
                self.assertEqual(os.environ['LF0_NATIVE_ROLE'],'worker')

    def test_rollout_all_three_adapters_receive_role_and_reverse_cleanup(self):
        from types import SimpleNamespace as NS
        from . import model_binding as m
        events=[]
        def install(name):
            def run(*args):
                self.assertEqual(os.environ.get('LF0_NATIVE_ROLE'),'worker')
                events.append(name)
                return {},lambda:events.append('restore '+name)
            return run
        api=dict(env=NS(lf0_model_witness={},_config=NS(to_dict=lambda:{})),
                 model_copy={},config_sha256='x',projection_sha256='y',reset_projection={})
        with patch.dict(os.environ,{},clear=True), \
             patch.object(r,'live_worker',return_value=Path('/fixture')), \
             patch.object(r,'model_check',return_value=True),patch.object(r,'save'), \
             patch.object(m,'install_plane_box_adapter',side_effect=install('collision')), \
             patch.object(m,'install_cpu_style_solver_adapter',side_effect=install('solver')), \
             patch.object(m,'install_spatial_force_adapter',side_effect=install('spatial')):
            with r.adapters(None,None,api):
                self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
                self.assertEqual(events,['collision','solver','spatial'])
            self.assertEqual(events,['collision','solver','spatial','restore spatial','restore solver','restore collision'])

    def test_r2_distinct_lineage_markers_and_no_retry(self):
        self.assertNotEqual(r.SLOT,r.ROLLOUT_STOP_SLOT.rstrip('/').split('/')[-1])
        self.assertTrue(r.SEAL.endswith('LF1_ROLLOUT_R2_STATIC_SEAL.json'))
        self.assertTrue(r.GRANT.endswith('LF1_ROLLOUT_R2_OWNER_ONCE.json'))
        p=r.plan('1'*40,'2'*40,'3'*64)
        body=r.seal_body(p,{},'4'*64)
        grant=r.grant_body('5'*40,body)
        self.assertEqual(grant['prior_rollout_stop'],r.R1_ARCHIVE)
        self.assertEqual(grant['requalification_attempt'],2)
        self.assertEqual(r.claim(p)['reservation'],t.rollout_admission_contract())
        self.assertFalse(r.claim(p)['retry_allowed'])
        old=dict(p,lineage=r.ROLLOUT_STOP_SLOT.rstrip('/').split('_')[-1])
        with self.assertRaises(ValueError):r.claim(old)

    def test_r2_empty_operation_prefix_is_not_completion(self):
        p=r.plan('1'*40,'2'*40,'3'*64)
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);candidate=slot/'candidate';candidate.mkdir()
            ledger=t.OperationJournal(candidate/'operations.jsonl',1,max_rollouts=1)
            ledger.close()
            stop=r.stop_accounting(slot,p)
            self.assertEqual(stop['operation_receipt']['bytes'],0)
            self.assertEqual(stop['operation_prefix']['charged'],dict(control=0,reset=0))
            self.assertFalse(stop['actual_completion_verified'])
            self.assertFalse(stop['retry_allowed'])

    def test_r2_r1_reference_rejects_mutated_archive_before_zip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            outer=root/r.ROLLOUT_STOP_OUT;outer.mkdir(parents=True)
            slot=root/r.ROLLOUT_STOP_SLOT;slot.mkdir(parents=True)
            outer.with_suffix('.zip').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'R1 STOP archive identity'):
                r.r1_reference(root)
