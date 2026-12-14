"""Synthetic held R3 orchestration regressions; no native imports or dispatch."""
import tempfile
import unittest
from pathlib import Path
from . import lf1_r4_r3_runtime_held as r

class R3RuntimeHeldTest(unittest.TestCase):
    def plan(self):
        return r.plan('a'*40,'b'*40)

    def report(self,passed=True):
        return dict(measurement_valid=True,logical_solve_records=11,solver_reports=[{}]*11,
            scientific_acceptance=False,runtime_authorized=False,production_authorized=False,
            physical=dict(historical=dict(historical_gate='PASS' if passed else 'FAIL',
                historical_identity=passed,batch_context_parity_verified=False)))

    def test_plan_scope_and_no_authority(self):
        p=self.plan()
        self.assertEqual((p['controls'],p['integrations'],p['forwards']),(49,490,539))
        self.assertEqual(p['packet_bytes_cap'],49*4*1024*1024)
        self.assertNotEqual(p['slot'],r.old.SLOT)
        self.assertFalse(p['runtime_authorized'])
        # Exercise the real missing-authority path in an isolated checkout.
        # The live repository can retain consumed R3 seal/grant artifacts.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(r.Path,'cwd',return_value=Path(tmp)):
                with self.assertRaisesRegex(RuntimeError,'distinct static seal and Owner grant required'):
                    r.require_grant()
        for k,v in [('controls',50),('runtime_authorized',True),('historical_mismatch_policy','CONTINUE')]:
            with self.assertRaises(ValueError):r.require_held_plan(dict(p,**{k:v}))

    def test_interface_receipt_rejects_substitution(self):
        with self.assertRaises(ValueError):r.interface_receipt(b'PASS')
        with self.assertRaises(ValueError):r.interface_receipt(b'x'*r.INTERFACE_BYTES)

    def test_complete_journal_and_independent_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan();calls=[];seen=[]
            def step(lane,tick):
                calls.append((lane,tick));return bytes([lane,tick])
            def validate(i,raw):
                self.assertEqual(raw,bytes(r.b.ROWS[i]));seen.append(i);return self.report()
            counts=r.execute_prefix(out,p,step,validate)
            self.assertEqual(calls,list(r.b.ROWS));self.assertEqual(counts['completed_controls'],49)
            seen.clear()
            result=r.read_prefix(out,p,validate,complete=True,include_reports=True)
            self.assertEqual(result['control_reports'],[self.report()]*49)
            self.assertEqual(seen,list(range(49)))
            self.assertEqual(result['journal_completed_controls'],49)
            self.assertIsNone(result['actual_completion'])
            self.assertFalse(result['actual_dispatch_proven'])
            with self.assertRaises(ValueError):r.execute_prefix(out,p,step,validate)

    def test_historical_fail_retains_unaccepted_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan();calls=[]
            def step(lane,tick):
                calls.append((lane,tick));return b'packet'
            with self.assertRaisesRegex(ValueError,'historical identity FAIL'):
                r.execute_prefix(out,p,step,lambda i,raw:self.report(False))
            self.assertEqual(len(calls),1)
            self.assertEqual({x.name for x in out.iterdir()},{'00.begin','00.leaf'})
            result=r.read_prefix(out,p,lambda i,raw:self.fail('pending accepted'),complete=False)
            self.assertEqual(result['counts']['reserved_controls'],1)
            self.assertEqual(result['counts']['completed_controls'],0)
            self.assertFalse(result['pending_packet']['validated'])
            self.assertIsNone(result['actual_completion'])
            pending=r.review_pending(out,p,lambda i,raw:self.report(False))
            self.assertEqual(pending['pending_report']['physical']['historical']['historical_gate'],'FAIL')
            self.assertFalse(pending['accepted'])
            self.assertFalse((out/'00.end').exists())
            def invalid(i,raw):raise ValueError('synthetic measurement invalid')
            rejected=r.review_pending(out,p,invalid,retain_stop=True)
            self.assertIsNone(rejected['pending_report'])
            self.assertIn('synthetic measurement invalid',rejected['pending_error'])
            self.assertFalse((out/'00.end').exists())
            with self.assertRaises(ValueError):r.read_prefix(out,p,lambda i,raw:self.report(),complete=True)

    def test_dispatch_error_charges_begin(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan()
            def fail(*args):raise RuntimeError('synthetic dispatch failure')
            with self.assertRaises(RuntimeError):r.execute_prefix(out,p,fail,lambda i,raw:self.report())
            result=r.read_prefix(out,p,lambda i,raw:self.report(),complete=False)
            self.assertEqual(result['counts']['reserved_integrations'],10)
            self.assertEqual(result['counts']['reserved_forwards'],11)
            self.assertIsNone(result['pending_packet'])
            (out/'02.leaf').write_bytes(b'out of order')
            with self.assertRaises(ValueError):r.read_prefix(out,p,lambda i,raw:self.report(),complete=False)

    def test_corrupted_completed_packet_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);p=self.plan()
            r.execute_prefix(out,p,lambda lane,tick:b'packet',lambda i,raw:self.report())
            (out/'00.leaf').write_bytes(b'tamper')
            with self.assertRaises(ValueError):r.read_prefix(out,p,lambda i,raw:self.report(),complete=True)


    def test_reuse_exact_role_projection_and_hold(self):
        raw=Path(r.old.__file__).read_bytes()
        projected=r.project_roles(raw)
        self.assertEqual(set(projected),{'controls','worker','supervisor','stop_prefix'})
        self.assertIn('bind_kernel(api,Path.cwd())',projected['controls'])
        self.assertIn('active_plan(),step,checked',projected['controls'])
        self.assertIn('warning_scope(slot)',projected['worker'])
        self.assertIn('t._run_monitored_child',projected['supervisor'])
        self.assertIn('storage_preflight(root)',projected['supervisor'])
        self.assertIn('seed=seed_preflight(root,c,grant)',projected['supervisor'])
        self.assertIn("_save(slot/'seed.json',seed)",projected['supervisor'])
        self.assertIn("slot/'seed.json'",projected['worker'])
        self.assertIn("read_stop_prefix(slot/'controls',grant['plan'])",projected['supervisor'])
        self.assertIn("def read_stop_prefix(out,p):",projected['stop_prefix'])
        self.assertIn("_event(p,ledger,i,'begin')",projected['stop_prefix'])
        with self.assertRaises(ValueError):r.project_roles(raw+b' ')
        scope=r._private_roles()
        self.assertIs(scope['require_grant'],r.require_grant)
        self.assertIs(scope['execute_prefix'],r.execute_prefix)
        self.assertIs(scope['SLOT'],r.SLOT)
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(r.Path,'cwd',return_value=Path(tmp)), \
                 patch.object(r,'_private_roles',side_effect=AssertionError('unauthorized dispatch')) as dispatch:
                for role in (r.worker,r.supervise):
                    with self.assertRaisesRegex(RuntimeError,'distinct static seal and Owner grant required'):
                        role()
                dispatch.assert_not_called()

    def test_runtime_boundary_receipt_rejects_substitution(self):
        with self.assertRaises(ValueError):r.boundary_receipt(b'PASS')
        with self.assertRaises(ValueError):r.boundary_receipt(b'x'*r.BOUNDARY_BYTES)


    def test_existing_seed_bridge_binds_exact_historical_plan(self):
        from unittest.mock import patch,MagicMock
        from . import lf1_r3_archive as arc,lf1_r4_r2_stop_forensics as stopped
        from .lf1_r4_euler_attribution import PLAN_SHA
        from .lf1_seed_scope import classify_scope
        name='research/locomotion_foundation/lf1_r4_historical_plan.json'
        raw=(Path(__file__).resolve().parents[2]/name).read_bytes()
        self.assertEqual((len(raw),r.b.sha(raw)),(1659,PLAN_SHA))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/name;p.parent.mkdir(parents=True);p.write_bytes(raw)
            fake=MagicMock()
            fake.__enter__.return_value.seed_metadata.return_value={}
            with patch.object(arc,'R2Archive',return_value=fake),patch.object(r.r,'prior_retention'), \
                 patch.object(r.old,'prior_stop_metadata',return_value={}),patch.object(stopped,'PINS',{}):
                extra=r.prior_seed_metadata(root)
                self.assertEqual(extra,{name:raw})
                with patch('research.locomotion_foundation.native_qualification.seed_scope_paths',return_value=[name]):
                    historical,report=classify_scope(root,{},extra=extra)
                    self.assertEqual(historical,[])
                    self.assertEqual(report['unknown'],[])
                    self.assertEqual(report['missing_current_metadata'],[])
                    historical,report=classify_scope(root,{},extra={})
                    self.assertEqual(report['unknown'],[name])
                fake.reset_mock()
                with self.assertRaises(FileNotFoundError):r.prior_seed_metadata(root,r2_unavailable=True)
                fake.__enter__.assert_not_called()
                slot=root/arc.SLOT;slot.mkdir(parents=True)
                with self.assertRaisesRegex(ValueError,'original pinned SHA256SUMS sidecar required'):
                    r.prior_seed_metadata(root,r2_unavailable=True)
                # Synthetic exact original manifest; missing leaf bytes never
                # become replay evidence. Surviving metadata remains pinned.
                import hashlib,json
                digest=lambda value:hashlib.sha256(value).hexdigest()
                log=b'outer log'
                receipt=r.b.canon(dict(status='STOP',retry_allowed=False,
                    actual_completion_verified=False,production_admission=False,
                    optimizer_updates=0,outer_log=dict(bytes=len(log),sha256=digest(log))))
                outer={'supervisor.log':b'log','outer.log':log,'outer.receipt.json':receipt}
                outer_dir=root/arc.OUT;outer_dir.mkdir(parents=True)
                for n,v in outer.items():(outer_dir/n).write_bytes(v)
                pins={'outer/'+n:digest(v) for n,v in outer.items()}
                pins.update({n:digest(b'unavailable') for n in arc.LEAVES})
                pins.update({'slot/meta_%02d.json'%i:digest(b'{}') for i in range(11)})
                pins.update({'slot/log_%02d.txt'%i:digest(b'log') for i in range(6)})
                sidecar=root/(arc.OUT+'.SHA256SUMS')
                sums=''.join(pins[n]+'  '+n+'\n' for n in sorted(pins)).encode()
                sidecar.write_bytes(sums)
                m=slot/'meta_00.json';m.write_bytes(b'{}')
                marks={}
                for i in range(2):
                    n='marker%d.json'%i;v=b'{}';(root/n).write_bytes(v)
                    marks[n]=hashlib.sha1(b'blob 2\0'+v).hexdigest()
                with patch.object(arc,'MANIFEST_SHA',digest(sums)),patch.object(arc,'MARKERS',marks), \
                     patch.object(r,'R2_UNAVAILABLE_OUTER',{n:(len(v),digest(v)) for n,v in outer.items()}):
                    out=r.prior_seed_metadata(root,r2_unavailable=True)
                    self.assertEqual(out[arc.SLOT+'/meta_00.json'],b'{}')
                    self.assertNotIn(arc.SLOT+'/meta_01.json',out)
                    m.write_bytes(b'[]')
                    with self.assertRaisesRegex(ValueError,'R2 retained metadata digest'):
                        r.prior_seed_metadata(root,r2_unavailable=True)
                    m.write_bytes(b'{}')
                    alien=slot/'unknown.json';alien.write_bytes(b'{}')
                    with self.assertRaisesRegex(ValueError,'R2 retained member inventory drift'):
                        r.prior_seed_metadata(root,r2_unavailable=True)
                    alien.unlink()
                    sidecar.write_bytes(sums+b'\n')
                    with self.assertRaisesRegex(ValueError,'R2 original manifest digest'):
                        r.prior_seed_metadata(root,r2_unavailable=True)
                p.write_bytes(raw[:-1]+b' ')
                with self.assertRaises(ValueError):r.prior_seed_metadata(root)
                p.unlink()
                with self.assertRaises(FileNotFoundError):r.prior_seed_metadata(root)

    def test_integrated_seed_callback_preserves_fresh_array_bootstrap(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from . import lf1_r4_cpu as cpu,lf1_seed_scope as seeds,source_inventory as inv
        root=Path(r.__file__).resolve().parents[2]
        fresh=SimpleNamespace(modules={})
        extra={'exact':'metadata'}
        receipt={'seed':'verified'}
        def bind(function,*,verify_seeds):
            def runner(path):
                self.assertIs(verify_seeds(path,{}),receipt)
                raise RuntimeError('synthetic suite boundary')
            return runner
        with patch.object(r,'sys',fresh),patch.object(r,'boundary_receipt',return_value={}), \
             patch.object(r,'host_admission',return_value={}),patch.object(inv,'inventory',return_value={'reasons':[]}), \
             patch.object(r,'project_roles',return_value={}),patch.object(r,'prior_seed_metadata',return_value=extra), \
             patch.object(seeds,'verify_lf1_seeds',return_value=receipt) as verify, \
             patch.object(seeds,'_r15_function',side_effect=bind), \
             patch.object(cpu,'bootstrap_cpu',side_effect=AssertionError('premature JAX bootstrap')) as boot:
            with self.assertRaisesRegex(RuntimeError,'synthetic suite boundary'):
                r.full_static(root,b'',b'')
            verify.assert_called_once_with(root,{},extra=extra)
            for name in ('jax','jaxlib','jax.numpy','mujoco','brax','optax','flax'):
                with self.subTest(module=name):
                    fresh.modules={name:object()}
                    with self.assertRaisesRegex(ValueError,'R3 integrated pre-test native import'):
                        r.full_static(root,b'',b'')
            boot.assert_not_called()

    def test_distinct_authority_payload_and_frozen_disk_policy(self):
        from unittest.mock import patch
        p=self.plan()
        static=dict(source=p['source'],tree=p['tree'],tests=1,log_bytes=1,
                    log_sha256='d'*64,seed_receipt_sha256='e'*64,
                    archived_behavior_rows=262656,runtime_authorized=False)
        capture=r.STATIC_PREFIX+p['source'][:12]+'_Abcd1234.txt'
        seal=r.seal_body(p,capture,static)
        grant=r.grant_body('c'*40,seal)
        self.assertFalse(seal['runtime_authorized'])
        self.assertEqual(grant['plan_sha256'],r.require_held_plan(p))
        self.assertEqual((grant['controls'],grant['integrations'],grant['forwards']),(49,490,539))
        self.assertEqual((grant['resets'],grant['actor_calls'],grant['optimizer_updates']),(0,0,0))
        self.assertFalse(grant['retry_allowed'])
        self.assertFalse(grant['production_authorized'])
        # Reproduce the actual lab STOP: historical seal/grant exist but
        # current HEAD^ is not the original seal commit. Read-only fixture.
        from . import native_qualification as nq,lf1_p1_transaction as trans
        root=Path(r.__file__).resolve().parents[2]
        stale_head='f'*40;stale_parent='1'*40
        raw={r.SEAL:r.b.canon(seal),r.GRANT:r.b.canon(grant)}
        def git(path,*args):
            self.assertEqual(path,root)
            outputs={
                ('symbolic-ref','--short','HEAD'):nq.BRANCH,
                ('status','--porcelain','--untracked-files=no'):'',
                ('rev-parse','--verify','HEAD'):stale_head,
                ('rev-parse','--verify','HEAD^'):stale_parent,
            }
            return outputs[args].encode()
        with patch.object(r.Path,'cwd',return_value=root), \
             patch.object(nq,'seed_source_path',side_effect=lambda path,name:name), \
             patch.object(trans,'_stop_log_bytes',side_effect=lambda name:raw[name]), \
             patch.object(nq,'git',side_effect=git), \
             patch.object(trans,'_gradient_cmdline',side_effect=AssertionError('stale authority dispatch')) as cmd, \
             patch.object(r,'_private_roles',side_effect=AssertionError('stale authority role')) as dispatch:
            for role in (r.require_grant,r.worker,r.supervise):
                with self.assertRaisesRegex(ValueError,'R3 canonical Owner authority'):
                    role()
            cmd.assert_not_called()
            dispatch.assert_not_called()
        for bad in ('../'+capture,capture+'.bak',capture.replace('Abcd1234','a')):
            with self.assertRaises(ValueError):r.seal_body(p,bad,static)
        with self.assertRaises(ValueError):r.seal_body(p,capture,dict(static,runtime_authorized=True))
        with self.assertRaises(ValueError):r.grant_body('c'*40,dict(seal,runtime_authorized=True))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'m463_runs').mkdir()
            with patch('shutil.disk_usage',side_effect=AssertionError('unapproved disk gate')):
                receipt=r.storage_preflight(root)
            self.assertIsNone(receipt['free_reserve_bytes'])
            self.assertIsNone(receipt['attempt_bytes'])
            self.assertFalse(receipt['resource_admission_complete'])

    def test_seed_preflight_binds_only_exact_authority_metadata(self):
        from unittest.mock import patch
        from . import native_qualification as nq,lf1_seed_scope as seeds
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);extra={'prior.json':b'prior'}
            raw={r.SEAL:b'seal',r.GRANT:b'grant'}
            for path,data in raw.items():
                q=root/path;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data)
            authority=dict(seal_sha256=r.b.sha(raw[r.SEAL]),grant_sha256=r.b.sha(raw[r.GRANT]),
                           seed_receipt_sha256=r.b.sha(r.b.canon({'disjoint':True})))
            with patch.object(r,'prior_seed_metadata',side_effect=lambda root:dict(extra)), \
                 patch.object(seeds,'verify_lf1_seeds',return_value={'disjoint':True}) as verify:
                self.assertEqual(r.seed_preflight(root,{},authority),{'disjoint':True})
                verify.assert_called_once_with(root,{},extra=dict(extra,**raw))
                (root/r.GRANT).write_bytes(b'tamper')
                with self.assertRaisesRegex(ValueError,'R3 authority seed metadata'):
                    r.seed_preflight(root,{},authority)

    def test_static_review_requires_exact_scope_and_archive(self):
        from unittest.mock import patch
        from . import native_qualification as nq,lf1_p1_transaction as trans
        p=self.plan();root=Path(r.__file__).resolve().parents[2]
        boundary=dict(bytes=r.BOUNDARY_BYTES,sha256=r.BOUNDARY_SHA,source=r.BOUNDARY_HEAD,
                      tree=r.BOUNDARY_TREE,tests=6,runtime_authorized=False)
        host=dict(plan=p,plan_sha256=r.require_held_plan(p),historical_controls=49,restored_lanes=[4,5,7],
                  interface={'sha256':r.INTERFACE_SHA},
                  retention=dict(r1_consumed=True,r2_consumed=True,original_r2_actual_completion=None),
                  actual_native_parity=False,runtime_authorized=False,
                  resource_admission_complete=False,seed_registry_admission_complete=False)
        seed=dict(disjoint=True,candidate_count=22,excluded_count=159,raw_source_count=3802,
                  verified_source_count=3802,missing_historical_sources=[],
                  excluded_sha256=nq.SEED_REVIEW_FLOOR_SHA,
                  missing_historical_policy='LF0_R3_EXACT_ABSENCE_ONLY_35',
                  complete_registry_approved=False,runtime_authorized=False)
        score=dict(violations=0,nonfinite=0,first_failures=[],max_error=0.)
        archive={k:dict(rows=n,pass_=True,invalid_flat_ids=[],action_domain=True,action_max_error=0.,
                        independent=score,matched=score,stacked=score) for k,n in [('N4',512),('N5',262144)]}
        for row in archive.values():row['pass']=row.pop('pass_')
        roles={'controls':'exact'}
        def mark(tag,x):return tag+' '+r.b.canon(x).decode()
        lines=['SOURCE_HEAD='+p['source']+' SOURCE_TREE='+p['tree'],'R3_INTEGRATED_EXPECTED 1',
            mark('R3_FINAL_HELD_HOST',host),mark('R3_ACCEPTED_BOUNDARY',boundary),
            mark('R3_REUSED_ROLE_PROJECTIONS',{'controls':r.b.sha(b'exact')}),
            mark('LF0_HISTORICAL_SEED_RECEIPT',seed),mark('LF0_R15_ARCHIVED_CPU_REPLAY',archive),
            mark('LF0_STATIC_ADMISSION_PASS',dict(source_head=p['source'],source_tree=p['tree'],
                 contract_sha256=r.old.CONTRACT_SHA,focused_count=1)),
            'Ran 1 test in 0.1s','OK','R3_FULL_STATIC_CPU_BACKEND_PASS','R3_FULL_STATIC_HELD_ONLY',
            'STATUS=COMPLETE_HELD_R3_INTEGRATED_STATIC_ONLY',
            'ZERO_NEW_NATIVE=1 ZERO_NEW_RESET=1 ZERO_ACTOR_CALL=1 ZERO_FIT=1 ZERO_PPO_SGD=1',
            'BODY_RC=0 TEE_RC=0']
        log=('\n'.join(lines)+'\n').encode()
        with patch.object(trans,'gradient_test_inventory',return_value=1),patch.object(r,'project_roles',return_value=roles):
            self.assertEqual(r.static_review(root,log,p)['seed_receipt_sha256'],r.b.sha(r.b.canon(seed)))
            for bad in (log.replace(b'BODY_RC=0',b'BODY_RC=1'),
                        log.replace(b'"verified_source_count":3802',b'"verified_source_count":3801'),
                        log.replace(b'"rows":262144',b'"rows":262143'),
                        log.replace(b'"runtime_authorized":false',b'"runtime_authorized":true',1)):
                with self.assertRaises(ValueError):r.static_review(root,bad,p)

    def test_stop_reader_binds_monitor_and_quiescence_before_measurement(self):
        from unittest.mock import patch
        p=self.plan();seed=b'{}'
        authority=dict(plan=p,seed_receipt_sha256=r.b.sha(seed))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);slot=root/'m463_runs'/r.SLOT
            mon=slot/'monitor';mon.mkdir(parents=True)
            (slot/'seed.json').write_bytes(seed)
            r._save(slot/'claim.json',dict(proposal=p,grant=authority,pid=123))
            r._save(mon/'dispatch.json',dict(schema='LF1_HELD_CHILD_1',supervisor_pid=123,
                    argv_sha256=r.b.sha(r.b.canon(r._argv('worker'))),runtime_authorized=False))
            raw=b'worker STOP';(mon/'worker.log').write_bytes(raw)
            child=dict(schema='LF1_HELD_CHILD_RESULT_2',status='STOP',worker_rc=1,error='synthetic',
                       samples=0,artifacts={'worker.log':dict(bytes=len(raw),sha256=r.b.sha(raw))},
                       group_quiescent=False,cleanup_error='unproven',committed=False,runtime_authorized=False)
            r._save(mon/'child_result.json',child)
            r._save(slot/'stop.json',dict(child=child,diagnostic=None,prefix=None,prefix_error=None,
                                         actual_completion=None,retry_allowed=False))
            with patch.dict(r.os.environ,{'JAX_PLATFORMS':'cpu','CUDA_VISIBLE_DEVICES':''}), \
                 patch.object(r,'local_admission',return_value=authority), \
                 patch.object(r.b,'prepare_inputs',side_effect=AssertionError('nonquiescent measurement')):
                result=r.review_stop(root,p)
                self.assertIsNone(result['measurement'])
                self.assertIsNone(result['actual_completion'])
                self.assertFalse(result['retry_allowed'])
                (mon/'worker.log').write_bytes(b'tamper')
                with self.assertRaisesRegex(ValueError,'R3 STOP monitor digest'):
                    r.review_stop(root,p)
