"""SCPHC R3 candidate-only controlled DEV; distinct exact root GO required."""
import inspect, ast, json, re, os
from pathlib import Path
from research.active_recovery import acceptance as a
from research.active_recovery.binding import patch
from research.active_recovery.evaluate import digest

OUT=Path('m463_runs/m470_h4_iarl_v1_scphc_r3_dev')
TRAIN=Path('m463_runs/m470_h4_iarl_v1_scphc_r3')
MARKER='H4IARL_V1_SCPHC_R3_DEV_GO'
TRAIN_MARKER='H4IARL_V1_SCPHC_R3_GO'
ID='H4-IARL-V1-SCPHC-R3-DEV'
LABEL='IARL_V1_SCPHC_R3'
LAUNCHER='m463_iarl_v1_scphc_r3_dev_launcher.sh'
MODULE='m463_iarl_v1_scphc_r3_dev.py'
TRAIN_AUTH='ecd811208de4bd0649fd469b3fef62dcdf04e56f'
TRAIN_SOURCE='8d8e4a320f79bade5a5a6c3621190217f24b695c'
TRAIN_CONTRACT='926e3119423f7dbaae8b707008d298cfdcca4e9af0894469c2cf8cdcbdac3036'
HISTORICAL='8942acc3fcd1eaefb69206231a95dd7f1476bd68fb3cdcc0a6a36e5c23c27e52'
TRAIN_PROJECTION='feaca5d108be62cc6abc40f13206dc9541af9b7d33a0c19b6e0576e84d4b3158'
POLICY='m463_easy_repeat_support_longtrain_step_065536000.msgpack'
PINS={
    "attempt.json": "8a74d57a8f429fdd7a9862cc5611714ac26334f6c56df2c754848e7ca79a8764",
    "worker.log": "abb2afbd050a97e33b5440a9679b1941d88e2331bba54477d9870eff8d5f8b4b",
    "worker.started.json": "c9843fe8817cc410b054cdab0b826b47900fa16ee5ccb4ad3ac9a0ae6b07a52c",
    "m463_brax_ppo_instrumented.py": "f794039f089fd665ee875eeecb83bc461bc6ff30c77acd266a71acce65986d9f",
    "m463_easy_repeat_support_longtrain_step_065536000.msgpack": "4cbe4ab5405ad56dbcdf068ffece39f07fa77d8b9c98208751a655e4fc548f78",
    "dispatch.started.json": "46b62572527620e678323ab5da2d9aa6f556b73f8be188aa00142d29b2d6e60c",
    "m470_fullstate_step_065536000.msgpack": "ac67cdb8e33a2c9b19fd345623b1540bd601f1305c9f7b59621bc478f1a8a3b1",
    "m470_fullstate_step_065536000.json": "3d87d6ff8cfdc58be170badbde8a1277c01ab9d714ea2bdec3402244fec98bfb",
    "attempt_result.json": "a4351f12382962f2df75625bf0a7c57c408fc16845a4278d2954df324299e158",
    "report.json": "3084da53d362dc4cf9d466e6c3fd5c07350fcaf81ca9229e54e2bc2dbf820e58",
    "supervisor.terminal.json": "8c68cc304d36c6c090555aebbf3926b016f6e5d0ec6a7686bfd652c296329721"
}
OUTER='c789cba0d7d7ab21e38f65070c59c04be402c76e377a1348152655913faded50'
RECEIPT='d7677400baf4a655c9abf3e8f61e6cdae72079aad0dacfd4afb682cccc1c0e68'
M37=Path('m463_runs/m470_h4_m37_iarl_v1_r2_dev')
M37_PINS={
    'report.json':'f952d09bec7211ff8b75163d9bbfd72142ae5e90e3d70930d427e3e3722abde9',
    'decision.json':'3ccff22732f98ffd55649879b83829b0f828e18330e6717153fd903512e79bcc',
    'supervisor.terminal.json':'c197213fb7cbaa7d8a6ac285692032519d7aac0cbd8dd50f90325f504f0fbe59',
}

def source_identity(root):
    root=Path(root).resolve()
    changes=a.git(root,'diff','--name-only',TRAIN_AUTH,'HEAD').decode().splitlines()
    a.req(all(n in (MODULE,LAUNCHER,'G1_RESEARCH_RULES.md') or n.startswith('docs/research_rules/') for n in changes),'SCPHCDEV_SOURCE_SCOPE')
    pins=a.runtime_source_identity(root)
    names=[n for n in a.git(root,'ls-files','research/active_recovery').decode().splitlines() if n.endswith('.py')]
    for n in (*names,MODULE,LAUNCHER,'m463_gate3_cp_eval.py','m463_iarl_v1_scphc_r3_launcher.sh'):
        pins[n]=a.tracked_sha(root,n)
    return pins

def source_commitment(pins):
    return digest(pins)

def provenance(inputs):
    return digest(dict(source_sha256=source_commitment(inputs['sources']),
        training_pins=PINS,training_outer=OUTER,training_receipt=RECEIPT,m37_pins=M37_PINS,
        historical_provenance_sha256=HISTORICAL,promotion_authorized=False))

def authorize(root):
    root=Path(root).resolve();raw=(root/'G1_RESEARCH_RULES.md').read_bytes()
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw);prefix=(MARKER+': ').encode()
    a.req(len(lines)==1 and lines[0].startswith(prefix),'SCPHCDEV_HELD')
    auth=json.loads(lines[0][len(prefix):])
    fields={'id','output','source_head','source_sha256','launcher_sha256','provenance_sha256',
        'training_report_sha256','training_terminal_sha256','policy_sha256','training_auth_head',
        'training_closure_head','training_outer_log_sha256','training_outer_receipt_sha256'}
    a.req(set(auth)==fields and all(type(v) is str for v in auth.values())
        and auth['id']==ID and auth['output']==str(OUT) and auth['training_auth_head']==TRAIN_AUTH
        and auth['training_report_sha256']==PINS['report.json'] and auth['training_terminal_sha256']==PINS['supervisor.terminal.json']
        and auth['policy_sha256']==PINS[POLICY] and auth['training_outer_log_sha256']==OUTER and auth['training_outer_receipt_sha256']==RECEIPT
        and all(re.fullmatch('[0-9a-f]{40}',auth[k]) for k in ('source_head','training_auth_head','training_closure_head'))
        and all(re.fullmatch('[0-9a-f]{64}',auth[k]) for k in fields-{'id','output','source_head','training_auth_head','training_closure_head'}),'SCPHCDEV_AUTH_SCHEMA')
    before=a.git(root,'show','HEAD^:G1_RESEARCH_RULES.md')
    a.req(raw==before+prefix+a.canon(auth).encode()+b'\n'
        and a.git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/iarl-v1-recovery'
        and a.git(root,'rev-parse','HEAD^').decode().strip()==auth['source_head']
        and a.git(root,'diff','--name-only','HEAD^','HEAD').splitlines()==[b'G1_RESEARCH_RULES.md']
        and not a.git(root,'status','--porcelain','--untracked-files=no'),'SCPHCDEV_ROOT_CHILD')
    pins=source_identity(root)
    a.req(auth['source_sha256']==source_commitment(pins) and auth['launcher_sha256']==pins[LAUNCHER]
        and auth['provenance_sha256']==provenance(dict(sources=pins)),'SCPHCDEV_AUTH_SOURCE')
    return auth

def assert_live(root,auth):
    a.req(authorize(root)==auth,'SCPHCDEV_AUTH_CHANGED')

def check_training_closure(root,closure,ta):
    """Historical marker must be removed in a distinct exact root-only commit."""
    p='G1_RESEARCH_RULES.md'
    old=a.git(root,'show',TRAIN_SOURCE+':'+p)
    marked=a.git(root,'show',TRAIN_AUTH+':'+p)
    prefix=old+(b'' if old.endswith(b'\n') else b'\n')
    line=marked[len(prefix):]
    a.req(marked.startswith(prefix) and line.startswith((TRAIN_MARKER+': ').encode())
        and line.endswith(b'\n') and len(line.splitlines())==1
        and json.loads(line.split(b': ',1)[1])=={k:v for k,v in ta.items() if k not in ('generated_sha256','projection_sha256')},'SCPHCDEV_TRAIN_MARKER_BYTES')
    a.req(a.git(root,'rev-list','--parents','-n','1',TRAIN_AUTH).decode().split()==[TRAIN_AUTH,TRAIN_SOURCE]
        and a.git(root,'diff','--name-only',TRAIN_SOURCE,TRAIN_AUTH).splitlines()==[p.encode()],
        'SCPHCDEV_TRAIN_MARKER_CHILD')
    row=a.git(root,'rev-list','--parents','-n','1',closure).decode().split()
    a.req(len(row)==2 and row[0]==closure,'SCPHCDEV_CLOSURE_PARENT')
    parent=row[1]
    a.req(a.git(root,'show',parent+':'+p)==marked and a.git(root,'show',closure+':'+p)==old
        and a.git(root,'diff','--name-only',parent,closure).splitlines()==[p.encode()],
        'SCPHCDEV_ROOT_ONLY_CLOSURE')
    for start,stop in ((parent,TRAIN_AUTH),(a.git(root,'rev-parse','HEAD^').decode().strip(),closure)):
        current=start
        while current!=stop:
            row=a.git(root,'rev-list','--parents','-n','1',current).decode().split()
            a.req(len(row)==2 and row[0]==current,'SCPHCDEV_LINEAGE')
            changes=a.git(root,'diff','--name-only',row[1],current).decode().splitlines()
            a.req(all(n in (MODULE,LAUNCHER) or n.startswith('docs/research_rules/') for n in changes),'SCPHCDEV_HELD_SCOPE')
            current=row[1]

def historical_namespace(root,ta):
    """Historical R3 reader only; production marker and native trainer stay closed."""
    from research.active_recovery import scphc_r3_binding as b, scphc_r3_production as p
    import m463_push_ppo_train as t
    a.req(t.ssrpc_static_no_native(),'SCPHCDEV_READER_PREIMPORT')
    raw=p.marker_payload(root,TRAIN_SOURCE)
    expected=dict(raw,generated_sha256=PINS['m463_brax_ppo_instrumented.py'],projection_sha256=TRAIN_PROJECTION)
    a.req(ta==expected and raw['contract_sha256']==TRAIN_CONTRACT
        and raw['output']==str(TRAIN) and raw['arm']=='cand','SCPHCDEV_R3_CONTRACT')
    ns=b.held_worker_namespace(root,b.initial_levels())
    ns['ptr_head']=lambda _root: TRAIN_AUTH
    def held(*args,**kwargs):raise RuntimeError('SCPHCDEV_ZERO_SGD')
    for name in ('ptr_clear_lat_runtime_main','ptr_clear_lat_worker','ptr_clear_lat_authorization',
        'ptr_clear_lat_validate_inputs','ptr_clear_lat_reservation','ptr_clear_lat_prepare_environment',
        'ptr_clear_lat_make_environment','ptr_clear_lat_bind_callbacks','ptr_clear_lat_guarded_generated_source'):
        ns[name]=held
    a.req(ns['PTR_CLEAR_LAT_OUT']==TRAIN and all(ns[n].__globals__ is ns for n in
        ('ptr_clear_lat_read_final','ptr_clear_lat_read_complete')),'SCPHCDEV_HISTORICAL_NAMESPACE')
    return ns

def historical_reader(root,ta):
    import m463_push_ppo_train as t
    from research.active_recovery import scphc_r3_production as p
    ns=historical_namespace(root,ta)
    actual=p.describe(root)
    a.req(actual['generated_sha256']==ta['generated_sha256']
        and actual['projection_sha256']==ta['projection_sha256'],'SCPHCDEV_R3_PROJECTION')
    r=ns['ptr_clear_lat_read_final'](root,PINS['report.json'],ta,require_terminal=True)
    x=r['scphc_r3']['summary']
    a.req(r['status']=='TECHNICAL_PASS' and len(r['clear_chunks'])==24 and len(r['clear_epochs'])==6
        and x['exposure']==dict(status='EXPOSURE_PASS',frozen_v1=64,legacy_hard=56,extended=108,
            actual_dose=164,promotion_authorized=False)
        and len(x['legacy_dose']['checks'])==164 and all(v is True for v in x['legacy_dose']['checks'].values())
        and r['artifacts'][POLICY]==PINS[POLICY] and t.ssrpc_static_no_native(),'SCPHCDEV_R3_READER')
    return r

def train_inputs(root,auth):
    import m463_gate3_cp_eval as e
    root=Path(root).resolve();e.h4m3_no_runtime_imports();out=root/TRAIN
    a.req(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(PINS),'SCPHCDEV_INVENTORY')
    pins={}
    for name,h in PINS.items():
        rel=TRAIN/name;e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    for suffix,h in (('_outer.log',OUTER),('_outer.receipt.json',RECEIPT)):
        rel=str(TRAIN)+suffix;e.ptr_red_dev_pin(root,rel,h);pins[rel]=h
    r=json.loads((out/'report.json').read_bytes());ta=r['authorization']
    check_training_closure(root,auth['training_closure_head'],ta)
    log=root/(str(TRAIN)+'_outer.log')
    a.req(json.loads((root/(str(TRAIN)+'_outer.receipt.json')).read_bytes())==
        dict(status='CAPTURE_COMPLETE',head=TRAIN_AUTH,outer_rc=0,tee_rc=0,stored_log_bytes=log.stat().st_size,
            outer_log_sha256=OUTER,promotion_authorized=False),'SCPHCDEV_OUTER')
    # No active production authorization or generated trainer import is used.
    historical_reader(root,ta)
    for name,h in M37_PINS.items():
        rel=M37/name;e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    m=json.loads((root/M37/'supervisor.terminal.json').read_bytes())
    d=json.loads((root/M37/'decision.json').read_bytes())
    a.req(m['status']=='COMPLETE' and m['producer_rc']==m['reader_rc']==0
        and all(m['files'][k]==M37_PINS[k] for k in ('report.json','decision.json'))
        and d['report_sha256']==M37_PINS['report.json'] and d['decision']['decision']=='NO_GO'
        and len(d['decision']['checks'])==14 and sum(d['decision']['checks'].values())==10,
        'SCPHCDEV_M37_REFERENCE')
    e.h4m3_no_runtime_imports()
    return pins

def policy_paths(root):
    import m463_gate3_cp_eval as e
    auth=authorize(root)
    return {LABEL:e.ptr_red_dev_pin(root,TRAIN/POLICY,auth['policy_sha256'])}

def decision(official,r12,m12,clear,fresh):
    import m463_gate3_cp_eval as e
    from research.active_recovery.train import uhp_matched_contract
    a.req(all(g['policy']==LABEL for g in fresh['groups']),'SCPHCDEV_LABEL')
    projected=dict(fresh,groups=[dict(g,policy='PTR_CLEAR_LAT') for g in fresh['groups']])
    d=e.ptr_clear_lat_dev_decision(official,r12,m12,clear,projected)
    contract=uhp_matched_contract()['evaluation_contract']
    a.req(len(d['checks'])==14 and set(d['checks'])==set(contract['frozen_gates']),'SCPHCDEV_GATE_COUNT')
    old=json.loads(e.ptr_red_dev_pin(a.ROOT,M37/'report.json',M37_PINS['report.json']).read_bytes())
    a.req(all(old[k]==fresh[k] for k in e.H4M12_PROTOCOL)
        and old['frame_columns']==fresh['frame_columns'] and old['status']=='RAW_COMPLETE'
        and len(old['groups'])==12 and all(g['policy']=='IARL_V1' for g in old['groups']),
        'SCPHCDEV_M37_PROTOCOL')
    pair=e.ptr_red_dev_pair_view(fresh,old['groups'],fresh['groups'])
    d.update(training_exposure='EXPOSURE_PASS',exposure_passed=392,exposure_total=392,
        exposure_breakdown=dict(v1=64,hard30=56,extended=108,actual_dose=164),owner_exception=False,
        descriptive_only=dict(reference='M37-R4 historical same-case; no fresh replication',
            M37=contract['historical_counts'],M37_failed=contract['historical_failed'],
            M37_report_sha256=M37_PINS['report.json'],matched_cases=pair),
        promotion_authorized=False,holdout_authorized=False,further_training_authorized=False)
    return d

def build(root):
    import m463_gate3_cp_eval as e
    e.h4m3_no_runtime_imports()
    source_identity(root)
    a.req(e.PTR_CLEAR_SPRE_DEV_HISTORICAL_PROVENANCE==HISTORICAL,'DEV_HISTORICAL_PIN')
    ns=dict(vars(e))
    ns.update(PTR_CLEAR_SPRE_DEV_OUT=OUT,PTR_CLEAR_SPRE_DEV_MARKER=MARKER,
        PTR_CLEAR_SPRE_DEV_SPEC=dict(e.PTR_CLEAR_SPRE_DEV_SPEC,id=ID,policies=(LABEL,)),
        ptr_clear_spre_dev_authorize=authorize,ptr_clear_spre_dev_assert_live=assert_live,
        ptr_clear_spre_dev_source_identity=source_identity,ptr_clear_spre_dev_provenance=provenance,
        ptr_clear_spre_dev_policy_paths=policy_paths,ptr_clear_spre_dev_decision=decision,
        iarl_train_inputs=train_inputs)
    old=inspect.getsource(e.ptr_clear_spre_dev_inputs)
    start=old.index("    p=root/t.PTR_CLEAR_SPRE_OUT/'report.json'")
    end=old.index('    clear=root/PTR_CLEAR_DEV_OUT')
    # Only replace the M36 training-admission block; CLEAR/R12/Official/M12 and
    # historical dependency/provenance checks remain exactly the original body.
    pairs={'ptr_clear_spre_dev_inputs':((old[start:end],'    pins=iarl_train_inputs(root,a)\n    git=lambda *v:subprocess.check_output([\'git\',*v],cwd=root,timeout=30)\n'),),
        'ptr_clear_spre_dev_child':(("import sys;import m463_gate3_cp_eval as e;e.ptr_clear_spre_dev_main(sys.argv[1:])",
           "import sys;from m463_iarl_v1_scphc_r3_dev import main;main(sys.argv[1:])"),),
        'ptr_clear_spre_dev_main':(("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
           "print('IARL_SCPHCDEV_'+role.upper()+'_COMPLETE',flush=True)"),
           ("b'SPRE_DEV_READER_COMPLETE'","b'IARL_SCPHCDEV_READER_COMPLETE'"))}
    # Rebind the original run() and only the M36 functions whose globals
    # include the experiment namespace. Existing physics/group functions are
    # called unchanged from the legacy module.
    names=('run','ptr_clear_spre_dev_inputs','ptr_clear_spre_dev_enter','ptr_clear_spre_dev_ledger',
        'ptr_clear_spre_dev_session','ptr_clear_spre_dev_worker','ptr_clear_spre_dev_read',
        'ptr_clear_spre_dev_child','ptr_clear_spre_dev_main')
    for name in names:
        raw=inspect.getsource(getattr(e,name))
        src=patch(raw,pairs.get(name,()))
        tree=ast.parse(src)
        a.req(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
            and tree.body[0].name==name,'DEV_PROJECTION_AST '+name)
        exec(compile(tree,'<IARL DEV '+name+'>','exec'),ns)
    a.req(all(ns[n].__globals__ is ns for n in names)
        and e.PTR_CLEAR_SPRE_DEV_OUT!=OUT,'DEV_ISOLATION')
    e.h4m3_no_runtime_imports()
    return ns

def focused_regression(root,ns,auth):
    """Exact local host-only delta tests, integrated before native reservation."""
    import copy, unittest
    import m463_gate3_cp_eval as e
    import m463_push_ppo_train as t
    r=json.loads((root/TRAIN/'report.json').read_bytes());ta=r['authorization']
    hn=historical_namespace(root,ta)
    class Delta(unittest.TestCase):
        def test_historical_identity(self):
            self.assertEqual(hn['PTR_CLEAR_LAT_OUT'],TRAIN)
            self.assertEqual(hn['ptr_head'](root),TRAIN_AUTH)
            self.assertEqual(hn['ptr_clear_lat_spec'](),r['spec'])
            self.assertEqual(hn['ptr_clear_lat_expected_counters'](24),
                dict(steps=65536000,adam=10000,normalizer=466616320))
        def test_historical_contract_rejects_old_or_wrong_policy(self):
            for field,value in (('id','H4-M37-IARL-V1-R2'),('output',str(M37)),
                    ('generated_sha256','0'*64),('projection_sha256','0'*64),('contract_sha256','0'*64),('arm','ctrl')):
                with self.subTest(field=field):
                    with self.assertRaisesRegex(RuntimeError,'SCPHCDEV_R3_CONTRACT'):
                        historical_namespace(root,dict(ta,**{field:value}))
        def test_all_training_entries_held(self):
            for name in ('ptr_clear_lat_runtime_main','ptr_clear_lat_worker','ptr_clear_lat_authorization',
                    'ptr_clear_lat_validate_inputs','ptr_clear_lat_reservation','ptr_clear_lat_prepare_environment',
                    'ptr_clear_lat_make_environment','ptr_clear_lat_bind_callbacks','ptr_clear_lat_guarded_generated_source'):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(RuntimeError,'SCPHCDEV_ZERO_SGD'):hn[name]()
        def test_historical_reader_rejects_wrong_status_and_counter(self):
            reader=hn['ptr_clear_lat_read_complete']
            with self.assertRaisesRegex(RuntimeError,'PTR_CLEAR_REPORT_STATUS'):
                reader(root/TRAIN,dict(r,status='STOP'),ta)
            bad=copy.deepcopy(r)
            next(v for v in bad['operational_rows'] if v['event']=='initial')['steps']+=1
            with self.assertRaisesRegex(RuntimeError,'PTR_CLEAR_READER_COUNTER'):
                reader(root/TRAIN,bad,ta)
        def test_r3_dose_summary_tamper(self):
            bad=copy.deepcopy(r)
            checks=bad['scphc_r3']['summary']['legacy_dose']['checks']
            checks[next(iter(checks))]=False
            with self.assertRaisesRegex(RuntimeError,'SCPHC_R3_FINAL_READER'):
                hn['ptr_clear_lat_read_complete'](root/TRAIN,bad,ta)
        def test_eval_namespace_and_child_routing(self):
            self.assertEqual(ns['PTR_CLEAR_SPRE_DEV_OUT'],OUT)
            self.assertEqual(ns['PTR_CLEAR_SPRE_DEV_MARKER'],MARKER)
            self.assertEqual(ns['PTR_CLEAR_SPRE_DEV_SPEC']['policies'],(LABEL,))
            self.assertEqual(policy_paths(root),{LABEL:root/TRAIN/POLICY})
            self.assertTrue(all(ns[n].__globals__ is ns for n in
                ('run','ptr_clear_spre_dev_worker','ptr_clear_spre_dev_read','ptr_clear_spre_dev_child','ptr_clear_spre_dev_main')))
            self.assertTrue(any(isinstance(v,str) and 'from '+MODULE[:-3]+' import main' in v
                for v in ns['ptr_clear_spre_dev_child'].__code__.co_consts))
            self.assertIn(b'IARL_SCPHCDEV_READER_COMPLETE',ns['ptr_clear_spre_dev_main'].__code__.co_consts)
            self.assertIsNot(ns['run'],e.run)
        def test_frozen_protocol_and_bootstrap(self):
            spec=ns['PTR_CLEAR_SPRE_DEV_SPEC']
            self.assertEqual((spec['max_groups'],spec['max_logical'],spec['max_physical'],
                spec['max_reset_lanes'],spec['optimizer_updates']),(12,60,44808,12,0))
            self.assertEqual(spec['seeds'],(7331,7357,7601,7613))
            self.assertEqual(spec['profiles'],('stand','forward_fast','turn_left'))
            self.assertEqual((spec['push_step'],spec['push_magnitude_mps'],
                spec['second_push_step'],spec['second_push_magnitude_mps'],spec['max_steps']),(300,.50,335,.35,1000))
            src=inspect.getsource(e.run)
            self.assertLess(src.index("print('M463_GATE3_NVCC',apply()"),src.index('    import jax\n'))
            self.assertTrue(t.ssrpc_static_no_native())
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Delta)
    a.req(suite.countTestCases()==7,'SCPHCDEV_DELTA_INVENTORY')
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
    a.req(result.wasSuccessful() and result.testsRun==7 and not result.skipped and
        not result.expectedFailures and t.ssrpc_static_no_native(),'SCPHCDEV_DELTA_TESTS')
    print('SCPHCDEV_FOCUSED_REGRESSION_PASS 7/7; ZERO NATIVE / ZERO SGD',flush=True)

def main(argv):
    root=a.ROOT
    auth=authorize(root)
    from research.active_recovery.runtime import role_conflicts
    role_conflicts()
    a.req(not any(k.endswith('_CHILD_ROLE') or k.endswith('_BOOTSTRAP_SHA256') for k in os.environ),'SCPHCDEV_ANY_ROLE_CONFLICT')
    a.req(not any(k in os.environ for k in ('IARL_V1_HARD30M_CHILD_ROLE','IARL_V1_HARD30M_BOOTSTRAP_SHA256',
        'IARL_UHP_CAND_CHILD_ROLE','IARL_UHP_CTRL_CHILD_ROLE','IARL_EXT_NQ1_CHILD_ROLE',
        'IARL_UHP_CAND_BOOTSTRAP_SHA256','IARL_UHP_CTRL_BOOTSTRAP_SHA256','IARL_EXT_NQ1_BOOTSTRAP_SHA256',
        'IARL_V1_R2_CHILD_ROLE','IARL_V1_R2_BOOTSTRAP_SHA256')),'SCPHCDEV_ROLE_CONFLICT')
    ns=build(root)
    # Admission before reservation: no native work if inputs mismatch.
    if argv==['supervisor']:
        ns['ptr_clear_spre_dev_inputs'](root)
        print('SCPHCDEV_R3_HISTORICAL_READER_PASS 392/392; ZERO NATIVE / ZERO SGD',flush=True)
        focused_regression(root,ns,auth)
    return ns['ptr_clear_spre_dev_main'](argv)
