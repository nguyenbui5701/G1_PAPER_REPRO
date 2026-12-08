"""R4Q one-use supervisor. No authority without an exact root-only Owner marker."""
import ast,hashlib,json,os,re,signal,subprocess,sys,time,selectors,shutil
from pathlib import Path
from types import SimpleNamespace

MODULE='research.active_recovery.scphc_r4q_dispatch'
LAUNCHER='m463_iarl_v1_scphc_r4q_launcher.sh'
ROLE='IARL_V1_SCPHC_R4Q_CHILD_ROLE'
BOOT='IARL_V1_SCPHC_R4Q_BOOTSTRAP_SHA256'
OUT='m463_runs/m470_h4_iarl_v1_scphc_r4q'
MARKER='H4IARL_V1_SCPHC_R4Q_GO'
PREVIOUS='m463_runs/m470_h4_iarl_v1_scphc_r4b6'
PREVIOUS_DECISION='5abb8771a79cb09d7dbbb1cfffb75e730756f70cb25d8a01ca656113e7400491'
PREVIOUS_MANIFEST='241197cb2dc1dd14edbf7a21bb713f5857931b4d11e083c55ebc9abd51ce83e5'
PREVIOUS_LOG='d2965ae3f1328b69cb36f71bb30a539b11990f14a12218bccc25e48e9de511ef'
HELD_GENERATED='95d9eadf1c97e2b8d16badd8d8378cd9ae56e2a98d4ec1def8d0e3c5a8a324ab'
HELD_WORKER='3a39bc2bb4c744e34a82fef6f1a1db5fabe659c36a767b399285d46c8532f8af'
BOOT_PIN='afd9a7f1f1cc82040267b9099112b3fbb015e401ecc8677db1f03ccbfdf9d7c1'
AUTHORITY='OWNER_APPROVED_FROZEN_M37_NATIVE_QUALIFICATION_ONLY'
LOG_CAP=16*1024**2
WATCHDOG=10800


def req(ok,label):
    if not bool(ok):raise RuntimeError('R4Q_DISPATCH_'+label)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def git(root,*args):return subprocess.check_output(['git',*args],cwd=root,timeout=30)


def replace_once(source,old,new):
    req(source.count(old)==1 and new not in source,'SOURCE_ANCHOR '+old)
    result=source.replace(old,new,1);req(result.replace(new,old,1)==source,'SOURCE_REVERSE')
    compile(result,'<R4Q exact dispatch>','exec');return result


def live_generated(source):
    req(sha(source.encode())==HELD_GENERATED,'HELD_GENERATOR_PIN')
    return replace_once(source,"raise RuntimeError('SCPHC_R4_QUALIFICATION_EXECUTION_HELD')",
        'q4_runtime_gate(environment,h4x_audit_fn,m470_resume_state_path,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn)')


def live_worker(source):
    req(sha(source.encode())==HELD_WORKER,'HELD_WORKER_PIN')
    source=replace_once(source,"raise RuntimeError('R4Q_WORKER_EXECUTION_HELD')",'q4_entry_gate(root,out,auth)')
    source=replace_once(source,"==auth['generated_sha256'],'GENERATED_SHA'", "==q4_live_generated_sha256,'GENERATED_SHA'")
    return replace_once(source,'    modspec.loader.exec_module(mod)\n','    modspec.loader.exec_module(mod)\n    mod.q4_runtime_gate=q4_runtime_gate\n')


def verify_entry_abi(worker,generated):
    """Validate the actual projected entrypoints before native reservation use."""
    def function(source,name):
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name]
        req(len(nodes)==1,'ENTRY_FUNCTION '+name);return nodes[0]
    w=function(worker,'q4_worker');g=function(generated,'train')
    req([a.arg for a in w.args.posonlyargs+w.args.args]==['a','auth','root','out'] and not w.args.kwonlyargs and w.args.vararg is w.args.kwarg is None,'WORKER_ABI')
    names={a.arg for a in g.args.posonlyargs+g.args.args+g.args.kwonlyargs}
    expected=('environment','h4x_audit_fn','m470_resume_state_path','r4_collect_fn','r4_prepare_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn')
    req(set(expected)<=names,'GENERATED_ABI')
    for fn,gate,args in ((w,'q4_entry_gate',('root','out','auth')),(g,'q4_runtime_gate',expected)):
        calls=[n.value for n in fn.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id==gate]
        req(len(calls)==1 and not calls[0].keywords and tuple(ast.unparse(a) for a in calls[0].args)==args,'ENTRY_GATE '+gate)


def verify_final_artifacts(out,admission,receipt,decision):
    """Bind the independent reader's decision to exact durable artifact bytes."""
    def pinned(name,cap):
        p=out/name;req(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=cap,'ARTIFACT_FILE '+name)
        return p.read_bytes()
    generated=pinned('m463_brax_ppo_instrumented.py',LOG_CAP)
    req(sha(generated)==admission['generated_sha256'],'FINAL_GENERATED_SHA')
    req(receipt.get('name')=='q4_report.json','FINAL_REPORT_NAME')
    report=pinned('q4_report.json',LOG_CAP);digest=sha(report)
    req(type(receipt.get('bytes')) is int and len(report)==receipt['bytes'] and digest==receipt.get('sha256')==decision.get('report_sha256'),'FINAL_REPORT_SHA')
    return dict(generated_sha256=sha(generated),report_sha256=digest)


def predecessor(root):
    """Verify accepted B6 completion; never close or reuse its consumed marker."""
    from . import scphc_r4_qualification as q
    p=root/PREVIOUS;req(p.is_dir() and not p.is_symlink(),'PREDECESSOR_PATH')
    prior=git(root,'show','HEAD^^:G1_RESEARCH_RULES.md')
    rows=re.findall(rb'(?m)^H4IARL_V1_SCPHC_R4B6_GO: (.*)$',prior);req(len(rows)==1,'PREDECESSOR_MARKER')
    old=json.loads(rows[0]);attempt=q.read_record(p,'attempt.json');terminal=q.read_record(p,'supervisor.terminal.json')
    req(attempt['authorization']==old and terminal['status']=='COMPLETE_PENDING_SA_REVIEW' and terminal['decision_sha256']==PREVIOUS_DECISION,'PREDECESSOR_TERMINAL')
    for name,pin in (('decision.json',PREVIOUS_DECISION),('manifest.json',PREVIOUS_MANIFEST)):
        f=p/name;req(f.is_file() and not f.is_symlink() and 0<f.stat().st_size<=LOG_CAP and sha(f.read_bytes())==pin,'PREDECESSOR_'+name)
    receipt_path=Path(str(p)+'_outer.receipt.json');receipt=q.read_record(receipt_path.parent,receipt_path.name)
    log=Path(str(p)+'_outer.log');req(log.is_file() and not log.is_symlink() and 0<log.stat().st_size<=LOG_CAP and sha(log.read_bytes())==PREVIOUS_LOG,'PREDECESSOR_LOG')
    req(receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0 and receipt['outer_log_sha256']==PREVIOUS_LOG and receipt['stored_log_bytes']==log.stat().st_size,'PREDECESSOR_RECEIPT')
    return dict(decision=PREVIOUS_DECISION,manifest=PREVIOUS_MANIFEST,log=PREVIOUS_LOG)


def authorize(root):
    from . import scphc_r4_qualification as q
    raw=(root/'G1_RESEARCH_RULES.md').read_bytes();lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw);prefix=(MARKER+': ').encode()
    req(len(lines)==1 and lines[0].startswith(prefix),'HELD')
    auth=json.loads(lines[0][len(prefix):]);req(auth.get('authority')==AUTHORITY,'OWNER_AUTHORITY')
    req(auth.get('predecessor')==dict(decision=PREVIOUS_DECISION,manifest=PREVIOUS_MANIFEST,log=PREVIOUS_LOG),'PREDECESSOR_PIN')
    req(auth.get('generated_sha256')==HELD_GENERATED and auth.get('runtime_worker_sha256')==HELD_WORKER and auth.get('bootstrap_sha256')==BOOT_PIN,'ADMITTED_PINS')
    req(auth.get('launcher_sha256')==sha((root/LAUNCHER).read_bytes()),'LAUNCHER_PIN')
    req(auth.get('prior_root_sha256')=='0b2b3cce8a22a7ec7de373b218f8381d9076ead0b7b7662db8e362f15b9e6024','ROOT_PIN')
    q.verify_root_authority(root,auth)
    return auth


def args_for(root):
    return SimpleNamespace(checkpoint=root/'m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack',
        restore_report=root/'m462_runs/typed_restore_20261120_162901.json',
        reward_report=root/'m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json')


def admitted_sources(root,auth):
    from . import scphc_r4_qualification as q
    from importlib.machinery import PathFinder
    import m463_push_ppo_train as t
    req(t.ssrpc_static_no_native() and authorize(root)==auth,'PREIMPORT')
    q.qualification_validate_inputs(root,auth);t.ptr_clear_bootstrap(args_for(root))
    prior=predecessor(root);manifest=q.held_admission(root,sys.path)
    req(manifest['qualification_sha256']==HELD_GENERATED and manifest['runtime_worker_sha256']==HELD_WORKER and manifest['contract']==q.contract(),'EXACT_ADMISSION')
    pg=PathFinder.find_spec('mujoco_playground',sys.path);br=PathFinder.find_spec('brax',sys.path)
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_text()
    raw=(Path(br.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    ns,held=q.held_runtime_namespace(root,js);gen,pin=q.generated_qualification_held_source(raw)
    worker=live_worker(held);generated=live_generated(gen)
    verify_entry_abi(worker,generated)
    req(t.ssrpc_static_no_native(),'ADMISSION_POSTIMPORT')
    return ns,worker,generated,pin,prior


def producer(root,auth):
    from . import scphc_r4_qualification as q,scphc_r4_variant as v
    from functools import partial
    out=root/OUT;q.qualification_reservation(root,out,auth,require_worker=False)
    ns,worker,generated,pin,_=admitted_sources(root,auth);ctx=ns['r4_constructor_context']
    def entry(r,o,a):
        req(r==root and o==out and a==auth and authorize(root)==auth,'ENTRY')
        q.qualification_reservation(root,out,auth,require_worker=False)
    def gate():
        req(authorize(root)==auth,'LIVE_AUTH');q.qualification_reservation(root,out,auth,require_worker=True)
    def generated_guard(environment,audit,resume,*callbacks):
        gate();ctx._check();req(environment is ctx.environment and ctx.callbacks is not None,'GENERATED_ENV')
        expected=('r4_collect_fn','r4_prepare_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn')
        req(audit is ctx.callbacks['h4x_audit_fn'] and len(callbacks)==len(expected) and all(x is ctx.callbacks[k] for x,k in zip(callbacks,expected)),'GENERATED_CALLBACK')
        req(Path(resume)==root/ns['PTR_CLEAR_LAT_PARENT']/ns['PTR_CLEAR_FULL'],'GENERATED_PARENT')
    def generator(raw):
        held,actual=q.generated_qualification_held_source(raw);req(actual==pin and live_generated(held)==generated,'GENERATOR_CHANGED')
        return generated,pin
    ctx.authorize=authorize;ctx.type_factory=partial(v.held_approved_native_type,root,qualification=True,qualification_gate=gate)
    ns.update(ptr_clear_lat_authorization=authorize,r4_native_type_factory=ctx.type_factory,
        ptr_clear_lat_guarded_generated_source=generator,q4_entry_gate=entry,q4_runtime_gate=generated_guard,
        q4_live_generated_sha256=sha(generated.encode()))
    dispatch=dict(worker_sha256=sha(worker.encode()),generated_sha256=sha(generated.encode()),held_worker=HELD_WORKER,held_generated=HELD_GENERATED)
    req(q.read_record(out,'admission.json')==dispatch,'DISPATCH_ADMISSION')
    q.write_record(out,'dispatch.sources.json',dispatch)
    exec(compile(worker,'<R4Q live private worker>','exec'),ns)
    req(ns['q4_worker'].__globals__ is ns,'WORKER_NAMESPACE')
    return ns['q4_worker'](args_for(root),auth,root,out)


def partial_prefix(out):
    """Conservative attempted cap; only a contiguous hash-verified NPZ prefix."""
    from . import scphc_r4_qualification as q
    import numpy as np
    attempts=sorted(out.glob('q4_attempt_*.json'));receipts=sorted(out.glob('q4_unroll_*.receipt.json'))
    req(len(receipts)<=len(attempts)<=19,'PREFIX_CAP')
    for i,p in enumerate(attempts,1):
        a=q.read_record(out,p.name);req(p.name==f'q4_attempt_{i:02d}.json' and a['index']==i and a['physical_cap']==i*q.LANES*q.UNROLL,'PREFIX_ATTEMPT')
    rows=[];prev=None
    for i,p in enumerate(receipts,1):
        a=q.read_record(out,p.name);req(p.name==f'q4_unroll_{i:02d}.receipt.json' and a['previous_sha256']==prev and a['record_sha256']==q.record_digest(a),'PREFIX_RECEIPT');prev=a['record_sha256'];rows.append(a)
    count=sum(len(x['lane']) for x in q.replay_rows(np,out,rows))
    return dict(status='STOP_TRANSPORT_PREFIX_ONLY',attempts=len(attempts),attempted_transition_upper_bound=len(attempts)*q.LANES*q.UNROLL,accepted_unrolls=len(rows),anchor_rows=count,mastery=None)


def run_child(root,out,auth,role,deadline):
    """Single process group, bounded log, no retry; kill and reap on every error."""
    env=dict(os.environ,**{ROLE:role,BOOT:auth['bootstrap_sha256']})
    with (out/(role+'.log')).open('xb') as log:
        p=subprocess.Popen([sys.executable,'-B','-u','-m',MODULE,role],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        count=0;complete=False
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                while True:
                    req(time.monotonic()<deadline,'WATCHDOG')
                    if not sel.select(timeout=1):continue
                    data=os.read(p.stdout.fileno(),65536)
                    if not data:break
                    count+=len(data);req(count<=LOG_CAP,'LOG_CAP');log.write(data);log.flush()
            rc=p.wait(timeout=max(.001,deadline-time.monotonic()));req(rc==0,'CHILD_'+role+'_'+str(rc))
            complete=True;return p.pid
        finally:
            if not complete:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
            p.stdout.close();log.flush();os.fsync(log.fileno())


def supervisor(root,auth):
    from . import scphc_r4_qualification as q
    out=root/OUT;req(ROLE not in os.environ and BOOT not in os.environ and os.environ.get('R4Q_LAUNCHER_PID')==str(os.getppid()),'OUTER_ROLE')
    for suffix in ('_outer.log','_outer.receipt.json'):
        p=Path(str(out)+suffix);req(p.is_file() and not p.is_symlink() and (p.stat().st_size==0 if suffix.endswith('.json') else p.stat().st_size<=LOG_CAP),'OUTER_RESERVATION')
    req(out.parent.is_dir() and not out.parent.is_symlink() and shutil.disk_usage(out.parent).free>=2*1024**3+q.RAW_CAP+3*LOG_CAP,'DISK')
    out.mkdir(mode=0o700);head=git(root,'rev-parse','HEAD').decode().strip()
    q.write_record(out,'attempt.json',dict(authorization=auth,authorization_head=head,parent_pid=os.getpid()))
    deadline=time.monotonic()+WATCHDOG
    def stop(signum,frame):raise RuntimeError('R4Q_SUPERVISOR_SIGNAL '+str(signum))
    handlers={sig:signal.signal(sig,stop) for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT)}
    try:
        _,worker,generated,_,_=admitted_sources(root,auth)
        q.write_record(out,'admission.json',dict(worker_sha256=sha(worker.encode()),generated_sha256=sha(generated.encode()),held_worker=HELD_WORKER,held_generated=HELD_GENERATED))
        run_child(root,out,auth,'focused',deadline)
        pid=run_child(root,out,auth,'producer',deadline)
        req(q.read_record(out,'worker.started.json')==dict(authorization=auth,pid=pid),'PRODUCER_PID')
        req(q.read_record(out,'dispatch.sources.json')==q.read_record(out,'admission.json'),'DISPATCH_SOURCE_BIND')
        run_child(root,out,auth,'reader',deadline)
        decision=q.read_record(out,'reader.decision.json');req(decision['status']=='FROZEN_QUALIFICATION_EVIDENCE_REPLAYED' and decision['mastery'] is None and decision['production_authorized'] is False,'READER_DECISION')
        final=verify_final_artifacts(out,q.read_record(out,'admission.json'),q.read_record(out,'q4_report.receipt.json'),decision)
        req(authorize(root)==auth,'FINAL_AUTH')
        expected={'attempt.json','admission.json','dispatch.sources.json','worker.started.json','m463_brax_ppo_instrumented.py','focused.log','producer.log','reader.log','template_reset_before.json','restore_reset_before.json','q4_report.json','q4_report.receipt.json','reader.decision.json'}
        for i in range(1,20):expected.update((f'q4_attempt_{i:02d}.json',f'q4_unroll_{i:02d}.npz',f'q4_unroll_{i:02d}.receipt.json'))
        files=list(out.iterdir());req({p.name for p in files}==expected and all(p.is_file() and not p.is_symlink() for p in files) and sum(p.stat().st_size for p in files)+65536<=q.RAW_CAP,'FINAL_INVENTORY')
        q.write_record(out,'supervisor.terminal.json',dict(status='COMPLETE_PENDING_SA_REVIEW',authorization=auth,decision_sha256=sha((out/'reader.decision.json').read_bytes()),**final,production_authorized=False))
    except BaseException as exc:
        try:partial=partial_prefix(out)
        except Exception as e:partial=dict(status='STOP_PREFIX_UNVERIFIED',error=repr(e)[:1024])
        q.write_record(out,'supervisor.failed.json',dict(status='STOP',error=repr(exc)[:2048],partial=partial,production_authorized=False));raise
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


def main(argv):
    from . import scphc_r4_qualification as q
    import m463_push_ppo_train as t
    root=Path(__file__).resolve().parents[2];req(len(argv)==1 and argv[0] in ('supervisor','focused','producer','reader'),'CLI');role=argv[0];auth=authorize(root);out=root/OUT
    req(t.ssrpc_static_no_native() and t.ssrpc_bootstrap_identity(root)==BOOT_PIN,'BOOTSTRAP')
    if role=='supervisor':return supervisor(root,auth)
    req(os.environ.get(ROLE)==role and os.environ.get(BOOT)==BOOT_PIN,'CHILD_ROLE')
    req(q.read_record(out,'attempt.json')==dict(authorization=auth,authorization_head=git(root,'rev-parse','HEAD').decode().strip(),parent_pid=os.getppid()),'CHILD_RESERVATION')
    # Ubuntu parent-death guard complements the supervisor process-group watchdog.
    import ctypes
    parent=os.getppid();req(ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent,'PARENT_DEATH_GUARD')
    if role=='focused':
        import unittest
        from . import test_scphc_r4q_dispatch as tests,test_scphc_r4_qualification as qt
        suite=unittest.defaultTestLoader.loadTestsFromModule(tests)
        suite.addTest(qt.TestQualification('test_b8_is_not_mastery'));suite.addTest(qt.TestQualification('test_b8_native_unsafe'))
        req(suite.countTestCases()==7,'FOCUSED_INVENTORY')
        result=unittest.TextTestRunner(verbosity=2).run(suite);req(result.wasSuccessful() and result.testsRun==7 and not result.skipped and not result.expectedFailures and not result.unexpectedSuccesses,'FOCUSED')
    elif role=='producer':producer(root,auth)
    else:
        decision=q.read_qualified_attempt(root,out,auth);req(t.ssrpc_static_no_native(),'READER_NATIVE_IMPORT')
        # Keep the full B8 result in the sealed report; compact terminal receipt.
        q.write_record(out,'reader.decision.json',dict(status=decision['status'],mastery=None,production_authorized=False,report_sha256=sha((out/'q4_report.json').read_bytes())))


if __name__=='__main__':
    from . import scphc_r4q_dispatch as canonical
    canonical.main(sys.argv[1:])
