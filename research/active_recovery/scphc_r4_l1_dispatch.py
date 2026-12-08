"""R4-L1 source-derived, one-use candidate PPO route. No root writes.
A distinct Owner marker must approve the bounded B8 exception and inherited
PPO evaluator budget. Importing this module never imports JAX or runs PPO.
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import selectors
from pathlib import Path
from types import SimpleNamespace
try:
    from . import scphc_r4_learning as l
except ImportError:  # pure local fixtures only; CLI uses canonical package
    import scphc_r4_learning as l

MODULE = 'research.active_recovery.scphc_r4_l1_dispatch'
LAUNCHER = 'm463_iarl_v1_scphc_r4_l1_launcher.sh'
ROOT_FILE = 'G1_RESEARCH_RULES.md'
PRIOR_BLOB = '1e9bc4e1988636b2a8f19e49aaae7576c5a201d2'
AUTHORITY = 'OWNER_APPROVED_BOUNDED_CANDIDATE_ONLY_LEARNING_BEFORE_B8'
BOOT = 'afd9a7f1f1cc82040267b9099112b3fbb015e401ecc8677db1f03ccbfdf9d7c1'
PARENT = 'e1d50ae82a1ace09ebc4c14767b51eae0adb7ff996e49050b23840d1fb54c7b7'
POLICY = '1a24ea02572b57e61f809bb035ca84f7e4e8f45714dc34708ade80c54df61c66'
PREVIOUS = 'm463_runs/m470_h4_iarl_v1_scphc_r4q_r3'
PREVIOUS_PINS = {'q4_report.json':'20ff9493c11c20f50431edb6cda89491bbde9a83b4577c829a908473b507b0e3',
                 'reader.decision.json':'9fa535d1fe80a2d1540e02cb30b01f72879d56104cc0bda007cf83fc68260c06'}
OUTER_PINS = {'_outer.log':'b4c8598c898452ae21d1538449cd61b03464913a5a552811d3b4748e49ca8d44',
              '_outer.receipt.json':'6e25cc1d3d65b99de23cab871f3b41ba31990abadaafd3be6f985f97fbccc354'}
CAP = dict(training=29884416, optimizer=4560, evaluation=12000, train_reset_lanes=65536, eval_reset_lanes=12)
LOG_CAP = 16*1024**2
OUTPUT_CAP = 512*1024**2
REPORT_CAP = 128*1024**2
WATCHDOG = 10800
_LIVE = None


def req(ok, why):
    if not bool(ok): raise ValueError('R4L1_RUNTIME_'+why)


def sha(raw): return hashlib.sha256(raw).hexdigest()
def git(root,*args): return subprocess.check_output(['git',*args],cwd=root,timeout=30)
def txt(root,*args): return git(root,*args).decode().strip()
def canonical(x): return l.canonical_bytes(x)


def runtime_contract():
    """Preserve the inherited PPO evaluator, not a new scientific evaluation."""
    q=l.controlled_contract().copy()
    q.pop('production_authorized'); q.pop('empirical_b8_exception_approved')
    q.update(evaluation=CAP['evaluation'],scientific_evaluation=0,
             total_physical_step_cap=CAP['training']+CAP['evaluation'],
             budget=dict(CAP),empirical_b8_exception_required=True,
             source_binding='EXACT_PINNED_SOURCE_DERIVED_V1',watchdog_seconds=WATCHDOG,
             output_cap_bytes=OUTPUT_CAP,log_cap_bytes=LOG_CAP,disk_reserve_bytes=2*1024**3)
    return q


def authorization_payload(head,tree,prior,launcher):
    req(all(type(v) is str and re.fullmatch('[0-9a-f]{40}',v) for v in (head,tree)),'SOURCE_HEAD')
    return dict(id=runtime_contract()['id'],arm='cand',output=l.L1_OUTPUT,source_head=head,source_tree=tree,
                source_binding='EXACT_PINNED_SOURCE_DERIVED_V1',prior_root_sha256=sha(prior),launcher_sha256=sha(launcher),
                contract_sha256=sha(canonical(runtime_contract())),bootstrap_sha256=BOOT,parent_sha256=PARENT,policy_sha256=POLICY,
                predecessor=dict(PREVIOUS_PINS),predecessor_outer=dict(OUTER_PINS),authority=AUTHORITY,
                empirical_b8_exception_approved=True,promotion_authorized=False)


def check_root_transition(prior,closed,opened,auth):
    req(auth['authority']==AUTHORITY and auth['empirical_b8_exception_approved'] is True,'OWNER_EXCEPTION')
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',prior)
    req(len(lines)==1 and lines[0].startswith((l.L1_PREDECESSOR+': ').encode()),'PRIOR_MARKER')
    line=lines[0]+b'\n';req(prior.count(line)==1 and sha(prior)==auth['prior_root_sha256'],'PRIOR_ROOT')
    req(closed==prior.replace(line,b'',1),'ROOT_CLOSURE')
    req(opened==closed+(l.L1_MARKER+': ').encode()+canonical(auth)+b'\n','ROOT_OPEN')


def authorize(root):
    root=Path(root).resolve();p=root/ROOT_FILE
    req(p.is_file() and not p.is_symlink(),'ROOT_PATH')
    raw=p.read_bytes();prefix=(l.L1_MARKER+': ').encode();lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    req(len(lines)==1 and lines[0].startswith(prefix),'AUTHORIZATION_HELD')
    auth=json.loads(lines[0][len(prefix):]);head=txt(root,'rev-parse','HEAD^^')
    req(txt(root,'branch','--show-current')=='experiment/iarl-v1-recovery' and not txt(root,'status','--porcelain','--untracked-files=no'),'BRANCH_CLEAN')
    req(txt(root,'rev-list','--parents','-n','1','HEAD').split()[1:]==[txt(root,'rev-parse','HEAD^')] and
        txt(root,'rev-list','--parents','-n','1','HEAD^').split()[1:]==[head],'ROOT_LINEAR')
    req(txt(root,'diff','--name-only','HEAD^^','HEAD^')==txt(root,'diff','--name-only','HEAD^','HEAD')==ROOT_FILE,'ROOT_ONLY')
    req(txt(root,'rev-parse',head+':'+ROOT_FILE)==PRIOR_BLOB,'PRIOR_BLOB')
    prior=git(root,'show',head+':'+ROOT_FILE);launcher=root/LAUNCHER
    req(launcher.is_file() and not launcher.is_symlink() and launcher.read_bytes()==git(root,'show',head+':'+LAUNCHER),'LAUNCHER_PIN')
    expected=authorization_payload(head,txt(root,'rev-parse',head+'^{tree}'),prior,launcher.read_bytes())
    req(auth==expected and canonical(auth)==lines[0][len(prefix):],'AUTH_EXACT')
    check_root_transition(prior,git(root,'show','HEAD^:'+ROOT_FILE),raw,auth)
    return auth


def file_sha(path,cap=OUTPUT_CAP):
    p=Path(path);req(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=cap,'FILE '+p.name)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def read_json(path,cap=65536):
    file_sha(path,cap)
    return json.loads(Path(path).read_bytes())


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def write_record(out,name,value):
    req(Path(name).name==name,'RECORD_NAME');raw=canonical(value)+b'\n'
    req(len(raw)<=65536 and sum(p.stat().st_size for p in out.iterdir() if p.is_file())+len(raw)<=OUTPUT_CAP,'RECORD_CAP')
    path=out/name
    with path.open('xb') as f:
        req(f.write(raw)==len(raw),'SHORT_WRITE');f.flush();os.fsync(f.fileno())
    sync_dir(out)
    req(path.read_bytes()==raw,'RECORD_READBACK')


def verify_prior(root):
    out=root/PREVIOUS
    req(out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'PRIOR_PATH')
    for n,pin in PREVIOUS_PINS.items():req(file_sha(out/n)==pin,'PRIOR_'+n)
    for n,pin in OUTER_PINS.items():req(file_sha(Path(str(out)+n),LOG_CAP)==pin,'PRIOR_'+n)


def once(source,old,new):
    req(source.count(old)==1 and new not in source,'PROJECTION_ANCHOR '+old[:80])
    result=source.replace(old,new,1);req(result.replace(new,old,1)==source,'PROJECTION_REVERSE');return result


def live_generated(held):
    l.held_generated_audit(held)
    old="  raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')\n"
    new=('  from research.active_recovery.scphc_r4_l1_dispatch import generated_gate\n'
         '  generated_gate(environment,h4x_audit_fn,__file__,m470_resume_state_path,r12_abort_fn,h4_chunk_fn,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn)\n')
    result=once(held,old,new);compile(result,'<L1 generated>','exec');return result


def live_worker(held):
    edits=(("    raise RuntimeError('SCPHC_R4_L1_WORKER_EXECUTION_HELD')\n","    l1_worker_gate(root,out,auth)\n"),
           ("'m463_iarl_v1_scphc_r4_generated'","'m463_iarl_v1_scphc_r4_l1_generated'"),
           ("==auth['generated_sha256'],'GENERATED_SHA'","==l1_live_generated_sha256,'GENERATED_SHA'"),
           ('    monitor=GPUMonitor()\n','    monitor=GPUMonitor()\n    monitor.samples.append(sample_gpu())\n'),
           ("    h4x_write_json(out/'worker.started.json',{'authorization':auth,'pid':os.getpid()},exclusive=True)\n",
            "    l1_write_record(out,'worker.started.json',{'authorization':auth,'pid':os.getpid()})\n"))
    result=held
    for a,b in edits:result=once(result,a,b)
    compile(result,'<L1 worker>','exec');return result


def live_reader(held):
    # The inherited final reader was designed for an explicit generated SHA
    # in the marker. Source-derived admission pins the actual live bytes.
    old="h4x_file_pin(out/'m463_brax_ppo_instrumented.py',auth['generated_sha256'])"
    new="h4x_file_pin(out/'m463_brax_ppo_instrumented.py',l1_live_generated_sha256)"
    result=once(held,old,new);compile(result,'<L1 final reader>','exec');return result


def args_for(root):
    return SimpleNamespace(checkpoint=root/'m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack',
        restore_report=root/'m462_runs/typed_restore_20261120_162901.json',
        reward_report=root/'m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json')


def admitted_sources(root,auth):
    from importlib.machinery import PathFinder
    from . import scphc_r4_variant as v,scphc_r3_binding as rb,hard30 as h,hard30_admission as a
    import m463_push_ppo_train as t
    req(authorize(root)==auth and t.ssrpc_static_no_native(),'ADMISSION_AUTH')
    verify_prior(root);t.ptr_clear_bootstrap(args_for(root))
    req(t.ssrpc_bootstrap_identity(root)==BOOT and h.PINS[h.FULL]==PARENT and h.PINS[h.POLICY]==POLICY,'PARENT_BOOT')
    req(a.CAP==rb.numerical_contract()['budget']==CAP,'INHERITED_BUDGET')
    req(rb.numerical_contract()['resource']['watchdog_seconds']==WATCHDOG,'WATCHDOG_CONTRACT')
    manifest=l.held_learning_admission_manifest(root,sys.path)
    br=PathFinder.find_spec('brax',sys.path);pg=PathFinder.find_spec('mujoco_playground',sys.path)
    req(br is not None and br.origin and pg is not None and pg.origin,'DEPENDENCIES')
    raw=(Path(br.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_text()
    ns,workers=l.held_controlled_namespace(root,js);held,pin=v.generated_approved_held_source(raw)
    req(sha(held.encode())==manifest['generator_sha256'],'HELD_GENERATOR')
    generated=live_generated(held);worker=live_worker(workers['ptr_clear_lat_worker'])
    reader=live_reader(workers['ptr_clear_lat_read_complete'])
    ns['l1_live_generated_sha256']=sha(generated.encode())
    exec(compile(reader,'<L1 final reader>','exec'),ns)
    req(ns['ptr_clear_lat_read_complete'].__globals__ is ns,'READER_NAMESPACE')
    receipt=dict(head=txt(root,'rev-parse','HEAD'),contract_sha256=auth['contract_sha256'],manifest_sha256=sha(canonical(manifest)),
        held_generated_sha256=sha(held.encode()),generated_sha256=sha(generated.encode()),held_worker_sha256=sha(workers['ptr_clear_lat_worker'].encode()),
        worker_sha256=sha(worker.encode()),reader_sha256=sha(reader.encode()),brax_pin=pin,bootstrap=BOOT)
    req(t.ssrpc_static_no_native() and authorize(root)==auth,'ADMISSION_POST')
    return ns,worker,generated,pin,receipt


def attempt(root,auth):return dict(authorization=auth,authorization_head=txt(root,'rev-parse','HEAD'),parent_pid=os.getppid())


def reservation(root,out,auth,*,require_worker):
    req(out==root/l.L1_OUTPUT and out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'RESERVATION_PATH')
    req(os.environ.get(l.L1_ROLE)=='producer' and os.environ.get(l.L1_BOOT)==BOOT and read_json(out/'attempt.json')==attempt(root,auth),'RESERVATION_ROLE_PID')
    req(not (out/'dispatch.started.json').exists() and not (out/'dispatch.started.json').is_symlink(),'DISPATCH_USED')
    p=out/'worker.started.json'
    if require_worker:req(read_json(p)==dict(authorization=auth,pid=os.getpid()),'WORKER_PID')
    else:req(not p.exists() and not p.is_symlink(),'WORKER_USED')


def generated_gate(*args):
    req(_LIVE is not None,'DIRECT_GENERATED_FORBIDDEN');return _LIVE(*args)


def producer(root,auth):
    global _LIVE
    from functools import partial
    from . import scphc_r4_variant as v,hard30 as h,hard30_admission as a
    out=root/l.L1_OUTPUT;reservation(root,out,auth,require_worker=False)
    ns,worker,generated,pin,receipt=admitted_sources(root,auth);ctx=ns['r4_constructor_context']
    req(_LIVE is None and read_json(out/'admission.json')==receipt,'ADMISSION_BIND')
    def gate():
        req(authorize(root)==auth,'LIVE_AUTH');reservation(root,out,auth,require_worker=True)
    def worker_gate(r,o,z):
        req((r,o,z)==(root,out,auth) and authorize(root)==auth,'WORKER_GATE');reservation(root,out,auth,require_worker=False)
    def generator(raw):
        gate();ctx._check()
        req(ns['ptr_clear_lat_guarded_generated_source'] is generator,'GENERATOR_ONCE')
        held,actual=v.generated_approved_held_source(raw)
        req(actual==pin and live_generated(held)==generated,'GENERATOR_CHANGED')
        # The existing bundle requires the original held generator identity.
        # Restore that identity before its source-only callback binding. The
        # generated module already holds the independently checked live bytes.
        ns['ptr_clear_lat_guarded_generated_source']=v.generated_approved_held_source
        return generated,pin
    def dispatch(environment,audit,generated_file,resume,abort,legacy,*callbacks):
        gate();ctx._check();req(ctx.environment is environment and type(environment) is ctx.native_type and ctx.callbacks is not None,'DISPATCH_ENV')
        aa,bb,cc,cb=ctx.callbacks;keys=('r4_collect_fn','r4_prepare_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn')
        req(audit is aa and abort is bb and legacy is cc and len(callbacks)==len(keys) and all(x is cb[k] for x,k in zip(callbacks,keys)) and getattr(audit,'ptr_auth',None)==auth,'DISPATCH_CALLBACKS')
        req(Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py' and file_sha(out/'m463_brax_ppo_instrumented.py')==receipt['generated_sha256'],'DISPATCH_GENERATED')
        req(Path(resume).resolve()==root/h.PARENT/h.FULL and file_sha(Path(resume))==PARENT,'DISPATCH_PARENT')
        req(ns['ptr_clear_lat_guarded_generated_source'] is v.generated_approved_held_source,'DISPATCH_GENERATOR_ID')
        r=read_json(out/'report.json',REPORT_CAP)
        req(r['authorization']==auth and r['status']=='RUNNING' and r['spec']==ns['ptr_clear_lat_spec']() and r['budget']==a.Budget().snapshot() and not r['operational_rows'] and not r['artifacts'] and not r['r4_records'] and not r['r4_learning_records'],'DISPATCH_REPORT')
        write_record(out,'dispatch.started.json',dict(authorization=auth,authorization_head=txt(root,'rev-parse','HEAD'),parent_pid=os.getppid(),pid=os.getpid(),sources=receipt))
    ctx.authorize=authorize;ctx.reservation=reservation;ctx.type_factory=partial(v.held_approved_native_type,root,qualification=True,qualification_gate=gate)
    def validate(r,z):
        req(r==root and z==auth and authorize(root)==auth,'INPUT_AUTH')
    ns.update(ptr_clear_lat_authorization=authorize,ptr_clear_lat_reservation=reservation,ptr_clear_lat_validate_inputs=validate,
        r4_native_type_factory=ctx.type_factory,ptr_clear_lat_guarded_generated_source=generator,l1_worker_gate=worker_gate,
        l1_live_generated_sha256=receipt['generated_sha256'],l1_write_record=write_record)
    _LIVE=dispatch
    write_record(out,'dispatch.sources.json',receipt)
    exec(compile(worker,'<L1 live private worker>','exec'),ns)
    try:return ns['ptr_clear_lat_worker'](args_for(root),auth,root,out)
    finally:_LIVE=None


def read_complete(root,auth):
    import numpy as np
    import m463_push_ppo_train as t
    out=root/l.L1_OUTPUT;ns,_,_,_,receipt=admitted_sources(root,auth)
    req(read_json(out/'admission.json')==read_json(out/'dispatch.sources.json')==receipt,'READER_SOURCES')
    att=read_json(out/'attempt.json');worker=read_json(out/'worker.started.json');dispatch=read_json(out/'dispatch.started.json')
    req(att==attempt(root,auth) and worker['authorization']==auth and type(worker['pid']) is int and worker['pid']>0 and worker['pid'] not in (os.getpid(),os.getppid()),'READER_PIDS')
    req(dispatch==dict(**att,pid=worker['pid'],sources=receipt),'READER_DISPATCH')
    report_sha=file_sha(out/'report.json',REPORT_CAP);r=read_json(out/'report.json',REPORT_CAP)
    req(read_json(out/'attempt_result.json')==dict(status='PRODUCER_COMPLETE',authorization=auth,producer_rc=0,report_sha256=report_sha),'READER_RESULT')
    req(r['spec']==ns['ptr_clear_lat_spec']() and r['parent']==ns['ptr_clear_lat_parent_evidence'](root),'READER_PARENT')
    req(r['hardware_scaled_config']==dict(r['parent']['config'],num_timesteps=CAP['training'],num_evals=7) and r['reward']==r['parent']['reward'] and r['dependencies']==r['parent']['dependencies'],'READER_CONFIG')
    ns['ptr_clear_lat_read_complete'](out,r,auth)
    link=l.read_held_learning_report(root,np,r,complete=True)
    req(r['budget']['attempted']==r['budget']['recorded']==CAP and link['learning']['receipt_count']==24,'READER_BUDGET')
    req(file_sha(out/'m463_brax_ppo_instrumented.py')==receipt['generated_sha256'] and t.ssrpc_static_no_native(),'READER_NATIVE_OR_SOURCE')
    for n,pin in r['artifacts'].items():req(file_sha(out/n)==pin,'READER_ARTIFACT')
    req(file_sha(out/'report.json',REPORT_CAP)==report_sha,'READER_REPORT_CHANGED')
    return dict(status='CONTROLLED_PPO_EVIDENCE_REPLAYED',report_sha256=report_sha,learning_sha256=link['learning']['last_sha256'],
                exposure=r['clear_exposure']['combined'],mastery=None,promotion_authorized=False)


def run_child(root,out,auth,role,deadline):
    env=dict(os.environ,**{l.L1_ROLE:role,l.L1_BOOT:BOOT})
    with (out/(role+'.log')).open('xb') as log:
        p=subprocess.Popen([sys.executable,'-B','-u','-m',MODULE,role],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        done=False;count=0
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                while True:
                    req(time.monotonic()<deadline,'WATCHDOG')
                    if not sel.select(timeout=1):continue
                    b=os.read(p.stdout.fileno(),65536)
                    if not b:break
                    count+=len(b);req(count<=LOG_CAP,'LOG_CAP');log.write(b);log.flush()
            rc=p.wait(timeout=max(.001,deadline-time.monotonic()));req(rc==0,'CHILD_'+role+'_'+str(rc));done=True;return p.pid
        finally:
            if not done:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
            p.stdout.close();log.flush();os.fsync(log.fileno())


def preflight(root,auth):
    """Read-only checks in the same launcher invocation, before consumption."""
    import m463_push_ppo_train as t
    req(l.L1_ROLE not in os.environ and l.L1_BOOT not in os.environ,'PREFLIGHT_ROLE')
    l.controlled_reservation_status(root)
    out=root/l.L1_OUTPUT
    req(out.parent.is_dir() and not out.parent.is_symlink() and shutil.disk_usage(out.parent).free>=2*1024**3+OUTPUT_CAP+4*LOG_CAP,'PREFLIGHT_DISK')
    req(authorize(root)==auth and t.ssrpc_static_no_native(),'PREFLIGHT_AUTH')
    verify_prior(root);t.ptr_clear_bootstrap(args_for(root))
    req(t.ssrpc_bootstrap_identity(root)==BOOT and t.ssrpc_static_no_native(),'PREFLIGHT_BOOT')
    print('R4_L1_READONLY_PREFLIGHT_PASS',flush=True)


def supervisor(root,auth):
    out=root/l.L1_OUTPUT
    req(l.L1_ROLE not in os.environ and l.L1_BOOT not in os.environ and os.environ.get('R4_L1_LAUNCHER_PID')==str(os.getppid()),'OUTER_ROLE')
    for suffix in ('_outer.log','_outer.receipt.json'):
        p=Path(str(out)+suffix);req(p.is_file() and not p.is_symlink() and (p.stat().st_size==0 if suffix.endswith('.json') else p.stat().st_size<=LOG_CAP),'OUTER_RESERVATION')
    req(out.parent.is_dir() and not out.parent.is_symlink() and shutil.disk_usage(out.parent).free>=2*1024**3+OUTPUT_CAP+4*LOG_CAP,'DISK')
    out.mkdir(mode=0o700);sync_dir(out.parent)
    write_record(out,'attempt.json',dict(authorization=auth,authorization_head=txt(root,'rev-parse','HEAD'),parent_pid=os.getpid()))
    deadline=time.monotonic()+WATCHDOG;ns=None
    def stop(signum,frame):raise RuntimeError('R4L1_SIGNAL '+str(signum))
    handlers={sig:signal.signal(sig,stop) for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT)}
    try:
        run_child(root,out,auth,'focused',deadline)
        ns,_,_,_,receipt=admitted_sources(root,auth);write_record(out,'admission.json',receipt)
        print('R4_L1_EXACT_SOURCE_ADMISSION_PASS',flush=True)
        pid=run_child(root,out,auth,'producer',deadline)
        req(read_json(out/'worker.started.json')==dict(authorization=auth,pid=pid),'PRODUCER_PID')
        write_record(out,'attempt_result.json',dict(status='PRODUCER_COMPLETE',authorization=auth,producer_rc=0,report_sha256=file_sha(out/'report.json',REPORT_CAP)))
        run_child(root,out,auth,'reader',deadline);decision=read_json(out/'reader.decision.json')
        req(decision['status']=='CONTROLLED_PPO_EVIDENCE_REPLAYED' and decision['report_sha256']==file_sha(out/'report.json',REPORT_CAP) and decision['promotion_authorized'] is False,'READER_DECISION')
        expected={'attempt.json','admission.json','dispatch.sources.json','worker.started.json','dispatch.started.json','attempt_result.json','focused.log','producer.log','reader.log','report.json','m463_brax_ppo_instrumented.py','reader.decision.json',ns['PTR_CLEAR_LAT_POLICY'],ns['PTR_CLEAR_LAT_FULL'],ns['PTR_CLEAR_LAT_MANIFEST']}
        files=list(out.iterdir());req({p.name for p in files}==expected and all(p.is_file() and not p.is_symlink() for p in files) and sum(p.stat().st_size for p in files)+65536<=OUTPUT_CAP,'FINAL_INVENTORY')
        req(authorize(root)==auth,'FINAL_AUTH')
        write_record(out,'supervisor.terminal.json',dict(status='COMPLETE_PENDING_SA_REVIEW',authorization=auth,decision_sha256=file_sha(out/'reader.decision.json'),report_sha256=decision['report_sha256'],producer_rc=0,reader_rc=0,promotion_authorized=False))
    except BaseException as exc:
        try:partial=ns['ptr_clear_lat_read_partial'](out,auth) if ns is not None else dict(status='STOP_BEFORE_ADMISSION')
        except Exception as err:partial=dict(status='STOP_PREFIX_UNVERIFIED',error=repr(err)[:1024])
        write_record(out,'supervisor.failed.json',dict(status='STOP',error=repr(exc)[:2048],partial=partial,promotion_authorized=False));raise
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


def main(argv):
    import m463_push_ppo_train as t
    root=Path(__file__).resolve().parents[2];req(len(argv)==1 and argv[0] in ('preflight','supervisor','focused','producer','reader'),'CLI')
    role=argv[0];auth=authorize(root);out=root/l.L1_OUTPUT
    # Reject conflicting legacy dispatch flags rather than silently redirecting.
    foreign={k for k in os.environ if k.endswith(('_CHILD_ROLE','_BOOTSTRAP_SHA256'))}-{l.L1_ROLE,l.L1_BOOT}
    req(not foreign,'LEGACY_ROLE_CONFLICT')
    req(t.ssrpc_static_no_native() and t.ssrpc_bootstrap_identity(root)==BOOT,'BOOTSTRAP')
    if role=='preflight':return preflight(root,auth)
    if role=='supervisor':return supervisor(root,auth)
    req(os.environ.get(l.L1_ROLE)==role and os.environ.get(l.L1_BOOT)==BOOT and read_json(out/'attempt.json')==attempt(root,auth),'CHILD_ROLE')
    import ctypes
    parent=os.getppid();req(ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent,'PARENT_DEATH')
    if role=='focused':
        pins=t.ptr_clear_bootstrap(args_for(root));sys.path.insert(0,str(Path(pins['nvcc_compat']).parent))
        from nvcc_compat import apply
        print('R4_L1_NVCC_COMPAT',apply(),flush=True);req(t.ssrpc_static_no_native(),'FOCUSED_PREIMPORT')
        os.environ['JAX_PLATFORMS']='cpu'
        import unittest,jax,jaxlib
        req(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu','FOCUSED_BACKEND')
        from . import test_scphc_r4_learning as lt,test_scphc_r4_l1_dispatch as dt
        suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(lt),unittest.defaultTestLoader.loadTestsFromModule(dt)])
        req(suite.countTestCases()==27,'FOCUSED_INVENTORY')
        result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
        req(result.wasSuccessful() and result.testsRun==27 and not result.skipped and not result.expectedFailures and not result.unexpectedSuccesses,'FOCUSED_RESULT')
    elif role=='producer':producer(root,auth)
    else:write_record(out,'reader.decision.json',read_complete(root,auth))


if __name__=='__main__':
    from . import scphc_r4_l1_dispatch as canonical_module
    canonical_module.main(sys.argv[1:])
