"""R5D: qualify bound production namespace, reservation and final reader on host.
No native imports, no actual worker/dispatch, no physical step or checkpoint restore.
"""
import argparse
import copy
import hashlib
import inspect
import json
import os
import subprocess
import tempfile
import types
from pathlib import Path
from importlib.machinery import PathFinder
from unittest.mock import patch as mock
from . import production as p, binding, ledger, qualify as b
from ..lc import production as lc, held as h, qualify as old
from ..v3 import qualify as q
from ..v3.admission import parent_evidence

ROOT=p.ROOT
OUT=ROOT/'m463_runs/m470_h4_m41_rac_r5d_qual.json'
HEAD='0f80ee954ed5ecc29a5431148c0a16cb0fb288e4'
STEM='m470_h4_m41_rac_r5c_qual'
PINS={'.json':'b30f26e028a7ad7305b0cddee2346f7dac5e9ddce04460431a036b4e7ba3dadd',
      '_outer.log':'b97230d6ecf837bc16090c94fb10fc5ff59301c8cc2599fe10eb665eab21a703',
      '_outer.receipt.json':'1db3f548b5459b4ce8d0675d35980601fdcf7ce49b6db5310a5b36ae8ad862b4'}
def req(ok,label):
    if not bool(ok):raise RuntimeError('RAC_R5D_'+label)

def reject(fn,fragment):
    try:fn()
    except RuntimeError as exc:
        req(fragment in str(exc),'WRONG_REJECTION '+str(exc))
        return
    raise RuntimeError('RAC_R5D_ACCEPTED '+fragment)

def accepted():
    evidence=ROOT/'docs/research_rules/evidence/M41_R5C'
    raw={}
    for suffix,sha in PINS.items():
        f=evidence/(STEM+suffix)
        req(f.is_file() and not f.is_symlink(),'EVIDENCE')
        raw[suffix]=f.read_bytes()
        req(lc.sha(raw[suffix])==sha and h.git_blob(raw[suffix])==b.git('rev-parse','HEAD:'+str(f.relative_to(ROOT))),'EVIDENCE_PIN')
    q=json.loads(raw['.json']);r=json.loads(raw['_outer.receipt.json'])
    req(q['source_head']==r['source_head']==HEAD and q['status']=='RAC_R5C_GUARD_FIXTURE_PASS'
        and r['status']=='CAPTURE_COMPLETE' and r['outer_rc']==r['tee_rc']==0
        and r['host_report_sha256']==PINS['.json'] and r['outer_log_sha256']==PINS['_outer.log']
        and r['stored_log_bytes']==len(raw['_outer.log'])
        and raw['_outer.log'].splitlines()[-1]==b'RAC_R5C_HOST_EXIT_OK'
        and q['source_sha256']==lc.sha(lc.canonical(q['source']).encode())
        and lc.sha(lc.canonical(q['adapter']).encode())==p.R5C_ADAPTER_SHA
        and q['generated_sha256']==p.HELD_GENERATED_SHA and len(q['guard']['cases'])==11
        and q['zero_physical_transitions'] is True and q['zero_training_optimizer_updates'] is True
        and q['runtime_held'] is True and q['full_r5_complete'] is False,'PRIOR')
    pins=p.source_identity(ROOT)
    for name,sha in q['source'].items():
        f=ROOT/name
        req(f.is_file() and not f.is_symlink(),'PRIOR_PATH '+name)
        cur=f.read_bytes()
        if name=='research/active_recovery/rac/production.py':
            before=subprocess.check_output(['git','show',HEAD+':'+name],cwd=ROOT,timeout=45)
            req(lc.sha(before)==sha and cur.startswith(before),'PRODUCTION_APPEND')
        else:req(lc.sha(cur)==sha,'PRIOR_SOURCE '+name)
        req(h.git_blob(cur)==b.git('rev-parse','HEAD:'+name),'TRACKED '+name)
        pins[name]=lc.sha(cur)
    for suffix,sha in PINS.items():pins[str((evidence/(STEM+suffix)).relative_to(ROOT))]=sha
    for name in ('m463_iarl_rac_r5d_launcher.sh',p.LAUNCHER):
        f=ROOT/name;raw=f.read_bytes()
        req(f.is_file() and not f.is_symlink() and h.git_blob(raw)==b.git('rev-parse','HEAD:'+name),'LAUNCHER')
        pins[name]=lc.sha(raw)
    return dict(sorted(pins.items())),q

def guard_fixture(generated):
    import m463_push_ppo_train as t
    from ..v3 import admission as ad
    with tempfile.TemporaryDirectory(prefix='rac_r5d_guard_',dir=ROOT/'m463_runs') as tmp:
        root=Path(tmp).resolve();out=root/p.OUT;out.mkdir(parents=True)
        g=out/'m463_brax_ppo_instrumented.py';g.write_bytes(generated.encode())
        resume=root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL
        resume.parent.mkdir(parents=True);resume.write_bytes(b'fixture-only-not-a-checkpoint')
        parent_sha=lc.sha(resume.read_bytes());parent={'parent_pins':{t.PTR_CLEAR_FULL:parent_sha}}
        auth=dict(id='fixture-only',generated_sha256=lc.sha(g.read_bytes()))
        head='0'*40;boot='fixture-boot'
        def write(name,obj):(out/name).write_text(json.dumps(obj,allow_nan=False))
        attempt=dict(authorization=auth,authorization_head=head,parent_pid=os.getppid())
        worker=dict(authorization=auth,pid=os.getpid())
        write('attempt.json',attempt)
        with mock.object(p,'_CONTEXT',None),mock.object(p,'authorization',return_value=auth),mock.object(p,'PARENT',parent_sha), \
             mock.object(t,'ptr_head',return_value=head),mock.object(t,'ssrpc_bootstrap_identity',return_value=boot), \
             mock.object(ad,'parent_evidence',return_value=parent),mock.dict(os.environ,{p.ROLE:'producer',p.BOOT:boot}):
            p.reservation(root,out,auth,require_worker=False);write('worker.started.json',worker)
            cfg=object();p.prepare_environment(root,out,auth,cfg)
            class Env:pass
            env=Env();env._PTRHeldCoverageJoystick__ptr_arm='ctrl'
            env._left_foot_geom_id=0;env._right_foot_geom_id=1;env._floor_geom_id=2
            env._iarl3_native_layout=(0,1,2);env._rac_layout=(0,0,0,0)
            env._r12_red_timing=True;env._r12=True;env._h4_arm='control'
            p._CONTEXT['env_type']=Env;p.constructor_admission(env,cfg)
            seen=[]
            def audit(event,**values):seen.append(event)
            def abort(*args,**kwargs):pass
            def chunk(*args,**kwargs):pass
            audit.ptr_auth=auth
            guarded=p.wrap_audit(env,audit)
            with mock.object(p.integration,'check_dr_layout') as dr:
                for event in ('template_reset_before','restore_reset_before','reset_before','epoch'):
                    guarded(event,model=object(),axes=object())
                req(dr.call_count==3 and len(seen)==4 and guarded.ptr_auth==auth,'AUDIT_ROUTE')
                dr.side_effect=RuntimeError('RAC_DR_FIXTURE')
                reject(lambda:guarded('reset_before',model=None,axes=None),'RAC_DR_FIXTURE')
                req(len(seen)==4,'DR_BEFORE_AUDIT')
            p.bind_callbacks(env,guarded,abort,chunk)
            r=dict(status='RUNNING',authorization=auth,spec=p.spec(),parent=parent,
                budget=t.PTRClearBudget().snapshot(),operational_rows=[],artifacts={},clear_chunks=[],clear_epochs=[])
            write('report.json',r)
            run=lambda:p.generated_guard(guarded,g,env,resume,abort,chunk)
            reject(lambda:p.generated_guard(guarded,g,env,resume,chunk,abort),'GENERATED_BIND')
            reject(lambda:p.generated_guard(guarded,g,env,g,abort,chunk),'GENERATED_PATH')
            env._rac_layout=None;reject(run,'NATIVE_LAYOUT');env._rac_layout=(0,0,0,0)
            write('worker.started.json',dict(authorization=auth,pid=os.getpid()+1));reject(run,'WORKER_PID');write('worker.started.json',worker)
            r['status']='STOP';write('report.json',r);reject(run,'INITIAL_REPORT');r['status']='RUNNING';write('report.json',r)
            req(not (out/'dispatch.started.json').exists(),'DISPATCH_SIDE_EFFECT')
            run();req(json.loads((out/'dispatch.started.json').read_text())==t.ptr_r4b_dispatch_receipt(attempt,worker),'DISPATCH')
            reject(run,'DISPATCH_USED')
    req(p._CONTEXT is None,'CONTEXT_LEAK')
    return dict(positive=1,negative=6,dr_edges=3,dr_reject_before_audit=True,fixture_only=True)

def fixture_rows(ns):
    # Use exact already-qualified callback fixture solely to provide synthetic
    # complete reader input, not to rerun the R5A mutation suite.
    private=dict(ns,ptr_clear_lat_chunk_callback=ns['_rac_raw_callback'])
    src=inspect.getsource(q.callback_fixture)
    tail=src[src.index("    rr,ee=report['clear_chunks'],report['clear_epochs'];"):].rstrip()
    # h._build includes the final source newline, preserve it when projecting.
    fn=h._build(q,'callback_fixture',p.V3_QUAL_BLOB,(
        ("    fn=types.FunctionType(ns['ptr_clear_lat_chunk_callback'].__code__,private)\n",
         "    fn=rac_callback_factory(ns,private)\n"),
        ("        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n",
         "        new_rolls=[{**lc_fixture_metrics(np,z),**rac_fixture_metrics(z)} for z in rolls]\n"
         "        metrics.update({k:np.asarray([z[k] for z in new_rolls],np.float64) for k in new_rolls[0]})\n"
         "        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n"),
        (tail,"    return report"),
    ),{'rac_callback_factory':binding.callback_factory,'lc_fixture_metrics':old.fixture_metrics,
        'rac_fixture_metrics':p.fixture_rac_metrics})
    return fn(ROOT,private)

def final_reader_fixture(ns,generated,parent):
    import m463_push_ppo_train as t
    q=fixture_rows(ns);rows,epochs=q['clear_chunks'],q['clear_epochs']
    exposure=ledger.exposure(rows,epochs)
    req(len(exposure['checks'])==110 and exposure['decision']=='EXPOSURE_INCONCLUSIVE','FIXTURE_EXPOSURE')
    archived=t.ssrpc_read_json(ROOT/t.PTR_CLEAR_LAT_PARENT/'report.json',t.H4X_SPEC['other_cap'])
    with tempfile.TemporaryDirectory(prefix='rac_r5d_reader_',dir=ROOT/'m463_runs') as tmp:
        root=Path(tmp).resolve();out=root/p.OUT;out.mkdir(parents=True)
        auth=p.auth_schema(dict(id=p.ID,arm='cand',output=str(p.OUT),source_head='1'*40,
            source_sha256='2'*64,generated_sha256=lc.sha(generated.encode()),parent_sha256=p.PARENT,
            launcher_sha256='3'*64,static_sha256='4'*64))
        # Bind the exact reader code to a private fixture root. Only git HEAD
        # and parent lookup are substituted, both independently pinned outside.
        scope=dict(ns,ptr_head=lambda x:'5'*40,ptr_clear_lat_parent_evidence=lambda x:parent)
        for name in ('ptr_clear_lat_read_complete','ptr_clear_lat_read_final','ptr_clear_lat_read_partial'):
            fn=ns[name];scope[name]=types.FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__,fn.__closure__)
            scope[name].__kwdefaults__=fn.__kwdefaults__
        def write(name,obj):
            (out/name).write_bytes((lc.canonical(obj)+'\n').encode())
        g=out/'m463_brax_ppo_instrumented.py';g.write_bytes(generated.encode())
        files={}
        for name in (t.PTR_CLEAR_LAT_POLICY,t.PTR_CLEAR_LAT_FULL):
            (out/name).write_bytes(('fixture-only '+name).encode());files[name]=lc.sha((out/name).read_bytes())
        manifest=t.ptr_clear_lat_checkpoint_meta(auth,files[t.PTR_CLEAR_LAT_FULL],files[t.PTR_CLEAR_LAT_POLICY])
        write(t.PTR_CLEAR_LAT_MANIFEST,manifest);files[t.PTR_CLEAR_LAT_MANIFEST]=lc.sha((out/t.PTR_CLEAR_LAT_MANIFEST).read_bytes())
        ops=copy.deepcopy(archived['operational_rows']);budget=t.PTRClearBudget();n=0;resets=0;evs=0
        for row in ops:
            event=row['event'];budget.advance(event)
            if event=='chunk_ledger':n+=1
            if event in ('initial','epoch','chunk_before','chunk_after','finish'):
                row.update(t.ptr_clear_lat_expected_counters(n+int(event=='chunk_after')))
            if event=='restore_payload':row.update(parent['rng'])
            if event=='restore_reset_before':
                row.update(local_key=parent['rng']['local_key'],eval_key=parent['rng']['eval_key'],
                           keys_sha256=parent['rng']['reset_sha256'])
            if event.endswith('reset_after'):
                e=epochs[resets-2] if resets>=2 else None
                row.update(iarl3_host_reset_closed=e['iarl3_closed'] if e else 0,
                           iarl3_host_cycle_closed=e['iarl3_cycle_closed'] if e else 0)
                resets+=1
            if event in ('eval_before','eval_after','checkpoint'):
                row['step']=t.ptr_clear_lat_expected_counters(n)['steps']
                if event=='eval_before' and evs==0:row['key']=parent['rng']['eval_key']
                if event=='eval_after':evs+=1
        history=copy.deepcopy(archived['report_history'])
        for j,v in enumerate(history):v['additional_steps']=t.ptr_clear_lat_expected_counters(4*(j+1))['steps']
        r=dict(status='TECHNICAL_PASS',authorization=auth,promotion_authorized=False,returned_policy_exact=True,
            spec=p.spec(),parent=parent,hardware_scaled_config=dict(parent['config'],num_timesteps=9961472,num_evals=3),
            reward=parent['reward'],dependencies=parent['dependencies'],operational_rows=ops,budget=budget.snapshot(),
            clear_chunks=rows,clear_epochs=epochs,clear_exposure=exposure,report_history=history,
            gpu=archived['gpu'],artifacts=files)
        attempt=dict(authorization=auth,authorization_head='5'*40,parent_pid=101)
        worker=dict(authorization=auth,pid=102)
        write('attempt.json',attempt);write('worker.started.json',worker)
        write('dispatch.started.json',t.ptr_r4b_dispatch_receipt(attempt,worker))
        log=out/'worker.log';log.write_bytes(b'fixture-only\nIARL_RAC1_INDEPENDENT_READER_PASS\n')
        def seal():
            write('report.json',r);sha=lc.sha((out/'report.json').read_bytes())
            write('attempt_result.json',dict(status='COMPLETE',authorization=auth,report_sha256=sha,producer_rc=0))
            write('supervisor.terminal.json',dict(status='COMPLETE',authorization=auth,report_sha256=sha,
                producer_rc=0,reader_rc=0,worker_log_sha256=lc.sha(log.read_bytes()),stored_log_bytes=log.stat().st_size))
            return sha
        sha=seal();read=lambda:scope['ptr_clear_lat_read_final'](root,sha,auth)
        req(read()==r,'FINAL_POSITIVE')
        saved=(out/t.PTR_CLEAR_LAT_POLICY).read_bytes()
        (out/t.PTR_CLEAR_LAT_POLICY).write_bytes(b'tampered');reject(read,'INPUT_PIN')
        (out/t.PTR_CLEAR_LAT_POLICY).write_bytes(saved)
        extra=out/'extra';extra.touch();reject(read,'CLEAR_READER_INVENTORY');extra.unlink()
        old_value=r['clear_exposure']['decision'];r['clear_exposure']=copy.deepcopy(r['clear_exposure'])
        r['clear_exposure']['decision']='EXPOSURE_PASS';sha=seal();reject(read,'READER_EXPOSURE')
        r['clear_exposure']['decision']=old_value;sha=seal()
        op=next(x for x in ops if x['event']=='restore_payload')
        op['fullstate_exact']=False;sha=seal();reject(read,'READER_RESTORE');op['fullstate_exact']=True;sha=seal()
        write('dispatch.started.json',dict(pid=999));reject(read,'CLEAR_READER_DISPATCH')
        write('dispatch.started.json',t.ptr_r4b_dispatch_receipt(attempt,worker))
        (out/'supervisor.terminal.json').unlink()
        req(scope['ptr_clear_lat_read_final'](root,sha,auth,require_terminal=False)==r,'PRETERMINAL_POSITIVE')
        sha=seal();req(read()==r,'FINAL_RESTORE')
    return dict(complete_positive=True,preterminal_positive=True,negative=5,
        exposure_checks=110,fixture_only=True,real_checkpoint_reader_verified=False)

def main():
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser();parser.add_argument('--expected-head',required=True);args=parser.parse_args()
    req(b.git('rev-parse','HEAD')==args.expected_head and b.git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not b.git('status','--porcelain','--untracked-files=no') and
        b.git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==p.QUAL_ROOT_BLOB and t.ssrpc_static_no_native()
        and not OUT.exists() and not OUT.is_symlink() and not (ROOT/p.OUT).exists() and not (ROOT/p.OUT).is_symlink(),'HEAD')
    pins,prior=accepted()
    raw=PathFinder.find_spec('brax');req(raw is not None and raw.origin is not None,'BRAX')
    base=Path(raw.origin).resolve().parent
    for rel,blob in lc.qualification(ROOT)['dependency_blobs'].items():
        req(h.git_blob((base/rel).read_bytes())==blob,'DEPENDENCY '+rel)
    generated,_=p.guarded_source((base/'training/agents/ppo/train.py').read_bytes())
    req('IARL_RAC_GENERATED_EXECUTION_HOLD' not in generated and
        generated.count('from research.active_recovery.rac.production import generated_guard')==1,'GENERATED')
    ns,adapters=p.build(ROOT)
    req(adapters==prior['adapter'] and ns['ptr_clear_lat_authorization'] is p.held and
        ns['ptr_clear_lat_make_environment'] is p.make_environment and ns['rac_wrap_audit'] is p.wrap_audit and
        ns['ptr_clear_lat_verify_typed_payload'] is not None,'NAMESPACE')
    reject(lambda:p.runtime_main([]),'RAC_PRODUCTION_RUNTIME_HELD')
    reject(lambda:p.make_environment(None),'RAC_PRODUCTION_RUNTIME_HELD')
    guard=guard_fixture(generated)
    print('RAC_R5D_GUARD_PASS '+lc.canonical(guard),flush=True)
    parent=parent_evidence(ROOT)
    reader=final_reader_fixture(ns,generated,parent)
    print('RAC_R5D_FINAL_READER_FIXTURE_PASS '+lc.canonical(reader),flush=True)
    req(p._CONTEXT is None and t.ssrpc_static_no_native() and
        b.git('rev-parse','HEAD')==args.expected_head and not b.git('status','--porcelain','--untracked-files=no'),'FINAL_HOLD')
    report=dict(status='RAC_R5D_PRODUCTION_QUALIFICATION_PASS',source_head=args.expected_head,
        source=pins,source_sha256=lc.sha(lc.canonical(pins).encode()),r5c_report_sha256=PINS['.json'],
        generated_sha256=lc.sha(generated.encode()),held_generated_sha256=p.HELD_GENERATED_SHA,
        adapter=adapters,guard=guard,reader=reader,parent_sha256=p.PARENT,
        runtime_held=True,training_authorized=False,zero_native_execution=True,zero_physical_transitions=True,
        zero_training_optimizer_updates=True,native_step_witness_verified=False,typed_restore_verified=False,
        full_rollout_peak_vram_verified=False,full_r5_complete=False,promotion_authorized=False)
    raw=(lc.canonical(report)+'\n').encode();req(len(raw)<=65536,'REPORT_CAP')
    with OUT.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    print('RAC_R5D_PRODUCTION_QUALIFICATION_PASS '+lc.sha(raw),flush=True)

if __name__=='__main__':main()
