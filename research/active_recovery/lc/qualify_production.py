"""Focused R5D production binding qualification, host only, no native imports.

Reuses R5C evidence; only exercises new namespace, constructor, guard and reader.
Never calls a real worker, supervisor, train, checkpoint restore or optimizer.
"""
import argparse
import ast
import copy
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as S
from importlib.machinery import PathFinder
from unittest.mock import patch as mock
import numpy as np
from . import production as p, held as h, integration as lc, qualify as old
from ..v3 import qualify as q, config as c, env as v3env
from ..v3.admission import parent_evidence

ROOT=p.ROOT
OUT=ROOT/'m463_runs/m470_h4_m40_lc_r5d_qual.json'
ROOT_BLOB='e09c35a82f06a97fe5406ba36bb3fd9664913583'

def req(ok,name):
    if not bool(ok):
        raise RuntimeError('LC_R5D_'+name)

def reject(fn,prefix):
    try:
        fn()
    except RuntimeError as exc:
        req(str(exc).startswith(prefix),'REJECTION '+str(exc))
        return
    raise RuntimeError('LC_R5D_ACCEPTED '+prefix)

def constructor_fixture():
    pairs=(
        ("'IARL_V3_RUNTIME_HELD'","'LC_PRODUCTION_RUNTIME_HELD'"),
        ("'IARL_V3_CONSTRUCTOR_TYPE'","'LC_PRODUCTION_CONSTRUCTOR_TYPE'"),
        ("lambda:V3(config=S(**vars(cfg))),'IARL_CONSTRUCTOR'","lambda:V3(config=S(**vars(cfg))),'LC_PRODUCTION_CONSTRUCTOR'"),
        ("lambda:V3(config=cfg),'IARL_CONSTRUCTOR'","lambda:V3(config=cfg),'LC_PRODUCTION_CONSTRUCTOR'"),
        ("'IARL_CONTEXT_AUTH'","'LC_PRODUCTION_CONTEXT_AUTH'"),
    )
    fn=h._build(q,'constructor_fixture',old.V3_QUAL_BLOB,pairs,
        {'rt':p,'bound_factory':p.bound_factory})
    factory=p.bound_factory()
    req(factory.__globals__['transition'] is lc.transition()
        and factory.__globals__['transition'] is not v3env.transition,'LC_REWARD_BIND')
    report=fn(ROOT)
    req(report['positive']==1 and report['negative']==6 and p._CONTEXT is None,'CONSTRUCTOR')
    return report

def namespace_fixture():
    captured={}
    real=p.bridge.callback_factory
    def capture(ns, private=None):
        captured['raw']=ns['ptr_clear_lat_chunk_callback']
        return real(ns,private)
    with mock.object(p.bridge,'callback_factory',side_effect=capture):
        ns,adapters=p.build(ROOT)
    req(set(adapters)==set(p.ADAPTER) and ns['__name__']==p.MODULE
        and ns['PTR_CLEAR_LAT_OUT']==p.OUT and ns['PTR_CLEAR_LAT_ROLE']==p.ROLE
        and ns['PTR_CLEAR_LAT_BOOT']==p.BOOT and ns['ptr_clear_lat_authorization'] is p.authorization
        and ns['ptr_clear_lat_read_ledgers'] is p.read_ledgers
        and ns['ptr_clear_lat_guarded_generated_source'] is p.guarded_source
        and ns['ptr_clear_lat_make_environment'] is p.make_environment,'NAMESPACE')
    req(all(ns[n].__globals__ is ns for n in adapters if n!='ptr_clear_lat_chunk_callback')
        and captured['raw'].__globals__ is ns,'FUNCTION_GLOBALS')
    req(all((adapters[n]!=p.ADAPTER[n])==(n in (
        'ptr_clear_lat_worker','ptr_clear_lat_runtime_main','ptr_clear_lat_read_partial'))
        for n in adapters),'ADAPTER_DELTA')
    # The actual LC bridge with the same compiled callback, only historical inert
    # fixture counters and monitor substituted in its private globals.
    fixture_ns=dict(ns,ptr_clear_lat_chunk_callback=captured['raw'])
    raw=inspect.getsource(q.callback_fixture)
    tail=raw[raw.index('    mutations=[]\n'):]
    fn=h._build(q,'callback_fixture',old.V3_QUAL_BLOB,(
        ("    fn=types.FunctionType(ns['ptr_clear_lat_chunk_callback'].__code__,private)\n",
         "    fn=lc_callback_factory(ns,private)\n"),
        ("        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n",
         "        lc_rolls=[lc_fixture_metrics(np,z) for z in rolls]\n"
         "        metrics.update({k:np.asarray([z[k] for z in lc_rolls],np.float64) for k in lc_schema()})\n"
         "        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n"),
        ("len(result['checks'])==86","len(result['checks'])==90"),
        (tail,"    return report\n"),
    ),{'lc_callback_factory':real,'lc_fixture_metrics':old.fixture_metrics,'lc_schema':lc.lc_schema})
    return ns,adapters,fn(ROOT,fixture_ns)

def reader_fixture(ns, report):
    import m463_push_ppo_train as t
    rows,epochs=report['clear_chunks'],report['clear_epochs']
    result=p.read_ledgers(rows,epochs)
    req(len(rows)==8 and len(epochs)==2 and all(x['passed'] is True for x in rows)
        and len(result['lc'])==407 and len(result['checks'])==90
        and result['decision']=='EXPOSURE_INCONCLUSIVE'
        and result['lc']['lc_loss_all_visits']==49807360
        and [x['lc_loss_all_visits'] for x in result['lc_halves']]==[24903680]*2,'READER_TOTAL')
    bad=copy.deepcopy(rows);bad[1]['iarl3_before']+=1
    reject(lambda:p.check_prefix({'clear_chunks':bad}),'LC_PRODUCTION_PREFIX_CARRY')
    bad=copy.deepcopy(rows);bad[0]['lc']['lc_loss_all_visits']=str(bad[0]['lc']['lc_loss_all_visits'])
    reject(lambda:p.read_ledgers(bad,epochs),'LC_PRODUCTION_PREFIX_LC_TYPES')
    bad=copy.deepcopy(rows);del bad[0]['lc']['lc_loss_all_visits']
    reject(lambda:p.read_ledgers(bad,epochs),'LC_METRIC_SCHEMA')
    # Real partial reader on synthetic STOP evidence, no real run directory.
    with tempfile.TemporaryDirectory(prefix='lc_r5d_reader_',dir=ROOT/'m463_runs') as d:
        out=Path(d);auth={'id':'fixture-only'}
        budget=t.PTRClearBudget()
        events=list(t.ptr_clear_schedule())[:10]
        for e in events:budget.advance(e)
        r=dict(status='STOP',authorization=auth,promotion_authorized=False,
            operational_rows=[dict(event=e) for e in events],
            budget=budget.snapshot(),artifacts={},clear_chunks=rows[:1])
        f=out/'report.json'
        f.write_text(json.dumps(r,allow_nan=False))
        req(ns['ptr_clear_lat_read_partial'](out,auth)==dict(status='STOP_PARTIAL',
            budget=budget.snapshot(),promotion_authorized=False),'PARTIAL_POSITIVE')
        r['clear_chunks'][0]=copy.deepcopy(rows[0]);r['clear_chunks'][0]['lc']['lc_loss_all_visits']+=1
        f.write_text(json.dumps(r,allow_nan=False))
        reject(lambda:ns['ptr_clear_lat_read_partial'](out,auth),'LC_COUNT')
    return dict(chunks=8,epochs=2,lc_metrics=407,exposure_checks=90,
        visits=49807360,half_visits=[24903680]*2,zero_exposure_decision=result['decision'],
        new_reader_mutations=['prefix_carry','scalar_type','missing_lc_metric','partial_visits'],
        partial_positive=True)

def guard_fixture(generated):
    import m463_push_ppo_train as t
    from ..v3 import admission as ad
    with tempfile.TemporaryDirectory(prefix='lc_r5d_guard_',dir=ROOT/'m463_runs') as d:
        root=Path(d).resolve();out=root/p.OUT;out.mkdir(parents=True)
        g=out/'m463_brax_ppo_instrumented.py';g.write_bytes(generated.encode())
        resume=root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL
        resume.parent.mkdir(parents=True);resume.write_bytes(b'fixture-only-not-a-checkpoint')
        parent_sha=p.sha(resume.read_bytes())
        auth=dict(id='fixture-only',generated_sha256=p.sha(g.read_bytes()))
        head='0'*40;boot='fixture-boot';parent={'parent_pins':{t.PTR_CLEAR_FULL:parent_sha}}
        def write(name,obj):
            (out/name).write_text(json.dumps(obj,allow_nan=False))
        attempt=dict(authorization=auth,authorization_head=head,parent_pid=os.getppid())
        worker=dict(authorization=auth,pid=os.getpid())
        write('attempt.json',attempt)
        with mock.object(p,'_CONTEXT',None),mock.object(p,'authorization',return_value=auth), \
             mock.object(t,'ptr_head',return_value=head),mock.object(t,'ssrpc_bootstrap_identity',return_value=boot), \
             mock.object(ad,'parent_evidence',return_value=parent),mock.object(c,'PARENT_SHA',parent_sha), \
             mock.dict(os.environ,{p.ROLE:'producer',p.BOOT:boot}):
            p.reservation(root,out,auth,require_worker=False)
            write('worker.started.json',worker)
            cfg=object()
            p.prepare_environment(root,out,auth,cfg)
            class Env:pass
            env=Env();env._PTRHeldCoverageJoystick__ptr_arm='ctrl'
            env._left_foot_geom_id=0;env._right_foot_geom_id=1;env._floor_geom_id=2
            env._iarl3_native_layout=(0,1,2);env._r12_red_timing=True;env._r12=True;env._h4_arm='control'
            p._CONTEXT['env_type']=Env
            p.constructor_admission(env,cfg)
            def audit(*args,**kwargs):pass
            def abort(*args,**kwargs):pass
            def chunk(*args,**kwargs):pass
            audit.ptr_auth=auth;p.bind_callbacks(env,audit,abort,chunk)
            r=dict(status='RUNNING',authorization=auth,spec=p.spec(),parent=parent,
                budget=t.PTRClearBudget().snapshot(),operational_rows=[],artifacts={},clear_chunks=[],clear_epochs=[])
            write('report.json',r)
            run=lambda:p.generated_guard(audit,g,env,resume,abort,chunk)
            reject(lambda:p.generated_guard(audit,g,env,resume,chunk,abort),'LC_PRODUCTION_GENERATED_BIND')
            reject(lambda:p.generated_guard(audit,g,env,g,abort,chunk),'LC_PRODUCTION_GENERATED_PATH')
            write('worker.started.json',dict(authorization=auth,pid=os.getpid()+1))
            reject(run,'LC_PRODUCTION_WORKER_PID');write('worker.started.json',worker)
            r['status']='STOP';write('report.json',r)
            reject(run,'LC_PRODUCTION_INITIAL_REPORT');r['status']='RUNNING';write('report.json',r)
            req(not (out/'dispatch.started.json').exists(),'DISPATCH_SIDE_EFFECT')
            run()
            req(json.loads((out/'dispatch.started.json').read_text())==t.ptr_r4b_dispatch_receipt(attempt,worker),'DISPATCH_RECEIPT')
            reject(run,'LC_PRODUCTION_DISPATCH_USED')
    req(p._CONTEXT is None,'GUARD_CONTEXT')
    return dict(positive=1,negative=5,negative_cases=['callback_identity','resume_path','worker_pid','report_status','duplicate_dispatch'],
                actual_reservation=True,fixture_only=True)

def generated_fixture(raw, prior):
    held,original=p.generated_source(raw);guarded,again=p.guarded_source(raw)
    req(original==again==prior['original_train_sha256'] and p.sha(held.encode())==prior['generated_lc_sha256'],'GENERATED_PIN')
    req(guarded.count('from research.active_recovery.lc.production import generated_guard')==1
        and 'IARL_LC_GENERATED_EXECUTION_HOLD' not in guarded,'GENERATED_GUARD')
    tree=ast.parse(guarded)
    train=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    req(len(train)==1,'TRAIN')
    step=[n for n in train[0].body if isinstance(n,ast.FunctionDef) and n.name=='training_step']
    req(len(step)==1,'TRAIN_STEP')
    for name in ('replay','reduce_replay','bind_credit','root_endpoint'):
        imports=[n for n in step[0].body if isinstance(n,ast.ImportFrom) and any(x.name==name and x.asname is None for x in n.names)]
        uses=[n for n in ast.walk(step[0]) if isinstance(n,ast.Name) and n.id==name]
        req(len(imports)==1 and bool(uses) and all(isinstance(n.ctx,ast.Load) and n.lineno>imports[0].lineno for n in uses),'SCOPE '+name)
    req(guarded.index('data,lc_bad,lc_tag,lc_reason=bind_credit(')<guarded.index('r12_valid=~jnp.any(r12_bad)')<
        guarded.index('jax.lax.cond(r12_valid,r12_update,r12_reject,None)'),'PRE_SGD')
    return guarded

def main():
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser();parser.add_argument('--expected-head',required=True);args=parser.parse_args()
    req(old.git('rev-parse','HEAD')==args.expected_head and old.git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not old.git('status','--porcelain','--untracked-files=no')
        and old.git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==ROOT_BLOB,'HEAD')
    req(t.ssrpc_static_no_native() and p.BINDING_ACCEPTANCE is None and p._CONTEXT is None
        and not OUT.exists() and not OUT.is_symlink(),'HOLD')
    for fn in (lambda:p.authorization(ROOT),lambda:p.runtime_main([]),lambda:p.make_environment(None),
        lambda:p.generated_guard(None,None,None,None,None,None),lambda:p.binding_acceptance(ROOT)):
        reject(fn,'LC_PRODUCTION_RUNTIME_HELD')
    prior=p.qualification(ROOT)
    spec=PathFinder.find_spec('brax',sys.path)
    req(spec is not None and spec.origin is not None,'BRAX_SPEC')
    brax=Path(spec.origin).resolve().parent
    req(prior['dependency_blobs']==old.DEPS,'DEPENDENCY_INVENTORY')
    for rel,blob in old.DEPS.items():
        req(h.git_blob((brax/rel).read_bytes())==blob,'DEPENDENCY '+rel)
    generated=generated_fixture((brax/'training/agents/ppo/train.py').read_bytes(),prior)
    print('LC_R5D_GENERATED_SCOPE_PASS',p.sha(generated.encode()),flush=True)
    constructor=constructor_fixture()
    print('LC_R5D_CONSTRUCTOR_PASS',json.dumps(constructor,sort_keys=True),flush=True)
    ns,adapters,fixture=namespace_fixture()
    reader=reader_fixture(ns,fixture)
    print('LC_R5D_READER_PASS',json.dumps(reader,sort_keys=True),flush=True)
    guard=guard_fixture(generated)
    print('LC_R5D_GUARD_PASS',json.dumps(guard,sort_keys=True),flush=True)
    parent=parent_evidence(ROOT)
    req(parent['parent_pins'][t.PTR_CLEAR_FULL]==c.PARENT_SHA and parent['historical_exposure']=='EXPOSURE_PASS','PARENT')
    req(t.ssrpc_static_no_native() and p._CONTEXT is None and p.v3rt._CONTEXT is None
        and p.BINDING_ACCEPTANCE is None,'FINAL_HOLD')
    pins=p.source_identity(ROOT)
    report=dict(status='LC_PRODUCTION_QUALIFICATION_PASS',source_head=args.expected_head,source=pins,
        source_sha256=p.sha(p.canonical(pins).encode()),adapter=adapters,adapter_sha256=p.sha(p.canonical(adapters).encode()),
        generated_sha256=p.sha(generated.encode()),held_generated_sha256=prior['generated_lc_sha256'],
        r5c_report_sha256=p.PINS['.json'],dependency_blobs=old.DEPS,parent_sha256=c.PARENT_SHA,
        parent_pins=parent['parent_pins'],raw_extra_bytes=prior['raw_extra_bytes'],constructor=constructor,
        reader=reader,guard=guard,hold_rejections=5,generated_scope=True,
        runtime_held=True,zero_native_execution=True,zero_physical_transitions=True,zero_training_optimizer_updates=True,
        typed_restore_verified=False,peak_vram_verified=False,promotion_authorized=False)
    payload=(p.canonical(report)+'\n').encode()
    req(len(payload)<=65536,'REPORT_CAP')
    with OUT.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print('LC_PRODUCTION_QUALIFICATION_PASS '+p.sha(payload),flush=True)

if __name__=='__main__':
    main()
