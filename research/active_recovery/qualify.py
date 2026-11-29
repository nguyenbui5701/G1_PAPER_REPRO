"""R2B focused integration qualification; no JAX, simulator, SGD or dispatch.
Reuse accepted R2A evidence and only the affected reducer/callback path.
"""
import argparse,ast,copy,inspect,json,os,subprocess,sys
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import acceptance as a, runtime as rt, binding, ledger, host
from . import config as c

def rejection(fn,label):
    try:fn()
    except RuntimeError as exc:
        msg=str(exc)
        expected={'authorization_held':'IARL_R2B_RUNTIME_HELD','constructor_held':'IARL_V1_RUNTIME_HELD',
                  'missing_key':'IARL_LEDGER_SCHEMA','rejected':'IARL_LEDGER_BATCH',
                  'forbidden':'IARL_LEDGER_BATCH','carry':'IARL_LEDGER_CARRY',
                  'origin':'IARL_LEDGER_ORIGIN','joint':'IARL_LEDGER_JOINT',
                  'credit':'IARL_LEDGER_DOSE','bound':'IARL_LEDGER_COMPONENT','bad':'IARL_LEDGER_BATCH'}
        if label=='reward':a.req(msg.startswith(('IARL_LEDGER_ABS','IARL_LEDGER_BASE_FINAL')),'MUTATION_REASON '+label+' '+msg)
        elif label=='epoch_reset':a.req(msg.startswith('IARL_LEDGER_EPOCH_RESET'),'MUTATION_REASON '+label+' '+msg)
        elif label=='credit':a.req(msg.startswith(('IARL_LEDGER_DOSE','IARL_LEDGER_CREDIT')),'MUTATION_REASON '+label+' '+msg)
        else:a.req(msg.startswith(expected[label]),'MUTATION_REASON '+label+' '+msg)
        return label
    raise RuntimeError('IARL_BINDING_MUTATION_ACCEPTED '+label)

def reducer_fixture(root):
    # Reuse accepted synthetic row construction, not scalar or mutation suites.
    # One standing batch is sufficient to exercise the NEW reducer.
    src=inspect.getsource(host.batch_fixture)
    anchor='    bad=actual_batch(np,data,pre,post,done,done)\n'
    a.req(src.count(anchor)==1,'REDUCER_FIXTURE_ANCHOR')
    prefix=src[:src.index(anchor)]
    result=prefix+'    return data,ex\n'
    tree=ast.parse(result);a.req(len(tree.body)==1 and tree.body[0].name=='batch_fixture','REDUCER_FIXTURE_AST')
    ns=dict(vars(host));exec(compile(result,'<IARL reducer fixture>','exec'),ns)
    data,x=ns['batch_fixture'](root,0)
    bad=np.zeros(c.SHAPE,np.bool_)
    old=host.reduce(np,data.reward,x,bad,np.asarray(True))
    out=ledger.reduce(np,data.reward,x,bad,np.asarray(True))
    a.req(set(old)<set(out) and all(np.asarray(out[k]).tobytes()==np.asarray(v).tobytes() for k,v in old.items()),'REDUCER_LEGACY_PROJECTION')
    z={k:float(v)*5 for k,v in out.items() if k.startswith('iarl_')}
    broad={'m463_h4_first_events_per_rollout':5*int(np.count_nonzero((x['m463_event']==1)&(x['m463_repeat']==0))),
           'm463_h4_repeat_events_per_rollout':5*int(np.count_nonzero(x['m463_repeat']==1))}
    row=dict(index=1,iarl=z,iarl_before=0,iarl_after=0,broad=broad,
             clear={k[4:]:float(v)*5 for k,v in out.items() if k.startswith('ptr_')})
    a.req(z['iarl_positive_transfer']>0 and z['iarl_completion_credit']>0 and z['iarl_stability_pos']>0
          and z['iarl_stability_neg']>0 and z['iarl_priority_neg']>0,'REDUCER_MATERIAL')
    ledger.check_chunk(row)
    rejected=ledger.reduce(np,data.reward,x,np.ones(c.SHAPE,np.bool_),np.asarray(False))
    a.req(all(float(rejected[k])==(1 if k=='iarl_rejected' else 0) for k in ledger.names()),'REDUCER_REJECTED')
    mutations=[]
    edits=(('missing_key','iarl_net',None),('rejected','iarl_rejected',1),('forbidden','iarl_forbidden',1),
           ('carry','iarl_pending_delta',1),('origin','iarl_eligible_motion_0_kind_1',0),
           ('joint','iarl_cell_0_1_side_3',0),('reward','iarl_final_sum',10000),
           ('credit','iarl_completion_credit',999999),('bound','iarl_completion_desired_pos_sum',1e6),
           ('bad','iarl_bad',1))
    for label,k,v in edits:
        r=copy.deepcopy(row)
        if v is None:r['iarl'].pop(k)
        else:
            a.req(r['iarl'][k]!=v,'MUTATION_NOOP '+label)
            r['iarl'][k]=v
        mutations.append(rejection(lambda:ledger.check_chunk(r),label))
    return dict(rows=262144,legacy_projection=True,keys=len(ledger.names()),material=True,rejected_zero=True,
                mutations=mutations)

def callback_fixture(root,ns):
    import m463_push_ppo_train as t
    # Host-only isolated dependency injection. Archived M30 rows exercise the
    # actual projected callback, old checker and epoch audit unchanged.
    # IARL zeros intentionally produce EXPOSURE_INCONCLUSIVE; NOT training data.
    old=t.ssrpc_read_json(root/t.PTR_CLEAR_LAT_PARENT/'report.json',t.H4X_SPEC['other_cap'])
    rows,epochs=old['clear_chunks'],old['clear_epochs']
    before=t.ptr_clear_read_ledgers(rows,epochs)
    a.req(len(before['checks'])==35,'LEGACY_GATE_COUNT')
    box={'j':0,'projection_calls':0,'persist_calls':0}
    def fake_project(state,jax,np,*,reset=False):
        a.req(state.info['iarl_active'].shape==(1,8192),'CALLBACK_FAKE_SHAPE');box['projection_calls']+=1
    # Copy projected namespace and recompile its single callback definition
    # into it; do not patch historical module or production namespace.
    # Use exact code object with a private globals dict (no re-exec worker).
    import types
    private=dict(ns)
    private.update(ptr_clear_lat_project_state=fake_project,
        ptr_clear_lat_counters=lambda state,jax,np,optax,j,replicated:dict(t.ptr_clear_lat_expected_counters(j),training_schema='HOST_FIXTURE'),
        ptr_pending=lambda env,jax,np:rows[box['j']]['clear_after'],
        ptr_clear_pending_snapshot=lambda info,jax,np:epochs[box['j']//4]['pending'])
    fn=types.FunctionType(ns['ptr_clear_lat_chunk_callback'].__code__,private)
    jax=SimpleNamespace(device_get=lambda x:x,tree_util=SimpleNamespace(tree_leaves=lambda state:[np.asarray(0,np.float32)]))
    monitor=SimpleNamespace(snapshot=lambda:rows[box['j']]['gpu'])
    report={}
    def persist():box['persist_calls']+=1
    cb=fn(jax,np,None,monitor,report,persist)
    for j,r in enumerate(rows):
        box['j']=j;n=r['rollouts']
        active=np.zeros((1,8192),np.int32);active[0,:r['dcr_after']]=1
        env=SimpleNamespace(info={'r12_active':active,'iarl_active':np.zeros((1,8192),np.int32)})
        z={k:0. for k in ledger.names()}
        z.update(iarl_committed=float(n),iarl_base_sum=r['clear']['delivered_sum'],
                 iarl_final_sum=r['clear']['delivered_sum'],iarl_base_abs_sum=r['clear']['delivered_abs_sum'],
                 iarl_final_abs_sum=r['clear']['delivered_abs_sum'])
        metrics={k:np.asarray(v/n,np.float64) for k,v in r['broad'].items()}
        metrics.update({'r12_'+k:np.asarray(v,np.float64) for k,v in r['dcr'].items()})
        metrics.update({'ptr_'+k:np.asarray(v,np.float64) for k,v in r['clear'].items()})
        metrics.update({k:np.asarray(v,np.float64) for k,v in z.items()})
        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)
        cb(j%4+1,object(),env,metrics)
    out=ledger.exposure(report['clear_chunks'],report['clear_epochs'])
    a.req(len(out['checks'])==64 and all(out['checks'][k]==v for k,v in before['checks'].items()) and out['totals']==before['totals']
          and out['halves']==before['halves'] and out['decision']=='EXPOSURE_INCONCLUSIVE'
          and out['checks']['iarl_eligible_total'] is False and box['projection_calls']==8
          and len(report['clear_epochs'])==2,'CALLBACK_RECONCILIATION')
    bad=copy.deepcopy(report['clear_epochs']);bad[0]['iarl_closed']=1
    reject=rejection(lambda:ledger.exposure(report['clear_chunks'],bad),'epoch_reset')
    return dict(chunks=8,epochs=2,legacy_checks=35,exposure_checks=len(out['checks']),legacy_totals_exact=True,
                zero_iarl_decision=out['decision'],projection_calls=box['projection_calls'],
                persist_calls=box['persist_calls'],mutation=reject,synthetic_counter_gpu_projection=True)

def main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser()
    p.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();root=a.ROOT
    a.req(t.ssrpc_static_no_native() and t.ptr_head(root)==args.expected_head
          and a.git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/b1-hardware-scaled'
          and not a.git(root,'status','--porcelain','--untracked-files=no'),'QUAL_HEAD')
    a.req(a.git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').strip()==b'e09c35a82f06a97fe5406ba36bb3fd9664913583','ROOT_UNCHANGED')
    core=a.core_evidence(root)
    a.req(a.R2B_ACCEPTANCE is None,'QUAL_RUNTIME_MUST_HELD')
    holds=[rejection(lambda:rt.authorization(root),'authorization_held'),
           rejection(lambda:rt.constructor_admission(None,None),'constructor_held')]
    # Exact old runtime preflight, no native imports.
    t.ptr_clear_bootstrap(args);a.req(t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'BOOT')
    parent=rt.parent_evidence(root)
    a.req(parent['parent_pins'][t.PTR_CLEAR_FULL]==c.PARENT_SHA,'PARENT')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    a.req(a.git(upstream,'rev-parse','HEAD').decode().strip()==t.PIN and not a.git(upstream,'status','--porcelain'),'PLAYGROUND_PIN')
    a.pin(upstream/'mujoco_playground/_src/locomotion/g1/joystick.py',core['joystick_sha256'])
    spec=PathFinder.find_spec('brax',sys.path);a.req(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=rt.generated_source(raw)
    a.req(original==b.PINNED_SHA and a.sha(raw)==original,'BRAX_SHA')
    a.req(generated.count('generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)')==1
          and 'from research.active_recovery.ledger import reduce' in generated
          and "raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')" not in generated,'GENERATED_BINDING')
    ns,adapter=binding.build(root)
    a.req(len(adapter)==6 and ns['ptr_clear_lat_worker'] is not t.ptr_clear_lat_worker
          and ns['ptr_clear_lat_validate_inputs'] is rt.validate_inputs,'ADAPTER_INVENTORY')
    sources=a.source_identity(root)
    for path in sources:
        if path.startswith('research/active_recovery/') and path.endswith('.py'):compile((root/path).read_bytes(),path,'exec')
    subprocess.run(['bash','-n',str(root/a.LAUNCHER)],check=True,timeout=30)
    # Raw static footprint only; actual GPU compilation/memory still untested.
    widths=sum(int(np.prod(s)) for s in c.WITNESS.values())+len(c.OUTPUT)+len(c.INTS)+len(c.FLOATS)+8
    reducer=reducer_fixture(root);print('IARL_BINDING_REDUCER',json.dumps(reducer,sort_keys=True),flush=True)
    callback=callback_fixture(root,ns);print('IARL_BINDING_CALLBACK',json.dumps(callback,sort_keys=True),flush=True)
    a.req(t.ssrpc_static_no_native(),'NATIVE_IMPORT_END')
    report=dict(status='FOCUSED_BINDING_PASS',source_head=args.expected_head,sources=sources,
         source_sha256=a.sha(a.canon(sources).encode()),generated_sha256=a.sha(generated.encode()),
         adapter=adapter,adapter_sha256=a.sha(a.canon(adapter).encode()),held_generated_sha256=a.HELD_SHA,
         parent_sha256=c.PARENT_SHA,core_report_sha256=a.R2A_PINS['m470_h4_m37_iarl_host_v1_r1.json'],
         brax_sha256=original,hold_cases=holds,reducer=reducer,callback=callback,
         raw_extra_scalar_width=widths,raw_extra_bytes_per_rollout=widths*262144*4,
         runtime_held=True,typed_runtime_restore_verified=False,cuda_resource_verified=False,
         zero_native_execution=True,promotion_authorized=False)
    data=(a.canon(report)+'\n').encode()
    a.req(len(data)<=65536,'REPORT_CAP')
    with (root/a.QUAL).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    print('IARL_V1_FOCUSED_BINDING_PASS '+a.sha(data),flush=True)


# R3-R1: qualification of the changed constructor path only.
R3_FAILED_HEAD='42decf6d883e298eb3ed8eb5408b539a9a295d82'
R3_CLOSED_HEAD='911c87623eba5b7177db6e489644048118b4a593'
R3_REPAIR_HEAD='afb532bb8c8eec0aab9f5688e872f211911f2c85'
R3_HOST_OUT=Path('m463_runs/m470_h4_m37_iarl_constructor_v1.json')
R3_HOST_LAUNCHER='m463_iarl_constructor_host_launcher.sh'
R3_OUTER={
 'm470_h4_m37_iarl_v1_outer.log':'e0cc2d0546a73dcd6884e30d8b1f80e08b79dae01417cb3db226845d2cbc0a4c',
 'm470_h4_m37_iarl_v1_outer.receipt.json':'20c1b925a504bfc7ddf9f8c18b971e620349da5e410e351998811ac8881cba1f'}
R3_INNER={
 'attempt.json':(728,'32d6db254b629cd0dcf60399ce984a57dba456f1f6399f6ecfdffca840a1e9a7'),
 'attempt_result.json':(794,'adeb4957d3d6fe53681f7ca7de67a1f7a4b7a660d2ce5ddb046442ee527db042'),
 'supervisor.failed.json':(794,'adeb4957d3d6fe53681f7ca7de67a1f7a4b7a660d2ce5ddb046442ee527db042'),
 'worker.log':(2065,'330a2276c655dae4a845524a1034dacdc9fe039b12c535926195c84892d93b35'),
 'worker.started.json':(653,'27111a6071006ff11c7a07b2a9162a52f3d20579dfe1f118b8f9c477537e8cdd')}

def stopped_evidence(root):
    for n,h in R3_OUTER.items():a.pin(root/'m463_runs'/n,h)
    o=a.read(root/'m463_runs/m470_h4_m37_iarl_v1_outer.receipt.json')
    a.req(o==dict(authorization_head=R3_FAILED_HEAD,outer_log_sha256=R3_OUTER['m470_h4_m37_iarl_v1_outer.log'],
        outer_rc=1,promotion_authorized=False,status='STOP',stored_log_bytes=4906,tee_rc=0),'R3_STOP_OUTER')
    out=root/a.OLD_OUT
    a.req(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(R3_INNER),'R3_STOP_INVENTORY')
    for n,(size,h) in R3_INNER.items():
        a.pin(out/n,h);a.req((out/n).stat().st_size==size,'R3_STOP_SIZE')
    s=a.read(out/'supervisor.failed.json')
    marker=a.git(root,'show',R3_FAILED_HEAD+':G1_RESEARCH_RULES.md').splitlines()[-1]
    a.req(marker.startswith(b'H4IARL_V1_GO: '),'R3_STOP_MARKER')
    auth=json.loads(marker.split(b': ',1)[1])
    a.req(s['status']=='STOP' and s['producer_rc']==1 and s['reader_rc'] is None
        and s['authorization']==auth and s['promotion_authorized'] is False
        and s['error']=="RuntimeError('M470_H4M12_PTR_R12_RED_PRODUCER_RC')",'R3_STOP_SUPERVISOR')
    a.req(a.git(root,'diff','--name-only',R3_FAILED_HEAD,R3_CLOSED_HEAD).splitlines()==[b'G1_RESEARCH_RULES.md']
        and a.git(root,'rev-parse',R3_CLOSED_HEAD+'^').decode().strip()==R3_FAILED_HEAD
        and a.git(root,'show',R3_CLOSED_HEAD+':G1_RESEARCH_RULES.md')==
            a.git(root,'show',R3_FAILED_HEAD+':G1_RESEARCH_RULES.md')[:-len(marker)-1],'R3_CLOSURE')
    return dict(outer=R3_OUTER,inner={n:h for n,(_,h) in R3_INNER.items()},producer_rc=1,reader_rc=None)

def constructor_claim_fixture(root):
    """Execute actual IARL class and exact legacy constructor ASTs against a fake native base.
    No native imports or actual simulator construction.
    """
    import sys,types
    from unittest.mock import patch as mock
    from types import SimpleNamespace as S
    import m463_push_ppo_train as t
    source=rt.constructor_source(root)
    defs=rt.constructor_definitions(source)
    tree=ast.parse(source)
    stage_nodes=[n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(v,ast.Name) and v.id=='STAGES' for v in n.targets)]
    a.req(len(stage_nodes)==1,'CONSTRUCTOR_FIXTURE_STAGES')
    stages=ast.literal_eval(stage_nodes[0])
    native=[]; reserved=[]
    class Base:
        def __init__(self,*,task,config):
            native.append((self,task,config))
    legacy=types.ModuleType('m463_coverage_env')
    legacy.__file__=str(root/'m463_coverage_env.py')
    legacy.__dict__.update(joystick=S(Joystick=Base),STAGES=stages)
    # Preserve the real base expressions and source locations; keep only the
    # constructor methods actually used by the correction. Intermediate
    # classes are shells with the real inheritance chain.
    for name in ('CoverageJoystick','PTRHeldCoverageJoystick','PTRRedHeldCoverageJoystick','PTRClearHeldCoverageJoystick'):
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name]
        a.req(len(nodes)==1,'CONSTRUCTOR_FIXTURE_CLASS '+name)
        node=copy.deepcopy(nodes[0])
        node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'] if name in defs else [ast.Pass()]
        a.req(len(node.body)==1,'CONSTRUCTOR_FIXTURE_METHOD '+name)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),legacy.__file__,'exec'),vars(legacy))
    module=types.ModuleType('research.active_recovery.env')
    module.__file__=str(root/'research/active_recovery/env.py')
    module.__dict__.update(PTRClearHeldCoverageJoystick=legacy.PTRClearHeldCoverageJoystick,initialize_iarl=rt.initialize_iarl)
    env_tree=ast.parse(Path(module.__file__).read_text())
    classes=[n for n in env_tree.body if isinstance(n,ast.ClassDef) and n.name=='IARLHeldCoverageJoystick']
    a.req(len(classes)==1,'CONSTRUCTOR_FIXTURE_IARL_CLASS')
    exec(compile(ast.Module(body=classes,type_ignores=[]),module.__file__,'exec'),vars(module))
    IARL=module.IARLHeldCoverageJoystick
    class Wrong(IARL):pass
    cfg=S(push_config=S(enable=False),reward_config=S(scales={str(i):0 for i in range(24)}),
          episode_length=1000,ctrl_dt=.02,action_repeat=1)
    auth={'id':'fixture-only'}
    ns=vars(legacy);before_ns=dict(ns)
    init=rt.project_constructors(defs,ns,legacy.CoverageJoystick,rt.constructor_admission)
    def reservation(root,out,authorization,*,require_worker):
        a.req(require_worker and authorization==auth,'CONSTRUCTOR_FIXTURE_RESERVATION')
        reserved.append((root,out))
    def context(config=cfg):
        return dict(root=root,out=root/'fixture-only',auth=auth,config=config,environment=None,callbacks=None)
    rejected_cases=[]
    def rejected(name,fn,label):
        before=(len(native),len(reserved))
        try:fn()
        except RuntimeError as exc:
            a.req(str(exc).startswith(label),'CONSTRUCTOR_FIXTURE_REASON '+str(exc))
        else:raise RuntimeError('CONSTRUCTOR_FIXTURE_ACCEPTED '+label)
        a.req(before==(len(native),len(reserved)),'CONSTRUCTOR_FIXTURE_SIDE_EFFECT')
        rejected_cases.append(name)
    original_claim=t.ptr_r12_red_environment_claim
    with mock.dict(sys.modules,{'research.active_recovery.env':module,'m463_coverage_env':legacy}), \
            mock.object(rt,'reservation',side_effect=reservation),mock.object(rt,'_CONTEXT',None):
        rejected('runtime_held',lambda:rt.authorization(root),'IARL_R3_R1_RUNTIME_HELD')
        rejected('no_context',lambda:IARL(config=cfg),'IARL_V1_RUNTIME_HELD')
        rt._CONTEXT=context()
        # The failed, unprojected route is witnessed before the corrected path.
        with mock.object(t,'ptr_r12_red_environment_claim',side_effect=RuntimeError('fixture legacy RED claim')) as old_claim:
            rejected('legacy_route',lambda:legacy.PTRRedHeldCoverageJoystick.__init__(IARL.__new__(IARL),arm='ctrl',config=cfg),'fixture legacy RED claim')
            a.req(old_claim.call_count==1,'CONSTRUCTOR_FIXTURE_LEGACY_ROUTE')
            with mock.object(rt,'authorization',return_value=auth):
                rejected('wrong_type',lambda:Wrong(config=cfg),'IARL_CONSTRUCTOR')
                rejected('wrong_config',lambda:IARL(config=S(**vars(cfg))),'IARL_CONSTRUCTOR')
                rejected('wrong_arm',lambda:init(IARL.__new__(IARL),arm='cand',config=cfg),'IARL_CONSTRUCTOR')
                with mock.object(rt,'authorization',return_value={'id':'wrong'}):
                    rejected('wrong_authorization',lambda:IARL(config=cfg),'IARL_CONSTRUCTOR')
                with mock.object(rt,'reservation',side_effect=RuntimeError('fixture reservation denial')):
                    rejected('reservation_denied',lambda:IARL(config=cfg),'fixture reservation denial')
                instance=rt.make_environment(cfg)
                a.req(rt._CONTEXT['environment'] is instance and native==[(instance,'flat_terrain',cfg)]
                    and reserved==[(root,root/'fixture-only')]
                    and instance._r12 is True and instance._r12_red_timing is True
                    and instance._h4_arm=='control' and instance._m463_stage=='easy_repeat_support'
                    and (instance._m463_min_mag,instance._m463_max_mag,instance._m463_repeat_probability)
                        ==stages['easy_repeat_support'] and old_claim.call_count==1,'CONSTRUCTOR_FIXTURE_ROUTE')
                rejected('duplicate',lambda:IARL(config=cfg),'IARL_CONSTRUCTOR')
    changed=dict(defs)
    changed['CoverageJoystick']=changed['CoverageJoystick'].replace(
        'ptr_r12_red_environment_claim(self,config)','ptr_r12_red_environment_claim(self, config)',1)
    rejected('mutated_anchor',lambda:rt.project_constructors(changed,ns,legacy.CoverageJoystick,rt.constructor_admission),'IARL_ADAPTER_ANCHOR')
    a.req(ns.keys()==before_ns.keys() and all(ns[k] is v for k,v in before_ns.items())
          and t.ptr_r12_red_environment_claim is original_claim and rt._CONTEXT is None
          and t.ssrpc_static_no_native(),'CONSTRUCTOR_FIXTURE_NO_GLOBAL_MUTATION')
    return dict(status='FOCUSED_CONSTRUCTOR_PASS',coverage_blob=rt.COVERAGE_BLOB,
        constructor_sha256={k:a.sha(v.encode()) for k,v in defs.items()},
        positive=1,rejected=len(rejected_cases),rejected_cases=rejected_cases,
        actual_iarl_class_ast=True,legacy_claim_witness=True,native_simulation=False,
        optimizer_updates=0,promotion_authorized=False)

def constructor_main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser()
    p.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();root=a.ROOT
    a.req(t.ssrpc_static_no_native() and t.ptr_head(root)==args.expected_head
          and a.git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/b1-hardware-scaled'
          and not a.git(root,'status','--porcelain','--untracked-files=no'),'R3_QUAL_HEAD')
    a.req(a.git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').strip()==b'e09c35a82f06a97fe5406ba36bb3fd9664913583','R3_ROOT_CLOSED')
    a.req(not __import__('re').findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',(root/'G1_RESEARCH_RULES.md').read_bytes()),'R3_NO_MARKER')
    stop=stopped_evidence(root)
    # Re-admit immutable evidence against the exact failed source snapshot,
    # not against changed working bytes; independently verify every current
    # tracked source and the complete allowed correction set.
    core=a.core_evidence(root,source_ref=R3_FAILED_HEAD)
    prior=a.binding_acceptance(root,source_ref=R3_FAILED_HEAD)
    sources=a.source_identity(root)
    changed={n for n in sources if (root/n).read_bytes()!=a.git(root,'show',R3_FAILED_HEAD+':'+n)}
    permitted={'research/active_recovery/'+n+'.py' for n in ('acceptance','runtime','env','qualify')}
    a.req(changed==permitted,'R3_SOURCE_DIFF '+str(sorted(changed)))
    # Pin exact repair blobs without requiring the separate repair ref to
    # exist in the Owner's branch-only fetch history.
    repair_blobs={'research/active_recovery/runtime.py':'c2705e288090b50cf7378583b47f07706a5d5694',
                  'research/active_recovery/env.py':'758697d49cc06cdd064d2a2c1526763f76813182'}
    for n,blob in repair_blobs.items():
        a.req(a.git(root,'rev-parse','HEAD:'+n).decode().strip()==blob,'R3_REPAIR_PIN '+n)
    lp=root/R3_HOST_LAUNCHER
    a.req(lp.is_file() and not lp.is_symlink() and lp.read_bytes()==a.git(root,'show','HEAD:'+R3_HOST_LAUNCHER),'R3_HOST_LAUNCHER')
    sources[R3_HOST_LAUNCHER]=a.sha(lp.read_bytes())
    for n in sources:
        if n.endswith('.py') and n.startswith('research/active_recovery/'):compile((root/n).read_bytes(),n,'exec')
    subprocess.run(['bash','-n',str(lp)],check=True,timeout=30)
    t.ptr_clear_bootstrap(args);a.req(t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'R3_BOOT')
    parent=rt.parent_evidence(root)
    a.req(parent['parent_pins'][t.PTR_CLEAR_FULL]==c.PARENT_SHA,'R3_PARENT')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    a.req(a.git(upstream,'rev-parse','HEAD').decode().strip()==t.PIN and not a.git(upstream,'status','--porcelain'),'R3_PLAYGROUND')
    a.pin(upstream/'mujoco_playground/_src/locomotion/g1/joystick.py',core['joystick_sha256'])
    spec=PathFinder.find_spec('brax',sys.path);a.req(spec is not None and spec.origin is not None,'R3_BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=rt.generated_source(raw)
    a.req(original==b.PINNED_SHA and a.sha(raw)==original and a.sha(generated.encode())==prior['generated_sha256'],'R3_GENERATED_IDENTITY')
    _,adapter=binding.build(root)
    a.req(adapter==prior['adapter'] and a.sha(a.canon(adapter).encode())==prior['adapter_sha256'],'R3_ADAPTER_IDENTITY')
    result=constructor_claim_fixture(root)
    a.req(result['positive']==1 and result['rejected']==10 and t.ssrpc_static_no_native(),'R3_FIXTURE_INVENTORY')
    try:a.authorization(root)
    except RuntimeError as exc:a.req(str(exc)=='IARL_R3_R1_RUNTIME_HELD','R3_ACCEPTANCE_HOLD')
    else:raise RuntimeError('IARL_R3_ACCEPTANCE_NOT_HELD')
    report=dict(status='FOCUSED_CONSTRUCTOR_PASS',source_head=args.expected_head,sources=sources,
        source_sha256=a.sha(a.canon(sources).encode()),changed_sources=sorted(changed),
        prior_r2a_report_sha256=a.R2A_PINS['m470_h4_m37_iarl_host_v1_r1.json'],
        prior_r2b_report_sha256=a.R2B_ACCEPTANCE['report_sha256'],stop=stop,fixture=result,
        generated_sha256=prior['generated_sha256'],adapter_sha256=prior['adapter_sha256'],
        parent_sha256=c.PARENT_SHA,brax_sha256=original,zero_native_execution=True,
        typed_runtime_restore_verified=False,cuda_resource_verified=False,
        runtime_held=True,promotion_authorized=False)
    data=(a.canon(report)+'\n').encode()
    a.req(len(data)<=65536,'R3_REPORT_CAP')
    with (root/R3_HOST_OUT).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    print('IARL_R3_R1_FOCUSED_CONSTRUCTOR_PASS '+a.sha(data),flush=True)

if __name__=='__main__':
    raise SystemExit('Historical R2B entry disabled after consumed R3; use the distinct constructor host launcher.')
