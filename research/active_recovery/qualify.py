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
if __name__=='__main__':main()


def constructor_claim_fixture(root):
    """Focused R3-R1 constructor path; actual pinned defs, fake native base.
    No JAX, MuJoCo, native construction, optimizer or runtime authorization.
    """
    import sys,types
    from unittest.mock import patch as mock
    from types import SimpleNamespace as S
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
    class Coverage(Base):pass
    class Red(Coverage):pass
    class Clear(Red):pass
    class IARL(Clear):pass
    class Wrong(IARL):pass
    module=types.ModuleType('research.active_recovery.env')
    module.IARLHeldCoverageJoystick=IARL
    cfg=S(push_config=S(enable=False),reward_config=S(scales={str(i):0 for i in range(24)}),
          episode_length=1000,ctrl_dt=.02,action_repeat=1)
    auth={'id':'fixture-only'}
    ns={'CoverageJoystick':Coverage,'STAGES':stages}
    init=rt.project_constructors(defs,ns,Coverage,rt.constructor_admission)
    IARL.__init__=lambda self,config: init(self,arm='ctrl',config=config)
    def reservation(root,out,authorization,*,require_worker):
        a.req(require_worker and authorization==auth,'CONSTRUCTOR_FIXTURE_RESERVATION')
        reserved.append((root,out))
    def context(config=cfg):
        return dict(root=root,out=root/'fixture-only',auth=auth,config=config,environment=None,callbacks=None)
    def rejected(fn,label):
        before=(len(native),len(reserved))
        try:fn()
        except RuntimeError as exc:
            a.req(str(exc).startswith(label),'CONSTRUCTOR_FIXTURE_REASON '+str(exc))
        else:raise RuntimeError('CONSTRUCTOR_FIXTURE_ACCEPTED '+label)
        a.req(before==(len(native),len(reserved)),'CONSTRUCTOR_FIXTURE_SIDE_EFFECT')
    with mock.dict(sys.modules,{'research.active_recovery.env':module}), \
            mock.object(rt,'authorization',return_value=auth), \
            mock.object(rt,'reservation',side_effect=reservation),mock.object(rt,'_CONTEXT',None):
        rejected(lambda:IARL(cfg),'IARL_V1_RUNTIME_HELD')
        rt._CONTEXT=context()
        rejected(lambda:Wrong(cfg),'IARL_CONSTRUCTOR')
        rejected(lambda:IARL(S(**vars(cfg))),'IARL_CONSTRUCTOR')
        rejected(lambda:init(IARL.__new__(IARL),arm='cand',config=cfg),'IARL_CONSTRUCTOR')
        with mock.object(rt,'authorization',return_value={'id':'wrong'}):
            rejected(lambda:IARL(cfg),'IARL_CONSTRUCTOR')
        with mock.object(rt,'reservation',side_effect=RuntimeError('fixture reservation denial')):
            rejected(lambda:IARL(cfg),'fixture reservation denial')
        instance=IARL(cfg)
        a.req(rt._CONTEXT['environment'] is instance and native==[(instance,'flat_terrain',cfg)]
            and reserved==[(root,root/'fixture-only')]
            and instance._r12 is True and instance._r12_red_timing is True
            and instance._h4_arm=='control' and instance._m463_stage=='easy_repeat_support'
            and (instance._m463_min_mag,instance._m463_max_mag,instance._m463_repeat_probability)
                ==stages['easy_repeat_support'],'CONSTRUCTOR_FIXTURE_ROUTE')
        rejected(lambda:IARL(cfg),'IARL_CONSTRUCTOR')
    changed=dict(defs)
    changed['CoverageJoystick']=changed['CoverageJoystick'].replace(
        'ptr_r12_red_environment_claim(self,config)','ptr_r12_red_environment_claim(self, config)',1)
    rejected(lambda:rt.project_constructors(changed,ns,Coverage,rt.constructor_admission),'IARL_ADAPTER_ANCHOR')
    a.req(ns=={'CoverageJoystick':Coverage,'STAGES':stages},'CONSTRUCTOR_FIXTURE_NO_GLOBAL_MUTATION')
    return dict(status='FOCUSED_CONSTRUCTOR_PASS',coverage_blob=rt.COVERAGE_BLOB,
        positive=1,rejected=8,native_simulation=False,optimizer_updates=0,promotion_authorized=False)
