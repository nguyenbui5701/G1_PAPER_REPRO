"""Focused production binding qualification. No native import, simulator or SGD.
R4 fixtures are admitted by exact bytes and not executed again."""
import argparse,ast,copy,json,os,subprocess,sys,types
from pathlib import Path
from types import SimpleNamespace as S
from importlib.machinery import PathFinder
from unittest.mock import patch as mock
import numpy as np
from . import acceptance as a,runtime as rt,binding,ledger,config as c
from .state import initial
from .admission import initialize_v2,constructor_projection
from ..runtime import constructor_source,constructor_definitions

def reject(fn,prefix):
    try:fn()
    except RuntimeError as e:
        a.req(str(e).startswith(prefix),'IARL2_QUAL_REJECTION '+str(e))
        return
    raise RuntimeError('IARL2_QUAL_ACCEPTED '+prefix)

def constructor_fixture(root):
    """Actual V2 class AST and isolated original RED constructor against inert base.
    Mock auth/reservation ONLY; no real native base or authorization creation.
    """
    source=constructor_source(root);defs=constructor_definitions(source);tree=ast.parse(source)
    stage=[n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='STAGES' for v in n.targets)]
    a.req(len(stage)==1,'IARL2_FIXTURE_STAGES')
    native=[]
    class Base:
        def __init__(self,*,task,config):native.append((self,task,config))
    legacy=types.ModuleType('m463_coverage_env');legacy.__file__=str(root/'m463_coverage_env.py')
    legacy.__dict__.update(joystick=S(Joystick=Base),STAGES=ast.literal_eval(stage[0]))
    for name in ('CoverageJoystick','PTRHeldCoverageJoystick','PTRRedHeldCoverageJoystick','PTRClearHeldCoverageJoystick'):
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name]
        a.req(len(nodes)==1,'IARL2_FIXTURE_CLASS')
        node=copy.deepcopy(nodes[0]);node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'] if name in defs else [ast.Pass()]
        a.req(len(node.body)==1,'IARL2_FIXTURE_METHOD')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),legacy.__file__,'exec'),vars(legacy))
    module=types.ModuleType('research.active_recovery.v2.env');module.__file__=str(root/'research/active_recovery/v2/env.py')
    module.__dict__.update(PTRClearHeldCoverageJoystick=legacy.PTRClearHeldCoverageJoystick,initialize_v2=initialize_v2)
    envtree=ast.parse(Path(module.__file__).read_bytes());nodes=[n for n in envtree.body if isinstance(n,ast.ClassDef) and n.name=='IARLV2HeldCoverageJoystick']
    a.req(len(nodes)==1,'IARL2_FIXTURE_V2_CLASS')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),module.__file__,'exec'),vars(module))
    V2=module.IARLV2HeldCoverageJoystick
    class Wrong(V2):pass
    cfg=S(push_config=S(enable=False),reward_config=S(scales={str(i):0 for i in range(24)}),episode_length=1000,ctrl_dt=.02,action_repeat=1)
    fake={'id':'fixture-only'};before=dict(vars(legacy));neg=[]
    init=constructor_projection(root,vars(legacy),legacy.CoverageJoystick)
    def context():return dict(root=root,out=root/'fixture-only',auth=fake.copy(),config=cfg,environment=None,callbacks=None)
    def reject_case(name,fn,prefix):
        n=len(native);reject(fn,prefix);a.req(len(native)==n,'IARL2_FIXTURE_NATIVE_SIDE_EFFECT');neg.append(name)
    with mock.dict(sys.modules,{'research.active_recovery.v2.env':module,'m463_coverage_env':legacy}), mock.object(rt,'_CONTEXT',None), mock.object(rt,'authorization',return_value=fake), mock.object(rt,'reservation') as reservation:
        reject_case('no_context',lambda:V2(config=cfg),'IARL_V2_RUNTIME_HELD')
        rt._CONTEXT=context()
        reject_case('wrong_type',lambda:Wrong(config=cfg),'IARL2_CONSTRUCTOR_TYPE')
        reject_case('wrong_config',lambda:V2(config=S(**vars(cfg))),'IARL_CONSTRUCTOR')
        reject_case('wrong_arm',lambda:init(V2.__new__(V2),arm='cand',config=cfg),'IARL_CONSTRUCTOR')
        with mock.object(rt,'authorization',return_value={'id':'wrong'}):
            reject_case('wrong_authorization',lambda:V2(config=cfg),'IARL_CONTEXT_AUTH')
        instance=rt.make_environment(cfg)
        a.req(type(instance) is V2 and rt._CONTEXT['environment'] is instance and native==[(instance,'flat_terrain',cfg)]
              and instance._r12 is True and instance._r12_red_timing is True and instance._h4_arm=='control'
              and instance._m463_stage=='easy_repeat_support','IARL2_FIXTURE_NATIVE_ROUTE')
        reject_case('duplicate',lambda:V2(config=cfg),'IARL_CONSTRUCTOR')
        a.req(reservation.call_count>0,'IARL2_FIXTURE_RESERVATION')
    a.req(rt._CONTEXT is None and len(neg)==6 and vars(legacy).keys()==before.keys()
          and all(vars(legacy)[k] is v for k,v in before.items()),'IARL2_FIXTURE_GLOBALS')
    return dict(positive=1,negative=len(neg),negative_cases=neg,fake_native_calls=len(native),actual_class_ast=True)

def callback_fixture(root,ns):
    import m463_push_ppo_train as t
    # Reuse the immutable M30 archive for legacy checks. Only V2 callback
    # fields are synthetic; one pending chain per epoch is explicitly censored.
    old=t.ssrpc_read_json(root/t.PTR_CLEAR_LAT_PARENT/'report.json',t.H4X_SPEC['other_cap'])
    rows,epochs=old['clear_chunks'],old['clear_epochs'];baseline=t.ptr_clear_read_ledgers(rows,epochs)
    a.req(len(baseline['checks'])==35,'IARL2_LEGACY_GATE_COUNT')
    box={'j':0,'projection_calls':0,'persist_calls':0}
    def fake_project(state,jax,np,*,reset=False):
        a.req(state.info['iarl2_active'].shape==(1,8192),'IARL2_FAKE_PROJECT');box['projection_calls']+=1
    private=dict(ns)
    private.update(ptr_clear_lat_project_state=fake_project,
        ptr_clear_lat_counters=lambda state,jax,np,optax,j,replicated:dict(t.ptr_clear_lat_expected_counters(j),training_schema='HOST_FIXTURE'),
        ptr_pending=lambda env,jax,np:rows[box['j']]['clear_after'],
        ptr_clear_pending_snapshot=lambda info,jax,np:epochs[box['j']//4]['pending'])
    fn=types.FunctionType(ns['ptr_clear_lat_chunk_callback'].__code__,private)
    jax=S(device_get=lambda x:x,tree_util=S(tree_leaves=lambda state:[np.asarray(0,np.float32)]))
    monitor=S(snapshot=lambda:rows[box['j']]['gpu']);report={}
    def persist():box['persist_calls']+=1
    cb=fn(jax,np,None,monitor,report,persist)
    for j,r in enumerate(rows):
        box['j']=j;n=r['rollouts']
        dcr=np.zeros((1,8192),np.int32);dcr[0,:r['dcr_after']]=1
        carry=initial(np,(1,8192))
        for k,v in (('active',1),('opens',1),('age',25),('maxf',3)):carry[k][0,0]=v
        env=S(info={'r12_active':dcr,**{c.PREFIX+k:v for k,v in carry.items()}})
        z={k:0. for k in ledger.metric_names()}
        z.update(iarl2_committed=float(n),iarl2_base_sum=r['clear']['delivered_sum'],iarl2_final_sum=r['clear']['delivered_sum'],
                 iarl2_base_abs_sum=r['clear']['delivered_abs_sum'],iarl2_final_abs_sum=r['clear']['delivered_abs_sum'])
        if j%4==0:z.update(iarl2_open=1.,iarl2_open_noevent=1.,iarl2_open_reason_1=1.,iarl2_open_motion_0=1.,iarl2_pending_delta=1.)
        metrics={k:np.asarray(v/n,np.float64) for k,v in r['broad'].items()}
        metrics.update({'r12_'+k:np.asarray(v,np.float64) for k,v in r['dcr'].items()})
        metrics.update({'ptr_'+k:np.asarray(v,np.float64) for k,v in r['clear'].items()})
        metrics.update({k:np.asarray(v,np.float64) for k,v in z.items()})
        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)
        cb(j%4+1,object(),env,metrics)
    rr,ee=report['clear_chunks'],report['clear_epochs']
    # Use same independent reader exposure entry, not a mock implementation.
    result=ns['ptr_clear_lat_read_ledgers'](rr,ee)
    a.req(len(result['checks'])==78 and all(result['checks'][k]==v for k,v in baseline['checks'].items())
          and result['totals']==baseline['totals'] and result['halves']==baseline['halves']
          and result['decision']=='EXPOSURE_INCONCLUSIVE' and not result['checks']['iarl2_eligible_total']
          and [e['iarl2_closed'] for e in ee]==[1,1] and all(e['iarl2_epoch_max_streak_3']==1 and e['iarl2_epoch_age_25']==1 for e in ee)
          and box['projection_calls']==8 and len(rr)==8 and len(ee)==2,'IARL2_CALLBACK_RECONCILIATION')
    mutations=[]
    for key,prefix in (('iarl2_closed','IARL2_EPOCH_CLOSE'),('iarl2_epoch_max_streak_3','IARL2_EPOCH_CENSOR'),('iarl2_epoch_age_50','IARL2_EPOCH_CENSOR')):
        bad=copy.deepcopy(ee);bad[0][key]+=2
        reject(lambda:ns['ptr_clear_lat_read_ledgers'](rr,bad),prefix);mutations.append(key)
    bad=copy.deepcopy(rr);del bad[0]['iarl2']['iarl2_net']
    reject(lambda:ns['ptr_clear_lat_read_ledgers'](bad,ee),'IARL2_LEDGER_SCHEMA');mutations.append('missing_metric')
    return dict(chunks=8,epochs=2,metric_keys=411,legacy_checks=35,exposure_checks=78,legacy_totals_exact=True,
                zero_exposure_decision=result['decision'],projection_calls=box['projection_calls'],persist_calls=box['persist_calls'],
                pending_epoch_closures=[1,1],mutations=mutations,synthetic_counter_gpu_projection=True)

def main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();root=a.ROOT
    a.req(t.ssrpc_static_no_native() and t.ptr_head(root)==args.expected_head
          and a.git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/b1-hardware-scaled'
          and not a.git(root,'status','--porcelain','--untracked-files=no'),'IARL2_QUAL_HEAD')
    a.req(a.git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').strip()==b'e09c35a82f06a97fe5406ba36bb3fd9664913583'
          and a.BINDING_ACCEPTANCE is None,'IARL2_QUAL_HOLD')
    core=a.r4_evidence(root)
    reject(lambda:rt.authorization(root),'IARL_IARL2_R5A_RUNTIME_HELD')
    reject(lambda:rt.constructor_admission(None,None),'IARL_V2_RUNTIME_HELD')
    reject(lambda:rt.generated_guard(None,None,None,None,None,None),'IARL_IARL2_R5A_RUNTIME_HELD')
    t.ptr_clear_bootstrap(args);a.req(t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'IARL2_BOOT')
    parent=rt.parent_evidence(root);a.req(parent['parent_pins'][t.PTR_CLEAR_FULL]==c.PARENT_SHA,'IARL2_PARENT')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    a.req(a.git(upstream,'rev-parse','HEAD').decode().strip()==t.PIN and not a.git(upstream,'status','--porcelain'),'IARL2_PLAYGROUND_PIN')
    a.pin(upstream/'mujoco_playground/_src/locomotion/g1/joystick.py',core['joystick_sha256'])
    spec=PathFinder.find_spec('brax',sys.path);a.req(spec is not None and spec.origin is not None,'IARL2_BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=rt.generated_source(raw)
    a.req(original==b.PINNED_SHA==core['brax_sha256'] and a.sha(raw)==original and
        generated.count('generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)')==1
        and 'from research.active_recovery.v2.instrumentation import actual_batch,reduce' in generated
        and "raise RuntimeError('IARL_V2_GENERATED_EXECUTION_HOLD')" not in generated,'IARL2_GENERATED')
    ns,adapter=binding.build(root)
    a.req(len(adapter)==6 and ns['ptr_clear_lat_worker'] is not t.ptr_clear_lat_worker
          and ns['ptr_clear_lat_read_ledgers'] is ledger.exposure,'IARL2_ADAPTER_INVENTORY')
    sources=a.source_identity(root)
    for path in sources:
        if path.startswith('research/active_recovery/') and path.endswith('.py'):compile((root/path).read_bytes(),path,'exec')
    for path in (a.LAUNCHER,a.QUAL_LAUNCHER):subprocess.run(['bash','-n',str(root/path)],check=True,timeout=30)
    constructor=constructor_fixture(root);print('IARL2_BINDING_CONSTRUCTOR',json.dumps(constructor,sort_keys=True),flush=True)
    callback=callback_fixture(root,ns);print('IARL2_BINDING_CALLBACK',json.dumps(callback,sort_keys=True),flush=True)
    a.req(t.ssrpc_static_no_native() and rt._CONTEXT is None,'IARL2_NATIVE_END')
    report=dict(status='FOCUSED_BINDING_PASS',source_head=args.expected_head,sources=sources,
         source_sha256=a.sha(a.canon(sources).encode()),generated_sha256=a.sha(generated.encode()),
         adapter=adapter,adapter_sha256=a.sha(a.canon(adapter).encode()),held_generated_sha256=a.HELD_SHA,
         parent_sha256=c.PARENT_SHA,core_report_sha256=a.R4_PINS[a.R4_REPORT],brax_sha256=original,
         hold_cases=['authorization','constructor','generated_guard'],constructor=constructor,callback=callback,
         raw_extra_scalar_width=c.scalar_equivalents(),raw_extra_bytes_per_rollout=c.scalar_equivalents()*262144*4,
         runtime_held=True,typed_runtime_restore_verified=False,cuda_resource_verified=False,
         zero_native_execution=True,zero_optimizer_updates=True,promotion_authorized=False)
    data=(a.canon(report)+'\n').encode();a.req(len(data)<=65536,'IARL2_REPORT_CAP')
    with (root/a.QUAL).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    print('IARL_V2_FOCUSED_BINDING_PASS '+a.sha(data),flush=True)
if __name__=='__main__':main()
