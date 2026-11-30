"""Focused R5A binding qualification only; no R4 fixture rerun or native execution."""
import argparse,ast,copy,json,os,subprocess,sys,types
from pathlib import Path
from types import SimpleNamespace as S
from importlib.machinery import PathFinder
from unittest.mock import patch as mock
import numpy as np
from . import acceptance as a,runtime as rt,binding,ledger,config as c
from .state import initial
from .admission import bound_factory,initialize_v3
from ..runtime import constructor_source,constructor_definitions,project_constructors

def reject(fn,prefix):
    try:fn()
    except RuntimeError as e:
        a.req(str(e).startswith(prefix),'QUAL_REJECTION '+str(e))
        return
    raise RuntimeError('IARL3_QUAL_ACCEPTED '+prefix)

def constructor_fixture(root):
    """Use actual projected constructor and layout guard with inert base; no native calls."""
    source=constructor_source(root);defs=constructor_definitions(source);tree=ast.parse(source)
    stage=[n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='STAGES' for v in n.targets)]
    a.req(len(stage)==1,'STAGES')
    calls=[]
    model=S(nq=36,nv=35,njnt=30,nbody=31,ngeom=3,
        jnt_type=np.r_[0,np.full(29,3)],jnt_qposadr=np.r_[0,np.arange(7,36)],
        jnt_dofadr=np.r_[0,np.arange(6,35)],jnt_bodyid=np.r_[1,np.arange(2,31)],
        body_rootid=np.r_[0,np.ones(30,dtype=int)],geom_bodyid=np.asarray([1,2,0]),
        joint=lambda j:S(name='floating_base_joint'),body=lambda j:S(name='pelvis'),
        geom=lambda j:S(name=('left_foot','right_foot','floor')[j]))
    class Base:
        def __init__(self,*,task,config):
            calls.append((self,task,config))
            self._mj_model=model;self._left_foot_geom_id=0;self._right_foot_geom_id=1;self._floor_geom_id=2
    legacy=types.ModuleType('m463_coverage_env');legacy.__file__=str(root/'m463_coverage_env.py')
    legacy.__dict__.update(joystick=S(Joystick=Base),STAGES=ast.literal_eval(stage[0]))
    for name in ('CoverageJoystick','PTRHeldCoverageJoystick','PTRRedHeldCoverageJoystick','PTRClearHeldCoverageJoystick'):
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name]
        a.req(len(nodes)==1,'CLASS_'+name)
        node=copy.deepcopy(nodes[0]);node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'] if name in defs else [ast.Pass()]
        a.req(len(node.body)==1,'METHOD')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),legacy.__file__,'exec'),vars(legacy))
    V3=bound_factory()(legacy.PTRClearHeldCoverageJoystick,np,None)
    cfg=S(push_config=S(enable=False),reward_config=S(scales={str(i):0 for i in range(24)}),episode_length=1000,ctrl_dt=.02,action_repeat=1)
    fake={'id':'fixture-only'};neg=[]
    def context():return dict(root=root,out=root/'fixture-only',auth=fake.copy(),config=cfg,environment=None,callbacks=None,env_type=V3)
    def rc(name,fn,prefix,expected_calls=0):
        n=len(calls);reject(fn,prefix);a.req(len(calls)==n+expected_calls,'CONSTRUCTOR_SIDE_EFFECT');neg.append(name)
    with mock.dict(sys.modules,{'m463_coverage_env':legacy}),mock.object(rt,'_CONTEXT',None),mock.object(rt,'authorization',return_value=fake),mock.object(rt,'reservation') as reserve,mock.object(rt,'environment_class',return_value=V3):
        rc('no_context',lambda:V3(config=cfg),'IARL_V3_RUNTIME_HELD')
        rt._CONTEXT=context()
        class Wrong(V3):pass
        rc('wrong_type',lambda:Wrong(config=cfg),'IARL_V3_CONSTRUCTOR_TYPE')
        rc('wrong_config',lambda:V3(config=S(**vars(cfg))),'IARL_CONSTRUCTOR')
        with mock.object(rt,'authorization',return_value={'id':'wrong'}):
            rc('wrong_auth',lambda:V3(config=cfg),'IARL_CONTEXT_AUTH')
        # Exact projected M30 route, then layout binding.
        instance=rt.make_environment(cfg)
        a.req(type(instance) is V3 and rt._CONTEXT['environment'] is instance and calls==[(instance,'flat_terrain',cfg)]
              and instance._r12 is True and instance._r12_red_timing is True and instance._h4_arm=='control'
              and instance._iarl3_native_layout==(0,1,2),'CONSTRUCTOR_POSITIVE')
        rc('duplicate',lambda:V3(config=cfg),'IARL_CONSTRUCTOR')
        rt._CONTEXT=context();model.nv=34
        rc('bad_layout',lambda:rt.make_environment(cfg),'IARL3_ROOT_LAYOUT',expected_calls=1)
        a.req(reserve.call_count>0,'RESERVATION')
    a.req(rt._CONTEXT is None and len(neg)==6,'CONSTRUCTOR_RESULT')
    return dict(positive=1,negative=len(neg),negative_cases=neg,inert_base_calls=len(calls),actual_projected_constructor=True,native_layout_fixture=True)

def callback_fixture(root,ns):
    import m463_push_ppo_train as t
    old=t.ssrpc_read_json(root/t.PTR_CLEAR_LAT_PARENT/'report.json',t.H4X_SPEC['other_cap'])
    rows,epochs=old['clear_chunks'],old['clear_epochs'];baseline=t.ptr_clear_read_ledgers(rows,epochs)
    a.req(len(baseline['checks'])==35,'LEGACY_GATES')
    box={'j':0,'projection_calls':0,'persist_calls':0}
    def fake_project(state,jax,np,*,reset=False):
        a.req(state.info['iarl3_active'].shape==(1,8192),'PROJECT');box['projection_calls']+=1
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
    first_metrics=first_env=None
    for j,r in enumerate(rows):
        box['j']=j;n=r['rollouts']
        dcr=np.zeros((1,8192),np.int32);dcr[0,:r['dcr_after']]=1
        carry=initial(np,(1,8192))
        # Pending chain and step cycle cross chunks and close at epoch reset.
        for k,v in (('active',1),('opens',1),('age',25),('sole',1),('step_start',25)):carry[k][0,0]=v
        if j%4==3:
            carry['event_kind'][0,0]=1;carry['event_side'][0,0]=1
        env=S(info={'r12_active':dcr,**{c.PREFIX+k:v for k,v in carry.items()}})
        rolls=[]
        for k in range(n):
            z={key:0. for key in ledger.metric_names()}
            z.update(iarl3_committed=1.,iarl3_cycle_code_0=262144.)
            # Exact legacy sum across rollout fixture, no scientific inference.
            if k==0:
                z.update(iarl3_base_sum=r['clear']['delivered_sum'],iarl3_final_sum=r['clear']['delivered_sum'],
                         iarl3_base_abs_sum=r['clear']['delivered_abs_sum'],iarl3_final_abs_sum=r['clear']['delivered_abs_sum'])
            if k<2:
                z.update(iarl3_eligible=1.,iarl3_pred_unavailable=1.,iarl3_pred_unavailable_reason_1=1.,
                         iarl3_phase_0=1.,iarl3_mode_0=1.,iarl3_risk_0=1.,iarl3_reserve_bin_0=1.,
                         iarl3_assoc_0=1.,iarl3_motion_0=1.,iarl3_fmask_0=1.,iarl3_streak_0=1.,iarl3_cell_0_0=1.)
                for g in ('all','motion_0','phase_0'):
                    pre='iarl3_shadow_'+g+'_';v=(.2,.6)[k]
                    z[pre+'n']=1.;z[pre+'foot_dist_pre_min']=v;z[pre+'foot_dist_pre_max']=v;z[pre+'foot_dist_pre_value_sum']=v
            if j%4==0 and k==0:
                z.update(iarl3_open=1.,iarl3_open_noevent=1.,iarl3_open_reason_1=1.,iarl3_open_motion_0=1.,
                    iarl3_pending_delta=1.,iarl3_cycle_pending_delta=1.,iarl3_cycle_starts=1.,iarl3_cycle_code_1=1.,iarl3_cycle_code_0=262143.)
            if j%4==3 and k==n-1:
                z['iarl3_tail_started_0_1']=1.
                for age in ledger.TAIL_AGES:z[f'iarl3_tail_pending_delta_0_1_{age}']=1.
            rolls.append(z)
        metrics={k:np.asarray(v/n,np.float64) for k,v in r['broad'].items()}
        metrics.update({'r12_'+k:np.asarray(v,np.float64) for k,v in r['dcr'].items()})
        metrics.update({'ptr_'+k:np.asarray(v,np.float64) for k,v in r['clear'].items()})
        metrics.update({k:np.asarray([z[k] for z in rolls],np.float64) for k in ledger.metric_names()})
        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)
        if j==0:
            first_metrics=copy.deepcopy(metrics)
            first_env=copy.deepcopy(env)
        cb(j%4+1,object(),env,metrics)
    rr,ee=report['clear_chunks'],report['clear_epochs'];result=ns['ptr_clear_lat_read_ledgers'](rr,ee)
    pre='iarl3_shadow_all_foot_dist_pre_'
    a.req(len(result['checks'])==86 and all(result['checks'][k]==v for k,v in baseline['checks'].items())
        and result['totals']==baseline['totals'] and result['halves']==baseline['halves']
        and result['decision']=='EXPOSURE_INCONCLUSIVE' and result['iarl3'][pre+'min']==.2 and result['iarl3'][pre+'max']==.6
        and all(r['iarl3'][pre+'min']==.2 and r['iarl3'][pre+'max']==.6 for r in rr)
        and [e['iarl3_closed'] for e in ee]==[1,1] and [e['iarl3_cycle_closed'] for e in ee]==[1,1]
        and all(e['iarl3_epoch_tail_censored_0_1_100']==1 for e in ee)
        and box['projection_calls']==8 and len(rr)==8 and len(ee)==2,'CALLBACK_RECONCILIATION')
    mutations=[]
    for key in ('iarl3_closed','iarl3_cycle_closed','iarl3_epoch_tail_censored_0_1_50'):
        bad=copy.deepcopy(ee);bad[0][key]+=1
        reject(lambda:ns['ptr_clear_lat_read_ledgers'](rr,bad),'IARL3_');mutations.append(key)
    bad=copy.deepcopy(rr);del bad[0]['iarl3']['iarl3_net']
    reject(lambda:ns['ptr_clear_lat_read_ledgers'](bad,ee),'IARL3_');mutations.append('missing_metric')
    bad=copy.deepcopy(rr);bad[0]['iarl3'][pre+'min']=1.
    reject(lambda:ns['ptr_clear_lat_read_ledgers'](bad,ee),'IARL3_');mutations.append('bad_extrema')
    # Actual callback's scalar collapse must fail before append.
    box['j']=0
    fresh_report={};fresh_persists=[]
    fresh=fn(jax,np,None,monitor,fresh_report,lambda:fresh_persists.append(True))
    a.req(first_metrics is not None and first_env is not None
          and first_metrics['iarl3_committed'].shape==(rows[0]['rollouts'],),'FIRST_CHUNK_FIXTURE')
    bad=dict(first_metrics,iarl3_committed=np.asarray(4.,np.float64))
    reject(lambda:fresh(1,object(),first_env,bad),'IARL3_ROLLOUT_METRIC iarl3_committed')
    a.req(not fresh_report.get('clear_chunks') and not fresh_persists,'SCALAR_COLLAPSE_SIDE_EFFECT')
    mutations.append('scalar_collapse')
    return dict(chunks=8,epochs=2,metric_keys=len(ledger.metric_names()),legacy_checks=35,exposure_checks=86,
        legacy_totals_exact=True,zero_exposure_decision=result['decision'],projection_calls=box['projection_calls'],
        extrema=[.2,.6],epoch_chain_closures=[1,1],epoch_cycle_closures=[1,1],epoch_tail_censored=[1,1],mutations=mutations)

def main():
    import m463_push_ppo_train as t
    import m463_instrument_brax as b
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();root=a.ROOT
    a.req(t.ssrpc_static_no_native() and t.ptr_head(root)==args.expected_head
          and a.git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/b1-hardware-scaled'
          and not a.git(root,'status','--porcelain','--untracked-files=no'),'QUAL_HEAD')
    a.req(a.git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').strip()==b'e09c35a82f06a97fe5406ba36bb3fd9664913583'
          and a.BINDING_ACCEPTANCE is None,'QUAL_HOLD')
    core,supp=a.r4_evidence(root)
    reject(lambda:rt.authorization(root),'IARL_IARL3_R5A_RUNTIME_HELD')
    reject(lambda:rt.constructor_admission(None,None),'IARL_V3_RUNTIME_HELD')
    reject(lambda:rt.generated_guard(None,None,None,None,None,None),'IARL_IARL3_R5A_RUNTIME_HELD')
    t.ptr_clear_bootstrap(args);a.req(t.ssrpc_bootstrap_identity(root)==t.PTR_R8A_STATIC_BOOT,'BOOT')
    parent=rt.parent_evidence(root);a.req(parent['parent_pins'][t.PTR_CLEAR_FULL]==c.PARENT_SHA,'PARENT')
    upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    a.req(a.git(upstream,'rev-parse','HEAD').decode().strip()==t.PIN and not a.git(upstream,'status','--porcelain'),'PLAYGROUND_PIN')
    # Read-only byte admission, not rerunning R4B XML checks.
    for row in supp['upstream_files']:a.pin(upstream/row['path'],row['sha256'])
    spec=PathFinder.find_spec('brax',sys.path);a.req(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=rt.generated_source(raw)
    a.req(original==b.PINNED_SHA==core['brax_sha256'] and a.sha(raw)==original and
        generated.count('generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)')==1
        and 'reduced[k] = v' in generated and 'iarl_rollouts={k:metrics.pop(k)[0]' in generated
        and '{**metrics,**iarl_rollouts}' in generated and "raise RuntimeError('IARL_V3_GENERATED_EXECUTION_HOLD')" not in generated,'GENERATED')
    a.req(generated.index('r12_bad,iarl_derived=replay(')<generated.index('r12_valid=~jnp.any(r12_bad)')<
          generated.index('jax.lax.cond(r12_valid,r12_update,r12_reject,None)'),'PRE_SGD_GUARD')
    ns,adapter=binding.build(root)
    a.req(len(adapter)==6 and ns['ptr_clear_lat_worker'] is not t.ptr_clear_lat_worker
          and ns['ptr_clear_lat_read_ledgers'] is ledger.exposure,'ADAPTER_INVENTORY')
    sources=a.source_identity(root)
    for path in sources:
        if path.startswith('research/active_recovery/') and path.endswith('.py'):compile((root/path).read_bytes(),path,'exec')
    for path in (a.LAUNCHER,a.QUAL_LAUNCHER):subprocess.run(['bash','-n',str(root/path)],check=True,timeout=30)
    prior=a.previous_binding(root)
    a.req(adapter==prior['adapter'],'PREVIOUS_ADAPTER_UNCHANGED')
    constructor=prior['constructor'];callback=prior['callback']
    scope=rt.endpoint_scope_regression(generated)
    a.req(scope==a.SCOPE_REGRESSION,'SCOPE_REGRESSION')
    print('IARL3_SCOPE_REGRESSION',json.dumps(scope,sort_keys=True),flush=True)
    print('IARL3_PRIOR_BINDING_REUSED',a.PREVIOUS_BINDING_ACCEPTANCE['report_sha256'],flush=True)
    a.req(t.ssrpc_static_no_native() and rt._CONTEXT is None and c.scalar_equivalents()==124,'NATIVE_END')
    report=dict(status='FOCUSED_BINDING_PASS',source_head=args.expected_head,sources=sources,
         source_sha256=a.sha(a.canon(sources).encode()),generated_sha256=a.sha(generated.encode()),
         adapter=adapter,adapter_sha256=a.sha(a.canon(adapter).encode()),held_generated_sha256=a.HELD_SHA,
         parent_sha256=c.PARENT_SHA,brax_sha256=original,original_evidence_pins=a.PINS,
         hold_cases=['authorization','constructor','generated_guard'],constructor=constructor,callback=callback,
         scope_regression=scope,reused_binding_report_sha256=a.PREVIOUS_BINDING_ACCEPTANCE['report_sha256'],
         raw_extra_scalar_width=c.scalar_equivalents(),raw_extra_bytes_per_rollout=c.scalar_equivalents()*262144*4,
         runtime_held=True,typed_runtime_restore_verified=False,cuda_resource_verified=False,
         native_compiled_model_verified=False,terminal_native_root_endpoint_independent=False,
         zero_native_execution=True,zero_optimizer_updates=True,promotion_authorized=False)
    data=(a.canon(report)+'\n').encode();a.req(len(data)<=65536,'REPORT_CAP')
    with (root/a.QUAL).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    print('IARL_V3_FOCUSED_BINDING_PASS '+a.sha(data),flush=True)
if __name__=='__main__':main()
