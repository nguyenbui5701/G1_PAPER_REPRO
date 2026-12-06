"""Separate production admission, held until exact R2B acceptance and root-only GO."""
import copy,os
from pathlib import Path
from . import config as c
from . import acceptance as a
from .train import parent_evidence
_CONTEXT=None

def authorization(root):
    # Admission verifies the distinct root-only marker and all accepted evidence.
    return a.authorization(root)

def validate_inputs(root,auth):
    a.req(authorization(root)==auth and parent_evidence(root)['parent_pins']['m470_fullstate_step_025690112.msgpack']==c.PARENT_SHA,'INPUTS')

def reservation(root,out,auth,*,require_worker):
    import m463_push_ppo_train as t
    root=Path(root).resolve();out=Path(out)
    a.req(out==root/a.OUT and out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'RESERVATION')
    att=a.read(out/'attempt.json')
    a.req(att==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid()) and os.getpid()!=os.getppid()
        and os.environ.get(a.ROLE)=='producer' and os.environ.get(a.BOOT)==t.ssrpc_bootstrap_identity(root),'RESERVATION_PID')
    w=out/'worker.started.json';d=out/'dispatch.started.json'
    a.req(not d.exists() and not d.is_symlink(),'DISPATCH_USED')
    if require_worker:a.req(a.read(w)==dict(authorization=auth,pid=os.getpid()),'WORKER_PID')
    else:a.req(not w.exists() and not w.is_symlink(),'WORKER_USED')

def prepare_environment(root,out,auth,config):
    import m463_push_ppo_train as t
    global _CONTEXT
    a.req(_CONTEXT is None and all(v is None for k,v in vars(t).items() if k.startswith('_PTR') and k.endswith('_CONTEXT')) and authorization(root)==auth,'CONTEXT')
    reservation(root,out,auth,require_worker=True)
    _CONTEXT=dict(root=root,out=out,auth=copy.deepcopy(auth),config=config,environment=None,callbacks=None)

def constructor_admission(environment,config):
    ctx=_CONTEXT
    if ctx is None:raise RuntimeError('IARL_V1_RUNTIME_HELD')
    from .env import IARLHeldCoverageJoystick
    a.req(type(environment) is IARLHeldCoverageJoystick and ctx['environment'] is None and ctx['config'] is config
        and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl'
        and authorization(ctx['root'])==ctx['auth'],'CONSTRUCTOR')
    reservation(ctx['root'],ctx['out'],ctx['auth'],require_worker=True)
    ctx['environment']=environment

# Exact native constructor projection: no mutation of the legacy module or
# context. The old RED constructor is retained, including its arm validation.
COVERAGE_BLOB='fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b'

def constructor_source(root):
    import hashlib
    raw=(Path(root)/'m463_coverage_env.py').read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    a.req(blob==COVERAGE_BLOB,'CONSTRUCTOR_SOURCE')
    return raw.decode('utf8')

def constructor_definitions(source):
    import ast,textwrap
    tree=ast.parse(source)
    lines=source.splitlines(keepends=True)
    result={}
    for name in ('CoverageJoystick','PTRRedHeldCoverageJoystick'):
        classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name]
        a.req(len(classes)==1,'CONSTRUCTOR_CLASS '+name)
        methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name=='__init__']
        a.req(len(methods)==1 and not methods[0].decorator_list,'CONSTRUCTOR_DEF '+name)
        n=methods[0]
        result[name]=textwrap.dedent(''.join(lines[n.lineno-1:n.end_lineno]))
    return result

def project_constructors(defs,legacy_globals,coverage_type,claim):
    import ast
    from .binding import patch
    a.req(legacy_globals.get('CoverageJoystick') is coverage_type and callable(claim),'CONSTRUCTOR_NAMESPACE')
    # Redirect precisely the original in-constructor claim. Explicit super
    # preserves the original CoverageJoystick class cell outside class scope.
    cov=patch(defs['CoverageJoystick'],(
        ("        from m463_push_ppo_train import ptr_r12_red_environment_claim\n        ptr_r12_red_environment_claim(self,config)",
         "        _iarl_constructor_claim(self,config)"),
        ("super().__init__(task=task, config=config)",
         "super(CoverageJoystick,self).__init__(task=task, config=config)")))
    red=patch(defs['PTRRedHeldCoverageJoystick'],(
        ("CoverageJoystick.__init__(self,stage=","_iarl_coverage_init(self,stage="),))
    ns=dict(legacy_globals,_iarl_constructor_claim=claim)
    for key,source in (('_iarl_coverage_init',cov),('_iarl_red_init',red)):
        tree=ast.parse(source)
        a.req(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
            and tree.body[0].name=='__init__','CONSTRUCTOR_AST')
        exec(compile(tree,'<IARL '+key+'>','exec'),ns)
        ns[key]=ns.pop('__init__')
    return ns['_iarl_red_init']

def initialize_iarl(environment,config):
    import inspect,textwrap
    import m463_coverage_env as legacy
    source=constructor_source(a.ROOT)
    defs=constructor_definitions(source)
    for name,definition in defs.items():
        actual=textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__))
        a.req(actual.rstrip()==definition.rstrip(),'CONSTRUCTOR_NATIVE_SOURCE '+name)
    init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,constructor_admission)
    init(environment,arm='ctrl',config=config)

def make_environment(config):
    ctx=_CONTEXT
    a.req(ctx is not None and ctx['environment'] is None and ctx['config'] is config,'ENV_CONTEXT')
    from .env import IARLHeldCoverageJoystick
    env=IARLHeldCoverageJoystick(config=config)
    a.req(ctx['environment'] is env and type(env) is IARLHeldCoverageJoystick,'ENV_ID')
    return env

def bind_callbacks(env,audit,abort,chunk):
    ctx=_CONTEXT
    a.req(ctx is not None and ctx['environment'] is env and ctx['callbacks'] is None and all(callable(x) for x in (audit,abort,chunk)),'CALLBACK_BIND')
    ctx['callbacks']=(audit,abort,chunk)

def generated_source(raw):
    from .instrumentation import make_held_source
    from m463_instrument_brax import h4c_once
    held,original=make_held_source(raw)
    a.req(a.sha(held.encode())==a.HELD_SHA,'HELD_SOURCE_PIN')
    hold="  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n"
    guard=("  from research.active_recovery.runtime import generated_guard\n"
           "  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n")
    old='from research.active_recovery.instrumentation import actual_batch,reduce'
    new='from research.active_recovery.instrumentation import actual_batch\n    from research.active_recovery.ledger import reduce'
    # Preserve original indentation on both imports.
    line=next(v for v in held.splitlines() if old in v)
    indent=line[:len(line)-len(line.lstrip())]
    new='from research.active_recovery.instrumentation import actual_batch\n'+indent+'from research.active_recovery.ledger import reduce'
    result=h4c_once(h4c_once(held,hold,guard),old,new)
    a.req(h4c_once(h4c_once(result,new,old),guard,hold)==held,'GUARD_REVERSE')
    compile(result,'<IARL guarded generated>','exec')
    return result,original

def generated_guard(audit,generated_file,environment,resume,abort_fn,chunk_fn):
    import m463_push_ppo_train as t
    root=a.ROOT;auth=authorization(root);out=root/a.OUT
    reservation(root,out,auth,require_worker=True)
    from .env import IARLHeldCoverageJoystick
    ctx=_CONTEXT
    a.req(ctx is not None and ctx['auth']==auth and ctx['environment'] is environment and type(environment) is IARLHeldCoverageJoystick
        and ctx['callbacks'] is not None and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn))),'GENERATED_BIND')
    a.req(getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl' and getattr(environment,'_r12_red_timing',False) is True
        and getattr(environment,'_r12',False) is True and getattr(environment,'_h4_arm',None)=='control','ENV_FLAGS')
    a.req(getattr(audit,'ptr_auth',None)==auth and Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py'
        and Path(resume).resolve()==root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL,'GENERATED_PATH')
    a.pin(Path(generated_file),auth['generated_sha256']);a.pin(Path(resume),c.PARENT_SHA)
    r=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    a.req(r['status']=='RUNNING' and r['authorization']==auth and r['parent']==parent_evidence(root)
        and r['budget']==t.PTRClearBudget().snapshot() and not r['operational_rows'] and not r['artifacts'] and not r['clear_chunks'] and not r['clear_epochs'],'INITIAL_REPORT')
    t.h4x_write_json(out/'dispatch.started.json',t.ptr_r4b_dispatch_receipt(a.read(out/'attempt.json'),a.read(out/'worker.started.json')),exclusive=True)

def spec():
    import m463_push_ppo_train as t
    return dict(id=a.ID,arm='cand',output=str(a.OUT),rollouts=list(t.PTR_CLEAR_ROLLOUTS),
        budget=dict(t.PTR_CLEAR_CAP),parent_sha256=c.PARENT_SHA,objective='IARL-V1',promotion_authorized=False)

def role_conflicts():
    import m463_push_ppo_train as t
    import re
    keys={v for k,v in vars(t).items() if type(v) is str and re.fullmatch('[A-Z0-9_]+',v)
          and (k.endswith('_ROLE') or k.endswith('_BOOT') or v.endswith('_ROLE') or v.endswith('_BOOTSTRAP_SHA256'))}
    a.req(not keys.intersection(os.environ),'ROLE_CONFLICT')

def runtime_main(argv):
    # Admission precedes generated function binding and any native import.
    auth=authorization(a.ROOT);role_conflicts()
    from .binding import build
    ns,adapter=build(a.ROOT)
    a.req(a.sha(a.canon(adapter).encode())==a.R2B_ACCEPTANCE['adapter_sha256'],'ADAPTER_PIN')
    # Verify prospective generated bytes before any native import/dispatch.
    import sys
    from importlib.machinery import PathFinder
    spec=PathFinder.find_spec('brax',sys.path)
    a.req(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=generated_source(raw)
    a.req(a.sha(generated.encode())==auth['generated_sha256'],'GUARDED_GENERATED_PIN')
    return ns['ptr_clear_lat_runtime_main'](argv)


# Successor reference routing only. Historical authorization is never reused.
EXT_ID='H4-IARL-V1-EXT-NQ1-R4'
EXT_OUT=Path('m463_runs/m470_h4_iarl_v1_ext_nq1_r4')
EXT_ROLE='IARL_EXT_NQ1_CHILD_ROLE'
EXT_BOOT='IARL_EXT_NQ1_BOOTSTRAP_SHA256'
EXT_PARENT_POLICY='05db7c7e53fc203e8a0f305ae353c547d7d9d4f1e7067e7c4dbd4e7db8dc722a'
EXT_PARENT_MANIFEST='f99065f8dc2b94318e92c3d263564ca5eb4bf2a80c30cd811a58e68b30ef6d49'

def extension_contract():
    """Proposed unchanged reference coefficients and one-epoch native ceiling."""
    import math
    return dict(id=EXT_ID,output=str(EXT_OUT),parent_kind='M30_TYPED_FULLSTATE_RESET_EDGE',
        parent='m463_runs/m470_h4_m30_ptr_clear_v1/m470_fullstate_step_025690112.msgpack',
        parent_sha256=c.PARENT_SHA,policy_sha256=EXT_PARENT_POLICY,manifest_sha256=EXT_PARENT_MANIFEST,
        counters=dict(steps=25690112,adam=3920,normalizer=426770432),
        rap=(.002,.25,.01,.35,1.,.06,math.radians(30),.5),
        rec=(3,.002,.25,.002,.01,.20,math.sin(math.radians(7.5))**2),
        shared_cap=.01,enabled=True,shape=c.SHAPE,unrolls_max=6,
        native_transitions_max=6*c.SHAPE[0]*c.SHAPE[1],
        ppo_sgd=0,fit=0,discounting=.98,reward_scaling=.1,
        gae_lambda='PINNED_EFFECTIVE_PPO_CONFIG',normalize_advantage='PINNED_EFFECTIVE_PPO_CONFIG',
        promotion_authorized=False,runtime_authorized=False)

def extension_specs():
    from .reward_extension import RAPSpec,RecoverySpec
    s=extension_contract()
    return dict(enabled=s['enabled'],rap_spec=RAPSpec(*s['rap']),
                rec_spec=RecoverySpec(*s['rec']),episode_cap=s['shared_cap'])

def extension_parent_evidence(root):
    # Reuse complete M30 inventory and historical independent reader.
    p=parent_evidence(root)
    pins=p['parent_pins']
    a.req(pins['m470_fullstate_step_025690112.msgpack']==c.PARENT_SHA
          and EXT_PARENT_POLICY in pins.values() and EXT_PARENT_MANIFEST in pins.values(),
          'EXT_PARENT_PINS')
    a.req(p['historical_exposure']=='EXPOSURE_PASS' and p['execution_authorized'] is False,
          'EXT_PARENT_PROVENANCE')
    edge=p['edge']
    a.req(all(edge[k]==v for k,v in extension_contract()['counters'].items()),
          'EXT_PARENT_COUNTERS')
    return p

def extension_generated_source(raw):
    from .instrumentation import make_held_source,make_extension_held_source
    held,original=make_held_source(raw)
    a.req(a.sha(held.encode())==a.HELD_SHA,'EXT_LEGACY_HELD_PIN')
    result,source_pin=make_extension_held_source(raw,**extension_specs())
    a.req(original==source_pin and result.count("raise RuntimeError('IARL_EXTENSION_GENERATED_EXECUTION_HOLD')")==1,
          'EXT_EXECUTION_HOLD')
    return result,original

def extension_authorization(root=None):
    from .nq1 import authorize
    return authorize(a.ROOT if root is None else root)

def extension_spec():
    return extension_contract()

def extension_runtime_main(argv):
    # Dedicated NQ1 only; no historical PPO worker or marker.
    from .nq1 import main
    return main(argv)


def extension_qualification_source(raw):
    """Exact held native diagnostic projection, not the historical PPO worker."""
    from .instrumentation import make_nq1_held_source
    _,original=extension_generated_source(raw)
    source,pin=make_nq1_held_source(raw,**extension_specs())
    a.req(pin==original and source.count("raise RuntimeError('IARL_EXTENSION_GENERATED_EXECUTION_HOLD')")==1,
          'NQ1_SOURCE_HOLD')
    return source,pin


# Matched V1/H-budget route. Neither historical V1 nor Q1 authority can open it.
UHP_MARKER='H4IARL_V1_UH_PPO_R1_GO'
UHP_LAUNCHER='m463_iarl_v1_uh_ppo_launcher.sh'
UHP_ADAPTER_PINS={'cand':'9ce73ee4136d6d076c2b139c08516adc204f1fb720d6e40343e0136921134c76'}
UHP_SOURCE_PINS={
    'held_sha256':'c1622cac696d736ba1d7cfba99a80ec4da239468a57f45bb7af2f838c2325315',
    'generated_sha256':'1c3d5e74ef2902aa063471e26844c3577b36dd460c9a44e8ed954e790b01758e',
    'adapter_sha256':UHP_ADAPTER_PINS['cand']}
UHP_REGRESSION_COUNT=16
UHP_REGRESSION_RECEIPT_CAP=65536
_UHP_CONTEXT=None

def uhp_output(arm):
    from .train import uhp_matched_contract
    a.req(arm=='cand','UHP_ARM')
    return Path(uhp_matched_contract()['arms'][arm]['output'])

def uhp_role(arm):
    a.req(arm in ('ctrl','cand'),'UHP_ARM')
    return 'IARL_UHP_'+arm.upper()+'_CHILD_ROLE'

def uhp_boot(arm):
    a.req(arm in ('ctrl','cand'),'UHP_ARM')
    return 'IARL_UHP_'+arm.upper()+'_BOOTSTRAP_SHA256'

def uhp_pair_authorization(root):
    import json,re
    from .train import uhp_matched_contract
    root=Path(root).resolve()
    raw=(root/'G1_RESEARCH_RULES.md').read_bytes()
    markers=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prefix=(UHP_MARKER+': ').encode()
    a.req(len(markers)==1 and markers[0].startswith(prefix),'UHP_EXECUTION_HELD')
    auth=json.loads(markers[0][len(prefix):])
    keys={'id','source_head','contract_sha256','launcher_sha256','arms'}
    h=lambda s:type(s) is str and re.fullmatch('[0-9a-f]{64}',s) is not None
    a.req(set(auth)==keys and auth['id']==uhp_matched_contract()['id']
          and type(auth['source_head']) is str and re.fullmatch('[0-9a-f]{40}',auth['source_head'])
          and h(auth['contract_sha256']) and h(auth['launcher_sha256'])
          and set(auth['arms'])=={'cand'},'UHP_AUTH_SCHEMA')
    for pins in auth['arms'].values():
        a.req(set(pins)=={'held_sha256','generated_sha256','adapter_sha256'}
              and all(h(v) for v in pins.values()),'UHP_ARM_PINS')
    a.req(auth['arms']['cand']==UHP_SOURCE_PINS,'UHP_FROZEN_SOURCE_PINS')
    def git(*args):return a.git(root,*args).decode().strip()
    a.req(git('symbolic-ref','--short','HEAD')=='experiment/iarl-v1-recovery'
          and git('rev-parse','HEAD^')==auth['source_head']
          and git('diff','--name-only','HEAD^','HEAD')=='G1_RESEARCH_RULES.md'
          and not git('status','--porcelain','--untracked-files=no'),'UHP_AUTH_HEAD')
    old=a.git(root,'show',auth['source_head']+':G1_RESEARCH_RULES.md')
    a.req(raw==old+(b'' if old.endswith(b'\n') else b'\n')+markers[0]+b'\n','UHP_AUTH_APPEND')
    a.req(a.sha(a.canon(uhp_matched_contract()).encode())==auth['contract_sha256'],'UHP_CONTRACT_PIN')
    a.pin(root/UHP_LAUNCHER,auth['launcher_sha256'])
    return auth

def uhp_authorization(root,*,arm):
    pair=uhp_pair_authorization(root)
    a.req(arm in pair['arms'],'UHP_ARM')
    return dict(id=pair['id']+'-'+arm.upper(),arm=arm,output=str(uhp_output(arm)),
        source_head=pair['source_head'],contract_sha256=pair['contract_sha256'],
        launcher_sha256=pair['launcher_sha256'],pair_sha256=a.sha(a.canon(pair).encode()),
        parent_sha256=c.PARENT_SHA,**pair['arms'][arm])

def uhp_validate_inputs(root,auth):
    a.req(uhp_authorization(root,arm=auth['arm'])==auth,'UHP_INPUTS')
    uhp_parent_match(root)
    uhp_historical_reference(root,auth)
    uhp_regression_receipt(root,auth)

def uhp_parent_match(root):
    """Bind the actual candidate parent configuration to the accepted M37 report."""
    from .train import uhp_matched_contract
    ref=uhp_matched_contract()['historical_control']
    parent=parent_evidence(root)
    a.req(parent['parent_pins']['m470_fullstate_step_025690112.msgpack']==c.PARENT_SHA,
        'UHP_PARENT')
    values=dict(config=dict(parent['config'],num_timesteps=9961472,num_evals=3),
        reward=parent['reward'],dependencies=parent['dependencies'])
    a.req(all(a.sha(a.canon(v).encode())==ref[k+'_sha256'] for k,v in values.items()),
        'UHP_HISTORICAL_CONFIG')
    return parent

def uhp_historical_reference(root,auth):
    """Validate accepted historical ledger; never start or require a fresh CTRL."""
    from .train import uhp_matched_contract
    ref=uhp_matched_contract()['historical_control']
    # The accepted history is copied in this experiment's tracked immutable base.
    # The historical branch is not a local runtime dependency.
    history=a.git(root,'show',auth['source_head']+':docs/research_rules/CURRENT_STATE.md')
    a.req(all(ref[k].encode() in history for k in
        ('report_sha256','terminal_sha256','outer_log_sha256','outer_receipt_sha256')),
        'UHP_HISTORICAL_LEDGER')
    # If retained raw training files are present, mismatches are material.
    # Missing local copies do not force retraining; claims remain ledger-only.
    out=Path(root)/'m463_runs/m470_h4_m37_iarl_v1_r2'
    for p,k in ((out/'report.json','report_sha256'),(out/'supervisor.terminal.json','terminal_sha256'),
                (Path(str(out)+'_outer.log'),'outer_log_sha256'),
                (Path(str(out)+'_outer.receipt.json'),'outer_receipt_sha256')):
        if p.exists() or p.is_symlink():
            a.pin(p,ref[k])
    return ref

def uhp_reservation(root,out,auth,*,require_worker):
    import m463_push_ppo_train as t
    arm=auth['arm'];root=Path(root).resolve();out=Path(out)
    a.req(out==root/uhp_output(arm) and out.is_dir() and not out.is_symlink()
        and not out.parent.is_symlink(),'UHP_RESERVATION')
    att=a.read(out/'attempt.json')
    a.req(att==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid())
        and os.getpid()!=os.getppid() and os.environ.get(uhp_role(arm))=='producer'
        and os.environ.get(uhp_boot(arm))==t.ssrpc_bootstrap_identity(root),'UHP_RESERVATION_PID')
    w=out/'worker.started.json';d=out/'dispatch.started.json'
    a.req(not d.exists() and not d.is_symlink(),'UHP_DISPATCH_USED')
    if require_worker:a.req(a.read(w)==dict(authorization=auth,pid=os.getpid()),'UHP_WORKER_PID')
    else:a.req(not w.exists() and not w.is_symlink(),'UHP_WORKER_USED')

def uhp_prepare_environment(root,out,auth,config):
    import m463_push_ppo_train as t
    global _UHP_CONTEXT
    a.req(_UHP_CONTEXT is None and _CONTEXT is None
        and all(v is None for k,v in vars(t).items() if k.startswith('_PTR') and k.endswith('_CONTEXT'))
        and uhp_authorization(root,arm=auth['arm'])==auth,'UHP_CONTEXT')
    uhp_reservation(root,out,auth,require_worker=True)
    _UHP_CONTEXT=dict(root=root,out=out,auth=copy.deepcopy(auth),config=config,environment=None,callbacks=None)

def uhp_environment_type(arm):
    from .env import IARLHBudgetHeldCoverageJoystick,IARLUHPControlHeldCoverageJoystick
    a.req(arm in ('ctrl','cand'),'UHP_ARM')
    return IARLHBudgetHeldCoverageJoystick if arm=='cand' else IARLUHPControlHeldCoverageJoystick

def uhp_constructor_claim(environment,config):
    ctx=_UHP_CONTEXT
    a.req(ctx is not None,'UHP_CONSTRUCTOR_HELD')
    arm=ctx['auth']['arm']
    a.req(type(environment) is uhp_environment_type(arm) and ctx['environment'] is None
        and ctx['config'] is config and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl'
        and uhp_authorization(ctx['root'],arm=arm)==ctx['auth'],'UHP_CONSTRUCTOR')
    uhp_reservation(ctx['root'],ctx['out'],ctx['auth'],require_worker=True)
    ctx['environment']=environment

def uhp_initialize_environment(environment,config,*,arm):
    import inspect,textwrap
    ctx=_UHP_CONTEXT
    a.req(ctx is not None and ctx['auth']['arm']==arm and type(environment) is uhp_environment_type(arm),
        'UHP_CONSTRUCTOR_HELD')
    import m463_coverage_env as legacy
    defs=constructor_definitions(constructor_source(ctx['root']))
    for name,definition in defs.items():
        a.req(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),
            'UHP_CONSTRUCTOR_NATIVE_SOURCE '+name)
    init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,uhp_constructor_claim)
    init(environment,arm='ctrl',config=config)

def uhp_make_environment(config,*,arm):
    ctx=_UHP_CONTEXT
    a.req(ctx is not None and ctx['auth']['arm']==arm and ctx['environment'] is None and ctx['config'] is config,
        'UHP_ENV_CONTEXT')
    typ=uhp_environment_type(arm);env=typ(config=config)
    a.req(ctx['environment'] is env and type(env) is typ,'UHP_ENV_ID')
    return env

def uhp_bind_callbacks(env,audit,abort,chunk):
    ctx=_UHP_CONTEXT
    a.req(ctx is not None and ctx['environment'] is env and ctx['callbacks'] is None
        and all(callable(x) for x in (audit,abort,chunk)),'UHP_CALLBACK_BIND')
    ctx['callbacks']=(audit,abort,chunk)

def uhp_source_projection(raw,*,arm):
    from .instrumentation import make_held_source,make_uhp_held_source
    from .binding import patch
    import m463_instrument_brax as b
    a.req(arm in ('ctrl','cand') and a.sha(raw)==b.PINNED_SHA,'UHP_BRAX_PIN')
    original_held,original=make_held_source(raw)
    a.req(original==b.PINNED_SHA and a.sha(original_held.encode())==a.HELD_SHA,'UHP_V1_HELD_PIN')
    if arm=='cand':
        held,source_pin=make_uhp_held_source(raw)
        a.req(source_pin==original,'UHP_ORIGINAL_PIN')
        hold="  raise RuntimeError('IARL_H_BUDGET_GENERATED_EXECUTION_HOLD')\n"
        edits=[]
    else:
        held=original_held;hold="  raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')\n"
        old='from research.active_recovery.instrumentation import actual_batch,reduce'
        line=next(v for v in held.splitlines() if old in v)
        indent=line[:len(line)-len(line.lstrip())]
        edits=[(old,'from research.active_recovery.instrumentation import actual_batch\n'+indent+
                    'from research.active_recovery.ledger import reduce')]
    guard=("  from research.active_recovery.runtime import uhp_generated_guard\n"
           "  uhp_generated_guard(h4x_audit_fn,__file__,environment,m470_resume_state_path,r12_abort_fn,h4_chunk_fn,arm="+repr(arm)+")\n")
    ready=patch(held,((hold,guard),*edits))
    compile(ready,'<IARL UHP guarded '+arm+'>','exec')
    a.req(ready.count('def r12_update(_):')==ready.count('def r12_reject(_):')==1
          and ready.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1,'UHP_UPDATE_GUARD')
    return ready,original,dict(held_sha256=a.sha(held.encode()),generated_sha256=a.sha(ready.encode()))

def uhp_generated_source(raw,*,arm):
    source,original,pins=uhp_source_projection(raw,arm=arm)
    auth=uhp_authorization(a.ROOT,arm=arm)
    a.req(all(auth[k]==v for k,v in pins.items()),'UHP_GENERATED_PIN')
    return source,original

def uhp_generated_guard(audit,generated_file,environment,resume,abort_fn,chunk_fn,*,arm):
    import m463_push_ppo_train as t
    ctx=_UHP_CONTEXT;root=a.ROOT;auth=uhp_authorization(root,arm=arm);out=root/uhp_output(arm)
    uhp_reservation(root,out,auth,require_worker=True)
    a.req(ctx is not None and ctx['auth']==auth and ctx['environment'] is environment
        and type(environment) is uhp_environment_type(arm) and ctx['callbacks'] is not None
        and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn))),'UHP_GENERATED_BIND')
    a.req(getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl'
        and getattr(environment,'_r12_red_timing',False) is True
        and getattr(environment,'_r12',False) is True
        and getattr(environment,'_h4_arm',None)=='control','UHP_ENV_FLAGS')
    a.req(getattr(audit,'ptr_auth',None)==auth and Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py'
        and Path(resume).resolve()==root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL,'UHP_GENERATED_PATH')
    a.pin(Path(generated_file),auth['generated_sha256']);a.pin(Path(resume),c.PARENT_SHA)
    r=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    a.req(r['status']=='RUNNING' and r['authorization']==auth and r['parent']==parent_evidence(root)
        and r['budget']==t.PTRClearBudget().snapshot() and not r['operational_rows']
        and not r['artifacts'] and not r['clear_chunks'] and not r['clear_epochs'],'UHP_INITIAL_REPORT')
    t.h4x_write_json(out/'dispatch.started.json',t.ptr_r4b_dispatch_receipt(a.read(out/'attempt.json'),
        a.read(out/'worker.started.json')),exclusive=True)

def uhp_spec(*,arm):
    import m463_push_ppo_train as t
    from .train import uhp_matched_contract
    contract=uhp_matched_contract()
    return dict(id=contract['id']+'-'+arm.upper(),arm=arm,output=str(uhp_output(arm)),
        rollouts=list(t.PTR_CLEAR_ROLLOUTS),budget=dict(t.PTR_CLEAR_CAP),parent_sha256=c.PARENT_SHA,
        objective=contract['arms'][arm]['reward'],historical_control=contract['historical_control'],
        regression_sha256=uhp_regression_receipt(a.ROOT,
            uhp_authorization(a.ROOT,arm=arm)),promotion_authorized=False)

def uhp_admit_arm(root,arm,auth):
    """Static exact admission before importing any native package."""
    import sys,hashlib
    from importlib.machinery import PathFinder
    from .binding import build
    from .nq1 import LOSS_BLOB
    import m463_push_ppo_train as t
    a.req(uhp_authorization(root,arm=arm)==auth and t.ssrpc_static_no_native(),'UHP_STATIC_ENTRY')
    uhp_parent_match(root)
    ns,adapter=build(root,uhp_arm=arm)
    a.req(a.sha(a.canon(adapter).encode())==auth['adapter_sha256']==UHP_ADAPTER_PINS[arm],'UHP_ADAPTER_PIN')
    spec=PathFinder.find_spec('brax',sys.path)
    a.req(spec is not None and spec.origin is not None,'UHP_BRAX_SPEC')
    directory=Path(spec.origin).resolve().parent/'training/agents/ppo'
    raw=(directory/'train.py').read_bytes();loss=(directory/'losses.py').read_bytes()
    a.req(hashlib.sha1(b'blob '+str(len(loss)).encode()+b'\0'+loss).hexdigest()==LOSS_BLOB,'UHP_LOSS_PIN')
    _,_,pins=uhp_source_projection(raw,arm=arm)
    a.req(all(auth[k]==v for k,v in pins.items()) and t.ssrpc_static_no_native(),'UHP_GENERATED_PIN')
    return ns

def uhp_regression_path(root):
    return Path(str(Path(root)/uhp_output('cand'))+'_regression.json')

def uhp_write_regression_receipt(root,value):
    """Bound only this external receipt; never scan sibling historical runs."""
    import shutil
    from . import nq1_core as n
    from .train import uhp_matched_contract
    out=Path(root)/uhp_output('cand');p=uhp_regression_path(root)
    a.req(out.parent.is_dir() and not out.parent.is_symlink()
        and not out.exists() and not out.is_symlink()
        and not p.exists() and not p.is_symlink(),'UHP_REGRESSION_STORAGE_PATH')
    resources=uhp_matched_contract()['resources']
    required=(resources['disk_reserve']+resources['output_cap_per_arm']
        +resources['log_cap_per_arm']+UHP_REGRESSION_RECEIPT_CAP)
    a.req(shutil.disk_usage(out.parent).free>=required,'UHP_REGRESSION_DISK_RESERVE')
    n.write_json(p,value,cap=UHP_REGRESSION_RECEIPT_CAP)

def uhp_regression_receipt(root,auth):
    import m463_push_ppo_train as t
    from .nq1 import regression_gpu_ok
    p=uhp_regression_path(root);r=a.read(p)
    a.req(set(r)=={'status','pair_sha256','pid','tests','jax_version','backend','bootstrap_sha256','gpu'}
        and r['status']=='PASS' and r['pair_sha256']==auth['pair_sha256']
        and type(r['pid']) is int and r['pid']>0 and r['tests']==UHP_REGRESSION_COUNT
        and r['jax_version']=='0.4.35' and r['backend']=='gpu'
        and r['bootstrap_sha256']==t.ssrpc_bootstrap_identity(root)
        and regression_gpu_ok(r['gpu']),'UHP_REGRESSION_RECEIPT')
    return a.sha(p.read_bytes())

def uhp_regression_main(argv):
    """Single fresh CUDA regression inside the one-use candidate command."""
    import argparse,sys,unittest
    from .nq1 import import_pinned,regression_gpu_ok
    import m463_push_ppo_train as t
    root=a.ROOT;auth=uhp_authorization(root,arm='cand')
    role_conflicts()
    a.req(all(k not in os.environ for arm in ('ctrl','cand') for k in (uhp_role(arm),uhp_boot(arm))),
        'UHP_REGRESSION_ROLE')
    out=root/uhp_output('cand')
    log=Path(str(out)+'_outer.log');receipt=Path(str(out)+'_outer.receipt.json')
    p=uhp_regression_path(root)
    a.req(not out.exists() and not out.is_symlink() and log.is_file() and not log.is_symlink()
        and receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size==0
        and not p.exists() and not p.is_symlink(),'UHP_REGRESSION_RESERVATION')
    parser=argparse.ArgumentParser()
    for name in ('checkpoint','restore-report','reward-report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(argv)
    pins=t.ptr_clear_bootstrap(args);boot=t.ssrpc_bootstrap_identity(root)
    a.req(boot==t.PTR_R8A_STATIC_BOOT,'UHP_BOOTSTRAP')
    uhp_historical_reference(root,auth)
    uhp_admit_arm(root,'cand',auth)
    compat=Path(pins['nvcc_compat']).resolve()
    a.req(compat==root.parent/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1/nvcc_compat.py','UHP_NVCC_PATH')
    a.pin(compat,t.H4R_LOCAL_SHA['nvcc_compat'])
    sys.path.insert(0,str(compat.parent))
    from m462_ppo_warmstart_run import GPUMonitor
    a.req(t.ssrpc_static_no_native(),'UHP_REGRESSION_PREIMPORT')
    monitor=GPUMonitor()
    with monitor:
        print('UHP_NVCC_COMPAT',import_pinned('nvcc_compat',compat).apply(),flush=True)
        import jax
        a.req(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
              and jax.process_count()==jax.local_device_count()==1,'UHP_REGRESSION_CUDA')
        suite=unittest.defaultTestLoader.loadTestsFromNames([
            'research.active_recovery.test_nq1_core.'+name
            for name in ('TestUH02','TestUH03','TestUHPHeld','TestUHPLedger','TestUHPBatch','TestUHPCandidateOnly')])
        a.req(suite.countTestCases()==UHP_REGRESSION_COUNT,'UHP_REGRESSION_COUNT')
        result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
        a.req(result.wasSuccessful() and result.testsRun==UHP_REGRESSION_COUNT and not result.skipped
            and not result.expectedFailures,'UHP_REGRESSION_FAILED')
    gpu=monitor.snapshot()
    a.req(regression_gpu_ok(gpu),'UHP_REGRESSION_GPU')
    uhp_write_regression_receipt(root,dict(status='PASS',pair_sha256=auth['pair_sha256'],pid=os.getpid(),
        tests=UHP_REGRESSION_COUNT,jax_version=jax.__version__,backend=jax.default_backend(),
        bootstrap_sha256=boot,gpu=gpu))
    print('UHP_REGRESSION_PASS',flush=True)

def uhp_runtime_main(argv):
    a.req(bool(argv) and argv[0]=='cand','UHP_CLI_ARM')
    arm=argv[0];root=a.ROOT;auth=uhp_authorization(root,arm=arm)
    role_conflicts()
    a.req(uhp_role('ctrl') not in os.environ and uhp_boot('ctrl') not in os.environ,'UHP_CROSS_ARM_ROLE')
    uhp_validate_inputs(root,auth)
    ns=uhp_admit_arm(root,arm,auth)
    return ns['ptr_clear_lat_runtime_main'](argv[1:])
