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
EXT_ID='H4-IARL-V1-EXT-NQ1-R1'
EXT_OUT=Path('m463_runs/m470_h4_iarl_v1_ext_nq1_r1')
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
        shared_cap=.01,enabled=True,shape=c.SHAPE,unrolls_max=19,
        native_transitions_max=19*c.SHAPE[0]*c.SHAPE[1],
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
