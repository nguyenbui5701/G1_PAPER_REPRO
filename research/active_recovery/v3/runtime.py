"""Separate production admission, held until exact R5A acceptance and root-only GO."""
import copy,os
from pathlib import Path
from . import config as c
from . import acceptance as a
from .admission import parent_evidence,environment_class,initialize_v3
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
    from .. import runtime as v1rt
    from ..v2 import runtime as v2rt
    global _CONTEXT
    a.req(_CONTEXT is None and v1rt._CONTEXT is None and v2rt._CONTEXT is None and all(v is None for k,v in vars(t).items() if k.startswith('_PTR') and k.endswith('_CONTEXT')) and authorization(root)==auth,'CONTEXT')
    reservation(root,out,auth,require_worker=True)
    _CONTEXT=dict(root=root,out=out,auth=copy.deepcopy(auth),config=config,environment=None,callbacks=None,env_type=None)

def require_runtime_context():
    ctx=_CONTEXT
    if ctx is None:raise RuntimeError('IARL_V3_RUNTIME_HELD')
    a.req(authorization(ctx['root'])==ctx['auth'],'CONTEXT_AUTH')
    reservation(ctx['root'],ctx['out'],ctx['auth'],require_worker=True)
    return ctx

def constructor_admission(environment,config):
    ctx=require_runtime_context()
    a.req(type(environment) is ctx['env_type'] and ctx['environment'] is None and ctx['config'] is config
        and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl'
        and authorization(ctx['root'])==ctx['auth'],'CONSTRUCTOR')
    reservation(ctx['root'],ctx['out'],ctx['auth'],require_worker=True)
    ctx['environment']=environment

def make_environment(config):
    ctx=require_runtime_context()
    a.req(ctx['environment'] is None and ctx['config'] is config,'ENV_CONTEXT')
    ctx['env_type']=environment_class()
    env=ctx['env_type'](config=config)
    a.req(ctx['environment'] is env and type(env) is ctx['env_type'],'ENV_ID')
    return env

def bind_callbacks(env,audit,abort,chunk):
    ctx=_CONTEXT
    a.req(ctx is not None and ctx['environment'] is env and ctx['callbacks'] is None and all(callable(x) for x in (audit,abort,chunk)),'CALLBACK_BIND')
    ctx['callbacks']=(audit,abort,chunk)

def endpoint_binding_scope(source):
    import ast
    tree=ast.parse(source)
    trains=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    a.req(len(trains)==1,'IARL3_ENDPOINT_TRAIN')
    steps=[n for n in trains[0].body if isinstance(n,ast.FunctionDef) and n.name=='training_step']
    a.req(len(steps)==1,'IARL3_ENDPOINT_STEP')
    step=steps[0]
    names=('replay','reduce_replay','root_endpoint')
    imports=[n for n in ast.walk(step) if isinstance(n,ast.ImportFrom) and n.module=='research.active_recovery.v3.instrumentation']
    a.req(len(imports)==1 and imports[0] in step.body and
          [(x.name,x.asname) for x in imports[0].names]==[(n,None) for n in names],'IARL3_ENDPOINT_IMPORT')
    counts={}
    for name,nuse in zip(names,(1,1,2)):
        uses=[n for n in ast.walk(step) if isinstance(n,ast.Name) and n.id==name]
        a.req(len(uses)==nuse and all(isinstance(n.ctx,ast.Load) and n.lineno>imports[0].lineno for n in uses),
              'IARL3_ENDPOINT_ORDER '+name)
        counts[name]=len(uses)
    return counts

def repair_endpoint_binding(source):
    from ..binding import patch
    line="    from research.active_recovery.v3.instrumentation import replay,reduce_replay,root_endpoint\n"
    first="    iarl_before.update(iarl3_root_endpoint=root_endpoint("
    late="    r12_bad,iarl_derived=replay("
    try:
        endpoint_binding_scope(source)
    except RuntimeError as exc:
        a.req(str(exc)=='IARL_IARL3_ENDPOINT_ORDER root_endpoint','IARL3_ENDPOINT_ORIGINAL_FAILURE')
    else:
        raise RuntimeError('IARL3_ENDPOINT_ORIGINAL_UNEXPECTED_PASS')
    fixed=patch(source,((first,line+first),(line+late,late)))
    endpoint_binding_scope(fixed)
    return fixed

def endpoint_scope_regression(source):
    counts=endpoint_binding_scope(source)
    line="    from research.active_recovery.v3.instrumentation import replay,reduce_replay,root_endpoint\n"
    a.req(source.count(line)==1,'IARL3_ENDPOINT_MUTATION_ANCHOR')
    for mutant in (source.replace(line,'',1),source.replace(line,line+line,1)):
        compile(mutant,'<IARL-V3 scope mutant>','exec')
        try:
            endpoint_binding_scope(mutant)
        except RuntimeError as exc:
            a.req(str(exc)=='IARL_IARL3_ENDPOINT_IMPORT','IARL3_ENDPOINT_MUTATION_TARGET')
        else:
            raise RuntimeError('IARL3_ENDPOINT_MUTATION_ACCEPTED')
    return dict(original_late_import_rejected=True,corrected=counts,material_mutations=2)

def generated_source(raw):
    from .instrumentation import make_held_source
    from ..binding import patch
    held,original=make_held_source(raw)
    a.req(a.sha(held.encode())==a.HELD_SHA,'HELD_SOURCE_PIN')
    hold="  raise RuntimeError('IARL_V3_GENERATED_EXECUTION_HOLD')\n"
    guard=("  from research.active_recovery.v3.runtime import generated_guard\n"
           "  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n")
    pairs=((hold,guard),
        ("      if k.startswith(('r12_','ptr_','iarl3_')):\n",
         "      if k.startswith('iarl3_'):\n        reduced[k] = v\n      elif k.startswith(('r12_','ptr_')):\n"),
        ('      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n',
         "      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n      iarl_rollouts={k:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith('iarl3_')}\n"),
        ('      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], metrics)\n',
         '      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], {**metrics,**iarl_rollouts})\n'))
    result=patch(held,pairs)
    a.req(patch(result,tuple((z,x) for x,z in reversed(pairs)))==held,'GENERATOR_REVERSE')
    a.req(a.sha(result.encode())==a.PREVIOUS_BINDING_ACCEPTANCE['generated_sha256'],'IARL3_PREVIOUS_GENERATED_PIN')
    result=repair_endpoint_binding(result)
    compile(result,'<IARL-V3 guarded generated>','exec')
    return result,original

def generated_guard(audit,generated_file,environment,resume,abort_fn,chunk_fn):
    import m463_push_ppo_train as t
    root=a.ROOT;auth=authorization(root);out=root/a.OUT
    reservation(root,out,auth,require_worker=True)
    ctx=_CONTEXT
    a.req(ctx is not None and ctx['auth']==auth and ctx['environment'] is environment and type(environment) is ctx['env_type']
        and ctx['callbacks'] is not None and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn))),'GENERATED_BIND')
    a.req(getattr(environment,'_iarl3_native_layout',None)==(environment._left_foot_geom_id,environment._right_foot_geom_id,environment._floor_geom_id),'NATIVE_LAYOUT')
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
        budget=dict(t.PTR_CLEAR_CAP),parent_sha256=c.PARENT_SHA,objective='IARL-V3',promotion_authorized=False)

def role_conflicts():
    import m463_push_ppo_train as t
    import re
    keys={v for k,v in vars(t).items() if type(v) is str and re.fullmatch('[A-Z0-9_]+',v)
          and (k.endswith('_ROLE') or k.endswith('_BOOT') or v.endswith('_ROLE') or v.endswith('_BOOTSTRAP_SHA256'))}
    from .. import acceptance as v1a
    keys.update((v1a.ROLE,v1a.BOOT,'IARL_V1_CHILD_ROLE','IARL_V1_BOOTSTRAP_SHA256'))
    from ..v2 import acceptance as v2a
    keys.update((v2a.ROLE,v2a.BOOT,'IARL_V3_CHILD_ROLE','IARL_V3_BOOTSTRAP_SHA256'))
    a.req(not keys.intersection(os.environ),'ROLE_CONFLICT')

def runtime_main(argv):
    # Admission precedes generated function binding and any native import.
    auth=authorization(a.ROOT);role_conflicts()
    from .binding import build
    ns,adapter=build(a.ROOT)
    a.req(a.sha(a.canon(adapter).encode())==a.BINDING_ACCEPTANCE['adapter_sha256'],'ADAPTER_PIN')
    # Verify prospective generated bytes before any native import/dispatch.
    import sys
    from importlib.machinery import PathFinder
    spec=PathFinder.find_spec('brax',sys.path)
    a.req(spec is not None and spec.origin is not None,'BRAX_SPEC')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,original=generated_source(raw)
    a.req(a.sha(generated.encode())==auth['generated_sha256'],'GUARDED_GENERATED_PIN')
    return ns['ptr_clear_lat_runtime_main'](argv)

def carry_snapshot(state,jax,np):
    from .state import carry_valid
    values={}
    for k in c.CARRY:
        q=np.asarray(jax.device_get(state.info[c.PREFIX+k]))
        a.req(q.shape==(1,8192)+c.tail(k) and q.dtype==np.dtype(c.dtype(np,k)),'CARRY_SCHEMA '+k)
        values[k]=q
    a.req(np.all(carry_valid(np,values)),'CARRY_VALID')
    return values
