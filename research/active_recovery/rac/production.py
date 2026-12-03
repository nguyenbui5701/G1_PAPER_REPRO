"""RAC1 source-held production interfaces. No dispatch or authorization path."""
import hashlib
import re
import subprocess
import types
from pathlib import Path
from . import core, integration, ledger, projection, binding
from ..lc import held as h, production as lc
from ..v3 import binding as v3b

ID='H4-M41-IARL-RAC1'
OUT=Path('m463_runs/m470_h4_m41_iarl_rac1')
PARENT='1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
AUTH_KEYS={'id','arm','output','source_head','source_sha256','generated_sha256',
           'parent_sha256','launcher_sha256','static_sha256'}
V3_BINDING_BLOB='34663805b897fbb0d78a79510c833db9b0c0a894'
RAC_FILES={'__init__.py','core.py','integration.py','ledger.py','projection.py',
           'binding.py','production.py'}


def held(*args,**kwargs):
    raise RuntimeError('RAC_PRODUCTION_RUNTIME_HELD')


# Deliberately NO marker reader, launcher, worker, constructor admission or dispatch.
authorization=held
runtime_main=held
generated_guard=held
prepare_environment=held
reservation=held
require_context=held
INTEGRATION_BLOB='2ac3863a37a349c5c38802ca3ea309ab1d17bcdb'


def constructor_admission(environment,config):
    ctx=require_context()
    if (type(environment) is not ctx['env_type'] or ctx['environment'] is not None
            or ctx['config'] is not config or
            getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)!='ctrl'):
        raise RuntimeError('RAC_CONSTRUCTOR_ADMISSION')
    ctx['environment']=environment


def initialize(environment,config):
    """Future constructor binding. Hard HOLD precedes even native imports."""
    ctx=require_context()
    if type(environment) is not ctx['env_type'] or ctx['config'] is not config:
        raise RuntimeError('RAC_CONSTRUCTOR_TYPE')
    import inspect
    import textwrap
    import mujoco
    import m463_coverage_env as legacy
    from ..runtime import constructor_source,constructor_definitions,project_constructors
    defs=constructor_definitions(constructor_source(ctx['root']))
    for name,definition in defs.items():
        if textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()!=definition.rstrip():
            raise RuntimeError('RAC_CONSTRUCTOR_SOURCE')
    init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,constructor_admission)
    init(environment,arm='ctrl',config=config)
    integration.bind_layout(environment,environment._mj_model,
                            int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL))


def bound_factory():
    """Reversible source projection only; projected initializer remains held."""
    return h._build(integration,'make_environment',INTEGRATION_BLOB,(
        ("            raise RuntimeError('RAC_CONSTRUCTOR_HOLD')\n",
         "            initialize_rac(self,config)\n"),
    ),{'initialize_rac':initialize})


def environment_class():
    require_context()
    import m463_coverage_env as legacy
    import jax.numpy as xp
    return bound_factory()(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample)


def make_environment(config):
    ctx=require_context()
    if ctx['environment'] is not None or ctx['config'] is not config:
        raise RuntimeError('RAC_ENV_CONTEXT')
    ctx['env_type']=environment_class()
    env=ctx['env_type'](config=config)
    if ctx['environment'] is not env:
        raise RuntimeError('RAC_ENV_ID')
    return env


def wrap_audit(environment,audit):
    """Future binding of DR admission to the actual reset event, not a second run."""
    ctx=require_context()
    if ctx['environment'] is not environment:
        raise RuntimeError('RAC_AUDIT_ENV')
    def guarded(event,**values):
        if event in ('template_reset_before','restore_reset_before','reset_before'):
            integration.check_dr_layout(environment,values['model'],values['axes'])
        return audit(event,**values)
    if hasattr(audit,'ptr_auth'):
        guarded.ptr_auth=audit.ptr_auth
    return guarded


def auth_schema(auth):
    """Validate a reader input only. A well-formed dict never grants execution."""
    if (type(auth) is not dict or set(auth)!=AUTH_KEYS or any(type(v) is not str for v in auth.values())
            or auth['id']!=ID or auth['arm']!='cand' or auth['output']!=str(OUT)
            or auth['parent_sha256']!=PARENT or re.fullmatch('[0-9a-f]{40}',auth['source_head']) is None
            or any(re.fullmatch('[0-9a-f]{64}',auth[k]) is None for k in
                   AUTH_KEYS-{'id','arm','output','source_head'})):
        raise RuntimeError('RAC_READER_AUTH_SCHEMA')
    return dict(auth)


def spec():
    return dict(id=ID,arm='cand',output=str(OUT),rollouts=[5,5,5,4,5,5,5,4],
                budget=dict(training=9961472,optimizer=1520,evaluation=4000,
                            train_reset_lanes=32768,eval_reset_lanes=4),
                parent_sha256=PARENT,objective='IARL-RAC1',promotion_authorized=False)


def generated_source(raw):
    """Reuse pinned LC HELD generator, never its production authorization."""
    source,original=lc.generated_source(raw)
    return projection.make_held_source(source),original


def project_state(state,jax,np,*,reset=False):
    from ..v3.admission import project_state as original
    info=dict(state.info)
    if {k for k in info if k.startswith('rac_')}!=set(core.FIELDS):
        raise RuntimeError('RAC_STATE_KEYS')
    m,z=(np.asarray(jax.device_get(info.pop(k))) for k in core.FIELDS)
    if (m.shape!=(1,8192) or z.shape!=m.shape or m.dtype!=np.int32 or z.dtype!=np.float32
            or np.any(m<0) or np.any(m>core.MASK_MAX) or not np.isfinite(z).all()
            or np.any(z<0) or np.any(z>1) or np.any((m==0)&(z!=0))
            or (reset and (np.any(m!=0) or np.any(z.view(np.uint32)!=0)))):
        raise RuntimeError('RAC_STATE_WITNESS')
    return original(state.replace(info=info),jax,np,reset=reset)


def source_identity(root):
    """Exact tracked bytes; LC acceptance is historical, not normalized or reused."""
    import m463_push_ppo_train as t
    if not t.ssrpc_static_no_native():
        raise RuntimeError('RAC_SOURCE_NATIVE_IMPORT')
    root=Path(root).resolve()
    fixed=set(t.PTR_SOURCE_NAMES)|{str(Path('research/active_recovery/rac')/n) for n in RAC_FILES}|{'m463_iarl_rac_r5a_launcher.sh'}
    # Pin accepted LC qualification artifacts as immutable inputs, not RAC qualification.
    fixed|=set(lc.QUALIFIED_FILES)|{lc.LAUNCHER,lc.QUAL_LAUNCHER}
    fixed|={str(lc.EVIDENCE/(lc.STEM+s)) for s in lc.PINS}
    fixed|={str(lc.QUAL_EVIDENCE/(lc.QUAL_STEM+s)) for s in ('.json','_outer.log','_outer.receipt.json')}
    raw=subprocess.check_output(['git','ls-tree','-r','-z','HEAD','--',
            'research/active_recovery',*sorted(fixed)],cwd=root,timeout=45)
    pins={}
    for entry in raw.split(b'\0'):
        if not entry:
            continue
        meta,name=entry.split(b'\t',1)
        mode,kind,blob=meta.decode().split()
        name=name.decode()
        if name not in fixed and not (name.startswith('research/active_recovery/') and name.endswith('.py')):
            continue
        path=root/name
        if kind!='blob' or mode not in ('100644','100755') or name in pins or not path.is_file() or path.is_symlink():
            raise RuntimeError('RAC_SOURCE_FILE '+name)
        data=path.read_bytes()
        if h.git_blob(data)!=blob:
            raise RuntimeError('RAC_SOURCE_TRACKED '+name)
        pins[name]=hashlib.sha256(data).hexdigest()
    actual={str(p.relative_to(root)) for p in (root/'research/active_recovery').rglob('*.py')}
    if not fixed.issubset(pins) or actual!={n for n in pins if n.startswith('research/active_recovery/') and n.endswith('.py')}:
        raise RuntimeError('RAC_SOURCE_INVENTORY')
    return dict(sorted(pins.items()))


def build_readers(root):
    """Use exact old independent-reader functions in a private read-only namespace."""
    root=Path(root).resolve()
    def project_adapter(name,src):
        if name not in lc.ADAPTER or hashlib.sha256(src.encode()).hexdigest()!=lc.ADAPTER[name]:
            raise RuntimeError('RAC_V3_ADAPTER_PIN '+name)
        return lc.project_adapter(name,src) if name=='ptr_clear_lat_read_partial' else src
    factory=h._build(v3b,'build',V3_BINDING_BLOB,(
        ('        result=patch(src,pairs)\n',
         '        result=rac_project_adapter(name,patch(src,pairs))\n'),
    ),{'rac_project_adapter':project_adapter})
    ns,sources=factory(root)
    if set(sources)!=set(lc.ADAPTER):
        raise RuntimeError('RAC_ADAPTER_INVENTORY')
    scope=dict(ns)
    scope.update(PTR_CLEAR_LAT_OUT=OUT,ptr_clear_lat_spec=spec,
                 ptr_clear_lat_read_ledgers=ledger.exposure,lc_check_prefix=ledger.check_prefix,
                 ptr_clear_lat_project_state=project_state)
    for k in ('ptr_clear_lat_authorization','ptr_clear_lat_validate_inputs','ptr_clear_lat_reservation',
              'ptr_clear_lat_prepare_environment','ptr_clear_lat_make_environment',
              'ptr_clear_lat_bind_callbacks','ptr_clear_lat_guarded_generated_source',
              'ptr_clear_lat_worker','ptr_clear_lat_runtime_main'):
        scope[k]=held
    for name in ('ptr_clear_lat_read_complete','ptr_clear_lat_read_final','ptr_clear_lat_read_partial'):
        old=ns[name]
        scope[name]=types.FunctionType(old.__code__,scope,old.__name__,old.__defaults__,old.__closure__)
        scope[name].__kwdefaults__=old.__kwdefaults__
    def final(expected_sha,auth,*,require_terminal=True):
        return scope['ptr_clear_lat_read_final'](root,expected_sha,auth_schema(auth),
                                                require_terminal=require_terminal)
    def partial(auth):
        return scope['ptr_clear_lat_read_partial'](root/OUT,auth_schema(auth))
    return final,partial,sources


def host_source_preflight(root):
    """Future R5 source-only entry; no constructor, simulation or training."""
    import sys
    from importlib.machinery import PathFinder
    root=Path(root).resolve()
    pins=source_identity(root)
    prior=lc.qualification(root)
    brax=PathFinder.find_spec('brax',sys.path)
    if brax is None or brax.origin is None:
        raise RuntimeError('RAC_BRAX_SPEC')
    base=Path(brax.origin).resolve().parent
    for rel,blob in prior['dependency_blobs'].items():
        if h.git_blob((base/rel).read_bytes())!=blob:
            raise RuntimeError('RAC_DEPENDENCY '+rel)
    source,_=generated_source((base/'training/agents/ppo/train.py').read_bytes())
    bound_factory()
    build_readers(root)
    binding.build_held_callback(root)
    return dict(source=pins,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
                raw_extra_bytes=core.RAW_EXTRA_BYTES,runtime_held=True,
                native_execution=False,training_authorized=False)


# R5A: focused source/host qualification only. No native, CUDA or SGD dispatch.
QUAL_OUT=Path('m463_runs/m470_h4_m41_rac_r5a_qual.json')
QUAL_ROOT_BLOB='5f38f631c0fb5b5b8fcc1b771350e7de0288767f'
V3_QUAL_BLOB='3bcd6d9742eb5d7c2800987403bba8664a97f6e8'


def qual_require(ok,label):
    if not bool(ok):
        raise RuntimeError('RAC_R5A_'+label)


def qual_reject(fn,prefix):
    try:
        fn()
    except RuntimeError as exc:
        qual_require(str(exc).startswith(prefix),'WRONG_REJECTION '+str(exc))
        return
    raise RuntimeError('RAC_R5A_ACCEPTED '+prefix)


def generated_scope_fixture(source):
    """Inspect actual generated trainer; never execute it."""
    import ast
    tree=ast.parse(source)
    train=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    qual_require(len(train)==1,'TRAIN')
    step=[n for n in train[0].body if isinstance(n,ast.FunctionDef) and n.name=='training_step']
    qual_require(len(step)==1,'STEP')
    for name in ('replay_and_bind','census','reduce_replay','root_endpoint'):
        imports=[n for n in step[0].body if isinstance(n,ast.ImportFrom) and
                 any(x.name==name and x.asname is None for x in n.names)]
        uses=[n for n in ast.walk(step[0]) if isinstance(n,ast.Name) and n.id==name]
        qual_require(len(imports)==1 and bool(uses) and
                     all(isinstance(n.ctx,ast.Load) and n.lineno>imports[0].lineno for n in uses),
                     'SCOPE '+name)
    hold="raise RuntimeError('IARL_RAC_GENERATED_EXECUTION_HOLD')"
    qual_require(source.count(hold)==1 and 'IARL_LC_GENERATED_EXECUTION_HOLD' not in source and
                 any(isinstance(n,ast.Raise) and ast.get_source_segment(source,n)==hold for n in train[0].body),
                 'GENERATED_HOLD')
    qual_require(source.index('data,r12_bad,iarl_derived,lc_tag,lc_reason,rac_feedback=replay_and_bind(')<
                 source.index('r12_valid=~jnp.any(r12_bad)')<
                 source.index('jax.lax.cond(r12_valid,r12_update,r12_reject,None)'),'PRE_SGD_ORDER')
    qual_require("reduce_replay(jnp,r12_extra['iarl3_delivered']" in source and
                 "if k.startswith(('lc_loss_','rac_loss_')):" in source and
                 "metrics['rac_loss_shadow_nonfinite_visits']==0" in source and
                 "if k.startswith(('iarl3_','lc_','rac_'))}" in source,'METRIC_ROUTE')
    return dict(scope_symbols=4,held_raise=True,pre_sgd_source_order=True,
                actual_sticky_execution_verified=False)


def fixture_rac_metrics(row):
    """Zero-feedback synthetic callback fixture, never claimed as exposure."""
    r=dict.fromkeys(ledger.metric_schema(),0)
    e=int(row['iarl3_eligible']);pending=int(row['iarl3_cycle_pending_rows'])
    r.update(rac_all_rows=core.ROWS,rac_eligible_rows=e,rac_noneligible_rows=core.ROWS-e,
             rac_pending_rows=pending,rac_not_pending_rows=e-pending,rac_net_zero_rows=e)
    for group,n in (('phase',6),('motion',6),('assoc',3)):
        for j in range(n):
            r[f'rac_{group}_{j}_rows']=int(row[f'iarl3_{group}_{j}'])
    return r


def callback_reader_fixture(root):
    """Exercise the new RAC bridge and reducers with pinned inert V3 fixture inputs."""
    import copy
    import inspect
    import json
    import tempfile
    import numpy as np
    import m463_push_ppo_train as t
    from ..v3 import qualify as q
    from ..lc import qualify as old, integration as lc_integration
    ns,adapters=v3b.build(root)
    qual_require(adapters==lc.ADAPTER,'ADAPTER_PINS')
    ns=dict(ns,ptr_clear_lat_read_ledgers=ledger.exposure)
    src=inspect.getsource(q.callback_fixture)
    tail=src[src.index('    mutations=[]\n'):]
    pairs=(
        ("    fn=types.FunctionType(ns['ptr_clear_lat_chunk_callback'].__code__,private)\n",
         "    fn=rac_callback_factory(ns,private)\n"),
        ("        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n",
         "        new_rolls=[{**lc_fixture_metrics(np,z),**rac_fixture_metrics(z)} for z in rolls]\n"
         "        metrics.update({k:np.asarray([z[k] for z in new_rolls],np.float64) for k in new_rolls[0]})\n"
         "        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n"),
        ("len(result['checks'])==86","len(result['checks'])==110"),
        (tail,
         "    box['j']=0\n"
         "    fresh_report={};fresh_persists=[]\n"
         "    fresh=fn(jax,np,None,monitor,fresh_report,lambda:fresh_persists.append(True))\n"
         "    bad=dict(first_metrics);del bad['rac_all_rows']\n"
         "    rac_reject(lambda:fresh(1,object(),first_env,bad),'RAC_CALLBACK_METRICS')\n"
         "    bad=dict(first_metrics,rac_all_rows=np.asarray(1.,np.float64))\n"
         "    rac_reject(lambda:fresh(1,object(),first_env,bad),'RAC_CALLBACK_METRICS')\n"
         "    bad=dict(first_metrics);bad['rac_all_rows']=bad['rac_all_rows'].copy();bad['rac_all_rows'][0]-=1\n"
         "    rac_reject(lambda:fresh(1,object(),first_env,bad),'RAC_METRIC_LC_CROSS')\n"
         "    a.req(not fresh_report.get('clear_chunks') and not fresh_persists,'RAC_REJECT_SIDE_EFFECT')\n"
         "    return report\n"),
    )
    fixture=h._build(q,'callback_fixture',V3_QUAL_BLOB,pairs,
        {'rac_callback_factory':binding.callback_factory,'lc_fixture_metrics':old.fixture_metrics,
         'rac_fixture_metrics':fixture_rac_metrics,'rac_reject':qual_reject})
    report=fixture(root,ns)
    rows,epochs=report['clear_chunks'],report['clear_epochs']
    result=ledger.exposure(rows,epochs)
    qual_require(len(rows)==8 and len(epochs)==2 and len(result['checks'])==110 and
                 result['decision']=='EXPOSURE_INCONCLUSIVE' and
                 result['rac']['rac_all_rows']==9961472 and
                 result['rac']['rac_negative_rows']==0,'READER_TOTAL')
    for n in range(9):
        qual_require(len(ledger.check_prefix({'clear_chunks':rows[:n]}))==n,'PREFIX')
    bad=copy.deepcopy(rows);bad[0]['rac']['rac_all_rows']-=1
    qual_reject(lambda:ledger.exposure(bad,epochs),'RAC_METRIC_LC_CROSS')
    bad=copy.deepcopy(rows);del bad[0]['rac']['rac_all_rows']
    qual_reject(lambda:ledger.check_prefix({'clear_chunks':bad}),'RAC_METRIC_SCHEMA')
    bad=copy.deepcopy(rows);bad[0]['passed']=False
    qual_reject(lambda:ledger.check_prefix({'clear_chunks':bad}),'RAC_PREFIX_STATUS')
    # Actual projected STOP reader in an isolated temporary root, never runtime OUT.
    with tempfile.TemporaryDirectory(prefix='rac_r5a_reader_',dir=root/'m463_runs') as tmp:
        # Reader source must be bound to the real checkout. Rebind only the
        # read-only wrapper's output root via its underlying exact namespace is
        # deliberately avoided here; test the real partial adapter on a fixture
        # directory by building a private, projected reader function.
        out=Path(tmp)
        source=inspect.getsource(t.ptr_clear_lat_read_partial)
        qual_require(lc.sha(source.encode())==lc.ADAPTER['ptr_clear_lat_read_partial'],'PARTIAL_PIN')
        projected=lc.project_adapter('ptr_clear_lat_read_partial',source)
        scope=dict(vars(t),lc_check_prefix=ledger.check_prefix)
        exec(compile(projected,'<RAC R5A partial fixture>','exec'),scope)
        read=scope['ptr_clear_lat_read_partial']
        auth=dict(id='fixture-only')
        budget=t.PTRClearBudget()
        events=list(t.ptr_clear_schedule())[:10]
        for event in events:
            budget.advance(event)
        r=dict(status='STOP',authorization=auth,promotion_authorized=False,
               operational_rows=[dict(event=e) for e in events],budget=budget.snapshot(),
               artifacts={},clear_chunks=rows[:1])
        f=out/'report.json'
        f.write_text(json.dumps(r,allow_nan=False))
        qual_require(read(out,auth)==dict(status='STOP_PARTIAL',budget=budget.snapshot(),
                     promotion_authorized=False),'PARTIAL_POSITIVE')
        r['clear_chunks'][0]=copy.deepcopy(rows[0])
        r['clear_chunks'][0]['rac']['rac_all_rows']-=1
        f.write_text(json.dumps(r,allow_nan=False))
        qual_reject(lambda:read(out,auth),'RAC_METRIC_LC_CROSS')
    return dict(chunks=8,epochs=2,exposure_checks=110,metric_keys=len(ledger.metric_schema()),
                prefix_lengths=9,callback_mutations=3,reader_mutations=4,
                decision=result['decision'],fixture_only=True,final_artifact_reader_verified=False)


def qualification_main():
    import argparse
    import json
    import os
    import sys
    from importlib.machinery import PathFinder
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    git=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45).decode().strip()
    qual_require(re.fullmatch('[0-9a-f]{40}',args.expected_head) is not None and
                 git('rev-parse','HEAD')==args.expected_head and
                 git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
                 not git('status','--porcelain','--untracked-files=no') and
                 git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==QUAL_ROOT_BLOB,'HEAD')
    out=root/QUAL_OUT
    qual_require(out.parent.is_dir() and not out.parent.is_symlink() and
                 not out.exists() and not out.is_symlink() and
                 not (root/OUT).exists() and not (root/OUT).is_symlink() and
                 t.ssrpc_static_no_native(),'HOLD')
    for fn in (authorization,runtime_main,generated_guard,prepare_environment,reservation,require_context,
               lambda:make_environment(None),lambda:environment_class()):
        qual_reject(fn,'RAC_PRODUCTION_RUNTIME_HELD')
    pre=host_source_preflight(root)
    brax=PathFinder.find_spec('brax',sys.path)
    raw=(Path(brax.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    source,_=generated_source(raw)
    qual_require(lc.sha(source.encode())==pre['generated_sha256'],'GENERATED_REPEAT')
    scope=generated_scope_fixture(source)
    for path in pre['source']:
        if path.endswith('.py'):
            compile((root/path).read_bytes(),path,'exec')
    print('RAC_R5A_GENERATED_SCOPE_PASS '+pre['generated_sha256'],flush=True)
    fixture=callback_reader_fixture(root)
    print('RAC_R5A_CALLBACK_READER_PASS '+lc.canonical(fixture),flush=True)
    qual_require(t.ssrpc_static_no_native() and source_identity(root)==pre['source'] and
                 git('rev-parse','HEAD')==args.expected_head and
                 not git('status','--porcelain','--untracked-files=no'),'FINAL_HOLD')
    report=dict(pre,status='RAC_R5A_SOURCE_QUALIFICATION_PASS',source_head=args.expected_head,
                source_sha256=lc.sha(lc.canonical(pre['source']).encode()),scope=scope,
                callback_reader=fixture,hold_rejections=8,zero_native_execution=True,
                zero_physical_transitions=True,zero_training_optimizer_updates=True,
                loss_gradient_verified=False,native_compiled_model_verified=False,
                dr_actual_verified=False,typed_restore_verified=False,peak_vram_verified=False,
                full_r5_complete=False,promotion_authorized=False)
    payload=(lc.canonical(report)+'\n').encode()
    qual_require(len(payload)<=65536,'REPORT_CAP')
    with out.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print('RAC_R5A_SOURCE_QUALIFICATION_PASS '+lc.sha(payload),flush=True)


# R5D: production binding, still hard-held by authorization=held above.
# No root marker or acceptance is created here. The old source prefix is exact.
import copy
import os
from ..v3 import runtime as v3rt

ROOT=Path(__file__).resolve().parents[3]
ROLE='IARL_RAC1_CHILD_ROLE'
BOOT='IARL_RAC1_BOOTSTRAP_SHA256'
MARKER='H4IARL_RAC1_GO'
LAUNCHER='m463_iarl_rac1_runtime_launcher.sh'
MODULE='research.active_recovery.rac.production'
_CONTEXT=None
R5C_GUARD_BLOB='2e967c5de1c535dd009ac95c681e59fcb4178870'
R5C_ADAPTER_SHA='e64dd34f8f9e0949d519ef2c4e759f66a4cdc16442da2a98ce0ec6a305996ef6'
HELD_GENERATED_SHA='17692cab3c6812c192fed1953d588db826070c426879dceb65140283def121f3'


def require(ok,label):
    if not bool(ok):
        raise RuntimeError('RAC_PRODUCTION_'+label)


def guarded_source(raw):
    source,original=generated_source(raw)
    require(lc.sha(source.encode())==HELD_GENERATED_SHA,'HELD_GENERATED_PIN')
    result=h.project(source,((
        "  raise RuntimeError('IARL_RAC_GENERATED_EXECUTION_HOLD')\n",
        '  from research.active_recovery.rac.production import generated_guard\n'
        '  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n',
    ),))
    compile(result,'<RAC1 guarded generated>','exec')
    return result,original


def validate_inputs(root,auth):
    from ..v3.admission import parent_evidence
    require(authorization(root)==auth and auth_schema(auth)==auth and
            parent_evidence(root)['parent_pins']['m470_fullstate_step_025690112.msgpack']==PARENT,'INPUTS')


def reservation(root,out,auth,*,require_worker):
    import m463_push_ppo_train as t
    root=Path(root).resolve();out=Path(out)
    require(out==root/OUT and out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'RESERVATION')
    require(v3rt.a.read(out/'attempt.json')==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid())
        and os.getpid()!=os.getppid() and os.environ.get(ROLE)=='producer'
        and os.environ.get(BOOT)==t.ssrpc_bootstrap_identity(root),'RESERVATION_PID')
    w=out/'worker.started.json';d=out/'dispatch.started.json'
    require(not d.exists() and not d.is_symlink(),'DISPATCH_USED')
    if require_worker:
        require(v3rt.a.read(w)==dict(authorization=auth,pid=os.getpid()),'WORKER_PID')
    else:
        require(not w.exists() and not w.is_symlink(),'WORKER_USED')


def prepare_environment(root,out,auth,config):
    import m463_push_ppo_train as t
    from .. import runtime as v1rt
    from ..v2 import runtime as v2rt
    global _CONTEXT
    require(_CONTEXT is None and all(m._CONTEXT is None for m in (v1rt,v2rt,v3rt,lc))
        and all(v is None for k,v in vars(t).items() if k.startswith('_PTR') and k.endswith('_CONTEXT'))
        and authorization(root)==auth,'CONTEXT')
    reservation(root,out,auth,require_worker=True)
    _CONTEXT=dict(root=Path(root).resolve(),out=Path(out),auth=copy.deepcopy(auth),config=config,
                  environment=None,callbacks=None,env_type=None)


def require_context():
    ctx=_CONTEXT
    if ctx is None:
        held()
    require(authorization(ctx['root'])==ctx['auth'],'CONTEXT_AUTH')
    reservation(ctx['root'],ctx['out'],ctx['auth'],require_worker=True)
    return ctx


def bind_callbacks(env,audit,abort,chunk):
    ctx=require_context()
    require(ctx['environment'] is env and ctx['callbacks'] is None and
            all(callable(x) for x in (audit,abort,chunk)),'CALLBACK_BIND')
    ctx['callbacks']=(audit,abort,chunk)


def generated_guard(audit,generated_file,environment,resume,abort_fn,chunk_fn):
    ctx=require_context()
    import m463_push_ppo_train as t
    from ..v3.admission import parent_evidence
    root=ctx['root'];out=ctx['out'];auth=ctx['auth']
    require(ctx['environment'] is environment and type(environment) is ctx['env_type']
        and ctx['callbacks'] is not None and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn))),'GENERATED_BIND')
    layout=getattr(environment,'_rac_layout',None)
    require(type(layout) is tuple and len(layout)==4 and
        getattr(environment,'_iarl3_native_layout',None)==(environment._left_foot_geom_id,environment._right_foot_geom_id,environment._floor_geom_id),'NATIVE_LAYOUT')
    require(getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl' and
        getattr(environment,'_r12_red_timing',False) is True and getattr(environment,'_r12',False) is True and
        getattr(environment,'_h4_arm',None)=='control','ENV_FLAGS')
    require(getattr(audit,'ptr_auth',None)==auth and Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py'
        and Path(resume).resolve()==root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL,'GENERATED_PATH')
    v3rt.a.pin(Path(generated_file),auth['generated_sha256']);v3rt.a.pin(Path(resume),PARENT)
    r=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    require(r['status']=='RUNNING' and r['authorization']==auth and r['spec']==spec()
        and r['parent']==parent_evidence(root) and r['budget']==t.PTRClearBudget().snapshot()
        and not r['operational_rows'] and not r['artifacts'] and not r['clear_chunks'] and not r['clear_epochs'],'INITIAL_REPORT')
    t.h4x_write_json(out/'dispatch.started.json',t.ptr_r4b_dispatch_receipt(v3rt.a.read(out/'attempt.json'),
                      v3rt.a.read(out/'worker.started.json')),exclusive=True)


def build(root):
    """Exact R5C adapter source; bind into private RAC production namespace."""
    from . import qualify_guard as q
    factory=h._build(q,'held_worker_projection',R5C_GUARD_BLOB,(
        ('    del ns\n    return sources\n','    return ns,sources\n'),
    ))
    ns,sources=factory(Path(root))
    require(lc.sha(lc.canonical(sources).encode())==R5C_ADAPTER_SHA,'ADAPTER_PIN')
    ns.update(__name__=MODULE,PTR_CLEAR_LAT_OUT=OUT,PTR_CLEAR_LAT_ROLE=ROLE,PTR_CLEAR_LAT_BOOT=BOOT,
        ptr_clear_lat_authorization=authorization,ptr_clear_lat_validate_inputs=validate_inputs,
        ptr_clear_lat_reservation=reservation,ptr_clear_lat_prepare_environment=prepare_environment,
        ptr_clear_lat_make_environment=make_environment,ptr_clear_lat_bind_callbacks=bind_callbacks,
        ptr_clear_lat_guarded_generated_source=guarded_source,ptr_clear_lat_spec=spec,
        ptr_clear_lat_project_state=project_state,ptr_clear_lat_read_ledgers=ledger.exposure,
        lc_check_prefix=ledger.check_prefix,rac_wrap_audit=wrap_audit)
    ns['_rac_raw_callback']=ns['ptr_clear_lat_chunk_callback']
    ns['ptr_clear_lat_chunk_callback']=binding.callback_factory(ns)
    require(all(ns[n].__globals__ is ns for n in sources if n!='ptr_clear_lat_chunk_callback'),'NAMESPACE')
    return ns,sources


def runtime_main(argv):
    # No real dispatch while authorization=held. Later explicit GO must bind
    # accepted R5D evidence, exact runtime manifest and root-only marker.
    auth=authorization(ROOT)
    v3rt.role_conflicts()
    require(lc.ROLE not in os.environ and lc.BOOT not in os.environ,'LC_ROLE_CONFLICT')
    ns,sources=build(ROOT)
    from importlib.machinery import PathFinder
    brax=PathFinder.find_spec('brax')
    require(brax is not None and brax.origin is not None,'BRAX_SPEC')
    base=Path(brax.origin).resolve().parent
    for rel,blob in lc.qualification(ROOT)['dependency_blobs'].items():
        require(h.git_blob((base/rel).read_bytes())==blob,'DEPENDENCY '+rel)
    source,_=guarded_source((base/'training/agents/ppo/train.py').read_bytes())
    require(lc.sha(source.encode())==auth['generated_sha256'],'GUARDED_GENERATED_PIN')
    return ns['ptr_clear_lat_runtime_main'](argv)


# Pre-R6 provenance admission. No authorization is activated by this section.
# The sole future activation is the final assignment, in a separately approved
# source commit before the distinct root-only RAC1 marker.
R5D_HEAD='43ebea4aee041d5c7915d478a2def3292e558e75'
R5D_SOURCE_SHA='37b9544bade78d2ce4bc4fc903471125e0142bca05c421a54478b5f67861145e'
R5D_GENERATED_SHA='ffe1aeba6593f4a08c3c3655c66718952e1eb77bf6e694312d29c4705794236f'
R5D_EVIDENCE=Path('docs/research_rules/evidence/M41_R5D')
R5D_STEM='m470_h4_m41_rac_r5d_qual'
R5D_PINS={
    '.json':'a7378addecddd216a0ea07f6a1d9a08b61f574bb84e04bde2b3e097e8826f957',
    '_outer.log':'30099c2da079d1f267e8716be26295601bf9930b7b9b61c692c36604ede86bb7',
    '_outer.receipt.json':'3325be33385a5a307fe0719187494e757f6a878ac52e762dd463d7e36c7d61b0',
}
R5D_PRODUCTION='research/active_recovery/rac/production.py'


def r5d_evidence(root):
    """Read-only archived evidence, valid even after native imports."""
    import json
    root=Path(root).resolve()
    raw={}
    for suffix,sha in R5D_PINS.items():
        f=root/R5D_EVIDENCE/(R5D_STEM+suffix)
        require(f.is_file() and not f.is_symlink(),'R5D_EVIDENCE_PATH')
        raw[suffix]=f.read_bytes()
        require(lc.sha(raw[suffix])==sha,'R5D_EVIDENCE_PIN')
    q=json.loads(raw['.json']);o=json.loads(raw['_outer.receipt.json'])
    log=raw['_outer.log'].splitlines()
    require(q['status']=='RAC_R5D_PRODUCTION_QUALIFICATION_PASS'
        and q['source_head']==o['source_head']==R5D_HEAD
        and q['source_sha256']==R5D_SOURCE_SHA
        and len(q['source'])==95
        and lc.sha(lc.canonical(q['source']).encode())==R5D_SOURCE_SHA
        and q['generated_sha256']==R5D_GENERATED_SHA
        and q['held_generated_sha256']==HELD_GENERATED_SHA
        and q['parent_sha256']==PARENT
        and q['r5c_report_sha256']=='b30f26e028a7ad7305b0cddee2346f7dac5e9ddce04460431a036b4e7ba3dadd'
        and set(q['adapter'])==set(lc.ADAPTER)
        and lc.sha(lc.canonical(q['adapter']).encode())==R5C_ADAPTER_SHA,
        'R5D_REPORT')
    require(q['guard']==dict(dr_edges=3,dr_reject_before_audit=True,fixture_only=True,negative=6,positive=1)
        and q['reader']==dict(complete_positive=True,exposure_checks=110,fixture_only=True,negative=5,
                             preterminal_positive=True,real_checkpoint_reader_verified=False),'R5D_FIXTURE')
    require(all(q[k] is True for k in ('runtime_held','zero_native_execution','zero_physical_transitions','zero_training_optimizer_updates'))
        and all(q[k] is False for k in ('training_authorized','promotion_authorized','full_r5_complete',
                    'typed_restore_verified','native_step_witness_verified','full_rollout_peak_vram_verified')),
        'R5D_HOLD_FLAGS')
    require(o['status']=='CAPTURE_COMPLETE' and o['outer_rc']==o['tee_rc']==0
        and o['host_report_sha256']==R5D_PINS['.json'] and o['outer_log_sha256']==R5D_PINS['_outer.log']
        and o['stored_log_bytes']==len(raw['_outer.log'])
        and o['zero_native_execution'] is True and o['zero_training_optimizer_updates'] is True
        and o['promotion_authorized'] is False
        and log.count(('RAC_R5D_PRODUCTION_QUALIFICATION_PASS '+R5D_PINS['.json']).encode())==1
        and log[-1:]==[b'RAC_R5D_HOST_EXIT_OK'],'R5D_RECEIPT')
    return q


def runtime_manifest(root):
    """Pin actual tracked runtime bytes, not a normalized or host-only hash.
    No static_no_native call: the worker rechecks authorization after imports.
    Only this production module may extend its exact R5D byte prefix.
    """
    root=Path(root).resolve();q=r5d_evidence(root)
    expected=dict(q['source'])
    expected.update({str(R5D_EVIDENCE/(R5D_STEM+s)):v for s,v in R5D_PINS.items()})
    require(len(expected)==98 and R5D_PRODUCTION in expected and LAUNCHER in expected,'RUNTIME_INVENTORY')
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=root,timeout=45)
    tree=git('ls-tree','-r','-z','HEAD','--','research/active_recovery',*sorted(expected))
    blobs={}
    for entry in tree.split(b'\0'):
        if not entry:continue
        meta,name=entry.split(b'\t',1);mode,kind,blob=meta.decode().split()
        name=name.decode()
        if name not in expected and not (name.startswith('research/active_recovery/') and name.endswith('.py')):
            continue
        require(kind=='blob' and mode in ('100644','100755') and name not in blobs,'RUNTIME_TREE')
        blobs[name]=blob
    require(set(blobs)==set(expected),'RUNTIME_INVENTORY')
    actual={str(f.relative_to(root)) for f in (root/'research/active_recovery').rglob('*.py')}
    require(actual=={n for n in expected if n.startswith('research/active_recovery/') and n.endswith('.py')},
            'RUNTIME_PY_INVENTORY')
    pins={}
    for name,sha in expected.items():
        f=root/name
        require(f.is_file() and not f.is_symlink(),'RUNTIME_PATH '+name)
        data=f.read_bytes()
        require(h.git_blob(data)==blobs[name],'RUNTIME_TRACKED '+name)
        pins[name]=lc.sha(data)
        if name==R5D_PRODUCTION:
            before=git('show',R5D_HEAD+':'+name)
            require(lc.sha(before)==sha and data.startswith(before),'RUNTIME_PRODUCTION_PREFIX')
        else:
            require(pins[name]==sha,'RUNTIME_R5D_SOURCE '+name)
    return q,dict(sorted(pins.items()))


def prospective_authorization(root):
    """Requires a separate exact root-only RAC1 GO; never grants GO itself."""
    import m463_push_ppo_train as t
    root=Path(root).resolve()
    auth=auth_schema(t.ptr_clear_root_marker(root,MARKER))
    q,pins=runtime_manifest(root)
    require(auth['source_sha256']==lc.sha(lc.canonical(pins).encode())
        and auth['generated_sha256']==q['generated_sha256']==R5D_GENERATED_SHA
        and auth['launcher_sha256']==pins[LAUNCHER]
        and auth['static_sha256']==R5D_PINS['.json'],'RUNTIME_AUTH_SOURCE')
    return auth


authorization=prospective_authorization


# R6 STOP correction: held source-only projection of exact failed trainer.
# Never attach this to a runtime or a consumed marker.
def r6_packed_held_source(source):
    """Preserve metric keys/dtypes/values, reducing wide scan/cond interfaces.
    This is a proposed transport correction, not native CUDA qualification.
    """
    if hashlib.sha256(source.encode()).hexdigest() != R5D_GENERATED_SHA:
        raise RuntimeError('RAC_R6_FAILED_GENERATED_PIN')
    helpers = """  def rac_metric_groups(metrics, by_reduction=False):
    groups = {}
    for name in sorted(metrics):
      v = metrics[name]
      mode = ('keep' if name.startswith(('iarl3_','lc_','rac_')) else
              'sum' if name.startswith(('r12_','ptr_')) else 'mean') if by_reduction else 'keep'
      sig = (mode, str(v.dtype), tuple(v.shape), bool(getattr(v,'weak_type',False)))
      groups.setdefault(sig, []).append(name)
    for sig, names in sorted(groups.items()):
      for start in range(0,len(names),32):
        yield sig[0], tuple(names[start:start+32])

  def rac_pack(metrics, by_reduction=False, zeros=False):
    packed = {}
    for mode, names in rac_metric_groups(metrics, by_reduction):
      if zeros:
        v = metrics[names[0]]
        packed[names] = jnp.zeros(v.shape+(len(names),),v.dtype)
      else:
        packed[names] = jnp.stack([metrics[n] for n in names],axis=-1)
    return packed

  def rac_unpack(packed):
    return {n:v[...,i] for names,v in packed.items() for i,n in enumerate(names)}

"""
    edits = (
        ('  def minibatch_step(\n', helpers+'  def minibatch_step(\n'),
        ('    return (optimizer_state, params, key), metrics\n\n  def sgd_step(',
         '    return (optimizer_state, params, key), rac_pack(metrics)\n\n  def sgd_step('),
        ('    optimizer_state,params,normalizer_params,metrics=jax.lax.cond(r12_valid,r12_update,r12_reject,None)\n',
         '    optimizer_state,params,normalizer_params,metrics=jax.lax.cond(r12_valid,r12_update,r12_reject,None)\n'
         '    metrics=rac_unpack(metrics)\n'),
        ('        return (out,stop),met\n','        return (out,stop),rac_pack(met,True)\n'),
        ('        met = jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)\n',
         '        met = rac_pack(meta,True,zeros=True)\n'),
        ("""    reduced = jax.tree_util.tree_map(jnp.mean,metrics)
    for k,v in metrics.items():
      if k.startswith(('iarl3_','lc_','rac_')):
        reduced[k] = v
      elif k.startswith(('r12_','ptr_')):
        reduced[k] = jnp.sum(v,axis=0)
    metrics = reduced
    metrics['r12_chunk_failed'] = failed.astype(jnp.float32)
""",
         """    reduced = {}
    for names,v in metrics.items():
      k=names[0]
      if k.startswith(('iarl3_','lc_','rac_')):
        reduced[names]=v
      elif k.startswith(('r12_','ptr_')):
        reduced[names]=jax.vmap(lambda x:jnp.sum(x,axis=0),in_axes=-1,out_axes=-1)(v)
      else:
        reduced[names]=jax.vmap(jnp.mean,in_axes=-1,out_axes=-1)(v)
    metrics=reduced
    metrics[('r12_chunk_failed',)]=failed.astype(jnp.float32)[None]
"""),
        ('      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n',
         '      carry, packed_metrics = h4_chunk(*carry,chunk_rollouts)\n'
         '      metrics = rac_unpack(packed_metrics)\n'),
        ('  from research.active_recovery.rac.production import generated_guard\n'
         '  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n',
         "  raise RuntimeError('RAC_R6_PACKED_EXECUTION_HOLD')\n"),
    )
    result=source
    for old,new in edits:
        if result.count(old)!=1:
            raise RuntimeError('RAC_R6_PACKED_ANCHOR')
        result=result.replace(old,new,1)
    compile(result,'<RAC R6 packed held>','exec')
    return result

# Fail closed after consumed R6; no marker closure or new permission.
authorization=held


# R6-C2: pack only recovery ledger groups; ordinary reductions retain layout.
def r6_selective_held_source(source):
    out=r6_packed_held_source(source)
    edits=(
        ("sig = (mode, str(v.dtype), tuple(v.shape), bool(getattr(v,'weak_type',False)))",
         "sig = (mode, str(v.dtype), tuple(v.shape), bool(getattr(v,'weak_type',False)), "
         "'' if name.startswith(('iarl3_','lc_','rac_')) else name)"),
        ("      if zeros:\n        v = metrics[names[0]]\n",
         "      if len(names)==1:\n        v = metrics[names[0]]\n"
         "        packed[names]=jnp.zeros(v.shape,v.dtype) if zeros else v\n"
         "      elif zeros:\n        v = metrics[names[0]]\n"),
        ("n:v[...,i] for names,v in packed.items() for i,n in enumerate(names)",
         "n:(v if len(names)==1 else v[...,i]) for names,v in packed.items() for i,n in enumerate(names)"),
        ("jax.vmap(lambda x:jnp.sum(x,axis=0),in_axes=-1,out_axes=-1)(v)","jnp.sum(v,axis=0)"),
        ("jax.vmap(jnp.mean,in_axes=-1,out_axes=-1)(v)","jnp.mean(v)"),
        ("metrics[('r12_chunk_failed',)]=failed.astype(jnp.float32)[None]",
         "metrics[('r12_chunk_failed',)]=failed.astype(jnp.float32)"),
    )
    for old,new in edits:
        require(out.count(old)==1,'R6_SELECTIVE_ANCHOR')
        out=out.replace(old,new,1)
    compile(out,'<RAC R6 selective held>','exec')
    require(out.count("raise RuntimeError('RAC_R6_PACKED_EXECUTION_HOLD')")==1,'R6_HOLD')
    return out

authorization=held


# R6-C3: Owner-approved single infrastructure recovery, distinct one-use
# identity. Historical R6 remains consumed; qualified C2 prefix stays exact.
C2_HEAD='32dd61a3c49cde74e176630a476dcc431af5f84a'
C2_PRODUCTION_BLOB='7be80c25f5249e6f818b119f00bc8e7890fb7429'
C2_EVIDENCE=Path('docs/research_rules/evidence/M41_R6C2')
C2_STEM='m470_h4_m41_rac_r6c2_qual'
C2_PINS={
    '.json':'589b01c7c6758b9f9f546e6132b99fd508a6770a6d98775b1c0822e35156e4ce',
    '_outer.log':'5a8c09ab3f22132a98b702bf9b38e4169270a35fcc0fbbb86a9ae152ba2d8c60',
    '_outer.receipt.json':'ab00ee3c41c0b97622ec124a22eb17e43b840bb803f8a20f5a439ceb05299b55',
}
C2_HELD_SHA='7acac75777034a4dc9d74257805704855c7bda699bb5e78713495fb120c4cbf9'
C3_GENERATED_SHA='e6fa1e34b849817da5d5ce56d8318f9183c14ecbf73172eedd6c815a409d59fe'
C2_FIXED=('research/active_recovery/rac/qualify_packed.py','m463_iarl_rac_r6c2_launcher.sh')
C3_ID='H4-M41-IARL-RAC1-C1'
C3_OUT=Path('m463_runs/m470_h4_m41_iarl_rac1_c1')
C3_ROLE='IARL_RAC1_C1_CHILD_ROLE'
C3_BOOT='IARL_RAC1_C1_BOOTSTRAP_SHA256'
C3_MARKER='H4IARL_RAC1_C1_GO'
C3_LAUNCHER='m463_iarl_rac1_c1_runtime_launcher.sh'
_r6_guarded_source=guarded_source
_r6_runtime_main=runtime_main

def c2_evidence(root):
    import json
    root=Path(root).resolve()
    raw={}
    for suffix,sha in C2_PINS.items():
        f=root/C2_EVIDENCE/(C2_STEM+suffix)
        require(f.is_file() and not f.is_symlink(),'C2_EVIDENCE_PATH')
        raw[suffix]=f.read_bytes()
        require(lc.sha(raw[suffix])==sha,'C2_EVIDENCE_PIN')
    q=json.loads(raw['.json']);o=json.loads(raw['_outer.receipt.json'])
    log=raw['_outer.log'].splitlines()
    require(q['status']=='RAC_R6C2_PACKED_FIXTURE_PASS' and
        q['source_head']==o['source_head']==C2_HEAD and
        q['original_sha256']==R5D_GENERATED_SHA and q['corrected_sha256']==C2_HELD_SHA and
        q['jax']==q['jaxlib']=='0.4.35' and q['backend']=='gpu' and q['sticky_cases']==11 and
        q['loss_scan']==dict(cases=2,metric_keys=236,synthetic_only=True) and
        q['wide']==dict(schema_keys=2471,packed_leaves=81,stablehlo_bytes=563333,
            stablehlo_sha256='5001a20a9e5c441be1d61d0ee59b84a65d45511c82aa93f592ff9345af551404',
            synthetic_only=True,actual_kernel_argument_count_verified=False),'C2_REPORT')
    require(len(q['gpu_samples'])==4 and all(g['name']=='NVIDIA GeForce RTX 3060' and
        g['total_mib']==12288 and 0<=g['used_mib']<.95*12288 for g in q['gpu_samples']),'C2_GPU')
    require(all(q[k] is True for k in ('runtime_held','zero_native_execution',
        'zero_physical_transitions','zero_training_optimizer_updates')) and
        all(q[k] is False for k in ('training_authorized','promotion_authorized',
        'full_production_lowering_verified','actual_production_metric_shapes_verified',
        'actual_reader_verified','full_rollout_peak_vram_verified')),'C2_HOLD_FLAGS')
    require(o['status']=='CAPTURE_COMPLETE' and o['outer_rc']==o['tee_rc']==0 and
        o['host_report_sha256']==C2_PINS['.json'] and o['outer_log_sha256']==C2_PINS['_outer.log'] and
        o['stored_log_bytes']==len(raw['_outer.log']) and o['zero_native_execution'] is True and
        o['zero_training_optimizer_updates'] is True and o['promotion_authorized'] is False and
        log.count(('RAC_R6C2_PACKED_FIXTURE_PASS '+C2_PINS['.json']).encode())==1 and
        log[-1:]==[b'RAC_R6C2_HOST_EXIT_OK'],'C2_RECEIPT')
    return q

def c3_guarded_source(raw):
    original_guarded,original=_r6_guarded_source(raw)
    held_source=r6_selective_held_source(original_guarded)
    require(lc.sha(held_source.encode())==C2_HELD_SHA,'C3_HELD_PIN')
    hold="  raise RuntimeError('RAC_R6_PACKED_EXECUTION_HOLD')\n"
    guard=('  from research.active_recovery.rac.production import generated_guard\n'
           '  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n')
    result=h.project(held_source,((hold,guard),))
    require(h.project(result,((guard,hold),))==held_source and
            lc.sha(result.encode())==C3_GENERATED_SHA,'C3_GENERATED_PIN')
    compile(result,'<RAC C3 guarded generated>','exec')
    return result,original

def c3_manifest(root):
    """Original R5D source inventory + exact C2 additions + new launcher.
    Read-only after native imports; every tracked byte and inventory is checked.
    """
    root=Path(root).resolve();q=r5d_evidence(root);c2_evidence(root)
    expected=dict(q['source'])
    expected.update({str(R5D_EVIDENCE/(R5D_STEM+s)):v for s,v in R5D_PINS.items()})
    expected.update({str(C2_EVIDENCE/(C2_STEM+s)):v for s,v in C2_PINS.items()})
    require(len(expected)==101,'C3_BASE_INVENTORY')
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=root,timeout=45)
    for name in C2_FIXED:
        expected[name]=lc.sha(git('show',C2_HEAD+':'+name))
    expected[C3_LAUNCHER]=None
    require(len(expected)==104 and R5D_PRODUCTION in expected,'C3_INVENTORY')
    tree=git('ls-tree','-r','-z','HEAD','--','research/active_recovery',*sorted(expected))
    blobs={}
    for entry in tree.split(b'\0'):
        if not entry:continue
        meta,name=entry.split(b'\t',1);mode,kind,blob=meta.decode().split()
        name=name.decode()
        if name not in expected and not (name.startswith('research/active_recovery/') and name.endswith('.py')):
            continue
        require(kind=='blob' and mode in ('100644','100755') and name not in blobs,'C3_TREE')
        blobs[name]=blob
    require(set(blobs)==set(expected),'C3_INVENTORY')
    actual={str(f.relative_to(root)) for f in (root/'research/active_recovery').rglob('*.py')}
    require(actual=={n for n in expected if n.startswith('research/active_recovery/') and n.endswith('.py')},
            'C3_PY_INVENTORY')
    pins={}
    for name,sha in expected.items():
        f=root/name
        require(f.is_file() and not f.is_symlink(),'C3_PATH '+name)
        data=f.read_bytes()
        require(h.git_blob(data)==blobs[name],'C3_TRACKED '+name)
        pins[name]=lc.sha(data)
        if name==R5D_PRODUCTION:
            before=git('show',R5D_HEAD+':'+name)
            c2=git('show',C2_HEAD+':'+name)
            require(lc.sha(before)==sha and h.git_blob(c2)==C2_PRODUCTION_BLOB and
                c2.startswith(before) and data.startswith(c2),'C3_PRODUCTION_PREFIX')
        elif name!=C3_LAUNCHER:
            require(pins[name]==sha,'C3_SOURCE '+name)
    return dict(sorted(pins.items()))

def c3_authorization(root):
    import m463_push_ppo_train as t
    root=Path(root).resolve()
    auth=auth_schema(t.ptr_clear_root_marker(root,C3_MARKER))
    pins=c3_manifest(root)
    require(auth['source_sha256']==lc.sha(lc.canonical(pins).encode()) and
        auth['generated_sha256']==C3_GENERATED_SHA and
        auth['launcher_sha256']==pins[C3_LAUNCHER] and
        auth['static_sha256']==C2_PINS['.json'],'C3_AUTH_SOURCE')
    return auth

def c3_runtime_main(argv):
    require('IARL_RAC1_CHILD_ROLE' not in os.environ and
            'IARL_RAC1_BOOTSTRAP_SHA256' not in os.environ,'C3_OLD_ROLE_CONFLICT')
    return _r6_runtime_main(argv)

# Same production worker/adapters/reader, exact R5D adapter digest; all new
# identity fields are resolved through module globals and private namespace.
ID=C3_ID
OUT=C3_OUT
ROLE=C3_ROLE
BOOT=C3_BOOT
MARKER=C3_MARKER
LAUNCHER=C3_LAUNCHER
guarded_source=c3_guarded_source
runtime_main=c3_runtime_main
# Exact root-only marker is still required; this assignment cannot issue GO.
authorization=c3_authorization
