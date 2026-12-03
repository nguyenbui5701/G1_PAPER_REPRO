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
    fixed=set(t.PTR_SOURCE_NAMES)|{str(Path('research/active_recovery/rac')/n) for n in RAC_FILES}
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
