"""Isolated V3 constructor binding; held without distinct runtime context."""
import inspect,textwrap
from . import config as c
from ..v2.admission import parent_evidence,verify_typed_payload
from ..binding import patch
from ..runtime import constructor_source,constructor_definitions,project_constructors

def initialize_v3(environment,config):
    from . import runtime as rt
    from .env import bind_native_layout
    ctx=rt.require_runtime_context()
    rt.a.req(type(environment) is ctx['env_type'],'V3_CONSTRUCTOR_TYPE')
    import m463_coverage_env as legacy
    defs=constructor_definitions(constructor_source(ctx['root']))
    for name,definition in defs.items():
        rt.a.req(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'V3_CONSTRUCTOR_SOURCE')
    init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,rt.constructor_admission)
    init(environment,arm='ctrl',config=config)
    bind_native_layout(environment,environment._mj_model)

def bound_factory():
    from . import env
    raw=inspect.getsource(env.make_environment)
    old="            raise RuntimeError('IARL_V3_CONSTRUCTOR_HOLD')\n"
    new="            initialize_v3(self,config)\n"
    result=patch(raw,((old,new),))
    if patch(result,((new,old),))!=raw:raise RuntimeError('IARL3_FACTORY_REVERSE')
    ns=dict(vars(env),initialize_v3=initialize_v3)
    exec(compile(result,'<IARL3 guarded factory>','exec'),ns)
    return ns['make_environment']

def environment_class():
    from .runtime import require_runtime_context
    require_runtime_context()
    import m463_coverage_env as legacy
    import jax.numpy as xp
    return bound_factory()(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample)

def project_state(state,jax,np,*,reset=False):
    from .state import fields_init
    from m463_push_ppo_train import ptr_clear_project_state
    schema=fields_init(np);info=dict(state.info)
    if {k for k in info if k.startswith(c.PREFIX)}!=set(schema) or any(k.startswith(('iarl_','iarl2_')) for k in info):
        raise RuntimeError('IARL3_STATE_KEYS')
    for k,v in schema.items():
        q=info.pop(k)
        if q.shape!=(1,8192)+v.shape or np.dtype(q.dtype)!=v.dtype:raise RuntimeError('IARL3_STATE_SCHEMA '+k)
        if reset and not np.all(np.asarray(jax.device_get(q))==v):raise RuntimeError('IARL3_STATE_RESET '+k)
    return ptr_clear_project_state(state.replace(info=info),jax,np,reset=reset)
