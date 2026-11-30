"""Separate held constructor and typed M30 restore interfaces.
No V1 context or runtime authorization can activate V2."""
from . import config as c
from .. import train as v1

def constructor_admission(environment,config):
    from .runtime import constructor_admission as claim
    return claim(environment,config)

def require_runtime_context():
    # No context setter, reservation or marker in R3. Even a V1 GO cannot
    # change this gate. Later distinct binding requires explicit Owner GO.
    from .runtime import require_runtime_context as check
    return check()

def constructor_projection(root,legacy_globals,coverage_type):
    from ..runtime import constructor_source,constructor_definitions,project_constructors
    defs=constructor_definitions(constructor_source(root))
    return project_constructors(defs,legacy_globals,coverage_type,constructor_admission)

def initialize_v2(environment,config):
    require_runtime_context()
    # Deliberately unreachable until a new guarded binding is reviewed.
    import inspect,textwrap
    from pathlib import Path
    import m463_coverage_env as legacy
    from ..runtime import constructor_source,constructor_definitions
    from .env import IARLV2HeldCoverageJoystick
    if type(environment) is not IARLV2HeldCoverageJoystick:
        raise RuntimeError('IARL2_CONSTRUCTOR_TYPE')
    root=Path(__file__).resolve().parents[3]
    defs=constructor_definitions(constructor_source(root))
    for name,definition in defs.items():
        actual=textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__))
        if actual.rstrip()!=definition.rstrip():raise RuntimeError('IARL2_CONSTRUCTOR_SOURCE')
    init=constructor_projection(root,vars(legacy),legacy.CoverageJoystick)
    init(environment,arm='ctrl',config=config)

def make_environment(config):
    require_runtime_context()
    from .env import IARLV2HeldCoverageJoystick
    env=IARLV2HeldCoverageJoystick(config=config)
    if type(env) is not IARLV2HeldCoverageJoystick:raise RuntimeError('IARL2_ENV_TYPE')
    return env

def parent_evidence(root):
    p=v1.parent_evidence(root)
    if p['parent_pins']['m470_fullstate_step_025690112.msgpack']!=c.PARENT_SHA:
        raise RuntimeError('IARL2_PARENT')
    return p

def verify_typed_payload(*args,**kwargs):
    # Exact accepted verifier, no weight-only or generic restore route.
    # Binding to actual runtime worker is held until distinct authorization.
    return v1.verify_typed_payload(*args,**kwargs)

def project_state(state,jax,np,*,reset=False):
    from .state import fields_init
    from m463_push_ppo_train import ptr_clear_project_state
    schema=fields_init(np);info=dict(state.info)
    if {k for k in info if k.startswith(c.PREFIX)}!=set(schema) or any(k.startswith('iarl_') for k in info):
        raise RuntimeError('IARL2_STATE_KEYS')
    for k,v in schema.items():
        q=info.pop(k)
        if q.shape!=(1,8192)+v.shape or np.dtype(q.dtype)!=v.dtype:
            raise RuntimeError('IARL2_STATE_SCHEMA '+k)
        if reset and not np.all(np.asarray(jax.device_get(q))==v):
            raise RuntimeError('IARL2_STATE_RESET '+k)
    return ptr_clear_project_state(state.replace(info=info),jax,np,reset=reset)
