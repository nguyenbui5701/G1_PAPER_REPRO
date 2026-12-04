"""CAP1 held production bindings. No legacy authorization is reused."""
import inspect
import textwrap
from pathlib import Path


def require(ok,key):
    if not bool(ok):
        raise RuntimeError('CAP1_PRODUCTION_'+key)


def require_context(root):
    # Deliberately not an LC1/RAC1 context or historical authorization marker.
    # A separate reviewed admission must bind the new exact-source context.
    raise RuntimeError('CAP1_PRODUCTION_RUNTIME_HELD')


class _Constructor:
    """One-use exact class/config claim; no native calls in the claim itself."""
    def __init__(self):
        self.env_type=None
        self.context=None

    def claim(self,environment,config):
        ctx=self.context
        require(ctx is not None and ctx['constructor_attempted'] is True and
                ctx['environment'] is None and ctx['config'] is config and
                type(environment) is self.env_type and
                getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl','CONSTRUCTOR_CLAIM')
        ctx['environment']=environment

    def initialize(self,ctx,environment,config,red_init,bind_layout):
        require(self.context is None and ctx['constructor_attempted'] is False and
                ctx['environment'] is None and ctx['config'] is config and
                ctx['env_type'] is self.env_type and type(environment) is self.env_type,'CONSTRUCTOR_CONTEXT')
        ctx['constructor_attempted']=True
        self.context=ctx
        try:
            red_init(environment,arm='ctrl',config=config)
            require(ctx['environment'] is environment and
                    getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl' and
                    environment._r12_red_timing is True and environment._r12 is True and
                    environment._h4_arm=='control' and environment._m463_stage=='easy_repeat_support' and
                    not environment._ffe,'CONSTRUCTOR_FLAGS')
            bind_layout(environment,environment._mj_model)
        finally:
            self.context=None


def environment_class(root,legacy,xp):
    """Build an unconstructed class from exact frozen constructor/reward sources.

    The projected LC constructor calls CAP1's own hard-held context boundary.
    No import of legacy native modules here: caller provides the admitted module.
    Creating this class does not call any environment constructor or step.
    """
    from ..runtime import constructor_source,constructor_definitions,project_constructors
    from ..lc import held as h,integration as lc
    from ..v3 import env
    from .adapters import projected_environment
    root=Path(root).resolve();source=constructor_source(root);raw=source.encode('utf8')
    defs=constructor_definitions(source)
    for name,definition in defs.items():
        require(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'CONSTRUCTOR_SOURCE '+name)
    binder=_Constructor()
    red_init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,binder.claim)
    def initialize(environment,config):
        ctx=require_context(root)  # hard HOLD before actual native constructor
        binder.initialize(ctx,environment,config,red_init,env.bind_native_layout)
    factory=h._build(env,'make_environment',lc.ENV_BLOB,(
        ("            raise RuntimeError('IARL_V3_CONSTRUCTOR_HOLD')\n",'            initialize_cap1(self,config)\n'),
    ),{'initialize_cap1':initialize,'transition':lc.transition()})
    cls=projected_environment(raw,legacy,factory(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample))
    binder.env_type=cls
    require(cls.__init__ is not legacy.PTRClearHeldCoverageJoystick.__init__ and cls.__mro__.count(legacy.CoverageJoystick)==1,'CONSTRUCTOR_MRO')
    return cls


def make_environment(root,config):
    ctx=require_context(root)  # distinct future CAP1 admission only
    require(ctx['config'] is config and ctx['env_type'] is None and ctx['environment'] is None and ctx['constructor_attempted'] is False,'ENV_CONTEXT')
    import m463_coverage_env as legacy
    import jax.numpy as xp
    ctx['env_type']=environment_class(root,legacy,xp)
    result=ctx['env_type'](config=config)
    require(ctx['environment'] is result and type(result) is ctx['env_type'],'ENV_ID')
    return result


def _host_callbacks(out,read_report):
    """Bind existing CAP1 receipts and real first-half ledger bridge.

    The outer production caller must have reserved the output and authenticated
    the legacy report. This helper is not a runtime entry point. Until native
    equivalence is qualified the half guard returns False, never advances L2.
    """
    from .receipt import make_callback
    from .gates import first_half
    chunk=make_callback(out,include_experience=True,include_checkpoint=True)
    def guard(first_epoch_census):
        # The existing epoch_binding.epoch2_tiers independently consumes the
        # census after this guard; no labels from held predictor test are used.
        ok,_=first_half(out,read_report(),first_epoch_census)
        require(type(ok) is bool,'EPOCH_GUARD')
        return ok
    return chunk,guard


def _parent_audit(root,audit):
    """Bind the exact M30 restore verifier before the original audit event."""
    verified=False
    def wrapped(event,**v):
        nonlocal verified
        if event=='restore_payload':
            require(not verified,'PARENT_ONCE')
            import jax
            import numpy as np
            import optax
            from flax import serialization
            from .checkpoint import verify_m30
            verify_m30(root,jax,np,optax,serialization,v['template'],v['payload'])
            result=audit(event,**v)
            verified=True
            return result
        if event in ('initial','epoch','chunk_before','chunk_after','finish'):
            require(verified,'PARENT_REQUIRED')
        return audit(event,**v)
    wrapped.ptr_auth=getattr(audit,'ptr_auth',None)
    return wrapped


def bind_callbacks(root,environment,audit,abort,legacy_chunk):
    ctx=require_context(root)
    require(ctx['environment'] is environment and ctx['callbacks'] is None and all(callable(x) for x in (audit,abort,legacy_chunk)),'CALLBACK_BIND')
    import m463_push_ppo_train as t
    out=Path(ctx['out'])
    chunk,guard=_host_callbacks(out,lambda:t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap']))
    parent_audit=_parent_audit(root,audit)
    ctx['callbacks']=(parent_audit,abort,legacy_chunk,chunk,guard)
    return dict(h4x_audit_fn=parent_audit,cap1_chunk_fn=chunk,cap1_epoch_guard_fn=guard)


def runtime_main(*args,**kwargs):
    raise RuntimeError('CAP1_PRODUCTION_RUNTIME_HELD')
