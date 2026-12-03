"""Held RAC callback bridge. No worker, supervisor, or authorization exposed."""
import types
from . import ledger as rac
from ..lc import integration as lc
from ..v3 import binding as v3_binding, ledger as v3_ledger


def callback_factory(ns, private=None):
    scope=dict(ns if private is None else private)
    original=scope['iarl3_attach']
    pending={'metrics':None,'attached':False}
    def attach(row,metrics,carry,rows,np):
        z=pending['metrics']
        if z is None or pending['attached']:
            raise RuntimeError('RAC_CALLBACK_ATTACH_SCOPE')
        n=row['rollouts']
        if set(z)!=(lc.lc_schema()|rac.metric_schema()) or set(metrics)!=v3_ledger.metric_names():
            raise RuntimeError('RAC_CALLBACK_SCHEMA')
        if any(a.shape!=(n,) or not np.isfinite(a).all() for a in z.values()):
            raise RuntimeError('RAC_CALLBACK_ARRAY')
        base=original(row,metrics,carry,rows,np)
        rolls=[{k:float(v[i]) for k,v in {**metrics,**z}.items()} for i in range(n)]
        out=rac.attach_rac_chunk(lc.attach_lc_chunk(base,rolls),rolls)
        pending['attached']=True
        return out
    scope['iarl3_attach']=attach
    old=ns['ptr_clear_lat_chunk_callback']
    fn=types.FunctionType(old.__code__,scope,old.__name__,old.__defaults__,old.__closure__)
    def factory(jax,np,*args,**kwargs):
        cb=fn(jax,np,*args,**kwargs)
        def callback(j,training_state,env_state,metrics):
            if pending['metrics'] is not None:
                raise RuntimeError('RAC_CALLBACK_REENTRY')
            z={k:np.asarray(jax.device_get(v)) for k,v in metrics.items() if k.startswith(('lc_','rac_'))}
            if set(z)!=(lc.lc_schema()|rac.metric_schema()) or any(a.ndim!=1 or not np.isfinite(a).all() for a in z.values()):
                raise RuntimeError('RAC_CALLBACK_METRICS')
            pending.update(metrics=z,attached=False)
            try:
                result=cb(j,training_state,env_state,{k:v for k,v in metrics.items() if not k.startswith(('lc_','rac_'))})
                if not pending['attached']:
                    raise RuntimeError('RAC_CALLBACK_NOT_ATTACHED')
                return result
            finally:
                pending.update(metrics=None,attached=False)
        return callback
    return factory


def build_held_callback(root):
    """Only callback/reader helpers returned; original runtime remains inaccessible."""
    ns,source=v3_binding.build(root)
    private=dict(ns)
    from .production import project_state, held
    private['ptr_clear_lat_read_ledgers']=rac.exposure
    private['ptr_clear_lat_project_state']=project_state
    for k in ('ptr_clear_lat_authorization','ptr_clear_lat_reservation',
              'ptr_clear_lat_prepare_environment','ptr_clear_lat_make_environment',
              'ptr_clear_lat_worker','ptr_clear_lat_runtime_main'):
        private[k]=held
    return callback_factory(ns,private),source
