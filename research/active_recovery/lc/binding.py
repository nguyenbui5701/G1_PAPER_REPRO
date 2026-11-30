"""LC1 held callback bridge. No worker, native constructor or dispatch authority."""
import types
from . import integration as lc
from ..v3 import binding as v3_binding, ledger as v3_ledger


def callback_factory(ns, private=None):
    """Keep V3 callback code and globals isolated; attach LC before append/persist."""
    scope=dict(ns if private is None else private)
    original=scope['iarl3_attach']
    pending={'metrics':None, 'attached':False}
    def attach(row, metrics, carry, rows, np):
        z=pending['metrics']
        if z is None or pending['attached']:
            raise RuntimeError('LC_CALLBACK_ATTACH_SCOPE')
        n=row['rollouts']
        if set(z)!=lc.lc_schema() or set(metrics)!=v3_ledger.metric_names():
            raise RuntimeError('LC_CALLBACK_SCHEMA')
        for k,a in z.items():
            if a.shape!=(n,) or not np.isfinite(a).all():
                raise RuntimeError('LC_CALLBACK_ARRAY '+k)
        base=original(row,metrics,carry,rows,np)
        rolls=[{k:float(v[i]) for k,v in {**metrics,**z}.items()} for i in range(n)]
        out=lc.attach_lc_chunk(base,rolls)
        pending['attached']=True
        return out
    scope['iarl3_attach']=attach
    old=ns['ptr_clear_lat_chunk_callback']
    fn=types.FunctionType(old.__code__,scope,old.__name__,old.__defaults__,old.__closure__)
    def factory(jax,np,*args,**kwargs):
        cb=fn(jax,np,*args,**kwargs)
        def callback(j,training_state,env_state,metrics):
            if pending['metrics'] is not None:
                raise RuntimeError('LC_CALLBACK_REENTRY')
            z={k:np.asarray(jax.device_get(v)) for k,v in metrics.items() if k.startswith('lc_')}
            if set(z)!=lc.lc_schema() or any(a.ndim!=1 or not np.isfinite(a).all() for a in z.values()):
                raise RuntimeError('LC_CALLBACK_METRICS')
            pending.update(metrics=z,attached=False)
            try:
                result=cb(j,training_state,env_state,{k:v for k,v in metrics.items() if not k.startswith('lc_')})
                if not pending['attached']:
                    raise RuntimeError('LC_CALLBACK_NOT_ATTACHED')
                return result
            finally:
                pending.update(metrics=None,attached=False)
        return callback
    return factory


def build(root):
    """Historical V3 adapter is reused read-only, not authorized for LC dispatch."""
    ns,source=v3_binding.build(root)
    private=dict(ns)
    private['ptr_clear_lat_read_ledgers']=lc.exposure
    private['ptr_clear_lat_chunk_callback']=callback_factory(ns,private)
    return private,source
