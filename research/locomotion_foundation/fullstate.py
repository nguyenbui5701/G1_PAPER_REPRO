"""Held fullstate checkpoint I/O; typed serialization, no pickle or implicit restore."""
import hashlib
from pathlib import Path
from .foundation_contract import LANES, UNROLL, BLOCK_ROLLOUTS
from .qualification_reader import read_fullstate

FIELDS={'params','optimizer','normalizer','environment','collector_key','sgd_key',
        'env_steps','optimizer_updates','rollouts'}


def check_counters(state):
    if type(state) is not dict or set(state)!=FIELDS:
        raise ValueError('fullstate fields')
    r=state['rollouts']
    if type(r) is not int or r<0 or r%BLOCK_ROLLOUTS:
        raise ValueError('block boundary')
    for k,n in [('env_steps',r*LANES*UNROLL),('optimizer_updates',r*40)]:
        if type(state[k]) is not int or state[k]!=n:
            raise ValueError('counter '+k)
    return r//BLOCK_ROLLOUTS


def write_snapshot(serialization,state,path,max_bytes):
    """Exclusive write; max_bytes must come from approved resource contract."""
    block=check_counters(state)
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError('snapshot cap')
    raw=serialization.to_bytes(state)
    if not raw or len(raw)>max_bytes:
        raise ValueError('snapshot cap exceeded')
    p=Path(path)
    with p.open('xb') as out:
        out.write(raw)
    return dict(block=block,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                env_steps=state['env_steps'],optimizer_updates=state['optimizer_updates'])


def verify_initial_snapshot(serialization,template,path,receipt):
    """Qualification-only roundtrip; never grant a trained-block parent."""
    if type(receipt.get('block')) is not int or receipt['block']!=0 or check_counters(template)!=0:
        raise ValueError('not an initial LF snapshot/template')
    raw=read_fullstate(path,receipt['sha256'],receipt['bytes'])
    state=serialization.from_bytes(template,raw)
    if check_counters(state)!=0 or any(type(receipt.get(k)) is not int or receipt[k]!=0 for k in ('env_steps','optimizer_updates')):
        raise ValueError('initial snapshot counters')
    if serialization.to_bytes(state)!=raw:
        raise ValueError('initial typed roundtrip mismatch')
    return state


def restore_snapshot(serialization,template,path,receipt):
    """Later new-lineage block only; caller must separately verify authority/parent."""
    if type(receipt.get('block')) is not int or receipt['block']<=0:
        raise ValueError('not a trained LF block')
    raw=read_fullstate(path,receipt['sha256'],receipt['bytes'])
    state=serialization.from_bytes(template,raw)
    block=check_counters(state)
    if block!=receipt['block'] or any(state[k]!=receipt[k] for k in ('env_steps','optimizer_updates')):
        raise ValueError('restored counters')
    if serialization.to_bytes(state)!=raw:
        raise ValueError('typed roundtrip mismatch')
    return state


def compare_actual_trees(jax,np,reference,candidate):
    """Compare actual typed leaves and static structure; no tolerance selected.

    Works for host arrays and device arrays; caller provides pinned libraries.
    A dtype/shape/static mismatch is always an error. Numeric tolerance and
    expected inventory must come from a later approved contract.
    """
    a,sa=jax.tree_util.tree_flatten_with_path(reference)
    b,sb=jax.tree_util.tree_flatten_with_path(candidate)
    if sa!=sb or len(a)!=len(b) or not a:
        raise ValueError('fullstate pytree structure')
    rows=[]
    for (pa,va),(pb,vb) in zip(a,b):
        if pa!=pb:
            raise ValueError('fullstate leaf path')
        x,y=np.asarray(va),np.asarray(vb)
        if x.dtype!=y.dtype or x.shape!=y.shape or x.dtype.kind not in 'biufc':
            raise ValueError('fullstate leaf schema '+str(pa))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('fullstate nonfinite '+str(pa))
        exact=bool(np.array_equal(x,y))
        if x.dtype.kind in 'fc':
            # Compute diagnostic difference in wide host dtype.
            wide=np.complex128 if x.dtype.kind=='c' else np.float64
            error=float(np.max(np.abs(x.astype(wide)-y.astype(wide)))) if x.size else 0.
            if not __import__('math').isfinite(error):
                raise ValueError('fullstate error overflow')
        else:
            if not exact: raise ValueError('fullstate discrete mismatch '+str(pa))
            error=0.
        rows.append(dict(path=jax.tree_util.keystr(pa),shape=list(x.shape),
                         dtype=str(x.dtype),exact=exact,max_abs_error=error))
    return dict(leaves=rows,exact=all(r['exact'] for r in rows),comparison_pass=None)


def verify_device_roundtrip(jax,np,serialization,template,path,receipt,device):
    """Zero-step snapshot roundtrip and actual device-leaf identity.

    Uses existing typed snapshot, no reset or extra native rollout.
    Never grants a production parent or changes counters.
    """
    state=verify_initial_snapshot(serialization,template,path,receipt)
    restored=jax.device_put(state,device)
    jax.block_until_ready(restored)
    # device_put converts Python counter leaves to arrays. Preserve the exact
    # host counter schema, while checking all actual values against template.
    for k in ('rollouts','env_steps','optimizer_updates'):
        if int(restored[k])!=template[k]:
            raise ValueError('device counters')
        restored[k]=template[k]
    witness=compare_actual_trees(jax,np,template,restored)
    if not witness['exact']:
        raise ValueError('device fullstate roundtrip')
    return restored,witness
