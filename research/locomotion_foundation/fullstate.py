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


# MJX Data/Contact are JAX dataclasses, not Flax serialization registrations.
# Serialize dynamic leaves explicitly; a trusted typed template supplies static
# metadata. The reader never imports pickle or instantiates untrusted types.
LEAF_MAGIC=b'LF0LEAF1\n'


def leaf_packet(jax,np,state,max_bytes):
    import json,struct
    pairs,structure=jax.tree_util.tree_flatten_with_path(state)
    header=dict(structure_sha256=hashlib.sha256(str(structure).encode()).hexdigest(),leaves=[])
    buffers=[]
    size=0
    for path,value in pairs:
        a=np.asarray(value)
        if a.dtype.kind not in 'biufc' or not np.isfinite(a).all():
            raise ValueError('snapshot leaf dtype/value')
        name=jax.tree_util.keystr(path)
        raw=a.tobytes(order='C')
        size+=len(raw)
        if size>max_bytes: raise ValueError('snapshot cap')
        header['leaves'].append(dict(path=name,dtype=a.dtype.str,shape=list(a.shape),bytes=len(raw),
                                     sha256=hashlib.sha256(raw).hexdigest()))
        buffers.append(raw)
    meta=json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if len(meta)>max_bytes or len(LEAF_MAGIC)+8+len(meta)+size>max_bytes:
        raise ValueError('snapshot cap')
    return LEAF_MAGIC+struct.pack('>Q',len(meta))+meta+b''.join(buffers)


def decode_leaf_packet(np,raw):
    import json,struct
    if not raw.startswith(LEAF_MAGIC) or len(raw)<len(LEAF_MAGIC)+8:
        raise ValueError('snapshot magic')
    pos=len(LEAF_MAGIC)
    n=struct.unpack('>Q',raw[pos:pos+8])[0]
    pos+=8
    if not 0<n<=len(raw)-pos:
        raise ValueError('snapshot header size')
    meta=raw[pos:pos+n]
    header=json.loads(meta)
    if (type(header) is not dict or set(header)!={'structure_sha256','leaves'}
        or json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode()!=meta):
        raise ValueError('snapshot header')
    pos+=n
    arrays={}
    for row in header['leaves']:
        if type(row) is not dict or set(row)!={'path','dtype','shape','bytes','sha256'}:
            raise ValueError('snapshot leaf header')
        path=row['path']; shape=row['shape']; count=row['bytes']
        if type(path) is not str or path in arrays or type(shape) is not list or any(type(x) is not int or x<0 for x in shape):
            raise ValueError('snapshot leaf identity')
        dt=np.dtype(row['dtype'])
        if dt.kind not in 'biufc' or type(count) is not int or count!=__import__('math').prod(shape)*dt.itemsize or count>len(raw)-pos:
            raise ValueError('snapshot leaf bounds')
        buf=raw[pos:pos+count]
        pos+=count
        if hashlib.sha256(buf).hexdigest()!=row['sha256']:
            raise ValueError('snapshot leaf digest')
        a=np.frombuffer(buf,dtype=dt).reshape(shape)
        if not np.isfinite(a).all(): raise ValueError('snapshot leaf finite')
        arrays[path]=a
    if pos!=len(raw) or not arrays: raise ValueError('snapshot trailing bytes')
    return header,arrays


class TypedLeafSerializer:
    """Adapter for existing snapshot interface, explicit leaf format."""
    def __init__(self,jax,np,max_bytes):
        self.jax,self.np,self.max_bytes=jax,np,max_bytes

    def to_bytes(self,state):
        return leaf_packet(self.jax,self.np,state,self.max_bytes)

    def from_bytes(self,template,raw):
        if len(raw)>self.max_bytes: raise ValueError('snapshot cap')
        header,arrays=decode_leaf_packet(self.np,raw)
        pairs,structure=self.jax.tree_util.tree_flatten_with_path(template)
        if header['structure_sha256']!=hashlib.sha256(str(structure).encode()).hexdigest():
            raise ValueError('snapshot static identity')
        values=[]
        paths=[]
        for path,value in pairs:
            name=self.jax.tree_util.keystr(path); paths.append(name)
            a=arrays[name]
            old=self.np.asarray(value)
            if a.dtype!=old.dtype or a.shape!=old.shape:
                raise ValueError('snapshot template leaf mismatch')
            values.append(type(value)(a.item()) if type(value) in (int,float,bool) else a.copy())
        if paths!=list(arrays): raise ValueError('snapshot leaf inventory')
        return self.jax.tree_util.tree_unflatten(structure,values)
