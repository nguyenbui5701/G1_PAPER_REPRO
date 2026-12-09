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
