"""Held LF1 state evidence primitives. No native dispatch, update or commit."""
import hashlib
from .lf1_p0 import ROWS, UPDATES, ROLLOUTS, MAX_BLOCKS, need
from .fullstate import decode_leaf_packet

CAP=1073741824
FIELDS={'params','optimizer','normalizer','environment','collector_key','sgd_key',
        'env_steps','optimizer_updates','rollouts'}
FROZEN=('params','optimizer','normalizer','sgd_key')
CARRY=('environment','collector_key')

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def read_state(np,raw,expected,rollout,*,pilot_held=False):
    need(type(raw) is bytes and 0<len(raw)<=CAP and sha(raw)==expected,'state digest/bound')
    need(type(pilot_held) is bool,'state pilot scope')
    rows,max_rollouts=ROWS,MAX_BLOCKS*ROLLOUTS
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        rows,max_rollouts=proposal['controls'],1
        need((rows,proposal['updates'])==(8192,UPDATES),'state pilot contract')
    need(type(rollout) is int and 0<=rollout<=max_rollouts,'state rollout')
    h,a=decode_leaf_packet(np,raw)
    groups={name:{k:v for k,v in a.items() if k=="['"+name+"']" or
                  k.startswith("['"+name+"'][") or k.startswith("['"+name+"'].")}
            for name in FIELDS}
    need(all(groups.values()) and sum(map(len,groups.values()))==len(a),'state field inventory')
    for name,value in (('rollouts',rollout),('env_steps',rollout*rows),
                       ('optimizer_updates',rollout*UPDATES)):
        k="['"+name+"']";v=groups[name].get(k)
        need(len(groups[name])==1 and v is not None and v.shape==() and
             v.dtype.kind in 'iu' and int(v)==value,'state counter '+name)
    for name in ('collector_key','sgd_key'):
        k="['"+name+"']";v=groups[name].get(k)
        need(len(groups[name])==1 and v is not None and v.shape==(2,) and
             v.dtype==np.uint32,'state RNG '+name)
    schema=[(x['path'],x['dtype'],x['shape']) for x in h['leaves']]
    return h['structure_sha256'],schema,groups

def exact(a,b,label):
    need(set(a)==set(b),'leaf inventory '+label)
    for key,x in a.items():
        y=b[key]
        # Numeric equality alone accepts signed-zero changes.
        need(x.dtype==y.dtype and x.shape==y.shape,'leaf bytes '+label+' '+key)
        # Compare logical C-order bytes; lane/time slices need not be contiguous.
        if x.flags.c_contiguous and y.flags.c_contiguous:
            same=memoryview(x.reshape(-1)).cast('B')==memoryview(y.reshape(-1)).cast('B')
        else:
            same=x.tobytes(order='C')==y.tobytes(order='C')
        need(same,'leaf bytes '+label+' '+key)

def bind_rollout(np,before,collected,after,weights,*,rollout,expected,pilot_held=False):
    """Bind actual typed bytes, not a producer's self-reported PASS.
    collected is the fullstate immediately after collection, before any
    normalizer/optimizer mutation, with counters still equal to before.
    after is the fullstate following all 40 candidate updates.
    This proves persisted leaf continuity only, not Adam or RNG correctness.
    """
    need(type(expected) is dict and set(expected)=={'before','collected','after','weights'},
         'state receipt inventory')
    b=read_state(np,before,expected['before'],rollout,pilot_held=pilot_held)
    c=read_state(np,collected,expected['collected'],rollout,pilot_held=pilot_held)
    a=read_state(np,after,expected['after'],rollout+1,pilot_held=pilot_held)
    need(b[:2]==c[:2]==a[:2],'state schema drift')
    for name in FROZEN:exact(b[2][name],c[2][name],'collection '+name)
    for name in CARRY:exact(c[2][name],a[2][name],'optimizer '+name)
    need(type(weights) is bytes and 0<len(weights)<=268435456 and
         sha(weights)==expected['weights'],'weights digest/bound')
    _,w=decode_leaf_packet(np,weights)
    exact(dict(b[2]['params'],**b[2]['normalizer']),w,'pre-SGD weights')
    return dict(rollout=rollout,**expected,typed_state_edges_verified=True,
                optimizer_evidence_verified=False,rng_replay_verified=False,
                fullstate_parent_bound=False,committed=False,runtime_authorized=False)


def restore_policy_projection(jax,np,raw,expected,rollout,template,device):
    """Verify complete persisted packet, restore only params/normalizer.

    Trusted template is constructed from the pinned network, not from packet
    metadata. This is not a training-environment restore or committed parent.
    """
    _,_,groups=read_state(np,raw,expected,rollout)
    need(type(template) is dict and set(template)=={'params','normalizer'},
         'scientific template fields')
    saved=dict(groups['params'],**groups['normalizer'])
    pairs,structure=jax.tree_util.tree_flatten_with_path(template)
    values=[];paths=[]
    for path,leaf in pairs:
        name=jax.tree_util.keystr(path)
        need(name in saved,'scientific template leaf '+name)
        value=saved[name]
        need(value.dtype==np.dtype(leaf.dtype) and value.shape==tuple(leaf.shape),
             'scientific template dtype/shape '+name)
        paths.append(name)
        values.append(value)
    need(len(paths)==len(saved) and set(paths)==set(saved),'scientific template inventory')
    restored=jax.device_put(jax.tree_util.tree_unflatten(structure,values),device)
    jax.block_until_ready(restored)
    actual,actual_structure=jax.tree_util.tree_flatten_with_path(restored)
    need(actual_structure==structure,'scientific restored structure')
    exact(saved,{jax.tree_util.keystr(k):np.asarray(v) for k,v in actual},
          'scientific restored device bytes')
    return restored


def restore_training_fullstate(jax,np,raw,expected,rollout,template,device):
    """No-reset exact fullstate restore against independently built template.

    Python counters stay host integers; all other leaves go to the device.
    Candidate integrity is not committed-parent admission or runtime authority.
    """
    from .fullstate import leaf_packet
    structure_sha,schema,groups=read_state(np,raw,expected,rollout)
    need(type(template) is dict and set(template)==FIELDS,'training template fields')
    counters={'rollouts','env_steps','optimizer_updates'}
    need(all(type(template[k]) is int and template[k]==0 for k in counters),
         'training abstract host counters')
    saved={k:v for group in groups.values() for k,v in group.items()}
    pairs,structure=jax.tree_util.tree_flatten_with_path(template)
    need(hashlib.sha256(str(structure).encode()).hexdigest()==structure_sha,
         'training template static identity')
    paths=[];values=[];actual_schema=[]
    for path,leaf in pairs:
        name=jax.tree_util.keystr(path)
        need(name in saved,'training template leaf '+name)
        v=saved[name]
        if type(leaf) is int:
            need(name in {"['"+k+"']" for k in counters} and v.shape==()
                 and v.dtype==np.asarray(leaf).dtype,'training host counter dtype')
            value=int(v)
        else:
            need(v.shape==tuple(leaf.shape) and v.dtype==np.dtype(leaf.dtype),
                 'training template dtype/shape '+name)
            value=jax.device_put(v,device)
        paths.append(name);values.append(value)
        actual_schema.append((name,v.dtype.str,list(v.shape)))
    need(paths==list(saved) or (len(paths)==len(saved) and set(paths)==set(saved)),
         'training template inventory')
    need(actual_schema==schema,'training template leaf order/schema')
    restored=jax.tree_util.tree_unflatten(structure,values)
    jax.block_until_ready({k:v for k,v in restored.items() if k not in counters})
    need(all(type(restored[k]) is int for k in counters),'training host counter type')
    # Exact whole-packet comparison includes all MJX leaves and signed zero.
    need(leaf_packet(jax,np,restored,CAP)==raw,'training fullstate device byte identity')
    return restored
