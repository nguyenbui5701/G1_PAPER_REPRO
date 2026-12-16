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

def continuation_counters(rollout):
    """Exactly one admitted 256x32 pilot followed by full-width rollouts.

    Not a general width-migration policy or a runtime authority. Old readers
    keep their original zero-origin, fixed-width arithmetic.
    """
    need(type(rollout) is int and 1<=rollout<=1+MAX_BLOCKS*ROLLOUTS,
         'LF1 continuation rollout counter')
    return dict(rollouts=rollout,env_steps=8192+(rollout-1)*ROWS,
                optimizer_updates=rollout*UPDATES)


def read_state(np,raw,expected,rollout,*,pilot_held=False,continuation=False):
    need(type(raw) is bytes and 0<len(raw)<=CAP and sha(raw)==expected,'state digest/bound')
    need(type(pilot_held) is bool and type(continuation) is bool and
         not (pilot_held and continuation),'state counter scope')
    rows,max_rollouts=ROWS,MAX_BLOCKS*ROLLOUTS
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        rows,max_rollouts=proposal['controls'],1
        need((rows,proposal['updates'])==(8192,UPDATES),'state pilot contract')
    if continuation:expected_counters=continuation_counters(rollout)
    else:
        need(type(rollout) is int and 0<=rollout<=max_rollouts,'state rollout')
        expected_counters=dict(rollouts=rollout,env_steps=rollout*rows,optimizer_updates=rollout*UPDATES)
    h,a=decode_leaf_packet(np,raw)
    groups={name:{k:v for k,v in a.items() if k=="['"+name+"']" or
                  k.startswith("['"+name+"'][") or k.startswith("['"+name+"'].")}
            for name in FIELDS}
    need(all(groups.values()) and sum(map(len,groups.values()))==len(a),'state field inventory')
    for name,value in expected_counters.items():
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

def bind_rollout(np,before,collected,after,weights,*,rollout,expected,pilot_held=False,continuation=False,return_groups=False):
    """Bind actual typed bytes, not a producer's self-reported PASS.
    collected is the fullstate immediately after collection, before any
    normalizer/optimizer mutation, with counters still equal to before.
    after is the fullstate following all 40 candidate updates.
    This proves persisted leaf continuity only, not Adam or RNG correctness.
    """
    need(type(expected) is dict and set(expected)=={'before','collected','after','weights'},
         'state receipt inventory')
    b=read_state(np,before,expected['before'],rollout,pilot_held=pilot_held,continuation=continuation)
    c=read_state(np,collected,expected['collected'],rollout,pilot_held=pilot_held,continuation=continuation)
    a=read_state(np,after,expected['after'],rollout+1,pilot_held=pilot_held,continuation=continuation)
    need(b[:2]==c[:2]==a[:2],'state schema drift')
    for name in FROZEN:exact(b[2][name],c[2][name],'collection '+name)
    for name in CARRY:exact(c[2][name],a[2][name],'optimizer '+name)
    need(type(weights) is bytes and 0<len(weights)<=268435456 and
         sha(weights)==expected['weights'],'weights digest/bound')
    _,w=decode_leaf_packet(np,weights)
    exact(dict(b[2]['params'],**b[2]['normalizer']),w,'pre-SGD weights')
    need(type(return_groups) is bool,'state decoded group scope')
    report=dict(rollout=rollout,**expected,typed_state_edges_verified=True,
                optimizer_evidence_verified=False,rng_replay_verified=False,
                fullstate_parent_bound=False,committed=False,runtime_authorized=False)
    return (report,(b[2],c[2],a[2])) if return_groups else report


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


def restore_training_fullstate(jax,np,raw,expected,rollout,template,device,*,pilot_held=False,continuation=False):
    """No-reset exact fullstate restore against independently built template.

    Python counters stay host integers; all other leaves go to the device.
    Candidate integrity is not committed-parent admission or runtime authority.
    """
    from .fullstate import leaf_packet
    structure_sha,schema,groups=read_state(np,raw,expected,rollout,pilot_held=pilot_held,continuation=continuation)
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

def assemble_pilot_parent(np,recovered,indexed,trained,*,receipts,original_plan):
    """Assemble a full pilot parent packet from bound, independently reviewed edges.

    The recovered packet supplies the actual MJX carry and its typed structure.
    Indexed packets supply the verified carry anchors and trained learner leaves.
    This does not dispatch, reset, draw RNG, train, or itself grant authority.
    A trusted live template must still verify exact device restore before use.
    """
    import struct
    from .lf1_p0 import canonical,digest
    from .fullstate import LEAF_MAGIC
    from .lf1_p1_chain import anchor_from_state
    need(type(receipts) is dict and set(receipts)=={'recovered','indexed','trained'}
         and digest(original_plan),'pilot parent receipt inventory')
    for name,raw in (('recovered',recovered),('indexed',indexed),('trained',trained)):
        need(receipts[name]==dict(bytes=len(raw),sha256=sha(raw)),'pilot parent receipt '+name)
    r=read_state(np,recovered,receipts['recovered']['sha256'],0,pilot_held=True)
    c=read_state(np,indexed,receipts['indexed']['sha256'],0,pilot_held=True)
    a=read_state(np,trained,receipts['trained']['sha256'],1,pilot_held=True)
    need(c[:2]==a[:2],'pilot parent indexed schema')
    for name in FIELDS-{'environment'}:
        exact(r[2][name],c[2][name],'pilot parent recovered '+name)
    for name in CARRY:
        exact(c[2][name],a[2][name],'pilot parent trained carry '+name)
    exact(anchor_from_state(r[2]),anchor_from_state(c[2]),'pilot parent actual carry anchor')
    env=r[2]['environment'];index=c[2]['environment']
    need(all(x.ndim and x.shape[0]==256 for x in env.values()),'pilot parent full carry width')
    need(index["['environment']['plan_sha256']"].dtype==np.uint8 and
         index["['environment']['plan_sha256']"].shape==(32,) and
         index["['environment']['plan_sha256']"].tobytes()==bytes.fromhex(original_plan) and
         index["['environment']['shard_sha256']"].shape==(4,32) and
         index["['environment']['shard_sha256']"].dtype==np.uint8,'pilot parent original shard index')
    # Reuse validated leaf format and exact full-carry structure. Only replace
    # same-schema non-environment leaves, never reconstruct static types from bytes.
    h,arrays=decode_leaf_packet(np,recovered)
    replacements={k:v for name in FIELDS-{'environment'} for k,v in a[2][name].items()}
    need(set(replacements)==set(arrays)-set(env),'pilot parent replacement inventory')
    buffers=[]
    for row in h['leaves']:
        k=row['path'];x=replacements.get(k,arrays[k])
        need(x.dtype==arrays[k].dtype and x.shape==arrays[k].shape,'pilot parent leaf schema '+k)
        raw=x.tobytes(order='C')
        need(len(raw)==row['bytes'],'pilot parent leaf bytes '+k)
        row['sha256']=sha(raw);buffers.append(raw)
    meta=canonical(h)
    raw=LEAF_MAGIC+struct.pack('>Q',len(meta))+meta+b''.join(buffers)
    result=read_state(np,raw,sha(raw),1,pilot_held=True)
    need(result[:2]==r[:2],'pilot parent fullstate structure')
    exact(result[2]['environment'],env,'pilot parent full carry preserved')
    for name in FIELDS-{'environment'}:
        exact(result[2][name],a[2][name],'pilot parent trained '+name)
    return raw


def restore_continuation_packet(jax,np,raw,template,device):
    """Restore one bounded shard or shared learner against a trusted template.

    Exact leaf order/static structure/dtype/bytes including signed zero.
    No template construction from checkpoint metadata, no reset or SGD.
    Python integers are preserved only where the template declares them.
    """
    h,saved=decode_leaf_packet(np,raw)
    pairs,structure=jax.tree_util.tree_flatten_with_path(template)
    need(h['structure_sha256']==hashlib.sha256(str(structure).encode()).hexdigest()
         and len(pairs)==len(saved),'continuation static template')
    values=[]
    for (path,leaf),row in zip(pairs,h['leaves']):
        name=jax.tree_util.keystr(path)
        need(name==row['path'],'continuation leaf order')
        a=saved[name]
        if type(leaf) is int:
            need(a.shape==() and a.dtype==np.asarray(leaf).dtype,
                 'continuation host counter dtype')
            values.append(int(a))
        else:
            need(hasattr(leaf,'shape') and hasattr(leaf,'dtype') and
                 a.shape==tuple(leaf.shape) and a.dtype==np.dtype(leaf.dtype),
                 'continuation leaf schema '+name)
            values.append(jax.device_put(a,device))
    restored=jax.tree_util.tree_unflatten(structure,values)
    jax.block_until_ready(restored)
    actual,actual_structure=jax.tree_util.tree_flatten_with_path(restored)
    need(actual_structure==structure,'continuation restored structure')
    exact(saved,{jax.tree_util.keystr(k):np.asarray(v) for k,v in actual},
          'continuation device bytes')
    return restored


def continuation_learner_identity(jax,np,learner):
    """Validate shared counters and actual optimizer/normalizer exposure."""
    need(type(learner) is dict and set(learner)==FIELDS-{'environment'},
         'continuation shared learner inventory')
    counters=continuation_counters(learner['rollouts'])
    need(all(type(learner[k]) is int and learner[k]==v for k,v in counters.items()),
         'continuation shared learner counters')
    for name in ('collector_key','sgd_key'):
        a=np.asarray(learner[name])
        need(a.shape==(2,) and a.dtype==np.uint32,'continuation shared RNG '+name)
    leaves=jax.tree_util.tree_flatten_with_path(learner['optimizer'])[0]
    adam=[np.asarray(v) for k,v in leaves if jax.tree_util.keystr(k).endswith('.count')]
    need(len(adam)==1 and adam[0].shape==() and adam[0].dtype.kind in 'iu' and
         int(adam[0])==counters['optimizer_updates'],'continuation actual Adam count')
    n=np.asarray(learner['normalizer'].count)
    need(n.shape==() and n.dtype==np.float32 and float(n)==counters['env_steps'],
         'continuation actual normalizer count')
    return counters


def continuation_shard_keys(np,shard,*,width=64):
    """Validate lane-leading carry and return exact reset-key identity rows."""
    need(type(shard) is dict and set(shard)=={'state','reset_keys','episodes'},
         'continuation carry inventory')
    key=np.asarray(shard['reset_keys']);episodes=np.asarray(shard['episodes'])
    need(key.shape==(width,2) and key.dtype==np.uint32 and
         episodes.shape==(width,) and episodes.dtype==np.int32 and np.all(episodes>=0),
         'continuation lane key/episode schema')
    return [bytes(row) for row in key]


PILOT_PARENT_DIRECTORY='/data/nguyenbui/iarl/lf1_parent_once_f8fbbf77fed0896ba2c780905212aad235c954625d8281dec04c45a6851452e3'
PILOT_PARENT_RECEIPT=dict(bytes=1409,sha256='f54b5c737d7f335e4399ca860c9ecefeac75e1e9da078f682d1e85dd56f5e371')
PILOT_PARENT_FULLSTATE=dict(bytes=46053829,sha256='389637aa35521d9ab6a78babcc0d9a645e39efd42df14874e0b5a7eb61340e8d')


def load_continuation_parent(jax,np,template,device):
    """Exact authenticated pilot parent import; no old reset or learner init.

    Template must come from the pinned native environment and learner shape,
    not from the packet itself. This function grants no execution authority.
    """
    from pathlib import Path
    from .lf1_p1_chain import manifest,read_packet,MANIFEST_CAP
    path=Path(PILOT_PARENT_DIRECTORY)
    receipt=manifest(path/'parent.json',PILOT_PARENT_RECEIPT,MANIFEST_CAP)
    need(receipt['schema']=='LF1_TRAINED_PILOT_PARENT_RECEIPT_V1' and
         receipt['status']=='PARENT_FULLSTATE_ASSEMBLED' and
         receipt['fullstate']==PILOT_PARENT_FULLSTATE and
         receipt['fullstate_path']==str(path/'parent.leaf') and
         receipt['host_fullstate_assembled'] is True and
         receipt['full_carry_shards_verified']==4 and
         receipt['eligible_for_continuation_preflight'] is True and
         receipt['cumulative_rollouts']==1 and receipt['cumulative_transitions']==8192 and
         receipt['cumulative_updates']==40 and receipt['historical_stop_preserved'] is True and
         receipt['runtime_authorized'] is False,'continuation admitted pilot parent receipt')
    raw=read_packet(path/'parent.leaf',PILOT_PARENT_FULLSTATE,CAP)
    state=restore_training_fullstate(jax,np,raw,PILOT_PARENT_FULLSTATE['sha256'],1,
                                    template,device,pilot_held=True)
    learner={k:v for k,v in state.items() if k!='environment'}
    continuation_learner_identity(jax,np,learner)
    carry=state['environment']
    need(all(hasattr(x,'shape') and x.ndim>0 and x.shape[0]==256
             for x in jax.tree_util.tree_leaves(carry)),'continuation original carry width')
    shards=tuple(jax.tree_util.tree_map(lambda x:x[i:i+64],carry)
                 for i in range(0,256,64))
    keys=[key for shard in shards for key in continuation_shard_keys(np,shard)]
    need(len(set(keys))==256,'continuation original reset key uniqueness')
    return learner,shards


def expand_continuation_carry(jax,np,original,fresh):
    """Append only accepted new reset shards, never clone the original lanes.

    The native reset producer/independent reader must bind fresh seed domains,
    actual reset acceptance and global lane offsets before calling this helper.
    The helper checks schema/order/keys and does not perform any reset or grant.
    """
    from .lf1_p0 import LANES
    need(type(original) is tuple and len(original)==4 and
         type(fresh) is tuple and len(fresh)==LANES//64-4,'continuation width migration inventory')
    reference,structure=jax.tree_util.tree_flatten(original[0])
    keys=set()
    for i,shard in enumerate(original+fresh):
        leaves,tree=jax.tree_util.tree_flatten(shard)
        need(tree==structure and len(leaves)==len(reference) and
             all(a.shape==b.shape and a.dtype==b.dtype and a.ndim>0 and a.shape[0]==64
                 for a,b in zip(leaves,reference)),'continuation migration shard schema')
        ids=continuation_shard_keys(np,shard)
        need(len(set(ids))==64 and not keys.intersection(ids),'continuation migration reset key collision')
        keys.update(ids)
        if i>=4:
            need(np.all(np.asarray(shard['episodes'])==0),'continuation new lane episode origin')
    return original+fresh
