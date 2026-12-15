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


def restore_policy_projection(jax,np,raw,expected,rollout,template,device,*,pilot_held=False):
    """Verify complete persisted packet, restore only params/normalizer.

    Trusted template is constructed from the pinned network, not from packet
    metadata. This is not a training-environment restore or committed parent.
    """
    _,_,groups=read_state(np,raw,expected,rollout,pilot_held=pilot_held)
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


def restore_training_fullstate(jax,np,raw,expected,rollout,template,device,*,pilot_held=False):
    """No-reset exact fullstate restore against independently built template.

    Python counters stay host integers; all other leaves go to the device.
    Candidate integrity is not committed-parent admission or runtime authority.
    """
    from .fullstate import leaf_packet
    structure_sha,schema,groups=read_state(np,raw,expected,rollout,pilot_held=pilot_held)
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


def _restore_legacy_policy_dict(jax,np,serialization,saved,template,device):
    """Exact Flax state-dict bridge to the existing trusted LF1 template.

    Reject extra/missing keys, dtype/shape drift and nonfinite leaves before
    deserialization. No coercion, renaming, permutation or optimizer restore.
    """
    need(type(template) is dict and set(template)=={'params','normalizer'},
         'M37 projection template inventory')
    target=serialization.to_state_dict(template)
    def check(a,b,path,*,abstract):
        if isinstance(b,dict):
            need(isinstance(a,dict) and set(a)==set(b),'M37 state dict inventory '+path)
            for k in b:check(a[k],b[k],path+'/'+str(k),abstract=abstract)
            return
        need(not isinstance(a,dict) and hasattr(b,'shape') and hasattr(b,'dtype'),
             'M37 leaf type '+path)
        x=np.asarray(a)
        need(x.shape==tuple(b.shape) and x.dtype==np.dtype(b.dtype)
             and x.dtype.kind in 'iuf' and np.isfinite(x).all(),'M37 leaf schema '+path)
        if not abstract:
            exact({path:x},{path:np.asarray(b)},'M37 device roundtrip')
    check(saved,target,'',abstract=True)
    restored=serialization.from_state_dict(template,saved)
    need(jax.tree_util.tree_structure(restored)==jax.tree_util.tree_structure(template),
         'M37 typed projection structure')
    restored=jax.device_put(restored,device)
    jax.block_until_ready(restored)
    check(saved,serialization.to_state_dict(jax.device_get(restored)),'',abstract=False)
    return restored


def restore_m37_policy_projection(jax,np,serialization,root,template,device):
    """Authenticate and import the frozen historical M37 weights only.

    Reuse the legacy M462 callback parser and Hard30 historical parent pins.
    A valid tensor import is not an observation/action semantic proof or a
    runtime grant. No environment reset, RNG draw, optimizer init or update.
    """
    from pathlib import Path
    from research.active_recovery import hard30
    from m462_typed_orbax_stage import checkpoint_parts
    from .fullstate import leaf_packet
    root=Path(root)
    evidence=hard30.parent_evidence(root)
    raw=hard30.pin(root/hard30.PARENT/hard30.POLICY,hard30.PINS[hard30.POLICY])
    norm,actor,critic=checkpoint_parts(serialization.msgpack_restore(raw))
    saved=dict(params=dict(policy=actor,value=critic),normalizer=norm)
    restored=_restore_legacy_policy_dict(jax,np,serialization,saved,template,device)
    n=restored['normalizer']
    need(np.asarray(n.count).shape==() and float(np.asarray(n.count))==hard30.INITIAL['normalizer'],
         'M37 historical normalizer count')
    need(all(np.all(np.asarray(v)>0) for v in jax.tree_util.tree_leaves(n.std)),
         'M37 positive normalizer scale')
    packet=leaf_packet(jax,np,restored,CAP)
    report=dict(schema='LF1_M37_TYPED_POLICY_PROJECTION_1',
        historical_policy_sha256=sha(raw),historical_fullstate_sha256=hard30.PINS[hard30.FULL],
        historical_steps=hard30.INITIAL['steps'],historical_adam=hard30.INITIAL['adam'],
        historical_normalizer_count=hard30.INITIAL['normalizer'],
        projection=dict(bytes=len(packet),sha256=sha(packet)),typed_weights_exact=True,
        observation_action_semantics_verified=False,critic_value_semantics_verified=False,
        optimizer_restored=False,training_environment_restored=False,
        new_training_rows=0,new_optimizer_updates=0,runtime_authorized=False)
    return restored,report,evidence
