"""Held LF1-P1 block state-chain capture/replay, no dispatch or optimizer."""
import hashlib
import json
import os
import stat
from pathlib import Path
from .lf1_p0 import ROLLOUTS, LANES, UNROLL, canonical, digest, need, replay
from .lf1_p1_state import CAP, bind_rollout, read_state, exact
from .fullstate import leaf_packet, decode_leaf_packet

PACKET_CAP=268435456
MANIFEST_CAP=16777216

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def directory(path):
    p=Path(path)
    need(p.is_dir() and not p.is_symlink(),'evidence directory')
    return p

def read_packet(path,receipt,cap,*,verify_only=False,timing=None):
    """Bound read, regular file, exact bytes and digest; no implicit trust."""
    need(type(receipt) is dict and set(receipt)=={'bytes','sha256'}
         and type(receipt['bytes']) is int and 0<receipt['bytes']<=cap
         and digest(receipt['sha256']),'artifact receipt')
    p=Path(path)
    if timing is not None:
        from time import monotonic_ns
        need(type(timing) is dict and not verify_only,'WP5 stored read timing scope')
        began=monotonic_ns()
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size==receipt['bytes'],'artifact size/type')
        if verify_only:
            h=hashlib.sha256()
            left=receipt['bytes']
            while left:
                block=f.read(min(left,1<<20))
                need(block,'artifact truncated')
                h.update(block)
                left-=len(block)
            need(not f.read(1) and h.hexdigest()==receipt['sha256'],'artifact digest')
        else:raw=f.read(receipt['bytes']+1)
        after=os.fstat(f.fileno())
        need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
             (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'artifact changed')
    if verify_only:return
    if timing is not None:read=monotonic_ns()
    need(len(raw)==receipt['bytes'] and sha(raw)==receipt['sha256'],'artifact digest')
    if timing is not None:timing.update(stored_read_ns=read-began,stored_digest_ns=monotonic_ns()-read)
    return raw

def write_packet(path,raw,cap):
    p=Path(path)
    directory(p.parent)
    need(type(raw) is bytes and 0<len(raw)<=cap,'artifact bound')
    with p.open('xb') as f:
        need(f.write(raw)==len(raw),'artifact write')
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(bytes=len(raw),sha256=sha(raw))

WP5_COMPACT_MAGIC=b'LF1WP5Z1'
WP5_DISTINCT_MAGIC=b'LF1WP5D1'
WP5_PRE_ALIAS_MAGIC=b'LF1WP5A1'
WP5_MAX_SPANS=8192

def encode_wp5_packet(raw,cap):
    """Lossless optional storage envelope; retain raw if compression expands."""
    import zlib
    need(type(raw) is bytes and 0<len(raw)<=cap<=PACKET_CAP,'WP5 logical packet cap')
    from .fullstate import LEAF_MAGIC
    import struct
    magic=WP5_COMPACT_MAGIC
    blocks=(raw,)
    if raw.startswith(LEAF_MAGIC) and len(raw)>=65536:
        # The canonical header stays verbatim, including names, shapes,
        # typed failure bits and every digest. Only payload spans may alias.
        start=len(LEAF_MAGIC)+8
        end=start+int.from_bytes(raw[len(LEAF_MAGIC):start],'big')
        need(start<end<=len(raw),'WP5 logical header bound')
        if end-start<=4194304:
            rows=json.loads(raw[start:end])['leaves']
            if len(rows)<WP5_MAX_SPANS:
                view=memoryview(raw)
                spans=[view[:end]]
                table=bytearray(struct.pack('>III',len(rows)+1,end,0))
                seen={}
                saved=0
                for i,row in enumerate(rows,1):
                    size=row['bytes']
                    need(type(size) is int and 0<=size<=len(raw)-end,'WP5 logical span')
                    part=view[end:end+size]
                    end+=size
                    ref=seen.setdefault((size,row['sha256']),i)
                    if ref!=i and raw.startswith(spans[ref],end-size):
                        saved+=size
                        spans.append(None)
                    else:
                        ref=i
                        spans.append(part)
                    table.extend(struct.pack('>II',size,ref))
                need(end==len(raw),'WP5 logical span coverage')
                if saved>len(table):
                    magic=WP5_DISTINCT_MAGIC
                    blocks=[table]+[x for x in spans if x is not None]
    compressor=zlib.compressobj(1)
    chunks=[magic,len(raw).to_bytes(8,'big'),hashlib.sha256(raw).digest()]
    chunks.extend(compressor.compress(block) for block in blocks)
    chunks.append(compressor.flush())
    encoded=b''.join(chunks)
    return encoded if len(encoded)<len(raw) else raw

def wp5_predecessor(name,*,restored=False):
    """Only canonical pre-control -> previous accepted carry aliases."""
    import re
    match=re.fullmatch(r'pre_([0-9]{2})\.leaf',name)
    if match is None:return None
    tick=int(match.group(1))
    if not 0<=tick<UNROLL:return None
    need(type(restored) is bool,'WP5 alias origin scope')
    return ('initial_restore_post_-1.leaf' if restored else 'initial_reset_post_-1.leaf') if tick==0 else 'post_%02d.leaf'%(tick-1)


def encode_wp5_pre_alias(name,raw,prior_receipt,prior_identity,cap,*,restored=False):
    """Lossless intra-shard alias; caller must still read back exact bytes."""
    target=wp5_predecessor(name,restored=restored)
    need(target is not None and type(raw) is bytes and 0<len(raw)<=cap<=PACKET_CAP,
         'WP5 carry alias scope')
    identity=dict(bytes=len(raw),sha256=sha(raw))
    if identity!=prior_identity:return None
    need(type(prior_receipt) is dict and set(prior_receipt)=={'bytes','sha256'} and
         type(prior_receipt['bytes']) is int and 0<prior_receipt['bytes']<=cap and
         digest(prior_receipt['sha256']),'WP5 carry alias predecessor receipt')
    encoded=WP5_PRE_ALIAS_MAGIC+canonical(dict(target=target,receipt=prior_receipt,logical=identity))
    return encoded if len(encoded)<len(raw) else None


def read_wp5_packet(path,receipt,cap,*,expected=None,timing=None):
    """Verify stored bytes, then bounded logical bytes. No legacy format change."""
    import zlib
    need(type(cap) is int and 0<cap<=PACKET_CAP,'WP5 read cap')
    need(expected is None or type(expected) is bytes and 0<len(expected)<=cap,'WP5 readback input')
    need(timing is None or (type(timing) is dict and not timing and expected is None),
         'WP5 independent packet timing scope')
    # Encoded packets must shrink. A same-size write therefore used raw storage.
    if expected is not None and type(receipt) is dict and receipt.get('bytes')==len(expected):
        read_packet(path,receipt,cap,verify_only=True)
        need(not expected.startswith((WP5_COMPACT_MAGIC,WP5_DISTINCT_MAGIC,WP5_PRE_ALIAS_MAGIC)) and
             sha(expected)==receipt['sha256'],'WP5 raw readback identity')
        return expected
    raw=read_packet(path,receipt,cap,timing=timing)
    if timing is not None:
        from time import monotonic_ns
        decoded_start=monotonic_ns()
    if raw.startswith(WP5_PRE_ALIAS_MAGIC):
        p=Path(path)
        need(wp5_predecessor(p.name) is not None and len(raw)<=4096,'WP5 alias file scope')
        body=raw[len(WP5_PRE_ALIAS_MAGIC):]
        alias=json.loads(body)
        need(type(alias) is dict and set(alias)=={'target','receipt','logical'} and
             canonical(alias)==body,'WP5 alias canonical inventory')
        restored=alias['target']=='initial_restore_post_-1.leaf'
        target=wp5_predecessor(p.name,restored=restored)
        need(alias['target']==target and (not restored or p.name=='pre_00.leaf'),
             'WP5 alias canonical target')
        if p.name=='pre_00.leaf':
            other='initial_reset_post_-1.leaf' if restored else 'initial_restore_post_-1.leaf'
            need(not (p.parent/other).exists() and not (p.parent/other).is_symlink(),
                 'WP5 alias ambiguous initial origin')
        identity=alias['logical']
        need(type(identity) is dict and set(identity)=={'bytes','sha256'} and
             type(identity['bytes']) is int and len(raw)<identity['bytes']<=cap and
             digest(identity['sha256']),'WP5 alias logical identity')
        side=canonical(alias['receipt'])
        need(read_packet(p.parent/(target+'.receipt'),dict(bytes=len(side),sha256=sha(side)),4096)==side,
             'WP5 alias predecessor sidecar')
        # Target names cannot themselves be aliases; every traversal is at
        # most one hop and both stored and logical identities are checked.
        child_timing={} if timing is not None else None
        logical=read_wp5_packet(p.parent/target,alias['receipt'],cap,
                                expected=expected,timing=child_timing)
        need(len(logical)==identity['bytes'] and sha(logical)==identity['sha256'],
             'WP5 alias predecessor logical identity')
        if timing is not None:
            for k,v in child_timing.items():timing[k]=timing.get(k,0)+v
        return logical
    if not raw.startswith((WP5_COMPACT_MAGIC,WP5_DISTINCT_MAGIC)):
        need(expected is None,'WP5 raw readback size')
        if timing is not None:timing.update(decompress_ns=0,logical_digest_ns=0)
        return raw
    offset=len(WP5_COMPACT_MAGIC)
    need(len(raw)>offset+40,'WP5 compact header')
    size=int.from_bytes(raw[offset:offset+8],'big')
    want=raw[offset+8:offset+40]
    need(len(raw)<size<=cap,'WP5 compact logical cap')
    # Read back into the immutable snapshot by comparison, without a
    # second expanded packet. Cold readers reconstruct from stored bytes alone.
    import struct
    need(expected is None or len(expected)==size,'WP5 readback size')
    d=zlib.decompressobj()
    source=memoryview(raw)[offset+40:]
    pos=0
    def take(n):
        nonlocal pos
        if not n:return b''
        result=[]
        while n:
            if d.unconsumed_tail:chunk=d.unconsumed_tail
            else:
                chunk=source[pos:pos+65536]
                pos+=len(chunk)
            try:part=d.decompress(chunk,min(n,1<<20))
            except zlib.error as exc:raise ValueError('WP5 compact stream') from exc
            need(not d.unused_data and (part or chunk),'WP5 compact stream bound')
            result.append(part)
            n-=len(part)
        return b''.join(result)
    distinct=raw.startswith(WP5_DISTINCT_MAGIC)
    if distinct:
        count=int.from_bytes(take(4),'big')
        need(0<count<=WP5_MAX_SPANS and 4+8*count<size,'WP5 span directory')
        spans=struct.iter_unpack('>II',take(8*count))
    else:spans=((size,0),)
    parts=[];total=0;unique=0
    for i,(length,ref) in enumerate(spans):
        need(ref<=i and total+length<=size,'WP5 span reference')
        if ref==i:
            unique+=length
            if expected is None:part=take(length)
            else:
                for j in range(0,length,1<<20):
                    width=min(1<<20,length-j)
                    need(expected.startswith(take(width),total+j),'WP5 streaming readback')
                part=(total,length)
        else:
            part=parts[ref]
            if expected is None:need(len(part)==length,'WP5 span length')
            else:
                start,width=part
                need(width==length,'WP5 span length')
                need(expected.startswith(memoryview(expected)[start:start+width],total),
                     'WP5 span readback')
        parts.append(part)
        total+=length
    need(total==size and (not distinct or unique+4+8*count<size),'WP5 span coverage')
    # Consume the checksum even if the last output ended exactly at a chunk boundary.
    try:
        need(not d.decompress(d.unconsumed_tail,1) and not d.decompress(source[pos:],1)
             and d.eof and not d.unused_data and not d.unconsumed_tail,'WP5 compact stream bound')
    except zlib.error as exc:raise ValueError('WP5 compact stream') from exc
    logical=b''.join(parts) if expected is None else expected
    if timing is not None:decoded=monotonic_ns()
    need(hashlib.sha256(logical).digest()==want,'WP5 compact logical identity')
    if timing is not None:
        timing.update(decompress_ns=decoded-decoded_start,logical_digest_ns=monotonic_ns()-decoded)
    return logical


def write_state(path,jax,np,state,rollout,*,pilot_held=False,continuation=False):
    raw=leaf_packet(jax,np,state,CAP)
    read_state(np,raw,sha(raw),rollout,pilot_held=pilot_held,continuation=continuation)
    return write_packet(path,raw,CAP)

def state_names():
    return ({'boundary_%02d.leaf'%i for i in range(ROLLOUTS+1)} |
            {'collected_%02d.leaf'%i for i in range(ROLLOUTS)})

def write_manifest(path,header,receipts):
    need(set(receipts)==state_names(),'state file inventory')
    return write_packet(path,canonical(dict(schema='LF1_P1_STATE_CHAIN_1',
                         header=header,artifacts=receipts)),MANIFEST_CAP)

def manifest(path,receipt,cap):
    raw=read_packet(path,receipt,cap)
    value=json.loads(raw)
    need(type(value) is dict and canonical(value)==raw,'canonical manifest')
    return value

def anchor_from_state(groups):
    env=groups['environment']
    suffixes=dict(kind="['lf0_assignment']['kind']",slot="['lf0_assignment']['slot']",
                  tick="['lf0_assignment']['tick']",episode="['episodes']",command="['command']")
    result={}
    for name,suffix in suffixes.items():
        # Same unique suffix binding as the R15 independent initial reader.
        matches=[v for k,v in env.items() if k.endswith(suffix)]
        need(len(matches)==1,'state anchor '+name)
        result["['"+name+"']"]=matches[0]
    return result

def bind_anchor(np,state_raw,state_sha,rollout,anchor_raw,*,pilot_held=False):
    _,_,groups=read_state(np,state_raw,state_sha,rollout,pilot_held=pilot_held)
    _,anchor=decode_leaf_packet(np,anchor_raw)
    exact(anchor_from_state(groups),anchor,'actual environment anchor')

def read_chain(np,root,header,journal,chain_receipt):
    """All 38 state edges and actual weights/anchors, bound to the P0 journal.
    State-only replay does not independently replay behavior/GAE/physical data.
    It deliberately cannot establish a trained parent or authorize a commit.
    """
    root=directory(root)
    states=directory(root/'states')
    need(header.get('schema')=='LF1_P0_BLOCK_JOURNAL_1','production state chain scope')
    status=replay(header,journal)
    need(status['structural_complete'],'incomplete block journal')
    m=manifest(states/'manifest.json',chain_receipt,MANIFEST_CAP)
    need(set(m)=={'schema','header','artifacts'} and m['schema']=='LF1_P1_STATE_CHAIN_1'
         and canonical(m['header'])==canonical(header),'state manifest header')
    receipts=m['artifacts']
    need(type(receipts) is dict and set(receipts)==state_names()
         and {p.name for p in states.iterdir()}==state_names()|{'manifest.json'},'state inventory')
    begins=[r['event'] for r in journal if r['event']['kind']=='collect_begin']
    ends=[r['event'] for r in journal if r['event']['kind']=='rollout_end']
    pre=[r['event'] for r in journal if r['event']['kind']=='pre_sgd']
    need(len(begins)==len(ends)==len(pre)==ROLLOUTS,'state journal inventory')
    base=(header['block']-1)*ROLLOUTS
    def read(name):return read_packet(states/name,receipts[name],CAP)
    before_name='boundary_00.leaf'
    need(receipts[before_name]['sha256']==header['initial'],'initial snapshot identity')
    before=read(before_name)
    reports=[]
    for i in range(ROLLOUTS):
        after_name='boundary_%02d.leaf'%(i+1)
        collected_name='collected_%02d.leaf'%i
        path=directory(root/('rollout_%02d'%i))
        mp=path/'manifest.json'
        need(mp.is_file() and not mp.is_symlink(),'rollout manifest path')
        pm=manifest(mp,dict(bytes=mp.stat().st_size,sha256=pre[i]['physical_packet']),PACKET_CAP)
        need(set(pm)=={'schema','lanes','unroll','artifacts'} and pm['schema']=='LF1_P1_PRE_SGD_1'
             and pm['lanes']==LANES and pm['unroll']==UNROLL,'pre-SGD manifest schema')
        a=pm['artifacts']
        need(a['behavior.leaf']['sha256']==pre[i]['behavior_packet']
             and a['gae.leaf']['sha256']==pre[i]['gae_packet'],'pre-SGD journal identity')
        need(receipts[before_name]['sha256']==begins[i]['before']
             and receipts[after_name]['sha256']==ends[i]['after'],'state journal edge')
        collected=read(collected_name)
        after=read(after_name)
        weights=read_packet(path/'weights.leaf',a['weights.leaf'],PACKET_CAP)
        expected=dict(before=begins[i]['before'],after=ends[i]['after'],
                      collected=receipts[collected_name]['sha256'],weights=a['weights.leaf']['sha256'])
        report=bind_rollout(np,before,collected,after,weights,rollout=base+i,expected=expected)
        bind_anchor(np,before,expected['before'],base+i,
                    read_packet(path/'start.leaf',a['start.leaf'],PACKET_CAP))
        bind_anchor(np,collected,expected['collected'],base+i,
                    read_packet(path/'end.leaf',a['end.leaf'],PACKET_CAP))
        reports.append(dict(report,environment_anchors_verified=True))
        before,before_name=after,after_name
        del collected,weights,after
    need(receipts[before_name]['sha256']==status['candidate'],'final candidate identity')
    return dict(rollouts=reports,state_chain_verified=True,state_manifest_sha256=chain_receipt['sha256'],
                initial=header['initial'],candidate=status['candidate'],
                behavior_physical_gae_replayed=False,optimizer_evidence_verified=False,
                rng_replay_verified=False,fullstate_parent_bound=False,committed=False,runtime_authorized=False)

def replay_integrated_candidate(np,root,header,journal,chain_receipt,model,limits,operation_events):
    """Compose independent state-chain and P1 measurement replay, still HELD."""
    from .lf1_p1 import replay_candidate_block
    chain=read_chain(np,root,header,journal,chain_receipt)
    states=directory(Path(root)/'states')
    m=manifest(states/'manifest.json',chain_receipt,MANIFEST_CAP)
    a=m['artifacts']
    initial=read_packet(states/'boundary_00.leaf',a['boundary_00.leaf'],CAP)
    endname='boundary_%02d.leaf'%ROLLOUTS
    final=read_packet(states/endname,a[endname],CAP)
    measured=replay_candidate_block(np,root,header,journal,initial,final,model,limits,operation_events)
    need(len(measured['rollouts'])==ROLLOUTS and measured['measurement_replay_complete'] is True,
         'measurement inventory')
    for s,p in zip(chain['rollouts'],measured['rollouts']):
        need(s['weights']==p['weights'],'state/measurement weight identity')
    return dict(chain=chain,measurements=measured,integrated_state_measurement_replay=True,
                optimizer_evidence_verified=False,rng_replay_verified=False,
                fullstate_parent_bound=False,committed=False,runtime_authorized=False)


CONTINUATION_SCHEMA='LF1_WP5_CONTINUATION_SHARDED_STATE_1'
CONTINUATION_SHARD=64


def _continuation_layout(lanes,rollout):
    from .lf1_p1_state import continuation_counters
    counters=continuation_counters(rollout)
    need(type(lanes) is int and (lanes==LANES or lanes==256 and rollout==1),
         'continuation checkpoint width')
    return counters


def write_continuation_state(path,jax,np,learner,shards,*,lanes,plan,parent,
                             storage_cap,reserve_bytes):
    """Durable, bounded, lossless checkpoint, one shared learner.

    Caller supplies accepted ordered carry shards; no global carry assembly.
    The exclusive manifest is written LAST. Partial directories are evidence,
    not checkpoints. No deletion, publication of a committed parent or grant.
    """
    from .lf1_p1_state import continuation_learner_identity,continuation_shard_keys
    path=Path(path)
    counters=continuation_learner_identity(jax,np,learner)
    need(counters==_continuation_layout(lanes,counters['rollouts']) and
         digest(plan) and digest(parent) and
         type(storage_cap) is int and storage_cap>0 and
         type(reserve_bytes) is int and reserve_bytes>0 and
         type(shards) in (list,tuple) and len(shards)==lanes//CONTINUATION_SHARD,
         'continuation checkpoint contract')
    directory(path.parent)
    path.mkdir(exist_ok=False)
    logical=stored=0;keys=set();parts=[]
    def allocation():
        return sum(p.stat().st_blocks*512 for p in path.iterdir())+path.stat().st_blocks*512
    def reserve(size):
        fs=os.statvfs(path)
        block=max(fs.f_frsize,4096)
        charge=((size+block-1)//block+2)*block
        need(stored+size<=storage_cap and allocation()+charge<=storage_cap and
             fs.f_bavail*fs.f_frsize>=reserve_bytes+charge,
             'continuation checkpoint storage STOP')
    def put(name,value):
        nonlocal logical,stored
        raw=leaf_packet(jax,np,value,PACKET_CAP)
        encoded=encode_wp5_packet(raw,PACKET_CAP)
        reserve(len(encoded))
        receipt=write_packet(path/name,encoded,PACKET_CAP)
        # Compare against the exact immutable producer bytes, including the
        # stored receipt; the independent restore never needs these bytes.
        read_wp5_packet(path/name,receipt,PACKET_CAP,expected=raw)
        logical+=len(raw);stored+=receipt['bytes']
        fs=os.statvfs(path)
        need(max(stored,allocation())<=storage_cap and fs.f_bavail*fs.f_frsize>=reserve_bytes,
             'continuation checkpoint actual storage STOP')
        return dict(receipt=receipt,logical_bytes=len(raw),logical_sha256=sha(raw))
    shared=put('learner.leaf',learner)
    for i,shard in enumerate(shards):
        for leaf in jax.tree_util.tree_leaves(shard):
            need(hasattr(leaf,'shape') and len(leaf.shape)>0 and
                 leaf.shape[0]==CONTINUATION_SHARD,'continuation carry lane shape')
        ids=continuation_shard_keys(np,shard)
        need(len(set(ids))==len(ids) and not keys.intersection(ids),
             'continuation duplicate reset key')
        keys.update(ids)
        parts.append(dict(offset=i*CONTINUATION_SHARD,lanes=CONTINUATION_SHARD,
            **put('carry_%03d.leaf'%i,shard)))
    m=dict(schema=CONTINUATION_SCHEMA,plan=plan,parent=parent,lanes=lanes,
           counters=counters,learner=shared,shards=parts,
           logical_bytes=logical,stored_bytes=stored)
    raw=canonical(m)
    reserve(len(raw))
    receipt=write_packet(path/'manifest.pending',raw,MANIFEST_CAP)
    fs=os.statvfs(path)
    need(max(stored+len(raw),allocation())<=storage_cap and fs.f_bavail*fs.f_frsize>=reserve_bytes,
         'continuation checkpoint manifest allocation STOP')
    # An incomplete or over-budget directory has no final manifest.
    os.rename(path/'manifest.pending',path/'manifest.json')
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    return receipt


def read_restored_carry(out,receipts,expected,*,cap=PACKET_CAP):
    """Rebind a restored shard to an externally authenticated parent hash.

    The expected logical hash is from the exact restored parent or accepted
    checkpoint manifest, not from a self-reported local origin receipt.
    A restored carry must never masquerade as an initial reset.
    """
    out=directory(out)
    name='initial_restore_post_-1.leaf'
    fresh={'initial_reset_pre_-1.leaf','initial_reset_post_-1.leaf'}
    need(digest(expected) and name in receipts and not fresh&set(receipts) and
         not any((out/n).exists() or (out/n).is_symlink() or
                 (out/(n+'.receipt')).exists() or (out/(n+'.receipt')).is_symlink()
                 for n in fresh),
         'continuation exclusive restored carry origin')
    side=canonical(receipts[name])
    need(read_packet(out/(name+'.receipt'),dict(bytes=len(side),sha256=sha(side)),4096)==side,
         'continuation restored carry receipt')
    raw=read_wp5_packet(out/name,receipts[name],cap)
    need(sha(raw)==expected,'continuation restored carry parent identity')
    return raw


def restore_continuation_state(path,jax,np,receipt,learner_template,shard_template,device,
                               *,lanes,rollout,plan,parent,boundary_raw=None,boundary_sha256=None,verify_only=False):
    """Cold typed restore, requiring independently pinned manifest/lineage.

    Returns shared learner and ordered device shards, never a giant packet.
    This proves checkpoint integrity, not rollout acceptance or authorization.
    """
    from .lf1_p1_state import (restore_continuation_packet,continuation_learner_identity,
                              continuation_shard_keys)
    path=directory(path)
    expected=_continuation_layout(lanes,rollout)
    need(digest(plan) and digest(parent),'continuation checkpoint expected lineage')
    m=manifest(path/'manifest.json',receipt,MANIFEST_CAP)
    need(set(m)=={'schema','plan','parent','lanes','counters','learner','shards',
                 'logical_bytes','stored_bytes'} and m['schema']==CONTINUATION_SCHEMA and
         m['plan']==plan and m['parent']==parent and m['lanes']==lanes and
         m['counters']==expected and type(m['shards']) is list and
         len(m['shards'])==lanes//CONTINUATION_SHARD,'continuation checkpoint manifest')
    names={'manifest.json','learner.leaf'}|{'carry_%03d.leaf'%i for i in range(len(m['shards']))}
    need({p.name for p in path.iterdir()}==names,'continuation checkpoint file inventory')
    # When admitting a real successor, bind the full checkpoint to the
    # independently reviewed indexed transaction boundary, not just counters.
    need((boundary_raw is None)==(boundary_sha256 is None) and type(verify_only) is bool
         and (not verify_only or (boundary_raw is not None and
              learner_template is None and shard_template is None and device is None)),
         'continuation checkpoint boundary/verification scope')
    boundary=None
    if boundary_raw is not None:
        need(lanes==LANES and digest(boundary_sha256),'continuation production boundary scope')
        _,_,boundary=read_state(np,boundary_raw,boundary_sha256,rollout,continuation=True)
        env=boundary['environment']
        pfx="['environment']"
        index=env[pfx+"['shard_sha256']"]
        plan_bytes=env[pfx+"['plan_sha256']"]
        need(index.shape==(lanes//CONTINUATION_SHARD,32) and index.dtype==np.uint8 and
             plan_bytes.shape==(32,) and plan_bytes.dtype==np.uint8 and
             plan_bytes.tobytes()==bytes.fromhex(plan),'continuation indexed boundary schema')
        need([bytes(row).hex() for row in index]==[row['logical_sha256'] for row in m['shards']],
             'continuation checkpoint/accepted carry hashes')
    logical=stored=0
    def get(name,row,template):
        nonlocal logical,stored
        need(set(row)=={'receipt','logical_bytes','logical_sha256'} and
             type(row['logical_bytes']) is int and 0<row['logical_bytes']<=PACKET_CAP and
             digest(row['logical_sha256']),'continuation checkpoint packet inventory')
        raw=read_wp5_packet(path/name,row['receipt'],PACKET_CAP)
        need(len(raw)==row['logical_bytes'] and sha(raw)==row['logical_sha256'],
             'continuation checkpoint logical identity')
        logical+=len(raw);stored+=row['receipt']['bytes']
        if boundary is not None and name=='learner.leaf':
            _,leaves=decode_leaf_packet(np,raw)
            exact({k:v for group,items in boundary.items() if group!='environment'
                   for k,v in items.items()},leaves,'continuation accepted learner bytes')
        return None if verify_only else restore_continuation_packet(jax,np,raw,template,device)
    learner=get('learner.leaf',m['learner'],learner_template)
    if not verify_only:
        need(continuation_learner_identity(jax,np,learner)==expected,'continuation restored counters')
    parts=[];keys=set()
    for i,row in enumerate(m['shards']):
        need(type(row) is dict and set(row)=={'offset','lanes','receipt','logical_bytes','logical_sha256'} and
             row['offset']==i*CONTINUATION_SHARD and row['lanes']==CONTINUATION_SHARD,
             'continuation checkpoint shard order')
        shard=get('carry_%03d.leaf'%i,{k:v for k,v in row.items() if k not in ('offset','lanes')},
                  shard_template)
        if not verify_only:
            ids=continuation_shard_keys(np,shard)
            need(len(set(ids))==len(ids) and not keys.intersection(ids),
                 'continuation restored duplicate reset key')
            keys.update(ids);parts.append(shard)
    need(logical==m['logical_bytes'] and stored==m['stored_bytes'],'continuation byte accounting')
    if verify_only:
        return dict(counters=expected,boundary_sha256=boundary_sha256,checkpoint=receipt,
                    plan=plan,parent=parent,logical_bytes=logical,stored_bytes=stored,
                    full_carry_hashes_verified=True,shared_learner_exact=True,
                    typed_device_restore_verified=False,committed=False,runtime_authorized=False)
    return learner,tuple(parts)


def read_continuation_retention(root,np,header,reviewed_pins):
    """Cold audit of the compact restart chain and proposed raw retention.

    The pins must come from the monitored worker's reviewed-boundary receipts.
    This does not substitute checkpoint hashes for independent physical
    replay, establish a supervisor commit, prune evidence or authorize reuse.
    Read once at a retention decision, never in each control.
    """
    from .lf1_p0 import (CONTINUATION_JOURNAL,read_journal,
                        continuation_retention_schedule)
    from .lf1_p1_state import continuation_counters
    from .lf1_p1_transaction import WP5EvidenceCapture
    root=directory(root)
    need(header.get('schema')==CONTINUATION_JOURNAL and
         type(reviewed_pins) in (list,tuple) and len(reviewed_pins)<=ROLLOUTS,
         'continuation retention input scope')
    records=read_journal(root/'journal.jsonl')
    status=replay(header,records)
    need(len(reviewed_pins)<=status['completed_rollouts'],'continuation retention completed prefix')
    checkpoint_root=directory(root/'checkpoints')
    parent=header['lineage'];previous_boundary=header['initial'];rows=[]
    for i,pin in enumerate(reviewed_pins,1):
        record=manifest(checkpoint_root/('reviewed_%02d.json'%i),pin,MANIFEST_CAP)
        rollout=1+(header['block']-1)*ROLLOUTS+i
        counters=continuation_counters(rollout)
        ends=[j for j,x in enumerate(records) if x['event']['kind']=='rollout_end'
              and x['event']['rollout']==i-1]
        need(len(ends)==1,'continuation retention journal end')
        end=ends[0]
        if i==ROLLOUTS:
            need(end+1<len(records) and records[end+1]['event']['kind']=='snapshot',
                 'continuation final checkpoint snapshot')
            end+=1
        prefix=replay(header,records[:end+1])
        need(record['schema']=='LF1_CONTINUATION_REVIEWED_BOUNDARY_1' and
             record['plan']==header['contract'] and record['local_rollout']==i and
             record['parent']==parent and record['counters']==counters and
             record['journal_sha256']==prefix['journal_sha256'] and
             record['independent_transaction_review'] is True and record['committed'] is False and
             record['runtime_authorized'] is False,
             'continuation retention reviewed receipt identity')
        boundary=read_packet(root/'states'/('boundary_%02d.leaf'%i),record['boundary'],CAP)
        edge=manifest(root/('optimizer_%02d'%(i-1))/'manifest.json',
                      record['transaction'],MANIFEST_CAP)
        need(edge['before']==previous_boundary and edge['candidate']==record['boundary'] and
             edge['rollout']==rollout-1 and
             records[ends[0]]['event']['after']==record['boundary']['sha256'],
             'continuation retention boundary and transaction chain')
        proof=restore_continuation_state(checkpoint_root/('rollout_%02d'%i),None,np,
            record['checkpoint'],None,None,None,lanes=LANES,rollout=rollout,
            plan=header['contract'],parent=parent,boundary_raw=boundary,
            boundary_sha256=record['boundary']['sha256'],verify_only=True)
        need(proof==record['checkpoint_proof'],'continuation retention checkpoint proof drift')
        actual={}
        for kind in ('physical','rollout','optimizer'):
            d=directory(root/('%s_%02d'%(kind,i-1)))
            _,_,allocated,serialized=WP5EvidenceCapture.allocation(d)
            actual[kind]=dict(allocated_bytes=allocated,serialized_bytes=serialized)
        rows.append(dict(rollout=i,receipt=pin,checkpoint=record['checkpoint'],
                         boundary=record['boundary'],raw_storage=actual))
        parent=record['checkpoint']['sha256'];previous_boundary=record['boundary']['sha256']
    schedule=continuation_retention_schedule(len(rows))
    candidates=set(schedule['review_for_future_compaction'])
    reclaim=sum(v['allocated_bytes'] for row in rows if row['rollout'] in candidates
                for v in row['raw_storage'].values())
    return dict(schema='LF1_CONTINUATION_RETENTION_REVIEW_1',plan=header['contract'],
        reviewed_boundaries=len(rows),latest_checkpoint_sha256=parent if rows else None,
        journal_completed_rollouts=status['completed_rollouts'],
        unreviewed_rollouts_protected=True,raw_candidate_allocated_bytes=reclaim,
        schedule=schedule,rows=rows,checkpoint_chain_verified=True,
        physical_replay_replaced=False,delete_authorized=False,
        committed=False,runtime_authorized=False)
