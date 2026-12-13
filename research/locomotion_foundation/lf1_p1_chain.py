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

def read_packet(path,receipt,cap):
    """Bound read, regular file, exact bytes and digest; no implicit trust."""
    need(type(receipt) is dict and set(receipt)=={'bytes','sha256'}
         and type(receipt['bytes']) is int and 0<receipt['bytes']<=cap
         and digest(receipt['sha256']),'artifact receipt')
    p=Path(path)
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size==receipt['bytes'],'artifact size/type')
        raw=f.read(receipt['bytes']+1)
        after=os.fstat(f.fileno())
        need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
             (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'artifact changed')
    need(len(raw)==receipt['bytes'] and sha(raw)==receipt['sha256'],'artifact digest')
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
WP5_MAX_SPANS=8192

def encode_wp5_packet(raw,cap):
    """Lossless optional storage envelope; retain raw if compression expands."""
    import zlib
    need(type(raw) is bytes and 0<len(raw)<=cap<=PACKET_CAP,'WP5 logical packet cap')
    from .fullstate import LEAF_MAGIC
    import struct
    magic=WP5_COMPACT_MAGIC
    body=raw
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
                    if ref!=i and part.tobytes()==spans[ref].tobytes():
                        saved+=size
                        spans.append(None)
                    else:
                        ref=i
                        spans.append(part)
                    table.extend(struct.pack('>II',size,ref))
                need(end==len(raw),'WP5 logical span coverage')
                if saved>len(table):
                    magic=WP5_DISTINCT_MAGIC
                    body=b''.join([table]+[x for x in spans if x is not None])
    encoded=magic+len(raw).to_bytes(8,'big')+hashlib.sha256(raw).digest()+zlib.compress(body,level=1)
    return encoded if len(encoded)<len(raw) else raw

def read_wp5_packet(path,receipt,cap):
    """Verify stored bytes, then bounded logical bytes. No legacy format change."""
    import zlib
    need(type(cap) is int and 0<cap<=PACKET_CAP,'WP5 read cap')
    raw=read_packet(path,receipt,cap)
    if not raw.startswith((WP5_COMPACT_MAGIC,WP5_DISTINCT_MAGIC)):return raw
    offset=len(WP5_COMPACT_MAGIC)
    need(len(raw)>offset+40,'WP5 compact header')
    size=int.from_bytes(raw[offset:offset+8],'big')
    want=raw[offset+8:offset+40]
    need(len(raw)<size<=cap,'WP5 compact logical cap')
    d=zlib.decompressobj()
    try:logical=d.decompress(raw[offset+40:],size+1)
    except zlib.error as exc:raise ValueError('WP5 compact stream') from exc
    need(len(logical)<=size and d.eof and not d.unused_data and not d.unconsumed_tail,
         'WP5 compact stream bound')
    if raw.startswith(WP5_DISTINCT_MAGIC):
        import struct
        count=int.from_bytes(logical[:4],'big')
        cursor=4+8*count
        need(0<count<=WP5_MAX_SPANS and cursor<=len(logical)<size,'WP5 span directory')
        data=memoryview(logical)
        parts=[];total=0
        for i in range(count):
            length,ref=struct.unpack_from('>II',data,4+8*i)
            total+=length
            need(ref<=i and total<=size,'WP5 span reference')
            if ref==i:
                need(cursor+length<=len(data),'WP5 span payload')
                part=data[cursor:cursor+length]
                cursor+=length
            else:
                part=parts[ref]
                need(len(part)==length,'WP5 span length')
            parts.append(part)
        need(cursor==len(data) and total==size,'WP5 span coverage')
        logical=b''.join(parts)
    need(len(logical)==size and hashlib.sha256(logical).digest()==want,'WP5 compact logical identity')
    return logical

def write_state(path,jax,np,state,rollout):
    raw=leaf_packet(jax,np,state,CAP)
    read_state(np,raw,sha(raw),rollout)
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

def bind_anchor(np,state_raw,state_sha,rollout,anchor_raw):
    _,_,groups=read_state(np,state_raw,state_sha,rollout)
    _,anchor=decode_leaf_packet(np,anchor_raw)
    exact(anchor_from_state(groups),anchor,'actual environment anchor')

def read_chain(np,root,header,journal,chain_receipt):
    """All 38 state edges and actual weights/anchors, bound to the P0 journal.
    State-only replay does not independently replay behavior/GAE/physical data.
    It deliberately cannot establish a trained parent or authorize a commit.
    """
    root=directory(root)
    states=directory(root/'states')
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
