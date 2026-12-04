"""Independent compact CAP1 experience reader and exclusive held persistence."""
import hashlib
import os
import tempfile
from pathlib import Path
import zipfile
import numpy as np
from .core import lane_plan
from .experience import WIDTH, META, FLAGS, first_hits

FIELDS = ('dense_raw','dense_meta','sparse_raw','sparse_meta','sparse_selected','sparse_first')
DISK = ('dense_raw','dense_meta','sparse_raw','sparse_meta','sparse_first','receipt_sha')
CHUNK_CAP = 24*1024**2
PAYLOAD_CAP = 151*1024**2
DISK_CAP = 160*1024**2


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_EXPERIENCE_'+key)


def _flag(meta, key):
    return (meta[...,9] & (1<<FLAGS.index(key))) != 0


def _validate(raw, meta, lanes, epoch, ticks):
    require(raw.dtype==np.float32 and meta.dtype==np.int32 and raw.shape==meta.shape[:-1]+(WIDTH,)
            and meta.shape[-1]==len(META), 'ROW_SCHEMA')
    require(np.isfinite(raw).all() and np.all(np.abs(raw[...,103:132])<=1), 'ROW_FINITE')
    require(np.array_equal(meta[...,0],np.broadcast_to(lanes,meta.shape[:-1])) and
            np.all(meta[...,1]==epoch) and np.array_equal(meta[...,3],np.broadcast_to(ticks,meta.shape[:-1])), 'ROW_ID')
    require(np.all((meta[...,2]>=0)&(meta[...,2]<=meta[...,3])&
                   (meta[...,4]>=0)&(meta[...,4]<=meta[...,3])&
                   (meta[...,5]>=0)&(meta[...,5]<6)&(meta[...,6]>=0)&(meta[...,6]<6)), 'ROW_CLOCK')
    kind,age,bits,comp,step=(meta[...,i] for i in (7,8,9,10,11))
    require(np.all((kind>=0)&(kind<=2)&(age>=0)&(age<=100)&((kind!=0)|(age==0))&
                   (bits>=0)&(bits<(1<<len(FLAGS)))&(comp>=0)&(comp<=71)&(step>=0)&(step<=4095)), 'ROW_FLAGS')
    valid=_flag(meta,'valid')
    invalid=np.logical_or.reduce([_flag(meta,k) for k in ('boundary','event','terminal','timeout','changed','truncation')])
    require(not np.any(valid&invalid) and np.all(~valid|np.all(raw[...,9:12]==raw[...,141:144],axis=-1)), 'VALIDITY')
    require(not np.any(_flag(meta,'repeat')&~_flag(meta,'event')), 'REPEAT')


def _empty_state():
    return np.zeros((2048,2),bool),None


def compact(payload, row, previous_seen, sidecar_seen):
    """Discard only rejected/skipped padding; never discard committed dense rows."""
    require(set(payload)==set(FIELDS), 'PAYLOAD_KEYS')
    a={k:np.asarray(v) for k,v in payload.items()}
    n=(5,5,5,4,5,5,5,4)[row['index']-1]
    c=row['committed_rollouts']
    require(0<=c<=n, 'COMMITTED_COUNT')
    shapes={'dense_raw':(n,128,32,WIDTH),'dense_meta':(n,128,32,12),
            'sparse_raw':(n,2048,2,WIDTH),'sparse_meta':(n,2048,2,12),
            'sparse_selected':(n,2048,2),'sparse_first':(n,2048,2)}
    dtypes={'dense_raw':np.float32,'dense_meta':np.int32,'sparse_raw':np.float32,
            'sparse_meta':np.int32,'sparse_selected':np.bool_,'sparse_first':np.uint8}
    for k in FIELDS:
        require(a[k].shape==shapes[k] and a[k].dtype==dtypes[k] and not np.any(a[k][c:]), 'PAYLOAD_SCHEMA '+k)
    seen=np.array(previous_seen,copy=True)
    require(seen.shape==(2048,2) and seen.dtype==np.bool_, 'SEEN')
    for i in range(c):
        first=a['sparse_first'][i]
        require(np.all(first<=32), 'FIRST_RANGE')
        select=(first<32)&~seen
        require(np.array_equal(select,a['sparse_selected'][i]), 'FIRST_SELECTION')
        require(not np.any(a['sparse_raw'][i][~select]) and not np.any(a['sparse_meta'][i][~select]), 'SPARSE_PADDING')
        seen|=select
    side=np.asarray(sidecar_seen)
    require(side.dtype==np.bool_ and side.shape==seen.shape and np.array_equal(side,seen), 'SIDECAR_SEEN')
    sel=a['sparse_selected'][:c]
    return dict(dense_raw=a['dense_raw'][:c],dense_meta=a['dense_meta'][:c],
                sparse_raw=a['sparse_raw'][:c][sel],sparse_meta=a['sparse_meta'][:c][sel],
                sparse_first=a['sparse_first'][:c])


def replay(arrays,row,state):
    """Recompute order, identity, support and first-hit selection from disk.

    Nonoverlapping sparse lanes retain producer first-index witnesses, not full
    source rows. Only overlapping dense lanes permit independent earliest-row
    recomputation; native provenance still requires actual source qualification.
    """
    require(set(arrays)==set(DISK)-{'receipt_sha'}, 'DISK_KEYS')
    seen,last=state;seen=seen.copy()
    c=row['committed_rollouts']; start=row['sidecar_rollouts']-c
    d,dm,s,sm,f=(arrays[k] for k in ('dense_raw','dense_meta','sparse_raw','sparse_meta','sparse_first'))
    require(d.shape==(c,128,32,WIDTH) and dm.shape==(c,128,32,12) and
            f.shape==(c,2048,2) and f.dtype==np.uint8 and np.all(f<=32) and
            s.ndim==2 and s.shape[1]==WIDTH and sm.shape==(len(s),12), 'DISK_SHAPE')
    require(d.dtype==s.dtype==np.float32 and dm.dtype==sm.dtype==np.int32, 'DISK_DTYPE')
    plan=lane_plan(); dense=np.asarray(plan['dense'],np.int32); sparse=np.asarray(plan['sparse'],np.int32)
    pos={int(l):j for j,l in enumerate(dense)}
    overlap=np.asarray([j for j,l in enumerate(sparse) if int(l) in pos],np.int32)
    di=np.asarray([pos[int(sparse[j])] for j in overlap],np.int32)
    at=0;support=[]
    for i in range(c):
        roll=start+i;epoch=1+roll//19;tick=(roll%19)*32
        m=dm[i];raw=d[i]
        _validate(raw,m,dense[:,None],epoch,np.arange(tick,tick+32)[None,:])
        boundary=_flag(m,'boundary')
        if tick==0:
            require(np.all(boundary[:,0]) and np.all(m[:,0,2]==0) and np.all(m[:,0,4]==0), 'EPOCH_BOUNDARY')
        else:
            require(last is not None and np.all(last[:,1]==epoch) and np.all(last[:,3]==tick-1), 'DENSE_PREFIX')
            require(np.all(m[:,0,2]==last[:,2]+boundary[:,0]) and
                    np.all(m[:,0,4]==np.where(boundary[:,0],0,last[:,4]+1)), 'DENSE_CONTINUITY')
        require(np.all(m[:,1:,2]==m[:,:-1,2]+boundary[:,1:]) and
                np.all(m[:,1:,4]==np.where(boundary[:,1:],0,m[:,:-1,4]+1)), 'DENSE_CLOCK')
        last=m[:,-1].copy()
        actual,_,_=first_hits(np,_flag(m,'valid'),m[...,7],m[...,8],_flag(m,'eligible'),np.zeros((128,2),bool))
        require(np.array_equal(f[i,overlap],actual[di]), 'OVERLAP_FIRST')
        select=(f[i]<32)&~seen
        li,st=np.nonzero(select);n=len(li)
        part=sm[at:at+n];pr=s[at:at+n]
        require(len(part)==n, 'SPARSE_COUNT')
        _validate(pr,part,sparse[li],epoch,tick+f[i,li,st].astype(np.int32))
        kind,age=part[:,7],part[:,8]
        require(np.all(_flag(part,'valid')) and np.all(np.where(st==0,
                (kind==0)&(age==0)&~_flag(part,'eligible'),(kind>0)&(age>=1)&(age<=100))), 'SPARSE_STRATUM')
        for q,l in enumerate(li):
            lane=int(sparse[l])
            if lane in pos:
                j=pos[lane];k=int(f[i,l,st[q]])
                require(np.array_equal(part[q],m[j,k]) and np.array_equal(pr[q],raw[j,k]), 'OVERLAP_ROW')
            support.append((plan['split'][lane],int(st[q]),epoch,lane,int(part[q,2]),int(part[q,5])))
        seen|=select;at+=n
    require(at==len(s), 'SPARSE_TRAILING')
    size=sum(v.nbytes for v in arrays.values())
    return (seen,last),dict(dense_rows=c*4096,sparse_rows=at,payload_bytes=size,support=support)


def _path(root,index):
    return Path(root)/f'cap1_experience_{index:02d}.npz'


def _sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def _read_file(path,sha):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=CHUNK_CAP,'FILE')
    with zipfile.ZipFile(path) as z:
        info=z.infolist()
        require(len(info)==len(DISK) and {v.filename for v in info}=={k+'.npy' for k in DISK}
                and all(v.compress_type==zipfile.ZIP_STORED for v in info)
                and sum(v.file_size for v in info)<=CHUNK_CAP,'ZIP')
    with np.load(path,allow_pickle=False) as a:
        require(set(a.files)==set(DISK),'NPZ')
        h=a['receipt_sha']
        require(h.dtype==np.uint8 and h.shape==(32,) and h.tobytes().hex()==sha,'RECEIPT_PIN')
        return {k:a[k] for k in DISK if k!='receipt_sha'}


def persist(root,row,payload,state,sidecar_seen):
    """Bind raw experience to the already persisted numeric receipt digest."""
    arrays=compact(payload,row,state[0],sidecar_seen)
    next_state,report=replay(arrays,row,state)
    root=Path(root);path=_path(root,row['index'])
    fd,tmp=tempfile.mkstemp(prefix='.cap1_experience_',dir=root)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,**arrays,receipt_sha=np.frombuffer(bytes.fromhex(row['sha256']),np.uint8))
            f.flush();os.fsync(f.fileno())
        require(os.stat(tmp).st_size<=CHUNK_CAP,'WRITE_CAP')
        require(sum(p.stat().st_size for p in root.glob('cap1_experience_*.npz'))+
                sum(p.stat().st_size for p in root.glob('cap1_chunk_*.json'))+
                os.stat(tmp).st_size<=DISK_CAP,'TOTAL_DISK_CAP')
        os.link(tmp,path)
        dfd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    finally:os.unlink(tmp)
    saved=_read_file(path,row['sha256'])
    require(all(np.array_equal(saved[k],arrays[k]) for k in arrays),'READBACK')
    return next_state,dict(report,sha256=_sha_file(path))


def read_all(root):
    """Full independent final/prefix audit. Missing/orphan files never PASS."""
    from .receipt import read_prefix
    root=Path(root);rows=read_prefix(root)
    require({p.name for p in root.glob('cap1_experience_*.npz')}==
            {_path(root,r['index']).name for r in rows},'PAIRING')
    state=_empty_state();dense=sparse=payload=0;support=[];files=[]
    for row in rows:
        path=_path(root,row['index'])
        require(path.is_file() and not path.is_symlink() and path.stat().st_size<=CHUNK_CAP,'FILE')
        pin=_sha_file(path)
        arrays=_read_file(path,row['sha256'])
        state,r=replay(arrays,row,state)
        require(_sha_file(path)==pin,'EXPERIENCE_CHANGED')
        files.append(dict(index=row['index'],sha256=pin,receipt_sha256=row['sha256'],seen_sha256=hashlib.sha256(np.ascontiguousarray(state[0]).tobytes()).hexdigest()))
        dense+=r['dense_rows'];sparse+=r['sparse_rows'];payload+=r['payload_bytes'];support.extend(r['support'])
    disk=sum(p.stat().st_size for p in root.glob('cap1_experience_*.npz'))+sum(p.stat().st_size for p in root.glob('cap1_chunk_*.json'))
    require(dense<=155648 and sparse<=4096 and payload<=PAYLOAD_CAP and disk<=DISK_CAP,'TOTAL_CAP')
    require(not support or len({(s,t,l) for s,t,e,l,p,m in support})==len(support),'DUPLICATE_ANCHOR')
    plan=lane_plan();learning=set(plan['learning'])
    require(all(plan['split'][l]=='train' for l in plan['online']),'AUX_SPLIT')
    groups={}
    for split in ('train','validation','test'):
        groups[split]={}
        ordinary={(e,l,p) for s,t,e,l,p,m in support if s==split and t==0}
        recovery={(e,l,p) for s,t,e,l,p,m in support if s==split and t==1}
        groups[split]['same_episode_pairs']=len(ordinary&recovery)
        for i,name in enumerate(('ordinary','recovery')):
            q=[(e,l,p,m) for s,t,e,l,p,m in support if s==split and t==i]
            groups[split][name]=dict(anchors=len(q),episodes=len({(e,l,p) for e,l,p,m in q}),
                motion=[sum(m==j for e,l,p,m in q) for j in range(6)],
                learning=sum(l in learning for e,l,p,m in q),protected=sum(l not in learning for e,l,p,m in q))
    d01=all(g['ordinary']['episodes']>=256 and g['recovery']['episodes']>=32 for g in groups.values())
    complete=len(rows)==8 and all(r['status']=='COMMITTED' for r in rows) and dense==155648
    return dict(complete=complete,dense_rows=dense,sparse_rows=sparse,payload_bytes=payload,disk_bytes=disk,
                support=groups,files=files,D01=complete and d01)
