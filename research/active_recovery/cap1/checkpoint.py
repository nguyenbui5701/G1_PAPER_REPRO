"""Held typed CAP1 evidence snapshots, not a resumable PPO checkpoint."""
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .storage import CAP as LEGACY_TOTAL_CAP, EXTENDED_CAP

PARENT_SHA = '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
CAP = 512*1024
TOTAL_CAP = LEGACY_TOTAL_CAP  # Legacy mode; V4 explicitly selects EXTENDED_CAP.
SHAPES = ((93,64),(64,),(64,67),(67,))
CENSUS = ('phase','motion','last_age','event_age','prebad','first_motion',
          'first_status','first_reached','first_preterminal','counts','bad')
SIDE = ('head','scale','rollouts','census','first_epoch','tiers','epoch_started','sparse_seen')
HEAD = ('params','optimizer','count')


def require(ok,key):
    if not bool(ok):
        raise ValueError('CAP1_CHECKPOINT_'+key)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def schema():
    s = {k: ((),np.int32) for k in ('head_count','adam_count','rollouts','epoch_started')}
    s.update(scale=((67,),np.float32),tiers=((6,),np.int32),sparse_seen=((2048,2),np.bool_))
    for tag in ('param','mu','nu'):
        for i,shape in enumerate(SHAPES):s[f'{tag}_{i}']=(shape,np.float32)
    for tag in ('census','first_epoch'):
        for k in CENSUS:
            shape=(512,6,9) if k=='counts' else () if k=='bad' else (512,)
            dtype=np.bool_ if k in ('prebad','first_reached','first_preterminal','bad') else np.int32
            s[tag+'_'+k]=(shape,dtype)
    return s


def arrays(sidecar):
    require(getattr(sidecar,'_fields',None)==SIDE and getattr(sidecar.head,'_fields',None)==HEAD,'SIDE_TREE')
    opt=sidecar.head.optimizer
    require(type(opt) is tuple and len(opt)==2 and type(opt[0]).__name__=='ScaleByAdamState' and type(opt[1]).__name__=='EmptyState' and getattr(opt[0],'_fields',None)==('count','mu','nu') and getattr(opt[1],'_fields',None)==(),'ADAM_TREE')
    d={k:np.asarray(getattr(sidecar,k)) for k in ('scale','rollouts','tiers','epoch_started','sparse_seen')}
    d.update(head_count=np.asarray(sidecar.head.count),adam_count=np.asarray(opt[0].count))
    for tag,tree in (('param',sidecar.head.params),('mu',opt[0].mu),('nu',opt[0].nu)):
        require(type(tree) is tuple and len(tree)==4,'HEAD_LEAVES')
        d.update({f'{tag}_{i}':np.asarray(v) for i,v in enumerate(tree)})
    for tag in ('census','first_epoch'):
        c=getattr(sidecar,tag);require(getattr(c,'_fields',None)==CENSUS,'CENSUS_TREE')
        d.update({tag+'_'+k:np.asarray(getattr(c,k)) for k in CENSUS})
    return d


def _census(a,tag,closed=False,initial=False):
    c={k:a[tag+'_'+k] for k in CENSUS}
    phase,motion,age,event,first,status=(c[k] for k in ('phase','motion','last_age','event_age','first_motion','first_status'))
    v=c['counts'].astype(np.int64)
    require(not c['bad'] and np.all((phase>=0)&(phase<=3)&(motion>=0)&(motion<6)&(age>=-1)&(age<640)&(event>=-1)&(event<640)&(first>=-1)&(first<6)&(status>=0)&(status<=5)),'CENSUS_RANGE')
    require(np.all((v>=0)&(v<=608)),'CENSUS_COUNTS')
    pending=(phase[:,None]>0)&(motion[:,None]==np.arange(6))
    require(np.array_equal(v[...,0],v[...,1:6].sum(-1)+pending) and np.all(v[...,6]+v[...,7]<=v[...,0]),'CENSUS_CONSERVE')
    require(np.all((first>=0)|(status==0)) and np.all(~c['first_reached']|(first>=0)) and np.all(~c['first_preterminal']|(first>=0)) and not np.any(c['first_reached']&c['first_preterminal']),'CENSUS_FIRST')
    require(np.all((status!=1)|c['first_reached']),'CENSUS_SUCCESS')
    if closed:require(not np.any(phase) and np.all((first<0)|(status>0)),'CENSUS_CLOSED')
    if initial:
        for k,x in c.items():require(np.all(x==(-1 if k in ('last_age','event_age','first_motion') else 0)),'CENSUS_INITIAL '+k)


def validate(a,row,seen_sha,previous=None):
    spec=schema();require(set(a)==set(spec),'KEYS')
    for k,(shape,dtype) in spec.items():
        v=a[k];require(type(v) is np.ndarray and v.shape==shape and v.dtype==np.dtype(dtype) and np.isfinite(v).all(),'LEAF '+k)
    n=int(a['rollouts']);h=int(a['head_count']);j=row['index']
    require(type(j) is int and 1<=j<=8 and row['status'] in ('COMMITTED','STOP'),'ROW')
    require(n==row['sidecar_rollouts'] and h==row['sidecar_head']==int(a['adam_count']) and 0<=h<=max(0,n-1)*40,'COUNTER')
    require(int(a['epoch_started'])==1+(j-1)//4 and np.all((a['tiers']==1)|(a['tiers']==2)) and (j>4 or np.all(a['tiers']==1)),'EPOCH')
    require(np.all(a['scale']>=np.float32(1e-6)) and (n>0 or np.all(a['scale']==1)),'SCALE')
    require(digest(a['sparse_seen'])==seen_sha,'SPARSE_SEEN')
    for i in range(4):
        require(np.all(a[f'nu_{i}']>=0),'ADAM_VARIANCE')
        if h==0:require(not np.any(a[f'mu_{i}']) and not np.any(a[f'nu_{i}']),'ADAM_INITIAL')
    _census(a,'census',closed=n in (19,38),initial=n==0)
    _census(a,'first_epoch',closed=n>=19,initial=n<19)
    if n==19:
        require(all(np.array_equal(a['census_'+k],a['first_epoch_'+k]) for k in CENSUS),'FIRST_EPOCH_CAPTURE')
    if previous is not None:
        pn=int(previous['rollouts']);ph=int(previous['head_count'])
        require(n-pn==row['committed_rollouts'] and h-ph==row['head_updates'] and np.all(~previous['sparse_seen']|a['sparse_seen']),'PREFIX')
        if pn>0:require(np.array_equal(a['scale'],previous['scale']),'SCALE_CHANGED')
        if pn>=19:require(all(np.array_equal(a['first_epoch_'+k],previous['first_epoch_'+k]) for k in CENSUS),'FIRST_EPOCH_CHANGED')
        if j!=5:require(np.array_equal(a['tiers'],previous['tiers']),'TIER_CHANGED')
        if h==ph:require(all(np.array_equal(a[f'{tag}_{i}'],previous[f'{tag}_{i}']) for tag in ('param','mu','nu') for i in range(4)),'HEAD_WITHOUT_UPDATE')
        if n==pn:require(all(np.array_equal(a['census_'+k],previous['census_'+k]) for k in CENSUS),'CENSUS_WITHOUT_COMMIT')
    else:
        require(j==1 and n==row['committed_rollouts'] and h==row['head_updates'],'FIRST_PREFIX')


def _path(root,j):return Path(root)/f'cap1_sidecar_{j:02d}.npz'


def _pin(s):
    require(type(s) is str and len(s)==64 and all(c in '0123456789abcdef' for c in s),'PIN')
    return np.frombuffer(bytes.fromhex(s),np.uint8)


def read(path,row,experience_sha,seen_sha,previous=None):
    path=Path(path);keys=set(schema())|{'receipt_sha','experience_sha','parent_sha'}
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=CAP,'FILE')
    with zipfile.ZipFile(path) as z:
        info=z.infolist();require(len(info)==len(keys) and {i.filename for i in info}=={k+'.npy' for k in keys} and all(i.compress_type==zipfile.ZIP_STORED for i in info) and sum(i.file_size for i in info)<=CAP,'ZIP')
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)==keys,'DISK_KEYS')
        for k,s in (('receipt_sha',row['sha256']),('experience_sha',experience_sha),('parent_sha',PARENT_SHA)):
            require(f[k].dtype==np.uint8 and np.array_equal(f[k],_pin(s)),'DISK_PIN '+k)
        a={k:f[k] for k in schema()}
    validate(a,row,seen_sha,previous)
    return a


def total_bytes(root):
    return sum(p.stat().st_size for pattern in ('cap1_chunk_*.json','cap1_experience_*.npz','cap1_sidecar_*.npz') for p in Path(root).glob(pattern))


def total_cap(extended=False):
    require(type(extended) is bool,'STORAGE_MODE')
    return EXTENDED_CAP if extended else TOTAL_CAP


def persist(root,sidecar,row,experience_sha,seen_sha,previous=None,*,extended=False):
    limit=total_cap(extended)
    a=arrays(sidecar);validate(a,row,seen_sha,previous)
    root=Path(root);require(root.is_dir() and not root.is_symlink(),'ROOT')
    path=_path(root,row['index'])
    fd,tmp=tempfile.mkstemp(prefix='.cap1_sidecar_',dir=root)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,**a,receipt_sha=_pin(row['sha256']),experience_sha=_pin(experience_sha),parent_sha=_pin(PARENT_SHA));f.flush();os.fsync(f.fileno())
        require(os.stat(tmp).st_size<=CAP and total_bytes(root)+os.stat(tmp).st_size<=limit,'CAP')
        os.link(tmp,path)
        dfd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    finally:os.unlink(tmp)
    restored=read(path,row,experience_sha,seen_sha,previous)
    require(all(np.array_equal(restored[k],v) for k,v in a.items()),'READBACK')
    return restored


def read_prefix(root,rows,experience):
    """Validate paired snapshots; report evidence, never return a resume payload."""
    require(len(rows)==len(experience['files'])<=8,'PREFIX_LENGTH')
    root=Path(root)
    require({p.name for p in root.glob('cap1_sidecar_*.npz')}=={_path(root,j).name for j in range(1,len(rows)+1)},'PAIRING')
    previous=None;files=[]
    for j,(row,f) in enumerate(zip(rows,experience['files']),1):
        require(row['index']==f['index']==j and row['sha256']==f['receipt_sha256'],'PREFIX_PIN')
        p=_path(root,j);previous=read(p,row,f['sha256'],f['seen_sha256'],previous)
        files.append(dict(index=j,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),receipt_sha256=row['sha256'],experience_sha256=f['sha256']))
    require(total_bytes(root)<=total_cap(experience.get('online_raw',False)),'TOTAL_CAP')
    return dict(files=files,bytes=total_bytes(root),complete=len(rows)==8 and all(r['status']=='COMMITTED' for r in rows),native_verified=False)


def verify_m30(root,jax,np,optax,serialization,template,payload):
    """Reuse exact historical typed verifier. No deserialization fallback or dispatch."""
    from ..v3.admission import parent_evidence,verify_typed_payload
    from .actor import shared_get
    parent=parent_evidence(root)
    require(parent['parent_pins']['m470_fullstate_step_025690112.msgpack']==PARENT_SHA,'M30_PIN')
    require(verify_typed_payload(jax,np,optax,serialization,template,payload,root) is True,'M30_TYPED')
    shared_get(payload['training_state'].params)
    return parent
