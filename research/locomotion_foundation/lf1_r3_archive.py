"""Exact consumed R2 evidence, read-only archive backend and explicit restore."""
import hashlib,json,os,re,stat,tempfile,zipfile
from contextlib import contextmanager
from pathlib import Path,PurePosixPath

R2_HEAD='113df0e981691708828ec921b61bb1932927e8e9'
ARCHIVE_SHA='9b96f1447449c9a92a42d94c8f91448cf1a05bfa4f10bb7a723479eee1f4e532'
ARCHIVE_BYTES=940113176
MANIFEST_SHA='7faab800155256830951ded0e523ddc9d50b414df9b5eb7f361297a249e20c0b'
OUT='m463_runs/lf1_p1_rollout_native_113df0e98169'
SLOT='m463_runs/lf1_rollout_admission_f228c4fcd5815cd1251ec13e72d3f84a92873ec4ebd6e18f40a7c66dc5412be2'
P='slot/candidate/rollout/'
LEAVES={'slot/candidate/before.leaf'}|{P+n+'.leaf' for n in ('weights','start','end','behavior','logits','gae')}|{P+'tick_%02d.leaf'%i for i in range(32)}
MARKERS={'docs/research_rules/LF1_ROLLOUT_R2_STATIC_SEAL.json':'4dcb2559f119cfb6182d873389126a038bee8fa2',
         'docs/research_rules/LF1_ROLLOUT_R2_OWNER_ONCE.json':'8a42e61ba71a2bae4aa4f66fdd271f9884847576'}
CAP=268435456

def need(ok,msg):
    if not ok:raise ValueError(msg)

def sha(b):return hashlib.sha256(b).hexdigest()

def identity(s):return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def safe_path(root,name):
    p=PurePosixPath(name);q=Path(root)
    need(not p.is_absolute() and p.parts and '..' not in p.parts and p.as_posix()==name and '\\' not in name,'unsafe path')
    need(q.is_dir() and q.resolve()==q,'unsafe root')
    for part in p.parts:
        q=q/part;need(not q.is_symlink(),'symlink '+name)
    return q

@contextmanager
def regular(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno())
        need(stat.S_ISREG(before.st_mode),'not regular')
        yield f,before
        need(identity(os.fstat(f.fileno()))==identity(before)==identity(path.lstat()),'file changed')

def stream(f,cap,out=None):
    h=hashlib.sha256();n=0
    while True:
        b=f.read(1048576)
        if not b:break
        n+=len(b);need(n<=cap,'stream cap');h.update(b)
        if out is not None:need(out.write(b)==len(b),'short write')
    return n,h.hexdigest()

def parse_manifest(raw):
    pins={}
    for row in raw.decode('ascii').splitlines():
        m=re.fullmatch(r'([a-f0-9]{64})  ((?:outer|slot)/[A-Za-z0-9_./-]+)',row)
        need(m is not None,'manifest row')
        digest,name=m.groups();p=PurePosixPath(name)
        need(name not in pins and p.as_posix()==name and '..' not in p.parts,'manifest path')
        pins[name]=digest
    need(raw==''.join(pins[n]+'  '+n+'\n' for n in sorted(pins)).encode(),'manifest canonical')
    return pins

class R2Archive:
    """Only the exact R2 STOP. No deletion operation or authorization."""
    def __init__(self,root):self.root=Path(root).resolve()
    def __enter__(self):
        self.path=safe_path(self.root,OUT+'.zip');self.ctx=regular(self.path)
        self.file,self.before=self.ctx.__enter__()
        try:
            need(self.before.st_size==ARCHIVE_BYTES and stream(self.file,ARCHIVE_BYTES)==(ARCHIVE_BYTES,ARCHIVE_SHA),'archive identity')
            self.file.seek(0);self.z=zipfile.ZipFile(self.file)
            infos=self.z.infolist();names=[x.filename for x in infos]
            need(len(names)==60 and len(set(names))==60,'ZIP inventory')
            for x in infos:
                cap=1073741824 if x.filename=='slot/candidate/before.leaf' else CAP
                need(not x.is_dir() and stat.S_IFMT(x.external_attr>>16) in (0,stat.S_IFREG) and 0<=x.file_size<=cap,'member type/bound')
            need(self.z.getinfo('SHA256SUMS').file_size<=65536,'manifest bound')
            raw=self.z.read('SHA256SUMS');need(sha(raw)==MANIFEST_SHA,'manifest pin')
            self.pins=parse_manifest(raw)
            need(set(names)==set(self.pins)|{'SHA256SUMS'} and len(self.pins)==59 and {n for n in self.pins if n.endswith('.leaf')}==LEAVES,'member set')
            self.verified=False
            return self
        except BaseException:
            if hasattr(self,'z'):self.z.close()
            self.ctx.__exit__(*__import__('sys').exc_info())
            raise
    def __exit__(self,*exc):
        self.verified=False
        try:self.z.close()
        finally:self.ctx.__exit__(*exc)
    def local(self,name):
        prefix,rel=name.split('/',1)
        need(prefix in ('outer','slot') and name in self.pins,'unknown member')
        return safe_path(self.root,(OUT if prefix=='outer' else SLOT)+'/'+rel)
    def check(self):
        need(identity(self.path.lstat())==identity(self.before)==identity(os.fstat(self.file.fileno())),'archive drift')
    def get(self,name,receipt=None):
        self.check();need(name in self.pins,'unknown member')
        info=self.z.getinfo(name);need(info.file_size<=CAP,'buffered member cap')
        b=self.z.read(info)
        need(len(b)==info.file_size and sha(b)==self.pins[name],'member integrity')
        if receipt is not None:need(receipt==dict(bytes=len(b),sha256=sha(b)),'inner receipt')
        return b
    def verify(self):
        self.verified=False;missing=[];present=[]
        for name,digest in sorted(self.pins.items()):
            size=self.z.getinfo(name).file_size
            with self.z.open(name) as f:need(stream(f,size)==(size,digest),'archive member '+name)
            local=self.local(name)
            if not local.exists():
                need(name in LEAVES,'missing retained file '+name);missing.append(name)
            else:
                with regular(local) as (f,s):
                    need(s.st_size==size and stream(f,size)==(size,digest),'local evidence drift '+name)
                present.append(name)
        for prefix,base in (('outer',OUT),('slot',SLOT)):
            directory=safe_path(self.root,base);need(directory.is_dir(),'reservation missing')
            actual=set()
            for p in directory.rglob('*'):
                need(not p.is_symlink(),'reservation symlink')
                if p.is_file():actual.add(prefix+'/'+p.relative_to(directory).as_posix())
                else:need(p.is_dir(),'reservation nonregular')
            need(actual=={n for n in present if n.startswith(prefix+'/')},'reservation inventory drift')
        child=json.loads(self.get('slot/monitor/child_result.json'))
        stop=json.loads(self.get('slot/stop.json'));outer=json.loads(self.get('outer/outer.receipt.json'))
        need(child['worker_rc']==1 and child['group_quiescent'] is True and outer['status']=='STOP' and outer['reservation_present'] is True and outer['retry_allowed'] is False and stop['actual_completion_verified'] is False and stop['retry_allowed'] is False,'consumed STOP')
        need(stop['operation_prefix']['completed']=={'control':262144,'reset':9312} and stop['operation_prefix']['pending'] is None,'R2 prefix identity')
        total=sum(self.z.getinfo(n).file_size for n in LEAVES)
        need(total==1981736252,'duplicate byte inventory')
        self.check();self.verified=True
        return dict(archive_sha256=ARCHIVE_SHA,manifest_sha256=MANIFEST_SHA,verified_members=59,duplicate_leaf_count=39,duplicate_bytes=total,missing_leaf_members=missing,present_leaf_members=sorted(LEAVES-set(missing)),deleted=0,original_status='STOP',runtime_authorized=False)
    def restore(self,name):
        need(self.verified and name in LEAVES,'restore only reviewed leaf')
        self.check();dest=self.local(name)
        need(not dest.exists() and dest.parent.is_dir(),'restore target exists/missing parent')
        fd,tmp=tempfile.mkstemp(prefix='.r3-restore-',dir=dest.parent)
        try:
            with os.fdopen(fd,'wb') as out,self.z.open(name) as src:
                size=self.z.getinfo(name).file_size
                need(stream(src,size,out)==(size,self.pins[name]),'restore member integrity')
                out.flush();os.fsync(out.fileno())
            self.check();os.link(tmp,dest,follow_symlinks=False)
            with regular(dest) as (f,s):need(stream(f,size)==(size,self.pins[name]),'restored bytes')
        finally:os.unlink(tmp)
        return str(dest)
    def seed_metadata(self):
        need(self.verified,'verify archive first')
        extra={self.local(n).relative_to(self.root).as_posix():self.get(n) for n in self.pins if n.endswith('.json')}
        for path,blob in MARKERS.items():
            p=safe_path(self.root,path)
            with regular(p) as (f,s):
                need(0<s.st_size<=65536,'marker bound');b=f.read()
            need(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==blob,'R2 marker blob')
            extra[path]=b
        need(len(extra)==14,'R2 metadata inventory')
        return extra
    def rollout_get(self,path,name,receipt):
        need(self.verified and Path(path)==self.root/SLOT/'candidate/rollout','archive reader path')
        return self.get(P+name,receipt)
