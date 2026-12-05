"""Bounded, exclusive per-cell native evidence. No simulator import or dispatch."""
import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from pathlib import Path
import numpy as np
from . import r6b13_qualification as q

MIB=1024**2
BUNDLE_CAP=24*MIB
TOTAL_CAP=128*MIB
JOURNAL_CAP=16*MIB
DISK_CAP=152*MIB
RESERVE=2*1024**3
MANIFEST_CAP=MIB
NAMES={'prefix_O','prefix_F'}|{'cell_%d_%d'%(g,m) for g in range(2) for m in range(6)}
require=q.require

def canonical(v):
    return (json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()

def digest(path,cap):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve()==path
            and 0<path.stat().st_size<=cap,'ARTIFACT_PATH')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(MIB),b''):h.update(chunk)
    return h.hexdigest()

def flatten(value):
    arrays={}
    def walk(v):
        if isinstance(v,np.ndarray):
            require(v.dtype in (np.dtype('float32'),np.dtype('int32'),np.dtype('uint32'),np.dtype('bool'))
                    and np.isfinite(v).all() and v.ndim<=4,'ARRAY_SCHEMA')
            key='a%04d.npy'%len(arrays)
            require(len(arrays)<4096,'ARRAY_COUNT')
            arrays[key]=v
            return {'$array':key}
        if isinstance(v,dict):
            require('$array' not in v and all(isinstance(k,str) for k in v),'META_KEY')
            return {k:walk(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [walk(x) for x in v]
        if isinstance(v,np.generic):return walk(v.item())
        require(v is None or type(v) in (int,float,bool,str),'META_TYPE')
        return v
    meta=canonical(walk(value))
    require(len(meta)<=MANIFEST_CAP,'META_CAP')
    return meta,arrays

def encode(path,value,cap=BUNDLE_CAP):
    meta,arrays=flatten(value)
    raw=len(meta)+sum(x.nbytes+256 for x in arrays.values())
    require(raw<=cap,'BUNDLE_RAW_CAP')
    with Path(path).open('xb') as f:
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr('manifest.json',meta)
            for name,a in arrays.items():
                buf=io.BytesIO();np.save(buf,a,allow_pickle=False)
                z.writestr(name,buf.getvalue())
        f.flush();os.fsync(f.fileno())
    return digest(Path(path),cap),raw

def decode(path,pin,cap=BUNDLE_CAP):
    require(digest(Path(path),cap)==pin,'BUNDLE_SHA')
    with zipfile.ZipFile(path) as z:
        members=z.infolist();names={x.filename for x in members}
        require(len(names)==len(members)<=4097 and 'manifest.json' in names
                and all(x.filename=='manifest.json' or re.fullmatch(r'a[0-9]{4}\.npy',x.filename) for x in members)
                and sum(x.file_size for x in members)<=cap and z.getinfo('manifest.json').file_size<=MANIFEST_CAP
                and z.testzip() is None,'BUNDLE_ZIP')
        meta=z.read('manifest.json')
        v=json.loads(meta)
        require(canonical(v)==meta,'META_CANONICAL')
        used=set()
        def walk(x):
            if isinstance(x,dict):
                if '$array' in x:
                    name=x['$array']
                    require(set(x)=={'$array'} and isinstance(name,str) and name in names
                            and name!='manifest.json' and name not in used,'ARRAY_REFERENCE')
                    used.add(name);raw=z.read(name);buf=io.BytesIO(raw)
                    require(np.lib.format.read_magic(buf)==(1,0),'NPY_VERSION')
                    shape,fortran,dtype=np.lib.format.read_array_header_1_0(buf,max_header_size=1024)
                    require(dtype in (np.dtype('float32'),np.dtype('int32'),np.dtype('uint32'),np.dtype('bool'))
                            and len(shape)<=4 and all(type(k) is int and k>=0 for k in shape),'NPY_SCHEMA')
                    import math
                    require(math.prod(shape)*dtype.itemsize==len(raw)-buf.tell(),'NPY_LENGTH')
                    a=np.frombuffer(raw,dtype=dtype,offset=buf.tell()).reshape(shape,order='F' if fortran else 'C').copy()
                    require(np.isfinite(a).all(),'NPY_FINITE')
                    return a
                return {k:walk(y) for k,y in x.items()}
            if isinstance(x,list):return [walk(y) for y in x]
            return x
        result=walk(v)
        require(used==names-{'manifest.json'},'BUNDLE_INVENTORY')
    return result

class Sink:
    def __init__(self,out):
        self.out=Path(out);self.pins={};self.raw=0;self.size=0
        require(self.out.is_dir() and not self.out.is_symlink() and self.out.resolve()==self.out,'SINK_PATH')
    def write(self,name,value):
        require(name in NAMES and name not in self.pins,'SINK_NAME')
        meta,arrays=flatten(value)
        raw=len(meta)+sum(x.nbytes+256 for x in arrays.values())
        require(self.raw+raw<=TOTAL_CAP and self.size+raw<=TOTAL_CAP
                and shutil.disk_usage(self.out).free>=RESERVE+raw,'SINK_CAP')
        path=self.out/(name+'.zip')
        pin,actual=encode(path,value)
        self.raw+=actual;self.size+=path.stat().st_size
        require(self.raw<=TOTAL_CAP and self.size<=TOTAL_CAP,'SINK_TOTAL')
        self.pins[name]=dict(sha256=pin,raw_bytes=actual,stored_bytes=path.stat().st_size)
    def read(self,name):
        require(name in self.pins,'SINK_READ')
        info=self.pins[name];path=self.out/(name+'.zip')
        require(path.stat().st_size==info['stored_bytes'],'SINK_SIZE')
        result=decode(path,info['sha256'])
        meta,arrays=flatten(result)
        require(len(meta)+sum(x.nbytes+256 for x in arrays.values())==info['raw_bytes'],'SINK_RAW')
        return result

class Journal:
    """Write charged attempt before native launch, then mark completion.
    An interrupted pending row counts against the cap and is not a success.
    """
    def __init__(self,out,cap):
        self.path=Path(out)/'charge.jsonl';self.file=self.path.open('xb')
        self.cap=cap;self.used=0;self.calls=0;self.pending=False;self.size=0
    def _write(self,v):
        raw=canonical(v);require(self.size+len(raw)<=JOURNAL_CAP,'JOURNAL_CAP')
        self.file.write(raw);self.file.flush();self.size+=len(raw)
    def reserve(self,policy,indices,tick,off,used):
        require(not self.pending and policy in ('O','F') and len(indices)>0
                and used==self.used+len(indices)<=self.cap,'JOURNAL_CHARGE')
        self._write(dict(call=self.calls,policy=policy,indices=list(indices),tick=tick,off=off,used=used))
        self.used=used;self.pending=True
    def complete(self):
        require(self.pending,'JOURNAL_PENDING')
        self._write(dict(complete=self.calls));self.calls+=1;self.pending=False
    def close(self):
        if not self.file.closed:self.file.flush();os.fsync(self.file.fileno());self.file.close()

def read_journal(path,pin,cap):
    require(digest(Path(path),JOURNAL_CAP)==pin,'JOURNAL_PIN')
    calls=[];used=0;pending=None
    with Path(path).open('rb') as f:
        for raw in f:
            require(len(raw)<=2048,'JOURNAL_LINE')
            v=json.loads(raw);require(canonical(v)==raw,'JOURNAL_CANONICAL')
            if pending is None:
                require(set(v)=={'call','policy','indices','tick','off','used'}
                        and v['call']==len(calls) and v['policy'] in ('O','F')
                        and type(v['tick']) is int and v['tick']>=0 and type(v['off']) is bool
                        and isinstance(v['indices'],list) and 1<=len(v['indices'])<=128
                        and all(type(x) is int and 0<=x<128 for x in v['indices'])
                        and v['used']==used+len(v['indices'])<=cap,'JOURNAL_ROW')
                pending=v;used=v['used']
            else:
                require(v=={'complete':len(calls)},'JOURNAL_COMPLETE')
                calls.append(pending);pending=None
    require(pending is None,'JOURNAL_PARTIAL')
    return calls,used
