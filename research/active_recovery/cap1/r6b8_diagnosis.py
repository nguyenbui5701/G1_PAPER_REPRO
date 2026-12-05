"""Held read-only CAP1 diagnosis. No learner, environment or policy dispatch."""
import argparse
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

BASE = '27c8f49adff0c341fa2315fdc0f068b327851510'
ROOT = 'G1_RESEARCH_RULES.md'
ROOT_BLOB = 'd063dedc6a3c40f89683d12d11ac768dcf18c43d'
RELEASE = '185458a6f1c1c48e2f0a6e35dc6bc0dec4b070d8'
ID = 'H4IARL_CAP1_R6B8_DIAG_GO'
OUT = 'm463_runs/m470_h4_m42_cap_r6b8_diagnosis'
LAUNCHER = 'm463_iarl_cap1_r6b8_diagnosis_launcher.sh'
PREFIX = 'research/active_recovery/cap1/'
FILES = {PREFIX+'r6b8_diagnosis.py', PREFIX+'test_r6b8_diagnosis.py', LAUNCHER}
DOCS = {'docs/research_rules/'+k+'.md' for k in ('CURRENT_STATE','ACTIVE_EXPERIMENT','M41_IARL_RAC','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX')}
PINS = {'attempt.json':'5f3194414aa57e0ab0b440a48effa2dad96bd8a4bf306363875e82e3e4be3049',
        'report.json':'04aab7999656c63e06e952994f5800a41d596d3786a6370b7f973d4ee80d862d',
        'heads.npz':'0cfecfc3552a624c21c2cdc5dc8a17a10a3071d272e113fad5d7ac0f49321a37',
        '_outer.log':'4ab60ea518a858aeb57e7962253880cc352a78d4f63a5fa60c953890d0ca8fba',
        '_outer.receipt.json':'d2ab72f51fb40cd407a88a18ea2d240b7dd0e41c59953c3b71bfe0cb424c35d2'}
DENIALS = dict(fit_authorized=False,training_authorized=False,promotion_authorized=False,
               learning_verified=False,production_release_ready=False,causal_effect_verified=False)
SCOPE = dict(constructor_calls=0,abstract_reset_traces=0,actual_resets=0,physical_transitions=0,
             probe_optimizer_updates=0,ppo_optimizer_updates=0,normalizer_updates=0,
             production_committed_rollouts=0,train_rows=1562,watchdog_seconds=3600)
BLOCKED = {'jax','jaxlib','optax','brax','mujoco','mujoco_playground','flax','torch','tensorflow'}
CAP = 256*1024


def require(ok, key):
    if not bool(ok): raise ValueError('CAP1_R6B8_'+key)


def sha(b): return hashlib.sha256(b).hexdigest()
def blob(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def canonical(v): return (json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def git(root,*args): return subprocess.check_output(['git','-C',str(root),*args],timeout=45)


class NoNative(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ImportError('CAP1_R6B8_NATIVE_IMPORT '+fullname)


def clean_native():
    require(not any(k.split('.')[0] in BLOCKED for k in sys.modules),'NATIVE_MODULE')


def read_pin(path,pin,cap):
    require(path.is_file() and not path.is_symlink() and path.resolve()==path and 0<path.stat().st_size<=cap,'PATH '+path.name)
    b=path.read_bytes();require(sha(b)==pin,'PIN '+path.name);return b


def marker(source,launcher):
    require(re.fullmatch('[0-9a-f]{40}',source) and re.fullmatch('[0-9a-f]{64}',launcher),'MARKER')
    return dict(id=ID,source_head=source,launcher_sha256=launcher,output=OUT,scope=SCOPE,
                retained_pins=PINS,prior_report_sha256='eea29390f20435e30d0dce80ddd88bcd13fd62887f27df5175d919c85e35a73b',**DENIALS)


def validate_marker(old,new,source,launcher):
    require(blob(old)==ROOT_BLOB and old.endswith(b'\n') and not re.search(rb'(?m)^[A-Z0-9_]+_GO:',old),'ROOT_BASE')
    auth=marker(source,launcher)
    require(new==old+ID.encode()+b': '+canonical(auth),'ROOT_DELTA');return auth


def admit(root,head,held):
    require(re.fullmatch('[0-9a-f]{40}',head) and git(root,'rev-parse','HEAD').decode().strip()==head
            and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
            and not git(root,'status','--porcelain','--untracked-files=no')
            and not git(root,'ls-files','--others','--exclude-standard','--','research'),'HEAD')
    source=head;auth=None
    if not held:
        p=git(root,'rev-list','--parents','-n','1',head).decode().split()
        require(len(p)==2 and p[0]==head,'PARENT');source=p[1]
        require(git(root,'diff','--name-only',source,head).decode().splitlines()==[ROOT],'RELEASE_DELTA')
        auth=validate_marker(git(root,'show',source+':'+ROOT),(root/ROOT).read_bytes(),source,sha((root/LAUNCHER).read_bytes()))
    require(git(root,'merge-base',BASE,source).decode().strip()==BASE and git(root,'rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB,'BASE')
    changes={}
    for line in git(root,'diff','--name-status','--no-renames',BASE,source).decode().splitlines():
        parts=line.split('\t');require(len(parts)==2 and parts[0] in ('A','M') and parts[1] in FILES|DOCS,'INVENTORY')
        changes[parts[1]]=parts[0]
    require(FILES<=changes.keys() and all(changes[k]=='A' for k in FILES),'FILES')
    # Full tracked tree clean plus exact unchanged reader dependency closure from BASE.
    for name in FILES|{ROOT}:
        path=root/name;require(path.is_file() and not path.is_symlink() and path.resolve()==path and path.read_bytes()==git(root,'show',head+':'+name),'SOURCE_BYTES')
        if name.endswith('.py'): compile(path.read_bytes(),name,'exec')
    return auth,dict(source_head=source,source_delta=sorted(changes),source_blobs={k:blob((root/k).read_bytes()) for k in sorted(FILES)})


def retained(root):
    from . import r6b7_fit as fit, r6b7_predictor as pred
    out=root/fit.OUT
    require(out.is_dir() and not out.is_symlink() and out.resolve()==out and {p.name for p in out.iterdir()}=={'attempt.json','report.json','heads.npz'},'FIT_INVENTORY')
    files={k:(Path(str(out)+k) if k.startswith('_') else out/k) for k in PINS}
    payload={k:read_pin(p,PINS[k],2*1024**2 if k=='heads.npz' else CAP) for k,p in files.items()}
    r=json.loads(payload['report.json']);a=json.loads(payload['attempt.json']);o=json.loads(payload['_outer.receipt.json'])
    require(o['status']=='CAPTURE_COMPLETE' and o['mode']=='fit' and o['outer_rc']==o['tee_rc']==0 and o['release_head']==a['release_head']==r['release_head']==RELEASE
            and o['outer_log_sha256']==PINS['_outer.log'] and o['stored_log_bytes']==len(payload['_outer.log'])
            and o['files']=={**{k:PINS[k] for k in ('attempt.json','report.json','heads.npz')},'stop.json':None}
            and r['attempt_sha256']==PINS['attempt.json'] and r['artifact_sha256']==PINS['heads.npz']
            and a['authorization']==r['authorization'] and r['status']=='DIAGNOSTIC_PAIR_HOLD'
            and r['scope']==fit.SCOPE and all(r[k]==v for k,v in fit.DENIALS.items()),'FIT_RECEIPT')
    lines=payload['_outer.log'].splitlines()
    require(lines.count(b'CAP1_R6B7_HOST_EXIT_OK')==1 and lines.count(('CAP1_R6B7_FIT_RESULT '+PINS['report.json']).encode())==1,'FIT_LOG')
    arrays=fit.read_artifact(files['heads.npz'],PINS['heads.npz'])
    require(r['array_pins']=={k:fit.array_pin(v) for k,v in arrays.items()},'ARRAY_PINS')
    data=fit.prior_inputs(root);require(fit.data_pins(data)==r['data_pins'],'DATA_PINS')
    raw,meta,split,role,scale,target=data
    state,action=fit.unpack_arrays(arrays)
    # Full old score is verification only; no held-out data enters new diagnosis.
    score=pred.score_pair(raw,meta,split,role,arrays['latent'],scale,state[0],action[0])
    require(score==r['comparison'] and score['diagnostic_pair']=={'ordinary':False,'recovery':False},'SCORE_REPLAY')
    for k,p in files.items(): read_pin(p,PINS[k],2*1024**2 if k=='heads.npz' else CAP)
    clean_native();return data,arrays


def stats(v):
    v=np.asarray(v,dtype=np.float64);require(np.isfinite(v).all(),'NONFINITE')
    if not v.size:return None
    return dict(n=int(v.size),mean=float(v.mean()),q=np.quantile(v,[0,.25,.5,.75,1]).tolist())


def rms(x): return np.sqrt(np.mean(np.square(x.astype(np.float64)),axis=-1))


def standard(x):
    x=x.astype(np.float64);sd=x.std(axis=0);keep=sd>0
    z=np.zeros_like(x);z[:,keep]=(x[:,keep]-x[:,keep].mean(axis=0))/sd[keep]
    require(np.isfinite(z).all(),'STANDARD');return z,int(keep.sum())


def neighbors(x,meta):
    # Same stratum/motion/role supplied by caller; additionally match event kind.
    # Different lanes only; nearest in empirical standardized RMS, tie by row order.
    n=len(x);j=np.full(n,-1,dtype=np.int64)
    for i in range(n):
        cand=np.flatnonzero((meta[:,0]!=meta[i,0])&(meta[:,7]==meta[i,7]))
        if cand.size:j[i]=cand[np.argmin(rms(x[cand]-x[i]))]
    return j


def trace_summary(t):
    require(t.shape==(200,) and np.isfinite(t).all() and np.all(t>=0),'TRACE')
    return dict(first=float(t[0]),last=float(t[-1]),tail_start=float(t[-20]),tail=stats(t[-20:]),convergence_verified=False)


def diagnose(data,arrays):
    from . import probe
    raw,meta,split,role,scale,target=data
    ordinary,recovery,_,ok=probe.support(meta,split,role);require(ok,'SUPPORT')
    train=split=='train';require(int(train.sum())==1562,'TRAIN')
    raw,meta,role,target,z,ordinary,recovery=(x[train].copy() for x in (raw,meta,role,target,arrays['latent'],ordinary,recovery))
    obs=raw[:,:103];a=raw[:,103:132];rx,nr=standard(obs);zx,nz=standard(z)
    state=tuple(arrays['state_'+str(i)] for i in range(4));act=tuple(arrays['action_'+str(i)] for i in range(4))
    ps=probe.predict_host(z,np.zeros_like(a),state);pa=probe.predict_host(z,a,act)
    ls=probe.huber_rows(ps,target);la=probe.huber_rows(pa,target)
    groups={};unsafe=(meta[:,9] & sum(1<<k for k in (8,9,10,11)))!=0
    for name,mask in [('ordinary',ordinary),('recovery',recovery)]:
        for motion in range(6):
            for rr in (False,True):
                ix=np.flatnonzero(mask&(meta[:,5]==motion)&(role==rr));key=f'{name}:{motion}:{int(rr)}'
                g=dict(rows=int(ix.size),unique_lanes=int(np.unique(meta[ix,0]).size),unsafe_flag_rows=int(unsafe[ix].sum()),
                       action_saturation=stats(np.mean(np.abs(a[ix])==1,axis=1)),features={})
                for f,(i,j) in probe.FEATURES.items():
                    g['features'][f]=dict(state_huber=stats(ls[ix,i:j].mean(axis=1)),action_huber=stats(la[ix,i:j].mean(axis=1)),
                        signed_standardized_residual=stats((pa[ix,i:j]-target[ix,i:j]).mean(axis=1)),
                        physical_residual_rms=stats(rms((pa[ix,i:j]-target[ix,i:j])*scale[i:j])))
                for label,x in [('raw',rx),('latent',zx)]:
                    nei=neighbors(x[ix],meta[ix]);valid=nei>=0;u=ix[valid];v=ix[nei[valid]]
                    swap=probe.predict_host(z[u],a[v],act)
                    g[label]=dict(matched=int(u.size),unmatched=int(ix.size-u.size),both_no_unsafe_flag=int(np.sum(~unsafe[u]&~unsafe[v])),
                        raw_distance=stats(rms(rx[u]-rx[v])),latent_distance=stats(rms(zx[u]-zx[v])),
                        action_distance=stats(rms(a[u]-a[v])),command_distance=stats(rms(obs[u,9:12]-obs[v,9:12])),
                        event_age_gap=stats(np.abs(meta[u,8]-meta[v,8])),target_distance=stats(rms(target[u]-target[v])),
                        model_swap_change={f:stats(rms(swap[:,i:j]-pa[u,i:j])) for f,(i,j) in probe.FEATURES.items()})
                groups[key]=g
    return dict(status='MECHANISM_DIAGNOSTIC_COMPLETE_HOLD',train_rows=len(raw),groups=groups,raw_varying_dimensions=nr,
        latent_varying_dimensions=nz,scale=scale.tolist(),trace={k:trace_summary(arrays[k+'_trace']) for k in ('state','action')},
        chronology='source-valid pre103 / sampled bounded29 / next103; unchanged command; valid rows exclude event/boundary/terminal/timeout/changed/truncation',
        limitations='Nearest observed actions at other states are not verified feasible here. Distances/quantiles are descriptive, not causal or confidence intervals. No support radius or new scientific gate. Fixed-policy data cannot identify counterfactual recovery. Test replay integrity only.',
        D01=False,D02=False,D03=False,D04=False,**DENIALS)


def write_once(path,v):
    b=canonical(v);require(len(b)<=CAP,'REPORT_CAP')
    with path.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    return sha(b)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True);p.add_argument('--source-preflight',action='store_true');args=p.parse_args(argv)
    root=Path(__file__).resolve().parents[3];require(Path.cwd().resolve()==root,'CWD')
    clean_native();guard=NoNative();sys.meta_path.insert(0,guard)
    try:
        auth,source=admit(root,args.expected_head,args.source_preflight)
        if args.source_preflight:
            print('CAP1_R6B8_SOURCE_PREFLIGHT '+json.dumps(dict(source=source,scope=SCOPE,**DENIALS),sort_keys=True),flush=True);return
        out=root/OUT;require(auth is not None and out.parent.is_dir() and not out.parent.is_symlink() and out.parent.resolve()==out.parent,'OUTPUT')
        out.mkdir(exist_ok=False);ap=write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,source=source))
        try:
            data,arrays=retained(root);pins=[sha(x.tobytes()) for x in data]+[sha(arrays[k].tobytes()) for k in sorted(arrays)]
            result=diagnose(data,arrays);clean_native()
            require(pins==[sha(x.tobytes()) for x in data]+[sha(arrays[k].tobytes()) for k in sorted(arrays)],'MUTATION')
            result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=ap,scope=SCOPE,source=source,retained_pins=PINS)
            rp=write_once(out/'report.json',result);require(json.loads((out/'report.json').read_bytes())==result and sha((out/'report.json').read_bytes())==rp,'REPORT_READBACK')
            print('CAP1_R6B8_DIAGNOSTIC_RESULT '+rp,flush=True)
        except BaseException as exc:
            write_once(out/'stop.json',dict(status='STOP',attempt_sha256=ap,error=repr(exc)[:2048],**DENIALS));raise
    finally:sys.meta_path.remove(guard)


if __name__=='__main__':main()
