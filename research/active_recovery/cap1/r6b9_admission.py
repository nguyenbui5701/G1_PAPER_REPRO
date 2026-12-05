"""R6B9 exact held admission and independent compact evidence reader."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import sys
import unittest
import zipfile
import numpy as np
from . import r6b9_qualification as q

BASE='da6849ac6177c2bbe9ca39cf4a23a23ee5b9f9cd'
ROOT='G1_RESEARCH_RULES.md'
ROOT_BLOB='1d2a6122b7cafbb89750e15b8aff6244fea7d46f'
OLD=b'H4IARL_CAP1_R6B8_R1_DIAG_GO: '
CLOSED=b'H4IARL_CAP1_R6B8_R1_DIAG_CONSUMED: '
MARKER=q.ID.encode()+b': '
PREFIX='research/active_recovery/cap1/'
OUT='m463_runs/m470_h4_m42_cap_r6b9_native'
LAUNCHER='m463_iarl_cap1_r6b9_launcher.sh'
FILES={PREFIX+'r6b9_qualification.py',PREFIX+'r6b9_admission.py',PREFIX+'test_r6b9_admission.py',LAUNCHER}
DOCS={'docs/research_rules/'+n+'.md' for n in ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M41_IARL_RAC')}
PINS={'production.py':'97014e14acf0569ea80a7c5b6cb7f68cb30e35ea',
      'r6b4_diagnostic.py':'2bc94ed575a6e3f9af1e42d19386aa9c573bbe63',
      'r6b5_qualification.py':'d0a1141d79b19cf2b6f8dcdb1f67ca646c0033b9',
      'r6b6_qualification.py':'b9e82b122f0019ea331e1a8f9c304c565eea92da',
      'r6b7_fit.py':'23939d83eed9e253abe84fce89bd36c3684a7e32',
      'actor.py':'ea7aec575fcc2b20478150108a6f4aa2c2d91d58',
      'probe.py':'b1677522065203a1db5885222499cce8cbc6dcd7',
      'qualification.py':'10e3c4905912b6d6d427b50d05039742e832f22a',
      'test_r6b9_qualification.py':'e5311a6003acc6754747d1adc9225a72002fd464'}
R1_OUT='m463_runs/m470_h4_m42_cap_r6b8_r1_diagnosis'
R1_RELEASE='27517d6ddbcceae0d09cccf58a13eec56344dfe7'
R1_PINS={'_outer.receipt.json':'e379e893493386f38989f0932d420f5b080f3b653e2ecd8bb22d8d6aa67408fe',
         '_outer.log':'d363e3a01a05d449dd18b96e53e255fe8f26aa645bce45c8d5373a3dd786ccb3',
         'attempt.json':'e13a075aeec474db6b8cb79ef01e57cfef018218c24560e9c3df92c40a70d9c7',
         'report.json':'9470eab060ea69028b2fb47218028b2cb3819d4545d6392ef1e7463ca4cc3a3e'}
MIB=1024**2
CAPS={'attempt.json':65536,'report.json':256*1024,'stop.json':256*1024,
      'r6b9_pairs.npz':16*MIB,'r6b9_lc_failure.npz':4*MIB}
require=q.require


def sha(raw):return hashlib.sha256(raw).hexdigest()
def blob(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
def canonical(v):return (json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def active(raw):return re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)


def closure(old):
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    return old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)


def marker_payload(source,launcher,numeric,parent):
    require(re.fullmatch('[0-9a-f]{40}',source) and re.fullmatch('[0-9a-f]{64}',launcher),'MARKER_PIN')
    return dict(id=q.ID,source_head=source,launcher_sha256=launcher,output=OUT,scope=q.SCOPE.copy(),
        numeric=numeric,parent_sha256=parent,heads_sha256=q.HEAD_PIN,scale_sha256=q.SCALE_PIN,
        prior_release=R1_RELEASE,prior_pins=R1_PINS.copy(),**q.DENIALS)


def release_marker(old,closed,new,auth):
    require(closed==closure(old) and not active(closed),'CLOSURE_DELTA')
    require(new==closed+MARKER+canonical(auth) and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'RELEASE_DELTA')
    return auth


def read_pin(path,pin,cap):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve()==path and 0<path.stat().st_size<=cap,'PIN_PATH')
    raw=path.read_bytes()
    require(len(raw)<=cap and sha(raw)==pin,'PIN_BYTES')
    return raw


def prior_inputs(root):
    """Only read exact accepted R1 receipts, one pinned scale trace and frozen heads."""
    from . import r6b6_qualification as support,r6b7_fit as fit,r6b7_predictor as pred
    out=root/R1_OUT
    raw={k:read_pin(Path(str(out)+k) if k.startswith('_') else out/k,v,256*1024) for k,v in R1_PINS.items()}
    a,r,o=(json.loads(raw[k]) for k in ('attempt.json','report.json','_outer.receipt.json'))
    require(a['release_head']==r['release_head']==o['release_head']==R1_RELEASE
        and r['authorization']==a['authorization'] and r['attempt_sha256']==R1_PINS['attempt.json']
        and o['status']=='CAPTURE_COMPLETE' and o['outer_rc']==o['tee_rc']==0
        and o['outer_log_sha256']==R1_PINS['_outer.log'] and o['stored_log_bytes']==len(raw['_outer.log'])
        and o['files']=={'attempt.json':R1_PINS['attempt.json'],'report.json':R1_PINS['report.json'],'stop.json':None}
        and r['status']=='MECHANISM_DIAGNOSTIC_COMPLETE_HOLD' and all(r[k] is False for k in q.DENIALS)
        and all(r[k] is False for k in ('D01','D02','D03','D04')),'PRIOR_R1')
    base=root/support.OUT
    receipt=json.loads(read_pin(Path(str(base)+'_outer.receipt.json'),fit.PRIOR_RECEIPT,65536))
    require(receipt['release_head']==fit.PRIOR_RELEASE and receipt['status']=='CAPTURE_COMPLETE'
        and receipt['outer_rc']==receipt['tee_rc']==0 and receipt['files']['report.json']==pred.REPORT_SHA,'SCALE_RECEIPT')
    name=support.names(1)[2]
    read_pin(base/name,receipt['files'][name],4*MIB)
    scale=support.read_trace_npz(base/name,receipt['files'][name])['scale']
    require(fit.array_pin(scale)==fit.EXPECTED_DATA_PINS['scale'] and sha(scale.tobytes())==q.SCALE_PIN,'SCALE')
    arrays=fit.read_artifact(root/fit.OUT/'heads.npz',q.HEAD_PIN)
    return scale,fit.unpack_arrays(arrays)[1][0]


def source_admit(root,head,*,native=False):
    from . import qualification_admission as qa,r6b4_diagnostic as d
    git=lambda *a:qa.git(root,*a)
    require(re.fullmatch('[0-9a-f]{40}',head) and git('rev-parse','HEAD').decode().strip()==head
        and git('symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
        and not git('status','--porcelain','--untracked-files=no')
        and not git('ls-files','--others','--exclude-standard','--','research/active_recovery'),'HEAD')
    source=head;auth=None
    if native:
        parent=git('rev-list','--parents','-n','1',head).decode().split()
        require(len(parent)==2 and parent[0]==head,'RELEASE_PARENT')
        closed=parent[1]; pp=git('rev-list','--parents','-n','1',closed).decode().split()
        require(len(pp)==2 and pp[0]==closed,'CLOSURE_PARENT')
        source=pp[1]
        require(git('diff','--name-only',source,closed).decode().splitlines()==[ROOT]
            and git('diff','--name-only',closed,head).decode().splitlines()==[ROOT],'ROOT_ONLY')
        auth=marker_payload(source,sha((root/LAUNCHER).read_bytes()),dict(band=.02,sha256=d.numeric_digest(.02)),d.PARENT_SHA)
        release_marker(git('show',source+':'+ROOT),git('show',closed+':'+ROOT),git('show',head+':'+ROOT),auth)
    require(git('merge-base',BASE,source).decode().strip()==BASE
        and git('rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB,'BASE')
    changes={}
    for line in git('diff','--name-status','--no-renames',BASE,source).decode().splitlines():
        a=line.split('\t')
        require(len(a)==2 and a[0] in ('A','M') and a[1] in FILES|DOCS,'DELTA')
        changes[a[1]]=a[0]
    require(FILES<=set(changes) and changes[PREFIX+'r6b9_qualification.py']=='M'
        and all(changes[k]=='A' for k in FILES-{PREFIX+'r6b9_qualification.py'}),'INVENTORY')
    for name in FILES|{ROOT}|{PREFIX+k for k in PINS}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
            and path.read_bytes()==git('show',head+':'+name),'SOURCE_BYTES')
        if name.startswith(PREFIX) and name[len(PREFIX):] in PINS:
            require(blob(path.read_bytes())==PINS[name[len(PREFIX):]],'DEPENDENCY')
        if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
    return auth,dict(source_head=source,source_delta=sorted(changes),source_blobs={k:blob((root/k).read_bytes()) for k in sorted(FILES)})


def project_bootstrap(source):
    from . import r6b4_diagnostic as d
    code=d.project_bootstrap(source)
    def replace(a,b):
        nonlocal code
        require(code.count(a)==1,'BOOTSTRAP_ANCHOR')
        code=code.replace(a,b,1)
    replace("ctx['authorization']['id']=='H4IARL_CAP1_R6B4_R2_GO'","ctx['authorization']['id']=='H4IARL_CAP1_R6B9_NATIVE_GO'")
    replace("ctx.update(r6b4_payload=payload,r6b4_network=net,r6b4_pair=r6b4_run_pair)","ctx.update(r6b9_payload=payload,r6b9_network=net,r6b9_callback=r6b9_callback)")
    replace("result=r6b4_run_pair(root,ctx,net,payload,wrapped,initial)","result=r6b9_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b9_scale'])")
    compile(code,'<R6B9 bootstrap>','exec')
    return code


def held_bootstrap():
    from . import production as p,r6b4_diagnostic as d
    require(blob(Path(inspect.getfile(p)).read_bytes())==PINS['production.py'],'BOOTSTRAP_PIN')
    code=project_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b4_online_identity=d.online_identity,r6b9_callback=q.native_callback,r6b4_scope=q.SCOPE)
    exec(compile(code,'<R6B9 bootstrap>','exec'),scope)
    return scope['r6b4_bootstrap'],sha(code.encode())


def outcome_reader():
    from . import r6b4_diagnostic as d
    scope=dict(vars(d),TICKS=q.FORK_TICKS)
    for fn in (d.read_trace,d._validate_trace):
        exec(compile(inspect.getsource(fn),'<R6B9 outcome reader>','exec'),scope)
    return scope['read_trace']


def read_pairs(path,pin,scale,head):
    from . import r6b4_diagnostic as d,probe
    raw=read_pin(path,pin,16*MIB)
    names={'pre','post','z','scale','roles','action','raw_action','logprob','logits','key'}
    names|={a+'_'+k for a in ('prefix','a','b','duplicate') for k in d.TRACE_FIELDS}
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(raw)) as z:
        entries=z.infolist()
        require(len(entries)==len(names) and {v.filename for v in entries}=={k+'.npy' for k in names}
            and sum(v.file_size for v in entries)<=16*MIB and z.testzip() is None,'PAIR_ZIP')
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        require(set(f.files)==names,'PAIR_NAMES')
        a={k:f[k] for k in names}
    require(q.exact(a['scale'],scale) and q.exact(a['roles'],d.online_identity()[1]),'PAIR_SCALE_ROLE')
    for k,shape,typ in (('raw_action',(2,q.LANES,29),np.float32),('logprob',(2,q.LANES),np.float32),
        ('logits',(2,q.LANES,58),np.float32),('key',(2,2),np.uint32)):
        require(a[k].shape==shape and a[k].dtype==typ and np.isfinite(a[k]).all(),'PAIR_'+k)
    require(not q.exact(a['key'][0],a['key'][1]) and q.exact(a['logits'][0],a['logits'][1]),'PAIR_KEYS_LOGITS')
    read=lambda name:{k:a[name+'_'+k] for k in d.TRACE_FIELDS}
    prefix,first,second=map(read,('prefix','a','b'))
    require(all(q.exact(a['duplicate_'+k],first[k][0]) for k in d.TRACE_FIELDS),'PAIR_DUPLICATE_TRACE')
    return q.summarize(prefix,[first,second],a['pre'],a['post'],a['action'],a['z'],scale,head,probe.predict_host,outcome_reader(),a['roles'])


def storage(out):
    total=0
    require(out.is_dir() and not out.is_symlink(),'STORAGE_DIR')
    for path in out.iterdir():
        require(path.name in CAPS and path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=CAPS[path.name],'STORAGE_FILE')
        total+=path.stat().st_size
    require(total<=22*MIB and shutil.disk_usage(out).free>=2*1024**3,'STORAGE_CAP')
    return total


def verify_result(r,expected,ctx):
    require(r['status']=='PAIRED_DIAGNOSTIC_HOLD' and r['scope']==q.SCOPE
        and r['physical_transitions']==ctx['charged_steps']==q.SCOPE['native_steps_max']
        and r['actual_resets']==r['constructor_calls']==r['abstract_reset_traces']==1
        and r['typed_parent_verified'] is r['typed_parent_unchanged'] is r['duplicate_exact'] is True
        and r['first_state_sha256']==r['duplicate_state_sha256']
        and all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('first_state_sha256','full_state_sha256','dr_sha256','artifact_sha256'))
        and all(type(r[k]) is int and r[k]==0 for k in ('probe_optimizer_updates','ppo_optimizer_updates','normalizer_updates','production_committed_rollouts'))
        and all(r[k] is False for k in q.DENIALS|dict(D01=False,D02=False,D03=False,D04=False))
        and all(r[k]==v for k,v in expected.items()),'RESULT')


def main(argv=None):
    from . import production as p,qualification_admission as qa,edge_admission,r6b4_diagnostic as d
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    parser.add_argument('--mode',choices=('source','native'),required=True)
    for name in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
        and t.ssrpc_static_no_native(),'ENTRY')
    native=args.mode=='native'
    auth,evidence=source_admit(root,args.expected_head,native=native)
    boot,projection=held_bootstrap();evidence['bootstrap_sha256']=projection
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(PREFIX.replace('/','.')+name) for name in ('test_r6b9_qualification','test_r6b9_admission'))
    require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() and t.ssrpc_static_no_native(),'REGRESSION')
    print('CAP1_R6B9_SOURCE_PASS '+projection,flush=True)
    if not native:return
    p.r5f_r2e_flag(os.environ)
    require(all(getattr(args,n) is not None for n in ('checkpoint','restore_report','reward_report')),'INPUTS')
    scale,head=prior_inputs(root)
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink()
        and shutil.disk_usage(out.parent).free>=2*1024**3+353*MIB,'RESERVATION')
    out.mkdir(exist_ok=False)
    pin=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid(),source=evidence))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
        training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
        r5f_attempted=False,r5f_scope=q.SCOPE.copy(),r5f_revision='G1',r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None,r6b9_scale=scale,charged_steps=0)
    p._R5F_CONTEXT=ctx
    try:
        result=boot(root,args,ctx,evidence)
        verify_result(result,read_pairs(out/'r6b9_pairs.npz',result['artifact_sha256'],scale,head),ctx)
        require(p.r5f_require_context(root) is ctx and {x.name for x in out.iterdir()}=={'attempt.json','r6b9_pairs.npz'},'FINAL_INVENTORY')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin,bytes_before_report=storage(out))
        digest=qa.write_once(out/'report.json',result);storage(out)
        print('CAP1_R6B9_RESULT '+digest,flush=True)
    except BaseException as exc:
        stop=dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,charged_steps=ctx['charged_steps'],error=repr(exc)[:2048],**q.DENIALS)
        if isinstance(exc,d.LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None


if __name__=='__main__':main()
