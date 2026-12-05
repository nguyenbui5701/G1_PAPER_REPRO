"""R6B10 exact source admission; native dispatch requires a distinct Owner release."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import unittest
from . import r6b10_qualification as q, r6b10_native as n
from . import r6b9_admission as old

BASE='288c4224e0cf8df33cb0ff1e6fb219ed11286d99'
ROOT='G1_RESEARCH_RULES.md'
ROOT_BLOB='500c4e98fbd11d5581167835c8cad9ac7f8eab95'
MARKER=n.ID.encode()+b': '
PREFIX='research/active_recovery/cap1/'
OUT='m463_runs/m470_h4_m42_cap_r6b10_native'
LAUNCHER='m463_iarl_cap1_r6b10_launcher.sh'
FILES={PREFIX+x for x in ('r6b10_qualification.py','r6b10_native.py','r6b10_admission.py',
       'test_r6b10_qualification.py','test_r6b10_admission.py')}|{LAUNCHER}
DOCS=old.DOCS
PINS=dict(old.PINS,**{'r6b9_qualification.py':'86692e01059eaa1988a62f836fc1e148522e6403',
                    'r6b9_admission.py':'1a6051157c860e6d47dca169a16d9a8ddd7cce30'})
PRIOR_RELEASE='b92c7ae14cefdc2f90235a9e4f08b34a10c1f7d3'
PRIOR_PINS={'_outer.receipt.json':'e41f86e3e68beb533fdfeaa4e5c2923b74ef91a26b64348a729a2737529b014d',
            '_outer.log':'6ecd8e2f02a9789f0ce9f5464947d12ce60a5271a576d58db9c6c431b5a7da5f',
            'attempt.json':'85f19776496c4307985ab8ace194bcfddbfb1eac9a2edbc216d1f1570d371a53',
            'report.json':'06857228e79b0c7b8aba220ee58525cd761f3d140da252504731fcf18d12a738',
            'r6b9_pairs.npz':'929a6687cc6afe5728066e8a3168cfdb0426475603dea3f2e3d09b157d0d6286'}
MIB=1024**2
CAPS={'attempt.json':65536,'report.json':256*1024,'stop.json':256*1024,
      'r6b10_sequences.npz':n.CAP,'r6b10_lc_failure.npz':4*MIB}
require=q.require
sha,blob,canonical,active,read_pin=old.sha,old.blob,old.canonical,old.active,old.read_pin


def marker_payload(source,launcher,numeric,parent):
    require(re.fullmatch('[0-9a-f]{40}',source) and re.fullmatch('[0-9a-f]{64}',launcher),'MARKER_PIN')
    return dict(id=n.ID,source_head=source,launcher_sha256=launcher,output=OUT,scope=q.SCOPE.copy(),
                numeric=numeric,parent_sha256=parent,heads_sha256=n.HEAD_PIN,scale_sha256=n.SCALE_PIN,
                prior_release=PRIOR_RELEASE,prior_pins=PRIOR_PINS.copy(),
                storage_caps=CAPS.copy(),outer_log_max_bytes=16*MIB,**q.DENIALS)


def release_marker(closed,new,auth):
    require(blob(closed)==ROOT_BLOB and not active(closed) and closed.endswith(b'\n')
            and MARKER not in closed and b'H4IARL_CAP1_R6B9_NATIVE_CONSUMED: ' in closed,'CLOSED_ROOT')
    require(new==closed+MARKER+canonical(auth) and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'RELEASE_DELTA')
    return auth


def source_admit(root,head,*,native=False):
    from . import qualification_admission as qa,r6b4_diagnostic as d
    git=lambda *a:qa.git(root,*a)
    require(re.fullmatch('[0-9a-f]{40}',head) and git('rev-parse','HEAD').decode().strip()==head
            and git('symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
            and not git('status','--porcelain','--untracked-files=no')
            and not git('ls-files','--others','--exclude-standard','--','research/active_recovery'),'HEAD')
    source=head;auth=None
    if native:
        pp=git('rev-list','--parents','-n','1',head).decode().split()
        require(len(pp)==2 and pp[0]==head,'RELEASE_PARENT')
        source=pp[1]
        require(git('diff','--name-only',source,head).decode().splitlines()==[ROOT],'ROOT_ONLY')
        auth=marker_payload(source,sha((root/LAUNCHER).read_bytes()),dict(band=.02,sha256=d.numeric_digest(.02)),d.PARENT_SHA)
        release_marker(git('show',source+':'+ROOT),git('show',head+':'+ROOT),auth)
    require(git('merge-base',BASE,source).decode().strip()==BASE
            and git('rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB,'BASE')
    changes={}
    for line in git('diff','--name-status','--no-renames',BASE,source).decode().splitlines():
        a=line.split('\t')
        require(len(a)==2 and ((a[0]=='A' and a[1] in FILES) or (a[0]=='M' and a[1] in DOCS)),'DELTA')
        changes[a[1]]=a[0]
    require(FILES<=set(changes),'INVENTORY')
    for name in FILES|{ROOT}|{PREFIX+k for k in PINS}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and path.read_bytes()==git('show',head+':'+name),'SOURCE_BYTES')
        if name.startswith(PREFIX) and name[len(PREFIX):] in PINS:
            require(blob(path.read_bytes())==PINS[name[len(PREFIX):]],'DEPENDENCY')
        if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
    return auth,dict(source_head=source,source_delta=sorted(changes),
                     source_blobs={k:blob((root/k).read_bytes()) for k in sorted(FILES)})


def held_bootstrap():
    from . import production as p,r6b4_diagnostic as d
    require(blob(Path(inspect.getfile(p)).read_bytes())==PINS['production.py'],'BOOTSTRAP_PIN')
    code=n.project_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b4_online_identity=d.online_identity,r6b10_callback=n.native_callback,r6b4_scope=q.SCOPE)
    exec(compile(code,'<R6B10 bootstrap>','exec'),scope)
    return scope['r6b4_bootstrap'],sha(code.encode())


def prior_inputs(root):
    """Hash accepted R6B9 evidence; reuse old pinned scale and head, no prior diagnostic rerun."""
    out=root/old.OUT
    raw={k:read_pin(Path(str(out)+k) if k.startswith('_') else out/k,v,16*MIB if k.endswith('.npz') else 256*1024)
         for k,v in PRIOR_PINS.items()}
    a,r,o=(json.loads(raw[k]) for k in ('attempt.json','report.json','_outer.receipt.json'))
    require(a['release_head']==r['release_head']==o['release_head']==PRIOR_RELEASE
            and r['authorization']==a['authorization'] and r['attempt_sha256']==PRIOR_PINS['attempt.json']
            and r['artifact_sha256']==PRIOR_PINS['r6b9_pairs.npz']
            and o['status']=='CAPTURE_COMPLETE' and o['outer_rc']==o['tee_rc']==0
            and o['outer_log_sha256']==PRIOR_PINS['_outer.log'] and o['stored_log_bytes']==len(raw['_outer.log'])
            and o['files']=={'attempt.json':PRIOR_PINS['attempt.json'],'report.json':PRIOR_PINS['report.json'],
                             'r6b9_pairs.npz':PRIOR_PINS['r6b9_pairs.npz'],'stop.json':None,'r6b9_lc_failure.npz':None}
            and r['status']=='PAIRED_DIAGNOSTIC_HOLD' and r['physical_transitions']==38016
            and r['anchor_count']==40 and r['excluded_lanes']==88 and r['duplicate_exact'] is True
            and all(r[k] is False for k in q.DENIALS|dict(D01=False,D02=False,D03=False,D04=False)),'PRIOR_R6B9')
    return old.prior_inputs(root)


def storage(out):
    total=0
    require(out.is_dir() and not out.is_symlink(),'STORAGE_DIR')
    for path in out.iterdir():
        require(path.name in CAPS and path.is_file() and not path.is_symlink()
                and 0<path.stat().st_size<=CAPS[path.name],'STORAGE_FILE')
        total+=path.stat().st_size
    require(total<=70*MIB and shutil.disk_usage(out).free>=2*1024**3,'STORAGE_CAP')
    return total


def verify_result(r,expected,ctx):
    from . import r6b4_diagnostic as d
    forks=[s['tick'] for s in expected['slots'] if s['nominal']+s['recovery']>0]
    require(r['status']=='ACTION_SEQUENCE_DIAGNOSTIC_HOLD' and r['scope']==q.SCOPE
            and r['diagnostic_budget']==q.SCOPE and r['physical_transitions']==ctx['charged_steps']==expected['physical_transitions']
            and r['physical_transitions']==q.LANES*(q.CHECKPOINTS[-1]+len(forks)*(2*q.TAIL+1))
            and r['physical_transitions']<=q.SCOPE['native_steps_max']
            and r['actual_resets']==r['constructor_calls']==r['abstract_reset_traces']==1
            and r['typed_parent_sha256']==d.PARENT_SHA
            and r['typed_parent_verified'] is r['typed_parent_unchanged'] is r['duplicate_exact'] is True
            and [w['tick'] for w in r['fork_witnesses']]==forks
            and all(w['first_state_sha256']==w['duplicate_state_sha256']
                    and all(re.fullmatch('[0-9a-f]{64}',w[k]) for k in ('first_state_sha256','duplicate_state_sha256','full_state_sha256'))
                    for w in r['fork_witnesses'])
            and all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('dr_sha256','artifact_sha256'))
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
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(PREFIX.replace('/','.')+name)
                             for name in ('test_r6b10_qualification','test_r6b10_admission'))
    require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() and t.ssrpc_static_no_native(),'REGRESSION')
    print('CAP1_R6B10_SOURCE_PASS '+projection,flush=True)
    if not native:return
    p.r5f_r2e_flag(os.environ)
    require(all(getattr(args,k) is not None for k in ('checkpoint','restore_report','reward_report')),'INPUTS')
    scale,head=prior_inputs(root)
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink()
            and shutil.disk_usage(out.parent).free>=2*1024**3+417*MIB,'RESERVATION')
    out.mkdir(exist_ok=False)
    pin=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid(),source=evidence))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
             attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
             training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
             r5f_attempted=False,r5f_scope=q.SCOPE.copy(),r5f_revision='G1',r5f_typed_parent_verified=False,
             environment=None,env_type=None,config=None,r6b10_scale=scale,r6b10_admitted=True,charged_steps=0)
    p._R5F_CONTEXT=ctx
    try:
        result=boot(root,args,ctx,evidence)
        verify_result(result,n.read_capture(out/'r6b10_sequences.npz',result['artifact_sha256'],scale,head),ctx)
        require(p.r5f_require_context(root) is ctx and {x.name for x in out.iterdir()}=={'attempt.json','r6b10_sequences.npz'},'FINAL_INVENTORY')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin,bytes_before_report=storage(out))
        digest=qa.write_once(out/'report.json',result);storage(out)
        print('CAP1_R6B10_RESULT '+digest,flush=True)
    except BaseException as exc:
        stop=dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,charged_steps=ctx['charged_steps'],error=repr(exc)[:2048],**q.DENIALS)
        if isinstance(exc,d.LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None


if __name__=='__main__':main()
