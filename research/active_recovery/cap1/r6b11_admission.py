"""Exact R6B11 source and one-use native admission. No production route."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import unittest
import zipfile
from io import BytesIO
import numpy as np
from . import r6b11_curriculum as q,r6b11_native as n
from . import r6b9_admission as old

BASE='449fed5615c406111195d03c5ce11164dbf18989'
ROOT='G1_RESEARCH_RULES.md'
BASE_ROOT_BLOB='15c10851f8d5fa0e8c06db9d2399c14cc582d6c2'
PREFIX='research/active_recovery/cap1/'
OUT='m463_runs/m470_h4_m42_cap_r6b11_native'
LAUNCHER='m463_iarl_cap1_r6b11_launcher.sh'
MARKER=n.ID.encode()+b': '
OLD=b'H4IARL_CAP1_R6B10_NATIVE_GO: '
CLOSED=b'H4IARL_CAP1_R6B10_NATIVE_CONSUMED: '
MODIFIED={PREFIX+x for x in ('r6b11_curriculum.py','r6b11_native.py')}
ADDED={PREFIX+x for x in ('r6b11_admission.py','test_r6b11_admission.py')}|{LAUNCHER}
FILES=MODIFIED|ADDED|{PREFIX+'test_r6b11_curriculum.py'}
DOCS=old.DOCS
PINS=dict(n.PINS,**{'core.py':'d01f68033723aa8ddc387d1fae2b55fdc1ec9c2d',
    'qualification_admission.py':'f0ebf245907134924fb153fe73216ab55207fda5',
    'edge_admission.py':'300b216e391b40f10bde78bd3e7697cdcfcefa39',
    'checkpoint.py':'4f43b45501bd34b259927fd861eb5c273d5bcb3f',
    'actor.py':'ea7aec575fcc2b20478150108a6f4aa2c2d91d58',
    'probe.py':'b1677522065203a1db5885222499cce8cbc6dcd7',
    'feasible_distribution.py':'237f46bbe15498814964376ce8eb6ec91fd4e7c9',
    'r6b5_qualification.py':'d0a1141d79b19cf2b6f8dcdb1f67ca646c0033b9',
    'r6b7_fit.py':'23939d83eed9e253abe84fce89bd36c3684a7e32',
    'r6b9_admission.py':'1a6051157c860e6d47dca169a16d9a8ddd7cce30',
    'r6b9_qualification.py':'86692e01059eaa1988a62f836fc1e148522e6403',
    'r6b10_qualification.py':'8f6a75113ac33dec0b55168d24f3762102dbe6a7'})
PRIOR_RELEASE='b62d7c888e5b614228d31e962009d808012cbe57'
PRIOR_OUT='m463_runs/m470_h4_m42_cap_r6b10_native'
PRIOR_PINS={'_outer.receipt.json':'3e2f02ac7bf8738dbabe06cf538a7e2b0ae0d85b3ba59737946ee4189d38daf3',
    '_outer.log':'38621d0b4df061eac2d2b832dc6a73f40b9d4c0cf17d67232174b052cde0a2fd',
    'attempt.json':'e97f5b9718d03c314ffdc8debb14db499d36a70a948c382ddffda70d09e10eb7',
    'report.json':'8f0f180387950bc9e772e58bae0781113a660d37dc5b5350c4807cd2b68ab04d',
    'r6b10_sequences.npz':'848b7b358c2d39f193d61bf3157b67641af6a90692a28d4d206e6ad7e67fd010'}
MIB=1024**2
CAPS={'attempt.json':65536,'report.json':256*1024,'stop.json':256*1024,
      'r6b11_experience.npz':q.CAP,'r6b11_lc_failure.npz':4*MIB}
DISK_CAP=134*MIB
require=q.require
sha,blob,canonical,active,read_pin=old.sha,old.blob,old.canonical,old.active,old.read_pin

def closed_root(original):
    require(blob(original)==BASE_ROOT_BLOB and original.endswith(b'\n'),'BASE_ROOT')
    rows=active(original)
    require(len(rows)==1 and rows[0].startswith(OLD) and CLOSED not in original and MARKER not in original,'OLD_MARKER')
    closed=original.replace(rows[0],CLOSED+rows[0][len(OLD):],1)
    require(not active(closed),'CLOSURE')
    return closed

def marker_payload(source,launcher):
    from . import r6b4_diagnostic as d,r6b10_native as prev
    require(re.fullmatch('[0-9a-f]{40}',source) and re.fullmatch('[0-9a-f]{64}',launcher),'MARKER_PIN')
    return dict(id=n.ID,source_head=source,launcher_sha256=launcher,output=OUT,
        scope=q.SCOPE.copy(),curriculum=q.CONTRACT.copy(),
        numeric=dict(band=.02,sha256=d.numeric_digest(.02)),parent_sha256=d.PARENT_SHA,
        scale_sha256=prev.SCALE_PIN,prior_release=PRIOR_RELEASE,prior_pins=PRIOR_PINS.copy(),
        storage_caps=CAPS.copy(),disk_cap=DISK_CAP,outer_log_max_bytes=16*MIB,**q.DENIALS)

def release_marker(original,closed,new,auth):
    require(closed==closed_root(original),'CLOSED_ROOT')
    require(new==closed+MARKER+canonical(auth) and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'RELEASE_DELTA')
    return auth

def source_admit(root,head,*,native=False):
    from . import qualification_admission as qa
    git=lambda *a:qa.git(root,*a)
    require(re.fullmatch('[0-9a-f]{40}',head) and git('rev-parse','HEAD').decode().strip()==head
        and git('symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
        and git('rev-parse','refs/remotes/origin/experiment/b1-hardware-scaled').decode().strip()==head
        and not git('status','--porcelain','--untracked-files=no')
        and not git('ls-files','--others','--exclude-standard','--','research/active_recovery'),'HEAD')
    original=git('show',BASE+':'+ROOT);closed=closed_root(original)
    source=head;auth=None
    if native:
        pp=git('rev-list','--parents','-n','1',head).decode().split()
        require(len(pp)==2 and pp[0]==head,'RELEASE_PARENT')
        source=pp[1]
        require(git('diff','--name-only',source,head).decode().splitlines()==[ROOT],'ROOT_ONLY')
        auth=marker_payload(source,sha((root/LAUNCHER).read_bytes()))
        release_marker(original,git('show',source+':'+ROOT),git('show',head+':'+ROOT),auth)
    else:
        require(git('show',source+':'+ROOT) in (original,closed),'SOURCE_MARKER')
    require(git('merge-base',BASE,source).decode().strip()==BASE,'BASE')
    changes={}
    for line in git('diff','--name-status','--no-renames',BASE,source).decode().splitlines():
        a=line.split('\t')
        require(len(a)==2 and ((a[0]=='A' and a[1] in ADDED) or
            (a[0]=='M' and a[1] in MODIFIED|DOCS|{ROOT})),'DELTA')
        changes[a[1]]=a[0]
    require(ADDED|MODIFIED<=set(changes),'INVENTORY')
    if native:
        # A distinct root-only closure must occur before the root-only release.
        commits=git('rev-list','--ancestry-path',BASE+'..'+source).decode().splitlines()
        closures=[]
        for commit in commits:
            pp=git('rev-list','--parents','-n','1',commit).decode().split()
            require(len(pp)==2,'LINEAR_HISTORY')
            if git('diff','--name-only',pp[1],commit).decode().splitlines()==[ROOT]:
                if git('show',pp[1]+':'+ROOT)==original and git('show',commit+':'+ROOT)==closed:
                    closures.append(commit)
        require(len(closures)==1,'CLOSURE_HISTORY')
    checks={PREFIX+k:v for k,v in PINS.items()}
    checks['m463_coverage_env.py']='fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b'
    for name in FILES|{ROOT}|set(checks):
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
            and path.read_bytes()==git('show',head+':'+name),'SOURCE_BYTES')
        if name in checks:require(blob(path.read_bytes())==checks[name],'DEPENDENCY')
        if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
    return auth,dict(source_head=source,source_delta=sorted(changes),
        source_blobs={k:blob((root/k).read_bytes()) for k in sorted(FILES)},
        dependency_blobs=checks)

def prior_inputs(root):
    """Rehash consumed R6B10 only; read its already-qualified scale, no fit/head evaluation."""
    from . import r6b7_fit as fit,r6b10_native as prev
    out=root/PRIOR_OUT
    raw={k:read_pin(Path(str(out)+k) if k.startswith('_') else out/k,v,
        64*MIB if k.endswith('.npz') else 256*1024) for k,v in PRIOR_PINS.items()}
    a,r,o=(json.loads(raw[k]) for k in ('attempt.json','report.json','_outer.receipt.json'))
    require(a['release_head']==r['release_head']==o['release_head']==PRIOR_RELEASE
        and r['authorization']==a['authorization'] and r['authorization']['id']=='H4IARL_CAP1_R6B10_NATIVE_GO'
        and r['attempt_sha256']==PRIOR_PINS['attempt.json'] and r['artifact_sha256']==PRIOR_PINS['r6b10_sequences.npz']
        and o['status']=='CAPTURE_COMPLETE' and o['mode']=='native' and o['outer_rc']==o['tee_rc']==0
        and o['outer_log_sha256']==PRIOR_PINS['_outer.log'] and o['stored_log_bytes']==len(raw['_outer.log'])
        and o['files']=={'attempt.json':PRIOR_PINS['attempt.json'],'report.json':PRIOR_PINS['report.json'],
            'r6b10_sequences.npz':PRIOR_PINS['r6b10_sequences.npz'],'stop.json':None,'r6b10_lc_failure.npz':None}
        and r['status']=='ACTION_SEQUENCE_DIAGNOSTIC_HOLD' and r['physical_transitions']==208768
        and r['selected']==37 and r['recovery']==13 and r['nominal']==24
        and r['safe_success_discordant']==0 and r['utility_unknown']==2
        and r['typed_parent_verified'] is r['typed_parent_unchanged'] is True
        and all(r[k] is False for k in q.DENIALS|dict(D01=False,D02=False,D03=False,D04=False)),'PRIOR')
    with zipfile.ZipFile(BytesIO(raw['r6b10_sequences.npz'])) as z:
        entries=z.infolist()
        require(len(entries)==len({v.filename for v in entries}) and
            sum(v.file_size for v in entries)<=64*MIB and z.testzip() is None,'PRIOR_ZIP')
    with np.load(BytesIO(raw['r6b10_sequences.npz']),allow_pickle=False) as f:
        scale=f['scale'].copy()
    require(fit.array_pin(scale)==fit.EXPECTED_DATA_PINS['scale'] and sha(scale.tobytes())==prev.SCALE_PIN,'SCALE')
    return scale

def storage(out):
    require(out.is_dir() and not out.is_symlink(),'STORAGE_DIR')
    total=0
    for path in out.iterdir():
        require(path.name in CAPS and path.is_file() and not path.is_symlink()
            and 0<path.stat().st_size<=CAPS[path.name],'STORAGE_FILE')
        total+=path.stat().st_size
    require(total<=DISK_CAP and shutil.disk_usage(out).free>=2*1024**3,'STORAGE_CAP')
    return total

def verify_result(r,expected,ctx):
    from . import r6b4_diagnostic as d
    require(r['status'] in ('FEASIBLE_SUPPORT_HOLD','FEASIBLE_SUPPORT_DIRECTIONAL_ONLY')
        and r['scope']==q.SCOPE==r['diagnostic_budget']
        and r['physical_transitions']==ctx['charged_steps']==q.SCOPE['native_steps_max']
        and r['actual_resets']==r['constructor_calls']==r['abstract_reset_traces']==1
        and r['typed_parent_sha256']==d.PARENT_SHA
        and r['typed_parent_verified'] is r['typed_parent_unchanged'] is True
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
    for key in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+key,type=Path)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
        and t.ssrpc_static_no_native(),'ENTRY')
    native=args.mode=='native'
    auth,evidence=source_admit(root,args.expected_head,native=native)
    boot,callback,projection=n.held_bindings();evidence['projection_sha256']=projection
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(PREFIX.replace('/','.')+name)
        for name in ('test_r6b11_curriculum','test_r6b11_admission'))
    require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() and t.ssrpc_static_no_native(),'REGRESSION')
    print('CAP1_R6B11_SOURCE_PASS '+sha(canonical(projection)),flush=True)
    if not native:return
    p.r5f_r2e_flag(os.environ)
    require(all(getattr(args,k) is not None for k in ('checkpoint','restore_report','reward_report')),'INPUTS')
    scale=prior_inputs(root)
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
        environment=None,env_type=None,config=None,r6b11_scale=scale,r6b11_admitted=True,charged_steps=0)
    p._R5F_CONTEXT=ctx
    try:
        result=boot(root,args,ctx,evidence)
        verify_result(result,n.read_capture(out/'r6b11_experience.npz',result['artifact_sha256']),ctx)
        require(p.r5f_require_context(root) is ctx and {x.name for x in out.iterdir()}=={'attempt.json','r6b11_experience.npz'},'FINAL_INVENTORY')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin,bytes_before_report=storage(out))
        digest=qa.write_once(out/'report.json',result);storage(out)
        print('CAP1_R6B11_RESULT '+digest,flush=True)
    except BaseException as exc:
        stop=dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,charged_steps=ctx['charged_steps'],error=repr(exc)[:2048],**q.DENIALS)
        if isinstance(exc,d.LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None

if __name__=='__main__':main()
