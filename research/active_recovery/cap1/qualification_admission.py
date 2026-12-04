"""One-use CAP1 disposable qualification admission; never production training."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT='G1_RESEARCH_RULES.md'
ROOT_BLOB='833cfb6d58d4e9de10ec1408f331165e735705ab'
OLD=b'H4IARL_CAP1_PRETRAIN_QUAL_R1_GO: '
CLOSED=b'H4IARL_CAP1_PRETRAIN_QUAL_R1_CONSUMED: '
MARKER=b'H4IARL_CAP1_PRETRAIN_QUAL_R2_GO: '
LAUNCHER='m463_iarl_cap1_pretrain_qual_r2_launcher.sh'
OUT=Path('m463_runs/m470_h4_m42_cap1_pretrain_qual_r2')
PARENT='1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
SCOPE={'constructor_calls':1,'abstract_reset_traces':1,'reference_updates':2,
       'cap1_proposals':3,'physical_transitions':0,'production_optimizer_updates':0}
_CONTEXT=None


def require(ok,label):
    if not bool(ok):raise RuntimeError('CAP1_ADMISSION_'+label)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def canonical(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def expected_marker(source_head,launcher_sha):
    require(re.fullmatch('[0-9a-f]{40}',source_head) and re.fullmatch('[0-9a-f]{64}',launcher_sha),'PIN_SCHEMA')
    return dict(id='H4-M42-CAP1-PRETRAIN-QUAL-R2',source_head=source_head,launcher_sha256=launcher_sha,
                parent_sha256=PARENT,output=str(OUT),scope=SCOPE.copy(),training_authorized=False)


def validate_marker(old,new,source_head,launcher_sha):
    """Only the separately Owner-approved root-only closure + release is valid."""
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    auth=expected_marker(source_head,launcher_sha)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and len(active(new))==1,'ROOT_DELTA')
    return auth


def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args],timeout=45)


def validate_release(root,release_head):
    root=Path(root).resolve()
    require(re.fullmatch('[0-9a-f]{40}',release_head) and git(root,'rev-parse','HEAD').decode().strip()==release_head and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled' and not git(root,'status','--porcelain','--untracked-files=no'),'HEAD')
    parents=git(root,'rev-list','--parents','-n','1',release_head).decode().split()
    require(len(parents)==2 and parents[0]==release_head,'RELEASE_PARENT')
    source=parents[1]
    require(git(root,'diff','--name-only',source,release_head).decode().splitlines()==[ROOT] and git(root,'rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB,'ROOT_ONLY')
    old=git(root,'show',source+':'+ROOT)
    p=root/ROOT;launcher=root/LAUNCHER
    require(p.is_file() and not p.is_symlink() and launcher.is_file() and not launcher.is_symlink(),'FILES')
    raw=p.read_bytes();auth=validate_marker(old,raw,source,sha(launcher.read_bytes()))
    require(raw==git(root,'show',release_head+':'+ROOT),'ROOT_BYTES')
    return auth


def write_once(path,value):
    raw=canonical(value);require(len(raw)<=256*1024,'REPORT_CAP')
    with Path(path).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return sha(raw)


def reserve(root,auth,release_head):
    out=Path(root)/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'OUTPUT_USED')
    require(shutil.disk_usage(out.parent).free>=2*1024**3+17*1024**2,'DISK_RESERVE')
    out.mkdir(exist_ok=False)
    attempt=dict(authorization=auth,release_head=release_head,pid=os.getpid())
    pin=write_once(out/'attempt.json',attempt)
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return out,pin


def require_context(root):
    ctx=_CONTEXT
    if ctx is None:raise RuntimeError('CAP1_PRODUCTION_RUNTIME_HELD')
    require(Path(root).resolve()==ctx['root'] and ctx['pid']==os.getpid() and ctx['training_authorized'] is False and ctx['qualification_role']=='CAP1_DISPOSABLE_LEARNING','CONTEXT')
    p=ctx['out']/'attempt.json'
    require(ctx['out'].is_dir() and not ctx['out'].is_symlink() and p.is_file() and not p.is_symlink() and sha(p.read_bytes())==ctx['attempt_sha256'],'ATTEMPT')
    require(validate_release(root,ctx['release_head'])==ctx['authorization'],'CONTEXT_RELEASE')
    return ctx


def main(argv=None):
    import argparse
    global _CONTEXT
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    for flag in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[3]
    require(_CONTEXT is None and Path.cwd().resolve()==root,'ENTRY')
    import m463_push_ppo_train as legacy
    require(legacy.ssrpc_static_no_native(),'NATIVE_ALREADY_IMPORTED')
    auth=validate_release(root,args.expected_head)
    require(not (root/'m463_runs/m470_h4_m42_iarl_cap1').exists() and not (root/'m463_runs/m470_h4_m42_iarl_cap1').is_symlink(),'PRODUCTION_OUTPUT')
    out,pin=reserve(root,auth,args.expected_head)
    _CONTEXT=dict(root=root,out=out,authorization=auth,release_head=args.expected_head,source_head=auth['source_head'],pid=os.getpid(),attempt_sha256=pin,args=args,qualification_role='CAP1_DISPOSABLE_LEARNING',training_authorized=False,pretraining_attempted=False,template_attempted=False,learning_qualification_attempted=False,constructor_attempted=False,environment=None,env_type=None,config=None,template=None)
    try:
        from .qualification import qualify_pretraining
        report=qualify_pretraining(root,args)
        require(require_context(root) is _CONTEXT and report['status']=='FOCUSED_TEMPLATE_LEARNING_PASS' and report['training_authorized'] is False,'RESULT')
        report.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin)
        digest=write_once(out/'report.json',report)
        print('CAP1_PRETRAIN_QUAL_PASS '+digest,flush=True)
    except BaseException as exc:
        write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,error=repr(exc)[:2048],training_authorized=False))
        raise
    finally:_CONTEXT=None
