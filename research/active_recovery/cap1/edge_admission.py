"""Distinct held CAP1 R5B-R1 native edge admission; no PPO execution."""
import json
import os
import re
import shutil
from pathlib import Path
from .qualification_admission import canonical,sha,git,write_once

ROOT='G1_RESEARCH_RULES.md'
ROOT_BLOB='5fff0fba8c3451926ca294f677fb1ecb6b091aaa'
BASE='42d8f323e8ce96f71b7ec097f4851d19d39b5e02'
STOP_RELEASE='7ca80d2f134616ea2461b79888998a3d35dd2801'
STOP_OUT=Path('m463_runs/m470_h4_m42_cap1_native_edge')
STOP_PINS=dict(attempt_sha256='b0f3ce66ee26174bd40f8368333a38a82ae7ca2dd6d3c1eb50ae6bd1b149c11d',
    outer_log_sha256='e4438893a082feb46f3001bfa248a272d92e33d4e4058493fc0ccfcf6f5d27b1',
    stop_sha256='101efcf89a1d862803cd3dabb65a86214049f3f1e0154386fb082205dad884c2')
R4_RELEASE='fa7189040c81e2536ca0eeedd6991a32f9aedaeb'
OLD=b'H4IARL_CAP1_NATIVE_EDGE_GO: '
CLOSED=b'H4IARL_CAP1_NATIVE_EDGE_CONSUMED: '
MARKER=b'H4IARL_CAP1_NATIVE_EDGE_R1_GO: '
OLD_LAUNCHER='m463_iarl_cap1_native_edge_launcher.sh'
LAUNCHER='m463_iarl_cap1_native_edge_r1_launcher.sh'
OUT=Path('m463_runs/m470_h4_m42_cap1_native_edge_r1')
PARENT='1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
SCOPE=dict(constructor_calls=1,reset_lanes=1,native_steps=24,optimizer_updates=0)
PREFIX='research/active_recovery/cap1/'
DOCS={'docs/research_rules/'+n+'.md' for n in ('CURRENT_STATE','ACTIVE_EXPERIMENT','M41_IARL_RAC','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX')}
R4_CODE={PREFIX+n for n in ('production.py','qualification.py','test_production.py','edge_admission.py','test_edge_admission.py')}|{OLD_LAUNCHER}
CODE={PREFIX+n for n in ('edge_admission.py','test_edge_admission.py')}|{LAUNCHER}
_CONTEXT=None


def require(ok,label):
    if not bool(ok):raise RuntimeError('CAP1_EDGE_'+label)


def expected_marker(source,launcher):
    require(re.fullmatch('[0-9a-f]{40}',source) and re.fullmatch('[0-9a-f]{64}',launcher),'PIN')
    return dict(id='H4-M42-CAP1-NATIVE-EDGE-R1',source_head=source,launcher_sha256=launcher,
        parent_sha256=PARENT,output=str(OUT),scope=SCOPE.copy(),training_authorized=False)


def validate_marker(old,new,source,launcher):
    active=lambda x:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',x)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old
        and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    auth=expected_marker(source,launcher)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and len(active(new))==1,'ROOT_DELTA')
    return auth


def validate_release(root,head):
    root=Path(root).resolve()
    g=lambda *a:git(root,*a).decode().strip()
    require(re.fullmatch('[0-9a-f]{40}',head) and g('rev-parse','HEAD')==head
        and g('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not g('status','--porcelain','--untracked-files=no'),'HEAD')
    parents=g('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'RELEASE_PARENT')
    source=parents[1]
    require(g('diff','--name-only',source,head)==ROOT
        and g('rev-parse',source+':'+ROOT)==ROOT_BLOB
        and g('rev-list','--parents','-n','1',source).split()==[source,BASE]
        and set(g('diff','--name-only',BASE,source).splitlines())==CODE|DOCS,'SOURCE_DELTA')
    rp=root/ROOT;lp=root/LAUNCHER
    require(all(x.is_file() and not x.is_symlink() for x in (rp,lp)),'FILES')
    raw=rp.read_bytes()
    require(raw==git(root,'show',head+':'+ROOT),'ROOT_BYTES')
    return validate_marker(git(root,'show',source+':'+ROOT),raw,source,sha(lp.read_bytes()))


def read_consumed_stop(root):
    """Verify the consumed R5B evidence in place; never modify it."""
    out=Path(root)/STOP_OUT
    require(out.parent.is_dir() and not out.parent.is_symlink()
        and out.is_dir() and not out.is_symlink(),'STOP_DIR')
    require(not (out/'report.json').exists() and not (out/'report.json').is_symlink(),'STOP_REPORT')
    def read(path,cap):
        require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap,'STOP_FILE '+path.name)
        return path.read_bytes()
    attempt=read(out/'attempt.json',256*1024)
    stop=read(out/'stop.json',256*1024)
    log=read(out.with_name(out.name+'_outer.log'),16*1024**2)
    receipt=read(out.with_name(out.name+'_outer.receipt.json'),256*1024)
    require(dict(attempt_sha256=sha(attempt),stop_sha256=sha(stop),outer_log_sha256=sha(log))==STOP_PINS
        and len(log)==1165,'STOP_PINS')
    a,s,r=map(json.loads,(attempt,stop,receipt))
    require(r==dict(status='STOP',release_head=STOP_RELEASE,outer_rc=1,tee_rc=0,
        stored_log_bytes=1165,report_sha256=None,training_authorized=False,
        promotion_authorized=False,**STOP_PINS),'STOP_RECEIPT')
    require(a['release_head']==s['release_head']==STOP_RELEASE
        and s['status']=='STOP' and s['attempt_sha256']==STOP_PINS['attempt_sha256']
        and s['training_authorized'] is False and a['authorization']['training_authorized'] is False
        and a['authorization']['output']==str(STOP_OUT) and a['authorization']['scope']==SCOPE
        and 'SyntaxError' in s['error'] and b'SyntaxError: unterminated string literal' in log,'STOP_SCOPE')
    return dict(status='CONSUMED_STOP_VERIFIED',release_head=STOP_RELEASE,
        receipt_sha256=sha(receipt),**STOP_PINS)


def require_context(root):
    ctx=_CONTEXT
    if ctx is None:raise RuntimeError('CAP1_PRODUCTION_RUNTIME_HELD')
    require(Path(root).resolve()==ctx['root'] and ctx['pid']==os.getpid()
        and ctx['qualification_role']=='CAP1_NATIVE_EDGE' and ctx['training_authorized'] is False,'CONTEXT')
    p=ctx['out']/'attempt.json'
    require(ctx['out'].is_dir() and not ctx['out'].is_symlink() and p.is_file()
        and not p.is_symlink() and sha(p.read_bytes())==ctx['attempt_sha256'],'ATTEMPT')
    require(validate_release(root,ctx['release_head'])==ctx['authorization'],'RELEASE')
    return ctx


def qualify_source(root,auth):
    """Rebind exact R4 evidence, unchanged runtime source and reviewed delta."""
    import sys
    from importlib.machinery import PathFinder
    from . import production,projection,adapters,qualification
    import m463_push_ppo_train as legacy
    root=Path(root)
    require(legacy.ssrpc_static_no_native(),'NATIVE_ALREADY_IMPORTED')
    r4=production.read_r4_evidence(root)
    report=json.loads((root/production.R4_EVIDENCE/'report.json').read_bytes())
    native=report['native']['source_delta']
    g=lambda *a:git(root,*a).decode().strip()
    def read(name):
        path=root/name
        require(path.is_file() and not path.is_symlink(),'SOURCE_FILE '+name)
        raw=path.read_bytes()
        require(qualification.blob(raw)==g('rev-parse',auth['source_head']+':'+name),'SOURCE_TRACKED '+name)
        return raw
    permitted=R4_CODE|CODE|DOCS|{ROOT}|{production.R4_EVIDENCE+'/'+n for n in production.R4_PINS}
    require(set(g('diff','--name-only',R4_RELEASE,auth['source_head']).splitlines())==permitted,'R4_DELTA')
    pins={}
    for name,pin in sorted(native['source'].items()):
        raw=read(name)
        if name not in R4_CODE:require(sha(raw)==pin,'R4_SOURCE '+name)
        pins[name]=sha(raw)
    inventory=sorted(n for n in g('ls-files',PREFIX).splitlines() if n.endswith('.py'))
    require(len(inventory)==41 and len(set(inventory))==41,'COMPILE_INVENTORY')
    for name in sorted(set(inventory)|R4_CODE|CODE):
        raw=read(name)
        if name.endswith('.py'):compile(raw,name,'exec')
        pins[name]=sha(raw)
    require(g('rev-parse',auth['source_head']+':'+OLD_LAUNCHER)=='e4283abb26919d636aff7156991674802afbfcc4','OLD_LAUNCHER')
    spec=PathFinder.find_spec('brax',sys.path)
    require(spec is not None and spec.origin is not None,'BRAX')
    b=Path(spec.origin).resolve().parent
    for name,pin in native['dependencies'].items():
        require(qualification.blob((b/name).read_bytes())==pin,'DEPENDENCY '+name)
    source,_=projection.generated_source((b/'training/agents/ppo/train.py').read_bytes())
    require(sha(source.encode())==native['generated_sha256'] and source.count(projection.HOLD)==1,'GENERATED')
    sched=adapters.project_step(read('m463_coverage_env.py'))
    require(sha(sched.encode())==native['scheduler_projection_sha256'],'SCHEDULER_PROJECTION')
    ns,worker=production.build(root)
    require(worker==native['adapters'] and ns['ptr_clear_lat_authorization'] is production.held
        and ns['ptr_clear_lat_prepare_environment'] is production.held
        and legacy.ssrpc_static_no_native(),'WORKER_HOLD')
    return dict(status='EDGE_SOURCE_PASS',r4_report_sha256=r4['report_sha256'],source=pins,compile_pass=len(inventory),
        dependency_blobs=native['dependencies'],generated_sha256=native['generated_sha256'],
        scheduler_projection_sha256=native['scheduler_projection_sha256'],training_authorized=False)


def run(root,args):
    from . import production,qualification
    ctx=require_context(root)
    require(ctx['args'] is args and ctx['run_attempted'] is False,'RUN_ONCE')
    ctx['run_attempted']=True
    source=qualify_source(root,ctx['authorization'])
    from m462_ppo_warmstart_run import GPUMonitor,sample_gpu
    def check_gpu(v):
        require(v['total_mib']==12288 and 0<=v['used_mib']<.95*12288,'GPU')
        return v
    before=check_gpu(sample_gpu())
    with GPUMonitor() as monitor:
        api,cfg,env=qualification.native_environment_bootstrap(root,args,ctx)
        jax=api['jax']
        # Same fixed model in both direct-step branches. Production DR unchanged.
        wrapped=api['wrapper'].wrap_for_brax_training(env,episode_length=cfg['episode_length'],
            action_repeat=cfg['action_repeat'],randomization_fn=None)
        require(wrapped.unwrapped is env and cfg['action_repeat']==1,'WRAPPER_ID')
        require(ctx['reset_attempted'] is False,'RESET_ONCE')
        ctx['reset_attempted']=True
        batched=jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(4203),1))
        require(batched.done.shape==(1,) and not any(k.startswith('cap1_') for k in batched.info),'RESET_SCHEMA')
        state=jax.tree_util.tree_map(lambda x:x[0],batched)
        ctx['scheduler_reset_state']=state
        result=production.qualify_native_scheduler(root,state)
        after=check_gpu(sample_gpu())
    gpu=monitor.snapshot()
    require(gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors']
        and gpu['peak_used_mib'] is not None and 0<=gpu['peak_used_mib']<.95*12288,'GPU_MONITOR')
    require(ctx['constructor_attempted'] and ctx['reset_attempted'] and ctx['scheduler_attempted']
        and result['native_steps']==24 and result['optimizer_updates']==0,'SCOPE')
    return dict(status='NATIVE_EDGE_FIXTURES_PASS',source=source,scheduler=result,
        constructor_calls=1,reset_lanes=1,native_steps=24,optimizer_updates=0,
        diagnostic_dr=False,wrapper_step_verified=False,production_native_scheduler_verified=False,
        production_peak_vram_verified=False,gpu=dict(before=before,after=after,sampled=gpu),
        training_authorized=False,promotion_authorized=False)


def main(argv=None):
    import argparse
    global _CONTEXT
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    for flag in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[3]
    require(_CONTEXT is None and Path.cwd().resolve()==root,'ENTRY')
    auth=validate_release(root,args.expected_head)
    from . import production,qualification_admission
    require(qualification_admission._CONTEXT is None,'OTHER_CONTEXT')
    production.read_r4_evidence(root)
    consumed_stop=read_consumed_stop(root)
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink()
        and not (root/production.OUT).exists() and not (root/production.OUT).is_symlink(),'OUTPUT_USED')
    require(shutil.disk_usage(out.parent).free>=2*1024**3+17*1024**2,'DISK')
    out.mkdir(exist_ok=False)
    pin=write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    _CONTEXT=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_NATIVE_EDGE',training_authorized=False,
        run_attempted=False,constructor_attempted=False,reset_attempted=False,scheduler_attempted=False,
        scheduler_reset_state=None,scheduler_scope=dict(reset_lanes=1,native_steps=24,optimizer_updates=0),
        environment=None,env_type=None,config=None)
    try:
        result=run(root,args)
        require(require_context(root) is _CONTEXT and result['status']=='NATIVE_EDGE_FIXTURES_PASS'
            and result['training_authorized'] is result['promotion_authorized'] is False,'RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin,consumed_stop=consumed_stop)
        digest=write_once(out/'report.json',result)
        print('CAP1_NATIVE_EDGE_PASS '+digest,flush=True)
    except BaseException as exc:
        write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,
            error=repr(exc)[:2048],training_authorized=False))
        raise
    finally:_CONTEXT=None
