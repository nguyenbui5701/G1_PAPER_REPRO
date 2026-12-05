"""NQ1 dedicated one-use zero-update native producer and independent reader.
No authority from historical markers. No native import on supervisor/reader.
"""
import argparse,copy,functools,hashlib,inspect,json,os,re,selectors,shutil,signal,subprocess,sys,time
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace
from . import acceptance as a, runtime as rt, nq1_core as n
from .reward_extension import coordination_audit

MARKER='H4IARL_EXT_NQ1_R2_GO'
LAUNCHER='m463_iarl_ext_nq1_launcher.sh'
ROOT=a.ROOT
BRANCH='experiment/iarl-v1-recovery'
LOSS_BLOB='93d0b1e39a610d55a5a8ed5d5027fc8684945417'
_CONTEXT=None

def canonical(x):
    return json.loads(a.canon(x))

def contract():
    return canonical(dict(rt.extension_contract(),sample_lanes=64,artifact_cap=n.ARTIFACT_CAP,
        log_cap=n.LOG_CAP,report_cap=n.REPORT_CAP,watchdog=n.WATCHDOG,reset_lanes_max=16384,
        gae_lambda=.95,normalize_advantage=True,evaluation=0,normalizer_updates=0))

def git(root,*args):
    return a.git(root,*args).decode().strip()

def authorize(root):
    root=Path(root).resolve()
    raw=(root/'G1_RESEARCH_RULES.md').read_bytes()
    markers=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prefix=(MARKER+': ').encode()
    n.require(len(markers)==1 and markers[0].startswith(prefix),'EXECUTION_HELD')
    auth=json.loads(markers[0][len(prefix):])
    keys={'id','source_head','contract_sha256','held_sha256','generated_sha256','launcher_sha256'}
    n.require(set(auth)==keys and auth['id']==rt.EXT_ID and re.fullmatch('[0-9a-f]{40}',auth['source_head'])
        and all(re.fullmatch('[0-9a-f]{64}',auth[k]) for k in keys-{'id','source_head'}),'AUTH_SCHEMA')
    n.require(git(root,'symbolic-ref','--short','HEAD')==BRANCH and git(root,'rev-parse','HEAD^')==auth['source_head']
        and git(root,'diff','--name-only','HEAD^','HEAD')=='G1_RESEARCH_RULES.md'
        and not git(root,'status','--porcelain','--untracked-files=no'),'AUTH_HEAD')
    old=a.git(root,'show',auth['source_head']+':G1_RESEARCH_RULES.md')
    n.require(raw==old+(b'' if old.endswith(b'\n') else b'\n')+markers[0]+b'\n','AUTH_APPEND')
    n.require(a.sha(a.canon(contract()).encode())==auth['contract_sha256']
        and n.sha(root/LAUNCHER)==auth['launcher_sha256'],'AUTH_PINS')
    return auth

def source_projection(root):
    import m463_instrument_brax as b
    from .binding import patch
    spec=PathFinder.find_spec('brax',sys.path)
    n.require(spec is not None and spec.origin is not None,'BRAX_SPEC')
    directory=Path(spec.origin).resolve().parent/'training/agents/ppo'
    raw=(directory/'train.py').read_bytes()
    n.require(a.sha(raw)==b.PINNED_SHA,'BRAX_TRAIN')
    loss=(directory/'losses.py').read_bytes()
    n.require(hashlib.sha1(b'blob '+str(len(loss)).encode()+b'\0'+loss).hexdigest()==LOSS_BLOB,'BRAX_LOSS')
    held,original=rt.extension_qualification_source(raw)
    n.require(original==b.PINNED_SHA,'ORIGINAL_PIN')
    ready=patch(held,(
        ("  raise RuntimeError('IARL_EXTENSION_GENERATED_EXECUTION_HOLD')\n",
         "  from research.active_recovery.nq1 import generated_guard\n  generated_guard(h4x_audit_fn,__file__,environment,m470_resume_state_path)\n"),
        ("  raise RuntimeError('IARL_EXTENSION_NQ1_TERMINAL_HOLD')\n",
         "  h4x_audit_fn('extension_nq1_finish',training_state=carry[0])\n  return None\n")))
    compile(ready,'<NQ1 guarded>','exec')
    return ready,dict(held_sha256=a.sha(held.encode()),generated_sha256=a.sha(ready.encode()),
        contract_sha256=a.sha(a.canon(contract()).encode()),launcher_sha256=n.sha(root/LAUNCHER))

CALLS=('h4c_dependency_pins','h4m12_tree_equal','h4x_file_pin','m470_fingerprint','ptr_clear_bootstrap','ptr_clear_lat_counters','ptr_clear_lat_verify_typed_payload','ptr_reset_model_check','ssrpc_static_no_native')
CONSTS=('H3_CAUSAL_RESTORE_SHA','H3_FP','H4M12_PARENT','H4R_REWARD_SHA','H4_ORBAX_SHA','SEED1_SHA')

def legacy_bindings(t):
    from m463_instrument_brax import h4c_git_blob
    for name in CALLS:n.require(callable(getattr(t,name,None)),'LEGACY_BINDING '+name)
    for name in CONSTS:n.require(hasattr(t,name),'LEGACY_BINDING '+name)
    n.require(h4c_git_blob(b'')=='e69de29bb2d1d6434b8b29ae775ad8c2e48c5391','GIT_BLOB_HELPER')

def verify_wrapper(wrapper):
    from m463_instrument_brax import h4c_git_blob
    n.require(h4c_git_blob(wrapper.read_bytes())=='2c09c8268a29d14c832dd07050575e4541ee98af','WRAPPER')

def bind_native_modules(pins):
    # Native imports only after check_source_and_config has applied nvcc_compat.
    from importlib import import_module
    n.require('m463_coverage_env' in pins,'MODULE_PIN m463_coverage_env')
    import_module('m463_coverage_env')
    for name,path in pins.items():
        mod=sys.modules.get(name)
        actual=getattr(mod,'__file__',None)
        n.require(actual is not None and Path(actual).resolve()==Path(path).resolve(),
                  'MODULE '+name+' expected='+str(path)+' actual='+str(actual))

def admission(root,auth):
    import m463_push_ppo_train as t
    n.require(t.ssrpc_static_no_native() and authorize(root)==auth,'STATIC_ENTRY')
    legacy_bindings(t)
    n.require(t.ssrpc_static_no_native(),'STATIC_BINDINGS_NATIVE_IMPORT')
    n.require(shutil.disk_usage(root/'m463_runs').free>=2*1024**3+n.ARTIFACT_CAP+n.LOG_CAP,'DISK')
    ready,pins=source_projection(root)
    n.require(t.ssrpc_static_no_native() and all(auth[k]==v for k,v in pins.items()),'GENERATED_PIN')
    parent=rt.extension_parent_evidence(root)
    return ready,parent

def claim(environment,config):
    ctx=_CONTEXT
    from .env import IARLExtensionHeldCoverageJoystick
    n.require(ctx is not None and type(environment) is IARLExtensionHeldCoverageJoystick
        and ctx['env'] is None and ctx['config'] is config and authorize(ROOT)==ctx['auth']
        and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl','CONSTRUCTOR')
    ctx['env']=environment

def initialize_environment(environment,config):
    import textwrap
    import m463_coverage_env as legacy
    defs=rt.constructor_definitions(rt.constructor_source(ROOT))
    for name,definition in defs.items():
        n.require(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'CONSTRUCTOR_SOURCE')
    init=rt.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)
    init(environment,arm='ctrl',config=config)
    m=environment.mj_model
    n.require(m.nbody==31,'BODY_COUNT')
    roots=[]
    for side in ('left','right'):
        ids=[i for i in range(1,m.nbody) if m.body(i).name==side+'_hip_pitch_link']
        n.require(len(ids)==1,'HIP_ROOT '+side);roots.append(ids[0])
    groups=[]
    for i in range(1,m.nbody):
        p=i;group=2
        while p:
            if p in roots:group=roots.index(p);break
            p=int(m.body_parentid[p])
        groups.append(group)
    n.require(set(groups)=={0,1,2},'BODY_PARTITION')
    environment._nq1_groups=tuple(groups)

def generated_guard(audit,generated_file,environment,resume):
    ctx=_CONTEXT
    n.require(ctx is not None and ctx['env'] is environment and ctx['audit'] is audit
        and authorize(ROOT)==ctx['auth'] and Path(generated_file).resolve()==ctx['out']/'generated.py'
        and n.sha(generated_file)==ctx['auth']['generated_sha256']
        and Path(resume).resolve()==ROOT/rt.extension_contract()['parent']
        and n.sha(resume)==rt.c.PARENT_SHA,'GENERATED_GUARD')
    n.write_json(ctx['out']/'dispatch.started.json',dict(pid=os.getpid(),authorization=ctx['auth']))

def project_state(state,jax,np,reset=False):
    from .train import extension_project_state
    info=dict(state.info)
    n.require({k for k in info if k.startswith('nq1_')}==set(n.PHYS),'STATE_KEYS')
    for k,v in n.physical_schema(np).items():
        q=info.pop(k)
        n.require(q.shape==(1,8192)+v.shape and np.dtype(q.dtype)==v.dtype,'STATE_SCHEMA '+k)
        if reset:n.require(np.all(np.asarray(jax.device_get(q))==v),'STATE_RESET '+k)
    return extension_project_state(state.replace(info=info),jax,np,reset=reset)

def gpu_check(monitor):
    from m462_ppo_warmstart_run import sample_gpu
    g=sample_gpu();s=monitor.snapshot()
    n.require(g['total_mib']==12288 and 0<=g['used_mib']<.95*12288 and not s['sampler_errors']
        and (s['peak_used_mib'] is None or s['peak_used_mib']<.95*12288),'GPU')
    n.require(shutil.disk_usage(ROOT/'m463_runs').free>=2*1024**3,'DISK_RUNTIME')
    return s

def checked_ledger(row):
    from . import ledger
    z=row['ledger'];v=lambda k:z['iarlex_'+k]
    n.require({k for k in z if k.startswith('iarl_')}==ledger.names() and
        {k for k in z if k.startswith('iarlex_')}==ledger.extension_names(),'LEDGER_SCHEMA')
    n.require(all(type(x) in (int,float) and __import__('math').isfinite(x) for x in z.values()),'LEDGER_FINITE')
    for k,x in z.items():
        if k.startswith('iarlex_') and not k.endswith('_sum'):
            n.require(0<=x<=n.ROWS and x==int(x),'LEDGER_COUNT '+k)
    n.require(z['iarl_committed']==1 and z['iarl_rejected']==z['iarl_bad']==z['iarl_forbidden']==0,'LEDGER_V1')
    n.require(v('safe')+v('unsafe')==v('eligible')<=z['iarl_eligible']
        and max(v('rap_rows'),v('rec_rows'),v('desired_rows'))<=v('safe')
        and v('actual_rows')+v('zero_actual')==v('desired_rows'),'LEDGER_COUNTS')
    for m in range(6):
        for k in (1,2):
            n.require(v(f'actual_{m}_{k}')<=v(f'safe_{m}_{k}')<=v(f'eligible_{m}_{k}'),'LEDGER_CELL')
    for name,count in (('eligible','eligible'),('safe','safe'),('actual','actual_rows')):
        n.require(sum(v(f'{name}_{m}_{k}') for m in range(6) for k in (1,2))==v(count),'LEDGER_PARTITION')
    near=lambda a,b,s:abs(a-b)<=5e-6*(1+s)
    r,b,d,w,x,e=(v(k+'_sum') for k in ('rap','rec','desired','withheld','actual','rounding'))
    n.require(min(r,b,d,x)>=0 and near(r+b,d+w,r+b) and near(x,d+e,abs(x)+abs(d))
        and near(v('final_sum'),z['iarl_final_sum']+x,z['iarl_final_abs_sum']+abs(x)),'LEDGER_CONSERVATION')

def producer(args,auth,out):
    global _CONTEXT
    import m463_push_ppo_train as t
    n.require(os.environ.get(rt.EXT_ROLE)=='producer' and t.ssrpc_static_no_native(),'PRODUCER_ROLE')
    att=n.read_json(out/'attempt.json')
    n.require(att==dict(authorization=auth,supervisor_pid=os.getppid()) and out==ROOT/rt.EXT_OUT,'RESERVATION')
    ready,parent=admission(ROOT,auth)
    n.write_json(out/'worker.started.json',dict(authorization=auth,pid=os.getpid()))
    for path,digest in ((args.checkpoint,t.SEED1_SHA),(args.restore_report,t.H3_CAUSAL_RESTORE_SHA),(args.reward_report,t.H4R_REWARD_SHA)):
        t.h4x_file_pin(path,digest)
    args.h4_exploratory_reward_report=args.reward_report
    pins=t.ptr_clear_bootstrap(args)
    old=json.loads((ROOT/t.H4M12_PARENT/'report.json').read_bytes())
    for name,digest in old['h4_common_contract']['source_digests'].items():
        if name not in ('m463_coverage_env.py','m463_instrument_brax.py','m463_push_ppo_train.py'):t.h4x_file_pin(ROOT/name,digest)
    from m462_ppo_warmstart_run import read_restore_gate,check_source_and_config,GPUMonitor
    gate,_=read_restore_gate(args.restore_report,args.checkpoint)
    n.require(gate['orbax_dir_sha256']==t.H4_ORBAX_SHA,'RESTORE_GATE')
    api=check_source_and_config('A');jax,np=api['jax'],api['numpy']
    import optax
    from flax import serialization
    from brax.envs.wrappers import training as brax_wrapper
    n.require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1,'CUDA')
    deps=t.h4c_dependency_pins(api)
    n.require(deps==old['h4x_brax_dependencies']==parent['dependencies'],'DEPENDENCIES')
    wrapper=Path(inspect.getfile(brax_wrapper)).resolve()
    verify_wrapper(wrapper)
    bind_native_modules(pins)
    train_cfg=copy.deepcopy(api['source_cfg']);n.require(bool(train_cfg.push_config.enable),'SOURCE_PUSH')
    train_cfg.push_config.enable=False
    n.require(train_cfg.to_dict()['reward_config']==old['train_reward_config']==parent['reward']==json.loads(args.reward_report.read_bytes())['train_reward_config'],'REWARD')
    scaled=api['scaled'];scaled.num_timesteps=9961472;scaled.num_evals=3
    cfg=scaled.to_dict();n.require(canonical(cfg)==dict(parent['config'],num_timesteps=9961472,num_evals=3) and t.m470_fingerprint(cfg)==t.H3_FP,'CONFIG')
    net=cfg.pop('network_factory')
    cfg.update(seed=1,randomization_fn=api['randomizer'],restore_checkpoint_path=None,
               m470_resume_state_path=str(ROOT/rt.extension_contract()['parent']),m470_resume_expected_steps=25690112)
    n.require(_CONTEXT is None,'CONTEXT')
    _CONTEXT=dict(auth=auth,out=out,env=None,config=train_cfg,audit=None)
    from .env import IARLExtensionHeldCoverageJoystick
    env=IARLExtensionHeldCoverageJoystick(config=train_cfg)
    n.require(_CONTEXT['env'] is env and env.action_size==29 and float(env.dt)==.02,'ENV')
    gen=out/'generated.py'
    with gen.open('xb') as f:f.write(ready.encode());f.flush();os.fsync(f.fileno())
    import importlib.util
    spec=importlib.util.spec_from_file_location('m463_iarl_ext_nq1_generated',gen);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monitor=GPUMonitor();events=[];records=[];restored=None;finished=False;model_ref=axes_ref=last_reset=None
    local=eval_key=keys=None
    def arr(x):return np.asarray(jax.device_get(x))
    def same(x,y):
        x,y=arr(x),arr(y);n.require(x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),'RNG')
    def frozen(ts):
        t.h4m12_tree_equal(jax,np,jax.tree_util.tree_map(lambda x:x[0],ts),restored,'NQ1_FROZEN')
        t.ptr_clear_lat_counters(ts,jax,np,optax,0,replicated=True)
    def audit(event,**v):
        nonlocal restored,finished,model_ref,axes_ref,last_reset,local,eval_key,keys
        gpu_check(monitor);n.require(authorize(ROOT)==auth,'AUTH_CHANGED')
        if len(events)<len(n.PREFIX):
            n.require(event==n.PREFIX[len(events)],'AUDIT_ORDER')
            if event=='template_reset_before':
                _,local=jax.random.split(jax.random.PRNGKey(1));local=jax.random.fold_in(local,0)
                local,k,eval_key=jax.random.split(local,3);keys=jax.random.split(k,8192).reshape(1,8192,2)
                model_ref,axes_ref=v['model'],v['axes'];t.ptr_reset_model_check(jax,np,model_ref,axes_ref)
            if event.endswith('reset_before'):
                same(v['local_key'],local);same(v['eval_key'],eval_key);same(v['keys'],keys)
                n.require(v['model'] is model_ref and v['axes'] is axes_ref,'DR_IDENTITY')
            elif event.endswith('reset_after'):
                n.require(bool(arr(v['finite'])),'RESET_FINITE');last_reset=v['env_state'];project_state(last_reset,jax,np,True)
            elif event=='restore_payload':
                payload=v['payload'];t.ptr_clear_lat_verify_typed_payload(jax,np,optax,serialization,v['template'],payload,ROOT)
                restored=payload['training_state'];local,keys,eval_key=(payload[k] for k in ('local_key','key_envs','eval_key'))
            elif event=='initial':
                n.require(restored is not None and v['env_state'] is last_reset and bool(arr(v['finite'])),'INITIAL');frozen(v['training_state'])
            elif event=='epoch':
                epoch,local=jax.random.split(local);same(v['keys'],jax.random.split(epoch,1));same(v['local_key'],local)
                n.require(v['env_state'] is last_reset,'EPOCH_ENV');frozen(v['training_state'])
            events.append(event)
        elif event=='extension_nq1_unroll':
            i=len(records)+1;n.require(not finished and i<=n.UNROLLS and v['index']==i and v['collected']==i*n.ROWS
                and v['optimizer_updates']==v['normalizer_updates']==0,'UNROLL_BUDGET')
            frozen(v['training_state']);n.check_evidence(np,v['evidence'])
            row=n.save_unroll(np,out,i,v['evidence']);checked_ledger(row)
            n.write_json(out/f'unroll_{i:02d}.json',row);records.append(row);events.append(event)
            print('NQ1_UNROLL',i,'ROWS',i*n.ROWS,flush=True)
        elif event=='extension_nq1_finish':
            n.require(not finished and len(records)==n.UNROLLS,'FINISH_BUDGET')
            frozen(v['training_state']);finished=True;events.append(event)
        else:raise RuntimeError('NQ1_UNKNOWN_EVENT '+event)
    _CONTEXT['audit']=audit
    def forbidden(*args,**kwargs):raise RuntimeError('NQ1_FORBIDDEN_CALLBACK')
    with monitor:
        gpu_check(monitor)
        result=mod.train(environment=env,eval_env=None,wrap_env_fn=api['wrapper'].wrap_for_brax_training,
            network_factory=functools.partial(api['networks'].make_ppo_networks,**net),
            progress_fn=forbidden,policy_params_fn=forbidden,m470_state_checkpoint_fn=forbidden,
            h4x_audit_fn=audit,h4_chunk_fn=forbidden,r12_abort_fn=forbidden,**cfg)
        n.require(result is None and finished,'FINISH_RETURN');gpu_check(monitor)
    gpu=monitor.snapshot();n.require(gpu['samples']>0 and gpu['total_mib']==12288 and 0<gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors'],'FINAL_GPU')
    n.require(rt.extension_parent_evidence(ROOT)==parent and t.ptr_clear_bootstrap(args)==pins and t.h4c_dependency_pins(api)==deps and authorize(ROOT)==auth,'IMMUTABILITY')
    summary=n.replay_unrolls(np,out,records,coordination=coordination_audit)
    receipts=[n.sha(out/f'unroll_{i:02d}.json') for i in range(1,n.UNROLLS+1)]
    n.write_json(out/'report.json',dict(status='TECHNICAL_PASS',authorization=auth,contract=contract(),
        events=events,unroll_receipts=receipts,parent_sha256=rt.c.PARENT_SHA,typed_restore_verified=True,frozen_training_state=True,
        optimizer_updates=0,normalizer_updates=0,summary=summary,gpu=gpu,promotion_authorized=False))

def reader(auth,out):
    import numpy as np
    import m463_push_ppo_train as t
    n.require(os.environ.get(rt.EXT_ROLE)=='reader' and t.ssrpc_static_no_native(),'READER_ROLE')
    n.require(authorize(ROOT)==auth,'READER_AUTH')
    n.require(n.sha(out/'generated.py')==auth['generated_sha256'],'READER_SOURCE')
    rt.extension_parent_evidence(ROOT)
    att=n.read_json(out/'attempt.json');worker=n.read_json(out/'worker.started.json');dispatch=n.read_json(out/'dispatch.started.json')
    n.require(att['authorization']==auth and worker['authorization']==auth and dispatch==worker and worker['pid']!=att['supervisor_pid'],'READER_RECEIPTS')
    records=[n.read_json(out/f'unroll_{i:02d}.json') for i in range(1,n.UNROLLS+1)]
    for r in records:checked_ledger(r)
    r=n.read_json(out/'report.json');summary=n.replay_unrolls(np,out,records,coordination=coordination_audit)
    gpu=r['gpu']
    n.require(r['unroll_receipts']==[n.sha(out/f'unroll_{i:02d}.json') for i in range(1,n.UNROLLS+1)],'READER_UNROLL_RECEIPTS')
    n.require(r['status']=='TECHNICAL_PASS' and r['authorization']==auth and r['contract']==contract()
        and r['events']==list(n.PREFIX)+['extension_nq1_unroll']*n.UNROLLS+['extension_nq1_finish']
        and r['parent_sha256']==rt.c.PARENT_SHA and r['typed_restore_verified'] is True and r['frozen_training_state'] is True
        and r['optimizer_updates']==r['normalizer_updates']==0 and r['summary']==summary and r['promotion_authorized'] is False
        and gpu['samples']>0 and gpu['total_mib']==12288 and 0<gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors'],'READER_REPORT')
    names={'attempt.json','worker.started.json','dispatch.started.json','generated.py','report.json','worker.log'}
    names.update(f'unroll_{i:02d}.{ext}' for i in range(1,n.UNROLLS+1) for ext in ('npz','json'))
    n.require({p.name for p in out.iterdir()}==names and all(p.is_file() and not p.is_symlink() for p in out.iterdir()),'READER_INVENTORY')
    n.write_json(out/'reader.json',dict(status='READER_PASS',report_sha256=n.sha(out/'report.json'),summary=summary,promotion_authorized=False))
    print('NQ1_INDEPENDENT_READER_PASS',flush=True)

def supervisor(args,auth):
    rt.role_conflicts();n.require(rt.EXT_ROLE not in os.environ,'ROLE_CONFLICT')
    admission(ROOT,auth);out=ROOT/rt.EXT_OUT
    n.require(out.parent.is_dir() and not out.parent.is_symlink(),'OUTPUT_PARENT')
    out.mkdir(exist_ok=False)
    n.write_json(out/'attempt.json',dict(authorization=auth,supervisor_pid=os.getpid()))
    deadline=time.monotonic()+n.WATCHDOG;child=None;rcs={};total=0;role=None
    try:
        with (out/'worker.log').open('xb') as log:
            for role in ('producer','reader'):
                env=dict(os.environ);env[rt.EXT_ROLE]=role
                cmd=[sys.executable,'-B','-u','-m','research.active_recovery.nq1',role,'--checkpoint',str(args.checkpoint),
                     '--restore-report',str(args.restore_report),'--reward-report',str(args.reward_report)]
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
                with selectors.DefaultSelector() as sel:
                    sel.register(child.stdout,selectors.EVENT_READ)
                    while True:
                        n.require(time.monotonic()<deadline,'WATCHDOG')
                        if not sel.select(timeout=1):continue
                        data=os.read(child.stdout.fileno(),65536)
                        if not data:break
                        total+=len(data);n.require(total<=n.LOG_CAP,'LOG_CAP')
                        log.write(data);log.flush();sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
                rcs[role]=child.wait(timeout=max(.001,deadline-time.monotonic()));child.stdout.close();child=None
                n.require(rcs[role]==0,'CHILD_RC '+role)
            log.flush();os.fsync(log.fileno())
        reader_receipt=n.read_json(out/'reader.json')
        n.require(reader_receipt['status']=='READER_PASS' and reader_receipt['report_sha256']==n.sha(out/'report.json'),'READER_RECEIPT')
        n.write_json(out/'supervisor.terminal.json',dict(status='COMPLETE',authorization=auth,returncodes=rcs,
            report_sha256=n.sha(out/'report.json'),reader_sha256=n.sha(out/'reader.json'),log_sha256=n.sha(out/'worker.log'),promotion_authorized=False))
        print('NQ1_SUPERVISOR_COMPLETE',flush=True)
    except BaseException as exc:
        if child is not None:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            rcs[role]=child.wait();child.stdout.close()
        n.write_json(out/'supervisor.failed.json',dict(status='STOP',authorization=auth,returncodes=rcs,error=repr(exc)[:2048],promotion_authorized=False))
        raise

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('role',choices=('describe','supervisor','producer','reader'))
    for key in ('checkpoint','restore-report','reward-report'):p.add_argument('--'+key,type=Path)
    args=p.parse_args(argv)
    if args.role=='describe':
        import m463_push_ppo_train as t
        n.require(t.ssrpc_static_no_native(),'DESCRIBE_NATIVE_IMPORT')
        legacy_bindings(t)
        n.require(git(ROOT,'symbolic-ref','--short','HEAD')==BRANCH
            and not git(ROOT,'status','--porcelain','--untracked-files=no'),'DESCRIBE_HEAD')
        for path in (ROOT/'research/active_recovery').glob('*.py'):
            compile(path.read_bytes(),str(path),'exec')
        _,pins=source_projection(ROOT)
        n.require(t.ssrpc_static_no_native(),'DESCRIBE_NATIVE_IMPORT_END')
        print(a.canon(dict(pins,source_head=git(ROOT,'rev-parse','HEAD'),id=rt.EXT_ID)),flush=True)
        return
    auth=authorize(ROOT)
    n.require(all(getattr(args,k) is not None for k in ('checkpoint','restore_report','reward_report')),'INPUT_ARGS')
    out=ROOT/rt.EXT_OUT
    if args.role=='supervisor':return supervisor(args,auth)
    if args.role=='producer':return producer(args,auth,out)
    return reader(auth,out)

if __name__=='__main__':
    # -m must not create a second module/context when env or generated source
    # imports the canonical name. Refuse preloaded conflicting modules.
    n.require('research.active_recovery.nq1' not in sys.modules,'MODULE_IDENTITY')
    sys.modules['research.active_recovery.nq1']=sys.modules[__name__]
    main()
