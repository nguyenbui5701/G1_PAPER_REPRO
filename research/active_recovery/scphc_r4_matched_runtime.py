"""MTR one-use frozen-policy route. No authority without exact new root marker."""
import inspect,json,os,re,shutil,sys,time
from pathlib import Path
from . import scphc_r4_matched as m, scphc_r4b5_runtime as old, scphc_r4b5_native as old_native
from . import acceptance as a, hard30 as h, scphc_r4b5_journal as j

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('m463_runs/m470_h4_iarl_v1_scphc_r4_mtr')
MARKER='H4IARL_V1_SCPHC_R4_MTR_GO'
ROLE='IARL_SCPHC_R4_MTR_ROLE'
LAUNCHER='m463_iarl_v1_scphc_r4_mtr_launcher.sh'
RULE='G1_RESEARCH_RULES.md'
BRANCH='experiment/iarl-v1-recovery'
OLD_HEAD='ac0a98052dd74e79f9b11f988ef0ac10f245098b'
OLD_MARKER=b'H4IARL_V1_SCPHC_R4B5_R2_GO: '
MODULES=old.B5_MODULES+('scphc_r4_matched.py','test_scphc_r4_matched.py','scphc_r4_matched_runtime.py')
req=m.req


def old_root(root):
    raw=a.git(root,'show',OLD_HEAD+':'+RULE)
    lines=old.markers(raw);req(len(lines)==1 and lines[0].startswith(OLD_MARKER),'OLD_MARKER')
    return raw,lines[0],json.loads(lines[0][len(OLD_MARKER):])['excluded_seeds']


def marker_payload(root,source_head,excluded):
    _,_,history=old_root(root);contract=m.bind_registry(excluded,history)
    req(type(excluded) is list and excluded==sorted(set(excluded)),'REGISTRY_ORDER')
    return dict(id='H4-IARL-V1-SCPHC-R4-MTR',output=str(OUT),source_head=source_head,
        source_tree=old.git(root,'rev-parse',source_head+'^{tree}'),contract_sha256=old.sha_json(contract),
        launcher_sha256=j.digest(a.git(root,'show',source_head+':'+LAUNCHER)),excluded_seeds=excluded,
        registry_authority='OWNER_APPROVED_CURRENT_EXCLUSION_AND_TRAIN_RESEARCH_ONLY',
        policy_sha256=h.PINS[h.POLICY],fullstate_sha256=h.PINS[h.FULL])


def authorize(root):
    raw=(root/RULE).read_bytes();lines=old.markers(raw);prefix=(MARKER+': ').encode()
    req(len(lines)==1 and lines[0].startswith(prefix),'HELD')
    auth=json.loads(lines[0][len(prefix):]);head=old.git(root,'rev-parse','HEAD^^')
    req(old.git(root,'symbolic-ref','--short','HEAD')==BRANCH and not old.git(root,'status','--porcelain','--untracked-files=no'),'BRANCH')
    req(old.git(root,'diff','--name-only','HEAD^','HEAD')==RULE and old.git(root,'diff','--name-only','HEAD^^','HEAD^')==RULE,'ROOT_ONLY')
    prior,line,_=old_root(root);req(a.git(root,'show',head+':'+RULE)==prior and prior.count(line+b'\n')==1,'OLD_ROOT')
    closed=prior.replace(line+b'\n',b'',1);req(a.git(root,'show','HEAD^:'+RULE)==closed,'CLOSURE')
    expected=marker_payload(root,head,auth['excluded_seeds'])
    req(auth==expected and raw==closed+prefix+a.canon(expected).encode()+b'\n','AUTH')
    return auth


def replace(source,edits):
    for x,y in edits:
        req(source.count(x)==1,'PROJECTION_ANCHOR');source=source.replace(x,y,1)
    return source


def target_source(source):
    return replace(source,(("from . import scphc_runtime as old, scphc_r4b5_native as native, runtime as legacy_runtime",
                            "from . import scphc_runtime as old, scphc_r4_matched as native, runtime as legacy_runtime"),
                           ("b5_seeds=b5.SEEDS", "b5_seeds=m.CAL+m.VAL")))


def worker_source(source):
    anchor="        reset=jax.jit(wrap.reset);step=jax.jit(lambda s:native.tick(jp,jax,env,wrap,policy,s))\n"
    req(source.count(anchor)==1,'WORKER_TAIL_ANCHOR')
    prefix=source.split(anchor)[0]
    start="        if R2:\n            historical=read_json(out/'historical_replay.json')\n"
    end="        decoded=j.decode_model(model)\n"
    req(prefix.count(start)==prefix.count(end)==1,'WORKER_HISTORY_ANCHOR')
    prefix=prefix.split(start)[0]+end+prefix.split(end)[1]
    prefix=replace(prefix,(("from . import scphc_r4b5_native as native, hard30_extended as ext", "from . import scphc_r4_matched as native, hard30_extended as ext"),
                           ("env,code=native.construct(root,cfg,claim)", "env,code=construct(root,cfg,claim)")))
    return prefix+'''        capture(root,auth,out,inp,env,code,wrap,policy,params,fp,model,mr,plant,pr,decoded,partitionable,monitor,jax,jp,np,mujoco,e)
'''


def private_namespace():
    """Clone host bootstrap/target helpers in a private namespace, no B5 state mutation."""
    ns=dict(vars(old),ROOT=ROOT,OUT=OUT,LAUNCHER=LAUNCHER,ROLE=ROLE,MARKER=MARKER,
            B5_MODULES=MODULES,m=m,req=req,authorize=authorize,child_gate=child_gate,_CTX=None)
    for f in (old.bootstrap_gate,old.run_child):exec(compile(inspect.getsource(f),'<MTR host helper>','exec'),ns)
    exec(compile(target_source(inspect.getsource(old.target_inputs)),'<MTR target inputs>','exec'),ns)
    def constructor_gate(root,config,claim):
        ctx=ns['_CTX'];req(ctx is not None and ctx['root']==root and ctx['config'] is config and ctx['claim'] is claim and ctx['env'] is None,'CONSTRUCTOR_HELD')
        out=child_gate(root,ctx['auth'],'worker')
        req(old.read_json(out/'dispatch.started.json')==dict(authorization=ctx['auth'],pid=os.getpid()),'DISPATCH')
    def construct(root,config,claim):
        constructor_gate(root,config,claim)
        from mujoco_playground._src.locomotion.g1 import joystick
        code=m.project_sources(root,Path(inspect.getfile(joystick)).read_text())
        inner=dict(vars(old_native),mtr_constructor_gate=constructor_gate,mtr_project_sources=m.project_sources,mtr_suppress_plan=m.suppress_plan)
        exec(compile(code['mtr_constructor'],'<MTR native constructor>','exec'),inner)
        return inner['mtr_construct'](root,config,claim)
    ns.update(constructor_gate=constructor_gate,construct=construct,capture=capture)
    exec(compile(worker_source(inspect.getsource(old.worker)),'<MTR worker>','exec'),ns)
    return ns


def child_gate(root,auth,role):
    req(os.environ.get(ROLE)==role and authorize(root)==auth,'ROLE')
    out=root/OUT
    req(out.is_dir() and not out.is_symlink() and old.read_json(out/'attempt.json')==dict(authorization=auth,parent_pid=os.getppid()),'ATTEMPT')
    return out


def capture(root,auth,out,inp,env,code,wrap,policy,params,fp,model,mr,plant,pr,decoded,partitionable,monitor,jax,jp,np,mujoco,e):
    from . import hard30_extended as ext
    default_pose=np.asarray(plant['default_pose'],np.float32)
    req(m.bits(default_pose,np.asarray(env._default_pose)),'DEFAULT_POSE')
    inner=dict(vars(old_native));exec(compile(code['mtr_tick'],'<MTR native tick>','exec'),inner)
    reset=jax.jit(wrap.reset);step=jax.jit(lambda s:inner['mtr_tick'](jp,jax,env,wrap,policy,s))
    contract=m.bind_registry(auth['excluded_seeds'],old_root(root)[2]);receipts=[];total=0
    for index,key in enumerate(contract['keys']):
        req(authorize(root)==auth,'LIVE_AUTH')
        old.record(out,'attempt_%03d.json'%index,dict(key=list(key),cap=m.CAP),65536)
        s=m.prepare_reset(jp,reset(jax.random.PRNGKey(key[1])),key)
        req(s.obs['state'].shape==(103,) and s.obs['privileged_state'].shape==(216,) and not bool(jax.device_get(s.done)),'RESET')
        base=np.zeros(m.CAP,j.ROW);extra=np.zeros(m.CAP,m.EXTRA);phase=None
        for age in range(m.CAP):
            req(total<contract['schedule_cap'] and total<contract['physical_cap'],'TRANSITION_CAP')
            total+=1;s,raw,meta=step(s);raw,meta=jax.device_get((raw,meta))
            req(not bool(meta['bad']),'NATIVE_GUARD');base[age],extra[age]=m.pack_witness(raw,j.ROW)
            if age==0:phase=np.asarray(meta['phase_rng']).tolist()
            if age%100==0:e.h3_gpu_check(monitor)
            if int(meta['outcome'])!=ext.LIVE or not bool(base[age]['flags'][0]) or not bool(base[age]['flags'][1]):break
        receipts.append(m.commit_branch(out,index,key,base[:age+1],extra[:age+1],decoded,default_pose,mr['sha256'],phase,partitionable,int(meta['outcome'])))
        print('MTR_GROUP',index+1,age+1,total,flush=True)
    gpu=e.h3_gpu_check(monitor);fp_after=old.fingerprint(jax,np,params)
    req(fp_after==fp and old.model_record(env,np,mujoco)==model and e.h4m3_manifest(env,np)==plant and 'brax.training.agents.ppo.train' not in sys.modules,'FROZEN')
    h.parent_evidence(root)
    old.record(out,'manifest.json',dict(authorization=auth,model=mr,plant=pr,groups=receipts,rows=total,gpu=gpu,
        policy_before=fp,policy_after=fp_after,projection_sha256=inp['projection_sha256'],b5_sources=inp['b5_sources'],
        worker_pid=os.getpid(),threefry_partitionable=partitionable,fit=0,ppo_sgd=0,normalizer_updates=0,
        deterministic_actor=True,domain_randomization=False))


def reader(root,auth):
    import numpy as np
    import m463_gate3_cp_eval as e
    out=child_gate(root,auth,'reader');inp=private_namespace()['target_inputs'](root,auth);v=old.read_json(out/'manifest.json')
    req(v['authorization']==auth and v['projection_sha256']==inp['projection_sha256'] and v['b5_sources']==inp['b5_sources'] and
        type(v['worker_pid']) is int and v['worker_pid']>0 and old.read_json(out/'dispatch.started.json')==dict(authorization=auth,pid=v['worker_pid']) and
        re.fullmatch('[0-9a-f]{64}',v['policy_before']) is not None and v['policy_before']==v['policy_after'] and
        v['fit']==v['ppo_sgd']==v['normalizer_updates']==0 and v['deterministic_actor'] is True and v['domain_randomization'] is False,'MANIFEST')
    gpu=v['gpu'];req(gpu['total_mib']==12288 and 'RTX 3060' in gpu['gpu_name'] and 0<gpu['peak_used_mib']<.95*12288 and gpu['samples']>0 and not gpu['sampler_errors'],'GPU')
    mm=j.read_sidecar(out,v['model'],'model.json',65536);model=j.decode_model(mm)
    plant=j.read_sidecar(out,v['plant'],'plant.json',262144);old.bind_plant(model,mm,plant);j.validate_effort_model(model)
    p=m.bind_registry(auth['excluded_seeds'],old_root(root)[2]);req(type(v['threefry_partitionable']) is bool and len(v['groups'])==288,'GROUPS')
    expected={'attempt.json','dispatch.started.json','model.json','plant.json','manifest.json','focused.log','worker.log','reader.log'}
    for i,key in enumerate(p['keys']):
        req(old.read_json(out/('attempt_%03d.json'%i),65536)==dict(key=list(key),cap=m.CAP),'GROUP_ATTEMPT')
        expected.update(('attempt_%03d.json'%i,'group_%03d.bin'%i,'extra_%03d.bin'%i,'group_%03d.receipt.json'%i))
    req({x.name for x in out.iterdir()}==expected and all(x.is_file() and not x.is_symlink() for x in out.iterdir()) and sum(x.stat().st_size for x in out.iterdir())<=j.ARCHIVE_CAP,'ARCHIVE')
    decision=m.read_committed(out,p['keys'],v['groups'],model,np.asarray(plant['default_pose'],np.float32),v['model']['sha256'],v['threefry_partitionable'],complete=True)
    req(decision['rows']==v['rows'],'TOTAL');decision.update(manifest_sha256=e.sha256(out/'manifest.json'),native_provenance_verified=False)
    old.record(out,'decision.json',decision);e.h4m3_no_runtime_imports()


def partial_reader(out,auth):
    p=m.bind_registry(auth['excluded_seeds'],old_root(ROOT)[2]);paths=sorted(out.glob('group_*.receipt.json'));total=0
    deadline=time.monotonic()+300
    for i,path in enumerate(paths):
        req(time.monotonic()<deadline and i<288 and path.name=='group_%03d.receipt.json'%i,'PARTIAL_PREFIX')
        key=p['keys'][i];g=old.read_json(path,65536)
        req(g['key']==list(key) and old.read_json(out/('attempt_%03d.json'%i),65536)==dict(key=list(key),cap=m.CAP),'PARTIAL_KEY')
        base=j.read_group(out,g['row'],i,m.CAP);extra=m.read_extra(out,i,g['extra']);req(len(base)==len(extra),'PARTIAL_ROWS');total+=len(base)
    req(total<=p['schedule_cap'],'PARTIAL_CAP')
    return dict(status='STOP_TRANSPORT_PREFIX_ONLY',groups=len(paths),rows=total,recovery_verified=False)


def supervisor(root,auth):
    req(os.environ.get('IARL_SCPHC_R4_MTR_LAUNCHER_PID')==str(os.getppid()) and ROLE not in os.environ,'OUTER_LAUNCHER')
    for suffix in ('_outer.log','_outer.receipt.json'):
        q=Path(str(root/OUT)+suffix);req(q.is_file() and not q.is_symlink(),'OUTER_RESERVATION')
    out=root/OUT;req(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'RESERVE')
    req(shutil.disk_usage(out.parent).free>=j.DISK_RESERVE+j.ARCHIVE_CAP+64*1024**2,'STORAGE')
    out.mkdir(mode=0o700);old.record(out,'attempt.json',dict(authorization=auth,parent_pid=os.getpid()))
    try:
        ns=private_namespace();ns['target_inputs'](root,auth);run=ns['run_child']
        run(out,'focused.log',['-m','unittest','research.active_recovery.test_scphc_r4_matched'],300,'focused')
        run(out,'worker.log',['-m','research.active_recovery.scphc_r4_matched_runtime','worker'],14400,'worker')
        run(out,'reader.log',['-m','research.active_recovery.scphc_r4_matched_runtime','reader'],3600,'reader')
        decision=old.read_json(out/'decision.json');req(decision['status']=='REPLAY_COMPLETE_HELD','DECISION')
        req(sum(q.stat().st_size for q in out.iterdir())+65536<=j.ARCHIVE_CAP,'FINAL_ARCHIVE')
        old.record(out,'supervisor.terminal.json',dict(status='COMPLETE_PENDING_SA_REVIEW',decision_sha256=j.digest((out/'decision.json').read_bytes()),promotion_authorized=False))
    except BaseException as exc:
        try:partial=partial_reader(out,auth)
        except Exception as read_exc:partial=dict(status='STOP_PREFIX_UNVERIFIED',error=repr(read_exc)[:2048])
        old.record(out,'supervisor.failed.json',dict(status='STOP',error=repr(exc)[:4096],partial=partial,promotion_authorized=False));raise


def main(argv):
    req(len(argv)==1 and argv[0] in ('supervisor','worker','reader'),'CLI');auth=authorize(ROOT)
    if argv[0]=='worker':private_namespace()['worker'](ROOT,auth)
    elif argv[0]=='reader':reader(ROOT,auth)
    else:supervisor(ROOT,auth)


if __name__=='__main__':
    from . import scphc_r4_matched_runtime as canonical
    canonical.main(sys.argv[1:])
