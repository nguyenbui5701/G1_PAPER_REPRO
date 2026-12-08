"""R4-B6 isolated ancestral OFF qualification; exact new marker required."""
import inspect,json,os,re,shutil,sys,time
from pathlib import Path
from . import scphc_r4b6_ancestry as anc, scphc_r4_matched as m
from . import scphc_r4_matched_runtime as mt, scphc_r4b5_runtime as old
from . import scphc_r4b5_native as native, scphc_r4b5_journal as j
from . import acceptance as a, hard30 as h, hard30_extended as ext

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('m463_runs/m470_h4_iarl_v1_scphc_r4b6')
MARKER='H4IARL_V1_SCPHC_R4B6_GO'
ROLE='IARL_SCPHC_R4B6_ROLE'
LAUNCHER='m463_iarl_v1_scphc_r4b6_launcher.sh'
RULE=mt.RULE
BRANCH=mt.BRANCH
MODULES=mt.MODULES+('scphc_r4b6_ancestry.py','test_scphc_r4b6_ancestry.py','scphc_r4b6_runtime.py','test_scphc_r4b6_runtime.py','train.py')
req=anc.require


def previous(root):
    raw=a.git(root,'show',anc.HEAD+':'+RULE);lines=old.markers(raw)
    prefix=(mt.MARKER+': ').encode()
    req(len(lines)==1 and lines[0].startswith(prefix),'MTR_MARKER')
    return raw,lines[0],json.loads(lines[0][len(prefix):])


def marker_payload(root,source_head):
    _,_,prior=previous(root);excluded=prior['excluded_seeds']
    m.bind_registry(excluded,mt.old_root(root)[2])
    return dict(id='H4-IARL-V1-SCPHC-R4B6',output=str(OUT),source_head=source_head,
        source_tree=old.git(root,'rev-parse',source_head+'^{tree}'),contract_sha256=old.sha_json(anc.plan()),
        launcher_sha256=j.digest(a.git(root,'show',source_head+':'+LAUNCHER)),excluded_seeds=excluded,
        reference_manifest_sha256=anc.PINS['manifest.json'],reference_decision_sha256=anc.PINS['decision.json'],
        reference_outer_receipt_sha256=anc.OUTER_RECEIPT,policy_sha256={p:v[1] for p,v in anc.CHECKPOINTS.items()},
        registry_authority='OWNER_APPROVED_REUSE_MTR_TRAIN_RESEARCH_SEEDS_NO_CALIBRATION')


def authorize(root):
    raw=(root/RULE).read_bytes();lines=old.markers(raw);prefix=(MARKER+': ').encode()
    req(len(lines)==1 and lines[0].startswith(prefix),'HELD')
    auth=json.loads(lines[0][len(prefix):]);head=old.git(root,'rev-parse','HEAD^^')
    req(old.git(root,'symbolic-ref','--short','HEAD')==BRANCH and not old.git(root,'status','--porcelain','--untracked-files=no'),'BRANCH')
    req(old.git(root,'diff','--name-only','HEAD^','HEAD')==RULE and old.git(root,'diff','--name-only','HEAD^^','HEAD^')==RULE,'ROOT_ONLY')
    prior,line,_=previous(root);req(a.git(root,'show',head+':'+RULE)==prior and prior.count(line+b'\n')==1,'MTR_ROOT')
    closed=prior.replace(line+b'\n',b'',1);req(a.git(root,'show','HEAD^:'+RULE)==closed,'CLOSURE')
    expected=marker_payload(root,head)
    req(auth==expected and raw==closed+prefix+a.canon(expected).encode()+b'\n','AUTH')
    return auth


def child_gate(root,auth,role):
    req(os.environ.get(ROLE)==role and authorize(root)==auth,'ROLE');out=root/OUT
    req(out.is_dir() and not out.is_symlink() and old.read_json(out/'attempt.json')==dict(authorization=auth,parent_pid=os.getppid()),'ATTEMPT')
    return out


def worker_source(source):
    src=mt.worker_source(source)
    return mt.replace(src,(("        path=root/h.PARENT/h.POLICY;h.pin(path,h.PINS[h.POLICY])\n", ""),
        ("        loader=e.h4_shared_frozen_loader(29,paper,networks,running_statistics,serialization,jax,jp,np,typed=True)\n        nets,params=loader(path);fp=fingerprint(jax,np,params)\n        policy=networks.make_inference_fn(nets)((params[0],params[1]),deterministic=True)\n",
         "        loader=e.h4_shared_frozen_loader(29,paper,networks,running_statistics,serialization,jax,jp,np,typed=True,audit=lambda path,p,t: audit_tree(jax,np,p,t))\n"),
        ("env,code,wrap,policy,params,fp,model,mr,plant,pr,decoded", "env,code,wrap,loader,networks,model,mr,plant,pr,decoded")))


def audit_tree(jax,np,params,templates):
    left,ls=jax.tree_util.tree_flatten_with_path(params);right,rs=jax.tree_util.tree_flatten_with_path(templates)
    req(ls==rs and len(left)==len(right)==25,'TREE')
    for (p,x),(q,y) in zip(left,right):
        v=np.asarray(jax.device_get(x));w=np.asarray(jax.device_get(y))
        req(p==q and v.shape==w.shape and v.dtype==w.dtype and np.isfinite(v).all(),'TREE_LEAF')


def checkpoint_evidence(root):
    from .train import parent_evidence
    for name,sha in anc.CHECKPOINTS.values():a.pin(root/name,sha)
    path='m430_seed1/pilot_20261114_120515_1722937_report.json'
    req(old.git(root,'rev-parse','HEAD:'+path)=='6b7fac21813dcadf7bcc2b4ff53b6d44394a4426','C401M_REPORT_BLOB');a.tracked_sha(root,path)
    r=json.loads((root/path).read_bytes());req(r['status']=='PILOT_COMPLETED' and r['final_checkpoint_comparison']['callback_sha256']==anc.CHECKPOINTS['C401M'][1],'C401M_REPORT')
    m30=parent_evidence(root);req(m30['parent_pins'][Path(anc.CHECKPOINTS['M30'][0]).name]==anc.CHECKPOINTS['M30'][1],'M30_PARENT')
    return {'C401M':r['scaled_config'],'M30':m30['config']}


def private_namespace():
    ns=dict(vars(old),ROOT=ROOT,OUT=OUT,LAUNCHER=LAUNCHER,ROLE=ROLE,MARKER=MARKER,
            B5_MODULES=MODULES,m=m,req=req,authorize=authorize,child_gate=child_gate,_CTX=None)
    for f in (old.bootstrap_gate,old.run_child):exec(compile(inspect.getsource(f),'<B6 helper>','exec'),ns)
    exec(compile(mt.target_source(inspect.getsource(old.target_inputs)),'<B6 target>','exec'),ns)
    target=ns['target_inputs']
    def target_inputs(root,auth):
        inp=target(root,auth);reference=anc.reference_header(root);rm=reference['manifest.json']
        req(inp['projection_sha256']==rm['projection_sha256'] and all(inp['b5_sources'].get(k)==v for k,v in rm['b5_sources'].items()),'REFERENCE_SOURCE')
        cfgs=checkpoint_evidence(root)
        for cfg in cfgs.values():
            req(cfg['network_factory']==inp['parent']['config']['network_factory'] and cfg['normalize_observations'] is True and cfg['action_repeat']==1 and cfg['episode_length']==1000,'ANCESTOR_CONFIG')
        inp['reference']=reference;return inp
    def constructor_gate(root,config,claim):
        ctx=ns['_CTX'];req(ctx is not None and ctx['root']==root and ctx['config'] is config and ctx['claim'] is claim and ctx['env'] is None,'CONSTRUCTOR_HELD')
        out=child_gate(root,ctx['auth'],'worker');req(old.read_json(out/'dispatch.started.json')==dict(authorization=ctx['auth'],pid=os.getpid()),'DISPATCH')
    def construct(root,config,claim):
        constructor_gate(root,config,claim)
        from mujoco_playground._src.locomotion.g1 import joystick
        code=m.project_sources(root,Path(inspect.getfile(joystick)).read_text())
        inner=dict(vars(native),mtr_constructor_gate=constructor_gate,mtr_project_sources=m.project_sources,mtr_suppress_plan=m.suppress_plan)
        exec(compile(code['mtr_constructor'],'<B6 constructor>','exec'),inner)
        return inner['mtr_construct'](root,config,claim)
    ns.update(target_inputs=target_inputs,constructor_gate=constructor_gate,construct=construct,capture=capture,audit_tree=audit_tree)
    exec(compile(worker_source(inspect.getsource(old.worker)),'<B6 worker>','exec'),ns)
    return ns


def replay(base,extra,key,model,pose,phase,partitionable,outcome):
    result=m.review_branch(base,extra,key,model,pose);m.bind_outcome(result[0]['outcome'],outcome)
    rng=extra['pre_rng'][0].tolist();j.bind_reset_seed(key[1],rng,partitionable)
    j.bind_phase(rng,partitionable,dict(phase_rng=phase,phase_target=int(base['phase_target'][0])))
    return result


def reference_replay(folder,header,index,model,pose):
    key=anc.keys()[index]
    b,x,g=anc.reference_rows(folder,header,index,j.ROW,m.EXTRA)
    result=replay(b,x,key,model,pose,g['phase_rng'],False,g['native_outcome'])
    historical=header['decision.json']['blocks'][index]['branches']['OFF']
    req(j.canonical_json(result[0])==j.canonical_json(historical),'REFERENCE_REPLAY')
    return b,x,result


def admit_reference(root,header):
    """Check all historical OFF semantics before spending native budget."""
    import numpy as np
    mm=header['model.json'];model=j.decode_model(mm);plant=header['plant.json']
    old.bind_plant(model,mm,plant);j.validate_effort_model(model)
    pose=np.asarray(plant['default_pose'],np.float32);total=0
    deadline=time.monotonic()+3600
    for i in range(96):
        req(time.monotonic()<deadline,'REFERENCE_TIMEOUT')
        b,_,_=reference_replay(root/anc.REF,header,i,model,pose);total+=len(b)
    req(total==42912,'REFERENCE_OFF_ROWS')
    return total


def build_policy_step(jax,jp,env,wrap,networks,nets,native_tick):
    """Pass each policy's own normalizer and actor as dynamic JIT inputs."""
    inference=networks.make_inference_fn(nets)
    def tick(p,s):
        return native_tick(jp,jax,env,wrap,inference(p,deterministic=True),s)
    return jax.jit(tick)


def capture(root,auth,out,inp,env,code,wrap,loader,networks,model,mr,plant,pr,decoded,partitionable,monitor,jax,jp,np,mujoco,e):
    req(mr['sha256']==anc.PINS['model.json'] and pr['sha256']==anc.PINS['plant.json'] and partitionable is False,'REFERENCE_PLANT')
    pose=np.asarray(plant['default_pose'],np.float32);req(m.bits(pose,np.asarray(env._default_pose)),'POSE')
    inner=dict(vars(native));exec(compile(code['mtr_tick'],'<B6 tick>','exec'),inner)
    reset=jax.jit(wrap.reset);p=anc.plan();receipts=[];fingerprints={};total=0
    step=None;shared_nets=None
    for arm,policy_name in enumerate(anc.POLICIES):
        path,sha=anc.CHECKPOINTS[policy_name];a.pin(root/path,sha);nets,params=loader(root/path)
        fp=old.fingerprint(jax,np,params)
        if step is None:
            shared_nets=nets
            step=build_policy_step(jax,jp,env,wrap,networks,nets,inner['mtr_tick'])
        req(nets is shared_nets,'NETWORK_IDENTITY')
        actor_params=(params[0],params[1])
        for k,key in enumerate(anc.keys()):
            index=arm*96+k;req(authorize(root)==auth,'LIVE_AUTH')
            attempt=dict(key=[policy_name,*key],cap=m.CAP,policy_sha256=sha,policy_fingerprint=fp)
            old.record(out,'attempt_%03d.json'%index,attempt,65536)
            s=m.prepare_reset(jp,reset(jax.random.PRNGKey(key[1])),key)
            req(s.obs['state'].shape==(103,) and s.obs['privileged_state'].shape==(216,) and not bool(jax.device_get(s.done)),'RESET')
            base=np.zeros(m.CAP,j.ROW);extra=np.zeros(m.CAP,m.EXTRA);phase=None
            for age in range(m.CAP):
                req(total<p['schedule_cap'] and total<p['physical_cap'],'TRANSITION_CAP')
                total+=1;s,raw,meta=step(actor_params,s);raw,meta=jax.device_get((raw,meta))
                req(not bool(meta['bad']),'NATIVE_GUARD');base[age],extra[age]=m.pack_witness(raw,j.ROW)
                if age==0:phase=np.asarray(meta['phase_rng']).tolist()
                if age%100==0:e.h3_gpu_check(monitor)
                if int(meta['outcome'])!=ext.LIVE or not bool(base[age]['flags'][0]) or not bool(base[age]['flags'][1]):break
            b,x=base[:age+1],extra[:age+1];outcome=int(meta['outcome'])
            row=j.write_group(out,index,b,m.CAP);extra_receipt=m.write_extra(out,index,x)
            replay(b,x,key,decoded,pose,phase,partitionable,outcome)
            receipts.append(old.record(out,'group_%03d.receipt.json'%index,dict(**attempt,row=row,extra=extra_receipt,model_sha256=mr['sha256'],phase_rng=phase,native_outcome=outcome),65536))
            print('B6_GROUP',policy_name,k+1,len(b),total,flush=True)
        after=old.fingerprint(jax,np,params);req(fp==after,'FROZEN_'+policy_name);a.pin(root/path,sha)
        fingerprints[policy_name]=dict(before=fp,after=after,sha256=sha)
        del actor_params,params,nets
    gpu=e.h3_gpu_check(monitor);req(old.model_record(env,np,mujoco)==model and e.h4m3_manifest(env,np)==plant and 'brax.training.agents.ppo.train' not in sys.modules,'FROZEN_PLANT')
    checkpoint_evidence(root)
    old.record(out,'manifest.json',dict(authorization=auth,model=mr,plant=pr,groups=receipts,rows=total,gpu=gpu,policies=fingerprints,projection_sha256=inp['projection_sha256'],b5_sources=inp['b5_sources'],worker_pid=os.getpid(),threefry_partitionable=partitionable,fit=0,ppo_sgd=0,normalizer_updates=0,deterministic_actor=True,domain_randomization=False))


def read_new(out,index,key,v,model,pose):
    name='group_%03d.receipt.json'%index;g=j.read_sidecar(out,v['groups'][index],name,65536);p=v['policies'][key[0]]
    att=dict(key=list(key),cap=m.CAP,policy_sha256=anc.CHECKPOINTS[key[0]][1],policy_fingerprint=p['before'])
    req(old.read_json(out/('attempt_%03d.json'%index),65536)==att and all(g[k]==x for k,x in att.items()) and g['model_sha256']==v['model']['sha256'],'GROUP_BIND')
    b=j.read_group(out,g['row'],index,m.CAP);x=m.read_extra(out,index,g['extra']);req(len(b)==len(x),'GROUP_ROWS')
    return b,x,replay(b,x,key[1:],model,pose,g['phase_rng'],v['threefry_partitionable'],g['native_outcome'])


def reader(root,auth):
    import numpy as np
    import m463_gate3_cp_eval as e
    out=child_gate(root,auth,'reader');inp=private_namespace()['target_inputs'](root,auth);v=old.read_json(out/'manifest.json')
    req(v['authorization']==auth and v['projection_sha256']==inp['projection_sha256'] and v['b5_sources']==inp['b5_sources'] and old.read_json(out/'dispatch.started.json')==dict(authorization=auth,pid=v['worker_pid']) and v['fit']==v['ppo_sgd']==v['normalizer_updates']==0 and v['deterministic_actor'] is True and v['domain_randomization'] is False and v['threefry_partitionable'] is False,'MANIFEST')
    req(set(v['policies'])==set(anc.POLICIES) and len(v['groups'])==192,'POLICIES')
    for p,q in v['policies'].items():req(q['sha256']==anc.CHECKPOINTS[p][1] and q['before']==q['after'] and re.fullmatch('[0-9a-f]{64}',q['before']) is not None,'FINGERPRINT')
    gpu=v['gpu'];req(gpu['total_mib']==12288 and 'RTX 3060' in gpu['gpu_name'] and 0<gpu['peak_used_mib']<.95*12288 and gpu['samples']>0 and not gpu['sampler_errors'],'GPU')
    mm=j.read_sidecar(out,v['model'],'model.json',65536);model=j.decode_model(mm);plant=j.read_sidecar(out,v['plant'],'plant.json',262144)
    req(v['model']['sha256']==anc.PINS['model.json'] and v['plant']['sha256']==anc.PINS['plant.json'],'REFERENCE_PLANT');old.bind_plant(model,mm,plant);j.validate_effort_model(model);pose=np.asarray(plant['default_pose'],np.float32)
    expected={'attempt.json','dispatch.started.json','model.json','plant.json','manifest.json','focused.log','worker.log','reader.log'}
    for i in range(192):expected.update(('attempt_%03d.json'%i,'group_%03d.bin'%i,'extra_%03d.bin'%i,'group_%03d.receipt.json'%i))
    req({x.name for x in out.iterdir()}==expected and all(x.is_file() and not x.is_symlink() for x in out.iterdir()) and sum(x.stat().st_size for x in out.iterdir())<=j.ARCHIVE_CAP,'ARCHIVE')
    blocks=[];total=0;rh=inp['reference'];oldfolder=root/anc.REF
    for i,key in enumerate(anc.keys()):
        rb,rx,rr=reference_replay(oldfolder,rh,i,model,pose)
        rows={'M37':(rb,rx,rr)}
        for arm,name in enumerate(anc.POLICIES):
            rows[name]=read_new(out,arm*96+i,(name,*key),v,model,pose);total+=len(rows[name][0])
        cmd=np.asarray(ext.COMMANDS[key[2]],np.float32);comparisons={}
        for ref,cand in (('C401M','M30'),('C401M','M37'),('M30','M37')):
            b,x,r=rows[ref];bb,xx,rr=rows[cand];comparisons[ref+'->'+cand]=anc.compare(b,x,bb,xx,r[1],rr[1],cmd)
        blocks.append(dict(key=list(key),policies={k:r[2][0] for k,r in rows.items()},comparisons=comparisons))
    req(total==v['rows'] and total<=anc.plan()['schedule_cap'],'TOTAL')
    old.record(out,'decision.json',dict(status='ANCESTRY_REPLAY_COMPLETE_HELD',manifest_sha256=e.sha256(out/'manifest.json'),groups=192,rows=total,reference_groups=96,blocks=blocks,fit=0,ppo_sgd=0,normalizer_updates=0,numerical_approved=False,calibration_authorized=False,phase_verified=False,native_provenance_verified=False,mastery=None,promotion_authorized=False));e.h4m3_no_runtime_imports()


def partial_reader(out):
    keys=anc.plan()['keys'];paths=sorted(out.glob('group_*.receipt.json'));total=0;deadline=time.monotonic()+300
    for i,path in enumerate(paths):
        req(time.monotonic()<deadline and i<192 and path.name=='group_%03d.receipt.json'%i,'PARTIAL_PREFIX')
        g=old.read_json(path,65536);att=old.read_json(out/('attempt_%03d.json'%i),65536)
        req(g['key']==list(keys[i]) and all(g[k]==x for k,x in att.items()),'PARTIAL_KEY')
        b=j.read_group(out,g['row'],i,m.CAP);x=m.read_extra(out,i,g['extra']);req(len(b)==len(x),'PARTIAL_ROWS');total+=len(b)
    req(total<=anc.plan()['schedule_cap'],'PARTIAL_CAP')
    return dict(status='STOP_TRANSPORT_PREFIX_ONLY',groups=len(paths),rows=total,recovery_verified=False)


def supervisor(root,auth):
    req(os.environ.get('IARL_SCPHC_R4B6_LAUNCHER_PID')==str(os.getppid()) and ROLE not in os.environ,'OUTER_LAUNCHER')
    for suffix in ('_outer.log','_outer.receipt.json'):
        q=Path(str(root/OUT)+suffix);req(q.is_file() and not q.is_symlink(),'OUTER_RESERVATION')
    out=root/OUT;req(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'RESERVE')
    req(shutil.disk_usage(out.parent).free>=j.DISK_RESERVE+j.ARCHIVE_CAP+64*1024**2,'STORAGE')
    out.mkdir(mode=0o700);old.record(out,'attempt.json',dict(authorization=auth,parent_pid=os.getpid()))
    try:
        ns=private_namespace();inp=ns['target_inputs'](root,auth)
        reference_rows=admit_reference(root,inp['reference'])
        print('B6_REFERENCE_ADMISSION_PASS',reference_rows,flush=True);run=ns['run_child']
        run(out,'focused.log',['-m','unittest','research.active_recovery.test_scphc_r4b6_ancestry','research.active_recovery.test_scphc_r4b6_runtime'],300,'focused')
        run(out,'worker.log',['-m','research.active_recovery.scphc_r4b6_runtime','worker'],14400,'worker')
        run(out,'reader.log',['-m','research.active_recovery.scphc_r4b6_runtime','reader'],3600,'reader')
        decision=old.read_json(out/'decision.json');req(decision['status']=='ANCESTRY_REPLAY_COMPLETE_HELD' and decision['groups']==192,'DECISION')
        req(sum(q.stat().st_size for q in out.iterdir())+65536<=j.ARCHIVE_CAP,'FINAL_ARCHIVE')
        old.record(out,'supervisor.terminal.json',dict(status='COMPLETE_PENDING_SA_REVIEW',decision_sha256=j.digest((out/'decision.json').read_bytes()),promotion_authorized=False))
    except BaseException as exc:
        try:partial=partial_reader(out)
        except Exception as read_exc:partial=dict(status='STOP_PREFIX_UNVERIFIED',error=repr(read_exc)[:2048])
        old.record(out,'supervisor.failed.json',dict(status='STOP',error=repr(exc)[:4096],partial=partial,promotion_authorized=False));raise


def main(argv):
    req(len(argv)==1 and argv[0] in ('supervisor','worker','reader'),'CLI');auth=authorize(ROOT)
    if argv[0]=='worker':private_namespace()['worker'](ROOT,auth)
    elif argv[0]=='reader':reader(ROOT,auth)
    else:supervisor(ROOT,auth)


if __name__=='__main__':
    from . import scphc_r4b6_runtime as canonical
    canonical.main(sys.argv[1:])
