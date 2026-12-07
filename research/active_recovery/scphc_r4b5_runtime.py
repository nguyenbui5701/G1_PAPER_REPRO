"""B5 frozen-policy diagnostic supervisor, worker and independent reader.
All entrypoints require a distinct exact root-only authorization. No PPO train.
"""
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import acceptance as a, hard30 as h, scphc_r4b5 as b5, scphc_r4b5_journal as j

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('m463_runs/m470_h4_iarl_v1_scphc_r4b5')
MARKER='H4IARL_V1_SCPHC_R4B5_GO'
BRANCH='experiment/iarl-v1-recovery'
ROLE='IARL_SCPHC_R4B5_ROLE'
RULE='G1_RESEARCH_RULES.md'
LAUNCHER='m463_iarl_v1_scphc_r4b5_launcher.sh'
# Historical default path remains unchanged. Only the distinct launcher selects R2.
R2=os.environ.get('IARL_SCPHC_R4B5_R2')=='1'
OLD_AUTH_HEAD='6154ec35fd6ac4120c7166ebd452a81d868d3969'
OLD_OUT=OUT
OLD_LOG_SHA='3d01259d30ea73daba7b683537c8b05e4f2e411df7faacc31d417ba8df3186fe'
OLD_RECEIPT_SHA='f1ef63610c7b84d5f70945d5edfe823b9c8f0b3df7b25fc9db9c97704aa4372e'
OLD_GROUP207_SHA='21ba57f69025588cdc0bcdb41576067f8375e5b79486eccf8ae2fc5ce004507a'
if R2:
    OUT=Path(str(OLD_OUT)+'_r2')
    MARKER='H4IARL_V1_SCPHC_R4B5_R2_GO'
    LAUNCHER='m463_iarl_v1_scphc_r4b5_r2_launcher.sh'
_CTX=None
req=j.req
# Explicitly bind every added source and direct historical B5 dependency as bytes.
B5_MODULES=('scphc_r4b5_runtime.py','scphc_r4b5_native.py','scphc_r4b5_journal.py',
    'scphc_r4b5.py','scphc_r4b.py','hard30_extended.py','hard30_e2_binding.py',
    'hard30_e2_ledger.py','scphc_r3_held.py','env.py','reward.py','state.py','stability.py',
    'config.py','instrumentation.py','stepping.py','binding.py','runtime.py','acceptance.py',
    'hard30.py','test_scphc_r4b5_integration.py','test_scphc_r4b5_journal.py',
    'test_scphc_r4b.py','test_scphc_r4b_joint.py','test_scphc_r4b5.py','__init__.py')


def git(root,*args):return a.git(root,*args).decode().strip()
def markers(raw):return re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
def sha_json(value):return j.digest(j.canonical_json(value))


def supplement_contract(excluded_seeds):
    base=b5.held_contract(excluded_seeds)
    plan=base['plan'][207:]
    return dict(base,id='H4-IARL-V1-SCPHC-R4B5-R2',
        marker='H4IARL_V1_SCPHC_R4B5_R2_GO',output=str(OLD_OUT)+'_r2',
        plan=plan,plan_offset=207,groups=len(plan),resets=len(plan),
        schedule_cap=sum(x['cap'] for x in plan),physical_cap=len(plan)*base['horizon'],
        historical_authorization_head=OLD_AUTH_HEAD,historical_outer_log_sha256=OLD_LOG_SHA,
        historical_outer_receipt_sha256=OLD_RECEIPT_SHA,historical_group207_sha256=OLD_GROUP207_SHA,
        historical_committed_groups=207,historical_committed_rows=91226,
        historical_native_rows=91657,historical_resets=208,
        combined_reset_cap=481,risk_reference='SINGLE_SUPPORT_RELATIVE_FLOAT64_V1')


def qualification_contract(excluded_seeds):
    return supplement_contract(excluded_seeds) if R2 else b5.held_contract(excluded_seeds)


def marker_payload(root,source_head,excluded_seeds):
    """Read-only exact payload; calling this never authorizes execution."""
    req(type(excluded_seeds) is list and excluded_seeds==sorted(set(excluded_seeds)),'REGISTRY_ORDER')
    contract=qualification_contract(excluded_seeds)
    if R2:
        req(contract['excluded_seed_list_sha256']=='a527c8cc3de4f08ad065ca9b25acb501cfa0f9a24d8ed0088f9e062c9762301b','REGISTRY_PIN')
    return dict(id=contract['id'],output=str(OUT),source_head=source_head,
        source_tree=git(root,'rev-parse',source_head+'^{tree}'),
        contract_sha256=sha_json(contract),launcher_sha256=j.digest(a.git(root,'show',source_head+':'+LAUNCHER)),
        excluded_seeds=excluded_seeds,registry_authority='OWNER_APPROVED_COMPLETE_DIAGNOSTIC_EXCLUSION',
        policy_sha256=h.PINS[h.POLICY],fullstate_sha256=h.PINS[h.FULL])


def authorize(root):
    root=Path(root).resolve();raw=(root/RULE).read_bytes();lines=markers(raw);prefix=(MARKER+': ').encode()
    req(len(lines)==1 and lines[0].startswith(prefix),'HELD')
    auth=json.loads(lines[0][len(prefix):]);head=git(root,'rev-parse','HEAD^^')
    req(git(root,'symbolic-ref','--short','HEAD')==BRANCH and not git(root,'status','--porcelain','--untracked-files=no'),'BRANCH')
    req(git(root,'diff','--name-only','HEAD^','HEAD')==RULE and git(root,'diff','--name-only','HEAD^^','HEAD^')==RULE,'ROOT_ONLY')
    old=a.git(root,'show',head+':'+RULE);prior=markers(old)
    old_prefix=b'H4IARL_V1_SCPHC_R4B5_GO: ' if R2 else b'H4IARL_V1_SCPHC_R3_DEV_GO: '
    req(len(prior)==1 and prior[0].startswith(old_prefix),'OLD_MARKER')
    if R2:req(old==a.git(root,'show',OLD_AUTH_HEAD+':'+RULE),'OLD_AUTH_PIN')
    line=prior[0]+b'\n';req(old.count(line)==1,'OLD_LINE')
    closed=old.replace(line,b'',1)
    req(a.git(root,'show','HEAD^:'+RULE)==closed,'CLOSURE')
    expected=marker_payload(root,head,auth['excluded_seeds'])
    req(auth==expected and raw==closed+prefix+a.canon(expected).encode()+b'\n','AUTH')
    return auth



def bootstrap_gate(root,auth):
    from importlib import metadata
    from importlib.machinery import PathFinder
    base=root.parent
    paths=[base/'G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615',
           base/'G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924',
           base/'G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764',
           base/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025',root]
    venv=base/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327'
    req(Path(sys.executable)==venv/'bin/python' and Path(sys.prefix).resolve()==venv.resolve(),'PYTHON')
    req([Path(x).resolve() for x in os.environ.get('PYTHONPATH','').split(os.pathsep)]==[p.resolve() for p in paths],'PYTHONPATH')
    req(all(os.environ.get(k)==v for k,v in dict(JAX_PLATFORMS='cuda',JAX_DEFAULT_MATMUL_PRECISION='highest',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONNOUSERSITE='1').items()) and
        not any(k in os.environ for k in ('LD_LIBRARY_PATH','PYTHONHOME')),'BOOT_ENV')
    origin=(paths[2]/'dm_env/__init__.py').resolve();spec=PathFinder.find_spec('dm_env',sys.path);dist=metadata.distribution('dm-env')
    req(spec is not None and spec.origin is not None and Path(spec.origin).resolve()==origin and dist.version=='1.6' and
        Path(dist.locate_file('dm_env/__init__.py')).resolve()==origin,'DM_ENV')
    req(a.tracked_sha(root,LAUNCHER)==auth['launcher_sha256'],'LAUNCHER_PIN')


def target_inputs(root,auth):
    """Private reuse of A2 immutable dependency/parent evidence checks, not A2 GO."""
    from . import scphc_runtime as old, scphc_r4b5_native as native, runtime as legacy_runtime
    import m463_gate3_cp_eval as e
    from train import check_source
    from paper_config import REPO
    e.h4m3_no_runtime_imports();req(authorize(root)==auth,'TARGET_AUTH');bootstrap_gate(root,auth);legacy_runtime.role_conflicts()
    def source_identity(r):return {name:a.tracked_sha(r,name) for name in old.SRC_NAMES}
    ns=dict(vars(old),source_identity=source_identity,b5_seeds=b5.SEEDS)
    old.project(old.inputs,(("    req(provenance(pins)==auth['provenance_sha256'],'PROVENANCE')\n",
        "    req(pins==source_identity(root),'PROVENANCE')\n"),
        ("    req(not reserved.intersection(c.SEEDS),'HISTORICAL_SEED_COLLISION')\n",
         "    reserved.update(c.SEEDS)\n    req(not reserved.intersection(b5_seeds) and reserved<=set(auth['excluded_seeds']),'HISTORICAL_SEED_COLLISION_OR_REGISTRY')\n")),ns)
    inp=ns['inputs'](root,auth);check_source()
    names=('research/active_recovery/'+name for name in B5_MODULES)
    inp['b5_sources']={name:a.tracked_sha(root,name) for name in names}
    mjx=inp['external']['mjx'];req(mjx['mujoco.mjx._src.forward']['sha256']==b5.MJX_FORWARD_SHA256,'FORWARD_PIN')
    js=REPO/'mujoco_playground/_src/locomotion/g1/joystick.py'
    code=native.project_sources(root,js.read_text())
    inp['projection_sha256']={k:j.digest(v.encode()) for k,v in code.items()}
    inp['parent']=h.parent_evidence(root)
    e.h4m3_no_runtime_imports();return inp


def read_json(path,cap=16*1024**2):
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap,'META_PATH')
    raw=path.read_bytes();obj=json.loads(raw);req(j.canonical_json(obj)==raw,'META_CANONICAL');return obj


def record(out,name,value,cap=16*1024**2):return j.write_sidecar(out,name,value,cap)


def child_gate(root,auth,role):
    req(os.environ.get(ROLE)==role and authorize(root)==auth,'ROLE')
    out=root/OUT;att=read_json(out/'attempt.json')
    req(out.is_dir() and not out.is_symlink() and att==dict(authorization=auth,parent_pid=os.getppid()),'ATTEMPT')
    return out


def constructor_gate(root,config,claim):
    ctx=_CTX;req(ctx is not None and ctx['root']==root and ctx['config'] is config and ctx['claim'] is claim and ctx['env'] is None,'CONSTRUCTOR_HELD')
    child_gate(root,ctx['auth'],'worker')
    req(read_json(root/OUT/'dispatch.started.json')==dict(authorization=ctx['auth'],pid=os.getpid()),'DISPATCH')


def model_record(env,np,mujoco):
    m=env.mjx_model;req((m.nu,m.nv,m.njnt)==(29,35,30),'MODEL_DIM')
    fields={k:np.asarray(getattr(m,k)) for k in set(j.MODEL_FLOATS)|set(j.MODEL_INTS) if k!='actuator_joint_ids'}
    fields['actuator_joint_ids']=np.asarray(m.actuator_trnid)[:,0]
    fields.update(disableflags=int(m.opt.disableflags),ngravcomp=int(m.ngravcomp))
    req(int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)==b5.CLAMPCTRL_BIT and int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)==b5.ACTUATION_BIT,'DISABLE_ENUM')
    names=dict(actuators=[mujoco.mj_id2name(env.mj_model,mujoco.mjtObj.mjOBJ_ACTUATOR,k) for k in range(29)],
               joints=[mujoco.mj_id2name(env.mj_model,mujoco.mjtObj.mjOBJ_JOINT,k) for k in range(30)])
    return j.model_record(fields,names)



def bind_plant(model,meta,plant):
    """Bind MJX limits/order to the actual pinned CPU model manifest."""
    import numpy as np
    req(plant['joint_names']==meta['names']['joints'] and plant['actuator_names']==meta['names']['actuators'] and
        plant['disableflags']==model['disableflags'] and plant['dt_s']==.02 and plant['sim_dt_s']==.002 and plant['substeps']==10,'PLANT_ID')
    for k in ('actuator_gear','actuator_ctrlrange','actuator_ctrllimited','actuator_forcerange','actuator_forcelimited',
              'jnt_actfrcrange','jnt_actfrclimited','jnt_range','jnt_limited','jnt_qposadr','jnt_dofadr','actuator_trntype'):
        req(np.array_equal(np.asarray(plant['fields'][k],dtype=model[k].dtype),model[k]),'PLANT_'+k)
    req(np.array_equal(np.asarray(plant['fields']['actuator_trnid'])[:,0],model['actuator_joint_ids']),'PLANT_MAP')


def pack(np,raw):
    req(set(raw)==set(j.ROW.names),'ROW_KEYS');row=np.zeros((),dtype=j.ROW)
    for k in j.ROW.names:
        v=np.asarray(raw[k]);dst=row[k];req(v.shape==dst.shape,'ROW_SHAPE_'+k)
        if dst.dtype.kind=='f':req(v.dtype==np.float32 and np.isfinite(v).all(),'ROW_FLOAT_'+k)
        else:
            req(v.dtype.kind in 'biu','ROW_INT_'+k);lim=np.iinfo(dst.dtype);req(np.all((v>=lim.min)&(v<=lim.max)),'ROW_INT_RANGE_'+k)
        row[k]=v
    return row


def fingerprint(jax,np,tree):
    import hashlib
    s=hashlib.sha256()
    for path,x in jax.tree_util.tree_flatten_with_path(tree)[0]:
        v=np.asarray(jax.device_get(x));req(np.isfinite(v).all(),'PARAM_FINITE')
        s.update(j.canonical_json([str(path),list(v.shape),str(v.dtype)]));s.update(v.tobytes())
    return s.hexdigest()


def file_sha(path,cap):
    import hashlib
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap,'HISTORICAL_FILE')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()


def prefix_reader(root,auth):
    """Separate CPU-only process, same invocation, before any native reset.
    No receipt is synthesized for old group 207; no final old fingerprint exists.
    """
    req(R2,'PREFIX_HELD')
    import numpy as np
    import m463_gate3_cp_eval as e
    out=child_gate(root,auth,'prefix');target_inputs(root,auth)
    old=root/OLD_OUT;log=Path(str(old)+'_outer.log');outer=Path(str(old)+'_outer.receipt.json')
    req(file_sha(log,16*1024**2)==OLD_LOG_SHA and file_sha(outer,65536)==OLD_RECEIPT_SHA,'HISTORICAL_OUTER')
    receipt=json.loads(outer.read_bytes())
    req(receipt['authorization_head']==OLD_AUTH_HEAD and receipt['status']=='STOP' and receipt['outer_rc']==1 and
        receipt['tee_rc']==0 and receipt['outer_log_sha256']==OLD_LOG_SHA and receipt['stored_log_bytes']==log.stat().st_size,'HISTORICAL_STOP')
    req(old.is_dir() and not old.is_symlink(),'HISTORICAL_DIR')
    inventory={}
    for line in log.read_text().splitlines():
        if line.startswith('ARTIFACT_BYTES '):
            _,n,sha,name=line.split(' ',3)
            path=Path(name);req(path.parent==OLD_OUT and path.name not in inventory,'HISTORICAL_PATH')
            inventory[path.name]=(int(n),sha)
    req(len(inventory)==838 and {p.name for p in old.iterdir()}==set(inventory),'HISTORICAL_INVENTORY')
    for name,(size,sha) in inventory.items():
        f=old/name;req(f.stat().st_size==size and file_sha(f,j.ARCHIVE_CAP)==sha,'HISTORICAL_HASH_'+name)
    old_auth=read_json(old/'attempt.json')['authorization']
    old_marker=markers(a.git(root,'show',OLD_AUTH_HEAD+':'+RULE))
    req(len(old_marker)==1 and old_auth==json.loads(old_marker[0].split(b': ',1)[1]) and old_auth['excluded_seeds']==auth['excluded_seeds'],'HISTORICAL_AUTH')
    stop=read_json(old/'supervisor.failed.json')
    req(stop['status']=='STOP' and stop['partial']==dict(status='STOP_TRANSPORT_PREFIX_ONLY',groups=207,rows=91226,recovery_verified=False),'HISTORICAL_PARTIAL')
    meta=read_json(old/'model.json',65536);model=j.decode_model(meta);model_sha=inventory['model.json'][1]
    bind_plant(model,meta,read_json(old/'plant.json',262144));j.validate_effort_model(model)
    base=b5.held_contract(auth['excluded_seeds']);results=[];total=0;mode=None;seed_rng={}
    for i,d in enumerate(base['plan'][:207]):
        key=d['key'];g=read_json(old/('group_%03d.receipt.json'%i),65536)
        req(set(g)=={'row','event','key','reset_rng','native_outcome'} and g['key']==list(key) and
            read_json(old/('attempt_%03d.json'%i),65536)==dict(key=list(key),cap=d['cap']),'HISTORICAL_KEY')
        rows,ev=j.read_bound_group(old,g['row'],g['event'],i,key,d['cap'],model_sha)
        if mode is None:
            candidates=[]
            for test_mode in (False,True):
                try:j.bind_reset_seed(key[1],g['reset_rng'],test_mode)
                except ValueError:continue
                candidates.append(test_mode)
            req(len(candidates)==1,'HISTORICAL_RNG_MODE');mode=candidates[0]
        req(seed_rng.setdefault(key[1],g['reset_rng'])==g['reset_rng'],'HISTORICAL_RNG')
        j.bind_reset_seed(key[1],g['reset_rng'],mode);j.bind_phase(g['reset_rng'],mode,ev)
        v=j.replay_recovery(rows,key,model,stable_reference=True)
        j.bind_native_outcome(v['outcome'],g['native_outcome']);results.append(v);total+=len(rows)
    req(total==91226,'HISTORICAL_ROWS')
    d=base['plan'][207];raw=(old/'group_207.bin').read_bytes()
    req(j.digest(raw)==OLD_GROUP207_SHA and len(raw)==431*j.ROW.itemsize and
        'group_207.receipt.json' not in inventory and read_json(old/'attempt_207.json')==dict(key=list(d['key']),cap=d['cap']),'UNCOMMITTED_BIND')
    rows=j.validate_rows(np.frombuffer(raw,dtype=j.ROW).copy(),d['cap'])
    ev=read_json(old/'events_207.json',32768)
    rr=dict(index=207,name='group_207.bin',rows=len(rows),bytes=len(raw),sha256=OLD_GROUP207_SHA)
    req(ev==j.group_evidence(rows,rr,d['key'],model_sha,ev['events'],ev['phase_rng']),'UNCOMMITTED_EVENT')
    j.bind_phase(seed_rng[d['key'][1]],mode,ev)
    v=j.replay_recovery(rows,d['key'],model,stable_reference=True)
    req(v['outcome']!='pending','UNCOMMITTED_REPLAY')
    record(out,'historical_replay.json',dict(status='STOP_PREFIX_REPLAY_ONLY',historical_authorization_head=OLD_AUTH_HEAD,
        outer_log_sha256=OLD_LOG_SHA,outer_receipt_sha256=OLD_RECEIPT_SHA,groups=len(results),rows=total,
        model_sha256=model_sha,plant_sha256=inventory['plant.json'][1],threefry_partitionable=mode,
        results=results,uncommitted=dict(key=list(d['key']),rows=len(rows),outcome=v['outcome'],committed=False),
        final_policy_fingerprint_verified=False,native_provenance_verified=False,numerical_approved=False,
        calibration_authorized=False,promotion_authorized=False))
    e.h4m3_no_runtime_imports()
    print('R4B5_R2_HISTORICAL_REPLAY_PASS',len(results),total,flush=True)


def worker(root,auth):
    global _CTX
    from . import scphc_r4b5_native as native, hard30_extended as ext
    import m463_gate3_cp_eval as e
    out=child_gate(root,auth,'worker');inp=target_inputs(root,auth)
    record(out,'dispatch.started.json',dict(authorization=auth,pid=os.getpid()))
    from m462_ppo_warmstart_run import GPUMonitor,sample_gpu
    g=sample_gpu();req(g['total_mib']==12288 and 'RTX 3060' in g['name'] and 0<=g['used_mib']<.95*12288,'GPU_INITIAL')
    monitor=GPUMonitor();monitor.samples.append(g)
    with monitor:
        nvcc=inp['external']['nvcc_compat'];sys.path.insert(0,str(Path(nvcc['path']).parent))
        from nvcc_compat import apply
        req(str(Path(inspect.getfile(apply)).resolve())==nvcc['path'] and e.sha256(nvcc['path'])==nvcc['sha256'],'NVCC_PIN')
        e.h4m3_no_runtime_imports();print('B5_NVCC',apply(),flush=True)
        import jax
        import jax.numpy as jp
        import numpy as np
        import mujoco
        from flax import serialization
        from brax.training.agents.ppo import networks
        from brax.training.acme import running_statistics
        from brax.envs.wrappers.training import EpisodeWrapper
        from mujoco_playground import locomotion
        from mujoco_playground._src import mjx_env
        from train import build_paper_config
        from paper_config import ENV,REPO
        req(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1 and not jax.config.jax_enable_x64 and
            jax.config.jax_default_prng_impl=='threefry2x32','CUDA')
        partitionable=bool(jax.config.jax_threefry_partitionable)
        brax=e.h3_verify_brax_train_source(networks);req(brax==inp['archive']['brax_source_verification'],'BRAX')
        e.h4m3_runtime_dependencies(dict(brax_train_path=brax['path'],input_sha256=inp['dependencies']))
        from importlib.util import find_spec
        for name,v in inp['external']['mjx'].items():req(Path(find_spec(name).origin).resolve()==Path(v['path']) and e.sha256(v['path'])==v['sha256'],'MJX_PATH')
        req(e.h4m3_git_blob(Path(inspect.getfile(mjx_env)))=='916c2f412a7a12568283f68eeb755e5d94ad9c83','MJX_ENV')
        paper=build_paper_config();parent=inp['parent'];cfg=locomotion.get_default_config(ENV)
        req(bool(cfg.push_config.enable) and cfg.reward_config.to_dict()==parent['reward'] and float(cfg.action_scale)==.5,'CONFIG')
        cfg.push_config.enable=False
        req(json.loads(json.dumps(dict(paper.network_factory)))==parent['config']['network_factory'],'NETWORK_CONFIG')
        req(e.h4m3_git_blob(Path(inspect.getfile(EpisodeWrapper)))=='2c09c8268a29d14c832dd07050575e4541ee98af','EPISODE_WRAPPER_PIN')
        req(parent['config']['action_repeat']==1 and int(parent['config']['episode_length'])==int(cfg.episode_length) and int(cfg.episode_length)>500,'WRAPPER_CONFIG')
        def claim(env,config):
            constructor_gate(root,config,claim);_CTX['env']=env
        _CTX=dict(root=root,auth=auth,config=cfg,claim=claim,env=None)
        env,code=native.construct(root,cfg,claim);req(_CTX['env'] is env and env.action_size==29 and float(env.dt)==.02,'ENV')
        req(np.array_equal(np.asarray(env._feet_geom_id),np.asarray([env._left_foot_geom_id,env._right_foot_geom_id])),'FOOT_ORDER')
        req({k:j.digest(v.encode()) for k,v in code.items()}==inp['projection_sha256'],'PROJECTION')
        wrap=EpisodeWrapper(env,episode_length=int(cfg.episode_length),action_repeat=1)
        path=root/h.PARENT/h.POLICY;h.pin(path,h.PINS[h.POLICY])
        loader=e.h4_shared_frozen_loader(29,paper,networks,running_statistics,serialization,jax,jp,np,typed=True)
        nets,params=loader(path);fp=fingerprint(jax,np,params)
        policy=networks.make_inference_fn(nets)((params[0],params[1]),deterministic=True)
        model=model_record(env,np,mujoco);mr=record(out,'model.json',model,65536)
        plant=e.h4m3_manifest(env,np);pr=record(out,'plant.json',plant,262144)
        if R2:
            historical=read_json(out/'historical_replay.json')
            req(historical['status']=='STOP_PREFIX_REPLAY_ONLY' and historical['groups']==207 and historical['rows']==91226 and
                historical['model_sha256']==mr['sha256'] and historical['plant_sha256']==pr['sha256'] and
                historical['threefry_partitionable']==partitionable,'HISTORICAL_FRESH_PLANT')
        decoded=j.decode_model(model)
        bind_plant(decoded,model,plant);j.validate_effort_model(decoded)
        reset=jax.jit(wrap.reset);step=jax.jit(lambda s:native.tick(jp,jax,env,wrap,policy,s))
        receipts=[];total=0;seed_rng={};contract=qualification_contract(auth['excluded_seeds'])
        for index,d in enumerate(contract['plan']):
            req(authorize(root)==auth,'LIVE_AUTH');key=d['key']
            record(out,'attempt_%03d.json'%index,dict(key=list(key),cap=d['cap']),65536)
            s=reset(jax.random.PRNGKey(key[1]));s=native.prepare_reset(jp,s,key)
            req(s.obs['state'].shape==(103,) and s.obs['privileged_state'].shape==(216,) and not bool(jax.device_get(s.done)),'RESET')
            rows=np.zeros(d['cap'],dtype=j.ROW);events=[];phase=None
            for age in range(d['cap']):
                req(total<contract['schedule_cap'] and total<contract['physical_cap'],'TRANSITION_CAP')
                total+=1;s,raw,meta=step(s);raw,meta=jax.device_get((raw,meta))
                req(not bool(meta['bad']),'NATIVE_GUARD');rows[age]=pack(np,raw);row=rows[age]
                if age==0:
                    phase=np.asarray(meta['phase_rng']).tolist();reset_rng=np.asarray(meta['pre_rng']).tolist()
                    req(np.array_equal(jax.device_get(jax.random.split(jp.asarray(reset_rng,jp.uint32),8)[3]),np.asarray(phase,np.uint32)),'PHASE_SPLIT')
                    req(int(jax.device_get(jax.random.randint(jp.asarray(phase,jp.uint32),(),0,3)))==int(row['phase_target']),'PHASE_DRAW')
                    req(seed_rng.setdefault(key[1],reset_rng)==reset_rng,'RESET_SEED_REPRODUCIBILITY')
                    j.bind_reset_seed(key[1],reset_rng,partitionable)
                    j.bind_phase(reset_rng,partitionable,dict(phase_rng=phase,phase_target=int(row['phase_target'])))
                if row['ordinal']:events.append(dict(age=age,ordinal=int(row['ordinal']),before=np.asarray(meta['before']).tolist(),injected=np.asarray(meta['injected']).tolist()))
                if age%100==0:e.h3_gpu_check(monitor)
                if int(meta['outcome'])!=ext.LIVE or not bool(row['flags'][0]) or not bool(row['flags'][1]):break
            rows=rows[:age+1]
            # Persist raw evidence first, then verify lifecycle before committing receipt.
            r=j.write_group(out,index,rows,d['cap'])
            side=j.group_evidence(rows,r,key,mr['sha256'],events,phase);sr=record(out,'events_%03d.json'%index,side,32768)
            replay=j.replay_recovery(rows,key,decoded,stable_reference=R2)
            actual=int(meta['outcome']);j.bind_native_outcome(replay['outcome'],actual)
            receipts.append(record(out,'group_%03d.receipt.json'%index,dict(row=r,event=sr,key=list(key),reset_rng=reset_rng,native_outcome=actual),65536))
            print('B5_GROUP',index+1,len(rows),total,flush=True)
        gpu=e.h3_gpu_check(monitor)
        fp_after=fingerprint(jax,np,params)
        req(fp_after==fp and model_record(env,np,mujoco)==model and e.h4m3_manifest(env,np)==plant and 'brax.training.agents.ppo.train' not in sys.modules,'FROZEN')
        h.parent_evidence(root)
        manifest=dict(authorization=auth,model=mr,plant=pr,groups=receipts,rows=total,gpu=gpu,policy_before=fp,policy_after=fp_after,
            projection_sha256=inp['projection_sha256'],b5_sources=inp['b5_sources'],worker_pid=os.getpid(),
            threefry_partitionable=partitionable,fit=0,ppo_sgd=0,normalizer_updates=0,deterministic_actor=True,domain_randomization=False)
        if R2:manifest.update(plan_offset=207,historical_replay_sha256=file_sha(out/'historical_replay.json',16*1024**2))
        record(out,'manifest.json',manifest)


def reader(root,auth):
    import m463_gate3_cp_eval as e
    out=child_gate(root,auth,'reader');inp=target_inputs(root,auth);m=read_json(out/'manifest.json')
    req(m['authorization']==auth and m['projection_sha256']==inp['projection_sha256'] and m['b5_sources']==inp['b5_sources'] and
        type(m['worker_pid']) is int and m['worker_pid']>0 and
        read_json(out/'dispatch.started.json')==dict(authorization=auth,pid=m['worker_pid']) and
        re.fullmatch('[0-9a-f]{64}',m['policy_before']) is not None and m['policy_before']==m['policy_after'] and
        m['fit']==m['ppo_sgd']==m['normalizer_updates']==0 and m['deterministic_actor'] is True and m['domain_randomization'] is False,'MANIFEST')
    gpu=m['gpu'];req(gpu['total_mib']==12288 and 'RTX 3060' in gpu['gpu_name'] and 0<gpu['peak_used_mib']<.95*12288 and gpu['samples']>0 and not gpu['sampler_errors'],'GPU')
    model_meta=j.read_sidecar(out,m['model'],'model.json',65536);model=j.decode_model(model_meta)
    bind_plant(model,model_meta,j.read_sidecar(out,m['plant'],'plant.json',262144));j.validate_effort_model(model);c=qualification_contract(auth['excluded_seeds'])
    req(len(m['groups'])==c['groups'] and type(m['threefry_partitionable']) is bool,'GROUP_COUNT');results=[];total=0;seed_rng={}
    for i,(receipt,d) in enumerate(zip(m['groups'],c['plan'])):
        att=read_json(out/('attempt_%03d.json'%i),65536);req(att==dict(key=list(d['key']),cap=d['cap']),'GROUP_ATTEMPT')
        g=j.read_sidecar(out,receipt,'group_%03d.receipt.json'%i,65536);req(set(g)=={'row','event','key','reset_rng','native_outcome'} and g['key']==list(d['key']),'GROUP_KEY')
        req(type(g['reset_rng']) is list and len(g['reset_rng'])==2 and all(type(x) is int and 0<=x<2**32 for x in g['reset_rng']),'RESET_RNG')
        rows,evidence=j.read_bound_group(out,g['row'],g['event'],i,d['key'],d['cap'],m['model']['sha256'])
        req(seed_rng.setdefault(d['key'][1],g['reset_rng'])==g['reset_rng'],'RESET_SEED_REPRODUCIBILITY')
        j.bind_reset_seed(d['key'][1],g['reset_rng'],m['threefry_partitionable'])
        j.bind_phase(g['reset_rng'],m['threefry_partitionable'],evidence)
        v=j.replay_recovery(rows,d['key'],model,stable_reference=R2);j.bind_native_outcome(v['outcome'],g['native_outcome']);results.append(v);total+=len(rows)
    req(total==m['rows'] and total<=c['schedule_cap'] and total<=c['physical_cap'],'TOTAL')
    # Bound all metadata before serialization of the full result.
    expected={'attempt.json','dispatch.started.json','model.json','plant.json','manifest.json','focused.log','worker.log','reader.log'}
    if R2:expected.update(('prefix.log','historical_replay.json'))
    for i in range(c['groups']):expected.update((f'attempt_{i:03d}.json',f'group_{i:03d}.bin',f'events_{i:03d}.json',f'group_{i:03d}.receipt.json'))
    req({p.name for p in out.iterdir()}==expected and all(p.is_file() and not p.is_symlink() for p in out.iterdir()) and sum(p.stat().st_size for p in out.iterdir())<=j.ARCHIVE_CAP,'ARCHIVE')
    decision=dict(status='REPLAY_COMPLETE_HELD',manifest_sha256=e.sha256(out/'manifest.json'),rows=total,groups=len(results),results=results,
        numerical_approved=False,calibration_authorized=False,promotion_authorized=False,native_provenance_verified=False)
    if R2:
        historical=read_json(out/'historical_replay.json')
        req(m['plan_offset']==207 and m['historical_replay_sha256']==file_sha(out/'historical_replay.json',16*1024**2) and
            historical['status']=='STOP_PREFIX_REPLAY_ONLY' and historical['groups']==207 and historical['rows']==91226 and
            len(historical['results'])==207 and historical['model_sha256']==m['model']['sha256'] and
            historical['plant_sha256']==m['plant']['sha256'] and historical['threefry_partitionable']==m['threefry_partitionable'],'HISTORICAL_REPORT')
        req(len(results)+historical['groups']==480 and total+91657<=219120 and total+91657<=240000,'COMBINED_CAP')
        decision.update(plan_offset=207,historical_replay_sha256=m['historical_replay_sha256'],
            combined_descriptive_groups=480,combined_committed_rows=total+91226,combined_observed_rows_including_uncommitted=total+91657,
            historical_final_policy_fingerprint_verified=False)
    record(out,'decision.json',decision)
    e.h4m3_no_runtime_imports()


def run_child(out,name,args,seconds,role):
    import resource,signal
    env=dict(os.environ,**{ROLE:role})
    def limits():resource.setrlimit(resource.RLIMIT_FSIZE,(16*1024**2,16*1024**2))
    with (out/name).open('xb') as f:
        proc=subprocess.Popen([sys.executable,'-B','-u',*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=limits,start_new_session=True)
        try:
            rc=proc.wait(timeout=seconds)
        except BaseException:
            # Kill the process group, including compiler children. No retry.
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait();raise
        finally:f.flush();os.fsync(f.fileno())
    req(rc==0,'CHILD_'+role)



def partial_reader(out,auth):
    """Only committed prefix; a reserved group is not a measured reset/row."""
    c=qualification_contract(auth['excluded_seeds']);paths=sorted(out.glob('group_*.receipt.json'))
    if not paths:return dict(status='STOP_NO_COMMITTED_GROUP',groups=0,rows=0)
    meta=read_json(out/'model.json',65536);model=j.decode_model(meta);model_sha=j.digest((out/'model.json').read_bytes())
    import time
    deadline=time.monotonic()+300;total=0
    for i,path in enumerate(paths):
        req(time.monotonic()<deadline,'PARTIAL_WATCHDOG')
        req(path.name=='group_%03d.receipt.json'%i and i<len(c['plan']),'PARTIAL_PREFIX')
        d=c['plan'][i];g=read_json(path,65536)
        req(g['key']==list(d['key']),'PARTIAL_KEY')
        rows,_=j.read_bound_group(out,g['row'],g['event'],i,d['key'],d['cap'],model_sha)
        total+=len(rows)
    req(total<=c['schedule_cap'],'PARTIAL_CAP')
    return dict(status='STOP_TRANSPORT_PREFIX_ONLY',groups=len(paths),rows=total,recovery_verified=False)


def supervisor(root,auth):
    req(os.environ.get('IARL_SCPHC_R4B5_LAUNCHER_PID')==str(os.getppid()) and ROLE not in os.environ,'OUTER_LAUNCHER')
    for suffix in ('_outer.log','_outer.receipt.json'):
        p=Path(str(root/OUT)+suffix);req(p.is_file() and not p.is_symlink(),'OUTER_RESERVATION')
    out=root/OUT;req(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'RESERVE')
    req(shutil.disk_usage(out.parent).free>=j.DISK_RESERVE+j.ARCHIVE_CAP+64*1024**2,'STORAGE')
    out.mkdir(mode=0o700);record(out,'attempt.json',dict(authorization=auth,parent_pid=os.getpid()))
    try:
        target_inputs(root,auth)
        run_child(out,'focused.log',['-m','unittest','discover','-s','research/active_recovery','-p','test_scphc_r4b*.py'],300,'focused')
        if R2:run_child(out,'prefix.log',['-m','research.active_recovery.scphc_r4b5_runtime','prefix'],3600,'prefix')
        run_child(out,'worker.log',['-m','research.active_recovery.scphc_r4b5_runtime','worker'],14400,'worker')
        run_child(out,'reader.log',['-m','research.active_recovery.scphc_r4b5_runtime','reader'],3600,'reader')
        decision=read_json(out/'decision.json');req(decision['status']=='REPLAY_COMPLETE_HELD','DECISION')
        req(sum(p.stat().st_size for p in out.iterdir())+65536<=j.ARCHIVE_CAP,'FINAL_ARCHIVE')
        record(out,'supervisor.terminal.json',dict(status='COMPLETE_PENDING_SA_REVIEW',decision_sha256=j.digest((out/'decision.json').read_bytes()),promotion_authorized=False))
    except BaseException as exc:
        try:partial=partial_reader(out,auth)
        except Exception as read_exc:partial=dict(status='STOP_PREFIX_UNVERIFIED',error=repr(read_exc)[:2048])
        record(out,'supervisor.failed.json',dict(status='STOP',error=repr(exc)[:4096],partial=partial,promotion_authorized=False));raise


def main(argv):
    roles={'supervisor':supervisor,'worker':worker,'reader':reader}
    if R2:roles['prefix']=prefix_reader
    req(len(argv)==1 and argv[0] in roles,'CLI');auth=authorize(ROOT)
    roles[argv[0]](ROOT,auth)

if __name__=='__main__':
    # Run the canonical module; -m must not create a second constructor context.
    from . import scphc_r4b5_runtime as canonical
    canonical.main(sys.argv[1:])
