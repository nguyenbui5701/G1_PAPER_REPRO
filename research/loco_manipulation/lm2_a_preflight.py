"""One-use LM2-A stochastic collector preflight. No SGD/training route."""
from __future__ import annotations

import argparse
import ctypes
import inspect
import io
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

from . import interface as abi, lm2, lm2_native as prior, runtime as rt
from . import lm2_a_contract as a, lm2_a_binding as binding, lm2_a_collector as collector
from research.active_recovery import terrain_runtime as terrain

PARENT="2975af8c4f40b4f0000c88fd634d8ef336ff964b"
PARENT_TREE="109f8427feb166746408a9a06081d0455ea60a5c"
R1_SOURCE="ce8b96216d29a9a19ead51c35a4b905106d093cf"
R1_TREE="954cf50fcec33c72f194c0b59c848e769d13f7a2"
PREVIOUS_SLOT=terrain.STORAGE/("iarl_lm2-a_preflight_once_"+prior.HOST_SHA)
SLOT=terrain.STORAGE/("iarl_lm2-a_preflight-r2_once_"+prior.HOST_SHA)
SCHEMA="IARL_LM2_A_PREFLIGHT_R2_ONCE_1"
PREVIOUS_PINS={
    "terminal.json":(378,"c41d110e55288a05132d52dce7ca0307b8b14308f47dffc9d441cf461aafd67d"),
    "plan.json":(41314,"8875b8ccf33f018d54c1bfe9d9d150f3b92d62bff973fccb752e68c5b1780c3d"),
    "worker.log":(4761,"5ab4af583db4998d4eecceea50338496ef5ffe4324102beb5f3526939432410d"),
    "reset.json":(84,"37249d00cba0c8792950638db11f7d8df26b2b175c3e49ae6655ef405c2d2b24"),
    "typed_restore.json":(127,"9b434ec168b793f04ddf2c64ab318af2d977f3481b77a462a5e93d47a0c9aa7d"),
    "compiled_inventory.json":(8200,"6b196fb331495dd41dfafc6ddd63a0d320fac050344c47f1bbe22a744aaccc31"),
    "worker_claim.json":(95,"9cb7d55bddbe06726c6790f1d0c26e324e43fbeec4c0ef24c8ce85451311137a"),
    "host_plan.json":(8316,prior.HOST_SHA),
    "gpu.jsonl":(4448,"d37429e64033c60fc2fe0985c54f27fbcdb4d90de8cbdda2fa898d057b1308e0"),
    "collector.py":(1382,"9282a26cf5e10c81e804372d4100f0c1e29b3c215fc288e3e7735cd6ab1ac56b"),
    "ppo_HELD.py":(27616,"c2abac0a2e54abc2e87c69d99f76710933f8e55614967b033d151e09ca980e6c"),
}
N, T=8192,32
CAP=N*T
FILES={"research/loco_manipulation/"+p for p in
       ("lm2_a_binding.py","lm2_a_preflight.py",
        "test_lm2_a_integration.py","launch.sh","LM2_DESIGN.md")}
OLD_BLOBS={**rt.LEGACY_PINS, **{"research/loco_manipulation/"+p:h for p,h in (
    ("lm2_a_collector.py","97d2415c242c2fb256487d939fdbff989311d76f"),
    ("lm2_a_contract.py","bbeae982605055da642d97bda5fff9addfe53143"),
    ("test_lm2_a_contract.py","bffc15445bf030ae3729c14ba4e79e32fede52a1"),
    ("lm2_binding.py","878594c8b5d931e872c416451990fd911b4cdc65"),
    ("lm2.py","f44ce08c0fe04a2284a2ef796e707eec1b97563e"),
    ("lm2_native.py","d7bb1be19d6ca752f19cd36e3c56966b96275e66"),
    ("runtime.py","bbe753269956dad50d31de8358d8e32e28999033"),
    ("interface.py","5051f0cbd00c5d4148b38ef70125740dd76021ee"),
    ("evaluation.py","05af142d3f27d41dc4583ea0ea89f6797f003051"))}}
R1_PINS={
    "plan.json":(41764,"d1e14353e42bf994ff455b46a0670304f83776c57f6c88f56499583bb2f53d49"),
    "terminal.json":(452,"42a1788ad18422dd268681e07f283ea0821ecd4aca031f0991cea46c529241c8"),
    "evaluation.json":(15311,a.R1_EVALUATION_SHA256),
    "worker_complete.json":(189,"183a5200b032ae6fe98fd7b0dc3dce4436424a393746fcb59be445ba6808b346"),
    "typed_restore.json":(98,"70e37c606ca746456db5ba181840fb0017d503741e9a28f8c40251363de40902"),
    "compiled_0_0.json":(8349,"a11e023d012d02934ee7a430af5a8e4d87310687df6c7136878b651fed4fbc64"),
    "batch_00_result.json":(5660,"d3bc06120f2b809487ca2fbfd323d3f174e87fa802778d5e1184c5c11dbe62bb"),
    "batch_01_result.json":(1837,"25b66d7f9b265fcb9f57d2f073c7b34a27766702237b664b78c93af65a1bb6f7"),
    "batch_02_result.json":(5635,"71f38482e721ae31253e3748e4952d48cd856d02b4537de5b65451f2f1fc7923"),
    "batch_03_result.json":(1836,"e95eb9cf2a9bb76e3e5058adbbbf93b1d83b7f465092d9396aeef7eddc38a40d"),
    "batch_00_dispatch.json":(522,"4cfbd4f6ac9b4c0849548f090510103ebcfd168ad82cafdea0c846abf7abcde0"),
    "batch_01_dispatch.json":(642,"fc73b54024ba539a6de8fc702e8ca58df0fa6ac5a99c6add62f5e73968f64d58"),
    "batch_02_dispatch.json":(522,"b937d96e21f3ef5f921b4e5850413c6ddb724d5a5322d239c53540f333695eae"),
    "batch_03_dispatch.json":(642,"6dac86397445b8e3f183884d28e650070f9d530697b9b39c320cfabe90953498"),
}
GATES=tuple(k for k in binding.FIELDS if k=="lm2_valid" or k.endswith("_ok") or k=="lm2_finite")
MASKS=GATES+("lm2_terminal","lm2_pose_seed","lm2_command_id","truncation","discount","terrain_valid")
METRICS=tuple(k for k in binding.FIELDS if k not in MASKS)
need=lm2.need


def contract():
    return dict(schema=SCHEMA,num_envs=N,unroll_length=T,charged_controls_cap=CAP,
                seed=a.PREFLIGHT_SEED,optimizer_updates=0,training_transitions=0,
                ppo_authorized=False,scientific_acceptance=False,parent_selected=None,
                gpu_scheduling="owner_manual_no_process_probe",ppo_prospective=a.ppo_kwargs())


def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH and
         rt.git(root,"rev-parse","HEAD")==head and
         rt.git(root,"rev-list","--parents","-n","1","HEAD").split()==[head,PARENT] and
         rt.git(root,"rev-parse",PARENT+"^{tree}")==PARENT_TREE and
         not rt.git(root,"status","--porcelain","--untracked-files=no"),"A_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",PARENT,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"A_SOURCE_SCOPE")
    for name,pin in OLD_BLOBS.items():
        p=root/name
        need(p.is_file() and not p.is_symlink() and abi.blob(p.read_bytes())==pin,"A_OLD_BLOB_"+name)
    for name in FILES:
        p=root/name
        need(p.is_file() and not p.is_symlink() and abi.blob(p.read_bytes())==rt.git(root,"rev-parse","HEAD:"+name),
             "A_SOURCE_BLOB_"+name)
    return dict(head=head,tree=rt.git(root,"rev-parse","HEAD^{tree}"))


def retained_r1(slot=None):
    slot=prior.SLOT if slot is None else Path(slot)
    pins={k:dict(bytes=n,sha256=h) for k,(n,h) in R1_PINS.items()}
    data={k:json.loads(terrain.read_pinned(slot/k,v)) for k,v in pins.items()}
    p,t,e,w=(data[k] for k in ("plan.json","terminal.json","evaluation.json","worker_complete.json"))
    need(p["source"]==dict(head=R1_SOURCE,tree=R1_TREE) and
         t["status"]==e["status"]==w["status"]=="HOLD_POSE_COMPATIBILITY" and
         t["worker_rc"]==0 and t["error"] is None and t["charged_controls"]==8000 and
         t["completed_batches"]==t["dispatched_batches"]==4 and
         t["plan_sha256"]==pins["plan.json"]["sha256"] and w["evaluation"]==pins["evaluation.json"] and
         t["optimizer_updates"]==t["training_transitions"]==0 and
         not t["scientific_acceptance"] and t["parent_selected"] is None,"A_R1_RECEIPT")
    prior.replay(slot,e)
    rows=e["rows"]
    ref=[r for r in rows if r["mode"]==prior.MODES[0]]
    fixed=[r for r in rows if r["mode"]==prior.MODES[1]]
    need(len(ref)==len(fixed)==8 and all(r["survived"] and r["active_controls"]==500 for r in ref)
         and not any(r["survived"] for r in fixed) and not any(r["invalid"] for r in rows)
         and sum(r["active_controls"] for r in fixed)==626,"A_R1_RESULT")
    return dict(pins=pins,source=p["source"],status=t["status"],charged_controls=8000,
                reference_survived=8,fixed_survived=0,valid_controls=4626)


def retained_failed_preflight(slot=None):
    """Authenticate the consumed zero-dispatch attempt, never reopen it."""
    slot=PREVIOUS_SLOT if slot is None else Path(slot)
    pins={k:dict(bytes=n,sha256=h) for k,(n,h) in PREVIOUS_PINS.items()}
    raw={k:terrain.read_pinned(slot/k,v) for k,v in pins.items()}
    p,t,r,w,restore=(json.loads(raw[k]) for k in
                      ("plan.json","terminal.json","reset.json","worker_claim.json","typed_restore.json"))
    need(p["source"]==dict(head=PARENT,tree=PARENT_TREE)
         and p["schema"]=="IARL_LM2_A_PREFLIGHT_ONCE_1"
         and t["status"]=="STOP_TECHNICAL" and t["worker_rc"]==1
         and t["plan_sha256"]==w["plan_sha256"]==pins["plan.json"]["sha256"]
         and t["charged_controls"]==t["optimizer_updates"]==t["training_transitions"]==0
         and not t["ppo_authorized"] and not t["scientific_acceptance"]
         and r==dict(lanes=N,valid=N,pose_lanes=6098,command_lanes=[3032,3078,1031,1051])
         and restore["verified"] and restore["actor_critic_normalizer_exact"]
         and restore["fresh_adam_count"]==restore["optimizer_updates"]==0
         and b"KeyError: 'r11_bad'" in raw["worker.log"]
         and b"LM2_A_PREFLIGHT_DISPATCH=" not in raw["worker.log"]
         and all(not (slot/k).exists() and not (slot/k).is_symlink() for k in
                 ("dispatch.json","preflight.json","worker_complete.json","rollout_masks.npz")),
         "A_PREVIOUS_STOP")
    return dict(source=p["source"],pins=pins,status=t["status"],charged_controls=0,
                optimizer_updates=0,root_cause="inactive_r11_bad_key",reset=r)


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    failed=retained_failed_preflight()
    r1=retained_r1()
    retained=prior.retained_prior()
    host,raw,files=prior.read_lm2_host(host_path)
    old,_=prior.original_receipt()
    playground=Path(old["playground_path"])
    menagerie=playground/"mujoco_playground/external_deps/mujoco_menagerie"
    need(rt.git(playground,"rev-parse","HEAD")==abi.PLAYGROUND_PIN and not rt.git(playground,"status","--porcelain")
         and rt.git(menagerie,"rev-parse","HEAD")==rt.MENAGERIE_PIN and
         not rt.git(menagerie,"status","--porcelain","--untracked-files=no"),"A_UPSTREAM")
    mechanics=abi.inspect_playground(playground)
    need(mechanics==old["mechanics"],"A_MECHANICS")
    parents=rt.checkpoint_inventory(Path(old["checkpoints"]["m37_root"]),np.asarray(mechanics["default_pose"],np.float32))
    need(parents==old["checkpoints"] and lm2.retained_confirmation()==host["retained_confirmation"],"A_EVIDENCE")
    g,derived=lm2.static_plan((playground/lm2.SCENE).read_bytes(),(playground/lm2.ROBOT).read_bytes())
    delta=prior.geometry_delta(g,host["geometry"])
    need(derived==files,"A_GEOMETRY_XML")
    env,boot=rt.bootstrap_host(old)
    r1plan=json.loads((prior.SLOT/"plan.json").read_bytes())
    conf=json.loads((rt.CONFIRM_SLOT/"plan.json").read_bytes())
    need(boot==r1plan["native_bootstrap"]==conf["native_bootstrap"],"A_BOOTSTRAP")
    plan=dict(old,source=current,schema=SCHEMA,preflight=contract(),runtime_authorized=True,
              training_authorized=False,optimizer_updates=0,training_transitions=0,
              prior_r1=r1,prior_lm2=retained,prior_failed_preflight=failed,host_plan_sha256=prior.HOST_SHA,
              lm2_host_path=str(host_path),geometry=host["geometry"],geometry_delta=delta,
              native_bootstrap=boot,scientific_acceptance=False,parent_selected=None)
    rt.assert_host()
    return plan,raw,files,env


def typed_parent(api,plan):
    from m463_gate3_cp_eval import h4_shared_frozen_loader
    from m462_typed_orbax_stage import checkpoint_parts
    jax,jp=api["jax"],api["jp"]
    ser=api["serialization"]
    need(rt.NATIVE_AUTHORIZED and jax.__version__=="0.4.35" and jax.default_backend()=="gpu"
         and not jax.config.x64_enabled and jax.process_count()==jax.local_device_count()==1,"A_BACKEND")
    need(json.loads(json.dumps(dict(api["paper"].network_factory)))==
         plan["checkpoints"]["parent_config"]["network_factory"],"A_NETWORK")
    entry=plan["checkpoints"]["policies"]["R38"]
    need(entry["policy"]["sha256"]==a.R38_POLICY_SHA256 and
         entry["fullstate"]["sha256"]==a.R38_FULLSTATE_SHA256 and entry["normalizer_count"]==a.R38_NORMALIZER_COUNT,
         "A_R38_PIN")
    loader=h4_shared_frozen_loader(29,api["paper"],api["networks"],api["running_statistics"],
                                    ser,jax,jp,np,typed=True)
    path=Path(entry["policy"]["path"])
    raw=terrain.read_pinned(path,entry["policy"])
    nets,parts=loader(path)
    for x,y in zip(checkpoint_parts(ser.msgpack_restore(raw)),parts):
        terrain.exact(jax,np,x,ser.to_state_dict(y),"A_TYPED_R38")
    need(float(np.asarray(parts[0].count))==a.R38_NORMALIZER_COUNT,"A_NORM")
    return nets,parts


def reduce_masks(m):
    """Independent compact host replay. No favorable treatment of invalid rows."""
    need(set(m)==set(MASKS) and all(v.shape==(N,T) and np.isfinite(v).all() for v in m.values()),"A_MASK_SCHEMA")
    for k,v in m.items():
        need(np.all((v>=0)&(v<=3)&(v==np.floor(v))) if k=="lm2_command_id" else np.all((v==0)|(v==1)),
             "A_MASK_VALUE_"+k)
    gates=np.ones((N,T),bool)
    for k in GATES:
        gates &= m[k]==1
    terminal=m["lm2_terminal"]==1
    trunc=m["truncation"]==1
    boundary=(m["discount"]==0)
    mask_ok=(~(terminal&trunc))&(boundary==(terminal|trunc))
    gates &= mask_ok & (m["terrain_valid"]==1)
    first=np.argwhere(~gates)
    return dict(charged_controls=CAP,all_valid=bool(gates.all()),valid_controls=int(gates.sum()),
                fault_counts={k:int(np.sum(m[k]!=1)) for k in (*GATES,"terrain_valid")},
                mask_faults=int(np.sum(~mask_ok)),first_fault=None if not len(first) else [int(x) for x in first[0]],
                true_terminals=int(terminal.sum()),truncations=int(trunc.sum()),
                reset_controls=int(boundary.sum()),pose_controls=int(np.sum(m["lm2_pose_seed"]==1)),
                command_controls=[int(np.sum(m["lm2_command_id"]==k)) for k in range(4)])


def collect_once(api,plan,slot):
    jax,jp=api["jax"],api["jp"]
    nets,params=typed_parent(api,plan)
    fresh=collector.fresh_state(jax,jp,api["optax"],api["losses"],params)
    del fresh
    terrain.record(slot/"typed_restore.json",dict(verified=True,actor_critic_normalizer_exact=True,
        normalizer_count=a.R38_NORMALIZER_COUNT,fresh_adam_count=0,optimizer_updates=0))
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and
         cfg.push_config.enable and float(cfg.action_scale)==.5,"A_ORIGINAL_CONFIG")
    cfg.push_config.enable=False
    e=binding.build(rt.ROOT,cfg,plan["geometry"])
    inv=abi.compiled_inventory(e.mj_model,plan["mechanics"])
    abi.exact_array(np.asarray(e._default_pose),np.asarray(plan["geometry"]["base_default_pose"],np.float32),"A_DEFAULT")
    terrain.record(slot/"compiled_inventory.json",inv)
    env=binding.wrap_environment(jax,jp,e)
    raw=api["ppo_raw"]
    gen=collector.held_ppo_source(raw)
    terrain.write(slot/"ppo_HELD.py",gen.encode())
    kernel=collector.make_collector(raw,jax,jp,api["acting"])
    terrain.write(slot/"collector.py",collector.collect_source(raw).encode())
    inference=api["networks"].make_inference_fn(nets)
    def run(p,s,key):
        return kernel(env,s,inference(p,deterministic=False),key,T,1024,8,N)
    # Separate seed; actual pinned stochastic generate_unroll and exact shape.
    reset_key,roll_key=jax.random.split(jax.random.PRNGKey(a.PREFLIGHT_SEED))
    keys=jax.random.split(reset_key,N)
    init=jax.jit(env.reset)(keys)
    jax.block_until_ready(init)
    abi.check_observation(jax.device_get(init.obs),np.asarray(init.info["command"]))
    valid=np.asarray(init.info["lm2_valid"])
    need(valid.shape==(N,) and np.all(valid==1) and np.all(np.asarray(init.info["steps"])==0)
         and np.all(np.asarray(init.info["truncation"])==0),"A_RESET_GATE")
    pose=np.asarray(init.info["lm2_pose_seed"])
    comm=np.asarray(init.info["lm2_command_id"])
    need(np.any(pose==0) and np.any(pose==1) and set(comm)==set(range(4)),"A_RESET_EXPOSURE")
    terrain.record(slot/"reset.json",dict(lanes=N,valid=N,pose_lanes=int(pose.sum()),
        command_lanes=[int(np.sum(comm==i)) for i in range(4)]))
    compiled=jax.jit(run).lower(params,init,roll_key).compile()
    terrain.record(slot/"dispatch.json",dict(schema=SCHEMA,charged_controls=CAP,
        environments=N,unroll=T,optimizer_updates=0,training_transitions=0))
    print("LM2_A_PREFLIGHT_DISPATCH="+str(CAP),flush=True)
    end,data=compiled(params,init,roll_key)
    jax.block_until_ready((end,data))
    need(data.discount.shape==(N,T) and data.action.shape==(N,T,29)
         and data.observation["state"].shape==(N,T,103)
         and data.observation["privileged_state"].shape==(N,T,216),"A_COLLECT_ABI")
    # Check all leaves on-device, then copy only compact masks and reductions.
    def summary(d):
        extra=d.extras["state_extras"]
        finite=binding.finite_tree(jax,jp,d)
        reward_ok=jp.all(jp.abs(d.reward-(extra["lm2_native_reward"]+extra["lm2_delta"]))<=2e-6)
        values={k:jp.stack((jp.min(extra[k]),jp.mean(extra[k]),jp.max(extra[k]))) for k in METRICS}
        return finite,reward_ok,values
    finite,reward_ok,values=jax.device_get(jax.jit(summary)(data))
    extra=data.extras["state_extras"]
    masks={k:np.asarray(data.discount if k=="discount" else extra[k]) for k in MASKS}
    # Preserve original float values to detect NaNs/non-binary masks in replay.
    replay=reduce_masks(masks)
    stream=io.BytesIO()
    np.savez_compressed(stream,**{k:v.astype(np.uint8) for k,v in masks.items()})
    mask_receipt=terrain.write(slot/"rollout_masks.npz",stream.getvalue())
    summaries={k:[float(x) if np.isfinite(x) else None for x in v] for k,v in values.items()}
    status="COMPLETE_PREFLIGHT" if replay["all_valid"] and bool(finite) and bool(reward_ok) else "STOP_TECHNICAL"
    # No updated optimizer, normalizer or weights written to disk.
    result=dict(status=status,mask_receipt=mask_receipt,rollout=replay,all_transition_leaves_finite=bool(finite),
                reward_identity=bool(reward_ok),metrics_min_mean_max=summaries,
                optimizer_updates=0,training_transitions=0,ppo_authorized=False,scientific_acceptance=False)
    terrain.record(slot/"preflight.json",result)
    terrain.record(slot/"worker_complete.json",dict(status=status,preflight=terrain.receipt(slot/"preflight.json"),
        optimizer_updates=0,training_transitions=0))


def worker(slot,token):
    rt.assert_host()
    need(slot==SLOT and slot.resolve()==slot,"A_SLOT")
    claim=json.loads((slot/"claim.json").read_bytes())
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    need(os.getppid()==claim["supervisor_pid"] and secrets.compare_digest(claim["token"],token)
         and claim["plan_sha256"]==terrain.sha(raw) and plan["source"]==source_check(plan["source"]["head"])
         and plan["schema"]==SCHEMA and plan["preflight"]==json.loads(terrain.canonical(contract()))
         and plan["runtime_authorized"] and not plan["training_authorized"] and
         plan["optimizer_updates"]==plan["training_transitions"]==0,"A_WORKER_CLAIM")
    host,hostraw,files=prior.read_lm2_host(Path(plan["lm2_host_path"]))
    need((slot/"host_plan.json").read_bytes()==hostraw and host["geometry"]==plan["geometry"]
         and all((slot/k).read_bytes()==v for k,v in files.items()) and retained_r1()==plan["prior_r1"]
         and prior.retained_prior()==plan["prior_lm2"]
         and retained_failed_preflight()==plan["prior_failed_preflight"],"A_WORKER_EVIDENCE")
    env,boot=rt.bootstrap_host(plan)
    need(boot==plan["native_bootstrap"] and all(os.environ.get(k)==env[k] for k in
         ("PYTHONPATH","JAX_PLATFORMS","XLA_PYTHON_CLIENT_PREALLOCATE","JAX_ENABLE_X64","PYTHONNOUSERSITE"))
         and os.environ.get("CUDA_VISIBLE_DEVICES")==claim["gpu_uuid"],"A_BOOT")
    rt.check_gpu(rt.gpu_sample(),claim["gpu_uuid"])
    terrain.record(slot/"worker_claim.json",dict(pid=os.getpid(),plan_sha256=claim["plan_sha256"]))
    libc=ctypes.CDLL(None,use_errno=True)
    need(libc.prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==claim["supervisor_pid"],"A_PARENT_DEATH")
    resource.setrlimit(resource.RLIMIT_FSIZE,(rt.LOG_CAP,rt.LOG_CAP))
    rt.NATIVE_AUTHORIZED=True
    sys.path.insert(0,str(rt.NVCC.parent))
    from nvcc_compat import apply
    need(Path(sys.modules["nvcc_compat"].__file__).resolve()==rt.NVCC,"A_NVCC_IMPORT")
    print("NVCC",apply(),flush=True)
    import jax
    import jax.numpy as jp
    import jaxlib
    import mujoco
    import optax
    from flax import serialization
    from brax.training import acting
    from brax.training.agents.ppo import networks,losses,train as ppo
    from brax.training.acme import running_statistics
    from mujoco_playground import locomotion
    from paper_config import ENV
    from train import build_paper_config
    need(jaxlib.__version__=="0.4.35" and mujoco.__version__=="3.2.7","A_VERSIONS")
    for name,pin in boot["origins"].items():
        if name in sys.modules:
            path=Path(sys.modules[name].__file__).resolve()
            need(str(path)==pin["path"] and terrain.sha(path.read_bytes())==pin["sha256"],"A_ORIGIN_"+name)
    need(abi.blob(Path(inspect.getfile(acting)).read_bytes())==collector.ACTING_BLOB and
         abi.blob(Path(inspect.getfile(losses)).read_bytes())==collector.LOSSES_BLOB,"A_COLLECT_PINS")
    ppo_raw=Path(inspect.getfile(ppo.train)).read_bytes()
    need(terrain.sha(ppo_raw)==collector.TRAIN_SHA==boot["brax_train_sha256"],"A_PPO_SOURCE")
    api=dict(jax=jax,jp=jp,serialization=serialization,networks=networks,running_statistics=running_statistics,
             locomotion=locomotion,ENV=ENV,paper=build_paper_config(),optax=optax,losses=losses,acting=acting,ppo_raw=ppo_raw)
    collect_once(api,plan,slot)


def charged(slot):
    p=slot/"dispatch.json"
    if not p.exists():return 0
    need(json.loads(p.read_bytes())==dict(schema=SCHEMA,charged_controls=CAP,environments=N,unroll=T,
         optimizer_updates=0,training_transitions=0),"A_CHARGE")
    return CAP


def replay_result(slot):
    res=json.loads((slot/"preflight.json").read_bytes())
    complete=json.loads((slot/"worker_complete.json").read_bytes())
    need(complete==dict(status=res["status"],preflight=terrain.receipt(slot/"preflight.json"),
         optimizer_updates=0,training_transitions=0) and res["mask_receipt"]==terrain.receipt(slot/"rollout_masks.npz")
         and res["optimizer_updates"]==res["training_transitions"]==0 and not res["ppo_authorized"],"A_RESULT_RECEIPT")
    with np.load(slot/"rollout_masks.npz",allow_pickle=False) as z:
        m={k:z[k] for k in z.files}
    summary=reduce_masks(m)
    need(summary==res["rollout"] and charged(slot)==CAP,"A_RESULT_REPLAY")
    good=summary["all_valid"] and res["all_transition_leaves_finite"] and res["reward_identity"]
    need(res["status"]==("COMPLETE_PREFLIGHT" if good else "STOP_TECHNICAL"),"A_RESULT_STATUS")
    return res


def supervise(host_path,head):
    plan,hostraw,files,env=admission(host_path,head)
    slot=SLOT
    need(terrain.STORAGE.resolve()==terrain.STORAGE and terrain.STORAGE.is_dir() and
         shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"A_DISK")
    need(not slot.exists() and not slot.is_symlink(),"A_SLOT_CONSUMED")
    initial=rt.gpu_sample();rt.check_gpu(initial)
    slot.mkdir(mode=0o700)
    start=time.monotonic();peak=initial["used_mib"];process=None;rc=None;error=None;result=None
    raw=terrain.canonical(plan);token=secrets.token_hex(32)
    print("LM_SLOT="+str(slot),flush=True)
    def stop_signal(signum,frame):raise InterruptedError("LM2_A_SIGNAL_"+str(signum))
    previous=signal.signal(signal.SIGTERM,stop_signal)
    try:
        terrain.write(slot/"host_plan.json",hostraw)
        for k,v in files.items():terrain.write(slot/k,v)
        terrain.write(slot/"plan.json",raw)
        terrain.record(slot/"claim.json",dict(supervisor_pid=os.getpid(),token=token,
                       plan_sha256=terrain.sha(raw),gpu_uuid=initial["uuid"]))
        def sample(stream):
            nonlocal peak
            g=rt.gpu_sample();peak=max(peak,g["used_mib"])
            stream.write(terrain.canonical(dict(elapsed_seconds=time.monotonic()-start,**g)));stream.flush()
            rt.check_gpu(g,initial["uuid"])
            need(time.monotonic()-start<rt.DEADLINE,"A_WATCHDOG")
            need(shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"A_DISK")
            need(sum(p.stat().st_size for p in slot.iterdir() if p.is_file())<=rt.OUTPUT_CAP,"A_OUTPUT_CAP")
            need((slot/"worker.log").stat().st_size<=rt.LOG_CAP,"A_LOG_CAP")
        env["CUDA_VISIBLE_DEVICES"]=initial["uuid"]
        with (slot/"worker.log").open("xb") as log,(slot/"gpu.jsonl").open("xb") as gpu:
            sample(gpu)
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_a_preflight",
                "--worker",str(slot),"--token",token],cwd=rt.ROOT,env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:
                sample(gpu);time.sleep(1)
            rc=process.wait();sample(gpu)
        need(rc==0,"A_WORKER_FAILED")
        result=replay_result(slot)
    except BaseException as exc:
        error=repr(exc)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
            except ProcessLookupError:pass
        if process is not None:rc=process.poll()
    finally:signal.signal(signal.SIGTERM,previous)
    try:n=charged(slot)
    except Exception as exc:
        n=CAP;error=error or repr(exc)
    terminal=dict(status=result["status"] if error is None else "STOP_TECHNICAL",error=error,
        worker_rc=rc,peak_sampled_gpu_mib=peak,elapsed_seconds=time.monotonic()-start,
        charged_controls=n,optimizer_updates=0,training_transitions=0,
        scientific_acceptance=False,parent_selected=None,ppo_authorized=False,plan_sha256=terrain.sha(raw))
    terrain.record(slot/"terminal.json",terminal)
    print(terrain.canonical(terminal).decode(),end="",flush=True)
    if error or terminal["status"]=="STOP_TECHNICAL":raise RuntimeError(error or "A_GATE")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-preflight",action="store_true")
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--host-plan",type=Path);parser.add_argument("--expected-head")
    parser.add_argument("--token",help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.worker:
        need(args.token is not None,"A_TOKEN");return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"A_ARGS")
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":main()
