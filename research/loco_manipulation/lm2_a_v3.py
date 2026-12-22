"""LM2-A V3 owner-approved one-use gradient preflight, no SGD/training.

Reconstruct the exact host-plan receipt before any GPU sample or slot claim.
Do not authorize the prospective training pilot.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import inspect
import io
import json
import math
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

from . import interface as abi, lm2, runtime as rt, lm2_native as prior
from . import lm2_a_binding as b, lm2_a_contract as a, lm2_a_collector as c
from . import lm2_a_eval as ev, lm2_a_ppo as ppo, lm2_a_preflight as pre
from . import lm2_a_train as train, lm2_a_v2 as v2, lm2_a_v3_objective as obj
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
RUNTIME_GO=True
PARENT="1a6d626c603488d8d65a01154ec825b738b48aea"
PARENT_TREE="73e209df0298351650783263980e6a25b639b50e"
HELD_SOURCE="1e9dd0a249e9d6c8aec5ebe7be6d0a1ba6ce5f6c"
HELD_TREE="e79dff2bae65523b74097570c0e4983cf76d3c21"
HELD_PLAN_SHA="4bf9dfa65ddcbbe5627416bce6ae22bdcceab0f020c4ed47e7b9146b5900c76d"
HELD_CONTRACT_SHA="352d20fee8fb654815f28ec25ff28dfa23039172626475f472db082a257c0e35"
HELD_TARGET_SHA="577900d6d2a1a5826e4c8a112c862ca4ea15e6c16f7881a2189ef94556101890"
SCHEMA="IARL_LM2_A_V3_GRADIENT_PREFLIGHT_ONCE_1"
SLOT=terrain.STORAGE/("iarl_lm2-a_v3_preflight_once_"+prior.HOST_SHA)
WATCHDOG=1800
CAP=ppo.CAP
FILES={"research/loco_manipulation/"+n for n in
       ("lm2_a_v3.py","test_lm2_a_v3.py","launch.sh","LM2_DESIGN.md")}
IMMUTABLE=v2.IMMUTABLE|{"research/loco_manipulation/"+n for n in
                      ("lm2_a_v2.py","lm2_a_v3_objective.py")}
V2_MANIFEST="98463f2c01fcaff32f5fdd724e34dce6f59d53ef60d8d5ef63e6e0c0d4f5ccab"
V2_PLAN_SHA="8f8ef537b90cbb74daafa17de195dfbcb61f27f619ff4932ef380d785cdab72d"
V2_TERMINAL_SHA="4f8c8d778c6128a62fc2191304f8b0fa5683ff5b6f50f71e176492c3e306f895"
V2_TRAIN_SHA="5eb1f898a9ae8426daf97ba64f330b65182412952b391584ac183a7582e88b64"
V2_SOURCE=dict(head="6dace597a152f7d46c37e62b262c9c8395da88a5",
               tree="a7c58f683f4ea5f15fad9c5fd005ca7a687c85df")
V2_CHECKPOINT_SHA="cd4ef3ed76705c8d91fe027497b6763e04f842ae389a3c96ddf9e861394d5ec9"
MATERIAL_KEYS=("branch","checkpoints","ctrl_dt","physics_dt","geometry","geometry_delta",
               "host_plan_sha256","host_python","mechanics","menagerie","native_bootstrap",
               "lm2_host_path","playground","playground_path","nominal_model",
               "prior_failed_preflight","prior_lm2","prior_r1","prior_training")


def contract(authorized=None):
    authorized=RUNTIME_GO if authorized is None else authorized
    return dict(schema=SCHEMA,preflight_controls=CAP,gradient_minibatches=1,
                diagnostic_gradient_evaluations=4,optimizer_updates=0,
                native_controls_authorized=CAP if authorized else 0,optimizer_updates_authorized=0,
                runtime_authorized=authorized,training_authorized=False,matched_eval_authorized=False,
                training_transitions=0,preflight_seed=obj.SEED,seeded_pose_probability=a.POSE_RESET_PROBABILITY,
                reset_bank="authentic mixed reset observations only; no state teleport or action overwrite",
                arm_weight=obj.ARM_WEIGHT,retention_weight=obj.RETENTION_WEIGHT,
                worst_side_mix=obj.WORST_SIDE_MIX,sensitivity_offset=obj.SENSITIVITY_OFFSET,
                reward=a.reward_revision_contract(),pilot_prospective=obj.pilot_contract(),
                parent_policy_sha256=a.R38_POLICY_SHA256,gpu_scheduling="owner_manual_no_process_probe",
                watchdog_seconds=WATCHDOG,gpu_cap_mib=rt.GPU_CAP,output_cap=terrain.OUTPUT_CAP,
                log_cap=rt.LOG_CAP,free_reserve=rt.FREE_RESERVE)


def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1","HEAD").split()==[head,HELD_SOURCE]
         and rt.git(root,"rev-parse",HELD_SOURCE+"^{tree}")==HELD_TREE
         and rt.git(root,"rev-list","--parents","-n","1",HELD_SOURCE).split()==[HELD_SOURCE,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==PARENT_TREE
         and not rt.git(root,"status","--porcelain","--untracked-files=no"),"V3_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",HELD_SOURCE,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"V3_SCOPE")
    for k in FILES|IMMUTABLE:
        f=root/k
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==
             rt.git(root,"rev-parse","HEAD:"+k),"V3_BLOB_"+k)
        if k not in FILES:
            need(rt.git(root,"rev-parse","HEAD:"+k)==rt.git(root,"rev-parse",HELD_SOURCE+":"+k),
                 "V3_IMMUTABLE_"+k)
    return dict(head=head,tree=rt.git(root,"rev-parse","HEAD^{tree}"))


def retained_v2(slot=None):
    slot=v2.SLOT if slot is None else Path(slot)
    need(slot.is_dir() and not slot.is_symlink(),"V3_V2_SLOT")
    paths=sorted(slot.iterdir())
    need(len(paths)==370 and all(p.is_file() and not p.is_symlink() for p in paths),"V3_V2_FILES")
    manifest={p.name:terrain.receipt(p) for p in paths}
    need(terrain.sha(terrain.canonical(manifest))==V2_MANIFEST
         and manifest["plan.json"]["sha256"]==V2_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==V2_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==V2_TRAIN_SHA,"V3_V2_MANIFEST")
    plan,terminal,report,done,claim,worker=(json.loads((slot/k).read_bytes()) for k in
        ("plan.json","terminal.json","training.json","worker_complete.json","claim.json","worker_claim.json"))
    held=dict(plan)
    for k in ("approved_host_plan_sha256","approved_host_source"):held.pop(k)
    held.update(source=plan["approved_host_source"],training=v2.contract(False),
                runtime_authorized=False,training_authorized=False)
    need(plan["source"]==V2_SOURCE and plan["approved_host_plan_sha256"]==v2.HELD_PLAN_SHA
         and terrain.canonical(v2.authorize_plan(held,V2_SOURCE))==(slot/"plan.json").read_bytes(),
         "V3_V2_AUTH")
    ledger=v2.replay_ledger(slot); checkpoints=v2.checkpoints(slot); review=v2.review_summary(slot)
    need(ledger["complete"] and ledger["charged_controls"]==1052576
         and ledger["optimizer_updates"]==160 and ledger["training_transitions"]==1048576
         and all(terminal[k]==val for k,val in ledger.items())
         and terminal["status"]=="COMPLETE_TRAINING" and terminal["worker_rc"]==0 and terminal["error"] is None
         and claim["plan_sha256"]==worker["plan_sha256"]==terminal["plan_sha256"]==V2_PLAN_SHA
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and report["ledger"]==ledger and report["checkpoints"]==checkpoints and report["pilot_review"]==review
         and not report["scientific_acceptance"] and report["parent_selected"] is None
         and not report["matched_eval_authorized"]
         and len(checkpoints)==1 and checkpoints[0]["label"]=="V2_4"
         and checkpoints[0]["policy"]["sha256"]==V2_CHECKPOINT_SHA
         and all(manifest[k]==v for k,v in plan["projection"].items()),"V3_V2_REPLAY")
    gates=[x["revision"]["instantaneous_gate_controls"] for x in review["collections"] if x["kind"]=="collect"]
    need(gates==[6355,0,0,0],"V3_V2_GATE_EVIDENCE")
    return dict(source=V2_SOURCE,manifest_sha256=V2_MANIFEST,files=len(paths),
                plan_sha256=V2_PLAN_SHA,terminal_sha256=V2_TERMINAL_SHA,training_sha256=V2_TRAIN_SHA,
                ledger=ledger,checkpoint=checkpoints[0],training_gate_controls=gates,
                disposition="HOLD_POSE_LEARNING"),plan


def distribution_pins(boot,checkpoints):
    # Read exact local Brax source, do not import JAX/Brax in host admission.
    base=Path(boot["origins"]["brax"]["path"]).parent
    out={}
    for rel,anchor in (("training/distribution.py","mode"),
                       ("training/agents/ppo/networks.py","make_inference_fn")):
        path=base/rel;raw=path.read_bytes();tree=ast.parse(raw)
        need(any(isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name==anchor
                 for x in ast.walk(tree)),"V3_DISTRIBUTION_API_"+rel)
        if rel.endswith("/networks.py"):
            key="brax.training.agents.ppo.networks"
            need(str(path)==checkpoints["parent_dependencies"][key]["path"]
                 and abi.blob(raw)==checkpoints["parent_dependencies"][key]["blob"],"V3_NETWORK_PIN")
        out[rel]=dict(path=str(path),bytes=len(raw),sha256=terrain.sha(raw))
    return out


def held_plan(host_path):
    rt.assert_host()
    v2_evidence,old=retained_v2()
    retained=v2.retained_evaluation()
    historical,raw,files,env=ev.admission_material(host_path,v2.EVAL_SOURCE)
    need(terrain.canonical(historical)==(ev.SLOT/"plan.json").read_bytes()
         and all(old[k]==historical[k] for k in MATERIAL_KEYS)
         and old["prior_evaluation"]==retained and old["prior_r2"]==train.retained_r2()
         and old["projection"]==v2.host_projection(historical["native_bootstrap"]),"V3_HISTORICAL_PLAN")
    geometry=historical["geometry"]
    need(geometry["joint_order"]==list(abi.JOINTS),"V3_JOINT_ORDER")
    target=obj.target_action(geometry)
    plan={k:historical[k] for k in MATERIAL_KEYS}
    plan.update(source=dict(head=HELD_SOURCE,tree=HELD_TREE),schema=SCHEMA,
                prior_evaluation=retained,prior_r2=old["prior_r2"],
                prior_v2=v2_evidence,preflight=contract(False),arm_target_action=target.tolist(),
                projection=old["projection"],
                distribution_sources=distribution_pins(historical["native_bootstrap"],historical["checkpoints"]),
                runtime_authorized=False,training_authorized=False,matched_eval_authorized=False,
                optimizer_updates=0,training_transitions=0,scientific_acceptance=False,
                parent_selected=None,pushes_disabled=True)
    rt.assert_host()
    return plan,raw,files,env


def authorize_plan(held,current):
    # Retain the exact reviewed *held* source and plan even though the new
    # source is the one-time authorization commit. No training grant.
    need(held["source"]==dict(head=HELD_SOURCE,tree=HELD_TREE)
         and held["schema"]==SCHEMA
         and terrain.canonical(held["preflight"])==terrain.canonical(contract(False))
         and terrain.sha(terrain.canonical(held["preflight"]))==HELD_CONTRACT_SHA
         and terrain.sha(terrain.canonical(held["arm_target_action"]))==HELD_TARGET_SHA
         and held["runtime_authorized"] is False and held["training_authorized"] is False
         and held["matched_eval_authorized"] is False
         and held["optimizer_updates"]==held["training_transitions"]==0,
         "V3_HELD_CONTRACT")
    need(terrain.sha(terrain.canonical(held))==HELD_PLAN_SHA,"V3_HELD_PLAN_SHA")
    return dict(held,source=current,preflight=contract(),runtime_authorized=RUNTIME_GO,
                approved_host_source=held["source"],approved_host_plan_sha256=HELD_PLAN_SHA)


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    held,raw,files,env=held_plan(host_path)
    return authorize_plan(held,current),raw,files,env


def probe_ok(metrics,finite):
    keys=("ppo_loss","arm_loss","lower_loss","combined_loss","arm_left_mse","arm_right_mse",
          "ppo_actor_grad_norm","ppo_critic_grad_norm","arm_actor_grad_norm","lower_actor_grad_norm",
          "combined_actor_grad_norm","combined_grad_norm","retention_sensitivity_loss",
          "retention_sensitivity_grad_norm","deterministic_mode_error","squash_mode_error",
          "lower_teacher_max_error","sample_approx_kl","clip_fraction","pose_rows")
    need(set(metrics)==set(keys),"V3_PROBE_SCHEMA")
    if not finite or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in metrics.values()):
        return False
    m=metrics
    return bool(0<m["pose_rows"]<ppo.B and m["pose_rows"]==int(m["pose_rows"])
                and m["arm_loss"]>0 and m["arm_actor_grad_norm"]>0
                and m["retention_sensitivity_grad_norm"]>0
                and abs(m["retention_sensitivity_loss"]-obj.SENSITIVITY_OFFSET**2)<=1e-6
                and 0<=m["lower_loss"]<=1e-10 and 0<=m["lower_actor_grad_norm"]<=1e-5
                and 0<=m["lower_teacher_max_error"]<=1e-6
                and 0<=m["deterministic_mode_error"]<=1e-6 and 0<=m["squash_mode_error"]<=1e-6
                and -1e-6<=m["sample_approx_kl"]<=1e-5 and 0<=m["clip_fraction"]<=1e-6
                and abs(m["combined_loss"]-(m["ppo_loss"]+m["arm_loss"]+m["lower_loss"]))<=2e-5
                and all(m[k]>=0 for k in keys if k.endswith("_norm") or k.endswith("_mse")))


def anchor_check(slot,record,metrics,plan,collection):
    need(record["name"]=="anchor_probe.npz" and record["bytes"]<=rt.LOG_CAP,"V3_ANCHOR_NAME")
    raw=terrain.read_pinned(slot/record["name"],record)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        need(set(z.files)=={"indices","mode","pose","target"},"V3_ANCHOR_KEYS")
        idx,mode,pose,target=(z[k] for k in ("indices","mode","pose","target"))
    need(idx.shape==(ppo.B,) and idx.dtype==np.int32 and len(np.unique(idx))==ppo.B
         and np.all((idx>=0)&(idx<ppo.N)) and mode.shape==(ppo.B,29) and mode.dtype==np.float32
         and pose.shape==(ppo.B,) and pose.dtype==np.uint8 and np.all((pose==0)|(pose==1))
         and target.shape==(14,) and target.dtype==np.float32
         and np.isfinite(mode).all() and np.all(np.abs(mode)<=1.000001)
         and np.array_equal(target,np.asarray(plan["arm_target_action"],np.float32)),"V3_ANCHOR_ABI")
    with np.load(slot/collection["mask"]["name"],allow_pickle=False) as z:
        need(np.array_equal(pose,z["lm2_pose_seed"][idx,0]),"V3_ANCHOR_POSE")
    loss,side=obj.arm_loss(np,mode,target,pose.astype(np.float32))
    return bool(int(pose.sum())==metrics["pose_rows"]
                and np.allclose([obj.ARM_WEIGHT*loss,side[0],side[1]],
                    [metrics["arm_loss"],metrics["arm_left_mse"],metrics["arm_right_mse"]],rtol=1e-5,atol=1e-6))


def dispatch_record():
    return dict(schema=SCHEMA,charged_controls=CAP,environments=ppo.N,
                unroll=ppo.T,optimizer_updates=0,training_transitions=0)


def charged(slot):
    p=slot/"dispatch.json"
    if not p.exists():return 0
    need(json.loads(p.read_bytes())==dispatch_record(),"V3_CHARGE")
    return CAP


def replay_result(slot):
    res=json.loads((slot/"preflight.json").read_bytes())
    plan=json.loads((slot/"plan.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    need(done==dict(status=res["status"],preflight=terrain.receipt(slot/"preflight.json"),
                   optimizer_updates=0,training_transitions=0)
         and charged(slot)==CAP and res["optimizer_updates"]==res["training_transitions"]==0
         and not res["ppo_authorized"] and not res["scientific_acceptance"],"V3_RESULT_RECEIPT")
    good=v2.replay_collection(slot,dict(index=0,kind="collect"),res["collection"])
    need(res["status"]==("COMPLETE_PREFLIGHT" if good and res["gradient_ok"] else "STOP_TECHNICAL"),
         "V3_RESULT_STATUS")
    if res["gradient_ok"]:
        need(probe_ok(res["gradient"],res["gradient_finite"]) and
             anchor_check(slot,res["anchor"],res["gradient"],plan,res["collection"]),"V3_GRAD_REPLAY")
        need(json.loads((slot/"gradient_dispatch.json").read_bytes())==
             dict(minibatches=1,gradient_evaluations=4,optimizer_updates=0),"V3_GRAD_CHARGE")
    return res


def collect_and_probe(api,plan,slot):
    need(rt.NATIVE_AUTHORIZED and plan["runtime_authorized"] and not plan["training_authorized"]
         and plan["preflight"]["native_controls_authorized"]==CAP
         and plan["preflight"]["optimizer_updates_authorized"]==0,"V3_PREFLIGHT_AUTH")
    jax,jp=api["jax"],api["jp"]
    nets,original=pre.typed_parent(api,plan)
    norm,actor,critic=original
    params=api["losses"].PPONetworkParams(policy=actor,value=critic)
    fresh=c.fresh_state(jax,jp,api["optax"],api["losses"],original)
    terrain.record(slot/"typed_restore.json",dict(actor_critic_normalizer_exact=True,
        normalizer_count=a.R38_NORMALIZER_COUNT,adam=0,optimizer_updates=0))
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"]
         and cfg.push_config.enable and float(cfg.action_scale)==.5,"V3_ORIGINAL_CONFIG")
    cfg.push_config.enable=False
    native=b.build(rt.ROOT,cfg,plan["geometry"],reward_profile=a.REWARD_PROFILE_HELD)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    abi.exact_array(np.asarray(native._default_pose),np.asarray(plan["geometry"]["base_default_pose"],np.float32),"V3_DEFAULT")
    need(terrain.sha(terrain.canonical(inv))==plan["prior_r2"]["pins"]["compiled_inventory.json"]["sha256"],
         "V3_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    env=b.wrap_environment(jax,jp,native)
    raw=api["ppo_raw"]
    projection={"collector.py":c.collect_source(raw,reward_profile=a.REWARD_PROFILE_HELD).encode(),
                "ppo_HELD.py":c.held_ppo_source(raw,reward_profile=a.REWARD_PROFILE_HELD).encode()}
    need({k:dict(bytes=len(v),sha256=terrain.sha(v)) for k,v in projection.items()}==plan["projection"],
         "V3_PROJECTION")
    for k,v in projection.items():terrain.write(slot/k,v)
    kernel=c.make_collector(raw,jax,jp,api["acting"],reward_profile=a.REWARD_PROFILE_HELD)
    inference=api["networks"].make_inference_fn(nets)
    def run(policy_params,s,key):
        return kernel(env,s,inference(policy_params,deterministic=False),key,ppo.T,ppo.B,ppo.M,ppo.N)
    keys=jax.random.split(jax.random.PRNGKey(obj.SEED),4)
    init=jax.jit(env.reset)(jax.random.split(keys[0],ppo.N))
    terrain.record(slot/"reset.json",ppo.validate_reset(api,init))
    anchor_obs=init.obs;pose_seed=init.info["lm2_pose_seed"]
    compiled=jax.jit(run).lower(original,init,keys[1]).compile()
    terrain.record(slot/"dispatch.json",dispatch_record())
    end,data=compiled(original,init,keys[1]);jax.block_until_ready((end,data))
    need(all(bool(jax.device_get(jp.all(data.observation[k][:,0]==anchor_obs[k]))) for k in abi.OBS)
         and bool(jax.device_get(jp.all(data.extras["state_extras"]["lm2_pose_seed"][:,0]==pose_seed))),
         "V3_ANCHOR_PRESTATE")
    del init,end,compiled
    @jax.jit
    def summary(data):
        extra=data.extras["state_extras"]
        finite=b.finite_tree(jax,jp,data)
        reward_ok=b.revision_reward_ok(jp,extra,data.reward)
        values={k:jp.stack((jp.min(extra[k]),jp.mean(extra[k]),jp.max(extra[k])))
                for k in pre.METRICS+b.REVISION_FIELDS}
        return finite,reward_ok,values
    good,report=ppo.audit_collection(api,{"summary":summary},data,ppo.N,ppo.T,slot,0,
                                      reward_profile=a.REWARD_PROFILE_HELD,revision_audit=v2.audit_reward)
    res=dict(collection=report,gradient_ok=False,gradient=None,gradient_finite=False,anchor=None,
             optimizer_updates=0,training_transitions=0,ppo_authorized=False,scientific_acceptance=False)
    if good:
        idx=jax.random.permutation(keys[2],ppo.N)[:ppo.B].astype(jp.int32)
        anchor_obs=jax.tree_util.tree_map(lambda x:x[idx],anchor_obs)
        pose=pose_seed[idx].astype(jp.float32)
        batch=jax.tree_util.tree_map(lambda x:x[idx],ppo.loss_only_data(data))
        del data
        target=jp.asarray(plan["arm_target_action"],jp.float32)
        probe=obj.probe_kernel(api,nets,norm,actor)
        compiled=probe.lower(params,norm,batch,anchor_obs,pose,target,keys[3]).compile()
        terrain.record(slot/"gradient_dispatch.json",dict(minibatches=1,gradient_evaluations=4,optimizer_updates=0))
        metrics,finite,mode=jax.device_get(compiled(params,norm,batch,anchor_obs,pose,target,keys[3]))
        # Scalar JSON refuses NaN; retain failure explicitly rather than serializing NaN.
        metrics={k:float(x) if np.isfinite(x) else None for k,x in metrics.items()}
        out=io.BytesIO()
        np.savez_compressed(out,indices=np.asarray(idx,np.int32),mode=np.asarray(mode,np.float32),
                            pose=np.asarray(pose,np.uint8),target=np.asarray(target,np.float32))
        record=dict(name="anchor_probe.npz",**terrain.write(slot/"anchor_probe.npz",out.getvalue()))
        grad_ok=probe_ok(metrics,bool(finite))
        if grad_ok:grad_ok=anchor_check(slot,record,metrics,plan,report)
        need(int(jax.device_get(ppo.adam_counter(api,fresh)))==0
             and float(jax.device_get(norm.count))==a.R38_NORMALIZER_COUNT,"V3_ZERO_UPDATE")
        res.update(gradient=metrics,gradient_finite=bool(finite),gradient_ok=bool(grad_ok),anchor=record)
    res["status"]="COMPLETE_PREFLIGHT" if good and res["gradient_ok"] else "STOP_TECHNICAL"
    terrain.record(slot/"preflight.json",res)
    terrain.record(slot/"worker_complete.json",dict(status=res["status"],preflight=terrain.receipt(slot/"preflight.json"),
                                                    optimizer_updates=0,training_transitions=0))


def worker(slot,token):
    need(RUNTIME_GO,"V3_RUNTIME_HOLD")
    rt.assert_host()
    need(slot==SLOT and slot.resolve()==slot,"V3_SLOT")
    claim=json.loads((slot/"claim.json").read_bytes());raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    need(os.getppid()==claim["supervisor_pid"] and secrets.compare_digest(claim["token"],token)
         and claim["plan_sha256"]==terrain.sha(raw) and not plan["training_authorized"]
         and plan["runtime_authorized"] and plan["preflight"]["native_controls_authorized"]==CAP
         and plan["preflight"]["optimizer_updates_authorized"]==0,"V3_CLAIM")
    expected,host,files,env=admission(Path(plan["lm2_host_path"]),plan["source"]["head"])
    need(raw==terrain.canonical(expected) and (slot/"host_plan.json").read_bytes()==host
         and all((slot/k).read_bytes()==v for k,v in files.items()),"V3_WORKER_ADMISSION")
    need(all(os.environ.get(k)==env[k] for k in ("PYTHONPATH","JAX_PLATFORMS","XLA_PYTHON_CLIENT_PREALLOCATE",
         "JAX_ENABLE_X64","PYTHONNOUSERSITE")) and os.environ.get("CUDA_VISIBLE_DEVICES")==claim["gpu_uuid"],"V3_ENV")
    libc=ctypes.CDLL(None,use_errno=True)
    need(libc.prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==claim["supervisor_pid"],"V3_PARENT_DEATH")
    rt.check_gpu(rt.gpu_sample(),claim["gpu_uuid"])
    terrain.record(slot/"worker_claim.json",dict(pid=os.getpid(),plan_sha256=claim["plan_sha256"]))
    resource.setrlimit(resource.RLIMIT_FSIZE,(rt.LOG_CAP,rt.LOG_CAP))
    rt.NATIVE_AUTHORIZED=True
    sys.path.insert(0,str(rt.NVCC.parent))
    from nvcc_compat import apply
    need(Path(sys.modules["nvcc_compat"].__file__).resolve()==rt.NVCC,"V3_NVCC")
    print("NVCC",apply(),flush=True)
    import jax
    import jax.numpy as jp
    import jaxlib
    import mujoco
    import optax
    from flax import serialization
    from brax.training import acting,gradients
    from brax.training.agents.ppo import networks,losses,train
    from brax.training.acme import running_statistics
    from mujoco_playground import locomotion
    from paper_config import ENV
    from train import build_paper_config
    need(jaxlib.__version__=="0.4.35" and mujoco.__version__=="3.2.7","V3_VERSIONS")
    for name,pin in plan["native_bootstrap"]["origins"].items():
        if name in sys.modules:
            path=Path(sys.modules[name].__file__).resolve()
            need(str(path)==pin["path"] and terrain.sha(path.read_bytes())==pin["sha256"],"V3_ORIGIN_"+name)
    c=pre.collector
    need(abi.blob(Path(inspect.getfile(acting)).read_bytes())==c.ACTING_BLOB
         and abi.blob(Path(inspect.getfile(losses)).read_bytes())==c.LOSSES_BLOB
         and terrain.sha(Path(inspect.getfile(gradients)).read_bytes())==ppo.GRAD_SHA
         and terrain.sha(Path(inspect.getfile(running_statistics)).read_bytes())==ppo.STATS_SHA,"V3_DEP_PIN")
    api=dict(jax=jax,jp=jp,serialization=serialization,networks=networks,running_statistics=running_statistics,
             locomotion=locomotion,ENV=ENV,paper=build_paper_config(),optax=optax,losses=losses,acting=acting,
             gradients=gradients,ppo_raw=Path(inspect.getfile(train.train)).read_bytes())
    from brax.training import distribution
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",networks)):
        path=Path(inspect.getfile(mod)).resolve()
        pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},
             "V3_WORKER_DISTRIBUTION")
    collect_and_probe(api,plan,slot)

def supervise(host_path,head):
    need(RUNTIME_GO,"V3_RUNTIME_HOLD")
    plan,hostraw,files,env=admission(host_path,head)
    need(plan["runtime_authorized"] and not plan["training_authorized"]
         and plan["preflight"]["native_controls_authorized"]==CAP
         and plan["preflight"]["optimizer_updates_authorized"]==0,"V3_AUTH")
    slot=SLOT
    need(terrain.STORAGE.resolve()==terrain.STORAGE and terrain.STORAGE.is_dir() and
         shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"V3_DISK")
    need(not slot.exists() and not slot.is_symlink(),"V3_SLOT_CONSUMED")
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
            need(time.monotonic()-start<WATCHDOG,"V3_WATCHDOG")
            need(shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"V3_DISK")
            need(sum(p.stat().st_size for p in slot.iterdir() if p.is_file())<=terrain.OUTPUT_CAP,"V3_OUTPUT_CAP")
            need((slot/"worker.log").stat().st_size<=rt.LOG_CAP,"V3_LOG_CAP")
        env["CUDA_VISIBLE_DEVICES"]=initial["uuid"]
        with (slot/"worker.log").open("xb") as log,(slot/"gpu.jsonl").open("xb") as gpu:
            sample(gpu)
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_a_v3",
                "--worker",str(slot),"--token",token],cwd=rt.ROOT,env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:
                sample(gpu);time.sleep(1)
            rc=process.wait();sample(gpu)
        need(rc==0,"V3_WORKER_FAILED")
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
    if error or terminal["status"]=="STOP_TECHNICAL":raise RuntimeError(error or "V3_GATE")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true")
    group.add_argument("--run-preflight",action="store_true")
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--host-plan",type=Path);parser.add_argument("--expected-head")
    parser.add_argument("--token",help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.worker is not None:
        need(args.token is not None,"V3_TOKEN")
        return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"V3_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(status="HOST_V3_PREFLIGHT_PLAN_COMPLETE",source=plan["source"],
              plan_sha256=terrain.sha(terrain.canonical(plan)),
              approved_host_plan_sha256=plan["approved_host_plan_sha256"],contract=contract(),
              arm_target_action=plan["arm_target_action"],native_controls=0,optimizer_updates=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":
    main()
