"""LM2-A V3 one-use PPO pilot following owner conditional GO and verified
native gradient preflight. Admission is host-only; no automatic continuation.
"""
from __future__ import annotations

import argparse
import ctypes
import inspect
import io
import json
import math
import os
from pathlib import Path
import resource
import secrets
import signal
import sys

import numpy as np

from . import interface as abi, lm2, runtime as rt, lm2_native as prior
from . import lm2_a_contract as a, lm2_a_preflight as pre, lm2_a_ppo as ppo
from . import lm2_a_v2 as v2, lm2_a_v3 as v3, lm2_a_v3_objective as obj
from . import lm2_a_train as train, lm2_a_v3_fit as fit
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
RUNTIME_GO=True
WORKER_MODULE="research.loco_manipulation.lm2_a_v3_pilot"
PARENT="80b1ed6a07cb74514ed2a1ee8df7954d8e393fb2"
PARENT_TREE="2a8fd86871f983818cee6398576011e4c193ae7a"
PREFLIGHT_SOURCE=dict(head=PARENT,tree=PARENT_TREE)
PREFLIGHT_MANIFEST="86f578dc4c8461031f4f81f8695b84eca374a6c82415408d5f3cd4ac3fa82d75"
PREFLIGHT_PLAN="e073a56137aa98eb5e517695d50af3aff90c87507eb428534da9b6494f59a620"
PREFLIGHT_TERMINAL="94db75d4e6945cd0b861923f71061317cc6b0b96d6c4aebbdec0df175477300f"
PREFLIGHT_REPORT="0f9c7912cba5c74276a44efc2e4d2260000b4c67d4728992596572cca234fc49"
SCHEMA="IARL_LM2_A_V3_PPO_PILOT_ONCE_1"
SLOT=terrain.STORAGE/("iarl_lm2-a_v3_pilot_once_"+prior.HOST_SHA)
WATCHDOG=1800
PHYSICAL=obj.ROLLOUTS*ppo.CAP+2*ppo.EVAL_N*ppo.EVAL_T
ATTEMPTS=obj.ROLLOUTS*fit.PER_ROLLOUT
FILES={"research/loco_manipulation/"+n for n in
       ("lm2_a_v3_pilot.py","lm2_a_v3_fit.py","test_lm2_a_v3_pilot.py","launch.sh","LM2_DESIGN.md")}
IMMUTABLE=v3.IMMUTABLE|{"research/loco_manipulation/"+n for n in
                         ("lm2_a_v3.py","lm2_a_preflight.py","lm2_native.py","interface.py","runtime.py")}


def contract(authorized=None):
    authorized=RUNTIME_GO if authorized is None else authorized
    return dict(obj.pilot_contract(),schema=SCHEMA,
                native_controls_authorized=PHYSICAL if authorized else 0,
                optimizer_updates_authorized=ATTEMPTS if authorized else 0,
                charged_controls_cap=PHYSICAL,training_authorized=authorized,runtime_authorized=authorized,
                reward=a.reward_revision_contract(),arm_weight=obj.ARM_WEIGHT,retention_weight=obj.RETENTION_WEIGHT,
                worst_side_mix=obj.WORST_SIDE_MIX,watchdog_seconds=WATCHDOG,
                gpu_scheduling="owner_manual_no_process_probe",gpu_cap_mib=rt.GPU_CAP,
                output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,free_reserve=rt.FREE_RESERVE)


def source_check(head):
    r=rt.ROOT
    need(rt.git(r,"symbolic-ref","--short","HEAD")==rt.BRANCH and rt.git(r,"rev-parse","HEAD")==head
         and rt.git(r,"rev-list","--parents","-n","1","HEAD").split()==[head,PARENT]
         and rt.git(r,"rev-parse",PARENT+"^{tree}")==PARENT_TREE
         and not rt.git(r,"status","--porcelain","--untracked-files=no"),"V3_PILOT_SOURCE")
    changed=set(rt.git(r,"diff","--name-only",PARENT,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"V3_PILOT_SCOPE")
    for name in FILES|IMMUTABLE:
        f=r/name;blob=rt.git(r,"rev-parse","HEAD:"+name)
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==blob,"V3_PILOT_BLOB_"+name)
        if name not in FILES:need(blob==rt.git(r,"rev-parse",PARENT+":"+name),"V3_PILOT_IMMUTABLE")
    return dict(head=head,tree=rt.git(r,"rev-parse","HEAD^{tree}"))


def retained_preflight(slot=None):
    slot=v3.SLOT if slot is None else Path(slot)
    need(slot.is_dir() and not slot.is_symlink(),"V3_PILOT_PREFLIGHT_SLOT")
    paths=sorted(slot.iterdir())
    need(len(paths)==22 and all(p.is_file() and not p.is_symlink() for p in paths),"V3_PILOT_PREFLIGHT_FILES")
    manifest={p.name:terrain.receipt(p) for p in paths}
    need(terrain.sha(terrain.canonical(manifest))==PREFLIGHT_MANIFEST
         and manifest["plan.json"]["sha256"]==PREFLIGHT_PLAN
         and manifest["terminal.json"]["sha256"]==PREFLIGHT_TERMINAL
         and manifest["preflight.json"]["sha256"]==PREFLIGHT_REPORT,"V3_PILOT_PREFLIGHT_MANIFEST")
    plan,terminal,claim,worker,typed=(json.loads((slot/k).read_bytes()) for k in
        ("plan.json","terminal.json","claim.json","worker_claim.json","typed_restore.json"))
    held=dict(plan)
    for key in ("approved_host_source","approved_host_plan_sha256"):held.pop(key)
    held.update(source=plan["approved_host_source"],preflight=v3.contract(False),runtime_authorized=False)
    need(plan["source"]==PREFLIGHT_SOURCE and terrain.canonical(v3.authorize_plan(held,PREFLIGHT_SOURCE))==
         (slot/"plan.json").read_bytes(),"V3_PILOT_PREFLIGHT_AUTH")
    result=v3.replay_result(slot)
    need(result["status"]=="COMPLETE_PREFLIGHT" and result["gradient_ok"] and result["gradient_finite"]
         and terminal["status"]=="COMPLETE_PREFLIGHT" and terminal["worker_rc"]==0 and terminal["error"] is None
         and terminal["charged_controls"]==ppo.CAP and terminal["optimizer_updates"]==terminal["training_transitions"]==0
         and terminal["parent_selected"] is None and not terminal["scientific_acceptance"] and not terminal["ppo_authorized"]
         and claim["plan_sha256"]==worker["plan_sha256"]==terminal["plan_sha256"]==PREFLIGHT_PLAN
         and typed==dict(actor_critic_normalizer_exact=True,adam=0,normalizer_count=a.R38_NORMALIZER_COUNT,optimizer_updates=0)
         and all(manifest[k]==val for k,val in plan["projection"].items())
         and manifest["host_plan.json"]["sha256"]==prior.HOST_SHA,"V3_PILOT_PREFLIGHT_REPLAY")
    samples=[json.loads(x) for x in (slot/"gpu.jsonl").read_text().splitlines()]
    need(samples and all(x["uuid"]==claim["gpu_uuid"] for x in samples)
         and max(x["used_mib"] for x in samples)==terminal["peak_sampled_gpu_mib"]
         and terminal["peak_sampled_gpu_mib"]<rt.GPU_CAP and terminal["elapsed_seconds"]<v3.WATCHDOG,
         "V3_PILOT_PREFLIGHT_GPU")
    return dict(source=PREFLIGHT_SOURCE,files=len(paths),manifest_sha256=PREFLIGHT_MANIFEST,
                plan_sha256=PREFLIGHT_PLAN,report_sha256=PREFLIGHT_REPORT,terminal_sha256=PREFLIGHT_TERMINAL,
                charged_controls=ppo.CAP,optimizer_updates=0,gradient=result["gradient"],gradient_ok=True,
                disposition="PASS_NATIVE_GRADIENT_PREFLIGHT"),plan


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    evidence,old=retained_preflight()
    held,raw,files,env=v3.held_plan(host_path)
    # Entire old native plan must be regenerated, not just its public
    # contract. Every model, geometry, reward and dependency remains pinned.
    need(terrain.canonical(v3.authorize_plan(held,PREFLIGHT_SOURCE))==terrain.canonical(old)
         and terrain.sha(terrain.canonical(old))==PREFLIGHT_PLAN
         and evidence["gradient_ok"],"V3_PILOT_HISTORICAL_PLAN")
    need(RUNTIME_GO,"V3_PILOT_HOLD")
    plan=dict(old)
    for key in ("preflight","approved_host_source","approved_host_plan_sha256"):plan.pop(key)
    plan.update(source=current,schema=SCHEMA,prior_v3_preflight=evidence,
                approved_preflight_plan_sha256=PREFLIGHT_PLAN,training=contract(),
                runtime_authorized=True,training_authorized=True,matched_eval_authorized=False,
                scientific_acceptance=False,parent_selected=None,optimizer_updates=0,training_transitions=0)
    rt.assert_host()
    return plan,raw,files,env


def schedule():
    rows=[r for r in train.schedule(checkpoint_rollouts=(obj.ROLLOUTS,))
          if r["kind"]!="sgd" or r["pass_id"]<obj.PASSES]
    return [dict(r,index=i) for i,r in enumerate(rows)]


class Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,schedule())


def replay_sgd(report):
    need(fit.update_allowed(report["loss"],report["grad_norm"],True,report["learning_rate"]),"V3_PILOT_SGD_REPLAY")


def replay_lr(slot):
    """Replay LR and per-pass mean KL from the actual successful event rows."""
    lr=obj.INITIAL_LR;values=[];records=[];expected=set()
    for r in schedule():
        if r["kind"]!="sgd":continue
        q=train.evpath(slot,r["index"],"result")
        if not q.exists():break
        d=json.loads(q.read_bytes());m=d["report"]
        need(m["learning_rate"]==lr,"V3_PILOT_LR_REPLAY")
        if not d["ok"]:break
        values.append(m["loss"]["diagnostic_approx_kl"])
        if r["minibatch"]==ppo.M-1:
            mean=float(np.mean(values));nxt=obj.next_lr(lr,mean)
            rec=dict(rollout=r["rollout"],pass_id=r["pass_id"],mean_kl=mean,learning_rate=lr,next_learning_rate=nxt)
            name=f'lr_{r["rollout"]:02d}_{r["pass_id"]}.json';p=slot/name
            # Crash after the final update but before writing LR: tolerated
            # only for incomplete runs; no next epoch can be dispatched.
            if not p.exists():
                need(not train.evpath(slot,r["index"]+1,"dispatch").exists(),"V3_PILOT_LR_GAP")
                break
            need(rec==json.loads(p.read_bytes()),"V3_PILOT_LR_RECEIPT")
            expected.add(name);records.append(rec);lr=nxt;values=[]
    need({p.name for p in slot.glob("lr_*.json")}==expected,"V3_PILOT_LR_FILES")
    return records,lr


def replay_ledger(slot):
    got=train.replay_ledger(slot,rows=schedule(),physical=PHYSICAL,attempts=ATTEMPTS,
                            collection_replay=v2.replay_collection,sgd_replay=replay_sgd)
    records,_=replay_lr(slot)
    if got["complete"]:
        need(len(records)==obj.ROLLOUTS*obj.PASSES and not (slot/"gradient_stop.json").exists(),"V3_PILOT_LR_COMPLETE")
        expected={f"reward_{r['index']:04d}_{part}.npz" for r in schedule() if r["kind"]!="sgd" for part in ("raw","parts")}
        need({p.name for p in slot.glob("reward_*.npz")}==expected,"V3_PILOT_REWARD_FILES")
    return got


def checkpoints(slot):
    record=json.loads((slot/"checkpoint_V3_4.json").read_bytes())
    steps=obj.ROLLOUTS*ppo.CAP;count=a.R38_NORMALIZER_COUNT+steps
    epochs,lr=replay_lr(slot)
    need(len(epochs)==obj.ROLLOUTS*obj.PASSES and record["label"]=="V3_4"
         and record["rollout"]==obj.ROLLOUTS and record["training_transitions"]==steps
         and record["adam"]==ATTEMPTS and record["normalizer_count"]==count
         and record["reset_boundary"] is True and record["resume_authorized"] is False
         and record["learning_rate"]==lr,"V3_PILOT_CHECKPOINT")
    payload={}
    for kind in ("policy","fullstate"):
        rec=record[kind];name=f"{kind}_V3_4.msgpack"
        need(rec["name"]==name and rec["bytes"]<=rt.LOG_CAP,"V3_PILOT_CHECKPOINT_NAME")
        payload[kind]=terrain.read_pinned(slot/name,rec)
    parts=rt.policy_schema(payload["policy"],count)
    rt.fullstate_policy(payload["fullstate"],parts,steps)
    state=rt._unpack(payload["fullstate"])
    def counters(x):
        if not isinstance(x,dict):return []
        return ([int(np.asarray(x["count"]))] if {"count","mu","nu"}<=set(x) else
                [v for child in x.values() for v in counters(child)])
    need(counters(state["training_state"]["optimizer_state"])==[ATTEMPTS]
         and state["learning_rate"]==lr,"V3_PILOT_CHECKPOINT_ADAM")
    return [record]


def review_summary(slot):
    plan=json.loads((slot/"plan.json").read_bytes())
    bank=json.loads((slot/"anchor_bank.json").read_bytes())
    _,pose,target=fit.read_anchor(slot,bank,plan["arm_target_action"])
    first=next(r for r in schedule() if r["kind"]=="collect")
    verified=json.loads((slot/"anchor_verified.json").read_bytes())
    need(verified==dict(event=first["index"],bank=bank,first_prestate_exact=True),"V3_PILOT_ANCHOR_VERIFIED")
    first_result=json.loads(train.evpath(slot,first["index"],"result").read_bytes())["report"]
    with np.load(slot/first_result["mask"]["name"],allow_pickle=False) as z:
        need(np.array_equal(pose,z["lm2_pose_seed"][:,0]),"V3_PILOT_ANCHOR_POSE")
    initial=json.loads((slot/"reset_00.json").read_bytes())
    need(initial["pose_lanes"]==int(pose.sum()),"V3_PILOT_ANCHOR_RESET")
    anchor=[fit.replay_anchor_review(slot,i,pose,target) for i in range(obj.ROLLOUTS+1)]
    permutations={}
    for rollout in range(1,obj.ROLLOUTS+1):
        for pass_id in range(obj.PASSES):
            stem=f"permutation_{rollout:02d}_{pass_id}"
            rec=json.loads((slot/(stem+".json")).read_bytes())
            need(rec["name"]==stem+".npz" and rec["bytes"]<=rt.LOG_CAP,"V3_PILOT_PERM_NAME")
            with np.load(io.BytesIO(terrain.read_pinned(slot/rec["name"],rec)),allow_pickle=False) as z:
                need(z.files==["indices"] and fit.permutation_ok(z["indices"]),"V3_PILOT_PERM_REPLAY")
                permutations[rollout,pass_id]=z["indices"]
    collections=[];sgd=[]
    for r in schedule():
        res=json.loads(train.evpath(slot,r["index"],"result").read_bytes())
        need(res["ok"],"V3_PILOT_REVIEW_INCOMPLETE")
        if r["kind"]=="sgd":
            ids=permutations[r["rollout"],r["pass_id"]][r["minibatch"]]
            need(res["report"]["loss"]["pose_rows"]==int(pose[ids].sum()),"V3_PILOT_POSE_ROWS")
            sgd.append(res["report"])
        else:collections.append(dict(kind=r["kind"],rollout=r["rollout"],revision=res["report"]["revision"]["summary"]))
    metrics={name: [m["loss"][name] for m in sgd] for name in fit.AUX_KEYS}
    metrics["grad_norm"]=[m["grad_norm"] for m in sgd]
    return dict(internal_evaluation_matched=False,scientific_acceptance=False,collections=collections,
                anchor_bank=bank,anchor_reviews=anchor,lr_epochs=replay_lr(slot)[0],
                optimizer_diagnostics={name:dict(count=len(v),minimum=float(np.min(v)),maximum=float(np.max(v)),
                    median=float(np.median(v)),mean=float(np.mean(v))) for name,v in metrics.items()})


def supervise(host_path,head):
    need(RUNTIME_GO and contract()["training_authorized"],"V3_PILOT_HOLD")
    return train.supervise(host_path,head,route=sys.modules[__name__])

def worker(slot,token):
    route=sys.modules[__name__]
    need(route.RUNTIME_GO,"PPO_RUNTIME_HOLD")
    rt.assert_host()
    need(slot==route.SLOT and slot.resolve()==slot,"PPO_SLOT")
    claim=json.loads((slot/"claim.json").read_bytes());raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    need(os.getppid()==claim["supervisor_pid"] and secrets.compare_digest(claim["token"],token)
         and claim["plan_sha256"]==terrain.sha(raw) and plan["training_authorized"]
         and plan["runtime_authorized"],"PPO_CLAIM")
    expected,host,files,env=route.admission(Path(plan["lm2_host_path"]),plan["source"]["head"])
    need(raw==terrain.canonical(expected) and (slot/"host_plan.json").read_bytes()==host
         and all((slot/k).read_bytes()==v for k,v in files.items()),"PPO_WORKER_ADMISSION")
    need(all(os.environ.get(k)==env[k] for k in ("PYTHONPATH","JAX_PLATFORMS","XLA_PYTHON_CLIENT_PREALLOCATE",
         "JAX_ENABLE_X64","PYTHONNOUSERSITE")) and os.environ.get("CUDA_VISIBLE_DEVICES")==claim["gpu_uuid"],"PPO_ENV")
    libc=ctypes.CDLL(None,use_errno=True)
    need(libc.prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==claim["supervisor_pid"],"PPO_PARENT_DEATH")
    rt.check_gpu(rt.gpu_sample(),claim["gpu_uuid"])
    terrain.record(slot/"worker_claim.json",dict(pid=os.getpid(),plan_sha256=claim["plan_sha256"]))
    resource.setrlimit(resource.RLIMIT_FSIZE,(rt.LOG_CAP,rt.LOG_CAP))
    rt.NATIVE_AUTHORIZED=True
    sys.path.insert(0,str(rt.NVCC.parent))
    from nvcc_compat import apply
    need(Path(sys.modules["nvcc_compat"].__file__).resolve()==rt.NVCC,"PPO_NVCC")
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
    need(jaxlib.__version__=="0.4.35" and mujoco.__version__=="3.2.7","PPO_VERSIONS")
    for name,pin in plan["native_bootstrap"]["origins"].items():
        if name in sys.modules:
            path=Path(sys.modules[name].__file__).resolve()
            need(str(path)==pin["path"] and terrain.sha(path.read_bytes())==pin["sha256"],"PPO_ORIGIN_"+name)
    c=pre.collector
    need(abi.blob(Path(inspect.getfile(acting)).read_bytes())==c.ACTING_BLOB
         and abi.blob(Path(inspect.getfile(losses)).read_bytes())==c.LOSSES_BLOB
         and terrain.sha(Path(inspect.getfile(gradients)).read_bytes())==ppo.GRAD_SHA
         and terrain.sha(Path(inspect.getfile(running_statistics)).read_bytes())==ppo.STATS_SHA,"PPO_DEP_PIN")
    api=dict(jax=jax,jp=jp,serialization=serialization,networks=networks,running_statistics=running_statistics,
             locomotion=locomotion,ENV=ENV,paper=build_paper_config(),optax=optax,losses=losses,acting=acting,
             gradients=gradients,ppo_raw=Path(inspect.getfile(train.train)).read_bytes())
    from brax.training import distribution
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",networks)):
        path=Path(inspect.getfile(mod)).resolve()
        pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},
             "V3_PILOT_DISTRIBUTION")
    saved=fit.fit(api,plan,slot,route.Ledger(slot))
    summary=route.replay_ledger(slot)
    need(summary["complete"] and saved==route.checkpoints(slot),"PPO_FINAL_GATE")
    report=dict(ledger=summary,checkpoints=saved,scientific_acceptance=False,parent_selected=None,matched_eval_authorized=False)
    if hasattr(route,"review_summary"):report["pilot_review"]=route.review_summary(slot)
    rec=terrain.record(slot/"training.json",report)
    terrain.record(slot/"worker_complete.json",dict(status="COMPLETE_TRAINING",training=rec))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true")
    group.add_argument("--run-training",action="store_true")
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--host-plan",type=Path);parser.add_argument("--expected-head")
    parser.add_argument("--token",help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.worker is not None:
        need(args.token is not None,"V3_PILOT_TOKEN")
        return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"V3_PILOT_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(status="HOST_V3_PILOT_PLAN_COMPLETE",source=plan["source"],
              plan_sha256=terrain.sha(terrain.canonical(plan)),approved_preflight_plan_sha256=PREFLIGHT_PLAN,
              contract=contract(),native_controls=0,optimizer_updates=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":
    main()
