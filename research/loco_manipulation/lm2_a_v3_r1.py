"""One-use V3-R1 PPO route following owner approval and exact consumed V3 replay."""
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
from . import lm2_a_train as train, lm2_a_v3_fit as oldfit, lm2_a_v3_pilot as old
from . import lm2_a_v3_r1_control as ctrl, lm2_a_v3_r1_fit as fit
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
RUNTIME_GO=True
WORKER_MODULE="research.loco_manipulation.lm2_a_v3_r1"
PARENT="19215c5841a7c43f1ac34f0eedea3fe86664c258"
PARENT_TREE="1975eac80754b79c442769e293d97d8ba5ee7b2d"
FAILED_SOURCE=dict(head="5014aa795aa9404213d6c1e76577a89c782ac6e0",
                   tree="841e4fcbb2737f01b25657bea3f2dcf61bc37257")
FAILED_MANIFEST="cbfc63c8b3f06eaebf22ee6114f5ab9501f2885fde17bd8d99e567039706436a"
FAILED_PLAN="43d9a7f7fb176bd2867e6e041d2a359a10f08c8c0f4bf2ab99575c0daf2afd37"
FAILED_TERMINAL="550be346e840df8173a17ef8b6f75420612386e3cd34eb2db02eb74da0332af3"
FAILED_STOP="416792a57d1b6db4df3e8162ee72e6fa5b0252fa82ac7c1868b8160002d571a6"
SCHEMA=ctrl.SCHEMA
SLOT=terrain.STORAGE/("iarl_lm2-a_v3_r1_pilot_once_"+prior.HOST_SHA)
WATCHDOG=1800
PHYSICAL=ctrl.PHYSICAL
ATTEMPTS=ctrl.ATTEMPTS
FILES={"research/loco_manipulation/"+n for n in
       ("lm2_a_v3_r1.py","lm2_a_v3_r1_control.py","lm2_a_v3_r1_fit.py","test_lm2_a_v3_r1.py","launch.sh","LM2_DESIGN.md")}
IMMUTABLE=old.IMMUTABLE|{"research/loco_manipulation/"+n for n in
                        ("lm2_a_v3_pilot.py","lm2_a_v3_fit.py","test_lm2_a_v3_pilot.py","lm2.py")}
Ledger=ctrl.Ledger
schedule=ctrl.schedule
replay_ledger=ctrl.replay_ledger


def contract(authorized=None):
    authorized=RUNTIME_GO if authorized is None else authorized
    c=old.contract(authorized)
    c.pop("checkpoint_optimizer_updates")
    return dict(c,schema=SCHEMA,ppo=ctrl.ppo_config(),lr_policy=ctrl.lr_policy(),
                checkpoint_labels=[ctrl.LABEL],checkpoint_optimizer_updates_range=[0,ATTEMPTS],
                optimizer_schedule="fixed 4 rollouts; <=96 Adam attempts; soft-stop skips logical SGD slots only",
                anchor_replay_tolerance=dict(atol=1e-7,rtol=1e-6,pose_counts_exact=True))


def source_check(head):
    r=rt.ROOT
    need(rt.git(r,"symbolic-ref","--short","HEAD")==rt.BRANCH and rt.git(r,"rev-parse","HEAD")==head
         and rt.git(r,"rev-list","--parents","-n","1","HEAD").split()==[head,PARENT]
         and rt.git(r,"rev-parse",PARENT+"^{tree}")==PARENT_TREE
         and rt.git(r,"rev-list","--parents","-n","1",PARENT).split()==[PARENT,FAILED_SOURCE["head"]]
         and rt.git(r,"rev-parse",FAILED_SOURCE["head"]+"^{tree}")==FAILED_SOURCE["tree"]
         and not rt.git(r,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"V3_R1_SOURCE")
    changed=set(rt.git(r,"diff","--name-only",PARENT,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"V3_R1_SCOPE")
    for name in FILES|IMMUTABLE:
        f=r/name;blob=rt.git(r,"rev-parse","HEAD:"+name)
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==blob,"V3_R1_BLOB_"+name)
        if name not in FILES:need(blob==rt.git(r,"rev-parse",PARENT+":"+name),"V3_R1_IMMUTABLE")
    return dict(head=head,tree=rt.git(r,"rev-parse","HEAD^{tree}"))


def retained_failed(slot=None):
    slot=old.SLOT if slot is None else Path(slot)
    need(slot.is_dir() and not slot.is_symlink(),"V3_R1_FAILED_SLOT")
    paths=sorted(slot.iterdir())
    need(len(paths)==36 and all(p.is_file() and not p.is_symlink() for p in paths),"V3_R1_FAILED_FILES")
    manifest={p.name:terrain.receipt(p) for p in paths}
    need(terrain.sha(terrain.canonical(manifest))==FAILED_MANIFEST
         and manifest["plan.json"]["sha256"]==FAILED_PLAN
         and manifest["terminal.json"]["sha256"]==FAILED_TERMINAL
         and manifest["gradient_stop.json"]["sha256"]==FAILED_STOP,"V3_R1_FAILED_MANIFEST")
    plan,terminal,stop,claim,worker=(json.loads((slot/k).read_bytes()) for k in
        ("plan.json","terminal.json","gradient_stop.json","claim.json","worker_claim.json"))
    ledger=old.replay_ledger(slot)
    need(plan["source"]==FAILED_SOURCE and terrain.canonical(plan["training"])==terrain.canonical(old.contract(True))
         and plan["approved_preflight_plan_sha256"]==old.PREFLIGHT_PLAN
         and ledger==dict(charged_controls=264144,optimizer_attempts=2,optimizer_updates=2,
              training_transitions=262144,dispatched_events=4,completed_events=4,complete=False,accounting_verified=True)
         and all(terminal[k]==val for k,val in ledger.items())
         and terminal["status"]=="STOP_TECHNICAL" and terminal["worker_rc"]==1
         and terminal["parent_selected"] is None and not terminal["scientific_acceptance"]
         and not terminal["matched_eval_authorized"]
         and terminal["plan_sha256"]==claim["plan_sha256"]==worker["plan_sha256"]==FAILED_PLAN
         and stop["rollout"]==1 and stop["pass_id"]==0 and stop["minibatch"]==2
         and stop["finite"] is True and stop["optimizer_attempted"] is False
         and stop["reason"]=="PRE_UPDATE_KL_OR_GRAD_GATE" and stop["learning_rate"]==obj.INITIAL_LR
         and oldfit.metrics_ok(stop["loss"]) and stop["loss"]["diagnostic_approx_kl"]>obj.HARD_KL
         and not oldfit.update_allowed(stop["loss"],stop["grad_norm"],True,stop["learning_rate"])
         and all(manifest[k]==val for k,val in plan["projection"].items())
         and manifest["host_plan.json"]["sha256"]==prior.HOST_SHA
         and not list(slot.glob("*.msgpack")),"V3_R1_FAILED_REPLAY")
    bank=json.loads((slot/"anchor_bank.json").read_bytes())
    _,pose,target=oldfit.read_anchor(slot,bank,plan["arm_target_action"])
    ctrl.portable_anchor(slot,0,pose,target)
    need(json.loads((slot/"anchor_verified.json").read_bytes())==dict(event=1,bank=bank,first_prestate_exact=True),
         "V3_R1_FAILED_ANCHOR")
    with np.load(slot/"mask_0001.npz",allow_pickle=False) as z:
        need(np.array_equal(pose,z["lm2_pose_seed"][:,0]),"V3_R1_FAILED_ANCHOR_MASK")
    perm=json.loads((slot/"permutation_01_0.json").read_bytes())
    need(perm["name"]=="permutation_01_0.npz","V3_R1_FAILED_PERM")
    with np.load(io.BytesIO(terrain.read_pinned(slot/perm["name"],perm)),allow_pickle=False) as z:
        need(z.files==["indices"] and oldfit.permutation_ok(z["indices"]),"V3_R1_FAILED_INDICES")
        counts=[int(pose[x].sum()) for x in z["indices"]]
    first=[json.loads(train.evpath(slot,i,"result").read_bytes())["report"] for i in (2,3)]
    need([r["loss"]["pose_rows"] for r in first]+[stop["loss"]["pose_rows"]]==counts[:3],
         "V3_R1_FAILED_POSE_ROWS")
    samples=[json.loads(x) for x in (slot/"gpu.jsonl").read_text().splitlines()]
    need(samples and all(x["uuid"]==claim["gpu_uuid"] for x in samples)
         and max(x["used_mib"] for x in samples)==terminal["peak_sampled_gpu_mib"]<rt.GPU_CAP
         and terminal["elapsed_seconds"]<old.WATCHDOG,"V3_R1_FAILED_GPU")
    return dict(source=FAILED_SOURCE,files=len(paths),manifest_sha256=FAILED_MANIFEST,plan_sha256=FAILED_PLAN,
                terminal_sha256=FAILED_TERMINAL,gradient_stop_sha256=FAILED_STOP,ledger=ledger,
                kl=[r["loss"]["diagnostic_approx_kl"] for r in first]+[stop["loss"]["diagnostic_approx_kl"]],
                disposition="CONSUMED_HARD_KL_NO_CHECKPOINT"),plan


def reconstruct_failed(preflight,preflight_evidence):
    plan=dict(preflight)
    for key in ("preflight","approved_host_source","approved_host_plan_sha256"):plan.pop(key)
    return dict(plan,source=FAILED_SOURCE,schema=old.SCHEMA,prior_v3_preflight=preflight_evidence,
                approved_preflight_plan_sha256=old.PREFLIGHT_PLAN,training=old.contract(True),
                runtime_authorized=True,training_authorized=True,matched_eval_authorized=False,
                scientific_acceptance=False,parent_selected=None,optimizer_updates=0,training_transitions=0)


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    failed,failed_plan=retained_failed()
    evidence,preflight_plan=old.retained_preflight()
    held,raw,files,env=v3.held_plan(host_path)
    need(terrain.canonical(v3.authorize_plan(held,old.PREFLIGHT_SOURCE))==terrain.canonical(preflight_plan)
         and terrain.sha(terrain.canonical(preflight_plan))==old.PREFLIGHT_PLAN
         and evidence["gradient_ok"],"V3_R1_PREFLIGHT_PLAN")
    need(terrain.canonical(reconstruct_failed(preflight_plan,evidence))==terrain.canonical(failed_plan)
         and terrain.sha(terrain.canonical(failed_plan))==FAILED_PLAN,"V3_R1_HISTORICAL_PLAN")
    need(RUNTIME_GO,"V3_R1_RUNTIME_HOLD")
    plan=dict(failed_plan,source=current,schema=SCHEMA,training=contract(),prior_failed_v3_pilot=failed,
              approved_failed_v3_plan_sha256=FAILED_PLAN,runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=False,scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    rt.assert_host()
    return plan,raw,files,env


def checkpoints(slot):
    ledger=replay_ledger(slot);need(ledger["complete"],"V3_R1_CHECKPOINT_LEDGER")
    record=json.loads((slot/f"checkpoint_{ctrl.LABEL}.json").read_bytes())
    steps=obj.ROLLOUTS*ppo.CAP;norm_count=a.R38_NORMALIZER_COUNT+steps
    adam=ledger["optimizer_updates"];lr=ledger["final_learning_rate"]
    need(record["label"]==ctrl.LABEL and record["rollout"]==obj.ROLLOUTS and
         record["training_transitions"]==steps and record["adam"]==adam
         and 0<=adam<=ATTEMPTS and record["normalizer_count"]==norm_count
         and record["reset_boundary"] is True and record["resume_authorized"] is False
         and record["learning_rate"]==lr,"V3_R1_CHECKPOINT")
    payload={}
    for kind in ("policy","fullstate"):
        rec=record[kind];name=f"{kind}_{ctrl.LABEL}.msgpack"
        need(rec["name"]==name and rec["bytes"]<=rt.LOG_CAP,"V3_R1_CHECKPOINT_NAME")
        payload[kind]=terrain.read_pinned(slot/name,rec)
    parts=rt.policy_schema(payload["policy"],norm_count)
    rt.fullstate_policy(payload["fullstate"],parts,steps)
    state=rt._unpack(payload["fullstate"])
    def counters(x):
        if not isinstance(x,dict):return []
        return ([int(np.asarray(x["count"]))] if {"count","mu","nu"}<=set(x) else
                [v for child in x.values() for v in counters(child)])
    need(counters(state["training_state"]["optimizer_state"])==[adam] and state["learning_rate"]==lr,
         "V3_R1_CHECKPOINT_ADAM")
    return [record]


def review_summary(slot):
    ledger,detail=ctrl.replay(slot)
    need(ledger["complete"],"V3_R1_REVIEW_INCOMPLETE")
    plan=json.loads((slot/"plan.json").read_bytes());bank=json.loads((slot/"anchor_bank.json").read_bytes())
    _,pose,target=oldfit.read_anchor(slot,bank,plan["arm_target_action"])
    first=next(r for r in schedule() if r["kind"]=="collect")
    need(json.loads((slot/"anchor_verified.json").read_bytes())==dict(event=first["index"],bank=bank,first_prestate_exact=True),
         "V3_R1_REVIEW_ANCHOR")
    report=detail["collections"][1]["report"]
    with np.load(slot/report["mask"]["name"],allow_pickle=False) as z:
        need(np.array_equal(pose,z["lm2_pose_seed"][:,0]),"V3_R1_REVIEW_ANCHOR_POSE")
    need(json.loads((slot/"reset_00.json").read_bytes())["pose_lanes"]==int(pose.sum()),"V3_R1_REVIEW_RESET")
    anchor=[ctrl.portable_anchor(slot,i,pose,target) for i in range(obj.ROLLOUTS+1)]
    probes=[(x["row"],x["report"]["loss"]) for x in detail["sgd"]]+[(x["row"],x["loss"]) for x in detail["soft"]]
    perms={};expected=set()
    for row,loss in probes:
        key=row["rollout"],row["pass_id"]
        if key not in perms:
            stem=f"permutation_{key[0]:02d}_{key[1]}"
            rec=json.loads((slot/(stem+".json")).read_bytes())
            need(rec["name"]==stem+".npz" and rec["bytes"]<=rt.LOG_CAP,"V3_R1_PERM_NAME")
            with np.load(io.BytesIO(terrain.read_pinned(slot/rec["name"],rec)),allow_pickle=False) as z:
                need(z.files==["indices"] and oldfit.permutation_ok(z["indices"]),"V3_R1_PERM_REPLAY")
                perms[key]=z["indices"]
            expected|={stem+".json",stem+".npz"}
        need(loss["pose_rows"]==int(pose[perms[key][row["minibatch"]]].sum()),"V3_R1_POSE_ROWS")
    need({p.name for p in slot.glob("permutation_*")}==expected,"V3_R1_PERM_FILES")
    collections=[dict(kind=x["row"]["kind"],rollout=x["row"]["rollout"],revision=x["report"]["revision"]["summary"])
                 for x in detail["collections"]]
    sgd=[x["report"] for x in detail["sgd"]]
    metrics={name:[m["loss"][name] for m in sgd] for name in oldfit.AUX_KEYS}
    metrics["grad_norm"]=[m["grad_norm"] for m in sgd]
    metrics["learning_rate"]=[m["learning_rate"] for m in sgd]
    def summary(v):
        return dict(count=len(v),minimum=float(np.min(v)) if v else None,maximum=float(np.max(v)) if v else None,
                    median=float(np.median(v)) if v else None,mean=float(np.mean(v)) if v else None)
    return dict(internal_evaluation_matched=False,scientific_acceptance=False,collections=collections,
                anchor_bank=bank,anchor_reviews=anchor,soft_stops=detail["soft"],
                optimizer_diagnostics={k:summary(v) for k,v in metrics.items()})


def supervise(host_path,head):
    need(RUNTIME_GO and contract()["training_authorized"],"V3_R1_RUNTIME_HOLD")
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
        print(terrain.canonical(dict(status="HOST_V3_R1_PILOT_PLAN_COMPLETE",source=plan["source"],
              plan_sha256=terrain.sha(terrain.canonical(plan)),approved_failed_v3_plan_sha256=FAILED_PLAN,
              contract=contract(),native_controls=0,optimizer_updates=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":
    main()
