"""One-use C1 native preflight followed by bounded PPO only on technical PASS."""
from __future__ import annotations

import argparse
import json
import io
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from . import lm2, runtime as rt, interface as abi, lm2_a_contract as a
from . import lm2_a_v4 as v, lm2_a_v3_r1_eval as old
from . import lm2_a_v3_r1 as r1, lm2_a_v3_r1_control as kl
from . import lm2_a_train as train, lm2_a_ppo as ppo
from . import lm2_a_v3_fit as original, lm2_a_v4_fit as fit
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
RUNTIME_GO=True
WORKER_MODULE="research.loco_manipulation.lm2_a_v4_run"
PARENT="2cf199ccf510d1f73e068c644cad8b065533552d"
TREE="07a4540e6060da0aaea3df1df1d3a177e5992698"
HELD_SHA="774cd7a8084f7ad6537ebfd4971a366dc815dc5bbd5edf43d539fb7c75e0569d"
SCHEMA="IARL_LM2_A_V4_C1_PREFLIGHT_PPO_ONCE_1"
FAILED_SOURCE=dict(head="8a0c9f6cfa41105c00c33116f27a62ada72ab3c3",
                   tree="49048365923dbbecd7a2947a6560c541f290eeca")
FAILED_SLOT=terrain.STORAGE/("iarl_lm2-a_v4_c1_once_"+a.LM2_HOST_SHA256)
FAILED_MANIFEST="ac0296657caf68ee6f8d3030065ffceb78736451523bda0a9ae6b0a05c5815d3"
FAILED_PLAN="f1c16704cf7d1cd66526b0f690046d36dd7714256ca631097b5753b347b6d339"
R1_FAILED_SOURCE=dict(head="9e2ca5594adf65eb3cdb7b063ddd01781b6ebf87",
                      tree="759195bb0203dbce0a73df0ae0fbdbf7fb6d6d3f")
R1_FAILED_SLOT=terrain.STORAGE/("iarl_lm2-a_v4_c1_r1_once_"+a.LM2_HOST_SHA256)
R1_FAILED_MANIFEST="b1f6c9c0f51f3e68c22e3dd5d1a44649b200fb086b2b9affaf7b39a5cdfb981b"
R1_FAILED_PLAN="4a8a07c585092d76c323dde1fadcc971f94d92afbec889a756f899d8ff2d550d"
SLOT=terrain.STORAGE/("iarl_lm2-a_v4_c1_r2_once_"+a.LM2_HOST_SHA256)
WATCHDOG=1800
PHYSICAL=1311232 # 262400 preflight + 1048832 pilot
ATTEMPTS=96
LABEL="V4_C1_4"

def contract():
    return dict(v.contract(),schema=SCHEMA,runtime_authorized=True,
        training_authorized=True,native_controls_authorized=PHYSICAL,
        optimizer_updates_authorized=ATTEMPTS,training_conditional_on="native_preflight_pass",
        matched_eval_authorized=False,watchdog_seconds=WATCHDOG,
        gpu_cap_mib=rt.GPU_CAP,output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
        free_reserve=rt.FREE_RESERVE,gpu_scheduling="owner_manual_no_process_probe")

def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1",head).split()==[head,R1_FAILED_SOURCE["head"]]
         and rt.git(root,"rev-parse",R1_FAILED_SOURCE["head"]+"^{tree}")==R1_FAILED_SOURCE["tree"]
         and rt.git(root,"rev-list","--parents","-n","1",R1_FAILED_SOURCE["head"]).split()==[R1_FAILED_SOURCE["head"],FAILED_SOURCE["head"]]
         and rt.git(root,"rev-parse",FAILED_SOURCE["head"]+"^{tree}")==FAILED_SOURCE["tree"]
         and rt.git(root,"rev-list","--parents","-n","1",FAILED_SOURCE["head"]).split()==[FAILED_SOURCE["head"],PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==TREE
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"V4_RUN_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",R1_FAILED_SOURCE["head"],head).splitlines())
    allowed={"research/loco_manipulation/"+n for n in
             ("lm2_a_v4_run.py","lm2_a_v4_fit.py","test_lm2_a_v4_run.py","launch.sh","LM2_DESIGN.md")}
    need(allowed<=changed<=allowed|lm2.GOVERNANCE,"V4_RUN_SCOPE")
    for p in changed:
        f=root/p
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==rt.git(root,"rev-parse",head+":"+p),"V4_RUN_BLOB")
    return dict(head=head,tree=rt.git(root,"rev-parse",head+"^{tree}"))

def retained_failure(slot=None):
    slot=FAILED_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V4_R1_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==9 and all(f.is_file() and not f.is_symlink() for f in files),"V4_R1_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==FAILED_MANIFEST
         and manifest["plan.json"]["sha256"]==FAILED_PLAN,"V4_R1_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    terminal=json.loads((slot/"terminal.json").read_bytes())
    ledger=replay_ledger(slot)
    need(plan["source"]==FAILED_SOURCE and terrain.canonical(plan["training"])==terrain.canonical(contract())
         and terminal["status"]=="STOP_TECHNICAL" and terminal["plan_sha256"]==FAILED_PLAN
         and terminal["worker_rc"]==1 and terminal["error"]=="RuntimeError('LM2_PPO_WORKER_FAILED')"
         and all(terminal[k]==z for k,z in ledger.items()) and ledger["accounting_verified"] is True
         and all(ledger[k]==0 for k in ("charged_controls","optimizer_attempts","optimizer_updates",
                    "training_transitions","dispatched_events","completed_events"))
         and ledger["complete"] is False
         and (slot/"worker.log").read_text().rstrip().endswith("RuntimeError: LM2_V4_FIT_AUTH"),
         "V4_R1_ZERO_CHARGE")
    return raw,dict(manifest_sha256=FAILED_MANIFEST,plan_sha256=FAILED_PLAN,
                    terminal=manifest["terminal.json"],worker_log=manifest["worker.log"],
                    ledger=ledger,reason="json_tuple_list_contract_mismatch")

def retained_r1_failure(slot=None):
    slot=R1_FAILED_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V4_R2_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==9 and all(f.is_file() and not f.is_symlink() for f in files),"V4_R2_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==R1_FAILED_MANIFEST
         and manifest["plan.json"]["sha256"]==R1_FAILED_PLAN,"V4_R2_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    terminal=json.loads((slot/"terminal.json").read_bytes())
    ledger=replay_ledger(slot)
    need(plan["source"]==R1_FAILED_SOURCE and terrain.canonical(plan["training"])==terrain.canonical(contract())
         and terminal["status"]=="STOP_TECHNICAL" and terminal["plan_sha256"]==R1_FAILED_PLAN
         and terminal["worker_rc"]==1 and terminal["error"]=="RuntimeError('LM2_PPO_WORKER_FAILED')"
         and all(terminal[k]==z for k,z in ledger.items()) and ledger["accounting_verified"] is True
         and all(ledger[k]==0 for k in ("charged_controls","optimizer_attempts","optimizer_updates",
                    "training_transitions","dispatched_events","completed_events"))
         and ledger["complete"] is False
         and (slot/"worker.log").read_text().rstrip().endswith("ValueError: PTR_R12_RED_ENV_CONTRACT"),
         "V4_R2_ZERO_CHARGE")
    return raw,dict(manifest_sha256=R1_FAILED_MANIFEST,plan_sha256=R1_FAILED_PLAN,
                    terminal=manifest["terminal.json"],worker_log=manifest["worker.log"],
                    ledger=ledger,reason="native_episode_length_requires_1000")

def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    failed_raw,failed=retained_failure()
    r1_raw,r1_failed=retained_r1_failure()
    # Recreate the exact owner-returned held plan, with its historical HEAD.
    def old_source(h):
        need(h==PARENT,"V4_HELD_HEAD")
        return dict(head=PARENT,tree=TREE)
    ns=dict(vars(v),source_check=old_source)
    held=v.clone(v.admission,ns)(host_path,PARENT)
    need(terrain.sha(terrain.canonical(held))==HELD_SHA,"V4_HELD_PLAN_PIN")
    previous,evidence=v.retained_eval()
    retained,prior=old.retained_r1()
    raw,files,env=old.historical_r1(host_path,retained,prior)
    plan={k:prior[k] for k in (*old.v3.MATERIAL_KEYS,"distribution_sources","prior_r2")}
    plan.update(source=current,schema=SCHEMA,training=contract(),held_plan_sha256=HELD_SHA,
                prior_evaluation=evidence,arm_target_action=held["arm_target_action"],
                collector_sha256=held["collector_sha256"],checkpoint_validation=held["checkpoint_validation"],
                runtime_authorized=True,training_authorized=True,matched_eval_authorized=False,
                scientific_acceptance=False,parent_selected=None,optimizer_updates=0,training_transitions=0)
    # Reconstruct exactly the failed plan from current live materials. Only
    # source and the new zero-charge retry receipt differ in this new slot.
    need(terrain.canonical(dict(plan,source=FAILED_SOURCE))==failed_raw,"V4_R1_FAILED_PLAN_REPLAY")
    plan["prior_zero_charge_failure"]=failed
    need(terrain.canonical(dict(plan,source=R1_FAILED_SOURCE))==r1_raw,"V4_R2_FAILED_PLAN_REPLAY")
    plan["prior_zero_charge_failure_r1"]=r1_failed
    rt.assert_host()
    return plan,raw,files,env

def schedule():
    def row(kind,rollout,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=rollout,physical_controls=controls,
                    optimizer_attempts=int(kind=="sgd"),pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144),row("eval",0,128)]
    for r in range(1,5):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(3) for m in range(8))
    rows.append(row("eval",4,128))
    return [dict(index=i,**x) for i,x in enumerate(rows)]

# Reuse the sparse ledger algorithm, but bind the V4 loss gate and C1 budget
# in a private namespace. Never mutate historical control modules.
ns=dict(vars(kl),schedule=schedule,decision=v.gradient_admission,PHYSICAL=PHYSICAL,ATTEMPTS=ATTEMPTS)
ns["stop_record"]=v.clone(kl.stop_record,ns)
class Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,schedule())
        need(not kl.hard_path(slot).exists(),"V4_LEDGER_EXISTS")
    soft_stop=v.clone(kl.Ledger.soft_stop,ns)
    hard_stop=v.clone(kl.Ledger.hard_stop,ns)
# kl.replay already charges any open dispatch and counts ONLY collect rows as
# training, and explicitly validates soft/hard stop receipts and Adam.
replay=v.clone(kl.replay,ns)
def replay_ledger(slot):
    result,detail=replay(slot,collection_replay=fit.replay_collection)
    if train.evpath(Path(slot),2,"dispatch").exists():
        pin=json.loads((Path(slot)/"preflight_pass.json").read_bytes())
        need(pin==dict(status="PASS",controls=262400,optimizer_updates=0,
             receipts=[terrain.receipt(train.evpath(Path(slot),i,"result")) for i in range(2)])
             and [x["row"]["kind"] for x in detail["collections"][:2]]==["lifecycle","preflight"],
             "V4_PILOT_WITHOUT_PREFLIGHT")
    if result["complete"]:
        need(len(detail["collections"])==8 and detail["collections"][0]["row"]["kind"]=="lifecycle"
             and detail["collections"][1]["row"]["kind"]=="preflight"
             and result["optimizer_updates"]>0,"V4_COMPLETE_GATE")
    return result

def checkpoints(slot):
    ledger=replay_ledger(slot);need(ledger["complete"],"V4_CHECKPOINT_LEDGER")
    rec=json.loads((slot/f"checkpoint_{LABEL}.json").read_bytes())
    steps=1048576;count=a.R38_NORMALIZER_COUNT+steps;adam=ledger["optimizer_updates"]
    need(rec["label"]==LABEL and rec["rollout"]==4 and rec["training_transitions"]==steps
         and rec["adam"]==adam and rec["normalizer_count"]==count and rec["reset_boundary"] is True
         and rec["resume_authorized"] is False and rec["learning_rate"]==ledger["final_learning_rate"],"V4_CHECKPOINT")
    payload={}
    for k in ("policy","fullstate"):
        pin=rec[k];need(pin["name"]==f"{k}_{LABEL}.msgpack" and pin["bytes"]<=rt.LOG_CAP,"V4_CHECKPOINT_NAME")
        payload[k]=terrain.read_pinned(slot/pin["name"],pin)
    parts=rt.policy_schema(payload["policy"],count)
    rt.fullstate_policy(payload["fullstate"],parts,steps)
    state=rt._unpack(payload["fullstate"])
    def counters(x):
        if not isinstance(x,dict):return []
        return [int(np.asarray(x["count"]))] if {"count","mu","nu"}<=set(x) else [n for y in x.values() for n in counters(y)]
    need(counters(state["training_state"]["optimizer_state"])==[adam]
         and state["learning_rate"]==rec["learning_rate"],"V4_CHECKPOINT_ADAM")
    return [rec]

def review_summary(slot):
    ledger,detail=replay(slot,collection_replay=fit.replay_collection)
    need(ledger["complete"],"V4_REVIEW_INCOMPLETE")
    # Replay real anchor bank, every permutation and the dynamic row count
    # from pinned preclock traces before reporting a successful checkpoint.
    bank=json.loads((slot/"anchor_bank.json").read_bytes())
    plan=json.loads((slot/"plan.json").read_bytes())
    _,pose,target=r1.oldfit.read_anchor(slot,bank,plan["arm_target_action"])
    anchors=[kl.portable_anchor(slot,i,pose,target) for i in range(5)]
    clocks={}
    for x in detail["collections"]:
        if x["row"]["kind"]!="collect":continue
        for pin,keys in zip(x["report"]["pins"],fit.GROUPS):
            if "lm2_v4_preclock" in keys:
                with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
                    clocks[x["row"]["rollout"]]=z["lm2_v4_preclock"]>0
    perms={}
    for row,loss in [(x["row"],x["report"]["loss"]) for x in detail["sgd"]]+[(x["row"],x["loss"]) for x in detail["soft"]]:
        r,p=row["rollout"],row["pass_id"]
        if (r,p) not in perms:
            stem=f"permutation_{r:02d}_{p}";pin=json.loads((slot/(stem+".json")).read_bytes())
            need(pin["name"]==stem+".npz","V4_PERM_NAME")
            with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
                need(z.files==["indices"] and original.permutation_ok(z["indices"]),"V4_PERM_REPLAY")
                perms[r,p]=z["indices"]
        ids=perms[r,p][row["minibatch"]]
        need(loss["anchor_rows"]==int(pose[ids].sum())
             and loss["dynamic_rows"]==int(clocks[r][ids].sum()),"V4_LOSS_ROWS")
    return dict(preflight=detail["collections"][1]["report"]["probe"],anchor_reviews=anchors,
                collections=[dict(row=x["row"],summary=x["report"]["summary"],
                                  physical=x["report"]["physical"]) for x in detail["collections"]],
                internal_evaluation_matched=False,scientific_acceptance=False,
                soft_stops=detail["soft"],next_stage_authorized=False)

def worker(slot,token):
    # Reuse exact native import/dependency/claim/parent-death gates.
    ns=dict(vars(r1),__name__=__name__,fit=fit)
    return v.clone(r1.worker,ns)(slot,token)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan",action="store_true");g.add_argument("--run-training",action="store_true")
    g.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--host-plan",type=Path);p.add_argument("--expected-head");p.add_argument("--token")
    args=p.parse_args(argv);rt.assert_host()
    if args.worker is not None:return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"V4_RUN_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(status="HOST_V4_C1_R2_CONDITIONAL_PPO_PLAN_COMPLETE",source=plan["source"],
            plan_sha256=terrain.sha(terrain.canonical(plan)),contract=contract(),native_controls=0,optimizer_updates=0)).decode(),end="")
    else:train.supervise(args.host_plan,args.expected_head,route=sys.modules[__name__])

if __name__=="__main__":main()
