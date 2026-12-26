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
from . import lm2_a_v41 as v, lm2_a_v3_r1_eval as old
from . import lm2_a_v3_r1 as r1, lm2_a_v3_r1_control as kl
from . import lm2_a_train as train, lm2_a_ppo as ppo
from . import lm2_a_v3_fit as original, lm2_a_v41_fit as fit
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
RUNTIME_GO=True
WORKER_MODULE="research.loco_manipulation.lm2_a_v41_run"

from . import lm2_a_v4_c1_eval as matched, lm2_a_v4_run as pilot
PARENT="56a7e7b384a088d4873af7cb5035c7385abda76e"
TREE="6dd3ab9f41c8fc4796eedb5335c0a8d0d2fcc530"
MANIFEST="c3f43e6aedd5b00e4f9e2df6df17421e795a8b96a8629098180a5a07c930cf6c"
SLOT=terrain.STORAGE/("iarl_lm2-a_v41_c1_once_"+a.LM2_HOST_SHA256)
LABEL="V41_C1_4"
WATCHDOG,PHYSICAL,ATTEMPTS=pilot.WATCHDOG,pilot.PHYSICAL,pilot.ATTEMPTS
SCHEMA="IARL_LM2_A_V41_C1_PREFLIGHT_PPO_ONCE_1"

def contract():
    c=pilot.contract()
    c["evaluation"]=dict(matched.contract(),modes=["R38",LABEL],runtime_authorized=False,matched_eval_authorized=False,schema="V41_C1_FUTURE_REVIEW")
    c.update(schema=SCHEMA,hold_ramp_controls=v.HOLD_RAMP,
             reward=dict(c["reward"],weights=v.WEIGHTS,positive_scale=v.POS_SCALE),
             loss=dict(c["loss"],joint_weights=v.JOINT,task_weight_inside_dynamic=v.FK_WEIGHT,
                       reference="weighted IK and predicted holder FK using true waist/world up",
                       fk_mask="all valid including reset",dynamic_mask="IK only after clock zero"),
             checkpoint_label=LABEL)
    c["prospective_preflight"]["required_checks"].append("FK_JAX_vs_CPU_finite_difference")
    return c

def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1",head).split()==[head,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==TREE
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"V41_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",PARENT,head).splitlines())
    allowed={"research/loco_manipulation/"+k for k in
             ("lm2_a_v41.py","lm2_a_v41_fit.py","lm2_a_v41_run.py","test_lm2_a_v41.py","launch.sh","LM2_DESIGN.md")}
    need(allowed<=changed<=allowed|lm2.GOVERNANCE,"V41_SCOPE")
    for path in changed:
        f=root/path
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==rt.git(root,"rev-parse",head+":"+path),"V41_BLOB")
    return dict(head=head,tree=rt.git(root,"rev-parse",head+"^{tree}"))

def evidence(slot):
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V41_SLOT")
    files=sorted(slot.iterdir())
    need(all(f.is_file() and not f.is_symlink() for f in files),"V41_FILES")
    pins={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(pins))==MANIFEST,"V41_MANIFEST")
    plan=json.loads((slot/"plan.json").read_bytes())
    terminal=json.loads((slot/"terminal.json").read_bytes())
    ledger,review=matched.replay(slot,plan)
    need(ledger["complete"] and ledger["valid_controls"]==2048 and terminal["optimizer_updates"]==0
         and terminal["status"]=="COMPLETE_EVALUATION" and terminal["plan_sha256"]==pins["plan.json"]["sha256"]
         and all(terminal[k]==x for k,x in ledger.items()) and plan["source"]==dict(head=PARENT,tree=TREE)
         and review==json.loads((slot/"evaluation.json").read_bytes()) and review["disposition"]=="HOLD_C1","V41_PRIOR")
    return plan,dict(manifest_sha256=MANIFEST,ledger=ledger,disposition="HOLD_C1",evaluation=pins["evaluation.json"])

def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    prev,receipt=evidence(matched.SLOT)
    rebuild=v.clone(matched.admission,dict(vars(matched),source_check=lambda h:dict(head=PARENT,tree=TREE)))
    checked,raw,files,env=rebuild(host_path,PARENT)
    need(terrain.canonical(checked)==terrain.canonical(prev),"V41_PRIOR_PLAN")
    geom=prev["geometry"]
    need(tuple(geom["pose_target"][15:])==v.IK and tuple(geom["base_default_pose"][15:])==v.DEFAULT and tuple(x["target_pelvis_m"] for x in geom["ik"])==v.TARGET,"V41_FK_ABI")
    target=old.obj.target_action(geom)
    path=Path(prev["native_bootstrap"]["origins"]["brax"]["path"]).parent/"training/agents/ppo/train.py"
    plan={k:prev[k] for k in (*old.v3.MATERIAL_KEYS,"distribution_sources","prior_r2")}
    plan.update(source=current,schema=SCHEMA,training=contract(),prior_evaluation=receipt,
        arm_target_action=target.tolist(),collector_sha256=terrain.sha(v.collector_source(path.read_bytes()).encode()),
        checkpoint_validation=prev["checkpoint_validation"],runtime_authorized=True,training_authorized=True,
        matched_eval_authorized=False,scientific_acceptance=False,parent_selected=None,optimizer_updates=0,training_transitions=0)
    rt.assert_host()
    return plan,raw,files,env

schedule=pilot.schedule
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

replay_ledger=v.clone(pilot.replay_ledger,globals())
checkpoints=v.clone(pilot.checkpoints,globals())
review_summary=v.clone(pilot.review_summary,globals())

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
        print(terrain.canonical(dict(status="HOST_V41_C1_CONDITIONAL_PPO_PLAN_COMPLETE",source=plan["source"],
            plan_sha256=terrain.sha(terrain.canonical(plan)),contract=contract(),native_controls=0,optimizer_updates=0)).decode(),end="")
    else:train.supervise(args.host_plan,args.expected_head,route=sys.modules[__name__])

if __name__=="__main__":main()
