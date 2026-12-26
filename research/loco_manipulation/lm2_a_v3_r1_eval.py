"""Owner GO: one deterministic matched diagnostic, R38 vs V3_R1_4; no SGD."""
from __future__ import annotations
import argparse
import ctypes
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

from . import lm2, runtime as rt, interface as abi, lm2_native as prior
from . import lm2_a_contract as a, lm2_a_binding as b, lm2_a_preflight as pre
from . import lm2_a_eval as ev, lm2_a_v3_r1 as r1, lm2_a_v3 as v3
from . import lm2_a_train as train, lm2_a_v2 as v2, lm2_a_v3_objective as obj
from research.active_recovery import terrain_runtime as terrain

need = lm2.need
PARENT = "03a301dec05743a8d19cdf5e17e6854bcfb0c855"
PARENT_TREE = "ec6e9fca692fa035adacf279f7419919e6e87bb3"
# Source correction is a direct child of the initial evaluator; the consumed
# PPO source remains PARENT for historical receipt verification.
PATCH_PARENT = "dbbb2f081eb9a757c3cdf929189a8b3e1abe6a07"
PATCH_PARENT_TREE = "db5a9ff42f9d929ec3cdc16e21eff2fbb6680120"
SCHEMA = "IARL_LM2_A_V3_R1_MATCHED_ONCE_1"
SLOT = terrain.STORAGE / ("iarl_lm2-a_v3_r1_eval_once_" + prior.HOST_SHA)
MODES = ("R38", "V3_R1_4")
CAP, H, DEADLINE = 48000, a.EVAL_HORIZON, 1800
MANIFEST_SHA = "25b9b1c3bbc6cdd6f9a798dbbbe32664513968d03920a21d96ad70b847daa91e"
PLAN_SHA = "13ceed60a88a7ebd95552c8503b2f56aa4c7ce886de8931ea2d3b4406b0ca7b2"
POLICY_SHA = "4554461769243dacc99599acfbd5a5d23006b51358ebc42f8cd48b288cbc9157"
TERMINAL_SHA = "3b65af52790f7076940ebaad839d54170daa6c790b56ff3d2c385d9ef1c31f35"
INV_SHA = ev.INV_SHA
FILES = {"research/loco_manipulation/" + k for k in
         ("lm2_a_v3_r1_eval.py", "test_lm2_a_v3_r1_eval.py", "launch.sh", "LM2_DESIGN.md")}
IMMUTABLE = r1.IMMUTABLE | (r1.FILES - {"research/loco_manipulation/launch.sh",
                                         "research/loco_manipulation/LM2_DESIGN.md"}) | set(ev.OLD_BLOBS) | {
        "research/loco_manipulation/lm2_a_eval.py", "research/loco_manipulation/runtime.py",
        "research/loco_manipulation/interface.py", "research/active_recovery/terrain_runtime.py"}
GATES, SHAPES, RESET_SHAPES = ev.GATES, ev.SHAPES, ev.RESET_SHAPES
native_run, validate_reset, full_digest = ev.native_run, ev.validate_reset, ev.full_digest
save_npz, load_npz, dispatch_path, read_constants = ev.save_npz, ev.load_npz, ev.dispatch_path, ev.read_constants


def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1","HEAD").split()==[head,PATCH_PARENT]
         and rt.git(root,"rev-parse",PATCH_PARENT+"^{tree}")==PATCH_PARENT_TREE
         and rt.git(root,"rev-list","--parents","-n","1",PATCH_PARENT).split()==[PATCH_PARENT,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==PARENT_TREE
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),
         "EVAL_R1_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",PATCH_PARENT,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"EVAL_R1_SCOPE")
    for name in FILES|IMMUTABLE:
        f=root/name
        blob=rt.git(root,"rev-parse","HEAD:"+name)
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==blob,"EVAL_R1_BLOB_"+name)
        if name not in FILES:
            need(blob==rt.git(root,"rev-parse",PATCH_PARENT+":"+name)==rt.git(root,"rev-parse",PARENT+":"+name),"EVAL_R1_IMMUTABLE")
    return dict(head=head,tree=rt.git(root,"rev-parse","HEAD^{tree}"))


def retained_r1(slot=None):
    slot=r1.SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"EVAL_R1_SLOT")
    paths=sorted(slot.iterdir())
    need(len(paths)==279 and all(p.is_file() and not p.is_symlink() for p in paths),"EVAL_R1_FILES")
    manifest={p.name:terrain.receipt(p) for p in paths}
    need(terrain.sha(terrain.canonical(manifest))==MANIFEST_SHA
         and manifest["plan.json"]["sha256"]==PLAN_SHA
         and manifest["terminal.json"]["sha256"]==TERMINAL_SHA
         and manifest["compiled_inventory.json"]["sha256"]==INV_SHA
         and manifest["policy_V3_R1_4.msgpack"]["sha256"]==POLICY_SHA,
         "EVAL_R1_MANIFEST")
    plan,term,report,claim,worker,done=(json.loads((slot/k).read_bytes()) for k in
        ("plan.json","terminal.json","training.json","claim.json","worker_claim.json","worker_complete.json"))
    ledger=r1.replay_ledger(slot)
    checkpoints=r1.checkpoints(slot)
    need(plan["source"]==dict(head=PARENT,tree=PARENT_TREE)
         and terrain.canonical(plan["training"])==terrain.canonical(r1.contract())
         and all(manifest[k]==v for k,v in plan["projection"].items())
         and manifest["host_plan.json"]["sha256"]==prior.HOST_SHA
         and claim["plan_sha256"]==worker["plan_sha256"]==term["plan_sha256"]==PLAN_SHA
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and term["status"]=="COMPLETE_TRAINING" and term["error"] is None and term["worker_rc"]==0
         and ledger==report["ledger"] and ledger["complete"] and ledger["optimizer_updates"]==96
         and ledger["charged_controls"]==1052576 and ledger["training_transitions"]==1048576
         and all(term[k]==v for k,v in ledger.items())
         and checkpoints==report["checkpoints"] and len(checkpoints)==1
         and checkpoints[0]["policy"]["sha256"]==POLICY_SHA
         and report["pilot_review"]==r1.review_summary(slot)
         and report["parent_selected"] is None and not report["scientific_acceptance"]
         and not report["matched_eval_authorized"],"EVAL_R1_REPLAY")
    samples=[json.loads(x) for x in (slot/"gpu.jsonl").read_text().splitlines()]
    need(samples and all(x["uuid"]==claim["gpu_uuid"] for x in samples)
         and max(x["used_mib"] for x in samples)==term["peak_sampled_gpu_mib"]<rt.GPU_CAP
         and term["elapsed_seconds"]<r1.WATCHDOG,"EVAL_R1_GPU")
    return dict(source=plan["source"],files=len(paths),manifest_sha256=MANIFEST_SHA,
                plan_sha256=PLAN_SHA,terminal_sha256=TERMINAL_SHA,ledger=ledger,
                checkpoints=checkpoints,compiled_inventory=manifest["compiled_inventory.json"]),plan


def validate_r38_inventory(historical, pose):
    """Authenticate the live R38 parent, without dereferencing M37 paths.

    Caller supplies the exact SHA-pinned LM1 host receipt checkpoint record.
    The M37 record (including config/reward/dependency pins) is historical
    provenance only; no claim is made that its current bytes are available.
    The terrain training prefix is still fully replayed by its original gate.
    """
    retained=terrain.retained_training()
    need(retained==historical["retained_training"],"EVAL_R1_R38_LEDGER")
    row=retained["checkpoints"][1]
    need(row["policy"]["sha256"]==rt.R38_POLICY==a.R38_POLICY_SHA256
         and row["fullstate"]["sha256"]==rt.R38_FULL==a.R38_FULLSTATE_SHA256
         and row["normalizer_count"]==a.R38_NORMALIZER_COUNT
         and row["steps"]==9961472 and row["adam"]==1520,"EVAL_R1_R38_PINS")
    slot=Path(retained["slot"])
    p=slot/row["policy"]["name"];f=slot/row["fullstate"]["name"]
    raw=terrain.read_pinned(p,row["policy"]);full=terrain.read_pinned(f,row["fullstate"])
    parts=rt.policy_schema(raw,a.R38_NORMALIZER_COUNT)
    rt.fullstate_policy(full,parts,row["steps"])
    live=dict(policy=dict(path=str(p),bytes=len(raw),sha256=rt.R38_POLICY),
              fullstate=dict(path=str(f),bytes=len(full),sha256=rt.R38_FULL),
              normalizer_count=a.R38_NORMALIZER_COUNT,fullstate_policy_exact=True,
              checkpoint_steps=row["steps"],tensor_schema_verified=True,typed_restore_verified=False,
              identity=rt.identity_fixture(parts,pose))
    need(live==historical["policies"]["R38"],"EVAL_R1_R38_INVENTORY")
    return dict(historical,policies=dict(historical["policies"],R38=live),
                retained_training=retained)


def historical_eval_material(host_path,current):
    """Rebuild the previous evaluator plan, using receipt-only M37 provenance."""
    rt.assert_host()
    retained = ev.retained_training()
    r2 = train.retained_r2()
    r2_plan = json.loads((pre.SLOT/"plan.json").read_bytes())
    need(pre.retained_r1()==r2_plan["prior_r1"] and
         pre.retained_failed_preflight()==r2_plan["prior_failed_preflight"] and
         prior.retained_prior()==r2_plan["prior_lm2"], "EVAL_PRIOR")
    host, raw, files = prior.read_lm2_host(host_path)
    old, _ = prior.original_receipt()
    playground = Path(old["playground_path"])
    menagerie = playground/"mujoco_playground/external_deps/mujoco_menagerie"
    need(rt.git(playground,"rev-parse","HEAD")==abi.PLAYGROUND_PIN and not rt.git(playground,"status","--porcelain")
         and rt.git(menagerie,"rev-parse","HEAD")==rt.MENAGERIE_PIN and
         not rt.git(menagerie,"status","--porcelain","--untracked-files=no"), "EVAL_UPSTREAM")
    mechanics = abi.inspect_playground(playground)
    need(mechanics==old["mechanics"]==r2_plan["mechanics"], "EVAL_MECHANICS")
    parents = validate_r38_inventory(old["checkpoints"], np.asarray(mechanics["default_pose"],np.float32))
    need(parents==old["checkpoints"]==r2_plan["checkpoints"] and
         lm2.retained_confirmation()==host["retained_confirmation"], "EVAL_PARENT")
    g, derived = lm2.static_plan((playground/lm2.SCENE).read_bytes(),(playground/lm2.ROBOT).read_bytes())
    need(derived==files and prior.geometry_delta(g,host["geometry"])==r2_plan["geometry_delta"]
         and host["geometry"]==r2_plan["geometry"], "EVAL_GEOMETRY")
    env, boot = rt.bootstrap_host(old)
    need(boot==r2_plan["native_bootstrap"], "EVAL_BOOT")
    train.pin_ppo(boot)
    need(terrain.canonical(train.authorize_plan(r2_plan,r2,host_path,retained["source"]))==
         (train.SLOT/"plan.json").read_bytes(), "EVAL_TRAIN_PLAN")
    plan = dict(r2_plan, source=current, schema=ev.SCHEMA, evaluation=ev.contract(), prior_training=retained,
                lm2_host_path=str(host_path), runtime_authorized=True, training_authorized=False,
                matched_eval_authorized=True, optimizer_updates=0, training_transitions=0,
                scientific_acceptance=False,parent_selected=None)
    rt.assert_host()
    return plan, raw, files, env


def historical_held_plan(host_path):
    rt.assert_host()
    v2_evidence,old=v3.retained_v2()
    retained=v2.retained_evaluation()
    historical,raw,files,env=historical_eval_material(host_path,v2.EVAL_SOURCE)
    need(terrain.canonical(historical)==(ev.SLOT/"plan.json").read_bytes()
         and all(old[k]==historical[k] for k in v3.MATERIAL_KEYS)
         and old["prior_evaluation"]==retained and old["prior_r2"]==train.retained_r2()
         and old["projection"]==v2.host_projection(historical["native_bootstrap"]),"V3_HISTORICAL_PLAN")
    geometry=historical["geometry"]
    need(geometry["joint_order"]==list(abi.JOINTS),"V3_JOINT_ORDER")
    target=obj.target_action(geometry)
    plan={k:historical[k] for k in v3.MATERIAL_KEYS}
    plan.update(source=dict(head=v3.HELD_SOURCE,tree=v3.HELD_TREE),schema=v3.SCHEMA,
                prior_evaluation=retained,prior_r2=old["prior_r2"],
                prior_v2=v2_evidence,preflight=v3.contract(False),arm_target_action=target.tolist(),
                projection=old["projection"],
                distribution_sources=v3.distribution_pins(historical["native_bootstrap"],historical["checkpoints"]),
                runtime_authorized=False,training_authorized=False,matched_eval_authorized=False,
                optimizer_updates=0,training_transitions=0,scientific_acceptance=False,
                parent_selected=None,pushes_disabled=True)
    rt.assert_host()
    return plan,raw,files,env


def historical_r1(host_path,retained,plan):
    """Rebuild the consumed pilot using live, pinned Lab dependencies; no runtime claim."""
    failed,failed_plan=r1.retained_failed()
    evidence,preflight_plan=r1.old.retained_preflight()
    held,raw,files,env=historical_held_plan(host_path)
    need(terrain.canonical(v3.authorize_plan(held,r1.old.PREFLIGHT_SOURCE))==terrain.canonical(preflight_plan)
         and terrain.sha(terrain.canonical(preflight_plan))==r1.old.PREFLIGHT_PLAN
         and evidence["gradient_ok"],"EVAL_R1_PREFLIGHT_PLAN")
    need(terrain.canonical(r1.reconstruct_failed(preflight_plan,evidence))==terrain.canonical(failed_plan)
         and terrain.sha(terrain.canonical(failed_plan))==r1.FAILED_PLAN,"EVAL_R1_FAILED_PLAN")
    rebuilt=dict(failed_plan,source=retained["source"],schema=r1.SCHEMA,training=r1.contract(),
                 prior_failed_v3_pilot=failed,approved_failed_v3_plan_sha256=r1.FAILED_PLAN,
                 runtime_authorized=True,training_authorized=True,matched_eval_authorized=False,
                 scientific_acceptance=False,parent_selected=None,optimizer_updates=0,training_transitions=0)
    need(terrain.canonical(rebuilt)==terrain.canonical(plan)
         and terrain.sha(terrain.canonical(rebuilt))==PLAN_SHA,"EVAL_R1_HISTORICAL_PLAN")
    return raw,files,env


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    retained,old=retained_r1()
    raw,files,env=historical_r1(host_path,retained,old)
    # Explicit selection of material keys excludes nested old training authorization.
    plan={k:old[k] for k in (*v3.MATERIAL_KEYS,"distribution_sources","prior_r2")}
    plan.update(source=current,schema=SCHEMA,evaluation=contract(),prior_v3_r1=retained,
                runtime_authorized=True,training_authorized=False,matched_eval_authorized=True,
                optimizer_updates=0,training_transitions=0,scientific_acceptance=False,parent_selected=None,
                continuation_authorized=False,pushes_disabled=True,
                checkpoint_validation=dict(M37="historical_receipt_only",R38="live_policy_fullstate_and_ledger",
                                           V3_R1_4="live_policy_fullstate_and_ledger"))
    rt.assert_host()
    return plan,raw,files,env


def _longest(mask):
    # Input is a finite boolean vector, including false padding after terminal/fault.
    z=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return int(np.max(z[1::2]-z[::2],initial=0))


def reduce_trace(t,job,default,caps,acaps,alim):
    rows=ev.reduce_trace(t,job,default,caps,acaps,alim)
    for i,row in enumerate(rows):
        active=t["active"][i]==1
        valid=t["valid"][i]==1
        mask=active & valid & (t["done"][i]==0)
        gate=mask & np.all(t["holder_error"][i]<=a.HOLDER_RMSE_LIMIT_M,axis=-1) & np.all(
            t["world_tilt"][i]<=np.float32(np.deg2rad(a.HOLDER_TILT_P95_LIMIT_DEG)),axis=-1)
        settle=row["settle_controls"]
        settled=gate[settle:]
        # Initial hold and later gate reacquisition are separate from settled RMSE/P95.
        first=np.flatnonzero(gate);initial=int(np.argmax(~gate)) if not gate.all() else H
        # A later first acquisition (nominal reset) is not a reacquisition.
        starts=np.flatnonzero(gate & ~np.r_[False,gate[:-1]])
        reacquired=None if len(starts)<2 else int(starts[1])+1
        row["hold"]=dict(gate_controls=int(gate.sum()),settled_gate_controls=int(settled.sum()),
            max_consecutive_controls=_longest(gate),settled_max_consecutive_controls=_longest(settled),
            first_gate_control=None if not len(first) else int(first[0])+1,
            initial_hold_controls=initial,
            reacquired_control=reacquired)
        if row["survived"]:
            resid=(t["qpos"][i,settle:,7:]-t["target"][i,settle:]).astype(np.float64)
            row["metrics"]["joint_target_tracking_rmse_rad"]=np.sqrt(np.mean(resid**2,axis=0)).tolist()
    return rows


def _cohort(pairs):
    """Paired survived-only descriptors. Missing pairs never count as improvement."""
    good=[p for p in pairs if p["ref_metrics"] is not None and p["candidate_metrics"] is not None]
    keys=("holder_rmse_m","world_tilt_p95_deg","tracking_rmse","mean_slip")
    ref={k:np.mean([p["ref_metrics"][k] for p in good],axis=0).tolist() for k in keys} if good else None
    cand={k:np.mean([p["candidate_metrics"][k] for p in good],axis=0).tolist() for k in keys} if good else None
    relative={}
    if good:
        for k in keys[:2]:
            relative[k]=[None if x<=0 else (x-y)/x for x,y in zip(ref[k],cand[k])]
    return dict(pairs=len(pairs),survived_pairs=len(good),reference=ref,candidate=cand,
                relative_reduction=relative,tracking_pass=sum(p["tracking_pass"] for p in pairs),
                holder_pass=sum(p["holder_pass"] for p in pairs),
                reference_settled_gate_controls=sum(p["ref_hold"]["settled_gate_controls"] for p in pairs),
                candidate_settled_gate_controls=sum(p["candidate_hold"]["settled_gate_controls"] for p in pairs))


def report_rows(rows):
    lookup={(r["mode"],r["condition"]):r for r in rows}
    need(len(lookup)==len(rows) and set(lookup)<={(m,i) for m in MODES for i in range(48)},"EVAL_DUPLICATE")
    full=len(rows)==96 and not any(r["first_fault"] is not None for r in rows)
    reference_ok=full and all(lookup["R38",i]["survived"] for i in range(48))
    pairs=[]
    for i in range(48):
        ref=lookup.get(("R38",i));cand=lookup.get((MODES[1],i))
        if ref is None or cand is None:continue
        track=bool(ref["survived"] and cand["survived"] and a.tracking_retained(
            np,np.asarray(ref["metrics"]["tracking_rmse"]),np.asarray(cand["metrics"]["tracking_rmse"])))
        pairs.append(dict(condition=i,command_id=cand["command_id"],reset_kind=cand["reset_kind"],
                          tracking_pass=track,holder_pass=cand["holder_pass"],survived=cand["survived"],
                          ref_metrics=ref["metrics"],candidate_metrics=cand["metrics"],
                          ref_hold=ref["hold"],candidate_hold=cand["hold"]))
    summary=_cohort(pairs)
    cohorts={k:_cohort([p for p in pairs if p["reset_kind"]==k]) for k in ("pose","nominal")}
    commands={str(k):_cohort([p for p in pairs if p["command_id"]==k]) for k in range(4)}
    retention_ok=bool(reference_ok and len(pairs)==48 and all(p["tracking_pass"] for p in pairs))
    pass_all=bool(retention_ok and all(p["holder_pass"] for p in pairs))
    # Prospective diagnostic screen only, not a paper threshold or training authorization:
    # >=5% reduction of both sides' physical RMSE and tilt p95 pooled,
    # no mean worsening on either reset cohort, no decrease in settled gate counts.
    def enough(s,threshold):
        return s["pairs"]>0 and s["survived_pairs"]==s["pairs"] and all(
            v is not None and v>=threshold for k in ("holder_rmse_m","world_tilt_p95_deg")
            for v in s["relative_reduction"][k])
    improvement=bool(retention_ok and enough(summary,.05) and all(enough(s,0.) for s in cohorts.values())
                     and all(s["candidate_settled_gate_controls"]>=s["reference_settled_gate_controls"]
                             for s in cohorts.values()))
    disposition=("INCOMPLETE" if not full else "HOLD_REFERENCE" if not reference_ok else
                 "HOLD_LOCOMOTION" if not retention_ok else "CANDIDATE_PASS_REVIEW" if pass_all else
                 "CONTINUATION_REVIEW" if improvement else "HOLD_POSE_COMPATIBILITY")
    return dict(disposition=disposition,reference_ok=reference_ok,retention_ok=retention_ok,
                physical_improvement_screen=improvement,pass_all=pass_all,summary=summary,
                reset_cohorts=cohorts,command_cohorts=commands,pairs=pairs,episodes=len(rows),rows=rows,
                reference_survived=sum(r["survived"] for r in rows if r["mode"]=="R38"),
                candidate_survived=sum(r["survived"] for r in rows if r["mode"]==MODES[1]),
                scientific_acceptance=False,parent_selected=None,continuation_authorized=False)


def schedule():
    conditions = a.evaluation_conditions()
    rows = []
    for g in range(8):
        command_id, kind = g // 2, ("pose", "nominal")[g % 2]
        c = [dict(x, command=list(x["command"])) for x in conditions
             if x["command_id"] == command_id and x["reset_kind"] == kind]
        for mode in MODES[g % 2:] + MODES[:g % 2]:
            rows.append(dict(index=len(rows), group=g, mode=mode,
                             command_id=command_id, reset_kind=kind, command=list(a.COMMANDS[command_id]),
                             conditions=c, charged_controls=len(c)*H))
    return rows


def contract():
    return dict(schema=SCHEMA, episodes=96, horizon=H, controls_cap=CAP,
                seed_range=[a.EVAL_SEED, a.EVAL_SEED+47], modes=list(MODES), batches=16,
                trials_per_command=dict(pose=8, nominal=4), settle_controls=dict(pose=50, nominal=100),
                deterministic=True, shared_reset=True, autoreset=False,
                holder_rmse_m=a.HOLDER_RMSE_LIMIT_M, holder_world_tilt_p95_deg=a.HOLDER_TILT_P95_LIMIT_DEG,
                tracking_abs_margin=list(a.TRACKING_ABS_MARGIN), tracking_relative_margin=.1,
                reference_holder_gate=False, training_authorized=False, optimizer_updates=0,
                training_transitions=0, reward_profile=a.REWARD_PROFILE_HELD,
                continuation_review_min_relative_improvement=.05, continuation_authorized=False,
                runtime_authorized=True, matched_eval_authorized=True, watchdog_seconds=DEADLINE,
                output_cap=terrain.OUTPUT_CAP, log_cap=rt.LOG_CAP, free_reserve=rt.FREE_RESERVE,
                gpu_cap_mib=rt.GPU_CAP, gpu_scheduling="owner_manual_no_process_probe")


def replay(slot,plan):
    paths=set(slot.glob("batch_*.json"));rows=[];dispatched=charged=completed=0;resets={}
    for job in schedule():
        idx,g=job["index"],job["group"]
        d,r=(dispatch_path(slot,job,k) for k in ("dispatch","result"))
        if d not in paths:break
        paths.remove(d);dispatch=json.loads(d.read_bytes())
        need(dispatch["job"]==job,"EVAL_DISPATCH")
        reset=dispatch["reset"]
        need(reset["group"]==g and isinstance(reset["full_sha256"],str) and len(reset["full_sha256"])==64,
             "EVAL_RESET_RECEIPT")
        w=load_npz(slot/f"reset_{g:02d}.npz",reset["witness"])
        validate_reset(w,job,plan["geometry"]["pose_target"])
        need(prior.digest_reset(w)==reset["digests"] and resets.setdefault(g,reset)==reset,"EVAL_MATCHED_RESET")
        need(dispatch["policy_sha256"]==policy_pins(plan)[job["mode"]],"EVAL_POLICY_PIN")
        charged+=job["charged_controls"];dispatched+=1
        if r not in paths:break
        paths.remove(r);res=json.loads(r.read_bytes())
        need(res["dispatch"]==terrain.receipt(d),"EVAL_RESULT_LINK")
        t=load_npz(slot/f"trace_{idx:02d}.npz",res["trace"])
        actual=reduce_trace(t,job,*read_constants(slot,plan))
        need(actual==res["rows"],"EVAL_RESULT_REPLAY")
        rows.extend(actual)
        if any(x["first_fault"] is not None for x in actual):break
        completed+=1
    need(not paths and charged<=CAP,"EVAL_LEDGER_GAP")
    return dict(charged_controls=charged,dispatched_batches=dispatched,completed_batches=completed,
                active_controls=sum(r["active_controls"] for r in rows),valid_controls=sum(r["valid_controls"] for r in rows),
                completed_episodes=len(rows),complete=completed==16,accounting_verified=True),report_rows(rows)


def policy_pins(plan):
    return dict(R38=a.R38_POLICY_SHA256,**{c["label"]:c["policy"]["sha256"] for c in plan["prior_v3_r1"]["checkpoints"]})


def restore(api, plan, slot):
    from m462_typed_orbax_stage import checkpoint_parts
    jax,ser=api["jax"],api["serialization"]
    nets,original=pre.typed_parent(api,plan)
    policies={"R38":original}
    counts={"R38":a.R38_NORMALIZER_COUNT}
    for c in plan["prior_v3_r1"]["checkpoints"]:
        rec=c["policy"]
        raw=terrain.read_pinned(r1.SLOT/rec["name"],rec)
        rt.policy_schema(raw,c["normalizer_count"])
        decoded=checkpoint_parts(ser.msgpack_restore(raw))
        typed=tuple(ser.from_state_dict(x,y) for x,y in zip(original,decoded))
        for x,y in zip(decoded,typed):
            terrain.exact(jax,np,x,ser.to_state_dict(y),"EVAL_TYPED_"+c["label"])
        need(float(np.asarray(typed[0].count))==c["normalizer_count"],"EVAL_NORMALIZER")
        policies[c["label"]]=typed;counts[c["label"]]=c["normalizer_count"]
    need(set(policies)==set(MODES),"EVAL_R1_TYPED_MODES")
    terrain.record(slot/"typed_restore.json",dict(verified=True,policy_sha256=policy_pins(plan),
                   normalizer_counts=counts,optimizer_updates=0))
    return nets,policies


def evaluate(api,plan,slot):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,jp=api["jax"],api["jp"]
    nets,policies=restore(api,plan,slot)
    inference=api["networks"].make_inference_fn(nets)
    jobs=schedule()
    for g in range(8):
        group=jobs[g*2:g*2+2];job=group[0]
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and
             cfg.push_config.enable and float(cfg.action_scale)==.5,"EVAL_ORIGINAL_CONFIG")
        cfg.push_config.enable=False
        e=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=job["reset_kind"],fixed_command=tuple(job["command"]),
                  reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(e.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"EVAL_NATIVE_INVENTORY")
        actual=dict(default=np.asarray(e._default_pose).tolist(),caps=np.asarray(e._lm2_caps).tolist(),
                    acaps=np.asarray(e._lm2_act_caps).tolist(),alim=np.asarray(e._lm2_act_limited).tolist())
        if g==0:
            terrain.record(slot/"compiled_inventory.json",inv)
            terrain.record(slot/"constants.json",actual)
        else:
            need(actual==json.loads((slot/"constants.json").read_bytes()),"EVAL_GROUP_CONSTANTS")
        default,caps,acaps,alim=map(jp.asarray,read_constants(slot,plan))
        env=EpisodeWrapper(e,episode_length=a.HORIZON,action_repeat=1)
        keys=jp.stack([jax.random.PRNGKey(c["seed"]) for c in job["conditions"]])
        init=jax.jit(jax.vmap(env.reset))(keys)
        jax.block_until_ready(init)
        w=dict(prior.reset_witness(init),phase_dt=np.asarray(init.info["phase_dt"]),phase=np.asarray(init.info["phase"]))
        validate_reset(w,job,plan["geometry"]["pose_target"])
        n=len(job["conditions"])
        need(np.all(np.asarray(init.info["command"])==np.asarray(job["command"],np.float32))
             and np.all(np.asarray(init.done)==0) and np.all(np.asarray(init.info["steps"])==0)
             and np.all(np.asarray(init.info["truncation"])==0)
             and np.all(np.asarray(init.info["lm2_pose_seed"])==int(job["reset_kind"]=="pose"))
             and all(np.asarray(init.info[k]).shape==(n,) and np.all(np.asarray(init.info[k])==1) for k in pre.GATES),
             "EVAL_RESET_GATE")
        reset=dict(group=g,full_sha256=full_digest(jax,init),digests=prior.digest_reset(w),
                   witness=save_npz(slot/f"reset_{g:02d}.npz",w))
        # These params are runtime inputs of ONE executable, not closed-over
        # constants specialized by policy. Reset once, reuse the same pytree.
        def run(params,s):
            return native_run(jax,jp,env,inference,params,s,job,default,caps,acaps,alim)
        compiled=jax.jit(run).lower(policies["R38"],init).compile()
        for selected in group:
            need(full_digest(jax,init)==reset["full_sha256"],"EVAL_RESET_CHANGED")
            mode=selected["mode"];idx=selected["index"]
            dispatch=terrain.record(dispatch_path(slot,selected,"dispatch"),dict(job=selected,reset=reset,
                                      policy_sha256=policy_pins(plan)[mode]))
            data=compiled(policies[mode],init)
            jax.block_until_ready(data)
            t={k:np.asarray(v) for k,v in data.items()}
            trace=save_npz(slot/f"trace_{idx:02d}.npz",t)
            rows=reduce_trace(t,selected,*read_constants(slot,plan))
            terrain.record(dispatch_path(slot,selected,"result"),dict(dispatch=dispatch,trace=trace,rows=rows))
            need(not any(r["first_fault"] is not None for r in rows),"EVAL_TECHNICAL_FAULT")
        del compiled,init
    ledger,report=replay(slot,plan)
    need(ledger["complete"],"EVAL_FINAL")
    rec=terrain.record(slot/"evaluation.json",report)
    terrain.record(slot/"worker_complete.json",dict(status="COMPLETE_EVALUATION",evaluation=rec,ledger=ledger))


def worker(slot,token):
    rt.assert_host()
    need(slot==SLOT and slot.resolve()==slot,"EVAL_SLOT")
    claim=json.loads((slot/"claim.json").read_bytes());raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    need(os.getppid()==claim["supervisor_pid"] and secrets.compare_digest(claim["token"],token)
         and claim["plan_sha256"]==terrain.sha(raw) and plan["matched_eval_authorized"]
         and not plan["training_authorized"] and plan["runtime_authorized"]
         and plan["optimizer_updates"]==plan["training_transitions"]==0,"EVAL_CLAIM")
    expected,host,files,env=admission(Path(plan["lm2_host_path"]),plan["source"]["head"])
    need(raw==terrain.canonical(expected) and (slot/"host_plan.json").read_bytes()==host
         and all((slot/k).read_bytes()==v for k,v in files.items()),"EVAL_WORKER_ADMISSION")
    need(all(os.environ.get(k)==env[k] for k in ("PYTHONPATH","JAX_PLATFORMS","XLA_PYTHON_CLIENT_PREALLOCATE",
         "JAX_ENABLE_X64","PYTHONNOUSERSITE")) and os.environ.get("CUDA_VISIBLE_DEVICES")==claim["gpu_uuid"],"EVAL_ENV")
    libc=ctypes.CDLL(None,use_errno=True)
    need(libc.prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==claim["supervisor_pid"],"EVAL_PARENT_DEATH")
    rt.check_gpu(rt.gpu_sample(),claim["gpu_uuid"])
    terrain.record(slot/"worker_claim.json",dict(pid=os.getpid(),plan_sha256=claim["plan_sha256"]))
    resource.setrlimit(resource.RLIMIT_FSIZE,(rt.LOG_CAP,rt.LOG_CAP))
    rt.NATIVE_AUTHORIZED=True
    sys.path.insert(0,str(rt.NVCC.parent))
    from nvcc_compat import apply
    need(Path(sys.modules["nvcc_compat"].__file__).resolve()==rt.NVCC,"EVAL_NVCC")
    print("NVCC",apply(),flush=True)
    import jax
    import jax.numpy as jp
    import jaxlib
    import mujoco
    from flax import serialization
    from brax.training.agents.ppo import networks
    from brax.training.acme import running_statistics
    from mujoco_playground import locomotion
    from paper_config import ENV
    from train import build_paper_config
    need(jaxlib.__version__=="0.4.35" and mujoco.__version__=="3.2.7","EVAL_VERSIONS")
    for name,pin in plan["native_bootstrap"]["origins"].items():
        if name in sys.modules:
            path=Path(sys.modules[name].__file__).resolve()
            need(str(path)==pin["path"] and terrain.sha(path.read_bytes())==pin["sha256"],"EVAL_ORIGIN_"+name)
    from brax.training import distribution
    for rel, mod in (("training/distribution.py", distribution),
                     ("training/agents/ppo/networks.py", networks)):
        path=Path(mod.__file__).resolve()
        pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},
             "EVAL_DISTRIBUTION_PIN")
    api=dict(jax=jax,jp=jp,serialization=serialization,networks=networks,running_statistics=running_statistics,
             locomotion=locomotion,ENV=ENV,paper=build_paper_config())
    evaluate(api,plan,slot)


def supervise(host_path,head):
    plan,host,files,env=admission(host_path,head);slot=SLOT
    need(terrain.STORAGE.resolve()==terrain.STORAGE and terrain.STORAGE.is_dir()
         and shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"EVAL_DISK")
    need(not slot.exists() and not slot.is_symlink(),"EVAL_SLOT_CONSUMED")
    initial=rt.gpu_sample();rt.check_gpu(initial)
    slot.mkdir(mode=0o700)
    raw=terrain.canonical(plan);token=secrets.token_hex(32);start=time.monotonic()
    peak=initial["used_mib"];process=None;rc=None;error=None
    print("LM_SLOT="+str(slot),flush=True)
    def stop_signal(signum,frame):raise InterruptedError("EVAL_SIGNAL_"+str(signum))
    previous=signal.signal(signal.SIGTERM,stop_signal)
    try:
        terrain.write(slot/"host_plan.json",host)
        for k,v in files.items():terrain.write(slot/k,v)
        terrain.write(slot/"plan.json",raw)
        terrain.record(slot/"claim.json",dict(supervisor_pid=os.getpid(),token=token,
                       plan_sha256=terrain.sha(raw),gpu_uuid=initial["uuid"]))
        def sample(stream):
            nonlocal peak
            g=rt.gpu_sample();peak=max(peak,g["used_mib"])
            stream.write(terrain.canonical(dict(elapsed_seconds=time.monotonic()-start,**g)));stream.flush()
            rt.check_gpu(g,initial["uuid"])
            need(time.monotonic()-start<DEADLINE,"EVAL_WATCHDOG")
            need(shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"EVAL_DISK")
            need(sum(p.stat().st_size for p in slot.iterdir() if p.is_file())<=terrain.OUTPUT_CAP,"EVAL_OUTPUT")
            need((slot/"worker.log").stat().st_size<=rt.LOG_CAP,"EVAL_LOG")
        env["CUDA_VISIBLE_DEVICES"]=initial["uuid"]
        with (slot/"worker.log").open("xb") as log,(slot/"gpu.jsonl").open("xb") as gpu:
            sample(gpu)
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_a_v3_r1_eval",
                "--worker",str(slot),"--token",token],cwd=rt.ROOT,env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:sample(gpu);time.sleep(1)
            rc=process.wait();sample(gpu)
        need(rc==0,"EVAL_WORKER_FAILED")
        ledger,report=replay(slot,plan)
        done=json.loads((slot/"worker_complete.json").read_bytes())
        need(ledger["complete"] and done==dict(status="COMPLETE_EVALUATION",
                  evaluation=terrain.receipt(slot/"evaluation.json"),ledger=ledger)
             and report==json.loads((slot/"evaluation.json").read_bytes()),"EVAL_COMPLETE")
        typed=json.loads((slot/"typed_restore.json").read_bytes())
        need(typed==dict(verified=True,policy_sha256=policy_pins(plan),optimizer_updates=0,
                         normalizer_counts=dict(R38=a.R38_NORMALIZER_COUNT,**{
                             c["label"]:c["normalizer_count"] for c in plan["prior_v3_r1"]["checkpoints"]})),
             "EVAL_TYPED_REPLAY")
    except BaseException as exc:
        error=repr(exc)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            except ProcessLookupError:pass
        if process is not None:rc=process.poll()
    finally:signal.signal(signal.SIGTERM,previous)
    try:ledger,report=replay(slot,plan)
    except Exception as exc:
        error=error or repr(exc)
        ledger=dict(charged_controls=CAP,accounting_verified=False,complete=False)
        report=dict(disposition="UNVERIFIED")
    terminal=dict(status="COMPLETE_EVALUATION" if error is None else "STOP_TECHNICAL",error=error,
                  worker_rc=rc,peak_sampled_gpu_mib=peak,elapsed_seconds=time.monotonic()-start,
                  disposition=report["disposition"],scientific_acceptance=False,parent_selected=None,
                  optimizer_updates=0,training_transitions=0,continuation_authorized=False,plan_sha256=terrain.sha(raw),**ledger)
    terrain.record(slot/"terminal.json",terminal)
    print(terrain.canonical(terminal).decode(),end="",flush=True)
    if error:raise RuntimeError(error)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true")
    group.add_argument("--run-eval",action="store_true")
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--host-plan",type=Path);parser.add_argument("--expected-head")
    parser.add_argument("--token",help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.worker:
        need(args.token is not None,"EVAL_TOKEN");return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"EVAL_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(status="HOST_MATCHED_EVAL_PLAN_COMPLETE",source=plan["source"],
             plan_sha256=terrain.sha(terrain.canonical(plan)),contract=contract(),
             checkpoint_validation=plan["checkpoint_validation"],native_controls=0,
             optimizer_updates=0,training_transitions=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":main()
