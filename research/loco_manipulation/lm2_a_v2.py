"""LM2-A reward-only pilot, one owner-approved run after exact held-plan replay.

Reuse the prior pinned R38/Brax supervisor, worker and optimizer.  This
separate route owns its own immutable budget, receipts and one-use namespace.
No GPU or native import in host plan or evidence replay.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

from . import interface as abi, lm2, runtime as rt, lm2_native as prior
from . import lm2_a_binding as b, lm2_a_contract as a, lm2_a_collector as collector
from . import lm2_a_eval as ev, lm2_a_ppo as ppo, lm2_a_train as train
from research.active_recovery import terrain_runtime as terrain

need = lm2.need
RUNTIME_GO = True
WORKER_MODULE = "research.loco_manipulation.lm2_a_v2"
PARENT = "77cf347683e3eb6b81584799724f18f12591d305"
PARENT_TREE = "17f95057bbc7e73b81d5b0458cfc22fbdf5d7eb1"
HELD_SOURCE = "4ce10bbc9fe9b8bdde9de2c66c98310c6a04c85c"
HELD_TREE = "bfa8edf56892d402789d695c5ca00c6d1278490d"
HELD_PLAN_SHA = "0c418a25a2d1ca4851f81e3031a28b94a6975a0541ac4aa4705d0523162ec5b3"
SCHEMA = "IARL_LM2_A_REWARD_V2_PILOT_ONCE_1"
SLOT = terrain.STORAGE / ("iarl_lm2-a_v2_pilot_once_" + prior.HOST_SHA)
WATCHDOG = 1800
CHECKPOINTS = (4,)
LABEL_PREFIX = "V2_"
PHYSICAL = ppo.CAP * 4 + ppo.EVAL_N * ppo.EVAL_T * 2
ATTEMPTS = ppo.UPDATES * 4
EVAL_SOURCE = dict(head="d7f4f564847b07254f8a8a3426d8813e7a950895",
                   tree="162ae63a73f3f4f56e8873780db76d2ef4dc20e0")
EVAL_MANIFEST = "d9fd8b58d1ec0c3d530d20847ba66ac738d9d6efc3d32bd908d1f0e55209264f"
EVAL_PLAN_SHA = "16afaf3e6972b67710b1cf5ebcb0c51cd3b1953a56d772a5f6df03592979ad91"
EVAL_REPORT_SHA = "ab199078daf8cdfe18082c59383961e6dd2eea64ae2b0f3e24e73a6f83df7cdd"
EVAL_TERMINAL_SHA = "7d2431daa830f61f9bed68ec857a1cca3df6a6ef983c094bd4972abbee234ca5"
FILES = {"research/loco_manipulation/"+n for n in
         ("lm2_a_v2.py","test_lm2_a_v2.py","launch.sh","LM2_DESIGN.md")}
IMMUTABLE = {"research/loco_manipulation/"+n for n in
             ("lm2_a_ppo.py","lm2_a_train.py","lm2_a_eval.py","lm2_a_contract.py",
              "lm2_a_binding.py","lm2_a_collector.py")}

# Split arrays so each archive fits the existing 16 MiB per-file RLIMIT,
# even without useful compression.  Raw physical scores + delivered reward
# and independently reconstructed weighted contributions.
RAW_KEYS = ("lm2_native_reward","lm2_delta","reward","lm2_position","lm2_orientation","lm2_torque",
            "lm2_v2_left_posture","lm2_v2_right_posture","lm2_v2_arm_target_rate","lm2_v2_arm_velocity",
            "lm2_left_error","lm2_right_error","lm2_left_tilt","lm2_right_tilt")
PART_KEYS = tuple("lm2_v2_reward_"+k for k in a.REWARD_V2_TERM_NAMES)


def contract(authorized=None):
    # The original HELD contract remains reproducible without changing any
    # numeric coefficient or PPO configuration.
    authorized=RUNTIME_GO if authorized is None else authorized
    config = dict(a.ppo_kwargs(),num_timesteps=ppo.CAP*4,num_evals=2)
    budget = dict(training_rollouts=4,rollout_controls=ppo.CAP,training_transitions=ppo.CAP*4,
                  optimizer_updates=ATTEMPTS,internal_eval_controls=4000,
                  total_controls=PHYSICAL,native_controls_authorized=PHYSICAL if authorized else 0,
                  optimizer_updates_authorized=ATTEMPTS if authorized else 0,
                  checkpoint_transitions=[ppo.CAP*4],checkpoint_optimizer_updates=[ATTEMPTS],
                  checkpoint_normalizer_counts=[a.R38_NORMALIZER_COUNT+ppo.CAP*4],
                  runtime_authorized=authorized,training_authorized=authorized)
    reward=dict(a.reward_revision_contract(),runtime_authorized=authorized,training_authorized=authorized,
                native_controls_authorized=budget["native_controls_authorized"],
                optimizer_updates_authorized=budget["optimizer_updates_authorized"])
    return dict(schema=SCHEMA,reward=reward,ppo=config,budget=budget,
                charged_controls_cap=PHYSICAL,optimizer_attempt_cap=ATTEMPTS,
                checkpoint_labels=["V2_4"],parent_policy_sha256=a.R38_POLICY_SHA256,
                train_seed=a.TRAIN_SEED,matched_eval_authorized=False,matched_eval_controls=0,
                runtime_authorized=authorized,training_authorized=authorized,
                gpu_scheduling="owner_manual_no_process_probe",watchdog_seconds=WATCHDOG,
                output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,gpu_cap_mib=rt.GPU_CAP,
                free_reserve=rt.FREE_RESERVE)


def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1","HEAD").split()==[head,HELD_SOURCE]
         and rt.git(root,"rev-parse",HELD_SOURCE+"^{tree}")==HELD_TREE
         and rt.git(root,"rev-list","--parents","-n","1",HELD_SOURCE).split()==[HELD_SOURCE,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==PARENT_TREE
         and not rt.git(root,"status","--porcelain","--untracked-files=no"),"V2_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",HELD_SOURCE,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"V2_SCOPE")
    # The owner reviewed these exact reward/PPO/collector/supervisor bytes.
    for k in FILES|IMMUTABLE:
        if k in IMMUTABLE:
            need(rt.git(root,"rev-parse","HEAD:"+k)==
                 rt.git(root,"rev-parse",HELD_SOURCE+":"+k),"V2_IMMUTABLE_"+k)
        f=root/k
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==
             rt.git(root,"rev-parse","HEAD:"+k),"V2_BLOB_"+k)
    return dict(head=head,tree=rt.git(root,"rev-parse","HEAD^{tree}"))


def retained_evaluation(slot=None):
    slot=ev.SLOT if slot is None else Path(slot)
    need(slot.is_dir() and not slot.is_symlink(),"V2_EVAL_SLOT")
    paths=sorted(slot.iterdir())
    need(len(paths)==94 and all(p.is_file() and not p.is_symlink() for p in paths),"V2_EVAL_FILES")
    manifest={p.name:terrain.receipt(p) for p in paths}
    need(terrain.sha(terrain.canonical(manifest))==EVAL_MANIFEST
         and manifest["plan.json"]["sha256"]==EVAL_PLAN_SHA
         and manifest["evaluation.json"]["sha256"]==EVAL_REPORT_SHA
         and manifest["terminal.json"]["sha256"]==EVAL_TERMINAL_SHA,"V2_EVAL_MANIFEST")
    plan,terminal,report,done,claim,worker=(json.loads((slot/k).read_bytes()) for k in
        ("plan.json","terminal.json","evaluation.json","worker_complete.json","claim.json","worker_claim.json"))
    ledger,actual=ev.replay(slot,plan)
    need(plan["source"]==EVAL_SOURCE and plan["evaluation"]==ev.contract()
         and claim["plan_sha256"]==worker["plan_sha256"]==terminal["plan_sha256"]==EVAL_PLAN_SHA
         and report==actual and ledger["complete"] and ledger["valid_controls"]==72000
         and done==dict(status="COMPLETE_EVALUATION",evaluation=manifest["evaluation.json"],ledger=ledger)
         and terminal["status"]=="COMPLETE_EVALUATION" and terminal["worker_rc"]==0 and terminal["error"] is None
         and all(terminal[k]==v for k,v in ledger.items())
         and terminal["training_transitions"]==terminal["optimizer_updates"]==0
         and not terminal["scientific_acceptance"] and terminal["parent_selected"] is None
         and report["disposition"]==terminal["disposition"]=="HOLD_POSE_COMPATIBILITY"
         and report["reference_ok"] and report["reference_survived"]==48
         and all(report["candidates"][m]["holder_pass"]==0 for m in ("A10","A20")),
         "V2_EVAL_REPLAY")
    return dict(source=plan["source"],manifest_sha256=EVAL_MANIFEST,files=len(paths),
                plan_sha256=EVAL_PLAN_SHA,report_sha256=EVAL_REPORT_SHA,terminal_sha256=EVAL_TERMINAL_SHA,
                ledger=ledger,disposition=report["disposition"],
                holder_pass={m:report["candidates"][m]["holder_pass"] for m in ("A10","A20")})


def host_projection(boot):
    """Compile the exact pinned stock source projection without native import."""
    base=Path(boot["origins"]["brax"]["path"]).parent
    raw=(base/"training/agents/ppo/train.py").read_bytes()
    loss=(base/"training/agents/ppo/losses.py").read_bytes()
    acting=(base/"training/acting.py").read_bytes()
    need(abi.blob(loss)==collector.LOSSES_BLOB and abi.blob(acting)==collector.ACTING_BLOB,
         "V2_HOST_LOSS_ACTING_PIN")
    ppo.verify_stock(raw)
    generated={"collector.py":collector.collect_source(raw,reward_profile=a.REWARD_PROFILE_HELD),
               "ppo_HELD.py":collector.held_ppo_source(raw,reward_profile=a.REWARD_PROFILE_HELD)}
    return {name:dict(bytes=len(text.encode()),sha256=terrain.sha(text.encode()))
            for name,text in generated.items()}


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    retained=retained_evaluation()
    historical,raw,files,env=ev.admission_material(host_path,EVAL_SOURCE)
    need(terrain.canonical(historical)==(ev.SLOT/"plan.json").read_bytes(),"V2_EVAL_PLAN")
    # Copy only materials and historical evidence, not stale caps/episode
    # counts/authorization fields from earlier experimental plans.
    material_keys=("branch","checkpoints","ctrl_dt","physics_dt","geometry","geometry_delta",
                   "host_plan_sha256","host_python","mechanics","menagerie","native_bootstrap",
                   "lm2_host_path","playground","playground_path","nominal_model",
                   "prior_failed_preflight","prior_lm2","prior_r1","prior_training")
    plan={k:historical[k] for k in material_keys}
    plan.update(source=dict(head=HELD_SOURCE,tree=HELD_TREE),schema=SCHEMA,
                prior_evaluation=retained,prior_r2=train.retained_r2(),
                training=contract(False),projection=host_projection(historical["native_bootstrap"]),
                runtime_authorized=False,training_authorized=False,matched_eval_authorized=False,
                optimizer_updates=0,training_transitions=0,scientific_acceptance=False,
                parent_selected=None,pushes_disabled=True)
    rt.assert_host()
    return authorize_plan(plan,current),raw,files,env


def authorize_plan(held,current):
    # Rebuild all historical inputs and the projection on Lab, not just the
    # user-visible contract. Receipt mismatch blocks before any GPU/claim.
    need(held["source"]==dict(head=HELD_SOURCE,tree=HELD_TREE)
         and held["schema"]==SCHEMA
         and terrain.canonical(held["training"])==terrain.canonical(contract(False))
         and held["runtime_authorized"] is False and held["training_authorized"] is False
         and held["matched_eval_authorized"] is False
         and held["optimizer_updates"]==held["training_transitions"]==0,
         "V2_HELD_PLAN_CONTRACT")
    need(terrain.sha(terrain.canonical(held))==HELD_PLAN_SHA,"V2_HELD_PLAN_SHA")
    return dict(held,source=current,training=contract(),runtime_authorized=RUNTIME_GO,
                training_authorized=RUNTIME_GO,approved_host_plan_sha256=HELD_PLAN_SHA,
                approved_host_source=held["source"])


def schedule():
    return train.schedule(checkpoint_rollouts=CHECKPOINTS)


class Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,schedule())


def _archive(slot,idx,kind,data):
    name=f"reward_{idx:04d}_{kind}.npz"
    buf=io.BytesIO();np.savez_compressed(buf,**data)
    raw=buf.getvalue()
    need(len(raw)<=rt.LOG_CAP,"V2_REWARD_FILE_CAP")
    return dict(name=name,**terrain.write(slot/name,raw))


def _read_archive(slot,idx,kind,rec,keys,shape):
    need(rec["name"]==f"reward_{idx:04d}_{kind}.npz" and rec["bytes"]<=rt.LOG_CAP,"V2_REWARD_NAME")
    raw=terrain.read_pinned(slot/rec["name"],rec)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        need(set(z.files)==set(keys),"V2_REWARD_KEYS")
        out={k:z[k] for k in z.files}
    need(all(v.shape==shape and v.dtype==np.float32 for v in out.values()),"V2_REWARD_SHAPE")
    return out


def _streak(gate):
    best=current=0
    for flag in gate:
        current=current+1 if flag else 0
        best=max(best,current)
    return best


def reward_summary(raw,parts,m,is_eval):
    shape=m["discount"].shape
    need(set(raw)==set(RAW_KEYS) and set(parts)==set(PART_KEYS)
         and all(v.shape==shape and v.dtype==np.float32 for v in (*raw.values(),*parts.values())),
         "V2_REWARD_SCHEMA")
    finite=all(np.isfinite(v).all() for v in (*raw.values(),*parts.values()))
    if not finite:
        return False,dict(finite=False,identity=False,instantaneous_gate_controls=None,cohorts=None,first_episodes=None)
    identity=bool(b.revision_reward_ok(np,{**raw,**parts},raw["reward"]))
    for k in ("lm2_position","lm2_orientation","lm2_v2_left_posture","lm2_v2_right_posture"):
        identity &= bool(np.all((raw[k]>=0)&(raw[k]<=1+1e-6)))
    for k in ("lm2_torque","lm2_v2_arm_target_rate","lm2_v2_arm_velocity",
              "lm2_left_error","lm2_right_error","lm2_left_tilt","lm2_right_tilt"):
        identity &= bool(np.all(raw[k]>=0))
    err=np.stack((raw["lm2_left_error"],raw["lm2_right_error"]),axis=-1)
    tilt=np.stack((raw["lm2_left_tilt"],raw["lm2_right_tilt"]),axis=-1)
    broad,precise=a.POSITION_SIGMAS_V2_M
    expected=np.mean(.5*np.exp(-(err/broad)**2)+.5*np.exp(-(err/precise)**2),axis=-1)
    identity &= bool(np.all(np.abs(raw["lm2_position"]-expected)<=2e-6) and np.all(tilt<=math.pi+1e-6))
    gate=(np.max(err,axis=-1)<=a.HOLDER_RMSE_LIMIT_M)&(np.max(tilt,axis=-1)<=math.radians(a.HOLDER_TILT_P95_LIMIT_DEG))
    cohorts=[]
    for pose in (0,1):
        for cmd in range(4):
            mask=(m["lm2_pose_seed"]==pose)&(m["lm2_command_id"]==cmd)
            if mask.any():
                cohorts.append(dict(pose_seed=bool(pose),command_id=cmd,controls=int(mask.sum()),
                    gate_controls=int(np.sum(gate&mask)),true_terminals=int(np.sum(mask&(m["lm2_terminal"]==1))),
                    mean_error_m=np.mean(err[mask],axis=0,dtype=np.float64).tolist(),
                    mean_tilt_deg=np.rad2deg(np.mean(tilt[mask],axis=0,dtype=np.float64)).tolist(),
                    mean_rewards={k:float(np.mean(v[mask],dtype=np.float64)) for k,v in
                                  {**parts,"native":raw["lm2_native_reward"],"delta":raw["lm2_delta"]}.items()}))
    episodes=None
    if is_eval:
        episodes=[]
        for i in range(shape[0]):
            n=int(np.flatnonzero(m["discount"][i]==0)[0]+1) if np.any(m["discount"][i]==0) else shape[1]
            g=gate[i,:n];hits=np.flatnonzero(g);bad=np.flatnonzero(~g)
            episodes.append(dict(lane=i,pose_seed=bool(m["lm2_pose_seed"][i,0]),
                initial_command_id=int(m["lm2_command_id"][i,0]),controls=n,
                survived_horizon=bool(n==shape[1] and not m["lm2_terminal"][i,n-1]),
                initial_hold_controls=int(bad[0]) if len(bad) else n,
                first_gate_control=int(hits[0]+1) if len(hits) else None,
                max_consecutive_gate_controls=_streak(g),gate_controls=int(g.sum()),
                mean_error_m=np.mean(err[i,:n],axis=0,dtype=np.float64).tolist(),
                mean_tilt_deg=np.rad2deg(np.mean(tilt[i,:n],axis=0,dtype=np.float64)).tolist()))
    return bool(identity),dict(finite=True,identity=bool(identity),instantaneous_gate_controls=int(gate.sum()),
                               cohorts=cohorts,first_episodes=episodes)


def audit_reward(slot,idx,extra,reward,m,*,is_eval):
    raw={k:np.asarray(reward if k=="reward" else extra[k]) for k in RAW_KEYS}
    parts={k:np.asarray(extra[k]) for k in PART_KEYS}
    ok,summary=reward_summary(raw,parts,m,is_eval)
    return ok,dict(raw=_archive(slot,idx,"raw",raw),parts=_archive(slot,idx,"parts",parts),summary=summary)


def replay_collection(slot,row,report):
    base=train.replay_collection(slot,row,report)
    is_eval=row["kind"]=="eval"
    n,t=(ppo.EVAL_N,ppo.EVAL_T) if is_eval else (ppo.N,ppo.T)
    rev=report["revision"]
    raw=_read_archive(slot,row["index"],"raw",rev["raw"],RAW_KEYS,(n,t))
    parts=_read_archive(slot,row["index"],"parts",rev["parts"],PART_KEYS,(n,t))
    with np.load(slot/report["mask"]["name"],allow_pickle=False) as z:
        m={k:z[k] for k in z.files if k!="boundary_audit"}
    good,summary=reward_summary(raw,parts,m,is_eval)
    need(summary==rev["summary"],"V2_REWARD_REPLAY")
    return bool(base and good)


def replay_sgd(report):
    loss=report["loss"]
    need(math.isfinite(loss["diagnostic_approx_kl"]) and loss["diagnostic_approx_kl"]>=-1e-6
         and 0<=loss["diagnostic_clip_fraction"]<=1,"V2_PPO_DIAGNOSTIC")


def replay_ledger(slot):
    got=train.replay_ledger(slot,rows=schedule(),physical=PHYSICAL,attempts=ATTEMPTS,
                               collection_replay=replay_collection,sgd_replay=replay_sgd)
    if got["complete"]:
        expected={f"reward_{r['index']:04d}_{kind}.npz" for r in schedule() if r["kind"]!="sgd"
                  for kind in ("raw","parts")}
        need({p.name for p in slot.glob("reward_*.npz")}==expected,"V2_REWARD_FILE_SET")
    return got


def review_summary(slot):
    """Only after full ledger replay; descriptive, not matched evaluation."""
    collections=[];diagnostics={"diagnostic_approx_kl":[],"diagnostic_clip_fraction":[],"grad_norm":[]}
    for row in schedule():
        record=json.loads(train.evpath(slot,row["index"],"result").read_bytes())
        need(record["ok"] is True,"V2_REVIEW_INCOMPLETE")
        r=record["report"]
        if row["kind"]=="sgd":
            for k in ("diagnostic_approx_kl","diagnostic_clip_fraction"):
                diagnostics[k].append(r["loss"][k])
            diagnostics["grad_norm"].append(r["grad_norm"])
        else:
            collections.append(dict(kind=row["kind"],rollout=row["rollout"],revision=r["revision"]["summary"]))
    return dict(internal_evaluation_matched=False,scientific_acceptance=False,
                collections=collections,
                optimizer_diagnostics={k:dict(count=len(v),minimum=float(np.min(v)),median=float(np.median(v)),
                    maximum=float(np.max(v)),mean=float(np.mean(v))) for k,v in diagnostics.items()})


def checkpoints(slot):
    return train.checkpoints(slot,checkpoint_rollouts=CHECKPOINTS,label_prefix=LABEL_PREFIX)


TRAIN_OPTIONS=dict(checkpoint_rollouts=CHECKPOINTS,label_prefix=LABEL_PREFIX,
                   reward_profile=a.REWARD_PROFILE_HELD,revision_audit=audit_reward)


def supervise(host_path,head):
    # Explicit numerical GO; inherited supervisor still requires exact
    # admission and an unused claim before native execution.
    need(RUNTIME_GO and contract()["runtime_authorized"] and contract()["training_authorized"],"V2_RUNTIME_HOLD")
    return train.supervise(host_path,head,route=sys.modules[__name__])


def worker(slot,token):
    need(RUNTIME_GO and contract()["runtime_authorized"] and contract()["training_authorized"],"V2_RUNTIME_HOLD")
    return train.worker(slot,token,route=sys.modules[__name__])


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
        need(args.token is not None,"V2_TOKEN")
        return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"V2_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(status="HOST_V2_PILOT_PLAN_COMPLETE",source=plan["source"],
              plan_sha256=terrain.sha(terrain.canonical(plan)),
              approved_host_plan_sha256=plan["approved_host_plan_sha256"],
              contract=contract(),native_controls=0,optimizer_updates=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":
    main()
