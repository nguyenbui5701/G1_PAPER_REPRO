"""V4.2-D0: one-use assisted physical feasibility screen, no learning."""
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

from types import SimpleNamespace
from . import lm2_a_v4 as v, lm2_a_v41_run as r, lm2_a_v41_fit as fit
from . import lm2_a_v4_c1_eval as previous_eval, lm2_a_v4_run as pilot4

from . import lm2_a_v41_eval as old_eval
from . import lm2_a_v41 as v41

need=lm2.need
PARENT="da88216b56099e71464befe8a53d2e40c7c29e9d"
TREE="ebd0df6b5811881fde392d4dc06deee61702b6d3"
MANIFEST="07815c228e8da08e7de859b0a8284e3329a36fb8af958fe28139aaec3f62a49c"
PLAN_SHA="2fbfb0e46726d592770cbcb9f1b91383ee8af294bd9e18814344f0fef812b2d2"
SCHEMA="IARL_LM2_A_V42_D0_ONCE_1"
SLOT=terrain.STORAGE / ("iarl_lm2-a_v42_d0_once_"+a.LM2_HOST_SHA256)
MODES=("R38",r.LABEL,"IK_REFERENCE","IK_RESIDUAL")
ASSISTED=MODES[2:]
H=64
CAP=4096
DEADLINE=1800
INV_SHA=ev.INV_SHA
SEED=old_eval.SEED
RAMP=16
RESIDUAL_RAD=.05
validate_reset, full_digest=ev.validate_reset, ev.full_digest
save_npz, load_npz, dispatch_path, read_constants=ev.save_npz, ev.load_npz, ev.dispatch_path, ev.read_constants
SHAPES=dict(ev.SHAPES,raw_action=(29,),last_act=(29,),last_last_act=(29,))


def arm_bounds(plan):
    """Only the assisted arm command is projected; baseline stays untouched."""
    d=np.asarray(plan["geometry"]["base_default_pose"],np.float32)[15:]
    ref=np.asarray(plan["geometry"]["pose_target"],np.float32)[15:]
    js=plan["mechanics"]["joints_declared"][15:]
    need([j["name"] for j in js]==plan["mechanics"]["joints"][15:] and len(js)==14,"D0_JOINT_ORDER")
    bounds=np.asarray([j["joint_range_rad"] for j in js],np.float32)
    lo=np.maximum(bounds[:,0],d-.5)
    hi=np.minimum(bounds[:,1],d+.5)
    need(d.shape==ref.shape==lo.shape==hi.shape==(14,) and np.isfinite([d,ref,lo,hi]).all()
         and np.all(lo<hi) and np.all((ref>=lo)&(ref<=hi))
         and np.array_equal(ref,np.asarray(v41.IK,np.float32)),"D0_IK_DOMAIN")
    return ref,lo,hi


def action_map(xp,raw,reset_arm,default,ref,lo,hi,mode,index):
    """Clock 0 begins at measured reset arm (projected); alpha reaches one at c16.
    Residual is a bounded diagnostic perturbation from the frozen R38 output,
    not a learned residual or a new PPO action space.  No state overwrite.
    """
    alpha=xp.clip((xp.asarray(index,xp.float32)+1)/RAMP,0.,1.)
    delta=xp.where(mode==3,RESIDUAL_RAD*xp.clip(raw[...,15:],-1.,1.),0.)
    goal=xp.clip(ref+delta,lo,hi)
    start=xp.clip(reset_arm,lo,hi)
    q=(1-alpha)*start+alpha*goal
    arm=xp.clip((q-default[15:])/.5,-1.,1.)
    return xp.concatenate((raw[...,:15],xp.where(mode>=2,arm,raw[...,15:])),axis=-1)


def candidates(plan):
    records=plan["prior_v41"]["checkpoints"]
    need([c["label"] for c in records]==[r.LABEL],"D0_LABELS")
    return records


def policy_pins(plan):
    return dict(R38=a.R38_POLICY_SHA256,**{c["label"]:c["policy"]["sha256"] for c in candidates(plan)},
                IK_REFERENCE=a.R38_POLICY_SHA256,IK_RESIDUAL=a.R38_POLICY_SHA256)


def retained(slot=None):
    slot=old_eval.SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"D0_RETAINED")
    files=sorted(slot.iterdir())
    need(len(files)==34 and all(f.is_file() and not f.is_symlink() for f in files),"D0_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==MANIFEST and manifest["plan.json"]["sha256"]==PLAN_SHA,"D0_MANIFEST")
    plan=json.loads((slot/"plan.json").read_bytes())
    ledger,report=old_eval.replay(slot,plan)
    terminal=json.loads((slot/"terminal.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes())
    worker=json.loads((slot/"worker_claim.json").read_bytes())
    need(plan["source"]==dict(head=PARENT,tree=TREE)
         and claim["plan_sha256"]==worker["plan_sha256"]==terminal["plan_sha256"]==PLAN_SHA
         and terminal["status"]=="COMPLETE_EVALUATION" and terminal["worker_rc"]==0 and terminal["error"] is None
         and all(terminal[k]==x for k,x in ledger.items()) and ledger["complete"]
         and ledger["charged_controls"]==ledger["valid_controls"]==3072
         and terminal["optimizer_updates"]==terminal["training_transitions"]==0
         and done==dict(status="COMPLETE_EVALUATION",evaluation=manifest["evaluation.json"],ledger=ledger)
         and report==json.loads((slot/"evaluation.json").read_bytes()) and report["disposition"]=="HOLD_C1"
         and report["tracking"][r.LABEL]["passed"]==14 and not report["screens"][r.LABEL]["review_ready"],"D0_PRIOR_LEDGER")
    return dict(manifest_sha256=MANIFEST,plan_sha256=PLAN_SHA,terminal=manifest["terminal.json"],
                evaluation=manifest["evaluation.json"],ledger=ledger,disposition=report["disposition"]), (slot/"plan.json").read_bytes()


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    proof,oldraw=retained()
    historical=dict(head=PARENT,tree=TREE)
    old_admit=v.clone(old_eval.admission,dict(vars(old_eval),source_check=lambda h: historical if h==PARENT else None))
    previous,raw,files,env=old_admit(host_path,PARENT)
    need(terrain.canonical(previous)==oldraw,"D0_HISTORICAL_PLAN")
    plan={k:previous[k] for k in (*v3.MATERIAL_KEYS,"distribution_sources","prior_r2","prior_v41")}
    ref,lo,hi=arm_bounds(plan)
    plan.update(source=current,schema=SCHEMA,evaluation=contract(),prior_v41_eval=proof,
                arm_mapping=dict(reference=ref.tolist(),lower=lo.tolist(),upper=hi.tolist()),
                checkpoint_validation=dict(M37="historical_receipt_only",R38="live_policy_fullstate_and_ledger",
                                           V41_C1_4="live_policy_fullstate_and_ledger"),
                runtime_authorized=True,training_authorized=False,matched_eval_authorized=True,
                optimizer_updates=0,training_transitions=0,scientific_acceptance=False,parent_selected=None,
                continuation_authorized=False,pushes_disabled=True)
    return plan,raw,files,env

def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1",head).split()==[head,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==TREE
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"D0_SOURCE")
    allowed={"research/loco_manipulation/"+n for n in
             ("lm2_a_v42_d0.py","test_lm2_a_v42_d0.py","launch.sh","LM2_DESIGN.md")}
    changed=set(rt.git(root,"diff","--name-only",PARENT,head).splitlines())
    need(allowed<=changed<=allowed|lm2.GOVERNANCE,"D0_SCOPE")
    for name in changed:
        path=root/name
        need(path.is_file() and not path.is_symlink() and abi.blob(path.read_bytes())==rt.git(root,"rev-parse",head+":"+name),"D0_BLOB")
    return dict(head=head,tree=rt.git(root,"rev-parse",head+"^{tree}"))

def schedule():
    rows=[]
    for g,kind in enumerate(("pose","nominal")):
        conditions=[dict(condition=g*8+i,command_id=0,command=list(a.COMMANDS[0]),reset_kind=kind,
                         seed=SEED+g*8+i,lane=i,settle_controls=32,horizon=H) for i in range(8)]
        for mode in MODES[g:]+MODES[:g]:
            rows.append(dict(index=len(rows),group=g,mode=mode,command_id=0,reset_kind=kind,
                             command=list(a.COMMANDS[0]),conditions=conditions,charged_controls=8*H))
    return rows

def contract():
    return dict(schema=SCHEMA,episodes=64,quartets=16,horizon=H,controls_cap=CAP,batches=8,
                seed_range=[SEED,SEED+15],modes=list(MODES),deterministic=True,shared_reset=True,autoreset=False,
                ramp_controls=RAMP,residual_rad=RESIDUAL_RAD,mode_policy=dict(zip(MODES,("R38",r.LABEL,"R38","R38"))),
                assisted_only=True,learned_residual=False,
                stage=v.stage("C1"),fixed_command=list(a.COMMANDS[0]),settle_controls=32,
                tracking_abs_margin=list(a.TRACKING_ABS_MARGIN),tracking_relative_margin=.1,
                optimizer_updates=0,training_transitions=0,training_authorized=False,
                runtime_authorized=True,matched_eval_authorized=True,continuation_authorized=False,
                watchdog_seconds=DEADLINE,output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_cap_mib=rt.GPU_CAP,gpu_scheduling="owner_manual_no_process_probe")

def native_run(jax, jp, env, inference, params, init, job, default, caps, acaps, alim, ref, lo, hi, mode):
    """lax.map, not vmap: each lane's conditional physically stops stepping."""
    def lane(s):
        reset_arm=s.data.qpos[22:]
        def tick(carry, index):
            state, alive = carry
            def active(state):
                raw, _ = inference(params, deterministic=True)(state.obs, jax.random.PRNGKey(0))
                action=action_map(jp,raw,reset_arm,default,ref,lo,hi,mode,index)
                old_cmd = state.info["command"]
                old_last = state.info["last_act"]
                post = env.step(state, action)
                i, m, d = post.info, post.metrics, post.data
                terms = b.actual_terms(jp,env.env,post)
                t = {k: i[k] for k in pre.GATES}
                t.update(terrain_valid=m["terrain_valid"], active=1., valid=0., done=post.done,
                         terminal=i["lm2_terminal"], truncation=i["truncation"], steps=i["steps"],
                         command_id=i["lm2_command_id"], pose_seed=i["lm2_pose_seed"],
                         command_pre=old_cmd,command_post=i["command"],actor_command=post.obs["state"][9:12],
                         critic_command=post.obs["privileged_state"][9:12], action=action,raw_action=raw,last_act=i["last_act"],last_last_act=i["last_last_act"],ctrl=d.ctrl,
                         target=i["motor_targets"],force=d.qfrc_actuator[6:35],actuator_force=d.actuator_force,
                         qpos=d.qpos,qvel=d.qvel,tracking2=jp.stack([m["terrain_tracking_"+k+"2"] for k in ("x","y","yaw")]),
                         holder_error=terms["holder_error_m"],world_tilt=terms["holder_world_tilt_rad"],
                         pelvis_tilt=terms["holder_pelvis_tilt_rad"],height=m["terrain_height"],slip=m["terrain_slip"],
                         penetration=m["terrain_min_plane_dist"],joint_excess=m["terrain_joint_excess"],
                         ctrl_excess=m["terrain_ctrl_excess"],reward=post.reward,
                         native_reward=i["lm2_native_reward"],delta=i["lm2_delta"])
                t = {k: jp.asarray(t[k],jp.float32) for k in SHAPES}
                ok = ev.step_valid(jp,{k:t[k] for k in ev.SHAPES},job,default,caps,acaps,alim)&(t["steps"]==index+1)
                ok &= jp.all(jp.isfinite(raw)&(jp.abs(raw)<=1.000001)) & jp.all(t["last_act"]==action)
                ok &= jp.all(t["last_last_act"]==old_last)
                t["valid"] = ok.astype(jp.float32)
                return (post,ok&(post.done==0)),t
            def inactive(state):
                return (state,jp.asarray(False)),{k:jp.zeros(shape,jp.float32) for k,shape in SHAPES.items()}
            return jax.lax.cond(alive,active,inactive,state)
        _, trace = jax.lax.scan(tick,(s,jp.asarray(True)),jp.arange(H))
        return trace
    return jax.lax.map(lane,init)


def reduce_trace(t,job,default,caps,acaps,alim,plan,w):
    n=len(job["conditions"])
    need(set(t)==set(SHAPES) and all(x.shape==(n,H)+SHAPES[k] and x.dtype==np.float32 for k,x in t.items()),"D0_TRACE")
    ref,lo,hi=arm_bounds(plan)
    need(plan["arm_mapping"]==dict(reference=ref.tolist(),lower=lo.tolist(),upper=hi.tolist()),"D0_MAPPING_PIN")
    reset_arm=w["qpos"][:,None,22:].astype(np.float32)
    want=action_map(np,t["raw_action"],reset_arm,default,ref,lo,hi,MODES.index(job["mode"]),np.arange(H)[None,:,None])
    previous=np.concatenate((np.zeros((n,1,29),np.float32),t["action"][:,:-1]),axis=1)
    def verify(xp,trace,job,default,caps,acaps,alim):
        # Replay the original gates AND independent mapping/history predicates.
        base=ev.step_valid(xp,{k:trace[k] for k in ev.SHAPES},job,default,caps,acaps,alim)
        raw=trace["raw_action"]; action=trace["action"]
        good=(np.all(np.isfinite(raw)&(np.abs(raw)<=1.000001),axis=-1)
              & np.all(np.abs(action-want)<=2e-6,axis=-1)
              & np.all(action[...,:15]==raw[...,:15],axis=-1)
              & np.all(trace["last_act"]==action,axis=-1)
              & np.all(trace["last_last_act"]==previous,axis=-1))
        if job["mode"] not in ASSISTED:good &= np.all(action==raw,axis=-1)
        return base&good
    reduce=v.clone(ev.reduce_trace,dict(vars(ev),H=H,SHAPES=SHAPES,step_valid=verify))
    rows=v.clone(previous_eval.reduce_trace,dict(vars(previous_eval),base_reduce=reduce))(t,job,default,caps,acaps,alim)
    for i,row in enumerate(rows):
        if row["survived"]:
            q=t["qpos"][i,32:,22:].astype(np.float64)
            u=t["target"][i,32:,15:].astype(np.float64)
            row["arm_reference_target_rmse_rad"]=np.sqrt(np.mean((u-ref)**2,axis=0)).tolist()
            row["arm_reference_actual_rmse_rad"]=np.sqrt(np.mean((q-ref)**2,axis=0)).tolist()
            row["arm_tracking_rmse_per_joint_rad"]=np.sqrt(np.mean((q-u)**2,axis=0)).tolist()
            force=np.abs(t["force"][i,32:,15:])
            cap=np.max(np.abs(caps[15:]),axis=-1)
            row["arm_force_saturation_fraction"]=np.mean(force>=.95*cap,axis=0).tolist()
            row["arm_target_projection_excess_rad"]=float(np.max(np.maximum(np.maximum(lo-u,u-hi),0.)))
            # Counterfactual kinematics only: same measured post-state pelvis
            # and waist, substitute raw target / effective target / measured arms.
            # Actual success is still exclusively native holder_error/world_tilt.
            full=t["qpos"][i,32:].astype(np.float64)
            qw,qx,qy,qz=full[:,3:7].T
            up=np.stack((2*(qx*qz-qw*qy),2*(qy*qz+qw*qx),1-2*(qx*qx+qy*qy)),axis=-1)
            raw_q=default[15:]+.5*t["raw_action"][i,32:,15:].astype(np.float64)
            fk={}
            for name,arms in (("raw_target",raw_q),("effective_target",u),("actual",q)):
                err,cos=v41.forward(np,arms,full[:,19:22],up)
                tilt=np.arccos(np.clip(cos,-1,1))
                fk[name]=dict(position_rmse_m=np.sqrt(np.mean(np.sum(err**2,axis=-1),axis=0)).tolist(),
                              tilt_p95_deg=np.rad2deg(np.percentile(tilt,95,axis=0)).tolist())
            row["kinematic_counterfactual"]=fk
    return rows


def report_rows(rows):
    lookup={(row["mode"],row["condition"]):row for row in rows}
    need(len(lookup)==len(rows),"C1_DUPLICATE")
    full=set(lookup)=={(m,i) for m in MODES for i in range(16)}
    reviewed={m:[] for m in MODES}
    for i in range(16):
        ref=lookup.get(("R38",i))
        if ref is None:continue
        reviewed["R38"].append(dict(ref,tracking_pass=bool(ref["survived"])))
        for m in MODES[1:]:
            cand=lookup.get((m,i))
            if cand is None:continue
            need(all(cand[k]==ref[k] for k in ("command_id","reset_kind","seed","lane")),"D0_PAIR")
            good=ref["survived"] and cand["survived"]
            track=bool(good and a.tracking_retained(np,np.asarray(ref["metrics"]["tracking_rmse"]),
                                                     np.asarray(cand["metrics"]["tracking_rmse"])))
            reviewed[m].append(dict(cand,tracking_pass=track))
    tracking={m:dict(passed=sum(x["tracking_pass"] for x in rs),
                failed_seeds=[x["seed"] for x in rs if not x["tracking_pass"]]) for m,rs in reviewed.items()}
    screens={m:v.occupancy_review(v.stage("C1"),rs) for m,rs in reviewed.items()}
    # Separate physical holding from retention. This descriptive screen ignores
    # tracking only for diagnosis; the actual review gate above is unchanged.
    physical={m:v.occupancy_review(v.stage("C1"),[dict(x,tracking_pass=x["survived"]) for x in rs])
              for m,rs in reviewed.items()}
    descriptors={}
    for reset in ("pose","nominal"):
        paired=[i for i in range(16) if all((m,i) in lookup and lookup[m,i]["survived"] and lookup[m,i]["reset_kind"]==reset for m in MODES)]
        d={"survived_quartets":len(paired)}
        for m in MODES:
            rs=[lookup[m,i] for i in paired]
            d[m]=dict(holder_rmse_m=np.mean([z["metrics"]["holder_rmse_m"] for z in rs],axis=0).tolist(),
                      world_tilt_p95_deg=np.mean([z["metrics"]["world_tilt_p95_deg"] for z in rs],axis=0).tolist(),
                      tracking_rmse=np.mean([z["metrics"]["tracking_rmse"] for z in rs],axis=0).tolist(),
                      arm_target_tracking_rmse_rad=np.mean([z["arm_target_tracking_rmse_rad"] for z in rs],axis=0).tolist(),
                      settled_gate_controls=sum(z["c1_settled_controls"] for z in rs),
                      max_streak=max(z["c1_max_streak"] for z in rs),
                      max_settled_streak=max(z["c1_settled_streak"] for z in rs),
                      mean_slip=float(np.mean([z["metrics"]["mean_slip"] for z in rs]))) if rs else None
        descriptors[reset]=d
    eligible=[m for m in ASSISTED if screens[m]["review_ready"]]
    physical_only=[m for m in ASSISTED if physical[m]["review_ready"]]
    disposition=("INCOMPLETE" if not full else "ASSISTED_FEASIBILITY_REVIEW" if eligible
                 else "HOLD_LOCOMOTION" if physical_only else "HOLD_PHYSICAL_FEASIBILITY")
    return dict(disposition=disposition,physical_only_screens=physical,
                assisted_pass_modes=eligible if full else [],learned_skill_accepted=False,
                screens=screens,tracking=tracking,descriptors=descriptors,rows=rows,continuation_authorized=False,scientific_acceptance=False,parent_selected=None,next_stage_authorized=False)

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
        actual=reduce_trace(t,job,*read_constants(slot,plan),plan,w)
        need(actual==res["rows"],"EVAL_RESULT_REPLAY")
        rows.extend(actual)
        if any(x["first_fault"] is not None for x in actual):break
        completed+=1
    need(not paths and charged<=CAP,"EVAL_LEDGER_GAP")
    return dict(charged_controls=charged,dispatched_batches=dispatched,completed_batches=completed,
                active_controls=sum(r["active_controls"] for r in rows),valid_controls=sum(r["valid_controls"] for r in rows),
                completed_episodes=len(rows),complete=completed==8,accounting_verified=True),report_rows(rows)


def restore(api, plan, slot):
    from m462_typed_orbax_stage import checkpoint_parts
    jax,ser=api["jax"],api["serialization"]
    nets,original=pre.typed_parent(api,plan)
    policies={"R38":original}
    counts={"R38":a.R38_NORMALIZER_COUNT}
    roots={pilot4.LABEL:pilot4.SLOT,r.LABEL:r.SLOT}
    for c in candidates(plan):
        rec=c["policy"]
        raw=terrain.read_pinned(roots[c["label"]]/rec["name"],rec)
        rt.policy_schema(raw,c["normalizer_count"])
        decoded=checkpoint_parts(ser.msgpack_restore(raw))
        typed=tuple(ser.from_state_dict(x,y) for x,y in zip(original,decoded))
        for x,y in zip(decoded,typed):
            terrain.exact(jax,np,x,ser.to_state_dict(y),"EVAL_TYPED_"+c["label"])
        need(float(np.asarray(typed[0].count))==c["normalizer_count"],"EVAL_NORMALIZER")
        policies[c["label"]]=typed;counts[c["label"]]=c["normalizer_count"]
    need(set(policies)==set(MODES[:2]),"EVAL_R1_TYPED_MODES")
    terrain.record(slot/"typed_restore.json",dict(verified=True,policy_sha256=policy_pins(plan),
                   normalizer_counts=counts,optimizer_updates=0))
    return nets,policies


def evaluate(api,plan,slot):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,jp=api["jax"],api["jp"]
    nets,policies=restore(api,plan,slot)
    inference=api["networks"].make_inference_fn(nets)
    jobs=schedule()
    for g in range(2):
        group=jobs[g*4:g*4+4];job=group[0]
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and
             cfg.push_config.enable and float(cfg.action_scale)==.5,"EVAL_ORIGINAL_CONFIG")
        cfg.push_config.enable=False
        e=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=job["reset_kind"],fixed_command=tuple(job["command"]),
                  reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(e.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"EVAL_NATIVE_INVENTORY")
        limits=np.asarray([j["joint_range_rad"] for j in plan["mechanics"]["joints_declared"][15:]],np.float32)
        need(np.array_equal(limits,np.asarray(inv["jnt_range"],np.float32)[16:])
             and np.array_equal(limits,np.asarray(inv["actuator_ctrlrange"],np.float32)[15:])
             and np.all(np.asarray(inv["actuator_ctrllimited"])[15:]==1),"D0_COMPILED_ARM_LIMITS")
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
             and np.all(np.asarray(init.info["last_act"])==0) and np.all(np.asarray(init.info["last_last_act"])==0)
             and all(np.asarray(init.info[k]).shape==(n,) and np.all(np.asarray(init.info[k])==1) for k in pre.GATES),
             "EVAL_RESET_GATE")
        reset=dict(group=g,full_sha256=full_digest(jax,init),digests=prior.digest_reset(w),
                   witness=save_npz(slot/f"reset_{g:02d}.npz",w))
        # These params are runtime inputs of ONE executable, not closed-over
        # constants specialized by policy. Reset once, reuse the same pytree.
        ref,lo,hi=map(jp.asarray,arm_bounds(plan))
        def run(params,s,mode):
            return native_run(jax,jp,env,inference,params,s,job,default,caps,acaps,alim,ref,lo,hi,mode)
        compiled=jax.jit(run).lower(policies["R38"],init,jp.asarray(0,jp.int32)).compile()
        for selected in group:
            need(full_digest(jax,init)==reset["full_sha256"],"EVAL_RESET_CHANGED")
            mode=selected["mode"];idx=selected["index"]
            dispatch=terrain.record(dispatch_path(slot,selected,"dispatch"),dict(job=selected,reset=reset,
                                      policy_sha256=policy_pins(plan)[mode]))
            data=compiled(policies["R38" if mode in ASSISTED else mode],init,jp.asarray(MODES.index(mode),jp.int32))
            jax.block_until_ready(data)
            t={k:np.asarray(v) for k,v in data.items()}
            trace=save_npz(slot/f"trace_{idx:02d}.npz",t)
            rows=reduce_trace(t,selected,*read_constants(slot,plan),plan,w)
            terrain.record(dispatch_path(slot,selected,"result"),dict(dispatch=dispatch,trace=trace,rows=rows))
            need(not any(r["first_fault"] is not None for r in rows),"EVAL_TECHNICAL_FAULT")
        del compiled,init
    ledger,report=replay(slot,plan)
    need(ledger["completed_episodes"]==64 and ledger["charged_controls"]==CAP and ledger["complete"],"EVAL_FINAL")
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
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_a_v42_d0",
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
                             c["label"]:c["normalizer_count"] for c in candidates(plan)})),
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
    print(terrain.canonical({k:report[k] for k in ("tracking","screens","physical_only_screens","descriptors")}).decode(),flush=True)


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
        print(terrain.canonical(dict(status="HOST_V42_D0_PLAN_COMPLETE",source=plan["source"],
             plan_sha256=terrain.sha(terrain.canonical(plan)),contract=contract(),
             checkpoint_validation=plan["checkpoint_validation"],native_controls=0,
             optimizer_updates=0,training_transitions=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":main()
