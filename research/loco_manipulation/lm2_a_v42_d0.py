"""V4.2 diagnostics: shared one-use D0 feasibility / D1 graduated assistance, no learning.
Historical D0/D1 remain reproducible from exact Git commits.
Historical coordinated host plan stays held. New coord_train route is conditional on native preflight.
"""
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
D0_HEAD="7dbfc7800f504a9998b580b87343f59660fffec8"
D0_TREE="4f4c3975a2044cc5d5c97e902515a4e4ba7208df"
D0_MANIFEST="8218492675b5934c0306eca65a30dc099fe7c4f5073b3359a051a94901057ea6"
D0_PLAN_SHA="663b83990a6c2fac8e2781ca3b92caf8d09015da1b365412c25035da82ec731c"
D1_SCHEMA="IARL_LM2_A_V42_D1_ONCE_1"
D1_SLOT=terrain.STORAGE / ("iarl_lm2-a_v42_d1_once_"+a.LM2_HOST_SHA256)
D1_MODES=("R38","IK_BLEND_0125","IK_BLEND_025","IK_BLEND_050")
BLEND_LEVELS=(0.,.125,.25,.5)
ENVELOPE_POSITION_GAIN=.10
ENVELOPE_TILT_MARGIN_DEG=3.
D1_HEAD="588e3c79267f79ae9120511c5ba6a0472c35df89"
D1_TREE="f16356354d0ca3b3940bf04cbeded74867753e87"
D1_MANIFEST="4ec31e91f0fb37177b4ce8dab6aae6e1ce83836a5035e29944f3deb41032b040"
D1_PLAN_SHA="3df078e3a75c32f52452482be8a95068e2c98903ecef45449f780028ca80da49"
RESIDUAL_SCHEMA="IARL_LM2_A_V42_COORDINATED_HELD_1"
# Prospective command-change ceilings, NOT hardware limits or proven optimal.
COORD_CAP_RAD=(.04,)*12+(.06,)*3+(.125,)*14
COORD_TRACK_SIGMA=(.15,.15,.25)
COORD_WEIGHTS=dict(bilateral=2.,hold=1.,residual=-.10,target_rate=-.05,
                   torque_reserve=-.05,target_excess=-.5)



def phase_modes(phase):
    need(phase in ("d0","d1"),"V42_PHASE")
    return MODES if phase=="d0" else D1_MODES


def assisted_modes(phase):
    return ASSISTED if phase=="d0" else phase_modes(phase)[1:]


def phase_slot(phase):
    phase_modes(phase)
    return SLOT if phase=="d0" else D1_SLOT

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


def action_map(xp,raw,reset_arm,default,ref,lo,hi,mode,index,phase="d0"):
    """Clock 0 begins at measured reset arm (projected); alpha reaches one at c16.
    Residual is a bounded diagnostic perturbation from the frozen R38 output,
    not a learned residual or a new PPO action space.  No state overwrite.
    """
    alpha=xp.clip((xp.asarray(index,xp.float32)+1)/RAMP,0.,1.)
    if phase=="d1":
        # Interpolation from the contemporaneous R38 output, NOT a hold of the
        # reset arm. R38 raw action and its effective low-body action are intact.
        beta=alpha*xp.asarray(BLEND_LEVELS,dtype=xp.float32)[mode]
        raw_arm=raw[...,15:]
        ref_action=(ref-default[15:])/.5
        lower=(lo-default[15:])/.5;upper=(hi-default[15:])/.5
        arm=xp.clip(raw_arm+beta*(ref_action-raw_arm),lower,upper)
        return xp.concatenate((raw[...,:15],xp.where(mode==0,raw_arm,arm)),axis=-1)
    delta=xp.where(mode==3,RESIDUAL_RAD*xp.clip(raw[...,15:],-1.,1.),0.)
    goal=xp.clip(ref+delta,lo,hi)
    start=xp.clip(reset_arm,lo,hi)
    q=(1-alpha)*start+alpha*goal
    arm=xp.clip((q-default[15:])/.5,-1.,1.)
    return xp.concatenate((raw[...,:15],xp.where(mode>=2,arm,raw[...,15:])),axis=-1)


def candidates(plan,phase="d0"):
    if phase=="d1":return []
    records=plan["prior_v41"]["checkpoints"]
    need([c["label"] for c in records]==[r.LABEL],"D0_LABELS")
    return records


def policy_pins(plan,phase="d0"):
    if phase=="d1":return {m:a.R38_POLICY_SHA256 for m in D1_MODES}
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


def _d0_admission(host_path,current):
    rt.assert_host()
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

def retained_d0(slot=None):
    """Verify consumed D0 evidence, permitting roundoff only in descriptive FK."""
    slot=SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"D1_RETAINED")
    files=sorted(slot.iterdir())
    need(len(files)==40 and all(f.is_file() and not f.is_symlink() for f in files),"D1_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==D0_MANIFEST
         and manifest["plan.json"]["sha256"]==D0_PLAN_SHA,"D1_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    ledger,report=replay(slot,plan,phase="d0",portable_fk=True)
    t=json.loads((slot/"terminal.json").read_bytes());done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    typed=json.loads((slot/"typed_restore.json").read_bytes())
    need(plan["source"]==dict(head=D0_HEAD,tree=D0_TREE) and terrain.canonical(plan["evaluation"])==terrain.canonical(contract())
         and plan["optimizer_updates"]==plan["training_transitions"]==0
         and not plan["training_authorized"] and not plan["continuation_authorized"]
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==D0_PLAN_SHA
         and t["status"]=="COMPLETE_EVALUATION" and t["worker_rc"]==0 and t["error"] is None
         and t["optimizer_updates"]==t["training_transitions"]==0
         and all(t[k]==v for k,v in ledger.items()) and ledger["complete"]
         and ledger["charged_controls"]==4096 and ledger["active_controls"]==ledger["valid_controls"]==3977
         and ledger["completed_episodes"]==64
         and done==dict(status="COMPLETE_EVALUATION",evaluation=manifest["evaluation.json"],ledger=ledger)
         and typed==dict(verified=True,policy_sha256=policy_pins(plan),optimizer_updates=0,
                        normalizer_counts=dict(R38=a.R38_NORMALIZER_COUNT,**{c["label"]:c["normalizer_count"] for c in candidates(plan)}))
         and report==json.loads((slot/"evaluation.json").read_bytes())
         and report["disposition"]==t["disposition"]=="HOLD_PHYSICAL_FEASIBILITY"
         and not report["assisted_pass_modes"] and all(report["tracking"][m]["passed"]==0 for m in ASSISTED)
         and all(sum(r["survived"] for r in report["rows"] if r["mode"]==m)==12 for m in ASSISTED),
         "D1_D0_LEDGER")
    return dict(manifest_sha256=D0_MANIFEST,plan_sha256=D0_PLAN_SHA,terminal=manifest["terminal.json"],
                evaluation=manifest["evaluation.json"],ledger=ledger,disposition=report["disposition"]),raw


def _d1_admission(host_path,current):
    proof,oldraw=retained_d0()
    historical=dict(head=D0_HEAD,tree=D0_TREE)
    previous,raw,files,env=_d0_admission(host_path,historical)
    need(terrain.canonical(previous)==oldraw,"D1_HISTORICAL_PLAN")
    # D0's admission still validates all historical receipts and dependencies.
    # D1 restores only the frozen R38 actor; V4.1 is historical provenance.
    plan=dict(previous)
    plan.update(source=current,schema=D1_SCHEMA,evaluation=contract("d1"),prior_d0=proof)
    need(np.allclose(arm_bounds(plan)[1],np.asarray(plan["geometry"]["base_default_pose"],np.float32)[15:]-.5,rtol=0,atol=1e-7)
         and np.allclose(arm_bounds(plan)[2],np.asarray(plan["geometry"]["base_default_pose"],np.float32)[15:]+.5,rtol=0,atol=1e-7),
         "D1_BLEND_DOMAIN")
    return plan,raw,files,env


def retained_d1(slot=None):
    """Authenticate D1; only descriptive float64 roundoff is portable."""
    slot=D1_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"COORD_RETAINED")
    files=sorted(slot.iterdir())
    need(len(files)==40 and all(f.is_file() and not f.is_symlink() for f in files),"COORD_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==D1_MANIFEST
         and manifest["plan.json"]["sha256"]==D1_PLAN_SHA,"COORD_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    ledger,report=replay(slot,plan,"d1",portable_fk=True)
    t=json.loads((slot/"terminal.json").read_bytes());done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    typed=json.loads((slot/"typed_restore.json").read_bytes())
    need(plan["source"]==dict(head=D1_HEAD,tree=D1_TREE)
         and terrain.canonical(plan["evaluation"])==terrain.canonical(contract("d1"))
         and not plan["training_authorized"] and not plan["continuation_authorized"]
         and plan["optimizer_updates"]==plan["training_transitions"]==0
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==D1_PLAN_SHA
         and t["status"]=="COMPLETE_EVALUATION" and t["worker_rc"]==0 and t["error"] is None
         and t["optimizer_updates"]==t["training_transitions"]==0
         and all(t[k]==x for k,x in ledger.items()) and ledger["complete"]
         and ledger["charged_controls"]==ledger["active_controls"]==ledger["valid_controls"]==4096
         and ledger["completed_episodes"]==64
         and done==dict(status="COMPLETE_EVALUATION",evaluation=manifest["evaluation.json"],ledger=ledger)
         and typed==dict(verified=True,policy_sha256=policy_pins(plan,"d1"),optimizer_updates=0,
                        normalizer_counts=dict(R38=a.R38_NORMALIZER_COUNT))
         and report==json.loads((slot/"evaluation.json").read_bytes())
         and report["disposition"]==t["disposition"]=="HOLD_ASSISTANCE_ENVELOPE"
         and not report["assisted_pass_modes"] and not report["envelope_review_modes"]
         and [report["tracking"][m]["passed"] for m in D1_MODES]==[16,15,14,9],"COORD_D1_LEDGER")
    return dict(manifest_sha256=D1_MANIFEST,plan_sha256=D1_PLAN_SHA,terminal=manifest["terminal.json"],
                evaluation=manifest["evaluation.json"],ledger=ledger,disposition=report["disposition"]),raw


def coordinated_contract():
    return dict(schema=RESIDUAL_SCHEMA,parent=dict(policy_sha256=a.R38_POLICY_SHA256,
                fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT),
                base="freeze_actor_and_normalizer_on_actual_prestate",
                residual_actor="separate_29_dim_trainable_distribution_zero_mean_init",
                latent_distribution=dict(kind="diagonal_normal_then_tanh",initial_std=.15,
                    log_std_bounds=[math.log(.05),math.log(.5)],mean_head_init="zero",
                    sample_storage="pre_tanh_z",deterministic_zero_only=True),
                ppo_likelihood="sampled_latent_residual_pre_mapping_not_effective_action",
                action_history="effective_action", residual_caps_rad=list(COORD_CAP_RAD),
                action_scale_rad=.5, limit_rule="no_new_or_increased_base_target_excess",
                reward=dict(weights=COORD_WEIGHTS,positive_cap_per_control=.06,
                      position_sigma_m=.15,tilt_sigma_deg=30.,tracking_sigma=list(COORD_TRACK_SIGMA),
                      base="original_LM2_native_reward_without_V2_delta",
                      hold_ramp_controls=25,hold_min_dwell_controls=5,
                      quality_mix=dict(position=.25,tilt=.25,joint=.5),terminal_positive_zero=True,
                      fixed_ik_aux=False,lower_teacher_aux=False),
                stage=v.stage("C1"),strict_evaluation=contract("d1")["stage"],
                prospective_preflight=dict(controls_cap=262400,gradient_controls=262144,
                    lifecycle_controls=256,optimizer_updates=0,authorized=False),
                prospective_pilot=dict(authorized=False,rollouts=4,training_transitions=1048576,
                    optimizer_attempt_cap=96,validation_controls_cap=8192,matched_controls_cap=3072,
                    total_controls_cap=1059840,validation_seeds=list(range(26021501,26021517)),
                    matched_seeds=list(range(26021601,26021617)),horizon=64,
                    validation_each_rollout=True,checkpoint_roles=["BEST","FINAL"],
                    matched_unique_policies=True,lr_initial=1.25e-5,lr_min=3.125e-6,
                    kl_reduce=.01,kl_soft=.02,kl_hard=.03),
                prospective_checks=["native_frozen_base_identity_and_29d_residual_gradient",
                    "latent_logprob_and_ratio_identity_at_collection",
                    "physical_effective_action_and_history_no_worsened_target_excess",
                    "real_torso_and_foot_impact_telemetry_and_reward_component_replay",
                    "native_terminal_timeout_GAE_and_safety", "independent_validation_best_final"],
                native_controls_authorized=0,optimizer_updates_authorized=0,
                runtime_authorized=False,training_authorized=False,matched_eval_authorized=False,
                continuation_authorized=False,training_transitions=0)


def coordinated_bounds(plan):
    """All 29 original command intervals from authenticated model metadata."""
    d=np.asarray(plan["geometry"]["base_default_pose"],np.float32)
    js=plan["mechanics"]["joints_declared"]
    need(len(js)==29 and [j["name"] for j in js]==plan["mechanics"]["joints"],"COORD_JOINT_ORDER")
    limits=np.asarray([j["joint_range_rad"] for j in js],np.float32)
    lo=np.maximum(-1.,(limits[:,0]-d)/.5);hi=np.minimum(1.,(limits[:,1]-d)/.5)
    need(d.shape==lo.shape==hi.shape==(29,) and np.isfinite([d,lo,hi]).all() and np.all(lo<hi),"COORD_LIMITS")
    return lo,hi


def coordinated_action(xp,base_action,residual,lo,hi):
    """Post-tanh residual sample, not an IK overwrite. Zero is EXACT R38.
    Existing out-of-range base commands may only move inward or remain unchanged.
    Never claim that legacy base targets are all within physical joint range.
    PPO must score raw residual samples under their own distribution.
    """
    need(base_action.shape==residual.shape and base_action.shape[-1]==29
         and lo.shape==hi.shape==(29,),"COORD_ACTION_SHAPE")
    cap=xp.asarray(COORD_CAP_RAD,dtype=base_action.dtype)/.5
    offset=cap*xp.clip(residual,-1.,1.)
    return xp.clip(base_action+offset,xp.minimum(lo,base_action),xp.maximum(hi,base_action))


def residual_log_prob(xp,z,mean,log_std):
    """Reference latent PPO likelihood. Squashing/clipping of the executed motor
    action is NOT a Gaussian sample from the residual distribution.
    The native collector must store z and the behavior log-prob together.
    """
    need(z.shape==mean.shape==log_std.shape and z.shape[-1]==29,"COORD_LATENT_SHAPE")
    return -xp.sum(.5*((z-mean)*xp.exp(-log_std))**2+log_std+.5*math.log(2*math.pi),axis=-1)


def coordinated_reward(xp, error,tilt,tracking2,base_action,action,previous_action,
                       force,caps,lo,hi,streak,preclock,valid,terminal):
    """Proposed extra reward on REAL post-state. No fixed IK/posture reward.
    Replaces V2 delta, does not stack with it. No new physical termination.
    Invalid/padded/reset rows get no delta; true terminal gets no positive.
    Tracking modulation is smooth, not the independent matched retention gate.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==shape+(2,) and tracking2.shape==shape+(3,)
         and all(x.shape==shape+(29,) for x in (base_action,action,previous_action,force))
         and caps.shape==lo.shape==hi.shape==(29,)
         and all(x.shape==shape for x in (streak,preclock,valid,terminal)),"COORD_REWARD_SHAPE")
    p=1/(1+(error/.15)**2)
    t=1/(1+(tilt/math.radians(30.))**2)
    quality=.25*p+.25*t+.5*p*t
    track=xp.exp(-xp.mean(tracking2/xp.asarray(COORD_TRACK_SIGMA,dtype=error.dtype)**2,axis=-1))
    gate=xp.all((error<=.15)&(tilt<=math.radians(30.)),axis=-1)
    next_streak=xp.where(valid & ~terminal & gate,xp.where(preclock==0,0,streak)+1,0)
    rate=xp.where((preclock==0)[...,None],0.,.5*(action-previous_action))
    residual=.5*(action-base_action)
    # Use absolute target excess in normalized action units as soft cost,
    # separate from actual-joint limit penalty already in native reward.
    excess=xp.maximum(xp.maximum(lo-action,action-hi),0.)
    normalized_force=xp.abs(force)/caps
    raw=dict(bilateral=(.5*xp.mean(quality,axis=-1)+.5*xp.min(quality,axis=-1))*track,
             hold=xp.clip((next_streak-4)/21.,0.,1.)*track,
             residual=xp.mean(residual**2,axis=-1),
             target_rate=xp.sum(rate**2,axis=-1),
             torque_reserve=xp.mean(xp.maximum(normalized_force-.8,0.)**2,axis=-1),
             target_excess=xp.sum(excess**2,axis=-1))
    parts={k:xp.where(valid & (~terminal if w>0 else True),a.DT*w*raw[k],0.)
           for k,w in COORD_WEIGHTS.items()}
    return parts,next_streak


def coordinated_replay(slot, plan):
    """Offline counterfactual reward scoring (not learning or dynamics replay).
    D1 action changes are NOT samples of the proposed residual actor.
    """
    lo,hi=coordinated_bounds(plan)
    _,caps,_,_=read_constants(slot,plan);caps=np.max(np.abs(caps),axis=-1)
    stats={m:[] for m in D1_MODES}
    for job in schedule("d1"):
        receipt=json.loads(dispatch_path(slot,job,"result").read_bytes())
        t=load_npz(slot/f"trace_{job['index']:02d}.npz",receipt["trace"])
        streak=np.zeros(len(job["conditions"]),np.int32);parts=[]
        for i in range(H):
            p,streak=coordinated_reward(np,t["holder_error"][:,i],t["world_tilt"][:,i],
                t["tracking2"][:,i],t["raw_action"][:,i],t["action"][:,i],t["last_last_act"][:,i],
                t["force"][:,i],caps,lo,hi,streak,np.full(streak.shape,i),
                t["valid"][:,i]==1,t["terminal"][:,i]==1)
            parts.append(p)
        valid=t["valid"]==1
        residual_delta=sum(np.stack([p[k] for p in parts],axis=1) for k in COORD_WEIGHTS)
        excess=np.maximum(np.maximum(lo-t["action"],t["action"]-hi),0.)*.5
        stats[job["mode"]].append(dict(reset_kind=job["reset_kind"],controls=int(valid.sum()),
             recorded_reward_sum=float(np.sum(t["reward"][valid],dtype=np.float64)),
             native_reward_sum=float(np.sum(t["native_reward"][valid],dtype=np.float64)),
             proposed_reward_sum=float(np.sum((t["native_reward"]+residual_delta)[valid],dtype=np.float64)),
             proposed_parts_sum={k:float(np.sum(np.stack([p[k] for p in parts],axis=1)[valid],dtype=np.float64)) for k in COORD_WEIGHTS},
             target_excess_controls=int(np.sum(np.any(excess>1e-6,axis=-1)&valid)),
             max_target_excess_rad=float(np.max(excess[valid])),
             max_actual_joint_excess_rad=float(np.max(t["joint_excess"][valid])),
             proposed_positive_cap_verified=bool(np.all(sum(np.stack([p[k] for p in parts],axis=1) for k,w in COORD_WEIGHTS.items() if w>0)<=.060001))))
    return dict(scoring_only=True,learning_evidence=False,by_mode=stats)


def admission(host_path,head,phase="d0"):
    rt.assert_host()
    current=source_check(head,phase)
    if phase=="d0":return _d0_admission(host_path,current)
    if phase=="d1":return _d1_admission(host_path,current)
    need(phase=="coord","COORD_PHASE")
    proof,oldraw=retained_d1()
    previous,raw,files,env=_d1_admission(host_path,dict(head=D1_HEAD,tree=D1_TREE))
    need(terrain.canonical(previous)==oldraw,"COORD_HISTORICAL_PLAN")
    lo,hi=coordinated_bounds(previous)
    plan=dict(previous)
    plan.pop("evaluation")
    plan.update(source=current,schema=RESIDUAL_SCHEMA,contract=coordinated_contract(),
                prior_d1=proof,action_bounds=dict(lower=lo.tolist(),upper=hi.tolist()),
                offline_review=coordinated_replay(D1_SLOT,previous),
                runtime_authorized=False,matched_eval_authorized=False,training_authorized=False)
    return plan,raw,files,env


def source_check(head,phase="d0"):
    need(phase in ("d0","d1","coord","coord_train","coord_v43","coord_v44","coord_v45","stage2_v50","stage2_v51","tray_v60"),"COORD_PHASE")
    root=rt.ROOT
    parent,tree={"d0":(PARENT,TREE),"d1":(D0_HEAD,D0_TREE),"coord":(D1_HEAD,D1_TREE),
                 "coord_train":(COORD_HEAD,COORD_TREE),"coord_v43":(COORD_RUN_HEAD,COORD_RUN_TREE),
                 "coord_v44":(V43_RUN_HEAD,V43_RUN_TREE),"coord_v45":(V44_RUN_HEAD,V44_RUN_TREE),"stage2_v50":(V45_RUN_HEAD,V45_RUN_TREE),
                 "stage2_v51":(V50_RUN_HEAD,V50_RUN_TREE),"tray_v60":(V51_RUN_HEAD,V51_RUN_TREE)}[phase]
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1",head).split()==[head,parent]
         and rt.git(root,"rev-parse",parent+"^{tree}")==tree
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"D0_SOURCE")
    allowed={"research/loco_manipulation/"+n for n in
             ("lm2_a_v42_d0.py","test_lm2_a_v42_d0.py","launch.sh","LM2_DESIGN.md")}
    changed=set(rt.git(root,"diff","--name-only",parent,head).splitlines())
    need(allowed<=changed<=allowed|lm2.GOVERNANCE,"D0_SCOPE")
    for name in changed:
        path=root/name
        need(path.is_file() and not path.is_symlink() and abi.blob(path.read_bytes())==rt.git(root,"rev-parse",head+":"+name),"D0_BLOB")
    return dict(head=head,tree=rt.git(root,"rev-parse",head+"^{tree}"))

def schedule(phase="d0"):
    modes=phase_modes(phase)
    rows=[]
    for g,kind in enumerate(("pose","nominal")):
        conditions=[dict(condition=g*8+i,command_id=0,command=list(a.COMMANDS[0]),reset_kind=kind,
                         seed=SEED+g*8+i,lane=i,settle_controls=32,horizon=H) for i in range(8)]
        for mode in modes[g:]+modes[:g]:
            rows.append(dict(index=len(rows),group=g,mode=mode,command_id=0,reset_kind=kind,
                             command=list(a.COMMANDS[0]),conditions=conditions,charged_controls=8*H))
    return rows

def contract(phase="d0"):
    result=dict(schema=SCHEMA,episodes=64,quartets=16,horizon=H,controls_cap=CAP,batches=8,
                seed_range=[SEED,SEED+15],modes=list(MODES),deterministic=True,shared_reset=True,autoreset=False,
                ramp_controls=RAMP,residual_rad=RESIDUAL_RAD,mode_policy=dict(zip(MODES,("R38",r.LABEL,"R38","R38"))),
                assisted_only=True,learned_residual=False,
                stage=v.stage("C1"),fixed_command=list(a.COMMANDS[0]),settle_controls=32,
                tracking_abs_margin=list(a.TRACKING_ABS_MARGIN),tracking_relative_margin=.1,
                optimizer_updates=0,training_transitions=0,training_authorized=False,
                runtime_authorized=True,matched_eval_authorized=True,continuation_authorized=False,
                watchdog_seconds=DEADLINE,output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_cap_mib=rt.GPU_CAP,gpu_scheduling="owner_manual_no_process_probe")
    if phase=="d1":
        result.update(schema=D1_SCHEMA,modes=list(D1_MODES),mode_policy={m:"R38" for m in D1_MODES},
                      residual_rad=0.,blend_levels=list(BLEND_LEVELS),reference_mapping="raw_r38_to_fixed_ik",
                      envelope_position_gain=ENVELOPE_POSITION_GAIN,envelope_tilt_margin_deg=ENVELOPE_TILT_MARGIN_DEG)
    else:phase_modes(phase)
    return result


def native_run(jax, jp, env, inference, params, init, job, default, caps, acaps, alim, ref, lo, hi, mode, phase="d0"):
    """lax.map, not vmap: each lane's conditional physically stops stepping."""
    def lane(s):
        reset_arm=s.data.qpos[22:]
        def tick(carry, index):
            state, alive = carry
            def active(state):
                raw, _ = inference(params, deterministic=True)(state.obs, jax.random.PRNGKey(0))
                action=action_map(jp,raw,reset_arm,default,ref,lo,hi,mode,index,phase)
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


def reduce_trace(t,job,default,caps,acaps,alim,plan,w,phase="d0"):
    n=len(job["conditions"])
    need(set(t)==set(SHAPES) and all(x.shape==(n,H)+SHAPES[k] and x.dtype==np.float32 for k,x in t.items()),"D0_TRACE")
    ref,lo,hi=arm_bounds(plan)
    need(plan["arm_mapping"]==dict(reference=ref.tolist(),lower=lo.tolist(),upper=hi.tolist()),"D0_MAPPING_PIN")
    reset_arm=w["qpos"][:,None,22:].astype(np.float32)
    want=action_map(np,t["raw_action"],reset_arm,default,ref,lo,hi,phase_modes(phase).index(job["mode"]),np.arange(H)[None,:,None],phase)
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
        if job["mode"] not in assisted_modes(phase):good &= np.all(action==raw,axis=-1)
        return base&good
    reduce=v.clone(ev.reduce_trace,dict(vars(ev),H=H,SHAPES=SHAPES,step_valid=verify))
    rows=v.clone(previous_eval.reduce_trace,dict(vars(previous_eval),base_reduce=reduce))(t,job,default,caps,acaps,alim)
    for i,row in enumerate(rows):
        if phase=="d1":
            mask=t["valid"][i].astype(bool)
            if mask.any():
                q=t["qpos"][i,mask,3:7].astype(np.float64)
                tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
                delta=.5*(t["action"][i,mask,15:]-t["raw_action"][i,mask,15:])
                row["perturbation_rad_rms"]=float(np.sqrt(np.mean(delta.astype(np.float64)**2)))
                row["pelvis_tilt_p95_deg"]=float(np.percentile(tilt,95))
            else:
                row["perturbation_rad_rms"]=row["pelvis_tilt_p95_deg"]=None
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


def report_rows(rows,phase="d0"):
    modes=phase_modes(phase);assisted=assisted_modes(phase)
    lookup={(row["mode"],row["condition"]):row for row in rows}
    need(len(lookup)==len(rows),"C1_DUPLICATE")
    full=set(lookup)=={(m,i) for m in modes for i in range(16)}
    reviewed={m:[] for m in modes}
    for i in range(16):
        ref=lookup.get(("R38",i))
        if ref is None:continue
        reviewed["R38"].append(dict(ref,tracking_pass=bool(ref["survived"])))
        for m in modes[1:]:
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
        paired=[i for i in range(16) if all((m,i) in lookup and lookup[m,i]["survived"] and lookup[m,i]["reset_kind"]==reset for m in modes)]
        d={"survived_quartets":len(paired)}
        for m in modes:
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
    eligible=[m for m in assisted if screens[m]["review_ready"]]
    physical_only=[m for m in assisted if physical[m]["review_ready"]]
    disposition=("INCOMPLETE" if not full else "ASSISTED_FEASIBILITY_REVIEW" if eligible
                 else "HOLD_LOCOMOTION" if physical_only else "HOLD_PHYSICAL_FEASIBILITY")
    result=dict(disposition=disposition,physical_only_screens=physical,
                assisted_pass_modes=eligible if full else [],learned_skill_accepted=False,
                screens=screens,tracking=tracking,descriptors=descriptors,rows=rows,continuation_authorized=False,scientific_acceptance=False,parent_selected=None,next_stage_authorized=False)

    if phase=="d1":
        envelope={}
        for m in assisted:
            cohorts={}
            for g,kind in enumerate(("pose","nominal")):
                pairs=[(lookup[("R38",i)],lookup[(m,i)]) for i in range(g*8,g*8+8)
                       if ("R38",i) in lookup and (m,i) in lookup and lookup[("R38",i)]["survived"] and lookup[(m,i)]["survived"]]
                retained=sum(x["tracking_pass"] for x in reviewed[m] if x["reset_kind"]==kind)
                desc=dict(survived_pairs=len(pairs),tracking_pass=retained,passed=False)
                if pairs:
                    a0,a1=(np.mean([p[k]["metrics"]["holder_rmse_m"] for p in pairs],axis=0) for k in (0,1))
                    t0,t1=(np.mean([p[k]["metrics"]["world_tilt_p95_deg"] for p in pairs],axis=0) for k in (0,1))
                    desc.update(reference_position_m=a0.tolist(),candidate_position_m=a1.tolist(),
                                relative_position_gain=((a0-a1)/np.maximum(a0,1e-9)).tolist(),
                                reference_tilt_deg=t0.tolist(),candidate_tilt_deg=t1.tolist(),
                                passed=bool(len(pairs)==retained==8 and np.all(a1<=(1-ENVELOPE_POSITION_GAIN)*a0)
                                            and np.all(t1<=t0+ENVELOPE_TILT_MARGIN_DEG)))
                cohorts[kind]=desc
            envelope[m]=dict(cohorts=cohorts,review_ready=full and all(d["passed"] for d in cohorts.values()))
        result["retention_envelope"]=envelope
        result["envelope_review_modes"]=[m for m in assisted if envelope[m]["review_ready"]]
        # Partial improvements are never C1 mastery or training authority.
        if full and not eligible:
            result["disposition"]=("PARTIAL_ASSISTANCE_REVIEW" if result["envelope_review_modes"] else
                                   "HOLD_LOCOMOTION" if physical_only else "HOLD_ASSISTANCE_ENVELOPE")
    return result


def _portable_rows(actual,recorded,phase="d0"):
    """Only tolerate tiny float64 descriptive cross-platform roundoff."""
    if len(actual)!=len(recorded):return False
    for x,y in zip(actual,recorded):
        ignore={"kinematic_counterfactual"}
        if phase=="d1":
            ignore.add("pelvis_tilt_p95_deg")
            if "pelvis_tilt_p95_deg" not in x or "pelvis_tilt_p95_deg" not in y:return False
            aa=x["pelvis_tilt_p95_deg"];bb=y["pelvis_tilt_p95_deg"]
            if aa is None or bb is None:
                if aa is not bb:return False
            elif not (np.isfinite(aa) and np.isfinite(bb) and abs(aa-bb)<=1e-10):return False
        if {k:v for k,v in x.items() if k not in ignore}!={k:v for k,v in y.items() if k not in ignore}:return False
        a0=x.get("kinematic_counterfactual");a1=y.get("kinematic_counterfactual")
        if a0 is None or a1 is None:
            if a0!=a1:return False
            continue
        if set(a0)!=set(a1) or set(a0)!={"raw_target","effective_target","actual"}:return False
        for k in a0:
            if set(a0[k])!=set(a1[k]) or set(a0[k])!={"position_rmse_m","tilt_p95_deg"}:return False
            for field in a0[k]:
                aa=np.asarray(a0[k][field]);bb=np.asarray(a1[k][field])
                if aa.shape!=(2,) or bb.shape!=(2,) or not np.isfinite(aa).all() or not np.isfinite(bb).all() or not np.allclose(aa,bb,rtol=0,atol=1e-10):return False
    return True


def replay(slot,plan,phase="d0",portable_fk=False):
    paths=set(slot.glob("batch_*.json"));rows=[];dispatched=charged=completed=0;resets={}
    for job in schedule(phase):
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
        need(dispatch["policy_sha256"]==policy_pins(plan,phase)[job["mode"]],"EVAL_POLICY_PIN")
        charged+=job["charged_controls"];dispatched+=1
        if r not in paths:break
        paths.remove(r);res=json.loads(r.read_bytes())
        need(res["dispatch"]==terrain.receipt(d),"EVAL_RESULT_LINK")
        t=load_npz(slot/f"trace_{idx:02d}.npz",res["trace"])
        actual=reduce_trace(t,job,*read_constants(slot,plan),plan,w,phase)
        need(actual==res["rows"] or portable_fk and _portable_rows(actual,res["rows"],phase),"EVAL_RESULT_REPLAY")
        rows.extend(res["rows"] if portable_fk else actual)
        if any(x["first_fault"] is not None for x in actual):break
        completed+=1
    need(not paths and charged<=CAP,"EVAL_LEDGER_GAP")
    return dict(charged_controls=charged,dispatched_batches=dispatched,completed_batches=completed,
                active_controls=sum(r["active_controls"] for r in rows),valid_controls=sum(r["valid_controls"] for r in rows),
                completed_episodes=len(rows),complete=completed==8,accounting_verified=True),report_rows(rows,phase)


def restore(api, plan, slot, phase="d0"):
    from m462_typed_orbax_stage import checkpoint_parts
    jax,ser=api["jax"],api["serialization"]
    nets,original=pre.typed_parent(api,plan)
    policies={"R38":original}
    counts={"R38":a.R38_NORMALIZER_COUNT}
    roots={pilot4.LABEL:pilot4.SLOT,r.LABEL:r.SLOT}
    for c in candidates(plan,phase):
        rec=c["policy"]
        raw=terrain.read_pinned(roots[c["label"]]/rec["name"],rec)
        rt.policy_schema(raw,c["normalizer_count"])
        decoded=checkpoint_parts(ser.msgpack_restore(raw))
        typed=tuple(ser.from_state_dict(x,y) for x,y in zip(original,decoded))
        for x,y in zip(decoded,typed):
            terrain.exact(jax,np,x,ser.to_state_dict(y),"EVAL_TYPED_"+c["label"])
        need(float(np.asarray(typed[0].count))==c["normalizer_count"],"EVAL_NORMALIZER")
        policies[c["label"]]=typed;counts[c["label"]]=c["normalizer_count"]
    need(set(policies)==({"R38",r.LABEL} if phase=="d0" else {"R38"}),"EVAL_R1_TYPED_MODES")
    terrain.record(slot/"typed_restore.json",dict(verified=True,policy_sha256=policy_pins(plan,phase),
                   normalizer_counts=counts,optimizer_updates=0))
    return nets,policies


def evaluate(api,plan,slot,phase="d0"):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,jp=api["jax"],api["jp"]
    nets,policies=restore(api,plan,slot,phase)
    inference=api["networks"].make_inference_fn(nets)
    jobs=schedule(phase)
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
            return native_run(jax,jp,env,inference,params,s,job,default,caps,acaps,alim,ref,lo,hi,mode,phase)
        compiled=jax.jit(run).lower(policies["R38"],init,jp.asarray(0,jp.int32)).compile()
        for selected in group:
            need(full_digest(jax,init)==reset["full_sha256"],"EVAL_RESET_CHANGED")
            mode=selected["mode"];idx=selected["index"]
            dispatch=terrain.record(dispatch_path(slot,selected,"dispatch"),dict(job=selected,reset=reset,
                                      policy_sha256=policy_pins(plan,phase)[mode]))
            data=compiled(policies["R38" if mode in assisted_modes(phase) else mode],init,jp.asarray(phase_modes(phase).index(mode),jp.int32))
            jax.block_until_ready(data)
            t={k:np.asarray(v) for k,v in data.items()}
            trace=save_npz(slot/f"trace_{idx:02d}.npz",t)
            rows=reduce_trace(t,selected,*read_constants(slot,plan),plan,w,phase)
            terrain.record(dispatch_path(slot,selected,"result"),dict(dispatch=dispatch,trace=trace,rows=rows))
            need(not any(r["first_fault"] is not None for r in rows),"EVAL_TECHNICAL_FAULT")
        del compiled,init
    ledger,report=replay(slot,plan,phase)
    need(ledger["completed_episodes"]==64 and ledger["charged_controls"]==CAP and ledger["complete"],"EVAL_FINAL")
    rec=terrain.record(slot/"evaluation.json",report)
    terrain.record(slot/"worker_complete.json",dict(status="COMPLETE_EVALUATION",evaluation=rec,ledger=ledger))


def worker(slot,token,phase="d0"):
    rt.assert_host()
    need(slot==phase_slot(phase) and slot.resolve()==slot,"EVAL_SLOT")
    claim=json.loads((slot/"claim.json").read_bytes());raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    need(os.getppid()==claim["supervisor_pid"] and secrets.compare_digest(claim["token"],token)
         and claim["plan_sha256"]==terrain.sha(raw) and plan["matched_eval_authorized"]
         and not plan["training_authorized"] and plan["runtime_authorized"]
         and plan["optimizer_updates"]==plan["training_transitions"]==0,"EVAL_CLAIM")
    expected,host,files,env=admission(Path(plan["lm2_host_path"]),plan["source"]["head"],phase)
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
    evaluate(api,plan,slot,phase)


def supervise(host_path,head,phase="d0"):
    plan,host,files,env=admission(host_path,head,phase);slot=phase_slot(phase)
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
                "--worker",str(slot),"--token",token,"--phase",phase],cwd=rt.ROOT,env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:sample(gpu);time.sleep(1)
            rc=process.wait();sample(gpu)
        need(rc==0,"EVAL_WORKER_FAILED")
        ledger,report=replay(slot,plan,phase)
        done=json.loads((slot/"worker_complete.json").read_bytes())
        need(ledger["complete"] and done==dict(status="COMPLETE_EVALUATION",
                  evaluation=terrain.receipt(slot/"evaluation.json"),ledger=ledger)
             and report==json.loads((slot/"evaluation.json").read_bytes()),"EVAL_COMPLETE")
        typed=json.loads((slot/"typed_restore.json").read_bytes())
        need(typed==dict(verified=True,policy_sha256=policy_pins(plan,phase),optimizer_updates=0,
                         normalizer_counts=dict(R38=a.R38_NORMALIZER_COUNT,**{
                             c["label"]:c["normalizer_count"] for c in candidates(plan,phase)})),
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
    try:ledger,report=replay(slot,plan,phase)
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
    print(terrain.canonical({k:report[k] for k in ("tracking","screens","physical_only_screens","descriptors","retention_envelope","envelope_review_modes") if k in report}).decode(),flush=True)



# V4.2 COORD: new owner-authorized *conditional* PPO route in this shared module.
# Historical coord remains host-only; d0/d1 dispatch/replay semantics unchanged.
from . import lm2_a_ppo as cp_ppo, lm2_a_v3_r1_control as cp_kl
from . import lm2_a_v3_fit as cp_archive, lm2_checkpoints as cp_checkpoints
from . import lm2_a_v4_fit as cp_v4

COORD_HEAD="e77759c9b03efb1f43b92a9fa057513d830eae02"
COORD_TREE="b4af6eaef0403600bdc208ed13ae57e2cd5addba"
COORD_PLAN_SHA="8d723239182782519b50868dd5aef0f79d90f3aa1df68aa9c4318632417ae1fe"
COORD_RUN_SCHEMA="IARL_LM2_A_V42_COORD_PREFLIGHT_PPO_MATCHED_ONCE_1"
COORD_SLOT=terrain.STORAGE/("iarl_lm2-a_v42_coord_once_"+a.LM2_HOST_SHA256)
COORD_PREFLIGHT=262400
COORD_PHYSICAL=1322240 # preflight + four collections + val4 + matched reserve
COORD_ATTEMPTS=96
COORD_WATCHDOG=3600 # full preflight + PPO + five paired evaluations; same VRAM/log/disk caps
COORD_VAL_SEEDS=tuple(range(26021501,26021517))
COORD_TEST_SEEDS=tuple(range(26021601,26021617))
COORD_NATIVE_FIELDS=("coord_force","coord_target","coord_current","coord_previous",
                     "coord_torso_vz","coord_torso_wxy2","coord_foot_z")
COORD_SCALARS=tuple(pre.MASKS)+("clock","previous_streak","streak","error_l","error_r","tilt_l","tilt_r",
    "tracking_x2","tracking_y2","tracking_yaw2","native_reward","reward","torso_vz","torso_wxy2",
    "foot_dvz_l","foot_dvz_r","joint_excess","ctrl_excess","map_excess_increase","target_error",
    "history_error","base_identity_error","residual_cap_excess","residual_mse","rate_sum",
    "reserve_mse","target_excess_sum","log_prob","valid_boundary","base_action_max","residual_action_max"
    )+tuple("part_"+k for k in COORD_WEIGHTS)
COORD_GROUPS=tuple(COORD_SCALARS[i:i+8] for i in range(0,len(COORD_SCALARS),8))


def coord_run_contract():
    c=coordinated_contract()
    c.update(schema=COORD_RUN_SCHEMA, runtime_authorized=True,training_authorized=True,
             matched_eval_authorized=True,native_controls_authorized=COORD_PHYSICAL,
             optimizer_updates_authorized=COORD_ATTEMPTS,training_conditional_on="verified_native_preflight",
             prospective_preflight=dict(c["prospective_preflight"],authorized=True),
             prospective_pilot=dict(c["prospective_pilot"],authorized=True),
             architecture=dict(actor=[103,128,64,29],critic=[216,128,64,1],
                  hidden="tanh",zero_output_heads=True,normalizer="frozen_R38_no_updates",
                  value_loss_coefficient=.25,policy_clip=.2,gamma=.98,gae_lambda=.95,
                  reward_scaling=.1,entropy_cost=0.,max_grad_norm=1.),
             evaluation_charge="reserve_3072_once_unique_policies_actual_controls_reported",
             seeds=dict(preflight_and_init=26021421,pilot=a.TRAIN_SEED),
             evaluation_profile="physical_C1_deterministic_V2_reward_telemetry_only",
             watchdog_seconds=COORD_WATCHDOG,
             gpu_cap_mib=rt.GPU_CAP,output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
             free_reserve=rt.FREE_RESERVE,gpu_scheduling="owner_manual_no_process_probe")
    return c


def coord_admission(host_path,head):
    current=source_check(head,"coord_train")
    # Rebuild exact previously owner-returned host plan, NOT reinterpret its
    # runtime_authorized=false as GO. New authority belongs only to this child.
    oldsource=dict(head=COORD_HEAD,tree=COORD_TREE)
    held,raw,files,env=v.clone(admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==COORD_HEAD and p=="coord" else None))(
                    host_path,COORD_HEAD,"coord")
    need(terrain.sha(terrain.canonical(held))==COORD_PLAN_SHA,"COORD_HELD_PLAN_PIN")
    plan=dict(held,source=current,schema=COORD_RUN_SCHEMA,held_plan_sha256=COORD_PLAN_SHA,
              training=coord_run_contract(),runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=True,continuation_authorized=False,
              scientific_acceptance=False,parent_selected=None,optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def coord_schedule():
    def row(kind,r,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=int(kind=="sgd"),
                    pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144)]
    for r in range(1,5):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(3) for m in range(8))
        rows.append(row("validation",r,2048))
    rows.append(row("matched",4,3072))
    return [dict(index=i,**row) for i,row in enumerate(rows)]


def coord_decision(m,gn,finite,lr):
    need(cp_kl.valid_lr(lr),"COORD_LR_DOMAIN")
    ok=(finite is True and isinstance(gn,(int,float)) and math.isfinite(gn) and gn>=0
        and set(m)=={"loss","policy_loss","value_loss","diagnostic_approx_kl","diagnostic_clip_fraction",
                     "log_std_min","log_std_max"}
        and all(isinstance(x,(float,int)) and math.isfinite(x) for x in m.values()))
    if not ok:return "HARD_INVALID",lr
    if not (m["value_loss"]>=0 and m["diagnostic_approx_kl"]>=-1e-6
            and 0<=m["diagnostic_clip_fraction"]<=1
            and math.log(.05)-1e-6<=m["log_std_min"]<=m["log_std_max"]<=math.log(.5)+1e-6
            and math.isclose(m["loss"],m["policy_loss"]+m["value_loss"],abs_tol=2e-6,rel_tol=2e-6)):
        return "HARD_INVALID",lr
    q=m["diagnostic_approx_kl"]
    if q>cp_kl.HARD_KL:return "HARD_KL",lr
    nxt=max(cp_kl.MIN_LR,lr*.5) if q>cp_kl.REDUCE_KL else lr
    return ("SOFT_STOP" if q>=cp_kl.SOFT_KL else "UPDATE"),nxt


_cp_ns=dict(vars(cp_kl),schedule=coord_schedule,decision=coord_decision,
            PHYSICAL=COORD_PHYSICAL,ATTEMPTS=COORD_ATTEMPTS)
_cp_ns["stop_record"]=v.clone(cp_kl.stop_record,_cp_ns)
class CoordLedger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,coord_schedule())
        need(not cp_kl.hard_path(slot).exists(),"COORD_LEDGER_EXISTS")
    soft_stop=v.clone(cp_kl.Ledger.soft_stop,_cp_ns)
    hard_stop=v.clone(cp_kl.Ledger.hard_stop,_cp_ns)


def coord_net(xp,layers,x):
    for i in range(3):
        k=layers[str(i)]
        x=x@k["w"]+k["b"]
        if i<2:x=xp.tanh(x)
    return x


def coord_init(jax,xp,key):
    def build(key,widths):
        keys=jax.random.split(key,3)
        return {str(i):dict(w=(xp.zeros((n,m),xp.float32) if i==2 else
            jax.random.normal(keys[i],(n,m),xp.float32)/math.sqrt(n)),b=xp.zeros((m,),xp.float32))
            for i,(n,m) in enumerate(zip(widths,widths[1:]))}
    x,y=jax.random.split(key)
    return dict(policy=dict(layers=build(x,(103,128,64,29)),log_std=xp.full((29,),math.log(.15),xp.float32)),
                value=build(y,(216,128,64,1)))


def coord_actor(xp,p,obs,norm):
    x=(obs["state"]-norm.mean["state"])/norm.std["state"]
    mu=coord_net(xp,p["layers"],x)
    return mu,xp.broadcast_to(xp.clip(p["log_std"],math.log(.05),math.log(.5)),mu.shape)


def coord_critic(xp,p,obs,norm):
    x=(obs["privileged_state"]-norm.mean["privileged_state"])/norm.std["privileged_state"]
    return coord_net(xp,p,x)[...,0]


def coord_native_fields(jax,xp,e,state,action=None,command=None,source_step=None,source_clock=None):
    # Called on physical state BEFORE full-episode autoreset. Read actual
    # sensor data, actuator forces and original history, not synthetic proxies.
    post=b.fields(jax,xp,e,state,action,command,source_step,source_clock)
    d=post.data;i=post.info
    values=dict(coord_force=d.qfrc_actuator[6:35],coord_target=d.ctrl,
        coord_current=i["last_act"],coord_previous=i["last_last_act"],
        coord_torso_vz=e.get_global_linvel(d,"torso")[2],
        coord_torso_wxy2=xp.sum(e.get_gyro(d,"torso")[:2]**2),
        coord_foot_z=d.sensordata[e._foot_linvel_sensor_adr][:,2])
    need(values["coord_foot_z"].shape==(2,),"COORD_FEET_ABI")
    f=b.finite_tree(jax,xp,values)
    values.update(lm2_valid=i["lm2_valid"]*f,lm2_finite=i["lm2_finite"]*f)
    return post.replace(info={**i,**values},metrics={**post.metrics,
                         "lm2_valid":values["lm2_valid"],"lm2_finite":values["lm2_finite"]})


def coord_environment(api,plan):
    need(rt.NATIVE_AUTHORIZED,"COORD_NATIVE")
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
         and float(cfg.action_scale)==.5 and int(cfg.episode_length)==1000,"COORD_CONFIG")
    cfg.push_config.enable=False
    ns=dict(vars(b),fields=coord_native_fields)
    build=v.clone(b.build,ns);build.__kwdefaults__=b.build.__kwdefaults__
    native=build(rt.ROOT,cfg,plan["geometry"],fixed_command=(0.,0.,0.),reward_profile=a.REWARD_PROFILE_HELD)
    stage=v.stage("C1")
    proxy=SimpleNamespace(**vars(a));proxy.HORIZON=64
    proxy.episode_masks=lambda xp,term,clock:v.masks(stage,xp,term,clock)
    wrap_ns=dict(vars(b),a=proxy,TERMINAL_FIELDS=b.TERMINAL_FIELDS|frozenset(COORD_NATIVE_FIELDS))
    wrap_ns["wrapper_type"]=v.clone(b.wrapper_type,wrap_ns)
    wrap=v.clone(b.wrap_environment,wrap_ns);wrap.__kwdefaults__=b.wrap_environment.__kwdefaults__
    env=wrap(api["jax"],api["jp"],native,episode_length=64)
    return native,env,wrap_ns


def coord_kernels(api,native,env,wrap_ns,nets,base_parts,lo,hi):
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    norm,base_actor,_=base_parts
    default=xp.asarray(native._default_pose)
    caps=xp.max(xp.abs(native._lm2_caps),axis=-1)
    dist=nets.parametric_action_distribution
    # Frozen reference evaluated on each genuine prestate. No optimizer or
    # statistics update has access to the parent tensors.
    def base(obs):
        return jax.lax.stop_gradient(dist.mode(nets.policy_network.apply(norm,base_actor,obs)))
    l,h=xp.asarray(lo),xp.asarray(hi)
    cap=xp.asarray(COORD_CAP_RAD,xp.float32)
    boundary=v.clone(cp_ppo.boundary_audit,dict(vars(cp_ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=wrap_ns["TERMINAL_FIELDS"])))
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    def collector(n,t,lifecycle=False):
        @jax.jit
        def collect(params,state,streak,key):
            def tick(carry,_):
                s,old_streak,k=carry;k,sub=jax.random.split(k)
                prev_done=s.done!=0
                clock=xp.where(prev_done,0,s.info["steps"]).astype(xp.float32)
                old_streak=xp.where(prev_done,0,old_streak)
                prev=s.info["last_act"];old_foot=s.data.sensordata[:,native._foot_linvel_sensor_adr][:,:,2]
                ba=base(s.obs);mu,ls=coord_actor(xp,params["policy"],s.obs,norm)
                z=mu if lifecycle else mu+xp.exp(ls)*jax.random.normal(sub,mu.shape,mu.dtype)
                lp=residual_log_prob(xp,z,mu,ls)
                act=coordinated_action(xp,ba,xp.tanh(z),l,h)
                post=env.step(s,act);i=post.info
                err=xp.stack([i["lm2_left_error"],i["lm2_right_error"]],-1)
                tilt=xp.stack([i["lm2_left_tilt"],i["lm2_right_tilt"]],-1)
                tr=xp.stack([post.metrics["terrain_tracking_"+k+"2"] for k in ("x","y","yaw")],-1)
                valid=(i["lm2_valid"]==1)&(i["terrain_valid"]==1)
                term=i["lm2_terminal"]==1
                force=i["coord_force"]
                parts,st=coordinated_reward(xp,err,tilt,tr,ba,act,prev,force,caps,l,h,old_streak,clock,valid,term)
                reward=i["lm2_native_reward"]+sum(parts.values())
                excess=lambda u:xp.maximum(xp.maximum(l-u,u-h),0.)
                rate=xp.where((clock==0)[:,None],0.,.5*(act-prev))
                m={k:(1-post.done if k=="discount" else i[k]) for k in pre.MASKS}
                m.update(clock=clock,previous_streak=old_streak,streak=st,error_l=err[:,0],error_r=err[:,1],
                    tilt_l=tilt[:,0],tilt_r=tilt[:,1],tracking_x2=tr[:,0],tracking_y2=tr[:,1],tracking_yaw2=tr[:,2],
                    native_reward=i["lm2_native_reward"],reward=reward,torso_vz=i["coord_torso_vz"],
                    torso_wxy2=i["coord_torso_wxy2"],foot_dvz_l=i["coord_foot_z"][:,0]-old_foot[:,0],
                    foot_dvz_r=i["coord_foot_z"][:,1]-old_foot[:,1],
                    joint_excess=post.metrics["terrain_joint_excess"],ctrl_excess=post.metrics["terrain_ctrl_excess"],
                    map_excess_increase=xp.max(xp.maximum(excess(act)-excess(ba),0.),-1),
                    target_error=xp.max(xp.abs(i["coord_target"]-(default+.5*act)),-1),
                    history_error=xp.maximum(xp.max(xp.abs(i["coord_current"]-act),-1),
                                            xp.max(xp.abs(i["coord_previous"]-prev),-1)),
                    base_identity_error=xp.max(xp.abs(coordinated_action(xp,ba,xp.zeros_like(ba),l,h)-ba),-1),
                    residual_cap_excess=xp.max(xp.maximum(xp.abs(.5*(act-ba))-cap,0.),-1),
                    residual_mse=xp.mean((.5*(act-ba))**2,-1),rate_sum=xp.sum(rate**2,-1),
                    reserve_mse=xp.mean(xp.maximum(xp.abs(force)/caps-.8,0.)**2,-1),
                    target_excess_sum=xp.sum(excess(act)**2,-1),log_prob=lp,
                    valid_boundary=boundary(jax,xp,s,post) if lifecycle else xp.ones_like(reward),
                    base_action_max=xp.max(xp.abs(ba),-1),residual_action_max=xp.max(xp.abs(act),-1))
                m.update({"part_"+k:x for k,x in parts.items()})
                m={k:xp.asarray(x,xp.float32) for k,x in m.items()}
                # Stored latent sample is the PPO action. The physical target
                # is separate and never fed back into Gaussian likelihood.
                row=dict(obs=s.obs,next_obs=post.obs,z=z,old_lp=lp,m=m,
                         sample=dict(base=ba[:16],effective=act[:16],previous=prev[:16],force=force[:16],
                                     mu=mu[:16],log_std=ls[:16],z=z[:16]))
                return (post,st,k),row
            (state,streak,_),trace=jax.lax.scan(tick,(state,streak,key),None,length=t)
            return state,streak,jax.tree_util.tree_map(lambda x:xp.swapaxes(x,0,1),trace)
        return collect
    @jax.jit
    def lp_check(params,data):
        mu,ls=coord_actor(xp,params["policy"],data["obs"],norm)
        lp=residual_log_prob(xp,data["z"],mu,ls)
        return xp.max(xp.abs(lp-data["old_lp"])),b.finite_tree(jax,xp,(data,lp))
    def objective(params,batch):
        # Batch-major storage, stock pinned GAE is time-major. Preserve the
        # already validated Brax timeout masking instead of treating timeout
        # as true fall. No differentiation through returns/advantages.
        baseline=coord_critic(xp,params["value"],batch["obs"],norm)
        bootstrap=coord_critic(xp,params["value"],{k:x[:,-1] for k,x in batch["next_obs"].items()},norm)
        tr=batch["truncation"];term=(1-batch["discount"])*(1-tr)
        vs,adv=api["losses"].compute_gae(truncation=tr.T,termination=term.T,
            rewards=(.1*batch["reward"]).T,values=baseline.T,bootstrap_value=bootstrap,lambda_=.95,discount=.98)
        vs=jax.lax.stop_gradient(vs.T);adv=jax.lax.stop_gradient(adv.T)
        adv=(adv-xp.mean(adv))/(xp.std(adv)+1e-8)
        mu,ls=coord_actor(xp,params["policy"],batch["obs"],norm)
        lp=residual_log_prob(xp,batch["z"],mu,ls)
        logratio=lp-batch["old_lp"];ratio=xp.exp(logratio)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,.8,1.2)*adv))
        vl=.25*xp.mean((baseline-vs)**2)
        return pl+vl,dict(loss=pl+vl,policy_loss=pl,value_loss=vl,
            diagnostic_approx_kl=xp.mean(xp.expm1(logratio)-logratio),
            diagnostic_clip_fraction=xp.mean(xp.abs(ratio-1.)>.2),
            log_std_min=xp.min(ls),log_std_max=xp.max(ls))
    @jax.jit
    def gradient(params,batch):
        (loss,m),grads=jax.value_and_grad(objective,has_aux=True)(params,batch)
        gn=ox.global_norm(grads)
        head=grads["policy"]["layers"]["2"]
        channels=xp.sqrt(xp.sum(head["w"]**2,axis=0)+head["b"]**2)
        return grads,m,gn,b.finite_tree(jax,xp,(loss,m,grads,gn)),channels
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        delta=jax.tree_util.tree_map(lambda x:-lr*x,delta)
        p=ox.apply_updates(params,delta)
        p=dict(p,policy=dict(p["policy"],log_std=xp.clip(p["policy"]["log_std"],math.log(.05),math.log(.5))))
        return p,nxt,cp_ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(delta,p,nxt))
    return dict(base=base,reset=jax.jit(env.reset),collect=collector(8192,32),
                lifecycle=collector(4,64,True),tx=tx,gradient=gradient,update=update,lp_check=lp_check)


def coord_loss_data(data):
    return {**{k:data[k] for k in ("obs","next_obs","z","old_lp")},
            **{k:data["m"][k] for k in ("reward","discount","truncation")}}


def coord_reduce(m,n,t):
    need(set(m)==set(COORD_SCALARS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"COORD_TRACE_SCHEMA")
    summary=cp_ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    clock=m["clock"];st=m["streak"];prior=m["previous_streak"]
    term=m["lm2_terminal"]==1;valid=m["lm2_valid"]==1
    err=np.stack([m["error_l"],m["error_r"]],-1);tilt=np.stack([m["tilt_l"],m["tilt_r"]],-1)
    tracking=np.stack([m["tracking_x2"],m["tracking_y2"],m["tracking_yaw2"]],-1)
    p=1/(1+(err/.15)**2);q=1/(1+(tilt/math.radians(30.))**2)
    quality=.25*p+.25*q+.5*p*q
    track=np.exp(-np.mean(tracking/np.asarray(COORD_TRACK_SIGMA,np.float32)**2,axis=-1))
    gate=np.all((err<=.15)&(tilt<=math.radians(30.)),axis=-1)
    want=np.where(valid&~term&gate,np.where(clock==0,0,prior)+1,0)
    raw=dict(bilateral=(.5*np.mean(quality,-1)+.5*np.min(quality,-1))*track,
        hold=np.clip((want-4)/21.,0.,1.)*track,residual=m["residual_mse"],target_rate=m["rate_sum"],
        torque_reserve=m["reserve_mse"],target_excess=m["target_excess_sum"])
    ok=summary["all_valid"] and np.all(m["lm2_command_id"]==0) and np.all(m["valid_boundary"]==1)
    ok &= bool(np.all((clock>=0)&(clock<64)&(clock==np.floor(clock))) and np.all((prior>=0)&(prior<=clock))
        and np.all(st==want) and np.all((clock!=0)|(prior==0)) and np.all((clock!=0)|(m["rate_sum"]==0))
        and np.all(err>=0) and np.all((tilt>=0)&(tilt<=math.pi+1e-6)) and np.all(tracking>=0))
    if t>1:
        done=m["discount"][:,:-1]==0
        ok &= bool(np.all(clock[:,1:]==np.where(done,0,clock[:,:-1]+1))
                   and np.all(prior[:,1:]==np.where(done,0,st[:,:-1])))
    expected={k:np.where(valid&(~term if w>0 else True),a.DT*w*raw[k],0.) for k,w in COORD_WEIGHTS.items()}
    ok &= all(np.all(raw[k]>=0) and np.allclose(m["part_"+k],x,rtol=0,atol=2e-6) for k,x in expected.items())
    pos=sum(m["part_"+k] for k,w in COORD_WEIGHTS.items() if w>0)
    ok &= bool(np.all(pos<=.060001) and np.allclose(m["reward"],m["native_reward"]+sum(m["part_"+k] for k in COORD_WEIGHTS),rtol=0,atol=2e-6))
    ok &= all(np.all((m[k]>=0)&(m[k]<=2e-6)) for k in ("map_excess_increase","target_error","history_error",
                                                       "base_identity_error","residual_cap_excess"))
    ok &= bool(np.all(m["base_identity_error"]==0) and np.all(m["base_action_max"]<=1.000001)
               and np.all(m["residual_action_max"]<=1.000001) and np.all(m["torso_wxy2"]>=0))
    stats=dict(bilateral_gate_controls=int((gate&valid&~term).sum()),
               settled_gate_controls=int((gate&valid&~term&(clock>=32)).sum()),
               max_streak=int(st.max()),mean_reward=float(np.mean(m["reward"],dtype=np.float64)),
               mean_torso_vz2=float(np.mean(m["torso_vz"].astype(np.float64)**2)),
               mean_torso_wxy2=float(np.mean(m["torso_wxy2"],dtype=np.float64)),
               mean_foot_dvz2=[float(np.mean(m[k].astype(np.float64)**2)) for k in ("foot_dvz_l","foot_dvz_r")],
               max_target_excess=float(m["ctrl_excess"].max()),max_actual_joint_excess=float(m["joint_excess"].max()))
    return bool(ok),summary,stats


def coord_sample_ok(sample,m,lo,hi,caps):
    n=min(16,m["clock"].shape[0]);t=m["clock"].shape[1]
    need(set(sample)=={"base","effective","previous","force","mu","log_std","z"} and
         all(x.shape==(n,t,29) and x.dtype==np.float32 and np.isfinite(x).all() for x in sample.values()),"COORD_SAMPLE")
    b0=sample["base"];act=sample["effective"];z=sample["z"]
    if not np.all((sample["log_std"]>=math.log(.05)-1e-6)&(sample["log_std"]<=math.log(.5)+1e-6)):return False
    if not np.allclose(coordinated_action(np,b0,np.tanh(z),lo,hi),act,atol=2e-6,rtol=0):return False
    lp=residual_log_prob(np,z,sample["mu"],sample["log_std"])
    if not np.allclose(lp,m["log_prob"][:n],atol=2e-4,rtol=0):return False
    parts,st=coordinated_reward(np,np.stack([m["error_l"][:n],m["error_r"][:n]],-1),
        np.stack([m["tilt_l"][:n],m["tilt_r"][:n]],-1),
        np.stack([m["tracking_x2"][:n],m["tracking_y2"][:n],m["tracking_yaw2"][:n]],-1),
        b0,act,sample["previous"],sample["force"],caps,lo,hi,m["previous_streak"][:n],
        m["clock"][:n],m["lm2_valid"][:n]==1,m["lm2_terminal"][:n]==1)
    return bool(np.array_equal(st,m["streak"][:n]) and all(np.allclose(x,m["part_"+k][:n],atol=2e-6,rtol=0) for k,x in parts.items()))


def coord_collection_replay(slot,row,report):
    if row["kind"] in ("validation","matched"):return coord_eval_replay(slot,row,report)
    n,t=(4,64) if row["kind"]=="lifecycle" else (8192,32)
    m={}
    need(len(report["pins"])==len(COORD_GROUPS),"COORD_TRACE_GROUPS")
    for j,(keys,pin) in enumerate(zip(COORD_GROUPS,report["pins"])):
        name=f"coord_{row['index']:04d}_{j:02d}.npz"
        need(pin["name"]==name,"COORD_TRACE_NAME")
        x=load_npz(slot/name,pin);need(set(x)==set(keys),"COORD_TRACE_KEYS");m.update(x)
    name=f"coord_sample_{row['index']:04d}.npz";pin=report["sample"]
    need(pin["name"]==name,"COORD_SAMPLE_NAME")
    sample=load_npz(slot/name,pin)
    plan=json.loads((slot/"plan.json").read_bytes());lo,hi=coordinated_bounds(plan)
    caps=np.max(np.abs(read_constants(slot,plan)[1]),axis=-1)
    ok,summary,stats=coord_reduce(m,n,t)
    need(summary==report["summary"] and stats==report["physical"],"COORD_TRACE_REPLAY")
    ok &= coord_sample_ok(sample,m,lo,hi,caps)
    ok &= bool(report["finite"] is True and math.isfinite(report["lp_error"]) and report["lp_error"]<=2e-4)
    if row["kind"]=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["clock"]==63)) and
                   np.all(sample["z"]==0) and np.all(sample["base"]==sample["effective"]))
    if row["kind"]=="preflight":
        p=report["probe"];ch=np.asarray(p["channels"])
        ok &= bool(np.all(sample["mu"]==0) and np.allclose(sample["log_std"],math.log(.15),atol=1e-6,rtol=0))
        ok &= bool(p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
                   and p["finite"] is True and len(p["gradient_lanes"])==1024 and len(set(p["gradient_lanes"]))==1024
                   and all(type(i)==int and 0<=i<8192 for i in p["gradient_lanes"])
                   and ch.shape==(29,) and np.isfinite(ch).all() and np.all(ch>1e-10)
                   and coord_decision(p["metrics"],p["grad_norm"],p["finite"],cp_kl.INITIAL_LR)[0]=="UPDATE"
                   and p["metrics"]["diagnostic_approx_kl"]<=.005 and cp_v4.gae_ok(p["gae"]))
    else:need("probe" not in report,"COORD_UNEXPECTED_PROBE")
    return bool(ok)


def coord_archive_collection(api,k,params,slot,idx,kind,data,probe=None):
    n,t=(4,64) if kind=="lifecycle" else (8192,32)
    lp,finite=api["jax"].device_get(k["lp_check"](params,data))
    m={key:np.asarray(x,np.float32) for key,x in data["m"].items()}
    _,summary,stats=coord_reduce(m,n,t)
    pins=[cp_archive.archive(slot,f"coord_{idx:04d}_{j:02d}.npz",**{key:m[key] for key in keys})
          for j,keys in enumerate(COORD_GROUPS)]
    pin=cp_archive.archive(slot,f"coord_sample_{idx:04d}.npz",**{key:np.asarray(x,np.float32)
                                                             for key,x in data["sample"].items()})
    report=dict(pins=pins,sample=pin,summary=summary,physical=stats,finite=bool(finite),lp_error=float(lp))
    if probe is not None:report["probe"]=probe
    row=coord_schedule()[idx]
    return coord_collection_replay(slot,row,report),report


def coord_eval_jobs(row,modes):
    seeds=COORD_VAL_SEEDS if row["kind"]=="validation" else COORD_TEST_SEEDS
    need(modes[0]=="R38" and len(modes) in (2,3) and len(set(modes))==len(modes),"COORD_EVAL_MODES")
    jobs=[]
    for g,kind in enumerate(("pose","nominal")):
        conditions=[dict(condition=g*8+i,command_id=0,command=[0.,0.,0.],reset_kind=kind,
                         seed=seeds[g*8+i],lane=i,settle_controls=32,horizon=64) for i in range(8)]
        # Same initial state per mode. Alternate order by cohort.
        for mode in modes[g:]+modes[:g]:
            jobs.append(dict(index=len(jobs),group=g,mode=mode,command_id=0,reset_kind=kind,command=[0.,0.,0.],
                            conditions=conditions,charged_controls=512))
    return jobs


def coord_review(rows,modes):
    lookup={(r["mode"],r["condition"]):r for r in rows}
    need(len(lookup)==len(rows)==len(modes)*16 and set(lookup)=={(m,i) for m in modes for i in range(16)},"COORD_EVAL_ROWS")
    by={}
    for m in modes:
        pairs=[]
        for i in range(16):
            r=lookup[m,i];ref=lookup["R38",i]
            need(all(r[k]==ref[k] for k in ("seed","reset_kind","condition","lane")),"COORD_EVAL_PAIR")
            ret=bool(r["survived"] and ref["survived"] and a.tracking_retained(np,
                           np.asarray(ref["metrics"]["tracking_rmse"]),np.asarray(r["metrics"]["tracking_rmse"])))
            pairs.append(dict(r,tracking_pass=ret))
        by[m]=pairs
    physical={}
    for kind in ("pose","nominal"):
        # Only common surviving conditions enter descriptive comparisons; the
        # survival/retention and occupancy counts still include every episode.
        shared=[i for i in range(16) if lookup["R38",i]["reset_kind"]==kind
                   and all(lookup[m,i]["survived"] for m in modes)]
        physical[kind]=dict(paired_survivors=len(shared),by_mode={})
        for m in modes:
            use=[lookup[m,i] for i in shared]
            physical[kind]["by_mode"][m]=(dict(
                holder_rmse_m=np.mean([r["metrics"]["holder_rmse_m"] for r in use],axis=0).tolist(),
                world_tilt_p95_deg=np.mean([r["metrics"]["world_tilt_p95_deg"] for r in use],axis=0).tolist(),
                tracking_rmse=np.mean([r["metrics"]["tracking_rmse"] for r in use],axis=0).tolist(),
                target_tracking_rmse_rad=np.mean([r["arm_target_tracking_rmse_rad"] for r in use],axis=0).tolist(),
                settled_gate_controls=sum(r["c1_settled_controls"] for r in use),
                max_streak=max(r["c1_settled_streak"] for r in use)) if use else None)
    return dict(rows=by,tracking={m:sum(r["tracking_pass"] for r in rs) for m,rs in by.items()},
                physical=physical,c1={m:v.occupancy_review(v.stage("C1"),rs) for m,rs in by.items()},
                all_technical=not any(r["first_fault"] is not None for r in rows),
                reference_survived=sum(r["survived"] for r in by["R38"]),
                actual_active_controls=sum(r["active_controls"] for r in rows),
                actual_valid_controls=sum(r["valid_controls"] for r in rows),
                scientific_acceptance=False,continuation_authorized=False)


def coord_eval_replay(slot,row,report):
    modes=report["modes"]
    need(modes==(["R38","CANDIDATE"] if row["kind"]=="validation" else
                 ["R38"]+list(dict.fromkeys(report["roles"].values()))),"COORD_EVAL_ORDER")
    if row["kind"]=="matched":
        roles=json.loads((slot/"best_final.json").read_bytes())
        need(report["roles"]==roles["roles"] and report["policy_pins"]==roles["policy_pins"],"COORD_EVAL_ROLE_PIN")
    jobs=coord_eval_jobs(row,modes);plan=json.loads((slot/"plan.json").read_bytes())
    need(set(report["policy_pins"])==set(modes) and report["policy_pins"]["R38"]==a.R38_POLICY_SHA256
         and all(isinstance(x,str) and len(x)==64 for x in report["policy_pins"].values()),"COORD_EVAL_PIN")
    need(len(report["traces"])==len(jobs) and len(report["resets"])==2,"COORD_EVAL_TRACES")
    rows=[];idx=row["index"]
    for job,rec in zip(jobs,report["traces"]):
        g=job["group"];rr=report["resets"][g]
        name=f"coord_eval_{idx:04d}_reset_{g}.npz";need(rr["name"]==name,"COORD_EVAL_RESET_NAME")
        w=load_npz(slot/name,rr);validate_reset(w,job,plan["geometry"]["pose_target"])
        need(prior.digest_reset(w)==rr["digests"] and len(rr["full_sha256"])==64
             and rec["reset_full_sha256"]==rr["full_sha256"],"COORD_EVAL_RESET_PIN")
        name=f"coord_eval_{idx:04d}_trace_{job['index']:02d}.npz"
        need(rec["name"]==name,"COORD_EVAL_TRACE_NAME")
        trace=load_npz(slot/name,rec)
        rows.extend(previous_eval.reduce_trace(trace,job,*read_constants(slot,plan)))
    review=coord_review(rows,modes)
    need(review==report["review"] and report["actual_dispatched_controls"]==512*len(jobs)
         and report["actual_dispatched_controls"]<=row["physical_controls"],"COORD_EVAL_REPLAY")
    return bool(review["all_technical"] and review["reference_survived"]==16)


def coord_eval_api(api,plan,nets,base_parts,lo,hi):
    """Two fixed reset cohorts; cached same executable per cohort for all modes."""
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,xp=api["jax"],api["jp"];norm,actor,_=base_parts
    def inference(p,deterministic=True):
        need(deterministic,"COORD_EVAL_DETERMINISTIC")
        learner,enabled=p
        def act(obs,key):
            ba=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
            mu,_=coord_actor(xp,learner,obs,norm)
            corrected=coordinated_action(xp,ba,xp.tanh(mu),xp.asarray(lo),xp.asarray(hi))
            return xp.where(enabled,corrected,ba),{}
        return act
    cache=[]
    for g,kind in enumerate(("pose","nominal")):
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
             and float(cfg.action_scale)==.5,"COORD_EVAL_CONFIG")
        cfg.push_config.enable=False
        native=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=kind,fixed_command=(0.,0.,0.),
                       reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"COORD_EVAL_INVENTORY")
        env=EpisodeWrapper(native,episode_length=a.HORIZON,action_repeat=1)
        job=coord_eval_jobs(next(row for row in coord_schedule() if row["kind"]=="validation"),["R38","CANDIDATE"])[g*2]
        default,caps,acaps,alim=map(xp.asarray,(native._default_pose,native._lm2_caps,native._lm2_act_caps,native._lm2_act_limited))
        def make(env,job,default,caps,acaps,alim):
            def run(p,s):
                return previous_eval.native_run(jax,xp,env,inference,p,s,job,default,caps,acaps,alim)
            return jax.jit(jax.vmap(env.reset)),jax.jit(run)
        cache.append(make(env,job,default,caps,acaps,alim))
    return cache


def coord_run_eval(api,slot,ledger,row,modes,policy_actors,policy_pins,eval_api,roles=None):
    jax,xp=api["jax"],api["jp"]
    idx=ledger.begin(row["kind"],row["rollout"])
    need(idx==row["index"],"COORD_EVAL_INDEX")
    jobs=coord_eval_jobs(row,modes);traces=[];resets=[];rows=[]
    plan=json.loads((slot/"plan.json").read_bytes())
    for g in range(2):
        group=[j for j in jobs if j["group"]==g];job=group[0];reset,run=eval_api[g]
        init=reset(xp.stack([jax.random.PRNGKey(c["seed"]) for c in job["conditions"]]))
        jax.block_until_ready(init)
        witness=dict(prior.reset_witness(init),phase_dt=np.asarray(init.info["phase_dt"]),phase=np.asarray(init.info["phase"]))
        validate_reset(witness,job,plan["geometry"]["pose_target"])
        need(np.all(np.asarray(init.done)==0) and np.all(np.asarray(init.info["steps"])==0)
             and np.all(np.asarray(init.info["last_act"])==0) and np.all(np.asarray(init.info["last_last_act"])==0)
             and all(np.all(np.asarray(init.info[k])==1) for k in pre.GATES),"COORD_EVAL_RESET_GATE")
        digest=full_digest(jax,init)
        name=f"coord_eval_{idx:04d}_reset_{g}.npz";resets.append(dict(name=name,**save_npz(slot/name,witness),
                         full_sha256=digest,digests=prior.digest_reset(witness)))
        for j in group:
            need(full_digest(jax,init)==digest,"COORD_EVAL_SHARED_RESET")
            m=j["mode"];p=policy_actors[m]
            data=run((p,xp.asarray(m!="R38")),init);jax.block_until_ready(data)
            trace={k:np.asarray(x) for k,x in data.items()}
            name=f"coord_eval_{idx:04d}_trace_{j['index']:02d}.npz"
            traces.append(dict(name=name,**save_npz(slot/name,trace),reset_full_sha256=digest))
            reduced=previous_eval.reduce_trace(trace,j,*read_constants(slot,plan))
            rows.extend(reduced)
            # An invalid physical row is a hard fault, never evaluate another mode.
            need(not any(r["first_fault"] is not None for r in reduced),"COORD_EVAL_PHYSICAL_FAULT")
    review=coord_review(rows,modes)
    report=dict(modes=modes,policy_pins=policy_pins,resets=resets,traces=traces,review=review,
                actual_dispatched_controls=512*len(jobs))
    if roles is not None:report["roles"]=roles
    good=coord_eval_replay(slot,row,report)
    ledger.end(idx,good,report);need(good,"COORD_EVAL_GATE")
    return review


def coord_actor_bytes(api,p):
    return api["serialization"].to_bytes(p)


def coord_write_snapshot(api,slot,rollout,params,opt,adam,lr,key):
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(cp_ppo.adam_counter(api,opt)))==adam and 0<adam<=rollout*24,"COORD_SNAPSHOT_ADAM")
    tag=f"COORD_{rollout}";pol=coord_actor_bytes(api,params["policy"])
    state=dict(params=params,optimizer_state=opt,key=key,adam=adam,rollout=rollout,
               training_transitions=rollout*cp_ppo.CAP,normalizer_count=a.R38_NORMALIZER_COUNT,learning_rate=lr)
    full=ser.to_bytes(state)
    need(max(len(pol),len(full))<=rt.LOG_CAP,"COORD_SNAPSHOT_CAP")
    pn=f"policy_{tag}.msgpack";fn=f"fullstate_{tag}.msgpack"
    p=dict(name=pn,**terrain.write(slot/pn,pol));f=dict(name=fn,**terrain.write(slot/fn,full))
    terrain.exact(jax,np,params["policy"],ser.from_bytes(params["policy"],terrain.read_pinned(slot/pn,p)),"COORD_POLICY_TYPED")
    terrain.exact(jax,np,state,ser.from_bytes(state,terrain.read_pinned(slot/fn,f)),"COORD_FULL_TYPED")
    return dict(label=tag,rollout=rollout,policy=p,fullstate=f,adam=adam,training_transitions=rollout*cp_ppo.CAP,
                normalizer_count=a.R38_NORMALIZER_COUNT,parent_policy_sha256=a.R38_POLICY_SHA256,
                learning_rate=lr,resume_authorized=False,format="R38_frozen_plus_residual_actor")


def coord_snapshot_verify(slot,cp,ledger_adam,lr):
    rr=cp["rollout"];need(rr in (1,2,3,4) and cp["label"]==f"COORD_{rr}"
         and cp["policy"]["name"]==f"policy_COORD_{rr}.msgpack" and cp["fullstate"]["name"]==f"fullstate_COORD_{rr}.msgpack"
         and cp["training_transitions"]==rr*cp_ppo.CAP
         and cp["adam"]==ledger_adam and cp["learning_rate"]==lr and not cp["resume_authorized"]
         and cp["normalizer_count"]==a.R38_NORMALIZER_COUNT and cp["parent_policy_sha256"]==a.R38_POLICY_SHA256
         and cp["format"]=="R38_frozen_plus_residual_actor","COORD_SNAPSHOT_RECEIPT")
    pol,full=(rt._unpack(terrain.read_pinned(slot/cp[k]["name"],cp[k])) for k in ("policy","fullstate"))
    def layers(x,widths):
        need(set(x)=={"0","1","2"},"COORD_SNAPSHOT_LAYERS")
        for i,(n,m) in enumerate(zip(widths,widths[1:])):
            z=x[str(i)];need(set(z)=={"w","b"},"COORD_SNAPSHOT_LAYER")
            rt._f32(z["w"],(n,m),"COORD_W");rt._f32(z["b"],(m,),"COORD_B")
    need(set(pol)=={"layers","log_std"},"COORD_SNAPSHOT_ACTOR")
    layers(pol["layers"],(103,128,64,29));ls=rt._f32(pol["log_std"],(29,),"COORD_STD")
    need(np.all((ls>=math.log(.05)-1e-6)&(ls<=math.log(.5)+1e-6)),"COORD_SNAPSHOT_STD")
    need(set(full)=={"params","optimizer_state","key","adam","rollout","training_transitions",
                    "normalizer_count","learning_rate"} and int(full["adam"])==ledger_adam
         and full["rollout"]==rr and full["training_transitions"]==rr*cp_ppo.CAP
         and full["normalizer_count"]==a.R38_NORMALIZER_COUNT and full["learning_rate"]==lr,"COORD_FULLSTATE")
    rt.tree_exact(pol,full["params"]["policy"],"COORD_POLICY_FULL")
    layers(full["params"]["value"],(216,128,64,1))
    need(set(full["params"])=={"policy","value"} and np.asarray(full["key"]).shape==(2,)
         and np.asarray(full["key"]).dtype==np.uint32,"COORD_FULL_KEY")
    def adam_states(x):
        if not isinstance(x,dict):return []
        if set(x)=={"count","mu","nu"}:return [x]
        return [c for y in x.values() for c in adam_states(y)]
    states=adam_states(full["optimizer_state"])
    need(len(states)==1 and int(np.asarray(states[0]["count"]))==ledger_adam,"COORD_FULL_ADAM")
    def moments(x,y):
        if isinstance(y,dict):
            need(isinstance(x,dict) and set(x)==set(y),"COORD_MOMENT_TREE")
            for k in y:moments(x[k],y[k])
        else:rt._f32(x,np.asarray(y).shape,"COORD_MOMENT")
    for moment in ("mu","nu"):moments(states[0][moment],full["params"])
    return cp


_coord_replay=v.clone(cp_kl.replay,_cp_ns)
def coord_ledger_replay(slot):
    ledger,detail=_coord_replay(slot,collection_replay=coord_collection_replay)
    if train.evpath(slot,2,"dispatch").exists():
        p=json.loads((slot/"preflight_pass.json").read_bytes())
        need(p==dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")),"COORD_PREFLIGHT_RECEIPT")
    return ledger,detail


def coord_replay_ledger(slot):
    return coord_ledger_replay(slot)[0]


def coord_best_final(slot,detail):
    best=final=None;rank=None
    val=[x for x in detail["collections"] if x["row"]["kind"]=="validation"]
    for info in val:
        r=info["row"]["rollout"];report=info["report"]
        rows=report["review"]["rows"]["CANDIDATE"];newrank=cp_checkpoints.score(rows)
        improved=rank is None or newrank>rank
        path=slot/f"snapshot_{r:04d}.json"
        if improved or r==4:
            saved=json.loads(path.read_bytes());cp=saved["checkpoint"]
            sgd=[x["report"] for x in detail["sgd"] if x["row"]["rollout"]<=r]
            adam=len(sgd)
            # LR may change on a soft stop after the last applied Adam.
            soft=[x for x in detail["soft"] if x["row"]["rollout"]<=r]
            latest_sgd=max([x for x in detail["sgd"] if x["row"]["rollout"]<=r],key=lambda z:z["row"]["index"],default=None)
            latest_soft=max(soft,key=lambda z:z["row"]["index"],default=None)
            lr=(latest_soft["next_learning_rate"] if latest_soft and (not latest_sgd or
                  latest_soft["row"]["index"]>latest_sgd["row"]["index"]) else
                  latest_sgd["report"]["next_learning_rate"] if latest_sgd else cp_kl.INITIAL_LR)
            need(saved["rank"]==list(newrank) and cp["policy"]["sha256"]==report["policy_pins"]["CANDIDATE"],
                 "COORD_SNAPSHOT_RANK")
            coord_snapshot_verify(slot,cp,adam,lr)
            if improved:rank,best=newrank,cp
            if r==4:final=cp
        else:need(not path.exists(),"COORD_UNEXPECTED_SNAPSHOT")
    return best,final


def coord_checkpoints(slot):
    ledger,detail=coord_ledger_replay(slot);need(ledger["complete"],"COORD_CHECKPOINT_LEDGER")
    best,final=coord_best_final(slot,detail);need(best is not None and final is not None,"COORD_MISSING_SNAPSHOT")
    roles=json.loads((slot/"best_final.json").read_bytes())
    need(roles==coord_selected_roles(best,final),"COORD_ROLE_REPLAY")
    prefix=dict(ledger,charged_controls=ledger["charged_controls"]-3072,
                dispatched_events=ledger["dispatched_events"]-1,completed_events=ledger["completed_events"]-1,complete=False)
    need(json.loads((slot/"core_complete.json").read_bytes())==dict(status="PPO_CORE_COMPLETE",
         ledger=prefix,checkpoints=[best,final],continuation_authorized=False),"COORD_CORE_RECEIPT")
    return [best,final]


def coord_selected_roles(best,final):
    # Dedup by policy bytes, not by label or validation rank.
    by={};roles={}
    for role,cp in (("BEST",best),("FINAL",final)):
        digest=cp["policy"]["sha256"]
        if digest not in by:by[digest]=cp["label"]
        roles[role]=by[digest]
    pins=dict(R38=a.R38_POLICY_SHA256,**{label:digest for digest,label in by.items()})
    return dict(roles=roles,policy_pins=pins,matched_seeds=list(COORD_TEST_SEEDS),
                continuation_authorized=False)


def coord_review_summary(slot):
    ledger,detail=coord_ledger_replay(slot);need(ledger["complete"],"COORD_REVIEW_INCOMPLETE")
    matched=[x["report"] for x in detail["collections"] if x["row"]["kind"]=="matched"]
    need(len(matched)==1,"COORD_MATCHED_COUNT")
    r=matched[0]
    return dict(roles=r["roles"],tracking=r["review"]["tracking"],c1=r["review"]["c1"],physical=r["review"]["physical"],
                actual_matched_dispatch_controls=r["actual_dispatched_controls"],
                actual_matched_active_controls=r["review"]["actual_active_controls"],
                actual_matched_valid_controls=r["review"]["actual_valid_controls"],
                disposition="C1_PASS_REVIEW" if any(r["review"]["c1"][m]["review_ready"] for m in r["modes"] if m!="R38") else "HOLD_C1",
                scientific_acceptance=False,continuation_authorized=False)


def coord_fit(api,plan,slot,ledger):
    import inspect
    from brax.training import distribution
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==COORD_RUN_SCHEMA and plan["training_authorized"]
         and plan["runtime_authorized"] and plan["matched_eval_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(coord_run_contract()),"COORD_FIT_AUTH")
    jax,xp,ser=api["jax"],api["jp"],api["serialization"];host=jax.device_get
    cp_ppo.verify_stock(api["ppo_raw"])
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",api["networks"])):
        path=Path(inspect.getfile(mod)).resolve();pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},"COORD_DEP_PIN")
    nets,base_parts=pre.typed_parent(api,plan);norm=base_parts[0]
    frozen=terrain.sha(ser.to_bytes(base_parts))
    native,env,ns=coord_environment(api,plan)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    need(terrain.sha(terrain.canonical(inv))==INV_SHA and int(native._config.episode_length)==1000,"COORD_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    terrain.record(slot/"constants.json",dict(default=np.asarray(native._default_pose).tolist(),caps=np.asarray(native._lm2_caps).tolist(),
                    acaps=np.asarray(native._lm2_act_caps).tolist(),alim=np.asarray(native._lm2_act_limited).tolist()))
    lo,hi=coordinated_bounds(plan)
    need(plan["action_bounds"]==dict(lower=lo.tolist(),upper=hi.tolist()),"COORD_BOUNDS_PIN")
    k=coord_kernels(api,native,env,ns,nets,base_parts,lo,hi)
    initkey=jax.random.PRNGKey(26021421);key,sub=jax.random.split(initkey)
    params=coord_init(jax,xp,sub);opt=k["tx"].init(params)
    need(int(host(cp_ppo.adam_counter(api,opt)))==0,"COORD_FRESH_ADAM")
    terrain.record(slot/"typed_restore.json",dict(verified=True,base_policy_sha256=a.R38_POLICY_SHA256,
        base_fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
        parent_typed_digest=frozen,adam=0,optimizer_updates=0))
    def reset(n,key):
        s=k["reset"](jax.random.split(key,n))
        need(np.all(host(s.info["lm2_valid"])==1) and np.all(host(s.info["steps"])==0)
             and np.all(host(s.info["lm2_command_id"])==0) and np.all(host(s.info["last_act"])==0)
             and np.all(host(s.info["last_last_act"])==0)
             and all(np.all(host(s.info[g])==1) for g in pre.GATES),"COORD_RESET")
        abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
        if n==8192:
            pose=np.asarray(host(s.info["lm2_pose_seed"]))
            need(0<pose.sum()<8192,"COORD_RESET_EXPOSURE")
        return s,xp.zeros((n,),xp.float32)
    def first_prestate(s,data):
        terrain.exact(jax,np,s.obs,{k:x[:,0] for k,x in data["obs"].items()},"COORD_ACTUAL_PRESTATE")
    def gradients(p,batch):
        g,m,gn,finite,ch=k["gradient"](p,batch)
        return g,{key_:float(x) for key_,x in host(m).items()},float(host(gn)),bool(host(finite)),np.asarray(host(ch))
    # Lifecycle identity, actual wrapper time limit + restoration and 0 Adam.
    key,rk,ck=jax.random.split(key,3);state,st=reset(4,rk)
    idx=ledger.begin("lifecycle",0);_,_,data=k["lifecycle"](params,state,st,ck)
    first_prestate(state,data)
    good,rec=coord_archive_collection(api,k,params,slot,idx,"lifecycle",data)
    ledger.end(idx,good,rec);need(good,"COORD_LIFECYCLE_GATE")
    del data,state,st
    key,rk,ck,pk=jax.random.split(key,4);state,st=reset(8192,rk)
    idx=ledger.begin("preflight",0);_,_,data=k["collect"](params,state,st,ck)
    # Recompute transition gates/reward and likelihood BEFORE any gradient.
    first_prestate(state,data)
    m={key_:np.asarray(x,np.float32) for key_,x in data["m"].items()}
    lp,finite=host(k["lp_check"](params,data))
    need(coord_reduce(m,8192,32)[0] and bool(finite) and float(lp)<=2e-4,"COORD_PREFLIGHT_TRANSITION")
    ids=jax.random.permutation(pk,xp.arange(8192))[:1024]
    slim=coord_loss_data(data);batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    grads,metrics,gn,finite,channels=gradients(params,batch)
    probe=dict(metrics=metrics,grad_norm=gn,finite=finite,channels=channels.tolist(),adam=int(host(cp_ppo.adam_counter(api,opt))),
               normalizer_count=int(host(norm.count)),gae=cp_v4.gae_probe(api),
               gradient_lanes=np.asarray(host(ids)).tolist())
    good,rec=coord_archive_collection(api,k,params,slot,idx,"preflight",data,probe)
    ledger.end(idx,good,rec);need(good,"COORD_PREFLIGHT_GRADIENT")
    need(terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(cp_ppo.adam_counter(api,opt)))==0,
         "COORD_PREFLIGHT_FROZEN")
    for i in range(2):
        row=coord_schedule()[i];res=json.loads(train.evpath(slot,i,"result").read_bytes())
        need(res["ok"] and res["dispatch"]==terrain.receipt(train.evpath(slot,i,"dispatch"))
             and coord_collection_replay(slot,row,res["report"]),"COORD_PREFLIGHT_REPLAY")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")))
    print("LM2_COORD_PREFLIGHT_PASS",flush=True)
    del data,slim,batch,grads,state,st,m
    # Fresh independent pilot stream. Preflight samples cannot enter Adam.
    key,rk=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED));state,st=reset(8192,rk)
    adam=0;lr=cp_kl.INITIAL_LR;selector=cp_checkpoints.BestFinal(slot,COORD_VAL_SEEDS,COORD_TEST_SEEDS,4)
    eval_api=coord_eval_api(api,plan,nets,base_parts,lo,hi)
    for rollout in range(1,5):
        key,ck=jax.random.split(key)
        idx=ledger.begin("collect",rollout);prestate=state;state,st,data=k["collect"](params,state,st,ck)
        first_prestate(prestate,data);del prestate
        good,rec=coord_archive_collection(api,k,params,slot,idx,"collect",data)
        ledger.end(idx,good,rec);need(good,"COORD_COLLECTION")
        slim=coord_loss_data(data);del data
        for p in range(3):
            key,pk=jax.random.split(key)
            ids=jax.random.permutation(pk,xp.arange(8192,dtype=xp.int32)).reshape(8,1024)
            need(cp_archive.permutation_ok(np.asarray(host(ids))),"COORD_PERMUTATION")
            vals=[];soft=False
            for minibatch in range(8):
                batch=jax.tree_util.tree_map(lambda x:x[ids[minibatch]],slim)
                grads,m,gn,finite,_=gradients(params,batch)
                action,used=coord_decision(m,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(m,gn,finite,lr);raise RuntimeError("COORD_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(m,gn,finite,lr);soft=True;break
                vals.append(m["diagnostic_approx_kl"]);nxt,mean=cp_kl.after_update(used,vals,minibatch==7)
                idx=ledger.begin("sgd",rollout,p,minibatch)
                p_next,opt_next,count,ok=k["update"](params,opt,grads,xp.asarray(used,xp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=m,gradient_finite=finite,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"COORD_ADAM");params,opt,adam,lr=p_next,opt_next,count,nxt
            if soft:break
        del slim,batch,grads
        need(adam>0 and terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(norm.count))==a.R38_NORMALIZER_COUNT,
             "COORD_FROZEN_AFTER_ROLLOUT")
        row=coord_schedule()[ledger.index]
        digest=terrain.sha(coord_actor_bytes(api,params["policy"]))
        review=coord_run_eval(api,slot,ledger,row,["R38","CANDIDATE"],
                    dict(R38=params["policy"],CANDIDATE=params["policy"]),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        selector.observe(rollout,review["rows"]["CANDIDATE"],
                         lambda r:coord_write_snapshot(api,slot,r,params,opt,adam,lr,key))
        print("LM2_COORD_ROLLOUT",rollout,"/4","adam",adam,"lr",lr,flush=True)
    del state,st
    # Exact pre-matched ledger: all PPO and validation completed; verify actual
    # best/final typed receipts before permitting *any* final evaluation.
    led,detail=coord_ledger_replay(slot)
    need(ledger.index==len(coord_schedule())-1 and led["accounting_verified"] and
         led["charged_controls"]==COORD_PHYSICAL-3072 and led["training_transitions"]==1048576 and
         led["optimizer_updates"]==adam and led["skipped_optimizer_slots"]+adam==96,"COORD_CORE_COMPLETE")
    best,final=coord_best_final(slot,detail)
    need(best==selector.best and final==selector.final and best is not None and final is not None,"COORD_BEST_FINAL")
    roles=coord_selected_roles(best,final)
    terrain.record(slot/"core_complete.json",dict(status="PPO_CORE_COMPLETE",ledger=led,checkpoints=[best,final],
                   continuation_authorized=False))
    terrain.record(slot/"best_final.json",roles)
    modes=["R38"]+list(dict.fromkeys(roles["roles"].values()))
    actors={"R38":params["policy"]}
    for cp in (best,final):
        if cp["label"] in modes:
            raw=terrain.read_pinned(slot/cp["policy"]["name"],cp["policy"])
            actors[cp["label"]]=ser.from_bytes(params["policy"],raw)
            need(terrain.sha(coord_actor_bytes(api,actors[cp["label"]]))==cp["policy"]["sha256"],"COORD_EVAL_TYPED_READ")
    coord_run_eval(api,slot,ledger,coord_schedule()[ledger.index],modes,actors,roles["policy_pins"],eval_api,roles["roles"])
    need(terrain.sha(ser.to_bytes(base_parts))==frozen,"COORD_FINAL_FROZEN")
    return [best,final]


def coord_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=COORD_SLOT,PHYSICAL=COORD_PHYSICAL,ATTEMPTS=COORD_ATTEMPTS,
        WATCHDOG=COORD_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=coord_admission,Ledger=CoordLedger,replay_ledger=coord_replay_ledger,
        checkpoints=coord_checkpoints,review_summary=coord_review_summary)


def coord_worker(slot,token):
    # Exact existing worker claim/bootstrap/dep and final gates; only the
    # admitted training function is replaced in a private namespace.
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":coord_fit}))
    return v.clone(train.worker,ns)(slot,token,route=coord_route())


# V4.3 COORD: post-forensic whole-body residual PPO over frozen R38.
# Authenticates consumed V4.2-COORD (HOLD_C1, 320 files) and keeps all prior
# d0 / d1 / coord / coord_train schemas and replay functions 100% untouched.
COORD_RUN_HEAD="92f6f435af823e716d3fc2e7911e7f23053662b4"
COORD_RUN_TREE="4aa9e9a4dd9f3f4641d4c638823233378a38f50c"
COORD_RUN_MANIFEST="9ba8b0ca28ad5b65c96ff82d32937011afcb65038c04923b3ff4bf29b3813c64"
COORD_RUN_PLAN_SHA="cd4da99522fe0a34ffd7e88e4cc7cf85ae7ddd1d32a0e5fc770614b23f2f7b4d"
COORD_RUN_TERMINAL_SHA="4445e623345df41e13430e20a05758703347283205370ee5b7ce966a588636fd"
COORD_RUN_TRAINING_SHA="14a801b1b3fa95c685d958ceda2d6f0b422b9b2fec30fe93d0fb6545a84e7c8c"
COORD_RUN_BEST_SHA="559c45c1a5a0c5e4506a4335f8afebd3e7810a19f03af6bc6789f1b5507fc0dd"
COORD_RUN_FINAL_SHA="42a08748afd3fad72f4f59f28ab6c720cc4916686dae3afb2f6b084d4d68fbcc"

V43_SCHEMA="IARL_LM2_A_V43_COORD_PREFLIGHT_PPO_MATCHED_ONCE_1"
V43_SLOT=terrain.STORAGE/("iarl_lm2-a_v43_coord_once_"+a.LM2_HOST_SHA256)
V43_CAP_RAD=(.06,)*12+(.08,)*3+(.625,)*14
V43_STD_INIT=.20
V43_STD_MIN=.05
V43_STD_MAX=.35
V43_ACTOR_WIDTHS=(103,256,128,29)
V43_CRITIC_WIDTHS=(216,256,128,1)
V43_ROLLOUTS=12
V43_PASSES=4
V43_MINIBATCHES=8
V43_UPDATES_PER_ROLLOUT=V43_PASSES*V43_MINIBATCHES
V43_ATTEMPTS=V43_ROLLOUTS*V43_UPDATES_PER_ROLLOUT
V43_TRANSITIONS=V43_ROLLOUTS*cp_ppo.CAP
V43_VALIDATION_CONTROLS=V43_ROLLOUTS*2048
V43_MATCHED_RESERVE=3072
V43_PHYSICAL=COORD_PREFLIGHT+V43_TRANSITIONS+V43_VALIDATION_CONTROLS+V43_MATCHED_RESERVE
V43_WATCHDOG=3600
V43_INITIAL_LR=3.0e-4
V43_MIN_LR=1.0e-5
V43_MAX_LR=5.0e-4
V43_GAMMA=.99
V43_GAE_LAMBDA=.95
V43_VALUE_COEF=.5
V43_ENTROPY_COST=.002
V43_REWARD_SCALING=1.
V43_HOLD_RAMP=25.
V43_POS_SIGMAS_M=(.20,.06)
V43_TILT_SIGMAS_DEG=(35.,12.)
V43_REL_SIGMA_M=.10
V43_HEIGHT_SIGMA_M=.08
V43_WEIGHTS=dict(bilateral=1.30,pose_align=.60,hold=.80,stability=.30,
                 lower_residual=-.25,arm_residual=-.01,target_rate=-.03,
                 torque_reserve=-.05,target_excess=-.50)
V43_NATIVE_FIELDS=COORD_NATIVE_FIELDS+("v43_rel_error","v43_height_diff")
V43_SCALARS=tuple(pre.MASKS)+("clock","previous_streak","streak","error_l","error_r","tilt_l","tilt_r",
    "tracking_x2","tracking_y2","tracking_yaw2","orientation","posture_l","posture_r",
    "rel_error","height_diff","native_reward","reward","torso_vz","torso_wxy2",
    "foot_dvz_l","foot_dvz_r","joint_excess","ctrl_excess","map_excess_increase","target_error",
    "history_error","base_identity_error","residual_cap_excess","lower_residual_mse","arm_residual_mse",
    "rate_sum","reserve_mse","target_excess_sum","log_prob","valid_boundary",
    "base_action_max","residual_action_max")+tuple("part_"+k for k in V43_WEIGHTS)
V43_GROUPS=tuple(V43_SCALARS[i:i+8] for i in range(0,len(V43_SCALARS),8))


def retained_coord(slot=None):
    """Authenticate consumed 320-file V4.2-COORD PPO slot before V4.3 plan/run."""
    slot=COORD_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V43_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==320 and all(f.is_file() and not f.is_symlink() for f in files),"V43_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==COORD_RUN_MANIFEST
         and manifest["plan.json"]["sha256"]==COORD_RUN_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==COORD_RUN_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==COORD_RUN_TRAINING_SHA,"V43_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    t=json.loads((slot/"terminal.json").read_bytes())
    tr_rep=json.loads((slot/"training.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    ledger,_=coord_ledger_replay(slot)
    cps=coord_checkpoints(slot)
    rev=coord_review_summary(slot)
    need(plan["source"]==dict(head=COORD_RUN_HEAD,tree=COORD_RUN_TREE)
         and plan["schema"]==COORD_RUN_SCHEMA
         and terrain.canonical(plan["training"])==terrain.canonical(coord_run_contract())
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==COORD_RUN_PLAN_SHA
         and t["status"]=="COMPLETE_TRAINING" and t["worker_rc"]==0 and t["error"] is None
         and not t["scientific_acceptance"] and t["parent_selected"] is None
         and not t["matched_eval_authorized"]
         and all(t[k]==v_ for k,v_ in ledger.items())
         and ledger["complete"] and ledger["accounting_verified"]
         and ledger["charged_controls"]==COORD_PHYSICAL
         and ledger["training_transitions"]==1048576
         and ledger["optimizer_attempts"]==ledger["optimizer_updates"]==96
         and ledger["skipped_optimizer_slots"]==ledger["soft_stops"]==0
         and ledger["hard_gradient_stop"] is None
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and tr_rep["ledger"]==ledger and tr_rep["checkpoints"]==cps and tr_rep["pilot_review"]==rev
         and [c["label"] for c in cps]==["COORD_2","COORD_4"]
         and cps[0]["policy"]["sha256"]==COORD_RUN_BEST_SHA
         and cps[1]["policy"]["sha256"]==COORD_RUN_FINAL_SHA
         and rev["roles"]=={"BEST":"COORD_2","FINAL":"COORD_4"}
         and rev["disposition"]=="HOLD_C1"
         and rev["tracking"]=={"COORD_2":16,"COORD_4":16,"R38":16}
         and not rev["scientific_acceptance"] and not rev["continuation_authorized"],"V43_PRIOR_COORD_LEDGER")
    return dict(manifest_sha256=COORD_RUN_MANIFEST,plan_sha256=COORD_RUN_PLAN_SHA,
                terminal=manifest["terminal.json"],training=manifest["training.json"],
                ledger=ledger,roles=rev["roles"],policy_pins=dict(R38=a.R38_POLICY_SHA256,
                COORD_2=COORD_RUN_BEST_SHA,COORD_4=COORD_RUN_FINAL_SHA),
                disposition=rev["disposition"]),raw


def v43_action(xp,base_action,residual,lo,hi):
    """Expanded arm authority (0.625 rad) + tight lower/waist authority (0.06/0.08 rad).
    Zero residual is bit-exact R38; existing base target excess can never increase.
    """
    need(base_action.shape==residual.shape and base_action.shape[-1]==29
         and lo.shape==hi.shape==(29,),"V43_ACTION_SHAPE")
    cap=xp.asarray(V43_CAP_RAD,dtype=base_action.dtype)/.5
    offset=cap*xp.clip(residual,-1.,1.)
    return xp.clip(base_action+offset,xp.minimum(lo,base_action),xp.maximum(hi,base_action))


def v43_entropy(xp,log_std):
    return xp.sum(log_std+.5*math.log(2.*math.pi*math.e),axis=-1)


def v43_reward(xp,error,tilt,tracking2,orientation,posture_lr,rel_error,height_diff,
               torso_vz,torso_wxy2,foot_dvz_lr,base_action,action,previous_action,
               force,caps,lo,hi,streak,preclock,valid,terminal):
    """Multi-scale C1 acquisition + hold + 3D wrist/tray alignment + SteadyTray stability.
    Replaces V2 delta on top of original LM2 native reward. Positive sum <= 0.06/control.
    Immediate zero-deadzone hold ramp rewards maintaining pose from control 0 onward.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==posture_lr.shape==foot_dvz_lr.shape==shape+(2,)
         and tracking2.shape==shape+(3,)
         and all(x.shape==shape+(29,) for x in (base_action,action,previous_action,force))
         and caps.shape==lo.shape==hi.shape==(29,)
         and all(x.shape==shape for x in (orientation,rel_error,height_diff,torso_vz,torso_wxy2,
                                          streak,preclock,valid,terminal)),"V43_REWARD_SHAPE")
    p=.5/(1.+(error/V43_POS_SIGMAS_M[0])**2)+.5/(1.+(error/V43_POS_SIGMAS_M[1])**2)
    t=(.5/(1.+(tilt/math.radians(V43_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1.+(tilt/math.radians(V43_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*t+.5*p*t
    track=xp.exp(-xp.mean(tracking2/xp.asarray(COORD_TRACK_SIGMA,dtype=error.dtype)**2,axis=-1))
    gate=xp.all((error<=.15)&(tilt<=math.radians(30.)),axis=-1)
    next_streak=xp.where(valid & ~terminal & gate,xp.where(preclock==0,0,streak)+1,0)
    posture_bi=.5*xp.mean(posture_lr,axis=-1)+.5*xp.min(posture_lr,axis=-1)
    geom=.5/(1.+(rel_error/V43_REL_SIGMA_M)**2)+.5/(1.+(height_diff/V43_HEIGHT_SIGMA_M)**2)
    pose_align=(.40*xp.clip(orientation,0.,1.)+.35*xp.clip(posture_bi,0.,1.)+.25*geom)*track
    torso_stab=xp.exp(-2.*torso_vz**2-.5*torso_wxy2)
    foot_stab=xp.exp(-5.*xp.mean(foot_dvz_lr**2,axis=-1))
    stability=(.5*torso_stab+.5*foot_stab)*track
    rate=xp.where((preclock==0)[...,None],0.,.5*(action-previous_action))
    residual=.5*(action-base_action)
    excess=xp.maximum(xp.maximum(lo-action,action-hi),0.)
    normalized_force=xp.abs(force)/caps
    raw=dict(bilateral=(.5*xp.mean(quality,axis=-1)+.5*xp.min(quality,axis=-1))*track,
             pose_align=pose_align,
             hold=xp.clip(next_streak/V43_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             lower_residual=xp.mean(residual[...,:15]**2,axis=-1),
             arm_residual=xp.mean(residual[...,15:]**2,axis=-1),
             target_rate=xp.sum(rate**2,axis=-1),
             torque_reserve=xp.mean(xp.maximum(normalized_force-.8,0.)**2,axis=-1),
             target_excess=xp.sum(excess**2,axis=-1))
    parts={k:xp.where(valid & (~terminal if w>0 else True),a.DT*w*raw[k],0.)
           for k,w in V43_WEIGHTS.items()}
    return parts,next_streak


def v43_run_contract():
    return dict(schema=V43_SCHEMA,
                parent=dict(policy_sha256=a.R38_POLICY_SHA256,
                    fullstate_sha256=a.R38_FULLSTATE_SHA256,
                    normalizer_count=a.R38_NORMALIZER_COUNT,
                    prior_coord_not_resumed=True),
                consumed_v42_coord=dict(head=COORD_RUN_HEAD,tree=COORD_RUN_TREE,
                    manifest_sha256=COORD_RUN_MANIFEST,plan_sha256=COORD_RUN_PLAN_SHA,
                    terminal_sha256=COORD_RUN_TERMINAL_SHA,training_sha256=COORD_RUN_TRAINING_SHA,
                    disposition="HOLD_C1"),
                base="freeze_actor_and_normalizer_on_actual_prestate",
                residual_actor="separate_29_dim_trainable_distribution_zero_mean_init",
                latent_distribution=dict(kind="diagonal_normal_then_tanh",
                    initial_std=V43_STD_INIT,
                    log_std_bounds=[math.log(V43_STD_MIN),math.log(V43_STD_MAX)],
                    mean_head_init="zero",sample_storage="pre_tanh_z",deterministic_zero_only=True),
                ppo_likelihood="sampled_latent_residual_pre_mapping_not_effective_action",
                action_history="effective_action",
                residual_caps_rad=list(V43_CAP_RAD),
                action_scale_rad=.5,
                limit_rule="no_new_or_increased_base_target_excess",
                reward=dict(weights=V43_WEIGHTS,positive_cap_per_control=.06,
                    position_sigmas_m=list(V43_POS_SIGMAS_M),
                    tilt_sigmas_deg=list(V43_TILT_SIGMAS_DEG),
                    rel_sigma_m=V43_REL_SIGMA_M,height_sigma_m=V43_HEIGHT_SIGMA_M,
                    tracking_sigma=list(COORD_TRACK_SIGMA),
                    base="original_LM2_native_reward_without_V2_delta",
                    hold_ramp_controls=int(V43_HOLD_RAMP),hold_min_dwell_controls=1,
                    quality_mix=dict(position=.25,tilt=.25,joint=.5),
                    pose_align_mix=dict(orientation_so3=.40,arm_posture=.35,bimanual_geometry=.25),
                    stability_mix=dict(torso_vel=.50,foot_impact=.50),
                    terminal_positive_zero=True,fixed_ik_aux=False,lower_teacher_aux=False),
                stage=v.stage("C1"),
                strict_evaluation=contract("d1")["stage"],
                prospective_preflight=dict(controls_cap=COORD_PREFLIGHT,gradient_controls=262144,
                    lifecycle_controls=256,optimizer_updates=0,authorized=True),
                prospective_pilot=dict(authorized=True,rollouts=V43_ROLLOUTS,
                    passes_per_rollout=V43_PASSES,minibatches=V43_MINIBATCHES,
                    training_transitions=V43_TRANSITIONS,
                    optimizer_attempt_cap=V43_ATTEMPTS,
                    validation_controls_cap=V43_VALIDATION_CONTROLS,
                    matched_controls_cap=V43_MATCHED_RESERVE,
                    total_controls_cap=V43_TRANSITIONS+V43_VALIDATION_CONTROLS+V43_MATCHED_RESERVE,
                    validation_seeds=list(COORD_VAL_SEEDS),matched_seeds=list(COORD_TEST_SEEDS),
                    horizon=64,validation_each_rollout=True,checkpoint_roles=["BEST","FINAL"],
                    matched_unique_policies=True,
                    lr_initial=V43_INITIAL_LR,lr_min=V43_MIN_LR,lr_max=V43_MAX_LR,
                    kl_low=cp_kl.LOW_KL,kl_reduce=cp_kl.REDUCE_KL,
                    kl_soft=cp_kl.SOFT_KL,kl_hard=cp_kl.HARD_KL),
                architecture=dict(actor=list(V43_ACTOR_WIDTHS),critic=list(V43_CRITIC_WIDTHS),
                    hidden="tanh",zero_output_heads=True,normalizer="frozen_R38_no_updates",
                    value_loss_coefficient=V43_VALUE_COEF,policy_clip=.2,
                    gamma=V43_GAMMA,gae_lambda=V43_GAE_LAMBDA,
                    reward_scaling=V43_REWARD_SCALING,entropy_cost=V43_ENTROPY_COST,
                    max_grad_norm=1.),
                evaluation_charge="reserve_3072_once_unique_policies_actual_controls_reported",
                seeds=dict(preflight_and_init=26021421,pilot=a.TRAIN_SEED),
                evaluation_profile="physical_C1_deterministic_V2_reward_telemetry_only",
                training_conditional_on="verified_native_preflight",
                native_controls_authorized=V43_PHYSICAL,
                optimizer_updates_authorized=V43_ATTEMPTS,
                runtime_authorized=True,training_authorized=True,
                matched_eval_authorized=True,continuation_authorized=False,
                training_transitions=0,
                watchdog_seconds=V43_WATCHDOG,gpu_cap_mib=rt.GPU_CAP,
                output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_scheduling="owner_manual_no_process_probe")


def v43_admission(host_path,head):
    current=source_check(head,"coord_v43")
    proof,oldraw=retained_coord()
    oldsource=dict(head=COORD_RUN_HEAD,tree=COORD_RUN_TREE)
    prior_plan,raw,files,env=v.clone(coord_admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==COORD_RUN_HEAD and p=="coord_train" else None))(
                    host_path,COORD_RUN_HEAD)
    need(terrain.canonical(prior_plan)==oldraw
         and terrain.sha(oldraw)==COORD_RUN_PLAN_SHA,"V43_PRIOR_COORD_PLAN_PIN")
    plan=dict(prior_plan,source=current,schema=V43_SCHEMA,
              prior_v42_coord=proof,prior_coord_plan_sha256=COORD_RUN_PLAN_SHA,
              training=v43_run_contract(),runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=True,continuation_authorized=False,
              scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def v43_schedule():
    def row(kind,r,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=int(kind=="sgd"),
                    pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144)]
    for r in range(1,V43_ROLLOUTS+1):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(V43_PASSES) for m in range(V43_MINIBATCHES))
        rows.append(row("validation",r,2048))
    rows.append(row("matched",V43_ROLLOUTS,3072))
    return [dict(index=i,**row) for i,row in enumerate(rows)]


def v43_valid_lr(lr):
    return isinstance(lr,(int,float)) and math.isfinite(lr) and V43_MIN_LR<=lr<=V43_MAX_LR


def v43_after_update(lr,values,last):
    need(v43_valid_lr(lr) and 0<len(values)<=V43_MINIBATCHES and all(math.isfinite(x) for x in values),
         "V43_PASS")
    if not last:return lr,None
    need(len(values)==V43_MINIBATCHES,"V43_PASS_SIZE")
    mean=math.fsum(values)/len(values)
    return (min(V43_MAX_LR,lr*1.25) if mean<cp_kl.LOW_KL else lr),mean


def v43_decision(m,gn,finite,lr):
    need(v43_valid_lr(lr),"V43_LR_DOMAIN")
    ok=(finite is True and isinstance(gn,(int,float)) and math.isfinite(gn) and gn>=0
        and set(m)=={"loss","policy_loss","value_loss","entropy","entropy_loss",
                     "diagnostic_approx_kl","diagnostic_clip_fraction",
                     "log_std_min","log_std_max"}
        and all(isinstance(x,(float,int)) and math.isfinite(x) for x in m.values()))
    if not ok:return "HARD_INVALID",lr
    if not (m["value_loss"]>=0 and m["diagnostic_approx_kl"]>=-1e-6
            and 0<=m["diagnostic_clip_fraction"]<=1
            and math.log(V43_STD_MIN)-1e-6<=m["log_std_min"]<=m["log_std_max"]<=math.log(V43_STD_MAX)+1e-6
            and math.isclose(m["entropy_loss"],-V43_ENTROPY_COST*m["entropy"],abs_tol=2e-6,rel_tol=2e-6)
            and math.isclose(m["loss"],m["policy_loss"]+m["value_loss"]+m["entropy_loss"],abs_tol=2e-6,rel_tol=2e-6)):
        return "HARD_INVALID",lr
    q=m["diagnostic_approx_kl"]
    if q>cp_kl.HARD_KL:return "HARD_KL",lr
    nxt=max(V43_MIN_LR,lr*.5) if q>cp_kl.REDUCE_KL else lr
    return ("SOFT_STOP" if q>=cp_kl.SOFT_KL else "UPDATE"),nxt


_v43_ns=dict(vars(cp_kl),INITIAL_LR=V43_INITIAL_LR,MIN_LR=V43_MIN_LR,
             valid_lr=v43_valid_lr,after_update=v43_after_update,
             schedule=v43_schedule,decision=v43_decision,
             PHYSICAL=V43_PHYSICAL,ATTEMPTS=V43_ATTEMPTS,
             obj=SimpleNamespace(ROLLOUTS=V43_ROLLOUTS))
_v43_ns["stop_record"]=v.clone(cp_kl.stop_record,_v43_ns)
class V43Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,v43_schedule())
        need(not cp_kl.hard_path(slot).exists(),"V43_LEDGER_EXISTS")
    soft_stop=v.clone(cp_kl.Ledger.soft_stop,_v43_ns)
    hard_stop=v.clone(cp_kl.Ledger.hard_stop,_v43_ns)


def v43_init(jax,xp,key):
    def build(key,widths):
        keys=jax.random.split(key,3)
        return {str(i):dict(w=(xp.zeros((n,m),xp.float32) if i==2 else
            jax.random.normal(keys[i],(n,m),xp.float32)/math.sqrt(n)),b=xp.zeros((m,),xp.float32))
            for i,(n,m) in enumerate(zip(widths,widths[1:]))}
    x,y=jax.random.split(key)
    return dict(policy=dict(layers=build(x,V43_ACTOR_WIDTHS),
                            log_std=xp.full((29,),math.log(V43_STD_INIT),xp.float32)),
                value=build(y,V43_CRITIC_WIDTHS))


def v43_actor(xp,p,obs,norm):
    x=(obs["state"]-norm.mean["state"])/norm.std["state"]
    mu=coord_net(xp,p["layers"],x)
    return mu,xp.broadcast_to(xp.clip(p["log_std"],math.log(V43_STD_MIN),math.log(V43_STD_MAX)),mu.shape)


def v43_native_fields(jax,xp,e,state,action=None,command=None,source_step=None,source_clock=None):
    post=coord_native_fields(jax,xp,e,state,action,command,source_step,source_clock)
    d=post.data;i=post.info
    wrist=d.xpos[e._lm2_wrist]+d.xmat[e._lm2_wrist]@e._lm2_pad_top
    local=(wrist-d.xpos[e._lm2_pelvis])@d.xmat[e._lm2_pelvis]
    extra=dict(v43_rel_error=xp.asarray(xp.linalg.norm((local[0]-local[1])-(e._lm2_targets[0]-e._lm2_targets[1])),xp.float32),
               v43_height_diff=xp.asarray(xp.abs(wrist[0,2]-wrist[1,2]),xp.float32))
    f=b.finite_tree(jax,xp,extra)
    extra.update(lm2_valid=i["lm2_valid"]*f,lm2_finite=i["lm2_finite"]*f)
    return post.replace(info={**i,**extra},metrics={**post.metrics,
                        "lm2_valid":extra["lm2_valid"],"lm2_finite":extra["lm2_finite"]})


def v43_environment(api,plan):
    need(rt.NATIVE_AUTHORIZED,"V43_NATIVE")
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
         and float(cfg.action_scale)==.5 and int(cfg.episode_length)==1000,"V43_CONFIG")
    cfg.push_config.enable=False
    ns=dict(vars(b),fields=v43_native_fields)
    build=v.clone(b.build,ns);build.__kwdefaults__=b.build.__kwdefaults__
    native=build(rt.ROOT,cfg,plan["geometry"],fixed_command=(0.,0.,0.),reward_profile=a.REWARD_PROFILE_HELD)
    stage=v.stage("C1")
    proxy=SimpleNamespace(**vars(a));proxy.HORIZON=64
    proxy.episode_masks=lambda xp,term,clock:v.masks(stage,xp,term,clock)
    wrap_ns=dict(vars(b),a=proxy,TERMINAL_FIELDS=b.TERMINAL_FIELDS|frozenset(V43_NATIVE_FIELDS))
    wrap_ns["wrapper_type"]=v.clone(b.wrapper_type,wrap_ns)
    wrap=v.clone(b.wrap_environment,wrap_ns);wrap.__kwdefaults__=b.wrap_environment.__kwdefaults__
    env=wrap(api["jax"],api["jp"],native,episode_length=64)
    return native,env,wrap_ns


def v43_kernels(api,native,env,wrap_ns,nets,base_parts,lo,hi):
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    norm,base_actor,_=base_parts
    default=xp.asarray(native._default_pose)
    caps=xp.max(xp.abs(native._lm2_caps),axis=-1)
    dist=nets.parametric_action_distribution
    def base(obs):
        return jax.lax.stop_gradient(dist.mode(nets.policy_network.apply(norm,base_actor,obs)))
    l,h=xp.asarray(lo),xp.asarray(hi)
    cap=xp.asarray(V43_CAP_RAD,xp.float32)
    boundary=v.clone(cp_ppo.boundary_audit,dict(vars(cp_ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=wrap_ns["TERMINAL_FIELDS"])))
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    def collector(n,t,lifecycle=False):
        @jax.jit
        def collect(params,state,streak,key):
            def tick(carry,_):
                s,old_streak,k=carry;k,sub=jax.random.split(k)
                prev_done=s.done!=0
                clock=xp.where(prev_done,0,s.info["steps"]).astype(xp.float32)
                old_streak=xp.where(prev_done,0,old_streak)
                prev=s.info["last_act"];old_foot=s.data.sensordata[:,native._foot_linvel_sensor_adr][:,:,2]
                ba=base(s.obs);mu,ls=v43_actor(xp,params["policy"],s.obs,norm)
                z=mu if lifecycle else mu+xp.exp(ls)*jax.random.normal(sub,mu.shape,mu.dtype)
                lp=residual_log_prob(xp,z,mu,ls)
                act=v43_action(xp,ba,xp.tanh(z),l,h)
                post=env.step(s,act);i=post.info
                err=xp.stack([i["lm2_left_error"],i["lm2_right_error"]],-1)
                tilt=xp.stack([i["lm2_left_tilt"],i["lm2_right_tilt"]],-1)
                tr=xp.stack([post.metrics["terrain_tracking_"+k_+"2"] for k_ in ("x","y","yaw")],-1)
                posture=xp.stack([i["lm2_v2_left_posture"],i["lm2_v2_right_posture"]],-1)
                foot_dvz=i["coord_foot_z"]-old_foot
                valid=(i["lm2_valid"]==1)&(i["terrain_valid"]==1)
                term=i["lm2_terminal"]==1
                force=i["coord_force"]
                parts,st=v43_reward(xp,err,tilt,tr,i["lm2_orientation"],posture,
                                    i["v43_rel_error"],i["v43_height_diff"],
                                    i["coord_torso_vz"],i["coord_torso_wxy2"],foot_dvz,
                                    ba,act,prev,force,caps,l,h,old_streak,clock,valid,term)
                reward=i["lm2_native_reward"]+sum(parts.values())
                excess=lambda u:xp.maximum(xp.maximum(l-u,u-h),0.)
                rate=xp.where((clock==0)[:,None],0.,.5*(act-prev))
                res_rad=.5*(act-ba)
                m={k_:(1-post.done if k_=="discount" else i[k_]) for k_ in pre.MASKS}
                m.update(clock=clock,previous_streak=old_streak,streak=st,
                    error_l=err[:,0],error_r=err[:,1],tilt_l=tilt[:,0],tilt_r=tilt[:,1],
                    tracking_x2=tr[:,0],tracking_y2=tr[:,1],tracking_yaw2=tr[:,2],
                    orientation=i["lm2_orientation"],posture_l=posture[:,0],posture_r=posture[:,1],
                    rel_error=i["v43_rel_error"],height_diff=i["v43_height_diff"],
                    native_reward=i["lm2_native_reward"],reward=reward,
                    torso_vz=i["coord_torso_vz"],torso_wxy2=i["coord_torso_wxy2"],
                    foot_dvz_l=foot_dvz[:,0],foot_dvz_r=foot_dvz[:,1],
                    joint_excess=post.metrics["terrain_joint_excess"],ctrl_excess=post.metrics["terrain_ctrl_excess"],
                    map_excess_increase=xp.max(xp.maximum(excess(act)-excess(ba),0.),-1),
                    target_error=xp.max(xp.abs(i["coord_target"]-(default+.5*act)),-1),
                    history_error=xp.maximum(xp.max(xp.abs(i["coord_current"]-act),-1),
                                            xp.max(xp.abs(i["coord_previous"]-prev),-1)),
                    base_identity_error=xp.max(xp.abs(v43_action(xp,ba,xp.zeros_like(ba),l,h)-ba),-1),
                    residual_cap_excess=xp.max(xp.maximum(xp.abs(res_rad)-cap,0.),-1),
                    lower_residual_mse=xp.mean(res_rad[:,:15]**2,-1),
                    arm_residual_mse=xp.mean(res_rad[:,15:]**2,-1),
                    rate_sum=xp.sum(rate**2,-1),
                    reserve_mse=xp.mean(xp.maximum(xp.abs(force)/caps-.8,0.)**2,-1),
                    target_excess_sum=xp.sum(excess(act)**2,-1),log_prob=lp,
                    valid_boundary=boundary(jax,xp,s,post) if lifecycle else xp.ones_like(reward),
                    base_action_max=xp.max(xp.abs(ba),-1),residual_action_max=xp.max(xp.abs(act),-1))
                m.update({"part_"+k_:x for k_,x in parts.items()})
                m={k_:xp.asarray(x,xp.float32) for k_,x in m.items()}
                row=dict(obs=s.obs,next_obs=post.obs,z=z,old_lp=lp,m=m,
                         sample=dict(base=ba[:16],effective=act[:16],previous=prev[:16],force=force[:16],
                                     mu=mu[:16],log_std=ls[:16],z=z[:16]))
                return (post,st,k),row
            (state,streak,_),trace=jax.lax.scan(tick,(state,streak,key),None,length=t)
            return state,streak,jax.tree_util.tree_map(lambda x:xp.swapaxes(x,0,1),trace)
        return collect
    @jax.jit
    def lp_check(params,data):
        mu,ls=v43_actor(xp,params["policy"],data["obs"],norm)
        lp=residual_log_prob(xp,data["z"],mu,ls)
        return xp.max(xp.abs(lp-data["old_lp"])),b.finite_tree(jax,xp,(data,lp))
    def objective(params,batch):
        baseline=coord_critic(xp,params["value"],batch["obs"],norm)
        bootstrap=coord_critic(xp,params["value"],{k_:x[:,-1] for k_,x in batch["next_obs"].items()},norm)
        tr=batch["truncation"];term=(1-batch["discount"])*(1-tr)
        vs,adv=api["losses"].compute_gae(truncation=tr.T,termination=term.T,
            rewards=(V43_REWARD_SCALING*batch["reward"]).T,values=baseline.T,
            bootstrap_value=bootstrap,lambda_=V43_GAE_LAMBDA,discount=V43_GAMMA)
        vs=jax.lax.stop_gradient(vs.T);adv=jax.lax.stop_gradient(adv.T)
        adv=(adv-xp.mean(adv))/(xp.std(adv)+1e-8)
        mu,ls=v43_actor(xp,params["policy"],batch["obs"],norm)
        lp=residual_log_prob(xp,batch["z"],mu,ls)
        logratio=lp-batch["old_lp"];ratio=xp.exp(logratio)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,.8,1.2)*adv))
        vl=V43_VALUE_COEF*xp.mean((baseline-vs)**2)
        ent=xp.mean(v43_entropy(xp,ls))
        el=-V43_ENTROPY_COST*ent
        total=pl+vl+el
        return total,dict(loss=total,policy_loss=pl,value_loss=vl,
            entropy=ent,entropy_loss=el,
            diagnostic_approx_kl=xp.mean(xp.expm1(logratio)-logratio),
            diagnostic_clip_fraction=xp.mean(xp.abs(ratio-1.)>.2),
            log_std_min=xp.min(ls),log_std_max=xp.max(ls))
    @jax.jit
    def gradient(params,batch):
        (loss,m),grads=jax.value_and_grad(objective,has_aux=True)(params,batch)
        gn=ox.global_norm(grads)
        head=grads["policy"]["layers"]["2"]
        channels=xp.sqrt(xp.sum(head["w"]**2,axis=0)+head["b"]**2)
        return grads,m,gn,b.finite_tree(jax,xp,(loss,m,grads,gn)),channels
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        delta=jax.tree_util.tree_map(lambda x:-lr*x,delta)
        p=ox.apply_updates(params,delta)
        p=dict(p,policy=dict(p["policy"],log_std=xp.clip(p["policy"]["log_std"],
               math.log(V43_STD_MIN),math.log(V43_STD_MAX))))
        return p,nxt,cp_ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(delta,p,nxt))
    return dict(base=base,reset=jax.jit(env.reset),collect=collector(8192,32),
                lifecycle=collector(4,64,True),tx=tx,gradient=gradient,update=update,lp_check=lp_check)


def v43_reduce(m,n,t):
    need(set(m)==set(V43_SCALARS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"V43_TRACE_SCHEMA")
    summary=cp_ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    clock=m["clock"];st=m["streak"];prior_=m["previous_streak"]
    term=m["lm2_terminal"]==1;valid=m["lm2_valid"]==1
    err=np.stack([m["error_l"],m["error_r"]],-1);tilt=np.stack([m["tilt_l"],m["tilt_r"]],-1)
    tracking=np.stack([m["tracking_x2"],m["tracking_y2"],m["tracking_yaw2"]],-1)
    posture=np.stack([m["posture_l"],m["posture_r"]],-1)
    foot_dvz=np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1)
    p=.5/(1+(err/V43_POS_SIGMAS_M[0])**2)+.5/(1+(err/V43_POS_SIGMAS_M[1])**2)
    q=(.5/(1+(tilt/math.radians(V43_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1+(tilt/math.radians(V43_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*q+.5*p*q
    track=np.exp(-np.mean(tracking/np.asarray(COORD_TRACK_SIGMA,np.float32)**2,axis=-1))
    gate=np.all((err<=.15)&(tilt<=math.radians(30.)),axis=-1)
    want=np.where(valid&~term&gate,np.where(clock==0,0,prior_)+1,0)
    posture_bi=.5*np.mean(posture,-1)+.5*np.min(posture,-1)
    geom=.5/(1+(m["rel_error"]/V43_REL_SIGMA_M)**2)+.5/(1+(m["height_diff"]/V43_HEIGHT_SIGMA_M)**2)
    pose_align=(.40*np.clip(m["orientation"],0.,1.)+.35*np.clip(posture_bi,0.,1.)+.25*geom)*track
    stability=(.5*np.exp(-2.*m["torso_vz"]**2-.5*m["torso_wxy2"])
               +.5*np.exp(-5.*np.mean(foot_dvz**2,-1)))*track
    raw=dict(bilateral=(.5*np.mean(quality,-1)+.5*np.min(quality,-1))*track,
             pose_align=pose_align,
             hold=np.clip(want/V43_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             lower_residual=m["lower_residual_mse"],
             arm_residual=m["arm_residual_mse"],
             target_rate=m["rate_sum"],
             torque_reserve=m["reserve_mse"],
             target_excess=m["target_excess_sum"])
    ok=summary["all_valid"] and np.all(m["lm2_command_id"]==0) and np.all(m["valid_boundary"]==1)
    ok &= bool(np.all((clock>=0)&(clock<64)&(clock==np.floor(clock))) and np.all((prior_>=0)&(prior_<=clock))
        and np.all(st==want) and np.all((clock!=0)|(prior_==0)) and np.all((clock!=0)|(m["rate_sum"]==0))
        and np.all(err>=0) and np.all((tilt>=0)&(tilt<=math.pi+1e-6)) and np.all(tracking>=0)
        and np.all((m["orientation"]>=0)&(m["orientation"]<=1.000001))
        and np.all((posture>=0)&(posture<=1.000001))
        and np.all(m["rel_error"]>=0) and np.all(m["height_diff"]>=0))
    if t>1:
        done=m["discount"][:,:-1]==0
        ok &= bool(np.all(clock[:,1:]==np.where(done,0,clock[:,:-1]+1))
                   and np.all(prior_[:,1:]==np.where(done,0,st[:,:-1])))
    expected={k:np.where(valid&(~term if w>0 else True),a.DT*w*raw[k],0.) for k,w in V43_WEIGHTS.items()}
    ok &= all(np.all(raw[k]>=0) and np.allclose(m["part_"+k],x,rtol=0,atol=2e-6) for k,x in expected.items())
    pos=sum(m["part_"+k] for k,w in V43_WEIGHTS.items() if w>0)
    ok &= bool(np.all(pos<=.060001) and np.allclose(m["reward"],m["native_reward"]+sum(m["part_"+k] for k in V43_WEIGHTS),rtol=0,atol=2e-6))
    ok &= all(np.all((m[k]>=0)&(m[k]<=2e-6)) for k in ("map_excess_increase","target_error","history_error",
                                                       "base_identity_error","residual_cap_excess"))
    ok &= bool(np.all(m["base_identity_error"]==0) and np.all(m["base_action_max"]<=1.000001)
               and np.all(m["residual_action_max"]<=1.000001) and np.all(m["torso_wxy2"]>=0))
    stats=dict(bilateral_gate_controls=int((gate&valid&~term).sum()),
               settled_gate_controls=int((gate&valid&~term&(clock>=32)).sum()),
               max_streak=int(st.max()),mean_reward=float(np.mean(m["reward"],dtype=np.float64)),
               mean_torso_vz2=float(np.mean(m["torso_vz"].astype(np.float64)**2)),
               mean_torso_wxy2=float(np.mean(m["torso_wxy2"],dtype=np.float64)),
               mean_foot_dvz2=[float(np.mean(m[k].astype(np.float64)**2)) for k in ("foot_dvz_l","foot_dvz_r")],
               max_target_excess=float(m["ctrl_excess"].max()),max_actual_joint_excess=float(m["joint_excess"].max()))
    return bool(ok),summary,stats


def v43_sample_ok(sample,m,lo,hi,caps):
    n=min(16,m["clock"].shape[0]);t=m["clock"].shape[1]
    need(set(sample)=={"base","effective","previous","force","mu","log_std","z"} and
         all(x.shape==(n,t,29) and x.dtype==np.float32 and np.isfinite(x).all() for x in sample.values()),"V43_SAMPLE")
    b0=sample["base"];act=sample["effective"];z=sample["z"]
    if not np.all((sample["log_std"]>=math.log(V43_STD_MIN)-1e-6)&(sample["log_std"]<=math.log(V43_STD_MAX)+1e-6)):
        return False
    if not np.allclose(v43_action(np,b0,np.tanh(z),lo,hi),act,atol=2e-6,rtol=0):return False
    lp=residual_log_prob(np,z,sample["mu"],sample["log_std"])
    if not np.allclose(lp,m["log_prob"][:n],atol=2e-4,rtol=0):return False
    parts,st=v43_reward(np,np.stack([m["error_l"][:n],m["error_r"][:n]],-1),
        np.stack([m["tilt_l"][:n],m["tilt_r"][:n]],-1),
        np.stack([m["tracking_x2"][:n],m["tracking_y2"][:n],m["tracking_yaw2"][:n]],-1),
        m["orientation"][:n],np.stack([m["posture_l"][:n],m["posture_r"][:n]],-1),
        m["rel_error"][:n],m["height_diff"][:n],m["torso_vz"][:n],m["torso_wxy2"][:n],
        np.stack([m["foot_dvz_l"][:n],m["foot_dvz_r"][:n]],-1),
        b0,act,sample["previous"],sample["force"],caps,lo,hi,m["previous_streak"][:n],
        m["clock"][:n],m["lm2_valid"][:n]==1,m["lm2_terminal"][:n]==1)
    return bool(np.array_equal(st,m["streak"][:n]) and all(np.allclose(x,m["part_"+k][:n],atol=2e-6,rtol=0) for k,x in parts.items()))


def v43_collection_replay(slot,row,report):
    if row["kind"] in ("validation","matched"):return coord_eval_replay(slot,row,report)
    n,t=(4,64) if row["kind"]=="lifecycle" else (8192,32)
    m={}
    need(len(report["pins"])==len(V43_GROUPS),"V43_TRACE_GROUPS")
    for j,(keys,pin) in enumerate(zip(V43_GROUPS,report["pins"])):
        name=f"v43_{row['index']:04d}_{j:02d}.npz"
        need(pin["name"]==name,"V43_TRACE_NAME")
        x=load_npz(slot/name,pin);need(set(x)==set(keys),"V43_TRACE_KEYS");m.update(x)
    name=f"v43_sample_{row['index']:04d}.npz";pin=report["sample"]
    need(pin["name"]==name,"V43_SAMPLE_NAME")
    sample=load_npz(slot/name,pin)
    plan=json.loads((slot/"plan.json").read_bytes());lo,hi=coordinated_bounds(plan)
    caps=np.max(np.abs(read_constants(slot,plan)[1]),axis=-1)
    ok,summary,stats=v43_reduce(m,n,t)
    need(summary==report["summary"] and stats==report["physical"],"V43_TRACE_REPLAY")
    ok &= v43_sample_ok(sample,m,lo,hi,caps)
    ok &= bool(report["finite"] is True and math.isfinite(report["lp_error"]) and report["lp_error"]<=2e-4)
    if row["kind"]=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["clock"]==63)) and
                   np.all(sample["z"]==0) and np.all(sample["base"]==sample["effective"]))
    if row["kind"]=="preflight":
        p=report["probe"];ch=np.asarray(p["channels"])
        ok &= bool(np.all(sample["mu"]==0) and np.allclose(sample["log_std"],math.log(V43_STD_INIT),atol=1e-6,rtol=0))
        ok &= bool(p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
                   and p["finite"] is True and len(p["gradient_lanes"])==1024 and len(set(p["gradient_lanes"]))==1024
                   and all(type(i)==int and 0<=i<8192 for i in p["gradient_lanes"])
                   and ch.shape==(29,) and np.isfinite(ch).all() and np.all(ch>1e-10)
                   and v43_decision(p["metrics"],p["grad_norm"],p["finite"],V43_INITIAL_LR)[0]=="UPDATE"
                   and p["metrics"]["diagnostic_approx_kl"]<=.005 and cp_v4.gae_ok(p["gae"]))
    else:need("probe" not in report,"V43_UNEXPECTED_PROBE")
    return bool(ok)


def v43_archive_collection(api,k,params,slot,idx,kind,data,probe=None):
    n,t=(4,64) if kind=="lifecycle" else (8192,32)
    lp,finite=api["jax"].device_get(k["lp_check"](params,data))
    m={key:np.asarray(x,np.float32) for key,x in data["m"].items()}
    _,summary,stats=v43_reduce(m,n,t)
    pins=[cp_archive.archive(slot,f"v43_{idx:04d}_{j:02d}.npz",**{key:m[key] for key in keys})
          for j,keys in enumerate(V43_GROUPS)]
    pin=cp_archive.archive(slot,f"v43_sample_{idx:04d}.npz",**{key:np.asarray(x,np.float32)
                                                           for key,x in data["sample"].items()})
    report=dict(pins=pins,sample=pin,summary=summary,physical=stats,finite=bool(finite),lp_error=float(lp))
    if probe is not None:report["probe"]=probe
    row=v43_schedule()[idx]
    return v43_collection_replay(slot,row,report),report


def v43_eval_api(api,plan,nets,base_parts,lo,hi):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,xp=api["jax"],api["jp"];norm,actor,_=base_parts
    def inference(p,deterministic=True):
        need(deterministic,"V43_EVAL_DETERMINISTIC")
        learner,enabled=p
        def act(obs,key):
            ba=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
            mu,_=v43_actor(xp,learner,obs,norm)
            corrected=v43_action(xp,ba,xp.tanh(mu),xp.asarray(lo),xp.asarray(hi))
            return xp.where(enabled,corrected,ba),{}
        return act
    cache=[]
    for g,kind in enumerate(("pose","nominal")):
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
             and float(cfg.action_scale)==.5,"V43_EVAL_CONFIG")
        cfg.push_config.enable=False
        native=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=kind,fixed_command=(0.,0.,0.),
                       reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"V43_EVAL_INVENTORY")
        env=EpisodeWrapper(native,episode_length=a.HORIZON,action_repeat=1)
        job=coord_eval_jobs(next(row for row in v43_schedule() if row["kind"]=="validation"),["R38","CANDIDATE"])[g*2]
        default,caps,acaps,alim=map(xp.asarray,(native._default_pose,native._lm2_caps,native._lm2_act_caps,native._lm2_act_limited))
        def make(env,job,default,caps,acaps,alim):
            def run(p,s):
                return previous_eval.native_run(jax,xp,env,inference,p,s,job,default,caps,acaps,alim)
            return jax.jit(jax.vmap(env.reset)),jax.jit(run)
        cache.append(make(env,job,default,caps,acaps,alim))
    return cache


def v43_write_snapshot(api,slot,rollout,params,opt,adam,lr,key):
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(cp_ppo.adam_counter(api,opt)))==adam
         and 0<adam<=rollout*V43_UPDATES_PER_ROLLOUT,"V43_SNAPSHOT_ADAM")
    tag=f"V43_{rollout}";pol=coord_actor_bytes(api,params["policy"])
    state=dict(params=params,optimizer_state=opt,key=key,adam=adam,rollout=rollout,
               training_transitions=rollout*cp_ppo.CAP,normalizer_count=a.R38_NORMALIZER_COUNT,learning_rate=lr)
    full=ser.to_bytes(state)
    need(max(len(pol),len(full))<=rt.LOG_CAP,"V43_SNAPSHOT_CAP")
    pn=f"policy_{tag}.msgpack";fn=f"fullstate_{tag}.msgpack"
    p=dict(name=pn,**terrain.write(slot/pn,pol));f=dict(name=fn,**terrain.write(slot/fn,full))
    terrain.exact(jax,np,params["policy"],ser.from_bytes(params["policy"],terrain.read_pinned(slot/pn,p)),"V43_POLICY_TYPED")
    terrain.exact(jax,np,state,ser.from_bytes(state,terrain.read_pinned(slot/fn,f)),"V43_FULL_TYPED")
    return dict(label=tag,rollout=rollout,policy=p,fullstate=f,adam=adam,
                training_transitions=rollout*cp_ppo.CAP,
                normalizer_count=a.R38_NORMALIZER_COUNT,parent_policy_sha256=a.R38_POLICY_SHA256,
                learning_rate=lr,resume_authorized=False,format="R38_frozen_plus_v43_residual_actor")


def v43_snapshot_verify(slot,cp,ledger_adam,lr):
    rr=cp["rollout"];need(1<=rr<=V43_ROLLOUTS and cp["label"]==f"V43_{rr}"
         and cp["policy"]["name"]==f"policy_V43_{rr}.msgpack"
         and cp["fullstate"]["name"]==f"fullstate_V43_{rr}.msgpack"
         and cp["training_transitions"]==rr*cp_ppo.CAP
         and cp["adam"]==ledger_adam and cp["learning_rate"]==lr and not cp["resume_authorized"]
         and cp["normalizer_count"]==a.R38_NORMALIZER_COUNT
         and cp["parent_policy_sha256"]==a.R38_POLICY_SHA256
         and cp["format"]=="R38_frozen_plus_v43_residual_actor","V43_SNAPSHOT_RECEIPT")
    pol,full=(rt._unpack(terrain.read_pinned(slot/cp[k]["name"],cp[k])) for k in ("policy","fullstate"))
    def layers(x,widths):
        need(set(x)=={"0","1","2"},"V43_SNAPSHOT_LAYERS")
        for i,(n,m) in enumerate(zip(widths,widths[1:])):
            z=x[str(i)];need(set(z)=={"w","b"},"V43_SNAPSHOT_LAYER")
            rt._f32(z["w"],(n,m),"V43_W");rt._f32(z["b"],(m,),"V43_B")
    need(set(pol)=={"layers","log_std"},"V43_SNAPSHOT_ACTOR")
    layers(pol["layers"],V43_ACTOR_WIDTHS);ls=rt._f32(pol["log_std"],(29,),"V43_STD")
    need(np.all((ls>=math.log(V43_STD_MIN)-1e-6)&(ls<=math.log(V43_STD_MAX)+1e-6)),"V43_SNAPSHOT_STD")
    need(set(full)=={"params","optimizer_state","key","adam","rollout","training_transitions",
                    "normalizer_count","learning_rate"} and int(full["adam"])==ledger_adam
         and full["rollout"]==rr and full["training_transitions"]==rr*cp_ppo.CAP
         and full["normalizer_count"]==a.R38_NORMALIZER_COUNT and full["learning_rate"]==lr,"V43_FULLSTATE")
    rt.tree_exact(pol,full["params"]["policy"],"V43_POLICY_FULL")
    layers(full["params"]["value"],V43_CRITIC_WIDTHS)
    need(set(full["params"])=={"policy","value"} and np.asarray(full["key"]).shape==(2,)
         and np.asarray(full["key"]).dtype==np.uint32,"V43_FULL_KEY")
    def adam_states(x):
        if not isinstance(x,dict):return []
        if set(x)=={"count","mu","nu"}:return [x]
        return [c for y in x.values() for c in adam_states(y)]
    states=adam_states(full["optimizer_state"])
    need(len(states)==1 and int(np.asarray(states[0]["count"]))==ledger_adam,"V43_FULL_ADAM")
    def moments(x,y):
        if isinstance(y,dict):
            need(isinstance(x,dict) and set(x)==set(y),"V43_MOMENT_TREE")
            for k in y:moments(x[k],y[k])
        else:rt._f32(x,np.asarray(y).shape,"V43_MOMENT")
    for moment in ("mu","nu"):moments(states[0][moment],full["params"])
    return cp


_v43_replay=v.clone(cp_kl.replay,_v43_ns)
def v43_ledger_replay(slot):
    ledger,detail=_v43_replay(slot,collection_replay=v43_collection_replay)
    if train.evpath(slot,2,"dispatch").exists():
        p=json.loads((slot/"preflight_pass.json").read_bytes())
        need(p==dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")),"V43_PREFLIGHT_RECEIPT")
    return ledger,detail


def v43_replay_ledger(slot):
    return v43_ledger_replay(slot)[0]


def v43_best_final(slot,detail):
    best=final=None;rank=None
    val=[x for x in detail["collections"] if x["row"]["kind"]=="validation"]
    for info in val:
        r=info["row"]["rollout"];report=info["report"]
        rows=report["review"]["rows"]["CANDIDATE"];newrank=cp_checkpoints.score(rows)
        improved=rank is None or newrank>rank
        path=slot/f"snapshot_{r:04d}.json"
        if improved or r==V43_ROLLOUTS:
            saved=json.loads(path.read_bytes());cp=saved["checkpoint"]
            sgd=[x["report"] for x in detail["sgd"] if x["row"]["rollout"]<=r]
            adam=len(sgd)
            soft=[x for x in detail["soft"] if x["row"]["rollout"]<=r]
            latest_sgd=max([x for x in detail["sgd"] if x["row"]["rollout"]<=r],key=lambda z:z["row"]["index"],default=None)
            latest_soft=max(soft,key=lambda z:z["row"]["index"],default=None)
            lr=(latest_soft["next_learning_rate"] if latest_soft and (not latest_sgd or
                  latest_soft["row"]["index"]>latest_sgd["row"]["index"]) else
                  latest_sgd["report"]["next_learning_rate"] if latest_sgd else V43_INITIAL_LR)
            need(saved["rank"]==list(newrank) and cp["policy"]["sha256"]==report["policy_pins"]["CANDIDATE"],
                 "V43_SNAPSHOT_RANK")
            v43_snapshot_verify(slot,cp,adam,lr)
            if improved:rank,best=newrank,cp
            if r==V43_ROLLOUTS:final=cp
        else:need(not path.exists(),"V43_UNEXPECTED_SNAPSHOT")
    return best,final


def v43_checkpoints(slot):
    ledger,detail=v43_ledger_replay(slot);need(ledger["complete"],"V43_CHECKPOINT_LEDGER")
    best,final=v43_best_final(slot,detail);need(best is not None and final is not None,"V43_MISSING_SNAPSHOT")
    roles=json.loads((slot/"best_final.json").read_bytes())
    need(roles==coord_selected_roles(best,final),"V43_ROLE_REPLAY")
    prefix=dict(ledger,charged_controls=ledger["charged_controls"]-3072,
                dispatched_events=ledger["dispatched_events"]-1,completed_events=ledger["completed_events"]-1,complete=False)
    need(json.loads((slot/"core_complete.json").read_bytes())==dict(status="PPO_CORE_COMPLETE",
         ledger=prefix,checkpoints=[best,final],continuation_authorized=False),"V43_CORE_RECEIPT")
    return [best,final]


def v43_review_summary(slot):
    ledger,detail=v43_ledger_replay(slot);need(ledger["complete"],"V43_REVIEW_INCOMPLETE")
    matched=[x["report"] for x in detail["collections"] if x["row"]["kind"]=="matched"]
    need(len(matched)==1,"V43_MATCHED_COUNT")
    r=matched[0]
    return dict(roles=r["roles"],tracking=r["review"]["tracking"],c1=r["review"]["c1"],physical=r["review"]["physical"],
                actual_matched_dispatch_controls=r["actual_dispatched_controls"],
                actual_matched_active_controls=r["review"]["actual_active_controls"],
                actual_matched_valid_controls=r["review"]["actual_valid_controls"],
                disposition="C1_PASS_REVIEW" if any(r["review"]["c1"][m]["review_ready"] for m in r["modes"] if m!="R38") else "HOLD_C1",
                scientific_acceptance=False,continuation_authorized=False)


def v43_fit(api,plan,slot,ledger):
    import inspect
    from brax.training import distribution
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==V43_SCHEMA and plan["training_authorized"]
         and plan["runtime_authorized"] and plan["matched_eval_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(v43_run_contract()),"V43_FIT_AUTH")
    jax,xp,ser=api["jax"],api["jp"],api["serialization"];host=jax.device_get
    cp_ppo.verify_stock(api["ppo_raw"])
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",api["networks"])):
        path=Path(inspect.getfile(mod)).resolve();pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},"V43_DEP_PIN")
    nets,base_parts=pre.typed_parent(api,plan);norm=base_parts[0]
    frozen=terrain.sha(ser.to_bytes(base_parts))
    native,env,ns=v43_environment(api,plan)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    need(terrain.sha(terrain.canonical(inv))==INV_SHA and int(native._config.episode_length)==1000,"V43_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    terrain.record(slot/"constants.json",dict(default=np.asarray(native._default_pose).tolist(),
                    caps=np.asarray(native._lm2_caps).tolist(),
                    acaps=np.asarray(native._lm2_act_caps).tolist(),
                    alim=np.asarray(native._lm2_act_limited).tolist()))
    lo,hi=coordinated_bounds(plan)
    need(plan["action_bounds"]==dict(lower=lo.tolist(),upper=hi.tolist()),"V43_BOUNDS_PIN")
    k=v43_kernels(api,native,env,ns,nets,base_parts,lo,hi)
    initkey=jax.random.PRNGKey(26021421);key,sub=jax.random.split(initkey)
    params=v43_init(jax,xp,sub);opt=k["tx"].init(params)
    need(int(host(cp_ppo.adam_counter(api,opt)))==0,"V43_FRESH_ADAM")
    terrain.record(slot/"typed_restore.json",dict(verified=True,base_policy_sha256=a.R38_POLICY_SHA256,
        base_fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
        parent_typed_digest=frozen,adam=0,optimizer_updates=0))
    def reset(n,key):
        s=k["reset"](jax.random.split(key,n))
        need(np.all(host(s.info["lm2_valid"])==1) and np.all(host(s.info["steps"])==0)
             and np.all(host(s.info["lm2_command_id"])==0) and np.all(host(s.info["last_act"])==0)
             and np.all(host(s.info["last_last_act"])==0)
             and all(np.all(host(s.info[g])==1) for g in pre.GATES),"V43_RESET")
        abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
        if n==8192:
            pose=np.asarray(host(s.info["lm2_pose_seed"]))
            need(0<pose.sum()<8192,"V43_RESET_EXPOSURE")
        return s,xp.zeros((n,),xp.float32)
    def first_prestate(s,data):
        terrain.exact(jax,np,s.obs,{k_:x[:,0] for k_,x in data["obs"].items()},"V43_ACTUAL_PRESTATE")
    def gradients(p,batch):
        g,m,gn,finite,ch=k["gradient"](p,batch)
        return g,{key_:float(x) for key_,x in host(m).items()},float(host(gn)),bool(host(finite)),np.asarray(host(ch))
    # Lifecycle identity, actual wrapper time limit + restoration and 0 Adam.
    key,rk,ck=jax.random.split(key,3);state,st=reset(4,rk)
    idx=ledger.begin("lifecycle",0);_,_,data=k["lifecycle"](params,state,st,ck)
    first_prestate(state,data)
    good,rec=v43_archive_collection(api,k,params,slot,idx,"lifecycle",data)
    ledger.end(idx,good,rec);need(good,"V43_LIFECYCLE_GATE")
    del data,state,st
    key,rk,ck,pk=jax.random.split(key,4);state,st=reset(8192,rk)
    idx=ledger.begin("preflight",0);_,_,data=k["collect"](params,state,st,ck)
    first_prestate(state,data)
    m={key_:np.asarray(x,np.float32) for key_,x in data["m"].items()}
    lp,finite=host(k["lp_check"](params,data))
    need(v43_reduce(m,8192,32)[0] and bool(finite) and float(lp)<=2e-4,"V43_PREFLIGHT_TRANSITION")
    ids=jax.random.permutation(pk,xp.arange(8192))[:1024]
    slim=coord_loss_data(data);batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    grads,metrics,gn,finite,channels=gradients(params,batch)
    probe=dict(metrics=metrics,grad_norm=gn,finite=finite,channels=channels.tolist(),
               adam=int(host(cp_ppo.adam_counter(api,opt))),
               normalizer_count=int(host(norm.count)),gae=cp_v4.gae_probe(api),
               gradient_lanes=np.asarray(host(ids)).tolist())
    good,rec=v43_archive_collection(api,k,params,slot,idx,"preflight",data,probe)
    ledger.end(idx,good,rec);need(good,"V43_PREFLIGHT_GRADIENT")
    need(terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(cp_ppo.adam_counter(api,opt)))==0,
         "V43_PREFLIGHT_FROZEN")
    for i in range(2):
        row=v43_schedule()[i];res=json.loads(train.evpath(slot,i,"result").read_bytes())
        need(res["ok"] and res["dispatch"]==terrain.receipt(train.evpath(slot,i,"dispatch"))
             and v43_collection_replay(slot,row,res["report"]),"V43_PREFLIGHT_REPLAY")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")))
    print("LM2_V43_COORD_PREFLIGHT_PASS",flush=True)
    del data,slim,batch,grads,state,st,m
    # Fresh independent pilot stream. Preflight samples never enter Adam.
    key,rk=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED));state,st=reset(8192,rk)
    adam=0;lr=V43_INITIAL_LR
    selector=cp_checkpoints.BestFinal(slot,COORD_VAL_SEEDS,COORD_TEST_SEEDS,V43_ROLLOUTS)
    eval_api=v43_eval_api(api,plan,nets,base_parts,lo,hi)
    for rollout in range(1,V43_ROLLOUTS+1):
        key,ck=jax.random.split(key)
        idx=ledger.begin("collect",rollout);prestate=state;state,st,data=k["collect"](params,state,st,ck)
        first_prestate(prestate,data);del prestate
        good,rec=v43_archive_collection(api,k,params,slot,idx,"collect",data)
        ledger.end(idx,good,rec);need(good,"V43_COLLECTION")
        slim=coord_loss_data(data);del data
        for p in range(V43_PASSES):
            key,pk=jax.random.split(key)
            ids=jax.random.permutation(pk,xp.arange(8192,dtype=xp.int32)).reshape(V43_MINIBATCHES,1024)
            need(cp_archive.permutation_ok(np.asarray(host(ids))),"V43_PERMUTATION")
            vals=[];soft=False
            for minibatch in range(V43_MINIBATCHES):
                batch=jax.tree_util.tree_map(lambda x:x[ids[minibatch]],slim)
                grads,m,gn,finite,_=gradients(params,batch)
                action,used=v43_decision(m,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(m,gn,finite,lr);raise RuntimeError("V43_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(m,gn,finite,lr);soft=True;break
                vals.append(m["diagnostic_approx_kl"])
                nxt,mean=v43_after_update(used,vals,minibatch==V43_MINIBATCHES-1)
                idx=ledger.begin("sgd",rollout,p,minibatch)
                p_next,opt_next,count,ok=k["update"](params,opt,grads,xp.asarray(used,xp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=m,gradient_finite=finite,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V43_ADAM");params,opt,adam,lr=p_next,opt_next,count,nxt
            if soft:break
        del slim,batch,grads
        need(adam>0 and terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(norm.count))==a.R38_NORMALIZER_COUNT,
             "V43_FROZEN_AFTER_ROLLOUT")
        row=v43_schedule()[ledger.index]
        digest=terrain.sha(coord_actor_bytes(api,params["policy"]))
        review=coord_run_eval(api,slot,ledger,row,["R38","CANDIDATE"],
                    dict(R38=params["policy"],CANDIDATE=params["policy"]),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        selector.observe(rollout,review["rows"]["CANDIDATE"],
                         lambda r:v43_write_snapshot(api,slot,r,params,opt,adam,lr,key))
        print("LM2_V43_COORD_ROLLOUT",rollout,f"/{V43_ROLLOUTS}","adam",adam,"lr",lr,flush=True)
    del state,st
    led,detail=v43_ledger_replay(slot)
    need(ledger.index==len(v43_schedule())-1 and led["accounting_verified"] and
         led["charged_controls"]==V43_PHYSICAL-3072 and led["training_transitions"]==V43_TRANSITIONS and
         led["optimizer_updates"]==adam and led["skipped_optimizer_slots"]+adam==V43_ATTEMPTS,"V43_CORE_COMPLETE")
    best,final=v43_best_final(slot,detail)
    need(best==selector.best and final==selector.final and best is not None and final is not None,"V43_BEST_FINAL")
    roles=coord_selected_roles(best,final)
    terrain.record(slot/"core_complete.json",dict(status="PPO_CORE_COMPLETE",ledger=led,checkpoints=[best,final],
                   continuation_authorized=False))
    terrain.record(slot/"best_final.json",roles)
    modes=["R38"]+list(dict.fromkeys(roles["roles"].values()))
    actors={"R38":params["policy"]}
    for cp in (best,final):
        if cp["label"] in modes:
            raw=terrain.read_pinned(slot/cp["policy"]["name"],cp["policy"])
            actors[cp["label"]]=ser.from_bytes(params["policy"],raw)
            need(terrain.sha(coord_actor_bytes(api,actors[cp["label"]]))==cp["policy"]["sha256"],"V43_EVAL_TYPED_READ")
    coord_run_eval(api,slot,ledger,v43_schedule()[ledger.index],modes,actors,roles["policy_pins"],eval_api,roles["roles"])
    need(terrain.sha(ser.to_bytes(base_parts))==frozen,"V43_FINAL_FROZEN")
    return [best,final]


def v43_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=V43_SLOT,PHYSICAL=V43_PHYSICAL,ATTEMPTS=V43_ATTEMPTS,
        WATCHDOG=V43_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=v43_admission,Ledger=V43Ledger,replay_ledger=v43_replay_ledger,
        checkpoints=v43_checkpoints,review_summary=v43_review_summary)


def v43_worker(slot,token):
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":v43_fit}))
    return v.clone(train.worker,ns)(slot,token,route=v43_route())


# V4.4 COORD: post-forensic arm-nominalized base observation + decoupled critic
# warmup + non-cascading KL controller + direct IK command/tracking-drift RL.
# Authenticates consumed V4.3-COORD (HOLD_C1, 1051 files) and leaves all prior
# d0 / d1 / coord / coord_train / coord_v43 routes and replay functions intact.
V43_RUN_HEAD="e47f2fe4f7e016e64af451efad5d676f44b432cd"
V43_RUN_TREE="e89c803c8c54938ce7b5c75ba510c03e69b79000"
V43_RUN_MANIFEST="c22076b47ae5953a728bba4164cecaeee3aa1cc45769f3c3a56cf75d9b11448e"
V43_RUN_PLAN_SHA="ad1305aa14a92f1a482770a0a438ff21592c02646e3c4ab5b12b7a939668c28e"
V43_RUN_TERMINAL_SHA="7d169f4a89fd444a8c74b469d17e971858fbc8d24c051d4b050b5f55f0d6d2fa"
V43_RUN_TRAINING_SHA="3ffbbd03d38e3f1b5c03b12bf8c6d51bfd3c8151cd5524a311f2a56a2f2ff271"
V43_RUN_BEST_SHA="ba649cf961a44f0d8b3378092b3483eeb0d48a3711b2009d549446788b50675e"
V43_RUN_FINAL_SHA="5bf77f3719ab1feb37dd505450e11a3ab8cb242c6af9cd62b6d3b1a17bf9100f"

V44_SCHEMA="IARL_LM2_A_V44_COORD_PREFLIGHT_PPO_MATCHED_ONCE_1"
V44_SLOT=terrain.STORAGE/("iarl_lm2-a_v44_coord_once_"+a.LM2_HOST_SHA256)
V44_ARM_STATE_SLICES=((27,41),(56,70),(85,99))
V44_ARM_STATE_MASK=tuple(0. if any(lo<=i<hi for lo,hi in V44_ARM_STATE_SLICES) else 1. for i in range(103))
V44_CAP_RAD=(.08,)*12+(.10,)*3+(.625,)*14
V44_STD_INIT=.20
V44_STD_MIN=.05
V44_STD_MAX=.35
V44_ACTOR_WIDTHS=(103,256,128,29)
V44_CRITIC_WIDTHS=(216,256,128,1)
V44_ROLLOUTS=12
V44_PASSES=5
V44_MINIBATCHES=8
V44_UPDATES_PER_ROLLOUT=V44_PASSES*V44_MINIBATCHES
V44_ATTEMPTS=V44_ROLLOUTS*V44_UPDATES_PER_ROLLOUT
V44_TRANSITIONS=V44_ROLLOUTS*cp_ppo.CAP
V44_VALIDATION_CONTROLS=V44_ROLLOUTS*2048
V44_MATCHED_RESERVE=3072
V44_PHYSICAL=COORD_PREFLIGHT+V44_TRANSITIONS+V44_VALIDATION_CONTROLS+V44_MATCHED_RESERVE
V44_WATCHDOG=3600
V44_INITIAL_LR=1.5e-4
V44_MIN_LR=5.0e-5
V44_MAX_LR=4.0e-4
V44_CRITIC_LR=3.0e-4
V44_LOW_KL=.008
V44_REDUCE_KL=.014
V44_REDUCE_FACTOR=.85
V44_SOFT_FACTOR=.70
V44_PASS_GROWTH=1.25
V44_GAMMA=.99
V44_GAE_LAMBDA=.95
V44_VALUE_COEF=.5
V44_ENTROPY_COST=.002
V44_REWARD_SCALING=1.
V44_HOLD_RAMP=20.
V44_TRACK_SIGMA=(.08,.08,.15)
V44_POS_SIGMAS_M=(.22,.07)
V44_TILT_SIGMAS_DEG=(35.,12.)
V44_REL_SIGMA_M=.10
V44_HEIGHT_SIGMA_M=.08
V44_CMD_IK_SIGMA_RAD=.30
V44_DRIFT_CAP=4.
V44_WEIGHTS=dict(bilateral=1.20,pose_align=.85,hold=.70,stability=.25,
                 tracking_drift=-.35,lower_residual=-.08,arm_residual=-.005,
                 target_rate=-.02,torque_reserve=-.05,target_excess=-.50)
V44_SCALARS=tuple(pre.MASKS)+("clock","previous_streak","streak","error_l","error_r","tilt_l","tilt_r",
    "tracking_x2","tracking_y2","tracking_yaw2","orientation","posture_l","posture_r",
    "cmd_ik_l","cmd_ik_r","rel_error","height_diff","native_reward","reward","torso_vz","torso_wxy2",
    "foot_dvz_l","foot_dvz_r","joint_excess","ctrl_excess","map_excess_increase","target_error",
    "history_error","base_identity_error","residual_cap_excess","lower_residual_mse","arm_residual_mse",
    "rate_sum","reserve_mse","target_excess_sum","log_prob","valid_boundary",
    "base_action_max","residual_action_max")+tuple("part_"+k for k in V44_WEIGHTS)
V44_GROUPS=tuple(V44_SCALARS[i:i+8] for i in range(0,len(V44_SCALARS),8))


def retained_v43(slot=None):
    """Authenticate consumed 1051-file V4.3-COORD PPO slot before V4.4 plan/run."""
    slot=V43_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V44_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==1051 and all(f.is_file() and not f.is_symlink() for f in files),"V44_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==V43_RUN_MANIFEST
         and manifest["plan.json"]["sha256"]==V43_RUN_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==V43_RUN_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==V43_RUN_TRAINING_SHA,"V44_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    t=json.loads((slot/"terminal.json").read_bytes())
    tr_rep=json.loads((slot/"training.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    ledger,_=v43_ledger_replay(slot)
    cps=v43_checkpoints(slot)
    rev=v43_review_summary(slot)
    need(plan["source"]==dict(head=V43_RUN_HEAD,tree=V43_RUN_TREE)
         and plan["schema"]==V43_SCHEMA
         and terrain.canonical(plan["training"])==terrain.canonical(v43_run_contract())
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==V43_RUN_PLAN_SHA
         and t["status"]=="COMPLETE_TRAINING" and t["worker_rc"]==0 and t["error"] is None
         and not t["scientific_acceptance"] and t["parent_selected"] is None
         and not t["matched_eval_authorized"]
         and all(t[k]==v_ for k,v_ in ledger.items())
         and ledger["complete"] and ledger["accounting_verified"]
         and ledger["charged_controls"]==V43_PHYSICAL
         and ledger["training_transitions"]==V43_TRANSITIONS
         and ledger["optimizer_attempts"]==ledger["optimizer_updates"]==V43_ATTEMPTS
         and ledger["skipped_optimizer_slots"]==ledger["soft_stops"]==0
         and ledger["hard_gradient_stop"] is None
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and tr_rep["ledger"]==ledger and tr_rep["checkpoints"]==cps and tr_rep["pilot_review"]==rev
         and [c["label"] for c in cps]==["V43_1","V43_12"]
         and cps[0]["policy"]["sha256"]==V43_RUN_BEST_SHA
         and cps[1]["policy"]["sha256"]==V43_RUN_FINAL_SHA
         and rev["roles"]=={"BEST":"V43_1","FINAL":"V43_12"}
         and rev["disposition"]=="HOLD_C1"
         and rev["tracking"]=={"R38":16,"V43_1":16,"V43_12":11}
         and not rev["scientific_acceptance"] and not rev["continuation_authorized"],"V44_PRIOR_V43_LEDGER")
    return dict(manifest_sha256=V43_RUN_MANIFEST,plan_sha256=V43_RUN_PLAN_SHA,
                terminal=manifest["terminal.json"],training=manifest["training.json"],
                ledger=ledger,roles=rev["roles"],policy_pins=dict(R38=a.R38_POLICY_SHA256,
                V43_1=V43_RUN_BEST_SHA,V43_12=V43_RUN_FINAL_SHA),
                disposition=rev["disposition"]),raw


def v44_base_obs(xp,obs):
    """Nominalize only the 42 arm proprioceptive/action-history channels in the
    private observation view supplied to frozen R38 inside the composite candidate.
    Environment state, R38 baseline evaluation, and residual actor/critic inputs
    always observe the unmodified physical observation.
    """
    state=obs["state"]
    need(state.shape[-1]==103,"V44_BASE_OBS_SHAPE")
    mask=xp.asarray(V44_ARM_STATE_MASK,dtype=state.dtype)
    return {**obs,"state":state*mask}


def v44_action(xp,base_action,residual,lo,hi):
    """COM-compensated lower/waist authority (0.08/0.10 rad) + full arm authority (0.625 rad).
    Zero residual equals base_action; existing base target excess can never increase.
    """
    need(base_action.shape==residual.shape and base_action.shape[-1]==29
         and lo.shape==hi.shape==(29,),"V44_ACTION_SHAPE")
    cap=xp.asarray(V44_CAP_RAD,dtype=base_action.dtype)/.5
    offset=cap*xp.clip(residual,-1.,1.)
    return xp.clip(base_action+offset,xp.minimum(lo,base_action),xp.maximum(hi,base_action))


def v44_cmd_ik_proximity(xp,action,arm_ref_action):
    """Zero-lag per-side exponential proximity of delivered arm targets to IK reference."""
    need(action.shape[-1]==29 and arm_ref_action.shape==(14,),"V44_CMD_IK_SHAPE")
    diff_rad=.5*(action[...,15:]-arm_ref_action)
    e=diff_rad.reshape(diff_rad.shape[:-1]+(2,7))
    return xp.exp(-xp.mean((e/V44_CMD_IK_SIGMA_RAD)**2,axis=-1))


def v44_reward(xp,error,tilt,tracking2,orientation,posture_lr,cmd_ik_lr,rel_error,height_diff,
               torso_vz,torso_wxy2,foot_dvz_lr,base_action,action,previous_action,
               force,caps,lo,hi,streak,preclock,valid,terminal):
    """Symmetric bimanual C1 acquisition + zero-lag IK command guidance + retention drift guard.
    Replaces V2 delta on top of original LM2 native reward. Positive sum <= 0.06/control.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==posture_lr.shape==cmd_ik_lr.shape==foot_dvz_lr.shape==shape+(2,)
         and tracking2.shape==shape+(3,)
         and all(x.shape==shape+(29,) for x in (base_action,action,previous_action,force))
         and caps.shape==lo.shape==hi.shape==(29,)
         and all(x.shape==shape for x in (orientation,rel_error,height_diff,torso_vz,torso_wxy2,
                                          streak,preclock,valid,terminal)),"V44_REWARD_SHAPE")
    p=.5/(1.+(error/V44_POS_SIGMAS_M[0])**2)+.5/(1.+(error/V44_POS_SIGMAS_M[1])**2)
    t=(.5/(1.+(tilt/math.radians(V44_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1.+(tilt/math.radians(V44_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*t+.5*p*t
    sig2=xp.asarray(V44_TRACK_SIGMA,dtype=error.dtype)**2
    scaled_tr=tracking2/sig2
    track=xp.exp(-xp.mean(scaled_tr,axis=-1))
    gate=xp.all((error<=.15)&(tilt<=math.radians(30.)),axis=-1)
    next_streak=xp.where(valid & ~terminal & gate,xp.where(preclock==0,0,streak)+1,0)
    bi=lambda x:.65*xp.mean(x,axis=-1)+.35*xp.min(x,axis=-1)
    arm_guide=.5*xp.clip(bi(posture_lr),0.,1.)+.5*xp.clip(bi(cmd_ik_lr),0.,1.)
    geom=.5/(1.+(rel_error/V44_REL_SIGMA_M)**2)+.5/(1.+(height_diff/V44_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*xp.clip(orientation,0.,1.)+.40*arm_guide+.25*geom)*track
    torso_stab=xp.exp(-2.*torso_vz**2-.5*torso_wxy2)
    foot_stab=xp.exp(-5.*xp.mean(foot_dvz_lr**2,axis=-1))
    stability=(.5*torso_stab+.5*foot_stab)*track
    rate=xp.where((preclock==0)[...,None],0.,.5*(action-previous_action))
    residual=.5*(action-base_action)
    excess=xp.maximum(xp.maximum(lo-action,action-hi),0.)
    normalized_force=xp.abs(force)/caps
    drift=xp.minimum(scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2],V44_DRIFT_CAP)
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=xp.clip(next_streak/V44_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=xp.mean(residual[...,:15]**2,axis=-1),
             arm_residual=xp.mean(residual[...,15:]**2,axis=-1),
             target_rate=xp.sum(rate**2,axis=-1),
             torque_reserve=xp.mean(xp.maximum(normalized_force-.8,0.)**2,axis=-1),
             target_excess=xp.sum(excess**2,axis=-1))
    parts={k:xp.where(valid & (~terminal if w>0 else True),a.DT*w*raw[k],0.)
           for k,w in V44_WEIGHTS.items()}
    return parts,next_streak


def v44_run_contract():
    return dict(schema=V44_SCHEMA,
                parent=dict(policy_sha256=a.R38_POLICY_SHA256,
                    fullstate_sha256=a.R38_FULLSTATE_SHA256,
                    normalizer_count=a.R38_NORMALIZER_COUNT,
                    prior_coord_not_resumed=True),
                consumed_v43_coord=dict(head=V43_RUN_HEAD,tree=V43_RUN_TREE,
                    manifest_sha256=V43_RUN_MANIFEST,plan_sha256=V43_RUN_PLAN_SHA,
                    terminal_sha256=V43_RUN_TERMINAL_SHA,training_sha256=V43_RUN_TRAINING_SHA,
                    disposition="HOLD_C1"),
                base="freeze_actor_and_normalizer_on_arm_nominalized_prestate_view",
                base_observation_arm_nominalization=dict(enabled_for_candidate_only=True,
                    r38_reference_baseline_unmodified=True,
                    residual_actor_and_critic_receive_full_true_obs=True,
                    zeroed_state_slices=[list(s) for s in V44_ARM_STATE_SLICES]),
                residual_actor="separate_29_dim_trainable_distribution_zero_mean_init",
                latent_distribution=dict(kind="diagonal_normal_then_tanh",
                    initial_std=V44_STD_INIT,
                    log_std_bounds=[math.log(V44_STD_MIN),math.log(V44_STD_MAX)],
                    mean_head_init="zero",sample_storage="pre_tanh_z",deterministic_zero_only=True),
                ppo_likelihood="sampled_latent_residual_pre_mapping_not_effective_action",
                action_history="effective_action",
                residual_caps_rad=list(V44_CAP_RAD),
                action_scale_rad=.5,
                limit_rule="no_new_or_increased_base_target_excess",
                reward=dict(weights=V44_WEIGHTS,positive_cap_per_control=.06,
                    position_sigmas_m=list(V44_POS_SIGMAS_M),
                    tilt_sigmas_deg=list(V44_TILT_SIGMAS_DEG),
                    rel_sigma_m=V44_REL_SIGMA_M,height_sigma_m=V44_HEIGHT_SIGMA_M,
                    cmd_ik_sigma_rad=V44_CMD_IK_SIGMA_RAD,
                    tracking_sigma=list(V44_TRACK_SIGMA),
                    tracking_drift_cap=V44_DRIFT_CAP,
                    bimanual_symmetry_mix=dict(mean=.65,min=.35),
                    base="original_LM2_native_reward_without_V2_delta",
                    hold_ramp_controls=int(V44_HOLD_RAMP),hold_min_dwell_controls=1,
                    quality_mix=dict(position=.25,tilt=.25,joint=.5),
                    pose_align_mix=dict(orientation_so3=.35,arm_posture_and_cmd_ik=.40,bimanual_geometry=.25),
                    stability_mix=dict(torso_vel=.50,foot_impact=.50),
                    terminal_positive_zero=True,fixed_ik_aux=False,lower_teacher_aux=False),
                stage=v.stage("C1"),
                strict_evaluation=contract("d1")["stage"],
                prospective_preflight=dict(controls_cap=COORD_PREFLIGHT,gradient_controls=262144,
                    lifecycle_controls=256,optimizer_updates=0,authorized=True),
                prospective_pilot=dict(authorized=True,rollouts=V44_ROLLOUTS,
                    passes_per_rollout=V44_PASSES,minibatches=V44_MINIBATCHES,
                    training_transitions=V44_TRANSITIONS,
                    optimizer_attempt_cap=V44_ATTEMPTS,
                    validation_controls_cap=V44_VALIDATION_CONTROLS,
                    matched_controls_cap=V44_MATCHED_RESERVE,
                    total_controls_cap=V44_TRANSITIONS+V44_VALIDATION_CONTROLS+V44_MATCHED_RESERVE,
                    validation_seeds=list(COORD_VAL_SEEDS),matched_seeds=list(COORD_TEST_SEEDS),
                    horizon=64,validation_each_rollout=True,checkpoint_roles=["BEST","FINAL"],
                    matched_unique_policies=True,
                    lr_initial=V44_INITIAL_LR,lr_min=V44_MIN_LR,lr_max=V44_MAX_LR,
                    critic_lr_floor=V44_CRITIC_LR,
                    kl_low=V44_LOW_KL,kl_reduce=V44_REDUCE_KL,
                    kl_reduce_factor=V44_REDUCE_FACTOR,kl_soft_factor=V44_SOFT_FACTOR,
                    kl_pass_growth=V44_PASS_GROWTH,
                    kl_soft=cp_kl.SOFT_KL,kl_hard=cp_kl.HARD_KL),
                architecture=dict(actor=list(V44_ACTOR_WIDTHS),critic=list(V44_CRITIC_WIDTHS),
                    hidden="tanh",zero_output_heads=True,normalizer="frozen_R38_no_updates",
                    value_loss_coefficient=V44_VALUE_COEF,policy_clip=.2,
                    gamma=V44_GAMMA,gae_lambda=V44_GAE_LAMBDA,
                    reward_scaling=V44_REWARD_SCALING,entropy_cost=V44_ENTROPY_COST,
                    max_grad_norm=1.),
                evaluation_charge="reserve_3072_once_unique_policies_actual_controls_reported",
                seeds=dict(preflight_and_init=26021421,pilot=a.TRAIN_SEED),
                evaluation_profile="physical_C1_deterministic_V2_reward_telemetry_only",
                training_conditional_on="verified_native_preflight",
                native_controls_authorized=V44_PHYSICAL,
                optimizer_updates_authorized=V44_ATTEMPTS,
                runtime_authorized=True,training_authorized=True,
                matched_eval_authorized=True,continuation_authorized=False,
                training_transitions=0,
                watchdog_seconds=V44_WATCHDOG,gpu_cap_mib=rt.GPU_CAP,
                output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_scheduling="owner_manual_no_process_probe")


def v44_admission(host_path,head):
    current=source_check(head,"coord_v44")
    proof,oldraw=retained_v43()
    oldsource=dict(head=V43_RUN_HEAD,tree=V43_RUN_TREE)
    prior_plan,raw,files,env=v.clone(v43_admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==V43_RUN_HEAD and p=="coord_v43" else None))(
                    host_path,V43_RUN_HEAD)
    need(terrain.canonical(prior_plan)==oldraw
         and terrain.sha(oldraw)==V43_RUN_PLAN_SHA,"V44_PRIOR_V43_PLAN_PIN")
    plan=dict(prior_plan,source=current,schema=V44_SCHEMA,
              prior_v43_coord=proof,prior_v43_plan_sha256=V43_RUN_PLAN_SHA,
              training=v44_run_contract(),runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=True,continuation_authorized=False,
              scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def v44_schedule():
    def row(kind,r,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=int(kind=="sgd"),
                    pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144)]
    for r in range(1,V44_ROLLOUTS+1):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(V44_PASSES) for m in range(V44_MINIBATCHES))
        rows.append(row("validation",r,2048))
    rows.append(row("matched",V44_ROLLOUTS,3072))
    return [dict(index=i,**row) for i,row in enumerate(rows)]


def v44_valid_lr(lr):
    return isinstance(lr,(int,float)) and math.isfinite(lr) and V44_MIN_LR<=lr<=V44_MAX_LR


def v44_after_update(lr,values,last):
    need(v44_valid_lr(lr) and 0<len(values)<=V44_MINIBATCHES and all(math.isfinite(x) for x in values),
         "V44_PASS")
    if not last:return lr,None
    need(len(values)==V44_MINIBATCHES,"V44_PASS_SIZE")
    mean=math.fsum(values)/len(values)
    return (min(V44_MAX_LR,lr*V44_PASS_GROWTH) if mean<V44_LOW_KL else lr),mean


def v44_decision(m,gn,finite,lr):
    need(v44_valid_lr(lr),"V44_LR_DOMAIN")
    ok=(finite is True and isinstance(gn,(int,float)) and math.isfinite(gn) and gn>=0
        and set(m)=={"loss","policy_loss","value_loss","entropy","entropy_loss",
                     "diagnostic_approx_kl","diagnostic_clip_fraction",
                     "log_std_min","log_std_max"}
        and all(isinstance(x,(float,int)) and math.isfinite(x) for x in m.values()))
    if not ok:return "HARD_INVALID",lr
    if not (m["value_loss"]>=0 and m["diagnostic_approx_kl"]>=-1e-6
            and 0<=m["diagnostic_clip_fraction"]<=1
            and math.log(V44_STD_MIN)-1e-6<=m["log_std_min"]<=m["log_std_max"]<=math.log(V44_STD_MAX)+1e-6
            and math.isclose(m["entropy_loss"],-V44_ENTROPY_COST*m["entropy"],abs_tol=2e-6,rel_tol=2e-6)
            and math.isclose(m["loss"],m["policy_loss"]+m["value_loss"]+m["entropy_loss"],abs_tol=2e-6,rel_tol=2e-6)):
        return "HARD_INVALID",lr
    q=m["diagnostic_approx_kl"]
    if q>cp_kl.HARD_KL:return "HARD_KL",lr
    if q>=cp_kl.SOFT_KL:return "SOFT_STOP",max(V44_MIN_LR,lr*V44_SOFT_FACTOR)
    nxt=max(V44_MIN_LR,lr*V44_REDUCE_FACTOR) if q>V44_REDUCE_KL else lr
    return "UPDATE",nxt


_v44_ns=dict(vars(cp_kl),INITIAL_LR=V44_INITIAL_LR,MIN_LR=V44_MIN_LR,
             valid_lr=v44_valid_lr,after_update=v44_after_update,
             schedule=v44_schedule,decision=v44_decision,
             PHYSICAL=V44_PHYSICAL,ATTEMPTS=V44_ATTEMPTS,
             obj=SimpleNamespace(ROLLOUTS=V44_ROLLOUTS))
_v44_ns["stop_record"]=v.clone(cp_kl.stop_record,_v44_ns)
class V44Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,v44_schedule())
        need(not cp_kl.hard_path(slot).exists(),"V44_LEDGER_EXISTS")
    soft_stop=v.clone(cp_kl.Ledger.soft_stop,_v44_ns)
    hard_stop=v.clone(cp_kl.Ledger.hard_stop,_v44_ns)


def v44_kernels(api,native,env,wrap_ns,nets,base_parts,lo,hi,arm_ref_action):
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    norm,base_actor,_=base_parts
    default=xp.asarray(native._default_pose)
    caps=xp.max(xp.abs(native._lm2_caps),axis=-1)
    arm_ref=xp.asarray(arm_ref_action,xp.float32)
    dist=nets.parametric_action_distribution
    def base(obs):
        return jax.lax.stop_gradient(dist.mode(nets.policy_network.apply(norm,base_actor,v44_base_obs(xp,obs))))
    l,h=xp.asarray(lo),xp.asarray(hi)
    cap=xp.asarray(V44_CAP_RAD,xp.float32)
    boundary=v.clone(cp_ppo.boundary_audit,dict(vars(cp_ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=wrap_ns["TERMINAL_FIELDS"])))
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    def collector(n,t,lifecycle=False):
        @jax.jit
        def collect(params,state,streak,key):
            def tick(carry,_):
                s,old_streak,k=carry;k,sub=jax.random.split(k)
                prev_done=s.done!=0
                clock=xp.where(prev_done,0,s.info["steps"]).astype(xp.float32)
                old_streak=xp.where(prev_done,0,old_streak)
                prev=s.info["last_act"];old_foot=s.data.sensordata[:,native._foot_linvel_sensor_adr][:,:,2]
                ba=base(s.obs);mu,ls=v43_actor(xp,params["policy"],s.obs,norm)
                z=mu if lifecycle else mu+xp.exp(ls)*jax.random.normal(sub,mu.shape,mu.dtype)
                lp=residual_log_prob(xp,z,mu,ls)
                act=v44_action(xp,ba,xp.tanh(z),l,h)
                post=env.step(s,act);i=post.info
                err=xp.stack([i["lm2_left_error"],i["lm2_right_error"]],-1)
                tilt=xp.stack([i["lm2_left_tilt"],i["lm2_right_tilt"]],-1)
                tr=xp.stack([post.metrics["terrain_tracking_"+k_+"2"] for k_ in ("x","y","yaw")],-1)
                posture=xp.stack([i["lm2_v2_left_posture"],i["lm2_v2_right_posture"]],-1)
                cmd_ik=v44_cmd_ik_proximity(xp,act,arm_ref)
                foot_dvz=i["coord_foot_z"]-old_foot
                valid=(i["lm2_valid"]==1)&(i["terrain_valid"]==1)
                term=i["lm2_terminal"]==1
                force=i["coord_force"]
                parts,st=v44_reward(xp,err,tilt,tr,i["lm2_orientation"],posture,cmd_ik,
                                    i["v43_rel_error"],i["v43_height_diff"],
                                    i["coord_torso_vz"],i["coord_torso_wxy2"],foot_dvz,
                                    ba,act,prev,force,caps,l,h,old_streak,clock,valid,term)
                reward=i["lm2_native_reward"]+sum(parts.values())
                excess=lambda u:xp.maximum(xp.maximum(l-u,u-h),0.)
                rate=xp.where((clock==0)[:,None],0.,.5*(act-prev))
                res_rad=.5*(act-ba)
                m={k_:(1-post.done if k_=="discount" else i[k_]) for k_ in pre.MASKS}
                m.update(clock=clock,previous_streak=old_streak,streak=st,
                    error_l=err[:,0],error_r=err[:,1],tilt_l=tilt[:,0],tilt_r=tilt[:,1],
                    tracking_x2=tr[:,0],tracking_y2=tr[:,1],tracking_yaw2=tr[:,2],
                    orientation=i["lm2_orientation"],posture_l=posture[:,0],posture_r=posture[:,1],
                    cmd_ik_l=cmd_ik[:,0],cmd_ik_r=cmd_ik[:,1],
                    rel_error=i["v43_rel_error"],height_diff=i["v43_height_diff"],
                    native_reward=i["lm2_native_reward"],reward=reward,
                    torso_vz=i["coord_torso_vz"],torso_wxy2=i["coord_torso_wxy2"],
                    foot_dvz_l=foot_dvz[:,0],foot_dvz_r=foot_dvz[:,1],
                    joint_excess=post.metrics["terrain_joint_excess"],ctrl_excess=post.metrics["terrain_ctrl_excess"],
                    map_excess_increase=xp.max(xp.maximum(excess(act)-excess(ba),0.),-1),
                    target_error=xp.max(xp.abs(i["coord_target"]-(default+.5*act)),-1),
                    history_error=xp.maximum(xp.max(xp.abs(i["coord_current"]-act),-1),
                                            xp.max(xp.abs(i["coord_previous"]-prev),-1)),
                    base_identity_error=xp.max(xp.abs(v44_action(xp,ba,xp.zeros_like(ba),l,h)-ba),-1),
                    residual_cap_excess=xp.max(xp.maximum(xp.abs(res_rad)-cap,0.),-1),
                    lower_residual_mse=xp.mean(res_rad[:,:15]**2,-1),
                    arm_residual_mse=xp.mean(res_rad[:,15:]**2,-1),
                    rate_sum=xp.sum(rate**2,-1),
                    reserve_mse=xp.mean(xp.maximum(xp.abs(force)/caps-.8,0.)**2,-1),
                    target_excess_sum=xp.sum(excess(act)**2,-1),log_prob=lp,
                    valid_boundary=boundary(jax,xp,s,post) if lifecycle else xp.ones_like(reward),
                    base_action_max=xp.max(xp.abs(ba),-1),residual_action_max=xp.max(xp.abs(act),-1))
                m.update({"part_"+k_:x for k_,x in parts.items()})
                m={k_:xp.asarray(x,xp.float32) for k_,x in m.items()}
                row=dict(obs=s.obs,next_obs=post.obs,z=z,old_lp=lp,m=m,
                         sample=dict(base=ba[:16],effective=act[:16],previous=prev[:16],force=force[:16],
                                     mu=mu[:16],log_std=ls[:16],z=z[:16]))
                return (post,st,k),row
            (state,streak,_),trace=jax.lax.scan(tick,(state,streak,key),None,length=t)
            return state,streak,jax.tree_util.tree_map(lambda x:xp.swapaxes(x,0,1),trace)
        return collect
    @jax.jit
    def lp_check(params,data):
        mu,ls=v43_actor(xp,params["policy"],data["obs"],norm)
        lp=residual_log_prob(xp,data["z"],mu,ls)
        return xp.max(xp.abs(lp-data["old_lp"])),b.finite_tree(jax,xp,(data,lp))
    def objective(params,batch):
        baseline=coord_critic(xp,params["value"],batch["obs"],norm)
        bootstrap=coord_critic(xp,params["value"],{k_:x[:,-1] for k_,x in batch["next_obs"].items()},norm)
        tr=batch["truncation"];term=(1-batch["discount"])*(1-tr)
        vs,adv=api["losses"].compute_gae(truncation=tr.T,termination=term.T,
            rewards=(V44_REWARD_SCALING*batch["reward"]).T,values=baseline.T,
            bootstrap_value=bootstrap,lambda_=V44_GAE_LAMBDA,discount=V44_GAMMA)
        vs=jax.lax.stop_gradient(vs.T);adv=jax.lax.stop_gradient(adv.T)
        adv=(adv-xp.mean(adv))/(xp.std(adv)+1e-8)
        mu,ls=v43_actor(xp,params["policy"],batch["obs"],norm)
        lp=residual_log_prob(xp,batch["z"],mu,ls)
        logratio=lp-batch["old_lp"];ratio=xp.exp(logratio)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,.8,1.2)*adv))
        vl=V44_VALUE_COEF*xp.mean((baseline-vs)**2)
        ent=xp.mean(v43_entropy(xp,ls))
        el=-V44_ENTROPY_COST*ent
        total=pl+vl+el
        return total,dict(loss=total,policy_loss=pl,value_loss=vl,
            entropy=ent,entropy_loss=el,
            diagnostic_approx_kl=xp.mean(xp.expm1(logratio)-logratio),
            diagnostic_clip_fraction=xp.mean(xp.abs(ratio-1.)>.2),
            log_std_min=xp.min(ls),log_std_max=xp.max(ls))
    @jax.jit
    def gradient(params,batch):
        (loss,m),grads=jax.value_and_grad(objective,has_aux=True)(params,batch)
        gn=ox.global_norm(grads)
        head=grads["policy"]["layers"]["2"]
        channels=xp.sqrt(xp.sum(head["w"]**2,axis=0)+head["b"]**2)
        return grads,m,gn,b.finite_tree(jax,xp,(loss,m,grads,gn)),channels
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        val_lr=xp.maximum(lr,xp.asarray(V44_CRITIC_LR,xp.float32))
        scaled=dict(policy=jax.tree_util.tree_map(lambda x:-lr*x,delta["policy"]),
                    value=jax.tree_util.tree_map(lambda x:-val_lr*x,delta["value"]))
        p=ox.apply_updates(params,scaled)
        p=dict(p,policy=dict(p["policy"],log_std=xp.clip(p["policy"]["log_std"],
               math.log(V44_STD_MIN),math.log(V44_STD_MAX))))
        return p,nxt,cp_ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(scaled,p,nxt))
    return dict(base=base,reset=jax.jit(env.reset),collect=collector(8192,32),
                lifecycle=collector(4,64,True),tx=tx,gradient=gradient,update=update,lp_check=lp_check)


def v44_reduce(m,n,t):
    need(set(m)==set(V44_SCALARS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"V44_TRACE_SCHEMA")
    summary=cp_ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    clock=m["clock"];st=m["streak"];prior_=m["previous_streak"]
    term=m["lm2_terminal"]==1;valid=m["lm2_valid"]==1
    err=np.stack([m["error_l"],m["error_r"]],-1);tilt=np.stack([m["tilt_l"],m["tilt_r"]],-1)
    tracking=np.stack([m["tracking_x2"],m["tracking_y2"],m["tracking_yaw2"]],-1)
    posture=np.stack([m["posture_l"],m["posture_r"]],-1)
    cmd_ik=np.stack([m["cmd_ik_l"],m["cmd_ik_r"]],-1)
    foot_dvz=np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1)
    p=.5/(1+(err/V44_POS_SIGMAS_M[0])**2)+.5/(1+(err/V44_POS_SIGMAS_M[1])**2)
    q=(.5/(1+(tilt/math.radians(V44_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1+(tilt/math.radians(V44_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*q+.5*p*q
    sig2=np.asarray(V44_TRACK_SIGMA,np.float32)**2
    scaled_tr=tracking/sig2
    track=np.exp(-np.mean(scaled_tr,axis=-1))
    gate=np.all((err<=.15)&(tilt<=math.radians(30.)),axis=-1)
    want=np.where(valid&~term&gate,np.where(clock==0,0,prior_)+1,0)
    bi=lambda x:.65*np.mean(x,-1)+.35*np.min(x,-1)
    arm_guide=.5*np.clip(bi(posture),0.,1.)+.5*np.clip(bi(cmd_ik),0.,1.)
    geom=.5/(1+(m["rel_error"]/V44_REL_SIGMA_M)**2)+.5/(1+(m["height_diff"]/V44_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*np.clip(m["orientation"],0.,1.)+.40*arm_guide+.25*geom)*track
    stability=(.5*np.exp(-2.*m["torso_vz"]**2-.5*m["torso_wxy2"])
               +.5*np.exp(-5.*np.mean(foot_dvz**2,-1)))*track
    drift=np.minimum(scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2],V44_DRIFT_CAP)
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=np.clip(want/V44_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=m["lower_residual_mse"],
             arm_residual=m["arm_residual_mse"],
             target_rate=m["rate_sum"],
             torque_reserve=m["reserve_mse"],
             target_excess=m["target_excess_sum"])
    ok=summary["all_valid"] and np.all(m["lm2_command_id"]==0) and np.all(m["valid_boundary"]==1)
    ok &= bool(np.all((clock>=0)&(clock<64)&(clock==np.floor(clock))) and np.all((prior_>=0)&(prior_<=clock))
        and np.all(st==want) and np.all((clock!=0)|(prior_==0)) and np.all((clock!=0)|(m["rate_sum"]==0))
        and np.all(err>=0) and np.all((tilt>=0)&(tilt<=math.pi+1e-6)) and np.all(tracking>=0)
        and np.all((m["orientation"]>=0)&(m["orientation"]<=1.000001))
        and np.all((posture>=0)&(posture<=1.000001))
        and np.all((cmd_ik>=0)&(cmd_ik<=1.000001))
        and np.all(m["rel_error"]>=0) and np.all(m["height_diff"]>=0))
    if t>1:
        done=m["discount"][:,:-1]==0
        ok &= bool(np.all(clock[:,1:]==np.where(done,0,clock[:,:-1]+1))
                   and np.all(prior_[:,1:]==np.where(done,0,st[:,:-1])))
    expected={k:np.where(valid&(~term if w>0 else True),a.DT*w*raw[k],0.) for k,w in V44_WEIGHTS.items()}
    ok &= all(np.all(raw[k]>=0) and np.allclose(m["part_"+k],x,rtol=0,atol=2e-6) for k,x in expected.items())
    pos=sum(m["part_"+k] for k,w in V44_WEIGHTS.items() if w>0)
    ok &= bool(np.all(pos<=.060001) and np.allclose(m["reward"],m["native_reward"]+sum(m["part_"+k] for k in V44_WEIGHTS),rtol=0,atol=2e-6))
    ok &= all(np.all((m[k]>=0)&(m[k]<=2e-6)) for k in ("map_excess_increase","target_error","history_error",
                                                       "base_identity_error","residual_cap_excess"))
    ok &= bool(np.all(m["base_identity_error"]==0) and np.all(m["base_action_max"]<=1.000001)
               and np.all(m["residual_action_max"]<=1.000001) and np.all(m["torso_wxy2"]>=0))
    stats=dict(bilateral_gate_controls=int((gate&valid&~term).sum()),
               settled_gate_controls=int((gate&valid&~term&(clock>=32)).sum()),
               max_streak=int(st.max()),mean_reward=float(np.mean(m["reward"],dtype=np.float64)),
               mean_torso_vz2=float(np.mean(m["torso_vz"].astype(np.float64)**2)),
               mean_torso_wxy2=float(np.mean(m["torso_wxy2"],dtype=np.float64)),
               mean_foot_dvz2=[float(np.mean(m[k].astype(np.float64)**2)) for k in ("foot_dvz_l","foot_dvz_r")],
               max_target_excess=float(m["ctrl_excess"].max()),max_actual_joint_excess=float(m["joint_excess"].max()))
    return bool(ok),summary,stats


def v44_sample_ok(sample,m,lo,hi,caps,arm_ref_action):
    n=min(16,m["clock"].shape[0]);t=m["clock"].shape[1]
    need(set(sample)=={"base","effective","previous","force","mu","log_std","z"} and
         all(x.shape==(n,t,29) and x.dtype==np.float32 and np.isfinite(x).all() for x in sample.values()),"V44_SAMPLE")
    b0=sample["base"];act=sample["effective"];z=sample["z"]
    if not np.all((sample["log_std"]>=math.log(V44_STD_MIN)-1e-6)&(sample["log_std"]<=math.log(V44_STD_MAX)+1e-6)):
        return False
    if not np.allclose(v44_action(np,b0,np.tanh(z),lo,hi),act,atol=2e-6,rtol=0):return False
    lp=residual_log_prob(np,z,sample["mu"],sample["log_std"])
    if not np.allclose(lp,m["log_prob"][:n],atol=2e-4,rtol=0):return False
    cmd_ik=v44_cmd_ik_proximity(np,act,np.asarray(arm_ref_action,np.float32))
    obs_cmd_ik=np.stack([m["cmd_ik_l"][:n],m["cmd_ik_r"][:n]],-1)
    if not np.allclose(cmd_ik,obs_cmd_ik,atol=2e-6,rtol=0):return False
    parts,st=v44_reward(np,np.stack([m["error_l"][:n],m["error_r"][:n]],-1),
        np.stack([m["tilt_l"][:n],m["tilt_r"][:n]],-1),
        np.stack([m["tracking_x2"][:n],m["tracking_y2"][:n],m["tracking_yaw2"][:n]],-1),
        m["orientation"][:n],np.stack([m["posture_l"][:n],m["posture_r"][:n]],-1),
        obs_cmd_ik,m["rel_error"][:n],m["height_diff"][:n],m["torso_vz"][:n],m["torso_wxy2"][:n],
        np.stack([m["foot_dvz_l"][:n],m["foot_dvz_r"][:n]],-1),
        b0,act,sample["previous"],sample["force"],caps,lo,hi,m["previous_streak"][:n],
        m["clock"][:n],m["lm2_valid"][:n]==1,m["lm2_terminal"][:n]==1)
    return bool(np.array_equal(st,m["streak"][:n]) and all(np.allclose(x,m["part_"+k][:n],atol=2e-6,rtol=0) for k,x in parts.items()))


def v44_arm_ref_action(plan):
    d=np.asarray(plan["geometry"]["base_default_pose"],np.float32)[15:]
    ref=np.asarray(plan["geometry"]["pose_target"],np.float32)[15:]
    return ((ref-d)/.5).astype(np.float32)


def v44_collection_replay(slot,row,report):
    if row["kind"] in ("validation","matched"):return coord_eval_replay(slot,row,report)
    n,t=(4,64) if row["kind"]=="lifecycle" else (8192,32)
    m={}
    need(len(report["pins"])==len(V44_GROUPS),"V44_TRACE_GROUPS")
    for j,(keys,pin) in enumerate(zip(V44_GROUPS,report["pins"])):
        name=f"v44_{row['index']:04d}_{j:02d}.npz"
        need(pin["name"]==name,"V44_TRACE_NAME")
        x=load_npz(slot/name,pin);need(set(x)==set(keys),"V44_TRACE_KEYS");m.update(x)
    name=f"v44_sample_{row['index']:04d}.npz";pin=report["sample"]
    need(pin["name"]==name,"V44_SAMPLE_NAME")
    sample=load_npz(slot/name,pin)
    plan=json.loads((slot/"plan.json").read_bytes());lo,hi=coordinated_bounds(plan)
    caps=np.max(np.abs(read_constants(slot,plan)[1]),axis=-1)
    ok,summary,stats=v44_reduce(m,n,t)
    need(summary==report["summary"] and stats==report["physical"],"V44_TRACE_REPLAY")
    ok &= v44_sample_ok(sample,m,lo,hi,caps,v44_arm_ref_action(plan))
    ok &= bool(report["finite"] is True and math.isfinite(report["lp_error"]) and report["lp_error"]<=2e-4)
    if row["kind"]=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["clock"]==63)) and
                   np.all(sample["z"]==0) and np.all(sample["base"]==sample["effective"]))
    if row["kind"]=="preflight":
        p=report["probe"];ch=np.asarray(p["channels"])
        ok &= bool(np.all(sample["mu"]==0) and np.allclose(sample["log_std"],math.log(V44_STD_INIT),atol=1e-6,rtol=0))
        ok &= bool(p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
                   and p["finite"] is True and len(p["gradient_lanes"])==1024 and len(set(p["gradient_lanes"]))==1024
                   and all(type(i)==int and 0<=i<8192 for i in p["gradient_lanes"])
                   and ch.shape==(29,) and np.isfinite(ch).all() and np.all(ch>1e-10)
                   and v44_decision(p["metrics"],p["grad_norm"],p["finite"],V44_INITIAL_LR)[0]=="UPDATE"
                   and p["metrics"]["diagnostic_approx_kl"]<=.005 and cp_v4.gae_ok(p["gae"]))
    else:need("probe" not in report,"V44_UNEXPECTED_PROBE")
    return bool(ok)


def v44_archive_collection(api,k,params,slot,idx,kind,data,probe=None):
    n,t=(4,64) if kind=="lifecycle" else (8192,32)
    lp,finite=api["jax"].device_get(k["lp_check"](params,data))
    m={key:np.asarray(x,np.float32) for key,x in data["m"].items()}
    _,summary,stats=v44_reduce(m,n,t)
    pins=[cp_archive.archive(slot,f"v44_{idx:04d}_{j:02d}.npz",**{key:m[key] for key in keys})
          for j,keys in enumerate(V44_GROUPS)]
    pin=cp_archive.archive(slot,f"v44_sample_{idx:04d}.npz",**{key:np.asarray(x,np.float32)
                                                           for key,x in data["sample"].items()})
    report=dict(pins=pins,sample=pin,summary=summary,physical=stats,finite=bool(finite),lp_error=float(lp))
    if probe is not None:report["probe"]=probe
    row=v44_schedule()[idx]
    return v44_collection_replay(slot,row,report),report


def v44_eval_api(api,plan,nets,base_parts,lo,hi):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,xp=api["jax"],api["jp"];norm,actor,_=base_parts
    def inference(p,deterministic=True):
        need(deterministic,"V44_EVAL_DETERMINISTIC")
        learner,enabled=p
        def act(obs,key):
            ba_ref=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
            ba_nom=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,v44_base_obs(xp,obs)))
            mu,_=v43_actor(xp,learner,obs,norm)
            corrected=v44_action(xp,ba_nom,xp.tanh(mu),xp.asarray(lo),xp.asarray(hi))
            return xp.where(enabled,corrected,ba_ref),{}
        return act
    cache=[]
    for g,kind in enumerate(("pose","nominal")):
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
             and float(cfg.action_scale)==.5,"V44_EVAL_CONFIG")
        cfg.push_config.enable=False
        native=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=kind,fixed_command=(0.,0.,0.),
                       reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"V44_EVAL_INVENTORY")
        env=EpisodeWrapper(native,episode_length=a.HORIZON,action_repeat=1)
        job=coord_eval_jobs(next(row for row in v44_schedule() if row["kind"]=="validation"),["R38","CANDIDATE"])[g*2]
        default,caps,acaps,alim=map(xp.asarray,(native._default_pose,native._lm2_caps,native._lm2_act_caps,native._lm2_act_limited))
        def make(env,job,default,caps,acaps,alim):
            def run(p,s):
                return previous_eval.native_run(jax,xp,env,inference,p,s,job,default,caps,acaps,alim)
            return jax.jit(jax.vmap(env.reset)),jax.jit(run)
        cache.append(make(env,job,default,caps,acaps,alim))
    return cache


def v44_write_snapshot(api,slot,rollout,params,opt,adam,lr,key):
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(cp_ppo.adam_counter(api,opt)))==adam
         and 0<adam<=rollout*V44_UPDATES_PER_ROLLOUT,"V44_SNAPSHOT_ADAM")
    tag=f"V44_{rollout}";pol=coord_actor_bytes(api,params["policy"])
    state=dict(params=params,optimizer_state=opt,key=key,adam=adam,rollout=rollout,
               training_transitions=rollout*cp_ppo.CAP,normalizer_count=a.R38_NORMALIZER_COUNT,learning_rate=lr)
    full=ser.to_bytes(state)
    need(max(len(pol),len(full))<=rt.LOG_CAP,"V44_SNAPSHOT_CAP")
    pn=f"policy_{tag}.msgpack";fn=f"fullstate_{tag}.msgpack"
    p=dict(name=pn,**terrain.write(slot/pn,pol));f=dict(name=fn,**terrain.write(slot/fn,full))
    terrain.exact(jax,np,params["policy"],ser.from_bytes(params["policy"],terrain.read_pinned(slot/pn,p)),"V44_POLICY_TYPED")
    terrain.exact(jax,np,state,ser.from_bytes(state,terrain.read_pinned(slot/fn,f)),"V44_FULL_TYPED")
    return dict(label=tag,rollout=rollout,policy=p,fullstate=f,adam=adam,
                training_transitions=rollout*cp_ppo.CAP,
                normalizer_count=a.R38_NORMALIZER_COUNT,parent_policy_sha256=a.R38_POLICY_SHA256,
                learning_rate=lr,resume_authorized=False,format="R38_frozen_arm_nominalized_plus_v44_residual_actor")


def v44_snapshot_verify(slot,cp,ledger_adam,lr):
    rr=cp["rollout"];need(1<=rr<=V44_ROLLOUTS and cp["label"]==f"V44_{rr}"
         and cp["policy"]["name"]==f"policy_V44_{rr}.msgpack"
         and cp["fullstate"]["name"]==f"fullstate_V44_{rr}.msgpack"
         and cp["training_transitions"]==rr*cp_ppo.CAP
         and cp["adam"]==ledger_adam and cp["learning_rate"]==lr and not cp["resume_authorized"]
         and cp["normalizer_count"]==a.R38_NORMALIZER_COUNT
         and cp["parent_policy_sha256"]==a.R38_POLICY_SHA256
         and cp["format"]=="R38_frozen_arm_nominalized_plus_v44_residual_actor","V44_SNAPSHOT_RECEIPT")
    pol,full=(rt._unpack(terrain.read_pinned(slot/cp[k]["name"],cp[k])) for k in ("policy","fullstate"))
    def layers(x,widths):
        need(set(x)=={"0","1","2"},"V44_SNAPSHOT_LAYERS")
        for i,(n,m) in enumerate(zip(widths,widths[1:])):
            z=x[str(i)];need(set(z)=={"w","b"},"V44_SNAPSHOT_LAYER")
            rt._f32(z["w"],(n,m),"V44_W");rt._f32(z["b"],(m,),"V44_B")
    need(set(pol)=={"layers","log_std"},"V44_SNAPSHOT_ACTOR")
    layers(pol["layers"],V44_ACTOR_WIDTHS);ls=rt._f32(pol["log_std"],(29,),"V44_STD")
    need(np.all((ls>=math.log(V44_STD_MIN)-1e-6)&(ls<=math.log(V44_STD_MAX)+1e-6)),"V44_SNAPSHOT_STD")
    need(set(full)=={"params","optimizer_state","key","adam","rollout","training_transitions",
                    "normalizer_count","learning_rate"} and int(full["adam"])==ledger_adam
         and full["rollout"]==rr and full["training_transitions"]==rr*cp_ppo.CAP
         and full["normalizer_count"]==a.R38_NORMALIZER_COUNT and full["learning_rate"]==lr,"V44_FULLSTATE")
    rt.tree_exact(pol,full["params"]["policy"],"V44_POLICY_FULL")
    layers(full["params"]["value"],V44_CRITIC_WIDTHS)
    need(set(full["params"])=={"policy","value"} and np.asarray(full["key"]).shape==(2,)
         and np.asarray(full["key"]).dtype==np.uint32,"V44_FULL_KEY")
    def adam_states(x):
        if not isinstance(x,dict):return []
        if set(x)=={"count","mu","nu"}:return [x]
        return [c for y in x.values() for c in adam_states(y)]
    states=adam_states(full["optimizer_state"])
    need(len(states)==1 and int(np.asarray(states[0]["count"]))==ledger_adam,"V44_FULL_ADAM")
    def moments(x,y):
        if isinstance(y,dict):
            need(isinstance(x,dict) and set(x)==set(y),"V44_MOMENT_TREE")
            for k in y:moments(x[k],y[k])
        else:rt._f32(x,np.asarray(y).shape,"V44_MOMENT")
    for moment in ("mu","nu"):moments(states[0][moment],full["params"])
    return cp


_v44_replay=v.clone(cp_kl.replay,_v44_ns)
def v44_ledger_replay(slot):
    ledger,detail=_v44_replay(slot,collection_replay=v44_collection_replay)
    if train.evpath(slot,2,"dispatch").exists():
        p=json.loads((slot/"preflight_pass.json").read_bytes())
        need(p==dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")),"V44_PREFLIGHT_RECEIPT")
    return ledger,detail


def v44_replay_ledger(slot):
    return v44_ledger_replay(slot)[0]


def v44_best_final(slot,detail):
    best=final=None;rank=None
    val=[x for x in detail["collections"] if x["row"]["kind"]=="validation"]
    for info in val:
        r=info["row"]["rollout"];report=info["report"]
        rows=report["review"]["rows"]["CANDIDATE"];newrank=cp_checkpoints.score(rows)
        improved=rank is None or newrank>rank
        path=slot/f"snapshot_{r:04d}.json"
        if improved or r==V44_ROLLOUTS:
            saved=json.loads(path.read_bytes());cp=saved["checkpoint"]
            sgd=[x["report"] for x in detail["sgd"] if x["row"]["rollout"]<=r]
            adam=len(sgd)
            soft=[x for x in detail["soft"] if x["row"]["rollout"]<=r]
            latest_sgd=max([x for x in detail["sgd"] if x["row"]["rollout"]<=r],key=lambda z:z["row"]["index"],default=None)
            latest_soft=max(soft,key=lambda z:z["row"]["index"],default=None)
            lr=(latest_soft["next_learning_rate"] if latest_soft and (not latest_sgd or
                  latest_soft["row"]["index"]>latest_sgd["row"]["index"]) else
                  latest_sgd["report"]["next_learning_rate"] if latest_sgd else V44_INITIAL_LR)
            need(saved["rank"]==list(newrank) and cp["policy"]["sha256"]==report["policy_pins"]["CANDIDATE"],
                 "V44_SNAPSHOT_RANK")
            v44_snapshot_verify(slot,cp,adam,lr)
            if improved:rank,best=newrank,cp
            if r==V44_ROLLOUTS:final=cp
        else:need(not path.exists(),"V44_UNEXPECTED_SNAPSHOT")
    return best,final


def v44_checkpoints(slot):
    ledger,detail=v44_ledger_replay(slot);need(ledger["complete"],"V44_CHECKPOINT_LEDGER")
    best,final=v44_best_final(slot,detail);need(best is not None and final is not None,"V44_MISSING_SNAPSHOT")
    roles=json.loads((slot/"best_final.json").read_bytes())
    need(roles==coord_selected_roles(best,final),"V44_ROLE_REPLAY")
    prefix=dict(ledger,charged_controls=ledger["charged_controls"]-3072,
                dispatched_events=ledger["dispatched_events"]-1,completed_events=ledger["completed_events"]-1,complete=False)
    need(json.loads((slot/"core_complete.json").read_bytes())==dict(status="PPO_CORE_COMPLETE",
         ledger=prefix,checkpoints=[best,final],continuation_authorized=False),"V44_CORE_RECEIPT")
    return [best,final]


def v44_review_summary(slot):
    ledger,detail=v44_ledger_replay(slot);need(ledger["complete"],"V44_REVIEW_INCOMPLETE")
    matched=[x["report"] for x in detail["collections"] if x["row"]["kind"]=="matched"]
    need(len(matched)==1,"V44_MATCHED_COUNT")
    r=matched[0]
    return dict(roles=r["roles"],tracking=r["review"]["tracking"],c1=r["review"]["c1"],physical=r["review"]["physical"],
                actual_matched_dispatch_controls=r["actual_dispatched_controls"],
                actual_matched_active_controls=r["review"]["actual_active_controls"],
                actual_matched_valid_controls=r["review"]["actual_valid_controls"],
                disposition="C1_PASS_REVIEW" if any(r["review"]["c1"][m]["review_ready"] for m in r["modes"] if m!="R38") else "HOLD_C1",
                scientific_acceptance=False,continuation_authorized=False)


def v44_fit(api,plan,slot,ledger):
    import inspect
    from brax.training import distribution
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==V44_SCHEMA and plan["training_authorized"]
         and plan["runtime_authorized"] and plan["matched_eval_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(v44_run_contract()),"V44_FIT_AUTH")
    jax,xp,ser=api["jax"],api["jp"],api["serialization"];host=jax.device_get
    cp_ppo.verify_stock(api["ppo_raw"])
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",api["networks"])):
        path=Path(inspect.getfile(mod)).resolve();pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},"V44_DEP_PIN")
    nets,base_parts=pre.typed_parent(api,plan);norm=base_parts[0]
    frozen=terrain.sha(ser.to_bytes(base_parts))
    native,env,ns=v43_environment(api,plan)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    need(terrain.sha(terrain.canonical(inv))==INV_SHA and int(native._config.episode_length)==1000,"V44_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    terrain.record(slot/"constants.json",dict(default=np.asarray(native._default_pose).tolist(),
                    caps=np.asarray(native._lm2_caps).tolist(),
                    acaps=np.asarray(native._lm2_act_caps).tolist(),
                    alim=np.asarray(native._lm2_act_limited).tolist()))
    lo,hi=coordinated_bounds(plan)
    need(plan["action_bounds"]==dict(lower=lo.tolist(),upper=hi.tolist()),"V44_BOUNDS_PIN")
    arm_ref=v44_arm_ref_action(plan)
    k=v44_kernels(api,native,env,ns,nets,base_parts,lo,hi,arm_ref)
    initkey=jax.random.PRNGKey(26021421);key,sub=jax.random.split(initkey)
    params=v43_init(jax,xp,sub);opt=k["tx"].init(params)
    need(int(host(cp_ppo.adam_counter(api,opt)))==0,"V44_FRESH_ADAM")
    terrain.record(slot/"typed_restore.json",dict(verified=True,base_policy_sha256=a.R38_POLICY_SHA256,
        base_fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
        parent_typed_digest=frozen,adam=0,optimizer_updates=0))
    def reset(n,key):
        s=k["reset"](jax.random.split(key,n))
        need(np.all(host(s.info["lm2_valid"])==1) and np.all(host(s.info["steps"])==0)
             and np.all(host(s.info["lm2_command_id"])==0) and np.all(host(s.info["last_act"])==0)
             and np.all(host(s.info["last_last_act"])==0)
             and all(np.all(host(s.info[g])==1) for g in pre.GATES),"V44_RESET")
        abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
        if n==8192:
            pose=np.asarray(host(s.info["lm2_pose_seed"]))
            need(0<pose.sum()<8192,"V44_RESET_EXPOSURE")
        return s,xp.zeros((n,),xp.float32)
    def first_prestate(s,data):
        terrain.exact(jax,np,s.obs,{k_:x[:,0] for k_,x in data["obs"].items()},"V44_ACTUAL_PRESTATE")
    def gradients(p,batch):
        g,m,gn,finite,ch=k["gradient"](p,batch)
        return g,{key_:float(x) for key_,x in host(m).items()},float(host(gn)),bool(host(finite)),np.asarray(host(ch))
    # Lifecycle identity, actual wrapper time limit + restoration and 0 Adam.
    key,rk,ck=jax.random.split(key,3);state,st=reset(4,rk)
    idx=ledger.begin("lifecycle",0);_,_,data=k["lifecycle"](params,state,st,ck)
    first_prestate(state,data)
    good,rec=v44_archive_collection(api,k,params,slot,idx,"lifecycle",data)
    ledger.end(idx,good,rec);need(good,"V44_LIFECYCLE_GATE")
    del data,state,st
    key,rk,ck,pk=jax.random.split(key,4);state,st=reset(8192,rk)
    idx=ledger.begin("preflight",0);_,_,data=k["collect"](params,state,st,ck)
    first_prestate(state,data)
    m={key_:np.asarray(x,np.float32) for key_,x in data["m"].items()}
    lp,finite=host(k["lp_check"](params,data))
    need(v44_reduce(m,8192,32)[0] and bool(finite) and float(lp)<=2e-4,"V44_PREFLIGHT_TRANSITION")
    ids=jax.random.permutation(pk,xp.arange(8192))[:1024]
    slim=coord_loss_data(data);batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    grads,metrics,gn,finite,channels=gradients(params,batch)
    probe=dict(metrics=metrics,grad_norm=gn,finite=finite,channels=channels.tolist(),
               adam=int(host(cp_ppo.adam_counter(api,opt))),
               normalizer_count=int(host(norm.count)),gae=cp_v4.gae_probe(api),
               gradient_lanes=np.asarray(host(ids)).tolist())
    good,rec=v44_archive_collection(api,k,params,slot,idx,"preflight",data,probe)
    ledger.end(idx,good,rec);need(good,"V44_PREFLIGHT_GRADIENT")
    need(terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(cp_ppo.adam_counter(api,opt)))==0,
         "V44_PREFLIGHT_FROZEN")
    for i in range(2):
        row=v44_schedule()[i];res=json.loads(train.evpath(slot,i,"result").read_bytes())
        need(res["ok"] and res["dispatch"]==terrain.receipt(train.evpath(slot,i,"dispatch"))
             and v44_collection_replay(slot,row,res["report"]),"V44_PREFLIGHT_REPLAY")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")))
    print("LM2_V44_COORD_PREFLIGHT_PASS",flush=True)
    del data,slim,batch,grads,state,st,m
    # Fresh independent pilot stream. Preflight samples never enter Adam.
    key,rk=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED));state,st=reset(8192,rk)
    adam=0;lr=V44_INITIAL_LR
    selector=cp_checkpoints.BestFinal(slot,COORD_VAL_SEEDS,COORD_TEST_SEEDS,V44_ROLLOUTS)
    eval_api=v44_eval_api(api,plan,nets,base_parts,lo,hi)
    for rollout in range(1,V44_ROLLOUTS+1):
        key,ck=jax.random.split(key)
        idx=ledger.begin("collect",rollout);prestate=state;state,st,data=k["collect"](params,state,st,ck)
        first_prestate(prestate,data);del prestate
        good,rec=v44_archive_collection(api,k,params,slot,idx,"collect",data)
        ledger.end(idx,good,rec);need(good,"V44_COLLECTION")
        slim=coord_loss_data(data);del data
        for p in range(V44_PASSES):
            key,pk=jax.random.split(key)
            ids=jax.random.permutation(pk,xp.arange(8192,dtype=xp.int32)).reshape(V44_MINIBATCHES,1024)
            need(cp_archive.permutation_ok(np.asarray(host(ids))),"V44_PERMUTATION")
            vals=[];soft=False
            for minibatch in range(V44_MINIBATCHES):
                batch=jax.tree_util.tree_map(lambda x:x[ids[minibatch]],slim)
                grads,m,gn,finite,_=gradients(params,batch)
                action,used=v44_decision(m,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(m,gn,finite,lr);raise RuntimeError("V44_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(m,gn,finite,lr);soft=True;break
                vals.append(m["diagnostic_approx_kl"])
                nxt,mean=v44_after_update(used,vals,minibatch==V44_MINIBATCHES-1)
                idx=ledger.begin("sgd",rollout,p,minibatch)
                p_next,opt_next,count,ok=k["update"](params,opt,grads,xp.asarray(used,xp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=m,gradient_finite=finite,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V44_ADAM");params,opt,adam,lr=p_next,opt_next,count,nxt
            if soft:break
        del slim,batch,grads
        need(adam>0 and terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(norm.count))==a.R38_NORMALIZER_COUNT,
             "V44_FROZEN_AFTER_ROLLOUT")
        row=v44_schedule()[ledger.index]
        digest=terrain.sha(coord_actor_bytes(api,params["policy"]))
        review=coord_run_eval(api,slot,ledger,row,["R38","CANDIDATE"],
                    dict(R38=params["policy"],CANDIDATE=params["policy"]),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        selector.observe(rollout,review["rows"]["CANDIDATE"],
                         lambda r:v44_write_snapshot(api,slot,r,params,opt,adam,lr,key))
        print("LM2_V44_COORD_ROLLOUT",rollout,f"/{V44_ROLLOUTS}","adam",adam,"lr",lr,flush=True)
    del state,st
    led,detail=v44_ledger_replay(slot)
    need(ledger.index==len(v44_schedule())-1 and led["accounting_verified"] and
         led["charged_controls"]==V44_PHYSICAL-3072 and led["training_transitions"]==V44_TRANSITIONS and
         led["optimizer_updates"]==adam and led["skipped_optimizer_slots"]+adam==V44_ATTEMPTS,"V44_CORE_COMPLETE")
    best,final=v44_best_final(slot,detail)
    need(best==selector.best and final==selector.final and best is not None and final is not None,"V44_BEST_FINAL")
    roles=coord_selected_roles(best,final)
    terrain.record(slot/"core_complete.json",dict(status="PPO_CORE_COMPLETE",ledger=led,checkpoints=[best,final],
                   continuation_authorized=False))
    terrain.record(slot/"best_final.json",roles)
    modes=["R38"]+list(dict.fromkeys(roles["roles"].values()))
    actors={"R38":params["policy"]}
    for cp in (best,final):
        if cp["label"] in modes:
            raw=terrain.read_pinned(slot/cp["policy"]["name"],cp["policy"])
            actors[cp["label"]]=ser.from_bytes(params["policy"],raw)
            need(terrain.sha(coord_actor_bytes(api,actors[cp["label"]]))==cp["policy"]["sha256"],"V44_EVAL_TYPED_READ")
    coord_run_eval(api,slot,ledger,v44_schedule()[ledger.index],modes,actors,roles["policy_pins"],eval_api,roles["roles"])
    need(terrain.sha(ser.to_bytes(base_parts))==frozen,"V44_FINAL_FROZEN")
    return [best,final]


def v44_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=V44_SLOT,PHYSICAL=V44_PHYSICAL,ATTEMPTS=V44_ATTEMPTS,
        WATCHDOG=V44_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=v44_admission,Ledger=V44Ledger,replay_ledger=v44_replay_ledger,
        checkpoints=v44_checkpoints,review_summary=v44_review_summary)


def v44_worker(slot,token):
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":v44_fit}))
    return v.clone(train.worker,ns)(slot,token,route=v44_route())


# V4.5 COORD: retention-gated IK feed-forward curriculum + whole-body residual PPO.
# Frozen R38 always receives the unmodified physical observation (V4.4 masking
# was rejected). The known arm displacement is supplied by a scalar blend that
# only advances after a validation gate; PPO spends its KL budget on legs,
# waist and arm trim. Every prior route and replay function stays intact.
V44_RUN_HEAD="1c14cfdf8e573efeeda60406a9427d631d97d1e5"
V44_RUN_TREE="23a1e039b26f1ac9496a39910d114f90bda11c53"
V44_RUN_MANIFEST="cd1b5bdad329de9d05e9d48a6598c76d2e90412e0d446c57389b93bb68a83719"
V44_RUN_PLAN_SHA="1642c9a85fe60f5efaa738171d346dc6ff93f1713ebe9007d56a133dd701fc63"
V44_RUN_TERMINAL_SHA="42c18125fab3f3a23844c51bc2b82e375dbbaff5e841f3e6d357e26e999d5286"
V44_RUN_TRAINING_SHA="30718fef3ae96ac90efb893ceb68fa9ad842882ad8ccecca0a16777e5b8c37e7"
V44_RUN_BEST_SHA="e08f26bf4717d7a39e71a97a805dd6126895ee5b34f53bc53b5217d595175a0f"
V44_RUN_FINAL_SHA="fd67a3fe27eb21ea01a3a1e34b65b8156554c004e1a490c6ee4ae166d8b1021c"

V45_SCHEMA="IARL_LM2_A_V45_COORD_PREFLIGHT_PPO_MATCHED_ONCE_1"
V45_SLOT=terrain.STORAGE/("iarl_lm2-a_v45_coord_once_"+a.LM2_HOST_SHA256)
V45_CAP_RAD=(.15,)*15+(.625,)*14
V45_STD_INIT=(.20,)*15+(.10,)*14
V45_STD_MIN=V44_STD_MIN
V45_STD_MAX=V44_STD_MAX
V45_ACTOR_WIDTHS=(103,256,128,29)
V45_CRITIC_WIDTHS=(216,256,128,1)
V45_ROLLOUTS=40
V45_PASSES=4
V45_MINIBATCHES=8
V45_VALIDATE_EVERY=2
V45_UPDATES_PER_ROLLOUT=V45_PASSES*V45_MINIBATCHES
V45_ATTEMPTS=V45_ROLLOUTS*V45_UPDATES_PER_ROLLOUT
V45_TRANSITIONS=V45_ROLLOUTS*cp_ppo.CAP
V45_VALIDATION_CONTROLS=V45_ROLLOUTS//V45_VALIDATE_EVERY*2048
V45_MATCHED_RESERVE=3072
V45_PHYSICAL=COORD_PREFLIGHT+V45_TRANSITIONS+V45_VALIDATION_CONTROLS+V45_MATCHED_RESERVE
V45_WATCHDOG=5400
V45_INITIAL_LR=V44_INITIAL_LR
V45_CRITIC_LR=V44_CRITIC_LR
V45_GAMMA=V44_GAMMA
V45_GAE_LAMBDA=V44_GAE_LAMBDA
V45_VALUE_COEF=V44_VALUE_COEF
V45_ENTROPY_COST=V44_ENTROPY_COST
V45_REWARD_SCALING=V44_REWARD_SCALING
# Feed-forward curriculum. One noise-floor pair is lost even by R38 vs R38 on
# identical seeds, and V4.3 micro-residuals retained 12..15, hence 12 not 16.
# Lost tracking holds beta so the legs keep learning there; only falls retreat.
V45_BETA_STEP=.10
V45_BETA_MAX=1.
V45_ADVANCE_RETAINED=12
V45_ADVANCE_SURVIVED=15
V45_RETREAT_SURVIVED=14
V45_BEST_MIN_BETA=.50
# Arm trim authority follows beta, so PPO cannot move the arms ahead of the gate.
V45_ARM_TRIM_FLOOR=.10
# Full population is reduced in process; first/last 512 lanes (both clock
# phases) are archived for independent replay.
V45_LANES=8192
V45_ARCHIVE_HALF=512
V45_ARCHIVE_LANES=2*V45_ARCHIVE_HALF
V45_HOLD_RAMP=V44_HOLD_RAMP
V45_TRACK_SIGMA=(.15,.15,.25)
V45_POS_SIGMAS_M=V44_POS_SIGMAS_M
V45_TILT_SIGMAS_DEG=V44_TILT_SIGMAS_DEG
V45_REL_SIGMA_M=V44_REL_SIGMA_M
V45_HEIGHT_SIGMA_M=V44_HEIGHT_SIGMA_M
V45_DRIFT_CAP=V44_DRIFT_CAP
V45_WEIGHTS=dict(bilateral=1.35,pose_align=.80,hold=.70,stability=.15,
                 tracking_drift=-.30,lower_residual=-.08,arm_residual=-.005,
                 target_rate=-.02,torque_reserve=-.05,target_excess=-.50)
V45_SCALARS=V44_SCALARS
V45_GROUPS=V44_GROUPS
v45_cmd_ik_proximity=v44_cmd_ik_proximity
v45_arm_ref_action=v44_arm_ref_action
v45_valid_lr=v44_valid_lr
v45_after_update=v44_after_update
v45_decision=v44_decision
need(tuple(V45_WEIGHTS)==tuple(V44_WEIGHTS) and V45_MINIBATCHES==V44_MINIBATCHES
     and sum(w for w in V45_WEIGHTS.values() if w>0)<=3.000001,"V45_CONSTANTS")


def retained_v44(slot=None):
    """Authenticate consumed 1263-file V4.4-COORD PPO slot before V4.5 plan/run."""
    slot=V44_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V45_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==1263 and all(f.is_file() and not f.is_symlink() for f in files),"V45_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==V44_RUN_MANIFEST
         and manifest["plan.json"]["sha256"]==V44_RUN_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==V44_RUN_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==V44_RUN_TRAINING_SHA,"V45_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    t=json.loads((slot/"terminal.json").read_bytes())
    tr_rep=json.loads((slot/"training.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    ledger,_=v44_ledger_replay(slot)
    cps=v44_checkpoints(slot)
    rev=v44_review_summary(slot)
    need(plan["source"]==dict(head=V44_RUN_HEAD,tree=V44_RUN_TREE)
         and plan["schema"]==V44_SCHEMA
         and terrain.canonical(plan["training"])==terrain.canonical(v44_run_contract())
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==V44_RUN_PLAN_SHA
         and t["status"]=="COMPLETE_TRAINING" and t["worker_rc"]==0 and t["error"] is None
         and not t["scientific_acceptance"] and t["parent_selected"] is None
         and not t["matched_eval_authorized"]
         and all(t[k]==v_ for k,v_ in ledger.items())
         and ledger["complete"] and ledger["accounting_verified"]
         and ledger["charged_controls"]==V44_PHYSICAL
         and ledger["training_transitions"]==V44_TRANSITIONS
         and ledger["optimizer_attempts"]==ledger["optimizer_updates"]==V44_ATTEMPTS
         and ledger["skipped_optimizer_slots"]==ledger["soft_stops"]==0
         and ledger["hard_gradient_stop"] is None
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and tr_rep["ledger"]==ledger and tr_rep["checkpoints"]==cps and tr_rep["pilot_review"]==rev
         and [c["label"] for c in cps]==["V44_10","V44_12"]
         and cps[0]["policy"]["sha256"]==V44_RUN_BEST_SHA
         and cps[1]["policy"]["sha256"]==V44_RUN_FINAL_SHA
         and rev["roles"]=={"BEST":"V44_10","FINAL":"V44_12"}
         and rev["disposition"]=="HOLD_C1"
         and rev["tracking"]=={"R38":16,"V44_10":7,"V44_12":8}
         and not rev["scientific_acceptance"] and not rev["continuation_authorized"],"V45_PRIOR_V44_LEDGER")
    return dict(manifest_sha256=V44_RUN_MANIFEST,plan_sha256=V44_RUN_PLAN_SHA,
                terminal=manifest["terminal.json"],training=manifest["training.json"],
                ledger=ledger,roles=rev["roles"],policy_pins=dict(R38=a.R38_POLICY_SHA256,
                V44_10=V44_RUN_BEST_SHA,V44_12=V44_RUN_FINAL_SHA),
                disposition=rev["disposition"]),raw


def v45_action(xp,base_action,residual,lo,hi,beta):
    """Lower/waist authority 0.15 rad + arm trim 0.625*max(beta,0.1) rad around the blended base.
    Zero residual equals base_action; existing base target excess can never increase.
    """
    need(base_action.shape==residual.shape and base_action.shape[-1]==29
         and lo.shape==hi.shape==(29,),"V45_ACTION_SHAPE")
    cap=xp.asarray(V45_CAP_RAD,dtype=base_action.dtype)/.5
    scale=xp.maximum(xp.asarray(beta,dtype=base_action.dtype),xp.asarray(V45_ARM_TRIM_FLOOR,dtype=base_action.dtype))
    offset=cap*xp.clip(residual,-1.,1.)
    offset=xp.concatenate((offset[...,:15],scale*offset[...,15:]),axis=-1)
    return xp.clip(base_action+offset,xp.minimum(lo,base_action),xp.maximum(hi,base_action))


def v45_feedforward(xp,raw,arm_ref_action,beta):
    """Blend only the 14 frozen-R38 arm commands toward the pinned IK reference.
    beta=0 is bit-exact R38; legs and waist are never touched here.
    """
    need(raw.shape[-1]==29 and arm_ref_action.shape==(14,),"V45_FF_SHAPE")
    arm=raw[...,15:]
    return xp.concatenate((raw[...,:15],arm+beta*(arm_ref_action-arm)),axis=-1)


def v45_next_beta(beta,rows):
    """Pure, replayable curriculum rule on the 16 deterministic validation rows."""
    need(0<=beta<=V45_BETA_MAX and len(rows)==16,"V45_BETA_DOMAIN")
    survived=sum(bool(r["survived"]) for r in rows)
    retained=sum(bool(r["tracking_pass"]) for r in rows)
    if survived>=V45_ADVANCE_SURVIVED and retained>=V45_ADVANCE_RETAINED:step=V45_BETA_STEP
    elif survived<V45_RETREAT_SURVIVED:step=-V45_BETA_STEP
    else:step=0.
    return round(min(V45_BETA_MAX,max(0.,beta+step)),6)


def v45_init(jax,xp,key):
    p=v43_init(jax,xp,key)
    return dict(p,policy=dict(p["policy"],log_std=xp.asarray(np.log(V45_STD_INIT),xp.float32),
                              ff_beta=xp.zeros((1,),xp.float32)))


def v45_with_beta(xp,params,beta):
    # Not trainable: absent from the objective, so its Adam delta is exactly 0.
    return dict(params,policy=dict(params["policy"],ff_beta=xp.full((1,),beta,xp.float32)))


def v45_stagger(jax,xp,fresh,warm):
    """Lanes 0..4095 start at clock 0, 4096..8191 continue the preflight physics
    at clock 32, so each PPO batch covers both halves of the 64-control episode.
    Only simulator state is reused: no preflight sample enters Adam.
    """
    h=V45_LANES//2
    def mix(x,y):
        need(x.shape==y.shape and x.dtype==y.dtype,"V45_STAGGER_TREE")
        return xp.concatenate((x[:h],y[h:]),axis=0) if x.shape[:1]==(V45_LANES,) else x
    return jax.tree_util.tree_map(mix,fresh,warm)


def v45_reward(xp,error,tilt,tracking2,orientation,posture_lr,cmd_ik_lr,rel_error,height_diff,
               torso_vz,torso_wxy2,foot_dvz_lr,base_action,action,previous_action,
               force,caps,lo,hi,streak,preclock,valid,terminal):
    """Symmetric bimanual C1 acquisition + zero-lag IK command guidance + retention drift guard.
    Replaces V2 delta on top of original LM2 native reward. Positive sum <= 0.06/control.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==posture_lr.shape==cmd_ik_lr.shape==foot_dvz_lr.shape==shape+(2,)
         and tracking2.shape==shape+(3,)
         and all(x.shape==shape+(29,) for x in (base_action,action,previous_action,force))
         and caps.shape==lo.shape==hi.shape==(29,)
         and all(x.shape==shape for x in (orientation,rel_error,height_diff,torso_vz,torso_wxy2,
                                          streak,preclock,valid,terminal)),"V45_REWARD_SHAPE")
    p=.5/(1.+(error/V45_POS_SIGMAS_M[0])**2)+.5/(1.+(error/V45_POS_SIGMAS_M[1])**2)
    t=(.5/(1.+(tilt/math.radians(V45_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1.+(tilt/math.radians(V45_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*t+.5*p*t
    sig2=xp.asarray(V45_TRACK_SIGMA,dtype=error.dtype)**2
    scaled_tr=tracking2/sig2
    track=xp.exp(-xp.mean(scaled_tr,axis=-1))
    gate=xp.all((error<=.15)&(tilt<=math.radians(30.)),axis=-1)
    next_streak=xp.where(valid & ~terminal & gate,xp.where(preclock==0,0,streak)+1,0)
    bi=lambda x:.65*xp.mean(x,axis=-1)+.35*xp.min(x,axis=-1)
    arm_guide=.5*xp.clip(bi(posture_lr),0.,1.)+.5*xp.clip(bi(cmd_ik_lr),0.,1.)
    geom=.5/(1.+(rel_error/V45_REL_SIGMA_M)**2)+.5/(1.+(height_diff/V45_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*xp.clip(orientation,0.,1.)+.40*arm_guide+.25*geom)*track
    torso_stab=xp.exp(-2.*torso_vz**2-.5*torso_wxy2)
    foot_stab=xp.exp(-5.*xp.mean(foot_dvz_lr**2,axis=-1))
    stability=(.5*torso_stab+.5*foot_stab)*track
    rate=xp.where((preclock==0)[...,None],0.,.5*(action-previous_action))
    residual=.5*(action-base_action)
    excess=xp.maximum(xp.maximum(lo-action,action-hi),0.)
    normalized_force=xp.abs(force)/caps
    drift=xp.minimum(scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2],V45_DRIFT_CAP)
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=xp.clip(next_streak/V45_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=xp.mean(residual[...,:15]**2,axis=-1),
             arm_residual=xp.mean(residual[...,15:]**2,axis=-1),
             target_rate=xp.sum(rate**2,axis=-1),
             torque_reserve=xp.mean(xp.maximum(normalized_force-.8,0.)**2,axis=-1),
             target_excess=xp.sum(excess**2,axis=-1))
    parts={k:xp.where(valid & (~terminal if w>0 else True),a.DT*w*raw[k],0.)
           for k,w in V45_WEIGHTS.items()}
    return parts,next_streak


def v45_run_contract():
    return dict(schema=V45_SCHEMA,
                parent=dict(policy_sha256=a.R38_POLICY_SHA256,
                    fullstate_sha256=a.R38_FULLSTATE_SHA256,
                    normalizer_count=a.R38_NORMALIZER_COUNT,
                    prior_coord_not_resumed=True),
                consumed_v44_coord=dict(head=V44_RUN_HEAD,tree=V44_RUN_TREE,
                    manifest_sha256=V44_RUN_MANIFEST,plan_sha256=V44_RUN_PLAN_SHA,
                    terminal_sha256=V44_RUN_TERMINAL_SHA,training_sha256=V44_RUN_TRAINING_SHA,
                    disposition="HOLD_C1"),
                base="freeze_actor_and_normalizer_on_unmodified_physical_prestate",
                base_observation_arm_nominalization=dict(enabled_for_candidate_only=False,
                    rejected_by_v44_evidence=True),
                arm_feedforward=dict(kind="scalar_blend_raw_R38_arm_command_to_pinned_IK",
                    beta_initial=0.,beta_step=V45_BETA_STEP,beta_max=V45_BETA_MAX,
                    advance=dict(min_survived=V45_ADVANCE_SURVIVED,min_retained=V45_ADVANCE_RETAINED),
                    retreat=dict(below_survived=V45_RETREAT_SURVIVED),
                    decided_only_by="deterministic_validation_rows",trainable=False,
                    stored_in_policy_bytes=True,arm_trim_scale="max(beta,floor)",arm_trim_floor=V45_ARM_TRIM_FLOOR,best_checkpoint_min_beta=V45_BEST_MIN_BETA),
                clock_stagger=dict(fresh_reset_lanes=[0,V45_LANES//2],
                    preflight_physics_lanes=[V45_LANES//2,V45_LANES],
                    preflight_samples_enter_adam=False),
                trace_archive=dict(population_lanes=V45_LANES,archived_lanes=V45_ARCHIVE_LANES,
                    selection="first_and_last_512",preflight_full=True,
                    population_reduced_in_process=True,population_array_digests=True),
                residual_actor="separate_29_dim_trainable_distribution_zero_mean_init",
                latent_distribution=dict(kind="diagonal_normal_then_tanh",
                    initial_std=list(V45_STD_INIT),
                    log_std_bounds=[math.log(V45_STD_MIN),math.log(V45_STD_MAX)],
                    mean_head_init="zero",sample_storage="pre_tanh_z",deterministic_zero_only=True),
                ppo_likelihood="sampled_latent_residual_pre_mapping_not_effective_action",
                action_history="effective_action",
                residual_caps_rad=list(V45_CAP_RAD),
                action_scale_rad=.5,
                limit_rule="no_new_or_increased_base_target_excess",
                reward=dict(weights=V45_WEIGHTS,positive_cap_per_control=.06,
                    position_sigmas_m=list(V45_POS_SIGMAS_M),
                    tilt_sigmas_deg=list(V45_TILT_SIGMAS_DEG),
                    rel_sigma_m=V45_REL_SIGMA_M,height_sigma_m=V45_HEIGHT_SIGMA_M,
                    cmd_ik_sigma_rad=V44_CMD_IK_SIGMA_RAD,
                    tracking_sigma=list(V45_TRACK_SIGMA),
                    tracking_drift_cap=V45_DRIFT_CAP,
                    bimanual_symmetry_mix=dict(mean=.65,min=.35),
                    base="original_LM2_native_reward_without_V2_delta",
                    hold_ramp_controls=int(V45_HOLD_RAMP),hold_min_dwell_controls=1,
                    quality_mix=dict(position=.25,tilt=.25,joint=.5),
                    pose_align_mix=dict(orientation_so3=.35,arm_posture_and_cmd_ik=.40,bimanual_geometry=.25),
                    stability_mix=dict(torso_vel=.50,foot_impact=.50),
                    terminal_positive_zero=True,fixed_ik_aux=False,ik_feedforward_in_base=True,lower_teacher_aux=False),
                stage=v.stage("C1"),
                strict_evaluation=contract("d1")["stage"],
                prospective_preflight=dict(controls_cap=COORD_PREFLIGHT,gradient_controls=262144,
                    lifecycle_controls=256,optimizer_updates=0,authorized=True),
                prospective_pilot=dict(authorized=True,rollouts=V45_ROLLOUTS,
                    passes_per_rollout=V45_PASSES,minibatches=V45_MINIBATCHES,
                    training_transitions=V45_TRANSITIONS,
                    optimizer_attempt_cap=V45_ATTEMPTS,
                    validation_controls_cap=V45_VALIDATION_CONTROLS,
                    matched_controls_cap=V45_MATCHED_RESERVE,
                    total_controls_cap=V45_TRANSITIONS+V45_VALIDATION_CONTROLS+V45_MATCHED_RESERVE,
                    validation_seeds=list(COORD_VAL_SEEDS),matched_seeds=list(COORD_TEST_SEEDS),
                    horizon=64,validation_every_rollouts=V45_VALIDATE_EVERY,checkpoint_roles=["BEST","FINAL"],
                    matched_unique_policies=True,
                    lr_initial=V45_INITIAL_LR,lr_min=V44_MIN_LR,lr_max=V44_MAX_LR,
                    critic_lr_floor=V45_CRITIC_LR,
                    kl_low=V44_LOW_KL,kl_reduce=V44_REDUCE_KL,
                    kl_reduce_factor=V44_REDUCE_FACTOR,kl_soft_factor=V44_SOFT_FACTOR,
                    kl_pass_growth=V44_PASS_GROWTH,
                    kl_soft=cp_kl.SOFT_KL,kl_hard=cp_kl.HARD_KL),
                architecture=dict(actor=list(V45_ACTOR_WIDTHS),critic=list(V45_CRITIC_WIDTHS),
                    hidden="tanh",zero_output_heads=True,normalizer="frozen_R38_no_updates",
                    value_loss_coefficient=V45_VALUE_COEF,policy_clip=.2,
                    gamma=V45_GAMMA,gae_lambda=V45_GAE_LAMBDA,
                    reward_scaling=V45_REWARD_SCALING,entropy_cost=V45_ENTROPY_COST,
                    max_grad_norm=1.),
                evaluation_charge="reserve_3072_once_unique_policies_actual_controls_reported",
                seeds=dict(preflight_and_init=26021421,pilot=a.TRAIN_SEED),
                evaluation_profile="physical_C1_deterministic_V2_reward_telemetry_only",
                training_conditional_on="verified_native_preflight",
                native_controls_authorized=V45_PHYSICAL,
                optimizer_updates_authorized=V45_ATTEMPTS,
                runtime_authorized=True,training_authorized=True,
                matched_eval_authorized=True,continuation_authorized=False,
                training_transitions=0,
                watchdog_seconds=V45_WATCHDOG,gpu_cap_mib=rt.GPU_CAP,
                output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_scheduling="owner_manual_no_process_probe")


def v45_admission(host_path,head):
    current=source_check(head,"coord_v45")
    proof,oldraw=retained_v44()
    oldsource=dict(head=V44_RUN_HEAD,tree=V44_RUN_TREE)
    prior_plan,raw,files,env=v.clone(v44_admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==V44_RUN_HEAD and p=="coord_v44" else None))(
                    host_path,V44_RUN_HEAD)
    need(terrain.canonical(prior_plan)==oldraw
         and terrain.sha(oldraw)==V44_RUN_PLAN_SHA,"V45_PRIOR_V44_PLAN_PIN")
    plan=dict(prior_plan,source=current,schema=V45_SCHEMA,
              prior_v44_coord=proof,prior_v44_plan_sha256=V44_RUN_PLAN_SHA,
              training=v45_run_contract(),runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=True,continuation_authorized=False,
              scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def v45_schedule():
    def row(kind,r,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=int(kind=="sgd"),
                    pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144)]
    for r in range(1,V45_ROLLOUTS+1):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(V45_PASSES) for m in range(V45_MINIBATCHES))
        if r%V45_VALIDATE_EVERY==0:rows.append(row("validation",r,2048))
    rows.append(row("matched",V45_ROLLOUTS,3072))
    return [dict(index=i,**row) for i,row in enumerate(rows)]


_v45_ns=dict(vars(cp_kl),INITIAL_LR=V45_INITIAL_LR,MIN_LR=V44_MIN_LR,
             valid_lr=v45_valid_lr,after_update=v45_after_update,
             schedule=v45_schedule,decision=v45_decision,
             PHYSICAL=V45_PHYSICAL,ATTEMPTS=V45_ATTEMPTS,
             obj=SimpleNamespace(ROLLOUTS=V45_ROLLOUTS))
_v45_ns["stop_record"]=v.clone(cp_kl.stop_record,_v45_ns)
class V45Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,v45_schedule())
        need(not cp_kl.hard_path(slot).exists(),"V45_LEDGER_EXISTS")
    soft_stop=v.clone(cp_kl.Ledger.soft_stop,_v45_ns)
    hard_stop=v.clone(cp_kl.Ledger.hard_stop,_v45_ns)


def v45_kernels(api,native,env,wrap_ns,nets,base_parts,lo,hi,arm_ref_action):
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    norm,base_actor,_=base_parts
    default=xp.asarray(native._default_pose)
    caps=xp.max(xp.abs(native._lm2_caps),axis=-1)
    arm_ref=xp.asarray(arm_ref_action,xp.float32)
    dist=nets.parametric_action_distribution
    def base(obs):
        return jax.lax.stop_gradient(dist.mode(nets.policy_network.apply(norm,base_actor,obs)))
    l,h=xp.asarray(lo),xp.asarray(hi)
    cap=xp.asarray(V45_CAP_RAD,xp.float32)
    boundary=v.clone(cp_ppo.boundary_audit,dict(vars(cp_ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=wrap_ns["TERMINAL_FIELDS"])))
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    def collector(n,t,lifecycle=False):
        @jax.jit
        def collect(params,state,streak,key):
            def tick(carry,_):
                s,old_streak,k=carry;k,sub=jax.random.split(k)
                prev_done=s.done!=0
                clock=xp.where(prev_done,0,s.info["steps"]).astype(xp.float32)
                old_streak=xp.where(prev_done,0,old_streak)
                prev=s.info["last_act"];old_foot=s.data.sensordata[:,native._foot_linvel_sensor_adr][:,:,2]
                raw=base(s.obs);ba=v45_feedforward(xp,raw,arm_ref,params["policy"]["ff_beta"]);mu,ls=v43_actor(xp,params["policy"],s.obs,norm)
                z=mu if lifecycle else mu+xp.exp(ls)*jax.random.normal(sub,mu.shape,mu.dtype)
                lp=residual_log_prob(xp,z,mu,ls)
                act=v45_action(xp,ba,xp.tanh(z),l,h,params["policy"]["ff_beta"])
                post=env.step(s,act);i=post.info
                err=xp.stack([i["lm2_left_error"],i["lm2_right_error"]],-1)
                tilt=xp.stack([i["lm2_left_tilt"],i["lm2_right_tilt"]],-1)
                tr=xp.stack([post.metrics["terrain_tracking_"+k_+"2"] for k_ in ("x","y","yaw")],-1)
                posture=xp.stack([i["lm2_v2_left_posture"],i["lm2_v2_right_posture"]],-1)
                cmd_ik=v45_cmd_ik_proximity(xp,act,arm_ref)
                foot_dvz=i["coord_foot_z"]-old_foot
                valid=(i["lm2_valid"]==1)&(i["terrain_valid"]==1)
                term=i["lm2_terminal"]==1
                force=i["coord_force"]
                parts,st=v45_reward(xp,err,tilt,tr,i["lm2_orientation"],posture,cmd_ik,
                                    i["v43_rel_error"],i["v43_height_diff"],
                                    i["coord_torso_vz"],i["coord_torso_wxy2"],foot_dvz,
                                    ba,act,prev,force,caps,l,h,old_streak,clock,valid,term)
                reward=i["lm2_native_reward"]+sum(parts.values())
                excess=lambda u:xp.maximum(xp.maximum(l-u,u-h),0.)
                rate=xp.where((clock==0)[:,None],0.,.5*(act-prev))
                res_rad=.5*(act-ba)
                m={k_:(1-post.done if k_=="discount" else i[k_]) for k_ in pre.MASKS}
                m.update(clock=clock,previous_streak=old_streak,streak=st,
                    error_l=err[:,0],error_r=err[:,1],tilt_l=tilt[:,0],tilt_r=tilt[:,1],
                    tracking_x2=tr[:,0],tracking_y2=tr[:,1],tracking_yaw2=tr[:,2],
                    orientation=i["lm2_orientation"],posture_l=posture[:,0],posture_r=posture[:,1],
                    cmd_ik_l=cmd_ik[:,0],cmd_ik_r=cmd_ik[:,1],
                    rel_error=i["v43_rel_error"],height_diff=i["v43_height_diff"],
                    native_reward=i["lm2_native_reward"],reward=reward,
                    torso_vz=i["coord_torso_vz"],torso_wxy2=i["coord_torso_wxy2"],
                    foot_dvz_l=foot_dvz[:,0],foot_dvz_r=foot_dvz[:,1],
                    joint_excess=post.metrics["terrain_joint_excess"],ctrl_excess=post.metrics["terrain_ctrl_excess"],
                    map_excess_increase=xp.max(xp.maximum(excess(act)-excess(ba),0.),-1),
                    target_error=xp.max(xp.abs(i["coord_target"]-(default+.5*act)),-1),
                    history_error=xp.maximum(xp.max(xp.abs(i["coord_current"]-act),-1),
                                            xp.max(xp.abs(i["coord_previous"]-prev),-1)),
                    base_identity_error=xp.max(xp.abs(v45_action(xp,ba,xp.zeros_like(ba),l,h,params["policy"]["ff_beta"])-ba),-1),
                    residual_cap_excess=xp.max(xp.maximum(xp.abs(res_rad)-cap,0.),-1),
                    lower_residual_mse=xp.mean(res_rad[:,:15]**2,-1),
                    arm_residual_mse=xp.mean(res_rad[:,15:]**2,-1),
                    rate_sum=xp.sum(rate**2,-1),
                    reserve_mse=xp.mean(xp.maximum(xp.abs(force)/caps-.8,0.)**2,-1),
                    target_excess_sum=xp.sum(excess(act)**2,-1),log_prob=lp,
                    valid_boundary=boundary(jax,xp,s,post) if lifecycle else xp.ones_like(reward),
                    base_action_max=xp.max(xp.abs(ba),-1),residual_action_max=xp.max(xp.abs(act),-1))
                m.update({"part_"+k_:x for k_,x in parts.items()})
                m={k_:xp.asarray(x,xp.float32) for k_,x in m.items()}
                row=dict(obs=s.obs,next_obs=post.obs,z=z,old_lp=lp,m=m,
                         sample=dict(raw=raw[:16],base=ba[:16],effective=act[:16],previous=prev[:16],force=force[:16],
                                     mu=mu[:16],log_std=ls[:16],z=z[:16]))
                return (post,st,k),row
            (state,streak,_),trace=jax.lax.scan(tick,(state,streak,key),None,length=t)
            return state,streak,jax.tree_util.tree_map(lambda x:xp.swapaxes(x,0,1),trace)
        return collect
    @jax.jit
    def lp_check(params,data):
        mu,ls=v43_actor(xp,params["policy"],data["obs"],norm)
        lp=residual_log_prob(xp,data["z"],mu,ls)
        return xp.max(xp.abs(lp-data["old_lp"])),b.finite_tree(jax,xp,(data,lp))
    def objective(params,batch):
        baseline=coord_critic(xp,params["value"],batch["obs"],norm)
        bootstrap=coord_critic(xp,params["value"],{k_:x[:,-1] for k_,x in batch["next_obs"].items()},norm)
        tr=batch["truncation"];term=(1-batch["discount"])*(1-tr)
        vs,adv=api["losses"].compute_gae(truncation=tr.T,termination=term.T,
            rewards=(V45_REWARD_SCALING*batch["reward"]).T,values=baseline.T,
            bootstrap_value=bootstrap,lambda_=V45_GAE_LAMBDA,discount=V45_GAMMA)
        vs=jax.lax.stop_gradient(vs.T);adv=jax.lax.stop_gradient(adv.T)
        adv=(adv-xp.mean(adv))/(xp.std(adv)+1e-8)
        mu,ls=v43_actor(xp,params["policy"],batch["obs"],norm)
        lp=residual_log_prob(xp,batch["z"],mu,ls)
        logratio=lp-batch["old_lp"];ratio=xp.exp(logratio)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,.8,1.2)*adv))
        vl=V45_VALUE_COEF*xp.mean((baseline-vs)**2)
        ent=xp.mean(v43_entropy(xp,ls))
        el=-V45_ENTROPY_COST*ent
        total=pl+vl+el
        return total,dict(loss=total,policy_loss=pl,value_loss=vl,
            entropy=ent,entropy_loss=el,
            diagnostic_approx_kl=xp.mean(xp.expm1(logratio)-logratio),
            diagnostic_clip_fraction=xp.mean(xp.abs(ratio-1.)>.2),
            log_std_min=xp.min(ls),log_std_max=xp.max(ls))
    @jax.jit
    def gradient(params,batch):
        (loss,m),grads=jax.value_and_grad(objective,has_aux=True)(params,batch)
        gn=ox.global_norm(grads)
        head=grads["policy"]["layers"]["2"]
        channels=xp.sqrt(xp.sum(head["w"]**2,axis=0)+head["b"]**2)
        return grads,m,gn,b.finite_tree(jax,xp,(loss,m,grads,gn)),channels
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        val_lr=xp.maximum(lr,xp.asarray(V45_CRITIC_LR,xp.float32))
        scaled=dict(policy=jax.tree_util.tree_map(lambda x:-lr*x,delta["policy"]),
                    value=jax.tree_util.tree_map(lambda x:-val_lr*x,delta["value"]))
        p=ox.apply_updates(params,scaled)
        p=dict(p,policy=dict(p["policy"],log_std=xp.clip(p["policy"]["log_std"],
               math.log(V45_STD_MIN),math.log(V45_STD_MAX))))
        return p,nxt,cp_ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(scaled,p,nxt))
    return dict(base=base,reset=jax.jit(env.reset),collect=collector(8192,32),
                lifecycle=collector(4,64,True),tx=tx,gradient=gradient,update=update,lp_check=lp_check)


def v45_reduce(m,n,t):
    need(set(m)==set(V45_SCALARS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"V45_TRACE_SCHEMA")
    summary=cp_ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    clock=m["clock"];st=m["streak"];prior_=m["previous_streak"]
    term=m["lm2_terminal"]==1;valid=m["lm2_valid"]==1
    err=np.stack([m["error_l"],m["error_r"]],-1);tilt=np.stack([m["tilt_l"],m["tilt_r"]],-1)
    tracking=np.stack([m["tracking_x2"],m["tracking_y2"],m["tracking_yaw2"]],-1)
    posture=np.stack([m["posture_l"],m["posture_r"]],-1)
    cmd_ik=np.stack([m["cmd_ik_l"],m["cmd_ik_r"]],-1)
    foot_dvz=np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1)
    p=.5/(1+(err/V45_POS_SIGMAS_M[0])**2)+.5/(1+(err/V45_POS_SIGMAS_M[1])**2)
    q=(.5/(1+(tilt/math.radians(V45_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1+(tilt/math.radians(V45_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*q+.5*p*q
    sig2=np.asarray(V45_TRACK_SIGMA,np.float32)**2
    scaled_tr=tracking/sig2
    track=np.exp(-np.mean(scaled_tr,axis=-1))
    gate=np.all((err<=.15)&(tilt<=math.radians(30.)),axis=-1)
    want=np.where(valid&~term&gate,np.where(clock==0,0,prior_)+1,0)
    bi=lambda x:.65*np.mean(x,-1)+.35*np.min(x,-1)
    arm_guide=.5*np.clip(bi(posture),0.,1.)+.5*np.clip(bi(cmd_ik),0.,1.)
    geom=.5/(1+(m["rel_error"]/V45_REL_SIGMA_M)**2)+.5/(1+(m["height_diff"]/V45_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*np.clip(m["orientation"],0.,1.)+.40*arm_guide+.25*geom)*track
    stability=(.5*np.exp(-2.*m["torso_vz"]**2-.5*m["torso_wxy2"])
               +.5*np.exp(-5.*np.mean(foot_dvz**2,-1)))*track
    drift=np.minimum(scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2],V45_DRIFT_CAP)
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=np.clip(want/V45_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=m["lower_residual_mse"],
             arm_residual=m["arm_residual_mse"],
             target_rate=m["rate_sum"],
             torque_reserve=m["reserve_mse"],
             target_excess=m["target_excess_sum"])
    ok=summary["all_valid"] and np.all(m["lm2_command_id"]==0) and np.all(m["valid_boundary"]==1)
    ok &= bool(np.all((clock>=0)&(clock<64)&(clock==np.floor(clock))) and np.all((prior_>=0)&(prior_<=clock))
        and np.all(st==want) and np.all((clock!=0)|(prior_==0)) and np.all((clock!=0)|(m["rate_sum"]==0))
        and np.all(err>=0) and np.all((tilt>=0)&(tilt<=math.pi+1e-6)) and np.all(tracking>=0)
        and np.all((m["orientation"]>=0)&(m["orientation"]<=1.000001))
        and np.all((posture>=0)&(posture<=1.000001))
        and np.all((cmd_ik>=0)&(cmd_ik<=1.000001))
        and np.all(m["rel_error"]>=0) and np.all(m["height_diff"]>=0))
    if t>1:
        done=m["discount"][:,:-1]==0
        ok &= bool(np.all(clock[:,1:]==np.where(done,0,clock[:,:-1]+1))
                   and np.all(prior_[:,1:]==np.where(done,0,st[:,:-1])))
    expected={k:np.where(valid&(~term if w>0 else True),a.DT*w*raw[k],0.) for k,w in V45_WEIGHTS.items()}
    ok &= all(np.all(raw[k]>=0) and np.allclose(m["part_"+k],x,rtol=0,atol=2e-6) for k,x in expected.items())
    pos=sum(m["part_"+k] for k,w in V45_WEIGHTS.items() if w>0)
    ok &= bool(np.all(pos<=.060001) and np.allclose(m["reward"],m["native_reward"]+sum(m["part_"+k] for k in V45_WEIGHTS),rtol=0,atol=2e-6))
    ok &= all(np.all((m[k]>=0)&(m[k]<=2e-6)) for k in ("map_excess_increase","target_error","history_error",
                                                       "base_identity_error","residual_cap_excess"))
    ok &= bool(np.all(m["base_identity_error"]==0) and np.all(m["base_action_max"]<=1.000001)
               and np.all(m["residual_action_max"]<=1.000001) and np.all(m["torso_wxy2"]>=0))
    stats=dict(bilateral_gate_controls=int((gate&valid&~term).sum()),
               settled_gate_controls=int((gate&valid&~term&(clock>=32)).sum()),
               max_streak=int(st.max()),mean_reward=float(np.mean(m["reward"],dtype=np.float64)),
               mean_torso_vz2=float(np.mean(m["torso_vz"].astype(np.float64)**2)),
               mean_torso_wxy2=float(np.mean(m["torso_wxy2"],dtype=np.float64)),
               mean_foot_dvz2=[float(np.mean(m[k].astype(np.float64)**2)) for k in ("foot_dvz_l","foot_dvz_r")],
               max_target_excess=float(m["ctrl_excess"].max()),max_actual_joint_excess=float(m["joint_excess"].max()))
    return bool(ok),summary,stats


def v45_sample_ok(sample,m,lo,hi,caps,arm_ref_action,beta):
    n=min(16,m["clock"].shape[0]);t=m["clock"].shape[1]
    need(set(sample)=={"raw","base","effective","previous","force","mu","log_std","z"} and
         all(x.shape==(n,t,29) and x.dtype==np.float32 and np.isfinite(x).all() for x in sample.values()),"V45_SAMPLE")
    b0=sample["base"];act=sample["effective"];z=sample["z"]
    if not np.all((sample["log_std"]>=math.log(V45_STD_MIN)-1e-6)&(sample["log_std"]<=math.log(V45_STD_MAX)+1e-6)):
        return False
    ref=np.asarray(arm_ref_action,np.float32)
    if not np.allclose(v45_feedforward(np,sample["raw"],ref,np.float32(beta)),b0,atol=2e-6,rtol=0):return False
    if not np.allclose(v45_action(np,b0,np.tanh(z),lo,hi,np.float32(beta)),act,atol=2e-6,rtol=0):return False
    lp=residual_log_prob(np,z,sample["mu"],sample["log_std"])
    if not np.allclose(lp,m["log_prob"][:n],atol=2e-4,rtol=0):return False
    cmd_ik=v45_cmd_ik_proximity(np,act,np.asarray(arm_ref_action,np.float32))
    obs_cmd_ik=np.stack([m["cmd_ik_l"][:n],m["cmd_ik_r"][:n]],-1)
    if not np.allclose(cmd_ik,obs_cmd_ik,atol=2e-6,rtol=0):return False
    parts,st=v45_reward(np,np.stack([m["error_l"][:n],m["error_r"][:n]],-1),
        np.stack([m["tilt_l"][:n],m["tilt_r"][:n]],-1),
        np.stack([m["tracking_x2"][:n],m["tracking_y2"][:n],m["tracking_yaw2"][:n]],-1),
        m["orientation"][:n],np.stack([m["posture_l"][:n],m["posture_r"][:n]],-1),
        obs_cmd_ik,m["rel_error"][:n],m["height_diff"][:n],m["torso_vz"][:n],m["torso_wxy2"][:n],
        np.stack([m["foot_dvz_l"][:n],m["foot_dvz_r"][:n]],-1),
        b0,act,sample["previous"],sample["force"],caps,lo,hi,m["previous_streak"][:n],
        m["clock"][:n],m["lm2_valid"][:n]==1,m["lm2_terminal"][:n]==1)
    return bool(np.array_equal(st,m["streak"][:n]) and all(np.allclose(x,m["part_"+k][:n],atol=2e-6,rtol=0) for k,x in parts.items()))


def v45_archive_shape(kind):
    return {"lifecycle":(4,64),"preflight":(V45_LANES,32),"collect":(V45_ARCHIVE_LANES,32)}[kind]


def v45_collection_replay(slot,row,report):
    if row["kind"] in ("validation","matched"):return coord_eval_replay(slot,row,report)
    n,t=v45_archive_shape(row["kind"])
    m={}
    need(len(report["pins"])==len(V45_GROUPS),"V45_TRACE_GROUPS")
    for j,(keys,pin) in enumerate(zip(V45_GROUPS,report["pins"])):
        name=f"v45_{row['index']:04d}_{j:02d}.npz"
        need(pin["name"]==name,"V45_TRACE_NAME")
        x=load_npz(slot/name,pin);need(set(x)==set(keys),"V45_TRACE_KEYS");m.update(x)
    name=f"v45_sample_{row['index']:04d}.npz";pin=report["sample"]
    need(pin["name"]==name,"V45_SAMPLE_NAME")
    sample=load_npz(slot/name,pin)
    plan=json.loads((slot/"plan.json").read_bytes());lo,hi=coordinated_bounds(plan)
    caps=np.max(np.abs(read_constants(slot,plan)[1]),axis=-1)
    ok,summary,stats=v45_reduce(m,n,t)
    need(summary==report["summary"] and stats==report["physical"],"V45_TRACE_REPLAY")
    ok &= v45_sample_ok(sample,m,lo,hi,caps,v45_arm_ref_action(plan),report["ff_beta"])
    ok &= bool(report["finite"] is True and math.isfinite(report["lp_error"]) and report["lp_error"]<=2e-4)
    if row["kind"]=="collect":
        q=report["population"]
        ok &= bool(q["ok"] is True and q["lanes"]==V45_LANES and q["summary"]["all_valid"]
                   and q["summary"]["charged_controls"]==cp_ppo.CAP
                   and set(q["array_sha256"])==set(V45_SCALARS)
                   and q["archived_lanes"]==[[0,V45_ARCHIVE_HALF],[V45_LANES-V45_ARCHIVE_HALF,V45_LANES]])
    else:ok &= bool("population" not in report and report["ff_beta"]==0.)
    if row["kind"]=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["clock"]==63)) and
                   np.all(sample["z"]==0) and np.all(sample["base"]==sample["effective"]))
    if row["kind"]=="preflight":
        p=report["probe"];ch=np.asarray(p["channels"])
        ok &= bool(np.all(sample["mu"]==0) and np.allclose(sample["log_std"],np.log(np.asarray(V45_STD_INIT,np.float32)),atol=1e-6,rtol=0))
        ok &= bool(p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
                   and p["finite"] is True and len(p["gradient_lanes"])==1024 and len(set(p["gradient_lanes"]))==1024
                   and all(type(i)==int and 0<=i<8192 for i in p["gradient_lanes"])
                   and ch.shape==(29,) and np.isfinite(ch).all() and np.all(ch>1e-10)
                   and v45_decision(p["metrics"],p["grad_norm"],p["finite"],V45_INITIAL_LR)[0]=="UPDATE"
                   and p["metrics"]["diagnostic_approx_kl"]<=.005 and cp_v4.gae_ok(p["gae"]))
    else:need("probe" not in report,"V45_UNEXPECTED_PROBE")
    return bool(ok)


def v45_archive_collection(api,k,params,slot,idx,kind,data,beta,probe=None):
    n,t=(4,64) if kind=="lifecycle" else (8192,32)
    lp,finite=api["jax"].device_get(k["lp_check"](params,data))
    m={key:np.asarray(x,np.float32) for key,x in data["m"].items()}
    full_ok,summary,stats=v45_reduce(m,n,t);population=None
    if kind=="collect":
        population=dict(ok=full_ok,lanes=n,summary=summary,physical=stats,
            archived_lanes=[[0,V45_ARCHIVE_HALF],[n-V45_ARCHIVE_HALF,n]],
            array_sha256={key:terrain.sha(np.ascontiguousarray(x).tobytes()) for key,x in m.items()})
        m={key:np.concatenate((x[:V45_ARCHIVE_HALF],x[-V45_ARCHIVE_HALF:])) for key,x in m.items()}
        _,summary,stats=v45_reduce(m,V45_ARCHIVE_LANES,t)
    pins=[cp_archive.archive(slot,f"v45_{idx:04d}_{j:02d}.npz",**{key:m[key] for key in keys})
          for j,keys in enumerate(V45_GROUPS)]
    pin=cp_archive.archive(slot,f"v45_sample_{idx:04d}.npz",**{key:np.asarray(x,np.float32)
                                                           for key,x in data["sample"].items()})
    report=dict(pins=pins,sample=pin,summary=summary,physical=stats,finite=bool(finite),lp_error=float(lp),
                ff_beta=float(beta))
    if population is not None:report["population"]=population
    if probe is not None:report["probe"]=probe
    row=v45_schedule()[idx]
    return v45_collection_replay(slot,row,report),report


def v45_eval_api(api,plan,nets,base_parts,lo,hi):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,xp=api["jax"],api["jp"];norm,actor,_=base_parts
    arm_ref=xp.asarray(v45_arm_ref_action(plan),xp.float32)
    def inference(p,deterministic=True):
        need(deterministic,"V45_EVAL_DETERMINISTIC")
        learner,enabled=p
        def act(obs,key):
            ba_ref=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
            ba=v45_feedforward(xp,ba_ref,arm_ref,learner["ff_beta"])
            mu,_=v43_actor(xp,learner,obs,norm)
            corrected=v45_action(xp,ba,xp.tanh(mu),xp.asarray(lo),xp.asarray(hi),learner["ff_beta"])
            return xp.where(enabled,corrected,ba_ref),{}
        return act
    cache=[]
    for g,kind in enumerate(("pose","nominal")):
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
             and float(cfg.action_scale)==.5,"V45_EVAL_CONFIG")
        cfg.push_config.enable=False
        native=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=kind,fixed_command=(0.,0.,0.),
                       reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"V45_EVAL_INVENTORY")
        env=EpisodeWrapper(native,episode_length=a.HORIZON,action_repeat=1)
        job=coord_eval_jobs(next(row for row in v45_schedule() if row["kind"]=="validation"),["R38","CANDIDATE"])[g*2]
        default,caps,acaps,alim=map(xp.asarray,(native._default_pose,native._lm2_caps,native._lm2_act_caps,native._lm2_act_limited))
        def make(env,job,default,caps,acaps,alim):
            def run(p,s):
                return previous_eval.native_run(jax,xp,env,inference,p,s,job,default,caps,acaps,alim)
            return jax.jit(jax.vmap(env.reset)),jax.jit(run)
        cache.append(make(env,job,default,caps,acaps,alim))
    return cache


def v45_write_snapshot(api,slot,rollout,params,opt,adam,lr,key):
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(cp_ppo.adam_counter(api,opt)))==adam
         and 0<adam<=rollout*V45_UPDATES_PER_ROLLOUT,"V45_SNAPSHOT_ADAM")
    tag=f"V45_{rollout}";pol=coord_actor_bytes(api,params["policy"])
    state=dict(params=params,optimizer_state=opt,key=key,adam=adam,rollout=rollout,
               training_transitions=rollout*cp_ppo.CAP,normalizer_count=a.R38_NORMALIZER_COUNT,learning_rate=lr)
    full=ser.to_bytes(state)
    need(max(len(pol),len(full))<=rt.LOG_CAP,"V45_SNAPSHOT_CAP")
    pn=f"policy_{tag}.msgpack";fn=f"fullstate_{tag}.msgpack"
    p=dict(name=pn,**terrain.write(slot/pn,pol));f=dict(name=fn,**terrain.write(slot/fn,full))
    terrain.exact(jax,np,params["policy"],ser.from_bytes(params["policy"],terrain.read_pinned(slot/pn,p)),"V45_POLICY_TYPED")
    terrain.exact(jax,np,state,ser.from_bytes(state,terrain.read_pinned(slot/fn,f)),"V45_FULL_TYPED")
    return dict(label=tag,rollout=rollout,policy=p,fullstate=f,adam=adam,
                training_transitions=rollout*cp_ppo.CAP,
                normalizer_count=a.R38_NORMALIZER_COUNT,parent_policy_sha256=a.R38_POLICY_SHA256,
                learning_rate=lr,resume_authorized=False,
                ff_beta=round(float(np.asarray(jax.device_get(params["policy"]["ff_beta"]))[0]),6),format="R38_frozen_true_obs_ik_feedforward_v45_residual_actor")


def v45_snapshot_verify(slot,cp,ledger_adam,lr,beta):
    rr=cp["rollout"];need(1<=rr<=V45_ROLLOUTS and cp["label"]==f"V45_{rr}"
         and cp["policy"]["name"]==f"policy_V45_{rr}.msgpack"
         and cp["fullstate"]["name"]==f"fullstate_V45_{rr}.msgpack"
         and cp["training_transitions"]==rr*cp_ppo.CAP
         and cp["adam"]==ledger_adam and cp["learning_rate"]==lr and not cp["resume_authorized"]
         and cp["normalizer_count"]==a.R38_NORMALIZER_COUNT
         and cp["parent_policy_sha256"]==a.R38_POLICY_SHA256
         and cp["format"]=="R38_frozen_true_obs_ik_feedforward_v45_residual_actor"
         and cp["ff_beta"]==beta,"V45_SNAPSHOT_RECEIPT")
    pol,full=(rt._unpack(terrain.read_pinned(slot/cp[k]["name"],cp[k])) for k in ("policy","fullstate"))
    def layers(x,widths):
        need(set(x)=={"0","1","2"},"V45_SNAPSHOT_LAYERS")
        for i,(n,m) in enumerate(zip(widths,widths[1:])):
            z=x[str(i)];need(set(z)=={"w","b"},"V45_SNAPSHOT_LAYER")
            rt._f32(z["w"],(n,m),"V45_W");rt._f32(z["b"],(m,),"V45_B")
    need(set(pol)=={"layers","log_std","ff_beta"},"V45_SNAPSHOT_ACTOR")
    need(abs(float(rt._f32(pol["ff_beta"],(1,),"V45_BETA")[0])-beta)<=1e-6,"V45_SNAPSHOT_BETA")
    layers(pol["layers"],V45_ACTOR_WIDTHS);ls=rt._f32(pol["log_std"],(29,),"V45_STD")
    need(np.all((ls>=math.log(V45_STD_MIN)-1e-6)&(ls<=math.log(V45_STD_MAX)+1e-6)),"V45_SNAPSHOT_STD")
    need(set(full)=={"params","optimizer_state","key","adam","rollout","training_transitions",
                    "normalizer_count","learning_rate"} and int(full["adam"])==ledger_adam
         and full["rollout"]==rr and full["training_transitions"]==rr*cp_ppo.CAP
         and full["normalizer_count"]==a.R38_NORMALIZER_COUNT and full["learning_rate"]==lr,"V45_FULLSTATE")
    rt.tree_exact(pol,full["params"]["policy"],"V45_POLICY_FULL")
    layers(full["params"]["value"],V45_CRITIC_WIDTHS)
    need(set(full["params"])=={"policy","value"} and np.asarray(full["key"]).shape==(2,)
         and np.asarray(full["key"]).dtype==np.uint32,"V45_FULL_KEY")
    def adam_states(x):
        if not isinstance(x,dict):return []
        if set(x)=={"count","mu","nu"}:return [x]
        return [c for y in x.values() for c in adam_states(y)]
    states=adam_states(full["optimizer_state"])
    need(len(states)==1 and int(np.asarray(states[0]["count"]))==ledger_adam,"V45_FULL_ADAM")
    def moments(x,y):
        if isinstance(y,dict):
            need(isinstance(x,dict) and set(x)==set(y),"V45_MOMENT_TREE")
            for k in y:moments(x[k],y[k])
        else:rt._f32(x,np.asarray(y).shape,"V45_MOMENT")
    for moment in ("mu","nu"):moments(states[0][moment],full["params"])
    return cp


_v45_replay=v.clone(cp_kl.replay,_v45_ns)
def v45_curriculum_replay(detail):
    """Re-derive beta for every collection from prior validation rows only."""
    beta=0.;by={}
    for x in detail["collections"]:
        kind=x["row"]["kind"]
        if kind=="validation":beta=v45_next_beta(beta,x["report"]["review"]["rows"]["CANDIDATE"])
        elif kind!="matched":
            need(x["report"]["ff_beta"]==beta,"V45_BETA_REPLAY")
            by[x["row"]["rollout"]]=beta
    return by


def v45_ledger_replay(slot):
    ledger,detail=_v45_replay(slot,collection_replay=v45_collection_replay)
    if train.evpath(slot,2,"dispatch").exists():
        p=json.loads((slot/"preflight_pass.json").read_bytes())
        need(p==dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")),"V45_PREFLIGHT_RECEIPT")
    v45_curriculum_replay(detail)
    return ledger,detail


def v45_replay_ledger(slot):
    return v45_ledger_replay(slot)[0]


def v45_best_final(slot,detail):
    best=final=None;rank=None;betas=v45_curriculum_replay(detail)
    val=[x for x in detail["collections"] if x["row"]["kind"]=="validation"]
    for info in val:
        r=info["row"]["rollout"];report=info["report"]
        if betas[r]<V45_BEST_MIN_BETA and r!=V45_ROLLOUTS:
            need(not (slot/f"snapshot_{r:04d}.json").exists(),"V45_INELIGIBLE_SNAPSHOT");continue
        rows=report["review"]["rows"]["CANDIDATE"];newrank=cp_checkpoints.score(rows)
        improved=rank is None or newrank>rank
        path=slot/f"snapshot_{r:04d}.json"
        if improved or r==V45_ROLLOUTS:
            saved=json.loads(path.read_bytes());cp=saved["checkpoint"]
            sgd=[x["report"] for x in detail["sgd"] if x["row"]["rollout"]<=r]
            adam=len(sgd)
            soft=[x for x in detail["soft"] if x["row"]["rollout"]<=r]
            latest_sgd=max([x for x in detail["sgd"] if x["row"]["rollout"]<=r],key=lambda z:z["row"]["index"],default=None)
            latest_soft=max(soft,key=lambda z:z["row"]["index"],default=None)
            lr=(latest_soft["next_learning_rate"] if latest_soft and (not latest_sgd or
                  latest_soft["row"]["index"]>latest_sgd["row"]["index"]) else
                  latest_sgd["report"]["next_learning_rate"] if latest_sgd else V45_INITIAL_LR)
            need(saved["rank"]==list(newrank) and cp["policy"]["sha256"]==report["policy_pins"]["CANDIDATE"],
                 "V45_SNAPSHOT_RANK")
            v45_snapshot_verify(slot,cp,adam,lr,betas[r])
            if improved:rank,best=newrank,cp
            if r==V45_ROLLOUTS:final=cp
        else:need(not path.exists(),"V45_UNEXPECTED_SNAPSHOT")
    return best,final


def v45_checkpoints(slot):
    ledger,detail=v45_ledger_replay(slot);need(ledger["complete"],"V45_CHECKPOINT_LEDGER")
    best,final=v45_best_final(slot,detail);need(best is not None and final is not None,"V45_MISSING_SNAPSHOT")
    roles=json.loads((slot/"best_final.json").read_bytes())
    need(roles==coord_selected_roles(best,final),"V45_ROLE_REPLAY")
    prefix=dict(ledger,charged_controls=ledger["charged_controls"]-3072,
                dispatched_events=ledger["dispatched_events"]-1,completed_events=ledger["completed_events"]-1,complete=False)
    need(json.loads((slot/"core_complete.json").read_bytes())==dict(status="PPO_CORE_COMPLETE",
         ledger=prefix,checkpoints=[best,final],continuation_authorized=False),"V45_CORE_RECEIPT")
    return [best,final]


def v45_review_summary(slot):
    ledger,detail=v45_ledger_replay(slot);need(ledger["complete"],"V45_REVIEW_INCOMPLETE")
    matched=[x["report"] for x in detail["collections"] if x["row"]["kind"]=="matched"]
    need(len(matched)==1,"V45_MATCHED_COUNT")
    r=matched[0]
    return dict(ff_beta_by_rollout={str(i):x for i,x in v45_curriculum_replay(detail).items()},
                roles=r["roles"],tracking=r["review"]["tracking"],c1=r["review"]["c1"],physical=r["review"]["physical"],
                actual_matched_dispatch_controls=r["actual_dispatched_controls"],
                actual_matched_active_controls=r["review"]["actual_active_controls"],
                actual_matched_valid_controls=r["review"]["actual_valid_controls"],
                disposition="C1_PASS_REVIEW" if any(r["review"]["c1"][m]["review_ready"] for m in r["modes"] if m!="R38") else "HOLD_C1",
                scientific_acceptance=False,continuation_authorized=False)


def v45_fit(api,plan,slot,ledger):
    import inspect
    from brax.training import distribution
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==V45_SCHEMA and plan["training_authorized"]
         and plan["runtime_authorized"] and plan["matched_eval_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(v45_run_contract()),"V45_FIT_AUTH")
    jax,xp,ser=api["jax"],api["jp"],api["serialization"];host=jax.device_get
    cp_ppo.verify_stock(api["ppo_raw"])
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",api["networks"])):
        path=Path(inspect.getfile(mod)).resolve();pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},"V45_DEP_PIN")
    nets,base_parts=pre.typed_parent(api,plan);norm=base_parts[0]
    frozen=terrain.sha(ser.to_bytes(base_parts))
    native,env,ns=v43_environment(api,plan)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    need(terrain.sha(terrain.canonical(inv))==INV_SHA and int(native._config.episode_length)==1000,"V45_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    terrain.record(slot/"constants.json",dict(default=np.asarray(native._default_pose).tolist(),
                    caps=np.asarray(native._lm2_caps).tolist(),
                    acaps=np.asarray(native._lm2_act_caps).tolist(),
                    alim=np.asarray(native._lm2_act_limited).tolist()))
    lo,hi=coordinated_bounds(plan)
    need(plan["action_bounds"]==dict(lower=lo.tolist(),upper=hi.tolist()),"V45_BOUNDS_PIN")
    arm_ref=v45_arm_ref_action(plan)
    k=v45_kernels(api,native,env,ns,nets,base_parts,lo,hi,arm_ref)
    initkey=jax.random.PRNGKey(26021421);key,sub=jax.random.split(initkey)
    params=v45_init(jax,xp,sub);opt=k["tx"].init(params)
    need(int(host(cp_ppo.adam_counter(api,opt)))==0,"V45_FRESH_ADAM")
    terrain.record(slot/"typed_restore.json",dict(verified=True,base_policy_sha256=a.R38_POLICY_SHA256,
        base_fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
        parent_typed_digest=frozen,adam=0,optimizer_updates=0))
    def reset(n,key):
        s=k["reset"](jax.random.split(key,n))
        need(np.all(host(s.info["lm2_valid"])==1) and np.all(host(s.info["steps"])==0)
             and np.all(host(s.info["lm2_command_id"])==0) and np.all(host(s.info["last_act"])==0)
             and np.all(host(s.info["last_last_act"])==0)
             and all(np.all(host(s.info[g])==1) for g in pre.GATES),"V45_RESET")
        abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
        if n==8192:
            pose=np.asarray(host(s.info["lm2_pose_seed"]))
            need(0<pose.sum()<8192,"V45_RESET_EXPOSURE")
        return s,xp.zeros((n,),xp.float32)
    def first_prestate(s,data):
        terrain.exact(jax,np,s.obs,{k_:x[:,0] for k_,x in data["obs"].items()},"V45_ACTUAL_PRESTATE")
    def gradients(p,batch):
        g,m,gn,finite,ch=k["gradient"](p,batch)
        return g,{key_:float(x) for key_,x in host(m).items()},float(host(gn)),bool(host(finite)),np.asarray(host(ch))
    # Lifecycle identity, actual wrapper time limit + restoration and 0 Adam.
    key,rk,ck=jax.random.split(key,3);state,st=reset(4,rk)
    idx=ledger.begin("lifecycle",0);_,_,data=k["lifecycle"](params,state,st,ck)
    first_prestate(state,data)
    good,rec=v45_archive_collection(api,k,params,slot,idx,"lifecycle",data,0.)
    ledger.end(idx,good,rec);need(good,"V45_LIFECYCLE_GATE")
    del data,state,st
    key,rk,ck,pk=jax.random.split(key,4);state,st=reset(8192,rk)
    idx=ledger.begin("preflight",0);warm,warm_st,data=k["collect"](params,state,st,ck)
    first_prestate(state,data)
    m={key_:np.asarray(x,np.float32) for key_,x in data["m"].items()}
    lp,finite=host(k["lp_check"](params,data))
    need(v45_reduce(m,8192,32)[0] and bool(finite) and float(lp)<=2e-4,"V45_PREFLIGHT_TRANSITION")
    ids=jax.random.permutation(pk,xp.arange(8192))[:1024]
    slim=coord_loss_data(data);batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    grads,metrics,gn,finite,channels=gradients(params,batch)
    probe=dict(metrics=metrics,grad_norm=gn,finite=finite,channels=channels.tolist(),
               adam=int(host(cp_ppo.adam_counter(api,opt))),
               normalizer_count=int(host(norm.count)),gae=cp_v4.gae_probe(api),
               gradient_lanes=np.asarray(host(ids)).tolist())
    good,rec=v45_archive_collection(api,k,params,slot,idx,"preflight",data,0.,probe)
    ledger.end(idx,good,rec);need(good,"V45_PREFLIGHT_GRADIENT")
    need(terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(cp_ppo.adam_counter(api,opt)))==0,
         "V45_PREFLIGHT_FROZEN")
    for i in range(2):
        row=v45_schedule()[i];res=json.loads(train.evpath(slot,i,"result").read_bytes())
        need(res["ok"] and res["dispatch"]==terrain.receipt(train.evpath(slot,i,"dispatch"))
             and v45_collection_replay(slot,row,res["report"]),"V45_PREFLIGHT_REPLAY")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")))
    print("LM2_V45_COORD_PREFLIGHT_PASS",flush=True)
    del data,slim,batch,grads,state,st,m
    # Fresh independent pilot stream. Preflight samples never enter Adam.
    key,rk=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED));state,st=reset(8192,rk)
    state=v45_stagger(jax,xp,state,warm);st=v45_stagger(jax,xp,st,warm_st);del warm,warm_st
    clocks=np.asarray(host(state.info["steps"]));clocks=np.where(np.asarray(host(state.done))!=0,0,clocks)
    need(np.all(clocks[:V45_LANES//2]==0) and np.mean(clocks[V45_LANES//2:]==32)>.9,"V45_STAGGER_CLOCK")
    adam=0;lr=V45_INITIAL_LR;beta=0.
    selector=cp_checkpoints.BestFinal(slot,COORD_VAL_SEEDS,COORD_TEST_SEEDS,V45_ROLLOUTS)
    eval_api=v45_eval_api(api,plan,nets,base_parts,lo,hi)
    for rollout in range(1,V45_ROLLOUTS+1):
        key,ck=jax.random.split(key)
        params=v45_with_beta(xp,params,beta)
        idx=ledger.begin("collect",rollout);prestate=state;state,st,data=k["collect"](params,state,st,ck)
        first_prestate(prestate,data);del prestate
        good,rec=v45_archive_collection(api,k,params,slot,idx,"collect",data,beta)
        ledger.end(idx,good,rec);need(good,"V45_COLLECTION")
        slim=coord_loss_data(data);del data
        for p in range(V45_PASSES):
            key,pk=jax.random.split(key)
            ids=jax.random.permutation(pk,xp.arange(8192,dtype=xp.int32)).reshape(V45_MINIBATCHES,1024)
            need(cp_archive.permutation_ok(np.asarray(host(ids))),"V45_PERMUTATION")
            vals=[];soft=False
            for minibatch in range(V45_MINIBATCHES):
                batch=jax.tree_util.tree_map(lambda x:x[ids[minibatch]],slim)
                grads,m,gn,finite,_=gradients(params,batch)
                action,used=v45_decision(m,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(m,gn,finite,lr);raise RuntimeError("V45_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(m,gn,finite,lr);soft=True;break
                vals.append(m["diagnostic_approx_kl"])
                nxt,mean=v45_after_update(used,vals,minibatch==V45_MINIBATCHES-1)
                idx=ledger.begin("sgd",rollout,p,minibatch)
                p_next,opt_next,count,ok=k["update"](params,opt,grads,xp.asarray(used,xp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=m,gradient_finite=finite,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V45_ADAM");params,opt,adam,lr=p_next,opt_next,count,nxt
            if soft:break
        del slim,batch,grads
        need(adam>0 and terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(norm.count))==a.R38_NORMALIZER_COUNT,
             "V45_FROZEN_AFTER_ROLLOUT")
        if rollout%V45_VALIDATE_EVERY:continue
        row=v45_schedule()[ledger.index]
        digest=terrain.sha(coord_actor_bytes(api,params["policy"]))
        review=coord_run_eval(api,slot,ledger,row,["R38","CANDIDATE"],
                    dict(R38=params["policy"],CANDIDATE=params["policy"]),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        rows=review["rows"]["CANDIDATE"]
        if beta>=V45_BEST_MIN_BETA or rollout==V45_ROLLOUTS:
            selector.observe(rollout,rows,lambda r:v45_write_snapshot(api,slot,r,params,opt,adam,lr,key))
        print("LM2_V45_COORD_ROLLOUT",rollout,f"/{V45_ROLLOUTS}","adam",adam,"lr",lr,"beta",beta,
              "survived",sum(r["survived"] for r in rows),"retained",review["tracking"]["CANDIDATE"],flush=True)
        beta=v45_next_beta(beta,rows)
    del state,st
    led,detail=v45_ledger_replay(slot)
    need(ledger.index==len(v45_schedule())-1 and led["accounting_verified"] and
         led["charged_controls"]==V45_PHYSICAL-3072 and led["training_transitions"]==V45_TRANSITIONS and
         led["optimizer_updates"]==adam and led["skipped_optimizer_slots"]+adam==V45_ATTEMPTS,"V45_CORE_COMPLETE")
    best,final=v45_best_final(slot,detail)
    need(best==selector.best and final==selector.final and best is not None and final is not None,"V45_BEST_FINAL")
    roles=coord_selected_roles(best,final)
    terrain.record(slot/"core_complete.json",dict(status="PPO_CORE_COMPLETE",ledger=led,checkpoints=[best,final],
                   continuation_authorized=False))
    terrain.record(slot/"best_final.json",roles)
    modes=["R38"]+list(dict.fromkeys(roles["roles"].values()))
    actors={"R38":params["policy"]}
    for cp in (best,final):
        if cp["label"] in modes:
            raw=terrain.read_pinned(slot/cp["policy"]["name"],cp["policy"])
            actors[cp["label"]]=ser.from_bytes(params["policy"],raw)
            need(terrain.sha(coord_actor_bytes(api,actors[cp["label"]]))==cp["policy"]["sha256"],"V45_EVAL_TYPED_READ")
    coord_run_eval(api,slot,ledger,v45_schedule()[ledger.index],modes,actors,roles["policy_pins"],eval_api,roles["roles"])
    need(terrain.sha(ser.to_bytes(base_parts))==frozen,"V45_FINAL_FROZEN")
    return [best,final]


def v45_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=V45_SLOT,PHYSICAL=V45_PHYSICAL,ATTEMPTS=V45_ATTEMPTS,
        WATCHDOG=V45_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=v45_admission,Ledger=V45Ledger,replay_ledger=v45_replay_ledger,
        checkpoints=v45_checkpoints,review_summary=v45_review_summary)


def v45_worker(slot,token):
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":v45_fit}))
    return v.clone(train.worker,ns)(slot,token,route=v45_route())


# V5.0 STAGE2: SteadyTray Stage 2 analogue. V4.2-V4.5 froze R38, a Stage-1
# style base that never trained with raised arms, and asked a small residual to
# repair it. The paper fine-tunes the base in the holding posture and freezes it
# only afterwards. Here a trainable copy of the R38 actor drives legs and waist,
# the arms follow the wrist-sag-compensated IK reference, and the original R38
# stays frozen as limit reference, retention baseline and provenance parent.
V45_RUN_HEAD="5fed2529f780706dcc3526a43b6a608dfbc3f6f5"
V45_RUN_TREE="be428c6511846b2914a1b1f180f4c865fdba710e"
V45_RUN_MANIFEST="37c3e25d63897e3689baff579cd8b09b715e5bc79b914c8a0d15eea48b277302"
V45_RUN_PLAN_SHA="63a8403dcff6060a3117e4bb2d8aea80396d5c023b1e06de07302e63bb5af086"
V45_RUN_TERMINAL_SHA="aca25cd3af15f972a49aef378d90e1f89a17567cea8206fcfeb51e6677e29496"
V45_RUN_TRAINING_SHA="ddfe97b0ebe2a4e3d0a2e03417c16433d4bb9683c073ffefea2cabe5c6ecaea4"
V45_RUN_FINAL_SHA="59cbc3c14f04cc1e871064af51dec0aaa4c81dd8b7dafc6602873f5b6c7c0112"

V50_SCHEMA="IARL_LM2_A_V50_STAGE2_PREFLIGHT_PPO_MATCHED_ONCE_1"
V50_SLOT=terrain.STORAGE/("iarl_lm2-a_v50_stage2_once_"+a.LM2_HOST_SHA256)
# Legs/waist: direct tanh policy output, so 1.0 rad is only the largest possible
# distance between two normalized commands. Arms keep the trim authority.
V50_CAP_RAD=(1.,)*15+(.625,)*14
V50_STD_INIT=(.12,)*15+(.10,)*14
V50_STD_MIN=V44_STD_MIN
V50_STD_MAX=V44_STD_MAX
V50_BASE_WIDTHS=(103,512,256,64,58)
V50_ACTOR_WIDTHS=(103,256,128,14)
V50_CRITIC_WIDTHS=(216,256,128,1)
V50_ROLLOUTS=80
V50_PASSES=3
V50_MINIBATCHES=8
V50_VALIDATE_EVERY=4
V50_UPDATES_PER_ROLLOUT=V50_PASSES*V50_MINIBATCHES
V50_ATTEMPTS=V50_ROLLOUTS*V50_UPDATES_PER_ROLLOUT
V50_TRANSITIONS=V50_ROLLOUTS*cp_ppo.CAP
# (beta, arm view): view 0 = true observation, view 1 = R38 normalizer mean on
# the 42 arm channels (V4.4 used raw zeros, which R38 never saw on average).
V50_DIAGNOSTICS=((.4,0.),(.4,1.),(.7,0.),(.7,1.))
V50_VIEW_MARGIN=4
V50_VALIDATION_CONTROLS=(V50_ROLLOUTS//V50_VALIDATE_EVERY+len(V50_DIAGNOSTICS))*2048
V50_MATCHED_RESERVE=3072
V50_PHYSICAL=COORD_PREFLIGHT+V50_TRANSITIONS+V50_VALIDATION_CONTROLS+V50_MATCHED_RESERVE
V50_WATCHDOG=7200
V50_INITIAL_LR=5.0e-5
V50_MIN_LR=1.0e-5
V50_MAX_LR=2.0e-4
V50_CRITIC_LR=V44_CRITIC_LR
V50_GAMMA=V44_GAMMA
V50_GAE_LAMBDA=V44_GAE_LAMBDA
V50_VALUE_COEF=V44_VALUE_COEF
V50_ENTROPY_COST=V44_ENTROPY_COST
V50_REWARD_SCALING=V44_REWARD_SCALING
V50_BETA_INIT=.20
V50_BETA_STEP=.10
V50_BETA_MAX=.80
V50_ADVANCE_RETAINED=12
V50_ADVANCE_SURVIVED=15
V50_RETREAT_SURVIVED=14
V50_HOLD_LIMIT=1
V50_BEST_MIN_BETA=.60
V50_ARM_TRIM_FLOOR=.10
# V4.5 lost 5/8 nominal but 1/8 pose lanes; default resets are 75% pose.
V50_POSE_FRACTION_MAX=.30
V50_RESET_DRAWS=12
# Measured settled q-target on wrist pitch in V4.5 (both sides, sd <= .012 rad).
V50_WRIST_PITCH_COMP_RAD=-.145
V50_LANES=8192
V50_ARCHIVE_HALF=256
V50_ARCHIVE_LANES=2*V50_ARCHIVE_HALF
V50_HOLD_RAMP=V44_HOLD_RAMP
V50_TRACK_SIGMA=(.15,.15,.25)
V50_POS_SIGMAS_M=V44_POS_SIGMAS_M
V50_TILT_SIGMAS_DEG=V44_TILT_SIGMAS_DEG
V50_REL_SIGMA_M=V44_REL_SIGMA_M
V50_HEIGHT_SIGMA_M=V44_HEIGHT_SIGMA_M
V50_WEIGHTS=dict(V45_WEIGHTS)
V50_SCALARS=V44_SCALARS
V50_GROUPS=V44_GROUPS
v50_cmd_ik_proximity=v44_cmd_ik_proximity
v50_feedforward=v45_feedforward


def v50_drift(xp,x):
    """Huber in normalized squared error: quadratic near zero, linear in speed
    above one sigma. Never saturates, unlike the V4.4/V4.5 cap during recovery."""
    return xp.where(x<=1.,x,2.*xp.sqrt(xp.maximum(x,1.))-1.)


def v50_arm_ref_action(plan):
    """Pinned IK command plus constant wrist-pitch sag compensation, in limits."""
    ref=np.array(v44_arm_ref_action(plan),np.float32)
    names=plan["mechanics"]["joints"][15:]
    idx=[5,12]
    need(len(names)==14,"V50_ARM_NAMES")
    if any("_joint" in n for n in names):
        need(all("wrist_pitch" in names[i] for i in idx) and sum("wrist_pitch" in n for n in names)==2,"V50_WRIST_ORDER")
    ref[idx]+=V50_WRIST_PITCH_COMP_RAD/.5
    lo,hi=coordinated_bounds(plan)
    need(np.all((ref>=lo[15:])&(ref<=hi[15:])),"V50_WRIST_LIMIT")
    return ref


def retained_v45(slot=None):
    """Authenticate consumed 3252-file V4.5-COORD PPO slot before V5.0 plan/run."""
    slot=V45_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V50_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==3252 and all(f.is_file() and not f.is_symlink() for f in files),"V50_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==V45_RUN_MANIFEST
         and manifest["plan.json"]["sha256"]==V45_RUN_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==V45_RUN_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==V45_RUN_TRAINING_SHA,"V50_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    t=json.loads((slot/"terminal.json").read_bytes())
    tr_rep=json.loads((slot/"training.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    ledger,_=v45_ledger_replay(slot)
    cps=v45_checkpoints(slot)
    rev=v45_review_summary(slot)
    need(plan["source"]==dict(head=V45_RUN_HEAD,tree=V45_RUN_TREE)
         and plan["schema"]==V45_SCHEMA
         and terrain.canonical(plan["training"])==terrain.canonical(v45_run_contract())
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==V45_RUN_PLAN_SHA
         and t["status"]=="COMPLETE_TRAINING" and t["worker_rc"]==0 and t["error"] is None
         and not t["scientific_acceptance"] and t["parent_selected"] is None
         and not t["matched_eval_authorized"]
         and all(t[k]==v_ for k,v_ in ledger.items())
         and ledger["complete"] and ledger["accounting_verified"]
         and ledger["charged_controls"]==V45_PHYSICAL
         and ledger["training_transitions"]==V45_TRANSITIONS
         and ledger["optimizer_attempts"]==ledger["optimizer_updates"]==V45_ATTEMPTS
         and ledger["skipped_optimizer_slots"]==ledger["soft_stops"]==0
         and ledger["hard_gradient_stop"] is None
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and tr_rep["ledger"]==ledger and tr_rep["checkpoints"]==cps and tr_rep["pilot_review"]==rev
         and [c["label"] for c in cps]==["V45_40","V45_40"]
         and cps[0]["policy"]["sha256"]==V45_RUN_FINAL_SHA
         and cps[1]["policy"]["sha256"]==V45_RUN_FINAL_SHA
         and rev["roles"]=={"BEST":"V45_40","FINAL":"V45_40"}
         and rev["disposition"]=="HOLD_C1"
         and rev["tracking"]=={"R38":16,"V45_40":10}
         and not rev["scientific_acceptance"] and not rev["continuation_authorized"],"V50_PRIOR_V45_LEDGER")
    return dict(manifest_sha256=V45_RUN_MANIFEST,plan_sha256=V45_RUN_PLAN_SHA,
                terminal=manifest["terminal.json"],training=manifest["training.json"],
                ledger=ledger,roles=rev["roles"],policy_pins=dict(R38=a.R38_POLICY_SHA256,
                V45_40=V45_RUN_FINAL_SHA),
                disposition=rev["disposition"]),raw


def v50_action(xp,base_action,squashed,lo,hi,beta):
    """Legs/waist take the policy output itself; arms are a trim around the
    blended reference. Frozen R38 output still bounds any target-limit excess.
    """
    need(base_action.shape==squashed.shape and base_action.shape[-1]==29
         and lo.shape==hi.shape==(29,),"V50_ACTION_SHAPE")
    cap=xp.asarray(V50_CAP_RAD,dtype=base_action.dtype)[15:]/.5
    scale=xp.maximum(xp.asarray(beta,dtype=base_action.dtype),xp.asarray(V50_ARM_TRIM_FLOOR,dtype=base_action.dtype))
    want=xp.concatenate((squashed[...,:15],base_action[...,15:]+scale*cap*xp.clip(squashed[...,15:],-1.,1.)),axis=-1)
    return xp.clip(want,xp.minimum(lo,base_action),xp.maximum(hi,base_action))


def v50_view(xp,obs,norm,view):
    """Observation for the leg/waist network only. view=0 is the exact input."""
    state=obs["state"];mask=xp.asarray(V44_ARM_STATE_MASK,dtype=state.dtype)
    return {**obs,"state":xp.where(view>.5,state*mask+norm.mean["state"]*(1.-mask),state)}


def v50_actor(xp,apply,p,obs,norm):
    """Latent mean: trainable R38 copy for 15 lower/waist DOFs, small net for arms."""
    legs=apply(norm,p["base"],v50_view(xp,obs,norm,p["arm_view"]))[...,:15]
    x=(obs["state"]-norm.mean["state"])/norm.std["state"]
    mu=xp.concatenate((legs,coord_net(xp,p["layers"],x)),axis=-1)
    return mu,xp.broadcast_to(xp.clip(p["log_std"],math.log(V50_STD_MIN),math.log(V50_STD_MAX)),mu.shape)


def v50_init(jax,xp,key,base_actor):
    p=v43_init(jax,xp,key);ka,_=jax.random.split(key);keys=jax.random.split(ka,3)
    layers={str(i):dict(w=(xp.zeros((n,m),xp.float32) if i==2 else
            jax.random.normal(keys[i],(n,m),xp.float32)/math.sqrt(n)),b=xp.zeros((m,),xp.float32))
            for i,(n,m) in enumerate(zip(V50_ACTOR_WIDTHS,V50_ACTOR_WIDTHS[1:]))}
    # Independent buffers: the frozen parent must never alias a trained leaf.
    base=jax.tree_util.tree_map(lambda x:xp.array(x,copy=True),base_actor)
    return dict(p,policy=dict(base=base,layers=layers,log_std=xp.asarray(np.log(V50_STD_INIT),xp.float32),
                              ff_beta=xp.zeros((1,),xp.float32),arm_view=xp.zeros((1,),xp.float32)))


def v50_with(xp,params,beta,view):
    return dict(params,policy=dict(params["policy"],ff_beta=xp.full((1,),beta,xp.float32),
                                   arm_view=xp.full((1,),view,xp.float32)))


def v50_next_beta(state,rows):
    """(beta, holds) -> next. Tracking loss holds once, then the posture advances
    anyway because Stage 2 must train there; only falls retreat."""
    beta,held=state
    need(0<=beta<=V50_BETA_MAX and len(rows)==16,"V50_BETA_DOMAIN")
    survived=sum(bool(r["survived"]) for r in rows)
    retained=sum(bool(r["tracking_pass"]) for r in rows)
    if survived<V50_RETREAT_SURVIVED:return round(max(V50_BETA_INIT,beta-V50_BETA_STEP),6),0
    if survived>=V50_ADVANCE_SURVIVED and (retained>=V50_ADVANCE_RETAINED or held>=V50_HOLD_LIMIT):
        return round(min(V50_BETA_MAX,beta+V50_BETA_STEP),6),0
    return beta,held+1


def v50_choose_view(diagnostics):
    """Pre-registered rule on the four zero-SGD screens. Falls count double."""
    need(len(diagnostics)==len(V50_DIAGNOSTICS),"V50_DIAGNOSTIC_COUNT")
    score={0.:0,1.:0}
    for (_,view),rows in zip(V50_DIAGNOSTICS,diagnostics):
        score[view]+=sum(bool(r["survived"])+bool(r["tracking_pass"]) for r in rows)
    return 1. if score[1.]>=score[0.]+V50_VIEW_MARGIN else 0.


def v50_mix_resets(jax,xp,draw,key):
    """Lane-wise replacement of pose resets by fresh nominal ones, zero controls."""
    key,sub=jax.random.split(key);state=draw(sub)
    for _ in range(V50_RESET_DRAWS):
        if float(jax.device_get(xp.mean(state.info["lm2_pose_seed"])))<=V50_POSE_FRACTION_MAX:break
        key,sub=jax.random.split(key);other=draw(sub)
        take=(state.info["lm2_pose_seed"]==1)&(other.info["lm2_pose_seed"]==0)
        def mix(x,y):
            need(x.shape==y.shape and x.dtype==y.dtype,"V50_RESET_TREE")
            return xp.where(take.reshape((-1,)+(1,)*(x.ndim-1)),y,x) if x.shape[:1]==take.shape else x
        state=jax.tree_util.tree_map(mix,state,other)
    return state


def v50_stagger(jax,xp,fresh,warm):
    """Lanes 0..4095 start at clock 0, 4096..8191 continue the preflight physics
    at clock 32, so each PPO batch covers both halves of the 64-control episode.
    Only simulator state is reused: no preflight sample enters Adam.
    """
    h=V50_LANES//2
    def mix(x,y):
        need(x.shape==y.shape and x.dtype==y.dtype,"V50_STAGGER_TREE")
        return xp.concatenate((x[:h],y[h:]),axis=0) if x.shape[:1]==(V50_LANES,) else x
    return jax.tree_util.tree_map(mix,fresh,warm)


def v50_reward(xp,error,tilt,tracking2,orientation,posture_lr,cmd_ik_lr,rel_error,height_diff,
               torso_vz,torso_wxy2,foot_dvz_lr,base_action,action,previous_action,
               force,caps,lo,hi,streak,preclock,valid,terminal):
    """Symmetric bimanual C1 acquisition + zero-lag IK command guidance + retention drift guard.
    Replaces V2 delta on top of original LM2 native reward. Positive sum <= 0.06/control.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==posture_lr.shape==cmd_ik_lr.shape==foot_dvz_lr.shape==shape+(2,)
         and tracking2.shape==shape+(3,)
         and all(x.shape==shape+(29,) for x in (base_action,action,previous_action,force))
         and caps.shape==lo.shape==hi.shape==(29,)
         and all(x.shape==shape for x in (orientation,rel_error,height_diff,torso_vz,torso_wxy2,
                                          streak,preclock,valid,terminal)),"V50_REWARD_SHAPE")
    p=.5/(1.+(error/V50_POS_SIGMAS_M[0])**2)+.5/(1.+(error/V50_POS_SIGMAS_M[1])**2)
    t=(.5/(1.+(tilt/math.radians(V50_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1.+(tilt/math.radians(V50_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*t+.5*p*t
    sig2=xp.asarray(V50_TRACK_SIGMA,dtype=error.dtype)**2
    scaled_tr=tracking2/sig2
    track=xp.exp(-xp.mean(scaled_tr,axis=-1))
    gate=xp.all((error<=.15)&(tilt<=math.radians(30.)),axis=-1)
    next_streak=xp.where(valid & ~terminal & gate,xp.where(preclock==0,0,streak)+1,0)
    bi=lambda x:.65*xp.mean(x,axis=-1)+.35*xp.min(x,axis=-1)
    arm_guide=.5*xp.clip(bi(posture_lr),0.,1.)+.5*xp.clip(bi(cmd_ik_lr),0.,1.)
    geom=.5/(1.+(rel_error/V50_REL_SIGMA_M)**2)+.5/(1.+(height_diff/V50_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*xp.clip(orientation,0.,1.)+.40*arm_guide+.25*geom)*track
    torso_stab=xp.exp(-2.*torso_vz**2-.5*torso_wxy2)
    foot_stab=xp.exp(-5.*xp.mean(foot_dvz_lr**2,axis=-1))
    stability=(.5*torso_stab+.5*foot_stab)*track
    rate=xp.where((preclock==0)[...,None],0.,.5*(action-previous_action))
    residual=.5*(action-base_action)
    excess=xp.maximum(xp.maximum(lo-action,action-hi),0.)
    normalized_force=xp.abs(force)/caps
    drift=v50_drift(xp,scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2])
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=xp.clip(next_streak/V50_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=xp.mean(residual[...,:15]**2,axis=-1),
             arm_residual=xp.mean(residual[...,15:]**2,axis=-1),
             target_rate=xp.sum(rate**2,axis=-1),
             torque_reserve=xp.mean(xp.maximum(normalized_force-.8,0.)**2,axis=-1),
             target_excess=xp.sum(excess**2,axis=-1))
    parts={k:xp.where(valid & (~terminal if w>0 else True),a.DT*w*raw[k],0.)
           for k,w in V50_WEIGHTS.items()}
    return parts,next_streak


def v50_run_contract():
    return dict(schema=V50_SCHEMA,
                parent=dict(policy_sha256=a.R38_POLICY_SHA256,fullstate_sha256=a.R38_FULLSTATE_SHA256,
                    normalizer_count=a.R38_NORMALIZER_COUNT,prior_coord_not_resumed=True),
                consumed_v45_coord=dict(head=V45_RUN_HEAD,tree=V45_RUN_TREE,manifest_sha256=V45_RUN_MANIFEST,
                    plan_sha256=V45_RUN_PLAN_SHA,terminal_sha256=V45_RUN_TERMINAL_SHA,
                    training_sha256=V45_RUN_TRAINING_SHA,disposition="HOLD_C1"),
                paper_basis=dict(reference="SteadyTray arXiv 2603.10306",stage="2_analogue_object_free",
                    followed=["warm_start_from_locomotion_base","base_trainable_in_holding_posture",
                              "freeze_only_after_stage2"],
                    differs=["no_tray_or_object","arm_reference_feedforward","mujoco_g1_r38_base",
                             "64_control_horizon","own_reward_terms"]),
                original_r38="frozen_reference_for_limits_retention_and_provenance",
                trainable=dict(legs_waist="copy_of_R38_actor_first_15_means",arms="small_trim_network",
                    normalizer="frozen_R38_no_updates",critic="fresh"),
                latent_distribution=dict(kind="diagonal_normal_then_tanh",initial_std=list(V50_STD_INIT),
                    log_std_bounds=[math.log(V50_STD_MIN),math.log(V50_STD_MAX)],sample_storage="pre_tanh_z"),
                residual_caps_rad=list(V50_CAP_RAD),arm_trim_floor=V50_ARM_TRIM_FLOOR,action_scale_rad=.5,
                limit_rule="no_new_or_increased_base_target_excess",action_history="effective_action",
                wrist_pitch_compensation_rad=V50_WRIST_PITCH_COMP_RAD,
                diagnostics=dict(sgd=0,settings=[list(x) for x in V50_DIAGNOSTICS],view_margin=V50_VIEW_MARGIN,
                    seeds="validation_only",rule="mean_view_if_survived_plus_retained_score_exceeds_true_view"),
                curriculum=dict(beta_initial=V50_BETA_INIT,beta_step=V50_BETA_STEP,beta_max=V50_BETA_MAX,
                    advance=[V50_ADVANCE_SURVIVED,V50_ADVANCE_RETAINED],retreat_below_survived=V50_RETREAT_SURVIVED,
                    hold_limit=V50_HOLD_LIMIT,best_checkpoint_min_beta=V50_BEST_MIN_BETA),
                resets=dict(pose_fraction_max=V50_POSE_FRACTION_MAX,max_draws=V50_RESET_DRAWS,controls=0,
                    clock_stagger=True,preflight_samples_enter_adam=False),
                trace_archive=dict(population_lanes=V50_LANES,archived_lanes=V50_ARCHIVE_LANES,
                    selection="first_and_last_256",preflight_full=True,population_array_digests=True),
                reward=dict(weights=V50_WEIGHTS,positive_cap_per_control=.06,base="original_LM2_native_reward_without_V2_delta",
                    tracking_sigma=list(V50_TRACK_SIGMA),tracking_drift="huber_unsaturated",
                    position_sigmas_m=list(V50_POS_SIGMAS_M),tilt_sigmas_deg=list(V50_TILT_SIGMAS_DEG),
                    hold_ramp_controls=int(V50_HOLD_RAMP),terminal_positive_zero=True),
                stage=v.stage("C1"),strict_evaluation=contract("d1")["stage"],
                preflight=dict(controls_cap=COORD_PREFLIGHT,optimizer_updates=0),
                pilot=dict(rollouts=V50_ROLLOUTS,passes_per_rollout=V50_PASSES,minibatches=V50_MINIBATCHES,
                    validation_every_rollouts=V50_VALIDATE_EVERY,training_transitions=V50_TRANSITIONS,
                    optimizer_attempt_cap=V50_ATTEMPTS,validation_controls_cap=V50_VALIDATION_CONTROLS,
                    matched_controls_cap=V50_MATCHED_RESERVE,validation_seeds=list(COORD_VAL_SEEDS),
                    matched_seeds=list(COORD_TEST_SEEDS),horizon=64,checkpoint_roles=["BEST","FINAL"],
                    lr_initial=V50_INITIAL_LR,lr_min=V50_MIN_LR,lr_max=V50_MAX_LR,critic_lr_floor=V50_CRITIC_LR,
                    kl_low=V44_LOW_KL,kl_reduce=V44_REDUCE_KL,kl_soft=cp_kl.SOFT_KL,
                    kl_above_hard="skip_update_and_halve_lr"),
                architecture=dict(lower=list(V50_BASE_WIDTHS),arms=list(V50_ACTOR_WIDTHS),critic=list(V50_CRITIC_WIDTHS),
                    value_loss_coefficient=V50_VALUE_COEF,policy_clip=.2,gamma=V50_GAMMA,gae_lambda=V50_GAE_LAMBDA,
                    reward_scaling=V50_REWARD_SCALING,entropy_cost=V50_ENTROPY_COST,max_grad_norm=1.),
                seeds=dict(preflight_and_init=26021421,pilot=a.TRAIN_SEED),
                native_controls_authorized=V50_PHYSICAL,optimizer_updates_authorized=V50_ATTEMPTS,
                runtime_authorized=True,training_authorized=True,matched_eval_authorized=True,
                continuation_authorized=False,training_transitions=0,watchdog_seconds=V50_WATCHDOG,
                gpu_cap_mib=rt.GPU_CAP,output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_scheduling="owner_manual_no_process_probe")


def v50_admission(host_path,head):
    current=source_check(head,"stage2_v50")
    proof,oldraw=retained_v45()
    oldsource=dict(head=V45_RUN_HEAD,tree=V45_RUN_TREE)
    prior_plan,raw,files,env=v.clone(v45_admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==V45_RUN_HEAD and p=="coord_v45" else None))(
                    host_path,V45_RUN_HEAD)
    need(terrain.canonical(prior_plan)==oldraw
         and terrain.sha(oldraw)==V45_RUN_PLAN_SHA,"V50_PRIOR_V45_PLAN_PIN")
    plan=dict(prior_plan,source=current,schema=V50_SCHEMA,
              prior_v45_coord=proof,prior_v45_plan_sha256=V45_RUN_PLAN_SHA,
              training=v50_run_contract(),runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=True,continuation_authorized=False,
              scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def v50_schedule():
    def row(kind,r,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=int(kind=="sgd"),
                    pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144)]
    rows.extend(row("validation",0,2048) for _ in V50_DIAGNOSTICS)
    for r in range(1,V50_ROLLOUTS+1):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(V50_PASSES) for m in range(V50_MINIBATCHES))
        if r%V50_VALIDATE_EVERY==0:rows.append(row("validation",r,2048))
    rows.append(row("matched",V50_ROLLOUTS,3072))
    return [dict(index=i,**row) for i,row in enumerate(rows)]


def v50_valid_lr(lr):
    return isinstance(lr,(int,float)) and math.isfinite(lr) and V50_MIN_LR<=lr<=V50_MAX_LR


def v50_after_update(lr,values,last):
    need(v50_valid_lr(lr) and 0<len(values)<=V50_MINIBATCHES and all(math.isfinite(x) for x in values),"V50_PASS")
    if not last:return lr,None
    need(len(values)==V50_MINIBATCHES,"V50_PASS_SIZE")
    mean=math.fsum(values)/len(values)
    return (min(V50_MAX_LR,lr*V44_PASS_GROWTH) if mean<V44_LOW_KL else lr),mean


def v50_decision(m,gn,finite,lr):
    """V4.4 validity checks. A finite KL above the hard line skips the rest of the
    rollout before any update and halves the LR; it does not waste the slot."""
    need(v50_valid_lr(lr),"V50_LR_DOMAIN")
    action,_=v44_decision(m,gn,finite,min(V44_MAX_LR,max(V44_MIN_LR,lr)))
    if action=="HARD_INVALID":return action,lr
    q=m["diagnostic_approx_kl"]
    if q>cp_kl.HARD_KL:return "SOFT_STOP",max(V50_MIN_LR,lr*.5)
    if q>=cp_kl.SOFT_KL:return "SOFT_STOP",max(V50_MIN_LR,lr*V44_SOFT_FACTOR)
    return "UPDATE",max(V50_MIN_LR,lr*V44_REDUCE_FACTOR) if q>V44_REDUCE_KL else lr


_v50_ns=dict(vars(cp_kl),INITIAL_LR=V50_INITIAL_LR,MIN_LR=V50_MIN_LR,
             valid_lr=v50_valid_lr,after_update=v50_after_update,
             schedule=v50_schedule,decision=v50_decision,
             PHYSICAL=V50_PHYSICAL,ATTEMPTS=V50_ATTEMPTS,
             obj=SimpleNamespace(ROLLOUTS=V50_ROLLOUTS))
_v50_ns["stop_record"]=v.clone(cp_kl.stop_record,_v50_ns)
class V50Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,v50_schedule())
        need(not cp_kl.hard_path(slot).exists(),"V50_LEDGER_EXISTS")
    soft_stop=v.clone(cp_kl.Ledger.soft_stop,_v50_ns)
    hard_stop=v.clone(cp_kl.Ledger.hard_stop,_v50_ns)


def v50_kernels(api,native,env,wrap_ns,nets,base_parts,lo,hi,arm_ref_action):
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    norm,base_actor,_=base_parts
    default=xp.asarray(native._default_pose)
    caps=xp.max(xp.abs(native._lm2_caps),axis=-1)
    arm_ref=xp.asarray(arm_ref_action,xp.float32)
    dist=nets.parametric_action_distribution
    def base(obs):
        return jax.lax.stop_gradient(dist.mode(nets.policy_network.apply(norm,base_actor,obs)))
    actor=lambda p,obs:v50_actor(xp,nets.policy_network.apply,p,obs,norm)
    l,h=xp.asarray(lo),xp.asarray(hi)
    cap=xp.asarray(V50_CAP_RAD,xp.float32)
    boundary=v.clone(cp_ppo.boundary_audit,dict(vars(cp_ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=wrap_ns["TERMINAL_FIELDS"])))
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    def collector(n,t,lifecycle=False):
        @jax.jit
        def collect(params,state,streak,key):
            def tick(carry,_):
                s,old_streak,k=carry;k,sub=jax.random.split(k)
                prev_done=s.done!=0
                clock=xp.where(prev_done,0,s.info["steps"]).astype(xp.float32)
                old_streak=xp.where(prev_done,0,old_streak)
                prev=s.info["last_act"];old_foot=s.data.sensordata[:,native._foot_linvel_sensor_adr][:,:,2]
                raw=base(s.obs);ba=v50_feedforward(xp,raw,arm_ref,params["policy"]["ff_beta"]);mu,ls=actor(params["policy"],s.obs)
                z=mu if lifecycle else mu+xp.exp(ls)*jax.random.normal(sub,mu.shape,mu.dtype)
                lp=residual_log_prob(xp,z,mu,ls)
                act=v50_action(xp,ba,xp.tanh(z),l,h,params["policy"]["ff_beta"])
                post=env.step(s,act);i=post.info
                err=xp.stack([i["lm2_left_error"],i["lm2_right_error"]],-1)
                tilt=xp.stack([i["lm2_left_tilt"],i["lm2_right_tilt"]],-1)
                tr=xp.stack([post.metrics["terrain_tracking_"+k_+"2"] for k_ in ("x","y","yaw")],-1)
                posture=xp.stack([i["lm2_v2_left_posture"],i["lm2_v2_right_posture"]],-1)
                cmd_ik=v50_cmd_ik_proximity(xp,act,arm_ref)
                foot_dvz=i["coord_foot_z"]-old_foot
                valid=(i["lm2_valid"]==1)&(i["terrain_valid"]==1)
                term=i["lm2_terminal"]==1
                force=i["coord_force"]
                parts,st=v50_reward(xp,err,tilt,tr,i["lm2_orientation"],posture,cmd_ik,
                                    i["v43_rel_error"],i["v43_height_diff"],
                                    i["coord_torso_vz"],i["coord_torso_wxy2"],foot_dvz,
                                    ba,act,prev,force,caps,l,h,old_streak,clock,valid,term)
                reward=i["lm2_native_reward"]+sum(parts.values())
                excess=lambda u:xp.maximum(xp.maximum(l-u,u-h),0.)
                rate=xp.where((clock==0)[:,None],0.,.5*(act-prev))
                res_rad=.5*(act-ba)
                m={k_:(1-post.done if k_=="discount" else i[k_]) for k_ in pre.MASKS}
                m.update(clock=clock,previous_streak=old_streak,streak=st,
                    error_l=err[:,0],error_r=err[:,1],tilt_l=tilt[:,0],tilt_r=tilt[:,1],
                    tracking_x2=tr[:,0],tracking_y2=tr[:,1],tracking_yaw2=tr[:,2],
                    orientation=i["lm2_orientation"],posture_l=posture[:,0],posture_r=posture[:,1],
                    cmd_ik_l=cmd_ik[:,0],cmd_ik_r=cmd_ik[:,1],
                    rel_error=i["v43_rel_error"],height_diff=i["v43_height_diff"],
                    native_reward=i["lm2_native_reward"],reward=reward,
                    torso_vz=i["coord_torso_vz"],torso_wxy2=i["coord_torso_wxy2"],
                    foot_dvz_l=foot_dvz[:,0],foot_dvz_r=foot_dvz[:,1],
                    joint_excess=post.metrics["terrain_joint_excess"],ctrl_excess=post.metrics["terrain_ctrl_excess"],
                    map_excess_increase=xp.max(xp.maximum(excess(act)-excess(ba),0.),-1),
                    target_error=xp.max(xp.abs(i["coord_target"]-(default+.5*act)),-1),
                    history_error=xp.maximum(xp.max(xp.abs(i["coord_current"]-act),-1),
                                            xp.max(xp.abs(i["coord_previous"]-prev),-1)),
                    base_identity_error=xp.max(xp.abs(v50_action(xp,ba,xp.concatenate((ba[:,:15],xp.zeros_like(ba[:,15:])),-1),l,h,params["policy"]["ff_beta"])-ba),-1),
                    residual_cap_excess=xp.max(xp.maximum(xp.abs(res_rad)-cap,0.),-1),
                    lower_residual_mse=xp.mean(res_rad[:,:15]**2,-1),
                    arm_residual_mse=xp.mean(res_rad[:,15:]**2,-1),
                    rate_sum=xp.sum(rate**2,-1),
                    reserve_mse=xp.mean(xp.maximum(xp.abs(force)/caps-.8,0.)**2,-1),
                    target_excess_sum=xp.sum(excess(act)**2,-1),log_prob=lp,
                    valid_boundary=boundary(jax,xp,s,post) if lifecycle else xp.ones_like(reward),
                    base_action_max=xp.max(xp.abs(ba),-1),residual_action_max=xp.max(xp.abs(act),-1))
                m.update({"part_"+k_:x for k_,x in parts.items()})
                m={k_:xp.asarray(x,xp.float32) for k_,x in m.items()}
                row=dict(obs=s.obs,next_obs=post.obs,z=z,old_lp=lp,m=m,
                         sample=dict(raw=raw[:16],base=ba[:16],effective=act[:16],previous=prev[:16],force=force[:16],
                                     mu=mu[:16],log_std=ls[:16],z=z[:16]))
                return (post,st,k),row
            (state,streak,_),trace=jax.lax.scan(tick,(state,streak,key),None,length=t)
            return state,streak,jax.tree_util.tree_map(lambda x:xp.swapaxes(x,0,1),trace)
        return collect
    @jax.jit
    def lp_check(params,data):
        mu,ls=actor(params["policy"],data["obs"])
        lp=residual_log_prob(xp,data["z"],mu,ls)
        return xp.max(xp.abs(lp-data["old_lp"])),b.finite_tree(jax,xp,(data,lp))
    def objective(params,batch):
        baseline=coord_critic(xp,params["value"],batch["obs"],norm)
        bootstrap=coord_critic(xp,params["value"],{k_:x[:,-1] for k_,x in batch["next_obs"].items()},norm)
        tr=batch["truncation"];term=(1-batch["discount"])*(1-tr)
        vs,adv=api["losses"].compute_gae(truncation=tr.T,termination=term.T,
            rewards=(V50_REWARD_SCALING*batch["reward"]).T,values=baseline.T,
            bootstrap_value=bootstrap,lambda_=V50_GAE_LAMBDA,discount=V50_GAMMA)
        vs=jax.lax.stop_gradient(vs.T);adv=jax.lax.stop_gradient(adv.T)
        adv=(adv-xp.mean(adv))/(xp.std(adv)+1e-8)
        mu,ls=actor(params["policy"],batch["obs"])
        lp=residual_log_prob(xp,batch["z"],mu,ls)
        logratio=lp-batch["old_lp"];ratio=xp.exp(logratio)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,.8,1.2)*adv))
        vl=V50_VALUE_COEF*xp.mean((baseline-vs)**2)
        ent=xp.mean(v43_entropy(xp,ls))
        el=-V50_ENTROPY_COST*ent
        total=pl+vl+el
        return total,dict(loss=total,policy_loss=pl,value_loss=vl,
            entropy=ent,entropy_loss=el,
            diagnostic_approx_kl=xp.mean(xp.expm1(logratio)-logratio),
            diagnostic_clip_fraction=xp.mean(xp.abs(ratio-1.)>.2),
            log_std_min=xp.min(ls),log_std_max=xp.max(ls))
    @jax.jit
    def gradient(params,batch):
        (loss,m),grads=jax.value_and_grad(objective,has_aux=True)(params,batch)
        gn=ox.global_norm(grads)
        head=grads["policy"]["layers"]["2"];low=grads["policy"]["base"]["params"]["hidden_3"]
        channels=xp.concatenate((xp.sqrt(xp.sum(low["kernel"]**2,axis=0)+low["bias"]**2)[:15],
                                 xp.sqrt(xp.sum(head["w"]**2,axis=0)+head["b"]**2)))
        return grads,m,gn,b.finite_tree(jax,xp,(loss,m,grads,gn)),channels
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        val_lr=xp.maximum(lr,xp.asarray(V50_CRITIC_LR,xp.float32))
        scaled=dict(policy=jax.tree_util.tree_map(lambda x:-lr*x,delta["policy"]),
                    value=jax.tree_util.tree_map(lambda x:-val_lr*x,delta["value"]))
        p=ox.apply_updates(params,scaled)
        p=dict(p,policy=dict(p["policy"],log_std=xp.clip(p["policy"]["log_std"],
               math.log(V50_STD_MIN),math.log(V50_STD_MAX))))
        return p,nxt,cp_ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(scaled,p,nxt))
    return dict(base=base,reset=jax.jit(env.reset),collect=collector(8192,32),
                lifecycle=collector(4,64,True),tx=tx,gradient=gradient,update=update,lp_check=lp_check)


def v50_reduce(m,n,t):
    need(set(m)==set(V50_SCALARS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"V50_TRACE_SCHEMA")
    summary=cp_ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    clock=m["clock"];st=m["streak"];prior_=m["previous_streak"]
    term=m["lm2_terminal"]==1;valid=m["lm2_valid"]==1
    err=np.stack([m["error_l"],m["error_r"]],-1);tilt=np.stack([m["tilt_l"],m["tilt_r"]],-1)
    tracking=np.stack([m["tracking_x2"],m["tracking_y2"],m["tracking_yaw2"]],-1)
    posture=np.stack([m["posture_l"],m["posture_r"]],-1)
    cmd_ik=np.stack([m["cmd_ik_l"],m["cmd_ik_r"]],-1)
    foot_dvz=np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1)
    p=.5/(1+(err/V50_POS_SIGMAS_M[0])**2)+.5/(1+(err/V50_POS_SIGMAS_M[1])**2)
    q=(.5/(1+(tilt/math.radians(V50_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1+(tilt/math.radians(V50_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*q+.5*p*q
    sig2=np.asarray(V50_TRACK_SIGMA,np.float32)**2
    scaled_tr=tracking/sig2
    track=np.exp(-np.mean(scaled_tr,axis=-1))
    gate=np.all((err<=.15)&(tilt<=math.radians(30.)),axis=-1)
    want=np.where(valid&~term&gate,np.where(clock==0,0,prior_)+1,0)
    bi=lambda x:.65*np.mean(x,-1)+.35*np.min(x,-1)
    arm_guide=.5*np.clip(bi(posture),0.,1.)+.5*np.clip(bi(cmd_ik),0.,1.)
    geom=.5/(1+(m["rel_error"]/V50_REL_SIGMA_M)**2)+.5/(1+(m["height_diff"]/V50_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*np.clip(m["orientation"],0.,1.)+.40*arm_guide+.25*geom)*track
    stability=(.5*np.exp(-2.*m["torso_vz"]**2-.5*m["torso_wxy2"])
               +.5*np.exp(-5.*np.mean(foot_dvz**2,-1)))*track
    drift=v50_drift(np,scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2])
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=np.clip(want/V50_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=m["lower_residual_mse"],
             arm_residual=m["arm_residual_mse"],
             target_rate=m["rate_sum"],
             torque_reserve=m["reserve_mse"],
             target_excess=m["target_excess_sum"])
    ok=summary["all_valid"] and np.all(m["lm2_command_id"]==0) and np.all(m["valid_boundary"]==1)
    ok &= bool(np.all((clock>=0)&(clock<64)&(clock==np.floor(clock))) and np.all((prior_>=0)&(prior_<=clock))
        and np.all(st==want) and np.all((clock!=0)|(prior_==0)) and np.all((clock!=0)|(m["rate_sum"]==0))
        and np.all(err>=0) and np.all((tilt>=0)&(tilt<=math.pi+1e-6)) and np.all(tracking>=0)
        and np.all((m["orientation"]>=0)&(m["orientation"]<=1.000001))
        and np.all((posture>=0)&(posture<=1.000001))
        and np.all((cmd_ik>=0)&(cmd_ik<=1.000001))
        and np.all(m["rel_error"]>=0) and np.all(m["height_diff"]>=0))
    if t>1:
        done=m["discount"][:,:-1]==0
        ok &= bool(np.all(clock[:,1:]==np.where(done,0,clock[:,:-1]+1))
                   and np.all(prior_[:,1:]==np.where(done,0,st[:,:-1])))
    expected={k:np.where(valid&(~term if w>0 else True),a.DT*w*raw[k],0.) for k,w in V50_WEIGHTS.items()}
    ok &= all(np.all(raw[k]>=0) and np.allclose(m["part_"+k],x,rtol=0,atol=2e-6) for k,x in expected.items())
    pos=sum(m["part_"+k] for k,w in V50_WEIGHTS.items() if w>0)
    ok &= bool(np.all(pos<=.060001) and np.allclose(m["reward"],m["native_reward"]+sum(m["part_"+k] for k in V50_WEIGHTS),rtol=0,atol=2e-6))
    ok &= all(np.all((m[k]>=0)&(m[k]<=2e-6)) for k in ("map_excess_increase","target_error","history_error",
                                                       "base_identity_error","residual_cap_excess"))
    ok &= bool(np.all(m["base_identity_error"]==0) and np.all(m["base_action_max"]<=1.000001)
               and np.all(m["residual_action_max"]<=1.000001) and np.all(m["torso_wxy2"]>=0))
    stats=dict(bilateral_gate_controls=int((gate&valid&~term).sum()),
               settled_gate_controls=int((gate&valid&~term&(clock>=32)).sum()),
               max_streak=int(st.max()),mean_reward=float(np.mean(m["reward"],dtype=np.float64)),
               mean_torso_vz2=float(np.mean(m["torso_vz"].astype(np.float64)**2)),
               mean_torso_wxy2=float(np.mean(m["torso_wxy2"],dtype=np.float64)),
               mean_foot_dvz2=[float(np.mean(m[k].astype(np.float64)**2)) for k in ("foot_dvz_l","foot_dvz_r")],
               max_target_excess=float(m["ctrl_excess"].max()),max_actual_joint_excess=float(m["joint_excess"].max()))
    return bool(ok),summary,stats


def v50_sample_ok(sample,m,lo,hi,caps,arm_ref_action,beta):
    n=min(16,m["clock"].shape[0]);t=m["clock"].shape[1]
    need(set(sample)=={"raw","base","effective","previous","force","mu","log_std","z"} and
         all(x.shape==(n,t,29) and x.dtype==np.float32 and np.isfinite(x).all() for x in sample.values()),"V50_SAMPLE")
    b0=sample["base"];act=sample["effective"];z=sample["z"]
    if not np.all((sample["log_std"]>=math.log(V50_STD_MIN)-1e-6)&(sample["log_std"]<=math.log(V50_STD_MAX)+1e-6)):
        return False
    ref=np.asarray(arm_ref_action,np.float32)
    if not np.allclose(v50_feedforward(np,sample["raw"],ref,np.float32(beta)),b0,atol=2e-6,rtol=0):return False
    if not np.allclose(v50_action(np,b0,np.tanh(z),lo,hi,np.float32(beta)),act,atol=2e-6,rtol=0):return False
    lp=residual_log_prob(np,z,sample["mu"],sample["log_std"])
    if not np.allclose(lp,m["log_prob"][:n],atol=2e-4,rtol=0):return False
    cmd_ik=v50_cmd_ik_proximity(np,act,np.asarray(arm_ref_action,np.float32))
    obs_cmd_ik=np.stack([m["cmd_ik_l"][:n],m["cmd_ik_r"][:n]],-1)
    if not np.allclose(cmd_ik,obs_cmd_ik,atol=2e-6,rtol=0):return False
    parts,st=v50_reward(np,np.stack([m["error_l"][:n],m["error_r"][:n]],-1),
        np.stack([m["tilt_l"][:n],m["tilt_r"][:n]],-1),
        np.stack([m["tracking_x2"][:n],m["tracking_y2"][:n],m["tracking_yaw2"][:n]],-1),
        m["orientation"][:n],np.stack([m["posture_l"][:n],m["posture_r"][:n]],-1),
        obs_cmd_ik,m["rel_error"][:n],m["height_diff"][:n],m["torso_vz"][:n],m["torso_wxy2"][:n],
        np.stack([m["foot_dvz_l"][:n],m["foot_dvz_r"][:n]],-1),
        b0,act,sample["previous"],sample["force"],caps,lo,hi,m["previous_streak"][:n],
        m["clock"][:n],m["lm2_valid"][:n]==1,m["lm2_terminal"][:n]==1)
    return bool(np.array_equal(st,m["streak"][:n]) and all(np.allclose(x,m["part_"+k][:n],atol=2e-6,rtol=0) for k,x in parts.items()))


def v50_archive_shape(kind):
    return {"lifecycle":(4,64),"preflight":(V50_LANES,32),"collect":(V50_ARCHIVE_LANES,32)}[kind]


def v50_collection_replay(slot,row,report):
    if row["kind"] in ("validation","matched"):return coord_eval_replay(slot,row,report)
    n,t=v50_archive_shape(row["kind"])
    m={}
    need(len(report["pins"])==len(V50_GROUPS),"V50_TRACE_GROUPS")
    for j,(keys,pin) in enumerate(zip(V50_GROUPS,report["pins"])):
        name=f"v50_{row['index']:04d}_{j:02d}.npz"
        need(pin["name"]==name,"V50_TRACE_NAME")
        x=load_npz(slot/name,pin);need(set(x)==set(keys),"V50_TRACE_KEYS");m.update(x)
    name=f"v50_sample_{row['index']:04d}.npz";pin=report["sample"]
    need(pin["name"]==name,"V50_SAMPLE_NAME")
    sample=load_npz(slot/name,pin)
    plan=json.loads((slot/"plan.json").read_bytes());lo,hi=coordinated_bounds(plan)
    caps=np.max(np.abs(read_constants(slot,plan)[1]),axis=-1)
    ok,summary,stats=v50_reduce(m,n,t)
    need(summary==report["summary"] and stats==report["physical"],"V50_TRACE_REPLAY")
    ok &= v50_sample_ok(sample,m,lo,hi,caps,v50_arm_ref_action(plan),report["ff_beta"])
    ok &= bool(report["finite"] is True and math.isfinite(report["lp_error"]) and report["lp_error"]<=2e-4)
    if row["kind"]=="collect":
        q=report["population"]
        ok &= bool(q["ok"] is True and q["lanes"]==V50_LANES and q["summary"]["all_valid"]
                   and q["summary"]["charged_controls"]==cp_ppo.CAP
                   and set(q["array_sha256"])==set(V50_SCALARS)
                   and q["archived_lanes"]==[[0,V50_ARCHIVE_HALF],[V50_LANES-V50_ARCHIVE_HALF,V50_LANES]])
    else:ok &= bool("population" not in report and report["ff_beta"]==0. and report["arm_view"]==0.)
    if row["kind"]=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["clock"]==63)) and
                   np.array_equal(sample["z"],sample["mu"]) and np.all(sample["z"][...,15:]==0)
                   and np.allclose(sample["base"],sample["effective"],atol=1e-5,rtol=0))
    if row["kind"]=="preflight":
        p=report["probe"];ch=np.asarray(p["channels"])
        ok &= bool(np.all(sample["mu"][...,15:]==0)
                   and np.allclose(np.tanh(sample["mu"][...,:15]),sample["raw"][...,:15],atol=1e-5,rtol=0) and np.allclose(sample["log_std"],np.log(np.asarray(V50_STD_INIT,np.float32)),atol=1e-6,rtol=0))
        ok &= bool(p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
                   and p["finite"] is True and len(p["gradient_lanes"])==1024 and len(set(p["gradient_lanes"]))==1024
                   and all(type(i)==int and 0<=i<8192 for i in p["gradient_lanes"])
                   and ch.shape==(29,) and np.isfinite(ch).all() and np.all(ch>1e-10)
                   and v50_decision(p["metrics"],p["grad_norm"],p["finite"],V50_INITIAL_LR)[0]=="UPDATE"
                   and p["metrics"]["diagnostic_approx_kl"]<=.005 and cp_v4.gae_ok(p["gae"]))
    else:need("probe" not in report,"V50_UNEXPECTED_PROBE")
    return bool(ok)


def v50_archive_collection(api,k,params,slot,idx,kind,data,beta,view,probe=None):
    n,t=(4,64) if kind=="lifecycle" else (8192,32)
    lp,finite=api["jax"].device_get(k["lp_check"](params,data))
    m={key:np.asarray(x,np.float32) for key,x in data["m"].items()}
    full_ok,summary,stats=v50_reduce(m,n,t);population=None
    if kind=="collect":
        population=dict(ok=full_ok,lanes=n,summary=summary,physical=stats,
            archived_lanes=[[0,V50_ARCHIVE_HALF],[n-V50_ARCHIVE_HALF,n]],
            array_sha256={key:terrain.sha(np.ascontiguousarray(x).tobytes()) for key,x in m.items()})
        m={key:np.concatenate((x[:V50_ARCHIVE_HALF],x[-V50_ARCHIVE_HALF:])) for key,x in m.items()}
        _,summary,stats=v50_reduce(m,V50_ARCHIVE_LANES,t)
    pins=[cp_archive.archive(slot,f"v50_{idx:04d}_{j:02d}.npz",**{key:m[key] for key in keys})
          for j,keys in enumerate(V50_GROUPS)]
    pin=cp_archive.archive(slot,f"v50_sample_{idx:04d}.npz",**{key:np.asarray(x,np.float32)
                                                           for key,x in data["sample"].items()})
    report=dict(pins=pins,sample=pin,summary=summary,physical=stats,finite=bool(finite),lp_error=float(lp),
                ff_beta=float(beta),arm_view=float(view))
    if population is not None:report["population"]=population
    if probe is not None:report["probe"]=probe
    row=v50_schedule()[idx]
    return v50_collection_replay(slot,row,report),report


def v50_eval_api(api,plan,nets,base_parts,lo,hi):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,xp=api["jax"],api["jp"];norm,actor,_=base_parts
    arm_ref=xp.asarray(v50_arm_ref_action(plan),xp.float32)
    def inference(p,deterministic=True):
        need(deterministic,"V50_EVAL_DETERMINISTIC")
        learner,enabled=p
        def act(obs,key):
            ba_ref=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
            ba=v50_feedforward(xp,ba_ref,arm_ref,learner["ff_beta"])
            mu,_=v50_actor(xp,nets.policy_network.apply,learner,obs,norm)
            corrected=v50_action(xp,ba,xp.tanh(mu),xp.asarray(lo),xp.asarray(hi),learner["ff_beta"])
            return xp.where(enabled,corrected,ba_ref),{}
        return act
    cache=[]
    for g,kind in enumerate(("pose","nominal")):
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
             and float(cfg.action_scale)==.5,"V50_EVAL_CONFIG")
        cfg.push_config.enable=False
        native=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=kind,fixed_command=(0.,0.,0.),
                       reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"V50_EVAL_INVENTORY")
        env=EpisodeWrapper(native,episode_length=a.HORIZON,action_repeat=1)
        job=coord_eval_jobs(next(row for row in v50_schedule() if row["kind"]=="validation"),["R38","CANDIDATE"])[g*2]
        default,caps,acaps,alim=map(xp.asarray,(native._default_pose,native._lm2_caps,native._lm2_act_caps,native._lm2_act_limited))
        def make(env,job,default,caps,acaps,alim):
            def run(p,s):
                return previous_eval.native_run(jax,xp,env,inference,p,s,job,default,caps,acaps,alim)
            return jax.jit(jax.vmap(env.reset)),jax.jit(run)
        cache.append(make(env,job,default,caps,acaps,alim))
    return cache


def v50_write_snapshot(api,slot,rollout,params,opt,adam,lr,key):
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(cp_ppo.adam_counter(api,opt)))==adam
         and 0<adam<=rollout*V50_UPDATES_PER_ROLLOUT,"V50_SNAPSHOT_ADAM")
    tag=f"V50_{rollout}";pol=coord_actor_bytes(api,params["policy"])
    state=dict(params=params,optimizer_state=opt,key=key,adam=adam,rollout=rollout,
               training_transitions=rollout*cp_ppo.CAP,normalizer_count=a.R38_NORMALIZER_COUNT,learning_rate=lr)
    full=ser.to_bytes(state)
    need(max(len(pol),len(full))<=rt.LOG_CAP,"V50_SNAPSHOT_CAP")
    pn=f"policy_{tag}.msgpack";fn=f"fullstate_{tag}.msgpack"
    p=dict(name=pn,**terrain.write(slot/pn,pol));f=dict(name=fn,**terrain.write(slot/fn,full))
    terrain.exact(jax,np,params["policy"],ser.from_bytes(params["policy"],terrain.read_pinned(slot/pn,p)),"V50_POLICY_TYPED")
    terrain.exact(jax,np,state,ser.from_bytes(state,terrain.read_pinned(slot/fn,f)),"V50_FULL_TYPED")
    return dict(label=tag,rollout=rollout,policy=p,fullstate=f,adam=adam,
                training_transitions=rollout*cp_ppo.CAP,
                normalizer_count=a.R38_NORMALIZER_COUNT,parent_policy_sha256=a.R38_POLICY_SHA256,
                learning_rate=lr,resume_authorized=False,
                ff_beta=round(float(np.asarray(jax.device_get(params["policy"]["ff_beta"]))[0]),6),
                arm_view=float(np.asarray(jax.device_get(params["policy"]["arm_view"]))[0]),format="stage2_R38_actor_copy_finetuned_plus_arm_reference_trim")


def v50_snapshot_verify(slot,cp,ledger_adam,lr,beta,view):
    rr=cp["rollout"];need(1<=rr<=V50_ROLLOUTS and cp["label"]==f"V50_{rr}"
         and cp["policy"]["name"]==f"policy_V50_{rr}.msgpack"
         and cp["fullstate"]["name"]==f"fullstate_V50_{rr}.msgpack"
         and cp["training_transitions"]==rr*cp_ppo.CAP
         and cp["adam"]==ledger_adam and cp["learning_rate"]==lr and not cp["resume_authorized"]
         and cp["normalizer_count"]==a.R38_NORMALIZER_COUNT
         and cp["parent_policy_sha256"]==a.R38_POLICY_SHA256
         and cp["format"]=="stage2_R38_actor_copy_finetuned_plus_arm_reference_trim"
         and cp["ff_beta"]==beta and cp["arm_view"]==view,"V50_SNAPSHOT_RECEIPT")
    pol,full=(rt._unpack(terrain.read_pinned(slot/cp[k]["name"],cp[k])) for k in ("policy","fullstate"))
    def layers(x,widths):
        need(set(x)=={"0","1","2"},"V50_SNAPSHOT_LAYERS")
        for i,(n,m) in enumerate(zip(widths,widths[1:])):
            z=x[str(i)];need(set(z)=={"w","b"},"V50_SNAPSHOT_LAYER")
            rt._f32(z["w"],(n,m),"V50_W");rt._f32(z["b"],(m,),"V50_B")
    need(set(pol)=={"base","layers","log_std","ff_beta","arm_view"},"V50_SNAPSHOT_ACTOR")
    rt._network(pol["base"],V50_BASE_WIDTHS)
    need(float(rt._f32(pol["arm_view"],(1,),"V50_VIEW")[0])==view,"V50_SNAPSHOT_VIEW")
    need(abs(float(rt._f32(pol["ff_beta"],(1,),"V50_BETA")[0])-beta)<=1e-6,"V50_SNAPSHOT_BETA")
    layers(pol["layers"],V50_ACTOR_WIDTHS);ls=rt._f32(pol["log_std"],(29,),"V50_STD")
    need(np.all((ls>=math.log(V50_STD_MIN)-1e-6)&(ls<=math.log(V50_STD_MAX)+1e-6)),"V50_SNAPSHOT_STD")
    need(set(full)=={"params","optimizer_state","key","adam","rollout","training_transitions",
                    "normalizer_count","learning_rate"} and int(full["adam"])==ledger_adam
         and full["rollout"]==rr and full["training_transitions"]==rr*cp_ppo.CAP
         and full["normalizer_count"]==a.R38_NORMALIZER_COUNT and full["learning_rate"]==lr,"V50_FULLSTATE")
    rt.tree_exact(pol,full["params"]["policy"],"V50_POLICY_FULL")
    layers(full["params"]["value"],V50_CRITIC_WIDTHS)
    need(set(full["params"])=={"policy","value"} and np.asarray(full["key"]).shape==(2,)
         and np.asarray(full["key"]).dtype==np.uint32,"V50_FULL_KEY")
    def adam_states(x):
        if not isinstance(x,dict):return []
        if set(x)=={"count","mu","nu"}:return [x]
        return [c for y in x.values() for c in adam_states(y)]
    states=adam_states(full["optimizer_state"])
    need(len(states)==1 and int(np.asarray(states[0]["count"]))==ledger_adam,"V50_FULL_ADAM")
    def moments(x,y):
        if isinstance(y,dict):
            need(isinstance(x,dict) and set(x)==set(y),"V50_MOMENT_TREE")
            for k in y:moments(x[k],y[k])
        else:rt._f32(x,np.asarray(y).shape,"V50_MOMENT")
    for moment in ("mu","nu"):moments(states[0][moment],full["params"])
    return cp


_v50_replay=v.clone(cp_kl.replay,_v50_ns)
def v50_curriculum_replay(detail):
    """Re-derive the view and (beta, holds) of every collection from past rows only."""
    state=(V50_BETA_INIT,0);view=0.;by={};diag=[]
    for x in detail["collections"]:
        kind,r=x["row"]["kind"],x["row"]["rollout"]
        if kind=="validation":
            rows=x["report"]["review"]["rows"]["CANDIDATE"]
            if r==0:
                diag.append(rows)
                if len(diag)==len(V50_DIAGNOSTICS):view=v50_choose_view(diag)
            else:state=v50_next_beta(state,rows)
        elif kind=="collect":
            need(len(diag)==len(V50_DIAGNOSTICS) and x["report"]["ff_beta"]==state[0]
                 and x["report"]["arm_view"]==view,"V50_CURRICULUM_REPLAY")
            by[r]=state[0]
    return by,view


def v50_ledger_replay(slot):
    ledger,detail=_v50_replay(slot,collection_replay=v50_collection_replay)
    if train.evpath(slot,2,"dispatch").exists():
        p=json.loads((slot/"preflight_pass.json").read_bytes())
        need(p==dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")),"V50_PREFLIGHT_RECEIPT")
    v50_curriculum_replay(detail)
    return ledger,detail


def v50_replay_ledger(slot):
    return v50_ledger_replay(slot)[0]


def v50_best_final(slot,detail):
    best=final=None;rank=None;(betas,view)=v50_curriculum_replay(detail)
    val=[x for x in detail["collections"] if x["row"]["kind"]=="validation" and x["row"]["rollout"]>0]
    for info in val:
        r=info["row"]["rollout"];report=info["report"]
        if betas[r]<V50_BEST_MIN_BETA and r!=V50_ROLLOUTS:
            need(not (slot/f"snapshot_{r:04d}.json").exists(),"V50_INELIGIBLE_SNAPSHOT");continue
        rows=report["review"]["rows"]["CANDIDATE"];newrank=cp_checkpoints.score(rows)
        improved=rank is None or newrank>rank
        path=slot/f"snapshot_{r:04d}.json"
        if improved or r==V50_ROLLOUTS:
            saved=json.loads(path.read_bytes());cp=saved["checkpoint"]
            sgd=[x["report"] for x in detail["sgd"] if x["row"]["rollout"]<=r]
            adam=len(sgd)
            soft=[x for x in detail["soft"] if x["row"]["rollout"]<=r]
            latest_sgd=max([x for x in detail["sgd"] if x["row"]["rollout"]<=r],key=lambda z:z["row"]["index"],default=None)
            latest_soft=max(soft,key=lambda z:z["row"]["index"],default=None)
            lr=(latest_soft["next_learning_rate"] if latest_soft and (not latest_sgd or
                  latest_soft["row"]["index"]>latest_sgd["row"]["index"]) else
                  latest_sgd["report"]["next_learning_rate"] if latest_sgd else V50_INITIAL_LR)
            need(saved["rank"]==list(newrank) and cp["policy"]["sha256"]==report["policy_pins"]["CANDIDATE"],
                 "V50_SNAPSHOT_RANK")
            v50_snapshot_verify(slot,cp,adam,lr,betas[r],view)
            if improved:rank,best=newrank,cp
            if r==V50_ROLLOUTS:final=cp
        else:need(not path.exists(),"V50_UNEXPECTED_SNAPSHOT")
    return best,final


def v50_checkpoints(slot):
    ledger,detail=v50_ledger_replay(slot);need(ledger["complete"],"V50_CHECKPOINT_LEDGER")
    best,final=v50_best_final(slot,detail);need(best is not None and final is not None,"V50_MISSING_SNAPSHOT")
    roles=json.loads((slot/"best_final.json").read_bytes())
    need(roles==coord_selected_roles(best,final),"V50_ROLE_REPLAY")
    prefix=dict(ledger,charged_controls=ledger["charged_controls"]-3072,
                dispatched_events=ledger["dispatched_events"]-1,completed_events=ledger["completed_events"]-1,complete=False)
    need(json.loads((slot/"core_complete.json").read_bytes())==dict(status="PPO_CORE_COMPLETE",
         ledger=prefix,checkpoints=[best,final],continuation_authorized=False),"V50_CORE_RECEIPT")
    return [best,final]


def v50_review_summary(slot):
    ledger,detail=v50_ledger_replay(slot);need(ledger["complete"],"V50_REVIEW_INCOMPLETE")
    matched=[x["report"] for x in detail["collections"] if x["row"]["kind"]=="matched"]
    need(len(matched)==1,"V50_MATCHED_COUNT")
    r=matched[0]
    betas,view=v50_curriculum_replay(detail)
    diag=[x["report"]["review"] for x in detail["collections"] if x["row"]["kind"]=="validation" and x["row"]["rollout"]==0]
    return dict(ff_beta_by_rollout={str(i):x for i,x in betas.items()},arm_view=view,
                diagnostics=[dict(beta=q[0],arm_view=q[1],retained=z["tracking"]["CANDIDATE"],
                    survived=sum(bool(y["survived"]) for y in z["rows"]["CANDIDATE"]),physical=z["physical"])
                    for q,z in zip(V50_DIAGNOSTICS,diag)],
                roles=r["roles"],tracking=r["review"]["tracking"],c1=r["review"]["c1"],physical=r["review"]["physical"],
                actual_matched_dispatch_controls=r["actual_dispatched_controls"],
                actual_matched_active_controls=r["review"]["actual_active_controls"],
                actual_matched_valid_controls=r["review"]["actual_valid_controls"],
                disposition="C1_PASS_REVIEW" if any(r["review"]["c1"][m]["review_ready"] for m in r["modes"] if m!="R38") else "HOLD_C1",
                scientific_acceptance=False,continuation_authorized=False)


def v50_fit(api,plan,slot,ledger):
    import inspect
    from brax.training import distribution
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==V50_SCHEMA and plan["training_authorized"]
         and plan["runtime_authorized"] and plan["matched_eval_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(v50_run_contract()),"V50_FIT_AUTH")
    jax,xp,ser=api["jax"],api["jp"],api["serialization"];host=jax.device_get
    cp_ppo.verify_stock(api["ppo_raw"])
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",api["networks"])):
        path=Path(inspect.getfile(mod)).resolve();pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},"V50_DEP_PIN")
    nets,base_parts=pre.typed_parent(api,plan);norm=base_parts[0]
    frozen=terrain.sha(ser.to_bytes(base_parts))
    native,env,ns=v43_environment(api,plan)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    need(terrain.sha(terrain.canonical(inv))==INV_SHA and int(native._config.episode_length)==1000,"V50_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    terrain.record(slot/"constants.json",dict(default=np.asarray(native._default_pose).tolist(),
                    caps=np.asarray(native._lm2_caps).tolist(),
                    acaps=np.asarray(native._lm2_act_caps).tolist(),
                    alim=np.asarray(native._lm2_act_limited).tolist()))
    lo,hi=coordinated_bounds(plan)
    need(plan["action_bounds"]==dict(lower=lo.tolist(),upper=hi.tolist()),"V50_BOUNDS_PIN")
    arm_ref=v50_arm_ref_action(plan)
    k=v50_kernels(api,native,env,ns,nets,base_parts,lo,hi,arm_ref)
    initkey=jax.random.PRNGKey(26021421);key,sub=jax.random.split(initkey)
    params=v50_init(jax,xp,sub,base_parts[1]);opt=k["tx"].init(params)
    need(int(host(cp_ppo.adam_counter(api,opt)))==0,"V50_FRESH_ADAM")
    terrain.record(slot/"typed_restore.json",dict(verified=True,base_policy_sha256=a.R38_POLICY_SHA256,
        base_fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
        parent_typed_digest=frozen,adam=0,optimizer_updates=0))
    def reset(n,key):
        draw=lambda q:k["reset"](jax.random.split(q,n))
        s=v50_mix_resets(jax,xp,draw,key) if n==V50_LANES else draw(key)
        need(np.all(host(s.info["lm2_valid"])==1) and np.all(host(s.info["steps"])==0)
             and np.all(host(s.info["lm2_command_id"])==0) and np.all(host(s.info["last_act"])==0)
             and np.all(host(s.info["last_last_act"])==0)
             and all(np.all(host(s.info[g])==1) for g in pre.GATES),"V50_RESET")
        abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
        if n==8192:
            pose=np.asarray(host(s.info["lm2_pose_seed"]))
            need(0<pose.sum()<=V50_POSE_FRACTION_MAX*V50_LANES,"V50_RESET_EXPOSURE")
        return s,xp.zeros((n,),xp.float32)
    def first_prestate(s,data):
        terrain.exact(jax,np,s.obs,{k_:x[:,0] for k_,x in data["obs"].items()},"V50_ACTUAL_PRESTATE")
    def gradients(p,batch):
        g,m,gn,finite,ch=k["gradient"](p,batch)
        return g,{key_:float(x) for key_,x in host(m).items()},float(host(gn)),bool(host(finite)),np.asarray(host(ch))
    # Lifecycle identity, actual wrapper time limit + restoration and 0 Adam.
    key,rk,ck=jax.random.split(key,3);state,st=reset(4,rk)
    idx=ledger.begin("lifecycle",0);_,_,data=k["lifecycle"](params,state,st,ck)
    first_prestate(state,data)
    good,rec=v50_archive_collection(api,k,params,slot,idx,"lifecycle",data,0.,0.)
    ledger.end(idx,good,rec);need(good,"V50_LIFECYCLE_GATE")
    del data,state,st
    key,rk,ck,pk=jax.random.split(key,4);state,st=reset(8192,rk)
    idx=ledger.begin("preflight",0);warm,warm_st,data=k["collect"](params,state,st,ck)
    first_prestate(state,data)
    m={key_:np.asarray(x,np.float32) for key_,x in data["m"].items()}
    lp,finite=host(k["lp_check"](params,data))
    need(v50_reduce(m,8192,32)[0] and bool(finite) and float(lp)<=2e-4,"V50_PREFLIGHT_TRANSITION")
    ids=jax.random.permutation(pk,xp.arange(8192))[:1024]
    slim=coord_loss_data(data);batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    grads,metrics,gn,finite,channels=gradients(params,batch)
    probe=dict(metrics=metrics,grad_norm=gn,finite=finite,channels=channels.tolist(),
               adam=int(host(cp_ppo.adam_counter(api,opt))),
               normalizer_count=int(host(norm.count)),gae=cp_v4.gae_probe(api),
               gradient_lanes=np.asarray(host(ids)).tolist())
    good,rec=v50_archive_collection(api,k,params,slot,idx,"preflight",data,0.,0.,probe)
    ledger.end(idx,good,rec);need(good,"V50_PREFLIGHT_GRADIENT")
    need(terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(cp_ppo.adam_counter(api,opt)))==0,
         "V50_PREFLIGHT_FROZEN")
    for i in range(2):
        row=v50_schedule()[i];res=json.loads(train.evpath(slot,i,"result").read_bytes())
        need(res["ok"] and res["dispatch"]==terrain.receipt(train.evpath(slot,i,"dispatch"))
             and v50_collection_replay(slot,row,res["report"]),"V50_PREFLIGHT_REPLAY")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")))
    print("LM2_V50_STAGE2_PREFLIGHT_PASS",flush=True)
    del data,slim,batch,grads,state,st,m
    # Fresh independent pilot stream. Preflight samples never enter Adam.
    key,rk=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED));state,st=reset(8192,rk)
    state=v50_stagger(jax,xp,state,warm);st=v50_stagger(jax,xp,st,warm_st);del warm,warm_st
    clocks=np.asarray(host(state.info["steps"]));clocks=np.where(np.asarray(host(state.done))!=0,0,clocks)
    need(np.all(clocks[:V50_LANES//2]==0) and np.mean(clocks[V50_LANES//2:]==32)>.9,"V50_STAGGER_CLOCK")
    adam=0;lr=V50_INITIAL_LR;curriculum=(V50_BETA_INIT,0);beta=V50_BETA_INIT
    selector=cp_checkpoints.BestFinal(slot,COORD_VAL_SEEDS,COORD_TEST_SEEDS,V50_ROLLOUTS)
    eval_api=v50_eval_api(api,plan,nets,base_parts,lo,hi)
    # Zero-SGD attribution screen on validation seeds, before any learning.
    diag=[]
    for db,dv in V50_DIAGNOSTICS:
        probe_params=v50_with(xp,params,db,dv)["policy"];digest=terrain.sha(coord_actor_bytes(api,probe_params))
        review=coord_run_eval(api,slot,ledger,v50_schedule()[ledger.index],["R38","CANDIDATE"],
                    dict(R38=probe_params,CANDIDATE=probe_params),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        rows=review["rows"]["CANDIDATE"];diag.append(rows)
        print("LM2_V50_DIAGNOSTIC beta",db,"view",dv,"survived",sum(r["survived"] for r in rows),
              "retained",review["tracking"]["CANDIDATE"],flush=True)
    view=v50_choose_view(diag);print("LM2_V50_VIEW",view,flush=True)
    for rollout in range(1,V50_ROLLOUTS+1):
        key,ck=jax.random.split(key)
        params=v50_with(xp,params,beta,view)
        idx=ledger.begin("collect",rollout);prestate=state;state,st,data=k["collect"](params,state,st,ck)
        first_prestate(prestate,data);del prestate
        good,rec=v50_archive_collection(api,k,params,slot,idx,"collect",data,beta,view)
        ledger.end(idx,good,rec);need(good,"V50_COLLECTION")
        slim=coord_loss_data(data);del data
        for p in range(V50_PASSES):
            key,pk=jax.random.split(key)
            ids=jax.random.permutation(pk,xp.arange(8192,dtype=xp.int32)).reshape(V50_MINIBATCHES,1024)
            need(cp_archive.permutation_ok(np.asarray(host(ids))),"V50_PERMUTATION")
            vals=[];soft=False
            for minibatch in range(V50_MINIBATCHES):
                batch=jax.tree_util.tree_map(lambda x:x[ids[minibatch]],slim)
                grads,m,gn,finite,_=gradients(params,batch)
                action,used=v50_decision(m,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(m,gn,finite,lr);raise RuntimeError("V50_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(m,gn,finite,lr);soft=True;break
                vals.append(m["diagnostic_approx_kl"])
                nxt,mean=v50_after_update(used,vals,minibatch==V50_MINIBATCHES-1)
                idx=ledger.begin("sgd",rollout,p,minibatch)
                p_next,opt_next,count,ok=k["update"](params,opt,grads,xp.asarray(used,xp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=m,gradient_finite=finite,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V50_ADAM");params,opt,adam,lr=p_next,opt_next,count,nxt
            if soft:break
        del slim,batch,grads
        need(adam>0 and terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(norm.count))==a.R38_NORMALIZER_COUNT,
             "V50_FROZEN_AFTER_ROLLOUT")
        if rollout%V50_VALIDATE_EVERY:continue
        row=v50_schedule()[ledger.index]
        digest=terrain.sha(coord_actor_bytes(api,params["policy"]))
        review=coord_run_eval(api,slot,ledger,row,["R38","CANDIDATE"],
                    dict(R38=params["policy"],CANDIDATE=params["policy"]),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        rows=review["rows"]["CANDIDATE"]
        if beta>=V50_BEST_MIN_BETA or rollout==V50_ROLLOUTS:
            selector.observe(rollout,rows,lambda r:v50_write_snapshot(api,slot,r,params,opt,adam,lr,key))
        print("LM2_V50_STAGE2_ROLLOUT",rollout,f"/{V50_ROLLOUTS}","adam",adam,"lr",lr,"beta",beta,
              "survived",sum(r["survived"] for r in rows),"retained",review["tracking"]["CANDIDATE"],flush=True)
        curriculum=v50_next_beta(curriculum,rows);beta=curriculum[0]
    del state,st
    led,detail=v50_ledger_replay(slot)
    need(ledger.index==len(v50_schedule())-1 and led["accounting_verified"] and
         led["charged_controls"]==V50_PHYSICAL-3072 and led["training_transitions"]==V50_TRANSITIONS and
         led["optimizer_updates"]==adam and led["skipped_optimizer_slots"]+adam==V50_ATTEMPTS,"V50_CORE_COMPLETE")
    best,final=v50_best_final(slot,detail)
    need(best==selector.best and final==selector.final and best is not None and final is not None,"V50_BEST_FINAL")
    roles=coord_selected_roles(best,final)
    terrain.record(slot/"core_complete.json",dict(status="PPO_CORE_COMPLETE",ledger=led,checkpoints=[best,final],
                   continuation_authorized=False))
    terrain.record(slot/"best_final.json",roles)
    modes=["R38"]+list(dict.fromkeys(roles["roles"].values()))
    actors={"R38":params["policy"]}
    for cp in (best,final):
        if cp["label"] in modes:
            raw=terrain.read_pinned(slot/cp["policy"]["name"],cp["policy"])
            actors[cp["label"]]=ser.from_bytes(params["policy"],raw)
            need(terrain.sha(coord_actor_bytes(api,actors[cp["label"]]))==cp["policy"]["sha256"],"V50_EVAL_TYPED_READ")
    coord_run_eval(api,slot,ledger,v50_schedule()[ledger.index],modes,actors,roles["policy_pins"],eval_api,roles["roles"])
    need(terrain.sha(ser.to_bytes(base_parts))==frozen,"V50_FINAL_FROZEN")
    return [best,final]


def v50_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=V50_SLOT,PHYSICAL=V50_PHYSICAL,ATTEMPTS=V50_ATTEMPTS,
        WATCHDOG=V50_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=v50_admission,Ledger=V50Ledger,replay_ledger=v50_replay_ledger,
        checkpoints=v50_checkpoints,review_summary=v50_review_summary)


def v50_worker(slot,token):
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":v50_fit}))
    return v.clone(train.worker,ns)(slot,token,route=v50_route())


# V5.1 STAGE2 continuation: warm start from the authenticated V50_80 policy and
# critic (fresh Adam, fresh ledger) at the final holding posture, stronger yaw
# guard, and a pre-registered 128-pair evaluation on never-used seeds.
V50_RUN_HEAD="6d5a8d11142d649c90d5c2a8f1f895b564113eae"
V50_RUN_TREE="9b9b4dd64c9c4c42a89de66520ff3ebdd85246ca"
V50_RUN_MANIFEST="60e8e3663ebdffe6e2b9ff26540ee11663759d5382402bca03dcc7e1ca301666"
V50_RUN_PLAN_SHA="9c19f429e3a55883b9a875687293e7b9935c6fcc7ad59944be8bac3531745b02"
V50_RUN_TERMINAL_SHA="ab6f60f6d557e724e8a4d989731a63d7ffd8ac9464aa0d5526d89c0dd67b55c2"
V50_RUN_TRAINING_SHA="5f195384776c8ebb66cc9c992d56e09ef6c5c56b8b071195978b19f2aec9d708"
V50_RUN_FINAL_SHA="d33f3ff6af30eb260b4174ed71b497244e7724588a6897c7753b6bbfc5fd65cf"
V50_RUN_FULLSTATE_SHA="8e841a8f4a7b6d09ce9978b47b3cbafdab90714c0c1a77dc85d6a90e4e9f95ba"

V51_SCHEMA="IARL_LM2_A_V51_STAGE2_CONTINUE_PPO_POPULATION_ONCE_1"
V51_SLOT=terrain.STORAGE/("iarl_lm2-a_v51_stage2_once_"+a.LM2_HOST_SHA256)
V51_CAP_RAD=V50_CAP_RAD
V51_STD_MIN=V50_STD_MIN
V51_STD_MAX=V50_STD_MAX
V51_BASE_WIDTHS=V50_BASE_WIDTHS
V51_ACTOR_WIDTHS=V50_ACTOR_WIDTHS
V51_CRITIC_WIDTHS=V50_CRITIC_WIDTHS
V51_ROLLOUTS=100
V51_PASSES=V50_PASSES
V51_MINIBATCHES=V50_MINIBATCHES
V51_VALIDATE_EVERY=5
V51_UPDATES_PER_ROLLOUT=V51_PASSES*V51_MINIBATCHES
V51_ATTEMPTS=V51_ROLLOUTS*V51_UPDATES_PER_ROLLOUT
V51_TRANSITIONS=V51_ROLLOUTS*cp_ppo.CAP
V51_VALIDATION_CONTROLS=V51_ROLLOUTS//V51_VALIDATE_EVERY*2048
V51_POPULATION_BATCHES=8
V51_POPULATION_SEEDS=tuple(tuple(range(26022001+16*k,26022017+16*k)) for k in range(V51_POPULATION_BATCHES))
V51_AFTER_CORE=3072*(1+V51_POPULATION_BATCHES)
V51_PHYSICAL=COORD_PREFLIGHT+V51_TRANSITIONS+V51_VALIDATION_CONTROLS+V51_AFTER_CORE
V51_WATCHDOG=9000
V51_INITIAL_LR=V50_INITIAL_LR
V51_CRITIC_LR=V50_CRITIC_LR
V51_GAMMA=V50_GAMMA
V51_GAE_LAMBDA=V50_GAE_LAMBDA
V51_VALUE_COEF=V50_VALUE_COEF
V51_ENTROPY_COST=V50_ENTROPY_COST
V51_REWARD_SCALING=V50_REWARD_SCALING
V51_BETA=.80
V51_VIEW=0.
V51_LANES=V50_LANES
V51_POSE_FRACTION_MAX=V50_POSE_FRACTION_MAX
V51_ARCHIVE_HALF=128
V51_ARCHIVE_LANES=2*V51_ARCHIVE_HALF
V51_HOLD_RAMP=V50_HOLD_RAMP
# V5.0 misses are yaw sway: tighten yaw 0.25 -> 0.18 rad/s, x/y unchanged.
V51_TRACK_SIGMA=(.15,.15,.18)
V51_POS_SIGMAS_M=V50_POS_SIGMAS_M
V51_TILT_SIGMAS_DEG=V50_TILT_SIGMAS_DEG
V51_REL_SIGMA_M=V50_REL_SIGMA_M
V51_HEIGHT_SIGMA_M=V50_HEIGHT_SIGMA_M
V51_WEIGHTS=dict(V50_WEIGHTS)
V51_SCALARS=V50_SCALARS
V51_GROUPS=V50_GROUPS
v51_cmd_ik_proximity=v50_cmd_ik_proximity
v51_feedforward=v50_feedforward
v51_drift=v50_drift
v51_arm_ref_action=v50_arm_ref_action
v51_action=v50_action
v51_actor=v50_actor
v51_with=v50_with
v51_mix_resets=v50_mix_resets
v51_stagger=v50_stagger
v51_valid_lr=v50_valid_lr
v51_after_update=v50_after_update
v51_decision=v50_decision


def retained_v50(slot=None):
    """Authenticate consumed 5053-file V5.0-STAGE2 PPO slot before V5.1 plan/run."""
    slot=V50_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V51_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==5053 and all(f.is_file() and not f.is_symlink() for f in files),"V51_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==V50_RUN_MANIFEST
         and manifest["plan.json"]["sha256"]==V50_RUN_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==V50_RUN_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==V50_RUN_TRAINING_SHA,"V51_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    t=json.loads((slot/"terminal.json").read_bytes())
    tr_rep=json.loads((slot/"training.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    claim=json.loads((slot/"claim.json").read_bytes());worker=json.loads((slot/"worker_claim.json").read_bytes())
    ledger,_=v50_ledger_replay(slot)
    cps=v50_checkpoints(slot)
    rev=v50_review_summary(slot)
    need(plan["source"]==dict(head=V50_RUN_HEAD,tree=V50_RUN_TREE)
         and plan["schema"]==V50_SCHEMA
         and terrain.canonical(plan["training"])==terrain.canonical(v50_run_contract())
         and claim["plan_sha256"]==worker["plan_sha256"]==t["plan_sha256"]==V50_RUN_PLAN_SHA
         and t["status"]=="COMPLETE_TRAINING" and t["worker_rc"]==0 and t["error"] is None
         and not t["scientific_acceptance"] and t["parent_selected"] is None
         and not t["matched_eval_authorized"]
         and all(t[k]==v_ for k,v_ in ledger.items())
         and ledger["complete"] and ledger["accounting_verified"]
         and ledger["charged_controls"]==V50_PHYSICAL
         and ledger["training_transitions"]==V50_TRANSITIONS
         and ledger["optimizer_attempts"]==ledger["optimizer_updates"]==V50_ATTEMPTS
         and ledger["skipped_optimizer_slots"]==ledger["soft_stops"]==0
         and ledger["hard_gradient_stop"] is None
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"])
         and tr_rep["ledger"]==ledger and tr_rep["checkpoints"]==cps and tr_rep["pilot_review"]==rev
         and [c["label"] for c in cps]==["V50_80","V50_80"]
         and cps[0]["policy"]["sha256"]==V50_RUN_FINAL_SHA
         and cps[1]["policy"]["sha256"]==V50_RUN_FINAL_SHA
         and rev["roles"]=={"BEST":"V50_80","FINAL":"V50_80"}
         and rev["disposition"]=="HOLD_C1"
         and rev["tracking"]=={"R38":16,"V50_80":11}
         and not rev["scientific_acceptance"] and not rev["continuation_authorized"],"V51_PRIOR_V50_LEDGER")
    need(cps[1]["fullstate"]["sha256"]==V50_RUN_FULLSTATE_SHA,"V51_PARENT_FULLSTATE")
    return dict(parent_checkpoint=cps[1],manifest_sha256=V50_RUN_MANIFEST,plan_sha256=V50_RUN_PLAN_SHA,
                terminal=manifest["terminal.json"],training=manifest["training.json"],
                ledger=ledger,roles=rev["roles"],policy_pins=dict(R38=a.R38_POLICY_SHA256,
                V50_80=V50_RUN_FINAL_SHA),
                disposition=rev["disposition"]),raw


def v51_restore(api,plan,template):
    """Policy and critic of V50_80 only. Adam moments and counters are not resumed."""
    ser=api["serialization"];cp=plan["prior_v50_stage2"]["parent_checkpoint"]
    need(cp["policy"]["sha256"]==V50_RUN_FINAL_SHA and cp["fullstate"]["sha256"]==V50_RUN_FULLSTATE_SHA
         and cp["ff_beta"]==V51_BETA and cp["arm_view"]==V51_VIEW,"V51_PARENT_PIN")
    raw=terrain.read_pinned(V50_SLOT/cp["fullstate"]["name"],cp["fullstate"])
    stored=ser.msgpack_restore(raw)["params"]
    params=api["jax"].tree_util.tree_map(api["jp"].asarray,ser.from_state_dict(template,stored))
    terrain.exact(api["jax"],np,stored,ser.to_state_dict(params),"V51_PARENT_TYPED")
    need(terrain.sha(coord_actor_bytes(api,params["policy"]))==V50_RUN_FINAL_SHA,"V51_PARENT_BYTES")
    return params


def v51_eval_replay(slot,row,report,jobs_of=coord_eval_jobs):
    """coord_eval_replay without requiring that frozen R38 itself never falls.
    A reference fall is evidence to report, not a technical fault.
    """
    modes=report["modes"]
    need(modes==(["R38","CANDIDATE"] if row["kind"]=="validation" else
                 ["R38"]+list(dict.fromkeys(report["roles"].values()))),"V51_EVAL_ORDER")
    if row["kind"]!="validation":
        roles=json.loads((slot/"best_final.json").read_bytes())
        need(report["roles"]==roles["roles"] and report["policy_pins"]==roles["policy_pins"],"V51_EVAL_ROLE_PIN")
    jobs=jobs_of(row,modes);plan=json.loads((slot/"plan.json").read_bytes());idx=row["index"];rows=[]
    need(set(report["policy_pins"])==set(modes) and report["policy_pins"]["R38"]==a.R38_POLICY_SHA256
         and len(report["traces"])==len(jobs) and len(report["resets"])==2,"V51_EVAL_TRACES")
    for job,rec in zip(jobs,report["traces"]):
        g=job["group"];rr=report["resets"][g];name=f"coord_eval_{idx:04d}_reset_{g}.npz"
        need(rr["name"]==name,"V51_EVAL_RESET_NAME")
        w=load_npz(slot/name,rr);validate_reset(w,job,plan["geometry"]["pose_target"])
        need(prior.digest_reset(w)==rr["digests"] and rec["reset_full_sha256"]==rr["full_sha256"],"V51_EVAL_RESET_PIN")
        name=f"coord_eval_{idx:04d}_trace_{job['index']:02d}.npz";need(rec["name"]==name,"V51_EVAL_TRACE_NAME")
        rows.extend(previous_eval.reduce_trace(load_npz(slot/name,rec),job,*read_constants(slot,plan)))
    review=coord_review(rows,modes)
    need(review==report["review"] and report["actual_dispatched_controls"]==512*len(jobs)
         and report["actual_dispatched_controls"]<=row["physical_controls"],"V51_EVAL_REPLAY")
    return bool(review["all_technical"])


def v51_jobs(row):
    """Same 16-pair job builder; population rows only replace the held-out seeds."""
    if row["kind"]!="population":return coord_eval_jobs
    return v.clone(coord_eval_jobs,dict(vars(sys.modules[__name__]),COORD_TEST_SEEDS=V51_POPULATION_SEEDS[row["batch"]]))


def v51_run_eval(api,slot,ledger,row,*args):
    jobs=v51_jobs(row)
    def replay_(slot,row,report):return v51_eval_replay(slot,row,report,jobs)
    return v.clone(coord_run_eval,dict(vars(sys.modules[__name__]),coord_eval_jobs=jobs,
                                       coord_eval_replay=replay_))(api,slot,ledger,row,*args)


def v51_population_review(reviews):
    """Pre-registered non-inferiority screen on 64 pose + 64 nominal fresh pairs.
    It supplements, and never replaces, the strict per-pair C1 gate. The latter
    compares single 32-control RMSE draws; permuting R38 against itself keeps
    only about 11/16, so equal quality cannot pass 16/16.
    """
    need(len(reviews)==V51_POPULATION_BATCHES,"V51_POPULATION_BATCHES")
    margin=np.asarray(a.TRACKING_ABS_MARGIN,np.float64);out={}
    for m in [k for k in reviews[0]["rows"] if k!="R38"]:
        cohorts={}
        for kind in ("pose","nominal"):
            pairs=[(x,y) for z in reviews for x,y in zip(z["rows"]["R38"],z["rows"][m]) if x["reset_kind"]==kind]
            n=len(pairs);both=[(x,y) for x,y in pairs if x["survived"] and y["survived"]]
            hold=sum(bool(y["survived"] and y["c1_settled_controls"]>=16 and y["c1_settled_streak"]>=25) for _,y in pairs)
            fall=[sum(not p[i]["survived"] for p in pairs) for i in (0,1)]
            dif=np.asarray([np.asarray(y["metrics"]["tracking_rmse"])-np.asarray(x["metrics"]["tracking_rmse"]) for x,y in both],np.float64)
            need(n==8*V51_POPULATION_BATCHES,"V51_POPULATION_ROWS")
            if len(dif)>=2:
                mean=dif.mean(axis=0);upper=mean+1.96*dif.std(axis=0,ddof=1)/math.sqrt(len(dif))
            else:mean=upper=np.full(3,math.inf)
            checks=dict(falls=fall[1]<=fall[0]+1,hold=hold>=math.ceil(.8*n),
                        tracking=bool(len(dif)>=.9*n and np.all(upper<=margin)))
            cohorts[kind]=dict(pairs=n,falls_r38=fall[0],falls_candidate=fall[1],hold_passes=hold,
                paired_survivors=len(both),mean_difference=[round(float(q),6) for q in mean] if len(dif)>=2 else None,
                upper95_difference=[round(float(q),6) for q in upper] if len(dif)>=2 else None,
                strict_pairs_retained=sum(bool(y["tracking_pass"]) for _,y in pairs),checks=checks,passed=all(checks.values()))
        out[m]=dict(cohorts=cohorts,passed=all(c["passed"] for c in cohorts.values()))
    return dict(by_mode=out,margin=margin.tolist(),replaces_strict_c1=False,scientific_acceptance=False)


def v51_reward(xp,error,tilt,tracking2,orientation,posture_lr,cmd_ik_lr,rel_error,height_diff,
               torso_vz,torso_wxy2,foot_dvz_lr,base_action,action,previous_action,
               force,caps,lo,hi,streak,preclock,valid,terminal):
    """Symmetric bimanual C1 acquisition + zero-lag IK command guidance + retention drift guard.
    Replaces V2 delta on top of original LM2 native reward. Positive sum <= 0.06/control.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==posture_lr.shape==cmd_ik_lr.shape==foot_dvz_lr.shape==shape+(2,)
         and tracking2.shape==shape+(3,)
         and all(x.shape==shape+(29,) for x in (base_action,action,previous_action,force))
         and caps.shape==lo.shape==hi.shape==(29,)
         and all(x.shape==shape for x in (orientation,rel_error,height_diff,torso_vz,torso_wxy2,
                                          streak,preclock,valid,terminal)),"V51_REWARD_SHAPE")
    p=.5/(1.+(error/V51_POS_SIGMAS_M[0])**2)+.5/(1.+(error/V51_POS_SIGMAS_M[1])**2)
    t=(.5/(1.+(tilt/math.radians(V51_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1.+(tilt/math.radians(V51_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*t+.5*p*t
    sig2=xp.asarray(V51_TRACK_SIGMA,dtype=error.dtype)**2
    scaled_tr=tracking2/sig2
    track=xp.exp(-xp.mean(scaled_tr,axis=-1))
    gate=xp.all((error<=.15)&(tilt<=math.radians(30.)),axis=-1)
    next_streak=xp.where(valid & ~terminal & gate,xp.where(preclock==0,0,streak)+1,0)
    bi=lambda x:.65*xp.mean(x,axis=-1)+.35*xp.min(x,axis=-1)
    arm_guide=.5*xp.clip(bi(posture_lr),0.,1.)+.5*xp.clip(bi(cmd_ik_lr),0.,1.)
    geom=.5/(1.+(rel_error/V51_REL_SIGMA_M)**2)+.5/(1.+(height_diff/V51_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*xp.clip(orientation,0.,1.)+.40*arm_guide+.25*geom)*track
    torso_stab=xp.exp(-2.*torso_vz**2-.5*torso_wxy2)
    foot_stab=xp.exp(-5.*xp.mean(foot_dvz_lr**2,axis=-1))
    stability=(.5*torso_stab+.5*foot_stab)*track
    rate=xp.where((preclock==0)[...,None],0.,.5*(action-previous_action))
    residual=.5*(action-base_action)
    excess=xp.maximum(xp.maximum(lo-action,action-hi),0.)
    normalized_force=xp.abs(force)/caps
    drift=v51_drift(xp,scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2])
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=xp.clip(next_streak/V51_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=xp.mean(residual[...,:15]**2,axis=-1),
             arm_residual=xp.mean(residual[...,15:]**2,axis=-1),
             target_rate=xp.sum(rate**2,axis=-1),
             torque_reserve=xp.mean(xp.maximum(normalized_force-.8,0.)**2,axis=-1),
             target_excess=xp.sum(excess**2,axis=-1))
    parts={k:xp.where(valid & (~terminal if w>0 else True),a.DT*w*raw[k],0.)
           for k,w in V51_WEIGHTS.items()}
    return parts,next_streak


def v51_run_contract():
    c=v50_run_contract()
    for k in ("consumed_v45_coord","diagnostics","curriculum","preflight"):c.pop(k)
    c.update(schema=V51_SCHEMA,
        parent=dict(kind="V50_80_policy_and_critic",policy_sha256=V50_RUN_FINAL_SHA,fullstate_sha256=V50_RUN_FULLSTATE_SHA,
            frozen_reference_r38=a.R38_POLICY_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,adam="fresh",
            authorized_by="owner_direction_2026_12_27"),
        consumed_v50_stage2=dict(head=V50_RUN_HEAD,tree=V50_RUN_TREE,manifest_sha256=V50_RUN_MANIFEST,
            plan_sha256=V50_RUN_PLAN_SHA,terminal_sha256=V50_RUN_TERMINAL_SHA,training_sha256=V50_RUN_TRAINING_SHA,
            disposition="HOLD_C1"),
        preflight=dict(controls_cap=COORD_PREFLIGHT,optimizer_updates=0),
        posture=dict(beta=V51_BETA,arm_view=V51_VIEW,fixed=True),
        reward=dict(c["reward"],tracking_sigma=list(V51_TRACK_SIGMA)),
        trace_archive=dict(population_lanes=V51_LANES,archived_lanes=V51_ARCHIVE_LANES,
            selection="first_and_last_128",preflight_full=True,population_array_digests=True),
        pilot=dict(c["pilot"],rollouts=V51_ROLLOUTS,passes_per_rollout=V51_PASSES,
            validation_every_rollouts=V51_VALIDATE_EVERY,training_transitions=V51_TRANSITIONS,
            optimizer_attempt_cap=V51_ATTEMPTS,validation_controls_cap=V51_VALIDATION_CONTROLS),
        population=dict(seeds=[list(q) for q in V51_POPULATION_SEEDS],pairs_per_cohort=8*V51_POPULATION_BATCHES,
            controls_cap=3072*V51_POPULATION_BATCHES,
            criteria=dict(falls="candidate<=r38+1",hold_fraction=.8,upper95_mean_tracking_difference=list(a.TRACKING_ABS_MARGIN)),
            replaces_strict_c1=False),
        native_controls_authorized=V51_PHYSICAL,optimizer_updates_authorized=V51_ATTEMPTS,
        watchdog_seconds=V51_WATCHDOG)
    return c


def v51_admission(host_path,head):
    current=source_check(head,"stage2_v51")
    proof,oldraw=retained_v50()
    oldsource=dict(head=V50_RUN_HEAD,tree=V50_RUN_TREE)
    prior_plan,raw,files,env=v.clone(v50_admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==V50_RUN_HEAD and p=="stage2_v50" else None))(
                    host_path,V50_RUN_HEAD)
    need(terrain.canonical(prior_plan)==oldraw
         and terrain.sha(oldraw)==V50_RUN_PLAN_SHA,"V51_PRIOR_V50_PLAN_PIN")
    plan=dict(prior_plan,source=current,schema=V51_SCHEMA,
              prior_v50_stage2=proof,prior_v50_plan_sha256=V50_RUN_PLAN_SHA,
              training=v51_run_contract(),runtime_authorized=True,training_authorized=True,
              matched_eval_authorized=True,continuation_authorized=False,
              scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def v51_schedule():
    def row(kind,r,controls=0,p=None,m=None):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=int(kind=="sgd"),
                    pass_id=p,minibatch=m)
    rows=[row("lifecycle",0,256),row("preflight",0,262144)]
    for r in range(1,V51_ROLLOUTS+1):
        rows.append(row("collect",r,262144))
        rows.extend(row("sgd",r,p=p,m=m) for p in range(V51_PASSES) for m in range(V51_MINIBATCHES))
        if r%V51_VALIDATE_EVERY==0:rows.append(row("validation",r,2048))
    rows.append(row("matched",V51_ROLLOUTS,3072))
    rows.extend(dict(row("population",V51_ROLLOUTS,3072),batch=k) for k in range(V51_POPULATION_BATCHES))
    return [dict(index=i,**row) for i,row in enumerate(rows)]


_v51_ns=dict(vars(cp_kl),INITIAL_LR=V51_INITIAL_LR,MIN_LR=V50_MIN_LR,
             valid_lr=v51_valid_lr,after_update=v51_after_update,
             schedule=v51_schedule,decision=v51_decision,
             PHYSICAL=V51_PHYSICAL,ATTEMPTS=V51_ATTEMPTS,
             obj=SimpleNamespace(ROLLOUTS=V51_ROLLOUTS))
_v51_ns["stop_record"]=v.clone(cp_kl.stop_record,_v51_ns)
class V51Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,v51_schedule())
        need(not cp_kl.hard_path(slot).exists(),"V51_LEDGER_EXISTS")
    soft_stop=v.clone(cp_kl.Ledger.soft_stop,_v51_ns)
    hard_stop=v.clone(cp_kl.Ledger.hard_stop,_v51_ns)


def v51_kernels(api,native,env,wrap_ns,nets,base_parts,lo,hi,arm_ref_action):
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    norm,base_actor,_=base_parts
    default=xp.asarray(native._default_pose)
    caps=xp.max(xp.abs(native._lm2_caps),axis=-1)
    arm_ref=xp.asarray(arm_ref_action,xp.float32)
    dist=nets.parametric_action_distribution
    def base(obs):
        return jax.lax.stop_gradient(dist.mode(nets.policy_network.apply(norm,base_actor,obs)))
    actor=lambda p,obs:v51_actor(xp,nets.policy_network.apply,p,obs,norm)
    l,h=xp.asarray(lo),xp.asarray(hi)
    cap=xp.asarray(V51_CAP_RAD,xp.float32)
    boundary=v.clone(cp_ppo.boundary_audit,dict(vars(cp_ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=wrap_ns["TERMINAL_FIELDS"])))
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    def collector(n,t,lifecycle=False):
        @jax.jit
        def collect(params,state,streak,key):
            def tick(carry,_):
                s,old_streak,k=carry;k,sub=jax.random.split(k)
                prev_done=s.done!=0
                clock=xp.where(prev_done,0,s.info["steps"]).astype(xp.float32)
                old_streak=xp.where(prev_done,0,old_streak)
                prev=s.info["last_act"];old_foot=s.data.sensordata[:,native._foot_linvel_sensor_adr][:,:,2]
                raw=base(s.obs);ba=v51_feedforward(xp,raw,arm_ref,params["policy"]["ff_beta"]);mu,ls=actor(params["policy"],s.obs)
                z=mu if lifecycle else mu+xp.exp(ls)*jax.random.normal(sub,mu.shape,mu.dtype)
                lp=residual_log_prob(xp,z,mu,ls)
                act=v51_action(xp,ba,xp.tanh(z),l,h,params["policy"]["ff_beta"])
                post=env.step(s,act);i=post.info
                err=xp.stack([i["lm2_left_error"],i["lm2_right_error"]],-1)
                tilt=xp.stack([i["lm2_left_tilt"],i["lm2_right_tilt"]],-1)
                tr=xp.stack([post.metrics["terrain_tracking_"+k_+"2"] for k_ in ("x","y","yaw")],-1)
                posture=xp.stack([i["lm2_v2_left_posture"],i["lm2_v2_right_posture"]],-1)
                cmd_ik=v51_cmd_ik_proximity(xp,act,arm_ref)
                foot_dvz=i["coord_foot_z"]-old_foot
                valid=(i["lm2_valid"]==1)&(i["terrain_valid"]==1)
                term=i["lm2_terminal"]==1
                force=i["coord_force"]
                parts,st=v51_reward(xp,err,tilt,tr,i["lm2_orientation"],posture,cmd_ik,
                                    i["v43_rel_error"],i["v43_height_diff"],
                                    i["coord_torso_vz"],i["coord_torso_wxy2"],foot_dvz,
                                    ba,act,prev,force,caps,l,h,old_streak,clock,valid,term)
                reward=i["lm2_native_reward"]+sum(parts.values())
                excess=lambda u:xp.maximum(xp.maximum(l-u,u-h),0.)
                rate=xp.where((clock==0)[:,None],0.,.5*(act-prev))
                res_rad=.5*(act-ba)
                m={k_:(1-post.done if k_=="discount" else i[k_]) for k_ in pre.MASKS}
                m.update(clock=clock,previous_streak=old_streak,streak=st,
                    error_l=err[:,0],error_r=err[:,1],tilt_l=tilt[:,0],tilt_r=tilt[:,1],
                    tracking_x2=tr[:,0],tracking_y2=tr[:,1],tracking_yaw2=tr[:,2],
                    orientation=i["lm2_orientation"],posture_l=posture[:,0],posture_r=posture[:,1],
                    cmd_ik_l=cmd_ik[:,0],cmd_ik_r=cmd_ik[:,1],
                    rel_error=i["v43_rel_error"],height_diff=i["v43_height_diff"],
                    native_reward=i["lm2_native_reward"],reward=reward,
                    torso_vz=i["coord_torso_vz"],torso_wxy2=i["coord_torso_wxy2"],
                    foot_dvz_l=foot_dvz[:,0],foot_dvz_r=foot_dvz[:,1],
                    joint_excess=post.metrics["terrain_joint_excess"],ctrl_excess=post.metrics["terrain_ctrl_excess"],
                    map_excess_increase=xp.max(xp.maximum(excess(act)-excess(ba),0.),-1),
                    target_error=xp.max(xp.abs(i["coord_target"]-(default+.5*act)),-1),
                    history_error=xp.maximum(xp.max(xp.abs(i["coord_current"]-act),-1),
                                            xp.max(xp.abs(i["coord_previous"]-prev),-1)),
                    base_identity_error=xp.max(xp.abs(v51_action(xp,ba,xp.concatenate((ba[:,:15],xp.zeros_like(ba[:,15:])),-1),l,h,params["policy"]["ff_beta"])-ba),-1),
                    residual_cap_excess=xp.max(xp.maximum(xp.abs(res_rad)-cap,0.),-1),
                    lower_residual_mse=xp.mean(res_rad[:,:15]**2,-1),
                    arm_residual_mse=xp.mean(res_rad[:,15:]**2,-1),
                    rate_sum=xp.sum(rate**2,-1),
                    reserve_mse=xp.mean(xp.maximum(xp.abs(force)/caps-.8,0.)**2,-1),
                    target_excess_sum=xp.sum(excess(act)**2,-1),log_prob=lp,
                    valid_boundary=boundary(jax,xp,s,post) if lifecycle else xp.ones_like(reward),
                    base_action_max=xp.max(xp.abs(ba),-1),residual_action_max=xp.max(xp.abs(act),-1))
                m.update({"part_"+k_:x for k_,x in parts.items()})
                m={k_:xp.asarray(x,xp.float32) for k_,x in m.items()}
                row=dict(obs=s.obs,next_obs=post.obs,z=z,old_lp=lp,m=m,
                         sample=dict(raw=raw[:16],base=ba[:16],effective=act[:16],previous=prev[:16],force=force[:16],
                                     mu=mu[:16],log_std=ls[:16],z=z[:16]))
                return (post,st,k),row
            (state,streak,_),trace=jax.lax.scan(tick,(state,streak,key),None,length=t)
            return state,streak,jax.tree_util.tree_map(lambda x:xp.swapaxes(x,0,1),trace)
        return collect
    @jax.jit
    def lp_check(params,data):
        mu,ls=actor(params["policy"],data["obs"])
        lp=residual_log_prob(xp,data["z"],mu,ls)
        return xp.max(xp.abs(lp-data["old_lp"])),b.finite_tree(jax,xp,(data,lp))
    def objective(params,batch):
        baseline=coord_critic(xp,params["value"],batch["obs"],norm)
        bootstrap=coord_critic(xp,params["value"],{k_:x[:,-1] for k_,x in batch["next_obs"].items()},norm)
        tr=batch["truncation"];term=(1-batch["discount"])*(1-tr)
        vs,adv=api["losses"].compute_gae(truncation=tr.T,termination=term.T,
            rewards=(V51_REWARD_SCALING*batch["reward"]).T,values=baseline.T,
            bootstrap_value=bootstrap,lambda_=V51_GAE_LAMBDA,discount=V51_GAMMA)
        vs=jax.lax.stop_gradient(vs.T);adv=jax.lax.stop_gradient(adv.T)
        adv=(adv-xp.mean(adv))/(xp.std(adv)+1e-8)
        mu,ls=actor(params["policy"],batch["obs"])
        lp=residual_log_prob(xp,batch["z"],mu,ls)
        logratio=lp-batch["old_lp"];ratio=xp.exp(logratio)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,.8,1.2)*adv))
        vl=V51_VALUE_COEF*xp.mean((baseline-vs)**2)
        ent=xp.mean(v43_entropy(xp,ls))
        el=-V51_ENTROPY_COST*ent
        total=pl+vl+el
        return total,dict(loss=total,policy_loss=pl,value_loss=vl,
            entropy=ent,entropy_loss=el,
            diagnostic_approx_kl=xp.mean(xp.expm1(logratio)-logratio),
            diagnostic_clip_fraction=xp.mean(xp.abs(ratio-1.)>.2),
            log_std_min=xp.min(ls),log_std_max=xp.max(ls))
    @jax.jit
    def gradient(params,batch):
        (loss,m),grads=jax.value_and_grad(objective,has_aux=True)(params,batch)
        gn=ox.global_norm(grads)
        head=grads["policy"]["layers"]["2"];low=grads["policy"]["base"]["params"]["hidden_3"]
        channels=xp.concatenate((xp.sqrt(xp.sum(low["kernel"]**2,axis=0)+low["bias"]**2)[:15],
                                 xp.sqrt(xp.sum(head["w"]**2,axis=0)+head["b"]**2)))
        return grads,m,gn,b.finite_tree(jax,xp,(loss,m,grads,gn)),channels
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        val_lr=xp.maximum(lr,xp.asarray(V51_CRITIC_LR,xp.float32))
        scaled=dict(policy=jax.tree_util.tree_map(lambda x:-lr*x,delta["policy"]),
                    value=jax.tree_util.tree_map(lambda x:-val_lr*x,delta["value"]))
        p=ox.apply_updates(params,scaled)
        p=dict(p,policy=dict(p["policy"],log_std=xp.clip(p["policy"]["log_std"],
               math.log(V51_STD_MIN),math.log(V51_STD_MAX))))
        return p,nxt,cp_ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(scaled,p,nxt))
    return dict(base=base,reset=jax.jit(env.reset),collect=collector(8192,32),
                lifecycle=collector(4,64,True),tx=tx,gradient=gradient,update=update,lp_check=lp_check)


def v51_reduce(m,n,t):
    need(set(m)==set(V51_SCALARS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"V51_TRACE_SCHEMA")
    summary=cp_ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    clock=m["clock"];st=m["streak"];prior_=m["previous_streak"]
    term=m["lm2_terminal"]==1;valid=m["lm2_valid"]==1
    err=np.stack([m["error_l"],m["error_r"]],-1);tilt=np.stack([m["tilt_l"],m["tilt_r"]],-1)
    tracking=np.stack([m["tracking_x2"],m["tracking_y2"],m["tracking_yaw2"]],-1)
    posture=np.stack([m["posture_l"],m["posture_r"]],-1)
    cmd_ik=np.stack([m["cmd_ik_l"],m["cmd_ik_r"]],-1)
    foot_dvz=np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1)
    p=.5/(1+(err/V51_POS_SIGMAS_M[0])**2)+.5/(1+(err/V51_POS_SIGMAS_M[1])**2)
    q=(.5/(1+(tilt/math.radians(V51_TILT_SIGMAS_DEG[0]))**2)
       +.5/(1+(tilt/math.radians(V51_TILT_SIGMAS_DEG[1]))**2))
    quality=.25*p+.25*q+.5*p*q
    sig2=np.asarray(V51_TRACK_SIGMA,np.float32)**2
    scaled_tr=tracking/sig2
    track=np.exp(-np.mean(scaled_tr,axis=-1))
    gate=np.all((err<=.15)&(tilt<=math.radians(30.)),axis=-1)
    want=np.where(valid&~term&gate,np.where(clock==0,0,prior_)+1,0)
    bi=lambda x:.65*np.mean(x,-1)+.35*np.min(x,-1)
    arm_guide=.5*np.clip(bi(posture),0.,1.)+.5*np.clip(bi(cmd_ik),0.,1.)
    geom=.5/(1+(m["rel_error"]/V51_REL_SIGMA_M)**2)+.5/(1+(m["height_diff"]/V51_HEIGHT_SIGMA_M)**2)
    pose_align=(.35*np.clip(m["orientation"],0.,1.)+.40*arm_guide+.25*geom)*track
    stability=(.5*np.exp(-2.*m["torso_vz"]**2-.5*m["torso_wxy2"])
               +.5*np.exp(-5.*np.mean(foot_dvz**2,-1)))*track
    drift=v51_drift(np,scaled_tr[...,0]+scaled_tr[...,1]+.5*scaled_tr[...,2])
    raw=dict(bilateral=bi(quality)*track,
             pose_align=pose_align,
             hold=np.clip(want/V51_HOLD_RAMP,0.,1.)*track,
             stability=stability,
             tracking_drift=drift,
             lower_residual=m["lower_residual_mse"],
             arm_residual=m["arm_residual_mse"],
             target_rate=m["rate_sum"],
             torque_reserve=m["reserve_mse"],
             target_excess=m["target_excess_sum"])
    ok=summary["all_valid"] and np.all(m["lm2_command_id"]==0) and np.all(m["valid_boundary"]==1)
    ok &= bool(np.all((clock>=0)&(clock<64)&(clock==np.floor(clock))) and np.all((prior_>=0)&(prior_<=clock))
        and np.all(st==want) and np.all((clock!=0)|(prior_==0)) and np.all((clock!=0)|(m["rate_sum"]==0))
        and np.all(err>=0) and np.all((tilt>=0)&(tilt<=math.pi+1e-6)) and np.all(tracking>=0)
        and np.all((m["orientation"]>=0)&(m["orientation"]<=1.000001))
        and np.all((posture>=0)&(posture<=1.000001))
        and np.all((cmd_ik>=0)&(cmd_ik<=1.000001))
        and np.all(m["rel_error"]>=0) and np.all(m["height_diff"]>=0))
    if t>1:
        done=m["discount"][:,:-1]==0
        ok &= bool(np.all(clock[:,1:]==np.where(done,0,clock[:,:-1]+1))
                   and np.all(prior_[:,1:]==np.where(done,0,st[:,:-1])))
    expected={k:np.where(valid&(~term if w>0 else True),a.DT*w*raw[k],0.) for k,w in V51_WEIGHTS.items()}
    ok &= all(np.all(raw[k]>=0) and np.allclose(m["part_"+k],x,rtol=0,atol=2e-6) for k,x in expected.items())
    pos=sum(m["part_"+k] for k,w in V51_WEIGHTS.items() if w>0)
    ok &= bool(np.all(pos<=.060001) and np.allclose(m["reward"],m["native_reward"]+sum(m["part_"+k] for k in V51_WEIGHTS),rtol=0,atol=2e-6))
    ok &= all(np.all((m[k]>=0)&(m[k]<=2e-6)) for k in ("map_excess_increase","target_error","history_error",
                                                       "base_identity_error","residual_cap_excess"))
    ok &= bool(np.all(m["base_identity_error"]==0) and np.all(m["base_action_max"]<=1.000001)
               and np.all(m["residual_action_max"]<=1.000001) and np.all(m["torso_wxy2"]>=0))
    stats=dict(bilateral_gate_controls=int((gate&valid&~term).sum()),
               settled_gate_controls=int((gate&valid&~term&(clock>=32)).sum()),
               max_streak=int(st.max()),mean_reward=float(np.mean(m["reward"],dtype=np.float64)),
               mean_torso_vz2=float(np.mean(m["torso_vz"].astype(np.float64)**2)),
               mean_torso_wxy2=float(np.mean(m["torso_wxy2"],dtype=np.float64)),
               mean_foot_dvz2=[float(np.mean(m[k].astype(np.float64)**2)) for k in ("foot_dvz_l","foot_dvz_r")],
               max_target_excess=float(m["ctrl_excess"].max()),max_actual_joint_excess=float(m["joint_excess"].max()))
    return bool(ok),summary,stats


def v51_sample_ok(sample,m,lo,hi,caps,arm_ref_action,beta):
    n=min(16,m["clock"].shape[0]);t=m["clock"].shape[1]
    need(set(sample)=={"raw","base","effective","previous","force","mu","log_std","z"} and
         all(x.shape==(n,t,29) and x.dtype==np.float32 and np.isfinite(x).all() for x in sample.values()),"V51_SAMPLE")
    b0=sample["base"];act=sample["effective"];z=sample["z"]
    if not np.all((sample["log_std"]>=math.log(V51_STD_MIN)-1e-6)&(sample["log_std"]<=math.log(V51_STD_MAX)+1e-6)):
        return False
    ref=np.asarray(arm_ref_action,np.float32)
    if not np.allclose(v51_feedforward(np,sample["raw"],ref,np.float32(beta)),b0,atol=2e-6,rtol=0):return False
    if not np.allclose(v51_action(np,b0,np.tanh(z),lo,hi,np.float32(beta)),act,atol=2e-6,rtol=0):return False
    lp=residual_log_prob(np,z,sample["mu"],sample["log_std"])
    if not np.allclose(lp,m["log_prob"][:n],atol=2e-4,rtol=0):return False
    cmd_ik=v51_cmd_ik_proximity(np,act,np.asarray(arm_ref_action,np.float32))
    obs_cmd_ik=np.stack([m["cmd_ik_l"][:n],m["cmd_ik_r"][:n]],-1)
    if not np.allclose(cmd_ik,obs_cmd_ik,atol=2e-6,rtol=0):return False
    parts,st=v51_reward(np,np.stack([m["error_l"][:n],m["error_r"][:n]],-1),
        np.stack([m["tilt_l"][:n],m["tilt_r"][:n]],-1),
        np.stack([m["tracking_x2"][:n],m["tracking_y2"][:n],m["tracking_yaw2"][:n]],-1),
        m["orientation"][:n],np.stack([m["posture_l"][:n],m["posture_r"][:n]],-1),
        obs_cmd_ik,m["rel_error"][:n],m["height_diff"][:n],m["torso_vz"][:n],m["torso_wxy2"][:n],
        np.stack([m["foot_dvz_l"][:n],m["foot_dvz_r"][:n]],-1),
        b0,act,sample["previous"],sample["force"],caps,lo,hi,m["previous_streak"][:n],
        m["clock"][:n],m["lm2_valid"][:n]==1,m["lm2_terminal"][:n]==1)
    return bool(np.array_equal(st,m["streak"][:n]) and all(np.allclose(x,m["part_"+k][:n],atol=2e-6,rtol=0) for k,x in parts.items()))


def v51_archive_shape(kind):
    return {"lifecycle":(4,64),"preflight":(V51_LANES,32),"collect":(V51_ARCHIVE_LANES,32)}[kind]


def v51_collection_replay(slot,row,report):
    if row["kind"] in ("validation","matched","population"):return v51_eval_replay(slot,row,report,v51_jobs(row))
    n,t=v51_archive_shape(row["kind"])
    m={}
    need(len(report["pins"])==len(V51_GROUPS),"V51_TRACE_GROUPS")
    for j,(keys,pin) in enumerate(zip(V51_GROUPS,report["pins"])):
        name=f"v51_{row['index']:04d}_{j:02d}.npz"
        need(pin["name"]==name,"V51_TRACE_NAME")
        x=load_npz(slot/name,pin);need(set(x)==set(keys),"V51_TRACE_KEYS");m.update(x)
    name=f"v51_sample_{row['index']:04d}.npz";pin=report["sample"]
    need(pin["name"]==name,"V51_SAMPLE_NAME")
    sample=load_npz(slot/name,pin)
    plan=json.loads((slot/"plan.json").read_bytes());lo,hi=coordinated_bounds(plan)
    caps=np.max(np.abs(read_constants(slot,plan)[1]),axis=-1)
    ok,summary,stats=v51_reduce(m,n,t)
    need(summary==report["summary"] and stats==report["physical"],"V51_TRACE_REPLAY")
    ok &= v51_sample_ok(sample,m,lo,hi,caps,v51_arm_ref_action(plan),report["ff_beta"])
    ok &= bool(report["finite"] is True and math.isfinite(report["lp_error"]) and report["lp_error"]<=2e-4)
    if row["kind"]=="collect":
        q=report["population"]
        ok &= bool(q["ok"] is True and q["lanes"]==V51_LANES and q["summary"]["all_valid"]
                   and q["summary"]["charged_controls"]==cp_ppo.CAP
                   and set(q["array_sha256"])==set(V51_SCALARS)
                   and q["archived_lanes"]==[[0,V51_ARCHIVE_HALF],[V51_LANES-V51_ARCHIVE_HALF,V51_LANES]])
    else:ok &= bool("population" not in report and report["ff_beta"]==V51_BETA and report["arm_view"]==V51_VIEW)
    if row["kind"]=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["clock"]==63)) and
                   np.array_equal(sample["z"],sample["mu"]))
    if row["kind"]=="preflight":
        p=report["probe"];ch=np.asarray(p["channels"])
        ok &= bool(p["parent_policy_sha256"]==V50_RUN_FINAL_SHA)
        ok &= bool(p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
                   and p["finite"] is True and len(p["gradient_lanes"])==1024 and len(set(p["gradient_lanes"]))==1024
                   and all(type(i)==int and 0<=i<8192 for i in p["gradient_lanes"])
                   and ch.shape==(29,) and np.isfinite(ch).all() and np.all(ch>1e-10)
                   and v51_decision(p["metrics"],p["grad_norm"],p["finite"],V51_INITIAL_LR)[0]=="UPDATE"
                   and p["metrics"]["diagnostic_approx_kl"]<=.005 and cp_v4.gae_ok(p["gae"]))
    else:need("probe" not in report,"V51_UNEXPECTED_PROBE")
    return bool(ok)


def v51_archive_collection(api,k,params,slot,idx,kind,data,beta,view,probe=None):
    n,t=(4,64) if kind=="lifecycle" else (8192,32)
    lp,finite=api["jax"].device_get(k["lp_check"](params,data))
    m={key:np.asarray(x,np.float32) for key,x in data["m"].items()}
    full_ok,summary,stats=v51_reduce(m,n,t);population=None
    if kind=="collect":
        population=dict(ok=full_ok,lanes=n,summary=summary,physical=stats,
            archived_lanes=[[0,V51_ARCHIVE_HALF],[n-V51_ARCHIVE_HALF,n]],
            array_sha256={key:terrain.sha(np.ascontiguousarray(x).tobytes()) for key,x in m.items()})
        m={key:np.concatenate((x[:V51_ARCHIVE_HALF],x[-V51_ARCHIVE_HALF:])) for key,x in m.items()}
        _,summary,stats=v51_reduce(m,V51_ARCHIVE_LANES,t)
    pins=[cp_archive.archive(slot,f"v51_{idx:04d}_{j:02d}.npz",**{key:m[key] for key in keys})
          for j,keys in enumerate(V51_GROUPS)]
    pin=cp_archive.archive(slot,f"v51_sample_{idx:04d}.npz",**{key:np.asarray(x,np.float32)
                                                           for key,x in data["sample"].items()})
    report=dict(pins=pins,sample=pin,summary=summary,physical=stats,finite=bool(finite),lp_error=float(lp),
                ff_beta=float(beta),arm_view=float(view))
    if population is not None:report["population"]=population
    if probe is not None:report["probe"]=probe
    row=v51_schedule()[idx]
    return v51_collection_replay(slot,row,report),report


def v51_eval_api(api,plan,nets,base_parts,lo,hi):
    from brax.envs.wrappers.training import EpisodeWrapper
    jax,xp=api["jax"],api["jp"];norm,actor,_=base_parts
    arm_ref=xp.asarray(v51_arm_ref_action(plan),xp.float32)
    def inference(p,deterministic=True):
        need(deterministic,"V51_EVAL_DETERMINISTIC")
        learner,enabled=p
        def act(obs,key):
            ba_ref=nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
            ba=v51_feedforward(xp,ba_ref,arm_ref,learner["ff_beta"])
            mu,_=v51_actor(xp,nets.policy_network.apply,learner,obs,norm)
            corrected=v51_action(xp,ba,xp.tanh(mu),xp.asarray(lo),xp.asarray(hi),learner["ff_beta"])
            return xp.where(enabled,corrected,ba_ref),{}
        return act
    cache=[]
    for g,kind in enumerate(("pose","nominal")):
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
             and float(cfg.action_scale)==.5,"V51_EVAL_CONFIG")
        cfg.push_config.enable=False
        native=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=kind,fixed_command=(0.,0.,0.),
                       reward_profile=a.REWARD_PROFILE_HELD)
        inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
        need(terrain.sha(terrain.canonical(inv))==INV_SHA,"V51_EVAL_INVENTORY")
        env=EpisodeWrapper(native,episode_length=a.HORIZON,action_repeat=1)
        job=coord_eval_jobs(next(row for row in v51_schedule() if row["kind"]=="validation"),["R38","CANDIDATE"])[g*2]
        default,caps,acaps,alim=map(xp.asarray,(native._default_pose,native._lm2_caps,native._lm2_act_caps,native._lm2_act_limited))
        def make(env,job,default,caps,acaps,alim):
            def run(p,s):
                return previous_eval.native_run(jax,xp,env,inference,p,s,job,default,caps,acaps,alim)
            return jax.jit(jax.vmap(env.reset)),jax.jit(run)
        cache.append(make(env,job,default,caps,acaps,alim))
    return cache


def v51_write_snapshot(api,slot,rollout,params,opt,adam,lr,key):
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(cp_ppo.adam_counter(api,opt)))==adam
         and 0<adam<=rollout*V51_UPDATES_PER_ROLLOUT,"V51_SNAPSHOT_ADAM")
    tag=f"V51_{rollout}";pol=coord_actor_bytes(api,params["policy"])
    state=dict(params=params,optimizer_state=opt,key=key,adam=adam,rollout=rollout,
               training_transitions=rollout*cp_ppo.CAP,normalizer_count=a.R38_NORMALIZER_COUNT,learning_rate=lr)
    full=ser.to_bytes(state)
    need(max(len(pol),len(full))<=rt.LOG_CAP,"V51_SNAPSHOT_CAP")
    pn=f"policy_{tag}.msgpack";fn=f"fullstate_{tag}.msgpack"
    p=dict(name=pn,**terrain.write(slot/pn,pol));f=dict(name=fn,**terrain.write(slot/fn,full))
    terrain.exact(jax,np,params["policy"],ser.from_bytes(params["policy"],terrain.read_pinned(slot/pn,p)),"V51_POLICY_TYPED")
    terrain.exact(jax,np,state,ser.from_bytes(state,terrain.read_pinned(slot/fn,f)),"V51_FULL_TYPED")
    return dict(label=tag,rollout=rollout,policy=p,fullstate=f,adam=adam,
                training_transitions=rollout*cp_ppo.CAP,
                normalizer_count=a.R38_NORMALIZER_COUNT,parent_policy_sha256=a.R38_POLICY_SHA256,
                learning_rate=lr,resume_authorized=False,
                ff_beta=round(float(np.asarray(jax.device_get(params["policy"]["ff_beta"]))[0]),6),
                arm_view=float(np.asarray(jax.device_get(params["policy"]["arm_view"]))[0]),format="stage2_R38_actor_copy_finetuned_plus_arm_reference_trim")


def v51_snapshot_verify(slot,cp,ledger_adam,lr,beta,view):
    rr=cp["rollout"];need(1<=rr<=V51_ROLLOUTS and cp["label"]==f"V51_{rr}"
         and cp["policy"]["name"]==f"policy_V51_{rr}.msgpack"
         and cp["fullstate"]["name"]==f"fullstate_V51_{rr}.msgpack"
         and cp["training_transitions"]==rr*cp_ppo.CAP
         and cp["adam"]==ledger_adam and cp["learning_rate"]==lr and not cp["resume_authorized"]
         and cp["normalizer_count"]==a.R38_NORMALIZER_COUNT
         and cp["parent_policy_sha256"]==a.R38_POLICY_SHA256
         and cp["format"]=="stage2_R38_actor_copy_finetuned_plus_arm_reference_trim"
         and cp["ff_beta"]==beta and cp["arm_view"]==view,"V51_SNAPSHOT_RECEIPT")
    pol,full=(rt._unpack(terrain.read_pinned(slot/cp[k]["name"],cp[k])) for k in ("policy","fullstate"))
    def layers(x,widths):
        need(set(x)=={"0","1","2"},"V51_SNAPSHOT_LAYERS")
        for i,(n,m) in enumerate(zip(widths,widths[1:])):
            z=x[str(i)];need(set(z)=={"w","b"},"V51_SNAPSHOT_LAYER")
            rt._f32(z["w"],(n,m),"V51_W");rt._f32(z["b"],(m,),"V51_B")
    need(set(pol)=={"base","layers","log_std","ff_beta","arm_view"},"V51_SNAPSHOT_ACTOR")
    rt._network(pol["base"],V51_BASE_WIDTHS)
    need(float(rt._f32(pol["arm_view"],(1,),"V51_VIEW")[0])==view,"V51_SNAPSHOT_VIEW")
    need(abs(float(rt._f32(pol["ff_beta"],(1,),"V51_BETA")[0])-beta)<=1e-6,"V51_SNAPSHOT_BETA")
    layers(pol["layers"],V51_ACTOR_WIDTHS);ls=rt._f32(pol["log_std"],(29,),"V51_STD")
    need(np.all((ls>=math.log(V51_STD_MIN)-1e-6)&(ls<=math.log(V51_STD_MAX)+1e-6)),"V51_SNAPSHOT_STD")
    need(set(full)=={"params","optimizer_state","key","adam","rollout","training_transitions",
                    "normalizer_count","learning_rate"} and int(full["adam"])==ledger_adam
         and full["rollout"]==rr and full["training_transitions"]==rr*cp_ppo.CAP
         and full["normalizer_count"]==a.R38_NORMALIZER_COUNT and full["learning_rate"]==lr,"V51_FULLSTATE")
    rt.tree_exact(pol,full["params"]["policy"],"V51_POLICY_FULL")
    layers(full["params"]["value"],V51_CRITIC_WIDTHS)
    need(set(full["params"])=={"policy","value"} and np.asarray(full["key"]).shape==(2,)
         and np.asarray(full["key"]).dtype==np.uint32,"V51_FULL_KEY")
    def adam_states(x):
        if not isinstance(x,dict):return []
        if set(x)=={"count","mu","nu"}:return [x]
        return [c for y in x.values() for c in adam_states(y)]
    states=adam_states(full["optimizer_state"])
    need(len(states)==1 and int(np.asarray(states[0]["count"]))==ledger_adam,"V51_FULL_ADAM")
    def moments(x,y):
        if isinstance(y,dict):
            need(isinstance(x,dict) and set(x)==set(y),"V51_MOMENT_TREE")
            for k in y:moments(x[k],y[k])
        else:rt._f32(x,np.asarray(y).shape,"V51_MOMENT")
    for moment in ("mu","nu"):moments(states[0][moment],full["params"])
    return cp


_v51_replay=v.clone(cp_kl.replay,_v51_ns)
def v51_curriculum_replay(detail):
    """Fixed posture: every collection must carry the parent's beta and view."""
    by={}
    for x in detail["collections"]:
        if x["row"]["kind"]=="collect":
            need(x["report"]["ff_beta"]==V51_BETA and x["report"]["arm_view"]==V51_VIEW,"V51_POSTURE_REPLAY")
            by[x["row"]["rollout"]]=V51_BETA
    return by,V51_VIEW


def v51_ledger_replay(slot):
    ledger,detail=_v51_replay(slot,collection_replay=v51_collection_replay)
    if train.evpath(slot,2,"dispatch").exists():
        p=json.loads((slot/"preflight_pass.json").read_bytes())
        need(p==dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")),"V51_PREFLIGHT_RECEIPT")
    v51_curriculum_replay(detail)
    return ledger,detail


def v51_replay_ledger(slot):
    return v51_ledger_replay(slot)[0]


def v51_best_final(slot,detail):
    best=final=None;rank=None;(betas,view)=v51_curriculum_replay(detail)
    val=[x for x in detail["collections"] if x["row"]["kind"]=="validation" and x["row"]["rollout"]>0]
    for info in val:
        r=info["row"]["rollout"];report=info["report"]
        rows=report["review"]["rows"]["CANDIDATE"];newrank=cp_checkpoints.score(rows)
        improved=rank is None or newrank>rank
        path=slot/f"snapshot_{r:04d}.json"
        if improved or r==V51_ROLLOUTS:
            saved=json.loads(path.read_bytes());cp=saved["checkpoint"]
            sgd=[x["report"] for x in detail["sgd"] if x["row"]["rollout"]<=r]
            adam=len(sgd)
            soft=[x for x in detail["soft"] if x["row"]["rollout"]<=r]
            latest_sgd=max([x for x in detail["sgd"] if x["row"]["rollout"]<=r],key=lambda z:z["row"]["index"],default=None)
            latest_soft=max(soft,key=lambda z:z["row"]["index"],default=None)
            lr=(latest_soft["next_learning_rate"] if latest_soft and (not latest_sgd or
                  latest_soft["row"]["index"]>latest_sgd["row"]["index"]) else
                  latest_sgd["report"]["next_learning_rate"] if latest_sgd else V51_INITIAL_LR)
            need(saved["rank"]==list(newrank) and cp["policy"]["sha256"]==report["policy_pins"]["CANDIDATE"],
                 "V51_SNAPSHOT_RANK")
            v51_snapshot_verify(slot,cp,adam,lr,betas[r],view)
            if improved:rank,best=newrank,cp
            if r==V51_ROLLOUTS:final=cp
        else:need(not path.exists(),"V51_UNEXPECTED_SNAPSHOT")
    return best,final


def v51_checkpoints(slot):
    ledger,detail=v51_ledger_replay(slot);need(ledger["complete"],"V51_CHECKPOINT_LEDGER")
    best,final=v51_best_final(slot,detail);need(best is not None and final is not None,"V51_MISSING_SNAPSHOT")
    roles=json.loads((slot/"best_final.json").read_bytes())
    need(roles==coord_selected_roles(best,final),"V51_ROLE_REPLAY")
    prefix=dict(ledger,charged_controls=ledger["charged_controls"]-V51_AFTER_CORE,
                dispatched_events=ledger["dispatched_events"]-1-V51_POPULATION_BATCHES,completed_events=ledger["completed_events"]-1-V51_POPULATION_BATCHES,complete=False)
    need(json.loads((slot/"core_complete.json").read_bytes())==dict(status="PPO_CORE_COMPLETE",
         ledger=prefix,checkpoints=[best,final],continuation_authorized=False),"V51_CORE_RECEIPT")
    return [best,final]


def v51_review_summary(slot):
    ledger,detail=v51_ledger_replay(slot);need(ledger["complete"],"V51_REVIEW_INCOMPLETE")
    matched=[x["report"] for x in detail["collections"] if x["row"]["kind"]=="matched"]
    need(len(matched)==1,"V51_MATCHED_COUNT")
    r=matched[0]
    population=[x["report"]["review"] for x in detail["collections"] if x["row"]["kind"]=="population"]
    return dict(population=v51_population_review(population),
                roles=r["roles"],tracking=r["review"]["tracking"],c1=r["review"]["c1"],physical=r["review"]["physical"],
                actual_matched_dispatch_controls=r["actual_dispatched_controls"],
                actual_matched_active_controls=r["review"]["actual_active_controls"],
                actual_matched_valid_controls=r["review"]["actual_valid_controls"],
                disposition="C1_PASS_REVIEW" if any(r["review"]["c1"][m]["review_ready"] for m in r["modes"] if m!="R38") else "HOLD_C1",
                scientific_acceptance=False,continuation_authorized=False)


def v51_fit(api,plan,slot,ledger):
    import inspect
    from brax.training import distribution
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==V51_SCHEMA and plan["training_authorized"]
         and plan["runtime_authorized"] and plan["matched_eval_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(v51_run_contract()),"V51_FIT_AUTH")
    jax,xp,ser=api["jax"],api["jp"],api["serialization"];host=jax.device_get
    cp_ppo.verify_stock(api["ppo_raw"])
    for rel,mod in (("training/distribution.py",distribution),("training/agents/ppo/networks.py",api["networks"])):
        path=Path(inspect.getfile(mod)).resolve();pin=plan["distribution_sources"][rel]
        need(str(path)==pin["path"] and terrain.receipt(path)=={k:pin[k] for k in ("bytes","sha256")},"V51_DEP_PIN")
    nets,base_parts=pre.typed_parent(api,plan);norm=base_parts[0]
    frozen=terrain.sha(ser.to_bytes(base_parts))
    native,env,ns=v43_environment(api,plan)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    need(terrain.sha(terrain.canonical(inv))==INV_SHA and int(native._config.episode_length)==1000,"V51_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    terrain.record(slot/"constants.json",dict(default=np.asarray(native._default_pose).tolist(),
                    caps=np.asarray(native._lm2_caps).tolist(),
                    acaps=np.asarray(native._lm2_act_caps).tolist(),
                    alim=np.asarray(native._lm2_act_limited).tolist()))
    lo,hi=coordinated_bounds(plan)
    need(plan["action_bounds"]==dict(lower=lo.tolist(),upper=hi.tolist()),"V51_BOUNDS_PIN")
    arm_ref=v51_arm_ref_action(plan)
    k=v51_kernels(api,native,env,ns,nets,base_parts,lo,hi,arm_ref)
    initkey=jax.random.PRNGKey(26021421);key,sub=jax.random.split(initkey)
    params=v51_restore(api,plan,v50_init(jax,xp,sub,base_parts[1]));opt=k["tx"].init(params)
    need(int(host(cp_ppo.adam_counter(api,opt)))==0,"V51_FRESH_ADAM")
    terrain.record(slot/"typed_restore.json",dict(verified=True,base_policy_sha256=a.R38_POLICY_SHA256,
        base_fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
        parent_typed_digest=frozen,adam=0,optimizer_updates=0))
    def reset(n,key):
        draw=lambda q:k["reset"](jax.random.split(q,n))
        s=v51_mix_resets(jax,xp,draw,key) if n==V51_LANES else draw(key)
        need(np.all(host(s.info["lm2_valid"])==1) and np.all(host(s.info["steps"])==0)
             and np.all(host(s.info["lm2_command_id"])==0) and np.all(host(s.info["last_act"])==0)
             and np.all(host(s.info["last_last_act"])==0)
             and all(np.all(host(s.info[g])==1) for g in pre.GATES),"V51_RESET")
        abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
        if n==8192:
            pose=np.asarray(host(s.info["lm2_pose_seed"]))
            need(0<pose.sum()<=V51_POSE_FRACTION_MAX*V51_LANES,"V51_RESET_EXPOSURE")
        return s,xp.zeros((n,),xp.float32)
    def first_prestate(s,data):
        terrain.exact(jax,np,s.obs,{k_:x[:,0] for k_,x in data["obs"].items()},"V51_ACTUAL_PRESTATE")
    def gradients(p,batch):
        g,m,gn,finite,ch=k["gradient"](p,batch)
        return g,{key_:float(x) for key_,x in host(m).items()},float(host(gn)),bool(host(finite)),np.asarray(host(ch))
    # Lifecycle identity, actual wrapper time limit + restoration and 0 Adam.
    key,rk,ck=jax.random.split(key,3);state,st=reset(4,rk)
    idx=ledger.begin("lifecycle",0);_,_,data=k["lifecycle"](params,state,st,ck)
    first_prestate(state,data)
    good,rec=v51_archive_collection(api,k,params,slot,idx,"lifecycle",data,V51_BETA,V51_VIEW)
    ledger.end(idx,good,rec);need(good,"V51_LIFECYCLE_GATE")
    del data,state,st
    key,rk,ck,pk=jax.random.split(key,4);state,st=reset(8192,rk)
    idx=ledger.begin("preflight",0);warm,warm_st,data=k["collect"](params,state,st,ck)
    first_prestate(state,data)
    m={key_:np.asarray(x,np.float32) for key_,x in data["m"].items()}
    lp,finite=host(k["lp_check"](params,data))
    need(v51_reduce(m,8192,32)[0] and bool(finite) and float(lp)<=2e-4,"V51_PREFLIGHT_TRANSITION")
    ids=jax.random.permutation(pk,xp.arange(8192))[:1024]
    slim=coord_loss_data(data);batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    grads,metrics,gn,finite,channels=gradients(params,batch)
    probe=dict(parent_policy_sha256=terrain.sha(coord_actor_bytes(api,params["policy"])),metrics=metrics,grad_norm=gn,finite=finite,channels=channels.tolist(),
               adam=int(host(cp_ppo.adam_counter(api,opt))),
               normalizer_count=int(host(norm.count)),gae=cp_v4.gae_probe(api),
               gradient_lanes=np.asarray(host(ids)).tolist())
    good,rec=v51_archive_collection(api,k,params,slot,idx,"preflight",data,V51_BETA,V51_VIEW,probe)
    ledger.end(idx,good,rec);need(good,"V51_PREFLIGHT_GRADIENT")
    need(terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(cp_ppo.adam_counter(api,opt)))==0,
         "V51_PREFLIGHT_FROZEN")
    for i in range(2):
        row=v51_schedule()[i];res=json.loads(train.evpath(slot,i,"result").read_bytes())
        need(res["ok"] and res["dispatch"]==terrain.receipt(train.evpath(slot,i,"dispatch"))
             and v51_collection_replay(slot,row,res["report"]),"V51_PREFLIGHT_REPLAY")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                  receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)],
                  typed_restore=terrain.receipt(slot/"typed_restore.json")))
    print("LM2_V51_STAGE2_PREFLIGHT_PASS",flush=True)
    del data,slim,batch,grads,state,st,m
    # Fresh independent pilot stream. Preflight samples never enter Adam.
    key,rk=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED));state,st=reset(8192,rk)
    state=v51_stagger(jax,xp,state,warm);st=v51_stagger(jax,xp,st,warm_st);del warm,warm_st
    clocks=np.asarray(host(state.info["steps"]));clocks=np.where(np.asarray(host(state.done))!=0,0,clocks)
    need(np.all(clocks[:V51_LANES//2]==0) and np.mean(clocks[V51_LANES//2:]==32)>.9,"V51_STAGGER_CLOCK")
    adam=0;lr=V51_INITIAL_LR;beta,view=V51_BETA,V51_VIEW
    selector=cp_checkpoints.BestFinal(slot,COORD_VAL_SEEDS,COORD_TEST_SEEDS,V51_ROLLOUTS)
    eval_api=v51_eval_api(api,plan,nets,base_parts,lo,hi)
    for rollout in range(1,V51_ROLLOUTS+1):
        key,ck=jax.random.split(key)
        params=v51_with(xp,params,beta,view)
        idx=ledger.begin("collect",rollout);prestate=state;state,st,data=k["collect"](params,state,st,ck)
        first_prestate(prestate,data);del prestate
        good,rec=v51_archive_collection(api,k,params,slot,idx,"collect",data,beta,view)
        ledger.end(idx,good,rec);need(good,"V51_COLLECTION")
        slim=coord_loss_data(data);del data
        for p in range(V51_PASSES):
            key,pk=jax.random.split(key)
            ids=jax.random.permutation(pk,xp.arange(8192,dtype=xp.int32)).reshape(V51_MINIBATCHES,1024)
            need(cp_archive.permutation_ok(np.asarray(host(ids))),"V51_PERMUTATION")
            vals=[];soft=False
            for minibatch in range(V51_MINIBATCHES):
                batch=jax.tree_util.tree_map(lambda x:x[ids[minibatch]],slim)
                grads,m,gn,finite,_=gradients(params,batch)
                action,used=v51_decision(m,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(m,gn,finite,lr);raise RuntimeError("V51_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(m,gn,finite,lr);soft=True;break
                vals.append(m["diagnostic_approx_kl"])
                nxt,mean=v51_after_update(used,vals,minibatch==V51_MINIBATCHES-1)
                idx=ledger.begin("sgd",rollout,p,minibatch)
                p_next,opt_next,count,ok=k["update"](params,opt,grads,xp.asarray(used,xp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=m,gradient_finite=finite,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V51_ADAM");params,opt,adam,lr=p_next,opt_next,count,nxt
            if soft:break
        del slim,batch,grads
        need(adam>0 and terrain.sha(ser.to_bytes(base_parts))==frozen and int(host(norm.count))==a.R38_NORMALIZER_COUNT,
             "V51_FROZEN_AFTER_ROLLOUT")
        if rollout%V51_VALIDATE_EVERY:continue
        row=v51_schedule()[ledger.index]
        digest=terrain.sha(coord_actor_bytes(api,params["policy"]))
        review=v51_run_eval(api,slot,ledger,row,["R38","CANDIDATE"],
                    dict(R38=params["policy"],CANDIDATE=params["policy"]),
                    dict(R38=a.R38_POLICY_SHA256,CANDIDATE=digest),eval_api)
        rows=review["rows"]["CANDIDATE"]
        selector.observe(rollout,rows,lambda r:v51_write_snapshot(api,slot,r,params,opt,adam,lr,key))
        print("LM2_V51_STAGE2_ROLLOUT",rollout,f"/{V51_ROLLOUTS}","adam",adam,"lr",lr,"beta",beta,
              "survived",sum(r["survived"] for r in rows),"retained",review["tracking"]["CANDIDATE"],flush=True)
        hold=sum(r["c1_settled_controls"]>=16 and r["c1_settled_streak"]>=25 for r in rows);print("LM2_V51_HOLD",hold,flush=True)
    del state,st
    led,detail=v51_ledger_replay(slot)
    need(ledger.index==len(v51_schedule())-1-V51_POPULATION_BATCHES and led["accounting_verified"] and
         led["charged_controls"]==V51_PHYSICAL-V51_AFTER_CORE and led["training_transitions"]==V51_TRANSITIONS and
         led["optimizer_updates"]==adam and led["skipped_optimizer_slots"]+adam==V51_ATTEMPTS,"V51_CORE_COMPLETE")
    best,final=v51_best_final(slot,detail)
    need(best==selector.best and final==selector.final and best is not None and final is not None,"V51_BEST_FINAL")
    roles=coord_selected_roles(best,final)
    terrain.record(slot/"core_complete.json",dict(status="PPO_CORE_COMPLETE",ledger=led,checkpoints=[best,final],
                   continuation_authorized=False))
    terrain.record(slot/"best_final.json",roles)
    modes=["R38"]+list(dict.fromkeys(roles["roles"].values()))
    actors={"R38":params["policy"]}
    for cp in (best,final):
        if cp["label"] in modes:
            raw=terrain.read_pinned(slot/cp["policy"]["name"],cp["policy"])
            actors[cp["label"]]=ser.from_bytes(params["policy"],raw)
            need(terrain.sha(coord_actor_bytes(api,actors[cp["label"]]))==cp["policy"]["sha256"],"V51_EVAL_TYPED_READ")
    for _ in range(1+V51_POPULATION_BATCHES):
        v51_run_eval(api,slot,ledger,v51_schedule()[ledger.index],modes,actors,roles["policy_pins"],eval_api,roles["roles"])
    need(terrain.sha(ser.to_bytes(base_parts))==frozen,"V51_FINAL_FROZEN")
    return [best,final]


def v51_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=V51_SLOT,PHYSICAL=V51_PHYSICAL,ATTEMPTS=V51_ATTEMPTS,
        WATCHDOG=V51_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=v51_admission,Ledger=V51Ledger,replay_ledger=v51_replay_ledger,
        checkpoints=v51_checkpoints,review_summary=v51_review_summary)


def v51_worker(slot,token):
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":v51_fit}))
    return v.clone(train.worker,ns)(slot,token,route=v51_route())


V51_RUN_HEAD="96fc82d7e45037dcd25eef04b693964bf797c9b3"
V51_RUN_TREE="ea36c8c610ac39739d4dc56a068c3e59baf08d0a"
V51_RUN_MANIFEST="f8edb065f955ed4de4f2d9debb7b3b7f342b0c2f4ad0d3c0abc43930f8fc796d"
V51_RUN_PLAN_SHA="7c3bede22c44bb94c533346936d732233f59cd29eadf17c218584be9c33088bd"
V51_RUN_TERMINAL_SHA="f2137e60a690dbd0bd668be77a7c379564ba61f80431cadfe6cf73db1efebf74"
V51_RUN_TRAINING_SHA="bfbd51e2eee75538a34354bd58b4ebabcec0cede290f6431c6bbc73641fa616c"
V51_RUN_FINAL_SHA="67cdc08e33c0ea27336e7ecca10f54929c8cb504e992286d634e368e80582b37"
V51_RUN_FULLSTATE_SHA="b4da75e6146af712aa54067bb93248e930cd8e3d0b6d81f0372b1162bd820fbe"
V60_SCHEMA="IARL_LM2_A_V60_FREE_TRAY_PPO_ONCE_1"
V60_SLOT=terrain.STORAGE/("iarl_lm2-a_v60_tray_once_"+a.LM2_HOST_SHA256)
V60_LANES=4096
V60_T=64
V60_CAP=V60_LANES*V60_T
V60_ROLLOUTS=140
V60_WARM=5
V60_PASSES=4
V60_MINIBATCHES=16
V60_ATTEMPTS=V60_ROLLOUTS*V60_PASSES*V60_MINIBATCHES
V60_VALIDATE_EVERY=10
V60_EVAL_LANES=256
V60_EVAL_T=1000
V60_EVAL_CONTROLS=V60_EVAL_LANES*V60_EVAL_T
V60_SETTLE=50
V60_LIMIT=1000
V60_RESETS=512
V60_WATCHDOG=28800
V60_LR_WARM=3e-4
V60_LR=3e-5
V60_LR_MIN=1e-5
V60_LR_MAX=5e-4
V60_KL_STOP=.02
V60_KL_HIGH=.016
V60_KL_LOW=.008
V60_GAMMA=.99
V60_LAMBDA=.95
V60_CLIP=.2
V60_VALUE_COEF=.5
V60_ENTROPY=1e-3
# Weak pull towards the V51_100 action mean, in units of the action std. Keeps
# a warm start that already stands from drifting while the new critic is poor.
# Off afterwards: kept on, it blocked learning the first seconds after placement.
V60_ANCHOR=.02
V60_ANCHOR_ROLLOUTS=30
V60_STD=(.10,.06)
V60_STD_RANGE=(.05,.30)
V60_CRITIC_WIDTHS=(122,256,256,1)
# Tray masses [kg]; rows 0-7 are trained, 8 and 9 are held out for stress suites.
V60_MASSES=(.15,.2,.25,.3,.35,.4,.45,.5,.7,.05)
V60_FRICTIONS=(.8,.6)
V60_RESET_VEL=.3
V60_SEED=26023001
V60_REL0=(.010,0.)
V60_DROP=dict(tilt_deg=45.,slide_m=.12,below_pads_m=.08)
V60_FALL=dict(pelvis_m=.5,torso_up=.5)
V60_SUITES=dict(nominal=dict(masses=(1,2,3,4,5),mu=0,push=0.),
                push=dict(masses=(1,2,3,4,5),mu=0,push=.3),
                low_friction=dict(masses=(1,2,3,4,5),mu=1,push=0.),
                heavy=dict(masses=(8,),mu=0,push=0.),
                light=dict(masses=(9,),mu=0,push=0.))
V60_SUITE_SEEDS={k:26023101+i for i,k in enumerate(V60_SUITES)}
V60_VAL_SEED=26023201
V60_FINAL_MODES=("INIT","BEST","FINAL")
V60_PHYSICAL=(V60_EVAL_CONTROLS*(1+V60_ROLLOUTS//V60_VALIDATE_EVERY+len(V60_FINAL_MODES)*len(V60_SUITES))
              +V60_ROLLOUTS*V60_CAP)
V60_TRANSITIONS=V60_ROLLOUTS*V60_CAP
V60_GATE_INIT=dict(minimum_held=.25,maximum_fall=.10)
V60_ACCEPT=dict(held=.95,held_wilson_lower=.90,robot_fall=.02,tilt_p95_deg=12.,rms_vx=.12,rms_vy=.12,rms_wz=.25)
# Level-pad IK solution (holder tops at x .25, y +-.09, z .12 m in the pelvis
# frame) and its loaded-equilibrium command, both found off-line with a real
# free tray. DQ/DL are the constant arm offsets to the posture V51_100 knows.
V60_ARM_POSE=(0.10153,-0.02507,-0.29684,0.11252,0.07263,-0.26857,0.28061,0.10153,0.02507,0.29684,0.11252,-0.07263,-0.26857,-0.28061)
V60_ARM_COMMAND=(-0.23532,-0.47021,-0.55541,-0.98753,0.23813,-1.01518,0.413,-0.26124,0.43537,0.53953,-1.00447,-0.14828,-0.9796,-0.64248)
V60_VIEW_DQ=(0.1374,-0.05241,-0.20199,-0.26148,0.07441,-0.10479,0.10886,0.12526,0.02934,0.21113,-0.27446,-0.02363,-0.04965,-0.22435)
V60_VIEW_DL=(0.2853,-0.12376,-0.40657,-0.54909,0.23424,-0.41743,0.20588,0.25643,0.07626,0.4249,-0.57169,-0.15303,-0.30037,-0.44603)
V60_NOISE=np.r_[np.full(3,.1),np.full(3,.2),np.full(3,.05),np.zeros(3),np.full(29,.03),np.full(29,1.5)].astype(np.float32)
# Alive term: holding the tray must stay worth more than dropping it, or early
# training learns to drop the tray and be reset (seen off-line).
V60_DROP_REWARD=-1.5
V60_FALL_REWARD=-3.
V60_WEIGHTS=dict(alive=1.5,vel=1.,yaw=.5,up=.5,level=1.5,center=1.,pads=.5,spin=.3,slide=-.5,tvel=-.2,
                 rate=-.05,post=-.3,vd=-.6,yd=-.15,lean=-1.)
V60_TRACE=("tilt","slide","vx","vy","wz","drop","fall")


def retained_v51(slot=None):
    """Authenticate the consumed 6327-file V5.1 slot that passed C1."""
    slot=V51_SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V60_RETAINED_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==6327 and all(f.is_file() and not f.is_symlink() for f in files),"V60_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==V51_RUN_MANIFEST
         and manifest["plan.json"]["sha256"]==V51_RUN_PLAN_SHA
         and manifest["terminal.json"]["sha256"]==V51_RUN_TERMINAL_SHA
         and manifest["training.json"]["sha256"]==V51_RUN_TRAINING_SHA,"V60_RETAINED_MANIFEST")
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    t=json.loads((slot/"terminal.json").read_bytes());tr_rep=json.loads((slot/"training.json").read_bytes())
    ledger,_=v51_ledger_replay(slot);cps=v51_checkpoints(slot);rev=v51_review_summary(slot)
    need(plan["source"]==dict(head=V51_RUN_HEAD,tree=V51_RUN_TREE) and plan["schema"]==V51_SCHEMA
         and terrain.canonical(plan["training"])==terrain.canonical(v51_run_contract())
         and t["status"]=="COMPLETE_TRAINING" and t["error"] is None and t["plan_sha256"]==V51_RUN_PLAN_SHA
         and ledger["complete"] and ledger["accounting_verified"] and all(t[k]==x for k,x in ledger.items())
         and tr_rep["ledger"]==ledger and tr_rep["checkpoints"]==cps and tr_rep["pilot_review"]==rev
         and rev["roles"]=={"BEST":"V51_100","FINAL":"V51_100"} and rev["disposition"]=="C1_PASS_REVIEW"
         and rev["population"]["by_mode"]["V51_100"]["passed"]
         and all(c["policy"]["sha256"]==V51_RUN_FINAL_SHA and c["fullstate"]["sha256"]==V51_RUN_FULLSTATE_SHA
                 for c in cps),"V60_PRIOR_V51")
    return dict(parent_checkpoint=cps[1],manifest_sha256=V51_RUN_MANIFEST,plan_sha256=V51_RUN_PLAN_SHA,
                terminal=manifest["terminal.json"],training=manifest["training.json"],ledger=ledger,
                disposition=rev["disposition"]),raw


def v60_run_contract():
    lists=lambda x:{k:(list(q) if isinstance(q,tuple) else q) for k,q in x.items()}
    return dict(schema=V60_SCHEMA,stage="LM2_A_FREE_TRAY_STANDING",
        parent=dict(kind="V51_100_policy_fresh_privileged_critic",policy_sha256=V51_RUN_FINAL_SHA,adam="fresh",
            frozen_reference_r38=a.R38_POLICY_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
            authorized_by="owner_direction_2026_12_27"),
        consumed_v51_stage2=dict(head=V51_RUN_HEAD,tree=V51_RUN_TREE,manifest_sha256=V51_RUN_MANIFEST,
            plan_sha256=V51_RUN_PLAN_SHA,terminal_sha256=V51_RUN_TERMINAL_SHA,training_sha256=V51_RUN_TRAINING_SHA,
            disposition="C1_PASS_REVIEW"),
        model=dict(files=["lm2_scene.xml","lm2_robot.xml"],visual_meshes_removed=True,tray="free_joint_no_weld",
            tray_placed="once_at_reset",masses_kg=list(V60_MASSES),trained_mass_rows=list(range(8)),
            holder_friction=list(V60_FRICTIONS),solver_unchanged=True),
        command=[0.,0.,0.],episode_controls=V60_LIMIT,actor_observation="103_proprioceptive_only",
        critic_observation="122_privileged_tray_state",
        posture=dict(arm_pose=list(V60_ARM_POSE),arm_command=list(V60_ARM_COMMAND),
            view_dq=list(V60_VIEW_DQ),view_dl=list(V60_VIEW_DL),arm_trim_action=1.),
        reward=dict(weights=dict(V60_WEIGHTS),drop=V60_DROP_REWARD,fall=V60_FALL_REWARD,dt=a.DT),
        termination=dict(drop=dict(V60_DROP),fall=dict(V60_FALL)),
        ppo=dict(lanes=V60_LANES,unroll=V60_T,rollouts=V60_ROLLOUTS,critic_only_rollouts=V60_WARM,passes=V60_PASSES,
            minibatches=V60_MINIBATCHES,optimizer_attempt_cap=V60_ATTEMPTS,learning_rate=[V60_LR_WARM,V60_LR],
            learning_rate_range=[V60_LR_MIN,V60_LR_MAX],kl=[V60_KL_LOW,V60_KL_HIGH,V60_KL_STOP],gamma=V60_GAMMA,
            gae_lambda=V60_LAMBDA,clip=V60_CLIP,std=list(V60_STD),std_range=list(V60_STD_RANGE),entropy=V60_ENTROPY,
            initial_policy_anchor=V60_ANCHOR,anchor_rollouts=V60_ANCHOR_ROLLOUTS),
        evaluation=dict(lanes=V60_EVAL_LANES,controls=V60_EVAL_T,settle_controls=V60_SETTLE,
            suites={k:lists(x) for k,x in V60_SUITES.items()},
            suite_seeds=dict(V60_SUITE_SEEDS),validation_seed=V60_VAL_SEED,modes=list(V60_FINAL_MODES),
            initial_gate=dict(V60_GATE_INIT),acceptance=dict(V60_ACCEPT),acceptance_suite="nominal",
            stress_suites_report_only=True),
        native_controls_authorized=V60_PHYSICAL,optimizer_updates_authorized=V60_ATTEMPTS,
        watchdog_seconds=V60_WATCHDOG,continuation_authorized=False,scientific_acceptance=False)


def v60_admission(host_path,head):
    current=source_check(head,"tray_v60")
    proof,oldraw=retained_v51()
    oldsource=dict(head=V51_RUN_HEAD,tree=V51_RUN_TREE)
    prior_plan,raw,files,env=v.clone(v51_admission,dict(vars(sys.modules[__name__]),
                source_check=lambda h,p:oldsource if h==V51_RUN_HEAD and p=="stage2_v51" else None))(
                    host_path,V51_RUN_HEAD)
    need(terrain.canonical(prior_plan)==oldraw and terrain.sha(oldraw)==V51_RUN_PLAN_SHA,"V60_PRIOR_V51_PLAN_PIN")
    plan=dict(prior_plan,source=current,schema=V60_SCHEMA,prior_v51_stage2=proof,
              prior_v51_plan_sha256=V51_RUN_PLAN_SHA,training=v60_run_contract(),
              runtime_authorized=True,training_authorized=True,matched_eval_authorized=True,
              continuation_authorized=False,scientific_acceptance=False,parent_selected=None,
              optimizer_updates=0,training_transitions=0)
    return plan,raw,files,env


def v60_schedule():
    def row(kind,r,controls,attempts=0,**k):
        return dict(kind=kind,rollout=r,physical_controls=controls,optimizer_attempts=attempts,pass_id=None,minibatch=None,**k)
    rows=[row("initial",0,V60_EVAL_CONTROLS,suite="nominal",mode="INIT",seed=V60_VAL_SEED)]
    for r in range(1,V60_ROLLOUTS+1):
        rows.append(row("rollout",r,V60_CAP,V60_PASSES*V60_MINIBATCHES))
        if r%V60_VALIDATE_EVERY==0:rows.append(row("validation",r,V60_EVAL_CONTROLS,suite="nominal",mode="CANDIDATE",seed=V60_VAL_SEED))
    rows.extend(row("final",V60_ROLLOUTS,V60_EVAL_CONTROLS,suite=q,mode=m,seed=V60_SUITE_SEEDS[q])
                for q in V60_SUITES for m in V60_FINAL_MODES)
    return [dict(index=i,**x) for i,x in enumerate(rows)]


class V60Ledger(train.Ledger):
    def __init__(self,slot):super().__init__(slot,v60_schedule())


def v60_model(mujoco,scene,robot,mass=None,friction=None):
    """The authenticated LM2 scene with its free tray. Visual meshes carry no
    mass and no collision here; removing them changes no dynamics."""
    import re
    import xml.etree.ElementTree as ET
    r=ET.fromstring(robot)
    for x in list(r.iter("asset")):
        for y in list(x):
            if y.tag=="mesh":x.remove(y)
    for x in list(r.iter()):
        for y in list(x):
            if y.tag=="geom" and y.get("mesh"):
                need(y.get("mass") is None,"V60_MESH_MASS");x.remove(y)
    s=r.find("sensor");s=ET.SubElement(r,"sensor") if s is None else s
    for q in ("left","right"):
        for k,tag in (("px","framepos"),("pz","framezaxis")):
            ET.SubElement(s,tag,name=f"v60_{k}_{q}",objtype="site",objname=f"lm2_{q}_holder_top")
    ET.SubElement(s,"framezaxis",name="v60_tz",objtype="body",objname="torso_link")
    text=re.sub(r"<keyframe>.*?</keyframe>","",scene.decode(),flags=re.S)
    m=mujoco.MjModel.from_xml_string(text,{"lm2_robot.xml":ET.tostring(r)})
    need((m.nq,m.nv,m.nu,m.nbody,m.njnt)==(43,41,29,32,31) and m.neq==m.nmocap==0
         and m.body(lm2.TRAY).id==31 and m.opt.timestep==.002,"V60_MODEL")
    if mass is not None:
        k=mass/m.body_mass[31];m.body_mass[31]*=k;m.body_inertia[31]*=k;mujoco.mj_setConst(m,mujoco.MjData(m))
    if friction is not None:
        ids=[i for i in range(m.npair) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_PAIR,i) or "").startswith("lm2_tray_contact_")]
        need(len(ids)==16,"V60_TRAY_PAIRS");m.pair_friction[ids,:2]=friction
    return m


def v60_reset_pool(mujoco,m,plan,seed,count=V60_RESETS,vel=V60_RESET_VEL):
    """Exact MuJoCo reset states: IK arm pose, level tray resting on both pads."""
    pose=np.asarray(plan["geometry"]["pose_target"],np.float64).copy();pose[15:]=V60_ARM_POSE
    d=mujoco.MjData(m);d.qpos[:36]=np.r_[0,0,.755,1,0,0,0,pose];d.qpos[36:]=[5,0,.02,1,0,0,0];mujoco.mj_forward(m,d)
    ids=[m.site(f"lm2_{q}_holder_top").id for q in ("left","right")]
    p=d.site_xpos[ids].copy();n=sum(d.site_xmat[i].reshape(3,3)[:,2] for i in ids)
    y=p[0]-p[1];y/=np.linalg.norm(y);n-=n@y*y;n/=np.linalg.norm(n);x=np.cross(y,n);quat=np.zeros(4)
    mujoco.mju_mat2Quat(quat,np.c_[x,y,n].ravel())
    q=np.r_[d.qpos[:36],p.mean(0)+x*V60_REL0[0]+n*(lm2.TRAY_SIZE[2]/2+lm2.GAP),quat]
    u=np.random.default_rng(seed).uniform(-1,1,(count,3))*vel;V=np.zeros((count,41));sen=np.zeros((count,m.nsensordata))
    V[:,:2]=u[:,:2];V[:,5]=u[:,2];V[:,35]=u[:,0]-u[:,2]*q[37];V[:,36]=u[:,1]+u[:,2]*q[36];V[:,40]=u[:,2]
    for i in range(count):
        d.qpos[:]=q;d.qvel[:]=V[i];mujoco.mj_forward(m,d);sen[i]=d.sensordata
    need(np.isfinite(sen).all(),"V60_RESET_POOL")
    return dict(q=q.astype(np.float32),v=V.astype(np.float32),sen=sen.astype(np.float32))


def v60_sensor_map(m):
    names=dict(lv="local_linvel_pelvis",gy="gyro_pelvis",pl="v60_px_left",pr="v60_px_right",
               zl="v60_pz_left",zr="v60_pz_right",tz="v60_tz")
    return {k:slice(int(m.sensor(x).adr[0]),int(m.sensor(x).adr[0])+3) for k,x in names.items()}


def v60_features(xp,q,v_,sen,smap,default):
    """Batched physical features. The tray is seen by reward/critic only."""
    S=lambda k:sen[:,smap[k]]
    w,x,y,z=(q[:,i] for i in (3,4,5,6));st=lambda *u:xp.stack(u,-1)
    g=-st(2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y))
    yaw=xp.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));cy,sy=xp.cos(yaw),xp.sin(yaw)
    rot=lambda p:st(cy*p[:,0]+sy*p[:,1],-sy*p[:,0]+cy*p[:,1],p[:,2])
    c=(S("pl")+S("pr"))/2;tw,tx,ty,tz=(q[:,i] for i in (39,40,41,42))
    up=st(2*(tx*tz+tw*ty),2*(ty*tz-tw*tx),1-2*(tx*tx+ty*ty))
    o=xp.concatenate((S("lv"),S("gy"),g,xp.zeros_like(g),q[:,7:36]-default,v_[:,6:35]),-1)
    return dict(o=o,rel=rot(q[:,36:39]-c),tup=rot(up),tv=rot(v_[:,35:38]-v_[:,:3]),tw=v_[:,38:41],
                pads=xp.concatenate((S("zl"),S("zr")),-1),torso=S("tz")[:,2],h=q[:,2],below=c[:,2]-q[:,38])


def v60_huber(xp,x):return xp.where(x<=1,x,2*xp.sqrt(xp.maximum(x,1.))-1)


def v60_reward(xp,f,action,previous):
    """SteadyTray-style terms: upright object, on-pad object, quiet standing."""
    o=f["o"];vx,vy,wz=o[:,0],o[:,1],o[:,5];deg=180./math.pi
    tilt=deg*xp.arccos(xp.clip(f["tup"][:,2],-1.,1.));pads=deg*xp.arccos(xp.clip(f["pads"][:,xp.asarray([2,5])],-1.,1.))
    slide=xp.sqrt((f["rel"][:,0]-V60_REL0[0])**2+(f["rel"][:,1]-V60_REL0[1])**2)
    v2=vx**2+vy**2;hub=lambda x:v60_huber(xp,x)
    raw=dict(alive=xp.ones_like(vx),vel=xp.exp(-v2/.15**2),yaw=xp.exp(-wz**2/.25**2),up=xp.exp(-(1-f["torso"])/.02),
        level=xp.exp(-(tilt/10)**2),center=xp.exp(-(slide/.03)**2),pads=xp.exp(-xp.max(pads/12,axis=1)**2),
        spin=xp.exp(-(f["tw"][:,0]**2+f["tw"][:,1]**2)),slide=hub((slide/.03)**2),
        tvel=hub((f["tv"][:,0]**2+f["tv"][:,1]**2)/.1**2),rate=xp.sum((action-previous)**2,1),
        post=xp.sum(o[:,12:27]**2,1),vd=hub(v2/.15**2),yd=hub(wz**2/.25**2),lean=hub(((o[:,6]+.05)/.10)**2))
    drop=(tilt>V60_DROP["tilt_deg"])|(slide>V60_DROP["slide_m"])|(f["below"]>V60_DROP["below_pads_m"])
    fall=(f["h"]<V60_FALL["pelvis_m"])|(f["torso"]<V60_FALL["torso_up"])
    r=a.DT*sum(w*raw[k] for k,w in V60_WEIGHTS.items())
    return xp.where(fall,V60_FALL_REWARD,xp.where(drop,V60_DROP_REWARD,r)),drop,fall,tilt,slide


def v60_shift(xp,state):
    """Present the tray posture to the V51 networks as the arm posture they were
    trained in. Zero history right after a reset is a placeholder, not an action."""
    on=(xp.sum(xp.abs(state[:,85:99]),-1,keepdims=True)>0).astype(state.dtype)
    dq=xp.asarray(V60_VIEW_DQ,state.dtype);dl=xp.asarray(V60_VIEW_DL,state.dtype)
    return xp.concatenate((state[:,:27],state[:,27:41]-dq,state[:,41:85],state[:,85:99]-dl*on,state[:,99:]),-1)


def v60_action(xp,latent,lo,hi):
    s=xp.tanh(latent);l=xp.concatenate((xp.maximum(xp.asarray(lo[:15]),-1.),-xp.ones(14)));h=xp.concatenate((xp.minimum(xp.asarray(hi[:15]),1.),xp.ones(14)))
    return xp.clip(xp.concatenate((s[:,:15],xp.asarray(V60_ARM_COMMAND,s.dtype)+s[:,15:]),-1),l.astype(s.dtype),h.astype(s.dtype))


def v60_value(xp,p,x):
    for i in range(3):
        x=x@p[str(i)]["w"]+p[str(i)]["b"]
        if i<2:x=xp.tanh(x)
    return x[:,0]


def v60_kernels(jax,xp,ox,mjx,mujoco,plan,files,actor,lanes=V60_LANES,horizon=V60_T,minibatch=None):
    """MJX free-tray environment and PPO. `actor(policy,state)` returns latent mean."""
    minibatch=lanes*horizon//V60_MINIBATCHES if minibatch is None else minibatch
    scene,robot=files["lm2_scene.xml"],files["lm2_robot.xml"]
    models=[v60_model(mujoco,scene,robot,mass=x) for x in V60_MASSES];m0=models[0];smap=v60_sensor_map(m0)
    frictions=np.stack([v60_model(mujoco,scene,robot,friction=x).pair_friction for x in V60_FRICTIONS])
    M=mjx.put_model(m0);D0=mjx.make_data(M);F=lambda x:xp.asarray(np.asarray(x),xp.float32)
    vary=("body_mass","body_inertia","body_invweight0","dof_invweight0")
    table={k:F(np.stack([getattr(m,k) for m in models])) for k in vary};mus=F(frictions)
    default=F(plan["geometry"]["base_default_pose"]);lo,hi=coordinated_bounds(plan);noise=xp.asarray(V60_NOISE)
    pool={k:F(x) for k,x in v60_reset_pool(mujoco,v60_model(mujoco,scene,robot),plan,V60_SEED).items()}
    def physics(q,v_,w,mass,mu,action):
        m=M.tree_replace({**{k:table[k][mass] for k in vary},"pair_friction":mus[mu]})
        d=D0.replace(qpos=q,qvel=v_,qacc_warmstart=w,ctrl=default+.5*action)
        d=jax.lax.scan(lambda d,_:(mjx.step(m,d),None),d,None,length=10)[0]
        return d.qpos,d.qvel,d.qacc_warmstart,d.sensordata
    physics=jax.vmap(physics)
    def fresh(key,n):
        k1,k2=jax.random.split(key);i=jax.random.randint(k1,(n,),0,V60_RESETS);z=xp.zeros((n,29),xp.float32)
        return dict(q=xp.broadcast_to(pool["q"],(n,43)),v=pool["v"][i],w=xp.zeros((n,41),xp.float32),sen=pool["sen"][i],
                    seen=z,last=z,t=xp.zeros((n,),xp.int32),dphase=2*math.pi*a.DT*jax.random.uniform(k2,(n,),xp.float32,1.25,1.5))
    def observe(s,key):
        f=v60_features(xp,s["q"],s["v"],s["sen"],smap,default)
        phase=xp.maximum(s["t"]-1,0)*s["dphase"]
        ph=xp.stack((xp.cos(phase),xp.cos(phase+math.pi),xp.sin(phase),xp.sin(phase+math.pi)),-1).astype(xp.float32)
        o=xp.concatenate((f["o"]+noise*jax.random.uniform(key,f["o"].shape,xp.float32,-1.,1.),s["seen"],ph),-1)
        pr=xp.concatenate((f["o"],s["seen"],ph,10*f["rel"],f["tup"],f["tv"],f["tw"],f["pads"],f["h"][:,None]),-1)
        return o,pr
    def advance(s,action,mass,mu):
        q,v_,w,sen=physics(s["q"],s["v"],s["w"],mass,mu,action)
        # The delivered observation carries the previous action one control late.
        return dict(s,q=q,v=v_,w=w,sen=sen,seen=s["last"],last=action,t=s["t"]+1)
    mean=lambda p,o:actor(p["policy"],v60_shift(xp,o))
    logstd=lambda p:xp.clip(p["policy"]["log_std"],math.log(V60_STD_RANGE[0]),math.log(V60_STD_RANGE[1]))
    logp=lambda z,mu,ls:xp.sum(-.5*((z-mu)*xp.exp(-ls))**2-ls,-1)
    b_finite=b.finite_tree;masses=xp.arange(lanes)%8;mu0=xp.zeros((lanes,),xp.int32)
    @jax.jit
    def start(key):
        k1,k2=jax.random.split(key);s=fresh(k1,lanes);return s,observe(s,k2)
    @jax.jit
    def collect(p,s,obs,key):
        ls=logstd(p)
        def tick(c,_):
            s,(o,pr),key=c;key,k1,k2,k3=jax.random.split(key,4)
            mu=mean(p,o);z=mu+xp.exp(ls)*jax.random.normal(k1,mu.shape,mu.dtype);act=v60_action(xp,z,lo,hi)
            n=advance(s,act,masses,mu0);f=v60_features(xp,n["q"],n["v"],n["sen"],smap,default)
            r,drop,fall,tilt,slide=v60_reward(xp,f,act,xp.where((n["t"]==1)[:,None],act,s["last"]))
            # A diverged lane is a failed lane: penalised, counted and reset.
            bad=~(xp.all(xp.isfinite(n["q"]),-1)&xp.all(xp.isfinite(n["v"]),-1)&xp.isfinite(r))
            fall=fall|bad;r=xp.where(bad,V60_FALL_REWARD,r)
            done=drop|fall;late=(n["t"]>=V60_LIMIT)&~done
            on=observe(n,k2);r=r+xp.where(late,V60_GAMMA*v60_value(xp,p["value"],on[1]),0.)
            end=done|late;b=fresh(k3,lanes);pick=lambda x,y:xp.where(end.reshape((-1,)+(1,)*(x.ndim-1)),x,y)
            nx=jax.tree_util.tree_map(pick,b,n);ob=jax.tree_util.tree_map(pick,observe(nx,k2),on)
            row=dict(o=o,s=pr,z=z,lp=logp(z,mu,ls),r=r,d=end,v=v60_value(xp,p["value"],pr))
            return (nx,ob,key),(row,dict(drop=drop,fall=fall,late=late,tilt=tilt,slide=slide,length=xp.where(end,n["t"],0),bad=bad))
        (s,obs,_),(b,log)=jax.lax.scan(tick,(s,obs,key),None,length=horizon)
        last=v60_value(xp,p["value"],obs[1]);nxt=xp.concatenate((b["v"][1:],last[None]))
        def back(g,x):
            r,d,v0,v1=x;c=1-d.astype(xp.float32);g=r+V60_GAMMA*c*v1-v0+V60_GAMMA*V60_LAMBDA*c*g;return g,g
        adv=jax.lax.scan(back,xp.zeros(lanes),(b["r"],b["d"],b["v"],nxt),reverse=True)[1]
        flat=lambda x:x.reshape((lanes*horizon,)+x.shape[2:])
        batch={k:flat(b[k]) for k in ("o","s","z","lp")};batch.update(adv=flat(adv),ret=flat(adv+b["v"]))
        ends=xp.sum(b["d"]);stats=dict(drops=xp.sum(log["drop"]&~log["fall"]),falls=xp.sum(log["fall"]),timeouts=xp.sum(log["late"]),
            mean_reward=xp.mean(b["r"]),mean_tilt=xp.mean(xp.where(xp.isfinite(log["tilt"]),log["tilt"],180.)),
            mean_length=xp.sum(log["length"])/xp.maximum(ends,1),diverged=xp.sum(log["bad"]),
            finite=b_finite(jax,xp,batch)&(xp.sum(log["bad"])<=1e-3*lanes*horizon))
        return s,obs,batch,stats
    def loss(p,b,anchor,pull):
        mu=mean(p,b["o"]);ls=logstd(p);ratio=xp.exp(logp(b["z"],mu,ls)-b["lp"])
        adv=(b["adv"]-b["adv"].mean())/(b["adv"].std()+1e-6)
        pl=-xp.mean(xp.minimum(ratio*adv,xp.clip(ratio,1-V60_CLIP,1+V60_CLIP)*adv))
        vl=xp.mean((v60_value(xp,p["value"],b["s"])-b["ret"])**2)
        kl=xp.mean(ratio-1-xp.log(ratio))
        off=jax.lax.stop_gradient(mean(dict(policy=anchor),b["o"]))
        al=.5*xp.mean(xp.sum(((mu-off)*xp.exp(-jax.lax.stop_gradient(ls)))**2,-1))
        return pl+V60_VALUE_COEF*vl-V60_ENTROPY*xp.sum(ls)+pull*al,dict(kl=kl,policy_loss=pl,value_loss=vl,anchor=al)
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    @jax.jit
    def update(p,opt,batch,ids,lr,learn,anchor,pull):
        b=jax.tree_util.tree_map(lambda x:x[ids],batch)
        (_,m),g=jax.value_and_grad(loss,has_aux=True)(p,b,anchor,pull)
        g=dict(g,policy=jax.tree_util.tree_map(lambda x:x*learn,g["policy"]))
        gn=ox.global_norm(g);u,nxt=tx.update(g,opt)
        q=ox.apply_updates(p,jax.tree_util.tree_map(lambda x:-lr*x,u))
        q=dict(q,policy=dict(q["policy"],log_std=xp.where(learn>0,logstd(q),q["policy"]["log_std"])))
        return q,nxt,dict(m,grad_norm=gn,finite=b_finite(jax,xp,(q,nxt,gn)))
    def evaluator(n,t):
        @jax.jit
        def run(p,key,mass,mu,push):
            k0,k1,key=jax.random.split(key,3);s=fresh(k0,n);o=observe(s,k1)[0]
            def tick(c,i):
                s,o,key=c;key,k1,k2=jax.random.split(key,3)
                angle=jax.random.uniform(k2,(n,),xp.float32,0.,2*math.pi);kick=xp.where(i%200==199,push,0.)
                s=dict(s,v=s["v"].at[:,0].add(kick*xp.cos(angle)).at[:,1].add(kick*xp.sin(angle)))
                act=v60_action(xp,mean(p,o),lo,hi);s=advance(s,act,mass,mu)
                f=v60_features(xp,s["q"],s["v"],s["sen"],smap,default);_,drop,fall,tilt,slide=v60_reward(xp,f,act,act)
                bad=~(xp.all(xp.isfinite(s["q"]),-1)&xp.isfinite(tilt))
                row=dict(tilt=tilt,slide=slide,vx=f["o"][:,0],vy=f["o"][:,1],wz=f["o"][:,5],drop=drop,fall=fall|bad)
                return (s,observe(s,k1)[0],key),{k:xp.nan_to_num(x.astype(xp.float32),nan=180.) for k,x in row.items()}
            tr=jax.lax.scan(tick,(s,o,key),xp.arange(t))[1]
            return {k:x.T for k,x in tr.items()}
        return run
    return SimpleNamespace(start=start,collect=collect,update=update,tx=tx,evaluator=evaluator,minibatch=minibatch,
                           batch=lanes*horizon,mean=mean,pool=pool,observe=observe,advance=advance,smap=smap,default=default)


def v60_wilson(k,n):
    z=1.96;p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d
    return [round(c-h,6),round(c+h,6)]


def v60_eval_summary(m):
    """Replayable from the archived traces. Only the first failure of a lane counts."""
    n,t=m["tilt"].shape
    need(set(m)==set(V60_TRACE) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all() for x in m.values()),"V60_TRACE")
    bad=(m["drop"]>0)|(m["fall"]>0);failed=bad.any(1);first=np.where(failed,bad.argmax(1),t);lane=np.arange(n)
    fall=failed&(m["fall"][lane,np.minimum(first,t-1)]>0);held=~failed;k=int(held.sum())
    out=dict(lanes=n,controls=t,held=k,held_wilson=v60_wilson(k,n),robot_falls=int(fall.sum()),tray_drops=int((failed&~fall).sum()),
             median_controls=float(np.median(first)))
    if k:
        q={x:m[x][held][:,V60_SETTLE:].astype(np.float64) for x in ("tilt","slide","vx","vy","wz")}
        r=lambda x:round(float(x),6)
        out.update(tilt_mean_deg=r(q["tilt"].mean()),tilt_p95_deg=r(np.percentile(q["tilt"],95)),slide_mean_m=r(q["slide"].mean()),
                   slide_last_m=r(q["slide"][:,-1].mean()),**{"rms_"+x:r(np.sqrt((q[x]**2).mean())) for x in ("vx","vy","wz")})
    return out


def v60_accept(s):
    n=s["lanes"];q=V60_ACCEPT
    checks=dict(held=s["held"]>=q["held"]*n and s["held_wilson"][0]>=q["held_wilson_lower"],
                robot_fall=s["robot_falls"]<=q["robot_fall"]*n)
    for k in ("tilt_p95_deg","rms_vx","rms_vy","rms_wz"):checks[k]=k in s and s[k]<=q[k]
    return dict(checks={k:bool(x) for k,x in checks.items()},passed=bool(all(checks.values())))


def v60_score(s):
    """Fewer robot falls dominate, then retention, then tray level."""
    return [s["held"]-2*s["robot_falls"],-s.get("tilt_mean_deg",180.)]


def v60_next_lr(lr,kls,rollout):
    if rollout<V60_WARM:return V60_LR_WARM
    if rollout==V60_WARM:return V60_LR
    k=max(kls);lr=lr*.8 if k>V60_KL_HIGH else lr*1.1 if k<V60_KL_LOW else lr
    return float(min(max(lr,V60_LR_MIN),V60_LR_MAX))


def v60_collection_replay(slot,row,rep):
    if row["kind"]=="rollout":
        n=len(rep["kl"]);learn=row["rollout"]>V60_WARM
        ok=rep["finite"] is True and rep["updates"]==n and 0<n<=V60_PASSES*V60_MINIBATCHES
        ok&=all(math.isfinite(x) and x>=-1e-6 for x in rep["kl"]) and (n==V60_PASSES*V60_MINIBATCHES or rep["kl"][-1]>V60_KL_STOP)
        ok&=all(x<=V60_KL_STOP for x in rep["kl"][:-1])
        ok&=rep["actor_changed"] is learn and (learn or max(rep["kl"])<=1e-6)
        ok&=rep["next_learning_rate"]==v60_next_lr(rep["learning_rate"],rep["kl"],row["rollout"])
        return bool(ok)
    name=f"v60_eval_{row['index']:04d}.npz";need(rep["trace"]["name"]==name,"V60_TRACE_NAME")
    m=load_npz(slot/name,rep["trace"]);s=v60_eval_summary(m)
    need(s==rep["summary"] and m["tilt"].shape==(V60_EVAL_LANES,V60_EVAL_T) and rep["suite"]==row["suite"]
         and rep["mode"]==row["mode"] and rep["seed"]==row["seed"],"V60_EVAL_REPLAY")
    if row["kind"]=="initial":
        need(rep["policy_sha256"]==json.loads((slot/"initial_policy.json").read_bytes())["policy"]["sha256"],"V60_INITIAL_PIN")
        return bool(s["held"]>=V60_GATE_INIT["minimum_held"]*s["lanes"] and s["robot_falls"]<=V60_GATE_INIT["maximum_fall"]*s["lanes"])
    return True


def v60_ledger_replay(slot):
    rows=v60_schedule();paths=set(slot.glob("event_*.json"));charged=attempts=updates=transitions=done=dispatched=0
    lr=V60_LR_WARM;ended=False;reports=[]
    for row in rows:
        d,r_=(train.evpath(slot,row["index"],k) for k in ("dispatch","result"))
        if d not in paths:break
        need(not ended and json.loads(d.read_bytes())==row,"V60_DISPATCH_REPLAY")
        paths.remove(d);dispatched+=1;charged+=row["physical_controls"];attempts+=row["optimizer_attempts"]
        if r_ not in paths:ended=True;break
        paths.remove(r_);res=json.loads(r_.read_bytes());rep=res["report"]
        need(res["dispatch"]==terrain.receipt(d) and type(res["ok"])==bool
             and res["ok"]==v60_collection_replay(slot,row,rep),"V60_RESULT_REPLAY")
        if row["kind"]=="rollout":
            need(rep["learning_rate"]==lr and rep["adam_before"]==(0 if row["rollout"]==V60_WARM+1 else v60_adam(reports)),"V60_ADAM_REPLAY")
            lr=rep["next_learning_rate"];updates+=rep["updates"];transitions+=row["physical_controls"]
        reports.append(dict(row=row,report=rep))
        if not res["ok"]:ended=True;break
        done+=1
    need(not paths,"V60_EVENT_ORPHAN")
    return dict(charged_controls=charged,optimizer_attempts=attempts,optimizer_updates=updates,
                skipped_optimizer_slots=attempts-updates,training_transitions=transitions,dispatched_events=dispatched,
                completed_events=done,accounting_verified=True,complete=done==len(rows)),reports


def v60_adam(reports):
    last=[x["report"] for x in reports if x["row"]["kind"]=="rollout"]
    return last[-1]["adam_before"]+last[-1]["updates"] if last else 0


def v60_replay_ledger(slot):return v60_ledger_replay(slot)[0]


def v60_checkpoints(slot):
    """Re-derive BEST from the archived validation traces, then read both files."""
    ledger,reports=v60_ledger_replay(slot);val=[x for x in reports if x["row"]["kind"]=="validation"]
    need(len(val)==V60_ROLLOUTS//V60_VALIDATE_EVERY,"V60_VALIDATIONS")
    best=max(val,key=lambda x:(v60_score(x["report"]["summary"]),-x["row"]["rollout"]));out=[]
    for x in (best,val[-1]):
        cp=json.loads((slot/f"snapshot_{x['row']['rollout']:04d}.json").read_bytes())
        need(cp["rollout"]==x["row"]["rollout"] and cp["policy"]["sha256"]==x["report"]["policy_sha256"],"V60_SNAPSHOT_PIN")
        for k in ("policy","fullstate"):terrain.read_pinned(slot/cp[k]["name"],{q:cp[k][q] for q in ("bytes","sha256")})
        out.append(cp)
    pins=dict(INIT=json.loads((slot/"initial_policy.json").read_bytes())["policy"]["sha256"],
              BEST=out[0]["policy"]["sha256"],FINAL=out[1]["policy"]["sha256"])
    need(all(x["report"]["policy_sha256"]==pins[x["row"]["mode"]] for x in reports if x["row"]["kind"]=="final"),"V60_FINAL_PIN")
    return out


def v60_review_summary(slot):
    ledger,reports=v60_ledger_replay(slot);need(ledger["complete"],"V60_REVIEW_INCOMPLETE")
    table={q:{} for q in V60_SUITES}
    for x in reports:
        if x["row"]["kind"]=="final":table[x["row"]["suite"]][x["row"]["mode"]]=x["report"]["summary"]
    gate={m:v60_accept(table["nominal"][m]) for m in V60_FINAL_MODES}
    return dict(suites=table,acceptance=gate,disposition="TRAY_PASS_REVIEW" if gate["BEST"]["passed"] or gate["FINAL"]["passed"] else "HOLD_TRAY",
                validation=[dict(rollout=x["row"]["rollout"],held=x["report"]["summary"]["held"],robot_falls=x["report"]["summary"]["robot_falls"])
                            for x in reports if x["row"]["kind"]=="validation"],
                scientific_acceptance=False,continuation_authorized=False)


def v60_restore(api,plan):
    """V51_100 actor only. The object-free critic never saw a tray, so it is new."""
    ser=api["serialization"];cp=plan["prior_v51_stage2"]["parent_checkpoint"]
    need(cp["policy"]["sha256"]==V51_RUN_FINAL_SHA and cp["ff_beta"]==V51_BETA and cp["arm_view"]==V51_VIEW,"V60_PARENT_PIN")
    raw=terrain.read_pinned(V51_SLOT/cp["policy"]["name"],{k:cp["policy"][k] for k in ("bytes","sha256")})
    return ser.msgpack_restore(raw)


def v60_init(jax,xp,key,policy):
    keys=jax.random.split(key,3);w=V60_CRITIC_WIDTHS
    value={str(i):dict(w=(xp.zeros((n,m),xp.float32) if i==2 else jax.random.normal(keys[i],(n,m),xp.float32)/math.sqrt(n)),
                       b=xp.zeros((m,),xp.float32)) for i,(n,m) in enumerate(zip(w,w[1:]))}
    p=jax.tree_util.tree_map(lambda x:xp.array(x,copy=True),policy)
    ls=np.log(np.r_[np.full(15,V60_STD[0]),np.full(14,V60_STD[1])]).astype(np.float32)
    return dict(policy=dict(p,log_std=xp.asarray(ls)),value=value)


def v60_fit(api,plan,slot,ledger):
    import mujoco
    from mujoco import mjx
    need(rt.NATIVE_AUTHORIZED and plan["schema"]==V60_SCHEMA and plan["training_authorized"] and plan["runtime_authorized"]
         and terrain.canonical(plan["training"])==terrain.canonical(v60_run_contract()),"V60_FIT_AUTH")
    nets,base_parts=pre.typed_parent(api,plan)
    files={k:(slot/k).read_bytes() for k in ("lm2_scene.xml","lm2_robot.xml")}
    for k,x in files.items():need(terrain.sha(x)==plan["geometry"]["files"][k]["sha256"],"V60_SCENE_PIN")
    norm=base_parts[0];xp=api["jp"]
    def actor(p,state):return v51_actor(xp,nets.policy_network.apply,p,dict(state=state),norm)[0]
    frozen=terrain.sha(api["serialization"].to_bytes(base_parts))
    out=v60_train(api,plan,slot,ledger,mujoco,mjx,files,actor,v60_restore(api,plan))
    need(terrain.sha(api["serialization"].to_bytes(base_parts))==frozen,"V60_R38_FROZEN")
    return out


def v60_train(api,plan,slot,ledger,mujoco,mjx,files,actor,policy):
    jax,xp,ox,ser=api["jax"],api["jp"],api["optax"],api["serialization"];host=jax.device_get
    k=v60_kernels(jax,xp,ox,mjx,mujoco,plan,files,actor,V60_LANES,V60_T)
    key,sub=jax.random.split(jax.random.PRNGKey(V60_SEED));params=v60_init(jax,xp,sub,policy)
    run=k.evaluator(V60_EVAL_LANES,V60_EVAL_T);digest=lambda p:terrain.sha(ser.to_bytes(host(p)))
    raw=ser.to_bytes(host(params["policy"]))
    terrain.record(slot/"initial_policy.json",dict(policy=dict(name="policy_INIT.msgpack",**terrain.write(slot/"policy_INIT.msgpack",raw))))
    initial=params["policy"];rows=v60_schedule()
    def evaluate(kind,rollout,p):
        row=rows[ledger.index];suite=V60_SUITES[row["suite"]];idx=ledger.begin(kind,rollout)
        mass=xp.asarray(np.resize(suite["masses"],V60_EVAL_LANES),xp.int32);mu=xp.full((V60_EVAL_LANES,),suite["mu"],xp.int32)
        m={q:np.asarray(x) for q,x in host(run(dict(policy=p),jax.random.PRNGKey(row["seed"]),mass,mu,xp.float32(suite["push"]))).items()}
        rep=dict(trace=cp_archive.archive(slot,f"v60_eval_{idx:04d}.npz",**m),summary=v60_eval_summary(m),suite=row["suite"],
                 mode=row["mode"],seed=row["seed"],policy_sha256=digest(p))
        ok=v60_collection_replay(slot,row,rep);ledger.end(idx,ok,rep)
        s=rep["summary"];print("LM2_V60_EVAL",kind,rollout,row["suite"],row["mode"],"held",s["held"],"/",s["lanes"],"falls",s["robot_falls"],
              "tilt95",s.get("tilt_p95_deg"),flush=True)
        need(ok,"V60_"+kind.upper()+"_GATE");return s
    evaluate("initial",0,params["policy"]);print("LM2_V60_TRAY_PREFLIGHT_PASS",flush=True)
    opt=k.tx.init(params);adam=0;lr=V60_LR_WARM;key,sub=jax.random.split(key);state,obs=k.start(sub);best=None;kept={}
    for rollout in range(1,V60_ROLLOUTS+1):
        learn=rollout>V60_WARM;pull=V60_ANCHOR if rollout<=V60_ANCHOR_ROLLOUTS else 0.
        if rollout==V60_WARM+1:opt=k.tx.init(params);adam=0
        idx=ledger.begin("rollout",rollout);key,sub=jax.random.split(key);before=digest(params["policy"])
        state,obs,batch,stats=k.collect(params,state,obs,sub);stats=host(stats);finite=bool(stats.pop("finite"));kls=[];vls=[];ans=[]
        for _ in range(V60_PASSES if finite else 0):
            key,sub=jax.random.split(key);perm=jax.random.permutation(sub,k.batch)
            for j in range(V60_MINIBATCHES):
                p2,o2,m=k.update(params,opt,batch,perm[j*k.minibatch:(j+1)*k.minibatch],xp.float32(lr),xp.float32(learn),initial,xp.float32(pull));m=host(m)
                if not bool(m["finite"]):finite=False;break
                params,opt=p2,o2;kls.append(float(m["kl"]));vls.append(float(m["value_loss"]));ans.append(float(m["anchor"]))
                if kls[-1]>V60_KL_STOP:break
            if not finite or kls[-1]>V60_KL_STOP:break
        nxt=v60_next_lr(lr,kls or [0.],rollout)
        rep=dict(finite=finite,kl=kls,updates=len(kls),adam_before=adam,learning_rate=lr,next_learning_rate=nxt,
                 actor_changed=digest(params["policy"])!=before,value_loss=vls[-1] if vls else None,anchor=ans[-1] if ans else None,stats={q:float(x) for q,x in stats.items()})
        ok=v60_collection_replay(slot,rows[idx],rep) if kls else False;ledger.end(idx,ok,rep);need(ok,"V60_ROLLOUT")
        adam+=len(kls);lr=nxt;del batch
        if rollout%5==0:print("LM2_V60_ROLLOUT",rollout,f"/{V60_ROLLOUTS}","drops",int(stats["drops"]),"falls",int(stats["falls"]),
                              "reward",round(float(stats["mean_reward"])*50,3),"tilt",round(float(stats["mean_tilt"]),2),"lr",lr,flush=True)
        if rollout%V60_VALIDATE_EVERY:continue
        score=v60_score(evaluate("validation",rollout,params["policy"]));tag=f"V60_{rollout}"
        pol=ser.to_bytes(host(params["policy"]));full=ser.to_bytes(host(dict(params=params,optimizer_state=opt,adam=adam,learning_rate=lr,rollout=rollout)))
        cp=dict(label=tag,rollout=rollout,adam=adam,learning_rate=lr,resume_authorized=False,
                policy=dict(name=f"policy_{tag}.msgpack",**terrain.write(slot/f"policy_{tag}.msgpack",pol)),
                fullstate=dict(name=f"fullstate_{tag}.msgpack",**terrain.write(slot/f"fullstate_{tag}.msgpack",full)))
        terrain.record(slot/f"snapshot_{rollout:04d}.json",cp)
        if best is None or score>best[0]:best=(score,cp,jax.tree_util.tree_map(xp.array,params["policy"]))
        final=cp
    actors=dict(INIT=initial,BEST=best[2],FINAL=params["policy"])
    while ledger.index<len(rows):evaluate("final",V60_ROLLOUTS,actors[rows[ledger.index]["mode"]])
    return [best[1],final]


def v60_route():
    return SimpleNamespace(RUNTIME_GO=True,SLOT=V60_SLOT,PHYSICAL=V60_PHYSICAL,ATTEMPTS=V60_ATTEMPTS,
        WATCHDOG=V60_WATCHDOG,WORKER_MODULE="research.loco_manipulation.lm2_a_v42_d0",
        admission=v60_admission,Ledger=V60Ledger,replay_ledger=v60_replay_ledger,
        checkpoints=v60_checkpoints,review_summary=v60_review_summary)


def v60_worker(slot,token):
    ns=dict(vars(train),ppo=SimpleNamespace(**{**vars(cp_ppo),"train":v60_fit}))
    return v.clone(train.worker,ns)(slot,token,route=v60_route())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true")
    group.add_argument("--run-eval",action="store_true")
    group.add_argument("--run-training",action="store_true")
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--host-plan",type=Path);parser.add_argument("--expected-head")
    parser.add_argument("--token",help=argparse.SUPPRESS)
    parser.add_argument("--phase",choices=("d0","d1","coord","coord_train","coord_v43","coord_v44","coord_v45","stage2_v50","stage2_v51","tray_v60"),default="d0")
    args=parser.parse_args(argv)
    rt.assert_host()
    need(args.phase!="coord" or args.plan,"COORD_HOST_ONLY_NO_NATIVE")
    if args.worker:
        need(args.token is not None,"EVAL_TOKEN")
        if args.worker==COORD_SLOT:return coord_worker(args.worker,args.token)
        if args.worker==V43_SLOT:return v43_worker(args.worker,args.token)
        if args.worker==V44_SLOT:return v44_worker(args.worker,args.token)
        if args.worker==V45_SLOT:return v45_worker(args.worker,args.token)
        if args.worker==V50_SLOT:return v50_worker(args.worker,args.token)
        if args.worker==V51_SLOT:return v51_worker(args.worker,args.token)
        if args.worker==V60_SLOT:return v60_worker(args.worker,args.token)
        return worker(args.worker,args.token,args.phase)
    if args.phase=="tray_v60":
        need(args.host_plan is not None and args.expected_head is not None,"V60_RUN_ARGS")
        if args.plan:
            plan,_,_,_=v60_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V60_TRAY_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                consumed_v51_stage2=plan["prior_v51_stage2"],
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"V60_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=v60_route())
    if args.phase=="stage2_v51":
        need(args.host_plan is not None and args.expected_head is not None,"V51_RUN_ARGS")
        if args.plan:
            plan,_,_,_=v51_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V51_STAGE2_CONDITIONAL_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                consumed_v50_stage2=plan["prior_v50_stage2"],
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"V51_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=v51_route())
    if args.phase=="stage2_v50":
        need(args.host_plan is not None and args.expected_head is not None,"V50_RUN_ARGS")
        if args.plan:
            plan,_,_,_=v50_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V50_COORD_CONDITIONAL_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                consumed_v45_coord=plan["prior_v45_coord"],
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"V50_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=v50_route())
    if args.phase=="coord_v45":
        need(args.host_plan is not None and args.expected_head is not None,"V45_RUN_ARGS")
        if args.plan:
            plan,_,_,_=v45_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V45_COORD_CONDITIONAL_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                consumed_v44_coord=plan["prior_v44_coord"],
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"V45_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=v45_route())
    if args.phase=="coord_v44":
        need(args.host_plan is not None and args.expected_head is not None,"V44_RUN_ARGS")
        if args.plan:
            plan,_,_,_=v44_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V44_COORD_CONDITIONAL_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                consumed_v43_coord=plan["prior_v43_coord"],
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"V44_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=v44_route())
    if args.phase=="coord_v43":
        need(args.host_plan is not None and args.expected_head is not None,"V43_RUN_ARGS")
        if args.plan:
            plan,_,_,_=v43_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V43_COORD_CONDITIONAL_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                consumed_v42_coord=plan["prior_v42_coord"],
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"V43_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=v43_route())
    if args.phase=="coord_train":
        need(args.host_plan is not None and args.expected_head is not None,"COORD_RUN_ARGS")
        if args.plan:
            plan,_,_,_=coord_admission(args.host_plan,args.expected_head)
            print(terrain.canonical(dict(status="HOST_V42_COORD_CONDITIONAL_PPO_PLAN_COMPLETE",
                source=plan["source"],plan_sha256=terrain.sha(terrain.canonical(plan)),
                contract=plan["training"],native_controls=0,optimizer_updates=0,training_transitions=0)).decode(),end="")
            return
        need(args.run_training,"COORD_RUN_MODE")
        return train.supervise(args.host_plan,args.expected_head,route=coord_route())
    need(not args.run_training,"COORD_ONLY_TRAIN")
    need(args.host_plan is not None and args.expected_head is not None,"EVAL_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head,args.phase)
        print(terrain.canonical(dict(status="HOST_V42_"+args.phase.upper()+"_PLAN_COMPLETE",source=plan["source"],
             plan_sha256=terrain.sha(terrain.canonical(plan)),contract=(plan["contract"] if args.phase=="coord" else contract(args.phase)),
             **({"offline_review":plan["offline_review"]} if args.phase=="coord" else {}),
             checkpoint_validation=plan["checkpoint_validation"],native_controls=0,
             optimizer_updates=0,training_transitions=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head,args.phase)


if __name__=="__main__":main()
