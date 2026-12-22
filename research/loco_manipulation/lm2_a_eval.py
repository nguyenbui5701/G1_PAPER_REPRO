"""One Owner-authorized deterministic LM2-A matched evaluation; no learning."""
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
from . import lm2_a_contract as a, lm2_a_binding as b, lm2_a_preflight as pre, lm2_a_train as train
from research.active_recovery import terrain_runtime as terrain

need = lm2.need
PARENT = "a23f468ebcce63b3bf728625587066ee8dc0534d"
PARENT_TREE = "d395ecf446b16d5c3c7908748f08ecebfc7f7fa5"
SCHEMA = "IARL_LM2_A_EVAL_ONCE_1"
SLOT = terrain.STORAGE / ("iarl_lm2-a_eval_once_" + prior.HOST_SHA)
MODES = ("R38", "A10", "A20")
CAP, H, DEADLINE = 72000, a.EVAL_HORIZON, 1800
MANIFEST_SHA = "870a26020957393410dbe44d21569155af29beeedf9340fc48d1a99d8bed1588"
PLAN_SHA = "bf5e86999050b45cc9d6013b7230e44348fc7e54260aa5103fbe7a4c7d8667d5"
INV_SHA = train.R2_PINS["compiled_inventory.json"][1]
FILES = {"research/loco_manipulation/" + k for k in
         ("lm2_a_eval.py", "test_lm2_a_eval.py", "launch.sh", "LM2_DESIGN.md")}
OLD_BLOBS = {**train.OLD_BLOBS,
             "research/loco_manipulation/lm2_a_train.py": "9f43886de14d447bbaa8b1afb115af012b6f07e8"}
GATES = (*pre.GATES, "terrain_valid")
SHAPES = {**{k: () for k in GATES}, **{k: () for k in
          ("active", "valid", "done", "terminal", "truncation", "steps", "command_id", "pose_seed",
           "height", "slip", "penetration", "joint_excess", "ctrl_excess", "reward", "native_reward", "delta")},
          **{k: (3,) for k in ("tracking2", "command_pre", "command_post", "actor_command", "critic_command")},
          **{k: (2,) for k in ("holder_error", "world_tilt", "pelvis_tilt")},
          **{k: (29,) for k in ("action", "ctrl", "target", "force", "actuator_force")},
          "qpos": (36,), "qvel": (35,)}
RESET_SHAPES = dict(qpos=(36,), qvel=(35,), actor=(103,), critic=(216,), rng=(2,), phase_dt=(1,), phase=(2,))


def schedule():
    conditions = a.evaluation_conditions()
    rows = []
    for g in range(8):
        command_id, kind = g // 2, ("pose", "nominal")[g % 2]
        c = [dict(x, command=list(x["command"])) for x in conditions
             if x["command_id"] == command_id and x["reset_kind"] == kind]
        for mode in MODES[g % 3:] + MODES[:g % 3]:
            rows.append(dict(index=len(rows), group=g, mode=mode,
                             command_id=command_id, reset_kind=kind, command=list(a.COMMANDS[command_id]),
                             conditions=c, charged_controls=len(c)*H))
    return rows


def contract():
    return dict(schema=SCHEMA, episodes=144, horizon=H, controls_cap=CAP,
                seed_range=[a.EVAL_SEED, a.EVAL_SEED+47], modes=list(MODES), batches=24,
                trials_per_command=dict(pose=8, nominal=4), settle_controls=dict(pose=50, nominal=100),
                deterministic=True, shared_reset=True, autoreset=False,
                holder_rmse_m=a.HOLDER_RMSE_LIMIT_M, holder_world_tilt_p95_deg=a.HOLDER_TILT_P95_LIMIT_DEG,
                tracking_abs_margin=list(a.TRACKING_ABS_MARGIN), tracking_relative_margin=.1,
                reference_holder_gate=False, training_authorized=False, optimizer_updates=0,
                runtime_authorized=True, matched_eval_authorized=True, watchdog_seconds=DEADLINE,
                output_cap=terrain.OUTPUT_CAP, log_cap=rt.LOG_CAP, free_reserve=rt.FREE_RESERVE,
                gpu_cap_mib=rt.GPU_CAP, gpu_scheduling="owner_manual_no_process_probe")


def source_check(head):
    root = rt.ROOT
    need(rt.git(root, "symbolic-ref", "--short", "HEAD")==rt.BRANCH
         and rt.git(root, "rev-parse", "HEAD")==head
         and rt.git(root, "rev-list", "--parents", "-n", "1", "HEAD").split()==[head, PARENT]
         and rt.git(root, "rev-parse", PARENT+"^{tree}")==PARENT_TREE
         and not rt.git(root, "status", "--porcelain", "--untracked-files=no"), "EVAL_SOURCE")
    changed = set(rt.git(root, "diff", "--name-only", PARENT, "HEAD").splitlines())
    need(FILES <= changed <= FILES | lm2.GOVERNANCE, "EVAL_SCOPE")
    for k, h in {**OLD_BLOBS, **{f: rt.git(root, "rev-parse", "HEAD:"+f) for f in FILES}}.items():
        f = root/k
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==h, "EVAL_BLOB_"+k)
    return dict(head=head, tree=rt.git(root, "rev-parse", "HEAD^{tree}"))


def retained_training(slot=None):
    slot = train.SLOT if slot is None else Path(slot)
    need(slot.is_dir() and not slot.is_symlink(), "EVAL_TRAIN_SLOT")
    paths = sorted(slot.iterdir())
    need(len(paths)==1691 and all(p.is_file() and not p.is_symlink() for p in paths), "EVAL_TRAIN_FILES")
    manifest = {p.name: terrain.receipt(p) for p in paths}
    need(terrain.sha(terrain.canonical(manifest))==MANIFEST_SHA
         and manifest["plan.json"]["sha256"]==PLAN_SHA
         and manifest["compiled_inventory.json"]["sha256"]==INV_SHA, "EVAL_TRAIN_MANIFEST")
    plan, terminal, report, done, claim, worker = (json.loads((slot/k).read_bytes()) for k in
        ("plan.json", "terminal.json", "training.json", "worker_complete.json", "claim.json", "worker_claim.json"))
    ledger = train.replay_ledger(slot)
    checkpoints = train.checkpoints(slot)
    need(plan["source"]==dict(head=PARENT, tree=PARENT_TREE)
         and plan["training"]==train.contract()
         and claim["plan_sha256"]==worker["plan_sha256"]==terminal["plan_sha256"]==PLAN_SHA
         and done==dict(status="COMPLETE_TRAINING", training=manifest["training.json"])
         and terminal["status"]=="COMPLETE_TRAINING" and terminal["error"] is None and terminal["worker_rc"]==0
         and ledger==report["ledger"] and ledger["complete"]
         and all(terminal[k]==v for k,v in ledger.items())
         and ledger["charged_controls"]==train.PHYSICAL and ledger["optimizer_updates"]==train.ATTEMPTS
         and ledger["training_transitions"]==a.budget()["training_transitions"]
         and checkpoints==report["checkpoints"] and report["parent_selected"] is None
         and not report["scientific_acceptance"] and not report["matched_eval_authorized"], "EVAL_TRAIN_REPLAY")
    return dict(manifest_sha256=MANIFEST_SHA, files=len(paths), plan_sha256=PLAN_SHA,
                source=plan["source"], ledger=ledger, checkpoints=checkpoints,
                compiled_inventory=manifest["compiled_inventory.json"])


def admission(host_path, head):
    rt.assert_host()
    return admission_material(host_path,source_check(head))


def admission_material(host_path,current):
    """Read-only exact historical material; never grants runtime by itself."""
    rt.assert_host()
    retained = retained_training()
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
    parents = rt.checkpoint_inventory(Path(old["checkpoints"]["m37_root"]), np.asarray(mechanics["default_pose"],np.float32))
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
    plan = dict(r2_plan, source=current, schema=SCHEMA, evaluation=contract(), prior_training=retained,
                lm2_host_path=str(host_path), runtime_authorized=True, training_authorized=False,
                matched_eval_authorized=True, optimizer_updates=0, training_transitions=0,
                scientific_acceptance=False,parent_selected=None)
    rt.assert_host()
    return plan, raw, files, env


def step_valid(xp, t, job, default, caps, acaps, alim):
    good = xp.ones_like(t["done"],dtype=bool)
    for k, shape in SHAPES.items():
        finite = xp.isfinite(t[k])
        good = good & (xp.all(finite,axis=-1) if shape else finite)
    for k in GATES:
        good = good & (t[k]==1)
    cmd = xp.asarray(job["command"],xp.float32)
    for k in ("command_pre", "command_post", "actor_command", "critic_command"):
        good = good & xp.all(t[k]==cmd,axis=-1)
    good = good & (t["command_id"]==job["command_id"]) & (t["pose_seed"]==int(job["reset_kind"]=="pose"))
    good = good & ((t["done"]==0)|(t["done"]==1)) & (t["terminal"]==t["done"]) & (t["truncation"]==0)
    target = default + .5*t["action"]
    good = good & xp.all(xp.abs(t["action"])<=1.000001,axis=-1)
    for k in ("ctrl","target"):
        good = good & xp.all(xp.abs(t[k]-target)<=2e-6,axis=-1)
    for k, limit, limited in (("force",caps,xp.ones((29,),bool)),("actuator_force",acaps,alim)):
        tol = xp.maximum(.001,1e-5*xp.max(xp.abs(limit),axis=-1))
        good = good & xp.all(~limited | ((t[k]>=limit[:,0]-tol)&(t[k]<=limit[:,1]+tol)),axis=-1)
    return (good & (t["penetration"]>=-.08) & (xp.abs(t["reward"]-(t["native_reward"]+t["delta"]))<=2e-6)
            & xp.all(t["tracking2"]>=0,axis=-1) & xp.all(t["holder_error"]>=0,axis=-1)
            & xp.all((t["world_tilt"]>=0)&(t["world_tilt"]<=math.pi+1e-6),axis=-1)
            & xp.all((t["pelvis_tilt"]>=0)&(t["pelvis_tilt"]<=math.pi+1e-6),axis=-1))


def native_run(jax, jp, env, inference, params, init, job, default, caps, acaps, alim):
    """lax.map, not vmap: each lane's conditional physically stops stepping."""
    def lane(s):
        def tick(carry, index):
            state, alive = carry
            def active(state):
                action, _ = inference(params, deterministic=True)(state.obs, jax.random.PRNGKey(0))
                old_cmd = state.info["command"]
                post = env.step(state, action)
                i, m, d = post.info, post.metrics, post.data
                terms = b.actual_terms(jp,env.env,post)
                t = {k: i[k] for k in pre.GATES}
                t.update(terrain_valid=m["terrain_valid"], active=1., valid=0., done=post.done,
                         terminal=i["lm2_terminal"], truncation=i["truncation"], steps=i["steps"],
                         command_id=i["lm2_command_id"], pose_seed=i["lm2_pose_seed"],
                         command_pre=old_cmd,command_post=i["command"],actor_command=post.obs["state"][9:12],
                         critic_command=post.obs["privileged_state"][9:12], action=action,ctrl=d.ctrl,
                         target=i["motor_targets"],force=d.qfrc_actuator[6:35],actuator_force=d.actuator_force,
                         qpos=d.qpos,qvel=d.qvel,tracking2=jp.stack([m["terrain_tracking_"+k+"2"] for k in ("x","y","yaw")]),
                         holder_error=terms["holder_error_m"],world_tilt=terms["holder_world_tilt_rad"],
                         pelvis_tilt=terms["holder_pelvis_tilt_rad"],height=m["terrain_height"],slip=m["terrain_slip"],
                         penetration=m["terrain_min_plane_dist"],joint_excess=m["terrain_joint_excess"],
                         ctrl_excess=m["terrain_ctrl_excess"],reward=post.reward,
                         native_reward=i["lm2_native_reward"],delta=i["lm2_delta"])
                t = {k: jp.asarray(t[k],jp.float32) for k in SHAPES}
                ok = step_valid(jp,t,job,default,caps,acaps,alim)&(t["steps"]==index+1)
                t["valid"] = ok.astype(jp.float32)
                return (post,ok&(post.done==0)),t
            def inactive(state):
                return (state,jp.asarray(False)),{k:jp.zeros(shape,jp.float32) for k,shape in SHAPES.items()}
            return jax.lax.cond(alive,active,inactive,state)
        _, trace = jax.lax.scan(tick,(s,jp.asarray(True)),jp.arange(H))
        return trace
    return jax.lax.map(lane,init)


def reduce_trace(t, job, default, caps, acaps, alim):
    n = len(job["conditions"])
    need(set(t)==set(SHAPES) and all(v.shape==(n,H)+SHAPES[k] and v.dtype==np.float32 for k,v in t.items()),"EVAL_TRACE_SCHEMA")
    for k in ("active","valid"):
        need(np.all((t[k]==0)|(t[k]==1)), "EVAL_TRACE_MASK")
    active, valid = t["active"]==1, t["valid"]==1
    good = step_valid(np,t,job,default,caps,acaps,alim)&(t["steps"]==np.arange(1,H+1))
    need(np.array_equal(valid,active&good) and active[:,0].all() and
         np.array_equal(active[:,1:],active[:,:-1]&valid[:,:-1]&(t["done"][:,:-1]==0)),
         "EVAL_TRACE_PREFIX")
    need(all(np.all(v[~active]==0) for v in t.values()), "EVAL_INACTIVE_NONZERO")
    rows = []
    for i,c in enumerate(job["conditions"]):
        full = bool(np.all(active[i]&valid[i]&(t["done"][i]==0)))
        fault = np.flatnonzero(active[i]&~valid[i])
        stop = np.flatnonzero(active[i]&(t["done"][i]!=0))
        row = dict(**c,mode=job["mode"],survived=full,active_controls=int(active[i].sum()),
                   valid_controls=int(valid[i].sum()), first_fault=None if not len(fault) else int(fault[0])+1,
                   terminal_control=None if not len(stop) else int(stop[0])+1, metrics=None, holder_pass=False)
        if full:
            def arr(k): return t[k][i,c["settle_controls"]:].astype(np.float64)
            def rms(k): return np.sqrt(np.mean(arr(k)**2,axis=0)).tolist()
            metrics = dict(tracking_rmse=np.sqrt(np.mean(arr("tracking2"),axis=0)).tolist(),
                           holder_rmse_m=rms("holder_error"),
                           world_tilt_p95_deg=np.rad2deg(np.percentile(arr("world_tilt"),95,axis=0)).tolist(),
                           pelvis_tilt_p95_deg=np.rad2deg(np.percentile(arr("pelvis_tilt"),95,axis=0)).tolist(),
                           mean_slip=float(arr("slip").mean()),mean_reward=float(arr("reward").mean()),
                           min_height=float(t["height"][i].min()), max_joint_excess=float(t["joint_excess"][i].max()),
                           max_ctrl_excess=float(t["ctrl_excess"][i].max()),
                           joint_force_p95_nm=np.percentile(np.abs(arr("force")),95,axis=0).tolist(),
                           joint_reserve_fraction=(1-np.percentile(np.abs(arr("force")),95,axis=0)/
                                                   np.max(np.abs(caps),axis=-1)).tolist())
            row.update(metrics=metrics, holder_pass=bool(max(metrics["holder_rmse_m"])<=a.HOLDER_RMSE_LIMIT_M and
                          max(metrics["world_tilt_p95_deg"])<=a.HOLDER_TILT_P95_LIMIT_DEG))
        rows.append(row)
    return rows


def report_rows(rows):
    lookup = {(r["mode"],r["condition"]):r for r in rows}
    need(len(lookup)==len(rows), "EVAL_DUPLICATE")
    full = len(rows)==144 and set(lookup)=={(m,i) for m in MODES for i in range(48)}
    reference_ok = full and all(lookup["R38",i]["survived"] for i in range(48))
    candidates = {}
    for m in MODES[1:]:
        cohort = [r for r in rows if r["mode"]==m]
        pairs = []
        for r in cohort:
            ref = lookup.get(("R38",r["condition"]))
            track = bool(ref and ref["survived"] and r["survived"] and a.tracking_retained(
                np,np.asarray(ref["metrics"]["tracking_rmse"]),np.asarray(r["metrics"]["tracking_rmse"])))
            pairs.append(dict(condition=r["condition"],tracking_pass=track,
                              holder_pass=r["holder_pass"],survived=r["survived"],
                              pass_all=track and r["holder_pass"] and r["survived"]))
        candidates[m] = dict(episodes=len(cohort),survived=sum(r["survived"] for r in cohort),
                             holder_pass=sum(r["holder_pass"] for r in cohort),
                             tracking_pass=sum(p["tracking_pass"] for p in pairs), pairs=pairs,
                             pass_all=reference_ok and len(pairs)==48 and all(p["pass_all"] for p in pairs))
    disposition = ("INCOMPLETE" if not full else "HOLD_REFERENCE" if not reference_ok else
                   "CANDIDATE_PASS_REVIEW" if any(x["pass_all"] for x in candidates.values()) else "HOLD_POSE_COMPATIBILITY")
    return dict(disposition=disposition,reference_ok=reference_ok,
                reference_survived=sum(r["survived"] for r in rows if r["mode"]=="R38"),
                candidates=candidates,episodes=len(rows),rows=rows,scientific_acceptance=False,parent_selected=None)


def save_npz(path, arrays):
    import io
    buf=io.BytesIO();np.savez_compressed(buf,**arrays)
    data=buf.getvalue();need(len(data)<=rt.LOG_CAP,"EVAL_TRACE_CAP")
    terrain.write(path,data)
    return terrain.receipt(path)


def load_npz(path, pin):
    terrain.read_pinned(path,pin)
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def validate_reset(w, job, pose):
    n=len(job["conditions"])
    need(set(w)==set(RESET_SHAPES) and all(v.shape==(n,)+RESET_SHAPES[k] and np.isfinite(v).all()
         for k,v in w.items()),"EVAL_RESET_SCHEMA")
    cmd=np.broadcast_to(np.asarray(job["command"],np.float32),(n,3))
    abi.check_observation({"state":w["actor"],"privileged_state":w["critic"]},cmd)
    need(np.allclose(w["phase"],np.asarray([0.,np.pi],np.float32),rtol=0,atol=1e-6),
         "EVAL_INITIAL_PHASE")
    freq=w["phase_dt"]/(2*np.pi*a.DT)
    if job["reset_kind"]=="pose":
        need(np.all(w["qpos"][:,7:]==np.asarray(pose,np.float32)) and np.all(w["qvel"]==0)
             and np.allclose(freq,1.375,rtol=0,atol=1e-6),"EVAL_POSE_RESET")
    else:
        need(np.all((freq>=1.25-1e-6)&(freq<=1.5+1e-6)),"EVAL_NOMINAL_FREQ")


def full_digest(jax, state):
    leaves = [np.asarray(v) for v in jax.tree_util.tree_leaves(state)]
    return terrain.sha(terrain.canonical([dict(shape=list(v.shape),dtype=str(v.dtype),
                                                sha256=terrain.sha(v.tobytes())) for v in leaves]))


def dispatch_path(slot,job,kind):
    return slot/f"batch_{job['index']:02d}_{kind}.json"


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
                completed_episodes=len(rows),complete=completed==24,accounting_verified=True),report_rows(rows)


def policy_pins(plan):
    return dict(R38=a.R38_POLICY_SHA256,**{c["label"]:c["policy"]["sha256"] for c in plan["prior_training"]["checkpoints"]})


def read_constants(slot,plan):
    d=json.loads((slot/"constants.json").read_bytes())
    default,caps,acaps,alim=(np.asarray(d[k],dtype=bool if k=="alim" else np.float32) for k in ("default","caps","acaps","alim"))
    need(default.shape==(29,) and caps.shape==acaps.shape==(29,2) and alim.shape==(29,)
         and np.array_equal(default,np.asarray(plan["geometry"]["base_default_pose"],np.float32))
         and np.isfinite(caps).all() and np.isfinite(acaps).all() and np.all(caps[:,0]<0) and np.all(caps[:,1]>0),
         "EVAL_CONSTANTS")
    # Bind these to the separately authenticated compiled inventory.
    inv=json.loads((slot/"compiled_inventory.json").read_bytes())
    need(terrain.sha(terrain.canonical(inv))==INV_SHA
         and np.array_equal(caps,np.asarray(inv["jnt_actfrcrange"][1:],np.float32))
         and np.array_equal(acaps,np.asarray(inv["actuator_forcerange"],np.float32))
         and np.array_equal(alim,np.asarray(inv["actuator_forcelimited"],bool)), "EVAL_INVENTORY")
    return default,caps,acaps,alim


def restore(api, plan, slot):
    from m462_typed_orbax_stage import checkpoint_parts
    jax,ser=api["jax"],api["serialization"]
    nets,original=pre.typed_parent(api,plan)
    policies={"R38":original}
    counts={"R38":a.R38_NORMALIZER_COUNT}
    for c in plan["prior_training"]["checkpoints"]:
        rec=c["policy"]
        raw=terrain.read_pinned(train.SLOT/rec["name"],rec)
        rt.policy_schema(raw,c["normalizer_count"])
        decoded=checkpoint_parts(ser.msgpack_restore(raw))
        typed=tuple(ser.from_state_dict(x,y) for x,y in zip(original,decoded))
        for x,y in zip(decoded,typed):
            terrain.exact(jax,np,x,ser.to_state_dict(y),"EVAL_TYPED_"+c["label"])
        need(float(np.asarray(typed[0].count))==c["normalizer_count"],"EVAL_NORMALIZER")
        policies[c["label"]]=typed;counts[c["label"]]=c["normalizer_count"]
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
        group=jobs[g*3:g*3+3];job=group[0]
        cfg=api["locomotion"].get_default_config(api["ENV"])
        need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and
             cfg.push_config.enable and float(cfg.action_scale)==.5,"EVAL_ORIGINAL_CONFIG")
        cfg.push_config.enable=False
        e=b.build(rt.ROOT,cfg,plan["geometry"],reset_kind=job["reset_kind"],fixed_command=tuple(job["command"]))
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
         and not plan["training_authorized"] and plan["runtime_authorized"],"EVAL_CLAIM")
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
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_a_eval",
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
                             c["label"]:c["normalizer_count"] for c in plan["prior_training"]["checkpoints"]})),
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
                  optimizer_updates=0,training_transitions=0,plan_sha256=terrain.sha(raw),**ledger)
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
             plan_sha256=terrain.sha(terrain.canonical(plan)),contract=contract(),native_controls=0,
             optimizer_updates=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":main()
