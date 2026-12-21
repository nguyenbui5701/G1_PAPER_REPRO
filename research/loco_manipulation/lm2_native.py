"""Owner GO — one-use LM2-R1 unloaded matched diagnostic; no SGD or retry.

Runs only on the pinned Lab environment, after exact host receipt admission.
The worker and its independent host replay share a prospective gate reducer.
"""
from __future__ import annotations

import argparse
import ctypes
import io
import json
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

from . import interface as abi, lm2, runtime as rt, lm2_binding as binding
from research.active_recovery import terrain_runtime as terrain

HOST_SOURCE="56366110d128232a4ea67835d763a22b653a73ff"
HOST_TREE="bef206479d3b91fd3dc4930ea6910e26e5b98ccd"
HOST_SHA="d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731"
HOST_BYTES=8316
PRIOR_SOURCE="6497fb59c13f4cdd39242096a124d68220b74804"
PRIOR_TREE="bd97f6070cb52a3db0ca19352c55e2b201c194fa"
PRIOR_SLOT=terrain.STORAGE/("iarl_lm2_native_once_"+HOST_SHA)
PRIOR_PINS={
    "plan.json": (41876,"407894b42bb2946d7a81853c12a71d9ab73a4451c2f22318d5983704ab01fcb6"),
    "terminal.json": (391,"241184f6b23ee1254b42f47a39031dfcf3a4f1f9cd787ab35e31cd0d522109aa"),
    "evaluation.json": (19616,"fd45d8dc587d768478533a2c9d8d34c899998f63a1524c0ef986a64642cd38e6"),
    "batch_00_result.json": (1332,"f4cdefba3c90a5587d1344fdff00c8ecfaded77ed3708d0c35d7e01436e72480"),
    "batch_01_result.json": (18222,"9c44f1a4bc0afb5510984d1bbdabe38c06d95229bd826828e30e1910493f4208"),
}
# Never reuse the consumed LM2 slot, even though the geometry host receipt is identical.
SLOT=terrain.STORAGE/("iarl_lm2-r1_native_once_"+HOST_SHA)
FILES={"research/loco_manipulation/"+n for n in
       ("lm2_native.py","test_lm2.py","LM2_DESIGN.md","launch.sh")}
CAP=8000
LANES=4
MODES=("frozen_R38","arm_pose_blend")
COMMAND_INDICES=(0,1)
SCHEMA="IARL_LM2_R1_NATIVE_ONCE_1"


def revision_contract():
    return dict(schema=SCHEMA,diagnostic_only=True,loaded=False,terrain="flat",
                push=False,auto_reset=False,seed=lm2.PILOT_SEED,command_indices=list(COMMAND_INDICES),
                modes=list(MODES),reset="same_pose_seeded_state_zero_velocity",episodes=16,
                horizon=500,controls=CAP,optimizer_updates=0,training_transitions=0,
                fixed_arm_only_diagnostic=True,LM3_authorized=False)


def retained_prior(slot=None):
    """Authenticate the already-consumed LM2 stop; never replay its native run."""
    slot=PRIOR_SLOT if slot is None else Path(slot)
    pins={k:dict(bytes=n,sha256=h) for k,(n,h) in PRIOR_PINS.items()}
    data={k:json.loads(terrain.read_pinned(slot/k,pin)) for k,pin in pins.items()}
    p,t,e=(data[k] for k in ("plan.json","terminal.json","evaluation.json"))
    need(p["source"]==dict(head=PRIOR_SOURCE,tree=PRIOR_TREE) and
         t["plan_sha256"]==pins["plan.json"]["sha256"] and
         t["status"]==e["status"]=="STOP_TECHNICAL" and
         t["charged_controls"]==e["charged_controls"]==1000 and
         t["completed_batches"]==2 and t["optimizer_updates"]==t["training_transitions"]==0 and
         not e["scientific_acceptance"] and e["parent_selected"] is None,"PRIOR_LM2_STOP")
    rows=[]
    for i in range(2):
        b=data[f"batch_{i:02d}_result.json"]
        need(terrain.receipt(slot/f"batch_{i:02d}_trace.npz")==b["trace"],"PRIOR_TRACE")
        rows.extend(b["rows"])
    need(rows==e["rows"] and len(rows)==8 and not any(r["survived"] for r in rows) and
         all(not r["invalid"] for r in rows[:4]) and
         all(r["invalid"] and r["fault_counts"]["penetration_ok"]==1 for r in rows[4:]),"PRIOR_ROWS")
    return dict(source=p["source"],receipts=pins,status=t["status"],charged_controls=1000,
                episodes=8,survived=0)


def need(ok,label):lm2.need(ok,label)


def schedule():
    jobs=[(mode,i,500) for i in COMMAND_INDICES for mode in MODES]
    return [dict(index=i,mode=m,command_index=c,command=list(rt.COMMANDS[c]),
                 episodes=LANES,horizon=h,charged_controls=LANES*h)
            for i,(m,c,h) in enumerate(jobs)]


def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH and
         rt.git(root,"rev-parse","HEAD")==head and
         rt.git(root,"rev-list","--parents","-n","1","HEAD").split()==[head,PRIOR_SOURCE] and
         rt.git(root,"rev-parse",PRIOR_SOURCE+"^{tree}")==PRIOR_TREE and
         rt.git(root,"rev-parse",HOST_SOURCE+"^{tree}")==HOST_TREE and
         not rt.git(root,"status","--porcelain","--untracked-files=no"),"NATIVE_SOURCE")
    delta=set(rt.git(root,"diff","--name-only",PRIOR_SOURCE,"HEAD").splitlines())
    need(FILES<=delta<=FILES|lm2.GOVERNANCE,"NATIVE_DIFF")
    for name in FILES | {"research/loco_manipulation/"+n for n in
                          ("lm2.py","lm2_binding.py","runtime.py","interface.py","evaluation.py")}:
        p=root/name
        need(p.is_file() and not p.is_symlink() and
             abi.blob(p.read_bytes())==rt.git(root,"rev-parse","HEAD:"+name),"NATIVE_BLOB_"+name)
    for name,sha in rt.LEGACY_PINS.items():
        need(abi.blob((root/name).read_bytes())==sha,"LEGACY_"+name)
    return dict(head=head,tree=rt.git(root,"rev-parse","HEAD^{tree}"))


def read_lm2_host(path):
    path=Path(path)
    need(path.is_absolute() and path.resolve()==path and (path.parent==SLOT or (path.parent.name.startswith("iarl_lm2_host_") and path.parent.parent==terrain.STORAGE))
         and path.name=="host_plan.json","HOST_PATH")
    raw=terrain.read_pinned(path,dict(bytes=HOST_BYTES,sha256=HOST_SHA))
    host=json.loads(raw)
    need(host["source"]==dict(head=HOST_SOURCE,tree=HOST_TREE) and
         host["schema"]=="IARL_LM2_HOST_1" and host["contract"]==lm2.pilot_contract() and
         host["host_sha256"]==rt.HOST_SHA and
         not any(host[k] for k in ("physics_model_compiled","pose_native_tested","actual_tray_tested")),"HOST_SCHEMA")
    files={k:terrain.read_pinned(path.parent/k,r) for k,r in host["geometry"]["files"].items()}
    return host,raw,files


def original_receipt():
    matches=[]
    for p in terrain.STORAGE.glob("iarl_lm1_host_*/host_plan.json"):
        if p.is_file() and terrain.sha(p.read_bytes())==rt.HOST_SHA:matches.append(p)
    need(len(matches)==1,"UNIQUE_LM1_HOST")
    return rt.host_receipt(matches[0])


def geometry_delta(a,b):
    """Exact schema/integers/flags and tight float-only host recompute tolerance.

    The receipt and generated XML remain byte-pinned. Float64 SVD/FD
    diagnostics can differ in the last bits with BLAS implementations.
    """
    if isinstance(a,dict):
        need(isinstance(b,dict) and a.keys()==b.keys(),"GEOMETRY_SCHEMA")
        return max((geometry_delta(v,b[k]) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        need(isinstance(b,list) and len(a)==len(b),"GEOMETRY_SCHEMA")
        return max((geometry_delta(x,y) for x,y in zip(a,b)),default=0.)
    if type(a) is float:
        need(type(b) is float and np.isfinite([a,b]).all() and abs(a-b)<=1e-9,"GEOMETRY_FLOAT")
        return abs(a-b)
    need(type(a) is type(b) and a==b,"GEOMETRY_EXACT")
    return 0.


def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    prior=retained_prior()
    host,raw,files=read_lm2_host(host_path)
    old,_=original_receipt()
    playground=Path(old["playground_path"])
    menagerie=playground/"mujoco_playground/external_deps/mujoco_menagerie"
    need(rt.git(playground,"rev-parse","HEAD")==abi.PLAYGROUND_PIN and not rt.git(playground,"status","--porcelain") and
         rt.git(menagerie,"rev-parse","HEAD")==rt.MENAGERIE_PIN and
         not rt.git(menagerie,"status","--porcelain","--untracked-files=no"),"UPSTREAM")
    mechanics=abi.inspect_playground(playground)
    need(mechanics==old["mechanics"],"MECHANICS")
    parents=rt.checkpoint_inventory(Path(old["checkpoints"]["m37_root"]),np.asarray(mechanics["default_pose"],np.float32))
    need(parents==old["checkpoints"] and lm2.retained_confirmation()==host["retained_confirmation"],"EVIDENCE")
    # Same pinned Lab Python; rerender the exact new geometry, independently
    # checking both static plan and XML file bytes against the supplied receipt.
    g,newfiles=lm2.static_plan((playground/lm2.SCENE).read_bytes(),(playground/lm2.ROBOT).read_bytes())
    delta=geometry_delta(g,host["geometry"])
    need(files==newfiles,"GEOMETRY_XML_DRIFT")
    env,boot=rt.bootstrap_host(old)
    confirm=json.loads((rt.CONFIRM_SLOT/"plan.json").read_bytes())
    need(boot==confirm["native_bootstrap"],"BOOTSTRAP_DRIFT")
    plan=dict(old,source=current,schema=SCHEMA,runtime_authorized=True,
              prior_lm2=prior,r1_contract=revision_contract(),
              commands=[list(rt.COMMANDS[i]) for i in COMMAND_INDICES],policy_modes=list(MODES),
              repeats=LANES,eval_episodes=16,unique_reset_lanes=8,seed=lm2.PILOT_SEED,horizon=500,
              host_plan_sha256=HOST_SHA,lm1_host_sha256=rt.HOST_SHA,geometry=host["geometry"],static_recompute_max_abs_delta=delta,
              lm2_contract=host["contract"],native_bootstrap=boot,schedule=schedule(),
              dispatched_controls_cap=CAP,optimizer_updates=0,training_transitions=0,
              gpu_scheduling="owner_manual_no_process_probe",scientific_acceptance=False,parent_selected=None)
    rt.assert_host()
    return plan,raw,files,env


def reset_witness(init):
    return {k:np.asarray(v) for k,v in dict(qpos=init.data.qpos[:,:36],qvel=init.data.qvel[:,:35],
            actor=init.obs["state"],critic=init.obs["privileged_state"],rng=init.info["rng"]).items()}


def digest_reset(w):
    return {k:terrain.sha(v.tobytes()) for k,v in w.items()}


def matched_reset(a,b,*,cross_model=False):
    for k in ("qpos","qvel","rng"):
        abi.exact_array(a[k],b[k],"LM2_RESET_"+k)
    for k in ("actor","critic"):
        # Across two physical models, forward sensors may differ even before
        # the first action. Do not replace observations to fake equivalence.
        # Actor must have identical actual numeric values; record critic drift.
        if not cross_model:abi.exact_array(a[k],b[k],"LM2_RESET_"+k)
        else:
            need(a[k].shape==b[k].shape and np.isfinite(a[k]).all() and np.isfinite(b[k]).all(),"MATCHED_OBS")
            if k=="actor":need(np.allclose(a[k],b[k],rtol=0,atol=1e-6),"ACTOR_RESET_DRIFT")
    return dict(qpos_qvel_rng_exact=True,actor_max_abs=float(np.max(np.abs(a["actor"]-b["actor"]))),
                critic_max_abs=float(np.max(np.abs(a["critic"]-b["critic"]))),
                actor_bytes_exact=a["actor"].tobytes()==b["actor"].tobytes(),
                critic_bytes_exact=a["critic"].tobytes()==b["critic"].tobytes())


def native_scan(jax,jp,env,inference,params,init,action_mode,geometry,horizon):
    e=env.env
    need(not e._lm2_loaded and horizon==500,"R1_SCAN_ONLY")
    default=jp.asarray(geometry["base_default_pose"],jp.float32)
    desired=jp.asarray(geometry["pose_adapter_normalized_target"],jp.float32)
    fixed=jp.broadcast_to(desired,(LANES,29))
    target=jp.asarray([i["target_pelvis_m"] for i in geometry["ik"]],jp.float32)
    cap=jp.asarray(e.mj_model.jnt_actfrcrange[1:30],jp.float32)
    acap=jp.asarray(e.mj_model.actuator_forcerange,jp.float32)
    alim=jp.asarray(e.mj_model.actuator_forcelimited,bool)
    vstep=jax.vmap(env.step)
    policy=inference(params,deterministic=True)
    def measure(s):
        d=s.data
        # Body frame (not IMU orientation), same convention as host FK.
        r=d.xmat[e._lm2_pelvis]; p=d.xpos[e._lm2_pelvis]
        wr=d.xmat[e._lm2_wrist]
        holder=d.xpos[e._lm2_wrist]+wr@jp.asarray(lm2.PAD_TOP,jp.float32)
        local=(holder-p)@r
        rot=r.T@wr
        err=jp.linalg.norm(local-target,axis=-1)
        tilt=jp.degrees(jp.arccos(jp.clip(rot[:,2,2],-1.,1.)))
        vals=dict(holder_error=err,holder_tilt=tilt,raw_qpos=d.qpos,raw_qvel=d.qvel,
                  force=d.qfrc_actuator[6:35],actuator_force=d.actuator_force,
                  tracking=jp.stack([s.metrics["terrain_tracking_x2"],s.metrics["terrain_tracking_y2"],
                                     s.metrics["terrain_tracking_yaw2"]]),
                  slip=s.metrics["terrain_slip"],reward=s.reward,height=s.metrics["terrain_height"],
                  min_plane_dist=s.metrics["terrain_min_plane_dist"],
                  joint_excess=s.metrics["terrain_joint_excess"],ctrl_excess=s.metrics["terrain_ctrl_excess"])
        return vals
    vm=jax.vmap(measure)
    def choose(mask,a,b):
        return jax.tree_util.tree_map(lambda x,y:jp.where(mask.reshape(mask.shape+(1,)*(x.ndim-mask.ndim)),x,y),a,b)
    def tick(carry,_):
        state,active,invalid=carry
        safe=choose(active,state,init)
        raw,_=policy(safe.obs,jax.random.PRNGKey(0))
        action=jax.lax.switch(action_mode,(lambda:raw,
            lambda:jp.concatenate((raw[:,:15],fixed[:,15:]),axis=-1)))
        post=vstep(safe,action)
        vals=vm(post)
        target=default+.5*action
        applied=vals["force"];af=vals["actuator_force"]
        joint_tol=jp.maximum(.001,1e-5*jp.max(jp.abs(cap),axis=-1))
        act_tol=jp.maximum(.001,1e-5*jp.max(jp.abs(acap),axis=-1))
        good_force=jp.all((applied>=cap[:,0]-joint_tol)&(applied<=cap[:,1]+joint_tol),axis=-1)
        good_force &= jp.all(~alim|((af>=acap[:,0]-act_tol)&(af<=acap[:,1]+act_tol)),axis=-1)
        finite=(post.metrics["terrain_valid"]==1)&jp.all(jp.isfinite(raw),axis=-1)
        finite &= (post.done==0)|(post.done==1)
        for v in vals.values():finite &= jp.all(jp.isfinite(v).reshape((LANES,-1)),axis=-1)
        command=jp.all(post.info["command"]==safe.info["command"],axis=-1)
        for k in ("state","privileged_state"):
            command &= jp.all(post.obs[k][:,9:12]==safe.info["command"],axis=-1)
        clock=(post.info["steps"]==safe.info["steps"]+1)&(post.info["truncation"]==0)
        push=jp.all(post.info["push"]==0,axis=-1)&(post.info["m463_event"]==0)
        target_ok=jp.all(jp.abs(post.data.ctrl-target)<=2e-6,axis=-1)&jp.all(jp.abs(post.info["motor_targets"]-target)<=2e-6,axis=-1)
        target_ok &= jp.all(jp.abs(action)<=1.000001,axis=-1)&jp.all(jp.abs(raw)<=1.000001,axis=-1)
        target_ok &= (action_mode==0)|(action_mode==1)
        target_ok &= jp.all(action[:,:15]==raw[:,:15],axis=-1)&jp.where(action_mode==0,
                jp.all(action==raw,axis=-1),jp.all(action[:,15:]==fixed[:,15:],axis=-1))
        # Tray contact is not applicable: this executable has no tray.
        contact=jp.ones(LANES,bool)
        # No applied external wrench, no mocap/kinematic following. Checking
        # actual solver inputs distinguishes target setting from support.
        external=jp.all(post.data.xfrc_applied==0,axis=(1,2))&jp.all(post.data.qfrc_applied==0,axis=-1)
        penetration=vals["min_plane_dist"]>=-.08
        numeric=finite&good_force&command&clock&push&target_ok&contact&external&penetration
        vals.update(raw_action=raw,effective_action=action,target=target,ctrl=post.data.ctrl,
                    attempted=active,valid=active&numeric,fault=active&~numeric,
                    finite=finite,force_ok=good_force,command_ok=command,clock_ok=clock,
                    push_ok=push,target_ok=target_ok,external_ok=external,contact_ok=contact,penetration_ok=penetration,
                    done=post.done)
        invalid |= active&~numeric
        live=active&numeric&(post.done==0)
        return (choose(active&numeric,post,state),live,invalid),vals
    (_,live,invalid),ticks=jax.lax.scan(tick,(init,jp.ones(LANES,bool),jp.zeros(LANES,bool)),None,length=horizon)
    return dict(ticks=ticks,survived=live&~invalid,invalid=invalid)


def rows_for(job,out):
    need(job["mode"] in MODES,"UNLOADED_MODE")
    ticks=out["ticks"]
    h=job["horizon"]
    need(all(v.shape[:2]==(h,LANES) for v in ticks.values()),"TRACE_SHAPE")
    rows=[]
    for i in range(LANES):
        active=ticks["attempted"][:,i].astype(bool)
        mask=ticks["valid"][:,i].astype(bool)
        invalid=bool(out["invalid"][i])
        survived=bool(out["survived"][i]) and int(mask.sum())==h and not invalid
        faults={k:int(np.sum(active&~ticks[k][:,i].astype(bool))) for k in
                ("finite","force_ok","command_ok","clock_ok","push_ok","target_ok","external_ok","contact_ok","penetration_ok")}
        row=dict(mode=job["mode"],command=job["command"],seed_index=i,
                 dispatched_controls=h,active_controls=int(mask.sum()),invalid=invalid,
                 survived=survived,fault_counts=faults)
        if invalid:
            bad=int(np.flatnonzero(ticks["fault"][:,i])[0])
            row["first_fault_control"]=bad+1
            row["fault_witness"]={k:np.where(np.isfinite(ticks[k][bad,i]),ticks[k][bad,i],None).tolist()
                                  for k in ("effective_action","target","ctrl","force","actuator_force","raw_qpos","raw_qvel")}
        # Report failure horizon/height/penetration even for incomplete lanes;
        # never compute a full-horizon tracking pass on a partial trajectory.
        if active.any():
            done=np.flatnonzero(active & (ticks["done"][:,i]!=0))
            row["first_done_control"]=int(done[0]+1) if len(done) else None
            for key,outkey,reduce in (("height","attempted_min_pelvis_height",np.min),
                                     ("min_plane_dist","attempted_min_plane_dist",np.min)):
                vals=np.asarray(ticks[key][:,i][active],np.float64)
                row[outkey]=float(reduce(vals)) if np.isfinite(vals).all() else None
        if not survived:
            rows.append(dict(row,pass_gate=False));continue
        mode=job["mode"]
        sl=slice(50,None) if h>150 else slice(None)
        # Float64 reductions for deterministic host replays across NumPy versions.
        a=lambda k:np.asarray(ticks[k][:,i],np.float64)
        row.update(tracking_rmse=np.sqrt(np.mean(a("tracking")[sl],axis=0)).tolist(),
                   holder_rmse_m=np.sqrt(np.mean(a("holder_error")[sl]**2,axis=0)).tolist(),
                   holder_tilt_p95_deg=np.quantile(a("holder_tilt")[sl],.95,axis=0).tolist(),
                   minimum_pelvis_height=float(a("height").min()),mean_slip=float(a("slip")[sl].mean()),
                   mean_original_reward=float(a("reward")[sl].mean()),
                   joint_applied_force_abs_p95_nm=np.quantile(np.abs(a("force")[sl]),.95,axis=0).tolist(),
                   requested_ctrl_excess_max=float(a("ctrl_excess").max()),joint_excess_max=float(a("joint_excess").max()))
        need(mode in MODES,"UNLOADED_MODE")
        passed=mode==MODES[0] or (max(row["holder_rmse_m"])<=.05 and max(row["holder_tilt_p95_deg"])<=10)
        row["pass_gate"]=bool(passed)
        rows.append(row)
    return rows


def tracking_pairs(rows,ref,candidate):
    a={(tuple(r["command"]),r["seed_index"]):r for r in rows if r["mode"]==ref}
    b={(tuple(r["command"]),r["seed_index"]):r for r in rows if r["mode"]==candidate}
    expected={(tuple(rt.COMMANDS[c]),i) for c in COMMAND_INDICES for i in range(LANES)}
    need(a.keys()==b.keys()==expected,"PAIR_COVERAGE")
    return [dict(command=list(k[0]),seed_index=k[1],pass_gate=False) if not (
                a[k]["survived"] and b[k]["survived"]) else dict(command=list(k[0]),seed_index=k[1],
                **lm2.tracking_retention(a[k]["tracking_rmse"],b[k]["tracking_rmse"])) for k in sorted(a)]


def stage_status(rows,completed):
    need(1<=completed<=len(schedule()) and len(rows)==completed*LANES,"STAGE_COVERAGE")
    for job in schedule()[:completed]:
        batch=rows[job["index"]*LANES:(job["index"]+1)*LANES]
        need(all(r["mode"]==job["mode"] and r["command"]==job["command"] and r["seed_index"]==i
                 for i,r in enumerate(batch)),"STAGE_ROW_IDENTITY")
    if any(r["invalid"] for r in rows):return "STOP_TECHNICAL"
    # Complete the matched set on scientific failure, never after technical fault.
    if completed==len(schedule()):
        if not all(r["survived"] and r["pass_gate"] for r in rows if r["mode"]==MODES[0]):
            return "HOLD_REFERENCE"
        pairs=tracking_pairs(rows,*MODES)
        if not all(r["survived"] and r["pass_gate"] for r in rows) or not all(r["pass_gate"] for r in pairs):
            return "HOLD_POSE_COMPATIBILITY"
        return "CANDIDATE_PASS_REVIEW"
    return None


def result_for(rows,completed):
    status=stage_status(rows,completed)
    need(status is not None,"INCOMPLETE_STAGE")
    return dict(status=status,rows=rows,completed_batches=completed,
                charged_controls=sum(j["charged_controls"] for j in schedule()[:completed]),
                pose_tracking_pairs=tracking_pairs(rows,*MODES) if completed==len(schedule()) else [],
                typed_restore_verified=True,scientific_acceptance=False,parent_selected=None,
                diagnostic_only=True,empty_tray_qualified=False,
                optimizer_updates=0,training_transitions=0,LM3_authorized=False)


def emit_trace(slot,name,out,witness):
    buf=io.BytesIO()
    np.savez_compressed(buf,**{k:np.asarray(v) for k,v in out["ticks"].items()},
        lane_survived=out["survived"],lane_invalid=out["invalid"],**{"reset_"+k:v for k,v in witness.items()})
    return terrain.write(slot/(name+".npz"),buf.getvalue())


def evaluate(api,plan,files,slot):
    from brax.envs.wrappers.training import EpisodeWrapper
    from m434_manual_command_viewer import patch_obs_and_info,validate_initial_observation
    api=rt.typed_restore_held(api,plan)
    jax,jp=api["jax"],api["jp"]
    params=api["policies"]["R38"]
    terrain.record(slot/"typed_restore.json",dict(verified=True,optimizer_updates=0,normalizer_counts={
        k:float(np.asarray(v[0].count)) for k,v in api["policies"].items()}))
    geometry=plan["geometry"]
    need(plan["schedule"]==schedule() and plan["r1_contract"]==revision_contract(),"R1_PLAN")
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and
         cfg.push_config.enable and float(cfg.action_scale)==.5,"CONFIG")
    cfg.push_config.enable=False
    e=binding.build(rt.ROOT,cfg,geometry,files,loaded=False,unsupported=False)
    need(not e._lm2_loaded and (e.mj_model.nq,e.mj_model.nv,e.mj_model.nu)==(36,35,29)
         and e.mj_model.neq==e.mj_model.nmocap==0,"UNLOADED_ONLY")
    inv=abi.compiled_inventory(e._lm2_ref,plan["mechanics"])
    abi.exact_array(np.asarray(e._default_pose),np.asarray(geometry["base_default_pose"],np.float32),"DEFAULT_POSE")
    inv.update(lm2_layout=dict(nq=e.mj_model.nq,nv=e.mj_model.nv,nu=e.mj_model.nu,nbody=e.mj_model.nbody,
                neq=e.mj_model.neq,nmocap=e.mj_model.nmocap,loaded=False,unsupported=False,
                holder_body_ids=e._lm2_wrist.tolist(),pelvis_body_id=int(e._lm2_pelvis)))
    terrain.record(slot/"compiled_0_0.json",inv)
    env=EpisodeWrapper(e,episode_length=1000,action_repeat=1)
    reset=jax.jit(jax.vmap(env.reset))
    # Same executable and identical materialized reset state for A/B, no new
    # reset or observation patch before B. Both still run R38 closed-loop.
    run=jax.jit(lambda p,s,m:native_scan(jax,jp,env,api["inference"],p,s,m,geometry,500))
    rows=[];shared={};initial_states={};first_raw={}
    for job in plan["schedule"]:
        bi=job["index"]; mode=job["mode"];ci=job["command_index"];h=job["horizon"]
        if mode==MODES[0]:
            keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(lm2.PILOT_SEED),ci),LANES)
            init=reset(keys)
            validate_initial_observation(jax.tree_util.tree_map(lambda x:x[0],init),jp)
            init=jax.vmap(lambda s:patch_obs_and_info(s,jp.asarray(job["command"],jp.float32),jp))(init)
        else:
            init=initial_states[ci]
        abi.check_observation(jax.device_get(init.obs),np.broadcast_to(np.asarray(job["command"],np.float32),(LANES,3)))
        need(np.all(np.asarray(init.info["steps"])==0) and np.all(np.asarray(init.info["truncation"])==0)
             and np.all(np.asarray(init.metrics["terrain_valid"])==1)
             and np.min(np.asarray(init.metrics["terrain_min_plane_dist"]))>=-.08,"RESET_VALID")
        witness=reset_witness(init)
        need(np.all(witness["qvel"]==0) and np.all(witness["qpos"][:,7:36]==np.asarray(geometry["pose_target"],np.float32)),"POSE_SEED")
        match=None
        if mode==MODES[0]:
            shared[ci]=witness;initial_states[ci]=init
        else:
            match=matched_reset(shared[ci],witness)
        action_mode=MODES.index(mode)
        name=f"batch_{bi:02d}"
        need(sum(j["charged_controls"] for j in plan["schedule"][:bi+1])<=CAP,"BUDGET")
        terrain.record(slot/(name+"_dispatch.json"),dict(**job,reset=digest_reset(witness),matched=match))
        print("LM2_DISPATCH="+mode+" "+str(bi),flush=True)
        out=jax.device_get(run(params,init,jp.int32(action_mode)))
        rr=rows_for(job,out)
        trace=emit_trace(slot,name+"_trace",out,witness)
        terrain.record(slot/(name+"_result.json"),dict(rows=rr,trace=trace))
        rows.extend(rr)
        if mode==MODES[0]:
            first_raw[ci]=out["ticks"]["raw_action"][0].copy()
        elif not any(r["invalid"] for r in rr):
            abi.exact_array(first_raw[ci],out["ticks"]["raw_action"][0],"COMMON_FIRST_ACTOR")
        stop=stage_status(rows,bi+1)
        if stop is not None:
            return result_for(rows,bi+1)
    raise RuntimeError("LM2_UNREACHABLE")


def replay(slot,result):
    jobs=schedule();rows=[];shared={};first_raw={}
    plan=json.loads((slot/"plan.json").read_bytes());geometry=plan["geometry"]
    dispatched=list(slot.glob("batch_*_dispatch.json"))
    completed=list(slot.glob("batch_*_result.json"))
    need(plan["schedule"]==jobs and plan["r1_contract"]==revision_contract(),"REPLAY_PLAN")
    need(len(dispatched)==len(completed)==result["completed_batches"]<=len(jobs),"REPLAY_COUNTS")
    for job in jobs[:len(completed)]:
        i=job["index"];name=f"batch_{i:02d}"
        d=json.loads((slot/(name+"_dispatch.json")).read_bytes())
        b=json.loads((slot/(name+"_result.json")).read_bytes())
        need(all(d[k]==v for k,v in job.items()),"DISPATCH_REPLAY")
        path=slot/(name+"_trace.npz")
        need(terrain.receipt(path)==b["trace"],"TRACE_RECEIPT")
        with np.load(path,allow_pickle=False) as z:
            witness={k[6:]:z[k] for k in z.files if k.startswith("reset_")}
            ticks={k:z[k] for k in z.files if not k.startswith("reset_") and not k.startswith("lane_")}
            out=dict(ticks=ticks,survived=z["lane_survived"],invalid=z["lane_invalid"])
        need(d["reset"]==digest_reset(witness),"RESET_REPLAY")
        ci=job["command_index"];mode=job["mode"];match=None
        if mode==MODES[0]:shared[ci]=witness
        else:match=matched_reset(shared[ci],witness)
        need(d["matched"]==match,"MATCH_REPLAY")
        # Lower-body policy commands must remain bit-identical, unloaded
        # frozen path all 29. Recheck actual targets independently of worker.
        active=ticks["valid"].astype(bool)
        lim=29 if mode==MODES[0] else 15
        abi.exact_array(ticks["raw_action"][active,:lim],ticks["effective_action"][active,:lim],"ACTION_REPLAY")
        effective=ticks["effective_action"][active]
        if mode!="frozen_R38":
            desired=np.asarray(geometry["pose_adapter_normalized_target"],np.float32)
            abi.exact_array(effective[:,15:],np.broadcast_to(desired[15:],effective[:,15:].shape),"POSE_ACTION_REPLAY")
        expected=abi.targets(np.asarray(geometry["base_default_pose"],np.float32),effective)
        need(np.allclose(ticks["ctrl"][active],expected,rtol=0,atol=2e-6) and
             np.allclose(ticks["target"][active],expected,rtol=0,atol=2e-6),"TARGET_REPLAY")
        all_ok=np.ones_like(active)
        for k in ("finite","force_ok","command_ok","clock_ok","push_ok","target_ok","external_ok","contact_ok","penetration_ok"):
            all_ok &= ticks[k].astype(bool)
        attempted=ticks["attempted"].astype(bool)
        need(np.array_equal(active,attempted&all_ok) and
             np.array_equal(ticks["fault"],attempted&~all_ok),"FAULT_MASK_REPLAY")
        # Independently reconstruct the no-autoreset lane lifecycle.
        alive=np.ones(LANES,bool);invalid=np.zeros(LANES,bool)
        for k in range(job["horizon"]):
            need(np.array_equal(attempted[k],alive),"LIFECYCLE_ATTEMPT")
            invalid |= alive & ~all_ok[k]
            alive &= all_ok[k] & (ticks["done"][k]==0)
        need(np.array_equal(out["invalid"],invalid) and np.array_equal(out["survived"],alive & ~invalid),
             "LIFECYCLE_RESULT")
        rr=rows_for(job,out)
        if mode==MODES[0]:
            first_raw[ci]=ticks["raw_action"][0].copy()
        elif not any(r["invalid"] for r in rr):
            abi.exact_array(first_raw[ci],ticks["raw_action"][0],"COMMON_FIRST_ACTOR_REPLAY")
        need(rr==b["rows"],"ROW_REPLAY")
        rows.extend(rr)
        stop=stage_status(rows,i+1)
        need(stop is None or i+1==len(completed),"SEQUENTIAL_GATE")
    need(result_for(rows,len(completed))==result and result["charged_controls"]<=CAP,"FINAL_REPLAY")


def worker(slot,token):
    rt.assert_host()
    need(slot==SLOT and slot.resolve()==slot,"WORKER_SLOT")
    claim=json.loads((slot/"claim.json").read_bytes())
    raw=(slot/"plan.json").read_bytes();plan=json.loads(raw)
    need(os.getppid()==claim["supervisor_pid"] and secrets.compare_digest(claim["token"],token)
         and claim["plan_sha256"]==terrain.sha(raw) and plan["source"]==source_check(plan["source"]["head"])
         and plan["schema"]==SCHEMA and plan["r1_contract"]==revision_contract()
         and plan["host_plan_sha256"]==HOST_SHA and plan["schedule"]==schedule() and plan["runtime_authorized"]
         and plan["optimizer_updates"]==plan["training_transitions"]==0,"WORKER_CLAIM")
    host,_,files=read_lm2_host(slot/"host_plan.json")
    need(host["geometry"]==plan["geometry"] and host["contract"]==plan["lm2_contract"]
         and retained_prior()==plan["prior_lm2"],"WORKER_HOST")
    env,boot=rt.bootstrap_host(plan)
    need(boot==plan["native_bootstrap"] and all(os.environ.get(k)==env[k] for k in
         ("PYTHONPATH","JAX_PLATFORMS","XLA_PYTHON_CLIENT_PREALLOCATE","JAX_ENABLE_X64","PYTHONNOUSERSITE"))
         and os.environ.get("CUDA_VISIBLE_DEVICES")==claim["gpu_uuid"],"WORKER_BOOT")
    rt.check_gpu(rt.gpu_sample(),claim["gpu_uuid"])
    terrain.record(slot/"worker_claim.json",dict(pid=os.getpid(),plan_sha256=claim["plan_sha256"]))
    libc=ctypes.CDLL(None,use_errno=True)
    need(libc.prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==claim["supervisor_pid"],"PARENT_DEATH")
    resource.setrlimit(resource.RLIMIT_FSIZE,(rt.LOG_CAP,rt.LOG_CAP))
    rt.NATIVE_AUTHORIZED=True
    sys.path.insert(0,str(rt.NVCC.parent))
    from nvcc_compat import apply
    need(Path(sys.modules["nvcc_compat"].__file__).resolve()==rt.NVCC,"NVCC_IMPORT")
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
    need(jaxlib.__version__=="0.4.35" and mujoco.__version__=="3.2.7","VERSIONS")
    for name,pin in boot["origins"].items():
        if name in sys.modules:
            path=Path(sys.modules[name].__file__).resolve()
            need(str(path)==pin["path"] and terrain.sha(path.read_bytes())==pin["sha256"],"ORIGIN_"+name)
    api=dict(jax=jax,jp=jp,serialization=serialization,networks=networks,running_statistics=running_statistics,
             locomotion=locomotion,ENV=ENV,paper=build_paper_config())
    result=evaluate(api,plan,files,slot)
    terrain.record(slot/"evaluation.json",result)
    terrain.record(slot/"worker_complete.json",dict(status=result["status"],evaluation=terrain.receipt(slot/"evaluation.json"),
         optimizer_updates=0,training_transitions=0))


def charged(slot):
    """Charge the full pre-dispatch budget even if interrupted mid-executable."""
    jobs=schedule()
    paths=sorted(slot.glob("batch_*_dispatch.json"))
    need(len(paths)<=len(jobs),"CHARGE_OVERFLOW")
    for i,p in enumerate(paths):
        need(p.name==f"batch_{i:02d}_dispatch.json","CHARGE_SEQUENCE")
        d=json.loads(p.read_bytes())
        need(all(d[k]==v for k,v in jobs[i].items()),"CHARGE_RECEIPT")
    return sum(j["charged_controls"] for j in jobs[:len(paths)])


def supervise(host_path,head):
    plan,hostraw,files,env=admission(host_path,head)
    slot=SLOT
    need(terrain.STORAGE.resolve()==terrain.STORAGE and terrain.STORAGE.is_dir() and
         shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"DISK")
    need(not slot.exists() and not slot.is_symlink(),"SLOT_CONSUMED")
    initial=rt.gpu_sample();rt.check_gpu(initial)
    slot.mkdir(mode=0o700)
    start=time.monotonic();peak=initial["used_mib"];process=None;rc=None;error=None;result=None
    raw=terrain.canonical(plan);token=secrets.token_hex(32)
    print("LM_SLOT="+str(slot),flush=True)
    def stop_signal(signum,frame):raise InterruptedError("LM2_SIGNAL_"+str(signum))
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
            need(time.monotonic()-start<rt.DEADLINE,"WATCHDOG")
            need(shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"DISK")
            need(sum(p.stat().st_size for p in slot.iterdir() if p.is_file())<=rt.OUTPUT_CAP,"OUTPUT_CAP")
            need((slot/"worker.log").stat().st_size<=rt.LOG_CAP,"LOG_CAP")
        env["CUDA_VISIBLE_DEVICES"]=initial["uuid"]
        with (slot/"worker.log").open("xb") as log,(slot/"gpu.jsonl").open("xb") as gpu:
            sample(gpu)
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_native",
                "--worker",str(slot),"--token",token],cwd=rt.ROOT,env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:
                sample(gpu);time.sleep(1)
            rc=process.wait();sample(gpu)
        need(rc==0,"WORKER_FAILED")
        complete=json.loads((slot/"worker_complete.json").read_bytes())
        result=json.loads((slot/"evaluation.json").read_bytes())
        need(complete["evaluation"]==terrain.receipt(slot/"evaluation.json") and
             complete["status"]==result["status"] and complete["optimizer_updates"]==complete["training_transitions"]==0,
             "WORKER_RECEIPT")
        replay(slot,result)
        need(charged(slot)==result["charged_controls"],"FINAL_CHARGE")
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
        charged_controls=n,dispatched_batches=len(list(slot.glob("batch_*_dispatch.json"))),
        completed_batches=len(list(slot.glob("batch_*_result.json"))),optimizer_updates=0,
        training_transitions=0,scientific_acceptance=False,parent_selected=None,LM3_authorized=False,
        diagnostic_only=True,empty_tray_qualified=False,plan_sha256=terrain.sha(raw))
    terrain.record(slot/"terminal.json",terminal)
    print(terrain.canonical(terminal).decode(),end="",flush=True)
    if error or terminal["status"]=="STOP_TECHNICAL":raise RuntimeError(error or "LM2_TECHNICAL_GATE")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-native",action="store_true")
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--host-plan",type=Path)
    parser.add_argument("--expected-head")
    parser.add_argument("--token",help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.worker:
        need(args.token is not None,"TOKEN");return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"ARGS")
    return supervise(args.host_plan,args.expected_head)


if __name__=="__main__":main()
