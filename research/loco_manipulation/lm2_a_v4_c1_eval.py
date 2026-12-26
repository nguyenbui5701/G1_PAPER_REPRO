"""C1 matched physical screen, R38 versus V4_C1_4; no SGD."""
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
from . import lm2_a_v4 as v, lm2_a_v4_run as r, lm2_a_v4_fit as fit

need=lm2.need
PARENT="bf182fa11de275c0f32e372c367bb477f98e1f67"
TREE="c2f21e7cd47cba14d4b2493c7981c2723da78ea6"
MANIFEST="247e6b2ead8a1f10e8e25c23fe5ac569f8c5721f653b58c416e29e2e724d9360"
PLAN_SHA="713abd923a29175358966b5d432444e6813e615b2be79066da9ec39587f7062f"
SCHEMA="IARL_LM2_A_V4_C1_MATCHED_ONCE_1"
SLOT=terrain.STORAGE / ("iarl_lm2-a_v4_c1_eval_once_"+a.LM2_HOST_SHA256)
MODES=("R38",r.LABEL)
H=64
CAP=2048
DEADLINE=1800
INV_SHA=ev.INV_SHA
SEED=26021401
validate_reset, full_digest=ev.validate_reset, ev.full_digest
save_npz, load_npz, dispatch_path, read_constants=ev.save_npz, ev.load_npz, ev.dispatch_path, ev.read_constants
ev_ns=dict(vars(ev),H=H)
native_run=v.clone(ev.native_run,ev_ns)
base_reduce=v.clone(ev.reduce_trace,ev_ns)

def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1",head).split()==[head,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==TREE
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"C1_EVAL_SOURCE")
    allowed={"research/loco_manipulation/"+n for n in
             ("lm2_a_v4_c1_eval.py","test_lm2_a_v4_c1_eval.py","launch.sh","LM2_DESIGN.md")}
    changed=set(rt.git(root,"diff","--name-only",PARENT,head).splitlines())
    need(allowed<=changed<=allowed|lm2.GOVERNANCE,"C1_EVAL_SCOPE")
    for name in changed:
        path=root/name
        need(path.is_file() and not path.is_symlink() and abi.blob(path.read_bytes())==rt.git(root,"rev-parse",head+":"+name),"C1_EVAL_BLOB")
    return dict(head=head,tree=rt.git(root,"rev-parse",head+"^{tree}"))

def portable_collection(slot,row,report):
    # NumPy 1.x vs 2.x percentile interpolation and rad2deg rounding only.
    # No tolerance for control masks, counts, RMSE, means, maxima or gates.
    def reduce(m,kind,bd):
        ok,summary,p=fit.reduce(m,kind,bd)
        recorded=report["physical"]
        need(set(p)==set(recorded),"C1_PHYSICAL_KEYS")
        for k in p:
            if k=="world_tilt_p95_deg":
                need(len(p[k])==len(recorded[k])==2 and all(math.isclose(x,y,rel_tol=0,abs_tol=2e-5) for x,y in zip(p[k],recorded[k])),"C1_TILT_REPLAY")
            elif k=="diagnostics":
                need(set(p[k])==set(recorded[k]),"C1_DIAGNOSTIC_KEYS")
                for d,x in p[k].items():
                    y=recorded[k][d]
                    need(set(x)==set(y)=={"maximum","mean","p95"} and x["maximum"]==y["maximum"] and x["mean"]==y["mean"] and math.isclose(x["p95"],y["p95"],rel_tol=1e-6,abs_tol=5e-7),"C1_DIAGNOSTIC_REPLAY")
            else:need(p[k]==recorded[k],"C1_PHYSICAL_REPLAY")
        return ok,summary,recorded
    return v.clone(fit.replay_collection,dict(vars(fit),reduce=reduce))(slot,row,report)

def retained(slot=None):
    slot=r.SLOT if slot is None else Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"C1_RETAINED")
    files=sorted(slot.iterdir())
    need(len(files)==337 and all(f.is_file() and not f.is_symlink() for f in files),"C1_RETAINED_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==MANIFEST and manifest["plan.json"]["sha256"]==PLAN_SHA,"C1_MANIFEST")
    ns=dict(vars(r),fit=SimpleNamespace(replay_collection=portable_collection,GROUPS=fit.GROUPS))
    ns["replay_ledger"]=v.clone(r.replay_ledger,ns)
    ledger=ns["replay_ledger"](slot)
    cp=v.clone(r.checkpoints,ns)(slot)
    review=v.clone(r.review_summary,ns)(slot)
    terminal=json.loads((slot/"terminal.json").read_bytes())
    training=json.loads((slot/"training.json").read_bytes())
    done=json.loads((slot/"worker_complete.json").read_bytes())
    need(terminal["status"]=="COMPLETE_TRAINING" and terminal["worker_rc"]==0 and terminal["error"] is None
         and terminal["plan_sha256"]==PLAN_SHA and all(terminal[k]==val for k,val in ledger.items())
         and ledger["complete"] and ledger["charged_controls"]==1311232 and ledger["optimizer_updates"]==96
         and training["ledger"]==ledger and training["checkpoints"]==cp and training["pilot_review"]==review
         and training["scientific_acceptance"] is False and training["matched_eval_authorized"] is False
         and done==dict(status="COMPLETE_TRAINING",training=manifest["training.json"]),"C1_LEDGER")
    return dict(manifest_sha256=MANIFEST,plan_sha256=PLAN_SHA,terminal=manifest["terminal.json"],
                training=manifest["training.json"],checkpoints=cp,ledger=ledger), (slot/"plan.json").read_bytes()

def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    receipt,oldraw=retained()
    historical=dict(head=PARENT,tree=TREE)
    old_admission=v.clone(r.admission,dict(vars(r),source_check=lambda h: historical if h==PARENT else None))
    previous,raw,files,env=old_admission(host_path,PARENT)
    need(terrain.canonical(previous)==oldraw,"C1_HISTORICAL_PLAN")
    plan={k:previous[k] for k in (*v3.MATERIAL_KEYS,"distribution_sources","prior_r2")}
    plan.update(source=current,schema=SCHEMA,evaluation=contract(),prior_v4=receipt,
                checkpoint_validation=dict(M37="historical_receipt_only",R38="live_policy_fullstate_and_ledger",V4_C1_4="live_policy_fullstate_and_ledger"),
                runtime_authorized=True,training_authorized=False,matched_eval_authorized=True,
                optimizer_updates=0,training_transitions=0,scientific_acceptance=False,parent_selected=None,
                continuation_authorized=False,pushes_disabled=True)
    return plan,raw,files,env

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
    return dict(schema=SCHEMA,episodes=32,pairs=16,horizon=H,controls_cap=CAP,batches=4,
                seed_range=[SEED,SEED+15],modes=list(MODES),deterministic=True,shared_reset=True,autoreset=False,
                stage=v.stage("C1"),fixed_command=list(a.COMMANDS[0]),settle_controls=32,
                tracking_abs_margin=list(a.TRACKING_ABS_MARGIN),tracking_relative_margin=.1,
                optimizer_updates=0,training_transitions=0,training_authorized=False,
                runtime_authorized=True,matched_eval_authorized=True,continuation_authorized=False,
                watchdog_seconds=DEADLINE,output_cap=terrain.OUTPUT_CAP,log_cap=rt.LOG_CAP,
                free_reserve=rt.FREE_RESERVE,gpu_cap_mib=rt.GPU_CAP,gpu_scheduling="owner_manual_no_process_probe")

def reduce_trace(t,job,default,caps,acaps,alim):
    rows=base_reduce(t,job,default,caps,acaps,alim)
    for i,row in enumerate(rows):
        row.update(error_m=t["holder_error"][i].tolist(),tilt_rad=t["world_tilt"][i].tolist())
        active=(t["active"][i]==1)&(t["valid"][i]==1)&(t["done"][i]==0)
        st=v.stage("C1")
        gate=active & np.all(t["holder_error"][i]<=st["position_m"],axis=-1) & np.all(t["world_tilt"][i]<=math.radians(st["tilt_deg"]),axis=-1)
        def longest(mask):
            edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
            return int(np.max(edges[1::2]-edges[::2],initial=0))
        row.update(c1_gate_controls=int(gate.sum()),c1_settled_controls=int(gate[32:].sum()),
                   c1_max_streak=longest(gate),c1_settled_streak=longest(gate[32:]))
        if row["survived"]:
            err=t["qpos"][i,32:,22:].astype(np.float64)-t["target"][i,32:,15:].astype(np.float64)
            row["arm_target_tracking_rmse_rad"]=np.sqrt(np.mean(err.reshape(-1,2,7)**2,axis=(0,2))).tolist()
    return rows

def report_rows(rows):
    lookup={(row["mode"],row["condition"]):row for row in rows}
    need(len(lookup)==len(rows),"C1_DUPLICATE")
    full=set(lookup)=={(m,i) for m in MODES for i in range(16)}
    reviewed={m:[] for m in MODES}
    for i in range(16):
        ref,cand=(lookup.get((m,i)) for m in MODES)
        if ref is None or cand is None:continue
        good=ref["survived"] and cand["survived"]
        track=bool(good and a.tracking_retained(np,np.asarray(ref["metrics"]["tracking_rmse"]),np.asarray(cand["metrics"]["tracking_rmse"])))
        reviewed["R38"].append(dict(ref,tracking_pass=bool(ref["survived"])))
        reviewed[r.LABEL].append(dict(cand,tracking_pass=track))
    screens={m:v.occupancy_review(v.stage("C1"),rs) for m,rs in reviewed.items()}
    descriptors={}
    for reset in ("pose","nominal"):
        paired=[i for i in range(16) if all((m,i) in lookup and lookup[m,i]["survived"] and lookup[m,i]["reset_kind"]==reset for m in MODES)]
        d={"survived_pairs":len(paired)}
        for m in MODES:
            rs=[lookup[m,i] for i in paired]
            d[m]=dict(holder_rmse_m=np.mean([z["metrics"]["holder_rmse_m"] for z in rs],axis=0).tolist(),
                      world_tilt_p95_deg=np.mean([z["metrics"]["world_tilt_p95_deg"] for z in rs],axis=0).tolist(),
                      tracking_rmse=np.mean([z["metrics"]["tracking_rmse"] for z in rs],axis=0).tolist(),
                      arm_target_tracking_rmse_rad=np.mean([z["arm_target_tracking_rmse_rad"] for z in rs],axis=0).tolist(),
                      settled_gate_controls=sum(z["c1_settled_controls"] for z in rs),
                      max_streak=max(z["c1_max_streak"] for z in rs)) if rs else None
        descriptors[reset]=d
    return dict(disposition="INCOMPLETE" if not full else "C1_PASS_REVIEW" if screens[r.LABEL]["review_ready"] else "HOLD_C1",
                screens=screens,descriptors=descriptors,rows=rows,scientific_acceptance=False,parent_selected=None,next_stage_authorized=False)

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
                completed_episodes=len(rows),complete=completed==4,accounting_verified=True),report_rows(rows)


def policy_pins(plan):
    return dict(R38=a.R38_POLICY_SHA256,**{c["label"]:c["policy"]["sha256"] for c in plan["prior_v4"]["checkpoints"]})


def restore(api, plan, slot):
    from m462_typed_orbax_stage import checkpoint_parts
    jax,ser=api["jax"],api["serialization"]
    nets,original=pre.typed_parent(api,plan)
    policies={"R38":original}
    counts={"R38":a.R38_NORMALIZER_COUNT}
    for c in plan["prior_v4"]["checkpoints"]:
        rec=c["policy"]
        raw=terrain.read_pinned(r.SLOT/rec["name"],rec)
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
    for g in range(2):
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
            process=subprocess.Popen([sys.executable,"-B","-m","research.loco_manipulation.lm2_a_v4_c1_eval",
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
                             c["label"]:c["normalizer_count"] for c in plan["prior_v4"]["checkpoints"]})),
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
