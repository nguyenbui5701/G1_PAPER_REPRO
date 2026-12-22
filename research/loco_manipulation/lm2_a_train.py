"""Owner-authorized one-use LM2-A PPO supervisor, exact Lab receipt only."""
from __future__ import annotations
import argparse
import ctypes
import inspect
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
from . import lm2_a_contract as a, lm2_a_preflight as pre, lm2_a_ppo as ppo
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
# Owner GO after HOST_TRAIN_PLAN_COMPLETE; one Lab attempt, no retry.
RUNTIME_GO=True
HELD_SOURCE="6fbebf770704540a6a55e31cd0e104a7a9ab33d3"
HELD_TREE="2ab5b25f59f238d0cbc33fe762d26fa18e46a708"
HELD_PLAN_SHA="42aa571eb4c1be7bfe6c0bec88b892b02e81123577175cd35ff744b8186eb233"
PARENT="49b05c5173ea842a245edbc1bdcf6e604bd5327c"
PARENT_TREE="6a010523314842b6702be8ff6c3d560fdddedb48"
SCHEMA="IARL_LM2_A_PPO_ONCE_1"
SLOT=terrain.STORAGE/("iarl_lm2-a_ppo_once_"+prior.HOST_SHA)
FILES={"research/loco_manipulation/"+n for n in
       ("lm2_a_train.py","test_lm2_a_train.py","launch.sh","LM2_DESIGN.md")}
OLD_BLOBS={**pre.OLD_BLOBS,**{"research/loco_manipulation/"+n:h for n,h in (
    ("lm2_a_ppo.py","0f66c7a820e86d644e54a7c478dd02d044acd072"),
    ("lm2_a_binding.py","cfd1cefc08f0b9fa3052e69295195e3588cdcdf4"),
    ("lm2_a_preflight.py","ac0fb7bae7e152399e5aea732eaabc22f8ddf426"))}}
R2_PINS={
    'collector.py':(1382,'9282a26cf5e10c81e804372d4100f0c1e29b3c215fc288e3e7735cd6ab1ac56b'),
    'compiled_inventory.json':(8200,'6b196fb331495dd41dfafc6ddd63a0d320fac050344c47f1bbe22a744aaccc31'),
    'dispatch.json':(149,'e9d3b4a995bb1d52296ac0730532f701348b5d9f2d4f5ce6b753613bbf2cd403'),
    'gpu.jsonl':(12708,'a42e0f4c39c9a07af75c3dcc73c6b58e2540c8df461673f03df97eefbcc5ac95'),
    'host_plan.json':(8316,'d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731'),
    'lm2_robot.xml':(33769,'9d379a9044f591c64ef5fc17e1f4c722691e9be8792fb1222e117e1f3e63995a'),
    'lm2_scene.xml':(2940,'12a3d477eebe756b40e28cf8a1f7b6edfeceb2dbf38a08a5b7eca2ae4dfa04b5'),
    'plan.json':(42840,'f486085b4fb6b969494026bd4fea246fb18f7106b28046ebf9ee6019cd005cc1'),
    'ppo_HELD.py':(27616,'c2abac0a2e54abc2e87c69d99f76710933f8e55614967b033d151e09ca980e6c'),
    'preflight.json':(1496,'7126d6b68dacff2b1e055c282da9ef663ed8a56fba4a573b85c7654bbd195045'),
    'reset.json':(84,'37249d00cba0c8792950638db11f7d8df26b2b175c3e49ae6655ef405c2d2b24'),
    'rollout_masks.npz':(18162,'25da18f583cf8dd475680a9bc4ef3ac96653ba070fbc342fcefd65df9c2b01d4'),
    'terminal.json':(353,'b3e02e098bfbf16630bbb0cfbe59dd189f64f25ef53b78533f1156c3ab67bfe6'),
    'typed_restore.json':(127,'9b434ec168b793f04ddf2c64ab318af2d977f3481b77a462a5e93d47a0c9aa7d'),
    'worker.log':(1424,'e4531c84af56006f360b117cde53b8bc7fe622d4cec44812a5f623f2e277c9c7'),
    'worker_claim.json':(95,'8d0d67a0a502106f43d3fbe54775e4557f6699a77e1c3d57c8e7b05d29c9dc37'),
    'worker_complete.json':(182,'092f9e372e112c87449cc648aebe424f641c5c207ee4ff3d4ba45bd022850557'),
}
BUDGET=a.budget()
PHYSICAL=BUDGET["training_transitions"]+BUDGET["internal_eval_controls"]
ATTEMPTS=BUDGET["optimizer_updates"]

def contract(authorized=None):
    # Reconstruct the original HELD receipt byte-for-byte before adding GO.
    authorized=RUNTIME_GO if authorized is None else authorized
    budget=dict(BUDGET,runtime_authorized=authorized,training_authorized=authorized,
                native_controls_authorized=PHYSICAL if authorized else 0,
                optimizer_updates_authorized=ATTEMPTS if authorized else 0)
    return dict(schema=SCHEMA,ppo=a.ppo_kwargs(),budget=budget,
                charged_controls_cap=PHYSICAL,optimizer_attempt_cap=ATTEMPTS,
                matched_eval_authorized=False,train_seed=a.TRAIN_SEED,
                runtime_authorized=authorized,training_authorized=authorized,
                gpu_scheduling="owner_manual_no_process_probe",
                watchdog_seconds=terrain.DEADLINE,output_cap=terrain.OUTPUT_CAP,
                log_cap=rt.LOG_CAP,gpu_cap_mib=rt.GPU_CAP,free_reserve=rt.FREE_RESERVE)

def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1","HEAD").split()==[head,HELD_SOURCE]
         and rt.git(root,"rev-parse",HELD_SOURCE+"^{tree}")==HELD_TREE
         and rt.git(root,"rev-list","--parents","-n","1",HELD_SOURCE).split()==[HELD_SOURCE,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==PARENT_TREE
         and not rt.git(root,"status","--porcelain","--untracked-files=no"),"PPO_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",HELD_SOURCE,"HEAD").splitlines())
    need(FILES<=changed<=FILES|lm2.GOVERNANCE,"PPO_SCOPE")
    for k,h in OLD_BLOBS.items():
        f=root/k
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==h,"PPO_OLD_"+k)
    for k in FILES:
        f=root/k
        need(f.is_file() and not f.is_symlink() and abi.blob(f.read_bytes())==rt.git(root,"rev-parse","HEAD:"+k),"PPO_BLOB_"+k)
    return dict(head=head,tree=rt.git(root,"rev-parse","HEAD^{tree}"))

def retained_r2(slot=None):
    slot=pre.SLOT if slot is None else Path(slot)
    pins={k:dict(bytes=n,sha256=h) for k,(n,h) in R2_PINS.items()}
    raw={k:terrain.read_pinned(slot/k,v) for k,v in pins.items()}
    p,t,typed=(json.loads(raw[k]) for k in ("plan.json","terminal.json","typed_restore.json"))
    result=pre.replay_result(slot)
    need(p["source"]==dict(head=PARENT,tree=PARENT_TREE)
         and p["schema"]==pre.SCHEMA and p["preflight"]==pre.contract()
         and not p["training_authorized"] and t["status"]==result["status"]=="COMPLETE_PREFLIGHT"
         and t["worker_rc"]==0 and t["error"] is None and t["plan_sha256"]==pins["plan.json"]["sha256"]
         and t["charged_controls"]==pre.CAP and t["optimizer_updates"]==t["training_transitions"]==0
         and not t["ppo_authorized"] and not t["scientific_acceptance"]
         and typed==dict(actor_critic_normalizer_exact=True,fresh_adam_count=0,
                        normalizer_count=a.R38_NORMALIZER_COUNT,optimizer_updates=0,verified=True)
         and result["rollout"]["valid_controls"]==pre.CAP and result["rollout"]["all_valid"]
         and result["rollout"]["reset_controls"]==0,"PPO_R2")
    return dict(pins=pins,source=p["source"],rollout=result["rollout"],
                status=t["status"],optimizer_updates=0,training_transitions=0)

def pin_ppo(boot):
    base=Path(boot["origins"]["brax"]["path"]).parent
    for rel,pin in (("training/gradients.py",ppo.GRAD_SHA),("training/acme/running_statistics.py",ppo.STATS_SHA)):
        need(terrain.sha((base/rel).read_bytes())==pin,"PPO_PIN_"+rel)
    ppo.verify_stock((base/"training/agents/ppo/train.py").read_bytes())

def admission(host_path,head):
    rt.assert_host()
    current=source_check(head)
    r2=retained_r2()
    r2_plan=json.loads((pre.SLOT/"plan.json").read_bytes())
    need(pre.retained_r1()==r2_plan["prior_r1"] and
         pre.retained_failed_preflight()==r2_plan["prior_failed_preflight"] and
         prior.retained_prior()==r2_plan["prior_lm2"],"PPO_PRIOR")
    host,raw,files=prior.read_lm2_host(host_path)
    old,_=prior.original_receipt()
    playground=Path(old["playground_path"])
    menagerie=playground/"mujoco_playground/external_deps/mujoco_menagerie"
    need(rt.git(playground,"rev-parse","HEAD")==abi.PLAYGROUND_PIN and not rt.git(playground,"status","--porcelain")
         and rt.git(menagerie,"rev-parse","HEAD")==rt.MENAGERIE_PIN and
         not rt.git(menagerie,"status","--porcelain","--untracked-files=no"),"PPO_UPSTREAM")
    mechanics=abi.inspect_playground(playground)
    need(mechanics==old["mechanics"]==r2_plan["mechanics"],"PPO_MECHANICS")
    parents=rt.checkpoint_inventory(Path(old["checkpoints"]["m37_root"]),np.asarray(mechanics["default_pose"],np.float32))
    need(parents==old["checkpoints"]==r2_plan["checkpoints"] and
         lm2.retained_confirmation()==host["retained_confirmation"],"PPO_PARENT")
    g,derived=lm2.static_plan((playground/lm2.SCENE).read_bytes(),(playground/lm2.ROBOT).read_bytes())
    need(derived==files and prior.geometry_delta(g,host["geometry"])==r2_plan["geometry_delta"]
         and host["geometry"]==r2_plan["geometry"],"PPO_GEOMETRY")
    env,boot=rt.bootstrap_host(old)
    need(boot==r2_plan["native_bootstrap"],"PPO_BOOT")
    pin_ppo(boot)
    plan=authorize_plan(r2_plan,r2,host_path,current)
    rt.assert_host()
    return plan,raw,files,env

def authorize_plan(r2_plan,r2,host_path,current):
    # Rebuild the exact Lab host admission that Owner reviewed. Do not
    # compare the new GO plan's hash to the historical HELD hash.
    held=dict(r2_plan,source=dict(head=HELD_SOURCE,tree=HELD_TREE),schema=SCHEMA,
              training=contract(False),prior_r2=r2,lm2_host_path=str(host_path),
              runtime_authorized=False,training_authorized=False)
    need(terrain.sha(terrain.canonical(held))==HELD_PLAN_SHA,"PPO_HELD_PLAN_SHA")
    return dict(held,source=current,training=contract(),runtime_authorized=RUNTIME_GO,
                training_authorized=RUNTIME_GO,
                approved_host_plan_sha256=HELD_PLAN_SHA,
                approved_host_source=held["source"])

def schedule(*,checkpoint_rollouts=a.CHECKPOINT_ROLLOUTS):
    def event(kind,rollout,pass_id=None,minibatch=None):
        return dict(kind=kind,rollout=rollout,physical_controls={"collect":ppo.CAP,"eval":ppo.EVAL_N*ppo.EVAL_T}.get(kind,0),
                    optimizer_attempts=int(kind=="sgd"),pass_id=pass_id,minibatch=minibatch)
    rows=[event("eval",0)]
    for rollout in range(1,checkpoint_rollouts[-1]+1):
        rows.append(event("collect",rollout))
        for p in range(ppo.E):
            for m in range(ppo.M):rows.append(event("sgd",rollout,p,m))
        if rollout in checkpoint_rollouts:rows.append(event("eval",rollout))
    return [dict(index=i,**row) for i,row in enumerate(rows)]

def evpath(slot,i,kind):
    return slot/f"event_{i:04d}_{kind}.json"

class Ledger:
    """Durable pre-dispatch charges; no next dispatch on a failed/open event."""
    def __init__(self,slot,rows=None):
        self.slot=slot;self.rows=schedule() if rows is None else rows;self.index=0;self.pending=None;self.failed=False
        need(not list(slot.glob("event_*.json")),"PPO_LEDGER_EXISTS")
    def begin(self,kind,rollout,pass_id=None,minibatch=None):
        need(not self.failed and self.pending is None and self.index<len(self.rows),"PPO_LEDGER_CLOSED")
        row=self.rows[self.index]
        need((kind,rollout,pass_id,minibatch)==tuple(row[k] for k in ("kind","rollout","pass_id","minibatch")),
             "PPO_LEDGER_ORDER")
        self.pending=terrain.record(evpath(self.slot,self.index,"dispatch"),row)
        return self.index
    def end(self,index,ok,report):
        need(self.pending is not None and index==self.index and type(ok)==bool,"PPO_LEDGER_RESULT")
        terrain.record(evpath(self.slot,index,"result"),dict(dispatch=self.pending,ok=ok,report=report))
        self.failed=not ok;self.pending=None;self.index+=1

def replay_collection(slot,row,report):
    is_eval=row["kind"]=="eval"
    n,t=(ppo.EVAL_N,ppo.EVAL_T) if is_eval else (ppo.N,ppo.T)
    mask=report["mask"];name=f'mask_{row["index"]:04d}.npz'
    need(mask["name"]==name,"PPO_MASK_NAME")
    terrain.read_pinned(slot/name,mask)
    with np.load(slot/name,allow_pickle=False) as z:
        m={k:z[k] for k in z.files}
    if is_eval:
        v=m.pop("boundary_audit")
        need(v.shape==(n,t) and np.all((v==0)|(v==1)),"PPO_BOUNDARY_REPLAY")
        need(int(np.sum(v!=1))==report["boundary_faults"],"PPO_BOUNDARY_COUNT")
        active=np.concatenate((np.ones((n,1),bool),np.cumprod(m["discount"][:,:-1],axis=1).astype(bool)),axis=1)
        need(active.sum(axis=1).tolist()==report["first_episode_controls"],"PPO_EVAL_LENGTH")
    else:need(report["boundary_faults"]==0,"PPO_NON_EVAL_BOUNDARY")
    summary=ppo.mask_summary(m,n,t)
    need(summary==report["summary"],"PPO_MASK_REPLAY")
    need(all(type(report[k])==bool for k in ("finite","reward_identity","init_ok")),"PPO_BOOLEAN")
    good=summary["all_valid"] and report["finite"] and report["reward_identity"] and report["init_ok"] and report["boundary_faults"]==0
    if is_eval:good &= bool(np.all(np.any(m["discount"]==0,axis=1)))
    return bool(good)

def replay_ledger(slot,*,rows=None,physical=PHYSICAL,attempts=ATTEMPTS,collection_replay=None,sgd_replay=None):
    rows=schedule() if rows is None else rows;charged=attempted=updates=train=completed=dispatched=0
    paths=set(slot.glob("event_*.json"));ended=False
    for row in rows:
        i=row["index"];d=evpath(slot,i,"dispatch");r=evpath(slot,i,"result")
        if d not in paths:break
        need(not ended and json.loads(d.read_bytes())==row,"PPO_DISPATCH_REPLAY")
        paths.remove(d);dispatched+=1;charged+=row["physical_controls"];attempted+=row["optimizer_attempts"]
        if r not in paths:ended=True;break
        paths.remove(r);res=json.loads(r.read_bytes())
        need(res["dispatch"]==terrain.receipt(d) and type(res["ok"])==bool,"PPO_RESULT_REPLAY")
        report=res["report"]
        if row["kind"]=="sgd":
            need(math.isfinite(report["grad_norm"]) and report["grad_norm"]>=0
                 and all(math.isfinite(v) for v in report["loss"].values()),"PPO_GRAD_REPLAY")
            if sgd_replay is not None:sgd_replay(report)
            if res["ok"]:need(report["adam"]==updates+1,"PPO_ADAM_REPLAY");updates+=1
        else:
            need(res["ok"]==(replay_collection if collection_replay is None else collection_replay)(slot,row,report),"PPO_COLLECTION_REPLAY")
            if res["ok"] and row["kind"]=="collect":train+=row["physical_controls"]
        if not res["ok"]:ended=True;break
        completed+=1
    need(not paths and charged<=physical and attempted<=attempts,"PPO_LEDGER_GAP")
    return dict(charged_controls=charged,optimizer_attempts=attempted,optimizer_updates=updates,
                training_transitions=train,dispatched_events=dispatched,completed_events=completed,
                complete=completed==len(rows),accounting_verified=True)

def checkpoints(slot,*,checkpoint_rollouts=a.CHECKPOINT_ROLLOUTS,label_prefix="A"):
    records=[]
    for rollout in checkpoint_rollouts:
        tag=f"{label_prefix}{rollout}"
        record=json.loads((slot/f"checkpoint_{tag}.json").read_bytes())
        steps=rollout*ppo.CAP;count=a.R38_NORMALIZER_COUNT+steps
        need(record["label"]==tag and record["rollout"]==rollout and
             record["training_transitions"]==steps and record["adam"]==rollout*ppo.UPDATES
             and record["normalizer_count"]==count and record["reset_boundary"] is True
             and record["resume_authorized"] is False,"PPO_CHECKPOINT_RECEIPT")
        payload={}
        for kind in ("policy","fullstate"):
            rec=record[kind];name=f"{kind}_{tag}.msgpack"
            need(rec["name"]==name,"PPO_CHECKPOINT_NAME")
            payload[kind]=terrain.read_pinned(slot/name,rec)
        parts=rt.policy_schema(payload["policy"],count)
        rt.fullstate_policy(payload["fullstate"],parts,steps)
        opt=rt._unpack(payload["fullstate"])["training_state"]["optimizer_state"]
        def counters(x):
            if not isinstance(x,dict):return []
            return ([int(np.asarray(x["count"]))] if {"count","mu","nu"}<=set(x) else
                    [v for child in x.values() for v in counters(child)])
        need(counters(opt)==[rollout*ppo.UPDATES],"PPO_CHECKPOINT_ADAM")
        records.append(record)
    return records

def worker(slot,token,*,route=None):
    route=sys.modules[__name__] if route is None else route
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
    saved=ppo.train(api,plan,slot,route.Ledger(slot),**getattr(route,"TRAIN_OPTIONS",{}))
    summary=route.replay_ledger(slot)
    need(summary["complete"] and saved==route.checkpoints(slot),"PPO_FINAL_GATE")
    report=dict(ledger=summary,checkpoints=saved,scientific_acceptance=False,parent_selected=None,matched_eval_authorized=False)
    if hasattr(route,"review_summary"):report["pilot_review"]=route.review_summary(slot)
    rec=terrain.record(slot/"training.json",report)
    terrain.record(slot/"worker_complete.json",dict(status="COMPLETE_TRAINING",training=rec))

def supervise(host_path,head,*,route=None):
    route=sys.modules[__name__] if route is None else route
    need(route.RUNTIME_GO,"PPO_RUNTIME_HOLD")
    plan,host,files,env=route.admission(host_path,head);slot=route.SLOT
    need(terrain.STORAGE.resolve()==terrain.STORAGE and terrain.STORAGE.is_dir()
         and shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"PPO_DISK")
    need(not slot.exists() and not slot.is_symlink(),"PPO_SLOT_CONSUMED")
    initial=rt.gpu_sample();rt.check_gpu(initial)
    slot.mkdir(mode=0o700)
    raw=terrain.canonical(plan);token=secrets.token_hex(32);start=time.monotonic()
    peak=initial["used_mib"];process=None;rc=None;error=None
    print("LM_SLOT="+str(slot),flush=True)
    def stop_signal(signum,frame):raise InterruptedError("PPO_SIGNAL_"+str(signum))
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
            need(time.monotonic()-start<getattr(route,"WATCHDOG",terrain.DEADLINE),"PPO_WATCHDOG")
            need(shutil.disk_usage(terrain.STORAGE).free>=rt.FREE_RESERVE,"PPO_DISK")
            need(sum(p.stat().st_size for p in slot.iterdir() if p.is_file())<=terrain.OUTPUT_CAP,"PPO_OUTPUT")
            need((slot/"worker.log").stat().st_size<=rt.LOG_CAP,"PPO_LOG")
        env["CUDA_VISIBLE_DEVICES"]=initial["uuid"]
        with (slot/"worker.log").open("xb") as log,(slot/"gpu.jsonl").open("xb") as gpu:
            sample(gpu)
            process=subprocess.Popen([sys.executable,"-B","-m",getattr(route,"WORKER_MODULE","research.loco_manipulation.lm2_a_train"),
                "--worker",str(slot),"--token",token],cwd=rt.ROOT,env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:sample(gpu);time.sleep(1)
            rc=process.wait();sample(gpu)
        need(rc==0,"PPO_WORKER_FAILED")
        ledger=route.replay_ledger(slot)
        done=json.loads((slot/"worker_complete.json").read_bytes())
        report=json.loads((slot/"training.json").read_bytes())
        need(done==dict(status="COMPLETE_TRAINING",training=terrain.receipt(slot/"training.json"))
             and ledger["complete"] and report["ledger"]==ledger and report["checkpoints"]==route.checkpoints(slot)
             and not report["scientific_acceptance"] and report["parent_selected"] is None
             and not report["matched_eval_authorized"]
             and (not hasattr(route,"review_summary") or report["pilot_review"]==route.review_summary(slot)),"PPO_COMPLETE")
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
    try:ledger=route.replay_ledger(slot)
    except Exception as exc:
        error=error or repr(exc)
        ledger=dict(charged_controls=route.PHYSICAL,optimizer_attempts=route.ATTEMPTS,optimizer_updates=None,
                    training_transitions=None,accounting_verified=False,complete=False)
    terminal=dict(status="COMPLETE_TRAINING" if error is None else "STOP_TECHNICAL",error=error,
                  worker_rc=rc,peak_sampled_gpu_mib=peak,elapsed_seconds=time.monotonic()-start,
                  scientific_acceptance=False,parent_selected=None,matched_eval_authorized=False,
                  plan_sha256=terrain.sha(raw),**ledger)
    terrain.record(slot/"terminal.json",terminal)
    print(terrain.canonical(terminal).decode(),end="",flush=True)
    if error:raise RuntimeError(error)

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
    if args.worker:
        need(args.token is not None,"PPO_TOKEN");return worker(args.worker,args.token)
    need(args.host_plan is not None and args.expected_head is not None,"PPO_ARGS")
    if args.plan:
        plan,_,_,_=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(status="HOST_TRAIN_PLAN_COMPLETE",source=plan["source"],
             plan_sha256=terrain.sha(terrain.canonical(plan)),approved_host_plan_sha256=HELD_PLAN_SHA,
             contract=contract(),native_controls=0,
             optimizer_updates=0)).decode(),end="")
        return
    return supervise(args.host_plan,args.expected_head)

if __name__=="__main__":main()
