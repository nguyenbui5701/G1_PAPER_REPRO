"""V3-R1: per-minibatch KL control and sparse logical PPO event ledger.

A soft stop skips only the remaining SGD rows of that rollout. Its
authenticated receipt is NOT an optimizer dispatch, and skipped rows cannot
be reopened. A hard/nonfinite stop ends the whole run before Adam.
"""
from __future__ import annotations
import io
import json
import math
from pathlib import Path

import numpy as np

from . import lm2, runtime as rt, lm2_a_ppo as ppo, lm2_a_v3_objective as obj
from . import lm2_a_train as train, lm2_a_v2 as v2
from . import lm2_a_v3_fit as original, lm2_a_v3_pilot as pilot
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
INITIAL_LR=1.25e-5
MIN_LR=3.125e-6
REDUCE_KL=.01
SOFT_KL=.02
HARD_KL=.03
LOW_KL=.005
PHYSICAL=pilot.PHYSICAL
ATTEMPTS=pilot.ATTEMPTS
LABEL="V3_R1_4"
SCHEMA="IARL_LM2_A_V3_R1_PPO_ONCE_1"


def lr_policy():
    return dict(initial=INITIAL_LR,minimum=MIN_LR,maximum=INITIAL_LR,
                reduce_threshold=REDUCE_KL,reduce_factor=.5,soft_stop_threshold=SOFT_KL,
                hard_pre_update_sample_kl=HARD_KL,low_threshold=LOW_KL,per_full_pass_factor_low=1.25,
                soft_stop="skip_remaining_sgd_this_rollout_then_fresh_rollout_no_retry",
                hard_stop="stop_before_update_no_retry")


def ppo_config():
    return dict(obj.pilot_contract()["ppo"],learning_rate=INITIAL_LR)


def valid_lr(lr):
    return isinstance(lr,(int,float)) and math.isfinite(lr) and MIN_LR<=lr<=INITIAL_LR


def decision(metrics,gn,finite,lr):
    need(valid_lr(lr),"V3_R1_LR_DOMAIN")
    if not (finite is True and isinstance(gn,(float,int)) and math.isfinite(gn)
            and gn>=0 and original.metrics_ok(metrics)):
        return "HARD_INVALID",lr
    kl=metrics["diagnostic_approx_kl"]
    if kl>HARD_KL:return "HARD_KL",lr
    nxt=max(MIN_LR,lr*.5) if kl>REDUCE_KL else lr
    return ("SOFT_STOP" if kl>=SOFT_KL else "UPDATE"),nxt


def after_update(lr,values,last):
    need(valid_lr(lr) and 0<len(values)<=ppo.M and all(math.isfinite(x) for x in values),
         "V3_R1_PASS")
    if not last:return lr,None
    need(len(values)==ppo.M,"V3_R1_PASS_SIZE")
    mean=math.fsum(values)/len(values)
    return (min(INITIAL_LR,lr*1.25) if mean<LOW_KL else lr),mean


def portable_anchor(slot,index,pose,target):
    rec=json.loads((slot/f"anchor_review_{index:02d}.json").read_bytes())
    pin=rec["mode"]
    need(rec["rollout"]==index and pin["name"]==f"anchor_mode_{index:02d}.npz" and pin["bytes"]<=rt.LOG_CAP,
         "V3_R1_ANCHOR_MODE_NAME")
    with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
        need(z.files==["mode"] and z["mode"].dtype==np.float32,"V3_R1_ANCHOR_MODE_KEYS")
        got=original.anchor_metrics(z["mode"],pose,target)
    old=rec["metrics"]
    need(set(old)==set(got) and type(old["pose_rows"])==int and old["pose_rows"]==got["pose_rows"]
         and all(isinstance(old[k],(int,float)) and math.isfinite(old[k]) and
                 math.isclose(old[k],got[k],abs_tol=1e-7,rel_tol=1e-6)
                 for k in ("arm_loss","arm_left_mse","arm_right_mse")),"V3_R1_ANCHOR_REPLAY")
    return rec


def schedule():return pilot.schedule()


def end_of_rollout(rows,index):
    row=rows[index]
    need(row["kind"]=="sgd","V3_R1_SKIP_KIND")
    j=index
    while j<len(rows) and rows[j]["kind"]=="sgd" and rows[j]["rollout"]==row["rollout"]:j+=1
    return j


def soft_path(slot,index):return train.evpath(slot,index,"soft_stop")
def hard_path(slot):return slot/"gradient_stop.json"


def stop_record(row,metrics,gn,finite,lr):
    action,nxt=decision(metrics,gn,finite,lr)
    need(action!="UPDATE","V3_R1_STOP_DOMAIN")
    # JSON has no NaN/inf. None is an explicit replayable invalid value.
    clean=lambda x:x if isinstance(x,(int,float)) and math.isfinite(x) else None
    return dict(row=row,reason=action,loss={k:clean(v) for k,v in metrics.items()},
                grad_norm=clean(gn),finite=finite,learning_rate_before=lr,
                next_learning_rate=nxt,optimizer_attempted=False)


class Ledger(train.Ledger):
    def __init__(self,slot):
        super().__init__(slot,schedule())
        need(not hard_path(slot).exists(),"V3_R1_LEDGER_EXISTS")

    def soft_stop(self,metrics,gn,finite,lr):
        need(not self.failed and self.pending is None and self.index<len(self.rows),"V3_R1_LEDGER_CLOSED")
        row=self.rows[self.index];j=end_of_rollout(self.rows,self.index)
        record=stop_record(row,metrics,gn,finite,lr)
        need(record["reason"]=="SOFT_STOP","V3_R1_SOFT_GATE")
        record["skipped_optimizer_slots"]=j-self.index
        terrain.record(soft_path(self.slot,self.index),record)
        self.index=j
        return record["next_learning_rate"]

    def hard_stop(self,metrics,gn,finite,lr):
        need(not self.failed and self.pending is None and self.index<len(self.rows)
             and self.rows[self.index]["kind"]=="sgd","V3_R1_LEDGER_CLOSED")
        r=stop_record(self.rows[self.index],metrics,gn,finite,lr)
        need(r["reason"] in ("HARD_INVALID","HARD_KL"),"V3_R1_HARD_GATE")
        terrain.record(hard_path(self.slot),r)
        self.failed=True


def replay(slot,*,collection_replay=None):
    """Reconstruct exact charge, LR and actual Adam counter, even after crash.

    Logical rows have fixed indices (preserving reward/mask file names).
    Only a verified soft-stop receipt permits a jump. Open dispatches charge
    conservatively; a hard gate is a durable non-dispatch stop.
    """
    slot=Path(slot);rows=schedule();paths=set(slot.glob("event_*.json"))
    hp=hard_path(slot)
    charged=attempted=updates=transitions=completed=dispatched=skipped=0
    lr=INITIAL_LR;values=[];soft=[];hard=None;sgd=[];coll=[];i=0
    check_collection=v2.replay_collection if collection_replay is None else collection_replay
    while i<len(rows):
        row=rows[i];d=train.evpath(slot,i,"dispatch");r=train.evpath(slot,i,"result");s=soft_path(slot,i)
        if s in paths:
            need(row["kind"]=="sgd" and d not in paths and r not in paths,"V3_R1_SOFT_ORDER")
            rec=json.loads(s.read_bytes());j=end_of_rollout(rows,i)
            expected=stop_record(row,rec["loss"],rec["grad_norm"],rec["finite"],lr)
            expected["skipped_optimizer_slots"]=j-i
            need(rec==expected and rec["reason"]=="SOFT_STOP","V3_R1_SOFT_REPLAY")
            paths.remove(s);skipped+=j-i;soft.append(rec);lr=rec["next_learning_rate"];values=[];i=j
            continue
        if d not in paths:
            if hp.exists():
                rec=json.loads(hp.read_bytes())
                need(row["kind"]=="sgd" and rec==stop_record(row,rec["loss"],rec["grad_norm"],rec["finite"],lr)
                     and rec["reason"] in ("HARD_KL","HARD_INVALID"),"V3_R1_HARD_REPLAY")
                hard=rec
            break
        need(json.loads(d.read_bytes())==row,"V3_R1_DISPATCH_REPLAY")
        paths.remove(d);dispatched+=1;charged+=row["physical_controls"];attempted+=row["optimizer_attempts"]
        if r not in paths:break
        res=json.loads(r.read_bytes());paths.remove(r)
        need(res["dispatch"]==terrain.receipt(d) and type(res["ok"])==bool,"V3_R1_RESULT")
        m=res["report"]
        if row["kind"]=="sgd":
            action,used=decision(m["loss"],m["grad_norm"],m["gradient_finite"],lr)
            need(action=="UPDATE" and m["learning_rate_before"]==lr and m["learning_rate"]==used,
                 "V3_R1_SGD_LR")
            values.append(m["loss"]["diagnostic_approx_kl"])
            nxt,mean=after_update(used,values,row["minibatch"]==ppo.M-1)
            need(m["next_learning_rate"]==nxt and m["pass_mean_kl"]==mean,"V3_R1_PASS_REPLAY")
            if res["ok"]:
                need(m["adam"]==updates+1,"V3_R1_ADAM_REPLAY");updates+=1;lr=nxt
                sgd.append(dict(row=row,report=m))
            if mean is not None:values=[]
        else:
            need(res["ok"]==check_collection(slot,row,m),"V3_R1_COLLECTION_REPLAY")
            if res["ok"]:
                coll.append(dict(row=row,report=m))
                if row["kind"]=="collect":transitions+=row["physical_controls"]
            values=[]
        if not res["ok"]:break
        completed+=1;i+=1
    need(not paths and charged<=PHYSICAL and attempted<=ATTEMPTS
         and updates<=attempted and skipped+attempted<=ATTEMPTS
         and hp.exists()==(hard is not None),"V3_R1_LEDGER_GAP")
    complete=i==len(rows)
    if complete:
        need(charged==PHYSICAL and transitions==obj.ROLLOUTS*ppo.CAP and attempted==updates
             and skipped+updates==ATTEMPTS and completed+skipped==len(rows)
             and hard is None,"V3_R1_COMPLETE")
    ledger=dict(charged_controls=charged,optimizer_attempts=attempted,optimizer_updates=updates,
                training_transitions=transitions,dispatched_events=dispatched,completed_events=completed,
                skipped_optimizer_slots=skipped,soft_stops=len(soft),hard_gradient_stop=None if hard is None else hard["reason"],
                final_learning_rate=lr,complete=complete,accounting_verified=True)
    return ledger,dict(sgd=sgd,collections=coll,soft=soft,hard=hard)


def replay_ledger(slot):
    got,detail=replay(slot)
    if got["complete"]:
        expected={f"reward_{r['index']:04d}_{part}.npz" for r in schedule() if r["kind"]!="sgd" for part in ("raw","parts")}
        need({p.name for p in Path(slot).glob("reward_*.npz")}==expected,"V3_R1_REWARD_FILES")
    return got
