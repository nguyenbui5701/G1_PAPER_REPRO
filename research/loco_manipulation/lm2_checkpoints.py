"""C1 checkpoint lifecycle for the next authorized training route.

The training supervisor supplies a typed snapshot writer, validation results
and a separately budgeted matched evaluator. This module never claims a GPU.
"""
from pathlib import Path
import json
import math
from .lm2 import need
from research.active_recovery import terrain_runtime as terrain


def score(rows):
    """Rank deterministic validation snapshots, using same fixed C1 seeds."""
    need(rows and len(set(x["seed"] for x in rows))==len(rows),"C1_VALIDATION_SEEDS")
    retained=passed=held=0
    errors=[]
    for x in rows:
        need(x["first_fault"] is None and x["command_id"]==0 and x["horizon"]==64
             and x["settle_controls"]==32,"C1_VALIDATION_ROW")
        if not x["survived"] or not x["tracking_pass"]:
            continue
        retained+=1
        n=x["c1_settled_controls"]
        run=x["c1_settled_streak"]
        need(0<=run<=n<=32,"C1_VALIDATION_HOLD")
        passed+=int(n>=16 and run>=25)
        held+=n
        m=x["metrics"]
        for key,limit in (("holder_rmse_m",.15),("world_tilt_p95_deg",30.)):
            vals=m[key]
            need(len(vals)==2 and all(math.isfinite(z) and z>=0 for z in vals),"C1_VALIDATION_ERROR")
            errors.append(max(vals)/limit)
    return (retained,passed,held,-sum(errors))


class BestFinal:
    """Keep immutable receipts. Equal scores choose the earlier checkpoint."""
    def __init__(self,slot,validation_seeds,test_seeds,final_rollout):
        self.slot=Path(slot)
        self.seeds=frozenset(validation_seeds)
        self.test=frozenset(test_seeds)
        need(self.seeds and self.test and self.seeds.isdisjoint(self.test)
             and final_rollout>0,"C1_VALIDATION_SPLIT")
        self.end=final_rollout
        self.last=0
        self.best=self.final=None
        self.rank=None

    def observe(self,rollout,rows,write_typed):
        need(self.last<rollout<=self.end and {x["seed"] for x in rows}==self.seeds,
             "C1_VALIDATION_ORDER")
        rank=score(rows)
        improved=self.rank is None or rank>self.rank
        if improved or rollout==self.end:
            cp=write_typed(rollout)
            need(cp["rollout"]==rollout,"C1_SNAPSHOT_STEP")
            self.verify(cp)
            terrain.record(self.slot/f"snapshot_{rollout:04d}.json",dict(rank=rank,checkpoint=cp))
            if improved:self.rank,self.best=rank,cp
            if rollout==self.end:self.final=cp
        self.last=rollout

    def verify(self,cp):
        for key in ("policy","fullstate"):
            pin=cp[key]
            need(Path(pin["name"]).name==pin["name"],"C1_SNAPSHOT_NAME")
            terrain.read_pinned(self.slot/pin["name"],pin)

    def finish(self,terminal,run_matched):
        need(self.final is not None and terminal["status"]=="COMPLETE_TRAINING"
             and terminal["accounting_verified"] is True and terminal["complete"] is True
             and terminal["worker_rc"]==0 and terminal["error"] is None
             and terminal["matched_eval_authorized"] is True,"C1_POST_TRAIN_GATE")
        unique={}
        roles={}
        for role,cp in (("best",self.best),("final",self.final)):
            self.verify(cp)
            digest=cp["policy"]["sha256"]
            roles[role]=digest
            unique[digest]=cp
        # Exclusive receipt before dispatch prevents an implicit retry after failure.
        terrain.record(self.slot/"best_final.json",dict(roles=roles,checkpoints=list(unique.values()),
                       test_seeds=sorted(self.test)))
        return run_matched(list(unique.values()),sorted(self.test))
