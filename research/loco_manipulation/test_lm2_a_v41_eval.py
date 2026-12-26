"""No simulator required. Prior evidence is optional for portable tests."""
import os
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from . import lm2_a_v41_eval as e, lm2_checkpoints as ck
from .test_lm2_a_eval import trace,CONSTANTS


def rows():
    result=[]
    for j in e.schedule():
        t={k:z[:,:64].copy() for k,z in trace(j).items()}
        result.extend(e.reduce_trace(t,j,*CONSTANTS))
    return result


class TestTriplets(unittest.TestCase):
    def test_schedule(self):
        jobs=e.schedule()
        self.assertEqual(len(jobs),6)
        self.assertEqual(sum(j["charged_controls"] for j in jobs),3072)
        for g in [0,1]:
            block=jobs[3*g:3*g+3]
            self.assertEqual(set(j["mode"] for j in block),set(e.MODES))
            for j in block:self.assertEqual(j["conditions"],block[0]["conditions"])
        self.assertFalse(e.contract()["training_authorized"])
        self.assertEqual(e.contract()["optimizer_updates"],0)
        self.assertEqual(e.contract()["episodes"],48)

    def test_track_against_r38_and_no_promotion(self):
        rs=rows()
        self.assertEqual(e.report_rows(rs)["disposition"],"C1_PASS_REVIEW")
        row=next(x for x in rs if x["mode"]=="V41_C1_4")
        row["metrics"]["tracking_rmse"][2]=1.
        got=e.report_rows(rs)
        self.assertEqual(got["tracking"]["V4_C1_4"]["passed"],16)
        self.assertEqual(got["tracking"]["V41_C1_4"]["passed"],15)
        self.assertEqual(got["disposition"],"HOLD_C1")
        self.assertFalse(got["continuation_authorized"])
        self.assertEqual(e.report_rows(rs[:-1])["disposition"],"INCOMPLETE")
        with self.assertRaises(RuntimeError):e.report_rows(rs+[rs[0]])
        row["seed"]+=1
        with self.assertRaises(RuntimeError):e.report_rows(rs)

    @unittest.skipUnless(os.getenv("LM41_SLOT"),"V41 fixture")
    def test_retain(self):
        pin,raw=e.retained(Path(os.environ["LM41_SLOT"]))
        self.assertEqual(pin["checkpoints"][0]["label"],"V41_C1_4")
        self.assertEqual(json.loads(raw)["source"]["head"],e.PARENT)

    @unittest.skipUnless(os.getenv("LM41_EVAL"),"C1 fixture")
    def test_replay_six_and_tamper(self):
        # Reuse old traces as structural fixtures only. No inference or scientific result.
        src=Path(os.environ["LM41_EVAL"])
        plan=json.loads((src/"plan.json").read_bytes())
        plan["prior_v41"]={"checkpoints":[dict(label=e.r.LABEL,policy=dict(sha256="1"*64))]}
        with TemporaryDirectory() as tmp:
            dst=Path(tmp).resolve()
            for name in ("constants.json","compiled_inventory.json","reset_00.npz","reset_01.npz"):
                (dst/name).write_bytes((src/name).read_bytes())
            for job in e.schedule():
                i=job["index"]
                old=next(j["index"] for j in e.previous_eval.schedule() if j["group"]==job["group"]
                         and j["mode"]==("R38" if job["mode"]=="R38" else "V4_C1_4"))
                dispatch=json.loads((src/f"batch_{old:02d}_dispatch.json").read_bytes())
                dispatch.update(job=job,policy_sha256=e.policy_pins(plan)[job["mode"]])
                pin=e.terrain.record(e.dispatch_path(dst,job,"dispatch"),dispatch)
                path=dst/f"trace_{i:02d}.npz"
                path.write_bytes((src/f"trace_{old:02d}.npz").read_bytes())
                rec=e.terrain.receipt(path)
                actual=e.reduce_trace(e.load_npz(path,rec),job,*e.read_constants(dst,plan))
                e.terrain.record(e.dispatch_path(dst,job,"result"),dict(dispatch=pin,rows=actual,trace=rec))
            ledger,report=e.replay(dst,plan)
            self.assertTrue(ledger["complete"])
            self.assertEqual(ledger["valid_controls"],3072)
            self.assertEqual(len(report["rows"]),48)
            path.write_bytes(b"bad")
            with self.assertRaises(RuntimeError):e.replay(dst,plan)

    def test_best_final(self):
        for same in (True,False):
            with TemporaryDirectory() as tmp:
                path=Path(tmp).resolve()
                def write(i):
                    cp=dict(rollout=i)
                    for k in ("policy","fullstate"):
                        n=f"{k}_{i}"
                        cp[k]=dict(name=n,**e.terrain.write(path/n,n.encode()))
                    return cp
                row=dict(rows()[0],tracking_pass=True)
                keeper=ck.BestFinal(path,[row["seed"]],[1],2)
                bad=dict(row,tracking_pass=False)
                keeper.observe(1,[bad if same else row],write)
                keeper.observe(2,[row if same else bad],write)
                done=dict(status="COMPLETE_TRAINING",complete=True,accounting_verified=True,worker_rc=0,error=None,matched_eval_authorized=False)
                with self.assertRaises(RuntimeError):keeper.finish(done,None)
                done["matched_eval_authorized"]=True
                self.assertEqual(keeper.finish(done,lambda cs,seeds:len(cs)),1 if same else 2)
                with self.assertRaises((RuntimeError,FileExistsError)):keeper.finish(done,None)
