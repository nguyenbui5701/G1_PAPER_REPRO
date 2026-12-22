"""Host regressions for V3-R1 authorization, exact accounting and KL policy."""
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from . import lm2_a_v3_r1 as route, lm2_a_v3_r1_control as c, lm2_a_train as t
from . import lm2_a_v3_fit as oldfit, lm2_a_v3_objective as obj, lm2_a_ppo as ppo
from research.active_recovery import terrain_runtime as terrain


def metrics(kl=.001):
    return dict(ppo_loss=.1,arm_loss=.2,lower_loss=.01,combined_loss=.31,
                arm_left_mse=.25,arm_right_mse=.1,diagnostic_approx_kl=kl,
                diagnostic_clip_fraction=.15,pose_rows=760.)


def collection(slot,row,report):return report["valid"]


class R1Tests(unittest.TestCase):
    def test_contract_and_budget(self):
        d=route.contract()
        self.assertEqual(d["ppo"],dict(obj.pilot_contract()["ppo"],learning_rate=1.25e-5))
        self.assertEqual(d["optimizer_updates_authorized"],96)
        self.assertEqual(d["native_controls_authorized"],1052576)
        self.assertEqual(d["checkpoint_optimizer_updates_range"],[0,96])
        self.assertNotIn("checkpoint_optimizer_updates",d)
        self.assertEqual(d["checkpoint_normalizer_counts"],[447741952])
        self.assertFalse(d["matched_eval_authorized"])
        self.assertFalse(route.contract(False)["training_authorized"])
        self.assertEqual(route.contract(False)["native_controls_authorized"],0)
        self.assertNotEqual(route.SLOT,route.old.SLOT)

    def test_controller_exact_boundaries(self):
        L=c.INITIAL_LR
        self.assertEqual(c.decision(metrics(.01),2.,True,L),("UPDATE",L))
        self.assertEqual(c.decision(metrics(.010001),2.,True,L),("UPDATE",L/2))
        self.assertEqual(c.decision(metrics(.019999),2.,True,c.MIN_LR),("UPDATE",c.MIN_LR))
        for kl in (.02,.03):
            self.assertEqual(c.decision(metrics(kl),2.,True,L),("SOFT_STOP",L/2))
        self.assertEqual(c.decision(metrics(.030001),2.,True,L),("HARD_KL",L))
        for m,g,f in ((metrics(float("nan")),2.,True),(metrics(),float("inf"),True),
                       (metrics(),2.,False),(dict(metrics(),pose_rows=0),2.,True)):
            self.assertEqual(c.decision(m,g,f,L),("HARD_INVALID",L))
        self.assertEqual(c.after_update(L/2,[.001]*8,True),(L/2*1.25,.001))
        self.assertEqual(c.after_update(L,[.001]*8,True),(L,.001))
        self.assertEqual(c.after_update(L/2,[.02]*8,True),(L/2,.02))
        self.assertEqual(c.after_update(L/2,[.001]*2,False),(L/2,None))

    def build_trace(self,slot,stops):
        ledger=c.Ledger(slot);lr=c.INITIAL_LR;adam=0;values=[]
        while ledger.index<len(ledger.rows):
            row=ledger.rows[ledger.index]
            if row["kind"]!="sgd":
                i=ledger.begin(row["kind"],row["rollout"]);ledger.end(i,True,dict(valid=True));values=[]
                continue
            key=(row["rollout"],row["pass_id"],row["minibatch"])
            if key in stops:
                lr=ledger.soft_stop(metrics(stops[key]),2.,True,lr);values=[]
                continue
            kl=.015 if row["minibatch"]==0 and row["pass_id"]==0 else .001
            m=metrics(kl);action,used=c.decision(m,2.,True,lr);assert action=="UPDATE"
            values.append(kl);nxt,mean=c.after_update(used,values,row["minibatch"]==7)
            i=ledger.begin("sgd",*key);adam+=1
            ledger.end(i,True,dict(adam=adam,grad_norm=2.,loss=m,gradient_finite=True,
                learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
            lr=nxt
            if mean is not None:values=[]
        return adam,lr

    def test_full_variable_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);adam,lr=self.build_trace(s,{(1,0,2):.025,(2,0,0):.02,(4,2,7):.03})
            g,detail=c.replay(s,collection_replay=collection)
            self.assertEqual(adam,49);self.assertEqual(g["optimizer_attempts"],49)
            self.assertEqual(g["optimizer_updates"],49);self.assertEqual(g["skipped_optimizer_slots"],47)
            self.assertEqual(g["soft_stops"],3);self.assertEqual(g["completed_events"],55)
            self.assertEqual(g["charged_controls"],1052576);self.assertEqual(g["training_transitions"],1048576)
            self.assertEqual(g["final_learning_rate"],lr);self.assertTrue(g["complete"])
            self.assertEqual(len(detail["collections"]),6)
            self.assertEqual(len(detail["sgd"]),49)
            first_skip=detail["soft"][0]
            self.assertFalse(first_skip["optimizer_attempted"])
            self.assertEqual(first_skip["skipped_optimizer_slots"],22)
            self.assertFalse(t.evpath(s,first_skip["row"]["index"],"dispatch").exists())

    def test_full_no_skips(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);adam,lr=self.build_trace(s,{})
            g,_=c.replay(s,collection_replay=collection)
            self.assertTrue(g["complete"]);self.assertEqual(adam,96)
            self.assertEqual(g["optimizer_updates"],96);self.assertEqual(g["skipped_optimizer_slots"],0)
            self.assertEqual(g["final_learning_rate"],lr)

    def test_soft_skip_tamper_and_illegal_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);self.build_trace(s,{(1,0,0):.025})
            row=next(r for r in c.schedule() if r["kind"]=="sgd")
            name=c.soft_path(s,row["index"])
            original=name.read_bytes();rec=json.loads(original);rec["skipped_optimizer_slots"]=1
            name.write_bytes(terrain.canonical(rec))
            with self.assertRaisesRegex(RuntimeError,"V3_R1_SOFT_REPLAY"):c.replay(s,collection_replay=collection)
            name.write_bytes(original)
            terrain.record(t.evpath(s,row["index"]+1,"dispatch"),c.schedule()[row["index"]+1])
            with self.assertRaisesRegex(RuntimeError,"V3_R1_LEDGER_GAP"):c.replay(s,collection_replay=collection)

    def before_first_sgd(self,s):
        l=c.Ledger(s)
        for kind,r in (("eval",0),("collect",1)):
            i=l.begin(kind,r);l.end(i,True,dict(valid=True))
        return l

    def test_hard_and_invalid_not_charged(self):
        for kl,expected in ((.031,"HARD_KL"),(float("nan"),"HARD_INVALID")):
            with tempfile.TemporaryDirectory() as d:
                s=Path(d);l=self.before_first_sgd(s)
                l.hard_stop(metrics(kl),2.,True,c.INITIAL_LR)
                with self.assertRaisesRegex(RuntimeError,"PPO_LEDGER_CLOSED"):l.begin("sgd",1,0,0)
                g,detail=c.replay(s,collection_replay=collection)
                self.assertFalse(g["complete"]);self.assertEqual(g["optimizer_attempts"],0)
                self.assertEqual(g["charged_controls"],264144)
                self.assertEqual(g["hard_gradient_stop"],expected)
                self.assertFalse(detail["hard"]["optimizer_attempted"])

    def test_interrupted_dispatch_conservative(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);l=self.before_first_sgd(s)
            l.begin("sgd",1,0,0)
            g,_=c.replay(s,collection_replay=collection)
            self.assertEqual(g["optimizer_attempts"],1);self.assertEqual(g["optimizer_updates"],0)
            self.assertFalse(g["complete"])

    def test_lr_result_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);self.build_trace(s,{})
            path=t.evpath(s,2,"result")
            rec=json.loads(path.read_bytes());rec["report"]["learning_rate"]=c.INITIAL_LR
            path.write_bytes(terrain.canonical(rec))
            with self.assertRaisesRegex(RuntimeError,"V3_R1_SGD_LR"):c.replay(s,collection_replay=collection)

    def test_portable_anchor_tolerance_and_exact_counts(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);pose=(np.arange(ppo.N)%2).astype(np.uint8);target=np.full(14,.4,np.float32)
            mode=np.zeros((ppo.N,29),np.float32)
            rec=oldfit.anchor_review(s,0,mode,pose,target)
            rec["metrics"]["arm_loss"]+=8.565e-9
            fp=s/"anchor_review_00.json";terrain.record(fp,rec)
            self.assertEqual(c.portable_anchor(s,0,pose,target),rec)
            rec["metrics"]["pose_rows"]+=1;fp.write_bytes(terrain.canonical(rec))
            with self.assertRaisesRegex(RuntimeError,"V3_R1_ANCHOR_REPLAY"):c.portable_anchor(s,0,pose,target)

    def test_hold_and_consumed_slot(self):
        with patch.object(route,"RUNTIME_GO",False),patch.object(t,"supervise") as sup:
            with self.assertRaisesRegex(RuntimeError,"V3_R1_RUNTIME_HOLD"):route.supervise(None,"new")
            sup.assert_not_called()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);slot=root/"used";slot.mkdir()
            file=slot/"terminal.json";file.write_text("original")
            with patch.object(route,"SLOT",slot),patch.object(terrain,"STORAGE",root),patch.object(route,"admission",return_value=({},b"",{},{})),patch.object(t.shutil,"disk_usage",return_value=SimpleNamespace(free=route.rt.FREE_RESERVE)),patch.object(route.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):route.supervise(None,"new")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertEqual(file.read_text(),"original")
            raw=terrain.canonical(dict(training_authorized=True,runtime_authorized=True))
            (slot/"plan.json").write_bytes(raw)
            terrain.record(slot/"claim.json",dict(supervisor_pid=-1,token="wrong",plan_sha256=terrain.sha(raw)))
            with patch.object(route,"SLOT",slot),patch.object(route,"admission") as admit,patch.object(route.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_CLAIM"):route.worker(slot,"wrong")
                admit.assert_not_called();gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM2_V3_FAILED_FIXTURE") and os.getenv("LM2_V3_FIXTURE"),"real archives optional")
    def test_actual_consumed_evidence_and_r1_admission(self):
        f=Path(os.environ["LM2_V3_FAILED_FIXTURE"]);q=Path(os.environ["LM2_V3_FIXTURE"])
        e,old=route.retained_failed(f);pe,pre=route.old.retained_preflight(q)
        self.assertEqual(e["ledger"]["optimizer_updates"],2)
        self.assertGreater(e["kl"][2],.03)
        self.assertEqual(terrain.canonical(route.reconstruct_failed(pre,pe)),(f/"plan.json").read_bytes())
        held=dict(pre)
        for key in ("approved_host_source","approved_host_plan_sha256"):held.pop(key)
        held.update(source=pre["approved_host_source"],preflight=route.v3.contract(False),runtime_authorized=False)
        with patch.object(route,"source_check",return_value={"head":"new","tree":"tree"}),patch.object(route,"retained_failed",return_value=(e,old)),patch.object(route.old,"retained_preflight",return_value=(pe,pre)),patch.object(route.v3,"held_plan",return_value=(held,b"host",{},{})):
            plan,_,_,_=route.admission(None,"new")
            self.assertEqual(plan["training"],route.contract())
            self.assertEqual(plan["prior_failed_v3_pilot"],e)
            self.assertTrue(plan["training_authorized"]);self.assertFalse(plan["matched_eval_authorized"])
            with patch.object(route,"retained_failed",return_value=(e,dict(old,projection={}))):
                with self.assertRaisesRegex(RuntimeError,"V3_R1_HISTORICAL_PLAN"):route.admission(None,"new")
        with patch.object(route,"FAILED_MANIFEST","bad"):
            with self.assertRaisesRegex(RuntimeError,"V3_R1_FAILED_MANIFEST"):route.retained_failed(f)

    def test_failed_admission_never_samples_gpu(self):
        with patch.object(route,"source_check",return_value={}),patch.object(route,"retained_failed",side_effect=RuntimeError("BAD_FAILED")),patch.object(route.rt,"gpu_sample") as gpu:
            with self.assertRaisesRegex(RuntimeError,"BAD_FAILED"):route.supervise(None,"new")
            gpu.assert_not_called()


if __name__=="__main__":unittest.main()
