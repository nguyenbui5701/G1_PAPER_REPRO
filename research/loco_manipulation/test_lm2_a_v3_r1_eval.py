"""Host-only V3-R1 matched eval invariants; real retained archive optional."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from . import lm2_a_v3_r1_eval as e
from .test_lm2_a_eval import trace, CONSTANTS, DEFAULT
from research.active_recovery import terrain_runtime as terrain

def synth(error_ref=.2,error_candidate=.15,tilt_ref=40.,tilt_candidate=30.,track_candidate=.1):
    rs=[]
    for j in e.schedule():
        is_ref=j["mode"]=="R38"
        t=trace(j,error=error_ref if is_ref else error_candidate,
                tilt=tilt_ref if is_ref else tilt_candidate,tracking=.1 if is_ref else track_candidate)
        rs+=e.reduce_trace(t,j,*CONSTANTS)
    return rs

class V3R1EvalTests(unittest.TestCase):
    def test_budget_and_pairs(self):
        jobs=e.schedule()
        self.assertEqual(len(jobs),16)
        self.assertEqual(sum(j["charged_controls"] for j in jobs),48000)
        for g in range(8):
            a,b=jobs[g*2:g*2+2]
            self.assertEqual(a["conditions"],b["conditions"])
            self.assertEqual({a["mode"],b["mode"]},set(e.MODES))
        for mode in e.MODES:
            self.assertEqual([c["seed"] for j in jobs if j["mode"]==mode for c in j["conditions"]],
                             list(range(2602121,2602169)))
        c=e.contract()
        self.assertEqual(c["episodes"],96);self.assertEqual(c["optimizer_updates"],0)
        self.assertFalse(c["training_authorized"]);self.assertFalse(c["continuation_authorized"])
        self.assertFalse(c["autoreset"]);self.assertTrue(c["shared_reset"])

    def test_continuation_screen_not_authority(self):
        r=e.report_rows(synth())
        self.assertEqual(r["disposition"],"CONTINUATION_REVIEW")
        self.assertTrue(r["physical_improvement_screen"])
        self.assertFalse(r["pass_all"])
        self.assertFalse(r["continuation_authorized"])
        self.assertFalse(r["scientific_acceptance"])
        self.assertIsNone(r["parent_selected"])

    def test_no_improvement_or_locomotion_failure(self):
        self.assertEqual(e.report_rows(synth(error_candidate=.2,tilt_candidate=40.))["disposition"],
                         "HOLD_POSE_COMPATIBILITY")
        self.assertEqual(e.report_rows(synth(track_candidate=.2))["disposition"],"HOLD_LOCOMOTION")
        rs=synth()
        ref=next(r for r in rs if r["mode"]=="R38")
        ref.update(survived=False,metrics=None)
        self.assertEqual(e.report_rows(rs)["disposition"],"HOLD_REFERENCE")
        self.assertEqual(e.report_rows(rs[:-1])["disposition"],"INCOMPLETE")

    def test_gate_pass_and_cohort_harm(self):
        r=e.report_rows(synth(error_candidate=.03,tilt_candidate=5.))
        self.assertEqual(r["disposition"],"CANDIDATE_PASS_REVIEW")
        self.assertTrue(r["pass_all"])
        rs=synth()
        for row in rs:
            if row["mode"]==e.MODES[1] and row["reset_kind"]=="nominal":
                row["metrics"]["holder_rmse_m"]=[.21,.21]
        self.assertFalse(e.report_rows(rs)["physical_improvement_screen"])

    def test_gate_duration_and_reacquisition(self):
        j=e.schedule()[0];t=trace(j,error=.2,tilt=40.)
        for sl in (slice(0,2),slice(55,59)):
            t["holder_error"][:,sl]=.04;t["world_tilt"][:,sl]=np.deg2rad(8)
        r=e.reduce_trace(t,j,*CONSTANTS)[0]["hold"]
        self.assertEqual(r,dict(gate_controls=6,settled_gate_controls=4,max_consecutive_controls=4,
            settled_max_consecutive_controls=4,first_gate_control=1,initial_hold_controls=2,reacquired_control=56))
        t["holder_error"][:,:2]=.2
        r=e.reduce_trace(t,j,*CONSTANTS)[0]["hold"]
        self.assertEqual(r["first_gate_control"],56);self.assertIsNone(r["reacquired_control"])

    def test_stopped_lane_excludes_terminal_and_padding(self):
        j=e.schedule()[0];t=trace(j)
        t["terminal"][0,2]=t["done"][0,2]=1
        for v in t.values():v[0,3:]=0
        r=e.reduce_trace(t,j,*CONSTANTS)[0]
        self.assertEqual(r["hold"]["gate_controls"],2)
        self.assertFalse(r["survived"]);self.assertIsNone(r["metrics"])
        self.assertEqual(r["active_controls"],3)

    def test_receipts_replay_budget_tamper(self):
        with TemporaryDirectory() as d:
            slot=Path(d)
            plan=dict(geometry=dict(pose_target=DEFAULT.tolist()),prior_v3_r1=dict(checkpoints=[
                dict(label=e.MODES[1],policy=dict(sha256=e.POLICY_SHA))]))
            reset={}
            for j in e.schedule():
                g,idx=j["group"],j["index"]
                if g not in reset:
                    n=len(j["conditions"])
                    w={k:np.zeros((n,)+shape,np.uint32 if k=="rng" else np.float32)
                       for k,shape in e.RESET_SHAPES.items()}
                    w["actor"][:,9:12]=w["critic"][:,9:12]=j["command"]
                    w["phase_dt"][:]=2*np.pi*e.a.DT*1.375
                    w["phase"][:]=[0.,np.pi]
                    reset[g]=dict(group=g,full_sha256="0"*64,witness=e.save_npz(slot/f"reset_{g:02d}.npz",w),
                                  digests=e.prior.digest_reset(w))
                dispatch=terrain.record(e.dispatch_path(slot,j,"dispatch"),
                    dict(job=j,reset=reset[g],policy_sha256=e.policy_pins(plan)[j["mode"]]))
                t=trace(j)
                terrain.record(e.dispatch_path(slot,j,"result"),dict(dispatch=dispatch,
                    trace=e.save_npz(slot/f"trace_{idx:02d}.npz",t),rows=e.reduce_trace(t,j,*CONSTANTS)))
            with patch.object(e,"read_constants",return_value=CONSTANTS):
                ledger,r=e.replay(slot,plan)
                self.assertEqual(ledger["charged_controls"],48000);self.assertEqual(ledger["active_controls"],48000)
                self.assertTrue(ledger["complete"]);self.assertTrue(r["pass_all"])
                p=e.dispatch_path(slot,e.schedule()[1],"dispatch");raw=p.read_bytes()
                data=json.loads(raw);data["reset"]["full_sha256"]="1"*64;p.write_bytes(terrain.canonical(data))
                with self.assertRaisesRegex(RuntimeError,"EVAL_MATCHED_RESET"):e.replay(slot,plan)
                p.write_bytes(raw)
                p=e.dispatch_path(slot,e.schedule()[-1],"result");raw=p.read_bytes();p.unlink()
                ledger,_=e.replay(slot,plan)
                self.assertEqual(ledger["charged_controls"],48000);self.assertFalse(ledger["complete"])
                p.write_bytes(raw)
                (slot/"trace_00.npz").write_bytes(b"tampered")
                with self.assertRaises(RuntimeError):e.replay(slot,plan)

    @unittest.skipUnless(os.getenv("LM2_V3_R1_EVAL_FIXTURE"),"retained archive optional")
    def test_retained_r1(self):
        p=Path(os.environ["LM2_V3_R1_EVAL_FIXTURE"]).resolve()
        r,plan=e.retained_r1(p)
        self.assertEqual(r["ledger"]["optimizer_updates"],96)
        self.assertEqual(r["checkpoints"][0]["policy"]["sha256"],e.POLICY_SHA)
        self.assertEqual(plan["source"]["head"],e.PARENT)

    @unittest.skipUnless(all(os.getenv(k) for k in ("LM2_V3_R1_EVAL_FIXTURE","LM2_V3_EVAL_FAILED_FIXTURE",
         "LM2_V3_EVAL_PREFLIGHT_FIXTURE")),"historical archives optional")
    def test_exact_historical_admission(self):
        p=Path(os.environ["LM2_V3_R1_EVAL_FIXTURE"]).resolve()
        ret,old=e.retained_r1(p)
        fe,fp=e.r1.retained_failed(Path(os.environ["LM2_V3_EVAL_FAILED_FIXTURE"]).resolve())
        pe,pp=e.r1.old.retained_preflight(Path(os.environ["LM2_V3_EVAL_PREFLIGHT_FIXTURE"]).resolve())
        held=dict(pp,source=dict(head=e.v3.HELD_SOURCE,tree=e.v3.HELD_TREE),
                  preflight=e.v3.contract(False),runtime_authorized=False)
        held.pop("approved_host_source");held.pop("approved_host_plan_sha256")
        self.assertEqual(terrain.sha(terrain.canonical(held)),e.v3.HELD_PLAN_SHA)
        host=(p/"host_plan.json").read_bytes()
        files={k:(p/k).read_bytes() for k in ("lm2_scene.xml","lm2_robot.xml")}
        current=dict(head="a"*40,tree="b"*40)
        with patch.object(e,"source_check",return_value=current),patch.object(e,"retained_r1",return_value=(ret,old)), \
             patch.object(e.r1,"retained_failed",return_value=(fe,fp)), \
             patch.object(e.r1.old,"retained_preflight",return_value=(pe,pp)), \
             patch.object(e.v3,"held_plan",return_value=(held,host,files,{})):
            plan,raw,actual,_=e.admission(Path(old["lm2_host_path"]),current["head"])
            self.assertNotIn("training",plan)
            self.assertFalse(plan["training_authorized"])
            self.assertFalse(plan["continuation_authorized"])
            self.assertTrue(plan["matched_eval_authorized"])
            self.assertEqual(plan["prior_v3_r1"],ret)
            self.assertEqual(raw,host);self.assertEqual(actual,files)
            # Tampering the consumed plan breaks exact historical reconstruction.
            with patch.object(e,"retained_r1",return_value=(ret,dict(old,training_authorized=False))):
                with self.assertRaisesRegex(RuntimeError,"EVAL_R1_HISTORICAL_PLAN"):
                    e.admission(Path(old["lm2_host_path"]),current["head"])

    def test_consumed_or_bad_admission_no_gpu_sample(self):
        with TemporaryDirectory() as d:
            slot=Path(d)/"slot"
            with patch.object(e,"SLOT",slot),patch.object(e,"admission",side_effect=RuntimeError("BAD")),patch.object(e.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"BAD"):e.supervise(None,"bad")
                gpu.assert_not_called();self.assertFalse(slot.exists())
            slot.mkdir()
            with patch.object(e,"SLOT",slot),patch.object(e,"admission",return_value=({},b"",{},{})),patch.object(e.terrain,"STORAGE",slot.parent),patch.object(e.shutil,"disk_usage",return_value=SimpleNamespace(free=e.rt.FREE_RESERVE)),patch.object(e.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"EVAL_SLOT_CONSUMED"):e.supervise(None,"ok")
                gpu.assert_not_called()

if __name__=="__main__":unittest.main()
