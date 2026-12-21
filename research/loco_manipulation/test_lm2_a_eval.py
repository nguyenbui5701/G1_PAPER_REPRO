"""Host-only LM2-A matched evaluation gates and receipt replay."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from . import lm2_a_eval as e
from . import lm2_a_contract as a
from research.active_recovery import terrain_runtime as terrain

DEFAULT=np.zeros(29,np.float32)
CAPS=np.tile(np.asarray([-50.,50.],np.float32),(29,1))
ALIM=np.ones(29,bool)
CONSTANTS=(DEFAULT,CAPS,CAPS,ALIM)

def trace(job, error=.03, tilt=5., tracking=.1):
    n=len(job["conditions"])
    t={k:np.zeros((n,e.H)+shape,np.float32) for k,shape in e.SHAPES.items()}
    for k in (*e.GATES,"active","valid"):t[k][:]=1
    t["steps"][:]=np.arange(1,e.H+1)
    t["pose_seed"][:]=int(job["reset_kind"]=="pose")
    t["command_id"][:]=job["command_id"]
    for k in ("command_pre","command_post","actor_command","critic_command"):t[k][:]=job["command"]
    t["holder_error"][:]=error;t["world_tilt"][:]=np.deg2rad(tilt);t["tracking2"][:]=tracking**2
    t["height"][:]=.7
    return t

def rows(job,**kw):
    return e.reduce_trace(trace(job,**kw),job,*CONSTANTS)

class EvalTests(unittest.TestCase):
    def test_exact_schedule(self):
        s=e.schedule()
        self.assertEqual(len(s),24)
        self.assertEqual(sum(r["charged_controls"] for r in s),72000)
        for m in e.MODES:
            c=[x for r in s if r["mode"]==m for x in r["conditions"]]
            self.assertEqual([x["seed"] for x in c],list(range(2602121,2602169)))
        self.assertEqual(e.contract()["optimizer_updates"],0)
        self.assertFalse(e.contract()["training_authorized"])
        self.assertFalse(e.contract()["autoreset"])

    def test_settle_per_cohort(self):
        for job in e.schedule()[:6]:
            t=trace(job)
            settle=job["conditions"][0]["settle_controls"]
            t["holder_error"][:,:settle]=1
            self.assertTrue(all(r["holder_pass"] for r in e.reduce_trace(t,job,*CONSTANTS)))
            t["holder_error"][:,settle:]=.06
            self.assertFalse(any(r["holder_pass"] for r in e.reduce_trace(t,job,*CONSTANTS)))

    def test_terminal_stops_and_no_survival_at_final_tick(self):
        job=e.schedule()[0];t=trace(job)
        for i,tick in ((0,20),(1,499)):
            t["done"][i,tick]=t["terminal"][i,tick]=1
            for v in t.values():v[i,tick+1:]=0
        result=e.reduce_trace(t,job,*CONSTANTS)
        self.assertEqual(result[0]["active_controls"],21)
        self.assertFalse(result[1]["survived"])
        self.assertIsNone(result[0]["metrics"])
        t["active"][0,21]=1
        with self.assertRaisesRegex(RuntimeError,"EVAL_TRACE_PREFIX"):e.reduce_trace(t,job,*CONSTANTS)

    def test_fault_is_not_terminal_or_valid(self):
        job=e.schedule()[0];t=trace(job)
        t["force"][0,2,0]=51
        t["valid"][0,2]=0
        for v in t.values():v[0,3:]=0
        r=e.reduce_trace(t,job,*CONSTANTS)[0]
        self.assertEqual(r["first_fault"],3);self.assertEqual(r["valid_controls"],2)
        self.assertIsNone(r["terminal_control"])
        t["valid"][0,2]=1
        with self.assertRaisesRegex(RuntimeError,"EVAL_TRACE_PREFIX"):e.reduce_trace(t,job,*CONSTANTS)

    def test_clock_command_target_reward_and_truncation(self):
        job=e.schedule()[6]
        for key,value in (("steps",0),("truncation",1),("command_post",99),("target",99),
                          ("reward",1),("world_tilt",np.nan),("lm2_contact_ok",0)):
            t=trace(job);t[key][0,0]=value
            self.assertFalse(e.step_valid(np,t,job,*CONSTANTS)[0,0]) if key!="steps" else None
            with self.assertRaisesRegex(RuntimeError,"EVAL_TRACE_PREFIX"):e.reduce_trace(t,job,*CONSTANTS)

    def test_candidate_independent_and_reference_not_holder_gated(self):
        all_rows=[]
        for job in e.schedule():
            all_rows.extend(rows(job,error=.3 if job["mode"]=="R38" else .03,
                                 tracking=.13 if job["mode"]=="A20" else .1))
        report=e.report_rows(all_rows)
        self.assertEqual(report["disposition"],"CANDIDATE_PASS_REVIEW")
        self.assertTrue(report["reference_ok"]);self.assertTrue(report["candidates"]["A10"]["pass_all"])
        self.assertFalse(report["candidates"]["A20"]["pass_all"]);self.assertIsNone(report["parent_selected"])
        ref=next(r for r in all_rows if r["mode"]=="R38")
        ref["survived"]=False
        self.assertEqual(e.report_rows(all_rows)["disposition"],"HOLD_REFERENCE")

    def test_complete_scientific_hold(self):
        rs=[x for job in e.schedule() for x in rows(job,error=.2)]
        report=e.report_rows(rs)
        self.assertEqual(report["disposition"],"HOLD_POSE_COMPATIBILITY")
        self.assertFalse(report["scientific_acceptance"])
        self.assertEqual(e.report_rows(rs[:-1])["disposition"],"INCOMPLETE")

    def test_full_receipt_replay_and_trace_tamper(self):
        with TemporaryDirectory() as d:
            slot=Path(d)
            plan=dict(geometry=dict(pose_target=DEFAULT.tolist()),prior_training=dict(checkpoints=[
                dict(label="A10",policy=dict(sha256="a"*64)),dict(label="A20",policy=dict(sha256="b"*64))]))
            reset={}
            for j in e.schedule():
                g,idx=j["group"],j["index"]
                if g not in reset:
                    n=len(j["conditions"])
                    w={k:np.zeros((n,)+shape,np.uint32 if k=="rng" else np.float32)
                       for k,shape in e.RESET_SHAPES.items()}
                    w["actor"][:,9:12]=w["critic"][:,9:12]=j["command"]
                    w["phase_dt"][:]=2*np.pi*a.DT*1.375
                    w["phase"][:]=[0.,np.pi]
                    reset[g]=dict(group=g,full_sha256="0"*64,witness=e.save_npz(slot/f"reset_{g:02d}.npz",w),
                                  digests=e.prior.digest_reset(w))
                dispatch=terrain.record(e.dispatch_path(slot,j,"dispatch"),
                    dict(job=j,reset=reset[g],policy_sha256=e.policy_pins(plan)[j["mode"]]))
                t=trace(j)
                terrain.record(e.dispatch_path(slot,j,"result"),dict(dispatch=dispatch,
                    trace=e.save_npz(slot/f"trace_{idx:02d}.npz",t),rows=e.reduce_trace(t,j,*CONSTANTS)))
            with patch.object(e,"read_constants",return_value=CONSTANTS):
                ledger,report=e.replay(slot,plan)
                self.assertEqual(ledger["charged_controls"],72000);self.assertEqual(ledger["active_controls"],72000)
                self.assertTrue(ledger["complete"]);self.assertTrue(report["candidates"]["A20"]["pass_all"])
                # An independently changed matched-state claim is rejected.
                p=e.dispatch_path(slot,e.schedule()[1],"dispatch");old=p.read_bytes()
                data=json.loads(old);data["reset"]["full_sha256"]="1"*64;p.write_bytes(terrain.canonical(data))
                with self.assertRaisesRegex(RuntimeError,"EVAL_MATCHED_RESET"):e.replay(slot,plan)
                p.write_bytes(old)
                # Missing final result is fully charged but not complete.
                p=e.dispatch_path(slot,e.schedule()[-1],"result");old=p.read_bytes();p.unlink()
                ledger,_=e.replay(slot,plan)
                self.assertEqual(ledger["charged_controls"],72000);self.assertFalse(ledger["complete"])
                p.write_bytes(old)
                (slot/"trace_00.npz").write_bytes(b"tampered")
                with self.assertRaises(RuntimeError):e.replay(slot,plan)

    @unittest.skipUnless(os.getenv("LM2_PPO_FIXTURE"),"exact PPO receipt fixture optional")
    def test_retained_training_and_tamper(self):
        p=Path(os.environ["LM2_PPO_FIXTURE"])
        report=e.retained_training(p)
        self.assertEqual(report["ledger"]["optimizer_updates"],800)
        self.assertEqual(report["ledger"]["training_transitions"],5242880)
        import shutil
        with TemporaryDirectory() as d:
            probe=Path(d)/"copy";shutil.copytree(p,probe)
            (probe/"policy_A20.msgpack").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError,"EVAL_TRAIN_MANIFEST"):e.retained_training(probe)

    @unittest.skipUnless(os.getenv("LM2_EVAL_FIXTURE"),"exact completed evaluation optional")
    def test_v2_reweight_authenticated_settled_trace(self):
        # Descriptive counterfactual ONLY; no new policy trajectory, no SGD.
        # Original orientation score is reconstructed algebraically from the
        # V1 delta, since full SO(3) quaternion is absent in retained traces.
        from . import lm2_a_contract as a
        import hashlib
        root=Path(os.environ["LM2_EVAL_FIXTURE"])
        p=(root/"plan.json").read_bytes()
        self.assertEqual(hashlib.sha256(p).hexdigest(),
            "16afaf3e6972b67710b1cf5ebcb0c51cd3b1953a56d772a5f6df03592979ad91")
        plan=json.loads(p);ledger,report=e.replay(root,plan)
        self.assertTrue(ledger["complete"])
        self.assertEqual(ledger["valid_controls"],72000)
        _,caps,_,_=e.read_constants(root,plan)
        pose=np.asarray(plan["geometry"]["pose_target"])
        by_mode={m:[] for m in e.MODES}
        for job in e.schedule():
            ix=job["index"];settle=job["conditions"][0]["settle_controls"]
            result=json.loads((root/f"batch_{ix:02d}_result.json").read_bytes())
            t=e.load_npz(root/f"trace_{ix:02d}.npz",result["trace"])
            sl=np.s_[:,settle:]
            err=t["holder_error"][sl]
            tau=np.mean((t["force"][sl]/np.max(np.abs(caps),axis=-1))**2,axis=-1)
            old_pos=np.exp(-(err/a.POSITION_SIGMA_M)**2).mean(-1)
            rot=(t["delta"][sl]/a.DT-a.WEIGHTS[0]*old_pos-a.WEIGHTS[2]*tau)/a.WEIGHTS[1]
            self.assertTrue(np.all((rot>=-1e-5)&(rot<=1.+1e-5)))
            raw,_=a.reward_revision_terms(np,err,rot,tau,t["qpos"][sl],
                t["qvel"][sl],pose,t["action"][sl],t["action"][:,settle-1:-1])
            parts=a.reward_revision_parts(raw)
            self.assertTrue(all(np.isfinite(v).all() for v in parts.values()))
            by_mode[job["mode"]].append(np.stack([v.ravel() for v in parts.values()],axis=-1))
        for mode,rows in by_mode.items():
            tab=np.concatenate(rows)
            self.assertEqual(tab.shape,(20800,6))
            mean=tab.mean(0)
            # Calibration checks: all three added positive components material,
            # penalties present but small vs posture on retained motions.
            self.assertTrue(np.all(mean[:3]>0.003))
            self.assertTrue(np.all(mean[3:]<0.))
            self.assertLess(-mean[3:].sum(),.1*mean[:3].sum())
            self.assertGreater(mean.sum(),.020)
            self.assertLess(mean.sum(),.030)

    def test_bad_admission_and_consumed_slot_never_touch_gpu(self):
        with TemporaryDirectory() as d:
            slot=Path(d)/"slot"
            with patch.object(e,"SLOT",slot),patch.object(e,"admission",side_effect=RuntimeError("BAD")),patch.object(e.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"BAD"):e.supervise(None,"bad")
                gpu.assert_not_called();self.assertFalse(slot.exists())
            slot.mkdir()
            with patch.object(e,"SLOT",slot),patch.object(e,"admission",return_value=({},b"",{},{})),patch.object(e.terrain,"STORAGE",slot.parent),patch.object(e.shutil,"disk_usage",return_value=SimpleNamespace(free=e.rt.FREE_RESERVE)),patch.object(e.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"EVAL_SLOT_CONSUMED"):e.supervise(None,"ok")
                gpu.assert_not_called()

    def test_worker_requires_claim(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            terrain.record(p/"plan.json",dict(matched_eval_authorized=True,training_authorized=False,runtime_authorized=True))
            terrain.record(p/"claim.json",dict(supervisor_pid=-1,token="x",plan_sha256=terrain.receipt(p/"plan.json")["sha256"]))
            with patch.object(e,"SLOT",p),patch.object(e,"admission") as admit:
                with self.assertRaisesRegex(RuntimeError,"EVAL_CLAIM"):e.worker(p,"x")
                admit.assert_not_called()
        e.rt.assert_host()


if __name__=="__main__":unittest.main()
