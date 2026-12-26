"""Host-only D0 mapping, retention, immutable prior and charged ledger tests."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from . import lm2_a_v42_d0 as d, lm2_a_v41 as v41
from .test_lm2_a_eval import trace, CAPS, ALIM

def fixture():
    default=np.r_[np.zeros(15),v41.DEFAULT].astype(np.float32)
    pose=np.r_[np.zeros(15),v41.IK].astype(np.float32)
    joints=[str(i) for i in range(29)]
    plan=dict(geometry=dict(base_default_pose=default.tolist(),pose_target=pose.tolist()),
              mechanics=dict(joints=joints,joints_declared=[dict(name=k,joint_range_rad=[-2.,2.]) for k in joints]),
              prior_v41=dict(checkpoints=[dict(label=d.r.LABEL,policy=dict(sha256="2"*64))]))
    ref,lo,hi=d.arm_bounds(plan)
    plan["arm_mapping"]=dict(reference=ref.tolist(),lower=lo.tolist(),upper=hi.tolist())
    return plan,(default,CAPS,CAPS,ALIM)

def witness(job,plan):
    n=len(job["conditions"])
    w={k:np.zeros((n,)+shape,np.uint32 if k=="rng" else np.float32) for k,shape in d.ev.RESET_SHAPES.items()}
    w["qpos"][:,7:]=plan["geometry"]["pose_target"] if job["reset_kind"]=="pose" else plan["geometry"]["base_default_pose"]
    w["actor"][:,9:12]=w["critic"][:,9:12]=job["command"]
    w["phase_dt"][:]=2*np.pi*d.a.DT*1.375
    w["phase"][:]=[0.,np.pi]
    return w

def sample(job,plan,constants,w,phase="d0",**kw):
    n=len(job["conditions"]); default=constants[0]
    t={k:val[:,:d.H].copy() for k,val in trace(job,**kw).items()}
    raw=np.broadcast_to(np.linspace(-.6,.6,29,dtype=np.float32),(n,d.H,29)).copy()
    ref,lo,hi=d.arm_bounds(plan)
    act=d.action_map(np,raw,w["qpos"][:,None,22:],default,ref,lo,hi,d.phase_modes(phase).index(job["mode"]),np.arange(d.H)[None,:,None],phase)
    t.update(raw_action=raw,action=act,last_act=act.copy(),
             last_last_act=np.concatenate((np.zeros((n,1,29),np.float32),act[:,:-1]),axis=1))
    t["target"]=t["ctrl"]=default+.5*act
    t["qpos"][...,7:]=t["target"]
    return t

class D0Tests(unittest.TestCase):
    def test_contract(self):
        jobs=d.schedule()
        self.assertEqual(len(jobs),8)
        self.assertEqual(sum(j["charged_controls"] for j in jobs),4096)
        for g in range(2):
            block=jobs[g*4:g*4+4]
            self.assertEqual(set(j["mode"] for j in block),set(d.MODES))
            self.assertTrue(all(j["conditions"]==block[0]["conditions"] for j in block))
        self.assertEqual(d.contract()["episodes"],64)
        self.assertFalse(d.contract()["training_authorized"])
        self.assertEqual(d.contract()["optimizer_updates"],0)
        self.assertFalse(d.contract()["autoreset"])

    def test_mapping_endpoints_bounds_identity_and_residual(self):
        p,c=fixture(); default=c[0]; ref,lo,hi=d.arm_bounds(p)
        raw=np.linspace(-1.,1.,29,dtype=np.float32)
        start=default[15:]
        for mode in range(4):
            for tick in (0,15,63):
                a=d.action_map(np,raw,start,default,ref,lo,hi,mode,tick)
                np.testing.assert_array_equal(a[:15],raw[:15])
                if mode<2:np.testing.assert_array_equal(a,raw)
                else:
                    q=default[15:]+.5*a[15:]
                    self.assertTrue(np.all(q>=lo-1e-6) and np.all(q<=hi+1e-6))
                    goal=np.clip(ref+(d.RESIDUAL_RAD*raw[15:] if mode==3 else 0),lo,hi)
                    alpha=min((tick+1)/d.RAMP,1)
                    np.testing.assert_allclose(q,(1-alpha)*start+alpha*goal,atol=1e-7)
        p["geometry"]["pose_target"][15]=99
        with self.assertRaises(RuntimeError):d.arm_bounds(p)

    def test_replay_mapping_history_and_fault(self):
        p,c=fixture()
        for job in d.schedule():
            w=witness(job,p);t=sample(job,p,c,w)
            rows=d.reduce_trace(t,job,*c,p,w)
            self.assertTrue(all(r["survived"] for r in rows))
            self.assertTrue(all(r["c1_settled_streak"]==32 for r in rows))
            t["last_last_act"][0,10,0]+=1
            with self.assertRaises(RuntimeError):d.reduce_trace(t,job,*c,p,w)
            t=sample(job,p,c,w)
            t["force"][0,2,0]=99;t["valid"][0,2]=0
            for x in t.values():x[0,3:]=0
            self.assertEqual(d.reduce_trace(t,job,*c,p,w)[0]["first_fault"],3)

    def test_no_free_reset_or_automatic_promotion(self):
        p,c=fixture(); rows=[]
        for j in d.schedule():
            w=witness(j,p);t=sample(j,p,c,w,error=.2 if j["mode"] not in d.ASSISTED else .03)
            rows+=d.reduce_trace(t,j,*c,p,w)
        rep=d.report_rows(rows)
        self.assertEqual(rep["disposition"],"ASSISTED_FEASIBILITY_REVIEW")
        self.assertEqual(rep["assisted_pass_modes"],list(d.ASSISTED))
        self.assertFalse(rep["continuation_authorized"])
        self.assertFalse(rep["scientific_acceptance"])
        self.assertFalse(rep["learned_skill_accepted"])
        for row in rows:
            if row["mode"] in d.ASSISTED:
                row["metrics"]["tracking_rmse"]=[1.,1.,1.]
        self.assertEqual(d.report_rows(rows)["disposition"],"HOLD_LOCOMOTION")
        for row in rows:
            if row["mode"] in d.ASSISTED:
                row["error_m"][32:]=[[.3,.3]]*32
        self.assertEqual(d.report_rows(rows)["disposition"],"HOLD_PHYSICAL_FEASIBILITY")
        self.assertEqual(d.report_rows(rows[:-1])["disposition"],"INCOMPLETE")

    def test_ledger_and_tamper(self):
        p,c=fixture()
        with TemporaryDirectory() as tmp, patch.object(d,"read_constants",return_value=c):
            slot=Path(tmp)
            resets={}
            for j in d.schedule():
                i,g=j["index"],j["group"]; w=witness(j,p)
                if g not in resets:
                    resets[g]=dict(group=g,full_sha256="1"*64,digests=d.prior.digest_reset(w),
                                   witness=d.save_npz(slot/f"reset_{g:02d}.npz",w))
                dispatch=d.terrain.record(d.dispatch_path(slot,j,"dispatch"),dict(job=j,reset=resets[g],policy_sha256=d.policy_pins(p)[j["mode"]]))
                t=sample(j,p,c,w)
                d.terrain.record(d.dispatch_path(slot,j,"result"),dict(dispatch=dispatch,trace=d.save_npz(slot/f"trace_{i:02d}.npz",t),rows=d.reduce_trace(t,j,*c,p,w)))
            ledger,rep=d.replay(slot,p)
            self.assertTrue(ledger["complete"])
            self.assertEqual(ledger["charged_controls"],4096)
            self.assertEqual(ledger["valid_controls"],4096)
            self.assertEqual(len(rep["rows"]),64)
            end=d.dispatch_path(slot,d.schedule()[-1],"result")
            old=end.read_bytes();end.unlink()
            ledger,_=d.replay(slot,p)
            self.assertFalse(ledger["complete"])
            self.assertEqual(ledger["charged_controls"],4096)
            end.write_bytes(old)
            (slot/"trace_00.npz").write_bytes(b"tamper")
            with self.assertRaises(RuntimeError):d.replay(slot,p)

    def test_consumed_slot_never_samples_gpu(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();slot=root/"claimed";slot.mkdir()
            with patch.object(d,"SLOT",slot),patch.object(d.terrain,"STORAGE",root), \
                 patch.object(d,"admission",return_value=({},b"",{},{})), \
                 patch.object(d.shutil,"disk_usage",return_value=type("Disk",(),{"free":d.rt.FREE_RESERVE})()), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"EVAL_SLOT_CONSUMED"):
                    d.supervise(root/"host.json","head")
                gpu.assert_not_called()
                self.assertEqual(list(slot.iterdir()),[])

    @unittest.skipUnless(os.getenv("LM42_PRIOR_EVAL"),"exact retained V4.1 eval fixture")
    def test_actual_evidence(self):
        proof,raw=d.retained(Path(os.environ["LM42_PRIOR_EVAL"]).resolve())
        self.assertEqual(proof["disposition"],"HOLD_C1")
        self.assertEqual(proof["ledger"]["completed_episodes"],48)
        d.arm_bounds(json.loads(raw))

class D1Tests(unittest.TestCase):
    def test_blend_identity_ramp_and_bounds(self):
        p,c=fixture(); default=c[0];ref,lo,hi=d.arm_bounds(p)
        raw=np.linspace(-1.,1.,29,dtype=np.float32)
        for mode,level in enumerate(d.BLEND_LEVELS):
            for tick in (0,15,63):
                act=d.action_map(np,raw,default[15:],default,ref,lo,hi,mode,tick,"d1")
                np.testing.assert_array_equal(act[:15],raw[:15])
                if mode==0:np.testing.assert_array_equal(act,raw)
                else:
                    beta=level*min((tick+1)/d.RAMP,1)
                    expected=raw[15:]+beta*((ref-default[15:])/.5-raw[15:])
                    np.testing.assert_allclose(act[15:],expected.clip(-1,1),atol=2e-7)
        self.assertEqual(sum(j["charged_controls"] for j in d.schedule("d1")),4096)
        self.assertEqual(set(d.policy_pins(p,"d1").values()),{d.a.R38_POLICY_SHA256})
        self.assertEqual(d.candidates(p,"d1"),[])
        self.assertNotEqual(d.phase_slot("d1"),d.phase_slot("d0"))
        self.assertFalse(d.contract("d1")["training_authorized"])

    def test_d1_ledger_and_independent_envelope(self):
        p,c=fixture(); allrows=[]
        with TemporaryDirectory() as tmp, patch.object(d,"read_constants",return_value=c):
            slot=Path(tmp);resets={}
            for job in d.schedule("d1"):
                i,g=job["index"],job["group"]; w=witness(job,p)
                if g not in resets:
                    resets[g]=dict(group=g,full_sha256="1"*64,digests=d.prior.digest_reset(w),
                                   witness=d.save_npz(slot/f"reset_{g:02d}.npz",w))
                dispatch=d.terrain.record(d.dispatch_path(slot,job,"dispatch"),dict(job=job,reset=resets[g],policy_sha256=d.policy_pins(p,"d1")[job["mode"]]))
                # Partial position gains, not C1 hold; one mode has large tracking loss.
                t=sample(job,p,c,w,phase="d1",error=.2 if job["mode"]=="R38" else .17)
                if job["mode"]=="IK_BLEND_050":t["tracking2"][:]=1.
                rows=d.reduce_trace(t,job,*c,p,w,"d1");allrows+=rows
                d.terrain.record(d.dispatch_path(slot,job,"result"),dict(dispatch=dispatch,trace=d.save_npz(slot/f"trace_{i:02d}.npz",t),rows=rows))
            ledger,rep=d.replay(slot,p,"d1")
            self.assertTrue(ledger["complete"])
            self.assertEqual(ledger["charged_controls"],4096)
            self.assertEqual(rep["disposition"],"PARTIAL_ASSISTANCE_REVIEW")
            self.assertEqual(rep["envelope_review_modes"],["IK_BLEND_0125","IK_BLEND_025"])
            self.assertFalse(rep["scientific_acceptance"])
            self.assertFalse(rep["continuation_authorized"])
            self.assertEqual(rep["assisted_pass_modes"],[])
            self.assertEqual(d.report_rows(allrows[:-1],"d1")["disposition"],"INCOMPLETE")
            t["last_act"][0,10,15]+=1
            with self.assertRaises(RuntimeError):d.reduce_trace(t,job,*c,p,w,"d1")

    @unittest.skipUnless(os.getenv("LM42_D0_EVAL"),"exact D0 archive for plan reconstruction")
    def test_d1_admission_proof_and_no_training(self):
        slot=Path(os.environ["LM42_D0_EVAL"]).resolve()
        oldplan=json.loads((slot/"plan.json").read_bytes())
        proof,raw=d.retained_d0(slot)
        current=dict(head="a"*40,tree="b"*40)
        with patch.object(d,"source_check",return_value=current),patch.object(d,"retained_d0",return_value=(proof,raw)), \
             patch.object(d,"_d0_admission",return_value=(oldplan,b"host",{},{})):
            plan,_,_,_=d.admission(Path("host.json"),current["head"],"d1")
            self.assertEqual(plan["source"],current)
            self.assertEqual(plan["prior_d0"],proof)
            self.assertEqual(plan["evaluation"],d.contract("d1"))
            self.assertFalse(plan["training_authorized"])
            self.assertEqual(plan["training_transitions"],0)
            self.assertEqual(set(d.policy_pins(plan,"d1").values()),{d.a.R38_POLICY_SHA256})
        tampered=dict(oldplan,pushes_disabled=False)
        with patch.object(d,"source_check",return_value=current),patch.object(d,"retained_d0",return_value=(proof,raw)), \
             patch.object(d,"_d0_admission",return_value=(tampered,b"host",{},{})):
            with self.assertRaisesRegex(RuntimeError,"D1_HISTORICAL_PLAN"):
                d.admission(Path("host.json"),current["head"],"d1")

    def test_d1_consumed_slot_before_gpu(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();slot=root/"claimed-d1";slot.mkdir()
            with patch.object(d,"D1_SLOT",slot),patch.object(d.terrain,"STORAGE",root), \
                 patch.object(d,"admission",return_value=({},b"",{},{})), \
                 patch.object(d.shutil,"disk_usage",return_value=type("Disk",(),{"free":d.rt.FREE_RESERVE})()), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"EVAL_SLOT_CONSUMED"):
                    d.supervise(root/"host.json","head","d1")
                gpu.assert_not_called()

    def test_portable_fk_and_non_fk_tamper(self):
        from copy import deepcopy
        p,c=fixture();job=d.schedule()[0];w=witness(job,p);rows=d.reduce_trace(sample(job,p,c,w),job,*c,p,w)
        changed=deepcopy(rows)
        changed[0]["kinematic_counterfactual"]["actual"]["tilt_p95_deg"][0]+=1e-13
        self.assertTrue(d._portable_rows(rows,changed))
        changed[0]["c1_settled_controls"]+=1
        self.assertFalse(d._portable_rows(rows,changed))
        changed=deepcopy(rows)
        changed[0]["kinematic_counterfactual"]["actual"]["position_rmse_m"][0]+=.001
        self.assertFalse(d._portable_rows(rows,changed))

    @unittest.skipUnless(os.getenv("LM42_D0_EVAL"),"exact consumed D0 archive")
    def test_actual_d0_evidence_portability(self):
        proof,raw=d.retained_d0(Path(os.environ["LM42_D0_EVAL"]).resolve())
        self.assertEqual(proof["disposition"],"HOLD_PHYSICAL_FEASIBILITY")
        self.assertEqual(proof["ledger"]["valid_controls"],3977)
        self.assertEqual(proof["ledger"]["charged_controls"],4096)

if __name__=="__main__":unittest.main()
