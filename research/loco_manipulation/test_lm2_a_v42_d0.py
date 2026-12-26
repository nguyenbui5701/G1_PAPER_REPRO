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

def sample(job,plan,constants,w,**kw):
    n=len(job["conditions"]); default=constants[0]
    t={k:val[:,:d.H].copy() for k,val in trace(job,**kw).items()}
    raw=np.broadcast_to(np.linspace(-.6,.6,29,dtype=np.float32),(n,d.H,29)).copy()
    ref,lo,hi=d.arm_bounds(plan)
    act=d.action_map(np,raw,w["qpos"][:,None,22:],default,ref,lo,hi,d.MODES.index(job["mode"]),np.arange(d.H)[None,:,None])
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

if __name__=="__main__":unittest.main()
