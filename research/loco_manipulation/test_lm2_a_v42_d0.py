"""Host-only D0 mapping, retention, immutable prior and charged ledger tests."""
import json
import math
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


class CoordinatedTests(unittest.TestCase):
    def test_identity_caps_and_no_added_limit_excess(self):
        p,c=fixture()
        # Authentic-like tight ankle ranges; a legacy target can exceed them.
        for i in (5,11):p["mechanics"]["joints_declared"][i]["joint_range_rad"]=[-.2618,.2618]
        lo,hi=d.coordinated_bounds(p)
        rng=np.random.default_rng(42)
        b=rng.uniform(-1,1,(128,29)).astype(np.float32)
        np.testing.assert_array_equal(d.coordinated_action(np,b,np.zeros_like(b),lo,hi),b)
        raw=rng.uniform(-1,1,b.shape).astype(np.float32)
        action=d.coordinated_action(np,b,raw,lo,hi)
        cap=np.asarray(d.COORD_CAP_RAD)
        self.assertTrue(np.all(np.abs(action-b)*.5<=cap+1e-7))
        def excess(x):return np.maximum(np.maximum(lo-x,x-hi),0.)
        self.assertTrue(np.all(excess(action)<=excess(b)+1e-7))
        self.assertTrue(np.all(np.abs(action)<=1.))
        # Interior perturbations act in each of all 29 dimensions; no arm-only mask.
        for i in range(29):
            z=np.zeros(29,np.float32);z[i]=.001
            diff=d.coordinated_action(np,np.zeros(29,np.float32),z,lo,hi)
            self.assertAlmostEqual(float(diff[i]),float(2*cap[i]*.001),places=7)
            self.assertEqual(np.count_nonzero(diff),1)
        b=np.zeros(29,np.float32);b[5]=.9
        z=np.zeros_like(b);z[5]=1
        np.testing.assert_array_equal(d.coordinated_action(np,b,z,lo,hi),b)
        z[5]=-1
        self.assertLess(d.coordinated_action(np,b,z,lo,hi)[5],b[5])

    def test_latent_logprob_ratio(self):
        rng=np.random.default_rng(2);mean=np.zeros((8,29));log_std=np.full(mean.shape,np.log(.15))
        z=rng.normal(0,.15,mean.shape)
        old=d.residual_log_prob(np,z,mean,log_std)
        np.testing.assert_array_equal(np.exp(d.residual_log_prob(np,z,mean,log_std)-old),np.ones(8))
        expected=-np.sum(.5*(z/.15)**2+np.log(.15)+.5*np.log(2*np.pi),axis=-1)
        np.testing.assert_allclose(old,expected,atol=1e-12)
        # Shift mean toward sample => higher likelihood, even if effective command
        # clips to the same target for multiple distinct residual samples.
        self.assertTrue(np.all(d.residual_log_prob(np,z,z*.1,log_std)>old))
        plan=d.coordinated_contract();p=plan["prospective_pilot"]
        self.assertEqual(p["total_controls_cap"],p["training_transitions"]+p["validation_controls_cap"]+p["matched_controls_cap"])
        self.assertFalse(p["authorized"])
        self.assertTrue(set(p["validation_seeds"]).isdisjoint(p["matched_seeds"]))

    def test_reward_gate_rate_terminal_and_cap(self):
        n=5; shape=(n,29)
        b=np.zeros(shape,np.float32);action=b.copy();prev=b.copy()
        action[0,3]=.3;action[1,3]=.3
        error=np.zeros((n,2),np.float32);error[1,1]=.3
        tilt=np.zeros_like(error)
        track=np.zeros((n,3),np.float32);track[2]=.2
        force=np.zeros(shape,np.float32);caps=np.ones(29,np.float32)
        lo=-caps;hi=caps;streak=np.full(n,30);clock=np.array([0,1,1,1,1])
        valid=np.array([True,True,True,True,False]);terminal=np.array([False,False,False,True,False])
        parts,s=d.coordinated_reward(np,error,tilt,track,b,action,prev,force,caps,lo,hi,streak,clock,valid,terminal)
        np.testing.assert_array_equal(s,[1,0,31,0,0])
        self.assertEqual(parts["target_rate"][0],0.)
        self.assertEqual(parts["hold"][0],0.) # no bonus for transient seeded departure
        self.assertLess(parts["target_rate"][1],0.)
        self.assertLess(parts["bilateral"][1],parts["bilateral"][0])
        self.assertLess(parts["bilateral"][2],parts["bilateral"][0])
        self.assertTrue(np.all(parts["bilateral"][3:]==0))
        self.assertTrue(np.all(parts["hold"][3:]==0))
        self.assertTrue(all(x[-1]==0 for x in parts.values()))
        positive=sum(x for k,x in parts.items() if d.COORD_WEIGHTS[k]>0)
        self.assertTrue(np.all(positive<=.060001))
        self.assertTrue(np.all(parts["target_excess"]==0.))
        action[1,3]=.8;hi[3]=.4
        parts2,_=d.coordinated_reward(np,error,tilt,track,b,action,prev,force,caps,lo,hi,streak,clock,valid,terminal)
        self.assertLess(parts2["target_excess"][1],0.)
        self.assertEqual(parts2["target_excess"][0],0.)

    def test_portable_d1_descriptor_not_gate(self):
        from copy import deepcopy
        p,c=fixture();job=d.schedule("d1")[0];w=witness(job,p)
        rows=d.reduce_trace(sample(job,p,c,w,"d1"),job,*c,p,w,"d1")
        changed=deepcopy(rows)
        changed[0]["pelvis_tilt_p95_deg"]+=1e-13
        self.assertTrue(d._portable_rows(rows,changed,"d1"))
        self.assertFalse(d._portable_rows(rows,changed,"d0"))
        changed[0]["c1_settled_controls"]+=1
        self.assertFalse(d._portable_rows(rows,changed,"d1"))
        changed=deepcopy(rows);changed[0]["pelvis_tilt_p95_deg"]+=.001
        self.assertFalse(d._portable_rows(rows,changed,"d1"))

    def test_host_only_cli_no_native(self):
        self.assertFalse(d.coordinated_contract()["runtime_authorized"])
        self.assertEqual(d.coordinated_contract()["optimizer_updates_authorized"],0)
        with patch.object(d.rt,"assert_host"),patch.object(d,"supervise") as sup,patch.object(d,"worker") as worker:
            for cmd in (["--run-eval","--phase","coord"],["--worker","/tmp/unused","--phase","coord"]):
                with self.assertRaisesRegex(RuntimeError,"COORD_HOST_ONLY_NO_NATIVE"):d.main(cmd)
            sup.assert_not_called();worker.assert_not_called()

    @unittest.skipUnless(os.getenv("LM42_D1_EVAL"),"exact consumed D1 archive")
    def test_d1_actual_replay_and_coord_admission(self):
        slot=Path(os.environ["LM42_D1_EVAL"]).resolve();proof,raw=d.retained_d1(slot)
        p=json.loads(raw)
        self.assertEqual(proof["disposition"],"HOLD_ASSISTANCE_ENVELOPE")
        self.assertEqual(proof["ledger"]["valid_controls"],4096)
        current=dict(head="a"*40,tree="b"*40)
        with patch.object(d,"source_check",return_value=current),patch.object(d,"D1_SLOT",slot),              patch.object(d,"_d1_admission",return_value=(p,b"host",{},{})):
            plan,_,_,_=d.admission(Path("host.json"),current["head"],"coord")
        self.assertEqual(plan["prior_d1"],proof)
        self.assertNotIn("evaluation",plan)
        self.assertFalse(plan["runtime_authorized"]);self.assertFalse(plan["matched_eval_authorized"])
        self.assertFalse(plan["training_authorized"]);self.assertEqual(plan["optimizer_updates"],0)
        audit=plan["offline_review"];self.assertTrue(audit["scoring_only"])
        self.assertFalse(audit["learning_evidence"])
        self.assertEqual(sum(x["controls"] for rs in audit["by_mode"].values() for x in rs),4096)
        self.assertEqual(sum(x["target_excess_controls"] for rs in audit["by_mode"].values() for x in rs),525)
        self.assertTrue(all(x["max_actual_joint_excess_rad"]==0 and x["proposed_positive_cap_verified"]
                            for rs in audit["by_mode"].values() for x in rs))
        b=np.array(p["geometry"]["base_default_pose"]);lo,hi=d.coordinated_bounds(p)
        self.assertAlmostEqual(float(hi[5]),.5236,places=5)
        self.assertLess(float(hi[14]),1.)
        raw_changed=dict(p,pushes_disabled=False)
        with patch.object(d,"source_check",return_value=current),patch.object(d,"D1_SLOT",slot),              patch.object(d,"_d1_admission",return_value=(raw_changed,b"host",{},{})):
            with self.assertRaisesRegex(RuntimeError,"COORD_HISTORICAL_PLAN"):
                d.admission(Path("host.json"),current["head"],"coord")

class CoordPPOTests(unittest.TestCase):
    def test_exact_schedule_and_split(self):
        rows=d.coord_schedule();c=d.coord_run_contract()
        self.assertEqual(sum(r["physical_controls"] for r in rows),1322240)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),96)
        self.assertEqual(sum(r["physical_controls"] for r in rows if r["kind"]=="collect"),1048576)
        self.assertEqual([r["kind"] for r in rows[:3]],["lifecycle","preflight","collect"])
        self.assertEqual(len([r for r in rows if r["kind"]=="validation"]),4)
        self.assertEqual(rows[-1]["kind"],"matched")
        self.assertEqual(c["native_controls_authorized"],1322240)
        self.assertEqual(c["optimizer_updates_authorized"],96)
        self.assertFalse(c["continuation_authorized"])
        self.assertEqual(c["training_conditional_on"],"verified_native_preflight")
        self.assertFalse(d.coordinated_contract()["training_authorized"])
        self.assertTrue(set(d.COORD_VAL_SEEDS).isdisjoint(d.COORD_TEST_SEEDS))

    def test_decision_and_no_retry(self):
        m=dict(loss=.2,policy_loss=.1,value_loss=.1,diagnostic_approx_kl=0.,
               diagnostic_clip_fraction=0.,log_std_min=-2.,log_std_max=-1.)
        lr=d.cp_kl.INITIAL_LR
        self.assertEqual(d.coord_decision(m,1.,True,lr),("UPDATE",lr))
        self.assertEqual(d.coord_decision(dict(m,diagnostic_approx_kl=.015),1.,True,lr),("UPDATE",lr/2))
        self.assertEqual(d.coord_decision(dict(m,diagnostic_approx_kl=.02),1.,True,lr),("SOFT_STOP",lr/2))
        self.assertEqual(d.coord_decision(dict(m,diagnostic_approx_kl=.031),1.,True,lr),("HARD_KL",lr))
        self.assertEqual(d.coord_decision(m,1.,False,lr),("HARD_INVALID",lr))
        with TemporaryDirectory() as tmp:
            slot=Path(tmp);ledger=d.CoordLedger(slot)
            with self.assertRaises(RuntimeError):ledger.begin("collect",1)
            for kind in ("lifecycle","preflight"):
                i=ledger.begin(kind,0);ledger.end(i,True,{})
            i=ledger.begin("collect",1);ledger.end(i,True,{})
            with patch.object(d,"coord_collection_replay",return_value=True):
                with self.assertRaises(FileNotFoundError):d.coord_ledger_replay(slot)
                d.terrain.record(slot/"typed_restore.json",{"verified":True})
                d.terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                    receipts=[d.terrain.receipt(d.train.evpath(slot,i,"result")) for i in range(2)],
                    typed_restore=d.terrain.receipt(slot/"typed_restore.json")))
                ledger.soft_stop(dict(m,diagnostic_approx_kl=.02),1.,True,lr)
                summary,_=d.coord_ledger_replay(slot)
                self.assertEqual(summary["skipped_optimizer_slots"],24)
                self.assertEqual(summary["optimizer_updates"],0)
                self.assertEqual(ledger.rows[ledger.index]["kind"],"validation")
                self.assertFalse(summary["complete"])
                with self.assertRaises(RuntimeError):ledger.begin("sgd",1,0,0)

    def test_scalar_and_sample_replay(self):
        n,t=4,64
        m={k:np.zeros((n,t),np.float32) for k in d.COORD_SCALARS}
        for k in d.pre.GATES+("terrain_valid","discount","valid_boundary"):m[k].fill(1)
        m["truncation"][:,-1]=1;m["discount"][:,-1]=0
        m["clock"][:]=np.arange(t);m["previous_streak"][:]=np.arange(t)
        m["streak"][:]=np.arange(1,t+1)
        sh=(n,t,29);base=np.zeros(sh,np.float32);ls=np.full(sh,np.log(.15),np.float32)
        sample=dict(base=base,effective=base,previous=base,force=base,mu=base,log_std=ls,z=base)
        lo=-np.ones(29,np.float32);hi=-lo
        er=np.zeros((n,t,2),np.float32);tr=np.zeros((n,t,3),np.float32)
        parts,_=d.coordinated_reward(np,er,er,tr,base,base,base,base,hi,lo,hi,
                        m["previous_streak"],m["clock"],m["lm2_valid"]==1,m["lm2_terminal"]==1)
        for k,x in parts.items():m["part_"+k]=x.astype(np.float32)
        m["reward"]=sum(parts.values()).astype(np.float32)
        m["log_prob"]=d.residual_log_prob(np,base,base,ls)
        ok,summary,stats=d.coord_reduce(m,n,t)
        self.assertTrue(ok);self.assertEqual(summary["truncations"],4)
        self.assertEqual(stats["max_streak"],64)
        self.assertTrue(d.coord_sample_ok(sample,m,lo,hi,hi))
        changed=dict(m,reward=m["reward"]+.01)
        self.assertFalse(d.coord_reduce(changed,n,t)[0])
        changed=dict(m,map_excess_increase=np.full((n,t),.01,np.float32))
        self.assertFalse(d.coord_reduce(changed,n,t)[0])
        sample=dict(sample,z=np.ones(sh,np.float32))
        self.assertFalse(d.coord_sample_ok(sample,m,lo,hi,hi))

    def test_validation_and_dedup(self):
        best=dict(label="COORD_1",policy=dict(sha256="1"*64))
        final=dict(label="COORD_4",policy=dict(sha256="2"*64))
        row=d.coord_schedule()[-1]
        roles=d.coord_selected_roles(best,final)
        self.assertEqual(roles["roles"],{"BEST":"COORD_1","FINAL":"COORD_4"})
        jobs=d.coord_eval_jobs(row,["R38","COORD_1","COORD_4"])
        self.assertEqual(sum(j["charged_controls"] for j in jobs),3072)
        self.assertEqual({c["seed"] for j in jobs for c in j["conditions"]},set(d.COORD_TEST_SEEDS))
        final["policy"]["sha256"]="1"*64
        self.assertEqual(d.coord_selected_roles(best,final)["roles"],{"BEST":"COORD_1","FINAL":"COORD_1"})
        self.assertEqual(sum(j["charged_controls"] for j in d.coord_eval_jobs(row,["R38","COORD_1"])),2048)

    def test_matched_trace_replay_and_shared_reset_pin(self):
        plan,c=fixture()
        row=next(x for x in d.coord_schedule() if x["kind"]=="validation")
        modes=["R38","CANDIDATE"];idx=row["index"]
        with TemporaryDirectory() as tmp:
            slot=Path(tmp);d.terrain.record(slot/"plan.json",plan)
            resets=[];traces=[];rows=[]
            for job in d.coord_eval_jobs(row,modes):
                g=job["group"]
                if len(resets)==g:
                    w=witness(job,plan)
                    name=f"coord_eval_{idx:04d}_reset_{g}.npz"
                    resets.append(dict(name=name,**d.save_npz(slot/name,w),full_sha256=str(g)*64,
                                       digests=d.prior.digest_reset(w)))
                t={k:x[:,:64].copy() for k,x in trace(job,error=.25 if job["mode"]=="R38" else .04).items()}
                t["ctrl"][:]=t["target"][:]=c[0]
                t["qpos"][...,7:]=c[0]
                name=f"coord_eval_{idx:04d}_trace_{job['index']:02d}.npz"
                traces.append(dict(name=name,**d.save_npz(slot/name,t),reset_full_sha256=resets[g]["full_sha256"]))
                rows.extend(d.previous_eval.reduce_trace(t,job,*c))
            review=d.coord_review(rows,modes)
            report=dict(modes=modes,policy_pins=dict(R38=d.a.R38_POLICY_SHA256,CANDIDATE="a"*64),
                        traces=traces,resets=resets,review=review,actual_dispatched_controls=2048)
            with patch.object(d,"read_constants",return_value=c):
                self.assertTrue(d.coord_eval_replay(slot,row,report))
                self.assertTrue(review["c1"]["CANDIDATE"]["review_ready"])
                self.assertFalse(review["c1"]["R38"]["review_ready"])
                traces[0]["reset_full_sha256"]="a"*64
                with self.assertRaisesRegex(RuntimeError,"COORD_EVAL_RESET_PIN"):
                    d.coord_eval_replay(slot,row,report)

    def test_consumed_coord_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"COORD_SLOT",slot),patch.object(d.terrain,"STORAGE",slot),                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"coord_admission",return_value=({},b"",{},{})),                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.coord_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM42_D1_EVAL"),"exact consumed D1 archive")
    def test_held_plan_recreated_before_new_authority(self):
        slot=Path(os.environ["LM42_D1_EVAL"]).resolve();_,raw=d.retained_d1(slot)
        old=json.loads(raw);current=dict(head="c"*40,tree="d"*40)
        with patch.object(d,"D1_SLOT",slot),patch.object(d,"_d1_admission",return_value=(old,b"host",{},{})),             patch.object(d.rt,"assert_host"),patch.object(d,"source_check",return_value=current):
            held,_,_,_=d.admission(Path("x"),"h","coord")
            held["source"]=dict(head=d.COORD_HEAD,tree=d.COORD_TREE)
            # Actual D1 archive exactly reproduces the Owner's returned SHA.
            digest=d.terrain.sha(d.terrain.canonical(held))
            self.assertEqual(digest,d.COORD_PLAN_SHA)
            plan,_,_,_=d.coord_admission(Path("x"),"h")
            self.assertEqual(plan["held_plan_sha256"],digest)
            self.assertTrue(plan["training_authorized"])
            self.assertFalse(plan["contract"]["training_authorized"])
            self.assertEqual(plan["source"],current)
            with patch.object(d,"COORD_PLAN_SHA","0"*64):
                with self.assertRaisesRegex(RuntimeError,"COORD_HELD_PLAN_PIN"):
                    d.coord_admission(Path("x"),"h")


class CoordV43Tests(unittest.TestCase):
    def test_v43_schedule_contract_and_caps(self):
        rows=d.v43_schedule();c=d.v43_run_contract()
        self.assertEqual(len(rows),2+12*(1+32+1)+1)
        self.assertEqual(sum(r["physical_controls"] for r in rows),3435776)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),384)
        self.assertEqual(sum(r["physical_controls"] for r in rows if r["kind"]=="collect"),3145728)
        self.assertEqual(len([r for r in rows if r["kind"]=="validation"]),12)
        self.assertEqual(rows[-1]["kind"],"matched")
        self.assertEqual(rows[-1]["rollout"],12)
        self.assertEqual(c["native_controls_authorized"],3435776)
        self.assertEqual(c["optimizer_updates_authorized"],384)
        self.assertEqual(c["architecture"]["actor"],[103,256,128,29])
        self.assertEqual(c["architecture"]["critic"],[216,256,128,1])
        self.assertEqual(c["residual_caps_rad"],[0.06]*12+[0.08]*3+[0.625]*14)
        self.assertTrue(c["parent"]["prior_coord_not_resumed"])
        self.assertNotEqual(d.V43_SLOT,d.COORD_SLOT)

    def test_v43_action_reachability_identity_and_no_added_excess(self):
        p,c=fixture()
        for i in (5,11):p["mechanics"]["joints_declared"][i]["joint_range_rad"]=[-.2618,.2618]
        lo,hi=d.coordinated_bounds(p)
        default=np.asarray(p["geometry"]["base_default_pose"],np.float32)
        ref=np.asarray(p["geometry"]["pose_target"],np.float32)
        ref_act=(ref-default)/.5
        rng=np.random.default_rng(7)
        b=rng.uniform(-.7,.7,(128,29)).astype(np.float32)
        np.testing.assert_array_equal(d.v43_action(np,b,np.zeros_like(b),lo,hi),b)
        raw=rng.uniform(-1,1,b.shape).astype(np.float32)
        act=d.v43_action(np,b,raw,lo,hi)
        cap=np.asarray(d.V43_CAP_RAD)
        self.assertTrue(np.all(np.abs(act-b)*.5<=cap+1e-6))
        def excess(x):return np.maximum(np.maximum(lo-x,x-hi),0.)
        self.assertTrue(np.all(excess(act)<=excess(b)+1e-7))
        # Verify 0.625 rad arm cap reaches IK target across worst-case R38 arm offsets (~0.62 rad).
        b_arm=np.clip(ref_act-np.r_[np.zeros(15,np.float32),np.full(14,.62/.5,np.float32)],-1.,1.)
        req=(ref_act-b_arm)/(cap/.5)
        reached=d.v43_action(np,b_arm,np.clip(req,-1.,1.),lo,hi)
        np.testing.assert_allclose(reached[15:],ref_act[15:],atol=1e-6)

    def test_v43_reward_zero_deadzone_decoupled_penalties_and_cap(self):
        n=5;sh=(n,29)
        b=np.zeros(sh,np.float32);act=b.copy();prev=b.copy()
        # Lane 0: clock 0 in gate, large arm residual (should have tiny arm penalty & immediate hold > 0!)
        act[0,15:]=.8
        # Lane 1: clock 1 out of gate, large lower residual (much larger lower penalty than arm penalty)
        act[1,:15]=.2
        err=np.zeros((n,2),np.float32);err[1,1]=.25
        tilt=np.zeros_like(err)
        tr=np.zeros((n,3),np.float32);tr[2]=.2
        ori=np.ones(n,np.float32);posture=np.ones((n,2),np.float32)
        rel=np.zeros(n,np.float32);hdiff=np.zeros(n,np.float32)
        tvz=np.zeros(n,np.float32);twxy=np.zeros(n,np.float32);fdvz=np.zeros((n,2),np.float32)
        force=np.zeros(sh,np.float32);caps=np.ones(29,np.float32);lo=-caps;hi=caps
        streak=np.array([0,5,10,10,10]);clock=np.array([0,1,1,1,1])
        valid=np.array([True,True,True,True,False]);term=np.array([False,False,False,True,False])
        parts,s=d.v43_reward(np,err,tilt,tr,ori,posture,rel,hdiff,tvz,twxy,fdvz,
                             b,act,prev,force,caps,lo,hi,streak,clock,valid,term)
        np.testing.assert_array_equal(s,[1,0,11,0,0])
        self.assertGreater(parts["hold"][0],0.) # immediate hold reward at streak=1 (no 4-step deadzone!)
        self.assertEqual(parts["target_rate"][0],0.)
        self.assertLess(parts["target_rate"][1],0.)
        # Lower residual weight (-0.25) is 25x stricter per-MSE than arm residual (-0.01)
        self.assertAlmostEqual(float(parts["arm_residual"][0]),float(d.a.DT*(-.01)*(.4**2)),places=7)
        self.assertAlmostEqual(float(parts["lower_residual"][1]),float(d.a.DT*(-.25)*(.1**2)),places=7)
        self.assertGreater(parts["pose_align"][0],0.)
        self.assertGreater(parts["stability"][0],0.)
        for k,w in d.V43_WEIGHTS.items():
            if w>0:self.assertTrue(np.all(parts[k][3:]==0.))
            self.assertEqual(parts[k][4],0.)
        pos=sum(x for k,x in parts.items() if d.V43_WEIGHTS[k]>0)
        self.assertTrue(np.all(pos<=.060001))

    def test_v43_lr_controller_entropy_and_full_12_rollout_replay(self):
        ent=29.*(math.log(.20)+.5*math.log(2.*math.pi*math.e))
        el=-d.V43_ENTROPY_COST*ent
        m=dict(loss=.2+el,policy_loss=.1,value_loss=.1,entropy=ent,entropy_loss=el,
               diagnostic_approx_kl=.002,diagnostic_clip_fraction=.05,
               log_std_min=math.log(.20),log_std_max=math.log(.20))
        lr=d.V43_INITIAL_LR
        self.assertEqual(d.v43_decision(m,1.,True,lr),("UPDATE",lr))
        # Upward adaptation past 3e-4 up to V43_MAX_LR = 5e-4
        nxt,mean=d.v43_after_update(lr,[.002]*8,True)
        self.assertAlmostEqual(nxt,3.75e-4)
        self.assertAlmostEqual(mean,.002)
        nxt2,_=d.v43_after_update(4.5e-4,[.001]*8,True)
        self.assertAlmostEqual(nxt2,d.V43_MAX_LR)
        # Halving, floor, soft stop, hard stop, and invalid entropy accounting
        self.assertEqual(d.v43_decision(dict(m,diagnostic_approx_kl=.015),1.,True,lr),("UPDATE",lr*.5))
        self.assertEqual(d.v43_decision(dict(m,diagnostic_approx_kl=.02),1.,True,1.5e-5),("SOFT_STOP",d.V43_MIN_LR))
        self.assertEqual(d.v43_decision(dict(m,diagnostic_approx_kl=.031),1.,True,lr),("HARD_KL",lr))
        self.assertEqual(d.v43_decision(dict(m,entropy_loss=0.),1.,True,lr),("HARD_INVALID",lr))
        # Full 12-rollout (411-event, 384-attempt, 3,435,776-control) complete ledger replay
        with TemporaryDirectory() as tmp, patch.object(d,"v43_collection_replay",return_value=True):
            slot=Path(tmp);ledger=d.V43Ledger(slot)
            cur_lr=d.V43_INITIAL_LR;adam=0;vals=[]
            for row in d.v43_schedule():
                if row["index"]==2:
                    d.terrain.record(slot/"typed_restore.json",{"verified":True})
                    d.terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                        receipts=[d.terrain.receipt(d.train.evpath(slot,i,"result")) for i in range(2)],
                        typed_restore=d.terrain.receipt(slot/"typed_restore.json")))
                if row["kind"]=="sgd":
                    if row["rollout"]==2 and row["pass_id"]==1 and row["minibatch"]==0:
                        cur_lr=ledger.soft_stop(dict(m,diagnostic_approx_kl=.022),1.,True,cur_lr)
                        vals=[];continue
                    if row["rollout"]==2 and row["pass_id"]>=1:
                        continue
                    _,used=d.v43_decision(m,1.,True,cur_lr)
                    vals.append(m["diagnostic_approx_kl"])
                    last=row["minibatch"]==7
                    nxt_lr,pmean=d.v43_after_update(used,vals,last)
                    if last:vals=[]
                    idx=ledger.begin("sgd",row["rollout"],row["pass_id"],row["minibatch"])
                    adam+=1
                    ledger.end(idx,True,dict(adam=adam,grad_norm=1.,loss=m,gradient_finite=True,
                        learning_rate_before=cur_lr,learning_rate=used,next_learning_rate=nxt_lr,pass_mean_kl=pmean))
                    cur_lr=nxt_lr
                else:
                    vals=[]
                    idx=ledger.begin(row["kind"],row["rollout"])
                    ledger.end(idx,True,{})
            summary,detail=d.v43_ledger_replay(slot)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["charged_controls"],3435776)
            self.assertEqual(summary["training_transitions"],3145728)
            self.assertEqual(summary["soft_stops"],1)
            self.assertEqual(summary["skipped_optimizer_slots"],24)
            self.assertEqual(summary["optimizer_updates"],384-24)
            self.assertEqual(len(detail["collections"]),27)

    def test_v43_scalar_and_sample_replay(self):
        n,t=4,64
        m={k:np.zeros((n,t),np.float32) for k in d.V43_SCALARS}
        for k in d.pre.GATES+("terrain_valid","discount","valid_boundary","orientation","posture_l","posture_r"):
            m[k].fill(1)
        m["truncation"][:,-1]=1;m["discount"][:,-1]=0
        m["clock"][:]=np.arange(t);m["previous_streak"][:]=np.arange(t)
        m["streak"][:]=np.arange(1,t+1)
        sh=(n,t,29);base=np.zeros(sh,np.float32);ls=np.full(sh,np.log(d.V43_STD_INIT),np.float32)
        sample=dict(base=base,effective=base,previous=base,force=base,mu=base,log_std=ls,z=base)
        lo=-np.ones(29,np.float32);hi=-lo
        er=np.zeros((n,t,2),np.float32);tr=np.zeros((n,t,3),np.float32)
        parts,_=d.v43_reward(np,er,er,tr,m["orientation"],np.stack([m["posture_l"],m["posture_r"]],-1),
                             m["rel_error"],m["height_diff"],m["torso_vz"],m["torso_wxy2"],
                             np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1),
                             base,base,base,base,hi,lo,hi,
                             m["previous_streak"],m["clock"],m["lm2_valid"]==1,m["lm2_terminal"]==1)
        for k,x in parts.items():m["part_"+k]=x.astype(np.float32)
        m["reward"]=sum(parts.values()).astype(np.float32)
        m["log_prob"]=d.residual_log_prob(np,base,base,ls)
        ok,summary,stats=d.v43_reduce(m,n,t)
        self.assertTrue(ok);self.assertEqual(summary["truncations"],4)
        self.assertEqual(stats["max_streak"],64)
        self.assertTrue(d.v43_sample_ok(sample,m,lo,hi,hi))
        self.assertFalse(d.v43_reduce(dict(m,reward=m["reward"]+.01),n,t)[0])
        self.assertFalse(d.v43_sample_ok(dict(sample,log_std=np.full(sh,np.log(.45),np.float32)),m,lo,hi,hi))

    def test_consumed_v43_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"V43_SLOT",slot),patch.object(d.terrain,"STORAGE",slot), \
                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"v43_admission",return_value=({},b"",{},{})), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.v43_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM42_COORD_TRAIN_EVAL"),"exact consumed V4.2-COORD 320-file archive")
    def test_actual_v42_coord_evidence_and_v43_admission(self):
        slot=Path(os.environ["LM42_COORD_TRAIN_EVAL"]).resolve()
        proof,oldraw=d.retained_coord(slot)
        self.assertEqual(proof["manifest_sha256"],d.COORD_RUN_MANIFEST)
        self.assertEqual(proof["plan_sha256"],d.COORD_RUN_PLAN_SHA)
        self.assertEqual(proof["disposition"],"HOLD_C1")
        self.assertEqual(proof["roles"],{"BEST":"COORD_2","FINAL":"COORD_4"})
        self.assertEqual(proof["ledger"]["charged_controls"],1322240)
        self.assertEqual(proof["ledger"]["optimizer_updates"],96)
        oldplan=json.loads(oldraw);current=dict(head="e"*40,tree="f"*40)
        expected_run_head=d.COORD_RUN_HEAD
        def fake_coord_admission(hp,hd):
            self.assertEqual(hd,expected_run_head)
            return oldplan,b"host",{},{}
        with patch.object(d,"COORD_SLOT",slot),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current), \
             patch.object(d,"coord_admission",new=fake_coord_admission):
            plan,_,_,_=d.v43_admission(Path("host.json"),current["head"])
            self.assertEqual(plan["schema"],d.V43_SCHEMA)
            self.assertEqual(plan["prior_v42_coord"],proof)
            self.assertEqual(plan["prior_coord_plan_sha256"],d.COORD_RUN_PLAN_SHA)
            self.assertTrue(plan["training_authorized"])
            self.assertEqual(plan["training"]["native_controls_authorized"],3435776)
            self.assertEqual(plan["training"]["optimizer_updates_authorized"],384)
        tampered=dict(oldplan,training_authorized=False)
        def fake_tampered(hp,hd):return tampered,b"host",{},{}
        with patch.object(d,"COORD_SLOT",slot),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current), \
             patch.object(d,"coord_admission",new=fake_tampered):
            with self.assertRaisesRegex(RuntimeError,"V43_PRIOR_COORD_PLAN_PIN"):
                d.v43_admission(Path("host.json"),current["head"])


class CoordV44Tests(unittest.TestCase):
    def test_v44_schedule_contract_and_storage_safe_caps(self):
        rows=d.v44_schedule();c=d.v44_run_contract()
        self.assertEqual(len(rows),2+12*(1+40+1)+1)
        self.assertEqual(sum(r["physical_controls"] for r in rows),3435776)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),480)
        self.assertEqual(sum(r["physical_controls"] for r in rows if r["kind"]=="collect"),3145728)
        self.assertEqual(len([r for r in rows if r["kind"]=="validation"]),12)
        self.assertEqual(rows[-1]["kind"],"matched")
        self.assertEqual(rows[-1]["rollout"],12)
        self.assertEqual(c["native_controls_authorized"],3435776)
        self.assertEqual(c["optimizer_updates_authorized"],480)
        self.assertEqual(c["residual_caps_rad"],[0.08]*12+[0.10]*3+[0.625]*14)
        self.assertEqual(c["prospective_pilot"]["critic_lr_floor"],3.0e-4)
        self.assertEqual(c["base_observation_arm_nominalization"]["zeroed_state_slices"],[[27,41],[56,70],[85,99]])
        self.assertTrue(c["parent"]["prior_coord_not_resumed"])
        self.assertNotEqual(d.V44_SLOT,d.V43_SLOT)
        self.assertNotEqual(d.V44_SLOT,d.COORD_SLOT)

    def test_v44_base_obs_arm_nominalization_and_channel_preservation(self):
        rng=np.random.default_rng(19)
        state=rng.normal(size=(8,103)).astype(np.float32)
        priv=rng.normal(size=(8,216)).astype(np.float32)
        obs=dict(state=state,privileged_state=priv)
        masked=d.v44_base_obs(np,obs)
        # Privileged critic state and original dict untouched
        np.testing.assert_array_equal(masked["privileged_state"],priv)
        np.testing.assert_array_equal(obs["state"],state)
        # Exactly 42 arm coordinates zeroed: qpos[27:41], qvel[56:70], last_act[85:99]
        for lo,hi in ((27,41),(56,70),(85,99)):
            self.assertTrue(np.all(masked["state"][:,lo:hi]==0.))
        # All 61 IMU/command/leg-waist/phase coordinates preserved bit-exact
        for lo,hi in ((0,27),(41,56),(70,85),(99,103)):
            np.testing.assert_array_equal(masked["state"][:,lo:hi],state[:,lo:hi])
        self.assertEqual(int(sum(d.V44_ARM_STATE_MASK)),61)

    def test_v44_action_reachability_com_authority_and_no_added_excess(self):
        p,c=fixture()
        for i in (5,11):p["mechanics"]["joints_declared"][i]["joint_range_rad"]=[-.2618,.2618]
        lo,hi=d.coordinated_bounds(p)
        arm_ref=d.v44_arm_ref_action(p)
        rng=np.random.default_rng(23)
        b=rng.uniform(-.7,.7,(128,29)).astype(np.float32)
        np.testing.assert_array_equal(d.v44_action(np,b,np.zeros_like(b),lo,hi),b)
        raw=rng.uniform(-1,1,b.shape).astype(np.float32)
        act=d.v44_action(np,b,raw,lo,hi)
        cap=np.asarray(d.V44_CAP_RAD)
        self.assertTrue(np.all(np.abs(act-b)*.5<=cap+1e-6))
        def excess(x):return np.maximum(np.maximum(lo-x,x-hi),0.)
        self.assertTrue(np.all(excess(act)<=excess(b)+1e-7))
        # Nominalized R38 base arm action (~0.0..0.25) reaches exact IK reference with margin
        b_nom=np.zeros(29,np.float32);b_nom[15:]=.25
        req=np.zeros(29,np.float32);req[15:]=(arm_ref-b_nom[15:])/(cap[15:]/.5)
        reached=d.v44_action(np,b_nom,np.clip(req,-1.,1.),lo,hi)
        np.testing.assert_allclose(reached[15:],arm_ref,atol=1e-6)
        prox=d.v44_cmd_ik_proximity(np,reached[None,:],arm_ref)
        np.testing.assert_allclose(prox,np.ones((1,2),np.float32),atol=1e-6)

    def test_v44_reward_cmd_ik_guidance_tracking_drift_and_cap(self):
        n=5;sh=(n,29)
        b=np.zeros(sh,np.float32);act=b.copy();prev=b.copy()
        arm_ref=np.full(14,-.5,np.float32)
        act[0,15:]=arm_ref # Lane 0 commands exact IK at clock 0
        act[1,:15]=.16     # Lane 1 uses COM pitch lean (0.08 rad) with drift
        err=np.zeros((n,2),np.float32);err[1,1]=.25
        tilt=np.zeros_like(err)
        tr=np.zeros((n,3),np.float32);tr[1]=np.array([.08**2,0.,0.],np.float32);tr[2]=np.array([10.,10.,10.],np.float32)
        ori=np.ones(n,np.float32);posture=np.ones((n,2),np.float32)
        cmd_ik=d.v44_cmd_ik_proximity(np,act,arm_ref)
        rel=np.zeros(n,np.float32);hdiff=np.zeros(n,np.float32)
        tvz=np.zeros(n,np.float32);twxy=np.zeros(n,np.float32);fdvz=np.zeros((n,2),np.float32)
        force=np.zeros(sh,np.float32);caps=np.ones(29,np.float32);lo=-caps;hi=caps
        streak=np.array([0,5,19,10,10]);clock=np.array([0,1,1,1,1])
        valid=np.array([True,True,True,True,False]);term=np.array([False,False,False,True,False])
        parts,s=d.v44_reward(np,err,tilt,tr,ori,posture,cmd_ik,rel,hdiff,tvz,twxy,fdvz,
                             b,act,prev,force,caps,lo,hi,streak,clock,valid,term)
        np.testing.assert_array_equal(s,[1,0,20,0,0])
        self.assertGreater(cmd_ik[0,0],cmd_ik[1,0])
        self.assertEqual(parts["tracking_drift"][0],0.)
        self.assertAlmostEqual(float(parts["tracking_drift"][1]),float(d.a.DT*(-.35)*1.),places=6)
        # Outlier drift capped at V44_DRIFT_CAP = 4.0 to protect critic variance
        self.assertAlmostEqual(float(parts["tracking_drift"][2]),float(d.a.DT*(-.35)*d.V44_DRIFT_CAP),places=6)
        for k,w in d.V44_WEIGHTS.items():
            if w>0:self.assertTrue(np.all(parts[k][3:]==0.))
            self.assertEqual(parts[k][4],0.)
        pos=sum(x for k,x in parts.items() if d.V44_WEIGHTS[k]>0)
        self.assertTrue(np.all(pos<=.060001))

    def test_v44_non_cascading_lr_controller_and_full_480_update_replay(self):
        ent=29.*(math.log(.20)+.5*math.log(2.*math.pi*math.e))
        el=-d.V44_ENTROPY_COST*ent
        m=dict(loss=.2+el,policy_loss=.1,value_loss=.1,entropy=ent,entropy_loss=el,
               diagnostic_approx_kl=.005,diagnostic_clip_fraction=.05,
               log_std_min=math.log(.20),log_std_max=math.log(.20))
        lr=d.V44_INITIAL_LR
        self.assertEqual(d.v44_decision(m,1.,True,lr),("UPDATE",lr))
        # Five consecutive minibatches at KL=0.015 decay gently by 0.85^5=0.4437x (6.66e-5 > 5e-5), NOT 32x collapse!
        cur=lr
        for _ in range(5):
            act,cur=d.v44_decision(dict(m,diagnostic_approx_kl=.015),1.,True,cur)
            self.assertEqual(act,"UPDATE")
        self.assertGreater(cur,6.5e-5)
        # Upward pass growth below V44_LOW_KL=0.008 up to V44_MAX_LR=4e-4
        nxt,mean=d.v44_after_update(lr,[.006]*8,True)
        self.assertAlmostEqual(nxt,lr*1.25)
        self.assertAlmostEqual(mean,.006)
        self.assertEqual(d.v44_after_update(3.5e-4,[.003]*8,True)[0],d.V44_MAX_LR)
        # Soft stop uses 0.70x factor (not 0.5x) bounded by V44_MIN_LR=5e-5; hard stop > 0.03
        self.assertEqual(d.v44_decision(dict(m,diagnostic_approx_kl=.021),1.,True,1.0e-4),("SOFT_STOP",7.0e-5))
        self.assertEqual(d.v44_decision(dict(m,diagnostic_approx_kl=.021),1.,True,6.0e-5),("SOFT_STOP",d.V44_MIN_LR))
        self.assertEqual(d.v44_decision(dict(m,diagnostic_approx_kl=.031),1.,True,lr),("HARD_KL",lr))
        # Full 12-rollout, 5-pass (507-event, 480-attempt, 3,435,776-control) complete ledger replay
        with TemporaryDirectory() as tmp, patch.object(d,"v44_collection_replay",return_value=True):
            slot=Path(tmp);ledger=d.V44Ledger(slot)
            cur_lr=d.V44_INITIAL_LR;adam=0;vals=[]
            for row in d.v44_schedule():
                if row["index"]==2:
                    d.terrain.record(slot/"typed_restore.json",{"verified":True})
                    d.terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                        receipts=[d.terrain.receipt(d.train.evpath(slot,i,"result")) for i in range(2)],
                        typed_restore=d.terrain.receipt(slot/"typed_restore.json")))
                if row["kind"]=="sgd":
                    if row["rollout"]==3 and row["pass_id"]==2 and row["minibatch"]==0:
                        cur_lr=ledger.soft_stop(dict(m,diagnostic_approx_kl=.022),1.,True,cur_lr)
                        vals=[];continue
                    if row["rollout"]==3 and row["pass_id"]>=2:
                        continue
                    _,used=d.v44_decision(m,1.,True,cur_lr)
                    vals.append(m["diagnostic_approx_kl"])
                    last=row["minibatch"]==7
                    nxt_lr,pmean=d.v44_after_update(used,vals,last)
                    if last:vals=[]
                    idx=ledger.begin("sgd",row["rollout"],row["pass_id"],row["minibatch"])
                    adam+=1
                    ledger.end(idx,True,dict(adam=adam,grad_norm=1.,loss=m,gradient_finite=True,
                        learning_rate_before=cur_lr,learning_rate=used,next_learning_rate=nxt_lr,pass_mean_kl=pmean))
                    cur_lr=nxt_lr
                else:
                    vals=[]
                    idx=ledger.begin(row["kind"],row["rollout"])
                    ledger.end(idx,True,{})
            summary,detail=d.v44_ledger_replay(slot)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["charged_controls"],3435776)
            self.assertEqual(summary["training_transitions"],3145728)
            self.assertEqual(summary["soft_stops"],1)
            self.assertEqual(summary["skipped_optimizer_slots"],24)
            self.assertEqual(summary["optimizer_updates"],480-24)
            self.assertEqual(len(detail["collections"]),27)

    def test_v44_scalar_and_sample_replay(self):
        n,t=4,64
        m={k:np.zeros((n,t),np.float32) for k in d.V44_SCALARS}
        for k in d.pre.GATES+("terrain_valid","discount","valid_boundary","orientation","posture_l","posture_r"):
            m[k].fill(1)
        m["truncation"][:,-1]=1;m["discount"][:,-1]=0
        m["clock"][:]=np.arange(t);m["previous_streak"][:]=np.arange(t)
        m["streak"][:]=np.arange(1,t+1)
        sh=(n,t,29);base=np.zeros(sh,np.float32);ls=np.full(sh,np.log(d.V44_STD_INIT),np.float32)
        arm_ref=np.zeros(14,np.float32)
        cmd_ik=d.v44_cmd_ik_proximity(np,base,arm_ref)
        m["cmd_ik_l"]=cmd_ik[...,0];m["cmd_ik_r"]=cmd_ik[...,1]
        sample=dict(base=base,effective=base,previous=base,force=base,mu=base,log_std=ls,z=base)
        lo=-np.ones(29,np.float32);hi=-lo
        er=np.zeros((n,t,2),np.float32);tr=np.zeros((n,t,3),np.float32)
        parts,_=d.v44_reward(np,er,er,tr,m["orientation"],np.stack([m["posture_l"],m["posture_r"]],-1),
                             cmd_ik,m["rel_error"],m["height_diff"],m["torso_vz"],m["torso_wxy2"],
                             np.stack([m["foot_dvz_l"],m["foot_dvz_r"]],-1),
                             base,base,base,base,hi,lo,hi,
                             m["previous_streak"],m["clock"],m["lm2_valid"]==1,m["lm2_terminal"]==1)
        for k,x in parts.items():m["part_"+k]=x.astype(np.float32)
        m["reward"]=sum(parts.values()).astype(np.float32)
        m["log_prob"]=d.residual_log_prob(np,base,base,ls)
        ok,summary,stats=d.v44_reduce(m,n,t)
        self.assertTrue(ok);self.assertEqual(summary["truncations"],4)
        self.assertEqual(stats["max_streak"],64)
        self.assertTrue(d.v44_sample_ok(sample,m,lo,hi,hi,arm_ref))
        self.assertFalse(d.v44_reduce(dict(m,reward=m["reward"]+.01),n,t)[0])
        self.assertFalse(d.v44_sample_ok(dict(sample,effective=base+.1),m,lo,hi,hi,arm_ref))

    def test_consumed_v44_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"V44_SLOT",slot),patch.object(d.terrain,"STORAGE",slot), \
                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"v44_admission",return_value=({},b"",{},{})), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.v44_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM43_COORD_TRAIN_EVAL"),"exact consumed V4.3-COORD 1051-file archive")
    def test_actual_v43_coord_evidence_and_v44_admission(self):
        slot=Path(os.environ["LM43_COORD_TRAIN_EVAL"]).resolve()
        proof,oldraw=d.retained_v43(slot)
        self.assertEqual(proof["manifest_sha256"],d.V43_RUN_MANIFEST)
        self.assertEqual(proof["plan_sha256"],d.V43_RUN_PLAN_SHA)
        self.assertEqual(proof["disposition"],"HOLD_C1")
        self.assertEqual(proof["roles"],{"BEST":"V43_1","FINAL":"V43_12"})
        self.assertEqual(proof["ledger"]["charged_controls"],3435776)
        self.assertEqual(proof["ledger"]["optimizer_updates"],384)
        oldplan=json.loads(oldraw);current=dict(head="a"*40,tree="b"*40)
        expected_run_head=d.V43_RUN_HEAD
        def fake_v43_admission(hp,hd):
            self.assertEqual(hd,expected_run_head)
            return oldplan,b"host",{},{}
        with patch.object(d,"V43_SLOT",slot),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current), \
             patch.object(d,"v43_admission",new=fake_v43_admission):
            plan,_,_,_=d.v44_admission(Path("host.json"),current["head"])
            self.assertEqual(plan["schema"],d.V44_SCHEMA)
            self.assertEqual(plan["prior_v43_coord"],proof)
            self.assertEqual(plan["prior_v43_plan_sha256"],d.V43_RUN_PLAN_SHA)
            self.assertTrue(plan["training_authorized"])
            self.assertEqual(plan["training"]["native_controls_authorized"],3435776)
            self.assertEqual(plan["training"]["optimizer_updates_authorized"],480)
        tampered=dict(oldplan,training_authorized=False)
        def fake_tampered(hp,hd):return tampered,b"host",{},{}
        with patch.object(d,"V43_SLOT",slot),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current), \
             patch.object(d,"v43_admission",new=fake_tampered):
            with self.assertRaisesRegex(RuntimeError,"V44_PRIOR_V43_PLAN_PIN"):
                d.v44_admission(Path("host.json"),current["head"])

def v45_rows(survived,retained):
    return [dict(survived=i<survived,tracking_pass=i<retained) for i in range(16)]


def v45_synthetic(n,t,beta):
    """Self-consistent numpy trace: zero residual around the blended base."""
    m={k:np.zeros((n,t),np.float32) for k in d.V45_SCALARS}
    for k in d.pre.GATES+("terrain_valid","discount","valid_boundary","orientation","posture_l","posture_r"):
        m[k].fill(1)
    m["clock"][:]=np.arange(t);m["previous_streak"][:]=np.arange(t);m["streak"][:]=np.arange(1,t+1)
    if t==64:m["truncation"][:,-1]=1;m["discount"][:,-1]=0
    ref=np.full(14,-.5,np.float32);raw=np.zeros((n,t,29),np.float32);raw[...,15:]=.2
    base=d.v45_feedforward(np,raw,ref,np.float32(beta)).astype(np.float32)
    prev=np.concatenate((np.zeros((n,1,29),np.float32),base[:,:-1]),1)
    ls=np.broadcast_to(np.log(np.asarray(d.V45_STD_INIT,np.float32)),raw.shape).astype(np.float32)
    lo=-np.ones(29,np.float32);hi=-lo;zero=np.zeros_like(raw)
    ik=d.v45_cmd_ik_proximity(np,base,ref);m["cmd_ik_l"],m["cmd_ik_r"]=ik[...,0],ik[...,1]
    m["rate_sum"]=np.where(m["clock"]==0,0.,np.sum((.5*(base-prev))**2,-1)).astype(np.float32)
    parts,_=d.v45_reward(np,np.zeros((n,t,2),np.float32),np.zeros((n,t,2),np.float32),np.zeros((n,t,3),np.float32),
        m["orientation"],np.ones((n,t,2),np.float32),ik,m["rel_error"],m["height_diff"],m["torso_vz"],
        m["torso_wxy2"],np.zeros((n,t,2),np.float32),base,base,prev,zero,hi,lo,hi,m["previous_streak"],
        m["clock"],m["lm2_valid"]==1,m["lm2_terminal"]==1)
    for k,x in parts.items():m["part_"+k]=x.astype(np.float32)
    m["reward"]=sum(parts.values()).astype(np.float32)
    m["log_prob"]=d.residual_log_prob(np,zero,zero,ls).astype(np.float32)
    q=min(16,n)
    sample={k:x[:q] for k,x in dict(raw=raw,base=base,effective=base,previous=prev,force=zero,mu=zero,
                                    log_std=ls,z=zero).items()}
    return m,sample,lo,hi,ref


class CoordV45Tests(unittest.TestCase):
    def test_v45_schedule_contract_and_reachability_budget(self):
        rows=d.v45_schedule();c=d.v45_run_contract();p=c["prospective_pilot"]
        self.assertEqual(len(rows),2+40*(1+32)+20+1)
        self.assertEqual([r["index"] for r in rows],list(range(len(rows))))
        self.assertEqual(sum(r["physical_controls"] for r in rows),d.V45_PHYSICAL)
        self.assertEqual(d.V45_PHYSICAL,10792192)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),1280)
        self.assertEqual([r["rollout"] for r in rows if r["kind"]=="validation"],list(range(2,41,2)))
        self.assertEqual(rows[-1]["kind"],"matched")
        self.assertEqual(c["native_controls_authorized"],d.V45_PHYSICAL)
        self.assertEqual(c["residual_caps_rad"],[.15]*15+[.625]*14)
        self.assertFalse(c["base_observation_arm_nominalization"]["enabled_for_candidate_only"])
        self.assertEqual(p["critic_lr_floor"],3e-4)
        self.assertEqual((p["lr_initial"],p["lr_min"],p["lr_max"]),(1.5e-4,5e-5,4e-4))
        self.assertFalse(c["continuation_authorized"])
        self.assertEqual(len({d.COORD_SLOT,d.V43_SLOT,d.V44_SLOT,d.V45_SLOT}),4)
        # Even an always-advancing curriculum leaves half the run at full blend.
        self.assertLessEqual(d.V45_BETA_MAX/d.V45_BETA_STEP*d.V45_VALIDATE_EVERY,d.V45_ROLLOUTS/2)

    def test_v45_feedforward_identity_endpoint_and_leg_isolation(self):
        p,c=fixture();lo,hi=d.coordinated_bounds(p);ref=d.v45_arm_ref_action(p)
        rng=np.random.default_rng(45);raw=rng.uniform(-1,1,(64,29)).astype(np.float32)
        np.testing.assert_array_equal(d.v45_feedforward(np,raw,ref,np.float32(0)),raw)
        full=d.v45_feedforward(np,raw,ref,np.float32(1))
        np.testing.assert_allclose(full[:,15:],np.broadcast_to(ref,(64,14)),atol=1e-6)
        half=d.v45_feedforward(np,raw,ref,np.float32(.5))
        np.testing.assert_array_equal(half[:,:15],raw[:,:15])
        def excess(x):return np.maximum(np.maximum(lo-x,x-hi),0.)
        self.assertTrue(np.all(excess(half)<=excess(raw)+1e-6))
        z=rng.uniform(-1,1,raw.shape).astype(np.float32);act=d.v45_action(np,half,z,lo,hi,np.float32(1))
        self.assertTrue(np.all(np.abs(act-half)*.5<=np.asarray(d.V45_CAP_RAD)+1e-6))
        self.assertTrue(np.all(excess(act)<=excess(half)+1e-6))
        np.testing.assert_array_equal(d.v45_action(np,half,np.zeros_like(half),lo,hi,np.float32(.5)),half)
        # Trim cannot outrun the gated curriculum; legs keep full authority.
        early=d.v45_action(np,np.zeros_like(z),np.ones_like(z),lo,hi,np.float32(0))
        np.testing.assert_allclose(.5*early[:,15:],.0625,atol=1e-6)
        np.testing.assert_allclose(.5*early[:,:15],.15,atol=1e-6)

    def test_v45_curriculum_rule_and_replay(self):
        f=d.v45_next_beta
        self.assertEqual(f(0.,v45_rows(16,16)),.1)
        self.assertEqual(f(.3,v45_rows(15,12)),.4)
        self.assertEqual(f(.3,v45_rows(16,11)),.3)   # hold: legs must catch up
        self.assertEqual(f(.3,v45_rows(14,12)),.3)
        self.assertEqual(f(.3,v45_rows(13,13)),.2)   # falls retreat
        self.assertEqual(f(.3,v45_rows(16,0)),.3)   # lost tracking never retreats
        self.assertEqual(f(0.,v45_rows(0,0)),0.)
        self.assertEqual(f(1.,v45_rows(16,16)),1.)
        beta=0.
        for _ in range(10):beta=f(beta,v45_rows(16,16))
        self.assertEqual(beta,1.)
        def coll(kind,r,**k):return dict(row=dict(kind=kind,rollout=r),report=k)
        val=dict(review=dict(rows=dict(CANDIDATE=v45_rows(16,16))))
        seq=[coll("lifecycle",0,ff_beta=0.),coll("preflight",0,ff_beta=0.),coll("collect",1,ff_beta=0.),
             coll("collect",2,ff_beta=0.),coll("validation",2,**val),coll("collect",3,ff_beta=.1)]
        self.assertEqual(d.v45_curriculum_replay(dict(collections=seq)),{0:0.,1:0.,2:0.,3:.1})
        seq[-1]["report"]["ff_beta"]=.2
        with self.assertRaisesRegex(RuntimeError,"V45_BETA_REPLAY"):
            d.v45_curriculum_replay(dict(collections=seq))

    def test_v45_drift_unsaturated_where_v44_had_no_gradient(self):
        # V4.4 hit its cap on 53-69% of controls, so worse tracking cost nothing more.
        n=1;z=np.zeros((n,29),np.float32);one=np.ones(n,np.float32);o2=np.ones((n,2),np.float32)
        args=lambda tr:(np,np.full((n,2),.22,np.float32),np.full((n,2),.9,np.float32),tr,.3*one,.3*o2,.3*o2,
            .1*one,.1*one,0*one,0*one,0*o2,z,z,z,z,np.ones(29,np.float32),-np.ones(29,np.float32),
            np.ones(29,np.float32),np.zeros(n),np.ones(n),np.ones(n,bool),np.zeros(n,bool))
        tr=np.array([[.15**2,.05**2,.2**2]],np.float32)
        new,_=d.v45_reward(*args(tr));old,_=d.v44_reward(*args(tr))
        pos=lambda p,w:sum(float(p[k][0]) for k in w if w[k]>0)
        self.assertGreater(-old["tracking_drift"][0],3*pos(old,d.V44_WEIGHTS))
        self.assertLess(-new["tracking_drift"][0],.5*-old["tracking_drift"][0])
        self.assertLess(new["tracking_drift"][0],0.)
        oldworse,_=d.v44_reward(*args(tr*2))
        self.assertEqual(oldworse["tracking_drift"][0],old["tracking_drift"][0])
        worse,_=d.v45_reward(*args(tr*2));self.assertLess(worse["tracking_drift"][0],new["tracking_drift"][0])
        self.assertLessEqual(d.a.DT*sum(w for w in d.V45_WEIGHTS.values() if w>0),.060001)

    def test_v45_scalar_sample_and_beta_tamper(self):
        m,sample,lo,hi,ref=v45_synthetic(4,64,.4)
        ok,summary,stats=d.v45_reduce(m,4,64)
        self.assertTrue(ok);self.assertEqual(stats["max_streak"],64)
        self.assertTrue(d.v45_sample_ok(sample,m,lo,hi,hi,ref,.4))
        self.assertFalse(d.v45_sample_ok(sample,m,lo,hi,hi,ref,.5))
        self.assertFalse(d.v45_reduce(dict(m,reward=m["reward"]+.01),4,64)[0])
        self.assertFalse(d.v45_sample_ok(dict(sample,effective=sample["effective"]+.1),m,lo,hi,hi,ref,.4))

    def test_v45_population_reduction_archive_and_tamper(self):
        m,sample,lo,hi,ref=v45_synthetic(8192,32,.2)
        row=next(r for r in d.v45_schedule() if r["kind"]=="collect")
        class Jax:
            @staticmethod
            def device_get(x):return x
        k=dict(lp_check=lambda p,x:(0.,True))
        with TemporaryDirectory() as tmp, patch.object(d,"read_constants",return_value=(None,np.ones((29,2),np.float32))), \
             patch.object(d,"coordinated_bounds",return_value=(lo,hi)),patch.object(d,"v45_arm_ref_action",return_value=ref):
            slot=Path(tmp);(slot/"plan.json").write_text("{}")
            ok,rep=d.v45_archive_collection(dict(jax=Jax),k,None,slot,row["index"],"collect",dict(m=m,sample=sample),.2)
            self.assertTrue(ok);rep=json.loads(json.dumps(rep))
            self.assertEqual(rep["summary"]["charged_controls"],1024*32)
            self.assertEqual(rep["population"]["summary"]["charged_controls"],8192*32)
            self.assertTrue(d.v45_collection_replay(slot,row,rep))
            self.assertFalse(d.v45_collection_replay(slot,row,dict(rep,ff_beta=.3)))
            self.assertFalse(d.v45_collection_replay(slot,row,dict(rep,population=dict(rep["population"],ok=False))))
        # A fault in a lane outside the archived subset still fails closed.
        m["target_error"][4000,3]=1.
        with TemporaryDirectory() as tmp, patch.object(d,"read_constants",return_value=(None,np.ones((29,2),np.float32))), \
             patch.object(d,"coordinated_bounds",return_value=(lo,hi)),patch.object(d,"v45_arm_ref_action",return_value=ref):
            slot=Path(tmp);(slot/"plan.json").write_text("{}")
            self.assertFalse(d.v45_archive_collection(dict(jax=Jax),k,None,slot,row["index"],"collect",dict(m=m,sample=sample),.2)[0])

    def test_v45_complete_1280_update_ledger_replay(self):
        ent=29.*(math.log(.20)+.5*math.log(2.*math.pi*math.e));el=-d.V45_ENTROPY_COST*ent
        m=dict(loss=.2+el,policy_loss=.1,value_loss=.1,entropy=ent,entropy_loss=el,
               diagnostic_approx_kl=.005,diagnostic_clip_fraction=.05,
               log_std_min=math.log(.10),log_std_max=math.log(.20))
        with TemporaryDirectory() as tmp, patch.object(d,"v45_collection_replay",return_value=True), \
             patch.object(d,"v45_curriculum_replay",return_value={}):
            slot=Path(tmp);ledger=d.V45Ledger(slot);lr=d.V45_INITIAL_LR;adam=0;vals=[]
            for row in d.v45_schedule():
                if row["index"]==2:
                    d.terrain.record(slot/"typed_restore.json",{"verified":True})
                    d.terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                        receipts=[d.terrain.receipt(d.train.evpath(slot,i,"result")) for i in range(2)],
                        typed_restore=d.terrain.receipt(slot/"typed_restore.json")))
                if row["kind"]!="sgd":
                    vals=[];i=ledger.begin(row["kind"],row["rollout"]);ledger.end(i,True,{});continue
                # Odd rollout: soft stop must jump straight to the next collect.
                if row["rollout"]==3 and row["pass_id"]>=2:
                    if row["pass_id"]==2 and row["minibatch"]==0:
                        lr=ledger.soft_stop(dict(m,diagnostic_approx_kl=.022),1.,True,lr);vals=[]
                    continue
                _,used=d.v45_decision(m,1.,True,lr);vals.append(.005)
                nxt,mean=d.v45_after_update(used,vals,row["minibatch"]==7)
                if row["minibatch"]==7:vals=[]
                i=ledger.begin("sgd",row["rollout"],row["pass_id"],row["minibatch"]);adam+=1
                ledger.end(i,True,dict(adam=adam,grad_norm=1.,loss=m,gradient_finite=True,learning_rate_before=lr,
                    learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean));lr=nxt
            s,_=d.v45_ledger_replay(slot)
            self.assertTrue(s["complete"]);self.assertEqual(s["charged_controls"],d.V45_PHYSICAL)
            self.assertEqual(s["training_transitions"],10485760)
            self.assertEqual(s["optimizer_updates"],1280-16)

    def test_consumed_v45_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"V45_SLOT",slot),patch.object(d.terrain,"STORAGE",slot), \
                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"v45_admission",return_value=({},b"",{},{})), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.v45_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM44_COORD_TRAIN_EVAL"),"exact consumed V4.4-COORD 1263-file archive")
    def test_actual_v44_coord_evidence_and_v45_admission(self):
        slot=Path(os.environ["LM44_COORD_TRAIN_EVAL"]).resolve()
        proof,oldraw=d.retained_v44(slot)
        self.assertEqual(proof["manifest_sha256"],d.V44_RUN_MANIFEST)
        self.assertEqual(proof["roles"],{"BEST":"V44_10","FINAL":"V44_12"})
        self.assertEqual(proof["ledger"]["optimizer_updates"],480)
        oldplan=json.loads(oldraw);current=dict(head="a"*40,tree="b"*40);run_head=d.V44_RUN_HEAD
        def old(hp,hd):
            self.assertEqual(hd,run_head);return oldplan,b"host",{},{}
        def bad(hp,hd):return dict(oldplan,training_authorized=False),b"host",{},{}
        with patch.object(d,"retained_v44",return_value=(proof,oldraw)),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current):
            with patch.object(d,"v44_admission",new=old):
                plan,_,_,_=d.v45_admission(Path("host.json"),current["head"])
            self.assertEqual(plan["schema"],d.V45_SCHEMA)
            self.assertEqual(plan["prior_v44_coord"],proof)
            self.assertEqual(plan["training"]["optimizer_updates_authorized"],1280)
            json.loads(d.terrain.canonical(plan))
            with patch.object(d,"v44_admission",new=bad), \
                 self.assertRaisesRegex(RuntimeError,"V45_PRIOR_V44_PLAN_PIN"):
                d.v45_admission(Path("host.json"),current["head"])

def v50_synthetic(n,t,beta):
    """Self-consistent numpy trace: zero residual around the blended base."""
    m={k:np.zeros((n,t),np.float32) for k in d.V50_SCALARS}
    for k in d.pre.GATES+("terrain_valid","discount","valid_boundary","orientation","posture_l","posture_r"):
        m[k].fill(1)
    m["clock"][:]=np.arange(t);m["previous_streak"][:]=np.arange(t);m["streak"][:]=np.arange(1,t+1)
    if t==64:m["truncation"][:,-1]=1;m["discount"][:,-1]=0
    ref=np.full(14,-.5,np.float32);raw=np.zeros((n,t,29),np.float32);raw[...,15:]=.2
    base=d.v50_feedforward(np,raw,ref,np.float32(beta)).astype(np.float32)
    prev=np.concatenate((np.zeros((n,1,29),np.float32),base[:,:-1]),1)
    ls=np.broadcast_to(np.log(np.asarray(d.V50_STD_INIT,np.float32)),raw.shape).astype(np.float32)
    lo=-np.ones(29,np.float32);hi=-lo;zero=np.zeros_like(raw)
    ik=d.v50_cmd_ik_proximity(np,base,ref);m["cmd_ik_l"],m["cmd_ik_r"]=ik[...,0],ik[...,1]
    m["rate_sum"]=np.where(m["clock"]==0,0.,np.sum((.5*(base-prev))**2,-1)).astype(np.float32)
    parts,_=d.v50_reward(np,np.zeros((n,t,2),np.float32),np.zeros((n,t,2),np.float32),np.zeros((n,t,3),np.float32),
        m["orientation"],np.ones((n,t,2),np.float32),ik,m["rel_error"],m["height_diff"],m["torso_vz"],
        m["torso_wxy2"],np.zeros((n,t,2),np.float32),base,base,prev,zero,hi,lo,hi,m["previous_streak"],
        m["clock"],m["lm2_valid"]==1,m["lm2_terminal"]==1)
    for k,x in parts.items():m["part_"+k]=x.astype(np.float32)
    m["reward"]=sum(parts.values()).astype(np.float32)
    m["log_prob"]=d.residual_log_prob(np,zero,zero,ls).astype(np.float32)
    q=min(16,n)
    sample={k:x[:q] for k,x in dict(raw=raw,base=base,effective=base,previous=prev,force=zero,mu=zero,
                                    log_std=ls,z=zero).items()}
    return m,sample,lo,hi,ref


class Stage2V50Tests(unittest.TestCase):
    def test_v50_schedule_and_contract(self):
        rows=d.v50_schedule();c=d.v50_run_contract()
        self.assertEqual(len(rows),2+4+80*(1+24)+20+1)
        self.assertEqual([r["index"] for r in rows],list(range(len(rows))))
        self.assertEqual(sum(r["physical_controls"] for r in rows),d.V50_PHYSICAL)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),1920)
        self.assertEqual([r["kind"] for r in rows[:7]],["lifecycle","preflight"]+["validation"]*4+["collect"])
        self.assertTrue(all(r["rollout"]==0 for r in rows[:6]))
        # Slowest no-fall curriculum still leaves >=30 rollouts at the final posture.
        steps=round((d.V50_BETA_MAX-d.V50_BETA_INIT)/d.V50_BETA_STEP)
        self.assertGreaterEqual(80-steps*(d.V50_HOLD_LIMIT+1)*d.V50_VALIDATE_EVERY,30)
        self.assertFalse(c["continuation_authorized"]);json.loads(d.terrain.canonical(c))
        self.assertNotEqual(d.V50_SLOT,d.V45_SLOT)

    def test_v50_wrist_compensation(self):
        p,_=fixture();ref=d.v50_arm_ref_action(p);old=d.v44_arm_ref_action(p)
        delta=.5*(ref-old);self.assertEqual(np.flatnonzero(delta).tolist(),[5,12])
        np.testing.assert_allclose(delta[[5,12]],-.145,atol=1e-6)
        names=[f"j{i}_joint" for i in range(29)];p["mechanics"]["joints"]=names
        for j,n in zip(p["mechanics"]["joints_declared"],names):j["name"]=n
        with self.assertRaisesRegex(RuntimeError,"V50_WRIST_ORDER"):d.v50_arm_ref_action(p)

    def test_v50_action_direct_legs_trim_arms_and_limits(self):
        p,_=fixture()
        for i in (5,11):p["mechanics"]["joints_declared"][i]["joint_range_rad"]=[-.2618,.2618]
        lo,hi=d.coordinated_bounds(p);rng=np.random.default_rng(50)
        raw=rng.uniform(-1,1,(64,29)).astype(np.float32);u=rng.uniform(-1,1,raw.shape).astype(np.float32)
        ba=d.v50_feedforward(np,raw,d.v50_arm_ref_action(p),np.float32(.6))
        same=np.concatenate((raw[:,:15],np.zeros((64,14),np.float32)),1)
        np.testing.assert_array_equal(d.v50_action(np,ba,same,lo,hi,np.float32(.6)),ba)
        act=d.v50_action(np,ba,u,lo,hi,np.float32(.6))
        inside=(u[:,:15]>=lo[:15])&(u[:,:15]<=hi[:15])
        np.testing.assert_array_equal(act[:,:15][inside],u[:,:15][inside])
        excess=lambda x:np.maximum(np.maximum(lo-x,x-hi),0.)
        self.assertTrue(np.all(excess(act)<=excess(ba)+1e-6))
        self.assertTrue(np.all(np.abs(act-ba)[:,15:]*.5<=.6*.625+1e-6))

    def test_v50_view_uses_normalizer_mean_not_zero(self):
        rng=np.random.default_rng(3);state=rng.normal(size=(4,103)).astype(np.float32);mean=rng.normal(size=103).astype(np.float32)
        obs=dict(state=state,privileged_state=np.ones((4,216),np.float32));norm=d.SimpleNamespace(mean=dict(state=mean))
        np.testing.assert_array_equal(d.v50_view(np,obs,norm,np.zeros(1))["state"],state)
        got=d.v50_view(np,obs,norm,np.ones(1))["state"];arms=np.r_[27:41,56:70,85:99]
        np.testing.assert_allclose(got[:,arms],np.broadcast_to(mean[arms],(4,42)))
        np.testing.assert_array_equal(np.delete(got,arms,1),np.delete(state,arms,1))

    def test_v50_curriculum_view_rule_and_replay(self):
        f=d.v50_next_beta
        self.assertEqual(f((.2,0),v45_rows(16,16)),(.3,0))
        self.assertEqual(f((.3,0),v45_rows(16,5)),(.3,1))
        self.assertEqual(f((.3,1),v45_rows(16,5)),(.4,0))
        self.assertEqual(f((.4,1),v45_rows(14,14)),(.4,2))
        self.assertEqual(f((.4,2),v45_rows(13,13)),(.3,0))
        self.assertEqual(f((.2,0),v45_rows(0,0)),(.2,0))
        self.assertEqual(f((.8,0),v45_rows(16,16)),(.8,0))
        ch=d.v50_choose_view;A,B=v45_rows(16,8),v45_rows(16,10)
        self.assertEqual(ch([A,B,A,B]),1.);self.assertEqual(ch([A,A,A,B]),0.)
        self.assertEqual(ch([A,v45_rows(10,10),A,v45_rows(10,10)]),0.)
        def c(kind,r,**k):return dict(row=dict(kind=kind,rollout=r),report=k)
        val=lambda r,x:c("validation",r,review=dict(rows=dict(CANDIDATE=x)))
        seq=[val(0,A),val(0,B),val(0,A),val(0,B)]+[c("collect",i,ff_beta=.2,arm_view=1.) for i in range(1,5)]
        seq+=[val(4,v45_rows(16,16)),c("collect",5,ff_beta=.3,arm_view=1.)]
        self.assertEqual(d.v50_curriculum_replay(dict(collections=seq)),({1:.2,2:.2,3:.2,4:.2,5:.3},1.))
        for key,x in (("ff_beta",.4),("arm_view",0.)):
            bad=json.loads(json.dumps(seq));bad[-1]["report"][key]=x
            with self.assertRaisesRegex(RuntimeError,"V50_CURRICULUM_REPLAY"):d.v50_curriculum_replay(dict(collections=bad))

    def test_v50_huber_drift_never_saturates(self):
        x=np.linspace(0,60,2001);y=d.v50_drift(np,x)
        self.assertTrue(np.all(np.diff(y)>0));self.assertAlmostEqual(float(d.v50_drift(np,np.array(1.))),1.)
        np.testing.assert_allclose(y[x<=1],x[x<=1])

    def test_v50_kl_guard_skips_instead_of_killing_run(self):
        ent=1.;el=-d.V50_ENTROPY_COST*ent
        m=dict(loss=.2+el,policy_loss=.1,value_loss=.1,entropy=ent,entropy_loss=el,diagnostic_approx_kl=.005,
               diagnostic_clip_fraction=.05,log_std_min=math.log(.10),log_std_max=math.log(.12))
        f=lambda q,lr:d.v50_decision(dict(m,diagnostic_approx_kl=q),1.,True,lr)
        self.assertEqual(f(.005,2e-5),("UPDATE",2e-5));self.assertEqual(f(.5,1e-4),("SOFT_STOP",5e-5))
        self.assertEqual(f(.021,1e-4)[0],"SOFT_STOP");self.assertEqual(f(.5,1e-5),("SOFT_STOP",1e-5))
        self.assertEqual(d.v50_decision(m,float("nan"),True,1e-4)[0],"HARD_INVALID")
        self.assertEqual(d.v50_decision(dict(m,value_loss=-1.),1.,True,1e-4)[0],"HARD_INVALID")

    def test_v50_scalar_sample_population_and_tamper(self):
        m,sample,lo,hi,ref=v50_synthetic(4,64,.6)
        self.assertTrue(d.v50_reduce(m,4,64)[0]);self.assertTrue(d.v50_sample_ok(sample,m,lo,hi,hi,ref,.6))
        self.assertFalse(d.v50_sample_ok(sample,m,lo,hi,hi,ref,.7))
        self.assertFalse(d.v50_reduce(dict(m,reward=m["reward"]+.01),4,64)[0])
        m,sample,lo,hi,ref=v50_synthetic(8192,32,.2);row=next(r for r in d.v50_schedule() if r["kind"]=="collect")
        api=dict(jax=d.SimpleNamespace(device_get=lambda x:x));k=dict(lp_check=lambda p,x:(0.,True))
        for fault in (False,True):
            if fault:m["target_error"][4000,3]=1.
            with TemporaryDirectory() as tmp, patch.object(d,"read_constants",return_value=(None,np.ones((29,2),np.float32))), \
                 patch.object(d,"coordinated_bounds",return_value=(lo,hi)),patch.object(d,"v50_arm_ref_action",return_value=ref):
                slot=Path(tmp);(slot/"plan.json").write_text("{}")
                ok,rep=d.v50_archive_collection(api,k,None,slot,row["index"],"collect",dict(m=m,sample=sample),.2,1.)
                self.assertEqual(ok,not fault)
                if not fault:self.assertFalse(d.v50_collection_replay(slot,row,dict(rep,ff_beta=.4)))

    def test_consumed_v50_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"V50_SLOT",slot),patch.object(d.terrain,"STORAGE",slot), \
                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"v50_admission",return_value=({},b"",{},{})), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.v50_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM45_COORD_TRAIN_EVAL"),"exact consumed V4.5-COORD 3252-file archive")
    def test_actual_v45_evidence_and_v50_admission(self):
        slot=Path(os.environ["LM45_COORD_TRAIN_EVAL"]).resolve();proof,oldraw=d.retained_v45(slot)
        self.assertEqual(proof["ledger"]["optimizer_updates"],1280)
        oldplan=json.loads(oldraw);current=dict(head="a"*40,tree="b"*40)
        real=d.v50_arm_ref_action(oldplan);self.assertTrue(np.all(np.abs(real)<=1))
        with patch.object(d,"retained_v45",return_value=(proof,oldraw)),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current):
            def old(hp,hd):return oldplan,b"host",{},{}
            def bad(hp,hd):return dict(oldplan,training_authorized=False),b"host",{},{}
            with patch.object(d,"v45_admission",new=old):plan,_,_,_=d.v50_admission(Path("h"),current["head"])
            self.assertEqual(plan["schema"],d.V50_SCHEMA);json.loads(d.terrain.canonical(plan))
            with patch.object(d,"v45_admission",new=bad),self.assertRaisesRegex(RuntimeError,"V50_PRIOR_V45_PLAN_PIN"):
                d.v50_admission(Path("h"),current["head"])

def v51_synthetic(n,t,beta):
    """Self-consistent numpy trace: zero residual around the blended base."""
    m={k:np.zeros((n,t),np.float32) for k in d.V51_SCALARS}
    for k in d.pre.GATES+("terrain_valid","discount","valid_boundary","orientation","posture_l","posture_r"):
        m[k].fill(1)
    m["clock"][:]=np.arange(t);m["previous_streak"][:]=np.arange(t);m["streak"][:]=np.arange(1,t+1)
    if t==64:m["truncation"][:,-1]=1;m["discount"][:,-1]=0
    ref=np.full(14,-.5,np.float32);raw=np.zeros((n,t,29),np.float32);raw[...,15:]=.2
    base=d.v51_feedforward(np,raw,ref,np.float32(beta)).astype(np.float32)
    prev=np.concatenate((np.zeros((n,1,29),np.float32),base[:,:-1]),1)
    ls=np.broadcast_to(np.log(np.asarray(d.V50_STD_INIT,np.float32)),raw.shape).astype(np.float32)
    lo=-np.ones(29,np.float32);hi=-lo;zero=np.zeros_like(raw)
    ik=d.v51_cmd_ik_proximity(np,base,ref);m["cmd_ik_l"],m["cmd_ik_r"]=ik[...,0],ik[...,1]
    m["rate_sum"]=np.where(m["clock"]==0,0.,np.sum((.5*(base-prev))**2,-1)).astype(np.float32)
    parts,_=d.v51_reward(np,np.zeros((n,t,2),np.float32),np.zeros((n,t,2),np.float32),np.zeros((n,t,3),np.float32),
        m["orientation"],np.ones((n,t,2),np.float32),ik,m["rel_error"],m["height_diff"],m["torso_vz"],
        m["torso_wxy2"],np.zeros((n,t,2),np.float32),base,base,prev,zero,hi,lo,hi,m["previous_streak"],
        m["clock"],m["lm2_valid"]==1,m["lm2_terminal"]==1)
    for k,x in parts.items():m["part_"+k]=x.astype(np.float32)
    m["reward"]=sum(parts.values()).astype(np.float32)
    m["log_prob"]=d.residual_log_prob(np,zero,zero,ls).astype(np.float32)
    q=min(16,n)
    sample={k:x[:q] for k,x in dict(raw=raw,base=base,effective=base,previous=prev,force=zero,mu=zero,
                                    log_std=ls,z=zero).items()}
    return m,sample,lo,hi,ref


def v51_reviews(modes=("R38","V51_100"),shift=0.,falls=0,hold=64,seed=0):
    rng=np.random.default_rng(seed);out=[];k=0
    for _ in range(8):
        rows={m:[] for m in modes}
        for i in range(16):
            kind="pose" if i<8 else "nominal";base=rng.normal([.05,.05,.17],.01);good=(k//2)%64<hold
            for m in modes:
                cand=m!="R38";x=base+rng.normal([shift]*3,.02) if cand else base
                rows[m].append(dict(reset_kind=kind,survived=not(cand and k<falls),tracking_pass=False,
                    c1_settled_controls=32 if good else 0,c1_settled_streak=32 if good else 0,
                    metrics=dict(tracking_rmse=x.tolist())))
            k+=1
        out.append(dict(rows=rows))
    return out


class Stage2V51Tests(unittest.TestCase):
    def test_v51_schedule_contract_and_seed_isolation(self):
        rows=d.v51_schedule();c=d.v51_run_contract();json.loads(d.terrain.canonical(c))
        self.assertEqual(len(rows),2+100*(1+24)+20+1+8)
        self.assertEqual(sum(r["physical_controls"] for r in rows),d.V51_PHYSICAL)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),2400)
        self.assertEqual([r["kind"] for r in rows[-9:]],["matched"]+["population"]*8)
        seeds=[x for q in d.V51_POPULATION_SEEDS for x in q]
        self.assertEqual(len(set(seeds)),128)
        self.assertFalse(set(seeds)&(set(d.COORD_VAL_SEEDS)|set(d.COORD_TEST_SEEDS)))
        for k,r in enumerate(rows[-8:]):
            jobs=d.v51_jobs(r)(r,["R38","V51_100"])
            self.assertEqual([x["seed"] for j in jobs if j["mode"]=="R38" for x in j["conditions"]],list(d.V51_POPULATION_SEEDS[k]))
        self.assertIs(d.v51_jobs(rows[-9]),d.coord_eval_jobs)
        self.assertFalse(c["population"]["replaces_strict_c1"]);self.assertFalse(c["continuation_authorized"])
        self.assertEqual(c["strict_evaluation"],d.v50_run_contract()["strict_evaluation"])

    def test_v51_population_rule(self):
        f=lambda **k:d.v51_population_review(v51_reviews(**k))["by_mode"]["V51_100"]
        self.assertTrue(f()["passed"])
        self.assertFalse(f(shift=.04)["passed"])
        x=f(falls=6);self.assertFalse(x["passed"]);self.assertFalse(x["cohorts"]["pose"]["checks"]["falls"])
        self.assertFalse(f(hold=40)["passed"])
        self.assertFalse(d.v51_population_review(v51_reviews())["replaces_strict_c1"])
        with self.assertRaisesRegex(RuntimeError,"V51_POPULATION_BATCHES"):d.v51_population_review(v51_reviews()[:7])

    def test_v51_scalar_sample_population_and_tamper(self):
        m,sample,lo,hi,ref=v51_synthetic(4,64,.8)
        self.assertTrue(d.v51_reduce(m,4,64)[0]);self.assertTrue(d.v51_sample_ok(sample,m,lo,hi,hi,ref,.8))
        self.assertFalse(d.v51_sample_ok(sample,m,lo,hi,hi,ref,.7))
        m,sample,lo,hi,ref=v51_synthetic(8192,32,.8);row=next(r for r in d.v51_schedule() if r["kind"]=="collect")
        api=dict(jax=d.SimpleNamespace(device_get=lambda x:x));k=dict(lp_check=lambda p,x:(0.,True))
        for fault in (False,True):
            if fault:m["target_error"][4000,3]=1.
            with TemporaryDirectory() as tmp, patch.object(d,"read_constants",return_value=(None,np.ones((29,2),np.float32))), \
                 patch.object(d,"coordinated_bounds",return_value=(lo,hi)),patch.object(d,"v51_arm_ref_action",return_value=ref):
                slot=Path(tmp);(slot/"plan.json").write_text("{}")
                ok,rep=d.v51_archive_collection(api,k,None,slot,row["index"],"collect",dict(m=m,sample=sample),.8,0.)
                self.assertEqual(ok,not fault);self.assertEqual(rep["summary"]["charged_controls"],256*32)

    def test_v51_posture_replay(self):
        x=lambda b,q:dict(collections=[dict(row=dict(kind="collect",rollout=1),report=dict(ff_beta=b,arm_view=q))])
        self.assertEqual(d.v51_curriculum_replay(x(.8,0.)),({1:.8},0.))
        for bad in (x(.7,0.),x(.8,1.)):
            with self.assertRaisesRegex(RuntimeError,"V51_POSTURE_REPLAY"):d.v51_curriculum_replay(bad)

    def test_consumed_v51_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"V51_SLOT",slot),patch.object(d.terrain,"STORAGE",slot), \
                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"v51_admission",return_value=({},b"",{},{})), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.v51_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM50_STAGE2_EVAL"),"exact consumed V5.0-STAGE2 5053-file archive")
    def test_actual_v50_evidence_and_v51_admission(self):
        slot=Path(os.environ["LM50_STAGE2_EVAL"]).resolve();proof,oldraw=d.retained_v50(slot)
        self.assertEqual(proof["parent_checkpoint"]["label"],"V50_80")
        self.assertEqual(proof["ledger"]["optimizer_updates"],1920)
        oldplan=json.loads(oldraw);current=dict(head="a"*40,tree="b"*40)
        with patch.object(d,"retained_v50",return_value=(proof,oldraw)),patch.object(d.rt,"assert_host"), \
             patch.object(d,"source_check",return_value=current):
            def old(hp,hd):return oldplan,b"host",{},{}
            def bad(hp,hd):return dict(oldplan,training_authorized=False),b"host",{},{}
            with patch.object(d,"v50_admission",new=old):plan,_,_,_=d.v51_admission(Path("h"),current["head"])
            self.assertEqual(plan["schema"],d.V51_SCHEMA);json.loads(d.terrain.canonical(plan))
            with patch.object(d,"v50_admission",new=bad),self.assertRaisesRegex(RuntimeError,"V51_PRIOR_V50_PLAN_PIN"):
                d.v51_admission(Path("h"),current["head"])

    @unittest.skipUnless(os.getenv("LM50_STAGE2_EVAL"),"exact consumed V5.0-STAGE2 5053-file archive")
    def test_population_runner_on_actual_v50_traces(self):
        """Drive the real cloned runner with recorded native traces, no simulator."""
        old=Path(os.environ["LM50_STAGE2_EVAL"]).resolve();src=2026
        rec=json.loads((old/f"event_{src:04d}_result.json").read_bytes())["report"]
        load=lambda n:dict(np.load(old/n));NS=d.SimpleNamespace
        resets=[load(f"coord_eval_{src:04d}_reset_{g}.npz") for g in range(2)]
        order=[load(f"coord_eval_{src:04d}_trace_{i:02d}.npz") for i in range(4)]
        def init(g):
            w=resets[g];z=np.zeros(8);info=dict(phase_dt=w["phase_dt"],phase=w["phase"],steps=z,last_act=z,last_last_act=z)
            info.update({k:np.ones(8) for k in d.pre.GATES});return NS(g=g,done=z,info=info)
        feed=iter(order);api=dict(jax=NS(block_until_ready=lambda x:x,random=NS(PRNGKey=lambda s:np.array([0,s]))),jp=np)
        ea=[(lambda keys,g=g:init(g),lambda p,s:next(feed)) for g in range(2)]
        witness=lambda s:{k:v for k,v in resets[s.g].items() if k not in ("phase","phase_dt")}
        for kind in ("matched","population"):
            row=next(r for r in d.v51_schedule() if r["kind"]==kind);feed=iter(order)
            with TemporaryDirectory() as tmp, patch.object(d,"full_digest",lambda j,s:"0"*64),patch.object(d.prior,"reset_witness",witness):
                slot=Path(tmp)
                for n in ("plan.json","constants.json","compiled_inventory.json","best_final.json"):(slot/n).write_bytes((old/n).read_bytes())
                ledger=NS(begin=lambda k,r:row["index"],end=lambda i,ok,rep:setattr(ledger,"out",(ok,rep)))
                roles=rec["roles"];modes=["R38","V50_80"]
                review=d.v51_run_eval(api,slot,ledger,row,modes,{m:None for m in modes},rec["policy_pins"],ea,roles)
                self.assertTrue(ledger.out[0]);rep=json.loads(json.dumps(ledger.out[1]))
                self.assertTrue(d.v51_collection_replay(slot,row,rep))
                seeds=[x["seed"] for x in review["rows"]["V50_80"]]
                self.assertEqual(seeds,list(d.COORD_TEST_SEEDS if kind=="matched" else d.V51_POPULATION_SEEDS[0]))
                self.assertEqual(review["tracking"]["V50_80"],11)
                with self.assertRaises(RuntimeError):
                    d.v51_collection_replay(slot,row,dict(rep,roles={"BEST":"R38","FINAL":"R38"}))

def v60_trace(n=8,t=100,drops=(),falls=()):
    m={k:np.zeros((n,t),np.float32) for k in d.V60_TRACE};m["tilt"]+=5.;m["slide"]+=.02
    for i in drops:m["drop"][i,60:]=1
    for i in falls:m["fall"][i,70:]=1
    return m


def v60_small():
    return dict(V60_LANES=8,V60_T=16,V60_CAP=128,V60_ROLLOUTS=2,V60_WARM=1,V60_PASSES=1,V60_MINIBATCHES=2,V60_ATTEMPTS=4,
                V60_VALIDATE_EVERY=1,V60_EVAL_LANES=8,V60_EVAL_T=100,V60_EVAL_CONTROLS=800)


class TrayV60Tests(unittest.TestCase):
    def test_v60_schedule_contract_and_seeds(self):
        rows=d.v60_schedule();c=d.v60_run_contract();json.loads(d.terrain.canonical(c))
        self.assertEqual(len(rows),1+140+14+15)
        self.assertEqual(sum(r["physical_controls"] for r in rows),d.V60_PHYSICAL)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),8960)
        seeds=[d.V60_SEED,d.V60_VAL_SEED,*d.V60_SUITE_SEEDS.values()];self.assertEqual(len(set(seeds)),7)
        self.assertFalse(set(seeds)&{x for q in d.V51_POPULATION_SEEDS for x in q})
        self.assertFalse(c["continuation_authorized"] or c["scientific_acceptance"])
        self.assertEqual(c["parent"]["policy_sha256"],d.V51_RUN_FINAL_SHA)
        self.assertGreater(d.V60_SLOT,Path());self.assertNotEqual(d.V60_SLOT,d.V51_SLOT)

    def test_v60_reward_failures(self):
        f=dict(o=np.zeros((1,70)),rel=np.array([[.01,0,.01]]),tup=np.array([[0,0,1.]]),tv=np.zeros((1,3)),tw=np.zeros((1,3)),
               pads=np.array([[0,0,1.,0,0,1.]]),torso=np.ones(1),h=np.array([.75]),below=np.array([-.01]))
        z=np.zeros((1,29));best=d.v60_reward(np,f,z,z)[0][0];self.assertGreater(best,.1)
        for change,want in ((dict(rel=np.array([[.2,0,.01]])),(True,False)),(dict(h=np.array([.4])),(False,True)),
                            (dict(tup=np.array([[1.,0,0.]])),(True,False)),(dict(below=np.array([.2])),(True,False))):
            r,drop,fall,_,_=d.v60_reward(np,dict(f,**change),z,z)
            self.assertEqual((bool(drop[0]),bool(fall[0])),want);self.assertLess(r[0],-1.)

    def test_v60_shift_and_action(self):
        o=np.random.default_rng(0).normal(size=(3,103)).astype(np.float32);o[0,70:99]=0
        x=d.v60_shift(np,o);same=[*range(27),*range(41,85),*range(99,103)]
        np.testing.assert_array_equal(x[:,same],o[:,same])
        np.testing.assert_allclose(o[:,27:41]-x[:,27:41],np.tile(d.V60_VIEW_DQ,(3,1)),atol=1e-6)
        np.testing.assert_array_equal(x[0,85:99],o[0,85:99])
        np.testing.assert_allclose(o[1:,85:99]-x[1:,85:99],np.tile(d.V60_VIEW_DL,(2,1)),atol=1e-6)
        lo=np.full(29,-.6);hi=np.full(29,.7);q=d.v60_action(np,np.random.default_rng(1).normal(size=(50,29))*9,lo,hi)
        self.assertTrue(np.all(np.abs(q)<=1) and np.all(q[:,:15]>=-.6) and np.all(q[:,:15]<=.7))
        np.testing.assert_allclose(d.v60_action(np,np.zeros((1,29)),lo,hi)[0,15:],np.clip(d.V60_ARM_COMMAND,-1,1),atol=1e-6)

    def test_v60_summary_and_acceptance(self):
        s=d.v60_eval_summary(v60_trace(256,100));self.assertTrue(d.v60_accept(s)["passed"]);self.assertEqual(s["held"],256)
        s=d.v60_eval_summary(v60_trace(256,100,drops=range(20)));self.assertEqual((s["held"],s["tray_drops"]),(236,20))
        self.assertFalse(d.v60_accept(s)["passed"])
        s=d.v60_eval_summary(v60_trace(256,100,falls=range(6)));self.assertEqual(s["robot_falls"],6)
        self.assertTrue(d.v60_accept(s)["checks"]["held"]);self.assertFalse(d.v60_accept(s)["checks"]["robot_fall"])
        # A robot that goes down after losing the tray is a tray drop first.
        self.assertEqual(d.v60_eval_summary(v60_trace(8,100,drops=[1],falls=[1]))["robot_falls"],0)
        s=d.v60_eval_summary(v60_trace(8,100,drops=range(8)));self.assertFalse(d.v60_accept(s)["passed"]);d.v60_score(s)
        a_,b_=(d.v60_eval_summary(v60_trace(8,100,**k)) for k in (dict(drops=[0,1]),dict(falls=[0])))
        self.assertGreater(d.v60_score(a_),d.v60_score(b_))

    def test_v60_learning_rate(self):
        self.assertEqual(d.v60_next_lr(3e-4,[0.],1),d.V60_LR_WARM);self.assertEqual(d.v60_next_lr(3e-4,[0.],d.V60_WARM),d.V60_LR)
        self.assertLess(d.v60_next_lr(3e-5,[.019],9),3e-5);self.assertGreater(d.v60_next_lr(3e-5,[.001],9),3e-5)
        self.assertEqual(d.v60_next_lr(1e-5,[.5],9),d.V60_LR_MIN)

    def test_v60_ledger_checkpoints_review_and_tamper(self):
        with TemporaryDirectory() as tmp, patch.multiple(d,**v60_small()):
            slot=Path(tmp).resolve();led=d.V60Ledger(slot);rows=d.v60_schedule();adam=0;lr=d.V60_LR_WARM
            pins={k:dict(name=f"p{k}",**d.terrain.write(slot/f"p{k}",str(k).encode())) for k in (0,1,2)}
            d.terrain.record(slot/"initial_policy.json",dict(policy=pins[0]))
            for row in rows:
                i=led.begin(row["kind"],row["rollout"])
                if row["kind"]=="rollout":
                    r=row["rollout"];learn=r>d.V60_WARM;kl=[.01,.01] if learn else [0.,0.];nxt=d.v60_next_lr(lr,kl,r)
                    rep=dict(finite=True,kl=kl,updates=2,adam_before=0,learning_rate=lr,next_learning_rate=nxt,actor_changed=learn,stats={});lr=nxt
                else:
                    who=dict(INIT=0,CANDIDATE=row["rollout"],BEST=1,FINAL=2)[row["mode"]];m=v60_trace(drops=[0] if who==2 else [])
                    rep=dict(trace=d.cp_archive.archive(slot,f"v60_eval_{i:04d}.npz",**m),summary=d.v60_eval_summary(m),suite=row["suite"],
                             mode=row["mode"],seed=row["seed"],policy_sha256=pins[who]["sha256"])
                    if row["kind"]=="validation":
                        d.terrain.record(slot/f"snapshot_{who:04d}.json",dict(rollout=who,policy=pins[who],fullstate=pins[who]))
                self.assertTrue(d.v60_collection_replay(slot,row,rep));led.end(i,True,rep)
            q=d.v60_replay_ledger(slot);self.assertTrue(q["complete"]);self.assertEqual(q["optimizer_updates"],4)
            self.assertEqual(q["charged_controls"],sum(r["physical_controls"] for r in rows))
            self.assertEqual([c["rollout"] for c in d.v60_checkpoints(slot)],[1,2])
            rev=d.v60_review_summary(slot);self.assertFalse(rev["continuation_authorized"]);self.assertEqual(set(rev["suites"]),set(d.V60_SUITES))
            path=d.train.evpath(slot,1,"result");old=path.read_bytes();x=json.loads(old);x["report"]["next_learning_rate"]=1e-4
            path.write_bytes(d.terrain.canonical(x))
            with self.assertRaises(RuntimeError):d.v60_replay_ledger(slot)
            path.write_bytes(old);t=slot/"v60_eval_0000.npz";t.write_bytes(t.read_bytes()[:-1]+b"x")
            with self.assertRaises(RuntimeError):d.v60_replay_ledger(slot)

    def test_v60_initial_gate_stops(self):
        with TemporaryDirectory() as tmp, patch.multiple(d,**v60_small()):
            slot=Path(tmp).resolve();row=d.v60_schedule()[0];pin=d.terrain.write(slot/"p",b"x")
            d.terrain.record(slot/"initial_policy.json",dict(policy=pin))
            for i,(m,want) in enumerate(((v60_trace(drops=range(5)),True),(v60_trace(drops=range(7)),False),(v60_trace(falls=[0]),False))):
                (slot/"v60_eval_0000.npz").unlink(missing_ok=True)
                rep=dict(trace=d.cp_archive.archive(slot,"v60_eval_0000.npz",**m),summary=d.v60_eval_summary(m),suite=row["suite"],mode="INIT",
                         seed=row["seed"],policy_sha256=pin["sha256"])
                self.assertEqual(d.v60_collection_replay(slot,row,rep),want)

    def test_consumed_v60_slot_blocks_gpu(self):
        with TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            with patch.object(d,"V60_SLOT",slot),patch.object(d.terrain,"STORAGE",slot), \
                 patch.object(d.rt,"FREE_RESERVE",0),patch.object(d,"v60_admission",return_value=({},b"",{},{})), \
                 patch.object(d.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    d.train.supervise(Path("x"),"h",route=d.v60_route())
                gpu.assert_not_called()

    @unittest.skipUnless(os.getenv("LM51_STAGE2_EVAL"),"exact consumed V5.1-STAGE2 6327-file archive")
    def test_actual_v51_evidence_and_v60_admission(self):
        slot=Path(os.environ["LM51_STAGE2_EVAL"]).resolve();proof,oldraw=d.retained_v51(slot)
        self.assertEqual(proof["parent_checkpoint"]["label"],"V51_100");self.assertEqual(proof["disposition"],"C1_PASS_REVIEW")
        oldplan=json.loads(oldraw);current=dict(head="a"*40,tree="b"*40)
        with patch.object(d,"retained_v51",return_value=(proof,oldraw)),patch.object(d,"source_check",return_value=current):
            def old(hp,hd):return oldplan,b"host",{},{}
            def bad(hp,hd):return dict(oldplan,training_authorized=False),b"host",{},{}
            with patch.object(d,"v51_admission",new=old):plan,_,_,_=d.v60_admission(Path("h"),current["head"])
            self.assertEqual(plan["schema"],d.V60_SCHEMA);json.loads(d.terrain.canonical(plan))
            with patch.object(d,"v51_admission",new=bad),self.assertRaisesRegex(RuntimeError,"V60_PRIOR_V51_PLAN_PIN"):
                d.v60_admission(Path("h"),current["head"])
        for k in ("lm2_scene.xml","lm2_robot.xml"):
            self.assertEqual(d.terrain.sha((slot/k).read_bytes()),plan["geometry"]["files"][k]["sha256"])

    @unittest.skipUnless(os.getenv("LM51_STAGE2_EVAL"),"exact consumed V5.1-STAGE2 6327-file archive")
    def test_v60_model_and_reset_physics(self):
        try:import mujoco
        except Exception:self.skipTest("MuJoCo not installed")
        slot=Path(os.environ["LM51_STAGE2_EVAL"]).resolve();plan=json.loads((slot/"plan.json").read_bytes())
        raw=[(slot/k).read_bytes() for k in ("lm2_scene.xml","lm2_robot.xml")]
        m=d.v60_model(mujoco,*raw);h=d.v60_model(mujoco,*raw,mass=.7,friction=.6)
        self.assertAlmostEqual(m.body_mass[31],.3);self.assertAlmostEqual(h.body_mass[31],.7)
        np.testing.assert_array_equal(m.body_mass[:31],h.body_mass[:31]);self.assertEqual(int((h.pair_friction[:,0]!=m.pair_friction[:,0]).sum()),16)
        pool=d.v60_reset_pool(mujoco,m,plan,1,8);f=d.v60_features(np,np.tile(pool["q"],(8,1)),pool["v"],pool["sen"],d.v60_sensor_map(m),
            np.asarray(plan["geometry"]["base_default_pose"]))
        r,drop,fall,tilt,slide=d.v60_reward(np,f,np.zeros((8,29)),np.zeros((8,29)))
        self.assertFalse(drop.any() or fall.any());self.assertLess(tilt.max(),1.);self.assertLess(slide.max(),.005)
        # Tray starts just above both pads and moves with the robot, not through it.
        data=mujoco.MjData(m);data.qpos[:]=pool["q"];mujoco.mj_forward(m,data);self.assertTrue(all(c.dist>-1e-3 for c in data.contact if m.geom("lm2_empty_tray_geom").id in c.geom))


if __name__=="__main__":unittest.main()
