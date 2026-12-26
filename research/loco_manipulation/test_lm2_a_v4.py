"""CPU-only regression; no native imports or updates."""
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from . import lm2_a_v4 as v
from . import lm2_a_binding as b
from .test_lm2_a_integration import fake_jax, FakeEpisode, Wrap

def fixture(error=.20,tilt=40.,q=None,clock=1.,prev=0.,terminal=False,reset=False):
    s=v.stage("C1")
    if q is None:q=np.zeros(36)
    return v.reward_terms(np,s,np.full(2,error),np.full(2,math.radians(tilt)),np.array(error),np.array(error),
        q,np.zeros(35),np.zeros(29),np.zeros(29),np.zeros(29),np.array(1.),np.array(0.),
        np.array(prev),np.array(clock),np.array(terminal),reset=reset)

class V4Tests(unittest.TestCase):
    def test_reward_cap_and_terminal(self):
        raw,parts,t=fixture(0,0,clock=12,prev=10)
        self.assertAlmostEqual(sum(parts.values()),.06)
        self.assertEqual(t["streak"],11)
        self.assertEqual(sum(fixture(0,0,terminal=True)[1].values()),0)
        self.assertEqual(sum(fixture(0,0,reset=True)[1].values()),0)
    def test_dense_order_and_posture_not_dominant(self):
        worse=fixture(.23,50)
        better=fixture(.15,30)
        best=fixture(.05,10)
        self.assertLess(sum(worse[1].values()),sum(better[1].values()))
        self.assertLess(sum(better[1].values()),sum(best[1].values()))
        self.assertLess(v.WEIGHTS["posture"],v.WEIGHTS["position"])
        eps=1e-5
        self.assertGreater((v.dense(np,.23-eps,.20)-v.dense(np,.23+eps,.20))/(2*eps),1.)
    def test_hold_boundaries_and_reacquisition(self):
        self.assertEqual(fixture(0,0,clock=0,prev=99)[2]["streak"],1)
        self.assertEqual(fixture(.20,20,clock=10,prev=9)[2]["streak"],0)
        self.assertEqual(fixture(0,0,clock=10,prev=0)[2]["streak"],1)
        self.assertEqual(fixture(0,0,clock=10,prev=9,terminal=True)[2]["streak"],0)
    def test_one_bad_hand(self):
        def run(e):
            return v.reward_terms(np,v.stage("C1"),np.array(e),np.zeros(2),
                                  np.array(0.),np.array(0.),np.zeros(36),np.zeros(35),np.zeros(29),
                                  np.zeros(29),np.zeros(29),np.array(1.),np.array(0.),
                                  np.array(0.),np.array(4.),np.array(False))[0]
        self.assertLess(run([0.,.4])["bilateral"],run([.14,.14])["bilateral"])
        self.assertLess(run([0.,.4])["bilateral"],run([0.,.4])["position"])
    def test_penalties_and_first_action(self):
        def run(clock):
            return v.reward_terms(np,v.stage("C1"),np.zeros(2),np.zeros(2),np.array(0.),np.array(0.),
              np.zeros(36),np.ones(35),np.zeros(29),np.ones(29),np.zeros(29),
              np.array(1.),np.array(.2),np.array(0.),np.array(clock),np.array(False))
        self.assertEqual(run(0)[0]["arm_target_rate"],0.)
        raw,p,_=run(1)
        self.assertAlmostEqual(raw["arm_target_rate"],3.5)
        self.assertAlmostEqual(raw["arm_velocity"],14)
        self.assertAlmostEqual(p["torque"],-.05*.02*.2)
        self.assertAlmostEqual(p["arm_target_rate"],-.05*.02*3.5)
    def test_batched_shape_and_nan(self):
        with self.assertRaisesRegex(RuntimeError,"V4_REWARD_SHAPE"):fixture(q=np.zeros(35))
        self.assertTrue(np.isnan(fixture(error=np.nan)[0]["position"]))
    def test_dynamic_loss_distinct_from_anchor(self):
        anc=np.zeros((2,29));pose=np.array([1.,0.]);student=np.zeros((2,3,29))
        teacher=student.copy();target=np.full(14,.2)
        valid=np.ones((2,3),bool);clock=np.array([[0,1,2],[0,1,2]])
        base=v.aux_loss(np,anc,pose,student,valid,clock,teacher,target)
        student[1,1:,15:]=target
        change=v.aux_loss(np,anc,pose,student,valid,clock,teacher,target)
        self.assertEqual(base["anchor_loss"],change["anchor_loss"])
        self.assertLess(change["dynamic_loss"],base["dynamic_loss"])
        self.assertEqual(change["dynamic_rows"],4)
        self.assertEqual(change["retention_loss"],0)
        student[:,0,15:]=1
        self.assertEqual(v.aux_loss(np,anc,pose,student,valid,clock,teacher,target)["dynamic_loss"],change["dynamic_loss"])
        student[...,:15]=.05
        self.assertAlmostEqual(v.aux_loss(np,anc,pose,student,valid,clock,teacher,target)["retention_loss"],.0025)
    def test_dynamic_gradient_finite_difference(self):
        x=np.zeros((1,3,29));clock=np.array([[0,1,2]]);teacher=x.copy()
        def fun(y):
            return v.aux_loss(np,np.zeros((2,29)),np.array([1.,0.]),y,np.ones((1,3),bool),
                              clock,teacher,np.full(14,.2))["dynamic_loss"]
        eps=1e-5
        for i,j in ((0,15),(1,0),(1,15),(2,22)):
            y=x.copy();z=x.copy();y[0,i,j]+=eps;z[0,i,j]-=eps
            grad=(fun(y)-fun(z))/(2*eps)
            if i==0 or j<15:self.assertEqual(grad,0.)
            else:self.assertLess(grad,0.)
    def test_curriculum_probabilities_and_reset(self):
        for s in v.STAGES:
            self.assertAlmostEqual(sum(s["probabilities"]),1.)
            u=(np.arange(10000)+.5)/10000
            counts=[0]*4
            for x in u:
                cmd=v.command(s,np,x)
                counts[next(i for i,c in enumerate(v.a.COMMANDS) if np.allclose(cmd,c))]+=1
            np.testing.assert_array_equal(counts,np.array(s["probabilities"])*len(u))
            q=np.arange(36.);vel=np.ones(35);ik=np.zeros(29)
            q1,v1,seed=v.choose_reset(s,np,q,vel,ik,.01)
            self.assertTrue(seed);np.testing.assert_array_equal(q1[:7],q[:7])
            np.testing.assert_array_equal(q1[7:],ik);np.testing.assert_array_equal(v1,0)
            q1,v1,seed=v.choose_reset(s,np,q,vel,ik,.99)
            self.assertFalse(seed);np.testing.assert_array_equal(q1,q)
    def test_stage_timeouts_and_wrapper_reset(self):
        s=v.stage("C1")
        m=v.masks(s,np,np.array([False,True,False]),np.array([64,64,63]))
        np.testing.assert_array_equal(m["truncation"],[1,0,0])
        np.testing.assert_array_equal(m["done"],[1,1,0])
        np.testing.assert_array_equal(m["discount"],[0,0,1])
        class Short(FakeEpisode):
            def reset(self,rng):
                x=super().reset(rng)
                return x.replace(info={**x.info,**{k:np.zeros(len(rng)) for k in v.FIELDS}})
            def step(self,x,u):
                y=super().step(x,u)
                timeout=y.info["steps"]>=64;term=y.info["lm2_terminal"]==1
                return y.replace(done=(timeout|term).astype(float),
                    info={**y.info,"truncation":(timeout&~term).astype(float),"lm2_v4_streak":np.full(len(u),9.)})
        env=v.binding_namespace("C1")["wrapper_type"](fake_jax,np,Wrap)(Short())
        x=env.reset(np.arange(4).reshape(2,2))
        x=x.replace(info=dict(x.info,steps=np.array([63.,20.])))
        y=env.step(x,np.zeros((2,1)))
        np.testing.assert_array_equal(y.info["lm2_v4_streak"],[9,9])
        np.testing.assert_array_equal(y.done,[1,0])
        env.step(y,np.zeros((2,1)))
        np.testing.assert_array_equal(env.env.pre.info["lm2_v4_streak"],[0,9])
        self.assertEqual(b.a.HORIZON,1000)
    def test_held_binding_and_collector(self):
        ns=v.binding_namespace("C1")
        with self.assertRaisesRegex(RuntimeError,"V4_NATIVE_PREFLIGHT"):ns["build"](None,None,None)
        self.assertEqual(ns["a"].HORIZON,64)
        block="    data = acting.generate(extra_fields=('truncation',),)\n"
        with patch.object(v.c,"source_block",return_value=block):
            src=v.collector_source(b"fixture")
        self.assertIn("lm2_v4_preclock",src)
        self.assertNotIn("lm2_v2_reward_",src)
        self.assertFalse(v.contract()["runtime_authorized"])
        self.assertFalse(v.contract()["evaluation"]["runtime_authorized"])
        self.assertEqual(v.contract()["parent"]["policy_sha256"],v.a.R38_POLICY_SHA256)
    def test_reward_audit_tamper(self):
        raw,parts,tele=fixture(0,0,clock=1,prev=0)
        extra={**{"lm2_v4_raw_"+k:val for k,val in raw.items()},
               **{"lm2_v4_reward_"+k:val for k,val in parts.items()},
               **{"lm2_v4_"+k:val for k,val in tele.items()},
               "lm2_terminal":np.array(0),"lm2_valid":np.array(1),
               "lm2_left_error":np.array(0.),"lm2_right_error":np.array(0.),
               "lm2_left_tilt":np.array(0.),"lm2_right_tilt":np.array(0.),
               "lm2_orientation":np.array(1.),"lm2_torque":np.array(0.),
               "lm2_native_reward":np.array(.04),"lm2_delta":np.array(sum(parts.values()))}
        reward=extra["lm2_native_reward"]+extra["lm2_delta"]
        self.assertTrue(v.reward_audit(v.stage("C1"),np,extra,reward))
        self.assertFalse(v.reward_audit(v.stage("C1"),np,dict(extra,lm2_v4_streak=np.array(8)),reward))
        self.assertFalse(v.reward_audit(v.stage("C1"),np,dict(extra,lm2_v4_reward_position=np.array(9.)),reward))
        self.assertFalse(v.reward_audit(v.stage("C1"),np,dict(extra,lm2_valid=np.array(0)),reward))
    def test_binding_replaces_reward_once_keeps_old_gate(self):
        from .test_lm2_a_integration import State
        target=np.array([[.30,.115,.12],[.30,-.115,.12]])
        e=SimpleNamespace(_lm2_wrist=np.array([1,2]),_lm2_pelvis=0,
                          _lm2_pad_top=np.zeros(3),_lm2_targets=target,_lm2_pose=np.zeros(29))
        data=SimpleNamespace(xpos=np.vstack([np.zeros(3),target]),xmat=np.tile(np.eye(3),(3,1,1)),
                             qpos=np.zeros(36),qvel=np.zeros(35))
        info=dict(lm2_native_reward=np.array(.04),lm2_delta=np.array(.02),lm2_left_error=np.array(0.),
                  lm2_right_error=np.array(0.),lm2_left_tilt=np.array(0.),lm2_right_tilt=np.array(0.),
                  lm2_orientation=np.array(1.),lm2_torque=np.array(0.),lm2_terminal=np.array(0.),
                  lm2_valid=np.array(0.),lm2_finite=np.array(1.),lm2_v4_streak=np.array(0.),
                  last_act=np.zeros(29),last_last_act=np.zeros(29),
                  lm2_v2_reward_position=np.array(.02))
        post=State(data,{},np.array(.06),np.array(0.),dict(info),info)
        with patch.object(b,"fields",return_value=post) as orig,patch.object(b,"finite_tree",return_value=True):
            got=v.private_fields(v.stage("C1"),fake_jax,np,e,post,action=np.zeros(29),source_clock=0)
            orig.assert_called_once()
            self.assertEqual(got.info["lm2_valid"],0)
            self.assertAlmostEqual(got.reward,.04+got.info["lm2_delta"])
            self.assertEqual(got.info["lm2_v4_streak"],1)
            self.assertNotIn("lm2_v2_reward_position",got.info)
            reset=v.private_fields(v.stage("C1"),fake_jax,np,e,post)
            self.assertEqual(reset.info["lm2_delta"],0)
            self.assertEqual(reset.info["lm2_v4_streak"],0)
    def test_objective_routes_batched_observations(self):
        aobs=np.zeros((2,3));obs=np.ones((2,3,3))
        seen=[]
        def apply(norm,p,observation):
            seen.append((norm,observation.shape))
            out=np.zeros(observation.shape[:-1]+(58,))
            out[...,15:29]=p*observation[...,0,None]
            return out
        dist=SimpleNamespace(mode=lambda z:np.tanh(z[...,:29]),
                             log_prob=lambda z,action:np.zeros(z.shape[:-1]))
        nets=SimpleNamespace(policy_network=SimpleNamespace(apply=apply),
                             parametric_action_distribution=dist)
        api=dict(jax=SimpleNamespace(lax=SimpleNamespace(stop_gradient=lambda x:x)),jp=np)
        batch=SimpleNamespace(observation=obs,reward=np.zeros((2,3)),
                  extras=dict(state_extras=dict(lm2_valid=np.ones((2,3)),lm2_v4_preclock=np.array([[0,1,2],[0,1,2]])),
                             policy_extras=dict(raw_action=np.zeros((2,3,29)),log_prob=np.zeros((2,3)))))
        params=SimpleNamespace(policy=.1)
        full,met=v.objective(api,nets,lambda *args:(np.array(.2),{}),params,"student",batch,aobs,
                             np.ones(2),np.full(14,.2),None,"teacher",0.)
        self.assertAlmostEqual(full,.2+met["aux_total"])
        self.assertEqual(met["dynamic_rows"],4)
        self.assertIn(("teacher",(2,3,3)),seen)
        self.assertIn(("student",(2,3)),seen)
    def test_gradient_guard(self):
        m=dict(anchor_loss=.25,dynamic_loss=.25,retention_loss=.01,
               anchor_rows=768.,dynamic_rows=30720.,valid_rows=32768.,
               dynamic_left=.25,dynamic_right=.25,ppo_loss=.5,
               diagnostic_approx_kl=.005,diagnostic_clip_fraction=.2)
        m["aux_total"]=sum(w*m[k+"_loss"] for k,w in v.LOSS_WEIGHTS.items())
        m["combined_loss"]=m["ppo_loss"]+m["aux_total"]
        self.assertEqual(v.gradient_admission(m,1.,True,v.kl.INITIAL_LR)[0],"UPDATE")
        for value,what in ((.025,"SOFT_STOP"),(.031,"HARD_KL")):
            self.assertEqual(v.gradient_admission(dict(m,diagnostic_approx_kl=value),1.,True,v.kl.INITIAL_LR)[0],what)
        self.assertEqual(v.gradient_admission(dict(m,dynamic_rows=0.),1.,True,v.kl.INITIAL_LR)[0],"HARD_INVALID")
    def test_curriculum_review_ignores_seed_success(self):
        s=v.stage("C1");rows=[]
        for kind in ("pose","nominal"):
            for _ in range(4):
                rows.append(dict(command_id=0,reset_kind=kind,survived=True,tracking_pass=True,
                                 error_m=np.full((64,2),.02),tilt_rad=np.zeros((64,2))))
        self.assertTrue(v.occupancy_review(s,rows)["review_ready"])
        self.assertFalse(v.occupancy_review(s,rows)["next_stage_authorized"])
        for r in rows:r["error_m"][32:]=.25
        self.assertFalse(v.occupancy_review(s,rows)["review_ready"])
        self.assertFalse(v.occupancy_review(s,[])["review_ready"])
    @unittest.skipUnless(os.environ.get("LM2_V4_EVAL_FIXTURE"),"retained V3-R1 matched slot optional")
    def test_real_evidence(self):
        _,evidence=v.retained_eval(Path(os.environ["LM2_V4_EVAL_FIXTURE"]).resolve())
        self.assertEqual(evidence["ledger"]["valid_controls"],48000)
        self.assertEqual(evidence["summary"]["tracking_pass"],47)
        self.assertEqual(evidence["summary"]["holder_pass"],0)

    @unittest.skipUnless(os.environ.get("LM2_V4_EVAL_FIXTURE") and os.environ.get("LM2_V3_R1_EVAL_FIXTURE"),
                         "matched and R1 pilot archives optional")
    def test_host_plan_reuses_real_retained_materials(self):
        slot=Path(os.environ["LM2_V4_EVAL_FIXTURE"]).resolve()
        r1slot=Path(os.environ["LM2_V3_R1_EVAL_FIXTURE"]).resolve()
        archived,ev=v.retained_eval(slot)
        prior=json.loads((r1slot/"plan.json").read_bytes())
        ret=archived["prior_v3_r1"]
        raw=(slot/"host_plan.json").read_bytes()
        files={k:(slot/k).read_bytes() for k in ("lm2_scene.xml","lm2_robot.xml")}
        real_read=Path.read_bytes
        train=Path(archived["native_bootstrap"]["origins"]["brax"]["path"]).parent/"training/agents/ppo/train.py"
        def read(path):
            return b"pinned mock Brax source" if path==train else real_read(path)
        with patch.object(v,"source_check",return_value={"head":"test","tree":"test"}), \
             patch.object(v,"retained_eval",return_value=(archived,ev)), \
             patch.object(v.old,"SLOT",slot), \
             patch.object(v.old,"retained_r1",return_value=(ret,prior)), \
             patch.object(v.old,"historical_r1",return_value=(raw,files,{})), \
             patch.object(Path,"read_bytes",read), \
             patch.object(v,"collector_source",return_value="mock verified projection"):
            plan=v.admission(Path(archived["lm2_host_path"]),"test")
            self.assertEqual(plan["status"],"HOST_V4_DESIGN_PLAN_COMPLETE")
            self.assertEqual(plan["native_controls"],0)
            self.assertEqual(plan["contract"]["parent"]["policy_sha256"],v.a.R38_POLICY_SHA256)
            self.assertEqual(plan["checkpoint_validation"]["M37"],"historical_receipt_only")
            with patch.object(v.old,"retained_r1",return_value=(ret,dict(prior,ctrl_dt=.03))):
                with self.assertRaisesRegex(RuntimeError,"V4_HISTORICAL_MATERIAL"):
                    v.admission(Path(archived["lm2_host_path"]),"test")

if __name__=="__main__":unittest.main()
