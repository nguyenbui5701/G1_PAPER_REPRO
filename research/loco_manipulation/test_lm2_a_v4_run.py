"""Host regressions for one-use V4 preflight -> C1 pilot; no JAX import."""
import tempfile
import ast
from types import SimpleNamespace
import unittest
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import lm2_a_v4_run as r, lm2_a_v4_fit as f, lm2_a_v4 as v
from . import lm2_a_train as train, lm2_a_v3_r1_control as kl
from . import lm2_a_v3_fit as orig
from .test_lm2_a_v4 import fixture
from research.active_recovery import terrain_runtime as terrain

def metrics():
    return dict(anchor_loss=.4,dynamic_loss=.3,retention_loss=0.,anchor_rows=768.,
        dynamic_rows=31744.,valid_rows=32768.,aux_total=.25,ppo_loss=.2,combined_loss=.45,
        dynamic_left=.3,dynamic_right=.3,diagnostic_approx_kl=1e-6,diagnostic_clip_fraction=0.)

def good_probe():
    return dict(metrics=metrics(),grad_norm=2.,finite=True,actor_norms=[1.,2.,3.,0.,2.],
        dynamic_cosines=[-.2,.8,1.,0.,.6],gradient_reconstruction_error=1e-6,
        finite_components=True,adam=0,normalizer_count=v.a.R38_NORMALIZER_COUNT,
        gae=dict(values=[[.25,1.,1.49]],advantages=[[0.,.75,1.24]],
            priority=dict(done=[True,True,False],truncation=[True,False,False],discount=[0.,0.,1.])))

def traces(n=4,t=64):
    m={k:np.ones((n,t),np.float32) for k in f.AUDIT_KEYS}
    for key in ("lm2_terminal","lm2_pose_seed","lm2_command_id","truncation","lm2_native_reward",
                "lm2_torque","lm2_left_error","lm2_right_error","lm2_left_tilt","lm2_right_tilt",*f.DIAG):
        m[key].fill(0.)
    for c in range(t):
        raw,parts,tele=fixture(0,0,clock=c,prev=c)
        for k,z in raw.items():m["lm2_v4_raw_"+k][:,c]=z
        for k,z in parts.items():m["lm2_v4_reward_"+k][:,c]=z
        for k,z in tele.items():m["lm2_v4_"+k][:,c]=z
        m["lm2_delta"][:,c]=sum(parts.values());m["reward"][:,c]=sum(parts.values())
    m["truncation"][:,-1]=1.;m["discount"][:,-1]=0.
    return m

class RunTests(unittest.TestCase):
    def test_budget_and_order(self):
        rows=r.schedule()
        self.assertEqual(len(rows),104)
        self.assertEqual(sum(x["physical_controls"] for x in rows),1311232)
        self.assertEqual(sum(x["optimizer_attempts"] for x in rows),96)
        self.assertEqual([x["kind"] for x in rows[:4]],["lifecycle","preflight","eval","collect"])
        self.assertFalse(v.NATIVE_GO)
        self.assertFalse(r.contract()["matched_eval_authorized"])
    def test_probe_rejects_bad_components(self):
        self.assertTrue(f.probe_ok(good_probe()))
        for key,val in (("finite",False),("adam",1),("actor_norms",[1,2,0,0,2]),
                        ("dynamic_cosines",[0,1,1,0,-.1]),("gradient_reconstruction_error",.1)):
            p=good_probe();p[key]=val;self.assertFalse(f.probe_ok(p))
        p=good_probe();p["metrics"]["retention_loss"]=.1;self.assertFalse(f.probe_ok(p))
        p=good_probe();p["gae"]["advantages"][0][0]=.5;self.assertFalse(f.probe_ok(p))
    def test_actual_timeout_trace(self):
        m=traces();bd=np.ones((4,64),np.uint8)
        good,summary,physical=f.reduce(m,"lifecycle",bd)
        self.assertTrue(good);self.assertEqual(summary["truncations"],4)
        self.assertEqual(physical["max_streak"],64)
        m["truncation"][:,-1]=0.
        self.assertFalse(f.reduce(m,"lifecycle",bd)[0])
    def test_trace_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);m=traces();bd=np.ones((4,64),np.uint8)
            good,summary,physical=f.reduce(m,"lifecycle",bd);self.assertTrue(good)
            pins=[orig.archive(slot,f"trace_0000_{i:02d}.npz",**{k:m[k] for k in keys}) for i,keys in enumerate(f.GROUPS)]
            report=dict(pins=pins,boundary=orig.archive(slot,"boundary_0000.npz",boundary=bd),
                        summary=summary,physical=physical,finite=True,reward_identity=True,init_ok=True)
            self.assertTrue(f.replay_collection(slot,r.schedule()[0],report))
            (slot/pins[0]["name"]).write_bytes(b"bad")
            with self.assertRaises(RuntimeError):f.replay_collection(slot,r.schedule()[0],report)
    def test_failed_preflight_refuses_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);l=r.Ledger(slot);i=l.begin("lifecycle",0);l.end(i,True,{})
            i=l.begin("preflight",0);l.end(i,False,{})
            with self.assertRaises(RuntimeError):l.begin("eval",0)
            with patch.object(f,"replay_collection",side_effect=[True,False]):
                result=r.replay_ledger(slot)
            self.assertEqual(result["charged_controls"],262400)
            self.assertEqual(result["optimizer_updates"],0)
            self.assertEqual(result["training_transitions"],0)
    def test_open_preflight_charged(self):
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);l=r.Ledger(slot);i=l.begin("lifecycle",0);l.end(i,True,{})
            l.begin("preflight",0)
            with patch.object(f,"replay_collection",return_value=True):result=r.replay_ledger(slot)
            self.assertEqual(result["charged_controls"],262400);self.assertFalse(result["complete"])
    def test_conditional_receipt_gate(self):
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);l=r.Ledger(slot)
            for kind in ("lifecycle","preflight"):i=l.begin(kind,0);l.end(i,True,{})
            l.begin("eval",0)
            with patch.object(f,"replay_collection",return_value=True):
                with self.assertRaises(FileNotFoundError):r.replay_ledger(slot)
                terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                    receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)]))
                got=r.replay_ledger(slot)
            self.assertEqual(got["charged_controls"],262528);self.assertEqual(got["optimizer_updates"],0)
    def test_soft_and_hard_gate_use_v4_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d);l=r.Ledger(slot)
            for kind,rollout in (("lifecycle",0),("preflight",0),("eval",0),("collect",1)):
                i=l.begin(kind,rollout);l.end(i,True,{})
            terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
                receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)]))
            m=metrics();m["diagnostic_approx_kl"]=.025
            lr=l.soft_stop(m,2.,True,kl.INITIAL_LR)
            self.assertEqual(lr,kl.INITIAL_LR*.5);self.assertEqual(l.rows[l.index]["kind"],"collect")
            i=l.begin("collect",2);l.end(i,True,{})
            m["diagnostic_approx_kl"]=.04;l.hard_stop(m,2.,True,lr)
            with patch.object(f,"replay_collection",return_value=True):got=r.replay_ledger(slot)
            self.assertEqual(got["hard_gradient_stop"],"HARD_KL");self.assertEqual(got["optimizer_updates"],0)
            self.assertEqual(got["skipped_optimizer_slots"],24)
    @unittest.skipUnless(os.environ.get("LM2_V4_EVAL_FIXTURE"),"retained eval optional")
    def test_owner_held_receipt(self):
        previous,evidence=v.retained_eval(Path(os.environ["LM2_V4_EVAL_FIXTURE"]).resolve())
        held=dict(source=dict(head=r.PARENT,tree=r.TREE),contract=v.contract(),prior_evaluation=evidence,
            arm_target_action=v.obj.target_action(previous["geometry"]).tolist(),
            collector_sha256="da9fdbc3fb73c216e21c4bdf1fb6ac15f581a0595702117e66175422d5b58539",
            checkpoint_validation=previous["checkpoint_validation"],status="HOST_V4_DESIGN_PLAN_COMPLETE",
            native_controls=0,optimizer_updates=0)
        self.assertEqual(terrain.sha(terrain.canonical(held)),r.HELD_SHA)
    def test_fit_authority_json_roundtrip(self):
        plan=dict(training=json.loads(terrain.canonical(r.contract())),
                  training_authorized=True,runtime_authorized=True,matched_eval_authorized=False)
        self.assertNotEqual(plan["training"],r.contract())
        with patch.object(f.rt,"NATIVE_AUTHORIZED",True):
            f.fit_authority(plan,r.contract())
            for key,value in (("training_authorized",False),("runtime_authorized",False),
                              ("matched_eval_authorized",True),("training_authorized",1)):
                with self.assertRaisesRegex(RuntimeError,"V4_FIT_AUTH"):
                    f.fit_authority(dict(plan,**{key:value}),r.contract())
            plan["training"]["curriculum"][0]["probabilities"][0]=.99
            with self.assertRaisesRegex(RuntimeError,"V4_FIT_AUTH"):f.fit_authority(plan,r.contract())
        with patch.object(f.rt,"NATIVE_AUTHORIZED",False):
            with self.assertRaisesRegex(RuntimeError,"V4_FIT_AUTH"):
                f.fit_authority(dict(plan,training=r.contract()),r.contract())

    @unittest.skipUnless(os.environ.get("LM2_V4_FAILED_FIXTURE"),"retained failure optional")
    def test_actual_failed_plan_reaches_typed_restore(self):
        slot=Path(os.environ["LM2_V4_FAILED_FIXTURE"]).resolve()
        raw,evidence=r.retained_failure(slot);plan=json.loads(raw)
        self.assertEqual(evidence["ledger"]["charged_controls"],0)
        self.assertEqual(evidence["ledger"]["optimizer_updates"],0)
        # Enter the real fit function, stop before any native work.
        with patch.object(f.rt,"NATIVE_AUTHORIZED",True),patch.object(f.pre,"typed_parent",side_effect=RuntimeError("TYPED_RESTORE_REACHED")):
            fake={"jax":type("J",(),{"device_get":None})(),"jp":None,"optax":None}
            with self.assertRaisesRegex(RuntimeError,"TYPED_RESTORE_REACHED"):f.fit(fake,plan,slot,None)
        with tempfile.TemporaryDirectory() as d:
            copy=Path(d,"failed");shutil.copytree(slot,copy)
            (copy/"worker.log").write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError,"V4_R1_RETAINED_MANIFEST"):r.retained_failure(copy)
        self.assertNotEqual(r.SLOT,r.FAILED_SLOT)

    @unittest.skipUnless(os.environ.get("LM2_V4_FAILED_FIXTURE") and os.environ.get("LM2_V4_EVAL_FIXTURE") and os.environ.get("LM2_V4_R1_FAILED_FIXTURE"),
                         "retained failure and eval optional")
    def test_retry_admission_reconstructs_original_plan(self):
        slot=Path(os.environ["LM2_V4_FAILED_FIXTURE"]).resolve()
        old_raw,evidence=r.retained_failure(slot);prior=json.loads(old_raw)
        r1_slot=Path(os.environ["LM2_V4_R1_FAILED_FIXTURE"]).resolve()
        r1_raw,r1_evidence=r.retained_r1_failure(r1_slot)
        previous,ev=v.retained_eval(Path(os.environ["LM2_V4_EVAL_FIXTURE"]).resolve())
        held=dict(source=dict(head=r.PARENT,tree=r.TREE),contract=v.contract(),prior_evaluation=ev,
            arm_target_action=v.obj.target_action(previous["geometry"]).tolist(),
            collector_sha256=prior["collector_sha256"],checkpoint_validation=previous["checkpoint_validation"],
            status="HOST_V4_DESIGN_PLAN_COMPLETE",native_controls=0,optimizer_updates=0)
        def held_stub(path,head):return held
        source=dict(head="new",tree="newtree")
        with patch.object(r,"source_check",return_value=source),patch.object(r,"FAILED_SLOT",slot),patch.object(r,"R1_FAILED_SLOT",r1_slot), \
             patch.object(v,"admission",held_stub),patch.object(v,"retained_eval",return_value=(previous,ev)), \
             patch.object(r.old,"retained_r1",return_value=({},prior)), \
             patch.object(r.old,"historical_r1",return_value=(b"host",{},{})):
            plan,_,_,_=r.admission(Path("host"),source["head"])
            self.assertEqual(plan.pop("prior_zero_charge_failure_r1"),r1_evidence)
            self.assertEqual(terrain.canonical(dict(plan,source=r.R1_FAILED_SOURCE)),r1_raw)
            self.assertEqual(plan.pop("prior_zero_charge_failure"),evidence)
            self.assertEqual(terrain.canonical(dict(plan,source=r.FAILED_SOURCE)),old_raw)
            prior["ctrl_dt"]=.03
            with self.assertRaisesRegex(RuntimeError,"V4_R1_FAILED_PLAN_REPLAY"):
                r.admission(Path("host"),source["head"])

    def test_native_constructor_and_curriculum_horizons_separated(self):
        # Execute the precise source guard that actually failed in R1, not a
        # recreated approximation. No import of native legacy module.
        tree=ast.parse((f.rt.ROOT/"m463_coverage_env.py").read_text())
        guard=[n for n in ast.walk(tree) if isinstance(n,ast.If) and
               any(isinstance(x,ast.Constant) and x.value=="PTR_R12_RED_ENV_CONTRACT" for x in ast.walk(n))]
        exact=[n for n in guard if any(isinstance(x,ast.Raise) for x in n.body)]
        self.assertEqual(len(exact),1)
        code=compile(ast.Module(body=exact,type_ignores=[]),"<actual R38 constructor guard>","exec")
        def check(cfg):
            env=dict(r12_red_timing=True,r12=True,stage="easy_repeat_support",h4_arm="control",
                     h4red=False,r11=False,ffe=False,ffe2=False,h1_m1=False,h1_m2=False,h3_m1=False,
                     h4cc_arm=None,h4m6_arm=None,h4m6_tech_capture=False,h4m8_common=False,config=cfg)
            exec(code,env)
        def cfg(horizon):
            return SimpleNamespace(episode_length=horizon,push_config=SimpleNamespace(enable=True),
                reward_config=SimpleNamespace(scales=[0]*24),action_scale=.5)
        with self.assertRaisesRegex(ValueError,"PTR_R12_RED_ENV_CONTRACT"):check(cfg(64))
        # These lightweight stand-ins are cloned through the same actual V4
        # namespace mechanism, and assert the globals observed by each tier.
        def builder(root,config,geometry,*,reward_profile=None,reset_kind="mixed",fixed_command=None):
            check(config)
            assert a.HORIZON==1000 and not config.push_config.enable
            assert reward_profile==a.REWARD_PROFILE_HELD
            assert np.array_equal(a.curriculum_command(np,.8),np.zeros(3))
            return type("Native",(),{"_config":config})()
        def wrapper(jax,xp,env,*,episode_length=1000,action_repeat=1,randomization_fn=None):
            assert a.HORIZON==episode_length==64 and env._config.episode_length==1000
            return episode_length
        with patch.object(f.rt,"NATIVE_AUTHORIZED",True),patch.object(f.b,"build",builder),patch.object(f.b,"wrap_environment",wrapper):
            config=cfg(1000)
            native,env,ns=f.bound_environment({"jax":None,"jp":np},config,{})
            self.assertEqual(env,64);self.assertEqual(native._config.episode_length,1000)
            self.assertEqual(ns["a"].HORIZON,64)
            with self.assertRaisesRegex(RuntimeError,"V4_R2_HORIZON_CONTRACT"):
                f.bound_environment({"jax":None,"jp":np},cfg(64),{})
        self.assertEqual(f.a.HORIZON,1000)
        self.assertFalse(v.NATIVE_GO)

    @unittest.skipUnless(os.environ.get("LM2_V4_R1_FAILED_FIXTURE"),"retained R1 failure optional")
    def test_actual_r1_failure_zero_charge_and_tamper(self):
        slot=Path(os.environ["LM2_V4_R1_FAILED_FIXTURE"]).resolve()
        raw,evidence=r.retained_r1_failure(slot)
        self.assertEqual(evidence["ledger"]["charged_controls"],0)
        self.assertEqual(evidence["ledger"]["optimizer_updates"],0)
        self.assertEqual(json.loads(raw)["source"],r.R1_FAILED_SOURCE)
        self.assertNotEqual(r.SLOT,r.R1_FAILED_SLOT)
        with tempfile.TemporaryDirectory() as d:
            copy=Path(d,"failed");shutil.copytree(slot,copy)
            (copy/"event_0000_dispatch.json").write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError,"V4_R2_RETAINED_FILES"):r.retained_r1_failure(copy)

    def test_v4_projection_held_source_not_mutated(self):
        self.assertFalse(v.NATIVE_GO)
        self.assertEqual(v.stage("C1")["horizon"],64)
        self.assertEqual(len(f.AUDIT_KEYS),len(set(f.AUDIT_KEYS)))
        self.assertEqual(sum(map(len,f.GROUPS)),len(f.AUDIT_KEYS))
if __name__=="__main__":unittest.main()
