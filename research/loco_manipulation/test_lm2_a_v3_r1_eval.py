"""Host-only V3-R1 matched eval invariants; real retained archive optional."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import ExitStack
from copy import deepcopy
import unittest
from unittest.mock import patch
import numpy as np

from . import lm2_a_v3_r1_eval as e
from .test_lm2_a_eval import trace, CONSTANTS, DEFAULT
from .test_lm1 import fake_policy, pack
from research.active_recovery import terrain_runtime as terrain

def synth(error_ref=.2,error_candidate=.15,tilt_ref=40.,tilt_candidate=30.,track_candidate=.1):
    rs=[]
    for j in e.schedule():
        is_ref=j["mode"]=="R38"
        t=trace(j,error=error_ref if is_ref else error_candidate,
                tilt=tilt_ref if is_ref else tilt_candidate,tracking=.1 if is_ref else track_candidate)
        rs+=e.reduce_trace(t,j,*CONSTANTS)
    return rs

def synthetic_r38(slot):
    """Real serialized tensors, test-only digests; no production pin weakened."""
    tree=fake_policy()
    full={"training_state":dict(normalizer_params=tree["0"],params=tree["1"],
                               env_steps=9961472,optimizer_state={})}
    p=slot/"policy_009961472.msgpack"; f=slot/"fullstate_009961472.msgpack"
    p.write_bytes(pack(tree));f.write_bytes(pack(full))
    pp=terrain.receipt(p);ff=terrain.receipt(f)
    row=dict(steps=9961472,adam=1520,normalizer_count=e.a.R38_NORMALIZER_COUNT,
             policy=dict(pp,name=p.name),fullstate=dict(ff,name=f.name))
    ledger=dict(slot=str(slot),checkpoints=[{},row],receipts={"fixture":True})
    live=dict(policy=dict(pp,path=str(p)),fullstate=dict(ff,path=str(f)),normalizer_count=e.a.R38_NORMALIZER_COUNT,
              fullstate_policy_exact=True,checkpoint_steps=9961472,tensor_schema_verified=True,
              typed_restore_verified=False,identity=e.rt.identity_fixture(e.rt.policy_schema(p.read_bytes(),
                e.a.R38_NORMALIZER_COUNT),DEFAULT))
    history=dict(m37_root=str(slot/"missing_m37"),parent_config={},parent_reward={},parent_dependencies={},
                 policies=dict(M37=dict(policy=dict(path=str(slot/"missing_m37"/"policy.msgpack"))),R38=live),
                 retained_training=ledger)
    return history,ledger,p,f


def pin_synthetic_r38(stack,history,ledger):
    row=ledger["checkpoints"][1]
    for mod,attr,digest in ((e.rt,"R38_POLICY",row["policy"]["sha256"]),
                            (e.rt,"R38_FULL",row["fullstate"]["sha256"]),
                            (e.a,"R38_POLICY_SHA256",row["policy"]["sha256"]),
                            (e.a,"R38_FULLSTATE_SHA256",row["fullstate"]["sha256"])):
        stack.enter_context(patch.object(mod,attr,digest))
    stack.enter_context(patch.object(terrain,"retained_training",return_value=ledger))
    # If either deprecated live-M37 path is called, regression must fail.
    m37=stack.enter_context(patch.object(e.rt.h,"parent_evidence",side_effect=AssertionError("M37 accessed")))
    old=stack.enter_context(patch.object(e.rt,"checkpoint_inventory",side_effect=AssertionError("M37 inventory accessed")))
    return m37,old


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
             patch.object(e,"historical_held_plan",return_value=(held,host,files,{})):
            plan,raw,actual,_=e.admission(Path(old["lm2_host_path"]),current["head"])
            self.assertNotIn("training",plan)
            self.assertFalse(plan["training_authorized"])
            self.assertFalse(plan["continuation_authorized"])
            self.assertTrue(plan["matched_eval_authorized"])
            self.assertEqual(plan["prior_v3_r1"],ret)
            self.assertEqual(plan["checkpoint_validation"]["M37"],"historical_receipt_only")
            self.assertEqual(raw,host);self.assertEqual(actual,files)
            # Tampering the consumed plan breaks exact historical reconstruction.
            with patch.object(e,"retained_r1",return_value=(ret,dict(old,training_authorized=False))):
                with self.assertRaisesRegex(RuntimeError,"EVAL_R1_HISTORICAL_PLAN"):
                    e.admission(Path(old["lm2_host_path"]),current["head"])

    @unittest.skipUnless(all(os.getenv(k) for k in ("LM2_V2_FIXTURE","LM2_EVAL_FIXTURE",
        "LM2_R2_FIXTURE","LM2_V3_EVAL_PREFLIGHT_FIXTURE")),"historical material archives optional")
    def test_held_plan_from_authentic_archives(self):
        v2slot=Path(os.environ["LM2_V2_FIXTURE"]).resolve()
        evalslot=Path(os.environ["LM2_EVAL_FIXTURE"]).resolve()
        r2slot=Path(os.environ["LM2_R2_FIXTURE"]).resolve()
        _,pp=e.r1.old.retained_preflight(Path(os.environ["LM2_V3_EVAL_PREFLIGHT_FIXTURE"]).resolve())
        v2ret,v2plan=e.v3.retained_v2(v2slot)
        evalret=e.v2.retained_evaluation(evalslot)
        r2ret=e.train.retained_r2(r2slot)
        hist=json.loads((evalslot/"plan.json").read_bytes())
        with patch.object(e.v3,"retained_v2",return_value=(v2ret,v2plan)), \
             patch.object(e.v2,"retained_evaluation",return_value=evalret), \
             patch.object(e.train,"retained_r2",return_value=r2ret), \
             patch.object(e.ev,"SLOT",evalslot), \
             patch.object(e,"historical_eval_material",return_value=(hist,b"host",{},{})), \
             patch.object(e.v2,"host_projection",return_value=pp["projection"]), \
             patch.object(e.v3,"distribution_pins",return_value=pp["distribution_sources"]):
            held,_,_,_=e.historical_held_plan(None)
            self.assertEqual(terrain.sha(terrain.canonical(held)),e.v3.HELD_PLAN_SHA)
            self.assertEqual(terrain.canonical(e.v3.authorize_plan(held,e.r1.old.PREFLIGHT_SOURCE)),
                             terrain.canonical(pp))

    def test_missing_m37_with_real_serialized_r38(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            hist,ledger,p,f=synthetic_r38(Path(d))
            m37,old=pin_synthetic_r38(stack,hist,ledger)
            self.assertFalse(Path(hist["m37_root"]).exists())
            before=deepcopy(hist)
            self.assertEqual(e.validate_r38_inventory(hist,DEFAULT),before)
            self.assertEqual(hist,before)
            m37.assert_not_called();old.assert_not_called()
            # Same-size mutation fails SHA gate, missing live R38 fails path gate.
            raw=p.read_bytes();p.write_bytes(bytes([raw[0]^1])+raw[1:])
            with self.assertRaisesRegex(RuntimeError,"RETAINED_HASH"):
                e.validate_r38_inventory(hist,DEFAULT)
            p.write_bytes(raw);f.unlink()
            with self.assertRaisesRegex(RuntimeError,"RETAINED_PATH"):
                e.validate_r38_inventory(hist,DEFAULT)

    def test_r38_ledger_and_inventory_drift_rejected(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            hist,ledger,p,f=synthetic_r38(Path(d))
            pin_synthetic_r38(stack,hist,ledger)
            tamper=deepcopy(hist);tamper["retained_training"]["checkpoints"][1]["adam"]=1519
            with self.assertRaisesRegex(RuntimeError,"EVAL_R1_R38_LEDGER"):
                e.validate_r38_inventory(tamper,DEFAULT)
            tamper=deepcopy(hist);tamper["policies"]["R38"]["normalizer_count"]+=1
            with self.assertRaisesRegex(RuntimeError,"EVAL_R1_R38_INVENTORY"):
                e.validate_r38_inventory(tamper,DEFAULT)

    def test_historical_eval_material_routes_around_missing_m37(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            root=Path(d);hist,ledger,p,f=synthetic_r38(root)
            m37,old_gate=pin_synthetic_r38(stack,hist,ledger)
            playground=root/"playground";playground.mkdir()
            for rel in (e.lm2.SCENE,e.lm2.ROBOT):
                path=playground/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b"xml")
            mechanics=dict(default_pose=DEFAULT.tolist())
            old=dict(playground_path=str(playground),mechanics=mechanics,checkpoints=hist)
            host=dict(geometry={"fixture":1},retained_confirmation={"confirm":True})
            raw=b"host";files={"xml":b"xml"};boot={"fixture":True};env={"fixture":"yes"}
            r2=dict(mechanics=mechanics,checkpoints=hist,prior_r1={"r1":1},
                    prior_failed_preflight={"failed":1},prior_lm2={"lm2":1},
                    native_bootstrap=boot,geometry=host["geometry"],geometry_delta=0.)
            pre_slot=root/"pre";pre_slot.mkdir()
            (pre_slot/"plan.json").write_bytes(terrain.canonical(r2))
            train_slot=root/"train";train_slot.mkdir()
            (train_slot/"plan.json").write_bytes(terrain.canonical({"train":1}))
            retained={"source":{"head":"test","tree":"test"}}
            mocks=((e.ev,"retained_training",retained),(e.train,"retained_r2",{"r2":1}),
                   (e.pre,"retained_r1",r2["prior_r1"]),(e.pre,"retained_failed_preflight",r2["prior_failed_preflight"]),
                   (e.prior,"retained_prior",r2["prior_lm2"]),(e.prior,"read_lm2_host",(host,raw,files)),
                   (e.prior,"original_receipt",(old,b"original")),(e.abi,"inspect_playground",mechanics),
                   (e.lm2,"retained_confirmation",host["retained_confirmation"]),
                   (e.lm2,"static_plan",({},files)),(e.prior,"geometry_delta",0.),
                   (e.rt,"bootstrap_host",(env,boot)),(e.train,"pin_ppo",None),
                   (e.train,"authorize_plan",{"train":1}))
            for mod,attr,ret in mocks:stack.enter_context(patch.object(mod,attr,return_value=ret))
            stack.enter_context(patch.object(e.pre,"SLOT",pre_slot))
            stack.enter_context(patch.object(e.train,"SLOT",train_slot))
            stack.enter_context(patch.object(e.rt,"git",side_effect=lambda path,*args:
                 "" if args[0]=="status" else e.abi.PLAYGROUND_PIN if path==playground else e.rt.MENAGERIE_PIN))
            plan,actual_raw,actual_files,actual_env=e.historical_eval_material(root/"host_plan.json",retained["source"])
            self.assertEqual(plan["checkpoints"],hist)
            self.assertEqual(plan["schema"],e.ev.SCHEMA)
            self.assertEqual(plan["evaluation"],e.ev.contract())
            self.assertEqual((actual_raw,actual_files,actual_env),(raw,files,env))
            m37.assert_not_called();old_gate.assert_not_called()
            # Changing live mechanics or an authenticated M37 provenance field still blocks.
            with patch.object(e.abi,"inspect_playground",return_value=dict(default_pose=[1]*29)):
                with self.assertRaisesRegex(RuntimeError,"EVAL_MECHANICS"):
                    e.historical_eval_material(root/"host_plan.json",retained["source"])
            altered=deepcopy(r2);altered["checkpoints"]["m37_root"]="different"
            (pre_slot/"plan.json").write_bytes(terrain.canonical(altered))
            with self.assertRaisesRegex(RuntimeError,"EVAL_PARENT"):
                e.historical_eval_material(root/"host_plan.json",retained["source"])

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
