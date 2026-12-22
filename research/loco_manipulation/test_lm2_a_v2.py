"""CPU-only source/budget, prior evidence and V2 telemetry/ledger replay."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from . import lm2_a_v2 as v, lm2_a_train as t, lm2_a_ppo as p, lm2_a_contract as a
from . import lm2_a_preflight as pre
from . import test_lm2_a_train as prior_tests
from research.active_recovery import terrain_runtime as terrain


def fixture(n,h):
    raw={k:np.zeros((n,h),np.float32) for k in v.RAW_KEYS}
    for k in ("lm2_position","lm2_orientation","lm2_v2_left_posture","lm2_v2_right_posture"):
        raw[k][:]=1.
    raw["lm2_native_reward"][:]=.03
    raw["lm2_delta"][:]=.06
    raw["reward"][:]=.09
    terms=dict(position=raw["lm2_position"],orientation=raw["lm2_orientation"],
               arm_posture=raw["lm2_v2_left_posture"],arm_target_rate=raw["lm2_v2_arm_target_rate"],
               arm_velocity=raw["lm2_v2_arm_velocity"],torque=raw["lm2_torque"])
    parts={"lm2_v2_reward_"+k:x for k,x in a.reward_revision_parts(terms).items()}
    m={k:np.ones((n,h),np.uint8) for k in pre.MASKS}
    for k in ("lm2_terminal","truncation","lm2_pose_seed","lm2_command_id"):m[k][:]=0
    m["lm2_pose_seed"][0]=1
    return raw,parts,m


class RewardV2Pilot(unittest.TestCase):
    def test_exact_budget_and_legacy_schedule(self):
        c=v.contract(False);rows=v.schedule()
        self.assertEqual(len(rows),166)
        self.assertEqual(sum(r["physical_controls"] for r in rows),1052576)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),160)
        self.assertEqual([r["rollout"] for r in rows if r["kind"]=="eval"],[0,4])
        self.assertEqual([r["rollout"] for r in rows if r["kind"]=="collect"],[1,2,3,4])
        self.assertEqual(c["ppo"],dict(a.ppo_kwargs(),num_timesteps=1048576,num_evals=2))
        self.assertEqual(c["budget"]["checkpoint_normalizer_counts"],[447741952])
        self.assertEqual(c["budget"]["native_controls_authorized"],0)
        self.assertEqual(c["budget"]["optimizer_updates_authorized"],0)
        self.assertFalse(c["runtime_authorized"]);self.assertFalse(c["matched_eval_authorized"])
        # Digest independently computed from the exact original HELD source.
        self.assertEqual(terrain.sha(terrain.canonical(c)),
                         "94b172b9df9c168608de02b649e4195c7d10c03183ebf152d2d49c317a1e55d8")
        live=v.contract()
        self.assertTrue(live["runtime_authorized"])
        self.assertTrue(live["training_authorized"])
        self.assertFalse(live["matched_eval_authorized"])
        for k in ("budget","reward"):
            self.assertTrue(live[k]["runtime_authorized"])
            self.assertTrue(live[k]["training_authorized"])
            self.assertEqual(live[k]["native_controls_authorized"],1052576)
            self.assertEqual(live[k]["optimizer_updates_authorized"],160)
            live[k].update(runtime_authorized=False,training_authorized=False,
                           native_controls_authorized=0,optimizer_updates_authorized=0)
        live.update(runtime_authorized=False,training_authorized=False)
        self.assertEqual(terrain.canonical(live),terrain.canonical(c))
        self.assertEqual(len(t.schedule()),823)
        self.assertNotEqual(v.SLOT,t.SLOT)
        self.assertNotEqual(v.SLOT,v.ev.SLOT)

    def test_hold_before_any_admission_gpu_or_claim(self):
        with patch.object(v,"RUNTIME_GO",False),patch.object(v,"admission") as admit,patch.object(v.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError,"V2_RUNTIME_HOLD"):v.supervise(None,None)
            with self.assertRaisesRegex(RuntimeError,"V2_RUNTIME_HOLD"):v.worker(Path("/tmp"),"no")
            admit.assert_not_called();gpu.assert_not_called();spawn.assert_not_called()

    def test_reward_and_first_episode_hold(self):
        raw,parts,m=fixture(2,6)
        m["discount"][0,2]=0;m["lm2_terminal"][0,2]=1
        m["discount"][1,5]=0;m["truncation"][1,5]=1
        raw["lm2_left_tilt"][0,1]=.3
        ok,s=v.reward_summary(raw,parts,m,True)
        self.assertTrue(ok)
        self.assertEqual(s["instantaneous_gate_controls"],11)
        ep=s["first_episodes"]
        self.assertEqual(ep[0]["controls"],3)
        self.assertEqual(ep[0]["initial_hold_controls"],1)
        self.assertEqual(ep[0]["max_consecutive_gate_controls"],1)
        self.assertFalse(ep[0]["survived_horizon"])
        self.assertTrue(ep[1]["survived_horizon"])
        parts["lm2_v2_reward_arm_posture"][0,0]=.019
        self.assertFalse(v.reward_summary(raw,parts,m,True)[0])

    def test_false_position_and_nonfinite_refused(self):
        raw,parts,m=fixture(2,3)
        raw["lm2_left_error"][0,0]=.25
        self.assertFalse(v.reward_summary(raw,parts,m,False)[0])
        raw["lm2_v2_arm_velocity"][0,0]=np.nan
        ok,s=v.reward_summary(raw,parts,m,False)
        self.assertFalse(ok);self.assertFalse(s["finite"])

    def test_rewards_receipt_and_replay_before_next_event(self):
        with TemporaryDirectory() as d:
            slot=Path(d);ledger=v.Ledger(slot)
            i=ledger.begin("eval",0)
            report=prior_tests.PPOAdmission().result_fixture(slot,i)
            raw,parts,_=fixture(p.EVAL_N,p.EVAL_T)
            with np.load(slot/report["mask"]["name"],allow_pickle=False) as z:
                m={k:z[k] for k in pre.MASKS}
            ok,rev=v.audit_reward(slot,i,{**raw,**parts},raw["reward"],m,is_eval=True)
            self.assertTrue(ok);report["revision"]=rev
            self.assertTrue(v.replay_collection(slot,v.schedule()[0],report))
            ledger.end(i,True,report)
            self.assertEqual(v.replay_ledger(slot)["charged_controls"],2000)
            j=ledger.begin("collect",1)
            self.assertEqual(j,1)
            self.assertEqual(v.replay_ledger(slot)["charged_controls"],264144)
            self.assertEqual(v.replay_ledger(slot)["optimizer_updates"],0)
            (slot/rev["parts"]["name"]).write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):v.replay_ledger(slot)

    def test_complete_schedule_receipts_and_summary(self):
        # Verify ordered accounting for all 166 events independently of the
        # expensive physical arrays. Actual array replay is exercised above.
        with TemporaryDirectory() as d:
            slot=Path(d);ledger=v.Ledger(slot);count=0
            for row in v.schedule():
                i=ledger.begin(row["kind"],row["rollout"],row["pass_id"],row["minibatch"])
                if row["kind"]=="sgd":
                    count+=1
                    report=dict(adam=count,grad_norm=2.,loss=dict(diagnostic_approx_kl=.004,diagnostic_clip_fraction=.1))
                else:
                    report=dict(revision=dict(summary=dict(finite=True)))
                    for kind in ("raw","parts"):(slot/f"reward_{i:04d}_{kind}.npz").touch()
                ledger.end(i,True,report)
            with patch.object(v,"replay_collection",return_value=True):
                got=v.replay_ledger(slot)
                self.assertTrue(got["complete"])
                self.assertEqual(got["charged_controls"],1052576)
                self.assertEqual(got["training_transitions"],1048576)
                self.assertEqual(got["optimizer_updates"],160)
                self.assertEqual(v.review_summary(slot)["optimizer_diagnostics"]["diagnostic_approx_kl"]["count"],160)
                (slot/"reward_9999_raw.npz").touch()
                with self.assertRaisesRegex(RuntimeError,"V2_REWARD_FILE_SET"):v.replay_ledger(slot)

    def test_checkpoint_v2_label_and_exact_adam(self):
        from .test_lm1 import fake_policy,pack
        with TemporaryDirectory() as d:
            slot=Path(d);tree=fake_policy()
            steps=4*p.CAP;count=a.R38_NORMALIZER_COUNT+steps
            tree["0"]["count"]=np.asarray(count,np.float32)
            opt={"0":{},"1":{"0":{"count":np.asarray(160,np.int32),"mu":{},"nu":{}},"1":{}}}
            full=dict(training_state=dict(normalizer_params=tree["0"],params=tree["1"],
                     env_steps=np.asarray(steps,np.int32),optimizer_state=opt))
            row=dict(label="V2_4",rollout=4,training_transitions=steps,adam=160,
                     normalizer_count=count,reset_boundary=True,resume_authorized=False)
            for kind,obj in (("policy",tree),("fullstate",full)):
                name=f"{kind}_V2_4.msgpack";row[kind]=dict(name=name,**terrain.write(slot/name,pack(obj)))
            terrain.record(slot/"checkpoint_V2_4.json",row)
            self.assertEqual(v.checkpoints(slot),[row])
            (slot/"policy_V2_4.msgpack").write_bytes(b"tamper")
            with self.assertRaises(RuntimeError):v.checkpoints(slot)

    def test_split_archive_cap(self):
        raw,parts,_=fixture(1,1)
        # Per-file payload upper bound before compression is <16 MiB.
        self.assertLess(len(raw)*p.CAP*4,v.rt.LOG_CAP)
        self.assertLess(len(parts)*p.CAP*4,v.rt.LOG_CAP)
        with TemporaryDirectory() as d:
            slot=Path(d)
            r=v._archive(slot,0,"raw",raw)
            actual=v._read_archive(slot,0,"raw",r,v.RAW_KEYS,(1,1))
            for k in raw:np.testing.assert_array_equal(actual[k],raw[k])
            with self.assertRaises(RuntimeError):v._read_archive(slot,1,"raw",r,v.RAW_KEYS,(1,1))

    def test_source_branch_scope_fail_closed(self):
        h="new-go-head"
        g={("symbolic-ref","--short","HEAD"):v.rt.BRANCH,("rev-parse","HEAD"):h,
           ("rev-list","--parents","-n","1","HEAD"):h+" "+v.HELD_SOURCE,
           ("rev-parse",v.HELD_SOURCE+"^{tree}"):v.HELD_TREE,
           ("rev-list","--parents","-n","1",v.HELD_SOURCE):v.HELD_SOURCE+" "+v.PARENT,
           ("rev-parse",v.PARENT+"^{tree}"):v.PARENT_TREE,
           ("status","--porcelain","--untracked-files=no"):"",
           ("diff","--name-only",v.HELD_SOURCE,"HEAD"):"\n".join(v.FILES|{"unrelated.py"})}
        with patch.object(v.rt,"git",side_effect=lambda root,*args:g[args]):
            with self.assertRaisesRegex(RuntimeError,"V2_SCOPE"):v.source_check(h)
        g[("status","--porcelain","--untracked-files=no")]=" M dirty.py"
        with patch.object(v.rt,"git",side_effect=lambda root,*args:g[args]):
            with self.assertRaisesRegex(RuntimeError,"V2_SOURCE"):v.source_check(h)

    def test_exact_held_receipt_required_before_gpu_or_slot(self):
        held=dict(source=dict(head=v.HELD_SOURCE,tree=v.HELD_TREE),schema=v.SCHEMA,
                  training=v.contract(False),runtime_authorized=False,training_authorized=False,
                  matched_eval_authorized=False,optimizer_updates=0,training_transitions=0,
                  projection=dict(collector="synthetic"),scientific_acceptance=False,parent_selected=None)
        current=dict(head="go",tree="go-tree")
        # Synthetic receipt is deliberately not the actual approved Lab SHA.
        self.assertEqual(v.HELD_PLAN_SHA,
                         "0c418a25a2d1ca4851f81e3031a28b94a6975a0541ac4aa4705d0523162ec5b3")
        with TemporaryDirectory() as d:
            slot=Path(d)/"slot"
            with patch.object(v,"SLOT",slot),patch.object(v,"admission",side_effect=lambda *args:v.authorize_plan(held,current)),patch.object(v.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"V2_HELD_PLAN_SHA"):
                    v.supervise(None,"go")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertFalse(slot.exists())
        sha=terrain.sha(terrain.canonical(held))
        with patch.object(v,"HELD_PLAN_SHA",sha):
            live=v.authorize_plan(held,current)
            self.assertEqual(live["approved_host_plan_sha256"],sha)
            self.assertEqual(live["approved_host_source"],held["source"])
            self.assertEqual(live["source"],current)
            self.assertTrue(live["training_authorized"])
            self.assertFalse(live["matched_eval_authorized"])
            self.assertFalse(live["scientific_acceptance"])
            self.assertIsNone(live["parent_selected"])
            self.assertFalse(held["training_authorized"])
            self.assertEqual(live["training"],v.contract())
            with self.assertRaisesRegex(RuntimeError,"V2_HELD_PLAN_SHA"):
                v.authorize_plan(dict(held,projection=dict(collector="changed")),current)
            with self.assertRaisesRegex(RuntimeError,"V2_HELD_PLAN_CONTRACT"):
                v.authorize_plan(dict(held,optimizer_updates=1),current)

    def test_live_route_consumed_slot_is_not_reopened(self):
        with TemporaryDirectory() as d:
            root=Path(d);slot=root/"consumed";slot.mkdir()
            terminal=slot/"terminal.json";terminal.write_text("original")
            with patch.object(v,"SLOT",slot),patch.object(t.terrain,"STORAGE",root),patch.object(v,"admission",return_value=({},b"",{},{})),patch.object(t.shutil,"disk_usage",return_value=SimpleNamespace(free=t.rt.FREE_RESERVE)),patch.object(v.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):
                    v.supervise(None,"valid")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertEqual(terminal.read_text(),"original")

    def test_live_worker_requires_supervisor_claim(self):
        with TemporaryDirectory() as d:
            slot=Path(d)
            raw=terrain.canonical(dict(training_authorized=True,runtime_authorized=True))
            (slot/"plan.json").write_bytes(raw)
            terrain.record(slot/"claim.json",dict(supervisor_pid=-1,token="wrong",plan_sha256=terrain.sha(raw)))
            with patch.object(v,"SLOT",slot),patch.object(v.rt,"assert_host"),patch.object(v,"admission") as admit,patch.object(v.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_CLAIM"):
                    v.worker(slot,"wrong")
                admit.assert_not_called();gpu.assert_not_called()

    def test_host_projection_pins_and_digest(self):
        with TemporaryDirectory() as d:
            base=Path(d);p=base/"training/agents/ppo";p.mkdir(parents=True)
            (p/"train.py").write_bytes(b"stock")
            (p/"losses.py").write_bytes(b"loss")
            (base/"training/acting.py").write_bytes(b"acting")
            boot=dict(origins={"brax":dict(path=str(base/"__init__.py"))})
            # This small fixture tests admission logic, not upstream Brax.
            with patch.object(v.collector,"LOSSES_BLOB",v.abi.blob(b"loss")),patch.object(v.collector,"ACTING_BLOB",v.abi.blob(b"acting")),patch.object(v.ppo,"verify_stock") as verify,patch.object(v.collector,"collect_source",return_value="collector"),patch.object(v.collector,"held_ppo_source",return_value="held"):
                got=v.host_projection(boot)
                verify.assert_called_once_with(b"stock")
                self.assertEqual(got["collector.py"],dict(bytes=9,sha256=terrain.sha(b"collector")))
                (p/"losses.py").write_bytes(b"tamper")
                with self.assertRaisesRegex(RuntimeError,"V2_HOST_LOSS_ACTING_PIN"):v.host_projection(boot)

    def test_diagnostic_domain(self):
        v.replay_sgd(dict(loss=dict(diagnostic_approx_kl=.008,diagnostic_clip_fraction=.1)))
        with self.assertRaises(RuntimeError):
            v.replay_sgd(dict(loss=dict(diagnostic_approx_kl=.008,diagnostic_clip_fraction=1.1)))

    @unittest.skipUnless(os.getenv("LM2_EVAL_FIXTURE"),"exact retained matched evaluation optional")
    def test_retained_evaluation(self):
        root=Path(os.environ["LM2_EVAL_FIXTURE"])
        got=v.retained_evaluation(root)
        self.assertEqual(got["ledger"]["valid_controls"],72000)
        self.assertEqual(got["holder_pass"],dict(A10=0,A20=0))
        with patch.object(v,"EVAL_MANIFEST","bad"):
            with self.assertRaisesRegex(RuntimeError,"V2_EVAL_MANIFEST"):v.retained_evaluation(root)


if __name__=="__main__":
    unittest.main()
