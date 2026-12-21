"""CPU-only regression; never authorizes JAX/MJX/GPU/optimizer dispatch."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from . import lm2_a_train as t, lm2_a_ppo as p, lm2_a_binding as b, lm2_a_preflight as pre
from . import test_lm2_a_integration as fixture
from research.active_recovery import terrain_runtime as terrain

def leaves(x):
    if isinstance(x,dict):return [v for k in sorted(x) for v in leaves(x[k])]
    if isinstance(x,(tuple,list)):return [v for item in x for v in leaves(item)]
    return [x]

def structure(x):
    if isinstance(x,dict):return tuple((k,structure(x[k])) for k in sorted(x))
    if isinstance(x,(tuple,list)):return tuple(structure(y) for y in x)
    return None

class PPOAdmission(unittest.TestCase):
    def test_schedule(self):
        rows=t.schedule()
        self.assertEqual(len(rows),823)
        self.assertEqual(sum(r["physical_controls"] for r in rows),5248880)
        self.assertEqual(sum(r["optimizer_attempts"] for r in rows),800)
        self.assertEqual([r["rollout"] for r in rows if r["kind"]=="eval"],[0,10,20])
        self.assertEqual([r["rollout"] for r in rows if r["kind"]=="collect"],list(range(1,21)))
        self.assertEqual(sum(r["physical_controls"] for r in rows if r["kind"]=="eval"),6000)
        self.assertFalse(t.contract()["matched_eval_authorized"])

    def test_runtime_hold_before_any_io_or_gpu(self):
        with patch.object(t,"RUNTIME_GO",False),patch.object(t,"admission") as admit,patch.object(t.rt,"gpu_sample") as gpu:
            with self.assertRaisesRegex(RuntimeError,"PPO_RUNTIME_HOLD"):t.supervise(None,None)
            with self.assertRaisesRegex(RuntimeError,"PPO_RUNTIME_HOLD"):t.worker(Path("/tmp"),"invalid")
            admit.assert_not_called();gpu.assert_not_called()
        t.rt.assert_host()

    def test_exact_scope_and_go_budget(self):
        held=t.contract(False);live=t.contract()
        self.assertTrue(t.RUNTIME_GO)
        self.assertEqual(live["ppo"],held["ppo"])
        self.assertEqual(live["budget"],dict(held["budget"],runtime_authorized=True,
            training_authorized=True,native_controls_authorized=5248880,optimizer_updates_authorized=800))
        self.assertEqual(live,dict(held,budget=live["budget"],runtime_authorized=True,training_authorized=True))
        self.assertFalse(live["matched_eval_authorized"])

    @unittest.skipUnless(os.getenv("LM2_R2_FIXTURE"),"exact R2 receipt fixture optional")
    def test_bind_actual_lab_plan_and_reject_tampering(self):
        root=Path(os.environ["LM2_R2_FIXTURE"])
        plan=json.loads((root/"plan.json").read_bytes());r2=t.retained_r2(root)
        source=dict(head="new-runtime-head",tree="new-runtime-tree")
        got=t.authorize_plan(plan,r2,plan["lm2_host_path"],source)
        self.assertEqual(got["approved_host_plan_sha256"],t.HELD_PLAN_SHA)
        self.assertEqual(got["approved_host_source"],dict(head=t.HELD_SOURCE,tree=t.HELD_TREE))
        self.assertEqual(got["source"],source)
        self.assertTrue(got["training_authorized"])
        self.assertEqual(got["training"]["budget"]["native_controls_authorized"],5248880)
        with self.assertRaisesRegex(RuntimeError,"PPO_HELD_PLAN_SHA"):
            t.authorize_plan(plan,r2,"/wrong/host_plan.json",source)
        with self.assertRaisesRegex(RuntimeError,"PPO_HELD_PLAN_SHA"):
            t.authorize_plan(dict(plan,training_transitions=1),r2,plan["lm2_host_path"],source)
        with self.assertRaisesRegex(RuntimeError,"PPO_HELD_PLAN_SHA"):
            t.authorize_plan(plan,dict(r2,status="TAMPERED"),plan["lm2_host_path"],source)

    def test_bad_admission_never_claims_or_touches_gpu(self):
        with TemporaryDirectory() as d:
            slot=Path(d)/"slot"
            with patch.object(t,"SLOT",slot),patch.object(t,"admission",side_effect=RuntimeError("PPO_HELD_PLAN_SHA")),                 patch.object(t.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"PPO_HELD_PLAN_SHA"):t.supervise(None,"bad")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertFalse(slot.exists())

    def test_consumed_slot_is_not_reopened(self):
        with TemporaryDirectory() as d:
            root=Path(d);slot=root/"consumed";slot.mkdir()
            terminal=slot/"terminal.json";terminal.write_text("original")
            with patch.object(t,"SLOT",slot),patch.object(t.terrain,"STORAGE",root),                 patch.object(t,"admission",return_value=({},b"",{},{})),                 patch.object(t.shutil,"disk_usage",return_value=SimpleNamespace(free=t.rt.FREE_RESERVE)),                 patch.object(t.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):t.supervise(None,"valid")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertEqual(terminal.read_text(),"original")

    def test_direct_worker_without_supervisor_claim(self):
        with TemporaryDirectory() as d:
            slot=Path(d)
            plan=dict(training_authorized=True,runtime_authorized=True)
            raw=terrain.canonical(plan);(slot/"plan.json").write_bytes(raw)
            terrain.record(slot/"claim.json",dict(supervisor_pid=-1,token="wrong",plan_sha256=terrain.sha(raw)))
            with patch.object(t,"SLOT",slot),patch.object(t,"admission") as admit,patch.object(t.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_CLAIM"):t.worker(slot,"wrong")
                admit.assert_not_called();gpu.assert_not_called()
                self.assertFalse((slot/"worker_claim.json").exists())
        t.rt.assert_host()

    def test_source_lineage_rejects_wrong_parent_or_dirty(self):
        head="new-runtime-head"
        good={
            ("symbolic-ref","--short","HEAD"):t.rt.BRANCH,
            ("rev-parse","HEAD"):head,
            ("rev-list","--parents","-n","1","HEAD"):head+" "+t.HELD_SOURCE,
            ("rev-parse",t.HELD_SOURCE+"^{tree}"):t.HELD_TREE,
            ("rev-list","--parents","-n","1",t.HELD_SOURCE):t.HELD_SOURCE+" "+t.PARENT,
            ("rev-parse",t.PARENT+"^{tree}"):t.PARENT_TREE,
            ("status","--porcelain","--untracked-files=no"):"",
            ("diff","--name-only",t.HELD_SOURCE,"HEAD"):"\n".join(t.FILES|{"unexpected.py"}),
        }
        for key,bad in [(("rev-list","--parents","-n","1","HEAD"),head+" "+t.PARENT),
                        (("status","--porcelain","--untracked-files=no")," M dirty.py"),
                        (("rev-parse",t.HELD_SOURCE+"^{tree}"),"wrong-tree")]:
            responses=dict(good);responses[key]=bad
            with patch.object(t.rt,"git",side_effect=lambda root,*args:responses[args]):
                with self.assertRaisesRegex(RuntimeError,"PPO_SOURCE"):t.source_check(head)
        with patch.object(t.rt,"git",side_effect=lambda root,*args:good[args]):
            with self.assertRaisesRegex(RuntimeError,"PPO_SCOPE"):t.source_check(head)

    @unittest.skipUnless(os.getenv("LM2_PIN_FIXTURE"),"exact Brax pin fixture optional")
    def test_pinned_brax(self):
        root=Path(os.environ["LM2_PIN_FIXTURE"]);raw=(root/"train.py").read_bytes()
        p.verify_stock(raw)
        self.assertEqual(terrain.sha((root/"gradients.py").read_bytes()),p.GRAD_SHA)
        self.assertEqual(terrain.sha((root/"statistics.py").read_bytes()),p.STATS_SHA)
        with self.assertRaises(RuntimeError):p.verify_stock(raw+b"\n")

    @unittest.skipUnless(os.getenv("LM2_R2_FIXTURE"),"exact R2 receipt fixture optional")
    def test_actual_r2(self):
        root=Path(os.environ["LM2_R2_FIXTURE"])
        result=t.retained_r2(root)
        self.assertEqual(result["status"],"COMPLETE_PREFLIGHT")
        self.assertEqual(result["rollout"]["valid_controls"],262144)
        self.assertEqual(result["rollout"]["reset_controls"],0)
        with TemporaryDirectory() as d:
            import shutil
            copy=Path(d)/"r2";shutil.copytree(root,copy)
            (copy/"typed_restore.json").write_bytes(b"{}")
            with self.assertRaises(RuntimeError):t.retained_r2(copy)

    def test_boundary_native_shape_mock(self):
        j=SimpleNamespace(tree_util=SimpleNamespace(tree_leaves=leaves,tree_structure=structure),
                          lax=SimpleNamespace(cond=lambda cond,true,false,x:true(x) if cond else false(x)))
        f=fixture.FakeEpisode();env=b.wrapper_type(fixture.fake_jax,np,fixture.Wrap)(f)
        s=env.reset(np.arange(6).reshape(3,2))
        s=s.replace(info=dict(s.info,steps=np.array([50.,20.,999.])))
        post=env.step(s,np.array([[1.],[0.],[0.]]))
        self.assertTrue(p.boundary_audit(j,np,s,post).all())
        corrupted=post.replace(data=post.data+1)
        self.assertEqual(p.boundary_audit(j,np,s,corrupted).tolist(),[False,True,False])
        bad_rng=post.replace(info=dict(post.info,rng=s.info["rng"]))
        self.assertEqual(p.boundary_audit(j,np,s,bad_rng).tolist(),[False,True,False])
        nxt=env.step(post,np.zeros((3,1)))
        self.assertTrue(p.boundary_audit(j,np,post,nxt).all())
        bad_clock=nxt.replace(info=dict(nxt.info,steps=np.zeros(3)))
        self.assertEqual(p.boundary_audit(j,np,post,bad_clock).tolist(),[False,True,False])

    def result_fixture(self,slot,idx,good=True):
        n,h=p.EVAL_N,p.EVAL_T
        m={k:np.ones((n,h),np.uint8) for k in pre.MASKS}
        for k in ("lm2_terminal","truncation","lm2_pose_seed","lm2_command_id"):m[k][:]=0
        m["truncation"][0,-1]=1;m["discount"][0,-1]=0
        m["lm2_terminal"][1,10]=1;m["discount"][1,10]=0
        summ=p.mask_summary(m,n,h)
        v=np.ones((n,h),np.uint8)
        if not good:v[1,10]=0
        name=f"mask_{idx:04d}.npz";np.savez_compressed(slot/name,boundary_audit=v,**m)
        return dict(summary=summ,mask=dict(name=name,**terrain.receipt(slot/name)),finite=True,
            reward_identity=True,init_ok=True,boundary_faults=int(not good),
            first_episode_controls=[1000,11],first_episode_reward=[0.,0.])

    def test_ledger_prefix_and_incomplete(self):
        with TemporaryDirectory() as d:
            slot=Path(d);ledger=t.Ledger(slot)
            with self.assertRaises(RuntimeError):ledger.begin("collect",1)
            i=ledger.begin("eval",0)
            self.assertEqual(t.replay_ledger(slot)["charged_controls"],2000)
            with self.assertRaises(RuntimeError):ledger.begin("collect",1)
            ledger.end(i,True,self.result_fixture(slot,i))
            self.assertEqual(t.replay_ledger(slot)["completed_events"],1)
            ledger.begin("collect",1)
            result=t.replay_ledger(slot)
            self.assertEqual(result["charged_controls"],264144)
            self.assertEqual(result["training_transitions"],0)
            self.assertFalse(result["complete"])
            with self.assertRaises(RuntimeError):t.Ledger(slot)

    def test_ledger_fault_and_tamper(self):
        with TemporaryDirectory() as d:
            slot=Path(d);ledger=t.Ledger(slot)
            i=ledger.begin("eval",0);ledger.end(i,False,self.result_fixture(slot,i,False))
            self.assertEqual(t.replay_ledger(slot)["completed_events"],0)
            with self.assertRaises(RuntimeError):ledger.begin("collect",1)
            (slot/"mask_0000.npz").write_bytes(b"tamper")
            with self.assertRaises(RuntimeError):t.replay_ledger(slot)
        with TemporaryDirectory() as d:
            slot=Path(d);terrain.record(t.evpath(slot,1,"dispatch"),t.schedule()[1])
            with self.assertRaises(RuntimeError):t.replay_ledger(slot)

    def test_sgd_attempt_not_verified_commit(self):
        rows=t.schedule()
        with TemporaryDirectory() as d, patch.object(t,"schedule",return_value=[dict(rows[2],index=0)]):
            slot=Path(d);ledger=t.Ledger(slot)
            i=ledger.begin("sgd",1,0,0)
            self.assertEqual(t.replay_ledger(slot)["optimizer_attempts"],1)
            self.assertEqual(t.replay_ledger(slot)["optimizer_updates"],0)
            ledger.end(i,False,dict(adam=1,grad_norm=2.,loss={"total_loss":1.}))
            self.assertEqual(t.replay_ledger(slot)["optimizer_updates"],0)

    def test_checkpoint_schema_and_adam_replay(self):
        from .test_lm1 import fake_policy,pack
        with TemporaryDirectory() as d:
            slot=Path(d)
            for rollout in (10,20):
                tree=fake_policy()
                steps=rollout*p.CAP;count=t.a.R38_NORMALIZER_COUNT+steps
                tree["0"]["count"]=np.asarray(count,np.float32)
                opt={"0":{},"1":{"0":{"count":np.asarray(rollout*p.UPDATES,np.int32),"mu":{},"nu":{}},"1":{}}}
                full=dict(training_state=dict(normalizer_params=tree["0"],params=tree["1"],
                     env_steps=np.asarray(steps,np.int32),optimizer_state=opt))
                record=dict(label=f"A{rollout}",rollout=rollout,training_transitions=steps,
                      adam=rollout*p.UPDATES,normalizer_count=count,reset_boundary=True,resume_authorized=False)
                for kind,obj in (("policy",tree),("fullstate",full)):
                    name=f"{kind}_A{rollout}.msgpack"
                    record[kind]=dict(name=name,**terrain.write(slot/name,pack(obj)))
                terrain.record(slot/f"checkpoint_A{rollout}.json",record)
            self.assertEqual([r["adam"] for r in t.checkpoints(slot)],[400,800])
            (slot/"policy_A20.msgpack").write_bytes(b"tamper")
            with self.assertRaises(RuntimeError):t.checkpoints(slot)

    def test_gate_binary_and_terminal_exclusivity(self):
        m={k:np.ones((2,2)) for k in pre.MASKS}
        for k in ("lm2_terminal","truncation","lm2_pose_seed","lm2_command_id"):m[k][:]=0
        self.assertTrue(p.mask_summary(m,2,2)["all_valid"])
        m["lm2_terminal"][0,0]=1;m["truncation"][0,0]=1;m["discount"][0,0]=0
        self.assertFalse(p.mask_summary(m,2,2)["all_valid"])
        m["lm2_valid"][0,1]=.1
        with self.assertRaises(RuntimeError):p.mask_summary(m,2,2)

if __name__=="__main__":unittest.main()
