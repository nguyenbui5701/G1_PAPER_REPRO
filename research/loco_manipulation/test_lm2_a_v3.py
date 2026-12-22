"""Host-only arithmetic, evidence, source-admission and fail-closed tests."""
from __future__ import annotations

from collections import namedtuple
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import lm2_a_v3 as v, lm2_a_v3_objective as o, lm2_a_v2 as old
from research.active_recovery import terrain_runtime as terrain


class V3Tests(unittest.TestCase):
    def test_held_contract_and_pilot_budget(self):
        c=v.contract(False); p=c["pilot_prospective"]
        self.assertEqual(c["preflight_controls"],262144)
        self.assertEqual(c["gradient_minibatches"],1)
        self.assertEqual(c["diagnostic_gradient_evaluations"],4)
        self.assertEqual(c["native_controls_authorized"],0)
        self.assertEqual(c["optimizer_updates_authorized"],0)
        self.assertFalse(c["runtime_authorized"]);self.assertFalse(c["training_authorized"])
        self.assertEqual(p["training_transitions"],1048576)
        self.assertEqual(p["total_controls"],1052576)
        self.assertEqual(p["optimizer_attempt_cap"],96)
        self.assertEqual(p["checkpoint_normalizer_counts"],[447741952])
        self.assertEqual(p["checkpoint_optimizer_updates"],[96])
        self.assertEqual(p["ppo"]["num_updates_per_batch"],3)
        self.assertEqual(p["ppo"]["learning_rate"],5e-5)
        self.assertFalse(p["training_authorized"]);self.assertFalse(p["matched_eval_authorized"])
        self.assertEqual(c["reward"],v.a.reward_revision_contract())
        self.assertNotEqual(v.SLOT,old.SLOT)
        self.assertEqual(terrain.sha(terrain.canonical(c)),v.HELD_CONTRACT_SHA)
        live=v.contract(True)
        self.assertEqual(live,dict(c,runtime_authorized=True,native_controls_authorized=262144))
        self.assertFalse(live["pilot_prospective"]["training_authorized"])

    def test_reference_reachability_no_clipping(self):
        base=np.zeros(29,np.float32);target=base.copy()
        target[15:]=np.linspace(-.4,.4,14)
        g=dict(pose_target=target,base_default_pose=base)
        a=o.target_action(g)
        np.testing.assert_allclose(a,target[15:]/.5)
        target[0]=.1
        with self.assertRaisesRegex(RuntimeError,"V3_REFERENCE_LOWER"):o.target_action(g)
        target[0]=0;target[20]=.51
        with self.assertRaisesRegex(RuntimeError,"V3_REFERENCE_REACHABLE"):o.target_action(g)

    def test_bilateral_mask_and_bad_side(self):
        mode=np.zeros((3,29),np.float32);target=np.zeros(14,np.float32)
        mode[0,15:22]=.5;mode[2,15:]=1
        loss,side=o.arm_loss(np,mode,target,np.array([1,1,0],np.float32))
        np.testing.assert_allclose(side,[.125,0])
        self.assertAlmostEqual(float(loss),.09375)
        # Ignored nominal seed cannot change the loss, and neither can legs.
        mode[2,15:]=-1;mode[:,:15]=1
        self.assertAlmostEqual(float(o.arm_loss(np,mode,target,np.array([1,1,0]))[0]),.09375)
        self.assertEqual(o.arm_loss(np,mode,target,np.zeros(3))[0],0)

    def test_arm_loss_descent_and_lower_separation(self):
        x=np.zeros((2,29),np.float64)
        x[0,15:22]=.4;x[0,22:]=.2
        target=np.full(14,-.1);mask=np.array([1.,0.])
        f=lambda y:o.arm_loss(np,y,target,mask)[0]
        g=np.zeros_like(x);eps=1e-5
        for i in range(2):
            for j in range(29):
                q=x.copy();q[i,j]+=eps
                r=x.copy();r[i,j]-=eps
                g[i,j]=(f(q)-f(r))/(2*eps)
        self.assertTrue(np.all(g[:,:15]==0))
        self.assertTrue(np.all(g[1]==0))
        self.assertTrue(np.all(g[0,15:]>0))
        self.assertLess(f(x-.1*g),f(x))
        self.assertGreater(np.mean(g[0,15:22]),np.mean(g[0,22:]))

    def test_lower_retention_uses_only_first_fifteen(self):
        teacher=np.zeros((2,3,29));candidate=teacher.copy()
        candidate[...,15:]=.9
        self.assertEqual(o.lower_loss(np,candidate,teacher),0)
        candidate[...,:15]=.05
        self.assertAlmostEqual(o.lower_loss(np,candidate,teacher),.0025)
        self.assertEqual(o.lower_loss(np,teacher,teacher),0)

    def test_bounded_lr_controller(self):
        self.assertEqual(o.next_lr(5e-5,.025),2.5e-5)
        self.assertEqual(o.next_lr(2.5e-5,.04),2.5e-5)
        self.assertEqual(o.next_lr(5e-5,.001),5e-5)
        self.assertEqual(o.next_lr(2.5e-5,.001),3.125e-5)
        self.assertEqual(o.next_lr(5e-5,.01),5e-5)
        with self.assertRaises(RuntimeError):o.next_lr(5e-5,float("nan"))

    def test_hold_before_any_native_admission(self):
        with patch.object(v,"RUNTIME_GO",False),patch.object(v,"admission") as admit,patch.object(v.rt,"gpu_sample") as gpu,patch.object(v.subprocess,"Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError,"V3_RUNTIME_HOLD"):v.supervise(None,None)
            with self.assertRaisesRegex(RuntimeError,"V3_RUNTIME_HOLD"):v.worker(Path("/tmp"),"no")
            admit.assert_not_called();gpu.assert_not_called();spawn.assert_not_called()

    def test_boolean_go_not_enough_for_native(self):
        with patch.object(v,"RUNTIME_GO",True),patch.object(v,"admission",return_value=(dict(
                runtime_authorized=False,training_authorized=False),b"",{},{})),patch.object(v.rt,"gpu_sample") as gpu:
            with self.assertRaisesRegex(RuntimeError,"V3_AUTH"):v.supervise(None,None)
            gpu.assert_not_called()

    def test_owner_plan_rejects_tamper_and_never_grants_training(self):
        target=[-0.6664671897888184,-0.4749926030635834,-0.17716504633426666,-0.5302574038505554,0.06801001727581024,-0.5526828169822693,0.27322134375572205,-0.6664573550224304,0.4749423861503601,0.1771291196346283,-0.5302752256393433,-0.06796132773160934,-0.5526805520057678,-0.2731662094593048]
        held=dict(source=dict(head=v.HELD_SOURCE,tree=v.HELD_TREE),schema=v.SCHEMA,
            preflight=v.contract(False),arm_target_action=target,runtime_authorized=False,
            training_authorized=False,matched_eval_authorized=False,optimizer_updates=0,
            training_transitions=0,projection={"fixture":"only"})
        current=dict(head="current",tree="current-tree")
        with self.assertRaisesRegex(RuntimeError,"V3_HELD_PLAN_SHA"):v.authorize_plan(held,current)
        with patch.object(v,"HELD_PLAN_SHA",terrain.sha(terrain.canonical(held))):
            live=v.authorize_plan(held,current)
            self.assertEqual(live["preflight"],v.contract(True))
            self.assertFalse(live["training_authorized"])
            self.assertFalse(live["matched_eval_authorized"])
            self.assertEqual(live["optimizer_updates"],0)
            for mutated in (dict(held,arm_target_action=[0.]*14),
                            dict(held,preflight=v.contract(True)),dict(held,training_authorized=True)):
                with self.assertRaisesRegex(RuntimeError,"V3_HELD_CONTRACT"):v.authorize_plan(mutated,current)
            with self.assertRaisesRegex(RuntimeError,"V3_HELD_PLAN_SHA"):
                v.authorize_plan(dict(held,projection={"tampered":True}),current)

    def test_consumed_slot_not_reopened(self):
        with TemporaryDirectory() as d:
            root=Path(d);slot=root/"consumed";slot.mkdir()
            terminal=slot/"terminal.json";terminal.write_text("original")
            live=dict(runtime_authorized=True,training_authorized=False,preflight=v.contract(True))
            with patch.object(v,"SLOT",slot),patch.object(terrain,"STORAGE",root),patch.object(v,"admission",return_value=(live,b"",{},{})),patch.object(v.shutil,"disk_usage",return_value=SimpleNamespace(free=v.rt.FREE_RESERVE)),patch.object(v.rt,"gpu_sample") as gpu,patch.object(v.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"V3_SLOT_CONSUMED"):v.supervise(None,"valid")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertEqual(terminal.read_text(),"original")

    def test_worker_requires_supervisor_claim(self):
        with TemporaryDirectory() as d:
            slot=Path(d)
            raw=terrain.canonical(dict(training_authorized=False,runtime_authorized=True,preflight=v.contract(True)))
            (slot/"plan.json").write_bytes(raw)
            terrain.record(slot/"claim.json",dict(supervisor_pid=-1,token="wrong",plan_sha256=terrain.sha(raw)))
            with patch.object(v,"SLOT",slot),patch.object(v.rt,"assert_host"),patch.object(v,"admission") as admit,patch.object(v.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"V3_CLAIM"):v.worker(slot,"wrong")
                admit.assert_not_called();gpu.assert_not_called()

    def test_source_scope(self):
        h="new-v3-head"
        g={("symbolic-ref","--short","HEAD"):v.rt.BRANCH,("rev-parse","HEAD"):h,
           ("rev-list","--parents","-n","1","HEAD"):h+" "+v.HELD_SOURCE,
           ("rev-parse",v.HELD_SOURCE+"^{tree}"):v.HELD_TREE,
           ("rev-list","--parents","-n","1",v.HELD_SOURCE):v.HELD_SOURCE+" "+v.PARENT,
           ("rev-parse",v.PARENT+"^{tree}"):v.PARENT_TREE,
           ("status","--porcelain","--untracked-files=no"):"",
           ("diff","--name-only",v.HELD_SOURCE,"HEAD"):"\n".join(v.FILES|{"unrelated.py"})}
        with patch.object(v.rt,"git",side_effect=lambda root,*args:g[args]):
            with self.assertRaisesRegex(RuntimeError,"V3_SCOPE"):v.source_check(h)
        g[("status","--porcelain","--untracked-files=no")]=" M dirty.py"
        with patch.object(v.rt,"git",side_effect=lambda root,*args:g[args]):
            with self.assertRaisesRegex(RuntimeError,"V3_SOURCE"):v.source_check(h)

    def test_anchor_numeric_and_receipt_replay(self):
        with TemporaryDirectory() as d:
            s=Path(d);n,t=v.ppo.N,v.ppo.T;B=v.ppo.B
            idx=np.arange(B,dtype=np.int32);pose=np.arange(B,dtype=np.uint8)%2
            mode=np.zeros((B,29),np.float32);target=np.full(14,.3,np.float32)
            mask=np.zeros((n,t),np.uint8);mask[idx,0]=pose
            np.savez_compressed(s/"mask_0000.npz",lm2_pose_seed=mask)
            out=io.BytesIO();np.savez_compressed(out,indices=idx,mode=mode,pose=pose,target=target)
            rec=dict(name="anchor_probe.npz",**terrain.write(s/"anchor_probe.npz",out.getvalue()))
            loss,side=o.arm_loss(np,mode,target,pose.astype(np.float32))
            m=dict(pose_rows=int(pose.sum()),arm_loss=float(loss),arm_left_mse=float(side[0]),arm_right_mse=float(side[1]))
            args=(s,rec,m,dict(arm_target_action=target.tolist()),dict(mask=dict(name="mask_0000.npz")))
            self.assertTrue(v.anchor_check(*args))
            m["arm_loss"]+=.01;self.assertFalse(v.anchor_check(*args))
            (s/"anchor_probe.npz").write_bytes(b"tamper")
            with self.assertRaises(RuntimeError):v.anchor_check(*args)

    def test_probe_gates(self):
        m=dict(ppo_loss=1.,arm_loss=.1,lower_loss=0.,combined_loss=1.1,
               arm_left_mse=.1,arm_right_mse=.1,ppo_actor_grad_norm=.2,ppo_critic_grad_norm=2.,
               arm_actor_grad_norm=.3,lower_actor_grad_norm=0.,combined_actor_grad_norm=.5,combined_grad_norm=2.1,
               retention_sensitivity_loss=.0025,retention_sensitivity_grad_norm=.04,
               deterministic_mode_error=0.,squash_mode_error=0.,lower_teacher_max_error=0.,
               sample_approx_kl=0.,clip_fraction=0.,pose_rows=800.)
        self.assertTrue(v.probe_ok(m,True))
        for k,bad in (("arm_actor_grad_norm",0.),("retention_sensitivity_grad_norm",0.),
                      ("lower_teacher_max_error",.01),("sample_approx_kl",.05),("pose_rows",0),
                      ("combined_loss",9),("arm_loss",None)):
            self.assertFalse(v.probe_ok(dict(m,**{k:bad}),True),k)
        self.assertFalse(v.probe_ok(m,False))

    def test_distribution_source_pin_and_api_anchor(self):
        with TemporaryDirectory() as d:
            root=Path(d);net=root/"training/agents/ppo/networks.py"
            net.parent.mkdir(parents=True)
            dist=root/"training/distribution.py"
            net.write_text("def make_inference_fn(nets): pass\n")
            dist.write_text("class Distribution:\n    def mode(self, x): pass\n")
            boot=dict(origins={"brax":{"path":str(root/"__init__.py")}})
            ck=dict(parent_dependencies={"brax.training.agents.ppo.networks":
                                          dict(path=str(net),blob=v.abi.blob(net.read_bytes()))})
            got=v.distribution_pins(boot,ck)
            self.assertEqual(got["training/distribution.py"]["sha256"],terrain.sha(dist.read_bytes()))
            net.write_text("def make_inference_fn(nets): return 1\n")
            with self.assertRaisesRegex(RuntimeError,"V3_NETWORK_PIN"):v.distribution_pins(boot,ck)
            dist.write_text("def wrong(): pass\n")
            with self.assertRaisesRegex(RuntimeError,"V3_DISTRIBUTION_API"):v.distribution_pins(boot,ck)

    def test_probe_kernel_mock_autodiff_contract(self):
        # Tiny synthetic net + numerical finite differences, no JAX imports.
        # Executes the actual probe control flow; not a Brax/MJX substitute.
        Params=namedtuple("Params","policy value")
        def leaves(x):
            if isinstance(x,dict):return [v for y in x.values() for v in leaves(y)]
            if isinstance(x,tuple):return [v for y in x for v in leaves(y)]
            return [x]
        def grad_array(f,x):
            g=np.zeros_like(x);eps=1e-5
            for i in np.ndindex(x.shape):
                plus=x.copy();minus=x.copy();plus[i]+=eps;minus[i]-=eps
                g[i]=(f(plus)-f(minus))/(2*eps)
            return g
        def value_and_grad(fun,has_aux=False):
            def calc(x,*args):
                ret=fun(x,*args)
                def f(y):
                    z=fun(y,*args)
                    return z[0] if has_aux else z
                if isinstance(x,Params):
                    g=Params(grad_array(lambda p:f(Params(p,x.value)),x.policy),
                             grad_array(lambda p:f(Params(x.policy,p)),x.value))
                else:g=grad_array(f,x)
                return ret,g
            return calc
        def logits(norm,actor,obs):
            return np.broadcast_to(np.concatenate((actor,np.zeros(29))),obs["state"].shape[:-1]+(58,))
        dist=SimpleNamespace(mode=lambda l:np.tanh(l[...,:29]),
                             log_prob=lambda l,raw:np.zeros(raw.shape[:-1]))
        nets=SimpleNamespace(policy_network=SimpleNamespace(apply=logits),parametric_action_distribution=dist)
        def inference(n):
            return lambda params,deterministic:lambda obs,key:(dist.mode(logits(params[0],params[1],obs)),{})
        def stock(p,norm,data,key,**kw):
            loss=np.sum((p.policy-.1)**2)+np.sum(p.value**2)
            return loss,dict(stock_loss=loss)
        jax=SimpleNamespace(jit=lambda fn:fn,value_and_grad=value_and_grad,
                             lax=SimpleNamespace(stop_gradient=lambda x:x.copy()),
                             tree_util=SimpleNamespace(tree_map=lambda f,*x:f(*x),tree_leaves=leaves))
        optax=SimpleNamespace(global_norm=lambda tree:np.sqrt(sum(np.sum(np.asarray(x)**2) for x in leaves(tree))))
        api=dict(jax=jax,jp=np,optax=optax,losses=SimpleNamespace(compute_ppo_loss=stock,PPONetworkParams=Params),
                 networks=SimpleNamespace(make_inference_fn=inference))
        p=Params(np.zeros(29),np.zeros(1));obs=dict(state=np.zeros((2,3,103)))
        batch=SimpleNamespace(observation=obs,reward=np.zeros((2,3)),
            extras={"policy_extras":{"raw_action":np.zeros((2,3,29)),"log_prob":np.zeros((2,3))}})
        with patch.object(o.rt,"NATIVE_AUTHORIZED",True):
            fn=o.probe_kernel(api,nets,None,p.policy)
            m,finite,mu=fn(p,None,batch,dict(state=np.zeros((2,103))),np.array([1.,0.]),np.full(14,.3),0)
        m={k:float(x) for k,x in m.items()}
        self.assertTrue(v.probe_ok(m,bool(finite)))
        self.assertAlmostEqual(m["arm_loss"],.09)
        self.assertEqual(m["lower_loss"],0.)
        self.assertGreater(m["arm_actor_grad_norm"],0.)
        self.assertGreater(m["retention_sensitivity_grad_norm"],0.)
        np.testing.assert_array_equal(p.policy,np.zeros(29))
        np.testing.assert_array_equal(mu,np.zeros((2,29)))

    @unittest.skipUnless(os.getenv("LM2_V2_FIXTURE") and os.getenv("LM2_EVAL_FIXTURE"),"exact V2 and eval fixtures optional")
    def test_admission_uses_real_retained_materials(self):
        prior=Path(os.environ["LM2_V2_FIXTURE"]);evalslot=Path(os.environ["LM2_EVAL_FIXTURE"])
        old_plan=json.loads((prior/"plan.json").read_bytes())
        hist=json.loads((evalslot/"plan.json").read_bytes())
        evidence,plan=v.retained_v2(prior)
        retained=old.retained_evaluation(evalslot)
        current=dict(head="new-held",tree="new-tree")
        with patch.object(v,"source_check",return_value=current),patch.object(v,"retained_v2",return_value=(evidence,plan)),patch.object(v.ev,"SLOT",evalslot),patch.object(old,"retained_evaluation",return_value=retained),patch.object(v.ev,"admission_material",return_value=(hist,b"host",{},{})),patch.object(v.train,"retained_r2",return_value=plan["prior_r2"]),patch.object(old,"host_projection",return_value=old_plan["projection"]),patch.object(v,"distribution_pins",return_value={"synthetic":"host pin"}):
            held,raw,_,_=v.held_plan(None)
            self.assertEqual(held["source"],dict(head=v.HELD_SOURCE,tree=v.HELD_TREE))
            self.assertFalse(held["runtime_authorized"])
            self.assertEqual(terrain.sha(terrain.canonical(held["arm_target_action"])),v.HELD_TARGET_SHA)
            with self.assertRaisesRegex(RuntimeError,"V3_HELD_PLAN_SHA"):
                v.admission(None,current["head"])
            digest=terrain.sha(terrain.canonical(held))
            with patch.object(v,"HELD_PLAN_SHA",digest):
                actual,raw,_,_=v.admission(None,current["head"])
            self.assertEqual(actual["approved_host_plan_sha256"],digest)
            self.assertEqual(actual["approved_host_source"],held["source"])
            self.assertEqual(raw,b"host")
            self.assertEqual(actual["prior_v2"],evidence)
            self.assertEqual(actual["source"],current)
            self.assertTrue(actual["runtime_authorized"])
            self.assertFalse(actual["training_authorized"])
            self.assertEqual(actual["optimizer_updates"],0)
            self.assertEqual(len(actual["arm_target_action"]),14)
            with patch.object(old,"host_projection",return_value={"changed":"projection"}):
                with self.assertRaisesRegex(RuntimeError,"V3_HISTORICAL_PLAN"):v.admission(None,current["head"])

    @unittest.skipUnless(os.getenv("LM2_V2_FIXTURE"),"exact retained V2 optional")
    def test_real_retained_v2_and_target(self):
        root=Path(os.environ["LM2_V2_FIXTURE"])
        got,plan=v.retained_v2(root)
        self.assertEqual(got["training_gate_controls"],[6355,0,0,0])
        self.assertEqual(got["ledger"]["optimizer_updates"],160)
        self.assertEqual(got["checkpoint"]["policy"]["sha256"],v.V2_CHECKPOINT_SHA)
        x=o.target_action(plan["geometry"])
        self.assertEqual(x.shape,(14,))
        self.assertLess(float(np.max(np.abs(x))),.67)
        with patch.object(v,"V2_MANIFEST","wrong"):
            with self.assertRaisesRegex(RuntimeError,"V3_V2_MANIFEST"):v.retained_v2(root)


if __name__=="__main__":
    unittest.main()
