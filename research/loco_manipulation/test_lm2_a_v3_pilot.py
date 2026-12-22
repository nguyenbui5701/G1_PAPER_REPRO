"""CPU-only tests of admission, controller, frozen anchor and pilot ledger."""
from collections import namedtuple
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from . import lm2_a_v3_pilot as p, lm2_a_v3_fit as f, lm2_a_v3 as v
from . import lm2_a_v3_objective as o, lm2_a_train as t, lm2_a_ppo as ppo
from research.active_recovery import terrain_runtime as terrain


def metrics(kl=.01):
    return dict(ppo_loss=.1,arm_loss=.2,lower_loss=.01,combined_loss=.31,
                arm_left_mse=.25,arm_right_mse=.1,diagnostic_approx_kl=kl,
                diagnostic_clip_fraction=.15,pose_rows=760.)


class PilotTests(unittest.TestCase):
    def test_exact_budget_and_prospective(self):
        c=p.contract()
        self.assertEqual(p.PHYSICAL,1052576);self.assertEqual(p.ATTEMPTS,96)
        self.assertEqual(c["ppo"],o.pilot_contract()["ppo"])
        self.assertEqual(c["checkpoint_normalizer_counts"],[447741952])
        self.assertEqual(c["checkpoint_optimizer_updates"],[96])
        self.assertEqual(c["native_controls_authorized"],1052576)
        self.assertFalse(c["matched_eval_authorized"]);self.assertTrue(c["training_authorized"])
        self.assertFalse(p.contract(False)["training_authorized"])
        self.assertEqual(p.contract(False)["optimizer_updates_authorized"],0)
        self.assertEqual(len(p.schedule()),102)
        self.assertEqual(sum(x["physical_controls"] for x in p.schedule()),p.PHYSICAL)
        self.assertEqual(sum(x["optimizer_attempts"] for x in p.schedule()),96)
        self.assertEqual([x["rollout"] for x in p.schedule() if x["kind"]=="eval"],[0,4])
        self.assertEqual({x["pass_id"] for x in p.schedule() if x["kind"]=="sgd"},{0,1,2})
        self.assertNotEqual(p.SLOT,v.SLOT)

    def test_kl_and_finite_gate(self):
        self.assertTrue(f.update_allowed(metrics(.03),2.,True,5e-5))
        for bad in (.030001, float("nan"),-.01):
            self.assertFalse(f.update_allowed(metrics(bad),2.,True,5e-5))
        self.assertFalse(f.update_allowed(metrics(),float("inf"),True,5e-5))
        self.assertFalse(f.update_allowed(metrics(),2.,False,5e-5))
        self.assertFalse(f.update_allowed(metrics(),2.,True,1e-4))
        self.assertFalse(f.update_allowed(dict(metrics(),pose_rows=0),2.,True,5e-5))
        self.assertFalse(f.update_allowed(dict(metrics(),combined_loss=50),2.,True,5e-5))
        with self.assertRaisesRegex(RuntimeError,"V3_PILOT_SGD_REPLAY"):
            p.replay_sgd(dict(loss=metrics(.04),grad_norm=1.,learning_rate=5e-5))

    def test_lr_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            slot=Path(d)
            rows=[x for x in p.schedule() if x["kind"]=="sgd"][:16]
            for r in rows:
                pass_id=r["pass_id"];lr=5e-5 if pass_id==0 else 2.5e-5
                kl=.025 if pass_id==0 else .004
                terrain.record(t.evpath(slot,r["index"],"result"),
                    dict(ok=True,report=dict(learning_rate=lr,loss=metrics(kl))))
            for i,(kl,lr,nxt) in enumerate(((.025,5e-5,2.5e-5),(.004,2.5e-5,3.125e-5))):
                terrain.record(slot/f"lr_01_{i}.json",dict(rollout=1,pass_id=i,mean_kl=float(np.mean([kl]*8)),
                                                         learning_rate=lr,next_learning_rate=nxt))
            records,lr=p.replay_lr(slot)
            self.assertEqual(len(records),2);self.assertEqual(lr,3.125e-5)
            path=slot/"lr_01_1.json";r=json.loads(path.read_bytes());r["next_learning_rate"]=.1
            path.write_bytes(terrain.canonical(r))
            with self.assertRaisesRegex(RuntimeError,"V3_PILOT_LR_RECEIPT"):p.replay_lr(slot)

    def test_ledger_order_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d);l=p.Ledger(s)
            with self.assertRaisesRegex(RuntimeError,"PPO_LEDGER_ORDER"):l.begin("sgd",1,0,0)
            i=l.begin("eval",0);l.end(i,False,{})
            with self.assertRaisesRegex(RuntimeError,"PPO_LEDGER_CLOSED"):l.begin("collect",1)

    def test_anchor_bank_replay_and_mode_improvement(self):
        with tempfile.TemporaryDirectory() as d:
            s=Path(d)
            obs={name:np.zeros((ppo.N,dim),np.float32) for name,dim in p.abi.OBS.items()}
            cmd=np.zeros((ppo.N,3),np.float32);pose=np.arange(ppo.N)%2;target=np.full(14,.4,np.float32)
            rec=f.anchor_bank(s,obs,pose,cmd,target)
            _,m,y=f.read_anchor(s,rec,target)
            mode=np.zeros((ppo.N,29),np.float32)
            r=f.anchor_review(s,0,mode,m,y)
            terrain.record(s/"anchor_review_00.json",r)
            self.assertEqual(f.replay_anchor_review(s,0,m,y),r)
            mode[:,15:]=.2;after=f.anchor_metrics(mode,m,y)
            self.assertLess(after["arm_loss"],r["metrics"]["arm_loss"])
            with self.assertRaisesRegex(RuntimeError,"V3_FIT_BANK_REPLAY"):f.read_anchor(s,rec,target+.1)
            (s/"anchor_mode_00.npz").write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):f.replay_anchor_review(s,0,m,y)

    def test_permutation_exact_partition(self):
        ids=np.random.default_rng(1).permutation(ppo.N).astype(np.int32).reshape(ppo.M,ppo.B)
        self.assertTrue(f.permutation_ok(ids))
        ids[0,0]=ids[0,1];self.assertFalse(f.permutation_ok(ids))

    def test_conditional_gradient_gate_requires_exact_preflight(self):
        with patch.object(p,"source_check",return_value={}),patch.object(p,"retained_preflight",side_effect=RuntimeError("BAD_PREFLIGHT")),patch.object(v,"held_plan") as h,patch.object(p.rt,"gpu_sample") as gpu:
            with self.assertRaisesRegex(RuntimeError,"BAD_PREFLIGHT"):p.supervise(None,"head")
            h.assert_not_called();gpu.assert_not_called()

    def test_no_reopen_or_native_without_claim(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);slot=root/"used";slot.mkdir()
            terminal=slot/"terminal.json";terminal.write_text("original")
            with patch.object(p,"SLOT",slot),patch.object(terrain,"STORAGE",root),patch.object(p,"admission",return_value=({},b"",{},{})),patch.object(t.shutil,"disk_usage",return_value=SimpleNamespace(free=p.rt.FREE_RESERVE)),patch.object(p.rt,"gpu_sample") as gpu,patch.object(t.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"PPO_SLOT_CONSUMED"):p.supervise(None,"valid")
                gpu.assert_not_called();spawn.assert_not_called()
                self.assertEqual(terminal.read_text(),"original")
            raw=terrain.canonical(dict(training_authorized=True,runtime_authorized=True))
            (slot/"plan.json").write_bytes(raw)
            terrain.record(slot/"claim.json",dict(supervisor_pid=-1,token="wrong",plan_sha256=terrain.sha(raw)))
            with patch.object(p,"SLOT",slot),patch.object(p,"admission") as admit,patch.object(p.rt,"gpu_sample") as gpu:
                with self.assertRaisesRegex(RuntimeError,"PPO_CLAIM"):p.worker(slot,"wrong")
                admit.assert_not_called();gpu.assert_not_called()

    def test_mock_objective_and_lr_scaling(self):
        Params=namedtuple("Params","policy value")
        Adam=namedtuple("Adam","count mu nu")
        def leaves(x,**kwargs):
            return [x] if isinstance(x,Adam) else ([z for y in x for z in leaves(y)] if isinstance(x,tuple)
                else [z for y in x.values() for z in leaves(y)] if isinstance(x,dict) else [x])
        def tree_map(fn,*x):
            if isinstance(x[0],Params):return Params(*(tree_map(fn,*[y[i] for y in x]) for i in range(2)))
            return fn(*x)
        def value_and_grad(fun,has_aux=False):
            def calc(p,*args):
                ret=fun(p,*args)
                def diff(field):
                    x=getattr(p,field);g=np.zeros_like(x)
                    for i in np.ndindex(x.shape):
                        a=x.copy();b=x.copy();a[i]+=1e-5;b[i]-=1e-5
                        g[i]=(fun(p._replace(**{field:a}),*args)[0]-fun(p._replace(**{field:b}),*args)[0])/2e-5
                    return g
                return ret,Params(diff("policy"),diff("value"))
            return calc
        jax=SimpleNamespace(jit=lambda fn:fn,value_and_grad=value_and_grad,
                  lax=SimpleNamespace(stop_gradient=lambda x:x.copy()),
                  tree_util=SimpleNamespace(tree_leaves=leaves,tree_map=tree_map))
        def logits(norm,actor,obs):
            return np.broadcast_to(np.concatenate((actor,np.zeros(29))),obs["state"].shape[:-1]+(58,))
        dist=SimpleNamespace(mode=lambda x:np.tanh(x[...,:29]),log_prob=lambda x,raw:np.zeros(raw.shape[:-1]))
        nets=SimpleNamespace(policy_network=SimpleNamespace(apply=logits),parametric_action_distribution=dist)
        def stock(p,norm,data,key,**kw):
            loss=np.sum((p.policy-.1)**2)+np.sum(p.value**2)
            return loss,dict(stock_loss=loss)
        # Only testing dynamic scale and control flow, NOT Optax Adam math.
        class Tx:
            def update(self,g,s):return g,Adam(s.count+1,np.zeros(1),np.zeros(1))
        ox=SimpleNamespace(chain=lambda *args:Tx(),clip_by_global_norm=lambda *a:None,scale_by_adam=lambda:None,
            global_norm=lambda tree:np.sqrt(sum(np.sum(np.asarray(x)**2) for x in leaves(tree))),
            apply_updates=lambda p,d:tree_map(lambda x,y:x+y,p,d),ScaleByAdamState=Adam)
        api=dict(jax=jax,jp=np,optax=ox,losses=SimpleNamespace(compute_ppo_loss=stock))
        par=Params(np.zeros(29),np.zeros(1));obs=dict(state=np.zeros((2,3,103)))
        batch=SimpleNamespace(observation=obs,reward=np.zeros((2,3)),
                  extras={"policy_extras":{"raw_action":np.zeros((2,3,29)),"log_prob":np.zeros((2,3))}})
        with patch.object(f.rt,"NATIVE_AUTHORIZED",True):
            k=f.make_v3_kernels(api,nets,None,par.policy)
            grads,m,gn,ok=k["gradient"](par,None,batch,dict(state=np.zeros((2,103))),
                      np.array([1.,0.]),np.full(14,.3),0)
        self.assertTrue(ok);self.assertAlmostEqual(m["arm_loss"],.09);self.assertEqual(m["lower_loss"],0.)
        self.assertTrue(np.all(grads.policy[15:]<grads.policy[:14]))
        # Replace fake finite_tree for fake Adam namedtuple container only.
        with patch.object(f.b,"finite_tree",return_value=True):
            z=Adam(0,np.zeros(1),np.zeros(1))
            a,_,count,ok=k["update"](par,z,grads,5e-5)
            b,_,_,_=k["update"](par,z,grads,2.5e-5)
        self.assertEqual(count,1);self.assertTrue(ok)
        np.testing.assert_allclose(a.policy,2*b.policy)
        np.testing.assert_array_equal(par.policy,np.zeros(29))

    @unittest.skipUnless(os.getenv("LM2_V3_FIXTURE"),"actual V3 preflight optional")
    def test_actual_preflight_and_admission(self):
        root=Path(os.environ["LM2_V3_FIXTURE"])
        evidence,old=p.retained_preflight(root)
        self.assertTrue(evidence["gradient_ok"])
        self.assertAlmostEqual(evidence["gradient"]["arm_actor_grad_norm"],2.2347116470336914)
        held=dict(old)
        for key in ("approved_host_source","approved_host_plan_sha256"):held.pop(key)
        held.update(source=old["approved_host_source"],preflight=v.contract(False),runtime_authorized=False)
        with patch.object(p,"source_check",return_value={"head":"new","tree":"tree"}),patch.object(p,"retained_preflight",return_value=(evidence,old)),patch.object(v,"held_plan",return_value=(held,b"host",{},{})):
            live,_,_,_=p.admission(None,"new")
            self.assertEqual(live["training"],p.contract())
            self.assertTrue(live["training_authorized"]);self.assertFalse(live["matched_eval_authorized"])
            self.assertEqual(live["arm_target_action"],old["arm_target_action"])
            self.assertEqual(live["approved_preflight_plan_sha256"],p.PREFLIGHT_PLAN)
            with patch.object(v,"held_plan",return_value=(dict(held,projection={}),b"host",{},{})):
                with self.assertRaisesRegex(RuntimeError,"V3_HELD_PLAN_SHA"):p.admission(None,"new")
        with patch.object(p,"PREFLIGHT_MANIFEST","bad"):
            with self.assertRaisesRegex(RuntimeError,"V3_PILOT_PREFLIGHT_MANIFEST"):p.retained_preflight(root)


if __name__=="__main__":unittest.main()
