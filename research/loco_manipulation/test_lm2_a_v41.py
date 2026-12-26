"""CPU checks, no simulator startup or parameter updates."""
import os
import unittest
import numpy as np
from pathlib import Path
from . import lm2_a_v41_run as r
from .test_lm2_a_v4_run import metrics
v=r.v
S=v.stage("C1")
def sample(error=.0,clock=0,seeded=1,terminal=False,z=.0):
    pair=np.full(2,error)
    val=np.asarray(0.)
    return v.reward_terms(np,S,pair,pair,val,val,np.zeros(36),np.zeros(35),
        np.zeros(29),np.zeros(29),np.zeros(29),np.asarray(1.),val,
        np.asarray(clock),np.asarray(clock),np.asarray(terminal),seeded=seeded,absolute_z=np.asarray(z))

class Checks(unittest.TestCase):
    def test_weights(self):
        for i,w in enumerate(v.JOINT):
            x=np.zeros((1,29));x[0,15+i]=1
            self.assertAlmostEqual(v.weighted_arm(np,x,np.zeros(14),np.ones(1))[0],.75*w/sum(v.JOINT))
    def test_departure(self):
        self.assertGreater(sample()[0]["departure"],0)
        self.assertEqual(sample(seeded=0)[0]["departure"],0)
        self.assertEqual(sample(clock=1)[0]["departure"],0)
    def test_caps(self):
        self.assertAlmostEqual(sum(sample(clock=24)[1].values()),.06)
        self.assertTrue(all(x<=0 for x in sample(terminal=True)[1].values()))
        self.assertEqual(sample(clock=3)[0]["hold"],4/25)
        self.assertLess(sample(.2,z=.17)[0]["geometry"],.5)
        self.assertGreater(sample(.2)[0]["soft_hold"],0)
        self.assertEqual(sample(.2)[0]["hold"],0)
    def test_audit(self):
        raw,parts,tele=sample()
        ex={**{"lm2_v4_raw_"+k:x for k,x in raw.items()},
            **{"lm2_v4_reward_"+k:x for k,x in parts.items()},
            **{"lm2_v4_"+k:x for k,x in tele.items()},**dict.fromkeys(v.PRE,0.)}
        ex[v.PRE[-1]]=1.
        ex.update(lm2_valid=1,lm2_pose_seed=1,lm2_terminal=np.asarray(0),lm2_delta=sum(parts.values()),
            lm2_left_error=0.,lm2_right_error=0.,lm2_left_tilt=0.,lm2_right_tilt=0.,
            lm2_torque=0.,lm2_orientation=1.,lm2_native_reward=0.)
        self.assertTrue(v.reward_audit(S,np,ex,ex["lm2_delta"]))
        ex["lm2_pose_seed"]=0
        self.assertFalse(v.reward_audit(S,np,ex,ex["lm2_delta"]))
    def test_gradient_gate(self):
        m=dict(metrics(),fk_loss=.4,ik_loss=.2)
        self.assertEqual(v.gradient_admission(m,2.,True,1.25e-5)[0],"UPDATE")
        m["fk_loss"]=.5
        self.assertEqual(v.gradient_admission(m,2.,True,1.25e-5)[0],"HARD_INVALID")
    def test_budget(self):
        self.assertEqual(sum(x["physical_controls"] for x in r.schedule()),1311232)
        self.assertEqual(sum(x["optimizer_attempts"] for x in r.schedule()),96)
        self.assertEqual(r.contract()["parent"]["policy_sha256"],r.a.R38_POLICY_SHA256)
        self.assertFalse(r.contract()["matched_eval_authorized"])
        self.assertEqual(r.fit.make_kernels.__globals__["v"],v)
        self.assertTrue(set(v.PRE)<=v.binding_namespace("C1")["TERMINAL_FIELDS"])
        self.assertEqual(len(set(r.fit.EXTRAS)),len(r.fit.EXTRAS))
    def test_numerical(self):
        u=np.linspace(-.2,.25,29)[None,:]
        def loss(z):return v.task_loss(np,z,np.array([[.03,-.02,.073]]),np.array([[0.,0.,1.]]),np.ones(1))
        def grad(h):return np.array([(loss(u+h*b)-loss(u-h*b))/(2*h) for b in np.eye(29)])
        a=grad(1e-5)
        np.testing.assert_allclose(a,grad(1e-4),atol=1e-6)
        self.assertTrue(np.all(a[:15]==0))
        self.assertLess(loss(u-.01*a),loss(u))
    @unittest.skipUnless(os.getenv("LM41_EVAL"),"optional retained evaluation")
    def test_trace(self):
        s=Path(os.environ["LM41_EVAL"])
        p,_=r.evidence(s)
        q=np.array(p["geometry"]["pose_target"])
        e,_=v.forward(np,q[15:],q[12:15],np.array([0.,0.,1.]))
        self.assertLess(np.linalg.norm(e,axis=-1).max(),5e-6)
        for i in range(4):
            with np.load(s/f"trace_{i:02d}.npz") as t:
                q=t["qpos"].astype(float)
                w,x,y,z=q[...,3:7].transpose(2,0,1)
                up=np.stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1)
                err,cos=v.forward(np,q[...,22:],q[...,19:22],up)
                self.assertLess(np.abs(np.linalg.norm(err,axis=-1)-t["holder_error"]).mean(),.003)
                self.assertLess(np.abs(np.arccos(np.clip(cos,-1,1))-t["world_tilt"]).mean(),.012)
                ctx=dict(zip(v.PRE,[*q[...,19:22].transpose(2,0,1),*up.transpose(2,0,1)]))
                u=t["action"]
                m=v.aux_loss(np,u[:,0],np.ones(8),u,t["valid"],t["steps"]-1,u,r.old.obj.target_action(p["geometry"]),ctx)
                self.assertTrue(np.isfinite(m["fk_loss"]) and m["retention_loss"]==0)
    def test_departure_integrity(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        action=np.zeros((2,1,29))
        raw=np.array([[np.mean((np.asarray(v.DEFAULT)-v.IK)**2)],[0.]])
        ex=dict(lm2_pose_seed=np.array([[1],[0]]),lm2_v4_preclock=np.zeros((2,1)),lm2_v4_raw_departure=raw)
        data=SimpleNamespace(action=action,extras={"state_extras":ex})
        with patch.object(r.fit,"_original_audit",return_value=True):
            self.assertTrue(r.fit.audit(None,None,data,None,1,"collect"))
            raw[0]=0.
            with self.assertRaisesRegex(RuntimeError,"V41_DEPARTURE"):r.fit.audit(None,None,data,None,1,"collect")
    def test_json_roundtrip(self):
        import json
        from unittest.mock import patch
        c=r.contract()
        p=dict(training=json.loads(r.terrain.canonical(c)),training_authorized=True,runtime_authorized=True,matched_eval_authorized=False)
        with patch.object(r.rt,"NATIVE_AUTHORIZED",True):
            r.fit.fit_authority(p,c)
            p["training"]["reward"]["weights"]["geometry"]=0.
            with self.assertRaises(RuntimeError):r.fit.fit_authority(p,c)
