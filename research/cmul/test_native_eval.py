"""CPU-only regression: synthetic ledgers, not simulator/scientific evidence."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from . import native_eval as n

class NativeContract(unittest.TestCase):
    def setUp(self):
        self.plan=n.frozen_plan()
    def test_budget_and_labels(self):
        cm=n.schedule("cm2",self.plan);ul=n.schedule("ul2",self.plan)
        self.assertEqual((len(cm),sum(x["horizon"] for x in cm)),(24,3072))
        self.assertEqual((len(ul),sum(x["horizon"] for x in ul)),(4,828))
        for i in range(0,24,4):
            self.assertEqual(len({x["seed"] for x in cm[i:i+4]}),1)
        self.assertFalse(self.plan["runtime_authorized"])
        for k in range(128):
            np.testing.assert_array_equal(n.cm_target(self.plan["cm2"],"CONTACT_ON",k),
                                          n.cm_target(self.plan["cm2"],"WRONG_PART",k))
            np.testing.assert_array_equal(n.cm_target(self.plan["cm2"],"CONTACT_OFF",k),
                                          self.plan["cm2"]["q_target_nominal"])
        np.testing.assert_array_equal(n.cm_target(self.plan["cm2"],"CONTACT_ON",64),self.plan["cm2"]["q_target_reach"])
        np.testing.assert_array_equal(n.cm_target(self.plan["cm2"],"CONTACT_ON",127),self.plan["cm2"]["q_target_nominal"])
    def test_guard(self):
        lim=np.tile([-1.,1.],(29,1));q=np.zeros(29);f=q.copy();eff=np.ones(29)*10
        self.assertIsNone(n.violation("cm2",.8,0,q,lim,f,eff)[0])
        self.assertEqual(n.violation("cm2",.4,0,q,lim,f,eff)[0],"ROOT_GUARD")
        self.assertEqual(n.violation("ul2",.8,71,q,lim,f,eff)[0],"ROOT_GUARD")
        q[8]=1.01
        self.assertEqual(n.violation("cm2",.8,0,q,lim,f,eff)[0],"JOINT_LIMIT")
        q[8]=0;f[0]=10.06
        self.assertEqual(n.violation("ul2",.8,0,q,lim,f,eff)[0],"TORQUE_LIMIT")
        q[0]=np.nan
        with self.assertRaisesRegex(RuntimeError,"NONFINITE"):n.violation("cm2",.8,0,q,lim,f,eff)
    def test_journal_terminal_and_pending(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);n.episode_init(p)
            n.step_begin(p,0,np.zeros(29))
            with self.assertRaisesRegex(RuntimeError,"PENDING_CONTROL"):n.read_journal(p)
            n.step_end(p,0,dict(terminal="ROOT_GUARD"))
            self.assertEqual(len(n.read_journal(p)),1)
            n.step_begin(p,1,np.zeros(29));n.step_end(p,1,dict(terminal=None))
            with self.assertRaisesRegex(RuntimeError,"POST_TERMINAL"):n.read_journal(p)
            with self.assertRaisesRegex(RuntimeError,"JOURNAL_EXISTS"):n.episode_init(p)
    def test_journal_order(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);n.episode_init(p);n.step_begin(p,1,np.zeros(29));n.step_end(p,1,dict(terminal=None))
            with self.assertRaisesRegex(RuntimeError,"JOURNAL_ORDER"):n.read_journal(p)
    def synthetic(self,p,mode,stop=False):
        inv=dict(jnt_range=[[-4,4]]*30,jnt_actfrcrange=[[-1000,1000]]*30)
        n.write_new(p/"compiled.json",dict(compiled_limits=inv));n.episode_init(p)
        q=np.asarray(self.plan["cm2"]["qpos_reset"]);reason="HORIZON"
        for k in range(1 if stop else 128):
            action=n.cm_target(self.plan["cm2"],mode,k);n.step_begin(p,k,action)
            trace=[]
            for j in range(1 if stop else 10):
                qnow=q.copy()
                if stop:qnow[2]=.3
                f=2. if mode in ("CONTACT_ON","WRONG_PART") and 64<=k<96 else 0.
                cs=[dict(geom1="floor",geom2="left_foot",normal_N=20.)]
                if f:cs.append(dict(geom1="cm2_part_A",geom2="left_hand_collision",normal_N=f))
                trace.append(dict(qpos=qnow.tolist(),qvel=[0.]*35,torque=[0.]*29,time=(k*10+j+1)*.002,
                                  root_height=float(qnow[2]),root_tilt=n.tilt_deg(qnow[3:7]),joint_excess=0.,force_excess=0.,
                                  pair_A=f,pair_B=0.,total_part_force=f,unwanted=0.,self_force=0.,foot_support=1,
                                  foot_xy_speed=[0.,0.],contact_records=cs))
            n.step_end(p,k,dict(terminal="ROOT_GUARD" if stop else None,substeps=len(trace),trace=trace))
        n.episode_end(p,"ROOT_GUARD" if stop else reason,dict(qpos=q.tolist(),qvel=[0.]*35,clock=0))
        dispatch=dict(horizon=128,mode=mode,seed=1)
        return inv,dispatch
    def test_pair_labels_with_same_trajectory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for mode in n.CM_MODES:
                p=root/mode;p.mkdir();inv,ds=self.synthetic(p,mode)
                rows.append(n.replay_episode("cm2",p,ds,self.plan,cm_inventory=inv))
            self.assertEqual(rows[2]["trace_sha256"],rows[3]["trace_sha256"])
            self.assertTrue(rows[2]["contact_gate"]);self.assertEqual(rows[2]["hold_dwell_controls"],32)
            self.assertFalse(rows[3]["contact_gate"])
            self.assertEqual(n.disposition("cm2",rows),"PASS_SCRIPTED_CONTACT_SCREEN")
    def test_physical_stop_is_not_full_horizon(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);inv,ds=self.synthetic(p,"CONTACT_ON",stop=True)
            row=n.replay_episode("cm2",p,ds,self.plan,cm_inventory=inv)
            self.assertEqual((row["charged_controls"],row["actual_controls"],row["physics_substeps"]),(128,1,1))
            self.assertFalse(row["contact_gate"]);self.assertFalse(row["survived"])
    def test_rehash_forged_contact_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);inv,ds=self.synthetic(p,"CONTACT_ON",stop=True)
            j=p/"journal.jsonl";events=[json.loads(x) for x in j.read_text().splitlines()]
            events[1]["trace"][0]["pair_A"]=5.
            j.write_bytes(b"".join(n.h.canonical(e) for e in events))
            r=p/"result.json";result=json.loads(r.read_bytes());result["journal_sha256"]=n.raw_sha(j);r.write_bytes(n.h.canonical(result))
            with self.assertRaisesRegex(RuntimeError,"PAIR_SUM"):n.replay_episode("cm2",p,ds,self.plan,cm_inventory=inv)
    def test_ul_hold_never_grasp_pass(self):
        self.assertEqual(n.disposition("ul2",[dict(survived=True)]*4),"HOLD_PAIR_CONTACT_EVIDENCE")
        self.assertEqual(n.disposition("ul2",[dict(survived=False)]),"HOLD_TRACKING_OR_SAFETY")

if __name__=="__main__":unittest.main()
