"""CPU-only regression: synthetic ledgers, not simulator/scientific evidence."""
import json
import os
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


class UL2BContract(unittest.TestCase):
    def setUp(self):
        from . import ul2b as b
        self.b=b
    def test_budget_separate_slot(self):
        b=self.b;plan=n.frozen_plan();ds=n.schedule("ul2b",plan)
        self.assertEqual((len(ds),sum(x["horizon"] for x in ds)),(4,828))
        self.assertEqual([d["seed"] for d in ds],plan["ul2"]["seeds"])
        self.assertNotEqual(n.slot_path(Path("/tmp"),"ul2"),n.slot_path(Path("/tmp"),"ul2b"))
        self.assertEqual(n.phase_sha("ul2b"),b.contract_sha())
        self.assertIn(b.contract_sha(),Path(n.ROOT/"research/cmul/launch.sh").read_text())
        self.assertFalse(b.contract()["runtime_authorized"])
    def test_quats_identity_rotation(self):
        b=self.b
        q=np.array([0,0,np.sqrt(.5),np.sqrt(.5)])
        np.testing.assert_allclose(b.rotate(q,[1,0,0]),[0,1,0],atol=1e-7)
        np.testing.assert_allclose(b.qmul(q,b.qinv(q)),[0,0,0,1],atol=1e-7)
    def scene(self):
        v=np.zeros(630,np.float32);v[2]=.8;v[6]=1;v[73]=.5;v[77]=1
        v[84:201]=np.tile([0,0,.8],39);v[201:357]=np.tile([0,0,0,1],39)
        return v,np.zeros((39,3),np.float32),np.zeros((256,3),np.float32)
    def test_full_observation_layout_history_masks(self):
        b=self.b;v,net,points=self.scene();ref=v.copy();ref[84:201]+=0.02;ref[71]+=.2
        ref[619]=1;net[28,0]=2
        a=np.linspace(-.2,.2,29,dtype=np.float32);q=np.full(29,.07,np.float32);qd=q*.5
        o=b.observation(v,net,ref,ref,a,q,qd,points)
        self.assertEqual(o.shape,(4052,));np.testing.assert_array_equal(o[:2026],o[2026:])
        self.assertEqual(o[583+28],1)
        np.testing.assert_allclose(o[1597:1626],a)
        np.testing.assert_array_equal(o[1684:1713],np.zeros(29))
        np.testing.assert_array_equal(o[1713:1742],q)
        np.testing.assert_array_equal(o[1742:1771],qd)
        masked=b.masked_ablation(o)
        self.assertGreater(np.linalg.norm(o[1771:2026]),0)
        np.testing.assert_array_equal(masked[1771:2026],0)
        np.testing.assert_array_equal(masked[583:622],0)
    def test_pair_no_false_ground_contact(self):
        b=self.b;gbody=[28,38,39,-1,4]
        rows=[[0,3,3.,[0,0,3.]],[1,2,2.,[2,0,0]],[0,2,1.5,[0,1.5,0]],[4,2,4.,[0,0,4.]]]
        net,pair,floor,other=b.contact_summary(rows,gbody)
        np.testing.assert_array_equal(pair,[1.5,2.]);self.assertEqual(floor,0);self.assertEqual(other,4.)
        np.testing.assert_allclose(net[39],[2,1.5,4])
        with self.assertRaisesRegex(RuntimeError,"CONTACT_VECTOR"):b.contact_summary([[0,2,3.,[0,0,.1]]],gbody)
    def test_source_stop_grace_and_miss(self):
        b=self.b;v,net,points=self.scene();ref=v.copy();ref[619]=1
        miss=np.zeros(2,np.int64)
        for k in range(1,22):
            reason,miss,_=b.source_stop(v,net,ref,points,miss,k)
            self.assertEqual(reason,"SOURCE_CONTACT_DWELL" if k==21 else None)
        ref[71]+=2
        self.assertIsNone(b.source_stop(v,net,ref,points,np.zeros(2,np.int64),20)[0])
        self.assertEqual(b.source_stop(v,net,ref,points,np.zeros(2,np.int64),21)[0],"SOURCE_KINEMATIC_IG")
    def test_disposition_never_scientific_grasp(self):
        self.assertEqual(n.disposition("ul2b",[dict(survived=False)]),"HOLD_TRACKING_OR_SAFETY")
        self.assertEqual(n.disposition("ul2b",[dict(survived=True,bilateral_reference_pair_no_floor_dwell_controls=9)]),"HOLD_BILATERAL_CONTACT")
        self.assertEqual(n.disposition("ul2b",[dict(survived=True,bilateral_reference_pair_no_floor_dwell_controls=10)]),"PAIR_CONTACT_SCREEN_REVIEW")

    @unittest.skipUnless(os.environ.get("CMUL_ULB_TEST_SOURCE"),"optional real pinned asset static regression")
    def test_real_static_compile_and_replay_fixture(self):
        from types import SimpleNamespace
        b=self.b;plan=n.frozen_plan()
        args=SimpleNamespace(ul_source=Path(os.environ["CMUL_ULB_TEST_SOURCE"]),clip=Path(os.environ["CMUL_ULB_TEST_CLIP"]),teacher=Path(os.environ["CMUL_ULB_TEST_TEACHER"]))
        mat=b.pinned_material(args,plan,native=False)
        receipt=b.preflight(args,plan,native=False)
        self.assertEqual(receipt["physics_substeps"],0)
        mj,m,ids,obj,jpos,jvel,points,inv,xml=b.build_model(args,mat)
        clip,model,norm,amp,order,lim,eff=mat
        data=mj.MjData(m);b.reset(mj,m,data,clip,jpos,jvel,np.asarray(inv["joint_ranges"]))
        records,(net,pair,floor,other)=b.contacts(mj,m,data,inv["geom_body"])
        v=b.pose_state(mj,m,data,ids,obj,jpos,jvel,net[:39]);zeros=np.zeros(29,np.float32)
        obs=b.observation(v,net[:39],clip[1],clip[16],zeros,zeros,zeros,points)
        action=b.h.forward(model,norm,obs[None])[1][0];target=3*action.astype(np.float64)
        # Synthetic, deliberately failed edge; no mj_step. Does not claim physical evidence.
        q=v[13:42].astype(float);qd=v[42:71].astype(float)
        tau=np.clip((target-q)*b.KP-qd*b.KD,-eff*.8,eff*.8);post=v.copy();post[2]=.2;post[86]=.2;post[591:]=0
        postnet=np.zeros((40,3));reason,gap,fx,tilt=b.guard(post[:7].astype(float),q,np.asarray(inv["joint_ranges"]),tau,eff*.8,postnet)
        self.assertEqual(reason,"ROOT_GUARD")
        with tempfile.TemporaryDirectory() as tmp:
            ep=Path(tmp);n.write_new(ep/"compiled.json",inv);n.episode_init(ep)
            n.step_begin(ep,0,action)
            trace=dict(time=.001,root=post[:7].astype(float).tolist(),q_before=q.tolist(),qd_before=qd.tolist(),q=q.tolist(),qd=qd.tolist(),torque=tau.tolist(),
                contact_records=[],pair_normal_N=[0.,0.],object_floor_normal_N=0.,object_other_normal_N=0.,root_height=float(post[2]),root_tilt=tilt,joint_excess=gap,force_excess=fx)
            delta=float(np.sqrt(np.mean((b.h.forward(model,norm,b.masked_ablation(obs)[None])[1][0]-action)**2)))
            n.step_end(ep,0,dict(substeps=1,trace=[trace],terminal=reason,source_stop=None,frame_after=None,reference_sha256=None,
                               actor_parity_max=float(np.max(np.abs(action-b.actor64(model,norm,obs)))),masked_action_delta_rms=delta,target_excess=float(max(0,np.max(lim[:,0]-target),np.max(target-lim[:,1])))))
            path=ep/"observations.npz"
            np.savez_compressed(path,pre_state=v[None],post_state=post[None],pre_net=net[:39].astype(np.float32)[None],post_net=postnet[:39].astype(np.float32)[None],obs=obs[None],action=action[None])
            reset=dict(state=v.tolist(),net=net.tolist(),contacts=records,clock=0)
            n.episode_end(ep,reason,reset,dict(observations_sha256=n.raw_sha(path),clip_sha256=b.h.CLIP_SHA,contract_sha256=b.contract_sha()))
            dispatch=n.schedule("ul2b",plan)[0]
            row=n.replay_episode("ul2b",ep,dispatch,plan,ul_material=(mat,points,inv))
            self.assertEqual((row["charged_controls"],row["actual_controls"],row["valid_full_controls"]),(207,1,0))
            self.assertFalse(row["survived"])
            # Even with recalculated SHA, a dishonest pair aggregate is rejected.
            j=ep/"journal.jsonl";events=[json.loads(x) for x in j.read_text().splitlines()];events[1]["trace"][0]["pair_normal_N"]=[5,5]
            j.write_bytes(b"".join(b.h.canonical(e) for e in events));r=ep/"result.json";res=json.loads(r.read_bytes());res["journal_sha256"]=n.raw_sha(j);r.write_bytes(b.h.canonical(res))
            with self.assertRaisesRegex(RuntimeError,"PAIR_REPLAY"):n.replay_episode("ul2b",ep,dispatch,plan,ul_material=(mat,points,inv))
        self.assertEqual(data.time,0)

if __name__=="__main__":unittest.main()
