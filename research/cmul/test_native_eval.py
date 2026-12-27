"""CPU-only regression: synthetic ledgers, not simulator/scientific evidence."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from importlib.machinery import ModuleSpec
from pathlib import Path
import numpy as np
from . import native_eval as n

class NativeContract(unittest.TestCase):
    def setUp(self):
        self.plan=n.frozen_plan()
    def test_cm_r38_cpu_cuda_namespace(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            spec=ModuleSpec("nvidia.cuda_nvcc",None,is_package=True)
            spec.submodule_search_locations=[d]
            with mock.patch("importlib.util.find_spec",return_value=spec):
                n.cm_r38_cpu_cuda_path()
                self.assertEqual(os.environ["CUDA_ROOT"],str(Path(d).resolve()))
                # Exact explicit value must never be overwritten.
                os.environ["CUDA_ROOT"]="/configured/cuda"
                n.cm_r38_cpu_cuda_path()
                self.assertEqual(os.environ["CUDA_ROOT"],"/configured/cuda")
            del os.environ["CUDA_ROOT"]
            with mock.patch("importlib.util.find_spec",return_value=None):
                n.cm_r38_cpu_cuda_path()
                self.assertNotIn("CUDA_ROOT",os.environ)
            with mock.patch("importlib.util.find_spec",side_effect=ModuleNotFoundError(name="nvidia")):
                n.cm_r38_cpu_cuda_path()
                self.assertNotIn("CUDA_ROOT",os.environ)
            spec.origin=str(Path(d)/"__init__.py")
            with mock.patch("importlib.util.find_spec",return_value=spec):
                n.cm_r38_cpu_cuda_path()
                self.assertNotIn("CUDA_ROOT",os.environ)
            spec.origin=None
            other=Path(d)/"other";other.mkdir()
            spec.submodule_search_locations=[d,str(other)]
            with mock.patch("importlib.util.find_spec",return_value=spec):
                with self.assertRaisesRegex(RuntimeError,"CM_R38_CUDA_NAMESPACE_PATH_SET_CUDA_ROOT"):
                    n.cm_r38_cpu_cuda_path()
                self.assertNotIn("CUDA_ROOT",os.environ)
    def test_cm_r38_launcher_overlay_and_worker_environment(self):
        # Isolated shell fixture, fake interpreter, no JAX import or physics.
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            repo=base/"repo";launcher=repo/"research/cmul/launch.sh"
            launcher.parent.mkdir(parents=True)
            lab=base/"G1_M3_7_G1_MJX_GPU_ONE_STEP_V1"
            src=(Path(n.__file__).with_name("launch.sh")).read_text()
            old="lab=/home/labrobot/nguyenbui/humanoid/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1"
            self.assertEqual(src.count(old),1)
            launcher.write_text(src.replace(old,"lab="+str(lab)))
            overlays=[
                base/"G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615",
                base/"G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924",
                base/"G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764",
                lab/"source/mujoco_playground_2025",repo]
            for path in overlays:path.mkdir(parents=True,exist_ok=True)
            fake=base/"fake_python"
            fake.write_text("#!"+sys.executable+"\nimport json,os; print(json.dumps(dict(os.environ)))\n")
            fake.chmod(0o700)
            env=dict(os.environ,CMUL_PY_CM=str(fake),CMUL_PY_ULB=str(fake),
                     CMUL_PLAYGROUND=str(overlays[3]),CMUL_STORAGE=str(base),
                     PYTHONPATH="/ambient",JAX_PLATFORMS="cuda",XLA_FLAGS="--bad",
                     LD_LIBRARY_PATH="/ambient",JAX_PLATFORM_NAME="gpu",
                     XLA_PYTHON_CLIENT_MEM_FRACTION=".9")
            def invoke(phase,action="plan"):
                return subprocess.run(["bash",str(launcher),phase,action,"0"*40],
                    env=env,capture_output=True,text=True,timeout=10)
            out=invoke("cm2-r1")
            self.assertEqual(out.returncode,0,out.stderr)
            vals=json.loads(out.stdout)
            self.assertEqual(vals["PYTHONPATH"],os.pathsep.join(map(str,overlays)))
            self.assertEqual(vals["JAX_PLATFORMS"],"cpu")
            self.assertEqual(vals["CUDA_VISIBLE_DEVICES"],"")
            self.assertEqual(vals["JAX_DEFAULT_MATMUL_PRECISION"],"highest")
            for key in ("LD_LIBRARY_PATH","XLA_FLAGS","JAX_PLATFORM_NAME","XLA_PYTHON_CLIENT_MEM_FRACTION"):
                self.assertNotIn(key,vals)
            with mock.patch.dict(os.environ,vals,clear=True):
                worker=n.child_environment("cm2-r1","test")
                self.assertEqual(worker["PYTHONPATH"],vals["PYTHONPATH"])
                self.assertEqual(worker["JAX_PLATFORMS"],"cpu")
                self.assertNotIn("PYTHONPATH",n.child_environment("ul2b-r1","test"))
            cm2=invoke("cm2-r2")
            self.assertEqual(cm2.returncode,0,cm2.stderr)
            self.assertEqual(json.loads(cm2.stdout)["PYTHONPATH"],vals["PYTHONPATH"])
            with mock.patch.dict(os.environ,vals,clear=True):
                self.assertEqual(n.child_environment("cm2-r2","test")["PYTHONPATH"],vals["PYTHONPATH"])
                self.assertNotIn("PYTHONPATH",n.child_environment("ul2b-r2","test"))
            for phase in ("ul2b-r2","ul2b-r3","ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11"):
                ul2=invoke(phase)
                self.assertEqual(ul2.returncode,0,ul2.stderr)
                self.assertNotIn("PYTHONPATH",json.loads(ul2.stdout))
            for cm_phase,ul_phase in (("cm2-r3","ul2b-r3"),("cm2-r4","ul2b-r4"),("cm2-r5","ul2b-r5")):
                cm_out=invoke(cm_phase)
                self.assertEqual(cm_out.returncode,0,cm_out.stderr)
                self.assertEqual(json.loads(cm_out.stdout)["PYTHONPATH"],vals["PYTHONPATH"])
                with mock.patch.dict(os.environ,vals,clear=True):
                    self.assertEqual(n.child_environment(cm_phase,"test")["PYTHONPATH"],vals["PYTHONPATH"])
                    self.assertNotIn("PYTHONPATH",n.child_environment(ul_phase,"test"))
            overlays[0].rmdir()
            self.assertIn("CMUL_CM_R38_OVERLAY_MISSING",invoke("cm2-r1").stderr)
            self.assertEqual(invoke("cm2-r1","status").returncode,0)
            ul=invoke("ul2b-r1")
            self.assertEqual(ul.returncode,0,ul.stderr)
            self.assertNotIn("PYTHONPATH",json.loads(ul.stdout))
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

class R1Contract(unittest.TestCase):
    def setUp(self):
        from . import ul2b
        self.b=ul2b;self.plan=n.frozen_plan()

    def test_new_routes_preserve_legacy_pins_and_budget(self):
        from subprocess import check_output
        for phase,cap,count in (("cm2-r1",640,5),("ul2b-r1",1024,16),("cm2-r2",512,4),("ul2b-r2",128,2),("cm2-r3",512,4),("ul2b-r3",64,1),("cm2-r4",512,4),("ul2b-r4",128,2),("cm2-r5",512,4),("ul2b-r5",128,2),("cm2-r6",640,5),("ul2b-r6",128,2),("cm2-r7",640,5),("ul2b-r7",128,2),("cm2-r8",640,5),("ul2b-r8",128,2),("cm2-r9",640,5),("cm2-r10",640,5),("cm2-r11",640,5),("ul2b-r9",414,2)):
            ds=n.schedule(phase,self.plan)
            self.assertEqual((len(ds),sum(x["horizon"] for x in ds)),(count,cap))
            sha=n.phase_sha(phase)
            self.assertIn(sha,(n.ROOT/"research/cmul/launch.sh").read_text())
            with tempfile.TemporaryDirectory() as d:
                out=check_output(["bash",str(n.ROOT/"research/cmul/launch.sh"),phase,"status"],
                                 env=dict(os.environ,CMUL_STORAGE=d),text=True)
                self.assertIn(str(n.slot_path(Path(d),phase)),out)
                self.assertIn("UNCLAIMED",out)
        self.assertEqual(n.phase_sha("ul2b"),"b9d27343963dc483e9c1331645509098be8d29e9e9b03db06d1ad38c24cb18b1")
        self.assertEqual(n.phase_sha("cm2"),n.HOST_SHA)
        old_slot=n.cm_r1_contract()["supersedes_failed_slot_sha256"]
        self.assertNotEqual(n.phase_sha("cm2-r1"),old_slot)
        self.assertNotEqual(n.PERMISSION["cm2-r1"],"CM2R1_640_0SGD")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            old=root/("iarl_cm2-r1_native_once_"+old_slot);old.mkdir()
            (old/"terminal.json").write_text('{"status":"STOP_TECHNICAL"}')
            self.assertFalse(n.slot_path(root,"cm2-r1").exists())
            self.assertEqual(json.loads((old/"terminal.json").read_text())["status"],"STOP_TECHNICAL")
        self.assertEqual(n.GUARDS["cm2-r1"],n.GUARDS["cm2"])
        self.assertEqual(n.GUARDS["ul2b-r1"],n.GUARDS["ul2b"])

    def test_ul_mapping_braking_and_rate_distinct(self):
        b=self.b
        lim=np.tile([-1.,1.],(29,1));q=np.zeros(29);qd=q.copy();prev=q.copy();raw=np.ones(29)*2.
        q[14]=.9;qd[14]=6.
        original,project,brake,rate=[b.mapped_target(m,raw,q,qd,prev,lim) for m in b.R1_MODES]
        np.testing.assert_array_equal(original,raw)
        self.assertAlmostEqual(project[14],.98)
        self.assertLess(brake[14],q[14]);self.assertLess((brake[14]-q[14])*b.KP[14]-qd[14]*b.KD[14],0.)
        self.assertAlmostEqual(rate[14],5*.017)
        for t in (project,brake,rate):self.assertTrue(np.all((t>=lim[:,0])&(t<=lim[:,1])))
        reverse=b.mapped_target(b.R1_MODES[2],-raw,-q,-qd,-prev,lim)
        np.testing.assert_allclose(reverse,-brake)
        with self.assertRaisesRegex(RuntimeError,"R1_MAP_ABI"):b.mapped_target("bad",raw,q,qd,prev,lim)

    def test_cm_map_matched_off_on_and_only_shoulder(self):
        lim=np.tile([-2.,2.],(29,1));raw=np.linspace(-.2,.2,29,dtype=np.float32);default=np.zeros(29,np.float32)
        joint=15
        def run(mode,gap,force):
            return n.cm_r1_target(mode,70,raw,default,lim,.05,gap,gap,force,joint)
        on=run("R38_CONTACT_ON",.005,0.)
        wrong=run("R38_WRONG_PART",.005,0.)
        for a,b in zip(on,wrong):np.testing.assert_array_equal(a,b)
        off=run("R38_CONTACT_OFF",.005,0.)
        loaded=run("R38_CONTACT_ON",.005,9.)
        self.assertLess(off[2],on[2]);self.assertLess(loaded[2],on[2])
        np.testing.assert_array_equal(np.delete(on[0],joint),np.delete(on[3],joint))
        self.assertLessEqual(abs(on[2]-.05),n.CM_R1_SLEW*.02+1e-12)
        with self.assertRaisesRegex(RuntimeError,"CM_R1_JOINT_INDEX"):
            n.cm_r1_target("R38_STANCE",1,raw,default,lim,0.,.005,.005,0.,0.)

    def test_cm_gate_stops_only_valid_prefix(self):
        a=dict(mode="R38_STANCE",survived=True,root_tilt_max=5.,root_height_min=.72,
               supported_foot_slip_rmse_m_s=.01,hold_mean_gap_A_m=.03)
        r=dict(a,mode="R38_REACH_NO_OBJECT",hold_mean_gap_A_m=.022)
        self.assertTrue(n.cm_r1_gate([a,r]))
        self.assertFalse(n.cm_r1_gate([dict(a,survived=False)]))
        self.assertFalse(n.cm_r1_gate([a,dict(r,hold_mean_gap_A_m=.03)]))
        self.assertFalse(n.cm_r1_gate([a,dict(r,root_tilt_max=9.)]))
        self.assertFalse(n.cm_r1_gate([a,r,dict(r,mode="R38_CONTACT_OFF",false_positive_controls=1)]))
        self.assertTrue(n.cm_r1_gate([a,r,dict(r,mode="R38_CONTACT_ON",survived=False)]))

    def test_cm_r1_worker_multicontrol_and_replay(self):
        """Exercise the actual worker loop, all modes, with synthetic mechanics."""
        from types import SimpleNamespace as NS
        plan=self.plan["cm2"]
        inv=dict(jnt_range=[[-4,4]]*30,jnt_actfrcrange=[[-1000,1000]]*30)
        lim=np.asarray(inv["jnt_range"])[1:];eff=np.asarray(inv["jnt_actfrcrange"])[1:,1]
        default=np.asarray(plan["q_target_nominal"],np.float32)
        raw=np.linspace(-.2,.2,29,dtype=np.float32)
        parent=dict(default=default,act=lambda _:raw,receipt={"synthetic":True})
        sensor=dict(linvel=[0.,0.,0.],gyro=[0.,0.,0.],imu_matrix=np.eye(3).ravel().tolist())
        center=np.asarray(plan["fixture"]["center_A_m"])+[.1,0.,0.]
        model=NS(actuator_ctrlrange=lim,actuator_ctrllimited=np.ones(29,bool),
                 geom_type=[1],geom_size=np.array([[.05,.025,0.]]))
        def data(_):
            return NS(qpos=np.zeros(36),qvel=np.zeros(35),ctrl=np.zeros(29),time=0.,
                      qfrc_actuator=np.zeros(35),warning=[],geom_xpos=center[None,:],
                      geom_xmat=np.eye(3).reshape(1,9))
        def step(_model,d):
            d.time+=.002
        mj=NS(MjData=data,mj_forward=lambda *_:None,mj_step=step,
              mj_name2id=lambda *_:0,mjtObj=NS(mjOBJ_GEOM=1,mjOBJ_SITE=2),
              mjtGeom=NS(mjGEOM_CAPSULE=1),mj_objectVelocity=lambda *_:None)
        contacts=({"A":0.,"B":0.},0.,0.,2,0.,
                  [dict(geom1="floor",geom2=name,normal_N=50.) for name in ("left_foot","right_foot")])
        def compile_(_args,_plan,ep):
            extra=dict(solver_iterations=n.CM_R11_SOLVER_ITER,solver_ls_iterations=n.CM_R11_SOLVER_LS_ITER) if _args.phase=="cm2-r11" else {}
            n.write_new(ep/"compiled.json",dict(compiled_limits=inv,**extra))
            return mj,model,{}, {},{},0,lim,eff
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(n,"cm_compile",side_effect=compile_), \
             mock.patch.object(n,"cm_parent_material",return_value=parent), \
             mock.patch.object(n,"cm_contacts",return_value=contacts),mock.patch.object(n,"cm_sensors",return_value=sensor):
            for phase,dispatch in [(p,d) for p in ("cm2-r1","cm2-r2","cm2-r3","cm2-r4","cm2-r5","cm2-r6","cm2-r7","cm2-r8","cm2-r9","cm2-r10","cm2-r11") for d in n.schedule(p,self.plan)]:
                ep=Path(tmp)/(phase+str(dispatch["index"]));ep.mkdir()
                n.cm_episode(NS(phase=phase,mode=dispatch["mode"]),self.plan,ep)
                rows=n.read_journal(ep)
                self.assertEqual(len(rows),128)
                self.assertTrue(all(r["substeps"]==10 and r["terminal"] is None for r in rows))
                summary=n.replay_episode(phase,ep,dispatch,self.plan,cm_inventory=(inv,parent))
                self.assertEqual(summary["actual_controls"],128)
                self.assertEqual(summary["physics_substeps"],1280)
                self.assertTrue(summary["actor_parity_verified"])
                self.assertEqual(summary["reason"],"HORIZON")
            ep4=Path(tmp)/"cm2-r40";d4=n.schedule("cm2-r4",self.plan)[0]
            j=ep4/"journal.jsonl";events=[json.loads(x) for x in j.read_text().splitlines()]
            events[1]["previous_feedback_force_N"]=1.5
            j.write_bytes(b"".join(n.h.canonical(x) for x in events))
            p=ep4/"result.json";res=json.loads(p.read_text());res["journal_sha256"]=n.raw_sha(j);p.write_bytes(n.h.canonical(res))
            with self.assertRaisesRegex(RuntimeError,"CM_R4_FORCE_HISTORY_REPLAY"):
                n.replay_episode("cm2-r4",ep4,d4,self.plan,cm_inventory=(inv,parent))
            ep5=Path(tmp)/"cm2-r50";d5=n.schedule("cm2-r5",self.plan)[0]
            j5=ep5/"journal.jsonl";ev5=[json.loads(x) for x in j5.read_text().splitlines()]
            ev5[1]["feedback_contact_substeps"]=3
            j5.write_bytes(b"".join(n.h.canonical(x) for x in ev5))
            p5=ep5/"result.json";res5=json.loads(p5.read_text());res5["journal_sha256"]=n.raw_sha(j5);p5.write_bytes(n.h.canonical(res5))
            with self.assertRaisesRegex(RuntimeError,"CM_R5_CONTACT_STATS_REPLAY"):
                n.replay_episode("cm2-r5",ep5,d5,self.plan,cm_inventory=(inv,parent))
    def test_cm_r1_replay_partial_and_rehashed_action_rejection(self):
        plan=self.plan["cm2"];dispatch=n.schedule("cm2-r1",self.plan)[0]
        inv=dict(jnt_range=[[-4,4]]*30,jnt_actfrcrange=[[-1000,1000]]*30)
        default=np.asarray(plan["q_target_nominal"],np.float32);raw=np.zeros(29,np.float32)
        parent=dict(default=default,act=lambda _:raw,receipt={"test":True})
        q=np.array(plan["qpos_reset"]);v=np.zeros(35);hist=raw.copy();phase=np.array([0.,np.pi],np.float32)
        sensor=dict(linvel=[0.,0.,0.],gyro=[0.,0.,0.],imu_matrix=np.eye(3).ravel().tolist())
        obs=n.cm_r38_observation(q,v,sensor,default,phase,hist)
        center=np.array(plan["fixture"]["center_A_m"])+[.1,0.,0.];axis=np.array([0.,0.,1.])
        gap=n.cm_hand_gap(plan,center,axis)
        t,e,r,rt=n.cm_r1_target(dispatch["mode"],0,raw,default,np.asarray(inv["jnt_range"])[1:],0.,gap,gap,0.,15)
        qend=q.copy();qend[2]=.3
        with tempfile.TemporaryDirectory() as tmp:
            ep=Path(tmp);n.write_new(ep/"compiled.json",dict(compiled_limits=inv));n.episode_init(ep)
            n.step_begin(ep,0,t)
            trace=dict(qpos=qend.tolist(),qvel=v.tolist(),torque=raw.tolist(),time=.002,pair_A=0.,pair_B=0.,
                       total_part_force=0.,unwanted=0.,self_force=0.,foot_support=0,contact_records=[],foot_xy_speed=[0.,0.],
                       root_height=.3,root_tilt=0.,joint_excess=0.,force_excess=0.)
            n.step_end(ep,0,dict(substeps=1,terminal="ROOT_GUARD",trace=[trace],sensors=sensor,obs=obs.tolist(),phase=phase.tolist(),
                history=hist.tolist(),raw_action=raw.tolist(),raw_target=rt.tolist(),effective_action=e.tolist(),
                residual_rad=r,previous_residual_rad=0.,hand_center=center.tolist(),hand_axis=axis.tolist(),
                gap_A_m=gap,previous_gap_A_m=gap,feedback_force_N=0.))
            n.episode_end(ep,"ROOT_GUARD",dict(qpos=q.tolist(),qvel=v.tolist(),clock=0),
                          dict(contract_sha256=n.phase_sha("cm2-r1"),parent=parent["receipt"]))
            row=n.replay_episode("cm2-r1",ep,dispatch,self.plan,cm_inventory=(inv,parent))
            self.assertEqual(row["valid_full_controls"],0)
            self.assertFalse(n.cm_r1_gate([row]))
            j=ep/"journal.jsonl";events=[json.loads(x) for x in j.read_text().splitlines()]
            events[1]["effective_action"][0]=.1
            j.write_bytes(b"".join(n.h.canonical(x) for x in events))
            p=ep/"result.json";res=json.loads(p.read_text());res["journal_sha256"]=n.raw_sha(j);p.write_bytes(n.h.canonical(res))
            with self.assertRaisesRegex(RuntimeError,"MAP_REPLAY"):
                n.replay_episode("cm2-r1",ep,dispatch,self.plan,cm_inventory=(inv,parent))

    def test_ul_r1_replay_effective_history_and_tamper(self):
        self._ul_replay_treatment("ul2b-r1",3)
    def test_ul_r2_replay_raw_history_and_tamper(self):
        for index in (0,1):self._ul_replay_treatment("ul2b-r2",index)
    def test_ul_r3_replay_source_demo_and_tamper(self):
        self._ul_replay_treatment("ul2b-r3",0)
    def test_ul_r4_replay_isaac_mech_and_tamper(self):
        rows=[self._ul_replay_treatment("ul2b-r4",index) for index in (0,1)]
        comp=n.ul_r1_comparison(rows,r4=True)
        self.assertEqual(len(comp),1)
        self.assertEqual(comp[0]["baseline_mode"],self.b.R4_MODES[0])
        self.assertEqual(comp[0]["mode"],self.b.R4_MODES[1])
        self.assertEqual(comp[0]["overlap_full_controls"],1)
    def test_ul_r5_replay_stiff_limit_and_tamper(self):
        rows=[self._ul_replay_treatment("ul2b-r5",index) for index in (0,1)]
        comp=n.ul_r1_comparison(rows,r5=True)
        self.assertEqual(len(comp),1)
        self.assertEqual(comp[0]["baseline_mode"],self.b.R5_MODES[0])
        self.assertEqual(comp[0]["mode"],self.b.R5_MODES[1])
        self.assertEqual(comp[0]["overlap_full_controls"],1)
        c=self.b.r5_contract()
        self.assertEqual(c["jnt_solref_limit"],self.b.R5_JNT_SOLREF)
        self.assertEqual(c["jnt_solimp_limit"],self.b.R5_JNT_SOLIMP)
        self.assertFalse(c["runtime_authorized"])
    def test_ul_r6_replay_grf_guard_separation_and_tamper(self):
        b=self.b
        rows=[self._ul_replay_treatment("ul2b-r6",index) for index in (0,1)]
        comp=n.ul_r1_comparison(rows,r6=True)
        self.assertEqual(len(comp),1)
        self.assertEqual(comp[0]["baseline_mode"],b.R6_MODES[0])
        self.assertEqual(comp[0]["mode"],b.R6_MODES[1])
        self.assertEqual(comp[0]["overlap_full_controls"],1)
        self.assertIn("max_foot_net_force_N",rows[0])
        self.assertIn("max_non_foot_net_force_N",rows[0])
        # Verify foot-ground GRF separation: 800N on feet allowed under R6 (rejected under legacy),
        # >1200N on feet rejected, and >500N on any non-foot body or object STILL rejected.
        root=np.array([0.,0.,.8,0.,0.,0.,1.]);q=np.zeros(29);lim=np.tile([-1.,1.],(29,1));tau=np.zeros(29);cap=np.ones(29)*50.
        net_foot=np.zeros((40,3));net_foot[b.FEET[1],2]=800.
        self.assertEqual(b.guard(root,q,lim,tau,cap,net_foot)[0],"NET_FORCE_CAP")
        self.assertIsNone(b.guard(root,q,lim,tau,cap,net_foot,foot_force_max=b.R6_FOOT_FORCE_MAX)[0])
        net_foot[b.FEET[1],2]=1250.
        self.assertEqual(b.guard(root,q,lim,tau,cap,net_foot,foot_force_max=b.R6_FOOT_FORCE_MAX)[0],"NET_FORCE_CAP")
        net_body=np.zeros((40,3));net_body[0,2]=550.
        self.assertEqual(b.guard(root,q,lim,tau,cap,net_body,foot_force_max=b.R6_FOOT_FORCE_MAX)[0],"NET_FORCE_CAP")
        net_obj=np.zeros((40,3));net_obj[39,2]=550.
        self.assertEqual(b.guard(root,q,lim,tau,cap,net_obj,foot_force_max=b.R6_FOOT_FORCE_MAX)[0],"NET_FORCE_CAP")
        c=b.r6_contract()
        self.assertEqual(c["guard"]["net_body_force_max"],500.)
        self.assertEqual(c["guard"]["foot_ground_force_max"],1200.)
        self.assertFalse(c["runtime_authorized"])
    def test_ul_r7_pelvis_hip_exclude_replay_and_contract(self):
        b=self.b
        rows=[self._ul_replay_treatment("ul2b-r7",index) for index in (0,1)]
        comp=n.ul_r1_comparison(rows,r7=True)
        self.assertEqual(len(comp),1)
        self.assertEqual(comp[0]["baseline_mode"],b.R7_MODES[0])
        self.assertEqual(comp[0]["mode"],b.R7_MODES[1])
        self.assertEqual(comp[0]["overlap_full_controls"],1)
        self.assertIn("max_foot_net_force_N",rows[0])
        self.assertIn("max_non_foot_net_force_N",rows[0])
        c=b.r7_contract()
        self.assertEqual(len(c["pelvis_hip_excludes"]),6)
        self.assertIn(["pelvis_contour_link","right_hip_roll_link"],c["pelvis_hip_excludes"])
        self.assertIn(["pelvis_contour_link","left_hip_roll_link"],c["pelvis_hip_excludes"])
        self.assertEqual(c["guard"]["net_body_force_max"],500.)
        self.assertEqual(c["guard"]["foot_ground_force_max"],1200.)
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(n.phase_sha("ul2b-r6"),"b578ece3f43d08e107eab483a511a094e35b3f4f0d9ec4e05f6daf20e1357dab")
    def test_ul_r8_torso_shoulder_exclude_replay_and_contract(self):
        b=self.b
        rows=[self._ul_replay_treatment("ul2b-r8",index) for index in (0,1)]
        comp=n.ul_r1_comparison(rows,r8=True)
        self.assertEqual(len(comp),1)
        self.assertEqual(comp[0]["baseline_mode"],b.R8_MODES[0])
        self.assertEqual(comp[0]["mode"],b.R8_MODES[1])
        self.assertEqual(comp[0]["overlap_full_controls"],1)
        c=b.r8_contract()
        self.assertEqual(len(c["pelvis_hip_excludes"]),6)
        self.assertEqual(len(c["torso_shoulder_excludes"]),6)
        self.assertEqual(len(b.R8_EXCLUDES),12)
        self.assertIn(["torso_link","right_shoulder_roll_link"],c["torso_shoulder_excludes"])
        self.assertIn(["torso_link","left_shoulder_roll_link"],c["torso_shoulder_excludes"])
        self.assertEqual(c["guard"]["net_body_force_max"],500.)
        self.assertEqual(c["guard"]["foot_ground_force_max"],1200.)
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(n.phase_sha("ul2b-r7"),"5389fce291b7630cdb427a59730461c0cc7494254d525c5b31a733fdb8f1042e")
    def test_ul_r9_full207_contract_and_replay(self):
        b=self.b
        rows=[self._ul_replay_treatment("ul2b-r9",index) for index in (0,1)]
        comp=n.ul_r1_comparison(rows,r9=True)
        self.assertEqual(len(comp),1)
        self.assertEqual(comp[0]["baseline_mode"],b.R9_MODES[0])
        self.assertEqual(comp[0]["mode"],b.R9_MODES[1])
        self.assertEqual(comp[0]["overlap_full_controls"],1)
        c=b.r9_contract()
        self.assertEqual(c["horizon"],207)
        self.assertEqual(c["controls_cap"],414)
        self.assertEqual(c["journal_cap_bytes"],32*1024**2)
        self.assertEqual(len(b.R8_EXCLUDES),12)
        self.assertEqual(c["guard"]["net_body_force_max"],500.)
        self.assertEqual(c["guard"]["foot_ground_force_max"],1200.)
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(n.HORIZON["ul2b-r9"],207)
        self.assertEqual(n.CAP["ul2b-r9"],414)
        self.assertEqual(n.PERMISSION["ul2b-r9"],"UL2BR9_414_0SGD")
        self.assertEqual(n.phase_sha("ul2b-r8"),"9b7ce984662e9dd1d1b9b55cf3fad3edde85d8e86780da33b2288975d56ed705")
    def _ul_replay_treatment(self,phase,index):
        b=self.b;v,net,points=UL2BContract().scene()
        r9=phase=="ul2b-r9";r8=phase in ("ul2b-r8","ul2b-r9");r7=phase in ("ul2b-r7","ul2b-r8","ul2b-r9");r6=phase in ("ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r5=phase in ("ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r4=phase in ("ul2b-r4","ul2b-r5","ul2b-r6","ul2b-r7","ul2b-r8","ul2b-r9");r3=phase=="ul2b-r3";r2=phase=="ul2b-r2" or r3;diag_raw=r2 or r4
        grounded_off=-.0245
        ref=v.copy()
        if r4:
            ref[7:13]=.05;ref[42:71]=.1;ref[78:84]=.02
            if index==0:
                v[7:13]=ref[7:13];v[42:71]=ref[42:71];v[78:84]=ref[78:84]
            else:
                ref[2]-=grounded_off
        elif r2:ref[2]-=.01
        else:ref[73]-=.1
        clip=np.tile(ref,(208,1))
        model={}
        for kind in ("actor","critic"):
            for k,dim in ((0,4052),(2,1),(4,1)):
                key=f"a2c_network.{kind}_mlp.{k}"
                model[key+".weight"]=np.zeros((1,dim),np.float32);model[key+".bias"]=np.zeros(1,np.float32)
        model["a2c_network.mu.weight"]=np.zeros((29,1),np.float32)
        model["a2c_network.mu.bias"]=np.full(29,.2 if diag_raw else .5,np.float32)
        model["a2c_network.value.weight"]=np.zeros((1,1),np.float32);model["a2c_network.value.bias"]=np.zeros(1,np.float32)
        norm=dict(running_mean=np.zeros(4052),running_var=np.ones(4052))
        lim=np.tile([-1.,1.],(29,1));eff=np.ones(29)*100
        inv=dict(joint_ranges=lim.tolist(),geom_body=[],**(dict(grounded_root_z_offset_m=grounded_off) if r4 else {}))
        mat=(clip,model,norm,None,[str(i) for i in range(29)],lim,eff)
        dispatch=n.schedule(phase,self.plan)[index];mode=dispatch["mode"]
        self.assertEqual(mode,b.R9_MODES[index] if r9 else b.R8_MODES[index] if r8 else b.R7_MODES[index] if r7 else b.R6_MODES[index] if r6 else b.R5_MODES[index] if r5 else b.R4_MODES[index] if r4 else b.R3_MODE if r3 else b.R2_MODES[index] if r2 else "JOINT_AWARE_RATE")
        zeros=np.zeros(29,np.float32);prev_q=zeros.copy();prev_qd=zeros.copy();history=zeros.copy();previous=v[13:42].astype(float).copy()
        reset=dict(state=v.tolist(),net=np.zeros((40,3)).tolist(),contacts=[],clock=0,
                   **(dict(root_z_offset_m=grounded_off if index==1 else 0.) if r4 else {}))
        snapshots=[];clocks=0;miss=np.zeros(2,np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            ep=Path(tmp);n.write_new(ep/"compiled.json",inv);n.episode_init(ep)
            for k in range(2):
                pre=v.copy();obs=b.observation(pre,net,clip[k+1],clip[k+16],history,prev_q,prev_qd,points,sim2sim=r2 and (index==1 or r3),source_ref_pos=r3)
                raw=b.h.forward(model,norm,obs[None])[1][0];rt=3*raw.astype(float)
                q=pre[13:42].astype(float);qd=pre[42:71].astype(float)
                target=rt if diag_raw else b.mapped_target(mode,rt,q,qd,previous,lim);effective=raw if diag_raw else (target/3.).astype(np.float32)
                requested=(target-q)*b.KP-qd*b.KD;tau=np.clip(requested,-eff*.8,eff*.8)
                tr=[];post=pre.copy()
                if k:post[2]=.2;post[86]=.2
                term,gap,fx,tilt=b.guard(post[:7].astype(float),q,lim,tau,eff*.8,np.zeros((40,3)))
                count=1 if k else b.SUB
                for _ in range(count):
                    clocks+=1
                    tr.append(dict(time=clocks*(b.R2_DT if r2 else b.DT),root=post[:7].astype(float).tolist(),q_before=q.tolist(),qd_before=qd.tolist(),
                                   q=q.tolist(),qd=qd.tolist(),torque=tau.tolist(),requested_torque=requested.tolist(),
                                   contact_records=[],pair_normal_N=[0.,0.],object_floor_normal_N=0.,object_other_normal_N=0.,
                                   root_height=float(post[2]),root_tilt=tilt,joint_excess=gap,force_excess=fx))
                stats=None
                if not k:term,miss,stats=b.source_stop(post,net,clip[k+1],points,miss,k+1)
                n.step_begin(ep,k,raw);n.step_end(ep,k,dict(substeps=count,trace=tr,terminal=term,source_stop=stats,
                    frame_after=k+1 if count==b.SUB else None,
                    reference_sha256=n.h.sha(np.ascontiguousarray(clip[k+1],dtype="<f4").tobytes()) if count==b.SUB else None,
                    actor_parity_max=float(np.max(np.abs(raw-b.actor64(model,norm,obs)))),masked_action_delta_rms=0.,target_excess=0.,
                    raw_target=rt.tolist(),mapped_target=target.tolist(),previous_target=previous.tolist(),
                    effective_action=effective.tolist(),intervened=(abs(target-rt)>1e-8).tolist()))
                snapshots.append(dict(pre_state=pre,post_state=post,pre_net=net,post_net=net,obs=obs,action=raw))
                prev_q=pre[13:42];prev_qd=pre[42:71];history=effective;previous=target;v=post
            path=ep/"observations.npz";np.savez_compressed(path,**{k:np.stack([x[k] for x in snapshots]) for k in snapshots[0]})
            n.episode_end(ep,"ROOT_GUARD",reset,dict(observations_sha256=n.raw_sha(path),clip_sha256=b.h.CLIP_SHA,
                contract_sha256=b.r9_contract_sha() if r9 else b.r8_contract_sha() if r8 else b.r7_contract_sha() if r7 else b.r6_contract_sha() if r6 else b.r5_contract_sha() if r5 else b.r4_contract_sha() if r4 else b.r3_contract_sha() if r3 else b.r2_contract_sha() if r2 else b.r1_contract_sha()))
            row=n.replay_episode(phase,ep,dispatch,self.plan,ul_material=(mat,points,inv))
            self.assertEqual((row["actual_controls"],row["valid_full_controls"]),(2,1))
            expect_sem=(("raw_full_isaac_full207_grounded" if index==1 else "raw_full_isaac_full207_ref_vel") if r9 else
                        ("raw_full_isaac_torso_exclude_grounded" if index==1 else "raw_full_isaac_torso_exclude_ref_vel") if r8 else
                        ("raw_full_isaac_pelvis_exclude_grounded" if index==1 else "raw_full_isaac_pelvis_exclude_ref_vel") if r7 else
                        ("raw_full_isaac_stiff_limit_grf_grounded" if index==1 else "raw_full_isaac_stiff_limit_grf_ref_vel") if r6 else
                        ("raw_full_isaac_stiff_limit_grounded" if index==1 else "raw_full_isaac_stiff_limit_ref_vel") if r5 else
                        ("raw_full_isaac_mech_grounded_zero_vel" if index==1 else "raw_full_isaac_mech_ref_vel") if r4 else
                        ("raw_sim2sim_source_demo_ref_pos" if r3 else "raw_sim2sim_second_current" if index==1 else "raw_full_history") if r2 else
                        "effective_target_div_3")
            self.assertEqual(row["history_semantics"],expect_sem)
            if r4:
                p=ep/"result.json";orig_res=p.read_bytes();res=json.loads(orig_res);res["reset"]["root_z_offset_m"]=-.01;p.write_bytes(n.h.canonical(res))
                with self.assertRaisesRegex(RuntimeError,"R4_RESET_OFFSET_LEDGER"):
                    n.replay_episode(phase,ep,dispatch,self.plan,ul_material=(mat,points,inv))
                p.write_bytes(orig_res)
            j=ep/"journal.jsonl";events=[json.loads(x) for x in j.read_text().splitlines()]
            events[1]["mapped_target"][14]+=.01
            j.write_bytes(b"".join(n.h.canonical(x) for x in events))
            p=ep/"result.json";res=json.loads(p.read_text());res["journal_sha256"]=n.raw_sha(j);p.write_bytes(n.h.canonical(res))
            with self.assertRaisesRegex(RuntimeError,"TARGET_HISTORY_REPLAY"):
                n.replay_episode(phase,ep,dispatch,self.plan,ul_material=(mat,points,inv))
            return row

    def test_r2_feedback_and_source_protocol(self):
        b=self.b;lim=np.tile([-2.,2.],(29,1));raw=np.zeros(29,np.float32)
        def target(g,force,previous=.08,mode="R38_CONTACT_ON",k=70):
            return n.cm_r2_target(mode,k,raw,raw,lim,previous,g,g,force,15,18)
        t,_,r,_=target(.055,0.)
        self.assertGreater(r,.08)
        self.assertLessEqual(r-.08,.01+1e-12)
        self.assertAlmostEqual(t[18]/t[15],.6)
        self.assertTrue(np.all(t[np.setdiff1d(np.arange(29),[15,18])]==0))
        self.assertLess(target(.055,12.)[2],.08)
        self.assertLess(target(.001,0.,mode="R38_CONTACT_OFF")[2],.08)
        self.assertLess(target(.055,0.,k=96)[2],.08)
        self.assertEqual(n.GUARDS["cm2-r2"],n.GUARDS["cm2-r1"])
        self.assertEqual(n.GUARDS["ul2b-r2"],n.GUARDS["ul2b-r1"])
        self.assertAlmostEqual(b.R2_DT*b.SUB,1/60,15)
        v,net,points=UL2BContract().scene()
        ref=v.copy();ref[7:13]=1.;ref[42:71]=2.;ref[78:84]=3.
        v[2]+=.01;v[7:13]=0.;v[42:71]=0.;v[78:84]=0.
        self.assertTrue(b.reset_reference_matches(v,ref,lim,True))
        self.assertFalse(b.reset_reference_matches(v,ref,lim,False))
        v[13:42]=.12;v[42:71]=.34
        hist_q=np.full(29,.56,np.float32);hist_qd=np.full(29,.78,np.float32)
        a=b.observation(v,net,ref,ref,raw,hist_q,hist_qd,points)
        c=b.observation(v,net,ref,ref,raw,hist_q,hist_qd,points,sim2sim=True)
        np.testing.assert_array_equal(c[:2026],b.masked_ablation(a)[:2026])
        np.testing.assert_array_equal(c[2026+1713:2026+1742],v[13:42])
        np.testing.assert_array_equal(c[2026+1742:2026+1771],v[42:71])
        np.testing.assert_array_equal(c[2026+1771:],0.)
        self.assertEqual(n.phase_sha("cm2-r1"),"17e2f1d450e40390a07905ec63a1ff1a1a1bd3e56f22f26ab35b70c21772204d")
        self.assertEqual(n.phase_sha("ul2b-r1"),"a27ea69b9c4b74701ef25aad0110de33c4e81407407cad6965f2487757e26d73")
    def test_r3_absolute_target_slew_and_guards(self):
        lim=np.tile([-2.,2.],(29,1));raw=np.zeros(29,np.float32)
        ids=[15,18];anchor=np.array([.2,.3]);prior=anchor.copy()
        previous=.18;raw[ids]=[.9,.8]
        t,e,r,rt=n.cm_r3_target("R38_REACH_NO_OBJECT",64,raw,np.zeros(29),lim,previous,
                              .055,.055,0.,*ids,anchor,prior)
        np.testing.assert_allclose(t[ids],anchor-[.01,.006])
        self.assertGreater(r,previous)
        np.testing.assert_array_equal(t[np.setdiff1d(np.arange(29),ids)],rt[np.setdiff1d(np.arange(29),ids)])
        # Strong measured force retreats the absolute pair, even if raw R38 changes.
        prior=anchor-np.array([1.,.6])*.18
        t2,_,r2,_=n.cm_r3_target("R38_CONTACT_ON",65,raw,np.zeros(29),lim,.18,.05,.05,12.,*ids,anchor,prior)
        self.assertLess(r2,.18)
        self.assertTrue(np.all(t2[ids]>prior))
        t3,_,_,_=n.cm_r3_target("R38_CONTACT_ON",96,raw,np.zeros(29),lim,.18,.05,.05,0.,*ids,anchor,prior)
        np.testing.assert_allclose(t3[ids],prior+[.01,.006])
        self.assertEqual(n.GUARDS["cm2-r3"],n.GUARDS["cm2-r2"])
        self.assertEqual(n.GUARDS["ul2b-r3"],n.GUARDS["ul2b-r2"])
        self.assertEqual(n.phase_sha("cm2-r2"),"243b9a18ba026d47d46d748f3da3fecb7bbfc18df0a627f615827a24753779cd")
        self.assertEqual(n.phase_sha("ul2b-r2"),"c559ebbe9d82aff89952910c8e58f80f4bbeb9184d44d37d091c85c4ec8bf1d1")
    def test_ul_r3_exact_source_feature_slice(self):
        b=self.b;v,net,points=UL2BContract().scene()
        ref=v.copy();ref[84:201]+=np.linspace(.01,.2,117,dtype=np.float32)
        raw=np.zeros(29,np.float32)
        old=b.observation(v,net,ref,ref,raw,raw,raw,points,sim2sim=True)
        new=b.observation(v,net,ref,ref,raw,raw,raw,points,sim2sim=True,source_ref_pos=True)
        expect=old.copy()
        for off in (0,2026):
            expect[off+1012:off+1015]=0.
            expect[off+1015:off+1129]=old[off+1:off+115]
        np.testing.assert_array_equal(new,expect)
        self.assertGreater(np.max(np.abs(old-new)),.1)
        with self.assertRaisesRegex(RuntimeError,"R3_SOURCE_DEMO_MODE"):
            b.observation(v,net,ref,ref,raw,raw,raw,points,source_ref_pos=True)
    def test_ul_r3_archived_preview_pin_and_forward(self):
        from types import SimpleNamespace as NS
        b=self.b;obs=np.zeros((8,4052),np.float32);obs[:,1015]=.5
        model={}
        for kind in ("actor","critic"):
            for k,dim in ((0,4052),(2,1),(4,1)):
                key=f"a2c_network.{kind}_mlp.{k}"
                model[key+".weight"]=np.ones((1,dim),np.float32) if k else np.zeros((1,dim),np.float32)
                model[key+".bias"]=np.zeros(1,np.float32)
        model["a2c_network.actor_mlp.0.weight"][0,1015]=1.
        model["a2c_network.mu.weight"]=np.ones((29,1),np.float32)
        model["a2c_network.mu.bias"]=np.zeros(29,np.float32)
        model["a2c_network.value.weight"]=np.zeros((1,1),np.float32)
        model["a2c_network.value.bias"]=np.zeros(1,np.float32)
        norm=dict(running_mean=np.zeros(4052),running_var=np.ones(4052))
        state=np.zeros((8,630),np.float32);act=b.h.forward(model,norm,obs)[1]
        lim=np.tile([-2.,2.],(29,1));eff=np.full(29,100.)
        order=["waist_pitch_joint","waist_roll_joint"]+[str(i) for i in range(27)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=n.slot_path(root,"ul2b-r2")/"episode_01"/"observations.npz"
            path.parent.mkdir(parents=True);np.savez_compressed(path,obs=obs,action=act,pre_state=state)
            args=NS(output_root=root)
            with self.assertRaisesRegex(RuntimeError,"R3_RETAINED_R2_OBS_PIN"):
                b.r3_archived_actor_preview(args,model,norm,order,lim,eff)
            with mock.patch.object(b,"R3_R2_OBS_SHA",n.raw_sha(path)):
                result=b.r3_archived_actor_preview(args,model,norm,order,lim,eff)
                self.assertEqual(result["controls"],8)
                self.assertTrue(all(x>.49 for x in result["action_delta_rms_by_control"]))
                self.assertFalse(result["counterfactual_physics"])
                self.assertEqual(result["waist_target_after"],[[0.,0.]]*8)
            # Hash-consistent altered saved action still rejected by teacher replay.
            np.savez_compressed(path,obs=obs,action=act+.1,pre_state=state)
            with mock.patch.object(b,"R3_R2_OBS_SHA",n.raw_sha(path)):
                with self.assertRaisesRegex(RuntimeError,"R3_RETAINED_R2_ACTOR_REPLAY"):
                    b.r3_archived_actor_preview(args,model,norm,order,lim,eff)
    def test_ul_overlap_and_censored_comparison(self):
        rows=[]
        for mode in self.b.R1_MODES:
            count=7 if mode=="ORIGINAL" else 64
            rows.append(dict(seed=1,mode=mode,valid_full_controls=count,reason="HORIZON" if count==64 else "JOINT_LIMIT",
                             matched_frame_errors=[dict(frame=i+1,body_sq=.01,joint_sq=.04,root_sq=.09,object_sq=.16) for i in range(count)]))
        out=n.ul_r1_comparison(rows)
        self.assertEqual(len(out),3);self.assertEqual(out[0]["overlap_full_controls"],7)
        self.assertAlmostEqual(out[0]["candidate_rmse"]["joint"],.2)
        self.assertEqual(out[0]["candidate_full_controls"],64)
    def test_r4_pd_force_admittance_touch_cap_and_guards(self):
        lim=np.tile([-2.,2.],(29,1));raw=np.zeros(29,np.float32)
        ids=[15,18];anchor=np.array([.2,.3]);previous=.22
        prior=anchor-np.array([1.,n.CM_R4_ELBOW_RATIO])*previous
        # Pre-contact touch cap limits step to .003 rad when gap < 4 mm and force == 0.
        t_near,_,r_near,_=n.cm_r4_target("R38_CONTACT_ON",70,raw,np.zeros(29),lim,previous,
                                         .002,.002,0.,0.,*ids,anchor,prior)
        self.assertAlmostEqual(r_near-previous,n.CM_R4_TOUCH_STEP)
        np.testing.assert_allclose(anchor-t_near[ids],np.array([1.,n.CM_R4_ELBOW_RATIO])*r_near)
        # Rising contact force (f_pred = 2*4.5 - 1.0 = 8.0 > 5.0 N) damps inward motion gently.
        _,_ ,r_rise,_=n.cm_r4_target("R38_CONTACT_ON",71,raw,np.zeros(29),lim,previous,
                                     .0002,.0005,4.5,1.,*ids,anchor,prior)
        self.assertAlmostEqual(r_rise-previous,n.CM_R4_KF_OUT*(n.CM_R4_FORCE-8.))
        # Falling contact force (f_pred = max(0, 2*2.0 - 4.5) = 0.0 < 5.0 N) advances before contact loss.
        _,_,r_fall,_=n.cm_r4_target("R38_CONTACT_ON",72,raw,np.zeros(29),lim,previous,
                                    .0005,.0002,2.,4.5,*ids,anchor,prior)
        self.assertAlmostEqual(r_fall-previous,n.CM_R4_KF_IN*n.CM_R4_FORCE)
        # Contact in OFF immediately retreats by full slew step; shoulder cap stays .28 rad.
        _,_,r_off,_=n.cm_r4_target("R38_CONTACT_OFF",72,raw,np.zeros(29),lim,previous,
                                   .001,.001,.5,0.,*ids,anchor,prior)
        self.assertAlmostEqual(r_off,previous-.01)
        _,_,r_cap,_=n.cm_r4_target("R38_REACH_NO_OBJECT",72,raw,np.zeros(29),lim,.278,
                                   .03,.03,0.,0.,*ids,anchor,anchor-np.array([1.,.75])*.278)
        self.assertAlmostEqual(r_cap,n.CM_R3_MAX)
        self.assertEqual(n.cm_r4_contract()["shoulder_max_rad"],.28)
        self.assertEqual(n.GUARDS["cm2-r4"],n.GUARDS["cm2"])
        self.assertEqual(n.GUARDS["ul2b-r4"],n.GUARDS["ul2b"])
        self.assertEqual(n.phase_sha("cm2-r3"),"d9aeaa1ef404d6a850ea0412a42ed483ea42392b7e229a0944acccff5de52a55")
        self.assertEqual(n.phase_sha("ul2b-r3"),"5bbb0844d190f799e989a2cf6d2660911070761a3457e342a9b914e47175acfa")
    def test_ul_r4_archived_preview_and_reset_reference(self):
        from types import SimpleNamespace as NS
        b=self.b;v,net,points=UL2BContract().scene()
        lim=np.tile([-2.,2.],(29,1));eff=np.full(29,100.)
        ref=v.copy();ref[7:13]=.2;ref[42:71]=.3;ref[78:84]=.4
        v_ref=ref.copy()
        self.assertTrue(b.reset_reference_matches(v_ref,ref,lim,r4_mode=b.R4_MODES[0]))
        v_gnd=ref.copy();v_gnd[2]-=.0245;v_gnd[7:13]=0.;v_gnd[42:71]=0.;v_gnd[78:84]=0.
        self.assertTrue(b.reset_reference_matches(v_gnd,ref,lim,r4_mode=b.R4_MODES[1],grounded_offset=-.0245))
        with self.assertRaisesRegex(RuntimeError,"R4_GROUNDED_MATCH_OFFSET"):
            b.reset_reference_matches(v_gnd,ref,lim,r4_mode=b.R4_MODES[1],grounded_offset=.01)
        clip=np.tile(v,(32,1));clip[:,71]+=.15
        model={}
        for kind in ("actor","critic"):
            for k,dim in ((0,4052),(2,1),(4,1)):
                key=f"a2c_network.{kind}_mlp.{k}"
                model[key+".weight"]=np.ones((1,dim),np.float32) if k else np.zeros((1,dim),np.float32)
                model[key+".bias"]=np.zeros(1,np.float32)
        model["a2c_network.actor_mlp.0.weight"][0,1777]=2.
        model["a2c_network.mu.weight"]=np.ones((29,1),np.float32)
        model["a2c_network.mu.bias"]=np.zeros(29,np.float32)
        model["a2c_network.value.weight"]=np.zeros((1,1),np.float32)
        model["a2c_network.value.bias"]=np.zeros(1,np.float32)
        norm=dict(running_mean=np.zeros(4052),running_var=np.ones(4052))
        pre=np.tile(v,(8,1));pre_net=np.tile(net,(8,1,1))
        obs_r3=[];act_r3=[];pq=np.zeros(29,np.float32);pqd=pq.copy();la=pq.copy()
        for k in range(8):
            o=b.observation(pre[k],pre_net[k],clip[k+1],clip[k+16],la,pq,pqd,points,sim2sim=True,source_ref_pos=True)
            a=b.h.forward(model,norm,o[None])[1][0]
            obs_r3.append(o);act_r3.append(a);pq=pre[k,13:42].copy();pqd=pre[k,42:71].copy();la=a.copy()
        obs_r3=np.stack(obs_r3);act_r3=np.stack(act_r3)
        order=["waist_pitch_joint","waist_roll_joint"]+[str(i) for i in range(27)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=n.slot_path(root,"ul2b-r3")/"episode_00"/"observations.npz"
            path.parent.mkdir(parents=True);np.savez_compressed(path,obs=obs_r3,action=act_r3,pre_state=pre,pre_net=pre_net)
            args=NS(output_root=root)
            with self.assertRaisesRegex(RuntimeError,"R4_RETAINED_R3_OBS_PIN"):
                b.r4_archived_actor_preview(args,model,norm,order,lim,eff,points,clip)
            with mock.patch.object(b,"R4_R3_OBS_SHA",n.raw_sha(path)):
                result=b.r4_archived_actor_preview(args,model,norm,order,lim,eff,points,clip)
                self.assertEqual(result["controls"],8)
                self.assertGreater(result["changed_feature_count"],200)
                self.assertTrue(all(x>.25 for x in result["action_delta_rms_by_control"]))
                self.assertFalse(result["counterfactual_physics"])
            np.savez_compressed(path,obs=obs_r3,action=act_r3+.1,pre_state=pre,pre_net=pre_net)
            with mock.patch.object(b,"R4_R3_OBS_SHA",n.raw_sha(path)):
                with self.assertRaisesRegex(RuntimeError,"R4_RETAINED_R3_ACTOR_REPLAY"):
                    b.r4_archived_actor_preview(args,model,norm,order,lim,eff,points,clip)
    def test_r5_hover_press_deadband_release_and_guards(self):
        lim=np.tile([-2.,2.],(29,1));raw=np.zeros(29,np.float32)
        ids=[15,18];anchor=np.array([.2,.3]);previous=.18
        prior=anchor-np.array([1.,n.CM_R4_ELBOW_RATIO])*previous
        # Hover phase (c<60): aims at +6mm and retreats -0.004 on premature contact.
        _,_,r_hov,_=n.cm_r5_target("R38_CONTACT_ON",30,raw,np.zeros(29),lim,previous,.006,.006,0.,0.,0.,0,*ids,anchor,prior)
        self.assertAlmostEqual(r_hov,previous)
        _,_,r_prem,_=n.cm_r5_target("R38_CONTACT_ON",30,raw,np.zeros(29),lim,previous,.002,.002,.5,0.,2.,2,*ids,anchor,prior)
        self.assertAlmostEqual(r_prem,previous-.004)
        # Press phase (c>=60): pre-contact touch cap, intermittent seating, deadband [5.0,7.5] N, peak retreat >11 N.
        _,_,r_touch,_=n.cm_r5_target("R38_CONTACT_ON",62,raw,np.zeros(29),lim,previous,.002,.002,0.,0.,0.,0,*ids,anchor,prior)
        self.assertAlmostEqual(r_touch-previous,n.CM_R5_TOUCH_STEP)
        _,_,r_seat,_=n.cm_r5_target("R38_CONTACT_ON",65,raw,np.zeros(29),lim,previous,.0005,.0005,3.,2.,5.,6,*ids,anchor,prior)
        self.assertAlmostEqual(r_seat-previous,.0025+.001*(n.CM_R5_FORCE_LO-3.))
        _,_,r_dead,_=n.cm_r5_target("R38_CONTACT_ON",70,raw,np.zeros(29),lim,previous,.0002,.0002,6.,6.,8.,10,*ids,anchor,prior)
        self.assertAlmostEqual(r_dead,previous)
        _,_,r_peak,_=n.cm_r5_target("R38_CONTACT_ON",71,raw,np.zeros(29),lim,previous,.0002,.0002,6.,6.,13.5,10,*ids,anchor,prior)
        self.assertAlmostEqual(r_peak-previous,-.0008*(13.5-n.CM_R5_PEAK_RETREAT))
        # CONTACT_ON and WRONG_PART stay trajectory-identical; CONTACT_OFF retreats immediately on contact.
        on=n.cm_r5_target("R38_CONTACT_ON",70,raw,np.zeros(29),lim,previous,.0005,.0005,4.,5.,6.,10,*ids,anchor,prior)
        wp=n.cm_r5_target("R38_WRONG_PART",70,raw,np.zeros(29),lim,previous,.0005,.0005,4.,5.,6.,10,*ids,anchor,prior)
        for a,b_ in zip(on,wp):np.testing.assert_array_equal(a,b_)
        _,_,r_off,_=n.cm_r5_target("R38_CONTACT_OFF",70,raw,np.zeros(29),lim,previous,.001,.001,.2,0.,1.,1,*ids,anchor,prior)
        self.assertAlmostEqual(r_off,previous-.01)
        # Gentle release after c>=96 uses CM_R5_RELEASE_SLEW (0.25 rad/s -> 0.005 rad/step).
        default_rel=np.zeros(29);default_rel[ids]=anchor
        t_rel,_,r_rel,_=n.cm_r5_target("R38_CONTACT_ON",96,raw,default_rel,lim,previous,.0002,.0002,0.,0.,0.,0,*ids,anchor,prior)
        self.assertAlmostEqual(r_rel,previous-n.CM_R5_RELEASE_SLEW*.02)
        np.testing.assert_allclose(t_rel[ids]-prior,np.array([1.,n.CM_R4_ELBOW_RATIO])*n.CM_R5_RELEASE_SLEW*.02)
        # Shoulder cap (.28), guards, and historical R4 SHAs remain unchanged.
        self.assertEqual(n.cm_r5_contract()["shoulder_max_rad"],.28)
        self.assertEqual(n.GUARDS["cm2-r5"],n.GUARDS["cm2"])
        self.assertEqual(n.GUARDS["ul2b-r5"],n.GUARDS["ul2b"])
        self.assertEqual(n.phase_sha("cm2-r4"),"8aa1e5085b0c1d333c55417619488fe340646e23c479330e1c98aea100db8867")
        self.assertEqual(n.phase_sha("ul2b-r4"),"a02f58fb6473e81cd65969823bd9f0855c0f0a85899a4fd2000edcd299d34eb5")
    def test_r6_lp1_loader_hover_press_gate_and_guards(self):
        from types import SimpleNamespace as NS
        # 1. Pure-NumPy LP1 .npz loader parity + SHA pin rejection.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"lp1.npz"
            rng=np.random.default_rng(42)
            np.savez_compressed(p,
                mean_state=np.zeros(103,np.float32),std_state=np.ones(103,np.float32),
                policy__hidden_0__kernel=rng.normal(0,.05,(103,32)).astype(np.float32),
                policy__hidden_0__bias=np.zeros(32,np.float32),
                policy__hidden_1__kernel=rng.normal(0,.05,(32,58)).astype(np.float32),
                policy__hidden_1__bias=np.zeros(58,np.float32))
            raw_bytes=p.read_bytes()
            args=NS(lp1_policy=p,d1=Path(tmp))
            with self.assertRaisesRegex(RuntimeError,"CM_LP1_POLICY_PIN"):
                n.cm_lp1_material(args)
            fake_pin=dict(n.CM_LP1_PIN,bytes=len(raw_bytes),sha256=n.h.sha(raw_bytes))
            fake_m=dict(default_pose=self.plan["cm2"]["q_target_nominal"])
            with mock.patch.dict(n.CM_LP1_PIN,fake_pin), mock.patch.object(n.h,"r38_plan",return_value=(fake_m,{})):
                mat=n.cm_lp1_material(args)
                a=mat["act"](np.linspace(-.1,.1,103,dtype=np.float32))
                self.assertEqual(a.shape,(29,))
                self.assertTrue(np.all(np.abs(a)<=1.))
                self.assertEqual(mat["receipt"]["policy_kind"],"LP1_NPZ")
        # 2. LP1 R6 target: STANCE stays at raw_target, press starts at c=54, hover=4mm, touch=0.006, deadband & release.
        lim=np.tile([-2.,2.],(29,1));raw=np.zeros(29,np.float32)
        ids=[15,18];anchor=np.array([.2,.3]);previous=.18
        prior=anchor-np.array([1.,n.CM_R4_ELBOW_RATIO])*previous
        t_st,_,r_st,rt_st=n.cm_r6_target("LP1_STANCE",60,raw,np.zeros(29),lim,0.,.06,.06,0.,0.,0.,0,*ids,anchor,prior)
        np.testing.assert_array_equal(t_st,rt_st);self.assertEqual(r_st,0.)
        _,_,r_hov,_=n.cm_r6_target("LP1_CONTACT_ON",30,raw,np.zeros(29),lim,previous,.004,.004,0.,0.,0.,0,*ids,anchor,prior)
        self.assertAlmostEqual(r_hov,previous)
        _,_,r_touch,_=n.cm_r6_target("LP1_CONTACT_ON",54,raw,np.zeros(29),lim,previous,.0035,.0035,0.,0.,0.,0,*ids,anchor,prior)
        self.assertAlmostEqual(r_touch-previous,n.CM_R6_TOUCH_STEP)
        _,_,r_dead,_=n.cm_r6_target("LP1_CONTACT_ON",70,raw,np.zeros(29),lim,previous,.0002,.0002,6.,6.,8.,10,*ids,anchor,prior)
        self.assertAlmostEqual(r_dead,previous)
        on=n.cm_r6_target("LP1_CONTACT_ON",70,raw,np.zeros(29),lim,previous,.0005,.0005,4.,5.,6.,10,*ids,anchor,prior)
        wp=n.cm_r6_target("LP1_WRONG_PART",70,raw,np.zeros(29),lim,previous,.0005,.0005,4.,5.,6.,10,*ids,anchor,prior)
        for a,b_ in zip(on,wp):np.testing.assert_array_equal(a,b_)
        # 3. Prefix gate uses fresh LP1_STANCE (not R38 CM_R2_STANCE) + 10mm reach cap.
        st=dict(mode="LP1_STANCE",survived=True,root_tilt_max=2.,root_height_min=.75,supported_foot_slip_rmse_m_s=.005,hold_mean_gap_A_m=.06)
        rch_ok=dict(st,mode="LP1_REACH_NO_OBJECT",hold_mean_gap_A_m=.006)
        rch_far=dict(st,mode="LP1_REACH_NO_OBJECT",hold_mean_gap_A_m=.015)
        self.assertTrue(n.cm_prefix_gate("cm2-r6",[st,rch_ok]))
        self.assertFalse(n.cm_prefix_gate("cm2-r6",[st,rch_far]))
        self.assertEqual(n.disposition("cm2-r6",[st,dict(rch_ok,survived=False)]),"HOLD_CM_LP1_REACH")
        self.assertEqual(n.GUARDS["cm2-r6"],n.GUARDS["cm2"])
        self.assertEqual(n.phase_sha("cm2-r5"),"0dc191915c270ffb9ce4b0dde56dc9efae30a01df9f64253e9c0847fd71cabcf")
        self.assertEqual(n.phase_sha("ul2b-r5"),"c8e1c921f00bb4238fb8dd6ab3d64508bbbf87558a1219318b9fcee37bae9269")
    def test_r7_lp1_root_hold_cmd_replay_and_guards(self):
        q0=np.zeros(36,float);q0[2]=.75;q0[3]=1.
        sens=dict(linvel=[0.,0.,0.],gyro=[0.,0.,0.],imu_matrix=np.eye(3).ravel().tolist())
        # Inside deadband: zero command.
        q_small=q0.copy();q_small[0]=-.004;q_small[1]=.004
        np.testing.assert_array_equal(n.cm_r7_cmd(q_small,sens,[0.,0.],0.),np.zeros(3,np.float32))
        # Backward drift -0.04m with zero velocity -> positive forward vx command, bounded below CMD_MAX.
        q_back=q0.copy();q_back[0]=-.04
        c_back=n.cm_r7_cmd(q_back,sens,[0.,0.],0.)
        self.assertAlmostEqual(float(c_back[0]),n.CM_R7_KP[0]*(.04-n.CM_R7_DEAD_XY),places=6)
        self.assertEqual(float(c_back[1]),0.);self.assertEqual(float(c_back[2]),0.)
        # Large drift clamps cleanly at CM_R7_CMD_MAX; positive yaw drift produces negative vyaw.
        q_far=q0.copy();q_far[0]=-.30;q_far[1]=.25
        yaw=.20;q_far[3]=np.cos(yaw/2.);q_far[6]=np.sin(yaw/2.)
        c_far=n.cm_r7_cmd(q_far,sens,[0.,0.],0.)
        self.assertTrue(np.all(np.abs(c_far)<=np.asarray(n.CM_R7_CMD_MAX,np.float32)+1e-7))
        self.assertLess(float(c_far[2]),0.)
        # Command lands exactly in obs[9:12].
        obs=n.cm_r38_observation(q_back,np.zeros(35),sens,np.zeros(29),np.array([0.,np.pi],np.float32),np.zeros(29,np.float32),command=c_back)
        np.testing.assert_array_equal(obs[9:12],c_back)
        # Prefix gate & disposition use fresh LP1_HOLD_STANCE; guards and R6 SHAs unchanged.
        st=dict(mode="LP1_HOLD_STANCE",survived=True,root_tilt_max=2.,root_height_min=.75,supported_foot_slip_rmse_m_s=.005,hold_mean_gap_A_m=.06)
        rch_ok=dict(st,mode="LP1_HOLD_REACH_NO_OBJECT",hold_mean_gap_A_m=.006)
        rch_far=dict(st,mode="LP1_HOLD_REACH_NO_OBJECT",hold_mean_gap_A_m=.015)
        self.assertTrue(n.cm_prefix_gate("cm2-r7",[st,rch_ok]))
        self.assertFalse(n.cm_prefix_gate("cm2-r7",[st,rch_far]))
        self.assertEqual(n.disposition("cm2-r7",[st,dict(rch_ok,survived=False)]),"HOLD_CM_LP1_REACH")
        self.assertEqual(n.GUARDS["cm2-r7"],n.GUARDS["cm2"])
        self.assertEqual(n.cm_r7_contract()["shoulder_max_rad"],.28)
        self.assertEqual(n.phase_sha("cm2-r6"),"b1b929fc7393575ce9856d44dcada39b9f55ccbbb0e052a362e5518778090672")
        self.assertEqual(n.phase_sha("ul2b-r6"),"b578ece3f43d08e107eab483a511a094e35b3f4f0d9ec4e05f6daf20e1357dab")
    def test_r8_lp1_tuned_root_hold_cmd_and_guards(self):
        q0=np.zeros(36,float);q0[2]=.75;q0[3]=1.
        sens=dict(linvel=[0.,0.,0.],gyro=[0.,0.,0.],imu_matrix=np.eye(3).ravel().tolist())
        q_small=q0.copy();q_small[0]=-.0015
        np.testing.assert_array_equal(n.cm_r8_cmd(q_small,sens,[0.,0.],0.),np.zeros(3,np.float32))
        q_back=q0.copy();q_back[0]=-.045
        c_back=n.cm_r8_cmd(q_back,sens,[0.,0.],0.)
        self.assertAlmostEqual(float(c_back[0]),n.CM_R8_KP[0]*(.045-n.CM_R8_DEAD_XY),places=6)
        self.assertGreater(float(c_back[0]),float(n.cm_r7_cmd(q_back,sens,[0.,0.],0.)[0]))
        q_far=q0.copy();q_far[0]=-.30
        self.assertAlmostEqual(float(n.cm_r8_cmd(q_far,sens,[0.,0.],0.)[0]),n.CM_R8_CMD_MAX[0],places=6)
        st=dict(mode="LP1_HOLD2_STANCE",survived=True,root_tilt_max=2.,root_height_min=.75,supported_foot_slip_rmse_m_s=.005,hold_mean_gap_A_m=.06)
        rch_ok=dict(st,mode="LP1_HOLD2_REACH_NO_OBJECT",hold_mean_gap_A_m=.006)
        self.assertTrue(n.cm_prefix_gate("cm2-r8",[st,rch_ok]))
        self.assertEqual(n.GUARDS["cm2-r8"],n.GUARDS["cm2"])
        self.assertEqual(n.cm_r8_contract()["shoulder_max_rad"],.28)
        self.assertEqual(n.phase_sha("cm2-r7"),"8cf1b119ac7abf951aebf5dca60e246a150148d89f7bb7b465d285c2ff1f2a7e")
        self.assertEqual(n.phase_sha("ul2b-r7"),"5389fce291b7630cdb427a59730461c0cc7494254d525c5b31a733fdb8f1042e")
    def test_r9_lp1_leaky_integral_soft_touch_and_guards(self):
        q0=np.zeros(36,float);q0[2]=.75;q0[3]=1.
        sens=dict(linvel=[0.,0.,0.],gyro=[0.,0.,0.],imu_matrix=np.eye(3).ravel().tolist())
        # Leaky integral accumulates on backward drift, clamps at INT_MAX, and decays back toward 0 inside deadband.
        q_back=q0.copy();q_back[0]=-.030
        c1,i1=n.cm_r9_cmd(q_back,sens,[0.,0.],0.,np.zeros(3,float))
        self.assertAlmostEqual(float(i1[0]),.02*(.030-n.CM_R8_DEAD_XY),places=8)
        self.assertAlmostEqual(float(c1[0]),n.CM_R8_KP[0]*(.030-n.CM_R8_DEAD_XY)+n.CM_R9_KI[0]*float(i1[0]),places=6)
        hi=i1.copy()
        for _ in range(200):c_ss,hi=n.cm_r9_cmd(q_back,sens,[0.,0.],0.,hi)
        self.assertLessEqual(float(hi[0]),n.CM_R9_INT_MAX[0]+1e-12)
        self.assertGreater(float(c_ss[0]),.24)
        self.assertLess(float(c_ss[0]),n.CM_R8_CMD_MAX[0])
        _,i_decay=n.cm_r9_cmd(q0,sens,[0.,0.],0.,hi)
        self.assertAlmostEqual(float(i_decay[0]),n.CM_R9_INT_LEAK*float(hi[0]),places=8)
        # Soft pre-contact touch cap applies below 12mm (capped at 0.0035 rad/ctrl), [5.0,8.0] N deadband, >12 N peak retreat.
        lim=np.tile([-2.,2.],(29,1));raw=np.zeros(29,np.float32)
        ids=[15,18];anchor=np.array([.2,.3]);previous=.18
        prior=anchor-np.array([1.,n.CM_R4_ELBOW_RATIO])*previous
        _,_,r_touch,_=n.cm_r9_target("LP1_HOLD3_CONTACT_ON",56,raw,np.zeros(29),lim,previous,.007,.007,0.,0.,0.,0,*ids,anchor,prior)
        self.assertAlmostEqual(r_touch-previous,n.CM_R9_TOUCH_STEP)
        _,_,r_dead,_=n.cm_r9_target("LP1_HOLD3_CONTACT_ON",70,raw,np.zeros(29),lim,previous,.0002,.0002,7.8,7.8,11.5,10,*ids,anchor,prior)
        self.assertAlmostEqual(r_dead,previous)
        _,_,r_peak,_=n.cm_r9_target("LP1_HOLD3_CONTACT_ON",71,raw,np.zeros(29),lim,previous,.0002,.0002,7.8,7.8,15.0,10,*ids,anchor,prior)
        self.assertAlmostEqual(r_peak-previous,-.0007*(15.0-n.CM_R9_PEAK_RETREAT))
        on=n.cm_r9_target("LP1_HOLD3_CONTACT_ON",70,raw,np.zeros(29),lim,previous,.0005,.0005,4.,5.,6.,10,*ids,anchor,prior)
        wp=n.cm_r9_target("LP1_HOLD3_WRONG_PART",70,raw,np.zeros(29),lim,previous,.0005,.0005,4.,5.,6.,10,*ids,anchor,prior)
        for a,b_ in zip(on,wp):np.testing.assert_array_equal(a,b_)
        st=dict(mode="LP1_HOLD3_STANCE",survived=True,root_tilt_max=2.,root_height_min=.75,supported_foot_slip_rmse_m_s=.005,hold_mean_gap_A_m=.06)
        rch_ok=dict(st,mode="LP1_HOLD3_REACH_NO_OBJECT",hold_mean_gap_A_m=.006)
        self.assertTrue(n.cm_prefix_gate("cm2-r9",[st,rch_ok]))
        self.assertEqual(n.GUARDS["cm2-r9"],n.GUARDS["cm2"])
        self.assertEqual(n.cm_r9_contract()["shoulder_max_rad"],.28)
        self.assertEqual(n.phase_sha("cm2-r8"),"07a7a3ab980dc6fb5b682fce3bcce40172675c6b3af6e5b7896b0d744277521f")
        self.assertEqual(n.phase_sha("ul2b-r8"),"9b7ce984662e9dd1d1b9b55cf3fad3edde85d8e86780da33b2288975d56ed705")
    def test_r10_lp1_headroom_cmd_and_guards(self):
        q0=np.zeros(36,float);q0[2]=.75;q0[3]=1.
        sens=dict(linvel=[0.,0.,0.],gyro=[0.,0.,0.],imu_matrix=np.eye(3).ravel().tolist())
        q_back=q0.copy();q_back[0]=-.048
        hi=np.zeros(3,float)
        for _ in range(80):c10,hi=n.cm_r10_cmd(q_back,sens,[0.,0.],0.,hi)
        self.assertGreater(float(c10[0]),n.CM_R8_CMD_MAX[0])
        self.assertLessEqual(float(c10[0]),n.CM_R10_CMD_MAX[0]+1e-7)
        self.assertLessEqual(float(hi[0]),n.CM_R10_INT_MAX[0]+1e-12)
        st=dict(mode="LP1_HOLD4_STANCE",survived=True,root_tilt_max=2.,root_height_min=.75,supported_foot_slip_rmse_m_s=.005,hold_mean_gap_A_m=.06)
        rch_ok=dict(st,mode="LP1_HOLD4_REACH_NO_OBJECT",hold_mean_gap_A_m=.005)
        self.assertTrue(n.cm_prefix_gate("cm2-r10",[st,rch_ok]))
        self.assertEqual(n.GUARDS["cm2-r10"],n.GUARDS["cm2"])
        self.assertEqual(n.cm_r10_contract()["shoulder_max_rad"],.28)
        self.assertEqual(n.phase_sha("cm2-r9"),"b1e4d90b0cd8df8c182c79a9a7b71a3da36f07c3a84e3e8a7926f11a0a975ec4")
    def test_r11_solver_convergence_and_3joint_anchor(self):
        lim=np.tile([-2.,2.],(29,1));raw=np.linspace(-.2,.2,29,dtype=np.float32);default=np.zeros(29,np.float32)
        jnames=self.plan["cm2"]["joint_names"]
        sp=jnames.index("left_shoulder_pitch_joint");el=jnames.index("left_elbow_joint")
        h_ids=[jnames.index(jn) for jn in n.CM_R11_HOLD_JOINTS]
        anchor5=np.array([.2,.5,0.,.17,-.02]);prior5=anchor5.copy()
        # Hold phase (c=70): holds waist_yaw, left_shoulder_roll, left_shoulder_yaw at anchor while keeping legs/wrists raw.
        t_on,_,r_on,rt_on=n.cm_r11_target("LP1_HOLD5_CONTACT_ON",70,raw,default,lim,.18,.0005,.0005,6.,6.,7.,10,sp,el,h_ids,anchor5,prior5)
        t_wp,_,r_wp,_=n.cm_r11_target("LP1_HOLD5_WRONG_PART",70,raw,default,lim,.18,.0005,.0005,6.,6.,7.,10,sp,el,h_ids,anchor5,prior5)
        np.testing.assert_array_equal(t_on,t_wp);self.assertEqual(r_on,r_wp)
        np.testing.assert_allclose(t_on[h_ids],anchor5[2:])
        other=[i for i in range(29) if i not in (sp,el,*h_ids)]
        np.testing.assert_array_equal(t_on[other],rt_on[other])
        # STANCE never overrides any joint.
        t_st,_,_,rt_st=n.cm_r11_target("LP1_HOLD5_STANCE",70,raw,default,lim,0.,.06,.06,0.,0.,0.,0,sp,el,h_ids,anchor5,prior5)
        np.testing.assert_array_equal(t_st,rt_st)
        # Release after c>=96 slews hold joints gently toward raw_target at CM_R5_RELEASE_SLEW (0.25 rad/s -> 0.005 rad/step).
        raw_far=raw.copy();raw_far[h_ids]=1.0
        t_rel,_,_,_=n.cm_r11_target("LP1_HOLD5_CONTACT_ON",96,raw_far,default,lim,.18,.001,.001,0.,0.,0.,0,sp,el,h_ids,anchor5,prior5)
        np.testing.assert_allclose(t_rel[h_ids],prior5[2:]+n.CM_R5_RELEASE_SLEW*.02)
        c=n.cm_r11_contract()
        self.assertEqual((c["solver_iterations"],c["solver_ls_iterations"]),(50,20))
        self.assertEqual(c["anchored_hold_joints"],list(n.CM_R11_HOLD_JOINTS))
        self.assertEqual(c["root_hold_cmd_max"],list(n.CM_R8_CMD_MAX))
        self.assertEqual(c["shoulder_max_rad"],.28)
        self.assertEqual(n.GUARDS["cm2-r11"],n.GUARDS["cm2"])
        self.assertEqual(n.phase_sha("cm2-r10"),"1c969bd6a0d8e66f19df27b3cbf9a143a4932dd6b187b4801c35deee9239a89f")

if __name__=="__main__":unittest.main()
