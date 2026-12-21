"""LM2 pure-host tests. Pinned upstream XML fixture is optional on other hosts."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from . import lm2,interface as abi,runtime as rt


class LM2Host(unittest.TestCase):
    def test_contract_held(self):
        rt.assert_host()
        c=lm2.pilot_contract()
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(c["native_controls_authorized"],0)
        self.assertEqual(c["optimizer_updates_authorized"],0)
        self.assertFalse(c["proposal"]["hardware_authorized"])
        self.assertEqual(sum(c["proposal"][k]["controls"] for k in
                         ("physics_sanity","pose","empty_tray")),25000)
        self.assertEqual(c["parent_policy_sha256"],rt.R38_POLICY)

    def test_action_identity_and_mask(self):
        a=np.linspace(-.9,.9,29,dtype=np.float32);a[0]=-0.;a[17]=-0.
        default=np.zeros(29,np.float32);pose=default.copy();pose[15:]=np.linspace(-.3,.3,14)
        self.assertIs(lm2.pose_action(a,pose,default,0.),a)
        b=lm2.pose_action(a,pose,default,1.)
        abi.exact_array(a[:15],b[:15],"LM2_LOWER")
        np.testing.assert_allclose(abi.targets(default,b)[15:],pose[15:],atol=1e-7,rtol=0)
        self.assertEqual(a[17].tobytes(),np.float32(-0.).tobytes())
        self.assertEqual(lm2.ramp(0),0.);self.assertEqual(lm2.ramp(25),.5);self.assertEqual(lm2.ramp(50),1.)
        self.assertEqual(lm2.ramp(100),1.)

    def test_action_rejects_invalid(self):
        a=np.zeros(29,np.float32);p=np.zeros(29,np.float32)
        for invalid in (-.1,1.1,np.nan):
            with self.assertRaisesRegex(RuntimeError,"POSE_ABI"):lm2.pose_action(a,p,p,invalid)
        p[0]=.01
        with self.assertRaisesRegex(RuntimeError,"POSE_ABI"):lm2.pose_action(a,p,np.zeros(29,np.float32),1)
        p[0]=0.;p[15]=.41
        with self.assertRaisesRegex(RuntimeError,"POSE_TARGET_ENVELOPE"):lm2.pose_action(a,p,np.zeros(29,np.float32),1)
        with self.assertRaisesRegex(RuntimeError,"POSE_ABI"):lm2.pose_action(a.astype(np.float64),a,a,.5)

    def test_robot_projection(self):
        q=np.arange(43);v=np.arange(41)
        qr,vr,qt,vt=lm2.robot_projection(q,v)
        np.testing.assert_array_equal(qr,q[:36]);np.testing.assert_array_equal(vr,v[:35])
        np.testing.assert_array_equal(qt,q[36:]);np.testing.assert_array_equal(vt,v[35:])
        with self.assertRaisesRegex(RuntimeError,"TRAY_STATE_SHAPE"):lm2.robot_projection(q[:36],v[:35])

    def test_pose_reward_prefers_target(self):
        p=np.array([[.3,.115,.12],[.3,-.115,.12]])
        r=np.stack([np.eye(3),np.eye(3)])
        good=lm2.pose_metrics(p,r,p)
        bad=lm2.pose_metrics(p+.1,r,p)
        self.assertGreater(good["reward_position"],bad["reward_position"])
        self.assertEqual(good["reward_upright"],1.)

    @staticmethod
    def sample(up=(0,0,1),force=(1.47,1.47),delta=(0,0,0),body=False,floor=False):
        return lm2.task_sample(up,delta,0.,[0,0],force,body,floor)

    def test_contact_requires_load_and_upright(self):
        self.assertTrue(self.sample()["bilateral_support"])
        self.assertFalse(self.sample(force=(0,1.5))["bilateral_support"])
        self.assertFalse(self.sample(force=(0,0))["bilateral_support"])
        inverted=self.sample(up=(0,0,-1))
        self.assertTrue(inverted["task_violation"])
        self.assertEqual(inverted["diagnostics"]["upright"],0.)
        self.assertTrue(self.sample(floor=True)["task_violation"])
        self.assertTrue(self.sample(body=True)["task_violation"])
        with self.assertRaisesRegex(RuntimeError,"TASK_WITNESS"):self.sample(force=(-1,1))

    def test_tray_episode_retention_and_drop(self):
        good=self.sample();unsupported=self.sample(force=(0,0))
        self.assertTrue(lm2.empty_tray_episode([good]*500,True,True)["success"])
        self.assertFalse(lm2.empty_tray_episode([good]*499,True,True)["success"])
        self.assertEqual(lm2.empty_tray_episode([good]*500,True,False)["status"],"STOP_TECHNICAL")
        self.assertFalse(lm2.empty_tray_episode([good]*500,False,True)["success"])
        # A brief interruption can pass; sustained loss and even warmup floor hit fail.
        self.assertTrue(lm2.empty_tray_episode([good]*100+[unsupported]*10+[good]*390,True,True)["success"])
        self.assertFalse(lm2.empty_tray_episode([good]*100+[unsupported]*11+[good]*389,True,True)["success"])
        self.assertFalse(lm2.empty_tray_episode([self.sample(floor=True)]+[good]*499,True,True)["success"])
        self.assertFalse(lm2.empty_tray_episode([good]*499+[self.sample(delta=(.05,0,0))],True,True)["success"])

    def test_tracking_gate_noninferiority(self):
        self.assertTrue(lm2.tracking_retention([.08,.09,.2],[.09,.1,.22])["pass_gate"])
        self.assertFalse(lm2.tracking_retention([.08,.09,.2],[.11,.1,.22])["pass_gate"])

    @unittest.skipUnless(os.environ.get("LM2_XML_FIXTURE"),"exact pinned upstream XML")
    def test_actual_static_geometry_and_xml(self):
        root=Path(os.environ["LM2_XML_FIXTURE"])
        raw_scene=(root/"scene_mjx_feetonly_flat_terrain.xml").read_bytes()
        raw_robot=(root/"g1_mjx_feetonly.xml").read_bytes()
        report,files=lm2.static_plan(raw_scene,raw_robot)
        self.assertFalse(report["compiled_verified"])
        self.assertFalse(report["contact_qualified"])
        self.assertLess(report["max_abs_arm_action"],.8)
        self.assertGreater(report["geometry"]["minimum_pad_corner_xy_edge_clearance_m"],.02)
        self.assertGreater(report["geometry"]["static_support_x_margin_m"],.015)
        for i in report["ik"]:
            self.assertLess(i["position_error_m"],.0003)
            self.assertLess(i["orientation_error_deg"],.5)
        self.assertEqual(report["pose_target"][:15],report["base_default_pose"][:15])
        orig=ET.fromstring(raw_robot)
        robot=ET.fromstring(files["lm2_robot.xml"])
        scene=ET.fromstring(files["lm2_scene.xml"])
        self.assertEqual(scene.find("include").get("file"),"lm2_robot.xml")
        self.assertEqual([j.attrib for j in orig.findall(".//worldbody//joint")],
                         [j.attrib for j in robot.findall(".//worldbody//joint")])
        self.assertEqual([j.attrib for j in orig.find("actuator")],[j.attrib for j in robot.find("actuator")])
        self.assertEqual([j.attrib for j in orig.findall(".//worldbody//inertial")],
                         [j.attrib for j in robot.findall(".//worldbody//inertial")])
        self.assertEqual([j.attrib for j in orig.find("contact")],
                         [j.attrib for j in robot.find("contact")][:len(orig.find("contact"))])
        self.assertEqual(len(robot.findall(".//worldbody//freejoint")),2)
        self.assertIsNone(robot.find("equality"));self.assertIsNone(scene.find("equality"))
        self.assertEqual(len(robot.find("actuator")),29)
        tray=robot.find("./worldbody/body[@name='lm2_empty_tray']")
        self.assertIsNotNone(tray.find("freejoint"))
        self.assertEqual(float(tray.find("geom").get("mass")),.3)
        names={pair.get("geom2") for pair in robot.find("contact") if pair.get("geom1")=="lm2_empty_tray_geom"}
        self.assertEqual(names,set((*lm2.PAD_NAMES,"floor",*lm2.FORBIDDEN)))
        for before in ET.fromstring(raw_scene).find("keyframe"):
            after=scene.find("./keyframe/key[@name='%s']"%before.get("name"))
            np.testing.assert_array_equal(lm2.vec(before.get("qpos"),[]),lm2.vec(after.get("qpos"),[])[:36])
            self.assertEqual(before.get("ctrl"),after.get("ctrl"))
        for name in ("lm2_supported","lm2_unsupported"):
            key=scene.find("./keyframe/key[@name='%s']"%name)
            self.assertEqual(len(lm2.vec(key.get("qpos"),[])),43)
            self.assertEqual(len(lm2.vec(key.get("ctrl"),[])),29)
        with self.assertRaisesRegex(RuntimeError,"UPSTREAM_"):
            lm2.static_plan(raw_scene+b" ",raw_robot)

    def test_no_native(self):
        rt.assert_host()



class LM2NativeHost(unittest.TestCase):
    def test_budget_and_gate_order(self):
        from . import lm2_native as n
        jobs=n.schedule()
        self.assertEqual([sum(j["charged_controls"] for j in jobs[:k]) for k in (2,10,14)],[1000,17000,25000])
        self.assertEqual(len(jobs),14)
        rows=[]
        for j in jobs:
            rows += [dict(mode=j["mode"],command=j["command"],seed_index=i,
                     invalid=False,survived=True,pass_gate=True,tracking_rmse=[.1,.1,.2]) for i in range(4)]
        self.assertIsNone(n.stage_status(rows[:8],2))
        self.assertIsNone(n.stage_status(rows[:40],10))
        self.assertEqual(n.stage_status(rows,14),"CANDIDATE_PASS_REVIEW")
        rows[8]["pass_gate"]=False
        self.assertEqual(n.stage_status(rows[:40],10),"HOLD_POSE_COMPATIBILITY")
        rows[0]["pass_gate"]=False
        self.assertEqual(n.stage_status(rows[:8],2),"HOLD_PHYSICS_SANITY")
        rows[0]["invalid"]=True
        self.assertEqual(n.stage_status(rows[:4],1),"STOP_TECHNICAL")

    def test_tracking_pair_failures_block(self):
        from . import lm2_native as n
        rows=[]
        for j in n.schedule()[:10]:
            for i in range(4):
                rows.append(dict(mode=j["mode"],command=j["command"],seed_index=i,
                    invalid=False,survived=True,pass_gate=True,
                    tracking_rmse=[.13,.1,.2] if j["mode"]=="arm_pose_blend" else [.1,.1,.2]))
        self.assertEqual(n.stage_status(rows,10),"HOLD_POSE_COMPATIBILITY")

    def test_pyramidal_support_sign_and_contact_classification(self):
        from . import lm2_binding as b
        # Two pads, geom ordering swapped. Each normal is upward ON tray.
        geom=np.array([[10,99],[99,11],[0,99],[99,12]])
        frame=np.stack([np.array([[0,0,1],[1,0,0],[0,1,0]]),
                        np.array([[0,0,-1],[1,0,0],[0,-1,0]]),
                        np.array([[0,0,1],[1,0,0],[0,1,0]]),np.eye(3)]).astype(np.float32)
        adr=np.array([0,4,-1,-1]);dim=np.array([3]*4)
        dist=np.array([-.001,-.001,.01,.01]);margin=np.zeros(4)
        force=np.full(8,1.4715/4)
        result=b.contact_witness(np,geom,adr,dim,frame,dist,margin,force,99,np.array([10,11]),0,np.array([12]))
        np.testing.assert_allclose(result[0],[1.4715,1.4715]);self.assertTrue(result[3])
        self.assertFalse(result[1]);self.assertFalse(result[2])
        frame[1]*=-1
        result=b.contact_witness(np,geom,adr,dim,frame,dist,margin,force,99,np.array([10,11]),0,np.array([12]))
        self.assertEqual(result[0][1],0)
        dist[2:]=-.001
        result=b.contact_witness(np,geom,adr,dim,frame,dist,margin,force,99,np.array([10,11]),0,np.array([12]))
        self.assertTrue(result[1]);self.assertTrue(result[2])
        adr[0]=99
        self.assertFalse(b.contact_witness(np,geom,adr,dim,frame,dist,margin,force,99,np.array([10,11]),0,np.array([12]))[3])

    def test_matched_reset_and_no_fake_obs(self):
        from . import lm2_native as n
        a={k:np.zeros((4,2),np.float32) for k in ("qpos","qvel","actor","critic","rng")}
        b={k:v.copy() for k,v in a.items()}
        self.assertTrue(n.matched_reset(a,b)["actor_bytes_exact"])
        b["actor"][0,0]=5e-7
        self.assertFalse(n.matched_reset(a,b,cross_model=True)["actor_bytes_exact"])
        with self.assertRaises(RuntimeError):n.matched_reset(a,b)
        b["actor"][0,0]=2e-6
        with self.assertRaisesRegex(RuntimeError,"ACTOR_RESET_DRIFT"):n.matched_reset(a,b,cross_model=True)

    def test_consumed_slot_and_memory_gate(self):
        from . import lm2_native as n
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root=Path(tmp);slot=root/"once";slot.mkdir()
            with patch.object(n,"admission",return_value=({},b"",{},{})), patch.object(n,"SLOT",slot), \
                 patch.object(n.terrain,"STORAGE",root),patch.object(n.shutil,"disk_usage",return_value=type("D",(),{"free":rt.FREE_RESERVE})()), \
                 patch.object(rt,"gpu_sample") as probe,patch.object(n.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"SLOT_CONSUMED"):n.supervise(None,None)
                probe.assert_not_called();spawn.assert_not_called()
                slot.rmdir()
                probe.return_value=dict(uuid="test",used_mib=rt.GPU_CAP)
                with self.assertRaisesRegex(RuntimeError,"GPU_CAP"):n.supervise(None,None)
                self.assertFalse(slot.exists());spawn.assert_not_called()

    def test_charge_receipts_prefix(self):
        import tempfile
        from . import lm2_native as n
        import json
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)
            self.assertEqual(n.charged(slot),0)
            for j in n.schedule()[:2]:
                (slot/("batch_%02d_dispatch.json"%j["index"])).write_text(json.dumps(j))
            self.assertEqual(n.charged(slot),1000)
            (slot/"batch_01_dispatch.json").write_text("{}")
            with self.assertRaises((RuntimeError,KeyError)):n.charged(slot)

    def test_static_geometry_recompute_float_tolerance(self):
        from . import lm2_native as n
        self.assertLess(n.geometry_delta({"a":[1.,False,"pin"]},{"a":[1.+5e-11,False,"pin"]}),1e-9)
        with self.assertRaises(RuntimeError):n.geometry_delta({"a":1.},{"a":1.+1e-7})
        with self.assertRaises(RuntimeError):n.geometry_delta({"a":False},{"a":0})

    def test_trace_replay_and_tamper(self):
        from . import lm2_native as n
        import tempfile,json
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp);all_rows=[]
            geometry=dict(base_default_pose=[0.]*29,pose_adapter_normalized_target=[0.]*29)
            n.terrain.record(slot/"plan.json",dict(geometry=geometry))
            w={k:np.zeros((4,2),np.float32) for k in ("qpos","qvel","actor","critic","rng")}
            for j in n.schedule()[:2]:
                h=j["horizon"]; shape=(h,4)
                z=np.zeros(shape,np.float32)
                t={k:np.ones(shape,bool) for k in ("attempted","valid","finite","force_ok","command_ok","clock_ok","push_ok","target_ok","external_ok","contact_ok","penetration_ok")}
                t.update(fault=np.zeros(shape,bool),holder_error=np.zeros((*shape,2),np.float32),
                    holder_tilt=np.zeros((*shape,2),np.float32),tracking=np.zeros((*shape,3),np.float32),
                    force=np.zeros((*shape,29),np.float32),raw_action=np.zeros((*shape,29),np.float32),
                    effective_action=np.zeros((*shape,29),np.float32),ctrl=np.zeros((*shape,29),np.float32),
                    target=np.zeros((*shape,29),np.float32),height=z+.75,slip=z,reward=z,
                    joint_excess=z,ctrl_excess=z,tray_z=z+.8,tray_tilt=z,load=np.zeros((*shape,2),np.float32),
                    floor=np.zeros(shape,bool),forbidden=np.zeros(shape,bool))
                # Negative control deliberately fails floor/drop, so supported
                # batch can finish but no pose controls may be dispatched.
                mode=j["mode"]
                if mode=="supported":t["load"][:]=1.4715
                out=dict(ticks=t,survived=np.ones(4,bool),invalid=np.zeros(4,bool))
                rr=n.rows_for(j,out);all_rows+=rr
                name="batch_%02d"%j["index"]
                n.terrain.record(slot/(name+"_dispatch.json"),dict(**j,reset=n.digest_reset(w),
                    matched=None if mode=="unsupported" else n.matched_reset(w,w,cross_model=True)))
                trace=n.emit_trace(slot,name+"_trace",out,w)
                n.terrain.record(slot/(name+"_result.json"),dict(rows=rr,trace=trace))
            result=n.result_for(all_rows,2)
            self.assertEqual(result["status"],"HOLD_PHYSICS_SANITY")
            n.replay(slot,result)
            p=slot/"batch_00_trace.npz";p.write_bytes(p.read_bytes()+b"tamper")
            with self.assertRaisesRegex(RuntimeError,"TRACE_RECEIPT"):n.replay(slot,result)

    def test_projection_real_legacy(self):
        from . import lm2_binding as b
        raw=(rt.ROOT/"research/active_recovery/terrain_recovery.py").read_text()
        legacy=(rt.ROOT/"m463_coverage_env.py").read_text()
        self.assertIn("return yaw",b.project_builder(b.top_function(raw,"build_native_environment")))
        self.assertIn("m.jnt_range[1:30",b.projected_metrics(b.top_function(raw,"terrain_metrics")))
        self.assertIn("d.qpos[7:36]",b.project_r11(b.top_function(legacy,"r11_sample")))
        self.assertIn("d.qpos[7:36]",b.project_range(b.top_function(legacy,"r12_range_flags")))

    @unittest.skipUnless(os.environ.get("LM2_XML_FIXTURE") and (Path(os.environ["LM2_XML_FIXTURE"])/"joystick.py").is_file(),"pinned joystick fixture optional")
    def test_projection_pinned_joystick(self):
        import ast
        from . import lm2_binding as b
        from research.active_recovery.hard30_e2_binding import patch as project
        path=Path(os.environ["LM2_XML_FIXTURE"])/"joystick.py"
        self.assertEqual(abi.blob(path.read_bytes()),abi.SOURCE_PINS[abi.G1_DIR/"joystick.py"])
        raw=path.read_text()
        for name in ("_post_init","_get_obs","_get_reward"):
            compile(b.native_projection(name,b.extract_method(raw,"Joystick",name)),name,"exec")
        tr=(rt.ROOT/"research/active_recovery/terrain_recovery.py").read_text()
        calls=[x for x in ast.walk(ast.parse(tr)) if isinstance(x,ast.Call) and
            isinstance(x.func,ast.Name) and x.func.id=="project" and isinstance(x.args[0],ast.Constant)
            and x.args[0].value=="reset"]
        self.assertEqual(len(calls),1)
        reset=project(b.extract_method(raw,"Joystick","reset"),ast.literal_eval(calls[0].args[1]))
        out=b.native_projection("reset",reset)
        self.assertEqual(reset.count("jax.random.split("),out.count("jax.random.split("))
        self.assertIn("ctrl=qpos[7:36]",out)
        self.assertIn("1.375",out)

if __name__=="__main__":unittest.main()
