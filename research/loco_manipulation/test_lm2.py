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


if __name__=="__main__":unittest.main()
