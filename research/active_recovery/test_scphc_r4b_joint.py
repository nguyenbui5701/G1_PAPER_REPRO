import unittest
import numpy as np
from scphc_r4b_joint import joint_effort_proxy


def fixture():
    f=np.zeros((1,2,29),np.float32);f[0,0,0]=120;f[0,1,1]=-100
    m=dict(lanes=np.array([0],np.int32),actuator_trnid=np.stack((np.arange(1,30),-np.ones(29,int)),axis=-1)[None],
           actuator_trntype=np.zeros((1,29),np.int32),actuator_gear=np.tile(np.array([1,0,0,0,0,0],np.float32),(1,29,1)),
           jnt_type=np.array([[0]+[3]*29],np.int32),jnt_qposadr=np.array([[0]+list(range(7,36))],np.int32),
           jnt_dofadr=np.array([[0]+list(range(6,35))],np.int32),jnt_actfrcrange=np.tile(np.array([-100,100],np.float32),(1,30,1)),
           jnt_actfrclimited=np.array([[0]+[1]*29],np.uint8),actuator_forcerange=np.zeros((1,29,2),np.float32),
           actuator_forcelimited=np.zeros((1,29),np.uint8))
    return m,f,m['lanes']


class TestJoint(unittest.TestCase):
    def test_unlimited_actuator_limited_joint(self):
        m,f,l=fixture();x=joint_effort_proxy(m,f,l)
        self.assertEqual(x['actuator_limited_entries'],0);self.assertEqual(x['actuator_excess_rows'],0)
        self.assertEqual(x['conditional_excess_rows'],1);self.assertEqual(x['conditional_max_ratio'],1.2)
        self.assertFalse(x['actual_qfrc_verified']);self.assertFalse(x['calibration_authorized'])
    def test_mapping_permutation(self):
        m,f,l=fixture();m['actuator_trnid'][0,[0,1]]=m['actuator_trnid'][0,[1,0]]
        m['jnt_actfrcrange'][0,2]=[-200,200];x=joint_effort_proxy(m,f,l)
        self.assertEqual(x['conditional_excess_rows'],0);self.assertEqual(x['conditional_max_ratio'],1.)
    def test_unlimited_joint_unknown(self):
        m,f,l=fixture();m['jnt_actfrclimited'][:]=0
        x=joint_effort_proxy(m,f,l);self.assertEqual(x['known_ratio_entries'],0);self.assertIsNone(x['conditional_max_ratio'])
    def test_nonunit_gear(self):
        m,f,l=fixture();m['actuator_gear'][0,0,0]=2
        with self.assertRaisesRegex(ValueError,'UNIT_GEAR'):joint_effort_proxy(m,f,l)
    def test_duplicate_mapping(self):
        m,f,l=fixture();m['actuator_trnid'][0,1,0]=1
        with self.assertRaisesRegex(ValueError,'JOINT_MAP'):joint_effort_proxy(m,f,l)
    def test_flag_and_lane_tamper(self):
        m,f,l=fixture();m['jnt_actfrclimited'][0,1]=2
        with self.assertRaisesRegex(ValueError,'JOINT_LIMITS'):joint_effort_proxy(m,f,l)
        m,f,l=fixture()
        with self.assertRaisesRegex(ValueError,'LANE_BIND'):joint_effort_proxy(m,f,np.array([1],np.int32))
    def test_nan_rejected(self):
        m,f,l=fixture();f[0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'FORCE_SCHEMA'):joint_effort_proxy(m,f,l)

if __name__=='__main__': unittest.main()
