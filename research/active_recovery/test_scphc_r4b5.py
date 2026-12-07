import unittest
import numpy as np
from scphc_r4b5 import plan,replay_effort,HORIZON


def fixture():
    m=np.zeros((29,35),np.float32);m[:,6:]=np.eye(29,dtype=np.float32)
    f=np.zeros(29,np.float32);f[0]=120
    a=np.zeros(35,np.float32);a[6]=100
    return dict(force=f,moment=m,gravcomp=np.zeros(35,np.float32),applied=a,
                dof_jntid=np.r_[np.zeros(6,dtype=np.int32),np.arange(1,30,dtype=np.int32)],
                joint_range=np.tile(np.array([-100,100],np.float32),(30,1)),
                joint_limited=np.array([0]+[1]*29,np.int32),joint_actgravcomp=np.zeros(30,np.int32),
                ngravcomp=0,actuation_disabled=False)


class TestB5(unittest.TestCase):
    def test_plan(self):
        p=plan([7331,7357,7601,7613]);self.assertEqual(len(p)*HORIZON,240000)
        self.assertEqual(len(set(p)),480)
        with self.assertRaisesRegex(ValueError,'SEED_OVERLAP'):plan([18425001])
    def test_clamped(self):
        x=replay_effort(**fixture());self.assertTrue(x['definite_demand_excess'][6]);self.assertEqual(x['measured_applied'][6],100)
        self.assertFalse(x['actual_provenance_verified'])
    def test_gravity(self):
        k=fixture();k['ngravcomp']=1;k['joint_actgravcomp'][1]=1;k['gravcomp'][6]=-30;k['applied'][6]=90
        x=replay_effort(**k);self.assertFalse(x['definite_demand_excess'][6]);self.assertEqual(x['demand'][6],90)
    def test_mapping(self):
        k=fixture();k['dof_jntid'][7]=1
        with self.assertRaisesRegex(ValueError,'DOF_MAP'):replay_effort(**k)
    def test_applied_mutation(self):
        k=fixture();k['applied'][6]=99
        with self.assertRaisesRegex(ValueError,'QFRC_REPLAY'):replay_effort(**k)
        k=fixture();k['applied'][6]=np.nextafter(np.float32(100),np.float32(101))
        with self.assertRaisesRegex(ValueError,'APPLIED_RANGE'):replay_effort(**k)
    def test_unknown_and_disabled(self):
        k=fixture();k['joint_limited'][1]=0;k['applied'][6]=120
        self.assertFalse(replay_effort(**k)['joint_limit_known'][6])
        k=fixture();k['actuation_disabled']=True;k['applied'][:]=0
        self.assertIsNone(replay_effort(**k)['demand'])
    def test_boundary_uncertain(self):
        k=fixture();k['force'][0]=100
        x=replay_effort(**k);self.assertFalse(x['definite_demand_excess'][6]);self.assertTrue(x['possible_demand_excess'][6])
    def test_nan(self):
        k=fixture();k['moment'][0,6]=np.nan
        with self.assertRaisesRegex(ValueError,'FLOAT_moment'):replay_effort(**k)

if __name__=='__main__':unittest.main()
