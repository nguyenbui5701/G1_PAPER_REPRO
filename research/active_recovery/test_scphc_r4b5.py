import unittest
import numpy as np
from scphc_r4b5 import plan,replay_effort,capture_effort,HORIZON,CLAMPCTRL_BIT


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

    def test_capture_same_arrays(self):
        from types import SimpleNamespace as N
        k=fixture();m=N(nu=29,nv=35,njnt=30,opt=N(disableflags=CLAMPCTRL_BIT),ngravcomp=0,
            dof_jntid=k['dof_jntid'],jnt_actfrcrange=k['joint_range'],jnt_actfrclimited=k['joint_limited'],jnt_actgravcomp=k['joint_actgravcomp'])
        d=N(actuator_force=k['force'],actuator_moment=k['moment'],qfrc_gravcomp=k['gravcomp'],qfrc_actuator=k['applied'])
        x=capture_effort(np,m,d);self.assertFalse(x['clamp_enabled'])
        self.assertTrue(replay_effort(**x['effort'])['definite_demand_excess'][6])
        d.actuator_moment=d.actuator_moment.flatten()
        with self.assertRaisesRegex(ValueError,'CAPTURE_SHAPE'):capture_effort(np,m,d)
    def test_dot_overflow_risk(self):
        k=fixture();k['moment'][0,6]=np.float32(1e30);k['force'][0]=np.float32(1e30)
        with self.assertRaisesRegex(ValueError,'DOT_OVERFLOW_RISK'):replay_effort(**k)



class TestBoundB5(unittest.TestCase):
    def model_row(self):
        k=fixture();model=dict(actuator_joint_ids=np.arange(1,30,dtype=np.int32),actuator_trntype=np.zeros(29,np.int32),
            jnt_type=np.array([0]+[3]*29,np.int32),jnt_dofadr=np.array([0]+list(range(6,35)),np.int32),
            actuator_gear=np.tile(np.array([1,0,0,0,0,0],np.float32),(29,1)),actuator_ctrlrange=np.tile(np.array([-1,1],np.float32),(29,1)),actuator_ctrllimited=np.ones(29,np.int32),
            actuator_forcerange=np.zeros((29,2),np.float32),actuator_forcelimited=np.zeros(29,np.int32),disableflags=0,
            dof_jntid=k['dof_jntid'],jnt_actfrcrange=k['joint_range'],jnt_actfrclimited=k['joint_limited'],
            jnt_actgravcomp=k['joint_actgravcomp'],ngravcomp=0)
        ctrl=np.zeros(29,np.float32);ctrl[0]=2
        return model,dict(request=ctrl.copy(),ctrl=ctrl,**{x:k[x] for x in ('force','moment','gravcomp','applied')})
    def test_descriptor_and_contract(self):
        import scphc_r4b5 as b
        c=b.held_contract([7331,7357,7601,7613]);self.assertEqual(c['groups'],480)
        self.assertEqual(c['schedule_cap'],219120);self.assertEqual(c['physical_cap'],240000)
        self.assertEqual(max(x['cap'] for x in c['plan']),485);self.assertFalse(c['seed_registry_verified']);self.assertFalse(c['numerical_approved'])
    def test_actual_moment_and_joint_limit_binding(self):
        from scphc_r4b5 import replay_bound_unit_effort
        m,r=self.model_row();x=replay_bound_unit_effort(m,**r)
        self.assertTrue(x['request_excess'][0]);self.assertTrue(x['unit_demand_excess'][6]);self.assertTrue(x['all_actuated_joint_limits_known']);self.assertIsNone(x['mastery'])
        r['moment'][0,6]=2
        with self.assertRaisesRegex(ValueError,'MOMENT_BIND'):replay_bound_unit_effort(m,**r)
    def test_bound_and_unknown(self):
        from scphc_r4b5 import replay_bound_unit_effort
        m,r=self.model_row();r['force'][0]=100;x=replay_bound_unit_effort(m,**r)
        self.assertFalse(x['unit_demand_excess'][6]);self.assertTrue(x['applied_at_bound'][6])
        m['jnt_actfrclimited'][1]=0;x=replay_bound_unit_effort(m,**r);self.assertFalse(x['all_actuated_joint_limits_known'])
    def test_request_and_disabled(self):
        from scphc_r4b5 import replay_bound_unit_effort
        m,r=self.model_row();r['request'][1]=-0.
        with self.assertRaisesRegex(ValueError,'REQUEST_BIND'):replay_bound_unit_effort(m,**r)
        m,r=self.model_row();m['disableflags']=1<<10
        with self.assertRaisesRegex(ValueError,'ACTUATION_DISABLED'):replay_bound_unit_effort(m,**r)
    def test_gravity_and_mapping_permutation(self):
        from scphc_r4b5 import replay_bound_unit_effort
        m,r=self.model_row();m['actuator_joint_ids'][[0,1]]=m['actuator_joint_ids'][[1,0]]
        r['moment'][[0,1]]=r['moment'][[1,0]];r['applied'][:]=0;r['applied'][7]=90
        m['ngravcomp']=1;m['jnt_actgravcomp'][2]=1;r['gravcomp'][7]=-30
        x=replay_bound_unit_effort(m,**r);self.assertEqual(x['exact_unit_demand'][7],90)

if __name__=='__main__':unittest.main()
