import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .test_lf1_r4_solver_attribution import pair_fixture
from .lf1_r4_euler_attribution import verify_plan, dense_mass, read_euler, held_scan, historical_joint_identity


class R4EulerTest(unittest.TestCase):
    def read(self,p,a,d,disabled):
        return read_euler(p,a,constraint_rows=2,raw_mass=a['mass'],sparse=False,
                          parents=None,addresses=None,damping=d,eulerdamp_disabled=disabled)

    def test_implicit_damping_distinguishes_solver_acceleration(self):
        p,a=pair_fixture(); t=p['trace']; t['qacc'][9,6]=2; t['qfrc_smooth'][9,6]=2
        d=np.zeros(35,np.float32);d[6]=500
        t['post_qvel'][9,6]=np.float32(.002)
        p['terminal_qvel'][6]=p['successor_qvel'][6]=t['post_qvel'][9,6]
        r=self.read(p,a,d,False)
        self.assertEqual(r['euler_reference_acceleration'][9,6],1.)
        self.assertAlmostEqual(r['velocity_update_residual'][9,6],-.002)
        self.assertAlmostEqual(r['euler_velocity_residual'][9,6],0.,places=9)
        self.assertFalse(r['euler_model_binding_verified'])

    def test_disabled_branch_uses_qacc(self):
        p,a=pair_fixture(); p['trace']['qacc'][9,6]=2
        r=self.read(p,a,np.ones(35,np.float32),True)
        self.assertEqual(r['euler_reference_acceleration'][9,6],2.)
        self.assertEqual(r['euler_minus_solver_acceleration'][9,6],0.)

    def test_sparse_packing_and_topology_rejection(self):
        parents=np.full(35,-1,np.int32);parents[1]=0
        addresses=np.arange(35,dtype=np.int32);addresses[2:]+=1
        raw=np.zeros((10,36),np.float32);raw[:,0]=2;raw[:,1]=3;raw[:,2]=.25
        m=dense_mass(raw,sparse=True,parents=parents,addresses=addresses)
        np.testing.assert_array_equal(m[0,:2,:2],[[2,.25],[.25,3]])
        addresses[1]=2
        with self.assertRaises(ValueError):dense_mass(raw,sparse=True,parents=parents,addresses=addresses)

    def test_reject_mismatched_mass_and_damping(self):
        p,a=pair_fixture();m=a['mass'].copy();m[0,0,0]=2
        with self.assertRaises(ValueError):read_euler(p,a,constraint_rows=2,raw_mass=m,sparse=False,parents=None,addresses=None,damping=np.zeros(35,np.float32),eulerdamp_disabled=False)
        with self.assertRaises(ValueError):self.read(p,a,-np.ones(35,np.float32),False)

    def test_exact_plan_and_tampering(self):
        raw=Path(__file__).with_name('lf1_r4_historical_plan.json').read_bytes()
        self.assertEqual(verify_plan(raw)['proposed_control_cap'],49)
        with self.assertRaises(ValueError):verify_plan(raw+b' ')

    def test_capture_chronology_without_native(self):
        p,a=pair_fixture();t=p['trace'];calls=[]
        class State(SimpleNamespace):
            def replace(self,**kw):return State(**(vars(self)|kw))
        start=State(qpos=p['start_qpos'],qvel=p['start_qvel'],qM=a['mass'][0],**{k:x[0] for k,x in t.items() if not k.startswith(('pre_','post_'))})
        def f(m,d):calls.append('forward');return d
        def e(m,d):calls.append('euler');return d
        def scan(body,carry,x,length):
            rows=[]
            for _ in range(length):carry,row=body(carry,None);rows.append(row)
            return carry,rows
        out,rows=held_scan(scan,f,e,lambda m,d:d.qM,lambda d:{},lambda d:{},np.asarray,None,start,p['target'])
        self.assertEqual(calls,['forward','euler']*10)
        self.assertEqual(len(rows),10);self.assertIs(rows[0]['raw_mass'],start.qM)
        self.assertIs(out.qpos,start.qpos)

    def test_historical_identity_not_fullstate_certificate(self):
        p,a=pair_fixture();t=p['trace'];row=dict(lane=4,index=0,extras=dict(lf0_episode=0,lf0_tick=0,lf0_closed=False,lf0_target=p['target'].tolist(),lf0_substeps=dict(trace=dict(qpos=t['pre_qpos'][:,7:].tolist(),qvel=t['pre_qvel'][:,6:].tolist(),ctrl=t['ctrl'].tolist())),lf0_physical=dict(qpos=p['terminal_qpos'][7:].tolist(),qvel=p['terminal_qvel'][6:].tolist()),lf0_successor_qpos=p['successor_qpos'].tolist(),lf0_successor_qvel=p['successor_qvel'].tolist()))
        self.assertFalse(historical_joint_identity(p,row,4,0)['exact_fullstate_parity'])
        row['extras']['lf0_successor_qvel'][0]=1
        with self.assertRaises(ValueError):historical_joint_identity(p,row,4,0)
