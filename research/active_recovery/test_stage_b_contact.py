"""Host-only tests and exact retained receipt replay; no synthetic physics PASS."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import stage_b_contact as b


class ContactGateTest(unittest.TestCase):
    def fixture(self):
        n=b.HORIZON+1
        z=dict(qpos=np.zeros((n,36)),qvel=np.zeros((n,35)),loads=np.zeros((n,5)),
            gap=np.zeros((n,2)),foot=np.zeros((n,2,3)),com=np.zeros((n,3)),clean=np.ones(n,bool))
        z['com'][:,0]=.15;z['com'][5:,0]=.05
        z['loads'][:]=[.65,0,0,.35,0];z['loads'][5:]=[.8,0,0,.2,0]
        z['loads'][25:]=[1,0,0,0,0];z['gap'][25:,1]=.03
        z['loads'][70:]=[.5,.5,0,0,0];z['gap'][70:]=.03
        return z

    def test_contact_sequence(self):
        r=b.physical_gate(self.fixture(),0)
        self.assertTrue(r['passed']);self.assertEqual(r['transfer_control'],7)
        self.assertEqual(r['clearance_control'],27);self.assertEqual(r['bilateral_control'],79)

    def test_no_shin_clearance(self):
        z=self.fixture();z['gap'][:,1]=0
        self.assertFalse(b.physical_gate(z,0)['passed'])

    def test_unordered_or_insufficient_transfer(self):
        z=self.fixture();z['com'][:]=0
        self.assertFalse(b.physical_gate(z,0)['passed'])

    def test_no_terminal_stabilization(self):
        z=self.fixture();z['qvel'][-10:,0]=.15
        self.assertFalse(b.physical_gate(z,0)['passed'])

    def test_slip_and_fault_not_forgiven(self):
        for bad in ('slip','fault','support'):
            z=self.fixture()
            if bad=='slip':z['foot'][30,0,0]=.006
            elif bad=='fault':z['clean'][30]=False
            else:z['loads'][30]=0
            self.assertFalse(b.physical_gate(z,0)['passed'])

    def test_no_release_before_landing(self):
        z=self.fixture();z['loads'][25:70]=[.6,.4,0,0,0]
        self.assertFalse(b.physical_gate(z,0)['passed'])

    def test_right_stance_mirror_gate(self):
        z=self.fixture();z['loads']=z['loads'][:,[1,0,3,2,4]]
        z['gap']=z['gap'][:,::-1];z['foot']=z['foot'][:,::-1]
        self.assertTrue(b.physical_gate(z,1)['passed'])

    def test_truncated_trace_not_pass(self):
        z={k:v[:110] for k,v in self.fixture().items()};self.assertFalse(b.physical_gate(z,0)['passed'])

    def test_null_no_relaxation(self):
        a=self.fixture();c=self.fixture();self.assertTrue(b.null_gate(a,c)['passed'])
        c['loads'][20,0]+=.0051;self.assertFalse(b.null_gate(a,c)['passed'])
        c={k:v[:-1] for k,v in c.items()};self.assertFalse(b.null_gate(a,c)['passed'])

    def test_budget_and_smooth(self):
        self.assertEqual(b.MAX_CONTROLS,3240)
        self.assertEqual(b.smooth(0),0);self.assertEqual(b.smooth(1),1)
        self.assertTrue(np.all(np.diff([b.smooth(t) for t in np.linspace(0,1,50)])>=0))

    def test_pinned_archive_real(self):
        path=os.environ.get('B3_CONTACT_SEARCH_DIR')
        if not path:self.skipTest('owner archive required')
        _,p,z,bank=b.read_search(Path(path).resolve())
        self.assertEqual(p['source'],b.SEARCH_RESULT_SOURCE)
        self.assertEqual(z['initial_qpos'].shape,(16,36));self.assertEqual(len(bank['qpos']),16)
        self.assertEqual(z['initial_plant'][list(b.DISCOVERY)].tolist(),[0,1,0,1])
        np.testing.assert_array_equal(z['initial_ctrl'][list(b.DISCOVERY)],z['initial_anchor'][list(b.DISCOVERY)])

    def test_reject_unpinned_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/b.SEARCH_SLOT;p.mkdir()
            with self.assertRaises(RuntimeError):b.read_search(Path(tmp))

    def test_reference_geometry_infeasible_not_admitted(self):
        # A deliberately immobile synthetic FK model exercises SciPy knot fit
        # and full-path readback; no synthetic robot feasibility inference.
        class Fake:
            lo=np.full(29,-2.);hi=np.full(29,2.);m=object()
            feet=np.array([1,2]);shins=np.array([3,4]);ground=np.arange(1,6)
            mj=SimpleNamespace(mj_integratePos=lambda m,q,v,u:None,
                mj_differentiatePos=lambda m,v,dt,a,c:v.fill(0))
            def data(self,q):return object()
            def fk(self,d,q):
                return dict(foot=np.array([[0.,0.,.02],[.1,.1,.25]]),
                    rot=np.stack([np.eye(3)]*2),shin_xy=np.array([[0.,0.],[.1,.2]]),
                    fg=np.array([0.,.2]),sg=np.array([.1,0.]),other=np.array([0.,.2,.1,0.,.2]),
                    com=np.array([.15,0.,.5]),root=.5,forbidden_gap=.1)
        q=np.zeros(36);q[2]=.5;q[3]=1.
        qs,r=b.contact_reference(Fake(),(q,np.zeros(35),np.zeros(29)),0,np.tile(q,(16,1)))
        self.assertEqual(qs.shape,(136,36));self.assertFalse(r['passed'])
        self.assertFalse(r['checks']['lift']);self.assertFalse(r['checks']['shift_contact'])
        self.assertLessEqual(r['fk_calls'],6*b.MAX_FK_CALLS)

    def test_continuous_forward_mock(self):
        class Mock:
            lo=np.full(29,-1.);hi=np.ones(29)
            m=object();force=np.tile([-100.,100.],(29,1))
            def __init__(self):
                self.calls=0
                self.mj=SimpleNamespace(mj_step=self.step,mj_forward=lambda m,d:None)
            def step(self,m,d):
                self.calls+=1;d.qpos[0]+=.00001;d.time+=.002
            def initial(self,state):
                q,v,u=state;d=SimpleNamespace(qpos=q.copy(),qvel=v.copy(),ctrl=u.copy(),
                    qfrc_applied=np.zeros(35),xfrc_applied=np.zeros((2,6)),qfrc_actuator=np.zeros(35),time=0.)
                return d,self.measure(d)
            def measure(self,d):
                return dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),actuator=np.zeros(29),
                    loads=np.array([.65,0,0,.35,0]),foot=np.zeros((2,3)),gap=np.zeros(2),foot_gap=np.zeros(2),com=np.zeros(3),
                    joint_excess=0.,ctrl_excess=0.,force_excess=0.,ground_gap=0.,other_active=False,
                    forbidden=False,forbidden_gap=.02,friction_ratio=0.,warnings=0,clean=self.calls<13)
        c=Mock();s=(np.zeros(36),np.zeros(35),np.zeros(29))
        trace,stats=b.forward(c,s,np.zeros((3,29)))
        self.assertEqual(stats['controls'],2);self.assertEqual(stats['completed_controls'],1)
        self.assertEqual(stats['substeps'],13);self.assertEqual(len(trace['sub_qpos']),13)
        self.assertFalse(trace['clean'][-1]);self.assertEqual(s[0][0],0.)
        self.assertAlmostEqual(trace['qpos'][-1,0],.00013)


if __name__=='__main__':unittest.main()
