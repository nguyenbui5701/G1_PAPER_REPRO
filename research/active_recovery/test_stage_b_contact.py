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


class ContactOnlineTest(unittest.TestCase):
    def test_r2_receipts_exact(self):
        path=os.environ.get('B3_CONTACT_R1_DIR');search=os.environ.get('B3_CONTACT_SEARCH_DIR')
        if not path or not search:self.skipTest('owner archives required')
        r1=b.r2_read_r1(Path(path));_,_,z,_=b.read_search(Path(search).resolve())
        b.r2_validate_starts(z,r1[2])
        self.assertEqual(list(r1[2]),list(b.DISCOVERY))
        z['initial_qpos']=z['initial_qpos'].copy();z['initial_qpos'][0,0]+=.01
        with self.assertRaisesRegex(RuntimeError,'R2_SEARCH_START'):b.r2_validate_starts(z,r1[2])

    def test_r2_invalid_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'R2_R1_MISSING'):b.r2_read_r1(Path(tmp))

    def test_r2_bounds_and_budget(self):
        cm=SimpleNamespace(lo=np.full(29,-1.),hi=np.ones(29))
        prev=np.zeros(29);prev[20]=.49
        lo,hi=b.r2_bounds(cm,prev,np.zeros(29))
        self.assertEqual(hi[20],.5);self.assertAlmostEqual(lo[20],.39)
        self.assertEqual(b.R2_MAX_MAIN,720)
        self.assertEqual(b.R2_MAX_PREVIEW,1440)
        self.assertEqual(b.R2_MAX_FORWARD,21600)

    def test_r2_convex_response(self):
        base=np.array([0.,0.,0.]);J=np.array([[1.,0.],[0.,1.],[1.,1.]])
        delta,info=b.r2_solve_linear(base,J,np.array([-.1,-.1]),np.array([.1,.1]),
            np.array([.05,.03,.06]),np.full(3,.001),np.array([0.,-1.,1.]))
        self.assertGreater(delta[0],0);self.assertGreater(delta[1],0)
        self.assertLess(info['linear_cost_after'],info['linear_cost_before'])
        self.assertLessEqual(abs(delta).max(),.100000001)

    def test_r2_frozen_dimension(self):
        x,_=b.r2_solve_linear(np.array([0.]),np.array([[1.,1.]]),np.zeros(2),np.array([0.,.10]),
            np.array([.05]),np.array([.001]),np.array([0.]))
        self.assertEqual(x[0],0.);self.assertGreater(x[1],.04)

    def test_r2_maintain_transfer_during_release(self):
        z=ContactGateTest().fixture()
        # Stance gain is retained only during shift then lost during clearance.
        z['loads'][25:70,0]=.65
        phase,g=b.r2_phase(z,0)
        self.assertEqual(phase,1)
        self.assertIsNotNone(g['clearance_control'])
        self.assertIsNone(g['maintained_clearance_control'])
        self.assertEqual(b.r2_phase(ContactGateTest().fixture(),0)[0],2)

    def test_r2_no_release_from_dirty_trace(self):
        z=ContactGateTest().fixture();z['clean'][4]=False
        self.assertEqual(b.r2_phase(z,0)[0],0)

    def test_r2_safety_support_and_slip(self):
        row=dict(clean=True,loads=np.array([.7,0.,0.,.3,0.]),foot=np.zeros((2,3)))
        start=dict(foot=row['foot'].copy())
        self.assertTrue(b.r2_safe(row,start,0))
        row['foot'][0,0]=.0051
        self.assertFalse(b.r2_safe(row,start,0))
        row['foot'][0,0]=0.;row['loads'][:]=0.
        self.assertFalse(b.r2_safe(row,start,0))

    def test_r2_full_mock_controller(self):
        # Mock algebra/integration ABI, not humanoid physics or qualification.
        from unittest.mock import patch
        class Fake:
            lo=np.full(29,-1.);hi=np.ones(29);force=np.tile([-100.,100.],(29,1))
            ground=np.arange(4);m=SimpleNamespace(jnt_range=np.tile([-1.,1.],(30,1)))
            def __init__(self):
                self.mj=SimpleNamespace(mjtState=SimpleNamespace(mjSTATE_INTEGRATION=1),
                    mj_stateSize=lambda m,s:101,mj_getState=self.get,mj_setState=self.set,
                    mj_resetData=self.reset,MjData=lambda m:self.data(),mj_step=self.step,
                    mj_forward=self.forward,mj_integratePos=self.integrate)
            def data(self):
                return SimpleNamespace(qpos=np.zeros(36),qvel=np.zeros(35),ctrl=np.zeros(29),time=0.,
                       qacc=np.zeros(35),qfrc_actuator=np.zeros(35),qfrc_applied=np.zeros(35),xfrc_applied=np.zeros((2,6)))
            def get(self,m,d,x,s):x[:]=np.r_[d.time,d.qpos,d.qvel,d.ctrl]
            def set(self,m,d,x,s):d.time=x[0];d.qpos[:]=x[1:37];d.qvel[:]=x[37:72];d.ctrl[:]=x[72:]
            def reset(self,m,d):self.set(m,d,np.zeros(101),1)
            def forward(self,m,d):d.qacc[6:]=d.ctrl*10;d.qacc[0]=d.ctrl[0]*2
            def step(self,m,d):
                self.forward(m,d);d.qvel+=.002*d.qacc;self.integrate(m,d.qpos,d.qvel,.002);d.time+=.002
            def integrate(self,m,q,v,dt):q[:3]+=dt*v[:3];q[7:]+=dt*v[6:]
            def gap(self,d,ids):return np.zeros(len(ids))
            def fk(self,d,q):
                return dict(com=np.array([-.15+q[0],0.,.4+q[2]]),foot=np.zeros((2,3)),
                    rot=np.stack([np.eye(3)]*2),fg=np.zeros(2),sg=np.zeros(2),other=np.zeros(4),forbidden_gap=.02)
            def measure(self,d):
                return dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),actuator=np.zeros(29),
                    loads=np.array([.65,0.,0.,.35,0.]),foot=np.zeros((2,3)),gap=np.zeros(2),foot_gap=np.zeros(2),
                    com=self.fk(d,d.qpos)['com'],joint_excess=0.,ctrl_excess=0.,force_excess=0.,ground_gap=0.,
                    other_active=False,forbidden=False,forbidden_gap=.02,friction_ratio=0.,warnings=0,clean=True)
            def initial(self,state):
                d=self.data();d.qpos[:],d.qvel[:],d.ctrl[:]=state;return d,self.measure(d)
        cm=Fake();state=(np.zeros(36),np.zeros(35),np.zeros(29))
        with patch.object(b,'R2_HORIZON',4):
            trace,preview,lin,r=b.r2_run(cm,state,0)
        self.assertEqual(r['counts']['main_controls'],4);self.assertEqual(r['counts']['main_substeps'],40)
        self.assertEqual(r['counts']['linear_forward'],90)
        self.assertTrue(all(d['main_preview_exact'] for d in r['decisions']))
        self.assertEqual(r['phase'],0);self.assertEqual(trace['ctrl'].shape,(5,29))
        self.assertTrue(np.array_equal(trace['ctrl'][1],state[2]))
        self.assertEqual(len(lin),3);self.assertEqual(len(preview),r['counts']['preview_substeps'])
        self.assertEqual(state[0][0],0.)
        # R3 shares the same main/preview integration and exact start;
        # model response is now measured through actual mock substeps.
        with patch.object(b,'R2_HORIZON',4):
            trace,preview,lin,r=b.r2_run(cm,state,0,r3=True)
        self.assertEqual(r['counts']['main_controls'],4)
        self.assertEqual(r['counts']['linear_controls'],3*31)
        self.assertEqual(r['counts']['linear_forward'],r['counts']['linear_substeps'])
        self.assertTrue(all(d['main_preview_exact'] for d in r['decisions']))
        self.assertTrue(all(d['linear_null_exact'] for d in r['decisions'][1:]))
        self.assertTrue(all(x['common_substeps']==10 for x in lin))
        self.assertTrue(all(x['probe_com_delta'].shape==(29,3) for x in lin))
        np.testing.assert_array_equal(trace['ctrl'][1],state[2])
        # R4 continues exactly from a retained prefix using the existing
        # controller and records the real integration-state fork. Synthetic
        # mock only: not proof of physical feasibility.
        retained=trace
        cm.r4=dict(prefix=2,horizon=4,guide=state[0],landing_xy=np.zeros(2),
                   center_cap=.005,brake_seconds=.08)
        extra=dict(point_slip_mps=np.zeros(2),foot_contact_count=np.ones(2,int),
                   foot_cop_xy=np.zeros((2,2)),foot_rot=np.stack([np.eye(3)]*2),pelvis_up=1.)
        with patch.object(b,'r4_contact_kinematics',return_value=extra),patch.object(b,'mapping_audit',return_value=0.):
            rr,pp,ll,report=b.r2_run(cm,state,0,r3=True,retained=retained)
            self.assertEqual(report['counts']['main_controls'],4)
            self.assertEqual(sum(d.get('retained_prefix_exact',False) for d in report['decisions']),2)
            self.assertEqual(rr['fork_control'],2)
            self.assertEqual(rr['fork_state'].shape,(101,))
            corrupted={k:v.copy() for k,v in retained.items()}
            corrupted['sub_qpos'][0,0]+=1e-6
            with self.assertRaisesRegex(RuntimeError,'R4_PREFIX_qpos'):
                b.r2_run(cm,state,0,r3=True,retained=corrupted)
            # R43 reuses the actual archived candidate, and only that one.
            # Same mock physics as above: tests control flow, not feasibility.
            selected=report['decisions'][2]['selected_attempt']
            sample=[x for x in pp if x['control']==3 and x['attempt']==selected]
            prev={k:np.asarray([r[k] for r in sample]) for k in sample[0]
                  if k not in ('control','attempt')}
            cm.r4['r43_trial']=dict(attempt=selected,preview=prev)
            tt,pr,ll,rep=b.r2_run(cm,state,0,r3=True,retained=rr)
            self.assertTrue(rep['decisions'][2]['r43_archived_preview_exact'])
            self.assertEqual(rep['decisions'][2]['r43_forced_attempt'],selected)
            self.assertEqual(len(rep['decisions'][2]['previews']),1)
            self.assertNotIn('r43_forced_attempt',rep['decisions'][3])
            self.assertEqual(rep['counts']['linear_controls'],31)
            np.testing.assert_array_equal(tt['fork_state'],rr['fork_state'])
            bad=dict(rr,fork_state=rr['fork_state']+1e-6)
            with self.assertRaisesRegex(RuntimeError,'R43_ARCHIVED_FULLSTATE'):
                b.r2_run(cm,state,0,r3=True,retained=bad)
            prev['qpos']=prev['qpos'].copy();prev['qpos'][0,0]+=1e-6
            with self.assertRaisesRegex(RuntimeError,'R43_ARCHIVED_ACTION_PARITY'):
                b.r2_run(cm,state,0,r3=True,retained=rr)
        del cm.r4
        # Zero physical response (despite target perturbations) retries
        # once, then holds without a second main control.
        old=cm.mj.mj_forward
        cm.mj.mj_forward=lambda m,d:d.qacc.fill(0.)
        with patch.object(cm,'forward',side_effect=lambda m,d:d.qacc.fill(0.)),patch.object(b,'R2_HORIZON',4):
            trace,preview,lin,r=b.r2_run(cm,state,0,r3=True)
        cm.mj.mj_forward=old
        self.assertEqual(r['status'],'HOLD_RESPONSE_UNOBSERVABLE')
        self.assertEqual(r['counts']['main_controls'],1)
        self.assertEqual(r['counts']['linear_controls'],60)
        self.assertEqual(len(r['decisions'][-1]['response_trials']),2)
        # A failed perturbation has a shorter actual prefix: do not
        # extrapolate its result or compare it against a later baseline.
        d,_=cm.initial(state);snap=b.r2_snapshot(cm,d);origin=b.r2_readback(cm,d)
        native_interval=b.r2_interval
        def cut(cm,scratch,u,origin,p):
            out=native_interval(cm,scratch,u,origin,p)
            return out[:3] if u[1]!=0. else out
        with patch.object(b,'r2_interval',side_effect=cut):
            _,info,raw=b.r3_proposal(cm,d,cm.data(),snap,origin,0,0,state[2])
        self.assertEqual(info['common_substeps'],3)
        self.assertEqual(raw['probe_substeps'][1],3)
        self.assertFalse(raw['probe_clean'][1])
        counter=[0]
        def divergent(*args):
            out=native_interval(*args);counter[0]+=1
            if counter[0]==2:out[-1]['com']=out[-1]['com']+1e-6
            return out
        with patch.object(b,'r2_interval',side_effect=divergent):
            _,info,raw=b.r3_proposal(cm,d,cm.data(),snap,origin,0,0,state[2])
        self.assertEqual(info['response_hold'],'HOLD_LINEAR_NULL')
        self.assertEqual(info['linear_controls'],2)
        self.assertIsNone(raw)
        np.testing.assert_array_equal(b.r2_snapshot(cm,d)[1],snap[1])
        # Phase-dependent residual layout must remain stackable in telemetry.
        d,_=cm.initial(state);snap=b.r2_snapshot(cm,d)
        out=b.r2_feature_model(cm,d,cm.data(),cm.data(),snap,state[2])
        first=b.r2_readback(cm,d)
        self.assertEqual(b.r2_features(cm,first,first,0,0,out)[0].shape,
                         b.r2_features(cm,first,first,0,1,out)[0].shape)
        # Unsafe previews must never advance main state.
        with patch.object(b,'r2_safe',side_effect=lambda row,origin,p:row['time']==0.):
            trace,preview,lin,r=b.r2_run(cm,state,0)
        self.assertEqual(r['status'],'HOLD_NATIVE_PREVIEW')
        self.assertEqual(r['counts']['main_controls'],0)
        self.assertEqual(r['counts']['preview_substeps'],1)
        self.assertEqual(len(trace['qpos']),1)


class ContactHierarchyTest(unittest.TestCase):
    def test_lower_tier_cannot_purchase_com(self):
        # One variable: outward COM increases with x while stance improves.
        vals=np.array([0.,0.,.10])
        J=np.array([[0.],[1.],[-1.]])
        x,info=b.r3_solve_linear(vals,J,np.array([0.]),np.array([.10]),
            np.zeros(3),np.ones(3),np.arange(3))
        self.assertTrue(info['solver_success'])
        self.assertLessEqual(x[0],2e-7)

    def test_joint_braking_has_priority_over_com(self):
        # Viability requires x>=.08; COM would prefer x<=0.
        x,info=b.r3_solve_linear(np.array([.08,0.,.10]),np.array([[-1.],[1.],[-1.]]),
            np.zeros(1),np.array([.10]),np.zeros(3),np.ones(3),np.arange(3))
        self.assertTrue(info['solver_success'])
        self.assertAlmostEqual(x[0],.08,places=6)

    def test_tie_break_failure_keeps_certified_hierarchy_only(self):
        from unittest.mock import patch
        from scipy.optimize import linprog
        def fail_final(c,*args,**kwargs):
            if len(c)==2 and kwargs.get('options',{}).get('presolve') is False:
                return SimpleNamespace(success=False,status=2,message='injected false infeasible',x=None)
            return linprog(c,*args,**kwargs)
        with patch('scipy.optimize.linprog',side_effect=fail_final):
            x,info=b.r3_solve_linear(np.array([.08,0.,.10]),np.array([[-1.],[1.],[-1.]]),
                np.zeros(1),np.array([.10]),np.zeros(3),np.ones(3),np.arange(3))
        self.assertTrue(info['solver_success'])
        self.assertFalse(info['tie_break_used'])
        self.assertEqual(info['tie_break_status'],2)
        self.assertAlmostEqual(x[0],.08,places=6)
        self.assertLessEqual(info['max_lock_excess'],1e-7)

    def test_failed_primary_lp_does_not_admit(self):
        from unittest.mock import patch
        with patch('scipy.optimize.linprog',return_value=SimpleNamespace(
                success=False,status=2,message='injected primary failure',x=None)):
            _,info=b.r3_solve_linear(np.array([0.]),np.array([[1.]]),
                np.zeros(1),np.ones(1),np.zeros(1),np.ones(1),np.zeros(1))
        self.assertFalse(info['solver_success'])
        self.assertEqual(info['failed_level'],0)

    def test_primary_success_with_bad_bound_is_retried_and_certified(self):
        from unittest.mock import patch
        from scipy.optimize import linprog
        calls=[]
        def inaccurate_once(c,*args,**kwargs):
            result=linprog(c,*args,**kwargs);calls.append(kwargs.get('options'))
            if len(calls)==1:result.x[0]=.100001
            return result
        with patch('scipy.optimize.linprog',side_effect=inaccurate_once):
            x,info=b.r3_solve_linear(np.array([.08,0.]),np.array([[-1.],[1.]]),
                np.array([0.]),np.array([.10]),np.zeros(2),np.ones(2),np.arange(2))
        self.assertTrue(info['solver_success'])
        self.assertFalse(info['solver_attempts'][0]['certified'])
        self.assertTrue(info['solver_attempts'][1]['certified'])
        self.assertEqual(calls[1]['primal_feasibility_tolerance'],1e-9)
        self.assertLessEqual(x[0],.10)

    def test_bad_lock_success_is_lane_hold_not_exception(self):
        from unittest.mock import patch
        from scipy.optimize import linprog
        calls=[]
        def bad_lower(c,*args,**kwargs):
            result=linprog(c,*args,**kwargs);calls.append(1)
            if len(calls)>1:
                result.x[0]=0.;result.success=True
            return result
        with patch('scipy.optimize.linprog',side_effect=bad_lower):
            x,info=b.r3_solve_linear(np.array([.08,0.]),np.array([[-1.],[1.]]),
                np.array([0.]),np.array([.10]),np.zeros(2),np.ones(2),np.arange(2))
        self.assertFalse(info['solver_success'])
        self.assertEqual(info['failed_level'],1)
        self.assertGreater(info['solver_attempts'][-1]['lock_excess'],.01)
        self.assertGreaterEqual(x[0],.079999)

    def test_real_r3_failure_archive(self):
        # The old archive did not persist the exact ctrlrange values.
        # Reconstruct joint ranges from the recorded feature goals and
        # trust bound, confirm replayed tier violations against receipt.
        import hashlib,io,json,tarfile
        path=os.environ.get('B3_CONTACT_R3_ARCHIVE')
        if not path:self.skipTest('Owner R3 archive not provided')
        blob=Path(path).read_bytes()
        self.assertEqual(hashlib.sha256(blob).hexdigest(),
            '5b550c072c564efeb333e600b3bdcba50dc55dceeb8b20e63a7ea990c72d9dfa')
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            inner=t.extractfile(next(m for m in t if m.name.endswith('.tar.gz'))).read()
        with tarfile.open(fileobj=io.BytesIO(inner)) as t:
            files={m.name.split('/')[-1]:t.extractfile(m).read() for m in t if m.isfile()}
        for lane in b.DISCOVERY:
            with self.subTest(lane=lane):
                root=f'lane{lane}_online'
                with np.load(io.BytesIO(files[root+'_linear.npz']),allow_pickle=False) as f:
                    z={k:v[0] for k,v in f.items()}
                with np.load(io.BytesIO(files[root+'.npz']),allow_pickle=False) as f:
                    ctrl=f['ctrl'][-1]
                old=json.loads(files[root+'_decisions.json'])[-1]
                self.assertEqual(old['response_hold'],'HOLD_HIERARCHICAL_SOLVER')
                self.assertEqual(len(old['stages']),3)
                lo=np.maximum(-z['goals'][29:58]-.0015-ctrl,-b.R2_TRUST)
                hi=np.minimum(z['goals'][:29]+.0015-ctrl,b.R2_TRUST)
                x,info=b.r3_solve_linear(z['baseline'],z['jacobian'],lo,hi,z['goals'],z['scales'],z['kinds'])
                self.assertTrue(info['solver_success'])
                self.assertLessEqual(info['max_lock_excess'],1e-7)
                self.assertLessEqual(np.linalg.norm(x,ord=1),np.linalg.norm(z['delta'],ord=1)+1e-7)
                for a,c in zip(old['stages'],info['stages']):
                    self.assertAlmostEqual(a['max_violation'],c['max_violation'],places=7)

    def test_preview_no_weighted_trade(self):
        groups=np.arange(4)
        def score(e):return tuple(np.repeat(e,2)),np.asarray(e,float),groups
        old=score([0,1,10,0])
        self.assertFalse(b.r3_better(score([0,2,0,0]),old))
        self.assertTrue(b.r3_better(score([0,.9,11,0]),old))
        self.assertTrue(b.r3_better(score([0,1,9,0]),old))
        self.assertFalse(b.r3_better(score([0,1,10,0]),old))
        # Improving max/sum doesn't justify worsening another row in tier.
        groups=np.array([0,1,1,2])
        self.assertFalse(b.r3_better(((0,0,1.5,2.5,0,0,0,0),np.array([0,1.5,1,0]),groups),
                                    ((0,0,2,2,10,10,0,0),np.array([0,2,0,10]),groups)))

    def test_fixed_live_com_braking_and_phase(self):
        def row(x, t, foot=0., load=.65):
            return dict(qpos=np.zeros(36),qvel=np.zeros(35),foot=np.array([[foot,0.,0.],[0.,0.,0.]]),
                com=np.array([x,0.,.4]),loads=np.array([load,0.,0.,1-load,0.]),
                time=t,ground_gap=0.,forbidden_gap=.01,gap=np.zeros(2))
        origin=row(.15,0.);current=row(.16,.02)
        outward=row(.1602,.022,load=.9);inward=row(.1598,.022,load=.65)
        limits=np.tile([-1.,1.],(29,1)).T
        a=b.r3_preview_key(origin,current,0,0,[outward],limits)
        c=b.r3_preview_key(origin,current,0,0,[inward],limits)
        self.assertTrue(b.r3_better(c,a))
        self.assertFalse(b.r3_better(a,c))
        self.assertTrue(np.all(a[2][-2:]==-1))
        current=row(.14,.02,load=.75);end=row(.1399,.022,load=.75)
        self.assertTrue(np.all(b.r3_features(origin,current,0,1,[end],limits)[3][-2:]==3))
        # Fixed and live frames differ when the stance foot slides.
        _,_,_,g=b.r3_features(origin,current,0,1,[row(.1399,.022,foot=-.004)],limits)
        self.assertEqual(sum(g==1),6)

    def test_missing_r2_archive_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'R3_R2_OUTER'):
                b.r3_read_r2(Path(tmp),None)

    def test_r3_plan_preserves_frozen_source_and_budget(self):
        from unittest.mock import patch
        boot={'cpu_only':True}
        prior={'bootstrap':boot,'source_pins':{'research/active_recovery/stage_b_contact.py':'old','fixed':'pin'}}
        base={'source_pins':{'research/active_recovery/stage_b_contact.py':'new','fixed':'pin'},
              'knots':[],'max_fk_calls_per_knot':1,'max_nfev':1}
        with patch.object(b,'make_plan',return_value=base):
            spec=b.r2_plan(None,boot,'0'*64,(prior,None,None),r3_receipt={'outer':'pin'})
        self.assertEqual(spec['schema'],b.R3_SCHEMA)
        self.assertEqual(spec['prior_r2'],{'outer':'pin'})
        self.assertEqual(spec['max_linear_substeps'],432000)
        self.assertEqual(spec['max_preview'],2160)
        self.assertEqual(spec['source_pins']['fixed'],'pin')

    def test_r3_budget(self):
        self.assertEqual(b.R3_MAX_LINEAR,43200)
        self.assertEqual(b.R3_MAX_LINEAR_SUBSTEPS,432000)
        self.assertEqual(b.R3_MAX_PREVIEW,2160)



class ContactR4Test(unittest.TestCase):
    def test_retained_r3_exact_archive(self):
        path=os.environ.get('B3_CONTACT_R4_DIR')
        if not path:self.skipTest('Owner corrected R3 archive required')
        receipt,trace=b.r4_read_r3(path)
        self.assertEqual(receipt['outer']['sha256'],b.R4_OUTER_SHA)
        self.assertEqual([len(trace[i]['qpos'])-1 for i in b.DISCOVERY],[7,12,15,14])
        z=trace[4];z['pelvis_up']=1-2*(z['qpos'][:,4]**2+z['qpos'][:,5]**2)
        z['point_slip_mps']=np.zeros((len(z['qpos']),2))
        phase,gate=b.r4_phase(z,1,{'guide':z['qpos'][-1]})
        self.assertEqual(phase,2)
        self.assertEqual(gate['release_control'],12)
        self.assertIsNone(gate['bilateral_control'])

    def test_slip_distinguishes_loaded_contact_and_keeps_other_gates(self):
        cfg={'center_cap':b.R4_CENTER_CAP}
        row=dict(clean=True,loads=np.array([.7,0,0,.3,0]),foot=np.zeros((2,3)),
                 foot_contact_count=np.array([1,0]),point_slip_mps=np.zeros(2))
        origin={'foot':row['foot'].copy()}
        row['foot'][0,0]=.005003284
        self.assertFalse(b.r2_safe(row,origin,0))
        self.assertTrue(b.r4_safe(row,origin,0,cfg))
        self.assertFalse(b.r4_safe(row,origin,0,{'center_cap':.005}))
        row['point_slip_mps'][0]=.06
        self.assertFalse(b.r4_safe(row,origin,0,cfg))
        row['point_slip_mps'][0]=0;row['foot_contact_count'][0]=0
        self.assertFalse(b.r4_safe(row,origin,0,cfg))
        row['foot_contact_count'][0]=1;row['clean']=False
        self.assertFalse(b.r4_safe(row,origin,0,cfg))
        row['clean']=True;row['loads'][:]=0
        self.assertFalse(b.r4_safe(row,origin,0,cfg))
        row['loads'][:]=[.7,0,0,.3,0];row['foot'][0,0]=.010001
        self.assertFalse(b.r4_safe(row,origin,0,cfg))

    def test_ordered_bilateral_and_crouch_requires_continuous_contact(self):
        z=ContactGateTest().fixture()
        z['pelvis_up']=np.ones(len(z['qpos']));z['point_slip_mps']=np.zeros((len(z['qpos']),2))
        cfg={'guide':z['qpos'][-1]}
        phase,g=b.r4_phase(z,0,cfg)
        self.assertEqual(phase,4)
        self.assertGreater(g['near_crouch_control'],g['bilateral_control'])
        z['sub_control']=np.repeat(np.arange(1,len(z['qpos'])),10)
        z['sub_loads']=np.repeat(z['loads'][1:],10,axis=0)
        z['sub_gap']=np.repeat(z['gap'][1:],10,axis=0)
        z['sub_clean']=np.ones(len(z['sub_control']),bool)
        z['sub_loads'][::10,1]=0.
        phase,g=b.r4_phase(z,0,cfg)
        self.assertEqual(phase,2)
        self.assertIsNone(g['bilateral_control'])

    def test_phase_features_constant_abi_and_release_changes_priority(self):
        def row(x,t):
            return dict(qpos=np.zeros(36),qvel=np.zeros(35),foot=np.array([[0.,0.,0.],[.2,.1,.02]]),
                foot_gap=np.array([0.,.02]),foot_rot=np.stack([np.eye(3)]*2),point_slip_mps=np.zeros(2),
                pelvis_up=1.,com=np.array([x,0.,.4]),loads=np.array([.8,0.,0.,.1,0.]),
                time=t,ground_gap=0.,forbidden_gap=.01,gap=np.array([.02,.01]))
        origin,current,end=row(-.15,0),row(-.14,.02),row(-.1399,.022)
        cfg=dict(brake_seconds=.08,center_cap=.01,guide=np.zeros(36),landing_xy=np.array([.2,.1]))
        limits=np.tile([-1.,1.],(29,1)).T
        a=b.r3_features(origin,current,0,1,[end],limits,cfg)
        c=b.r3_features(origin,current,0,2,[end],limits,cfg)
        self.assertEqual(a[0].shape,c[0].shape)
        self.assertTrue(np.all(c[3][np.flatnonzero(a[3]==1)[:6]]==-1))
        for phase in range(5):
            vals,goals,scales,groups=b.r3_features(origin,current,0,phase,[end],limits,cfg)
            self.assertTrue(np.isfinite(vals).all())
            self.assertTrue(np.all(scales>0))
            self.assertGreater(sum(groups==0),0)

class ContactR42Test(unittest.TestCase):
    def test_natural_seed_bounds_symmetric_and_original_unchanged(self):
        lo=np.full(29,-2.5);hi=np.full(29,2.5)
        a,c=b.tr.b3_natural_bridge_bounds(np,lo,hi,0)
        d,e=b.tr.b3_natural_bridge_bounds(np,lo,hi,1)
        self.assertEqual(a[9],1.2);self.assertEqual(c[9],2.05)
        self.assertEqual(d[3],1.2);self.assertEqual(e[3],2.05)
        np.testing.assert_array_equal(a[[1,2,7,8]],-.4)
        np.testing.assert_array_equal(c[[1,2,7,8]],.4)
        np.testing.assert_array_equal(lo,-2.5)

    def test_natural_admission_rejects_high_rear_foot_and_split(self):
        q=np.zeros(36);q[2]=.43;q[7+9]=1.57
        row=dict(qpos=q,qvel=np.zeros(35),loads=np.array([.65,0.,0.,.35,0.]),
                 clean=True,pelvis_up=1.,foot_rot=np.stack([np.eye(3)]*2),foot_gap=np.array([0.,.035]))
        g=dict(step_m=.55,width_m=.22,rear_shin_vertical=.1)
        self.assertTrue(all(b.r42_natural_admission(row,g,0).values()))
        row['foot_gap'][1]=.388
        self.assertFalse(b.r42_natural_admission(row,g,0)['rear_shin'])
        row['foot_gap'][1]=.035;q[7+7]=-1.33
        self.assertFalse(b.r42_natural_admission(row,g,0)['no_split'])
        self.assertFalse(b.r42_natural_admission(row,dict(g,step_m=.78),0)['no_split'])
        row['loads'][0]=0.
        self.assertFalse(b.r42_natural_admission(row,g,0)['physical'])

class ContactR5Test(unittest.TestCase):
    def row(self,plant,t,*,foot_gap=.20,stance=.70,peer=0.,shin=0.,stance_gap=.010,com=.12):
        f=1-plant;loads=np.zeros(5);loads[plant]=stance;loads[f]=peer;loads[2+plant]=shin
        foot=np.zeros((2,3));foot[f]=[.2,0.,foot_gap]
        gaps=np.full(2,.010);gaps[plant]=stance_gap
        fg=np.zeros(2);fg[f]=foot_gap
        counts=np.zeros(2,dtype=int);counts[plant]=4;counts[f]=4 if peer>.01 else 0
        return dict(qpos=np.zeros(36),qvel=np.zeros(35),foot=foot,foot_gap=fg,
            foot_rot=np.stack([np.eye(3)]*2),point_slip_mps=np.zeros(2),foot_contact_count=counts,
            pelvis_up=1.,com=np.array([com,0.,.4]),loads=loads,time=t,ground_gap=0.,
            forbidden_gap=.01,gap=gaps)

    def test_r5_brake_early_and_mirror(self):
        for p in (0,1):
            c=self.row(p,.02,foot_gap=.2);fast=self.row(p,.022,foot_gap=.198)
            slow=self.row(p,.022,foot_gap=.1995)
            a=b.r5_support_metrics(c,[fast],p,2);z=b.r5_support_metrics(c,[slow],p,2)
            self.assertAlmostEqual(a['descent_peak_mps'],1.)
            self.assertAlmostEqual(a['descent_cap_mps'],.54,places=1)
            self.assertLess(z['descent_peak_mps'],z['descent_cap_mps'])
            c=self.row(p,.02,foot_gap=.01);z=b.r5_support_metrics(c,[slow],p,1)
            self.assertAlmostEqual(z['descent_cap_mps'],.06)

    def test_r5_stance_not_replaced_by_shin_or_predicted_peer(self):
        c=self.row(0,.02);r=self.row(0,.022,stance=.30,peer=.40,shin=.40)
        m=b.r5_support_metrics(c,[r],0,2)
        self.assertEqual(m['stance_target_bw'],.55)
        self.assertAlmostEqual(m['feet_min_bw'],.70)
        self.assertAlmostEqual(m['shin_peak_bw'],.40)
        c=self.row(0,.02,peer=.35);m=b.r5_support_metrics(c,[r],0,2)
        self.assertAlmostEqual(m['stance_target_bw'],.30)
        c['foot_contact_count'][1]=0
        self.assertEqual(b.r5_support_metrics(c,[r],0,2)['stance_target_bw'],.55)

    def test_r5_features_priorities_and_no_legacy_changes(self):
        p=0;origin=self.row(p,0.,com=.15);current=self.row(p,.02,com=.12)
        good=self.row(p,.022,foot_gap=.1995,stance=.75,com=.1199)
        bad=self.row(p,.022,foot_gap=.198,stance=.40,shin=.40,stance_gap=-.001,com=.1199)
        cfg=dict(brake_seconds=.04,center_cap=.005,guide=np.zeros(36),landing_xy=np.array([.2,0.]))
        limits=np.tile([-1.,1.],(29,1)).T
        a=b.r3_features(origin,current,p,2,[good],limits,cfg)
        c=b.r3_features(origin,current,p,2,[good],limits,dict(cfg,r5=False))
        for x,y in zip(a,c):np.testing.assert_array_equal(x,y)
        cfg['r5']=True
        v,g,s,k=b.r3_features(origin,current,p,2,[bad],limits,cfg)
        self.assertEqual(len(v),len(a[0])+5)
        np.testing.assert_array_equal(k[-5:],np.zeros(5))
        x=b.r3_preview_key(origin,current,p,2,[good],limits,cfg)
        y=b.r3_preview_key(origin,current,p,2,[bad],limits,cfg)
        self.assertTrue(b.r3_better(x,y))
        self.assertFalse(b.r3_better(y,x))
        for phase in range(5):
            val,goal,scale,groups=b.r3_features(origin,current,p,phase,[good],limits,cfg)
            self.assertEqual(val.shape,v.shape)
            self.assertTrue(np.isfinite(val).all())
            self.assertTrue(np.all(scale>0))

    def test_r5_preserves_exact_archive_and_scope(self):
        storage=os.environ.get('B3_CONTACT_R4_DIR')
        if not storage:self.skipTest('Owner R4-R2 archive required')
        receipt,trace=b.r5_read_r42(storage)
        self.assertEqual(receipt['outer']['sha256'],b.R5_OUTER_SHA)
        self.assertEqual(set(trace),{0,4,8,12})
        self.assertEqual(b.R5_PREFIX,{0:1,4:12,8:7,12:8})
        self.assertTrue(all(b.R5_PREFIX[i]<len(trace[i]['qpos'])-1 for i in trace))
        self.assertEqual(b.R5_MAX_MAIN,540)
        for lane in trace:self.assertTrue(trace[lane]['sub_clean'].all())

    def test_r5_entrypoint_with_actual_fork_metadata(self):
        # Native simulation is mocked at its boundary, but the owner
        # archives, plan construction, retained extraction and lane dispatch
        # are real. The old index-everything expression fails this test.
        from unittest.mock import patch
        from contextlib import ExitStack,redirect_stdout
        import io,json
        storage=os.environ.get('B3_CONTACT_R4_DIR')
        if not storage:self.skipTest('Owner R4-R2 and R3 archives required')
        prior3,traces3=b.r4_read_r3(storage)
        prior42,traces42=b.r5_read_r42(storage)
        z={}
        for key in ('qpos','qvel','ctrl'):
            a=np.zeros((16,)+traces42[4][key][0].shape)
            for i in b.DISCOVERY:a[i]=traces42[i][key][0]
            z['initial_'+key]=a
        z['initial_plant']=np.zeros(16,int);z['initial_plant'][[4,12]]=1
        guide=np.zeros((16,36));spec=dict(parent=prior42['parent'],source_pins=prior42['source_pins'])
        ctx=(None,prior42['model'],None,z,guide)
        cm=SimpleNamespace(ground=np.array([0]),data=lambda q:None,
            fk=lambda d,q:dict(foot=np.array([[0.,0.,0.],[.2,0.,.02]]),rot=np.stack([np.eye(3)]*2)))
        mj=SimpleNamespace(mj_id2name=lambda *a:'dummy',
            mjtObj=SimpleNamespace(mjOBJ_GEOM=0,mjOBJ_JOINT=1))
        calls=[]
        def run(model,state,p,*,reference_initial,r3,retained,initial_data):
            i=next(i for i in b.DISCOVERY if retained is traces42[i])
            self.assertEqual(set(reference_initial),set(b.R2_START_FIELDS))
            for k in b.R2_START_FIELDS:np.testing.assert_array_equal(reference_initial[k],retained[k][0])
            self.assertTrue(r3);self.assertIsNone(initial_data);self.assertEqual(p,int(z['initial_plant'][i]))
            self.assertEqual(retained['fork_control'].ndim,0)
            self.assertEqual(retained['fork_state_signature'].ndim,0)
            for key,v in zip(('qpos','qvel','ctrl'),state):np.testing.assert_array_equal(v,reference_initial[key])
            pref=b.R5_PREFIX[i];self.assertEqual(model.r4['prefix'],pref);self.assertEqual(model.r4['horizon'],135)
            calls.append(i)
            # Dispatch test only, no physical witness and no real native controls.
            counts=dict(main_controls=0,main_substeps=0,preview_controls=0,preview_substeps=0,
                        linear_forward=0,linear_controls=0,linear_substeps=0)
            return {'qpos':retained['qpos'][:1]},[],[],dict(status='HOLD_MOCK_DISPATCH',phase=0,gate={'passed':False},
                decisions=[dict(retained_prefix_exact=True) for _ in range(pref)],counts=counts)
        with tempfile.TemporaryDirectory() as td,ExitStack() as stack:
            st=Path(td)
            def git(*args):
                if args[0]=='branch':return b.rt.BRANCH
                if args[0]=='status':return ''
                return 'mock-head'
            for obj,k,value in (
                (b.rt,'ROOT',Path.cwd()),(b.rt,'STORAGE',st),(b.rt,'git',git),
                (b,'bootstrap',lambda:prior42['bootstrap']),(b,'context',lambda _:ctx),
                (b,'r4_read_r3',lambda _:(prior3,traces3)),(b,'r5_read_r42',lambda _:(prior42,traces42)),
                (b,'make_plan',lambda *a:dict(spec)),(b,'load_model',lambda *a:(mj,SimpleNamespace(njnt=30))),
                (b,'ContactModel',lambda *a:cm),(b,'r2_run',run),
                (b.shutil,'disk_usage',lambda _:SimpleNamespace(free=3*1024**3)),
            ):stack.enter_context(patch.object(obj,k,value))
            cm.mj=mj;cm.m=SimpleNamespace(njnt=30)
            natural=stack.enter_context(patch.object(b,'r42_natural_starts',side_effect=AssertionError('R5 must not generate seeds')))
            out=io.StringIO()
            with redirect_stdout(out):b.r4_main(['--plan-r5'])
            digest=next(x.split('=',1)[1] for x in out.getvalue().splitlines() if x.startswith('B3_CONTACT_R5_PLAN_SHA256='))
            plan=json.loads(next(x.split('=',1)[1] for x in out.getvalue().splitlines() if x.startswith('B3_CONTACT_R5_PLAN=')))
            self.assertEqual(plan['reference_initial_fields'],list(b.R2_START_FIELDS))
            with redirect_stdout(out):b.r4_main(['--check-r5',digest])
            self.assertEqual(calls,[4,8,12,0]);natural.assert_not_called()
            result=json.loads((st/('b3_contact_cpu_r5_'+digest)/'contact_report.json').read_text())
            self.assertEqual(result['natural_settle_controls'],0)
            self.assertFalse(result['training_authorized'])
            self.assertEqual([x['lane'] for x in result['rows']],calls)
            # PLAN must now refuse an absent/misaligned trajectory sample
            # before any native call, rather than crash in CHECK.
            remove=traces42[4].pop('foot_gap')
            try:
                with self.assertRaisesRegex(RuntimeError,'R4_REFERENCE_FIELD_foot_gap'):
                    with redirect_stdout(io.StringIO()):b.r4_main(['--plan-r5'])
            finally:traces42[4]['foot_gap']=remove

    def test_r43_actual_matched_actions(self):
        storage=os.environ.get('B3_CONTACT_R4_DIR')
        if not storage:self.skipTest('Owner R4-R2 archive required')
        prior,trace,arms=b.r5_read_r42(storage,touchdown=True)
        self.assertEqual(tuple(arms),b.R43_ARMS)
        old=trace[12];self.assertEqual(int(old['fork_control']),12)
        self.assertEqual(b.R43_PREFIX,13)
        self.assertEqual(b.R43_HORIZON-b.R43_PREFIX,40)
        self.assertEqual(b.R43_MAX_MAIN,159)
        values=[]
        for a in (0,2,1):
            data=arms[a]['preview']
            self.assertTrue(data['clean'].all())
            self.assertEqual(data['ctrl'].shape,(10,29))
            g=np.r_[old['foot_gap'][13,0],data['foot_gap'][:,0]]
            values.append(float(np.max(-np.diff(g)/.002)))
            self.assertGreaterEqual(float(data['loads'][:,1].min()),.70)
            self.assertGreater(float(data['foot_gap'][-1,0]),0.)
        np.testing.assert_allclose(values,[.5236612283,.7591758504,1.0802475495],rtol=0,atol=1e-9)
        self.assertGreater(old['foot_gap'][13,0],.020)
        self.assertLess(old['foot_gap'][14,0],.020)
        self.assertEqual(float(old['sub_loads'][:,0].max()),0.)
        # Real archives and plan ABI; model construction and native dispatch
        # are deliberately mocked. This verifies no scalar-fork slicing,
        # no R5 objectives, no natural start and the baseline-first ordering.
        from unittest.mock import patch
        from contextlib import ExitStack,redirect_stdout
        import io,json
        prior3,trace3=b.r4_read_r3(storage)
        z={}
        for k in ('qpos','qvel','ctrl'):
            ar=np.zeros((16,)+old[k][0].shape)
            for i in b.DISCOVERY:ar[i]=trace[i][k][0]
            z['initial_'+k]=ar
        z['initial_plant']=np.zeros(16,int);z['initial_plant'][[4,12]]=1
        ctx=(None,prior['model'],None,z,np.zeros((16,36)))
        spec=dict(parent=prior['parent'],source_pins=prior['source_pins'])
        mj=SimpleNamespace(mj_id2name=lambda *a:'dummy',mjtObj=SimpleNamespace(mjOBJ_GEOM=0,mjOBJ_JOINT=1))
        cm=SimpleNamespace(ground=np.array([0]),data=lambda q:None,
            fk=lambda d,q:dict(foot=np.array([[0.,0.,0.],[.2,0.,.02]]),rot=np.stack([np.eye(3)]*2)))
        def run(model,state,p,**kw):
            self.assertEqual(model.r4['prefix'],13);self.assertEqual(model.r4['horizon'],53)
            self.assertFalse(model.r4['r5']);self.assertIs(model.r4['r43_trial'],arms[1])
            self.assertIs(kw['retained'],old);self.assertEqual(p,1)
            self.assertEqual(set(kw['reference_initial']),set(b.R2_START_FIELDS))
            raise RuntimeError('TEST_NATIVE_BOUNDARY')
        with tempfile.TemporaryDirectory() as td,ExitStack() as stack:
            st=Path(td)
            def git(*args):return b.rt.BRANCH if args[0]=='branch' else '' if args[0]=='status' else 'mock-head'
            for obj,k,v in ((b.rt,'ROOT',Path.cwd()),(b.rt,'STORAGE',st),(b.rt,'git',git),
                (b,'bootstrap',lambda:prior['bootstrap']),(b,'context',lambda _:ctx),
                (b,'r4_read_r3',lambda _:(prior3,trace3)),
                (b,'r5_read_r42',lambda _,*,touchdown:(prior,trace,arms)),
                (b,'make_plan',lambda *a:dict(spec)),(b,'load_model',lambda *a:(mj,SimpleNamespace(njnt=30))),
                (b,'ContactModel',lambda *a:cm),(b,'r2_run',run),
                (b.shutil,'disk_usage',lambda _:SimpleNamespace(free=3*1024**3))):
                stack.enter_context(patch.object(obj,k,v))
            natural=stack.enter_context(patch.object(b,'r42_natural_starts',side_effect=AssertionError('R43 seed generation prohibited')))
            out=io.StringIO()
            with redirect_stdout(out):b.r4_main(['--plan-r4-r3'])
            lines=out.getvalue().splitlines()
            plan=json.loads(next(x.split('=',1)[1] for x in lines if x.startswith('B3_CONTACT_R4_R3_PLAN=')))
            digest=next(x.split('=',1)[1] for x in lines if x.startswith('B3_CONTACT_R4_R3_PLAN_SHA256='))
            self.assertEqual(plan['discovery'],[12]);self.assertEqual(plan['arms'],[1,0,2])
            self.assertEqual(plan['max_main'],159)
            with self.assertRaisesRegex(RuntimeError,'TEST_NATIVE_BOUNDARY'):
                b.r4_main(['--check-r4-r3',digest])
            natural.assert_not_called()

    def test_r5_missing_receipt_stop(self):
        with tempfile.TemporaryDirectory() as p:
            with self.assertRaisesRegex(RuntimeError,'R5_R42_OUTER'):
                b.r5_read_r42(p)

class HumanUPStaticMappingTest(unittest.TestCase):
    def fixture(self):
        names=[f'joint{i}' for i in range(23)]
        xml='<robot name="test">'+''.join(
            f'<joint name="{n}" type="revolute"><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10"/></joint>'
            for n in names)+''.join(f'<joint name="{n}" type="fixed"/>' for n in sorted(b.HUMANUP_WRISTS))+'</robot>'
        target=[dict(name=n,axis=[0,1,0],range_rad=[-.8,.9]) for n in reversed(names+sorted(b.HUMANUP_WRISTS))]
        return xml,target

    def test_name_order_not_trajectory_order(self):
        xml,t=self.fixture();r=b.humanup_joint_review(xml,t)
        self.assertTrue(r['static_name_axis_compatible'])
        self.assertEqual(r['extra'],sorted(b.HUMANUP_WRISTS))
        self.assertFalse(r['trajectory_column_order_verified'])
        self.assertFalse(r['global_joint_frames_verified'])
        self.assertEqual(r['rows'][-1]['name'],'joint0')
        self.assertFalse(r['rows'][-1]['range_identical'])

    def test_reversed_axis_and_missing_name_hold(self):
        xml,t=self.fixture();t[-1]['axis']=[0,-1,0];t[-2]['name']='wrong'
        r=b.humanup_joint_review(xml,t)
        self.assertFalse(r['static_name_axis_compatible'])
        self.assertEqual(r['axes_or_disjoint_range_review'],['joint0'])
        self.assertEqual(r['missing'],['joint1'])

    def test_duplicate_target_stops(self):
        xml,t=self.fixture();t[-1]['name']=t[-2]['name']
        with self.assertRaisesRegex(RuntimeError,'HUMANUP_TARGET_ABI'):
            b.humanup_joint_review(xml,t)

class HumanUPReferenceTest(unittest.TestCase):
    def fixture(self):
        t=b.tr
        names=list(reversed(t.HUMANUP_JOINTS+t.HUMANUP_WRISTS))
        payload=dict(schema='IARL_HUMANUP_REFERENCE_V1',joint_names=list(t.HUMANUP_JOINTS),
                     getup=dict(q=np.repeat(np.linspace(0,1.01,58)[:,None],23,axis=1),
                                head=np.linspace(.05,1.28,58)[:,None]),
                     rollover=dict(q=np.zeros((61,23)),head=np.zeros((61,1)),
                                   gravity=np.repeat([[0,0,-1.]],61,axis=0)))
        return payload,names,np.full(29,-1.),np.ones(29)

    def test_mapping_interpolation_and_raw_limit(self):
        p,n,lo,hi=self.fixture()
        tab=b.tr.humanup_reference_table(p,'getup',n,lo,hi)
        self.assertEqual(tab['q'].shape,(401,23))
        self.assertEqual(tab['target'].shape,(401,29))
        self.assertEqual([n[i] for i in tab['ids']],list(b.tr.HUMANUP_JOINTS))
        np.testing.assert_allclose(tab['q'][-1],1.01)
        np.testing.assert_array_equal(tab['target'][-1,tab['ids']],1.)
        np.testing.assert_array_equal(tab['target'][:,tab['wrists']],0.)
        self.assertAlmostEqual(tab['max_raw_excess_rad'],.01,places=6)
        self.assertEqual(b.tr.humanup_reference_table(p,'rollover',n,lo,hi)['gravity'].shape,(201,3))

    def test_phase_reward_and_wrist_exclusion(self):
        p,n,lo,hi=self.fixture()
        tab=b.tr.humanup_reference_table(p,'getup',n,lo,hi)
        q=np.zeros(29);q[tab['wrists']]=.9
        score,term,error=b.tr.humanup_tracking_term(np,q,tab['q'],tab['ids'],np.int32(0))
        self.assertEqual((score,term,error),(1.,8.,0.))
        q[tab['ids']]=tab['q'][-1]
        a=b.tr.humanup_tracking_term(np,q,tab['q'],tab['ids'],np.int32(400))
        self.assertEqual(a,b.tr.humanup_tracking_term(np,q,tab['q'],tab['ids'],np.int32(640)))
        self.assertLess(b.tr.humanup_tracking_term(np,q,tab['q'],tab['ids'],np.int32(32))[0],1.)

    def test_source_weight_and_terminal(self):
        p,n,lo,hi=self.fixture()
        tab=b.tr.humanup_reference_table(p,'getup',n,lo,hi)
        z=np.zeros(29)
        args=dict(q=z,qd=z,tau=z,limits=np.stack([lo,hi],axis=1),torque_limits=np.ones(29),
            action=z,previous_action=z,base_linear=np.zeros(3),base_angular=np.zeros(3),
            foot_xy=np.array([[0.,0.],[.3,0.]]),foot_up_xy=np.zeros((2,2)),
            table=tab['q'],ids=tab['ids'],tick=np.int32(0))
        r,terms=b.tr.humanup_getup_reward(np,**args,terminal=np.bool_(False))
        self.assertAlmostEqual(r,.20)
        self.assertAlmostEqual(terms['humanup_tracking'],.16)
        self.assertAlmostEqual(b.tr.humanup_getup_reward(np,**args,terminal=np.bool_(True))[0],-.8)
        args['action']=np.ones(29)
        self.assertLess(b.tr.humanup_getup_reward(np,**args,terminal=np.bool_(False))[0],r)

    def test_humanup_training_projection(self):
        # Actual admitted generated source is also compiled in receipt review.
        src="def f():\n    (_, metrics), params, optimizer_state = gradient_update_fn(\n    )\n    return (new_training_state, state, new_key), metrics\n"
        result=b.rt.humanup_training_projection(src)
        compile(result,'<test humanup projection>','exec')
        for name in ('humanup_phase_complete_rows','humanup_timeout_rows',
                     'HUMANUP_NONFINITE_PPO_STATE_OR_LOSS','HUMANUP_FIRST_GRADIENT_REJECTED_ZERO_ADAM'):
            self.assertIn(name,result)
        self.assertEqual(result.count('return (new_training_state, state, new_key), metrics'),1)
        with self.assertRaises(Exception):
            b.rt.humanup_training_projection('pass')

    def test_teacher_action_authority(self):
        t=b.tr
        d=np.array([.2,.8]);lims=np.array([[-1.,2.],[0.,2.7]])
        for a,expected in ((-1.,lims[:,0]),(0.,d),(1.,lims[:,1])):
            np.testing.assert_allclose(t.progressive_target(np,d,np.full(2,a),lims,lims,0.,0.,True,full_range=True),expected)
        # Existing recovery expansion remains capped at 1.25 rad.
        np.testing.assert_allclose(t.progressive_target(np,d,np.ones(2),lims,lims,0.,0.,True),[1.45,2.05])

    def test_checkpoint_namespace_reproduces_parent_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            plan=dict(task=dict(steps_per_rollout=262144),checkpoint_rollouts=[5,10,15,20])
            name='policy_003932160.msgpack'
            parent=slot/name;parent.write_bytes(b'parent')
            with self.assertRaisesRegex(RuntimeError,'HUMANUP_CHECKPOINT_NAMESPACE_'+name):
                b.rt.humanup_checkpoint_namespace(slot,parent,plan)
            isolated=slot/'parent';isolated.mkdir()
            parent.rename(isolated/name)
            b.rt.humanup_checkpoint_namespace(slot,isolated/name,plan)
            (slot/name).write_bytes(b'future')
            with self.assertRaisesRegex(RuntimeError,'HUMANUP_CHECKPOINT_NAMESPACE_'+name):
                b.rt.humanup_checkpoint_namespace(slot,isolated/name,plan)
            self.assertEqual((isolated/name).read_bytes(),b'parent')

    def test_checkpoint_namespace_resume_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp).resolve()
            parent=slot/'parent';parent.mkdir()
            parent=parent/'policy_003932160.msgpack';parent.write_bytes(b'parent')
            plan=dict(task=dict(steps_per_rollout=262144),checkpoint_rollouts=[5,10,15,20,25,30],
                      humanup_resume=dict(checkpoint=dict(steps=2621440)))
            for name in ('policy_001310720.msgpack','fullstate_002621440.msgpack',
                         'training_progress_002621440.json','humanup_learning_curve.json'):
                (slot/name).write_bytes(b'retained')
            b.rt.humanup_checkpoint_namespace(slot,parent,plan)
            (slot/'checkpoint_007864320.json').write_bytes(b'future')
            with self.assertRaisesRegex(RuntimeError,'HUMANUP_CHECKPOINT_NAMESPACE_checkpoint_007864320'):
                b.rt.humanup_checkpoint_namespace(slot,parent,plan)

    def test_schema_failure(self):
        p,n,lo,hi=self.fixture()
        p['rollover']['gravity'][0]=0
        with self.assertRaisesRegex(ValueError,'HUMANUP_REFERENCE_GRAVITY'):
            b.tr.humanup_reference_table(p,'rollover',n,lo,hi)
        with self.assertRaisesRegex(ValueError,'HUMANUP_REFERENCE_TARGET_NAMES'):
            b.tr.humanup_reference_table(p,'getup',n[:-1],lo,hi)

class HumanUPR2Test(unittest.TestCase):
    def test_r2_episode_wrapper_contract(self):
        env=object()
        class Vmap:
            def __init__(self,wrapped):self.env=wrapped
        class Episode:
            def __init__(self,wrapped,*,episode_length,action_repeat):
                self.env=wrapped;self.horizon=episode_length;self.repeat=action_repeat
        task=b.humanup_r2_episode_task(env,Episode,Vmap)
        self.assertIsInstance(task,Episode)
        self.assertIsInstance(task.env,Vmap)
        self.assertIs(task.env.env,env)
        self.assertEqual(task.horizon,501)
        self.assertEqual(task.repeat,1)

    def test_r2_clock_reset_active_and_native_terminal(self):
        b.humanup_r2_verify_clock(0,0,0,0)
        b.humanup_r2_verify_clock(np.int32(1),np.float32(0),np.int32(1),1,
                                 done=np.float32(0),native_done=np.float32(0))
        b.humanup_r2_verify_clock(27,0,27,27,done=1,native_done=1)
        # Horizon 500 stays a live science observation, never wrapper time-limit.
        b.humanup_r2_verify_clock(500,0,500,500,done=0,native_done=0)
        b.humanup_r2_verify_clock(500,0,500,500,done=1,native_done=1)

    def test_r2_clock_reject_reset_timeout_and_terminal_mismatch(self):
        for args in ((0,0,1,1),(1,1,1,1),(2,0,1,2),(501,0,501,501),
                     (np.array([1]),0,1,1),(np.nan,0,1,1)):
            with self.subTest(args=args),self.assertRaisesRegex(RuntimeError,'R2_WRAPPED_CLOCK'):
                b.humanup_r2_verify_clock(*args)
        for a,c in ((1,0),(0,1),(1,None),(np.nan,0)):
            with self.subTest(done=a,native=c),self.assertRaisesRegex(RuntimeError,'R2_TERMINAL_PARITY'):
                b.humanup_r2_verify_clock(4,0,4,4,done=a,native_done=c)

    def test_pd_exact_named_groups_and_unchanged_wrists(self):
        names=list(b.tr.HUMANUP_JOINTS+b.tr.HUMANUP_WRISTS)[::-1]
        m=SimpleNamespace(actuator_gainprm=np.ones((29,10))*75.,
                          actuator_biasprm=np.ones((29,10))*-2.,
                          actuator_forcerange=np.ones((29,2))*80.)
        initial=m.actuator_forcerange.copy()
        b.humanup_r2_apply_source_pd(m,names,vars(m))
        for n,kp,kd in [('left_hip_pitch_joint',200,5),('right_hip_roll_joint',150,5),
                        ('left_ankle_roll_joint',20,4),('waist_roll_joint',200,5),
                        ('right_elbow_joint',40,10)]:
            i=names.index(n);self.assertEqual(m.actuator_gainprm[i,0],kp)
            np.testing.assert_array_equal(m.actuator_biasprm[i,1:3],[-kp,-kd])
        for n in b.tr.HUMANUP_WRISTS:
            self.assertEqual(m.actuator_gainprm[names.index(n),0],75.)
        np.testing.assert_array_equal(m.actuator_forcerange,initial)
        with self.assertRaises(RuntimeError):b.humanup_r2_gain_pairs(names[:-1])

    def test_decision_conditional_and_no_training(self):
        p0=[dict(valid=True)]*12
        good=[dict(strict_pass=True,stable_final=True,valid=True)]*4
        bad=[dict(strict_pass=False,stable_final=False,valid=True)]*4
        stand=[dict(strict_pass=False,stable_final=True,valid=True)]*4
        for a,c,label in [(good,None,'REVIEW_SOURCE_FIDELITY_CP3_PD'),
                          (bad,good,'REVIEW_ISOLATED_SOURCE_PD_AND_SOURCE_FIDELITY'),
                          (bad,stand,'HOLD_MIXED_OR_GUARD_FAILURE_REVIEW_CONTACT_SEVERITY'),
                          (bad,bad,'REVIEW_HUMANUP_STAGE_I_DISCOVERY_ON_G1')]:
            r=b.humanup_r2_decision(p0,a,c);self.assertEqual(r['status'],label)
            self.assertFalse(r['training_authorized']);self.assertEqual(r['optimizer_updates'],0)
        self.assertEqual(b.humanup_r2_decision([dict(valid=False)]*12,bad,bad)['status'],'HOLD_TECHNICAL_EVIDENCE')
        with self.assertRaises(RuntimeError):b.humanup_r2_decision(p0,good,good)

    def test_pair_attribution_counts_dwell_and_load(self):
        t=dict(geom=np.array([[[3,2],[2,3]],[[2,3],[4,5]],[[2,3],[-1,-1]]]),
               geom_valid=np.array([[1,1],[1,1],[1,0]],bool),
               dist=np.array([[-.001,-.002],[-.003,-.004],[.001,0.]]),
               contact_normal=np.array([[2.,3.],[4.,7.],[0.,0.]]))
        r=b.humanup_r2_contact_summary(t,[(2,3),(4,5),(6,7)])
        self.assertEqual(r[0]['longest_negative_gap_controls'],2)
        self.assertEqual(r[0]['peak_pair_normal_n'],5.)
        self.assertEqual(r[0]['min_signed_gap_m'],-.003)
        self.assertFalse(r[0]['terminal_negative_gap'])
        self.assertIsNone(r[2]['min_signed_gap_m'])

    @unittest.skipUnless(os.environ.get('HUMANUP_R2_TEST_ARCHIVE'),'owner archive not supplied')
    def test_exact_r2_archive_and_reference_tamper(self):
        archive=Path(os.environ['HUMANUP_R2_TEST_ARCHIVE'])
        ref=Path(os.environ['HUMANUP_R2_TEST_REFERENCE'])
        old,rows,payload,bank,_,_=b.humanup_r2_inputs(archive,ref)
        self.assertEqual(set(rows),set(b.HUMANUP_R2_POLICIES))
        self.assertEqual(bank['qpos'].shape,(4,36))
        self.assertNotEqual(payload['parent_CP3'],payload['HumanUP_CP6'])
        with tempfile.TemporaryDirectory() as tmp:
            tampered=Path(tmp)/'ref.json';tampered.write_bytes(ref.read_bytes()+b' ')
            with self.assertRaises(RuntimeError):b.humanup_r2_inputs(archive,tampered)



class HumanUPR3Test(unittest.TestCase):
    def test_cpu_preflight_pinned_shim_precedes_playground_and_jax(self):
        import builtins
        import sys
        from unittest import mock
        events=[]
        nv=dict(path='/pinned/nvcc_compat.py',bytes=7,sha256='a'*64)
        def apply():
            events.append('shim_apply');return dict(original_file=None,metadata_attribute_patched=True)
        modules={
            'nvcc_compat':SimpleNamespace(__file__=nv['path'],apply=apply),
            'mujoco':SimpleNamespace(__version__='3.2.7'),
            'mujoco_playground._src.locomotion.g1':SimpleNamespace(base=object()),
            'mujoco_playground._src.locomotion.g1.joystick':SimpleNamespace(
                default_config=lambda:SimpleNamespace(sim_dt=.002,restricted_joint_range=False)),
            'jax':SimpleNamespace(__version__='0.4.35',default_backend=lambda:'cpu',config=SimpleNamespace(x64_enabled=False)),
            'jaxlib':SimpleNamespace(__version__='0.4.35')}
        real_import=builtins.__import__
        def imp(name,*args,**kwargs):
            if name in modules:
                events.append(name)
                if name!='nvcc_compat':self.assertIn('shim_apply',events)
                return modules[name]
            return real_import(name,*args,**kwargs)
        with mock.patch.dict(os.environ,{'JAX_PLATFORMS':'cpu','CUDA_VISIBLE_DEVICES':''}), \
             mock.patch.dict(sys.modules),mock.patch.object(sys,'path',list(sys.path)), \
             mock.patch.object(b.rt,'receipt',return_value={k:nv[k] for k in ('bytes','sha256')}), \
             mock.patch.object(builtins,'__import__',side_effect=imp),mock.patch('builtins.print'):
            sys.modules.pop('jax',None);sys.modules.pop('jaxlib',None)
            result=b.humanup_r3_cpu_import_preflight({'nvcc':nv})
            self.assertEqual(events[:3],['nvcc_compat','shim_apply','mujoco'])
            self.assertLess(events.index('shim_apply'),events.index('mujoco_playground._src.locomotion.g1'))
            self.assertEqual(result,dict(jax='0.4.35',jaxlib='0.4.35',mujoco='3.2.7',backend='cpu',x64=False,nvcc=nv))
            # Inherited GPU setting must stop before touching the shim.
            with mock.patch.dict(os.environ,{'JAX_PLATFORMS':'cuda'}):
                n=len(events)
                with self.assertRaisesRegex(RuntimeError,'R3_CPU_PREIMPORT'):
                    b.humanup_r3_cpu_import_preflight({'nvcc':nv})
                self.assertEqual(len(events),n)
            # A wrong shim pin must block all consumer imports.
            events.clear()
            with mock.patch.object(b.rt,'receipt',return_value={'bytes':0,'sha256':'bad'}):
                with self.assertRaisesRegex(RuntimeError,'NVCC_PIN'):
                    b.humanup_r3_cpu_import_preflight({'nvcc':nv})
                self.assertEqual(events,['nvcc_compat'])

    def test_cpu_preflight_before_digest_and_consumption_in_both_modes(self):
        from unittest import mock
        import contextlib
        import io
        def git(*args):
            return {('symbolic-ref','--short','HEAD'):b.rt.BRANCH,
                    ('status','--porcelain','--untracked-files=no'):'',
                    ('rev-parse','HEAD'):'test-head'}[args]
        for check in (False,True):
            with tempfile.TemporaryDirectory() as tmp, \
                 mock.patch.object(b.rt,'STORAGE',Path(tmp)), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=({'nvcc':{}},None,None,None,{})), \
                 mock.patch.object(b,'humanup_r3_upstream',return_value={}),mock.patch.object(b,'bootstrap',return_value={}), \
                 mock.patch.object(b.rt,'git',side_effect=git),mock.patch.object(b.subprocess,'run',return_value=SimpleNamespace(returncode=0)), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_R3_LAUNCHER_SHA256':'a'*64}), \
                 mock.patch.object(b,'humanup_r3_cpu_import_preflight',side_effect=TypeError('injected import failure')) as preflight, \
                 mock.patch.object(b,'load_model') as model,contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaisesRegex(TypeError,'injected import failure'):
                    b.humanup_r3(['archive','checkout']+(['a'*64] if check else []),check=check)
                preflight.assert_called_once_with({'nvcc':{}})
                model.assert_not_called()
                self.assertNotIn('PLAN_SHA256',output.getvalue())
                self.assertEqual(list(Path(tmp).iterdir()),[])

    @unittest.skipUnless(os.environ.get('HUMANUP_R3_TEST_ARCHIVE'),'exact R2 clock result required')
    def test_r3_full_receipt_pipeline_with_numpy_native_types(self):
        """Actual retained R2 input and actual R3 writers/readback. Only the
        external MuJoCo engine/model objects are fixtures; no physics PASS."""
        import contextlib
        import io
        import json
        from unittest import mock
        archive=os.environ['HUMANUP_R3_TEST_ARCHIVE']
        prior,initial,z,old,pins=b.humanup_r3_archive(archive)
        geom_names=['floor','left_foot','right_foot','left_shin','right_shin',
                    'recovery_left_hip_yaw','recovery_right_hip_yaw']
        enums=SimpleNamespace(mjGEOM_BOX=1,mjGEOM_CAPSULE=2,mjGEOM_CYLINDER=3,
                              mjGEOM_ELLIPSOID=4,mjGEOM_SPHERE=5)
        ctrl=np.array(old['ctrl_range'])
        calls=dict(forward=0,step=0)
        def data(m):
            c=SimpleNamespace(geom1=np.int64(0),geom2=np.int64(5),dist=np.float64(-.0001),
                              efc_address=np.int64(1),dim=np.int64(3),includemargin=np.float64(0.),
                              friction=np.array([.6,.6]))
            pos=np.tile([0.,0.,m.test_geom_height],(7,1));pos[0,2]=0.
            return SimpleNamespace(qpos=np.zeros(36),qvel=np.zeros(35),ctrl=np.zeros(29),
                                   qfrc_actuator=np.zeros(35),geom_xmat=np.tile(np.eye(3).ravel(),(7,1)),
                                   geom_xpos=pos,site_xmat=np.eye(3).reshape(1,9),
                                   subtree_com=np.zeros((1,3)),ncon=1,contact=[c],warning=[])
        def forward(m,d):calls['forward']+=1
        def step(m,d):
            calls['step']+=1
            if m.test_stop:d.qvel[0]=3.
        def force(m,d,i,w):w[:]=[10.,1.,2.,0.,0.,0.]
        mj=SimpleNamespace(MjData=data,mj_forward=forward,mj_step=step,mj_contactForce=force,
                           mj_geomDistance=lambda *args:np.float64(.02),mjtGeom=enums,
                           mjtObj=SimpleNamespace(mjOBJ_JOINT=0,mjOBJ_GEOM=1),
                           mj_id2name=lambda m,kind,i:old['joints'][i-1] if kind==0 else geom_names[i])
        def model(height,stop):
            m=SimpleNamespace(ngeom=7,geom=lambda n:SimpleNamespace(id=np.int64(geom_names.index(n))),
                   site=lambda n:SimpleNamespace(id=np.int64(0)),opt=SimpleNamespace(timestep=.002,gravity=np.array([0.,0.,-9.81])),
                   geom_quat=np.tile([1.,0.,0.,0.],(7,1)),geom_pos=np.zeros((7,3)),
                   geom_type=np.full(7,enums.mjGEOM_SPHERE),geom_size=np.full((7,3),.03),
                   pair_geom1=np.array([0]*6+[1,1,2],np.int64),pair_geom2=np.array([1,2,3,4,5,6,2,4,3],np.int64),
                   jnt_range=np.vstack([[0.,0.],ctrl]),actuator_ctrlrange=ctrl.copy(),
                   jnt_actfrcrange=np.vstack([[0.,0.],old['force_range']]),jnt_actfrclimited=np.ones(30,bool),
                   actuator_trnid=np.stack([np.arange(1,30),np.zeros(29,int)],axis=1),
                   actuator_gainprm=np.zeros((29,10)),actuator_biasprm=np.zeros((29,10)),
                   body_mass=np.array([0.,35.]),test_geom_height=height,test_stop=stop)
            m.actuator_gainprm[:,0]=old['kp'];m.actuator_biasprm[:,1]=-np.array(old['kp'])
            m.actuator_biasprm[:,2]=-np.array(old['kd'])
            for key in prior['cp3_pd']['array_pins']:
                if not hasattr(m,key):setattr(m,key,np.zeros(1))
            return m
        def git(*args):
            return {('symbolic-ref','--short','HEAD'):b.rt.BRANCH,
                    ('status','--porcelain','--untracked-files=no'):'',
                    ('rev-parse','HEAD'):'test-head'}[args]
        for mode in ('complete','reset_hold','partial','bad_receipt'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as stack:
                calls.update(forward=0,step=0)
                base=model(.3,False);variant=model(-.1 if mode=='reset_hold' else .3,mode=='partial')
                treatment=dict(changes=[dict(proxy_id=5),dict(proxy_id=6)])
                if mode=='bad_receipt':treatment['unexpected_non_json']=np.int64(9)
                def load(p,pd,*,apply_nvcc,r3_hip_geometry=None):
                    self.assertFalse(apply_nvcc)
                    if r3_hip_geometry is None:return mj,base
                    return mj,variant,treatment.copy()
                for obj,key,value in ((b.rt,'STORAGE',Path(tmp)),(b.rt,'git',git),
                                      (b,'bootstrap',lambda:{}),(b,'humanup_r3_cpu_import_preflight',lambda p:{}),
                                      (b,'humanup_r3_upstream',lambda path:dict(hip_geometry=self.spec())),
                                      (b,'humanup_r3_archive',lambda path:(prior,initial,z,old,pins)),
                                      (b.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0)),
                                      (b,'load_model',load),
                                      (b.tr,'b3_static_actuator_abi',lambda mj,m:(np.ones(29),m.actuator_gainprm[:,0],m.actuator_biasprm[:,:3]))):
                    stack.enter_context(mock.patch.object(obj,key,value))
                stack.enter_context(mock.patch.dict(os.environ,{'IARL_HUMANUP_R3_LAUNCHER_SHA256':'a'*64}))
                output=stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                if mode=='bad_receipt':
                    for check in (False,True):
                        with self.assertRaisesRegex(TypeError,'int64'):
                            b.humanup_r3([archive,'fixture']+(['a'*64] if check else []),check=check)
                    self.assertNotIn('PLAN_SHA256',output.getvalue())
                    self.assertEqual(list(Path(tmp).iterdir()),[])
                    self.assertEqual(calls,dict(forward=0,step=0))
                    continue
                b.humanup_r3([archive,'fixture'])
                self.assertEqual(calls,dict(forward=0,step=0))
                self.assertEqual(list(Path(tmp).iterdir()),[])
                digest=next(x.split('=')[1] for x in output.getvalue().splitlines() if x.startswith('IARL_HUMANUP_R3_PLAN_SHA256='))
                b.humanup_r3([archive,'fixture',digest],check=True)
                slot=Path(tmp)/('iarl_humanup_r3_'+digest)
                plan=json.loads((slot/'plan.json').read_bytes())
                model_receipt=json.loads((slot/'model.json').read_bytes())
                self.assertEqual(plan['model_receipt_sha256'],b.rt.receipt(slot/'model.json')['sha256'])
                self.assertEqual(model_receipt['baseline_forbidden_pairs'],[[1,2],[1,4],[2,3]])
                self.assertTrue(all(type(j) is int for pair in model_receipt['baseline_forbidden_pairs'] for j in pair))
                for label in ('baseline','candidate'):
                    static=json.loads((slot/f'static_{label}.json').read_bytes())
                    self.assertEqual(len(static['rows']),20);self.assertEqual(len(static['contacts']),20)
                    self.assertEqual(static['rows'][0]['hip_geom_ids'],[5,6])
                complete=json.loads((slot/'complete.json').read_bytes())
                self.assertEqual(complete['optimizer_updates'],0)
                self.assertFalse(complete['training_authorized'])
                self.assertEqual(complete['plan_sha256'],digest)
                status,controls,steps,forwards={
                    'complete':('REVIEW_MATCHED_GEOMETRY_EVIDENCE',600,6000,6044),
                    'reset_hold':('HOLD_RESET_GEOMETRY',0,0,40),
                    'partial':('HOLD_PARTIAL_NATIVE',0,4,48)}[mode]
                self.assertEqual((complete['status'],complete['candidate_controls'],complete['candidate_substeps']),(status,controls,steps))
                self.assertEqual(calls,dict(forward=forwards,step=steps))
                for lane,r in enumerate(complete['lanes']):
                    trace=slot/f'candidate_{lane}.npz'
                    self.assertEqual(b.rt.receipt(trace),r['trace'])
                    with np.load(trace,allow_pickle=False) as arr:
                        self.assertEqual(arr['contacts'].shape[1],13)
                        self.assertEqual(arr['substeps'].shape[1],15)
                        if mode=='partial':self.assertIn('fault_qpos',arr.files)
                        else:self.assertEqual(arr['qpos'].shape,(150,36))

    def spec(self):
        return {s:dict(link=s+'_hip_yaw_link',xyz=[-.025,0.,-.1],rpy=[0.,.52,0.],radius=.03,
                       length=.2,active_collision='cylinder',mesh_collision=False) for s in ('left','right')}

    def xml(self):
        import xml.etree.ElementTree as ET
        tree=ET.Element('mujoco');world=ET.SubElement(tree,'worldbody');contact=ET.SubElement(tree,'contact')
        for side in ('left','right'):
            body=ET.SubElement(world,'body',name=side+'_hip_yaw_link')
            ET.SubElement(body,'inertial',mass='1',diaginertia='1 1 1',pos='0 0 0')
            ET.SubElement(body,'geom',type='mesh',mesh=side+'_hip_yaw_link',contype='0',conaffinity='0')
            ET.SubElement(body,'geom',name='recovery_'+side+'_hip_yaw',type='capsule',
                          size='.09178',fromto='0 0 0 0 0 .04',mass='0',contype='0',conaffinity='0')
            ET.SubElement(contact,'pair',name='recovery_floor_recovery_'+side+'_hip_yaw',
                          geom1='recovery_'+side+'_hip_yaw',geom2='floor',condim='3',friction='.6 .6')
        ET.SubElement(contact,'pair',name='left_foot_right_foot',geom1='left_foot',geom2='right_foot',condim='1')
        return tree

    def source_xml(self):
        # Reproduce the actual active/commented layout in the pinned URDF,
        # without requiring Isaac Gym or the upstream repository on host.
        pieces=[]
        for side in ('left','right'):
            link=side+'_hip_yaw_link'
            visual=f'<visual><geometry><mesh filename="meshes/{link}.STL"/></geometry></visual>'
            disabled=f'<!-- <collision><geometry><mesh filename="meshes/{link}.STL"/></geometry></collision> -->'
            cylinder='<collision><origin xyz="-.025 0 -.1" rpy="0 .52 0"/><geometry><cylinder radius=".03" length=".2"/></geometry></collision>'
            pieces.append(f'<link name="{link}">'+visual+(cylinder+disabled if side=='left' else disabled+cylinder)+'</link>')
        return '<robot>'+''.join(pieces)+'</robot>'

    def test_geometry_exact_source_recipe_pairs_and_mesh_unchanged(self):
        import xml.etree.ElementTree as ET
        tree=self.xml()
        prior=ET.tostring(tree.find('contact'))
        meshes=[ET.tostring(x) for x in tree.findall('.//geom') if x.get('type')=='mesh']
        changes=b.tr.humanup_r3_hip_xml(tree,self.spec())
        self.assertEqual(len(changes),2)
        self.assertEqual(ET.tostring(tree.find('contact')),prior)
        self.assertEqual([ET.tostring(x) for x in tree.findall('.//geom') if x.get('type')=='mesh'],meshes)
        for c in changes:
            g=tree.find(".//geom[@name='"+c['proxy']+"']")
            self.assertEqual(g.get('type'),'cylinder');self.assertEqual(g.get('size'),'.03 .1')
            self.assertEqual(g.get('mass'),'0');self.assertIsNone(g.get('fromto'))
            self.assertFalse(c['mesh_collision'])
            pair=tree.find(".//pair[@name='"+c['pair']+"']")
            self.assertEqual({pair.get('geom1'),pair.get('geom2')},{'floor',c['proxy']})

    def test_geometry_wrong_source_and_duplicate_pair_rejected(self):
        import xml.etree.ElementTree as ET
        z=self.spec();z['left']['radius']=.04
        with self.assertRaisesRegex(RuntimeError,'SOURCE_SPEC'):b.tr.humanup_r3_hip_xml(self.xml(),z)
        tree=self.xml();b.tr.humanup_r3_hip_xml(tree,self.spec())
        with self.assertRaises(RuntimeError):b.tr.humanup_r3_hip_xml(tree,self.spec())
        tree=self.xml();ET.SubElement(tree.find('contact'),'pair',name='extra',geom1='recovery_left_hip_yaw',geom2='other')
        with self.assertRaisesRegex(RuntimeError,'FLOOR_PAIR'):b.tr.humanup_r3_hip_xml(tree,self.spec())

    def test_parse_source_collision_frames_and_comments(self):
        src=self.source_xml()
        self.assertEqual(b.humanup_r3_source_geometry(src),self.spec())
        # Make the commented mesh active: MUST reject, not silently ignore.
        active=src.replace('<!-- ','').replace(' -->','')
        with self.assertRaisesRegex(RuntimeError,'SOURCE_HIP_COLLISIONS_left'):
            b.humanup_r3_source_geometry(active)
        with self.assertRaisesRegex(RuntimeError,'SOURCE_HIP_SPEC_left'):
            b.humanup_r3_source_geometry(src.replace('xyz="-.025 0 -.1"','xyz="-.025 0 -.2"',1))
        with self.assertRaisesRegex(RuntimeError,'SOURCE_HIP_CYLINDER_left'):
            b.humanup_r3_source_geometry(src.replace('<cylinder radius=".03" length=".2"/>','<sphere radius=".03"/>',1))

    @unittest.skipUnless(os.environ.get('HUMANUP_R3_TEST_CHECKOUT'),'pinned upstream checkout required')
    def test_actual_pinned_upstream_urdf(self):
        # Exact upstream git object, pin, config and source inventory.
        result=b.humanup_r3_upstream(os.environ['HUMANUP_R3_TEST_CHECKOUT'])
        self.assertEqual(result['hip_geometry'],self.spec())
        self.assertEqual(result['urdf']['git_blob'],b.HUMANUP_PINS[b.HUMANUP_URDF])

    def test_stage1_scale_and_six_neutral_wrists(self):
        ids=np.array([i for i,n in enumerate(b.tr.HUMANUP_JOINTS+b.tr.HUMANUP_WRISTS) if n not in b.tr.HUMANUP_WRISTS])
        default=np.linspace(-.2,.2,29);a=np.linspace(-8,8,23)
        low=np.full(29,-1.);high=np.full(29,1.)
        t=b.humanup_r3_stage1_target(np,a,default,ids,low,high)
        np.testing.assert_allclose(t[ids],np.clip(default[ids]+.5*np.clip(a,-5,5),-1,1))
        np.testing.assert_array_equal(t[np.setdiff1d(np.arange(29),ids)],0.)
        with self.assertRaisesRegex(ValueError,'ACTION_ABI'):b.humanup_r3_stage1_target(np,a[:-1],default,ids,low,high)

    def test_dim1_and_dim3_bounds_and_invalid_mask(self):
        f=np.array([7.,1.,2.,3.,4.,9.,-1.])
        g=np.tile([1,2],(7,1))
        z=b.humanup_r3_normal_edges(np,f,g,np.array([1,3,1,3,4,1,1]),
                                   np.array([0,1,5,5,0,-1,6]),np.zeros(7),np.zeros(7))
        np.testing.assert_array_equal(z['normal'],[7,10,9,0,0,0,0])
        np.testing.assert_array_equal(z['valid'],[1,1,1,0,0,0,0])
        np.testing.assert_array_equal(z['unsupported_active'],[0,0,0,1,1,0,1])
        np.testing.assert_array_equal(z['edges'][0],[7,0,0,0])

    def test_cylinder_plane_gap_source_extent(self):
        # Numerical geometry fixture: cylinder axial and radial extents,
        # not a native MuJoCo collision run.
        cm=object.__new__(b.ContactModel);cm.plane=0.
        cm.mj=SimpleNamespace(mjtGeom=SimpleNamespace(mjGEOM_BOX=1,mjGEOM_CAPSULE=2,
             mjGEOM_CYLINDER=3,mjGEOM_ELLIPSOID=4))
        cm.m=SimpleNamespace(geom_size=np.array([[.03,.1,0.],[.03,.1,0.]]),geom_type=np.array([3,3]))
        t=.52;R=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
        d=SimpleNamespace(geom_xmat=np.stack([np.eye(3),R]).reshape(2,9),
                          geom_xpos=np.array([[0.,0.,.3],[0.,0.,.3]]))
        np.testing.assert_allclose(cm.gap(d,[0,1]),[.2,.3-.03*np.sin(t)-.1*np.cos(t)])

    @unittest.skipUnless(os.environ.get('HUMANUP_R3_TEST_ARCHIVE'),'exact R2 clock result required')
    def test_actual_R2_clock_archive_and_tamper(self):
        p=Path(os.environ['HUMANUP_R3_TEST_ARCHIVE'])
        plan,initial,z,old,pins=b.humanup_r3_archive(p)
        self.assertEqual(plan['source'],b.HUMANUP_R3_PARENT);self.assertEqual(len(z),4)
        self.assertEqual(len(pins),9);self.assertEqual(initial['qpos'].shape,(4,36))
        self.assertEqual(z[0]['ctrl'].shape,(500,29));self.assertEqual(len(old['joints']),29)
        with tempfile.TemporaryDirectory() as tmp:
            q=Path(tmp)/'bad.tar.gz';q.write_bytes(p.read_bytes()+b'!')
            with self.assertRaisesRegex(RuntimeError,'ARCHIVE_SHA'):b.humanup_r3_archive(q)


class HumanUPM1EvidenceTest(unittest.TestCase):
    def test_native_contact_contract_no_masked_zero(self):
        # geom 0 floor, geom 1 left foot, geom 2 right foot
        args=dict(force=np.array([12.,5.,1.,3.,2.,2.]),
            geom=np.array([[0,1],[0,2],[1,2],[0,1]]),dim=np.array([1,3,3,1]),
            address=np.array([0,1,-1,-1]),dist=np.array([-.001,-.002,-.001,.1]),
            margin=np.zeros(4),frame=np.tile([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]],(4,1,1)),
            friction=np.tile([.5,.25],(4,1)),geom_body=np.array([0,1,2]),nbody=3)
        r=b.humanup_m1_world_contact(np,**args)
        np.testing.assert_array_equal(r['valid'],[True,True,False,False])
        np.testing.assert_array_equal(r['unknown_active'],[False,False,True,False])
        np.testing.assert_allclose(r['body_net'],[[-2.,-.25,-23.],[0.,0.,12.],[2.,.25,11.]])
        np.testing.assert_allclose(r['body_net'].sum(0),0.)
        args['dim'][0]=4
        self.assertTrue(b.humanup_m1_world_contact(np,**args)['unknown_active'][0])
        args['dim'][0]=1;args['frame'][0]=0.
        self.assertTrue(b.humanup_m1_world_contact(np,**args)['unknown_active'][0])

    def test_actual_pinned_archive_and_source(self):
        a=os.environ.get('HUMANUP_M1_R3_ARCHIVE');r=os.environ.get('HUMANUP_R2_ARCHIVE')
        if not a or not r:self.skipTest('owner R2/R3 archives required')
        evidence,reset,model=b.humanup_m1_m0_evidence(a,r)
        self.assertEqual(len(evidence['members']),9);self.assertEqual(len(evidence['retained_r2']),9)
        self.assertEqual(reset['qpos'].shape,(4,36))
        self.assertEqual(sum(x['strict_geometry'] for x in evidence['lanes']),0)
        self.assertAlmostEqual(np.mean([x['hip_bw'] for x in evidence['lanes']]),0.)
        self.assertAlmostEqual(np.mean([x['foot_bw'] for x in evidence['lanes']]),.12836162388093797)
        self.assertEqual(len(model['joints']),29);b.rt.canonical(evidence)

    def test_source_blob_tamper_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'M1_SOURCE_BLOB'):
            b.humanup_m1_source_contract(lambda _:b'bad')

    def test_actual_upstream_source(self):
        # Retrieved exact files from pinned commit. No imports or code execution.
        root=os.environ.get('HUMANUP_M1_SOURCE_SNAPSHOT')
        if not root:self.skipTest('pinned upstream source snapshot required')
        c=b.humanup_m1_source_contract(lambda k:Path(root,Path(k).name).read_bytes())
        self.assertEqual(len(c['files']),12);self.assertEqual(len(c['reward_weights']),24)
        self.assertEqual(c['observations']['total'],868)
        self.assertFalse(c['assistance']);self.assertTrue(c['source_mechanical']['fixed_wrists'])
        self.assertTrue(c['source_mechanical']['imported_geometry_intent']['replace_cylinder_with_capsule'])
        self.assertEqual(c['source_mechanical']['torque_limit_multiplier'],.8)
        self.assertEqual(sum(len(v) for v in c['source_mechanical']['active_collision'].values()),15)
        self.assertTrue(c['status'].endswith('PENDING'));b.rt.canonical(c)
        a=os.environ.get('HUMANUP_M1_R3_ARCHIVE');r=os.environ.get('HUMANUP_R2_ARCHIVE')
        if a and r:
            from unittest import mock
            import contextlib,io,json
            def git(a,**kwargs):
                if a[-2]=='rev-parse':return b.HUMANUP_COMMIT.encode()+b'\n'
                return Path(root,Path(a[-1].split(':',1)[1]).name).read_bytes()
            output=io.StringIO()
            with mock.patch.object(b.subprocess,'check_output',side_effect=git),contextlib.redirect_stdout(output):
                b.humanup_m1_review([a,r,root])
            receipt=json.loads(output.getvalue())
            self.assertFalse(receipt['native_authorized']);self.assertFalse(receipt['training_authorized'])
            rows={k['name']:k for k in receipt['mechanical_comparison']['joints']}
            self.assertEqual(rows['left_hip_roll_joint']['archive_cap_nm'],139.)
            self.assertEqual(rows['left_hip_roll_joint']['source_derived_cap_nm'],70.4)
            self.assertAlmostEqual(rows['left_hip_roll_joint']['archive_to_source_ratio'],139/70.4)
            self.assertIsNone(rows['left_wrist_roll_joint']['proposed_isolated_cap_nm'])



class HumanUPM1NativeBindingTests(unittest.TestCase):
    def test_actual_mechanical_xml_and_flags(self):
        import xml.etree.ElementTree as ET
        root=os.environ.get('HUMANUP_M1_SOURCE_SNAPSHOT')
        a=os.environ.get('HUMANUP_M1_R3_ARCHIVE');r=os.environ.get('HUMANUP_R2_ARCHIVE')
        if not root or not a or not r:self.skipTest('pinned source snapshot and receipts required')
        _,initial,old=b.humanup_m1_m0_evidence(a,r)
        c=b.humanup_m1_binding_source(lambda k:Path(root,Path(k).name).read_bytes(),old)
        self.assertEqual(c['source_learner']['actual_initial_std'],[1.]*23)
        self.assertFalse(c['source_learner']['fixed_std']);self.assertFalse(c['source_learner']['std_curriculum'])
        self.assertEqual(c['source_learner']['source_rollout'],24)
        self.assertEqual(c['target_clock']['sim_dt'],.001)
        self.assertEqual(c['target_clock']['decimation'],20)
        self.assertEqual(c['target_clock']['sim_dt']*c['target_clock']['decimation'],.02)
        tree=ET.parse(Path(root,'g1_mjx_feetonly.xml')).getroot()
        original=ET.tostring(tree)
        # The actual CP3 tree adds these two legacy shin guard geoms.
        for side in ('left','right'):
            g=tree.find(".//geom[@name='"+side+"_shin']")
            if g is None:
                ET.SubElement(tree.find(".//body[@name='"+side+"_knee_link']"),'geom',name=side+'_shin',type='capsule',size='.02 .1')
        source=c['source_mechanical']['joints']
        limits=[[source[n]['limit']['lower'],source[n]['limit']['upper']] for n in b.tr.HUMANUP_JOINTS]
        rows={x['name']:x for x in c['mechanical_comparison']['joints']}
        caps=[rows[n]['proposed_isolated_cap_nm'] for n in b.tr.HUMANUP_JOINTS]
        before=ET.tostring(tree)
        robot,scene,receipt=b.tr.humanup_m1_teacher_xml(tree,b'<mujoco><worldbody><geom name="floor" type="plane"/></worldbody></mujoco>',c,limits,caps)
        self.assertEqual(ET.tostring(tree),before)
        out=ET.fromstring(robot)
        self.assertEqual(len(out.findall('./actuator/motor')),23)
        self.assertEqual(sum(x['fixed'] for x in receipt['frame_rows']),6)
        self.assertEqual(len(receipt['primitives']),15);self.assertEqual(len(receipt['self_pairs']),97)
        self.assertEqual(len(out.findall('./contact/pair')),115)
        self.assertTrue(all(out.find(".//joint[@name='"+n+"']") is None for n in b.tr.HUMANUP_WRISTS))
        self.assertAlmostEqual(max(x['local_translation_delta_m'] for x in receipt['frame_rows']),.019,places=5)
        self.assertAlmostEqual(max(x['neutral_translation_delta_m'] for x in receipt['frame_rows']),.01,places=5)
        self.assertIsNotNone(out.find(".//site[@name='m1_head_com']"))
        self.assertIsNotNone(out.find(".//site[@name='m1_head_origin']"))
        self.assertGreater(np.max(abs(initial['qpos'][:,[7+old['joints'].index(n) for n in b.tr.HUMANUP_WRISTS]])),.23)

    def test_wrapper_physical_precedence_and_clock(self):
        from types import SimpleNamespace as S
        def state(tick,physical=False,source=False,trunc=False):
            return S(info=dict(m1_physical_fault=np.array([physical]),m1_source_fault=np.array([source]),
                truncation=np.array([trunc]),m1_timeout=np.array([trunc]),m1_substeps=np.array([0 if tick==0 else b.tr.HUMANUP_M1_DECIMATION]),
                steps=np.array([tick]),m1_tick=np.array([tick])),data=S(time=np.array([.02*tick])),
                done=np.array([physical or source or trunc]))
        self.assertTrue(b.humanup_m1_clock(state(0),0))
        self.assertTrue(b.humanup_m1_clock(state(500,trunc=True),500,boundary=True))
        self.assertTrue(b.humanup_m1_clock(state(500,physical=True),500,boundary=True))
        self.assertFalse(b.humanup_m1_clock(state(500,physical=True,trunc=True),500,boundary=True))
        self.assertFalse(b.humanup_m1_clock(state(499,trunc=True),499))
        bad=state(1);bad.data.time[:]=.04
        self.assertFalse(b.humanup_m1_clock(bad,1))
        old_clock=state(1);old_clock.info['m1_substeps'][:]=10
        self.assertFalse(b.humanup_m1_clock(old_clock,1))

    def test_r1_prior_archive(self):
        a=os.environ.get('HUMANUP_M1_PRIOR_ARCHIVE')
        if not a:self.skipTest('consumed M1 archive required')
        prior,model,plan=b.humanup_m1_r1_prior(a)
        self.assertEqual(prior['status'],'HOLD_RESET_QUALIFICATION')
        self.assertEqual(sum(x['substeps'] for x in prior['lanes']),519)
        self.assertEqual(plan['source'],b.HUMANUP_M1_PARENT)
        self.assertEqual(len(model['joints']),23)

    def test_r1_static_search_bounded(self):
        def evaluate(x):
            return np.array([(x[0]-.06)/.1,(x[1]-.0006)/.0005]),dict(point=x.tolist())
        x,c,r=b.humanup_m1_equilibrium_search(evaluate)
        np.testing.assert_allclose(x,[.06,.0006],atol=1e-6)
        np.testing.assert_allclose(c['point'],x)
        self.assertLessEqual(r['evaluations'],b.HUMANUP_M1_STATIC_EVAL_MAX)
        self.assertLess(r['selected_score'],1e-8)
        self.assertEqual(b.HUMANUP_M1_SETTLE_SUBSTEPS*b.tr.HUMANUP_M1_PHYSICS_DT,.8)
        self.assertEqual(b.HUMANUP_M1_SETTLE_DWELL*b.tr.HUMANUP_M1_PHYSICS_DT,.05)

    def test_r1_hold_legal_action_and_sagittal_sign(self):
        tr=b.tr;lim=np.tile([-2.,2.],(23,1))
        q=np.zeros(30);q[3]=1.;v=np.zeros(29);bias=np.zeros(23)
        np.testing.assert_allclose(tr.humanup_m1_hold_action(np,q,v,bias,0.,5.,lim),bias)
        q[3]=np.cos(.01/2.);q[5]=np.sin(.01/2.)
        a=tr.humanup_m1_hold_action(np,q,v,bias,0.,5.,lim)
        np.testing.assert_array_equal(np.flatnonzero(a),[4,10])
        np.testing.assert_allclose(a[[4,10]],.1)
        v[4]=10.;a=tr.humanup_m1_hold_action(np,q,v,bias,0.,5.,lim)
        np.testing.assert_allclose(a[[4,10]],.36)
        # Clamp by real ankle target limits, not a new actuator command.
        lim[4,1]=-.15
        a=tr.humanup_m1_hold_action(np,q,v,bias,0.,5.,lim)
        self.assertAlmostEqual(a[4],.1)
        np.testing.assert_allclose(tr.humanup_m1_hold_action(np,q[None,:],v[None,:],bias,0.,5.,lim)[0],a)

    def test_r1_chatter_gate_only_sustained_reversal(self):
        tr=b.tr;cap=np.full(23,20.);run=np.zeros(23,int);t=cap.copy();v=np.ones(23)
        for n in range(tr.HUMANUP_M1_CHATTER_EDGES):
            run=tr.humanup_m1_chatter_update(np,t,-t,v,-v,cap,run)
            t=-t;v=-v
            self.assertEqual(int(run.max()),n+1)
        self.assertEqual(int(run.max()),8)
        np.testing.assert_array_equal(tr.humanup_m1_chatter_update(np,t,-t,v,v,cap,run),0)
        np.testing.assert_array_equal(tr.humanup_m1_chatter_update(np,t*.1,-t*.1,v,-v,cap,run),0)

    def test_r2_prior_exact_standing_reuse(self):
        a=os.environ.get('HUMANUP_M1_R1_ARCHIVE')
        if not a:self.skipTest('consumed R1 archive required')
        e,model,plan,source,stand,hold=b.humanup_m1_r2_prior(a)
        self.assertEqual(sum(x['substeps'] for x in e['lanes']),1057)
        self.assertEqual([x['accepted'] for x in e['lanes']],[False]*4+[True])
        self.assertFalse(e['historical_fallen_replayed'])
        self.assertEqual(plan['source'],b.HUMANUP_M1_R2_PARENT)
        self.assertEqual(model['physics_clock']['decimation'],20)
        self.assertAlmostEqual(stand['qpos'][2],.7886492477074393)
        self.assertLess(np.linalg.norm(stand['qvel'][:3]),.00001)
        self.assertEqual(len(hold['reference_action']),23)
        self.assertEqual(source['target_clock']['sim_dt'],.001)
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp,'bad.tar.gz');bad.write_bytes(b'not the R1 receipt')
            with self.assertRaisesRegex(RuntimeError,'M1_R2_PRIOR_HASH'):b.humanup_m1_r2_prior(bad)

    def test_r2_source_literal_and_free_joint_abi(self):
        from scipy.spatial.transform import Rotation
        root=os.environ.get('HUMANUP_M1_SOURCE_SNAPSHOT')
        if not root:self.skipTest('pinned upstream source snapshot required')
        src=b.humanup_m1_r2_source_reset(lambda k:Path(root,Path(k).name).read_bytes())
        q,v=b.humanup_m1_r2_reset_state(src)
        self.assertEqual(src['joints'],list(b.tr.HUMANUP_JOINTS))
        self.assertEqual(src['source_warmup_steps'],1)
        self.assertAlmostEqual(q[2],.056526);self.assertAlmostEqual(q[9],1.6115)
        self.assertAlmostEqual(q[21],-.52);self.assertAlmostEqual(np.linalg.norm(q[3:7]),1.)
        r=Rotation.from_quat(q[[4,5,6,3]])
        raw=np.asarray(src['root_state_xyz_xyzw_world_velocity'])
        np.testing.assert_allclose(r.as_matrix(),Rotation.from_quat(raw[3:7]).as_matrix(),atol=1e-12)
        np.testing.assert_allclose(r.apply(v[3:6]),raw[10:13],atol=1e-12)
        np.testing.assert_array_equal(v[:3],raw[7:10]);np.testing.assert_array_equal(v[6:],0.)
        with self.assertRaisesRegex(RuntimeError,'M1_R2_SOURCE_RESET_PIN'):
            b.humanup_m1_r2_source_reset(lambda _:b'tamper')

    def test_r2_static_grid_budget_and_gate_isolation(self):
        from itertools import product
        grid=list(product((-.04,0.,.04),(-.04,0.,.04),(.00045,.0012,.0022)))
        optimum=np.array([.015,-.025,.001])
        def evaluate(x):return (x-optimum)/[.04,.04,.0005],dict(point=x.tolist())
        x,c,r=b.humanup_m1_equilibrium_search(evaluate,start=(0.,0.,.00045),
            bounds=((-.08,-.08,.00005),(.08,.08,.0028)),scale=(.04,.04,.0005),
            names=('roll','pitch','depth_m'),grid=grid,nfev=12)
        np.testing.assert_allclose(x,optimum,atol=1e-6)
        self.assertGreater(r['evaluations'],27);self.assertLessEqual(r['evaluations'],80)
        self.assertEqual(b.GATES['joint_rad'],1e-6)
        self.assertEqual(b.HUMANUP_M1_R2_GATES['joint_rad'],.00025)
        self.assertEqual({k:v for k,v in b.HUMANUP_M1_R2_GATES.items() if k!='joint_rad'},
            {k:v for k,v in b.GATES.items() if k!='joint_rad'})

    def test_r2_optimizer_prefers_safe_candidate(self):
        # Even when the unsafe row has the globally best numeric residual.
        def evaluate(x):
            return np.array([x[0],x[1]-.00045]),dict(valid=x[0]>=.03)
        x,c,r=b.humanup_m1_equilibrium_search(evaluate,grid=[(.04,.00045),(0.,.00045)],prefer_valid=True,nfev=8)
        self.assertTrue(c['valid']);self.assertGreaterEqual(x[0],.03)
        self.assertGreater(r['physically_admissible_static_evaluations'],0)
        self.assertLessEqual(r['evaluations'],80)

    def test_r2_bank_duplicate_slots_not_diversity(self):
        fallen=dict(qpos=np.arange(30.),qvel=np.arange(29.),ctrl=np.arange(23.))
        stand={k:v+100 for k,v in fallen.items()}
        bank=b.humanup_m1_r2_bank(fallen,stand)
        for k in fallen:
            self.assertEqual(bank[k].shape,(5,len(fallen[k])))
            np.testing.assert_array_equal(bank[k][:4],np.tile(fallen[k],(4,1)))
            np.testing.assert_array_equal(bank[k][4],stand[k])
            self.assertFalse(np.shares_memory(bank[k],fallen[k]))

    def test_r2_single_warmup_and_no_retry_mock(self):
        # Plumbing only: explicitly no simulated physics inference from mock.
        from unittest import mock
        from types import SimpleNamespace as S
        root=os.environ.get('HUMANUP_M1_SOURCE_SNAPSHOT')
        if not root:self.skipTest('pinned upstream source snapshot required')
        src=b.humanup_m1_r2_source_reset(lambda k:Path(root,Path(k).name).read_bytes())
        for fail in (False,True):
            steps=[]
            def data(_):return S(qpos=np.zeros(30),qvel=np.zeros(29),ctrl=np.zeros(23),qacc=np.zeros(29),time=0.)
            def step(_,d):steps.append(1);d.time=.001;d.qpos[2]+=.0001;d.qvel[2]=.0123
            def measure(mj,m,d,binding,**kwargs):
                bad=bool(fail and d.time>0)
                return dict(strict=not bad,finite=True,ground_gap_m=-.0031 if bad else -.0005,guard_gap_m=.1,
                    joint_excess_rad=0.,force_excess_nm=0.,command_excess_nm=0.,root_speed=abs(d.qvel[2]),
                    root_angular=0.,up=.5,ground_load=200.,unknown_active=0,warning_count=0,contacts=np.empty((0,15)))
            mj=S(MjData=data,mj_forward=lambda *_:None,mj_step=step)
            binding=dict(joints=list(b.tr.HUMANUP_JOINTS),limits=np.tile([-3.,3.],(23,1)),caps=np.full(23,20.),
                kp=np.full(23,20.),kd=np.ones(23),bodyweight_n=327.,ground_ids=[1],floor_id=0)
            with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_cpu_measure',side_effect=measure):
                bank,r=b.humanup_m1_r2_fallen(mj,None,binding,src,Path(tmp))
                self.assertEqual(len(steps),1);self.assertEqual(r['physics_substeps'],1)
                self.assertEqual(r['accepted'],not fail)
                self.assertEqual(r['mode'],'SOURCE_LITERAL')
                self.assertTrue(r['no_post_step_state_edit'])
                if fail:self.assertIsNone(bank)
                else:
                    self.assertAlmostEqual(bank['qpos'][2],.056626)
                    self.assertAlmostEqual(bank['qvel'][2],.0123)

    def test_gaussian_and_source_gae(self):
        mean=np.zeros((2,23));std=np.ones(23);raw=np.full((2,23),11.)
        lp,ent=b.rt.humanup_m1_gaussian(np,mean,std,raw)
        np.testing.assert_allclose(lp,23*(-.5*121-.5*np.log(2*np.pi)))
        self.assertAlmostEqual(ent,23*.5*np.log(2*np.pi*np.e))
        reward=np.array([[1.,1.],[2.,2.]]);value=np.array([[3.,3.],[4.,4.]])
        nxt=np.array([[4.,4.],[99.,99.]]);done=np.array([[0,0],[1,1]])
        timeout=np.array([[0,0],[1,0]]);valid=np.ones_like(done,bool)
        returns,adv,rawadv=b.rt.humanup_m1_gae(np,reward,value,nxt,done,timeout,valid)
        np.testing.assert_allclose(rawadv[1],[1.96,-2.])
        np.testing.assert_allclose(rawadv[0],1+.99*4-3+.99*.95*rawadv[1])
        np.testing.assert_allclose(returns,rawadv+value);self.assertAlmostEqual(adv.std(ddof=1),1.)
        np.testing.assert_array_equal(b.rt.humanup_m1_reset_indices(np,np.arange(5),.2,5,np.zeros(5,int)),[4,0,0,0,0])

class HumanUPM1R3TransitionTest(unittest.TestCase):
    """Offline only: authenticate real prior evidence; mock control plumbing."""
    def prior(self):
        a=os.environ.get('HUMANUP_M1_R2_ARCHIVE')
        if not a:self.skipTest('exact M1-R2 archive required')
        return b.humanup_m1_r3_prior(a)

    def test_retained_bank_and_action_origin(self):
        ev,p,m,s,bank,anchor,old=self.prior()
        self.assertEqual(ev['prior_mjx_substeps'],52)
        self.assertEqual(ev['prior_accepted_controls'],0)
        self.assertEqual(ev['unique_reset_states'],2)
        self.assertEqual(p['gates'],b.HUMANUP_M1_R2_GATES)
        self.assertEqual(len(ev['members']),19)
        self.assertEqual(p['model_receipt_sha256'],b.HUMANUP_M1_R2_PRIOR_MODEL)
        self.assertEqual(s['commit'],b.HUMANUP_COMMIT)
        actions=b.humanup_m1_r3_actions(anchor,old)
        np.testing.assert_array_equal(actions['A_WARMUP_HOLD'],anchor)
        np.testing.assert_array_equal(actions['B_RAW_ZERO'],0.)
        np.testing.assert_allclose(actions['C_ANCHORED_R2_LANE0'],anchor+.1*(old-anchor),atol=1e-7)
        lim=np.array(m['limits']);pad=lambda x:np.r_[x,np.zeros(6)]
        rms=[]
        for a in actions.values():
            t=b.tr.humanup_m1_action(np,a,pad(b.tr.HUMANUP_M1_DEFAULT),np.arange(23),pad(lim[:,0]),pad(lim[:,1]))['target'][:23]
            rms.append(np.sqrt(np.mean((t-bank['qpos'][0,7:])**2)))
        self.assertAlmostEqual(rms[0],.059747,places=5)
        self.assertAlmostEqual(rms[1],.742247,places=5)
        self.assertLess(rms[2],rms[1])

    def test_prior_tampered_same_length(self):
        self.prior()
        f=Path(os.environ['HUMANUP_M1_R2_ARCHIVE']);raw=bytearray(f.read_bytes());raw[-12]^=1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'changed.tar.gz';p.write_bytes(raw)
            with self.assertRaisesRegex(RuntimeError,'M1_R3_PRIOR_HASH'):b.humanup_m1_r3_prior(p)

    def test_decision_never_admits_training(self):
        for a,z,c,expected in (
            ('PASS','PHYSICAL',None,'RUN_CONDITIONAL_C'),
            ('PASS','PHYSICAL','PASS','REVIEW_ANCHORED_DISTRIBUTION_PLAN_ONLY'),
            ('PASS','PHYSICAL','PHYSICAL','HOLD_BOUNDED_ANCHOR_RESPONSE'),
            ('PASS','PASS',None,'HOLD_EXPLORATION_VARIANCE_REVIEW'),
            ('PHYSICAL','PASS',None,'HOLD_RESET_DYNAMIC_SUSTAINABILITY'),
            ('PASS','SOURCE_TERMINAL',None,'HOLD_SOURCE_TERMINAL_REVIEW'),
            ('TECHNICAL',None,None,'HOLD_DIAGNOSTIC_TECHNICAL')):
            self.assertEqual(b.humanup_m1_r3_decision(a,z,c),expected)

    def test_invalid_action_rejected(self):
        for a,z in ((np.zeros(22),np.zeros(23)),(np.full(23,11.),np.zeros(23)),
                    (np.zeros(23),np.full(23,np.nan))):
            with self.assertRaisesRegex(RuntimeError,'M1_R3_ACTION_ABI'):b.humanup_m1_r3_actions(a,z)

    def test_matched_probe_fork_partial_mask_and_conditional(self):
        from unittest import mock
        _,_,m,_,bank,anchor,old=self.prior()
        lim=np.asarray(m['limits']);pad=lambda a:np.r_[a,np.zeros(6)]
        actions=b.humanup_m1_r3_actions(anchor,old)
        for r4,a_fault,technical in ((False,False,False),(False,True,False),(False,False,True),
                (True,False,False),(True,True,False),(True,False,True)):
            calls=[]
            def make(tick=0,time=0.,n=0,fault=False,raw=None,sub=None):
                z=np.zeros(23,np.float32) if raw is None else raw
                target=b.tr.humanup_m1_action(np,z,pad(b.tr.HUMANUP_M1_DEFAULT),np.arange(23),pad(lim[:,0]),pad(lim[:,1]))['target'][:23]
                w={k:np.asarray(v[:1],np.float32) for k,v in bank.items()}
                w.update(time=np.array([time]),done=np.array([fault]),raw_action=z[None,:],
                    last_target=target[None,:],substeps=np.array([n]),physical_fault=np.array([fault]),
                    source_fault=np.array([False]))
                info=dict(m1_index=np.array([0]),m1_tick=np.array([tick]),steps=np.array([tick]),
                    m1_physical_fault=w['physical_fault'],m1_source_fault=w['source_fault'],
                    truncation=np.array([False]),m1_timeout=np.array([False]),m1_substeps=w['substeps'],
                    m1_diagnostic=sub)
                w['obs']=np.zeros((1,868),np.float32);w['obs'][0,4]=np.pi/3
                return SimpleNamespace(data=SimpleNamespace(time=w['time']),info=info,done=w['done'],trace=w)
            start=make()
            def step(state,batched):
                a=batched[0];t=int(state.info['steps'][0])+1
                calls.append((state is start,a.copy()))
                is_a=np.array_equal(a,anchor);is_b=np.array_equal(a,actions['B_RAW_ZERO'])
                fault=is_b or (a_fault and is_a)
                n=3 if fault else 20
                time=float(state.data.time[0])+n*.001
                w=make(t,time,n,fault,a)
                x={k:np.broadcast_to(w.trace[k][0],(20,)+w.trace[k][0].shape).copy() for k in ('qpos','qvel','ctrl')}
                x.update(time=np.minimum(np.arange(1,21),n)*.001+float(state.data.time[0]),
                    valid_step=np.arange(20)<n,w_ground_gap=np.full(20,-.001),w_joint_excess=np.zeros(20),
                    w_ground_load=np.ones(20),w_root_speed=np.zeros(20),w_base_angular=np.zeros((20,3)),chatter_peak=np.zeros(20))
                if technical and is_a:x['valid_step'][0]=False
                w.info['m1_diagnostic']={k:v[None,...] for k,v in x.items()}
                return w
            jax=SimpleNamespace(jit=lambda f:f,tree_util=SimpleNamespace(tree_leaves=lambda s:list(s.trace.values())))
            task=SimpleNamespace(reset=lambda _:start,step=step)
            with tempfile.TemporaryDirectory() as d,mock.patch.object(b,'humanup_m1_key_bank',return_value=np.zeros((5,2))), \
                 mock.patch.object(b,'humanup_m1_state_trace',side_effect=lambda s:s.trace):
                r=b.humanup_m1_r3_probe(jax,np,task,bank,anchor,old,m,Path(d),r4=r4)
                self.assertEqual(r['ppo_admission'],'NO_GO')
                self.assertEqual(r['accepted_training_transitions'],0)
                self.assertEqual(r['optimizer_updates'],0)
                if technical:
                    self.assertEqual(r['status'],'HOLD_DIAGNOSTIC_TECHNICAL')
                    self.assertEqual(len(calls),1)
                elif a_fault:
                    self.assertEqual(r['status'],'HOLD_RESET_DYNAMIC_SUSTAINABILITY')
                    self.assertEqual(len(calls),1 if r4 else 2);self.assertTrue(all(x[0] for x in calls))
                elif r4:
                    self.assertEqual(r['status'],'REVIEW_CONDITIONED_ROLLOUT')
                    self.assertEqual([x[0] for x in calls],[True,False,True])
                    self.assertEqual(r['actual_mjx_substeps'],60)
                    self.assertNotIn('B_RAW_ZERO',r['arms'])
                    bias,alpha=b.rt.humanup_m1_condition(np,np.array([[0]*4+[np.pi/3]+[0]*863],np.float32),anchor)
                    np.testing.assert_allclose(calls[-1][1],(bias+alpha*old)[0],atol=1e-7)
                else:
                    self.assertEqual(r['status'],'REVIEW_ANCHORED_DISTRIBUTION_PLAN_ONLY')
                    self.assertEqual([x[0] for x in calls],[True,False,True,True])
                    self.assertEqual(r['actual_mjx_substeps'],63)
                    self.assertEqual(r['arms']['B_RAW_ZERO']['completed_nonterminal_controls'],0)
                    with np.load(Path(d)/'B_RAW_ZERO.npz',allow_pickle=False) as z:
                        self.assertEqual(int(z['sub_valid_step'].sum()),3)


class HumanUPM1R4AdmissionTest(unittest.TestCase):
    def prior(self):
        r2=os.environ.get('HUMANUP_M1_R2_ARCHIVE');r3=os.environ.get('HUMANUP_M1_R3_ARCHIVE')
        if not r2 or not r3:self.skipTest('exact M1-R2/R3 archives required')
        return b.humanup_m1_r3_prior(r2),r3

    def test_r3_consumed_receipt_and_tamper(self):
        prior,path=self.prior();receipt=b.humanup_m1_r4_prior(path,prior)
        self.assertEqual(receipt['actual_mjx_substeps'],15)
        self.assertEqual(len(receipt['members']),14)
        self.assertAlmostEqual(receipt['arm_a_waist_excess_rad'],.00037626,places=7)
        self.assertAlmostEqual(receipt['arm_b_ground_gap_m'],-.003595951,places=8)
        raw=bytearray(Path(path).read_bytes());raw[-12]^=1
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'changed.tar.gz';f.write_bytes(raw)
            with self.assertRaisesRegex(RuntimeError,'M1_R4_PRIOR_HASH'):b.humanup_m1_r4_prior(f,prior)

    def test_dynamic_margin_rootcause_and_interior_extremum(self):
        q=np.zeros(23);v=np.zeros(23);a=np.zeros(23);lim=np.tile([-.52,.52],(23,1))
        q[14]=-.5190811;v[14]=-.08110935;a[14]=-77.898
        self.assertLess(b.humanup_m1_dynamic_margin(q,v,a,lim)[14],-.015)
        q[14]=-.495;v[14]=0.;self.assertGreater(b.humanup_m1_dynamic_margin(q,v,a,lim)[14],.001)
        # Interior extremum crosses the lower bound despite safe endpoints.
        q[14]=-.519;v[14]=-.4;a[14]=40.
        self.assertAlmostEqual(b.humanup_m1_dynamic_margin(q,v,a,lim)[14],-.001)
        q[14]=.519;v[14]=.4;a[14]=-40.
        self.assertAlmostEqual(b.humanup_m1_dynamic_margin(q,v,a,lim)[14],-.001)

    def test_condition_observable_and_gaussian_density(self):
        obs=np.zeros((3,868),np.float32);obs[:,4]=[np.pi/3,np.arccos(.775),0.]
        anchor=np.linspace(-2,2,23,dtype=np.float32)
        bias,alpha=b.rt.humanup_m1_condition(np,obs,anchor)
        np.testing.assert_allclose(alpha[:,0],[.1,.55,1.],atol=3e-7)
        np.testing.assert_allclose(bias[-1],0.)
        mean=np.zeros((3,23),np.float32);std=np.ones_like(mean);eps=np.tile(np.linspace(-1,1,23),(3,1))
        raw=bias+alpha*(mean+std*eps)
        lp,ent=b.rt.humanup_m1_gaussian(np,bias+alpha*mean,alpha*std,raw)
        ref=np.sum(-.5*eps**2-.5*np.log(2*np.pi),axis=-1)-23*np.log(alpha[:,0])
        np.testing.assert_allclose(lp,ref,atol=1e-5)
        np.testing.assert_allclose(ent,23*(.5*np.log(2*np.pi*np.e)+np.log(alpha[:,0])),atol=1e-5)
        np.testing.assert_allclose(np.exp(lp-lp),1.)

    def test_loss_same_effective_distribution_and_unmodified_stand(self):
        from unittest import mock
        rt=b.rt
        raw_obs=np.zeros((2,868),np.float32);raw_obs[0,4]=np.pi/3
        bias,alpha=rt.humanup_m1_condition(np,raw_obs,np.linspace(-2,2,23,dtype=np.float32))
        mean=np.tile(np.linspace(-.2,.2,23),(2,1));std=np.ones(23)
        effective_mean=bias+alpha*mean;effective_std=alpha*std
        raw=effective_mean+.3*effective_std
        logp,entropy=rt.humanup_m1_gaussian(np,effective_mean,effective_std,raw)
        batch=dict(obs=raw_obs,raw=raw,mean=effective_mean,std=effective_std,logp=logp,
            adv=np.array([1.,-1.]),value=np.zeros(2),returns=np.zeros(2),valid=np.ones(2,bool),
            condition_bias=bias,condition_alpha=alpha)
        jax=SimpleNamespace(lax=SimpleNamespace(stop_gradient=lambda x:x))
        with mock.patch.object(rt,'humanup_m1_rma_apply',return_value=(mean,np.zeros(2),np.zeros((2,20)),np.zeros((2,20)))):
            loss,hist,parts=rt.humanup_m1_rma_losses(jax,np,{'std':std},batch,0)
            self.assertAlmostEqual(parts['surrogate'],0.)
            self.assertAlmostEqual(parts['entropy'],float(entropy.mean()))
            self.assertAlmostEqual(loss,-.01*float(entropy.mean()))
            self.assertAlmostEqual(parts['kl'],23*np.log(1+1e-5))
        # Independent transformed density of standing stays equal to source.
        lp_src,ent_src=rt.humanup_m1_gaussian(np,mean[1:],std,raw[1:])
        np.testing.assert_allclose(lp_src,logp[1:]);np.testing.assert_allclose(ent_src,entropy[1:])

    def test_static_candidate_fails_closed_on_margin_and_inverse_cap(self):
        """Mock plumbing only (no real MuJoCo forward or integration)."""
        from unittest import mock
        prior,_=self.prior();_,_,m,source,_,_,_=prior
        source=source['fallen_reset'];binding={**m,'ground_ids':[1],'floor_id':0}
        model=SimpleNamespace(geom_size=np.array([[0.,0.,0.],[.02,0.,0.]]),geom_pos=np.zeros((2,3)))
        for margin,required,accept in ((.01,30.,False),(.025,41.,False),(.025,30.,True)):
            steps=[]
            def data(_):return SimpleNamespace(qpos=np.zeros(30),qvel=np.zeros(29),ctrl=np.zeros(23),
                qacc=np.zeros(29),qfrc_inverse=np.zeros(29),time=0.,geom_xmat=np.tile(np.eye(3).reshape(1,9),(2,1)),
                geom_xpos=np.zeros((2,3)))
            def forward(_,d):
                d.geom_xpos[1,2]=d.qpos[2]-.056+.02;d.qacc[:]=0.;d.qacc[20]=-80.
            def inverse(_,d):d.qfrc_inverse[:]=0.;d.qfrc_inverse[20]=required
            def step(_,d):steps.append(1);d.qvel[20]-=.08;d.qpos[21]-=.00008;d.time+=.001
            def measure(*args,**kwargs):
                return dict(strict=True,finite=True,ground_gap_m=-.00055,guard_gap_m=.1,
                    joint_excess_rad=0.,force_excess_nm=0.,command_excess_nm=0.,root_speed=0.,
                    root_angular=0.,up=.5,ground_load=m['bodyweight_n'],unknown_active=0,warning_count=0,
                    contacts=np.empty((0,15)))
            mj=SimpleNamespace(MjData=data,mj_forward=forward,mj_inverse=inverse,mj_step=step)
            with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_cpu_measure',side_effect=measure):
                # Fix one evaluator point; test real feasibility logic, not convergence.
                def solve(evaluate,**kwargs):
                    x=np.asarray(b.HUMANUP_M1_R4_PRIOR_POINT);r,c=evaluate(x)
                    return x,c,dict(evaluations=1,rows=[])
                with mock.patch.object(b,'humanup_m1_equilibrium_search',side_effect=solve):
                    bank,report=b.humanup_m1_r2_fallen(mj,model,binding,source,Path(tmp),r4_margin=margin)
                self.assertEqual(report['accepted'],accept)
                self.assertEqual(len(steps),int(accept))
                self.assertEqual(bank is not None,accept)
                self.assertEqual(report['static']['dynamic']['feasible'],accept)


class HumanUPM1R42AdmissionTest(unittest.TestCase):
    def prior(self):
        paths=[os.environ.get('HUMANUP_M1_R'+i+'_ARCHIVE') for i in ('2','3','4')]
        if not all(paths):self.skipTest('exact M1-R2/R3/R4 archives required')
        r=b.humanup_m1_r3_prior(paths[0]);c=b.humanup_m1_r4_prior(paths[1],r)
        evidence,seed,a=b.humanup_m1_r42_prior(paths[2],r,c)
        return paths,r,c,evidence,seed,a

    def test_retained_candidate_and_tamper(self):
        paths,r,c,evidence,seed,a=self.prior()
        self.assertEqual(len(evidence['members']),12);self.assertEqual(evidence['candidate'],1)
        self.assertEqual(evidence['cpu_substeps'],0)
        self.assertAlmostEqual(seed['qpos'][21],-.495)
        self.assertAlmostEqual(seed['qacc'][20],-80.9852971722)
        m=r[2];lim=np.asarray(m['limits']);target=np.asarray(b.tr.HUMANUP_M1_DEFAULT)+.5*a
        tau,_=b.tr.humanup_m1_pd_torque(np,np.clip(target,lim[:,0],lim[:,1]),seed['qpos'][7:],seed['qvel'][6:],
            np.asarray(m['kp']),np.asarray(m['kd']),np.asarray(m['caps']))
        np.testing.assert_array_equal(tau,seed['ctrl'])
        with tempfile.TemporaryDirectory() as tmp:
            altered=bytearray(Path(paths[2]).read_bytes());altered[-10]^=1
            f=Path(tmp)/'changed.tar.gz';f.write_bytes(altered)
            with self.assertRaisesRegex(RuntimeError,'M1_R42_PRIOR_HASH'):b.humanup_m1_r42_prior(f,r,c)

    def test_actual_capped_warmup_and_one_matched_correction(self):
        # Fabricated response for branch/limit/step accounting, not physics.
        from unittest import mock
        _,r,_,_,seed,a=self.prior();m=r[2];cap=np.asarray(m['caps']);steps=[];forwards=[]
        def data(_):return SimpleNamespace(qpos=np.zeros(30),qvel=np.zeros(29),ctrl=np.zeros(23),qacc=np.zeros(29),time=0.)
        def forward(_,d):
            forwards.append(d.ctrl.copy());d.qacc[:]=seed['qacc']
            # A changed unsaturated hip command provides a synthetic inward response.
            if abs(d.ctrl[1]-seed['ctrl'][1])>1.:d.qacc[20]=0.
        def step(_,d):
            steps.append(d.ctrl.copy());d.qpos[2]+=.0001;d.time+=.001
        def measure(*args,**kwargs):
            return dict(strict=True,finite=True,unknown_active=0,warning_count=0,ground_load=m['bodyweight_n']*.77,
                ground_gap_m=-.00054,guard_gap_m=.036,joint_excess_rad=0.,force_excess_nm=0.,
                command_excess_nm=0.,root_speed=0.,root_angular=0.)
        mj=SimpleNamespace(MjData=data,mj_forward=forward,mj_step=step)
        for corrected in (False,True):
            steps.clear();forwards.clear()
            with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_cpu_measure',side_effect=measure):
                fallen,report=b.humanup_m1_r42_fallen(mj,None,m,seed,a,Path(tmp),corrected=corrected)
                self.assertEqual(len(steps),1);self.assertEqual(report['outcome'],'PASS')
                self.assertTrue(np.all(abs(steps[0])<=cap));self.assertAlmostEqual(fallen['qpos'][2],seed['qpos'][2]+.0001)
                with np.load(Path(tmp)/'source_fallen_reset.npz',allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['qpos'][0],seed['qpos'])
                    np.testing.assert_array_equal(z['qvel'][0],seed['qvel'])
                self.assertLessEqual(len(forwards),48 if corrected else 2)
                if corrected:
                    self.assertEqual(report['selected']['joint'],'left_hip_roll_joint')
                    self.assertGreaterEqual(report['selected']['qacc'][20],seed['qacc'][20]+10.)
                    self.assertAlmostEqual(np.max(abs(np.asarray(report['selected']['raw'])-a)),.08)
                else:np.testing.assert_array_equal(steps[0],seed['ctrl'])

    def test_no_correction_without_predicted_improvement_and_no_step_on_drift(self):
        from unittest import mock
        _,r,_,_,seed,a=self.prior();m=r[2];steps=[]
        def data(_):return SimpleNamespace(qpos=np.zeros(30),qvel=np.zeros(29),ctrl=np.zeros(23),qacc=np.zeros(29),time=0.)
        def forward(_,d):d.qacc[:]=seed['qacc']
        def measure(*args,**kwargs):
            return dict(strict=True,finite=True,unknown_active=0,warning_count=0,ground_load=m['bodyweight_n'],
                ground_gap_m=-.00054,guard_gap_m=.036,root_speed=0.)
        mj=SimpleNamespace(MjData=data,mj_forward=forward,mj_step=lambda *_:steps.append(1))
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_cpu_measure',side_effect=measure):
            fallen,report=b.humanup_m1_r42_fallen(mj,None,m,seed,a,Path(tmp),corrected=True)
            self.assertIsNone(fallen);self.assertEqual(report['physics_substeps'],0);self.assertEqual(steps,[])
            bad={**seed,'qacc':seed['qacc']+1.}
            with self.assertRaisesRegex(RuntimeError,'M1_R42_COLD_REPLAY'):
                b.humanup_m1_r42_fallen(mj,None,m,bad,a,Path(tmp))
            self.assertEqual(steps,[])


class HumanUPM1R43AdmissionTest(unittest.TestCase):
    prior=HumanUPM1R42AdmissionTest.prior
    def retained(self):
        paths,r,c,e,seed,a=self.prior()
        f=os.environ.get('HUMANUP_M1_R42_ARCHIVE')
        if not f:self.skipTest('exact M1-R4-R2 archive required')
        return f,r,c,e,seed,a

    def test_r43_exact_warmup_fork_and_source_treatment(self):
        f,r,c,e,seed,a=self.retained()
        ev,bank,start,anchor,action=b.humanup_m1_r43_prior(f,r,c,e,seed,a)
        self.assertEqual(len(ev['members']),19)
        self.assertEqual(len(start),105)
        self.assertEqual(ev['prior_chatter_peak'],8)
        np.testing.assert_array_equal(anchor,a.astype(np.float32))
        self.assertFalse(np.array_equal(action,anchor))
        m=r[2];effective,treatment=b.humanup_m1_r43_treatment(m)
        self.assertEqual(treatment['indices'],[17,21])
        self.assertEqual([i for i,(x,y) in enumerate(zip(m['kd'],effective['kd'])) if x!=y],[17,21])
        self.assertEqual([effective['kd'][i] for i in (17,21)],[5.,5.])
        self.assertEqual([m['kd'][i] for i in (17,21)],[10.,10.])
        self.assertEqual({k:v for k,v in m.items() if k!='kd'},{k:v for k,v in effective.items() if k!='kd'})
        with tempfile.TemporaryDirectory() as tmp:
            altered=bytearray(Path(f).read_bytes());altered[-10]^=1
            p=Path(tmp)/'changed.tar.gz';p.write_bytes(altered)
            with self.assertRaisesRegex(RuntimeError,'M1_R43_PRIOR_HASH'):b.humanup_m1_r43_prior(p,r,c,e,seed,a)
        with self.assertRaisesRegex(RuntimeError,'M1_R43_SOURCE_GAINS'):
            b.humanup_m1_r43_treatment(effective)

    def test_r43_proxy_and_conditional_cpu_clock(self):
        from unittest import mock
        f,r,c,e,seed,a=self.retained();_,_,start,_,action=b.humanup_m1_r43_prior(f,r,c,e,seed,a)
        m=r[2];eff,_=b.humanup_m1_r43_treatment(m);model=SimpleNamespace(nv=29,opt=SimpleNamespace(timestep=.001),dof_damping=np.zeros(29))
        mj=SimpleNamespace(mj_fullM=lambda _,mass,qM:mass.__setitem__(slice(None),np.diag(np.ones(29)*.004)))
        proxy=b.humanup_m1_damping_proxy(mj,model,SimpleNamespace(qM=None),m,details=True)
        corrected=b.humanup_m1_damping_proxy(mj,model,SimpleNamespace(qM=None),eff,details=True)
        joint='right_shoulder_yaw_joint'
        self.assertAlmostEqual(proxy['actuators'][joint]['dt_damping_over_inertia'],2.5)
        self.assertAlmostEqual(corrected['actuators'][joint]['dt_damping_over_inertia'],1.25)
        clocks=[]
        def data(_):return SimpleNamespace(qpos=np.zeros(30),qvel=np.zeros(29),ctrl=np.zeros(23),qacc=np.zeros(29),time=0.)
        def step(model,d):clocks.append(model.opt.timestep);d.time+=model.opt.timestep
        def measure(*args,**kwargs):return dict(strict=True,finite=True,root_speed=0.,ground_gap_m=0.,joint_excess_rad=0.)
        mj=SimpleNamespace(MjData=data,mj_forward=lambda *_:None,mj_step=step)
        for chatter in (False,True):
            clocks.clear()
            def run(*args):return np.full(23,8 if chatter and model.opt.timestep==.001 else 0)
            with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_cpu_measure',side_effect=measure),mock.patch.object(b.tr,'humanup_m1_chatter_update',side_effect=run):
                report=b.humanup_m1_r43_cpu_clock_probe(mj,model,m,start,action,Path(tmp))
                self.assertFalse(report['admission']);self.assertEqual(report['optimizer_updates'],0)
                self.assertEqual(clocks,[.001]+[.0005]*40 if chatter else [.001]*20)
                self.assertEqual(report['arms'][0]['outcome'],'CHATTER' if chatter else 'PASS')
                self.assertEqual(model.opt.timestep,.001)
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_cpu_measure',side_effect=RuntimeError('mock')):
            with self.assertRaisesRegex(RuntimeError,'mock'):b.humanup_m1_r43_cpu_clock_probe(mj,model,m,start,action,Path(tmp))
            self.assertEqual(model.opt.timestep,.001)

    def test_r43_matched_reset_rejects_before_step(self):
        from unittest import mock
        f,r,c,e,seed,a=self.retained();_,bank,start,anchor,action=b.humanup_m1_r43_prior(f,r,c,e,seed,a)
        changed={**start,'qvel':start['qvel']+1.}
        jax=SimpleNamespace(jit=lambda fn:fn)
        task=SimpleNamespace(reset=lambda _:None,step=mock.Mock())
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_key_bank',return_value=np.zeros((5,2))),mock.patch.object(b,'humanup_m1_state_trace',return_value=changed):
            with self.assertRaisesRegex(RuntimeError,'M1_R43_MATCHED_RESET_DRIFT'):
                b.humanup_m1_r3_probe(jax,np,task,bank,anchor,r[-1],r[2],Path(tmp),r4=True,expected_start=start,expected_c=action)
            task.step.assert_not_called()


class HumanUPM1R5AdmissionTest(unittest.TestCase):
    prior=HumanUPM1R42AdmissionTest.prior
    retained=HumanUPM1R43AdmissionTest.retained
    def archive(self):
        f,r,c,e,seed,a=self.retained()
        v=b.humanup_m1_r43_prior(f,r,c,e,seed,a)
        path=os.environ.get('HUMANUP_M1_R43_ARCHIVE')
        if not path:self.skipTest('exact R43 archive required')
        return path,r,v,b.humanup_m1_r5_prior(path,r,*v)

    def test_archive_and_action_condition(self):
        path,r,v,(ev,w,act)=self.archive()
        self.assertEqual(len(ev['members']),22)
        self.assertEqual(ev['failed_elapsed_ms'],33)
        self.assertEqual(ev['prior_substeps'],193)
        self.assertEqual(ev['prior_full_controls'],9)
        self.assertEqual(act.shape,(2,5,23))
        self.assertTrue(ev['matched_A_C_pass'])
        with tempfile.TemporaryDirectory() as tmp:
            data=bytearray(Path(path).read_bytes());data[-10]^=1
            p=Path(tmp)/'tampered.tar.gz';p.write_bytes(data)
            with self.assertRaisesRegex(RuntimeError,'M1_R5_PRIOR_HASH'):b.humanup_m1_r5_prior(p,r,*v)

    def test_failure_classification_from_actual_evidence(self):
        _,_,_,(_,w,_)=self.archive()
        end={k:v[-1].copy() for k,v in w.items()}
        technical,terminal=b.humanup_m1_r5_outcome(end,b.HUMANUP_M1_R2_GATES)
        self.assertFalse(technical)
        np.testing.assert_array_equal(terminal,[0,0,1,0,0])
        for field,value in (('w_valid',False),('w_unknown',1),('w_no_external',False),
                ('w_force_excess',.1),('w_command_excess',.1),('chatter_peak',8),('w_root_speed',np.nan),
                ('substeps',0),('truncation',True),('w_joint_excess',0.)):
            altered={k:v.copy() for k,v in end.items()};altered[field][2]=value
            self.assertTrue(b.humanup_m1_r5_outcome(altered,b.HUMANUP_M1_R2_GATES)[0],field)

    def test_lane_clock_and_partial_terminal(self):
        _,_,_,(_,w,_)=self.archive()
        def state(t):
            return SimpleNamespace(data=SimpleNamespace(time=w['time'][t].copy()),done=w['done'][t],
                info=dict(steps=w['steps'][t],m1_tick=w['steps'][t],m1_physical_fault=w['physical_fault'][t],
                m1_source_fault=w['source_fault'][t],truncation=w['truncation'][t],
                m1_timeout=w['timeout'][t],m1_substeps=w['substeps'][t]))
        s=state(2)
        self.assertTrue(b.humanup_m1_clock(s,np.full(5,2),previous_time=w['time'][1]))
        s.data.time[2]=.04
        self.assertFalse(b.humanup_m1_clock(s,np.full(5,2),previous_time=w['time'][1]))
        # Mixed per-lane clocks after a real terminal reset.
        s=state(2);s.data.time[2]=0.
        s.done=s.done.copy();s.done[2]=0.
        for k in s.info:s.info[k]=s.info[k].copy();s.info[k][2]=0
        self.assertTrue(b.humanup_m1_clock(s,np.array([2,2,0,2,2])))

    def test_lane_merge_and_gae_no_leak(self):
        tree=SimpleNamespace(tree_map=lambda f,a,b:{k:f(a[k],b[k]) for k in a},
            tree_leaves=lambda t:list(t.values()))
        jax=SimpleNamespace(tree_util=tree)
        a=dict(data=np.zeros((5,3)),history=np.zeros((5,4)),static=np.array(42))
        c=dict(data=np.arange(15).reshape(5,3),history=np.ones((5,4)),static=np.array(42))
        mask=np.array([False,False,True,False,False])
        merged=b.humanup_m1_r5_merge_reset(jax,np,a,c,mask)
        self.assertTrue(b.humanup_m1_r5_verify_reset(jax,a,c,merged,mask))
        np.testing.assert_array_equal(merged['data'][2],a['data'][2])
        np.testing.assert_array_equal(merged['history'][~mask],c['history'][~mask])
        merged['data'][0,0]=999
        self.assertFalse(b.humanup_m1_r5_verify_reset(jax,a,c,merged,mask))
        r=np.array([[0.,0.],[0.,-10.],[1.,100.]],np.float32)
        v=np.ones_like(r)*2;nv=np.ones_like(r)*3
        done=np.array([[0,0],[0,1],[0,0]],bool);timeouts=np.zeros_like(done)
        ret,adv,unscaled=b.rt.humanup_m1_gae(np,r,v,nv,done,timeouts,np.ones_like(done))
        self.assertAlmostEqual(float(ret[1,1]),-10.)
        # Changing reset episode reward cannot change the preceding failure advantage.
        r[-1,1]=999.
        _,_,changed=b.rt.humanup_m1_gae(np,r,v,nv,done,timeouts,np.ones_like(done))
        np.testing.assert_array_equal(changed[:2,1],unscaled[:2,1])

    def test_mock_contrast_exact_legs_only(self):
        from unittest import mock
        _,r,v,(_,ref,actions)=self.archive()
        bank=v[1];rec=r[2];called=[]
        def state_at(t,w,sub=None):
            return SimpleNamespace(data=SimpleNamespace(time=w['time']),done=w['done'],trace=w,
                info=dict(steps=w['steps'],m1_tick=w['steps'],m1_index=np.arange(5),
                    m1_physical_fault=w['physical_fault'],m1_source_fault=w['source_fault'],
                    truncation=w['truncation'],m1_timeout=w['timeout'],m1_substeps=w['substeps'],m1_diagnostic=sub))
        initial={k:x[0].copy() for k,x in ref.items()}
        def step(state,raw):
            called.append(raw.copy());t=len(called)
            w={k:x[t].copy() for k,x in ref.items()}
            # Synthetic hybrid response, not actual native physics.
            w['raw_action']=raw.copy()
            n=w['substeps'];valid=np.arange(20)[None,:]<n[:,None]
            sub={k:np.repeat(w[k][:,None,...],20,axis=1) for k in ('qpos','qvel','ctrl','time')}
            sub['time']=state.data.time[:,None]+np.minimum(np.arange(1,21)[None,:],n[:,None])*.001
            sub['time'][:,-1]=w['time']
            for i in range(5):sub['time'][i,n[i]-1]=w['time'][i]
            sub['valid_step']=valid;sub['physical_stop']=w['physical_fault'][:,None]&(np.arange(20)[None,:]>=n[:,None]-1)
            return state_at(t,w,sub)
        task=SimpleNamespace(reset=lambda _:state_at(0,initial),step=step)
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_state_trace',side_effect=lambda s:s.trace):
            res=b.humanup_m1_r5_contrast(SimpleNamespace(jit=lambda f:f),np,task,np.zeros((5,2)),bank,ref,actions,rec,Path(tmp))
        self.assertEqual(res['status'],'REVIEW_CONTRAST')
        self.assertEqual(res['actual_mjx_substeps'],193)
        x=np.stack(called)
        np.testing.assert_array_equal(x[:,3,:12],actions[:,0,:12])
        np.testing.assert_array_equal(x[:,3,12:],actions[:,2,12:])
        np.testing.assert_array_equal(x[:,[0,1,2,4]],actions[:,[0,1,2,4]])


    def test_mock_two_unroll_collector_preserves_survivors_and_terminal(self):
        # No physics or actual gradients: execute collector, actual NumPy GAE,
        # and verify reset/elapsed/action and 32-control boundary wiring.
        from unittest import mock
        from dataclasses import dataclass,replace
        _,r,v,(_,ref,_)=self.archive();bank=v[1];anchor=v[3]
        @dataclass
        class State:
            data:dict
            info:dict
            obs:object
            done:object
            reward:object
            trace:dict
            def replace(self,**kw):return replace(self,**kw)
        @dataclass
        class Data:
            qpos:object
            qvel:object
            ctrl:object
            time:object
        def map_tree(fn,a,c):
            if isinstance(a,dict):return {k:map_tree(fn,a[k],c[k]) for k in a}
            if isinstance(a,(State,Data)):return type(a)(**{k:map_tree(fn,x,getattr(c,k)) for k,x in vars(a).items()})
            return fn(a,c)
        def leaves(a):
            if isinstance(a,(State,Data)):a=vars(a)
            return [x for v in a.values() for x in leaves(v)] if isinstance(a,dict) else [a]
        tree=SimpleNamespace(tree_map=map_tree,tree_leaves=leaves)
        start={k:x[0].copy() for k,x in ref.items()}
        def make(w):
            return State(Data(**{k:w[k] for k in ('qpos','qvel','ctrl','time')}),
                dict(steps=w['steps'],m1_tick=w['steps'],m1_index=np.arange(5),m1_physical_fault=w['physical_fault'],
                    m1_source_fault=w['source_fault'],truncation=w['truncation'],m1_timeout=w['timeout'],
                    m1_substeps=w['substeps'],m1_regularization=w['regularization']),w['obs'],w['done'],w['reward'],w)
        calls=[]
        def step(st,raw):
            calls.append((st.info['steps'].copy(),st.data.time.copy()))
            w={k:x.copy() for k,x in st.trace.items()};ticks=st.info['steps']+1
            fault=np.zeros(5,bool)
            if len(calls)==2:fault[2]=True
            n=np.where(fault,13,20)
            w.update(steps=ticks,physical_fault=fault,source_fault=np.zeros(5,bool),done=fault.astype(np.float32),
                timeout=np.zeros(5,bool),truncation=np.zeros(5,bool),w_fault=fault,w_joint_excess=np.where(fault,.00057,0.),
                substeps=n,time=st.data.time+n*.001,raw_action=raw.copy())
            w['qpos'][:,0]+=np.float32(.0001)
            w['obs'][:,0]+=np.float32(.001)
            w['reward']=np.where(fault,-10.,.01).astype(np.float32)
            for k in b.tr.HUMANUP_M1_WEIGHTS:w['weighted_'+k]=np.zeros(5,np.float32)
            w['weighted_termination']=w['reward'].copy()
            return make(w)
        params={k:np.ones(23,np.float32) for k in ('actor','critic','std','history','priv')}
        grad_calls=[]
        def value_and_grad(fn):
            def go(p):
                grad_calls.append(1);first=len(grad_calls)==1
                g={k:np.ones_like(x) if (k in ('actor','critic','std') if first else k=='history') else np.zeros_like(x)
                   for k,x in p.items()}
                return fn(p),g
            return go
        jax=SimpleNamespace(jit=lambda f:f,tree_util=tree,value_and_grad=value_and_grad,
            random=SimpleNamespace(PRNGKey=lambda s:s,split=lambda k:(k+1,k+2),normal=lambda _,shape,dtype:np.zeros(shape,dtype)))
        def actor(jax,jp,params,obs,**kw):
            return np.zeros((len(obs),23),np.float32),np.ones(len(obs),np.float32),None,None
        task=SimpleNamespace(reset=lambda _:make(start),step=step)
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(b,'humanup_m1_state_trace',side_effect=lambda s:s.trace),              mock.patch.object(b.rt,'humanup_m1_rma_init',return_value=params),              mock.patch.object(b.rt,'humanup_m1_rma_apply',side_effect=actor),              mock.patch.object(b.rt,'humanup_m1_rma_losses',return_value=(np.float32(0),np.float32(0),{})):
            report=b.humanup_m1_native_rollout(jax,np,task,np.zeros((5,2)),bank,Path(tmp),anchor=anchor,lane_local=True)
            self.assertEqual(report['status'],'REVIEW_ROLLOUT')
            self.assertEqual(report['accepted_controls'],320);self.assertEqual(report['accepted_terminal_controls'],1)
            self.assertEqual(report['actual_mjx_substeps'],6393);self.assertEqual(report['reset_count'],1)
            self.assertEqual(report['unroll_lengths'],[32,32]);self.assertEqual(report['optimizer_updates'],0)
            self.assertEqual(len(grad_calls),2)
            with np.load(Path(tmp)/'learner_batch.npz',allow_pickle=False) as z:
                self.assertTrue(z['done'][1,2]);self.assertFalse(z['timeout'][1,2])
                self.assertEqual(z['actual_substeps'][1,2],13);self.assertEqual(z['next_value'][1,2],0.)
                self.assertAlmostEqual(z['returns'][1,2],-10.)
                self.assertEqual(z['episode_id'][2,2],1)
                self.assertTrue(z['valid'].all())
            # lane2 only reset; control 33 preserves real live clock of every lane.
            np.testing.assert_array_equal(calls[2][0],[2,2,0,2,2])
            np.testing.assert_array_equal(calls[32][0],[32,32,30,32,32])
            with np.load(Path(tmp)/'lifecycle.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['reset'][1],[False,False,True,False,False])
                np.testing.assert_allclose(z['post_time'][1],[.04,.04,.033,.04,.04])
                np.testing.assert_allclose(z['next_time'][1],[.04,.04,0.,.04,.04])


class HumanUPM1PPOP1Test(unittest.TestCase):
    """Targeted offline tests for M1-PPO-P1 Source-Conditioned PPORMA (no native sim/GPU)."""

    @staticmethod
    def _fake_jax():
        from dataclasses import dataclass, replace
        def tree_map(fn,*trees):
            a=trees[0]
            if isinstance(a,dict):return {k:tree_map(fn,*[t[k] for t in trees]) for k in a}
            if isinstance(a,tuple):return tuple(tree_map(fn,*[t[i] for t in trees]) for i in range(len(a)))
            if isinstance(a,list):return [tree_map(fn,*[t[i] for t in trees]) for i in range(len(a))]
            if hasattr(a,'__dataclass_fields__'):
                return type(a)(**{k:tree_map(fn,*[getattr(t,k) for t in trees]) for k in a.__dataclass_fields__})
            return fn(*trees)
        def tree_leaves(a):
            if isinstance(a,dict):return [x for k in sorted(a) for x in tree_leaves(a[k])]
            if isinstance(a,(tuple,list)):return [x for v in a for x in tree_leaves(v)]
            if hasattr(a,'__dataclass_fields__'):return [x for k in a.__dataclass_fields__ for x in tree_leaves(getattr(a,k))]
            return [a]
        def scan(fn,init,xs,length=None):
            carry=init;outs=[]
            n=length if xs is None else len(xs)
            for i in range(n):
                x=None if xs is None else xs[i]
                carry,y=fn(carry,x)
                outs.append(y)
            if outs and outs[0] is not None:
                stacked=tree_map(lambda *vs:np.stack(vs,axis=0),*outs)
            else:
                stacked=None
            return carry,stacked
        def split(key,num=2):
            base=int(np.asarray(key).flat[0])
            return tuple(np.array([(base*31+i+1)%1000000007],np.int32) for i in range(num))
        def normal(key,shape,dtype=np.float32):
            rng=np.random.default_rng(int(np.asarray(key).flat[0]))
            return rng.standard_normal(shape).astype(dtype)
        def randint(key,shape,lo,hi,dtype=np.int32):
            rng=np.random.default_rng(int(np.asarray(key).flat[0]))
            return rng.integers(lo,hi,size=shape,dtype=dtype)
        def permutation(key,n):
            rng=np.random.default_rng(int(np.asarray(key).flat[0]))
            return rng.permutation(n).astype(np.int32)
        return SimpleNamespace(
            jit=lambda f:f,
            lax=SimpleNamespace(scan=scan,stop_gradient=lambda x:x),
            tree_util=SimpleNamespace(tree_map=tree_map,tree_leaves=tree_leaves),
            random=SimpleNamespace(PRNGKey=lambda s:np.array([s],np.int32),split=split,
                normal=normal,randint=randint,permutation=permutation))

    def test_r5_prior_archive_and_tamper(self):
        p=os.environ.get('HUMANUP_M1_R5_ARCHIVE')
        if not p:self.skipTest('exact M1-R5 archive required')
        ev,bank,anchor,treatment,model,source,plan=b.humanup_m1_ppo_p1_prior(p)
        self.assertEqual(ev['plan_sha256'],b.HUMANUP_M1_PPO_P1_R5_DIGEST)
        self.assertEqual(ev['status'],'GO_REVIEW_PPORMA_TRAINING_PLAN')
        self.assertEqual(ev['optimizer_updates'],0)
        self.assertEqual(ev['file_count'],25);self.assertEqual(ev['npz_count'],10)
        self.assertEqual(bank['qpos'].shape,(5,30))
        self.assertEqual(anchor.shape,(23,))
        self.assertEqual([treatment['effective_kd'][i] for i in treatment['indices']],[5.0,5.0])
        self.assertEqual(plan['source'],b.HUMANUP_M1_PPO_P1_PARENT)
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp,'bad.tar.gz');bad.write_bytes(b'x'*b.HUMANUP_M1_PPO_P1_R5_SIZE)
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P1_R5_HASH'):
                b.humanup_m1_ppo_p1_prior(bad)

    def test_adam_ownership_clipping_and_adaptive_lr(self):
        jax=self._fake_jax()
        params=dict(actor=(dict(w=np.ones((2,2),np.float32),b=np.zeros(2,np.float32)),),
            critic=(dict(w=np.ones((2,1),np.float32),b=np.zeros(1,np.float32)),),
            priv=(dict(w=np.ones((2,2),np.float32),b=np.zeros(2,np.float32)),),
            history=(dict(w=np.full((2,2),3.,np.float32),b=np.ones(2,np.float32)),),
            std=np.ones(23,np.float32))
        grads=jax.tree_util.tree_map(lambda x:np.full_like(x,2.0),params)
        ppo_opt=b.rt.humanup_m1_adam_init(jax,np,params,b.rt.HUMANUP_M1_PPO_GROUPS,2e-4)
        hist_opt=b.rt.humanup_m1_adam_init(jax,np,params,b.rt.HUMANUP_M1_HIST_GROUPS,2e-4)
        p2,ppo_opt2,gn=b.rt.humanup_m1_adam_step(jax,np,params,grads,ppo_opt,b.rt.HUMANUP_M1_PPO_GROUPS,max_grad_norm=1.0)
        self.assertEqual(int(ppo_opt2['step']),1)
        self.assertGreater(float(gn),1.0)
        # History untouched bit-exact by PPO step; PPO groups changed.
        np.testing.assert_array_equal(p2['history'][0]['w'],params['history'][0]['w'])
        self.assertFalse(np.array_equal(p2['actor'][0]['w'],params['actor'][0]['w']))
        self.assertFalse(np.array_equal(p2['std'],params['std']))
        # History step mutates ONLY history.
        p3,hist_opt2,_=b.rt.humanup_m1_adam_step(jax,np,p2,grads,hist_opt,b.rt.HUMANUP_M1_HIST_GROUPS,max_grad_norm=1.0)
        self.assertEqual(int(hist_opt2['step']),1)
        np.testing.assert_array_equal(p3['actor'][0]['w'],p2['actor'][0]['w'])
        np.testing.assert_array_equal(p3['std'],p2['std'])
        self.assertFalse(np.array_equal(p3['history'][0]['w'],p2['history'][0]['w']))
        # Adaptive KL LR schedule (ppo_rma.py:277-280)
        self.assertAlmostEqual(float(b.rt.humanup_m1_adaptive_lr(np,np.float32(2e-4),np.float32(.02),.008)),2e-4/1.5,places=7)
        self.assertAlmostEqual(float(b.rt.humanup_m1_adaptive_lr(np,np.float32(2e-4),np.float32(.002),.008)),2e-4*1.5,places=7)
        self.assertAlmostEqual(float(b.rt.humanup_m1_adaptive_lr(np,np.float32(2e-4),np.float32(.008),.008)),2e-4,places=7)
        self.assertAlmostEqual(float(b.rt.humanup_m1_adaptive_lr(np,np.float32(2e-4),np.float32(0.),.008)),2e-4,places=7)
        self.assertAlmostEqual(float(b.rt.humanup_m1_adaptive_lr(np,np.float32(1.2e-5),np.float32(.05),.008)),1e-5,places=7)
        self.assertAlmostEqual(float(b.rt.humanup_m1_adaptive_lr(np,np.float32(9e-3),np.float32(.001),.008)),1e-2,places=7)

    def test_microbatch_grad_matches_full_minibatch(self):
        from unittest import mock
        jax=self._fake_jax()
        # Analytic quadratic surrogate so we can verify exact gradient accumulation without JAX runtime.
        def fake_vag(fn,has_aux=False):
            def go(p,idx):
                val,aux=fn(p,idx)
                # Analytic grad of mean((p['actor'] - x)^2) / mean((p['history'] - x)^2)
                g={k:np.full_like(v,float(np.mean(idx))*0.01) for k,v in p.items()}
                return (val,aux),g
            return go
        jax.value_and_grad=fake_vag
        params=dict(actor=np.ones(4,np.float32),critic=np.ones(4,np.float32),
            priv=np.ones(4,np.float32),history=np.ones(4,np.float32),std=np.ones(23,np.float32))
        flat=dict(obs=np.arange(16,dtype=np.float32)[:,None])
        def fake_loss(jx,jp,p,sub,c):
            m=float(np.mean(sub['obs']))
            parts=dict(surrogate=np.float32(m),value=np.float32(2*m),entropy=np.float32(-m),
                priv=np.float32(.5*m),hist=np.float32(.25*m),kl=np.float32(.01*m),priv_coef=np.float32(0.))
            return np.float32(3*m),np.float32(.25*m),parts
        idx=np.arange(16,dtype=np.int32)
        with mock.patch.object(b.rt,'humanup_m1_rma_losses',side_effect=fake_loss):
            l1,p1,g1=b.rt.humanup_m1_rma_minibatch_grad(jax,np,params,flat,idx,0,mode='ppo',microbatches=1)
            l4,p4,g4=b.rt.humanup_m1_rma_minibatch_grad(jax,np,params,flat,idx,0,mode='ppo',microbatches=4)
            np.testing.assert_allclose(l1,l4,atol=1e-6)
            for k in p1:np.testing.assert_allclose(p1[k],p4[k],atol=1e-6)
            for k in g1:np.testing.assert_allclose(g1[k],g4[k],atol=1e-6)

    def test_ppo_and_dagger_schedule_and_counter_accounting(self):
        from unittest import mock
        jax=self._fake_jax()
        params=dict(actor=np.ones(4,np.float32),critic=np.ones(4,np.float32),
            priv=np.ones(4,np.float32),history=np.ones(4,np.float32),std=np.ones(23,np.float32))
        ppo_opt=b.rt.humanup_m1_adam_init(jax,np,params,b.rt.HUMANUP_M1_PPO_GROUPS,2e-4)
        hist_opt=b.rt.humanup_m1_adam_init(jax,np,params,b.rt.HUMANUP_M1_HIST_GROUPS,2e-4)
        flat=dict(obs=np.zeros((16,868),np.float32))
        def fake_mb(jx,jp,p,fb,idx,c,*,mode,microbatches):
            g={k:np.full_like(v,0.1 if (k!='history' if mode=='ppo' else k=='history') else 0.) for k,v in p.items()}
            parts=dict(surrogate=np.float32(.1),value=np.float32(.2),entropy=np.float32(1.),
                priv=np.float32(.3),hist=np.float32(.4),kl=np.float32(.008),priv_coef=np.float32(0.))
            return np.float32(.3 if mode=='ppo' else .4),parts,g
        counter=np.int32(0);ppo_tot=0;hist_tot=0
        with mock.patch.object(b.rt,'humanup_m1_rma_minibatch_grad',side_effect=fake_mb):
            for u in range(20):
                k=jax.random.PRNGKey(u+1)
                params,ppo_opt,counter,pm=b.rt.humanup_m1_ppo_update(
                    jax,np,params,ppo_opt,flat,k,counter,epochs=5,minibatches=4,microbatches=1)
                ppo_tot+=int(pm['updates'])
                if u%b.rt.HUMANUP_M1_PPO_DAGGER_FREQ==0:
                    params,hist_opt,counter,hm=b.rt.humanup_m1_dagger_update(
                        jax,np,params,hist_opt,flat,k,counter,epochs=5,minibatches=4,microbatches=1)
                    hist_tot+=int(hm['updates'])
        self.assertEqual(ppo_tot,400);self.assertEqual(hist_tot,20)
        self.assertEqual(int(ppo_opt['step']),400);self.assertEqual(int(hist_opt['step']),20)
        self.assertEqual(int(counter),21)

    def test_two_template_merge_and_continuous_collector(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,z):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,z+.2],np.float32),
                up=np.asarray(1. if idx==4 else 0.,np.float32),
                foot_load=np.asarray([160.,160.] if idx==4 else [0.,0.],np.float32),
                other_load=np.asarray(0. if idx==4 else 300.,np.float32),bw=np.asarray(327.,np.float32))
            return State(Data(np.full(30,z,np.float32),np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_chatter_peak=np.int32(0),m1_regularization=np.float32(1.),
                    m1_last_torque=np.zeros(23,np.float32),m1_witness=w))
        f_tpl=make_tpl(0,.06);s_tpl=make_tpl(4,.78)
        n_envs=8;r_len=4
        is_s=np.arange(n_envs)<2
        init_env=jax.tree_util.tree_map(
            lambda f,s:np.where(is_s.reshape((n_envs,)+(1,)*f.ndim),
                np.broadcast_to(s[None],(n_envs,)+s.shape),np.broadcast_to(f[None],(n_envs,)+f.shape)),
            f_tpl,s_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':np.where(is_s,4,0).astype(np.int32)})
        step_counter=[0]
        def step(st,raw):
            step_counter[0]+=1
            ticks=st.info['m1_tick']+1
            fault=np.zeros(n_envs,bool)
            if step_counter[0]==2:fault[3]=True  # Lane 3 fails on step 2 (fallen stratum)
            n=np.where(fault,12,20).astype(np.int32)
            w=dict(st.info['m1_witness'])
            w['joint_excess']=np.where(fault,.001,0.).astype(np.float32)
            d=Data(st.data.qpos+.001,st.data.qvel,st.data.ctrl,st.data.time+n*.001)
            info={**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':n,
                'm1_physical_fault':fault,'m1_source_fault':np.zeros(n_envs,bool),
                'truncation':np.zeros(n_envs,np.float32),'m1_witness':w}
            rew=np.where(fault,-10.,.1).astype(np.float32)
            return State(d,st.obs+.001,rew,fault.astype(np.float32),info)
        task=SimpleNamespace(step=step)
        anchor=np.zeros(23,np.float32)
        params=dict(std=np.ones(23,np.float32))
        cstate=dict(env_state=init_env,obs_norm=np.zeros((n_envs,868),np.float32),
            norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=np.float32(1.),
            reg_scale=np.float32(1.),term_heights=np.zeros(n_envs,np.float32),
            control_counter=np.int32(0),episode_ticks=np.zeros(n_envs,np.int32),rng_key=jax.random.PRNGKey(7))
        def fake_apply(jx,jp,p,o,uh):
            return np.zeros((len(o),23),np.float32),np.ones(len(o),np.float32),None,None
        collector=b.rt.humanup_m1_production_collector(jax,np,task,f_tpl,s_tpl,anchor,b.HUMANUP_M1_R2_GATES,
            num_envs=n_envs,rollout_len=r_len)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_apply):
            c1,ro1,tel1=collector(cstate,params,np.asarray(True))
            # After unroll 1 (4 steps): lane 3 failed at step 2 -> reset -> now at tick 2; survivors at tick 4!
            np.testing.assert_array_equal(c1['episode_ticks'],[4,4,4,2,4,4,4,4])
            self.assertFalse(bool(np.any(tel1['technical'])))
            # Unroll 2 continues WITHOUT blanket reset!
            c2,ro2,tel2=collector(c1,params,np.asarray(False))
            np.testing.assert_array_equal(c2['episode_ticks'],[8,8,8,6,8,8,8,8])
            self.assertEqual(int(c2['control_counter']),8)
        summary=b.humanup_m1_summarize_unroll(tel1,np.ones((r_len,n_envs),np.float32),0,1.0,n_envs,r_len)
        self.assertEqual(summary['fallen']['done'],1)
        self.assertEqual(summary['standing']['done'],0)
        self.assertEqual(summary['fallen']['transitions']+summary['standing']['transitions'],n_envs*r_len)

    def test_atomic_checkpoint_collision_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec=b.humanup_m1_save_checkpoint(tmp,'cp1_0160_1310720.npz',dict(a=np.arange(5,dtype=np.float32)))
            self.assertEqual(len(rec['sha256']),64)
            old_bytes=(Path(tmp)/'cp1_0160_1310720.npz').read_bytes()
            with self.assertRaises(FileExistsError):
                b.humanup_m1_save_checkpoint(tmp,'cp1_0160_1310720.npz',dict(a=np.zeros(5,dtype=np.float32)))
            self.assertEqual((Path(tmp)/'cp1_0160_1310720.npz').read_bytes(),old_bytes)

    def test_preflight_archive_authentication_and_tamper(self):
        import io, tarfile
        with tempfile.TemporaryDirectory() as tmp:
            def make_archive(name,*,opt_updates=0,status='GO_REVIEW_M1_PPO_P1_TRAINING',unchanged=True):
                plan=dict(schema='IARL_HUMANUP_M1_PPO_P1_PREFLIGHT_1',source='abc',
                    prior_m1_r5=dict(archive=dict(sha256='r5sha')))
                plan_b=b.rt.canonical(plan);plan_sha=b.rt.sha(plan_b)
                model_b=b'{"m":1}';src_b=b'{"s":1}'
                rep=dict(valid=True,finite=True,params_unchanged=unchanged,optimizer_updates=opt_updates,
                    technical_fault=False,num_envs=8192,rollout_len=32,sps=1000.,unroll_wall_s=262.,estimated_20_unroll_s=5000.)
                comp=dict(status=status,plan_sha256=plan_sha,optimizer_updates=opt_updates,training_authorized=False)
                p=Path(tmp)/name;slot='iarl_humanup_m1_ppo_p1_check_'+plan_sha
                with tarfile.open(p,'w:gz') as tf:
                    for fn,raw in (('plan.json',plan_b),('model.json',model_b),('source_contract.json',src_b),
                                   ('preflight_report.json',b.rt.canonical(rep)),('complete.json',b.rt.canonical(comp))):
                        ti=tarfile.TarInfo(slot+'/'+fn);ti.size=len(raw);tf.addfile(ti,io.BytesIO(raw))
                return p,b.rt.sha(model_b),b.rt.sha(src_b)
            ok,msha,ssha=make_archive('ok.tar.gz')
            ev=b.humanup_m1_ppo_p1_preflight_prior(ok,'r5sha',msha,ssha)
            self.assertEqual(ev['optimizer_updates'],0)
            bad1,_,_=make_archive('bad1.tar.gz',opt_updates=1)
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P1_PREFLIGHT_CONTRACT'):
                b.humanup_m1_ppo_p1_preflight_prior(bad1,'r5sha',msha,ssha)
            bad2,_,_=make_archive('bad2.tar.gz',status='HOLD_PREFLIGHT_GRADIENT')
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P1_PREFLIGHT_CONTRACT'):
                b.humanup_m1_ppo_p1_preflight_prior(bad2,'r5sha',msha,ssha)
            bad3,_,_=make_archive('bad3.tar.gz',unchanged=False)
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P1_PREFLIGHT_CONTRACT'):
                b.humanup_m1_ppo_p1_preflight_prior(bad3,'r5sha',msha,ssha)

    def test_evaluate_policy_strict_unsupported_getup(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        @dataclass
        class State:
            obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def tpl(z,up,fl,ol):
            obs=np.zeros(868,np.float32);obs[3]=0. if up>.9 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,z+.2],np.float32),
                up=np.asarray(up,np.float32),foot_load=np.asarray(fl,np.float32),
                other_load=np.asarray(ol,np.float32),bw=np.asarray(327.,np.float32))
            return State(obs,np.float32(0.),np.float32(0.),
                dict(truncation=np.float32(0.),m1_physical_fault=np.asarray(False),
                     m1_source_fault=np.asarray(False),m1_witness=w))
        f_tpl=tpl(.06,0.,[0.,0.],300.);s_tpl=tpl(.78,1.,[160.,160.],0.)
        def step(st,raw):
            # Lane 0 (fallen det) stands up; lane 1 (fallen stoch 0) stays down; lanes 2..3 (standing) stay upright.
            n=len(st.done)
            w=dict(st.info['m1_witness'])
            rz=w['root_height'].copy();up=w['up'].copy()
            fl=w['foot_load'].copy();ol=w['other_load'].copy()
            rz[0]=.72;up[0]=.98;fl[0]=[160.,160.];ol[0]=0.
            w.update(root_height=rz,up=up,foot_load=fl,other_load=ol)
            return State(st.obs,np.ones(n,np.float32),np.zeros(n,np.float32),{**st.info,'m1_witness':w})
        task=SimpleNamespace(step=step)
        params=dict(std=np.ones(23,np.float32))
        def fake_apply(jx,jp,p,o,uh):
            return np.zeros((len(o),23),np.float32),np.zeros(len(o),np.float32),None,None
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_apply):
            res=b.rt.humanup_m1_evaluate_policy(jax,np,task,f_tpl,s_tpl,np.zeros(23,np.float32),
                params,np.zeros(868,np.float32),np.ones(868,np.float32),b.HUMANUP_M1_R2_GATES,
                horizon=30,num_stochastic=1)
        self.assertTrue(res['privileged']['fallen_det']['unsupported_fallen_to_standing'])
        self.assertEqual(res['privileged']['fallen_stoch']['unsupported_getup_count'],0)
        self.assertTrue(res['privileged']['standing_det']['standing_retained'])
        self.assertEqual(res['privileged']['standing_stoch']['standing_retained_count'],1)


class HumanUPM1PPOP2Test(unittest.TestCase):
    """Targeted offline tests for M1-PPO-P2 CP4 warm-start & posture-decoupled exploration."""

    @staticmethod
    def _fake_jax():
        jax=HumanUPM1PPOP1Test._fake_jax()
        def uniform(key,shape,minval=-1.,maxval=1.,dtype=np.float32):
            rng=np.random.default_rng(int(np.asarray(key).flat[0]))
            return rng.uniform(minval,maxval,size=shape).astype(dtype)
        jax.random.uniform=uniform
        return jax

    def test_p1_run_prior_and_cp4_loader_real_archive_and_tamper(self):
        p=os.environ.get('HUMANUP_M1_P1_RUN_ARCHIVE')
        if not p:self.skipTest('exact M1-PPO-P1 run archive required')
        jax=self._fake_jax()
        ev,cp4,csr,bank,treatment,model,source,plan=b.humanup_m1_ppo_p2_prior(p)
        self.assertEqual(ev['plan_sha256'],b.HUMANUP_M1_PPO_P2_P1_RUN_DIGEST)
        self.assertEqual(ev['cp4_sha256'],b.HUMANUP_M1_PPO_P2_CP4_SHA)
        self.assertEqual(ev['cp4_param_sha256'],b.HUMANUP_M1_PPO_P2_CP4_PARAM_SHA)
        self.assertEqual(ev['collector_snapshot_sha256'],b.HUMANUP_M1_PPO_P2_CSR_SHA)
        self.assertFalse(ev['scientific_recovery'])
        st=b.humanup_m1_ppo_p2_load_cp4(cp4,csr,jax,np)
        self.assertEqual(st['param_sha256'],b.HUMANUP_M1_PPO_P2_CP4_PARAM_SHA)
        self.assertEqual(int(st['ppo_opt']['step']),400)
        self.assertEqual(int(st['hist_opt']['step']),20)
        self.assertEqual(int(st['control_counter']),640)
        self.assertEqual(int(st['rma_counter']),21)
        self.assertEqual(st['global_iter_start'],20)
        self.assertEqual(float(st['norm_count']),5251073.0)
        self.assertAlmostEqual(float(st['ppo_opt']['lr']),3.8443366e-4,places=8)
        self.assertAlmostEqual(float(st['hist_opt']['lr']),2e-4,places=8)
        self.assertAlmostEqual(float(np.mean(st['params']['std'])),1.0367163,places=5)
        self.assertEqual(st['term_heights'].shape,(8192,))
        # Tamper: corrupt weight -> param SHA mismatch
        bad_cp4={k:v.copy() for k,v in cp4.items()}
        bad_cp4['params__std'][0]+=np.float32(1e-3)
        with self.assertRaisesRegex(RuntimeError,'M1_PPO_P2_CP4_PARAM_HASH'):
            b.humanup_m1_ppo_p2_load_cp4(bad_cp4,csr,jax,np)
        # Tamper: NaN rejected before param digest
        bad_nan={k:v.copy() for k,v in cp4.items()}
        bad_nan['params__std'][0]=np.float32(np.nan)
        with self.assertRaisesRegex(RuntimeError,'M1_UNFLATTEN_FINITE'):
            b.humanup_m1_ppo_p2_load_cp4(bad_nan,csr,jax,np)
        # Tamper: extra unexpected key rejected
        bad_extra={**cp4,'params__rogue':np.zeros(1,np.float32)}
        with self.assertRaisesRegex(RuntimeError,'M1_UNFLATTEN_EXTRA'):
            b.humanup_m1_ppo_p2_load_cp4(bad_extra,csr,jax,np)
        # Tamper: csr counter drift rejected
        bad_csr={k:v.copy() for k,v in csr.items()};bad_csr['control_counter']=np.int32(641)
        with self.assertRaisesRegex(RuntimeError,'M1_PPO_P2_CSR_PARITY'):
            b.humanup_m1_ppo_p2_load_cp4(cp4,bad_csr,jax,np)

    def test_p2_schedule_and_resume_global_iteration_accounting(self):
        expected=[.15]*2+[.20]*3+[.25]*15
        for u,exp in enumerate(expected):
            f_s,s_s,ph=b.rt.humanup_m1_p2_std_scales(u)
            self.assertEqual(f_s,exp);self.assertEqual(s_s,.25)
        with self.assertRaises(ValueError):b.rt.humanup_m1_p2_std_scales(-1)
        with self.assertRaises(ValueError):b.rt.humanup_m1_p2_std_scales(20)
        # Global iterations 20..39: only global 20 triggers DAgger; cumulative 800 PPO / 40 hist / 840 total / rma 42.
        global_iters=[20+u for u in range(20)]
        dagger_iters=[g for g in global_iters if g%b.rt.HUMANUP_M1_PPO_DAGGER_FREQ==0]
        self.assertEqual(dagger_iters,[20])
        ppo_cum=400+20*5*4;hist_cum=20+len(dagger_iters)*5*4;rma_end=21+20+len(dagger_iters)
        self.assertEqual((ppo_cum,hist_cum,ppo_cum+hist_cum,rma_end),(800,40,840,42))
        self.assertEqual(5251073+20*32*8192,10493953)

    def test_p2_decoupled_conditioning_mean_parity_and_alpha_std(self):
        anchor=np.linspace(-.5,.5,23,dtype=np.float32)
        src_mean=np.linspace(.2,-.3,23,dtype=np.float32)[None,:]
        # Three postures: fallen (up=0.45), transition (up=0.775, b=0.5), standing (up=1.0)
        raw_obs=np.zeros((3,868),np.float32)
        raw_obs[0,3]=np.arccos(.45);raw_obs[1,3]=np.arccos(.775);raw_obs[2,3]=0.
        b1,a1=b.rt.humanup_m1_condition(np,raw_obs,anchor)
        det_p1=b1+a1*src_mean
        for f_s in (.15,.20,.25):
            b2,am2,as2=b.rt.humanup_m1_condition_decoupled(np,raw_obs,anchor,f_s,.25)
            det_p2=b2+am2*src_mean
            np.testing.assert_allclose(det_p2,det_p1,atol=1e-6)
            np.testing.assert_allclose(am2[:,0],[.10,.55,1.00],atol=1e-6)
            np.testing.assert_allclose(as2[:,0],[f_s,.5*(f_s+.25),.25],atol=1e-6)
        # Recover exact P1 when (0.10, 1.0)
        _,am_eq,as_eq=b.rt.humanup_m1_condition_decoupled(np,raw_obs,anchor,.10,1.0)
        np.testing.assert_allclose(as_eq,am_eq,atol=1e-6)

    def test_p2_loss_logp_entropy_kl_ratio_and_stratum_clip_frac(self):
        from unittest import mock
        jax=self._fake_jax()
        anchor=np.linspace(-.2,.2,23,dtype=np.float32)
        raw_obs=np.zeros((4,868),np.float32)
        raw_obs[0,3]=np.arccos(.40);raw_obs[1,3]=np.arccos(.50)  # fallen
        raw_obs[2,3]=0.;raw_obs[3,3]=.1                          # standing
        fallen_mask=np.array([True,True,False,False])
        bias,am,astd=b.rt.humanup_m1_condition_decoupled(np,raw_obs,anchor,.20,.25)
        src_mean=np.full((4,23),.3,np.float32)
        src_std=np.full(23,1.2,np.float32)
        eff_mean=bias+am*src_mean;eff_std=astd*src_std
        raw=eff_mean+eff_std*np.linspace(-1.,1.,4*23,dtype=np.float32).reshape(4,23)
        old_lp,exp_ent=b.rt.humanup_m1_gaussian(np,eff_mean,eff_std,raw)
        batch=dict(obs=np.zeros((4,868),np.float32),raw=raw,mean=eff_mean,std=eff_std,
            logp=old_lp,adv=np.array([1.,-1.,2.,-2.],np.float32),value=np.zeros(4,np.float32),
            returns=np.zeros(4,np.float32),valid=np.ones(4,bool),
            condition_bias=bias,condition_alpha_mean=am,condition_alpha_std=astd,fallen_mask=fallen_mask)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply',
                return_value=(src_mean,np.zeros(4,np.float32),np.zeros((4,20),np.float32),np.zeros((4,20),np.float32))):
            loss,hist,parts=b.rt.humanup_m1_rma_losses(jax,np,{'std':src_std},batch,21)
            self.assertAlmostEqual(float(parts['surrogate']),0.,places=6)
            self.assertAlmostEqual(float(parts['entropy']),float(exp_ent.mean()),places=5)
            self.assertAlmostEqual(float(parts['kl']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['kl_fallen']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['kl_standing']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['clip_frac']),0.,places=6)
            self.assertAlmostEqual(float(parts['clip_frac_fallen']),0.,places=6)
            self.assertAlmostEqual(float(parts['clip_frac_standing']),0.,places=6)
        # Shift old_lp on fallen rows only -> clip_frac_fallen=1.0, clip_frac_standing=0.0
        batch2={**batch,'logp':old_lp-np.array([.5,.5,0.,0.],np.float32)}
        with mock.patch.object(b.rt,'humanup_m1_rma_apply',
                return_value=(src_mean,np.zeros(4,np.float32),np.zeros((4,20),np.float32),np.zeros((4,20),np.float32))):
            _,_,parts2=b.rt.humanup_m1_rma_losses(jax,np,{'std':src_std},batch2,21)
            self.assertAlmostEqual(float(parts2['clip_frac_fallen']),1.,places=6)
            self.assertAlmostEqual(float(parts2['clip_frac_standing']),0.,places=6)
            self.assertAlmostEqual(float(parts2['clip_frac']),.5,places=6)
        # Verify unscaled source_std or coupled alpha_mean would NOT produce ratio==1.
        wrong_lp,_=b.rt.humanup_m1_gaussian(np,eff_mean,src_std,raw)
        self.assertGreater(float(np.max(np.abs(wrong_lp-old_lp))),1.)
        # Microbatch parity (4 vs 1) on decoupled P2 batch with fallen_mask.
        def fake_vag(fn,has_aux=False):
            def go(p,idx):
                val,aux=fn(p,idx)
                return (val,aux),{k:np.full_like(v,float(np.mean(idx))*0.01) for k,v in p.items()}
            return go
        jax.value_and_grad=fake_vag
        big={k:np.concatenate([v]*4,axis=0) for k,v in batch.items()}
        idx=np.arange(16,dtype=np.int32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply',
                side_effect=lambda jx,jp,p,o:(np.full((len(o),23),.3,np.float32),np.zeros(len(o),np.float32),
                    np.zeros((len(o),20),np.float32),np.zeros((len(o),20),np.float32))):
            l1,p1,g1=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,21,mode='ppo',microbatches=1)
            l4,p4,g4=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,21,mode='ppo',microbatches=4)
            np.testing.assert_allclose(l1,l4,atol=1e-6)
            for k in ('kl','kl_fallen','kl_standing','clip_frac','clip_frac_fallen','clip_frac_standing'):
                np.testing.assert_allclose(p1[k],p4[k],atol=1e-6)
            np.testing.assert_allclose(g1['std'],g4['std'],atol=1e-6)

    def test_p2_decoupled_collector_no_unroll_reset_and_telemetry(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,z):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,z+.05],np.float32),
                up=np.asarray(1. if idx==4 else .45,np.float32),
                foot_load=np.asarray([160.,160.] if idx==4 else [0.,0.],np.float32),
                other_load=np.asarray(0. if idx==4 else 300.,np.float32),bw=np.asarray(327.,np.float32))
            return State(Data(np.full(30,z,np.float32),np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_chatter_peak=np.int32(0),m1_regularization=np.float32(1.),
                    m1_last_torque=np.zeros(23,np.float32),m1_target_clamp=np.zeros(23,np.float32),
                m1_source_target=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),m1_witness=w))
        f_tpl=make_tpl(0,.06);s_tpl=make_tpl(4,.78)
        n_envs=8;r_len=4;is_s=np.arange(n_envs)<2
        init_env=jax.tree_util.tree_map(
            lambda f,s:np.where(is_s.reshape((n_envs,)+(1,)*f.ndim),
                np.broadcast_to(s[None],(n_envs,)+s.shape),np.broadcast_to(f[None],(n_envs,)+f.shape)),
            f_tpl,s_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':np.where(is_s,4,0).astype(np.int32)})
        step_n=[0]
        def step(st,raw):
            step_n[0]+=1;ticks=st.info['m1_tick']+1
            fault=np.zeros(n_envs,bool)
            if step_n[0]==2:fault[3]=True  # Lane 3 fatal with huge overshoot root_z=.99 (must NOT count in nonfatal!)
            n=np.where(fault,10,20).astype(np.int32)
            w=dict(st.info['m1_witness'])
            w['joint_excess']=np.where(fault,.001,0.).astype(np.float32)
            rz=w['root_height'].copy();hz=w['head'].copy()
            rz[3]=.99 if fault[3] else .06
            # Lane 4 valid nonfatal early progress strictly on step 3
            rz[4]=.10 if step_n[0]==3 else .06
            hz[4,1]=.16 if step_n[0]==3 else .11
            w['root_height']=rz;w['head']=hz
            tclamp=np.zeros((n_envs,23),np.float32);tclamp[0,3]=.12
            d=Data(st.data.qpos+.001,st.data.qvel,st.data.ctrl,st.data.time+n*.001)
            info={**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':n,
                'm1_physical_fault':fault,'m1_source_fault':np.zeros(n_envs,bool),
                'truncation':np.zeros(n_envs,np.float32),'m1_target_clamp':tclamp,'m1_witness':w}
            return State(d,st.obs+.001,np.where(fault,-10.,.1).astype(np.float32),fault.astype(np.float32),info)
        task=SimpleNamespace(step=step)
        cstate=dict(env_state=init_env,obs_norm=np.zeros((n_envs,868),np.float32),
            norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=np.float32(5251073.),
            reg_scale=np.float32(1.),term_heights=np.zeros(n_envs,np.float32),
            control_counter=np.int32(640),episode_ticks=np.zeros(n_envs,np.int32),
            bilat_dwell=np.zeros(n_envs,np.int32),rng_key=jax.random.PRNGKey(9))
        params=dict(std=np.ones(23,np.float32))
        collector=b.rt.humanup_m1_production_collector(jax,np,task,f_tpl,s_tpl,np.zeros(23,np.float32),
            b.HUMANUP_M1_R2_GATES,num_envs=n_envs,rollout_len=r_len,decoupled=True)
        fake_apply=lambda jx,jp,p,o,uh:(np.zeros((len(o),23),np.float32),np.ones(len(o),np.float32),None,None)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_apply):
            c1,ro1,tel1=collector(cstate,params,np.asarray(True),np.float32(.15),np.float32(.25))
            c2,ro2,tel2=collector(c1,params,np.asarray(False),np.float32(.20),np.float32(.25))
        # No unroll-boundary reset: survivor ticks continue 4 -> 8; failed lane 3 went 2 -> 6!
        np.testing.assert_array_equal(c1['episode_ticks'],[4,4,4,2,4,4,4,4])
        np.testing.assert_array_equal(c2['episode_ticks'],[8,8,8,6,8,8,8,8])
        self.assertIn('condition_alpha_mean',ro1);self.assertIn('condition_alpha_std',ro1)
        np.testing.assert_allclose(ro1['condition_alpha_std'][0,2:,0],.15,atol=1e-6)
        np.testing.assert_allclose(ro1['condition_alpha_std'][0,:2,0],.25,atol=1e-6)
        np.testing.assert_allclose(ro2['condition_alpha_std'][0,2:,0],.20,atol=1e-6)
        s1=b.humanup_m1_summarize_unroll(tel1,np.ones((r_len,n_envs),np.float32),0,1.0,n_envs,r_len,
            joints=list(b.tr.HUMANUP_JOINTS))
        self.assertFalse(s1['technical_fault'])
        self.assertAlmostEqual(s1['fallen']['mean_condition_alpha_std'],.15,places=5)
        self.assertAlmostEqual(s1['standing']['mean_condition_alpha_std'],.25,places=5)
        # Fault overshoot .99m MUST NOT leak into valid nonfatal max_root_z!
        self.assertAlmostEqual(s1['fallen']['nonfatal']['max_root_z'],.10,places=5)
        self.assertEqual(s1['fallen']['nonfatal']['early_progress_count'],1)
        self.assertGreater(s1['standing']['target_clamp_any_rate'],0.)
        self.assertEqual(s1['standing']['nonfatal']['max_bilat_dwell'],4)

    def test_p2_early_hold_eval_gates_and_preflight_prior(self):
        import io, tarfile
        from dataclasses import dataclass, replace
        from unittest import mock
        # 1) Early HOLD rule: 2 consecutive high-fatal (>7.5%) & 0 early progress -> HOLD
        u_bad=dict(fallen=dict(fatal=16000,transitions=209728,nonfatal=dict(early_progress_count=0)))
        u_prog=dict(fallen=dict(fatal=16000,transitions=209728,nonfatal=dict(early_progress_count=1)))
        c,info=b.humanup_m1_ppo_p2_early_hold_step(0,u_bad)
        self.assertEqual(c,1);self.assertFalse(info['should_hold'])
        c,info=b.humanup_m1_ppo_p2_early_hold_step(c,u_prog)
        self.assertEqual(c,0);self.assertFalse(info['should_hold'])
        c,_=b.humanup_m1_ppo_p2_early_hold_step(0,u_bad)
        c,info=b.humanup_m1_ppo_p2_early_hold_step(c,u_bad)
        self.assertEqual(c,2);self.assertTrue(info['should_hold'])
        # 2) Evaluation gates: fault overshoot not credited; technical fault fails tech_ok; standing dwell tracked
        jax=self._fake_jax()
        @dataclass
        class State:
            obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def tpl(z,hz,up,fl,ol):
            obs=np.zeros(868,np.float32);obs[3]=0. if up>.9 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,hz],np.float32),
                up=np.asarray(up,np.float32),foot_load=np.asarray(fl,np.float32),
                other_load=np.asarray(ol,np.float32),bw=np.asarray(327.,np.float32))
            return State(obs,np.float32(0.),np.float32(0.),
                dict(truncation=np.float32(0.),m1_physical_fault=np.asarray(False),
                     m1_source_fault=np.asarray(False),m1_chatter_peak=np.int32(0),
                     m1_substeps=np.int32(20),m1_witness=w))
        f_tpl=tpl(.06,.09,.45,[0.,0.],300.);s_tpl=tpl(.78,1.22,1.,[160.,160.],0.)
        t_step=[0]
        def step(st,raw):
            t_step[0]+=1;n=len(st.done);w={k:np.asarray(v).copy() for k,v in st.info['m1_witness'].items()}
            # Lane 1 (fallen stoch 0): fatal collision overshoot root_z=.9 -> must NOT credit motion_discovery!
            fault=np.zeros(n,bool);done=st.done.copy()
            if t_step[0]==1:
                fault[1]=True;done[1]=1.;w['joint_excess'][1]=.001;w['root_height'][1]=.9;w['head'][1,1]=1.2
            # Lane 2 (fallen stoch 1): valid motion discovery root_z=.20, head_z=.30 for all steps!
            w['root_height'][2]=.20;w['head'][2,1]=.30;w['up'][2]=.70
            # Lane 3 (standing det): chatter technical fault on step 2 -> technical_ok=False!
            chatter=np.zeros(n,np.int32)
            if t_step[0]==2:chatter[3]=8
            return State(st.obs,np.ones(n,np.float32),done,
                {**st.info,'m1_physical_fault':fault,'m1_chatter_peak':chatter,'m1_witness':w})
        task=SimpleNamespace(step=step);params=dict(std=np.ones(23,np.float32))
        fake_apply=lambda jx,jp,p,o,uh:(np.zeros((len(o),23),np.float32),np.zeros(len(o),np.float32),None,None)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_apply):
            t_step[0]=0
            res=b.rt.humanup_m1_evaluate_policy(jax,np,task,f_tpl,s_tpl,np.zeros(23,np.float32),
                params,np.zeros(868,np.float32),np.ones(868,np.float32),b.HUMANUP_M1_R2_GATES,
                horizon=10,num_stochastic=2,fallen_std_scale=.25,standing_std_scale=.25)
        ep=res['privileged']['episodes']
        self.assertEqual(ep[1]['nf_max_root_z'],0.)       # fatal overshoot excluded
        self.assertFalse(ep[1]['motion_discovery_hit'])
        self.assertTrue(ep[2]['motion_discovery_hit'])     # valid 10-step >= 5 dwell
        self.assertTrue(ep[2]['up_reached_065'])
        self.assertFalse(ep[3]['technical_ok'])            # chatter=8 caught by full witness
        self.assertEqual(ep[4]['final_bilateral_dwell'],10)
        st_name,gs=b.humanup_m1_ppo_p2_eval_status(res)
        self.assertEqual(st_name,'P2_COMPLETE_REVIEW_SCIENCE')
        # Stuck-flat eval with 0 support -> HOLD_MOTION_DISCOVERY
        flat_ep=dict(nf_max_root_z=.065,bilateral_controls=0,single_foot_controls=0,unsupported_fallen_to_standing=False)
        flat_st=dict(nf_max_root_z=.065,bilateral_episode_count=0,single_foot_episode_count=0,unsupported_getup_count=0)
        flat_g=dict(motion_discovery_seeds_ge5=0,motion_discovery_progress_met=False,
            standing_det_ge100=False,standing_stoch_ge100_count=0,standing_progress_met=False,first_actual_getup_met=False)
        flat_ev={k:dict(fallen_det=flat_ep,fallen_stoch=flat_st,decision_gates=flat_g) for k in ('privileged','history')}
        self.assertEqual(b.humanup_m1_ppo_p2_eval_status(flat_ev)[0],'HOLD_MOTION_DISCOVERY')
        # 3) P2 preflight archive prior auth + tamper checks
        with tempfile.TemporaryDirectory() as tmp:
            def make_pf(name,*,opt=0,psha=b.HUMANUP_M1_PPO_P2_CP4_PARAM_SHA,rerr=0.,merr=0.):
                plan=dict(schema='IARL_HUMANUP_M1_PPO_P2_PREFLIGHT_1',source='abc',
                    prior_m1_p1_run=dict(archive=dict(sha256='p1sha')),
                    prior_m1_r5=dict(archive=dict(sha256='r5sha')))
                pb=b.rt.canonical(plan);ps=b.rt.sha(pb);mb=b'{"m":1}';sb=b'{"s":1}'
                rep=dict(valid=True,finite=True,params_unchanged=True,parameter_sha256=psha,
                    optimizer_updates=opt,technical_fault=False,same_history_ratio_abs_error=rerr,
                    det_mean_parity_abs_error=merr,num_envs=8192,rollout_len=32,sps=950.,
                    unroll_wall_s=270.,estimated_20_unroll_s=5500.)
                comp=dict(status='GO_REVIEW_M1_PPO_P2_TRAINING',plan_sha256=ps,optimizer_updates=opt,training_authorized=False)
                p=Path(tmp)/name;slot='iarl_humanup_m1_ppo_p2_check_'+ps
                with tarfile.open(p,'w:gz') as tf:
                    for fn,raw in (('plan.json',pb),('model.json',mb),('source_contract.json',sb),
                                   ('preflight_report.json',b.rt.canonical(rep)),('complete.json',b.rt.canonical(comp))):
                        ti=tarfile.TarInfo(slot+'/'+fn);ti.size=len(raw);tf.addfile(ti,io.BytesIO(raw))
                return p,b.rt.sha(mb),b.rt.sha(sb)
            ok,ms,ss=make_pf('ok.tar.gz')
            ev=b.humanup_m1_ppo_p2_preflight_prior(ok,'p1sha','r5sha',ms,ss)
            self.assertEqual(ev['optimizer_updates'],0)
            for kw in (dict(opt=1),dict(psha='0'*64),dict(rerr=1e-3),dict(merr=1e-3)):
                bad,_,_=make_pf('bad.tar.gz',**kw)
                with self.assertRaisesRegex(RuntimeError,'M1_PPO_P2_PREFLIGHT_CONTRACT'):
                    b.humanup_m1_ppo_p2_preflight_prior(bad,'p1sha','r5sha',ms,ss)


class HumanUPM1PPOP3Test(unittest.TestCase):
    """Targeted offline tests for P1 Stage I M1-PPO-P3 (Learnable Mean Authority + Feasibility)."""

    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP2Test._fake_jax()

    @staticmethod
    def _synthetic_limits():
        qdef=np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)
        return np.stack([qdef-0.6,qdef+0.9],axis=-1).astype(np.float32)

    def test_p3_bounds_conditioning_and_arm_b_c_transforms(self):
        lim=self._synthetic_limits()
        lo,hi,lo_in,hi_in,eps=b.rt.humanup_m1_p3_bounds(np,lim)
        self.assertTrue(bool(np.all(lo<hi)))
        self.assertTrue(bool(np.all(lo<lo_in)) and bool(np.all(hi_in<hi)))
        anchor=np.linspace(-1.5,1.5,23,dtype=np.float32)
        raw_obs=np.zeros((3,868),np.float32)
        raw_obs[0,3]=np.arccos(.45);raw_obs[1,3]=np.arccos(.775);raw_obs[2,3]=0.
        c,astd=b.rt.humanup_m1_p3_condition(np,raw_obs,anchor,lo_in,hi_in)
        self.assertTrue(bool(np.all((c>=lo_in)&(c<=hi_in))))
        np.testing.assert_allclose(astd[:,0],[.15,.20,.25],atol=1e-6)
        # Arm B: exact direct Gaussian c + z
        z_small=np.full((3,23),1e-4,np.float32)
        a_b=b.rt.humanup_m1_p3_transform(np,z_small,c,lo,hi,arm='B')
        np.testing.assert_allclose(a_b,c+z_small,atol=1e-6)
        # Arm C: exact C^1 slope == 1 at z=0 (both sides), monotone, finite & strictly inside (L, U) for extreme z.
        a_c0=b.rt.humanup_m1_p3_transform(np,np.zeros_like(c),c,lo,hi,arm='C')
        np.testing.assert_allclose(a_c0,c,atol=1e-7)
        h=np.float32(1e-3)
        ap=b.rt.humanup_m1_p3_transform(np,np.full_like(c,h),c,lo,hi,arm='C')
        am=b.rt.humanup_m1_p3_transform(np,np.full_like(c,-h),c,lo,hi,arm='C')
        np.testing.assert_allclose((ap-c)/h,1.,atol=1e-3)
        np.testing.assert_allclose((c-am)/h,1.,atol=1e-3)
        # Extreme z = +-1e4 -> finite and strictly within [lo, hi] (float32 saturation at endpoints, never exceeds [lo, hi])
        for zval in (-1e4,-10.,-1.,0.,1.,10.,1e4):
            ac=b.rt.humanup_m1_p3_transform(np,np.full_like(c,zval),c,lo,hi,arm='C')
            self.assertTrue(bool(np.isfinite(ac).all()))
            self.assertTrue(bool(np.all(ac>=lo-1e-6) and np.all(ac<=hi+1e-6)))
        # Monotonicity everywhere (>= 0 in float32) and strict monotonicity (> 0) inside the unsaturated region
        zs=np.linspace(-5.,5.,21,dtype=np.float32)
        vals=np.stack([b.rt.humanup_m1_p3_transform(np,np.full_like(c,zv),c,lo,hi,arm='C') for zv in zs],axis=0)
        self.assertTrue(bool(np.all(np.diff(vals,axis=0)>=0.)))
        zs_near=np.linspace(-.05,.05,11,dtype=np.float32)
        vals_near=np.stack([b.rt.humanup_m1_p3_transform(np,np.full_like(c,zv),c,lo,hi,arm='C') for zv in zs_near],axis=0)
        self.assertTrue(bool(np.all(np.diff(vals_near,axis=0)>0.)))
        # Invalid arm rejected
        with self.assertRaises(ValueError):
            b.rt.humanup_m1_p3_transform(np,z_small,c,lo,hi,arm='A')

    def test_p3_partial_init_real_cp4_and_p2_hold_evidence_auth(self):
        p1=os.environ.get('HUMANUP_M1_P1_RUN_ARCHIVE')
        if not p1:self.skipTest('exact M1-PPO-P1 run archive required')
        jax=self._fake_jax()
        _,cp4,csr,_,_,model,_,_=b.humanup_m1_ppo_p2_prior(p1)
        st=b.humanup_m1_ppo_p2_load_cp4(cp4,csr,jax,np)
        p_init1=b.rt.humanup_m1_p3_partial_init(jax,np,st['params'],jax.random.PRNGKey(b.rt.HUMANUP_M1_P3_INIT_SEED))
        p_init2=b.rt.humanup_m1_p3_partial_init(jax,np,st['params'],jax.random.PRNGKey(b.rt.HUMANUP_M1_P3_INIT_SEED))
        # Deterministic across calls
        for a,c in zip(jax.tree_util.tree_leaves(p_init1),jax.tree_util.tree_leaves(p_init2)):
            np.testing.assert_array_equal(a,c)
        # Copied subtrees bit-exact with CP4: priv, history, actor[:3]
        for k in ('priv','history'):
            for a,c in zip(jax.tree_util.tree_leaves(p_init1[k]),jax.tree_util.tree_leaves(st['params'][k])):
                np.testing.assert_array_equal(a,c)
        for i in range(3):
            np.testing.assert_array_equal(p_init1['actor'][i]['w'],st['params']['actor'][i]['w'])
            np.testing.assert_array_equal(p_init1['actor'][i]['b'],st['params']['actor'][i]['b'])
        # Fresh actor[3] small weights <= 1e-3, bias == 0
        self.assertLessEqual(float(np.max(np.abs(p_init1['actor'][3]['w']))),b.rt.HUMANUP_M1_P3_HEAD_BOUND+1e-9)
        np.testing.assert_array_equal(p_init1['actor'][3]['b'],np.zeros(23,np.float32))
        self.assertFalse(np.array_equal(p_init1['actor'][3]['w'],st['params']['actor'][3]['w']))
        # Fresh critic & fresh std == 1.0
        self.assertFalse(np.array_equal(p_init1['critic'][0]['w'],st['params']['critic'][0]['w']))
        np.testing.assert_array_equal(p_init1['std'],np.ones(23,np.float32))
        # Exact model bounds check on real R5/P1 model
        lo,hi,lo_in,hi_in,_=b.rt.humanup_m1_p3_bounds(np,model['limits'])
        self.assertTrue(bool(np.all(lo<hi) and np.all(lo<lo_in) and np.all(hi_in<hi)))
        # Authenticate consumed M1-PPO-P2 HOLD archive (provenance only, NEVER parent) + tamper rejection
        p2=os.environ.get('HUMANUP_M1_P2_RUN_ARCHIVE')
        if p2:
            ev2=b.humanup_m1_ppo_p3_p2_evidence(p2)
            self.assertFalse(ev2['used_as_parent'])
            self.assertEqual(ev2['status'],'HOLD_P2_EARLY_HIGH_FATAL_NO_PROGRESS')
            self.assertEqual(ev2['p2_hold_param_sha256'],b.HUMANUP_M1_PPO_P3_P2_HOLD_PARAM_SHA)
            with tempfile.TemporaryDirectory() as tmp:
                bad=bytearray(Path(p2).read_bytes());bad[-16]^=1
                bp=Path(tmp)/'bad_p2.tar.gz';bp.write_bytes(bad)
                with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_P2_HASH'):
                    b.humanup_m1_ppo_p3_p2_evidence(bp)

    def test_p3_latent_z_ppo_loss_ratio_kl_and_microbatch_parity(self):
        from unittest import mock
        jax=self._fake_jax()
        lim=self._synthetic_limits()
        lo,hi,lo_in,hi_in,_=b.rt.humanup_m1_p3_bounds(np,lim)
        anchor=np.linspace(-.2,.2,23,dtype=np.float32)
        raw_obs=np.zeros((4,868),np.float32)
        raw_obs[0,3]=np.arccos(.40);raw_obs[1,3]=np.arccos(.50)
        raw_obs[2,3]=0.;raw_obs[3,3]=.1
        fallen_mask=np.array([True,True,False,False])
        c_ctr,sigma_s=b.rt.humanup_m1_p3_condition(np,raw_obs,anchor,lo_in,hi_in)
        mu_res=np.full((4,23),.4,np.float32)  # Full learnable mean residual (NO 0.1 attenuation!)
        src_std=np.full(23,1.1,np.float32)
        z_std=sigma_s*src_std
        z_sample=mu_res+z_std*np.linspace(-1.,1.,4*23,dtype=np.float32).reshape(4,23)
        a_env_c=b.rt.humanup_m1_p3_transform(np,z_sample,c_ctr,lo,hi,arm='C')
        old_lp,exp_ent=b.rt.humanup_m1_gaussian(np,mu_res,z_std,z_sample)
        batch=dict(obs=np.zeros((4,868),np.float32),latent_z=z_sample,condition_sigma_scale=sigma_s,
            mean=mu_res,std=z_std,logp=old_lp,adv=np.array([1.,-1.,2.,-2.],np.float32),
            value=np.zeros(4,np.float32),returns=np.zeros(4,np.float32),
            valid=np.ones(4,bool),fallen_mask=fallen_mask)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply',
                return_value=(mu_res,np.zeros(4,np.float32),np.zeros((4,20),np.float32),np.zeros((4,20),np.float32))):
            loss,hist,parts=b.rt.humanup_m1_rma_losses(jax,np,{'std':src_std},batch,0)
            self.assertAlmostEqual(float(parts['surrogate']),0.,places=6)
            self.assertAlmostEqual(float(parts['entropy']),float(exp_ent.mean()),places=5)
            self.assertAlmostEqual(float(parts['kl']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['kl_fallen']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['kl_standing']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['clip_frac']),0.,places=6)
        # Verify Gaussian logp on transformed a_env differs materially from latent z logp (never mix spaces!)
        wrong_lp,_=b.rt.humanup_m1_gaussian(np,mu_res,z_std,a_env_c)
        self.assertGreater(float(np.max(np.abs(wrong_lp-old_lp))),1.)
        # Microbatch 4 vs 1 parity on P3 latent-z batch
        def fake_vag(fn,has_aux=False):
            def go(p,idx):
                val,aux=fn(p,idx)
                return (val,aux),{k:np.full_like(v,float(np.mean(idx))*0.01) for k,v in p.items()}
            return go
        jax.value_and_grad=fake_vag
        big={k:np.concatenate([v]*4,axis=0) for k,v in batch.items()}
        idx=np.arange(16,dtype=np.int32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply',
                side_effect=lambda jx,jp,p,o:(np.full((len(o),23),.4,np.float32),np.zeros(len(o),np.float32),
                    np.zeros((len(o),20),np.float32),np.zeros((len(o),20),np.float32))):
            l1,p1,g1=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,0,mode='ppo',microbatches=1)
            l4,p4,g4=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,0,mode='ppo',microbatches=4)
            np.testing.assert_allclose(l1,l4,atol=1e-6)
            for k in ('kl','kl_fallen','kl_standing','clip_frac','clip_frac_fallen','clip_frac_standing'):
                np.testing.assert_allclose(p1[k],p4[k],atol=1e-6)
            np.testing.assert_allclose(g1['std'],g4['std'],atol=1e-6)

    def test_p3_collector_arm_c_and_probe_crn_selection_rules(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        lim=self._synthetic_limits()
        lo,hi,lo_in,hi_in,_=b.rt.humanup_m1_p3_bounds(np,lim)
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,z):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,z+.05],np.float32),
                up=np.asarray(1. if idx==4 else .45,np.float32),
                foot_load=np.asarray([160.,160.] if idx==4 else [0.,0.],np.float32),
                other_load=np.asarray(0. if idx==4 else 300.,np.float32),bw=np.asarray(327.,np.float32))
            return State(Data(np.full(30,z,np.float32),np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_chatter_peak=np.int32(0),m1_regularization=np.float32(1.),
                    m1_last_torque=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                    m1_target_clamp=np.zeros(23,np.float32),m1_witness=w))
        f_tpl=make_tpl(0,.06);s_tpl=make_tpl(4,.78)
        n_envs=8;r_len=4;is_s=np.arange(n_envs)<2
        init_env=jax.tree_util.tree_map(
            lambda f,s:np.where(is_s.reshape((n_envs,)+(1,)*f.ndim),
                np.broadcast_to(s[None],(n_envs,)+s.shape),np.broadcast_to(f[None],(n_envs,)+f.shape)),
            f_tpl,s_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':np.where(is_s,4,0).astype(np.int32)})
        seen_actions=[]
        def step(st,a_env):
            seen_actions.append(a_env.copy());ticks=st.info['m1_tick']+1
            n=len(ticks);fault=np.zeros(n,bool)
            w={k:np.asarray(v).copy() for k,v in st.info['m1_witness'].items()}
            d=Data(st.data.qpos+.001,st.data.qvel,st.data.ctrl,st.data.time+.02)
            info={**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':np.full(n,20,np.int32),
                'm1_physical_fault':fault,'m1_source_fault':fault,'truncation':np.zeros(n,np.float32),'m1_witness':w}
            return State(d,st.obs+.001,np.full(n,.1,np.float32),np.zeros(n,np.float32),info)
        task=SimpleNamespace(step=step)
        cstate=dict(env_state=init_env,obs_norm=np.zeros((n_envs,868),np.float32),
            norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=np.float32(5251073.),
            reg_scale=np.float32(1.),term_heights=np.zeros(n_envs,np.float32),
            control_counter=np.int32(0),episode_ticks=np.zeros(n_envs,np.int32),
            bilat_dwell=np.zeros(n_envs,np.int32),rng_key=jax.random.PRNGKey(11))
        params=dict(std=np.ones(23,np.float32))
        collector=b.rt.humanup_m1_production_collector(jax,np,task,f_tpl,s_tpl,np.zeros(23,np.float32),
            b.HUMANUP_M1_R2_GATES,num_envs=n_envs,rollout_len=r_len,p3_arm='C',limits=lim)
        # Large residual mean=20.0 -> Arm C must STILL keep a_env strictly inside [lo, hi], while storing raw latent_z!
        fake_apply=lambda jx,jp,p,o,uh:(np.full((len(o),23),20.,np.float32),np.ones(len(o),np.float32),None,None)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_apply):
            c1,ro1,tel1=collector(cstate,params,np.asarray(True))
            c2,ro2,tel2=collector(c1,params,np.asarray(False))
        self.assertIn('latent_z',ro1);self.assertIn('condition_sigma_scale',ro1)
        self.assertGreater(float(np.mean(ro1['latent_z'])),15.)
        for a in seen_actions:
            self.assertTrue(bool(np.all(a>=lo-1e-5) and np.all(a<=hi+1e-5)))
        np.testing.assert_array_equal(c2['episode_ticks'],np.full(n_envs,8,np.int32))
        s1=b.humanup_m1_summarize_unroll(tel1,np.ones((r_len,n_envs),np.float32),0,1.,n_envs,r_len,joints=list(b.tr.HUMANUP_JOINTS))
        self.assertIn('mean_action_spread_rms',s1['fallen'])
        self.assertGreater(s1['fallen']['mean_action_spread_rms'],0.)
        # Probe CRN test (small 4 fallen + 2 standing x 4 controls x 3 arms)
        fake_small=lambda jx,jp,p,o,uh:(np.zeros((len(o),23),np.float32),np.zeros(len(o),np.float32),None,None)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_small):
            arms,ptraces=b.rt.humanup_m1_p3_probe(jax,np,task,f_tpl,s_tpl,np.zeros(23,np.float32),lim,
                b.HUMANUP_M1_R2_GATES,params,params,np.zeros(868,np.float32),np.ones(868,np.float32),
                n_fallen=4,n_standing=2,horizon=4,joints=list(b.tr.HUMANUP_JOINTS))
        self.assertEqual(set(arms.keys()),{'A','B','C'})
        self.assertIn('C_a_env',ptraces)
        # Exact CRN parity: B and C draw identical latent z on tick 0 (same init, same obs, same eps_grid)
        np.testing.assert_allclose(ptraces['B_z'][0],ptraces['C_z'][0],atol=1e-6)
        self.assertEqual(arms['B']['fallen']['transitions'],16)
        self.assertEqual(arms['B']['standing']['transitions'],8)
        # Selection rule tests (deterministic quantitative thresholds)
        def mk_arm(tech=False,f_fat=.05,s_fat=.05,clamp=.50,nf_rz=.07,spread=.15,bilat=.80):
            return dict(technical_fault=tech,overall_target_clamp_any_rate=clamp,
                fallen=dict(transitions=4096,valid_nonfatal_controls=int(4096*(1-f_fat)),fatal_rate=f_fat,
                    nf_max_root_z=nf_rz,action_spread_rms=spread),
                standing=dict(transitions=1024,valid_nonfatal_controls=int(1024*(1-s_fat)),fatal_rate=s_fat,
                    nf_bilateral_rate=bilat))
        # Technical fault -> HOLD
        self.assertEqual(b.humanup_m1_p3_select_arm(dict(A=mk_arm(tech=True),B=mk_arm(),C=mk_arm()))[:2],(None,'HOLD_P3_PROBE_TECHNICAL'))
        # Neither viable -> HOLD
        self.assertEqual(b.humanup_m1_p3_select_arm(dict(A=mk_arm(),B=mk_arm(f_fat=.60),C=mk_arm(f_fat=.60)))[:2],(None,'HOLD_P3_PROBE_NO_VIABLE_ARM'))
        # Default B when C lacks material fatal/clamp gain
        self.assertEqual(b.humanup_m1_p3_select_arm(dict(A=mk_arm(),B=mk_arm(clamp=.40,f_fat=.05),C=mk_arm(clamp=.05,f_fat=.045)))[0],'B')
        # Select C when clamp_delta>=0.15 AND fallen_fatal_delta>=0.01 AND no motion/standing loss
        self.assertEqual(b.humanup_m1_p3_select_arm(dict(A=mk_arm(),B=mk_arm(clamp=.50,f_fat=.08),C=mk_arm(clamp=.10,f_fat=.05)))[0],'C')
        # Reject C (keep B) if C loses motion spread (<70% of B)
        self.assertEqual(b.humanup_m1_p3_select_arm(dict(A=mk_arm(),B=mk_arm(clamp=.50,f_fat=.08,spread=.20),C=mk_arm(clamp=.10,f_fat=.05,spread=.10)))[0],'B')
        # Reject C (keep B) if C regresses standing bilateral rate (>2pp drop)
        self.assertEqual(b.humanup_m1_p3_select_arm(dict(A=mk_arm(),B=mk_arm(clamp=.50,f_fat=.08,bilat=.80),C=mk_arm(clamp=.10,f_fat=.05,bilat=.75)))[0],'B')

    def test_p3_scientific_hold_eval_fail_closed_traces_and_preflight_prior(self):
        import io, tarfile
        from dataclasses import dataclass, replace
        from unittest import mock
        # 1) Scientific hold: 7.5% warns only; <U6 never stops; 4 consecutive >15% + no progress from U6 stops
        u_warn=dict(fallen=dict(fatal=18000,transitions=209728,nonfatal=dict(early_progress_count=0,max_up=.50,any_foot_loaded_rate=0.)))
        u_sev=dict(fallen=dict(fatal=40000,transitions=209728,nonfatal=dict(early_progress_count=0,max_up=.50,any_foot_loaded_rate=0.)))
        u_prog=dict(fallen=dict(fatal=40000,transitions=209728,nonfatal=dict(early_progress_count=1,max_up=.50,any_foot_loaded_rate=0.)))
        c,inf=b.humanup_m1_p3_scientific_hold_step(0,u_warn,6)
        self.assertTrue(inf['fallen_fatal_warn_gt_7_5pct']);self.assertEqual(c,0);self.assertFalse(inf['should_hold'])
        c,inf=b.humanup_m1_p3_scientific_hold_step(0,u_sev,4)  # u=4 (U5) < min U6 -> never triggers
        self.assertEqual(c,0);self.assertFalse(inf['should_hold'])
        c=0
        for u in (5,6,7):
            c,inf=b.humanup_m1_p3_scientific_hold_step(c,u_sev,u)
            self.assertFalse(inf['should_hold'])
        c,inf=b.humanup_m1_p3_scientific_hold_step(c,u_sev,8)
        self.assertEqual(c,4);self.assertTrue(inf['should_hold'])
        c,inf=b.humanup_m1_p3_scientific_hold_step(3,u_prog,8)
        self.assertEqual(c,0);self.assertFalse(inf['should_hold'])
        # 2) Evaluator fail-closed on ANY technical fault + trajectory pack
        jax=self._fake_jax();lim=self._synthetic_limits()
        @dataclass
        class Data:
            qpos:object;qvel:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def tpl(z,hz,up,fl,ol):
            obs=np.zeros(868,np.float32);obs[3]=0. if up>.9 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,hz],np.float32),
                up=np.asarray(up,np.float32),foot_load=np.asarray(fl,np.float32),
                other_load=np.asarray(ol,np.float32),bw=np.asarray(327.,np.float32))
            return State(Data(np.full(30,z,np.float32),np.zeros(29,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(truncation=np.float32(0.),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                     m1_chatter_peak=np.int32(0),m1_substeps=np.int32(20),m1_target=np.zeros(23,np.float32),
                     m1_last_torque=np.zeros(23,np.float32),m1_witness=w))
        f_tpl=tpl(.06,.09,.45,[0.,0.],300.);s_tpl=tpl(.78,1.22,1.,[160.,160.],0.)
        def make_eval_step(inject_tech):
            t=[0]
            def step(st,a_env):
                t[0]+=1;n=len(st.done);w={k:np.asarray(v).copy() for k,v in st.info['m1_witness'].items()}
                # Lane 0 (fallen det) achieves genuine get-up (>=25 controls upright bilateral)
                w['root_height'][0]=.72;w['head'][0,1]=1.20;w['up'][0]=.97;w['foot_load'][0]=[160.,160.];w['other_load'][0]=0.
                chatter=np.zeros(n,np.int32)
                if inject_tech and t[0]==2:chatter[2]=8  # Technical chatter on standing det lane!
                d=Data(st.data.qpos,st.data.qvel,st.data.time+.02)
                return State(d,st.obs,np.ones(n,np.float32),st.done,{**st.info,'m1_chatter_peak':chatter,'m1_witness':w})
            return step
        fake_apply=lambda jx,jp,p,o,uh:(np.zeros((len(o),23),np.float32),np.zeros(len(o),np.float32),None,None)
        params=dict(std=np.ones(23,np.float32))
        # Even though lane 0 got up, technical fault on lane 2 MUST force HOLD_P3_EVAL_TECHNICAL & first_actual_getup_met=False!
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_apply):
            ev_bad,_=b.rt.humanup_m1_evaluate_policy(jax,np,SimpleNamespace(step=make_eval_step(True)),
                f_tpl,s_tpl,np.zeros(23,np.float32),params,np.zeros(868,np.float32),np.ones(868,np.float32),
                b.HUMANUP_M1_R2_GATES,horizon=30,num_stochastic=1,p3_arm='C',limits=lim,capture_traces=True)
            ev_ok,traces=b.rt.humanup_m1_evaluate_policy(jax,np,SimpleNamespace(step=make_eval_step(False)),
                f_tpl,s_tpl,np.zeros(23,np.float32),params,np.zeros(868,np.float32),np.ones(868,np.float32),
                b.HUMANUP_M1_R2_GATES,horizon=30,num_stochastic=1,p3_arm='C',limits=lim,capture_traces=True)
        self.assertTrue(ev_bad['privileged']['decision_gates']['any_technical_fault'])
        self.assertFalse(ev_bad['privileged']['decision_gates']['first_actual_getup_met'])
        self.assertEqual(b.humanup_m1_p3_eval_status(ev_bad)[0],'HOLD_P3_EVAL_TECHNICAL')
        self.assertEqual(b.humanup_m1_p3_eval_status(ev_ok)[0],'P3_COMPLETE_REVIEW_FIRST_GETUP')
        arrs,idx=b.humanup_m1_p3_pack_eval_traces(ev_ok,traces,arm='C',digest='d'*64,param_sha='p'*64)
        self.assertTrue(any(e['tag']=='getup_witness' for e in idx))
        self.assertIn('privileged_lane00_getup_witness__qpos',arrs)
        self.assertIn('privileged_lane00_getup_witness__latent_z',arrs)
        self.assertIn('privileged_lane00_getup_witness__a_env',arrs)
        self.assertIn('privileged_lane00_getup_witness__raw_clipped',arrs)
        self.assertIn('privileged_lane00_getup_witness__executed_target',arrs)
        # 3) Revised P3 preflight archive prior auth + tamper & stale rejection checks
        with tempfile.TemporaryDirectory() as tmp:
            def make_p3_pf(name,*,opt=0,arm='B',rerr=0.,prerr=0.,merr=0.,status='GO_REVIEW_M1_PPO_P3_TRAINING',
                    schema='IARL_HUMANUP_M1_PPO_P3_PREFLIGHT_2',tmode=b.HUMANUP_M1_PPO_P3_TREATMENT_MODE,
                    f_fat=.05,s_fat=.04,s_bil=.65,b1_ok=True,head_sha='h'*64,prev_sha=b.HUMANUP_M1_PPO_P3_PREV_CHECK_SHA):
                init_sha='a'*64;spins={'f':'1'*64}
                plan=dict(schema=schema,treatment_mode=tmode,selected_arm=arm,source='abc',
                    init_param_sha256=init_sha,cp4_head_sha256=head_sha,source_pins=spins,
                    prior_m1_p1_run=dict(archive=dict(sha256='p1sha')),
                    prior_m1_r5=dict(archive=dict(sha256='r5sha')),
                    prior_m1_p3_prev_check=dict(archive=dict(sha256=prev_sha)))
                pb=b.rt.canonical(plan);ps=b.rt.sha(pb);mb=b'{"m":1}';sb=b'{"s":1}'
                b1_arm=dict(technical_fault=False,fallen=dict(fatal_rate=f_fat,action_spread_rms=.15),
                    standing=dict(fatal_rate=s_fat,nf_bilateral_rate=s_bil))
                probe=dict(selected_arm=arm,treatment_mode=tmode,optimizer_updates=opt,
                    init_param_sha256=init_sha,cp4_head_sha256=head_sha,
                    arms=dict(B_prior=b1_arm),block1_admission=dict(passed=b1_ok))
                b2_sum=dict(technical_fault=False,fallen=dict(fatal_rate=f_fat,mean_action_spread_rms=.15),
                    standing=dict(fatal_rate=s_fat,nonfatal=dict(bilateral_support_rate=s_bil)))
                rep=dict(valid=True,finite=True,params_unchanged=True,prior_head_unchanged=True,
                    selected_arm=arm,treatment_mode=tmode,parameter_sha256=init_sha,cp4_head_sha256=head_sha,
                    optimizer_updates=opt,technical_fault=False,
                    max_init_mean_parity_abs_error=merr,
                    same_history_ratio_abs_error=rerr,same_privileged_ratio_abs_error=prerr,
                    same_privileged_kl_abs_error=1e-6,
                    block2_admission=dict(passed=True),unroll_summary=b2_sum,
                    num_envs=8192,rollout_len=32,sps=950.,unroll_wall_s=270.,grad_wall_s=10.,
                    conservative_20_unroll_s=6000.,max_unrolls_under_7200s=22)
                comp=dict(status=status,plan_sha256=ps,selected_arm=arm,treatment_mode=tmode,
                    cp4_head_sha256=head_sha,optimizer_updates=opt,training_authorized=False)
                p=Path(tmp)/name;slot='iarl_humanup_m1_ppo_p3_check_'+ps
                with tarfile.open(p,'w:gz') as tf:
                    for fn,raw in (('plan.json',pb),('model.json',mb),('source_contract.json',sb),
                                   ('probe_report.json',b.rt.canonical(probe)),
                                   ('preflight_report.json',b.rt.canonical(rep)),('complete.json',b.rt.canonical(comp))):
                        ti=tarfile.TarInfo(slot+'/'+fn);ti.size=len(raw);tf.addfile(ti,io.BytesIO(raw))
                return p,b.rt.sha(mb),b.rt.sha(sb),head_sha,init_sha,spins
            ok,ms,ss,hsha,isha,spins=make_p3_pf('ok_p3.tar.gz')
            ev=b.humanup_m1_ppo_p3_preflight_prior(ok,'p1sha','r5sha',ms,ss,
                expected_cp4_head_sha=hsha,expected_init_param_sha=isha,expected_source_pins=spins)
            self.assertEqual(ev['selected_arm'],'B');self.assertEqual(ev['optimizer_updates'],0)
            for kw in (dict(opt=1),dict(arm='C'),dict(rerr=1e-3),dict(prerr=1e-3),dict(merr=1e-3),
                       dict(status='HOLD_P3_BLOCK1_ADMISSION'),dict(schema='IARL_HUMANUP_M1_PPO_P3_PREFLIGHT_1'),
                       dict(tmode='OLD_TREATMENT'),dict(f_fat=.12),dict(s_fat=.08),dict(s_bil=.40),
                       dict(b1_ok=False),dict(prev_sha='0'*64)):
                bad,_,_,_,_,_=make_p3_pf('bad_p3.tar.gz',**kw)
                with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_PREFLIGHT_CONTRACT'):
                    b.humanup_m1_ppo_p3_preflight_prior(bad,'p1sha','r5sha',ms,ss,
                        expected_cp4_head_sha=hsha,expected_init_param_sha=isha,expected_source_pins=spins)
            # Wrong expected head SHA or source pins rejected
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_PREFLIGHT_CONTRACT'):
                b.humanup_m1_ppo_p3_preflight_prior(ok,'p1sha','r5sha',ms,ss,expected_cp4_head_sha='x'*64)
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_PREFLIGHT_CONTRACT'):
                b.humanup_m1_ppo_p3_preflight_prior(ok,'p1sha','r5sha',ms,ss,expected_source_pins={'f':'0'*64})

    def test_p3_revised_cp4_prior_head_mean_parity_and_adam_ownership(self):
        p1=os.environ.get('HUMANUP_M1_P1_RUN_ARCHIVE')
        if not p1:self.skipTest('exact M1-PPO-P1 run archive required')
        jax=self._fake_jax()
        # Add ELU & 1D VALID conv to fake_jax for exact pure-NumPy forward pass parity!
        jax.nn=SimpleNamespace(elu=lambda x:np.where(x>0.,x,np.expm1(x)).astype(np.float32))
        def conv1d(x,w,strides,padding,dimension_numbers):
            # NWC * WIO -> NWC (VALID)
            n,L,ci=x.shape;kw,_,co=w.shape;s=strides[0]
            out_l=(L-kw)//s+1
            out=np.zeros((n,out_l,co),np.float32)
            for t in range(out_l):
                out[:,t,:]=np.einsum('nki,kio->no',x[:,t*s:t*s+kw,:],w)
            return out
        jax.lax.conv_general_dilated=conv1d
        _,cp4,csr,_,_,_,_,_=b.humanup_m1_ppo_p2_prior(p1)
        st=b.humanup_m1_ppo_p2_load_cp4(cp4,csr,jax,np)
        # Actual runtime base seed 2602223 verified (never changed)
        self.assertEqual(b.rt.HUMANUP_M1_P3_INIT_SEED,2602223)
        prior_head=b.rt.humanup_m1_p3_extract_cp4_head(np,st['params'])
        init_p=b.rt.humanup_m1_p3_partial_init(jax,np,st['params'],
            jax.random.PRNGKey(b.rt.HUMANUP_M1_P3_INIT_SEED),zero_head=True)
        # Exact zero residual head & bit-exact trunk/priv/history/std=1
        np.testing.assert_array_equal(init_p['actor'][3]['w'],np.zeros((128,23),np.float32))
        np.testing.assert_array_equal(init_p['actor'][3]['b'],np.zeros((23,),np.float32))
        np.testing.assert_array_equal(init_p['std'],np.ones((23,),np.float32))
        for i in range(3):
            np.testing.assert_array_equal(init_p['actor'][i]['w'],st['params']['actor'][i]['w'])
            np.testing.assert_array_equal(init_p['actor'][i]['b'],st['params']['actor'][i]['b'])
        # Frozen prior_head NOT in params and NEVER modified by PPO or history Adam steps
        self.assertNotIn('prior_head',init_p)
        ph_w0=prior_head['w'].copy();ph_b0=prior_head['b'].copy()
        ppo_opt=b.rt.humanup_m1_adam_init(jax,np,init_p,b.rt.HUMANUP_M1_PPO_GROUPS,2e-4)
        fake_g=jax.tree_util.tree_map(lambda x:np.full_like(x,.05),init_p)
        p_after,_,_=b.rt.humanup_m1_adam_step(jax,np,init_p,fake_g,ppo_opt,b.rt.HUMANUP_M1_PPO_GROUPS)
        self.assertFalse(np.array_equal(p_after['actor'][3]['w'],init_p['actor'][3]['w']))
        np.testing.assert_array_equal(prior_head['w'],ph_w0)
        np.testing.assert_array_equal(prior_head['b'],ph_b0)
        # Exact mean parity on fallen (b=0), intermediate (b=0.5), standing (b=1) for BOTH privileged & history!
        rng=np.random.default_rng(123)
        raw_obs=rng.normal(0.,.2,(3,868)).astype(np.float32)
        raw_obs[0,3]=np.arccos(.45);raw_obs[0,4]=0.   # b=0 fallen
        raw_obs[1,3]=np.arccos(.775);raw_obs[1,4]=0.  # b=0.5 mid
        raw_obs[2,3]=0.;raw_obs[2,4]=0.               # b=1 standing
        obs_n=b.tr.humanup_m1_normalize(np,raw_obs,st['norm_mean'],st['norm_var'])
        anchor=np.linspace(-1.3,1.1,23,dtype=np.float32)
        b_c,ctr,sig_s=b.rt.humanup_m1_p3_prior_condition(np,raw_obs,anchor)
        np.testing.assert_allclose(b_c[:,0],[0.,.5,1.],atol=1e-6)
        np.testing.assert_allclose(sig_s[:,0],[.15,.20,.25],atol=1e-6)
        # Verify NO interior margin clipping on fallen center (0.9 * anchor exact)
        np.testing.assert_allclose(ctr[0],.9*anchor,atol=1e-6)
        np.testing.assert_allclose(ctr[2],np.zeros(23,np.float32),atol=1e-6)
        bias_a,am_a,_=b.rt.humanup_m1_condition_decoupled(np,raw_obs,anchor,.15,.25)
        for uh in (False,True):
            res,old_out,_,_,_=b.rt.humanup_m1_rma_apply_prior(jax,np,init_p,obs_n,np.asarray(uh),prior_head)
            cp4_m,_,_,_=b.rt.humanup_m1_rma_apply_flag(jax,np,st['params'],obs_n,np.asarray(uh))
            np.testing.assert_allclose(old_out,cp4_m,atol=1e-5)
            eff_b=ctr+(1.-b_c)*.1*old_out+res
            eff_a=bias_a+am_a*cp4_m
            # b=0 exact fallen mean parity vs A/CP4!
            np.testing.assert_allclose(eff_b[0],eff_a[0],atol=1e-5)
            # b=1 exact zero standing mean parity!
            np.testing.assert_allclose(eff_b[2],np.zeros(23,np.float32),atol=1e-6)
            # b=0.5 continuous interpolation
            np.testing.assert_allclose(eff_b[1],.45*anchor+.05*cp4_m[1],atol=1e-5)
        # Verify 1:1 full residual authority (NO 0.1 attenuation at b=0 or b=1!)
        shifted=dict(init_p,actor=init_p['actor'][:3]+(dict(w=init_p['actor'][3]['w'],b=np.full(23,.37,np.float32)),))
        res_s,old_s,_,_,_=b.rt.humanup_m1_rma_apply_prior(jax,np,shifted,obs_n,np.asarray(False),prior_head)
        eff_s=ctr+(1.-b_c)*.1*old_s+res_s
        res_0,old_0,_,_,_=b.rt.humanup_m1_rma_apply_prior(jax,np,init_p,obs_n,np.asarray(False),prior_head)
        eff_0=ctr+(1.-b_c)*.1*old_0+res_0
        np.testing.assert_allclose(eff_s-eff_0,np.full((3,23),.37,np.float32),atol=1e-5)

    def test_p3_revised_latent_loss_collector_probe_and_scientific_hold_fix(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        # 1) Scientific HOLD fix: high raw any_foot (.3113) with other_ground (.9999) & zero genuine support MUST trigger severe!
        u_raw_foot=dict(fallen=dict(fatal=40000,transitions=209728,nonfatal=dict(
            early_progress_count=0,max_up=.53,max_bilat_dwell=0,
            single_foot_support_rate=1.55e-5,any_foot_loaded_rate=.311344,other_ground_rate=.999946)))
        c,inf=b.humanup_m1_p3_scientific_hold_step(0,u_raw_foot,5)
        self.assertTrue(inf['severe_triggered']);self.assertEqual(c,1)
        self.assertAlmostEqual(inf['nf_any_foot_loaded_rate_diag_only'],.311344,places=5)
        # 4 consecutive from U6 (u=5..8) triggers HOLD; genuine bilateral dwell>=5 OR single_foot>=0.01 resets streak!
        for u in (6,7):c,inf=b.humanup_m1_p3_scientific_hold_step(c,u_raw_foot,u);self.assertFalse(inf['should_hold'])
        c,inf=b.humanup_m1_p3_scientific_hold_step(c,u_raw_foot,8);self.assertTrue(inf['should_hold'])
        u_gen_sf=dict(fallen=dict(fatal=40000,transitions=209728,nonfatal=dict(
            early_progress_count=0,max_up=.53,max_bilat_dwell=0,single_foot_support_rate=.012,any_foot_loaded_rate=.31)))
        u_gen_bi=dict(fallen=dict(fatal=40000,transitions=209728,nonfatal=dict(
            early_progress_count=0,max_up=.53,max_bilat_dwell=5,single_foot_support_rate=0.,any_foot_loaded_rate=.31)))
        self.assertEqual(b.humanup_m1_p3_scientific_hold_step(3,u_gen_sf,8)[0],0)
        self.assertEqual(b.humanup_m1_p3_scientific_hold_step(3,u_gen_bi,8)[0],0)
        # 2) Admission gate checks (probe & collector)
        ok_b1=dict(technical_fault=False,fallen=dict(fatal_rate=.08,action_spread_rms=.15),
            standing=dict(fatal_rate=.05,nf_bilateral_rate=.60))
        self.assertTrue(b.humanup_m1_p3_admission_gate(ok_b1,is_probe=True)[0])
        bad_f=dict(technical_fault=False,fallen=dict(fatal_rate=.11,action_spread_rms=.15),
            standing=dict(fatal_rate=.05,nf_bilateral_rate=.60))
        self.assertFalse(b.humanup_m1_p3_admission_gate(bad_f,is_probe=True)[0])
        bad_sb=dict(technical_fault=False,fallen=dict(fatal_rate=.05,action_spread_rms=.15),
            standing=dict(fatal_rate=.05,nf_bilateral_rate=.49))
        self.assertFalse(b.humanup_m1_p3_admission_gate(bad_sb,is_probe=True)[0])
        # 3) Latent-z loss + microbatch 4 vs 1 parity with prior_head
        prior_head=dict(w=np.full((128,23),.01,np.float32),b=np.full(23,.2,np.float32))
        b_cond=np.array([[0.],[0.],[1.],[1.]],np.float32)
        sig_s=np.array([[.15],[.15],[.25],[.25]],np.float32)
        res_v=np.full((4,23),.1,np.float32);old_v=np.full((4,23),-.5,np.float32)
        mu_z=(1.-b_cond)*.1*old_v+res_v;src_std=np.full(23,1.,np.float32);z_std=sig_s*src_std
        z_s=mu_z+z_std*np.linspace(-1.,1.,4*23,dtype=np.float32).reshape(4,23)
        old_lp,_=b.rt.humanup_m1_gaussian(np,mu_z,z_std,z_s)
        batch=dict(obs=np.zeros((4,868),np.float32),latent_z=z_s,condition_b=b_cond,
            condition_sigma_scale=sig_s,mean=mu_z,std=z_std,logp=old_lp,
            adv=np.array([1.,-1.,2.,-2.],np.float32),value=np.zeros(4,np.float32),
            returns=np.zeros(4,np.float32),valid=np.ones(4,bool),
            fallen_mask=np.array([True,True,False,False]))
        def fake_prior(jx,jp,p,o,uh,oh):
            n=len(o)
            return np.full((n,23),.1,np.float32),np.full((n,23),-.5,np.float32),np.zeros(n,np.float32),np.zeros((n,20),np.float32),np.zeros((n,20),np.float32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_prior',side_effect=fake_prior):
            l,h,parts=b.rt.humanup_m1_rma_losses(jax,np,{'std':src_std},batch,0,prior_head=prior_head)
            self.assertAlmostEqual(float(parts['surrogate']),0.,places=6)
            self.assertAlmostEqual(float(parts['kl']),23*np.log(1+1e-5),places=5)
            def fake_vag(fn,has_aux=False):
                def go(p,idx):
                    val,aux=fn(p,idx)
                    return (val,aux),{k:np.full_like(v,float(np.mean(idx))*0.01) for k,v in p.items()}
                return go
            jax.value_and_grad=fake_vag
            big={k:np.concatenate([v]*4,axis=0) for k,v in batch.items()}
            idx=np.arange(16,dtype=np.int32)
            l1,p1,g1=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,0,mode='ppo',microbatches=1,prior_head=prior_head)
            l4,p4,g4=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,0,mode='ppo',microbatches=4,prior_head=prior_head)
            np.testing.assert_allclose(l1,l4,atol=1e-6);np.testing.assert_allclose(g1['std'],g4['std'],atol=1e-6)
        # 4) Collector + single-arm B_prior probe + eval wiring with prior_head
        lim=self._synthetic_limits();anchor=np.full(23,.5,np.float32)
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,z):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(z,np.float32),head=np.asarray([z,z+.05],np.float32),
                up=np.asarray(1. if idx==4 else .45,np.float32),
                foot_load=np.asarray([160.,160.] if idx==4 else [0.,0.],np.float32),
                other_load=np.asarray(0. if idx==4 else 300.,np.float32),bw=np.asarray(327.,np.float32))
            qpos=np.concatenate([np.full(7,z,np.float32),np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)])
            return State(Data(qpos,np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_chatter_peak=np.int32(0),m1_regularization=np.float32(1.),
                    m1_last_torque=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                    m1_target_clamp=np.zeros(23,np.float32),m1_witness=w))
        f_tpl=make_tpl(0,.06);s_tpl=make_tpl(4,.78)
        n_envs=6;r_len=2;is_s=np.arange(n_envs)<2
        init_env=jax.tree_util.tree_map(
            lambda f,s:np.where(is_s.reshape((n_envs,)+(1,)*f.ndim),
                np.broadcast_to(s[None],(n_envs,)+s.shape),np.broadcast_to(f[None],(n_envs,)+f.shape)),f_tpl,s_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':np.where(is_s,4,0).astype(np.int32)})
        seen_a=[]
        def step(st,a_env):
            seen_a.append(a_env.copy());ticks=st.info['m1_tick']+1;n=len(ticks);f0=np.zeros(n,bool)
            d=Data(st.data.qpos,st.data.qvel,st.data.ctrl,st.data.time+.02)
            return State(d,st.obs,np.full(n,.1,np.float32),np.zeros(n,np.float32),
                {**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':np.full(n,20,np.int32),
                 'm1_physical_fault':f0,'m1_source_fault':f0,'truncation':np.zeros(n,np.float32)})
        task=SimpleNamespace(step=step);params=dict(std=np.ones(23,np.float32))
        cstate=dict(env_state=init_env,obs_norm=np.zeros((n_envs,868),np.float32),
            norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=np.float32(5251073.),
            reg_scale=np.float32(1.),term_heights=np.zeros(n_envs,np.float32),
            control_counter=np.int32(0),episode_ticks=np.zeros(n_envs,np.int32),
            bilat_dwell=np.zeros(n_envs,np.int32),rng_key=jax.random.PRNGKey(5))
        col=b.rt.humanup_m1_production_collector(jax,np,task,f_tpl,s_tpl,anchor,b.HUMANUP_M1_R2_GATES,
            num_envs=n_envs,rollout_len=r_len,p3_arm='B',prior_head=prior_head)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_prior',side_effect=fake_prior):
            _,ro,_=col(cstate,params,np.asarray(True))
            self.assertIn('condition_b',ro);self.assertIn('latent_z',ro)
            # Verify a_env = center + z (NOT z alone): fallen lanes have center=0.9*0.5=0.45!
            np.testing.assert_allclose(seen_a[0][2:]-ro['latent_z'][0,2:],.45,atol=1e-5)
            np.testing.assert_allclose(seen_a[0][:2]-ro['latent_z'][0,:2],0.,atol=1e-5)
            # Probe runs ONLY B_prior (no A/C)
            arms,ptr=b.rt.humanup_m1_p3_probe(jax,np,task,f_tpl,s_tpl,anchor,lim,b.HUMANUP_M1_R2_GATES,
                params,params,np.zeros(868,np.float32),np.ones(868,np.float32),
                n_fallen=4,n_standing=2,horizon=3,joints=list(b.tr.HUMANUP_JOINTS),
                prior_head=prior_head,arms=('B_prior',))
            self.assertEqual(set(arms.keys()),{'B_prior'})
            self.assertIn('B_prior_a_env',ptr);self.assertNotIn('A_a_env',ptr)
            self.assertIn('top_joint_fault_joints',arms['B_prior']['fallen'])
            # Eval wiring with prior_head
            ev_r=b.rt.humanup_m1_evaluate_policy(jax,np,task,f_tpl,s_tpl,anchor,params,
                np.zeros(868,np.float32),np.ones(868,np.float32),b.HUMANUP_M1_R2_GATES,
                horizon=4,num_stochastic=1,p3_arm='B',prior_head=prior_head)
            self.assertFalse(ev_r['privileged']['decision_gates']['any_technical_fault'])
        # 5) Authenticate REAL consumed AlFvzL5z archive + verify old AlFvzL5z CANNOT authorize revised run!
        prev_p3=os.environ.get('HUMANUP_M1_P3_PREV_CHECK_ARCHIVE')
        if prev_p3:
            msha='118fd146adcc6e67c853b1076e1d0f564b08359ccf820e1c8a91ee8e0369c517'
            ssha='7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075'
            ev_old=b.humanup_m1_ppo_p3_prior_check_evidence(prev_p3,msha,ssha)
            self.assertEqual(ev_old['disposition'],'CONSUMED_TECHNICAL_PASS_SCIENTIFIC_TRAINING_NO_GO')
            self.assertFalse(ev_old['authorizes_training']);self.assertEqual(ev_old['crn_seed'],2602233)
            self.assertAlmostEqual(ev_old['historical_abc_reference']['A']['fallen_fatal_rate'],.04126,places=4)
            self.assertAlmostEqual(ev_old['historical_abc_reference']['B']['fallen_fatal_rate'],.38599,places=4)
            # Stale AlFvzL5z archive MUST BE REJECTED by revised humanup_m1_ppo_p3_preflight_prior!
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_PREFLIGHT_CONTRACT'):
                b.humanup_m1_ppo_p3_preflight_prior(prev_p3,
                    '206ea00c94fe343eb04bf96a1ca6a0ba8d08d6d131351d6946f13300e1b93495',
                    '39430ce513fb181dfae971783b7dd3aff7ffeb1e0a8dcbc04660b4c3d3b9cc0c',msha,ssha)
            with tempfile.TemporaryDirectory() as tmp:
                bad=bytearray(Path(prev_p3).read_bytes());bad[-12]^=1
                bp=Path(tmp)/'bad_old_p3.tar.gz';bp.write_bytes(bad)
                with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_PREV_CHECK_HASH'):
                    b.humanup_m1_ppo_p3_prior_check_evidence(bp,msha,ssha)

    def test_p3_no_undefined_names_in_stage_b_and_runtime(self):
        import ast, builtins
        for rel in ('research/active_recovery/stage_b_contact.py','research/active_recovery/terrain_runtime.py','research/active_recovery/terrain_recovery.py'):
            src=(b.rt.ROOT/rel).read_text(encoding='utf-8')
            tree=ast.parse(src,rel)
            top=set(dir(builtins))
            for node in tree.body:
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):top.add(node.name)
                elif isinstance(node,ast.Import):
                    for a in node.names:top.add(a.asname or a.name.split('.')[0])
                elif isinstance(node,ast.ImportFrom):
                    for a in node.names:top.add(a.asname or a.name)
                elif isinstance(node,ast.Assign):
                    for t in node.targets:
                        for sub in ast.walk(t):
                            if isinstance(sub,ast.Name) and isinstance(sub.ctx,ast.Store):top.add(sub.id)
            for node in tree.body:
                if isinstance(node,ast.FunctionDef) and (
                    'p3' in node.name or 'body_ground' in node.name or 'classify_body' in node.name
                    or 'stage1_env' in node.name or 'stage1_joint' in node.name or 'stage1_hf' in node.name
                    or 'act_check' in node.name or 'humanup_m1_native_environment' in node.name
                    or 's1_env_baseline' in node.name or 'verify_guard_self' in node.name
                    or 'analytic_capsule' in node.name or 'reset_bank_gap' in node.name
                    or 'audit_and_repair' in node.name or 'classify_contact_lf0' in node.name
                    or 'lf0_contact_proof' in node.name or 'box_separation' in node.name
                    or 's1_hf_prev_ref' in node.name or 'hf_v2_check' in node.name
                    or 'hf_matched_diag' in node.name or 'resolve_hf_profile' in node.name
                    or 's1_hf2_ref' in node.name or 's1_hf3_ref' in node.name
                    or 's1_hf4_ref' in node.name or 'hf5' in node.name
                    or 'humanup_m1_production_collector' in node.name
                    or 'humanup_m1_evaluate_policy' in node.name
                    or 'legacy_guard_geom' in node.name or 'humanup_m1_teacher_xml' in node.name
                    or 'humanup_m1_compile_teacher' in node.name):
                    defined=set(top)
                    for n in ast.walk(node):
                        if isinstance(n,ast.arg):defined.add(n.arg)
                        elif isinstance(n,(ast.FunctionDef,ast.ClassDef)):defined.add(n.name)
                        elif isinstance(n,ast.Import):
                            for a in n.names:defined.add(a.asname or a.name.split('.')[0])
                        elif isinstance(n,ast.ImportFrom):
                            for a in n.names:defined.add(a.asname or a.name)
                        elif isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):defined.add(n.id)
                        elif isinstance(n,ast.ExceptHandler) and n.name:defined.add(n.name)
                    undef=sorted({(n.lineno,n.id) for n in ast.walk(node)
                                  if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id not in defined})
                    self.assertEqual(undef,[],f'{rel}:{node.name} has undefined names: {undef}')


class HumanUPM1PPOP3ActuatorCheckTest(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I — Actuator-targeted exploration check.
    ZERO native simulation, ZERO GPU/MJX, ZERO PPO/optimizer execution.
    """
    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP3Test._fake_jax()

    def test_p3_run_archive_auth_tamper_and_104key_cp4_loader(self):
        p3=os.environ.get('HUMANUP_M1_P3_RUN_ARCHIVE')
        if not p3:self.skipTest('exact M1-PPO-P3 run archive (a6IICtSh) required')
        ev,cp4,bank,treat,model,source,plan=b.humanup_m1_ppo_p3_run_prior(p3)
        self.assertEqual(ev['status'],'HOLD_MOTION_DISCOVERY')
        self.assertEqual(ev['source'],b.HUMANUP_M1_PPO_P3_ACT_PARENT)
        self.assertEqual(ev['cp4_param_sha256'],b.HUMANUP_M1_PPO_P3_RUN_CP4_PARAM_SHA)
        self.assertEqual(ev['prior_head_sha256'],b.HUMANUP_M1_PPO_P3_RUN_PRIOR_HEAD_SHA)
        self.assertEqual(len(cp4),104)
        self.assertFalse(ev['scientific_recovery'])
        jax=self._fake_jax()
        st=b.humanup_m1_ppo_p3_load_cp4(cp4,jax,np)
        self.assertEqual(st['param_sha256'],b.HUMANUP_M1_PPO_P3_RUN_CP4_PARAM_SHA)
        self.assertEqual(st['prior_head_sha256'],b.HUMANUP_M1_PPO_P3_RUN_PRIOR_HEAD_SHA)
        self.assertEqual(float(st['norm_count']),10493953.0)
        self.assertEqual(st['ppo_updates'],400);self.assertEqual(st['hist_updates'],20)
        self.assertEqual(st['rma_counter'],21)
        self.assertGreater(st['std_summary']['min'],.90)
        self.assertLess(st['std_summary']['max'],1.10)
        # Tamper archive rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(p3).read_bytes());bad[-17]^=1
            bp=Path(tmp)/'bad_p3_run.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_RUN_HASH'):
                b.humanup_m1_ppo_p3_run_prior(bp)
        # P1 archive rejected as substitute
        p1=os.environ.get('HUMANUP_M1_P1_RUN_ARCHIVE')
        if p1:
            with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_RUN_FILE'):
                b.humanup_m1_ppo_p3_run_prior(p1)
        # Tampered CP4 arrays rejected (param drift, head drift, nonpositive std, NaN, norm_count)
        bad_p=dict(cp4);bad_p['params__std']=cp4['params__std']+1e-3
        with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_CP4_PARAM_HASH'):
            b.humanup_m1_ppo_p3_load_cp4(bad_p,jax,np)
        bad_h=dict(cp4);bad_h['cp4_prior_head__b']=cp4['cp4_prior_head__b']+1e-3
        with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_CP4_HEAD_HASH'):
            b.humanup_m1_ppo_p3_load_cp4(bad_h,jax,np)
        bad_nan=dict(cp4);arr=cp4['norm_mean'].copy();arr[0]=np.nan;bad_nan['norm_mean']=arr
        with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_CP4_FINITE'):
            b.humanup_m1_ppo_p3_load_cp4(bad_nan,jax,np)
        bad_nc=dict(cp4);bad_nc['norm_count']=np.asarray(5251073.0,np.float32)
        with self.assertRaisesRegex(RuntimeError,'M1_PPO_P3_CP4_NORM_COUNT'):
            b.humanup_m1_ppo_p3_load_cp4(bad_nc,jax,np)

    def test_actuator_scale_vector_prior_condition_and_vector_losses(self):
        from unittest import mock
        joints=list(b.tr.HUMANUP_JOINTS)
        vec,exp_m,ret_m,meta=b.rt.humanup_m1_p3_actuator_scale_vector(joints)
        expected=np.asarray([
            .25,.25,.25,.15,.15,.15,
            .25,.25,.25,.15,.15,.15,
            .15,.15,.15,
            .25,.25,.25,.25,.25,.25,.25,.25],dtype=np.float32)
        np.testing.assert_array_equal(vec,expected)
        self.assertEqual(int(exp_m.sum()),14);self.assertEqual(int(ret_m.sum()),9)
        self.assertTrue(meta['lr_symmetric']);self.assertTrue(meta['source_order_verified'])
        # Invalid joint names, duplicates, or wrong order rejected
        with self.assertRaisesRegex(ValueError,'M1_P3_ACT_UNKNOWN_JOINT'):
            b.rt.humanup_m1_p3_actuator_scale_vector(['bad_joint']+joints[1:])
        with self.assertRaisesRegex(ValueError,'M1_P3_ACT_SOURCE_ORDER_MISMATCH'):
            b.rt.humanup_m1_p3_actuator_scale_vector(list(reversed(joints)))
        # Exact A legacy parity vs B vector at b=0, 0.5, 1
        raw_obs=np.zeros((3,868),np.float32)
        raw_obs[0,3]=np.arccos(.45)    # b=0 fallen
        raw_obs[1,3]=np.arccos(.775)   # b=0.5 mid
        raw_obs[2,3]=0.                # b=1 standing
        anchor=np.linspace(-1.2,1.0,23,dtype=np.float32)
        ba,ca,sa=b.rt.humanup_m1_p3_prior_condition(np,raw_obs,anchor)
        bb,cb,sb=b.rt.humanup_m1_p3_prior_condition(np,raw_obs,anchor,fallen_std_scale=vec)
        np.testing.assert_array_equal(ba,bb)
        np.testing.assert_array_equal(ca,cb)
        self.assertEqual(sa.shape,(3,1));self.assertEqual(sb.shape,(3,23))
        # b=1: A and B bit-identical (0.25 everywhere)
        np.testing.assert_allclose(sb[2],np.full(23,.25,np.float32),atol=1e-7)
        np.testing.assert_allclose(sa[2,0],.25,atol=1e-7)
        # b=0: retained 9 unchanged (0.15), expanded 14 == 0.25
        np.testing.assert_allclose(sb[0,ret_m],.15,atol=1e-7)
        np.testing.assert_allclose(sb[0,exp_m],.25,atol=1e-7)
        # b=0.5: linear interpolation (.20 retained, .25 expanded)
        np.testing.assert_allclose(sb[1,ret_m],.20,atol=1e-6)
        np.testing.assert_allclose(sb[1,exp_m],.25,atol=1e-6)
        # Vector (B, 23) condition_sigma_scale in rma_losses & microbatch 4 vs 1 parity
        jax=self._fake_jax()
        prior_head=dict(w=np.full((128,23),.01,np.float32),b=np.full(23,.2,np.float32))
        b_cond=np.array([[0.],[0.],[.5],[1.]],np.float32)
        sig_s=(1.-b_cond)*vec[None,:]+b_cond*.25
        self.assertEqual(sig_s.shape,(4,23))
        res_v=np.full((4,23),.08,np.float32);old_v=np.full((4,23),-.4,np.float32)
        mu_z=(1.-b_cond)*.1*old_v+res_v
        src_std=np.linspace(.96,1.03,23,dtype=np.float32)
        z_std=sig_s*src_std[None,:]
        z_s=mu_z+z_std*np.linspace(-1.,1.,4*23,dtype=np.float32).reshape(4,23)
        old_lp,old_ent=b.rt.humanup_m1_gaussian(np,mu_z,z_std,z_s)
        batch=dict(obs=np.zeros((4,868),np.float32),latent_z=z_s,condition_b=b_cond,
            condition_sigma_scale=sig_s,mean=mu_z,std=z_std,logp=old_lp,
            adv=np.array([1.,-1.,2.,-2.],np.float32),value=np.zeros(4,np.float32),
            returns=np.zeros(4,np.float32),valid=np.ones(4,bool),
            fallen_mask=np.array([True,True,True,False]))
        def fake_prior(jx,jp,p,o,uh,oh):
            n=len(o)
            return np.full((n,23),.08,np.float32),np.full((n,23),-.4,np.float32),np.zeros(n,np.float32),np.zeros((n,20),np.float32),np.zeros((n,20),np.float32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_prior',side_effect=fake_prior):
            l,h,parts=b.rt.humanup_m1_rma_losses(jax,np,{'std':src_std},batch,0,prior_head=prior_head)
            self.assertAlmostEqual(float(parts['surrogate']),0.,places=6)
            self.assertAlmostEqual(float(parts['kl']),23*np.log(1+1e-5),places=5)
            self.assertAlmostEqual(float(parts['entropy']),float(np.mean(old_ent)),places=5)
            def fake_vag(fn,has_aux=False):
                def go(p,idx):
                    val,aux=fn(p,idx)
                    return (val,aux),{k:np.full_like(v,float(np.mean(idx))*0.01) for k,v in p.items()}
                return go
            jax.value_and_grad=fake_vag
            big={k:np.concatenate([v]*4,axis=0) for k,v in batch.items()}
            idx=np.arange(16,dtype=np.int32)
            l1,p1,g1=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,0,mode='ppo',microbatches=1,prior_head=prior_head)
            l4,p4,g4=b.rt.humanup_m1_rma_minibatch_grad(jax,np,{'std':src_std},big,idx,0,mode='ppo',microbatches=4,prior_head=prior_head)
            np.testing.assert_allclose(l1,l4,atol=1e-6);np.testing.assert_allclose(g1['std'],g4['std'],atol=1e-6)
        # Source target clamp & PD parity intact (no bypass)
        qdef=np.concatenate([np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32),np.zeros(6,np.float32)])
        lo=np.full(29,-1.0,np.float32);hi=np.full(29,1.0,np.float32)
        act=b.tr.humanup_m1_action(np,np.full(23,12.0,np.float32),qdef,np.arange(23,dtype=np.int32),lo,hi)
        np.testing.assert_allclose(act['clipped'],10.,atol=1e-6)
        np.testing.assert_allclose(act['target'][:23],1.0,atol=1e-6)
        self.assertTrue(np.all(act['clamp_excess'][:23]>0.))

    def test_ground_body_group_partition_and_conservation(self):
        # Full G1 body roster including all 15 authenticated ground primitives
        body_names=[
            'world','pelvis',
            'left_hip_pitch_link','left_hip_roll_link','left_hip_yaw_link','left_knee_link',
            'left_ankle_pitch_link','left_ankle_roll_link',
            'right_hip_pitch_link','right_hip_roll_link','right_hip_yaw_link','right_knee_link',
            'right_ankle_pitch_link','right_ankle_roll_link',
            'waist_yaw_link','waist_roll_link','torso_link',
            'left_shoulder_pitch_link','left_shoulder_roll_link','left_shoulder_yaw_link','left_elbow_link',
            'right_shoulder_pitch_link','right_shoulder_roll_link','right_shoulder_yaw_link','right_elbow_link',
            'head_link']
        fake_mj=SimpleNamespace(mjtObj=SimpleNamespace(mjOBJ_BODY=1),
            mj_id2name=lambda m,t,i:body_names[i])
        fake_model=SimpleNamespace(nbody=len(body_names))
        ids,manifest=b.rt.humanup_m1_body_ground_groups(fake_mj,fake_model,dict(foot_bodies=[7,13]))
        self.assertEqual(ids.shape,(len(body_names),))
        self.assertTrue(manifest['unique_exhaustive_partition'])
        self.assertEqual({i for i,g in enumerate(ids) if g==0},{7,13})
        self.assertEqual(manifest['body_to_group']['1']['group'],'hip_thigh_pelvis')
        self.assertEqual(manifest['body_to_group']['5']['group'],'shin_knee')
        self.assertEqual(manifest['body_to_group']['16']['group'],'torso')
        self.assertEqual(manifest['body_to_group']['18']['group'],'shoulder_upper_arm')
        self.assertEqual(manifest['body_to_group']['20']['group'],'elbow_forearm')
        self.assertEqual(manifest['body_to_group']['25']['group'],'remainder')
        # Exact ground-only normal conservation over synthetic ground contacts
        ob=np.array([7,13,5,16,18,20,25],dtype=np.int32)
        normals=np.array([45.2,38.1,12.5,110.0,30.4,19.8,1.2],dtype=np.float32)
        og=ids[ob]
        gload=np.stack([np.sum(np.where(og==gi,normals,0.)) for gi in range(7)])
        foot_load=np.array([np.sum(np.where(ob==7,normals,0.)),np.sum(np.where(ob==13,normals,0.))],dtype=np.float32)
        ground_load=float(np.sum(normals));other_load=ground_load-float(np.sum(foot_load))
        self.assertAlmostEqual(float(np.sum(gload)),ground_load,places=4)
        self.assertAlmostEqual(float(gload[0]),float(np.sum(foot_load)),places=4)
        self.assertAlmostEqual(float(np.sum(gload[1:])),other_load,places=4)

    def test_paired_actuator_probe_crn_ep1_freeze_and_partition_fail_closed(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        joints=list(b.tr.HUMANUP_JOINTS)
        b_vec,_,_,_=b.rt.humanup_m1_p3_actuator_scale_vector(joints)
        lim=HumanUPM1PPOP3Test._synthetic_limits()
        anchor=np.full(23,.4,np.float32)
        prior_head=dict(w=np.full((128,23),.01,np.float32),b=np.full(23,.1,np.float32))
        params=dict(std=np.ones(23,np.float32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,rz,hz):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            gload=np.array([320.,0.,0.,0.,0.,0.,0.] if idx==4 else [0.,0.,120.,200.,0.,0.,0.],np.float32)
            fload=np.array([160.,160.] if idx==4 else [0.,0.],np.float32)
            oload=np.float32(0. if idx==4 else 320.)
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(rz,np.float32),head=np.asarray([hz,hz],np.float32),
                com_z=np.asarray(rz+.02,np.float32),up=np.asarray(1. if idx==4 else .44,np.float32),
                foot_load=fload,other_load=oload,ground_load=np.float32(320.),
                ground_group_load=gload,bw=np.asarray(327.,np.float32))
            qpos=np.concatenate([np.array([0.,0.,rz,1.,0.,0.,0.],np.float32),np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)])
            return State(Data(qpos,np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_chatter_peak=np.int32(0),m1_regularization=np.float32(1.),
                    m1_last_torque=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                    m1_source_target=np.zeros(23,np.float32),m1_target_clamp=np.zeros(23,np.float32),m1_witness=w))
        f_tpl=make_tpl(0,.062,.090);s_tpl=make_tpl(4,.78,.95)
        call_t=[0];seen_a=[]
        def make_task(break_partition=False):
            call_t[0]=0;seen_a.clear()
            def step(st,a_env):
                t=call_t[0];call_t[0]+=1;seen_a.append(a_env.copy())
                ticks=st.info['m1_tick']+1;n=len(ticks)
                w={k:np.array(v,copy=True) for k,v in st.info['m1_witness'].items()}
                phys=np.zeros(n,bool);sub=np.full(n,20,np.int32)
                # Pair 1 Arm B (lane 3): sustained E & M lift across ticks 2,3,4,5 (crosses chunk boundary 4!), drops at t>=6
                if t in (2,3,4,5):
                    w['root_height'][3]=.095;w['head'][3,1]=.145;w['com_z'][3]=.110
                    w['ground_group_load'][3]=np.array([0.,40.,80.,100.,60.,40.,0.],np.float32)
                else:
                    w['root_height'][3]=.062;w['head'][3,1]=.090;w['com_z'][3]=.082
                    w['ground_group_load'][3]=np.array([0.,0.,120.,200.,0.,0.,0.],np.float32)
                # Pair 2 Arm B (lane 5): fatal at tick 2 (joint_excess>0.1), then post-reset tick 4 lifts high -> MUST NOT credit ep1!
                if t==2:
                    w['joint_excess'][5]=.2;phys[5]=True;sub[5]=10
                    w['root_height'][5]=.12;w['head'][5,1]=.18  # fatal step must NEVER credit E/M!
                if t>=4:
                    # Post-reset ep2 lift on lane 5 must NEVER credit ep1!
                    w['root_height'][5]=.12;w['head'][5,1]=.18
                if break_partition and t==1:
                    w['ground_group_load'][0,0]+=5.0  # breaks sum == ground_load
                done=phys.astype(np.float32)
                d=Data(st.data.qpos.copy(),np.full_like(st.data.qvel,.1),st.data.ctrl,st.data.time+.02)
                return State(d,st.obs,np.full(n,.1,np.float32),done,
                    {**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':sub,
                     'm1_physical_fault':phys,'m1_source_fault':np.zeros(n,bool),'truncation':np.zeros(n,np.float32),
                     'm1_last_torque':np.full((n,23),5.,np.float32),'m1_witness':w})
            return SimpleNamespace(step=step)
        def fake_prior(jx,jp,p,o,uh,oh):
            n=len(o)
            return np.zeros((n,23),np.float32),np.zeros((n,23),np.float32),np.zeros(n,np.float32),np.zeros((n,20),np.float32),np.zeros((n,20),np.float32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_prior',side_effect=fake_prior):
            out=b.rt.humanup_m1_p3_paired_actuator_probe(
                jax,np,make_task(False),f_tpl,s_tpl,anchor,lim,gates,
                params,prior_head,nm,nv,np.float32(1.),b_vec,
                n_fallen_pairs=6,n_standing_pairs=2,horizon=8,chunk_len=4,
                seed=b.rt.HUMANUP_M1_P3_ACT_CRN_SEED,joints=joints)
            self.assertFalse(out['technical_fault'])
            self.assertTrue(out['partition_conservation_ok'])
            self.assertTrue(out['standing_tick0_parity_ok'])
            self.assertEqual(out['standing_tick0_max_abs_a_env'],0.)
            self.assertEqual(out['dispatched_controls'],16*8)
            # Verify CRN on fallen tick 0: retained 9 joints have IDENTICAL a_env between A and B!
            ret_m=b_vec<.20;exp_m=~ret_m
            np.testing.assert_allclose(seen_a[0][0:12:2][:,ret_m],seen_a[0][1:12:2][:,ret_m],atol=1e-6)
            # Expanded 14 joints have exact ratio 0.25/0.15 = 5/3 on deviation from center (.9*anchor)!
            dev_a=seen_a[0][0:12:2][:,exp_m]-.9*anchor[exp_m]
            dev_b=seen_a[0][1:12:2][:,exp_m]-.9*anchor[exp_m]
            np.testing.assert_allclose(dev_b,dev_a*(.25/.15),atol=1e-5)
            # Pair 1 Arm B sustained E & M across chunk boundary (4 consecutive controls -> dwell 4 >= 3)
            pr=out['pair_records']
            self.assertTrue(bool(pr['b_ep1_e_dwell3'][1]));self.assertEqual(int(pr['b_ep1_e_max_dwell'][1]),4)
            self.assertTrue(bool(pr['b_ep1_m_dwell3'][1]));self.assertEqual(int(pr['b_ep1_m_max_dwell'][1]),4)
            self.assertEqual(int(pr['b_ep1_len'][1]),8)  # ZERO blanket reset at step 4!
            # Pair 2 Arm B fatal at tick 2 (3rd control): ep1_len==3, ep1_nf_len==2, fatal & post-reset NEVER credited!
            self.assertTrue(bool(pr['b_ep1_fatal'][2]));self.assertEqual(int(pr['b_ep1_len'][2]),3)
            self.assertEqual(int(pr['b_ep1_nf_len'][2]),2)
            self.assertFalse(bool(pr['b_ep1_e_dwell3'][2]));self.assertEqual(int(pr['b_ep1_e_hits'][2]),0)
            self.assertLess(float(pr['b_ep1_nf_max_root_z'][2]),.07)
            self.assertGreater(out['cells']['B_fallen']['secondary_episodes']['dispatched_controls'],0)
            # Verify matched traces include best valid B lift (pair 1) and B fatal sample (pair 2)
            tag_map={row['pair_id']:row['tags'] for row in out['matched_traces_index']}
            self.assertIn('fallen_best_valid_B_lift',tag_map[1])
            self.assertIn('fallen_B_fatal_A_survived_sample',tag_map[2])
            # Partition conservation breach MUST fail-closed as technical fault!
            bad_out=b.rt.humanup_m1_p3_paired_actuator_probe(
                jax,np,make_task(True),f_tpl,s_tpl,anchor,lim,gates,
                params,prior_head,nm,nv,np.float32(1.),b_vec,
                n_fallen_pairs=6,n_standing_pairs=2,horizon=8,chunk_len=4,
                seed=b.rt.HUMANUP_M1_P3_ACT_CRN_SEED,joints=joints)
            self.assertTrue(bad_out['technical_fault'])
            self.assertFalse(bad_out['partition_conservation_ok'])

    def test_paired_prospective_scorer_all_outcomes_and_fail_closed(self):
        def make_probe(*,n_f=3277,e_a=0,e_b=0,e_both=0,m_a=0,m_b=0,m_both=0,
                       ff_a=.02,ff_b=.03,sf_a=.03,sf_b=.035,sb_a=.65,sb_b=.64,
                       tech=False,part_ok=True,st0_ok=True,pair_ok=True,clk_ok=True,disp_ok=True):
            ea=np.zeros(n_f,bool);eb=np.zeros(n_f,bool)
            ma=np.zeros(n_f,bool);mb=np.zeros(n_f,bool)
            ea[:e_both]=True;eb[:e_both]=True
            ea[e_both:e_both+e_a]=True;eb[e_both+e_a:e_both+e_a+e_b]=True
            ma[:m_both]=True;mb[:m_both]=True
            ma[m_both:m_both+m_a]=True;mb[m_both+m_a:m_both+m_a+m_b]=True
            return dict(
                technical_fault=tech,partition_conservation_ok=part_ok,standing_tick0_parity_ok=st0_ok,
                pair_init_and_crn_verified=pair_ok,clock_and_substeps_verified=clk_ok,
                dispatched_controls_exact=disp_ok,n_fallen_pairs=n_f,
                pair_records=dict(a_ep1_e_dwell3=ea,b_ep1_e_dwell3=eb,a_ep1_m_dwell3=ma,b_ep1_m_dwell3=mb,
                    a_ep1_e_hits=ea.astype(np.int16),b_ep1_e_hits=eb.astype(np.int16),
                    a_ep1_m_hits=ma.astype(np.int16),b_ep1_m_hits=mb.astype(np.int16)),
                cells=dict(
                    A_fallen=dict(fatal_rate=ff_a),B_fallen=dict(fatal_rate=ff_b),
                    A_standing=dict(fatal_rate=sf_a,nf_bilateral_rate=sb_a),
                    B_standing=dict(fatal_rate=sf_b,nf_bilateral_rate=sb_b)))
        # 1) EARLY pass -> GO_REVIEW_STAGE_I_TRAINING (tag EARLY, training_authorized=False)
        s_e=b.humanup_m1_p3_paired_score(make_probe(e_a=1,e_b=6,e_both=2))
        self.assertEqual(s_e['status'],'GO_REVIEW_STAGE_I_TRAINING')
        self.assertEqual(s_e['progress_tag'],'EARLY')
        self.assertFalse(s_e['training_authorized']);self.assertFalse(s_e['scientific_recovery'])
        self.assertEqual(s_e['progress']['E_dwell3']['b_only'],6)
        self.assertEqual(s_e['progress']['E_dwell3']['a_only'],1)
        # 2) MICRO pass when E ties (0 vs 0) and M has B-only>=5, B-only - A-only>=5
        s_m=b.humanup_m1_p3_paired_score(make_probe(m_a=2,m_b=7))
        self.assertEqual(s_m['status'],'GO_REVIEW_STAGE_I_TRAINING')
        self.assertEqual(s_m['progress_tag'],'MICRO')
        # 3) E regression (E: A=1, B=0) blocks MICRO even when M has B-only=10!
        s_reg=b.humanup_m1_p3_paired_score(make_probe(e_a=1,e_b=0,m_b=10))
        self.assertEqual(s_reg['status'],'HOLD_NO_VALID_PROGRESS')
        self.assertFalse(s_reg['progress']['e_no_regression'])
        # 4) A-only motion flagged cleanly without forcing B
        s_a=b.humanup_m1_p3_paired_score(make_probe(e_a=6,e_b=0))
        self.assertEqual(s_a['status'],'HOLD_NO_VALID_PROGRESS')
        self.assertTrue(s_a['progress']['a_alone_motion_flag'])
        # 5) Zero progress -> HOLD_NO_VALID_PROGRESS
        s_0=b.humanup_m1_p3_paired_score(make_probe())
        self.assertEqual(s_0['status'],'HOLD_NO_VALID_PROGRESS')
        # 6) Large discordant count (>1000) McNemar p-value does not overflow float64!
        s_big=b.humanup_m1_p3_paired_score(make_probe(m_a=600,m_b=605))
        self.assertEqual(s_big['status'],'GO_REVIEW_STAGE_I_TRAINING')
        self.assertTrue(0.<=s_big['progress']['M_dwell3']['mcnemar_exact_p']<=1.)
        # 7) Every relative safety breach -> HOLD_RELATIVE_SAFETY even with strong EARLY progress
        for kw in (dict(ff_a=.02,ff_b=.051),dict(ff_a=.08,ff_b=.101),
                   dict(sf_a=.03,sf_b=.041),dict(sb_a=.65,sb_b=.629)):
            sr=b.humanup_m1_p3_paired_score(make_probe(e_b=10,**kw))
            self.assertEqual(sr['status'],'HOLD_RELATIVE_SAFETY')
            self.assertFalse(sr['relative_safety_ok'])
        # 8) Technical / frozen-state faults have highest precedence -> HOLD_TECHNICAL
        for kw in (dict(tech=True),dict(part_ok=False),dict(st0_ok=False),dict(pair_ok=False),dict(clk_ok=False),dict(disp_ok=False)):
            st=b.humanup_m1_p3_paired_score(make_probe(e_b=10,ff_b=.20,**kw))
            self.assertEqual(st['status'],'HOLD_TECHNICAL')
        st_frz=b.humanup_m1_p3_paired_score(make_probe(e_b=10),frozen_state_verified=False)
        self.assertEqual(st_frz['status'],'HOLD_TECHNICAL')


class HumanUPM1Stage1EnvMapTest(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I — HumanUP Environment Mapping (Candidate B ONLY).
    ZERO native simulation, ZERO GPU/MJX, ZERO PPO/optimizer execution.
    """
    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP3Test._fake_jax()

    @staticmethod
    def _g1_real_limits():
        # Exact 23-joint G1 limits from authenticated M1 model (radians)
        return np.asarray([
            [-2.5307, 2.8798], [-0.5236, 2.9671], [-2.7576, 2.7576], [-0.087267, 2.8798],
            [-0.87267, 0.5236], [-0.2618, 0.2618],
            [-2.5307, 2.8798], [-2.9671, 0.5236], [-2.7576, 2.7576], [-0.087267, 2.8798],
            [-0.87267, 0.5236], [-0.2618, 0.2618],
            [-2.618, 2.618], [-0.52, 0.52], [-0.52, 0.52],
            [-3.0892, 2.6704], [-1.5882, 2.2515], [-2.618, 2.618], [-1.0472, 2.0944],
            [-3.0892, 2.6704], [-2.2515, 1.5882], [-2.618, 2.618], [-1.0472, 2.0944],
        ],dtype=np.float32)

    def test_historical_act_check_archive_auth_and_tamper(self):
        act_p=os.environ.get('HUMANUP_M1_ACT_CHECK_ARCHIVE')
        if not act_p:self.skipTest('exact historical actuator check archive (wP9JR4A7) required')
        msha='118fd146adcc6e67c853b1076e1d0f564b08359ccf820e1c8a91ee8e0369c517'
        ssha='7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075'
        ev=b.humanup_m1_act_check_historical_ref(act_p,msha,ssha)
        self.assertEqual(ev['status'],'HOLD_TECHNICAL')  # NEVER rewritten to PASS!
        self.assertEqual(ev['source'],b.HUMANUP_M1_S1_ENV_PARENT)
        self.assertEqual(ev['plan_sha256'],b.HUMANUP_M1_ACT_CHECK_DIGEST)
        self.assertTrue(ev['descriptive_historical_reference_not_matched_counterfactual'])
        self.assertGreater(float(ev['standing_tick0_max_abs_qpos']),1e-5)
        self.assertEqual(float(ev['standing_tick0_max_abs_a_env']),0.0)
        self.assertEqual(ev['historical_summary']['A_fallen_joint_fault'],304)
        self.assertEqual(ev['historical_summary']['B_fallen_joint_fault'],4877)
        # Tamper rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(act_p).read_bytes());bad[-19]^=1
            bp=Path(tmp)/'bad_act.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_ACT_CHECK_HIST_HASH'):
                b.humanup_m1_act_check_historical_ref(bp,msha,ssha)
        # Model hash mismatch rejected
        with self.assertRaisesRegex(RuntimeError,'M1_ACT_CHECK_HIST_PIN:model.json'):
            b.humanup_m1_act_check_historical_ref(act_p,'0'*64,ssha)
        # Substituting another archive rejected
        p3=os.environ.get('HUMANUP_M1_P3_RUN_ARCHIVE')
        if p3:
            with self.assertRaisesRegex(RuntimeError,'M1_ACT_CHECK_HIST_FILE'):
                b.humanup_m1_act_check_historical_ref(p3,msha,ssha)

    def test_stage1_joint_envelope_bounds_and_source_reward_formula(self):
        joints=list(b.tr.HUMANUP_JOINTS)
        lim=self._g1_real_limits()
        vec,man=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        self.assertEqual(vec.shape,(23,))
        self.assertIn('simulation-only',man['scope'])
        self.assertEqual(len(man['per_joint']),23)
        self.assertAlmostEqual(float(vec[5]),0.015*0.5236,places=6)   # left_ankle_roll
        self.assertAlmostEqual(float(vec[11]),0.015*0.5236,places=6)  # right_ankle_roll
        self.assertAlmostEqual(float(vec[13]),0.015*1.04,places=6)    # waist_roll
        self.assertAlmostEqual(float(vec[14]),0.015*1.04,places=6)    # waist_pitch
        for i in range(23):
            span=float(lim[i,1]-lim[i,0])
            soft_m=0.025*span
            self.assertAlmostEqual(float(vec[i]),min(0.020,0.015*span),places=6)
            self.assertGreater(float(vec[i]),0.00025)
            self.assertLess(float(vec[i]),soft_m)
            self.assertLessEqual(float(vec[i]),0.020+1e-7)
        with self.assertRaisesRegex(ValueError,'M1_STAGE1_ENV_JOINTS_ORDER'):
            b.rt.humanup_m1_stage1_joint_envelope(list(reversed(joints)),lim)
        with self.assertRaisesRegex(ValueError,'M1_STAGE1_ENV_LIMIT_ABI'):
            b.rt.humanup_m1_stage1_joint_envelope(joints,lim[:22])
        # Exact upstream dof_pos_limits reward formula on actual q (no duplicate term!)
        mid=.5*(lim[:,0]+lim[:,1]);q_in=mid.copy()
        kw=dict(qd=np.zeros(23,np.float32),last_qd=np.zeros(23,np.float32),tau=np.zeros(23,np.float32),
            limits=lim,torque_limits=np.full(23,50.,np.float32),default=np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32),
            action=np.zeros(23,np.float32),last_action=np.zeros(23,np.float32),base_z=np.float32(.06),
            last_base_z=np.float32(.06),head_z=np.float32(.10),gravity=np.array([0.,0.,-1.],np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.zeros((2,3),np.float32),feet_gravity=np.zeros((2,3),np.float32),
            feet_velocity=np.zeros((2,3),np.float32),feet_force=np.zeros((2,3),np.float32),
            last_feet_force=np.zeros((2,3),np.float32),regularization=np.float32(1.))
        _,raw0,w0=b.tr.humanup_m1_reward(np,q=q_in,fatal=np.asarray(False),**kw)
        self.assertEqual(float(raw0['dof_pos_limits']),0.)
        self.assertEqual(float(w0['dof_pos_limits']),0.)
        self.assertEqual(float(w0['termination']),0.)
        # Small residual 0.001 rad beyond waist_pitch lower limit (-0.52 -> -0.521): soft_margin = 0.025*1.04 = 0.026
        q_res=mid.copy();q_res[14]=float(lim[14,0])-0.001
        _,raw1,w1=b.tr.humanup_m1_reward(np,q=q_res,fatal=np.asarray(False),**kw)
        exp_raw=0.025*(float(lim[14,1]-lim[14,0]))+0.001
        self.assertAlmostEqual(float(raw1['dof_pos_limits']),exp_raw,places=6)
        self.assertAlmostEqual(float(w1['dof_pos_limits']),-5.0*0.02*1.0*exp_raw,places=6)
        self.assertEqual(float(w1['termination']),0.)
        _,raw_f,w_f=b.tr.humanup_m1_reward(np,q=q_res,fatal=np.asarray(True),**kw)
        self.assertAlmostEqual(float(w_f['termination']),-500.0*0.02,places=5)
        self.assertAlmostEqual(float(raw_f['dof_pos_limits']),exp_raw,places=6)
        # Local q_target clamp explicitly retained alongside raw clip +/-10
        qdef=np.concatenate([np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32),np.zeros(6,np.float32)])
        lo=np.concatenate([lim[:,0],np.zeros(6,np.float32)])
        hi=np.concatenate([lim[:,1],np.zeros(6,np.float32)])
        act=b.tr.humanup_m1_action(np,np.full(23,-15.,np.float32),qdef,np.arange(23,dtype=np.int32),lo,hi)
        np.testing.assert_allclose(act['clipped'],-10.,atol=1e-6)
        np.testing.assert_allclose(act['target'][:23],np.clip(qdef[:23]-5.,lim[:,0],lim[:,1]),atol=1e-6)
        self.assertGreater(float(act['clamp_excess'][14]),0.)

    def test_stage1_native_env_20substep_timing_joint_envelope_and_work(self):
        from dataclasses import dataclass, replace
        import sys, types
        from unittest import mock
        jax=self._fake_jax()
        def _scan_len(f,init,xs,length=None):
            c=init;ys=[]
            seq=[None]*length if xs is None else xs
            for x in seq:c,y=f(c,x);ys.append(y)
            return c,ys
        jax.lax=SimpleNamespace(
            cond=lambda pred,tf,ff,operand=None:tf(operand) if bool(pred) else ff(operand),
            scan=_scan_len,
            stop_gradient=lambda x:x)
        jax.random.randint=lambda k,sh,lo,hi:np.zeros(sh,np.int32)+lo
        joints=list(b.tr.HUMANUP_JOINTS)
        lim=self._g1_real_limits()
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        mid=.5*(lim[:,0]+lim[:,1])

        @dataclass
        class FakeContact:
            geom:object;dim:object;efc_address:object;dist:object;includemargin:object;frame:object;friction:object
        @dataclass
        class FakeData:
            qpos:object;qvel:object;ctrl:object;time:object;qfrc_actuator:object;qfrc_applied:object
            xfrc_applied:object;qacc:object;qfrc_bias:object;qfrc_passive:object;qfrc_constraint:object
            qfrc_smooth:object;subtree_com:object;geom_xpos:object;geom_xmat:object;xpos:object
            xmat:object;cvel:object;site_xpos:object;site_xmat:object;efc_force:object;contact:object
            def replace(self,**kw):return replace(self,**kw)
        @dataclass
        class FakeState:
            data:object;obs:object;reward:object;done:object;metrics:object;info:object
            def replace(self,**kw):return replace(self,**kw)

        class FakeMjxEnv:
            def __init__(self,cfg):self._cfg=cfg

        def make_data(qpos=None,qvel=None,ctrl=None,t=0.,root_vx=0.,ggap=.01,guard_d=.05):
            qp=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()]) if qpos is None else qpos.copy()
            qv=np.zeros(29,np.float32) if qvel is None else qvel.copy()
            ct=np.zeros(23,np.float32) if ctrl is None else ctrl.copy()
            g_xpos=np.zeros((4,3),np.float32);g_xpos[1,2]=ggap+.02  # floor z=0, capsule r=0.02, half=0
            g_xmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(4,1))
            xpos=np.zeros((4,3),np.float32);xpos[1,2]=qp[2]
            xmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(4,1))
            cvel=np.zeros((4,6),np.float32);cvel[1,3]=root_vx
            s_xpos=np.zeros((4,3),np.float32);s_xpos[2,2]=qp[2]+.1;s_xpos[3,2]=qp[2]+.15
            s_xmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(4,1))
            contact=FakeContact(
                geom=np.array([[0,1],[2,3]],np.int32),dim=np.array([3,3],np.int32),
                efc_address=np.array([0,3],np.int32),dist=np.array([ggap,guard_d],np.float32),
                includemargin=np.zeros(2,np.float32),
                frame=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(2,1)),
                friction=np.ones((2,5),np.float32))
            qfrc_act=np.concatenate([np.zeros(6,np.float32),ct])
            return FakeData(qpos=qp,qvel=qv,ctrl=ct,time=np.float32(t),qfrc_actuator=qfrc_act,
                qfrc_applied=np.zeros(29,np.float32),xfrc_applied=np.zeros((4,6),np.float32),
                qacc=np.zeros(29,np.float32),qfrc_bias=np.zeros(29,np.float32),
                qfrc_passive=np.zeros(29,np.float32),qfrc_constraint=np.zeros(29,np.float32),
                qfrc_smooth=np.zeros(29,np.float32),subtree_com=np.zeros((4,3),np.float32),
                geom_xpos=g_xpos,geom_xmat=g_xmat,xpos=xpos,xmat=xmat,cvel=cvel,
                site_xpos=s_xpos,site_xmat=s_xmat,efc_force=np.zeros(6,np.float32),contact=contact)

        scenario={'name':'nominal','sub':0}
        def fake_step(mm,d):
            scenario['sub']+=1;s=scenario['sub']
            qp=d.qpos.copy();qv=d.qvel.copy();qv[6:]=0.5  # known constant qd=0.5 rad/s for exact work check!
            rvx=0.;gg=.01;gd=.05
            nm=scenario['name']
            if nm=='transient_task' and s==5:rvx=3.2
            elif nm=='endpoint_task' and s==20:rvx=3.1
            elif nm=='small_joint_res' and s>=4:qp[7+14]=float(lim[14,0])-0.001
            elif nm=='severe_joint' and s==6:qp[7+14]=float(lim[14,0])-0.025
            elif nm=='hard_pen' and s==7:gg=-0.004
            elif nm=='severe_root' and s==8:rvx=12.0
            return make_data(qp,qv,d.ctrl,float(d.time)+0.001,root_vx=rvx,ggap=gg,guard_d=gd)
        fake_mjx=SimpleNamespace(put_model=lambda m:m,step=fake_step,forward=lambda mm,d:d)
        fake_mjx_env=SimpleNamespace(MjxEnv=FakeMjxEnv,State=FakeState,
            init=lambda mm,qpos,qvel,ctrl:make_data(qpos,qvel,ctrl,0.))
        fake_cfg=SimpleNamespace(ConfigDict=lambda d:d)
        fake_model=SimpleNamespace(
            opt=SimpleNamespace(timestep=b.tr.HUMANUP_M1_PHYSICS_DT),
            nbody=4,ngeom=4,body_rootid=np.zeros(4,np.int32),geom_bodyid=np.array([0,1,2,3],np.int32),
            geom_size=np.array([[0.,0.,0.],[.02,0.,0.],[.02,0.,0.],[.02,0.,0.]],np.float32),
            geom_pos=np.zeros((4,3),np.float32))
        q0=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()])
        bank=dict(qpos=q0[None,:],qvel=np.zeros((1,29),np.float32),ctrl=np.zeros((1,23),np.float32))
        receipt=dict(
            physics_clock=dict(sim_dt=b.tr.HUMANUP_M1_PHYSICS_DT,decimation=20,control_dt=b.tr.HUMANUP_M1_CONTROL_DT),
            limits=lim,source_reward_limits=lim,caps=np.full(23,50.,np.float32),
            kp=np.full(23,10.,np.float32),kd=np.full(23,1.,np.float32),
            floor_id=0,ground_ids=[1],guard_ids=[[2,3]],foot_bodies=[2,3],foot_sites=[0,1],
            head_sites=[2,3],pelvis_body=1,bodyweight_n=327.)
        def fake_contact(jp,efc_f,geom,dim,addr,dist,margin,frame,fric,gb,nbody):
            return dict(body_net=np.zeros((nbody,3),np.float32),unknown_active=np.zeros(len(geom),bool),
                valid=np.ones(len(geom),bool),normal=np.zeros(len(geom),np.float32))

        fake_mp=types.ModuleType('mujoco_playground');fake_mp_src=types.ModuleType('mujoco_playground._src')
        fake_mp_src.mjx_env=fake_mjx_env;fake_mp._src=fake_mp_src
        fake_mlc=types.ModuleType('ml_collections');fake_mlc.config_dict=fake_cfg
        mods={'mujoco_playground':fake_mp,'mujoco_playground._src':fake_mp_src,
              'mujoco_playground._src.mjx_env':fake_mjx_env,'ml_collections':fake_mlc}
        with mock.patch.dict(sys.modules,mods):
            env_s1,_=b.rt.humanup_m1_native_environment(jax,np,fake_mjx,fake_model,bank,receipt,
                fake_contact,b.HUMANUP_M1_R2_GATES,r5=True,stage1_env_mapping=True,joint_abort_vec=j_abort)
            env_old,_=b.rt.humanup_m1_native_environment(jax,np,fake_mjx,fake_model,bank,receipt,
                fake_contact,b.HUMANUP_M1_R2_GATES,r5=True,stage1_env_mapping=False)
            act0=np.zeros(23,np.float32)

            # (a) Early transient task speed >2.5 at substep 5, settled at step 20 -> nonterminal, 20 substeps, shadow logged!
            st0=env_s1.reset(jax.random.PRNGKey(0))
            scenario.update(name='transient_task',sub=0)
            st_a=env_s1.step(st0,act0)
            self.assertEqual(int(st_a.info['m1_substeps']),20)
            self.assertEqual(float(st_a.done),0.0)
            self.assertFalse(bool(st_a.info['m1_source_fault']));self.assertFalse(bool(st_a.info['m1_physical_fault']))
            self.assertEqual(int(st_a.info['m1_shadow_first_substep']),5)
            self.assertEqual(int(st_a.info['m1_shadow_first_reason']),2)
            self.assertEqual(int(st_a.info['m1_shadow_task_substeps']),1)
            self.assertEqual(float(st_a.info['m1_weighted_reward']['termination']),0.0)

            # (a') Contrast: default legacy strict mode STILL aborts at substep 5 on exact same transient!
            st_old0=env_old.reset(jax.random.PRNGKey(0))
            scenario.update(name='transient_task',sub=0)
            st_old=env_old.step(st_old0,act0)
            self.assertEqual(int(st_old.info['m1_substeps']),5)
            self.assertEqual(float(st_old.done),1.0)
            self.assertTrue(bool(st_old.info['m1_physical_fault']))

            # (b) Endpoint task speed >2.5 at substep 20 -> source_fault=True, 20 substeps, termination=-10
            scenario.update(name='endpoint_task',sub=0)
            st_b=env_s1.step(st0,act0)
            self.assertEqual(int(st_b.info['m1_substeps']),20)
            self.assertEqual(float(st_b.done),1.0)
            self.assertTrue(bool(st_b.info['m1_source_fault']));self.assertFalse(bool(st_b.info['m1_physical_fault']))
            self.assertAlmostEqual(float(st_b.info['m1_weighted_reward']['termination']),-10.0,places=5)

            # (c) Small joint residual 0.001 rad within envelope -> continues 20 substeps, exact dof_pos_limits penalty & shadow joint 14
            scenario.update(name='small_joint_res',sub=0)
            st_c=env_s1.step(st0,act0)
            self.assertEqual(int(st_c.info['m1_substeps']),20)
            self.assertEqual(float(st_c.done),0.0)
            self.assertFalse(bool(st_c.info['m1_hard_joint_fault']));self.assertFalse(bool(st_c.info['m1_physical_fault']))
            self.assertEqual(int(st_c.info['m1_shadow_first_substep']),4)
            self.assertEqual(int(st_c.info['m1_shadow_first_reason']),1)
            self.assertEqual(int(st_c.info['m1_shadow_first_joint']),14)
            self.assertEqual(int(st_c.info['m1_shadow_joint_substeps']),17)
            exp_dpl=-5.0*0.02*(0.025*1.04+0.001)
            self.assertAlmostEqual(float(st_c.info['m1_weighted_reward']['dof_pos_limits']),exp_dpl,places=5)

            # (d) Severe joint excess (> hard_abort_vec) at substep 6 -> immediate abort at 6!
            scenario.update(name='severe_joint',sub=0)
            st_d=env_s1.step(st0,act0)
            self.assertEqual(int(st_d.info['m1_substeps']),6)
            self.assertEqual(float(st_d.done),1.0)
            self.assertTrue(bool(st_d.info['m1_physical_fault']));self.assertTrue(bool(st_d.info['m1_hard_joint_fault']))
            self.assertFalse(bool(st_d.info['m1_source_fault']))

            # (e) Hard penetration & severe root sanity -> immediate abort at actual substep!
            scenario.update(name='hard_pen',sub=0)
            st_e1=env_s1.step(st0,act0)
            self.assertEqual(int(st_e1.info['m1_substeps']),7);self.assertTrue(bool(st_e1.info['m1_hard_pen_fault']))
            scenario.update(name='severe_root',sub=0)
            st_e2=env_s1.step(st0,act0)
            self.assertEqual(int(st_e2.info['m1_substeps']),8);self.assertTrue(bool(st_e2.info['m1_hard_severe_root_fault']))

            # (f) Timeout at tick 500 + exact true 1ms integrated mechanical work sum(tau*qd*0.001)
            st_pre500=st0.replace(info={**st0.info,'m1_tick':np.int32(499)})
            scenario.update(name='nominal',sub=0)
            st_to=env_s1.step(st_pre500,act0)
            self.assertTrue(bool(st_to.info['m1_timeout']));self.assertEqual(float(st_to.done),0.0)
            # First substep uses qd_prior=0 -> tau0=10*(qdef-mid); subsequent 19 use qd=0.5 -> tau1=10*(qdef-mid)-0.5;
            # qd_next=0.5 on all 20 substeps -> exact work = (tau0 + 19*tau1)*0.5*0.001!
            qdef_np=np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)
            t0=np.clip(10.*(qdef_np-mid),-50.,50.);t1=np.clip(10.*(qdef_np-mid)-.5,-50.,50.)
            exp_work=(t0+19.*t1)*0.5*0.001
            np.testing.assert_allclose(st_to.info['m1_work_signed'],exp_work,atol=1e-5)

    def test_stage1_env_map_probe_b_only_direct_gaussian_shadow_and_witnesses(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        joints=list(b.tr.HUMANUP_JOINTS)
        lim=self._g1_real_limits()
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        params=dict(std=np.ones(23,np.float32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}

        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)

        def make_tpl(idx,rz,hz):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            gload=np.array([320.,0.,0.,0.,0.,0.,0.] if idx==4 else [0.,0.,120.,200.,0.,0.,0.],np.float32)
            fload=np.array([160.,160.] if idx==4 else [0.,0.],np.float32)
            oload=np.float32(0. if idx==4 else 320.)
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(.1,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(rz,np.float32),head=np.asarray([hz,hz],np.float32),
                com_z=np.asarray(rz+.02,np.float32),up=np.asarray(1. if idx==4 else .44,np.float32),
                foot_load=fload,other_load=oload,ground_load=np.float32(320.),
                ground_group_load=gload,bw=np.asarray(327.,np.float32))
            qpos=np.concatenate([np.array([0.,0.,rz,1.,0.,0.,0.],np.float32),np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)])
            return State(Data(qpos,np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_regularization=np.float32(1.),
                    m1_clipped=np.zeros(23,np.float32),m1_last_torque=np.zeros(23,np.float32),
                    m1_target=np.zeros(23,np.float32),m1_source_target=np.zeros(23,np.float32),
                    m1_target_clamp=np.zeros(23,np.float32),
                    m1_raw_reward=dict(dof_pos_limits=np.float32(0.)),
                    m1_weighted_reward=dict(dof_pos_limits=np.float32(0.)),
                    m1_work_signed=np.zeros(23,np.float32),m1_work_pos=np.zeros(23,np.float32),
                    m1_work_abs=np.zeros(23,np.float32),
                    m1_tech_fault=np.asarray(False),m1_hard_joint_fault=np.asarray(False),
                    m1_hard_pen_fault=np.asarray(False),m1_hard_guard_fault=np.asarray(False),
                    m1_hard_chatter_fault=np.asarray(False),m1_hard_severe_root_fault=np.asarray(False),
                    m1_shadow_first_substep=np.int32(0),m1_shadow_first_reason=np.int32(0),
                    m1_shadow_first_joint=np.int32(-1),m1_shadow_joint_substeps=np.int32(0),
                    m1_shadow_task_substeps=np.int32(0),m1_shadow_joint_max_vec=np.zeros(23,np.float32),
                    m1_witness=w))
        f_tpl=make_tpl(0,.062,.090);s_tpl=make_tpl(4,.78,.95)

        def make_task(break_mode=None):
            call_t=[0];seen_a=[]
            def step(st,a_raw):
                t=call_t[0];call_t[0]+=1;seen_a.append(a_raw.copy())
                ticks=st.info['m1_tick']+1;n=len(ticks)
                w={k:np.array(v,copy=True) for k,v in st.info['m1_witness'].items()}
                phys=np.zeros(n,bool);src=np.zeros(n,bool);sub=np.full(n,20,np.int32)
                hj=np.zeros(n,bool);hp=np.zeros(n,bool);hg=np.zeros(n,bool);hc=np.zeros(n,bool);hs=np.zeros(n,bool);ht=np.zeros(n,bool)
                sh_sub=np.zeros(n,np.int32);sh_rsn=np.zeros(n,np.int32);sh_jnt=np.full(n,-1,np.int32)
                sh_js=np.zeros(n,np.int32);sh_ts=np.zeros(n,np.int32);sh_jv=np.zeros((n,23),np.float32)
                dpl_r=np.zeros(n,np.float32);dpl_w=np.zeros(n,np.float32)
                # Lane 0: joint-only shadow at t=1 (0.001 rad), survives & sustains E+M dwell across chunk boundary t=2,3,4,5 (source-only!)
                if t==1:
                    sh_sub[0]=7;sh_rsn[0]=1;sh_jnt[0]=14;sh_js[0]=14;sh_jv[0,14]=0.001
                    w['joint_excess'][0]=0.001;dpl_r[0]=0.027;dpl_w[0]=-0.0027
                if t in (2,3,4,5):
                    w['root_height'][0]=.095;w['head'][0,1]=.145
                    w['root_height'][1]=.092;w['head'][1,1]=.142  # Lane 1: clean legacy-strict E+M dwell4!
                else:
                    w['root_height'][0]=.062;w['head'][0,1]=.090
                    w['root_height'][1]=.062;w['head'][1,1]=.090
                # Lane 2: timing-only transient shadow at t=1, survives t=2..7 (>=3 post-trigger valid controls)
                if t==1:
                    sh_sub[2]=5;sh_rsn[2]=2;sh_ts[2]=3
                # Lane 3: hard joint abort at t=2 (substeps=9) with high rz/hz on fatal & post-reset ep2 -> MUST NOT credit ep1!
                if t==2:
                    phys[3]=True;hj[3]=True;sub[3]=9;sh_sub[3]=9;sh_rsn[3]=4;sh_jnt[3]=14;sh_jv[3,14]=0.025
                    w['joint_excess'][3]=0.025;w['root_height'][3]=.15;w['head'][3,1]=.22
                if t>=4:
                    w['root_height'][3]=.15;w['head'][3,1]=.22
                if break_mode=='partition' and t==1:w['ground_group_load'][0,0]+=5.0
                if break_mode=='accounting' and t==1:sub[4]=15  # substeps<20 without hard_phys -> fail closed!
                done=(phys|src).astype(np.float32)
                d=Data(st.data.qpos.copy(),np.full_like(st.data.qvel,.2),st.data.ctrl,st.data.time+.02)
                return State(d,st.obs,np.full(n,.1,np.float32),done,
                    {**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':sub,
                     'm1_physical_fault':phys,'m1_source_fault':src,'truncation':np.zeros(n,np.float32),
                     'm1_clipped':np.clip(a_raw,-10.,10.),'m1_last_torque':np.full((n,23),4.,np.float32),
                     'm1_raw_reward':dict(dof_pos_limits=dpl_r),'m1_weighted_reward':dict(dof_pos_limits=dpl_w),
                     'm1_work_signed':np.full((n,23),.02,np.float32),'m1_work_pos':np.full((n,23),.02,np.float32),
                     'm1_work_abs':np.full((n,23),.02,np.float32),
                     'm1_tech_fault':ht,'m1_hard_joint_fault':hj,'m1_hard_pen_fault':hp,
                     'm1_hard_guard_fault':hg,'m1_hard_chatter_fault':hc,'m1_hard_severe_root_fault':hs,
                     'm1_shadow_first_substep':sh_sub,'m1_shadow_first_reason':sh_rsn,'m1_shadow_first_joint':sh_jnt,
                     'm1_shadow_joint_substeps':sh_js,'m1_shadow_task_substeps':sh_ts,'m1_shadow_joint_max_vec':sh_jv,
                     'm1_witness':w})
            return SimpleNamespace(step=step),seen_a

        # Non-zero deterministic actor mean (+0.07) proves fresh mean is NOT assumed 0 and is added to eps!
        def fake_rma(jx,jp,p,o,uh):
            n=len(o)
            return np.full((n,23),.07,np.float32),np.zeros(n,np.float32),np.zeros((n,20),np.float32),np.zeros((n,20),np.float32)

        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_rma):
            t1,seen1=make_task(None)
            out1=b.rt.humanup_m1_stage1_env_map_probe(
                jax,np,t1,f_tpl,s_tpl,lim,gates,params,nm,nv,j_abort,
                n_fallen=6,n_standing=2,horizon=8,chunk_len=4,
                seed=b.rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=joints)
            # Re-run with identical seed -> exact deterministic action stream
            t2,seen2=make_task(None)
            out2=b.rt.humanup_m1_stage1_env_map_probe(
                jax,np,t2,f_tpl,s_tpl,lim,gates,params,nm,nv,j_abort,
                n_fallen=6,n_standing=2,horizon=8,chunk_len=4,
                seed=b.rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=joints)
            for a1,a2 in zip(seen1,seen2):np.testing.assert_array_equal(a1,a2)
            self.assertEqual(out1['mode'],'CANDIDATE_B_ONLY_HUMANUP_ENV_MAPPING')
            self.assertFalse(out1['technical_fault'])
            self.assertTrue(out1['partition_conservation_ok'])
            self.assertTrue(out1['reset_abi_verified'])
            self.assertEqual(out1['dispatched_controls'],8*8)
            self.assertGreater(out1['init_policy_witness']['fallen_det_mu_l2'],0.)
            self.assertTrue(out1['init_policy_witness']['direct_gaussian_no_anchor'])
            self.assertTrue(out1['init_policy_witness']['no_cp4_prior'])
            # Separated milestones & recovered opportunities
            f_ep1=out1['strata']['fallen']['first_episode']
            self.assertEqual(f_ep1['milestones_source_learning_valid']['E_dwell3_lanes'],2)  # lanes 0 & 1
            self.assertEqual(f_ep1['milestones_legacy_strict_valid']['E_dwell3_lanes'],1)    # lane 1 ONLY
            self.assertEqual(f_ep1['milestones_source_only_admitted_residual']['E_dwell3_lanes'],1)  # lane 0 ONLY
            self.assertEqual(f_ep1['recovered_opportunities']['joint_only_first']['sustained_ge3_post_trigger_lanes'],1)
            self.assertEqual(f_ep1['recovered_opportunities']['timing_only_first']['sustained_ge3_post_trigger_lanes'],1)
            self.assertEqual(f_ep1['recovered_opportunities']['all_old_triggers']['sustained_ge3_post_trigger_lanes'],2)
            # Lane 3 fatal/post-reset NEVER credited to ep1!
            rec=out1['first_episode_records']
            self.assertTrue(bool(rec['ep1_fatal'][3]));self.assertEqual(int(rec['ep1_len'][3]),3)
            self.assertEqual(int(rec['ep1_nf_len'][3]),2);self.assertEqual(int(rec['ep1_e_src_hits'][3]),0)
            self.assertGreater(out1['strata']['fallen']['secondary_episodes']['dispatched_controls'],0)
            # Witness traces include max violation & first hard joint fault
            wtags={row['lane_id']:row['tags'] for row in out1['witness_traces_index']}
            self.assertIn('fallen_first_hard_joint_witness',wtags[3])
            self.assertEqual(out1['strata']['fallen']['witness_indices']['global_max_joint_excess']['lane_id'],3)
            self.assertIn(3,wtags)
            # Partition & accounting breaches MUST fail closed!
            tb_p,_=make_task('partition')
            out_bp=b.rt.humanup_m1_stage1_env_map_probe(
                jax,np,tb_p,f_tpl,s_tpl,lim,gates,params,nm,nv,j_abort,
                n_fallen=6,n_standing=2,horizon=8,chunk_len=4,seed=1,joints=joints)
            self.assertTrue(out_bp['technical_fault']);self.assertFalse(out_bp['partition_conservation_ok'])
            tb_a,_=make_task('accounting')
            out_ba=b.rt.humanup_m1_stage1_env_map_probe(
                jax,np,tb_a,f_tpl,s_tpl,lim,gates,params,nm,nv,j_abort,
                n_fallen=6,n_standing=2,horizon=8,chunk_len=4,seed=1,joints=joints)
            self.assertTrue(out_ba['technical_fault']);self.assertFalse(out_ba['clock_and_substeps_verified'])

    def test_stage1_env_map_scorer_all_outcomes_and_launcher_contract(self):
        def make_probe(*,sust3=0,e_src=0,m_src=0,e_leg=0,m_leg=0,ep1_med=20.,h_le5=.10,h_jnt=.02,
                       tech=False,part_ok=True,reset_ok=True,clk_ok=True,disp_ok=True,
                       mode='CANDIDATE_B_ONLY_HUMANUP_ENV_MAPPING'):
            opp=dict(trigger_lanes=100,completed_trigger_control_lanes=sust3,completed_next_control_lanes=sust3,
                     sustained_ge3_post_trigger_lanes=sust3,sustained_ge3_post_trigger_rate=sust3/100.)
            return dict(
                mode=mode,technical_fault=tech,partition_conservation_ok=part_ok,reset_abi_verified=reset_ok,
                clock_and_substeps_verified=clk_ok,dispatched_controls_exact=disp_ok,
                strata=dict(
                    fallen=dict(
                        controls=dict(completed_20sub=1000,fatal_rate=.05,source_boundary_terminal=10),
                        dof_pos_limits_reward=dict(unscaled_raw_max=.05),
                        first_episode=dict(
                            survival_controls_dist=dict(median=ep1_med),
                            hard_phys_abort_le5_rate=h_le5,hard_joint_abort_rate=h_jnt,
                            recovered_opportunities=dict(all_old_triggers=opp,joint_only_first=opp,timing_only_first=opp),
                            milestones_source_learning_valid=dict(E_dwell3_lanes=e_src,M_dwell3_lanes=m_src),
                            milestones_legacy_strict_valid=dict(E_dwell3_lanes=e_leg,M_dwell3_lanes=m_leg),
                            milestones_source_only_admitted_residual=dict(E_dwell3_lanes=max(0,e_src-e_leg),M_dwell3_lanes=max(0,m_src-m_leg)))),
                    standing=dict(
                        controls=dict(fatal_rate=.01,source_boundary_terminal=2),
                        nf_bilateral_rate=.75,max_bilat_dwell=64,hard_abort_causes=dict(hard_joint_abort=0),
                        first_episode=dict(survival_controls_dist=dict(median=64.),survived_full_horizon_lanes=1500))))
        # 1) EARLY / MICRO / OPPORTUNITY_ONLY -> GO_REVIEW_STAGE_I_TRAINING (training_authorized=False ALWAYS)
        s_e=b.humanup_m1_stage1_env_map_score(make_probe(e_src=5,e_leg=2,sust3=10))
        self.assertEqual(s_e['status'],'GO_REVIEW_STAGE_I_TRAINING');self.assertEqual(s_e['evidence_tag'],'EARLY')
        self.assertFalse(s_e['training_authorized']);self.assertFalse(s_e['scientific_recovery'])
        s_m=b.humanup_m1_stage1_env_map_score(make_probe(m_src=6,sust3=10))
        self.assertEqual(s_m['status'],'GO_REVIEW_STAGE_I_TRAINING');self.assertEqual(s_m['evidence_tag'],'MICRO')
        s_o=b.humanup_m1_stage1_env_map_score(make_probe(sust3=5))
        self.assertEqual(s_o['status'],'GO_REVIEW_STAGE_I_TRAINING');self.assertEqual(s_o['evidence_tag'],'OPPORTUNITY_ONLY')
        # 2) <5 recovered lanes and <5 E/M -> HOLD_ENVIRONMENT_NO_PROGRESS
        s_np=b.humanup_m1_stage1_env_map_score(make_probe(sust3=4,e_src=2,m_src=4))
        self.assertEqual(s_np['status'],'HOLD_ENVIRONMENT_NO_PROGRESS')
        # 3) Hard-fault dominance overrides strong E/M!
        s_hc=b.humanup_m1_stage1_env_map_score(make_probe(e_src=20,ep1_med=4.,h_le5=.92))
        self.assertEqual(s_hc['status'],'HOLD_HARD_FAULT_DOMINATED')
        s_hj=b.humanup_m1_stage1_env_map_score(make_probe(e_src=20,h_jnt=.25))
        self.assertEqual(s_hj['status'],'HOLD_HARD_FAULT_DOMINATED')
        # 4) Technical / frozen / mode faults have highest precedence -> HOLD_TECHNICAL
        for kw in (dict(tech=True),dict(part_ok=False),dict(reset_ok=False),dict(clk_ok=False),
                   dict(disp_ok=False),dict(mode='PAIRED_AB')):
            st=b.humanup_m1_stage1_env_map_score(make_probe(e_src=20,h_jnt=.50,**kw))
            self.assertEqual(st['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_env_map_score(make_probe(e_src=20),frozen_state_verified=False)['status'],'HOLD_TECHNICAL')
        # 5) Launcher remains B-only --plan/--check and training HELD!
        sh=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        self.assertIn('TRAINING_HOLD_AWAITING_STAGE1_',sh)
        self.assertNotIn('--humanup-m1-ppo-p3-act-',sh)


class HumanUPM1Stage1HardFaultMapTest(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I — Hard-fault mapping (Candidate B ONLY).
    ZERO native simulation, ZERO GPU/MJX, ZERO PPO/optimizer execution.
    """
    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP3Test._fake_jax()

    @staticmethod
    def _g1_real_limits():
        return HumanUPM1Stage1EnvMapTest._g1_real_limits()

    def test_baseline_u0_archive_auth_and_tamper(self):
        u0=os.environ.get('HUMANUP_M1_S1_ENV_BASE_ARCHIVE')
        if not u0:self.skipTest('exact Stage I baseline B archive (u0fBB4dq) required')
        msha='118fd146adcc6e67c853b1076e1d0f564b08359ccf820e1c8a91ee8e0369c517'
        ssha='7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075'
        ev=b.humanup_m1_s1_env_baseline_ref(u0,msha,ssha)
        self.assertEqual(ev['status'],'HOLD_HARD_FAULT_DOMINATED')  # NEVER rewritten!
        self.assertEqual(ev['source'],b.HUMANUP_M1_S1_HF_PARENT)
        self.assertEqual(ev['plan_sha256'],b.HUMANUP_M1_S1_ENV_BASE_DIGEST)
        self.assertTrue(ev['descriptive_historical_reference_not_causal_counterfactual'])
        bs=ev['baseline_summary']
        self.assertEqual(bs['fallen_ep1_pen_lanes'],6488)
        self.assertEqual(bs['fallen_ep1_joint_lanes'],62)
        self.assertEqual(bs['fallen_ep1_guard_lanes'],8)
        self.assertEqual(bs['fallen_ep1_le5_lanes'],6552)
        self.assertEqual(bs['standing_ep1_median'],5.0)
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(u0).read_bytes());bad[-23]^=1
            bp=Path(tmp)/'bad_u0.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF_BASE_HASH'):
                b.humanup_m1_s1_env_baseline_ref(bp,msha,ssha)
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF_BASE_PIN:model.json'):
            b.humanup_m1_s1_env_baseline_ref(u0,'0'*64,ssha)
        act_p=os.environ.get('HUMANUP_M1_ACT_CHECK_ARCHIVE')
        if act_p:
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF_BASE_FILE'):
                b.humanup_m1_s1_env_baseline_ref(act_p,msha,ssha)

    def test_isolated_xml_overrides_floor_joint_solref_and_guard_coverage(self):
        import xml.etree.ElementTree as ET
        joints=list(b.tr.HUMANUP_JOINTS)
        lim=self._g1_real_limits()
        caps=np.full(23,50.,np.float64)
        # Build minimal authentic kinematic XML tree covering all 23 hinges, 6 fixed wrists,
        # 13 active source collision links (15 cylinders), and 4 legacy CP3 guard geoms.
        chain_spec=[
            ('pelvis',None,None),
            ('left_hip_pitch_link','pelvis','left_hip_pitch_joint'),
            ('left_hip_roll_link','left_hip_pitch_link','left_hip_roll_joint'),
            ('left_hip_yaw_link','left_hip_roll_link','left_hip_yaw_joint'),
            ('left_knee_link','left_hip_yaw_link','left_knee_joint'),
            ('left_ankle_pitch_link','left_knee_link','left_ankle_pitch_joint'),
            ('left_ankle_roll_link','left_ankle_pitch_link','left_ankle_roll_joint'),
            ('right_hip_pitch_link','pelvis','right_hip_pitch_joint'),
            ('right_hip_roll_link','right_hip_pitch_link','right_hip_roll_joint'),
            ('right_hip_yaw_link','right_hip_roll_link','right_hip_yaw_joint'),
            ('right_knee_link','right_hip_yaw_link','right_knee_joint'),
            ('right_ankle_pitch_link','right_knee_link','right_ankle_pitch_joint'),
            ('right_ankle_roll_link','right_ankle_pitch_link','right_ankle_roll_joint'),
            ('waist_yaw_link','pelvis','waist_yaw_joint'),
            ('waist_roll_link','waist_yaw_link','waist_roll_joint'),
            ('torso_link','waist_roll_link','waist_pitch_joint'),
            ('left_shoulder_pitch_link','torso_link','left_shoulder_pitch_joint'),
            ('left_shoulder_roll_link','left_shoulder_pitch_link','left_shoulder_roll_joint'),
            ('left_shoulder_yaw_link','left_shoulder_roll_link','left_shoulder_yaw_joint'),
            ('left_elbow_link','left_shoulder_yaw_link','left_elbow_joint'),
            ('left_wrist_roll_link','left_elbow_link','left_wrist_roll_joint'),
            ('left_wrist_pitch_link','left_wrist_roll_link','left_wrist_pitch_joint'),
            ('left_wrist_yaw_link','left_wrist_pitch_link','left_wrist_yaw_joint'),
            ('right_shoulder_pitch_link','torso_link','right_shoulder_pitch_joint'),
            ('right_shoulder_roll_link','right_shoulder_pitch_link','right_shoulder_roll_joint'),
            ('right_shoulder_yaw_link','right_shoulder_roll_link','right_shoulder_yaw_joint'),
            ('right_elbow_link','right_shoulder_yaw_link','right_elbow_joint'),
            ('right_wrist_roll_link','right_elbow_link','right_wrist_roll_joint'),
            ('right_wrist_pitch_link','right_wrist_roll_link','right_wrist_pitch_joint'),
            ('right_wrist_yaw_link','right_wrist_pitch_link','right_wrist_yaw_joint'),
        ]
        root_el=ET.Element('mujoco');wb=ET.SubElement(root_el,'worldbody')
        ET.SubElement(root_el,'contact');ET.SubElement(root_el,'actuator')
        body_els={};src_joints={}
        for bname,par,jname in chain_spec:
            parent_el=wb if par is None else body_els[par]
            bel=ET.SubElement(parent_el,'body',name=bname,pos='0 0 0',quat='1 0 0 0')
            body_els[bname]=bel
            if jname is not None:
                ET.SubElement(bel,'joint',name=jname)
                jtype='fixed' if 'wrist' in jname else 'revolute'
                src_joints[jname]=dict(parent=par,child=bname,type=jtype,origin=dict(xyz='0 0 0',rpy='0 0 0'))
        # Add legacy CP3 guard geoms on their exact links
        ET.SubElement(body_els['left_ankle_roll_link'],'geom',name='left_foot',type='box',size='.08 .03 .01')
        ET.SubElement(body_els['right_ankle_roll_link'],'geom',name='right_foot',type='box',size='.08 .03 .01')
        ET.SubElement(body_els['left_knee_link'],'geom',name='left_shin',type='capsule',size='.03 .08')
        ET.SubElement(body_els['right_knee_link'],'geom',name='right_shin',type='capsule',size='.03 .08')
        cyl=lambda r,l:dict(type='cylinder',origin=dict(xyz='0 0 0',rpy='0 0 0'),parameters=dict(radius=r,length=l))
        active_col={
            'left_hip_yaw_link':[cyl(.03,.2)],'left_knee_link':[cyl(.03,.15)],
            'left_ankle_roll_link':[cyl(.02,.15),cyl(.02,.15)],
            'right_hip_yaw_link':[cyl(.03,.2)],'right_knee_link':[cyl(.03,.15)],
            'right_ankle_roll_link':[cyl(.02,.15),cyl(.02,.15)],
            'torso_link':[cyl(.08,.35)],
            'left_shoulder_roll_link':[cyl(.03,.03)],'left_shoulder_yaw_link':[cyl(.03,.1)],'left_elbow_link':[cyl(.03,.15)],
            'right_shoulder_roll_link':[cyl(.03,.03)],'right_shoulder_yaw_link':[cyl(.03,.1)],'right_elbow_link':[cyl(.03,.15)],
        }
        spec=dict(source_mechanical=dict(joints=src_joints,active_collision=active_col),
                  head_frame=dict(parent='torso_link',joint_origin=dict(xyz='0 0 0',rpy='0 0 0'),
                                  inertial_origin=dict(xyz='0 0 0.4',rpy='0 0 0')))
        scene_raw=b'<mujoco><worldbody><geom name="floor" type="plane"/></worldbody></mujoco>'
        # 1) Default stage1_hf_map=False preserves exact historical XML (115 pairs, no solref/solreflimit overrides)
        rob0,_,rec0=b.tr.humanup_m1_teacher_xml(root_el,scene_raw,spec,lim,caps,stage1_hf_map=False)
        t0=ET.fromstring(rob0)
        p0=t0.find('contact').findall('pair')
        self.assertEqual(len(p0),115);self.assertTrue(rec0['guard_pairs_active'])
        self.assertTrue(all(x.get('solref') is None for x in p0))
        self.assertTrue(all(j.get('solreflimit') is None for j in t0.iter('joint')))
        # 2) Isolated stage1_hf_map=True applies ONLY 15 floor solref=[0.01,1], 23 joint solreflimit=[0.01,1], omits 3 guards (112 pairs)
        rob1,_,rec1=b.tr.humanup_m1_teacher_xml(root_el,scene_raw,spec,lim,caps,stage1_hf_map=True)
        t1=ET.fromstring(rob1)
        p1=t1.find('contact').findall('pair')
        self.assertEqual(len(p1),112);self.assertFalse(rec1['guard_pairs_active'])
        self.assertTrue(rec1['guard_self_coverage_verified'])
        self.assertEqual(len(rec1['mapped_self_pairs']),8)
        fl_p=[x for x in p1 if x.get('name','').startswith('m1_floor_')]
        sl_p=[x for x in p1 if x.get('name','').startswith('m1_self_')]
        gd_p=[x for x in p1 if x.get('name','').startswith('m1_guard_')]
        self.assertEqual(len(fl_p),15);self.assertEqual(len(sl_p),97);self.assertEqual(len(gd_p),0)
        self.assertTrue(all(x.get('solref')=='0.01 1' for x in fl_p))
        self.assertTrue(all(x.get('solref') is None for x in sl_p))
        j1=list(t1.iter('joint'))
        self.assertEqual(len(j1),23)
        self.assertTrue(all(j.get('solreflimit')=='0.01 1' for j in j1))
        # 3) Fail-closed guard coverage check: dropping 1 of the 8 cross-side foot/shin pairs fails coverage!
        ok_full,mapped,ledger=b.tr.humanup_m1_verify_guard_self_coverage(rec0['primitives'],rec0['self_pairs'])
        self.assertTrue(ok_full);self.assertEqual(len(mapped),8);self.assertEqual(len(ledger),3)
        broken_self=[sp for sp in rec0['self_pairs'] if set(sp)!={'m1_left_ankle_roll_link_0','m1_right_knee_link_0'}]
        ok_bad,_,bad_ledger=b.tr.humanup_m1_verify_guard_self_coverage(rec0['primitives'],broken_self)
        self.assertFalse(ok_bad)
        self.assertFalse(bad_ledger[1]['coverage_complete'])
        self.assertEqual(len(bad_ledger[1]['missing_self_pairs']),1)

    def test_lf0_analytic_capsule_gap_conditional_reset_repair_and_contact_class(self):
        # 1) Exact tilted-capsule analytic plane gap
        th=np.pi/4.
        R_vert=np.eye(3,dtype=np.float64)
        R_horiz=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]],dtype=np.float64)
        R_45=np.array([[np.cos(th),0.,np.sin(th)],[0.,1.,0.],[-np.sin(th),0.,np.cos(th)]],dtype=np.float64)
        pos=np.array([[0.,0.,.20],[0.,0.,.20],[0.,0.,.20]],dtype=np.float64)
        mats=np.stack([R_vert,R_horiz,R_45],axis=0)
        sz=np.array([[.03,.10],[.03,.10],[.03,.10]],dtype=np.float64)
        gaps=b.tr.humanup_m1_analytic_capsule_plane_gap(np,pos,mats,sz,0.0)
        np.testing.assert_allclose(gaps,[.20-.03-.10,.20-.03,.20-.03-.10*np.cos(th)],atol=1e-7)
        gaps_f=b.tr.humanup_m1_analytic_capsule_plane_gap(np,pos,mats,sz,0.05)
        np.testing.assert_allclose(gaps_f,gaps-0.05,atol=1e-7)
        # 2) Conditional LF0 minimal root-Z-only reset repair: NO-OP when within 3mm!
        qp=np.zeros((5,30),np.float64);qp[:4,2]=.0626;qp[4,2]=.7886;qp[:,3]=1.;qp[:,7:]=.123
        qp_noop,dec_noop=b.tr.humanup_m1_reset_bank_gap_decision([-.0012,-.0012,-.0012,-.0012,.0001],qp)
        self.assertFalse(dec_noop['correction_applied'])
        self.assertEqual(dec_noop['status'],'VALID_NO_CORRECTION_NEEDED')
        np.testing.assert_array_equal(qp_noop,qp)
        # Violating fallen slot (-4.2mm < -3mm) gets minimal +2.2mm Z-only shift to -2mm; standing untouched!
        qp_fix,dec_fix=b.tr.humanup_m1_reset_bank_gap_decision([-.0042,-.0042,-.0042,-.0042,.0001],qp)
        self.assertTrue(dec_fix['correction_applied'])
        self.assertEqual(dec_fix['status'],'MINIMAL_ROOT_Z_ONLY_APPLIED')
        np.testing.assert_allclose(qp_fix[:4,2]-qp[:4,2],.0022,atol=1e-9)
        self.assertEqual(qp_fix[4,2],qp[4,2])
        np.testing.assert_array_equal(qp_fix[:,:2],qp[:,:2])
        np.testing.assert_array_equal(qp_fix[:,3:],qp[:,3:])
        # Excessive shift (>10mm) MUST fail closed!
        with self.assertRaisesRegex(RuntimeError,'M1_RESET_REPAIR_EXCESSIVE_SHIFT'):
            b.tr.humanup_m1_reset_bank_gap_decision([-.025,-.025,-.025,-.025,.0],qp)
        # 3) LF0-R8 contact classifier (absent=0, loaded=1, proven_unloaded=2, invalid=3)
        # Include real MJX inactive contact slot (dist>0, valid=False because efc_address=-1, unknown_active=False -> MUST be cls=0!)
        dist=np.array([.002,.15,-.001,-.0002,-.001,-.001,-.002,-.001],np.float32)
        nrm=np.array([0.,0.,45.,0.,0.,-2.,0.,10.],np.float32)
        rvn=np.array([0.,0.,-.05,0.,.05,0.,-.01,0.],np.float32)
        val=np.array([True,False,True,True,True,True,True,False])
        unk=np.array([False,False,False,False,False,False,False,True])
        c=b.tr.humanup_m1_classify_contact_lf0(np,dist,nrm,rvn,val,unk)
        np.testing.assert_array_equal(c['cls'],[0,0,1,2,2,3,3,3])
        # Verify R43 treatment parity on candidate model (control gains equal while effective_binding_sha256 reflects candidate)
        jb=list(b.tr.HUMANUP_JOINTS)
        b_base=dict(joints=jb,kd=[10.]*23,kp=[40.]*23,caps=[20.]*23,tag='base')
        b_cand=dict(joints=jb,kd=[10.]*23,kp=[40.]*23,caps=[20.]*23,tag='hf_cand')
        _,t_base=b.humanup_m1_r43_treatment(b_base);_,t_cand=b.humanup_m1_r43_treatment(b_cand)
        self.assertNotEqual(t_base['effective_binding_sha256'],t_cand['effective_binding_sha256'])
        self.assertEqual({k:v for k,v in t_base.items() if k!='effective_binding_sha256'},
                         {k:v for k,v in t_cand.items() if k!='effective_binding_sha256'})
        # 4) Legacy geometric shadow kernel (box-box SAT + box-capsule)
        gpos=np.array([[0.,0.,0.],[.30,0.,0.],[0.,.30,0.],[.30,.30,0.]],np.float32)
        gmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(4,1))
        gsz=np.array([[.08,.03,.01],[.08,.03,.01],[.03,.08,0.],[.03,.08,0.]],np.float32)
        gids=np.array([[0,1],[0,3],[1,2]],np.int32)
        mg_sep,pg_sep=b.tr.humanup_m1_legacy_guard_geom_shadow(np,gpos,gmat,gsz,gids)
        self.assertGreater(float(mg_sep),0.10)  # well separated
        gpos_ov=gpos.copy();gpos_ov[1]=[.15,0.,0.]  # two boxes half-x=0.08 -> 1cm overlap!
        mg_ov,pg_ov=b.tr.humanup_m1_legacy_guard_geom_shadow(np,gpos_ov,gmat,gsz,gids)
        self.assertAlmostEqual(float(pg_ov[0]),-.01,places=5);self.assertLess(float(mg_ov),0.)

    def test_stage1_hf_native_env_pen_joint_mapped_self_and_lf0_fail_closed(self):
        from dataclasses import dataclass, replace
        import sys, types
        from unittest import mock
        jax=self._fake_jax()
        def _scan_len(f,init,xs,length=None):
            c=init;ys=[]
            seq=[None]*length if xs is None else xs
            for x in seq:c,y=f(c,x);ys.append(y)
            return c,ys
        jax.lax=SimpleNamespace(
            cond=lambda pred,tf,ff,operand=None:tf(operand) if bool(pred) else ff(operand),
            scan=_scan_len,stop_gradient=lambda x:x)
        jax.random.randint=lambda k,sh,lo,hi:np.zeros(sh,np.int32)+lo
        joints=list(b.tr.HUMANUP_JOINTS);lim=self._g1_real_limits()
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        mid=.5*(lim[:,0]+lim[:,1])

        @dataclass
        class FakeContact:
            geom:object;dim:object;efc_address:object;dist:object;includemargin:object;frame:object;friction:object;pos:object
        @dataclass
        class FakeData:
            qpos:object;qvel:object;ctrl:object;time:object;qfrc_actuator:object;qfrc_applied:object
            xfrc_applied:object;qacc:object;qacc_smooth:object;qfrc_bias:object;qfrc_passive:object;qfrc_constraint:object
            qfrc_smooth:object;subtree_com:object;geom_xpos:object;geom_xmat:object;xpos:object
            xmat:object;cvel:object;site_xpos:object;site_xmat:object;efc_force:object;efc_type:object
            efc_J:object;efc_aref:object;contact:object
            def replace(self,**kw):return replace(self,**kw)
        @dataclass
        class FakeState:
            data:object;obs:object;reward:object;done:object;metrics:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        class FakeMjxEnv:
            def __init__(self,cfg):self._cfg=cfg

        # Geoms: 0=floor, 1=ground_cap, 2=left_foot(box), 3=right_foot(box), 4=left_shin(cap), 5=right_shin(cap), 6..7=mapped self pair
        def make_data(qpos=None,t=0.,ggap=.01,ms_dist=.05,ms_norm=0.,ms_vn=0.,lf_overlap=False,jlim_f=0.,
                      fl_norm=100.,ms_res=0.,ms_row_vn=None,fl_res=0.,fl_vn=0.):
            qp=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()]) if qpos is None else qpos.copy()
            qv=np.zeros(29,np.float32);ct=np.zeros(23,np.float32)
            qv[0]=1.0  # unit velocity component to drive efc_J @ qvel deterministically
            g_xpos=np.zeros((8,3),np.float32);g_xpos[1,2]=ggap+.02
            g_xpos[2]=[0.,0.,.1];g_xpos[3]=[.05 if lf_overlap else .5,0.,.1]
            g_xpos[4]=[0.,.5,.2];g_xpos[5]=[.5,.5,.2]
            g_xpos[6]=[0.,0.,.3];g_xpos[7]=[0.,.5,.3]
            g_xmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(8,1))
            xpos=np.zeros((8,3),np.float32);xpos[1,2]=qp[2]
            xmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(8,1))
            cvel=np.zeros((8,6),np.float32);cvel[7,3]=ms_vn;cvel[1,3]=fl_vn
            s_xpos=np.zeros((4,3),np.float32);s_xpos[2,2]=qp[2]+.1;s_xpos[3,2]=qp[2]+.15
            s_xmat=np.tile(np.eye(3,dtype=np.float32).reshape(1,9),(4,1))
            frame1=np.eye(3,dtype=np.float32)
            contact=FakeContact(
                geom=np.array([[0,1],[6,7]],np.int32),dim=np.array([3,3],np.int32),
                efc_address=np.array([0,4],np.int32),dist=np.array([ggap,ms_dist],np.float32),
                includemargin=np.zeros(2,np.float32),
                frame=np.stack([frame1,frame1],axis=0).reshape(2,9),
                friction=np.ones((2,5),np.float32),pos=np.zeros((2,3),np.float32))
            efc_f=np.zeros(10,np.float32)
            efc_f[0:4]=fl_norm/4. if ggap<0. else 0.
            efc_f[4:8]=ms_norm/4.;efc_f[8]=jlim_f
            efc_t=np.array([6,6,6,6,6,6,6,6,3,0],np.int32)
            efc_J=np.zeros((10,29),np.float32)
            efc_J[0:4,0]=fl_vn
            efc_J[4:8,0]=(ms_vn if ms_row_vn is None else ms_row_vn)
            efc_J[8,6+14]=1.0  # waist_pitch joint limit jacobian row
            efc_aref=np.zeros(10,np.float32)
            efc_aref[0:4]=-fl_res
            efc_aref[4:8]=-ms_res
            return FakeData(qpos=qp,qvel=qv,ctrl=ct,time=np.float32(t),
                qfrc_actuator=np.zeros(29,np.float32),qfrc_applied=np.zeros(29,np.float32),
                xfrc_applied=np.zeros((8,6),np.float32),qacc=np.zeros(29,np.float32),
                qacc_smooth=np.zeros(29,np.float32),
                qfrc_bias=np.zeros(29,np.float32),qfrc_passive=np.zeros(29,np.float32),
                qfrc_constraint=np.zeros(29,np.float32),qfrc_smooth=np.zeros(29,np.float32),
                subtree_com=np.zeros((8,3),np.float32),geom_xpos=g_xpos,geom_xmat=g_xmat,
                xpos=xpos,xmat=xmat,cvel=cvel,site_xpos=s_xpos,site_xmat=s_xmat,
                efc_force=efc_f,efc_type=efc_t,efc_J=efc_J,efc_aref=efc_aref,contact=contact)

        sc={'name':'ok','sub':0}
        def fake_step(mm,d):
            sc['sub']+=1;s=sc['sub'];nm=sc['name']
            if nm=='pen_ok':return make_data(d.qpos,float(d.time)+.001,ggap=-.0029,jlim_f=11.5)
            if nm=='pen_bad' and s==4:return make_data(d.qpos,float(d.time)+.001,ggap=-.0031)
            if nm=='pen_bad_even_cert_zero' and s==2:
                return make_data(d.qpos,float(d.time)+.001,ggap=-.0035,fl_norm=0.,fl_res=.05,fl_vn=.05)
            if nm=='self_shallow':return make_data(d.qpos,float(d.time)+.001,ms_dist=-.0015,ms_norm=24.,lf_overlap=True)
            if nm=='self_cert_app':return make_data(d.qpos,float(d.time)+.001,ms_dist=-.0015,ms_norm=0.,ms_vn=-.05,ms_res=.02)
            if nm=='self_deep' and s==5:return make_data(d.qpos,float(d.time)+.001,ms_dist=-.0035,ms_norm=80.)
            if nm=='self_invalid' and s==3:return make_data(d.qpos,float(d.time)+.001,ms_dist=-.0020,ms_norm=0.,ms_vn=-.1,ms_res=-.01)
            if nm=='floor_invalid' and s==6:return make_data(d.qpos,float(d.time)+.001,ggap=-.0010,fl_norm=0.,fl_res=-.02,fl_vn=-.05)
            return make_data(d.qpos,float(d.time)+.001)

        fake_mjx=SimpleNamespace(put_model=lambda m:m,step=fake_step,forward=lambda mm,d:d)
        fake_mjx_env=SimpleNamespace(MjxEnv=FakeMjxEnv,State=FakeState,
            init=lambda mm,qpos,qvel,ctrl:make_data(qpos,0.))
        fake_cfg=SimpleNamespace(ConfigDict=lambda d:d)
        fake_model=SimpleNamespace(
            opt=SimpleNamespace(timestep=b.tr.HUMANUP_M1_PHYSICS_DT,cone=0),
            nbody=8,ngeom=8,body_rootid=np.zeros(8,np.int32),geom_bodyid=np.arange(8,dtype=np.int32),
            geom_size=np.array([[0.,0.,0.],[.02,0.,0.],[.08,.03,.01],[.08,.03,.01],
                                [.03,.08,0.],[.03,.08,0.],[.02,.075,0.],[.02,.075,0.]],np.float32),
            geom_pos=np.zeros((8,3),np.float32))
        q0=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()])
        bank=dict(qpos=q0[None,:],qvel=np.zeros((1,29),np.float32),ctrl=np.zeros((1,23),np.float32))
        receipt=dict(
            physics_clock=dict(sim_dt=b.tr.HUMANUP_M1_PHYSICS_DT,decimation=20,control_dt=b.tr.HUMANUP_M1_CONTROL_DT),
            limits=lim,source_reward_limits=lim,caps=np.full(23,50.,np.float32),
            kp=np.full(23,10.,np.float32),kd=np.full(23,1.,np.float32),
            floor_id=0,ground_ids=[1],guard_ids=[[2,3],[2,5],[3,4]],
            legacy_guard_ordered_ids=[[2,3],[2,5],[3,4]],
            mapped_self_ids=[[6,7]]*8,
            foot_bodies=[2,3],foot_sites=[0,1],head_sites=[2,3],pelvis_body=1,bodyweight_n=327.)
        def fake_contact(jp,efc_f,geom,dim,addr,dist,margin,frame,fric,gb,nbody):
            n=len(geom);nrm=np.array([float(np.sum(efc_f[0:4])),float(np.sum(efc_f[4:8]))],np.float32)
            return dict(body_net=np.zeros((nbody,3),np.float32),unknown_active=np.zeros(n,bool),
                valid=np.ones(n,bool),normal=nrm)
        fake_mp=types.ModuleType('mujoco_playground');fake_mp_src=types.ModuleType('mujoco_playground._src')
        fake_mp_src.mjx_env=fake_mjx_env;fake_mp._src=fake_mp_src
        fake_mlc=types.ModuleType('ml_collections');fake_mlc.config_dict=fake_cfg
        mods={'mujoco_playground':fake_mp,'mujoco_playground._src':fake_mp_src,
              'mujoco_playground._src.mjx_env':fake_mjx_env,'ml_collections':fake_mlc}
        with mock.patch.dict(sys.modules,mods):
            env,_=b.rt.humanup_m1_native_environment(jax,np,fake_mjx,fake_model,bank,receipt,
                fake_contact,b.HUMANUP_M1_R2_GATES,r5=True,stage1_env_mapping=True,
                joint_abort_vec=j_abort,stage1_hf_map=True)
            st0=env.reset(jax.random.PRNGKey(0));act0=np.zeros(23,np.float32)
            # (a) Exact 3mm boundary: -2.9mm passes & records efc_type==3 limit force + per-joint gen force; -3.1mm aborts at substep 4
            sc.update(name='pen_ok',sub=0);s1=env.step(st0,act0)
            self.assertEqual(int(s1.info['m1_substeps']),20);self.assertEqual(float(s1.done),0.0)
            self.assertAlmostEqual(float(s1.info['m1_jlim_efc_max']),11.5,places=4)
            self.assertAlmostEqual(float(s1.info['m1_jlim_gen_force_abs_max'][14]),11.5,places=4)
            sc.update(name='pen_bad',sub=0);s2=env.step(st0,act0)
            self.assertEqual(int(s2.info['m1_substeps']),4);self.assertTrue(bool(s2.info['m1_hard_pen_fault']))
            # (a2) Hard >3mm geometric pen STILL aborts even when floor contact is LF0 class 2 certified zero-load!
            sc.update(name='pen_bad_even_cert_zero',sub=0);s2z=env.step(st0,act0)
            self.assertEqual(int(s2z.info['m1_substeps']),2);self.assertTrue(bool(s2z.info['m1_hard_pen_fault']))
            self.assertFalse(bool(s2z.info['m1_tech_fault']))
            # (b) Shallow active loaded mapped self contact (-1.5mm, +24N) does NOT abort even with legacy shadow <0!
            sc.update(name='self_shallow',sub=0);s3=env.step(st0,act0)
            self.assertEqual(int(s3.info['m1_substeps']),20);self.assertEqual(float(s3.done),0.0)
            self.assertTrue(bool(s3.info['m1_mapped_self_active']));self.assertTrue(bool(s3.info['m1_mapped_self_loaded']))
            self.assertFalse(bool(s3.info['m1_hard_self_fault']));self.assertFalse(bool(s3.info['m1_hard_guard_fault']))
            self.assertLess(float(s3.info['m1_legacy_guard_shadow_gap']),0.)
            # (b2) LF0-R11 certified zero-load approaching mapped self (-1.5mm, 0N, res>=0, rel_vn<0 & row_mean<0) -> PASSES (shadow old heuristic WOULD have flagged!)
            sc.update(name='self_cert_app',sub=0);s3a=env.step(st0,act0)
            self.assertEqual(int(s3a.info['m1_substeps']),20);self.assertFalse(bool(s3a.info['m1_tech_fault']))
            self.assertTrue(bool(s3a.info['m1_ms_cert_app_any']));self.assertTrue(bool(s3a.info['m1_shadow_old_ms_inv']))
            # (c) Deep mapped self overlap (-3.5mm < -3mm) aborts immediately at substep 5!
            sc.update(name='self_deep',sub=0);s4=env.step(st0,act0)
            self.assertEqual(int(s4.info['m1_substeps']),5);self.assertTrue(bool(s4.info['m1_hard_self_fault']))
            self.assertEqual(float(s4.done),1.0)
            # (d) Negative-residual zero-load mapped self contact -> FAIL CLOSED tech_fault bit 5 at substep 3!
            sc.update(name='self_invalid',sub=0);s5=env.step(st0,act0)
            self.assertEqual(int(s5.info['m1_substeps']),3);self.assertTrue(bool(s5.info['m1_tech_fault']))
            self.assertEqual(int(s5.info['m1_first_tech_substep']),3)
            self.assertTrue(bool(int(s5.info['m1_tech_cause_bits'])&(1<<5)))
            # (e) Negative-residual zero-load FLOOR contact -> FAIL CLOSED tech_fault bit 6 at substep 6 (no blanket ignore)!
            sc.update(name='floor_invalid',sub=0);s6=env.step(st0,act0)
            self.assertEqual(int(s6.info['m1_substeps']),6);self.assertTrue(bool(s6.info['m1_tech_fault']))
            self.assertEqual(int(s6.info['m1_first_tech_substep']),6)
            self.assertTrue(bool(int(s6.info['m1_tech_cause_bits'])&(1<<6)))

    def test_stage1_hf_probe_telemetry_scorer_precedence_and_launcher(self):
        def make_probe(*,ep1_med=20.,ep1_nf_med=18.,ge32=.25,st_med=12.,e_src=0,m_src=0,
                       h_le5=.05,h_jnt=.02,h_self=.01,h_cht=0.,h_sr=0.,fl_inv=0,
                       tech=False,part_ok=True,reset_ok=True,clk_ok=True,disp_ok=True,
                       mode='CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING'):
            curve={f'ge_{k}':dict(lanes=int(ge32*6554),rate=ge32) for k in (1,5,10,20,32,64)}
            return dict(
                mode=mode,technical_fault=tech,partition_conservation_ok=part_ok,reset_abi_verified=reset_ok,
                clock_and_substeps_verified=clk_ok,dispatched_controls_exact=disp_ok,
                strata=dict(
                    fallen=dict(
                        controls=dict(completed_20sub=10000,fatal_rate=.05,source_boundary_terminal=10),
                        dof_pos_limits_reward=dict(unscaled_raw_max=.05),
                        hard_fault_mapping_diagnostics=dict(floor_lf0_invalid_controls=fl_inv),
                        first_episode=dict(
                            survival_controls_dist=dict(median=ep1_med),
                            valid_nonfatal_controls_dist=dict(median=ep1_nf_med),
                            nf_survival_curve=curve,
                            hard_phys_abort_le5_rate=h_le5,hard_joint_abort_rate=h_jnt,
                            hard_self_abort_rate=h_self,hard_chatter_abort_rate=h_cht,hard_severe_root_abort_rate=h_sr,
                            milestones_source_learning_valid=dict(E_dwell3_lanes=e_src,M_dwell3_lanes=m_src),
                            milestones_legacy_strict_valid=dict(status='UNKNOWN_LEGACY_GUARD_PAIR_REMOVED',E_dwell3_lanes=0,M_dwell3_lanes=0))),
                    standing=dict(
                        controls=dict(fatal_rate=.02,source_boundary_terminal=1),
                        nf_bilateral_rate=.75,max_bilat_dwell=64,hard_abort_causes=dict(hard_joint_abort=0),
                        hard_fault_mapping_diagnostics=dict(floor_lf0_invalid_controls=0),
                        first_episode=dict(survival_controls_dist=dict(median=st_med),
                            valid_nonfatal_controls_dist=dict(median=st_med),survived_full_horizon_lanes=1200))))
        # 1) GO_REVIEW_STAGE_I_TRAINING: EARLY, MICRO, OPPORTUNITY_ONLY (training_authorized=False ALWAYS)
        se=b.humanup_m1_stage1_hf_map_score(make_probe(e_src=5,ep1_nf_med=6.,ge32=.02))
        self.assertEqual(se['status'],'GO_REVIEW_STAGE_I_TRAINING');self.assertEqual(se['evidence_tag'],'EARLY')
        self.assertFalse(se['training_authorized']);self.assertFalse(se['scientific_recovery'])
        sm=b.humanup_m1_stage1_hf_map_score(make_probe(m_src=5,ep1_nf_med=6.,ge32=.02))
        self.assertEqual(sm['status'],'GO_REVIEW_STAGE_I_TRAINING');self.assertEqual(sm['evidence_tag'],'MICRO')
        so=b.humanup_m1_stage1_hf_map_score(make_probe(ep1_nf_med=10.,ge32=.10,st_med=5.))
        self.assertEqual(so['status'],'GO_REVIEW_STAGE_I_TRAINING');self.assertEqual(so['evidence_tag'],'OPPORTUNITY_ONLY')
        # 2) Below engineering screen & <5 E/M -> HOLD_ENVIRONMENT_NO_PROGRESS
        for kw in (dict(ep1_nf_med=9.5,ge32=.20),dict(ep1_nf_med=15.,ge32=.09),dict(ep1_nf_med=15.,ge32=.20,st_med=2.0)):
            snp=b.humanup_m1_stage1_hf_map_score(make_probe(**kw))
            self.assertEqual(snp['status'],'HOLD_ENVIRONMENT_NO_PROGRESS')
        # 3) Hard-fault dominance & migration override strong E/M!
        for kw in (dict(ep1_med=4.,h_le5=.91),dict(h_jnt=.25),dict(h_self=.25),dict(h_cht=.25),dict(h_sr=.25)):
            shf=b.humanup_m1_stage1_hf_map_score(make_probe(e_src=20,**kw))
            self.assertEqual(shf['status'],'HOLD_HARD_FAULT_DOMINATED')
        # 4) Technical / mapping-evidence / frozen / mode breaches have highest precedence -> HOLD_TECHNICAL
        for kw in (dict(tech=True),dict(part_ok=False),dict(reset_ok=False),dict(clk_ok=False),
                   dict(disp_ok=False),dict(mode='WRONG_MODE')):
            st=b.humanup_m1_stage1_hf_map_score(make_probe(e_src=20,h_self=.50,**kw))
            self.assertEqual(st['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf_map_score(make_probe(e_src=20),frozen_state_verified=False)['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf_map_score(make_probe(e_src=20),mapping_evidence_ok=False)['status'],'HOLD_TECHNICAL')
        # 5) Launcher static contract: HF5 --humanup-m1-s1-hf5-plan/check, training HELD, exact parent & archive env vars!
        sh=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        self.assertIn('--humanup-m1-s1-hf5-plan',sh);self.assertIn('--humanup-m1-s1-hf5-check',sh)
        self.assertIn('TRAINING_HOLD_AWAITING_STAGE1_HF5_REVIEW',sh)
        self.assertIn('IARL_HUMANUP_M1_S1_HF5_PLAN_SHA256',sh)
        self.assertIn('IARL_HUMANUP_M1_S1_HF4_ARCHIVE',sh)
        self.assertIn('parent=358893d10f14e3036ae895dcc83f19d7f9dcacaa',sh)
        self.assertIn('research/active_recovery/terrain_recovery.py',sh)
        self.assertIn('learning_signal_available',so['engineering_opportunity_screen'])
        self.assertNotIn('learning_signal_ok',so['engineering_opportunity_screen'])

    def test_stage1_hf_probe_e2e_unknown_legacy_strict_and_cooccurrence(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        joints=list(b.tr.HUMANUP_JOINTS);lim=self._g1_real_limits()
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        params=dict(std=np.ones(23,np.float32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,rz,hz):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            gload=np.array([320.,0.,0.,0.,0.,0.,0.] if idx==4 else [0.,0.,120.,200.,0.,0.,0.],np.float32)
            fload=np.array([160.,160.] if idx==4 else [0.,0.],np.float32)
            oload=np.float32(0. if idx==4 else 320.)
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(1.,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(rz,np.float32),head=np.asarray([hz,hz],np.float32),
                com_z=np.asarray(rz+.02,np.float32),up=np.asarray(1. if idx==4 else .44,np.float32),
                foot_load=fload,other_load=oload,ground_load=np.float32(320.),
                ground_group_load=gload,bw=np.asarray(327.,np.float32))
            qpos=np.concatenate([np.array([0.,0.,rz,1.,0.,0.,0.],np.float32),np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)])
            return State(Data(qpos,np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    truncation=np.float32(0.),m1_regularization=np.float32(1.),
                    m1_clipped=np.zeros(23,np.float32),m1_last_torque=np.zeros(23,np.float32),
                    m1_target=np.zeros(23,np.float32),m1_source_target=np.zeros(23,np.float32),
                    m1_target_clamp=np.zeros(23,np.float32),
                    m1_raw_reward=dict(dof_pos_limits=np.float32(0.)),
                    m1_weighted_reward=dict(dof_pos_limits=np.float32(0.)),
                    m1_work_signed=np.zeros(23,np.float32),m1_work_pos=np.zeros(23,np.float32),
                    m1_work_abs=np.zeros(23,np.float32),
                    m1_tech_fault=np.asarray(False),m1_tech_cause_bits=np.int32(0),m1_first_tech_substep=np.int32(0),
                    m1_hard_joint_fault=np.asarray(False),
                    m1_hard_pen_fault=np.asarray(False),m1_hard_guard_fault=np.asarray(False),
                    m1_hard_self_fault=np.asarray(False),m1_hard_chatter_fault=np.asarray(False),
                    m1_hard_severe_root_fault=np.asarray(False),
                    m1_mapped_self_gap=np.float32(1.),m1_mapped_self_analytic_gap=np.float32(1.),
                    m1_ms_analytic_neg_no_contact=np.asarray(False),
                    m1_mapped_self_normal_max=np.float32(0.),
                    m1_mapped_self_active=np.asarray(False),m1_mapped_self_loaded=np.asarray(False),
                    m1_legacy_guard_shadow_gap=np.float32(1.),m1_ground_deepest_idx=np.int32(8),
                    m1_floor_loaded_any=np.asarray(True),m1_floor_unloaded_any=np.asarray(False),
                    m1_floor_cert_sep_any=np.asarray(False),m1_floor_cert_app_any=np.asarray(False),
                    m1_floor_invalid_any=np.asarray(False),m1_shadow_old_fl_inv=np.asarray(False),
                    m1_ms_cert_sep_any=np.asarray(False),m1_ms_cert_app_any=np.asarray(False),
                    m1_ms_invalid_any=np.asarray(False),m1_shadow_old_ms_inv=np.asarray(False),
                    m1_other_lf0_invalid=np.asarray(False),m1_boundary_eq_any=np.asarray(False),
                    m1_jlim_efc_max=np.float32(0.),m1_jlim_gen_force_abs_max=np.zeros(23,np.float32),
                    m1_shadow_first_substep=np.int32(0),m1_shadow_first_reason=np.int32(0),
                    m1_shadow_first_joint=np.int32(-1),m1_shadow_joint_substeps=np.int32(0),
                    m1_shadow_task_substeps=np.int32(0),m1_shadow_joint_max_vec=np.zeros(23,np.float32),
                    m1_witness=w))
        f_tpl=make_tpl(0,.062,.090);s_tpl=make_tpl(4,.78,.95)
        call_t=[0]
        def step(st,a_raw):
            t=call_t[0];call_t[0]+=1
            ticks=st.info['m1_tick']+1;n=len(ticks)
            w={k:np.array(v,copy=True) for k,v in st.info['m1_witness'].items()}
            phys=np.zeros(n,bool);src=np.zeros(n,bool);sub=np.full(n,20,np.int32)
            hj=np.zeros(n,bool);hp=np.zeros(n,bool);hg=np.zeros(n,bool);hs=np.zeros(n,bool)
            hc=np.zeros(n,bool);hr=np.zeros(n,bool);ht=np.zeros(n,bool)
            ms_g=np.ones(n,np.float32);ms_n=np.zeros(n,np.float32);ms_a=np.zeros(n,bool);ms_l=np.zeros(n,bool)
            lg_g=np.ones(n,np.float32);g_di=np.full(n,8,np.int32)
            sh_sub=np.zeros(n,np.int32);sh_rsn=np.zeros(n,np.int32);sh_jnt=np.full(n,-1,np.int32)
            # Lane 0: survives all 8 controls with E+M dwell4 & shallow legal mapped self contact!
            if t in (2,3,4,5):
                w['root_height'][0]=.095;w['head'][0,1]=.145
                ms_g[0]=-.0012;ms_n[0]=18.;ms_a[0]=True;ms_l[0]=True;lg_g[0]=-.005
            # Lane 1: strict-joint shadow at t=0, then pen+self co-occurrence abort at t=2!
            if t==0:sh_sub[1]=5;sh_rsn[1]=1;sh_jnt[1]=14
            if t==2:
                phys[1]=True;hp[1]=True;hs[1]=True;sub[1]=11;w['ground_gap'][1]=-.0034;ms_g[1]=-.0036;g_di[1]=8
            done=(phys|src).astype(np.float32)
            d=Data(st.data.qpos.copy(),np.full_like(st.data.qvel,.1),st.data.ctrl,st.data.time+.02)
            return State(d,st.obs,np.full(n,.1,np.float32),done,
                {**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':sub,
                 'm1_physical_fault':phys,'m1_source_fault':src,'truncation':np.zeros(n,np.float32),
                 'm1_clipped':np.clip(a_raw,-10.,10.),'m1_last_torque':np.full((n,23),3.,np.float32),
                 'm1_raw_reward':dict(dof_pos_limits=np.zeros(n,np.float32)),
                 'm1_weighted_reward':dict(dof_pos_limits=np.zeros(n,np.float32)),
                 'm1_work_signed':np.full((n,23),.01,np.float32),'m1_work_pos':np.full((n,23),.01,np.float32),
                 'm1_work_abs':np.full((n,23),.01,np.float32),
                 'm1_tech_fault':ht,'m1_tech_cause_bits':np.zeros(n,np.int32),'m1_first_tech_substep':np.zeros(n,np.int32),
                 'm1_hard_joint_fault':hj,'m1_hard_pen_fault':hp,'m1_hard_guard_fault':hg,
                 'm1_hard_self_fault':hs,'m1_hard_chatter_fault':hc,'m1_hard_severe_root_fault':hr,
                 'm1_mapped_self_gap':ms_g,'m1_mapped_self_analytic_gap':ms_g,
                 'm1_ms_analytic_neg_no_contact':np.zeros(n,bool),'m1_mapped_self_normal_max':ms_n,
                 'm1_mapped_self_active':ms_a,'m1_mapped_self_loaded':ms_l,
                 'm1_legacy_guard_shadow_gap':lg_g,'m1_ground_deepest_idx':g_di,
                 'm1_floor_loaded_any':np.ones(n,bool),'m1_floor_unloaded_any':np.zeros(n,bool),
                 'm1_floor_cert_sep_any':np.zeros(n,bool),'m1_floor_cert_app_any':np.zeros(n,bool),
                 'm1_floor_invalid_any':np.zeros(n,bool),'m1_shadow_old_fl_inv':np.zeros(n,bool),
                 'm1_ms_cert_sep_any':np.zeros(n,bool),'m1_ms_cert_app_any':np.zeros(n,bool),
                 'm1_ms_invalid_any':np.zeros(n,bool),'m1_shadow_old_ms_inv':np.zeros(n,bool),
                 'm1_other_lf0_invalid':np.zeros(n,bool),'m1_boundary_eq_any':np.zeros(n,bool),
                 'm1_jlim_efc_max':np.full(n,9.5,np.float32),'m1_jlim_gen_force_abs_max':np.zeros((n,23),np.float32),
                 'm1_shadow_first_substep':sh_sub,'m1_shadow_first_reason':sh_rsn,'m1_shadow_first_joint':sh_jnt,
                 'm1_shadow_joint_substeps':np.zeros(n,np.int32),'m1_shadow_task_substeps':np.zeros(n,np.int32),
                 'm1_shadow_joint_max_vec':np.zeros((n,23),np.float32),'m1_witness':w})
        def fake_rma(jx,jp,p,o,uh):
            n=len(o)
            return np.zeros((n,23),np.float32),np.zeros(n,np.float32),np.zeros((n,20),np.float32),np.zeros((n,20),np.float32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_rma):
            out=b.rt.humanup_m1_stage1_env_map_probe(
                jax,np,SimpleNamespace(step=step),f_tpl,s_tpl,lim,gates,params,nm,nv,j_abort,
                n_fallen=6,n_standing=2,horizon=8,chunk_len=4,seed=1,joints=joints,stage1_hf_map=True)
        self.assertEqual(out['mode'],'CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING')
        self.assertFalse(out['technical_fault'])
        f=out['strata']['fallen'];f1=f['first_episode']
        # Legacy strict MUST be UNKNOWN (never fake strict PASS when legacy guard pairs are omitted!)
        self.assertEqual(f1['milestones_source_learning_valid']['E_dwell3_lanes'],1)
        self.assertEqual(f1['milestones_legacy_strict_valid']['status'],'UNKNOWN_LEGACY_GUARD_PAIR_REMOVED')
        self.assertEqual(f1['milestones_legacy_strict_valid']['E_dwell3_lanes'],0)
        # Co-occurrence & strict-joint cross-tab & survival curve verified
        self.assertEqual(f1['hard_reason_cooccurrence']['pen_and_self'],1)
        self.assertEqual(f1['hard_reason_cooccurrence']['multi_hard_overlap'],1)
        self.assertEqual(f1['strict_joint_first_trigger_crosstab']['trigger_lanes'],1)
        self.assertEqual(f1['strict_joint_first_trigger_crosstab']['final_pen'],1)
        self.assertEqual(f1['strict_joint_first_trigger_crosstab']['final_self'],1)
        self.assertEqual(f1['nf_survival_curve']['ge_5']['lanes'],5)
        self.assertGreater(f['hard_fault_mapping_diagnostics']['mapped_self_loaded_controls'],0)
        self.assertGreater(f['hard_fault_mapping_diagnostics']['legacy_guard_shadow_neg_controls'],0)
        wtags={row['lane_id']:row['tags'] for row in out['witness_traces_index']}
        self.assertIn('fallen_first_hard_self_witness',wtags[1])
        # P2 clean legacy UNKNOWN schema: ep1_legacy_strict_known=False, -1 sentinels, NO false legacy witness tags!
        ep1_r=out['first_episode_records']
        self.assertFalse(bool(ep1_r['ep1_legacy_strict_known']))
        self.assertTrue(bool(np.all(ep1_r['ep1_e_leg_dwell']==-1)))
        self.assertTrue(bool(np.all(ep1_r['ep1_m_leg_dwell']==-1)))
        all_tags=[t for row in out['witness_traces_index'] for t in row['tags']]
        self.assertNotIn('fallen_best_E_legacy_strict_witness',all_tags)
        self.assertNotIn('fallen_best_M_legacy_strict_witness',all_tags)


class HumanUPM1Stage1LF0ProofAndDiagTest(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I Candidate B continuation (P0 + P1 + P2):
    LF0-R8/R11 contact proof reuse, ep1_final_reason code 9, 9-bit tech attribution,
    exact analytic 8-pair capsule clearance, and bounded 8-lane matched iter3 vs iter8 diagnostic.
    ZERO native simulation, ZERO CPU MuJoCo physics, ZERO GPU/PPO/optimizer.
    """
    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP3Test._fake_jax()

    def test_dhs_real_archive_auth_tamper_and_7_tech_only_lanes_reproduction(self):
        dhs=os.environ.get('HUMANUP_M1_S1_HF_PREV_ARCHIVE')
        if not dhs:self.skipTest('exact Stage I HF-check archive (dHSmTsxu) required')
        ref_ev,ep1_ref=b.humanup_m1_s1_hf_prev_ref(
            dhs,b.HUMANUP_M1_S1_HF_PREV_MODEL_SHA,
            '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
        self.assertEqual(ref_ev['status'],'HOLD_TECHNICAL')
        self.assertEqual(ref_ev['source'],b.HUMANUP_M1_S1_HF2_PARENT)
        self.assertEqual(ref_ev['observed_old_schema_tech_only_ep1_lane_ids'],
                         [3194,6561,6943,7424,7693,7815,7912])
        # Verify all 7 tech-only ep1 lanes had mapped_self_gap in (-3mm, -0.5mm) and ep1_final_reason==0 under old schema
        for lid in [3194,6561,6943,7424,7693,7815,7912]:
            self.assertTrue(bool(ep1_ref['ep1_fatal'][lid]))
            self.assertEqual(int(ep1_ref['ep1_final_reason'][lid]),0)
            self.assertLess(float(ep1_ref['ep1_min_mapped_self_gap'][lid]),-0.0005)
            self.assertGreater(float(ep1_ref['ep1_min_mapped_self_gap'][lid]),-0.003)
        # Verify all 8 target diagnostic lanes exist and match exact archived dHSmTsxu metrics
        self.assertEqual(int(ep1_ref['ep1_substeps'][3194]),161)
        self.assertEqual(int(ep1_ref['ep1_substeps'][7424]),154)
        self.assertEqual(int(ep1_ref['ep1_len'][18]),1)
        # Tamper archive rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(dhs).read_bytes());bad[-23]^=1
            bp=Path(tmp)/'bad_dhs.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF2_PREV_HASH'):
                b.humanup_m1_s1_hf_prev_ref(bp,b.HUMANUP_M1_S1_HF_PREV_MODEL_SHA,
                    '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')

    def test_lf0_contact_proof_exhaustive_r8_r11_abi_boundary_and_geom_order(self):
        # 1) Strict dist < includemargin vs <= boundary in humanup_m1_world_contact
        efc_f=np.array([5.,5.,5.,5.],np.float32)
        geom=np.array([[0,1]],np.int32);dim=np.array([3],np.int32);addr=np.array([0],np.int32)
        dist_eq=np.array([0.0],np.float32);marg=np.array([0.0],np.float32)
        frame=np.eye(3,dtype=np.float32).reshape(1,3,3);fric=np.ones((1,5),np.float32)
        gb=np.array([0,1],np.int32)
        z_le=b.humanup_m1_world_contact(np,efc_f,geom,dim,addr,dist_eq,marg,frame,fric,gb,2,strict_lt=False)
        z_lt=b.humanup_m1_world_contact(np,efc_f,geom,dim,addr,dist_eq,marg,frame,fric,gb,2,strict_lt=True)
        self.assertTrue(bool(z_le['valid'][0]));self.assertFalse(bool(z_lt['valid'][0]))
        self.assertFalse(bool(z_lt['unknown_active'][0]))  # dist==margin is NOT active under strict <

        # 2) Exhaustive synthetic row fixtures for humanup_m1_lf0_contact_proof
        # Slots:
        #  0: inactive separated (dist=0.01) -> cls 0
        #  1: padded slot geom=[-1,-1], dist=-0.01 -> cls 0
        #  2: exact boundary dist==margin (0.0==0.0) -> cls 0 & boundary_eq=True
        #  3: valid loaded dim3 pyramidal (4 rows, type=6, sum=20N) -> cls 1
        #  4: valid loaded dim1 frictionless (1 row, type=5, tiny positive 1e-9 != exact zero!) -> cls 1
        #  5: LF0-R8 certified zero-load separating dim3 (exact 0 rows, res>=0, rel_vn=+0.05 & row_mean=+0.05) -> cls 2
        #  6: LF0-R11 certified zero-load approaching dim3 (exact 0 rows, res>=0, rel_vn=-0.04 & row_mean=-0.04) -> cls 4
        #  7: LF0-R11 certified zero-load approaching dim1 (1 row, type=5, exact 0, res>=0, rel_vn=-0.02 & row_mean=-0.02) -> cls 4
        #  8: INVALID negative residual (exact 0 rows, J*qacc-aref = -1e-4 < 0) -> cls 3
        #  9: INVALID mixed velocity sign (rel_vn=+0.05, row_mean=-0.05) -> cls 3
        # 10: INVALID mixed velocity sign reverse (rel_vn=-0.05, row_mean=+0.05) -> cls 3
        # 11: INVALID negative multiplier (-1e-9 on one row) -> cls 3
        # 12: INVALID wrong efc_type (dim=3 with type=5) -> cls 3
        # 13: INVALID unsupported dim=4 -> cls 3
        # 14: INVALID out-of-range addr (addr+4 > nefc) -> cls 3
        # 15: INVALID out-of-bounds geom [0, 99] with dist<margin -> cls 3
        nv=6;nefc=44
        ef=np.zeros(nefc,np.float32);et=np.full(nefc,6,np.int32)
        eJ=np.zeros((nefc,nv),np.float32);ea=np.zeros(nefc,np.float32)
        qv=np.zeros(nv,np.float32);qv[0]=1.0;qa=np.zeros(nv,np.float32)
        # Slot 3 @ 0..3: loaded dim3
        ef[0:4]=5.0
        # Slot 4 @ 4: tiny positive dim1 (1e-9 != exact 0 -> loaded!)
        et[4]=5;ef[4]=1e-9
        # Slot 5 @ 5..8: cert_sep dim3 (rows=0, J@qa-ea=+0.01>=0, mean(J@qv)=+0.05)
        ea[5:9]=-0.01;eJ[5:9,0]=0.05
        # Slot 6 @ 9..12: cert_app dim3 (rows=0, J@qa-ea=0.0>=0, mean(J@qv)=-0.04)
        ea[9:13]=0.0;eJ[9:13,0]=-0.04
        # Slot 7 @ 13: cert_app dim1 (type=5, row=0, res=+0.02, row_mean=-0.02)
        et[13]=5;ea[13]=-0.02;eJ[13,0]=-0.02
        # Slot 8 @ 14..17: negative residual (-1e-4)
        ea[14:18]=1e-4;eJ[14:18,0]=0.05
        # Slot 9 @ 18..21: mixed velocity sign (rel_vn>0, row_mean<0)
        ea[18:22]=0.0;eJ[18:22,0]=-0.05
        # Slot 10 @ 22..25: mixed velocity sign (rel_vn<0, row_mean>0)
        ea[22:26]=0.0;eJ[22:26,0]=+0.05
        # Slot 11 @ 26..29: negative multiplier
        ef[27]=-1e-9
        # Slot 12 @ 30..33: wrong efc_type (5 instead of 6 for dim=3)
        et[30:34]=5;ef[30:34]=2.0
        # Slot 13 @ 34..37: unsupported dim=4
        ef[34:38]=2.0
        # Slot 14 @ 42: out-of-range (42+4 > 44)
        g_arr=np.array([[0,1],[-1,-1],[0,1],[0,1],[0,1],[0,1],[0,1],[0,1],
                        [0,1],[0,1],[0,1],[0,1],[0,1],[0,1],[0,1],[0,99]],np.int32)
        d_arr=np.array([.01,-.01,0.,-.001,-.001,-.001,-.001,-.001,
                        -.001,-.001,-.001,-.001,-.001,-.001,-.001,-.001],np.float32)
        m_arr=np.zeros(16,np.float32)
        dim_a=np.array([3,3,3,3,1,3,3,1,3,3,3,3,3,4,3,3],np.int32)
        adr_a=np.array([-1,-1,-1,0,4,5,9,13,14,18,22,26,30,34,42,38],np.int32)
        rvn_a=np.array([0.,0.,0.,-.1,0.,.05,-.04,-.02,.05,.05,-.05,0.,0.,0.,0.,0.],np.float32)
        val_a=np.ones(16,bool);unk_a=np.zeros(16,bool)
        p=b.tr.humanup_m1_lf0_contact_proof(np,d_arr,m_arr,g_arr,dim_a,adr_a,ef,et,eJ,ea,qv,qa,rvn_a,val_a,unk_a,10,cone=0)
        np.testing.assert_array_equal(p['cls'],[0,0,0,1,1,2,4,4,3,3,3,3,3,3,3,3])
        self.assertTrue(bool(p['boundary_eq'][2]));self.assertFalse(bool(p['active'][2]))
        self.assertTrue(bool(p['certified_sep'][5]));self.assertTrue(bool(p['certified_app'][6]))
        self.assertTrue(bool(p['certified_app'][7]))

        # 3) Overlapping addresses across two active slots MUST fail closed on BOTH slots!
        p_ov=b.tr.humanup_m1_lf0_contact_proof(
            np,np.array([-.001,-.001],np.float32),np.zeros(2,np.float32),
            np.array([[0,1],[0,2]],np.int32),np.array([3,3],np.int32),np.array([0,2],np.int32),
            np.ones(10,np.float32),np.full(10,6,np.int32),np.zeros((10,4),np.float32),np.zeros(10,np.float32),
            np.zeros(4,np.float32),np.zeros(4,np.float32),np.zeros(2,np.float32),np.ones(2,bool),np.zeros(2,bool),10,cone=0)
        np.testing.assert_array_equal(p_ov['cls'],[3,3])
        self.assertTrue(bool(np.all(p_ov['overlap'])))

        # 4) Unsupported cone=1 (elliptic) on dim=3 MUST fail closed!
        p_cone=b.tr.humanup_m1_lf0_contact_proof(
            np,np.array([-.001],np.float32),np.zeros(1,np.float32),
            np.array([[0,1]],np.int32),np.array([3],np.int32),np.array([0],np.int32),
            np.ones(4,np.float32),np.full(4,6,np.int32),np.zeros((4,4),np.float32),np.zeros(4,np.float32),
            np.zeros(4,np.float32),np.zeros(4,np.float32),np.zeros(1,np.float32),np.ones(1,bool),np.zeros(1,bool),10,cone=1)
        np.testing.assert_array_equal(p_cone['cls'],[3])

        # 5) Swapped geom order (geom1<->geom2 flips n_hat -> v_rel.n_hat identical when both flipped!)
        v0=np.array([0.,0.,0.]);v1=np.array([0.,0.,0.05]);n12=np.array([0.,0.,1.])
        rvn_12=float(np.dot(v1-v0,n12))      # +0.05 separating
        rvn_21=float(np.dot(v0-v1,-n12))     # +0.05 separating (invariant under geom swap + normal flip!)
        self.assertAlmostEqual(rvn_12,rvn_21,places=9)
        p_sw=b.tr.humanup_m1_lf0_contact_proof(
            np,np.array([-.001,-.001],np.float32),np.zeros(2,np.float32),
            np.array([[0,1],[1,0]],np.int32),np.array([1,1],np.int32),np.array([0,1],np.int32),
            np.zeros(2,np.float32),np.array([5,5],np.int32),np.array([[.05,0.],[.05,0.]],np.float32),
            np.zeros(2,np.float32),np.array([1.,0.],np.float32),np.zeros(2,np.float32),
            np.array([rvn_12,rvn_21],np.float32),np.ones(2,bool),np.zeros(2,bool),10,cone=0)
        np.testing.assert_array_equal(p_sw['cls'],[2,2])

    def test_analytic_capsule_capsule_gap_and_box_sat_fixtures(self):
        # 1) Parallel capsules along Z, center distance 0.10, radii 0.02 + 0.03 -> gap = 0.05
        # 2) Skew perpendicular capsules (one along Z at x=0, one along Y at x=0.08, intersecting in yz): interior closest distance = 0.08 - (0.02+0.02) = 0.04
        # 3) Endpoint-to-endpoint collinear along Z: [0..0.2] and [0.3..0.5] -> seg dist 0.10 - 0.04 = 0.06
        # 4) Overlapping parallel capsules: center distance 0.03, radii 0.02+0.02 -> gap = -0.01
        Rz=np.eye(3,dtype=np.float64)
        Ry=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],dtype=np.float64)  # local z -> +y
        pos=np.array([
            [0.,0.,0.],[0.10,0.,0.],       # pair 0: parallel
            [0.,0.,0.],[0.08,0.,0.],       # pair 1: skew perpendicular (closest at interior midpoint!)
            [0.,0.,0.10],[0.,0.,0.40],     # pair 2: collinear endpoints
            [0.,0.,0.],[0.03,0.,0.],       # pair 3: overlapping
        ],dtype=np.float64)
        mats=np.stack([Rz,Rz,Rz,Ry,Rz,Rz,Rz,Rz],axis=0)
        sz=np.array([[.02,.10],[.03,.10],[.02,.10],[.02,.10],[.02,.10],[.02,.10],[.02,.10],[.02,.10]],dtype=np.float64)
        pids=np.array([[0,1],[2,3],[4,5],[6,7]],dtype=np.int32)
        mg,gaps=b.tr.humanup_m1_analytic_capsule_capsule_gap(np,pos,mats,sz,pids)
        np.testing.assert_allclose(gaps,[0.05,0.04,0.06,-0.01],atol=1e-7)
        self.assertAlmostEqual(float(mg),-0.01,places=7)
        # 5) Exact 15-axis SAT box separation proxy (aligned overlap & separated)
        sat_sep=b.tr.humanup_m1_box_separation_sat(
            np,np.array([0.,0.,0.]),Rz,np.array([.09,.03,.008]),
            np.array([.20,0.,0.]),Rz,np.array([.09,.03,.008]))
        sat_ov=b.tr.humanup_m1_box_separation_sat(
            np,np.array([0.,0.,0.]),Rz,np.array([.09,.03,.008]),
            np.array([.17,0.,0.]),Rz,np.array([.09,.03,.008]))
        self.assertAlmostEqual(float(sat_sep),0.02,places=7)
        self.assertAlmostEqual(float(sat_ov),-0.01,places=7)

    def test_probe_tech_reason9_auto_witness_no_credit_and_matched_diag_two_arm(self):
        from dataclasses import dataclass, replace
        from unittest import mock
        jax=self._fake_jax()
        joints=list(b.tr.HUMANUP_JOINTS);lim=HumanUPM1Stage1HardFaultMapTest._g1_real_limits()
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        params=dict(std=np.ones(23,np.float32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx,rz,hz):
            obs=np.zeros(868,np.float32);obs[3]=0. if idx==4 else 1.5
            gload=np.array([320.,0.,0.,0.,0.,0.,0.] if idx==4 else [0.,0.,120.,200.,0.,0.,0.],np.float32)
            fload=np.array([160.,160.] if idx==4 else [0.,0.],np.float32)
            oload=np.float32(0. if idx==4 else 320.)
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                guard_gap=np.asarray(1.,np.float32),root_speed=np.asarray(0.,np.float32),
                root_height=np.asarray(rz,np.float32),head=np.asarray([hz,hz],np.float32),
                com_z=np.asarray(rz+.02,np.float32),up=np.asarray(1. if idx==4 else .44,np.float32),
                foot_load=fload,other_load=oload,ground_load=np.float32(320.),
                ground_group_load=gload,bw=np.asarray(327.,np.float32))
            qpos=np.concatenate([np.array([0.,0.,rz,1.,0.,0.,0.],np.float32),np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)])
            return State(Data(qpos,np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                obs,np.float32(0.),np.float32(0.),
                dict(steps=np.float32(0.),m1_tick=np.int32(0),m1_index=np.int32(idx),
                    m1_substeps=np.int32(20),m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                    m1_timeout=np.asarray(False),truncation=np.float32(0.),m1_regularization=np.float32(1.),
                    m1_clipped=np.zeros(23,np.float32),m1_last_torque=np.zeros(23,np.float32),
                    m1_target=np.zeros(23,np.float32),m1_source_target=np.zeros(23,np.float32),
                    m1_target_clamp=np.zeros(23,np.float32),
                    m1_raw_reward=dict(dof_pos_limits=np.float32(0.)),
                    m1_weighted_reward=dict(dof_pos_limits=np.float32(0.)),
                    m1_work_signed=np.zeros(23,np.float32),m1_work_pos=np.zeros(23,np.float32),
                    m1_work_abs=np.zeros(23,np.float32),
                    m1_tech_fault=np.asarray(False),m1_tech_cause_bits=np.int32(0),m1_first_tech_substep=np.int32(0),
                    m1_hard_joint_fault=np.asarray(False),m1_hard_pen_fault=np.asarray(False),
                    m1_hard_guard_fault=np.asarray(False),m1_hard_self_fault=np.asarray(False),
                    m1_hard_chatter_fault=np.asarray(False),m1_hard_severe_root_fault=np.asarray(False),
                    m1_mapped_self_gap=np.float32(1.),m1_mapped_self_analytic_gap=np.float32(1.),
                    m1_ms_analytic_neg_no_contact=np.asarray(False),m1_mapped_self_normal_max=np.float32(0.),
                    m1_mapped_self_active=np.asarray(False),m1_mapped_self_loaded=np.asarray(False),
                    m1_legacy_guard_shadow_gap=np.float32(1.),m1_ground_deepest_idx=np.int32(8),
                    m1_floor_loaded_any=np.asarray(True),m1_floor_unloaded_any=np.asarray(False),
                    m1_floor_cert_sep_any=np.asarray(False),m1_floor_cert_app_any=np.asarray(False),
                    m1_floor_invalid_any=np.asarray(False),m1_shadow_old_fl_inv=np.asarray(False),
                    m1_ms_cert_sep_any=np.asarray(False),m1_ms_cert_app_any=np.asarray(False),
                    m1_ms_invalid_any=np.asarray(False),m1_shadow_old_ms_inv=np.asarray(False),
                    m1_other_lf0_invalid=np.asarray(False),m1_boundary_eq_any=np.asarray(False),
                    m1_jlim_efc_max=np.float32(0.),m1_jlim_gen_force_abs_max=np.zeros(23,np.float32),
                    m1_shadow_first_substep=np.int32(0),m1_shadow_first_reason=np.int32(0),
                    m1_shadow_first_joint=np.int32(-1),m1_shadow_joint_substeps=np.int32(0),
                    m1_shadow_task_substeps=np.int32(0),m1_shadow_joint_max_vec=np.zeros(23,np.float32),
                    m1_witness=w))
        f_tpl=make_tpl(0,.062,.090);s_tpl=make_tpl(4,.78,.95)
        call_t=[0]
        def step_probe(st,a_raw):
            t=call_t[0];call_t[0]+=1;ticks=st.info['m1_tick']+1;n=len(ticks)
            w={k:np.array(v,copy=True) for k,v in st.info['m1_witness'].items()}
            phys=np.zeros(n,bool);ht=np.zeros(n,bool);tb=np.zeros(n,np.int32);fsub=np.zeros(n,np.int32)
            sub=np.full(n,20,np.int32)
            # Lane 2 (fallen) gets tech-only fault at t=1 substep 7 (bit 5 mapped_self_lf0_invalid), EVEN WITH HIGH rz/hz -> MUST get reason 9 and ZERO E/M credit!
            if t==1:
                w['root_height'][2]=.50;w['head'][2,1]=.90
                phys[2]=True;ht[2]=True;tb[2]=(1<<5);fsub[2]=7;sub[2]=7
            # Lane 5 (standing) gets tech-only fault at t=2 substep 4 (bit 6 floor_lf0_invalid)
            if t==2:
                phys[5]=True;ht[5]=True;tb[5]=(1<<6);fsub[5]=4;sub[5]=4
            return State(Data(st.data.qpos.copy(),st.data.qvel.copy(),st.data.ctrl,st.data.time+.02),
                st.obs,np.full(n,.1,np.float32),phys.astype(np.float32),
                {**st.info,'steps':ticks.astype(np.float32),'m1_tick':ticks,'m1_substeps':sub,
                 'm1_physical_fault':phys,'m1_tech_fault':ht,'m1_tech_cause_bits':tb,'m1_first_tech_substep':fsub,
                 'm1_witness':w})
        def fake_rma(jx,jp,p,o,uh):
            n=len(o)
            return np.zeros((n,23),np.float32),np.zeros(n,np.float32),np.zeros((n,20),np.float32),np.zeros((n,20),np.float32)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_rma):
            out=b.rt.humanup_m1_stage1_env_map_probe(
                jax,np,SimpleNamespace(step=step_probe),f_tpl,s_tpl,lim,gates,params,nm,nv,j_abort,
                n_fallen=4,n_standing=2,horizon=4,chunk_len=4,seed=1,joints=joints,stage1_hf_map=True)
        self.assertTrue(out['technical_fault'])
        ep1=out['first_episode_records']
        # Tech-only lanes MUST get ep1_final_reason == 9 (NEVER 0!), exact tech_bits, and ZERO E/M credit!
        self.assertEqual(int(ep1['ep1_final_reason'][2]),9)
        self.assertEqual(int(ep1['ep1_final_reason'][5]),9)
        self.assertFalse(bool(np.any(ep1['ep1_fatal']&(ep1['ep1_final_reason']==0))))
        self.assertEqual(int(ep1['ep1_tech_bits'][2]),1<<5)
        self.assertEqual(int(ep1['ep1_tech_bits'][5]),1<<6)
        self.assertEqual(int(ep1['ep1_first_tech_sub'][2]),7)
        self.assertEqual(int(ep1['ep1_e_src_hits'][2]),0)
        self.assertEqual(out['strata']['fallen']['first_episode']['all_ep1_tech_fault_lane_ids'],[2])
        self.assertEqual(out['strata']['standing']['first_episode']['all_ep1_tech_fault_lane_ids'],[5])
        wtags={row['lane_id']:row['tags'] for row in out['witness_traces_index']}
        self.assertIn('fallen_first_tech_fault_witness',wtags[2])
        self.assertIn('standing_first_tech_fault_witness',wtags[5])

        # 2) Mocked Block 1 bounded matched diagnostic (iter3 vs iter8) exact prefix replay & strict censoring
        def make_diag_task(stop_ctrl_lane0):
            c_call=[0]
            def step_d(st,a_raw):
                t=c_call[0];c_call[0]+=1;n=len(st.done)
                alive=(st.done==0)
                phys=np.zeros(n,bool);sub=np.full(n,20,np.int32);hp=np.zeros(n,bool)
                if t==stop_ctrl_lane0:
                    phys[0]=True;hp[0]=True;sub[0]=12
                new_done=np.where(alive,phys.astype(np.float32),st.done)
                vs=np.zeros((n,20),bool)
                for i in range(n):
                    if alive[i]:vs[i,:sub[i]]=True
                md=dict(
                    valid_step=vs,physical_stop=np.broadcast_to(phys[:,None],(n,20)).copy(),
                    time=np.zeros((n,20),np.float32),qpos=np.zeros((n,20,30),np.float32),
                    qvel=np.zeros((n,20,29),np.float32),qacc=np.zeros((n,20,29),np.float32),
                    ctrl=np.zeros((n,20,23),np.float32),pre_step_applied_tau=np.full((n,20,23),2.5,np.float32),
                    predicted_unclipped_tau=np.zeros((n,20,23),np.float32),
                    qfrc_actuator=np.zeros((n,20,29),np.float32),qfrc_constraint=np.zeros((n,20,29),np.float32),
                    qfrc_bias=np.zeros((n,20,29),np.float32),qfrc_passive=np.zeros((n,20,29),np.float32),
                    contact_geom=np.zeros((n,20,2,2),np.int32),contact_dim=np.full((n,20,2),3,np.int32),
                    contact_address=np.zeros((n,20,2),np.int32),contact_dist=np.zeros((n,20,2),np.float32),
                    contact_margin=np.zeros((n,20,2),np.float32),efc_force=np.zeros((n,20,8),np.float32),
                    efc_type=np.full((n,20,8),6,np.int32),efc_aref=np.zeros((n,20,8),np.float32),
                    efc_J_qacc=np.zeros((n,20,8),np.float32),efc_J_qvel=np.zeros((n,20,8),np.float32),
                    contact_lf0_cls=np.ones((n,20,2),np.int32),contact_old_lf0_cls=np.ones((n,20,2),np.int32),
                    contact_rel_vn=np.zeros((n,20,2),np.float32),contact_row_mean_vn=np.zeros((n,20,2),np.float32),
                    contact_res_min=np.zeros((n,20,2),np.float32),contact_res_max_abs=np.zeros((n,20,2),np.float32),
                    contact_total_normal=np.full((n,20,2),10.,np.float32),
                    contact_boundary_eq=np.zeros((n,20,2),bool),contact_overlap=np.zeros((n,20,2),bool),
                    ground_gaps_15=np.full((n,20,15),-.001 if t<stop_ctrl_lane0 else -.0035,np.float32),
                    mapped_self_analytic_8=np.full((n,20,8),.01,np.float32),
                    legacy_guard_shadow_3=np.full((n,20,3),.02,np.float32),
                    jlim_gen_force_23=np.zeros((n,20,23),np.float32),tech_bits=np.zeros((n,20),np.int32))
                return State(st.data,st.obs,st.reward,new_done,
                    {**st.info,'m1_substeps':sub,'m1_physical_fault':phys,'m1_hard_pen_fault':hp,'m1_diagnostic':md})
            return SimpleNamespace(step=step_d)
        dhs_mock=dict(
            ep1_len=np.array([2,4,4,4],np.int16),ep1_substeps=np.array([32,80,80,80],np.int32),
            ep1_fatal=np.array([True,False,False,False]),ep1_final_reason=np.array([3,0,0,0],np.int8),
            ep1_min_ground_gap=np.array([0.,0.,0.,0.],np.float32),
            ep1_max_joint_excess=np.array([0.,0.,0.,0.],np.float32),
            ep1_min_mapped_self_gap=np.array([1.,1.,1.,1.],np.float32))
        arms={'iter3':(make_diag_task(1),f_tpl,s_tpl),'iter8':(make_diag_task(3),f_tpl,s_tpl)}
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_rma):
            dout=b.rt.humanup_m1_stage1_hf_matched_diag(
                jax,np,arms,params,nm,nv,lim,gates,
                target_lanes=(0,3),n_fallen=2,n_standing=2,max_controls=4,chunk_len=4,n_chunks=1,
                seed=7,joints=joints,dhs_ep1_ref=dhs_mock)
        self.assertEqual(dout['schema'],'IARL_HUMANUP_M1_STAGE1_HF2_MATCHED_DIAG_1')
        l0=dout['lanes'][0]
        # Lane 0 stopped at ctrl 1 (substep 12 -> 32 total substeps) under iter3, ctrl 3 (72 substeps) under iter8!
        self.assertEqual(l0['arms']['iter3']['ep1_substeps'],32)
        self.assertEqual(l0['arms']['iter8']['ep1_substeps'],72)
        self.assertTrue(l0['iter3_vs_dhs_parity']['exact_substeps_match'])
        self.assertEqual(l0['matched_iter3_vs_iter8']['ctrl0_identical_action_max_abs_diff'],0.0)
        self.assertEqual(l0['matched_iter3_vs_iter8']['common_valid_substeps'],32)
        self.assertEqual(l0['matched_iter3_vs_iter8']['iter8_only_extra_substeps'],40)
        self.assertIn('lane0000_iter3__pre_step_applied_tau',dout['traces'])
        self.assertIn('lane0000_iter8__efc_J_qacc',dout['traces'])


class HumanUPM1Stage1HF3MatchedTest(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I — HF3: Dynamic Contact & Joint-Limit Response Correction.
    ZERO native simulation, ZERO CPU MuJoCo physics, ZERO GPU/MJX, ZERO PPO/optimizer execution.
    """
    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP3Test._fake_jax()

    def test_hf2_archive_auth_tamper_and_retention_raw_parity(self):
        kw=os.environ.get('HUMANUP_M1_S1_HF2_ARCHIVE')
        if not kw:self.skipTest('exact Stage I HF2 archive (KwHuvg11) required')
        ref_ev,ep1_ref=b.humanup_m1_s1_hf2_ref(
            kw,b.HUMANUP_M1_S1_HF2_REF_MODEL_SHA,
            '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
        self.assertEqual(ref_ev['status'],'HOLD_HARD_FAULT_DOMINATED')
        self.assertFalse(ref_ev['technical_fault'])
        self.assertEqual(ref_ev['source'],b.HUMANUP_M1_S1_HF3_PARENT)
        self.assertEqual(ref_ev['plan_sha256'],b.HUMANUP_M1_S1_HF2_REF_DIGEST)
        self.assertEqual(ref_ev['summary']['fallen_ep1_tech_lanes'],0)
        self.assertEqual(ref_ev['summary']['standing_ep1_tech_lanes'],0)
        self.assertEqual(ref_ev['retention_lanes_raw_nf_len'],{6489:24,1901:20,7698:43,7953:41})
        self.assertEqual(ref_ev['retention_lanes_raw_ep1_len'],{6489:25,1901:21,7698:44,7953:42})
        self.assertEqual(ep1_ref['ep1_len'].shape,(8192,))
        # Tamper archive rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(kw).read_bytes());bad[-19]^=1
            bp=Path(tmp)/'bad_hf2.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF3_HF2_HASH'):
                b.humanup_m1_s1_hf2_ref(bp,b.HUMANUP_M1_S1_HF2_REF_MODEL_SHA,
                    '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
        # Prior dHSmTsxu archive rejected as substitute for KwHuvg11
        dhs=os.environ.get('HUMANUP_M1_S1_HF_PREV_ARCHIVE')
        if dhs:
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF3_HF2_FILE'):
                b.humanup_m1_s1_hf2_ref(dhs,b.HUMANUP_M1_S1_HF2_REF_MODEL_SHA,
                    '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')

    def test_hf3_profile_whitelist_and_exact_xml_scope(self):
        import xml.etree.ElementTree as ET
        # 1) Whitelist & fail-closed rejection
        self.assertEqual(b.tr.humanup_m1_resolve_hf_profile(False,None),(None,None))
        self.assertEqual(b.tr.humanup_m1_resolve_hf_profile(True,None),(None,None))
        with self.assertRaisesRegex(RuntimeError,'M1_XML_HF_PROFILE_REQUIRES_STAGE1_HF_MAP'):
            b.tr.humanup_m1_resolve_hf_profile(False,'hf3_foot_only')
        with self.assertRaisesRegex(RuntimeError,'M1_XML_UNKNOWN_HF_PROFILE'):
            b.tr.humanup_m1_resolve_hf_profile(True,'hf3_torso_5ms')
        # Conditional branches MUST stay conditional=True and excluded from default 4 matched arms
        arm_prof_names=[p for _,p in b.rt.HUMANUP_M1_S1_HF3_ARM_PROFILES]
        self.assertEqual(arm_prof_names,['hf2_base','hf3_foot_only','hf3_waist_only','hf3_combined'])
        for cprof in ('hf3_foot_dt05','hf3_waist_m020'):
            self.assertTrue(b.tr.HUMANUP_M1_STAGE1_HF3_PROFILES[cprof]['conditional'])
            self.assertNotIn(cprof,arm_prof_names)

        # 2) Full 23-DoF G1 XML fixture verifying exact HF3 XML mutation scope (compile-free, 112 pairs = 15 floor + 97 self!)
        chain_spec=[
            ('pelvis',None,None),
            ('left_hip_pitch_link','pelvis','left_hip_pitch_joint'),
            ('left_hip_roll_link','left_hip_pitch_link','left_hip_roll_joint'),
            ('left_hip_yaw_link','left_hip_roll_link','left_hip_yaw_joint'),
            ('left_knee_link','left_hip_yaw_link','left_knee_joint'),
            ('left_ankle_pitch_link','left_knee_link','left_ankle_pitch_joint'),
            ('left_ankle_roll_link','left_ankle_pitch_link','left_ankle_roll_joint'),
            ('right_hip_pitch_link','pelvis','right_hip_pitch_joint'),
            ('right_hip_roll_link','right_hip_pitch_link','right_hip_roll_joint'),
            ('right_hip_yaw_link','right_hip_roll_link','right_hip_yaw_joint'),
            ('right_knee_link','right_hip_yaw_link','right_knee_joint'),
            ('right_ankle_pitch_link','right_knee_link','right_ankle_pitch_joint'),
            ('right_ankle_roll_link','right_ankle_pitch_link','right_ankle_roll_joint'),
            ('waist_yaw_link','pelvis','waist_yaw_joint'),
            ('waist_roll_link','waist_yaw_link','waist_roll_joint'),
            ('torso_link','waist_roll_link','waist_pitch_joint'),
            ('left_shoulder_pitch_link','torso_link','left_shoulder_pitch_joint'),
            ('left_shoulder_roll_link','left_shoulder_pitch_link','left_shoulder_roll_joint'),
            ('left_shoulder_yaw_link','left_shoulder_roll_link','left_shoulder_yaw_joint'),
            ('left_elbow_link','left_shoulder_yaw_link','left_elbow_joint'),
            ('left_wrist_roll_link','left_elbow_link','left_wrist_roll_joint'),
            ('left_wrist_pitch_link','left_wrist_roll_link','left_wrist_pitch_joint'),
            ('left_wrist_yaw_link','left_wrist_pitch_link','left_wrist_yaw_joint'),
            ('right_shoulder_pitch_link','torso_link','right_shoulder_pitch_joint'),
            ('right_shoulder_roll_link','right_shoulder_pitch_link','right_shoulder_roll_joint'),
            ('right_shoulder_yaw_link','right_shoulder_roll_link','right_shoulder_yaw_joint'),
            ('right_elbow_link','right_shoulder_yaw_link','right_elbow_joint'),
            ('right_wrist_roll_link','right_elbow_link','right_wrist_roll_joint'),
            ('right_wrist_pitch_link','right_wrist_roll_link','right_wrist_pitch_joint'),
            ('right_wrist_yaw_link','right_wrist_pitch_link','right_wrist_yaw_joint'),
        ]
        def make_tree_and_spec():
            root_el=ET.Element('mujoco');wb=ET.SubElement(root_el,'worldbody')
            ET.SubElement(root_el,'contact');ET.SubElement(root_el,'actuator')
            body_els={};src_joints={}
            for bname,par,jname in chain_spec:
                parent_el=wb if par is None else body_els[par]
                bel=ET.SubElement(parent_el,'body',name=bname,pos='0 0 0',quat='1 0 0 0')
                body_els[bname]=bel
                if jname is not None:
                    ET.SubElement(bel,'joint',name=jname)
                    jtype='fixed' if 'wrist' in jname else 'revolute'
                    src_joints[jname]=dict(parent=par,child=bname,type=jtype,origin=dict(xyz='0 0 0',rpy='0 0 0'))
            ET.SubElement(body_els['left_ankle_roll_link'],'geom',name='left_foot',type='box',size='.08 .03 .01')
            ET.SubElement(body_els['right_ankle_roll_link'],'geom',name='right_foot',type='box',size='.08 .03 .01')
            ET.SubElement(body_els['left_knee_link'],'geom',name='left_shin',type='capsule',size='.03 .08')
            ET.SubElement(body_els['right_knee_link'],'geom',name='right_shin',type='capsule',size='.03 .08')
            cyl=lambda r,l:dict(type='cylinder',origin=dict(xyz='0 0 0',rpy='0 0 0'),parameters=dict(radius=r,length=l))
            active_col={
                'left_hip_yaw_link':[cyl(.03,.2)],'left_knee_link':[cyl(.03,.15)],
                'left_ankle_roll_link':[cyl(.02,.15),cyl(.02,.15)],
                'right_hip_yaw_link':[cyl(.03,.2)],'right_knee_link':[cyl(.03,.15)],
                'right_ankle_roll_link':[cyl(.02,.15),cyl(.02,.15)],
                'torso_link':[cyl(.08,.35)],
                'left_shoulder_roll_link':[cyl(.03,.03)],'left_shoulder_yaw_link':[cyl(.03,.1)],'left_elbow_link':[cyl(.03,.15)],
                'right_shoulder_roll_link':[cyl(.03,.03)],'right_shoulder_yaw_link':[cyl(.03,.1)],'right_elbow_link':[cyl(.03,.15)],
            }
            sp=dict(source_mechanical=dict(joints=src_joints,active_collision=active_col),
                    head_frame=dict(parent='torso_link',joint_origin=dict(xyz='0 0 0',rpy='0 0 0'),
                                    inertial_origin=dict(xyz='0 0 0.4',rpy='0 0 0')))
            return root_el,sp
        scene_raw=b'<mujoco><worldbody><geom name="floor" type="plane"/></worldbody></mujoco>'
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits();caps=np.full(23,40.,np.float64)

        t_n,sp_n=make_tree_and_spec()
        r_none,s_none,rec_none=b.tr.humanup_m1_teacher_xml(t_n,scene_raw,sp_n,lim,caps,stage1_hf_map=True,stage1_hf_profile=None)
        t_h,sp_h=make_tree_and_spec()
        r_hf2,s_hf2,rec_hf2=b.tr.humanup_m1_teacher_xml(t_h,scene_raw,sp_h,lim,caps,stage1_hf_map=True,stage1_hf_profile='hf2_base')
        # Default None and 'hf2_base' MUST be 100% byte-identical!
        self.assertEqual(r_none,r_hf2);self.assertEqual(s_none,s_hf2);self.assertEqual(rec_none,rec_hf2)

        def parse_scope(prof):
            t_p,sp_p=make_tree_and_spec()
            r_b,_,rec_p=b.tr.humanup_m1_teacher_xml(t_p,scene_raw,sp_p,lim,caps,stage1_hf_map=True,stage1_hf_profile=prof)
            rt_x=ET.fromstring(r_b)
            pairs={p.attrib['name']:p.attrib for p in rt_x.find('contact').findall('pair')}
            jnts={j.attrib['name']:j.attrib for j in rt_x.iter('joint') if j.attrib.get('name') in b.tr.HUMANUP_JOINTS}
            return pairs,jnts,rec_p

        foot_pairs={'m1_floor_'+fn for fn in b.tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS}
        p_b,j_b,rec_b=parse_scope('hf3_foot_only')
        p_c,j_c,rec_c=parse_scope('hf3_waist_only')
        p_d,j_d,rec_d=parse_scope('hf3_combined')
        self.assertEqual(len(p_b),112);self.assertEqual(len(p_c),112);self.assertEqual(len(p_d),112)

        def _fvec(s):return [float(x) for x in s.split()]
        # B_foot_only: ONLY 4 foot-floor pairs changed to [0.004, 1.0]; torso & other 10 floor pairs=[0.01, 1.0]; 97 self pairs unchanged (None); all 23 joints=[0.01, 1.0] & no margin!
        foot_cnt=0;other_fl_cnt=0;self_cnt=0
        for pn,pa in p_b.items():
            if pn in foot_pairs:
                np.testing.assert_allclose(_fvec(pa.get('solref')),[.004,1.],atol=1e-12,rtol=0);foot_cnt+=1
            elif pn.startswith('m1_floor_'):
                np.testing.assert_allclose(_fvec(pa.get('solref')),[.01,1.],atol=1e-12,rtol=0);other_fl_cnt+=1
            else:
                self.assertIsNone(pa.get('solref'));self_cnt+=1
        self.assertEqual((foot_cnt,other_fl_cnt,self_cnt),(4,11,97))
        np.testing.assert_allclose(_fvec(p_b['m1_floor_m1_torso_link_0']['solref']),[.01,1.],atol=1e-12,rtol=0)
        for jn,ja in j_b.items():
            np.testing.assert_allclose(_fvec(ja['solreflimit']),[.01,1.],atol=1e-12,rtol=0);self.assertNotIn('margin',ja)

        # C_waist_only: ONLY waist_pitch_joint has margin=0.015 & solreflimit=[0.005, 1.0]; waist_roll & other 22 joints=[0.01, 1.0] no margin; ALL 15 floor=[0.01, 1.0]!
        for pn,pa in p_c.items():
            if pn.startswith('m1_floor_'):np.testing.assert_allclose(_fvec(pa.get('solref')),[.01,1.],atol=1e-12,rtol=0)
            else:self.assertIsNone(pa.get('solref'))
        for jn,ja in j_c.items():
            if jn=='waist_pitch_joint':
                np.testing.assert_allclose(_fvec(ja['solreflimit']),[.005,1.],atol=1e-12,rtol=0)
                self.assertAlmostEqual(float(ja['margin']),.015,places=12)
            else:
                np.testing.assert_allclose(_fvec(ja['solreflimit']),[.01,1.],atol=1e-12,rtol=0);self.assertNotIn('margin',ja)

        # D_combined: exact union of B_foot_only and C_waist_only!
        self.assertEqual(p_d,p_b);self.assertEqual(j_d,j_c)

        # HF4: exact union relative to D, zero joint changes, no historical route mutation.
        upper_pairs={'m1_floor_'+fn for fn in b.tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS}
        self.assertEqual(len(upper_pairs),3)
        for prof,expected_foot,expected_upper in (
                ('hf4_foot_moderate',True,False),
                ('hf4_upper_support',False,True),
                ('hf4_combined',True,True)):
            pp,jj,rr=parse_scope(prof)
            self.assertEqual(jj,j_d)
            self.assertEqual(set(pp),set(p_d))
            changed={n for n in pp if pp[n]!=p_d[n]}
            expected=(foot_pairs if expected_foot else set()) | (upper_pairs if expected_upper else set())
            self.assertEqual(changed,expected)
            for pn in changed:
                v=pp[pn].copy();v['solref']=p_d[pn]['solref']
                self.assertEqual(v,p_d[pn])
                np.testing.assert_allclose(_fvec(pp[pn]['solref']),
                                           [.006 if pn in foot_pairs else .007,1.],atol=1e-12,rtol=0)
            self.assertTrue(b.tr.HUMANUP_M1_STAGE1_HF3_PROFILES[prof]['conditional'])
            self.assertNotIn(prof,arm_prof_names)
            if expected_upper:self.assertEqual(set(rr['upper_floor_pair_names']),upper_pairs)
            else:self.assertNotIn('upper_floor_pair_names',rr)
            with self.assertRaisesRegex(RuntimeError,'M1_XML_HF_PROFILE_REQUIRES_STAGE1_HF_MAP'):
                b.tr.humanup_m1_resolve_hf_profile(False,prof)

    def test_per_pair_ms_analytic_neg_no_contact_counterexample_and_foot_telemetry(self):
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        from unittest import mock
        import sys, types
        jax=self._fake_jax()
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        mid=.5*(lim[:,0]+lim[:,1])
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(list(b.tr.HUMANUP_JOINTS),lim)
        @dataclass
        class FakeContact:
            geom:object;dim:object;efc_address:object;dist:object;includemargin:object;frame:object;friction:object;pos:object
        @dataclass
        class FakeData:
            qpos:object;qvel:object;ctrl:object;time:object;qacc:object
            qfrc_actuator:object;qfrc_applied:object;xfrc_applied:object
            qfrc_bias:object;qfrc_passive:object;qfrc_constraint:object;qfrc_smooth:object;qacc_smooth:object
            efc_force:object;efc_type:object;efc_J:object;efc_aref:object
            geom_xpos:object;geom_xmat:object;site_xpos:object;site_xmat:object
            xpos:object;xmat:object;cvel:object;subtree_com:object;contact:object
            def replace(self,**kw):return replace(self,**kw)
        @dataclass
        class FakeState:
            data:object;obs:object;reward:object;done:object;metrics:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        class FakeMjxEnv:
            def __init__(self,cfg):self._cfg=cfg

        # Geoms: 0=floor, 1..4=4 foot capsules, 5=pair0_a, 6=pair0_b, 7=pair1_a, 8=pair1_b, 9..11=legacy
        # Foot capsule 1 has contact detected & active (dist=-0.001, normal=100N);
        # Foot capsule 2 has contact detected ONLY (dist=+0.002 >= 0 -> detected=True, active=False!).
        # Counterexample: pair 0 (5,6) has analytic gap = -0.004 < 0 and NO active contact,
        # while pair 1 (7,8) IS ACTIVE (dist=-0.001, loaded)! Old global check masked pair 0; new per-pair check MUST catch pair 0!
        mode_flag={'pair0_active':False}
        def make_data(qpos,t):
            gpos=np.zeros((12,3),np.float32)
            for gi in range(1,5):gpos[gi]=[0.,0.,.10]
            gpos[5]=[0.,0.,.50];gpos[6]=[.036,0.,.50]   # pair 0: dist=0.036, r=0.02+0.02 -> analytic=-0.004 < 0!
            gpos[7]=[0.,.50,.50];gpos[8]=[.039,.50,.50] # pair 1: dist=0.039, r=0.02+0.02 -> analytic=-0.001 < 0!
            gpos[9]=[0.,2.,1.];gpos[10]=[0.,3.,1.];gpos[11]=[0.,4.,1.]
            gmat=np.broadcast_to(np.eye(3,dtype=np.float32),(12,3,3)).reshape(12,9).copy()
            # 4 contact slots: [0,1] foot0 active, [0,2] foot1 detected-not-active, [7,8] self pair1 active, [5,6] inactive/active
            c_geom=np.array([[0,1],[0,2],[7,8],[5,6]],np.int32)
            c_dist=np.array([-.001,.002,-.001,-.001 if mode_flag['pair0_active'] else .005],np.float32)
            c_dim=np.array([3,3,3,3],np.int32)
            c_adr=np.array([0,-1,4,8 if mode_flag['pair0_active'] else -1],np.int32)
            ef=np.zeros(13,np.float32);et=np.full(13,6,np.int32)
            ef[0:4]=25.;ef[4:8]=5.
            if mode_flag['pair0_active']:ef[8:12]=5.
            # Row 12 is waist_pitch joint limit (efc_type=3)
            et[12]=3;ef[12]=12.0
            eJ=np.zeros((13,29),np.float32);eJ[12,6+14]=1.0
            qfrc_c=np.zeros(29,np.float32);qfrc_c[6+14]=17.0  # 12.0 limit + 5.0 other constraint!
            c_frame=np.zeros((4,9),np.float32);c_frame[:,2]=1.;c_frame[:,3]=1.;c_frame[:,7]=1.
            ct=FakeContact(c_geom,c_dim,c_adr,c_dist,np.zeros(4,np.float32),c_frame,np.ones((4,5),np.float32),np.zeros((4,3),np.float32))
            return FakeData(
                qpos=qpos.copy(),qvel=np.zeros(29,np.float32),ctrl=np.zeros(23,np.float32),time=np.asarray(t,np.float32),
                qacc=np.zeros(29,np.float32),qfrc_actuator=np.zeros(29,np.float32),qfrc_applied=np.zeros(29,np.float32),
                xfrc_applied=np.zeros((12,6),np.float32),qfrc_bias=np.zeros(29,np.float32),qfrc_passive=np.zeros(29,np.float32),
                qfrc_constraint=qfrc_c,qfrc_smooth=np.zeros(29,np.float32),qacc_smooth=np.zeros(29,np.float32),
                efc_force=ef,efc_type=et,efc_J=eJ,efc_aref=np.zeros(13,np.float32),
                geom_xpos=gpos,geom_xmat=gmat,site_xpos=np.zeros((4,3),np.float32),
                site_xmat=np.broadcast_to(np.eye(3,dtype=np.float32),(4,3,3)).reshape(4,9).copy(),
                xpos=np.zeros((12,3),np.float32),xmat=gmat.copy(),cvel=np.zeros((12,6),np.float32),
                subtree_com=np.zeros((12,3),np.float32),contact=ct)
        fake_mjx=SimpleNamespace(put_model=lambda m:m,step=lambda mm,d:make_data(d.qpos,float(d.time)+.001),forward=lambda mm,d:d)
        fake_mjx_env=SimpleNamespace(MjxEnv=FakeMjxEnv,State=FakeState,init=lambda mm,qpos,qvel,ctrl:make_data(qpos,0.))
        fake_cfg=SimpleNamespace(ConfigDict=lambda d:d)
        gsz=np.full((12,3),[.02,.05,0.],np.float32);gsz[0]=[0.,0.,0.]
        fake_model=SimpleNamespace(
            opt=SimpleNamespace(timestep=b.tr.HUMANUP_M1_PHYSICS_DT,cone=0),
            nbody=12,ngeom=12,body_rootid=np.zeros(12,np.int32),geom_bodyid=np.arange(12,dtype=np.int32),
            geom_size=gsz,geom_pos=np.zeros((12,3),np.float32))
        q0=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()])
        bank=dict(qpos=q0[None,:],qvel=np.zeros((1,29),np.float32),ctrl=np.zeros((1,23),np.float32))
        prims=[dict(name=fn) for fn in b.tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS]
        receipt=dict(
            physics_clock=dict(sim_dt=b.tr.HUMANUP_M1_PHYSICS_DT,decimation=20,control_dt=b.tr.HUMANUP_M1_CONTROL_DT),
            limits=lim,source_reward_limits=lim,caps=np.full(23,50.,np.float32),
            kp=np.full(23,10.,np.float32),kd=np.full(23,1.,np.float32),
            floor_id=0,ground_ids=[1,2,3,4],primitives=prims,
            guard_ids=[[9,10],[9,11],[10,11]],legacy_guard_ordered_ids=[[9,10],[9,11],[10,11]],
            mapped_self_ids=[[5,6],[7,8]]+[[9,10]]*6,
            foot_bodies=[1,2],foot_sites=[0,1],head_sites=[2,3],pelvis_body=1,bodyweight_n=327.)
        def fake_contact(jp,efc_f,geom,dim,addr,dist,margin,frame,fric,gb,nbody):
            nrm=np.array([100.,0.,20.,20. if mode_flag['pair0_active'] else 0.],np.float32)
            val=np.array([True,False,True,mode_flag['pair0_active']],bool)
            return dict(body_net=np.zeros((nbody,3),np.float32),unknown_active=np.zeros(4,bool),valid=val,normal=nrm)
        fake_mp=types.ModuleType('mujoco_playground');fake_mp_src=types.ModuleType('mujoco_playground._src')
        fake_mp_src.mjx_env=fake_mjx_env;fake_mp._src=fake_mp_src
        fake_mlc=types.ModuleType('ml_collections');fake_mlc.config_dict=fake_cfg
        mods={'mujoco_playground':fake_mp,'mujoco_playground._src':fake_mp_src,
              'mujoco_playground._src.mjx_env':fake_mjx_env,'ml_collections':fake_mlc}
        with mock.patch.dict(sys.modules,mods):
            env,measure=b.rt.humanup_m1_native_environment(jax,np,fake_mjx,fake_model,bank,receipt,
                fake_contact,b.HUMANUP_M1_R2_GATES,diagnostic=True,r5=True,stage1_env_mapping=True,
                joint_abort_vec=j_abort,stage1_hf_map=True)
            # Counterexample: pair 0 analytic=-4mm inactive, pair 1 active -> MUST flag pair 0 and NOT be masked!
            mode_flag['pair0_active']=False
            w_bad=measure(make_data(q0,0.))
            self.assertTrue(bool(w_bad['mapped_self_active']))  # pair 1 is active
            self.assertTrue(bool(w_bad['ms_analytic_neg_no_contact']))  # pair 0 NOT masked by pair 1!
            self.assertTrue(bool(w_bad['_diag_ms_pair_aneg_noc_8'][0]))
            self.assertFalse(bool(w_bad['_diag_ms_pair_aneg_noc_8'][1]))
            # Foot detected vs constraint active distinction + other_constraint_force_23 decomposition
            np.testing.assert_array_equal(w_bad['_diag_foot_contact_detected_4'],[True,True,False,False])
            np.testing.assert_array_equal(w_bad['_diag_foot_constraint_active_4'],[True,False,False,False])
            self.assertAlmostEqual(float(w_bad['_diag_foot_contact_normal_4'][0]),100.,places=4)
            self.assertAlmostEqual(float(w_bad['jlim_gen_force_23'][14]),12.,places=4)
            self.assertAlmostEqual(float(w_bad['_diag_other_constraint_force_23'][14]),5.,places=4)
            # Positive control: when pair 0 IS active, per-pair flag clears cleanly
            mode_flag['pair0_active']=True
            w_ok=measure(make_data(q0,0.))
            self.assertFalse(bool(w_ok['ms_analytic_neg_no_contact']))
            self.assertFalse(bool(np.any(w_ok['_diag_ms_pair_aneg_noc_8'])))
            # Conditional 0.5ms / 40 clock accepted ONLY when stage1_hf_map=True, rejected when False!
            m_dt05=SimpleNamespace(**{**fake_model.__dict__,'opt':SimpleNamespace(timestep=.0005,cone=0)})
            r_dt05={**receipt,'physics_clock':dict(sim_dt=.0005,decimation=40,control_dt=.02)}
            env05,_=b.rt.humanup_m1_native_environment(jax,np,fake_mjx,m_dt05,bank,r_dt05,
                fake_contact,b.HUMANUP_M1_R2_GATES,r5=True,stage1_env_mapping=True,joint_abort_vec=j_abort,stage1_hf_map=True)
            self.assertEqual(env05._cfg['sim_dt'],.0005)
            with self.assertRaisesRegex(RuntimeError,'M1_R1_CLOCK_BINDING'):
                b.rt.humanup_m1_native_environment(jax,np,fake_mjx,m_dt05,bank,r_dt05,
                    fake_contact,b.HUMANUP_M1_R2_GATES,r5=True,stage1_env_mapping=False,stage1_hf_map=False)

    def test_hf3_dual_mode_matched_diag_replay_cutoff_and_all_four_score_outcomes(self):
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        from unittest import mock
        jax=self._fake_jax()
        joints=list(b.tr.HUMANUP_JOINTS);lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        params=dict(std=np.ones(23,np.float32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx):
            d=Data(np.zeros(30,np.float32),np.zeros(29,np.float32),np.zeros(23,np.float32),np.asarray(0.,np.float32))
            w=dict(ground_gap=np.asarray(0.,np.float32),joint_excess=np.asarray(0.,np.float32),
                   foot_load=np.zeros(2,np.float32),ground_load=np.asarray(0.,np.float32),
                   root_height=np.asarray(.5,np.float32),head=np.array([.8,.8],np.float32))
            info=dict(m1_index=np.asarray(idx,np.int32),m1_regularization=np.asarray(1.,np.float32),
                m1_substeps=np.asarray(0,np.int32),m1_physical_fault=np.asarray(False),
                m1_source_fault=np.asarray(False),m1_tech_fault=np.asarray(False),
                m1_tech_cause_bits=np.asarray(0,np.int32),m1_hard_joint_fault=np.asarray(False),
                m1_hard_pen_fault=np.asarray(False),m1_hard_self_fault=np.asarray(False),
                m1_hard_guard_fault=np.asarray(False),m1_hard_chatter_fault=np.asarray(False),
                m1_hard_severe_root_fault=np.asarray(False),m1_timeout=np.asarray(False),
                m1_mapped_self_gap=np.asarray(1.,np.float32),m1_mapped_self_analytic_gap=np.asarray(1.,np.float32),
                m1_legacy_guard_shadow_gap=np.asarray(1.,np.float32),
                m1_source_target=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),m1_witness=w)
            return State(d,np.zeros(868,np.float32),np.asarray(0.,np.float32),np.asarray(0.,np.float32),info)
        f_tpl,s_tpl=make_tpl(0),make_tpl(4)
        # 14 exact HF3 lanes; use compact horizons (4 core, 6 retention) for instant offline test
        lanes=b.rt.HUMANUP_M1_S1_HF3_ALL_LANES
        horizons=(4,)*10+(6,)*4
        def fake_rma(j,jp,p,obs,use_h):
            n=obs.shape[0];return np.zeros((n,23),np.float32),np.zeros(n,np.float32),None,None
        # Arm behavior per lane:
        #   Lane 0 (ground, idx 0): A stops at ctrl 1 (pen -3.6mm); B & D survive to ctrl 4 (pen -1.8mm); C stops at ctrl 1
        #   Lane 7293 (joint, idx 7): A stops at ctrl 1 (waist_pitch q=+0.542 -> exc 22mrad); C & D survive to ctrl 4 (q=+0.524 -> exc 4mrad)
        #   Lane 6489..7953 (retention, idx 10..13): all arms survive full horizon 6 (zero regression!)
        def make_arm_task(arm):
            calls=[0]
            def step_a(st,a_raw):
                t=calls[0];calls[0]+=1;n=len(st.done);alive=(st.done==0)
                req_t=0.5*np.clip(a_raw,-10.,10.)
                exec_t=np.clip(req_t,lim[:,0],lim[:,1])
                phys=np.zeros(n,bool);sub=np.where(alive,20,0).astype(np.int32)
                hp=np.zeros(n,bool);hj=np.zeros(n,bool)
                fg4=np.full((n,20,4),-.0005,np.float32)
                qp=np.zeros((n,20,30),np.float32)
                if alive[0] and arm in ('A_hf2','C_waist_only') and t==1:
                    phys[0]=True;hp[0]=True;sub[0]=12;fg4[0,:12,0]=-.0036
                elif alive[0] and arm in ('B_foot_only','D_combined'):
                    fg4[0,:,0]=-.0018
                if alive[7] and arm in ('A_hf2','B_foot_only') and t==1:
                    phys[7]=True;hj[7]=True;sub[7]=10;qp[7,:10,7+14]=.542
                elif alive[7] and arm in ('C_waist_only','D_combined'):
                    qp[7,:,7+14]=.524
                new_done=np.where(alive,phys.astype(np.float32),st.done)
                vs=np.zeros((n,20),bool)
                for i in range(n):
                    if alive[i]:vs[i,:sub[i]]=True
                gg15=np.full((n,20,15),-.0005,np.float32);gg15[:,:,0:4]=fg4
                md=dict(
                    valid_step=vs,physical_stop=np.broadcast_to(phys[:,None],(n,20)).copy(),
                    time=np.zeros((n,20),np.float32),qpos=qp,qvel=np.zeros((n,20,29),np.float32),
                    qacc=np.zeros((n,20,29),np.float32),ctrl=np.zeros((n,20,23),np.float32),
                    pre_step_applied_tau=np.zeros((n,20,23),np.float32),predicted_unclipped_tau=np.zeros((n,20,23),np.float32),
                    qfrc_actuator=np.zeros((n,20,29),np.float32),qfrc_constraint=np.zeros((n,20,29),np.float32),
                    qfrc_bias=np.zeros((n,20,29),np.float32),qfrc_passive=np.zeros((n,20,29),np.float32),
                    contact_lf0_cls=np.ones((n,20,2),np.int32),contact_old_lf0_cls=np.ones((n,20,2),np.int32),
                    contact_res_min=np.zeros((n,20,2),np.float32),contact_res_max_abs=np.zeros((n,20,2),np.float32),
                    contact_boundary_eq=np.zeros((n,20,2),bool),
                    ground_gaps_15=gg15,mapped_self_analytic_8=np.full((n,20,8),.01,np.float32),
                    legacy_guard_shadow_3=np.full((n,20,3),.02,np.float32),
                    ms_pair_analytic_neg_no_contact_8=np.zeros((n,20,8),bool),
                    other_constraint_force_23=np.zeros((n,20,23),np.float32),
                    foot_ground_gaps_4=fg4,foot_contact_detected_4=np.ones((n,20,4),bool),
                    foot_constraint_active_4=np.ones((n,20,4),bool),foot_contact_dist_4=fg4,
                    foot_contact_normal_4=np.full((n,20,4),50.,np.float32),foot_contact_rel_vn_4=np.zeros((n,20,4),np.float32),
                    foot_world_vz_2=np.zeros((n,20,2),np.float32),
                    jlim_gen_force_23=np.zeros((n,20,23),np.float32),tech_bits=np.zeros((n,20),np.int32))
                w={**st.info['m1_witness'],'ground_gap':np.min(fg4,axis=(1,2)),
                   'joint_excess':np.max(np.maximum(np.maximum(lim[:,0]-qp[:,:,7:30],qp[:,:,7:30]-lim[:,1]),0.),axis=(1,2))}
                return State(st.data,st.obs,st.reward,new_done,{**st.info,
                    'm1_substeps':sub,'m1_physical_fault':phys,'m1_hard_pen_fault':hp,'m1_hard_joint_fault':hj,
                    'm1_source_target':req_t,'m1_target':exec_t,'m1_witness':w,'m1_diagnostic':md})
            return SimpleNamespace(step=step_a)

        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_rma):
            arms_cl={a:(make_arm_task(a),f_tpl,s_tpl) for a,_ in b.rt.HUMANUP_M1_S1_HF3_ARM_PROFILES}
            cl_out=b.rt.humanup_m1_stage1_hf_matched_diag(
                jax,np,arms_cl,params,nm,nv,lim,gates,
                target_lanes=lanes,n_fallen=6554,n_standing=1638,max_controls=6,chunk_len=6,n_chunks=1,
                seed=7,joints=joints,execution_mode='closed_loop',baseline_arm='A_hf2',
                lane_horizons=horizons,compact_traces=True,return_raw_actions=True)
            arms_fx={a:(make_arm_task(a),f_tpl,s_tpl) for a,_ in b.rt.HUMANUP_M1_S1_HF3_ARM_PROFILES}
            fx_out=b.rt.humanup_m1_stage1_hf_matched_diag(
                jax,np,arms_fx,params,nm,nv,lim,gates,
                target_lanes=lanes,n_fallen=6554,n_standing=1638,max_controls=6,chunk_len=6,n_chunks=1,
                seed=7,joints=joints,execution_mode='fixed_action_replay',baseline_arm='A_hf2',
                lane_horizons=horizons,fixed_actions=cl_out['baseline_a_raw'],
                baseline_valid_controls=cl_out['baseline_ep1_len'],compact_traces=True)

        self.assertEqual(cl_out['schema'],'IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_DIAG_1')
        # Per-lane horizon cutoff: core lanes cap=4, retention lanes cap=6
        self.assertEqual(cl_out['lanes'][0]['arms']['B_foot_only']['ep1_len'],4)
        self.assertEqual(cl_out['lanes'][10]['arms']['A_hf2']['ep1_len'],6)
        # Fixed-action replay STRICTLY stops at Arm A's baseline terminal (ep1_len=2 on lane 0 & lane 7293, NEVER 4!)
        self.assertEqual(int(cl_out['baseline_ep1_len'][0]),2)
        self.assertEqual(fx_out['lanes'][0]['arms']['B_foot_only']['ep1_len'],2)
        self.assertTrue(fx_out['lanes'][0]['arms']['B_foot_only']['stopped_at_baseline_terminal'])
        self.assertEqual(fx_out['lanes'][7]['arms']['D_combined']['ep1_len'],2)
        # Exact action & target-processing parity verified
        self.assertEqual(fx_out['lanes'][0]['paired_vs_baseline']['B_foot_only']['shared_controls_a_raw_max_abs_diff'],0.0)
        self.assertEqual(fx_out['lanes'][0]['paired_vs_baseline']['B_foot_only']['shared_controls_exec_target_max_abs_diff'],0.0)
        # Compact trace slicing verified
        self.assertEqual(cl_out['traces']['lane0000_A_hf2__qpos'].shape[0],2)
        self.assertIn('lane0000_A_hf2__lf0_cls_counts_5',cl_out['traces'])

        # Score outcome 1: GO_REVIEW_HF3_POPULATION (never auto-authorizes population or training!)
        sc_go=b.humanup_m1_stage1_hf3_matched_score(cl_out,fx_out,frozen_state_verified=True)
        self.assertEqual(sc_go['status'],'GO_REVIEW_HF3_POPULATION')
        self.assertFalse(sc_go['population_authorized']);self.assertFalse(sc_go['training_authorized'])
        self.assertFalse(sc_go['scientific_recovery'])

        # Score outcome 2: HOLD_MATCHED_REGRESSION_OR_INTERACTION (when D loses B/C gain or retention regresses!)
        import copy
        cl_int=copy.deepcopy(cl_out);fx_int=copy.deepcopy(fx_out)
        cl_int['lanes'][10]['paired_vs_baseline']['D_combined']['delta_ep1_nf_len']=-4
        self.assertEqual(b.humanup_m1_stage1_hf3_matched_score(cl_int,fx_int)['status'],'HOLD_MATCHED_REGRESSION_OR_INTERACTION')

        # Score outcome 3: HOLD_MATCHED_INSUFFICIENT_GAIN (no regression, but D has zero ground/joint improvement)
        cl_ins=copy.deepcopy(cl_out);fx_ins=copy.deepcopy(fx_out)
        for m_i in (cl_ins,fx_ins):
            for l_i in m_i['lanes']:
                for a_i in ('B_foot_only','C_waist_only','D_combined'):
                    p=l_i['paired_vs_baseline'][a_i]
                    p['delta_foot_min_gap_m']=0.;p['delta_waist_pitch_excess_max_rad']=0.;p['delta_ep1_substeps']=0
                    p['fault_migration']['resolved']=False
        self.assertEqual(b.humanup_m1_stage1_hf3_matched_score(cl_ins,fx_ins)['status'],'HOLD_MATCHED_INSUFFICIENT_GAIN')

        # Score outcome 4: HOLD_TECHNICAL (frozen=False, tech_bits!=0, per-pair ms_aneg>0, replay parity drift)
        self.assertEqual(b.humanup_m1_stage1_hf3_matched_score(cl_out,fx_out,frozen_state_verified=False)['status'],'HOLD_TECHNICAL')
        cl_t=copy.deepcopy(cl_out);cl_t['lanes'][0]['arms']['D_combined']['ms_analytic_neg_no_contact_substeps_any']=1
        self.assertEqual(b.humanup_m1_stage1_hf3_matched_score(cl_t,fx_out)['status'],'HOLD_TECHNICAL')
        fx_d=copy.deepcopy(fx_out);fx_d['lanes'][0]['paired_vs_baseline']['B_foot_only']['shared_controls_exec_target_max_abs_diff']=1e-3
        self.assertEqual(b.humanup_m1_stage1_hf3_matched_score(cl_out,fx_d)['status'],'HOLD_TECHNICAL')

    def test_hf3_pop_check_fails_closed_without_go_review_matched_archive(self):
        import io, json, tarfile
        # 1) Conditional / baseline profiles rejected for population check
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF3_POP_PROFILE'):
            b.humanup_m1_stage1_hf3_pop_check(['a']*7+['hf3_foot_dt05'],mode='plan')
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF3_POP_PROFILE'):
            b.humanup_m1_stage1_hf3_pop_check(['a']*7+['hf2_base'],mode='plan')
        # 2) Matched archive without status=='GO_REVIEW_HF3_POPULATION' rejected fail-closed!
        with tempfile.TemporaryDirectory() as tmp:
            tp=Path(tmp)/'matched_hold.tar.gz'
            p_raw=b'{"schema":"IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_CHECK_1"}'
            c_raw=json.dumps(dict(status='HOLD_MATCHED_INSUFFICIENT_GAIN',plan_sha256=b.rt.sha(p_raw),
                                  optimizer_updates=0,training_authorized=False)).encode()
            with tarfile.open(tp,'w:gz') as tf:
                for nm_f,dat in (('slot/plan.json',p_raw),('slot/complete.json',c_raw)):
                    ti=tarfile.TarInfo(nm_f);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF3_POP_MATCHED_ADMISSION_REQUIRED'):
                b.humanup_m1_stage1_hf3_pop_check(['a']*6+[str(tp),'hf3_combined'],mode='plan')


class HumanUPM1Stage1HF4MatchedTest(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I — HF4: HF3 Rebase Contact Response & Whole-Body Load Continuity.
    ZERO native simulation, ZERO CPU MuJoCo physics, ZERO GPU/MJX, ZERO PPO/optimizer execution.
    """
    @staticmethod
    def _fake_jax():
        return HumanUPM1PPOP3Test._fake_jax()

    def test_hf3_archive_auth_tamper_and_pop_route_rejects_hold(self):
        hf3=os.environ.get('HUMANUP_M1_S1_HF3_ARCHIVE')
        if not hf3:self.skipTest('exact Stage I HF3 archive (Pz6bTdbm) required')
        src_sha='7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075'
        ref_ev,arc=b.humanup_m1_s1_hf3_ref(
            hf3,b.HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA,b.HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA,src_sha)
        self.assertEqual(ref_ev['status'],'HOLD_MATCHED_REGRESSION_OR_INTERACTION')
        self.assertTrue(ref_ev['tech_ok'])
        self.assertEqual(ref_ev['source'],b.HUMANUP_M1_S1_HF4_PARENT)
        self.assertEqual(ref_ev['plan_sha256'],b.HUMANUP_M1_S1_HF3_REF_DIGEST)
        self.assertEqual(ref_ev['model_d_sha256'],b.HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA)
        self.assertNotEqual(ref_ev['model_d_sha256'],ref_ev['model_a_sha256'])
        self.assertEqual(ref_ev['total_active_controls_executed'],1558)
        self.assertEqual(ref_ev['total_actual_mjx_substeps'],30464)
        self.assertEqual(set(arc['d_a_raw'].keys()),set(b.rt.HUMANUP_M1_S1_HF3_ALL_LANES))
        self.assertEqual(arc['lanes'][7698]['A_hf2']['ep1_nf_len'],43)
        self.assertEqual(arc['lanes'][7698]['D_combined']['ep1_nf_len'],38)
        self.assertEqual(arc['lanes'][7953]['D_combined']['ep1_substeps'],820)
        # HF3 population-GO route MUST reject this real HF3 HOLD archive!
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF3_POP_MATCHED_ADMISSION_REQUIRED'):
            b.humanup_m1_stage1_hf3_pop_check(['a']*6+[hf3,'hf3_combined'],mode='plan')
        # Tampered archive rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(hf3).read_bytes());bad[-23]^=1
            bp=Path(tmp)/'bad_hf3.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF4_HF3_HASH'):
                b.humanup_m1_s1_hf3_ref(bp,b.HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA,b.HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA,src_sha)
        # Wrong D model SHA rejected (e.g., passing model.json A SHA as D!)
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF4_HF3_CONTRACT'):
            b.humanup_m1_s1_hf3_ref(hf3,b.HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA,b.HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA,src_sha)
        # HF2 archive rejected as substitute for HF3
        hf2=os.environ.get('HUMANUP_M1_S1_HF2_ARCHIVE')
        if hf2:
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF4_HF3_FILE'):
                b.humanup_m1_s1_hf3_ref(hf2,b.HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA,b.HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA,src_sha)

    def test_hf4_upper_pair_telemetry_in_native_env(self):
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        from unittest import mock
        import sys, types
        jax=self._fake_jax()
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        mid=.5*(lim[:,0]+lim[:,1])
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(list(b.tr.HUMANUP_JOINTS),lim)
        @dataclass
        class FakeContact:
            geom:object;dim:object;efc_address:object;dist:object;includemargin:object;frame:object;friction:object;pos:object
        @dataclass
        class FakeData:
            qpos:object;qvel:object;ctrl:object;time:object;qacc:object
            qfrc_actuator:object;qfrc_applied:object;xfrc_applied:object
            qfrc_bias:object;qfrc_passive:object;qfrc_constraint:object;qfrc_smooth:object;qacc_smooth:object
            efc_force:object;efc_type:object;efc_J:object;efc_aref:object
            geom_xpos:object;geom_xmat:object;site_xpos:object;site_xmat:object
            xpos:object;xmat:object;cvel:object;subtree_com:object;contact:object
            def replace(self,**kw):return replace(self,**kw)
        @dataclass
        class FakeState:
            data:object;obs:object;reward:object;done:object;metrics:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        class FakeMjxEnv:
            def __init__(self,cfg):self._cfg=cfg

        # 16 geoms: 0=floor, 1..4=4 foot prims, 5..7=3 upper prims (torso, L_sh_yaw, R_sh_yaw), 8..15=8 other prims
        prim_names=list(b.tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS)+list(b.tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS)+[f'm1_other_{i}' for i in range(8)]
        def make_data(qpos,t):
            gpos=np.full((16,3),[0.,0.,.20],np.float32)
            gpos[5]=[0.,0.,.068]   # torso capsule: size r=.02, hl=.05 -> gap = 0.068 - 0.07 = -0.002
            gpos[7]=[0.,0.,.072]   # right_shoulder_yaw: gap = +0.002 (detected not active)
            gmat=np.broadcast_to(np.eye(3,dtype=np.float32),(16,3,3)).reshape(16,9).copy()
            # 2 upper contacts: [0,5] torso active (dist=-0.002, normal=180N), [0,7] R_sh_yaw detected-not-active (dist=+0.002)
            c_geom=np.array([[0,5],[0,7]],np.int32)
            c_dist=np.array([-.002,.002],np.float32)
            c_dim=np.array([3,3],np.int32)
            c_adr=np.array([0,-1],np.int32)
            ef=np.zeros(4,np.float32);ef[:]=45.
            et=np.full(4,6,np.int32);eJ=np.zeros((4,29),np.float32)
            c_frame=np.zeros((2,9),np.float32);c_frame[:,2]=1.;c_frame[:,3]=1.;c_frame[:,7]=1.
            cvel=np.zeros((16,6),np.float32);cvel[5,5]=-.25  # closing torso vz=-0.25 m/s
            ct=FakeContact(c_geom,c_dim,c_adr,c_dist,np.zeros(2,np.float32),c_frame,np.ones((2,5),np.float32),np.zeros((2,3),np.float32))
            return FakeData(
                qpos=qpos.copy(),qvel=np.zeros(29,np.float32),ctrl=np.zeros(23,np.float32),time=np.asarray(t,np.float32),
                qacc=np.zeros(29,np.float32),qfrc_actuator=np.zeros(29,np.float32),qfrc_applied=np.zeros(29,np.float32),
                xfrc_applied=np.zeros((16,6),np.float32),qfrc_bias=np.zeros(29,np.float32),qfrc_passive=np.zeros(29,np.float32),
                qfrc_constraint=np.zeros(29,np.float32),qfrc_smooth=np.zeros(29,np.float32),qacc_smooth=np.zeros(29,np.float32),
                efc_force=ef,efc_type=et,efc_J=eJ,efc_aref=np.zeros(4,np.float32),
                geom_xpos=gpos,geom_xmat=gmat,site_xpos=np.zeros((4,3),np.float32),
                site_xmat=np.broadcast_to(np.eye(3,dtype=np.float32),(4,3,3)).reshape(4,9).copy(),
                xpos=np.zeros((16,3),np.float32),xmat=gmat.copy(),cvel=cvel,
                subtree_com=np.zeros((16,3),np.float32),contact=ct)
        fake_mjx=SimpleNamespace(put_model=lambda m:m,step=lambda mm,d:make_data(d.qpos,float(d.time)+.001),forward=lambda mm,d:d)
        fake_mjx_env=SimpleNamespace(MjxEnv=FakeMjxEnv,State=FakeState,init=lambda mm,qpos,qvel,ctrl:make_data(qpos,0.))
        fake_cfg=SimpleNamespace(ConfigDict=lambda d:d)
        gsz=np.full((16,3),[.02,.05,0.],np.float32);gsz[0]=[0.,0.,0.]
        fake_model=SimpleNamespace(
            opt=SimpleNamespace(timestep=b.tr.HUMANUP_M1_PHYSICS_DT,cone=0),
            nbody=16,ngeom=16,body_rootid=np.zeros(16,np.int32),geom_bodyid=np.arange(16,dtype=np.int32),
            geom_size=gsz,geom_pos=np.zeros((16,3),np.float32))
        q0=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()])
        bank=dict(qpos=q0[None,:],qvel=np.zeros((1,29),np.float32),ctrl=np.zeros((1,23),np.float32))
        receipt=dict(
            physics_clock=dict(sim_dt=b.tr.HUMANUP_M1_PHYSICS_DT,decimation=20,control_dt=b.tr.HUMANUP_M1_CONTROL_DT),
            limits=lim,source_reward_limits=lim,caps=np.full(23,50.,np.float32),
            kp=np.full(23,10.,np.float32),kd=np.full(23,1.,np.float32),
            floor_id=0,ground_ids=list(range(1,16)),primitives=[dict(name=pn) for pn in prim_names],
            guard_ids=[[8,9],[8,10],[9,10]],legacy_guard_ordered_ids=[[8,9],[8,10],[9,10]],
            mapped_self_ids=[[8,9]]*8,
            foot_bodies=[1,2],foot_sites=[0,1],head_sites=[2,3],pelvis_body=1,bodyweight_n=327.)
        def fake_contact(jp,efc_f,geom,dim,addr,dist,margin,frame,fric,gb,nbody):
            return dict(body_net=np.zeros((nbody,3),np.float32),unknown_active=np.zeros(2,bool),
                        valid=np.array([True,False],bool),normal=np.array([180.,0.],np.float32))
        fake_mp=types.ModuleType('mujoco_playground');fake_mp_src=types.ModuleType('mujoco_playground._src')
        fake_mp_src.mjx_env=fake_mjx_env;fake_mp._src=fake_mp_src
        fake_mlc=types.ModuleType('ml_collections');fake_mlc.config_dict=fake_cfg
        mods={'mujoco_playground':fake_mp,'mujoco_playground._src':fake_mp_src,
              'mujoco_playground._src.mjx_env':fake_mjx_env,'ml_collections':fake_mlc}
        with mock.patch.dict(sys.modules,mods):
            _,measure=b.rt.humanup_m1_native_environment(jax,np,fake_mjx,fake_model,bank,receipt,
                fake_contact,b.HUMANUP_M1_R2_GATES,diagnostic=True,r5=True,stage1_env_mapping=True,
                joint_abort_vec=j_abort,stage1_hf_map=True)
            w=measure(make_data(q0,0.))
            np.testing.assert_array_equal(w['_diag_upper_contact_detected_3'],[True,False,True])
            np.testing.assert_array_equal(w['_diag_upper_constraint_active_3'],[True,False,False])
            self.assertAlmostEqual(float(w['_diag_upper_contact_normal_3'][0]),180.,places=4)
            self.assertAlmostEqual(float(w['_diag_upper_contact_rel_vn_3'][0]),-.25,places=4)
            self.assertAlmostEqual(float(w['_diag_upper_ground_gaps_3'][0]),-.002,places=5)

    def test_hf4_common_prefix_malformed_legacy_and_all_score_outcomes(self):
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        from unittest import mock
        import copy
        jax=self._fake_jax()
        joints=list(b.tr.HUMANUP_JOINTS);lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        params=dict(std=np.ones(23,np.float32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        gp_names=list(b.tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS)+list(b.tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS)+[f'm1_o_{i}' for i in range(8)]
        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx):
            d=Data(np.zeros(30,np.float32),np.zeros(29,np.float32),np.zeros(23,np.float32),np.asarray(0.,np.float32))
            w=dict(ground_gap=np.asarray(0.,np.float32),joint_excess=np.asarray(0.,np.float32),
                   foot_load=np.zeros(2,np.float32),ground_load=np.asarray(0.,np.float32),
                   root_height=np.asarray(.5,np.float32),head=np.array([.8,.8],np.float32))
            info=dict(m1_index=np.asarray(idx,np.int32),m1_regularization=np.asarray(1.,np.float32),
                m1_substeps=np.asarray(0,np.int32),m1_physical_fault=np.asarray(False),
                m1_source_fault=np.asarray(False),m1_tech_fault=np.asarray(False),
                m1_tech_cause_bits=np.asarray(0,np.int32),m1_hard_joint_fault=np.asarray(False),
                m1_hard_pen_fault=np.asarray(False),m1_hard_self_fault=np.asarray(False),
                m1_hard_guard_fault=np.asarray(False),m1_hard_chatter_fault=np.asarray(False),
                m1_hard_severe_root_fault=np.asarray(False),m1_timeout=np.asarray(False),
                m1_mapped_self_gap=np.asarray(1.,np.float32),m1_mapped_self_analytic_gap=np.asarray(1.,np.float32),
                m1_legacy_guard_shadow_gap=np.asarray(1.,np.float32),
                m1_source_target=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),m1_witness=w)
            return State(d,np.zeros(868,np.float32),np.asarray(0.,np.float32),np.asarray(0.,np.float32),info)
        f_tpl,s_tpl=make_tpl(0),make_tpl(4)
        def fake_rma(j,jp,p,obs,use_h):
            n=obs.shape[0];return np.zeros((n,23),np.float32),np.zeros(n,np.float32),None,None

        # 1) Test malformed common_prefix_bodyweight_n rejections + legacy no-arg behavior on 2 lanes
        def make_tiny_task(time_shift=0.,nonfin=False,drop_key=None,noncontig=False,include_upper=True):
            calls=[0]
            def step_a(st,a_raw):
                t=calls[0];calls[0]+=1;n=len(st.done);alive=(st.done==0)
                sub=np.where(alive,20,0).astype(np.int32)
                vs=np.zeros((n,20),bool)
                for i in range(n):
                    if alive[i]:vs[i,:sub[i]]=True
                if noncontig and t==0:vs[0,5]=False
                tm=np.broadcast_to((t*20+np.arange(1,21,dtype=np.float32))*.001+time_shift,(n,20)).copy()
                fl=np.full((n,20,2),100.,np.float32)
                if nonfin:fl[0,0,0]=np.nan
                md=dict(
                    valid_step=vs,physical_stop=np.zeros((n,20),bool),time=tm,
                    qpos=np.full((n,20,30),.5,np.float32),qvel=np.zeros((n,20,29),np.float32),
                    qacc=np.zeros((n,20,29),np.float32),ctrl=np.zeros((n,20,23),np.float32),
                    pre_step_applied_tau=np.zeros((n,20,23),np.float32),predicted_unclipped_tau=np.zeros((n,20,23),np.float32),
                    qfrc_actuator=np.zeros((n,20,29),np.float32),qfrc_constraint=np.zeros((n,20,29),np.float32),
                    qfrc_bias=np.zeros((n,20,29),np.float32),qfrc_passive=np.zeros((n,20,29),np.float32),
                    contact_lf0_cls=np.ones((n,20,2),np.int32),contact_old_lf0_cls=np.ones((n,20,2),np.int32),
                    contact_res_min=np.zeros((n,20,2),np.float32),contact_res_max_abs=np.zeros((n,20,2),np.float32),
                    contact_boundary_eq=np.zeros((n,20,2),bool),
                    ground_gaps_15=np.full((n,20,15),-.001,np.float32),mapped_self_analytic_8=np.full((n,20,8),.05,np.float32),
                    legacy_guard_shadow_3=np.full((n,20,3),.05,np.float32),
                    ms_pair_analytic_neg_no_contact_8=np.zeros((n,20,8),bool),
                    other_constraint_force_23=np.zeros((n,20,23),np.float32),
                    foot_ground_gaps_4=np.full((n,20,4),-.001,np.float32),
                    foot_contact_detected_4=np.ones((n,20,4),bool),foot_constraint_active_4=np.ones((n,20,4),bool),
                    foot_contact_dist_4=np.full((n,20,4),-.001,np.float32),foot_contact_normal_4=np.full((n,20,4),50.,np.float32),
                    foot_contact_rel_vn_4=np.zeros((n,20,4),np.float32),foot_world_vz_2=np.zeros((n,20,2),np.float32),
                    w_foot_load=fl,w_other_load=np.zeros((n,20),np.float32),w_ground_load=np.full((n,20),200.,np.float32),
                    w_joint_exc_vec=np.zeros((n,20,23),np.float32),w_ground_group_load=np.zeros((n,20,7),np.float32),
                    jlim_gen_force_23=np.zeros((n,20,23),np.float32),tech_bits=np.zeros((n,20),np.int32))
                if include_upper:
                    md.update(upper_ground_gaps_3=np.full((n,20,3),-.001,np.float32),
                        upper_contact_detected_3=np.ones((n,20,3),bool),upper_constraint_active_3=np.ones((n,20,3),bool),
                        upper_contact_dist_3=np.full((n,20,3),-.001,np.float32),upper_contact_normal_3=np.full((n,20,3),40.,np.float32),
                        upper_contact_rel_vn_3=np.zeros((n,20,3),np.float32))
                if drop_key:md.pop(drop_key,None)
                return State(st.data,st.obs,st.reward,st.done,{**st.info,'m1_substeps':sub,'m1_diagnostic':md})
            return SimpleNamespace(step=step_a)
        with mock.patch.object(b.rt,'humanup_m1_rma_apply_flag',side_effect=fake_rma):
            # Legacy no-arg call: common_prefix_response omitted
            out_leg=b.rt.humanup_m1_stage1_hf_matched_diag(
                jax,np,{'D_combined':(make_tiny_task(),f_tpl,s_tpl),'E_foot':(make_tiny_task(),f_tpl,s_tpl)},
                params,nm,nv,lim,gates,target_lanes=(0,7698),n_fallen=6554,n_standing=1638,
                max_controls=2,chunk_len=2,n_chunks=1,seed=7,joints=joints,ground_prim_names=gp_names,
                baseline_arm='D_combined',common_prefix_bodyweight_n=None)
            self.assertNotIn('common_prefix_response',out_leg['lanes'][0]['paired_vs_baseline']['E_foot'])
            self.assertEqual(out_leg['schema'],'IARL_HUMANUP_M1_STAGE1_HF4_MATCHED_DIAG_1')
            self.assertEqual(out_leg['lanes'][0]['arms']['D_combined']['upper_pair_telemetry']['source'],'named_pair_lf0_contact_proof')
            # Valid common_prefix_bodyweight_n without upper contact fields labels source as group_only_pair_contact_unavailable
            out_ok=b.rt.humanup_m1_stage1_hf_matched_diag(
                jax,np,{'D_combined':(make_tiny_task(include_upper=False),f_tpl,s_tpl),'E_foot':(make_tiny_task(include_upper=False),f_tpl,s_tpl)},
                params,nm,nv,lim,gates,target_lanes=(0,7698),n_fallen=6554,n_standing=1638,
                max_controls=2,chunk_len=2,n_chunks=1,seed=7,joints=joints,ground_prim_names=gp_names,
                baseline_arm='D_combined',common_prefix_bodyweight_n=327.)
            cpr0=out_ok['lanes'][0]['paired_vs_baseline']['E_foot']['common_prefix_response']
            self.assertEqual(cpr0['substeps'],40)
            self.assertEqual(cpr0['candidate']['upper_pair_response']['source'],'group_only_pair_contact_unavailable')
            # Malformed rejections
            with self.assertRaisesRegex(ValueError,'M1_S1_HF4_COMMON_PREFIX_ABI'):
                b.rt.humanup_m1_stage1_hf_matched_diag(
                    jax,np,{'D_combined':(make_tiny_task(),f_tpl,s_tpl),'E_foot':(make_tiny_task(),f_tpl,s_tpl)},
                    params,nm,nv,lim,gates,target_lanes=(0,7698),n_fallen=6554,n_standing=1638,
                    max_controls=2,chunk_len=2,n_chunks=1,seed=7,joints=joints,ground_prim_names=gp_names,
                    baseline_arm='D_combined',common_prefix_bodyweight_n=0.)
            for bad_kw,err_pat in (
                    (dict(time_shift=.002),'M1_S1_HF4_PREFIX_TIME_MISMATCH'),
                    (dict(nonfin=True),'M1_S1_HF4_PREFIX_NONFINITE'),
                    (dict(drop_key='w_foot_load'),'M1_S1_HF4_PREFIX_MISSING'),
                    (dict(noncontig=True),'M1_S1_HF4_PREFIX_NONCONTIGUOUS')):
                with self.assertRaisesRegex(ValueError,err_pat):
                    b.rt.humanup_m1_stage1_hf_matched_diag(
                        jax,np,{'D_combined':(make_tiny_task(),f_tpl,s_tpl),'E_foot':(make_tiny_task(**bad_kw),f_tpl,s_tpl)},
                        params,nm,nv,lim,gates,target_lanes=(0,7698),n_fallen=6554,n_standing=1638,
                        max_controls=2,chunk_len=2,n_chunks=1,seed=7,joints=joints,ground_prim_names=gp_names,
                        baseline_arm='D_combined',common_prefix_bodyweight_n=327.)

        # 2) Build synthetic 14-lane HF4 matched outputs & test ALL 4 scorer outcomes + interaction + positive self gap!
        lanes=list(b.rt.HUMANUP_M1_S1_HF3_ALL_LANES)
        horizons=list(b.rt.HUMANUP_M1_S1_HF3_LANE_HORIZONS)
        def make_arm_rec(ep_len,nf_len,subs,rsn_name,min_self=.10,ankle_exc=0.,cap_i=18):
            rsn_map={v:k for k,v in b.rt.HUMANUP_M1_EP1_REASON_NAMES.items()}
            fat=(rsn_name!='survived_horizon')
            return dict(
                ep1_len=ep_len,ep1_nf_len=nf_len,ep1_substeps=subs,valid_substeps=subs,
                lane_horizon=cap_i,effective_cap=cap_i,
                censored_at_hard_or_source_stop=fat,stopped_at_horizon=(not fat),
                stopped_at_baseline_terminal=False,
                final_reason=rsn_map[rsn_name],final_reason_name=rsn_name,
                tech_bits=0,ms_analytic_neg_no_contact_substeps_any=0,
                min_mapped_self_gap_m=min_self,min_mapped_self_analytic_gap_m=min_self,
                ankle_excess_max_rad=ankle_exc)
        def make_pair_rec(arm_b,arm_c,b_rec,c_rec,*,peak_b=9.,peak_c=7.,late_b=.40,late_c=.60,
                          rz_b=.40,rz_c=.48,up_b=-.0031,up_c=-.0020,self_b=.118,self_c=.070,j_c=0.):
            def st(pk,lt,rz,ug,sf,je):
                return dict(foot_peak_normal_bw=pk,foot_endpoint_integral_ns=200.,
                            support_sample_fraction=.7,late_support_samples=100,late_support_fraction=lt,
                            longest_low_support_ms=40. if lt>=.5 else 120.,
                            upper_min_gap_m={u:ug for u in b.tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS},
                            joint_excess_max_rad_23=[je]*23,joint_excess_endpoint_integral_rad_s_23=[0.]*23,
                            other_constraint_peak_abs_23_nm=[0.]*23,limit_constraint_peak_abs_23_nm=[0.]*23,
                            applied_torque_peak_abs_23_nm=[0.]*23,min_mapped_self_gap_m=sf,
                            root_z_final_m=rz,root_speed_final_mps=1.,root_vz_final_mps=0.)
            b_fat=b_rec['censored_at_hard_or_source_stop'];c_fat=c_rec['censored_at_hard_or_source_stop']
            return dict(
                baseline_arm=arm_b,arm=arm_c,
                shared_controls_a_raw_max_abs_diff=0.,shared_controls_req_target_max_abs_diff=0.,
                shared_controls_exec_target_max_abs_diff=0.,
                delta_ep1_nf_len=c_rec['ep1_nf_len']-b_rec['ep1_nf_len'],
                delta_ep1_substeps=c_rec['ep1_substeps']-b_rec['ep1_substeps'],
                fault_migration=dict(
                    baseline_reason=b_rec['final_reason_name'],arm_reason=c_rec['final_reason_name'],
                    migrated=bool(b_fat and c_fat and b_rec['final_reason']!=c_rec['final_reason']),
                    resolved=bool(b_fat and not c_fat),new_fault=bool((not b_fat) and c_fat)),
                common_prefix_response=dict(substeps=min(b_rec['ep1_substeps'],c_rec['ep1_substeps']),
                    duration_ms=float(min(b_rec['ep1_substeps'],c_rec['ep1_substeps'])),bodyweight_n=327.,
                    baseline=st(peak_b,late_b,rz_b,up_b,self_b,0.),
                    candidate=st(peak_c,late_c,rz_c,up_c,self_c,j_c)))

        def build_hf4_pair():
            # Base D_combined matches observed Pz6bTdbm lanes; E passes Foot, F passes Upper, G passes Both; lane 6578 positive self gap 0.118->0.070 (NOT collision!)
            d_spec={
                0:(7,6,122,'hard_pen'),1:(8,7,151,'hard_pen'),1117:(11,10,216,'hard_pen'),7424:(18,18,360,'survived_horizon'),
                2:(8,7,151,'hard_pen'),3194:(10,9,181,'hard_pen'),3426:(9,8,164,'hard_pen'),7293:(18,18,360,'survived_horizon'),
                6578:(18,18,360,'survived_horizon'),18:(10,9,188,'hard_pen'),6489:(25,24,482,'hard_pen'),
                1901:(21,20,413,'hard_pen'),7698:(39,38,780,'source_boundary'),7953:(41,40,820,'source_boundary')}
            cl_lanes=[];fx_lanes=[]
            for lid,hor in zip(lanes,horizons):
                dl,dnf,ds,dr=d_spec[lid]
                d_r=make_arm_rec(dl,dnf,ds,dr,cap_i=hor)
                # E_foot improves 7698 (38->42 NF), preserves others
                e_r=(make_arm_rec(43,42,860,'source_boundary',cap_i=hor) if lid==7698 else copy.deepcopy(d_r))
                # F_upper extends torso & shoulder lanes by +40ms
                if lid in b.rt.HUMANUP_M1_S1_HF4_TORSO_LANES or lid in b.rt.HUMANUP_M1_S1_HF4_SHOULDER_LANES:
                    f_r=make_arm_rec(min(dl+2,hor),min(dnf+2,hor),min(ds+40,hor*20),'hard_pen',cap_i=hor)
                else:
                    f_r=copy.deepcopy(d_r)
                # G_combined has BOTH E's 7698 gain and F's upper gain
                g_r=(copy.deepcopy(e_r) if lid==7698 else copy.deepcopy(f_r))
                arms_cl={'D_combined':d_r,'E_foot':e_r,'F_upper':f_r,'G_combined':g_r}
                pairs_cl={}
                for an in ('E_foot','F_upper','G_combined'):
                    is_foot_arm=(an in ('E_foot','G_combined'))
                    is_up_arm=(an in ('F_upper','G_combined'))
                    pairs_cl[an]=make_pair_rec('D_combined',an,d_r,arms_cl[an],
                        peak_c=(6.5 if is_foot_arm else 9.0),late_c=(.62 if is_foot_arm else .40),
                        rz_c=(.52 if is_foot_arm else .40),up_c=(-.0020 if is_up_arm else -.0031),
                        self_b=(.118 if lid==6578 else .01),self_c=(.070 if lid==6578 else .01))
                cl_lanes.append(dict(lane_id=lid,effective_cap=hor,arms=arms_cl,paired_vs_baseline=pairs_cl))
                # Fixed replay capped strictly at D's ep1_len (dl)
                arms_fx={an:make_arm_rec(dl,dnf,ds,dr,cap_i=dl) for an in ('D_combined','E_foot','F_upper','G_combined')}
                pairs_fx={an:make_pair_rec('D_combined',an,arms_fx['D_combined'],arms_fx[an],
                    peak_c=(6.5 if an in ('E_foot','G_combined') else 9.0),
                    late_c=(.62 if an in ('E_foot','G_combined') else .40),
                    rz_c=(.52 if an in ('E_foot','G_combined') else .40),
                    up_c=(-.0020 if an in ('F_upper','G_combined') else -.0031))
                    for an in ('E_foot','F_upper','G_combined')}
                fx_lanes.append(dict(lane_id=lid,effective_cap=dl,arms=arms_fx,paired_vs_baseline=pairs_fx))
            base_meta=dict(baseline_arm='D_combined',arm_names=['D_combined','E_foot','F_upper','G_combined'],target_lanes=lanes)
            return (dict(**base_meta,execution_mode='closed_loop',lanes=cl_lanes),
                    dict(**base_meta,execution_mode='fixed_action_replay',lanes=fx_lanes))

        cl_ok,fx_ok=build_hf4_pair()
        # Outcome 1: GO_REVIEW_HF4_POPULATION (positive 6578 self gap 0.118->0.070 NOT treated as regression!)
        sc_go=b.humanup_m1_stage1_hf4_matched_score(cl_ok,fx_ok,d_repro_summary=dict(exact_match=True))
        self.assertEqual(sc_go['status'],'GO_REVIEW_HF4_POPULATION')
        self.assertEqual(sc_go['recommended_candidate_for_review'],'G_combined')
        self.assertFalse(sc_go['population_authorized']);self.assertFalse(sc_go['training_authorized'])
        self.assertTrue(sc_go['per_arm']['G_combined']['special_witnesses']['lane6578_positive_self_clearance']['positive_clearance_only_not_collision'])

        # Outcome 2a: Interaction regression (E & F pass separately, G loses 7698 gain!) -> HOLD_MATCHED_REGRESSION_OR_INTERACTION
        cl_i,fx_i=copy.deepcopy(cl_ok),copy.deepcopy(fx_ok)
        cl_i['lanes'][12]['arms']['G_combined']['ep1_nf_len']=38
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_i,fx_i)['status'],'HOLD_MATCHED_REGRESSION_OR_INTERACTION')

        # Outcome 2b: D horizon survivor (7293) lost in G -> HOLD_MATCHED_REGRESSION_OR_INTERACTION
        cl_s,fx_s=copy.deepcopy(cl_ok),copy.deepcopy(fx_ok)
        cl_s['lanes'][7]['arms']['G_combined']=make_arm_rec(10,9,185,'hard_joint',cap_i=18)
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_s,fx_s)['status'],'HOLD_MATCHED_REGRESSION_OR_INTERACTION')

        # Outcome 2c: Lane 7953 drops >2 NF controls vs D -> HOLD_MATCHED_REGRESSION_OR_INTERACTION
        cl_r,fx_r=copy.deepcopy(cl_ok),copy.deepcopy(fx_ok)
        cl_r['lanes'][13]['arms']['G_combined']['ep1_nf_len']=35
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_r,fx_r)['status'],'HOLD_MATCHED_REGRESSION_OR_INTERACTION')

        # Outcome 3: Insufficient gain (neither E nor G reclaims 7698) -> HOLD_MATCHED_INSUFFICIENT_GAIN
        cl_in,fx_in=copy.deepcopy(cl_ok),copy.deepcopy(fx_ok)
        for an in ('E_foot','G_combined'):
            cl_in['lanes'][12]['arms'][an]['ep1_nf_len']=39
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_in,fx_in)['status'],'HOLD_MATCHED_INSUFFICIENT_GAIN')

        # Outcome 4: Technical fail-closed (D reproduction mismatch, frozen=False, missing common_prefix, replay parity drift)
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_ok,fx_ok,d_repro_summary=dict(exact_match=False))['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_ok,fx_ok,frozen_state_verified=False)['status'],'HOLD_TECHNICAL')
        cl_m=copy.deepcopy(cl_ok);cl_m['lanes'][0]['paired_vs_baseline']['G_combined'].pop('common_prefix_response')
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_m,fx_ok)['status'],'HOLD_TECHNICAL')
        fx_d=copy.deepcopy(fx_ok);fx_d['lanes'][0]['paired_vs_baseline']['E_foot']['shared_controls_exec_target_max_abs_diff']=1e-3
        self.assertEqual(b.humanup_m1_stage1_hf4_matched_score(cl_ok,fx_d)['status'],'HOLD_TECHNICAL')

    def test_hf4_launcher_source_binding_and_legacy_hf3_preserved(self):
        sh=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        self.assertIn('.venv_m37_jax0435_mjx327/bin/python',sh)
        self.assertIn('mujoco_playground_2025',sh)
        # Legacy HF3 & HF4 constants MUST remain completely unmutated!
        self.assertEqual(b.HUMANUP_M1_S1_HF3_PARENT,'3f9eaf283b00aca57c377e1132ed14b8fad26f75')
        self.assertEqual(b.HUMANUP_M1_S1_HF4_PARENT,'b2df39c438505cf572901664dd7c52f35cffe823')
        self.assertEqual([a for a,_ in b.rt.HUMANUP_M1_S1_HF3_ARM_PROFILES],['A_hf2','B_foot_only','C_waist_only','D_combined'])
        self.assertEqual([a for a,_ in b.rt.HUMANUP_M1_S1_HF4_ARM_PROFILES],['D_combined','E_foot','F_upper','G_combined'])


class HumanUPM1Stage1HF5Test(unittest.TestCase):
    """Offline unit & static tests for P1 Stage I — HF5: Environment Learning Semantics &
    Direct-Gaussian Admission (Candidate F ONLY).
    ZERO native simulation, ZERO CPU MuJoCo physics, ZERO GPU/MJX, ZERO PPO/optimizer execution.
    """
    @staticmethod
    def _fake_jax():
        from types import SimpleNamespace
        fj=HumanUPM1PPOP3Test._fake_jax()
        fj.lax.cond=lambda pred,tf,ff,operand=None:tf(operand) if bool(pred) else ff(operand)
        fj.nn=SimpleNamespace(elu=lambda x:np.where(x>0.,x,np.expm1(np.minimum(x,0.))).astype(np.float32))
        def conv1d(x,w,strides,padding,dimension_numbers):
            n,L,ci=x.shape;kw,_,co=w.shape;s=strides[0]
            out_l=(L-kw)//s+1
            out=np.zeros((n,out_l,co),np.float32)
            for t in range(out_l):
                out[:,t,:]=np.einsum('nki,kio->no',x[:,t*s:t*s+kw,:],w)
            return out
        fj.lax.conv_general_dilated=conv1d
        fj.block_until_ready=lambda x:x
        return fj

    def _build_hf5_mock_env(self,*,stage1_hf5=True,hf5_self_shadow_only=False,hf5_floor_residual_allowance=False,hf5_source_target=False,hf5_joint_continuation=False,
                            ground_z=.0168,self_sep=.0368,
                            floor_active=True,self_active=True,lf0_invalid=False,
                            floor_zero_res=None,floor_vn=0.,floor_margin=0.,self_lf0_invalid=False,
                            force_exc=False,joint_q_offset=0.,root_vx=0.,chatter_toggle=False,
                            body_step_counter=None,self_sep_fn=None,self_im=0.,self_vn=0.,
                            jlim_f=0.,j_qd=0.,j_q_override_fn=None,joint_all_offset=None):
        """Non-native mock step state machine exercising real humanup_m1_native_environment."""
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        from unittest import mock
        import sys, types
        jax=self._fake_jax()
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        mid=.5*(lim[:,0]+lim[:,1])
        j_abort,_=b.rt.humanup_m1_stage1_joint_envelope(list(b.tr.HUMANUP_JOINTS),lim)
        @dataclass
        class FakeContact:
            geom:object;dim:object;efc_address:object;dist:object;includemargin:object;frame:object;friction:object;pos:object
        @dataclass
        class FakeData:
            qpos:object;qvel:object;ctrl:object;time:object;qacc:object
            qfrc_actuator:object;qfrc_applied:object;xfrc_applied:object
            qfrc_bias:object;qfrc_passive:object;qfrc_constraint:object;qfrc_smooth:object;qacc_smooth:object
            efc_force:object;efc_type:object;efc_J:object;efc_aref:object
            geom_xpos:object;geom_xmat:object;site_xpos:object;site_xmat:object
            xpos:object;xmat:object;cvel:object;subtree_com:object;contact:object
            def replace(self,**kw):return replace(self,**kw)
        @dataclass
        class FakeState:
            data:object;obs:object;reward:object;done:object;metrics:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        class FakeMjxEnv:
            def __init__(self,cfg):self._cfg=cfg

        # Geoms: 0=floor, 1..4=4 foot capsules (radius=0.02, half=0 -> gap = z - 0.02),
        # 5,6=mapped_self pair0 (radius=0.02 each -> analytic gap = sep - 0.04), 7..9=legacy guards
        step_i=[0]
        def make_data(qpos,t,ctrl_in=None,is_reset=False):
            si=step_i[0]
            gpos=np.zeros((10,3),np.float32)
            for gi in range(1,5):gpos[gi]=[0.,0.,(.05 if is_reset else ground_z)]
            cur_sep=(float(self_sep_fn(si)) if (self_sep_fn is not None and not is_reset) else self_sep)
            gpos[5]=[0.,0.,.50];gpos[6]=[(.06 if is_reset else cur_sep),0.,.50]
            gpos[7]=[0.,2.,1.];gpos[8]=[0.,3.,1.];gpos[9]=[0.,4.,1.]
            gmat=np.broadcast_to(np.eye(3,dtype=np.float32),(10,3,3)).reshape(10,9).copy()
            c_geom=np.array([[0,1],[0,2],[0,3],[0,4],[5,6]],np.int32)
            g_gap=(.03 if is_reset else float(ground_z-.02))
            s_gap=(.02 if is_reset else float(cur_sep-.04))
            fl_act_now=(False if is_reset else floor_active)
            sf_act_now=(False if is_reset else self_active)
            c_dist=np.array([g_gap if fl_act_now else .01]*4+[s_gap if sf_act_now else .01],np.float32)
            c_dim=np.full(5,3,np.int32)
            c_adr=np.array([0 if fl_act_now else -1,4 if fl_act_now else -1,8 if fl_act_now else -1,
                            12 if fl_act_now else -1,16 if sf_act_now else -1],np.int32)
            c_im=np.array([float(floor_margin)]*4+[float(self_im)],np.float32)
            ef=np.zeros(21,np.float32);et=np.array([6]*20+[3],np.int32)
            ea=np.zeros(21,np.float32)
            qa=np.zeros(29,np.float32)
            if fl_act_now:
                if floor_zero_res is not None:
                    ef[0:4]=0.;ef[4:16]=25.
                    ea[0]=-float(floor_zero_res)  # J*qacc - aref = 0 - (-floor_zero_res) = floor_zero_res (<0)!
                else:
                    ef[0:16]=25.
            if sf_act_now:ef[16:20]=10.
            if lf0_invalid and not is_reset:ef[0]=-5.  # negative multiplier -> LF0 proof invalid!
            if self_lf0_invalid and not is_reset:ef[16]=-5.  # mapped-self invalid contact!
            ef[20]=(0. if is_reset else float(jlim_f))
            eJ=np.zeros((21,29),np.float32)
            if not is_reset and floor_zero_res is not None and fl_act_now:
                eJ[0:4,2]=1.0  # row_mean_vn = efc_J @ qvel = qv[2] = floor_vn
            if not is_reset and abs(float(jlim_f))>0.:eJ[20,6+0]=1.0
            c_frame=np.zeros((5,9),np.float32);c_frame[:,2]=1.;c_frame[:,3]=1.;c_frame[:,7]=1.
            ct=FakeContact(c_geom,c_dim,c_adr,c_dist,c_im,c_frame,np.ones((5,5),np.float32),np.zeros((5,3),np.float32))
            qp=qpos.copy()
            if not is_reset:
                off_now=(float(j_q_override_fn(si)) if j_q_override_fn is not None else float(joint_q_offset))
                qp[7+0]=lim[0,1]+off_now
                if joint_all_offset is not None:
                    off_all=float(joint_all_offset)
                    qp[7:]=lim[:,1 if off_all>=0. else 0]+off_all
            qv=np.zeros(29,np.float32);qv[0]=(0. if is_reset else float(root_vx))
            if not is_reset and float(floor_vn)!=0.:qv[2]=float(floor_vn)
            if not is_reset:qv[6+0]=float(j_qd)
            if chatter_toggle and not is_reset:
                qv[6]=100.0 if (si%2==0) else -100.0
            cvel=np.zeros((10,6),np.float32);cvel[1,3]=qv[0]
            if not is_reset and float(floor_vn)!=0.:cvel[1,5]=float(floor_vn)
            if not is_reset and float(self_vn)!=0.:cvel[6,5]=float(self_vn)
            qfrc_a=np.zeros(29,np.float32)
            if force_exc and not is_reset:qfrc_a[6]=999.
            qfrc_c=np.zeros(29,np.float32)
            if not is_reset and abs(float(jlim_f))>0.:qfrc_c[6+0]=float(jlim_f)+3.5
            ct_u=(np.zeros(23,np.float32) if ctrl_in is None else np.asarray(ctrl_in,np.float32))
            if chatter_toggle and not is_reset:
                ct_u=ct_u.copy();ct_u[0]=50. if (si%2==0) else -50.
            return FakeData(
                qpos=qp,qvel=qv,ctrl=ct_u,time=np.asarray(t,np.float32),
                qacc=qa,qfrc_actuator=qfrc_a,qfrc_applied=np.zeros(29,np.float32),
                xfrc_applied=np.zeros((10,6),np.float32),qfrc_bias=np.zeros(29,np.float32),qfrc_passive=np.zeros(29,np.float32),
                qfrc_constraint=qfrc_c,qfrc_smooth=np.zeros(29,np.float32),qacc_smooth=np.zeros(29,np.float32),
                efc_force=ef,efc_type=et,efc_J=eJ,efc_aref=ea,
                geom_xpos=gpos,geom_xmat=gmat,site_xpos=np.zeros((4,3),np.float32),
                site_xmat=np.broadcast_to(np.eye(3,dtype=np.float32),(4,3,3)).reshape(4,9).copy(),
                xpos=np.zeros((10,3),np.float32),xmat=gmat.copy(),cvel=cvel,
                subtree_com=np.zeros((10,3),np.float32),contact=ct)
        def _step_mjx(mm,d):
            step_i[0]+=1
            if body_step_counter is not None:body_step_counter[0]+=1
            return make_data(d.qpos,float(d.time)+.001,ctrl_in=d.ctrl,is_reset=False)
        fake_mjx=SimpleNamespace(put_model=lambda m:m,step=_step_mjx,forward=lambda mm,d:d)
        fake_mjx_env=SimpleNamespace(MjxEnv=FakeMjxEnv,State=FakeState,
                                     init=lambda mm,qpos,qvel,ctrl:make_data(qpos,0.,ctrl_in=ctrl,is_reset=True))
        fake_cfg=SimpleNamespace(ConfigDict=lambda d:d)
        gsz=np.full((10,3),[.02,0.,0.],np.float32);gsz[0]=[0.,0.,0.]
        fake_model=SimpleNamespace(
            opt=SimpleNamespace(timestep=b.tr.HUMANUP_M1_PHYSICS_DT,cone=0),
            nbody=10,ngeom=10,body_rootid=np.zeros(10,np.int32),geom_bodyid=np.arange(10,dtype=np.int32),
            geom_size=gsz,geom_pos=np.zeros((10,3),np.float32))
        q0=np.concatenate([np.array([0.,0.,.5,1.,0.,0.,0.],np.float32),mid.copy()])
        bank=dict(qpos=q0[None,:],qvel=np.zeros((1,29),np.float32),ctrl=np.zeros((1,23),np.float32))
        prims=[dict(name=fn) for fn in b.tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS]
        receipt=dict(
            physics_clock=dict(sim_dt=b.tr.HUMANUP_M1_PHYSICS_DT,decimation=20,control_dt=b.tr.HUMANUP_M1_CONTROL_DT),
            limits=lim,source_reward_limits=lim,caps=np.full(23,50.,np.float32),
            kp=np.full(23,10.,np.float32),kd=np.full(23,1.,np.float32),
            floor_id=0,ground_ids=[1,2,3,4],primitives=prims,
            guard_ids=[[7,8],[7,9],[8,9]],legacy_guard_ordered_ids=[[7,8],[7,9],[8,9]],
            mapped_self_ids=[[5,6]]+[[7,8]]*7,
            foot_bodies=[1,2],foot_sites=[0,1],head_sites=[2,3],pelvis_body=1,bodyweight_n=327.)
        def fake_contact(jp,efc_f,geom,dim,addr,dist,margin,frame,fric,gb,nbody):
            nrm=np.where(addr>=0,100.,0.).astype(np.float32)
            val=(addr>=0)
            return dict(body_net=np.zeros((nbody,3),np.float32),unknown_active=np.zeros(5,bool),valid=val,normal=nrm)
        fake_mp=types.ModuleType('mujoco_playground');fake_mp_src=types.ModuleType('mujoco_playground._src')
        fake_mp_src.mjx_env=fake_mjx_env;fake_mp._src=fake_mp_src
        fake_mlc=types.ModuleType('ml_collections');fake_mlc.config_dict=fake_cfg
        mods={'mujoco_playground':fake_mp,'mujoco_playground._src':fake_mp_src,
              'mujoco_playground._src.mjx_env':fake_mjx_env,'ml_collections':fake_mlc}
        with mock.patch.dict(sys.modules,mods):
            env,_=b.rt.humanup_m1_native_environment(
                jax,np,fake_mjx,fake_model,bank,receipt,fake_contact,b.HUMANUP_M1_R2_GATES,
                diagnostic=False,r5=True,stage1_env_mapping=True,joint_abort_vec=j_abort,
                stage1_hf_map=True,stage1_hf5=stage1_hf5,hf5_self_shadow_only=hf5_self_shadow_only,
                hf5_floor_residual_allowance=hf5_floor_residual_allowance,hf5_source_target=hf5_source_target,
                hf5_joint_continuation=hf5_joint_continuation)
        return env

    def test_hf5_u9_floor_residual_witness_scoped_allowance(self):
        from unittest import mock
        # Synthetic FP32 row-operand fixtures reproducing ALL 3 observed summary witnesses:
        #   - U9 PcqciTM0 lane 3839 (floor:torso, sep +0.13691282, res -2.104044e-5)
        #   - U9 PcqciTM0 lane 5531 (floor:left_shoulder_yaw, sep +0.06765155, res -1.907349e-6)
        #   - U11 YuoSD5sn lane 4830 (floor:left_shoulder_roll, app -0.02198088, res -6.866455e-5, dist -5.869921e-4)
        # NOTE: Real native J_i/qacc/aref_i were not saved in PcqciTM0/YuoSD5sn, so these are synthetic
        #       offline row-operand fixtures verifying the generalized scaled allowance formula (NOT native replay).
        def _mk_proof(**ov):
            d=dict(invalid=np.array([True],bool),active=np.array([True],bool),
                   row_ok=np.array([True],bool),overlap=np.array([False],bool),
                   loaded=np.array([False],bool),total_normal=np.array([0.],np.float32),
                   row_mean_vn=np.array([0.1369127780199051],np.float32),
                   res_min=np.array([-2.104043960571289e-5],np.float32))
            d.update(ov);return d
        def _eval(proof=None,*,fl=True,dist=-1.9468367099761963e-5,margin=0.,rel_vn=0.13691282272338867,
                  valid=True,unk=False,dist_dt=np.float32,
                  dim=3,addr=0,efc_f=None,efc_t=None,efc_J=None,efc_aref=None,qacc=None,
                  row_res=None,row_scale_pair=None,op_dt=np.float32):
            pr=_mk_proof() if proof is None else proof
            ef=np.zeros(8,op_dt) if efc_f is None else np.asarray(efc_f,op_dt)
            et=np.full(8,6,np.int32) if efc_t is None else np.asarray(efc_t,np.int32)
            eJ=np.zeros((8,29),op_dt) if efc_J is None else np.asarray(efc_J,op_dt)
            ea=np.zeros(8,op_dt) if efc_aref is None else np.asarray(efc_aref,op_dt)
            qa=np.zeros(29,op_dt) if qacc is None else np.asarray(qacc,op_dt)
            if efc_J is None and efc_aref is None and qacc is None:
                rvals=([float(pr['res_min'][0]),0.,0.,0.] if row_res is None else list(row_res))
                if row_scale_pair is not None:
                    # Cancellation fixture: J[0,0]*qacc[0] = +M, aref[0] = M - r0 => r_0 = r0, s_0 ~ 2*|M|
                    M=op_dt(row_scale_pair)
                    eJ[0,0]=op_dt(1.0);qa[0]=M
                    for ri,rv in enumerate(rvals):
                        if ri==0:
                            ea[0]=op_dt(float(M)-float(rv))
                        else:
                            ea[ri]=op_dt(-float(rv))
                else:
                    for ri,rv in enumerate(rvals):
                        ea[ri]=op_dt(-float(rv))
            return b.rt.humanup_m1_hf5_floor_residual_allowance(
                np,pr,np.array([fl],bool),np.array([dist],dist_dt),np.array([margin],np.float32),
                np.array([rel_vn],np.float32),np.array([valid],bool),np.array([unk],bool),
                dim=np.array([dim],np.int32),address=np.array([addr],np.int32),
                efc_force=ef,efc_type=et,efc_J=eJ,efc_aref=ea,qacc=qa,cone=0)
        def _chk(*a,**kw):
            return bool(_eval(*a,**kw)['allowed'][0])

        # (1) All 3 observed witnesses: U9 lane 3839 (sep), U9 lane 5531 (sep), U11 lane 4830 (app) -> ALL ALLOWED!
        o_u9a=_eval()
        self.assertTrue(bool(o_u9a['allowed'][0]));self.assertTrue(bool(o_u9a['allow_sep'][0]));self.assertFalse(bool(o_u9a['allow_app'][0]))
        self.assertAlmostEqual(float(o_u9a['tau_max'][0]),1e-4,places=8)
        o_u9b=_eval(_mk_proof(row_mean_vn=np.array([0.06765156984329224],np.float32),
                              res_min=np.array([-1.9073486328125e-6],np.float32)),
                    dist=-0.0005832724273204803,rel_vn=0.06765155494213104)
        self.assertTrue(bool(o_u9b['allowed'][0]));self.assertTrue(bool(o_u9b['allow_sep'][0]));self.assertFalse(bool(o_u9b['allow_app'][0]))
        o_u11=_eval(_mk_proof(row_mean_vn=np.array([-0.021980948746204376],np.float32),
                              res_min=np.array([-6.866455078125e-5],np.float32)),
                    dist=-0.0005869921296834946,rel_vn=-0.021980881690979004)
        self.assertTrue(bool(o_u11['allowed'][0]));self.assertFalse(bool(o_u11['allow_sep'][0]));self.assertTrue(bool(o_u11['allow_app'][0]))
        self.assertAlmostEqual(float(o_u11['neg_max'][0]),6.866455078125e-5,places=9)
        self.assertAlmostEqual(float(o_u11['tau_max'][0]),1e-4,places=8)
        self.assertAlmostEqual(float(o_u11['ratio_max'][0]),6.866455078125e-5/1e-4,places=5)

        # (2) Per-row operand scaling & hard cap semantics (NO blanket 5e-4 waiver!)
        # Small scale (s_i ~ 1e-4 -> tau_i = 1e-4 floor): -9.9e-5 ALLOWED, -1.01e-4 REJECTED!
        self.assertTrue(_chk(_mk_proof(res_min=np.array([-9.9e-5],np.float32))))
        self.assertFalse(_chk(_mk_proof(res_min=np.array([-1.01e-4],np.float32))))
        # Medium cancellation scale (M=50 => s_i ~ 100 => tau_i = 4e-6*100 = 4e-4): -2.5e-4 ALLOWED, -4.5e-4 REJECTED!
        o_mid=_eval(_mk_proof(res_min=np.array([-2.5e-4],np.float32)),row_scale_pair=50.0)
        self.assertTrue(bool(o_mid['allowed'][0]))
        self.assertGreater(float(o_mid['tau_max'][0]),3.9e-4)
        self.assertLess(float(o_mid['tau_max'][0]),4.1e-4)
        self.assertLess(float(o_mid['ratio_max'][0]),0.7)
        self.assertFalse(_chk(_mk_proof(res_min=np.array([-4.5e-4],np.float32)),row_scale_pair=50.0))
        # Large scale (M=5e5 => s_i ~ 1e6 => capped at tau_i = 5e-4): -4.9e-4 ALLOWED, -5.01e-4 REJECTED!
        # Use exact float32 operands so J*qacc - aref hits exact target residuals without precision collapse
        eJ_big=np.zeros((8,29),np.float32);eJ_big[0,0]=1.0;eJ_big[0,1]=1.0
        qa_big=np.zeros(29,np.float32);qa_big[0]=500.0;qa_big[1]=-500.0 # s_0 = 1000 => 4e-6*1000=4e-3 -> capped at 5e-4!
        ea_ok=np.zeros(8,np.float32);ea_ok[0]=np.float32(4.99e-4)
        o_cap=_eval(_mk_proof(res_min=np.array([-4.99e-4],np.float32)),efc_J=eJ_big,qacc=qa_big,efc_aref=ea_ok)
        self.assertTrue(bool(o_cap['allowed'][0]));self.assertAlmostEqual(float(o_cap['tau_max'][0]),5e-4,places=8)
        ea_over=np.zeros(8,np.float32);ea_over[0]=np.nextafter(np.float32(5e-4),np.float32(1.))
        self.assertFalse(_chk(_mk_proof(res_min=np.array([-float(ea_over[0])],np.float32)),efc_J=eJ_big,qacc=qa_big,efc_aref=ea_over))
        # Mixed pyramidal 4 rows: 3 rows clean/within tau, 1 row violates -tau_i -> REJECTED!
        self.assertFalse(_chk(_mk_proof(res_min=np.array([-1.5e-4],np.float32)),row_res=[-2e-5,0.01,-1.5e-4,0.02]))
        # Zero-vn consistent with LF0-R8 (>=0 -> sep): allowed!
        o_zvn=_eval(_mk_proof(row_mean_vn=np.array([0.],np.float32)),rel_vn=0.0)
        self.assertTrue(bool(o_zvn['allowed'][0]));self.assertTrue(bool(o_zvn['allow_sep'][0]));self.assertFalse(bool(o_zvn['allow_app'][0]))

        # (3) Exhaustive negative cases (each MUST return False!)
        # Sign mismatch between rel_vn and row_mean_vn
        self.assertFalse(_chk(_mk_proof(row_mean_vn=np.array([+0.02],np.float32)),rel_vn=-0.02))
        self.assertFalse(_chk(_mk_proof(row_mean_vn=np.array([-0.02],np.float32)),rel_vn=+0.02))
        self.assertFalse(_chk(_mk_proof(row_mean_vn=np.array([-1e-4],np.float32)),rel_vn=0.0))
        self.assertFalse(_chk(_mk_proof(row_mean_vn=np.array([0.0],np.float32)),rel_vn=-1e-4))
        # Non-negative residuals, depth, margin, load, single row multiplier, wrong efc_type, flags, non-floor, NaN, float64
        self.assertFalse(_chk(_mk_proof(res_min=np.array([0.],np.float32))))
        self.assertFalse(_chk(_mk_proof(res_min=np.array([1e-6],np.float32))))
        self.assertFalse(_chk(dist=-1.01e-3))
        self.assertFalse(_chk(dist=0.))
        self.assertFalse(_chk(dist=1e-4))
        self.assertFalse(_chk(margin=1e-4))
        self.assertFalse(_chk(_mk_proof(loaded=np.array([True],bool))))
        self.assertFalse(_chk(_mk_proof(total_normal=np.array([1e-4],np.float32))))
        ef_one=np.zeros(8,np.float32);ef_one[2]=1e-5
        self.assertFalse(_chk(efc_f=ef_one))
        ef_neg=np.zeros(8,np.float32);ef_neg[1]=-1e-5
        self.assertFalse(_chk(efc_f=ef_neg))
        et_bad=np.full(8,6,np.int32);et_bad[1]=3
        self.assertFalse(_chk(efc_t=et_bad))
        self.assertFalse(_chk(_mk_proof(overlap=np.array([True],bool))))
        self.assertFalse(_chk(_mk_proof(row_ok=np.array([False],bool))))
        self.assertFalse(_chk(_mk_proof(active=np.array([False],bool))))
        self.assertFalse(_chk(_mk_proof(invalid=np.array([False],bool))))
        self.assertFalse(_chk(valid=False))
        self.assertFalse(_chk(unk=True))
        self.assertFalse(_chk(fl=False))  # self / other contacts NEVER allowed!
        for bad_f in (np.nan,np.inf,-np.inf):
            self.assertFalse(_chk(dist=bad_f))
            self.assertFalse(_chk(rel_vn=bad_f))
            self.assertFalse(_chk(_mk_proof(row_mean_vn=np.array([bad_f],np.float32))))
            self.assertFalse(_chk(_mk_proof(res_min=np.array([bad_f],np.float32))))
            eJ_nf=np.zeros((8,29),np.float32);eJ_nf[0,0]=bad_f
            self.assertFalse(_chk(efc_J=eJ_nf))
            qa_nf=np.zeros(29,np.float32);qa_nf[0]=bad_f
            self.assertFalse(_chk(qacc=qa_nf))
            ea_nf=np.zeros(8,np.float32);ea_nf[0]=bad_f
            self.assertFalse(_chk(efc_aref=ea_nf))
        self.assertFalse(_chk(dist_dt=np.float64))
        self.assertFalse(_chk(_mk_proof(res_min=np.array([-2.1e-5],np.float64))))
        self.assertFalse(_chk(op_dt=np.float64))
        # Fail-closed out of scope (hf5_self_shadow_only=False)
        with self.assertRaisesRegex(RuntimeError,'M1_STAGE1_HF5_FLOOR_RES_ALLOWANCE_SCOPE'):
            self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=False,hf5_floor_residual_allowance=True)

        # (4) End-to-end env test on BOTH U9 separating (-2.104e-5) AND U11 approaching (-6.866e-5)!
        # Strict default (allowance=False) MUST fail closed at substep 1 & latch offending row operands;
        # allowance=True MUST continue all 20 substeps, call reward ONCE, accumulate exact 20 contact-substeps
        # (NO endpoint double-count -> 20, NOT 21!), populate accepted witness slot, and keep reset/step PyTree parity!
        def _assert_tree_eq(d0,d1,pfx='info'):
            self.assertEqual(isinstance(d0,dict),isinstance(d1,dict),pfx)
            if isinstance(d0,dict):
                self.assertEqual(set(d0.keys()),set(d1.keys()),pfx)
                for k in sorted(d0):_assert_tree_eq(d0[k],d1[k],f'{pfx}.{k}')
            else:
                a0,a1=np.asarray(d0),np.asarray(d1)
                self.assertEqual((a0.shape,a0.dtype),(a1.shape,a1.dtype),pfx)
        for label,gz,res_v,vn_v,exp_sep,exp_app,slot_i in (
            ('U9_sep',0.02-1.9468367e-5,-2.10404396e-5,0.13691282,20,0,0),
            ('U11_app',0.02-5.8699213e-4,-6.86645508e-5,-0.02198088,0,20,1),
        ):
            env_strict=self._build_hf5_mock_env(
                stage1_hf5=True,hf5_self_shadow_only=True,hf5_floor_residual_allowance=False,
                ground_z=gz,self_sep=.06,floor_zero_res=res_v,floor_vn=vn_v)
            st0_s=env_strict.reset(np.array([0,1],np.uint32))
            self.assertNotIn('m1_floor_res_tol_n',st0_s.info)
            self.assertNotIn('m1_floor_res_tol_wit',st0_s.info)
            st1_s=env_strict.step(st0_s,np.zeros(23,np.float32))
            _assert_tree_eq(st0_s.info,st1_s.info,f'{label}_strict')
            self.assertEqual(int(st1_s.info['m1_substeps']),1,label)
            self.assertTrue(bool(st1_s.info['m1_tech_fault']),label)
            self.assertTrue(bool(st1_s.info['m1_floor_invalid_any']),label)
            self.assertEqual(int(st1_s.info['m1_tech_cause_bits'])&(1<<6),(1<<6),label)
            # Offending Cat A row operands latched cleanly!
            tw_s=st1_s.info['m1_hf5_tech']
            self.assertEqual(int(tw_s['c_row_idx']),0,label)
            self.assertAlmostEqual(float(tw_s['c_row_r']),res_v,places=7,msg=label)
            self.assertAlmostEqual(float(tw_s['c_row_tau']),1e-4,places=7,msg=label)
            self.assertAlmostEqual(float(tw_s['c_row_J'][2]),1.0,places=5,msg=label)
            sub_cnt=[0];rew_calls=[0];orig_rew=b.tr.humanup_m1_reward
            env_allow=self._build_hf5_mock_env(
                stage1_hf5=True,hf5_self_shadow_only=True,hf5_floor_residual_allowance=True,
                ground_z=gz,self_sep=.06,floor_zero_res=res_v,floor_vn=vn_v,body_step_counter=sub_cnt)
            st0_a=env_allow.reset(np.array([0,1],np.uint32))
            self.assertEqual(int(st0_a.info['m1_floor_res_tol_n']),0,label)
            self.assertEqual(float(st0_a.info['m1_floor_res_tol_neg_max']),0.0,label)
            with mock.patch.object(b.tr,'humanup_m1_reward',side_effect=lambda *a,**kw:(rew_calls.__setitem__(0,rew_calls[0]+1) or orig_rew(*a,**kw))):
                st1_a=env_allow.step(st0_a,np.zeros(23,np.float32))
            _assert_tree_eq(st0_a.info,st1_a.info,f'{label}_allow')
            self.assertEqual(sub_cnt[0],20,label)
            self.assertEqual(int(st1_a.info['m1_substeps']),20,label)
            self.assertEqual(rew_calls[0],1,label)
            self.assertFalse(bool(st1_a.info['m1_tech_fault']),label)
            self.assertFalse(bool(st1_a.info['m1_floor_invalid_any']),label)
            self.assertEqual(int(st1_a.info['m1_floor_res_tol_n']),20,label)  # exact 20 actual substeps, NOT 21!
            self.assertEqual(int(st1_a.info['m1_floor_res_tol_sep_n']),exp_sep,label)
            self.assertEqual(int(st1_a.info['m1_floor_res_tol_app_n']),exp_app,label)
            self.assertAlmostEqual(float(st1_a.info['m1_floor_res_tol_neg_max']),abs(res_v),places=7,msg=label)
            self.assertAlmostEqual(float(st1_a.info['m1_floor_res_tol_tau_max']),1e-4,places=7,msg=label)
            self.assertAlmostEqual(float(st1_a.info['m1_floor_res_tol_ratio_max']),abs(res_v)/1e-4,places=5,msg=label)
            fw=st1_a.info['m1_floor_res_tol_wit']
            self.assertTrue(bool(fw['valid'][slot_i]),label)
            self.assertFalse(bool(fw['valid'][1-slot_i]),label)
            self.assertEqual(int(fw['substep'][slot_i]),1,label)
            self.assertAlmostEqual(float(fw['row_r'][slot_i]),res_v,places=7,msg=label)
            self.assertAlmostEqual(float(fw['row_tau'][slot_i]),1e-4,places=7,msg=label)
            self.assertAlmostEqual(float(fw['row_J'][slot_i,2]),1.0,places=5,msg=label)
        # Witness selection test: contact 0 allowed U11 floor residual + contact 4 invalid mapped_self -> bad_c MUST latch contact 4!
        u11_gz=0.02-5.8699213e-4;u11_res=-6.86645508e-5;u11_vn=-0.02198088
        env_both=self._build_hf5_mock_env(
            stage1_hf5=True,hf5_self_shadow_only=True,hf5_floor_residual_allowance=True,
            ground_z=u11_gz,self_sep=.038,floor_zero_res=u11_res,floor_vn=u11_vn,self_lf0_invalid=True)
        st1_b=env_both.step(env_both.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(st1_b.info['m1_tech_fault']))
        self.assertEqual(int(st1_b.info['m1_substeps']),1)
        self.assertEqual(int(st1_b.info['m1_hf5_tech']['c_idx']),4)  # selected mapped_self contact 4, NOT allowed floor 0!
        self.assertEqual(int(st1_b.info['m1_hf5_tech']['c_cat']),2)
        self.assertAlmostEqual(float(st1_b.info['m1_hf5_tech']['c_row_force']),-5.0,places=5)
        self.assertEqual(int(st1_b.info['m1_floor_res_tol_n']),1)  # only 1 executed substep!
        self.assertEqual(int(st1_b.info['m1_floor_res_tol_app_n']),1)

    def test_hf5_joint_continuation_all23_full20_endpoint_reward(self):
        # Mock only: both sides of every physical joint bound, within the new
        # emergency envelope but beyond ALL historic gross thresholds.
        from unittest import mock
        kw=dict(hf5_self_shadow_only=True,hf5_floor_residual_allowance=True,
                hf5_source_target=True,hf5_joint_continuation=True)
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        mid=.5*(lim[:,0]+lim[:,1]);half=.475*(lim[:,1]-lim[:,0])
        for offset in (.030,-.030):
            count=[0];env=self._build_hf5_mock_env(**kw,joint_all_offset=offset,body_step_counter=count)
            with mock.patch.object(b.tr,'humanup_m1_reward',wraps=b.tr.humanup_m1_reward) as reward:
                st=env.step(env.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
            self.assertEqual(count[0],20);self.assertEqual(int(st.info['m1_substeps']),20)
            self.assertEqual(reward.call_count,1)
            self.assertTrue(np.all(st.info['m1_hf5_jnt']['c_hard_hit']))
            self.assertFalse(bool(st.info['m1_hard_joint_fault']))
            self.assertFalse(bool(st.info['m1_tech_fault']))
            self.assertFalse(bool(st.info['m1_emergency_penalty_applied']))
            self.assertTrue(bool(st.info['m1_ordinary_reward_delivered']))
            self.assertEqual(float(st.done),0.)
            expected=float(np.maximum(np.abs(st.data.qpos[7:]-mid)-half,0.).sum())
            self.assertAlmostEqual(float(st.info['m1_raw_reward']['dof_pos_limits']),expected,places=5)
            self.assertAlmostEqual(float(st.info['m1_weighted_reward']['dof_pos_limits']),-.1*expected,places=5)
        # Transient excursion resolves before boundary: old witness remains, but reward
        # uses the actual final state, NOT the transient peak.
        env=self._build_hf5_mock_env(**kw,j_q_override_fn=lambda si:.03 if si<=5 else -.3)
        st=env.step(env.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(st.info['m1_hf5_jnt']['c_hard_hit'][0]))
        self.assertTrue(bool(st.info['m1_hf5_jnt']['ep_returned_env'][0]))
        self.assertEqual(int(st.info['m1_substeps']),20)
        self.assertAlmostEqual(float(st.info['m1_raw_reward']['dof_pos_limits']),0.,places=5)

    def test_hf5_joint_continuation_extreme_and_other_emergencies_unchanged(self):
        kw=dict(hf5_self_shadow_only=True,hf5_floor_residual_allowance=True,
                hf5_source_target=True,hf5_joint_continuation=True)
        for cause,flag in ((dict(joint_q_offset=.11),'m1_hard_joint_fault'),
                           (dict(ground_z=.0115),'m1_gross_ground_fault'),
                           (dict(root_vx=12.),'m1_hard_severe_root_fault')):
            env=self._build_hf5_mock_env(**kw,**cause)
            st=env.step(env.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
            self.assertTrue(bool(st.info[flag]));self.assertTrue(bool(st.info['m1_gross_fault']))
            self.assertEqual(int(st.info['m1_substeps']),1)
            self.assertFalse(bool(st.info['m1_ordinary_reward_delivered']))
            self.assertAlmostEqual(float(st.reward),-10.)
        env=self._build_hf5_mock_env(**kw,force_exc=True)
        st=env.step(env.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(st.info['m1_tech_fault']));self.assertEqual(float(st.reward),0.)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_JOINT_CONTINUATION_SCOPE'):
            self._build_hf5_mock_env(hf5_joint_continuation=True)

    def test_hf5_joint_eval_review_population_and_real_endpoint_reward(self):
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits().astype(np.float32)
        names=list(b.tr.HUMANUP_JOINTS);eps,_=b.rt.humanup_m1_stage1_joint_envelope(names,lim)
        q=np.broadcast_to(np.r_[np.zeros(7,np.float32),lim[:,1]+.03],(32,34,30)).copy()
        mid=.5*(lim[:,0]+lim[:,1]);half=.475*(lim[:,1]-lim[:,0])
        raw=np.maximum(np.abs(q[...,7:]-mid)-half,0.).sum(-1)
        active=np.ones((32,34),bool);peak=np.full((32,34,23),.03,np.float32)
        z=dict(active=active,valid=active.copy(),qpos=q,joint_old_gate_hit=peak>eps,
               joint_peak_exc=peak,substeps=np.full((32,34),20,np.int8),joint_ord_delivered=active.copy(),
               joint_emergency_penalty=np.zeros_like(active),joint_raw_penalty=raw,
               joint_weighted_penalty=-.1*raw,joint_reg_scale=np.ones((32,34),np.float32))
        eps_rows=[dict(lane=i,stratum='fallen' if i<17 else 'standing',deterministic=i in (0,17),
                       gross_joint_abort=False,survival_controls=32) for i in range(34)]
        report={a:dict(episodes=eps_rows) for a in ('privileged','history')}
        traces={a:z for a in report};model=dict(joints=names,limits=lim,source_reward_limits=lim)
        good=b.humanup_m1_hf5_joint_eval_review(report,traces,model,eps)
        self.assertTrue(good['ok']);self.assertEqual(good['all_actors_old_gate_full20_reward_controls'],32*34*2)
        bad=dict(z,joint_weighted_penalty=np.zeros_like(raw))
        self.assertFalse(b.humanup_m1_hf5_joint_eval_review(report,{'privileged':bad,'history':z},model,eps)['reward_parity_ok'])
        for e in eps_rows:
            if not e['deterministic']:e.update(gross_joint_abort=True,survival_controls=2)
        self.assertTrue(b.humanup_m1_hf5_joint_eval_review(report,traces,model,eps)['population_collapse'])

    def test_hf5_source_target_mapping_native_adapter_mock(self):
        # Existing fake MJX state machine: this is a host mock, NOT native physics.
        a=np.zeros(23,np.float32);a[5]=2.
        results=[]
        for flag in (False,True):
            env=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
                hf5_floor_residual_allowance=True,hf5_source_target=flag)
            st=env.step(env.reset(np.array([0,1],np.uint32)),a)
            self.assertEqual(int(st.info['m1_substeps']),20)
            self.assertFalse(bool(st.info['m1_tech_fault']))
            self.assertFalse(bool(st.info['m1_gross_fault']))
            self.assertTrue(bool(st.info['m1_ordinary_reward_delivered']))
            self.assertAlmostEqual(float(st.info['m1_source_target'][5]),1.,places=6)
            self.assertAlmostEqual(float(st.info['m1_target'][5]),1. if flag else .2618,places=5)
            self.assertAlmostEqual(float(st.info['m1_target_clamp'][5]),0. if flag else .7382,places=5)
            self.assertTrue(np.all(np.abs(st.info['m1_last_torque'])<=50.))
            results.append(float(st.info['m1_last_torque'][5]))
        self.assertGreater(results[1],results[0])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_SOURCE_TARGET_SCOPE'):
            self._build_hf5_mock_env(hf5_source_target=True)

    def test_hf5_env_active_3p2mm_continues_full20_one_reward_and_source_boundary(self):
        from unittest import mock
        # (1) Finite active floor at -3.2mm (z=0.0168 -> gap=-0.0032) AND mapped self at -3.2mm (sep=0.0368 -> gap=-0.0032)
        #     AND chatter toggle -> HF5 MUST continue all 20 substeps, record shadows True, call reward ONCE from substep-20 endpoint!
        sub_cnt=[0]
        env=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.0168,self_sep=.0368,
            floor_active=True,self_active=True,chatter_toggle=True,body_step_counter=sub_cnt)
        st0=env.reset(np.array([0,1],np.uint32))
        rew_calls=[0]
        orig_rew=b.tr.humanup_m1_reward
        def wrap_rew(*a,**kw):
            rew_calls[0]+=1
            return orig_rew(*a,**kw)
        with mock.patch.object(b.tr,'humanup_m1_reward',side_effect=wrap_rew):
            st1=env.step(st0,np.zeros(23,np.float32))
        # Strict JAX lax.cond PyTree parity check: reset() and step() MUST have identical info keys, shapes, and dtypes!
        self.assertEqual(set(st0.info.keys()),set(st1.info.keys()))
        for k in sorted(st0.info.keys()):
            v0,v1=st0.info[k],st1.info[k]
            if isinstance(v0,dict):
                self.assertIsInstance(v1,dict,f'info[{k}] type mismatch')
                self.assertEqual(set(v0.keys()),set(v1.keys()),f'info[{k}] dict keys mismatch')
                for sk in v0:
                    a0,a1=np.asarray(v0[sk]),np.asarray(v1[sk])
                    self.assertEqual((a0.shape,a0.dtype),(a1.shape,a1.dtype),f'info[{k}][{sk}] shape/dtype mismatch')
            else:
                a0,a1=np.asarray(v0),np.asarray(v1)
                self.assertEqual((a0.shape,a0.dtype),(a1.shape,a1.dtype),f'info[{k}] shape/dtype mismatch')
        self.assertEqual(sub_cnt[0],20)
        self.assertEqual(int(st1.info['m1_substeps']),20)
        self.assertEqual(rew_calls[0],1)  # reward evaluated ONCE at control boundary, NOT 20 times!
        self.assertEqual(float(st1.done),0.0)
        self.assertFalse(bool(st1.info['m1_tech_fault']))
        self.assertFalse(bool(st1.info['m1_gross_fault']))
        self.assertFalse(bool(st1.info['m1_physical_fault']))
        self.assertFalse(bool(st1.info['m1_source_fault']))
        self.assertTrue(bool(st1.info['m1_ordinary_reward_called']))
        self.assertTrue(bool(st1.info['m1_ordinary_reward_delivered']))
        self.assertFalse(bool(st1.info['m1_emergency_penalty_applied']))
        # Old shadows MUST remain True!
        self.assertTrue(bool(st1.info['m1_shadow_pen_3mm']))
        self.assertTrue(bool(st1.info['m1_shadow_self_3mm']))
        self.assertTrue(bool(st1.info['m1_shadow_chatter']))
        # Source task boundary at substep 20 (root_speed=3.0 > 2.5, < 10.0 severe) -> Category C source fatal!
        env_src=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.0168,self_sep=.0368,root_vx=3.0)
        s_src=env_src.step(env_src.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertEqual(int(s_src.info['m1_substeps']),20)
        self.assertTrue(bool(s_src.info['m1_source_fault']))
        self.assertFalse(bool(s_src.info['m1_physical_fault']))
        self.assertFalse(bool(s_src.info['m1_gross_fault']))
        self.assertTrue(bool(s_src.info['m1_ordinary_reward_called']))
        self.assertFalse(bool(s_src.info['m1_emergency_penalty_applied']))
        self.assertEqual(float(s_src.done),1.0)
        self.assertAlmostEqual(float(s_src.info['m1_weighted_reward']['termination']),-10.0,places=5)

    def test_hf5_env_gross_8mm_6mm_unmapped_invalid_and_legacy_strict_unchanged(self):
        from unittest import mock
        # (2a) Ground > 8mm (-8.5mm -> z=0.0115) -> Category B gross emergency at substep 1, reward=-10.0,
        #      ordinary_reward NOT evaluated (0 calls via jax.lax.cond) and NOT delivered!
        env_gg=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.0115,self_sep=.06)
        rew_calls_gg=[0];orig_rew=b.tr.humanup_m1_reward
        with mock.patch.object(b.tr,'humanup_m1_reward',side_effect=lambda *a,**kw:(rew_calls_gg.__setitem__(0,rew_calls_gg[0]+1) or orig_rew(*a,**kw))):
            s_gg=env_gg.step(env_gg.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertEqual(rew_calls_gg[0],0)
        self.assertEqual(int(s_gg.info['m1_substeps']),1)
        self.assertTrue(bool(s_gg.info['m1_gross_fault']))
        self.assertTrue(bool(s_gg.info['m1_gross_ground_fault']))
        self.assertFalse(bool(s_gg.info['m1_tech_fault']))
        self.assertFalse(bool(s_gg.info['m1_ordinary_reward_called']))
        self.assertFalse(bool(s_gg.info['m1_ordinary_reward_delivered']))
        self.assertTrue(bool(s_gg.info['m1_emergency_penalty_applied']))
        self.assertAlmostEqual(float(s_gg.reward),-10.0,places=6)
        self.assertEqual(float(s_gg.done),1.0)
        self.assertFalse(bool(s_gg.info['m1_timeout']))
        self.assertTrue(all(float(v)==0. for v in s_gg.info['m1_weighted_reward'].values()))

        # (2b) Mapped self > 6mm (-6.5mm -> sep=0.0335) -> Category B gross_self emergency!
        env_gs=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.019,self_sep=.0335)
        s_gs=env_gs.step(env_gs.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertEqual(int(s_gs.info['m1_substeps']),1)
        self.assertTrue(bool(s_gs.info['m1_gross_self_fault']))
        self.assertTrue(bool(s_gs.info['m1_emergency_penalty_applied']))
        self.assertAlmostEqual(float(s_gs.reward),-10.0,places=6)

        # (2c) Soft joint inside eps_i (+0.005 rad) continues full20; hard joint > eps_i (+0.030 rad) -> Category B gross!
        env_js=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.02,self_sep=.06,joint_q_offset=.005)
        s_js=env_js.step(env_js.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertEqual(int(s_js.info['m1_substeps']),20)
        self.assertFalse(bool(s_js.info['m1_gross_fault']))
        self.assertTrue(bool(s_js.info['m1_ordinary_reward_called']))
        self.assertLess(float(s_js.info['m1_weighted_reward']['dof_pos_limits']),0.)
        env_jh=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.02,self_sep=.06,joint_q_offset=.030)
        s_jh=env_jh.step(env_jh.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertEqual(int(s_jh.info['m1_substeps']),1)
        self.assertTrue(bool(s_jh.info['m1_hard_joint_fault']))
        self.assertTrue(bool(s_jh.info['m1_gross_fault']))
        self.assertAlmostEqual(float(s_jh.reward),-10.0,places=6)

        # (2d) Category A technical failures: unmapped deep gap (floor_active=False at -3.5mm), LF0 invalid, force cap excess, NaN action -> tech_fault=True, reward=0, 0 ordinary reward calls!
        for kw in (dict(ground_z=.0165,floor_active=False),dict(lf0_invalid=True),dict(force_exc=True)):
            env_t=self._build_hf5_mock_env(stage1_hf5=True,**kw)
            rew_calls_t=[0]
            with mock.patch.object(b.tr,'humanup_m1_reward',side_effect=lambda *a,**kw2:(rew_calls_t.__setitem__(0,rew_calls_t[0]+1) or orig_rew(*a,**kw2))):
                s_t=env_t.step(env_t.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
            self.assertEqual(rew_calls_t[0],0)
            self.assertTrue(bool(s_t.info['m1_tech_fault']),f'expected tech fault for {kw}')
            self.assertFalse(bool(s_t.info['m1_gross_fault']))
            self.assertFalse(bool(s_t.info['m1_ordinary_reward_called']))
            self.assertFalse(bool(s_t.info['m1_ordinary_reward_delivered']))
            self.assertFalse(bool(s_t.info['m1_emergency_penalty_applied']))
            self.assertEqual(float(s_t.reward),0.0)
        env_nan=self._build_hf5_mock_env(stage1_hf5=True,ground_z=.02)
        s_nan=env_nan.step(env_nan.reset(np.array([0,1],np.uint32)),np.full(23,np.nan,np.float32))
        self.assertTrue(bool(s_nan.info['m1_tech_fault']))
        self.assertEqual(float(s_nan.reward),0.0)

        # (2e) Legacy strict mode (stage1_hf5=False) MUST remain unchanged and stop immediately at -3.2mm!
        env_leg=self._build_hf5_mock_env(stage1_hf5=False,ground_z=.0168,self_sep=.06,floor_active=True)
        st0_leg=env_leg.reset(np.array([0,1],np.uint32))
        s_leg=env_leg.step(st0_leg,np.zeros(23,np.float32))
        self.assertEqual(set(st0_leg.info.keys()),set(s_leg.info.keys()))
        self.assertEqual(int(s_leg.info['m1_substeps']),1)
        self.assertTrue(bool(s_leg.info['m1_hard_pen_fault']))
        self.assertEqual(float(s_leg.done),1.0)

    def test_hf5_production_collector_direct_gaussian_gae_loss_and_zero_adam(self):
        from dataclasses import dataclass, replace
        from types import SimpleNamespace
        jax=self._fake_jax()
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        # Direct Gaussian conflicts with conditioning -> fail closed!
        with self.assertRaisesRegex(ValueError,'M1_HF5_DIRECT_GAUSSIAN_CONFLICTS_WITH_CONDITIONING'):
            b.rt.humanup_m1_production_collector(jax,np,None,None,None,None,gates,direct_gaussian=True,decoupled=True)
        with self.assertRaisesRegex(ValueError,'M1_HF5_COLLECTOR_REQUIRES_DIRECT_GAUSSIAN'):
            b.rt.humanup_m1_production_collector(jax,np,None,None,None,np.zeros(23),gates,direct_gaussian=False,stage1_hf5=True)

        @dataclass
        class Data:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class State:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def make_tpl(idx):
            q=np.zeros(30,np.float32);q[2]=.06 if idx==0 else .75
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                   joint_excess=np.asarray(0.,np.float32),ground_gap=np.asarray(0.,np.float32),
                   guard_gap=np.asarray(1.,np.float32),force_excess=np.asarray(0.,np.float32),
                   command_excess=np.asarray(0.,np.float32),root_speed=np.asarray(0.,np.float32),
                   root_height=np.asarray(q[2],np.float32),head=np.array([.1,.1 if idx==0 else 1.2],np.float32),
                   up=np.asarray(.1 if idx==0 else 1.,np.float32),foot_load=np.array([0.,0.],np.float32),
                   other_load=np.asarray(100. if idx==0 else 0.,np.float32),
                   ground_load=np.asarray(100.,np.float32),bw=np.asarray(327.,np.float32),
                   com_z=np.asarray(q[2],np.float32))
            z23=np.zeros(23,np.float32);z_rew={k:np.asarray(0.,np.float32) for k in b.tr.HUMANUP_M1_WEIGHTS}
            info=dict(steps=np.asarray(0,np.int32),truncation=np.asarray(0.,np.float32),
                m1_tick=np.asarray(0,np.int32),m1_index=np.asarray(idx,np.int32),
                m1_regularization=np.asarray(1.,np.float32),m1_substeps=np.asarray(0,np.int32),
                m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                m1_chatter_peak=np.asarray(0,np.int32),m1_last_torque=z23.copy(),m1_target_clamp=z23.copy(),
                m1_tech_fault=np.asarray(False),m1_gross_fault=np.asarray(False),
                m1_gross_ground_fault=np.asarray(False),m1_gross_self_fault=np.asarray(False),
                m1_hard_joint_fault=np.asarray(False),m1_hard_severe_root_fault=np.asarray(False),
                m1_shadow_pen_3mm=np.asarray(False),m1_shadow_self_3mm=np.asarray(False),
                m1_shadow_chatter=np.asarray(False),m1_ordinary_reward_called=np.asarray(False),
                m1_emergency_penalty_applied=np.asarray(False),m1_mapped_self_gap=np.asarray(1.,np.float32),
                m1_work_signed=z23.copy(),m1_work_pos=z23.copy(),m1_work_abs=z23.copy(),
                m1_raw_reward=z_rew,m1_weighted_reward=z_rew,m1_witness=w)
            return State(Data(q,np.zeros(29,np.float32),z23.copy(),np.asarray(0.,np.float32)),
                         np.zeros(868,np.float32),np.asarray(0.,np.float32),np.asarray(0.,np.float32),info)
        f_tpl,s_tpl=make_tpl(0),make_tpl(4)
        params=b.rt.humanup_m1_rma_init(jax,np,np.array([0,b.rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED],np.uint32))
        # Exact parameter fingerprint before collector
        p_before=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(params)))

        # 8 lanes (6 fallen + 2 standing) x 4 steps:
        #   step 0: lane 0 has >3mm ground shadow & chatter>=8 (MUST NOT trigger collector technical=True!),
        #           lane 1 has Category B partial emergency (-10.0, substeps=7, done=1, timeout=0)
        #   step 1: lane 2 has Category C source fatal at full 20 substeps (-9.5, done=1, timeout=0)
        #   step 2: all remaining lanes survive cleanly (full 20)
        call_t=[0];inject_tech=[False]
        def step_fn(st,a_env):
            t=call_t[0];call_t[0]+=1;n=len(st.done)
            ticks=st.info['m1_tick']+1
            sub=np.full(n,20,np.int32)
            phys=np.zeros(n,bool);src=np.zeros(n,bool);gross=np.zeros(n,bool);gg=np.zeros(n,bool)
            tech=np.zeros(n,bool);ord_b=np.ones(n,bool);emg_b=np.zeros(n,bool)
            sh_pen=np.zeros(n,bool);sh_cht=np.zeros(n,bool);cht_pk=np.zeros(n,np.int32)
            rew=np.full(n,.25,np.float32)
            w={k:np.array(v,copy=True) for k,v in st.info['m1_witness'].items()}
            if t==0:
                # Shadow >3mm + chatter>=8 on lane 0 -> lawful full20!
                sh_pen[0]=True;w['ground_gap'][0]=-.0042;sh_cht[0]=True;cht_pk[0]=10
                # Category B partial emergency on lane 1 -> substeps=7, reward=-10, ord=False, emg=True!
                sub[1]=7;phys[1]=True;gross[1]=True;gg[1]=True;ord_b[1]=False;emg_b[1]=True;rew[1]=-10.
            elif t==1:
                src[2]=True;rew[2]=-9.5
            if inject_tech[0]:
                tech[0]=True;phys[0]=True;ord_b[0]=False;rew[0]=0.;sub[0]=5
            done_b=(phys|src).astype(np.float32)
            trunc=np.zeros(n,np.float32)
            return State(st.data,st.obs+0.01,rew,done_b,{**st.info,
                'steps':ticks,'truncation':trunc,'m1_tick':ticks,'m1_substeps':sub,
                'm1_physical_fault':phys,'m1_source_fault':src,'m1_chatter_peak':cht_pk,
                'm1_tech_fault':tech,'m1_gross_fault':gross,'m1_gross_ground_fault':gg,
                'm1_shadow_pen_3mm':sh_pen,'m1_shadow_chatter':sh_cht,
                'm1_ordinary_reward_called':ord_b,'m1_emergency_penalty_applied':emg_b,
                'm1_witness':w})

        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        out=b.rt.humanup_m1_stage1_hf5_pop_probe(
            jax,np,SimpleNamespace(step=step_fn),f_tpl,s_tpl,params,nm,nv,gates,
            n_fallen=6,n_standing=2,rollout_len=4,seed=11,run_pure_grad_check=False)
        # Collector MUST NOT fail on lane 0's >3mm shadow / chatter>=8 or lane 1's gross emergency!
        self.assertFalse(out['collector_technical_fault'])
        self.assertTrue(out['gae_finite'])
        self.assertTrue(out['privileged_mode_forward_finite'])
        self.assertEqual(out['optimizer_updates'],0)
        self.assertEqual(out['normalizer_updates'],0)
        self.assertEqual(out['post_norm_count'],0.0)
        self.assertLess(out['direct_gaussian_parity']['logp_max_abs_err'],1e-5)
        self.assertLess(out['direct_gaussian_parity']['ratio_max_abs_err'],1e-5)
        self.assertLess(out['direct_gaussian_parity']['same_actor_kl_err'],1e-5)
        self.assertLess(out['direct_gaussian_parity']['entropy_err'],1e-4)
        self.assertEqual(out['fallen']['all_controls']['emergency_penalty_calls'],1)
        self.assertEqual(out['fallen']['all_controls']['source_fault'],1)
        self.assertEqual(out['fallen']['all_controls']['shadow_pen_3mm'],1)
        self.assertEqual(out['fallen']['all_controls']['shadow_chatter'],1)
        self.assertEqual(out['fallen']['all_controls']['ordinary_reward_calls'],23)  # 24 - 1 emergency
        # Explicit dual gross-fault reporting: 1 gross / 2 terminations (0.50) vs 1 gross / 6 population (0.1667) — NEVER conflated!
        self.assertEqual(out['fallen']['ep1_gross_terminations'],1)
        self.assertEqual(out['fallen']['ep1_terminated_non_tech'],2)
        self.assertAlmostEqual(out['fallen']['ep1_gross_share_of_terminations'],0.5,places=6)
        self.assertAlmostEqual(out['fallen']['ep1_gross_rate_of_population'],1./6.,places=6)
        self.assertEqual(out['fallen']['ep1_gross_rates_explicit']['stratum_population_denom'],6)
        self.assertEqual(out['fallen']['ep1_gross_rates_explicit']['non_tech_terminations_denom'],2)
        self.assertAlmostEqual(out['fallen']['all_controls']['gross_fault_rate_per_control'],1./24.,places=6)
        # Exact parameter immutability verified
        p_after=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(params)))
        self.assertEqual(p_before,p_after)

        # Pure GAE timeout bootstrap vs emergency zero-bootstrap verification
        rew_g=np.array([[1.,-10.],[2.,0.]],np.float32)
        val_g=np.array([[3.,5.],[4.,6.]],np.float32)
        nval_g=np.array([[4.,0.],[0.,0.]],np.float32)
        done_g=np.array([[0.,1.],[1.,0.]],np.float32)
        to_g=np.array([[0.,0.],[1.,0.]],np.float32)  # lane 0 times out at t=1; lane 1 emergency done at t=0 (timeout=0!)
        _, _, adv_g=b.rt.humanup_m1_gae(np,rew_g,val_g,nval_g,done_g,to_g,np.ones((2,2),bool))
        # Lane 0 t=1 timeout: corrected = 2 + 0.99*4 = 5.96, not_done=0 -> adv = 5.96 - 4 = 1.96
        self.assertAlmostEqual(float(adv_g[1,0]),1.96,places=5)
        # Lane 1 t=0 gross emergency: timeout=0, done=1 -> adv = -10 - 5 = -15.0 (ZERO bootstrap!)
        self.assertAlmostEqual(float(adv_g[0,1]),-15.0,places=5)

        # Category A technical fault in collector MUST fail closed AND strictly BLOCK pure gradient check!
        from unittest import mock
        call_t[0]=0;inject_tech[0]=True
        with mock.patch.object(b.rt,'humanup_m1_rma_minibatch_grad',side_effect=AssertionError('grad must be blocked on Cat A tech')) as m_grad:
            out_tech=b.rt.humanup_m1_stage1_hf5_pop_probe(
                jax,np,SimpleNamespace(step=step_fn),f_tpl,s_tpl,params,nm,nv,gates,
                n_fallen=6,n_standing=2,rollout_len=4,seed=11,run_pure_grad_check=True)
        self.assertEqual(m_grad.call_count,0)
        self.assertTrue(out_tech['collector_technical_fault'])
        self.assertFalse(out_tech['pure_grad_check']['executed'])
        self.assertEqual(out_tech['pure_grad_check']['blocked_reason'],'COLLECTOR_CATEGORY_A_TECHNICAL_FAULT')

    def test_hf5_event_classifier_phase1_screen_and_all_score_outcomes(self):
        # 1) Event classifier covers every category cleanly; truncated <5ms NEVER resolved; bounded != resolved!
        ev_res=b.rt.humanup_m1_hf5_classify_event([1.,2.,3.5,3.8,3.2,2.8,2.5,2.2],gross_cap_mm=8.)
        self.assertEqual(ev_res['classification'],'resolved')
        ev_bnd=b.rt.humanup_m1_hf5_classify_event([1.,3.5,4.2,4.4,4.45,4.48,4.50,4.51,4.52],gross_cap_mm=8.)
        self.assertEqual(ev_bnd['classification'],'bounded_loaded')
        ev_deep=b.rt.humanup_m1_hf5_classify_event([1.,3.2,4.0,4.8,5.6,6.4,7.2],gross_cap_mm=8.)
        self.assertEqual(ev_deep['classification'],'unresolved_deepening')
        ev_grs=b.rt.humanup_m1_hf5_classify_event([1.,3.5,6.0,8.5],gross_cap_mm=8.,ended_by_gross=True)
        self.assertEqual(ev_grs['classification'],'gross_abort')
        ev_cen=b.rt.humanup_m1_hf5_classify_event([1.,3.5,3.2,3.1],gross_cap_mm=8.)
        self.assertEqual(ev_cen['classification'],'time_censored')
        ev_tech=b.rt.humanup_m1_hf5_classify_event([1.,3.5,2.0,2.0,2.0],gross_cap_mm=8.,ended_by_tech=True)
        self.assertEqual(ev_tech['classification'],'technical')

        # 2) Phase 1 screen: >=4/5 foot resolved/bounded_loaded -> admit; 3/5 -> HOLD; both nonfoot gross -> HOLD; tech -> HOLD_TECHNICAL
        def make_w(lid,cls,tech=False,adiff=0.):
            return dict(lane_id=lid,tech_fault=tech,archived_a_raw_max_abs_diff=adiff,event=dict(classification=cls))
        ws_ok=[make_w(1,'resolved'),make_w(2,'resolved'),make_w(18,'bounded_loaded'),
               make_w(6489,'resolved'),make_w(1901,'gross_abort'),make_w(3194,'bounded_loaded'),make_w(1117,'resolved')]
        scr_ok=b.rt.humanup_m1_hf5_phase1_screen(ws_ok)
        self.assertTrue(scr_ok['admit_phase2']);self.assertEqual(scr_ok['foot_admitted_count'],4)
        ws_3of5=[make_w(1,'resolved'),make_w(2,'gross_abort'),make_w(18,'bounded_loaded'),
                 make_w(6489,'resolved'),make_w(1901,'gross_abort'),make_w(3194,'resolved'),make_w(1117,'resolved')]
        scr_3=b.rt.humanup_m1_hf5_phase1_screen(ws_3of5)
        self.assertFalse(scr_3['admit_phase2']);self.assertEqual(scr_3['status'],'HOLD_HF5_PHASE1_CONTINUATION')
        ws_nfg=[make_w(1,'resolved'),make_w(2,'resolved'),make_w(18,'resolved'),
                make_w(6489,'resolved'),make_w(1901,'resolved'),make_w(3194,'gross_abort'),make_w(1117,'gross_abort')]
        self.assertFalse(b.rt.humanup_m1_hf5_phase1_screen(ws_nfg)['admit_phase2'])
        ws_par=list(ws_ok);ws_par[0]=make_w(1,'resolved',adiff=1e-4)
        self.assertEqual(b.rt.humanup_m1_hf5_phase1_screen(ws_par)['status'],'HOLD_TECHNICAL')

        # 3) HF5 scorer: all 5 outcomes + mandatory pure_grad_check execution + dual gross rates + Phase 2 direct admission
        p1_ok=dict(screen=scr_ok);p1_hold=dict(screen=scr_3)
        p1_sBc_like=dict(screen=b.rt.humanup_m1_hf5_phase1_screen(ws_nfg))
        def make_p2(*,f_med=14.,f_s32=.25,f_term=100,f_gross=10,s_term=100,s_gross=10,tech=False,adam=0,grad_exec=True):
            return dict(
                collector_technical_fault=tech,gae_finite=True,privileged_mode_forward_finite=True,
                direct_gaussian_parity=dict(logp_max_abs_err=0.,ratio_max_abs_err=0.,same_actor_kl_err=0.,entropy_err=0.),
                pure_grad_check=dict(executed=grad_exec,adam_updates=adam,history_dagger_updates=0,
                    ppo_grad_finite=True,history_grad_finite=True,ppo_loss_parity_vs_full_mb=0.,history_loss_parity_vs_full_mb=0.),
                disposable_normalizer_reference=dict(obs_finite=True),
                optimizer_updates=adam,normalizer_updates=0,post_norm_count=0.,
                fallen=dict(lanes=6554,ep1_nf_median=f_med,ep1_survive_32_rate=f_s32,ep1_terminated_non_tech=f_term,
                            ep1_gross_terminations=f_gross,ep1_gross_share_of_terminations=(f_gross/max(f_term,1)),
                            ep1_gross_rate_of_population=(f_gross/6554.),
                            mechanical_milestones=dict(source_learning_valid=dict(m_any_lanes=50,m_dwell3_lanes=12,e_any_lanes=5,e_dwell3_lanes=2))),
                standing=dict(lanes=1638,ep1_nf_median=20.,ep1_survive_32_rate=.5,ep1_terminated_non_tech=s_term,
                              ep1_gross_terminations=s_gross,ep1_gross_share_of_terminations=(s_gross/max(s_term,1)),
                              ep1_gross_rate_of_population=(s_gross/1638.)))
        sc_go=b.humanup_m1_stage1_hf5_score(p1_ok,make_p2())
        self.assertEqual(sc_go['status'],'GO_REVIEW_HF5_PPO')
        self.assertFalse(sc_go['training_authorized']);self.assertFalse(sc_go['scientific_recovery'])
        self.assertAlmostEqual(sc_go['population_checks']['fallen_ep1_gross_share_of_terminations'],0.10,places=6)
        self.assertAlmostEqual(sc_go['population_checks']['fallen_ep1_gross_rate_of_population'],10./6554.,places=6)
        self.assertIn('of population',sc_go['reason'])
        # Mandatory pure gradient check: executed=False MUST fail closed as HOLD_TECHNICAL (NEVER GO_REVIEW_HF5_PPO!)
        sc_nograd=b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(grad_exec=False))
        self.assertEqual(sc_nograd['status'],'HOLD_TECHNICAL')
        self.assertFalse(sc_nograd['tech_checks']['phase2_pure_grad_executed'])
        self.assertFalse(sc_nograd['tech_checks']['phase2_pure_grad_ok'])
        # Direct Phase 2 admission from verified sBcC0Kvu-like Phase 1 (5/5 foot resolved, 0 tech)
        sc_p2_go=b.humanup_m1_stage1_hf5_score(p1_sBc_like,make_p2(),phase2_direct_admission=True)
        self.assertEqual(sc_p2_go['status'],'GO_REVIEW_HF5_PPO')
        self.assertTrue(sc_p2_go['phase2_direct_admission'])
        self.assertFalse(sc_p2_go['training_authorized'])
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_sBc_like,make_p2(grad_exec=False),phase2_direct_admission=True)['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_hold,make_p2(),phase2_direct_admission=True)['status'],'HOLD_TECHNICAL')  # only 3/5 foot fails direct admission!
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_hold,None)['status'],'HOLD_HF5_PHASE1_CONTINUATION')
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(f_term=100,f_gross=55))['status'],'HOLD_HARD_FAULT_DOMINATED')
        # <20 terminated lanes in standing does NOT falsely trigger gross dominance
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(s_term=10,s_gross=9))['status'],'GO_REVIEW_HF5_PPO')
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(f_med=7.,f_s32=.05))['status'],'HOLD_MOTION_DISCOVERY')
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(tech=True))['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(adam=1))['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_score(p1_ok,make_p2(),f_model_verified=False)['status'],'HOLD_TECHNICAL')

    def test_hf4_real_archive_auth_tamper_7_witnesses_and_f_model_pin(self):
        hf4=os.environ.get('HUMANUP_M1_S1_HF4_ARCHIVE')
        if not hf4:self.skipTest('exact Stage I HF4 archive (UMl03psE) required')
        ref_ev,wits=b.humanup_m1_s1_hf4_ref(
            hf4,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
            '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
        self.assertEqual(ref_ev['official_status'],'HOLD_TECHNICAL')
        self.assertTrue(ref_ev['historical_hold_preserved_verbatim'])
        self.assertEqual(ref_ev['model_f_sha256'],b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA)
        self.assertNotEqual(ref_ev['model_f_sha256'],ref_ev['model_d_sha256'])
        self.assertEqual(ref_ev['archived_d_parity_note']['mismatched_lane_count'],3)
        self.assertEqual(list(wits.keys()),list(b.rt.HUMANUP_M1_S1_HF5_WITNESS_LANES))
        self.assertEqual(wits[1]['ep1_substeps'],298);self.assertEqual(wits[2]['ep1_substeps'],338)
        self.assertEqual(wits[18]['ep1_substeps'],337);self.assertEqual(wits[6489]['ep1_substeps'],490)
        self.assertEqual(wits[1901]['ep1_substeps'],414);self.assertEqual(wits[3194]['ep1_substeps'],180)
        self.assertEqual(wits[1117]['ep1_substeps'],321)
        self.assertEqual(wits[3194]['final_reason_name'],'hard_self')
        # Wrong F model hash (e.g. D model hash!) MUST fail closed
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_HF4_CONTRACT'):
            b.humanup_m1_s1_hf4_ref(hf4,b.HUMANUP_M1_S1_HF4_REF_MODEL_D_SHA,
                '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
        # Tampered archive bytes rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(hf4).read_bytes());bad[-29]^=1
            bp=Path(tmp)/'bad_hf4.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_HF4_HASH'):
                b.humanup_m1_s1_hf4_ref(bp,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                    '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')

    def test_hf5_phase1_sBcC0Kvu_real_archive_auth_and_tamper(self):
        p1_arc=os.environ.get('HUMANUP_M1_S1_HF5_P1_ARCHIVE')
        if not p1_arc:self.skipTest('exact Stage I HF5 Phase 1 archive (sBcC0Kvu) required')
        ref_ev,p1_out=b.humanup_m1_s1_hf5_p1_ref(
            p1_arc,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
            '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
        self.assertEqual(ref_ev['official_status'],'HOLD_HF5_PHASE1_CONTINUATION')
        self.assertTrue(ref_ev['historical_hold_preserved_verbatim'])
        self.assertEqual(ref_ev['owner_phase2_admission_basis']['foot_resolved_5_of_5'],[1,2,18,6489,1901])
        self.assertTrue(ref_ev['owner_phase2_admission_basis']['zero_tech_fault'])
        self.assertAlmostEqual(ref_ev['owner_phase2_admission_basis']['lane_3194_gross_self_mm'],6.4011,places=3)
        self.assertAlmostEqual(ref_ev['owner_phase2_admission_basis']['lane_1117_gross_ground_mm'],8.5937,places=3)
        self.assertEqual(ref_ev['owner_phase2_admission_basis']['lane_1117_geom'],'m1_left_ankle_roll_link_1')
        self.assertTrue(ref_ev['owner_phase2_admission_basis']['lane_1117_is_left_foot_not_shoulder'])
        self.assertEqual(p1_out['screen']['foot_admitted_count'],5)
        self.assertTrue(p1_out['screen']['tech_ok'])
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(p1_arc).read_bytes());bad[-17]^=1
            bp=Path(tmp)/'bad_p1.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_P2_P1_HASH'):
                b.humanup_m1_s1_hf5_p1_ref(bp,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                    '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')

    def test_hf5_launcher_zero_native_plan_and_final_contract(self):
        sh=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        self.assertIn('--humanup-m1-s1-hf5-final-plan',sh)
        self.assertIn('--humanup-m1-s1-hf5-final-check',sh)
        self.assertIn('IARL_HUMANUP_M1_S1_HF5_P1_ARCHIVE',sh)
        self.assertIn('IARL_HUMANUP_M1_S1_HF5_P2_ARCHIVE',sh)
        self.assertIn('iarl_humanup_m1_s1_hf5_check_sBcC0Kvu.tar.gz',sh)
        self.assertIn('iarl_humanup_m1_s1_hf5_p2_check_Dhe6FtpD.tar.gz',sh)
        self.assertIn('IARL_HUMANUP_M1_HF5_PLAN_ZERO_NATIVE=1',sh)
        self.assertIn('IARL_HUMANUP_M1_S1_HF5_PLAN_SHA256',sh)
        self.assertIn('iarl_humanup_m1_s1_hf5_final_check_$digest',sh)
        self.assertIn('model_diff_vs_f.json',sh)
        self.assertIn('parent_f_model.json',sh)
        self.assertIn('hf5_check_report.json',sh)
        self.assertIn('hf5_population_traces.npz',sh)
        self.assertIn('--humanup-m1-s1-hf5-run-plan',sh)
        self.assertIn('--humanup-m1-s1-hf5-run',sh)
        # CLI usage & mode fail-closed before any native import
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_MODE'):
            b.humanup_m1_stage1_hf5_check([],mode='run',hf5_self_margin=True)
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_FINAL_USAGE'):
            b.humanup_m1_stage1_hf5_check(['a','b','c','d','e'],mode='plan',hf5_self_margin=True)

    def test_hf5_self_margin_xml_whitelist_compiled_diff_and_includemargin_lf0(self):
        import xml.etree.ElementTree as ET
        lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        caps=np.full(23,50.,np.float64)
        chain_spec=[
            ('pelvis',None,None),
            ('left_hip_pitch_link','pelvis','left_hip_pitch_joint'),
            ('left_hip_roll_link','left_hip_pitch_link','left_hip_roll_joint'),
            ('left_hip_yaw_link','left_hip_roll_link','left_hip_yaw_joint'),
            ('left_knee_link','left_hip_yaw_link','left_knee_joint'),
            ('left_ankle_pitch_link','left_knee_link','left_ankle_pitch_joint'),
            ('left_ankle_roll_link','left_ankle_pitch_link','left_ankle_roll_joint'),
            ('right_hip_pitch_link','pelvis','right_hip_pitch_joint'),
            ('right_hip_roll_link','right_hip_pitch_link','right_hip_roll_joint'),
            ('right_hip_yaw_link','right_hip_roll_link','right_hip_yaw_joint'),
            ('right_knee_link','right_hip_yaw_link','right_knee_joint'),
            ('right_ankle_pitch_link','right_knee_link','right_ankle_pitch_joint'),
            ('right_ankle_roll_link','right_ankle_pitch_link','right_ankle_roll_joint'),
            ('waist_yaw_link','pelvis','waist_yaw_joint'),
            ('waist_roll_link','waist_yaw_link','waist_roll_joint'),
            ('torso_link','waist_roll_link','waist_pitch_joint'),
            ('left_shoulder_pitch_link','torso_link','left_shoulder_pitch_joint'),
            ('left_shoulder_roll_link','left_shoulder_pitch_link','left_shoulder_roll_joint'),
            ('left_shoulder_yaw_link','left_shoulder_roll_link','left_shoulder_yaw_joint'),
            ('left_elbow_link','left_shoulder_yaw_link','left_elbow_joint'),
            ('left_wrist_roll_link','left_elbow_link','left_wrist_roll_joint'),
            ('left_wrist_pitch_link','left_wrist_roll_link','left_wrist_pitch_joint'),
            ('left_wrist_yaw_link','left_wrist_pitch_link','left_wrist_yaw_joint'),
            ('right_shoulder_pitch_link','torso_link','right_shoulder_pitch_joint'),
            ('right_shoulder_roll_link','right_shoulder_pitch_link','right_shoulder_roll_joint'),
            ('right_shoulder_yaw_link','right_shoulder_roll_link','right_shoulder_yaw_joint'),
            ('right_elbow_link','right_shoulder_yaw_link','right_elbow_joint'),
            ('right_wrist_roll_link','right_elbow_link','right_wrist_roll_joint'),
            ('right_wrist_pitch_link','right_wrist_roll_link','right_wrist_pitch_joint'),
            ('right_wrist_yaw_link','right_wrist_pitch_link','right_wrist_yaw_joint'),
        ]
        root_el=ET.Element('mujoco');wb=ET.SubElement(root_el,'worldbody')
        ET.SubElement(root_el,'contact');ET.SubElement(root_el,'actuator')
        body_els={};src_joints={}
        for bname,par,jname in chain_spec:
            bel=ET.SubElement(wb if par is None else body_els[par],'body',name=bname,pos='0 0 0',quat='1 0 0 0')
            body_els[bname]=bel
            if jname is not None:
                ET.SubElement(bel,'joint',name=jname)
                src_joints[jname]=dict(parent=par,child=bname,type=('fixed' if 'wrist' in jname else 'revolute'),
                                       origin=dict(xyz='0 0 0',rpy='0 0 0'))
        for bn,gn,tp,sz in (('left_ankle_roll_link','left_foot','box','.08 .03 .01'),
                            ('right_ankle_roll_link','right_foot','box','.08 .03 .01'),
                            ('left_knee_link','left_shin','capsule','.03 .08'),
                            ('right_knee_link','right_shin','capsule','.03 .08')):
            ET.SubElement(body_els[bn],'geom',name=gn,type=tp,size=sz)
        cyl=lambda r,l:dict(type='cylinder',origin=dict(xyz='0 0 0',rpy='0 0 0'),parameters=dict(radius=r,length=l))
        active_col={
            'left_hip_yaw_link':[cyl(.03,.2)],'left_knee_link':[cyl(.03,.15)],
            'left_ankle_roll_link':[cyl(.02,.15),cyl(.02,.15)],
            'right_hip_yaw_link':[cyl(.03,.2)],'right_knee_link':[cyl(.03,.15)],
            'right_ankle_roll_link':[cyl(.02,.15),cyl(.02,.15)],
            'torso_link':[cyl(.08,.35)],
            'left_shoulder_roll_link':[cyl(.03,.03)],'left_shoulder_yaw_link':[cyl(.03,.1)],'left_elbow_link':[cyl(.03,.15)],
            'right_shoulder_roll_link':[cyl(.03,.03)],'right_shoulder_yaw_link':[cyl(.03,.1)],'right_elbow_link':[cyl(.03,.15)],
        }
        spec=dict(source_mechanical=dict(joints=src_joints,active_collision=active_col),
                  head_frame=dict(parent='torso_link',joint_origin=dict(xyz='0 0 0',rpy='0 0 0'),
                                  inertial_origin=dict(xyz='0 0 0.4',rpy='0 0 0')))
        scene_raw=b'<mujoco><worldbody><geom name="floor" type="plane"/></worldbody></mujoco>'

        # 1) Compare parent Profile F (hf4_upper_support) vs derived hf5_self_margin
        rob_f,_,rec_f=b.tr.humanup_m1_teacher_xml(root_el,scene_raw,spec,lim,caps,stage1_hf_map=True,stage1_hf_profile='hf4_upper_support')
        rob_h,_,rec_h=b.tr.humanup_m1_teacher_xml(root_el,scene_raw,spec,lim,caps,stage1_hf_map=True,stage1_hf_profile='hf5_self_margin')
        self.assertNotEqual(rob_f,rob_h)
        tf=ET.fromstring(rob_f);th=ET.fromstring(rob_h)
        pf=tf.find('contact').findall('pair');ph=th.find('contact').findall('pair')
        self.assertEqual(len(pf),112);self.assertEqual(len(ph),112)
        self.assertTrue(all(p.get('margin')=='0' and p.get('gap')=='0' for p in pf))
        exp8={tuple(sorted(x)) for x in rec_h['mapped_self_pairs']}
        self.assertEqual(len(exp8),8)
        hit8=[]
        for p0,p1 in zip(pf,ph):
            key=tuple(sorted((p1.get('geom1'),p1.get('geom2'))))
            self.assertEqual(p0.get('solref'),p1.get('solref'))
            self.assertEqual(p0.get('condim'),p1.get('condim'))
            self.assertEqual(p0.get('friction'),p1.get('friction'))
            if key in exp8:
                self.assertAlmostEqual(float(p1.get('margin')),0.003,places=12)
                self.assertAlmostEqual(float(p1.get('gap')),0.002,places=12)
                hit8.append(key)
            else:
                self.assertEqual(p1.get('margin'),'0')
                self.assertEqual(p1.get('gap'),'0')
        self.assertEqual(len(hit8),8)
        self.assertTrue(all(g.get('margin') is None and g.get('gap') is None for g in th.iter('geom')))
        for j0,j1 in zip(tf.iter('joint'),th.iter('joint')):
            self.assertEqual(j0.attrib,j1.attrib)
        self.assertEqual(rec_h['mapped_self_includemargin_m'],0.001)
        self.assertNotIn('mapped_self_margin_m',rec_f)

        # 2) Synthetic compiled model diff verifier (exact 8 rows of pair_margin/pair_gap ONLY)
        def _mock_model(pm,pg,gm=None,jrange=None):
            return SimpleNamespace(
                npair=112,ngeom=20,nbody=20,njnt=24,nu=23,nv=29,nq=30,
                opt=SimpleNamespace(timestep=.001,iterations=3,ls_iterations=5,cone=0,gravity=np.array([0.,0.,-9.81])),
                geom_margin=(np.zeros(20) if gm is None else gm),geom_gap=np.zeros(20),
                geom_size=np.ones((20,3)),geom_pos=np.zeros((20,3)),geom_quat=np.zeros((20,4)),
                geom_bodyid=np.arange(20),geom_type=np.zeros(20,np.int32),
                geom_contype=np.zeros(20,np.int32),geom_conaffinity=np.zeros(20,np.int32),
                geom_solref=np.zeros((20,2)),geom_solimp=np.zeros((20,5)),geom_friction=np.ones((20,3)),
                pair_geom1=np.arange(112),pair_geom2=np.arange(112),pair_dim=np.full(112,3),
                pair_solref=np.zeros((112,2)),pair_solimp=np.zeros((112,5)),pair_friction=np.ones((112,5)),
                pair_margin=pm,pair_gap=pg,
                jnt_limited=np.ones(24,np.int32),jnt_range=(np.zeros((24,2)) if jrange is None else jrange),
                jnt_margin=np.zeros(24),jnt_solref=np.zeros((24,2)),jnt_solimp=np.zeros((24,5)),
                actuator_gear=np.ones((23,6)),actuator_ctrlrange=np.zeros((23,2)),
                actuator_forcerange=np.zeros((23,2)),actuator_gainprm=np.zeros((23,10)),actuator_biasprm=np.zeros((23,10)),
                body_mass=np.ones(20),body_inertia=np.ones((20,3)),body_pos=np.zeros((20,3)),body_ipos=np.zeros((20,3)))
        idx8=[15,16,17,18,22,23,30,31]
        pm0=np.zeros(112);pg0=np.zeros(112)
        pm1=pm0.copy();pg1=pg0.copy();pm1[idx8]=.003;pg1[idx8]=.002
        diff_ok=b.humanup_m1_compare_compiled_models_f_vs_hf5(_mock_model(pm0,pg0),_mock_model(pm1,pg1),idx8)
        self.assertTrue(diff_ok['verified']);self.assertEqual(diff_ok['changed_pair_indices'],idx8)
        self.assertAlmostEqual(diff_ok['derived_includemargin_m'],.001,places=9)
        pm_bad=pm1.copy();pm_bad[0]=.003
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_MODEL_DIFF_PAIR_ROWS'):
            b.humanup_m1_compare_compiled_models_f_vs_hf5(_mock_model(pm0,pg0),_mock_model(pm_bad,pg1),idx8)
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_MODEL_DIFF_UNEXPECTED_CHANGE:geom_margin'):
            b.humanup_m1_compare_compiled_models_f_vs_hf5(_mock_model(pm0,pg0),_mock_model(pm1,pg1,gm=np.full(20,.001)),idx8)
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_MODEL_DIFF_UNEXPECTED_CHANGE:jnt_range'):
            b.humanup_m1_compare_compiled_models_f_vs_hf5(_mock_model(pm0,pg0),_mock_model(pm1,pg1,jrange=np.ones((24,2))),idx8)

        # 3) MuJoCo 3.2.7 includemargin=0.001m strict <, =, > + positive-gap active/unloaded/invalid LF0 proof
        dist=np.array([.0005,.0005,.0005,.0010,.0015],np.float32)
        im=np.full(5,.0010,np.float32)
        geom=np.array([[5,6],[5,6],[5,6],[5,6],[5,6]],np.int32)
        dim=np.full(5,3,np.int32)
        addr=np.array([0,4,8,-1,-1],np.int32)
        ef=np.zeros(12,np.float32);ef[0:4]=5.
        et=np.full(12,6,np.int32)
        eJ=np.zeros((12,6),np.float32);eJ[4:8,0]=.1;eJ[8:12,0]=-.1
        earef=np.zeros(12,np.float32);earef[4:8]=-.05;earef[8:12]=.05
        qv=np.zeros(6,np.float32);qv[0]=1.;qa=np.zeros(6,np.float32)
        rvn=np.array([-.2,.1,-.1,0.,0.],np.float32)
        val=np.array([True,True,True,False,False]);unk=np.zeros(5,bool)
        pf_res=b.tr.humanup_m1_lf0_contact_proof(np,dist,im,geom,dim,addr,ef,et,eJ,earef,qv,qa,rvn,val,unk,10,cone=0)
        np.testing.assert_array_equal(pf_res['cls'],[1,2,3,0,0])
        np.testing.assert_array_equal(pf_res['active'],[True,True,True,False,False])
        np.testing.assert_array_equal(pf_res['boundary_eq'],[False,False,False,True,False])
        self.assertTrue(bool(pf_res['loaded'][0]))
        self.assertTrue(bool(pf_res['certified_sep'][1]))
        self.assertTrue(bool(pf_res['invalid'][2]))
        frame=np.broadcast_to(np.eye(3,dtype=np.float32),(5,3,3))
        wc=b.humanup_m1_world_contact(np,ef,geom,dim,addr,dist,im,frame,np.ones((5,5),np.float32),np.arange(10),10,strict_lt=True)
        self.assertTrue(bool(wc['valid'][0]));self.assertFalse(bool(wc['unknown_active'][3]))

    def test_hf5_self_shadow_6p4mm_continuation_resolution_censor_and_emergencies(self):
        from unittest import mock
        sub_cnt=[0]
        env=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            ground_z=.0168,self_sep=.0336,floor_active=True,self_active=True,body_step_counter=sub_cnt)
        st0=env.reset(np.array([0,1],np.uint32))
        rew_calls=[0];orig_rew=b.tr.humanup_m1_reward
        with mock.patch.object(b.tr,'humanup_m1_reward',side_effect=lambda *a,**kw:(rew_calls.__setitem__(0,rew_calls[0]+1) or orig_rew(*a,**kw))):
            st1=env.step(st0,np.zeros(23,np.float32))
        def _assert_tree_eq(d0,d1,pfx='info'):
            self.assertEqual(isinstance(d0,dict),isinstance(d1,dict),pfx)
            if isinstance(d0,dict):
                self.assertEqual(set(d0.keys()),set(d1.keys()),pfx)
                for k in sorted(d0):_assert_tree_eq(d0[k],d1[k],f'{pfx}.{k}')
            else:
                a0,a1=np.asarray(d0),np.asarray(d1)
                self.assertEqual((a0.shape,a0.dtype),(a1.shape,a1.dtype),pfx)
        _assert_tree_eq(st0.info,st1.info)
        self.assertEqual(sub_cnt[0],20);self.assertEqual(int(st1.info['m1_substeps']),20)
        self.assertEqual(rew_calls[0],1);self.assertEqual(float(st1.done),0.0)
        self.assertFalse(bool(st1.info['m1_gross_fault']));self.assertFalse(bool(st1.info['m1_gross_self_fault']))
        self.assertFalse(bool(st1.info['m1_hard_self_fault']));self.assertFalse(bool(st1.info['m1_emergency_penalty_applied']))
        self.assertTrue(bool(st1.info['m1_ordinary_reward_delivered']))
        self.assertTrue(bool(st1.info['m1_shadow_self_3mm']));self.assertTrue(bool(st1.info['m1_shadow_self_6mm']))
        self.assertEqual(int(st1.info['m1_hf5_ms']['c_gt6_subs'][0]),20)
        self.assertAlmostEqual(float(st1.info['m1_hf5_ms']['c_peak_depth'][0])*1000.,6.4,places=2)

        # Exact 1ms resolution: substeps 1..5 at 6.5mm, substeps 6..20 at 2.5mm -> resolved_3mm=True!
        env_res=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            ground_z=.02,self_sep_fn=lambda si:(.0335 if si<=5 else .0375),self_active=True)
        sr1=env_res.step(env_res.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(sr1.info['m1_hf5_ms']['ep_seen_gt6'][0]))
        self.assertTrue(bool(sr1.info['m1_hf5_ms']['ep_resolved_3mm'][0]))
        self.assertTrue(bool(sr1.info['m1_hf5_ms']['ep_returned_6mm'][0]))
        self.assertEqual(int(sr1.info['m1_hf5_ms']['ep_gt6_max_consec'][0]),5)
        # Only 2 consecutive <=3mm substeps then back to 4.5mm -> returned_6mm=True, resolved_3mm=False!
        env_nores=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            ground_z=.02,self_sep_fn=lambda si:(.0335 if si<=5 else (.0375 if si<=7 else .0355)),self_active=True)
        snr1=env_nores.step(env_nores.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(snr1.info['m1_hf5_ms']['ep_returned_6mm'][0]))
        self.assertFalse(bool(snr1.info['m1_hf5_ms']['ep_resolved_3mm'][0]))

        # Positive-gap active loaded braking (dist=+0.0005 < im=0.001, rel_vn=-0.2) -> positive dist NEVER labelled overlap!
        env_pg=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            ground_z=.02,self_sep=.0405,self_im=.001,self_vn=-.2,self_active=True)
        spg=env_pg.step(env_pg.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertFalse(bool(spg.info['m1_tech_fault']))
        self.assertEqual(int(spg.info['m1_hf5_ms']['c_pos_act_subs'][0]),20)
        self.assertEqual(int(spg.info['m1_hf5_ms']['c_pos_brk_subs'][0]),20)
        self.assertEqual(float(spg.info['m1_hf5_ms']['c_peak_depth'][0]),0.0)
        self.assertFalse(bool(spg.info['m1_shadow_self_3mm']));self.assertFalse(bool(spg.info['m1_shadow_self_6mm']))

        # Unsupported deep mapped self >3mm (self_active=False) STILL fails closed as Category A tech!
        env_uns=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            ground_z=.02,self_sep=.0365,self_active=False)
        s_uns=env_uns.step(env_uns.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(s_uns.info['m1_tech_fault']));self.assertEqual(float(s_uns.reward),0.0)
        # Ground >8mm, Joint >eps_i, Severe root STILL trigger Category B -10.0 emergency!
        for kw,flag in ((dict(ground_z=.0115),'m1_gross_ground_fault'),
                        (dict(joint_q_offset=.030),'m1_hard_joint_fault'),
                        (dict(root_vx=12.0),'m1_hard_severe_root_fault')):
            env_e=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,**kw)
            se=env_e.step(env_e.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
            self.assertTrue(bool(se.info['m1_gross_fault']));self.assertTrue(bool(se.info[flag]))
            self.assertAlmostEqual(float(se.reward),-10.0,places=6);self.assertEqual(float(se.done),1.0)
            self.assertFalse(bool(se.info['m1_ordinary_reward_delivered']))

    def test_hf5_joint_limit_telemetry_signed_force_soft_reward_and_passive_non_interference(self):
        joints=list(b.tr.HUMANUP_JOINTS);lim=HumanUPM1Stage1EnvMapTest._g1_real_limits()
        eps,_=b.rt.humanup_m1_stage1_joint_envelope(joints,lim)
        j_idx={n:i for i,n in enumerate(joints)}
        self.assertAlmostEqual(float(eps[j_idx['left_ankle_roll_joint']]),.007854,places=5)
        self.assertAlmostEqual(float(eps[j_idx['waist_pitch_joint']]),.0156,places=5)
        self.assertAlmostEqual(float(eps[j_idx['left_hip_pitch_joint']]),.020,places=6)
        mid=.5*(lim[:,0]+lim[:,1]);half=.475*(lim[:,1]-lim[:,0])
        def _dof_pen(q_vec):
            _,raw,wgt=b.tr.humanup_m1_reward(np,q=q_vec,qd=np.zeros(23),last_qd=np.zeros(23),tau=np.zeros(23),
                limits=lim,torque_limits=np.full(23,50.),default=np.zeros(23),action=np.zeros(23),
                last_action=np.zeros(23),base_z=.5,last_base_z=.5,head_z=.6,gravity=np.array([0.,0.,-1.]),
                base_linear=np.zeros(3),base_angular=np.zeros(3),feet_xyz=np.zeros((2,3)),
                feet_gravity=np.zeros((2,3)),feet_velocity=np.zeros((2,3)),feet_force=np.zeros((2,3)),
                last_feet_force=np.zeros((2,3)),regularization=1.,fatal=False)
            return float(raw['dof_pos_limits']),float(wgt['dof_pos_limits'])
        r_in,w_in=_dof_pen(mid.copy())
        q_soft=mid.copy();q_soft[0]=mid[0]+half[0]+.01
        r_sf,w_sf=_dof_pen(q_soft)
        q_exc=mid.copy();q_exc[0]=lim[0,1]+.005
        r_ex,w_ex=_dof_pen(q_exc)
        self.assertEqual(r_in,0.0);self.assertEqual(w_in,0.0)
        self.assertAlmostEqual(r_sf,.01,places=5);self.assertAlmostEqual(w_sf,-5.*.02*.01,places=6)
        self.assertGreater(r_ex,r_sf);self.assertLess(w_ex,w_sf)

        env_ok=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            joint_q_offset=.005,jlim_f=-12.0,j_qd=.5)
        sj1=env_ok.step(env_ok.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(sj1.info['m1_hf5_jnt']['c_strict_hit'][0]))
        self.assertTrue(bool(sj1.info['m1_hf5_jnt']['c_restoring'][0]))
        self.assertFalse(bool(sj1.info['m1_hf5_jnt']['c_wrong_sign'][0]))
        self.assertTrue(bool(sj1.info['m1_hf5_jnt']['c_outward'][0]))
        self.assertFalse(bool(sj1.info['m1_hf5_jnt']['c_inward'][0]))
        self.assertTrue(bool(sj1.info['m1_hf5_jnt']['c_active_row'][0]))
        self.assertAlmostEqual(float(sj1.info['m1_hf5_jnt']['ep_jlim_f'][0]),-12.0,places=4)
        self.assertAlmostEqual(float(sj1.info['m1_hf5_jnt']['ep_other_cf'][0]),3.5,places=4)
        env_ret=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            j_q_override_fn=lambda si:(.005 if si<=5 else -.05),jlim_f=12.0,j_qd=-.5)
        sj2=env_ret.step(env_ret.reset(np.array([0,1],np.uint32)),np.zeros(23,np.float32))
        self.assertTrue(bool(sj2.info['m1_hf5_jnt']['c_wrong_sign'][0]))
        self.assertTrue(bool(sj2.info['m1_hf5_jnt']['c_inward'][0]))
        self.assertTrue(bool(sj2.info['m1_hf5_jnt']['ep_returned_env'][0]))

        # Passive telemetry non-interference: identical obs/reward/done/substeps when self <= 6mm!
        env_a=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=False,ground_z=.017,self_sep=.037)
        env_b=self._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,ground_z=.017,self_sep=.037)
        act=np.linspace(-.2,.2,23,dtype=np.float32)
        sa=env_a.step(env_a.reset(np.array([0,1],np.uint32)),act)
        sb=env_b.step(env_b.reset(np.array([0,1],np.uint32)),act)
        self.assertEqual(float(sa.reward),float(sb.reward))
        self.assertEqual(float(sa.done),float(sb.done))
        self.assertEqual(int(sa.info['m1_substeps']),int(sb.info['m1_substeps']))
        np.testing.assert_array_equal(sa.obs,sb.obs)

        # Full collector + pop_probe end-to-end passive telemetry check (ep1 censor vs resolve, co-occurring faults, CENSORED_UNKNOWN)
        from dataclasses import dataclass, replace
        jax=self._fake_jax()
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        @dataclass
        class _D:qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class _S:
            data:object;obs:object;reward:object;done:object;info:object
            def replace(self,**kw):return replace(self,**kw)
        def _mk_tpl(idx):
            q=np.zeros(30,np.float32);q[2]=.06 if idx==0 else .75
            z23=np.zeros(23,np.float32);z8f=np.zeros(8,np.float32);z8i=np.zeros(8,np.int32);z8b=np.zeros(8,bool)
            z23i=np.zeros(23,np.int32);z23b=np.zeros(23,bool)
            w=dict(valid=np.asarray(True),unknown=np.asarray(0,np.int32),no_external=np.asarray(True),
                   joint_excess=np.asarray(0.,np.float32),joint_exc_vec=z23.copy(),
                   ground_gap=np.asarray(0.,np.float32),guard_gap=np.asarray(1.,np.float32),
                   force_excess=np.asarray(0.,np.float32),command_excess=np.asarray(0.,np.float32),
                   root_speed=np.asarray(0.,np.float32),root_height=np.asarray(q[2],np.float32),
                   head=np.array([.1,.1 if idx==0 else 1.2],np.float32),up=np.asarray(.1 if idx==0 else 1.,np.float32),
                   foot_load=np.array([0.,0.],np.float32),other_load=np.asarray(100. if idx==0 else 0.,np.float32),
                   ground_load=np.asarray(100.,np.float32),bw=np.asarray(327.,np.float32),com_z=np.asarray(q[2],np.float32))
            z_rew={k:np.asarray(0.,np.float32) for k in b.tr.HUMANUP_M1_WEIGHTS}
            ms_d=dict(ep_seen_gt6=z8b.copy(),ep_res3_consec=z8i.copy(),ep_resolved_3mm=z8b.copy(),
                      ep_returned_6mm=z8b.copy(),ep_gt6_consec=z8i.copy(),ep_gt6_max_consec=z8i.copy(),
                      c_gt3_subs=z8i.copy(),c_gt6_subs=z8i.copy(),c_pos_act_subs=z8i.copy(),c_pos_brk_subs=z8i.copy(),
                      c_sep_gt6_subs=z8i.copy(),c_app_gt6_subs=z8i.copy(),c_peak_depth=z8f.copy(),
                      c_norm_max=z8f.copy(),c_dist_err_max=z8f.copy(),c_active_any=z8b.copy(),c_loaded_any=z8b.copy(),
                      c_cert_sep_any=z8b.copy(),c_cert_app_any=z8b.copy(),ep_dist=np.ones(8,np.float32),
                      ep_analytic=np.ones(8,np.float32),ep_im=z8f.copy(),ep_normal=z8f.copy(),ep_rel_vn=z8f.copy())
            jn_d=dict(ep_seen_strict=z23b.copy(),ep_returned_env=z23b.copy(),c_exc_lo_max=z23.copy(),
                      c_exc_hi_max=z23.copy(),c_soft_hit=z23b.copy(),c_strict_hit=z23b.copy(),c_hard_hit=z23b.copy(),
                      c_strict_subs=z23i.copy(),c_restoring=z23b.copy(),c_wrong_sign=z23b.copy(),
                      c_outward=z23b.copy(),c_inward=z23b.copy(),c_active_row=z23b.copy(),
                      ep_jlim_f=z23.copy(),ep_other_cf=z23.copy(),ep_qfrc_c=z23.copy(),ep_qacc=z23.copy())
            info=dict(steps=np.asarray(0,np.int32),truncation=np.asarray(0.,np.float32),
                m1_tick=np.asarray(0,np.int32),m1_index=np.asarray(idx,np.int32),
                m1_regularization=np.asarray(1.,np.float32),m1_substeps=np.asarray(0,np.int32),
                m1_physical_fault=np.asarray(False),m1_source_fault=np.asarray(False),
                m1_chatter_peak=np.asarray(0,np.int32),m1_last_torque=z23.copy(),m1_target=z23.copy(),
                m1_source_target=z23.copy(),m1_target_clamp=z23.copy(),
                m1_tech_fault=np.asarray(False),m1_gross_fault=np.asarray(False),
                m1_gross_ground_fault=np.asarray(False),m1_gross_self_fault=np.asarray(False),
                m1_hard_joint_fault=np.asarray(False),m1_hard_severe_root_fault=np.asarray(False),
                m1_shadow_pen_3mm=np.asarray(False),m1_shadow_self_3mm=np.asarray(False),
                m1_shadow_self_6mm=np.asarray(False),m1_shadow_chatter=np.asarray(False),
                m1_ordinary_reward_called=np.asarray(False),m1_ordinary_reward_delivered=np.asarray(False),
                m1_emergency_penalty_applied=np.asarray(False),m1_mapped_self_gap=np.asarray(1.,np.float32),
                m1_work_signed=z23.copy(),m1_work_pos=z23.copy(),m1_work_abs=z23.copy(),
                m1_raw_reward=z_rew,m1_weighted_reward=z_rew,m1_witness=w,m1_hf5_ms=ms_d,m1_hf5_jnt=jn_d)
            return _S(_D(q,np.zeros(29,np.float32),z23.copy(),np.asarray(0.,np.float32)),
                      np.zeros(868,np.float32),np.asarray(0.,np.float32),np.asarray(0.,np.float32),info)
        f_t,s_t=_mk_tpl(0),_mk_tpl(4)
        params=b.rt.humanup_m1_rma_init(jax,np,np.array([0,b.rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED],np.uint32))
        call_t=[0]
        def _step_pop(st,a_env):
            t=call_t[0];call_t[0]+=1;n=len(st.done)
            ticks=st.info['m1_tick']+1;sub=np.full(n,20,np.int32)
            phys=np.zeros(n,bool);src=np.zeros(n,bool);gross=np.zeros(n,bool);gj=np.zeros(n,bool);gg=np.zeros(n,bool)
            ord_b=np.ones(n,bool);emg_b=np.zeros(n,bool);shs6=np.zeros(n,bool);rew=np.full(n,.2,np.float32)
            w={k:np.array(v,copy=True) for k,v in st.info['m1_witness'].items()}
            ms={k:np.array(v,copy=True) for k,v in st.info['m1_hf5_ms'].items()}
            jn={k:np.array(v,copy=True) for k,v in st.info['m1_hf5_jnt'].items()}
            # Reset per-control fields
            for k in ('c_gt3_subs','c_gt6_subs','c_pos_act_subs','c_pos_brk_subs','c_sep_gt6_subs','c_app_gt6_subs'):ms[k][:]=0
            for k in ('c_peak_depth','c_norm_max','c_dist_err_max'):ms[k][:]=0.
            for k in ('c_exc_lo_max','c_exc_hi_max'):jn[k][:]=0.
            for k in ('c_soft_hit','c_strict_hit','c_hard_hit','c_restoring','c_wrong_sign','c_outward','c_inward','c_active_row'):jn[k][:]=False
            if t==0:
                # Lane 0: >6mm self resolved in same ep + positive-gap braking
                shs6[0]=True;ms['ep_seen_gt6'][0,0]=True;ms['ep_resolved_3mm'][0,0]=True;ms['ep_returned_6mm'][0,0]=True
                ms['c_gt6_subs'][0,0]=4;ms['ep_gt6_max_consec'][0,0]=4;ms['c_peak_depth'][0,0]=.0072
                ms['c_pos_act_subs'][0,0]=3;ms['c_pos_brk_subs'][0,0]=2
                # Lane 1: >6mm self + hard joint abort on joint 14 -> censored_term=True, CENSORED_UNKNOWN!
                shs6[1]=True;ms['ep_seen_gt6'][1,1]=True;ms['c_gt6_subs'][1,1]=5;ms['c_peak_depth'][1,1]=.0085
                sub[1]=6;phys[1]=True;gross[1]=True;gj[1]=True;ord_b[1]=False;emg_b[1]=True;rew[1]=-10.
                jn['c_hard_hit'][1,14]=True;jn['c_strict_hit'][1,14]=True;jn['c_exc_hi_max'][1,14]=.022;w['joint_excess'][1]=.022;w['joint_exc_vec'][1,14]=.022
                jn['c_restoring'][1,14]=True;jn['ep_jlim_f'][1,14]=-15.
                # Lane 2: >6mm self unresolved at rollout end -> censored_rollout_end=True!
                shs6[2]=True;ms['ep_seen_gt6'][2,2]=True;ms['c_gt6_subs'][2,2]=10;ms['c_peak_depth'][2,2]=.0091
            elif t==1:
                # Lane 1 post-reset (ep2!): MUST NOT contaminate ep1_track even if resolved now!
                ms['ep_resolved_3mm'][1,1]=True
            return _S(st.data,st.obs,rew,(phys|src).astype(np.float32),{**st.info,
                'steps':ticks,'truncation':np.zeros(n,np.float32),'m1_tick':ticks,'m1_substeps':sub,
                'm1_physical_fault':phys,'m1_source_fault':src,'m1_gross_fault':gross,
                'm1_gross_ground_fault':gg,'m1_hard_joint_fault':gj,'m1_shadow_self_6mm':shs6,
                'm1_ordinary_reward_called':ord_b,'m1_ordinary_reward_delivered':ord_b,
                'm1_emergency_penalty_applied':emg_b,'m1_witness':w,'m1_hf5_ms':ms,'m1_hf5_jnt':jn})
        out_p=b.rt.humanup_m1_stage1_hf5_pop_probe(
            jax,np,SimpleNamespace(step=_step_pop),f_t,s_t,params,np.zeros(868,np.float32),np.ones(868,np.float32),
            gates,n_fallen=6,n_standing=2,rollout_len=2,seed=11,joints=joints,run_pure_grad_check=False,
            hf5_self_shadow_only=True,limits=lim,caps=np.full(23,50.),joint_abort_vec=eps)
        self.assertFalse(out_p['collector_technical_fault'])
        sf_t=out_p['self_contact_telemetry']['fallen']
        self.assertEqual(sf_t['ep1_lanes_any_gt6'],3)
        self.assertEqual(sf_t['ep1_lanes_resolved_3mm'],1)  # lane 1 post-reset MUST NOT count as resolved!
        self.assertEqual(sf_t['ep1_lanes_censored_term'],1)
        self.assertEqual(sf_t['ep1_lanes_censored_rollout_end'],1)
        self.assertEqual(sf_t['pos_gap_braking_status'],'OBSERVED')
        self.assertEqual(out_p['self_contact_telemetry']['standing']['pos_gap_braking_status'],'UNOBSERVED')
        jf_t=out_p['joint_limit_telemetry']['fallen']
        self.assertEqual(jf_t['ep1_lanes_hard_eps'],1)
        self.assertEqual(jf_t['per_joint'][14]['ep1_cooccur_hard_with_shadow_self6'],1)
        self.assertEqual(jf_t['representative_events'][0]['post_abort_motion'],'CENSORED_UNKNOWN')

    def test_hf5_final_scorer_population_rule_flags_dhe6ftpd_archive_and_immutability(self):
        p1_ok=dict(screen=dict(tech_ok=True,foot_admitted_count=5,admit_phase2=False))
        def _make_p2(*,f_med=32.,f_s32=.85,s_s32=.70,f_term=300,f_gross=300,s_term=200,s_gross=200,
                     f_gs=0,s_gs=0,m_d3=1050,e_d3=210,tech=False,grad_exec=True,
                     max_self_d=9.5,max_self_err=.3,gt6_l=50,res3_l=40,sep6=200,app6=80):
            return dict(
                collector_technical_fault=tech,gae_finite=True,privileged_mode_forward_finite=True,
                direct_gaussian_parity=dict(logp_max_abs_err=0.,ratio_max_abs_err=0.,same_actor_kl_err=0.,entropy_err=0.),
                pure_grad_check=dict(executed=grad_exec,adam_updates=0,history_dagger_updates=0,
                    ppo_grad_finite=True,history_grad_finite=True,ppo_loss_parity_vs_full_mb=0.,history_loss_parity_vs_full_mb=0.),
                disposable_normalizer_reference=dict(obs_finite=True),
                optimizer_updates=0,normalizer_updates=0,post_norm_count=0.,
                fallen=dict(lanes=6554,ep1_nf_median=f_med,ep1_survive_32_rate=f_s32,ep1_terminated_non_tech=f_term,
                            ep1_gross_terminations=f_gross,ep1_gross_share_of_terminations=(f_gross/max(f_term,1)),
                            ep1_gross_rate_of_population=(f_gross/6554.),
                            ep1_reasons=dict(gross_self=f_gs),
                            all_controls=dict(dispatched=209728,ordinary_reward_calls=209428,gross_self=f_gs,gross_fault_rate_per_control=f_gross/209728.),
                            mechanical_milestones=dict(source_learning_valid=dict(m_any_lanes=2200,m_dwell3_lanes=m_d3,e_any_lanes=500,e_dwell3_lanes=e_d3))),
                standing=dict(lanes=1638,ep1_nf_median=32.,ep1_survive_32_rate=s_s32,ep1_terminated_non_tech=s_term,
                              ep1_gross_terminations=s_gross,ep1_gross_share_of_terminations=(s_gross/max(s_term,1)),
                              ep1_gross_rate_of_population=(s_gross/1638.),
                              ep1_reasons=dict(gross_self=s_gs),
                              all_controls=dict(dispatched=52416,ordinary_reward_calls=52216,gross_self=s_gs,gross_fault_rate_per_control=s_gross/52416.)),
                self_contact_telemetry=dict(
                    fallen=dict(ep1_max_depth_mm=max_self_d,ep1_max_dist_vs_analytic_err_mm=max_self_err,
                                ep1_lanes_any_gt6=gt6_l,ep1_lanes_resolved_3mm=res3_l,ep1_gt6_sep_substeps=sep6,ep1_gt6_app_substeps=app6),
                    standing=dict(ep1_max_depth_mm=4.0,ep1_max_dist_vs_analytic_err_mm=.1,
                                  ep1_lanes_any_gt6=0,ep1_lanes_resolved_3mm=0,ep1_gt6_sep_substeps=0,ep1_gt6_app_substeps=0)))
        sc_go=b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2())
        self.assertEqual(sc_go['status'],'GO_REVIEW_HF5_PPO')
        self.assertFalse(sc_go['training_authorized']);self.assertFalse(sc_go['scientific_recovery'])
        self.assertEqual(sc_go['legacy_conditional_scorer_comparison']['status'],'HOLD_HARD_FAULT_DOMINATED')
        self.assertEqual(sc_go['material_review_flags'],{})
        sc_fl=b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(f_s32=.50,s_s32=.30,m_d3=700,e_d3=100,max_self_err=2.5))
        self.assertEqual(sc_fl['status'],'GO_REVIEW_HF5_PPO')
        for fk in ('fallen_survive32_drop_gt_5pp','standing_survive32_drop_gt_5pp',
                   'fallen_m_dwell3_rel_loss_gt_20pct','fallen_e_dwell3_rel_loss_gt_20pct',
                   'self_dist_vs_analytic_err_gt_2mm'):
            self.assertIn(fk,sc_fl['material_review_flags'])
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(f_term=3400,f_gross=3300))['status'],'HOLD_HARD_FAULT_DOMINATED')
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(s_term=900,s_gross=850))['status'],'HOLD_HARD_FAULT_DOMINATED')
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(m_d3=0,e_d3=0))['status'],'HOLD_MOTION_DISCOVERY')
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(max_self_d=30.,res3_l=0,sep6=10,app6=500))['status'],'HOLD_MOTION_DISCOVERY')
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(grad_exec=False))['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(),model_diff_verified=False)['status'],'HOLD_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_final_score(p1_ok,_make_p2(f_gs=1))['status'],'HOLD_TECHNICAL')

        p2_arc=os.environ.get('HUMANUP_M1_S1_HF5_P2_ARCHIVE')
        if p2_arc:
            ev2=b.humanup_m1_s1_hf5_p2_ref(
                p2_arc,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')
            self.assertEqual(ev2['official_status'],'HOLD_HARD_FAULT_DOMINATED')
            self.assertTrue(ev2['historical_hold_preserved_verbatim'])
            self.assertEqual(ev2['raw_verified_anchors']['fallen_survive32'],4069)
            self.assertEqual(ev2['raw_verified_anchors']['standing_survive32'],764)
            self.assertEqual(ev2['raw_verified_anchors']['fallen_m_dwell3'],988)
            self.assertEqual(ev2['raw_verified_anchors']['fallen_e_dwell3'],189)
            with tempfile.TemporaryDirectory() as tmp:
                bad=bytearray(Path(p2_arc).read_bytes());bad[-19]^=1
                bp=Path(tmp)/'bad_p2.tar.gz';bp.write_bytes(bad)
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_FINAL_P2_HASH'):
                    b.humanup_m1_s1_hf5_p2_ref(bp,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                        '7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075')


class HumanUPM1Stage1HF5PPOTest(unittest.TestCase):
    """Focused offline tests for P1 Stage I PPO on admitted HF5 (65OqyM9f, U8 max).
    Pure CPU/NumPy/mock only — ZERO native MuJoCo/MJX/JAX/GPU/optimizer lab runs.
    """

    def test_hf5_ppo_final_ref_archive_security_raw_counts_and_immutability(self):
        import io, tarfile
        from unittest import mock
        # Verify terrain_recovery.py blob remained completely unchanged from admitted HF5
        tr_blob=b.rt.git('hash-object','research/active_recovery/terrain_recovery.py')
        self.assertEqual(tr_blob,b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB)
        self.assertEqual(
            b.rt.receipt(b.rt.ROOT/'research/active_recovery/terrain_recovery.py')['sha256'],
            b.HUMANUP_M1_S1_HF5_FINAL_CHECK_SRC_SHAS['research/active_recovery/terrain_recovery.py'])
        fin_arc=(os.environ.get('HUMANUP_M1_S1_HF5_FINAL_ARCHIVE')
                 or os.environ.get('IARL_HUMANUP_M1_S1_HF5_FINAL_ARCHIVE'))
        if not fin_arc:
            self.skipTest('exact admitted HF5 final archive (65OqyM9f) required')
        src_sha='7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075'
        ev=b.humanup_m1_s1_hf5_final_ref(fin_arc,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,src_sha)
        self.assertEqual(ev['historical_status'],'GO_REVIEW_HF5_PPO')
        self.assertFalse(ev['historical_training_authorized'])
        self.assertFalse(ev['historical_scientific_recovery'])
        self.assertEqual(ev['plan_sha256'],b.HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST)
        self.assertEqual(ev['derived_model_sha256'],b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA)
        self.assertEqual(ev['raw_verified_counts']['fallen_ep1_reason'],{0:6158,1:0,2:165,3:0,4:231,5:0,6:0,7:0})
        self.assertEqual(ev['raw_verified_counts']['standing_ep1_reason'],{0:1149,1:191,2:1,3:0,4:297,5:0,6:0,7:0})
        self.assertEqual(ev['raw_verified_counts']['fallen_m_dwell3'],1159)
        self.assertEqual(ev['raw_verified_counts']['fallen_e_dwell3'],218)
        self.assertEqual(ev['historical_source_verified_via_git_show'],b.HUMANUP_M1_S1_HF5_FINAL_CHECK_SRC_SHAS)
        with tempfile.TemporaryDirectory() as tmp:
            bad=bytearray(Path(fin_arc).read_bytes());bad[-23]^=1
            bp=Path(tmp)/'bad_fin.tar.gz';bp.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_FIN_HASH'):
                b.humanup_m1_s1_hf5_final_ref(bp,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,src_sha)
            # Wrong size rejected before tar parse
            small=Path(tmp)/'small.tar.gz';small.write_bytes(b'1234')
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_FIN_FILE'):
                b.humanup_m1_s1_hf5_final_ref(small,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,src_sha)
            # Unsafe tar (path traversal / symlink) rejected if hash check patched
            buf=io.BytesIO()
            with tarfile.open(fileobj=buf,mode='w:gz') as tf:
                ti=tarfile.TarInfo('../evil.txt');ti.size=1;tf.addfile(ti,io.BytesIO(b'x'))
            raw_evil=buf.getvalue();ep=Path(tmp)/'evil.tar.gz';ep.write_bytes(raw_evil)
            with mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_SIZE',len(raw_evil)), \
                 mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_SHA',b.rt.sha(raw_evil)):
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_FIN_UNSAFE'):
                    b.humanup_m1_s1_hf5_final_ref(ep,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,src_sha)

    def test_hf5_ppo_dry_plan_zero_native_cli_fail_closed_and_launcher_contract(self):
        import io, json
        from unittest import mock
        sh=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        for tok in ('--run-plan','--run','--humanup-m1-s1-hf5-run-plan','--humanup-m1-s1-hf5-run',
                    'IARL_HUMANUP_M1_S1_HF5_FINAL_ARCHIVE','iarl_humanup_m1_s1_hf5_final_check_65OqyM9f.tar.gz',
                    'parent=31e605bd4407759f130ddd2111a33ebe2164306d',
                    'wall_limit=7200s','wall_limit=1800s',
                    'IARL_HUMANUP_M1_HF5_RUN_PLAN_ZERO_NATIVE=1','IARL_HUMANUP_M1_RUN_SHA256',
                    'iarl_humanup_m1_s1_hf5_ppo_run_$digest','training_metrics.json','eval_report.json',
                    'eval_trajectories.npz','COMPLETE_STATUS_MISMATCH','HOLD_EVAL_TECHNICAL',
                    'cp_u2_0064_524288.npz','cp_u2_0064_524288_collector.npz','cp_u2_receipt.json',
                    'cp_u4_0128_1048576.npz','cp_u4_0128_1048576_collector.npz','cp_u4_receipt.json',
                    'cp_u8_0256_2097152.npz','collector_state_resume.npz','cp_u8_receipt.json',
                    '64092e0e2dfd7cfb594907dae0b4254fe1821f97'):
            self.assertIn(tok,sh)
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_MODE'):
            b.humanup_m1_stage1_hf5_ppo([],mode='check')
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_USAGE'):
            b.humanup_m1_stage1_hf5_ppo(['a']*6,mode='run-plan')
        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_USAGE'):
            b.humanup_m1_stage1_hf5_ppo(['a']*7,mode='run')

        # Dry --run-plan must succeed with ZERO native import & --run wrong/stale digest rejects BEFORE native import!
        fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
        fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
        fake_head='31e605bd4407759f130ddd2111a33ebe2164306d'
        def _fake_git(*a):
            if a==('rev-parse','HEAD'):return fake_head
            if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
            if a[:2]==('status','--porcelain'):return ''
            if a==('hash-object','research/active_recovery/terrain_recovery.py'):
                return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
            raise AssertionError(f'unexpected git call {a}')
        def _fake_subproc_out(cmd,**kw):
            if 'rev-parse' in cmd:return (b.HUMANUP_COMMIT+'\n').encode()
            return b'{}'
        def _fake_subproc_run(cmd,**kw):
            return SimpleNamespace(returncode=0)
        buf=io.StringIO()
        fake_boot_rec=dict(
            historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
            verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
            historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
            active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
            parent_env_mutated=False,native_imported_in_verifier=False)
        with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
             mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
             mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
             mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
             mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
             mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final',historical_status='GO_REVIEW_HF5_PPO')), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
             mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
             mock.patch.object(b.rt,'git',side_effect=_fake_git), \
             mock.patch.object(b.subprocess,'check_output',side_effect=_fake_subproc_out), \
             mock.patch.object(b.subprocess,'run',side_effect=_fake_subproc_run), \
             mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                 'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                 'XLA_PYTHON_CLIENT_ALLOCATOR':'default'}), \
             mock.patch('sys.stdout',buf):
            b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin'],mode='run-plan')
            out=buf.getvalue()
            self.assertIn('IARL_HUMANUP_M1_HF5_RUN_PLAN_ZERO_NATIVE=1',out)
            lines=out.strip().splitlines()
            dig_line=[l for l in lines if l.startswith('IARL_HUMANUP_M1_RUN_SHA256=')][0]
            dig=dig_line.split('=',1)[1]
            self.assertEqual(len(dig),64)
            plan_obj=json.loads(lines[-1])
            self.assertEqual(plan_obj['run_name'],'P1 Stage I PPO — admitted HF5')
            self.assertEqual(plan_obj['budget']['max_unrolls'],8)
            self.assertEqual(plan_obj['budget']['max_transitions'],2097152)
            self.assertEqual(plan_obj['budget']['max_ppo_updates'],160)
            self.assertEqual(plan_obj['budget']['max_history_updates'],20)
            self.assertEqual(plan_obj['budget']['max_optimizer_updates'],180)
            self.assertEqual(plan_obj['budget']['max_rma_counter'],9)
            self.assertEqual(plan_obj['budget']['durable_checkpoints_unrolls'],[2,4,8])
            self.assertFalse(plan_obj['policy_contract']['freeze_normalizer'])
            self.assertEqual(plan_obj['policy_contract']['opt_seed'],2602423)
            self.assertEqual(plan_obj['prior_consumed_ppo_hold']['sha256'],b.HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_SHA)
            self.assertEqual(plan_obj['prior_consumed_ppo_hold']['optimizer_updates'],0)
            self.assertNotIn('floor_residual_allowance',plan_obj)
            self.assertNotIn('prior_consumed_u9_hold',plan_obj)
            self.assertTrue(plan_obj['prospective_monitor']['full20_gross_emergency_permitted'])
            self.assertEqual(plan_obj['eval_contract']['eval_trace_file'],'eval_trajectories.npz')
            self.assertEqual(plan_obj['eval_contract']['eval_technical_fault_status'],'HOLD_EVAL_TECHNICAL')
            self.assertEqual(plan_obj['resume_contract']['resume_fidelity'],'PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART')
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin','0'*64],mode='run')
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin',b.HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST],mode='run')

            # Extension dry plans preserve the global iteration schedule, including U10/U24/U25 reviewed HOLD & U21..U121.
            sched_cases=[(10,16,[12,16],'REVIEWED_HOLD_COMMITTED_PREFIX'),
                         (24,32,[28,32],'REVIEWED_HOLD_SCHEDULED_CP_PREFIX'),
                         (25,32,[28,32],'REVIEWED_HOLD_ROLLING_PREFIX')]+[
                (s,e,[(s+e)//2,e],'COMPLETE_SCHEDULE_ENDPOINT')
                for s,e in zip((8,16,32,48,64,80,96,112),(16,32,48,64,80,96,112,128))]
            for start,end,exp_cps,rkind in sched_cases:
                ev=dict(state=dict(unroll=start),param_sha256='1'*64,resume_kind=rkind)
                with mock.patch.object(b,'humanup_m1_hf5_extend_resume_ref',return_value=ev):
                    buf.seek(0);buf.truncate(0)
                    ext_args=['r3','r2','.','r5','p1','p2','fin','archive','a'*64]
                    b.humanup_m1_stage1_hf5_ppo(ext_args,mode='extend-plan')
                    ep=json.loads(buf.getvalue().strip().splitlines()[-1])
                    budget=ep['budget']
                    self.assertEqual(ep['extension_cap_unroll'],128)
                    self.assertEqual(ep['continuation_from_unroll'],start)
                    fra=ep['floor_residual_allowance']
                    self.assertEqual(fra['enabled'],True)
                    self.assertEqual(fra['scope'],'HF5_EXTEND_ONLY_SHALLOW_FLOOR_ZERO_LOAD_SEP_AND_APP_SCALED_FP32')
                    self.assertAlmostEqual(fra['residual_floor'],1e-4,places=10)
                    self.assertAlmostEqual(fra['residual_cap'],5e-4,places=10)
                    self.assertAlmostEqual(fra['scale_coef'],4e-6,places=10)
                    self.assertEqual(fra['directions'],['separating_ge0','approaching_lt0'])
                    self.assertTrue(fra['exact_lf0_proof_unchanged'])
                    self.assertTrue(fra['telemetry_required'])
                    self.assertEqual(ep['prior_consumed_u9_hold']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_SHA)
                    self.assertEqual(ep['prior_consumed_u9_hold']['plan_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_DIGEST)
                    self.assertEqual(ep['prior_consumed_u9_hold']['unroll'],9)
                    self.assertEqual(ep['prior_consumed_u9_hold']['technical_rows'],2)
                    self.assertEqual(ep['prior_consumed_u9_hold']['optimizer_updates'],0)
                    self.assertEqual(ep['prior_consumed_u11_hold']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U10_SHA)
                    self.assertEqual(ep['prior_consumed_u11_hold']['plan_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U10_PLAN)
                    self.assertEqual(ep['prior_consumed_u11_hold']['committed_prefix_unroll'],10)
                    self.assertEqual(ep['prior_consumed_u11_hold']['rejected_unroll'],11)
                    self.assertEqual(ep['prior_consumed_u11_hold']['technical_rows'],1)
                    self.assertEqual(ep['prior_consumed_u11_hold']['rejected_u11_optimizer_updates'],0)
                    self.assertEqual(budget['start_unroll'],start)
                    self.assertEqual(budget['max_unrolls'],end)
                    self.assertEqual(budget['run_max_unrolls'],end-start)
                    self.assertEqual(budget['max_transitions'],end*8192*32)
                    self.assertEqual(budget['run_max_new_transitions'],(end-start)*8192*32)
                    self.assertEqual(budget['run_max_new_ppo_updates'],20*(end-start))
                    self.assertEqual(budget['max_history_updates'],20*((end+19)//20))
                    self.assertEqual(budget['run_max_new_history_updates'],20*((end+19)//20-(start+19)//20))
                    self.assertEqual(budget['max_rma_counter'],end+(end+19)//20)
                    self.assertEqual(budget['expected_normalizer_update_steps'],1+32*end)
                    self.assertEqual(budget['durable_checkpoints_unrolls'],exp_cps)
                    self.assertEqual(ep['policy_contract']['history_actor_global_iterations'],[u for u in range(start,end) if u%20==0])
                    self.assertFalse(budget['auto_extend_past_block'])
                    with mock.patch.object(b,'humanup_m1_hf5_extend_resume_ref',return_value=(ev,{}, {},[])):
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+['0'*64],mode='extend-run')
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_DIGEST],mode='extend-run')
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_S1_HF5_EXTEND_U10_PLAN],mode='extend-run')
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_DIGEST],mode='extend-run')
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_S1_HF5_EXTEND_U24_PLAN],mode='extend-run')
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_DIGEST],mode='extend-run')
                        with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                            b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_S1_HF5_EXTEND_U25_PLAN],mode='extend-run')
                    self.assertAlmostEqual(fra['max_depth_m'],0.008,places=9)
                    self.assertTrue(fra['analytic_gap_envelope_checked'])
                    self.assertTrue(fra['exact_negative_all_rows_within_tau_required'])
                    self.assertEqual(ep['prior_consumed_u26_floor_depth_hold']['plan_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U25_PLAN)
                    self.assertEqual(ep['prior_consumed_u24_boot_env_hold']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_SHA)
                    self.assertEqual(ep['prior_consumed_u24_boot_env_hold']['plan_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_DIGEST)
                    self.assertEqual(ep['bootstrap_projection_contract']['verified_via'],'HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION')
                    self.assertFalse(ep['bootstrap_projection_contract']['parent_env_mutated'])
                    self.assertFalse(ep['bootstrap_projection_contract']['native_imported_in_verifier'])
                    self.assertTrue(ep['exact_revalidation']['enabled'])
                    self.assertEqual(ep['exact_revalidation']['mode'],'PROVISIONAL_DEVICE_HOST_EXACT_DYADIC_FP32')
                    self.assertEqual(ep['exact_revalidation']['global_slot_cap'],64)
                    self.assertEqual(ep['prior_consumed_u11_b_hold']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_SHA)
                    self.assertEqual(ep['prior_consumed_u11_b_hold']['plan_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_DIGEST)
                    ac=ep['allocator_contract']
                    self.assertEqual((ac['preallocate'],ac['mem_fraction'],ac['allocator'],ac['startup_reserve_mib']),
                                     (True,0.85,'default',256))
                    self.assertEqual(ep['rolling_checkpoint_contract']['max_non_scheduled_retained'],1)
                    self.assertEqual(ep['prior_consumed_u26_oom_hold']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U24_SHA)
                    self.assertEqual(ep['prior_consumed_u26_oom_hold']['plan_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U24_PLAN)
                    self.assertEqual(ep['prior_consumed_u26_oom_hold']['last_durable_checkpoint'],'U24')
                    self.assertEqual(ep['prior_consumed_u26_oom_hold']['lost_non_durable_unroll'],25)
                    self.assertEqual(ep['prior_consumed_u26_oom_hold']['incomplete_unroll'],26)

    def test_hf5_ppo_extend_schedule_and_normalizer_float32(self):
        exp_table={
            16:(4194304,320,20,17,513,4202497.0),
            32:(8388608,640,40,34,1025,8396801.0),
            48:(12582912,960,60,51,1537,12591105.0),
            64:(16777216,1280,80,68,2049,16785408.0),
            80:(20971520,1600,80,84,2561,20979712.0),
            96:(25165824,1920,100,101,3073,25174016.0),
            112:(29360128,2240,120,118,3585,29368320.0),
            128:(33554432,2560,140,135,4097,33562624.0),
        }
        for start,end in zip((8,16,32,48,64,80,96,112),(16,32,48,64,80,96,112,128)):
            self.assertEqual(b.humanup_m1_hf5_extension_schedule(start),(end,((start+end)//2,end)))
            tr_n=end*8192*32;ppo_u=20*end;hist_u=20*b.humanup_m1_hf5_history_calls(0,end)
            rma_c=end+b.humanup_m1_hf5_history_calls(0,end);norm_u=1+32*end
            norm_c=b.humanup_m1_hf5_norm_count(8192,32*end)
            self.assertEqual((tr_n,ppo_u,hist_u,rma_c,norm_u,norm_c),exp_table[end],f'endpoint U{end}')
        # Reviewed U10/U24/U25 HOLD schedules: fail-closed by default, explicitly allowed ONLY with allow_reviewed_hold=True
        for hu,exp_sc in ((10,(16,(12,16))),(24,(32,(28,32))),(25,(32,(28,32)))):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP'):
                b.humanup_m1_hf5_extension_schedule(hu)
            self.assertEqual(b.humanup_m1_hf5_extension_schedule(hu,allow_reviewed_hold=True),exp_sc)
        for bad in (0,4,9,11,12,23,26,127,128,144):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP'):
                b.humanup_m1_hf5_extension_schedule(bad,allow_reviewed_hold=True)
        self.assertEqual(b.humanup_m1_hf5_history_calls(0,128),7)
        self.assertEqual(b.humanup_m1_hf5_history_calls(8,16),0)
        self.assertEqual(b.humanup_m1_hf5_history_calls(10,16),0)
        self.assertEqual(b.humanup_m1_hf5_history_calls(16,32),1)
        self.assertEqual(b.humanup_m1_hf5_history_calls(24,32),0)
        self.assertEqual(b.humanup_m1_hf5_history_calls(25,32),0)
        self.assertEqual([u+1 for u in range(128) if u%20==0],[1,21,41,61,81,101,121])
        count=np.float32(1)
        for controls in range(4097):
            count=np.float32(count+np.float32(8192))
            self.assertEqual(float(count),b.humanup_m1_hf5_norm_count(8192,controls))
        self.assertEqual(float(count),33562624.0)

    def test_hf5_ppo_extend_real_u8_archive(self):
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz')]
        archive=next((Path(p) for p in cands if p and Path(p).is_file()),None)
        if archive is None:
            self.skipTest('Exact U8 archive unavailable')
        args=(archive,b.HUMANUP_M1_S1_HF5_EXTEND_U8_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertEqual(ev['state']['unroll'],8)
        self.assertEqual(ev['state']['standing_lanes'],456)
        self.assertEqual(ev['state']['normalizer_count'],2105345)
        self.assertEqual(len(lrn),104)
        self.assertEqual(len(col),79)
        self.assertEqual(col['obs_oldest_old_history'].shape,(8192,74))
        self.assertEqual([r['unroll'] for r in hist],[1,7,8])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(args[0],'0'*64,*args[2:])

    def test_hf5_ppo_per_event_self_contact_lifecycle_reopen_censor_pytree_and_passive(self):
        # Reuse existing real humanup_m1_native_environment mock builder (pair 0 rsum = 0.040m)
        hf5t=HumanUPM1Stage1HF5Test()
        phase={'ctrl':0}
        def _sep_fn(si):
            if phase['ctrl']==0:
                return 0.030 if si<=5 else 0.039 # 10mm (>6mm opens ev#1), then 1mm (3 consec <=3mm resolves ev#1!)
            if phase['ctrl']==1:
                return 0.004 # 36mm (>25mm AND 36/40=0.90 >= 0.85 -> reopens ev#2 & stays open!)
            return 0.045 # clean zero-overlap
        env=hf5t._build_hf5_mock_env(stage1_hf5=True,hf5_self_shadow_only=True,
            ground_z=.02,self_sep_fn=_sep_fn,self_active=True)
        st0=env.reset(np.array([0,1],np.uint32))
        ms0=st0.info['m1_hf5_ms']
        # Ctrl 0: opens event #1 at 10mm and resolves after >=3 consecutive valid <=3mm substeps
        phase['ctrl']=0
        st1=env.step(st0,np.zeros(23,np.float32))
        ms1=st1.info['m1_hf5_ms']
        # Strict reset/step PyTree key, shape, dtype parity for ALL m1_hf5_ms fields!
        self.assertEqual(set(ms0.keys()),set(ms1.keys()))
        for k in ms0:
            self.assertEqual(np.asarray(ms0[k]).shape,np.asarray(ms1[k]).shape,k)
            self.assertEqual(np.asarray(ms0[k]).dtype,np.asarray(ms1[k]).dtype,k)
        self.assertEqual(int(ms1['ev_opened_c'][0]),1)
        self.assertEqual(int(ms1['ev_closed_c'][0]),1)
        self.assertFalse(bool(ms1['ev_open'][0]))
        self.assertFalse(bool(ms1['ep_any_sev25'][0]))

        # Ctrl 1: reopens event #2 at 36mm (0.90*rsum) -> NOT masked by event #1!
        phase['ctrl']=1
        st2=env.step(st1,np.zeros(23,np.float32))
        ms2=st2.info['m1_hf5_ms']
        self.assertEqual(int(ms2['ev_opened_c'][0]),1)
        self.assertEqual(int(ms2['ev_closed_c'][0]),0)
        self.assertEqual(int(ms2['ev_sev25_opened_c'][0]),1)
        self.assertEqual(int(ms2['ev_sev25_closed_c'][0]),0)
        self.assertTrue(bool(ms2['ev_open'][0]))
        self.assertTrue(bool(ms2['ev_open_sev25'][0]))
        self.assertTrue(bool(ms2['ev_near_rsum_open'][0]))
        self.assertTrue(bool(ms2['ep_any_sev25'][0]))
        self.assertAlmostEqual(float(ms2['c_rsum_ratio_max'][0]),0.90,places=4)
        self.assertEqual(float(st2.done),0.0) # mapped self is shadow-only!

        # Passive non-interference: compare clean ctrl vs 36mm ctrl from identical st1 state
        phase['ctrl']=2
        st2_clean=env.step(st1,np.zeros(23,np.float32))
        np.testing.assert_array_equal(st2.obs,st2_clean.obs)
        self.assertEqual(float(st2.reward),float(st2_clean.reward))
        self.assertEqual(float(st2.done),float(st2_clean.done))
        self.assertEqual(int(st2.info['m1_substeps']),int(st2_clean.info['m1_substeps']))

        # Fresh reset zeroes ALL event state (zero cross-reset credit)
        st_rst=env.reset(np.array([0,2],np.uint32))
        self.assertFalse(bool(np.any(st_rst.info['m1_hf5_ms']['ev_open'])))
        self.assertFalse(bool(np.any(st_rst.info['m1_hf5_ms']['ep_any_sev25'])))

    def test_hf5_ppo_continuous_collector_two_unrolls_norm_gae_summarize_and_no_masking(self):
        from dataclasses import dataclass, replace as dc_replace
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap
        n_envs=6;n_fallen=4;T=3
        @dataclass
        class _Dat:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class _St:
            obs:object;data:object;info:object;reward:object=np.float32(0.);done:object=np.float32(0.)
            def replace(self,**kw):return dc_replace(self,**kw)
        def _mk_tpl(is_stand):
            rz=0.72 if is_stand else 0.20;hz=1.05 if is_stand else 0.25
            b8=np.zeros(8,bool);i8=np.zeros(8,np.int32);f8=np.zeros(8,np.float32)
            b23=np.zeros(23,bool);i23=np.zeros(23,np.int32);f23=np.zeros(23,np.float32)
            ms=dict(ep_seen_gt6=b8.copy(),ep_resolved_3mm=b8.copy(),ep_returned_6mm=b8.copy(),
                ep_gt6_consec=i8.copy(),ep_gt6_max_consec=i8.copy(),ep_peak_depth=f8.copy(),
                ep_dist=f8.copy(),ep_analytic=f8.copy(),ep_im=np.full(8,.001,np.float32),
                ep_normal=f8.copy(),ep_rel_vn=f8.copy(),
                c_gt3_subs=i8.copy(),c_gt6_subs=i8.copy(),c_pos_act_subs=i8.copy(),c_pos_brk_subs=i8.copy(),
                c_sep_gt6_subs=i8.copy(),c_app_gt6_subs=i8.copy(),c_peak_depth=f8.copy(),c_norm_max=f8.copy(),
                c_dist_err_max=f8.copy(),c_active_any=b8.copy(),c_loaded_any=b8.copy(),
                c_cert_sep_any=b8.copy(),c_cert_app_any=b8.copy(),
                ev_open=b8.copy(),ev_res3_consec=i8.copy(),ev_cur_peak=f8.copy(),ev_cur_dur=i8.copy(),
                ev_opened_c=i8.copy(),ev_closed_c=i8.copy(),ev_sev25_opened_c=i8.copy(),ev_sev25_closed_c=i8.copy(),
                ev_open_sev25=b8.copy(),ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy(),
                c_rsum_ratio_max=f8.copy())
            jn=dict(c_soft_hit=b23.copy(),c_strict_hit=b23.copy(),c_hard_hit=b23.copy(),
                c_strict_subs=i23.copy(),c_exc_lo_max=f23.copy(),c_exc_hi_max=f23.copy(),
                c_active_row=b23.copy(),c_restoring=b23.copy(),c_wrong_sign=b23.copy(),
                c_outward=b23.copy(),c_inward=b23.copy(),c_returned_env=b23.copy(),ep_returned_env=b23.copy(),
                ep_q=f23.copy(),ep_qd=f23.copy(),ep_qacc=f23.copy(),ep_jlim_f=f23.copy(),
                ep_other_cf=f23.copy(),ep_qfrc_c=f23.copy(),ep_tgt_pre=f23.copy(),ep_tgt_post=f23.copy(),
                ep_pre_tau=f23.copy())
            obs=np.full(868,0.2 if is_stand else -0.1,np.float32);obs[0]=rz
            rew_d={k:np.float32(0.) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
            data=_Dat(qpos=np.array([0.,0.,rz,1.,0.,0.,0.]+[0.]*23,np.float32),
                qvel=np.zeros(29,np.float32),ctrl=np.zeros(23,np.float32),time=np.float32(0.))
            info=dict(m1_index=np.int32(4 if is_stand else 0),m1_tick=np.int32(0),steps=np.int32(0),
                m1_regularization=np.float32(1.),m1_substeps=np.int32(20),m1_last_height=np.float32(hz),
                m1_last_torque=np.zeros(23,np.float32),m1_target_clamp=np.zeros(23,np.float32),
                m1_source_target=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                m1_work_signed=np.zeros(23,np.float32),m1_work_pos=np.zeros(23,np.float32),
                m1_work_abs=np.zeros(23,np.float32),m1_history=np.zeros((10,74),np.float32),
                m1_raw=np.zeros(23,np.float32),m1_clipped=np.zeros(23,np.float32),
                m1_last_qd=np.zeros(23,np.float32),m1_last_force=np.zeros(23,np.float32),
                m1_chatter_run=np.int32(0),m1_chatter=np.int32(0),m1_chatter_peak=np.int32(0),
                m1_fatal=np.bool_(False),m1_physical_fault=np.bool_(False),m1_tech_fault=np.bool_(False),
                m1_source_fault=np.bool_(False),m1_gross_fault=np.bool_(False),
                m1_gross_ground_fault=np.bool_(False),m1_gross_self_fault=np.bool_(False),
                m1_hard_joint_fault=np.bool_(False),m1_hard_severe_root_fault=np.bool_(False),
                m1_ordinary_reward_called=np.bool_(True),m1_emergency_penalty_applied=np.bool_(False),
                m1_shadow_pen_3mm=np.bool_(False),m1_shadow_self_3mm=np.bool_(False),
                m1_shadow_self_6mm=np.bool_(False),m1_shadow_chatter=np.bool_(False),
                m1_mapped_self_gap=np.float32(0.05),
                m1_raw_reward=rew_d,m1_weighted_reward=rew_d,
                m1_hf5_ms=ms,m1_hf5_jnt=jn,
                m1_witness=dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                    force_excess=np.float32(0.),command_excess=np.float32(0.),
                    foot_load=np.zeros(2,np.float32),other_load=np.float32(0.),bw=np.float32(300.),
                    joint_excess=np.float32(0.),joint_exc_vec=np.zeros(23,np.float32),
                    ground_pen=np.float32(0.05),ground_gap=np.float32(0.05),
                    guard_gap=np.float32(0.05),forbidden_gap=np.float32(0.),mapped_self_gap=np.float32(0.05),
                    root_height=np.float32(rz),root_speed=np.float32(0.),
                    head=np.array([0.,hz,0.],np.float32),up=np.float32(0.95 if is_stand else 0.10)),
                truncation=np.float32(0.),m1_up=np.float32(0.95 if is_stand else 0.10))
            return _St(obs,data,info)

        f_tpl=_mk_tpl(False);s_tpl=_mk_tpl(True)
        call_n={'t':0}
        class _Task:
            def step(self,st,act):
                t=call_n['t'];call_n['t']+=1
                n=st.obs.shape[0]
                qpos=st.data.qpos.copy();qpos[:,2]=np.where(st.info['m1_index']<4,0.25,0.72)
                qpos[1,2]=0.35
                data=_Dat(qpos=qpos,qvel=st.data.qvel.copy(),ctrl=act.copy(),time=st.data.time+np.float32(0.02))
                info={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in st.info.items()}
                info['m1_tick']=st.info['m1_tick']+1;info['steps']=st.info['steps']+1
                info['m1_last_height']=np.where(st.info['m1_index']<4,0.28,1.05).astype(np.float32)
                info['m1_last_height'][1]=0.40
                info['m1_substeps']=np.full(n,20,np.int32)
                info['m1_fatal']=np.zeros(n,bool);info['m1_physical_fault']=np.zeros(n,bool)
                info['m1_tech_fault']=np.zeros(n,bool);info['m1_gross_fault']=np.zeros(n,bool)
                info['m1_gross_ground_fault']=np.zeros(n,bool);info['m1_gross_self_fault']=np.zeros(n,bool)
                info['m1_hard_joint_fault']=np.zeros(n,bool);info['m1_hard_severe_root_fault']=np.zeros(n,bool)
                info['m1_ordinary_reward_called']=np.ones(n,bool)
                info['m1_emergency_penalty_applied']=np.zeros(n,bool)
                done=np.zeros(n,np.float32);rew=np.full(n,0.1,np.float32)
                if t==1:
                    # Partial emergency (substep 7, gross joint) on lane 2
                    info['m1_substeps'][2]=7;info['m1_fatal'][2]=True;info['m1_physical_fault'][2]=True
                    info['m1_gross_fault'][2]=True;info['m1_hard_joint_fault'][2]=True
                    info['m1_ordinary_reward_called'][2]=False;info['m1_emergency_penalty_applied'][2]=True
                    done[2]=1.0;rew[2]=-10.0
                if t==2:
                    # Legitimate substep-20 gross ground emergency on lane 3!
                    info['m1_substeps'][3]=20;info['m1_fatal'][3]=True;info['m1_physical_fault'][3]=True
                    info['m1_gross_fault'][3]=True;info['m1_gross_ground_fault'][3]=True
                    info['m1_ordinary_reward_called'][3]=False;info['m1_emergency_penalty_applied'][3]=True
                    done[3]=1.0;rew[3]=-10.0
                ord_b=info['m1_ordinary_reward_called']
                rew_w={k:np.zeros(n,np.float32) for k in st.info['m1_weighted_reward']}
                rew_w['orientation']=np.where(ord_b,rew,np.float32(0.))
                info['m1_weighted_reward']=rew_w
                info['m1_raw_reward']={k:v.copy() for k,v in rew_w.items()}
                info['m1_target_clamp']=np.zeros((n,23),np.float32)
                info['m1_target_clamp'][0,4]=0.05
                ms={k:v.copy() for k,v in st.info['m1_hf5_ms'].items()}
                ms['ev_opened_c'][:]=0;ms['ev_closed_c'][:]=0;ms['ev_sev25_opened_c'][:]=0;ms['ev_sev25_closed_c'][:]=0
                ms['c_peak_depth'][:]=0.;ms['c_rsum_ratio_max'][:]=0.
                if t==0:
                    ms['ev_opened_c'][0,0]=1;ms['ev_closed_c'][0,0]=1;ms['c_peak_depth'][0,0]=0.010
                    ms['ev_opened_c'][1,0]=1;ms['ev_sev25_opened_c'][1,0]=1
                    ms['ev_open'][1,0]=True;ms['ev_open_sev25'][1,0]=True;ms['ev_near_rsum_open'][1,0]=True
                    ms['ep_any_sev25'][1,0]=True;ms['c_peak_depth'][1,0]=0.036;ms['c_rsum_ratio_max'][1,0]=0.90
                    ms['ep_analytic'][1,0]=0.004 # endpoint gap differs from control-peak depth (different 1ms substeps!)
                else:
                    ms['c_peak_depth'][1,0]=0.036;ms['c_rsum_ratio_max'][1,0]=0.90;ms['ep_analytic'][1,0]=0.004
                info['m1_hf5_ms']=ms
                w={k:v.copy() for k,v in st.info['m1_witness'].items()}
                w['root_height']=qpos[:,2].astype(np.float32)
                w['head']=np.stack([np.zeros(n,np.float32),info['m1_last_height'],np.zeros(n,np.float32)],axis=-1)
                info['m1_witness']=w
                obs=st.obs.copy()+np.float32(0.01*(t+1))
                return st.replace(obs=obs,data=data,info=info,reward=rew,done=done)

        is_s=np.arange(n_envs)>=n_fallen
        init_env=jax.tree_util.tree_map(
            lambda f,s:np.where(is_s.reshape((n_envs,)+(1,)*f.ndim),
                np.broadcast_to(s[None],(n_envs,)+s.shape),
                np.broadcast_to(f[None],(n_envs,)+f.shape)),f_tpl,s_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':np.where(is_s,4,0).astype(np.int32)})
        nm,nv,nc=b.tr.humanup_m1_moments(jp,np.zeros(868,np.float32),np.ones(868,np.float32),np.float32(1.),init_env.obs)
        cstate=dict(env_state=init_env,obs_norm=b.tr.humanup_m1_normalize(jp,init_env.obs,nm,nv),
            norm_mean=nm,norm_var=nv,norm_count=nc,reg_scale=np.float32(1.),
            term_heights=np.zeros(n_envs,np.float32),control_counter=np.int32(0),
            episode_ticks=np.zeros(n_envs,np.int32),bilat_dwell=np.zeros(n_envs,np.int32),
            rng_key=np.array([0,42],np.uint32))
        params=b.rt.humanup_m1_rma_init(jax,jp,np.array([0,7],np.uint32))
        gates={**b.HUMANUP_M1_R2_GATES,'cap_vec':np.full(23,50.,np.float32)}
        collector=b.rt.humanup_m1_production_collector(
            jax,jp,_Task(),f_tpl,s_tpl,None,gates,num_envs=n_envs,rollout_len=T,
            direct_gaussian=True,stage1_hf5=True,freeze_normalizer=False,
            return_hf5_lane_trace=True,hf5_self_shadow_only=True,continuous_hf5_monitor=True)

        nc0=float(cstate['norm_count']);keys0=set(cstate.keys())
        op_s0=np.asarray(cstate['env_state'].info['m1_hf5_ms']['ev_open'],bool).copy()
        ops25_s0=np.asarray(cstate['env_state'].info['m1_hf5_ms']['ev_open_sev25'],bool).copy()
        cstate,r1,t1=collector(cstate,params,np.bool_(True))
        u_tr1=cstate.pop('u_track');cstate.pop('ep1_track',None)
        self.assertEqual(set(cstate.keys()),keys0)
        self.assertGreater(float(cstate['norm_count']),nc0)
        mu1,_,_,_=b.rt.humanup_m1_rma_apply(jax,jp,params,r1['obs'].reshape(-1,868),history=True)
        lp1,_=b.rt.humanup_m1_gaussian(jp,mu1,np.broadcast_to(params['std'],mu1.shape),r1['raw'].reshape(-1,23))
        self.assertLess(float(np.max(np.abs(lp1-r1['logp'].reshape(-1)))),1e-5)

        ret1,adv_n1,adv_r1=b.rt.humanup_m1_gae(jp,r1['reward'],r1['value'],r1['next_value'],r1['done'],r1['timeout'],np.ones((T,n_envs),bool))
        sum1=b.rt.humanup_m1_stage1_hf5_summarize_unroll(
            t1,u_tr1,cstate['env_state'],adv_r1,adv_n1,r1['reward'],1,1.0,
            reset_fallen_rz=0.20,reset_fallen_hz=0.25,
            open_start_8=op_s0,open_sev25_start_8=ops25_s0)
        self.assertFalse(sum1['technical_fault'])
        self.assertEqual(sum(sum1['row_conservation_violations'].values()),0)
        self.assertEqual(sum1['fallen']['at_risk_unique_lanes'],4)
        self.assertEqual(sum1['fallen']['gross_unique_lanes'],2)
        self.assertEqual(sum1['fallen']['gross_joint'],1)
        self.assertEqual(sum1['fallen']['gross_ground'],1)
        self.assertEqual(sum1['fallen']['full20_emergency'],1)
        self.assertEqual(sum1['fallen']['partial_emergency'],1)
        self.assertEqual(sum1['fallen']['full20_ordinary'],10)
        self.assertEqual(sum1['fallen']['gross_self'],0)
        self.assertEqual(len(sum1['fallen']['target_clamp_per_joint']['rate_per_joint_23']),23)
        self.assertGreater(sum1['fallen']['target_clamp_per_joint']['max_excess_rad_23'][4],0.04)
        self.assertIn('NOT_velocity',sum1['advantage_diagnostics']['m_hit_definition'])
        self.assertIn('adv_raw_nf_sev25_minus_clean',sum1['advantage_diagnostics'])
        # Monitor accepts U1 WITH legitimate substep-20 gross emergency!
        mon1=b.humanup_m1_stage1_hf5_ppo_monitor([sum1])
        self.assertEqual(mon1['status'],'CONTINUE')
        self.assertEqual(mon1['full20_emergency']['fallen'],1)
        sem1=sum1['self_event_monitor']
        self.assertTrue(sem1['ev_conservation_exact'])
        self.assertTrue(sem1['ev_sev25_conservation_exact'])
        self.assertEqual(sem1['total_ev_open_carry_in'],0)
        self.assertEqual(sem1['total_ev_opened'],2)
        self.assertEqual(sem1['total_ev_closed_3mm'],1)
        self.assertEqual(sem1['total_ev_open_at_unroll_end'],1)
        self.assertEqual(sem1['lanes_sev25_unresolved_term_or_end'],1)
        self.assertEqual(sem1['lanes_near_rsum_unresolved_term_or_end'],1)
        self.assertEqual(sem1['geometry_crossing_status'],'UNKNOWN_SCALAR_GAP_ONLY')
        self.assertTrue(len(sem1['time_aligned_witnesses'])>=1)
        w0=sem1['time_aligned_witnesses'][0]
        self.assertEqual(w0['lane_id'],1)
        self.assertAlmostEqual(w0['control_peak_rsum_ratio'],0.90,places=4)
        self.assertAlmostEqual(w0['control_peak_depth_mm'],36.0,places=2)
        self.assertAlmostEqual(w0['endpoint_analytic_gap_m'],0.004,places=5)
        self.assertEqual(w0['witness_temporality'],'CONTROL_PEAK_VS_ENDPOINT_SAME_LANE_PAIR_CONTROL_NOT_SAME_1MS')
        self.assertIn('not_global_all_pairs',w0['witness_pair_selection_note'])
        # Unroll 2 continues seamlessly without blanket reset & lane 1 carries open event into U2!
        nc1=float(cstate['norm_count'])
        op_s1=np.asarray(cstate['env_state'].info['m1_hf5_ms']['ev_open'],bool).copy()
        ops25_s1=np.asarray(cstate['env_state'].info['m1_hf5_ms']['ev_open_sev25'],bool).copy()
        cstate,r2,t2=collector(cstate,params,np.bool_(False))
        u_tr2=cstate.pop('u_track');cstate.pop('ep1_track',None)
        self.assertGreater(float(cstate['norm_count']),nc1)
        _,adv_n2,adv_r2=b.rt.humanup_m1_gae(jp,r2['reward'],r2['value'],r2['next_value'],r2['done'],r2['timeout'],np.ones((T,n_envs),bool))
        sum2=b.rt.humanup_m1_stage1_hf5_summarize_unroll(
            t2,u_tr2,cstate['env_state'],adv_r2,adv_n2,r2['reward'],2,1.0,
            reset_fallen_rz=0.20,reset_fallen_hz=0.25,
            open_start_8=op_s1,open_sev25_start_8=ops25_s1)
        self.assertEqual(sum2['self_event_monitor']['total_ev_open_carry_in'],1)
        self.assertTrue(sum2['self_event_monitor']['ev_conservation_exact'])
        self.assertTrue(sum2['self_event_monitor']['ev_sev25_conservation_exact'])
        self.assertEqual(sum2['self_event_monitor']['lanes_near_rsum_unresolved_term_or_end'],1)

    def test_hf5_ppo_prospective_monitor_all_predicates_and_no_single_event_false_stop(self):
        # 1) Direct per-row HF5 conservation guard tests (all Section 2 positive & negative cases)
        def _chk(**kw):
            n=1
            def _b(v):return np.array([v],bool)
            def _i(v):return np.array([v],np.int32)
            def _f(v):return np.array([v],np.float32)
            r_val=kw.get('reward',0.25)
            w_val=kw.get('wgt_sum',0.25 if kw.get('ord_b',True) else 0.0)
            raw_val=kw.get('raw_sum',w_val)
            return b.rt.humanup_m1_hf5_row_conservation_check(
                np,substeps=_i(kw.get('substeps',20)),tech_b=_b(kw.get('tech_b',False)),
                gross_b=_b(kw.get('gross_b',False)),phys_b=_b(kw.get('phys_b',False)),
                src_b=_b(kw.get('src_b',False)),fatal_b=_b(kw.get('fatal_b',False)),
                done_b=_b(kw.get('done_b',False)),timeout_b=_b(kw.get('timeout_b',False)),
                ord_b=_b(kw.get('ord_b',True)),emg_b=_b(kw.get('emg_b',False)),
                gross_self_b=_b(kw.get('gross_self_b',False)),
                reward=_f(r_val),raw_rew_dict=dict(orientation=_f(raw_val)),
                wgt_rew_dict=dict(orientation=_f(w_val)),hf5_self_shadow_only=True)
        # Positive valid rows: live ordinary, source fatal ordinary, timeout ordinary, partial gross, FULL20 GROSS!
        for pos in (
            dict(substeps=20,ord_b=True,emg_b=False,reward=0.25,wgt_sum=0.25),
            dict(substeps=20,src_b=True,fatal_b=True,done_b=True,ord_b=True,emg_b=False,reward=0.1,wgt_sum=0.1),
            dict(substeps=20,timeout_b=True,done_b=True,ord_b=True,emg_b=False,reward=0.3,wgt_sum=0.3),
            dict(substeps=9,gross_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=False,emg_b=True,reward=-10.0,wgt_sum=0.0),
            dict(substeps=20,gross_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=False,emg_b=True,reward=-10.0,wgt_sum=0.0)):
            ok,viols=_chk(**pos)
            self.assertTrue(bool(ok[0]),f'Expected valid row {pos}, got {[k for k,v in viols.items() if v[0]]}')
        # Negative invalid rows (must fail-closed with exact predicate!)
        for neg,exp_k in (
            (dict(substeps=20,ord_b=False,emg_b=False,reward=0.0,wgt_sum=0.0),'ord_iff_full20_nogross_bad'),
            (dict(substeps=20,gross_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=True,emg_b=True,reward=-10.0,wgt_sum=0.0),'ord_emg_mut_excl_bad'),
            (dict(substeps=8,gross_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=False,emg_b=True,reward=-9.0,wgt_sum=0.0),'reward_value_conservation_bad'),
            (dict(substeps=20,gross_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=False,emg_b=True,reward=-10.0,wgt_sum=0.2),'reward_value_conservation_bad'),
            (dict(substeps=20,ord_b=True,emg_b=False,reward=0.5,wgt_sum=0.25),'reward_value_conservation_bad'),
            (dict(substeps=10,ord_b=True,emg_b=False,reward=0.2,wgt_sum=0.2),'partial_without_gross_bad'),
            (dict(substeps=20,gross_b=True,gross_self_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=False,emg_b=True,reward=-10.0,wgt_sum=0.0),'stray_gross_self_bad'),
            (dict(substeps=20,tech_b=True,phys_b=True,fatal_b=True,done_b=True,ord_b=False,emg_b=False,reward=0.0,wgt_sum=0.0),'cat_a_tech_fault'),
            (dict(substeps=20,src_b=True,fatal_b=True,timeout_b=True,done_b=True,ord_b=True,emg_b=False,reward=0.1,wgt_sum=0.1),'timeout_semantics_bad')):
            ok,viols=_chk(**neg)
            self.assertFalse(bool(ok[0]),f'Expected invalid row for {exp_k}')
            self.assertTrue(bool(viols[exp_k][0]),f'Expected predicate {exp_k}, got {[k for k,v in viols.items() if v[0]]}')

        # 2) Prospective aggregate monitor tests + replay of EXACT qrbvbQwo & 65OqyM9f aggregates!
        def _mk_u(u,*,tech=False,gs=0,ord_ok=True,nr=4,s25_unres=6,closed=500,
                  adv_diff=0.0,e_d3=20,e_s25_frac=0.1,m_d3=100,f_gr_rate=0.06,s_gr_rate=0.18,f_surv=0.90,
                  f_f20_emg=0,row_viol=None):
            f_ord=(100-f_f20_emg) if ord_ok else 99
            f_emg=5+f_f20_emg
            return dict(
                unroll=u,technical_fault=tech,row_conservation_violations=(row_viol or {}),
                fallen=dict(gross_self=gs,dispatched=105,ordinary_reward_calls=f_ord,full20=100,
                    emergency_penalty_calls=f_emg,gross_fault=f_emg,partial=5,
                    rew_emergency_total=-10.0*f_emg,gross_rate_of_at_risk_lanes=f_gr_rate,
                    unroll_survive_all_steps_rate=f_surv,
                    milestones=dict(m_dwell3_lanes=m_d3,e_dwell3_lanes=e_d3,e_dwell3_with_sev25_frac=e_s25_frac)),
                standing=dict(gross_self=0,dispatched=52,ordinary_reward_calls=50,full20=50,
                    emergency_penalty_calls=2,gross_fault=2,partial=2,
                    rew_emergency_total=-20.0,gross_rate_of_at_risk_lanes=s_gr_rate),
                advantage_diagnostics=dict(adv_raw_sev25_minus_clean=adv_diff),
                self_event_monitor=dict(
                    total_ev_closed_3mm=closed,lanes_sev25_any=max(s25_unres,10),
                    lanes_sev25_unresolved_term_or_end=s25_unres,
                    lanes_near_rsum_unresolved_term_or_end=nr,
                    time_aligned_witnesses=[dict(lane_id=1,rsum_ratio=0.92,geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY')]))
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,tech=True)])['status'],'HOLD_PPO_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,gs=1)])['status'],'HOLD_PPO_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,ord_ok=False)])['status'],'HOLD_PPO_TECHNICAL')
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,row_viol={'reward_value_conservation_bad':1})])['status'],'HOLD_PPO_TECHNICAL')
        # Valid full20 gross emergencies MUST CONTINUE!
        m_f20g=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,f_f20_emg=3)])
        self.assertEqual(m_f20g['status'],'CONTINUE')
        self.assertEqual(m_f20g['full20_emergency']['fallen'],3)
        # Replay exact failed qrbvbQwo U1 aggregates (36 fallen + 16 standing = 52 full20 gross) -> CONTINUE + 3 self flags!
        qrb_u1=dict(
            unroll=1,technical_fault=False,row_conservation_violations={},
            fallen=dict(dispatched=211584,full20=211238,partial=346,ordinary_reward_calls=211202,
                emergency_penalty_calls=382,gross_fault=382,gross_self=0,rew_emergency_total=-3820.0,
                gross_rate_of_at_risk_lanes=382/6554,unroll_survive_all_steps_rate=0.94,
                milestones=dict(m_dwell3_lanes=1159,e_dwell3_lanes=216,e_dwell3_with_sev25_frac=2/216)),
            standing=dict(dispatched=50560,full20=50275,partial=285,ordinary_reward_calls=50259,
                emergency_penalty_calls=301,gross_fault=301,gross_self=0,rew_emergency_total=-3010.0,
                gross_rate_of_at_risk_lanes=301/1638),
            advantage_diagnostics=dict(adv_raw_sev25_minus_clean=-0.03785),
            self_event_monitor=dict(lanes_sev25_any=142,lanes_sev25_unresolved_term_or_end=19,
                lanes_near_rsum_unresolved_term_or_end=2,time_aligned_witnesses=[]))
        m_qrb=b.humanup_m1_stage1_hf5_ppo_monitor([qrb_u1])
        self.assertEqual(m_qrb['status'],'CONTINUE')
        self.assertEqual(m_qrb['full20_emergency'],dict(fallen=36,standing=16))
        self.assertEqual(set(m_qrb['review_flags']),{'SEV25_OVERLAP_PRESENT','SEV25_UNRESOLVED_PRESENT','NEAR_RSUM_UNRESOLVED_PRESENT'})
        # Replay admitted 65OqyM9f full20 gross pattern (28 fallen + 21 standing = 49) -> CONTINUE!
        adm_u1=dict(qrb_u1,
            fallen={**qrb_u1['fallen'],'dispatched':209728,'full20':209400,'partial':328,'ordinary_reward_calls':209372,
                    'emergency_penalty_calls':356,'gross_fault':356,'rew_emergency_total':-3560.0},
            standing={**qrb_u1['standing'],'dispatched':52416,'full20':52150,'partial':266,'ordinary_reward_calls':52129,
                      'emergency_penalty_calls':287,'gross_fault':287,'rew_emergency_total':-2870.0})
        m_adm=b.humanup_m1_stage1_hf5_ppo_monitor([adm_u1])
        self.assertEqual(m_adm['status'],'CONTINUE')
        self.assertEqual(m_adm['full20_emergency'],dict(fallen=28,standing=21))
        # Genuine malformed emergency penalty sum -> HOLD_PPO_TECHNICAL!
        bad_qrb=dict(qrb_u1,fallen={**qrb_u1['fallen'],'rew_emergency_total':-3810.0})
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([bad_qrb])['status'],'HOLD_PPO_TECHNICAL')
        # Preserved prospective scientific review predicates:
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,nr=4,adv_diff=0.5)])['status'],'CONTINUE')
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,nr=4),_mk_u(2,nr=25,adv_diff=0.4)])['status'],'CONTINUE')
        m_sc=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,nr=4,closed=5000),_mk_u(2,nr=25,adv_diff=0.35,closed=5000),_mk_u(3,nr=40,adv_diff=0.45,closed=5000)])
        self.assertEqual(m_sc['status'],'HOLD_REVIEW_SELF_CONTACT')
        self.assertTrue(m_sc['stop_before_sgd'])
        self.assertEqual(m_sc['geometry_crossing_status'],'UNKNOWN_SCALAR_GAP_ONLY')
        m_sc2=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,nr=4),_mk_u(2,nr=22,e_d3=10,e_s25_frac=0.60),_mk_u(3,nr=35,e_d3=12,e_s25_frac=0.70)])
        self.assertEqual(m_sc2['status'],'HOLD_REVIEW_SELF_CONTACT')
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,f_gr_rate=0.60,f_surv=0.05)])['status'],'CONTINUE')
        self.assertEqual(b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,f_gr_rate=0.60,f_surv=0.40),_mk_u(2,f_gr_rate=0.65,f_surv=0.40)])['status'],'CONTINUE')
        m_pg=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(1,f_gr_rate=0.55,f_surv=0.05),_mk_u(2,f_gr_rate=0.62,m_d3=0,e_d3=0)])
        self.assertEqual(m_pg['status'],'HOLD_REVIEW_POPULATION_GROSS')
        self.assertTrue(m_pg['stop_before_sgd'])

    def test_hf5_ppo_eval_direct_observer_overlap_clean_getup_and_checkpoint_roundtrip(self):
        from dataclasses import dataclass
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap
        @dataclass
        class _EDat:
            qpos:object;qvel:object;time:object
        @dataclass
        class _ESt:
            obs:object;data:object;info:object;reward:object=np.float32(0.);done:object=np.float32(0.)
        def _mk_etpl(is_stand):
            rz=0.72 if is_stand else 0.06258398;hz=1.05 if is_stand else 0.10213065
            b8=np.zeros(8,bool);i8=np.zeros(8,np.int32);f8=np.zeros(8,np.float32)
            ms=dict(c_peak_depth=f8.copy(),c_rsum_ratio_max=f8.copy(),ev_opened_c=i8.copy(),
                    ev_closed_c=i8.copy(),ev_open=b8.copy(),ev_open_sev25=b8.copy(),
                    ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy())
            data=_EDat(qpos=np.array([0.,0.,rz,1.,0.,0.,0.]+[0.]*23,np.float32),
                       qvel=np.zeros(29,np.float32),time=np.float32(0.))
            rew_d={k:np.float32(0.) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
            info=dict(m1_index=np.int32(4 if is_stand else 0),m1_tick=np.int32(0),steps=np.int32(0),
                m1_substeps=np.int32(20),m1_last_height=np.float32(0.),
                m1_clipped=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                m1_last_torque=np.zeros(23,np.float32),
                m1_fatal=np.bool_(False),m1_physical_fault=np.bool_(False),
                m1_source_fault=np.bool_(False),m1_tech_fault=np.bool_(False),m1_gross_fault=np.bool_(False),
                m1_gross_ground_fault=np.bool_(False),m1_gross_self_fault=np.bool_(False),
                m1_hard_joint_fault=np.bool_(False),m1_hard_severe_root_fault=np.bool_(False),
                m1_shadow_self_3mm=np.bool_(False),m1_shadow_self_6mm=np.bool_(False),
                m1_ordinary_reward_called=np.bool_(True),m1_emergency_penalty_applied=np.bool_(False),
                m1_raw_reward=rew_d,m1_weighted_reward=rew_d,
                truncation=np.float32(0.),m1_hf5_ms=ms,
                m1_witness=dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                    force_excess=np.float32(0.),command_excess=np.float32(0.),
                    foot_load=np.array([150.,150.],np.float32),
                    other_load=np.float32(0.),bw=np.float32(300.),ground_pen=np.float32(0.01),
                    ground_gap=np.float32(0.01),guard_gap=np.float32(0.05),joint_excess=np.float32(0.0),
                    root_height=np.float32(rz),root_speed=np.float32(0.),
                    head=np.array([0.,hz,0.],np.float32),up=np.float32(0.95)))
            return _ESt(np.zeros(868,np.float32),data,info)
        f_tpl=_mk_etpl(False);s_tpl=_mk_etpl(True)
        class _EvalTask:
            def __init__(self,*,horizon=60,corrupt_lane=None,corrupt_step=None):
                self.horizon=horizon;self.corrupt_lane=corrupt_lane;self.corrupt_step=corrupt_step
            def step(self,st,act):
                n=st.obs.shape[0];was_done=(st.done!=0)
                nxt_tick=st.info['m1_tick']+np.where(was_done,0,1).astype(np.int32)
                nxt_steps=st.info['steps']+np.int32(1) # wrapper advances steps even on inactive rows!
                qpos=st.data.qpos.copy();qpos[:,2]=0.74
                qvel=np.zeros_like(st.data.qvel);tm=st.data.time+np.float32(0.02)
                ms={k:v.copy() for k,v in st.info['m1_hf5_ms'].items()}
                ms['c_peak_depth'][1,0]=0.035;ms['c_rsum_ratio_max'][1,0]=0.88;ms['ep_any_sev25'][1,0]=True
                ms['ev_open'][1,0]=True;ms['ev_open_sev25'][1,0]=True;ms['ev_near_rsum_open'][1,0]=True
                w={k:v.copy() for k,v in st.info['m1_witness'].items()}
                w['root_height']=np.full(n,0.74,np.float32)
                w['head']=np.stack([np.zeros(n,np.float32),np.full(n,1.05,np.float32),np.zeros(n,np.float32)],axis=-1)
                w['up']=np.full(n,0.96,np.float32)
                sub=np.full(n,20,np.int32);fat=np.zeros(n,bool);phys=np.zeros(n,bool)
                src=np.zeros(n,bool);tech=np.zeros(n,bool);grs=np.zeros(n,bool);grs_j=np.zeros(n,bool)
                ord_b=np.ones(n,bool);emg_b=np.zeros(n,bool)
                rew=np.ones(n,np.float32);done=was_done.astype(np.float32);trunc=np.zeros(n,np.float32)
                # Lane 2 dies on step 5 with a LEGITIMATE substep-20 gross joint fault (subsequent steps inactive!)
                die_l2=(~was_done)&(nxt_tick==5)&(np.arange(n)==2)
                if np.any(die_l2):
                    fat|=die_l2;phys|=die_l2;grs|=die_l2;grs_j|=die_l2
                    ord_b&=~die_l2;emg_b|=die_l2;rew=np.where(die_l2,-10.0,rew);done=np.where(die_l2,1.0,done)
                # Lane 5 dies with source fatal EXACTLY at horizon (timeout must stay 0!)
                die_h=(~was_done)&(nxt_tick==self.horizon)&(np.arange(n)==5)
                if np.any(die_h):
                    fat|=die_h;src|=die_h;done=np.where(die_h,1.0,done)
                # All other live lanes time out at horizon
                tmo=(~was_done)&(nxt_tick==self.horizon)&(~fat)
                if np.any(tmo):
                    done=np.where(tmo,1.0,done);trunc=np.where(tmo,1.0,trunc)
                # Inactive post-done rows: intentionally fill dummy reward=999, substeps=0, floor_res_tol=99 to prove eval ignores them!
                rew=np.where(was_done,999.0,rew);sub=np.where(was_done,0,sub)
                hit_l2=(nxt_tick==2)&(np.arange(n)==2)
                frt_n=np.where(was_done,99,np.where(hit_l2,2,0)).astype(np.int32)
                frt_sep=np.where(was_done,50,np.where(hit_l2,1,0)).astype(np.int32)
                frt_app=np.where(was_done,49,np.where(hit_l2,1,0)).astype(np.int32)
                frt_mx=np.where(was_done,4.9e-4,np.where(hit_l2,6.8e-5,0.)).astype(np.float32)
                frt_tau=np.where(was_done,5.0e-4,np.where(hit_l2,1.0e-4,0.)).astype(np.float32)
                frt_rat=np.where(was_done,0.98,np.where(hit_l2,0.68,0.)).astype(np.float32)
                # Optional active corruption for HOLD_EVAL_TECHNICAL test
                if self.corrupt_lane is not None and np.any((~was_done)&(nxt_tick==self.corrupt_step)&(np.arange(n)==self.corrupt_lane)):
                    ord_b[self.corrupt_lane]=False;emg_b[self.corrupt_lane]=False # missing reward category!
                rew_w=dict(orientation=np.where(ord_b,rew,np.float32(0.)))
                info={**st.info,'m1_tick':nxt_tick,'steps':nxt_steps,'m1_last_height':np.full(n,1.05,np.float32),
                      'm1_hf5_ms':ms,'m1_witness':w,'m1_substeps':sub,'m1_fatal':fat,'m1_physical_fault':phys,
                      'm1_source_fault':src,'m1_tech_fault':tech,'m1_gross_fault':grs,
                      'm1_gross_self_fault':np.zeros(n,bool),'m1_hard_joint_fault':grs_j,
                      'm1_ordinary_reward_called':ord_b,'m1_emergency_penalty_applied':emg_b,
                      'm1_floor_res_tol_n':frt_n,'m1_floor_res_tol_sep_n':frt_sep,'m1_floor_res_tol_app_n':frt_app,
                      'm1_floor_res_tol_neg_max':frt_mx,'m1_floor_res_tol_tau_max':frt_tau,'m1_floor_res_tol_ratio_max':frt_rat,
                      'm1_raw_reward':rew_w,'m1_weighted_reward':rew_w,'truncation':trunc,
                      'm1_clipped':np.clip(act,-10.,10.).astype(np.float32),
                      'm1_target':np.zeros((n,23),np.float32),'m1_last_torque':np.zeros((n,23),np.float32)}
                return _ESt(st.obs.copy(),_EDat(qpos=qpos,qvel=qvel,time=tm),info,rew.astype(np.float32),done.astype(np.float32))
        params=b.rt.humanup_m1_rma_init(jax,jp,np.array([0,11],np.uint32))
        nm=np.zeros(868,np.float32);nv=np.ones(868,np.float32)
        ev_rep,raw_tr=b.rt.humanup_m1_evaluate_policy(
            jax,jp,_EvalTask(horizon=60),f_tpl,s_tpl,None,params,nm,nv,b.HUMANUP_M1_R2_GATES,
            horizon=60,num_stochastic=2,seed=1234,capture_traces=True,
            direct_gaussian=True,stage1_hf5=True,hf5_self_shadow_only=True)
        pg=ev_rep['privileged']['decision_gates'];hg=ev_rep['history']['decision_gates']
        self.assertEqual(pg['eval_seed'],1234);self.assertEqual(hg['eval_seed'],1235)
        self.assertFalse(pg['any_technical_fault']);self.assertFalse(hg['any_technical_fault'])
        self.assertEqual(sum(pg['row_violation_counts'].values()),0)
        # Lane 2 died at step 5 -> 5 active controls (no padded reward/substeps from steps 6..60!); other 5 lanes = 60 each
        self.assertEqual(pg['total_eval_controls'],5*60+5)
        self.assertEqual(pg['total_eval_substeps'],(5*60+5)*20)
        ep2=ev_rep['privileged']['episodes'][2]
        self.assertTrue(ep2['technical_ok']);self.assertTrue(ep2['fatal']);self.assertFalse(ep2['timeout'])
        self.assertEqual(ep2['survival_controls'],5);self.assertAlmostEqual(ep2['return_sum'],4.0-10.0,places=4)
        # Active-prefix floor_res_tol telemetry on lane 2 MUST reflect only step 2 (1 sep + 1 app = 2 contacts, 1 control) and ignore post-done padding!
        self.assertEqual((ep2['floor_res_tol_contacts'],ep2['floor_res_tol_sep_contacts'],ep2['floor_res_tol_app_contacts'],
                          ep2['floor_res_tol_controls'],ep2['floor_res_tol_sep_controls'],ep2['floor_res_tol_app_controls']),(2,1,1,1,1,1))
        self.assertAlmostEqual(ep2['floor_res_tol_neg_max'],6.8e-5,places=7)
        self.assertAlmostEqual(ep2['floor_res_tol_tau_max'],1.0e-4,places=7)
        self.assertAlmostEqual(ep2['floor_res_tol_ratio_max'],0.68,places=5)
        self.assertEqual((pg['floor_res_tol_contacts'],pg['floor_res_tol_sep_contacts'],pg['floor_res_tol_app_contacts'],
                          pg['floor_res_tol_controls'],pg['floor_res_tol_sep_controls'],pg['floor_res_tol_app_controls']),(2,1,1,1,1,1))
        self.assertAlmostEqual(pg['floor_res_tol_neg_max'],6.8e-5,places=7)
        self.assertAlmostEqual(pg['floor_res_tol_tau_max'],1.0e-4,places=7)
        self.assertAlmostEqual(pg['floor_res_tol_ratio_max'],0.68,places=5)
        # Lane 5 died with source fatal at horizon=60 -> fatal=True, timeout=False (distinct at horizon!)
        ep5=ev_rep['privileged']['episodes'][5]
        self.assertTrue(ep5['technical_ok']);self.assertTrue(ep5['fatal']);self.assertFalse(ep5['timeout'])
        self.assertEqual(ep5['survival_controls'],60)
        self.assertTrue(pg['overlap_clean_getup_met'])
        fd=ev_rep['privileged']['fallen_det'];fs0=ev_rep['privileged']['episodes'][1]
        self.assertTrue(fd['unsupported_fallen_to_standing'])
        self.assertTrue(fd['overlap_clean_getup'])
        self.assertIn('NOT_proof',fd['overlap_clean_getup_note'])
        self.assertTrue(fd['final_upright_bilateral_retained'])
        self.assertEqual(fd['final_upright_bilateral_dwell'],60)
        self.assertTrue(ev_rep['privileged']['standing_det']['standing_retained_with_bilat'])
        self.assertEqual(fd['geometry_crossing_status'],'UNKNOWN_SCALAR_GAP_ONLY')
        self.assertTrue(fs0['unsupported_fallen_to_standing'])
        self.assertTrue(fs0['any_self_sev25'])
        self.assertFalse(fs0['overlap_clean_getup'])
        self.assertEqual(ev_rep['privileged']['fallen_stoch']['overlap_clean_getup_count'],0)

        # Selected HF5 eval trace packing: exact active prefixes + canonical bank poses (never post-first control!)
        fake_bank=dict(
            qpos=np.vstack([np.full((4,30),0.11,np.float64),np.full((1,30),0.77,np.float64)]),
            qvel=np.zeros((5,29),np.float64),ctrl=np.zeros((5,23),np.float64))
        packed_arr,packed_idx=b.humanup_m1_hf5_pack_eval_traces(
            ev_rep,raw_tr,bank=fake_bank,digest='d'*64,model_sha='m'*64,param_sha='p'*64)
        self.assertIn('bank_fallen_qpos',packed_arr);self.assertIn('bank_standing_qpos',packed_arr)
        p_idx_map={e['lane']:e['key_prefix'] for e in packed_idx if e['actor']=='privileged'}
        self.assertIn(0,p_idx_map)
        kp0=p_idx_map[0]
        self.assertIn(f'{kp0}__a_clipped',packed_arr);self.assertIn(f'{kp0}__substeps',packed_arr)
        self.assertEqual(packed_arr[f'{kp0}__qpos'].shape,(60,30))
        if 2 in p_idx_map:
            self.assertEqual(packed_arr[f'{p_idx_map[2]}__qpos'].shape,(5,30)) # exact active prefix, NO inactive padding!
        self.assertTrue(all(e['model_sha256']=='m'*64 and e['bank_pose_index'] in (0,4) for e in packed_idx))

        # Active row conservation violation in eval -> any_technical_fault=True -> caller sets HOLD_EVAL_TECHNICAL!
        bad_ev=b.rt.humanup_m1_evaluate_policy(
            jax,jp,_EvalTask(horizon=60,corrupt_lane=0,corrupt_step=3),f_tpl,s_tpl,None,params,nm,nv,
            b.HUMANUP_M1_R2_GATES,horizon=60,num_stochastic=2,seed=1234,
            direct_gaussian=True,stage1_hf5=True,hf5_self_shadow_only=True)
        self.assertTrue(bad_ev['privileged']['decision_gates']['any_technical_fault'])
        self.assertGreater(bad_ev['privileged']['decision_gates']['row_violation_counts']['ord_iff_full20_nogross_bad'],0)
        self.assertIn(0,bad_ev['privileged']['decision_gates']['invalid_episode_lanes'])

        ppo_opt=b.rt.humanup_m1_adam_init(jax,jp,params,b.rt.HUMANUP_M1_PPO_GROUPS,b.rt.HUMANUP_M1_PPO_LR)
        hist_opt=b.rt.humanup_m1_adam_init(jax,jp,params,b.rt.HUMANUP_M1_HIST_GROUPS,b.rt.HUMANUP_M1_PPO_LR)
        arrs={}
        b.humanup_m1_flatten_pytree('params',params,arrs)
        b.humanup_m1_flatten_pytree('ppo_opt',ppo_opt,arrs)
        b.humanup_m1_flatten_pytree('hist_opt',hist_opt,arrs)
        with tempfile.TemporaryDirectory() as tmp:
            rec=b.humanup_m1_save_checkpoint(tmp,'cp_u2_0064_524288.npz',arrs)
            self.assertEqual(len(rec['sha256']),64)
            self.assertEqual(b.rt.sha((Path(tmp)/'cp_u2_0064_524288.npz').read_bytes()),rec['sha256'])
            with self.assertRaises(FileExistsError):
                b.humanup_m1_save_checkpoint(tmp,'cp_u2_0064_524288.npz',arrs)
            with np.load(Path(tmp)/'cp_u2_0064_524288.npz',allow_pickle=False) as z:
                loaded={k:z[k].copy() for k in z.files}
            p_rt=b.humanup_m1_unflatten_pytree('params',params,loaded,xp=jp)
            for x0,x1 in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(p_rt)):
                np.testing.assert_array_equal(x0,x1)

        # Verify exact U1..U8 160+20=180 Adam & rma_counter=9 schedule + honest exception & eval-hold wiring
        ppo_u=0;hist_u=0;rma_c=0;norm_u=1
        cp_snap={}
        for u in range(b.HUMANUP_M1_S1_HF5_PPO_UNROLLS):
            use_h=(u%b.rt.HUMANUP_M1_PPO_DAGGER_FREQ==0)
            norm_u+=b.rt.HUMANUP_M1_PPO_ROLLOUT
            ppo_u+=b.rt.HUMANUP_M1_PPO_EPOCHS*b.rt.HUMANUP_M1_PPO_MINIBATCHES;rma_c+=1
            if use_h:
                hist_u+=b.rt.HUMANUP_M1_PPO_EPOCHS*b.rt.HUMANUP_M1_PPO_MINIBATCHES;rma_c+=1
            if (u+1) in b.HUMANUP_M1_S1_HF5_PPO_CHECKPOINTS:
                cp_snap[f'U{u+1}']=(ppo_u,hist_u,ppo_u+hist_u,rma_c,(u+1)*b.rt.HUMANUP_M1_PPO_ENVS*b.rt.HUMANUP_M1_PPO_ROLLOUT)
        self.assertEqual(cp_snap['U2'],(40,20,60,3,524288))
        self.assertEqual(cp_snap['U4'],(80,20,100,5,1048576))
        self.assertEqual(cp_snap['U8'],(160,20,180,9,2097152))
        self.assertEqual(norm_u,257)
        import inspect
        src_fn=inspect.getsource(b.humanup_m1_stage1_hf5_ppo)
        self.assertIn("f_tpl_prod.info['m1_witness']['head'][1]",src_fn)
        self.assertNotIn("f_tpl_prod.info['m1_last_height']",src_fn)
        self.assertIn("status='HOLD_EVAL_TECHNICAL'",src_fn)
        self.assertIn("eval_trajectories.npz",src_fn)
        self.assertIn("partial_history_commit_unroll=u+1",src_fn)
        self.assertIn("u1_partial_commit=(u==0)",src_fn)
        exc_block=src_fn[src_fn.index('except Exception as exc:'):]
        self.assertIn('**accounting_dict()',exc_block)
        self.assertIn('_safe_record_json(',exc_block)
        self.assertNotIn('optimizer_updates=0',exc_block)

    def test_hf5_ppo_milestone_refs_true_e_cooccur_learner_validator_and_event_conservation(self):
        import copy
        from types import SimpleNamespace
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap

        # 1) Mixed-lane E-lift co-occurrence + episode-boundary dwell break + repeated censored event conservation
        T=7;L=3
        pre_f=np.ones((T,L),bool);done_a=np.zeros((T,L),bool);fatal_a=np.zeros((T,L),bool)
        tech_a=np.zeros((T,L),bool);ord_a=np.ones((T,L),bool);ep_s25=np.zeros((T,L),bool)
        rz_a=np.full((T,L),0.0626,np.float32);hz_a=np.full((T,L),0.1021,np.float32);up_a=np.full((T,L),0.1,np.float32)
        # Lane 0: clean E dwell3 at t=0,1,2 -> done at t=3 -> new episode with sev25 & E dwell3 at t=4,5,6!
        rz_a[0:3,0]=0.10;hz_a[0:3,0]=0.15;done_a[3,0]=True
        ep_s25[4:7,0]=True;rz_a[4:7,0]=0.10;hz_a[4:7,0]=0.15
        # Lane 1: 2 E hits (t=1,2), done at t=2, then 2 E hits (t=3,4) -> MUST NOT merge into dwell3 across done!
        rz_a[1:5,1]=0.10;hz_a[1:5,1]=0.15;done_a[2,1]=True
        # Lane 2: stays at canonical reset height (0.06258, 0.10213) -> MUST NOT trigger M (thresholds 0.07008, 0.11213)!
        rz_a[:,2]=0.06258398;hz_a[:,2]=0.10213065

        # Repeated censored sev25 event on lane 0 pair 0: 2 separate sev25 events opened & censored on termination!
        z_t=np.zeros((T,),np.float32);z_ti=np.zeros((T,),np.int32)
        def _st_d(is_f):
            cnt=np.full((T,),L if is_f else 0,np.float32)
            ev_c=np.zeros((T,8),np.float32);ev_s25_c=np.zeros((T,8),np.float32)
            if is_f:
                ev_c[3,0]=1.;ev_c[6,0]=1.;ev_s25_c[3,0]=1.;ev_s25_c[6,0]=1.
            return dict(
                count=cnt,substeps=(cnt*20).astype(np.int32),full20_count=cnt,partial_count=z_t.copy(),
                full20_ordinary=cnt,full20_emergency=z_t.copy(),partial_emergency=z_t.copy(),tech_invalid=z_t.copy(),
                ordinary_reward_calls=cnt,emergency_penalty_calls=z_t.copy(),
                done=np.sum(done_a,axis=1).astype(np.float32) if is_f else z_t.copy(),
                fatal=z_t.copy(),source_fault=z_t.copy(),gross_fault=z_t.copy(),gross_ground=z_t.copy(),
                gross_self=z_t.copy(),gross_joint=z_t.copy(),gross_root=z_t.copy(),timeout=z_t.copy(),
                shadow_pen_3mm=z_t.copy(),shadow_self_3mm=z_t.copy(),shadow_self_6mm=z_t.copy(),
                shadow_chatter=z_t.copy(),joint_fault=z_t.copy(),nf_count=cnt,
                nf_root_z_sum=cnt*0.1,nf_root_z_max=np.full((T,),0.1,np.float32),
                nf_head_z_sum=cnt*0.15,nf_head_z_max=np.full((T,),0.15,np.float32),
                nf_up_sum=cnt*0.2,nf_up_max=np.full((T,),0.2,np.float32),
                nf_up_065_sum=z_t.copy(),nf_up_090_sum=z_t.copy(),
                nf_bilat_sum=z_t.copy(),nf_single_foot_sum=z_t.copy(),nf_any_foot_sum=z_t.copy(),
                nf_other_c_sum=z_t.copy(),max_bilat_dwell=z_ti.copy(),
                raw_clip_sum=z_t.copy(),tau_sat_sum=z_t.copy(),target_clamp_any_sum=z_t.copy(),
                target_clamp_joint_hits=np.zeros((T,23),np.float32),target_clamp_joint_max=np.zeros((T,23),np.float32),
                tau_sat_joint_hits=np.zeros((T,23),np.float32),work_abs_sum=z_t.copy(),
                rew_nonterm_sum=z_t.copy(),rew_emergency_sum=z_t.copy(),
                weighted_reward_terms=dict(orientation=z_t.copy()),raw_reward_terms=dict(orientation=z_t.copy()),
                j_hard_ctrl=np.zeros((T,23),np.float32),j_strict_ctrl=np.zeros((T,23),np.float32),
                j_restoring_ctrl=np.zeros((T,23),np.float32),j_wrong_sign_ctrl=np.zeros((T,23),np.float32),
                j_exc_lo_max=np.zeros((T,23),np.float32),j_exc_hi_max=np.zeros((T,23),np.float32),
                ev_censored_term_8=ev_c,ev_sev25_censored_term_8=ev_s25_c,
                done_len_sum=np.full((T,),4.,np.float32) if is_f else z_t.copy(),max_tick=np.full((T,),6,np.int32))
        hl=dict(
            pre_fallen=pre_f,done=done_a,fatal=fatal_a,tech_fault=tech_a,ord_rew_called=ord_a,
            root_z=rz_a,head_z=hz_a,up=up_a,ep_any_sev25_lane=ep_s25,
            ws_idx=np.zeros((T,L),np.int8),ws_depth=np.zeros((T,L),np.float32),
            ws_rsum_ratio=np.zeros((T,L),np.float32),ws_normal=np.zeros((T,L),np.float32),
            ws_dist=np.zeros((T,L),np.float32),ws_analytic=np.zeros((T,L),np.float32),
            ws_im=np.zeros((T,L),np.float32),ws_rel_vn=np.zeros((T,L),np.float32),
            ws_ev_open=np.zeros((T,L),bool),ws_ev_open_sev25=np.zeros((T,L),bool),
            ws_ev_near_rsum=np.zeros((T,L),bool),ws_ev_dur=np.zeros((T,L),np.int16))
        ev_op=np.zeros((L,8),np.int32);ev_op[0,0]=2
        ev_s25_op=np.zeros((L,8),np.int32);ev_s25_op[0,0]=2
        sev_c_uniq=np.zeros((L,8),bool);sev_c_uniq[0,0]=True
        ut=dict(
            at_risk_fallen=np.ones(L,bool),at_risk_standing=np.zeros(L,bool),
            gross_fallen=np.zeros(L,bool),gross_standing=np.zeros(L,bool),
            ev_opened_8=ev_op,ev_closed_8=np.zeros((L,8),np.int32),
            ev_sev25_opened_8=ev_s25_op,ev_sev25_closed_8=np.zeros((L,8),np.int32),
            sev25_any_8=sev_c_uniq.copy(),sev25_censored_term_8=sev_c_uniq.copy(),
            near_rsum_censored_term_8=np.zeros((L,8),bool),
            ev_peak_depth_8=np.zeros((L,8),np.float32),ev_peak_rsum_ratio_8=np.zeros((L,8),np.float32))
        es_end=SimpleNamespace(info=dict(m1_hf5_ms=dict(
            ev_open=np.zeros((L,8),bool),ev_open_sev25=np.zeros((L,8),bool),ev_near_rsum_open=np.zeros((L,8),bool))))
        telem=dict(technical=np.zeros(T,bool),act_clip=z_t.copy(),tau_sat=z_t.copy(),
                   fallen=_st_d(True),standing=_st_d(False),hf5_lane=hl,hf5_row_violations={})
        s_mix=b.rt.humanup_m1_stage1_hf5_summarize_unroll(
            telem,ut,es_end,np.zeros((T,L),np.float32),np.zeros((T,L),np.float32),np.zeros((T,L),np.float32),1,1.0,
            reset_fallen_rz=0.06258398294448853,reset_fallen_hz=0.10213065147399902,
            open_start_8=np.zeros((L,8),bool),open_sev25_start_8=np.zeros((L,8),bool))
        ms=s_mix['fallen']['milestones']
        self.assertAlmostEqual(ms['reference_heights']['m_rz_thr'],0.07008398294448853,places=6)
        self.assertAlmostEqual(ms['reference_heights']['m_hz_thr'],0.11213065147399902,places=6)
        # Lane 2 at canonical reset did NOT trigger M; lane 1 streak broken by done did NOT trigger dwell3!
        self.assertEqual(ms['m_dwell3_lanes'],1)
        self.assertEqual(ms['e_dwell3_lanes'],1)
        # Mixed lane 0 achieved BOTH clean E-dwell3 AND contaminated E-dwell3 -> NEVER masked!
        self.assertEqual(ms['e_dwell3_prefix_clean_lanes'],1)
        self.assertEqual(ms['e_dwell3_prefix_sev25_lanes'],1)
        self.assertEqual(ms['e_dwell3_both_clean_and_sev25_lanes'],1)
        self.assertAlmostEqual(ms['e_dwell3_with_sev25_frac'],1.0,places=6)
        # Repeated censored events (2) strictly distinguished from unique-lane OR (1), exact conservation!
        sem=s_mix['self_event_monitor']
        self.assertEqual(sem['total_ev_sev25_opened'],2)
        self.assertEqual(sem['total_ev_sev25_censored_term_events'],2)
        self.assertEqual(sem['lanes_sev25_censored_term_unique'],1)
        self.assertTrue(sem['ev_conservation_exact'])
        self.assertTrue(sem['ev_sev25_conservation_exact'])

        # 2) Post-update learner validator (PPO & history positive + all negative rejection cases!)
        p0=b.rt.humanup_m1_rma_init(jax,jp,np.array([0,19],np.uint32))
        po0=b.rt.humanup_m1_adam_init(jax,jp,p0,b.rt.HUMANUP_M1_PPO_GROUPS,b.rt.HUMANUP_M1_PPO_LR)
        ho0=b.rt.humanup_m1_adam_init(jax,jp,p0,b.rt.HUMANUP_M1_HIST_GROUPS,b.rt.HUMANUP_M1_PPO_LR)
        p1=copy.deepcopy(p0);p1['std']=p1['std']*np.float32(0.99)
        po1=copy.deepcopy(po0);po1['step']=np.int32(20);po1['lr']=np.float32(2.4e-4)
        ok_p,r_p=b.humanup_m1_validate_learner_update(
            jax,p0,po0,np.int32(0),p1,po1,np.int32(1),dict(loss=np.float32(0.5),updates=np.int32(20)),
            mode='ppo',expected_updates=20,lr_bounds=(1e-5,1e-2))
        self.assertTrue(ok_p,r_p)
        p2=copy.deepcopy(p1);p2['history']=jax.tree_util.tree_map(lambda x:x+np.float32(0.01),p1['history'])
        ho1=copy.deepcopy(ho0);ho1['step']=np.int32(20)
        ok_h,r_h=b.humanup_m1_validate_learner_update(
            jax,p1,ho0,np.int32(1),p2,ho1,np.int32(2),dict(hist_loss=np.float32(0.2),updates=np.int32(20)),
            mode='history',expected_updates=20,fixed_lr=float(b.rt.HUMANUP_M1_PPO_LR))
        self.assertTrue(ok_h,r_h)
        # Reject nonpositive std, negative Adam v, wrong step delta, wrong rma delta, LR out of bounds, frozen group drift!
        p_bad_std=copy.deepcopy(p1);p_bad_std['std'][0]=0.0
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p0,po0,0,p_bad_std,po1,1,dict(loss=0.1,updates=20),mode='ppo')[0])
        po_neg_v=copy.deepcopy(po1);po_neg_v['v']['std'][0]=-1e-6
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p0,po0,0,p1,po_neg_v,1,dict(loss=0.1,updates=20),mode='ppo')[0])
        po_bad_st=copy.deepcopy(po1);po_bad_st['step']=np.int32(19)
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p0,po0,0,p1,po_bad_st,1,dict(loss=0.1,updates=20),mode='ppo')[0])
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p0,po0,0,p1,po1,0,dict(loss=0.1,updates=20),mode='ppo')[0])
        po_bad_lr=copy.deepcopy(po1);po_bad_lr['lr']=np.float32(0.05)
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p0,po0,0,p1,po_bad_lr,1,dict(loss=0.1,updates=20),mode='ppo',lr_bounds=(1e-5,1e-2))[0])
        ho_bad_lr=copy.deepcopy(ho1);ho_bad_lr['lr']=np.float32(1e-4)
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p1,ho0,1,p2,ho_bad_lr,2,dict(hist_loss=0.1,updates=20),mode='history',fixed_lr=2e-4)[0])
        p_mut_hist=copy.deepcopy(p1);p_mut_hist['history']=jax.tree_util.tree_map(lambda x:x+np.float32(1.0),p1['history'])
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p0,po0,0,p_mut_hist,po1,1,dict(loss=0.1,updates=20),mode='ppo')[0])
        p_mut_act=copy.deepcopy(p2);p_mut_act['std']=p_mut_act['std']*np.float32(0.5)
        self.assertFalse(b.humanup_m1_validate_learner_update(jax,p1,ho0,1,p_mut_act,ho1,2,dict(hist_loss=0.1,updates=20),mode='history',fixed_lr=2e-4)[0])

    def test_hf5_ppo_mock_orchestration_hold_partial_commit_and_eval_tech_hold(self):
        import copy, io, json, tempfile
        from dataclasses import dataclass, replace as dc_replace
        from types import SimpleNamespace
        from unittest import mock
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        @dataclass
        class _Dat:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class _St:
            obs:object;data:object;info:object;reward:object=np.float32(0.);done:object=np.float32(0.)
            def replace(self,**kw):return dc_replace(self,**kw)
        def _mk_tpl(is_stand):
            rz=0.72 if is_stand else 0.06258398;hz=1.05 if is_stand else 0.10213065
            b8=np.zeros(8,bool);i8=np.zeros(8,np.int32);f8=np.zeros(8,np.float32)
            b23=np.zeros(23,bool);i23=np.zeros(23,np.int32);f23=np.zeros(23,np.float32)
            ms=dict(ep_seen_gt6=b8.copy(),ep_resolved_3mm=b8.copy(),ep_returned_6mm=b8.copy(),
                ep_gt6_consec=i8.copy(),ep_gt6_max_consec=i8.copy(),ep_peak_depth=f8.copy(),
                ep_dist=f8.copy(),ep_analytic=f8.copy(),ep_im=np.full(8,.001,np.float32),
                ep_normal=f8.copy(),ep_rel_vn=f8.copy(),
                c_gt3_subs=i8.copy(),c_gt6_subs=i8.copy(),c_pos_act_subs=i8.copy(),c_pos_brk_subs=i8.copy(),
                c_sep_gt6_subs=i8.copy(),c_app_gt6_subs=i8.copy(),c_peak_depth=f8.copy(),c_norm_max=f8.copy(),
                c_dist_err_max=f8.copy(),c_active_any=b8.copy(),c_loaded_any=b8.copy(),
                c_cert_sep_any=b8.copy(),c_cert_app_any=b8.copy(),
                ev_open=b8.copy(),ev_res3_consec=i8.copy(),ev_cur_peak=f8.copy(),ev_cur_dur=i8.copy(),
                ev_opened_c=i8.copy(),ev_closed_c=i8.copy(),ev_sev25_opened_c=i8.copy(),ev_sev25_closed_c=i8.copy(),
                ev_open_sev25=b8.copy(),ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy(),
                c_rsum_ratio_max=f8.copy())
            jn=dict(c_soft_hit=b23.copy(),c_strict_hit=b23.copy(),c_hard_hit=b23.copy(),
                c_strict_subs=i23.copy(),c_exc_lo_max=f23.copy(),c_exc_hi_max=f23.copy(),
                c_active_row=b23.copy(),c_restoring=b23.copy(),c_wrong_sign=b23.copy(),
                c_outward=b23.copy(),c_inward=b23.copy(),c_returned_env=b23.copy(),ep_returned_env=b23.copy(),
                ep_q=f23.copy(),ep_qd=f23.copy(),ep_qacc=f23.copy(),ep_jlim_f=f23.copy(),
                ep_other_cf=f23.copy(),ep_qfrc_c=f23.copy(),ep_tgt_pre=f23.copy(),ep_tgt_post=f23.copy(),
                ep_pre_tau=f23.copy())
            p0=np.full(74,0.2 if is_stand else -0.1,np.float32);p0[0]=rz
            obs=np.concatenate([p0,np.zeros(54,np.float32),np.zeros(740,np.float32)]).astype(np.float32)
            rew_d={k:np.float32(0.) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
            data=_Dat(qpos=np.array([0.,0.,rz,1.,0.,0.,0.]+[0.]*23,np.float32),
                qvel=np.zeros(29,np.float32),ctrl=np.zeros(23,np.float32),time=np.float32(0.))
            info=dict(m1_index=np.int32(4 if is_stand else 0),m1_tick=np.int32(0),steps=np.int32(0),
                m1_regularization=np.float32(1.),m1_substeps=np.int32(20),m1_last_height=np.float32(0.),
                m1_last_torque=np.zeros(23,np.float32),m1_target_clamp=np.zeros(23,np.float32),
                m1_source_target=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                m1_work_signed=np.zeros(23,np.float32),m1_work_pos=np.zeros(23,np.float32),
                m1_work_abs=np.zeros(23,np.float32),m1_history=np.broadcast_to(p0,(10,74)).copy(),
                m1_raw=np.zeros(23,np.float32),m1_clipped=np.zeros(23,np.float32),
                m1_last_qd=np.zeros(23,np.float32),m1_last_force=np.zeros(23,np.float32),
                m1_chatter_run=np.int32(0),m1_chatter=np.int32(0),m1_chatter_peak=np.int32(0),
                m1_fatal=np.bool_(False),m1_physical_fault=np.bool_(False),m1_tech_fault=np.bool_(False),
                m1_source_fault=np.bool_(False),m1_gross_fault=np.bool_(False),
                m1_gross_ground_fault=np.bool_(False),m1_gross_self_fault=np.bool_(False),
                m1_hard_joint_fault=np.bool_(False),m1_hard_severe_root_fault=np.bool_(False),
                m1_ordinary_reward_called=np.bool_(True),m1_emergency_penalty_applied=np.bool_(False),
                m1_shadow_pen_3mm=np.bool_(False),m1_shadow_self_3mm=np.bool_(False),
                m1_shadow_self_6mm=np.bool_(False),m1_shadow_chatter=np.bool_(False),
                m1_mapped_self_gap=np.float32(0.05),m1_raw_reward=rew_d,m1_weighted_reward=rew_d,
                m1_hf5_ms=ms,m1_hf5_jnt=jn,
                m1_witness=dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                    force_excess=np.float32(0.),command_excess=np.float32(0.),
                    foot_load=np.array([150.,150.],np.float32),other_load=np.float32(0.),bw=np.float32(300.),
                    joint_excess=np.float32(0.),joint_exc_vec=np.zeros(23,np.float32),
                    ground_pen=np.float32(0.05),ground_gap=np.float32(0.05),
                    guard_gap=np.float32(0.05),forbidden_gap=np.float32(0.),mapped_self_gap=np.float32(0.05),
                    root_height=np.float32(rz),root_speed=np.float32(0.),
                    head=np.array([0.,hz,0.],np.float32),up=np.float32(0.95 if is_stand else 0.10)),
                truncation=np.float32(0.),m1_up=np.float32(0.95 if is_stand else 0.10))
            return _St(obs,data,info)

        def _run_scenario(scenario):
            with tempfile.TemporaryDirectory() as tmp:
                f_tpl=_mk_tpl(False);s_tpl=_mk_tpl(True)
                t5=jax.tree_util.tree_map(lambda f,s:np.stack([f,f,f,f,s],axis=0),f_tpl,s_tpl)
                t5=t5.replace(info={**t5.info,'m1_index':np.arange(5,dtype=np.int32)})
                class _MockEnv:
                    def reset(self,keys):return t5
                    def step(self,st,act):
                        n=st.obs.shape[0]
                        info={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in st.info.items()}
                        info['m1_tick']=st.info['m1_tick']+1;info['steps']=st.info['steps']+1
                        info['m1_substeps']=np.full(n,20,np.int32)
                        ord_b=np.ones(n,bool);emg_b=np.zeros(n,bool)
                        if scenario=='pre_sgd_hold':
                            ord_b[0]=False # missing reward category -> row_conservation_violations -> HOLD before SGD!
                        rew=np.where(ord_b,np.float32(0.1),np.float32(0.))
                        info['m1_ordinary_reward_called']=ord_b;info['m1_emergency_penalty_applied']=emg_b
                        rew_w={k:np.zeros(n,np.float32) for k in st.info['m1_weighted_reward']}
                        rew_w['orientation']=np.where(ord_b,rew,np.float32(0.))
                        info['m1_weighted_reward']=rew_w;info['m1_raw_reward']=rew_w
                        h_old=st.info['m1_history'];p_cur=h_old[:,9,:]
                        obs_next=np.concatenate([p_cur,np.zeros((n,54),np.float32),h_old.reshape(n,740)],axis=-1).astype(np.float32)
                        return st.replace(obs=obs_next,
                            data=_Dat(qpos=st.data.qpos.copy(),qvel=st.data.qvel.copy(),
                                      ctrl=act.copy(),time=st.data.time+np.float32(0.02)),
                            info=info,reward=rew,done=np.zeros(n,np.float32))
                fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
                fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
                fake_m=SimpleNamespace(opt=SimpleNamespace(iterations=3,ls_iterations=5,cone=0,timestep=b.tr.HUMANUP_M1_PHYSICS_DT))
                lim=np.tile(np.array([-1.,1.],np.float64),(23,1))
                raw_b_f=dict(stage1_hf_map=True,guard_self_coverage_verified=True,stage1_hf_profile='hf4_upper_support',
                    limits=lim.tolist(),source_reward_limits=lim.tolist(),joints=[f'j{i}' for i in range(23)],caps=[50.]*23)
                raw_b_run=dict(raw_b_f,stage1_hf_profile='hf5_self_margin',mapped_self_pair_indices=list(range(8)),
                    mapped_self_pairs=[f'p{i}' for i in range(8)])
                model_f_sha=b.rt.sha(b.rt.canonical(raw_b_f))
                model_run_sha=b.rt.sha(b.rt.canonical(raw_b_run))
                mdiff=dict(verified=True)
                mdiff_sha=b.rt.sha(b.rt.canonical(mdiff))
                trt=dict(effective_binding_sha256='x',ok=True)
                trt_sha=b.rt.sha(b.rt.canonical(trt))
                def _win_write(path,data):
                    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
                    try:os.write(fd,data)
                    finally:os.close(fd)
                bank=dict(qpos=np.vstack([np.full((4,30),0.1,np.float64),np.full((1,30),0.72,np.float64)]),
                          qvel=np.zeros((5,29),np.float64),ctrl=np.zeros((5,23),np.float64))
                tmp_b=Path(tmp)/'_bcheck';tmp_b.mkdir()
                with mock.patch.object(b.rt,'write',side_effect=_win_write):
                    b.save_npz(tmp_b,'teacher_reset_bank.npz',bank)
                bank_sha=b.rt.sha((tmp_b/'teacher_reset_bank.npz').read_bytes())
                p0=b.rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(b.rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
                p0_sha=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p0)))
                n0_sha=b.rt.sha(np.zeros((868,),np.float32).tobytes()+np.ones((868,),np.float32).tobytes()+np.asarray(0.,np.float32).tobytes())
                def _fake_git(*a):
                    if a==('rev-parse','HEAD'):return b.HUMANUP_M1_S1_HF5_PPO_PARENT
                    if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
                    if a[:2]==('status','--porcelain'):return ''
                    if a==('hash-object','research/active_recovery/terrain_recovery.py'):return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
                    raise AssertionError(a)
                def _fake_grad(jx,jp_,p,fb,ix,ctr,*,mode='ppo',microbatches=1):
                    sub_b={k:v[ix] for k,v in fb.items()}
                    el,eh,_=b.rt.humanup_m1_rma_losses(jx,jp_,p,sub_b,ctr)
                    g=jx.tree_util.tree_map(lambda x:np.zeros_like(x),p)
                    if mode=='ppo':
                        g['actor']=jx.tree_util.tree_map(lambda x:np.ones_like(x)*np.float32(1e-3),p['actor'])
                        g['critic']=jx.tree_util.tree_map(lambda x:np.ones_like(x)*np.float32(1e-3),p['critic'])
                        g['std']=np.ones_like(p['std'])*np.float32(1e-3)
                        return el,{},g
                    g['history']=jx.tree_util.tree_map(lambda x:np.ones_like(x)*np.float32(1e-3),p['history'])
                    return eh,{},g
                def _fake_ppo(jx,jp_,p,o,fb,k,ctr):
                    p2=copy.deepcopy(p);p2['std']=p2['std']*np.float32(0.995)
                    o2=copy.deepcopy(o);o2['step']=o2['step']+np.int32(2)
                    return p2,o2,ctr+np.int32(1),dict(loss=np.float32(0.1),kl_mean=np.float32(0.005),lr_after=o2['lr'],updates=np.int32(2))
                def _fake_dag(jx,jp_,p,o,fb,k,ctr):
                    p2=copy.deepcopy(p);p2['history']=jx.tree_util.tree_map(lambda x:x+np.float32(1e-3),p['history'])
                    o2=copy.deepcopy(o);o2['step']=o2['step']+np.int32(2)
                    if scenario=='history_fail':
                        p2['history']=jx.tree_util.tree_map(lambda x:np.full_like(x,np.nan),p['history'])
                    return p2,o2,ctr+np.int32(1),dict(hist_loss=np.float32(0.05),lr=o2['lr'],updates=np.int32(2))
                def _fake_eval(*a,**kw):
                    ep=dict(lane=0,stratum='fallen',deterministic=True,survival_controls=2,valid_nonfatal_controls=2,
                        fatal=False,timeout=True,technical_ok=(scenario!='eval_tech_hold'),
                        nf_max_root_z=0.1,nf_max_head_z=0.15,nf_max_up=0.2,max_upright_bilateral_dwell=0,
                        return_sum=0.2,unsupported_fallen_to_standing=False,
                        overlap_clean_getup=False,final_upright_bilateral_dwell=0,standing_retained_with_bilat=False)
                    act_d=dict(decision_gates=dict(any_technical_fault=(scenario=='eval_tech_hold'),
                        row_violation_counts=dict(eval_clock_bad=1) if scenario=='eval_tech_hold' else {},
                        invalid_episode_lanes=[0] if scenario=='eval_tech_hold' else []),
                        fallen_det=ep,standing_det=ep,episodes=[ep])
                    raw_t=dict(qpos=np.zeros((2,1,30),np.float32),qvel=np.zeros((2,1,29),np.float32),
                        time=np.zeros((2,1),np.float32),latent_z=np.zeros((2,1,23),np.float32),
                        a_env=np.zeros((2,1,23),np.float32),a_clipped=np.zeros((2,1,23),np.float32),
                        executed_target=np.zeros((2,1,23),np.float32),torque=np.zeros((2,1,23),np.float32),
                        foot_load=np.zeros((2,1,2),np.float32),other_load=np.zeros((2,1),np.float32),
                        root_z=np.zeros((2,1),np.float32),head_z=np.zeros((2,1),np.float32),
                        up=np.zeros((2,1),np.float32),valid=np.ones((2,1),bool),
                        fatal=np.zeros((2,1),bool),timeout=np.zeros((2,1),bool),
                        substeps=np.full((2,1),20,np.int8))
                    return dict(privileged=act_d,history=copy.deepcopy(act_d)),dict(privileged=raw_t,history=copy.deepcopy(raw_t))
                import contextlib
                pins_patch={**b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS,'model_diff_vs_f.json':mdiff_sha,'control_treatment.json':trt_sha}
                patches=[
                    mock.patch.object(b.rt,'write',side_effect=_win_write),
                    mock.patch.object(b.rt,'STORAGE',Path(tmp)),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_ENVS',4),
                    mock.patch.object(b.rt,'HUMANUP_M1_STAGE1_ENV_MAP_FALLEN',3),
                    mock.patch.object(b.rt,'HUMANUP_M1_STAGE1_ENV_MAP_STANDING',1),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_ROLLOUT',2),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_EPOCHS',1),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_MINIBATCHES',2),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_MICROBATCHES',1),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_PPO_UNROLLS',2),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_PPO_CHECKPOINTS',(2,)),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA',model_f_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA',model_run_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_PINS',pins_patch),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF4_REF_BANK_SHA',bank_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_INIT_PARAM_SHA',p0_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_INIT_NORM_SHA',n0_sha),
                    mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(a=1),bank,None,trt,dict(),fake_src,fake_r5_plan)),
                    mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())),
                    mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)),
                mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=dict(
                    historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
                    verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
                    historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                        stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
                    active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                        XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
                    parent_env_mutated=False,native_imported_in_verifier=False)),
                    mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)),
                    mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])),
                    mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())),
                    mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')),
                    mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')),
                    mock.patch.object(b,'humanup_m1_native_import',return_value=(fake_r5_plan['native'],jax,jp,None,lambda e,**k:e,lambda e:e)),
                    mock.patch.object(b,'humanup_m1_key_bank',return_value=np.zeros((5,2),np.uint32)),
                    mock.patch.object(b,'load_model',side_effect=[(None,fake_m,raw_b_f),(None,fake_m,raw_b_run)]),
                    mock.patch.object(b,'humanup_m1_compare_compiled_models_f_vs_hf5',return_value=mdiff),
                    mock.patch.object(b,'humanup_m1_r43_treatment',return_value=(raw_b_run,trt)),
                    mock.patch.object(b.tr,'humanup_m1_audit_and_repair_reset_bank',return_value=(bank,dict(correction_applied=False,byte_identical_to_parent=True))),
                    mock.patch.object(b.rt,'humanup_m1_stage1_joint_envelope',return_value=(np.ones(23,np.float32),{})),
                    mock.patch.object(b.rt,'humanup_m1_body_ground_groups',return_value=(np.zeros(2,np.int32),{})),
                    mock.patch.object(b.rt,'humanup_m1_native_environment',return_value=(_MockEnv(),{})),
                    mock.patch.object(b.rt,'humanup_m1_rma_minibatch_grad',side_effect=_fake_grad),
                    mock.patch.object(b.rt,'humanup_m1_ppo_update',side_effect=_fake_ppo),
                    mock.patch.object(b.rt,'humanup_m1_dagger_update',side_effect=_fake_dag),
                    mock.patch.object(b.rt,'humanup_m1_evaluate_policy',side_effect=_fake_eval),
                    mock.patch.object(b.rt,'git',side_effect=_fake_git),
                    mock.patch.object(b.subprocess,'check_output',return_value=(b.HUMANUP_COMMIT+'\n').encode()),
                    mock.patch.object(b.subprocess,'run',return_value=SimpleNamespace(returncode=0)),
                    mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'b'*64,
                    'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                    'XLA_PYTHON_CLIENT_ALLOCATOR':'default'})]
                with contextlib.ExitStack() as stk:
                    for p_ctx in patches:stk.enter_context(p_ctx)
                    buf1=io.StringIO()
                    with mock.patch('sys.stdout',buf1):
                        b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin'],mode='run-plan')
                    dig=[l.split('=',1)[1] for l in buf1.getvalue().splitlines() if l.startswith('IARL_HUMANUP_M1_RUN_SHA256=')][0]
                    buf2=io.StringIO()
                    with mock.patch('sys.stdout',buf2):
                        b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin',dig],mode='run')
                    slot_p=Path(tmp)/('iarl_humanup_m1_s1_hf5_ppo_run_'+dig)
                    comp=json.loads((slot_p/'complete.json').read_text(encoding='utf-8'))
                    files={p.name for p in slot_p.iterdir()}
                    return comp,files,buf2.getvalue()

        # A) Pre-SGD HOLD: physical/norm counted, 0 trained, NO fake trained CP!
        c_hold,f_hold,out_hold=_run_scenario('pre_sgd_hold')
        self.assertEqual(c_hold['status'],'HOLD_PPO_TECHNICAL')
        self.assertIn('IARL_HUMANUP_M1_STATUS=HOLD_PPO_TECHNICAL',out_hold)
        self.assertEqual(c_hold['collected_unrolls'],1);self.assertEqual(c_hold['completed_unrolls'],0)
        self.assertEqual(c_hold['physical_dispatched_controls'],8);self.assertEqual(c_hold['normalizer_updates'],3)
        self.assertEqual(c_hold['committed_ppo_updates'],0);self.assertEqual(c_hold['committed_history_updates'],0)
        self.assertIsNone(c_hold['u1_pre_sgd_validation']) # stopped before expensive pure-grad!
        self.assertIn('collector_state_resume.npz',f_hold)
        self.assertNotIn('hold_committed_learner.npz',f_hold)

        # B) U1 PPO accepted + history failed: retains actual PPO commit & saves hold_committed_learner.npz!
        c_part,f_part,_=_run_scenario('history_fail')
        self.assertEqual(c_part['status'],'HOLD_PPO_NONFINITE')
        self.assertTrue(c_part['u1_partial_commit'])
        self.assertEqual(c_part['partial_history_commit_unroll'],1)
        self.assertEqual(c_part['committed_ppo_updates'],2);self.assertEqual(c_part['committed_history_updates'],0)
        self.assertEqual(c_part['rma_counter'],1);self.assertEqual(c_part['completed_unrolls'],0)
        self.assertIn('hold_committed_learner.npz',f_part);self.assertIn('collector_state_resume.npz',f_part)
        self.assertNotIn('hold_committed_collector.npz',f_part)

        # C) U1->U2 complete + paired CP + active eval tech fault -> HOLD_EVAL_TECHNICAL retaining completed training!
        c_ev,f_ev,out_ev=_run_scenario('eval_tech_hold')
        self.assertEqual(c_ev['status'],'HOLD_EVAL_TECHNICAL')
        self.assertEqual(c_ev['phase'],'FINAL_EVAL')
        self.assertIn('IARL_HUMANUP_M1_STATUS=HOLD_EVAL_TECHNICAL',out_ev)
        self.assertEqual(c_ev['completed_unrolls'],2);self.assertEqual(c_ev['committed_ppo_updates'],4)
        self.assertEqual(c_ev['committed_history_updates'],2);self.assertEqual(c_ev['rma_counter'],3)
        self.assertTrue(c_ev['u1_pre_sgd_validation']['sgd_committed_on_validated_rollout'])
        self.assertIn('cp_u2_0004_16.npz',f_ev);self.assertIn('collector_state_resume.npz',f_ev)
        self.assertIn('cp_u2_receipt.json',f_ev);self.assertIn('eval_report.json',f_ev)
        self.assertIn('eval_trajectories.npz',f_ev)

    def test_hf5_ppo_cat_a_6cell_accounting_and_historic_u5_replay(self):
        # (9a) Replay exact historical hQEaoBCP U5 bucket counts: Cat A MUST still HOLD_PPO_TECHNICAL
        # with ONE true trigger (tech_invalid_rows) and ZERO spurious intersection/partition mismatch!
        def _mk_s(disp,f20,par,ord_c,emg_c,*,f20_t=None,par_t=None,tech_i=0,f20_e=None,par_e=None,par_o=0,rew_e=None):
            d=dict(dispatched=disp,full20=f20,partial=par,ordinary_reward_calls=ord_c,
                   emergency_penalty_calls=emg_c,gross_fault=emg_c,tech_invalid=tech_i,
                   rew_emergency_total=(float(-10.0*emg_c) if rew_e is None else float(rew_e)),
                   gross_rate_of_at_risk_lanes=0.05,survival_rate_of_at_risk_lanes=0.90,
                   milestones=dict(m_dwell3_lanes=100,e_dwell3_lanes=10,e_dwell3_sev25_frac=0.0))
            if f20_t is not None:
                d.update(full20_ordinary=ord_c,partial_ordinary=par_o,
                         full20_emergency=(f20-ord_c-f20_t if f20_e is None else f20_e),
                         partial_emergency=(par-par_t-par_o if par_e is None else par_e),
                         full20_tech=f20_t,partial_tech=par_t)
            return d
        def _wrap(f_d,s_d,*,tech_flag=True,rviol=None):
            return dict(unroll=5,technical_fault=bool(tech_flag),
                row_conservation_violations=({} if rviol is None else rviol),
                fallen=f_d,standing=s_d,
                advantage_diagnostics=dict(adv_raw_sev25_minus_clean=-0.02),
                self_event_monitor=dict(lanes_sev25_any=50,lanes_sev25_unresolved_term_or_end=2,
                    lanes_near_rsum_unresolved_term_or_end=1,time_aligned_witnesses=[]))
        # Exact hQEaoBCP U5 raw counts (4-cell legacy format without full20_tech/partial_tech)
        u5_leg=_wrap(
            _mk_s(252198,251899,299,251873,324,tech_i=1),
            _mk_s(9946,9916,30,9914,32,tech_i=0),
            tech_flag=True,rviol=dict(cat_a_tech_fault=1))
        m_leg=b.humanup_m1_stage1_hf5_ppo_monitor([u5_leg])
        self.assertEqual(m_leg['status'],'HOLD_PPO_TECHNICAL')
        self.assertTrue(m_leg['stop_before_sgd'])
        self.assertEqual(m_leg['full20_emergency'],dict(fallen=26,standing=2))
        self.assertNotIn('intersection_mismatch',m_leg['reason'])
        self.assertNotIn('partition_mismatch',m_leg['reason'])
        self.assertIn('cat_a_tech_fault',m_leg['reason'])
        # Exact hQEaoBCP U5 in explicit 6-cell format (full20_tech=0, partial_tech=1)
        u5_6c=_wrap(
            _mk_s(252198,251899,299,251873,324,f20_t=0,par_t=1,tech_i=1,f20_e=26,par_e=298),
            _mk_s(9946,9916,30,9914,32,f20_t=0,par_t=0,tech_i=0,f20_e=2,par_e=30),
            tech_flag=True,rviol=dict(cat_a_tech_fault=1))
        m_6c=b.humanup_m1_stage1_hf5_ppo_monitor([u5_6c])
        self.assertEqual(m_6c['status'],'HOLD_PPO_TECHNICAL')
        self.assertEqual(m_6c['full20_emergency'],dict(fallen=26,standing=2))
        self.assertEqual(m_6c['tech_cells'],dict(fallen=dict(full20=0,partial=1),standing=dict(full20=0,partial=0)))
        self.assertNotIn('intersection_mismatch',m_6c['reason'])
        self.assertNotIn('partition_mismatch',m_6c['reason'])
        # Mixed valid 6-cell: both full20_tech=2 AND partial_tech=3 alongside full20/partial B -> NO partition mismatch!
        u_mix=_wrap(
            _mk_s(1000,980,20,970,25,f20_t=2,par_t=3,tech_i=5,f20_e=8,par_e=17),
            _mk_s(200,198,2,197,3,f20_t=0,par_t=0,tech_i=0,f20_e=1,par_e=2),
            tech_flag=True,rviol=dict(cat_a_tech_fault=5))
        m_mix=b.humanup_m1_stage1_hf5_ppo_monitor([u_mix])
        self.assertEqual(m_mix['status'],'HOLD_PPO_TECHNICAL')
        self.assertNotIn('mismatch',m_mix['reason'])
        self.assertEqual(m_mix['tech_cells']['fallen'],dict(full20=2,partial=3))
        # Tampered accounting MUST be rejected cleanly
        u_bad_po=_wrap(
            _mk_s(1000,980,20,970,30,f20_t=0,par_t=0,tech_i=0,f20_e=10,par_e=20,par_o=1),
            _mk_s(200,198,2,197,3,f20_t=0,par_t=0,tech_i=0,f20_e=1,par_e=2),tech_flag=False)
        self.assertIn('partial_ordinary_nonzero',b.humanup_m1_stage1_hf5_ppo_monitor([u_bad_po])['reason'])
        u_bad_6c=_wrap(
            _mk_s(1000,980,20,970,25,f20_t=2,par_t=3,tech_i=5,f20_e=9,par_e=16),
            _mk_s(200,198,2,197,3,f20_t=0,par_t=0,tech_i=0,f20_e=1,par_e=2),tech_flag=True)
        self.assertIn('explicit_6cell_partition_mismatch',b.humanup_m1_stage1_hf5_ppo_monitor([u_bad_6c])['reason'])
        # Row conservation check: valid Cat A (full20 & partial) vs corrupted Cat A semantics
        n=4;z=np.zeros(n,bool);o=np.ones(n,bool)
        sub=np.array([20,20,20,7],np.int32)
        tech_b=np.array([False,False,True,True],bool)
        gross_b=np.array([False,True,False,False],bool)
        phys_b=gross_b|tech_b;fatal_b=phys_b.copy();done_b=phys_b.copy();tmo_b=z.copy()
        ord_b=np.array([True,False,False,False],bool);emg_b=gross_b.copy()
        rew=np.array([0.5,-10.0,0.0,0.0],np.float32)
        raw_d=dict(orientation=np.array([0.5,0.0,0.0,0.0],np.float32))
        ok_v,v_ok=b.rt.humanup_m1_hf5_row_conservation_check(
            np,substeps=sub,tech_b=tech_b,gross_b=gross_b,phys_b=phys_b,src_b=z,fatal_b=fatal_b,
            done_b=done_b,timeout_b=tmo_b,ord_b=ord_b,emg_b=emg_b,gross_self_b=z,reward=rew,
            raw_rew_dict=raw_d,wgt_rew_dict=raw_d)
        self.assertTrue(bool(ok_v[0] and ok_v[1] and not ok_v[2] and not ok_v[3]))
        self.assertFalse(bool(np.any(v_ok['cat_a_semantics_bad'])))
        # Corrupt Cat A lane 2 with non-zero reward -> cat_a_semantics_bad=True!
        rew_bad=rew.copy();rew_bad[2]=-10.0
        _,v_bad=b.rt.humanup_m1_hf5_row_conservation_check(
            np,substeps=sub,tech_b=tech_b,gross_b=gross_b,phys_b=phys_b,src_b=z,fatal_b=fatal_b,
            done_b=done_b,timeout_b=tmo_b,ord_b=ord_b,emg_b=emg_b,gross_self_b=z,reward=rew_bad,
            raw_rew_dict=raw_d,wgt_rew_dict=raw_d)
        self.assertTrue(bool(v_bad['cat_a_semantics_bad'][2]))

    def test_hf5_ppo_pre_reset_cat_a_witness_capture_and_normal_path_stability(self):
        # (9b) Synthetic pre-reset Cat A witness capture: env LF0 bit 5, UDG bit 9 + force bit 3 + obs NF boundary,
        # and collector-only row breach without fake env cause; plus normal no-fault stability check.
        from dataclasses import dataclass
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap
        @dataclass
        class _WD:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class _WS:
            obs:object;data:object;info:object;reward:object;done:object
            def replace(self,**kw):
                return _WS(kw.get('obs',self.obs),kw.get('data',self.data),kw.get('info',self.info),
                           kw.get('reward',self.reward),kw.get('done',self.done))
        def _mk_tech_zero():
            return dict(
                first_tech_bits=np.int32(0),boundary_code=np.int32(0),
                c_idx=np.int32(-1),c_geom0=np.int32(-1),c_geom1=np.int32(-1),c_cat=np.int32(0),c_lf0_cls=np.int32(-1),
                c_dist=np.float32(0.),c_im=np.float32(0.),c_normal=np.float32(0.),c_rel_vn=np.float32(0.),
                c_row_mean_vn=np.float32(0.),c_res_min=np.float32(0.),c_res_max_abs=np.float32(0.),
                c_efc_addr=np.int32(-1),c_efc_dim=np.int32(0),c_efc_type=np.int32(-1),
                c_active=np.bool_(False),c_loaded=np.bool_(False),c_cert_sep=np.bool_(False),c_cert_app=np.bool_(False),
                c_row_ok=np.bool_(True),c_overlap=np.bool_(False),c_invalid=np.bool_(False),c_unknown=np.bool_(False),
                udg_kind=np.int32(0),udg_idx=np.int32(-1),udg_gap=np.float32(0.),
                frc_joint=np.int32(-1),frc_excess=np.float32(0.),cmd_joint=np.int32(-1),cmd_excess=np.float32(0.),
                nf_mask=np.int32(0))
        def _mk_tpl(idx,q0):
            b8=np.zeros(8,bool);i8=np.zeros(8,np.int32);f8=np.zeros(8,np.float32)
            b23=np.zeros(23,bool);i23=np.zeros(23,np.int32);f23=np.zeros(23,np.float32)
            ms=dict(ep_seen_gt6=b8.copy(),ep_resolved_3mm=b8.copy(),ep_returned_6mm=b8.copy(),
                ep_gt6_consec=i8.copy(),ep_gt6_max_consec=i8.copy(),ep_peak_depth=f8.copy(),
                ep_dist=f8.copy(),ep_analytic=f8.copy(),ep_im=np.full(8,.001,np.float32),
                ep_normal=f8.copy(),ep_rel_vn=f8.copy(),
                c_gt3_subs=i8.copy(),c_gt6_subs=i8.copy(),c_pos_act_subs=i8.copy(),c_pos_brk_subs=i8.copy(),
                c_sep_gt6_subs=i8.copy(),c_app_gt6_subs=i8.copy(),c_peak_depth=f8.copy(),c_norm_max=f8.copy(),
                c_dist_err_max=f8.copy(),c_active_any=b8.copy(),c_loaded_any=b8.copy(),
                c_cert_sep_any=b8.copy(),c_cert_app_any=b8.copy(),
                ev_open=b8.copy(),ev_res3_consec=i8.copy(),ev_cur_peak=f8.copy(),ev_cur_dur=i8.copy(),
                ev_opened_c=i8.copy(),ev_closed_c=i8.copy(),ev_sev25_opened_c=i8.copy(),ev_sev25_closed_c=i8.copy(),
                ev_open_sev25=b8.copy(),ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy(),
                c_rsum_ratio_max=f8.copy())
            jnt=dict(c_soft_hit=b23.copy(),c_strict_hit=b23.copy(),c_hard_hit=b23.copy(),
                c_strict_subs=i23.copy(),c_exc_lo_max=f23.copy(),c_exc_hi_max=f23.copy(),
                c_active_row=b23.copy(),c_restoring=b23.copy(),c_wrong_sign=b23.copy(),
                c_outward=b23.copy(),c_inward=b23.copy(),c_returned_env=b23.copy(),ep_returned_env=b23.copy(),
                ep_q=f23.copy(),ep_qd=f23.copy(),ep_qacc=f23.copy(),ep_jlim_f=f23.copy(),
                ep_other_cf=f23.copy(),ep_qfrc_c=f23.copy(),ep_tgt_pre=f23.copy(),ep_tgt_post=f23.copy(),
                ep_pre_tau=f23.copy())
            w=dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                force_excess=np.float32(0.),command_excess=np.float32(0.),
                foot_load=np.array([150.,150.],np.float32),other_load=np.float32(0.),bw=np.float32(300.),
                ground_pen=np.float32(0.01),ground_gap=np.float32(0.01),guard_gap=np.float32(0.05),
                forbidden_gap=np.float32(0.),mapped_self_gap=np.float32(0.05),
                joint_excess=np.float32(0.),joint_exc_vec=np.zeros(23,np.float32),root_height=np.float32(0.72 if idx==4 else 0.06258398),
                root_speed=np.float32(0.),head=np.array([0.,1.05 if idx==4 else 0.10213065,0.],np.float32),
                up=np.float32(0.95 if idx==4 else 0.1))
            qp=np.full(30,q0,np.float32);qp[2]=w['root_height']
            rw={k:np.float32(0.) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
            info=dict(m1_index=np.int32(idx),m1_tick=np.int32(0),steps=np.int32(0),
                m1_history=np.zeros((10,74),np.float32),m1_raw=np.zeros(23,np.float32),
                m1_clipped=np.zeros(23,np.float32),m1_target=np.zeros(23,np.float32),
                m1_source_target=np.zeros(23,np.float32),m1_target_clamp=np.zeros(23,np.float32),
                m1_work_signed=np.zeros(23,np.float32),m1_work_pos=np.zeros(23,np.float32),
                m1_work_abs=np.zeros(23,np.float32),m1_mapped_self_gap=np.float32(0.05),
                m1_last_qd=np.zeros(23,np.float32),m1_last_force=np.zeros((2,3),np.float32),
                m1_last_height=np.float32(0.),m1_last_torque=np.zeros(23,np.float32),
                m1_chatter_run=np.zeros(23,np.int32),m1_chatter_peak=np.int32(0),
                m1_regularization=np.float32(1.),m1_substeps=np.int32(20),
                m1_physical_fault=np.bool_(False),m1_source_fault=np.bool_(False),m1_timeout=np.bool_(False),
                m1_tech_fault=np.bool_(False),m1_tech_cause_bits=np.int32(0),m1_first_tech_substep=np.int32(0),
                m1_gross_fault=np.bool_(False),m1_gross_ground_fault=np.bool_(False),
                m1_gross_self_fault=np.bool_(False),m1_hard_joint_fault=np.bool_(False),
                m1_hard_severe_root_fault=np.bool_(False),m1_shadow_self_3mm=np.bool_(False),
                m1_shadow_self_6mm=np.bool_(False),m1_shadow_pen_3mm=np.bool_(False),m1_shadow_chatter=np.bool_(False),
                m1_ordinary_reward_called=np.bool_(True),m1_emergency_penalty_applied=np.bool_(False),
                m1_raw_reward=rw,m1_weighted_reward=rw,truncation=np.float32(0.),
                m1_witness=w,m1_hf5_ms=ms,m1_hf5_jnt=jnt,m1_hf5_tech=_mk_tech_zero())
            return _WS(np.zeros(868,np.float32),_WD(qp,np.zeros(29,np.float32),np.zeros(23,np.float32),np.float32(0.)),
                       info,np.float32(0.),np.float32(0.))
        f_tpl=_mk_tpl(0,0.11);s_tpl=_mk_tpl(4,0.77)
        class _WT:
            def __init__(self,inject=True,raw_only=False):self.inject=inject;self.raw_only=raw_only;self.t=0
            def step(self,st,act):
                n=st.obs.shape[0];cur_t=self.t;self.t+=1
                tk=st.info['m1_tick']+np.int32(1);sp=st.info['steps']+np.int32(1)
                sub=np.full(n,20,np.int32);tech=np.zeros(n,bool);tbits=np.zeros(n,np.int32);tsub=np.zeros(n,np.int32)
                phys=np.zeros(n,bool);done=np.zeros(n,np.float32);ord_b=np.ones(n,bool);emg_b=np.zeros(n,bool)
                rew=np.full(n,0.25,np.float32);obs=st.obs.copy()
                # Advance end_qpos noticeably from pre_qpos so pre vs end vs post-reset are all distinct!
                end_qp=st.data.qpos+np.float32(0.33);end_qv=st.data.qvel+np.float32(0.05)
                th={k:v.copy() for k,v in st.info['m1_hf5_tech'].items()}
                for k,v in th.items():
                    if k=='c_row_ok':th[k]=np.ones_like(v)
                    elif v.dtype==bool:th[k]=np.zeros_like(v)
                    elif k in ('c_idx','c_geom0','c_geom1','c_lf0_cls','c_efc_addr','c_efc_type','udg_idx','frc_joint','cmd_joint'):
                        th[k]=np.full_like(v,-1)
                    else:th[k]=np.zeros_like(v)
                if self.inject and cur_t==0:
                    # Lane 1: env Cat A bit 5 (mapped_self_lf0_invalid) at substep 6
                    sub[1]=6;tech[1]=True;phys[1]=True;done[1]=1.0;ord_b[1]=False;rew[1]=0.0
                    tbits[1]=(1<<5);tsub[1]=6;th['first_tech_bits'][1]=(1<<5)
                    th['c_idx'][1]=3;th['c_geom0'][1]=1;th['c_geom1'][1]=2;th['c_cat'][1]=2;th['c_lf0_cls'][1]=3
                    th['c_dist'][1]=-0.004;th['c_im'][1]=0.003;th['c_invalid'][1]=True
                if self.inject and cur_t==1:
                    # Lane 2: env Cat A bit 9 (UDG floor) + bit 3 (force excess) + boundary obs nonfinite
                    sub[2]=11;tech[2]=True;phys[2]=True;done[2]=1.0;ord_b[2]=False;rew[2]=0.0
                    tbits[2]=(1<<9)|(1<<3)|(1<<8);tsub[2]=11;th['first_tech_bits'][2]=(1<<9)|(1<<3)
                    th['boundary_code'][2]=2;th['nf_mask'][2]=(1<<11)
                    th['udg_kind'][2]=1;th['udg_idx'][2]=0;th['udg_gap'][2]=-0.0045
                    th['frc_joint'][2]=4;th['frc_excess'][2]=12.5
                    th['c_normal'][2]=np.nan;th['c_res_max_abs'][2]=np.inf
                    # Lane 3: collector-only row conservation breach (substeps=10 without gross_fault/tech_fault!)
                    sub[3]=10
                rw_d={k:np.zeros(n,np.float32) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
                rw_d['orientation']=np.where(ord_b,rew,np.float32(0.))
                raw_rw={k:v.copy() for k,v in rw_d.items()}
                if self.raw_only and cur_t==0:raw_rw['height'][0]=np.nan
                info={**st.info,'m1_tick':tk,'steps':sp,'m1_substeps':sub,'m1_tech_fault':tech,
                      'm1_tech_cause_bits':tbits,'m1_first_tech_substep':tsub,'m1_physical_fault':phys,
                      'm1_ordinary_reward_called':ord_b,'m1_emergency_penalty_applied':emg_b,
                      'm1_raw_reward':raw_rw,'m1_weighted_reward':rw_d,'m1_hf5_tech':th,
                      'm1_clipped':np.clip(act,-10.,10.).astype(np.float32),
                      'm1_target':act.astype(np.float32),'m1_last_torque':(0.5*act).astype(np.float32)}
                return _WS(obs,_WD(end_qp,end_qv,st.data.ctrl,st.data.time+np.float32(0.02)),info,rew,done)
        def _mk_cstate():
            n=4
            env=jax.tree_util.tree_map(lambda f,s:np.stack([s,f,f,f],axis=0),f_tpl,s_tpl)
            # Stamp distinct pre-control qpos per lane so we can verify pre-reset capture!
            qp0=env.data.qpos.copy()
            for li in range(n):qp0[li,0]=float(10+li)
            env=_WS(env.obs,_WD(qp0,env.data.qvel,env.data.ctrl,env.data.time),env.info,env.reward,env.done)
            return dict(env_state=env,obs_norm=np.zeros((n,868),np.float32),
                norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=np.float32(5.),
                reg_scale=np.float32(1.),term_heights=np.zeros(n,np.float32),control_counter=np.int32(128),
                episode_ticks=np.zeros(n,np.int32),bilat_dwell=np.zeros(n,np.int32),rng_key=np.array([0,7],np.uint32))
        params=b.rt.humanup_m1_rma_init(jax,jp,np.array([0,19],np.uint32))
        col_inj=b.rt.humanup_m1_production_collector(
            jax,jp,_WT(inject=True),f_tpl,s_tpl,None,b.HUMANUP_M1_R2_GATES,
            num_envs=4,rollout_len=2,direct_gaussian=True,stage1_hf5=True,
            return_hf5_lane_trace=True,hf5_self_shadow_only=True,continuous_hf5_monitor=True)
        cs1,_,tel1=col_inj(_mk_cstate(),params,np.bool_(False))
        rep1,wit1=b.rt.humanup_m1_build_tech_fault_report(
            tel1,tel1['hf5_tech_buf'],unroll_idx=5,global_ctrl_start=128,
            geom_names=['floor','torso_col','left_hand_col'],joints=[f'j{i}' for i in range(23)],
            ground_prim_names=['left_foot_p0'],mapped_self_pairs=[('torso_col','left_hand_col')])
        self.assertTrue(rep1['captured_before_autoreset'])
        self.assertFalse(rep1['reintegrated'])
        self.assertEqual(rep1['detailed_witness_count'],3)
        self.assertEqual(rep1['total_offending_rows'],3)
        # Witness 0: lane 1 at control 0 (global 128), bit 5 LF0 invalid BEFORE AutoReset!
        w0=rep1['detailed_witnesses'][0]
        self.assertEqual((w0['lane_id'],w0['local_ctrl'],w0['global_ctrl'],w0['first_tech_substep']),(1,0,128,6))
        self.assertIn('mapped_self_lf0_invalid',w0['env_first_causes'])
        self.assertEqual((w0['contact_witness']['geom0_name'],w0['contact_witness']['geom1_name']),('torso_col','left_hand_col'))
        self.assertEqual(w0['contact_witness']['category'],'mapped_self')
        self.assertTrue(w0['contact_witness']['invalid'])
        self.assertAlmostEqual(float(wit1['w00__pre_qpos'][0]),11.0,places=5)
        self.assertAlmostEqual(float(wit1['w00__end_qpos'][0]),11.33,places=4)
        # Verify lane 1 WAS reset after control 0 (to template 0.11) and then stepped in control 1 (+0.33 -> 0.44 != 11.33!)
        self.assertAlmostEqual(float(cs1['env_state'].data.qpos[1,0]),0.44,places=4)
        # Witness 1: lane 2 at control 1, UDG floor + force excess + obs nonfinite boundary!
        w1=rep1['detailed_witnesses'][1]
        self.assertEqual((w1['lane_id'],w1['local_ctrl'],w1['boundary_code']),(2,1,2))
        self.assertEqual(w1['unmapped_deep_gap_witness']['kind'],'floor_prim_15')
        self.assertEqual(w1['unmapped_deep_gap_witness']['name'],'left_foot_p0')
        self.assertEqual(w1['force_command_witness']['force_joint_name'],'j4')
        self.assertIn('obs',w1['nonfinite_fields'])
        self.assertIsNone(w1['contact_witness']['normal_n'])
        self.assertIsNone(w1['contact_witness']['res_max_abs'])
        self.assertTrue(np.isnan(wit1['slot_c_normal'][1]))
        self.assertTrue(np.isposinf(wit1['slot_c_res_max_abs'][1]))
        self.assertEqual({v['kind'] for v in rep1['nonfinite_json_fields']},{'NaN','+Inf'})
        b.rt.canonical(rep1) # allow_nan=False: must succeed without destroying raw NPZ evidence
        # Witness 2: lane 3 collector-only row breach -> env_first_bits MUST remain 0 (no fabricated cause!)
        w2=rep1['detailed_witnesses'][2]
        self.assertEqual((w2['lane_id'],w2['env_first_bits'],w2['env_accum_bits']),(3,0,0))
        self.assertIn('collector_row_conservation_breach',w2['col_tech_causes'])
        # Normal no-fault path stability: 0 witnesses, 0 tech rows, identical reward/done!
        col_ok=b.rt.humanup_m1_production_collector(
            jax,jp,_WT(inject=False),f_tpl,s_tpl,None,b.HUMANUP_M1_R2_GATES,
            num_envs=4,rollout_len=2,direct_gaussian=True,stage1_hf5=True,
            return_hf5_lane_trace=True,hf5_self_shadow_only=True,continuous_hf5_monitor=True)
        cs_ok,rol_ok,tel_ok=col_ok(_mk_cstate(),params,np.bool_(False))
        u_tr_ok=cs_ok.pop('u_track')
        rep_ok,wit_ok=b.rt.humanup_m1_build_tech_fault_report(tel_ok,tel_ok['hf5_tech_buf'],unroll_idx=5,global_ctrl_start=128)
        self.assertEqual(rep_ok['detailed_witness_count'],0);self.assertEqual(rep_ok['total_offending_rows'],0)
        self.assertEqual(wit_ok,{})
        self.assertTrue(np.allclose(rol_ok['reward'],0.25))
        self.assertTrue(np.all(rol_ok['done']==0.0))
        u_sum_ok=b.rt.humanup_m1_stage1_hf5_summarize_unroll(
            tel_ok,u_tr_ok,cs_ok['env_state'],np.zeros((2,4),np.float32),np.zeros((2,4),np.float32),
            rol_ok['reward'],5,0.1,reset_fallen_rz=0.06258398,reset_fallen_hz=0.10213065,
            standing_lanes_start=1,curriculum_target_standing_frac=0.2)
        self.assertFalse(u_sum_ok['technical_fault'])
        self.assertEqual((u_sum_ok['fallen']['full20_tech'],u_sum_ok['fallen']['partial_tech']),(0,0))
        self.assertEqual(u_sum_ok['standing_exposure']['standing_lanes_start'],1)
        self.assertEqual(u_sum_ok['standing_exposure']['standing_lanes_end'],1)
        self.assertEqual(u_sum_ok['standing_exposure']['standing_dispatched'],2)
        # A raw-only nonfinite term (finite weighted/delivered reward) must trigger the actual HOLD flag.
        col_raw=b.rt.humanup_m1_production_collector(
            jax,jp,_WT(inject=False,raw_only=True),f_tpl,s_tpl,None,b.HUMANUP_M1_R2_GATES,
            num_envs=4,rollout_len=2,direct_gaussian=True,stage1_hf5=True,
            return_hf5_lane_trace=True,hf5_self_shadow_only=True,continuous_hf5_monitor=True)
        _,_,tel_raw=col_raw(_mk_cstate(),params,np.bool_(False))
        self.assertTrue(bool(np.any(tel_raw['technical'])))
        self.assertTrue(int(tel_raw['hf5_lane']['col_tech_bits'][0,0])&(1<<1))
        rep_raw,_=b.rt.humanup_m1_build_tech_fault_report(tel_raw,tel_raw['hf5_tech_buf'],unroll_idx=5,global_ctrl_start=128)
        self.assertEqual(rep_raw['total_offending_rows'],1)

    def test_hf5_ppo_standing_init_assignment_and_resume_index_preservation(self):
        # (9c) Fresh init uses humanup_m1_reset_indices: standing on FIRST 1638 lanes, exact 6554/1638 counts!
        idx=b.rt.humanup_m1_reset_indices(np,np.arange(8192,dtype=np.int32),np.float32(0.2),8192,np.zeros(8192,np.int32))
        stand_mask=(idx==4)
        self.assertEqual(int(np.sum(stand_mask)),1638)
        self.assertEqual(int(np.sum(~stand_mask)),6554)
        self.assertTrue(bool(np.all(stand_mask[:1638])))
        self.assertTrue(bool(np.all(~stand_mask[1638:])))
        self.assertTrue(bool(np.all((idx[1638:]>=0)&(idx[1638:]<=3))))

    def test_hf5_ppo_real_u4_archive_auth_fifo_reconstruct_and_mock_u5_u8_resume(self):
        # (9d-1) Pure FIFO observation reconstruction for tick 0, 1, 2, 10, 11, 25 INCLUDING clipped values (>100 / <-100)
        rng=np.random.default_rng(2026)
        default29=np.zeros(29,np.float32);ids23=np.arange(23,dtype=np.int32)
        def _sim_lane(target_tick,is_stand):
            # Step exact tr.humanup_m1_observation from reset (tick=0) through target_tick!
            base_val=0.7 if is_stand else 0.1
            hist=np.zeros((10,74),np.float32)
            # Reset (tick=0) with zero raw_action
            obs0,hist=b.tr.humanup_m1_observation(
                np,gyro=np.full(3,base_val,np.float32),quaternion_wxyz=np.array([1.,0.,0.,0.],np.float32),
                q=np.full(29,base_val,np.float32),qd=np.zeros(29,np.float32),
                default=default29,ids=ids23,raw_action=np.zeros(23,np.float32),history=hist,tick=np.int32(0))
            rst_p=hist[9].copy();obs=obs0
            for t in range(1,target_tick+1):
                g=rng.normal(0.,1.,3).astype(np.float32)
                if t in (1,2,target_tick):g[0]=500.0 if (t%2==1) else -600.0 # exercises ±100 clipping!
                ra=rng.normal(0.,1.,23).astype(np.float32)
                obs,hist=b.tr.humanup_m1_observation(
                    np,gyro=g,quaternion_wxyz=np.array([1.,0.,0.,0.],np.float32),
                    q=rng.normal(0.,0.2,29).astype(np.float32),qd=rng.normal(0.,1.,29).astype(np.float32),
                    default=default29,ids=ids23,raw_action=ra,history=hist,tick=np.int32(t))
            return obs,hist,rst_p
        ticks_cfg=[(0,False),(1,True),(2,False),(10,True),(11,False),(25,True)]
        obs_list=[];hist_list=[];fp_rst=None;sp_rst=None
        for tk,is_s in ticks_cfg:
            ob,hi,rp=_sim_lane(tk,is_s)
            obs_list.append(ob);hist_list.append(hi)
            if is_s:sp_rst=rp
            else:fp_rst=rp
        true_obs=np.stack(obs_list,axis=0);saved_hist=np.stack(hist_list,axis=0)
        t_arr=np.array([x[0] for x in ticks_cfg],np.int32)
        idx_arr=np.array([4 if x[1] else 0 for x in ticks_cfg],np.int32)
        # Without saved_oldest_old_history (old U4 boundary): ticks 0,1,2,10 MUST be 100% bit-exact!
        rec_u4,aud_u4=b.rt.humanup_m1_reconstruct_obs_from_saved_history(saved_hist,t_arr,idx_arr,fp_rst,sp_rst)
        self.assertEqual(aud_u4['n_exact_lanes'],4);self.assertEqual(aud_u4['n_approx_oldest_74d_lanes'],2)
        self.assertTrue(aud_u4['old_history_frame_reconstructed'])
        self.assertEqual(float(np.max(np.abs(rec_u4[:4]-true_obs[:4]))),0.0)
        # For tick>=11, 794D out of 868D (cur_proprio+54D zeros+old_hist[1:9]) MUST be 100% bit-exact!
        self.assertEqual(float(np.max(np.abs(rec_u4[4:,:128]-true_obs[4:,:128]))),0.0)
        self.assertEqual(float(np.max(np.abs(rec_u4[4:,202:]-true_obs[4:,202:]))),0.0)
        # With saved_oldest_old_history (future lossless U6/U8 CPs): ALL 6 ticks 100% bit-exact incl clipped!
        rec_ex,aud_ex=b.rt.humanup_m1_reconstruct_obs_from_saved_history(
            saved_hist,t_arr,idx_arr,fp_rst,sp_rst,saved_oldest_old_history=true_obs[:,128:202])
        self.assertEqual(aud_ex['n_exact_lanes'],6);self.assertEqual(aud_ex['n_approx_oldest_74d_lanes'],0)
        self.assertFalse(aud_ex['old_history_frame_reconstructed'])
        self.assertEqual(float(np.max(np.abs(rec_ex-true_obs))),0.0)

        # (9d-2) Real hQEaoBCP U4 archive authentication & negative tamper tests (when archive present locally)
        cand_u4=[os.environ.get('IARL_HUMANUP_M1_HF5_RESUME_ARCHIVE',''),
                 str(Path.home()/'Downloads'/'iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz')]
        u4_arc=next((p for p in cand_u4 if p and Path(p).is_file()),None)
        exp_m=b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA
        exp_f=b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA
        exp_s=b.HUMANUP_M1_S1_HF5_U4_RESUME_PINS['source_contract.json']
        if u4_arc is not None:
            ref_ev,lrn_a,col_a,u14_hist=b.humanup_m1_s1_hf5_u4_resume_ref(u4_arc,exp_m,exp_f,exp_s,load_arrays=True)
            self.assertEqual(ref_ev['u4_param_sha256'],b.HUMANUP_M1_S1_HF5_U4_PARAM_SHA)
            self.assertEqual(ref_ev['rejected_u5_collector_excluded_sha256'],b.HUMANUP_M1_S1_HF5_U4_REJECTED_U5_COL_SHA)
            self.assertNotEqual(ref_ev['cp_u4_collector']['sha256'],b.HUMANUP_M1_S1_HF5_U4_REJECTED_U5_COL_SHA)
            self.assertEqual(ref_ev['parent_accounting']['parent_ppo_updates'],80)
            self.assertEqual(ref_ev['parent_accounting']['parent_history_updates'],20)
            self.assertEqual(ref_ev['parent_accounting']['parent_rma_counter'],5)
            self.assertEqual(ref_ev['parent_accounting']['parent_normalizer_updates'],129)
            self.assertEqual(len(u14_hist),4) # strictly U1..U4 valid, rejected U5 excluded!
            self.assertEqual(int(lrn_a['control_counter']),128)
            self.assertAlmostEqual(float(lrn_a['norm_count']),1056769.0,places=3)
            self.assertEqual(int(np.sum(col_a['m1_index']==4)),284)
            self.assertTrue(bool(np.all(col_a['m1_index'][1638:]<4)))
            _,u4_real_aud=b.rt.humanup_m1_reconstruct_obs_from_saved_history(
                col_a['m1_history'],col_a['m1_tick'],col_a['m1_index'],
                np.zeros(74,np.float32),np.zeros(74,np.float32))
            self.assertEqual((u4_real_aud['n_tick0'],u4_real_aud['n_tick1'],u4_real_aud['n_tick2_10'],
                              u4_real_aud['n_exact_lanes'],u4_real_aud['n_approx_oldest_74d_lanes']),
                             (14,16,141,171,8021))
            del lrn_a,col_a
        # Security tests on minimal synthetic tarballs: wrong size, wrong SHA, symlink & duplicate member rejected!
        import io,json,tarfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            arc_p=Path(td)/'iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz'
            arc_p.write_bytes(b'x')
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_U4_FILE'):
                b.humanup_m1_s1_hf5_u4_resume_ref(arc_p,exp_m,exp_f,exp_s)
            with tarfile.open(arc_p,'w:gz') as tf:
                ti=tarfile.TarInfo('link');ti.type=tarfile.SYMTYPE;ti.linkname='/etc/passwd';tf.addfile(ti)
            raw_sym=arc_p.read_bytes()
            with mock.patch.object(b,'HUMANUP_M1_S1_HF5_U4_RESUME_SIZE',len(raw_sym)):
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_U4_HASH'):
                    b.humanup_m1_s1_hf5_u4_resume_ref(arc_p,exp_m,exp_f,exp_s)
                with mock.patch.object(b,'HUMANUP_M1_S1_HF5_U4_RESUME_SHA',b.rt.sha(raw_sym)):
                    with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_U4_UNSAFE'):
                        b.humanup_m1_s1_hf5_u4_resume_ref(arc_p,exp_m,exp_f,exp_s)
            with tarfile.open(arc_p,'w:gz') as tf:
                for _ in range(2):
                    ti=tarfile.TarInfo('a/b.txt');ti.size=1;tf.addfile(ti,io.BytesIO(b'x'))
            raw_dup=arc_p.read_bytes()
            with mock.patch.object(b,'HUMANUP_M1_S1_HF5_U4_RESUME_SIZE',len(raw_dup)), \
                 mock.patch.object(b,'HUMANUP_M1_S1_HF5_U4_RESUME_SHA',b.rt.sha(raw_dup)):
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_U4_MEMBER'):
                    b.humanup_m1_s1_hf5_u4_resume_ref(arc_p,exp_m,exp_f,exp_s)

        # (9d-3) Mock U5..U8 resume orchestration (clean U5..U8 complete + U6 Cat A early HOLD preserving U5 pair)
        import copy,contextlib
        from dataclasses import dataclass
        from types import SimpleNamespace
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None
        jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap
        @dataclass
        class _RD:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class _RS:
            obs:object;data:object;info:object;reward:object;done:object;metrics:object
            def replace(self,**kw):
                return _RS(kw.get('obs',self.obs),kw.get('data',self.data),kw.get('info',self.info),
                           kw.get('reward',self.reward),kw.get('done',self.done),kw.get('metrics',self.metrics))
        def _run_resume(scenario):
            with tempfile.TemporaryDirectory() as tmp:
                n_e=4;r_l=2
                p0=b.rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(b.rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
                p_u4=copy.deepcopy(p0);p_u4['std']=p_u4['std']*np.float32(0.95)
                p0_sha=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p0)))
                p4_sha=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p_u4)))
                n0_sha=b.rt.sha(np.zeros((868,),np.float32).tobytes()+np.ones((868,),np.float32).tobytes()+np.asarray(0.,np.float32).tobytes())
                ppo_o=b.rt.humanup_m1_adam_init(jax,jp,p_u4,b.rt.HUMANUP_M1_PPO_GROUPS,b.rt.HUMANUP_M1_PPO_LR)
                ppo_o['step']=np.int32(80)
                hist_o=b.rt.humanup_m1_adam_init(jax,jp,p_u4,b.rt.HUMANUP_M1_HIST_GROUPS,b.rt.HUMANUP_M1_PPO_LR)
                hist_o['step']=np.int32(20)
                # Saved U4 arrays: standing on lane 2 ONLY (must be preserved without shuffle/reset!)
                u4_lrn={}
                b.humanup_m1_flatten_pytree('params',p_u4,u4_lrn)
                b.humanup_m1_flatten_pytree('ppo_opt',ppo_o,u4_lrn)
                b.humanup_m1_flatten_pytree('hist_opt',hist_o,u4_lrn)
                nc_u4=np.float32(1+n_e*(1+r_l*4))
                u4_lrn.update(norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),
                    norm_count=nc_u4,reg_scale=np.float32(1.),term_heights=np.zeros(n_e,np.float32),
                    control_counter=np.int32(8),rma_counter=np.int32(5),
                    rng_key=np.array([1,2],np.uint32),opt_key=np.array([3,4],np.uint32),
                    unroll=np.int32(4),ppo_updates=np.int32(80),hist_updates=np.int32(20),norm_updates=np.int32(9))
                b8=np.zeros((n_e,8),bool);i8=np.zeros((n_e,8),np.int32);f8=np.zeros((n_e,8),np.float32)
                b23=np.zeros((n_e,23),bool);i23=np.zeros((n_e,23),np.int32);f23=np.zeros((n_e,23),np.float32)
                ms_u4=dict(ep_seen_gt6=b8.copy(),ep_resolved_3mm=b8.copy(),ep_returned_6mm=b8.copy(),
                    ep_gt6_consec=i8.copy(),ep_gt6_max_consec=i8.copy(),ep_peak_depth=f8.copy(),
                    ep_dist=f8.copy(),ep_analytic=f8.copy(),ep_im=np.full((n_e,8),.001,np.float32),
                    ep_normal=f8.copy(),ep_rel_vn=f8.copy(),
                    c_gt3_subs=i8.copy(),c_gt6_subs=i8.copy(),c_pos_act_subs=i8.copy(),c_pos_brk_subs=i8.copy(),
                    c_sep_gt6_subs=i8.copy(),c_app_gt6_subs=i8.copy(),c_peak_depth=f8.copy(),c_norm_max=f8.copy(),
                    c_dist_err_max=f8.copy(),c_active_any=b8.copy(),c_loaded_any=b8.copy(),
                    c_cert_sep_any=b8.copy(),c_cert_app_any=b8.copy(),
                    ev_open=b8.copy(),ev_res3_consec=i8.copy(),ev_cur_peak=f8.copy(),ev_cur_dur=i8.copy(),
                    ev_opened_c=i8.copy(),ev_closed_c=i8.copy(),ev_sev25_opened_c=i8.copy(),ev_sev25_closed_c=i8.copy(),
                    ev_open_sev25=b8.copy(),ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy(),
                    c_rsum_ratio_max=f8.copy())
                jnt_u4=dict(c_soft_hit=b23.copy(),c_strict_hit=b23.copy(),c_hard_hit=b23.copy(),
                    c_strict_subs=i23.copy(),c_exc_lo_max=f23.copy(),c_exc_hi_max=f23.copy(),
                    c_active_row=b23.copy(),c_restoring=b23.copy(),c_wrong_sign=b23.copy(),
                    c_outward=b23.copy(),c_inward=b23.copy(),c_returned_env=b23.copy(),ep_returned_env=b23.copy(),
                    ep_q=f23.copy(),ep_qd=f23.copy(),ep_qacc=f23.copy(),ep_jlim_f=f23.copy(),
                    ep_other_cf=f23.copy(),ep_qfrc_c=f23.copy(),ep_tgt_pre=f23.copy(),ep_tgt_post=f23.copy(),
                    ep_pre_tau=f23.copy())
                u4_col=dict(
                    qpos=np.full((n_e,30),0.2,np.float32),qvel=np.zeros((n_e,29),np.float32),
                    ctrl=np.zeros((n_e,23),np.float32),time=np.full((n_e,),0.16,np.float32),
                    m1_tick=np.array([0,1,5,12],np.int32),m1_index=np.array([0,1,4,2],np.int32),
                    m1_history=np.zeros((n_e,10,74),np.float32),m1_raw=np.zeros((n_e,23),np.float32),
                    m1_clipped=np.zeros((n_e,23),np.float32),m1_last_qd=np.zeros((n_e,23),np.float32),
                    m1_last_force=np.zeros((n_e,2,3),np.float32),m1_last_height=np.zeros((n_e,),np.float32),
                    m1_last_torque=np.zeros((n_e,23),np.float32),m1_chatter_run=np.zeros((n_e,23),np.int32),
                    episode_steps=np.array([0,1,5,12],np.float32),episode_ticks=np.array([0,1,5,12],np.int32),
                    term_heights=np.zeros(n_e,np.float32),control_counter=np.int32(8),reg_scale=np.float32(1.),
                    bilat_dwell=np.zeros(n_e,np.int32),rng_key=np.array([1,2],np.uint32),opt_key=np.array([3,4],np.uint32),
                    norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=nc_u4)
                b.humanup_m1_flatten_pytree('m1_hf5_ms',ms_u4,u4_col)
                b.humanup_m1_flatten_pytree('m1_hf5_jnt',jnt_u4,u4_col)
                seen_indices=[]
                class _ResEnv:
                    def __init__(self):self.call_n=0
                    def m1_reconstruct_data(self,qp,qv,ct,tm):return _RD(qp.copy(),qv.copy(),ct.copy(),tm.copy())
                    def m1_pub_witness(self,d):
                        return dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                            force_excess=np.float32(0.),command_excess=np.float32(0.),
                            foot_load=np.array([150.,150.],np.float32),other_load=np.float32(0.),bw=np.float32(300.),
                            ground_pen=np.float32(0.01),ground_gap=np.float32(0.01),guard_gap=np.float32(0.05),
                            forbidden_gap=np.float32(0.),mapped_self_gap=np.float32(0.05),
                            joint_excess=np.float32(0.),joint_exc_vec=np.zeros(23,np.float32),root_height=np.float32(0.06258398),root_speed=np.float32(0.),
                            head=np.array([0.,0.10213065,0.],np.float32),up=np.float32(0.1))
                    def m1_proprio(self,d,raw,w=None):return np.zeros(74,np.float32)
                    def reset(self,keys):
                        m=keys.shape[0]
                        b8m=np.zeros((m,8),bool);i8m=np.zeros((m,8),np.int32);f8m=np.zeros((m,8),np.float32)
                        b23m=np.zeros((m,23),bool);i23m=np.zeros((m,23),np.int32);f23m=np.zeros((m,23),np.float32)
                        ms=dict(ep_seen_gt6=b8m.copy(),ep_resolved_3mm=b8m.copy(),ep_returned_6mm=b8m.copy(),
                            ep_gt6_consec=i8m.copy(),ep_gt6_max_consec=i8m.copy(),ep_peak_depth=f8m.copy(),
                            ep_dist=f8m.copy(),ep_analytic=f8m.copy(),ep_im=np.full((m,8),.001,np.float32),
                            ep_normal=f8m.copy(),ep_rel_vn=f8m.copy(),
                            c_gt3_subs=i8m.copy(),c_gt6_subs=i8m.copy(),c_pos_act_subs=i8m.copy(),c_pos_brk_subs=i8m.copy(),
                            c_sep_gt6_subs=i8m.copy(),c_app_gt6_subs=i8m.copy(),c_peak_depth=f8m.copy(),c_norm_max=f8m.copy(),
                            c_dist_err_max=f8m.copy(),c_active_any=b8m.copy(),c_loaded_any=b8m.copy(),
                            c_cert_sep_any=b8m.copy(),c_cert_app_any=b8m.copy(),
                            ev_open=b8m.copy(),ev_res3_consec=i8m.copy(),ev_cur_peak=f8m.copy(),ev_cur_dur=i8m.copy(),
                            ev_opened_c=i8m.copy(),ev_closed_c=i8m.copy(),ev_sev25_opened_c=i8m.copy(),ev_sev25_closed_c=i8m.copy(),
                            ev_open_sev25=b8m.copy(),ev_near_rsum_open=b8m.copy(),ep_any_sev25=b8m.copy(),
                            c_rsum_ratio_max=f8m.copy())
                        jnt=dict(c_soft_hit=b23m.copy(),c_strict_hit=b23m.copy(),c_hard_hit=b23m.copy(),
                            c_strict_subs=i23m.copy(),c_exc_lo_max=f23m.copy(),c_exc_hi_max=f23m.copy(),
                            c_active_row=b23m.copy(),c_restoring=b23m.copy(),c_wrong_sign=b23m.copy(),
                            c_outward=b23m.copy(),c_inward=b23m.copy(),c_returned_env=b23m.copy(),ep_returned_env=b23m.copy(),
                            ep_q=f23m.copy(),ep_qd=f23m.copy(),ep_qacc=f23m.copy(),ep_jlim_f=f23m.copy(),
                            ep_other_cf=f23m.copy(),ep_qfrc_c=f23m.copy(),ep_tgt_pre=f23m.copy(),ep_tgt_post=f23m.copy(),
                            ep_pre_tau=f23m.copy())
                        w=dict(valid=np.ones(m,bool),unknown=np.zeros(m,np.int32),no_external=np.ones(m,bool),
                            force_excess=np.zeros(m,np.float32),command_excess=np.zeros(m,np.float32),
                            foot_load=np.full((m,2),150.,np.float32),other_load=np.zeros(m,np.float32),
                            bw=np.full(m,300.,np.float32),ground_pen=np.full(m,0.01,np.float32),
                            ground_gap=np.full(m,0.01,np.float32),guard_gap=np.full(m,0.05,np.float32),
                            forbidden_gap=np.zeros(m,np.float32),mapped_self_gap=np.full(m,0.05,np.float32),
                            joint_excess=np.zeros(m,np.float32),joint_exc_vec=np.zeros((m,23),np.float32),
                            root_height=np.array([0.06258398,0.06258398,0.06258398,0.06258398,0.72],np.float32)[:m],
                            root_speed=np.zeros(m,np.float32),
                            head=np.stack([np.zeros(m,np.float32),np.array([0.10213065,0.10213065,0.10213065,0.10213065,1.05],np.float32)[:m],np.zeros(m,np.float32)],axis=-1),
                            up=np.full(m,0.1,np.float32))
                        rw={k:np.zeros(m,np.float32) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
                        th=dict(first_tech_bits=np.zeros(m,np.int32),boundary_code=np.zeros(m,np.int32),
                            c_idx=np.full(m,-1,np.int32),c_geom0=np.full(m,-1,np.int32),c_geom1=np.full(m,-1,np.int32),
                            c_cat=np.zeros(m,np.int32),c_lf0_cls=np.full(m,-1,np.int32),
                            c_dist=np.zeros(m,np.float32),c_im=np.zeros(m,np.float32),c_normal=np.zeros(m,np.float32),
                            c_rel_vn=np.zeros(m,np.float32),c_row_mean_vn=np.zeros(m,np.float32),
                            c_res_min=np.zeros(m,np.float32),c_res_max_abs=np.zeros(m,np.float32),
                            c_efc_addr=np.full(m,-1,np.int32),c_efc_dim=np.zeros(m,np.int32),c_efc_type=np.full(m,-1,np.int32),
                            c_active=np.zeros(m,bool),c_loaded=np.zeros(m,bool),c_cert_sep=np.zeros(m,bool),
                            c_cert_app=np.zeros(m,bool),c_row_ok=np.ones(m,bool),c_overlap=np.zeros(m,bool),
                            c_invalid=np.zeros(m,bool),c_unknown=np.zeros(m,bool),
                            udg_kind=np.zeros(m,np.int32),udg_idx=np.full(m,-1,np.int32),udg_gap=np.zeros(m,np.float32),
                            frc_joint=np.full(m,-1,np.int32),frc_excess=np.zeros(m,np.float32),
                            cmd_joint=np.full(m,-1,np.int32),cmd_excess=np.zeros(m,np.float32),nf_mask=np.zeros(m,np.int32))
                        info=dict(m1_index=np.arange(m,dtype=np.int32),m1_tick=np.zeros(m,np.int32),steps=np.zeros(m,np.float32),
                            m1_history=np.zeros((m,10,74),np.float32),m1_raw=np.zeros((m,23),np.float32),
                            m1_clipped=np.zeros((m,23),np.float32),m1_target=np.zeros((m,23),np.float32),
                            m1_source_target=np.zeros((m,23),np.float32),m1_target_clamp=np.zeros((m,23),np.float32),
                            m1_work_signed=np.zeros((m,23),np.float32),m1_work_pos=np.zeros((m,23),np.float32),
                            m1_work_abs=np.zeros((m,23),np.float32),m1_mapped_self_gap=np.full(m,0.05,np.float32),
                            m1_last_qd=np.zeros((m,23),np.float32),m1_last_force=np.zeros((m,2,3),np.float32),
                            m1_last_height=np.zeros(m,np.float32),m1_last_torque=np.zeros((m,23),np.float32),
                            m1_chatter_run=np.zeros((m,23),np.int32),m1_chatter_peak=np.zeros(m,np.int32),
                            m1_regularization=np.ones(m,np.float32),m1_substeps=np.full(m,20,np.int32),
                            m1_physical_fault=np.zeros(m,bool),m1_source_fault=np.zeros(m,bool),m1_timeout=np.zeros(m,bool),
                            m1_tech_fault=np.zeros(m,bool),m1_tech_cause_bits=np.zeros(m,np.int32),
                            m1_first_tech_substep=np.zeros(m,np.int32),
                            m1_gross_fault=np.zeros(m,bool),m1_gross_ground_fault=np.zeros(m,bool),
                            m1_gross_self_fault=np.zeros(m,bool),m1_hard_joint_fault=np.zeros(m,bool),
                            m1_hard_severe_root_fault=np.zeros(m,bool),m1_shadow_self_3mm=np.zeros(m,bool),
                            m1_shadow_self_6mm=np.zeros(m,bool),m1_shadow_pen_3mm=np.zeros(m,bool),m1_shadow_chatter=np.zeros(m,bool),
                            m1_ordinary_reward_called=np.ones(m,bool),m1_emergency_penalty_applied=np.zeros(m,bool),
                            m1_raw_reward=rw,m1_weighted_reward=rw,truncation=np.zeros(m,np.float32),
                            m1_witness=w,m1_hf5_ms=ms,m1_hf5_jnt=jnt,m1_hf5_tech=th)
                        return _RS(np.zeros((m,868),np.float32),
                            _RD(np.zeros((m,30),np.float32),np.zeros((m,29),np.float32),np.zeros((m,23),np.float32),np.zeros(m,np.float32)),
                            info,np.zeros(m,np.float32),np.zeros(m,np.float32),dict(reward=np.zeros(m,np.float32)))
                    def step(self,st,act):
                        self.call_n+=1;n=st.obs.shape[0]
                        if self.call_n==1:seen_indices.append(st.info['m1_index'].copy())
                        assert st.info['steps'].dtype==np.float32, 'restored wrapper steps dtype drift'
                        tk=st.info['m1_tick']+np.int32(1);sp=st.info['steps']+np.float32(1)
                        sub=np.full(n,20,np.int32);tech=np.zeros(n,bool);tbits=np.zeros(n,np.int32);tsub=np.zeros(n,np.int32)
                        phys=np.zeros(n,bool);done=np.zeros(n,np.float32);ord_b=np.ones(n,bool);emg_b=np.zeros(n,bool)
                        rew=np.full(n,0.1,np.float32)
                        th={k:v.copy() for k,v in st.info['m1_hf5_tech'].items()}
                        if scenario=='u6_cat_a_hold' and self.call_n==3: # first step of U6!
                            sub[0]=7;tech[0]=True;phys[0]=True;done[0]=1.0;ord_b[0]=False;rew[0]=0.0
                            tbits[0]=(1<<6);tsub[0]=7;th['first_tech_bits'][0]=(1<<6);th['c_cat'][0]=1;th['c_invalid'][0]=True
                        rw={k:np.zeros(n,np.float32) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
                        rw['orientation']=np.where(ord_b,rew,np.float32(0.))
                        info={**st.info,'m1_tick':tk,'steps':sp,'m1_substeps':sub,'m1_tech_fault':tech,
                              'm1_tech_cause_bits':tbits,'m1_first_tech_substep':tsub,'m1_physical_fault':phys,
                              'm1_ordinary_reward_called':ord_b,'m1_emergency_penalty_applied':emg_b,
                              'm1_raw_reward':rw,'m1_weighted_reward':rw,'m1_hf5_tech':th,
                              'm1_clipped':np.clip(act,-10.,10.).astype(np.float32)}
                        return _RS(st.obs.copy(),_RD(st.data.qpos,st.data.qvel,st.data.ctrl,st.data.time+np.float32(0.02)),
                                   info,rew,done,st.metrics)
                fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
                fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
                fake_m=SimpleNamespace(opt=SimpleNamespace(iterations=3,ls_iterations=5,cone=0,timestep=b.tr.HUMANUP_M1_PHYSICS_DT))
                lim=np.tile(np.array([-1.,1.],np.float64),(23,1))
                raw_b_f=dict(stage1_hf_map=True,guard_self_coverage_verified=True,stage1_hf_profile='hf4_upper_support',
                    limits=lim.tolist(),source_reward_limits=lim.tolist(),joints=[f'j{i}' for i in range(23)],caps=[50.]*23)
                raw_b_run=dict(raw_b_f,stage1_hf_profile='hf5_self_margin',mapped_self_pair_indices=list(range(8)),
                    mapped_self_pairs=[f'p{i}' for i in range(8)])
                model_f_sha=b.rt.sha(b.rt.canonical(raw_b_f));model_run_sha=b.rt.sha(b.rt.canonical(raw_b_run))
                mdiff=dict(verified=True);mdiff_sha=b.rt.sha(b.rt.canonical(mdiff))
                trt=dict(effective_binding_sha256='x',ok=True);trt_sha=b.rt.sha(b.rt.canonical(trt))
                def _win_write(path,data):
                    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
                    try:os.write(fd,data)
                    finally:os.close(fd)
                bank=dict(qpos=np.vstack([np.full((4,30),0.1,np.float64),np.full((1,30),0.72,np.float64)]),
                          qvel=np.zeros((5,29),np.float64),ctrl=np.zeros((5,23),np.float64))
                tmp_b=Path(tmp)/'_bcheck';tmp_b.mkdir()
                with mock.patch.object(b.rt,'write',side_effect=_win_write):
                    b.save_npz(tmp_b,'teacher_reset_bank.npz',bank)
                bank_sha=b.rt.sha((tmp_b/'teacher_reset_bank.npz').read_bytes())
                def _fake_git(*a):
                    if a==('rev-parse','HEAD'):return b.HUMANUP_M1_S1_HF5_PPO_PARENT
                    if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
                    if a[:2]==('status','--porcelain'):return ''
                    if a==('hash-object','research/active_recovery/terrain_recovery.py'):return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
                    raise AssertionError(a)
                dag_called=[]
                def _fake_ppo(jx,jp_,p,o,fb,k,ctr):
                    p2=copy.deepcopy(p);p2['std']=p2['std']*np.float32(0.995)
                    o2=copy.deepcopy(o);o2['step']=o2['step']+np.int32(2)
                    return p2,o2,ctr+np.int32(1),dict(loss=np.float32(0.1),kl_mean=np.float32(0.005),lr_after=o2['lr'],updates=np.int32(2))
                def _fake_dag(*a,**kw):
                    dag_called.append(1);raise AssertionError('DAGGER_MUST_NOT_RUN_ON_U5_U8_RESUME')
                def _fake_eval(*a,**kw):
                    ep=dict(lane=0,stratum='fallen',deterministic=True,survival_controls=2,valid_nonfatal_controls=2,
                        fatal=False,timeout=True,technical_ok=True,nf_max_root_z=0.1,nf_max_head_z=0.15,nf_max_up=0.2,
                        max_upright_bilateral_dwell=0,return_sum=0.2,unsupported_fallen_to_standing=False,
                        overlap_clean_getup=False,final_upright_bilateral_dwell=0,standing_retained_with_bilat=False)
                    act_d=dict(decision_gates=dict(any_technical_fault=False,row_violation_counts={},invalid_episode_lanes=[]),
                        fallen_det=ep,standing_det=ep,episodes=[ep])
                    raw_t=dict(qpos=np.zeros((2,1,30),np.float32),qvel=np.zeros((2,1,29),np.float32),
                        time=np.zeros((2,1),np.float32),latent_z=np.zeros((2,1,23),np.float32),
                        a_env=np.zeros((2,1,23),np.float32),a_clipped=np.zeros((2,1,23),np.float32),
                        executed_target=np.zeros((2,1,23),np.float32),torque=np.zeros((2,1,23),np.float32),
                        foot_load=np.zeros((2,1,2),np.float32),other_load=np.zeros((2,1),np.float32),
                        root_z=np.zeros((2,1),np.float32),head_z=np.zeros((2,1),np.float32),
                        up=np.zeros((2,1),np.float32),valid=np.ones((2,1),bool),
                        fatal=np.zeros((2,1),bool),timeout=np.zeros((2,1),bool),substeps=np.full((2,1),20,np.int8))
                    return dict(privileged=act_d,history=copy.deepcopy(act_d)),dict(privileged=raw_t,history=copy.deepcopy(raw_t))
                u4_ref_mock=dict(
                    archive_sha256=b.HUMANUP_M1_S1_HF5_U4_RESUME_SHA,
                    parent_plan_sha256=b.HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST,
                    u4_param_sha256=p4_sha,
                    u4_state=dict(unroll=4,control_counter=8,committed_ppo_rows=32,
                        ppo_updates=80,history_updates=20,rma_counter=5,normalizer_updates=9,
                        normalizer_count=float(nc_u4),reg_scale=1.0,ppo_lr=1e-3,hist_lr=1e-3,standing_lanes_at_u4=1),
                    parent_accounting=dict(
                        parent_collected_unrolls=5,parent_completed_unrolls=4,
                        parent_committed_ppo_trained_rows=32,parent_discarded_u5_rows=8,
                        parent_physical_dispatched_controls=40,parent_physical_actual_substeps=800,
                        parent_ppo_updates=80,parent_history_updates=20,parent_rma_counter=5,
                        parent_normalizer_updates=9))
                pins_patch={**b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS,'model_diff_vs_f.json':mdiff_sha,'control_treatment.json':trt_sha}
                patches=[
                    mock.patch.object(b.rt,'write',side_effect=_win_write),
                    mock.patch.object(b.rt,'STORAGE',Path(tmp)),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_ENVS',n_e),
                    mock.patch.object(b.rt,'HUMANUP_M1_STAGE1_ENV_MAP_FALLEN',3),
                    mock.patch.object(b.rt,'HUMANUP_M1_STAGE1_ENV_MAP_STANDING',1),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_ROLLOUT',r_l),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_EPOCHS',1),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_MINIBATCHES',2),
                    mock.patch.object(b.rt,'HUMANUP_M1_PPO_MICROBATCHES',1),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_PPO_UNROLLS',8),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_PPO_RESUME_CHECKPOINTS',(6,8)),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA',model_f_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA',model_run_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_PINS',pins_patch),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF4_REF_BANK_SHA',bank_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_INIT_PARAM_SHA',p0_sha),
                    mock.patch.object(b,'HUMANUP_M1_S1_HF5_INIT_NORM_SHA',n0_sha),
                    mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(a=1),bank,None,trt,dict(),fake_src,fake_r5_plan)),
                    mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())),
                    mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)),
                mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=dict(
                    historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
                    verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
                    historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                        stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
                    active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                        XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
                    parent_env_mutated=False,native_imported_in_verifier=False)),
                    mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)),
                    mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])),
                    mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())),
                    mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')),
                    mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')),
                    mock.patch.object(b,'humanup_m1_s1_hf5_u4_resume_ref',side_effect=lambda *a,**kw:(u4_ref_mock,u4_lrn,u4_col,[]) if kw.get('load_arrays') else u4_ref_mock),
                    mock.patch.object(b,'humanup_m1_native_import',return_value=(fake_r5_plan['native'],jax,jp,None,lambda e,**k:e,lambda e:e)),
                    mock.patch.object(b,'humanup_m1_key_bank',return_value=np.zeros((5,2),np.uint32)),
                    mock.patch.object(b,'load_model',side_effect=[(None,fake_m,raw_b_f),(None,fake_m,raw_b_run)]),
                    mock.patch.object(b,'humanup_m1_compare_compiled_models_f_vs_hf5',return_value=mdiff),
                    mock.patch.object(b,'humanup_m1_r43_treatment',return_value=(raw_b_run,trt)),
                    mock.patch.object(b.tr,'humanup_m1_audit_and_repair_reset_bank',return_value=(bank,dict(correction_applied=False,byte_identical_to_parent=True))),
                    mock.patch.object(b.rt,'humanup_m1_stage1_joint_envelope',return_value=(np.ones(23,np.float32),{})),
                    mock.patch.object(b.rt,'humanup_m1_body_ground_groups',return_value=(np.zeros(2,np.int32),{})),
                    mock.patch.object(b.rt,'humanup_m1_native_environment',return_value=(_ResEnv(),{})),
                    mock.patch.object(b.rt,'humanup_m1_ppo_update',side_effect=_fake_ppo),
                    mock.patch.object(b.rt,'humanup_m1_dagger_update',side_effect=_fake_dag),
                    mock.patch.object(b.rt,'humanup_m1_evaluate_policy',side_effect=_fake_eval),
                    mock.patch.object(b.rt,'git',side_effect=_fake_git),
                    mock.patch.object(b.subprocess,'check_output',return_value=(b.HUMANUP_COMMIT+'\n').encode()),
                    mock.patch.object(b.subprocess,'run',return_value=SimpleNamespace(returncode=0)),
                    mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'b'*64,
                    'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                    'XLA_PYTHON_CLIENT_ALLOCATOR':'default'})]
                with contextlib.ExitStack() as stk:
                    for p_ctx in patches:stk.enter_context(p_ctx)
                    buf1=io.StringIO()
                    with mock.patch('sys.stdout',buf1):
                        b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin','u4arc'],mode='resume-plan')
                    self.assertIn('IARL_HUMANUP_M1_HF5_RESUME_PLAN_ZERO_NATIVE=1',buf1.getvalue())
                    dig=[l.split('=',1)[1] for l in buf1.getvalue().splitlines() if l.startswith('IARL_HUMANUP_M1_RUN_SHA256=')][0]
                    # Stale parent digest MUST fail BEFORE native import!
                    with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                        b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin','u4arc',b.HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST],mode='resume-run')
                    buf2=io.StringIO()
                    with mock.patch('sys.stdout',buf2):
                        b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin','u4arc',dig],mode='resume-run')
                    slot_p=Path(tmp)/('iarl_humanup_m1_s1_hf5_ppo_resume_'+dig)
                    comp=json.loads((slot_p/'complete.json').read_text(encoding='utf-8'))
                    files={p.name for p in slot_p.iterdir()}
                    extra={}
                    for fn in ('cp_u6_0012_48_collector.npz','collector_state_resume.npz','hold_committed_learner.npz','hold_committed_collector.npz'):
                        if (slot_p/fn).exists():
                            with np.load(slot_p/fn,allow_pickle=False) as d:
                                extra[fn]={k:d[k].copy() for k in d.files}
                    return comp,files,seen_indices,dag_called,extra
        # Clean U5..U8 continuation
        c_ok,f_ok,idx_ok,dag_ok,ex_ok=_run_resume('clean_u5_u8')
        self.assertEqual(c_ok['status'],'RUN_COMPLETE_REVIEW_SCIENCE')
        self.assertEqual(dag_ok,[]) # ZERO duplicate it0 / DAgger updates!
        self.assertIsNone(c_ok['u1_pre_sgd_validation']) # NO repeated U1 pure-grad!
        self.assertTrue(np.array_equal(idx_ok[0],np.array([0,1,4,2],np.int32))) # exact m1_index preserved!
        self.assertEqual((c_ok['run_completed_unrolls'],c_ok['parent_completed_unrolls'],c_ok['completed_unrolls']),(4,4,8))
        self.assertEqual((c_ok['run_committed_ppo_updates'],c_ok['parent_ppo_updates'],c_ok['committed_ppo_updates']),(8,80,88))
        self.assertEqual((c_ok['run_committed_history_updates'],c_ok['committed_history_updates']),(0,20))
        self.assertEqual(c_ok['rma_counter'],9)
        self.assertIn('cp_u6_0012_48.npz',f_ok);self.assertIn('cp_u6_0012_48_collector.npz',f_ok)
        self.assertIn('cp_u8_0016_64.npz',f_ok);self.assertIn('collector_state_resume.npz',f_ok)
        self.assertIn('obs_oldest_old_history',ex_ok['cp_u6_0012_48_collector.npz'])
        self.assertIn('obs_oldest_old_history',ex_ok['collector_state_resume.npz'])
        # U5 clean + U6 Cat A -> HOLD_PPO_TECHNICAL preserving exact U5 committed pair separately from halted U6!
        c_h,f_h,_,dag_h,ex_h=_run_resume('u6_cat_a_hold')
        self.assertEqual(c_h['status'],'HOLD_PPO_TECHNICAL');self.assertEqual(dag_h,[])
        self.assertEqual((c_h['run_collected_unrolls'],c_h['run_completed_unrolls'],c_h['completed_unrolls']),(2,1,5))
        self.assertEqual((c_h['run_committed_ppo_updates'],c_h['committed_ppo_updates']),(2,82))
        self.assertIn('technical_fault_report.json',f_h);self.assertIn('fault_witness.npz',f_h)
        self.assertIn('hold_committed_learner.npz',f_h);self.assertIn('hold_committed_collector.npz',f_h)
        self.assertIn('hold_committed_pair_receipt.json',f_h)
        self.assertTrue(c_h['collector_resume']['collector_from_halted_unroll'])
        self.assertTrue(c_h['collector_resume']['do_not_pair_with_committed_learner_for_resume'])
        # Verify hold_committed_learner & hold_committed_collector match U5 boundary (NOT halted U6!)
        self.assertEqual(int(ex_h['hold_committed_learner.npz']['control_counter']),
                         int(ex_h['hold_committed_collector.npz']['control_counter']))
        self.assertEqual(int(ex_h['hold_committed_learner.npz']['norm_updates']),11)
        self.assertEqual(int(ex_h['collector_state_resume.npz']['control_counter']),12)

    def test_hf5_ppo_launcher_resume_and_review_archive_contract(self):
        # (9e) Verify launcher tokens, path fallbacks, and lossless full vs lightweight review archive packaging!
        sh=Path(__file__).resolve().with_name('iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        for tok in ('--resume-plan','--resume-run','--extend-plan','--extend-run',
                    'IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE','IARL_HUMANUP_M1_HF5_EXTEND_SHA256','IARL_HUMANUP_M1_HF5_RESUME_ARCHIVE',
                    '$HOME/Downloads/iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz',
                    'IARL_HUMANUP_M1_HF5_RESUME_PLAN_ZERO_NATIVE=1',
                    'review_manifest.json','.review.tar.gz','HUMANUP_M1_REVIEW_ARCHIVE',
                    'NOT_FOR_RESUME_MISSING_FULL_CHECKPOINT_PAIR','ARCHIVE_FREE_DISK_LOW',
                    'cp_u6_0192_1572864.npz','cp_u6_0192_1572864_collector.npz','cp_u6_receipt.json'):
            self.assertIn(tok,sh)
        # Execute exact review_manifest + dual-tar exclusion logic on synthetic work + slot directories
        import fnmatch,hashlib,json,tarfile
        with tempfile.TemporaryDirectory() as tmp:
            st=Path(tmp);wk=st/'iarl_work';sl=st/'iarl_slot';(wk/'tmp').mkdir(parents=True);sl.mkdir()
            (wk/'status.txt').write_text('EXIT_CODE=0\n',encoding='utf-8')
            (wk/'tmp'/'scratch.bin').write_bytes(b'ignore')
            (sl/'complete.json').write_text('{"status":"RUN_COMPLETE_REVIEW_SCIENCE"}\n',encoding='utf-8')
            (sl/'fault_witness.npz').write_bytes(b'WITNESS')
            (sl/'cp_u6_0192_1572864.npz').write_bytes(b'HEAVY_LRN'*100)
            (sl/'cp_u6_0192_1572864_collector.npz').write_bytes(b'HEAVY_COL'*100)
            (sl/'collector_state_resume.npz').write_bytes(b'HEAVY_RES'*100)
            (sl/'hold_committed_learner.npz').write_bytes(b'HEAVY_HLD'*100)
            excl_pats=('cp_*.npz','collector_state_*.npz','hold_committed_*.npz')
            entries=[]
            for rn in ('iarl_work','iarl_slot'):
                for p in sorted((st/rn).rglob('*')):
                    rel=p.relative_to(st).as_posix()
                    if rel=='iarl_work/tmp' or rel.startswith('iarl_work/tmp/') or not p.is_file():continue
                    data=p.read_bytes();is_ex=(rn=='iarl_slot' and any(fnmatch.fnmatch(p.name,pat) for pat in excl_pats))
                    entries.append(dict(path=rel,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                        included_in_review_archive=(not is_ex),
                        exclusion_reason=('heavy_checkpoint_or_collector_npz_retained_in_full_archive' if is_ex else None)))
            man=dict(schema='IARL_HUMANUP_M1_STAGE1_HF5_REVIEW_MANIFEST_1',
                review_archive_usage_warning='NOT_FOR_RESUME_MISSING_FULL_CHECKPOINT_PAIR',
                included_count=sum(1 for e in entries if e['included_in_review_archive']),
                excluded_count=sum(1 for e in entries if not e['included_in_review_archive']),members=entries)
            (wk/'review_manifest.json').write_text(json.dumps(man,sort_keys=True),encoding='utf-8')
            full_t=st/'full.tar.gz';rev_t=st/'rev.review.tar.gz'
            with tarfile.open(full_t,'w:gz') as tf:
                for rn in ('iarl_work','iarl_slot'):
                    for p in sorted((st/rn).rglob('*')):
                        rel=p.relative_to(st).as_posix()
                        if rel=='iarl_work/tmp' or rel.startswith('iarl_work/tmp/') or not p.is_file():continue
                        tf.add(p,arcname=rel)
            with tarfile.open(rev_t,'w:gz') as tf:
                for rn in ('iarl_work','iarl_slot'):
                    for p in sorted((st/rn).rglob('*')):
                        rel=p.relative_to(st).as_posix()
                        if rel=='iarl_work/tmp' or rel.startswith('iarl_work/tmp/') or not p.is_file():continue
                        if rn=='iarl_slot' and any(fnmatch.fnmatch(p.name,pat) for pat in excl_pats):continue
                        tf.add(p,arcname=rel)
            with tarfile.open(full_t,'r:gz') as tf:full_names=set(tf.getnames())
            with tarfile.open(rev_t,'r:gz') as tf:rev_names=set(tf.getnames())
            self.assertIn('iarl_slot/cp_u6_0192_1572864.npz',full_names)
            self.assertIn('iarl_slot/collector_state_resume.npz',full_names)
            self.assertNotIn('iarl_slot/cp_u6_0192_1572864.npz',rev_names)
            self.assertNotIn('iarl_slot/cp_u6_0192_1572864_collector.npz',rev_names)
            self.assertNotIn('iarl_slot/collector_state_resume.npz',rev_names)
            self.assertNotIn('iarl_slot/hold_committed_learner.npz',rev_names)
            self.assertIn('iarl_slot/complete.json',rev_names)
            self.assertIn('iarl_slot/fault_witness.npz',rev_names)
            self.assertIn('iarl_work/review_manifest.json',rev_names)
            self.assertEqual((man['included_count'],man['excluded_count']),(3,4))

    def test_hf5_ppo_extend_floor_res_tol_monitor_and_global_partial_history_u21(self):
        import contextlib,copy,io,json
        from dataclasses import dataclass
        from types import SimpleNamespace
        from unittest import mock
        # (1) Monitor pre-SGD validation of floor_res_tol_* fields
        def _mk_u(f_extra=None,s_extra=None):
            f_s=dict(dispatched=2000,full20=2000,partial=0,ordinary_reward_calls=2000,emergency_penalty_calls=0,
                gross_fault=0,gross_self=0,tech_invalid=0,full20_ordinary=2000,partial_ordinary=0,
                full20_emergency=0,partial_emergency=0,full20_tech=0,partial_tech=0,rew_emergency_total=0.0,
                gross_rate_of_at_risk_lanes=0.0,unroll_survive_all_steps_rate=1.0,
                milestones=dict(m_dwell3_lanes=5,e_dwell3_lanes=2,e_dwell3_with_sev25_frac=0.0))
            s_s=dict(dispatched=200,full20=200,partial=0,ordinary_reward_calls=200,emergency_penalty_calls=0,
                gross_fault=0,gross_self=0,tech_invalid=0,full20_ordinary=200,partial_ordinary=0,
                full20_emergency=0,partial_emergency=0,full20_tech=0,partial_tech=0,rew_emergency_total=0.0,
                gross_rate_of_at_risk_lanes=0.0)
            if f_extra:f_s.update(f_extra)
            if s_extra:s_s.update(s_extra)
            return dict(unroll=9,technical_fault=False,row_conservation_violations={},fallen=f_s,standing=s_s,
                advantage_diagnostics=dict(adv_raw_sev25_minus_clean=0.0),
                self_event_monitor=dict(lanes_sev25_any=0,lanes_sev25_unresolved_term_or_end=0,
                    lanes_near_rsum_unresolved_term_or_end=0,time_aligned_witnesses=[]))
        def _frt(c=0,sc=0,ac=0,ctrl=0,sctrl=0,actrl=0,neg=0.0,tau=0.0,rat=0.0):
            return dict(floor_res_tol_contacts=c,floor_res_tol_sep_contacts=sc,floor_res_tol_app_contacts=ac,
                        floor_res_tol_controls=ctrl,floor_res_tol_sep_controls=sctrl,floor_res_tol_app_controls=actrl,
                        floor_res_tol_neg_max=neg,floor_res_tol_tau_max=tau,floor_res_tol_ratio_max=rat)
        z_frt=_frt()
        # Missing fields rejected when require_floor_res_tol=True
        m_miss=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u()],require_floor_res_tol=True)
        self.assertEqual(m_miss['status'],'HOLD_PPO_TECHNICAL')
        self.assertIn('floor_res_tol_missing_fields',m_miss['reason'])
        # Clean zero accepted -> CONTINUE without allowance flags
        m_zero=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(z_frt,z_frt)],require_floor_res_tol=True)
        self.assertEqual(m_zero['status'],'CONTINUE')
        self.assertNotIn('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_USED',m_zero['review_flags'])
        self.assertNotIn('BOUNDED_FLOOR_RESIDUAL_APPROACHING_USED',m_zero['review_flags'])
        # Valid separating-only -> USED flag, NOT APPROACHING flag!
        m_sep=b.humanup_m1_stage1_hf5_ppo_monitor(
            [_mk_u(_frt(3,3,0,2,2,0,2.104044e-5,1e-4,0.2104),z_frt)],require_floor_res_tol=True)
        self.assertEqual(m_sep['status'],'CONTINUE')
        self.assertIn('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_USED',m_sep['review_flags'])
        self.assertNotIn('BOUNDED_FLOOR_RESIDUAL_APPROACHING_USED',m_sep['review_flags'])
        # Valid U11 approaching (6.866e-5 <= 1e-4) AND scaled (2.5e-4 <= 4e-4) -> CONTINUE + USED + APPROACHING (old 5e-5 NOT stale!)
        m_app=b.humanup_m1_stage1_hf5_ppo_monitor(
            [_mk_u(_frt(1,0,1,1,0,1,6.866455e-5,1e-4,0.68665),z_frt)],require_floor_res_tol=True)
        self.assertEqual(m_app['status'],'CONTINUE')
        self.assertIn('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_USED',m_app['review_flags'])
        self.assertIn('BOUNDED_FLOOR_RESIDUAL_APPROACHING_USED',m_app['review_flags'])
        self.assertNotIn('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_HIGH_FREQ',m_app['review_flags'])
        m_scl=b.humanup_m1_stage1_hf5_ppo_monitor(
            [_mk_u(_frt(2,1,1,1,1,1,2.5e-4,4.0e-4,0.625),z_frt)],require_floor_res_tol=True)
        self.assertEqual(m_scl['status'],'CONTINUE')
        # High frequency (>=10 controls OR >0.1% of dispatched -> 3/2200=0.136%) emits HIGH_FREQ review flag!
        m_hf=b.humanup_m1_stage1_hf5_ppo_monitor(
            [_mk_u(_frt(3,3,0,3,3,0,2.104044e-5,1e-4,0.2104),z_frt)],require_floor_res_tol=True)
        self.assertIn('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_HIGH_FREQ',m_hf['review_flags'])
        # Exact FP32 hard cap (5e-4) accepted; >5e-4, tau<1e-4, neg>tau, ratio>1, sum mismatch, NaN, zero-mismatch, bool ALL rejected!
        cap32=float(np.float32(5e-4))
        m_cap=b.humanup_m1_stage1_hf5_ppo_monitor(
            [_mk_u(_frt(1,1,0,1,1,0,cap32,cap32,1.0),z_frt)],require_floor_res_tol=True)
        self.assertEqual(m_cap['status'],'CONTINUE')
        for bad_f,tag in (
            (_frt(1,1,0,1,1,0,5.01e-4,5.0e-4,1.0),'floor_res_tol_max_bounds'),
            (_frt(1,1,0,1,1,0,1.5e-4,1.0e-4,0.9),'floor_res_tol_scale_inconsistent'),
            (_frt(1,1,0,1,1,0,5e-5,5e-5,1.0),'floor_res_tol_scale_inconsistent'),
            (_frt(1,1,0,1,1,0,5e-5,1e-4,1.05),'floor_res_tol_max_bounds'),
            (_frt(1,1,0,1,1,0,float('nan'),1e-4,0.5),'floor_res_tol_max_bounds'),
            (_frt(2,1,0,1,1,0,1e-5,1e-4,0.1),'floor_res_tol_count_bounds'),
            (_frt(1,1,0,2,1,0,1e-5,1e-4,0.1),'floor_res_tol_count_bounds'),
            (_frt(2001,2001,0,2001,2001,0,1e-5,1e-4,0.1),'floor_res_tol_count_bounds'),
            (_frt(1,1,0,1,1,0,0.0,1e-4,0.0),'floor_res_tol_zero_consistency'),
            (_frt(0,0,0,0,0,0,1e-6,0.0,0.0),'floor_res_tol_zero_consistency'),
            (_frt(True,1,0,1,1,0,1e-6,1e-4,0.01),'floor_res_tol_invalid_type'),
        ):
            m_b=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_u(bad_f,z_frt)],require_floor_res_tol=True)
            self.assertEqual(m_b['status'],'HOLD_PPO_TECHNICAL',f'expected HOLD for {bad_f}')
            self.assertIn(tag,m_b['reason'])

        # (2) Global partial history commit at U21 (u=20 in extend block U16->U32):
        #     U17..U20 commit cleanly -> last_committed_col_host set at U20 -> U21 PPO commits, U21 history fails!
        #     MUST record partial_history_commit_unroll=21, u1_partial_commit=False, save hold_committed_learner.npz at U21,
        #     and MUST NOT pair hold_committed_collector.npz or hold_committed_pair_receipt.json!
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None;jax.block_until_ready=lambda x:x
        def _fake_vmap(fn):
            def _wrapped(*args):
                n0=jax.tree_util.tree_leaves(args[0])[0].shape[0]
                outs=[fn(*[jax.tree_util.tree_map(lambda y:y[i],a) for a in args]) for i in range(n0)]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*outs)
            return _wrapped
        jax.vmap=_fake_vmap
        @dataclass
        class _ED:
            qpos:object;qvel:object;ctrl:object;time:object
        @dataclass
        class _ES:
            obs:object;data:object;info:object;reward:object;done:object;metrics:object
            def replace(self,**kw):
                return _ES(kw.get('obs',self.obs),kw.get('data',self.data),kw.get('info',self.info),
                           kw.get('reward',self.reward),kw.get('done',self.done),kw.get('metrics',self.metrics))
        with tempfile.TemporaryDirectory() as tmp:
            n_e=4;r_l=2;start_u=16
            p0=b.rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(b.rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
            p_u16=copy.deepcopy(p0);p_u16['std']=p_u16['std']*np.float32(0.92)
            p0_sha=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p0)))
            p16_sha=b.rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p_u16)))
            n0_sha=b.rt.sha(np.zeros((868,),np.float32).tobytes()+np.ones((868,),np.float32).tobytes()+np.asarray(0.,np.float32).tobytes())
            ppo_o=b.rt.humanup_m1_adam_init(jax,jp,p_u16,b.rt.HUMANUP_M1_PPO_GROUPS,b.rt.HUMANUP_M1_PPO_LR);ppo_o['step']=np.int32(32)
            hist_o=b.rt.humanup_m1_adam_init(jax,jp,p_u16,b.rt.HUMANUP_M1_HIST_GROUPS,b.rt.HUMANUP_M1_PPO_LR);hist_o['step']=np.int32(2)
            u16_lrn={}
            b.humanup_m1_flatten_pytree('params',p_u16,u16_lrn)
            b.humanup_m1_flatten_pytree('ppo_opt',ppo_o,u16_lrn)
            b.humanup_m1_flatten_pytree('hist_opt',hist_o,u16_lrn)
            nc16=np.float32(b.humanup_m1_hf5_norm_count(n_e,r_l*start_u))
            u16_lrn.update(norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),
                norm_count=nc16,reg_scale=np.float32(1.),term_heights=np.zeros(n_e,np.float32),
                control_counter=np.int32(r_l*start_u),rma_counter=np.int32(17),
                rng_key=np.array([1,2],np.uint32),opt_key=np.array([3,4],np.uint32),
                unroll=np.int32(start_u),ppo_updates=np.int32(32),hist_updates=np.int32(2),norm_updates=np.int32(1+r_l*start_u))
            b8=np.zeros((n_e,8),bool);i8=np.zeros((n_e,8),np.int32);f8=np.zeros((n_e,8),np.float32)
            b23=np.zeros((n_e,23),bool);i23=np.zeros((n_e,23),np.int32);f23=np.zeros((n_e,23),np.float32)
            ms16=dict(ep_seen_gt6=b8.copy(),ep_resolved_3mm=b8.copy(),ep_returned_6mm=b8.copy(),
                ep_gt6_consec=i8.copy(),ep_gt6_max_consec=i8.copy(),ep_peak_depth=f8.copy(),
                ep_dist=f8.copy(),ep_analytic=f8.copy(),ep_im=np.full((n_e,8),.001,np.float32),
                ep_normal=f8.copy(),ep_rel_vn=f8.copy(),
                c_gt3_subs=i8.copy(),c_gt6_subs=i8.copy(),c_pos_act_subs=i8.copy(),c_pos_brk_subs=i8.copy(),
                c_sep_gt6_subs=i8.copy(),c_app_gt6_subs=i8.copy(),c_peak_depth=f8.copy(),c_norm_max=f8.copy(),
                c_dist_err_max=f8.copy(),c_active_any=b8.copy(),c_loaded_any=b8.copy(),
                c_cert_sep_any=b8.copy(),c_cert_app_any=b8.copy(),
                ev_open=b8.copy(),ev_res3_consec=i8.copy(),ev_cur_peak=f8.copy(),ev_cur_dur=i8.copy(),
                ev_opened_c=i8.copy(),ev_closed_c=i8.copy(),ev_sev25_opened_c=i8.copy(),ev_sev25_closed_c=i8.copy(),
                ev_open_sev25=b8.copy(),ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy(),c_rsum_ratio_max=f8.copy())
            jnt16=dict(c_soft_hit=b23.copy(),c_strict_hit=b23.copy(),c_hard_hit=b23.copy(),
                c_strict_subs=i23.copy(),c_exc_lo_max=f23.copy(),c_exc_hi_max=f23.copy(),
                c_active_row=b23.copy(),c_restoring=b23.copy(),c_wrong_sign=b23.copy(),
                c_outward=b23.copy(),c_inward=b23.copy(),c_returned_env=b23.copy(),ep_returned_env=b23.copy(),
                ep_q=f23.copy(),ep_qd=f23.copy(),ep_qacc=f23.copy(),ep_jlim_f=f23.copy(),
                ep_other_cf=f23.copy(),ep_qfrc_c=f23.copy(),ep_tgt_pre=f23.copy(),ep_tgt_post=f23.copy(),ep_pre_tau=f23.copy())
            u16_col=dict(
                qpos=np.full((n_e,30),0.2,np.float32),qvel=np.zeros((n_e,29),np.float32),
                ctrl=np.zeros((n_e,23),np.float32),time=np.full((n_e,),0.64,np.float32),
                m1_tick=np.array([0,1,5,12],np.int32),m1_index=np.array([0,1,4,2],np.int32),
                m1_history=np.zeros((n_e,10,74),np.float32),obs_oldest_old_history=np.zeros((n_e,74),np.float32),
                m1_raw=np.zeros((n_e,23),np.float32),m1_clipped=np.zeros((n_e,23),np.float32),
                m1_last_qd=np.zeros((n_e,23),np.float32),m1_last_force=np.zeros((n_e,2,3),np.float32),
                m1_last_height=np.zeros((n_e,),np.float32),m1_last_torque=np.zeros((n_e,23),np.float32),
                m1_chatter_run=np.zeros((n_e,23),np.int32),episode_steps=np.array([0,1,5,12],np.float32),
                episode_ticks=np.array([0,1,5,12],np.int32),term_heights=np.zeros(n_e,np.float32),
                control_counter=np.int32(r_l*start_u),reg_scale=np.float32(1.),bilat_dwell=np.zeros(n_e,np.int32),
                rng_key=np.array([1,2],np.uint32),opt_key=np.array([3,4],np.uint32),
                norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),norm_count=nc16)
            b.humanup_m1_flatten_pytree('m1_hf5_ms',ms16,u16_col)
            b.humanup_m1_flatten_pytree('m1_hf5_jnt',jnt16,u16_col)
            env_allow_flags=[]
            class _ExtEnv:
                def m1_reconstruct_data(self,qp,qv,ct,tm):return _ED(qp.copy(),qv.copy(),ct.copy(),tm.copy())
                def m1_pub_witness(self,d):
                    return dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                        force_excess=np.float32(0.),command_excess=np.float32(0.),
                        foot_load=np.array([150.,150.],np.float32),other_load=np.float32(0.),bw=np.float32(300.),
                        ground_pen=np.float32(0.01),ground_gap=np.float32(0.01),guard_gap=np.float32(0.05),
                        forbidden_gap=np.float32(0.),mapped_self_gap=np.float32(0.05),
                        joint_excess=np.float32(0.),joint_exc_vec=np.zeros(23,np.float32),root_height=np.float32(0.06258398),
                        root_speed=np.float32(0.),head=np.array([0.,0.10213065,0.],np.float32),up=np.float32(0.1))
                def m1_proprio(self,d,raw,w=None):return np.zeros(74,np.float32)
                def reset(self,keys):
                    m=keys.shape[0]
                    b8m=np.zeros((m,8),bool);i8m=np.zeros((m,8),np.int32);f8m=np.zeros((m,8),np.float32)
                    b23m=np.zeros((m,23),bool);i23m=np.zeros((m,23),np.int32);f23m=np.zeros((m,23),np.float32)
                    ms=dict(ep_seen_gt6=b8m.copy(),ep_resolved_3mm=b8m.copy(),ep_returned_6mm=b8m.copy(),
                        ep_gt6_consec=i8m.copy(),ep_gt6_max_consec=i8m.copy(),ep_peak_depth=f8m.copy(),
                        ep_dist=f8m.copy(),ep_analytic=f8m.copy(),ep_im=np.full((m,8),.001,np.float32),
                        ep_normal=f8m.copy(),ep_rel_vn=f8m.copy(),
                        c_gt3_subs=i8m.copy(),c_gt6_subs=i8m.copy(),c_pos_act_subs=i8m.copy(),c_pos_brk_subs=i8m.copy(),
                        c_sep_gt6_subs=i8m.copy(),c_app_gt6_subs=i8m.copy(),c_peak_depth=f8m.copy(),c_norm_max=f8m.copy(),
                        c_dist_err_max=f8m.copy(),c_active_any=b8m.copy(),c_loaded_any=b8m.copy(),
                        c_cert_sep_any=b8m.copy(),c_cert_app_any=b8m.copy(),
                        ev_open=b8m.copy(),ev_res3_consec=i8m.copy(),ev_cur_peak=f8m.copy(),ev_cur_dur=i8m.copy(),
                        ev_opened_c=i8m.copy(),ev_closed_c=i8m.copy(),ev_sev25_opened_c=i8m.copy(),ev_sev25_closed_c=i8m.copy(),
                        ev_open_sev25=b8m.copy(),ev_near_rsum_open=b8m.copy(),ep_any_sev25=b8m.copy(),c_rsum_ratio_max=f8m.copy())
                    jnt=dict(c_soft_hit=b23m.copy(),c_strict_hit=b23m.copy(),c_hard_hit=b23m.copy(),
                        c_strict_subs=i23m.copy(),c_exc_lo_max=f23m.copy(),c_exc_hi_max=f23m.copy(),
                        c_active_row=b23m.copy(),c_restoring=b23m.copy(),c_wrong_sign=b23m.copy(),
                        c_outward=b23m.copy(),c_inward=b23m.copy(),c_returned_env=b23m.copy(),ep_returned_env=b23m.copy(),
                        ep_q=f23m.copy(),ep_qd=f23m.copy(),ep_qacc=f23m.copy(),ep_jlim_f=f23m.copy(),
                        ep_other_cf=f23m.copy(),ep_qfrc_c=f23m.copy(),ep_tgt_pre=f23m.copy(),ep_tgt_post=f23m.copy(),ep_pre_tau=f23m.copy())
                    w=dict(valid=np.ones(m,bool),unknown=np.zeros(m,np.int32),no_external=np.ones(m,bool),
                        force_excess=np.zeros(m,np.float32),command_excess=np.zeros(m,np.float32),
                        foot_load=np.full((m,2),150.,np.float32),other_load=np.zeros(m,np.float32),
                        bw=np.full(m,300.,np.float32),ground_pen=np.full(m,0.01,np.float32),
                        ground_gap=np.full(m,0.01,np.float32),guard_gap=np.full(m,0.05,np.float32),
                        forbidden_gap=np.zeros(m,np.float32),mapped_self_gap=np.full(m,0.05,np.float32),
                        joint_excess=np.zeros(m,np.float32),joint_exc_vec=np.zeros((m,23),np.float32),
                        root_height=np.array([0.06258398,0.06258398,0.06258398,0.06258398,0.72],np.float32)[:m],
                        root_speed=np.zeros(m,np.float32),
                        head=np.stack([np.zeros(m,np.float32),np.array([0.10213065,0.10213065,0.10213065,0.10213065,1.05],np.float32)[:m],np.zeros(m,np.float32)],axis=-1),
                        up=np.full(m,0.1,np.float32))
                    rw={k:np.zeros(m,np.float32) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
                    th=dict(first_tech_bits=np.zeros(m,np.int32),boundary_code=np.zeros(m,np.int32),
                        c_idx=np.full(m,-1,np.int32),c_geom0=np.full(m,-1,np.int32),c_geom1=np.full(m,-1,np.int32),
                        c_cat=np.zeros(m,np.int32),c_lf0_cls=np.full(m,-1,np.int32),
                        c_dist=np.zeros(m,np.float32),c_im=np.zeros(m,np.float32),c_normal=np.zeros(m,np.float32),
                        c_rel_vn=np.zeros(m,np.float32),c_row_mean_vn=np.zeros(m,np.float32),
                        c_res_min=np.zeros(m,np.float32),c_res_max_abs=np.zeros(m,np.float32),
                        c_efc_addr=np.full(m,-1,np.int32),c_efc_dim=np.zeros(m,np.int32),c_efc_type=np.full(m,-1,np.int32),
                        c_active=np.zeros(m,bool),c_loaded=np.zeros(m,bool),c_cert_sep=np.zeros(m,bool),
                        c_cert_app=np.zeros(m,bool),c_row_ok=np.ones(m,bool),c_overlap=np.zeros(m,bool),
                        c_invalid=np.zeros(m,bool),c_unknown=np.zeros(m,bool),
                        udg_kind=np.zeros(m,np.int32),udg_idx=np.full(m,-1,np.int32),udg_gap=np.zeros(m,np.float32),
                        frc_joint=np.full(m,-1,np.int32),frc_excess=np.zeros(m,np.float32),
                        cmd_joint=np.full(m,-1,np.int32),cmd_excess=np.zeros(m,np.float32),nf_mask=np.zeros(m,np.int32))
                    info=dict(m1_index=np.arange(m,dtype=np.int32),m1_tick=np.zeros(m,np.int32),steps=np.zeros(m,np.float32),
                        m1_history=np.zeros((m,10,74),np.float32),m1_raw=np.zeros((m,23),np.float32),
                        m1_clipped=np.zeros((m,23),np.float32),m1_target=np.zeros((m,23),np.float32),
                        m1_source_target=np.zeros((m,23),np.float32),m1_target_clamp=np.zeros((m,23),np.float32),
                        m1_work_signed=np.zeros((m,23),np.float32),m1_work_pos=np.zeros((m,23),np.float32),
                        m1_work_abs=np.zeros((m,23),np.float32),m1_mapped_self_gap=np.full(m,0.05,np.float32),
                        m1_last_qd=np.zeros((m,23),np.float32),m1_last_force=np.zeros((m,2,3),np.float32),
                        m1_last_height=np.zeros(m,np.float32),m1_last_torque=np.zeros((m,23),np.float32),
                        m1_chatter_run=np.zeros((m,23),np.int32),m1_chatter_peak=np.zeros(m,np.int32),
                        m1_regularization=np.ones(m,np.float32),m1_substeps=np.full(m,20,np.int32),
                        m1_physical_fault=np.zeros(m,bool),m1_source_fault=np.zeros(m,bool),m1_timeout=np.zeros(m,bool),
                        m1_tech_fault=np.zeros(m,bool),m1_tech_cause_bits=np.zeros(m,np.int32),
                        m1_first_tech_substep=np.zeros(m,np.int32),
                        m1_gross_fault=np.zeros(m,bool),m1_gross_ground_fault=np.zeros(m,bool),
                        m1_gross_self_fault=np.zeros(m,bool),m1_hard_joint_fault=np.zeros(m,bool),
                        m1_hard_severe_root_fault=np.zeros(m,bool),m1_shadow_self_3mm=np.zeros(m,bool),
                        m1_shadow_self_6mm=np.zeros(m,bool),m1_shadow_pen_3mm=np.zeros(m,bool),m1_shadow_chatter=np.zeros(m,bool),
                        m1_ordinary_reward_called=np.ones(m,bool),m1_emergency_penalty_applied=np.zeros(m,bool),
                        m1_floor_res_tol_n=np.zeros(m,np.int32),m1_floor_res_tol_sep_n=np.zeros(m,np.int32),
                        m1_floor_res_tol_app_n=np.zeros(m,np.int32),m1_floor_res_tol_neg_max=np.zeros(m,np.float32),
                        m1_floor_res_tol_tau_max=np.zeros(m,np.float32),m1_floor_res_tol_ratio_max=np.zeros(m,np.float32),
                        m1_floor_res_tol_wit=dict(
                            valid=np.zeros((m,2),bool),substep=np.zeros((m,2),np.int32),
                            c_idx=np.full((m,2),-1,np.int32),geom0=np.full((m,2),-1,np.int32),geom1=np.full((m,2),-1,np.int32),
                            efc_addr=np.full((m,2),-1,np.int32),efc_dim=np.zeros((m,2),np.int32),
                            row_idx=np.full((m,2),-1,np.int32),row_type=np.full((m,2),-1,np.int32),
                            dist=np.zeros((m,2),np.float32),margin=np.zeros((m,2),np.float32),
                            rel_vn=np.zeros((m,2),np.float32),row_mean_vn=np.zeros((m,2),np.float32),
                            row_force=np.zeros((m,2),np.float32),row_aref=np.zeros((m,2),np.float32),
                            row_r=np.zeros((m,2),np.float32),row_s=np.zeros((m,2),np.float32),row_tau=np.zeros((m,2),np.float32),
                            row_J=np.zeros((m,2,29),np.float32),qacc=np.zeros((m,2,29),np.float32)),
                        m1_raw_reward=rw,m1_weighted_reward=rw,truncation=np.zeros(m,np.float32),
                        m1_witness=w,m1_hf5_ms=ms,m1_hf5_jnt=jnt,m1_hf5_tech=th)
                    return _ES(np.zeros((m,868),np.float32),
                        _ED(np.zeros((m,30),np.float32),np.zeros((m,29),np.float32),np.zeros((m,23),np.float32),np.zeros(m,np.float32)),
                        info,np.zeros(m,np.float32),np.zeros(m,np.float32),dict(reward=np.zeros(m,np.float32)))
                def step(self,st,act):
                    n=st.obs.shape[0]
                    rew=np.full(n,0.1,np.float32)
                    rw={k:np.zeros(n,np.float32) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
                    rw['orientation']=rew.copy()
                    frt_n=np.array([1,0,0,0],np.int32);frt_sep=np.array([0,0,0,0],np.int32);frt_app=np.array([1,0,0,0],np.int32)
                    frt_mx=np.array([6.866455e-5,0.,0.,0.],np.float32)
                    frt_tau=np.array([1.0e-4,0.,0.,0.],np.float32)
                    frt_rat=np.array([0.6866455,0.,0.,0.],np.float32)
                    fw={k:v.copy() for k,v in st.info['m1_floor_res_tol_wit'].items()}
                    fw['valid'][:]=False;fw['valid'][0,1]=True;fw['substep'][0,1]=2;fw['c_idx'][0,1]=19
                    fw['geom0'][0,1]=0;fw['geom1'][0,1]=1;fw['row_r'][0,1]=-6.866455e-5;fw['row_tau'][0,1]=1e-4
                    info={**st.info,'m1_tick':st.info['m1_tick']+np.int32(1),'steps':st.info['steps']+np.float32(1),
                          'm1_substeps':np.full(n,20,np.int32),'m1_ordinary_reward_called':np.ones(n,bool),
                          'm1_emergency_penalty_applied':np.zeros(n,bool),'m1_floor_res_tol_n':frt_n,
                          'm1_floor_res_tol_sep_n':frt_sep,'m1_floor_res_tol_app_n':frt_app,
                          'm1_floor_res_tol_neg_max':frt_mx,'m1_floor_res_tol_tau_max':frt_tau,
                          'm1_floor_res_tol_ratio_max':frt_rat,'m1_floor_res_tol_wit':fw,
                          'm1_raw_reward':rw,'m1_weighted_reward':rw,
                          'm1_clipped':np.clip(act,-10.,10.).astype(np.float32)}
                    return _ES(st.obs.copy(),_ED(st.data.qpos,st.data.qvel,st.data.ctrl,st.data.time+np.float32(0.02)),
                               info,rew,np.zeros(n,np.float32),st.metrics)
            fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
            fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
            fake_m=SimpleNamespace(opt=SimpleNamespace(iterations=3,ls_iterations=5,cone=0,timestep=b.tr.HUMANUP_M1_PHYSICS_DT))
            lim=np.tile(np.array([-1.,1.],np.float64),(23,1))
            raw_b_f=dict(stage1_hf_map=True,guard_self_coverage_verified=True,stage1_hf_profile='hf4_upper_support',
                limits=lim.tolist(),source_reward_limits=lim.tolist(),joints=[f'j{i}' for i in range(23)],caps=[50.]*23)
            raw_b_run=dict(raw_b_f,stage1_hf_profile='hf5_self_margin',mapped_self_pair_indices=list(range(8)),
                mapped_self_pairs=[f'p{i}' for i in range(8)])
            model_f_sha=b.rt.sha(b.rt.canonical(raw_b_f));model_run_sha=b.rt.sha(b.rt.canonical(raw_b_run))
            mdiff=dict(verified=True);mdiff_sha=b.rt.sha(b.rt.canonical(mdiff))
            trt=dict(effective_binding_sha256='x',ok=True);trt_sha=b.rt.sha(b.rt.canonical(trt))
            def _win_write(path,data):
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
                try:os.write(fd,data)
                finally:os.close(fd)
            bank=dict(qpos=np.vstack([np.full((4,30),0.1,np.float64),np.full((1,30),0.72,np.float64)]),
                      qvel=np.zeros((5,29),np.float64),ctrl=np.zeros((5,23),np.float64))
            tmp_b=Path(tmp)/'_bcheck';tmp_b.mkdir()
            with mock.patch.object(b.rt,'write',side_effect=_win_write):
                b.save_npz(tmp_b,'teacher_reset_bank.npz',bank)
            bank_sha=b.rt.sha((tmp_b/'teacher_reset_bank.npz').read_bytes())
            def _fake_git(*a):
                if a==('rev-parse','HEAD'):return b.HUMANUP_M1_S1_HF5_PPO_PARENT
                if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
                if a[:2]==('status','--porcelain'):return ''
                if a==('hash-object','research/active_recovery/terrain_recovery.py'):return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
                raise AssertionError(a)
            def _fake_ppo(jx,jp_,p,o,fb,k,ctr):
                p2=copy.deepcopy(p);p2['std']=p2['std']*np.float32(0.995)
                o2=copy.deepcopy(o);o2['step']=o2['step']+np.int32(2)
                return p2,o2,ctr+np.int32(1),dict(loss=np.float32(0.1),kl_mean=np.float32(0.005),lr_after=o2['lr'],updates=np.int32(2))
            def _fake_dag_fail(jx,jp_,p,o,fb,k,ctr):
                o2=copy.deepcopy(o);o2['step']=o2['step']+np.int32(2)
                return p,o2,ctr+np.int32(1),dict(hist_loss=np.float32(np.nan),updates=np.int32(2))
            def _mk_env(*a,**kw):
                env_allow_flags.append(bool(kw.get('hf5_floor_residual_allowance',False)))
                return _ExtEnv(),{}
            u16_ev=dict(state=dict(unroll=start_u),param_sha256=p16_sha,
                parent_accounting=dict(parent_collected_unrolls=17,parent_completed_unrolls=16,
                    parent_committed_ppo_trained_rows=128,parent_discarded_u5_rows=8,
                    parent_physical_dispatched_controls=136,parent_physical_actual_substeps=2720,
                    parent_ppo_updates=32,parent_history_updates=2,parent_rma_counter=17,
                    parent_normalizer_updates=1+r_l*start_u))
            pins_patch={**b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS,'model_diff_vs_f.json':mdiff_sha,'control_treatment.json':trt_sha}
            patches=[
                mock.patch.object(b.rt,'write',side_effect=_win_write),
                mock.patch.object(b.rt,'STORAGE',Path(tmp)),
                mock.patch.object(b.rt,'HUMANUP_M1_PPO_ENVS',n_e),
                mock.patch.object(b.rt,'HUMANUP_M1_STAGE1_ENV_MAP_FALLEN',3),
                mock.patch.object(b.rt,'HUMANUP_M1_STAGE1_ENV_MAP_STANDING',1),
                mock.patch.object(b.rt,'HUMANUP_M1_PPO_ROLLOUT',r_l),
                mock.patch.object(b.rt,'HUMANUP_M1_PPO_EPOCHS',1),
                mock.patch.object(b.rt,'HUMANUP_M1_PPO_MINIBATCHES',2),
                mock.patch.object(b.rt,'HUMANUP_M1_PPO_MICROBATCHES',1),
                mock.patch.object(b,'HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA',model_f_sha),
                mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA',model_run_sha),
                mock.patch.object(b,'HUMANUP_M1_S1_HF5_FINAL_REF_PINS',pins_patch),
                mock.patch.object(b,'HUMANUP_M1_S1_HF4_REF_BANK_SHA',bank_sha),
                mock.patch.object(b,'HUMANUP_M1_S1_HF5_INIT_PARAM_SHA',p0_sha),
                mock.patch.object(b,'HUMANUP_M1_S1_HF5_INIT_NORM_SHA',n0_sha),
                mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(a=1),bank,None,trt,dict(),fake_src,fake_r5_plan)),
                mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())),
                mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)),
                mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=dict(
                    historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
                    verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
                    historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                        stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
                    active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                        XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
                    parent_env_mutated=False,native_imported_in_verifier=False)),
                mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)),
                mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])),
                mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())),
                mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')),
                mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')),
                mock.patch.object(b,'humanup_m1_hf5_extend_resume_ref',side_effect=lambda *a,**kw:(u16_ev,u16_lrn,u16_col,[]) if kw.get('load_arrays') else u16_ev),
                mock.patch.object(b,'humanup_m1_native_import',return_value=(fake_r5_plan['native'],jax,jp,None,lambda e,**k:e,lambda e:e)),
                mock.patch.object(b,'humanup_m1_key_bank',return_value=np.zeros((5,2),np.uint32)),
                mock.patch.object(b,'load_model',side_effect=[(None,fake_m,raw_b_f),(None,fake_m,raw_b_run)]),
                mock.patch.object(b,'humanup_m1_compare_compiled_models_f_vs_hf5',return_value=mdiff),
                mock.patch.object(b,'humanup_m1_r43_treatment',return_value=(raw_b_run,trt)),
                mock.patch.object(b.tr,'humanup_m1_audit_and_repair_reset_bank',return_value=(bank,dict(correction_applied=False,byte_identical_to_parent=True))),
                mock.patch.object(b.rt,'humanup_m1_stage1_joint_envelope',return_value=(np.ones(23,np.float32),{})),
                mock.patch.object(b.rt,'humanup_m1_body_ground_groups',return_value=(np.zeros(2,np.int32),{})),
                mock.patch.object(b.rt,'humanup_m1_native_environment',side_effect=_mk_env),
                mock.patch.object(b.rt,'humanup_m1_ppo_update',side_effect=_fake_ppo),
                mock.patch.object(b.rt,'humanup_m1_dagger_update',side_effect=_fake_dag_fail),
                mock.patch.object(b.rt,'git',side_effect=_fake_git),
                mock.patch.object(b.subprocess,'check_output',return_value=(b.HUMANUP_COMMIT+'\n').encode()),
                mock.patch.object(b.subprocess,'run',return_value=SimpleNamespace(returncode=0)),
                mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'b'*64,
                    'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                    'XLA_PYTHON_CLIENT_ALLOCATOR':'default'})]
            with contextlib.ExitStack() as stk:
                for p_ctx in patches:stk.enter_context(p_ctx)
                buf1=io.StringIO()
                with mock.patch('sys.stdout',buf1):
                    b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin','u16arc','a'*64],mode='extend-plan')
                dig=[l.split('=',1)[1] for l in buf1.getvalue().splitlines() if l.startswith('IARL_HUMANUP_M1_RUN_SHA256=')][0]
                buf2=io.StringIO()
                with mock.patch('sys.stdout',buf2):
                    b.humanup_m1_stage1_hf5_ppo(['r3','r2','.','r5','p1','p2','fin','u16arc','a'*64,dig],mode='extend-run')
                slot_p=Path(tmp)/('iarl_humanup_m1_s1_hf5_ppo_resume_'+dig)
                comp=json.loads((slot_p/'complete.json').read_text(encoding='utf-8'))
                tm_j=json.loads((slot_p/'training_metrics.json').read_text(encoding='utf-8'))
                files={p.name for p in slot_p.iterdir()}
                self.assertEqual(env_allow_flags,[True])
                self.assertEqual(comp['status'],'HOLD_PPO_NONFINITE')
                self.assertFalse(comp['u1_partial_commit'])
                self.assertEqual(comp['partial_history_commit_unroll'],21)
                self.assertEqual(comp['completed_unrolls'],20)
                self.assertEqual(comp['committed_ppo_updates'],42)
                self.assertEqual(comp['committed_history_updates'],2)
                self.assertIn('campaign=17/128',buf2.getvalue())
                self.assertIn('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_USED',tm_j['unrolls'][0]['monitor']['review_flags'])
                self.assertIn('BOUNDED_FLOOR_RESIDUAL_APPROACHING_USED',tm_j['unrolls'][0]['monitor']['review_flags'])
                u0f=tm_j['unrolls'][0]['fallen']
                self.assertEqual((u0f['floor_res_tol_contacts'],u0f['floor_res_tol_sep_contacts'],u0f['floor_res_tol_app_contacts'],
                                  u0f['floor_res_tol_controls'],u0f['floor_res_tol_sep_controls'],u0f['floor_res_tol_app_controls']),(2,0,2,2,0,2))
                self.assertAlmostEqual(u0f['floor_res_tol_neg_max'],6.866455e-5,places=7)
                self.assertAlmostEqual(u0f['floor_res_tol_tau_max'],1.0e-4,places=7)
                self.assertAlmostEqual(u0f['floor_res_tol_ratio_max'],0.6866455,places=5)
                frt_w=tm_j['unrolls'][0]['floor_residual_allowance_witnesses']
                app_w=[x for x in frt_w if x['direction']=='approaching']
                sep_w=[x for x in frt_w if x['direction']=='separating']
                self.assertEqual(len(app_w),2)
                self.assertEqual(len(sep_w),0)
                self.assertEqual(app_w[0]['contact_idx'],19)
                self.assertIn('hold_committed_learner.npz',files)
                self.assertNotIn('hold_committed_collector.npz',files)
                self.assertNotIn('hold_committed_pair_receipt.json',files)
                # Fix B rolling pair check: U20 durable rolling pair retained, U17..U19 cleaned up, U21 partial commit did NOT overwrite!
                self.assertEqual(comp['last_durable_unroll'],20)
                self.assertTrue(comp['last_durable_pair']['rolling_generation'])
                self.assertIn('rolling_latest_receipt.json',files)
                rptr=json.loads((slot_p/'rolling_latest_receipt.json').read_text(encoding='utf-8'))
                self.assertEqual(rptr['unroll'],20)
                self.assertIn(rptr['file'],files)
                self.assertIn(rptr['collector_file'],files)
                self.assertFalse(any(fn.startswith('cp_rolling_u17_') for fn in files))
                self.assertFalse(any(fn.startswith('cp_rolling_u21_') for fn in files))
                with np.load(slot_p/'hold_committed_learner.npz',allow_pickle=False) as h_lrn:
                    self.assertEqual(int(h_lrn['unroll']),21)
                    self.assertEqual(int(h_lrn['norm_updates']),1+r_l*21)
        # (3) Extend parent reader rejects complete.json with partial_history_commit_unroll != None (U21 & U41) even if u1_partial_commit=False!
        import tarfile
        cand_u8=[os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_U8_ARCHIVE',''),
                 str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz'),
                 str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz')]
        u8_p=next((Path(p) for p in cand_u8 if p and Path(p).is_file()),None)
        if u8_p is not None:
            for bad_ph in (21,41):
                with tempfile.TemporaryDirectory() as tmp2:
                    tampered=Path(tmp2)/f'tampered_u8_partial_{bad_ph}.tar.gz'
                    members={};dirs_l=[]
                    with tarfile.open(u8_p,'r:gz') as tf:
                        for m in tf:
                            if m.isdir():dirs_l.append(m.name)
                            else:members[m.name]=tf.extractfile(m).read()
                    comp_k=[k for k in members if k.endswith('/complete.json')][0]
                    man_k=[k for k in members if k.endswith('/review_manifest.json')][0]
                    c_obj=json.loads(members[comp_k]);c_obj['partial_history_commit_unroll']=bad_ph
                    members[comp_k]=b.rt.canonical(c_obj)
                    m_obj=json.loads(members[man_k])
                    for e in m_obj['members']:
                        if e['path']==comp_k:
                            e['bytes']=len(members[comp_k]);e['sha256']=b.rt.sha(members[comp_k])
                    members[man_k]=b.rt.canonical(m_obj)
                    with tarfile.open(tampered,'w:gz') as tf:
                        for dn in dirs_l:
                            ti=tarfile.TarInfo(dn);ti.type=tarfile.DIRTYPE;tf.addfile(ti)
                        for nm_k,dat in members.items():
                            ti=tarfile.TarInfo(nm_k);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
                    t_sha=b.rt.sha(tampered.read_bytes())
                    with mock.patch.object(b,'HUMANUP_M1_S1_HF5_EXTEND_U8_SHA',t_sha):
                        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_COMPLETE'):
                            b.humanup_m1_hf5_extend_resume_ref(
                                tampered,t_sha,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                                b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])

    def test_hf5_ppo_extend_real_u10_hold_archive_and_negative_guards(self):
        import io,json,tarfile
        from unittest import mock
        # (1) Real YuoSD5sn U10 HOLD committed pair authentication & exact derived prefix accounting
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_U10_ARCHIVE',''),
               os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_YuoSD5sn.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_YuoSD5sn.tar.gz')]
        u10_arc=next((Path(p) for p in cands if p and Path(p).is_file() and 'YuoSD5sn' in Path(p).name),None)
        if u10_arc is None:
            self.skipTest('Exact U10 HOLD archive (YuoSD5sn) unavailable')
        args=(u10_arc,b.HUMANUP_M1_S1_HF5_EXTEND_U10_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertEqual(ev['resume_kind'],'REVIEWED_HOLD_COMMITTED_PREFIX')
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U10_PARAM_SHA)
        self.assertEqual(ev['collector']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U10_COL_SHA)
        self.assertNotEqual(ev['collector']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA)
        self.assertIsNone(ev['eval_report_sha256'])
        st=ev['state']
        self.assertEqual((st['unroll'],st['control_counter'],st['committed_ppo_rows'],st['ppo_updates'],
                          st['history_updates'],st['rma_counter'],st['normalizer_updates'],
                          st['normalizer_count'],st['standing_lanes']),
                         (10,320,2621440,200,20,11,321,2629633.0,508))
        pa=ev['parent_accounting']
        self.assertEqual(pa,dict(
            historical_status='HOLD_PPO_TECHNICAL',
            parent_collected_unrolls=11,parent_completed_unrolls=10,
            parent_committed_ppo_trained_rows=2621440,parent_discarded_u5_rows=262144,
            parent_physical_dispatched_controls=2883584,parent_physical_actual_substeps=57633536,
            parent_ppo_updates=200,parent_history_updates=20,parent_rma_counter=11,parent_normalizer_updates=321))
        ru11=ev['rejected_u11_provenance']
        self.assertEqual((ru11['unroll'],ru11['rejected_rows'],ru11['rejected_physics_substeps'],ru11['optimizer_updates']),
                         (11,262144,5240561,0))
        self.assertEqual(ru11['rejected_collector_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA)
        self.assertEqual([r['unroll'] for r in hist],[1,9,10])  # U1 baseline + clean U9/U10 ONLY; rejected U11 excluded!
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(col['obs_oldest_old_history'].shape,(8192,74))
        del lrn,col
        # Wrong expected SHA rejected fail-closed!
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(u10_arc,'0'*64,*args[2:])
        # (2) Unpinned HOLD (e.g., simulated U12+1 HOLD) AND HOLD_EVAL_TECHNICAL MUST be rejected fail-closed!
        members={};dirs_l=[]
        with tarfile.open(u10_arc,'r:gz') as tf:
            for m in tf:
                if m.isdir():dirs_l.append(m.name)
                else:members[m.name]=tf.extractfile(m).read()
        comp_k=[k for k in members if k.endswith('/complete.json')][0]
        man_k=[k for k in members if k.endswith('/review_manifest.json')][0]
        def _repack(tmp_dir,name,mut_fn):
            m2=dict(members);mut_fn(m2)
            m_obj=json.loads(m2[man_k])
            for e in m_obj['members']:
                if e['path'] in m2:
                    e['bytes']=len(m2[e['path']]);e['sha256']=b.rt.sha(m2[e['path']])
            m2[man_k]=b.rt.canonical(m_obj)
            out_p=Path(tmp_dir)/name
            with tarfile.open(out_p,'w:gz') as tf:
                for dn in dirs_l:
                    ti=tarfile.TarInfo(dn);ti.type=tarfile.DIRTYPE;tf.addfile(ti)
                for nm_k,dat in m2.items():
                    ti=tarfile.TarInfo(nm_k);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
            return out_p,b.rt.sha(out_p.read_bytes())
        with tempfile.TemporaryDirectory() as tmp2:
            # (2a) Unpinned mid-block U12+1 HOLD -> rejected BOTH on source drift AND on complete status when source matches!
            def _mut_u12_hold(m2):
                c=json.loads(m2[comp_k]);c['completed_unrolls']=12;c['collected_unrolls']=14
                m2[comp_k]=b.rt.canonical(c)
            p_h12,sha_h12=_repack(tmp2,'u12_hold.tar.gz',_mut_u12_hold)
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_SOURCE_CHANGED'):
                b.humanup_m1_hf5_extend_resume_ref(p_h12,sha_h12,*args[2:])
            # Also verify when source pins match current disk (same commit), reader STILL rejects unpinned HOLD & HOLD_EVAL_TECHNICAL!
            cur_pins={rel:b.rt.sha((b.rt.ROOT/rel).read_bytes()) for rel in (
                'research/active_recovery/stage_b_contact.py','research/active_recovery/terrain_runtime.py',
                'research/active_recovery/terrain_recovery.py','research/active_recovery/iarl_v1_humanup_m1_admission.sh')}
            orig_check_output=b.subprocess.check_output
            def _fake_git_show(cmd,**kw):
                if isinstance(cmd,(list,tuple)) and list(cmd[:2])==['git','show']:
                    rel_p=cmd[2].split(':',1)[1]
                    return (b.rt.ROOT/rel_p).read_bytes()
                return orig_check_output(cmd,**kw)
            def _repack_same_src(name,mut_fn):
                m2=dict(members)
                pk=[k for k in m2 if k.endswith('/plan.json')][0]
                sk=[k for k in m2 if k.endswith('/status.txt')][0]
                p_o=json.loads(m2[pk])
                p_o['launcher_sha256']=cur_pins['research/active_recovery/iarl_v1_humanup_m1_admission.sh']
                for rel_k,sv in p_o['source_pins'].items():sv['sha256']=cur_pins[rel_k]
                p_raw=b.rt.canonical(p_o);ndig=b.rt.sha(p_raw)
                old_slot=pk.split('/')[0];new_slot='iarl_humanup_m1_s1_hf5_ppo_resume_'+ndig
                m2[pk]=p_raw
                m2[sk]=f'EXIT_CODE=0\nMODE=extend-run\nDIGEST={ndig}\n'.encode()
                mut_fn(m2,ndig)
                m3={((new_slot+'/'+k.split('/',1)[1]) if k.startswith(old_slot+'/') else k):v for k,v in m2.items()}
                m_obj=json.loads(m3[man_k])
                for e in m_obj['members']:
                    if e['path'].startswith(old_slot+'/'):e['path']=new_slot+'/'+e['path'].split('/',1)[1]
                    if e['path'] in m3:
                        e['bytes']=len(m3[e['path']]);e['sha256']=b.rt.sha(m3[e['path']])
                m3[man_k]=b.rt.canonical(m_obj)
                out_p=Path(tmp2)/name
                with tarfile.open(out_p,'w:gz') as tf:
                    for dn in dirs_l:
                        ti=tarfile.TarInfo(new_slot if dn==old_slot else dn);ti.type=tarfile.DIRTYPE;tf.addfile(ti)
                    for nm_k,dat in m3.items():
                        ti=tarfile.TarInfo(nm_k);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
                return out_p,b.rt.sha(out_p.read_bytes())
            def _mut_u12_same(m2,ndig):
                c=json.loads(m2[comp_k]);c['plan_sha256']=ndig;c['completed_unrolls']=12;c['collected_unrolls']=14
                m2[comp_k]=b.rt.canonical(c)
            p_h12s,sha_h12s=_repack_same_src('u12_hold_same.tar.gz',_mut_u12_same)
            with mock.patch.object(b.subprocess,'check_output',side_effect=_fake_git_show):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_COMPLETE'):
                    b.humanup_m1_hf5_extend_resume_ref(p_h12s,sha_h12s,*args[2:])
            # (2b) HOLD_EVAL_TECHNICAL archive -> rejected fail-closed!
            def _mut_ev_same(m2,ndig):
                c=json.loads(m2[comp_k]);c['plan_sha256']=ndig;c['status']='HOLD_EVAL_TECHNICAL';c['phase']='FINAL_EVAL';c['completed_unrolls']=16
                m2[comp_k]=b.rt.canonical(c)
            p_evh,sha_evh=_repack_same_src('eval_hold_same.tar.gz',_mut_ev_same)
            with mock.patch.object(b.subprocess,'check_output',side_effect=_fake_git_show):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_COMPLETE'):
                    b.humanup_m1_hf5_extend_resume_ref(p_evh,sha_evh,*args[2:])
            # (2c) Wrong historical source head inside YuoSD5sn -> rejected even if archive bytes/SHA patched!
            def _mut_head(m2):
                c=json.loads(m2[comp_k]);c['git_head']='0'*40
                m2[comp_k]=b.rt.canonical(c)
            p_hd,sha_hd=_repack(tmp2,'bad_head.tar.gz',_mut_head)
            with mock.patch.object(b,'HUMANUP_M1_S1_HF5_EXTEND_U10_BYTES',p_hd.stat().st_size), \
                 mock.patch.object(b,'HUMANUP_M1_S1_HF5_EXTEND_U10_SHA',sha_hd):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_U10_MEMBER_PINS'):
                    b.humanup_m1_hf5_extend_resume_ref(p_hd,sha_hd,*args[2:])
            # (2d) Unpinned irregular start=10 complete U16 (fake parent_resume_ref SHA) -> rejected fail-closed!
            cand_u8=[os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_U8_ARCHIVE',''),
                     str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz'),
                     str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz')]
            u8_p=next((Path(p) for p in cand_u8 if p and Path(p).is_file()),None)
            if u8_p is not None:
                m8={};d8=[]
                with tarfile.open(u8_p,'r:gz') as tf:
                    for m in tf:
                        if m.isdir():d8.append(m.name)
                        else:m8[m.name]=tf.extractfile(m).read()
                pk8=[k for k in m8 if k.endswith('/plan.json')][0]
                old_s8=pk8.split('/')[0]
                m_bad=dict(m8)
                p_obj=json.loads(m_bad[pk8])
                p_obj['schema']=b.HUMANUP_M1_S1_HF5_EXTEND_SCHEMA;p_obj['extension_cap_unroll']=128
                p_obj['budget'].update(start_unroll=10,max_unrolls=16,run_max_unrolls=6,max_transitions=16*8192*32,
                                       max_ppo_updates=320,max_history_updates=20,max_rma_counter=17,
                                       expected_normalizer_update_steps=513)
                p_obj['parent_resume_ref']=dict(archive=dict(sha256='f'*64),resume_kind='REVIEWED_HOLD_COMMITTED_PREFIX',state=dict(unroll=10))
                p_raw8=b.rt.canonical(p_obj);ndig8=b.rt.sha(p_raw8)
                new_s8='iarl_humanup_m1_s1_hf5_ppo_resume_'+ndig8
                m_bad[pk8]=p_raw8
                m_bad3={((new_s8+'/'+k.split('/',1)[1]) if k.startswith(old_s8+'/') else k):v for k,v in m_bad.items()}
                p_u16_bad=Path(tmp2)/'u16_bad_origin.tar.gz'
                with tarfile.open(p_u16_bad,'w:gz') as tf:
                    for dn in d8:
                        ti=tarfile.TarInfo(new_s8 if dn==old_s8 else dn);ti.type=tarfile.DIRTYPE;tf.addfile(ti)
                    for nm_k,dat in m_bad3.items():
                        ti=tarfile.TarInfo(nm_k);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP'):
                    b.humanup_m1_hf5_extend_resume_ref(p_u16_bad,b.rt.sha(p_u16_bad.read_bytes()),*args[2:])

    def test_hf5_exact_revalidation_real_mrmhjiji_and_4row_contract(self):
        from fractions import Fraction
        import io,json,tarfile
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_MRMHJIJI_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_MRmHJiJi.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_MRmHJiJi.tar.gz')]
        arc=next((Path(p) for p in cands if p and Path(p).is_file()),None)
        if arc is None:
            self.skipTest('Exact MRmHJiJi archive unavailable')
        raw_b=arc.read_bytes()
        self.assertEqual(len(raw_b),b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_BYTES)
        self.assertEqual(b.rt.sha(raw_b),b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_SHA)
        with tarfile.open(fileobj=io.BytesIO(raw_b),mode='r:gz') as tf:
            d={os.path.basename(m.name):m for m in tf.getmembers() if m.isfile()}
            rd=lambda n:tf.extractfile(d[n]).read()
            mj=json.loads(rd('model.json'))
            w=json.loads(rd('technical_fault_report.json'))['detailed_witnesses'][0]['contact_witness']
            with np.load(io.BytesIO(rd('fault_witness.npz')),allow_pickle=False) as fz:
                j=fz['w00__c_row_J'].copy();q=fz['w00__c_qacc'].copy()
            fl=json.loads(rd('training_metrics.json'))['unrolls'][0]['floor_residual_allowance_witnesses'][0]
        # Verify known pair sets on real compiled model.json (15 floor, 8 mapped_self, 89 other_self)
        kp=b.rt.humanup_m1_hf5_known_pair_sets(mj)
        self.assertEqual((len(kp['floor_pairs']),len(kp['mapped_self_pairs']),len(kp['other_self_pairs'])),(15,8,89))
        self.assertAlmostEqual(kp['expected_ms_im'],0.001,places=9)
        self.assertIn((min(w['geom0'],w['geom1']),max(w['geom0'],w['geom1'])),kp['mapped_self_pairs'])
        self.assertIn((min(fl['geom0'],fl['geom1']),max(fl['geom0'],fl['geom1'])),kp['floor_pairs'])
        # Exact dyadic residuals on BOTH stored single-row witnesses (Appendix B)
        a=np.float32(w['row_aref'])
        e_self=b.rt.hf5_exact_row_residual_fp32(j,q,a)
        self.assertEqual(e_self,Fraction(709090061,17592186044416))
        e_floor=b.rt.hf5_exact_row_residual_fp32(
            np.array(fl['row_J'],np.float32),np.array(fl['qacc'],np.float32),np.float32(fl['row_aref']))
        self.assertEqual(e_floor,Fraction(216929413,70368744177664))
        # Mixed 4-row fixture (actual row 301 + 3 synthetic rows) + all 10 negative checks from Appendix B
        J=np.zeros((4,len(q)),np.float32);J[3]=j
        A=np.array([-1.,-1.,-1.,a],np.float32);F=np.zeros(4,np.float32)
        R=np.array([1.,1.,1.,w['row_r']],np.float32);T=np.array([1e-4,1e-4,1e-4,w['row_tau']],np.float32)
        K=np.full(4,6,np.int32);I=np.arange(298,302,dtype=np.int32)
        base=[J,q,A,F,K,I,R,T]
        vfn=lambda args:b.rt.hf5_verify_exact_unloaded_rows(*args,dim=3,address=298)
        ok0,rsn0,ex0=vfn(base)
        self.assertTrue(ok0,rsn0);self.assertEqual(rsn0,'all_exact_nonnegative');self.assertEqual(ex0[3],e_self)
        for k_idx,val,exp_rsn in (
            (0,J[:3],'shape_or_dim'),
            (0,J.astype(np.float64),'not_binary32'),
            (3,np.array([0.,1e-10,0.,0.],np.float32),'nonzero_force'),
            (5,np.array([298,299,77,301],np.int32),'row_address_or_type'),
            (4,np.array([5,6,6,6],np.int32),'row_address_or_type'),
            (2,np.array([np.nan,-1.,-1.,a],np.float32),'nonfinite'),
            (6,np.array([1.,1.,1.,-1e-3],np.float32),'not_bounded_negative'),
            (7,np.array([1e-4,1e-4,1e-4,1e-4],np.float32),'tau_inconsistent'),
            (6,np.array([2.,1.,1.,w['row_r']],np.float32),'stored_residual_inconsistent'),
        ):
            x=list(base);x[k_idx]=val
            ok_n,rsn_n,_=vfn(x)
            self.assertFalse(ok_n,f'expected reject {exp_rsn}');self.assertEqual(rsn_n,exp_rsn)
        # Truly negative small residual inside tau MUST be rejected as exact_negative!
        Jx=J.copy();Jx[0,0]=np.float32(0.);Ax=A.copy();Ax[0]=np.float32(1e-6);Rx=R.copy();Rx[0]=-Ax[0]
        ok_neg,rsn_neg,_=vfn([Jx,q,Ax,F,K,I,Rx,T])
        self.assertFalse(ok_neg);self.assertEqual(rsn_neg,'exact_negative')

    def test_hf5_provisional_device_capture_host_revalidation_and_eval_active_prefix(self):
        from dataclasses import dataclass
        # (1) Device provisional classifier across floor / mapped_self / other_self / unknown
        def _mk_p(fl=False,ms=False,os_=False,dist=-5e-4,marg=0.,rvn=0.1,rmvn=0.1,r0=-2e-5,ms_im=0.001,
                  loaded=False,overlap=False,f_val=0.,dt=np.float32):
            ef=np.zeros(4,dt);ef[0]=dt(f_val)
            et=np.full(4,6,np.int32)
            eJ=np.zeros((4,29),dt);ea=np.zeros(4,dt);ea[0]=dt(-r0);qa=np.zeros(29,dt)
            pr=dict(invalid=np.array([True],bool),active=np.array([True],bool),row_ok=np.array([True],bool),
                    overlap=np.array([overlap],bool),loaded=np.array([loaded],bool),
                    total_normal=np.array([f_val],dt),row_mean_vn=np.array([rmvn],dt),res_min=np.array([r0],dt))
            return b.rt.humanup_m1_hf5_provisional_residual_candidates(
                np,pr,np.array([fl],bool),np.array([ms],bool),np.array([os_],bool),
                np.array([dist],dt),np.array([marg],dt),np.array([rvn],dt),
                np.array([True],bool),np.array([False],bool),expected_ms_im=ms_im,
                dim=np.array([3],np.int32),address=np.array([0],np.int32),
                efc_force=ef,efc_type=et,efc_J=eJ,efc_aref=ea,qacc=qa,cone=0)
        # Positive: floor, mapped_self (-6.062mm, margin 1mm), other_self (-0.4mm, margin 0)
        o_fl=_mk_p(fl=True,dist=-5e-4,marg=0.)
        self.assertTrue(bool(o_fl['eligible'][0]));self.assertEqual(int(o_fl['cat'][0]),1)
        o_ms=_mk_p(ms=True,dist=-0.006062,marg=0.001)
        self.assertTrue(bool(o_ms['eligible'][0]));self.assertEqual(int(o_ms['cat'][0]),2)
        o_os=_mk_p(os_=True,dist=-4e-4,marg=0.,rvn=-0.05,rmvn=-0.05)
        self.assertTrue(bool(o_os['eligible'][0]));self.assertEqual(int(o_os['cat'][0]),3)
        # Negative: unknown pair, wrong margin, sign mismatch, loaded, overlap, float64
        self.assertFalse(bool(_mk_p(fl=False,ms=False,os_=False)['eligible'][0]))
        self.assertFalse(bool(_mk_p(ms=True,dist=-0.006,marg=0.0)['eligible'][0]))
        self.assertTrue(bool(_mk_p(fl=True,dist=-0.002,marg=0.0)['eligible'][0]))
        self.assertFalse(bool(_mk_p(fl=True,dist=-0.009,marg=0.0)['eligible'][0]))
        self.assertFalse(bool(_mk_p(ms=True,dist=-0.006,marg=0.001,rvn=0.1,rmvn=-0.1)['eligible'][0]))
        self.assertFalse(bool(_mk_p(ms=True,dist=-0.006,marg=0.001,loaded=True,f_val=1.0)['eligible'][0]))
        self.assertFalse(bool(_mk_p(ms=True,dist=-0.006,marg=0.001,overlap=True)['eligible'][0]))
        self.assertFalse(bool(_mk_p(ms=True,dist=-0.006,marg=0.001,dt=np.float64)['eligible'][0]))

        # U48 observed near-zero mismatch; known, unloaded, valid, positive rows only.
        st=dict(os_=True,dist=-0.0006626918911933899,rvn=-4.6566128730773926e-9,rmvn=4.842877388000488e-8,r0=23.953838348388672)
        self.assertTrue(bool(_mk_p(**st)['eligible'][0]))
        self.assertFalse(bool(_mk_p(**{**st,'rvn':-1e-4})['eligible'][0]))
        self.assertFalse(bool(_mk_p(**{**st,'r0':-1e-5})['eligible'][0]))
        self.assertFalse(bool(_mk_p(**{**st,'os_':False})['eligible'][0]))
        self.assertFalse(bool(_mk_p(**{**st,'overlap':True})['eligible'][0]))
        self.assertFalse(bool(_mk_p(**{**st,'loaded':True,'f_val':1.})['eligible'][0]))

        # (2) Host ledger revalidation: fast-path zero, exact-nonnegative pass, prior-floor-only exact-negative,
        #     mapped_self/other_self exact-negative REJECT, overflow REJECT, count mismatch REJECT, dup key REJECT!
        kp_syn=dict(floor_pairs=((0,1),),mapped_self_pairs=((5,6),),other_self_pairs=((7,8),),expected_ms_im=0.001)
        def _mk_buf(n_ev=0,*,loc_ovf=False,stp_ovf=False,glb_ovf=False,tot_override=None):
            G=b.rt.HUMANUP_M1_HF5_PROV_GLOBAL_CAP
            return dict(
                total_count=np.int32(n_ev if tot_override is None else tot_override),
                captured=np.int32(n_ev),
                local_overflow=np.bool_(loc_ovf),step_overflow=np.bool_(stp_ovf),global_overflow=np.bool_(glb_ovf),
                valid=np.zeros((G,),bool),global_ctrl=np.full((G,),-1,np.int32),local_ctrl=np.full((G,),-1,np.int32),
                lane_id=np.full((G,),-1,np.int32),m1_index=np.full((G,),-1,np.int32),
                substep=np.zeros((G,),np.int32),c_idx=np.full((G,),-1,np.int32),cat=np.zeros((G,),np.int32),
                geom0=np.full((G,),-1,np.int32),geom1=np.full((G,),-1,np.int32),
                efc_addr=np.full((G,),-1,np.int32),efc_dim=np.zeros((G,),np.int32),
                dist=np.zeros((G,),np.float32),margin=np.zeros((G,),np.float32),
                rel_vn=np.zeros((G,),np.float32),row_mean_vn=np.zeros((G,),np.float32),normal=np.zeros((G,),np.float32),
                row_mask=np.zeros((G,4),bool),row_idx=np.full((G,4),-1,np.int32),row_type=np.full((G,4),-1,np.int32),
                row_force=np.zeros((G,4),np.float32),row_aref=np.zeros((G,4),np.float32),
                row_r=np.zeros((G,4),np.float32),row_s=np.zeros((G,4),np.float32),row_tau=np.zeros((G,4),np.float32),
                row_J=np.zeros((G,4,29),np.float32),qacc=np.zeros((G,29),np.float32))
        def _fill_slot(buf,si,*,cat=2,g0=5,g1=6,dist=-0.006,marg=0.001,rvn=0.1,rmvn=0.1,exact_pos=True,gc=10,lid=3,sub=2,cid=4):
            buf['valid'][si]=True;buf['global_ctrl'][si]=gc;buf['local_ctrl'][si]=0;buf['lane_id'][si]=lid
            buf['m1_index'][si]=0;buf['substep'][si]=sub;buf['c_idx'][si]=cid;buf['cat'][si]=cat
            buf['geom0'][si]=g0;buf['geom1'][si]=g1;buf['efc_addr'][si]=10;buf['efc_dim'][si]=3
            buf['dist'][si]=np.float32(dist);buf['margin'][si]=np.float32(marg)
            buf['rel_vn'][si]=np.float32(rvn);buf['row_mean_vn'][si]=np.float32(rmvn);buf['normal'][si]=np.float32(0.)
            buf['row_mask'][si,:]=True;buf['row_idx'][si,:]=np.arange(10,14,dtype=np.int32);buf['row_type'][si,:]=6
            buf['row_force'][si,:]=0.
            if exact_pos:
                # Pure FP32 cancellation: exact dyadic residual > 0 while stored FP32 r32 < 0 within tau!
                buf['row_J'][si,0,0]=np.float32(1.0);buf['row_J'][si,0,1]=np.float32(1.0)
                buf['qacc'][si,0]=np.float32(500.0);buf['qacc'][si,1]=np.float32(-500.0)
                buf['row_aref'][si,:]=np.float32(-1.0);buf['row_aref'][si,0]=np.float32(-1e-5)
                buf['row_r'][si,:]=np.float32(1.0);buf['row_r'][si,0]=np.float32(-1e-5)
                buf['row_s'][si,:]=np.float32(1.0);buf['row_s'][si,0]=np.float32(1000.00001)
                buf['row_tau'][si,:]=np.float32(1e-4);buf['row_tau'][si,0]=np.float32(5e-4)
            else:
                buf['row_aref'][si,:]=np.float32(-1.0);buf['row_aref'][si,0]=np.float32(2e-5)
                buf['row_r'][si,:]=np.float32(1.0);buf['row_r'][si,0]=np.float32(-2e-5)
                buf['row_s'][si,:]=np.float32(1.0);buf['row_s'][si,0]=np.float32(2e-5)
                buf['row_tau'][si,:]=np.float32(1e-4)
        # Zero fast path
        r0=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(_mk_buf(0),known_pairs=kp_syn)
        self.assertTrue(r0['ok']);self.assertEqual(r0['status'],'NO_PROVISIONAL_EVENTS')
        # Exact nonnegative across mapped_self + other_self -> EXACT_REVALIDATED_OK!
        b_ok=_mk_buf(2)
        _fill_slot(b_ok,0,cat=2,g0=5,g1=6,dist=-0.006,marg=0.001,exact_pos=True,lid=1)
        _fill_slot(b_ok,1,cat=3,g0=7,g1=8,dist=-3e-4,marg=0.0,rvn=-0.02,rmvn=-0.02,exact_pos=True,lid=2)
        r_ok=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(b_ok,known_pairs=kp_syn)
        self.assertTrue(r_ok['ok'],r_ok['reasons']);self.assertEqual(r_ok['status'],'EXACT_REVALIDATED_OK')
        self.assertEqual((r_ok['exact_revalidated_count'],r_ok['floor_prior_engineering_count'],r_ok['unresolved_count']),(2,0,0))
        self.assertEqual(r_ok['by_category'],dict(floor=0,mapped_self=1,other_self=1))
        self.assertEqual(r_ok['by_direction'],dict(separating=1,approaching=1))
        # Exact negative within tau: floor passes ONLY as PRIOR_FLOOR_ENGINEERING_OK; mapped_self & other_self REJECTED!
        b_fl=_mk_buf(1);_fill_slot(b_fl,0,cat=1,g0=0,g1=1,dist=-5e-4,marg=0.0,exact_pos=False)
        r_fl=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(b_fl,known_pairs=kp_syn)
        self.assertTrue(r_fl['ok']);self.assertEqual(r_fl['status'],'PRIOR_FLOOR_ENGINEERING_OK')
        self.assertEqual((r_fl['exact_revalidated_count'],r_fl['floor_prior_engineering_count']),(0,1))
        for bad_cat,g0_,g1_,d_,m_ in ((2,5,6,-0.006,0.001),(3,7,8,-3e-4,0.0)):
            b_neg=_mk_buf(1);_fill_slot(b_neg,0,cat=bad_cat,g0=g0_,g1=g1_,dist=d_,marg=m_,exact_pos=False)
            r_neg=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(b_neg,known_pairs=kp_syn)
            self.assertFalse(r_neg['ok']);self.assertEqual(r_neg['unresolved_count'],1)
        # Stationary: no negative row tolerance, including for floor.
        for cat,g0,g1,marg in ((1,0,1,0.),(2,5,6,.001),(3,7,8,0.)):
            stbuf=_mk_buf(1)
            _fill_slot(stbuf,0,cat=cat,g0=g0,g1=g1,dist=-.00066269,marg=marg,rvn=-4.656613e-9,rmvn=4.842877e-8)
            stbuf['row_J'][0]=0.;stbuf['qacc'][0]=0.
            stbuf['row_aref'][0]=-1.;stbuf['row_r'][0]=1.;stbuf['row_tau'][0]=np.float32(1e-4)
            rr=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(stbuf,known_pairs=kp_syn)
            self.assertTrue(rr['ok'],rr['reasons'])
            self.assertEqual(rr['events'][0]['classification'],'EXACT_REVALIDATED_STATIONARY')
            stbuf['row_aref'][0,0]=np.float32(1e-5);stbuf['row_r'][0,0]=np.float32(-1e-5)
            self.assertFalse(b.rt.humanup_m1_hf5_revalidate_provisional_ledger(stbuf,known_pairs=kp_syn)['ok'])
        # Overflow, count mismatch, duplicate event key ALL fail closed!
        self.assertFalse(b.rt.humanup_m1_hf5_revalidate_provisional_ledger(_mk_buf(0,loc_ovf=True),known_pairs=kp_syn)['ok'])
        self.assertFalse(b.rt.humanup_m1_hf5_revalidate_provisional_ledger(_mk_buf(0,stp_ovf=True),known_pairs=kp_syn)['ok'])
        self.assertFalse(b.rt.humanup_m1_hf5_revalidate_provisional_ledger(_mk_buf(0,glb_ovf=True),known_pairs=kp_syn)['ok'])
        self.assertFalse(b.rt.humanup_m1_hf5_revalidate_provisional_ledger(_mk_buf(1,tot_override=2),known_pairs=kp_syn)['ok'])
        b_dup=_mk_buf(2)
        _fill_slot(b_dup,0,cat=2,g0=5,g1=6,exact_pos=True,gc=10,lid=1,sub=2,cid=4)
        _fill_slot(b_dup,1,cat=2,g0=5,g1=6,exact_pos=True,gc=10,lid=1,sub=2,cid=4)
        self.assertFalse(b.rt.humanup_m1_hf5_revalidate_provisional_ledger(b_dup,known_pairs=kp_syn)['ok'])

        # (3) Monitor validates exact_revalidation summary & flags!
        z_frt=dict(floor_res_tol_contacts=0,floor_res_tol_sep_contacts=0,floor_res_tol_app_contacts=0,
                   floor_res_tol_controls=0,floor_res_tol_sep_controls=0,floor_res_tol_app_controls=0,
                   floor_res_tol_neg_max=0.,floor_res_tol_tau_max=0.,floor_res_tol_ratio_max=0.)
        def _mk_mon_u(rev):
            st=dict(dispatched=100,full20=100,partial=0,ordinary_reward_calls=100,emergency_penalty_calls=0,
                gross_fault=0,gross_self=0,tech_invalid=0,full20_ordinary=100,partial_ordinary=0,
                full20_emergency=0,partial_emergency=0,full20_tech=0,partial_tech=0,rew_emergency_total=0.,
                gross_rate_of_at_risk_lanes=0.,unroll_survive_all_steps_rate=1.,
                milestones=dict(m_dwell3_lanes=5,e_dwell3_lanes=2,e_dwell3_with_sev25_frac=0.),**z_frt)
            return dict(unroll=11,technical_fault=False,row_conservation_violations={},fallen=st,standing=dict(st),
                exact_revalidation=rev,advantage_diagnostics=dict(adv_raw_sev25_minus_clean=0.),
                self_event_monitor=dict(lanes_sev25_any=0,lanes_sev25_unresolved_term_or_end=0,
                    lanes_near_rsum_unresolved_term_or_end=0,time_aligned_witnesses=[]))
        m_ex=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_mon_u(r_ok)],require_floor_res_tol=True)
        self.assertEqual(m_ex['status'],'CONTINUE');self.assertIn('EXACT_REVALIDATED_EVENTS_PRESENT',m_ex['review_flags'])
        m_fp=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_mon_u(r_fl)],require_floor_res_tol=True)
        self.assertEqual(m_fp['status'],'CONTINUE');self.assertIn('PRIOR_FLOOR_ENGINEERING_EXACT_NEGATIVE_USED',m_fp['review_flags'])
        m_bd=b.humanup_m1_stage1_hf5_ppo_monitor([_mk_mon_u(r_neg)],require_floor_res_tol=True)
        self.assertEqual(m_bd['status'],'HOLD_PPO_TECHNICAL');self.assertIn('exact_revalidation_failed',m_bd['reason'])

        # (4) Eval active-prefix provisional capture + host revalidation (post-done padding ignored!)
        jp=np;jax=HumanUPM1Stage1HF5Test._fake_jax()
        jax.clear_caches=lambda:None;jax.block_until_ready=lambda x:x
        def _fv(fn):
            def _w(*a):
                n0=jax.tree_util.tree_leaves(a[0])[0].shape[0]
                return jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=0),*[fn(*[jax.tree_util.tree_map(lambda y:y[i],x) for x in a]) for i in range(n0)])
            return _w
        jax.vmap=_fv
        @dataclass
        class _ED2:qpos:object;qvel:object;time:object
        @dataclass
        class _ES2:obs:object;data:object;info:object;reward:object=np.float32(0.);done:object=np.float32(0.)
        Kloc=b.rt.HUMANUP_M1_HF5_PROV_LOCAL_CAP
        def _mk_pv_zero():
            return dict(
                valid=np.zeros((Kloc,),bool),substep=np.zeros((Kloc,),np.int32),c_idx=np.full((Kloc,),-1,np.int32),
                cat=np.zeros((Kloc,),np.int32),geom0=np.full((Kloc,),-1,np.int32),geom1=np.full((Kloc,),-1,np.int32),
                efc_addr=np.full((Kloc,),-1,np.int32),efc_dim=np.zeros((Kloc,),np.int32),
                dist=np.zeros((Kloc,),np.float32),margin=np.zeros((Kloc,),np.float32),
                rel_vn=np.zeros((Kloc,),np.float32),row_mean_vn=np.zeros((Kloc,),np.float32),normal=np.zeros((Kloc,),np.float32),
                row_mask=np.zeros((Kloc,4),bool),row_idx=np.full((Kloc,4),-1,np.int32),row_type=np.full((Kloc,4),-1,np.int32),
                row_force=np.zeros((Kloc,4),np.float32),row_aref=np.zeros((Kloc,4),np.float32),
                row_r=np.zeros((Kloc,4),np.float32),row_s=np.zeros((Kloc,4),np.float32),row_tau=np.zeros((Kloc,4),np.float32),
                row_J=np.zeros((Kloc,4,29),np.float32),qacc=np.zeros((Kloc,29),np.float32))
        def _mk_et2(is_s):
            rz=0.72 if is_s else 0.0626;hz=1.05 if is_s else 0.1021
            b8=np.zeros(8,bool);i8=np.zeros(8,np.int32);f8=np.zeros(8,np.float32)
            ms=dict(c_peak_depth=f8.copy(),c_rsum_ratio_max=f8.copy(),ev_opened_c=i8.copy(),ev_closed_c=i8.copy(),
                    ev_open=b8.copy(),ev_open_sev25=b8.copy(),ev_near_rsum_open=b8.copy(),ep_any_sev25=b8.copy())
            rw={k:np.float32(0.) for k in ('orientation','height','head_height','base_height','dof_pos_limits')}
            return _ES2(np.zeros(868,np.float32),
                _ED2(np.array([0.,0.,rz,1.,0.,0.,0.]+[0.]*23,np.float32),np.zeros(29,np.float32),np.float32(0.)),
                dict(m1_index=np.int32(4 if is_s else 0),m1_tick=np.int32(0),steps=np.int32(0),
                     m1_substeps=np.int32(20),m1_last_height=np.float32(0.),m1_clipped=np.zeros(23,np.float32),
                     m1_target=np.zeros(23,np.float32),m1_last_torque=np.zeros(23,np.float32),
                     m1_fatal=np.bool_(False),m1_physical_fault=np.bool_(False),m1_source_fault=np.bool_(False),
                     m1_tech_fault=np.bool_(False),m1_gross_fault=np.bool_(False),m1_gross_ground_fault=np.bool_(False),
                     m1_gross_self_fault=np.bool_(False),m1_hard_joint_fault=np.bool_(False),m1_hard_severe_root_fault=np.bool_(False),
                     m1_shadow_self_3mm=np.bool_(False),m1_shadow_self_6mm=np.bool_(False),
                     m1_ordinary_reward_called=np.bool_(True),m1_emergency_penalty_applied=np.bool_(False),
                     m1_raw_reward=rw,m1_weighted_reward=rw,truncation=np.float32(0.),m1_hf5_ms=ms,
                     m1_prov_count=np.int32(0),m1_prov_overflow=np.bool_(False),m1_prov_slots=_mk_pv_zero(),
                     m1_witness=dict(valid=np.bool_(True),unknown=np.int32(0),no_external=np.bool_(True),
                         force_excess=np.float32(0.),command_excess=np.float32(0.),foot_load=np.array([150.,150.],np.float32),
                         other_load=np.float32(0.),bw=np.float32(300.),ground_pen=np.float32(0.01),ground_gap=np.float32(0.01),
                         guard_gap=np.float32(0.05),joint_excess=np.float32(0.),root_height=np.float32(rz),root_speed=np.float32(0.),
                         head=np.array([0.,hz,0.],np.float32),up=np.float32(0.95))))
        class _EvTask2:
            def __init__(self,exact_pos):self.exact_pos=exact_pos
            def step(self,st,act):
                n=st.obs.shape[0];was_done=(st.done!=0)
                tk=st.info['m1_tick']+np.where(was_done,0,1).astype(np.int32)
                done=was_done.astype(np.float32);trunc=np.zeros(n,np.float32)
                fat=np.zeros(n,bool);src=np.zeros(n,bool)
                # Lane 0 dies at step 2 with source fatal -> steps 3..4 are inactive post-done padding!
                die0=(~was_done)&(tk==2)&(np.arange(n)==0)
                fat|=die0;src|=die0;done=np.where(die0,1.0,done)
                tmo=(~was_done)&(tk==4)&(~fat);done=np.where(tmo,1.0,done);trunc=np.where(tmo,1.0,trunc)
                pvs=jax.tree_util.tree_map(lambda x:np.zeros_like(x),st.info['m1_prov_slots'])
                pvc=np.zeros(n,np.int32);pvo=np.zeros(n,bool)
                # Inject active provisional event on lane 0 at step 1 AND bogus overflow on post-done lane 0 at step 3!
                if bool((~was_done[0]) and tk[0]==1):
                    pvc[0]=1;pvs['valid'][0,0]=True;pvs['substep'][0,0]=2;pvs['c_idx'][0,0]=4;pvs['cat'][0,0]=2
                    pvs['geom0'][0,0]=5;pvs['geom1'][0,0]=6;pvs['efc_addr'][0,0]=10;pvs['efc_dim'][0,0]=3
                    pvs['dist'][0,0]=-0.006;pvs['margin'][0,0]=0.001;pvs['rel_vn'][0,0]=0.1;pvs['row_mean_vn'][0,0]=0.1
                    pvs['row_mask'][0,0,:]=True;pvs['row_idx'][0,0,:]=np.arange(10,14,dtype=np.int32);pvs['row_type'][0,0,:]=6
                    if self.exact_pos:
                        pvs['row_J'][0,0,0,0]=1.0;pvs['row_J'][0,0,0,1]=1.0
                        pvs['qacc'][0,0,0]=500.0;pvs['qacc'][0,0,1]=-500.0
                        pvs['row_aref'][0,0,:]=-1.0;pvs['row_aref'][0,0,0]=-1e-5
                        pvs['row_r'][0,0,:]=1.0;pvs['row_r'][0,0,0]=-1e-5
                        pvs['row_s'][0,0,:]=1.0;pvs['row_s'][0,0,0]=1000.00001
                        pvs['row_tau'][0,0,:]=1e-4;pvs['row_tau'][0,0,0]=5e-4
                    else:
                        pvs['row_aref'][0,0,:]=-1.0;pvs['row_aref'][0,0,0]=2e-5
                        pvs['row_r'][0,0,:]=1.0;pvs['row_r'][0,0,0]=-2e-5
                        pvs['row_s'][0,0,:]=1.0;pvs['row_s'][0,0,0]=2e-5;pvs['row_tau'][0,0,:]=1e-4
                if bool(was_done[0]):
                    pvc[0]=99;pvo[0]=True # post-done padding MUST be ignored!
                rw=dict(orientation=np.ones(n,np.float32))
                info={**st.info,'m1_tick':tk,'steps':st.info['steps']+1,'m1_fatal':fat,'m1_source_fault':src,
                      'm1_prov_count':pvc,'m1_prov_overflow':pvo,'m1_prov_slots':pvs,'truncation':trunc,
                      'm1_raw_reward':rw,'m1_weighted_reward':rw}
                return _ES2(st.obs.copy(),_ED2(st.data.qpos.copy(),st.data.qvel.copy(),st.data.time+np.float32(0.02)),
                            info,np.ones(n,np.float32),done)
        p_ev=b.rt.humanup_m1_rma_init(jax,jp,np.array([0,13],np.uint32))
        nm_e=np.zeros(868,np.float32);nv_e=np.ones(868,np.float32)
        ev_ok=b.rt.humanup_m1_evaluate_policy(jax,jp,_EvTask2(True),_mk_et2(False),_mk_et2(True),None,p_ev,nm_e,nv_e,
            b.HUMANUP_M1_R2_GATES,horizon=4,num_stochastic=1,seed=99,direct_gaussian=True,stage1_hf5=True,
            hf5_self_shadow_only=True,known_pairs=kp_syn,expected_ms_im=0.001)
        self.assertFalse(ev_ok['privileged']['decision_gates']['any_technical_fault'])
        self.assertTrue(ev_ok['privileged']['decision_gates']['exact_revalidation']['ok'])
        self.assertEqual(ev_ok['privileged']['decision_gates']['exact_revalidation']['exact_revalidated_count'],1)
        ev_bad=b.rt.humanup_m1_evaluate_policy(jax,jp,_EvTask2(False),_mk_et2(False),_mk_et2(True),None,p_ev,nm_e,nv_e,
            b.HUMANUP_M1_R2_GATES,horizon=4,num_stochastic=1,seed=99,direct_gaussian=True,stage1_hf5=True,
            hf5_self_shadow_only=True,known_pairs=kp_syn,expected_ms_im=0.001)
        self.assertTrue(ev_bad['privileged']['decision_gates']['any_technical_fault'])
        self.assertFalse(ev_bad['privileged']['decision_gates']['exact_revalidation']['ok'])

    def test_hf5_u24_oom_resume_allocator_contract_and_rolling_pair_atomicity(self):
        import io,json,tarfile
        from types import SimpleNamespace
        from unittest import mock
        # (1) Fix A: Allocator env check, startup headroom math, device memory stats, and launcher contract
        ok_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',
                    XLA_PYTHON_CLIENT_ALLOCATOR='default')
        ok_f,ok_errs=b.humanup_m1_hf5_allocator_env_check(ok_env)
        self.assertTrue(ok_f);self.assertEqual(ok_errs,[])
        for bad_e in (
            dict(ok_env,XLA_PYTHON_CLIENT_PREALLOCATE='false'),
            dict(ok_env,XLA_PYTHON_CLIENT_MEM_FRACTION='0.90'),
            dict(ok_env,XLA_PYTHON_CLIENT_ALLOCATOR='platform'),
            dict(ok_env,JAX_CUDA_CLIENT_MEM_FRACTION='0.85'),
            dict(ok_env,TF_FORCE_GPU_ALLOW_GROWTH='true'),
            dict(ok_env,XLA_FLAGS='--xla_gpu_memory_limit_mb=8000'),
        ):
            bf,be=b.humanup_m1_hf5_allocator_env_check(bad_e)
            self.assertFalse(bf,f'expected fail for {bad_e}');self.assertTrue(len(be)>0)
        # RTX 3060 12288 MiB: 652 + ceil(12288*0.85)=10445 + 256 = 11353 <= 11673 (95%) -> OK!
        h_ok,h_proj,h_pool=b.humanup_m1_hf5_prealloc_headroom_ok(652,12288)
        self.assertTrue(h_ok);self.assertEqual((h_pool,h_proj),(10445,11353))
        # High external occupancy (1100 MiB) -> 1100+10445+256=11801 > 11673 -> FAIL!
        self.assertFalse(b.humanup_m1_hf5_prealloc_headroom_ok(1100,12288)[0])
        self.assertFalse(b.humanup_m1_hf5_prealloc_headroom_ok(0,0)[0])
        # Device memory stats helper (available & unavailable fallback)
        fake_dev=SimpleNamespace(platform='gpu',memory_stats=lambda:dict(
            bytes_in_use=1024**3,peak_bytes_in_use=2*1024**3,bytes_limit=10*1024**3,largest_free_block_bytes=512*1024**2))
        ms_ok=b.humanup_m1_hf5_device_memory_stats(SimpleNamespace(devices=lambda:[fake_dev]))
        self.assertTrue(ms_ok['available']);self.assertEqual(ms_ok['bytes_in_use'],1024**3)
        self.assertEqual(ms_ok['peak_bytes_in_use'],2*1024**3)
        ms_na=b.humanup_m1_hf5_device_memory_stats(SimpleNamespace(devices=lambda:[SimpleNamespace(platform='cpu')]))
        self.assertFalse(ms_na['available'])
        # Launcher tokens: extend preallocate=0.85 + headroom guard + legacy preallocate=false preserved!
        sh=Path(__file__).resolve().with_name('iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        for tok in ('XLA_PYTHON_CLIENT_PREALLOCATE=true','XLA_PYTHON_CLIENT_MEM_FRACTION=0.85',
                    'XLA_PYTHON_CLIENT_ALLOCATOR=default','EXTEND_GPU_PREALLOC_HEADROOM_STOP',
                    'EXTEND_CONFLICTING_XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE=false'):
            self.assertIn(tok,sh)

        # (2) Fix B: Rolling pair atomic publish, old-pair cleanup, fault-injection preservation, & scheduled CP cleanup
        with tempfile.TemporaryDirectory() as tmp:
            sp=Path(tmp)
            def _win_write(path,data):
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
                try:os.write(fd,data)
                finally:os.close(fd)
            def _mk_fns(u,fail_col=False):
                lrn={'unroll':np.int32(u),'control_counter':np.int32(u*32),'ppo_updates':np.int32(u*20)}
                col={'control_counter':np.int32(u*32),'m1_tick':np.zeros(4,np.int32)}
                def _sl(nm):return b.save_npz(sp,nm,lrn)
                def _sc(nm):
                    if fail_col:raise OSError('simulated_disk_full')
                    return b.save_npz(sp,nm,col)
                return _sl,_sc,dict(param_sha256=f'{u:064x}',plan_sha256='p'*64)
            with mock.patch.object(b.rt,'write',side_effect=_win_write):
                sl25,sc25,m25=_mk_fns(25)
                r25,_=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=25,ctrl=800,trans=6553600,
                    save_learner_fn=sl25,save_collector_fn=sc25,meta_dict=m25)
                self.assertEqual(r25['unroll'],25)
                self.assertTrue((sp/r25['file']).is_file())
                self.assertTrue((sp/r25['collector_file']).is_file())
                self.assertTrue((sp/r25['receipt_file']).is_file())
                self.assertEqual(json.loads((sp/'rolling_latest_receipt.json').read_text(encoding='utf-8'))['unroll'],25)
                # Publish U26 rolling -> U25 files removed cleanly, pointer atomically updated to U26!
                sl26,sc26,m26=_mk_fns(26)
                r26,_=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=26,ctrl=832,trans=6815744,
                    save_learner_fn=sl26,save_collector_fn=sc26,meta_dict=m26,prev_rolling=r25)
                self.assertFalse((sp/r25['file']).exists())
                self.assertFalse((sp/r25['collector_file']).exists())
                self.assertFalse((sp/r25['receipt_file']).exists())
                self.assertTrue((sp/r26['file']).is_file())
                self.assertEqual(json.loads((sp/'rolling_latest_receipt.json').read_text(encoding='utf-8'))['unroll'],26)
                # Fault injection during U27 collector write -> U26 pair & pointer MUST remain 100% intact!
                sl27,sc27,m27=_mk_fns(27,fail_col=True)
                with self.assertRaises(OSError):
                    b.humanup_m1_hf5_publish_rolling_pair(sp,u1=27,ctrl=864,trans=7077888,
                        save_learner_fn=sl27,save_collector_fn=sc27,meta_dict=m27,prev_rolling=r26)
                self.assertTrue((sp/r26['file']).is_file())
                self.assertTrue((sp/r26['collector_file']).is_file())
                self.assertTrue((sp/r26['receipt_file']).is_file())
                self.assertEqual(json.loads((sp/'rolling_latest_receipt.json').read_text(encoding='utf-8'))['unroll'],26)
                # No leftover partial U27 learner/tmp files
                self.assertFalse(any(p.name.startswith('cp_rolling_u27_') or p.name.endswith('.tmp') for p in sp.iterdir()))
                # Scheduled CP U28 cleanup updates rolling_latest_receipt.json atomically to U28 BEFORE removing U26 rolling pair!
                (sp/'cp_u28_0896_7340032.npz').write_bytes(b'U28_LRN')
                (sp/'cp_u28_0896_7340032_collector.npz').write_bytes(b'U28_COL')
                (sp/'cp_u28_receipt.json').write_bytes(b'{"checkpoint":"U28"}')
                sched28=dict(checkpoint='U28',file='cp_u28_0896_7340032.npz',
                    collector_file='cp_u28_0896_7340032_collector.npz',param_sha256='d'*64,unroll=28)
                r_none,last_d=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=28,ctrl=896,trans=7340032,
                    save_learner_fn=None,save_collector_fn=None,meta_dict={},prev_rolling=r26,
                    is_scheduled_cp=True,sched_rec=sched28)
                self.assertIsNone(r_none);self.assertEqual(last_d,sched28)
                self.assertFalse((sp/r26['file']).exists())
                self.assertFalse((sp/r26['collector_file']).exists())
                self.assertFalse((sp/r26['receipt_file']).exists())
                ptr28=json.loads((sp/'rolling_latest_receipt.json').read_text(encoding='utf-8'))
                self.assertEqual((ptr28['checkpoint_kind'],ptr28['checkpoint'],ptr28['unroll'],ptr28['file'],ptr28['collector_file']),
                                 ('scheduled','U28',28,'cp_u28_0896_7340032.npz','cp_u28_0896_7340032_collector.npz'))

        # (3) Fix C: Real pDHAkcvk U24 scheduled-CP HOLD authentication & negative guards
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_U24_ARCHIVE',''),
               os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_pDHAkcvk.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_pDHAkcvk.tar.gz')]
        u24_arc=next((Path(p) for p in cands if p and Path(p).is_file() and 'pDHAkcvk' in Path(p).name),None)
        if u24_arc is None:
            self.skipTest('Exact U24 OOM HOLD archive (pDHAkcvk) unavailable')
        args=(u24_arc,b.HUMANUP_M1_S1_HF5_EXTEND_U24_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertEqual(ev['resume_kind'],'REVIEWED_HOLD_SCHEDULED_CP_PREFIX')
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U24_PARAM_SHA)
        self.assertNotEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U24_LOST_U25_PARAM_SHA)
        self.assertEqual(ev['learner']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U24_LRN_SHA)
        self.assertEqual(ev['collector']['sha256'],b.HUMANUP_M1_S1_HF5_EXTEND_U24_COL_SHA)
        self.assertIsNone(ev['eval_report_sha256'])
        st=ev['state']
        self.assertEqual((st['unroll'],st['control_counter'],st['committed_ppo_rows'],st['ppo_updates'],
                          st['history_updates'],st['rma_counter'],st['normalizer_updates'],
                          st['normalizer_count'],st['standing_lanes']),
                         (24,768,6291456,480,40,26,769,6299649.0,1638))
        pa=ev['parent_accounting']
        self.assertEqual(pa,dict(
            historical_status='HOLD_PPO_TECHNICAL',
            parent_collected_unrolls=25,parent_completed_unrolls=24,
            parent_committed_ppo_trained_rows=6291456,parent_discarded_u5_rows=262144,
            parent_physical_dispatched_controls=6553600,parent_physical_actual_substeps=131007790,
            parent_ppo_updates=480,parent_history_updates=40,parent_rma_counter=26,parent_normalizer_updates=769))
        lp=ev['lost_u25_and_u26_provenance']
        self.assertEqual((lp['lost_non_durable_u25_unroll'],lp['lost_u25_rows'],lp['lost_u25_actual_substeps'],
                          lp['lost_u25_param_sha256'],lp['incomplete_u26_unroll']),
                         (25,262144,5241578,b.HUMANUP_M1_S1_HF5_EXTEND_U24_LOST_U25_PARAM_SHA,26))
        self.assertEqual([r['unroll'] for r in hist],[1,23,24])  # U25 excluded; U24 is durable baseline!
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(col['obs_oldest_old_history'].shape,(8192,74))
        self.assertGreater(float(np.min(lrn['params__std'])),0.54)
        del lrn,col
        # Wrong expected SHA rejected fail-closed!
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(u24_arc,'0'*64,*args[2:])
        # Unpinned irregular start=24 complete U32 (fake parent_resume_ref SHA) -> rejected fail-closed!
        cand_u8=[os.environ.get('IARL_HUMANUP_M1_HF5_EXTEND_U8_ARCHIVE',''),
                 str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz'),
                 str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_vrJMzDsf.tar.gz')]
        u8_p=next((Path(p) for p in cand_u8 if p and Path(p).is_file()),None)
        if u8_p is not None:
            with tempfile.TemporaryDirectory() as tmp2:
                m8={};d8=[]
                with tarfile.open(u8_p,'r:gz') as tf:
                    for m in tf:
                        if m.isdir():d8.append(m.name)
                        else:m8[m.name]=tf.extractfile(m).read()
                pk8=[k for k in m8 if k.endswith('/plan.json')][0]
                old_s8=pk8.split('/')[0];m_bad=dict(m8);p_obj=json.loads(m_bad[pk8])
                p_obj['schema']=b.HUMANUP_M1_S1_HF5_EXTEND_SCHEMA;p_obj['extension_cap_unroll']=128
                p_obj['budget'].update(start_unroll=24,max_unrolls=32,run_max_unrolls=8,max_transitions=32*8192*32,
                                       max_ppo_updates=640,max_history_updates=40,max_rma_counter=34,
                                       expected_normalizer_update_steps=1025)
                p_obj['parent_resume_ref']=dict(archive=dict(sha256='e'*64),resume_kind='REVIEWED_HOLD_SCHEDULED_CP_PREFIX',state=dict(unroll=24))
                p_raw8=b.rt.canonical(p_obj);ndig8=b.rt.sha(p_raw8);new_s8='iarl_humanup_m1_s1_hf5_ppo_resume_'+ndig8
                m_bad[pk8]=p_raw8
                m_bad3={((new_s8+'/'+k.split('/',1)[1]) if k.startswith(old_s8+'/') else k):v for k,v in m_bad.items()}
                p_u32_bad=Path(tmp2)/'u32_bad_origin.tar.gz'
                with tarfile.open(p_u32_bad,'w:gz') as tf:
                    for dn in d8:
                        ti=tarfile.TarInfo(new_s8 if dn==old_s8 else dn);ti.type=tarfile.DIRTYPE;tf.addfile(ti)
                    for nm_k,dat in m_bad3.items():
                        ti=tarfile.TarInfo(nm_k);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP'):
                    b.humanup_m1_hf5_extend_resume_ref(p_u32_bad,b.rt.sha(p_u32_bad.read_bytes()),*args[2:])

    def test_hf5_u24_boot_projection_adapter_and_rolling_pointer_lifecycle(self):
        import io,json,sys
        from types import SimpleNamespace
        from unittest import mock
        # (1) Real subprocess test of humanup_m1_hf5_historical_bootstrap_verify (ZERO native, parent env unmutated!)
        exp_sha='ab'*32
        with tempfile.TemporaryDirectory() as tmp:
            troot=Path(tmp)
            stub=(
                'import os, sys\n'
                'def ssrpc_bootstrap_identity(root):\n'
                '    if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false":\n'
                '        raise RuntimeError("M470_H4M12_SSRPC_BOOT_ENV")\n'
                '    if "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ or "XLA_PYTHON_CLIENT_ALLOCATOR" in os.environ:\n'
                '        raise RuntimeError("M470_H4M12_SSRPC_BOOT_EXTEND_LEAK")\n'
                '    if os.environ.get("INJECT_NATIVE_LEAK") == "1":\n'
                '        sys.modules["jax"] = object()\n'
                f'    return "{exp_sha}"\n'
            )
            (troot/'m463_push_ppo_train.py').write_text(stub,encoding='utf-8')
            parent_env=dict(os.environ,
                JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='true',
                XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default')
            for k in b.HUMANUP_M1_S1_HF5_EXTEND_CONFLICT_ENVS:
                parent_env.pop(k,None)
            parent_env.pop('XLA_FLAGS',None)
            with mock.patch.dict(os.environ,parent_env,clear=True):
                rec=b.humanup_m1_hf5_historical_bootstrap_verify(troot,exp_sha)
                self.assertEqual(rec['historical_bootstrap_sha256'],exp_sha)
                self.assertEqual(rec['verified_via'],'HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION')
                self.assertFalse(rec['parent_env_mutated'])
                self.assertFalse(rec['native_imported_in_verifier'])
                self.assertEqual(rec['active_process_allocator_env'],dict(
                    XLA_PYTHON_CLIENT_PREALLOCATE='true',
                    XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',
                    XLA_PYTHON_CLIENT_ALLOCATOR='default'))
                # Parent process env MUST remain untouched!
                self.assertEqual(os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'],'true')
                self.assertEqual(os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'],'0.85')
                self.assertEqual(os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'],'default')
                # Wrong expected bootstrap SHA rejected fail-closed
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_HISTORICAL_BOOTSTRAP_DRIFT'):
                    b.humanup_m1_hf5_historical_bootstrap_verify(troot,'cd'*32)
                # Native leak in verifier subprocess rejected fail-closed
                with mock.patch.dict(os.environ,{'INJECT_NATIVE_LEAK':'1'}):
                    with self.assertRaisesRegex(RuntimeError,'M1_HF5_HISTORICAL_BOOTSTRAP_SUBPROCESS'):
                        b.humanup_m1_hf5_historical_bootstrap_verify(troot,exp_sha)
            # Wrong active allocator env rejected BEFORE subprocess
            for bad_alloc in (
                dict(parent_env,XLA_PYTHON_CLIENT_PREALLOCATE='false'),
                dict(parent_env,XLA_PYTHON_CLIENT_MEM_FRACTION='0.90'),
                dict(parent_env,XLA_PYTHON_CLIENT_ALLOCATOR='platform'),
            ):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ALLOCATOR_ENV'):
                    b.humanup_m1_hf5_historical_bootstrap_verify(troot,exp_sha,env=bad_alloc)

        # (2) Legacy vs HF5 extend adapter behavior in humanup_m1_native_import
        old_stub=dict(bootstrap=exp_sha,nvcc=dict(path='nvcc_compat.py',bytes=1,sha256='0'*64))
        fake_mj=SimpleNamespace(__version__='3.2.7')
        fake_jax=SimpleNamespace(__version__='0.4.35',numpy=np,default_backend=lambda:'gpu',
            process_count=lambda:1,local_device_count=lambda:1,
            config=SimpleNamespace(x64_enabled=False),
            local_devices=lambda backend=None:[SimpleNamespace(device_kind='RTX 3060')],
            devices=lambda:[SimpleNamespace(device_kind='RTX 3060')])
        fake_jaxlib=SimpleNamespace(__version__='0.4.35')
        fake_mjx=SimpleNamespace()
        fake_train=SimpleNamespace(EpisodeWrapper=object,VmapWrapper=object)
        seen_alloc_at_import=[]
        def _fake_load_model_imports(old_d,**kw):
            seen_alloc_at_import.append((os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
                os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                os.environ.get('XLA_PYTHON_CLIENT_ALLOCATOR')))
            return fake_mj,None,None
        # Ensure jax/jaxlib absent during preimport check and stubbed on import
        import builtins
        real_import=builtins.__import__
        def _stub_import(name,globals=None,locals=None,fromlist=(),level=0):
            if name in ('jax','jax.numpy'):return fake_jax
            if name=='jaxlib':return fake_jaxlib
            if name=='mujoco' and 'mjx' in fromlist:return SimpleNamespace(mjx=fake_mjx)
            if name=='brax.envs.wrappers.training':return fake_train
            if name=='m463_push_ppo_train':return SimpleNamespace(ssrpc_bootstrap_identity=lambda r:exp_sha)
            return real_import(name,globals,locals,fromlist,level)
        boot_out={}
        fake_brec=dict(historical_bootstrap_sha256=exp_sha,expected_historical_bootstrap_sha256=exp_sha,
            verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
            active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
            parent_env_mutated=False,native_imported_in_verifier=False)
        env_ext=dict(os.environ,JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='true',
                     XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default')
        for k in b.HUMANUP_M1_S1_HF5_EXTEND_CONFLICT_ENVS:env_ext.pop(k,None)
        env_ext.pop('XLA_FLAGS',None)
        with mock.patch.dict(os.environ,env_ext,clear=True), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_brec) as m_bv, \
             mock.patch.object(b,'load_model_imports',side_effect=_fake_load_model_imports), \
             mock.patch.object(b,'humanup_r2_wrapper_pin',return_value=dict(sha='w')), \
             mock.patch.object(builtins,'__import__',side_effect=_stub_import), \
             mock.patch('sys.stdout',io.StringIO()):
            # Strip any preloaded jax/jaxlib keys in sys.modules copy for preimport guard
            with mock.patch.dict(sys.modules,{},clear=False):
                sys.modules.pop('jax',None);sys.modules.pop('jaxlib',None)
                nat,jx,_,_,_,_=b.humanup_m1_native_import(old_stub,extend_allocator_adapter=True,bootstrap_receipt_out=boot_out)
                self.assertEqual(nat['bootstrap'],exp_sha)
                self.assertEqual(boot_out['historical_bootstrap_sha256'],exp_sha)
                self.assertEqual(seen_alloc_at_import[-1],('true','0.85','default'))
                self.assertEqual(m_bv.call_count,1)
        # Legacy route (extend_allocator_adapter=False) calls historical ssrpc_bootstrap_identity directly, NOT extend adapter!
        env_leg=dict(os.environ,JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false')
        with mock.patch.dict(os.environ,env_leg,clear=True), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',side_effect=AssertionError('LEGACY_MUST_NOT_USE_ADAPTER')), \
             mock.patch.object(b,'load_model_imports',side_effect=_fake_load_model_imports), \
             mock.patch.object(b,'humanup_r2_wrapper_pin',return_value=dict(sha='w')), \
             mock.patch.object(builtins,'__import__',side_effect=_stub_import), \
             mock.patch('sys.stdout',io.StringIO()):
            with mock.patch.dict(sys.modules,{},clear=False):
                sys.modules.pop('jax',None);sys.modules.pop('jaxlib',None)
                nat_l,_,_,_,_,_=b.humanup_m1_native_import(old_stub,extend_allocator_adapter=False)
                self.assertEqual(nat_l['bootstrap'],exp_sha)

        # (3) Real xAGnqRBg archive MUST be rejected as parent (NEVER resumable)
        xag_cands=[os.environ.get('IARL_HUMANUP_M1_HF5_XAGNQRBG_ARCHIVE',''),
                   str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_xAGnqRBg.tar.gz'),
                   str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_xAGnqRBg.tar.gz')]
        xag_p=next((Path(p) for p in xag_cands if p and Path(p).is_file()),None)
        if xag_p is not None:
            self.assertEqual(b.rt.sha(xag_p.read_bytes()),b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_SHA)
            with self.assertRaises(RuntimeError):
                b.humanup_m1_hf5_extend_resume_ref(
                    xag_p,b.HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_SHA,
                    b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                    b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])

        # (4) Rolling pointer full lifecycle U25 -> U28 (scheduled) -> U29 (rolling) -> U30 (post-publish exception!) -> U32 (scheduled)
        with tempfile.TemporaryDirectory() as tmp2:
            sp=Path(tmp2)
            def _win_write(path,data):
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
                try:os.write(fd,data)
                finally:os.close(fd)
            def _assert_ptr_valid(exp_u,exp_kind):
                ptr=json.loads((sp/'rolling_latest_receipt.json').read_text(encoding='utf-8'))
                self.assertEqual((ptr['unroll'],ptr['checkpoint_kind']),(exp_u,exp_kind))
                self.assertTrue((sp/ptr['file']).is_file(),f"dangling file {ptr['file']}")
                self.assertTrue((sp/ptr['collector_file']).is_file(),f"dangling collector {ptr['collector_file']}")
                self.assertTrue((sp/ptr['receipt_file']).is_file(),f"dangling receipt {ptr['receipt_file']}")
                return ptr
            def _mk_roll(u):
                lrn={'unroll':np.int32(u)};col={'unroll':np.int32(u)}
                return (lambda nm:b.save_npz(sp,nm,lrn)),(lambda nm:b.save_npz(sp,nm,col)),dict(param_sha256=f'{u:064x}')
            with mock.patch.object(b.rt,'write',side_effect=_win_write):
                # U25..U27 rolling
                prev=None
                for u in (25,26,27):
                    sl,sc,md=_mk_roll(u)
                    prev,_=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=u,ctrl=u*32,trans=u*32*8192,
                        save_learner_fn=sl,save_collector_fn=sc,meta_dict=md,prev_rolling=prev)
                    _assert_ptr_valid(u,'rolling')
                # U28 scheduled CP: pointer advances atomically to U28 BEFORE U27 rolling is removed
                (sp/'cp_u28_0896_7340032.npz').write_bytes(b'U28L')
                (sp/'cp_u28_0896_7340032_collector.npz').write_bytes(b'U28C')
                (sp/'cp_u28_receipt.json').write_bytes(b'{"checkpoint":"U28"}')
                s28=dict(checkpoint='U28',file='cp_u28_0896_7340032.npz',
                    collector_file='cp_u28_0896_7340032_collector.npz',param_sha256='28'*32,unroll=28)
                prev,_=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=28,ctrl=896,trans=7340032,
                    save_learner_fn=None,save_collector_fn=None,meta_dict={},prev_rolling=prev,
                    is_scheduled_cp=True,sched_rec=s28)
                self.assertIsNone(prev)
                _assert_ptr_valid(28,'scheduled')
                self.assertFalse(any(p.name.startswith('cp_rolling_u27_') for p in sp.iterdir()))
                # U29 rolling: pointer moves to ROLLING_U29 while scheduled U28 stays untouched
                sl29,sc29,md29=_mk_roll(29)
                prev,_=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=29,ctrl=928,trans=7602176,
                    save_learner_fn=sl29,save_collector_fn=sc29,meta_dict=md29,prev_rolling=prev)
                _assert_ptr_valid(29,'rolling')
                self.assertTrue((sp/'cp_u28_0896_7340032.npz').is_file())
                # U30 rolling with injected exception AFTER pointer publish (during readback!) ->
                # pointer MUST remain valid pointing to U30 and U30 files MUST NOT be deleted!
                sl30,sc30,md30=_mk_roll(30)
                orig_sha=b.rt.sha
                sha_calls=[0]
                def _fail_after_ptr(data):
                    sha_calls[0]+=1
                    # Call 1=rcp, 2=rcp readback, 3=ptr_raw (after os.replace), 4=ptr readback -> fail on 4!
                    if sha_calls[0]==4:raise OSError('simulated_readback_io_err_after_replace')
                    return orig_sha(data)
                with mock.patch.object(b.rt,'sha',side_effect=_fail_after_ptr):
                    with self.assertRaises(OSError):
                        b.humanup_m1_hf5_publish_rolling_pair(sp,u1=30,ctrl=960,trans=7864320,
                            save_learner_fn=sl30,save_collector_fn=sc30,meta_dict=md30,prev_rolling=prev)
                # Pointer was already atomically published to U30 -> all 3 U30 files MUST still exist!
                ptr30=_assert_ptr_valid(30,'rolling')
                # U32 scheduled CP (collector_state_resume.npz): pointer advances atomically to U32!
                (sp/'cp_u32_1024_8388608.npz').write_bytes(b'U32L')
                (sp/'collector_state_resume.npz').write_bytes(b'U32C')
                (sp/'cp_u32_receipt.json').write_bytes(b'{"checkpoint":"U32"}')
                s32=dict(checkpoint='U32',file='cp_u32_1024_8388608.npz',
                    collector_file='collector_state_resume.npz',param_sha256='32'*32,unroll=32)
                r30_rec=dict(file=ptr30['file'],collector_file=ptr30['collector_file'],receipt_file=ptr30['receipt_file'])
                prev,_=b.humanup_m1_hf5_publish_rolling_pair(sp,u1=32,ctrl=1024,trans=8388608,
                    save_learner_fn=None,save_collector_fn=None,meta_dict={},prev_rolling=r30_rec,
                    is_scheduled_cp=True,sched_rec=s32)
                self.assertIsNone(prev)
                _assert_ptr_valid(32,'scheduled')
                self.assertFalse(any(p.name.startswith('cp_rolling_u30_') for p in sp.iterdir()))

    def test_hf5_u25_floor_depth_8mm_exact_tau_and_rolling_resume_dlhs336a(self):
        import io,json,tarfile
        from unittest import mock
        # (1) Archived DlHs336A witness row149 exact dyadic arithmetic (when review archive present locally)
        rev_cands=[os.environ.get('IARL_HUMANUP_M1_HF5_DLHS336A_REVIEW_ARCHIVE',''),
                   str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_DlHs336A.review.tar.gz'),
                   str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_DlHs336A.review.tar.gz')]
        rev_p=next((Path(p) for p in rev_cands if p and Path(p).is_file()),None)
        if rev_p is not None:
            with tarfile.open(rev_p,'r:gz') as tf:
                tfr_raw=next(tf.extractfile(m).read() for m in tf.getmembers() if m.name.endswith('technical_fault_report.json'))
                wit_raw=next(tf.extractfile(m).read() for m in tf.getmembers() if m.name.endswith('fault_witness.npz'))
            tfr=json.loads(tfr_raw)
            cw=tfr['detailed_witnesses'][0]['contact_witness']
            z=np.load(io.BytesIO(wit_raw),allow_pickle=False)
            ex_row149=b.rt.hf5_exact_row_residual_fp32(
                z['w00__c_row_J'],z['w00__c_qacc'],np.float32(cw['row_aref']))
            self.assertAlmostEqual(float(ex_row149),-1.3190832454768042e-5,places=12)
            self.assertGreaterEqual(float(ex_row149),-float(np.float32(cw['row_tau'])))
            self.assertEqual((cw['geom0'],cw['geom1'],cw['row_idx']),(0,87,149))
            # Review archive MUST be rejected fail-closed as a resume parent!
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_FILE'):
                b.humanup_m1_hf5_extend_resume_ref(
                    rev_p,b.rt.sha(rev_p.read_bytes()),
                    b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                    b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            # Even if renamed without .review., missing NPZ fails M1_HF5_EXTEND_FULL_MANIFEST!
            with tempfile.TemporaryDirectory() as tmp:
                cp_r=Path(tmp)/'fake_full_DlHs336A.tar.gz';cp_r.write_bytes(rev_p.read_bytes())
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_FULL_MANIFEST'):
                    b.humanup_m1_hf5_extend_resume_ref(
                        cp_r,b.rt.sha(cp_r.read_bytes()),
                        b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                        b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])

        # (2) Device provisional floor depth envelope (8mm) + analytic gap check + exact-negative tau enforcement
        nv=29
        def _mk_proof_and_ops(r32_val,J0,q0,a0):
            efc_J=np.zeros((4,nv),np.float32);efc_J[0,0]=J0[0];efc_J[0,1]=J0[1]
            qacc=np.zeros(nv,np.float32);qacc[0]=q0[0];qacc[1]=q0[1]
            efc_a=np.array([a0,-1.,-1.,-1.],np.float32)
            efc_f=np.zeros(4,np.float32);efc_t=np.full(4,6,np.int32)
            row_ops=b.rt._humanup_m1_contact_row_operands(
                np,np.array([3],np.int32),np.array([0],np.int32),efc_f,efc_t,efc_J,efc_a,qacc,cone=0)
            proof=dict(invalid=np.array([True]),active=np.array([True]),row_ok=np.array([True]),
                overlap=np.array([False]),loaded=np.array([False]),
                total_normal=np.array([0.],np.float32),
                res_min=np.array([r32_val],np.float32),row_mean_vn=np.array([-0.036],np.float32))
            return proof,row_ops,efc_J,qacc,efc_a,efc_f,efc_t

        # Exact negative inside tau (-1.3e-5 vs tau=1e-4) at dist=-1.888mm & analytic=-1.888mm -> ELIGIBLE!
        pr1,ro1,J1,q1,a1,f1,t1=_mk_proof_and_ops(-1.3e-5,(1.,0.),(0.,0.),1.3e-5)
        for d_m,ag_m,exp_ok in ((-0.001888,-0.001888,True),(-0.0079,-0.0079,True),
                                (-0.001888,-0.0081,False),(-0.0081,-0.001888,False)):
            res=b.rt.humanup_m1_hf5_provisional_residual_candidates(
                np,pr1,np.array([True]),np.array([False]),np.array([False]),
                np.array([d_m],np.float32),np.array([0.],np.float32),np.array([-0.036],np.float32),
                np.bool_(True),np.bool_(False),floor_max_depth_m=0.008,
                floor_analytic_gap=np.array([ag_m],np.float32),row_ops=ro1,nv=nv)
            self.assertEqual(bool(res['eligible'][0]),exp_ok,f'dist={d_m} agap={ag_m}')

        # (3) Host exact-negative tau validation: r32 within tau (-4.99e-4 >= -5e-4) BUT exact dyadic < -5e-4 -> REJECTED!
        # Construct large cancellation where float32 J@q - a is -4.99e-4 but exact dyadic is < -5e-4!
        # J=[1,1], q=[20000.0, -20000.0 + float32(-0.00055)], a=0.0:
        # In FP32, 20000.0 + (-20000.00055 -> rounds to -20000.0) gives cancellation! Let's choose exact operands cleanly:
        J_ex=np.zeros((4,nv),np.float32);J_ex[0,0]=np.float32(1.0);J_ex[0,1]=np.float32(1.0)
        q_ex=np.zeros(nv,np.float32);q_ex[0]=np.float32(65536.0);q_ex[1]=np.float32(-65536.0)
        # Stored r32 = -4.9e-4 (within tau=5e-4), exact = J@q - a = -5.5e-4 (< -5e-4)!
        # Note s = 131072 -> tau = min(5e-4, max(1e-4, 4e-6*131072)) = 5e-4; stored_err tol = s/250000 = 0.524 > 6e-5!
        a_ex=np.array([5.5e-4,-1.,-1.,-1.],np.float32)
        r_ex=np.array([-4.9e-4,1.,1.,1.],np.float32)
        tau_ex=np.array([5e-4,1e-4,1e-4,1e-4],np.float32)
        f_z=np.zeros(4,np.float32);t_6=np.full(4,6,np.int32);idx_4=np.arange(4,dtype=np.int32)
        ok_ov,rsn_ov,ex_ov=b.rt.hf5_verify_exact_unloaded_rows(
            J_ex,q_ex,a_ex,f_z,t_6,idx_4,r_ex,tau_ex,dim=3,address=0,cone=0)
        self.assertFalse(ok_ov);self.assertEqual(rsn_ov,'exact_negative_exceeds_tau')
        self.assertLess(float(ex_ov[0]),-5e-4)

        # Host ledger revalidation:
        kp=dict(floor_pairs=((0,87),),mapped_self_pairs=((24,44),),other_self_pairs=())
        def _mk_pb(cat_i,g0,g1,dist_v,J_m,q_v,a_v,r_v,t_v,marg_v=0.0):
            return dict(total_count=1,captured=1,local_overflow=False,step_overflow=False,global_overflow=False,
                valid=np.array([True]),global_ctrl=np.array([831],np.int32),local_ctrl=np.array([31],np.int32),
                lane_id=np.array([7277],np.int32),m1_index=np.array([0],np.int32),substep=np.array([15],np.int32),
                c_idx=np.array([25],np.int32),cat=np.array([cat_i],np.int32),geom0=np.array([g0],np.int32),
                geom1=np.array([g1],np.int32),efc_addr=np.array([0],np.int32),efc_dim=np.array([3],np.int32),
                dist=np.array([dist_v],np.float32),margin=np.array([marg_v],np.float32),
                rel_vn=np.array([-0.036],np.float32),row_mean_vn=np.array([-0.036],np.float32),
                normal=np.array([0.],np.float32),row_mask=np.ones((1,4),bool),
                row_J=J_m[None],qacc=q_v[None],row_aref=a_v[None],row_force=f_z[None],
                row_type=t_6[None],row_idx=idx_4[None],row_r=r_v[None],row_tau=t_v[None])
        # (3a) Floor exact-negative exceeding tau -> REJECTED!
        rv_bad=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(
            _mk_pb(1,0,87,-0.001888,J_ex,q_ex,a_ex,r_ex,tau_ex),known_pairs=kp)
        self.assertFalse(rv_bad['ok']);self.assertEqual(rv_bad['unresolved_count'],1)
        self.assertIn('exact_negative_exceeds_tau',rv_bad['reasons'][0])
        # (3b) Floor exact-negative within tau at 1.888mm -> FLOOR_PRIOR_ENGINEERING with depth band & direction stats!
        a_ok=np.array([1.3e-5,-1.,-1.,-1.],np.float32);r_ok=np.array([-1.3e-5,1.,1.,1.],np.float32)
        t_ok=np.array([1e-4,1e-4,1e-4,1e-4],np.float32);J_ok=np.zeros((4,nv),np.float32);q_ok=np.zeros(nv,np.float32)
        rv_ok=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(
            _mk_pb(1,0,87,-0.001888,J_ok,q_ok,a_ok,r_ok,t_ok),known_pairs=kp)
        self.assertTrue(rv_ok['ok']);self.assertEqual(rv_ok['floor_prior_engineering_count'],1)
        self.assertEqual(rv_ok['floor_engineering_depth_band_counts'],dict(le_1mm=0,gt_1mm_le_3mm=1,gt_3mm_le_8mm=0))
        self.assertEqual(rv_ok['floor_engineering_by_direction'],dict(separating=0,approaching=1))
        self.assertAlmostEqual(rv_ok['floor_max_observed_depth_m'],0.001888,places=6)
        # (3c) Floor > 8mm -> REJECTED!
        rv_deep=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(
            _mk_pb(1,0,87,-0.0081,J_ok,q_ok,a_ok,r_ok,t_ok),known_pairs=kp)
        self.assertFalse(rv_deep['ok']);self.assertIn('floor_margin_or_depth_out_of_scope',rv_deep['reasons'][0])
        # (3d) Self-contact with exact_negative -> REJECTED (never relaxed!)
        rv_ms=b.rt.humanup_m1_hf5_revalidate_provisional_ledger(
            _mk_pb(2,24,44,-0.001888,J_ok,q_ok,a_ok,r_ok,t_ok,marg_v=0.001),known_pairs=kp)
        self.assertFalse(rv_ms['ok']);self.assertEqual(rv_ms['unresolved_count'],1)

        # (4) Full DlHs336A U25 rolling-prefix authentication & U26 exclusion (using real review metadata + synthetic NPZ)
        if rev_p is not None:
            with tempfile.TemporaryDirectory() as tmp:
                members={};dirs_l=[]
                with tarfile.open(rev_p,'r:gz') as tf:
                    for m in tf:
                        if m.isdir():dirs_l.append(m.name)
                        else:members[m.name]=tf.extractfile(m).read()
                slot_nm=[k.split('/')[0] for k in members if k.endswith('/plan.json')][0]
                logs_nm=next(d for d in dirs_l if d!=slot_nm)
                # Build minimal valid U25 learner & collector NPZ matching exact U25 counters
                jax=HumanUPM1Stage1HF5Test._fake_jax()
                p0=b.rt.humanup_m1_rma_init(jax,np,np.array([0,1],np.uint32))
                ppo_o=b.rt.humanup_m1_adam_init(jax,np,p0,b.rt.HUMANUP_M1_PPO_GROUPS,b.rt.HUMANUP_M1_PPO_LR);ppo_o['step']=np.int32(500)
                hist_o=b.rt.humanup_m1_adam_init(jax,np,p0,b.rt.HUMANUP_M1_HIST_GROUPS,b.rt.HUMANUP_M1_PPO_LR);hist_o['step']=np.int32(40)
                lrn_d={}
                b.humanup_m1_flatten_pytree('params',p0,lrn_d)
                b.humanup_m1_flatten_pytree('ppo_opt',ppo_o,lrn_d)
                b.humanup_m1_flatten_pytree('hist_opt',hist_o,lrn_d)
                nc25=np.float32(b.humanup_m1_hf5_norm_count(8192,800))
                lrn_d.update(norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),
                    norm_count=nc25,reg_scale=np.float32(1.),term_heights=np.zeros(8192,np.float32),
                    control_counter=np.int32(800),rma_counter=np.int32(27),
                    rng_key=np.array([1,2],np.uint32),opt_key=np.array([3,4],np.uint32),
                    unroll=np.int32(25),ppo_updates=np.int32(500),hist_updates=np.int32(40),norm_updates=np.int32(801))
                psha_syn=b.rt.sha(b''.join(lrn_d[k].tobytes() for k in sorted(lrn_d) if k.startswith('params__')))
                col_d=dict(control_counter=np.int32(800),reg_scale=np.float32(1.),norm_count=nc25,
                    norm_mean=np.zeros(868,np.float32),norm_var=np.ones(868,np.float32),
                    term_heights=np.zeros(8192,np.float32),rng_key=np.array([1,2],np.uint32),opt_key=np.array([3,4],np.uint32),
                    qpos=np.zeros((8192,30),np.float32),qvel=np.zeros((8192,29),np.float32),ctrl=np.zeros((8192,23),np.float32),
                    m1_history=np.zeros((8192,10,74),np.float32),m1_tick=np.zeros((8192,),np.int32),
                    episode_ticks=np.zeros((8192,),np.int32),episode_steps=np.zeros((8192,),np.float32),
                    m1_index=np.where(np.arange(8192)<1638,4,0).astype(np.int32),
                    obs_oldest_old_history=np.zeros((8192,74),np.float32))
                for ck in (b.HUMANUP_M1_S1_HF5_U4_COL_EXPECTED_KEYS|{'obs_oldest_old_history'}):
                    if ck not in col_d:col_d[ck]=np.zeros((1,),np.float32)
                def _npz_bytes(d,comp=False):
                    bio=io.BytesIO()
                    (np.savez_compressed if comp else np.savez)(bio,**d)
                    return bio.getvalue()
                lrn_raw=_npz_bytes(lrn_d,False);col_raw=_npz_bytes(col_d,True);rej_raw=b'REJECTED_U26_COLLECTOR'
                lrn_sha=b.rt.sha(lrn_raw);col_sha=b.rt.sha(col_raw);rej_sha=b.rt.sha(rej_raw)
                # Update synthetic receipts & manifest consistently
                c_obj=json.loads(members[slot_nm+'/complete.json'])
                tm_obj=json.loads(members[slot_nm+'/training_metrics.json'])
                rcp_obj=json.loads(members[slot_nm+'/cp_rolling_u25_receipt.json'])
                ptr_obj=json.loads(members[slot_nm+'/rolling_latest_receipt.json'])
                rcp_obj['param_sha256']=psha_syn
                rcp_obj['receipt']=dict(bytes=len(lrn_raw),sha256=lrn_sha)
                rcp_obj['collector_receipt']=dict(bytes=len(col_raw),sha256=col_sha,
                    obs_oldest_old_history_saved=True,resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART')
                rcp_raw=b.rt.canonical(rcp_obj);rcp_sha=b.rt.sha(rcp_raw)
                ptr_obj['param_sha256']=psha_syn;ptr_obj['receipt_sha256']=rcp_sha
                ptr_raw=b.rt.canonical(ptr_obj);ptr_sha=b.rt.sha(ptr_raw)
                c_obj['final_param_sha256']=psha_syn;c_obj['last_durable_pair']=rcp_obj
                tm_obj['final_param_sha256']=psha_syn;tm_obj['last_durable_pair']=rcp_obj
                c_raw=b.rt.canonical(c_obj);tm_raw=b.rt.canonical(tm_obj)
                members[slot_nm+'/complete.json']=c_raw;members[slot_nm+'/training_metrics.json']=tm_raw
                members[slot_nm+'/cp_rolling_u25_receipt.json']=rcp_raw;members[slot_nm+'/rolling_latest_receipt.json']=ptr_raw
                members[slot_nm+'/'+b.HUMANUP_M1_S1_HF5_EXTEND_U25_LRN_FILE]=lrn_raw
                members[slot_nm+'/'+b.HUMANUP_M1_S1_HF5_EXTEND_U25_COL_FILE]=col_raw
                members[slot_nm+'/collector_state_resume.npz']=rej_raw
                # Remove hold_committed_pair_receipt.json if not in manifest or rebuild manifest from all members
                m_entries=[dict(path=k,bytes=len(v),sha256=b.rt.sha(v),included_in_review_archive=True,exclusion_reason=None)
                           for k,v in sorted(members.items()) if k!=logs_nm+'/review_manifest.json']
                man_raw=b.rt.canonical(dict(schema='IARL_HUMANUP_M1_STAGE1_HF5_REVIEW_MANIFEST_1',members=m_entries))
                members[logs_nm+'/review_manifest.json']=man_raw
                syn_p=Path(tmp)/'iarl_humanup_m1_s1_hf5_ppo_resume_DlHs336A.tar.gz'
                with tarfile.open(syn_p,'w:gz') as tf:
                    for dn in dirs_l:
                        ti=tarfile.TarInfo(dn);ti.type=tarfile.DIRTYPE;tf.addfile(ti)
                    for nm_k,dat in members.items():
                        ti=tarfile.TarInfo(nm_k);ti.size=len(dat);tf.addfile(ti,io.BytesIO(dat))
                syn_sha=b.rt.sha(syn_p.read_bytes())
                syn_cfg=dict(b.HUMANUP_M1_S1_HF5_REVIEWED_ROLLING_HOLDS[b.HUMANUP_M1_S1_HF5_EXTEND_U25_PLAN],
                    complete_sha=b.rt.sha(c_raw),metrics_sha=b.rt.sha(tm_raw),manifest_sha=b.rt.sha(man_raw),
                    rolling_receipt_sha=rcp_sha,rolling_ptr_sha=ptr_sha,learner_sha=lrn_sha,
                    collector_sha=col_sha,param_sha=psha_syn,rejected_collector_sha=rej_sha)
                with mock.patch.dict(b.HUMANUP_M1_S1_HF5_REVIEWED_ROLLING_HOLDS,{b.HUMANUP_M1_S1_HF5_EXTEND_U25_PLAN:syn_cfg}):
                    ev,lrn_out,col_out,hist_out=b.humanup_m1_hf5_extend_resume_ref(
                        syn_p,syn_sha,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                        b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                        b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'],load_arrays=True)
                self.assertEqual(ev['resume_kind'],'REVIEWED_HOLD_ROLLING_PREFIX')
                self.assertEqual(ev['param_sha256'],psha_syn)
                self.assertEqual(ev['collector']['sha256'],col_sha)
                self.assertNotEqual(ev['collector']['sha256'],rej_sha)
                st25=ev['state']
                self.assertEqual((st25['unroll'],st25['control_counter'],st25['committed_ppo_rows'],
                                  st25['ppo_updates'],st25['history_updates'],st25['rma_counter'],
                                  st25['normalizer_updates'],st25['normalizer_count'],st25['standing_lanes']),
                                 (25,800,6553600,500,40,27,801,6561793.0,1638))
                pa25=ev['parent_accounting']
                self.assertEqual((pa25['parent_completed_unrolls'],pa25['parent_collected_unrolls'],
                                  pa25['parent_physical_dispatched_controls'],pa25['parent_physical_actual_substeps']),
                                 (25,26,6815744,136249327))
                rp26=ev['rejected_unroll_provenance']
                self.assertEqual((rp26['unroll'],rp26['rejected_rows'],rp26['rejected_physics_substeps'],rp26['optimizer_updates']),
                                 (26,262144,5241660,0))
                self.assertEqual([r['unroll'] for r in hist_out],[1,25])
                # Unpinned arbitrary rolling HOLD (empty registry) MUST be rejected fail-closed!
                with mock.patch.dict(b.HUMANUP_M1_S1_HF5_REVIEWED_ROLLING_HOLDS,{},clear=True):
                    with self.assertRaises(RuntimeError):
                        b.humanup_m1_hf5_extend_resume_ref(
                            syn_p,syn_sha,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                            b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                            b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])


    def test_hf5_u49_u128_low_head_treatment_and_schedule(self):
        for start in (0,8,16,32,46,160,161):
            self.assertEqual(b.humanup_m1_hf5_low_head_treatment(start,is_extend=True),{})
        self.assertEqual(b.humanup_m1_hf5_low_head_treatment(48,is_extend=False),{})
        expected=b.humanup_m1_hf5_low_head_treatment(47,is_extend=True)
        self.assertEqual(expected['scope'],'U48_through_U128')
        self.assertEqual((expected['start_unroll'],expected['end_unroll']),(48,128))
        self.assertEqual(expected['terms'],list(b.rt.HUMANUP_M1_HF5_LOW_HEAD_PENALTY_TERMS))
        self.assertEqual((expected['factor_low'],expected['head_low_m'],expected['head_full_m']),(.5,.25,.60))
        for start in (48,64,80,96,112):
            self.assertEqual(b.humanup_m1_hf5_low_head_treatment(start,is_extend=True),expected)
            self.assertEqual(b.humanup_m1_hf5_extension_schedule(start),(start+16,(start+8,start+16)))
        self.assertEqual(b.humanup_m1_hf5_history_calls(48,128),4)

    def test_hf5_u48_full_archive_resume_pair(self):
        from unittest import mock
        name='iarl_humanup_m1_s1_hf5_ppo_resume_SHHInCKQ.tar.gz'
        paths=[os.environ.get('IARL_HUMANUP_M1_HF5_U48_ARCHIVE',''),
               str(b.rt.ROOT/'upload'/name),str(b.rt.STORAGE/name),str(Path.home()/'Downloads'/name)]
        archive=next((Path(p) for p in paths if p and Path(p).is_file()),None)
        if archive is None:
            self.skipTest('Exact full U48 archive unavailable')
        args=(archive,b.HUMANUP_M1_S1_HF5_LOW_HEAD_U48_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertTrue(ev['reviewed_low_head_u48_transition'])
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_LOW_HEAD_U48_PARAM)
        self.assertEqual((ev['state']['unroll'],ev['state']['committed_ppo_rows'],
                          ev['state']['ppo_updates'],ev['state']['history_updates'],
                          ev['state']['rma_counter'],ev['state']['normalizer_count']),
                         (48,12582912,960,60,51,12591105.0))
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual([x['unroll'] for x in hist],[1,48])
        self.assertEqual(ev['parent_accounting']['parent_physical_dispatched_controls'],12845056)
        with mock.patch.object(b,'HUMANUP_M1_S1_HF5_LOW_HEAD_U48_SHA','0'*64):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_LOW_HEAD_U48_PARENT_PINS'):
                b.humanup_m1_hf5_extend_resume_ref(*args)

    def test_hf5_u48_low_head_reward_scope_and_sum(self):
        w={k:np.float32(-2.) for k in b.rt.HUMANUP_M1_HF5_LOW_HEAD_PENALTY_TERMS}
        w.update(termination=np.float32(-10),dof_pos_limits=np.float32(-.1),base_height_exp=np.float32(.1))
        for h,scale in ((.10,.5),(.25,.5),(.425,.75),(.60,1.),(1.3,1.)):
            total,out=b.rt.humanup_m1_hf5_low_head_reward(np,w,np.float32(h))
            self.assertAlmostEqual(float(total),sum(float(v) for v in out.values()),places=5)
            for k,v in w.items():
                self.assertAlmostEqual(float(out[k]),float(v)*(scale if k in b.rt.HUMANUP_M1_HF5_LOW_HEAD_PENALTY_TERMS else 1.),places=5)

    def test_hf5_u128_u160_schedule_and_reward_replay(self):
        from unittest import mock
        self.assertEqual(b.humanup_m1_hf5_extension_schedule(128),(144,(136,144)))
        self.assertEqual(b.humanup_m1_hf5_extension_schedule(144),(160,(152,160)))
        with self.assertRaises(RuntimeError):
            b.humanup_m1_hf5_extension_schedule(160)
        self.assertEqual(b.humanup_m1_hf5_history_calls(128,160),1)
        self.assertEqual(b.humanup_m1_hf5_low_head_treatment(128,is_extend=True)['end_unroll'],160)
        self.assertFalse(b.humanup_m1_hf5_whole_body_treatment(112,is_extend=True))
        self.assertFalse(b.humanup_m1_hf5_whole_body_treatment(160,is_extend=True))
        self.assertEqual(b.humanup_m1_hf5_whole_body_treatment(128,is_extend=True),
                         b.humanup_m1_hf5_whole_body_treatment(144,is_extend=True))
        name='iarl_humanup_m1_s1_hf5_ppo_resume_OG9p9ihH.tar.gz'
        paths=[os.environ.get('IARL_HUMANUP_M1_HF5_U128_ARCHIVE',''),
               str(b.rt.ROOT/'upload'/name),str(b.rt.STORAGE/name),str(Path.home()/'Downloads'/name)]
        archive=next((Path(p) for p in paths if p and Path(p).is_file()),None)
        if archive is None:
            self.skipTest('Exact full U128 archive unavailable')
        args=(archive,b.HUMANUP_M1_S1_HF5_WHOLE_BODY_U128_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertTrue(ev['reviewed_whole_body_u128_transition'])
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_WHOLE_BODY_U128_PARAM)
        self.assertEqual((ev['state']['unroll'],ev['state']['committed_ppo_rows'],ev['state']['ppo_updates'],
                          ev['state']['history_updates'],ev['state']['rma_counter'],ev['state']['normalizer_count']),
                         (128,33554432,2560,140,135,33562624.0))
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual([x['unroll'] for x in hist],[1,127,128])
        with mock.patch.object(b,'HUMANUP_M1_S1_HF5_WHOLE_BODY_U128_MANIFEST','0'*64):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_WHOLE_BODY_U128_PARENT_PINS'):
                b.humanup_m1_hf5_extend_resume_ref(*args)

    def test_hf5_u129_whole_body_reward_conservation(self):
        f=np.float32
        def run(root,head,up,total,fatal=False):
            w=dict(head_height_exp=f(.1)*np.expm1(f(head)),body_up_exp=f(.005)*np.exp(f(up)))
            w['other']=f(total)-sum(w.values())
            new,out=b.rt.humanup_m1_hf5_whole_body_reward(np,f(total),w,f(root),f(head),f(up),fatal)
            self.assertEqual({k:out[k] for k in w},w)
            self.assertAlmostEqual(float(new),sum(float(v) for v in out.values()),places=6)
            return float(new),out
        r,o=run(.28,.02,-.89,.12)
        self.assertLess(r,.01)
        self.assertEqual(float(o['hf5_coordinated_head_delta']),0.)
        self.assertAlmostEqual(run(.28,.02,-.89,-.05)[0],-.05,places=6)
        self.assertGreater(run(.15,.25,.0,-.005)[0],-.005)
        self.assertEqual(run(.7,1.2,1.,.4)[0],float(f(.4)))
        self.assertEqual(run(.07,.13,.5,.1)[0],float(f(.1)))
        self.assertEqual(run(.28,.02,-.89,-10.,True)[0],-10.)
        self.assertEqual(run(.15,.25,.0,-10.,True)[0],-10.)
        # Same collector/evaluator guard; valid, source fatal, gross, Cat A, and timeout.
        te=np.array([0,0,0,1,0],bool);gr=np.array([0,0,1,0,0],bool)
        sf=np.array([0,1,0,0,0],bool);to=np.array([0,0,0,0,1],bool)
        w={'base':np.array([.20,-10,0,0,.20],f),
           'hf5_inverted_surplus_delta':np.array([-.10,0,0,0,0],f),
           'hf5_coordinated_head_delta':np.array([.02,0,0,0,.03],f)}
        kw=dict(substeps=np.array([20,20,12,2,20]),tech_b=te,gross_b=gr,phys_b=te|gr,src_b=sf,
            fatal_b=te|gr|sf,done_b=te|gr|sf,timeout_b=to,ord_b=~(te|gr),emg_b=gr,
            gross_self_b=np.zeros(5,bool),reward=np.array([.12,-10,-10,0,.23],f),
            raw_rew_dict={'base':np.zeros(5,f)},wgt_rew_dict=w)
        ok,_=b.rt.humanup_m1_hf5_row_conservation_check(np,**kw)
        np.testing.assert_array_equal(ok,[True,True,True,False,True])
        w['hf5_coordinated_head_delta'][1]=.01;kw['reward'][1]=-9.99
        ok,viol=b.rt.humanup_m1_hf5_row_conservation_check(np,**kw)
        self.assertFalse(ok[1]);self.assertTrue(viol['reward_value_conservation_bad'][1])

    def test_hf5_eval_reward_trace_preserves_prng_carry(self):
        # Exercise the real evaluator loop (not a duplicate implementation). Prior for k
        # overwrote the scan PRNG key with reward-name str even on legacy path.
        import ast,inspect
        tree=ast.parse(inspect.getsource(b.rt.humanup_m1_evaluate_policy))
        loop=[n for n in ast.walk(tree) if isinstance(n,ast.For)
              and isinstance(n.iter,ast.Name) and n.iter.id=='HUMANUP_M1_HF5_WHOLE_BODY_TERMS']
        self.assertEqual(len(loop),1)
        snippet=compile(ast.Module(body=loop,type_ignores=[]),'<eval_reward_trace_loop>','exec')
        names=b.rt.HUMANUP_M1_HF5_WHOLE_BODY_TERMS
        key=np.array([123,456],np.uint32)
        for terms in ({},dict(zip(names,(np.array([-.2,-.1],np.float32),np.array([.1,.2],np.float32))))):
            env=dict(k=key.copy(),jp=np,ns=SimpleNamespace(info={'m1_weighted_reward':terms}),
                     out={},was_done=np.array([False,True]),HUMANUP_M1_HF5_WHOLE_BODY_TERMS=names)
            exec(snippet,env)
            np.testing.assert_array_equal(env['k'],key)
            self.assertEqual(env['k'].dtype,key.dtype)
            self.assertEqual(set(env['out']),set(terms))
            for n,v in terms.items():np.testing.assert_array_equal(env['out'][n],[v[0],0.])

    def test_hf5_exact_u144_eval_hold_resume(self):
        from unittest import mock
        name='iarl_humanup_m1_s1_hf5_ppo_resume_kgD0X7pR.tar.gz'
        candidates=[os.environ.get('IARL_HUMANUP_M1_HF5_U144_ARCHIVE',''),
                    str(b.rt.ROOT/'upload'/name),str(b.rt.STORAGE/name),str(Path.home()/'Downloads'/name)]
        archive=next((Path(x) for x in candidates if x and Path(x).is_file()),None)
        if archive is None:self.skipTest('Exact U144 full archive unavailable')
        args=(archive,b.HUMANUP_M1_S1_HF5_U144_EVAL_HOLD_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertTrue(ev['reviewed_u144_eval_hold'])
        self.assertTrue(ev['requires_frozen_eval_repair'])
        self.assertEqual(ev['rejected_training_rows'],0)
        self.assertIsNone(ev['eval_report_sha256'])
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_U144_EVAL_HOLD_PARAM)
        self.assertEqual((ev['state']['unroll'],ev['state']['committed_ppo_rows'],ev['state']['ppo_updates'],
                          ev['state']['history_updates'],ev['state']['rma_counter'],ev['state']['normalizer_count']),
                         (144,37748736,2880,160,152,37756928.0))
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual([x['unroll'] for x in hist],[1,143,144])
        self.assertEqual(b.humanup_m1_hf5_extension_schedule(144),(160,(152,160)))
        self.assertEqual(b.humanup_m1_hf5_history_calls(144,160),0)
        with mock.patch.object(b,'HUMANUP_M1_S1_HF5_U144_EVAL_HOLD_MANIFEST','0'*64):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U144_EVAL_HOLD_EXACT_PINS'):
                b.humanup_m1_hf5_extend_resume_ref(*args)

    def test_hf5_u160_transfer_counterfactual(self):
        f=np.float32
        # Same load under inverted, lifted, and upright trunk configurations.
        r=np.array([.25,.25,.25,.25,.68,.25,.25],f)
        h=np.array([.03,.36,.36,.36,1.15,.36,.36],f)
        up=np.array([-.8,.45,.45,.45,.98,.45,.45],f)
        feet=np.array([[.4,.4],[.4,.4],[.8,0],[0,0],[.5,.5],[.4,.4],[.4,.4]],f)*f(327.0766)
        other=np.array([.2,.2,.2,1.,0.,.2,.2],f)*f(327.0766)
        ordinary=np.array([True,True,True,True,True,False,False])
        w=dict(head_height_exp=f(.1)*np.expm1(h),body_up_exp=f(.005)*np.exp(up),
               stand_on_feet=np.array([.05,.05,0.,0.,.05,.05,0.],f),
               other=np.array([.1,.1,.1,.1,.1,-10.,0.],f))
        total,w_old=b.rt.humanup_m1_hf5_whole_body_reward(np,sum(w.values()),w,r,h,up,~ordinary)
        new,terms,diag=b.rt.humanup_m1_hf5_support_transfer_reward(
            np,total,w_old,r,h,up,feet,other,f(327.0766),np.ones_like(r),ordinary)
        np.testing.assert_allclose(new[ordinary],sum(terms.values())[ordinary],atol=2e-6,rtol=0)
        self.assertLessEqual(float(new[0]-total[0]),2e-6)
        self.assertEqual(float(diag['support_credit'][0]),0.)
        self.assertGreater(float(diag['support_credit'][1]),0.)
        self.assertGreater(float(diag['support_credit'][2]),0.) # one foot allowed during transition
        self.assertEqual(float(diag['support_credit'][3]),0.)
        self.assertGreater(float(diag['orientation_credit'][3]),0.)
        self.assertGreater(float(diag['support_credit'][4]),.049)
        self.assertEqual(float(diag['orientation_credit'][4]),0.)
        np.testing.assert_array_equal(new[~ordinary],total[~ordinary])
        for k in w:np.testing.assert_array_equal(w[k],terms[k])
        for k in b.rt.HUMANUP_M1_HF5_TRANSFER_TERMS:
            np.testing.assert_array_equal(terms[k][~ordinary],0.)

    def test_hf5_u176_protected_transfer_and_row_parity(self):
        f=np.float32
        r=np.array([.25,.25,.25,.25,.25,.25],f)
        h=np.array([.03,.25,.25,.25,.25,.25],f)
        up=np.array([-.8,.1,.1,.1,.1,.1],f)
        bw=np.full(6,327.0766,f)
        feet=np.array([[.3,.3],[.3,.3],[.6,0.],[0.,0.],[.3,.3],[.3,.3]],f)*bw[:,None]
        other=np.array([.4,.4,.4,1.,.4,.4],f)*bw
        ord_mask=np.array([1,1,1,1,0,0],bool)
        source_fatal=np.array([0,0,0,0,1,0],bool)
        gross=np.array([0,0,0,0,0,1],bool)
        w={k:np.zeros(6,f) for k in b.tr.HUMANUP_M1_WEIGHTS}
        w['stand_on_feet'][:]=[.05,.05,0.,0.,.05,0.]
        w['head_height_exp'][:]=[.1,.1,.1,.1,.1,0.]
        w['body_up_exp'][:]=[.005,.005,.005,.005,.005,0.]
        w['termination'][4]=-10.
        old,old_w=b.rt.humanup_m1_hf5_whole_body_reward(np,sum(w.values()),w,r,h,up,~ord_mask)
        legacy,_,old_diag=b.rt.humanup_m1_hf5_support_transfer_reward(
            np,old,old_w,r,h,up,feet,other,bw,np.ones(6,f),ord_mask)
        new,terms,diag=b.rt.humanup_m1_hf5_support_transfer_reward(
            np,old,old_w,r,h,up,feet,other,bw,np.ones(6,f),ord_mask,protect_bilateral=True)
        self.assertAlmostEqual(float(diag['support_credit'][1]),.05,6)
        self.assertGreater(float(new[1]),float(legacy[1]))
        np.testing.assert_array_equal(new[[0,2,3,4,5]],legacy[[0,2,3,4,5]])
        self.assertEqual(float(diag['support_credit'][0]),0.)
        self.assertGreater(float(diag['support_credit'][2]),0.)
        for k in w:np.testing.assert_array_equal(w[k],terms[k])
        np.testing.assert_allclose(new[ord_mask],sum(terms.values())[ord_mask],atol=2e-6,rtol=0)
        # Actual emergency delivery bypasses ordinary terms. Check correct
        # real-row contract, then corrupt a delta and total consistently:
        # independent formula parity must fail even if the sum still matches.
        new[5]=-10.
        kw=dict(substeps=np.array([20,20,20,20,20,10]),tech_b=np.zeros(6,bool),
                gross_b=gross,phys_b=gross,src_b=source_fatal,fatal_b=source_fatal|gross,
                done_b=source_fatal|gross,timeout_b=np.zeros(6,bool),
                ord_b=~gross,emg_b=gross,gross_self_b=np.zeros(6,bool),reward=new,
                raw_rew_dict={k:np.zeros(6,f) for k in w},wgt_rew_dict=terms,
                transfer_witness=dict(root_height=r,head=np.stack([r,h],axis=-1),
                    up=up,foot_load=feet,other_load=other,bw=bw),
                transfer_regularization=np.ones(6,f))
        ok,_=b.rt.humanup_m1_hf5_row_conservation_check(np,**kw)
        self.assertTrue(ok.all())
        k=b.rt.HUMANUP_M1_HF5_TRANSFER_TERMS[0]
        kw['wgt_rew_dict']={**terms,k:terms[k].copy()};kw['wgt_rew_dict'][k][1]+=.01
        kw['reward']=new.copy();kw['reward'][1]+=.01
        ok,v=b.rt.humanup_m1_hf5_row_conservation_check(np,**kw)
        self.assertFalse(ok[1]);self.assertTrue(v['reward_value_conservation_bad'][1])
        self.assertEqual(b.humanup_m1_hf5_history_calls(160,176),1)

    def test_hf5_u160_transfer_review_temporal_accounting(self):
        f=np.float32;shape=(6,34)
        root=np.full(shape,.25,f);head=np.full(shape,.35,f);up=np.full(shape,.45,f)
        head[:2]=.03;up[:2]=-.8
        active=np.ones(shape,bool);fatal=np.zeros(shape,bool);fatal[-1,0]=True
        ordinary=active&~fatal
        w={k:np.zeros(shape,f) for k in b.tr.HUMANUP_M1_WEIGHTS}
        w['stand_on_feet'][:]=.05;w['head_height_exp']=f(.1)*np.expm1(head)
        w['body_up_exp']=f(.005)*np.exp(up);w['termination'][fatal]=-10.
        reward,weighted=b.rt.humanup_m1_hf5_whole_body_reward(np,sum(w.values()),w,root,head,up,fatal)
        z=dict(active=active,valid=active,fatal=fatal,substeps=np.full(shape,20,np.int8),
               joint_ord_delivered=active,root_z=root,head_z=head,up=up,
               root_speed=np.zeros(shape,f),foot_load=np.full(shape+(2,),f(.4*327.0766),f),
               other_load=np.full(shape,f(.2*327.0766),f),joint_reg_scale=np.ones(shape,f),
               upright_bilat=np.zeros(shape,bool),reward=reward)
        z.update({'transfer_wgt_'+k:v for k,v in w.items()})
        z.update({k:weighted[k] for k in b.rt.HUMANUP_M1_HF5_WHOLE_BODY_TERMS})
        eps=[dict(lane=i,stratum='fallen' if i<17 else 'standing',deterministic=i in (0,17)) for i in range(34)]
        report={actor:dict(episodes=eps) for actor in ('privileged','history')}
        raw={actor:dict(z) for actor in report}
        out=b.humanup_m1_hf5_transfer_review(report,raw,327.0766)
        self.assertTrue(out['ok'])
        self.assertTrue(out['signal_exposure'])
        self.assertFalse(out['training_authorized'])
        for actor in report:
            lane=out['actor_strata'][actor]['lanes'][0]
            self.assertEqual(lane['first_transfer_control'],3)
            self.assertEqual(lane['longest_transfer'],3)
            self.assertEqual(lane['inverted_controls'],2)
            self.assertEqual(float(raw[actor]['candidate_reward'][-1,0]),float(reward[-1,0]))
        # Active evaluator must reconstruct U160 counterfactual from source
        # terms, while checking the actual new reward and all four deltas.
        active_raw={actor:dict(z) for actor in report}
        new,terms,_=b.rt.humanup_m1_hf5_support_transfer_reward(
            np,reward,weighted,root,head,up,z['foot_load'],z['other_load'],
            f(327.0766),z['joint_reg_scale'],ordinary,protect_bilateral=True)
        for actor in active_raw:
            active_raw[actor]['reward']=new
            active_raw[actor].update({k:terms[k] for k in
                b.rt.HUMANUP_M1_HF5_WHOLE_BODY_TERMS+b.rt.HUMANUP_M1_HF5_TRANSFER_TERMS})
        self.assertTrue(b.humanup_m1_hf5_transfer_review(report,active_raw,327.0766,active_reward=True)['ok'])
        cm=np.full_like(root,.45)
        coord_raw={actor:dict(z,com_z=cm) for actor in report}
        cn,ct,_=b.rt.humanup_m1_hf5_support_transfer_reward(
            np,reward,weighted,root,head,up,z['foot_load'],z['other_load'],
            f(327.0766),z['joint_reg_scale'],ordinary,protect_bilateral=True,com_z=cm)
        for actor in coord_raw:
            coord_raw[actor]['reward']=cn
            coord_raw[actor].update({k:ct[k] for k in b.rt.HUMANUP_M1_HF5_WHOLE_BODY_TERMS+
                b.rt.HUMANUP_M1_HF5_TRANSFER_TERMS+b.rt.HUMANUP_M1_HF5_COORD_HEIGHT_TERMS})
        self.assertTrue(b.humanup_m1_hf5_transfer_review(report,coord_raw,327.0766,
            active_reward=True,coord_height=True)['ok'])
        active_raw['history']['reward']=new.copy()
        active_raw['history']['reward'][2,1]+=.01
        self.assertFalse(b.humanup_m1_hf5_transfer_review(report,active_raw,327.0766,active_reward=True)['ok'])
        # Positive gain masked out for inverted controls; a corrupted delivered
        # reward must be detected by original weighted-sum parity.
        raw['privileged']['reward']=reward.copy()
        raw['privileged']['reward'][2,0]+=.01
        self.assertFalse(b.humanup_m1_hf5_transfer_review(report,raw,327.0766)['ok'])

    def test_hf5_u160_frozen_only_archive(self):
        from unittest import mock
        name='iarl_humanup_m1_s1_hf5_ppo_resume_HHoOoPy8.tar.gz'
        candidates=[os.environ.get('IARL_HUMANUP_M1_HF5_U160_ARCHIVE',''),
                    str(b.rt.ROOT/'upload'/name),str(b.rt.STORAGE/name),str(Path.home()/'Downloads'/name)]
        archive=next((Path(x) for x in candidates if x and Path(x).is_file()),None)
        if archive is None:self.skipTest('Exact U160 full archive unavailable')
        args=(archive,b.HUMANUP_M1_S1_HF5_U160_TRANSFER_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U160_EXACT_FROZEN_PARENT_REQUIRED'):
            b.humanup_m1_hf5_extend_resume_ref(*args)
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True,allow_u160_frozen=True)
        self.assertTrue(ev['reviewed_u160_frozen_transfer'])
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_S1_HF5_U160_TRANSFER_PARAM)
        self.assertEqual((ev['state']['unroll'],ev['state']['committed_ppo_rows'],
                          ev['state']['ppo_updates'],ev['state']['history_updates'],ev['state']['rma_counter']),
                         (160,41943040,3200,160,168))
        self.assertEqual((len(lrn),len(col)),(104,79))
        # Real episode report, synthetic placeholder only for trace-selection
        # ABI: confirms best-head history lane5 is no longer omitted.
        import tarfile,json
        with tarfile.open(archive,'r:gz') as tf:
            member=next(m for m in tf if m.name.endswith('/eval_report.json'))
            report=json.load(tf.extractfile(member))
        dummy={actor:{} for actor in ('privileged','history')}
        _,old_index=b.humanup_m1_p3_pack_eval_traces(report,dummy,arm='hf5',digest='d'*64,param_sha='p'*64)
        _,new_index=b.humanup_m1_p3_pack_eval_traces(report,dummy,arm='hf5',digest='d'*64,param_sha='p'*64,transfer_probe=True)
        self.assertNotIn(('history',5),[(x['actor'],x['lane']) for x in old_index])
        self.assertIn(('history',5),[(x['actor'],x['lane']) for x in new_index])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP'):
            b.humanup_m1_hf5_extension_schedule(160)
        with mock.patch.object(b,'HUMANUP_M1_S1_HF5_U160_TRANSFER_MANIFEST','0'*64):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U160_EXACT_FROZEN_PARENT_REQUIRED'):
                b.humanup_m1_hf5_extend_resume_ref(*args,allow_u160_frozen=True)

if __name__=='__main__':unittest.main()

class HumanUPM1HF5U176RootCauseTest(unittest.TestCase):
    def test_exact_archive_frozen_only(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U176_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U176 full archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U176_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True,allow_u176_frozen=True)
        self.assertTrue(ev['reviewed_u176_frozen'])
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(ev['state']['committed_ppo_rows'],46137344)
        self.assertEqual(ev['state']['control_counter'],5632)
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_HF5_U176_PARAM)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U176_FROZEN_ONLY'):
            b.humanup_m1_hf5_extend_resume_ref(*args)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(path,'0'*64,*args[2:],allow_u176_frozen=True)

    def test_consumed_frozen_check_before_any_evidence_loading(self):
        from unittest.mock import patch
        with patch.object(b,'humanup_m1_ppo_p1_prior',side_effect=AssertionError('unexpected input access')):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U176_DIAGNOSTIC_CONSUMED'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U176_SHA,'0'*64],mode='extend-check')

    def test_support_hull_degenerate_and_signed(self):
        pts=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
        r=b.humanup_m1_u176_support_geometry(pts,np.ones(4),[.5,.5])
        self.assertTrue(r['hull_valid']);self.assertAlmostEqual(r['margin_m'],.5)
        self.assertEqual(r['cop_xy_m'],[.5,.5])
        r=b.humanup_m1_u176_support_geometry(pts,np.ones(4),[2.,2.])
        self.assertAlmostEqual(r['margin_m'],-np.sqrt(2.))
        r=b.humanup_m1_u176_support_geometry(pts[:2],np.ones(2),[.5,.2])
        self.assertFalse(r['hull_valid']);self.assertIsNone(r['margin_m'])
        self.assertIsNotNone(r['cop_xy_m'])

    def test_rng_layout_source_contract(self):
        # Static check only; exact JAX/shape parity on Lab must be reviewed.
        import inspect
        src=inspect.getsource(b.rt.humanup_m1_evaluate_policy)
        self.assertIn('jax.random.normal(sk,(full_n_lanes,s_mean.shape[-1]),dtype=jp.float32)[lane_ids]',src)
        self.assertIn('([8,15] if uh else [12,15])',src)
        self.assertIn('seed+(1 if uh else 0)',src)
        self.assertIn('n_lanes=2 if hf5_root_cause',src)

    def test_u192_coordinated_height_and_row_guard(self):
        f=np.float32
        r=np.array([.25,.25,.25,.728,.25,.25],f)
        h=np.array([.03,.4,.4,1.3,.4,.4],f)
        com=np.array([.15,.15,.40,.70,.40,.40],f)
        up=np.array([-.8,.55,.55,.9,.55,.55],f)
        ordinary=np.array([1,1,1,1,0,0],bool)
        src=np.array([0,0,0,0,1,0],bool)
        gross=np.array([0,0,0,0,0,1],bool)
        bw=np.full(6,327.0766,f);feet=np.full((6,2),.4,f)*bw[:,None]
        other=.2*bw
        w={k:np.zeros(6,f) for k in b.tr.HUMANUP_M1_WEIGHTS}
        w['base_height_exp']=.1*np.expm1(r);w['head_height_exp']=.1*np.expm1(h)
        w['stand_on_feet'][:]=.05
        w['termination'][4]=-10.
        for v in w.values():v[5]=0.
        prev,pw=b.rt.humanup_m1_hf5_whole_body_reward(np,sum(w.values()),w,r,h,up,~ordinary)
        args=(np,prev,pw,r,h,up,feet,other,bw,np.ones(6,f),ordinary)
        old,old_terms,_=b.rt.humanup_m1_hf5_support_transfer_reward(*args,protect_bilateral=True)
        new,terms,_=b.rt.humanup_m1_hf5_support_transfer_reward(*args,protect_bilateral=True,com_z=com)
        k=b.rt.HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0]
        self.assertLessEqual(new[0],old[0]+2e-6)
        self.assertGreater(new[2],new[1])
        self.assertAlmostEqual(float(terms[k][3]),0.,6)
        np.testing.assert_array_equal(new[~ordinary],old[~ordinary])
        np.testing.assert_array_equal(terms[k][~ordinary],0.)
        np.testing.assert_allclose(new[ordinary],sum(terms.values())[ordinary],atol=2e-6,rtol=0)
        for name in b.rt.HUMANUP_M1_HF5_TRANSFER_TERMS:
            np.testing.assert_array_equal(terms[name],old_terms[name])
        new[5]=-10.
        kw=dict(substeps=np.array([20,20,20,20,20,10]),tech_b=np.zeros(6,bool),
            gross_b=gross,phys_b=gross,src_b=src,fatal_b=src|gross,done_b=src|gross,
            timeout_b=np.zeros(6,bool),ord_b=~gross,emg_b=gross,gross_self_b=np.zeros(6,bool),
            reward=new,raw_rew_dict={n:np.zeros(6,f) for n in w},wgt_rew_dict=terms,
            transfer_witness=dict(root_height=r,head=np.stack([r,h],axis=-1),up=up,
                foot_load=feet,other_load=other,bw=bw,com_z=com),transfer_regularization=np.ones(6,f))
        ok,_=b.rt.humanup_m1_hf5_row_conservation_check(np,**kw)
        self.assertTrue(ok.all())
        kw['wgt_rew_dict']={**terms,k:terms[k].copy()};kw['wgt_rew_dict'][k][1]+=.01
        kw['reward']=new.copy();kw['reward'][1]+=.01
        ok,v=b.rt.humanup_m1_hf5_row_conservation_check(np,**kw)
        self.assertFalse(ok[1]);self.assertTrue(v['reward_value_conservation_bad'][1])
        self.assertEqual(b.humanup_m1_hf5_history_calls(176,192),1)

    def test_u192_exact_reviewed_parent_only(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U192_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U192 full archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U192_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U192_EXACT_REVIEWED_PARENT_REQUIRED'):
            b.humanup_m1_hf5_extend_resume_ref(*args)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(path,'0'*64,*args[2:],allow_u192_reviewed=True)
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True,allow_u192_reviewed=True)
        self.assertTrue(ev['reviewed_u192_coord_continuation'])
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(ev['state']['committed_ppo_rows'],50331648)
        self.assertEqual(ev['state']['control_counter'],6144)
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_HF5_U192_PARAM)
        self.assertEqual([x['unroll'] for x in hist],[1,191,192])
        self.assertEqual(b.humanup_m1_hf5_history_calls(192,208),1)
        self.assertEqual(b.humanup_m1_hf5_history_calls(0,208),11)

    def test_u192_reject_frozen_replay_before_evidence(self):
        from unittest.mock import patch
        with patch.object(b,'humanup_m1_ppo_p1_prior',side_effect=AssertionError('unexpected input access')):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U176_DIAGNOSTIC_CONSUMED'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U192_SHA,'0'*64],mode='extend-check')

    def test_u208_exact_reviewed_parent_only(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U208_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U208 full archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U208_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U208_EXACT_REVIEWED_PARENT_REQUIRED'):
            b.humanup_m1_hf5_extend_resume_ref(*args)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(path,'0'*64,*args[2:],allow_u208_reviewed=True)
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True,allow_u208_reviewed=True)
        self.assertTrue(ev['reviewed_u208_coord_continuation'])
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(ev['state']['committed_ppo_rows'],54525952)
        self.assertEqual(ev['state']['control_counter'],6656)
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_HF5_U208_PARAM)
        self.assertEqual([x['unroll'] for x in hist],[1,207,208])
        self.assertEqual(b.humanup_m1_hf5_history_calls(208,224),1)
        self.assertEqual(b.humanup_m1_hf5_history_calls(0,224),12)

    def test_u208_reject_frozen_replay_before_evidence(self):
        from unittest.mock import patch
        with patch.object(b,'humanup_m1_ppo_p1_prior',side_effect=AssertionError('unexpected input access')):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U176_DIAGNOSTIC_CONSUMED'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U208_SHA,'0'*64],mode='extend-check')

    def test_u220_rolling_resume(self):
        if b.rt.sha((b.rt.ROOT/'research/active_recovery/terrain_runtime.py').read_bytes())==b.HUMANUP_M1_HF5_U240_B_RUNTIME_SHA:
            self.skipTest('U220 positive replay requires historical U240-A source; current gate tested separately')
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U220_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U220 archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U220_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(ev['state']['unroll'],220)
        self.assertEqual(ev['state']['ppo_updates'],4400)
        self.assertEqual(ev['state']['history_updates'],220)
        self.assertEqual(ev['state']['committed_ppo_rows'],57671680)
        self.assertEqual([x['unroll'] for x in hist],[1,219,220])
        self.assertEqual(ev['rejected_unroll_provenance']['optimizer_updates'],0)
        self.assertEqual(b.humanup_m1_hf5_history_calls(220,224),1)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(path,'0'*64,*args[2:])

    def test_u220_reject_frozen_replay(self):
        from unittest.mock import patch
        with patch.object(b,'humanup_m1_ppo_p1_prior',side_effect=AssertionError('unexpected input access')):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U176_DIAGNOSTIC_CONSUMED'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U220_SHA,'0'*64],mode='extend-check')

    def test_u224_exact_reviewed_parent_only(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U224_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U224 full archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U224_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U224_EXACT_REVIEWED_PARENT_REQUIRED'):
            b.humanup_m1_hf5_extend_resume_ref(*args)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_ARCHIVE_HASH'):
            b.humanup_m1_hf5_extend_resume_ref(path,'0'*64,*args[2:],allow_u224_reviewed=True)
        ev,lrn,col,hist=b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True,allow_u224_reviewed=True)
        self.assertTrue(ev['reviewed_u224_coord_continuation'])
        self.assertEqual((len(lrn),len(col)),(104,79))
        self.assertEqual(ev['state']['committed_ppo_rows'],58720256)
        self.assertEqual(ev['state']['control_counter'],7168)
        self.assertEqual(ev['state']['history_updates'],240)
        self.assertEqual(ev['state']['ppo_updates'],4480)
        self.assertEqual(ev['param_sha256'],b.HUMANUP_M1_HF5_U224_PARAM)
        self.assertEqual([x['unroll'] for x in hist],[1,223,224])
        self.assertEqual(ev,b.humanup_m1_hf5_extend_resume_ref(*args,allow_u224_reviewed=True))

    def test_u224_reject_frozen_replay_before_evidence(self):
        from unittest.mock import patch
        with patch.object(b,'humanup_m1_ppo_p1_prior',side_effect=AssertionError('unexpected input access')):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U176_DIAGNOSTIC_CONSUMED'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U224_SHA,'0'*64],mode='extend-check')

    def test_u240_global_cadence_and_budget(self):
        self.assertEqual(b.humanup_m1_hf5_history_calls(224,240),0)
        self.assertEqual(b.humanup_m1_hf5_history_calls(0,240),12)
        self.assertEqual(b.humanup_m1_hf5_norm_count(8192,240*32),62922752.)
        self.assertEqual(8192*32*(240-224),4194304)
        self.assertEqual(240+b.humanup_m1_hf5_history_calls(0,240),252)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP'):
            b.humanup_m1_hf5_extension_schedule(240)


class HumanUPM1HF5U240BKLTest(unittest.TestCase):
    """U240-B: exact masked counts, unchanged gradient path, bounded LR treatment."""
    def test_masked_minibatch_reduction_and_legacy_gradient_parity(self):
        from unittest import mock
        jax=HumanUPM1PPOP1Test._fake_jax()
        params={k:np.ones(4,np.float32) for k in ('actor','critic','priv','history','std')}
        # Uneven groups including an absent stratum in a microbatch, and an invalid high-KL row.
        f=np.array([1,1,1,1,1,1,0,0,0,0,0,0,1,0,0,0],bool)
        v=np.ones(16,bool);v[15]=False
        kl=np.arange(16,dtype=np.float32)*.01;kl[15]=100.
        flat=dict(obs=np.arange(16,dtype=np.float32)[:,None],fallen_mask=f,valid=v,k=kl)
        def fake_loss(jx,jp,p,sub,c):
            m=jp.mean(sub['obs'])
            def masked(a,mask):return jp.sum(jp.where(mask,a,0.))/jp.maximum(jp.sum(mask),1.)
            fv=sub['valid']&sub['fallen_mask'];sv=sub['valid']&~sub['fallen_mask']
            k=sub['k']
            parts=dict(surrogate=m,kl=masked(k,sub['valid']),
                kl_fallen=masked(k,fv),kl_standing=masked(k,sv),
                clip_frac_fallen=masked(k>.09,fv),clip_frac_standing=masked(k>.09,sv))
            return m,m,parts
        def grad(fn,has_aux=False):
            def go(p,idx):
                return fn(p,idx),{k:np.full_like(a,np.mean(idx)*.01) for k,a in p.items()}
            return go
        jax.value_and_grad=grad
        idx=np.arange(16)
        with mock.patch.object(b.rt,'humanup_m1_rma_losses',side_effect=fake_loss):
            old,legacy,g0=b.rt.humanup_m1_rma_minibatch_grad(jax,np,params,flat,idx,0,microbatches=4)
            new,weighted,g1=b.rt.humanup_m1_rma_minibatch_grad(jax,np,params,flat,idx,0,microbatches=4,stratum_kl_control=True)
        self.assertEqual(old,new)
        for key in g0:np.testing.assert_array_equal(g0[key],g1[key])
        self.assertEqual(legacy['kl'],weighted['kl']) # global metric remains source-mode
        for name,mask in [('fallen',v&f),('standing',v&~f)]:
            self.assertEqual(weighted['kl_'+name+'_count'],mask.sum())
            self.assertAlmostEqual(weighted['kl_'+name],float(kl[mask].mean()),places=6)
            self.assertAlmostEqual(weighted['clip_frac_'+name],float((kl[mask]>.09).mean()),places=6)
        self.assertNotAlmostEqual(legacy['kl_standing'],weighted['kl_standing'])
        self.assertEqual(b.rt.humanup_m1_kl_stratum_weighted_mean(np,0.,0.),0.)

    def test_kl_controller_masks_minority_spike_and_preserves_ownership(self):
        from unittest import mock
        jax=HumanUPM1PPOP1Test._fake_jax()
        params={k:np.ones(4,np.float32) for k in ('actor','critic','priv','history','std')}
        m=b.rt.humanup_m1_adam_init(jax,np,params,b.rt.HUMANUP_M1_PPO_GROUPS,2e-4)
        flat=dict(obs=np.zeros((16,868),np.float32),fallen_mask=np.arange(16)<12)
        # Example minority spike hidden by global average. Actual U233 metrics are per-unroll summaries.
        def fake_mb(jx,jp,p,fb,idx,c,*,mode,microbatches,stratum_kl_control=False):
            g={k:np.full_like(v,0. if k=='history' else .1) for k,v in p.items()}
            parts=dict(surrogate=np.float32(.1),value=np.float32(.2),entropy=np.float32(1.),
                priv=np.float32(.3),priv_coef=np.float32(0.),kl=np.float32(.010),
                kl_fallen=np.float32(.004),kl_standing=np.float32(.034),
                clip_frac=np.float32(.12),clip_frac_fallen=np.float32(.03),clip_frac_standing=np.float32(.39))
            return np.float32(.3),parts,g
        key=jax.random.PRNGKey(1)
        with mock.patch.object(b.rt,'humanup_m1_rma_minibatch_grad',side_effect=fake_mb):
            pa,oa,ca,ma=b.rt.humanup_m1_ppo_update(jax,np,params,m,flat,key,0,microbatches=1)
            pb,ob,cb,mb=b.rt.humanup_m1_ppo_update(jax,np,params,m,flat,key,0,microbatches=1,stratum_kl_control=True)
        self.assertAlmostEqual(float(oa['lr']),2e-4,places=9)
        self.assertAlmostEqual(float(ob['lr']),1e-5,places=9)
        self.assertEqual((int(oa['step']),int(ob['step']),int(ca),int(cb)),(20,20,1,1))
        self.assertEqual(int(ma['updates']),20);self.assertEqual(int(mb['updates']),20)
        self.assertNotIn('kl_control_max',ma)
        self.assertAlmostEqual(mb['kl_control_max'],.034,places=6)
        self.assertEqual(float(mb['kl_control_above_2target_frac']),1.)
        self.assertTrue(np.array_equal(params['history'],pa['history']))
        self.assertTrue(np.array_equal(params['history'],pb['history']))
        self.assertFalse(np.array_equal(pa['actor'],pb['actor']))
        # Neither treatment silently changes the target, nor admits no-strata PPO.
        k=b.rt.humanup_m1_kl_control
        self.assertEqual(k(np,.010,.004,.034),.010)
        self.assertEqual(k(np,.010,.004,.034,stratum_kl_control=True),.034)
        with self.assertRaisesRegex(ValueError,'M1_STRATUM_KL_SCOPE'):
            b.rt.humanup_m1_ppo_update(jax,np,params,m,{'obs':flat['obs']},key,0,microbatches=1,stratum_kl_control=True)

    def test_treatment_plan_and_review_only_baseline(self):
        from unittest.mock import patch
        treatment=b.humanup_m1_hf5_u240_b_treatment()
        self.assertEqual(treatment['experiment'],'U240-B')
        self.assertEqual(treatment['reference_plan_sha256'],b.HUMANUP_M1_HF5_U240_A_PLAN)
        self.assertEqual(treatment['kl_target'],.008)
        self.assertTrue(treatment['loss_gradient_reward_physics_unchanged'])
        self.assertTrue(treatment['no_hard_kl_cap'])
        self.assertTrue(treatment['no_frozen_replay'])
        self.assertEqual(b.rt.git('hash-object','research/active_recovery/terrain_recovery.py'),
                         b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB)
        with patch.object(b,'humanup_m1_ppo_p1_prior',side_effect=AssertionError('unexpected input access')):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U232_EVAL_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U240_A_SHA,'unused'],mode='extend-run')

    def test_u232_exact_pair_eval_only(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U240_A_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U240-A archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U240_A_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u232_eval_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u232_eval_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertTrue(live['reviewed_u232_eval_only'])
        self.assertEqual(int(lrn['unroll']),232)
        self.assertEqual(int(col['control_counter']),7424)
        self.assertEqual(live['state']['ppo_updates'],4640)
        self.assertEqual(hist,[])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U232_ARCHIVE_PIN'):
            b.humanup_m1_hf5_u232_eval_ref(args[0],'0'*64,*args[2:])

    def test_u232_overnight_training_pair_and_monitor_prefix(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U240_A_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U240-A archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U240_A_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u232_eval_ref(*args,for_training=True)
        live,lrn,col,hist=b.humanup_m1_hf5_u232_eval_ref(*args,load_arrays=True,for_training=True)
        self.assertEqual(dry,live)
        self.assertTrue(dry['reviewed_u232_training_parent'])
        self.assertFalse(dry['reviewed_u232_eval_only'])
        self.assertEqual([h['unroll'] for h in hist],[1,231,232])
        self.assertEqual(int(lrn['ppo_opt__step']),4640)
        self.assertEqual(int(lrn['hist_opt__step']),240)
        self.assertEqual(int(col['control_counter']),7424)
        self.assertEqual(dry['matched_eval']['param_sha256'],dry['param_sha256'])

    def test_overnight_boundary_and_kl(self):
        cap=b.HUMANUP_M1_HF5_U232_OVERNIGHT_CAP
        self.assertEqual(cap,344)
        self.assertFalse(b.humanup_m1_hf5_overnight_should_finish(300,cap,601))
        self.assertTrue(b.humanup_m1_hf5_overnight_should_finish(300,cap,600))
        self.assertTrue(b.humanup_m1_hf5_overnight_should_finish(cap,cap,10000))
        t=b.humanup_m1_hf5_overnight_treatment()
        self.assertTrue(t['resume_from_exact_u232'] and t['loss_gradient_reward_physics_unchanged'])
        self.assertEqual(t['kl_target'],.008)
        end=344;done=[]
        for u in (i for i in range(232,end) if i<end):
            done.append(u+1)
            if u+1==301:end=u+1
        self.assertEqual(done,list(range(233,302)))

    def test_u240_b_hold_exact_resume_pair(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U240_B_HOLD_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U240-B HOLD archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U240_B_HOLD_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u240_b_hold_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u240_b_hold_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertEqual([h['unroll'] for h in hist],[1,239,240])
        self.assertEqual(int(lrn['unroll']),240)
        self.assertEqual(int(col['control_counter']),7680)
        self.assertEqual(int(lrn['ppo_opt__step']),4800)
        self.assertEqual(dry['rejected_unroll_provenance']['optimizer_updates'],0)
        self.assertNotEqual(dry['collector']['sha256'],dry['rejected_unroll_provenance']['rejected_collector_sha256'])
        self.assertEqual(dry['parent_accounting']['parent_physical_dispatched_controls'],63176704)
        self.assertEqual(dry['parent_accounting']['parent_physical_actual_substeps'],1263226416)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U240_B_HOLD_PIN'):
            b.humanup_m1_hf5_u240_b_hold_ref(args[0],'0'*64,*args[2:])

    def test_u256_treatment_and_scope(self):
        from unittest.mock import patch
        t=b.humanup_m1_hf5_u256_treatment()
        self.assertTrue(t['resume_from_exact_u240_b'] and t['loss_gradient_reward_physics_unchanged'])
        self.assertEqual(t['kl_target'],.008)
        with patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U240_B_HOLD_RUN_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U240_B_HOLD_SHA,'unused'],mode='extend-check')

    def test_u320_exact_parent_and_scope(self):
        from unittest.mock import patch
        t=b.humanup_m1_hf5_u320_treatment()
        self.assertTrue(t['resume_from_exact_u256'] and t['loss_gradient_reward_physics_unchanged'])
        self.assertEqual(t['kl_target'],.008)
        self.assertEqual(b.humanup_m1_hf5_history_calls(256,320),3)
        with patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U256_RUN_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U256_SHA,'unused'],mode='extend-check')
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U256_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U256 archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U256_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u256_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u256_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertEqual([h['unroll'] for h in hist],[1,255,256])
        self.assertEqual(int(lrn['unroll']),256)
        self.assertEqual(int(col['control_counter']),8192)
        self.assertEqual(int(lrn['ppo_opt__step']),5120)
        self.assertEqual(int(lrn['hist_opt__step']),260)
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U256_PIN'):
            b.humanup_m1_hf5_u256_ref(args[0],'0'*64,*args[2:])

    def test_u280_hold_exact_parent_and_scope(self):
        from unittest.mock import patch
        t=b.humanup_m1_hf5_u320_resume_treatment()
        self.assertTrue(t['resume_from_exact_u280'] and t['loss_gradient_reward_physics_unchanged'])
        self.assertEqual(t['kl_target'],.008)
        self.assertEqual(b.humanup_m1_hf5_history_calls(280,320),2)
        with patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U280_RUN_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U280_HOLD_SHA,'unused'],mode='extend-check')
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U280_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U280 archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U280_HOLD_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u280_hold_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u280_hold_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertEqual([h['unroll'] for h in hist],[1,279,280])
        self.assertEqual(int(lrn['unroll']),280)
        self.assertEqual(int(col['control_counter']),8960)
        self.assertEqual(int(lrn['ppo_opt__step']),5600)
        self.assertEqual(int(lrn['hist_opt__step']),280)
        self.assertEqual(dry['parent_accounting']['parent_physical_dispatched_controls'],73662464)
        self.assertEqual(dry['parent_accounting']['parent_physical_actual_substeps'],1472867146)
        self.assertEqual(dry['rejected_unroll_provenance']['optimizer_updates'],0)
        self.assertNotEqual(dry['collector']['sha256'],dry['rejected_unroll_provenance']['rejected_collector_sha256'])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U280_HOLD_PIN'):
            b.humanup_m1_hf5_u280_hold_ref(args[0],'0'*64,*args[2:])

    def test_prior_u220_runtime_gate_is_not_relaxed(self):
        path=os.environ.get('IARL_HUMANUP_M1_HF5_U220_ARCHIVE','')
        if not path or not Path(path).is_file():self.skipTest('Exact U220 archive unavailable')
        args=(path,b.HUMANUP_M1_HF5_U220_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U220_PHYSICS_DRIFT'):
            b.humanup_m1_hf5_extend_resume_ref(*args,load_arrays=True)

    def test_real_jax_small_learner(self):
        # Actual JAX compilation, synthetic task only. Lab can run this on CPU;
        # no MJX/GPU/physical rollout and no persisted scientific optimizer update.
        try:
            import jax
            import jax.numpy as jp
        except ImportError:self.skipTest('JAX unavailable on this host')
        with jax.default_device(jax.devices('cpu')[0]):
            params=b.rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(7))
            obs=jax.random.normal(jax.random.PRNGKey(8),(16,868),dtype=jp.float32)*.02
            mean,value,_,_=b.rt.humanup_m1_rma_apply(jax,jp,params,obs)
            std=jp.broadcast_to(params['std'],mean.shape);raw=mean+.01
            logp,_=b.rt.humanup_m1_gaussian(jp,mean,std,raw)
            flat=dict(obs=obs,mean=mean,std=std,raw=raw,logp=logp,value=value,
                      returns=value+.1,adv=jp.ones(16,jp.float32),valid=jp.ones(16,bool),
                      fallen_mask=jp.arange(16)<12)
            opt=b.rt.humanup_m1_adam_init(jax,jp,params,b.rt.HUMANUP_M1_PPO_GROUPS,2e-4)
            f=jax.jit(lambda p,o: b.rt.humanup_m1_ppo_update(jax,jp,p,o,flat,jax.random.PRNGKey(9),
                              jp.asarray(0,jp.int32),epochs=1,minibatches=2,microbatches=2,stratum_kl_control=True))
            result,new_opt,ctr,metrics=f(params,opt)
            self.assertEqual(int(ctr),1);self.assertEqual(int(new_opt['step']),2)
            self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in metrics.values()))
            self.assertAlmostEqual(float(metrics['kl_control_max']),
                                   max(float(metrics['kl_fallen_max']),float(metrics['kl_standing_max'])),places=6)

    def test_u320_complete_parent_and_loaded_lift_potential_treatment(self):
        import io,json
        from types import SimpleNamespace
        from unittest import mock
        # (1) Pure math: loaded-lift potential eliminates seated jitter, rewards loaded rise, zeroes inversion & non-ordinary
        w_dbh=dict(delta_base_height=np.float32(0.02))
        # Seated upright jitter (rz=0.17->0.171, com=0.25->0.251, up=0.95, foot=80N, other=250N): delta < 0!
        d_sit=float(b.rt.humanup_m1_hf5_loaded_lift_potential_delta(
            np,w_dbh,np.float32(0.17),np.float32(0.25),np.float32(0.95),np.array([40.,40.],np.float32),np.float32(250.),
            np.float32(0.171),np.float32(0.251),np.float32(0.95),np.array([40.,40.],np.float32),np.float32(250.),np.bool_(True)))
        self.assertLess(d_sit,-0.015)
        # Actual loaded lift step (rz=0.25->0.28, com=0.32->0.35, up=0.95, foot_share 0.50->0.85): strongly positive!
        d_rise=float(b.rt.humanup_m1_hf5_loaded_lift_potential_delta(
            np,w_dbh,np.float32(0.25),np.float32(0.32),np.float32(0.95),np.array([80.,80.],np.float32),np.float32(160.),
            np.float32(0.28),np.float32(0.35),np.float32(0.95),np.array([140.,140.],np.float32),np.float32(50.),np.bool_(True)))
        self.assertGreater(d_rise,0.05)
        self.assertLessEqual(d_rise,b.rt.HUMANUP_M1_HF5_LLP_CLIP)
        # Inverted pose (up=-0.70): Phi(next)==0, never positive!
        phi_inv=float(b.rt.humanup_m1_hf5_loaded_lift_potential(
            np,np.float32(0.40),np.float32(0.40),np.float32(-0.70),np.array([150.,150.],np.float32),np.float32(0.)))
        self.assertEqual(phi_inv,0.0)
        # Non-ordinary (fatal/emergency) MUST be exactly 0.0
        d_nonord=float(b.rt.humanup_m1_hf5_loaded_lift_potential_delta(
            np,w_dbh,np.float32(0.17),np.float32(0.25),np.float32(0.95),np.array([40.,40.],np.float32),np.float32(250.),
            np.float32(0.50),np.float32(0.50),np.float32(0.95),np.array([160.,160.],np.float32),np.float32(0.),np.bool_(False)))
        self.assertEqual(d_nonord,0.0)
        # Treatment metadata & unauthorized extend-check rejection
        tr_llp=b.humanup_m1_hf5_u352_llp_treatment()
        self.assertTrue(tr_llp['resume_from_exact_u320'] and tr_llp['replaces_binary_delta_base_height'])
        self.assertEqual(b.humanup_m1_hf5_history_calls(320,352),2)  # global u=320, 340
        with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U320_RUN_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U320_SHA,'unused'],mode='extend-check')

        # (2) Real Hk9QSNSJ U320 archive authentication + mocked-upstream dry plan parity
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_U320_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_Hk9QSNSJ.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_Hk9QSNSJ.tar.gz')]
        u320_p=next((Path(p) for p in cands if p and Path(p).is_file()),None)
        if u320_p is None:
            self.skipTest('Exact U320 archive (Hk9QSNSJ) unavailable')
        args=(u320_p,b.HUMANUP_M1_HF5_U320_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u320_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u320_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertEqual([h['unroll'] for h in hist],[1,319,320])
        self.assertEqual((int(lrn['unroll']),int(col['control_counter']),int(lrn['ppo_opt__step']),
                          int(lrn['hist_opt__step']),int(dry['state']['standing_lanes'])),
                         (320,10240,6400,320,1638))
        del lrn,col
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U320_PIN'):
            b.humanup_m1_hf5_u320_ref(u320_p,'0'*64,*args[2:])

        # (3) Mocked-upstream --extend-plan with real Hk9QSNSJ U320 archive (ZERO native!)
        fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
        fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
        fake_boot_rec=dict(
            historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
            verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
            historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
            active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
            parent_env_mutated=False,native_imported_in_verifier=False)
        def _fake_git(*a):
            if a==('rev-parse','HEAD'):return b.HUMANUP_M1_S1_HF5_PPO_PARENT
            if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
            if a[:2]==('status','--porcelain'):return ''
            if a==('hash-object','research/active_recovery/terrain_recovery.py'):return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
            raise AssertionError(a)
        orig_co=b.subprocess.check_output
        def _fake_co(cmd,**kw):
            if isinstance(cmd,(list,tuple)) and 'rev-parse' in cmd and b.HUMANUP_COMMIT+'^{commit}' in cmd:
                return (b.HUMANUP_COMMIT+'\n').encode()
            return orig_co(cmd,**kw)
        buf=io.StringIO()
        with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
             mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
             mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
             mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
             mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
             mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
             mock.patch.object(b,'humanup_m1_hf5_u320_ref',side_effect=lambda *a,**kw:(dry,{},{},[]) if kw.get('load_arrays') else dry), \
             mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
             mock.patch.object(b.rt,'git',side_effect=_fake_git), \
             mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
             mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                 'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                 'XLA_PYTHON_CLIENT_ALLOCATOR':'default','IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
             mock.patch('sys.stdout',buf):
            ext_args=['r3','r2','.','r5','p1','p2','fin',str(u320_p),b.HUMANUP_M1_HF5_U320_SHA]
            b.humanup_m1_stage1_hf5_ppo(ext_args,mode='extend-plan')
            ep=json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertEqual(ep['mode'],'P1_STAGE1_HF5_U321_U352_LLP')
            self.assertEqual(ep['budget']['start_unroll'],320)
            self.assertEqual(ep['budget']['max_unrolls'],352)
            self.assertEqual(ep['budget']['run_max_unrolls'],32)
            self.assertEqual(ep['budget']['run_max_new_transitions'],8388608)
            self.assertEqual(ep['budget']['run_max_new_ppo_updates'],640)
            self.assertEqual(ep['budget']['run_max_new_history_updates'],40)
            self.assertEqual(ep['budget']['durable_checkpoints_unrolls'],[328,336,344,352])
            self.assertEqual(ep['resource_contract']['watchdog_s'],18000)
            self.assertTrue(ep['loaded_lift_potential_treatment']['replaces_binary_delta_base_height'])
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_HF5_U320_PLAN],mode='extend-run')

    def test_u352_complete_parent_and_stage1_nosym_discovery(self):
        import io,json,subprocess,sys,tarfile,tempfile
        from types import SimpleNamespace
        from unittest import mock
        # (1) Pure math: stage1_nosym_delta + upright foot-supported liftoff_gate_delta + clean_pbrs_delta
        # Verify ALL adversarial postures (sitting, split-sit, U475/U418 flat-foot tripod headstand, downward-dog pike,
        # upright shin-kneeling, quadruped crawl) are strictly unprofitable (< 0) while > -10.0/100 (zero suicide
        # incentive), headstand is strictly ~5-7x worse than upright sitting (closing U418 flat-foot tripod escape!),
        # forward torso lean turns positive, monotonic get-up gradient holds, and upright foot-loaded standing
        # (rz>=0.45, cz>=0.42, up>=0.25, hz-rz>=0.16, ol=0) has liftoff_gate_delta == 0.0 (100% pure HumanUP).
        def _net_step(rz,prz,hz,phz,cz,pcz,up,pup,fl_l,fl_r,ol,fc_inc=0.0,f_ori=-0.019,spen=-0.035,reg=1.0,ord_flag=True):
            w24={k:np.float32(0.0) for k in b.tr.HUMANUP_M1_WEIGHTS}
            w24['base_height_exp']=np.float32(0.10*(np.exp(np.clip(rz,0.,0.728))-1.))
            w24['head_height_exp']=np.float32(0.10*(np.exp(np.clip(hz,0.,1.30))-1.))
            w24['delta_base_height']=np.float32(0.02 if rz>prz else 0.0)
            w24['feet_contact_forces_increase']=np.float32(0.02*fc_inc)
            w24['body_up_exp']=np.float32(0.005*np.exp(up))
            w24['orientation']=np.float32(-0.02*reg*(1.0-up*up))
            w24['feet_orientation']=np.float32(f_ori*reg)
            w24['feet_distance']=np.float32(0.040)
            w24['feet_height']=np.float32(0.030)
            w24['stand_on_feet']=np.float32(0.050 if (fl_l>2. and fl_r>2.) else 0.0)
            w24['soft_symmetry_body']=np.float32(-0.112 if hz<=1.1 else 0.0)
            w24['soft_symmetry_waist']=np.float32(-0.034 if hz<=1.1 else 0.0)
            w24['action_rate']=np.float32(spen*reg)
            ord_b=np.bool_(ord_flag)
            fl_a=np.array([fl_l,fl_r],np.float32)
            d_ns=b.rt.humanup_m1_hf5_stage1_nosym_delta(np,w24,ord_b)
            d_lg=b.rt.humanup_m1_hf5_stage1_liftoff_gate_delta(
                np,w24,np.float32(rz),np.float32(cz),np.float32(hz),np.float32(up),
                fl_a,np.float32(ol),np.float32(reg),ord_b)
            d_cp=b.rt.humanup_m1_hf5_stage1_clean_pbrs_delta(
                np,w24,np.float32(prz),np.float32(pcz),np.float32(phz),np.float32(pup),
                np.float32(rz),np.float32(cz),np.float32(hz),np.float32(up),ord_b)
            return float(sum(w24.values())+d_ns+d_lg+d_cp),float(d_ns),float(d_lg),float(d_cp),w24

        r_frozen_sit,_,_,_,_=_net_step(0.205,0.205,0.530,0.530,0.223,0.223,0.929,0.929,93.,0.,234.,fc_inc=0.4,f_ori=-0.0198,spen=-0.0047)
        r_flat_sit,_,_,_,_=_net_step(0.205,0.205,0.530,0.530,0.223,0.223,0.929,0.929,93.,93.,141.,fc_inc=0.4,f_ori=-0.0020,spen=-0.0047)
        r_split,d_ns_s,d_lg_s,d_cp_s,w24_s=_net_step(0.180,0.180,0.358,0.358,0.171,0.171,0.697,0.697,117.,141.,258.,fc_inc=0.5,f_ori=-0.0194,spen=-0.018)
        r_sit,_,_,_,_=_net_step(0.165,0.165,0.46,0.46,0.200,0.200,0.93,0.93,15.,15.,297.,fc_inc=0.5,f_ori=-0.019,spen=-0.015)
        r_headstand,_,_,_,_=_net_step(0.266,0.266,0.026,0.026,0.207,0.207,-0.898,-0.898,57.,115.,155.,fc_inc=0.4,f_ori=-0.0011,spen=-0.004)
        r_pike,_,_,_,_=_net_step(0.380,0.380,0.18,0.18,0.320,0.320,-0.35,-0.35,160.,160.,100.,fc_inc=0.5,f_ori=-0.002,spen=-0.015)
        r_kneel,_,_,_,_=_net_step(0.365,0.365,0.86,0.86,0.395,0.395,0.98,0.98,0.,0.,327.,fc_inc=0.0,f_ori=-0.019,spen=-0.020)
        r_crawl,_,_,_,_=_net_step(0.290,0.290,0.36,0.36,0.280,0.280,0.22,0.22,20.,20.,287.,fc_inc=0.3,f_ori=-0.015,spen=-0.020)
        r_lean,_,_,_,_=_net_step(0.240,0.200,0.43,0.39,0.255,0.215,0.40,0.70,150.,150.,35.,fc_inc=1.0,f_ori=-0.005,spen=-0.025)
        r_squat,_,_,_,w24_sq=_net_step(0.350,0.310,0.68,0.60,0.370,0.330,0.58,0.48,165.,165.,0.,fc_inc=0.5,f_ori=-0.004,spen=-0.035)
        r_mid,_,_,_,_=_net_step(0.480,0.440,0.85,0.80,0.500,0.460,0.78,0.72,165.,165.,0.,f_ori=-0.002,spen=-0.030)
        r_stand,_,d_lg_std,_,w24_std=_net_step(0.728,0.728,1.25,1.25,0.700,0.700,0.98,0.98,164.,164.,0.,f_ori=-0.001,spen=-0.024)
        # U430 frozen upright sit (action_rate=0, 1 heel=93N) MUST be strictly negative (< -0.020) — closes +0.00426 loophole!
        self.assertLess(r_frozen_sit,-0.020)
        self.assertLess(r_flat_sit,-0.005)
        self.assertGreater(r_flat_sit,r_frozen_sit+0.015)  # planting both feet flat improves sitting reward smoothly
        for bad_r in (r_frozen_sit,r_split,r_sit,r_headstand,r_pike,r_kneel,r_crawl):
            self.assertLess(bad_r,-0.020)
            self.assertGreater(bad_r,-0.10)  # V_inf > -10.0 => strictly zero suicide incentive!
        # U418 flat-foot headstand tripod MUST remain strictly much worse (< -0.08) than frozen sitting (~ -0.025)!
        self.assertLess(r_headstand,-0.080)
        self.assertLess(r_headstand,r_frozen_sit-0.055)
        self.assertLess(r_pike,r_frozen_sit-0.060)
        self.assertGreater(r_lean,0.08)
        self.assertTrue(max(r_frozen_sit,r_flat_sit,r_split,r_sit,r_headstand,r_pike,r_kneel,r_crawl)<r_lean<r_squat<r_mid<r_stand)
        self.assertAlmostEqual(d_lg_std,0.0,places=6)
        self.assertEqual(float(b.rt.humanup_m1_hf5_stage1_clean_potential(
            np,np.float32(0.205),np.float32(0.223),np.float32(0.530),np.float32(0.929))),0.0)
        self.assertEqual(float(b.rt.humanup_m1_hf5_stage1_clean_potential(
            np,np.float32(0.40),np.float32(0.40),np.float32(0.80),np.float32(-0.20))),0.0)
        self.assertEqual(float(b.rt.humanup_m1_hf5_stage1_clean_potential(
            np,np.float32(0.32),np.float32(0.25),np.float32(0.01),np.float32(0.50))),0.0)
        _,ns0,lg0,cp0,_=_net_step(0.35,0.25,0.60,0.50,0.35,0.25,0.80,0.70,165.,165.,0.,ord_flag=False)
        self.assertEqual((ns0,lg0,cp0),(0.0,0.0,0.0))

        # (1b) Row-conservation check passes when exact & rejects tampered liftoff delta (with support_transfer OFF!)
        raw_d={k:np.array([0.],np.float32) for k in b.tr.HUMANUP_M1_WEIGHTS}
        wgt_d={k:np.array([float(v)],np.float32) for k,v in w24_s.items()}
        wgt_d[b.rt.HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0]]=np.array([d_ns_s],np.float32)
        wgt_d[b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]]=np.array([d_lg_s],np.float32)
        wgt_d[b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[1]]=np.array([d_cp_s],np.float32)
        tw=dict(root_height=np.array([0.180],np.float32),com_z=np.array([0.171],np.float32),
                head=np.array([[0.,0.358,0.]],np.float32),up=np.array([0.697],np.float32),
                foot_load=np.array([[117.,141.]],np.float32),other_load=np.array([258.],np.float32))
        reg_a=np.array([1.0],np.float32)
        f_b=np.array([False]);t_b=np.array([True])
        ok_rc,viol_rc=b.rt.humanup_m1_hf5_row_conservation_check(
            np,substeps=np.array([20],np.int32),tech_b=f_b,gross_b=f_b,phys_b=f_b,src_b=f_b,fatal_b=f_b,
            done_b=f_b,timeout_b=f_b,ord_b=t_b,emg_b=f_b,gross_self_b=f_b,
            reward=np.array([r_split],np.float32),raw_rew_dict=raw_d,wgt_rew_dict=wgt_d,
            transfer_witness=tw,transfer_regularization=reg_a)
        self.assertTrue(bool(ok_rc[0]) and not any(bool(v[0]) for v in viol_rc.values()))
        wgt_bad={**wgt_d,b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]:np.array([d_lg_s+0.01],np.float32)}
        ok_bad,viol_bad=b.rt.humanup_m1_hf5_row_conservation_check(
            np,substeps=np.array([20],np.int32),tech_b=f_b,gross_b=f_b,phys_b=f_b,src_b=f_b,fatal_b=f_b,
            done_b=f_b,timeout_b=f_b,ord_b=t_b,emg_b=f_b,gross_self_b=f_b,
            reward=np.array([r_split+0.01],np.float32),raw_rew_dict=raw_d,wgt_rew_dict=wgt_bad,
            transfer_witness=tw,transfer_regularization=reg_a)
        self.assertFalse(bool(ok_bad[0]));self.assertTrue(bool(viol_bad['reward_value_conservation_bad'][0]))

        # (1c) Validator enforces critic_only group/moment freeze + std_bounds [0.15, 1.0]
        def _leaves(t):
            return [x for v in t.values() for x in _leaves(v)] if isinstance(t,dict) else [np.asarray(t)]
        fake_jax=SimpleNamespace(tree_util=SimpleNamespace(tree_leaves=_leaves))
        p0=dict(actor=dict(w=np.ones(4,np.float32)),critic=dict(w=np.ones(4,np.float32)),
                priv=dict(w=np.ones(2,np.float32)),history=dict(w=np.ones(2,np.float32)),
                std=np.full(23,0.8,np.float32))
        o0=dict(step=np.int32(7040),lr=np.float32(2e-4),
                m={g:dict(w=np.zeros(2,np.float32)) for g in b.rt.HUMANUP_M1_PPO_GROUPS},
                v={g:dict(w=np.zeros(2,np.float32)) for g in b.rt.HUMANUP_M1_PPO_GROUPS})
        p1={**p0,'critic':dict(w=np.full(4,1.1,np.float32))}
        o1={**o0,'step':np.int32(7060),'m':{**o0['m'],'critic':dict(w=np.full(2,0.01,np.float32))}}
        pm_ok=dict(updates=20,loss=0.5)
        ok_cw,rs_cw=b.humanup_m1_validate_learner_update(
            fake_jax,p0,o0,370,p1,o1,371,pm_ok,mode='ppo',expected_updates=20,
            fixed_lr=2e-4,critic_only=True,std_bounds=(0.15,1.0))
        self.assertTrue(ok_cw,msg=rs_cw)
        # Mutating actor during critic_only MUST fail!
        p_mut={**p1,'actor':dict(w=np.full(4,1.2,np.float32))}
        ok_mut,rs_mut=b.humanup_m1_validate_learner_update(
            fake_jax,p0,o0,370,p_mut,o1,371,pm_ok,mode='ppo',expected_updates=20,
            fixed_lr=2e-4,critic_only=True,std_bounds=(0.15,1.0))
        self.assertFalse(ok_mut);self.assertIn('frozen_group_mutated:actor',rs_mut)
        # std > 1.0 MUST fail std_bounds!
        p_hi={**p1,'std':np.full(23,1.2,np.float32)}
        ok_hi,rs_hi=b.humanup_m1_validate_learner_update(
            fake_jax,p0,o0,370,p_hi,o1,371,pm_ok,mode='ppo',expected_updates=20,std_bounds=(0.15,1.0))
        self.assertFalse(ok_hi);self.assertTrue(any('std_out_of_bounds' in r for r in rs_hi))

        # (1d) FINAL_EVAL stage1_liftoff_review + pack_eval_traces work cleanly with all retired keys absent!
        fe_eps=[dict(lane=0,stratum='fallen',deterministic=True,survival_controls=2,fatal=False,timeout=False,
                     technical_ok=True,nf_max_root_z=0.36,nf_max_head_z=0.58,nf_max_up=0.72,
                     max_motion_discovery_dwell=2,max_upright_bilateral_dwell=0,unsupported_fallen_to_standing=False),
                dict(lane=1,stratum='standing',deterministic=True,survival_controls=2,fatal=False,timeout=False,
                     technical_ok=True,nf_max_root_z=0.74,nf_max_head_z=1.18,nf_max_up=0.99,
                     max_motion_discovery_dwell=2,max_upright_bilateral_dwell=2,unsupported_fallen_to_standing=False)]
        fe_rep=dict(privileged=dict(episodes=fe_eps),history=dict(episodes=fe_eps))
        fe_tr={}
        for ac in ('privileged','history'):
            z_ac=dict(
                active=np.ones((2,2),bool),valid=np.ones((2,2),bool),fatal=np.zeros((2,2),bool),
                timeout=np.zeros((2,2),bool),substeps=np.full((2,2),20,np.int8),
                joint_ord_delivered=np.ones((2,2),bool),
                root_z=np.array([[0.18,0.74],[0.36,0.74]],np.float32),
                com_z=np.array([[0.183,0.68],[0.36,0.68]],np.float32),
                head_z=np.array([[0.34,1.18],[0.58,1.18]],np.float32),
                up=np.array([[0.72,0.99],[0.72,0.99]],np.float32),
                foot_load=np.array([[[92.,92.],[164.,164.]],[[165.,165.],[164.,164.]]],np.float32),
                other_load=np.array([[143.,0.],[0.,0.]],np.float32),
                joint_reg_scale=np.ones((2,2),np.float32),
                bilat=np.array([[False,True],[True,True]]),upright_bilat=np.array([[False,True],[False,True]]),
                root_speed=np.zeros((2,2),np.float32),a_env=np.zeros((2,2,23),np.float32))
            for k in b.tr.HUMANUP_M1_WEIGHTS:
                z_ac['transfer_wgt_'+k]=np.array([[w24_s[k],w24_std[k]],[w24_sq[k],w24_std[k]]],np.float32)
                z_ac['transfer_raw_'+k]=np.zeros((2,2),np.float32)
            base_z={k:z_ac['transfer_wgt_'+k] for k in b.tr.HUMANUP_M1_WEIGHTS}
            ord_z=np.ones((2,2),bool)
            z_ac[b.rt.HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0]]=b.rt.humanup_m1_hf5_stage1_nosym_delta(np,base_z,ord_z)
            z_ac[b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]]=b.rt.humanup_m1_hf5_stage1_liftoff_gate_delta(
                np,base_z,z_ac['root_z'],z_ac['com_z'],z_ac['head_z'],z_ac['up'],
                z_ac['foot_load'],z_ac['other_load'],z_ac['joint_reg_scale'],ord_z)
            z_ac[b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[1]]=np.array([[0.0,0.0],[0.09,0.0]],np.float32)
            z_ac['reward']=(sum(base_z.values())+z_ac[b.rt.HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0]]
                            +z_ac[b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]]
                            +z_ac[b.rt.HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[1]]).astype(np.float32)
            fe_tr[ac]=z_ac
        rev_lf=b.humanup_m1_hf5_stage1_liftoff_review(fe_rep,fe_tr)
        self.assertTrue(rev_lf['ok'])
        fake_bank=dict(qpos=np.zeros((5,30),np.float32),qvel=np.zeros((5,29),np.float32))
        pk_arr,pk_idx=b.humanup_m1_hf5_pack_eval_traces(
            fe_rep,fe_tr,bank=fake_bank,digest='d'*64,model_sha='m'*64,param_sha='p'*64,transfer_probe=True)
        self.assertIn('privileged_all__hf5_stage1_liftoff_gate_delta',pk_arr)
        self.assertIn('privileged_all__hf5_stage1_clean_pbrs_delta',pk_arr)
        self.assertNotIn('privileged_all__candidate_reward',pk_arr)

        # (2) Treatment metadata, history cadence (u=360, 380 -> 2 calls = 40 updates) & extend-check rejection
        s1=b.humanup_m1_hf5_u384_stage1_treatment()
        self.assertTrue(s1['resume_from_exact_u352'] and s1['zeroes_soft_symmetry_body']
                        and s1['zeroes_soft_symmetry_waist'] and s1['critic_warmup_unrolls']==4)
        self.assertEqual(s1['std_bounds'],[0.15,0.65])
        self.assertEqual(b.humanup_m1_hf5_history_calls(352,384),2)
        with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U352_RUN_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U352_SHA,'unused'],mode='extend-check')

        # (3) Real ENAr9coy U352 archive authentication + launcher line-331 post-run check + dry-plan U352->U384
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_U352_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_ENAr9coy.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_ENAr9coy.tar.gz')]
        u352_p=next((Path(p) for p in cands if p and Path(p).is_file()),None)
        if u352_p is None:
            self.skipTest('Exact U352 archive (ENAr9coy) unavailable')
        args=(u352_p,b.HUMANUP_M1_HF5_U352_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u352_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u352_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertEqual([h['unroll'] for h in hist],[1,351,352])
        self.assertEqual((int(lrn['unroll']),int(col['control_counter']),int(lrn['ppo_opt__step']),
                          int(lrn['hist_opt__step']),int(dry['state']['standing_lanes'])),
                         (352,11264,7040,360,1638))
        del lrn,col
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U352_PIN'):
            b.humanup_m1_hf5_u352_ref(u352_p,'0'*64,*args[2:])

        # (3b) Verify launcher post-run Python snippet (line 331 fix) PASSES on real ENAr9coy slot (cap=352)
        sh_txt=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        self.assertIn('assert cap in (128,160,176,192,208,224,240,256,320,344,352,368,384',sh_txt)
        m_blk=sh_txt.split('     if [[ $mode == extend-run ]]; then\n       "$python" -c \'\n',1)[1].split('\n\' "$slot"',1)[0]
        with tempfile.TemporaryDirectory() as td:
            slot_dir=Path(td)/('iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U352_PLAN)
            slot_dir.mkdir()
            sub='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U352_PLAN+'/'
            with tarfile.open(u352_p,'r:gz') as tf:
                for m in tf:
                    if m.isfile() and m.name.startswith(sub):
                        (slot_dir/Path(m.name).name).write_bytes(tf.extractfile(m).read())
            r=subprocess.run([sys.executable,'-',str(slot_dir)],input=m_blk,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,msg=r.stderr)

        # (4) Mocked-upstream --extend-plan with real ENAr9coy U352 archive (ZERO native!)
        fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
        fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
        fake_boot_rec=dict(
            historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
            verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
            historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
            active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
            parent_env_mutated=False,native_imported_in_verifier=False)
        def _fake_git(*a):
            if a==('rev-parse','HEAD'):return b.HUMANUP_M1_S1_HF5_PPO_PARENT
            if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
            if a[:2]==('status','--porcelain'):return ''
            if a==('hash-object','research/active_recovery/terrain_recovery.py'):return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
            raise AssertionError(a)
        orig_co=b.subprocess.check_output
        def _fake_co(cmd,**kw):
            if isinstance(cmd,(list,tuple)) and 'rev-parse' in cmd and b.HUMANUP_COMMIT+'^{commit}' in cmd:
                return (b.HUMANUP_COMMIT+'\n').encode()
            return orig_co(cmd,**kw)
        buf=io.StringIO()
        with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
             mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
             mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
             mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
             mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
             mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
             mock.patch.object(b,'humanup_m1_hf5_u352_ref',side_effect=lambda *a,**kw:(dry,{},{},[]) if kw.get('load_arrays') else dry), \
             mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
             mock.patch.object(b.rt,'git',side_effect=_fake_git), \
             mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
             mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                 'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                 'XLA_PYTHON_CLIENT_ALLOCATOR':'default','IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
             mock.patch('sys.stdout',buf):
            ext_args=['r3','r2','.','r5','p1','p2','fin',str(u352_p),b.HUMANUP_M1_HF5_U352_SHA]
            b.humanup_m1_stage1_hf5_ppo(ext_args,mode='extend-plan')
            ep=json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertEqual(ep['mode'],'P1_STAGE1_HF5_U353_U384_STAGE1_LIFTOFF')
            self.assertEqual(ep['budget']['start_unroll'],352)
            self.assertEqual(ep['budget']['max_unrolls'],384)
            self.assertEqual(ep['budget']['run_max_unrolls'],32)
            self.assertEqual(ep['budget']['run_max_new_transitions'],8388608)
            self.assertEqual(ep['budget']['run_max_new_ppo_updates'],640)
            self.assertEqual(ep['budget']['run_max_new_history_updates'],40)
            self.assertEqual(ep['budget']['durable_checkpoints_unrolls'],[360,368,376,384])
            self.assertEqual(ep['resource_contract']['watchdog_s'],18000)
            for retired in ('low_head_penalty_treatment','whole_body_reward_treatment',
                            'u160_transfer_treatment','u176_coord_height_treatment','loaded_lift_potential_treatment'):
                self.assertNotIn(retired,ep)
            self.assertEqual(ep['stage1_liftoff_treatment']['critic_warmup_unrolls'],4)
            self.assertEqual(ep['stage1_liftoff_treatment']['std_bounds'],[0.15,0.65])
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_HF5_U352_PLAN],mode='extend-run')
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_HF5_U358_HOLD_PLAN],mode='extend-run')

    def test_u370_hold_parent_overnight_per_stratum_gae_retry_and_dual_eval(self):
        import hashlib,io,json,subprocess,sys,tarfile,tempfile,time
        from unittest import mock
        if os.name=='nt':
            _p_w=mock.patch.object(b.rt,'write',lambda path,raw:Path(path).write_bytes(raw))
            _p_w.start();self.addCleanup(_p_w.stop)
        # (1) Per-stratum GAE advantage normalization decouples cross-stratum Critic baseline lag
        rng=np.random.default_rng(370482)
        T,N=8,20
        fm=np.zeros((T,N),bool);fm[:,:16]=True  # 16 fallen, 4 standing
        rew=rng.normal(0.0,0.05,(T,N)).astype(np.float32)
        # Inject systematic negative TD error on fallen (-0.30) while standing is well-calibrated (0.0)
        rew[:,:16]-=np.float32(0.30)
        val=rng.normal(0.5,0.1,(T,N)).astype(np.float32)
        nval=val.copy()
        done=np.zeros((T,N),bool);tout=np.zeros((T,N),bool);valid=np.ones((T,N),bool)
        ret_g,norm_g,raw_g=b.rt.humanup_m1_gae(np,rew,val,nval,done,tout,valid)
        ret_s,norm_s,raw_s=b.rt.humanup_m1_gae(np,rew,val,nval,done,tout,valid,fallen_mask=fm)
        np.testing.assert_allclose(ret_g,ret_s,atol=1e-6)
        np.testing.assert_allclose(raw_g,raw_s,atol=1e-6)
        self.assertEqual(norm_s.dtype,np.float32)
        # Global normalization shifts standing mean advantage strongly positive (> +1.0)
        self.assertGreater(float(np.mean(norm_g[~fm])),1.0)
        # Per-stratum normalization centers BOTH fallen and standing independently at 0.0 with unit std
        self.assertAlmostEqual(float(np.mean(norm_s[fm])),0.0,places=5)
        self.assertAlmostEqual(float(np.mean(norm_s[~fm])),0.0,places=5)
        self.assertAlmostEqual(float(np.std(norm_s[fm],ddof=1)),1.0,places=3)
        self.assertAlmostEqual(float(np.std(norm_s[~fm],ddof=1)),1.0,places=3)

        # (2) Bounded exact-negative retry eligibility (positive U371 witness + fail-closed negatives)
        base_u_sum=dict(technical_fault=False,row_conservation_violations=dict(cat_a_tech_fault=0,reward_value_conservation_bad=0))
        u371_reval=dict(
            ok=False,overflow_any=False,global_overflow=False,local_overflow=False,step_overflow=False,
            reasons=['slot0:other_self:exact_negative'],unresolved_count=1,
            events=[dict(
                slot=0,category='other_self',classification='UNRESOLVED_REJECTED',reason='exact_negative',
                lane_id=1972,stratum='fallen',local_ctrl=10,global_ctrl=11850,substep=8,
                geom0_name='m1_right_ankle_roll_link_0',geom1_name='m1_right_shoulder_roll_link_0',
                dist_m=-0.015954,rel_vn_mps=0.753566,
                exact_rows=[
                    dict(row_idx=462,exact_float=-2.5207469278143435e-5,tau32=5e-4),
                    dict(row_idx=463,exact_float=330.7665,tau32=5e-4)])])
        ok_r,inf_r=b.humanup_m1_hf5_is_retryable_exact_negative(
            u371_reval,base_u_sum,attempt_idx=0,max_per_unroll=2,total_retries_used=0,max_per_run=6)
        self.assertTrue(ok_r,msg=inf_r)
        self.assertAlmostEqual(inf_r['min_exact_float'],-2.5207469278143435e-5,places=10)
        # Negative 2a: per-unroll cap (attempt_idx == 2)
        ok_c1,inf_c1=b.humanup_m1_hf5_is_retryable_exact_negative(
            u371_reval,base_u_sum,attempt_idx=2,max_per_unroll=2,total_retries_used=2,max_per_run=6)
        self.assertFalse(ok_c1);self.assertEqual(inf_c1['block_reason'],'per_unroll_retry_cap_reached')
        # Negative 2b: per-run cap (total_retries_used == 6)
        ok_c2,inf_c2=b.humanup_m1_hf5_is_retryable_exact_negative(
            u371_reval,base_u_sum,attempt_idx=0,max_per_unroll=2,total_retries_used=6,max_per_run=6)
        self.assertFalse(ok_c2);self.assertEqual(inf_c2['block_reason'],'per_run_retry_cap_reached')
        # Negative 2c: |exact_float| > tau32 MUST fail closed!
        big_neg=json.loads(json.dumps(u371_reval))
        big_neg['events'][0]['exact_rows'][0]['exact_float']=-6e-4
        ok_bn,inf_bn=b.humanup_m1_hf5_is_retryable_exact_negative(
            big_neg,base_u_sum,attempt_idx=0,max_per_unroll=2,total_retries_used=0,max_per_run=6)
        self.assertFalse(ok_bn);self.assertEqual(inf_bn['block_reason'],'exact_negative_exceeds_tau')
        # Negative 2d: Cat A technical fault or ledger overflow MUST fail closed!
        ok_ca,inf_ca=b.humanup_m1_hf5_is_retryable_exact_negative(
            u371_reval,{**base_u_sum,'technical_fault':True},attempt_idx=0,max_per_unroll=2,total_retries_used=0,max_per_run=6)
        self.assertFalse(ok_ca);self.assertEqual(inf_ca['block_reason'],'cat_a_technical_fault_present')
        ok_ov,inf_ov=b.humanup_m1_hf5_is_retryable_exact_negative(
            {**u371_reval,'overflow_any':True},base_u_sum,attempt_idx=0,max_per_unroll=2,total_retries_used=0,max_per_run=6)
        self.assertFalse(ok_ov);self.assertEqual(inf_ov['block_reason'],'provisional_ledger_overflow')

        # (3) Best checkpoint scoring (rejects inverted U475 headstand!), atomic publish/cleanup, and dual eval comparison
        u_inv=dict(unroll=471,
            fallen=dict(mean_root_z=0.315,max_root_z=0.371,mean_head_z=0.014,mean_up=-0.931,up_065_rate=0.002,
                        bilat_rate=0.0001,max_bilat_dwell=1,rew_nonterm_mean=0.012),
            standing=dict(up_090_rate=0.78))
        u_low=dict(unroll=371,
            fallen=dict(mean_root_z=0.178,max_root_z=0.404,mean_head_z=0.361,mean_up=0.609,up_065_rate=0.746,
                        bilat_rate=0.025,max_bilat_dwell=3,rew_nonterm_mean=-0.047),
            standing=dict(up_090_rate=0.62))
        u_high=dict(unroll=390,
            fallen=dict(mean_root_z=0.295,max_root_z=0.680,mean_head_z=0.580,mean_up=0.660,up_065_rate=0.810,
                        bilat_rate=0.180,max_bilat_dwell=19,rew_nonterm_mean=0.085),
            standing=dict(up_090_rate=0.64))
        sc_inv=b.humanup_m1_hf5_stage1_best_unroll_score(u_inv)
        sc_lo=b.humanup_m1_hf5_stage1_best_unroll_score(u_low)
        sc_hi=b.humanup_m1_hf5_stage1_best_unroll_score(u_high)
        self.assertLess(sc_inv['score'],-0.5)
        self.assertLess(sc_inv['score'],sc_lo['score'])
        self.assertGreater(sc_hi['score'],sc_lo['score'])
        with tempfile.TemporaryDirectory() as td:
            td_p=Path(td)
            def _sv(fn):
                return b.humanup_m1_save_checkpoint(td_p,fn,dict(x=np.array([1.0],np.float32)))
            b1=b.humanup_m1_hf5_publish_best_pair(
                td_p,u1=371,ctrl=371*32,trans=371*262144,score_rec=sc_lo,
                save_learner_fn=_sv,save_collector_fn=_sv,meta_dict=dict(param_sha256='1'*64))
            self.assertTrue((td_p/b1['file']).is_file() and (td_p/'cp_best_receipt.json').is_file())
            b2=b.humanup_m1_hf5_publish_best_pair(
                td_p,u1=390,ctrl=390*32,trans=390*262144,score_rec=sc_hi,
                save_learner_fn=_sv,save_collector_fn=_sv,meta_dict=dict(param_sha256='2'*64),prev_best=b1)
            self.assertFalse((td_p/b1['file']).exists())
            self.assertTrue((td_p/b2['file']).is_file())
            self.assertEqual(json.loads((td_p/'cp_best_receipt.json').read_bytes())['unroll'],390)

        def _fake_eval_rep(getups,pk_rz,bilat_eps,s_surv,*,pk_hz=0.65,fin_up=0.72):
            sec=dict(
                episodes=[dict(stratum='fallen',nf_max_head_z=pk_hz,final_up=fin_up)],
                fallen_det=dict(unsupported_fallen_to_standing=bool(getups>0),nf_max_root_z=pk_rz),
                fallen_stoch=dict(unsupported_getup_count=int(getups),nf_mean_max_root_z=pk_rz,
                                  nf_max_root_z=pk_rz+0.05,bilateral_episode_count=int(bilat_eps),
                                  mean_max_bilateral_dwell=float(bilat_eps)),
                standing_det=dict(survival_controls=500),
                standing_stoch=dict(mean_survival=float(s_surv)),
                decision_gates=dict(any_technical_fault=False,first_actual_getup_met=bool(getups>0)))
            return dict(privileged=sec,history=sec)
        cmp_d=b.humanup_m1_hf5_compare_dual_evals(
            _fake_eval_rep(2,0.52,10,410.0),_fake_eval_rep(0,0.34,4,405.0),
            best_unroll=390,final_unroll=420,best_param_sha='2'*64,final_param_sha='3'*64)
        self.assertEqual(cmp_d['recommended_continuation_parent'],'best_training_checkpoint')
        # Upright policy with lower root_z MUST beat inverted headstand policy with higher root_z!
        cmp_inv=b.humanup_m1_hf5_compare_dual_evals(
            _fake_eval_rep(0,0.28,3,415.0,pk_hz=0.52,fin_up=0.62),
            _fake_eval_rep(0,0.34,0,460.0,pk_hz=0.22,fin_up=-0.94),
            best_unroll=382,final_unroll=475,best_param_sha='4'*64,final_param_sha='5'*64)
        self.assertEqual(cmp_inv['recommended_continuation_parent'],'best_training_checkpoint')

        # (4) Real cmQhXsXX U370 HOLD archive authentication + dry --extend-plan + launcher cap==482 check
        cands=[os.environ.get('IARL_HUMANUP_M1_HF5_U370_ARCHIVE',''),
               str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_cmQhXsXX.tar.gz'),
               str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_cmQhXsXX.tar.gz')]
        u370_p=next((Path(p) for p in cands if p and Path(p).is_file()),None)
        if u370_p is None:
            self.skipTest('Exact U370 archive (cmQhXsXX) unavailable')
        args=(u370_p,b.HUMANUP_M1_HF5_U370_HOLD_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
              b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
        dry=b.humanup_m1_hf5_u370_hold_ref(*args)
        live,lrn,col,hist=b.humanup_m1_hf5_u370_hold_ref(*args,load_arrays=True)
        self.assertEqual(dry,live)
        self.assertEqual([h['unroll'] for h in hist],[1,369,370])
        self.assertEqual((int(lrn['unroll']),int(col['control_counter']),int(lrn['ppo_opt__step']),
                          int(lrn['hist_opt__step']),int(dry['state']['standing_lanes'])),
                         (370,11840,7400,380,1638))
        self.assertEqual(dry['parent_accounting']['parent_physical_dispatched_controls'],97255424)
        self.assertEqual(dry['parent_accounting']['parent_physical_actual_substeps'],1944626726)
        del lrn,col
        with self.assertRaisesRegex(RuntimeError,'M1_HF5_U370_HOLD_PIN'):
            b.humanup_m1_hf5_u370_hold_ref(u370_p,'0'*64,*args[2:])

        # Reject extend-check on U370
        with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U370_RUN_ONLY'):
                b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U370_HOLD_SHA,'unused'],mode='extend-check')

        # Dry --extend-plan for U370->U418 fixed block (default) AND U370->U482 overnight + launcher checks
        dl_epoch=int(time.time())+28800
        fake_src=dict(a=1,fallen_reset=dict(q=[0.]),status='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED')
        fake_r5_plan=dict(native=dict(jax='0.4.35',mujoco='3.2.7',mjx='3.2.7'))
        fake_boot_rec=dict(
            historical_bootstrap_sha256='f'*64,expected_historical_bootstrap_sha256='f'*64,
            verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
            historical_projection_env_override=dict(XLA_PYTHON_CLIENT_PREALLOCATE='false',
                stripped_extend_vars=['XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_MEM_FRACTION']),
            active_process_allocator_env=dict(XLA_PYTHON_CLIENT_PREALLOCATE='true',
                XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',XLA_PYTHON_CLIENT_ALLOCATOR='default'),
            parent_env_mutated=False,native_imported_in_verifier=False)
        def _fake_git(*a):
            if a==('rev-parse','HEAD'):return b.HUMANUP_M1_S1_HF5_PPO_PARENT
            if a==('symbolic-ref','--short','HEAD'):return b.rt.BRANCH
            if a[:2]==('status','--porcelain'):return ''
            if a==('hash-object','research/active_recovery/terrain_recovery.py'):return b.HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB
            raise AssertionError(a)
        orig_co=b.subprocess.check_output
        def _fake_co(cmd,**kw):
            if isinstance(cmd,(list,tuple)) and 'rev-parse' in cmd and b.HUMANUP_COMMIT+'^{commit}' in cmd:
                return (b.HUMANUP_COMMIT+'\n').encode()
            return orig_co(cmd,**kw)
        buf418=io.StringIO()
        with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
             mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
             mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
             mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
             mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
             mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
             mock.patch.object(b,'humanup_m1_hf5_u370_hold_ref',side_effect=lambda *a,**kw:(dry,{},{},[]) if kw.get('load_arrays') else dry), \
             mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
             mock.patch.object(b.rt,'git',side_effect=_fake_git), \
             mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
             mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                 'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                 'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                 'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
             mock.patch('sys.stdout',buf418):
            ext_args=['r3','r2','.','r5','p1','p2','fin',str(u370_p),b.HUMANUP_M1_HF5_U370_HOLD_SHA]
            b.humanup_m1_stage1_hf5_ppo(ext_args,mode='extend-plan')
            ep418=json.loads(buf418.getvalue().strip().splitlines()[-1])
            self.assertEqual(ep418['mode'],'P1_STAGE1_HF5_U371_U418_UPRIGHT_STAGE1_LIFTOFF')
            self.assertEqual(ep418['budget']['start_unroll'],370)
            self.assertEqual(ep418['budget']['max_unrolls'],418)
            self.assertEqual(ep418['budget']['run_max_unrolls'],48)
            self.assertEqual(ep418['budget']['durable_checkpoints_unrolls'],[386,402,418])
            self.assertNotIn('overnight_contract',ep418)
            self.assertEqual(ep418['resource_contract']['watchdog_s'],21600)
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_HF5_U475_CONSUMED_PLAN],mode='extend-run')

        buf=io.StringIO()
        with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
             mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
             mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
             mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
             mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
             mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
             mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
             mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
             mock.patch.object(b,'humanup_m1_hf5_u370_hold_ref',side_effect=lambda *a,**kw:(dry,{},{},[]) if kw.get('load_arrays') else dry), \
             mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
             mock.patch.object(b.rt,'git',side_effect=_fake_git), \
             mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
             mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                 'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                 'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                 'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':str(dl_epoch)}), \
             mock.patch('sys.stdout',buf):
            ext_args=['r3','r2','.','r5','p1','p2','fin',str(u370_p),b.HUMANUP_M1_HF5_U370_HOLD_SHA]
            b.humanup_m1_stage1_hf5_ppo(ext_args,mode='extend-plan')
            ep=json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertEqual(ep['mode'],'P1_STAGE1_HF5_U371_U482_OVERNIGHT_UPRIGHT_STAGE1_LIFTOFF')
            self.assertEqual(ep['budget']['start_unroll'],370)
            self.assertEqual(ep['budget']['max_unrolls'],482)
            self.assertEqual(ep['budget']['run_max_unrolls'],112)
            self.assertEqual(ep['budget']['durable_checkpoints_unrolls'],[386,402,418,434,450,466,482])
            self.assertEqual(ep['overnight_contract']['finish_reserve_s'],900)
            self.assertEqual(ep['stage1_liftoff_treatment']['critic_warmup_unrolls'],0)
            self.assertEqual(ep['stage1_liftoff_treatment']['lr_reset'],1e-4)
            self.assertTrue(ep['stage1_liftoff_treatment']['per_stratum_gae_advantage_normalization'])
            with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                b.humanup_m1_stage1_hf5_ppo(ext_args+[b.HUMANUP_M1_HF5_U370_HOLD_PLAN],mode='extend-run')

        # Verify launcher post-run Python snippet PASSES on simulated early-deadline stop (e.g. U390 < 482 with 1 retry + dual eval)
        sh_txt=(b.rt.ROOT/'research/active_recovery/iarl_v1_humanup_m1_admission.sh').read_text(encoding='utf-8')
        m_blk=sh_txt.split('     if [[ $mode == extend-run ]]; then\n       "$python" -c \'\n',1)[1].split('\n\' "$slot"',1)[0]
        with tempfile.TemporaryDirectory() as td:
            sp=Path(td)
            (sp/'plan.json').write_bytes(b.rt.canonical(ep))
            (sp/'overnight_stop.json').write_bytes(b.rt.canonical(dict(
                actual_end_unroll=390,planned_cap=482,deadline_epoch=dl_epoch,finish_reserve_s=900,remaining_s=845.0,reason='deadline_reserve')))
            (sp/'u371_stage1_liftoff_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                ok=True,unroll=371,rows=262144,optimizer_updates=0,same_training_rollout=True,
                per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                stage1_liftoff_treatment=ep['stage1_liftoff_treatment'],
                u240_b_kl_treatment=ep['u240_b_kl_treatment'],
                valid_fallen_rows=209728,valid_standing_rows=52416)))
            cps={}
            for cu in (386,390):
                lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                cf=('collector_state_resume.npz' if cu==390 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                lr_r=b.humanup_m1_save_checkpoint(sp,lf,dict(w=np.array([1.0],np.float32)))
                cr_r=b.humanup_m1_save_checkpoint(sp,cf,dict(w=np.array([2.0],np.float32)))
                cr_r['obs_oldest_old_history_saved']=True
                rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                (sp/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                cps[f'U{cu}']=rc
            bcp_rec=b.humanup_m1_hf5_publish_best_pair(
                sp,u1=388,ctrl=388*32,trans=388*262144,score_rec=sc_hi,
                save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp,fn,dict(w=np.array([3.0],np.float32))),
                save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp,fn,dict(w=np.array([4.0],np.float32))),
                meta_dict=dict(param_sha256='8'*64))
            et_r=b.humanup_m1_save_checkpoint(sp,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
            bet_r=b.humanup_m1_save_checkpoint(sp,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
            er_d=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                      eval_trajectories_receipt=et_r,best_vs_final_eval_comparison=cmp_d)
            ber_d=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                       eval_trajectories_receipt=bet_r,best_vs_final_eval_comparison=cmp_d)
            (sp/'eval_report.json').write_bytes(b.rt.canonical(er_d))
            (sp/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber_d))
            unrolls_sim=[dict(unroll=uu,critic_only_warmup=False,
                per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                action_std=dict(min=0.35,mean=0.82,max=1.0),
                ppo_metrics=dict(updates=20,kl_fallen=0.006,kl_standing=0.007,kl_fallen_max=0.010,
                    kl_standing_max=0.012,kl_control_mean=0.008,kl_control_max=0.012,
                    kl_control_above_2target_frac=0.05,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                for uu in range(371,391)]
            (sp/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls_sim)))
            (sp/'complete.json').write_bytes(b.rt.canonical(dict(
                status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=482,
                start_param_sha256=b.HUMANUP_M1_HF5_U370_HOLD_PARAM,
                completed_unrolls=390,run_completed_unrolls=20,run_collected_unrolls=21,
                run_discarded_retry_unrolls=1,unroll_retry_ledger=[dict(unroll=375)],
                committed_ppo_trained_rows=390*262144,committed_ppo_updates=390*20,
                committed_history_updates=((390+19)//20)*20,rma_counter=390+(390+19)//20,
                normalizer_updates=1+390*32,checkpoints=cps,
                best_checkpoint=bcp_rec,best_vs_final_eval_comparison=cmp_d)))
            r_sim=subprocess.run([sys.executable,'-',str(sp)],input=m_blk,capture_output=True,text=True)
            self.assertEqual(r_sim.returncode,0,msg=r_sim.stderr)

        # Also verify launcher post-run Python snippet PASSES on fixed 48-unroll block cap==418!
        with tempfile.TemporaryDirectory() as td418:
            sp4=Path(td418)
            (sp4/'plan.json').write_bytes(b.rt.canonical(ep418))
            (sp4/'u371_stage1_liftoff_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                ok=True,unroll=371,rows=262144,optimizer_updates=0,same_training_rollout=True,
                per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                stage1_liftoff_treatment=ep418['stage1_liftoff_treatment'],
                u240_b_kl_treatment=ep418['u240_b_kl_treatment'],
                valid_fallen_rows=209728,valid_standing_rows=52416)))
            cps4={}
            for cu in (386,402,418):
                lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                cf=('collector_state_resume.npz' if cu==418 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                lr_r=b.humanup_m1_save_checkpoint(sp4,lf,dict(w=np.array([1.0],np.float32)))
                cr_r=b.humanup_m1_save_checkpoint(sp4,cf,dict(w=np.array([2.0],np.float32)))
                cr_r['obs_oldest_old_history_saved']=True
                rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                (sp4/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                cps4[f'U{cu}']=rc
            bcp4=b.humanup_m1_hf5_publish_best_pair(
                sp4,u1=410,ctrl=410*32,trans=410*262144,score_rec=sc_hi,
                save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp4,fn,dict(w=np.array([3.0],np.float32))),
                save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp4,fn,dict(w=np.array([4.0],np.float32))),
                meta_dict=dict(param_sha256='9'*64))
            et4=b.humanup_m1_save_checkpoint(sp4,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
            bet4=b.humanup_m1_save_checkpoint(sp4,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
            er4=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                     eval_trajectories_receipt=et4,best_vs_final_eval_comparison=cmp_d)
            ber4=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                      eval_trajectories_receipt=bet4,best_vs_final_eval_comparison=cmp_d)
            (sp4/'eval_report.json').write_bytes(b.rt.canonical(er4))
            (sp4/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber4))
            unrolls4=[dict(unroll=uu,critic_only_warmup=False,
                per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                action_std=dict(min=0.35,mean=0.82,max=1.0),
                ppo_metrics=dict(updates=20,kl_fallen=0.006,kl_standing=0.007,kl_fallen_max=0.010,
                    kl_standing_max=0.012,kl_control_mean=0.008,kl_control_max=0.012,
                    kl_control_above_2target_frac=0.05,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                for uu in range(371,419)]
            (sp4/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls4)))
            (sp4/'complete.json').write_bytes(b.rt.canonical(dict(
                status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=418,
                start_param_sha256=b.HUMANUP_M1_HF5_U370_HOLD_PARAM,
                completed_unrolls=418,run_completed_unrolls=48,run_collected_unrolls=48,
                run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                committed_ppo_trained_rows=418*262144,committed_ppo_updates=418*20,
                committed_history_updates=((418+19)//20)*20,rma_counter=418+(418+19)//20,
                normalizer_updates=1+418*32,checkpoints=cps4,
                best_checkpoint=bcp4,best_vs_final_eval_comparison=cmp_d)))
            r_sim4=subprocess.run([sys.executable,'-',str(sp4)],input=m_blk,capture_output=True,text=True)
            self.assertEqual(r_sim4.returncode,0,msg=r_sim4.stderr)

        # (5) Real DOy2YsZX BEST_U382 archive authentication + dry --extend-plan U382->U430 & U382->U494 + launcher cap==430 check!
        cands382=[os.environ.get('IARL_HUMANUP_M1_HF5_U382_ARCHIVE',''),
                  str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_DOy2YsZX.tar.gz'),
                  str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_DOy2YsZX.tar.gz')]
        u382_p=next((Path(p) for p in cands382 if p and Path(p).is_file()),None)
        if u382_p is not None:
            args382=(u382_p,b.HUMANUP_M1_HF5_U418_DOY2_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                     b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            dry382=b.humanup_m1_hf5_u382_best_ref(*args382)
            live382,lrn382,col382,hist382=b.humanup_m1_hf5_u382_best_ref(*args382,load_arrays=True)
            self.assertEqual(dry382,live382)
            self.assertEqual([h['unroll'] for h in hist382],[1,381,382])
            self.assertEqual((int(lrn382['unroll']),int(col382['control_counter']),int(lrn382['ppo_opt__step']),
                              int(lrn382['hist_opt__step']),int(dry382['state']['standing_lanes'])),
                             (382,12224,7640,400,1638))
            self.assertEqual(dry382['param_sha256'],b.HUMANUP_M1_HF5_U382_BEST_PARAM)
            self.assertEqual(dry382['parent_accounting']['parent_physical_dispatched_controls'],100401152)
            self.assertEqual(dry382['parent_accounting']['parent_physical_actual_substeps'],2007525246)
            del lrn382,col382
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U382_BEST_PIN'):
                b.humanup_m1_hf5_u382_best_ref(u382_p,'0'*64,*args382[2:])
            with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_U382_RUN_ONLY'):
                    b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U418_DOY2_SHA,'unused'],mode='extend-check')

            # Verify launcher post-run snippet ALSO passes on the real completed DOy2YsZX slot (cap==418)!
            with tempfile.TemporaryDirectory() as td_real418:
                slot_doy2='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U418_DOY2_PLAN
                sd_real=Path(td_real418)/slot_doy2;sd_real.mkdir()
                with tarfile.open(u382_p,'r:gz') as tf:
                    for m in tf:
                        if m.isfile() and m.name.startswith(slot_doy2+'/'):
                            (sd_real/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                r_doy2=subprocess.run([sys.executable,'-',str(sd_real)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_doy2.returncode,0,msg=r_doy2.stderr)

            # Dry --extend-plan for U382->U430 (default 48 unrolls) + simulated launcher cap==430 check
            buf430=io.StringIO()
            with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
                 mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
                 mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
                 mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
                 mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
                 mock.patch.object(b,'humanup_m1_hf5_u382_best_ref',side_effect=lambda *a,**kw:(dry382,{},{},[]) if kw.get('load_arrays') else dry382), \
                 mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
                 mock.patch.object(b.rt,'git',side_effect=_fake_git), \
                 mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                     'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                     'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                     'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
                 mock.patch('sys.stdout',buf430):
                ext382=['r3','r2','.','r5','p1','p2','fin',str(u382_p),b.HUMANUP_M1_HF5_U418_DOY2_SHA]
                b.humanup_m1_stage1_hf5_ppo(ext382,mode='extend-plan')
                ep430=json.loads(buf430.getvalue().strip().splitlines()[-1])
                self.assertEqual(ep430['mode'],'P1_STAGE1_HF5_U383_U430_UPRIGHT_STAGE1_LIFTOFF')
                self.assertEqual(ep430['budget']['start_unroll'],382)
                self.assertEqual(ep430['budget']['max_unrolls'],430)
                self.assertEqual(ep430['budget']['run_max_unrolls'],48)
                self.assertEqual(ep430['budget']['durable_checkpoints_unrolls'],[398,414,430])
                self.assertEqual(ep430['stage1_liftoff_treatment']['std_bounds'],[0.15,0.65])
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext382+[b.HUMANUP_M1_HF5_U418_DOY2_PLAN],mode='extend-run')

            with tempfile.TemporaryDirectory() as td430:
                sp5=Path(td430)
                (sp5/'plan.json').write_bytes(b.rt.canonical(ep430))
                (sp5/'u383_stage1_liftoff_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                    ok=True,unroll=383,rows=262144,optimizer_updates=0,same_training_rollout=True,
                    per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                    stage1_liftoff_treatment=ep430['stage1_liftoff_treatment'],
                    u240_b_kl_treatment=ep430['u240_b_kl_treatment'],
                    valid_fallen_rows=209728,valid_standing_rows=52416)))
                cps5={}
                for cu in (398,414,430):
                    lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                    cf=('collector_state_resume.npz' if cu==430 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                    lr_r=b.humanup_m1_save_checkpoint(sp5,lf,dict(w=np.array([1.0],np.float32)))
                    cr_r=b.humanup_m1_save_checkpoint(sp5,cf,dict(w=np.array([2.0],np.float32)))
                    cr_r['obs_oldest_old_history_saved']=True
                    rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                    (sp5/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                    cps5[f'U{cu}']=rc
                bcp5=b.humanup_m1_hf5_publish_best_pair(
                    sp5,u1=422,ctrl=422*32,trans=422*262144,score_rec=sc_hi,
                    save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp5,fn,dict(w=np.array([3.0],np.float32))),
                    save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp5,fn,dict(w=np.array([4.0],np.float32))),
                    meta_dict=dict(param_sha256='a'*64))
                et5=b.humanup_m1_save_checkpoint(sp5,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
                bet5=b.humanup_m1_save_checkpoint(sp5,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
                er5=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                         eval_trajectories_receipt=et5,best_vs_final_eval_comparison=cmp_d)
                ber5=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                          eval_trajectories_receipt=bet5,best_vs_final_eval_comparison=cmp_d)
                (sp5/'eval_report.json').write_bytes(b.rt.canonical(er5))
                (sp5/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber5))
                unrolls5=[dict(unroll=uu,critic_only_warmup=False,
                    per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                    action_std=dict(min=0.35,mean=0.58,max=0.65),
                    ppo_metrics=dict(updates=20,kl_fallen=0.006,kl_standing=0.007,kl_fallen_max=0.010,
                        kl_standing_max=0.012,kl_control_mean=0.008,kl_control_max=0.012,
                        kl_control_above_2target_frac=0.05,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                    for uu in range(383,431)]
                (sp5/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls5)))
                (sp5/'complete.json').write_bytes(b.rt.canonical(dict(
                    status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=430,
                    start_param_sha256=b.HUMANUP_M1_HF5_U382_BEST_PARAM,
                    completed_unrolls=430,run_completed_unrolls=48,run_collected_unrolls=48,
                    run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                    committed_ppo_trained_rows=430*262144,committed_ppo_updates=430*20,
                    committed_history_updates=((430+19)//20)*20,rma_counter=430+(430+19)//20,
                    normalizer_updates=1+430*32,checkpoints=cps5,
                    best_checkpoint=bcp5,best_vs_final_eval_comparison=cmp_d)))
                r_sim5=subprocess.run([sys.executable,'-',str(sp5)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_sim5.returncode,0,msg=r_sim5.stderr)

        # (6) Real sLnz2FwZ BEST_U425 archive authentication + dry --extend-plan U425->U473 + launcher cap==430 & cap==473 checks!
        cands425=[os.environ.get('IARL_HUMANUP_M1_HF5_U425_ARCHIVE',''),
                  str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_sLnz2FwZ.tar.gz'),
                  str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_sLnz2FwZ.tar.gz')]
        u425_p=next((Path(p) for p in cands425 if p and Path(p).is_file()),None)
        if u425_p is not None:
            args425=(u425_p,b.HUMANUP_M1_HF5_U430_SLNZ_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                     b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            dry425=b.humanup_m1_hf5_u425_best_ref(*args425)
            live425,lrn425,col425,hist425=b.humanup_m1_hf5_u425_best_ref(*args425,load_arrays=True)
            self.assertEqual(dry425,live425)
            self.assertEqual([h['unroll'] for h in hist425],[1,424,425])
            self.assertEqual((int(lrn425['unroll']),int(col425['control_counter']),int(lrn425['ppo_opt__step']),
                              int(lrn425['hist_opt__step']),int(dry425['state']['standing_lanes'])),
                             (425,13600,8500,440,1638))
            self.assertEqual(dry425['param_sha256'],b.HUMANUP_M1_HF5_U425_BEST_PARAM)
            self.assertEqual(dry425['parent_accounting']['parent_physical_dispatched_controls'],111673344)
            self.assertEqual(dry425['parent_accounting']['parent_physical_actual_substeps'],2232941805)
            del lrn425,col425
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U425_BEST_PIN'):
                b.humanup_m1_hf5_u425_best_ref(u425_p,'0'*64,*args425[2:])
            with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_U425_RUN_ONLY'):
                    b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U430_SLNZ_SHA,'unused'],mode='extend-check')

            # Verify launcher post-run snippet ALSO passes on the real completed sLnz2FwZ slot (cap==430)!
            with tempfile.TemporaryDirectory() as td_real430:
                slot_slnz='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U430_SLNZ_PLAN
                sd_real430=Path(td_real430)/slot_slnz;sd_real430.mkdir()
                with tarfile.open(u425_p,'r:gz') as tf:
                    for m in tf:
                        if m.isfile() and m.name.startswith(slot_slnz+'/'):
                            (sd_real430/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                r_slnz=subprocess.run([sys.executable,'-',str(sd_real430)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_slnz.returncode,0,msg=r_slnz.stderr)

            # Dry --extend-plan for U425->U473 (default 48 unrolls) + simulated launcher cap==473 check
            buf473=io.StringIO()
            with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
                 mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
                 mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
                 mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
                 mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
                 mock.patch.object(b,'humanup_m1_hf5_u425_best_ref',side_effect=lambda *a,**kw:(dry425,{},{},[]) if kw.get('load_arrays') else dry425), \
                 mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
                 mock.patch.object(b.rt,'git',side_effect=_fake_git), \
                 mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                     'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                     'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                     'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
                 mock.patch('sys.stdout',buf473):
                ext425=['r3','r2','.','r5','p1','p2','fin',str(u425_p),b.HUMANUP_M1_HF5_U430_SLNZ_SHA]
                b.humanup_m1_stage1_hf5_ppo(ext425,mode='extend-plan')
                ep473=json.loads(buf473.getvalue().strip().splitlines()[-1])
                self.assertEqual(ep473['mode'],'P1_STAGE1_HF5_U426_U473_UPRIGHT_STAGE1_LIFTOFF')
                self.assertEqual(ep473['budget']['start_unroll'],425)
                self.assertEqual(ep473['budget']['max_unrolls'],473)
                self.assertEqual(ep473['budget']['run_max_unrolls'],48)
                self.assertEqual(ep473['budget']['durable_checkpoints_unrolls'],[441,457,473])
                self.assertEqual(ep473['stage1_liftoff_treatment']['std_bounds'],[0.15,0.65])
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext425+[b.HUMANUP_M1_HF5_U430_SLNZ_PLAN],mode='extend-run')

            with tempfile.TemporaryDirectory() as td473:
                sp6=Path(td473)
                (sp6/'plan.json').write_bytes(b.rt.canonical(ep473))
                (sp6/'u426_stage1_liftoff_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                    ok=True,unroll=426,rows=262144,optimizer_updates=0,same_training_rollout=True,
                    per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                    stage1_liftoff_treatment=ep473['stage1_liftoff_treatment'],
                    u240_b_kl_treatment=ep473['u240_b_kl_treatment'],
                    valid_fallen_rows=209728,valid_standing_rows=52416)))
                cps6={}
                for cu in (441,457,473):
                    lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                    cf=('collector_state_resume.npz' if cu==473 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                    lr_r=b.humanup_m1_save_checkpoint(sp6,lf,dict(w=np.array([1.0],np.float32)))
                    cr_r=b.humanup_m1_save_checkpoint(sp6,cf,dict(w=np.array([2.0],np.float32)))
                    cr_r['obs_oldest_old_history_saved']=True
                    rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                    (sp6/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                    cps6[f'U{cu}']=rc
                bcp6=b.humanup_m1_hf5_publish_best_pair(
                    sp6,u1=465,ctrl=465*32,trans=465*262144,score_rec=sc_hi,
                    save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp6,fn,dict(w=np.array([3.0],np.float32))),
                    save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp6,fn,dict(w=np.array([4.0],np.float32))),
                    meta_dict=dict(param_sha256='b'*64))
                et6=b.humanup_m1_save_checkpoint(sp6,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
                bet6=b.humanup_m1_save_checkpoint(sp6,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
                er6=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                         eval_trajectories_receipt=et6,best_vs_final_eval_comparison=cmp_d)
                ber6=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                          eval_trajectories_receipt=bet6,best_vs_final_eval_comparison=cmp_d)
                (sp6/'eval_report.json').write_bytes(b.rt.canonical(er6))
                (sp6/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber6))
                unrolls6=[dict(unroll=uu,critic_only_warmup=False,
                    per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                    action_std=dict(min=0.35,mean=0.58,max=0.65),
                    ppo_metrics=dict(updates=20,kl_fallen=0.006,kl_standing=0.007,kl_fallen_max=0.010,
                        kl_standing_max=0.012,kl_control_mean=0.008,kl_control_max=0.012,
                        kl_control_above_2target_frac=0.05,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                    for uu in range(426,474)]
                (sp6/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls6)))
                (sp6/'complete.json').write_bytes(b.rt.canonical(dict(
                    status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=473,
                    start_param_sha256=b.HUMANUP_M1_HF5_U425_BEST_PARAM,
                    completed_unrolls=473,run_completed_unrolls=48,run_collected_unrolls=48,
                    run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                    committed_ppo_trained_rows=473*262144,committed_ppo_updates=473*20,
                    committed_history_updates=((473+19)//20)*20,rma_counter=473+(473+19)//20,
                    normalizer_updates=1+473*32,checkpoints=cps6,
                    best_checkpoint=bcp6,best_vs_final_eval_comparison=cmp_d)))
                r_sim6=subprocess.run([sys.executable,'-',str(sp6)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_sim6.returncode,0,msg=r_sim6.stderr)

        # (7) Stable-getup early-stop helper + real OSJTOh86 FINAL_U430 auth + dry --extend-plan U430->U574 overnight + launcher cap==574 early-stop check!
        ok_sg,chk_sg=b.humanup_m1_hf5_stable_getup_check(dict(
            technical_fault=False,
            fallen=dict(mean_root_z=0.58,mean_head_z=1.05,up_090_rate=0.55,bilat_rate=0.45,unroll_survive_all_steps_rate=0.99),
            standing=dict(up_090_rate=0.97)))
        self.assertTrue(ok_sg and all(chk_sg.values()))
        bad_sg,_=b.humanup_m1_hf5_stable_getup_check(dict(
            technical_fault=False,
            fallen=dict(mean_root_z=0.20,mean_head_z=0.46,up_090_rate=0.07,bilat_rate=0.02,unroll_survive_all_steps_rate=0.99),
            standing=dict(up_090_rate=0.97)))
        self.assertFalse(bad_sg)

        cands430=[os.environ.get('IARL_HUMANUP_M1_HF5_U430_ARCHIVE',''),
                  str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_OSJTOh86.tar.gz'),
                  str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_OSJTOh86.tar.gz')]
        u430_p=next((Path(p) for p in cands430 if p and Path(p).is_file()),None)
        if u430_p is not None:
            args430=(u430_p,b.HUMANUP_M1_HF5_U430_OSJ_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                     b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            dry430=b.humanup_m1_hf5_u430_osj_ref(*args430)
            live430,lrn430,col430,hist430=b.humanup_m1_hf5_u430_osj_ref(*args430,load_arrays=True)
            self.assertEqual(dry430,live430)
            self.assertEqual([h['unroll'] for h in hist430],[1,429,430])
            self.assertEqual((int(lrn430['unroll']),int(col430['control_counter']),int(lrn430['ppo_opt__step']),
                              int(lrn430['hist_opt__step']),int(dry430['state']['standing_lanes'])),
                             (430,13760,8600,440,1638))
            self.assertEqual(dry430['param_sha256'],b.HUMANUP_M1_HF5_U430_OSJ_PARAM)
            self.assertEqual(dry430['parent_accounting']['parent_physical_dispatched_controls'],112984064)
            self.assertEqual(dry430['parent_accounting']['parent_physical_actual_substeps'],2259138351)
            del lrn430,col430
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U430_OSJ_PIN'):
                b.humanup_m1_hf5_u430_osj_ref(u430_p,'0'*64,*args430[2:])

            buf574=io.StringIO()
            dl574=str(int(time.time()+40000))
            with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
                 mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
                 mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
                 mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
                 mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
                 mock.patch.object(b,'humanup_m1_hf5_u430_osj_ref',side_effect=lambda *a,**kw:(dry430,{},{},[]) if kw.get('load_arrays') else dry430), \
                 mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
                 mock.patch.object(b.rt,'git',side_effect=_fake_git), \
                 mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                     'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                     'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                     'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':dl574}), \
                 mock.patch('sys.stdout',buf574):
                ext430=['r3','r2','.','r5','p1','p2','fin',str(u430_p),b.HUMANUP_M1_HF5_U430_OSJ_SHA]
                b.humanup_m1_stage1_hf5_ppo(ext430,mode='extend-plan')
                ep574=json.loads(buf574.getvalue().strip().splitlines()[-1])
                self.assertEqual(ep574['mode'],'P1_STAGE1_HF5_U431_U574_OVERNIGHT_UPRIGHT_STAGE1_LIFTOFF')
                self.assertEqual(ep574['budget']['start_unroll'],430)
                self.assertEqual(ep574['budget']['max_unrolls'],574)
                self.assertEqual(ep574['budget']['run_max_unrolls'],144)
                self.assertTrue(ep574['stage1_liftoff_treatment']['early_stop_on_stable_getup']['enabled'])
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext430+[b.HUMANUP_M1_HF5_U430_OSJ_PLAN],mode='extend-run')

            with tempfile.TemporaryDirectory() as td574:
                sp7=Path(td574)
                (sp7/'plan.json').write_bytes(b.rt.canonical(ep574))
                (sp7/'u431_stage1_liftoff_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                    ok=True,unroll=431,rows=262144,optimizer_updates=0,same_training_rollout=True,
                    per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                    stage1_liftoff_treatment=ep574['stage1_liftoff_treatment'],
                    u240_b_kl_treatment=ep574['u240_b_kl_treatment'],
                    valid_fallen_rows=209728,valid_standing_rows=52416)))
                (sp7/'early_stop_stable_getup.json').write_bytes(b.rt.canonical(dict(
                    actual_end_unroll=495,planned_cap=574,streak=3,reason='stable_getup_early_stop')))
                cps7={}
                for cu in (446,462,478,494,495):
                    lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                    cf=('collector_state_resume.npz' if cu==495 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                    lr_r=b.humanup_m1_save_checkpoint(sp7,lf,dict(w=np.array([1.0],np.float32)))
                    cr_r=b.humanup_m1_save_checkpoint(sp7,cf,dict(w=np.array([2.0],np.float32)))
                    cr_r['obs_oldest_old_history_saved']=True
                    rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                    (sp7/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                    cps7[f'U{cu}']=rc
                bcp7=b.humanup_m1_hf5_publish_best_pair(
                    sp7,u1=495,ctrl=495*32,trans=495*262144,score_rec=sc_hi,
                    save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp7,fn,dict(w=np.array([3.0],np.float32))),
                    save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp7,fn,dict(w=np.array([4.0],np.float32))),
                    meta_dict=dict(param_sha256='c'*64))
                et7=b.humanup_m1_save_checkpoint(sp7,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
                bet7=b.humanup_m1_save_checkpoint(sp7,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
                er7=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                         eval_trajectories_receipt=et7,best_vs_final_eval_comparison=cmp_d)
                ber7=dict(stage1_liftoff_review=dict(ok=True,stage1_liftoff=True,stage1_nosym=True),
                          eval_trajectories_receipt=bet7,best_vs_final_eval_comparison=cmp_d)
                (sp7/'eval_report.json').write_bytes(b.rt.canonical(er7))
                (sp7/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber7))
                unrolls7=[dict(unroll=uu,critic_only_warmup=False,
                    per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                    action_std=dict(min=0.35,mean=0.58,max=0.65),
                    ppo_metrics=dict(updates=20,kl_fallen=0.006,kl_standing=0.007,kl_fallen_max=0.010,
                        kl_standing_max=0.012,kl_control_mean=0.008,kl_control_max=0.012,
                        kl_control_above_2target_frac=0.05,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                    for uu in range(431,496)]
                (sp7/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls7)))
                (sp7/'complete.json').write_bytes(b.rt.canonical(dict(
                    status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=574,
                    start_param_sha256=b.HUMANUP_M1_HF5_U430_OSJ_PARAM,
                    completed_unrolls=495,run_completed_unrolls=65,run_collected_unrolls=65,
                    run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                    committed_ppo_trained_rows=495*262144,committed_ppo_updates=495*20,
                    committed_history_updates=((495+19)//20)*20,rma_counter=495+(495+19)//20,
                    normalizer_updates=1+495*32,checkpoints=cps7,
                    best_checkpoint=bcp7,best_vs_final_eval_comparison=cmp_d)))
                r_sim7=subprocess.run([sys.executable,'-',str(sp7)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_sim7.returncode,0,msg=r_sim7.stderr)

        # (8) Stage II-v2 Markov bilateral refinement reward/anti-loophole math + real yflSQFhw BEST_U571 auth + dry U571->U603 plan (32 unrolls) + launcher cap==574/603/619 checks!
        q_stand_t=np.asarray(b.tr.HUMANUP_M1_DEFAULT,np.float32)
        lim_t=np.stack([q_stand_t-1.8,q_stand_t+1.8],axis=1).astype(np.float32)
        cap_t=np.full(23,80.0,np.float32)
        q_disc_synth=np.repeat(q_stand_t[None,:],500,axis=0).astype(np.float32)
        s2_syn=b.rt.humanup_m1_hf5_build_stage2_reference_table(
            q_stand_t-0.5,q_disc_synth,0.063,np.linspace(0.08,0.788,500,dtype=np.float32),
            0.107,np.linspace(0.12,1.22,500,dtype=np.float32),q_stand_t,lim_t)
        self.assertEqual(s2_syn['q_ref'].shape,(501,23))
        self.assertAlmostEqual(s2_syn['audit']['slowdown_factor'],1.5,places=4)
        self.assertLess(s2_syn['audit']['slow_peak_joint_vel_rad_s'],s2_syn['audit']['raw_peak_joint_vel_rad_s'])
        base_zero={k:np.float32(0.01) for k in b.tr.HUMANUP_M1_WEIGHTS}
        base_zero['foot_slip']=np.float32(0.0)
        # Quiet symmetric bilateral standing at HUMANUP_M1_DEFAULT -> ~ +0.21/step & exact sum conservation
        r_st_q,d_st_q,p_st_q=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_stand_t,qd=np.zeros(23,np.float32),tau=np.zeros(23,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.zeros(23,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.7886),head_z=np.float32(1.22),up=np.float32(1.0),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(75),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        self.assertAlmostEqual(float(r_st_q),0.21,places=4)
        self.assertAlmostEqual(float(sum(base_zero.values())+d_st_q),float(r_st_q),places=6)
        self.assertAlmostEqual(float(p_st_q['bilat_balance']),1.0,places=5)
        # Time-free Markov invariance: tick=75 vs tick=250 produce IDENTICAL reward!
        r_st_q250,_,_=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_stand_t,qd=np.zeros(23,np.float32),tau=np.zeros(23,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.zeros(23,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.7886),head_z=np.float32(1.22),up=np.float32(1.0),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(250),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        self.assertAlmostEqual(float(r_st_q),float(r_st_q250),places=7)
        # Bent waist (-0.506 rad) vs straight waist -> strict straight-waist gradient!
        q_bent_t=q_stand_t.copy();q_bent_t[14]=-0.506
        r_bent,_,p_bent=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_bent_t,qd=np.zeros(23,np.float32),tau=np.zeros(23,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.zeros(23,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.774),head_z=np.float32(1.19),up=np.float32(0.98),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(250),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        self.assertGreater(float(r_st_q)-float(r_bent),0.025)
        self.assertLess(float(p_bent['waist_score']),0.25)
        # Single-foot hopping at q_stand -> loses >0.14/step vs bilateral standing!
        r_hop,_,p_hop=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_stand_t,qd=np.full(23,1.5,np.float32),tau=np.full(23,15.,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.full(23,0.4,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.095]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.774),head_z=np.float32(1.20),up=np.float32(0.96),
            foot_load=np.array([327.0,0.0],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(250),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        self.assertEqual(float(p_hop['bilat_balance']),0.0)
        self.assertGreater(float(r_st_q)-float(r_hop),0.14)
        # High-speed lunge overspeed (||v_lin||=2.5 m/s) -> strongly negative!
        r_fast,_,_=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_stand_t,qd=np.full(23,4.,np.float32),tau=np.full(23,20.,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.full(23,0.8,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.array([2.5,0.,0.],np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.72),head_z=np.float32(1.10),up=np.float32(0.95),
            foot_load=np.array([250.0,0.0],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(100),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        self.assertLess(float(r_fast),-0.05)
        # Lying supine on floor while air-miming q_stand -> track_score == 0 & net < 0!
        r_air,_,p_air=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_stand_t,qd=np.zeros(23,np.float32),tau=np.full(23,10.,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.zeros(23,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.08),head_z=np.float32(0.12),up=np.float32(0.50),
            foot_load=np.array([0.,0.],np.float32),other_load=np.float32(327.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(250),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        self.assertEqual(float(p_air['track_score']),0.0)
        self.assertLess(float(r_air),0.0)
        # Non-ordinary step -> delta strictly 0.0
        _,d_nonord,_=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_stand_t,qd=np.zeros(23,np.float32),tau=np.zeros(23,np.float32),
            limits=lim_t,torque_limits=cap_t,action=np.zeros(23,np.float32),last_action=np.zeros(23,np.float32),
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.7886),head_z=np.float32(1.22),up=np.float32(1.0),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(250),is_standing_lane=np.bool_(False),ordinary=np.bool_(False))
        self.assertEqual(float(d_nonord),0.0)

        cands571=[os.environ.get('IARL_HUMANUP_M1_HF5_U571_ARCHIVE',''),
                  str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_yflSQFhw.tar.gz'),
                  str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_yflSQFhw.tar.gz')]
        u571_p=next((Path(p) for p in cands571 if p and Path(p).is_file()),None)
        if u571_p is not None:
            args571=(u571_p,b.HUMANUP_M1_HF5_U574_YFL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                     b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            dry571=b.humanup_m1_hf5_u571_stage2_ref(*args571)
            live571,lrn571,col571,hist571,s2_ref571=b.humanup_m1_hf5_u571_stage2_ref(*args571,load_arrays=True)
            self.assertEqual(dry571,live571)
            self.assertEqual([h['unroll'] for h in hist571],[1,570,571])
            self.assertEqual((int(lrn571['unroll']),int(col571['control_counter']),int(lrn571['ppo_opt__step']),
                              int(lrn571['hist_opt__step']),int(dry571['state']['standing_lanes'])),
                             (571,18272,11420,580,1638))
            self.assertEqual(dry571['param_sha256'],b.HUMANUP_M1_HF5_U571_BEST_PARAM)
            self.assertEqual(s2_ref571['sha256'],b.HUMANUP_M1_HF5_U571_STAGE2_REF_SHA)
            self.assertLess(s2_ref571['audit']['slow_peak_joint_vel_rad_s'],s2_ref571['audit']['raw_peak_joint_vel_rad_s'])
            del lrn571,col571
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U571_STAGE2_PIN'):
                b.humanup_m1_hf5_u571_stage2_ref(u571_p,'0'*64,*args571[2:])
            with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_U571_STAGE2_RUN_ONLY'):
                    b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U574_YFL_SHA,'unused'],mode='extend-check')

            # Verify launcher post-run snippet ALSO passes on the real completed yflSQFhw slot (cap==574) and csttiFyg slot (cap==619)!
            with tempfile.TemporaryDirectory() as td_real574:
                slot_yfl='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U574_YFL_PLAN
                sd_real574=Path(td_real574)/slot_yfl;sd_real574.mkdir()
                with tarfile.open(u571_p,'r:gz') as tf:
                    for m in tf:
                        if m.isfile() and m.name.startswith(slot_yfl+'/'):
                            (sd_real574/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                r_yfl=subprocess.run([sys.executable,'-',str(sd_real574)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_yfl.returncode,0,msg=r_yfl.stderr)
            cst_p=Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_csttiFyg.tar.gz'
            if cst_p.is_file():
                with tempfile.TemporaryDirectory() as td_real619:
                    slot_cst='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_STAGE2_V1_CST_PLAN
                    sd_real619=Path(td_real619)/slot_cst;sd_real619.mkdir()
                    with tarfile.open(cst_p,'r:gz') as tf:
                        for m in tf:
                            if m.isfile() and m.name.startswith(slot_cst+'/'):
                                (sd_real619/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                    r_cst=subprocess.run([sys.executable,'-',str(sd_real619)],input=m_blk,capture_output=True,text=True)
                    self.assertEqual(r_cst.returncode,0,msg=r_cst.stderr)

            # Dry --extend-plan for U571->U603 (default 32 unrolls Stage II-v2) + simulated launcher cap==603 check!
            buf603=io.StringIO()
            with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
                 mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
                 mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
                 mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
                 mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
                 mock.patch.object(b,'humanup_m1_hf5_u571_stage2_ref',side_effect=lambda *a,**kw:(dry571,{},{},[],s2_ref571) if kw.get('load_arrays') else dry571), \
                 mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
                 mock.patch.object(b.rt,'git',side_effect=_fake_git), \
                 mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                     'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                     'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                     'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
                 mock.patch('sys.stdout',buf603):
                ext571=['r3','r2','.','r5','p1','p2','fin',str(u571_p),b.HUMANUP_M1_HF5_U574_YFL_SHA]
                b.humanup_m1_stage1_hf5_ppo(ext571,mode='extend-plan')
                ep603=json.loads(buf603.getvalue().strip().splitlines()[-1])
                self.assertEqual(ep603['mode'],'P1_STAGE2_HF5_U572_U603_MARKOV_BILATERAL_REFINEMENT')
                self.assertEqual(ep603['roadmap_boundaries']['p1_stage1_motion_discovery'],'DONE')
                self.assertEqual(ep603['roadmap_boundaries']['p1_stage2_refinement'],'ACTIVE')
                self.assertEqual(ep603['budget']['start_unroll'],571)
                self.assertEqual(ep603['budget']['max_unrolls'],603)
                self.assertEqual(ep603['budget']['run_max_unrolls'],32)
                self.assertEqual(ep603['budget']['durable_checkpoints_unrolls'],[587,603])
                self.assertEqual(ep603['stage2_track_treatment']['std_bounds'],[0.10,0.45])
                self.assertEqual(ep603['stage2_track_treatment']['critic_warmup_unrolls'],4)
                self.assertFalse(ep603['stage2_track_treatment']['early_stop_on_stable_getup']['enabled'])
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext571+[b.HUMANUP_M1_HF5_U574_YFL_PLAN],mode='extend-run')
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext571+[b.HUMANUP_M1_HF5_STAGE2_V1_CST_PLAN],mode='extend-run')

            with tempfile.TemporaryDirectory() as td603:
                sp8=Path(td603)
                (sp8/'plan.json').write_bytes(b.rt.canonical(ep603))
                s2_npz_r=b.humanup_m1_save_checkpoint(sp8,'stage2_reference_trajectory.npz',dict(
                    q_ref=s2_ref571['q_ref'],rz_ref=s2_ref571['rz_ref'],
                    hz_ref=s2_ref571['hz_ref'],q_stand=s2_ref571['q_stand']),compressed=True)
                (sp8/'stage2_reference_audit.json').write_bytes(b.rt.canonical(dict(
                    schema='IARL_HUMANUP_M1_HF5_STAGE2_REFERENCE_1',
                    sha256=s2_ref571['sha256'],q_ref_sha256=s2_ref571['q_ref_sha256'],
                    npz_receipt=s2_npz_r,audit=s2_ref571['audit'])))
                (sp8/'u572_stage2_track_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                    ok=True,unroll=572,rows=262144,optimizer_updates=0,same_training_rollout=True,
                    per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                    stage2_track_treatment=ep603['stage2_track_treatment'],
                    u240_b_kl_treatment=ep603['u240_b_kl_treatment'],
                    valid_fallen_rows=209728,valid_standing_rows=52416)))
                cps8={}
                for cu in (587,603):
                    lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                    cf=('collector_state_resume.npz' if cu==603 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                    lr_r=b.humanup_m1_save_checkpoint(sp8,lf,dict(w=np.array([1.0],np.float32)))
                    cr_r=b.humanup_m1_save_checkpoint(sp8,cf,dict(w=np.array([2.0],np.float32)))
                    cr_r['obs_oldest_old_history_saved']=True
                    rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                    (sp8/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                    cps8[f'U{cu}']=rc
                sc_s2=b.humanup_m1_hf5_stage2_best_unroll_score(dict(
                    unroll=599,
                    fallen=dict(mean_root_z=0.72,max_root_z=0.80,mean_head_z=1.15,mean_up=0.92,
                                up_065_rate=0.94,up_090_rate=0.82,bilat_rate=0.68,max_bilat_dwell=30,
                                rew_nonterm_mean=0.17,tau_sat_rate=0.01),
                    standing=dict(up_090_rate=0.98)))
                bcp8=b.humanup_m1_hf5_publish_best_pair(
                    sp8,u1=599,ctrl=599*32,trans=599*262144,score_rec=sc_s2,
                    save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp8,fn,dict(w=np.array([3.0],np.float32))),
                    save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp8,fn,dict(w=np.array([4.0],np.float32))),
                    meta_dict=dict(param_sha256='d'*64))
                et8=b.humanup_m1_save_checkpoint(sp8,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
                bet8=b.humanup_m1_save_checkpoint(sp8,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
                er8=dict(stage2_track_review=dict(ok=True,stage2_track=True,reference_sha256=s2_ref571['sha256']),
                         eval_trajectories_receipt=et8,best_vs_final_eval_comparison=cmp_d)
                ber8=dict(stage2_track_review=dict(ok=True,stage2_track=True,reference_sha256=s2_ref571['sha256']),
                          eval_trajectories_receipt=bet8,best_vs_final_eval_comparison=cmp_d)
                (sp8/'eval_report.json').write_bytes(b.rt.canonical(er8))
                (sp8/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber8))
                unrolls8=[dict(unroll=uu,critic_only_warmup=(uu<=575),
                    per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                    action_std=dict(min=0.18,mean=0.31,max=0.45),
                    ppo_metrics=dict(updates=20,kl_fallen=0.005,kl_standing=0.006,kl_fallen_max=0.009,
                        kl_standing_max=0.011,kl_control_mean=0.007,kl_control_max=0.011,
                        kl_control_above_2target_frac=0.02,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                    for uu in range(572,604)]
                (sp8/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls8)))
                (sp8/'complete.json').write_bytes(b.rt.canonical(dict(
                    status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=603,
                    start_param_sha256=b.HUMANUP_M1_HF5_U571_BEST_PARAM,
                    completed_unrolls=603,run_completed_unrolls=32,run_collected_unrolls=32,
                    run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                    committed_ppo_trained_rows=603*262144,committed_ppo_updates=603*20,
                    committed_history_updates=((603+19)//20)*20,rma_counter=603+(603+19)//20,
                    normalizer_updates=1+603*32,checkpoints=cps8,
                    best_checkpoint=bcp8,best_vs_final_eval_comparison=cmp_d)))
                r_sim8=subprocess.run([sys.executable,'-',str(sp8)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_sim8.returncode,0,msg=r_sim8.stderr)

        # (9) Stage II-v5 Positive Bounded Dead-Zone Bonus + Zero-Entropy Per-Joint Noise Annealing + Endpoint-Synced History DAgger (BEST_U615 -> U631, 16 unrolls):
        # Verify waist_pitch PD dead-zone has STRICTLY NON-ZERO gradient AND S-curve standing stays STRONGLY POSITIVE (> +0.13/step, zero suicidal collapse)!
        self.assertGreater(float(r_st_q)-float(r_bent),0.035)
        self.assertLess(float(r_fast),-0.10)
        lim_wp=lim_t.copy();lim_wp[14]=[-0.52,0.52]
        a_dz_deep=np.zeros(23,np.float32);a_dz_deep[14]=-2.35
        a_dz_pull=np.zeros(23,np.float32);a_dz_pull[14]=-2.00
        a_dz_zero=np.zeros(23,np.float32)
        tau_sat14=np.zeros(23,np.float32);tau_sat14[14]=-40.0
        r_dz_deep,_,_=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_bent_t,qd=np.zeros(23,np.float32),tau=tau_sat14,
            limits=lim_wp,torque_limits=cap_t,action=a_dz_deep,last_action=a_dz_deep,
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.765),head_z=np.float32(1.19),up=np.float32(0.976),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(350),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        r_dz_pull,_,_=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_bent_t,qd=np.zeros(23,np.float32),tau=tau_sat14,
            limits=lim_wp,torque_limits=cap_t,action=a_dz_pull,last_action=a_dz_pull,
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.765),head_z=np.float32(1.19),up=np.float32(0.976),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(350),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        r_dz_zero,_,_=b.rt.humanup_m1_hf5_stage2_track_reward_and_delta(
            np,weighted=base_zero,q=q_bent_t,qd=np.zeros(23,np.float32),tau=tau_sat14,
            limits=lim_wp,torque_limits=cap_t,action=a_dz_zero,last_action=a_dz_zero,
            base_linear=np.zeros(3,np.float32),base_angular=np.zeros(3,np.float32),
            feet_xyz=np.array([[0.,0.15,0.042],[0.,-0.15,0.042]],np.float32),
            feet_gravity=np.array([[0.,0.,-1.],[0.,0.,-1.]],np.float32),
            root_z=np.float32(0.765),head_z=np.float32(1.19),up=np.float32(0.976),
            foot_load=np.array([163.5,163.5],np.float32),other_load=np.float32(0.0),
            q_ref_table=s2_syn['q_ref'],rz_ref_table=s2_syn['rz_ref'],hz_ref_table=s2_syn['hz_ref'],
            q_stand=q_stand_t,tick=np.int32(350),is_standing_lane=np.bool_(False),ordinary=np.bool_(True))
        # Strict non-zero dead-zone gradient (-2.35 -> -2.00 -> 0.0) EVEN WITH IDENTICAL q & tau!
        self.assertGreater(float(r_dz_pull)-float(r_dz_deep),0.002)
        self.assertGreater(float(r_dz_zero)-float(r_dz_deep),0.025)
        # Positive bounded floor (> +0.13/step) eliminates U620..U627 suicidal standing collapse!
        self.assertGreater(float(r_dz_deep),0.130)
        # Per-joint std_bounds validator STILL works for vector bounds
        jax_v3=HumanUPM1PPOP3Test._fake_jax()
        v3_bounds=(0.08,b.rt.HUMANUP_M1_HF5_STAGE2_V3_STD_MAX_VEC)
        p_ok_v3=dict(actor=np.zeros(2,np.float32),critic=np.zeros(2,np.float32),priv=np.zeros(2,np.float32),
                     history=np.zeros(2,np.float32),std=np.asarray(b.tr.HUMANUP_M1_STD,np.float32))
        p_bad_v3={**p_ok_v3,'std':np.full(23,0.20,np.float32)}
        opt_b_v3=dict(step=np.int32(0),lr=np.float32(1e-4),
                      m={k:np.zeros_like(v) for k,v in p_ok_v3.items()},
                      v={k:np.zeros_like(v) for k,v in p_ok_v3.items()})
        opt_a_v3={**opt_b_v3,'step':np.int32(20)}
        ok_v3,rsn_v3=b.humanup_m1_validate_learner_update(
            jax_v3,p_ok_v3,opt_b_v3,np.int32(0),p_ok_v3,opt_a_v3,np.int32(1),
            dict(updates=np.int32(20),loss=np.float32(0.1)),std_bounds=v3_bounds)
        self.assertTrue(ok_v3,msg=rsn_v3)
        bad_v3,rsn_bad_v3=b.humanup_m1_validate_learner_update(
            jax_v3,p_ok_v3,opt_b_v3,np.int32(0),p_bad_v3,opt_a_v3,np.int32(1),
            dict(updates=np.int32(20),loss=np.float32(0.1)),std_bounds=v3_bounds)
        self.assertFalse(bad_v3)
        self.assertTrue(any('std_out_of_bounds' in r for r in rsn_bad_v3))

        cands603=[os.environ.get('IARL_HUMANUP_M1_HF5_U603_ARCHIVE',''),
                  str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_aSCfwbxK.tar.gz'),
                  str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_aSCfwbxK.tar.gz')]
        u603_p=next((Path(p) for p in cands603 if p and Path(p).is_file()),None)
        if u603_p is not None:
            args603=(u603_p,b.HUMANUP_M1_HF5_U603_ASC_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                     b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            dry603=b.humanup_m1_hf5_u603_stage2_v3_ref(*args603)
            live603,lrn603,col603,hist603,s2_ref603=b.humanup_m1_hf5_u603_stage2_v3_ref(*args603,load_arrays=True)
            self.assertEqual(dry603,live603)
            self.assertEqual([h['unroll'] for h in hist603],[1,602,603])
            self.assertEqual((int(lrn603['unroll']),int(col603['control_counter']),int(lrn603['ppo_opt__step']),
                              int(lrn603['hist_opt__step']),int(dry603['state']['standing_lanes'])),
                             (603,19296,12060,620,1638))
            self.assertEqual(dry603['param_sha256'],b.HUMANUP_M1_HF5_U603_FINAL_PARAM)
            self.assertEqual(s2_ref603['sha256'],b.HUMANUP_M1_HF5_U571_STAGE2_REF_SHA)
            del lrn603,col603
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U603_STAGE2_V3_PIN'):
                b.humanup_m1_hf5_u603_stage2_v3_ref(u603_p,'0'*64,*args603[2:])
            with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_U603_STAGE2_V3_RUN_ONLY'):
                    b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U603_ASC_SHA,'unused'],mode='extend-check')

            # Verify launcher post-run snippet passes on real aSCfwbxK (cap==603) and real aTUYVBzn (cap==619)!
            with tempfile.TemporaryDirectory() as td_real603:
                slot_asc='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U603_ASC_PLAN
                sd_real603=Path(td_real603)/slot_asc;sd_real603.mkdir()
                with tarfile.open(u603_p,'r:gz') as tf:
                    for m in tf:
                        if m.isfile() and m.name.startswith(slot_asc+'/'):
                            (sd_real603/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                r_asc=subprocess.run([sys.executable,'-',str(sd_real603)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_asc.returncode,0,msg=r_asc.stderr)
            atu_p=Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_aTUYVBzn.tar.gz'
            if atu_p.is_file():
                with tempfile.TemporaryDirectory() as td_real_atu:
                    slot_atu='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_STAGE2_V3_ATU_PLAN
                    sd_real_atu=Path(td_real_atu)/slot_atu;sd_real_atu.mkdir()
                    with tarfile.open(atu_p,'r:gz') as tf:
                        for m in tf:
                            if m.isfile() and m.name.startswith(slot_atu+'/'):
                                (sd_real_atu/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                    r_atu=subprocess.run([sys.executable,'-',str(sd_real_atu)],input=m_blk,capture_output=True,text=True)
                    self.assertEqual(r_atu.returncode,0,msg=r_atu.stderr)

            # Dry --extend-plan for U603->U627 (24 unrolls Stage II-v4) + simulated launcher cap==627 check!
            buf627=io.StringIO()
            with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
                 mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
                 mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
                 mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
                 mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
                 mock.patch.object(b,'humanup_m1_hf5_u603_stage2_v3_ref',side_effect=lambda *a,**kw:(dry603,{},{},[],s2_ref603) if kw.get('load_arrays') else dry603), \
                 mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
                 mock.patch.object(b.rt,'git',side_effect=_fake_git), \
                 mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                     'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                     'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                     'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
                 mock.patch('sys.stdout',buf627):
                ext603=['r3','r2','.','r5','p1','p2','fin',str(u603_p),b.HUMANUP_M1_HF5_U603_ASC_SHA]
                b.humanup_m1_stage1_hf5_ppo(ext603,mode='extend-plan')
                ep627=json.loads(buf627.getvalue().strip().splitlines()[-1])
                self.assertEqual(ep627['mode'],'P1_STAGE2_V4_HF5_U604_U627_WAIST_DEADZONE_REFINEMENT')
                self.assertEqual(ep627['roadmap_boundaries']['p1_stage1_motion_discovery'],'DONE')
                self.assertEqual(ep627['roadmap_boundaries']['p1_stage2_refinement'],'ACTIVE')
                self.assertEqual(ep627['budget']['start_unroll'],603)
                self.assertEqual(ep627['budget']['max_unrolls'],627)
                self.assertEqual(ep627['budget']['run_max_unrolls'],24)
                self.assertEqual(ep627['budget']['run_max_new_history_updates'],60)
                self.assertEqual(ep627['budget']['max_history_updates'],680)
                self.assertEqual(ep627['budget']['max_rma_counter'],661)
                self.assertEqual(ep627['budget']['durable_checkpoints_unrolls'],[615,627])
                self.assertEqual(ep627['policy_contract']['history_actor_global_iterations'],[608,616,624])
                self.assertEqual(ep627['learner_contract']['entropy_coef'],0.002)
                self.assertEqual(ep627['learner_contract']['history_dagger_every'],8)
                self.assertEqual(ep627['stage2_track_treatment']['critic_warmup_unrolls'],4)
                self.assertTrue(ep627['stage2_track_treatment']['hist_offpolicy_actor_frozen'])
                self.assertEqual(ep627['stage2_track_treatment']['std_bounds'],[0.10,0.35])
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext603+[b.HUMANUP_M1_HF5_U603_ASC_PLAN],mode='extend-run')
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext603+[b.HUMANUP_M1_HF5_STAGE2_V3_ATU_PLAN],mode='extend-run')

            with tempfile.TemporaryDirectory() as td627v4:
                sp9=Path(td627v4)
                (sp9/'plan.json').write_bytes(b.rt.canonical(ep627))
                s2_npz_r9=b.humanup_m1_save_checkpoint(sp9,'stage2_reference_trajectory.npz',dict(
                    q_ref=s2_ref603['q_ref'],rz_ref=s2_ref603['rz_ref'],
                    hz_ref=s2_ref603['hz_ref'],q_stand=s2_ref603['q_stand']),compressed=True)
                (sp9/'stage2_reference_audit.json').write_bytes(b.rt.canonical(dict(
                    schema='IARL_HUMANUP_M1_HF5_STAGE2_REFERENCE_1',
                    sha256=s2_ref603['sha256'],q_ref_sha256=s2_ref603['q_ref_sha256'],
                    npz_receipt=s2_npz_r9,audit=s2_ref603['audit'])))
                (sp9/'u604_stage2_track_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                    ok=True,unroll=604,rows=262144,optimizer_updates=0,same_training_rollout=True,
                    per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                    stage2_track_treatment=ep627['stage2_track_treatment'],
                    u240_b_kl_treatment=ep627['u240_b_kl_treatment'],
                    valid_fallen_rows=209728,valid_standing_rows=52416)))
                cps9={}
                for cu in (615,627):
                    lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                    cf=('collector_state_resume.npz' if cu==627 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                    lr_r=b.humanup_m1_save_checkpoint(sp9,lf,dict(w=np.array([1.0],np.float32)))
                    cr_r=b.humanup_m1_save_checkpoint(sp9,cf,dict(w=np.array([2.0],np.float32)))
                    cr_r['obs_oldest_old_history_saved']=True
                    rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                    (sp9/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                    cps9[f'U{cu}']=rc
                sc_s2v4=b.humanup_m1_hf5_stage2_best_unroll_score(dict(
                    unroll=626,
                    fallen=dict(mean_root_z=0.75,max_root_z=0.80,mean_head_z=1.20,mean_up=0.98,
                                up_065_rate=0.97,up_090_rate=0.93,bilat_rate=0.88,max_bilat_dwell=32,
                                rew_nonterm_mean=0.19,tau_sat_rate=0.001),
                    standing=dict(up_090_rate=0.99)))
                bcp9=b.humanup_m1_hf5_publish_best_pair(
                    sp9,u1=626,ctrl=626*32,trans=626*262144,score_rec=sc_s2v4,
                    save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp9,fn,dict(w=np.array([3.0],np.float32))),
                    save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp9,fn,dict(w=np.array([4.0],np.float32))),
                    meta_dict=dict(param_sha256='f'*64))
                et9=b.humanup_m1_save_checkpoint(sp9,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
                bet9=b.humanup_m1_save_checkpoint(sp9,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
                er9=dict(stage2_track_review=dict(ok=True,stage2_track=True,reference_sha256=s2_ref603['sha256']),
                         eval_trajectories_receipt=et9,best_vs_final_eval_comparison=cmp_d)
                ber9=dict(stage2_track_review=dict(ok=True,stage2_track=True,reference_sha256=s2_ref603['sha256']),
                          eval_trajectories_receipt=bet9,best_vs_final_eval_comparison=cmp_d)
                (sp9/'eval_report.json').write_bytes(b.rt.canonical(er9))
                (sp9/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber9))
                unrolls9=[dict(unroll=uu,critic_only_warmup=(uu<=607),
                    hist_offpolicy_actor_frozen=((uu-1)%8==0),
                    per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                    action_std=dict(min=0.12,mean=0.22,max=0.35),
                    ppo_metrics=dict(updates=20,kl_fallen=0.005,kl_standing=0.006,kl_fallen_max=0.009,
                        kl_standing_max=0.011,kl_control_mean=0.007,kl_control_max=0.011,
                        kl_control_above_2target_frac=0.02,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                    for uu in range(604,628)]
                (sp9/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls9)))
                (sp9/'complete.json').write_bytes(b.rt.canonical(dict(
                    status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=627,
                    start_param_sha256=b.HUMANUP_M1_HF5_U603_FINAL_PARAM,
                    completed_unrolls=627,run_completed_unrolls=24,run_collected_unrolls=24,
                    run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                    committed_ppo_trained_rows=627*262144,committed_ppo_updates=627*20,
                    committed_history_updates=680,rma_counter=661,
                    normalizer_updates=1+627*32,checkpoints=cps9,
                    best_checkpoint=bcp9,best_vs_final_eval_comparison=cmp_d)))
                r_sim9=subprocess.run([sys.executable,'-',str(sp9)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_sim9.returncode,0,msg=r_sim9.stderr)

        # (10) Stage II-v5 real c77UEzNP BEST_U615 auth + real cap==627 launcher check + dry U615->U631 plan + simulated cap==631 check!
        cands615=[os.environ.get('IARL_HUMANUP_M1_HF5_U615_ARCHIVE',''),
                  str(b.rt.ROOT/'upload/iarl_humanup_m1_s1_hf5_ppo_resume_c77UEzNP.tar.gz'),
                  str(Path.home()/'Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_c77UEzNP.tar.gz')]
        u615_p=next((Path(p) for p in cands615 if p and Path(p).is_file()),None)
        if u615_p is not None:
            args615=(u615_p,b.HUMANUP_M1_HF5_U615_C77_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
                     b.HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,b.HUMANUP_M1_S1_HF5_FINAL_REF_PINS['source_contract.json'])
            dry615=b.humanup_m1_hf5_u615_stage2_v5_ref(*args615)
            live615,lrn615,col615,hist615,s2_ref615=b.humanup_m1_hf5_u615_stage2_v5_ref(*args615,load_arrays=True)
            self.assertEqual(dry615,live615)
            self.assertEqual([h['unroll'] for h in hist615],[1,614,615])
            self.assertEqual((int(lrn615['unroll']),int(col615['control_counter']),int(lrn615['ppo_opt__step']),
                              int(lrn615['hist_opt__step']),int(dry615['state']['standing_lanes'])),
                             (615,19680,12300,640,1638))
            self.assertEqual(dry615['param_sha256'],b.HUMANUP_M1_HF5_U615_BEST_PARAM)
            self.assertEqual(s2_ref615['sha256'],b.HUMANUP_M1_HF5_U571_STAGE2_REF_SHA)
            del lrn615,col615
            with self.assertRaisesRegex(RuntimeError,'M1_HF5_U615_STAGE2_V5_PIN'):
                b.humanup_m1_hf5_u615_stage2_v5_ref(u615_p,'0'*64,*args615[2:])
            with mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}):
                with self.assertRaisesRegex(RuntimeError,'M1_HF5_U615_STAGE2_V5_RUN_ONLY'):
                    b.humanup_m1_stage1_hf5_ppo(['unused']*8+[b.HUMANUP_M1_HF5_U615_C77_SHA,'unused'],mode='extend-check')

            with tempfile.TemporaryDirectory() as td_real627:
                slot_c77='iarl_humanup_m1_s1_hf5_ppo_resume_'+b.HUMANUP_M1_HF5_U615_C77_PLAN
                sd_real627=Path(td_real627)/slot_c77;sd_real627.mkdir()
                with tarfile.open(u615_p,'r:gz') as tf:
                    for m in tf:
                        if m.isfile() and m.name.startswith(slot_c77+'/'):
                            (sd_real627/Path(m.name).name).write_bytes(tf.extractfile(m).read())
                r_c77=subprocess.run([sys.executable,'-',str(sd_real627)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_c77.returncode,0,msg=r_c77.stderr)

            buf631=io.StringIO()
            with mock.patch.object(b,'humanup_m1_ppo_p1_prior',return_value=(dict(archive=dict(sha256='r5')),dict(),None,dict(),dict(),fake_src,fake_r5_plan)), \
                 mock.patch.object(b,'humanup_m1_m0_evidence',return_value=(dict(m0='ok'),None,dict())), \
                 mock.patch.object(b,'humanup_r3_archive',return_value=(dict(cp3_pd=dict(),bootstrap='f'*64),)), \
                 mock.patch.object(b,'humanup_m1_binding_source',return_value=dict(a=1)), \
                 mock.patch.object(b,'humanup_m1_r2_source_reset',return_value=dict(q=[0.])), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p1_ref',return_value=(dict(ref='p1'),dict())), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_p2_ref',return_value=dict(ref='p2')), \
                 mock.patch.object(b,'humanup_m1_s1_hf5_final_ref',return_value=dict(ref='final')), \
                 mock.patch.object(b,'humanup_m1_hf5_historical_bootstrap_verify',return_value=fake_boot_rec), \
                 mock.patch.object(b,'humanup_m1_hf5_u615_stage2_v5_ref',side_effect=lambda *a,**kw:(dry615,{},{},[],s2_ref615) if kw.get('load_arrays') else dry615), \
                 mock.patch.object(b,'humanup_m1_native_import',side_effect=AssertionError('MUST_NOT_IMPORT_NATIVE')), \
                 mock.patch.object(b.rt,'git',side_effect=_fake_git), \
                 mock.patch.object(b.subprocess,'check_output',side_effect=_fake_co), \
                 mock.patch.dict(os.environ,{'IARL_HUMANUP_M1_LAUNCHER_SHA256':'a'*64,
                     'XLA_PYTHON_CLIENT_PREALLOCATE':'true','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.85',
                     'XLA_PYTHON_CLIENT_ALLOCATOR':'default',
                     'IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH':''}), \
                 mock.patch('sys.stdout',buf631):
                ext615=['r3','r2','.','r5','p1','p2','fin',str(u615_p),b.HUMANUP_M1_HF5_U615_C77_SHA]
                b.humanup_m1_stage1_hf5_ppo(ext615,mode='extend-plan')
                ep631=json.loads(buf631.getvalue().strip().splitlines()[-1])
                self.assertEqual(ep631['mode'],'P1_STAGE2_V5_HF5_U616_U631_POSITIVE_DEADZONE_REFINEMENT')
                self.assertEqual(ep631['budget']['start_unroll'],615)
                self.assertEqual(ep631['budget']['max_unrolls'],631)
                self.assertEqual(ep631['budget']['run_max_unrolls'],16)
                self.assertEqual(ep631['budget']['run_max_new_history_updates'],100)
                self.assertEqual(ep631['budget']['max_history_updates'],740)
                self.assertEqual(ep631['budget']['max_rma_counter'],668)
                self.assertEqual(ep631['budget']['durable_checkpoints_unrolls'],[623,631])
                self.assertEqual(ep631['policy_contract']['history_actor_global_iterations'],[616,620,624,628,630])
                self.assertEqual(ep631['learner_contract']['entropy_coef'],0.0)
                self.assertEqual(ep631['learner_contract']['history_dagger_every'],4)
                self.assertEqual(ep631['stage2_track_treatment']['critic_warmup_unrolls'],4)
                self.assertTrue(ep631['stage2_track_treatment']['hist_offpolicy_actor_frozen'])
                self.assertTrue(ep631['stage2_track_treatment']['positive_deadzone_bonus'])
                self.assertEqual(ep631['stage2_track_treatment']['std_bounds_min'],0.08)
                self.assertEqual(len(ep631['stage2_track_treatment']['std_bounds_max_vec']),23)
                with self.assertRaisesRegex(RuntimeError,'M1_S1_HF5_PPO_DIGEST_MISMATCH'):
                    b.humanup_m1_stage1_hf5_ppo(ext615+[b.HUMANUP_M1_HF5_U615_C77_PLAN],mode='extend-run')

            with tempfile.TemporaryDirectory() as td631v5:
                sp10=Path(td631v5)
                (sp10/'plan.json').write_bytes(b.rt.canonical(ep631))
                s2_npz_r10=b.humanup_m1_save_checkpoint(sp10,'stage2_reference_trajectory.npz',dict(
                    q_ref=s2_ref615['q_ref'],rz_ref=s2_ref615['rz_ref'],
                    hz_ref=s2_ref615['hz_ref'],q_stand=s2_ref615['q_stand']),compressed=True)
                (sp10/'stage2_reference_audit.json').write_bytes(b.rt.canonical(dict(
                    schema='IARL_HUMANUP_M1_HF5_STAGE2_REFERENCE_1',
                    sha256=s2_ref615['sha256'],q_ref_sha256=s2_ref615['q_ref_sha256'],
                    npz_receipt=s2_npz_r10,audit=s2_ref615['audit'])))
                (sp10/'u616_stage2_track_pre_sgd_validation.json').write_bytes(b.rt.canonical(dict(
                    ok=True,unroll=616,rows=262144,optimizer_updates=0,same_training_rollout=True,
                    per_stratum_gae_verified=True,row_conservation_violations=dict(cat_a_tech_fault=0),
                    stage2_track_treatment=ep631['stage2_track_treatment'],
                    u240_b_kl_treatment=ep631['u240_b_kl_treatment'],
                    valid_fallen_rows=209728,valid_standing_rows=52416)))
                cps10={}
                for cu in (623,631):
                    lf=f'cp_u{cu}_{cu*32:04d}_{cu*262144}.npz'
                    cf=('collector_state_resume.npz' if cu==631 else f'cp_u{cu}_{cu*32:04d}_{cu*262144}_collector.npz')
                    lr_r=b.humanup_m1_save_checkpoint(sp10,lf,dict(w=np.array([1.0],np.float32)))
                    cr_r=b.humanup_m1_save_checkpoint(sp10,cf,dict(w=np.array([2.0],np.float32)))
                    cr_r['obs_oldest_old_history_saved']=True
                    rc=dict(checkpoint=f'U{cu}',file=lf,collector_file=cf,unroll=cu,receipt=lr_r,collector_receipt=cr_r)
                    (sp10/f'cp_u{cu}_receipt.json').write_bytes(b.rt.canonical(rc))
                    cps10[f'U{cu}']=rc
                sc_s2v5=b.humanup_m1_hf5_stage2_best_unroll_score(dict(
                    unroll=631,
                    fallen=dict(mean_root_z=0.76,max_root_z=0.81,mean_head_z=1.21,mean_up=0.985,
                                up_065_rate=0.98,up_090_rate=0.95,bilat_rate=0.90,max_bilat_dwell=32,
                                rew_nonterm_mean=0.20,tau_sat_rate=0.001),
                    standing=dict(up_090_rate=0.995)))
                bcp10=b.humanup_m1_hf5_publish_best_pair(
                    sp10,u1=631,ctrl=631*32,trans=631*262144,score_rec=sc_s2v5,
                    save_learner_fn=lambda fn:b.humanup_m1_save_checkpoint(sp10,fn,dict(w=np.array([3.0],np.float32))),
                    save_collector_fn=lambda fn:b.humanup_m1_save_checkpoint(sp10,fn,dict(w=np.array([4.0],np.float32))),
                    meta_dict=dict(param_sha256='e'*64))
                et10=b.humanup_m1_save_checkpoint(sp10,'eval_trajectories.npz',dict(t=np.array([0.0],np.float32)))
                bet10=b.humanup_m1_save_checkpoint(sp10,'best_checkpoint_eval_trajectories.npz',dict(t=np.array([1.0],np.float32)))
                er10=dict(stage2_track_review=dict(ok=True,stage2_track=True,reference_sha256=s2_ref615['sha256']),
                          eval_trajectories_receipt=et10,best_vs_final_eval_comparison=cmp_d)
                ber10=dict(stage2_track_review=dict(ok=True,stage2_track=True,reference_sha256=s2_ref615['sha256']),
                           eval_trajectories_receipt=bet10,best_vs_final_eval_comparison=cmp_d)
                (sp10/'eval_report.json').write_bytes(b.rt.canonical(er10))
                (sp10/'best_checkpoint_eval_report.json').write_bytes(b.rt.canonical(ber10))
                unrolls10=[dict(unroll=uu,critic_only_warmup=(uu<=619),
                    hist_offpolicy_actor_frozen=((uu-1)%4==0 or (uu-1)==630),
                    per_stratum_kl_clip_note='valid_count_weighted_stratum_means_per_minibatch',
                    action_std=dict(min=0.09,mean=0.18,max=0.39),
                    ppo_metrics=dict(updates=20,kl_fallen=0.005,kl_standing=0.006,kl_fallen_max=0.009,
                        kl_standing_max=0.011,kl_control_mean=0.007,kl_control_max=0.011,
                        kl_control_above_2target_frac=0.02,lr_min_observed=6.67e-5,lr_max_observed=1.5e-4))
                    for uu in range(616,632)]
                (sp10/'training_metrics.json').write_bytes(b.rt.canonical(dict(unrolls=unrolls10)))
                (sp10/'complete.json').write_bytes(b.rt.canonical(dict(
                    status='RUN_COMPLETE_REVIEW_SCIENCE',extension_cap_unroll=631,
                    start_param_sha256=b.HUMANUP_M1_HF5_U615_BEST_PARAM,
                    completed_unrolls=631,run_completed_unrolls=16,run_collected_unrolls=16,
                    run_discarded_retry_unrolls=0,unroll_retry_ledger=[],
                    committed_ppo_trained_rows=631*262144,committed_ppo_updates=631*20,
                    committed_history_updates=740,rma_counter=668,
                    normalizer_updates=1+631*32,checkpoints=cps10,
                    best_checkpoint=bcp10,best_vs_final_eval_comparison=cmp_d)))
                r_sim10=subprocess.run([sys.executable,'-',str(sp10)],input=m_blk,capture_output=True,text=True)
                self.assertEqual(r_sim10.returncode,0,msg=r_sim10.stderr)
