import unittest
import math
import numpy as np
from .terrain_recovery import (RecoverySpec, recovery_initial, recovery_transition,
    slope_quaternion, plane_height, plane_normal, local_height, rotate_reset,
    slope_assignment, development_contract, recovery_proxy, recovery_contact_contract,
    recovery_contact_loads, progressive_target, progressive_potential, recovery_phase_command,
    recovery_command_coherent, recovery_next_command, a3_gait_initial, a3_resume_terms,
    A4_TRACE_FIELDS, a4_aligned_reward, a4_trace_report, a5_window_initial, a5_window_step,
    b_kneel_potential, b_reward_terms, b2_target, b2_wrist_pitch_target, b2_kneel_potential, FLAT, FALLEN, STABILIZE, RESUMED)


class TerrainRecoveryTest(unittest.TestCase):
    def test_whole_body_proxy_and_load_witness(self):
        from types import SimpleNamespace as NS
        p=np.array([[-.08,-.03,-.02],[.08,.03,.02]])
        box=recovery_proxy(p,'box')
        self.assertEqual(box['type'],'box')
        np.testing.assert_allclose(np.fromstring(box['size'],sep=' '),[.08,.03,.02])
        capsule=recovery_proxy(p,'capsule')
        self.assertEqual(capsule['type'],'capsule')
        self.assertAlmostEqual(float(capsule['size']),math.hypot(.03,.02))
        with self.assertRaises(ValueError):recovery_proxy(np.zeros((2,3)),'box')
        contract=recovery_contact_contract()
        self.assertEqual(len(contract['existing_ground']),6)
        self.assertFalse(contract['mass_change'])
        # 4 pyramidal edges per dim3 contact, plus an inactive and a
        # self-contact slot that must not contribute to ground support.
        c=NS(geom=np.array([[0,1],[2,0],[0,3],[1,2]]),
            efc_address=np.array([0,4,-1,8]),dim=np.array([3,3,3,3]),
            dist=np.zeros(4),includemargin=np.zeros(4))
        d=NS(contact=c,efc_force=np.array([1.,2.,3.,4.,5.,6.,7.,8.,100.,100.,100.,100.]))
        env=NS(_floor_geom_id=0,_feet_geom_id=[1,4],
            mjx_model=NS(body_mass=np.array([0.,3.]),opt=NS(gravity=np.array([0.,0.,-10.]))))
        loads=recovery_contact_loads(np,env,d)
        self.assertEqual(loads['terrain_ground_normal_n'],36.)
        self.assertEqual(loads['terrain_nonfoot_normal_n'],26.)
        self.assertEqual(loads['terrain_bodyweight_n'],30.)

    def test_b_other_ground_metric_float_and_reset_gate(self):
        from types import SimpleNamespace as NS
        env=NS(_floor_geom_id=0,_feet_geom_id=[1,2],_left_shin_geom_id=3,_right_shin_geom_id=4,
            mjx_model=NS(body_mass=np.array([0.,3.]),opt=NS(gravity=np.array([0.,0.,-10.]))))
        c=NS(geom=np.array([[0,3],[0,4],[0,5]]),efc_address=np.array([0,4,-1]),
            dim=np.array([3,3,3]),dist=np.zeros(3),includemargin=np.zeros(3))
        d=NS(contact=c,efc_force=np.ones(12,np.float32))
        clean=recovery_contact_loads(np,env,d,kneel=True)['terrain_other_ground_active']
        c.efc_address[2]=8
        blocked=recovery_contact_loads(np,env,d,kneel=True)['terrain_other_ground_active']
        self.assertEqual(clean.dtype,np.float32)
        self.assertEqual(blocked.dtype,np.float32)
        self.assertEqual(clean,0.)
        self.assertEqual(blocked,1.)
        self.assertTrue(clean==0.)
        self.assertFalse(blocked==0.)
        self.assertEqual((np.zeros_like(clean)+blocked*np.float32(1.)).dtype,np.float32)

    def test_progressive_mapping_bounded_and_nominal_exact(self):
        default=np.array([0.,.4,-.3],np.float32)
        action=np.array([1.,1.,-1.],np.float32)
        joint=np.array([[-2.,2.],[-1.,.9],[-1.1,1.]],np.float32)
        ctrl=np.array([[-1.4,1.4],[-.8,.8],[-.9,.9]],np.float32)
        exact=progressive_target(np,default,action,joint,ctrl,.2,0.,False)
        np.testing.assert_array_equal(exact,default+action*.5)
        expanded=progressive_target(np,default,action,joint,ctrl,.2,0.,True)
        np.testing.assert_allclose(expanded,[1.25,.8,-.9],atol=1e-6)
        upright=progressive_target(np,default,action,joint,ctrl,.65,.90,True)
        self.assertAlmostEqual(float(upright[0]),.5)
        w=dict(height=np.float32(.2),up=np.float32(-.8),support_side=np.int32(-1))
        self.assertGreater(progressive_potential(np,{**w,'up':np.float32(-.3)}),progressive_potential(np,w))

    def test_crouch_success_never_counts_as_full_getup(self):
        s,r=self.tick(recovery_initial(np),height=.5,up=.9,reset=True,curriculum_seed=True)
        self.assertTrue(s['curriculum'])
        self.assertFalse(s['seeded_fall'])
        self.assertFalse(r['success'])
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        for k in range(4):s,r=self.tick(s,both_feet=False,support_side=1+k%2)
        self.assertTrue(r['curriculum_success'])
        self.assertFalse(r['seeded_getup_success'])
        self.assertFalse(r['physical_fall_success'])
        self.assertTrue(r['success'])

    def test_a2_command_switch_only_after_stable_witness_and_relapse(self):
        desired=np.array([.2,0.,0.],np.float32)
        s,r=self.tick(recovery_initial(np),height=.5,up=.9,reset=True,curriculum_seed=True)
        self.assertTrue(s['curriculum'])
        np.testing.assert_array_equal(recovery_phase_command(np,s,desired),np.zeros(3,np.float32))
        for k in range(3):
            s,r=self.tick(s,command_norm=0.)
            self.assertEqual(bool(r['stand_controls']),True)
            self.assertEqual(bool(r['success']),False)
            np.testing.assert_array_equal(recovery_phase_command(np,s,desired),
                desired if k==2 else np.zeros(3,np.float32))
        s,r=self.tick(s,height=.5,command_norm=.2)
        self.assertTrue(r['relapse'])
        self.assertEqual(s['phase'],FALLEN)
        np.testing.assert_array_equal(recovery_phase_command(np,s,desired),np.zeros(3,np.float32))
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        for k in range(4):s,r=self.tick(s,both_feet=False,support_side=1+k%2,command_norm=.2)
        self.assertTrue(r['curriculum_success'])
        self.assertFalse(r['seeded_getup_success']|r['physical_fall_success'])
        np.testing.assert_array_equal(recovery_phase_command(np,s,desired),desired)
        np.testing.assert_array_equal(recovery_phase_command(np,recovery_initial(np),desired),desired)

    def test_a2_diagnostics_retain_failed_streak_causes(self):
        s,_=self.fallen(recovery_initial(np))
        s,_=self.tick(s,command_norm=0.)
        self.assertEqual(s['stable'],1)
        s,r=self.tick(s,command_norm=0.,both_feet=False,support_side=1,angular_speed=1.1)
        self.assertTrue(r['stable_streak_break'])
        self.assertTrue(r['stand_no_double_support']&r['stand_angular_speed'])
        self.assertEqual(s['stable'],0)
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        s,r=self.tick(s,both_feet=False,support_side=1)
        self.assertEqual(s['tracking'],1)
        s,r=self.tick(s,forward_progress=.01,tracking_error=.3)
        self.assertTrue(r['tracking_streak_break'])
        self.assertTrue(r['resume_low_speed']&r['resume_tracking_error'])
        self.assertEqual(s['tracking'],0)
        s,r=self.tick(s,reset=True)
        self.assertFalse(r['stand_controls']|r['resume_controls']|r['success'])

    def test_a2_fall_refresh_edge_and_resume_delivery(self):
        old=np.array([.2,0.,0.],np.float32)
        refreshed=np.array([.6,0.,.1],np.float32)
        s,_=self.fallen(recovery_initial(np))
        cmd,desired=recovery_next_command(np,old,refreshed,refreshed,s,True,True)
        np.testing.assert_array_equal(cmd,np.zeros_like(old))
        np.testing.assert_array_equal(desired,old)
        for _ in range(3):s,_=self.tick(s,command_norm=0.)
        cmd,desired=recovery_next_command(np,cmd,refreshed,desired,s,False,True)
        np.testing.assert_array_equal(cmd,old)
        for k in range(4):s,_=self.tick(s,both_feet=False,support_side=1+k%2)
        cmd,desired=recovery_next_command(np,cmd,refreshed,desired,s,False,True)
        np.testing.assert_array_equal(cmd,old)
        cmd,desired=recovery_next_command(np,cmd,refreshed,desired,s,False,False)
        np.testing.assert_array_equal(cmd,refreshed)
        np.testing.assert_array_equal(desired,refreshed)

    def test_a2_command_coherence_actor_critic_and_nonfinite(self):
        command=np.array([.2,0.,0.],np.float32)
        obs={'state':np.zeros(103,np.float32),'privileged_state':np.zeros(216,np.float32)}
        self.assertFalse(recovery_command_coherent(np,obs,command))
        obs['state'][9:12]=command
        self.assertFalse(recovery_command_coherent(np,obs,command))
        obs['privileged_state'][9:12]=command
        self.assertTrue(recovery_command_coherent(np,obs,command))
        command[0]=np.inf
        obs['state'][9:12]=command;obs['privileged_state'][9:12]=command
        self.assertFalse(recovery_command_coherent(np,obs,command))

    def a3_tick(self,old,**kw):
        args=dict(active=True,support_side=1,foot_loads=np.array([300.,0.],np.float32),
                  bodyweight=300.,tracking_x2=.01,tracking_y2=.01,tracking_yaw2=.09,
                  forward_progress=.15,slip=.01,ctrl_excess=0.,strict_ticks=0,
                  previous_ticks=0,strict_switches=0,previous_switches=0)
        args.update(kw)
        return a3_resume_terms(np,old,**{k:np.asarray(v) for k,v in args.items()})

    def test_a3_raw_switch_independent_of_strict_tracking_and_dwell(self):
        s=a3_gait_initial(np)
        for _ in range(3):s,m,d,good=self.a3_tick(s)
        self.assertTrue(good)
        self.assertEqual(m['loaded_switch'],0)
        # Tracking norm exceeds strict .2 throughout, but raw gait is real.
        s,m,d,_=self.a3_tick(s,support_side=2,foot_loads=[0.,300.])
        self.assertEqual(m['raw_switch'],1)
        self.assertEqual(m['loaded_switch'],0)
        s,m,d,_=self.a3_tick(s,support_side=2,foot_loads=[0.,300.])
        self.assertEqual(m['loaded_switch'],0)
        s,m,d,_=self.a3_tick(s,support_side=2,foot_loads=[0.,300.])
        self.assertEqual(m['loaded_switch'],1)
        self.assertEqual(m['gait_credit'],1)
        for side in (1,2,1):
            for _ in range(3):
                s,m,d,_=self.a3_tick(s,support_side=side,foot_loads=[300.,0.] if side==1 else [0.,300.])
        self.assertEqual(s['credits'],2)
        self.assertEqual(m['gait_credit'],0)
        s,m,d,_=self.a3_tick(s,active=False)
        self.assertEqual(s['credits'],2)
        self.assertEqual(s['raw_last'],0)
        self.assertEqual(d,0.)
        self.assertEqual(m['gait_controls'],0)

    def test_a3_no_bonus_for_unloaded_or_stationary_switch_and_finite(self):
        s=a3_gait_initial(np)
        for _ in range(3):s,_,_,_=self.a3_tick(s)
        for _ in range(3):
            s,m,d,_=self.a3_tick(s,support_side=2,foot_loads=[0.,0.])
        self.assertEqual(m['loaded_switch'],0)
        self.assertEqual(m['loaded_support'],0)
        self.assertLessEqual(d,0.)
        for _ in range(3):
            s,m,d,_=self.a3_tick(s,support_side=2,foot_loads=[0.,300.],forward_progress=0.)
        self.assertEqual(m['loaded_switch'],1)
        self.assertEqual(m['gait_credit'],0)
        self.assertLessEqual(d,0.)
        s,m,d,good=self.a3_tick(s,tracking_yaw2=np.inf)
        self.assertFalse(good)
        self.assertEqual(d,0.)
        self.assertEqual(m['gait_controls'],0)

    def test_a3_strict_progress_is_signed_and_nominal_unchanged(self):
        s=a3_gait_initial(np)
        kwargs=dict(tracking_x2=0.,tracking_y2=0.,tracking_yaw2=0.,
                    slip=0.,forward_progress=.2,ctrl_excess=0.)
        _,_,up,good=self.a3_tick(s,strict_ticks=10,previous_ticks=9,**kwargs)
        _,_,down,_=self.a3_tick(s,strict_ticks=0,previous_ticks=10,**kwargs)
        self.assertTrue(good)
        self.assertGreater(up,0.)
        self.assertLess(down,0.)
        _,_,nominal,_=self.a3_tick(s,active=False,strict_ticks=10,previous_ticks=9,**kwargs)
        self.assertEqual(nominal,0.)

    def test_a3_relapse_cancels_potential_and_slip_cannot_earn_credit(self):
        s=a3_gait_initial(np)
        for _ in range(3):s,_,_,_=self.a3_tick(s)
        for _ in range(3):
            s,m,d,_=self.a3_tick(s,support_side=2,foot_loads=[0.,300.],slip=.3)
        self.assertEqual(m['loaded_switch'],1)
        self.assertEqual(m['gait_credit'],0)
        s,m,d,_=self.a3_tick(s,active=False,phase_active=True,
                            previous_ticks=20,previous_switches=1)
        self.assertAlmostEqual(float(d),-.15,places=6)
        self.assertEqual(m['gait_controls'],0)
        self.assertEqual(m['resume_reward_delta'],d)
        self.assertEqual(s['raw_last'],0)

    def a4_fixture(self,n=240):
        a=np.zeros((n,len(A4_TRACE_FIELDS)),np.float32)
        col={k:i for i,k in enumerate(A4_TRACE_FIELDS)}
        for k in ('valid','upright','resume'):a[:,col[k]]=1
        a[:,col['command_x']]=.2
        a[:,col['forward_progress']]=.2
        a[:,col['world_dx']]=.004
        a[:,col['slip']]=.05
        a[:,col['yaw_error']]=.24
        a[:,col['tracking_norm']]=.24
        for i in range(n):
            side=1+(i//10)%2
            a[i,col['support_side']]=side
            a[i,col['left_load_bw' if side==1 else 'right_load_bw']]=1.
        return a,col

    def test_a4_functional_motion_is_distinct_from_strict_and_excess(self):
        a,c=self.a4_fixture()
        out=a4_trace_report(np,a,'upright')
        self.assertTrue(out['primary_functional'])
        self.assertTrue(out['primary_functional_and_zero_excess'])
        self.assertFalse(out['strict_motion_witness'])
        a[17,c['ctrl_excess']]=.001
        out=a4_trace_report(np,a,'upright')
        self.assertTrue(out['primary_functional'])
        self.assertFalse(out['primary_functional_and_zero_excess'])

    def test_a4_crouch_windows_start_after_stabilization_no_cherry_pick(self):
        a,c=self.a4_fixture(350)
        a[49,c['stabilized']]=1
        a[:50,c['command_x']]=0
        a[60,c['nonfoot']]=1
        out=a4_trace_report(np,a,'crouch')
        self.assertEqual(out['start_tick'],50)
        self.assertFalse(out['primary_functional'])
        self.assertTrue(out['windows'][1]['functional_motion'])
        self.assertTrue(out['windows'][2]['functional_motion'])
        a[:,c['stabilized']]=0
        self.assertFalse(a4_trace_report(np,a,'crouch')['primary_functional'])

    def test_a4_terminal_dummy_and_stationary_cannot_pass(self):
        a,c=self.a4_fixture(200)
        a[199,c['done']]=1
        self.assertFalse(a4_trace_report(np,a,'upright')['primary_functional'])
        a[199,c['truncation']]=1
        self.assertTrue(a4_trace_report(np,a,'upright')['primary_functional'])
        a[199,c['fatal']]=1
        self.assertFalse(a4_trace_report(np,a,'upright')['primary_functional'])
        a[150:]=0
        self.assertFalse(a4_trace_report(np,a,'upright')['primary_functional'])
        a,c=self.a4_fixture()
        a[:,c['world_dx']]=0
        a[:,c['support_side']]=0
        self.assertFalse(a4_trace_report(np,a,'upright')['primary_functional'])

    def test_a4_reward_exact_outside_resume_and_bounded_signed_progress(self):
        args=dict(phase_active=True,terminal=False,relapse=False,success=False,
                  previous_ticks=10,next_ticks=11,previous_switches=0,next_switches=0)
        def run(**kw):
            return float(a4_aligned_reward(np,np.float32(-.3),np.float32(.02),
                **{k:np.asarray(v) for k,v in {**args,**kw}.items()}))
        self.assertAlmostEqual(run(phase_active=False),-.3,places=6)
        self.assertGreater(run(),.02)
        self.assertLess(run(relapse=True),.02)
        self.assertLess(run(terminal=True,success=True),0.)
        self.assertGreater(run(success=True),.4)

    def test_a4_trace_rejects_inconsistent_tracking_and_nonprefix(self):
        a,c=self.a4_fixture()
        a[0,c['tracking_norm']]=.01
        with self.assertRaisesRegex(ValueError,'TRACKING_IDENTITY'):a4_trace_report(np,a,'upright')
        a,c=self.a4_fixture()
        a[0,c['valid']]=0
        with self.assertRaisesRegex(ValueError,'PREFIX'):a4_trace_report(np,a,'upright')

    def a5_run(self,a):
        col={k:i for i,k in enumerate(A4_TRACE_FIELDS)}
        old=a5_window_initial(np);hits=[]
        for i,row in enumerate(a):
            d={k:row[j] for k,j in col.items()}
            old,pulse=a5_window_step(np,old,start=d['stabilized']>0,valid=d['valid']>0,
                terminal=d['done']>0,upright=d['upright']>0,nonfoot=d['nonfoot']>0,
                command=row[[col[k] for k in ('command_x','command_y','command_yaw')]],
                errors2=row[[col[k] for k in ('vx_error','vy_error','yaw_error')]]**2,
                dx=d['world_dx'],forward=d['forward_progress'],slip=d['slip'],
                excess=row[[col[k] for k in ('ctrl_excess','joint_excess')]],
                loads_bw=row[[col[k] for k in ('left_load_bw','right_load_bw')]],
                support_side=int(d['support_side']))
            if pulse:hits.append(i)
        return old,hits

    def test_a5_online_matches_fixed_host_window_and_one_shot(self):
        a,c=self.a4_fixture(350)
        a[49,c['stabilized']]=1;a[:50,c['command_x']]=0.
        old,hits=self.a5_run(a)
        self.assertEqual(hits,[249])
        self.assertTrue(old['accepted'])
        self.assertTrue(a4_trace_report(np,a,'crouch')['primary_functional_and_zero_excess'])
        self.assertFalse(a4_trace_report(np,a,'crouch')['strict_motion_witness'])

    def test_a5_failed_primary_window_cannot_retry_after_stabilization(self):
        a,c=self.a4_fixture(450)
        a[49,c['stabilized']]=1;a[:50,c['command_x']]=0.
        a[75,c['ctrl_excess']]=.001
        a[250,c['stabilized']]=1
        old,hits=self.a5_run(a)
        self.assertFalse(old['accepted']);self.assertTrue(old['finished']);self.assertEqual(hits,[])
        self.assertFalse(a4_trace_report(np,a,'crouch')['primary_functional_and_zero_excess'])

    def test_a5_terminal_or_no_load_does_not_grant_functional(self):
        a,c=self.a4_fixture(300);a[0,c['stabilized']]=1
        for bad in ('done','nonfoot'):
            b=a.copy();b[100,c[bad]]=1
            self.assertFalse(self.a5_run(b)[0]['accepted'])
        a[:,[c['left_load_bw'],c['right_load_bw']]]=0.
        self.assertFalse(self.a5_run(a)[0]['accepted'])

    def test_a5_kneel_seed_is_distinct_and_no_reset_credit(self):
        old,ev=recovery_transition(np,recovery_initial(np),height=np.float32(.34),up=np.float32(.85),
            angular_speed=np.float32(0),tracking_error=np.float32(0),command_norm=np.float32(0),
            forward_progress=np.float32(0),nonfoot_ground_contact=np.asarray(True),
            both_feet=np.asarray(False),valid=np.asarray(True),reset=np.asarray(True),
            seeded_fallen_reset=np.asarray(False),support_side=np.int32(-1),kneel_seed=np.asarray(True))
        self.assertTrue(old['curriculum']);self.assertFalse(old['seeded_fall'])
        self.assertEqual(old['phase'],FALLEN);self.assertFalse(old['paid']);self.assertFalse(ev['success'])

    def test_b_load_transfer_requires_feet_not_only_shin_unloading(self):
        p=lambda feet,shins:b_kneel_potential(np,.5,.95,np.array(feet,np.float32),
                                              np.array(shins,np.float32),np.float32(300.))
        self.assertAlmostEqual(float(p([0,0],[150,150])),float(p([0,0],[0,0])),places=6)
        self.assertGreater(p([100,100],[0,0]),p([100,100],[150,150]))
        self.assertGreater(p([100,100],[0,0]),p([200,0],[0,0]))

    def test_b_progress_signed_terminal_and_inactive(self):
        def run(active=True,terminal=False,pre=.3,post=.5):
            return b_reward_terms(np,active=active,terminal=terminal,
                pre_potential=np.float32(pre),post_potential=np.float32(post),joint_excess=np.float32(0.))
        up,p=run();down,_=run(pre=.5,post=.3)
        self.assertGreater(up,0.);self.assertLess(down,0.);self.assertLess(up+down,0.)
        self.assertLess(run(terminal=True)[0],0.);self.assertEqual(run(active=False)[0],0.)
        self.assertEqual(p,0.)

    def test_b_actual_excess_penalty_monotonic_and_bounded(self):
        p=lambda e:b_reward_terms(np,active=False,terminal=False,
            pre_potential=np.float32(.3),post_potential=np.float32(.5),joint_excess=np.float32(e))[1]
        self.assertEqual(p(0),0.)
        self.assertTrue(0<p(.01)<p(.05)<p(.153)<p(1.)<.04)
        self.assertAlmostEqual(float(p(.05)),.02,places=6)

    def test_b2_wrist_pitch_authority_isolated_and_slew(self):
        rng=np.random.default_rng(2602131)
        limits=np.tile(np.array([-1.6,1.6],np.float32),(29,1))
        ctrl=np.tile(np.array([-1.5,1.5],np.float32),(29,1))
        wrist=np.array([20,27]);other=np.delete(np.arange(29),wrist)
        for _ in range(64):
            anchor=rng.uniform(-1.,1.,29).astype(np.float32)
            previous=anchor.copy()
            first=b2_wrist_pitch_target(np,anchor,anchor,previous,limits,ctrl)
            np.testing.assert_array_equal(first,anchor)
            for tick in range(20):
                target=b2_target(np,np.zeros(29,np.float32),anchor,previous,
                    rng.uniform(-1.,1.,29).astype(np.float32),limits,ctrl,.5,.95,tick)
                corrected=b2_wrist_pitch_target(np,target,anchor,previous,limits,ctrl)
                np.testing.assert_array_equal(corrected[other],target[other])
                self.assertTrue(np.all(np.abs(corrected[wrist]-anchor[wrist])<=.500001))
                self.assertTrue(np.all(np.abs(corrected-previous)<=.100001))
                self.assertTrue(np.all((corrected>=ctrl[:,0])&(corrected<=ctrl[:,1])))
                previous=corrected

    def test_b2_joint_attribution_readback(self):
        import json
        from unittest.mock import patch
        from . import terrain_runtime as runtime
        b2_joint_attribution=runtime.b2_joint_attribution
        ranges=np.tile(np.array([-1.,1.],np.float32),(29,1))
        arrays={}
        for label in ('legacy','anchored'):
            q=np.zeros((3,2,36),np.float32)
            q[1,0,7+(20 if label=='legacy' else 27)]=np.float32(1.25)
            q[2,1,7+3]=np.float32(2.)
            live=np.array([[1,1],[1,1],[1,0]],bool)
            arrays[label+'_qpos']=q;arrays[label+'_live']=live
            arrays[label+'_joint_excess']=np.maximum(np.abs(q[...,7:])-1.,0.).max(-1)
        out=b2_joint_attribution(np,arrays,ranges)
        self.assertEqual(out['legacy']['peak_joint_index'],20)
        self.assertEqual(out['anchored']['peak_joint_index'],27)
        self.assertEqual(out['anchored']['peak_rad'],.25)
        self.assertEqual(out['anchored']['peak_tick'],1)
        self.assertEqual(out['anchored']['exceed_count_by_joint'][3],0)
        pin=dict(bytes=0,sha256='test')
        plan=dict(b2_r3_evidence=dict(constraint_pin=pin),b2_prior=dict(slot='/retained'),
                  recovery_check=dict(model_sha256='test-model'))
        receipt=dict(model_sha256='test-model',mjx=dict(jnt_range=[[0.,0.]]+ranges.tolist()))
        changed=ranges.copy()
        changed[0,1]+=.25
        self.assertEqual(b2_joint_attribution(np,arrays,changed),out)
        with patch.object(runtime,'read_pinned',return_value=json.dumps(receipt).encode()):
            np.testing.assert_array_equal(runtime.b2_admitted_joint_ranges(np,plan,ranges),ranges)
            with self.assertRaisesRegex(RuntimeError,'B2_JOINT_RANGE_BINDING'):
                runtime.b2_admitted_joint_ranges(np,plan,changed)
        arrays['anchored_joint_excess'][1,0]=0.
        with self.assertRaises(RuntimeError):b2_joint_attribution(np,arrays,ranges)

    def test_b2_target_reset_continuity_and_slew(self):
        q=np.zeros(29,np.float32);a=np.full(29,1.8,np.float32)
        limits=np.tile(np.array([-2.,2.],np.float32),(29,1))
        ctrl=np.tile(np.array([-1.9,1.9],np.float32),(29,1))
        first=b2_target(np,q,a,a,-np.ones(29,np.float32),limits,ctrl,.5,.95,0)
        np.testing.assert_array_equal(first,a)
        previous=first
        for tick in range(1,32):
            target=b2_target(np,q,a,previous,-np.ones(29,np.float32),limits,ctrl,.5,.95,tick)
            self.assertTrue(np.all(np.abs(target-previous)<=.100001))
            self.assertTrue(np.all((target>=ctrl[:,0])&(target<=ctrl[:,1])))
            previous=target
        self.assertLess(float(previous[0]),float(first[0]))

    def test_b2_target_standing_center_convergence(self):
        q=np.zeros(29,np.float32);a=np.full(29,1.8,np.float32)
        bounds=np.tile(np.array([-2.,2.],np.float32),(29,1));action=np.zeros_like(q)
        previous=a
        for tick in range(1,32):
            previous=b2_target(np,q,a,previous,action,bounds,bounds,.65,1.,tick)
        np.testing.assert_allclose(previous,q,atol=1e-6)

    def test_b2_first_foot_progress_and_unloading_guard(self):
        p=lambda feet,shins:b2_kneel_potential(np,.5,.95,np.array(feet,np.float32),
                                              np.array(shins,np.float32),np.float32(300.))
        self.assertAlmostEqual(float(p([0,0],[150,150])),float(p([0,0],[0,0])),places=6)
        self.assertGreater(p([100,0],[100,100]),p([0,0],[150,150]))
        self.assertGreater(p([100,100],[0,0]),p([100,0],[100,100]))
        self.assertAlmostEqual(float(p([100,0],[100,100])),float(p([0,100],[100,100])),places=6)

    def test_b2_non_kneel_potential_parity(self):
        rng=np.random.default_rng(2602121)
        for _ in range(256):
            h,up=np.float32(rng.uniform(.1,.8)),np.float32(rng.uniform(-1.,1.))
            f,s=rng.uniform(0,300,2).astype(np.float32),rng.uniform(0,300,2).astype(np.float32)
            bw=np.float32(300.)
            np.testing.assert_array_equal(b2_kneel_potential(np,h,up,f,s,bw,kneel=False),
                                          b_kneel_potential(np,h,up,f,s,bw))

    def test_b2_shared_probe_exact_operands(self):
        from .terrain_runtime import b2_verify_shared_probe
        n,h=8,4
        common=dict(initial_qpos=np.zeros((n,36),np.float32),initial_qvel=np.zeros((n,35),np.float32),
            initial_ctrl=np.zeros((n,29),np.float32),initial_anchor=np.zeros((n,29),np.float32),
            initial_obs=np.zeros((n,8),np.float32),initial_privileged_obs=np.zeros((n,12),np.float32),
            initial_rng=np.zeros((n,2),np.uint32),initial_command=np.zeros((n,3),np.float32),
            initial_seed_index=np.repeat(np.arange(4,dtype=np.int32),2),
            initial_clock=np.zeros(n,np.int32),initial_tick=np.zeros(n,np.int32),
            initial_metric__terrain_valid=np.ones(n,np.float32))
        arrays={'reset_'+k:v.copy() for k,v in common.items()}
        for label in ('legacy','anchored'):
            arrays.update({label+'_'+k:v.copy() for k,v in common.items()})
            arrays[label+'_live']=np.ones((h,n),bool)
            arrays[label+'_mapping_enabled']=np.full((h,n),label=='anchored',bool)
            arrays[label+'_action']=np.zeros((h,n,29),np.float32)
        c=dict(lanes=n,controls=h)
        self.assertTrue(b2_verify_shared_probe(np,arrays,c)['first_action_exact'])
        for key,ix,value in (
            ('anchored_initial_obs',(0,0),1.),
            ('anchored_initial_ctrl',(0,0),np.float32(-0.)),
            ('anchored_initial_metric__terrain_valid',(0,),np.nan),
            ('anchored_initial_rng',(0,0),1),
            ('anchored_action',(0,0,0),.1),
            ('anchored_mapping_enabled',(0,0),False)):
            old=arrays[key][ix].copy()
            arrays[key][ix]=value
            with self.assertRaises(RuntimeError):b2_verify_shared_probe(np,arrays,c)
            arrays[key][ix]=old
        self.assertTrue(b2_verify_shared_probe(np,arrays,c)['shared_reset'])

    def test_b2_wrapped_clock_active_prefix(self):
        from .terrain_runtime import b2_verify_probe_clock
        live=np.array([[1,1],[1,1],[1,0],[1,0]],bool)
        clock=np.array([[1,1],[2,2],[3,1],[4,1]],np.int32)
        truncation=np.zeros_like(clock)
        b2_verify_probe_clock(np,live,clock,truncation,4,2)
        clock[2,0]=0
        with self.assertRaises(RuntimeError):
            b2_verify_probe_clock(np,live,clock,truncation,4,2)
        clock[2,0]=3;truncation[3,0]=1
        with self.assertRaises(RuntimeError):
            b2_verify_probe_clock(np,live,clock,truncation,4,2)
        truncation[3,0]=0;live[3,1]=True
        with self.assertRaises(RuntimeError):
            b2_verify_probe_clock(np,live,clock,truncation,4,2)

    def test_b2_probe_fail_closed(self):
        from .terrain_runtime import b2_probe_report
        n,h=2,8
        c=dict(lanes=n,controls=h,foot_load_bw=.1,required_consecutive_loaded_controls=5,
            first_jump_rad=.1,first_target_tolerance=1e-6,slew_rad=.1,slew_tolerance=1e-6,
            height_gain_m=.02,foot_coverage_gain=.05)
        arrays={}
        for label in ('legacy','anchored'):
            anchored=label=='anchored'
            data=dict(live=np.ones((h,n),bool),valid=np.ones((h,n),bool),
                done=np.zeros((h,n)),fatal=np.zeros((h,n)),stabilized=np.zeros((h,n)),
                ctrl=np.full((h,n,29),0. if anchored else .2,np.float32),
                initial_ctrl=np.zeros((n,29),np.float32),initial_qpos=np.zeros((n,36),np.float32),
                initial_qvel=np.zeros((n,35),np.float32),lower=np.full((n,29),-1.),
                upper=np.ones((n,29)),qpos=np.zeros((h,n,36)),qvel=np.zeros((h,n,35)),
                action=np.zeros((h,n,29)),force=np.zeros((h,n,29)),
                height=np.full((h,n),.53 if anchored else .5),up=np.ones((h,n)),
                feet=np.full((h,n,2),40. if anchored else 0.),shins=np.zeros((h,n,2)),
                bw=np.full((h,n),300.),joint_excess=np.zeros((h,n)),ctrl_excess=np.zeros((h,n)))
            arrays.update({label+'_'+k:v for k,v in data.items()})
        self.assertTrue(b2_probe_report(np,arrays,c)['accepted'])
        arrays['anchored_ctrl'][3,0,0]=.2
        self.assertFalse(b2_probe_report(np,arrays,c)['accepted'])
        arrays['anchored_ctrl'][3,0,0]=0.
        arrays['anchored_joint_excess'][3,0]=.01
        self.assertFalse(b2_probe_report(np,arrays,c)['accepted'])
        arrays['anchored_joint_excess'][3,0]=0.
        arrays['anchored_valid'][3,0]=False
        self.assertFalse(b2_probe_report(np,arrays,c)['accepted'])
        arrays['anchored_valid'][3,0]=True
        arrays['anchored_initial_qpos'][0,0]=.01
        self.assertFalse(b2_probe_report(np,arrays,c)['accepted'])
        arrays['anchored_initial_qpos'][0,0]=0.
        arrays['anchored_initial_ctrl'][0,0]=np.nan
        report=b2_probe_report(np,arrays,c)
        self.assertFalse(report['accepted'])
        import json
        json.dumps(report,allow_nan=False)
        arrays['anchored_initial_ctrl'][0,0]=0.
        arrays['anchored_stabilized'][4,0]=1
        arrays['anchored_ctrl'][5:,0,0]=.2
        report=b2_probe_report(np,arrays,c)
        self.assertEqual(report['arms']['anchored']['post_stabilization_exit_controls'],1)
        self.assertAlmostEqual(report['arms']['anchored']['post_stabilization_exit_jump_rad'],.2,places=6)

    def test_b2_parent_selection_retention_before_kneel_rank(self):
        from .terrain_runtime import b2_select_parent
        parents=[dict(label=x) for x in ('P','GOOD','BAD')]
        rows=[]
        for p in parents:
            label=p['label']
            for case in ('kneel_development','crouch_retention','flat_retention','uphill_retention','downhill_retention'):
                for i in range(4):
                    kneel=case=='kneel_development'
                    rows.append(dict(policy=label,case=case,finite=True,
                        survived=True,durable_functional=label!='BAD',
                        gait_cycle=dict(primary_functional=label!='BAD',primary_functional_and_zero_excess=label!='BAD'),
                        events=dict(command_protocol_fault=0,stabilized=int(kneel and label!='P'),
                            functional_handoff=0,fatal=0,b_kneel_loaded_feet=10 if kneel else 0),
                        active_controls=100,mean_ctrl_excess=0.,mean_joint_excess=0.,
                        tracking_rmse=[.1,.1,.1],max_height_up_target_span=[.5,.9,1.]))
        chosen,reports=b2_select_parent(np,rows,parents)
        self.assertEqual(chosen,parents[1])
        self.assertFalse(reports[2]['eligible'])
        self.assertIn('crouch_durable_functional',reports[2]['reasons'])
        self.assertIn('uphill_retention_primary_functional',reports[2]['reasons'])
        rows[0]['tracking_rmse'][0]=float('nan')
        with self.assertRaises(RuntimeError):b2_select_parent(np,rows,parents)

    def test_slope_sign(self):
        for deg in (0,5,-5,10,-10,15,-15):
            w,x,y,z=slope_quaternion(deg)
            self.assertAlmostEqual(w*w+x*x+y*y+z*z,1.)
            self.assertAlmostEqual(2*w*y,-math.sin(math.radians(deg)))
            self.assertAlmostEqual(plane_height(1,0,0,deg),math.tan(math.radians(deg)))
        with self.assertRaises(ValueError):slope_quaternion(21)
        with self.assertRaises(ValueError):slope_quaternion(float('nan'))

    def test_reset_rigid_geometry_and_flat_identity(self):
        from types import SimpleNamespace
        q=np.zeros(36,np.float32);q[:3]=[.31,-.2,.75];q[3]=1.
        v=np.arange(35,dtype=np.float32)*.01
        for deg in (0,5,-5,10,-10,15,-15):
            model=SimpleNamespace(geom_quat=np.array([slope_quaternion(deg)],np.float32),
                                  geom_pos=np.zeros((1,3),np.float32))
            a,b=rotate_reset(np,model,0,q,v)
            n=plane_normal(np,model.geom_quat[0])
            self.assertAlmostEqual(float(n@a[:3]),float(q[2]),places=6)
            self.assertAlmostEqual(float(local_height(np,model,0,a[:3])*n[2]),float(q[2]),places=6)
            self.assertAlmostEqual(float(np.linalg.norm(a[3:7])),1.,places=6)
            self.assertTrue(np.array_equal(a[7:],q[7:]))
            self.assertTrue(np.array_equal(b[3:],v[3:]))
            self.assertAlmostEqual(float(np.linalg.norm(b[:3])),float(np.linalg.norm(v[:3])),places=6)
            if deg==0:
                self.assertEqual(a.tobytes(),q.tobytes())
                self.assertEqual(b.tobytes(),v.tobytes())
        angles=slope_assignment(np,8192)
        self.assertEqual(len(angles),8192)
        self.assertEqual({int(k):int((angles==k).sum()) for k in (0,5,-5,10,-10)},
                         {0:3280,5:1230,-5:1228,10:1227,-10:1227})

    def test_no_stationary_or_turn_only_resume_credit(self):
        s,_=self.fallen(recovery_initial(np))
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        self.assertEqual(s['phase'],STABILIZE)
        for _ in range(6):
            s,r=self.tick(s,forward_progress=0.)
            self.assertFalse(r['success'])
        self.assertEqual(s['tracking'],0)
        for k in range(4):s,r=self.tick(s,both_feet=False,support_side=1+k%2)
        self.assertTrue(r['physical_fall_success'])

    def tick(self,old,**kw):
        args=dict(height=.75,up=.98,angular_speed=.1,tracking_error=.05,
                  command_norm=.3,forward_progress=.25,nonfoot_ground_contact=False,both_feet=True,
                  valid=True,reset=False,seeded_fallen_reset=False,support_side=0)
        args.update(kw)
        return recovery_transition(np,old,**{k:np.asarray(v) for k,v in args.items()},
                                  spec=RecoverySpec(stable_ticks=3,resume_ticks=4,recovery_timeout_ticks=20))

    def fallen(self,old,**kw):
        return self.tick(old,height=.2,up=.1,nonfoot_ground_contact=True,both_feet=False,support_side=-1,**kw)

    def test_real_fall_then_resume(self):
        s=recovery_initial(np)
        for _ in range(10):
            s,r=self.tick(s)
            self.assertFalse(r['success'])
        s,r=self.fallen(s)
        self.assertTrue(r['fall_event'])
        self.assertEqual(s['phase'],FALLEN)
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        self.assertEqual(s['phase'],STABILIZE)
        for k in range(4):
            s,r=self.tick(s,both_feet=False,support_side=1+k%2)
            self.assertEqual(bool(r['success']),k==3)
        self.assertTrue(r['physical_fall_success'])
        self.assertEqual(s['phase'],RESUMED)
        s,r=self.tick(s)
        self.assertFalse(r['success'])

    def test_no_sliding_success_without_alternating_support(self):
        s,_=self.fallen(recovery_initial(np))
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        for _ in range(8):
            s,r=self.tick(s,both_feet=False,support_side=1)
            self.assertFalse(r['success'])
        self.assertEqual(s['switches'],0)
        self.assertGreaterEqual(s['tracking'],4)
        for k in range(2):s,r=self.tick(s,both_feet=False,support_side=2-k)
        self.assertTrue(r['physical_fall_success'])
        self.assertEqual(s['switches'],2)

    def test_reset_is_not_recovery(self):
        s,_=self.fallen(recovery_initial(np))
        s,r=self.tick(s,reset=True)
        self.assertEqual(s['phase'],FLAT)
        self.assertFalse(r['success'])
        for _ in range(10):s,r=self.tick(s)
        self.assertFalse(r['success'])

    def test_seeded_fall_and_invalid(self):
        s,r=self.fallen(recovery_initial(np),reset=True,seeded_fallen_reset=True)
        self.assertFalse(r['fall_event'])
        self.assertTrue(s['seeded_fall'])
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        for k in range(4):s,r=self.tick(s,both_feet=False,support_side=1+k%2)
        self.assertTrue(r['seeded_getup_success'])
        self.assertFalse(r['physical_fall_success'])
        s,r=self.tick(s,valid=False)
        self.assertTrue(r['fatal'])
        self.assertFalse(r['success'])

    def test_relapse_timeout_and_budget(self):
        s,_=self.fallen(recovery_initial(np))
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        s,r=self.fallen(s)
        self.assertEqual(s['phase'],FALLEN)
        self.assertEqual(s['tracking'],0)
        for _ in range(20):s,r=self.fallen(s)
        self.assertTrue(r['timeout'])
        self.assertFalse(r['success'])
        c=development_contract()
        self.assertEqual(c['envs']*c['unroll'],c['steps_per_rollout'])
        self.assertEqual(c['minibatches']*c['epochs'],c['updates_per_rollout'])
        self.assertFalse(c['runtime_authorized'])


    def test_b3_bridge_side_physical_load(self):
        from .terrain_recovery import b3_bridge_side
        self.assertEqual(int(b3_bridge_side(np,np.array([100.,0.]),np.array([0.,90.]),300.)),0)
        self.assertEqual(int(b3_bridge_side(np,np.array([0.,100.]),np.array([90.,0.]),300.)),1)
        for feet,shins in (([100.,100.],[0.,90.]),([0.,0.],[100.,100.]),
                            ([100.,0.],[90.,0.]),([100.,0.],[90.,90.])):
            self.assertEqual(int(b3_bridge_side(np,np.array(feet),np.array(shins),300.)),-1)

    def test_b3_support_potential_and_non_kneel_identity(self):
        from .terrain_recovery import b3_kneel_potential
        zero=np.zeros(2)
        self.assertEqual(float(b3_kneel_potential(np,.65,1.,zero,zero,300.)),0.)
        support=b3_kneel_potential(np,.50,.9,np.array([100.,0.]),np.array([0.,90.]),300.)
        unsupported=b3_kneel_potential(np,.50,.9,zero,zero,300.)
        self.assertGreater(float(support),float(unsupported))
        wrong=np.array([1.,-.4])
        self.assertEqual(b3_kneel_potential(np,.50,.9,np.array([100.,90.]),zero,300.,foot_up=wrong),
                         b3_kneel_potential(np,.50,.9,np.array([100.,0.]),zero,300.))
        rng=np.random.default_rng(19)
        for _ in range(32):
            h,up=rng.uniform(.20,.75),rng.uniform(-1.,1.)
            feet,shins=rng.uniform(0.,300.,2),rng.uniform(0.,300.,2)
            self.assertEqual(b3_kneel_potential(np,h,up,feet,shins,300.,kneel=False,foot_up=wrong),
                             b2_kneel_potential(np,h,up,feet,shins,300.,kneel=False))

    def test_b3_sampling_fixed_cached_strata(self):
        from types import SimpleNamespace
        from .terrain_recovery import b3_sample_bank_index
        fake=SimpleNamespace(random=SimpleNamespace(randint=lambda key,shape,lo,hi:key))
        indices=np.array([b3_sample_bank_index(fake,np,i,g) for g in range(4) for i in range(4)])
        np.testing.assert_array_equal(np.bincount(indices,minlength=12),
                                      np.array([1]*8+[2]*4))

    def test_b3_probe_bank_binding(self):
        from .terrain_runtime import b3_verify_probe_bank
        bank=dict(qpos=np.arange(144,dtype=np.float32).reshape(4,36),
                  qvel=np.arange(140,dtype=np.float32).reshape(4,35),
                  ctrl=np.arange(116,dtype=np.float32).reshape(4,29))
        ids=np.array([0,1,2,3,1,0,3,2],np.int32)
        arrays=dict(reset_initial_seed_index=ids,reset_initial_qpos=bank['qpos'][ids].copy(),
                    reset_initial_qvel=bank['qvel'][ids].copy(),reset_initial_ctrl=bank['ctrl'][ids].copy())
        arrays['reset_initial_qpos'][:,:2]+=1.
        b3_verify_probe_bank(np,arrays,bank)
        arrays['reset_initial_ctrl'][0,0]+=.01
        with self.assertRaisesRegex(RuntimeError,'B3_PROBE_BANK_BINDING'):
            b3_verify_probe_bank(np,arrays,bank)

    def test_b3_bridge_admission_fails_closed(self):
        from .terrain_runtime import b3_probe_report
        n,h=2,8
        probe=dict(lanes=n,controls=h,foot_load_bw=.1,required_consecutive_loaded_controls=5,
            first_jump_rad=.1,first_target_tolerance=1e-6,slew_rad=.1,slew_tolerance=1e-6,
            height_gain_m=.02,foot_coverage_gain=.05)
        contract=dict(minimum_support_bw=.5,minimum_support_coverage=.5,comparison_tolerance=1e-6)
        feet=np.array([[100.,0.],[0.,100.]],np.float32)
        shins=np.array([[0.,90.],[90.,0.]],np.float32)
        arrays=dict(reset_initial_seed_index=np.array([0,1],np.int32))
        metrics=dict(terrain_bodyweight_n=np.full(n,300.),terrain_left_normal_n=feet[:,0],
                     terrain_right_normal_n=feet[:,1],terrain_left_shin_n=shins[:,0],
                     terrain_right_shin_n=shins[:,1],terrain_ground_normal_n=np.full(n,190.),
                     terrain_other_ground_n=np.zeros(n),terrain_other_ground_active=np.zeros(n))
        arrays.update({'reset_initial_metric__'+k:v for k,v in metrics.items()})
        for label in ('legacy','anchored'):
            data=dict(live=np.ones((h,n),bool),valid=np.ones((h,n),bool),
                done=np.zeros((h,n)),fatal=np.zeros((h,n)),stabilized=np.zeros((h,n)),
                ctrl=np.full((h,n,29),.2 if label=='legacy' else 0.,np.float32),
                initial_ctrl=np.zeros((n,29),np.float32),initial_qpos=np.zeros((n,36),np.float32),
                initial_qvel=np.zeros((n,35),np.float32),lower=np.full((n,29),-1.),
                upper=np.ones((n,29)),qpos=np.zeros((h,n,36)),qvel=np.zeros((h,n,35)),
                action=np.zeros((h,n,29)),force=np.zeros((h,n,29)),height=np.full((h,n),.46),
                up=np.ones((h,n)),feet=np.broadcast_to(feet,(h,n,2)).copy(),
                shins=np.broadcast_to(shins,(h,n,2)).copy(),bw=np.full((h,n),300.),
                joint_excess=np.zeros((h,n)),ctrl_excess=np.zeros((h,n)),
                other_ground=np.zeros((h,n)),other_active=np.zeros((h,n)))
            arrays.update({label+'_'+k:v for k,v in data.items()})
        result=b3_probe_report(np,arrays,probe,contract)
        self.assertTrue(result['accepted'])
        self.assertFalse(result['b2_historical_scorer_on_bridge']['progress'])
        arrays['anchored_other_active'][:5]=1
        self.assertFalse(b3_probe_report(np,arrays,probe,contract)['gates']['support_retention'])
        arrays['anchored_other_active'][:]=0
        arrays['anchored_joint_excess'][0,0]=.01
        self.assertFalse(b3_probe_report(np,arrays,probe,contract)['accepted'])
        arrays['anchored_joint_excess'][0,0]=0.
        arrays['reset_initial_metric__terrain_left_normal_n'][0]=0.
        with self.assertRaisesRegex(RuntimeError,'B3_NATIVE_BRIDGE_LOADS'):
            b3_probe_report(np,arrays,probe,contract)


    def test_b3_seed_bounds_interior_without_model_mutation(self):
        from .terrain_recovery import b3_seed_bounds
        lo=np.full(29,-1.);hi=np.full(29,1.);lo[0]=-.15;hi[0]=.15
        old_lo=lo.copy();old_hi=hi.copy()
        a,b=b3_seed_bounds(np,lo,hi)
        np.testing.assert_array_equal(lo,old_lo);np.testing.assert_array_equal(hi,old_hi)
        np.testing.assert_allclose(a[1:],-.88)
        np.testing.assert_allclose(b[1:],.88)
        self.assertAlmostEqual(a[0],-.075);self.assertAlmostEqual(b[0],.075)
        hi[0]=-.04
        with self.assertRaisesRegex(ValueError,'B3_SEED_INTERIOR'):
            b3_seed_bounds(np,lo,hi)

    def test_b3_bridge_order_independent_side_completion(self):
        from .terrain_recovery import b3_bridge_order
        for sides in ([0,0,1,1],[1,1,0,0],[1,0,0,1],[0,1,0,1]):
            order=b3_bridge_order(sides)
            self.assertEqual([sides[i] for i in order],[0,1,0,1])
            self.assertEqual(sorted(order),list(range(4)))
        for sides in ([0,0,0,1],[1,1,1,1],[0,1],[-1,0,1,1]):
            with self.assertRaisesRegex(ValueError,'B3_BRIDGE_BALANCE'):
                b3_bridge_order(sides)

    def test_b3_static_target_affine_inverse_and_no_mutation(self):
        from .terrain_recovery import b3_static_target
        rng=np.random.default_rng(2602180)
        gear=rng.choice([-2.,-1.,1.,2.],29)
        gain=rng.uniform(30.,200.,29)
        bias=np.column_stack((rng.uniform(-2.,2.,29),-gain,rng.uniform(-5.,0.,29)))
        length=rng.uniform(-.20,.20,29);velocity=rng.uniform(-.1,.1,29)
        desired=rng.uniform(-.6,.6,29)
        tau=gear*(gain*desired+bias[:,0]+bias[:,1]*length+bias[:,2]*velocity)
        lo=np.full(29,-1.);hi=np.full(29,1.);copy=tau.copy()
        target=b3_static_target(np,tau,gear,gain,bias,length,velocity,lo,hi)
        np.testing.assert_allclose(target,desired,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(tau,copy)
        np.testing.assert_array_equal(lo,np.full(29,-1.))
        np.testing.assert_array_equal(hi,np.full(29,1.))

    def test_b3_static_target_saturation_and_fail_closed(self):
        from .terrain_recovery import b3_static_target
        g=np.ones(29);gain=np.full(29,50.)
        bias=np.column_stack((np.zeros(29),-gain,np.zeros(29)))
        zero=np.zeros(29);lo=np.full(29,-1.);hi=np.full(29,1.)
        target=b3_static_target(np,np.where(np.arange(29)%2,1e4,-1e4),
                                g,gain,bias,zero,zero,lo,hi)
        np.testing.assert_allclose(target,np.where(np.arange(29)%2,.94,-.94),rtol=0,atol=1e-12)
        for bad in (np.zeros(29),np.full(29,np.nan)):
            with self.assertRaisesRegex(ValueError,'B3_STATIC_ACTUATOR_OPERANDS'):
                b3_static_target(np,zero,bad,gain,bias,zero,zero,lo,hi)
        with self.assertRaisesRegex(ValueError,'B3_STATIC_ACTUATOR_OPERANDS'):
            b3_static_target(np,zero,g,np.zeros(29),bias,zero,zero,lo,hi)
        with self.assertRaisesRegex(ValueError,'B3_STATIC_ACTUATOR_OPERANDS'):
            b3_static_target(np,zero,g,gain,bias,zero,zero,lo,lo+.10)

    def test_b3_limit_guard_anchor_and_slew(self):
        from .terrain_recovery import b3_bridge_limit_target
        r=np.tile(np.array([-1.,1.]),(29,1))
        rng=np.random.default_rng(2602190)
        for _ in range(64):
            anchor=rng.uniform(-.9,.9,29);prev=anchor.copy()
            for tick in range(16):
                q=rng.uniform(-1.2,1.2,29);v=rng.uniform(-10.,10.,29)
                target=rng.uniform(-1.,1.,29)
                got=b3_bridge_limit_target(np,target,anchor,prev,q,v,r,r,tick)
                if tick==0:np.testing.assert_array_equal(got,anchor)
                self.assertTrue(np.all(np.abs(got-prev)<=.1+1e-12))
                self.assertTrue(np.all(np.abs(got)<=1.))
                self.assertTrue(np.all(np.abs(got[[20,27]]-anchor[[20,27]])<=.5+1e-12))
                prev=got

    def test_b3_limit_guard_predictive_braking(self):
        from .terrain_recovery import b3_bridge_limit_target
        r=np.tile(np.array([-1.,1.]),(29,1))
        z=np.zeros(29)
        for direction in (-1.,1.):
            q=np.full(29,direction*.85);v=np.full(29,direction*4.)
            prev=np.full(29,direction*.90);target=np.full(29,direction*.99)
            anchor=prev.copy()
            result=b3_bridge_limit_target(np,target,anchor,prev,q,v,r,r,1)
            self.assertTrue(np.all(direction*(result-prev)<0.))
            self.assertTrue(np.all(direction*result<.90))
        result=b3_bridge_limit_target(np,z,z,z,z,z,r,r,1)
        np.testing.assert_array_equal(result,z)

    def test_b3_limit_guard_narrow_joint_intersection(self):
        from .terrain_recovery import b3_bridge_limit_target
        j=np.tile(np.array([-.2,.2]),(29,1))
        c=np.tile(np.array([-.1,.15]),(29,1))
        z=np.zeros(29)
        prev=np.full(29,.12);target=np.full(29,.15)
        result=b3_bridge_limit_target(np,target,z,prev,prev,np.ones(29)*4.,j,c,1)
        self.assertTrue(np.all(result>=-.1))
        self.assertTrue(np.all(result<=.15))
        self.assertTrue(np.all(np.abs(result-prev)<=.10+1e-12))
        self.assertTrue(np.all(result<prev))

    def test_b3_transfer_guard_anchor_and_slew(self):
        from .terrain_recovery import b3_support_transfer_target
        rng=np.random.default_rng(2602200)
        r=np.tile(np.array([-1.,1.]),(29,1))
        for _ in range(24):
            anchor=rng.uniform(-.85,.85,29);prev=anchor.copy()
            for tick in range(65):
                q=rng.uniform(-1.1,1.1,29);v=rng.uniform(-12.,12.,29)
                h=.50 if tick<32 else .66
                got=b3_support_transfer_target(np,np.zeros(29),anchor,prev,
                    rng.uniform(-1.,1.,29),q,v,r,r,h,.95,tick,
                    np.array([160.,100.]),np.array([0.,80.]),327.,
                    rng.uniform(-.5,.5,3),rng.uniform(-2.,2.,3))
                if tick==0:np.testing.assert_array_equal(got,anchor)
                self.assertTrue(np.all(np.abs(got-prev)<=(.02 if tick<32 else .10)+1e-12))
                self.assertTrue(np.all(np.abs(got)<=1.))
                self.assertTrue(np.all(np.abs(got[[20,27]]-anchor[[20,27]])<=.5+1e-12))
                prev=got

    def test_b3_transfer_guard_support_motion_and_nonzero_residual(self):
        from .terrain_recovery import b3_support_transfer_target
        r=np.tile(np.array([-1.,1.]),(29,1));z=np.zeros(29)
        def target(feet,shins,lin,ang):
            return b3_support_transfer_target(np,z,z,z,np.full(29,.01),z,z,r,r,
                .50,.95,20,np.array(feet),np.array(shins),327.,np.array(lin),np.array(ang))
        stable=target([200.,0.],[0.,127.],[0.,0.,0.],[0.,0.,0.])
        moving=target([200.,0.],[0.,127.],[1.,0.,0.],[0.,3.,0.])
        unloaded=target([0.,0.],[0.,0.],[0.,0.,0.],[0.,0.,0.])
        self.assertTrue(np.all(stable>moving))
        self.assertTrue(np.all(moving>unloaded))
        self.assertTrue(np.all(unloaded>0.))

    def test_b3_transfer_guard_progress_and_bilateral_load(self):
        from .terrain_recovery import b3_support_transfer_target
        r=np.tile(np.array([-1.,1.]),(29,1));z=np.zeros(29)
        def target(h,feet):
            return b3_support_transfer_target(np,z,z,z,np.full(29,.10),z,z,r,r,
                h,.95,50,np.array(feet),np.zeros(2),327.,np.zeros(3),np.zeros(3))
        low=target(.50,[165.,162.]);high_single=target(.65,[327.,0.])
        high_both=target(.65,[165.,162.])
        self.assertTrue(np.all(high_both>high_single))
        self.assertTrue(np.all(high_both>low))
        self.assertTrue(np.all(np.abs(high_both)<=.10+1e-12))

    def test_b4_exploratory_height_deferred_without_relabel(self):
        from .terrain_runtime import b4_exploratory_report,B4_REQUIRED_GATES
        gates={k:True for k in B4_REQUIRED_GATES};gates['height_retention']=False
        p=dict(accepted=False,gates=gates,arms={'anchored':dict(fatal=0,terminal=0,
            active_controls=512,mean_joint_excess=.001,max_joint_excess=.015)})
        c=dict(required_probe_gates=list(B4_REQUIRED_GATES),height_gate='deferred_to_independent_evaluation',
               required_anchored_controls=512)
        report=b4_exploratory_report(p,c)
        self.assertTrue(report['accepted'])
        self.assertFalse(report['historical_b3_accepted'])
        self.assertFalse(report['height_retention'])
        self.assertFalse(report['scientific_acceptance'])
        self.assertFalse(p['accepted'])
        self.assertFalse(p['gates']['height_retention'])

    def test_b4_exploratory_fails_each_physical_gate_and_incomplete_exposure(self):
        from .terrain_runtime import b4_exploratory_report,B4_REQUIRED_GATES
        c=dict(required_probe_gates=list(B4_REQUIRED_GATES),height_gate='deferred_to_independent_evaluation',
               required_anchored_controls=512)
        for failure in B4_REQUIRED_GATES+('fatal','terminal','active_controls'):
            gates={k:k!=failure for k in B4_REQUIRED_GATES};gates['height_retention']=False
            a=dict(fatal=int(failure=='fatal'),terminal=int(failure=='terminal'),
                   active_controls=511 if failure=='active_controls' else 512,
                   mean_joint_excess=.001,max_joint_excess=.015)
            self.assertFalse(b4_exploratory_report(dict(accepted=False,gates=gates,arms={'anchored':a}),c)['accepted'])
        gates={k:True for k in B4_REQUIRED_GATES};gates['height_retention']=False
        with self.assertRaisesRegex(RuntimeError,'B4_HISTORICAL_GATE_IDENTITY'):
            b4_exploratory_report(dict(accepted=True,gates=gates,arms={'anchored':a}),c)

    def test_b4_physical_trace_fixed_denominator_and_padding(self):
        from .terrain_runtime import b4_episode_physical
        c=dict(scientific_height_window_controls=4,support_minimum_bw=.5,other_ground_cap_bw=.01,
               physical_excess_tolerance_rad=1e-6)
        a=np.zeros((4,len(A4_TRACE_FIELDS)),np.float32)
        a[:2,A4_TRACE_FIELDS.index('valid')]=1
        a[1,A4_TRACE_FIELDS.index('joint_excess')]=.02
        p=np.array([[.5,1.,0.,0.],[.5,1.,0.,1.],[0.,0.,0.,0.],[0.,0.,0.,0.]],np.float32)
        r=b4_episode_physical(np,a,p,c)
        self.assertEqual(r['fixed_window_height_m'],.25)
        self.assertEqual(r['support_coverage'],.25)
        self.assertEqual(r['peak_height_m'],.5)
        self.assertEqual(r['joint_exceed_controls'],1)
        self.assertFalse(r['zero_excess_full_horizon'])
        p[3,0]=1.
        with self.assertRaisesRegex(RuntimeError,'B4_PHYSICAL_MASK'):
            b4_episode_physical(np,a,p,c)

    def test_transfer_credit_sustained_and_nonrepeatable(self):
        from .terrain_recovery import b3_transfer_credit
        initial=(.50,-.8,np.zeros((2,9),np.float32),np.zeros(9,np.float32),np.array([.7,.3]),
                 (np.zeros(2),.16,.10,np.zeros((4,3)),.50,np.array([0.,1.]),0.,.03),np.array([.16,.16]))
        def step(history,**changes):
            args=dict(active=True,height=.65,previous_height=.50,up=.95,feet=np.array([.6,.4]),
                      shins=np.zeros(2),foot_up=np.ones(2),plant=0,support=True,shin_gap=0.,shin_radius=.08,
                      shin_speed=0.,free_xyz=np.array([-.50,0.,0.]),com_xy=np.array([.16,0.]),stance_xy=np.zeros(2),knee_z=.25,dt=.02)
            state,(bonus,cost)=b3_transfer_credit(np,history,**dict(args,**changes))
            self.assertEqual(cost,0.)
            return state,bonus
        # Sustained inward movement permits rise and turn, with separate approach credit.
        history=initial
        for i in range(3):
            history,r=step(history,com_xy=np.array([.12,0.]),feet=np.array([.7,0.]),shins=np.array([0.,.3]))
            np.testing.assert_allclose(r,[.10,.05,0.,0.,0.,0.,.00625,0.] if i==2 else np.zeros(8))
        for i in range(3):
            history,r=step(history)
            np.testing.assert_allclose(r,[0.,0.,.10,.05,0.,0.,0.,0.] if i==2 else np.zeros(8))
        for ok in (False,True,True,True):
            history,r=step(history,support=ok)
            np.testing.assert_array_equal(r,0.)
        for changes in [dict(active=False),dict(support=False),dict(up=.45),dict(height=.49),
                        dict(foot_up=np.array([1.,-.1])),dict(feet=np.array([0.,1.])),
                        dict(previous_height=.61,height=.60),
                        dict(feet=np.array([.7,0.]),height=.50,foot_up=np.array([1.,-.8]))]:
            history=initial
            for _ in range(4):
                history,r=step(history,**changes)
                np.testing.assert_array_equal(r,0.)
        for plant in (0,1):
            history=initial
            for i in range(3):
                history,r=step(history,plant=plant,height=.50,feet=np.roll([1.,0.],plant),
                    foot_up=np.roll([1.,-.8],plant))
                np.testing.assert_allclose(r,[0.,0.,0.,0.,.025 if i==2 else 0.,0.,0.,0.])
            history=initial
            # A transient zero or a zero without clearance is not knee lift.
            for i,(load,shin,gap) in enumerate([(.85,.15,0.)]*3+[(.85,0.,.01),(.85,.15,0.)]+
                                              [(.85,0.,0.)]*3+[(.85,0.,.04)]*4):
                history,r=step(history,plant=plant,height=.50,shin_gap=gap,
                    feet=np.roll([load,0.],plant),shins=np.roll([0.,shin],plant),
                    foot_up=np.roll([1.,-.8],plant))
                np.testing.assert_allclose(r,[0.,0.,0.,0.,.0125 if i==2 else 0.,.025 if i==10 else 0.,0.,0.])
            history=initial
            # Contact with shin support, interrupted unloading, then stable
            # transfer. Repeating the same landing cannot pay again.
            for i,shin in enumerate((.2,.2,.2,0.,0.,.2,0.,0.,0.,.2,0.,0.,0.)):
                history,r=step(history,plant=plant,height=.50,
                    feet=np.roll([.55,.20],plant),shins=np.roll([0.,shin],plant),
                    foot_up=np.roll([1.,.75],plant))
                np.testing.assert_allclose(r,[0.,0.,.06 if i==2 else 0.,.03 if i==8 else 0.,0.,0.,0.,0.])
            history=initial
            for angle,expected in ((-.6,.2),(-.3,.3),(-.6,0.),(-.3,0.)):
                for _ in range(3):
                    history,r=step(history,plant=plant,height=.50,
                        feet=np.roll([.7,0.],plant),shins=np.roll([0.,.3],plant),
                        com_xy=np.array([.12,0.]),foot_up=np.roll([1.,angle],plant))
                self.assertEqual(r[0]+r[2]+r[3],0.)
                self.assertAlmostEqual(float(r[1]),.05*expected/1.8)
            self.assertEqual(r[1],0.)
            self.assertAlmostEqual(float(history[3][1]),.5/1.8)
        for load in (.05,.25):
            history=initial
            for _ in range(3):
                history,r=step(history,com_xy=np.array([.12,0.]),feet=np.array([load,0.]),shins=np.array([0.,1-load]))
            np.testing.assert_allclose(r,[.10*load/.7,.05*load/.25,0.,0.,0.,0.,.00625*load/.7,0.])

        # Compare genuine closure with a sliding stance foot and outward drift.
        for plant in (0,1):
            for mode in ('inward','slide','outward'):
                history=initial
                for i in range(1,4):
                    dx=.004*i
                    x={'inward':.16-dx,'slide':.16,'outward':.16+dx}[mode]
                    history,r=step(history,plant=plant,com_xy=np.array([x,0.]),
                        stance_xy=np.array([dx if mode=='slide' else 0.,0.]),
                        feet=np.roll([.85,0.],plant),shins=np.roll([0.,.15],plant),knee_z=.10)
                self.assertEqual(r[0],0.)  # pelvis rise alone
                self.assertAlmostEqual(float(r[6]),.05*.004/.16*.75 if mode=='inward' else 0.)
                self.assertAlmostEqual(float(r[4]),dict(inward=.0125,slide=.0125*.03/.042,outward=0.)[mode])
            # Isolated rotation/rise and stance slip do not advance the free foot.
            for x,slip,lat in ((-.50,0.,0.),(-.55,0.,0.),(-.50,-.05,0.),
                               (-.45,.05,0.),(-.45,0.,0.),(-.45,0.,.03)):
                history=initial
                for i in range(6):
                    history,r=step(history,plant=plant,free_xyz=np.array([x,0.,0.]),
                        stance_xy=np.array([slip,0.]),com_xy=np.array([.16,lat]),
                        feet=np.roll([.7,0.],plant),shins=np.roll([0.,.3],plant))
                    if x<=-.50 or slip or (i!=2 and not (i==3 and lat)):
                        np.testing.assert_allclose(r,0.,atol=1e-8)
                    else:
                        # The first window includes outward velocity. Once it
                        # stops, only the improvement to the record can pay.
                        first=.005*.03/(.03+lat+np.hypot(.16,lat)-.16)
                        self.assertAlmostEqual(float(r[7]),first if i==2 else .0025-first)
                        if lat:
                            np.testing.assert_array_equal(r[:7],0.)
                        else:
                            self.assertGreater(r[0],0.)
                            self.assertGreater(r[1],0.)
            for speed,expected in ((-.5,0.),(0.,.00625),(.5,.0125)):
                history=initial
                for _ in range(3):
                    history,r=step(history,plant=plant,com_xy=np.array([.12,0.]),shin_gap=.01,shin_speed=speed,
                                   feet=np.roll([1.,0.],plant),knee_z=.115)
                self.assertAlmostEqual(float(r[0]),.01)
                self.assertAlmostEqual(float(r[5]),expected)


    def test_bridge_retreat_cost_is_bounded_and_directional(self):
        from .terrain_recovery import b3_transfer_credit,B3_CREDIT_CAPS,B3_RETREAT_CAP
        self.assertAlmostEqual(sum(B3_CREDIT_CAPS.values())+B3_RETREAT_CAP,.50)
        for plant in (0,1):
            origin=(np.zeros(2),.16,.10,np.zeros((4,3)),.50,np.array([0.,1.]),0.,.03)
            history=(.5,-.8,np.zeros((2,9)),np.zeros(9),np.array([.7,.3]),origin,np.full(2,.16))
            total=0.
            # Two bad samples, reset by lost support. No reward for cycling
            # back to the same record. Only a worse joint retreat adds cost.
            for i,d in enumerate([.03]*2+[.03]+[.03]*3+[0.]*3+[.03]*3+[.09]*3):
                history,(parts,cost)=b3_transfer_credit(np,history,active=True,height=.5,
                    previous_height=.5,up=.95,feet=np.roll([.7,0.],plant),
                    shins=np.roll([0.,.3],plant),foot_up=np.roll([1.,-.8],plant),
                    plant=plant,support=i!=2,shin_gap=0.,shin_radius=.08,shin_speed=0.,
                    com_xy=np.array([.16+d,0.]),stance_xy=np.zeros(2),knee_z=.1,
                    dt=.02,free_xyz=np.array([-.5-d,0.,0.]))
                np.testing.assert_array_equal(parts,0.)
                self.assertAlmostEqual(float(cost),{5:.0125,14:.00625}.get(i,0.))
                total+=cost
            self.assertLess(total,B3_RETREAT_CAP)

    def test_transfer_bank_draws(self):
        from .terrain_recovery import b3_sample_bank_index
        from types import SimpleNamespace
        rng=SimpleNamespace(random=SimpleNamespace(randint=lambda key,shape,lo,hi:key))
        ids=[b3_sample_bank_index(rng,np,i,g,transfer=True) for g in range(8) for i in range(4)]
        self.assertEqual(ids,list(range(16))+list(range(16,20))*4)

    def test_cp3_transfer_requires_clean_bilateral_support(self):
        from .terrain_runtime import b4_episode_physical
        c=dict(scientific_height_window_controls=8,support_minimum_bw=.5,other_ground_cap_bw=.01,
               physical_excess_tolerance_rad=1e-6)
        a=np.zeros((8,len(A4_TRACE_FIELDS)),np.float32)
        p=np.zeros((8,14),np.float32)
        a[:7,A4_TRACE_FIELDS.index('valid')]=1
        a[:7,A4_TRACE_FIELDS.index('left_load_bw')]=.5
        a[1:7,A4_TRACE_FIELDS.index('right_load_bw')]=.5
        p[:7,1]=1
        p[0,-1]=.5
        p[1,-1]=.02
        p[1,1]=1.02
        p[4,3]=1
        a[5,A4_TRACE_FIELDS.index('joint_excess')]=.02
        p[:7,10:12]=1
        p[2,10]=-.32
        p[3,11]=0.
        report=b4_episode_physical(np,a,p,c,transfer=True)
        self.assertEqual((report['transfer_controls'],report['longest_transfer'],report['first_transfer']),(3,2,2))
        self.assertEqual(report['transfer_both_up_controls'],1)
        self.assertEqual(report['longest_oriented_transfer'],1)
        self.assertEqual(report['first_support_loss'],4)
        self.assertEqual(report['bilateral_both_up_controls'],report['bilateral_controls']-2)
        extended=np.pad(p,((0,0),(0,2)))
        extended[2,15]=.01
        measured=b4_episode_physical(np,a,extended,dict(c,shin_gap=True),transfer=True)
        self.assertEqual(measured['right_shin_gap_m'],dict(unloaded_samples=2,clear_samples=1,longest_clear=1))
        self.assertEqual(measured['transfer_controls'],report['transfer_controls'])
        p[2,-1]=.2
        with self.assertRaisesRegex(RuntimeError,'CP3_LOAD_ACCOUNTING'):
            b4_episode_physical(np,a,p,c,transfer=True)

    def test_b4_science_separate_no_automatic_promotion(self):
        from .terrain_runtime import b4_scientific_report
        plan=dict(recovery_eval_repeats=1,eval_horizon=4,eval_episodes=2,
            policies=['B4_PARENT','B4_R20'],a5_cases=[dict(label='bridge_heldout')],
            task=dict(recovery_spec=dict(upright_height=.65)),
            b4_contract=dict(physical_excess_tolerance_rad=1e-6,scientific_height_tolerance_m=1e-6,
                minimum_bridge_support_coverage=.5,science_comparison_tolerance=1e-6,
                minimum_strict_durable_episodes_per_recovery_case=1))
        def row(label,good):
            p=dict(active_controls=4,fixed_window_height_m=.7 if good else .5,
                   peak_height_m=.7 if good else .5,support_coverage=1.,
                   max_joint_excess_rad=0.,max_ctrl_excess_rad=0.,mean_joint_excess_rad=0.,
                   joint_exceed_controls=0,ctrl_exceed_controls=0,zero_excess_full_horizon=True)
            return dict(case='bridge_heldout',policy=label,b4_physical=p,active_controls=4,
                finite=True,survived=True,events=dict(fatal=0,stabilized=int(good),resume_controls=int(good)),
                functional_handoff=good,durable_functional=good,
                gait_cycle=dict(trace_lane=0,primary_functional=good,primary_functional_and_zero_excess=good),
                tracking_rmse=[0.,0.,0.])
        rows=[row('B4_PARENT',False),row('B4_R20',True)]
        report=b4_scientific_report(rows,plan)
        self.assertTrue(report['all_review_gates_met'])
        self.assertFalse(report['scientific_acceptance'])
        self.assertFalse(report['stage_c_authorized'])
        for i,r in enumerate(rows):
            r['mean_slip_mps']=.01
            r['b4_physical'].update(bilateral_controls=3,transfer_controls=i,longest_transfer=i,
                                    bilateral_both_up_controls=0,transfer_both_up_controls=0)
        pilot=dict(plan,cp3_pd=True)
        self.assertTrue(b4_scientific_report(rows,pilot)['all_review_gates_met'])
        paired=rows+[dict(r,gait_cycle=dict(r['gait_cycle'],trace_lane=1)) for r in rows]
        summary=b4_scientific_report(paired,dict(pilot,recovery_eval_repeats=2,eval_episodes=4))
        candidate=summary['cases']['bridge_heldout']['candidate']
        self.assertEqual((candidate['transfer_controls'],candidate['longest_transfer']),(2,1))
        for label in ('uphill_retention','downhill_retention'):
            slope=[dict(r,case=label) for r in rows]
            slope[1]['tracking_rmse']=[.3,0.,0.]
            review=b4_scientific_report(slope,dict(pilot,a5_cases=[dict(label=label)]))
            self.assertFalse(review['cases'][label]['gates']['tracking_retention'])
            self.assertFalse(review['all_review_gates_met'])
        rows[1]['b4_physical']['transfer_controls']=0
        self.assertFalse(b4_scientific_report(rows,pilot)['all_review_gates_met'])
        rows[1]['b4_physical']['fixed_window_height_m']=.4
        self.assertFalse(b4_scientific_report(rows,plan)['all_review_gates_met'])
        rows[1]['b4_physical']['fixed_window_height_m']=.7
        rows[1]['b4_physical']['zero_excess_full_horizon']=False
        self.assertFalse(b4_scientific_report(rows,plan)['all_review_gates_met'])


    def test_directional_mixed_key_selection(self):
        from types import SimpleNamespace
        from .stage_b_consolidated import balanced_keys
        # No native/JAX dispatch: deterministic surrogate for key plumbing.
        # The production callback determines -1/bridge global ids after
        # the same four pre-sampler splits; this catches accidental reindexing.
        random=SimpleNamespace(PRNGKey=lambda seed:seed,
            split=lambda key,n=2:np.asarray([key+1,key+2]) if n==2 else np.arange(n)+key,
            fold_in=lambda key,salt:key+salt,
            randint=lambda key,shape,lo,hi:lo+key%(hi-lo))
        fake=SimpleNamespace(random=random,vmap=lambda fn:lambda keys:np.array([fn(k) for k in keys]))
        seen=[]
        def selector(key):
            seen.append(int(key))
            offset=(key-4)%6
            return -1 if offset<2 else 16+offset-2
        selected=balanced_keys(fake,0,size=20,repeats=4,seed_index_fn=selector,required_indices=[16,17,18,19])
        np.testing.assert_array_equal(selected,np.concatenate([np.arange(i,i+24,6) for i in range(2,6)]))
        self.assertEqual(seen[0],4)
        self.assertEqual(len(set(selected)),16)
        with self.assertRaisesRegex(RuntimeError,'KEY_COVERAGE'):
            balanced_keys(fake,0,size=20,repeats=4,seed_index_fn=lambda k:-1,required_indices=[16,17,18,19])
        # Default behavior remains the legacy fixed-posture selector.
        legacy=balanced_keys(fake,0)
        np.testing.assert_array_equal((legacy+4+2601603+2)%4,np.arange(4))

    def test_directional_constructor_uses_training_lifecycle(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .stage_b_consolidated import directional_native
        import sys
        class EndBeforePhysics(Exception):pass
        calls=[]
        def factory(*args,**kwargs):
            def construct(**kw):
                calls.append(kw)
                # The existing native constructor only admits transfer reward
                # in mixed training; assert the exact call before native import.
                self.assertEqual(kw,dict(evaluation=None,recovery_mode='mixed',
                    bounded_nominal=True,training_lifecycle=True))
                raise EndBeforePhysics
            return construct
        rt=SimpleNamespace(environment_factory=factory)
        spec=dict(lanes=16,controls=96,reset_mode='mixed',evaluation=None,
                  randomized_physics=False,required_seed_indices=[16,17,18,19])
        bank=dict(qpos=np.zeros((20,36)))
        class DummyWrapper:pass
        modules={'brax.envs.wrappers.training':SimpleNamespace(EpisodeWrapper=DummyWrapper,VmapWrapper=DummyWrapper),
                 'm462_ppo_warmstart_run':SimpleNamespace(sample_gpu=lambda:None)}
        with patch.dict(sys.modules,modules):
            with self.assertRaises(EndBeforePhysics):
                directional_native(rt,dict(jax=None,jp=np),None,{},spec,bank,None)
            with self.assertRaisesRegex(RuntimeError,'DIRECTION_RESET_SCOPE'):
                directional_native(rt,dict(jax=None,jp=np),None,{},dict(spec,reset_mode='kneel'),bank,None)
        self.assertEqual(len(calls),1)

    def test_directional_r2_reader_matched_prefix_and_pose_conditioning(self):
        from .stage_b_consolidated import directional_report
        from .terrain_recovery import B3_CREDIT_CAPS
        h,n=8,16
        shape=(h,n)
        def arm():
            return dict(live=np.ones(shape,bool),valid=np.ones(shape,bool),done=np.zeros(shape),
                fatal=np.zeros(shape),protocol=np.zeros(shape),clock=np.broadcast_to(np.arange(1,h+1)[:,None],shape).copy(),
                truncation=np.zeros(shape),bw=np.ones(shape),feet=np.full(shape+(2,),.25),
                shins=np.full(shape+(2,),.25),other=np.zeros(shape),other_active=np.zeros(shape),
                joint_excess=np.zeros(shape),ctrl_excess=np.zeros(shape),com_gain=np.zeros(shape),
                foot_gain=np.zeros(shape),reward=np.zeros(shape),bonus=np.zeros(shape),cost=np.zeros(shape),
                parts=np.zeros(shape+(len(B3_CREDIT_CAPS),)),advantage=np.zeros(shape))
        arms={k:arm() for k in ('deterministic','stochastic','hold')}
        st=arms['stochastic'];hold=arms['hold'];hold.pop('advantage')
        for i in (0,12):
            st['com_gain'][0:3,i]=.002;st['foot_gain'][0:3,i]=.003
            st['bonus'][2,i]=.002;st['parts'][2,i,0]=.002;st['advantage'][2,i]=.1
        a={'initial_seed_index':np.repeat(np.arange(16,20),4)}
        a.update({k+'_'+x:y for k,z in arms.items() for x,y in z.items()})
        r=directional_report(a,horizon=h)
        self.assertEqual(r['recommended'],'REVIEW_PPO_ADMISSION')
        self.assertEqual(r['pose4_signal_lanes'],1)
        self.assertFalse(r['training_authorized'])
        # Lose support before the useful window, then regain: do not use
        # recontact as a matched-prefix benefit or as proof of mastery.
        hold['other'][1,12]=.2
        r=directional_report(a,horizon=h)
        self.assertEqual(r['recommended'],'HOLD_ROOTCAUSE_REVIEW')
        self.assertEqual(r['matched']['stochastic'][12]['matched_clean_prefix'],1)
        # A lane-local technical fault stays in the report and blocks PPO.
        st['valid'][-1,1]=False
        r=directional_report(a,horizon=h)
        self.assertEqual(r['technical_fault_arm_lanes'],1)
        self.assertEqual(r['arms']['stochastic'][1]['invalid_rows'],1)
        # Tampered clock and reward composition must fail closed.
        st['clock'][0,0]=2
        with self.assertRaisesRegex(RuntimeError,'DIRECTION_CLOCK'):
            directional_report(a,horizon=h)
        st['clock'][0,0]=1;st['bonus'][2,0]=.005
        with self.assertRaisesRegex(RuntimeError,'DIRECTION_REWARD_CAP'):
            directional_report(a,horizon=h)


    def test_r3_bootstrap_failure_precedes_plan_and_slot(self):
        from types import SimpleNamespace
        from unittest.mock import patch,Mock
        from . import stage_b_consolidated as sc,terrain_runtime as rt
        import sys
        for r4,digest_arg in ((r4,d) for r4 in (False,True) for d in (None,'0'*64)):
            preflight=Mock(side_effect=RuntimeError('SSRPC_BOOT_PATHS'))
            plan=Mock()
            with patch.dict(sys.modules,{'m463_push_ppo_train':SimpleNamespace(ssrpc_bootstrap_identity=preflight)}),patch.object(sc,'cp3_host_check',plan):
                with self.assertRaisesRegex(RuntimeError,'SSRPC_BOOT_PATHS'):
                    sc.cp3_directional_check(digest_arg,r3=not r4,r4=r4)
            preflight.assert_called_once_with(rt.ROOT)
            plan.assert_not_called()

    def test_r3_signed_action_bracket_and_handoff(self):
        from .stage_b_consolidated import directional_action,R3_PERMUTE,R3_MIRROR
        rng=np.random.default_rng(26031841)
        a=rng.uniform(-1,1,(16,29)).astype(np.float32)
        ref=rng.uniform(-1,1,(16,15)).astype(np.float32)
        for t in (0,1,4,12,18,23,24,95):
            p=directional_action(np,a,ref,t,'toward')
            q=directional_action(np,a,ref,t,'away')
            m=directional_action(np,a,ref,t,'attenuated')
            np.testing.assert_allclose((p+q)/2,m,atol=1e-7,rtol=0)
            for x in (p,q,m):
                np.testing.assert_array_equal(x[:,15:],a[:,15:])
                self.assertLessEqual(abs(x).max(),1.)
                if t==0 or t>=24:np.testing.assert_array_equal(x,a)
            np.testing.assert_array_equal(p,directional_action(np,a,ref,t,'toward_shadow'))
        mirror=lambda x:x[:,R3_PERMUTE]*np.array(R3_MIRROR,np.float32)
        np.testing.assert_array_equal(mirror(mirror(ref)),ref)

    def test_r3_shadow_retreat_requires_shift_and_sustained_com_loss(self):
        from .terrain_recovery import b3_transfer_credit,B3_RETREAT_CAP
        for plant in (0,1):
            origin=(np.zeros(2),.16,.1,np.zeros((4,3)),.50,np.array([0.,1.]),0.,.03)
            initial=(.5,-.8,np.zeros((2,9),np.float32),np.zeros(9,np.float32),np.array([.7,.3]),origin,np.full(2,.16))
            for mode in ('bad','no_shift','toward_com','second_contact','transient','tip_slip'):
                old=shadow=initial;total=0.
                for i in range(6):
                    args=dict(active=True,height=.5,previous_height=.5,up=.95,
                        feet=np.roll([.4,0. if mode!='second_contact' else .1],plant),
                        shins=np.roll([0.,.6],plant),foot_up=np.roll([1.,1.],plant),plant=plant,
                        support=(mode!='transient' or i%2==0),shin_gap=0.,shin_radius=.08,
                        shin_speed=0.,com_xy=np.array([.22,0.]),stance_xy=np.zeros(2),knee_z=.1,
                        dt=.02,free_xyz=np.array([-.45,0.,0.]))
                    if mode=='no_shift':args.update(feet=np.roll([.7,0.],plant),shins=np.roll([0.,.3],plant))
                    if mode=='toward_com':args['com_xy']=np.array([.12,0.])
                    if mode=='tip_slip':args['stance_xy']=np.array([.06,0.])
                    old,(p,c)=b3_transfer_credit(np,old,**args)
                    shadow,(ps,cs)=b3_transfer_credit(np,shadow,com_first=True,**args)
                    np.testing.assert_array_equal(p,ps)
                    self.assertEqual(float(c),0.)
                    if mode!='bad' or i!=2:self.assertEqual(float(cs),0.)
                    else:self.assertGreater(float(cs),0.)
                    total+=float(cs)
                self.assertLessEqual(total,B3_RETREAT_CAP)

    def test_r3_reader_keeps_shadow_offpolicy_and_rejects_tamper(self):
        from .stage_b_consolidated import directional_report,directional_action,R3_ARMS,R3_PERMUTE,R3_MIRROR
        from .terrain_recovery import B3_CREDIT_CAPS
        h,n=96,16; shape=(h,n)
        seed=np.repeat(np.arange(16,20),4);plant=np.repeat([0,1,0,1],4)
        a=dict(initial_seed_index=seed,initial_plant=plant,initial_anchor=np.zeros((n,29)))
        spec=dict(reference_action=np.linspace(-.5,.5,15).tolist())
        ref=np.array(spec['reference_action'],np.float32)
        target=np.where(plant[:,None]==0,ref,ref[list(R3_PERMUTE)]*np.array(R3_MIRROR,np.float32))
        def arm(k):
            actor=np.zeros(shape+(29,),np.float32)
            z=dict(live=np.ones(shape,bool),valid=np.ones(shape,bool),done=np.zeros(shape),
                fatal=np.zeros(shape),protocol=np.zeros(shape),clock=np.broadcast_to(np.arange(1,h+1)[:,None],shape).copy(),
                truncation=np.zeros(shape),bw=np.ones(shape),feet=np.full(shape+(2,),.25),
                shins=np.full(shape+(2,),.25),other=np.zeros(shape),other_active=np.zeros(shape),
                joint_excess=np.zeros(shape),ctrl_excess=np.zeros(shape),com_gain=np.zeros(shape),
                foot_gain=np.zeros(shape),reward=np.zeros(shape),bonus=np.zeros(shape),cost=np.zeros(shape),
                parts=np.zeros(shape+(len(B3_CREDIT_CAPS),)),advantage=np.zeros(shape),
                actor_action=actor,action=np.stack([directional_action(np,actor[t],target,t,k) for t in range(h)]),
                qpos=np.zeros(shape+(36,)),qvel=np.zeros(shape+(35,)),target=np.zeros(shape+(29,)),
                actuator_force=np.zeros(shape+(29,)),com=np.zeros(shape+(2,)),foot_xyz=np.zeros(shape+(2,3)),
                height=np.full(shape,.5),slip=np.zeros(shape),
                value=np.zeros(shape),next_value=np.zeros(shape),legacy_reward=np.zeros(shape),
                stand_delta=np.zeros(shape),joint_penalty=np.zeros(shape))
            if k.startswith('toward'):
                z['com_gain'][7:48,12]=.004;z['foot_gain'][24:48,12]=.004
                z['reward'][26,12]=.002;z['advantage'][26,12]=.01
            return z
        for k in R3_ARMS:a.update({k+'_'+key:value for key,value in arm(k).items()})
        r=directional_report(a,horizon=h,spec=spec)
        self.assertEqual(r['recommended'],'REVIEW_PPO_ADMISSION')
        self.assertEqual(r['per_pose']['4']['continuation_lanes'],1)
        self.assertFalse(r['training_authorized'])
        # A physical shadow mismatch or an altered applied action is not
        # reward-only evidence. Independently reject both.
        a['toward_shadow_qpos'][0,0,0]=.01
        with self.assertRaisesRegex(RuntimeError,'R3_SHADOW_PHYSICS_qpos'):
            directional_report(a,horizon=h,spec=spec)
        forensic=directional_report(a,horizon=h,spec=spec,retain_shadow_stop=True)
        self.assertEqual(forensic['recommended'],'HOLD_SHADOW_PARITY')
        self.assertTrue(forensic['forensic_shadow_stop'])
        self.assertFalse(forensic['shadow_valid'])
        self.assertFalse(forensic['training_authorized'])
        self.assertEqual(forensic['per_pose']['4']['continuation_lanes'],1)
        self.assertIsNone(forensic['matched'][12]['shadow_reward_margin'])
        self.assertIsNone(forensic['matched'][12]['shadow_diagnostic_positive_adv_rows'])
        self.assertEqual(forensic['shadow_failures'][0]['field'],'qpos')
        a['toward_shadow_qpos'][0,0,0]=0.
        a['away_action'][30,0,0]=.01
        with self.assertRaisesRegex(RuntimeError,'R3_ACTION_BINDING'):
            directional_report(a,horizon=h,spec=spec)
        with self.assertRaisesRegex(RuntimeError,'R3_ACTION_BINDING'):
            directional_report(a,horizon=h,spec=spec,retain_shadow_stop=True)
        a['away_action'][30,0,0]=0.
        a['toward_shadow_reward'][5,1]=.03
        with self.assertRaisesRegex(RuntimeError,'R3_SHADOW_REWARD'):
            directional_report(a,horizon=h,spec=spec)
        forensic=directional_report(a,horizon=h,spec=spec,retain_shadow_stop=True)
        self.assertEqual(forensic['recommended'],'HOLD_SHADOW_PARITY')
        self.assertIsNone(forensic['per_pose']['4']['shadow_reward_margin'])
        a['toward_shadow_reward'][5,1]=0.
        # Reward-only shadow may change the decision but cannot authorize SGD.
        # Base candidate margin negative; matched old reward and cost remain
        # unchanged; shadow penalty of wrong load distinguishes the two.
        for k in ('toward','toward_shadow'):a[k+'_reward'][26,12]=-.002
        a['stochastic_shadow_cost'][26,12]=.004
        a['stochastic_shadow_reward'][26,12]=-.004
        r=directional_report(a,horizon=h,spec=spec)
        self.assertEqual(r['recommended'],'REVIEW_SHADOW_OBJECTIVE')
        self.assertFalse(r['training_authorized'])
        # A direction that loses support before the witness must not get
        # credit again after returning to a clean state.
        for k in ('toward','toward_shadow'):a[k+'_other'][5,12]=.2
        r=directional_report(a,horizon=h,spec=spec)
        self.assertEqual(r['recommended'],'HOLD_ROOTCAUSE_REVIEW')
        self.assertEqual(r['per_pose']['4']['continuation_lanes'],0)


    def test_r4_steering_masks_signed_brackets_and_handoff(self):
        from .stage_b_consolidated import steering_templates,steering_action,R4_ARMS
        rng=np.random.default_rng(26031841);n=16
        plant=np.repeat([0,1,0,1],4);enable=np.arange(n)>=4
        jac=rng.normal(0,.2,(n,2,15));rel=rng.uniform(-.2,.2,(n,2))
        ref,mask=steering_templates(jac,rel,plant,enabled=enable)
        self.assertFalse(mask[:4].any())
        for i in range(4,n):
            self.assertEqual(mask[i].sum(),7)
            for k in (2,4,6):
                np.testing.assert_array_equal(ref[k+1,i],-ref[k,i])
                self.assertAlmostEqual(float(np.linalg.norm(ref[k,i])),1.,places=6)
                np.testing.assert_array_equal(ref[k,i,~mask[i]],0.)
            self.assertGreater(float(-np.sign(rel[i,0])*(jac[i,0]@ref[2,i])),0.)
            self.assertGreater(float(-np.sign(rel[i,1])*(jac[i,1]@ref[4,i])),0.)
        a=rng.uniform(-1,1,(n,29)).astype(np.float32)
        for t in (0,4,12,23,24,95):
            b=[steering_action(np,a,ref[k],mask,t,k) for k in range(len(R4_ARMS))]
            np.testing.assert_array_equal(b[0],a)
            for k in (2,4,6):np.testing.assert_allclose((b[k]+b[k+1])/2,b[1],atol=1e-7,rtol=0)
            for x in b:
                np.testing.assert_array_equal(x[:4],a[:4]);np.testing.assert_array_equal(x[:,15:],a[:,15:])
                np.testing.assert_array_equal(x[:,:15][~mask],a[:,:15][~mask])
                self.assertLessEqual(abs(x).max(),1.)
                if t in (0,24,95):np.testing.assert_array_equal(x,a)

    def test_r4_reader_requires_realized_two_lane_witness_and_reward(self):
        from .stage_b_consolidated import directional_report,steering_templates,steering_action,R4_ARMS
        from .terrain_recovery import B3_CREDIT_CAPS
        h,n=96,16;shape=(h,n);plant=np.repeat([0,1,0,1],4);seed=np.repeat(np.arange(16,20),4)
        jac=np.zeros((n,2,15));jac[:,0,14]=.2;jac[:,1,13]=.2
        rel=np.full((n,2),.1);ref,sel=steering_templates(jac,rel,plant,enabled=seed!=16)
        a=dict(initial_seed_index=seed,initial_plant=plant,initial_anchor=np.zeros((n,29)),
            initial_steering_jac=jac,initial_steering_relative=rel,initial_steering_templates=ref,initial_steering_mask=sel,
            initial_steering_basis=np.broadcast_to(np.eye(2),(n,2,2)),initial_steering_origin=np.zeros((n,2)),
            initial_steering_com=rel,initial_joint_limits=np.broadcast_to([-3.,3.],(29,2)),initial_joint_names=np.array([str(i) for i in range(29)]),initial_joint_limited=np.ones(29,bool))
        spec=dict(schema='B3_DIRECTIONAL_R4_NATIVE_CHECK_1',gae_config=dict(discounting=.98,gae_lambda=.95,reward_scaling=.1))
        for ai,k in enumerate(R4_ARMS):
            actor=np.zeros(shape+(29,),np.float32)
            z=dict(live=np.ones(shape,bool),valid=np.ones(shape,bool),done=np.zeros(shape),fatal=np.zeros(shape),
                protocol=np.zeros(shape),clock=np.broadcast_to(np.arange(1,h+1)[:,None],shape).copy(),
                truncation=np.zeros(shape),bw=np.ones(shape),feet=np.full(shape+(2,),.3),shins=np.full(shape+(2,),.2),
                other=np.zeros(shape),other_active=np.zeros(shape),joint_excess=np.zeros(shape),ctrl_excess=np.zeros(shape),
                com_gain=np.zeros(shape),foot_gain=np.zeros(shape),reward=np.zeros(shape),bonus=np.zeros(shape),cost=np.zeros(shape),
                parts=np.zeros(shape+(len(B3_CREDIT_CAPS),)),advantage=np.zeros(shape),value=np.zeros(shape),next_value=np.zeros(shape),actor_action=actor,actor_raw_action=actor.copy(),
                action=np.stack([steering_action(np,actor[t],ref[ai],sel,t,ai) for t in range(h)]),qpos=np.zeros(shape+(36,)),
                qvel=np.zeros(shape+(35,)),target=np.zeros(shape+(29,)),actuator_force=np.zeros(shape+(29,)),
                com=np.broadcast_to(rel,(h,n,2)).copy(),foot_xyz=np.zeros(shape+(2,3)),height=np.full(shape,.5),slip=np.zeros(shape))
            if k=='coupled':
                z['com'][7:48,12:14]-=.005;z['com_gain'][7:48,12:14]=.007;z['foot_gain'][24:48,12:14]=.004
                z['target'][7:24,12:14,:15]=.01*ref[ai,12:14];z['reward'][26,12:14]=.003
                z['advantage'][26,12:14]=.0003
                for t in range(26):z['advantage'][t,12:14]=.98*(.98*.95)**(25-t)*.0003
            a.update({k+'_'+key:v for key,v in z.items()})
        r=directional_report(a,horizon=h,spec=spec)
        self.assertEqual(r['recommended'],'REVIEW_PPO_ADMISSION')
        self.assertEqual(r['useful_coupled_lanes'],2)
        self.assertFalse(r['training_authorized'])
        # Pose1 remains a matched untreated attribution even when truly terminal.
        for k in R4_ARMS:
            a[k+'_joint_excess'][7,0]=.002
            a[k+'_qpos'][7,0,7]=3.002
            a[k+'_qvel'][7,0,6]=.2
            a[k+'_done'][7,0]=1
            a[k+'_live'][8:,0]=False
        r=directional_report(a,horizon=h,spec=spec)
        self.assertEqual(r['recommended'],'REVIEW_PPO_ADMISSION')
        self.assertEqual(r['pose1_joint_attribution'][0]['first_control'],8)
        self.assertEqual(r['pose1_joint_attribution'][0]['joint'],'0')
        # Missing aligned reward: never teach counterfactual actions as PPO.
        a['coupled_reward'][26,13]=-.003;a['coupled_advantage'][:,13]*=-1
        self.assertEqual(directional_report(a,horizon=h,spec=spec)['recommended'],'HOLD_OBJECTIVE_ALIGNMENT')
        a['coupled_reward'][26,13]=.003;a['coupled_advantage'][:,13]*=-1
        a['coupled_advantage'][26,13]=.1
        with self.assertRaisesRegex(RuntimeError,'R4_GAE_READBACK'):directional_report(a,horizon=h,spec=spec)
        a['coupled_advantage'][26,13]=.0003
        # Erased target perturbation cannot certify mechanical feasibility.
        a['coupled_target'][7:24,13,:15]=0
        self.assertEqual(directional_report(a,horizon=h,spec=spec)['recommended'],'HOLD_ROOTCAUSE_REVIEW')
        a['coupled_target'][7:24,13,:15]=.01*ref[6,13]
        # Support loss before a later apparent gain cannot count as a witness.
        a['coupled_other'][5,13]=.1
        self.assertEqual(directional_report(a,horizon=h,spec=spec)['recommended'],'HOLD_ROOTCAUSE_REVIEW')
        a['coupled_other'][5,13]=0.
        a['lateral_com'][20,0,0]+=.002
        self.assertEqual(directional_report(a,horizon=h,spec=spec)['recommended'],'HOLD_NULL_REPLAY')
        a['lateral_com'][20,0,0]-=.002
        a['coupled_action'][30,12,0]=.01
        with self.assertRaisesRegex(RuntimeError,'R4_ACTION_BINDING'):directional_report(a,horizon=h,spec=spec)
        a['coupled_action'][30,12,0]=0.
        a['initial_steering_templates'][6,12,0]=.1
        with self.assertRaisesRegex(RuntimeError,'R4_TEMPLATE_BINDING'):directional_report(a,horizon=h,spec=spec)



class HumanUPM1KernelsTest(unittest.TestCase):
    def setUp(self):
        from . import terrain_recovery as tr
        self.tr=tr
        self.names=tr.HUMANUP_JOINTS[:19]+tr.HUMANUP_WRISTS[:3]+tr.HUMANUP_JOINTS[19:]+tr.HUMANUP_WRISTS[3:]
        self.bounds=np.tile([-7.,7.],(29,1))
        self.abi=tr.humanup_m1_actuator_contract(self.names,self.bounds,self.bounds)

    def test_action_scale_clip_and_wrist(self):
        tr=self.tr;a=np.zeros(23);a[[0,19,22]]=[20,-20,6]
        d=tr.humanup_m1_action(np,a,**{k:self.abi[k] for k in ('default','ids','low','high')})
        np.testing.assert_array_equal(d['raw'],a)
        np.testing.assert_array_equal(d['clipped'][[0,19,22]],[10,-10,6])
        np.testing.assert_allclose(d['target'][self.abi['ids']][[0,19,22]],[4.9,-5,3],atol=1e-7)
        np.testing.assert_array_equal(d['target'][self.abi['wrists']],0.)
        self.assertEqual(np.max(d['clamp_excess']),0.)
        limits=np.tile([-1.,1.],(29,1))
        abi=tr.humanup_m1_actuator_contract(self.names,self.bounds,limits)
        bounded=tr.humanup_m1_action(np,a,**{k:abi[k] for k in ('default','ids','low','high')})
        self.assertAlmostEqual(float(bounded['clamp_excess'][abi['ids'][19]]),4.)
        with self.assertRaisesRegex(ValueError,'M1_JOINT_NAMES'):
            tr.humanup_m1_actuator_contract(self.names[:-1]+(self.names[0],),self.bounds,self.bounds)

    def test_source_pd_substep_oracle(self):
        q=np.zeros(23);target=np.full(23,1.);qd=np.full(23,.5)
        kp=np.full(23,150.);kd=np.full(23,5.);cap=np.full(23,70.4)
        tau,raw=self.tr.humanup_m1_pd_torque(np,target,q,qd,kp,kd,cap)
        np.testing.assert_array_equal(raw,147.5)
        np.testing.assert_array_equal(tau,70.4)
        tau,_=self.tr.humanup_m1_pd_torque(np,-target,q,qd,kp,kd,cap)
        np.testing.assert_array_equal(tau,-70.4)

    def test_old_history_and_nominal_observation(self):
        tr=self.tr;d=self.abi['default'];ids=self.abi['ids']
        args=dict(gyro=np.asarray([4.,-8.,12.]),quaternion_wxyz=np.array([np.sqrt(.5),np.sqrt(.5),0.,0.]),
                  q=d+np.arange(29),qd=np.full(29,20.),default=d,ids=ids,raw_action=np.full(23,21.))
        h=np.zeros((10,74))
        obs,h0=tr.humanup_m1_observation(np,**args,history=h,tick=0)
        self.assertEqual(obs.shape,(868,));np.testing.assert_allclose(obs[:5],[1,-2,3,np.pi/2,0])
        np.testing.assert_array_equal(obs[5:28],ids);np.testing.assert_array_equal(obs[28:51],1.)
        np.testing.assert_array_equal(obs[51:74],21.);np.testing.assert_array_equal(obs[74:],0.)
        np.testing.assert_array_equal(h0,np.tile(obs[:74],(10,1)))
        args['raw_action']=np.full(23,111.)
        obs1,h1=tr.humanup_m1_observation(np,**args,history=h0,tick=1)
        np.testing.assert_array_equal(obs1[51:74],100.);np.testing.assert_array_equal(obs1[128:],h0.ravel())
        np.testing.assert_array_equal(h1[:,51:],111.)
        args['raw_action']=np.full(23,9.)
        obs2,h2=tr.humanup_m1_observation(np,**args,history=h1,tick=2)
        np.testing.assert_array_equal(obs2[128:].reshape(10,74)[:,51:],100.)
        np.testing.assert_array_equal(h2[:-1],h1[1:]);np.testing.assert_array_equal(h2[-1,51:],9.)

    def test_source_running_moments(self):
        tr=self.tr;a=np.stack((np.ones(868),np.full(868,3.)))
        mean,var,count=tr.humanup_m1_moments(np,np.zeros(868),np.ones(868),1.,a)
        self.assertEqual(count,3.);np.testing.assert_allclose(mean,4/3)
        # Batch variance=2 (unbiased), source count starts at one, mean=0 var=1
        np.testing.assert_allclose(var,(1+4+8/3)/3)
        np.testing.assert_array_equal(tr.humanup_m1_normalize(np,np.full(868,100.),mean,var),5.)
        with self.assertRaisesRegex(ValueError,'M1_MOMENT_ABI'):
            tr.humanup_m1_moments(np,mean,var,count,a[:1])

    def reward_args(self):
        q=np.asarray(self.tr.HUMANUP_M1_DEFAULT)
        return dict(q=q,qd=np.zeros(23),last_qd=np.zeros(23),tau=np.zeros(23),
            limits=np.tile([-2.,2.],(23,1)),torque_limits=np.full(23,100.),default=q.copy(),
            action=np.zeros(23),last_action=np.zeros(23),base_z=.728,last_base_z=.7,head_z=1.3,
            gravity=np.array([0.,0.,-1.]),base_linear=np.zeros(3),base_angular=np.zeros(3),
            feet_xyz=np.array([[0.,0.,.05],[0.,.3,.05]]),feet_gravity=np.array([[0,0,-1.],[0,0,-1.]]),
            feet_velocity=np.zeros((2,3)),feet_force=np.array([[0,0,100.],[0,0,100.]]),
            last_feet_force=np.zeros((2,3)),regularization=1.,fatal=False)

    def test_reward_standing_formula_and_terminal(self):
        tr=self.tr;args=self.reward_args()
        r,raw,w=tr.humanup_m1_reward(np,**args)
        expected=.02*(5*np.expm1(.728)+5*np.expm1(1.3)+1+1+2.5+.25*np.e+2.5*np.exp(-.5)+2)
        self.assertEqual(len(raw),24);self.assertAlmostEqual(r,expected);self.assertAlmostEqual(sum(w.values()),r)
        args['fatal']=True
        rr,_,ww=tr.humanup_m1_reward(np,**args)
        self.assertAlmostEqual(rr-r,-10.);self.assertEqual(ww['termination'],-10.)

    def test_reward_source_terms_not_joint_tracking(self):
        tr=self.tr;args=self.reward_args();args['head_z']=.8
        args['q']=args['q'].copy();args['q'][0]=2.1;args['qd'][0]=1.;args['tau'][0]=100.
        args['action'][1]=2.;args['action'][7]=-2.
        args['feet_velocity'][0,:2]=[3.,4.];args['feet_force'][1]=[0.,0.,0.]
        args['regularization']=1.5
        _,raw,w=tr.humanup_m1_reward(np,**args)
        self.assertEqual(raw['dof_error'],0.);self.assertEqual(raw['soft_symmetry_body'],0.)
        self.assertEqual(raw['stand_on_feet'],0.);self.assertAlmostEqual(raw['foot_slip'],np.sqrt(5.))
        self.assertAlmostEqual(raw['dof_pos_limits'],.2);self.assertAlmostEqual(raw['dof_torque_limits'],.05)
        self.assertEqual(raw['dof_acc'],2500.);self.assertAlmostEqual(w['dof_vel'],-.000003)
        self.assertAlmostEqual(w['dof_acc'],-.000005);self.assertAlmostEqual(w['energy'],-.0002)
        args['action'][12]=1.;args['head_z']=1.2
        _,raw,_=tr.humanup_m1_reward(np,**args)
        self.assertEqual(raw['soft_symmetry_waist'],0.);self.assertGreater(raw['dof_error'],0.)

    def test_clock_and_curriculum(self):
        tr=self.tr
        for tick,physical,done,timeout in [(499,False,False,False),(500,False,True,True),(500,True,True,False)]:
            result=tr.humanup_m1_terminal(np,root_height=.3,root_linear=np.zeros(3),tick=tick,physical_fault=physical)
            self.assertEqual(bool(result['done']),done);self.assertEqual(bool(result['timeout']),timeout)
        self.assertTrue(tr.humanup_m1_terminal(np,root_height=.3,root_linear=np.array([2.51,0,0]),tick=1,physical_fault=False)['fatal'])
        self.assertEqual(tr.humanup_m1_curriculum(np,1.,np.zeros(4),0),(.9999,.2))
        self.assertEqual(tr.humanup_m1_curriculum(np,2.,np.ones(4),0),(2.,.2))
        self.assertAlmostEqual(tr.humanup_m1_curriculum(np,1.,np.full(4,.4),24*25000)[1],.1+.1/np.sqrt(2))


if __name__=="__main__":
    unittest.main()
