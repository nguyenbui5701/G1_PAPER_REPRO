"""Host regression fixtures for consolidated Stage B, no native / SGD."""
import sys,unittest,copy,math,os
from pathlib import Path
try:
    from . import stage_b_consolidated as b
except ImportError:
    import stage_b_consolidated as b

def summary(**kw):
    d=dict(finite=True,valid=True,controls=256,fatal=0,done=0,joint_max=.01,joint_mean=.001,target_max=0.,height=.40,support=.70,loaded=.1);d.update(kw);return d

def rows():
    ans=[]
    for c in ('bridge_development','kneel_development','crouch_development','flat_development'):
        for p in ('B_R5','PILOT_R5'):
            for i in range(4):
                ans.append(dict(case=c,policy=p,finite=True,survived=True,events=dict(command_protocol_fault=0,fatal=0,stabilized=0,b_kneel_loaded_feet=60),functional_handoff=False,durable_functional=False,gait_cycle=dict(primary_functional=True),b4_physical=dict(fixed_window_height_m=.4,support_coverage=.7,max_joint_excess_rad=.01,mean_joint_excess_rad=.001,active_controls=600,max_ctrl_excess_rad=0.)))
    return ans

def candidate(a,case):return [r for r in a if r['policy']=='PILOT_R5' and r['case']==case]
class StageBConsolidatedTest(unittest.TestCase):
    def test_curriculum_full(self):
        self.assertEqual(b.group_draws(True),(0,0,1,2,2,3,3,3));self.assertAlmostEqual(sum(b.curriculum(True).values()),1.)
        self.assertEqual(b.curriculum(True)['deep_crouch'],.1875)
    def test_curriculum_fallback(self):
        self.assertEqual(b.curriculum(False)['crouch'],.3125);self.assertEqual(b.curriculum(False)['deep_crouch'],0);self.assertAlmostEqual(sum(b.curriculum(False).values()),1.)
    def test_hard_exposure_retained(self):
        for deep in (True,False):self.assertEqual((b.curriculum(deep)['bridge'],b.curriculum(deep)['kneel']),(.125,.0625))
    def test_authority_gain(self):self.assertTrue(b.authority_decision(summary(),summary(loaded=.13))['use_exploration'])
    def test_authority_no_gain(self):self.assertFalse(b.authority_decision(summary(),summary())['use_exploration'])
    def test_authority_joint_fail(self):self.assertFalse(b.authority_decision(summary(),summary(loaded=.2,joint_max=.02))['use_exploration'])
    def test_authority_support_fail(self):self.assertFalse(b.authority_decision(summary(),summary(loaded=.2,support=.69))['use_exploration'])
    def test_authority_exposure_fail(self):self.assertFalse(b.authority_decision(summary(),summary(loaded=.2,controls=255))['use_exploration'])
    def test_authority_invalid_base(self):
        with self.assertRaisesRegex(RuntimeError,'BASELINE_TECHNICAL'):b.authority_decision(summary(valid=False),summary())
    def test_pilot_no_gain_hold(self):self.assertFalse(b.pilot_decision(rows())['continue_training'])
    def test_pilot_stabilize_continue(self):
        r=rows();candidate(r,'bridge_development')[0]['events']['stabilized']=1;self.assertTrue(b.pilot_decision(r)['continue_training'])
    def test_pilot_progress_continue(self):
        r=rows()
        for x in candidate(r,'kneel_development'):x['b4_physical']['fixed_window_height_m']=.44;x['events']['b_kneel_loaded_feet']=100
        self.assertTrue(b.pilot_decision(r)['continue_training'])
    def test_pilot_single_progress_signal_not_enough(self):
        r=rows()
        for x in candidate(r,'kneel_development'):x['b4_physical']['fixed_window_height_m']=.44
        self.assertFalse(b.pilot_decision(r)['continue_training'])
    def test_pilot_unsafe_reject(self):
        r=rows();candidate(r,'bridge_development')[0]['events']['stabilized']=1;candidate(r,'flat_development')[0]['b4_physical']['max_ctrl_excess_rad']=.01
        self.assertFalse(b.pilot_decision(r)['continue_training'])
    def test_pilot_retention_reject(self):
        r=rows();candidate(r,'bridge_development')[0]['events']['stabilized']=1
        for x in candidate(r,'crouch_development')[:2]:x['gait_cycle']['primary_functional']=False
        self.assertFalse(b.pilot_decision(r)['continue_training'])
    def test_pilot_terminal_reject(self):
        r=rows();candidate(r,'bridge_development')[0]['events']['stabilized']=1;candidate(r,'kneel_development')[0]['survived']=False
        self.assertFalse(b.pilot_decision(r)['continue_training'])
    def test_pilot_missing_rows(self):
        with self.assertRaisesRegex(RuntimeError,'PILOT_COVERAGE'):b.pilot_decision(rows()[:-1])
    def test_exact_budget(self):self.assertEqual((b.PILOT,b.CAP),(8192*32*5,8192*32*20))
    def test_actual_archive(self):
        a=os.environ.get('BCL_R1');c=os.environ.get('BCL_R4')
        if not a or not c:self.skipTest('owner archive paths not supplied')
        result=b.authenticate(a,c);self.assertEqual(result['selected'],'B_R5');self.assertEqual(result['near_bridge']['physical_candidates'],3)
    def test_prior_deep_failure_archive(self):
        path=os.environ.get('BCL_PRIOR')
        if not path:self.skipTest('prior archive path not supplied')
        x=b.retained_deep_failure(path);self.assertFalse(x['accepted']);self.assertEqual(x['new_bank_attempts'],0);self.assertEqual(x['prior_attempts'],128)
    def test_authority_wrapped_interface(self):
        import inspect,ast
        tree=ast.parse(inspect.getsource(b.authority_probe))
        calls=[ast.unparse(x) for x in ast.walk(tree) if isinstance(x,ast.Call)]
        self.assertIn('EpisodeWrapper(VmapWrapper(env), episode_length=horizon + 1, action_repeat=1)',calls)
        self.assertIn('jax.jit(task.reset)(keys)',calls)
        self.assertIn('task.step(safe, action)',calls)
        self.assertIn("rt.b2_verify_probe_clock(np, live, out['clock'], out['truncation'], horizon, 4)",calls)
        self.assertNotIn('jax.vmap(env.step)(safe, action)',calls)
    def test_main_no_bank_regeneration(self):
        import inspect,ast
        tree=ast.parse(inspect.getsource(b.main))
        self.assertFalse(any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='deep_bank' for x in ast.walk(tree)))
    def test_check_mode_returns_before_trainer(self):
        import inspect,ast
        tree=ast.parse(inspect.getsource(b.main)).body[0]
        branch=next(x for x in tree.body if isinstance(x,ast.If) and ast.unparse(x.test)=="mode == 'check'")
        self.assertIsInstance(branch.body[-1],ast.Return)
        self.assertFalse(any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='train_recovery' for x in ast.walk(branch)))
    def test_r3_retained_actual(self):
        path=os.environ.get('BCL_R2_RUN')
        if not path:self.skipTest('R2 archive not supplied')
        x,raw,report=b.retained_r2_run(path)
        self.assertTrue(x['accepted']);self.assertFalse(x['historical_r2_accepted']);self.assertEqual(x['new_authority_controls'],0)
        self.assertEqual(len(report),4);self.assertTrue(all(len(v['first_confirmed_loss_tick'])==8 and all(v['first_confirmed_loss_tick']) for v in report.values()))
    def test_r3_admission_not_retroactive(self):
        a=summary(support=.79296875);c=summary(support=.78125,loaded=.15)
        old=dict(b.authority_decision(a,c),clock_verified=True,dispatched_controls=512)
        self.assertFalse(old['use_exploration']);self.assertTrue(b.r3_exploratory_admission(old)['accepted'])
        c['support']=.76;old=dict(b.authority_decision(a,c),clock_verified=True,dispatched_controls=512)
        with self.assertRaisesRegex(RuntimeError,'R3_EXPLORATORY_ADMISSION'):b.r3_exploratory_admission(old)
    def test_r3_opportunity_confirmation(self):
        import numpy as np
        n=np.int32(0);seen=np.bool_(False)
        for i in range(12):
            n,seen,pulse,ph=b.opportunity_step(np,n,seen,np.bool_(True),np.bool_(True),.20,np.bool_(False))
            self.assertEqual(bool(pulse),i==9);self.assertEqual(bool(seen),i>=9);self.assertEqual(sum(ph),1)
        n,seen,pulse,ph=b.opportunity_step(np,n,seen,np.bool_(True),np.bool_(True),.50,np.bool_(True))
        self.assertTrue(seen);self.assertEqual(n,0);self.assertEqual(tuple(ph),(False,False,True))
    def test_r3_opportunity_interruption_and_nominal(self):
        import numpy as np
        n,seen,pulse,ph=b.opportunity_step(np,np.int32(9),np.bool_(False),np.bool_(True),np.bool_(True),.5,np.bool_(True))
        self.assertEqual(n,0);self.assertFalse(pulse);self.assertEqual(tuple(ph),(True,False,False))
        n,seen,pulse,ph=b.opportunity_step(np,np.int32(0),np.bool_(False),np.bool_(False),np.bool_(True),.2,np.bool_(False))
        self.assertEqual(sum(ph),0);self.assertFalse(seen)
    def test_r3_fixed_authority_no_full_reprobe(self):
        import ast,inspect
        t=ast.parse(inspect.getsource(b.main));calls=[x for x in ast.walk(t) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='authority_probe']
        self.assertEqual(len(calls),1);self.assertTrue(any(k.arg=='check_only' and isinstance(k.value,ast.Constant) and k.value.value is True for k in calls[0].keywords))
    def test_r4_grace_and_confirmation(self):
        import numpy as np
        n=np.int32(0);bottom=np.float32(0)
        for i in range(50):
            n,bottom,hit=b.failure_step(np,n,bottom,True,True,np.float32(.2),False)
            self.assertEqual(bool(hit),i==49);self.assertEqual(n,i+1)
    def test_r4_support_resets(self):
        import numpy as np
        for valid,eligible,height,sup in ((True,True,.2,True),(True,True,.26,False),(False,True,.2,False),(True,False,.2,False),(True,True,.235,False)):
            n,bottom,hit=b.failure_step(np,np.int32(49),np.float32(.2),np.bool_(eligible),np.bool_(valid),np.float32(height),np.bool_(sup));self.assertEqual(n,0);self.assertFalse(hit);self.assertEqual(bottom,0.)
    def test_r4_progress_running_min(self):
        import numpy as np
        n,bottom,hit=b.failure_step(np,np.int32(10),np.float32(.2),np.bool_(True),np.bool_(True),np.float32(.18),np.bool_(False));self.assertEqual(n,11);self.assertAlmostEqual(bottom,.18)
        n,bottom,hit=b.failure_step(np,n,bottom,np.bool_(True),np.bool_(True),np.float32(.215),np.bool_(False));self.assertEqual(n,0);self.assertFalse(hit)
    def test_r4_retained_actual(self):
        p=os.environ.get('BCL_R3_RUN')
        if not p:self.skipTest('R3 archive not supplied')
        r=b.retained_r3_lifecycle(p);self.assertEqual(r['selected_limit'],50);self.assertEqual(r['development_comparisons']['50']['later_supported'],0);self.assertEqual(r['development_comparisons']['50']['cut_episodes'],16)
    def test_cp3_native_bridge_plan_is_host_only(self):
        import contextlib,io,json
        from unittest.mock import patch
        from . import terrain_runtime as rt
        if not (rt.STORAGE/'iarl_v1_cp3_bridge_cXucdTYX/complete.json').is_file():
            self.skipTest('CP3 CPU bridge receipt unavailable')
        stream=io.StringIO()
        with (patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.object(rt,'train_recovery',side_effect=AssertionError),contextlib.redirect_stdout(stream)):
            b.cp3_host_check(bridge_check='plan')
        spec=json.loads(stream.getvalue())
        self.assertEqual((spec['lanes'],spec['controls'],spec['optimizer_updates']),(8,16,0))
        self.assertFalse(spec['training_authorized'])
        self.assertEqual(spec['model'],rt.tr.CP3_PD_SHA)
    def test_cp3_model_label_cannot_replace_pinned_arrays(self):
        from . import terrain_runtime as rt
        forged=dict(model_sha256=rt.tr.CP3_PD_SHA,pd_correction=dict(kp=2),array_pins={})
        with self.assertRaisesRegex(RuntimeError,'CP3_MODEL_PIN'):
            rt.cp3_bank_bounds({},forged)
    def test_cp3_destination_limits_without_clipping(self):
        from . import terrain_runtime as rt
        import numpy as np
        bank={k:np.zeros((4,n),np.float32) for k,n in [('qpos',36),('ctrl',29),('qvel',35)]}
        names=list(map(str,range(29)))
        names[7]='right_hip_roll_joint'
        joint=np.tile([-1.,1.],(29,1))
        ctrl=joint.copy()
        joint[7,1]=.5236
        ctrl[3,0]=-.5
        bank['qpos'][3,14]=.62607247
        bank['ctrl'][3,7]=.70606011
        bank['ctrl'][1,3]=-.445
        before={k:v.copy() for k,v in bank.items()}
        rows=rt.b3_bank_margins(bank,names,joint,ctrl,.06)
        self.assertEqual([len(r['violations']) for r in rows],[0,1,0,2])
        self.assertEqual([v['joint'] for v in rows[3]['violations']],[names[7]]*2)
        for k in bank:np.testing.assert_array_equal(bank[k],before[k])
        bank['qvel'][0,0]=np.nan
        with self.assertRaisesRegex(RuntimeError,'B3_DEST_qvel'):
            rt.b3_bank_margins(bank,names,joint,ctrl,.06)
    def test_r4_scoped_train_factory(self):
        from pathlib import Path
        import ast
        f=Path(__file__).with_name('terrain_runtime.py');tree=ast.parse(f.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_recovery');calls=[ast.unparse(n) for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='make_env'];self.assertIn("make_env(bounded_nominal=True, training_lifecycle=bool(plan.get('b_consolidated_failure')))",calls);self.assertIn('make_env(bounded_nominal=True)',calls)
    def test_r4_real_actor_step_probe(self):
        import ast,inspect
        t=ast.parse(inspect.getsource(b.lifecycle_native_check));self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='actor_step' for n in ast.walk(t)))

class LoadedB0B1Test(unittest.TestCase):
    def test_actual_directional_r4_archive(self):
        import numpy as np
        location=os.environ.get('B3_R4_ARCHIVE_DIR')
        if not location:self.skipTest('R4 archive dir not supplied')
        plan,reset,raw=b.loaded_retained(location)
        self.assertEqual(plan['schema'],'B3_DIRECTIONAL_R4_NATIVE_CHECK_1')
        self.assertEqual(plan['model'],'740b857f83d386bb3333d03007a065a3f824f058188d13d3ee1383e57e6d6643')
        self.assertTrue(np.all(raw['joint_excess'][:7]==0))
        self.assertTrue(np.all(raw['joint_excess'][7,:4]>0))
        self.assertEqual(raw['action'].shape,(96,16,29))
        self.assertEqual(reset['initial_seed_index'].tolist(),[16]*4+[17]*4+[18]*4+[19]*4)
    def test_loaded_target_pair_no_asymmetric_clip(self):
        import numpy as np
        base=np.zeros((16,29),np.float32);plant=np.repeat([0,1,0,1],4)
        lo=np.full(29,-1.);hi=np.full(29,1.)
        base[0,4]=.998
        target,delta=b.loaded_targets(base,base.copy(),lo,hi,plant)
        self.assertAlmostEqual(delta['pitch'][0],.002,places=6)
        self.assertAlmostEqual(delta['roll'][0],.01)
        for name,j in (('pitch',4),('roll',5)):
            p=target[name+'_positive'];m=target[name+'_negative']
            np.testing.assert_allclose((p+m)/2,base,atol=1e-7)
            self.assertEqual(np.count_nonzero(p-base),16)
            self.assertTrue(np.all(np.argmax(np.abs(p-base),axis=1)==6*plant+j))
    def test_loaded_target_zero_margin_and_slew(self):
        import numpy as np
        base=np.zeros((16,29),np.float32);prev=base.copy()
        lo=np.full(29,-1.);hi=np.full(29,1.);plant=np.zeros(16,int)
        base[0,4]=1.;prev[0,4]=1.
        base[1,4]=.1
        target,delta=b.loaded_targets(base,prev,lo,hi,plant)
        self.assertEqual(delta['pitch'][0],0)
        self.assertLess(delta['pitch'][1],1e-6)
        self.assertTrue(np.all(np.abs(target['pitch_positive']-prev)<=.100001))
    def test_loaded_target_reject_unsafe_baseline(self):
        import numpy as np
        base=np.zeros((16,29));prev=base.copy();prev[0,4]=.11
        with self.assertRaisesRegex(RuntimeError,'LOADED_TARGET_BASE'):
            b.loaded_targets(base,prev,np.full(29,-1.),np.ones(29),np.zeros(16,int))
    def test_loaded_null_same_exact_permuted_and_production(self):
        import numpy as np
        a={k:np.zeros((10,16,2)) for k in b.LOADED_NULL};a['ctrl']=np.zeros((10,16,29))
        prod={k:v[-1].copy() for k,v in a.items()}
        self.assertTrue(b.loaded_null(a,copy.deepcopy(a),copy.deepcopy(a),prod)['passed'])
        diff=copy.deepcopy(a);diff['qvel'][1,0,0]=.002
        self.assertFalse(b.loaded_null(a,a,diff,prod)['passed'])
        tiny=copy.deepcopy(a);tiny['ctrl'][0,0,0]=1e-9
        self.assertFalse(b.loaded_null(a,tiny,a,prod)['passed'])
        prod['com'][0,0]=.002
        self.assertFalse(b.loaded_null(a,a,a,prod)['passed'])
    def test_loaded_response_signed_and_unsafe(self):
        import numpy as np
        n=16;plant=np.repeat([0,1,0,1],4);ix=6*plant+5
        a={k:np.zeros((10,n,d)) for k,d in [('qpos',36),('qvel',35),('pre_qpos',36),('pre_qvel',35),
            ('ctrl',29),('pre_com',2),('com',2),('integrated_accel',35),('loads_bw',6)]}
        for k in ('qfrc_actuator','qfrc_passive','qfrc_bias','qfrc_constraint','qfrc_contact','qfrc_limit','qfrc_other_constraint'):
            a[k]=np.zeros((10,n,35))
        a['loads_bw'][:,:,4]=.7;a['other_active']=np.zeros((10,n))
        p=copy.deepcopy(a);m=copy.deepcopy(a)
        p['ctrl'][:,np.arange(n),ix]=.01;m['ctrl'][:,np.arange(n),ix]=-.01
        p['qfrc_actuator'][0,np.arange(n),ix+6]=.1;m['qfrc_actuator'][0,np.arange(n),ix+6]=-.1
        p['qpos'][-1,0,7+ix[0]]=1.01
        p['com'][-1,1,0]=.01
        rows=b.loaded_response(a,p,m,np.full(n,.01),plant,5,np.full(29,-1.),np.ones(29),
                np.tile([1.,0.],(n,1)),dict(com=.001))
        self.assertFalse(rows[0]['clean_pair'])
        self.assertTrue(rows[1]['clean_pair']);self.assertTrue(rows[1]['com_above_null'])
        self.assertAlmostEqual(rows[1]['signed_force_nm']['qfrc_actuator'],.2)
        self.assertEqual(len(rows),16)
    def test_loaded_host_plan_no_native(self):
        import contextlib,io,json,sys,types
        from unittest.mock import patch
        from . import terrain_runtime as rt
        location=os.environ.get('B3_R4_ARCHIVE_DIR')
        if not location:self.skipTest('R4 archive dir not supplied')
        old,_,_=b.loaded_retained(location)
        fake=dict(source='source_under_test',recovery_parent=dict(policy=old['parent']),
                  cp3_pd=dict(model_sha256=old['model']),b_smoke=dict(lanes=128))
        boot=types.SimpleNamespace(ssrpc_bootstrap_identity=lambda _: 'test_bootstrap')
        stream=io.StringIO()
        with (patch.object(rt,'STORAGE',Path(location)),patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.object(b,'cp3_host_check',return_value=fake),
              patch.dict(sys.modules,{'m463_push_ppo_train':boot}),contextlib.redirect_stdout(stream)):
            b.cp3_directional_check(loaded=True)
        lines=stream.getvalue().splitlines();spec=json.loads(lines[0].split('=',1)[1])
        self.assertEqual(lines[1].split('=',1)[1],b.digest(rt.canonical(spec)))
        self.assertEqual(spec['dispatched_controls_cap'],352)
        self.assertEqual(spec['conditional_mixed_smoke_controls'],0)
        self.assertFalse(spec['training_authorized']);self.assertNotIn('proposed_training',spec)

    def test_loaded_budget_and_scope(self):
        import ast,inspect
        self.assertEqual(8*16+len(b.LOADED_TICKS)*16*len(b.LOADED_ARMS),352)
        self.assertEqual(b.LOADED_TICKS,(3,7))
        tree=ast.parse(inspect.getsource(b.loaded_native))
        calls=[ast.unparse(x.func) for x in ast.walk(tree) if isinstance(x,ast.Call)]
        self.assertIn('mjx.step',calls)
        self.assertNotIn('mjx.make_data',calls)
        self.assertNotIn('rt.train_recovery',calls)
        self.assertNotIn('task.reset',calls)

class LoadedR2Test(unittest.TestCase):
    def actual(self):
        import tarfile,io,json,numpy as np
        location=os.environ.get('B3_R4_ARCHIVE_DIR')
        if not location:self.skipTest('retained B0 archive not supplied')
        with tarfile.open(Path(location)/b.LOADED_R2_ARCHIVE) as t:
            raw={m.name.rsplit('/',1)[-1]:t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith(b.LOADED_R2_PRIOR+'/')}
        return json.loads(raw['loaded_fork.json']),{k:dict(np.load(io.BytesIO(v),allow_pickle=False)) for k,v in raw.items() if k.endswith('.npz')},json.loads(raw['plan.json'])

    def test_r2_actual_retained_receipt_and_null(self):
        import numpy as np
        f,z,old=self.actual()
        self.assertEqual(b.loaded_r2_prior(os.environ['B3_R4_ARCHIVE_DIR'],old['parent'],old['model']),old)
        plane=np.array(f['plant'])
        for t in (3,7):
            a,s,r=[z[f't{t}_{k}.npz'] for k in ('baseline','null_same','null_rotated')]
            prod=z[f'prefix_{t+1:02d}.npz']
            self.assertFalse(b.loaded_null(a,s,r,prod)['passed'])
            # Retained run has only 3 arms. Duplicates here are offline
            # regression of new observable, not fabricated native repeats.
            receipt=b.loaded_r2_null([a,s,s,r,r],prod,plane,np.tile([1.,0.],(16,1)))
            self.assertTrue(receipt['passed'],receipt)
            self.assertEqual(len(receipt['comparisons']),15)
            self.assertEqual(len(receipt['per_lane_noise']['roll']['qpos_rad']),16)
            self.assertTrue(receipt['raw_bitwise_not_required'])
            # Actual 136 N contact-slot reversal must not drive pair-force failure.
            self.assertLess(max(x['wrench']['pair_force_n'] for x in receipt['comparisons'] if 'wrench' in x),1.)

    def test_r2_reject_large_physical_or_changed_input(self):
        import numpy as np
        f,z,_=self.actual();a=z['t3_baseline.npz'];plant=np.array(f['plant']);origin=np.tile([1.,0.],(16,1))
        prod=z['prefix_04.npz'];changed=copy.deepcopy(a);changed['qvel'][2,1,9]+=.020
        self.assertFalse(b.loaded_r2_null([a,a,a,a,changed],prod,plant,origin)['passed'])
        changed=copy.deepcopy(a);changed['ctrl'][0,1,9]+=.001
        with self.assertRaisesRegex(RuntimeError,'INPUT_IDENTITY'):
            b.loaded_r2_null([a,a,a,a,changed],prod,plant,origin)
        changed=copy.deepcopy(a);ix=np.flatnonzero(changed['contact_dim3_active'][0,0])[0]
        changed['contact_force_world'][0,0,ix,2]+=10.
        self.assertFalse(b.loaded_r2_null([a,a,a,a,changed],prod,plant,origin)['passed'])

    def test_r2_signal_noise_and_sign_and_safety(self):
        import numpy as np
        f,z,_=self.actual();a=z['t3_baseline.npz'];plant=np.array(f['plant']);origin=np.tile([1.,0.],(16,1))
        lanes=np.arange(16);ix=plant*6+4
        p=copy.deepcopy(a);m=copy.deepcopy(a)
        p['qfrc_actuator'][0,lanes,ix+6]+=.2;m['qfrc_actuator'][0,lanes,ix+6]-=.2
        noise={k:[0.]*16 for k in b.LOADED_R2_SIGNAL_FLOOR}
        rows=[dict(local_valid=True,clean_pair=True) for _ in lanes]
        rows[3]['clean_pair']=False
        noise['actuator_nm'][1]=.3
        p2=copy.deepcopy(p);m2=copy.deepcopy(m);p2['qfrc_actuator'][0,2,ix[2]+6],m2['qfrc_actuator'][0,2,ix[2]+6]=m['qfrc_actuator'][0,2,ix[2]+6],p['qfrc_actuator'][0,2,ix[2]+6]
        result=b.loaded_r2_signal([(p,m),(p2,m2)],noise,plant,4,origin,np.full(16,.01),[rows,rows])
        self.assertTrue(result[0]['signals']['actuator_nm']['clean_resolved'])
        self.assertFalse(result[1]['signals']['actuator_nm']['resolved'])
        self.assertFalse(result[2]['signals']['actuator_nm']['resolved'])
        self.assertTrue(result[3]['signals']['actuator_nm']['resolved'])
        self.assertFalse(result[3]['signals']['actuator_nm']['clean_resolved'])

    def test_r2_plan_new_digest_no_native(self):
        import contextlib,io,json,sys,types
        from unittest.mock import patch
        from . import terrain_runtime as rt
        _,_,old=self.actual();location=os.environ['B3_R4_ARCHIVE_DIR']
        fake=dict(source='new_source',recovery_parent=dict(policy=old['parent']),
                  cp3_pd=dict(model_sha256=old['model']),b_smoke=dict(lanes=128))
        boot=types.SimpleNamespace(ssrpc_bootstrap_identity=lambda _: 'test_bootstrap')
        stream=io.StringIO()
        with (patch.object(rt,'STORAGE',Path(location)),patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.object(b,'cp3_host_check',return_value=fake),
              patch.dict(sys.modules,{'m463_push_ppo_train':boot}),contextlib.redirect_stdout(stream)):
            b.cp3_directional_check(loaded_r2=True)
        lines=stream.getvalue().splitlines();spec=json.loads(lines[0].split('=',1)[1])
        self.assertEqual(lines[1].split('=',1)[1],b.digest(rt.canonical(spec)))
        self.assertEqual(spec['schema'],'B3_LOADED_B0_B1_R2_1')
        self.assertEqual(spec['dispatched_controls_cap'],544)
        self.assertEqual(128+32*len(spec['arms']),544)
        self.assertEqual(spec['prior_loaded_stop'],b.LOADED_R2_PRIOR.rsplit('_',1)[1])
        self.assertFalse(spec['training_authorized'])
        self.assertEqual(spec['conditional_mixed_smoke_controls'],0)


class LoadedR3Test(unittest.TestCase):
    def actual(self):
        import tarfile,io,json,numpy as np
        location=os.environ.get('B3_R4_ARCHIVE_DIR')
        if not location:self.skipTest('retained B0 R2 archive not supplied')
        with tarfile.open(Path(location)/b.LOADED_R3_ARCHIVE) as t:
            raw={m.name.rsplit('/',1)[-1]:t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith(b.LOADED_R3_PRIOR+'/')}
        return json.loads(raw['loaded_fork.json']),{k:dict(np.load(io.BytesIO(v),allow_pickle=False)) for k,v in raw.items() if k.endswith('.npz')},json.loads(raw['plan.json'])

    def test_actual_r2_r3_local_admission_and_noise(self):
        import numpy as np
        f,z,old=self.actual();plant=np.asarray(f['plant']);origin=np.tile([1.,0.],(16,1))
        history=b.loaded_r3_prior(os.environ['B3_R4_ARCHIVE_DIR'],old['parent'],old['model'])
        for t in (3,7):
            reps=[z[f't{t}_{k}.npz'] for k in b.LOADED_R3_NULL_ARMS]
            prod=z[f'prefix_{t+1:02d}.npz']
            q=b.loaded_r3_local_null(reps,prod,plant,origin,history[str(t)],b.LOADED_R3_HELD[str(t)])
            self.assertEqual(q['eligible_count'],16 if t==3 else 15)
            self.assertEqual([x['lane'] for x in q['lanes'] if not x['eligible']],[] if t==3 else [2])
            self.assertEqual(len(q['comparisons']),6)
            for name in ('pitch','roll'):
                for k,v in q['per_lane_noise'][name].items():
                    self.assertTrue(np.all(np.asarray(v)>=np.asarray(history[str(t)][name][k])))
                    self.assertTrue(np.all(np.asarray(v)>=np.asarray(q['fresh_per_lane_noise'][name][k])))

    def test_r3_fresh_failure_only_affected_lane_and_targets_mask(self):
        import numpy as np
        f,z,old=self.actual();plant=np.asarray(f['plant']);origin=np.tile([1.,0.],(16,1))
        hist=b.loaded_r3_prior(os.environ['B3_R4_ARCHIVE_DIR'],old['parent'],old['model'])['3']
        a=z['t3_baseline.npz'];changed=copy.deepcopy(a);changed['qvel'][1,5,6]+=.025
        prod=z['prefix_04.npz']
        q=b.loaded_r3_local_null([a,a,changed],prod,plant,origin,hist,[2])
        self.assertEqual([x['lane'] for x in q['lanes'] if not x['eligible']],[2,5])
        base=prod['target'];prev=z['prefix_03.npz']['target']
        lo,hi=np.asarray(f['joint_range']).T
        targets,deltas=b.loaded_targets(base,prev,lo,hi,plant)
        original=copy.deepcopy(targets)
        eligible=np.array([x['eligible'] for x in q['lanes']])
        b.loaded_r3_mask_targets(base,targets,deltas,eligible)
        for k,x in targets.items():
            np.testing.assert_array_equal(x[[2,5]],base[[2,5]])
            np.testing.assert_array_equal(x[eligible],original[k][eligible])
        for x in deltas.values():self.assertTrue(np.all(x[[2,5]]==0))
        changed['ctrl'][0,0,0]+=.001
        with self.assertRaisesRegex(RuntimeError,'INPUT_IDENTITY'):
            b.loaded_r3_local_null([a,a,changed],prod,plant,origin,hist,[])

    def test_r3_plan_new_one_use_scope(self):
        import contextlib,io,json,sys,types
        from unittest.mock import patch
        from . import terrain_runtime as rt
        _,_,old=self.actual();location=os.environ['B3_R4_ARCHIVE_DIR']
        fake=dict(source='new_r3_source',recovery_parent=dict(policy=old['parent']),
                  cp3_pd=dict(model_sha256=old['model']),b_smoke=dict(lanes=128))
        boot=types.SimpleNamespace(ssrpc_bootstrap_identity=lambda _: 'test_bootstrap')
        stream=io.StringIO()
        with (patch.object(rt,'STORAGE',Path(location)),patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.object(b,'cp3_host_check',return_value=fake),
              patch.dict(sys.modules,{'m463_push_ppo_train':boot}),contextlib.redirect_stdout(stream)):
            b.cp3_directional_check(loaded_r3=True)
        lines=stream.getvalue().splitlines();spec=json.loads(lines[0].split('=',1)[1])
        self.assertEqual(lines[1].split('=',1)[1],b.digest(rt.canonical(spec)))
        self.assertEqual(spec['schema'],'B3_LOADED_B0_B1_R3_1')
        self.assertEqual(spec['dispatched_controls_cap'],480)
        self.assertEqual(128+32*len(spec['arms']),480)
        self.assertEqual(spec['prior_held_lanes'],{'3':[],'7':[2]})
        self.assertEqual(spec['b0_tolerances'],b.LOADED_R2_NULL)
        self.assertEqual(spec['wrench_tolerances'],b.LOADED_R2_WRENCH)
        self.assertFalse(spec['training_authorized'])
        self.assertEqual(spec['conditional_mixed_smoke_controls'],0)



class LoadedB2Test(unittest.TestCase):
    def old(self):
        import json,tarfile
        location=os.environ.get('B3_R4_ARCHIVE_DIR')
        if not location:self.skipTest('retained B1-R3 archive not supplied')
        with tarfile.open(Path(location)/b.LOADED_B2_ARCHIVE) as t:
            return location,json.load(t.extractfile(b.LOADED_B2_PRIOR+'/plan.json'))

    def test_actual_prior_pins_and_ankle_comparison(self):
        import numpy as np
        location,old=self.old()
        r=b.loaded_b2_prior(location,old['parent'],old['model'])
        self.assertEqual(r['held'],{'3':[],'7':[2]})
        self.assertEqual(len(r['raw_null_pins']),6)
        for tick in ('3','7'):
            for name,half in (('pitch',.2),('roll',.1)):
                rows=r['benchmark'][tick][name]
                good=[x for x in rows if x['local_valid']]
                self.assertEqual(len(good),16 if tick=='3' else 15)
                np.testing.assert_allclose([x['signals']['actuator_nm']['contrast'] for x in good],2*half,atol=1e-5)
            for row in r['history'][tick].values():
                self.assertTrue(all(np.asarray(x).shape==(16,) and np.min(x)>=0 for x in row.values()))
        with self.assertRaisesRegex(RuntimeError,'PRIOR_SCOPE'):
            b.loaded_b2_prior(location,old['parent'],'wrong_model')

    def test_equal_torque_and_margin_mask(self):
        import numpy as np
        plant=np.repeat([0,1,0,1],4);kp=np.full(29,75.)
        base=np.zeros((16,29),np.float32);previous=base.copy()
        base[1,0]=.999;previous[1,0]=.999
        base[3,13]=.099
        elig=np.ones(16,bool);elig[2]=False
        targets,deltas,idx=b.loaded_b2_targets(base,previous,-np.ones(29),np.ones(29),plant,kp,elig)
        for axis,(j,h) in b.LOADED_B2_AXES.items():
            p=targets[axis+'_positive'];m=targets[axis+'_negative']
            np.testing.assert_allclose((p+m)/2,base,atol=1e-7)
            np.testing.assert_array_equal(p[2],base[2]);np.testing.assert_array_equal(m[2],base[2])
            valid=deltas[axis]>0
            np.testing.assert_allclose((p-m)[np.arange(16),idx[axis]][valid]*75,2*h,atol=1e-5)
            self.assertTrue(np.all(np.count_nonzero(p-base,axis=1)<=1))
        self.assertEqual(deltas['hip_pitch'][1],0)
        self.assertEqual(deltas['waist_roll'][3],0)
        self.assertEqual(idx['hip_pitch'][4],6);self.assertEqual(idx['waist_pitch'][4],14)

    def fixture(self):
        import numpy as np
        n=16
        a={k:np.zeros((10,n,d)) for k,d in [('qpos',36),('pre_qpos',36),('qvel',35),
             ('pre_qvel',35),('ctrl',29),('pre_com',2),('com',2),('integrated_accel',35),('loads_bw',6),
             ('qfrc_actuator',35),('qfrc_contact',35),('qfrc_passive',35),('qfrc_bias',35),
             ('qfrc_limit',35),('qfrc_other_constraint',35),('shin_gap_m',2)]}
        a['com_z']=a['pre_com_z']=np.zeros((10,n))
        a['loads_bw'][:,:,4]=.8;a['other_active']=np.zeros((10,n))
        return a,np.repeat([0,1,0,1],4),np.tile([1.,0.],(16,1))

    def test_signal_torque_noise_and_unsafe(self):
        import numpy as np
        a,plant,origin=self.fixture();ix=b.loaded_b2_indices(plant,0);n=np.arange(16)
        p=copy.deepcopy(a);m=copy.deepcopy(a)
        p['qfrc_actuator'][:,n,ix+6]=.2;m['qfrc_actuator'][:,n,ix+6]=-.2
        p['com'][-1,:,0]=2e-5;m['com'][-1,:,0]=-2e-5
        p['qpos'][-1,1,7]=1.01;p['qfrc_actuator'][0,2,ix[2]+6]=.1
        hist={'com_toward_m':np.zeros(16)};hist['com_toward_m'][3]=3e-5
        rows=b.loaded_b2_signal([(p,m),(p,m)],[a,a,a],plant,ix,origin,hist,np.full(16,.2/75),.2,
                                -np.ones(29),np.ones(29),-50*np.ones(29),50*np.ones(29))
        self.assertTrue(rows[0]['signals']['com_toward_m']['clean_resolved'])
        self.assertFalse(rows[1]['clean_pair']);self.assertFalse(rows[2]['torque_matched'])
        self.assertFalse(rows[3]['signals']['com_toward_m']['resolved'])
        self.assertAlmostEqual(rows[0]['arm_effect_vs_null']['com_toward_m']['positive'][0],2e-5)

    def test_conditional_mix_two_segments_and_matched_readback(self):
        import numpy as np
        a,plant,origin=self.fixture();base=a['ctrl'][0]
        elig=np.ones(16,bool);elig[2]=False;lo=-np.ones(29);hi=np.ones(29)
        targets,deltas,idx=b.loaded_b2_targets(base,base,lo,hi,plant,np.full(29,75.),elig)
        rows={}
        for axis,(j,tau) in b.LOADED_B2_AXES.items():
            p=copy.deepcopy(a);m=copy.deepcopy(a)
            p['qfrc_actuator'][:,np.arange(16),idx[axis]+6]=tau
            m['qfrc_actuator'][:,np.arange(16),idx[axis]+6]=-tau
            # hip/knee pitch alone useful; no lateral improvement => sagittal fallback.
            if axis in ('hip_pitch','knee_pitch'):
                p['com'][-1,:,0]=2e-5;m['com'][-1,:,0]=-2e-5
            rows[axis]=b.loaded_b2_signal([(p,m),(p,m)],[a,a,a],plant,idx[axis],origin,{},deltas[axis],tau,lo,hi,lo*50,hi*50)
        mix,choice=b.loaded_b2_select_mix(rows,targets,base,elig)
        self.assertEqual([x['axis'] for x in choice[0]['components']],['hip_pitch','knee_pitch'])
        self.assertEqual(choice[2]['components'],[])
        self.assertLessEqual(float(np.max(np.sum(abs(mix-base)*75,axis=1))),.200001)
        p=copy.deepcopy(a);m=copy.deepcopy(a);p['com'][-1,:,0]=2e-5;m['com'][-1,:,0]=-2e-5
        p['qfrc_actuator'][:,:,6:]=mix[None,:,:]*75;m['qfrc_actuator'][:,:,6:]=-mix[None,:,:]*75
        mixed=b.loaded_b2_mix_review([(p,m),(p,m)],[a,a,a],choice,plant,origin,lo,hi,lo*50,hi*50,{})
        self.assertTrue(mixed[0]['local_coordination_witness'])
        self.assertTrue(mixed[0]['absolute_approach'])
        self.assertFalse(mixed[2]['local_coordination_witness'])
        p['loads_bw'][:,0,5]=.02
        self.assertFalse(b.loaded_b2_mix_review([(p,m),(p,m)],[a,a,a],choice,plant,origin,lo,hi,lo*50,hi*50,{})[0]['local_coordination_witness'])

    def test_new_plan_digest_and_no_native(self):
        import contextlib,io,json,sys,types
        from unittest.mock import patch
        from . import terrain_runtime as rt
        location,old=self.old()
        fake=dict(source='new_b2_source',recovery_parent=dict(policy=old['parent']),
                  cp3_pd=dict(model_sha256=old['model']),b_smoke=dict(lanes=128))
        boot=types.SimpleNamespace(ssrpc_bootstrap_identity=lambda _: 'test_bootstrap')
        stream=io.StringIO()
        with (patch.object(rt,'STORAGE',Path(location)),patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.object(b,'cp3_host_check',return_value=fake),
              patch.dict(sys.modules,{'m463_push_ppo_train':boot}),contextlib.redirect_stdout(stream)):
            b.cp3_directional_check(loaded_b2=True)
            with self.assertRaisesRegex(RuntimeError,'DIRECTION_PLAN_DRIFT'):b.cp3_directional_check('0'*64,loaded_b2=True)
        lines=stream.getvalue().splitlines();spec=json.loads(lines[0].split('=',1)[1])
        self.assertEqual(lines[1].split('=',1)[1],b.digest(rt.canonical(spec)))
        self.assertEqual(spec['schema'],'B3_LOADED_B2_1')
        self.assertEqual(spec['dispatched_controls_cap'],992)
        self.assertEqual(128+32*(len(spec['arms'])+len(spec['conditional_mix_arms'])),992)
        self.assertEqual(spec['prior_held_lanes'],{'3':[],'7':[2]})
        self.assertFalse(spec['training_authorized']);self.assertNotIn('proposed_training',spec)
        self.assertEqual(spec['conditional_mixed_smoke_controls'],0)
        self.assertNotIn('pitch_positive_1',spec['arms'])


class LoadedDynamicTest(unittest.TestCase):
    def test_real_b2_receipt(self):
        import json
        location=os.environ.get('IARL_B2_RESULT_DIR')
        if not location:self.skipTest('B2 archive location not supplied')
        folder=Path(location)
        if (folder/b.DYN_PRIOR).is_dir():
            old=json.loads((folder/b.DYN_PRIOR/'plan.json').read_text())
        else:
            old=dict(parent=dict(bytes=1836606,name='policy_003932160.msgpack',sha256='e5aa45d274b5b4b0bfd187287613d5bcfba37d86f73f9ff2c9a2dc8efbc2940f'),
                model='740b857f83d386bb3333d03007a065a3f824f058188d13d3ee1383e57e6d6643')
        result=b.loaded_dynamic_prior(folder,old['parent'],old['model'])
        self.assertEqual(result['held'],{'3':[],'7':[2]})
        self.assertEqual(len(result['raw_pins']),62)
        with self.assertRaisesRegex(RuntimeError,'DYN_PRIOR_SCOPE'):
            b.loaded_dynamic_prior(folder,old['parent'],'wrong-model')

    def test_dynamic_plan_only_and_fresh_digest(self):
        import contextlib,io,json,sys,types
        from unittest.mock import patch
        from . import terrain_runtime as rt
        fake=dict(source='dynamic_source',recovery_parent=dict(policy='parent'),cp3_pd=dict(model_sha256='model'),b_smoke=dict(lanes=128))
        prior=dict(held={'3':[],'7':[2]},noise={},raw_pins={})
        reference=(dict(parent='parent',model='model',seed=26031841),{}, {})
        boot=types.SimpleNamespace(ssrpc_bootstrap_identity=lambda _: 'test_bootstrap')
        stream=io.StringIO()
        with (patch.object(b,'cp3_host_check',return_value=fake),patch.object(b,'loaded_retained',return_value=reference),
              patch.object(b,'loaded_dynamic_prior',return_value=prior),patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.dict(sys.modules,{'m463_push_ppo_train':boot}),patch.dict(os.environ,{'IARL_DYNAMIC_LAUNCHER_SHA256':'a'*64}),
              contextlib.redirect_stdout(stream)):
            b.cp3_directional_check(loaded_dynamic=True)
            with self.assertRaisesRegex(RuntimeError,'DIRECTION_PLAN_DRIFT'):
                b.cp3_directional_check('0'*64,loaded_dynamic=True)
        lines=stream.getvalue().splitlines();plan=json.loads(lines[0].split('=',1)[1])
        self.assertEqual(lines[1].split('=',1)[1],b.digest(rt.canonical(plan)))
        self.assertEqual(plan['schema'],'B3_LOADED_B2_DYNAMIC_1')
        self.assertEqual(plan['dispatched_controls_cap'],4448)
        self.assertEqual(plan['launcher_sha256'],'a'*64)
        self.assertFalse(plan['training_authorized']);self.assertNotIn('proposed_training',plan)
        self.assertNotIn('probe_axes',plan);self.assertEqual(plan['conditional_mixed_smoke_controls'],0)

    def test_budget_and_pulse(self):
        self.assertEqual(b.DYN_CAP,4448)
        self.assertEqual(b.DYN_PULSE[-4:],(0.,)*4)
        self.assertTrue(all(abs(sum(abs(x) for x in v)-1)<1e-8 for v in b.DYN_ALLOC.values()))

    def test_symmetric_target_and_mask(self):
        import numpy as np
        n=16;h=len(b.DYN_PULSE)
        plant=np.repeat([0,1,0,1],4);kp=np.full(29,75.);kp[[4,10]]=20
        base=np.zeros((h,n,29),np.float32);base[:,3,4]=.999
        eligible=np.ones(n,bool);eligible[2]=False
        targets,scale=b.loaded_dynamic_targets(base,base[0],-np.ones(29),np.ones(29),plant,kp,eligible)
        self.assertEqual(scale[2],0);self.assertEqual(scale[3],0)
        for arm in b.DYN_ALLOC:
            p,m=targets[arm,1],targets[arm,-1]
            np.testing.assert_allclose((p+m)/2,base,atol=1e-7)
            np.testing.assert_array_equal(p[-4:],base[-4:])
            np.testing.assert_allclose(np.sum(np.abs((p-base)*kp),axis=-1),
                b.DYN_NM*np.asarray(b.DYN_PULSE)[:,None]*scale,atol=1e-5)
            self.assertTrue(np.all(p[:,0,4]<=0));self.assertTrue(np.all(p[:,4,10]<=0))
        self.assertAlmostEqual(scale[0],1.)

    def fixture(self):
        import numpy as np
        h,n,ns=len(b.DYN_PULSE),16,10
        z={k:np.zeros((h,ns,n,d)) for k,d in [('pre_qpos',36),('qpos',36),('qvel',35),
            ('pre_com',2),('com',2),('loads_bw',6),('shin_gap_m',2),('qfrc_actuator',35)]}
        z['foot_xy']=np.zeros((h,ns,n,2,2));z['foot_xy'][...,0]=1.
        z['pre_com_z']=z['com_z']=np.zeros((h,ns,n))
        z['contact_valid']=np.ones((h,ns,n));z['other_active']=np.zeros((h,ns,n))
        plant=np.repeat([0,1,0,1],4);lane=np.arange(n)
        z['loads_bw'][:,:,lane,plant]=.5;z['loads_bw'][:,:,lane,3-plant]=.2
        z['loads_bw'][...,4]=.7
        origin=np.ones((n,2));origin[:,1]=0
        return z,plant,origin

    def test_replicated_absolute_release_gate(self):
        import numpy as np
        a,plant,origin=self.fixture();p=copy.deepcopy(a);m=copy.deepcopy(a)
        lane=np.arange(16)
        p['com'][...,0]=np.arange(1,13)[:,None,None]*.001
        p['qpos'][...,2]=.01
        p['loads_bw'][:,:,lane,plant]=.7;p['loads_bw'][:,:,lane,3-plant]=0
        p['shin_gap_m'][:,:,lane,1-plant]=.002
        ix=np.stack((6*plant+4,6*plant,np.full(16,14)),axis=-1)
        p['qfrc_actuator'][0,0,lane[:,None],ix+6]=b.DYN_NM*b.DYN_PULSE[0]*np.asarray(b.DYN_ALLOC['steer'])
        m['qfrc_actuator'][0,0,lane[:,None],ix+6]=-b.DYN_NM*b.DYN_PULSE[0]*np.asarray(b.DYN_ALLOC['steer'])
        scale=np.ones(16);eligible=np.ones(16,bool)
        def score(null=(a,a,a),pairs=None):
            return b.loaded_dynamic_score(null,{'steer':[(p,m),(p,m)] if pairs is None else pairs},
                scale,plant,origin,-np.ones(29),np.ones(29),-50*np.ones(29),50*np.ones(29),eligible)['steer']
        rows=score()
        self.assertTrue(all(r['witness'] and r['clearance'] for r in rows))
        # Relative mitigation of outward drift is not absolute approach.
        p['com'][...,0]=-np.arange(1,13)[:,None,None]*.001
        self.assertFalse(any(r['witness'] for r in score()))
        p['com'][...,0]=np.arange(1,13)[:,None,None]*.001
        # A transient forbidden contact cannot be erased by later recovery.
        p['other_active'][2,:,0]=1
        self.assertFalse(score()[0]['witness'])
        p['other_active'][2,:,0]=0
        # Held lane and dynamic null drift block even a favorable arm.
        eligible[1]=False
        null=copy.deepcopy(a);null['qvel'][3,:,2,0]=.02
        rows=score((a,a,null))
        self.assertFalse(rows[1]['witness']);self.assertFalse(rows[2]['witness'])
        self.assertTrue(rows[3]['witness'])
        # A single unreplicated or mismatched torque cannot pass.
        q=copy.deepcopy(p);q['qfrc_actuator'][0,0,3,ix[3,0]+6]=0
        self.assertFalse(score(pairs=[(p,m),(q,m)])[3]['witness'])


class LoadedSearchTest(unittest.TestCase):
    def test_real_dynamic_prior(self):
        import json
        path=os.environ.get('IARL_DYNAMIC_RESULT_DIR')
        if not path:self.skipTest('dynamic result archive path not supplied')
        folder=Path(path)
        old=dict(parent=dict(bytes=1836606,name='policy_003932160.msgpack',sha256='e5aa45d274b5b4b0bfd187287613d5bcfba37d86f73f9ff2c9a2dc8efbc2940f'),
                 model='740b857f83d386bb3333d03007a065a3f824f058188d13d3ee1383e57e6d6643')
        result=b.search_prior(folder,old['parent'],old['model'])
        self.assertEqual(len(result['raw_pins']),36)
        self.assertEqual(len(result['prior_null']['3']['eligible_lanes']),13)
        with self.assertRaisesRegex(RuntimeError,'SEARCH_PRIOR_SCOPE'):
            b.search_prior(folder,old['parent'],'wrong-model')

    def test_action_space_budget_and_release(self):
        import numpy as np
        self.assertEqual(b.SEARCH_CAP,3840)
        plant=np.array([0,1]);basis=b.search_basis(plant);self.assertEqual(basis.shape,(2,6,29))
        self.assertEqual(basis[0,0,4],-1.);self.assertEqual(basis[1,0,10],-1.)
        self.assertEqual(basis[0,3,6],1.);self.assertEqual(basis[1,3,0],1.)
        self.assertEqual(basis[0,4,9],1.);self.assertEqual(basis[1,4,3],1.)
        init=b.search_initial(2);self.assertEqual(init.shape,(16,2,2,6))
        self.assertTrue(np.all(init[0]==0))
        refined=b.search_refine(init[13]);np.testing.assert_array_equal(refined,b.search_refine(init[13]))
        np.testing.assert_array_equal(refined[1],init[13])
        actor=np.full((2,29),.7,np.float32)
        for t in range(b.SEARCH_HORIZON):
            action=b.search_action(np,actor,basis,refined[4],t)
            self.assertLessEqual(float(np.max(np.abs(action))),1.)
            self.assertLessEqual(float(np.max(abs(action-actor))),b.SEARCH_AMPLITUDE+1e-6)
            if t==0 or t>=b.SEARCH_PULSE:np.testing.assert_array_equal(action,actor)
        self.assertFalse(np.all(b.search_action(np,actor,basis,init[13],12)==actor))

    def fixture(self):
        import numpy as np
        h,n=b.SEARCH_HORIZON,2;plant=np.array([0,1])
        z={k:np.zeros((h,n,d)) for k,d in [('qpos',36),('qvel',35),('com',2),('loads_bw',6),
            ('shin_gap',2),('actuator_nm',29),('action',29),('actor',29),('target',29)]}
        for k in ('live','valid'):z[k]=np.ones((h,n),bool)
        for k in ('done','fatal','other_active','joint_excess','ctrl_excess'):z[k]=np.zeros((h,n))
        z['foot_xyz']=np.zeros((h,n,2,3));z['foot_xyz'][...,0]=1.
        z['loads_bw'][:,np.arange(n),plant]=.5;z['loads_bw'][:,np.arange(n),3-plant]=.2;z['loads_bw'][...,4]=.7
        return z,plant,np.tile([1.,0.],(n,1))

    def test_physical_witness_vs_relative_only_and_invalid(self):
        import numpy as np
        z,plant,origin=self.fixture();p=copy.deepcopy(z);rev=copy.deepcopy(z)
        p['com'][...,0]=np.arange(1,b.SEARCH_HORIZON+1)[:,None]*.001
        p['qpos'][...,2]=.01;p['loads_bw'][:,np.arange(2),plant]=.7
        p['loads_bw'][:,np.arange(2),3-plant]=0
        p['shin_gap'][:,np.arange(2),1-plant]=.002
        get=lambda x:b.search_metrics(x,plant,origin,np.zeros((2,2)),np.zeros(2),-50*np.ones(29),50*np.ones(29))
        base=get(z)
        good,clear=b.search_gate(get(p),base,reverse=get(rev))
        self.assertTrue(np.all(b.search_dwell(good)&b.search_dwell(clear)))
        p['com'][...,0]=-np.arange(1,b.SEARCH_HORIZON+1)[:,None]*.001
        z['com'][...,0]=p['com'][...,0]-.005
        self.assertFalse(np.any(b.search_dwell(b.search_gate(get(p),get(z))[0])))
        p['com'][...,0]=np.arange(1,b.SEARCH_HORIZON+1)[:,None]*.001
        p['other_active'][4,0]=1
        good,clear=b.search_gate(get(p),base)
        self.assertFalse(b.search_dwell(good)[0]);self.assertTrue(b.search_dwell(good)[1])
        p['other_active'][4,0]=0;p['joint_excess'][3,1]=.001
        self.assertFalse(b.search_dwell(b.search_gate(get(p),base)[0])[1])
        self.assertLess(b.search_rank(get(p),base)[1],-1e8)

    def test_numeric_parity_and_actual_target_contrast(self):
        import numpy as np
        z,_,_=self.fixture();p=copy.deepcopy(z);null=copy.deepcopy(z)
        self.assertTrue(np.all(b.search_null([z,p])))
        null['qvel'][20,0,0]=.02
        self.assertEqual(b.search_null([z,null]).tolist(),[False,True])
        p['action'][1,0,0]=.1
        self.assertFalse(np.any(b.search_delivered(p,z)))
        p['target'][1,0,0]=.01
        self.assertEqual(b.search_delivered(p,z).tolist(),[True,False])
        self.assertFalse(np.any(b.search_delivered(p,z,p)))

    def test_search_plan_only(self):
        import contextlib,io,json,sys,types
        from unittest.mock import patch
        from . import terrain_runtime as rt
        fake=dict(source='search_source',recovery_parent=dict(policy='parent'),cp3_pd=dict(model_sha256='model'),b_smoke=dict(lanes=128))
        reference=(dict(parent='parent',model='model',seed=26031841),{}, {})
        boot=types.SimpleNamespace(ssrpc_bootstrap_identity=lambda _: 'test_bootstrap')
        stream=io.StringIO()
        with (patch.object(b,'cp3_host_check',return_value=fake),patch.object(b,'loaded_retained',return_value=reference),
              patch.object(b,'search_prior',return_value=dict(raw_pins={},prior_null={})),
              patch.object(rt,'prepare_native',side_effect=AssertionError),
              patch.dict(sys.modules,{'m463_push_ppo_train':boot}),patch.dict(os.environ,{'IARL_SEARCH_LAUNCHER_SHA256':'b'*64}),
              contextlib.redirect_stdout(stream)):
            b.cp3_directional_check(loaded_search=True)
            with self.assertRaisesRegex(RuntimeError,'DIRECTION_PLAN_DRIFT'):
                b.cp3_directional_check('0'*64,loaded_search=True)
        lines=stream.getvalue().splitlines();plan=json.loads(lines[0].split('=',1)[1])
        self.assertEqual(lines[1].split('=',1)[1],b.digest(rt.canonical(plan)))
        self.assertEqual(plan['schema'],'B3_LOADED_B2_SEARCH_1')
        self.assertEqual(plan['controls'],40);self.assertEqual(plan['dispatched_controls_cap'],3840)
        self.assertNotIn('proposed_training',plan);self.assertNotIn('physics_only',plan)
        self.assertFalse(plan['training_authorized']);self.assertEqual(plan['conditional_mixed_smoke_controls'],0)



class SearchRetainedReviewTest(unittest.TestCase):
    def test_reject_wrong_archive_pin(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'invalid.tar.gz';p.write_bytes(b'not owner bytes')
            with self.assertRaisesRegex(RuntimeError,'REVIEW_OUTER_SHA'):
                b.search_review_members(p,b.SEARCH_RESULT_OUTER_SHA,b.SEARCH_RESULT_INNER,
                    b.SEARCH_RESULT_INNER_SHA,{'plan.json'})

    def test_nonfinite_npz_rejected(self):
        import numpy as np,io
        f=io.BytesIO();np.savez(f,value=np.array([np.inf]))
        with self.assertRaisesRegex(RuntimeError,'REVIEW_NONFINITE'):
            b.search_review_npz(f.getvalue())

    def test_exact_owner_search_review(self):
        import numpy as np
        a=os.environ.get('B2_SEARCH_ARCHIVE');d=os.environ.get('B2_DYNAMIC_ARCHIVE')
        if not a or not d:self.skipTest('owner archives not configured')
        r=b.review_search_receipt(a,d)
        self.assertTrue(r['receipt_valid']);self.assertEqual(r['new_native_controls'],0)
        self.assertEqual(r['counts'],dict(search_initial=1280,search_refine=1280,validation=0))
        self.assertFalse(r['training_authorized']);self.assertEqual(r['discovery_null'],[False,False])
        self.assertEqual([m['rows'] for m in r['mapping_replay']],[626,761])
        self.assertTrue(all(m['max_error_rad']<1e-6 for m in r['mapping_replay']))
        self.assertEqual([x['plant'] for x in r['physical']],[1,1])
        self.assertEqual([x['clean_clearance_endpoint_count'] for x in r['physical']],[0,0])
        self.assertEqual([x['best_fixed_approach_from_control1_mm'] for x in r['physical']],[0.,0.])
        np.testing.assert_allclose([x['chosen_trace'][3]['live_recession_mm'] for x in r['physical']],
            [61.615,66.898],atol=.002,rtol=0)
        self.assertEqual([x['first_exceed_control'] for x in r['numerical_null'] if x['metric']=='qvel'],[[21,29]])
        self.assertEqual(r['decision'],'HOLD_CP3_PPO_REDESIGN_CONTACT_CURRICULUM')


if __name__=='__main__':unittest.main(verbosity=2)
