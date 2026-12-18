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
if __name__=='__main__':unittest.main(verbosity=2)
