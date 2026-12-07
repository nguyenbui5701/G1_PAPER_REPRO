import unittest
import scphc_r4b as b


def row(age,**kw):
    x=dict(age=age,iarl_safe=True,valid=True,sync=True,terminal=False,timeout=False,refresh=False,changed=False,ext_censored=False,
           left_load=.1,right_load=0.,tilt=0.,track_l=1.,track_a=.75,control=False,joint=False,force=False,collision=False)
    x.update(kw)
    return x


class TestR4B(unittest.TestCase):
    def test_strict_pre_post(self):
        for phase,start in [('pre',190),('post',91)]:
            x=b.window_attribution([row(i) for i in range(start,start+10)],phase)
            self.assertTrue(x['strict']); self.assertEqual(x['r3_tail_label'],'safe' if phase=='post' else None)
    def test_control_only(self):
        x=b.row_attribution(row(99,control=True,iarl_safe=False))
        self.assertEqual(x['mask'],1); self.assertTrue(x['no_physical_flag']); self.assertFalse(x['strict']); self.assertFalse(x['request_feasible'])
    def test_joint_force_collision_overlap(self):
        x=b.row_attribution(row(99,joint=True,force=True,collision=True,iarl_safe=False))
        self.assertEqual(x['mask'],14); self.assertFalse(x['no_physical_flag'])
    def test_tracking_and_load_overlap(self):
        x=b.window_attribution([row(i,left_load=0.,tilt=20.,track_l=.1,track_a=.1) for i in range(91,101)],'post')
        self.assertEqual(x['union'],240); self.assertEqual(x['r3_tail_label'],'live_other'); self.assertEqual(sum(x['usable_hist']),10)
    def test_one_tick_unsafe(self):
        rows=[row(i) for i in range(91,101)]; rows[0]=row(91,control=True,iarl_safe=False)
        x=b.window_attribution(rows,'post'); self.assertEqual(x['r3_tail_label'],'live_unsafe'); self.assertEqual(x['reasons']['control'],1)
    def test_invalid_censor_incomplete(self):
        for flags in [{'valid':False},{'terminal':True},{'timeout':True},{'refresh':True},{'changed':True},{'ext_censored':True},{'sync':False}]:
            rows=[row(i) for i in range(91,101)]; rows[-1]=row(100,**flags)
            x=b.window_attribution(rows,'post'); self.assertFalse(x['strict']); self.assertIsNone(x['r3_tail_label'])
        self.assertFalse(b.window_attribution([row(91)],'post')['complete'])
    def test_tampered_safe(self):
        with self.assertRaisesRegex(ValueError,'NATIVE_SAFE_BIND'): b.row_attribution(row(91,control=True))
    def test_clock_and_nonfinite(self):
        with self.assertRaisesRegex(ValueError,'WINDOW_CLOCK'): b.window_attribution([row(92)],'post')
        with self.assertRaisesRegex(ValueError,'FINITE'): b.row_attribution(row(91,tilt=float('nan')))
    def test_requested_not_applied(self):
        v=[2.]+[0.]*28; bounds=[(-1.,1.)]*29; lim=[True]*29
        for mode in (True,False,None):
            x=b.control_witness(v,v,bounds,lim,mode); self.assertTrue(x['request_excess']); self.assertFalse(x['actual_effective_verified'])
            self.assertEqual(None if x['conditional_effective'] is None else x['conditional_effective'][0],None if mode is None else 1. if mode else 2.)
        with self.assertRaisesRegex(ValueError,'REQUEST_STORED_BIND'): b.control_witness(v,[0.]*29,bounds,lim,True)
    def test_exact_thresholds(self):
        x=b.row_attribution(row(99,left_load=b.LOAD,tilt=15.,track_l=b.TRACK_L,track_a=b.TRACK_A))
        self.assertTrue(x['strict'])

    def test_close_precedence_and_no_postclose(self):
        for flags,status in [({'valid':False,'terminal':True},'invalid'),({'terminal':True,'timeout':True},'censored'),({'terminal':True,'ext_censored':True},'terminal'),({'terminal':True},'terminal')]:
            x=b.window_attribution([row(i) for i in range(91,100)]+[row(100,**flags)],'post')
            self.assertEqual(x[status],1); self.assertIsNone(x['r3_tail_label'])
        with self.assertRaisesRegex(ValueError,'WINDOW_AFTER_CLOSE'): b.window_attribution([row(91,terminal=True),row(92)],'post')
    def test_f32_overflow_signed_zero_and_domain(self):
        with self.assertRaisesRegex(ValueError,'F32_RANGE'): b.f32(1e100)
        with self.assertRaisesRegex(ValueError,'RAW_DOMAIN'): b.row_attribution(row(91,left_load=-1e-100))
        with self.assertRaisesRegex(ValueError,'REQUEST_STORED_BIND'): b.control_witness([-0.]+[0.]*28,[0.]*29,[(-1.,1.)]*29,[True]*29,True)
    def test_range_semantics(self):
        x=b.range_diagnostics([2.,1.,0.,0.]+[0.]*25,[(-1.,1.),(-1.,1.),(0.,0.),(0.,0.)]+[(-2.,2.)]*25,[True,True,True,False]+[True]*25)
        self.assertEqual(x[0]['overshoot'],1.); self.assertEqual(x[0]['relative_overshoot'],.5)
        self.assertEqual(x[1]['signed_utilization'],1.); self.assertTrue(x[1]['at_bound']); self.assertFalse(x[1]['excess'])
        self.assertIsNone(x[2]['relative_overshoot']); self.assertIsNone(x[3]['overshoot']); self.assertIsNone(x[3]['at_bound'])
    def test_actuation_flag_binding(self):
        kw=dict(request=[2.]+[0.]*28,stored=[2.]+[0.]*28,control_range=[(-1.,1.)]*29,control_limited=[True]*29,
                joint=[0.]*29,joint_range=[(-1.,1.)]*29,joint_limited=[True]*29,force=[1.]+[0.]*28,force_range=[(-1.,1.)]*29,force_limited=[True]*29,clamp_enabled=True)
        x=b.actuator_attribution(row(99,control=True,iarl_safe=False),**kw)
        self.assertTrue(x['ranges']['force'][0]['at_bound']); self.assertFalse(x['ranges']['force'][0]['excess']); self.assertFalse(x['hardware_reserve_verified'])
        with self.assertRaisesRegex(ValueError,'RANGE_FLAG_BIND_control'): b.actuator_attribution(row(99),**kw)
    def test_motion_all_ids_and_tracking_tamper(self):
        for m,u in enumerate(b.COMMANDS):
            pre=[dict(row=row(i),motion=m,command=u,velocity=u) for i in range(190,200)]
            post=[dict(row=row(i),motion=m,command=u,velocity=u) for i in range(91,101)]
            x=b.motion_comparison(pre,post,m); self.assertTrue(x['support_comparable']); self.assertEqual(x['post']['linear']['max'],0.); self.assertIsNone(x['mastery'])
        with self.assertRaisesRegex(ValueError,'TRACK_BIND'): b.motion_row(dict(row=row(91),motion=0,command=(0.,0.,0.),velocity=(1.,0.,0.)),0)
        with self.assertRaisesRegex(ValueError,'COMMAND_BIND'): b.motion_row(dict(row=row(91),motion=0,command=(.2,0.,0.),velocity=(.2,0.,0.)),0)
    def test_motion_unsafe_baseline_and_unmatched_support(self):
        pre=[dict(row=row(i,control=True,iarl_safe=False),motion=0,command=(0.,0.,0.),velocity=(0.,0.,0.)) for i in range(190,200)]
        post=[dict(row=row(i,left_load=0.,right_load=.1),motion=0,command=(0.,0.,0.),velocity=(0.,0.,0.)) for i in range(91,101)]
        x=b.motion_comparison(pre,post,0); self.assertEqual(x['baseline_status'],'BASELINE_UNQUALIFIED'); self.assertFalse(x['support_comparable']); self.assertIsNone(x['mastery'])
    def test_motion_relative_not_mastery(self):
        import math
        pre=[dict(row=row(i,track_l=math.exp(-.4**2/.25)),motion=0,command=(0.,0.,0.),velocity=(.4,0.,0.)) for i in range(190,200)]
        post=[dict(row=row(i,track_l=math.exp(-.3**2/.25)),motion=0,command=(0.,0.,0.),velocity=(.3,0.,0.)) for i in range(91,101)]
        x=b.motion_comparison(pre,post,0); self.assertLess(x['post']['linear']['mean'],x['pre']['linear']['mean']); self.assertFalse(x['post_strict']); self.assertIsNone(x['mastery'])

    def test_actuator_window_counts(self):
        def record(i,over):
            v=[2. if over else 0.]+[0.]*28
            kw=dict(request=v,stored=v,control_range=[(-1.,1.)]*29,control_limited=[True]*28+[False],
                    joint=[0.]*29,joint_range=[(-1.,1.)]*29,joint_limited=[True]*29,
                    force=[1.]+[0.]*28,force_range=[(-1.,1.)]*29,force_limited=[True]*29,clamp_enabled=True)
            return dict(row=row(i,control=over,iarl_safe=not over),actuator=kw)
        records=[record(i,i in (91,92)) for i in range(91,101)]
        x=b.actuator_window(records,'post'); self.assertTrue(x['complete']); self.assertFalse(x['strict'])
        self.assertEqual(x['axes']['control'][0]['excess_ticks'],2); self.assertEqual(x['axes']['force'][0]['bound_ticks'],10)
        self.assertIsNone(x['axes']['control'][28]['max_overshoot']); self.assertFalse(b.actuator_window(records[:2],'post')['complete'])



class TestR4B3(unittest.TestCase):
    def fixture(self,profile=2):
        key=(1,0,0,profile,0,1); n=3 if profile==4 else 2
        events={240+i*15:i+1 for i in range(n)}; final=max(events); due=240; rows=[]
        for age in range(final+101):
            event=events.get(age,0);gap=15 if event and event<n else None
            rows.append(dict(identity=key,tick=age,ordinal=event,due=due,gap=gap,row=row(age),command=(0.,0.,0.),velocity=(0.,0.,0.)))
            if event:due=age+gap if gap is not None else -1
        return key,rows
    def test_full_double_and_triple(self):
        for p in (2,4):
            k,r=self.fixture(p);x=b.episode_attribution(r,k,240)
            self.assertEqual(x['outcome'],'safe');self.assertTrue(x['pre_complete']);self.assertTrue(x['post_complete']);self.assertIsNone(x['mastery']);self.assertFalse(x['actual_provenance_verified'])
    def test_identity_and_clock(self):
        k,r=self.fixture();r[-1]['identity']=(2,*k[1:]);
        with self.assertRaisesRegex(ValueError,'EPISODE_ROW_KEY'): b.episode_attribution(r,k,240)
        k,r=self.fixture();r[201]['tick']+=1
        with self.assertRaisesRegex(ValueError,'EPISODE_CLOCK'): b.episode_attribution(r,k,240)
    def test_early_terminal_and_missing_tail(self):
        k,r=self.fixture();r[241]['row']['terminal']=True
        x=b.episode_attribution(r[:242],k,240);self.assertEqual(x['outcome'],'terminal');self.assertIsNone(x['motion']);self.assertFalse(x['post_complete'])
        with self.assertRaisesRegex(ValueError,'EPISODE_AFTER_CLOSE'): b.episode_attribution(r,k,240)
        k,r=self.fixture();self.assertEqual(b.episode_attribution(r[:-1],k,240)['outcome'],'pending')
    def test_invalid_prior_tail_and_expiry(self):
        k,r=self.fixture();r[50]['row']['valid']=False
        self.assertEqual(b.episode_attribution(r[:51],k,240)['outcome'],'invalid')
        k,r=self.fixture();r[240]['ordinal']=0;r[240]['gap']=None
        for z in r[241:249]:z['due']=240
        with self.assertRaisesRegex(ValueError,'EPISODE_EXPIRY_MISSING'): b.episode_attribution(r[:249],k,240)
    def test_preexposure_terminal_and_censor(self):
        k,r=self.fixture();r[50]['row']['terminal']=True
        self.assertEqual(b.episode_attribution(r[:51],k,240)['outcome'],'nonexposed')
        k,r=self.fixture();r[241]['row'].update(terminal=True,timeout=True)
        self.assertEqual(b.episode_attribution(r[:242],k,240)['outcome'],'censored')
    def test_model_metadata_drift(self):
        import copy
        kw=dict(request=[0.]*29,stored=[0.]*29,control_range=[(-1.,1.)]*29,control_limited=[True]*29,
                joint=[0.]*29,joint_range=[(-1.,1.)]*29,joint_limited=[True]*29,
                force=[0.]*29,force_range=[(-1.,1.)]*29,force_limited=[True]*29,clamp_enabled=True)
        records=[dict(row=row(i),actuator=copy.deepcopy(kw)) for i in range(91,101)]
        records[-1]['actuator']['force_range'][0]=(-2.,2.)
        with self.assertRaisesRegex(ValueError,'MODEL_WINDOW_DRIFT'): b.actuator_window(records,'post')

    def test_mid_episode_command_and_tracking_drift(self):
        k,r=self.fixture();r[50]['command']=(.2,0.,0.)
        with self.assertRaisesRegex(ValueError,'COMMAND_BIND'): b.episode_attribution(r,k,240)
        k,r=self.fixture();r[50]['velocity']=(1.,0.,0.)
        with self.assertRaisesRegex(ValueError,'TRACK_BIND'): b.episode_attribution(r,k,240)
    def test_pre_window_retained_on_later_terminal(self):
        k,r=self.fixture();r[241]['row']['terminal']=True
        x=b.episode_attribution(r[:242],k,240)
        self.assertTrue(x['pre_complete']);self.assertTrue(x['pre_strict'])
        self.assertEqual(x['outcome'],'terminal');self.assertIsNone(x['motion'])

if __name__=='__main__': unittest.main()
