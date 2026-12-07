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
            self.assertTrue(x['strict']); self.assertEqual(x['r3_tail_label'],'safe')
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

if __name__=='__main__': unittest.main()
