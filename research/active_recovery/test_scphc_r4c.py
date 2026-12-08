"""Synthetic CPU fixtures, not native qualification."""
import copy
import unittest
try:
    from . import scphc_r3_held as r3
    from .scphc_r4c import describe, describe_dual, describe_original_epoch
except ImportError:
    import scphc_r3_held as r3
    from scphc_r4c import describe, describe_dual, describe_original_epoch

def cohort(**kw):
    x=dict.fromkeys(r3.FIELDS,0)
    x.update(kw)
    x['exposed']=sum(x[k] for k in r3.FIELDS[4:])
    x['assigned']=x['exposed']+x['nonexposed']+x['pending_unexposed']
    return x

class TestR4C(unittest.TestCase):
    def test_concurrent(self):
        q=describe(2,[cohort(live_unsafe=1,invalid=1,terminal=2,nonexposed=20)]*2,calibration='UNKNOWN')
        self.assertEqual(q['legacy_primary'],'HOLD_INVALID')
        self.assertTrue(set(('INVALID','LOW_RESOLVED','LOW_COHORT_N','LOW_EXPOSURE',
            'HIGH_UNRESOLVED','CALIBRATION_UNKNOWN','LOW_SURVIVAL','LOW_STRICT_RECOVERY')).issubset(q['concurrent_reasons']))
    def test_zero(self):
        q=describe(0,[cohort()]*2,calibration='UNKNOWN')
        self.assertIsNone(q['survival'])
        self.assertIsNone(q['exposure'])
        self.assertIn('NO_RESOLVED',q['concurrent_reasons'])
    def test_equivalence(self):
        for active in range(5):
            for cal in ('QUALIFIED','PROXY_LIMITED','UNKNOWN'):
                for xs in ([cohort(safe=12)]*2,[cohort(terminal=12)]*2,
                           [cohort(live_unsafe=12)]*2,[cohort(safe=7,live_unsafe=5)]*2,
                           [cohort(safe=24),cohort(safe=1)],
                           [cohort(safe=12,pending_exposed=10)]*2):
                    before=copy.deepcopy(xs)
                    q=describe(active,xs,calibration=cal)
                    self.assertEqual((q['hypothetical_next'],q['legacy_primary']),r3.propose_level(active,xs,calibration=cal))
                    self.assertEqual(xs,before)
                    self.assertIsNone(q['actual_next'])
                    self.assertFalse(q['production_authorized'])
    def test_no_forced_demotion(self):
        q=describe(2,[cohort(live_unsafe=12)]*2,calibration='QUALIFIED')
        self.assertEqual(q['legacy_primary'],'HOLD_RECOVERY')
        self.assertFalse(q['demotion_conjunction'])
    def test_diagnostics_separate(self):
        q=describe(2,[cohort(safe=12)]*2,calibration='QUALIFIED',diagnostic_reasons=['OFF_PRE_UNQUALIFIED']*2)
        self.assertEqual(q['legacy_primary'],'PROMOTE')
        self.assertEqual(q['concurrent_reasons'],[])
        self.assertEqual(q['diagnostic_reasons'],['OFF_PRE_UNQUALIFIED'])
        self.assertIsNone(q['mastery'])
        self.assertFalse(q['promotion_authorized'])
    def test_invalid_balance(self):
        x=cohort(safe=12);x['assigned']+=1
        with self.assertRaises(ValueError):
            describe(1,[x,cohort(safe=12)],calibration='QUALIFIED')
    def test_thresholds(self):
        q=describe(1,[cohort(safe=14,live_unsafe=6,nonexposed=5)]*2,calibration='QUALIFIED')
        self.assertEqual(q['legacy_primary'],'PROMOTE')
        self.assertEqual(q['concurrent_reasons'],[])
        self.assertEqual(q['exposure'],.8)
        self.assertEqual(q['unresolved'],.2)

    def test_dual_liveness_preserves_chronological(self):
        q=describe_dual(1,[cohort(safe=24),cohort()],
                        [cohort(safe=12)]*2,calibration='QUALIFIED')
        self.assertEqual(q['legacy_primary'],'HOLD_LOW_N')
        self.assertEqual(q['eligible_primary'],'PROMOTE')
        self.assertIsNone(q['actual_next'])
    def test_dual_subset_rejects_fabricated_safe(self):
        with self.assertRaisesRegex(ValueError,'ELIGIBLE_SUBSET'):
            describe_dual(1,[cohort(live_unsafe=24),cohort()],
                          [cohort(safe=12)]*2,calibration='QUALIFIED')



class TestOriginalEpoch(unittest.TestCase):
    def fixture(self):
        import numpy as np
        try:
            from . import scphc_r4a as a
            from .test_scphc_r4a import fixture
        except ImportError:
            import scphc_r4a as a
            from test_scphc_r4a import fixture
        chunks=fixture(); tails={}
        for chunk in chunks:
            for event in chunk['records']:
                if event['kind']=='assign':
                    event.update(variant=None,command=(0.,0.,0.))
                elif event['kind']=='close':
                    tick,lane=event['tick'],event['lane']
                    tails[tick,lane]=[dict(tick=tick-100+age,lane=lane,assigned=0,command=(0.,0.,0.),
                         row=dict(age=age,terminal=False,censored=False,valid=True,sync=True,safe=True,
                                  left_load=1.,right_load=1.,tilt=0.,track_l=1.,track_a=.75)) for age in range(1,101)]
        return np,chunks,dict.fromkeys(a.CELLS,1),tails
    def test_integrated_held(self):
        np,c,active,t=self.fixture()
        q=describe_original_epoch(np,c,active,t)
        self.assertEqual(q['tail_witness_count'],24)
        self.assertEqual(q['reports'][2,0]['legacy_primary'],'HOLD_LOW_N')
        self.assertEqual(q['reports'][2,0]['eligible_primary'],'HOLD_CALIBRATION')
        self.assertFalse(q['production_authorized'])
    def test_tail_forgery_rejected(self):
        np,c,active,t=self.fixture()
        t[355,0][-1]['row']['safe']=False
        with self.assertRaisesRegex(ValueError,'TAIL_OUTCOME'):
            describe_original_epoch(np,c,active,t)
    def test_tail_clock_and_inventory_rejected(self):
        np,c,active,t=self.fixture()
        t[355,0][0]['lane']=1
        with self.assertRaisesRegex(ValueError,'TAIL_IDENTITY'):
            describe_original_epoch(np,c,active,t)
        np,c,active,t=self.fixture();t.pop((355,0))
        with self.assertRaisesRegex(ValueError,'TAIL_INVENTORY'):
            describe_original_epoch(np,c,active,t)
    def test_bridge_rejected(self):
        np,c,active,t=self.fixture()
        c[0]['records'][0]['variant']='LEFT_EASY'
        with self.assertRaisesRegex(ValueError,'ORIGINAL_IDENTITY'):
            describe_original_epoch(np,c,active,t)


    def test_command_bool_alias_rejected(self):
        np,c,active,t=self.fixture()
        c[0]['records'][0]['command']=(False,0.,0.)
        with self.assertRaisesRegex(ValueError,'ORIGINAL_IDENTITY'):
            describe_original_epoch(np,c,active,t)
        np,c,active,t=self.fixture();t[355,0][0]['command']=(False,0.,0.)
        with self.assertRaisesRegex(ValueError,'TAIL_IDENTITY'):
            describe_original_epoch(np,c,active,t)


if __name__=='__main__':
    unittest.main()
