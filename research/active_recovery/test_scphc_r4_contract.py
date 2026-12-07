import unittest
if __package__:
    from .scphc_r4_contract import REASONS, describe
else:
    from scphc_r4_contract import REASONS, describe


def window(mask, phase, n=10, close=None):
    hist=[0]*256; hist[mask]=n
    complete=n==10 and close is None
    strict=complete and mask==0
    return dict(phase=phase,complete=complete,strict=strict,union=mask if complete else None,
        r3_tail_label=('safe' if strict else 'live_unsafe' if mask&15 else 'live_other') if phase=='post' and complete else None,
        usable_hist=hist,**{k:int(k==close) for k in ('invalid','terminal','censored')},
        reasons={k:n if mask&(1<<i) else 0 for i,k in enumerate(REASONS)})


def fixture(a=0,b=0):
    pre=window(a,'pre'); post=window(b,'post')
    summary=lambda n:{k:dict(mean=n,max=n) for k in ('linear','angular')}
    return dict(key=[0,18425001,2,0,0,2],push_count=2,outcome=post['r3_tail_label'],baseline=pre,tail=post,
        motion=dict(motion=0,pre_strict=pre['strict'],post_strict=post['strict'],phase_verified=False,mastery=None,numerical_contract='HELD',
            baseline_status='R3_STRICT_BASELINE' if pre['strict'] else 'BASELINE_UNQUALIFIED',pre=summary(.4),post=summary(.2)),
        mastery=None,native_provenance_verified=False,numerical_approved=False,calibration_authorized=False)


class TestHeldContract(unittest.TestCase):
    def test_strict_pair_no_authority(self):
        x=describe(fixture()); self.assertTrue(x['strict_pair']); self.assertIsNone(x['mastery']); self.assertFalse(x['promotion_authorized'])
    def test_unsafe_to_unsafe(self):
        x=describe(fixture(129,129)); self.assertFalse(x['strict_pair']); self.assertEqual(x['relative_mean_progress']['angular'],'IMPROVED'); self.assertIn('TAIL_CONTROL',x['blockers']); self.assertIn('TAIL_ANGULAR',x['blockers'])
    def test_survived_not_tracking(self):
        x=describe(fixture(0,192)); self.assertTrue(x['complete_tail']); self.assertFalse(x['tail_tracking_clear']); self.assertIsNone(x['mastery'])
    def test_request_not_joint(self):
        x=describe(fixture(0,1)); self.assertTrue(x['tail_physical_flags_clear']); self.assertFalse(x['tail_request_clear'])
    def test_bad_pre_good_tail(self):
        x=describe(fixture(1,0)); self.assertTrue(x['strict_tail']); self.assertFalse(x['strict_pair']); self.assertIn('BASELINE_UNQUALIFIED',x['blockers'])
    def test_partial_terminal(self):
        r=fixture(); r.update(push_count=1,outcome='terminal',tail=window(0,'post',0),motion=None)
        x=describe(r); self.assertIn('INCOMPLETE_CHAIN',x['blockers']); self.assertIsNone(x['tail_tracking_clear'])
    def test_censored(self):
        r=fixture(); r.update(outcome='censored',tail=window(0,'post',5,'censored'),motion=None)
        self.assertIn('CENSORED',describe(r)['blockers'])
    def test_mutations(self):
        for key,value in [('push_count',1),('outcome','live_unsafe'),('numerical_approved',True),('mastery',True),('key',[0,18425003,2,0,0,2])]:
            r=fixture();r[key]=value
            with self.assertRaises(ValueError): describe(r)
        for k,v in [('strict',False),('union',128),('complete',False)]:
            r=fixture();r['tail'][k]=v
            with self.assertRaises(ValueError): describe(r)
        r=fixture();r['motion']['phase_verified']=True
        with self.assertRaises(ValueError): describe(r)
        r=fixture();r['motion']['post']['linear']['mean']=float('nan')
        with self.assertRaises(ValueError): describe(r)


if __name__=='__main__': unittest.main()
