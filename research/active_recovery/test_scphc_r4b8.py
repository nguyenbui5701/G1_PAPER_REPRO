"""Held CPU fixtures; not native or numerical qualification."""
import copy
import unittest
try:
    from .scphc_r4b8 import assess, window, REASONS
except ImportError:
    from scphc_r4b8 import assess, window, REASONS


def w(mask=0,phase='post',n=10,closed=None):
    h=[0]*256;h[mask]=n
    complete=n==10 and closed is None;strict=complete and mask==0
    label=('safe' if strict else 'live_unsafe' if mask&15 else 'live_other') if complete and phase=='post' else None
    return dict(phase=phase,usable_hist=h,invalid=int(closed=='invalid'),terminal=int(closed=='terminal'),censored=int(closed=='censored'),complete=complete,strict=strict,union=mask if complete else None,reasons={k:n if mask&(1<<j) else 0 for j,k in enumerate(REASONS)},r3_tail_label=label)


def fixture(pre=0,tail=0,off=0,matched=True):
    a=w(pre,'pre'); b=w(tail); o=w(pre,'pre'); q=w(off)
    c=dict(complete=matched,prefix_observables_match=matched,mastery=None,numerical_approved=False)
    raw=dict(strict_tail=b['strict'],outcome=b['r3_tail_label'],events=[300,338],matched=matched,complete=matched)
    if matched:
        c.update(off_tail=q,push_tail=copy.deepcopy(b),off_mean=[.3,.4],push_mean=[.2,.3],delta=[-.1,-.1])
        for k,v in [('off_tail',q),('push_tail',b)]:
            raw[k]=dict(n=10,request_union=v['reasons']['control'],joint_excess=v['reasons']['joint'],force_excess=v['reasons']['force'],collision=v['reasons']['collision'])
    return [a,b,o,c,raw,b['r3_tail_label'],2]


class TestR4B8(unittest.TestCase):
    def test_clean_still_held(self):
        r=assess(*fixture());self.assertTrue(r['P_legacy'] and r['C_legacy']);self.assertEqual(r['R'],'HELD');self.assertIsNone(r['mastery'])
    def test_unsafe_improved(self):
        r=assess(*fixture(pre=1,tail=1,off=1));self.assertEqual(r['relative_trend'],['IMPROVED','IMPROVED']);self.assertFalse(r['P_legacy']);self.assertEqual(r['R'],'BLOCKED')
    def test_safe_wrong_command(self):
        r=assess(*fixture(tail=64));self.assertTrue(r['P_legacy']);self.assertFalse(r['C_legacy'])
    def test_good_tracking_bad_request(self):
        r=assess(*fixture(tail=1));self.assertFalse(r['P_legacy']);self.assertTrue(r['C_legacy'])
    def test_bad_reference(self):
        r=assess(*fixture(off=64));self.assertEqual(r['R'],'BLOCKED');self.assertIn('OFF_TAIL_UNQUALIFIED',r['blockers'])
    def test_unmatched(self):
        r=assess(*fixture(matched=False));self.assertIsNone(r['relative_delta']);self.assertEqual(r['R'],'BLOCKED')
    def test_hist_mutation(self):
        q=w();q['usable_hist'][1]=1
        with self.assertRaisesRegex(ValueError,'COUNT'):window(q,'post')
    def test_strict_mutation(self):
        q=w(1);q['strict']=True
        with self.assertRaisesRegex(ValueError,'R3_BIND'):window(q,'post')
    def test_delta_mutation(self):
        f=fixture();f[3]['delta']=[0,0]
        with self.assertRaisesRegex(ValueError,'DELTA_ARITHMETIC'):assess(*f)
    def test_raw_flag_mutation(self):
        f=fixture();f[4]['push_tail']['request_union']=1
        with self.assertRaisesRegex(ValueError,'RAW_PHYSICAL_BIND'):assess(*f)
    def test_lifecycle_mutation(self):
        f=fixture();f[-1]=1
        with self.assertRaisesRegex(ValueError,'LIFECYCLE'):assess(*f)
    def test_terminal_no_mastery(self):
        f=fixture(matched=False);f[1]=w(n=3,closed='terminal');f[4].update(strict_tail=False,outcome='terminal');f[5]='terminal'
        r=assess(*f);self.assertIsNone(r['P_legacy']);self.assertIsNone(r['C_legacy']);self.assertIn('TERMINAL',r['blockers']);self.assertIsNone(r['mastery'])
    def test_authority_mutation(self):
        f=fixture();f[3]['numerical_approved']=True
        with self.assertRaisesRegex(ValueError,'AUTHORITY'):assess(*f)

    def test_joint_histogram_mutation_preserves_marginals(self):
        f=fixture()
        a,b=w(1),w(1)
        for q, bins in ((a,{0:5,3:5}),(b,{1:5,2:5})):
            q['usable_hist']=[bins.get(i,0) for i in range(256)]
            q['union']=3
            q['reasons']={k:5 if i<2 else 0 for i,k in enumerate(REASONS)}
        f[1]=a;f[3]['push_tail']=b
        f[4]['strict_tail']=False;f[4]['outcome']='live_unsafe';f[5]='live_unsafe'
        f[4]['push_tail'].update(request_union=5,joint_excess=5)
        self.assertEqual(window(a,'post'),window(b,'post'))
        with self.assertRaisesRegex(ValueError,'TAIL_BIND'):assess(*f)
    def test_unapproved_phase_mutation(self):
        f=fixture();f[3]['phase_verified']=True
        with self.assertRaisesRegex(ValueError,'AUTHORITY'):assess(*f)


if __name__=='__main__':unittest.main()
