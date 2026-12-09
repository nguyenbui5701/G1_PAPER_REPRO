import unittest
import numpy as np
try:
    from . import scphc_r4_curriculum_correction as c
except ImportError:
    import scphc_r4_curriculum_correction as c


def fixture(n=40, assigned=40):
    h=[];l=[];counts=np.zeros((2,24,6,2,2,2,9),np.int64);physical=np.zeros((2,24,4),np.int64)
    for cell in (5,7):counts[0,cell,1,0,0,1,0]=assigned;physical[0,cell,1:3]=[40,10]
    windows=[]
    for group,vy in ((1,.3),(3,0.)):
        for lane in range(n):
            for k in range(10):windows.append([lane,0,k,191+k,1,group,2,256|64,1,191+k,0,vy])
    for j in range(1,5):
        a=dict(index=j,source='TRAIN',committed=True,guarded=True,previous_sha256=h[-1]['sha256'] if h else None,active=[1]*24,physical_counts=(physical if j==1 else np.zeros_like(physical)).tolist(),payload={'identity_counts':(counts if j==1 else np.zeros_like(counts)).tolist()})
        a['sha256']=c.sha(a);h.append(a)
        b=dict(index=j,source='TRAIN_DIAGNOSTIC',mastery=None,production_authorized=False,host_sha256=a['sha256'],previous_sha256=l[-1]['sha256'] if l else None,windows=windows if j==2 else [])
        b['sha256']=c.sha(b);l.append(b)
    report=dict(r4_records=h,r4_learning_records=l)
    link=dict(receipt_count=4,audited_chunks=4,learning=dict(receipt_count=4,last_sha256=l[-1]['sha256']))
    return report,link


class Test(unittest.TestCase):
    def plan(self,n=40,assigned=40):
        r,v=fixture(n,assigned);return c.proposal(r,verify_prefix=lambda _:v)
    def test_deficit(self):
        p=self.plan();self.assertEqual(p['details'][1]['velocity_error'],1.);self.assertEqual(p['details'][1]['proposed_rate'],1.);self.assertFalse(p['production_authorized'])
    def test_low_n(self):
        p=self.plan(10,10);self.assertEqual(p['original_cdf'],p['proposed_cdf']);self.assertIn('LOW_COMPLETE_N',p['details'][1]['blockers'])
    def test_coverage(self):
        p=self.plan(40,60);self.assertEqual(p['original_cdf'],p['proposed_cdf']);self.assertIn('LOW_COVERAGE',p['details'][1]['blockers'])
    def test_untouched(self):
        p=self.plan();self.assertEqual([p['original_cdf'][i] for i in (0,1,4,5)],[p['proposed_cdf'][i] for i in (0,1,4,5)]);self.assertEqual(p['active_levels'],[1]*24)
    def test_tamper(self):
        r,v=fixture();r['r4_learning_records'][1]['windows'][0][-1]=100.
        with self.assertRaisesRegex(ValueError,'CHAIN'):c.proposal(r,verify_prefix=lambda _:v)
    def test_missing_edge(self):
        r,v=fixture();v['audited_chunks']=3
        with self.assertRaisesRegex(ValueError,'AUDITED_EDGE'):c.proposal(r,verify_prefix=lambda _:v)
    def test_bridge(self):
        s=dict(variant=np.array([0,12,14],np.int32),counts=np.zeros((16,2),np.int32),bad=np.array(False));p=c.right_bridge_candidate(np,s)
        self.assertEqual(p['variant'].tolist(),[0,12,15]);self.assertIs(p['counts'],s['counts']);self.assertEqual(c.bridge_command(14),(.15,-.275,0.));self.assertEqual(c.bridge_command(15),(0.,-.175,0.))
    def test_bridge_bad(self):
        s=dict(variant=np.array([15],np.int32),counts=np.zeros((16,2),np.int32),bad=np.array(False));self.assertTrue(c.right_bridge_candidate(np,s)['bad'])
    def test_application(self):
        p=self.plan();rows=[dict(index=i,cdf=p['proposed_cdf'],active=p['active_levels']) for i in range(5,9)];self.assertTrue(c.verify_applied(p,rows));rows[0]['cdf']=p['original_cdf']
        with self.assertRaisesRegex(ValueError,'APPLICATION_CDF'):c.verify_applied(p,rows)
if __name__=='__main__':unittest.main()
