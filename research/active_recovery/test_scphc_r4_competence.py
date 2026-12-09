import unittest
from . import scphc_r4_competence as c

def fixture():
    h=[]; l=[]
    for i in range(1,5):
        a=dict(index=i,source='TRAIN',committed=True,guarded=True,previous_sha256=h[-1]['sha256'] if h else None)
        a['sha256']=c.sha(a);h.append(a)
        b=dict(index=i,source='TRAIN_DIAGNOSTIC',mastery=None,production_authorized=False,host_sha256=a['sha256'],previous_sha256=l[-1]['sha256'] if l else None,ticks=c.np.zeros((4,6,3,14),int).tolist())
        b['sha256']=c.sha(b);l.append(b)
    z=c.np.zeros((4,6,2,6),int);z[0,1,0]=[2,2,1,1,1,0];z[0,1,1]=[1,1,0,0,0,1]
    e=dict(counts=z.tolist(),relative_R='BLOCKED',mastery=None,pre_not_observed=c.np.zeros((4,6),int).tolist(),tail_not_observed=[0]*4)
    r=dict(r4_records=h,r4_learning_records=l)
    v=dict(learning=dict(receipt_count=4,last_sha256=l[-1]['sha256'],epochs=[e]))
    return r,v

class Test(unittest.TestCase):
    def test_groups(self):
        r,v=fixture();d=c.describe(r,verify_prefix=lambda _:v);self.assertEqual(len(d['rows']),24);self.assertEqual(d['rows'][18]['command'],[.15,-.275,0.]);self.assertTrue(all(x['decision']=='HOLD' for x in d['rows']))
    def test_complete_failure(self):
        r,v=fixture();d=c.describe(r,verify_prefix=lambda _:v);self.assertIn('PRE_STRICT_FAILURE_PRESENT',d['rows'][1]['blockers']);self.assertIn('TAIL_STRICT_FAILURE_PRESENT',d['rows'][1]['blockers'])
    def test_unobserved(self):
        r,v=fixture();d=c.describe(r,verify_prefix=lambda _:v);self.assertIn('PRE_UNOBSERVED_OR_INCOMPLETE',d['rows'][0]['blockers'])
    def test_tamper(self):
        r,v=fixture();r['r4_learning_records'][0]['ticks'][0][0][0][0]=1
        with self.assertRaisesRegex(ValueError,'SHA'):c.describe(r,verify_prefix=lambda _:v)
    def test_authority(self):
        r,v=fixture();v['learning']['epochs'][0]['relative_R']='PASS'
        with self.assertRaisesRegex(ValueError,'AUTHORITY'):c.describe(r,verify_prefix=lambda _:v)
    def test_missing_reader(self):
        r,v=fixture()
        with self.assertRaises(TypeError):c.describe(r)
    def test_bad_counts(self):
        r,v=fixture();v['learning']['epochs'][0]['counts'][0][0][0][2]=1
        with self.assertRaisesRegex(ValueError,'SUBSET'):c.describe(r,verify_prefix=lambda _:v)
