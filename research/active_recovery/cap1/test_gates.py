import unittest
from copy import deepcopy
from . import gates as g


def fixture():
    rows=[];numeric=[];files=[];n=nh=0
    for j,k in enumerate(g.SCHEDULE,1):
        n+=k;nh+=40*k
        rows.append(dict(index=j,passed=True,rollouts=k,counters=dict(steps=g.START[0]+262144*n,adam=g.START[1]+40*n,normalizer=g.START[2]+262144*n)))
        numeric.append(dict(index=j,status='COMMITTED',committed_rollouts=k,sidecar_rollouts=n,collected_rows=k*262144,committed_rows=k*262144,protected_rows=k*245760,attempted_updates=k*40,committed_updates=k*40,head_updates=k*40,active_updates=k*20,sidecar_head=nh,sha256=f'{j:064x}'))
        files.append(dict(index=j,receipt_sha256=numeric[-1]['sha256']))
    exp=dict(dense_rows=n*4096,files=files,complete=True)
    i=dict(iarl3_eligible=1800000,iarl3_unsafe_eligible=900000,iarl3_cycle_starts=26000,iarl3_confirmed=14000,iarl3_cycle_safe=4,iarl3_positive_transfer=2)
    l=dict(lc_safety_eligible_2=800000,lc_native_first_1_count=19000)
    lc=dict(checks={f'fixture_{k}':True for k in range(90)},iarl3_halves=[dict(i),dict(i)],lc_halves=[dict(l),dict(l)])
    return rows,numeric,exp,lc


class Tests(unittest.TestCase):
    def test_full(self):
        r,n,e,l=fixture();s=g.reconcile(r,n,e)
        self.assertEqual(s['rollouts'],38);self.assertEqual(s['head_updates'],1520)
        q=g._merge(l,n)
        self.assertEqual(len(q['checks']),110);self.assertEqual(sum(q['checks'].values()),108)
        self.assertEqual(q['active_updates'],[380,380]);self.assertEqual(q['decision'],'EXPOSURE_INCONCLUSIVE')
        self.assertEqual(len(q['not_verified']),2);self.assertEqual(len(l['checks']),90)
    def test_thresholds(self):
        r,n,e,l=fixture();n[0]['active_updates']-=1;l['iarl3_halves'][1]['iarl3_cycle_safe']=3
        q=g._merge(l,n);self.assertFalse(q['checks']['cap_aux_active_half_1']);self.assertTrue(q['checks']['cap_aux_active_half_2']);self.assertFalse(q['checks']['rac_safe_half_2'])
    def test_half(self):
        r,n,e,l=fixture();e.update(dense_rows=19*4096,files=e['files'][:4],complete=False)
        self.assertEqual(g.reconcile(r[:4],n[:4],e)['rollouts'],19)
        with self.assertRaises(ValueError):g.reconcile(r[:4],n[:3],e)
    def test_numeric_mutations(self):
        r,n,e,l=fixture()
        for key,value in [('status','STOP'),('committed_rollouts',4),('protected_rows',0),('sidecar_head',0),('attempted_updates',201)]:
            with self.subTest(key=key):
                q=deepcopy(n);q[0][key]=value
                with self.assertRaises(ValueError):g.reconcile(r,q,e)
    def test_join_mutations(self):
        r,n,e,l=fixture()
        r[0]['counters']['adam']+=1
        with self.assertRaises(ValueError):g.reconcile(r,n,e)
        r,n,e,l=fixture();e['files'][0]['receipt_sha256']='0'*64
        with self.assertRaises(ValueError):g.reconcile(r,n,e)
        r,n,e,l=fixture();e['dense_rows']-=1
        with self.assertRaises(ValueError):g.reconcile(r,n,e)
    def test_inventory(self):
        r,n,e,l=fixture();l['checks'].pop('fixture_0')
        with self.assertRaises(ValueError):g._merge(l,n)
        r,n,e,l=fixture();l['checks']['fixture_0']=1
        with self.assertRaises(ValueError):g._merge(l,n)

if __name__=='__main__':unittest.main()
