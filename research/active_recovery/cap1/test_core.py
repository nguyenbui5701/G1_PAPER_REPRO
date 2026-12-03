import unittest
import numpy as np
from core import lane_plan, scheduler_choices, residual, masked_huber, physical_gates, runtime

class Tests(unittest.TestCase):
    def test_plan(self):
        p=lane_plan(); self.assertEqual(p,lane_plan()); l=set(p['learning'])
        self.assertEqual(len(l),512); self.assertEqual(len(set(p['online'])),128)
        self.assertEqual(len(set(p['dense'])),128); self.assertEqual(len(set(p['sparse'])),2048)
        self.assertEqual(len(set(p['online'])&l),64)
        self.assertTrue(all(p['split'][i]=='train' for i in p['online']))
        self.assertTrue(all(p['split'][i]=='train' for i in p['groups']))
        for s,n in [('train',1024),('validation',512),('test',512)]:
            self.assertEqual(sum(p['split'][i]==s for i in p['sparse']),n)
    def test_scheduler(self):
        a=np.array([False,True,True,True]); b=np.array([True,True,False,True]); tier=np.array([0,1,2,2]); orig=np.array([343,343,250,343]); early=np.array([12,96,55,97]); mag=np.array([.52,.52,.52,.52]); lm=np.array([.1,.25,.35,.35]); rep=np.ones(4,dtype=bool)
        t,m,r,ok=scheduler_choices(np,a,b,tier,orig,early,mag,lm,rep)
        np.testing.assert_array_equal(t,[343,96,250,97]); np.testing.assert_array_equal(m,[.52,.25,.35,.35]); np.testing.assert_array_equal(r,[True,False,False,False]); np.testing.assert_array_equal(ok,[True,True,True,False])
    def test_nonlinear_interaction(self):
        p=[np.zeros((93,64)),np.zeros(64),np.zeros((64,67)),np.zeros(67)]
        p[0][0,0]=p[0][64,0]=p[2][0,0]=1
        h=np.zeros((2,64)); h[1,0]=2; a=np.zeros((2,29)); a[:,0]=.001
        d=residual(np,h,a,p,lambda v:v)-residual(np,h,np.zeros_like(a),p,lambda v:v)
        self.assertGreater(d[0,0],10*d[1,0]); self.assertEqual(sum(v.size for v in p),10371)
    def test_mask(self):
        p=[np.zeros((93,64)),np.zeros(64),np.zeros((64,67)),np.zeros(67)]
        h=np.zeros((2,64)); a=np.zeros((2,29)); y=np.ones((2,67)); h[1]=a[1,0]=y[1,0]=np.nan
        loss,n,ok=masked_huber(np,h,a,y,np.array([True,False]),p,lambda v:v)
        self.assertTrue(ok); self.assertEqual(n,1); self.assertEqual(loss,.5)
        self.assertFalse(masked_huber(np,h,a,y,np.array([True,True]),p,lambda v:v)[2])
        self.assertEqual(masked_huber(np,h,a,y,np.array([False,False]),p,lambda v:v)[0],0)
    def test_gates(self):
        d=dict(eligible=1835595,unsafe=1100000,ctrl_only=1000000,starts=25849,confirmed=13566,first_ctrl=22000,safe=4,transfer=2)
        self.assertTrue(all(physical_gates(d,1).values())); d['safe']=3
        self.assertFalse(physical_gates(d,1)['rac_safe_half_1'])
        d['transfer']=5
        with self.assertRaises(ValueError): physical_gates(d,1)
    def test_hold(self):
        with self.assertRaisesRegex(RuntimeError,'CAP1_EXECUTION_HOLD'): runtime()

    def test_target_binding(self):
        from core import target_delta
        a=np.zeros((2,103)); b=np.arange(103.)[None,:]+a
        d,ok=target_delta(np,a,b,np.ones(67),lambda v:v)
        self.assertTrue(ok); np.testing.assert_array_equal(d[0],np.r_[0:9,12:70])
        self.assertFalse(target_delta(np,a,b,np.zeros(67),lambda v:v)[1])
        with self.assertRaises(ValueError): target_delta(np,a,b,np.ones(66),lambda v:v)

if __name__=='__main__': unittest.main()
