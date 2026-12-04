import unittest
import numpy as np
from . import probe as p

class Tests(unittest.TestCase):
    def test_target(self):
        r=np.zeros((2,235),np.float32);r[:,132:]=2;r[:,141:144]=0
        r[:,202:]=99
        np.testing.assert_array_equal(p.target(r,np.full(67,2,np.float32)),np.ones((2,67)))
        with self.assertRaises(ValueError):p.target(r,np.zeros(67,np.float32))
        r[0,103]=2
        with self.assertRaises(ValueError):p.target(r,np.ones(67,np.float32))
    def test_predict(self):
        params=tuple(np.zeros(s,np.float32) for s in p.SHAPES)
        params[0][64,0]=1;params[2][0,0]=2
        z=np.zeros((2,64),np.float32);a=np.zeros((2,29),np.float32);a[1,0]=1
        self.assertAlmostEqual(p.predict_host(z,a,params)[1,0],2*np.tanh(1))
        self.assertEqual(p.predict_host(z,np.zeros_like(a),params)[1,0],0)
    def test_gate(self):
        x=dict(persistence=1.,state_only=.5,action_conditioned=.45,online=.46)
        self.assertEqual(p.compare(x),dict(action_conditioned=True,online=False))
        x['state_only']=0;self.assertFalse(any(p.compare(x).values()))
        x['online']=float('nan')
        with self.assertRaises(ValueError):p.compare(x)
    def test_score(self):
        n=864;r=np.zeros((n,235),np.float32);r[:,132:]=1;r[:,141:144]=0
        m=np.zeros((n,12),np.int32);m[:,0]=np.arange(n);m[:,1]=1;m[:,9]=1
        split=np.repeat(['train','validation','test'],288);role=np.zeros(n,bool)
        for i in range(3):m[i*288+256:(i+1)*288,7:9]=1
        z=np.zeros((n,64),np.float32);scale=np.ones(67,np.float32)
        zero=tuple(np.zeros(s,np.float32) for s in p.SHAPES);perfect=tuple(v.copy() for v in zero);perfect[-1][:]=1
        q=p.score(r,m,split,role,z,scale,zero,perfect,perfect)
        self.assertTrue(all(q['gates'].values()));self.assertFalse(q['provenance_verified'])
        q=p.score(r,m,split,role,z,scale,zero,perfect,zero);self.assertFalse(q['gates']['D04'])
        q=p.score(r[:-1],m[:-1],split[:-1],role[:-1],z[:-1],scale,zero,perfect,perfect)
        self.assertFalse(any(q['gates'].values()))
        m[1,0]=m[0,0]
        with self.assertRaises(ValueError):p.score(r,m,split,role,z,scale,zero,perfect,perfect)
    def test_huber(self):
        x=np.array([[0,.5,1,2]],np.float32)
        np.testing.assert_array_equal(p.huber_rows(x,np.zeros_like(x)),[[0,.125,.5,1.5]])
    def test_held(self):
        with self.assertRaisesRegex(RuntimeError,'HOLD'):p.runtime()

if __name__=='__main__':unittest.main()
