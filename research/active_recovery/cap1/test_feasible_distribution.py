import unittest
import numpy as np
from feasible_distribution import calibrate, Transport


class Base:
    def forward(self,z): return np.tanh(z)
    def inverse(self,y): return np.arctanh(y)
    def forward_log_det_jacobian(self,z):
        return 2*(np.log(np.float32(2))-z-np.logaddexp(np.float32(0),-2*z))


class Tests(unittest.TestCase):
    def setUp(self):
        self.q=np.zeros(29,np.float32); self.q[14]=.073
        self.s=np.array(.5,np.float32)
        self.b=np.tile(np.array([-2,2],np.float32),(29,1))
        self.b[[5,11]]=[-.2618,.2618]; self.b[14]=[-.52,.52]
        self.m=np.ones(29,np.int32)
        self.c=calibrate(self.q,self.s,self.b,self.m,band=.02)
        self.base=Base(); self.t=Transport(np,self.base,self.c)
        self.z=np.random.default_rng(42).normal(size=(8192,29)).astype(np.float32)*3

    def test_support_and_deviation(self):
        z=np.vstack([self.z,np.full((1,29),-100,np.float32),np.full((1,29),100,np.float32)])
        y=self.t.forward(z); q=self.q+self.s*y
        self.assertTrue(np.all(q>=self.b[:,0]) and np.all(q<=self.b[:,1]))
        old=np.clip(self.q+self.s*np.tanh(z),self.b[:,0],self.b[:,1])
        self.assertLessEqual(float(np.abs(q-old).max()),.01001)
        keep=[i for i in range(29) if i not in (5,11,14)]
        np.testing.assert_array_equal(y[:,keep],np.tanh(z)[:,keep])
        self.assertTrue(np.isfinite(self.t.forward_log_det_jacobian(z)).all())

    def test_inverse(self):
        z=self.z.clip(-2,2); y=self.t.forward(z)
        np.testing.assert_allclose(self.t.inverse(y),z,atol=3e-5,rtol=0)
        self.assertTrue(np.isnan(self.t.inverse(self.c.upper)).all())

    def test_jacobian(self):
        z=self.z[:32].clip(-1.5,1.5); t=np.tanh(z)
        mask=(np.abs(t-self.c.lower_knot)>.01)&(np.abs(t-self.c.upper_knot)>.01)
        eps=np.float32(.001)
        fd=(self.t.forward(z+eps)-self.t.forward(z-eps))/(2*eps)
        np.testing.assert_allclose(fd[mask],np.exp(self.t.forward_log_det_jacobian(z))[mask],atol=6e-5,rtol=.006)

    def test_log_ratio_and_entropy(self):
        z=self.z[:64]; j=self.t.forward_log_det_jacobian(z)
        old=-.5*z*z; new=-.5*(z-.1)**2
        np.testing.assert_allclose(((new-j)-(old-j)).sum(-1),(new-old).sum(-1),atol=3e-5,rtol=0)
        self.assertTrue(np.all(j<=self.base.forward_log_det_jacobian(z)+1e-6))

    def test_calibration_identity_and_rejection(self):
        self.assertEqual(self.c.digest,calibrate(self.q,self.s,self.b,self.m,band=.02).digest)
        self.assertNotEqual(self.c.digest,calibrate(self.q,self.s,self.b,self.m,band=.03).digest)
        self.assertFalse(self.c.lower.flags.writeable)
        with self.assertRaises(ValueError): calibrate(self.q,self.s,self.b,self.m,band=.8)
        q=self.q.copy(); q[5]=10
        with self.assertRaises(ValueError): calibrate(q,self.s,self.b,self.m,band=.02)
        with self.assertRaises(ValueError): self.t.forward(self.z.astype(np.float64))


if __name__=='__main__': unittest.main()
