import unittest
import numpy as np
from offline_feasibility import interval, transport, inverse_transport


class Tests(unittest.TestCase):
    def setUp(self):
        self.lo = np.full(29, -1.)
        self.hi = np.ones(29)
        self.lo[[5,11]] = -.5236
        self.hi[[5,11]] = .5236
        self.hi[14] = .894
        self.band = .02  # reference fixture only
        self.t = np.random.default_rng(42).uniform(-1, 1, (4096,29))

    def test_inverse_and_support(self):
        y,j = transport(self.t,self.lo,self.hi,self.band)
        self.assertTrue(np.all((y>=self.lo)&(y<=self.hi)))
        np.testing.assert_allclose(inverse_transport(y,self.lo,self.hi,self.band),self.t,rtol=0,atol=2e-14)
        self.assertTrue(np.isfinite(j).all())
        self.assertTrue(np.all(j<=0))

    def test_error_bound_identity_and_endpoints(self):
        t = np.vstack((self.t,np.full(29,-1.),np.ones(29),np.zeros(29)))
        y,_ = transport(t,self.lo,self.hi,self.band)
        old = np.clip(t,self.lo,self.hi)
        self.assertLessEqual(np.max(np.abs(y-old)),self.band+1e-14)
        cols = [i for i in range(29) if i not in (5,11,14)]
        np.testing.assert_array_equal(y[:,cols],t[:,cols])
        np.testing.assert_array_equal(y[-3],self.lo)
        np.testing.assert_array_equal(y[-2],self.hi)
        np.testing.assert_array_equal(y[-1],t[-1])

    def test_jacobian(self):
        y,j = transport(self.t,self.lo,self.hi,self.band)
        eps=1e-7
        p,_ = transport(self.t+eps,self.lo,self.hi,self.band)
        m,_ = transport(self.t-eps,self.lo,self.hi,self.band)
        np.testing.assert_allclose((p-m)/(2*eps),np.exp(j),rtol=2e-7,atol=2e-9)

    def test_ratio_cancels(self):
        _,j = transport(self.t,self.lo,self.hi,self.band)
        z=np.arctanh(self.t)
        base=-.5*z*z
        other=-.5*((z-.2)/1.1)**2-np.log(1.1)
        logj=np.log1p(-self.t*self.t)+j
        np.testing.assert_allclose(((other-logj)-(base-logj)).sum(-1),(other-base).sum(-1),rtol=0,atol=3e-14)

    def test_calibration(self):
        q=np.zeros(29); b=np.stack((self.lo*.5,self.hi*.5),axis=-1)
        m=np.ones(29,bool);m[0]=False;b[0]=0
        l,h=interval(q,.5,b,m)
        np.testing.assert_array_equal(l,self.lo);np.testing.assert_array_equal(h,self.hi)
        q[5]=10
        with self.assertRaisesRegex(ValueError,'EMPTY_SUPPORT'):interval(q,.5,b,m)

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError,'INPUT'):transport(self.t+2,self.lo,self.hi,self.band)
        with self.assertRaisesRegex(ValueError,'SUPPORT'):transport(self.t,self.lo,self.hi,0)
        with self.assertRaisesRegex(ValueError,'BAND_OVERLAP'):transport(self.t,self.lo,self.hi,.6)
        with self.assertRaisesRegex(ValueError,'INPUT'):inverse_transport(np.ones((1,29)),self.lo,self.hi,self.band)
        bad=self.t.copy();bad[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'SUPPORT'):transport(bad,self.lo,self.hi,self.band)


if __name__ == '__main__': unittest.main()
