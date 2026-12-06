"""Focused pure kernels only; no native or PPO."""
import unittest
import numpy as np
try:
    from . import hard30_extended as h
except ImportError:
    import hard30_extended as h


class ExtendedTest(unittest.TestCase):
    def counts(self):
        return {(p,m):0 for p,ms in h.MOTIONS.items() for m in ms}

    def test_profile_partition(self):
        group = np.repeat([0,1,2],[200,480,320])
        draws = np.concatenate([np.zeros(680),(np.arange(320)+.5)/320])
        p = h.profile(np,True,group,0,draws)
        self.assertEqual(np.bincount(p).tolist(),[200,480,160,80,40,40])
        np.testing.assert_array_equal(h.base_group(np,p),group)
        np.testing.assert_array_equal(h.profile(np,False,group,p,0.),p)

    def test_commands(self):
        cdf = h.epoch_cdf(self.counts(),self.counts())
        d = (np.arange(1200)+.5)/1200
        for p in range(6):
            ids = h.motion(np,p,np.full(1200,5),d,cdf)
            self.assertEqual(set(ids),set(h.MOTIONS[p]) if p >= 2 else {5})
        self.assertEqual(h.command(np,6).dtype,np.float32)
        self.assertLess(h.command(np,6)[0],0)
        self.assertLess(h.command(np,7)[1],0)

    def test_failure_sampling(self):
        n = self.counts(); f = self.counts(); n[3,6]=n[3,7]=100; f[3,6]=100
        cdf = h.epoch_cdf(n,f)
        self.assertGreater(cdf[3][6],cdf[3][7]-cdf[3][6])
        f[3,6]=101
        with self.assertRaises(RuntimeError): h.epoch_cdf(n,f)
        del n[3,7]
        with self.assertRaises(RuntimeError): h.epoch_cdf(n,f)

    def test_direction_and_count(self):
        np.testing.assert_array_equal(h.push_limit(np,np.arange(6),2),[2,2,2,2,3,2])
        np.testing.assert_array_equal(h.next_direction(np,np.array([4,4,4,2]),True,np.array([0,1,2,0]),2,5),[5,5,2,2])
        self.assertFalse(h.ready(np,4,300,300,3,True,True,True,0.,True))
        self.assertFalse(h.ready(np,0,300,300,0,True,True,True,0.,True))

    def test_adaptive(self):
        r=lambda age,risk,valid=True,live=True: h.ready(np,5,age,300,1,False,live,True,risk,valid)
        self.assertFalse(r(299,.9)); self.assertTrue(r(300,.6))
        self.assertFalse(r(307,.5)); self.assertTrue(r(308,.5))
        self.assertFalse(r(309,.9)); self.assertFalse(r(308,np.nan))
        self.assertFalse(r(308,.9,False)); self.assertFalse(r(300,.9,True,False))
        self.assertFalse(r(300,1.1))
        self.assertLess(float(h.magnitude(np,0,.60,.35)),.60)

    def test_scenario_prefix(self):
        s=(4,3,240,(2,3,4),(15,30),(.5,.4,.4))
        self.assertEqual(h.replay_descriptor(7331,*s)["seed"],7331)
        with self.assertRaises(RuntimeError): h.replay_descriptor(-1,*s)
        for ticks in ((),(240,),(248,271),(248,271,309)):
            self.assertTrue(h.check_events(*s,ticks))
        for ticks in ((239,),(248,272),(248,271,310),(240,255,285,300)):
            with self.assertRaises(RuntimeError): h.check_events(*s,ticks)
        with self.assertRaises(RuntimeError): h.check_scenario(3,3,240,(2,2),(15,),(.5,.4))
        with self.assertRaises(RuntimeError): h.check_scenario(2,3,240,(2,3),(15,),(.5,.4))

    def test_jit(self):
        import jax
        import jax.numpy as jp
        self.assertEqual(jax.default_backend(),'cpu')
        cdf=jp.asarray(h.epoch_cdf(self.counts(),self.counts()),jp.float32)
        p=jax.jit(lambda x:h.profile(jp,True,2,0,x))(jp.asarray([.1,.6,.8,.9]))
        np.testing.assert_array_equal(p,[2,3,4,5])
        ids=jax.jit(h.motion,static_argnums=(0,))(jp,p,jp.zeros(4,jp.int32),jp.asarray([.1,.6,.8,.9]),cdf)
        self.assertIn(int(ids[1]),h.MOTIONS[3])
        self.assertTrue(bool(jax.jit(h.ready,static_argnums=(0,))(jp,5,308,300,1,False,True,True,.5,True)))


if __name__ == '__main__':
    unittest.main()
