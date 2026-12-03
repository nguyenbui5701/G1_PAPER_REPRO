import unittest
import numpy as np
from offline_auxiliary import residual_head as R, bound_shared_gradient as G, close_tick as C


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.h = rng.normal(size=(3, 4))
        self.a = rng.normal(size=(3, 2))
        self.y = rng.normal(size=(3, 5))
        self.w = rng.normal(size=(6, 5)) / 3
        self.b = rng.normal(size=5) / 3
        self.m = np.array([True, False, True])

    def calc(self):
        return R(self.h, self.a, self.y, self.m, self.w, self.b)

    def test_finite_difference_all(self):
        _, gh, gw, gb = self.calc()
        for tensor, grad in ((self.h, gh), (self.w, gw), (self.b, gb)):
            for i in np.ndindex(tensor.shape):
                old = tensor[i]
                tensor[i] = old + 1e-6
                plus = self.calc()[0]
                tensor[i] = old - 1e-6
                minus = self.calc()[0]
                tensor[i] = old
                self.assertAlmostEqual((plus-minus)/2e-6, grad[i], places=7)

    def test_chain_to_actor(self):
        o = np.arange(9.).reshape(3, 3) / 10
        k = np.arange(12.).reshape(3, 4) / 20
        self.h = np.tanh(o @ k)
        gh = self.calc()[1]
        gk = o.T @ (gh * (1 - self.h**2))
        self.assertGreater(np.linalg.norm(gk), 0.)
        old = k[1, 2]
        k[1, 2] = old+1e-6
        self.h = np.tanh(o @ k)
        plus = self.calc()[0]
        k[1, 2] = old-1e-6
        self.h = np.tanh(o @ k)
        minus = self.calc()[0]
        self.assertAlmostEqual((plus-minus)/2e-6, gk[1, 2], places=7)

    def test_action_conditioned(self):
        old = self.calc()[0]
        self.a[0] += 2.
        self.assertNotAlmostEqual(old, self.calc()[0])

    def test_masked_nan(self):
        old = self.calc()
        self.h[1] = self.a[1, 0] = self.y[1, 0] = np.nan
        for a, b in zip(old, self.calc()):
            np.testing.assert_array_equal(a, b)

    def test_valid_nan(self):
        self.a[0, 0] = np.nan
        with self.assertRaises(ValueError): self.calc()

    def test_empty(self):
        self.m[:] = False
        self.assertTrue(all(np.all(x == 0) for x in self.calc()))

    def test_bad_mask(self):
        self.m = self.m.astype(int)
        with self.assertRaises(ValueError): self.calc()

    def test_cap(self):
        p, a = [np.array([3., 4.]), np.array([0.])], [np.array([-30., -40.]), np.array([0.])]
        out, scale = G(p, a, True)
        self.assertAlmostEqual(scale, .01)
        self.assertAlmostEqual(np.linalg.norm(out[0]-p[0]), .5)
        self.assertGreater(np.dot(out[0], p[0]), 0.)

    def test_no_scaling_needed(self):
        out, scale = G([np.array([10.])], [np.array([.2])], True)
        self.assertEqual(scale, 1.)
        self.assertAlmostEqual(out[0][0], 10.2)

    def test_disabled_exact(self):
        p = np.array([-0., 3.], dtype=np.float32)
        out, s = G([p], [np.ones(2)], False)
        self.assertEqual(s, 0.)
        self.assertEqual(out[0].tobytes(), p.tobytes())
        self.assertIsNot(out[0], p)

    def test_zero_ppo(self):
        out, s = G([np.zeros(2)], [np.ones(2)], True)
        self.assertEqual(s, 0.)
        np.testing.assert_array_equal(out[0], np.zeros(2))

    def test_bad_gradient(self):
        with self.assertRaises(ValueError): G([np.zeros(2)], [np.ones(3)], True)
        with self.assertRaises(ValueError): G([np.zeros(2)], [np.array([1., np.nan])], True)

    def test_close(self):
        self.assertEqual(C(128), 618)
        self.assertGreater(C(128), 128)
        self.assertEqual(C(256), 746)
        with self.assertRaises(ValueError): C(128, horizon=0)


if __name__ == '__main__': unittest.main()
