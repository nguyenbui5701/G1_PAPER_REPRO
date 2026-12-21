"""Host-only tests for the held LM2-A contract; no JAX or MuJoCo imports."""
import math
import unittest

import numpy as np

from research.loco_manipulation import lm2_a_contract as a


class LM2AContractTests(unittest.TestCase):
    def test_budget(self):
        b = a.budget()
        self.assertEqual(b["preflight_controls"], 262144)
        self.assertEqual(b["preflight_optimizer_updates"], 0)
        self.assertEqual(b["training_rollouts"], 20)
        self.assertEqual(b["training_transitions"], 5242880)
        self.assertEqual(b["optimizer_updates"], 800)
        self.assertEqual(b["checkpoint_transitions"], [2621440, 5242880])
        self.assertEqual(b["checkpoint_optimizer_updates"], [400, 800])
        self.assertEqual(b["checkpoint_normalizer_counts"], [449314816, 451936256])
        self.assertEqual(b["internal_eval_controls"], 6000)
        self.assertEqual(b["matched_eval_controls"], 72000)
        self.assertEqual(b["total_controls"], 5583024)
        self.assertFalse(b["runtime_authorized"])
        self.assertFalse(b["training_authorized"])
        self.assertEqual(b["native_controls_authorized"], 0)
        self.assertEqual(b["optimizer_updates_authorized"], 0)

    def test_command_edges_and_probabilities(self):
        for u, idx in [(0., 0), (.3749, 0), (.375, 1), (.7499, 1),
                       (.75, 2), (.8749, 2), (.875, 3), (.9999, 3)]:
            np.testing.assert_allclose(a.curriculum_command(np, u), a.COMMANDS[idx], atol=1e-7)
        self.assertEqual(tuple(np.diff((0., *a.COMMAND_CDF_INNER, 1.))), a.COMMAND_PROBABILITIES)

    def test_curriculum_reset_preserves_root_and_nominal(self):
        q = np.arange(36, dtype=np.float32)
        v = np.arange(35, dtype=np.float32) + 1.
        target = np.ones(29, dtype=np.float32)
        p, w, is_pose = a.choose_reset(np, q, v, target, .749)
        self.assertTrue(is_pose)
        np.testing.assert_array_equal(p[:7], q[:7])
        np.testing.assert_array_equal(p[7:], target)
        np.testing.assert_array_equal(w, np.zeros_like(v))
        p, w, is_pose = a.choose_reset(np, q, v, target, .75)
        self.assertFalse(is_pose)
        np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(w, v)

    def test_pose_cost_ignores_only_arm_coordinates(self):
        q = np.zeros(36)
        d = np.zeros(29)
        q[22:] = 2.
        self.assertEqual(a.lower_waist_raw_costs(np, q, d, np.zeros(3)),
                         {"pose": 0., "stand_still": 0.})
        q[7] = 2.
        self.assertEqual(a.lower_waist_raw_costs(np, q, d, np.zeros(3)),
                         {"pose": 4., "stand_still": 2.})
        self.assertEqual(a.lower_waist_raw_costs(np, q, d, np.array([.2, 0, 0])),
                         {"pose": 4., "stand_still": 0.})

    @staticmethod
    def holder_fixture(yaw=0., delta=0., wrist_roll=0., torque_ratio=0.):
        c, s = math.cos(yaw), math.sin(yaw)
        r = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        cr, sr = math.cos(wrist_roll), math.sin(wrist_roll)
        roll = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
        wr = np.stack((r @ roll, r @ roll))
        p = np.array([1., 2., .8])
        target = np.array([[.3, .115, .12], [.3, -.115, .12]])
        pad = np.array([.02, 0., .006])
        wrist = p + (target + np.array([delta, 0., 0.])) @ r.T - wr @ pad
        caps = np.tile([-5., 5.], (29, 1))
        return a.holder_terms(np, p, r, wrist, wr, pad, target,
                              np.full(29, torque_ratio * 5.), caps)

    def test_holder_ideal_is_yaw_invariant(self):
        for yaw in (0., .7, -1.4, math.pi):
            t = self.holder_fixture(yaw=yaw)
            np.testing.assert_allclose(t["holder_error_m"], 0., atol=1e-12)
            self.assertAlmostEqual(t["position_reward"], 1.)
            self.assertAlmostEqual(t["orientation_reward"], 1., places=6)
            self.assertAlmostEqual(a.shaping_delta(t), .02, places=7)

    def test_holder_distances_rotation_and_torque(self):
        t = self.holder_fixture(yaw=.4, delta=.15, wrist_roll=.4, torque_ratio=.5)
        self.assertAlmostEqual(t["position_reward"], math.exp(-1.))
        self.assertAlmostEqual(t["orientation_reward"], math.exp(-.8))
        self.assertAlmostEqual(t["torque_cost"], .25)
        np.testing.assert_allclose(t["holder_world_tilt_rad"], .4)
        np.testing.assert_allclose(t["holder_pelvis_tilt_rad"], .4)
        self.assertAlmostEqual(a.shaping_delta(t), .02 * (.6 / math.e + .4 * math.exp(-.8) - .05 * .25))
        peak = self.holder_fixture(torque_ratio=1.2)
        self.assertAlmostEqual(peak["torque_cost"], 1.44)  # no clipping

    def test_true_terminal_and_time_limit(self):
        self.assertFalse(a.true_terminal(np, False, .4, math.cos(.7)))
        self.assertTrue(a.true_terminal(np, False, .399, 1.))
        self.assertTrue(a.true_terminal(np, False, .8, math.cos(.71)))
        self.assertTrue(a.true_terminal(np, True, .8, 1.))
        for real_terminal, step, done, trunc in [(False, 999, False, False),
                (False, 1000, True, True), (True, 999, True, False), (True, 1000, True, False)]:
            m = a.episode_masks(np, real_terminal, step)
            self.assertEqual(bool(m["done"]), done)
            self.assertEqual(bool(m["truncation"]), trunc)
            self.assertEqual(float(m["discount"]), float(not done))

    def test_matched_schedule_and_tracking(self):
        rows = a.evaluation_conditions()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({r["seed"] for r in rows}), 48)
        self.assertEqual(len([r for r in rows if r["reset_kind"] == "pose"]), 32)
        self.assertEqual(len([r for r in rows if r["reset_kind"] == "nominal"]), 16)
        for cmd in range(4):
            self.assertEqual(sum(r["command_id"] == cmd for r in rows), 12)
        self.assertTrue(all(r["seed"] not in (a.PREFLIGHT_SEED, a.TRAIN_SEED) for r in rows))
        ref = np.array([.1, .1, .5])
        self.assertTrue(a.tracking_retained(np, ref, np.array([.119, .119, .549])))
        self.assertFalse(a.tracking_retained(np, ref, np.array([.1, .121, .5])))
        self.assertFalse(a.tracking_retained(np, ref, np.array([.1, -.1, .5])))
        self.assertFalse(a.tracking_retained(np, ref, np.array([.1, np.nan, .5])))


if __name__ == "__main__":
    unittest.main()
