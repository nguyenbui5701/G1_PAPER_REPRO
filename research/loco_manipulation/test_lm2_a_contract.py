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

    @staticmethod
    def v2_fixture(err=0., arm_error=0., vel=0., rate=0., torque=.0, orientation=1.):
        q=np.zeros(36);q[22:]=arm_error
        v=np.zeros(35);v[21:]=vel
        u=np.zeros(29);u[15:]=rate
        return a.reward_revision_terms(np,np.full(2,err),np.asarray(orientation),
            np.asarray(torque),q,v,np.zeros(29),u,np.zeros(29))

    def test_v2_ideal_and_signed_units(self):
        r,side=self.v2_fixture()
        np.testing.assert_array_equal(side,[1.,1.])
        self.assertAlmostEqual(sum(a.reward_revision_parts(r).values()),.06)
        raw,_=self.v2_fixture(err=.23,arm_error=.35,vel=2.,rate=.4,torque=.25,orientation=.4)
        self.assertAlmostEqual(raw["arm_posture"],math.exp(-1.))
        self.assertAlmostEqual(raw["position"],.5*math.exp(-(.23/.25)**2)+.5*math.exp(-(.23/.05)**2))
        self.assertAlmostEqual(raw["arm_target_rate"],14*(.5*.4)**2)
        self.assertAlmostEqual(raw["arm_velocity"],14*4.)
        parts=a.reward_revision_parts(raw)
        self.assertAlmostEqual(parts["arm_target_rate"],-.05*.02*14*.2**2)
        self.assertAlmostEqual(parts["arm_velocity"],-.001*.02*56)
        self.assertAlmostEqual(parts["torque"],-.05*.02*.25)
        self.assertGreater(raw["position"],math.exp(-(.23/.15)**2))
        self.assertFalse(a.reward_revision_contract()["runtime_authorized"])

    def test_v2_arm_partition_and_bilateral_target(self):
        pose=np.linspace(-.2,.2,29);q=np.r_[np.zeros(7),pose]
        v=np.zeros(35); u=np.zeros(29);prev=u.copy()
        q[7:22]+=3.;v[:21]=8.;u[:15]=.9
        raw,side=a.reward_revision_terms(np,np.zeros(2),np.array(1.),
            np.array(0.),q,v,pose,u,prev)
        np.testing.assert_array_equal(side,[1.,1.])
        self.assertEqual(raw["arm_target_rate"],0.)
        self.assertEqual(raw["arm_velocity"],0.)
        q[22:29]+=.35
        raw,side=a.reward_revision_terms(np,np.zeros(2),np.array(1.),
            np.array(0.),q,v,pose,u,prev)
        np.testing.assert_allclose(side,[math.exp(-1.),1.])
        self.assertAlmostEqual(raw["arm_posture"],(1.+math.exp(-1.))/2.)
        for err in (.05,.15,.23,.35):
            self.assertGreater(self.v2_fixture(err=err-.01)[0]["position"],
                               self.v2_fixture(err=err)[0]["position"])

    def test_v2_batch_and_invalid_shape(self):
        r,side=a.reward_revision_terms(np,np.zeros((2,3,2)),np.ones((2,3)),
            np.zeros((2,3)),np.zeros((2,3,36)),np.zeros((2,3,35)),np.zeros(29),
            np.zeros((2,3,29)),np.zeros((2,3,29)))
        self.assertEqual(side.shape,(2,3,2))
        for v in r.values():self.assertEqual(v.shape,(2,3))
        with self.assertRaisesRegex(ValueError,"A_REWARD_V2_SHAPE"):
            a.reward_revision_terms(np,np.zeros(2),np.array(1.),np.array(0.),
                                    np.zeros(36),np.zeros(34),np.zeros(29),
                                    np.zeros(29),np.zeros(29))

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
