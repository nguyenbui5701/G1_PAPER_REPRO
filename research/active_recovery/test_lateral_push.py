"""Host tests of the lateral-push trainer. The physics tests need the data file (IARL_LATERAL_DATA)."""
import os, unittest
import numpy as np
from research.active_recovery import lateral_push as lp

NAMES = [s + j for s in ('left_', 'right_') for j in ('hip_pitch_joint', 'hip_roll_joint', 'hip_yaw_joint', 'knee_joint', 'ankle_pitch_joint', 'ankle_roll_joint')] \
    + ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'] \
    + [s + j for s in ('left_', 'right_') for j in ('shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint', 'elbow_joint', 'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint')]
DATA = os.environ.get('IARL_LATERAL_DATA', '')


class LateralPushTest(unittest.TestCase):
    def test_mirror_is_an_involution(self):
        i, s = lp.mirror_maps(NAMES); self.assertEqual(sorted(i.tolist()), list(range(29)))
        o = np.random.default_rng(0).normal(size=(3, lp.OBS)).astype(np.float32); m = lp.mirror_obs(o, i, s)
        np.testing.assert_allclose(lp.mirror_obs(m, i, s), o); np.testing.assert_allclose(m[:, 1], -o[:, 1]); np.testing.assert_allclose(m[:, 99], o[:, 100])

    def _hm0_fixture(self):
        import io
        from contextlib import ExitStack
        def file(d):
            buffer = io.BytesIO()
            np.savez(buffer, **d)
            buffer.seek(0)
            return np.load(buffer, allow_pickle=False)
        raw = {}
        for net, dims in (('policy', (lp.OBS, 8, 2 * lp.ACT)), ('value', (lp.PRIV, 8, 1))):
            for i, (ni, no) in enumerate(zip(dims[:-1], dims[1:])):
                raw[f'{net}__hidden_{i}__kernel'] = np.zeros((ni, no), np.float32)
                raw[f'{net}__hidden_{i}__bias'] = np.zeros(no, np.float32)
        for key, n in (('state', lp.OBS), ('privileged_state', lp.PRIV)):
            raw['mean_' + key] = np.zeros(n, np.float32)
            raw['std_' + key] = np.ones(n, np.float32)
        stack = ExitStack()
        self.addCleanup(stack.close)
        parent = stack.enter_context(file(raw))
        return raw, parent, lambda d: stack.enter_context(file(d))

    def test_homie_valid_network(self):
        raw, parent, load = self._hm0_fixture()
        report = lp.homie_network_admission(parent, load(raw))
        self.assertTrue(report['synthetic_actor_deterministic'])
        self.assertEqual(report['action_dim'], 29)

    def test_homie_rejects_different_normalizer(self):
        raw, parent, load = self._hm0_fixture()
        raw['mean_state'][0] = .1
        with self.assertRaisesRegex(RuntimeError, 'HM0_NORMALIZER_mean_state'):
            lp.homie_network_admission(parent, load(raw))

    def test_homie_rejects_nonfinite_weights(self):
        raw, parent, load = self._hm0_fixture()
        raw['policy__hidden_0__kernel'][0, 0] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'HM0_ARRAY_policy'):
            lp.homie_network_admission(parent, load(raw))

    def test_homie_rejects_wrong_shape_or_dtype(self):
        raw, parent, load = self._hm0_fixture()
        with self.assertRaisesRegex(RuntimeError, 'HM0_ARRAY_policy'):
            lp.homie_network_admission(parent, load(dict(raw, policy__hidden_0__kernel=np.zeros((1, 8), np.float32))))
        with self.assertRaisesRegex(RuntimeError, 'HM0_ARRAY_policy'):
            lp.homie_network_admission(parent, load(dict(raw, policy__hidden_0__kernel=raw['policy__hidden_0__kernel'].astype(np.float64))))

    def test_homie_rejects_missing_and_extra_keys(self):
        raw, parent, load = self._hm0_fixture()
        with self.assertRaisesRegex(RuntimeError, 'HM0_POLICY_INVENTORY'):
            lp.homie_network_admission(parent, load(dict(raw, extra=np.zeros(1))))
        del raw['value__hidden_1__bias']
        with self.assertRaisesRegex(RuntimeError, 'HM0_POLICY_INVENTORY'):
            lp.homie_network_admission(parent, load(raw))

    def test_homie_rejects_zero_std(self):
        raw, _, load = self._hm0_fixture()
        raw['std_state'][0] = 0
        with self.assertRaisesRegex(RuntimeError, 'HM0_NORMALIZER_POSITIVE_std_state'):
            lp.homie_network_admission(load(raw), load(raw))

    def test_homie_rejects_wrong_file_pin_without_native(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'd.npz'
            data.write_bytes(b'wrong')
            with self.assertRaisesRegex(RuntimeError, 'HM0_PIN_d.npz'):
                lp.homie_host_plan(data, data)

    @unittest.skipUnless(os.path.isfile(DATA), 'lateral push data file unavailable')
    def test_env_pushes_falls_and_shapes(self):
        z, meta = lp.load_data(DATA); W = lp.Walkers(z, meta, 32, 2, variants=3); E = lp.PushEnv(W, 0); W.step(np.tile(W.qdef, (32, 1)), 1)
        params, norm = lp.parent_params(z); pol = lp.np_policy(params, norm); E.limit = 1.5; E.t[:] = 0; falls = 0
        for _ in range(220):
            o, p = E.observe(); self.assertEqual((o.shape, p.shape), ((32, lp.OBS), (32, lp.PRIV))); r, fall, tout, free = E.step(pol(o))
            self.assertTrue(np.isfinite(r).all() and np.isfinite(W.q).all()); self.assertLessEqual(float(np.abs(W.force / W.peak).max()), 1.0001); falls += fall.sum(); E.reset(fall | tout)
        self.assertGreater(len(E.stats), 20); self.assertGreater(falls, 0)

    @unittest.skipUnless(os.path.isfile(DATA), 'lateral push data file unavailable')
    def test_policy_file_round_trip(self):
        import tempfile
        z, _ = lp.load_data(DATA); params, norm = lp.parent_params(z); f = os.path.join(tempfile.mkdtemp(), 'p.npz'); lp.save_policy(f, params, norm); q, m = lp.load_policy(f)
        o = np.zeros((1, lp.OBS), np.float32); np.testing.assert_array_equal(lp.np_policy(params, norm)(o), lp.np_policy(q, m)(o))


if __name__ == '__main__': unittest.main()
