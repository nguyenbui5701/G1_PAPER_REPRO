import copy
import unittest
import numpy as np
try:
    from . import scphc_r4_learning as l
except ImportError:
    import scphc_r4_learning as l


def fixture():
    x = {k: np.zeros(4, np.int32) for k in ('ext_pre_profile', 'ext_pre_motion', 'r4_variant', 'sc3_pre_level',
         'ext_pre_age', 'ext_post_count', 'ext_post_last', 'sc3_pre_outcome', 'ext_row_executed',
         'iarl_post_valid', 'ptr_coherent', 'r12_terminal', 'r12_timeout', 'h4_changed', 'h4_refresh',
         'ext_row_outcome', 'iarl_safe', 'r12_ctrl_excess', 'r12_joint_excess', 'r12_force_excess', 'r12_foot_foot')}
    x.update(ext_pre_profile=np.array([2, 2, 3, 3], np.int32), ext_pre_motion=np.array([5, 5, 7, 7], np.int32),
             r4_variant=np.array([0, 12, 0, 14], np.int32), ext_pre_age=np.array([190, 191, 400, 400], np.int32),
             ext_post_count=np.array([0, 0, 2, 2], np.int32), ext_post_last=np.array([0, 0, 309, 309], np.int32),
             iarl_post_valid=np.ones(4, np.int32), ptr_coherent=np.ones(4, np.int32), iarl_safe=np.array([1, 0, 1, 1], np.int32),
             r12_ctrl_excess=np.array([0, 1, 0, 0], np.int32), iarl_post_sample=np.ones((4, 20), np.float32),
             ptr_tilt=np.zeros(4, np.float32), iarl_track_l=np.array([1, .2, .2, 1], np.float32),
             iarl_track_a=np.array([.75, .2, .75, .75], np.float32), r12_terminal=np.array([0, 0, 0, 1], np.int32))
    return x


def reduce(x, accepted=True):
    return l.reduce_ticks(np, x, load=.05, track_l=.85, track_a=.52, accepted=np.asarray(accepted))


class LearningTests(unittest.TestCase):
    def test_phase_overlap(self):
        z, bad = reduce(fixture()); self.assertFalse(bad); l.read_ticks(np, z, 4)
        self.assertEqual(int(z[0, 0, 1, 3]), 1)
        self.assertEqual(z[1, 0, 1, [1, 6, 12, 13]].tolist(), [1, 1, 1, 1])
        self.assertEqual(z[2, 0, 2, [3, 4, 5]].tolist(), [0, 1, 0])
        self.assertEqual(z[3, 0, 2, :2].tolist(), [1, 0])
    def test_reject(self):
        z, bad = reduce(fixture(), False); self.assertFalse(bad); self.assertFalse(z.any())
        x = fixture(); x['r4_variant'][1] = 14
        z, bad = reduce(x); self.assertTrue(bad); self.assertFalse(z.any())
    def test_host_mutation(self):
        z, _ = reduce(fixture()); z[0, 0, 1, 6] = 1
        with self.assertRaises(ValueError): l.read_ticks(np, z, 4)
    def test_physical(self):
        x = fixture(); x['q4_request'] = np.zeros((4, 29), np.float32); x['q4_ctrl'] = x['q4_request'].copy()
        x['q4_request'][0, 5] = -.5; x['q4_request'][0, 11] = .75
        rng = np.tile([-.25, .25], (29, 1)); limited = np.ones(29, np.int32)
        result = l.physical_rows(np, x, rng, limited)[0, 0]
        self.assertEqual(result['request']['any_excess'], 1)
        self.assertEqual(result['request']['low_max'][5], .25)
        self.assertEqual(result['request']['high_max'][11], .5)
        self.assertEqual(result['stored']['any_excess'], 0)
        x['q4_ctrl'][0, 0] = np.nan
        with self.assertRaises(ValueError): l.physical_rows(np, x, rng, limited)
    def test_chain(self):
        z, _ = reduce(fixture()); host = dict(index=1, source='TRAIN', committed=True, guarded=True, previous_sha256=None)
        host['sha256'] = l.receipt_sha(host); row = l.learning_receipt(np, z, host, [])
        self.assertEqual(l.read_learning_prefix(np, [row], [host])['receipt_count'], 1)
        altered = copy.deepcopy(row); altered['ticks'][0][0][0][0] += 1
        with self.assertRaises(ValueError): l.read_learning_prefix(np, [altered], [host])
    def test_jit(self):
        import jax, jax.numpy as jnp
        x = fixture(); want, _ = reduce(x)
        fn = jax.jit(lambda data: l.reduce_ticks(jnp, data, load=.05, track_l=.85, track_a=.52, accepted=jnp.asarray(True)))
        got, bad = fn({k: jnp.asarray(v) for k, v in x.items()})
        self.assertFalse(bool(bad)); np.testing.assert_array_equal(got, want)

    def test_held_publish(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        z, _ = reduce(fixture())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'report.json'; report = {'r4_records': []}
            class Controller:
                failed = False
                def __init__(self): self.rows = []
                def publish(self, row):
                    report['r4_records'].append(row); path.write_text(json.dumps(report)); return row['sha256']
                def commit(self, training, state, epoch, chunk, metrics, all_packed, carry, payload):
                    assert 'learning_ticks' not in payload
                    row = dict(index=len(self.rows)+1, source='TRAIN', committed=True, guarded=True,
                               previous_sha256=self.rows[-1]['sha256'] if self.rows else None)
                    row['sha256'] = l.receipt_sha(row); self.publish(row); self.rows.append(row)
            ctl = Controller(); noop = lambda *a: None
            cb = dict(r4_prepare_fn=noop, r4_collect_fn=noop, r4_reduce_fn=noop, r4_commit_fn=ctl.commit, ext_epoch_fn=noop)
            wrapped = l.attach_held_learning_callbacks(np, SimpleNamespace(device_get=lambda x:x), ctl, cb, report, path,
                                                       xp=np, load=.05, track_l=.85, track_a=.52)
            wrapped['r4_commit_fn'](None, None, 1, 1, {}, {}, {}, {'learning_ticks':z})
            self.assertEqual(l.read_learning_prefix(np, report['r4_learning_records'], report['r4_records'])['receipt_count'], 1)
            self.assertEqual(json.loads(path.read_bytes()), report)
            with self.assertRaises(ValueError): wrapped['r4_commit_fn'](None, None, 1, 2, {}, {}, {}, {})
            self.assertTrue(ctl.failed)

    def test_epoch_summary(self):
        z, _ = reduce(fixture()); rows = []; host = []
        keys = ('iarl_eligible', 'iarl_unsafe_eligible', 'iarl_net', 'iarl_completion_credit')
        keys += tuple('iarl_' + c + '_marginal_sum' for c in ('stability', 'placement', 'transfer', 'priority', 'completion'))
        for j in range(1, 5):
            counts = np.zeros((2, 24, 6, 2, 2, 2, 9), np.int32); counts[0, 5, 1, 0, 0, 1, 3] = 1
            cal = np.zeros((48, 2), np.int32); cal[10] = (3, 2)
            row = dict(index=j, source='TRAIN', committed=True, guarded=True,
                       previous_sha256=host[-1]['sha256'] if host else None,
                       payload=dict(identity_counts=counts.tolist(), original_sc3_cal=cal.tolist(), variant_sc3_cal=np.zeros_like(cal).tolist()),
                       legacy=dict(iarl={k: 1 for k in keys}))
            row['sha256'] = l.receipt_sha(row); rows.append(l.learning_receipt(np, z, row, rows)); host.append(row)
        result = l.epoch_summary(np, rows, host, 1)
        self.assertEqual(result['groups'][0]['strict_by_level'][1], 4)
        self.assertEqual(result['groups'][0]['pre_cal_end_observed'], 12)
        self.assertEqual(result['groups'][0]['pre_cal_strict'], 8)
        self.assertEqual(result['groups'][1]['strict_by_level'], [0]*6)
        self.assertIsNone(result['mastery'])

if __name__ == '__main__': unittest.main()
