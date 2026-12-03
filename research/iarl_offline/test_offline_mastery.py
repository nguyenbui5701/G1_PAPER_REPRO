import unittest
from offline_mastery import EpisodeEvidence as E, census, window_checks, advancement, predictor_admission


def cohort(block, *, motion=0, tier=1, role='learning', split='train', prefix='',
           success=48, unsafe=4, incomplete=8, censored=2, not_reached=2):
    rows = []
    for status, n in [('success', success), ('unsafe', unsafe), ('incomplete', incomplete),
                      ('censored', censored), ('not_reached', not_reached)]:
        for i in range(n):
            rows.append(E(f'{prefix}:{block}:{motion}:{tier}:{role}:{split}:{status}:{i}',
                          block, motion, tier, role, split, status))
    return rows


def decide(rows, **kw):
    args = dict(motion=0, tier=1, completed_block=1, protected_ok=True)
    args.update(kw)
    return advancement(rows, **args)


class Tests(unittest.TestCase):
    def test_two_windows(self):
        self.assertEqual(decide(cohort(0)+cohort(1))['next_tier'], 2)
    def test_generator(self):
        self.assertEqual(decide(iter(cohort(0)+cohort(1)))['next_tier'], 2)
    def test_one_window(self):
        self.assertEqual(decide(cohort(1))['decision'], 'HOLD')
    def test_nonconsecutive(self):
        self.assertEqual(decide(cohort(0)+cohort(2), completed_block=2)['decision'], 'HOLD')
    def test_guard_missing(self):
        self.assertEqual(decide(cohort(0)+cohort(1), protected_ok=None)['decision'], 'HOLD')
    def test_guard_failed(self):
        self.assertEqual(decide(cohort(0)+cohort(1), protected_ok=False)['decision'], 'HOLD')
    def test_unknown_not_success(self):
        x = cohort(0, success=32, unsafe=0, incomplete=0, censored=16, not_reached=16)
        self.assertEqual(decide(x+cohort(1))['decision'], 'HOLD')
    def test_unsafe(self):
        self.assertEqual(decide(cohort(0, success=44, unsafe=8)+cohort(1))['decision'], 'HOLD')
    def test_small(self):
        self.assertEqual(decide(cohort(0, success=12, unsafe=0, incomplete=0, censored=0, not_reached=0)+cohort(1))['decision'], 'HOLD')
    def test_exclude_validation_and_test(self):
        self.assertEqual(decide(cohort(0, split='validation')+cohort(1, split='test'))['decision'], 'HOLD')
    def test_exclude_protected(self):
        self.assertEqual(decide(cohort(0, role='protected')+cohort(1, role='protected'))['decision'], 'HOLD')
    def test_exclude_other_motion_and_tier(self):
        self.assertEqual(decide(cohort(0, motion=5)+cohort(1, tier=2))['decision'], 'HOLD')
    def test_all_native_motions(self):
        for m in range(6):
            self.assertEqual(decide(cohort(0, motion=m)+cohort(1, motion=m), motion=m)['next_tier'], 2)
    def test_invalid_motion(self):
        with self.assertRaises(ValueError): decide(cohort(0, motion=True))
    def test_max_tier(self):
        self.assertEqual(decide(cohort(0, tier=4)+cohort(1, tier=4), tier=4)['next_tier'], 4)
    def test_duplicate(self):
        a = cohort(0)
        with self.assertRaises(ValueError): census(a+a)
    def test_bad_row(self):
        with self.assertRaises(ValueError): census([E('x', 0, 0, 1, 'learning', 'train', 'unknown')])
    def test_future(self):
        with self.assertRaises(ValueError): decide(cohort(2))
    def test_predictor_insufficient(self):
        self.assertFalse(predictor_admission(cohort(0))['admitted'])
    def test_predictor_balanced(self):
        a = sum((cohort(0, split=s, success=32, unsafe=16, incomplete=16, censored=0, not_reached=0)
                 for s in ('train','validation','test')), [])
        self.assertTrue(predictor_admission(a)['admitted'])
    def test_predictor_censor_excluded(self):
        a = sum((cohort(0, split=s, success=32, unsafe=0, incomplete=0, censored=32, not_reached=0)
                 for s in ('train','validation','test')), [])
        self.assertFalse(predictor_admission(a)['admitted'])
    def test_zero(self):
        self.assertFalse(any(window_checks(dict.fromkeys(('success','unsafe','incomplete','censored','not_reached'),0)).values()))
    def test_exact_thresholds(self):
        self.assertTrue(all(window_checks(dict(success=60,unsafe=10,incomplete=20,censored=5,not_reached=5)).values()))
    def test_bad_counts(self):
        with self.assertRaises(ValueError): window_checks(dict(success=True,unsafe=0,incomplete=0,censored=0,not_reached=0))

if __name__ == '__main__': unittest.main()
