import copy
import unittest
try:
    from .r6b8_replay import replay_score
except ImportError:
    from r6b8_replay import replay_score


def fixture():
    q = dict(persistence={'loss': 1.0}, state_only={'loss': 1.0},
             action_conditioned={'loss': 1.1})
    return dict(reports={'test': {k: {'overall': copy.deepcopy(q), 'count': 7,
                  'motion': [None, {'loss': 0.0}]} for k in ('ordinary', 'recovery')}},
                diagnostic_pair={'ordinary': False, 'recovery': False})


class ReplayTest(unittest.TestCase):
    def test_exact(self):
        a = fixture()
        self.assertEqual(replay_score(a, copy.deepcopy(a))['changed_fields'], 0)

    def test_roundoff(self):
        a = fixture(); b = copy.deepcopy(a)
        b['reports']['test']['ordinary']['overall']['action_conditioned']['loss'] += 2e-15
        self.assertEqual(replay_score(a, b)['changed_fields'], 1)

    def test_mutations(self):
        a = fixture()
        for key, value in [('count', 8), ('count', True), ('motion', [None]),
                           ('motion', [None, {'loss': 1e-16}])]:
            b = copy.deepcopy(a); b['reports']['test']['ordinary'][key] = value
            with self.assertRaises(ValueError): replay_score(a, b)
        for v in (float('nan'), float('inf'), -1., 1.10001):
            b = copy.deepcopy(a)
            b['reports']['test']['ordinary']['overall']['action_conditioned']['loss'] = v
            with self.assertRaises(ValueError): replay_score(a, b)

    def test_predicate_flip_even_if_overall_hold(self):
        a = fixture(); q = a['reports']['test']['ordinary']['overall']
        q['state_only']['loss'] = .5; q['action_conditioned']['loss'] = .9
        b = copy.deepcopy(a)
        b['reports']['test']['ordinary']['overall']['action_conditioned']['loss'] += 1e-15
        with self.assertRaisesRegex(ValueError, 'PREDICATE_CHANGE'): replay_score(a, b)

    def test_decision_mismatch(self):
        a = fixture(); b = copy.deepcopy(a); b['diagnostic_pair']['ordinary'] = True
        with self.assertRaises(ValueError): replay_score(a, b)


if __name__ == '__main__': unittest.main()
