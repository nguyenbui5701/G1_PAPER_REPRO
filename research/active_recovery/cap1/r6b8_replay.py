"""Technical float64 replay only; no change to the frozen scientific comparator."""
import math

RTOL = 1e-12
ATOL = 1e-12


def replay_score(actual, expected):
    audit = dict(float_fields=0, changed_fields=0, max_abs=0.0,
                 max_rel=0.0, max_abs_path=None, rtol=RTOL, atol=ATOL)

    def fail(path, reason):
        raise ValueError('CAP1_R6B8_R1_SCORE_REPLAY '+path+' '+reason)

    def compare(a, b, path):
        if type(a) is not type(b):
            fail(path, 'TYPE')
        if isinstance(a, dict):
            if a.keys() != b.keys():
                fail(path, 'KEYS')
            for k in sorted(a):
                compare(a[k], b[k], path+'.'+k)
        elif isinstance(a, list):
            if len(a) != len(b):
                fail(path, 'LENGTH')
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, path+'.'+str(i))
        elif type(a) is float:
            if not (math.isfinite(a) and math.isfinite(b) and a >= 0 and b >= 0):
                fail(path, 'NONFINITE_OR_NEGATIVE')
            # An exact zero must stay zero: no substitution for empty or zero-loss baselines.
            if (a == 0) != (b == 0):
                fail(path, 'ZERO_CHANGE')
            delta = abs(a-b)
            rel = delta/max(abs(a), abs(b)) if delta else 0.0
            if not math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL):
                fail(path, f'NUMERIC actual={a:.17g} expected={b:.17g} abs={delta:.17g}')
            audit['float_fields'] += 1
            audit['changed_fields'] += int(a != b)
            if delta > audit['max_abs']:
                audit.update(max_abs=delta, max_abs_path=path)
            audit['max_rel'] = max(audit['max_rel'], rel)
        elif a != b or type(a) not in (int, bool, str, type(None)):
            fail(path, 'EXACT')

    compare(actual, expected, 'comparison')
    for name in ('ordinary', 'recovery'):
        def predicates(v):
            q = v['reports']['test'][name]['overall']
            p, s, a = (q[k]['loss'] for k in ('persistence', 'state_only', 'action_conditioned'))
            return (p > 0, s > 0, a <= .90*p, a <= .90*s)
        aa, bb = predicates(actual), predicates(expected)
        if aa != bb or any(v['diagnostic_pair'][name] is not all(t)
                           for v, t in ((actual, aa), (expected, bb))):
            fail('comparison.test.'+name, 'PREDICATE_CHANGE')
        if actual['diagnostic_pair'][name] is not False:
            fail('comparison.test.'+name, 'ORIGINAL_HOLD_NOT_PRESERVED')
    if not audit['float_fields']:
        fail('comparison', 'NO_FLOAT_FIELDS')
    return audit
