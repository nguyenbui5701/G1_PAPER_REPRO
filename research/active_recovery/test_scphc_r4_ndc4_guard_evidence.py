"""Offline tests of HELD source instrumentation; not a native admission."""
import itertools
import os
from pathlib import Path
import unittest
try:
    from . import scphc_r4_ndc4_guard_evidence as g
except ImportError:
    import scphc_r4_ndc4_guard_evidence as g


class Tests(unittest.TestCase):
    def test_missing_and_duplicate_anchor(self):
        for source in ('x', 'aaa'):
            with self.assertRaisesRegex(ValueError, 'NDC4_GUARD_ANCHOR'):
                g.once(source, 'a', 'b')
        self.assertEqual(g.once('a', 'a', 'b'), 'b')

    def test_pre_sgd_boolean_equivalence(self):
        for bad, a, b, c in itertools.product((False, True), repeat=4):
            old = not bad
            new = True
            for finite in (a, b, c):
                old = old & finite
                new = new & finite
            self.assertEqual(old, (not bad) & new)

    def test_generated_source_pin(self):
        with self.assertRaisesRegex(ValueError, 'NDC4_GUARD_SOURCE_PIN'):
            g.project_generated('modified source')

    def test_generated_actual_archive(self):
        path = os.environ.get('NDC3_GENERATED_EVIDENCE')
        if not path:
            self.skipTest('requires exact archived generated source, offline only')
        raw = Path(path).read_bytes().decode('utf-8')
        projected = g.project_generated(raw)
        self.assertIn("metrics['r12_guard_sgd_entered']", projected)
        self.assertIn("metrics['r12_guard_rollouts_executed']", projected)
        self.assertIn("jax.lax.cond(r12_valid,r12_update,r12_reject,None)", projected)
        self.assertIn("atomic_batch_carry(jax,jnp,r4_ok,r4_old,r4_new)", projected)
        self.assertIn("raise RuntimeError('R12_PRE_SGD_OR_FINITE_STOP')", projected)
        self.assertIn("if k.startswith(('r12_','ptr_','iarl_'", projected)
        compile(projected, '<actual NDC3 projection>', 'exec')
        with self.assertRaisesRegex(ValueError, 'NDC4_GUARD_SOURCE_PIN'):
            g.project_generated(raw + '\n')


if __name__ == '__main__':
    unittest.main()
