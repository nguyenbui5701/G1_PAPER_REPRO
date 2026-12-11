import unittest
import numpy as np
from .lf1_r4_solver_witness import SCHEMA, read_solver_witness


def fixture():
    z = lambda *shape: np.zeros(shape, np.float32)
    t = {k: z(10, d) for k, d in [('pre_qpos', 36), ('post_qpos', 36),
          ('pre_qvel', 35), ('post_qvel', 35), ('ctrl', 29), ('qacc', 35),
          ('qacc_smooth', 35), ('qfrc_smooth', 35), ('qfrc_constraint', 35),
          ('qfrc_actuator', 35), ('actuator_force', 29)]}
    t.update(efc_J=z(10, 2, 35), efc_force=z(10, 2), efc_aref=z(10, 2),
             efc_type=np.zeros((10, 2), np.int32))
    return dict(schema=SCHEMA, closed=False, start_qpos=z(36), start_qvel=z(35),
                target=z(29), terminal_qpos=z(36), terminal_qvel=z(35),
                successor_qpos=z(36), successor_qvel=z(35), trace=t)


class R4SolverWitnessTest(unittest.TestCase):
    def read(self, p):
        return read_solver_witness(p, constraint_rows=2)

    def test_zero_and_no_authority(self):
        r = self.read(fixture())
        self.assertTrue(r['measurement_valid'])
        self.assertEqual(r['solver_samples'], 10)
        for k in ('native_provenance_verified', 'bounds_verified', 'reachability_certified',
                  'candidate_dynamics_verified', 'physical_safety_qualified', 'runtime_authorized'):
            self.assertIs(r[k], False)
        self.assertFalse(r['velocity_update_residual'].any())

    def test_exact_lineage_and_target(self):
        for k, ix in [('pre_qvel', (1, 0)), ('post_qpos', (9, 0)), ('ctrl', (3, 0))]:
            p = fixture(); p['trace'][k][ix] = 1.
            with self.assertRaises(ValueError): self.read(p)
        p = fixture(); p['trace']['pre_qvel'][0, 0] = -0.
        with self.assertRaises(ValueError): self.read(p)

    def test_terminal_before_reset(self):
        p = fixture(); p['successor_qvel'][6] = 123.
        with self.assertRaises(ValueError): self.read(p)
        p['closed'] = True
        self.assertFalse(self.read(p)['velocity_increment'].any())

    def test_actual_residuals_not_certificates(self):
        p = fixture(); t = p['trace']
        t['efc_J'][0, 0, 6] = 2.; t['efc_force'][0, 0] = 3.
        t['qfrc_constraint'][0, 6] = 5.; t['qacc'][0, 6] = 4.
        t['efc_aref'][0, 0] = 7.
        r = self.read(p)
        self.assertEqual(r['generalized_constraint_force_residual'][0, 6], 1.)
        self.assertEqual(r['constraint_equation_residual'][0, 0], 1.)
        self.assertAlmostEqual(r['velocity_update_residual'][0, 6], -.008)
        self.assertFalse(r['physical_safety_qualified'])

    def test_schema_dtype_shape_and_nonfinite_rejection(self):
        for mode in range(5):
            p = fixture(); t = p['trace']
            if mode == 0: t['qacc'][0, 0] = np.nan
            if mode == 1: t['qacc'] = t['qacc'].astype(np.float64)
            if mode == 2: t['efc_J'] = t['efc_J'][:, :1]
            if mode == 3: p['runtime_authorized'] = True
            if mode == 4: t['efc_type'] = t['efc_type'].astype(np.float32)
            with self.assertRaises(ValueError): self.read(p)


if __name__ == '__main__':
    unittest.main()
