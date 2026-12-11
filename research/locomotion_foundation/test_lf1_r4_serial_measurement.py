import unittest
import numpy as np
from . import lf1_r4_serial_measurement as s
from .test_lf1_r4_lineage import normalized_fixture

class SerialMeasurementHeldTest(unittest.TestCase):
    def residual_fixture(self):
        m=np.tile(np.eye(35,dtype=np.float32),(10,1,1))
        trace={k:np.zeros((10,35),np.float32) for k in
               ('qacc','qacc_smooth','qfrc_smooth','qfrc_constraint','pre_qvel','post_qvel')}
        return trace,m

    def test_zero_force_balance(self):
        t,m=self.residual_fixture()
        r=s.residual_census(t,m)
        self.assertEqual(r['total']['max_abs'],0.)
        self.assertIsNone(r['rows'][0]['relative_force_residual'])
        self.assertFalse(r['solver_convergence_verified'])

    def test_constraint_defect_separate_from_smooth_and_euler(self):
        t,m=self.residual_fixture()
        t['qacc_smooth'][0,2]=3.;t['qfrc_smooth'][0,2]=3.
        t['qacc'][0,2]=4.;t['qfrc_constraint'][0,2]=5.
        t['post_qvel'][0,2]=.008
        r=s.residual_census(t,m)
        self.assertEqual(r['smooth']['max_abs'],0.)
        self.assertEqual(r['constraint_correction']['signed'],-4.)
        self.assertEqual(r['total']['signed'],-4.)
        self.assertAlmostEqual(r['velocity_balance']['signed'],-.008)
        self.assertEqual(r['peak_force_terms']['dof'],2)
        self.assertFalse(r['residual_threshold_applied'])

    def test_invalid_mass_or_nonfinite_rejected(self):
        t,m=self.residual_fixture();m[0,0,1]=1.
        with self.assertRaises(ValueError):s.residual_census(t,m)
        t,m=self.residual_fixture();t['qacc'][0,0]=np.nan
        with self.assertRaises(ValueError):s.residual_census(t,m)

    def historical_fixture(self):
        p,a,l=normalized_fixture()
        p['closed']=False
        end={k:np.asarray(v[-1]).copy() for k,v in a['physical'].items()}
        row=dict(lane=4,index=0,extras=dict(lf0_episode=0,lf0_tick=0,lf0_closed=False,
            lf0_target=p['target'].tolist(),lf0_substeps=dict(trace={k:v.tolist() for k,v in a['physical'].items()}),
            lf0_physical={k:v.tolist() for k,v in end.items()},
            lf0_successor_qpos=p['successor_qpos'].tolist(),lf0_successor_qvel=p['successor_qvel'].tolist()))
        return p,a,l,end,row

    def test_historical_mismatch_is_not_equivalence(self):
        p,a,l,end,row=self.historical_fixture()
        self.assertEqual(s.historical_census(p,a,l,end,row,4,0)['historical_gate'],'PASS')
        a['physical']['qpos'][1,0]=np.float32(1e-7)
        r=s.historical_census(p,a,l,end,row,4,0)
        self.assertEqual(r['historical_gate'],'FAIL')
        self.assertEqual(r['first_divergence']['substep'],1)
        self.assertFalse(r['batch_context_cause_verified'])

    def test_wrong_target_or_lifecycle_never_measurement(self):
        p,a,l,end,row=self.historical_fixture()
        row['extras']['lf0_target'][0]=1.
        with self.assertRaises(ValueError):s.historical_census(p,a,l,end,row,4,0)
        p,a,l,end,row=self.historical_fixture();row['extras']['lf0_closed']=True
        with self.assertRaises(ValueError):s.historical_census(p,a,l,end,row,4,0)
