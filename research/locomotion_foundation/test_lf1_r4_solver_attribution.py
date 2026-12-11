import unittest
from types import SimpleNamespace
import numpy as np
from .lf1_r4_solver_attribution import capture_pair, read_attribution, FIELDS
from .test_lf1_r4_solver_witness import fixture


def pair_fixture():
    p = fixture(); t = p['trace']
    a = dict(input_qpos=t['pre_qpos'].copy(), input_qvel=t['pre_qvel'].copy(),
             mass=np.broadcast_to(np.eye(35, dtype=np.float32), (10,35,35)).copy(),
             physical=dict(qpos=t['pre_qpos'][:,7:].copy(), qvel=t['pre_qvel'][:,6:].copy(),
                           ctrl=t['ctrl'].copy(), actuator_force=t['actuator_force'].copy(),
                           joint_applied_force=t['qfrc_actuator'][:,6:].copy(),
                           requested_force=np.zeros((10,29),np.float32),
                           transmission_force=np.zeros((10,29),np.float32)))
    return p,a


class R4AttributionTest(unittest.TestCase):
    def read(self,p,a): return read_attribution(p,a,constraint_rows=2)

    def test_capture_pair_without_solver_calls(self):
        p,a=pair_fixture(); t=p['trace']; k=0
        pre=SimpleNamespace(qpos=a['input_qpos'][k],qvel=a['input_qvel'][k])
        solved=SimpleNamespace(qpos=t['pre_qpos'][k],qvel=t['pre_qvel'][k],**{n:t[n][k] for n in FIELDS})
        post=SimpleNamespace(qpos=t['post_qpos'][k],qvel=t['post_qvel'][k])
        row=capture_pair(pre,solved,post,a['mass'][k],{},np.asarray)
        self.assertEqual(set(row['trace']),set(t))
        self.assertIs(row['trace']['post_qvel'],post.qvel)
        self.assertIs(row['trace']['qacc'],solved.qacc)

    def test_force_balance_and_coupling(self):
        p,a=pair_fixture(); t=p['trace']; m=a['mass']; m[0,6,7]=m[0,7,6]=.5
        t['qacc'][0,6:8]=[2,4]; t['qacc_smooth'][0,6:8]=[1,2]
        t['qfrc_smooth'][0,6:8]=[2,2.5]; t['qfrc_constraint'][0,6:8]=[2,2.5]
        r=self.read(p,a)
        for k in ('total_dynamics_residual','smooth_dynamics_residual','constraint_acceleration_residual'):
            self.assertFalse(r[k].any())
        np.testing.assert_array_equal(r['offdiagonal_inertia'][0,6:8],[2,1])
        t['qfrc_constraint'][0,6]+=1
        self.assertEqual(self.read(p,a)['total_dynamics_residual'][0,6],-1.)

    def test_input_forward_and_physical_binding(self):
        for k in ('input_qpos','input_qvel','physical'):
            p,a=pair_fixture()
            if k=='physical':a[k]['actuator_force'][0,0]=1
            else:a[k][1,0]=1
            with self.assertRaises(ValueError):self.read(p,a)
        p,a=pair_fixture(); a['input_qpos'][0,0]=-0.
        with self.assertRaises(ValueError):self.read(p,a)

    def test_mass_shape_nonfinite_symmetry_and_positive_definiteness(self):
        for mode in range(4):
            p,a=pair_fixture()
            if mode==0:a['mass']=a['mass'][:9]
            if mode==1:a['mass'][0,0,0]=np.nan
            if mode==2:a['mass'][0,0,1]=1
            if mode==3:a['mass'][0,0,0]=-1
            with self.assertRaises(ValueError):self.read(p,a)

    def test_no_certificate_from_consistent_dynamics(self):
        p,a=pair_fixture();r=self.read(p,a)
        for k in ('native_provenance_verified','mass_model_binding_verified','contact_topology_verified',
                  'installed_integrator_verified','operation_ledger_verified','warning_origin_verified',
                  'scientific_acceptance','physical_safety_qualified','runtime_authorized','bounds_verified'):
            self.assertIs(r[k],False)

    def test_terminal_reset_not_solver_state(self):
        p,a=pair_fixture();p['closed']=True;p['successor_qvel'][6]=10
        self.assertFalse(self.read(p,a)['velocity_increment'].any())


def historical_fixture():
    rows=[]
    for lane in range(16):
        for tick in range(32):
            q=np.zeros((10,29),np.float32);v=q.copy();target=q[0].copy();end=q[0].copy()
            if (lane,tick)==(2,4):v[1,0]=10
            if (lane,tick)==(3,5):q[5,0]=2
            if (lane,tick)==(4,6):target[:]=2
            # Lane 5 closes early; larger peak in the next episode is excluded.
            if (lane,tick)==(5,3):v[1,0]=100
            ex=dict(lf0_episode=int(lane==5 and tick>1),lf0_tick=tick,
                    lf0_closed=bool(lane==5 and tick==1),lf0_target=target.tolist(),
                    lf0_substeps=dict(trace=dict(qpos=q.tolist(),qvel=v.tolist())),
                    lf0_physical=dict(qpos=end.tolist(),qvel=end.tolist()))
            rows.append(dict(lane=lane,index=tick,extras=ex))
    return rows


class R4PrefixPlanTest(unittest.TestCase):
    def select(self,rows):
        from .lf1_r4_solver_attribution import select_prefixes
        bounds=np.tile([-1.,1.],(29,1));return select_prefixes(rows,bounds,np.ones(29),bounds)

    def test_predeclared_selection_budget_and_no_reset(self):
        r=self.select(historical_fixture())
        self.assertEqual(r['picks']['peak_velocity_increment']['lane'],2)
        self.assertEqual(r['picks']['hidden_range_violation']['lane'],3)
        self.assertEqual(r['picks']['force_demand_excess']['lane'],4)
        self.assertEqual(r['picks']['quiet_reference']['lane'],0)
        self.assertEqual(r['proposed_control_cap'],19)
        self.assertEqual(r['proposed_integration_cap'],190)
        self.assertEqual(r['proposed_forward_cap'],209)
        self.assertEqual(r['proposed_reset_cap'],0)
        self.assertFalse(r['runtime_authorized'])

    def test_missing_case_is_not_fabricated_and_row_order_rejected(self):
        rows=historical_fixture()
        rows[3*32+5]['extras']['lf0_substeps']['trace']['qpos'][5][0]=0.
        self.assertIsNone(self.select(rows)['picks']['hidden_range_violation'])
        rows[0]['index']=1
        with self.assertRaises(ValueError):self.select(rows)
