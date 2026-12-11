"""Held, offline solver-witness reader. No native provenance or safety grant."""
import numpy as np

SCHEMA = 'LF1_R4_SOLVER_WITNESS_HELD_1'
SCHEMA2 = 'LF1_R4_SOLVER_WITNESS_HELD_2'
STEPS = 10
DT = .002


def need(ok, message):
    if not ok:
        raise ValueError('R4 solver witness: ' + message)


def array(value, shape, name, dtype=np.float32):
    need(isinstance(value, np.ndarray) and value.shape == shape
         and value.dtype == dtype and np.isfinite(value).all(), name)
    return value


def same(a, b):
    """Exact FP32 identity, including signed zero."""
    return np.array_equal(a.view(np.uint32), b.view(np.uint32))


def read_solver_witness(packet, *, constraint_rows, lineage=None):
    """Read one complete control interval; all residuals are diagnostic only.

    constraint_rows must be bound to the compiled model by the future outer
    reader. Inputs are binary arrays, not producer-computed residuals. Fullstate
    provenance, contact identity, mass/integrator binding and operation ledger
    are deliberately outside this component and remain mandatory.
    """
    need(type(constraint_rows) is int and constraint_rows > 0, 'constraint rows')
    n = constraint_rows
    fixed = {'schema', 'closed', 'start_qpos', 'start_qvel', 'target',
             'terminal_qpos', 'terminal_qvel', 'successor_qpos', 'successor_qvel', 'trace'}
    need(type(packet) is dict and set(packet) == fixed
         and packet['schema'] == (SCHEMA if lineage is None else SCHEMA2) and type(packet['closed']) is bool, 'schema')
    shapes = {'start_qpos': (36,), 'start_qvel': (35,), 'target': (29,),
              'terminal_qpos': (36,), 'terminal_qvel': (35,),
              'successor_qpos': (36,), 'successor_qvel': (35,)}
    p = {k: array(packet[k], shape, k) for k, shape in shapes.items()}
    fields = {'pre_qpos': (10, 36), 'pre_qvel': (10, 35),
              'post_qpos': (10, 36), 'post_qvel': (10, 35),
              'ctrl': (10, 29), 'qacc': (10, 35), 'qacc_smooth': (10, 35),
              'qfrc_smooth': (10, 35), 'qfrc_constraint': (10, 35),
              'qfrc_actuator': (10, 35), 'actuator_force': (10, 29),
              'efc_J': (10, n, 35), 'efc_force': (10, n), 'efc_aref': (10, n)}
    t = packet['trace']
    need(type(t) is dict and set(t) == set(fields) | {'efc_type'}, 'trace inventory')
    a = {k: array(t[k], shape, k) for k, shape in fields.items()}
    array(t['efc_type'], (10, n), 'efc_type', np.int32)
    lineage_report = {}
    if lineage is None:
        for suffix in ('qpos', 'qvel'):
            pre, post = a['pre_' + suffix], a['post_' + suffix]
            need(same(pre[0], p['start_' + suffix]), 'start ' + suffix)
            need(same(pre[1:], post[:-1]), 'substep lineage ' + suffix)
            need(same(post[-1], p['terminal_' + suffix]), 'terminal ' + suffix)
            if not packet['closed']:
                need(same(p['terminal_' + suffix], p['successor_' + suffix]), 'live successor ' + suffix)
    else:
        from .lf1_r4_lineage import validate_lineage
        lineage_report = validate_lineage(packet, lineage)
    need(same(a['ctrl'], np.broadcast_to(p['target'], (STEPS, 29))), 'constant target')
    # Only already-solved/integrated states enter these calculations. Never
    # difference a terminal state against a fresh-reset successor.
    f = {k: v.astype(np.float64) for k, v in a.items()}
    with np.errstate(over='raise', invalid='raise'):
        dv = f['post_qvel'] - f['pre_qvel']
        defect = f['post_qpos'][:, 7:] - f['pre_qpos'][:, 7:] - DT * f['post_qvel'][:, 6:]
        velocity_residual = dv - DT * f['qacc']
        constraint_residual = np.einsum('kij,ki->kj', f['efc_J'], f['efc_force']) - f['qfrc_constraint']
        solver_residual = np.einsum('kij,kj->ki', f['efc_J'], f['qacc']) - f['efc_aref']
    residuals = (dv, defect, velocity_residual, constraint_residual, solver_residual)
    need(all(np.isfinite(x).all() for x in residuals), 'finite diagnostic arithmetic')
    return dict(schema=packet['schema'], measurement_valid=True, **lineage_report, native_provenance_verified=False,
                bounds_verified=False, reachability_certified=False,
                candidate_dynamics_verified=False, physical_safety_qualified=False,
                runtime_authorized=False, closed=packet['closed'], solver_samples=STEPS,
                velocity_increment=dv, position_defect=defect,
                velocity_update_residual=velocity_residual,
                generalized_constraint_force_residual=constraint_residual,
                constraint_equation_residual=solver_residual)
