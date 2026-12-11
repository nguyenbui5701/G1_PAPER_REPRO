"""Held R4 Euler attribution and fixed historical plan; no native entrypoint."""
import hashlib
import json
import numpy as np
from .lf1_r4_solver_witness import STEPS, DT, need, array, same
from .lf1_r4_solver_attribution import capture_pair, read_attribution

PLAN_SHA = 'e877a0c95db14b3884c677e96279679f1f0bd31b01288ab5d6f0b5e480214b01'
PREFIXES = ((4, 29), (5, 1), (7, 19))
SOURCE_PINS = {
    'smooth.py': '7694c95443c7042479fe255f0f289dc94b1095536a10ef8de18d8f479bca8363',
    'solver.py': '4242b02a04faab36a3d27fb61d214c5ac2092790e2556868b888df1828c993b5',
    'math.py': '0789ef96999f5e7b20bb343c48314196c703d92b5a2ff912f76f2b2f306b5b3d',
}


def verify_plan(raw):
    """Exact canonical lab plan, not an Owner authorization or seal."""
    need(type(raw) is bytes and len(raw) <= 8192, 'plan bytes')
    need(hashlib.sha256(raw).hexdigest() == PLAN_SHA, 'exact historical plan digest')
    plan = json.loads(raw)
    need(tuple((x['lane'], x['controls']) for x in plan['prefixes']) == PREFIXES, 'prefix identity')
    need(plan['proposed_control_cap'] == 49 and plan['proposed_integration_cap'] == 490
         and plan['proposed_forward_cap'] == 539 and plan['proposed_reset_cap'] == plan['proposed_actor_cap'] == 0, 'plan caps')
    for k in ('native_authorized', 'fit_authorized', 'ppo_sgd_authorized', 'runtime_authorized',
              'production_authorized', 'fullstate_restored', 'exact_replay_verified'):
        need(plan[k] is False, 'plan flag '+k)
    return plan


def dense_mass(raw, *, sparse, parents, addresses):
    """Independent reconstruction of pinned support.full_m packing."""
    need(type(sparse) is bool, 'sparse flag')
    if not sparse:
        return array(raw, (STEPS, 35, 35), 'dense qM')
    for x in (parents, addresses):
        need(isinstance(x, np.ndarray) and x.shape == (35,) and x.dtype in (np.dtype('int32'), np.dtype('int64')), 'mass topology')
    entries = []
    for i in range(35):
        need(-1 <= int(parents[i]) < i and int(addresses[i]) == len(entries), 'mass ancestry/address')
        j = i
        while j >= 0:
            entries.append((i, j))
            j = int(parents[j])
    a = array(raw, (STEPS, len(entries)), 'sparse qM')
    m = np.zeros((STEPS, 35, 35), np.float32)
    for k, (i, j) in enumerate(entries):
        m[:, i, j] = m[:, j, i] = a[:, k]
    return m


def read_euler(packet, auxiliary, *, constraint_rows, raw_mass, sparse, parents, addresses, damping, eulerdamp_disabled, lineage=None):
    """Float64 independent reference; no native parity tolerance or safety grant.

    Topology/damping/disable flag must later be bound to the actual compiled model.
    Preserve original solver residual; separate Euler integration residual.
    """
    r = read_attribution(packet, auxiliary, constraint_rows=constraint_rows, lineage=lineage)
    m = dense_mass(raw_mass, sparse=sparse, parents=parents, addresses=addresses)
    need(same(m, auxiliary['mass']), 'raw/full mass identity')
    d = array(damping, (35,), 'dof damping')
    need(np.all(d >= 0) and type(eulerdamp_disabled) is bool, 'Euler model semantics')
    t = packet['trace']; a = t['qacc'].astype(np.float64)
    f = t['qfrc_smooth'].astype(np.float64) + t['qfrc_constraint'].astype(np.float64)
    h = m.astype(np.float64)
    if eulerdamp_disabled:
        ae = a.copy()
    else:
        # Exact observed equation, not bitwise reproduction of MJX FP32 factors.
        h += np.diag(DT * d.astype(np.float64))[None]
        ae = np.linalg.solve(h, f[..., None])[..., 0]
    residual = r['velocity_increment'] - DT * ae
    balance = np.einsum('kij,kj->ki', h, ae) - f
    need(all(np.isfinite(x).all() for x in (ae, residual, balance)), 'finite Euler reference')
    r.update(euler_reference_acceleration=ae, euler_minus_solver_acceleration=ae-a,
             euler_velocity_residual=residual, euler_force_balance_residual=balance,
             eulerdamp_disabled=eulerdamp_disabled, euler_model_binding_verified=False,
             exact_replay_verified=False)
    return r


def held_scan(scan, forward, euler, full_m, sample, contact_sample, asarray, model, initial, target):
    """Unwired LF1-only scan adapter. No bootstrap, compilation or dispatch here.

    One injected forward + one Euler per scan step. Caller must separately
    qualify source identities, actual operation counters and authorization.
    The endpoint forward/view is deliberately outside this helper.
    """
    def body(pre, _):
        solved = forward(model, pre.replace(ctrl=target))
        physical = sample(solved)
        contact = contact_sample(solved)
        post = euler(model, solved)
        row = capture_pair(pre, solved, post, full_m(model, solved), physical, asarray)
        row.update(raw_mass=solved.qM, contact=contact)
        return post, row
    return scan(body, initial, None, length=STEPS)


def historical_joint_identity(packet, row, lane, tick):
    """Bind historical joint/control rows and full live successor, not fullstate parity."""
    need((row['lane'], row['index']) == (lane, tick) and any(lane == l and 0 <= tick < n for l, n in PREFIXES), 'planned row')
    ex = row['extras']; tr = ex['lf0_substeps']['trace']; t = packet['trace']
    need(ex['lf0_episode'] == 0 and ex['lf0_tick'] == tick and ex['lf0_closed'] is False and packet['closed'] is False, 'historical lifecycle')
    def exact(x, y, label):
        raw = np.asarray(x)
        need(raw.shape == y.shape and raw.dtype.kind in 'fiu' and np.isfinite(raw).all(), 'historical '+label)
        with np.errstate(over='raise', invalid='raise'):
            f32 = raw.astype(np.float32)
        need(np.array_equal(raw.astype(np.float64), f32.astype(np.float64)) and same(f32, y), 'historical identity '+label)
    for k, start in (('qpos', 7), ('qvel', 6)):
        exact(tr[k], t['pre_'+k][:, start:], k)
        exact(ex['lf0_physical'][k], packet['terminal_'+k][start:], 'endpoint '+k)
        exact(ex['lf0_successor_'+k], packet['successor_'+k], 'successor '+k)
    exact(tr['ctrl'], t['ctrl'], 'ctrl trace')
    exact(ex['lf0_target'], packet['target'], 'target')
    return dict(historical_joint_identity=True, exact_fullstate_parity=False, runtime_authorized=False)
