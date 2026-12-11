"""Held LF1-only capture adapter and offline attribution. No native entrypoint.
The adapter consumes already executed states, never invokes forward or Euler.
"""
import numpy as np
from .lf1_r4_solver_witness import SCHEMA, STEPS, DT, need, array, same, read_solver_witness

FIELDS = ('ctrl', 'qacc', 'qacc_smooth', 'qfrc_smooth', 'qfrc_constraint',
          'qfrc_actuator', 'actuator_force', 'efc_J', 'efc_force', 'efc_aref', 'efc_type')


def capture_pair(pre, solved, post, mass, physical, asarray):
    """Pure data hook for a future held scan, with no solver invocation.

    mass must be the full mass matrix of this very solved state. physical is
    the existing same-solve raw physical sample. Their provenance is not
    established here. asarray must preserve values/dtypes, including efc_type.
    """
    return dict(trace={**{k: asarray(getattr(solved, k)) for k in FIELDS},
                       'pre_qpos': solved.qpos, 'pre_qvel': solved.qvel,
                       'post_qpos': post.qpos, 'post_qvel': post.qvel},
                input_qpos=pre.qpos, input_qvel=pre.qvel, mass=mass,
                physical=physical)


def read_attribution(packet, auxiliary, *, constraint_rows, lineage=None):
    """Independent host reader of captured binary arrays, not a native seal.

    Mass matrix and physical arrays are supplied evidence, not certified model
    identity. Residuals describe the supplied solver state, not safety gates.
    """
    r = read_solver_witness(packet, constraint_rows=constraint_rows, lineage=lineage)
    need(type(auxiliary) is dict and set(auxiliary) == {'input_qpos', 'input_qvel', 'mass', 'physical'}, 'aux inventory')
    t = packet['trace']
    for key, dim in (('qpos', 36), ('qvel', 35)):
        x = array(auxiliary['input_'+key], (STEPS, dim), 'input '+key)
        need(same(x[0], packet['start_'+key]), 'input start '+key)
        need(same(x[1:], t['post_'+key][:-1]), 'input lineage '+key)
        # Do not silently normalize quaternion or tolerate signed-zero changes.
        # Actual installed forward representation must be qualified separately.
        if lineage is None:
            need(same(x, t['pre_'+key]), 'forward representation '+key)
        else:
            need(same(x, lineage['input_'+key]), 'aux lineage identity '+key)
    mass = array(auxiliary['mass'], (STEPS, 35, 35), 'mass')
    p = auxiliary['physical']
    need(type(p) is dict and {'qpos', 'qvel', 'ctrl', 'actuator_force', 'joint_applied_force', 'requested_force', 'transmission_force'} <= set(p), 'physical inventory')
    for k, ref in (('qpos', t['pre_qpos'][:, 7:]), ('qvel', t['pre_qvel'][:, 6:]),
                   ('ctrl', t['ctrl']), ('actuator_force', t['actuator_force']),
                   ('joint_applied_force', t['qfrc_actuator'][:, 6:])):
        need(same(array(p[k], (STEPS, 29), k), ref), 'physical identity '+k)
    for k in ('requested_force', 'transmission_force'):
        array(p[k], (STEPS, 29), k)
    m = mass.astype(np.float64)
    need(np.array_equal(m, m.transpose(0, 2, 1)), 'mass symmetry')
    try:
        np.linalg.cholesky(m)
    except np.linalg.LinAlgError as e:
        raise ValueError('R4 mass not positive definite') from e
    a, smooth, fs, fc = (t[k].astype(np.float64) for k in ('qacc', 'qacc_smooth', 'qfrc_smooth', 'qfrc_constraint'))
    mv = lambda x: np.einsum('kij,kj->ki', m, x)
    total = mv(a)-fs-fc
    free = mv(smooth)-fs
    correction = mv(a-smooth)-fc
    # Off-diagonal inertia is a coupling diagnostic, not causal attribution.
    coupled = mv(a)-np.diagonal(m, axis1=1, axis2=2)*a
    need(all(np.isfinite(x).all() for x in (total, free, correction, coupled)), 'mass residual finite')
    r.update(total_dynamics_residual=total, smooth_dynamics_residual=free,
             constraint_acceleration_residual=correction, offdiagonal_inertia=coupled,
             mass_model_binding_verified=False, contact_topology_verified=False,
             installed_integrator_verified=False, operation_ledger_verified=False,
             warning_origin_verified=False, scientific_acceptance=False)
    return r


def select_prefixes(rows, joint_ranges, gain, force_ranges):
    """Deterministic offline selection from exact, previously verified R15 rows.

    Only the initial episode of each lane is eligible. A selected terminal
    control may be replayed up to its terminal state, never through AutoReset.
    Returns a plan, not authority or a claim that restored replay will match.
    """
    need(type(rows) is list and len(rows)==512, 'historical coverage')
    def f32_json(np,x,shape):
        raw=np.asarray(x); need(raw.shape==shape and raw.dtype.kind in "fiu" and np.isfinite(raw).all(),"historical numeric shape")
        with np.errstate(over="raise",invalid="raise"):
            out=raw.astype(np.float32)
        need(np.isfinite(out).all() and np.array_equal(raw.astype(np.float64),out.astype(np.float64)),"historical FP32 representation")
        return out
    j=np.asarray(joint_ranges,np.float32); g=np.asarray(gain,np.float64); f=np.asarray(force_ranges,np.float64)
    need(j.shape==f.shape==(29,2) and g.shape==(29,) and all(np.isfinite(x).all() for x in (j,g,f))
         and np.all(j[:,0]<j[:,1]) and np.all(f[:,0]<f[:,1]) and np.all(g>0), 'model ranges')
    candidates=[]; closed=set()
    for n,row in enumerate(rows):
        lane,tick=divmod(n,32)
        need((row['lane'],row['index'])==(lane,tick),'row order')
        ex=row['extras']; need(type(ex['lf0_closed']) is bool,'closure type')
        if lane in closed:continue
        need(ex['lf0_episode']==0 and ex['lf0_tick']==tick,'initial episode lineage')
        tr=ex['lf0_substeps']['trace']; end=ex['lf0_physical']
        q=np.concatenate((f32_json(np,tr['qpos'],(10,29)),f32_json(np,end['qpos'],(29,))[None]))
        v=np.concatenate((f32_json(np,tr['qvel'],(10,29)),f32_json(np,end['qvel'],(29,))[None]))
        target=f32_json(np,ex['lf0_target'],(29,))
        outside=(q<j[:,0])|(q>j[:,1]); demand=g*(target-q[:-1].astype(np.float64))
        peak=float(np.max(np.abs(np.diff(v.astype(np.float64),axis=0))))
        hidden=int((~outside[0]&~outside[-1]&outside[1:-1].any(axis=0)).sum())
        excess=int(((demand<f[:,0])|(demand>f[:,1])).sum())
        candidates.append(dict(lane=lane,tick=tick,max_abs_dv=peak,hidden=hidden,force_excess=excess,
                               any_outside=bool(outside.any()),closed=ex['lf0_closed']))
        if ex['lf0_closed']:closed.add(lane)
    need(bool(candidates),'no eligible controls')
    picks={}
    def choose(name, subset, key):
        picks[name]=min(subset,key=lambda r:(key(r),r['lane'],r['tick'])) if subset else None
    choose('peak_velocity_increment',candidates,lambda r:-r['max_abs_dv'])
    choose('hidden_range_violation',[r for r in candidates if r['hidden']],lambda r:-r['hidden'])
    choose('force_demand_excess',[r for r in candidates if r['force_excess']],lambda r:-r['force_excess'])
    choose('quiet_reference',[r for r in candidates if not r['any_outside'] and not r['force_excess'] and not r['closed']],lambda r:r['max_abs_dv'])
    prefixes={}
    for r in picks.values():
        if r is not None:prefixes[r['lane']]=max(prefixes.get(r['lane'],0),r['tick']+1)
    count=sum(prefixes.values()); need(len(prefixes)<=4 and 0<count<=128,'prefix budget')
    return dict(schema='LF1_R4_HELD_PREFIX_PLAN_1',eligible_controls=len(candidates),picks=picks,
                prefixes=[dict(lane=k,controls=v) for k,v in sorted(prefixes.items())],
                proposed_control_cap=count,proposed_integration_cap=10*count,
                proposed_forward_cap=11*count,proposed_reset_cap=0,proposed_actor_cap=0,
                native_authorized=False,fit_authorized=False,ppo_sgd_authorized=False,
                runtime_authorized=False,production_authorized=False)


def historical_plan(root,archive=None):
    """Read exact historical receipts and rows; no native import or restoration."""
    import json, os
    from pathlib import Path
    from .lf1_r4_r15_raw_research import source_reader, PRODUCER_SHA, SOURCE, CAP, SNAPCAP, CONTRACT_SHA
    from .lf1_r3_archive import sha, safe_path
    from .lf1_r4_candidate import model_arrays
    root=Path(root).resolve()
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'offline only')
    need(sha(safe_path(root,'docs/research_rules/LF0_NATIVE_CONTRACT.json').read_bytes())==CONTRACT_SHA,'frozen contract')
    with source_reader(root,archive) as get:
        prod=get('producer.json',CAP);need(sha(prod)==PRODUCER_SHA,'historical producer')
        p=json.loads(prod); need(p['optimizer_updates']==p['committed_training_transitions']==0,'historical zero SGD')
        def artifact(name,cap):
            receipt=p['artifacts'][name];size=receipt['bytes']
            need(type(size) is int and 0<size<=cap,'artifact cap')
            raw=get(name,size);need(dict(bytes=len(raw),sha256=sha(raw))==receipt,'artifact identity '+name)
            return raw
        model=json.loads(artifact('model.json',CAP));_,g,j,_,f,_,_=model_arrays(np,model)
        rows=json.loads(artifact('N4_rollout.json',CAP))
        # Bind the fullstate/behavior inputs for later replay, without decoding
        # or constructing any simulator state here.
        for name,cap in (('N4_initial.leaf',SNAPCAP),('N4_behavior.leaf',CAP)):
            artifact(name,cap)
        result=select_prefixes(rows,j,g,f)
        result.update(historical_source=SOURCE,producer_sha256=PRODUCER_SHA,
                      artifacts={k:p['artifacts'][k] for k in ('model.json','N4_rollout.json','N4_initial.leaf','N4_behavior.leaf')},
                      exact_replay_verified=False,fullstate_restored=False,diagnostic_only=True)
        return result
