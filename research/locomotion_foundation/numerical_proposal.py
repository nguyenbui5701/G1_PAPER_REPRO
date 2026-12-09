"""Machine-readable LF0 proposal; no numerical or runtime approval."""
from .qualification_reader import proposed_budget


def rollout_qualification_caps(lanes,unroll,*,raw_trace):
    """Worst-case logical counts for ONE fresh audit; not a launch authority.

    Counts assume every control tick can close each lane, no retry. Actual
    kernel launches, compile work, CPU references and parity reruns are
    separate; caller must account for them in the final contract.
    """
    from .learning_contract import rollout_shape,evidence_mode
    rollout_shape(lanes,unroll,qualification_only=True)
    evidence_mode(True,raw_trace)
    if raw_trace and lanes*unroll>512:
        raise ValueError('raw qualification trace exceeds proposed shape bound')
    transitions=lanes*unroll
    resets=lanes+transitions
    # 10 solver forwards + 1 post-integration observation forward per tick,
    # plus 1 init forward per initial or fresh reset.
    return dict(lanes=lanes,unroll=unroll,raw_trace=raw_trace,
                control_transitions=transitions,reset_cap=resets,
                integration_cap=10*transitions,forward_cap=11*transitions+resets,
                optimizer_updates=0,committed_training_transitions=0,
                numerical_approved=False,runtime_authorized=False)


def proposal():
    stages=[('LF1',0),('LF2',0),('LF2',1),('LF2',2),('LF3',2)]
    return dict(schema='LF0_HELD_PROPOSAL_1',status='HOLD',numerical_approved=False,
                runtime_authorized=False,actual_next=None,
                physics=dict(ctrl_dt=.02,sim_dt=.002,action_repeat=1,episode_length=1000,
                             scheduled_push=False,dr='OFF_PRIMARY',restricted_joint_range=False),
                training=dict(lanes=8192,unroll=32,rollouts_per_block=38,batch=1024,minibatches=8,
                              updates_per_batch=5,train_cap=398458880,actor=[512,256,64],critic=[256]*4,
                              gamma=.98,gae_lambda=.95,lr=.0001,entropy=0.,clip=.2,
                              reward_scaling=.1,grad_norm=1.,normalize_obs=True,normalize_advantage=True),
                screening=dict(seeds_per_cell=32,horizon=500,warmup=100,window=10,
                               steady_quality_windows=36,steady_windows=40,
                               transition_quality_windows_proposed=9,transition_windows_per_hold=10,
                               complete_min=31,quality_min=29,mirror_gap_proposed=.05,
                               min_consecutive_rounds=2,tilt_deg=15,loaded_bw=.05),
                budgets=[dict(stage=s,tier=t,**proposed_budget(s,t)) for s,t in stages],
                native_rollout_proposals=[rollout_qualification_caps(16,32,raw_trace=True),
                                          rollout_qualification_caps(8192,32,raw_trace=False)],
                integrated_native_proposal=integrated_native_caps(),
                lifecycle_fixtures=lifecycle_fixtures(),
                scientific_limits=scientific_limits_proposal(),
                native_rollout_note='Separate single fresh read-only audits; full-shape uses compact evidence, not SGD. Scripted reset/contact/CPU-MJX parity budgets additional and HELD.',
                unresolved=['native_reset_feasibility','native_contact_and_same_state_parity',
                            'actual_float32_logprob_and_action_tolerances','gait_slip_transfer_smoothness_thresholds',
                            'retention_drift_and_stagnation','DR_ranges_and_caps','native_admission_caps',
                            'GPU_peak_time_and_fullstate_storage','independent_actual_evidence_reader','native_euler_substep_parity_and_force_demand_semantics',
                            'GAE_native_reference_tolerance_and_audit_lane_budget',
                            'owner_numerical_approval','distinct_runtime_GO'])


def integrated_native_caps():
    """Exact N1–N5 proposal arithmetic, not a numerical or runtime approval.

    N3 uses metadata-only scripted fixtures, including injected terminal if
    needed; no extra physical terminal construction or unbudgeted replay.
    """
    phases=[
        dict(phase='N1',control_transitions=0,reset_cap=8,cpu_forward_cap=8),
        dict(phase='N2',control_transitions=16,reset_cap=0,cpu_forward_cap=0),
        dict(phase='N3',control_transitions=12,reset_cap=24,cpu_forward_cap=0),
        dict(phase='N4',control_transitions=512,reset_cap=528,cpu_forward_cap=0),
        dict(phase='N5',control_transitions=262144,reset_cap=270336,cpu_forward_cap=0)]
    for row in phases:
        n=row['control_transitions']
        row.update(integration_cap=10*n,forward_cap=11*n+row['reset_cap'])
    keys=('control_transitions','reset_cap','cpu_forward_cap','integration_cap','forward_cap')
    return dict(phases=phases,totals={k:sum(r[k] for r in phases) for k in keys},
                optimizer_updates=0,committed_training_transitions=0,
                numerical_approved=False,runtime_authorized=False)


def lifecycle_fixtures():
    """Prospective metadata fixture IDs, not seeds or physical outcomes."""
    rows=[dict(id='assignment_'+str(t),assignment_tick=t,episode_step=t,
               terminal_injected=False) for t in (99,100,124,125,299,300,324,325)]
    rows.extend([dict(id='refresh_499',assignment_tick=499,episode_step=499,terminal_injected=False),
                 dict(id='terminal_499',assignment_tick=499,episode_step=499,terminal_injected=True),
                 dict(id='timeout_999',assignment_tick=499,episode_step=999,terminal_injected=False),
                 dict(id='ordinary',assignment_tick=17,episode_step=17,terminal_injected=False)])
    return tuple(rows)


# Exact historical source references, not active authorization.
HISTORICAL_ROOT_HEAD='6154ec35fd6ac4120c7166ebd452a81d868d3969'
HISTORICAL_ROOT_BLOB='db6abdd916289ca4599798a1cbcf6d97ca06394a'
HISTORICAL_MARKER=b'H4IARL_V1_SCPHC_R4B5_GO: '
B5_SEED_SOURCE_BLOB='791dc358ff9cf1036fc7a3fae4ac26c2f7018401'
MTR_SEED_SOURCE_BLOB='86ff92cdf06b3fd397ac871aa44c8c888a8b0b1e'


def historical_seed_floor(root_bytes,b5_bytes,mtr_bytes):
    """Rebuild minimum exclusion from exact historical source bytes.

    Caller reads these through git show at the named historical commit or
    exact blob. Never activate or reuse the old marker. Later/local manifests
    remain mandatory; a minimum floor is NOT a complete admission registry.
    """
    import ast,hashlib,json
    def pin(raw,expected):
        if type(raw) is not bytes or hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=expected:
            raise ValueError('historical seed source identity')
    pin(root_bytes,HISTORICAL_ROOT_BLOB)
    pin(b5_bytes,B5_SEED_SOURCE_BLOB)
    pin(mtr_bytes,MTR_SEED_SOURCE_BLOB)
    lines=[l for l in root_bytes.splitlines() if l.startswith(HISTORICAL_MARKER)]
    if len(lines)!=1:
        raise ValueError('historical marker inventory')
    marker=json.loads(lines[0][len(HISTORICAL_MARKER):])
    def seeds(values,count):
        if type(values) not in (tuple,list) or len(values)!=count or len(set(values))!=count or any(type(x) is not int or not 0<=x<2**32 for x in values):
            raise ValueError('historical seed inventory')
        return set(values)
    old=marker['excluded_seeds']
    if marker['registry_authority']!='OWNER_APPROVED_COMPLETE_DIAGNOSTIC_EXCLUSION' or old!=sorted(old):
        raise ValueError('historical registry authority')
    prior=seeds(old,149)
    def constant(raw,name,n):
        matches=[node.value for node in ast.parse(raw).body if isinstance(node,ast.Assign)
                 and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name]
        if len(matches)!=1: raise ValueError('seed constant '+name)
        return seeds(ast.literal_eval(matches[0]),n)
    extra=constant(b5_bytes,'SEEDS',2)|constant(mtr_bytes,'CAL',4)|constant(mtr_bytes,'VAL',4)
    if len(extra)!=10 or prior&extra:
        raise ValueError('historical exclusion overlap')
    exclusion=sorted(prior|extra)
    digest=hashlib.sha256(json.dumps(exclusion,separators=(',',':')).encode()).hexdigest()
    return dict(excluded_seeds=exclusion,count=len(exclusion),sha256=digest,
                complete=False,runtime_authorized=False)


def validate_seed_candidate(root_bytes,b5_bytes,mtr_bytes,additional_sources,candidates,*,expected_sources):
    """Prospective manifest composition; historical floor independently rebuilt.

    additional_sources maps each prospectively required source ID to canonical
    JSON bytes containing a seeds list. expected_sources is the separately
    frozen complete source-ID -> SHA256 inventory. Empty is HELD.
    """
    import hashlib,json
    floor=historical_seed_floor(root_bytes,b5_bytes,mtr_bytes)
    def checked(values):
        if type(values) is not list or not values or any(type(v) is not int or not 0<=v<2**32 for v in values) or len(set(values))!=len(values):
            raise ValueError('seed list')
        return set(values)
    excluded=checked(floor['excluded_seeds'])
    if len(excluded)!=159:
        raise ValueError('historical floor receipt')
    if type(expected_sources) is not dict or not expected_sources or set(expected_sources)!=set(additional_sources):
        raise ValueError('additional source inventory held')
    for name,raw in additional_sources.items():
        if type(raw) is not bytes or hashlib.sha256(raw).hexdigest()!=expected_sources[name]:
            raise ValueError('additional seed manifest digest')
        doc=json.loads(raw)
        if type(doc) is not dict or set(doc)!={'seeds'} or json.dumps(doc,sort_keys=True,separators=(',',':')).encode()!=raw:
            raise ValueError('canonical additional seed manifest')
        excluded.update(checked(doc['seeds']))
    fresh=checked(candidates)
    if fresh&excluded:
        raise ValueError('candidate seed collision')
    return dict(excluded_count=len(excluded),candidate_count=len(fresh),
                excluded_sha256=hashlib.sha256(json.dumps(sorted(excluded),separators=(',',':')).encode()).hexdigest(),
                candidate_sha256=hashlib.sha256(json.dumps(candidates,separators=(',',':')).encode()).hexdigest(),
                disjoint=True,complete_registry_approved=False,runtime_authorized=False)


def check_phase_counts(phase,actual):
    """Reject overrun/misaccounting for a completed phase; not a live watchdog.

    Counts must come from independently checked persisted event evidence.
    A partial STOP receipt is separate and never accepted by this function.
    """
    table={r['phase']:r for r in integrated_native_caps()['phases']}
    if phase not in table: raise ValueError('native phase')
    cap=table[phase]
    keys={'control_transitions','resets','cpu_forwards','integrations','forwards','optimizer_updates','committed_training_transitions'}
    if type(actual) is not dict or set(actual)!=keys or any(type(v) is not int or v<0 for v in actual.values()):
        raise ValueError('native phase counter schema')
    n=actual['control_transitions']
    if (n!=cap['control_transitions'] or actual['resets']>cap['reset_cap']
        or actual['cpu_forwards']!=cap['cpu_forward_cap'] or actual['integrations']!=10*n
        or actual['forwards']!=11*n+actual['resets']
        or actual['optimizer_updates'] or actual['committed_training_transitions']):
        raise ValueError('native phase count contract')
    initial={'N1':8,'N2':0,'N3':12,'N4':16,'N5':8192}[phase]
    if actual['resets']<initial:
        raise ValueError('missing initial reset')
    return dict(phase=phase,count_schema_pass=True,numerical_approved=False,runtime_authorized=False)


# Known tracked manifests; every future contract must also enumerate applicable
# Owner-local/later run manifests. This inventory is a lower bound, not proof
# that all local runs are known. Fields explicitly selected, never scan every int.
TRACKED_SEED_FIELDS={
    'm426_401m_heldout_det_stoch_32seeds.json':('seeds',),
    'm427_401m_dr_vs_nominal_32seeds.json':('seeds',),
    'm432_new_holdout/m432_seed0_vs_seed1_new32.json':('new_heldout_seeds','prior_m431_seeds'),
    'm449_b1_374m_diagnostic_6seeds.json':('seeds',),
    'm449_b1_det_stoch_32seeds.json':('seeds',),
    'm450_b1_push_off_6seeds.json':('seeds',),
}


def extract_seed_manifest(raw,selectors):
    """Normalize seeds only after parsing explicitly pinned raw source fields."""
    import json
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate raw seed JSON key')
            d[k]=v
        return d
    data=json.loads(raw,object_pairs_hook=pairs)
    seeds=set()
    for path in selectors:
        node=data
        for k in path:
            if type(k) is str and type(node) is dict and k in node:node=node[k]
            elif type(k) is int and type(node) is list and 0<=k<len(node):node=node[k]
            else:raise ValueError('seed selector path')
        seq=node if type(node) is list else [node]
        if not seq or any(type(s) is not int or not 0<=s<2**32 for s in seq):
            raise ValueError('raw seed value')
        seeds.update(seq)
    if not seeds:raise ValueError('empty seed source')
    return json.dumps({'seeds':sorted(seeds)},sort_keys=True,separators=(',',':')).encode()


def scientific_limits_proposal():
    """Separate LF1–LF3 prospective screening limits, NOT native LF0 criteria.

    Explicit unresolved values prevent threshold selection from native results
    or from the same later screening set. Never grant progression.
    """
    gait=dict(max_no_support_ticks=None,max_slip_distance_per_foot_m=None,
              max_target_rate_rad_s=None,min_touchdowns_per_foot=None,
              min_single_support_ticks=None,min_double_support_ticks=None)
    return dict(stand=dict(gait,min_touchdowns_per_foot=0,min_single_support_ticks=0),
                motion=gait,retention_max_quality_drop_count=None,
                retention_max_gait_drop_count=None,stagnation_min_quality_gain_count=None,
                sustained_tracking_window=10,max_settle_ticks=None,
                min_gait_quality_trials=29,min_complete_trials=31,
                min_consecutive_rounds=2,numerical_approved=False,actual_next=None)
