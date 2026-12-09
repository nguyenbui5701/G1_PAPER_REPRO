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
