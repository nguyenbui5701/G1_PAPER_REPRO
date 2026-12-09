"""Machine-readable LF0 proposal; no numerical or runtime approval."""
from .qualification_reader import proposed_budget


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
                unresolved=['native_reset_feasibility','native_contact_and_same_state_parity',
                            'actual_float32_logprob_and_action_tolerances','gait_slip_transfer_smoothness_thresholds',
                            'retention_drift_and_stagnation','DR_ranges_and_caps','native_admission_caps',
                            'GPU_peak_time_and_fullstate_storage','independent_actual_evidence_reader','native_euler_substep_parity_and_force_demand_semantics',
                            'GAE_native_reference_tolerance_and_audit_lane_budget',
                            'owner_numerical_approval','distinct_runtime_GO'])
