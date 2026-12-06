"""Held admission and read-only parent/ledger interfaces. No runnable worker."""
from . import config as c

def constructor_admission(environment,config):
    raise RuntimeError('IARL_V1_RUNTIME_HELD')

def parent_evidence(root):
    from m463_push_ppo_train import ptr_clear_lat_parent_evidence
    return ptr_clear_lat_parent_evidence(root)

def verify_typed_payload(*args,**kwargs):
    from m463_push_ppo_train import ptr_clear_lat_verify_typed_payload
    return ptr_clear_lat_verify_typed_payload(*args,**kwargs)

def project_state(state,jax,np,*,reset=False):
    """Preserve the old exact projection; no runtime dispatch."""
    from .state import fields_init
    from m463_push_ppo_train import ptr_clear_project_state
    schema=fields_init(np);info=dict(state.info)
    if {k for k in info if k.startswith(c.PREFIX)}!=set(schema):
        raise RuntimeError('IARL_STATE_KEYS')
    for k,v in schema.items():
        q=info.pop(k)
        if q.shape!=(1,8192)+v.shape or np.dtype(q.dtype)!=v.dtype:
            raise RuntimeError('IARL_STATE_SCHEMA '+k)
        if reset and not np.all(np.asarray(jax.device_get(q))==v):
            raise RuntimeError('IARL_STATE_RESET '+k)
    return ptr_clear_project_state(state.replace(info=info),jax,np,reset=reset)

def exposure(rows,epochs):
    """Host-side new exposure floors, alongside immutable M30 checker.
    Runtime callback/receipt integration remains held for separate review."""
    from m463_push_ppo_train import ptr_clear_read_ledgers
    report=ptr_clear_read_ledgers(rows,epochs)
    import math
    ledgers=[r['iarl'] for r in rows]
    keys=set(ledgers[0])
    if any(set(z)!=keys or any(type(v) not in (int,float) or not math.isfinite(v) for v in z.values()) for z in ledgers):
        raise RuntimeError('IARL_LEDGER_SCHEMA')
    sums=lambda a:{k:sum(z[k] for z in a) for k in keys}
    pending=0
    for idx,z in enumerate(ledgers):
        cap=(5,5,5,4)[idx%4]*262144
        if z['iarl_committed']!=(5,5,5,4)[idx%4] or z['iarl_rejected']!=0 or z['iarl_bad']!=0 or z['iarl_forbidden']!=0:
            raise RuntimeError('IARL_LEDGER_BATCH')
        if any(v!=int(v) or not 0<=v<=cap for k,v in z.items() if not k.endswith('_sum') and k!='iarl_pending_delta'):
            raise RuntimeError('IARL_LEDGER_COUNT')
        before=rows[idx]['iarl_before'];after=rows[idx]['iarl_after']
        if type(before) is not int or type(after) is not int or not 0<=after<=8192 or before!=pending or z['iarl_open']-z['iarl_close']!=z['iarl_pending_delta'] or after-before!=z['iarl_pending_delta']:
            raise RuntimeError('IARL_LEDGER_CARRY')
        pending=after
        if idx%4==3:
            if epochs[idx//4]['iarl_closed']!=pending:raise RuntimeError('IARL_LEDGER_EPOCH_RESET')
            pending=0
        if sum(z[f'iarl_eligible_motion_{m}_kind_{k}'] for m in range(6) for k in (1,2))!=z['iarl_eligible'] or sum(z[f'iarl_net_motion_{m}_kind_{k}'] for m in range(6) for k in (1,2))!=z['iarl_net']:
            raise RuntimeError('IARL_LEDGER_PARTITION')
        if any(sum(z[f'iarl_{name}_{j}'] for j in ids)!=z['iarl_eligible'] for name,ids in (('side',range(1,7)),('mode',range(4)),('risk',range(4)))):
            raise RuntimeError('IARL_LEDGER_RISK_PARTITION')
        marg=sum(z['iarl_'+k+'_marginal_sum'] for k in c.COMPONENTS)
        if abs(marg-z['iarl_delta_sum'])>1e-5*(1+sum(abs(z['iarl_'+k+'_marginal_sum']) for k in c.COMPONENTS)):
            raise RuntimeError('IARL_LEDGER_REWARD')
    total=sums(ledgers);halves=[sums(ledgers[:4]),sums(ledgers[4:])]
    checks=report['checks']
    checks['iarl_nominal_floor']=report['totals']['broad']['m463_h4_class_0_steps_per_rollout']>=1977625
    checks['iarl_eligible_total']=total['iarl_eligible']>=10000
    checks['iarl_forbidden_zero']=total['iarl_forbidden']==total['iarl_bad']==0
    for j,h in enumerate(halves,1):
        checks[f'iarl_eligible_half_{j}']=h['iarl_eligible']>=1000
        for k in ('net','stability_pos','stability_neg','stability_desired_pos','stability_desired_neg',
                  'priority_neg','positive_transfer','completion_credit','tail_0_2_50','tail_3_1_50'):
            checks[f'iarl_{k}_half_{j}']=h['iarl_'+k]>0
    for m in (0,3):
        for k in (1,2):checks[f'iarl_net_{m}_{k}']=total[f'iarl_net_motion_{m}_kind_{k}']>0
    report.update(iarl=total,iarl_halves=halves,decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE')
    return report


def extension_project_state(state,jax,np,*,reset=False):
    """Strip only validated successor fields before the unchanged V1 projection."""
    from .reward_extension import binding_fields,EXT_PREFIX
    from .state import exact
    schema=binding_fields(np);info=dict(state.info)
    if {k for k in info if k.startswith(EXT_PREFIX)}!=set(schema):
        raise RuntimeError('EXT_STATE_KEYS')
    for k,v in schema.items():
        q=info.pop(k)
        if q.shape!=(1,c.SHAPE[0])+v.shape or np.dtype(q.dtype)!=v.dtype:
            raise RuntimeError('EXT_STATE_SCHEMA '+k)
        if reset and not np.all(exact(np,np.asarray(jax.device_get(q)),v)):
            raise RuntimeError('EXT_STATE_RESET '+k)
    return project_state(state.replace(info=info),jax,np,reset=reset)


def uhp_project_state(state,jax,np,*,reset=False):
    """Validate candidate state independently before the original V1 projection."""
    from .reward import uhp_fields
    from .state import exact
    schema=uhp_fields(np);info=dict(state.info)
    if {k for k in info if k.startswith('uhp_')}!=set(schema):
        raise RuntimeError('UHP_STATE_KEYS')
    for k,v in schema.items():
        q=info.pop(k)
        if q.shape!=(1,c.SHAPE[0])+v.shape or np.dtype(q.dtype)!=v.dtype:
            raise RuntimeError('UHP_STATE_SCHEMA '+k)
        if reset and not np.all(exact(np,np.asarray(jax.device_get(q)),v)):
            raise RuntimeError('UHP_STATE_RESET '+k)
    return project_state(state.replace(info=info),jax,np,reset=reset)


def uhp_matched_contract():
    """Held single candidate; historical M37 is reference, not a runnable arm."""
    return dict(id='H4-IARL-V1-UH-PPO-R1',parent_sha256=c.PARENT_SHA,
        parent_kind='M30_TYPED_FULLSTATE_RESET_EDGE',seed=1,
        shape=list(c.SHAPE),rollouts=[5,5,5,4,5,5,5,4],
        per_arm=dict(training=9961472,optimizer=1520,evaluation=4000,
                     train_reset_lanes=32768,eval_reset_lanes=4),
        arms=dict(cand=dict(reward='V1_H_BUDGET',output='m463_runs/m470_h4_iarl_v1_uh_h_budget_r1')),
        historical_control=dict(id='H4-M37-R3-R2/R4',source_ref='61c1ac12916274d65b0cac5b4f74b1f8e592aa07',
            parent_sha256=c.PARENT_SHA,seed=1,training=9961472,optimizer=1520,unrolls=38,
            exposure_pass=63,exposure_total=64,scientific_pass=10,scientific_total=14,
            completion_credit=[1,0],training_status='TECHNICAL_PASS',
            exposure_status='EXPOSURE_INCONCLUSIVE',scientific_status='SCIENTIFIC_NO_GO',
            report_sha256='04077ab7a1aaf0c29bad2e6c250aeda8e3c0975bbfcace458f788c96c1107d5e',
            terminal_sha256='528019b02197cf9981078c7eff17de22e695f8d6992293197b9d15a97dd7dd0d',
            outer_log_sha256='52a260612d201570354b6b6888c9d85b0309d52e4269d3d03884d9a91e5d2ed3',
            outer_receipt_sha256='fe61e9923e5a7322db094626d773fdadbd316e2690c03d0617c18f8d2ed155c5',
            config_sha256='7738ff7ed8de3a81f87b174e4eb54cf0fc464b57973e746822e2412aab8dba73',
            reward_sha256='2ac67aba153b46c8d63df1e6ea249073c244c67aab59b217827e69ed192d2aa3',
            dependencies_sha256='89887eaa935a82dfa1d392338332e9fb91a280c1aef09317320df26cb8a8fc47',
            reference_kind='HISTORICAL_MATCHED_CONFIGURATION_NOT_FRESH_REPLICATION'),
        evaluation_contract=dict(
            evaluator='m463_gate3_cp_eval.py:ptr_clear_lat_dev_decision',
            evaluator_git_blob='3ddedd2e87b84246811149c53a9b6f28c84cc05e',
            historical_report_sha256='f952d09bec7211ff8b75163d9bbfd72142ae5e90e3d70930d427e3e3722abde9',
            historical_decision_sha256='3ccff22732f98ffd55649879b83829b0f828e18330e6717153fd903512e79bcc',
            historical_terminal_sha256='c197213fb7cbaa7d8a6ac285692032519d7aac0cbd8dd50f90325f504f0fbe59',
            seeds=[7331,7357,7601,7613],profiles=['stand','forward_fast','turn_left'],
            directions=['left','right'],push_step=300,push_magnitude_mps=.50,
            second_push_step=335,second_push_magnitude_mps=.35,max_steps=1000,dt=.02,
            groups=12,logical=60,physical_max=44808,reset_lanes=12,optimizer_updates=0,
            deterministic_actor=True,domain_randomization=False,random_source_push=False,
            historical_counts=dict(survival=56,recovery5=44,forward_double=8,
                stand_double_survival=6,stand_double_recovery5=6),
            frozen_gates=['official','nominal','stand_double','survival','recovery5',
                'forward_double','no_r12_case_loss','no_moving_loss','r12_hard','standing_windows',
                'lat_survival','lat_recovery5','no_clear_case_loss','clear_standing_windows'],
            historical_failed=['official','stand_double','r12_hard','lat_survival'],
            comparison='SAME_CASE_DEV_DESCRIPTIVE_NOT_INDEPENDENT_HOLDOUT',
            evaluation_authorized=False,promotion_authorized=False),
        h=dict(episode_budget=.04,advance=.01,strict_ticks=10),u='UNCHANGED_V1',
        initial=dict(steps=25690112,adam=3920,normalizer=426770432),
        final=dict(steps=35651584,adam=5440,normalizer=436731904),
        arm_order=['cand'],regression_tests=16,
        resources=dict(gpu_total_mib=12288,gpu_peak_fraction_max=.95,watchdog_seconds_per_arm=7200,
            regression_watchdog_seconds=3600,output_cap_per_arm=512*1024**2,
            log_cap_per_arm=16*1024**2,disk_reserve=2*1024**3),
        runtime_authorized=False,promotion_authorized=False)
