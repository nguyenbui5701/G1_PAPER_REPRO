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
    """Prospective matched contract only; does not authorize either arm."""
    return dict(id='H4-IARL-V1-UH-PPO',parent_sha256=c.PARENT_SHA,
        parent_kind='M30_TYPED_FULLSTATE_RESET_EDGE',seed=1,
        shape=list(c.SHAPE),rollouts=[5,5,5,4,5,5,5,4],
        per_arm=dict(training=9961472,optimizer=1520,evaluation=4000,
                     train_reset_lanes=32768,eval_reset_lanes=4),
        arms=dict(ctrl=dict(reward='V1',output='m463_runs/m470_h4_iarl_v1_uh_ctrl'),
                  cand=dict(reward='V1_H_BUDGET',output='m463_runs/m470_h4_iarl_v1_uh_h_budget')),
        h=dict(episode_budget=.04,advance=.01,strict_ticks=10),u='UNCHANGED_V1',
        initial=dict(steps=25690112,adam=3920,normalizer=426770432),
        final=dict(steps=35651584,adam=5440,normalizer=436731904),
        arm_order=['ctrl','cand'],regression_tests=14,
        resources=dict(gpu_total_mib=12288,gpu_peak_fraction_max=.95,watchdog_seconds_per_arm=7200,
            regression_watchdog_seconds=3600,output_cap_per_arm=512*1024**2,
            log_cap_per_arm=16*1024**2,disk_reserve=2*1024**3),
        runtime_authorized=False,promotion_authorized=False)
