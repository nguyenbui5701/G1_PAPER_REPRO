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
