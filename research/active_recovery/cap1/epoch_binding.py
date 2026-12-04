"""Held CAP1 host epoch boundary; no native constructor or dispatch authority."""
import numpy as np
import jax
import jax.numpy as jnp

from .adapters import FIELDS, attach_training_lanes, lane_integrity


def legacy_state(state):
    """Give frozen LC audits their original info schema, never change physics."""
    info = dict(state.info)
    present = {k for k in info if k.startswith('cap1_')}
    if present != set(FIELDS) or state.done.shape != (1,8192):
        raise ValueError('CAP1_LEGACY_VIEW_SCHEMA')
    for k in FIELDS:
        shape = (1,8192,6) if k == 'cap1_tiers' else (1,8192)
        if info[k].shape != shape:
            raise ValueError('CAP1_LEGACY_VIEW_SHAPE '+k)
        info.pop(k)
    return state.replace(info=info)


def legacy_carry(carry):
    if len(carry) != 4:
        raise ValueError('CAP1_HOST_CARRY')
    return carry[0],legacy_state(carry[1]),carry[2]


def legacy_metrics(metrics):
    return {k:v for k,v in metrics.items() if not k.startswith('cap1_')}


def enter_epoch(state, sidecar, guard):
    """Attach lanes after the original native reset, never on eval resets.

    The independent host guard must validate the first half and protected
    schedule. False means remain L1; a missing/malformed guard is a STOP.
    No scheduler calls, optimizer updates, RNG draws or checkpoint I/O here.
    """
    from .rollout_binding import epoch2_tiers
    n = int(np.asarray(jax.device_get(sidecar.rollouts)))
    started = int(np.asarray(jax.device_get(sidecar.epoch_started)))
    if n not in (0,19) or started != n//19:
        raise ValueError('CAP1_EPOCH_ONCE')
    if state.done.shape != (1,8192) or any(k.startswith('cap1_') for k in state.info):
        raise ValueError('CAP1_OUTER_RESET_SCHEMA')
    if not callable(guard):
        raise ValueError('CAP1_EPOCH_GUARD_MISSING')
    epoch = n//19+1
    report = None
    if epoch == 2:
        verified = guard(sidecar.first_epoch)
        if type(verified) is not bool:
            raise ValueError('CAP1_EPOCH_GUARD_RESULT')
        sidecar, report = epoch2_tiers(sidecar,verified)
        if not all(bool(np.asarray(jax.device_get(report[k]))) for k in ('closed','conserved')):
            raise ValueError('CAP1_EPOCH_CENSUS_INVALID')
    tiers = tuple(int(x) for x in np.asarray(jax.device_get(sidecar.tiers)))
    state = jax.vmap(lambda s:attach_training_lanes(jnp,s,epoch,tiers))(state)
    ok = jax.vmap(lambda s:lane_integrity(jnp,s,epoch,tiers))(state)
    if not bool(np.asarray(jax.device_get(ok)).all()):
        raise ValueError('CAP1_OUTER_RESET_IDENTITY')
    return state,sidecar._replace(epoch_started=jnp.int32(epoch)),report


def half1_checks(rows, half_epoch, *, prefix_validator, epoch_validator, half_nonzero, physical_gates, protected_ok):
    """Recompute the first-half gate decision from committed LC ledgers.

    Inject exact frozen validators, not self-reported PASS booleans. The host
    caller must separately bind actual protected equivalence and census.
    Full-run gates are not inferred from this prefix.
    """
    if type(protected_ok) is not bool or len(rows)!=4 or not callable(prefix_validator) or not callable(epoch_validator):
        raise ValueError('CAP1_HALF1_INPUT')
    for j,(row,n) in enumerate(zip(rows,(5,5,5,4)),1):
        if row['index']!=j or row['rollouts']!=n or row['passed'] is not True:
            raise ValueError('CAP1_HALF1_PREFIX')
    prefix_validator({'clear_chunks':rows})
    epoch_validator(rows,half_epoch)
    def total(group,key):
        values=[row[group][key] for row in rows]
        if any(type(v) not in (int,float) or not np.isfinite(v) or v<0 or int(v)!=v for v in values):
            raise ValueError('CAP1_HALF1_COUNT '+key)
        return sum(map(int,values))
    fields={'eligible':('iarl3','iarl3_eligible'),'unsafe':('iarl3','iarl3_unsafe_eligible'),
        'ctrl_only':('lc','lc_safety_eligible_2'),'starts':('iarl3','iarl3_cycle_starts'),
        'confirmed':('iarl3','iarl3_confirmed'),'first_ctrl':('lc','lc_native_first_1_count'),
        'safe':('iarl3','iarl3_cycle_safe'),'transfer':('iarl3','iarl3_positive_transfer')}
    checks=physical_gates({k:total(*v) for k,v in fields.items()},1)
    if len(checks)!=8 or not all(k.endswith('_half_1') and type(v) is bool for k,v in checks.items()):
        raise ValueError('CAP1_HALF1_PHYSICAL_SCHEMA')
    checks.update(dcr_half_1=total('dcr','nonzero_consumed')>=1000,
                  clear_half_1=total('clear','nonzero_consumed')>=1000,
                  lc_eligible_half_1=total('iarl3','iarl3_eligible')>=1000,
                  lc_forbidden_zero_prefix=all(total('iarl3','iarl3_'+k)==0 for k in ('bad','forbidden','rejected','rejected_bad_rows')))
    for k in half_nonzero():
        group='lc' if k.startswith('pending_') else 'iarl3'
        checks['lc_'+k+'_half_1']=total(group,group+'_'+k)>0
    for kind,name in ((1,'first'),(2,'repeat')):
        bins=[total('broad',f'm463_h4_age_{kind}_{lo}_{hi}_per_rollout') for lo,hi in ((0,32),(33,239),(240,308),(309,348),(349,639))]
        n=total('broad',f'm463_h4_{name}_events_per_rollout')
        if sum(bins)!=n:
            raise ValueError('CAP1_HALF1_TIMING_PARTITION')
        checks[name+'_late_half_1']=n>0 and 5*sum(bins[2:])>=n
    checks['protected_schedule']=protected_ok
    return all(checks.values()),checks


def validate_half1_epoch(rows, ep):
    """Replay the first frozen LC epoch, not a synthetic second epoch.

    Mirrors the prefix-applicable PTR CLEAR and V3 epoch-close invariants;
    the full historical reader still runs on all eight chunks separately.
    """
    from m463_push_ppo_train import ptr_clear_check_rows, ptr_clear_epoch_audit
    from ..v3 import ledger as v3
    dcr=clear=active=cycle=0
    tails={(m,k,a):0 for m,k in v3.CELLS for a in v3.TAIL_AGES}
    for j,row in enumerate(rows,1):
        if (row['dcr_before'],row['clear_before'],row['iarl3_before'],row['iarl3_cycle_before'])!=(dcr,clear,active,cycle):
            raise ValueError('CAP1_HALF1_CARRY')
        dcr,clear,active,cycle=(row[k] for k in ('dcr_after','clear_after','iarl3_after','iarl3_cycle_after'))
        ptr_clear_check_rows(j,row['broad'],row['dcr'],row['clear'],row['dcr_before'],dcr,row['clear_before'],clear)
        for m,k,a in tails:
            tails[m,k,a]+=row['iarl3'][f'iarl3_tail_pending_delta_{m}_{k}_{a}']
            if not 0<=tails[m,k,a]<=8192:
                raise ValueError('CAP1_HALF1_TAIL_BOUNDS')
        if (any(sum(tails[m,k,a] for m,k in v3.CELLS)>8192 for a in v3.TAIL_AGES)
                or any(tails[m,k,a]>tails[m,k,b] for m,k in v3.CELLS for a,b in zip(v3.TAIL_AGES,v3.TAIL_AGES[1:]))):
            raise ValueError('CAP1_HALF1_TAIL_ORDER')
    if (ep['index'],ep['dcr_closed'],ep['clear_closed'],ep['iarl3_closed'],ep['iarl3_cycle_closed'])!=(1,dcr,clear,active,cycle):
        raise ValueError('CAP1_HALF1_EPOCH_CLOSE')
    counts={k:sum(r['broad'][k] for r in rows) for k in rows[0]['broad']}
    audit=ptr_clear_epoch_audit(counts,ep['pending'])
    if ep['counts']!=counts or ep['audit']!=audit or not audit['passed']:
        raise ValueError('CAP1_HALF1_EPOCH_AUDIT')
    bins=[ep[f'iarl3_epoch_max_streak_{j}'] for j in range(10)]
    ages=[ep[f'iarl3_epoch_age_{j}'] for j in (1,10,25,30,35,50,100)]
    if not (all(type(q) is int and 0<=q<=active for q in bins+ages) and sum(bins)==active and all(a>=b for a,b in zip(ages,ages[1:]))):
        raise ValueError('CAP1_HALF1_EPOCH_CENSOR')
    for m,k,a in tails:
        v=ep[f'iarl3_epoch_tail_censored_{m}_{k}_{a}']
        if type(v) is not int or v!=tails[m,k,a]:
            raise ValueError('CAP1_HALF1_EPOCH_TAIL_CENSOR')
        p=f'iarl3_tail_'
        started=sum(r['iarl3'][f'{p}started_{m}_{k}'] for r in rows)
        resolved=sum(r['iarl3'][f'{p}{kind}_{m}_{k}_{a}'] for r in rows for kind in ('observed','censored'))
        if started!=resolved+v:
            raise ValueError('CAP1_HALF1_TAIL_CONSERVATION')
    if (sum(r['iarl3']['iarl3_open']-r['iarl3']['iarl3_close'] for r in rows)!=active
            or sum(r['iarl3']['iarl3_cycle_pending_delta'] for r in rows)!=cycle):
        raise ValueError('CAP1_HALF1_RECOVERY_CARRY')


def verified_half1(rows, half_epoch, *, protected_ok):
    """Exact-source host bridge; protected proof must come from CAP1 reader."""
    from ..lc.production import check_prefix
    from ..lc.integration import half_nonzero
    from .core import physical_gates
    return half1_checks(rows,half_epoch,prefix_validator=check_prefix,
        epoch_validator=validate_half1_epoch,half_nonzero=half_nonzero,
        physical_gates=physical_gates,protected_ok=protected_ok)
