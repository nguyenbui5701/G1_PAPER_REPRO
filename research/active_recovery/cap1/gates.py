"""CAP1 independent held exposure aggregation; never authorizes training."""
import math
from .core import physical_gates

SCHEDULE=(5,5,5,4,5,5,5,4)
START=(15728640,2400,416808960)
MISSING_INTEGRITY=('native_scheduler_equivalence','actual_transition_provenance',
    'typed_parent_and_optimizer_identity','aux_train_only_and_shuffle_alignment',
    'forbidden_gradient_and_reward_identity','typed_sidecar_persistence')


def require(ok,key):
    if not bool(ok):
        raise ValueError('CAP1_GATE_'+key)


def count(v):
    require(type(v) in (int,float) and math.isfinite(v) and v>=0 and int(v)==v,'COUNT')
    return int(v)


def reconcile(rows,numeric,experience):
    """Join complete committed prefix from the three independently read ledgers.

    STOP prefixes are deliberately not eligible for exposure/mastery admission.
    The original LC counters are compared to exact CAP1 committed rollout counts.
    This is not native equivalence or typed-checkpoint admission.
    """
    require(type(rows) is list and type(numeric) is list and 0<len(rows)==len(numeric)<=8,'PREFIX_LENGTH')
    n=nh=0
    for j,(r,q) in enumerate(zip(rows,numeric),1):
        k=SCHEDULE[j-1];n+=k
        require(r['index']==q['index']==j and r['passed'] is True and r['rollouts']==k and q['status']=='COMMITTED' and q['committed_rollouts']==k,'PREFIX_ORDER')
        require(q['sidecar_rollouts']==n and q['collected_rows']==q['committed_rows']==k*262144 and q['protected_rows']==k*245760 and q['attempted_updates']==q['committed_updates']==k*40,'COUNTERS')
        h=count(q['head_updates']);a=count(q['active_updates']);nh+=h
        require(a<=h<=40*k and q['sidecar_head']==nh,'HEAD_COUNT')
        c=r['counters']
        require(tuple(count(c[x]) for x in ('steps','adam','normalizer'))==(START[0]+262144*n,START[1]+40*n,START[2]+262144*n),'LEGACY_COUNTERS')
    require(experience['dense_rows']==n*4096 and len(experience['files'])==len(numeric),'EXPERIENCE_ROWS')
    for f,q in zip(experience['files'],numeric):
        require(f['index']==q['index'] and f['receipt_sha256']==q['sha256'],'EXPERIENCE_RECEIPT')
    require(experience['complete']==(len(rows)==8),'EXPERIENCE_COMPLETE')
    return dict(rollouts=n,head_updates=nh,protected_witness_rows=sum(q['protected_rows'] for q in numeric))


def _merge(lc_report,numeric):
    """Use all 90 frozen LC gates + 16 physical + 4 CAP1 gates, no threshold changes.

    Numerical accounting cannot prove the two integrity gates. Until the actual
    source/typed/native qualification is bound, both remain NOT_VERIFIED and
    explicitly prevent exposure PASS. Never accept a caller's PASS boolean.
    """
    checks=dict(lc_report['checks'])
    require(len(checks)==90 and all(type(v) is bool for v in checks.values()) and not any(k.startswith(('rac_','cap_aux_')) for k in checks),'LC_INVENTORY')
    require(len(numeric)==8 and len(lc_report['iarl3_halves'])==len(lc_report['lc_halves'])==2,'FULL_LENGTH')
    physical={};treatment={};active=[]
    for j,(i,l) in enumerate(zip(lc_report['iarl3_halves'],lc_report['lc_halves']),1):
        half=dict(eligible=count(i['iarl3_eligible']),unsafe=count(i['iarl3_unsafe_eligible']),
            ctrl_only=count(l['lc_safety_eligible_2']),starts=count(i['iarl3_cycle_starts']),
            confirmed=count(i['iarl3_confirmed']),first_ctrl=count(l['lc_native_first_1_count']),
            safe=count(i['iarl3_cycle_safe']),transfer=count(i['iarl3_positive_transfer']))
        physical.update(physical_gates(half,j))
        n=sum(count(q['active_updates']) for q in numeric[(j-1)*4:j*4])
        require(0<=n<=760,'ACTIVE_COUNT');active.append(n)
        treatment[f'cap_aux_active_half_{j}']=n>=380
        treatment[f'cap_aux_integrity_half_{j}']=False
    require(len(physical)==16 and len(treatment)==4 and not (set(checks)&(set(physical)|set(treatment))),'CAP_INVENTORY')
    checks.update(physical);checks.update(treatment)
    require(len(checks)==110 and all(type(v) is bool for v in checks.values()),'FULL_INVENTORY')
    pending={f'cap_aux_integrity_half_{j}':list(MISSING_INTEGRITY) for j in (1,2)}
    return dict(checks=checks,decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE',
                not_verified=pending,active_updates=active,lc_checks=90,physical_checks=16,treatment_checks=4)


def read_full(root,report):
    """Actual LC reader and CAP1 raw receipts, no caller-provided verdict."""
    from ..lc.production import read_ledgers
    from .receipt import read_prefix
    from .experience_store import read_all
    rows=report['clear_chunks'];epochs=report['clear_epochs']
    require(len(rows)==8 and len(epochs)==2,'FULL_REPORT')
    lc=read_ledgers(rows,epochs)
    numeric=read_prefix(root);experience=read_all(root)
    joined=reconcile(rows,numeric,experience)
    from .checkpoint import read_prefix as read_checkpoints
    checkpoints=read_checkpoints(root,numeric,experience)
    require(checkpoints['complete'],'CHECKPOINT_COMPLETE')
    result=_merge(lc,numeric)
    return dict(result,accounting=joined,experience=experience,checkpoints=checkpoints,integrity_status='NOT_VERIFIED')


def first_half(root,report,first_epoch_census):
    """Reconcile actual prefix before the epoch-2 mastery decision.

    Existing LC epoch reader is reused. The numeric protected witness alone
    is insufficient to authorize L2: native equivalence is still unqualified.
    Return False (retain L1) even when the other prefix checks pass.
    """
    from .receipt import read_prefix
    from .experience_store import read_all
    from .epoch_binding import verified_half1
    rows=report['clear_chunks'];epochs=report['clear_epochs']
    require(len(rows)==4 and len(epochs)==1,'HALF_REPORT')
    numeric=read_prefix(root);experience=read_all(root)
    joined=reconcile(rows,numeric,experience)
    require(joined['rollouts']==19 and joined['protected_witness_rows']==19*245760,'HALF_PROTECTED_COUNT')
    from . import checkpoint
    import numpy as np
    snapshots=checkpoint.read_prefix(root,numeric,experience)
    # Compare the actual live first-epoch census against persisted evidence.
    previous=None
    for row,f in zip(numeric,experience['files']):
        previous=checkpoint.read(checkpoint._path(root,row['index']),row,f['sha256'],f['seen_sha256'],previous)
    require(getattr(first_epoch_census,'_fields',None)==checkpoint.CENSUS and all(np.array_equal(np.asarray(getattr(first_epoch_census,k)),previous['first_epoch_'+k]) for k in checkpoint.CENSUS),'MASTERY_CENSUS_PIN')
    ok,checks=verified_half1(rows,epochs[0],protected_ok=False)
    require(ok is False and checks['protected_schedule'] is False,'NATIVE_HOLD')
    return False,dict(checks=checks,accounting=joined,checkpoints=snapshots,protected_status='NOT_VERIFIED')
