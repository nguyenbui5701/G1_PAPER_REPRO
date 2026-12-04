"""CAP1 independent held exposure aggregation; never authorizes training."""
import math
from .core import physical_gates

SCHEDULE=(5,5,5,4,5,5,5,4)
START=(25690112,3920,426770432)  # exact admitted M30 endpoint; not M30 start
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


def dense_learning_witness(raw,meta,unique,visits,kl,online,dense,*,start,last=None):
    """Independent overlap lower/upper bounds; never infer unrecorded rows."""
    import numpy as np
    c=len(raw)
    require(raw.shape==(c,128,32,235) and raw.dtype==np.float32 and
            meta.shape==(c,128,32,12) and meta.dtype==np.int32 and
            unique.shape==(c,) and visits.shape==kl.shape==(c,5,8) and
            0<=start<=38 and start+c<=38,'DENSE_LEARNING_SCHEMA')
    require(len(online)==len(set(online))==len(dense)==len(set(dense))==128,'DENSE_LANES')
    overlap=np.asarray([i for i,l in enumerate(dense) if l in set(online)],dtype=np.int32)
    missing=128-len(overlap)
    def same(a,b):
        return np.array_equal(a,b) and np.array_equal(np.signbit(a),np.signbit(b))
    lower=upper=0
    for i in range(c):
        a=raw[i];m=meta[i];roll=start+i
        require(np.array_equal(m[...,0],np.broadcast_to(np.asarray(dense)[:,None],(128,32))),
                'DENSE_LEARNING_LANE')
        require(same(a[:,:-1,132:],a[:,1:,:103]),'DENSE_STATE_CHAIN')
        if roll%19:
            require(last is not None and same(last,a[:,0,:103]),'DENSE_ROLLOUT_CHAIN')
        last=a[:,-1,132:].copy()
        valid=(m[overlap,:,9]&1)!=0
        n=int(valid.sum());k=int(valid.any(axis=1).sum())
        u=int(unique[i])
        require(n<=u<=n+32*missing,'DENSE_ONLINE_ROWS')
        require(np.all(visits[i].sum(axis=1)==(u if roll else 0)),'DENSE_ONLINE_VISITS')
        lo=k if roll else 0;hi=k+missing if roll else 0
        require(np.all((kl[i].sum(axis=1)>=lo)&(kl[i].sum(axis=1)<=hi)),
                'DENSE_ONLINE_KL')
        lower+=n;upper+=n+32*missing
    return last,dict(overlap_lanes=len(overlap),known_valid_rows=lower,
                     maximum_valid_rows=upper,reported_valid_rows=int(unique.sum()),
                     checked_dense_rows=c*4096)


def census_summary(snapshot,tag):
    """Independent host census and mastery arithmetic; not policy efficacy."""
    import numpy as np
    from .core import lane_plan
    plan=lane_plan()
    counts=snapshot[tag+'_counts'].astype(np.int64)
    require(counts.shape==(512,6,9),'CENSUS_SUMMARY_SHAPE')
    require(not np.any(snapshot[tag+'_phase']) and
            np.array_equal(counts[...,0],counts[...,1:6].sum(-1)),'CENSUS_SUMMARY_CLOSED')
    totals=counts.sum(axis=0)
    fields=('assigned','success','unsafe','incomplete','censored','not_reached',
            'reached','preterminal','nominal')
    motion={key:totals[:,i].tolist() for i,key in enumerate(fields)}
    groups=np.asarray([plan['groups'].get(l,-1) for l in plan['learning']])
    first=snapshot[tag+'_first_motion'];status=snapshot[tag+'_first_status']
    selection=(groups[None,None,:]==np.arange(2)[:,None,None])&(first[None,None,:]==np.arange(6)[None,:,None])
    def count_rows(mask):return (selection&mask[None,None,:]).sum(axis=-1)
    assigned=selection.sum(axis=-1);reached=count_rows(snapshot[tag+'_first_reached'])
    success=count_rows(status==1);unsafe=count_rows(status==2)
    unknown=count_rows((status==0)|(status==4)|(status==5))
    checks=(assigned>=24)&(10*reached>=9*assigned)&(5*success>=3*assigned)&(10*unsafe<=assigned)&(10*unknown<=assigned)
    return dict(motion=motion,first=dict(assigned=assigned.tolist(),reached=reached.tolist(),
                success=success.tolist(),unsafe=unsafe.tolist(),unknown=unknown.tolist()),
                mastery_checks=checks.tolist(),eligible_if_protected=checks.all(axis=0).tolist())


def verify_online_overlap(bits,dense_meta,online,dense):
    """Exact cross-check of recorded online masks on independently stored lanes."""
    import numpy as np
    from .receipt import online_masks
    require(bits.shape==(len(dense_meta),11,128),'ONLINE_PREFIX_SHAPE')
    slots={l:i for i,l in enumerate(online)}
    pairs=[(i,slots[l]) for i,l in enumerate(dense) if l in slots]
    for b,m in zip(bits,dense_meta):
        valid=online_masks(b)
        require(all(np.array_equal(valid[j],(m[i,:,9]&1)!=0) for i,j in pairs),
                'ONLINE_DENSE_MISMATCH')
    return len(pairs)


def r5f_replay_online_raw(raw,meta,raw_action,source_flags,bits,membership,unique,visits,kl,
                          *,rollout,postprocess,last=None,accounting_only=False):
    """Held prospective independent replay; requires persisted full online rows.

    source_flags order: discount, seven row_mask invalid flags, truncation,
    h4_source_terminal. The actual native postprocess must be separately pinned
    at admission; a supplied callable alone is not provenance or release proof.
    The CPU reader may explicitly select accounting_only=True; that never
    verifies the native transform or releases the learning integrity gate.
    """
    import hashlib
    import numpy as np
    from .core import lane_plan
    plan=lane_plan();ids=np.asarray(plan['online'],np.int32)
    require(type(rollout) is int and 0<=rollout<38 and type(accounting_only) is bool and
            ((accounting_only and postprocess is None) or (not accounting_only and callable(postprocess))),'R5F_RAW_CONTEXT')
    require(len(ids)==len(set(ids.tolist()))==128 and all(plan['split'][int(i)]=='train' for i in ids),'R5F_RAW_ROLES')
    require(raw.shape==(128,32,235) and raw.dtype==np.float32 and meta.shape==(128,32,12) and meta.dtype==np.int32 and
            raw_action.shape==(128,32,29) and raw_action.dtype==np.float32 and
            source_flags.shape==(128,32,10) and source_flags.dtype==np.int32 and
            bits.shape==(11,128) and bits.dtype==np.int32 and
            membership.shape==(5,128) and membership.dtype==np.int32 and
            visits.shape==kl.shape==(5,8) and visits.dtype==kl.dtype==np.int32,'R5F_RAW_SCHEMA')
    require(np.isfinite(raw).all() and np.isfinite(raw_action).all() and
            np.all((source_flags==0)|(source_flags==1)) and np.all((membership>=0)&(membership<8)),'R5F_RAW_VALUES')
    require(np.array_equal(meta[...,0],np.broadcast_to(ids[:,None],(128,32))) and
            np.all(meta[...,1]==1+rollout//19) and np.all(meta[...,3]==(rollout%19)*32+np.arange(32)),'R5F_RAW_IDS')
    o=raw[...,:103];a=raw[...,103:132];n=raw[...,132:]
    same=lambda x,y:x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
    require(same(n[:,:-1],o[:,1:]),'R5F_RAW_CHAIN')
    if rollout%19:require(last is not None and same(last,o[:,0]),'R5F_RAW_PREVIOUS')
    require(np.all(np.abs(a)<=1),'R5F_RAW_ACTION_BOUNDS')
    if not accounting_only:
        expected=np.asarray(postprocess(raw_action))
        require(same(expected,a),'R5F_RAW_ACTION')
    discount=source_flags[...,0]==1;trunc=source_flags[...,8]==1;terminal=source_flags[...,9]==1
    require(np.all(~(trunc&terminal)) and np.array_equal(~discount,trunc|terminal),'R5F_RAW_TERMINAL')
    planes=[discount,np.all(o[...,9:12]==n[...,9:12],axis=-1)]
    planes.extend(source_flags[...,i]==0 for i in range(1,9))
    valid=np.logical_and.reduce(planes);planes.append(valid)
    powers=np.left_shift(np.uint32(1),np.arange(32,dtype=np.uint32))
    packed=np.stack([np.sum(p.astype(np.uint32)*powers,axis=-1,dtype=np.uint32) for p in planes]).view(np.int32)
    require(np.array_equal(packed,bits) and np.array_equal(valid,(meta[...,9]&1)!=0),'R5F_RAW_MASK')
    require(type(unique) is int and unique==int(valid.sum()),'R5F_RAW_UNIQUE')
    rows=valid.sum(axis=1);present=valid.any(axis=1)
    for i,slots in enumerate(membership):
        er=np.bincount(slots,weights=rows,minlength=8);ek=np.bincount(slots,weights=present,minlength=8)
        require(np.array_equal(visits[i],er if rollout else np.zeros(8)) and
                np.array_equal(kl[i],ek if rollout else np.zeros(8)),'R5F_RAW_MEMBERSHIP')
    delta=n-o;target=np.concatenate((delta[...,:9],delta[...,12:70]),axis=-1)
    require(np.isfinite(target).all(),'R5F_RAW_TARGET')
    return n[:,-1].copy(),dict(raw_rows=128*32,valid_rows=unique,valid_trajectories=int(present.sum()),
        unscaled_target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
        action_transform_checked=not accounting_only,training_integrity_verified=False)


def independent_learning_prefix(root,numeric,experience,checkpoints):
    """Reopen pinned receipt/experience/sidecar triples for half/full review.

    Bounded one chunk at a time; no optimizer, native step, or diagnostic fit.
    Dense overlap is a partial witness, not full online-mask provenance.
    """
    import hashlib
    import json
    import numpy as np
    from pathlib import Path
    from . import checkpoint,receipt,experience_store as store
    from .core import lane_plan
    root=Path(root);plan=lane_plan()
    require(len(numeric)==len(experience['files'])==len(checkpoints['files']) and
            len(numeric) in (4,8),'LEARNING_PREFIX_LENGTH')
    previous=None;last=None;online_last=None;chunks=[];halves=[]
    for j,(row,exp,side) in enumerate(zip(numeric,experience['files'],checkpoints['files']),1):
        require(row['index']==exp['index']==side['index']==j and
                side['receipt_sha256']==row['sha256']==exp['receipt_sha256'] and
                side['experience_sha256']==exp['sha256'],'LEARNING_TRIPLE_PIN')
        require(row['status']=='COMMITTED' and row.get('online_witness') is True,'LEARNING_COMMITTED_ONLINE')
        rp=receipt._path(root,j)
        require(rp.is_file() and not rp.is_symlink() and rp.stat().st_size<=receipt.RECEIPT_CAP,'LEARNING_RECEIPT_FILE')
        raw=rp.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==row['sha256'],'LEARNING_RECEIPT_PIN')
        met=receipt._decode_metrics(json.loads(raw,object_pairs_hook=receipt._json_pairs)['metrics'])
        ep=store._path(root,j);sp=checkpoint._path(root,j)
        require(ep.is_file() and not ep.is_symlink() and ep.stat().st_size<=store.CHUNK_CAP and
                sp.is_file() and not sp.is_symlink() and sp.stat().st_size<=checkpoint.CAP,'LEARNING_FILE')
        require(store._sha_file(ep)==exp['sha256'] and hashlib.sha256(sp.read_bytes()).hexdigest()==side['sha256'],'LEARNING_FILE_PIN')
        arrays=store._read_file(ep,row['sha256'])
        c=row['committed_rollouts'];start=row['sidecar_rollouts']-c
        last,w=dense_learning_witness(arrays['dense_raw'],arrays['dense_meta'],
                met['cap1_unique_valid_rows'][:c],met['cap1_mb_valid_rows'][:c],
                met['cap1_mb_kl_rows'][:c],plan['online'],plan['dense'],start=start,last=last)
        overlap=verify_online_overlap(met[receipt.ONLINE_KEY][:c],arrays['dense_meta'],plan['online'],plan['dense'])
        require(overlap==w['overlap_lanes'],'ONLINE_OVERLAP_COUNT')
        raw_replay=[]
        if experience.get('online_raw') is True:
            for i in range(c):
                online_last,proof=r5f_replay_online_raw(*store.online_rows(arrays,i),
                    met[receipt.ONLINE_KEY][i],met[receipt.ONLINE_MB][i],int(met['cap1_unique_valid_rows'][i]),
                    met['cap1_mb_valid_rows'][i],met['cap1_mb_kl_rows'][i],rollout=start+i,
                    postprocess=None,last=online_last,accounting_only=True)
                raw_replay.append(proof)
        else:
            require(not any(k in arrays for k in store.ONLINE_FIELDS),'ONLINE_RAW_SCHEMA')
        snap=checkpoint.read(sp,row,exp['sha256'],exp['seen_sha256'],previous)
        require(store._sha_file(ep)==exp['sha256'] and hashlib.sha256(sp.read_bytes()).hexdigest()==side['sha256'],'LEARNING_FILE_CHANGED')
        # The existing first-half guard remains false; no L2 on partial evidence.
        require(np.all(snap['tiers']==1),'LEARNING_UNAUTHORIZED_TIER')
        delta=None if previous is None else float(np.sqrt(sum(
            np.square(snap[f'param_{i}'].astype(np.float64)-
                      previous[f'param_{i}'].astype(np.float64)).sum() for i in range(4))))
        require(delta is None or math.isfinite(delta),'LEARNING_HEAD_DELTA')
        chunks.append(dict(index=j,**w,head_count=int(snap['head_count']),
            head_sha256=[checkpoint.digest(snap[f'param_{i}']) for i in range(4)],
            scale_sha256=checkpoint.digest(snap['scale']),head_delta_l2=delta,online_raw_replay=raw_replay))
        previous=snap
        if j in (4,8):
            q=numeric[j-4:j]
            halves.append(dict(epoch=j//4,census=census_summary(snap,'census'),
                head_updates=sum(x['head_updates'] for x in q),
                active_updates=sum(x['active_updates'] for x in q),
                unique_valid_rows=sum(x['unique_valid_rows'] for x in q),
                valid_visits=sum(x['valid_visits'] for x in q)))
        del arrays
    return dict(chunks=chunks,halves=halves,typed_sidecar_replay=True,
                full_online_mask_accounting=True,dense_overlap_only=not experience.get('online_raw',False),
                full_online_raw_accounting=experience.get('online_raw',False),
                independent_native_action_transform_verified=False,native_equivalence_verified=False,
                mastery_release=False,predictor=dict(D01=experience['D01'],
                D02=None,D03=None,D04=None,status='FIT_NOT_AUTHORIZED'),
                capability_validated=False)


def predictor_input_pins(root,report,checkpoints,learning):
    """Pin final model bytes to the exact diagnostic inputs; no deserialization or fit."""
    from pathlib import Path
    from .experience_store import _sha_file
    from .checkpoint import PARENT_SHA
    root=Path(root)
    names=(('m463_easy_repeat_support_longtrain_step_035651584.msgpack',64*1024**2),
           ('m470_fullstate_step_035651584.msgpack',128*1024**2))
    files={}
    for name,cap in names:
        p=root/name
        require(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=cap,'PREDICTOR_MODEL_FILE')
        pin=_sha_file(p)
        require(report['artifacts'].get(name)==pin,'PREDICTOR_MODEL_PIN')
        files[name]=pin
    require(checkpoints['complete'] and len(checkpoints['files'])==len(learning['chunks'])==8,'PREDICTOR_FINAL_PREFIX')
    final=checkpoints['files'][-1];chunk=learning['chunks'][-1]
    require(final['index']==chunk['index']==8,'PREDICTOR_FINAL_INDEX')
    return dict(parent_sha256=PARENT_SHA,artifacts=files,sidecar_sha256=final['sha256'],
                head_sha256=chunk['head_sha256'],scale_sha256=chunk['scale_sha256'],
                typed_final_model_verified=False,fit_authorized=False)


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
    learning=independent_learning_prefix(root,numeric,experience,checkpoints)
    learning['predictor']['frozen_inputs']=predictor_input_pins(root,report,checkpoints,learning)
    result=_merge(lc,numeric)
    return dict(result,accounting=joined,experience=experience,checkpoints=checkpoints,
                learning_evidence=learning,integrity_status='NOT_VERIFIED')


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
    learning=independent_learning_prefix(root,numeric,experience,snapshots)
    # Compare the actual live first-epoch census against persisted evidence.
    previous=None
    import hashlib
    for row,f,side in zip(numeric,experience['files'],snapshots['files']):
        path=checkpoint._path(root,row['index'])
        require(path.is_file() and not path.is_symlink() and path.stat().st_size<=checkpoint.CAP and
                hashlib.sha256(path.read_bytes()).hexdigest()==side['sha256'],'MASTERY_SIDECAR_PIN')
        previous=checkpoint.read(path,row,f['sha256'],f['seen_sha256'],previous)
        require(hashlib.sha256(path.read_bytes()).hexdigest()==side['sha256'],'MASTERY_SIDECAR_CHANGED')
    require(getattr(first_epoch_census,'_fields',None)==checkpoint.CENSUS and all(np.array_equal(np.asarray(getattr(first_epoch_census,k)),previous['first_epoch_'+k]) for k in checkpoint.CENSUS),'MASTERY_CENSUS_PIN')
    ok,checks=verified_half1(rows,epochs[0],protected_ok=False)
    require(ok is False and checks['protected_schedule'] is False,'NATIVE_HOLD')
    return False,dict(checks=checks,accounting=joined,checkpoints=snapshots,
                      learning_evidence=learning,protected_status='NOT_VERIFIED')
