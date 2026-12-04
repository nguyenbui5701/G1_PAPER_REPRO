"""Independent host replay of CAP1 rollout receipts (held, no dispatch).

This checks accounting and numerical receipt consistency, not native source
provenance, physical outcomes, checkpoint identity or the 110-gate inventory.
"""
import numpy as np

SCHEDULE = (5, 5, 5, 4, 5, 5, 5, 4)
SCALARS = ('collected_rows', 'protected_rows', 'scheduler_invalid', 'wrapper_invalid',
           'rollout_committed', 'attempted_updates', 'committed_updates',
           'head_updates', 'active_updates', 'valid_visits', 'unique_valid_rows',
           'first_failed_minibatch')
VECTORS = ('mb_valid_rows', 'mb_head_update', 'mb_aux_active', 'mb_aux_loss',
           'mb_ppo_norm', 'mb_aux_norm', 'mb_alpha', 'mb_contribution',
           'mb_grad_cosine', 'mb_policy_kl', 'mb_kl_rows')
INT_VECTORS = ('mb_valid_rows','mb_head_update','mb_aux_active','mb_kl_rows')


def require(ok, label):
    if not bool(ok):
        raise ValueError('CAP1_RECEIPT_' + label)


ONLINE_KEY='cap1_online_bits'
ONLINE_MB='cap1_online_mb'
ONLINE_KEYS=frozenset((ONLINE_KEY,ONLINE_MB))


def online_masks(bits):
    """Reconstruct every selected lane's mask from independent predicate planes."""
    require(bits.shape==(11,128) and bits.dtype==np.int32,'ONLINE_BITS_SCHEMA')
    u=bits.view(np.uint32)
    require(np.array_equal(np.bitwise_and.reduce(u[:10],axis=0),u[10]),'ONLINE_MASK_REPLAY')
    return ((u[10,:,None]>>np.arange(32,dtype=np.uint32))&np.uint32(1)).astype(bool)


def online_support(bits,unique,visits,kl,calibration):
    mask=online_masks(bits)
    rows=int(mask.sum());lanes=int(mask.any(axis=1).sum())
    require(rows==unique and np.all(visits.sum(axis=1)==(0 if calibration else rows))
            and np.all(kl.sum(axis=1)==(0 if calibration else lanes)),'ONLINE_SUPPORT_REPLAY')
    return mask


def online_minibatch_support(bits,membership,unique,visits,kl,calibration):
    mask=online_support(bits,unique,visits,kl,calibration)
    require(membership.shape==(5,128) and membership.dtype==np.int32 and
            np.all((membership>=0)&(membership<8)),'ONLINE_MEMBERSHIP_SCHEMA')
    rows=mask.sum(axis=1,dtype=np.int32)
    present=(rows>0).astype(np.int32)
    for i,slots in enumerate(membership):
        expected_rows=np.bincount(slots,weights=rows,minlength=8)
        expected_kl=np.bincount(slots,weights=present,minlength=8)
        require(np.array_equal(visits[i],np.zeros(8) if calibration else expected_rows) and
                np.array_equal(kl[i],np.zeros(8) if calibration else expected_kl),
                'ONLINE_MINIBATCH_REPLAY')
    return mask


def read_chunk(metrics, *, index, previous_rollouts, previous_head,
               sidecar_rollouts, sidecar_head, status):
    """Replay one actual callback's unreplicated per-rollout arrays.

    index is the original 1..4 host chunk index within each epoch. Previous
    counters must be from the independent persisted prefix (initially zero).
    On STOP, collected physical rows are charged even for a rejected rollout;
    skipped scan slots must be all zero. No retry or implicit PASS.
    """
    require(all(type(v) is int and v >= 0 for v in
                (previous_rollouts, previous_head, sidecar_rollouts, sidecar_head)), 'COUNTER_TYPE')
    starts = tuple(sum(SCHEDULE[:i]) for i in range(8))
    require(previous_rollouts in starts and previous_head <= 40*previous_rollouts, 'PREFIX')
    j = starts.index(previous_rollouts)
    require(type(index) is int and index == j % 4 + 1 and status in ('COMMITTED', 'STOP'), 'ORDER')
    n = SCHEDULE[j]
    expected={'cap1_'+k for k in SCALARS+VECTORS}
    has_online=bool(ONLINE_KEYS&set(metrics))
    require(set(metrics)==expected|(ONLINE_KEYS if has_online else set()),'KEYS')
    bits=np.asarray(metrics[ONLINE_KEY]) if has_online else None
    membership=np.asarray(metrics[ONLINE_MB]) if has_online else None
    if has_online:require(bits.shape==(n,11,128) and bits.dtype==np.int32 and
        membership.shape==(n,5,128) and membership.dtype==np.int32,'ONLINE_CHUNK_SCHEMA')
    a = {k: np.asarray(metrics['cap1_'+k]) for k in SCALARS+VECTORS}
    for k, v in a.items():
        shape = (n,) if k in SCALARS else (n,5,8)
        require(v.shape == shape and np.isfinite(v).all(), 'SHAPE_FINITE '+k)
        if k in SCALARS or k in INT_VECTORS:
            require(v.dtype == np.dtype('int32'), 'INT_DTYPE '+k)
        else:
            require(v.dtype == np.dtype('float32'), 'FLOAT_DTYPE '+k)
    totals = dict(collected_rows=0, committed_rows=0, protected_rows=0,
                  attempted_updates=0, committed_updates=0, head_updates=0,
                  active_updates=0, unique_valid_rows=0, valid_visits=0)
    committed = 0
    rejected = False
    for i in range(n):
        s = {k: int(a[k][i]) for k in SCALARS}
        v = {k: a[k][i] for k in VECTORS}
        if rejected:
            require(all(x == 0 for x in s.values()) and all(not np.any(x) for x in v.values()), 'POST_STOP')
            if has_online:require(not np.any(bits[i]) and not np.any(membership[i]),'ONLINE_POST_STOP')
            continue
        require(s['collected_rows'] == 262144 and s['rollout_committed'] in (0,1)
                and s['scheduler_invalid'] in (0,1) and s['wrapper_invalid'] in (0,1), 'COLLECT')
        require(s['protected_rows'] == (0 if s['scheduler_invalid'] else 245760), 'PROTECTED')
        require(0 <= s['attempted_updates'] <= 40, 'ATTEMPT')
        totals['collected_rows'] += s['collected_rows']
        totals['attempted_updates'] += s['attempted_updates']
        if not s['rollout_committed']:
            require(not (s['scheduler_invalid'] or s['wrapper_invalid']) or s['attempted_updates']==0,'PRE_SGD_REJECT')
            expected_fail = s['attempted_updates']-1 if s['attempted_updates'] else -1
            require(s['first_failed_minibatch'] == expected_fail and all(s[k] == 0 for k in
                    ('committed_updates','head_updates','active_updates','valid_visits','unique_valid_rows'))
                    and all(not np.any(x) for x in v.values()), 'REJECT_ROLLBACK')
            if has_online:require(not np.any(bits[i]) and not np.any(membership[i]),'ONLINE_REJECT')
            rejected = True
            continue
        require(not s['scheduler_invalid'] and not s['wrapper_invalid'] and s['attempted_updates'] == s['committed_updates'] == 40
                and s['first_failed_minibatch'] == -1, 'COMMIT')
        u = s['unique_valid_rows']
        require(0 <= u <= 4096, 'UNIQUE_ROWS')
        m, h, z = (v[k] for k in ('mb_valid_rows','mb_head_update','mb_aux_active'))
        pn, an, alpha, contribution, loss = (v[k].astype(np.float64) for k in
            ('mb_ppo_norm','mb_aux_norm','mb_alpha','mb_contribution','mb_aux_loss'))
        calibration = previous_rollouts+i == 0
        require(not calibration or u > 0, 'CALIBRATION_SUPPORT')
        require(np.all((m >= 0) & (m <= 4096)) and np.all(m.sum(axis=1) == (0 if calibration else u)), 'VISITS')
        require(np.array_equal(h, (m > 0).astype(np.int32)), 'HEAD_MASK')
        if has_online:online_minibatch_support(bits[i],membership[i],u,m,v['mb_kl_rows'],calibration)
        require(np.all((pn >= 0) & (an >= 0) & (alpha >= 0) & (alpha <= 1)
                       & (contribution >= 0) & (loss >= 0)), 'NUMERIC_RANGE')
        cosine,kl,kr=(v[k] for k in ('mb_grad_cosine','mb_policy_kl','mb_kl_rows'))
        require(np.all(np.abs(cosine)<=1) and np.all(cosine[(pn==0)|(an==0)]==0),'COSINE_RANGE')
        require(np.all((kl>=0)&(kr>=(m+31)//32)&(kr<=np.minimum(m,128))) and np.all(kl[kr==0]==0),'KL_SUPPORT')
        enabled = (m > 0) & (pn > 0) & (an > 0)
        expected = np.zeros_like(alpha)
        expected[enabled] = np.minimum(1., .1*pn[enabled]/an[enabled])
        require(np.allclose(alpha, expected, rtol=2e-6, atol=0) and
                np.all(contribution <= .1*pn + 1e-6*np.maximum(1.,pn)) and
                np.all(contribution[~enabled] == 0), 'GRADIENT_CAP')
        require(np.all(an[m == 0] == 0) and np.all(loss[m == 0] == 0) and
                np.array_equal(z, (contribution > 0).astype(np.int32)), 'AUX_MASK')
        require((s['head_updates'],s['active_updates'],s['valid_visits']) ==
                (int(h.sum()),int(z.sum()),int(m.sum())), 'AGGREGATE')
        for k in ('protected_rows','committed_updates','head_updates','active_updates','unique_valid_rows','valid_visits'):
            totals[k] += s[k]
        totals['committed_rows'] += s['collected_rows']
        committed += 1
    require(rejected == (status == 'STOP'), 'STATUS')
    require(sidecar_rollouts == previous_rollouts+committed and
            sidecar_head == previous_head+totals['head_updates'], 'SIDECAR_COUNTER')
    return dict(index=j+1, status=status, committed_rollouts=committed,
                sidecar_rollouts=sidecar_rollouts, sidecar_head=sidecar_head, **totals,
                **({'online_witness':True} if has_online else {}))


# The numeric receipt is small; this is not the dense/sparse experience store
# or the model checkpoint. A future authorized runtime must reserve the root.
RECEIPT_CAP = 256*1024


def _path(root, index):
    return root / f'cap1_chunk_{index:02d}.json'


def _counter(value):
    v = np.asarray(value)
    require(v.shape == () and v.dtype == np.dtype('int32') and v >= 0, 'DEVICE_COUNTER')
    return int(v)


def _json_pairs(pairs):
    obj = {}
    for k, v in pairs:
        require(k not in obj, 'JSON_DUPLICATE')
        obj[k] = v
    return obj


def _encode(payload):
    import json
    return (json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def _root(path):
    from pathlib import Path
    root = Path(path)
    require(root.is_dir() and not root.is_symlink(), 'ROOT')
    return root


def _decode_metrics(payload):
    expected={'cap1_'+k for k in SCALARS+VECTORS}
    require(type(payload) is dict and set(payload) in (expected,expected|ONLINE_KEYS),'DISK_KEYS')
    result = {}
    for k, value in payload.items():
        name = k[5:]
        integer = name in SCALARS or name in INT_VECTORS or k in ONLINE_KEYS
        require(type(value) is dict and set(value) == {'dtype','values'} and
                value['dtype'] == ('int32' if integer else 'float32'), 'DISK_DTYPE '+k)
        raw = np.asarray(value['values'])
        require(raw.dtype.kind in ('iu' if integer else 'iuf') and np.isfinite(raw).all(), 'DISK_VALUES '+k)
        if integer:
            require(np.all((raw >= -2147483648)&(raw <= 2147483647)), 'DISK_INT_RANGE '+k)
        arr = raw.astype(value['dtype'])
        require(np.array_equal(raw,arr.astype(raw.dtype)), 'DISK_ROUNDTRIP '+k)
        result[k] = arr
    return result


def read_prefix(path):
    """Reopen the immutable raw receipts and recompute every summary."""
    import json
    import hashlib
    root = _root(path)
    names = {p.name for p in root.glob('cap1_chunk_*.json')}
    require(len(names) <= 8 and names == {_path(root,i).name for i in range(1,len(names)+1)}, 'DISK_PREFIX')
    rows = []
    previous_rollouts = previous_head = 0
    for i in range(1,len(names)+1):
        require(not rows or rows[-1]['status'] == 'COMMITTED', 'DISK_AFTER_STOP')
        p = _path(root,i)
        require(p.is_file() and not p.is_symlink() and p.stat().st_size <= RECEIPT_CAP, 'DISK_FILE')
        with p.open('rb') as f:
            raw = f.read(RECEIPT_CAP+1)
        require(len(raw) <= RECEIPT_CAP, 'DISK_CAP')
        obj = json.loads(raw,object_pairs_hook=_json_pairs)
        require(type(obj) is dict and set(obj) == {'schema','index','status','sidecar_rollouts','sidecar_head','metrics'}
                and obj['schema'] in ('CAP1_RECEIPT_V3','CAP1_RECEIPT_V4') and type(obj['index']) is int and obj['index'] == i
                and _encode(obj) == raw, 'DISK_SCHEMA')
        require((obj['schema']=='CAP1_RECEIPT_V4')==(ONLINE_KEYS<=set(obj['metrics'])) and
                (not rows or rows[-1].get('online_witness',False)==(obj['schema']=='CAP1_RECEIPT_V4')),
                'ONLINE_DISK_VERSION')
        row = read_chunk(_decode_metrics(obj['metrics']),index=(i-1)%4+1,
            previous_rollouts=previous_rollouts,previous_head=previous_head,
            sidecar_rollouts=obj['sidecar_rollouts'],sidecar_head=obj['sidecar_head'],status=obj['status'])
        rows.append(dict(row,sha256=hashlib.sha256(raw).hexdigest()))
        previous_rollouts,previous_head = row['sidecar_rollouts'],row['sidecar_head']
    return rows


def make_callback(path, *, include_experience=False, include_checkpoint=False, include_online_witness=False, include_raw_online=False):
    """Bind the generated chunk/STOP ABI to immutable raw numeric receipts.

    New run only; never resume or overwrite. Does not authorize dispatch,
    or certify historical LC ledgers. Production must explicitly select both
    include_experience=True and include_checkpoint=True; older isolated fixtures
    may retain their original ABI. Checkpoint evidence is never a resume path.
    """
    import os
    import tempfile
    root = _root(path)
    require(not read_prefix(root), 'FRESH_ROOT')
    expected = []
    require(type(include_experience) is bool and type(include_checkpoint) is bool and (not include_checkpoint or include_experience), 'EXPERIENCE_MODE')
    require(type(include_online_witness) is bool and (not include_online_witness or include_checkpoint),'ONLINE_MODE')
    require(type(include_raw_online) is bool and (not include_raw_online or include_online_witness),'RAW_ONLINE_MODE')
    require(not list(root.glob('cap1_sidecar_*.npz')), 'FRESH_CHECKPOINT')
    checkpoint_previous=None
    checkpoint_pins=[]
    if include_checkpoint:
        from . import checkpoint
    require(not list(root.glob('cap1_experience_*.npz')), 'FRESH_EXPERIENCE')
    if include_experience:
        from . import experience_store
        experience_state=experience_store._empty_state()
    else:
        experience_state=None

    def callback(index, sidecar, env, metrics, mastery, *, status, experience=None):
        nonlocal experience_state, checkpoint_previous
        if include_checkpoint:
            import hashlib
            require({p.name for p in root.glob('cap1_sidecar_*.npz')}=={checkpoint._path(root,j).name for j in range(1,len(checkpoint_pins)+1)}, 'CHECKPOINT_PREFIX')
            for j,pin in enumerate(checkpoint_pins,1):
                p=checkpoint._path(root,j)
                require(p.is_file() and not p.is_symlink() and p.stat().st_size<=checkpoint.CAP and hashlib.sha256(p.read_bytes()).hexdigest()==pin,'CHECKPOINT_CHANGED')
        require((experience is not None)==include_experience, 'EXPERIENCE_ABI')
        require((ONLINE_KEYS<=set(metrics))==include_online_witness,'ONLINE_CALLBACK_ABI')
        prefix = read_prefix(root)
        require(prefix == expected and len(prefix) < 8 and
                (not prefix or prefix[-1]['status'] == 'COMMITTED'), 'CALLBACK_PREFIX')
        nr = _counter(sidecar.rollouts)
        nh = _counter(sidecar.head.count)
        row = read_chunk(metrics,index=index,
            previous_rollouts=prefix[-1]['sidecar_rollouts'] if prefix else 0,
            previous_head=prefix[-1]['sidecar_head'] if prefix else 0,
            sidecar_rollouts=nr,sidecar_head=nh,status=status)
        if include_experience:
            # Validate before writing numeric receipt; persistence below pins its digest.
            require(set(experience)==set(experience_store.FIELDS)|(set(experience_store.ONLINE_FIELDS) if include_raw_online else set()),'RAW_ONLINE_ABI')
            arrays=experience_store.compact(experience,row,experience_state[0],sidecar.sparse_seen)
            staged,_=experience_store.replay(arrays,row,experience_state)
            if include_checkpoint:
                checkpoint.validate(checkpoint.arrays(sidecar),row,checkpoint.digest(staged[0]),checkpoint_previous)
            del arrays
        obj = dict(schema='CAP1_RECEIPT_V4' if include_online_witness else 'CAP1_RECEIPT_V3',index=row['index'],status=status,
                   sidecar_rollouts=nr,sidecar_head=nh,
                   metrics={k:dict(dtype=str(np.asarray(v).dtype),values=np.asarray(v).tolist()) for k,v in metrics.items()})
        raw = _encode(obj)
        require(len(raw) <= RECEIPT_CAP, 'WRITE_CAP')
        # Exclusive link: no overwrite even if another writer wins a race.
        fd, temp = tempfile.mkstemp(prefix='.cap1_receipt_',dir=root)
        try:
            with os.fdopen(fd,'wb') as f:
                f.write(raw); f.flush(); os.fsync(f.fileno())
            os.link(temp,_path(root,row['index']))
            dfd = os.open(root,os.O_RDONLY|os.O_DIRECTORY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        finally:
            os.unlink(temp)
        new = read_prefix(root)
        require(new[:-1] == prefix and len(new) == len(prefix)+1 and
                all(new[-1][k] == v for k,v in row.items()), 'WRITE_REPLAY')
        if include_experience:
            experience_state,exp_report=experience_store.persist(root,new[-1],experience,experience_state,sidecar.sparse_seen)
        if include_checkpoint:
            require(exp_report['online_raw'] is include_raw_online,'CHECKPOINT_STORAGE_MODE')
            checkpoint_previous=checkpoint.persist(root,sidecar,new[-1],exp_report['sha256'],checkpoint.digest(experience_state[0]),checkpoint_previous,extended=include_raw_online)
            checkpoint_pins.append(hashlib.sha256(checkpoint._path(root,new[-1]['index']).read_bytes()).hexdigest())
        expected[:] = new
        return new[-1]

    return callback
