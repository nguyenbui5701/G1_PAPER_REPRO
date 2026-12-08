"""R4-L1 held learning telemetry. No runtime, reward or progression authority.
Tick diagnostics are NOT complete-window or mastery labels. Existing frozen
R3 lifecycle counters remain authoritative; no extra physics or RNG.
"""
GROUPS = ((2, 5, 0), (2, 5, 12), (3, 7, 0), (3, 7, 14))
PHASES = ('all', 'pre190_199', 'tail91_100')
REASONS = ('control', 'joint', 'force', 'collision', 'load', 'tilt', 'linear', 'angular')
FIELDS = ('observed', 'valid', 'native_unsafe', 'strict_tick', 'P_tick', 'C_tick') + REASONS
SHAPE = (4, 6, 3, len(FIELDS))


def require(ok, why):
    if not bool(ok):
        raise ValueError('R4L1_' + why)


def reduce_ticks(xp, x, *, load, track_l, track_a, accepted):
    """Compact int32 histogram from existing guarded actual Transition fields.

    Only the two historical lateral anchors; levels and original/bridge kept
    distinct. `accepted` is the scalar final batch predicate. Unaccepted
    candidate telemetry is zero and must not be published. Counts are tick
    diagnostics; never infer full pre/tail windows or physical mastery.
    """
    p, m, v, level = (x[k] for k in ('ext_pre_profile', 'ext_pre_motion', 'r4_variant', 'sc3_pre_level'))
    require(p.shape == m.shape == v.shape == level.shape, 'ROW_SHAPE')
    require(accepted.shape == () and accepted.dtype == xp.bool_, 'ACCEPTED_SCHEMA')
    i = xp.int32
    group = xp.full(p.shape, -1, i)
    for j, (a, b, c) in enumerate(GROUPS):
        group = xp.where((p == a) & (m == b) & (v == c), i(j), group)
    anchor = ((p == 2) & (m == 5)) | ((p == 3) & (m == 7))
    bad = xp.any(anchor & ((group < 0) | (level < 0) | (level > 5)))
    observed = anchor & (group >= 0) & (level >= 0) & (level <= 5)
    age, count, last = (x[k] for k in ('ext_pre_age', 'ext_post_count', 'ext_post_last'))
    pending = (x['sc3_pre_outcome'] == 0) & (x['ext_row_executed'] == 0)
    good = pending & (x['iarl_post_valid'] == 1) & (x['ptr_coherent'] == 1)
    for k in ('r12_terminal', 'r12_timeout', 'h4_changed', 'h4_refresh'):
        good = good & (x[k] == 0)
    good = good & (x['ext_row_outcome'] != 3)
    unsafe = x['iarl_safe'] != 1
    reason = tuple(x[k] > 0 for k in ('r12_ctrl_excess', 'r12_joint_excess', 'r12_force_excess', 'r12_foot_foot')) + (
        xp.max(x['iarl_post_sample'][..., :2], axis=-1) < load, x['ptr_tilt'] > 15,
        x['iarl_track_l'] < track_l, x['iarl_track_a'] < track_a)
    physical = ~unsafe & ~reason[0] & ~reason[1] & ~reason[2] & ~reason[3] & ~reason[4] & ~reason[5]
    command = ~reason[6] & ~reason[7]
    # R3 strict uses native safe plus load/tilt/track; P adds explicit physical reasons.
    strict = ~unsafe & ~reason[4] & ~reason[5] & command
    rel = age - last
    phases = (xp.ones_like(anchor), pending & (count == 0) & (age >= 190) & (age <= 199),
              pending & (count == 2) & (rel >= 91) & (rel <= 100))
    idx = xp.clip(group * 6 + level, 0, 23).reshape(-1)
    def hist(mask):
        z = xp.zeros((24,), i)
        weights = (mask & accepted & ~bad).reshape(-1).astype(i)
        if hasattr(z, 'at'):
            return z.at[idx].add(weights)
        xp.add.at(z, idx, weights)
        return z
    out = []
    for phase in phases:
        a = observed & phase
        b = a & good
        out.append(xp.stack([hist(z) for z in (a, b, b & unsafe, b & strict, b & physical, b & command,
                                              *(b & f for f in reason))], axis=-1).reshape(4, 6, -1))
    return xp.stack(out, axis=2), bad


def read_ticks(np, counts, cap):
    """Independent host bounds, denominator and subset checks; not provenance."""
    z = np.asarray(counts)
    require(type(cap) is int and 0 < cap <= 160 * 8192, 'CAP')
    require(z.shape == SHAPE and z.dtype.kind in 'iu' and np.all((z >= 0) & (z <= cap)), 'COUNTS')
    z = z.astype(np.int64)
    require(int(z[:, :, 0, 0].sum()) <= cap, 'TOTAL')
    require(np.all(z[:, :, 1:, :].sum(axis=2) <= z[:, :, 0, :]), 'PHASE_SUBSET')
    require(np.all(z[..., 1] <= z[..., 0]) and np.all(z[..., 2:] <= z[..., 1, None]), 'VALID_SUBSET')
    require(np.all(z[..., 3] <= z[..., 5]) and np.all(z[..., 3] + z[..., 2] <= z[..., 1]), 'STRICT_SUBSET')
    require(np.all(z[..., 4] + z[..., 2] <= z[..., 1]), 'PHYSICAL_SUBSET')
    for k in range(6, 12):
        require(np.all(z[..., 4] + z[..., k] <= z[..., 1]), 'PHYSICAL_REASON')
    for k in (12, 13):
        require(np.all(z[..., 5] + z[..., k] <= z[..., 1]), 'COMMAND_REASON')
    return z


def held_collector_adapter(collect, xp, *, load, track_l, track_a):
    """Source-only adapter for a future separately admitted L1 route.
    Legacy host reader intentionally rejects the new payload key until an
    independent receipt-bound L1 reader is integrated. No fallback/drop.
    """
    def wrapped(*args, **kwargs):
        out = collect(*args, **kwargs)
        require('learning_ticks' not in out['payload'], 'DUPLICATE')
        z, bad = reduce_ticks(xp, out['data'].extras['state_extras'], load=load,
                              track_l=track_l, track_a=track_a, accepted=~out['bad'])
        return dict(out, bad=out['bad'] | bad, payload=dict(out['payload'], learning_ticks=z))
    return wrapped


def physical_rows(np, x, ctrlrange, limited):
    """Host reference for compact per-actuator feasibility on actual sidecars.
    All anchor rows, including terminal/censored; no inference of hardware reserve.
    The sums/maxima are descriptive, not thresholds or PPO inputs.
    """
    lo, hi = np.asarray(ctrlrange, np.float32).T
    limited = np.asarray(limited)
    require(lo.shape == hi.shape == limited.shape == (29,) and np.isfinite(lo).all()
            and np.isfinite(hi).all() and np.all(lo <= hi) and np.isin(limited, (0, 1)).all(), 'MODEL_RANGE')
    p, m, v, level = (np.asarray(x[k]) for k in ('ext_pre_profile', 'ext_pre_motion', 'r4_variant', 'sc3_pre_level'))
    require(p.ndim == 1 and all(a.shape == p.shape for a in (m, v, level)), 'PHYSICAL_SHAPE')
    require(np.all((level >= 0) & (level <= 5)), 'PHYSICAL_LEVEL')
    a = np.asarray(x['q4_request']); b = np.asarray(x['q4_ctrl'])
    require(a.shape == b.shape == (len(p), 29) and np.isfinite(a).all() and np.isfinite(b).all(), 'PHYSICAL_FINITE')
    out = {}; seen = 0
    for j, (profile, motion, variant) in enumerate(GROUPS):
        for l in range(6):
            mask = (p == profile) & (m == motion) & (v == variant) & (level == l)
            n = int(mask.sum()); seen += n
            if not n: continue
            row = {'rows': n}
            for name, data in (('request', a), ('stored', b)):
                data = data[mask].astype(np.float64)
                lower = np.maximum(lo.astype(np.float64) - data, 0.) * limited
                upper = np.maximum(data - hi.astype(np.float64), 0.) * limited
                row[name] = dict(any_excess=int(np.any((lower > 0) | (upper > 0), axis=1).sum()),
                                 low=(lower > 0).sum(axis=0).tolist(), high=(upper > 0).sum(axis=0).tolist(),
                                 low_sum=lower.sum(axis=0).tolist(), high_sum=upper.sum(axis=0).tolist(),
                                 low_max=lower.max(axis=0).tolist(), high_max=upper.max(axis=0).tolist())
            out[(j, l)] = row
    require(seen == len(p), 'PHYSICAL_ANCHOR')
    return out


def receipt_sha(row):
    import hashlib, json
    return hashlib.sha256(json.dumps({k: v for k, v in row.items() if k != 'sha256'},
                                    sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def learning_receipt(np, counts, host_row, previous):
    """Link compact counters to an independently verified committed host row.
    Caller must run the inherited host reader and enforce durable publication.
    Not a standalone source/authorization or native-provenance gate.
    """
    index = len(previous) + 1
    require(1 <= index <= 24 and host_row['index'] == index and host_row['source'] == 'TRAIN'
            and host_row['committed'] is True and host_row['guarded'] is True, 'RECEIPT_ORDER')
    require(host_row['sha256'] == receipt_sha(host_row), 'HOST_RECEIPT_SHA')
    prior = previous[-1] if previous else None
    require(host_row['previous_sha256'] == (prior['host_sha256'] if prior else None), 'HOST_CHAIN')
    n = (5, 5, 5, 4)[(index - 1) % 4]
    z = read_ticks(np, counts, n * 262144)
    row = dict(index=index, host_sha256=host_row['sha256'], previous_sha256=prior['sha256'] if prior else None,
               ticks=z.tolist(), source='TRAIN_DIAGNOSTIC', mastery=None, production_authorized=False)
    row['sha256'] = receipt_sha(row)
    return row


def read_learning_prefix(np, rows, host_rows):
    """Reconstruct receipt chain exactly; inherited host prefix must be verified too."""
    require(len(rows) == len(host_rows) <= 24, 'PREFIX_LENGTH')
    prior = []
    for row, host in zip(rows, host_rows):
        require(row == learning_receipt(np, row['ticks'], host, prior), 'LEARNING_RECEIPT')
        prior.append(row)
    return dict(receipt_count=len(prior), last_sha256=prior[-1]['sha256'] if prior else None,
                mastery=None, production_authorized=False)
