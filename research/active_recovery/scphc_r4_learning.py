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


def attach_held_learning_callbacks(np, jax, controller, callbacks, report, report_path, *, xp, load, track_l, track_a):
    """Extend private held callbacks, preserving inherited receipt schema.

    The new learning receipt is appended BEFORE the inherited publisher's
    atomic persist. Both ledger views must read back together. No fallback,
    retry, native authorization or production binding is provided here.
    """
    import json
    from pathlib import Path
    require(set(callbacks) == {'r4_prepare_fn', 'r4_collect_fn', 'r4_reduce_fn', 'r4_commit_fn', 'ext_epoch_fn'}, 'CALLBACK_KEYS')
    require(callbacks['r4_commit_fn'] == controller.commit and not controller.rows and not controller.failed
            and not report.get('r4_records') and 'r4_learning_records' not in report, 'CALLBACK_REUSE')
    report['r4_learning_records'] = []
    rows = report['r4_learning_records']; publish = controller.publish; pending = None
    path = Path(report_path)
    require(path.name == 'report.json', 'REPORT_PATH')
    def linked_publish(host):
        require(pending is not None and len(rows) == len(controller.rows), 'PUBLISH_PENDING')
        record = learning_receipt(np, pending, host, rows)
        rows.append(record)
        # On any exception, preserve the persisted prefix and latch STOP.
        require(publish(host) == host['sha256'], 'PUBLISH_HOST')
        actual = json.loads(path.read_bytes())
        require(actual.get('r4_learning_records') == rows and actual.get('r4_records') == report['r4_records'], 'LEARNING_READBACK')
        read_learning_prefix(np, rows, actual['r4_records'])
        return host['sha256']
    def commit(training, state, epoch, chunk, metrics, all_packed, r4_state, payload):
        nonlocal pending
        try:
            require(not controller.failed and pending is None and 'learning_ticks' in payload
                    and type(epoch) is int and 1 <= epoch <= 6 and type(chunk) is int and 1 <= chunk <= 4, 'LEARNING_COMMIT')
            p = dict(payload)
            pending = read_ticks(np, jax.device_get(p.pop('learning_ticks')), (5, 5, 5, 4)[chunk - 1] * 262144)
            controller.commit(training, state, epoch, chunk, metrics, all_packed, r4_state, p)
            require(len(rows) == len(controller.rows), 'LEARNING_COMMIT_EDGE')
        except BaseException:
            controller.failed = True
            raise
        finally:
            pending = None
    controller.publish = linked_publish
    return dict(callbacks, r4_collect_fn=held_collector_adapter(callbacks['r4_collect_fn'], xp, load=load,
                                                                track_l=track_l, track_a=track_a),
                r4_commit_fn=commit)


def held_learning_callback_bundle(root, ns, np, jax, optax, monitor, report, persist, joystick_source, *, report_path):
    """Held source composition; never authorize the production constructor."""
    import jax.numpy as xp
    from . import scphc_r4_variant as v, scphc_r3_held as r
    ctl, callbacks = v.held_approved_callback_bundle(root, ns, np, jax, optax, monitor, report, persist,
                                                     joystick_source, report_path=report_path)
    return ctl, attach_held_learning_callbacks(np, jax, ctl, callbacks, report, report_path, xp=xp,
                                               load=r.LOAD, track_l=r.TRACK_L, track_a=r.TRACK_A)


def read_held_learning_report(root, np, report, *, complete=False):
    """Independently bind inherited exposure prefix plus diagnostic receipt chain."""
    from . import scphc_r4_variant as v
    link = v.mixed_verified_prefix(root, report, complete=complete)
    host = report.get('r4_records', [])
    require('r4_learning_records' in report or (not complete and not host), 'LEARNING_MISSING')
    learning = read_learning_prefix(np, report.get('r4_learning_records', []), host)
    require(learning['receipt_count'] == link['receipt_count'], 'FINAL_LEARNING_LINK')
    return dict(learning=learning, inherited=link, mastery=None, production_authorized=False)


def held_learning_namespace(root, joystick_source):
    """Private source-only composition over the exact existing HELD namespace.
    No changes to worker/generator source, constructor, markers, PPO or rewards.
    Learning receipts are mandatory in final reader and checkpoint metadata.
    """
    import numpy as np
    from . import scphc_r4_variant as v
    ns, sources = v.held_mixed_worker_namespace(root, joystick_source)
    def prefix(report, *, complete=False):
        result = read_held_learning_report(root, np, report, complete=complete)
        return dict(result['inherited'], learning=result['learning'])
    def meta(base, report):
        result = prefix(report, complete=True)
        return dict(v.mixed_checkpoint_meta(base, report), r4_learning_receipt=result['learning'])
    def exposure(report):
        prefix(report, complete=True)
        return v.mixed_report_exposure(root, report)
    def adjudicate(out, report, budget, names, file_pin):
        prefix(report, complete=True)
        return v.mixed_adjudicate_saved_final(root, out, report, budget, names, file_pin)
    def sync(path, report):
        prefix(report, complete=True)
        return v.mixed_sync_final_report(path, report)
    ns.update(held_approved_callback_bundle=held_learning_callback_bundle, r4_checkpoint_prefix=prefix,
              mixed_checkpoint_meta=meta, r4_read_report_exposure=exposure,
              r4_adjudicate_saved_final=adjudicate, mixed_sync_final_report=sync)
    return ns, sources


def epoch_summary(np, learning_rows, host_rows, epoch):
    """Descriptive complete-epoch report from independently verified host rows.
    The strict outcome and baseline calibration counts retain R3 denominators;
    tick reason histograms never substitute for the complete-window outcomes.
    """
    require(type(epoch) is int and 1 <= epoch <= 6 and len(host_rows) >= 4 * epoch, 'EPOCH_COMPLETE')
    read_learning_prefix(np, learning_rows, host_rows)
    start = 4 * (epoch - 1); end = start + 4
    ticks = sum((np.asarray(z['ticks'], np.int64) for z in learning_rows[start:end]), np.zeros(SHAPE, np.int64))
    host = host_rows[start:end]
    shape = (2, 24, 6, 2, 2, 2, 9)
    counts = np.zeros(shape, np.int64)
    cal = np.zeros((2, 48, 2), np.int64)
    for row in host:
        p = row['payload']; z = np.asarray(p['identity_counts'])
        require(z.shape == shape and z.dtype.kind in 'iu' and np.all(z >= 0), 'EPOCH_COUNTS')
        counts += z
        for i, key in enumerate(('original_sc3_cal', 'variant_sc3_cal')):
            z = np.asarray(p[key]); require(z.shape == (48, 2) and z.dtype.kind in 'iu' and np.all(z >= 0) and np.all(z[:, 1] <= z[:, 0]), 'EPOCH_CAL')
            cal[i] += z
    out = []
    for j, (profile, motion, variant) in enumerate(GROUPS):
        i = int(variant != 0); cell = motion  # exact R4-A cells: profile2 0..5, profile3 6..11
        levels = counts[i, cell].sum(axis=(1, 2, 3))
        resolved = levels[:, 3:7].sum(axis=1)
        live_tail = levels[:, 3:6].sum(axis=1)
        strict = levels[:, 3]
        baseline = cal[i, 2 * cell:2 * cell + 2].sum(axis=0)
        out.append(dict(profile=profile, motion=motion, variant=variant, ticks=ticks[j].tolist(),
                        lifecycle_by_level=levels.tolist(), resolved_by_level=resolved.tolist(),
                        live_tail_by_level=live_tail.tolist(), strict_by_level=strict.tolist(),
                        pre_cal_end_observed=int(baseline[0]), pre_cal_strict=int(baseline[1]),
                        pre_cal_level_partition_available=False))
    # Inherited IARL reward ledger is global; do not ascribe global reward to anchors.
    metrics = ('iarl_eligible', 'iarl_unsafe_eligible', 'iarl_net', 'iarl_completion_credit')
    components = ('stability', 'placement', 'transfer', 'priority', 'completion')
    reward = {k: sum(row['legacy']['iarl'][k] for row in host) for k in metrics + tuple('iarl_' + c + '_marginal_sum' for c in components)}
    return dict(epoch=epoch, groups=out, global_iarl_reward=reward, relative_R='BLOCKED', mastery=None, production_authorized=False)
