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
    require(np.all(z[..., 6:10] <= z[..., 2, None]) and np.all(z[..., 2] <= z[..., 6:10].sum(axis=-1)), 'NATIVE_UNSAFE_UNION')
    require(np.all(z[..., 3] <= z[..., 4]), 'STRICT_PHYSICAL_SUBSET')
    for k in range(6, 12):
        require(np.all(z[..., 4] + z[..., k] <= z[..., 1]), 'PHYSICAL_REASON')
    for k in (12, 13):
        require(np.all(z[..., 5] + z[..., k] <= z[..., 1]), 'COMMAND_REASON')
    return z


def held_collector_adapter(collect, xp, *, load, track_l, track_a, model=None):
    """Source-only adapter for a future separately admitted L1 route.
    Legacy host reader intentionally rejects the new payload key until an
    independent receipt-bound L1 reader is integrated. No fallback/drop.
    """
    def wrapped(env, state, policy, key, extra_fields, carry, context):
        if model is not None:
            require(not set(extra_fields) & set(NATIVE), 'NATIVE_DUPLICATE')
            extra_fields = tuple(extra_fields) + tuple(NATIVE)
        out = collect(env, state, policy, key, extra_fields, carry, context)
        require(not set(out['payload']) & {'learning_ticks', 'learning_physical_counts', 'learning_physical_sums'}, 'DUPLICATE')
        x = out['data'].extras['state_extras']
        z, bad = reduce_ticks(xp, x, load=load, track_l=track_l, track_a=track_a, accepted=~out['bad'])
        payload = dict(out['payload'], learning_ticks=z)
        if model is not None:
            (c, s), physical_bad = reduce_physical(xp, x, xp.asarray(model[0], xp.float32), xp.asarray(model[1], xp.bool_), accepted=~(out['bad'] | bad))
            bad = bad | physical_bad
            payload.update(learning_physical_counts=c, learning_physical_sums=s)
        bad = bad | out['bad']
        # The parent atomic PPO guard must still reject the entire batch.
        payload = {k: xp.where(bad, xp.zeros_like(v), v) for k, v in payload.items()}
        return dict(out, bad=bad, payload=payload)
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


def learning_receipt(np, counts, host_row, previous, *, physical=None, model=None):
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
    require((physical is None) == (model is None), 'PHYSICAL_RECEIPT_MODE')
    if model is not None:
        ranges, limited = model_arrays(np, np.asarray(model[0], np.float32), model[1])
        canonical = dict(ctrlrange=ranges.tolist(), limited=limited.astype(np.int32).tolist())
        c, s = read_physical(np, physical[0], physical[1], z, n * 262144)
        row.update(physical_counts=c.tolist(), physical_sums=s.tolist(), model=canonical)
        if prior is not None: require(prior.get('model') == canonical, 'MODEL_CHAIN')
    elif prior is not None: require('model' not in prior, 'MODEL_CHAIN')
    row['sha256'] = receipt_sha(row)
    return row


def read_learning_prefix(np, rows, host_rows, *, native=False):
    """Reconstruct receipt chain exactly; inherited host prefix must be verified too."""
    require(len(rows) == len(host_rows) <= 24, 'PREFIX_LENGTH')
    prior = []
    for row, host in zip(rows, host_rows):
        has_model = 'model' in row
        require(not native or has_model, 'NATIVE_RECEIPT_MISSING')
        model = (row['model']['ctrlrange'], row['model']['limited']) if has_model else None
        physical = (row['physical_counts'], row['physical_sums']) if has_model else None
        require(row == learning_receipt(np, row['ticks'], host, prior, physical=physical, model=model), 'LEARNING_RECEIPT')
        prior.append(row)
    return dict(receipt_count=len(prior), last_sha256=prior[-1]['sha256'] if prior else None,
                mastery=None, production_authorized=False)


def attach_held_learning_callbacks(np, jax, controller, callbacks, report, report_path, *, xp, load, track_l, track_a, model=None):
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
        ticks, physical = pending
        record = learning_receipt(np, ticks, host, rows, physical=physical, model=model)
        rows.append(record)
        try:
            require(publish(host) == host['sha256'], 'PUBLISH_HOST')
        except BaseException:
            # The inherited publisher rolls back its in-memory host list on
            # error. Keep both in-memory prefixes aligned, with failed evidence
            # explicitly non-credit; never retry a possibly persisted write.
            if len(report.get('r4_records', [])) < len(rows):
                rows.pop()
            report['r4_learning_failed_publish'] = dict(index=record['index'], host_sha256=host['sha256'], learning=record)
            raise
        actual = json.loads(path.read_bytes())
        require(actual.get('r4_learning_records') == rows and actual.get('r4_records') == report['r4_records'], 'LEARNING_READBACK')
        read_learning_prefix(np, rows, actual['r4_records'], native=model is not None)
        return host['sha256']
    def commit(training, state, epoch, chunk, metrics, all_packed, r4_state, payload):
        nonlocal pending
        try:
            require(not controller.failed and pending is None and 'learning_ticks' in payload
                    and type(epoch) is int and 1 <= epoch <= 6 and type(chunk) is int and 1 <= chunk <= 4, 'LEARNING_COMMIT')
            p = dict(payload)
            cap = (5, 5, 5, 4)[chunk - 1] * 262144
            ticks = read_ticks(np, jax.device_get(p.pop('learning_ticks')), cap)
            physical = None
            if model is not None:
                require({'learning_physical_counts', 'learning_physical_sums'} <= set(p), 'NATIVE_PAYLOAD_MISSING')
                physical = read_physical(np, jax.device_get(p.pop('learning_physical_counts')),
                                         jax.device_get(p.pop('learning_physical_sums')), ticks, cap)
            pending = (ticks, physical)
            controller.commit(training, state, epoch, chunk, metrics, all_packed, r4_state, p)
            require(len(rows) == len(controller.rows), 'LEARNING_COMMIT_EDGE')
        except BaseException:
            controller.failed = True
            raise
        finally:
            pending = None
    def prepare(state, epoch, chunk):
        if model is not None:
            try:
                from . import scphc_r4_variant as v
                v.host_gpu_check(controller.gpu_snapshot())
            except BaseException:
                controller.failed = True
                raise
        return callbacks['r4_prepare_fn'](state, epoch, chunk)
    controller.publish = linked_publish
    return dict(callbacks, r4_prepare_fn=prepare, r4_collect_fn=held_collector_adapter(callbacks['r4_collect_fn'], xp, load=load,
                                                                track_l=track_l, track_a=track_a, model=model),
                r4_commit_fn=commit)


def held_learning_callback_bundle(root, ns, np, jax, optax, monitor, report, persist, joystick_source, *, report_path):
    """Held source composition; never authorize the production constructor."""
    import jax.numpy as xp
    from . import scphc_r4_variant as v, scphc_r3_held as r, scphc_r4q_r3_qualification as q4
    env = ns['r4_constructor_context'].environment
    require(env is not None, 'NATIVE_CONTEXT')
    ranges, limited = q4.model_ranges(np, jax, env.mjx_model)
    model = model_arrays(np, ranges, limited)
    ctl, callbacks = v.held_approved_callback_bundle(root, ns, np, jax, optax, monitor, report, persist,
                                                     joystick_source, report_path=report_path)
    return ctl, attach_held_learning_callbacks(np, jax, ctl, callbacks, report, report_path, xp=xp,
                                               load=r.LOAD, track_l=r.TRACK_L, track_a=r.TRACK_A, model=model)


def read_held_learning_report(root, np, report, *, complete=False):
    """Independently bind inherited exposure prefix plus diagnostic receipt chain."""
    from . import scphc_r4_variant as v
    link = v.mixed_verified_prefix(root, report, complete=complete)
    host = report.get('r4_records', [])
    require('r4_learning_records' in report or (not complete and not host), 'LEARNING_MISSING')
    learning = read_learning_prefix(np, report.get('r4_learning_records', []), host, native=True)
    require(not complete or 'r4_learning_failed_publish' not in report, 'FAILED_PUBLISH_FINAL')
    require(learning['receipt_count'] == link['receipt_count'], 'FINAL_LEARNING_LINK')
    return dict(learning=learning, inherited=link, mastery=None, production_authorized=False)


def held_learning_namespace(root, joystick_source):
    """Private source-only composition over the exact existing HELD namespace.
    No changes to worker/generator source, constructor, markers, PPO or rewards.
    Learning receipts are mandatory in final reader and checkpoint metadata.
    """
    import numpy as np
    from functools import partial
    from . import scphc_r4_variant as v, scphc_r4q_r3_qualification as q4
    ns, sources = v.held_mixed_worker_namespace(root, joystick_source)
    def native_held():
        raise RuntimeError('SCPHC_R4_L1_NATIVE_EXECUTION_HELD')
    context = ns['r4_constructor_context']
    # Reuse exactly the qualified pre-AutoReset sidecars, but never reuse the
    # consumed qualification authorization. Gate is deliberately unconditional.
    context.type_factory = partial(v.held_approved_native_type, root, qualification=True, qualification_gate=native_held)
    ns.update(r4_native_type_factory=context.type_factory, ptr_clear_lat_project_state=q4.strip_state_sidecars)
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
    if all('model' in row for row in learning_rows[start:end]):
        for j, group in enumerate(out):
            group['physical_counts'] = sum(np.asarray(row['physical_counts'], np.int64)[j] for row in learning_rows[start:end]).tolist()
            group['physical_sums'] = sum(np.asarray(row['physical_sums'], np.float64)[j] for row in learning_rows[start:end]).tolist()
    # Inherited IARL reward ledger is global; do not ascribe global reward to anchors.
    metrics = ('iarl_eligible', 'iarl_unsafe_eligible', 'iarl_net', 'iarl_completion_credit')
    components = ('stability', 'placement', 'transfer', 'priority', 'completion')
    reward = {k: sum(row['legacy']['iarl'][k] for row in host) for k in metrics + tuple('iarl_' + c + '_marginal_sum' for c in components)}
    return dict(epoch=epoch, groups=out, global_iarl_reward=reward, relative_R='BLOCKED', mastery=None, production_authorized=False)

# Additive-only payload: inherited h4_chunk sums unroll metrics. No per-unroll
# maximum is passed through that SUM path. Duration here means violating ticks,
# not uninterrupted violation streaks; window mastery is still separate.
NATIVE = {'q4_request': (29,), 'q4_ctrl': (29,), 'q4_joint': (29,),
          'q4_force': (29,), 'q4_demand': (35,), 'q4_applied': (35,),
          'q4_gravcomp': (35,), 'q4_velocity': (3,)}
PHYS_COUNT_SHAPE = (4, 6, 3, 119)  # request/stored: any, low29, high29; signed vy positive
PHYS_SUM_SHAPE = (4, 6, 3, 285)  # request/stored excess 116; abs joint/force/demand/applied/gravcomp 163; velocity/error 6


def model_arrays(np, ctrlrange, limited):
    ranges = np.asarray(ctrlrange); lim = np.asarray(limited)
    require(ranges.shape == (29, 2) and ranges.dtype == np.float32 and np.isfinite(ranges).all()
            and np.all(ranges[:, 0] <= ranges[:, 1]) and lim.shape == (29,) and np.isin(lim, (0, 1)).all(), 'MODEL_SCHEMA')
    return ranges, lim.astype(bool)


def reduce_physical(xp, x, ctrlrange, limited, *, accepted):
    """Native final-solve additive statistics, no extra step or changed reward.
    All observed anchor ticks for physical 'all'; valid no-event rows for
    pre/tail and all velocity stats. Per-actuator count and sum of overshoot.
    """
    p, m, v, level = (x[k] for k in ('ext_pre_profile', 'ext_pre_motion', 'r4_variant', 'sc3_pre_level'))
    sh = p.shape; i = xp.int32; f = xp.float32
    require(accepted.shape == () and accepted.dtype == xp.bool_ and ctrlrange.shape == (29, 2)
            and ctrlrange.dtype == f and limited.shape == (29,) and limited.dtype == xp.bool_, 'PHYSICAL_ABI')
    require(all(x[k].shape == sh + tail and x[k].dtype == f for k, tail in NATIVE.items()), 'NATIVE_FIELDS')
    group = xp.full(sh, -1, i)
    for j, (a, b, c) in enumerate(GROUPS):
        group = xp.where((p == a) & (m == b) & (v == c), i(j), group)
    anchor = ((p == 2) & (m == 5)) | ((p == 3) & (m == 7))
    observed = anchor & (group >= 0) & (level >= 0) & (level <= 5)
    bad = xp.any(anchor & ~observed) | xp.any((v != 0) & ~observed)
    bad = bad | ~xp.all(xp.isfinite(ctrlrange)) | xp.any(ctrlrange[:, 0] > ctrlrange[:, 1])
    for k in NATIVE:
        bad = bad | ~xp.all(xp.isfinite(x[k]))
    req, ctrl = x['q4_request'], x['q4_ctrl']
    lo, hi = ctrlrange[:, 0], ctrlrange[:, 1]
    request_bad = xp.any(limited & ((req < lo) | (req > hi)), axis=-1)
    bad = bad | xp.any(anchor & ((request_bad != (x['r12_ctrl_excess'] > 0)) | xp.any(req != ctrl, axis=-1)))
    age, count, last = (x[k] for k in ('ext_pre_age', 'ext_post_count', 'ext_post_last'))
    good = (x['sc3_pre_outcome'] == 0) & (x['ext_row_executed'] == 0) & (x['iarl_post_valid'] == 1) & (x['ptr_coherent'] == 1)
    for k in ('r12_terminal', 'r12_timeout', 'h4_changed', 'h4_refresh'):
        good = good & (x[k] == 0)
    good = good & (x['ext_row_outcome'] != 3)
    command = xp.stack([x['ptr_pre_native_' + str(j)] for j in range(3)], axis=-1)
    require(command.shape == sh + (3,) and command.dtype == f, 'COMMAND_SCHEMA')
    bad = bad | xp.any(observed & good & ~xp.all(xp.isfinite(command), axis=-1))
    velocity = x['q4_velocity']; aligned = velocity[..., 1] * xp.sign(command[..., 1])
    rel = age - last
    phases = (observed, observed & good & (count == 0) & (age >= 190) & (age <= 199),
              observed & good & (count == 2) & (rel >= 91) & (rel <= 100))
    idx = xp.clip(group * 6 + level, 0, 23).reshape(-1)
    def aggregate(values, mask, dtype):
        width = values.shape[-1]
        weights = xp.where((mask & accepted & ~bad)[..., None], values, 0).reshape(-1, width).astype(dtype)
        z = xp.zeros((24, width), dtype)
        if hasattr(z, 'at'):
            return z.at[idx].add(weights).reshape(4, 6, width)
        xp.add.at(z, idx, weights)
        return z.reshape(4, 6, width)
    counts, sums = [], []
    for phase in phases:
        cc, ss = [], []
        for value in (req,):
            lower = xp.where(limited, xp.maximum(lo - value, f(0)), f(0))
            upper = xp.where(limited, xp.maximum(value - hi, f(0)), f(0))
            flags = xp.concatenate((lower > 0, upper > 0), axis=-1)
            cc.append(aggregate(xp.concatenate((xp.any(flags, axis=-1)[..., None], flags), axis=-1), phase, i))
            ss.append(aggregate(lower, phase, f)); ss.append(aggregate(upper, phase, f))
        # Raw request and stored ctrl equality was checked on every anchor.
        # Reuse the same reductions to avoid nondeterministic float scatter order.
        cc += cc[:]; ss += ss[:]
        for k in ('q4_joint', 'q4_force', 'q4_demand', 'q4_applied', 'q4_gravcomp'):
            ss.append(aggregate(xp.abs(x[k]), phase, f))
        cc.append(aggregate((aligned > 0)[..., None], phase & good, i))
        ss.append(aggregate(velocity, phase & good, f))
        ss.append(aggregate(xp.abs(velocity - command), phase & good, f))
        counts.append(xp.concatenate(cc, axis=-1)); sums.append(xp.concatenate(ss, axis=-1))
    result = xp.stack(counts, axis=2), xp.stack(sums, axis=2)
    bad = bad | ~xp.all(xp.isfinite(result[1]))
    return tuple(xp.where(bad | ~accepted, xp.zeros_like(z), z) for z in result), bad


def read_physical(np, counts, sums, ticks, cap):
    z = read_ticks(np, ticks, cap); c = np.asarray(counts); s = np.asarray(sums)
    require(c.shape == PHYS_COUNT_SHAPE and c.dtype.kind in 'iu' and s.shape == PHYS_SUM_SHAPE
            and s.dtype.kind == 'f' and np.isfinite(s).all(), 'PHYSICAL_PAYLOAD')
    denom = z[..., 1].copy(); denom[:, :, 0] = z[:, :, 0, 0]
    require(np.all((c >= 0) & (c <= denom[..., None])) and np.all(c[..., -1] <= z[..., 1]), 'PHYSICAL_DENOM')
    for k, offset in ((0, 0), (59, 58)):
        any_count = c[..., k]; per = c[..., k+1:k+59]; excess = s[..., offset:offset+58]
        require(np.all(per <= any_count[..., None]) and np.all(any_count <= per.sum(axis=-1))
                and np.all(per[..., :29] + per[..., 29:] <= denom[..., None]), 'CONTROL_COUNTS')
        require(np.all(excess >= 0) and np.array_equal(excess == 0, per == 0), 'CONTROL_SUMS')
    require(np.array_equal(c[:, :, 1:, 0], z[:, :, 1:, 6]) and np.all(c[:, :, 0, 0] >= z[:, :, 0, 6]), 'NATIVE_CONTROL_FLAG_BIND')
    require(np.array_equal(c[..., :59], c[..., 59:118]) and np.array_equal(s[..., :58], s[..., 58:116]), 'REQUEST_STORED_BIND')
    require(np.all(c[:, :, 1:, :].sum(axis=2) <= c[:, :, 0, :]), 'PHYSICAL_PHASE_COUNTS')
    require(np.all(s[..., :279] >= 0) and np.all(s[..., 282:] >= 0), 'PHYSICAL_NONNEGATIVE')
    require(np.all(s[..., :279][denom == 0] == 0) and np.all(s[..., 279:][z[..., 1] == 0] == 0), 'PHYSICAL_EMPTY')
    # Floating reductions need not be bitwise additive across different device trees.
    return c.astype(np.int64), s.astype(np.float64)


def held_generated_audit(source):
    """Read-only structural check of the unchanged production projection.
    Source must originate from the exact admitted inherited generator.
    Avoid version-sensitive tuple/assignment ast.unparse comparisons.
    """
    import ast
    tree = ast.parse(source); compile(tree, '<R4-L1 held PPO>', 'exec')
    hold = 'SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD'
    def raises(node):
        return (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                and isinstance(node.exc.func, ast.Name) and node.exc.func.id == 'RuntimeError'
                and len(node.exc.args) == 1 and isinstance(node.exc.args[0], ast.Constant)
                and node.exc.args[0].value == hold)
    owners = [n for n in tree.body if isinstance(n, ast.FunctionDef) and any(raises(z) for z in n.body)]
    require(len(owners) == 1, 'GEN_HOLD')
    owner = owners[0]; body = owner.body[1:] if ast.get_docstring(owner) else owner.body
    holds = [z for z in body if raises(z)]
    steps = [z for z in body if isinstance(z, ast.FunctionDef) and z.name == 'training_step']
    require(len(holds) == len(steps) == 1 and holds[0].lineno < steps[0].lineno, 'GEN_HOLD_POSITION')
    def scoped(name):
        nodes = [n for n in ast.walk(owner) if isinstance(n, ast.FunctionDef) and n.name == name]
        require(len(nodes) == 1, 'GEN_SCOPE_' + name)
        return ast.get_source_segment(source, nodes[0])
    step = scoped('training_step'); chunk = scoped('h4_chunk')
    anchors = ('r12_bad=jnp.broadcast_to(r4_collect_bad,data.discount.shape)', 'r12_valid=~jnp.any(r12_bad)',
               'tree_leaves((data,training_state,state))', 'r12_valid=jax.lax.pmin', 'def r12_update(_):',
               'norm=running_statistics.update(', 'jax.lax.cond(r12_valid,r12_update,r12_reject,None)',
               'tree_leaves((data,new_training_state,state,metrics))', 'r4_ok=r12_valid&(metrics[\'h4x_finite\']==1)',
               "metrics.update({'r4_'+k:jnp.where(r4_ok,z,jnp.zeros_like(z)) for k,z in r4_payload.items()})",
               'return atomic_batch_carry(jax,jnp,r4_ok,r4_old,r4_new),metrics')
    require(all(step.count(a) == 1 for a in anchors) and [step.index(a) for a in anchors] == sorted(step.index(a) for a in anchors), 'GEN_GUARD_ORDER')
    require("k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_','sc3_','r4_'))" in chunk
            and 'jnp.sum(v,axis=0)' in chunk and "metrics['r12_chunk_failed']" in chunk, 'GEN_SUM_STOP')
    require(source.count('r4_commit_fn(carry[0],carry[1],ext_epoch_index,idx+1,metrics,sc3_payload,r4_state,r4_payload)') == 1
            and source.count("r4_payload={k[3:]:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith('r4_')}") == 1, 'GEN_HOST_PAYLOAD')
    return True


def held_learning_admission_manifest(root, search_path):
    """Target-only source manifest, not runtime authority or B8 waiver."""
    import hashlib, subprocess
    from pathlib import Path
    from importlib.machinery import PathFinder
    from . import scphc_r4_variant as v, scphc_r4q_r3_qualification as q4
    import m463_push_ppo_train as trainer
    root = Path(root).resolve()
    git = lambda *args: subprocess.check_output(['git', *args], cwd=root, timeout=30).decode().strip()
    require(git('branch', '--show-current') == 'experiment/iarl-v1-recovery' and not git('status', '--porcelain', '--untracked-files=no'), 'SOURCE_BRANCH')
    old = v.held_original_admission_manifest(root, search_path); head = git('rev-parse', 'HEAD')
    require(old['head'] == head and trainer.ssrpc_static_no_native(), 'SOURCE_HEAD')
    pins = {}
    for name in ('scphc_r4_learning.py', 'test_scphc_r4_learning.py'):
        path = 'research/active_recovery/' + name; raw = (root / path).read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        require(blob == git('rev-parse', head + ':' + path), 'SOURCE_PIN'); compile(raw, path, 'exec'); pins[name] = blob
    brax = PathFinder.find_spec('brax', search_path); pg = PathFinder.find_spec('mujoco_playground', search_path)
    require(brax is not None and brax.origin and pg is not None and pg.origin, 'SOURCE_DEPENDENCY')
    raw = (Path(brax.origin).resolve().parent / 'training/agents/ppo/train.py').read_bytes()
    source, _ = v.generated_approved_held_source(raw); held_generated_audit(source)
    sha = lambda x: hashlib.sha256(x.encode()).hexdigest()
    require(sha(source) == old['variant_generated_sha256'], 'SOURCE_GENERATOR')
    js = (Path(pg.origin).resolve().parent / '_src/locomotion/g1/joystick.py').read_text()
    ns, sources = held_learning_namespace(root, js); ctx = ns['r4_constructor_context']
    require({k: sha(x) for k, x in sources.items()} == old['mixed_worker_projection_sha256'], 'SOURCE_WORKERS')
    require(ns['held_approved_callback_bundle'] is held_learning_callback_bundle and ns['ptr_clear_lat_project_state'] is q4.strip_state_sidecars
            and ns['r4_native_type_factory'] is ctx.type_factory and ctx.environment is ctx.config is ctx.callbacks is None, 'SOURCE_NAMESPACE')
    try: ctx.type_factory(claim=lambda *a: None)
    except RuntimeError as e: require(str(e) == 'SCPHC_R4_L1_NATIVE_EXECUTION_HELD', 'SOURCE_NATIVE_HOLD')
    else: raise ValueError('R4L1_SOURCE_NATIVE_HOLD')
    require(trainer.ssrpc_static_no_native() and git('rev-parse', 'HEAD') == head and not git('status', '--porcelain', '--untracked-files=no'), 'SOURCE_POST')
    return dict(status='R4_L1_SOURCE_MANIFEST_HELD', head=head, blobs=pins, generator_sha256=sha(source),
                worker_sha256={k: sha(x) for k, x in sources.items()}, inherited=old,
                source_verified=True, production_authorized=False, empirical_b8='HOLD',
                native_verified=False, backward_resource_verified=False, fit=0, native=0, optimizer_updates=0)
