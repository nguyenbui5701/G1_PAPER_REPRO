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
        require(not set(out['payload']) & {'learning_ticks', 'learning_physical_counts', 'learning_physical_sums', 'learning_window_rows', 'learning_window_vy'}, 'DUPLICATE')
        x = out['data'].extras['state_extras']
        z, bad = reduce_ticks(xp, x, load=load, track_l=track_l, track_a=track_a, accepted=~out['bad'])
        payload = dict(out['payload'], learning_ticks=z)
        if model is not None:
            (c, s), physical_bad = reduce_physical(xp, x, xp.asarray(model[0], xp.float32), xp.asarray(model[1], xp.bool_), accepted=~(out['bad'] | bad))
            bad = bad | physical_bad
            payload.update(learning_physical_counts=c, learning_physical_sums=s)
            (w, vy), window_bad = reduce_windows(xp, x, context['start_tick'], load=load, track_l=track_l,
                                                   track_a=track_a, accepted=~(bad | out['bad']))
            bad = bad | window_bad
            payload.update(learning_window_rows=w, learning_window_vy=vy)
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


def learning_receipt(np, counts, host_row, previous, *, physical=None, model=None, windows=None):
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
    if windows is not None:
        require(model is not None, 'WINDOW_MODEL')
        validate_window_records(np, windows, (index-1)%4+1, z, physical=(c,s))
        row['windows'] = windows
    if prior is not None: require(('windows' in prior) == (windows is not None), 'WINDOW_CHAIN')
    row['sha256'] = receipt_sha(row)
    return row


def read_learning_prefix(np, rows, host_rows, *, native=False, windows=False):
    """Reconstruct receipt chain exactly; inherited host prefix must be verified too."""
    require(len(rows) == len(host_rows) <= 24, 'PREFIX_LENGTH')
    prior = []
    for row, host in zip(rows, host_rows):
        has_model = 'model' in row
        require(not native or has_model, 'NATIVE_RECEIPT_MISSING')
        require(not windows or 'windows' in row, 'WINDOW_RECEIPT_MISSING')
        model = (row['model']['ctrlrange'], row['model']['limited']) if has_model else None
        physical = (row['physical_counts'], row['physical_sums']) if has_model else None
        require(row == learning_receipt(np, row['ticks'], host, prior, physical=physical, model=model, windows=row.get('windows')), 'LEARNING_RECEIPT')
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
        ticks, physical, windows = pending
        record = learning_receipt(np, ticks, host, rows, physical=physical, model=model, windows=windows)
        # Reconcile the completed epoch before durable host credit, not only
        # at final checkpoint. An inconsistent window epoch latches STOP.
        if model is not None and record['index'] % 4 == 0:
            epoch_window_evidence(np, rows[-3:] + [record], report['r4_records'][-3:] + [host])
        rows.append(record)
        try:
            require(publish(host) == host['sha256'], 'PUBLISH_HOST')
            actual = json.loads(path.read_bytes())
            require(actual.get('r4_learning_records') == rows and actual.get('r4_records') == report['r4_records'], 'LEARNING_READBACK')
            read_learning_prefix(np, rows, actual['r4_records'], native=model is not None, windows=model is not None)
        except BaseException:
            # The inherited publisher rolls back its in-memory host list on
            # error. Keep both in-memory prefixes aligned, with failed evidence
            # explicitly non-credit; never retry a possibly persisted write.
            if len(report.get('r4_records', [])) < len(rows):
                rows.pop()
            report['r4_learning_failed_publish'] = dict(index=record['index'], host_sha256=host['sha256'], learning=record)
            raise
        return host['sha256']
    def commit(training, state, epoch, chunk, metrics, all_packed, r4_state, payload):
        nonlocal pending
        try:
            require(not controller.failed and pending is None and 'learning_ticks' in payload
                    and type(epoch) is int and 1 <= epoch <= 6 and type(chunk) is int and 1 <= chunk <= 4, 'LEARNING_COMMIT')
            p = dict(payload)
            cap = (5, 5, 5, 4)[chunk - 1] * 262144
            ticks = read_ticks(np, jax.device_get(p.pop('learning_ticks')), cap)
            physical = windows = None
            if model is not None:
                require({'learning_physical_counts', 'learning_physical_sums'} <= set(p), 'NATIVE_PAYLOAD_MISSING')
                physical = read_physical(np, jax.device_get(p.pop('learning_physical_counts')),
                                         jax.device_get(p.pop('learning_physical_sums')), ticks, cap)
                require({'learning_window_rows','learning_window_vy'} <= set(p), 'WINDOW_PAYLOAD_MISSING')
                windows = window_sparse(np, jax.device_get(p.pop('learning_window_rows')),
                                        jax.device_get(p.pop('learning_window_vy')), chunk, ticks, physical=physical)
            pending = (ticks, physical, windows)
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
                from . import scphc_r4_variant as v, scphc_r4q_r3_qualification as q4
                v.host_gpu_check(controller.gpu_snapshot())
                q4.runtime_clock_abi(np, state, initial=(chunk == 1))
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
    learning = read_learning_prefix(np, report.get('r4_learning_records', []), host, native=True, windows=True)
    failure = report.get('r4_learning_failed_publish')
    require(failure is None or (not complete and failure['index'] == len(host)+1), 'FAILED_PUBLISH_UNCERTAIN_PREFIX')
    learning['epochs'] = [epoch_window_evidence(np, report['r4_learning_records'][4*j:4*j+4],
                                               host[4*j:4*j+4]) for j in range(len(host)//4)]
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
    if all('windows' in row for row in learning_rows[start:end]):
        windows = summarize_windows(np, [w for row in learning_rows[start:end] for w in row['windows']])
        for j, group in enumerate(out): group['windows'] = windows[j].tolist()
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
    desired = xp.asarray(((0.,.35,0.),(0.,.175,0.),(0.,-.35,0.),(.15,-.275,0.)), f)[xp.clip(group,0,3)]
    bad = bad | xp.any(observed & good & (~xp.all(xp.isfinite(command), axis=-1) | xp.any(command != desired,axis=-1)))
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
                window_schema=dict(cols=WINDOW_COLS,lanes=8192,phases=2,positions=10),
                source_verified=True, production_authorized=False, empirical_b8='HOLD',
                native_verified=False, backward_resource_verified=False, fit=0, native=0, optimizer_updates=0)

# Exact 10-row window witness. The inherited chunk SUM is lossless because
# the first push cannot occur before age240, and two assignments in a lane
# cannot reach the same phase within a <=160-tick chunk. Count detects alias.
WINDOW_TARGETS = (.35, .175, -.35, -.275)
WINDOW_COLS = 9  # count, tick+1, assignment+1, group+1, level+1, flags, outcome+1, age+1, last+2


def reduce_windows(xp, x, start_tick, *, load, track_l, track_a, accepted):
    i, f = xp.int32, xp.float32
    p, m, v, level = (x[k] for k in ('ext_pre_profile', 'ext_pre_motion', 'r4_variant', 'sc3_pre_level'))
    require(p.ndim == 2 and p.shape[1] == 32 and 0 < p.shape[0] <= 8192, 'WINDOW_SHAPE')
    require(start_tick.shape == () and start_tick.dtype == i, 'WINDOW_CLOCK')
    n = p.shape[0]; group = xp.full(p.shape, -1, i)
    for j, (a, b, c) in enumerate(GROUPS):
        group = xp.where((p == a) & (m == b) & (v == c), i(j), group)
    age, count, last = (x[k] for k in ('ext_pre_age', 'ext_post_count', 'ext_post_last'))
    pending = (x['sc3_pre_outcome'] == 0) & (x['ext_row_executed'] == 0)
    pre = pending & (count == 0) & (age >= 190) & (age <= 199)
    rel = age-last; tail = pending & (count == 2) & (rel >= 91) & (rel <= 100)
    selected = (group >= 0) & (pre | tail)
    good = (x['iarl_post_valid'] == 1) & (x['ptr_coherent'] == 1) & (x['ext_row_outcome'] != 3)
    for k in ('r12_terminal', 'r12_timeout', 'h4_changed', 'h4_refresh'):
        good = good & (x[k] == 0)
    reasons = tuple(x[k] > 0 for k in ('r12_ctrl_excess', 'r12_joint_excess', 'r12_force_excess', 'r12_foot_foot')) + (
        xp.max(x['iarl_post_sample'][..., :2], axis=-1) < load, x['ptr_tilt'] > 15,
        x['iarl_track_l'] < track_l, x['iarl_track_a'] < track_a)
    unsafe = x['iarl_safe'] != 1
    flags = sum(z.astype(i)*(1 << j) for j,z in enumerate(reasons)) + good.astype(i)*256 + unsafe.astype(i)*512
    tick = xp.broadcast_to(start_tick + xp.arange(32, dtype=i), p.shape)
    assignment = tick-age; outcome = x['sc3_post_outcome']; vy = x['q4_velocity'][...,1]
    want = xp.asarray(WINDOW_TARGETS,f)[xp.clip(group,0,3)]
    bad = (start_tick < 0) | (start_tick > 576) | (start_tick % 32 != 0)
    bad = bad | xp.any(selected & ((assignment < 0) | (level < 0) | (level > 5) |
        (outcome < 0) | (outcome > 8) | (tail & (last < 255)) | ~xp.isfinite(vy) |
        (good & ((x['ptr_pre_native_1'] != want) | (unsafe != ((flags & 15) != 0))))))
    pos = xp.where(pre, age-190, rel-91); phase = tail.astype(i)
    lane = xp.broadcast_to(xp.arange(n,dtype=i)[:,None], p.shape)
    idx = xp.clip((lane*2+phase)*10+pos,0,n*20-1).reshape(-1)
    values = xp.stack((xp.ones_like(tick),tick+1,assignment+1,group+1,level+1,flags,outcome+1,age+1,last+2),axis=-1)
    mask = selected & accepted & ~bad
    def scatter(values, width, dtype):
        weights = xp.where(mask[...,None],values,0).reshape(-1,width).astype(dtype)
        z = xp.zeros((n*20,width),dtype)
        if hasattr(z,'at'): return z.at[idx].add(weights).reshape(n,2,10,width)
        xp.add.at(z,idx,weights); return z.reshape(n,2,10,width)
    rows = scatter(values,WINDOW_COLS,i); velocity = scatter(vy[...,None],1,f)[...,0]
    bad = bad | xp.any(rows[...,0]>1)
    return (xp.where(bad,0,rows),xp.where(bad,0,velocity)),bad


def window_sparse(np, rows, velocity, chunk, ticks, *, physical=None):
    r, v = np.asarray(rows), np.asarray(velocity)
    require(r.shape == (8192,2,10,WINDOW_COLS) and r.dtype.kind in 'iu' and v.shape == r.shape[:-1]
            and v.dtype.kind == 'f' and np.isfinite(v).all(), 'WINDOW_PAYLOAD')
    present = r[...,0] == 1
    require(np.isin(r[...,0],(0,1)).all() and not r[~present].any() and not v[~present].any(), 'WINDOW_ALIAS')
    records = [[int(l),int(p),int(k),*map(int,r[l,p,k,1:]),float(v[l,p,k])] for l,p,k in np.argwhere(present)]
    validate_window_records(np,records,chunk,ticks,physical=physical)
    return records


def validate_window_records(np, records, chunk, ticks, *, physical=None):
    require(type(chunk) is int and 1 <= chunk <= 4 and type(records) is list and len(records) <= 8192*20,'WINDOW_RECORDS')
    start, end = (0,160,320,480)[chunk-1],(160,320,480,608)[chunk-1]
    z = np.zeros(SHAPE,np.int64); seen=set()
    velocity=np.zeros((4,6,2,4),np.float64); positive=np.zeros((4,6,2),np.int64)
    for row in records:
        require(type(row) is list and len(row)==12 and all(type(k) is int for k in row[:-1]) and type(row[-1]) is float and np.isfinite(row[-1]),'WINDOW_ROW')
        l,p,k,t,a,g,level,flags,outcome,age,last,vy = row
        require(0<=l<8192 and p in (0,1) and 0<=k<10 and start<=t-1<end and 0<=a-1<=t-1 and 1<=g<=4 and 1<=level<=6 and 0<=flags<1024 and 1<=outcome<=9,'WINDOW_DOMAIN')
        require(t-a==age-1 and (age-1==190+k if p==0 else last-2>=255 and age-1-(last-2)==91+k),'WINDOW_AGE')
        key=(l,p,k);require(key not in seen,'WINDOW_DUPLICATE');seen.add(key)
        b=z[g-1,level-1,p+1];b[0]+=1
        if flags&256:
            require(float(np.float32(vy))==vy,'WINDOW_VELOCITY_F32')
            target=WINDOW_TARGETS[g-1]; aligned=vy*np.sign(target)
            velocity[g-1,level-1,p]+=(vy,abs(vy),abs(vy-float(np.float32(target))),abs(vy)+abs(target))
            positive[g-1,level-1,p]+=aligned>0
            unsafe=bool(flags&512); reason=flags&255
            require(unsafe==bool(reason&15),'WINDOW_UNSAFE')
            b[1]+=1;b[2]+=unsafe;b[3]+=not (unsafe or reason&240);b[4]+=not (unsafe or reason&63);b[5]+=not (reason&192)
            for j in range(8): b[6+j]+=bool(reason&(1<<j))
    require(np.array_equal(z[:,:,1:],np.asarray(ticks)[:,:,1:]),'WINDOW_TICK_BIND')
    if physical is not None:
        c,s=map(np.asarray,physical)
        require(c.shape==PHYS_COUNT_SHAPE and s.shape==PHYS_SUM_SHAPE,'WINDOW_PHYSICAL_SCHEMA')
        require(np.array_equal(positive,c[:,:,1:,-1]),'WINDOW_DIRECTION_COUNT_BIND')
        # Forward-error bound for float32 subtraction/scatter plus <=5 chunk
        # sums, not a new scientific threshold. Host sums use float64.
        n=z[:,:,1:,1].astype(np.float64); u=np.finfo(np.float32).eps/2
        gamma=(n+6)*u/(1-(n+6)*u)
        for j,ref,absolute in ((280,0,1),(283,2,3)):
            expected=velocity[...,ref]; bound=gamma*velocity[...,absolute]+(n+6)*float(np.finfo(np.float32).smallest_subnormal)
            require(np.all(np.abs(s[:,:,1:,j]-expected)<=bound),'WINDOW_VELOCITY_SUM_BIND')
    return True


def summarize_windows(np, records):
    """Independent epoch reconstruction; only full chronological windows score.
    Input is already chunk-validated. No carry crosses an epoch reset.
    """
    groups={}; identities={}; out=np.zeros((4,6,2,6),np.int64)
    for row in records:
        l,p,k,t,a,g,level,flags,outcome,age,last,vy=row
        identity=identities.setdefault((l,a),(g,level))
        require(identity==(g,level),'WINDOW_IDENTITY_EDGE')
        groups.setdefault((l,p,a,g,level),[]).append(row)
    for (l,p,a,g,level),items in groups.items():
        items.sort(key=lambda r:r[2]); b=out[g-1,level-1,p]
        b[0]+=1
        complete=([r[2] for r in items]==list(range(10)) and all(r[7]&256 for r in items)
                  and [r[3] for r in items]==list(range(items[0][3],items[0][3]+10)))
        if p==1: require(len({r[10] for r in items})==1,'WINDOW_LAST_EVENT')
        if not complete: continue
        b[1]+=1; union=0
        for r in items: union |= r[7]
        unsafe=bool(union&512);strict=not (unsafe or union&240)
        b[2]+=strict;b[3]+=not (unsafe or union&63);b[4]+=not (union&192)
        if p==1:
            expected=1 if strict else 2 if unsafe else 3
            require(items[-1][8]-1==expected,'WINDOW_OUTCOME_BIND')
            target=WINDOW_TARGETS[g-1]; signed=np.asarray([r[-1] for r in items],np.float64)*np.sign(target)
            b[5]+=int(signed.mean()>=.5*abs(target) and (signed>0).sum()>=8)
    return out


def epoch_window_evidence(np, learning_rows, host_rows):
    """Four verified chunks only; preserve unobserved and incomplete denominators."""
    require(len(learning_rows)==len(host_rows)==4,'WINDOW_EPOCH_CHUNKS')
    windows=summarize_windows(np,[w for row in learning_rows for w in row['windows']])
    assignments=np.zeros((4,6),np.int64); second=np.zeros(4,np.int64); outcomes=np.zeros((4,6,3),np.int64)
    for host in host_rows:
        p=host['payload']; counts=np.asarray(p['identity_counts'],np.int64)
        require(counts.shape==(2,24,6,2,2,2,9),'WINDOW_EPOCH_HIST')
        for j,(_,motion,variant) in enumerate(GROUPS):
            identity=int(variant!=0); c=counts[identity,motion].sum(axis=(1,2,3))
            assignments[j]+=c[:,0]; outcomes[j]+=c[:,3:6]
            events=np.asarray(p['variant_events' if identity else 'original_events'],np.int64).reshape(24,6,3)
            second[j]+=events[motion,:,1].sum()
    require(np.all(windows[:,:,0,0]<=assignments),'WINDOW_ASSIGNMENTS')
    require(np.all(windows[:,:,1,0].sum(axis=1)<=second),'WINDOW_SECOND_EVENTS')
    require(np.all(windows[:,:,1,1]<=outcomes.sum(axis=-1)) and np.all(windows[:,:,1,2]<=outcomes[:,:,0]),'WINDOW_LEGACY_OUTCOME')
    return dict(counts=windows.tolist(),pre_not_observed=(assignments-windows[:,:,0,0]).tolist(),
                tail_not_observed=(second-windows[:,:,1,0].sum(axis=1)).tolist(),
                relative_R='BLOCKED',mastery=None)


# The following route contract is deliberately source-only. It neither opens
# the root marker nor creates a reservation or executes any worker.
L1_MARKER='H4IARL_V1_SCPHC_R4_L1_GO'
L1_PREDECESSOR='H4IARL_V1_SCPHC_R4Q_R3_GO'
L1_OUTPUT='m463_runs/m470_h4_iarl_v1_scphc_r4_l1'
L1_AUTHORITY='PROPOSED_BOUNDED_CANDIDATE_ONLY_LEARNING_BEFORE_B8'


def controlled_contract():
    return dict(id='H4-IARL-V1-SCPHC-R4-L1',arm='cand',output=L1_OUTPUT,
                lanes=8192,unroll=32,epochs=6,chunks=[5,5,5,4],unrolls=114,
                transitions=29884416,optimizer_updates=4560,exposure_gates=392,scientific_gates=14,
                gpu_total_mib=12288,gpu_peak_fraction_exclusive=.95,additional_native=0,
                fit=0,evaluation=0,calibration=0,ctrl=0,holdout=0,retry=False,
                relative_R='BLOCKED',active_levels='FIXED_B8_HOLD',mastery=None,promotion_authorized=False,
                empirical_b8_exception_approved=False,production_authorized=False)


def canonical_bytes(value):
    import json
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def root_closure_projection(prior, closed, opened, draft):
    """Verify proposed bytes, never write. Must remain a PROPOSED marker."""
    import re,hashlib
    require(draft['authority']==L1_AUTHORITY and draft['production_authorized'] is False,'ROUTE_HELD')
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',prior)
    require(len(lines)==1 and lines[0].startswith((L1_PREDECESSOR+': ').encode()),'ROUTE_PREDECESSOR')
    line=lines[0]+b'\n';require(prior.count(line)==1 and hashlib.sha256(prior).hexdigest()==draft['prior_root_sha256'],'ROUTE_ROOT_PIN')
    require(closed==prior.replace(line,b'',1),'ROUTE_ROOT_CLOSURE')
    require(opened==closed+(L1_MARKER+': ').encode()+canonical_bytes(draft)+b'\n','ROUTE_ROOT_OPEN')
    return True


def controlled_route_draft(manifest, prior_root, source_tree, bootstrap, *, parent_sha256, policy_sha256):
    """Exact prospective admission pins. Not executable authorization."""
    import hashlib,re
    require(manifest['status']=='R4_L1_SOURCE_MANIFEST_HELD' and manifest['production_authorized'] is False
            and manifest['native_verified'] is False and manifest['backward_resource_verified'] is False,'ROUTE_MANIFEST')
    require(all(type(x) is str and re.fullmatch('[0-9a-f]{40}',x) for x in (manifest['head'],source_tree)),'ROUTE_HEAD')
    require(all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in (bootstrap,parent_sha256,policy_sha256,manifest['generator_sha256'])),'ROUTE_PINS')
    contract=controlled_contract();sha=lambda b:hashlib.sha256(b).hexdigest()
    return dict(id=contract['id'],arm='cand',output=L1_OUTPUT,source_head=manifest['head'],source_tree=source_tree,
                prior_root_sha256=sha(prior_root),contract_sha256=sha(canonical_bytes(contract)),
                manifest_sha256=sha(canonical_bytes(manifest)),bootstrap_sha256=bootstrap,parent_sha256=parent_sha256,
                policy_sha256=policy_sha256,generated_sha256=manifest['generator_sha256'],
                authority=L1_AUTHORITY,production_authorized=False)


def controlled_reservation_status(root):
    """Read-only no-retry check. Existing output/outer receipts consume namespace."""
    from pathlib import Path
    root=Path(root).resolve(); out=root/L1_OUTPUT
    require(not out.parent.is_symlink(),'ROUTE_PARENT_SYMLINK')
    paths=(out,Path(str(out)+'_outer.log'),Path(str(out)+'_outer.receipt.json'))
    require(all(not p.exists() and not p.is_symlink() for p in paths),'ROUTE_NAMESPACE_CONSUMED')
    return dict(output=L1_OUTPUT,available=True,production_authorized=False)


def controlled_ppo_entry(*args,**kwargs):
    raise RuntimeError('SCPHC_R4_L1_CONTROLLED_PPO_EXECUTION_HELD')


def target_controlled_draft(root, search_path):
    """Static target composition for the exact predecessor, still not dispatch.
    Caller must not run this as a separate native qualification or training.
    The next distinct owner-authorized entry must integrate these checks once.
    """
    import hashlib, subprocess
    from pathlib import Path
    from . import hard30 as h
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    root=Path(root).resolve()
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root,timeout=30).decode().strip()
    manifest=held_learning_admission_manifest(root,search_path)
    require(git('rev-parse','HEAD')==manifest['head'],'ROUTE_TARGET_HEAD')
    require(git('rev-parse','HEAD:G1_RESEARCH_RULES.md')=='1e9bc4e1988636b2a8f19e49aaae7576c5a201d2','ROUTE_TARGET_ROOT')
    prior=root/'m463_runs/m470_h4_iarl_v1_scphc_r4q_r3'
    for name,pin in (('q4_report.json','20ff9493c11c20f50431edb6cda89491bbde9a83b4577c829a908473b507b0e3'),
                     ('reader.decision.json','9fa535d1fe80a2d1540e02cb30b01f72879d56104cc0bda007cf83fc68260c06')):
        path=prior/name
        require(path.is_file() and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==pin,'ROUTE_PRIOR_'+name)
    require(not prior.is_symlink() and not prior.parent.is_symlink(),'ROUTE_PRIOR_PATH')
    h.parent_evidence(root)
    require(h.PINS[h.FULL]=='e1d50ae82a1ace09ebc4c14767b51eae0adb7ff996e49050b23840d1fb54c7b7'
            and h.PINS[h.POLICY]=='1a24ea02572b57e61f809bb035ca84f7e4e8f45714dc34708ade80c54df61c66','ROUTE_PARENT_PIN')
    controlled_reservation_status(root)
    boot=ssrpc_bootstrap_identity(root)
    require(boot=='afd9a7f1f1cc82040267b9099112b3fbb015e401ecc8677db1f03ccbfdf9d7c1','ROUTE_BOOT_PIN')
    from importlib.machinery import PathFinder
    pg=PathFinder.find_spec('mujoco_playground',search_path)
    require(pg is not None and pg.origin,'ROUTE_TARGET_PLAYGROUND')
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_text()
    ns,workers=held_controlled_namespace(root,js)
    require(ns['ptr_clear_lat_spec']()['output']==L1_OUTPUT and ns['r4_constructor_context'].out==root/L1_OUTPUT,'ROUTE_TARGET_NAMESPACE')
    manifest=dict(manifest,controlled_worker_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in workers.items()})
    return controlled_route_draft(manifest,(root/'G1_RESEARCH_RULES.md').read_bytes(),git('rev-parse','HEAD^{tree}'),boot,
                                  parent_sha256=h.PINS[h.FULL],policy_sha256=h.PINS[h.POLICY])

L1_ROLE='IARL_V1_SCPHC_R4_L1_CHILD_ROLE'
L1_BOOT='IARL_V1_SCPHC_R4_L1_BOOTSTRAP_SHA256'


def project_controlled_workers(sources):
    """Separate held worker/supervisor names. Never project a live entry here."""
    import ast
    out=dict(sources)
    for name, old, new in (
        ('ptr_clear_lat_worker','SCPHC_R4_MIXED_WORKER_EXECUTION_HELD','SCPHC_R4_L1_WORKER_EXECUTION_HELD'),
        ('ptr_clear_lat_runtime_main','SCPHC_R4_MIXED_SUPERVISOR_EXECUTION_HELD','SCPHC_R4_L1_SUPERVISOR_EXECUTION_HELD')):
        src=out[name];before=f"raise RuntimeError('{old}')";after=f"raise RuntimeError('{new}')"
        require(src.count(before)==1 and after not in src,'ROUTE_WORKER_HOLD')
        changed=src.replace(before,after,1);require(changed.replace(after,before,1)==src,'ROUTE_WORKER_REVERSE')
        tree=ast.parse(changed); require(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef) and tree.body[0].name==name,'ROUTE_WORKER_SCOPE')
        body=tree.body[0].body[1:] if ast.get_docstring(tree.body[0]) is not None else tree.body[0].body
        raise_node=body[0]; require(isinstance(raise_node,ast.Raise) and isinstance(raise_node.exc,ast.Call)
            and isinstance(raise_node.exc.func,ast.Name) and raise_node.exc.func.id=='RuntimeError'
            and len(raise_node.exc.args)==1 and isinstance(raise_node.exc.args[0],ast.Constant)
            and raise_node.exc.args[0].value==new,'ROUTE_WORKER_ENTRY')
        compile(tree,'<R4-L1 held worker>','exec');out[name]=changed
    return out


def bind_controlled_namespace(root,ns,sources):
    """Isolate the future L1 route from inherited authorizations and output.
    Compile only; no execution of the worker, no constructor or reservation.
    """
    from pathlib import Path
    root=Path(root).resolve();ctx=ns['r4_constructor_context']
    require(ctx.root==root and ctx.environment is ctx.config is ctx.callbacks is None and not ctx.failed,'ROUTE_CONTEXT')
    original=ns['ptr_clear_lat_spec'];contract=controlled_contract()
    def spec(): return dict(original(),id=contract['id'],output=L1_OUTPUT)
    def authorization(*args,**kwargs): raise RuntimeError('SCPHC_R4_L1_AUTHORIZATION_HELD')
    def reservation(*args,**kwargs): raise RuntimeError('SCPHC_R4_L1_RESERVATION_HELD')
    ctx.out=root/L1_OUTPUT;ctx.authorize=authorization;ctx.reservation=reservation
    ns.update(PTR_CLEAR_LAT_OUT=Path(L1_OUTPUT),PTR_CLEAR_LAT_ROLE=L1_ROLE,PTR_CLEAR_LAT_BOOT=L1_BOOT,
              ptr_clear_lat_spec=spec,ptr_clear_lat_authorization=authorization,ptr_clear_lat_reservation=reservation,
              ptr_clear_lat_validate_inputs=authorization)
    workers=project_controlled_workers(sources)
    for name in ('ptr_clear_lat_worker','ptr_clear_lat_runtime_main'):
        exec(compile(workers[name],'<R4-L1 held '+name+'>','exec'),ns)
        require(ns[name].__globals__ is ns,'ROUTE_WORKER_NAMESPACE')
    return ns,workers


def held_controlled_namespace(root,joystick_source):
    ns,sources=held_learning_namespace(root,joystick_source)
    return bind_controlled_namespace(root,ns,sources)
