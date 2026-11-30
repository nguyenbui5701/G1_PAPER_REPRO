"""M40 held integration; no constructor admission or runtime authorization."""
import hashlib
import math
from functools import lru_cache
from . import held as h

V3_GENERATED_SHA = 'ee18db4c1059b9b87ddc8e40c4d9ffca9c49aace5ac684d4546d871cdcfa8753'
ENV_BLOB = '75edda0bd11461e2380fb013a9c4a5be3d73a059'
REPLAY_BLOB = '6ed594581b4ef88e6f601e05c4e4182f08c3db2e'
ROWS = 8192 * 32
VISITS = ROWS * 5
GROUPS = ('all', 'unsafe', *h.BITS)
PENDING = ('pending_progress_pos', 'pending_progress_neg',
           'pending_reserve_pos', 'pending_reserve_neg')

SHADOW_EDITS = (
    ('  if normalize_advantage:\n',
     '  raw_advantages = advantages\n'
     '  _, base_raw = compute_gae(\n'
     '      truncation=truncation, termination=termination,\n'
     "      rewards=data.extras['state_extras']['ptr_clear_delivered'] * reward_scaling,\n"
     '      values=baseline, bootstrap_value=bootstrap_value,\n'
     '      lambda_=gae_lambda, discount=discounting)\n'
     '  base_normalized = base_raw\n'
     '  if normalize_advantage:\n'
     '    base_normalized = (base_raw - base_raw.mean()) / (base_raw.std() + 1e-8)\n'),
    ('  return total_loss, {\n',
     '  credit_aux = _lc_metrics(jnp, jax.lax.stop_gradient,\n'
     "      data.extras['state_extras']['iarl_lc_credit_tag'], raw_advantages,\n"
     '      advantages, rho_s, clipping_epsilon)\n'
     '  credit_aux.update(_lc_shadow(jnp, jax.lax.stop_gradient,\n'
     "      data.extras['state_extras']['iarl_lc_credit_tag'], raw_advantages,\n"
     '      advantages, base_raw, base_normalized))\n'
     '  return total_loss, {\n      **credit_aux,\n'),
)


def masks(xp, tag):
    has = lambda name: (tag & h.BITS[name]) != 0
    return dict(all=xp.ones_like(tag, dtype=bool), unsafe=has('eligible') & ~has('safe'),
                **{k: has(k) for k in h.BITS})


def shadow_metrics(xp, stop_gradient, tag, raw, normalized, base_raw, base_normalized):
    if not (tag.dtype == xp.int32 and tag.shape == raw.shape == normalized.shape == base_raw.shape == base_normalized.shape):
        raise RuntimeError('LC_SHADOW_SHAPE')
    tag, raw, normalized, base_raw, base_normalized = map(stop_gradient, (tag, raw, normalized, base_raw, base_normalized))
    good = xp.isfinite(base_raw) & xp.isfinite(base_normalized)
    out = {'lc_loss_shadow_nonfinite_visits': xp.sum(~good, dtype=xp.int32)}
    for name, mask in masks(xp, tag).items():
        stem = 'lc_loss_' + name + '_'
        for key, v in (('base_raw_sum', base_raw), ('base_normalized_sum', base_normalized),
                       ('raw_difference_sum', raw-base_raw), ('normalized_difference_sum', normalized-base_normalized)):
            out[stem+key] = xp.sum(xp.where(mask, v, 0), dtype=xp.float32)
        out[stem+'normalized_positive_switch'] = xp.sum(mask & ((normalized > 0) != (base_normalized > 0)), dtype=xp.int32)
    return out


@lru_cache(maxsize=1)
def build_shadow_loss():
    from brax.training.agents.ppo import losses
    return h._build(losses, 'compute_ppo_loss', h.BRAX_LOSSES_BLOB, SHADOW_EDITS,
                    {'_lc_metrics': h.credit_metrics, '_lc_shadow': shadow_metrics})


@lru_cache(maxsize=1)
def transition():
    return h.build_reward()


def make_environment(base, xp, r11_sample):
    from ..v3 import env
    factory = h._build(env, 'make_environment', ENV_BLOB, (), {'transition': transition()})
    # Original V3 factory's constructor remains hard-held. No legacy mutation.
    return factory(base, xp, r11_sample)


@lru_cache(maxsize=1)
def replay_fn():
    from ..v3 import instrumentation
    return h._build(instrumentation, 'replay', REPLAY_BLOB, (), {'transition': transition()})


def replay(*args):
    return replay_fn()(*args)


def bind_credit(xp, data, derived):
    o, values, old = derived
    extras = data.extras['state_extras']
    if h.CREDIT_KEY in extras:
        raise RuntimeError('LC_TAG_REUSE')
    tag, bad = h.build_credit_tag(xp, o, values, data.reward, extras['ptr_clear_delivered'])
    reason, bad_reason = h.safety_reason_mask(xp, extras, values['safe'])
    return data._replace(extras={**data.extras, 'state_extras': {**extras, h.CREDIT_KEY: tag}}), bad | bad_reason, tag, reason


def census(xp, o, values, old, x, tag, reason):
    count = lambda q: xp.sum(q, dtype=xp.int32)
    total = lambda q, v: xp.sum(xp.where(q, v, 0), dtype=xp.float32)
    groups = masks(xp, tag)
    e, safe, pending = (groups[k] for k in ('eligible', 'safe', 'pending'))
    first = pending & (old['cycle_unsafe'] == 0) & (reason != 0)
    out = h.safety_census(xp, reason, o, old)
    for k, q in groups.items():
        out['lc_tag_'+k+'_rows'] = count(q)
    for k in PENDING:
        out['lc_'+k] = count(pending & groups[k[len('pending_'):]])
    for i, key in enumerate(h.SAFETY_FIELDS):
        flag = (reason & (1 << i)) != 0
        for name, q in (('eligible', e), ('first', first)):
            out[f'lc_native_{name}_{i}_count'] = count(q & flag)
            out[f'lc_native_{name}_{i}_sum'] = total(q & flag, x[key])
        for phase in range(6):
            out[f'lc_first_phase_{phase}_{i}'] = count(first & flag & (o['step_phase'] == phase))
        for motion in range(6):
            out[f'lc_first_motion_{motion}_{i}'] = count(first & flag & (x['h4_motion'] == motion))
        for kind in range(3):
            out[f'lc_first_assoc_{kind}_{i}'] = count(first & flag & (values['event_kind'] == kind))
    complete = (o['attain'] & 4) != 0
    sc = o['cycle_confirm_safe']
    out.update(lc_complete_no_episode_confirmation=count(complete & (old['used'] == 0) & (o['confirmed'] == 0)),
               lc_second_chain_open=count((o['open_reason'] > 0) & (old['opens'] == 1)),
               lc_risk_block_unarmed=count(o['open_block'] == 1),
               lc_risk_block_open_cap=count(o['open_block'] == 2),
               lc_progress_cap_block=count(safe & (old['positive_used'] >= xp.float32(.05)) & (o['risk_pre'] > o['risk_post'])),
               lc_reserve_cap_block=count(safe & (old['reserve_used'] >= xp.float32(.03)) & (o['reserve_pre'] > o['reserve_post'])),
               lc_cycle_frozen_risk_improved=count(sc & (o['cycle_c0'] > o['cycle_cend'])),
               lc_cycle_frozen_reserve_improved=count(sc & (o['cycle_q0'] > o['cycle_qend'])),
               lc_risk_improves_ang_speed_increases=count(e & (o['risk_pre'] > o['risk_post']) & (values['post_root_ang_norm'] > values['pre_root_ang_norm'])),
               lc_reserve_improves_height_drops=count(e & (o['reserve_pre'] > o['reserve_post']) & (values['post_root_z'] < values['pre_root_z'])))
    contiguous = e[:,1:] & e[:,:-1] & (o['row_age'][:,1:] == o['row_age'][:,:-1] + 1)
    out['lc_contiguous_pairs'] = count(contiguous)
    for name in ('progress', 'reserve'):
        v = o['marginal_'+name]
        out['lc_'+name+'_sign_flip'] = count(contiguous & (((v[:,1:] > 0) & (v[:,:-1] < 0)) | ((v[:,1:] < 0) & (v[:,:-1] > 0))))
    return out


def reduce_replay(xp, reward, x, bad, valid, derived, tag, reason):
    from ..v3.instrumentation import reduce_replay as original
    o, values, old = derived
    result = original(xp, reward, x, bad, valid, derived)
    extra = census(xp, o, values, old, x, tag, reason)
    if set(result) & set(extra):
        raise RuntimeError('LC_REDUCER_DUPLICATE')
    result.update({k: xp.where(valid, v, xp.zeros_like(v)) for k, v in extra.items()})
    return result


TRAIN_EDITS = (
    ('  from research.active_recovery.v3.runtime import generated_guard\n'
     '  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n',
     "  raise RuntimeError('IARL_LC_GENERATED_EXECUTION_HOLD')\n"),
    ('  loss_fn = functools.partial(\n      ppo_losses.compute_ppo_loss,\n',
     '  from research.active_recovery.lc.integration import build_shadow_loss\n'
     '  loss_fn = functools.partial(\n      build_shadow_loss(),\n'),
    ('    from research.active_recovery.v3.instrumentation import replay,reduce_replay,root_endpoint\n',
     '    from research.active_recovery.lc.integration import replay,reduce_replay,bind_credit\n'
     '    from research.active_recovery.v3.instrumentation import root_endpoint\n'),
    ('    r12_valid=~jnp.any(r12_bad)\n',
     '    data,lc_bad,lc_tag,lc_reason=bind_credit(jnp,data,iarl_derived)\n'
     '    r12_bad=r12_bad|lc_bad\n    r12_valid=~jnp.any(r12_bad)\n'),
    ('    coverage.update(reduce_replay(jnp,data.reward,r12_extra,r12_bad,r12_valid,iarl_derived))\n',
     '    coverage.update(reduce_replay(jnp,data.reward,r12_extra,r12_bad,r12_valid,iarl_derived,lc_tag,lc_reason))\n'
     "    for k in tuple(metrics):\n      if k.startswith('lc_loss_'):\n        metrics[k]=jnp.sum(metrics[k])\n"),
    ("    h4x_finite = jnp.asarray(True)\n", "    h4x_finite = (metrics['lc_loss_nonfinite_visits']==0) & (metrics['lc_loss_shadow_nonfinite_visits']==0)\n"),
    ("      if k.startswith('iarl3_'):\n", "      if k.startswith(('iarl3_','lc_')):\n"),
    ("if k.startswith('iarl3_')}\n", "if k.startswith(('iarl3_','lc_'))}\n"),
)


def make_held_source(v3_generated):
    if hashlib.sha256(v3_generated.encode()).hexdigest() != V3_GENERATED_SHA:
        raise RuntimeError('LC_V3_GENERATED_PIN')
    result = h.project(v3_generated, TRAIN_EDITS)
    compile(result, '<IARL-LC held>', 'exec')
    if result.count("raise RuntimeError('IARL_LC_GENERATED_EXECUTION_HOLD')") != 1:
        raise RuntimeError('LC_HOLD')
    return result


def lc_schema():
    keys = {'lc_loss_nonfinite_visits', 'lc_loss_shadow_nonfinite_visits',
            *('lc_'+k for k in PENDING),
            *('lc_tag_'+g+'_rows' for g in GROUPS)}
    for g in GROUPS:
        keys.update('lc_loss_'+g+'_'+k for k in (
            'visits','raw_sum','normalized_sum','positive','clipped','ratio_sum',
            'base_raw_sum','base_normalized_sum','raw_difference_sum',
            'normalized_difference_sum','normalized_positive_switch'))
    for i in range(16):
        keys.update(f'lc_safety_{g}_{i}' for g in ('eligible','pending','first'))
        keys.update(f'lc_safety_phase_{p}_{i}' for p in range(6))
    for i in range(4):
        for g in ('eligible','first'):
            keys.update(f'lc_native_{g}_{i}_{k}' for k in ('count','sum'))
        for g,n in (('phase',6),('motion',6),('assoc',3)):
            keys.update(f'lc_first_{g}_{j}_{i}' for j in range(n))
    keys.update('lc_'+k for k in (
        'complete_no_episode_confirmation','second_chain_open','risk_block_unarmed','risk_block_open_cap',
        'progress_cap_block','reserve_cap_block','cycle_frozen_risk_improved','cycle_frozen_reserve_improved',
        'risk_improves_ang_speed_increases','reserve_improves_height_drops','contiguous_pairs',
        'progress_sign_flip','reserve_sign_flip'))
    return keys


def req(ok, name):
    if not bool(ok):
        raise RuntimeError('LC_'+name)


def validate_lc(metrics, legacy, rollouts):
    req(set(metrics) == lc_schema(), 'METRIC_SCHEMA')
    req(type(rollouts) is int and 1 <= rollouts <= 5, 'ROLLOUTS')
    v = {k: float(x) for k,x in metrics.items()}
    req(all(math.isfinite(x) for x in v.values()), 'METRIC_FINITE')
    n = lambda k: v['lc_'+k]
    l = lambda k: legacy['iarl3_'+k]
    cap = ROWS*rollouts
    for k,x in v.items():
        if not k.endswith('_sum'):
            req(x == int(x) and 0 <= x <= (VISITS*rollouts if k.startswith('lc_loss_') else cap), 'COUNT '+k)
        elif k.startswith('lc_native_') or k.endswith('_ratio_sum'):
            req(x >= 0, 'NONNEGATIVE '+k)
    req(n('loss_nonfinite_visits') == n('loss_shadow_nonfinite_visits') == 0, 'NONFINITE_LOSS')
    req(l('committed') == rollouts and all(l(k) == 0 for k in ('bad','forbidden','rejected','rejected_bad_rows')), 'UNCOMMITTED')
    cross = dict(all=cap, unsafe=l('unsafe_eligible'), eligible=l('eligible'),
                 safe=l('eligible')-l('unsafe_eligible'), pending=l('cycle_pending_rows'),
                 progress_pos=l('progress_marginal_pos'), progress_neg=l('progress_marginal_neg'),
                 reserve_pos=l('reserve_marginal_pos'), reserve_neg=l('reserve_marginal_neg'),
                 transfer_pos=l('positive_transfer'), final_pos=l('final_marginal_pos'), confirm_safe=l('cycle_safe'))
    for g in GROUPS:
        rows = n('tag_'+g+'_rows')
        req(rows <= cap and (g not in cross or rows == cross[g]), 'TAG_CROSS '+g)
        visits = n('loss_'+g+'_visits')
        req(visits == rows*5, 'VISIT_CONSERVATION '+g)
        for k in ('positive','clipped','normalized_positive_switch'):
            req(n('loss_'+g+'_'+k) <= visits, 'VISIT_BOUND '+g+' '+k)
        if visits == 0:
            req(all(x == 0 for k,x in v.items() if k.startswith('lc_loss_'+g+'_')), 'EMPTY_GROUP '+g)
    req(n('tag_net_pos_rows')+n('tag_net_neg_rows') == l('net'), 'NET_PARTITION')
    for name in ('progress','reserve'):
        for sign in ('pos','neg'):
            req(n('pending_'+name+'_'+sign) <= n('tag_'+name+'_'+sign+'_rows'), 'PENDING_CREDIT')
        req(n('pending_'+name+'_pos')+n('pending_'+name+'_neg') <= cross['pending'], 'PENDING_PARTITION')
    req(sum(n(f'safety_eligible_{i}') for i in range(16)) == cross['eligible'] and
        n('safety_eligible_0') == cross['safe'] and
        sum(n(f'safety_pending_{i}') for i in range(16)) == cross['pending'] and
        n('safety_first_0') == 0, 'SAFETY_PARTITION')
    for i in range(16):
        req(n(f'safety_first_{i}') <= n(f'safety_pending_{i}') <= n(f'safety_eligible_{i}'), 'SAFETY_SUBSET')
        req(sum(n(f'safety_phase_{p}_{i}') for p in range(6)) == n(f'safety_eligible_{i}'), 'SAFETY_PHASE')
    for i in range(4):
        for g in ('eligible','first'):
            count = n(f'native_{g}_{i}_count')
            req(count == sum(n(f'safety_{g}_{j}') for j in range(16) if j & (1<<i)), 'NATIVE_REASON')
            req(count != 0 or n(f'native_{g}_{i}_sum') == 0, 'NATIVE_EMPTY')
        for g,nn in (('phase',6),('motion',6),('assoc',3)):
            req(sum(n(f'first_{g}_{j}_{i}') for j in range(nn)) == n(f'native_first_{i}_count'), 'FIRST_PARTITION')
    req(n('complete_no_episode_confirmation') <= l('complete') and n('second_chain_open') <= l('open') and
        n('risk_block_unarmed') == l('block_1') and n('risk_block_open_cap') == l('block_2'), 'CHAIN')
    req(n('cycle_frozen_risk_improved') <= cross['confirm_safe'] and n('cycle_frozen_reserve_improved') <= cross['confirm_safe'], 'FROZEN_CYCLE')
    for k in ('progress_cap_block','reserve_cap_block'):
        req(n(k) <= cross['safe'], 'CAP_BOUND')
    for k in ('risk_improves_ang_speed_increases','reserve_improves_height_drops','contiguous_pairs'):
        req(n(k) <= cross['eligible'], 'RECOVERABILITY_BOUND')
    req(n('progress_sign_flip') <= n('contiguous_pairs') and n('reserve_sign_flip') <= n('contiguous_pairs'), 'OSCILLATION_BOUND')
    return True


def attach_lc_chunk(row, rollouts):
    """Attach after the unchanged V3 chunk callback; exact sums, never means."""
    req('lc' not in row, 'CHUNK_REUSE')
    seq = tuple(rollouts)
    expected = (5,5,5,4)[(row['index']-1)%4]
    req(len(seq) == expected, 'CHUNK_ROLLOUT_COUNT')
    for m in seq:
        validate_lc({k:x for k,x in m.items() if k.startswith('lc_')}, m, 1)
    values = {k: (math.fsum(float(m[k]) for m in seq) if k.endswith('_sum') else sum(int(m[k]) for m in seq)) for k in sorted(lc_schema())}
    validate_lc(values, row['iarl3'], expected)
    return dict(row, lc=values)


def half_nonzero():
    from ..v3.ledger import HALF_NONZERO
    return tuple(k for k in HALF_NONZERO if k not in ('cycle_progress_marginal_pos','cycle_reserve_marginal_pos')) + PENDING


def exposure(rows, epochs):
    """Prospective LC only. Reuse V3 conservation, not its historical decision."""
    from ..v3.ledger import validate_epochs
    from m463_push_ppo_train import ptr_clear_read_ledgers
    total, halves = validate_epochs(rows, epochs)
    for idx,row in enumerate(rows):
        validate_lc(row['lc'], row['iarl3'], (5,5,5,4)[idx%4])
    report = ptr_clear_read_ledgers(rows, epochs)
    checks = report['checks']
    if len(checks) != 35 or any(k.startswith('lc_') for k in checks):
        raise RuntimeError('LC_CORE_GATES')
    new = dict(lc_nominal_floor=report['totals']['broad']['m463_h4_class_0_steps_per_rollout'] >= 1977625,
               lc_eligible_total=total['iarl3_eligible'] >= 10000,
               lc_forbidden_zero=all(total['iarl3_'+k] == 0 for k in ('bad','forbidden','rejected','rejected_bad_rows')))
    for j, half in enumerate(halves, 1):
        chunk = rows[(j-1)*4:j*4]
        new[f'lc_eligible_half_{j}'] = half['iarl3_eligible'] >= 1000
        for k in half_nonzero():
            n = sum(row['lc']['lc_'+k] for row in chunk) if k in PENDING else half['iarl3_'+k]
            new[f'lc_{k}_half_{j}'] = n > 0
        if half['iarl3_positive_transfer'] > half['iarl3_cycle_safe']:
            raise RuntimeError('LC_SAFE_TRANSFER')
    for m in (0,3):
        for k in (1,2):
            new[f'lc_net_{m}_{k}'] = total[f'iarl3_net_{m}_{k}'] > 0
    if len(new) != 55 or set(checks) & set(new):
        raise RuntimeError('LC_GATE_INVENTORY')
    checks.update(new)
    report.update(iarl_lc_schema='LC1', iarl3=total, iarl3_halves=halves,
                  decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE')
    return report
