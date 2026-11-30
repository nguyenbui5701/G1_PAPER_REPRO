"""M40 held credit helpers. No native environment, PPO dispatch, or runtime GO.

These projections must be integrated into a separate, qualified M40 namespace.
Frozen V3 and installed Brax source are never edited in place.
"""
import ast
import hashlib
from pathlib import Path

V3_REWARD_BLOB = '4b12ad082c9ae8808d680bf52cc01a79d5469c68'
BRAX_LOSSES_BLOB = '93d0b1e39a610d55a5a8ed5d5027fc8684945417'
CREDIT_KEY = 'iarl_lc_credit_tag'
REWARD_EDITS = (
    ('    S=xp.where(safe_confirm,cycle_s,xp.where(pending|start,f(0),ordinary_s)).astype(f)\n',
     '    S=ordinary_s.astype(f)\n'),
    ('    B=xp.where(safe_confirm,cycle_b,xp.where(pending|start,f(0),ordinary_b)).astype(f)\n',
     '    B=ordinary_b.astype(f)\n'),
)
LOSS_EDITS = (
    ('  if normalize_advantage:\n',
     '  raw_advantages = advantages\n  if normalize_advantage:\n'),
    ('  return total_loss, {\n',
     '  credit_aux = _lc_metrics(jnp, jax.lax.stop_gradient,\n'
     "      data.extras['state_extras']['iarl_lc_credit_tag'], raw_advantages,\n"
     '      advantages, rho_s, clipping_epsilon)\n'
     '  return total_loss, {\n      **credit_aux,\n'),
)
BITS = dict(eligible=1, safe=2, pending=4, progress_pos=8, progress_neg=16,
            reserve_pos=32, reserve_neg=64, transfer_pos=128, final_pos=256,
            confirm_safe=512, net_pos=1024, net_neg=2048)
SAFETY_FIELDS = ('r12_joint_excess', 'r12_ctrl_excess', 'r12_force_excess', 'r12_foot_foot')


def git_blob(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode('ascii') + b'\0' + raw).hexdigest()


def project(source, edits):
    out = source
    for before, after in edits:
        if out.count(before) != 1:
            raise RuntimeError('LC_SOURCE_EDIT_COUNT')
        out = out.replace(before, after, 1)
    restored = out
    for before, after in reversed(edits):
        if restored.count(after) != 1:
            raise RuntimeError('LC_SOURCE_REVERSE_COUNT')
        restored = restored.replace(after, before, 1)
    if restored != source:
        raise RuntimeError('LC_SOURCE_REVERSE_IDENTITY')
    return out


def _build(module, name, expected_blob, edits, extra=None):
    raw = Path(module.__file__).read_bytes()
    if git_blob(raw) != expected_blob:
        raise RuntimeError('LC_SOURCE_BLOB_MISMATCH')
    source = raw.decode('utf-8')
    tree = ast.parse(source)
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise RuntimeError('LC_SOURCE_FUNCTION_COUNT')
    body = ''.join(source.splitlines(keepends=True)[matches[0].lineno-1:matches[0].end_lineno])
    transformed = project(body, edits)
    ast.parse(transformed)
    scope = dict(vars(module))
    scope.update(extra or {})
    exec(compile(transformed, '<M40-held-' + name + '>', 'exec'), scope)
    return scope[name]


def build_reward():
    from ..v3 import reward
    return _build(reward, 'transition', V3_REWARD_BLOB, REWARD_EDITS)


def build_loss():
    from brax.training.agents.ppo import losses
    return _build(losses, 'compute_ppo_loss', BRAX_LOSSES_BLOB, LOSS_EDITS,
                  {'_lc_metrics': credit_metrics})


def build_credit_tag(xp, o, values, reward, base):
    """Derived from guarded replay before SGD; never inserted into actor obs."""
    eligible = o['eligible'] == 1
    safe = eligible & (values['safe'] == 1)
    delta = reward - base
    masks = dict(eligible=eligible, safe=safe,
        pending=eligible & (o['cycle_before'] | o['cycle_start']),
        progress_pos=eligible & (o['marginal_progress'] > 0),
        progress_neg=eligible & (o['marginal_progress'] < 0),
        reserve_pos=eligible & (o['marginal_reserve'] > 0),
        reserve_neg=eligible & (o['marginal_reserve'] < 0),
        transfer_pos=eligible & (o['marginal_placement'] > 0) & (o['marginal_transfer'] > 0),
        final_pos=eligible & (o['marginal_final'] > 0),
        confirm_safe=eligible & o['cycle_confirm_safe'],
        net_pos=eligible & (delta > 0), net_neg=eligible & (delta < 0))
    tag = xp.zeros_like(reward, dtype=xp.int32)
    for name, bit in BITS.items():
        if masks[name].shape != reward.shape:
            raise RuntimeError('LC_CREDIT_MASK_SHAPE')
        tag = tag | xp.where(masks[name], xp.int32(bit), xp.int32(0))
    positive = masks['progress_pos'] | masks['reserve_pos'] | masks['transfer_pos'] | masks['final_pos'] | masks['net_pos']
    invalid = (~xp.isfinite(reward) | ~xp.isfinite(base) | ~xp.isfinite(delta) |
               (reward != o['delivered']) | (~eligible & (delta != 0)) |
               (positive & ~safe) | (masks['transfer_pos'] & ~masks['confirm_safe']))
    return tag, invalid


def safety_reason_mask(xp, extras, safe):
    """Existing actual native flags; codes 0..15 form disjoint bins."""
    mask = xp.zeros_like(safe, dtype=xp.int32)
    invalid = (safe != 0) & (safe != 1)
    for i, key in enumerate(SAFETY_FIELDS):
        v = extras[key]
        if v.shape != safe.shape:
            raise RuntimeError('LC_SAFETY_SHAPE')
        invalid = invalid | ~xp.isfinite(v) | (v < 0)
        mask = mask | xp.where(v > 0, xp.int32(1 << i), xp.int32(0))
    invalid = invalid | ((mask == 0) != (safe == 1))
    return mask, invalid


def safety_census(xp, reason, o, old):
    """Per-rollout counts; first unsafe uses actual prior cycle carry."""
    e = o['eligible'] == 1
    pending = e & (o['cycle_before'] | o['cycle_start'])
    first = pending & (old['cycle_unsafe'] == 0) & (reason != 0)
    phase = o['step_phase']
    metrics = {}
    for i in range(16):
        for label, row in (('eligible', e), ('pending', pending), ('first', first)):
            metrics[f'lc_safety_{label}_{i}'] = xp.sum(row & (reason == i), dtype=xp.int32)
        for k in range(6):
            metrics[f'lc_safety_phase_{k}_{i}'] = xp.sum(e & (phase == k) & (reason == i), dtype=xp.int32)
    return metrics


def credit_metrics(xp, stop_gradient, tag, raw, normalized, rho, epsilon):
    """Read-only actual loss aux; sum visits, not unique transitions.

    Counts/sums must be reduced BEFORE any legacy mean aggregation.
    No recomputation of GAE, network forward, or gradient.
    """
    if tag.dtype != xp.int32 or not (tag.shape == raw.shape == normalized.shape == rho.shape):
        raise RuntimeError('LC_LOSS_TELEMETRY_SHAPE')
    tag, raw, normalized, rho = map(stop_gradient, (tag, raw, normalized, rho))
    has = lambda k: (tag & BITS[k]) != 0
    groups = dict(all=xp.ones_like(tag, dtype=bool), unsafe=has('eligible') & ~has('safe'))
    groups.update({k: has(k) for k in BITS})
    clipped = ((normalized > 0) & (rho > 1 + epsilon)) | ((normalized < 0) & (rho < 1 - epsilon))
    good = xp.isfinite(raw) & xp.isfinite(normalized) & xp.isfinite(rho)
    out = {'lc_loss_nonfinite_visits': xp.sum(~good, dtype=xp.int32)}
    for name, mask in groups.items():
        stem = 'lc_loss_' + name + '_'
        out[stem+'visits'] = xp.sum(mask, dtype=xp.int32)
        out[stem+'raw_sum'] = xp.sum(xp.where(mask, raw, 0), dtype=xp.float32)
        out[stem+'normalized_sum'] = xp.sum(xp.where(mask, normalized, 0), dtype=xp.float32)
        out[stem+'positive'] = xp.sum(mask & (normalized > 0), dtype=xp.int32)
        out[stem+'clipped'] = xp.sum(mask & clipped, dtype=xp.int32)
        out[stem+'ratio_sum'] = xp.sum(xp.where(mask, rho, 0), dtype=xp.float32)
    return out
