"""R6B7 held diagnostic predictor admission/scoring; never a production gate."""
import numpy as np
from . import probe, r6b6_qualification as support

REPORT_SHA = 'eea29390f20435e30d0dce80ddd88bcd13fd62887f27df5175d919c85e35a73b'
COUNTS = {'train': {'ordinary': 1024, 'recovery': 538},
          'validation': {'ordinary': 512, 'recovery': 267},
          'test': {'ordinary': 512, 'recovery': 252}}


def prepare(out):
    """Reopen pinned seven-block diagnostic; never read as production PPO replay."""
    raw, meta, split, role, scale, admission = support.diagnostic_learning_inputs(out)
    probe.require(admission['report_sha256'] == REPORT_SHA and
                  admission['D01'] is admission['fit_authorized'] is
                  admission['production_release_ready'] is False, 'R6B7_PIN')
    ordinary, recovery, counts, ok = probe.support(meta, split, role)
    probe.require(ok and counts == COUNTS and len(raw) == 3105, 'R6B7_SUPPORT')
    target = probe.target(raw, scale)
    return raw, meta, split, role, scale, target


def train_inputs(raw, split, z, target):
    """Slice before handing arrays to the existing held train-only kernel."""
    probe.require(z.shape == (len(raw), 64) and z.dtype == np.float32 and
                  np.isfinite(z).all() and target.shape == (len(raw), 67) and
                  target.dtype == np.float32 and np.isfinite(target).all() and
                  split.shape == (len(raw),) and
                  np.all(np.isin(split, ('train', 'validation', 'test'))), 'R6B7_INPUT')
    train = split == 'train'
    probe.require(int(train.sum()) == 1562, 'R6B7_TRAIN_COUNT')
    return z[train].copy(), raw[train, 103:132].copy(), target[train].copy()


def score_pair(raw, meta, split, role, z, scale, state_head, action_head):
    """Score two offline heads, never pretend a random online head is learned."""
    ordinary, recovery, counts, ok = probe.support(meta, split, role)
    probe.require(ok and counts == COUNTS, 'R6B7_SUPPORT')
    target = probe.target(raw, scale)
    train_inputs(raw, split, z, target)
    action = raw[:, 103:132]
    losses = dict(persistence=probe.huber_rows(np.zeros_like(target), target),
                  state_only=probe.huber_rows(probe.predict_host(z, np.zeros_like(action), state_head), target),
                  action_conditioned=probe.huber_rows(probe.predict_host(z, action, action_head), target))

    def metrics(mask):
        if not np.any(mask):
            return None
        return {k: dict(loss=float(v[mask].mean()),
                        feature_groups={f: float(v[mask, i:j].mean()) for f, (i, j) in probe.FEATURES.items()})
                for k, v in losses.items()}

    reports = {}
    for s in ('train', 'validation', 'test'):
        reports[s] = {}
        for name, mask in (('ordinary', ordinary), ('recovery', recovery)):
            m = (split == s) & mask
            reports[s][name] = dict(count=int(m.sum()), overall=metrics(m),
                                    motion=[metrics(m & (meta[:, 5] == j)) for j in range(6)],
                                    role=[metrics(m & (role == j)) for j in (False, True)])
    decisions = {}
    for name in ('ordinary', 'recovery'):
        v = reports['test'][name]['overall']
        p, s, a = (v[k]['loss'] for k in ('persistence', 'state_only', 'action_conditioned'))
        decisions[name] = bool(p > 0 and s > 0 and a <= .90*p and a <= .90*s)
    return dict(reports=reports, diagnostic_pair=decisions, D01=False, D02=False,
                D03=False, D04=False, fit_authorized=False, learning_verified=False,
                production_release_ready=False, provenance_verified=False)


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B7_TYPED_LATENT_AND_FIT_AUTHORIZATION_HOLD')


def typed_latent_from_template(root, template, raw, *, jax, optax, serialization,
                               networks, ppo_networks, statistics, linen):
    """Held integration helper: exact M30, causal observation, native logits witness.

    No environment construction, rollout, fit or optimizer update here.
    Caller still needs separately admitted template and runtime authority.
    """
    from pathlib import Path
    from hashlib import sha256
    from . import actor, checkpoint
    from ..lc.qualify import compare_tree
    import jax.numpy as jp
    import m463_push_ppo_train as legacy

    path = Path(root) / legacy.PTR_CLEAR_LAT_PARENT / legacy.PTR_CLEAR_FULL
    payload_bytes = path.read_bytes()
    probe.require(sha256(payload_bytes).hexdigest() == checkpoint.PARENT_SHA, 'R6B7_PARENT')
    payload = serialization.from_bytes(template, payload_bytes)
    parent = checkpoint.verify_m30(root, jax, np, optax, serialization, template, payload)
    ts = payload['training_state']
    cfg = parent['config']
    probe.require(cfg['normalize_observations'] is True, 'R6B7_NORM')
    probe.require(raw.shape == (3105, 235) and raw.dtype == np.float32 and
                  np.isfinite(raw).all(), 'R6B7_RAW')
    norm, params = ts.normalizer_params, ts.params
    sizes = {k: v.shape for k, v in norm.mean.items()}
    probe.require(sizes == {'state': (103,), 'privileged_state': (216,)}, 'R6B7_OBS')
    latent = actor.bind_latent(networks, ppo_networks, statistics, linen,
                               normalize_observations=True)
    net = ppo_networks.make_ppo_networks(sizes, 29,
                preprocess_observations_fn=statistics.normalize, **cfg['network_factory'])
    before = serialization.to_bytes(payload)
    obs = actor.native_policy_observation(norm, jp.asarray(raw[:, :103]))
    ref, projected = actor.logits_witness(params, norm, obs, net.policy_network.apply,
                                         latent, linen)
    compare_tree(jax, np, ref, projected, 'CAP1_R6B7_LOGITS')
    perturbed = dict(obs, privileged_state=obs['privileged_state'] +
                     jp.maximum(norm.std['privileged_state'], 1e-3))
    compare_tree(jax, np, ref, net.policy_network.apply(norm, params.policy, perturbed),
                 'CAP1_R6B7_PRIVILEGED_INVARIANCE')
    z = np.asarray(jax.device_get(latent(actor.shared_get(params), norm, obs['state'])))
    probe.require(z.shape == (3105, 64) and z.dtype == np.float32 and np.isfinite(z).all(),
                  'R6B7_LATENT')
    probe.require(serialization.to_bytes(payload) == before and path.read_bytes() == payload_bytes,
                  'R6B7_PARENT_MUTATION')
    return z, dict(parent_sha256=checkpoint.PARENT_SHA,
                   latent_sha256=sha256(z.tobytes()).hexdigest(),
                   logits_sha256=sha256(np.asarray(jax.device_get(ref)).tobytes()).hexdigest(),
                   typed_parent_verified=True, fit_authorized=False,
                   production_release_ready=False)
