#!/usr/bin/env python3
"""Create a VERIFIED read-only-source copy of Brax PPO 0.12.1 with rollout exposure metrics.

Does NOT change site-packages or pinned MuJoCo Playground. Call once per run.
"""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path

PINNED_SHA = 'e20613d42bf0868a13003e0312998816cc8d3593bb5ccaf9f1d070fd09c44bd7'
EXT_FIELDS = (
    'm463_event', 'm463_motion', 'm463_direction', 'm463_phase_target',
    'm463_phase_actual', 'm463_phase_matched', 'm463_fallback',
    'm463_repeat', 'm463_support_side', 'm463_repeat_gap',
    'm463_magnitude', 'm463_term_recent', 'm463_no_push', 'm463_recent',
    'm463_repeat_side_target',
    'm463_repeat_side_matched',
    'm463_repeat_side_fallback',
    'm470_m1_weighted',
    'm470_m2_weighted',
)


H3_EXT_FIELDS = (
    'm470_h3_n', 'm470_h3_prior', 'm470_h3_boundary',
    'm470_h3_stand', 'm470_h3_done', 'm470_h3_base',
    'm470_h3_weighted', 'm470_h3_reward_sum',
)

H3_METRICS_SOURCE = '''    # H3-M1 opt-in, exact sampled PPO transitions.
    hn = extras['m470_h3_n']
    hp = extras['m470_h3_prior']
    hb = extras['m470_h3_boundary']
    hs = extras['m470_h3_stand']
    hd = extras['m470_h3_done']
    hbase = extras['m470_h3_base']
    hw = extras['m470_h3_weighted']
    htotal = extras['m470_h3_reward_sum']
    he = extras['m463_event']
    hnp = extras['m463_no_push']
    ht = extras['truncation']
    expected_n = jnp.where(he == 1, 100,
                          jnp.maximum(jnp.where(hb == 1, 0, hp) - 1, 0))
    hg = jnp.where(hd == 1, 1.0, 1.0 - 0.5 * hn.astype(jnp.float32) / 100.0)
    hdelta = hw - hbase
    allowed = (hs == 1) & (hd == 0) & (hn > 0) & (hnp == 0)
    hfinite = (jnp.isfinite(hbase) & jnp.isfinite(hw) &
               jnp.isfinite(htotal) & jnp.isfinite(data.reward))
    bad_binary = ((hb != 0) & (hb != 1)) | ((hs != 0) & (hs != 1)) | ((hd != 0) & (hd != 1)) | ((he != 0) & (he != 1)) | ((hnp != 0) & (hnp != 1))
    bad_timing = (bad_binary | (hp < 0) | (hp > 100) | (hn < 0) |
                  (hn > 100) | (hn != expected_n) | (hn != recent) |
                  ((hnp == 1) & ((he != 0) | (hn != 0))))
    bad_formula = ((hbase > 0) | (hw > 0) | (hdelta < 0) |
                   ((hs == 0) & (hbase != 0)) |
                   (jnp.abs(hw - hg * hbase) > 2e-6 * (1.0 + jnp.abs(hbase))))
    bad_forbidden = (~allowed) & (hdelta != 0)
    bad_truncation = (ht != 0) & (hdelta != 0)
    bad_total = jnp.abs(htotal - data.reward) > 1e-5
    hcount = lambda mask: jnp.sum(mask.astype(jnp.float32))
    coverage.update({
        'm463_h3_active_per_rollout': hcount(allowed & (hdelta > 0)),
        'm463_h3_post_active_per_rollout': hcount(allowed & (hn < 100) & (hdelta > 0)),
        'm463_h3_stand_events_per_rollout': hcount((he == 1) & (hs == 1)),
        'm463_h3_stand_post_steps_per_rollout': hcount((hs == 1) & (hn > 0) & (hn < 100)),
        'm463_h3_nominal_steps_per_rollout': hcount(hnp == 1),
        'm463_h3_nonstand_steps_per_rollout': hcount(hs == 0),
        'm463_h3_terminal_steps_per_rollout': hcount(hd == 1),
        'm463_h3_timing_bad_per_rollout': hcount(bad_timing),
        'm463_h3_formula_bad_per_rollout': hcount(bad_formula),
        'm463_h3_forbidden_bad_per_rollout': hcount(bad_forbidden),
        'm463_h3_truncation_bad_per_rollout': hcount(bad_truncation),
        'm463_h3_reward_sum_bad_per_rollout': hcount(bad_total),
        'm463_h3_nonfinite_per_rollout': hcount(~hfinite),
        'm463_h3_base_sum_pre_dt': jnp.sum(hbase),
        'm463_h3_modified_sum_pre_dt': jnp.sum(hw),
        'm463_h3_delta_sum_dt': jnp.sum(hdelta * 0.02),
    })
'''


def sha256(data):
    return hashlib.sha256(data).hexdigest()



def _add_m470_fullstate_hooks(s):
    """Opt-in additions to the exact pinned Brax source, never site-packages."""
    def one(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError('M470_FULLSTATE_ANCHOR_NOT_UNIQUE ' + old[:80])
        s = s.replace(old, new, 1)

    one(
        '    augment_pixels: bool = False,\n):',
        '    augment_pixels: bool = False,\n'
        '    m470_resume_state_path: Optional[str] = None,\n'
        '    m470_resume_expected_steps: Optional[int] = None,\n'
        '    m470_state_checkpoint_fn: Callable[..., None] = lambda *args: None,\n'
        '):',
    )
    one(
        '  if num_timesteps == 0:\n',
        '''  # M4.70: resume only at host reset/evaluation boundaries.
  m470_resumed = m470_resume_state_path is not None
  if m470_resumed:
    if restore_checkpoint_path is not None:
      raise RuntimeError('M470_RESUME_AND_WEIGHT_RESTORE_CONFLICT')
    from pathlib import Path as _m470_Path
    from flax import serialization as _m470_serialization
    m470_file = _m470_Path(m470_resume_state_path)
    if not m470_file.is_file() or m470_file.is_symlink():
      raise RuntimeError('M470_FULLSTATE_FILE_INVALID')
    m470_template = {
        'training_state': training_state,
        'local_key': local_key,
        'key_envs': key_envs,
        'eval_key': eval_key,
    }
    m470_payload = _m470_serialization.from_bytes(
        m470_template, m470_file.read_bytes())
    restored = m470_payload['training_state']
    if (jax.tree_util.tree_structure(restored) !=
        jax.tree_util.tree_structure(training_state)):
      raise RuntimeError('M470_FULLSTATE_TREE_CHANGED')
    if int(jax.device_get(restored.env_steps)) <= 0:
      raise RuntimeError('M470_INVALID_RESTORED_STEPS')
    if (m470_resume_expected_steps is None or
        int(jax.device_get(restored.env_steps)) !=
        int(m470_resume_expected_steps)):
      raise RuntimeError('M470_RESUME_EXPECTED_STEPS_MISMATCH')
    if int(jax.device_get(restored.env_steps)) % env_step_per_training_step:
      raise RuntimeError('M470_RESTORED_STEPS_UNALIGNED')
    if m470_payload['key_envs'].shape != key_envs.shape:
      raise RuntimeError('M470_RESTORED_ENV_RNG_SHAPE_MISMATCH')
    training_state = restored
    local_key = m470_payload['local_key']
    key_envs = m470_payload['key_envs']
    m470_eval_rng = m470_payload['eval_key']
    # Last checkpoint was taken AFTER reset_fn(key_envs) at the epoch edge.
    # Replay that exact deterministic reset, not a fresh random reset.
    env_state = reset_fn(key_envs)

  if num_timesteps == 0:
''',
    )
    one(
        '  # Run initial eval\n',
        '''  if m470_resumed:
    # Retain original eval-env randomization from the training seed;
    # restore only the evaluator's advancing PRNG state.
    evaluator._key = m470_eval_rng

  # Run initial eval
''',
    )
    one(
        '  if process_id == 0 and num_evals > 1:\n',
        '  if process_id == 0 and num_evals > 1 and not m470_resumed:\n',
    )
    one(
        '  current_step = 0\n',
        '''  current_step = (
      int(_unpmap(training_state.env_steps)) if m470_resumed else 0
  )
''',
    )
    one(
        '      policy_params_fn(current_step, make_policy, params)\n',
        '''      policy_params_fn(current_step, make_policy, params)
      # Evaluator RNG and environment RNG have now advanced to the
      # exact next-epoch boundary. Saved optimizer is NOT reinitialized.
      m470_state_checkpoint_fn(current_step, {
          'training_state': _unpmap(training_state),
          'local_key': local_key,
          'key_envs': key_envs,
          'eval_key': evaluator._key,
      })
''',
    )
    return s

H4_EXT_FIELDS = ('h4_class', 'h4_boundary', 'h4_age', 'h4_target', 'h4_motion', 'h4_actor_motion', 'h4_refresh', 'h4_changed', 'h4_assigned', 'h4_first_pending', 'h4_repeat_pending', 'h4_first_due', 'h4_repeat_due', 'h4_first_closed', 'h4_repeat_closed', 'h4_event_qual', 'h4_mature_repeat', 'h4_repeat_assigned', 'h4_event_terminal', 'h4_tail_kind', 'h4_tail_cell', 'h4_tail_age', 'h4_tail_same', 'h4_tick_kind', 'h4_tick_cell', 'h4_tick_age', 'h4_tick_same', 'h4_tick_survived', 'h4_close_repeat', 'h4_close_terminal', 'h4_close_complete', 'h4_close_boundary', 'h4_bad', 'h4_assign_motion', 'h4_repeat_origin_motion', 'h4_class_event', 'h4_source_terminal', 'h4_command_mismatch','h4_actual_dx','h4_actual_dy',)

H4_METRICS_SOURCE = '''    # H4: only PPO-consumed scalar extras, not configured event counts.
    h4_count = lambda mask: jnp.sum(mask.astype(jnp.float32))
    hc = extras['h4_class']
    he = extras['m463_event'] > 0
    hr = extras['m463_repeat'] > 0
    ht = extras['h4_tick_age']
    hk = extras['h4_tick_kind']
    hs = extras['h4_tick_survived'] > 0
    # H4 collection cap 640 < wrapper episode_length 1000; any truncation
    # signals a contract violation. The technical gate must verify this.
    ha = extras['h4_age']
    hm = jnp.sqrt(extras['h4_actual_dx']**2 + extras['h4_actual_dy']**2)
    coverage['m463_h4_bad_per_rollout'] = h4_count(
        (extras['h4_bad'] != 0) | (extras['truncation'] != 0) |
        (~jnp.isfinite(hm)) | (jnp.abs(hm - extras['m463_magnitude']) > 3e-6) |
        (ha < 0) | (ha >= 640) | (hc < 0) | (hc > 3))
    coverage['m463_h4_magnitude_sum'] = jnp.sum(hm)
    for kind in (1,2):
        mask = he & (hr if kind == 2 else ~hr)
        for lo,hi in ((0,32),(33,239),(240,308),(309,348),(349,639)):
            coverage[f'm463_h4_age_{kind}_{lo}_{hi}_per_rollout'] = h4_count(
                mask & (ha >= lo) & (ha <= hi))
        for side in range(4):
            coverage[f'm463_h4_support_{kind}_{side}_per_rollout'] = h4_count(
                mask & (extras['m463_support_side'] == side))
    for lo,hi in ((0,29),(30,40),(41,639)):
        coverage[f'm463_h4_gap_{lo}_{hi}_per_rollout'] = h4_count(
            hr & (extras['m463_repeat_gap'] >= lo) & (extras['m463_repeat_gap'] <= hi))
    coverage['m463_h4_repeat_matched_per_rollout'] = h4_count(
        extras['m463_repeat_side_matched'] > 0)
    coverage['m463_h4_repeat_fallback_per_rollout'] = h4_count(
        extras['m463_repeat_side_fallback'] > 0)
    for name in ('source_terminal','command_mismatch'):
        coverage[f'm463_h4_{name}_per_rollout'] = h4_count(extras['h4_'+name]>0)
    for ci in range(4):
        cm = hc == ci
        for name in ('assigned','repeat_assigned','first_due','repeat_due',
                     'first_closed','repeat_closed'):
            coverage[f'm463_h4_class_{ci}_{name}_per_rollout'] = h4_count(
                cm & (extras['h4_'+name]>0))
        coverage[f'm463_h4_class_{ci}_first_events_per_rollout'] = h4_count(cm & he & (~hr))
        coverage[f'm463_h4_class_{ci}_repeat_events_per_rollout'] = h4_count(cm & hr)
        coverage[f'm463_h4_class_{ci}_steps_per_rollout'] = h4_count(hc == ci)
        coverage[f'm463_h4_class_{ci}_assign_per_rollout'] = h4_count(
            (hc == ci) & (extras['h4_boundary'] > 0))
    for name in ('assigned','repeat_assigned','first_closed','repeat_closed',
                 'first_due','repeat_due','refresh','changed','event_terminal',
                 'close_repeat','close_terminal','close_complete','close_boundary'):
        coverage[f'm463_h4_{name}_per_rollout'] = h4_count(extras['h4_'+name] > 0)
    coverage['m463_h4_first_events_per_rollout'] = h4_count(he & (~hr))
    coverage['m463_h4_repeat_events_per_rollout'] = h4_count(he & hr)
    coverage['m463_h4_broad_events_per_rollout'] = h4_count(he & (hc == 1))
    for j in range(6):
        coverage[f'm463_h4_broad_motion_{j}_per_rollout'] = h4_count(
            he & (hc == 1) & (extras['h4_motion'] == j))
        coverage[f'm463_h4_broad_direction_{j}_per_rollout'] = h4_count(
            he & (hc == 1) & (extras['m463_direction'] == j))
    # Joint target ledger: origin command at first actual push, not
    # the possibly refreshed post-step motion tag.
    for motion in (0,3,4):
        for side in (1,2):
            cell = (hc == 3) & (extras['h4_repeat_origin_motion'] == motion) & (
                extras['m463_direction'] == side+1)
            for name in ('repeat_assigned','repeat_due','repeat_closed'):
                coverage[f'm463_h4_target_{motion}_{side}_{name}_per_rollout'] = h4_count(
                    cell & (extras['h4_'+name]>0))
            coverage[f'm463_h4_target_{motion}_{side}_repeat_events_per_rollout'] = h4_count(cell & hr)
            coverage[f'm463_h4_target_{motion}_{side}_matched_per_rollout'] = h4_count(
                cell & (extras['m463_repeat_side_matched']>0))
            coverage[f'm463_h4_target_{motion}_{side}_fallback_per_rollout'] = h4_count(
                cell & (extras['m463_repeat_side_fallback']>0))
    for side in (1,2):
        coverage[f'm463_h4_stand_{side}_events_per_rollout'] = h4_count(extras['h4_event_qual'] == side)
        for motion in (3,4):
            coverage[f'm463_h4_turn_{motion}_{side}_events_per_rollout'] = h4_count(
                (extras['h4_mature_repeat'] > 0) & (extras['h4_motion'] == motion) &
                (extras['m463_direction'] == side+1))
    for kind in (1,2):
        for w in (10,25,50,100,250):
            mask = (ht == w) & (hk == kind)
            for label,flag in (
                ('executed',mask), ('survived',mask & hs),
                ('same_command',mask & (extras['h4_tick_same'] > 0)),
                ('same_unroll',mask & (jnp.arange(unroll_length)[None,:] >= w))):
                coverage[f'm463_h4_tail_{kind}_{w}_{label}_per_rollout'] = h4_count(flag)
            for side in (1,2):
                cell = mask & (extras['h4_tick_cell'] == side)
                coverage[f'm463_h4_stand_{side}_tail_{kind}_{w}_per_rollout'] = h4_count(cell)
                coverage[f'm463_h4_stand_{side}_survived_{kind}_{w}_per_rollout'] = h4_count(cell & hs)
'''


# CCRC opt-in metrics: same generated bytes for both arms, never loss inputs.
H4CC_EXT_FIELDS = tuple('h4cc_'+k for k in (
    'start','event_terminal','tick','tick_age','tick_side','tick_same',
    'tick_survived','tail_terminal','completed','refresh','sample_same',
    'sample_different','deferred','published','terminal_restored','bad',
    'episode','event_age','event_motion','event_side'))
H4CC_METRICS_SOURCE = '''    for name in ('start','event_terminal','tail_terminal','completed','refresh',
                 'sample_same','sample_different','deferred','published','terminal_restored','bad'):
        coverage[f'm463_h4cc_{name}_per_rollout'] = h4_count(extras['h4cc_'+name]>0)
    for side in (1,2):
        coverage[f'm463_h4cc_qualified_{side}_per_rollout'] = h4_count(
            (extras['h4cc_start']>0) & (extras['h4cc_event_side']==side))
        for w in (10,25,50,100,250):
            cell = ((extras['h4cc_tick']>0) & (extras['h4cc_tick_side']==side) &
                    (extras['h4cc_tick_age']==w))
            coverage[f'm463_h4cc_intersection_{side}_{w}_per_rollout'] = h4_count(
                cell & (extras['h4cc_tick_same']>0) & (extras['h4cc_tick_survived']>0))
'''


def _add_h4_chunk_hooks(s):
    """H4 only: preserve the actual scan carry across four host chunks."""
    def one(old,new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError('M470_H4_ANCHOR_NOT_UNIQUE '+old[:80])
        s=s.replace(old,new,1)
    one('    m470_resume_state_path: Optional[str] = None,\n',
        '    h4_chunk_fn: Optional[Callable[..., None]] = None,\n'
        '    m470_resume_state_path: Optional[str] = None,\n')
    one('  # Initialize model params and training state.\n',
        '''  if (num_training_steps_per_epoch != 20 or num_evals != 3
      or num_resets_per_eval != 1 or num_timesteps != 10485760
      or num_envs != 8192 or unroll_length != 32 or action_repeat != 1
      or h4_chunk_fn is None or m470_resume_state_path is not None):
    raise RuntimeError('M470_H4_CHUNK_CONTRACT')

  # Initialize model params and training state.
''')
    # Source revision is explicitly offline-only. Even an imported
    # generated module must fail before the first runtime operation.
    one('  if madrona_backend:\n',
        "  raise RuntimeError('M470_H4_EXECUTION_HOLD')\n"
        '  if madrona_backend:\n')
    start=s.index('  def training_epoch(')
    end=s.index('  # Initialize model params and training state.',start)
    # Keep the contract above outside the replacement.
    cut=s.index('  if (num_training_steps_per_epoch != 20',start)
    if not start < cut < end:
        raise RuntimeError('M470_H4_EPOCH_ANCHOR')
    s=s[:start]+'''  def h4_chunk(training_state, state, key):
    carry, metrics = jax.lax.scan(
        training_step, (training_state, state, key), (), length=5)
    return carry, jax.tree_util.tree_map(jnp.mean, metrics)

  h4_chunk = jax.pmap(h4_chunk, axis_name=_PMAP_AXIS_NAME)

  def training_epoch_with_timing(training_state, env_state, key):
    nonlocal training_walltime
    t = time.time()
    training_state, env_state = _strip_weak_type((training_state, env_state))
    carry = (training_state, env_state, key)
    chunks = []
    for idx in range(4):
      carry, metrics = h4_chunk(*carry)
      metrics = jax.tree_util.tree_map(jnp.mean, metrics)
      jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)
      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], metrics)
      chunks.append(metrics)
    training_state, env_state, _ = _strip_weak_type(carry)
    metrics = jax.tree_util.tree_map(lambda *xs: jnp.mean(jnp.stack(xs)), *chunks)
    epoch_training_time = time.time() - t
    training_walltime += epoch_training_time
    sps = (num_training_steps_per_epoch * env_step_per_training_step
           * max(num_resets_per_eval, 1)) / epoch_training_time
    return training_state, env_state, {
        'training/sps': sps, 'training/walltime': training_walltime,
        **{f'training/{name}': value for name,value in metrics.items()},
    }

'''+s[cut:]
    return s


def make_patched_source(raw, *, require_pin=True, enable_resume=False, enable_h3=False, enable_h4=False, enable_h4cc=False):
    if isinstance(raw, bytes):
        actual_sha=sha256(raw)
        s=raw.decode('utf8')
    else:
        s=raw
        actual_sha=sha256(s.encode('utf8'))
    if require_pin and actual_sha != PINNED_SHA:
        raise RuntimeError('M463_BRAX_SOURCE_SHA_UNEXPECTED '+actual_sha)
    old="extra_fields=('truncation',),"
    if s.count(old) != 1:
        raise RuntimeError('M463_BRAX_UNROLL_EXTRA_FIELDS_PATCH_ANCHOR_NOT_UNIQUE')
    if enable_h4 and (enable_h3 or not enable_resume):
        raise RuntimeError('M470_H4_GENERATOR_CONTRACT')
    if enable_h4cc and not enable_h4:
        raise RuntimeError('M470_H4CC_GENERATOR_CONTRACT')
    fields = EXT_FIELDS + (H3_EXT_FIELDS if enable_h3 else ()) + (H4_EXT_FIELDS if enable_h4 else ()) + (H4CC_EXT_FIELDS if enable_h4cc else ())
    new="extra_fields=('truncation', " + ', '.join(repr(k) for k in fields) + '),'
    s=s.replace(old,new,1)
    # Only one target: training_step, immediately before new TrainingState.
    anchor='    new_training_state = TrainingState(\n'
    if s.count(anchor)!=1:
        raise RuntimeError('M463_BRAX_TRAINING_METRICS_ANCHOR_NOT_UNIQUE')
    instrument='''    # M4.63: analyze the EXACT transitions just collected for SGD.
    # No host callback or JAX debugger; this is reduction inside the PPO scan.
    extras = data.extras['state_extras']
    event = extras['m463_event'].astype(jnp.float32)
    event_count = jnp.sum(event)
    coverage = {
        'm463_events_per_rollout': event_count,
        'm463_events_per_1000_steps': event_count * (1000.0 / env_step_per_training_step),
        'm463_episodes_no_push_fraction_per_step': jnp.mean(extras['m463_no_push'].astype(jnp.float32)),
        'm463_phase_matched_per_rollout': jnp.sum(extras['m463_phase_matched'].astype(jnp.float32)),
        'm463_phase_fallback_per_rollout': jnp.sum(extras['m463_fallback'].astype(jnp.float32)),
        'm463_repeat_per_rollout': jnp.sum(extras['m463_repeat'].astype(jnp.float32)),
        'm463_term_recent_per_rollout': jnp.sum(extras['m463_term_recent'].astype(jnp.float32)),
        'm463_push_magnitude_sum': jnp.sum(extras['m463_magnitude'].astype(jnp.float32)),
    }

    # M4.70-F: observed joint repeat exposure in PPO transitions.
    repeat_event = extras['m463_repeat'].astype(jnp.float32)

    right_support = extras['m463_support_side'] == 2

    gap_near_35 = (
        (extras['m463_repeat_gap'] >= 30)
        & (extras['m463_repeat_gap'] <= 40)
    )

    stand_right = (
        (extras['m463_motion'] == 0)
        & (extras['m463_direction'] == 3)
    )

    coverage.update({
        'm463_repeat_right_support_per_rollout':
            jnp.sum(repeat_event * right_support),

        'm463_repeat_gap_30_40_per_rollout':
            jnp.sum(repeat_event * gap_near_35),

        'm463_repeat_right_support_gap_30_40_per_rollout':
            jnp.sum(repeat_event * right_support * gap_near_35),

        'm463_repeat_stand_right_support_gap_30_40_per_rollout':
            jnp.sum(
                repeat_event
                * right_support
                * gap_near_35
                * stand_right
            ),
        'm463_repeat_side_targeted_per_rollout': jnp.sum(
            (extras['m463_repeat_side_target'] > 0).astype(jnp.float32)
        ),
        
        'm463_repeat_side_matched_per_rollout': jnp.sum(
            extras['m463_repeat_side_matched'].astype(jnp.float32)
        ),
        
        'm463_repeat_side_fallback_per_rollout': jnp.sum(
            extras['m463_repeat_side_fallback'].astype(jnp.float32)
        ),
        
        'm463_repeat_side_target_left_per_rollout': jnp.sum(
            (extras['m463_repeat_side_target'] == 1).astype(jnp.float32)
        ),
        
        'm463_repeat_side_target_right_per_rollout': jnp.sum(
            (extras['m463_repeat_side_target'] == 2).astype(jnp.float32)
        ),
    })
    
    for idx in range(6):
        coverage[f'm463_direction_{idx}_per_rollout'] = jnp.sum(
            event * (extras['m463_direction'] == idx))
        coverage[f'm463_motion_{idx}_per_rollout'] = jnp.sum(
            event * (extras['m463_motion'] == idx))
    for idx in range(3):
        coverage[f'm463_phase_target_{idx}_per_rollout'] = jnp.sum(
            event * (extras['m463_phase_target'] == idx))
        coverage[f'm463_phase_actual_{idx}_per_rollout'] = jnp.sum(
            event * (extras['m463_phase_actual'] == idx))
    # Metrics are averaged by Brax across epochs; runner multiplies by
    # number of rollout batches for exact (fp32-integer) exposure totals.
    # M4.64: nstate.info['m463_recent'] is 100 on push transition,
    # 99 on FIRST *later policy action*, then counts down to 1.
    # Source PPO generated THESE actual transitions before any SGD update.
    recent = extras['m463_recent'].astype(jnp.int32)
    m464_tail = {
        'm463_postpush_action_steps_per_rollout': jnp.sum(
            ((recent >= 1) & (recent <= 99)).astype(jnp.float32)),
        'm463_postpush_steps_1_9_per_rollout': jnp.sum(
            ((recent >= 91) & (recent <= 99)).astype(jnp.float32)),
        'm463_postpush_steps_10_24_per_rollout': jnp.sum(
            ((recent >= 76) & (recent <= 90)).astype(jnp.float32)),
        'm463_postpush_steps_25_49_per_rollout': jnp.sum(
            ((recent >= 51) & (recent <= 75)).astype(jnp.float32)),
        'm463_postpush_steps_50_99_per_rollout': jnp.sum(
            ((recent >= 1) & (recent <= 50)).astype(jnp.float32)),
        'm463_events_with_1_post_action_per_rollout': jnp.sum(
            (recent == 99).astype(jnp.float32)),
        'm463_events_with_10_post_actions_per_rollout': jnp.sum(
            (recent == 90).astype(jnp.float32)),
        'm463_events_with_25_post_actions_per_rollout': jnp.sum(
            (recent == 75).astype(jnp.float32)),
        'm463_events_with_50_post_actions_per_rollout': jnp.sum(
            (recent == 50).astype(jnp.float32)),
        'm463_events_with_99_post_actions_per_rollout': jnp.sum(
            (recent == 1).astype(jnp.float32)),
    }
    # H1-M1: the transitions consumed by PPO, not the two-env eval reward.
    m1w = extras['m470_m1_weighted'].astype(jnp.float32)
    coverage['m463_m1_active_per_rollout'] = jnp.sum(
        (m1w < -1e-8).astype(jnp.float32))
    coverage['m463_m1_weighted_sum_per_rollout'] = jnp.sum(m1w)
    coverage['m463_m1_nonfinite_per_rollout'] = jnp.sum(
        (~jnp.isfinite(m1w)).astype(jnp.float32))
    # H1-M2: one-factor signed crossing risk, same live PPO transitions.
    m2w = extras['m470_m2_weighted'].astype(jnp.float32)
    coverage['m463_m2_active_per_rollout'] = jnp.sum(
        (m2w < -1e-8).astype(jnp.float32))
    coverage['m463_m2_weighted_sum_per_rollout'] = jnp.sum(m2w)
    coverage['m463_m2_nonfinite_per_rollout'] = jnp.sum(
        (~jnp.isfinite(m2w)).astype(jnp.float32))
    metrics = {**metrics, **coverage, **m464_tail}
'''
    if enable_h3:
        marker = '    metrics = {**metrics, **coverage, **m464_tail}\n'
        if instrument.count(marker) != 1:
            raise RuntimeError('M470_H3_INSTRUMENT_ANCHOR_NOT_UNIQUE')
        instrument = instrument.replace(marker, H3_METRICS_SOURCE + marker, 1)
    if enable_h4:
        marker = '    metrics = {**metrics, **coverage, **m464_tail}\n'
        if instrument.count(marker) != 1:
            raise RuntimeError('M470_H4_METRICS_ANCHOR')
        instrument = instrument.replace(marker, H4_METRICS_SOURCE + (H4CC_METRICS_SOURCE if enable_h4cc else '') + marker, 1)
    s = s.replace(anchor, instrument+anchor, 1)
    if enable_resume:
        s = _add_m470_fullstate_hooks(s)
    if enable_h4:
        s = _add_h4_chunk_hooks(s)
    return s, actual_sha


def build_instrumented_ppo(pinned_ppo_module, output:Path, *, enable_resume=False, enable_h3=False, enable_h4=False, enable_h4x=False, enable_h4cc=False, enable_h4m6=False, enable_h4m8=False):
    if enable_h4m8:
        # Module-loading builder cannot open a held CAM source.
        raise RuntimeError('M470_H4M8_BUILDER_EXECUTION_HOLD')
    import inspect
    p=Path(inspect.getfile(pinned_ppo_module.train))
    if enable_h4cc and not enable_h4x:
        raise RuntimeError('M470_H4CC_BUILDER_CONTRACT')
    if enable_h4m6 and not (enable_h4cc and enable_h4x and enable_h4 and enable_resume and not enable_h3):
        raise RuntimeError('M470_H4M6_BUILDER_CONTRACT')
    if enable_h4x:
        if not enable_resume or not enable_h4 or enable_h3:
            raise RuntimeError('M470_H4X_BUILDER_CONTRACT')
        patched,original_sha=(make_h4m6_source(p.read_bytes()) if enable_h4m6 else
            make_h4_exploratory_source(p.read_bytes(),enable_h4cc=enable_h4cc))
    else:
        patched,original_sha=make_patched_source(p.read_bytes(),
            enable_resume=enable_resume, enable_h3=enable_h3, enable_h4=enable_h4)
    if enable_h4x:
        from m463_push_ppo_train import h4x_storage
        if output.exists() or output.is_symlink():
            raise RuntimeError('M470_H4X_GENERATED_EXISTS')
        h4x_storage(output.parent,len(patched.encode('utf8')))
    if output.exists():
        if output.read_text('utf8')!=patched:
            raise RuntimeError('M463_REFUSE_TO_OVERWRITE_DIFFERENT_PATCH')
    else:
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x',encoding='utf8') as f:f.write(patched)
    spec=importlib.util.spec_from_file_location('m463_instrumented_brax_ppo',str(output))
    if spec is None or spec.loader is None:raise RuntimeError('M463_MODULE_SPEC_FAIL')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.train.__module__!='m463_instrumented_brax_ppo':
        raise RuntimeError('M463_MODULE_NOT_INSTRUMENTED')
    return mod,{'original_brax_sha256':original_sha,
                'instrumented_file':str(output.resolve()),
                'instrumented_sha256':sha256(patched.encode('utf8')),
                'extra_fields':list(EXT_FIELDS + (H3_EXT_FIELDS if enable_h3 else ()) + (H4_EXT_FIELDS if enable_h4 else ()) + (H4CC_EXT_FIELDS if enable_h4cc else ()) + (H4M6_EXT_FIELDS if enable_h4m6 else ()))}


# Readiness-only source. Never change the production H4 generator or hold.
H4R_FINITE_SOURCE = '''    # Read-only diagnostic of actual sampled PPO tensors and updated carry.
    h4r_leaves = jax.tree_util.tree_leaves((
        data, new_training_state, state, metrics))
    h4r_finite = jnp.asarray(True)
    for h4r_leaf in h4r_leaves:
      h4r_finite = h4r_finite & jnp.all(jnp.isfinite(h4r_leaf))
    metrics['h4r_nonfinite_per_rollout'] = (~h4r_finite).astype(jnp.float32)
'''

H4R_CONTRACT = '''  if (num_training_steps_per_epoch != 20 or num_evals != 1
      or num_resets_per_eval != 1 or num_timesteps != 10240
      or num_envs != 16 or batch_size != 2 or num_minibatches != 8
      or num_updates_per_batch != 5 or unroll_length != 32
      or action_repeat != 1 or episode_length != 1000 or seed != 1
      or device_count != 1 or process_count != 1 or local_device_count != 1
      or not wrap_env or wrap_env_fn is None or randomization_fn is None
      or restore_checkpoint_path is None or m470_resume_state_path is not None
      or m470_resume_expected_steps is not None or h4_chunk_fn is not None
      or madrona_backend or augment_pixels or eval_env is not None
      or not normalize_observations or not normalize_advantage
      or learning_rate != 1e-4 or entropy_cost != 0.
      or discounting != .98 or reward_scaling != .1
      or clipping_epsilon != .2 or gae_lambda != .95 or max_grad_norm != 1.
      or h4r_audit_fn is None):
    raise RuntimeError('M470_H4_READINESS_CONFIG')
'''

H4R_EXIT = '''  # No evaluator, normal training loop, checkpoint or parameter return.
  training_state, env_state = _strip_weak_type((training_state, env_state))
  epoch_key, local_key = jax.random.split(local_key)
  initial = (training_state, env_state,
             jax.random.split(epoch_key, local_devices_to_use))

  def h4r_reference(training_state, state, key):
    carry, metrics = jax.lax.scan(
        training_step, (training_state, state, key), (), length=20)
    return carry, jax.tree_util.tree_map(jnp.mean, metrics)

  h4r_reference = jax.pmap(h4r_reference, axis_name=_PMAP_AXIS_NAME)
  h4r_audit_fn('initial', 0, initial, None)
  for label in ('R0', 'R1'):
    h4r_audit_fn(label+'_before', 20, initial, None)
    result, metrics = h4r_reference(*initial)
    metrics = jax.tree_util.tree_map(jnp.mean, metrics)
    h4r_audit_fn(label, 20, result, metrics)
    del result, metrics
  carry = initial
  chunks = []
  for idx in range(4):
    h4r_audit_fn('S_before', idx+1, carry, None)
    carry, metrics = h4_chunk(*carry)
    metrics = jax.tree_util.tree_map(jnp.mean, metrics)
    h4r_audit_fn('S_chunk', idx+1, carry, metrics)
    chunks.append(metrics)
  metrics = jax.tree_util.tree_map(lambda *xs: jnp.mean(jnp.stack(xs)), *chunks)
  h4r_audit_fn('S', 20, carry, metrics)
  return None
'''


def make_h4_readiness_source(raw):
    """Generate an isolated, hard-held diagnostic from exact production H4.

    The only callable entry is readiness_train; no path to evaluation or
    production training survives. This source revision cannot execute PPO.
    """
    s, original_sha = make_patched_source(raw, enable_resume=True, enable_h4=True)
    def one(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise RuntimeError('M470_H4R_ANCHOR '+old[:80])
        s=s.replace(old,new,1)
    one('def train(\n','def readiness_train(\n')
    one('    h4_chunk_fn: Optional[Callable[..., None]] = None,\n',
        '    h4r_audit_fn: Optional[Callable[..., None]] = None,\n'
        '    h4_chunk_fn: Optional[Callable[..., None]] = None,\n')
    one("  raise RuntimeError('M470_H4_EXECUTION_HOLD')\n",
        "  raise RuntimeError('M470_H4_READINESS_EXECUTION_HOLD')\n")
    # Validate the frozen diagnostic parameters before reset/initialization.
    start=s.index('  if (num_training_steps_per_epoch != 20')
    end=s.index('  # Initialize model params and training state.',start)
    s=s[:start]+s[end:]
    one('  key = jax.random.PRNGKey(seed)\n',
        H4R_CONTRACT+'\n  key = jax.random.PRNGKey(seed)\n')
    one('    return (new_training_state, state, new_key), metrics\n',
        H4R_FINITE_SOURCE+'    return (new_training_state, state, new_key), metrics\n')
    # No resume or zero-step return in this diagnostic entry.
    start=s.index('  # M4.70: resume only at host reset/evaluation boundaries.')
    end=s.index('  training_state = jax.device_put_replicated(',start)
    s=s[:start]+s[end:]
    # Drop the unused production epoch timing wrapper (same actual h4_chunk).
    start=s.index('  def training_epoch_with_timing(')
    end=s.index('  # Initialize model params and training state.',start)
    s=s[:start]+s[end:]
    marker='  if not eval_env:\n'
    if s.count(marker)!=1:
        raise RuntimeError('M470_H4R_EVAL_ANCHOR')
    s=s[:s.index(marker)]+H4R_EXIT
    return s, original_sha


def build_h4_readiness_ppo(pinned_ppo_module, output):
    import inspect
    raw=Path(inspect.getfile(pinned_ppo_module.train)).read_bytes()
    s, original_sha=make_h4_readiness_source(raw)
    compile(s,str(output),'exec')
    with Path(output).open('x',encoding='utf8') as f:
        f.write(s)
    spec=importlib.util.spec_from_file_location('m463_h4_readiness_ppo',str(output))
    if spec is None or spec.loader is None:
        raise RuntimeError('M470_H4R_MODULE_SPEC')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod,'train') or mod.readiness_train.__module__!='m463_h4_readiness_ppo':
        raise RuntimeError('M470_H4R_MODULE_ENTRY')
    return mod, {'original_brax_sha256':original_sha,
                 'generated_sha256':sha256(s.encode('utf8')),
                 'generated_file':str(Path(output).resolve())}


# H4-M1-1C: source-only causal variant, all runtime entry points held.
H4C_ACTING_BLOB = 'ec6f81d3e3c48e96a22f7df292fb1a98b63f938d'
H4C_HELD_SHA = '32ee163079334c965bc12ff517f00adbf232c92722fb5f43ac582c4ef3cec538'

H4C_TRACE_SOURCE = '''def h4c_trace_state(state):
  # Snapshot leaves, not mutable info/metrics dictionaries. Post-step data
  # may be cached reset pose: done/source_terminal must accompany the trace.
  fields = ('rng', 'command', 'phase', 'last_contact', 'steps', 'step',
            'truncation', 'm463_age', 'm463_next', 'm463_push_count',
            'm463_event', 'm463_repeat', 'm463_direction',
            'm463_phase_actual', 'm463_support_side', 'm463_magnitude',
            'h4_class', 'h4_first_pending', 'h4_repeat_pending',
            'h4_tail_kind', 'h4_tail_age', 'h4_source_terminal')
  return {'obs': jax.tree_util.tree_map(lambda x: x, state.obs),
          'qpos': state.data.qpos, 'qvel': state.data.qvel,
          'ctrl': state.data.ctrl, 'done': state.done,
          'info': {k: state.info[k] for k in fields}}

'''

H4C_MINIBATCH_TRACE = '''    metrics = {**metrics,
               'h4c_loss_key': key_loss,
               'h4c_next_minibatch_key': key}
    leaves = jax.tree_util.tree_leaves((params, optimizer_state, metrics))
    finite = jnp.asarray(True)
    for leaf in leaves:
      finite = finite & jnp.all(jnp.isfinite(leaf))
    metrics['h4c_finite'] = finite
'''

H4C_EXIT = '''  training_state, env_state = _strip_weak_type((training_state, env_state))
  epoch_key, local_key = jax.random.split(local_key)
  initial = (training_state, env_state,
             jax.random.split(epoch_key, local_devices_to_use))
  # DR model is part of the input even though it is not in the scan carry.
  dr = env.env.env
  if type(dr).__name__ != 'BraxDomainRandomizationVmapWrapper':
    raise RuntimeError('M470_H4C_DR_WRAPPER')
  model = dr._mjx_model_v
  model_axes = dr._in_axes
  collect = jax.pmap(h4c_collect, axis_name=_PMAP_AXIS_NAME)
  optimize = jax.pmap(h4c_optimize, axis_name=_PMAP_AXIS_NAME)
  h4c_audit_fn('initial', initial, (model, model_axes))
  for label in ('A0', 'A1'):
    h4c_audit_fn(label+'_before', initial, (dr._mjx_model_v, dr._in_axes))
    result = collect(initial)
    h4c_audit_fn(label, result, (initial, dr._mjx_model_v, dr._in_axes))
    if label == 'A0':
      # Keep the exact immutable device batch, not a regenerated copy.
      batch, key_sgd = result[1], result[2]
    del result
  fixed = (initial[0], batch, key_sgd)
  for label in ('B0', 'B1'):
    h4c_audit_fn(label+'_before', fixed, None)
    result = optimize(*fixed)
    h4c_audit_fn(label, result, fixed)
    del result
  return None
'''


def h4c_git_blob(raw):
    return hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()


def h4c_once(source, old, new):
    if source.count(old)!=1:
        raise RuntimeError('M470_H4C_ANCHOR '+old[:90])
    return source.replace(old,new,1)


def h4c_regions(held):
    start=held.index('  def training_step(')
    end=held.index('  def h4_chunk(',start)
    step=held[start:end]
    collect_start=step.index('    training_state, state, key = carry\n')
    opt_start=step.index('    # Update normalization params')
    reducer_start=step.index('    # M4.63: analyze the EXACT transitions')
    state_start=step.index('    new_training_state = TrainingState(')
    finite_start=step.index(H4R_FINITE_SOURCE)
    if not collect_start<opt_start<reducer_start<state_start<finite_start:
        raise RuntimeError('M470_H4C_REGION_ORDER')
    return (step[collect_start:opt_start],step[opt_start:reducer_start],
            step[reducer_start:state_start],step[state_start:finite_start])


def make_h4_causal_source(raw, acting_raw):
    """Generate diagnostic from accepted held source, never authorize runtime."""
    import ast
    if h4c_git_blob(acting_raw)!=H4C_ACTING_BLOB:
        raise RuntimeError('M470_H4C_ACTING_PIN')
    held, original=make_h4_readiness_source(raw)
    if sha256(held.encode())!=H4C_HELD_SHA:
        raise RuntimeError('M470_H4C_READINESS_PIN')
    acting_source=acting_raw.decode('utf8')
    fn=next(n for n in ast.parse(acting_source).body
            if isinstance(n,ast.FunctionDef) and n.name=='generate_unroll')
    unroll=ast.get_source_segment(acting_source,fn)
    # Retain original body and jit/scan, add only read-only outputs.
    body=unroll[unroll.index('  @jax.jit\n'):]
    body=h4c_once(body,'    nstate, transition = actor_step(',
                  '    pre = h4c_trace_state(state)\n'
                  '    nstate, transition = acting.actor_step(')
    body=h4c_once(body,'    return (nstate, next_key), transition',
                  "    trace = {'pre': pre, 'post': h4c_trace_state(nstate),\n"
                  "             'actor_key': current_key, 'next_key': next_key}\n"
                  '    return (nstate, next_key), (transition, trace)')
    body=h4c_once(body,'  (final_state, _), data = jax.lax.scan(',
                  '  (final_state, final_key), (data, trace) = jax.lax.scan(')
    body=h4c_once(body,'  return final_state, data',
                  '  return final_state, data, trace, final_key')
    trace_fn=('def h4c_generate_unroll(env, env_state, policy, key, '
              'unroll_length, extra_fields=()):\n'+body+'\n\n')
    collect,opt,reducer,construct=h4c_regions(held)
    collect=h4c_once(collect,'      next_state, data = acting.generate_unroll(',
                     '      next_state, data, trace, inner_key = h4c_generate_unroll(')
    collect=h4c_once(collect,'      return (next_state, next_key), data',
                     '      return (next_state, next_key), (data, trace, inner_key)')
    collect=h4c_once(collect,'    (state, _), data = jax.lax.scan(',
                     '    (state, outer_key), (data, trace, inner_key) = jax.lax.scan(')
    opt=h4c_once(opt,'    (optimizer_state, params, _), metrics = jax.lax.scan(',
                 '    (optimizer_state, params, sgd_final_key), metrics = jax.lax.scan(')
    split=('  def h4c_collect(carry):\n'+collect+
           '    metrics = {}\n'+reducer+
           '    finite = jnp.asarray(True)\n'
           '    for leaf in jax.tree_util.tree_leaves((state,data,trace,metrics)):\n'
           '      finite = finite & jnp.all(jnp.isfinite(leaf))\n'
           "    metrics['h4r_nonfinite_per_rollout'] = (~finite).astype(jnp.float32)\n"
           '    return state, data, key_sgd, new_key, trace, inner_key, outer_key, metrics\n\n'
           '  def h4c_optimize(training_state, data, key_sgd):\n'+opt+construct+
           '    return new_training_state, sgd_final_key, metrics\n\n')
    s=held
    start=s.index('  def training_step(')
    end=s.index('  # Initialize model params and training state.',start)
    s=s[:start]+split+s[end:]
    s=h4c_once(s,'    return (optimizer_state, params, key), metrics\n\n  def sgd_step(',
               H4C_MINIBATCH_TRACE+
               '    return (optimizer_state, params, key), metrics\n\n  def sgd_step(')
    # Return actual permutation and gradient-scan seed at each SGD pass.
    s=h4c_once(s,'    (optimizer_state, params, _), metrics = jax.lax.scan(\n'
                 '        functools.partial(minibatch_step, normalizer_params=normalizer_params),',
               '    (optimizer_state, params, minibatch_final_key), metrics = jax.lax.scan(\n'
               '        functools.partial(minibatch_step, normalizer_params=normalizer_params),')
    s=h4c_once(s,'    return (optimizer_state, params, key), metrics\n\n  def h4c_collect(',
               "    metrics = {**metrics, 'h4c_perm_key': key_perm,\n"
               "               'h4c_grad_key': key_grad, 'h4c_sgd_key': key,\n"
               "               'h4c_minibatch_final_key': minibatch_final_key}\n"
               '    return (optimizer_state, params, key), metrics\n\n  def h4c_collect(')
    s=h4c_once(s,'def readiness_train(\n',H4C_TRACE_SOURCE+trace_fn+'def causal_train(\n')
    s=h4c_once(s,"  raise RuntimeError('M470_H4_READINESS_EXECUTION_HOLD')\n",
               "  raise RuntimeError('M470_H4C_EXECUTION_HOLD')\n")
    contract=H4R_CONTRACT.replace('num_training_steps_per_epoch != 20',
                                 'num_training_steps_per_epoch != 1')
    contract=contract.replace('num_timesteps != 10240','num_timesteps != 512')
    contract=contract.replace('or num_envs != 16','or env_step_per_training_step != 512\n      or num_envs != 16')
    s=h4c_once(s,H4R_CONTRACT,contract)
    s=h4c_once(s,H4R_EXIT,H4C_EXIT)
    s=s.replace('h4r_audit_fn','h4c_audit_fn').replace('M470_H4_READINESS_CONFIG','M470_H4C_CONFIG')
    compile(s,'<held causal source>','exec')
    return s,original


def build_h4_causal_ppo(pinned_ppo_module, output):
    import inspect
    raw=Path(inspect.getfile(pinned_ppo_module.train)).read_bytes()
    from brax.training import acting
    acting_raw=Path(inspect.getfile(acting)).read_bytes()
    s,original=make_h4_causal_source(raw,acting_raw)
    with Path(output).open('x',encoding='utf8') as f:
        f.write(s)
    spec=importlib.util.spec_from_file_location('m463_h4_causal_ppo',str(output))
    if spec is None or spec.loader is None:
        raise RuntimeError('M470_H4C_MODULE_SPEC')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod,'train') or hasattr(mod,'readiness_train'):
        raise RuntimeError('M470_H4C_MODULE_ENTRY')
    return mod,{'original_brax_sha256':original,'acting_blob':H4C_ACTING_BLOB,
                'generated_sha256':sha256(s.encode()),
                'generated_file':str(Path(output).resolve())}


# H4-M1-2R: prospective matched exploratory contract, opt-in only.
# The default H4/H4R/H4C generated variants remain byte identical.
H4X_FINITE_SOURCE = '''    h4x_finite = jnp.asarray(True)
    # Raw SGD/minibatch metrics are still present, before host chunk means.
    for h4x_leaf in jax.tree_util.tree_leaves((data,new_training_state,state,metrics)):
      h4x_finite = h4x_finite & jnp.all(jnp.isfinite(h4x_leaf))
    metrics['h4x_finite'] = h4x_finite.astype(jnp.float32)
'''

H4X_CONFIG_SOURCE = '''  if (num_timesteps != 10485760 or num_evals != 3
      or num_training_steps_per_epoch != 20 or num_resets_per_eval != 1
      or num_envs != 8192 or num_eval_envs != 2 or batch_size != 1024
      or num_minibatches != 8 or num_updates_per_batch != 5
      or unroll_length != 32 or episode_length != 1000 or action_repeat != 1
      or process_count != 1 or local_device_count != 1 or local_devices_to_use != 1
      or seed != 1 or m470_resume_state_path is not None
      or restore_checkpoint_path is None or randomization_fn is None
      or not wrap_env or h4_chunk_fn is None):
    raise RuntimeError('M470_H4X_CONFIG')
'''

H4X_RESET_HELPER = '''  @jax.jit
  def h4x_dynamic_finite(tree):
    finite = jnp.asarray(True)
    for leaf in jax.tree_util.tree_leaves(tree):
      finite = finite & jnp.all(jnp.isfinite(leaf))
    return finite

'''

# Unique source anchors, reversible for the focused source-equivalence test.
H4X_PATCHES = (
    ('    h4_chunk_fn: Optional[Callable[..., None]] = None,\n',
     '    h4x_audit_fn: Optional[Callable[..., None]] = None,\n'
     '    h4_chunk_fn: Optional[Callable[..., None]] = None,\n'),
    ("  raise RuntimeError('M470_H4_EXECUTION_HOLD')\n",
     "  from m463_push_ppo_train import h4x_generated_guard\n"
     "  h4x_generated_guard(h4x_audit_fn, __file__)\n"),
    ('  key = jax.random.PRNGKey(seed)\n',
     H4X_CONFIG_SOURCE+'  key = jax.random.PRNGKey(seed)\n'),
    ('  env_state = reset_fn(key_envs)\n  # Discard',
     H4X_RESET_HELPER+
     "  dr = env.env.env\n"
     "  if type(dr).__name__ != 'BraxDomainRandomizationVmapWrapper':\n"
     "    raise RuntimeError('M470_H4X_DR_WRAPPER')\n"
     "  h4x_audit_fn('reset_before', keys=key_envs, local_key=local_key,\n"
     "                eval_key=eval_key, model=dr._mjx_model_v, axes=dr._in_axes)\n"
     "  env_state = reset_fn(key_envs)\n"
     "  h4x_audit_fn('reset_after', env_state=env_state, finite=h4x_dynamic_finite(env_state))\n"
     '  # Discard'),
    ('    return (new_training_state, state, new_key), metrics\n',
     H4X_FINITE_SOURCE+'    return (new_training_state, state, new_key), metrics\n'),
    ('      carry, metrics = h4_chunk(*carry)\n',
     "      h4x_audit_fn('chunk_before', index=idx+1, carry=carry)\n"
     '      carry, metrics = h4_chunk(*carry)\n'),
    ('      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], metrics)\n',
     "      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n"
     '      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], metrics)\n'
     "      h4x_audit_fn('chunk_ledger', index=idx+1)\n"),
    ('  if not eval_env:\n',
     "  h4x_audit_fn('initial', training_state=training_state, env_state=env_state,\n"
     "                finite=h4x_dynamic_finite(training_state))\n"
     '  if not eval_env:\n'),
    ('    metrics = evaluator.run_evaluation(\n',
     "    h4x_audit_fn('eval_before', step=0, key=evaluator._key)\n"
     '    metrics = evaluator.run_evaluation(\n'),
    ('    progress_fn(0, metrics)\n',
     "    h4x_audit_fn('eval_after', step=0, key=evaluator._key, metrics=metrics)\n"
     '    progress_fn(0, metrics)\n'),
    ('      epoch_key, local_key = jax.random.split(local_key)\n'
     '      epoch_keys = jax.random.split(epoch_key, local_devices_to_use)\n',
     '      epoch_key, local_key = jax.random.split(local_key)\n'
     '      epoch_keys = jax.random.split(epoch_key, local_devices_to_use)\n'
     "      h4x_audit_fn('epoch', keys=epoch_keys, local_key=local_key,\n"
     "                    training_state=training_state, env_state=env_state)\n"),
    ('      env_state = reset_fn(key_envs) if num_resets_per_eval > 0 else env_state\n',
     "      h4x_audit_fn('reset_before', keys=key_envs, local_key=local_key,\n"
     "                    eval_key=evaluator._key, model=dr._mjx_model_v, axes=dr._in_axes)\n"
     '      env_state = reset_fn(key_envs) if num_resets_per_eval > 0 else env_state\n'
     "      h4x_audit_fn('reset_after', env_state=env_state, finite=h4x_dynamic_finite(env_state))\n"),
    ('      metrics = evaluator.run_evaluation(\n',
     "      h4x_audit_fn('eval_before', step=current_step, key=evaluator._key)\n"
     '      metrics = evaluator.run_evaluation(\n'),
    ('      progress_fn(current_step, metrics)\n',
     "      h4x_audit_fn('eval_after', step=current_step, key=evaluator._key, metrics=metrics)\n"
     '      progress_fn(current_step, metrics)\n'),
    ('  total_steps = current_step\n',
     "  h4x_audit_fn('finish', training_state=training_state, env_state=env_state)\n"
     '  total_steps = current_step\n'),
)


def make_h4_exploratory_source(raw, *, enable_h4cc=False):
    """Same held H4 base; only read-only instrumentation and dispatch guards."""
    held, original = make_patched_source(raw, enable_resume=True, enable_h4=True, enable_h4cc=enable_h4cc)
    s = held
    # Initial and epoch evaluation anchors differ by indentation; match
    # complete lines, not substrings of longer indentation.
    for old,new in H4X_PATCHES:
        if old.startswith('    metrics = evaluator.run_evaluation('):
            old = '\n'+old
            new = '\n'+new
        s = h4c_once(s,old,new)
    if enable_h4cc:
        # Separate dispatch guard; H4X authorization can never open CCRC.
        s = h4c_once(s,
            '  from m463_push_ppo_train import h4x_generated_guard\n'
            '  h4x_generated_guard(h4x_audit_fn, __file__)\n',
            '  from m463_push_ppo_train import h4cc_generated_guard\n'
            '  h4cc_generated_guard(h4x_audit_fn, __file__, environment)\n')
    compile(s,'<H4 exploratory generated>','exec')
    return s,original


def normalize_h4_exploratory_source(s):
    for old,new in reversed(H4X_PATCHES):
        if old.startswith('    metrics = evaluator.run_evaluation('):
            old = '\n'+old
            new = '\n'+new
        s = h4c_once(s,new,old)
    return s


def h4cc_static_generated_regression(raw):
    """Offline source generation only: no JAX/Brax imports, no file writes."""
    import ast
    legacy,original=make_h4_exploratory_source(raw)
    cc,cc_original=make_h4_exploratory_source(raw,enable_h4cc=True)
    if original!=PINNED_SHA or cc_original!=original:
        raise RuntimeError('M470_H4CC_STATIC_ORIGINAL_PIN')
    legacy_sha=sha256(legacy.encode('utf8'))
    if legacy_sha!='8f30e5c695211b21815375c37b1bda67fcda98b2ee259a703e87b182c3402062':
        raise RuntimeError('M470_H4CC_STATIC_LEGACY_GENERATED_SHA '+legacy_sha)
    fields=lambda items:"extra_fields=('truncation', " + ', '.join(repr(k) for k in items) + '),'
    old=EXT_FIELDS+H4_EXT_FIELDS
    normalized=h4c_once(cc,fields(old+H4CC_EXT_FIELDS),fields(old))
    normalized=h4c_once(normalized,H4CC_METRICS_SOURCE,'')
    normalized=h4c_once(normalized,
        '  from m463_push_ppo_train import h4cc_generated_guard\n'
        '  h4cc_generated_guard(h4x_audit_fn, __file__, environment)\n',
        '  from m463_push_ppo_train import h4x_generated_guard\n'
        '  h4x_generated_guard(h4x_audit_fn, __file__)\n')
    if normalized!=legacy or ast.dump(ast.parse(normalized))!=ast.dump(ast.parse(legacy)):
        raise RuntimeError('M470_H4CC_STATIC_GENERATED_DIFF')
    compile(cc,'<CCRC generated static>','exec')
    compile(legacy,'<H4 legacy generated static>','exec')
    return {'original_sha256':original,'legacy_sha256':legacy_sha,
            'ccrc_sha256':sha256(cc.encode('utf8')),
            'normalized_byte_equal':True,'normalized_ast_equal':True,
            'generated_compile':True}

# H4-M6 only. A separate generated source, shared by REF6/RSS. No legacy edits.
H4M6_EXT_FIELDS = tuple('h4m6_'+k for k in (
    'qualified','event_terminal','start','event_side','eligible','tick_age',
    'tick_side','positive_start','completed','close_terminal','close_truncation',
    'close_boundary','close_command','close_event','bad','opportunity_side',
    'attempt_side','factor','raw_stand','shadow_stand','actual_stand',
    'shadow_relief','delivered_relief','base_reward','expected_reward'))
H4M6_METRICS_SOURCE = '''    # H4-M6: actual PPO data, never a second rollout or loss replacement.
    m6 = lambda key: extras['h4m6_'+key]
    elig = m6('eligible') > 0
    m6k = m6('tick_age')
    m6offset = jnp.arange(unroll_length)[None,:]
    m6bad = ((m6('bad')>0) | (data.reward != m6('expected_reward')) |
             (~jnp.isfinite(data.reward)) |
             (elig & ((m6k<1) | (m6k>50) | (data.discount!=1) |
                      (extras['truncation']!=0))) |
             ((~elig) & ((m6('factor')!=1) | (m6('shadow_relief')!=0) |
                         (m6('delivered_relief')!=0))) |
             (m6('shadow_relief')<0) | (m6('delivered_relief')<0) |
             (m6('delivered_relief')>m6('shadow_relief')) |
             (m6('shadow_stand')>m6('raw_stand')) |
             (m6('actual_stand')>m6('raw_stand')))
    for name in ('factor','raw_stand','shadow_stand','actual_stand','shadow_relief',
                 'delivered_relief','base_reward','expected_reward'):
        m6bad = m6bad | (~jnp.isfinite(m6(name)))
    coverage['m463_h4m6_bad_per_rollout'] = h4_count(m6bad)
    for side in (1,2):
        ev = m6('event_side')==side
        tick = m6('tick_side')==side
        for name in ('qualified','event_terminal','start'):
            coverage[f'm463_h4m6_{side}_{name}_per_rollout'] = h4_count(ev & (m6(name)>0))
        for name in ('eligible','positive_start','completed','close_terminal',
                     'close_truncation','close_boundary','close_command','close_event'):
            coverage[f'm463_h4m6_{side}_{name}_per_rollout'] = h4_count(tick & (m6(name)>0))
        for name in ('opportunity','attempt'):
            coverage[f'm463_h4m6_{side}_{name}_per_rollout'] = h4_count(m6(name+'_side')==side)
        for w in (1,10,25,50):
            cell = tick & elig & (m6k==w)
            coverage[f'm463_h4m6_{side}_reached_{w}_per_rollout'] = h4_count(cell)
            coverage[f'm463_h4m6_{side}_same_unroll_{w}_per_rollout'] = h4_count(cell & (m6offset>=w))
        for off in range(32):
            coverage[f'm463_h4m6_{side}_offset_{off}_per_rollout'] = h4_count(tick & elig & (m6offset==off))
        for name in ('shadow_relief','delivered_relief'):
            coverage[f'm463_h4m6_{side}_{name}_sum'] = jnp.sum(jnp.where(tick,m6(name),0.))
            coverage[f'm463_h4m6_{side}_{name}_same_unroll_sum'] = jnp.sum(jnp.where(tick & elig & (m6offset>=m6k),m6(name),0.))
    for name in ('base_reward','expected_reward','shadow_relief','delivered_relief'):
        coverage[f'm463_h4m6_{name}_sum'] = jnp.sum(m6(name))
    coverage['m463_h4m6_transition_reward_sum'] = jnp.sum(data.reward)
    coverage['m463_h4m6_ppo_scaled_relief_sum'] = jnp.sum(m6('delivered_relief')*reward_scaling)
'''

def make_h4m6_source(raw):
    """Held source generator; do not import/execute generated train."""
    base,original = make_h4_exploratory_source(raw,enable_h4cc=True)
    if original!=PINNED_SHA:
        raise RuntimeError('M470_H4M6_ORIGINAL_PIN')
    old_fields = EXT_FIELDS+H4_EXT_FIELDS+H4CC_EXT_FIELDS
    fmt = lambda fields: "extra_fields=('truncation', " + ', '.join(repr(k) for k in fields) + '),'
    old_guard = ('  from m463_push_ppo_train import h4cc_generated_guard\n'
                 '  h4cc_generated_guard(h4x_audit_fn, __file__, environment)\n')
    new_guard = ('  from m463_push_ppo_train import h4m6_generated_guard\n'
                 '  h4m6_generated_guard(h4x_audit_fn, __file__, environment)\n')
    s = h4c_once(base,fmt(old_fields),fmt(old_fields+H4M6_EXT_FIELDS))
    s = h4c_once(s,H4CC_METRICS_SOURCE,H4CC_METRICS_SOURCE+H4M6_METRICS_SOURCE)
    s = h4c_once(s,old_guard,new_guard)
    reverse = h4c_once(s,new_guard,old_guard)
    reverse = h4c_once(reverse,H4CC_METRICS_SOURCE+H4M6_METRICS_SOURCE,H4CC_METRICS_SOURCE)
    reverse = h4c_once(reverse,fmt(old_fields+H4M6_EXT_FIELDS),fmt(old_fields))
    if reverse!=base:
        raise RuntimeError('M470_H4M6_GENERATED_REVERSE')
    compile(s,'<H4M6 held generated>','exec')
    return s,original


# H4-M8: staged held generator. Not reachable from the production builder.
H4M8_EXT_FIELDS = tuple('h4m8_'+k for k in (
    'qualified','event_terminal','start','event_side','eligible','tick_age',
    'tick_side','weight8','positive_start','completed','close_terminal',
    'close_truncation','close_boundary','close_command','close_event',
    'opportunity_side','attempt_side','bad','mass','h2','cost','shadow'))


def h4m8_learning_reward(xp, native, discount, truncation, extras, treatment):
    """Pure batch arithmetic. No new loss, physics, or policy computation."""
    treatment=xp.asarray(treatment)
    if treatment.shape!=() or treatment.dtype!=xp.bool_:
        raise RuntimeError('M470_H4M8_TREATMENT_SCHEMA')
    if native.ndim!=2 or native.shape[1]!=32 or native.dtype!=xp.float32:
        raise RuntimeError('M470_H4M8_REWARD_SCHEMA')
    if discount.shape!=native.shape or truncation.shape!=native.shape:
        raise RuntimeError('M470_H4M8_MASK_SHAPE')
    for key in H4M8_EXT_FIELDS:
        x=extras[key]
        dtype=xp.float32 if key in ('h4m8_mass','h4m8_h2','h4m8_cost','h4m8_shadow') else xp.int32
        if x.shape!=native.shape or x.dtype!=dtype:
            raise RuntimeError('M470_H4M8_EXTRA_SCHEMA '+key)
    e=extras['h4m8_eligible']; k=extras['h4m8_tick_age']; w=extras['h4m8_weight8']
    c=extras['h4m8_cost']; shadow=extras['h4m8_shadow']
    mass=extras['h4m8_mass']; h2=extras['h4m8_h2']
    expected_w=xp.where(e==1,xp.minimum(8,xp.minimum(xp.maximum(0,k-7),xp.maximum(0,51-k))),0)
    allowed=(e==1)&(discount==1)&(truncation==0)
    desired=xp.where(allowed,shadow,xp.asarray(0.,xp.float32))
    # Selecting original leaf preserves negative zero and unchanged reward bits.
    learning=xp.where(treatment & allowed & (desired>0),native-desired,native)
    actual=xp.where(treatment & allowed & (desired>0),native-learning,xp.asarray(0.,xp.float32))
    bad=((extras['h4m8_bad']!=0)|(~xp.isfinite(native))|(~xp.isfinite(learning))|
         (~xp.isfinite(mass))|(~xp.isfinite(h2))|(~xp.isfinite(c))|(~xp.isfinite(shadow))|
         (mass<=0)|(h2<0)|(c<0)|(c>1)|(shadow<0)|(shadow>xp.asarray(.005,xp.float32))|
         ((e!=0)&(e!=1))|((discount!=0)&(discount!=1))|((truncation!=0)&(truncation!=1))|
         ((e==1)&((k<1)|(k>50)))|((e==0)&(k!=0))|(w!=expected_w)|
         ((w==0)&(shadow!=0))|((w>0)&((discount!=1)|(truncation!=0)))|
         (actual<0))
    href=mass*xp.asarray(.793,xp.float32)*xp.asarray(.35,xp.float32)
    expected_c=h2/(href*href+h2)
    expected_shadow=xp.where(w>0,xp.asarray(.25,xp.float32)*xp.asarray(.02,xp.float32)*
                    (w.astype(xp.float32)/xp.asarray(8.,xp.float32))*c,xp.asarray(0.,xp.float32))
    # Exact arithmetic comparison is a conservative technical guard; a compiled
    # context mismatch is STOP, not permission to adjust a tolerance.
    bad=bad | (expected_c!=c) | (expected_shadow!=shadow)
    for key in ('qualified','event_terminal','start','eligible','positive_start','completed',
                'close_terminal','close_truncation','close_boundary','close_command','close_event','bad'):
        x=extras['h4m8_'+key]
        bad=bad | ((x!=0)&(x!=1))
    for key in ('event_side','tick_side','opportunity_side','attempt_side'):
        x=extras['h4m8_'+key]
        bad=bad | (x<0)|(x>2)
    bad=bad | ((extras['h4m8_start']+extras['h4m8_event_terminal'])!=extras['h4m8_qualified'])
    bad=bad | ((e==1)&(extras['h4m8_tick_side']==0))
    return learning,desired,actual,bad


H4M8_TRANSFORM_SOURCE = '''    # Common collected native data is preserved for coverage and reporting.
    from m463_instrument_brax import h4m8_learning_reward
    h8_reward,h8_desired,h8_actual,h8_bad = h4m8_learning_reward(
        jnp,data.reward,data.discount,data.extras['state_extras'],h4m8_treatment)
    learning_data = data._replace(reward=jax.lax.stop_gradient(h8_reward))
'''

H4M8_METRICS_SOURCE = '''    # Exact collected batch; no extra rollout or optimizer invocation.
    coverage['h4m8_bad_per_rollout'] = jnp.sum(h8_bad.astype(jnp.float32))
    coverage['h4m8_desired_sum'] = jnp.sum(h8_desired)
    coverage['h4m8_actual_sum'] = jnp.sum(h8_actual)
    coverage['h4m8_native_reward_sum'] = jnp.sum(data.reward)
    coverage['h4m8_learning_reward_sum'] = jnp.sum(learning_data.reward)
    coverage['h4m8_round_to_identity_count'] = jnp.sum(
        ((h8_desired>0)&(h8_actual==0)&h4m8_treatment).astype(jnp.float32))
    h8 = data.extras['state_extras']
    for h8side in (1,2):
      event_side=h8['h4m8_event_side']==h8side
      tick_side=h8['h4m8_tick_side']==h8side
      prefix='h4m8_side_'+str(h8side)+'_'
      for name in ('qualified','start','event_terminal'):
        coverage[prefix+name]=jnp.sum((event_side&(h8['h4m8_'+name]==1)).astype(jnp.float32))
      for name in ('eligible','positive_start','completed','close_terminal',
                   'close_truncation','close_boundary','close_command','close_event'):
        coverage[prefix+name]=jnp.sum((tick_side&(h8['h4m8_'+name]==1)).astype(jnp.float32))
      coverage[prefix+'weight8']=jnp.sum(jnp.where(tick_side,h8['h4m8_weight8'],0))
      coverage[prefix+'reach25']=jnp.sum((tick_side&(h8['h4m8_tick_age']==25)).astype(jnp.float32))
      coverage[prefix+'opportunities']=jnp.sum((h8['h4m8_opportunity_side']==h8side).astype(jnp.float32))
      coverage[prefix+'attempts']=jnp.sum((h8['h4m8_attempt_side']==h8side).astype(jnp.float32))
      coverage[prefix+'desired']=jnp.sum(jnp.where(tick_side,h8_desired,0.))
      coverage[prefix+'actual']=jnp.sum(jnp.where(tick_side,h8_actual,0.))
'''


def make_h4m8_source(raw):
    """Held only; separate generator, byte-reversible to accepted CCRC base."""
    base,original=make_h4_exploratory_source(raw,enable_h4cc=True)
    old=EXT_FIELDS+H4_EXT_FIELDS+H4CC_EXT_FIELDS
    fmt=lambda fields: "extra_fields=('truncation', " + ', '.join(repr(k) for k in fields) + '),'
    patches=(
        (fmt(old),fmt(old+H4M8_EXT_FIELDS)),
        ('    h4x_audit_fn: Optional[Callable[..., None]] = None,\n',
         '    h4m8_treatment=None,\n    h4x_audit_fn: Optional[Callable[..., None]] = None,\n'),
        ('  from m463_push_ppo_train import h4cc_generated_guard\n'
         '  h4cc_generated_guard(h4x_audit_fn, __file__, environment)\n',
         "  raise RuntimeError('M470_H4M8_GENERATED_EXECUTION_HOLD')\n"),
        ('    assert data.discount.shape[1:] == (unroll_length,)\n',
         '    assert data.discount.shape[1:] == (unroll_length,)\n'+H4M8_TRANSFORM_SOURCE),
        ('sgd_step, data=data, normalizer_params=normalizer_params',
         'sgd_step, data=learning_data, normalizer_params=normalizer_params'),
        (H4CC_METRICS_SOURCE,H4CC_METRICS_SOURCE+H4M8_METRICS_SOURCE),
    )
    s=base
    for a,b in patches:
        s=h4c_once(s,a,b)
    reverse=s
    for a,b in reversed(patches):
        reverse=h4c_once(reverse,b,a)
    if reverse!=base or original!=PINNED_SHA:
        raise RuntimeError('M470_H4M8_GENERATED_REVERSE')
    compile(s,'<H4M8 held generated>','exec')
    return s,original


# H4-M8-2B: integrated held generation, distinct from accepted core generator.
# This module never imports or executes generated CAM training while HOLD.
def h4m8_batch_contract(xp, extras, before, after):
    """Check per-world latch continuity, native qualification and exact ledgers."""
    x=lambda k:extras['h4m8_'+k]
    e=x('eligible')==1
    start=x('start')==1
    complete=x('completed')==1
    age=x('tick_age')
    side=x('tick_side')
    q=x('qualified')==1
    close=sum(x('close_'+k) for k in ('terminal','truncation','boundary','command','event'))
    n=e.shape[0]
    for z in (before,after):
        for k in ('active','age','side','positive','consumed'):
            if z['h4m8_'+k].shape!=(n,) or z['h4m8_'+k].dtype!=xp.int32:
                raise RuntimeError('M470_H4M8_CARRY_SCHEMA '+k)
    pending=start | (e & (~complete))
    next_age=xp.where(e & (~complete),age,0)
    next_side=xp.where(pending,xp.where(start,x('event_side'),side),0)
    prev=xp.concatenate((before['h4m8_active'][:,None]>0,pending[:,:-1]),axis=1)
    prev_age=xp.concatenate((before['h4m8_age'][:,None],next_age[:,:-1]),axis=1)
    prev_side=xp.concatenate((before['h4m8_side'][:,None],next_side[:,:-1]),axis=1)
    bad=(extras['h4_bad']!=0)|(extras['h4cc_bad']!=0)
    bad=bad | (q!=(extras['h4_event_qual']>0)) | (x('event_side')!=extras['h4_event_qual'])
    bad=bad | (x('event_terminal')!=(q & (extras['h4_source_terminal']>0)).astype(xp.int32))
    bad=bad | (close<0)|(close>1)|(e.astype(xp.int32)+close!=prev.astype(xp.int32))
    bad=bad | (start & prev) | (side!=xp.where(prev,prev_side,0))
    bad=bad | (e & (age!=prev_age+1)) | (complete!=(e & (age==50)))
    bad=bad | ((x('positive_start')>0)&((~e)|(x('shadow')<=0)))
    bad=bad | (x('close_terminal')>0)&(extras['h4_source_terminal']==0)
    for k,last in (('active',pending),('age',next_age),('side',next_side)):
        bad=bad | (after['h4m8_'+k][:,None]!=last[:,-1:])
    prev_positive=before['h4m8_positive']>0
    consumed=before['h4m8_consumed']>0
    for k in range(e.shape[1]):
        positive=e[:,k] & (x('shadow')[:,k]>0)
        expected=positive & (~prev_positive)
        # A scalar mismatch is enough to reject the entire batch.
        bad=bad | xp.any((x('positive_start')[:,k]>0)!=expected)
        consumed=consumed & (extras['h4_boundary'][:,k]==0)
        bad=bad | xp.any(q[:,k]&consumed)
        consumed=consumed|q[:,k]
        prev_positive=pending[:,k]&(~start[:,k])&(prev_positive|positive)
    bad=bad | xp.any(after['h4m8_positive']!=(prev_positive.astype(xp.int32)))
    bad=bad | xp.any(after['h4m8_consumed']!=(consumed.astype(xp.int32)))
    return bad


H4M8_UPDATE_BLOCK = '''    # Update normalization params and normalize observations.
    normalizer_params = running_statistics.update(
        training_state.normalizer_params,
        _remove_pixels(data.observation),
        pmap_axis_name=_PMAP_AXIS_NAME,
    )

    (optimizer_state, params, _), metrics = jax.lax.scan(
        functools.partial(
            sgd_step, data=learning_data, normalizer_params=normalizer_params
        ),
        (training_state.optimizer_state, training_state.params, key_sgd),
        (),
        length=num_updates_per_batch,
    )
'''

H4M8_GATED_UPDATE_BLOCK = '''    # Validity is an input to the conditional, not a post-SGD metric.
    from m463_instrument_brax import h4m8_batch_contract
    h8_bad = h8_bad | h4m8_batch_contract(
        jnp,data.extras['state_extras'],h8_before,state.info)
    h8_valid = ~jnp.any(h8_bad)
    for h8_leaf in jax.tree_util.tree_leaves((data,training_state,state,learning_data)):
      h8_valid = h8_valid & jnp.all(jnp.isfinite(h8_leaf))
    # Single device is frozen in H4X_CONFIG_SOURCE; all replicas agree anyway.
    h8_valid = jax.lax.pmin(h8_valid.astype(jnp.int32), _PMAP_AXIS_NAME) == 1
    def h8_update(_):
      norm = running_statistics.update(
          training_state.normalizer_params,
          _remove_pixels(data.observation),
          pmap_axis_name=_PMAP_AXIS_NAME,
      )
      (opt, par, _), met = jax.lax.scan(
          functools.partial(sgd_step, data=learning_data, normalizer_params=norm),
          (training_state.optimizer_state, training_state.params, key_sgd),
          (), length=num_updates_per_batch,
      )
      return opt,par,norm,met
    def h8_reject(_):
      # eval_shape traces shape metadata only; this branch performs no update.
      meta = jax.eval_shape(h8_update,None)[3]
      met = jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)
      return training_state.optimizer_state,training_state.params,training_state.normalizer_params,met
    optimizer_state,params,normalizer_params,metrics = jax.lax.cond(
        h8_valid,h8_update,h8_reject,None)
    # Keep actual consumed cost separate from desired on a rejected batch.
    h8_actual = jnp.where(h8_valid,h8_actual,jnp.zeros_like(h8_actual))
'''

H4M8_CHUNK_OLD = '''  def h4_chunk(training_state, state, key):
    carry, metrics = jax.lax.scan(
        training_step, (training_state, state, key), (), length=5)
    return carry, jax.tree_util.tree_map(jnp.mean, metrics)
'''

H4M8_CHUNK_HELD = '''  def h4_chunk(training_state, state, key):
    # A failed batch latches STOP for all remaining scan slots. Do not
    # collect more transitions or invoke optimizer/normalizer in those slots.
    def h8_scan(carry, unused):
      original, failed = carry
      def collect(c):
        out, met = training_step(c,None)
        stop = (met['h4m8_batch_rejected']>0) | (met['h4x_finite']!=1)
        return (out,stop),met
      def skip(c):
        meta = jax.eval_shape(training_step,c,None)[1]
        met = jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)
        return (c,jnp.asarray(True)),met
      return jax.lax.cond(failed,skip,collect,original)
    (carry,failed), metrics = jax.lax.scan(
        h8_scan, ((training_state,state,key),jnp.asarray(False)),(),length=5)
    reduced = jax.tree_util.tree_map(jnp.mean,metrics)
    for k,v in metrics.items():
      if k.startswith('h4m8_'):
        reduced[k] = jnp.sum(v,axis=0)
    metrics = reduced
    metrics['h4m8_chunk_failed'] = failed.astype(jnp.float32)
    return carry, metrics
'''

def make_h4m8_integrated_source(raw):
    """Generate, reverse-check and compile only; unconditional train HOLD remains."""
    base,original=make_h4m8_source(raw)
    old_step='        env_steps=training_state.env_steps + env_step_per_training_step,\n'
    new_step='        env_steps=jax.lax.cond(h8_valid,lambda _:training_state.env_steps+env_step_per_training_step,lambda _:training_state.env_steps,None),\n'
    host_anchor="      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n"
    patches=(
        (H4M8_UPDATE_BLOCK,H4M8_GATED_UPDATE_BLOCK),
        (old_step,new_step),
        ('    training_state, state, key = carry\n',
         "    training_state, state, key = carry\n"
         "    h8_before = {k:state.info[k] for k in ('h4m8_active','h4m8_age','h4m8_side','h4m8_positive','h4m8_consumed')}\n"),
        (H4M8_METRICS_SOURCE,H4M8_METRICS_SOURCE+
         "    coverage['h4m8_batch_collected'] = jnp.asarray(1.,jnp.float32)\n"
         "    coverage['h4m8_batch_rejected'] = (~h8_valid).astype(jnp.float32)\n"
         "    coverage['h4m8_batch_committed'] = h8_valid.astype(jnp.float32)\n"
         "    coverage['h4m8_consumed_learning_sum'] = jnp.where(h8_valid,jnp.sum(learning_data.reward),0.)\n"
         "    for h8side in (1,2):\n"
         "      h8prefix='h4m8_side_'+str(h8side)+'_'\n"
         "      coverage[h8prefix+'pending_before']=jnp.sum(((h8_before['h4m8_active']>0)&(h8_before['h4m8_side']==h8side)).astype(jnp.float32))\n"
         "      h8positive=(h8['h4m8_tick_side']==h8side)&(h8_desired>0)\n"
         "      coverage[h8prefix+'positive_rows']=jnp.sum(h8positive.astype(jnp.float32))\n"
         "      coverage[h8prefix+'delivered_rows']=jnp.sum((h8positive&(h8_actual>0)&h8_valid).astype(jnp.float32))\n"
         "      coverage[h8prefix+'consumed_desired']=jnp.where(h8_valid & h4m8_treatment,jnp.sum(jnp.where(h8positive,h8_desired,0.)),0.)\n"
         "      coverage[h8prefix+'pending_after']=jnp.sum(((state.info['h4m8_active']>0)&(state.info['h4m8_side']==h8side)).astype(jnp.float32))\n"
         "      for h8k in range(1,51):\n"
         "        coverage[h8prefix+'age_'+str(h8k)]=jnp.sum(((h8['h4m8_tick_side']==h8side)&(h8['h4m8_tick_age']==h8k)).astype(jnp.float32))\n"
         "      for h8k in range(unroll_length):\n"
         "        coverage[h8prefix+'offset_'+str(h8k)]=jnp.sum(((h8['h4m8_tick_side'][:,h8k]==h8side)&(h8['h4m8_shadow'][:,h8k]>0)).astype(jnp.float32))\n"),
        (H4M8_CHUNK_OLD,H4M8_CHUNK_HELD),
        ('((h8_desired>0)&(h8_actual==0)&h4m8_treatment).astype(jnp.float32)',
         '((h8_desired>0)&(h8_actual==0)&h4m8_treatment&h8_valid).astype(jnp.float32)'),
        ('    h4m8_treatment=None,\n','    h4m8_treatment=None,\n    h4m8_abort_fn=None,\n'),
        (host_anchor,
         "      if float(metrics['h4m8_chunk_failed']) != 0.:\n"
         "        if h4m8_abort_fn is None:\n"
         "          raise RuntimeError('M470_H4M8_ABORT_CALLBACK_MISSING')\n"
         "        h4m8_abort_fn(idx+1,carry,metrics)\n"
         "        raise RuntimeError('M470_H4M8_PRE_SGD_OR_FINITE_STOP')\n"+host_anchor),
    )
    s=base
    for old,new in patches:
        s=h4c_once(s,old,new)
    back=s
    for old,new in reversed(patches):
        back=h4c_once(back,new,old)
    if back!=base or s.count("raise RuntimeError('M470_H4M8_GENERATED_EXECUTION_HOLD')")!=1:
        raise RuntimeError('M470_H4M8_INTEGRATION_REVERSE_OR_HOLD')
    compile(s,'<CAM integrated held>','exec')
    return s,original


def h4m8_build_held(raw):
    """Common generated source for either arm; no module import/write/dispatch."""
    s,original=make_h4m8_integrated_source(raw)
    return s,{'original_brax_sha256':original,
              'instrumented_sha256':sha256(s.encode('utf8')),
              'extra_fields':list(EXT_FIELDS+H4_EXT_FIELDS+H4CC_EXT_FIELDS+H4M8_EXT_FIELDS),
              'runtime_authorized':False,'generated_execution_hold':True}


# H4-M12-1: held reset-edge continuation core. No executable builder entry.
H4M12_HISTORICAL_GENERATED_SHA = '8f30e5c695211b21815375c37b1bda67fcda98b2ee259a703e87b182c3402062'


def make_h4m12_held_source(raw):
    """One original CTRL epoch; reversible host-boundary changes only.

    The generated train function is unconditionally held. A future reviewed
    integration must supply actual callbacks, authorization and budget guards.
    No module import, native call, checkpoint read or write here.
    """
    base, original = make_h4_exploratory_source(raw)
    if original != PINNED_SHA or sha256(base.encode('utf8')) != H4M12_HISTORICAL_GENERATED_SHA:
        raise RuntimeError('M470_H4M12_HISTORICAL_GENERATOR_PIN')
    config = H4X_CONFIG_SOURCE.replace('num_timesteps != 10485760 or num_evals != 3',
                                       'num_timesteps != 5242880 or num_evals != 2')
    config = config.replace('seed != 1 or m470_resume_state_path is not None',
                            'seed != 1 or m470_resume_state_path is None\n'
                            '      or m470_resume_expected_steps != 10485760')
    config = config.replace('restore_checkpoint_path is None or randomization_fn is None',
                            'restore_checkpoint_path is not None or randomization_fn is None')
    config = config.replace('M470_H4X_CONFIG', 'M470_H4M12_CONFIG')
    old_chunk = '''  if (num_training_steps_per_epoch != 20 or num_evals != 3
      or num_resets_per_eval != 1 or num_timesteps != 10485760
      or num_envs != 8192 or unroll_length != 32 or action_repeat != 1
      or h4_chunk_fn is None or m470_resume_state_path is not None):
    raise RuntimeError('M470_H4_CHUNK_CONTRACT')
'''
    new_chunk = old_chunk.replace('num_evals != 3','num_evals != 2').replace(
        'num_timesteps != 10485760','num_timesteps != 5242880').replace(
        'm470_resume_state_path is not None','m470_resume_state_path is None').replace(
        'M470_H4_CHUNK_CONTRACT','M470_H4M12_CHUNK_CONTRACT')
    patches = (
        ("  from m463_push_ppo_train import h4x_generated_guard\n"
         "  h4x_generated_guard(h4x_audit_fn, __file__)\n",
         "  raise RuntimeError('M470_H4M12_GENERATED_EXECUTION_HOLD')\n"),
        (H4X_CONFIG_SOURCE, config),
        (old_chunk, new_chunk),
        ("  h4x_audit_fn('reset_before', keys=key_envs, local_key=local_key,\n"
         "                eval_key=eval_key, model=dr._mjx_model_v, axes=dr._in_axes)\n",
         "  h4x_audit_fn('template_reset_before', keys=key_envs, local_key=local_key,\n"
         "                eval_key=eval_key, model=dr._mjx_model_v, axes=dr._in_axes)\n"),
        ("  h4x_audit_fn('reset_after', env_state=env_state, finite=h4x_dynamic_finite(env_state))\n"
         "  # Discard",
         "  h4x_audit_fn('template_reset_after', env_state=env_state, finite=h4x_dynamic_finite(env_state))\n"
         "  # Discard"),
        ("    restored = m470_payload['training_state']\n",
         """    if (jax.tree_util.tree_structure(m470_payload) !=
        jax.tree_util.tree_structure(m470_template)):
      raise RuntimeError('M470_H4M12_RESTORE_TREE')
    for ref_leaf, restored_leaf in zip(jax.tree_util.tree_leaves(m470_template),
                                       jax.tree_util.tree_leaves(m470_payload)):
      ra, rb = np.asarray(jax.device_get(ref_leaf)), np.asarray(jax.device_get(restored_leaf))
      if ra.shape != rb.shape or ra.dtype != rb.dtype or not np.isfinite(rb).all():
        raise RuntimeError('M470_H4M12_RESTORE_LEAF')
    h4x_audit_fn('restore_payload', template=m470_template, payload=m470_payload)
    restored = m470_payload['training_state']
"""),
        ("    env_state = reset_fn(key_envs)\n\n  if num_timesteps == 0:\n",
         """    h4x_audit_fn('restore_reset_before', keys=key_envs, local_key=local_key,
                  eval_key=m470_eval_rng, model=dr._mjx_model_v, axes=dr._in_axes)
    env_state = reset_fn(key_envs)
    h4x_audit_fn('restore_reset_after', env_state=env_state,
                  finite=h4x_dynamic_finite(env_state))

  if num_timesteps == 0:
"""),
        ("  assert total_steps >= num_timesteps\n",
         "  if total_steps != 15728640:\n"
         "    raise RuntimeError('M470_H4M12_FINAL_STEPS')\n"),
    )
    s = base
    for old, new in patches:
        s = h4c_once(s, old, new)
    back = s
    for old, new in reversed(patches):
        back = h4c_once(back, new, old)
    if back != base or s.count("raise RuntimeError('M470_H4M12_GENERATED_EXECUTION_HOLD')") != 1:
        raise RuntimeError('M470_H4M12_REVERSE_OR_HOLD')
    compile(s, '<H4-M12 held generated>', 'exec')
    return s, original


def make_h4m12_integrated_source(raw):
    """Same held core; distinct fail-closed entry, parent byte check, no loss edits."""
    base, original = make_h4m12_held_source(raw)
    patches = (
        # Only the deserialization template gets JAX's scalar dtype. The
        # upstream fresh Python env_steps=0 is not an ndarray until pmap.
        ("    m470_template = {\n"
         "        'training_state': training_state,\n",
         "    m470_template = {\n"
         "        'training_state': training_state.replace(\n"
         "            env_steps=jnp.asarray(training_state.env_steps)),\n"),
        ("  raise RuntimeError('M470_H4M12_GENERATED_EXECUTION_HOLD')\n",
         "  from m463_push_ppo_train import h4m12_generated_guard\n"
         "  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path)\n"),
        ("    m470_payload = _m470_serialization.from_bytes(\n"
         "        m470_template, m470_file.read_bytes())\n",
         "    from hashlib import sha256 as _m470_sha\n"
         "    m470_raw = m470_file.read_bytes()\n"
         "    if _m470_sha(m470_raw).hexdigest() != '9b19312da08d71513ad8fa6638c632401bec20e09399fdf4a9f6f6e2b2619c80':\n"
         "      raise RuntimeError('M470_H4M12_PARENT_CHANGED')\n"
         "    m470_payload = _m470_serialization.from_bytes(m470_template, m470_raw)\n"),
    )
    s = base
    for old,new in patches:
        s=h4c_once(s,old,new)
    back=s
    for old,new in reversed(patches):
        back=h4c_once(back,new,old)
    if back!=base:
        raise RuntimeError('M470_H4M12_INTEGRATION_PROJECTION')
    compile(s,'<H4-M12 integrated generated>','exec')
    return s,original

# H4RED_GENERATOR_BEGIN
# Read-only compact statistics from the very same PPO-consumed Transition.
H4RED_METRICS_SOURCE = '''    red_first = he & (~hr)
    red_repeat = he & hr
    red_late = ha >= 240
    red_assigned = extras['h4_assigned'] > 0
    red_target = extras['h4_target']
    red_gap = extras['m463_repeat_gap']
    red_side = extras['m463_support_side']
    red_direction = extras['m463_direction']
    red_matched = extras['m463_repeat_side_matched'] > 0
    red_left = (red_side == 1) & (red_direction == 2)
    red_right = (red_side == 2) & (red_direction == 3)
    red_invalid = (
        (red_assigned & ((extras['h4_boundary'] == 0) | (ha != 0) |
                         (hc != 1) | (red_target < 12) | (red_target > 343))) |
        (he & ((hc != 1) | (ha < red_target) | (ha > red_target + 8) |
               (red_side < 0) | (red_side > 3) |
               (red_direction < 0) | (red_direction > 5))) |
        (red_first & ((red_target < 12) | (red_target > 343) |
                      (ha < 12) | (ha > 351))) |
        (red_repeat & ((ha < 27) | (ha > 389) |
                       (red_gap < 15) | (red_gap > 38))) |
        (hr & (~he)) |
        (red_matched & ((~red_repeat) | (~(red_left | red_right)))))
    red_stand = (red_repeat & (hc == 1) & red_late & (ha <= 389) &
                 (extras['h4_repeat_origin_motion'] == 0) &
                 (extras['h4_motion'] == 0) & (extras['h4_actor_motion'] == 0))
    for red_name, red_mask in (
        ('bad', red_invalid), ('assigned', red_assigned),
        ('late_assigned', red_assigned & (red_target >= 240)),
        ('first', red_first), ('late_first', red_first & red_late),
        ('repeat', red_repeat), ('late_repeat', red_repeat & red_late)):
        coverage['m463_h4_red_'+red_name+'_per_rollout'] = h4_count(red_mask)
    for red_s, red_match in ((1, red_left), (2, red_right)):
        red_joint = red_stand & red_matched & red_match
        for red_name, red_mask in (
            ('matched', red_repeat & red_matched & red_match),
            ('joint', red_joint),
            ('gap', red_joint & (red_gap >= 30) & (red_gap <= 38))):
            coverage['m463_h4_red_'+red_name+'_'+str(red_s)+'_per_rollout'] = h4_count(red_mask)
'''


def make_h4red_integrated_source(raw):
    """Exact M12 generated source plus a distinct guard and metric reducer."""
    base, original = make_h4m12_integrated_source(raw)
    if sha256(base.encode('utf8')) != '7f9abc070e38bc287ae1948a3f55ee625d457d0abed6fe99bebf5fdf2ed9c37a':
        raise RuntimeError('M470_H4RED_M12_GENERATOR_PIN')
    guard = '  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path)\n'
    red_guard = '  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, red=True)\n'
    anchor = '    metrics = {**metrics, **coverage, **m464_tail}\n'
    source = h4c_once(base, guard, red_guard)
    source = h4c_once(source, anchor, H4RED_METRICS_SOURCE + anchor)
    back = h4c_once(h4c_once(source, H4RED_METRICS_SOURCE + anchor, anchor), red_guard, guard)
    if back != base:
        raise RuntimeError('M470_H4RED_GENERATOR_PROJECTION')
    compile(source, '<H4RED generated>', 'exec')
    return source, original
# H4RED_GENERATOR_END

# H4R11_GENERATOR_BEGIN
R11_EXT_FIELDS=tuple('r11_'+k for k in (
    'bad','open','open_side','close','touch','transfer','rejected','side',
    'before_active','after_active','before_used','after_used',
    'native','score','desired','actual'))


def r11_batch_contract(xp, reward, discount, extras, before, after):
    """Validate the exact PPO-consumed batch, not a replay or shadow reward."""
    x=lambda k:extras['r11_'+k]
    if reward.shape!=(8192,32) or reward.dtype!=xp.float32 or discount.shape!=reward.shape:
        raise RuntimeError('M470_R11_BATCH_SCHEMA')
    for k in R11_EXT_FIELDS:
        if extras[k].shape!=reward.shape or extras[k].dtype!=(xp.float32 if k in R11_EXT_FIELDS[-4:] else xp.int32):
            raise RuntimeError('M470_R11_EXTRA_SCHEMA '+k)
    bad=(x('bad')!=0)|(extras['h4_bad']!=0)|(extras['truncation']!=0)
    for k in ('bad','open','close','touch','transfer','rejected','before_active','after_active'):
        bad=bad|((x(k)!=0)&(x(k)!=1))
    for k in ('native','score','desired','actual'):
        bad=bad|(~xp.isfinite(x(k)))
    opened=x('open')==1; closed=x('close')==1; transfer=x('transfer')==1
    rejected=x('rejected')==1
    was=x('before_active')==1; now=x('after_active')==1
    used=x('before_used'); next_used=x('after_used')
    event=extras['m463_event']>0
    stop=(discount==0)|(extras['truncation']!=0)|(extras['h4_boundary']!=0)
    expected=xp.where(x('desired')>0,x('native')+x('desired'),x('native'))
    bad=bad|(~xp.isfinite(reward))|(reward!=expected)|(x('actual')!=reward-x('native'))
    bad=bad|(x('score')<0)|(x('score')>1)|(x('desired')!=xp.asarray(.04,xp.float32)*x('score'))
    bad=bad|((x('score')>0)&((~transfer)|rejected|stop|event))
    bad=bad|((opened|transfer)&((extras['h4_motion']!=0)|(extras['h4_actor_motion']!=0)|stop))
    bad=bad|(opened&(~event))|(transfer&event)|(rejected&(~transfer))
    bad=bad|(closed&(~was))|(now.astype(xp.int32)!=was.astype(xp.int32)+opened.astype(xp.int32)-closed.astype(xp.int32))
    bad=bad|((x('touch')>0)&((~was)|event|stop|transfer))|(transfer&(~was))
    bad=bad|(used<0)|(used>2)|(next_used<0)|(next_used>2)|(transfer&(used>=2))
    bad=bad|((~was)&(used!=0))|((~now)&(next_used!=0))
    want_used=xp.where(opened,0,xp.where(now,used+transfer.astype(xp.int32),0))
    bad=bad|(next_used!=want_used)
    for k,mask in (('open_side',opened),('side',transfer)):
        bad=bad|xp.where(mask,(x(k)<1)|(x(k)>2),x(k)!=0)
    for k,initial,last in (
        ('active',(before['r11_stage']>0).astype(xp.int32),(after['r11_stage']>0).astype(xp.int32)),
        ('used',before['r11_used'],after['r11_used'])):
        if initial.shape!=(8192,) or last.shape!=(8192,):
            raise RuntimeError('M470_R11_CARRY_SCHEMA')
        expected_pre=xp.concatenate((initial[:,None],x('after_'+k)[:,:-1]),axis=1)
        bad=bad|(x('before_'+k)!=expected_pre)|(x('after_'+k)[:,-1:]!=last[:,None])
    return bad


R11_GUARD_BLOCK = '''    from m463_instrument_brax import r11_batch_contract
    r11_extra=data.extras['state_extras']
    r11_bad=r11_batch_contract(jnp,data.reward,data.discount,r11_extra,r11_before,state.info)
    r11_valid=~jnp.any(r11_bad)
    for r11_leaf in jax.tree_util.tree_leaves((data,training_state,state)):
      r11_valid=r11_valid & jnp.all(jnp.isfinite(r11_leaf))
    r11_valid=jax.lax.pmin(r11_valid.astype(jnp.int32),_PMAP_AXIS_NAME)==1
    def r11_update(_):
      norm=running_statistics.update(training_state.normalizer_params,
          _remove_pixels(data.observation),pmap_axis_name=_PMAP_AXIS_NAME)
      (opt,par,_),met=jax.lax.scan(
          functools.partial(sgd_step,data=data,normalizer_params=norm),
          (training_state.optimizer_state,training_state.params,key_sgd),(),
          length=num_updates_per_batch)
      return opt,par,norm,met
    def r11_reject(_):
      meta=jax.eval_shape(r11_update,None)[3]
      met=jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)
      return training_state.optimizer_state,training_state.params,training_state.normalizer_params,met
    optimizer_state,params,normalizer_params,metrics=jax.lax.cond(r11_valid,r11_update,r11_reject,None)
'''


R11_METRICS_SOURCE = '''    # Reduce only actual collected Transition rows, with committed counts separate.
    r11_x=lambda k:r11_extra['r11_'+k]
    r11_count=lambda mask:jnp.sum(mask.astype(jnp.float32))
    for r11_k in ('open','close','touch','transfer','rejected'):
      coverage['r11_'+r11_k]=r11_count(r11_x(r11_k)>0)
    for r11_s in (1,2):
      coverage['r11_open_'+str(r11_s)]=r11_count(r11_x('open_side')==r11_s)
      coverage['r11_transfer_'+str(r11_s)]=r11_count(r11_x('side')==r11_s)
    coverage['r11_bad_rows']=r11_count(r11_bad)
    coverage['r11_collected']=jnp.asarray(1.,jnp.float32)
    coverage['r11_batch_rejected']=(~r11_valid).astype(jnp.float32)
    coverage['r11_batch_committed']=r11_valid.astype(jnp.float32)
    coverage['r11_positive_desired']=r11_count(r11_x('desired')>0)
    coverage['r11_positive_consumed']=r11_count((r11_x('actual')>0)&r11_valid)
    coverage['r11_native_sum']=jnp.sum(r11_x('native'))
    coverage['r11_native_abs_sum']=jnp.sum(jnp.abs(r11_x('native')))
    coverage['r11_bonus_base_abs_sum']=jnp.sum(jnp.where(r11_x('desired')>0,jnp.abs(r11_x('native')),0.))
    coverage['r11_desired_sum']=jnp.sum(r11_x('desired'))
    coverage['r11_consumed_delta']=jnp.where(r11_valid,jnp.sum(r11_x('actual')),0.)
    coverage['r11_consumed_reward']=jnp.where(r11_valid,jnp.sum(data.reward),0.)
    coverage['r11_consumed_reward_abs_sum']=jnp.where(r11_valid,jnp.sum(jnp.abs(data.reward)),0.)
'''


def make_r11_held_source(raw):
    """Full reward/collection core generation; unconditional execution HOLD."""
    base,original=make_h4m12_integrated_source(raw)
    if sha256(base.encode('utf8'))!='7f9abc070e38bc287ae1948a3f55ee625d457d0abed6fe99bebf5fdf2ed9c37a':
        raise RuntimeError('M470_R11_M12_GENERATOR_PIN')
    fmt=lambda f:"extra_fields=('truncation', "+', '.join(repr(k) for k in f)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS
    anchor='    metrics = {**metrics, **coverage, **m464_tail}\n'
    guard="  from m463_push_ppo_train import h4m12_generated_guard\n  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path)\n"
    hold="  raise RuntimeError('M470_R11_GENERATED_EXECUTION_HOLD')\n"
    chunk=H4M8_CHUNK_HELD.replace('h4m8_','r11_').replace('h8_','r11_')
    host="      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n"
    patches=(
        (guard,hold),
        ('    h4x_audit_fn: Optional[Callable[..., None]] = None,\n','    r11_abort_fn=None,\n    h4x_audit_fn: Optional[Callable[..., None]] = None,\n'),
        (fmt(fields),fmt(fields+R11_EXT_FIELDS)),
        ('    training_state, state, key = carry\n',
         "    training_state, state, key = carry\n    r11_before={k:state.info[k] for k in ('r11_stage','r11_used')}\n"),
        (H4M8_UPDATE_BLOCK.replace('data=learning_data','data=data'),R11_GUARD_BLOCK),
        ('        env_steps=training_state.env_steps + env_step_per_training_step,\n',
         '        env_steps=jax.lax.cond(r11_valid,lambda _:training_state.env_steps+env_step_per_training_step,lambda _:training_state.env_steps,None),\n'),
        (anchor,R11_METRICS_SOURCE+anchor),
        (H4M8_CHUNK_OLD,chunk),
        (host,"      if float(metrics['r11_chunk_failed']) != 0.:\n        if r11_abort_fn is not None:\n          r11_abort_fn(idx+1,carry,metrics)\n        raise RuntimeError('M470_R11_PRE_SGD_OR_FINITE_STOP')\n"+host),
    )
    s=base
    for a,b in patches:
        s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(patches):
        back=h4c_once(back,b,a)
    if back!=base or s.count(hold)!=1:
        raise RuntimeError('M470_R11_GENERATOR_REVERSE_OR_HOLD')
    compile(s,'<R11 held generated>','exec')
    return s,original

def make_r11_integrated_source(raw):
    base,original=make_r11_held_source(raw)
    hold="  raise RuntimeError('M470_R11_GENERATED_EXECUTION_HOLD')\n"
    guard="  from m463_push_ppo_train import h4m12_generated_guard\n  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r11=True)\n  if not callable(r11_abort_fn):\n    raise RuntimeError('M470_R11_ABORT_CALLBACK')\n"
    s=h4c_once(base,hold,guard)
    if h4c_once(s,guard,hold)!=base:
        raise RuntimeError('M470_R11_INTEGRATION_PROJECTION')
    compile(s,'<R11 integrated generated>','exec')
    return s,original

# H4R11_GENERATOR_END

# H4R12_GENERATOR_BEGIN
R12_INTS=('bad','before_active','after_active','before_age','after_age','before_side','after_side',
      'before_kind','after_kind','open','close','close_reason','scored','support_mode',
      'coherent','terminal','timeout','event_side','joint_excess','ctrl_excess','force_excess','foot_foot')
R12_FLOATS=('native','cost','desired','delivered','delta')
R12_FIELDS=tuple('r12_'+k for k in R12_INTS+R12_FLOATS)
R12_CARRY=('active','age','side','kind')
R12_SOURCE_FLAGS=('m463_event','m463_repeat','m463_no_push','h4_boundary','h4_class','h4_motion',
              'h4_actor_motion','m463_direction','h4_refresh','h4_changed','h4_bad','h4_source_terminal','truncation')


def r12_batch_contract(xp,reward,discount,extras,before,after):
    """Actual Transition.reward (unscaled); return invalid row mask before SGD.
    Exact expected state, reward and conservation; no tolerance on row reward.
    The 0/1 source truncation rule follows M12's <640 cap.
    """
    shape=(8192,32); f=xp.float32; i=xp.int32
    if reward.shape!=shape or reward.dtype!=f or discount.shape!=shape or discount.dtype!=f:
        raise RuntimeError('R12_BATCH_SCHEMA')
    for k in R12_INTS+R12_FLOATS:
        a=extras['r12_'+k]
        if a.shape!=shape or a.dtype!=(i if k in R12_INTS else f):raise RuntimeError('R12_FIELD_SCHEMA '+k)
    for k in R12_SOURCE_FLAGS:
        a=extras[k]
        if a.shape!=shape:raise RuntimeError('R12_SOURCE_SCHEMA '+k)
    x=lambda k:extras['r12_'+k]; z=lambda k:extras[k]
    bad=(x('bad')!=0)|(z('h4_bad')!=0)|(z('truncation')!=0)|(~xp.isfinite(reward))
    binaries=('bad','before_active','after_active','open','close','scored','coherent','terminal','timeout','joint_excess','ctrl_excess','force_excess','foot_foot')
    for k in binaries:bad=bad|((x(k)!=0)&(x(k)!=1))
    for k in ('m463_event','m463_repeat','m463_no_push','h4_boundary','h4_refresh','h4_changed','h4_source_terminal'):
        bad=bad|((z(k)!=0)&(z(k)!=1))
    bad=bad|((discount!=0)&(discount!=1))|((z('h4_class')!=0)&(z('h4_class')!=1))
    for k in R12_FLOATS:bad=bad|(~xp.isfinite(x(k)))
    was=x('before_active')==1; now=x('after_active')==1; age=x('before_age')+1
    event=z('m463_event')==1; repeat=z('m463_repeat')==1; boundary=z('h4_boundary')==1
    terminal=x('terminal')==1; timeout=x('timeout')==1; coherent=x('coherent')==1
    nominal=(z('m463_no_push')==1)|(z('h4_class')==0)
    moving=(z('h4_motion')!=0)|(z('h4_actor_motion')!=0)
    bad=bad|((z('m463_no_push')==1)!=(z('h4_class')==0))|(repeat&(~event))|(event&nominal)
    bad=bad|(terminal!=(discount==0))|((z('h4_source_terminal')==1)&(~terminal))
    bad=bad|(coherent&(moving|nominal|(z('h4_refresh')==1)|(z('h4_changed')==1)))
    allow=coherent&(~boundary)&(~terminal)&(~timeout)&(~nominal)&(~moving)
    opened=event&allow; scored=was&(~event)&allow&(age<=100); keep=scored&(age<100); closed=was&(~keep)
    want_now=opened|keep
    want_age=xp.where(keep,age,0)
    want_reason=xp.where(closed,xp.where(boundary,2,xp.where(terminal,3,xp.where(timeout,4,xp.where(event,1,xp.where(~allow,5,7))))),0)
    # Event side is native push direction: 1..6, with zero meaning no event.
    bad=bad|xp.where(event,(x('event_side')<1)|(x('event_side')>6)|(x('event_side')!=z('m463_direction')+1),x('event_side')!=0)
    want_side=xp.where(opened,x('event_side'),xp.where(keep,x('before_side'),0))
    want_kind=xp.where(opened,xp.where(repeat,2,1),xp.where(keep,x('before_kind'),0))
    for k,want in (('open',opened),('scored',scored),('close',closed),('after_active',want_now),('after_age',want_age),('close_reason',want_reason),('after_side',want_side),('after_kind',want_kind)):
        bad=bad|(x(k)!=want)
    bad=bad|xp.where(was,(x('before_age')<0)|(x('before_age')>=100)|(x('before_side')<1)|(x('before_side')>6)|(x('before_kind')<1)|(x('before_kind')>2),(x('before_age')!=0)|(x('before_side')!=0)|(x('before_kind')!=0))
    bad=bad|((x('support_mode')<0)|(x('support_mode')>3))|(x('cost')<0)|(x('cost')>1)|((x('support_mode')==0)&(x('cost')!=1))
    desired=xp.where(scored,-xp.asarray(.04,f)*xp.asarray(.02,f)*x('cost'),xp.asarray(0.,f))
    expected=xp.where(desired<0,x('native')+desired,x('native'))
    def exact(a,b):return (a==b)&(xp.signbit(a)==xp.signbit(b))
    bad=bad|(~exact(x('desired'),desired))|(~exact(x('delivered'),expected))|(~exact(reward,expected))|(x('delta')!=reward-x('native'))|(x('delta')>0)
    for k in R12_CARRY:
        initial=before['r12_'+k]; last=after['r12_'+k]
        if initial.shape!=(8192,) or last.shape!=(8192,) or initial.dtype!=i or last.dtype!=i:raise RuntimeError('R12_CARRY_SCHEMA '+k)
        pre=xp.concatenate((initial[:,None],x('after_'+k)[:,:-1]),axis=1)
        bad=bad|(x('before_'+k)!=pre)|(x('after_'+k)[:,-1:]!=last[:,None])
    return bad


def r12_reduce(xp,reward,extras,bad,valid):
    """Scalar per-rollout metrics; consumed only if globally accepted pre-SGD."""
    x=lambda k:extras['r12_'+k]; count=lambda a:xp.sum(a.astype(xp.float32)); out={}
    scored=x('scored')==1; desired=x('desired')<0; consumed=(x('delta')<0)&valid
    op=x('open')==1; cl=x('close')==1; z=lambda k:extras[k]
    for k in ('open','close','scored'):out[k]=count(x(k)==1)
    out.update(bad_rows=count(bad),collected=xp.asarray(1.,xp.float32),batch_rejected=(~valid).astype(xp.float32),batch_committed=valid.astype(xp.float32),nonzero_desired=count(desired),nonzero_consumed=count(consumed))
    for mode in range(4):
        m=x('support_mode')==mode
        out['scored_mode_'+str(mode)]=count(scored&m);out['consumed_mode_'+str(mode)]=count(consumed&m)
    for side in range(1,7):
        out['open_side_'+str(side)]=count(op&(x('event_side')==side))
        out['scored_side_'+str(side)]=count(scored&(x('before_side')==side))
    for kind in (1,2):
        out['open_kind_'+str(kind)]=count(op&(x('after_kind')==kind))
        out['scored_kind_'+str(kind)]=count(scored&(x('before_kind')==kind))
        for age in (1,10,25,50,100):out[f'tail_{kind}_{age}']=count(scored&(x('before_kind')==kind)&(x('before_age')+1==age))
    for reason in range(1,8):out['close_reason_'+str(reason)]=count(cl&(x('close_reason')==reason))
    nominal=z('h4_class')==0;moving=(z('h4_motion')!=0)|(z('h4_actor_motion')!=0)
    out['nominal_nonzero']=count(consumed&nominal);out['moving_nonzero']=count(consumed&moving)
    prior=x('before_active')==1
    for k in ('joint_excess','ctrl_excess','force_excess','foot_foot'):
        out['recovery_'+k]=count(prior&(x(k)==1));out['nominal_'+k]=count(nominal&(x(k)==1))
    out['recovery_foot_foot_terminal']=count(prior&(x('foot_foot')==1)&(x('terminal')==1))
    out['native_sum']=xp.sum(x('native'));out['native_abs_sum']=xp.sum(xp.abs(x('native')))
    out['desired_base_abs_sum']=xp.sum(xp.where(desired,xp.abs(x('native')),0.))
    out['desired_sum']=xp.sum(x('desired'));out['delivered_delta']=xp.sum(x('delta'))
    out['consumed_delta']=xp.where(valid,xp.sum(reward-x('native')),0.)
    out['consumed_reward']=xp.where(valid,xp.sum(reward),0.)
    out['consumed_reward_abs_sum']=xp.where(valid,xp.sum(xp.abs(reward)),0.)
    return {'r12_'+k:v for k,v in out.items()}


# Host-side checker: no native imports, no optimizer. All sums are unscaled.
R12_SUMS=('native_sum','native_abs_sum','desired_base_abs_sum','desired_sum','delivered_delta','consumed_delta','consumed_reward','consumed_reward_abs_sum')

def r12_check_chunk(c,before,after):
    import math
    def req(ok,msg):
        if not ok:raise RuntimeError('R12_CHUNK_'+msg)
    expected=set(R12_SUMS)|{'open','close','scored','bad_rows','collected','batch_rejected','batch_committed','nonzero_desired','nonzero_consumed','nominal_nonzero','moving_nonzero','recovery_foot_foot_terminal'}
    for prefix,ids in (('scored_mode_',range(4)),('consumed_mode_',range(4)),('open_side_',range(1,7)),('scored_side_',range(1,7)),('open_kind_',range(1,3)),('scored_kind_',range(1,3)),('close_reason_',range(1,8))):
        expected.update(prefix+str(i) for i in ids)
    expected.update(f'tail_{k}_{a}' for k in (1,2) for a in (1,10,25,50,100))
    expected.update(p+k for p in ('recovery_','nominal_') for k in ('joint_excess','ctrl_excess','force_excess','foot_foot'))
    req(set(c)==expected,'KEYS')
    for k,v in c.items():
        req(type(v) in (int,float) and math.isfinite(v),'FINITE '+k)
        if k not in R12_SUMS:req(v>=0 and v==int(v) and v<=1310720,'COUNT '+k)
    req(c['collected']==c['batch_committed']==5 and c['batch_rejected']==c['bad_rows']==0,'BATCH')
    req(type(before) is int and type(after) is int and 0<=before<=8192 and 0<=after<=8192 and before+c['open']-c['close']==after,'WINDOW')
    for key,groups in [('open',('open_side_',range(1,7))),('open',('open_kind_',range(1,3))),('scored',('scored_mode_',range(4))),('scored',('scored_side_',range(1,7))),('scored',('scored_kind_',range(1,3))),('close',('close_reason_',range(1,8))),('nonzero_consumed',('consumed_mode_',range(4)))]:
        prefix,ids=groups;req(c[key]==sum(c[prefix+str(i)] for i in ids),'PARTITION '+prefix)
    req(c['nonzero_consumed']<=c['nonzero_desired']<=c['scored']<=100*(before+c['open']),'DOSE')
    req(c['nominal_nonzero']==c['moving_nonzero']==c['close_reason_6']==c['close_reason_4']==0,'FORBIDDEN')
    for m in range(4):req(c['consumed_mode_'+str(m)]<=c['scored_mode_'+str(m)],'MODE')
    n=c['native_sum'];na=c['native_abs_sum'];ba=c['desired_base_abs_sum'];d=c['desired_sum'];a=c['consumed_delta'];t=c['consumed_reward'];ta=c['consumed_reward_abs_sum']
    req(min(na,ba,ta)>=0 and max(d,a,c['delivered_delta'])<=0,'SIGN')
    req(abs(n)<=na+1e-5*max(1.,na) and abs(t)<=ta+1e-5*max(1.,ta) and ba<=na+1e-5*max(1.,na),'ABS')
    req(-d<=.0008*c['nonzero_desired']*(1+1e-6),'DESIRED_BOUND')
    req(abs(a-d)<=2e-6*(ba+abs(d)+1) and abs(a-c['delivered_delta'])<=1e-6*(abs(a)+1) and abs(t-n-a)<=5e-6*(na+ta+abs(a)+1),'CONSERVATION')
    req(c['nonzero_desired']!=0 or d==a==0,'ZERO_DESIRED')
    req((c['nonzero_consumed']==0)==(a==0),'ZERO_CONSUMED')
    return True


def r12_exposure_replay(rows,nominal):
    if len(rows)!=4 or type(nominal) is not int or not 0<=nominal<=5242880:raise RuntimeError('R12_REPLAY_SCHEMA')
    pending=0
    for i,row in enumerate(rows,1):
        if row['index']!=i or row['before']!=pending or row['passed'] is not True:raise RuntimeError('R12_REPLAY_ORDER')
        r12_check_chunk(row['metrics'],pending,row['after']);pending=row['after']
    t={k:sum(row['metrics'][k] for row in rows) for k in rows[0]['metrics']}
    if t['open']-t['close']!=pending or t['collected']!=20:raise RuntimeError('R12_REPLAY_CONSERVATION')
    half=[sum(row['metrics']['nonzero_consumed'] for row in rows[i:i+2]) for i in (0,2)]
    checks=dict(total=t['nonzero_consumed']>=10000,first_half=half[0]>=1000,second_half=half[1]>=1000,
                left=t['consumed_mode_1']>0,right=t['consumed_mode_2']>0,both=t['consumed_mode_3']>0,
                nominal=5*nominal>=4*1145928)
    return dict(decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE',checks=checks,totals=t,halves=half,pending_at_host_reset=pending,nominal=nominal)

R12_GUARD='''    from m463_instrument_brax import r12_batch_contract,r12_reduce
    r12_extra=data.extras['state_extras']
    r12_bad=r12_batch_contract(jnp,data.reward,data.discount,r12_extra,r12_before,state.info)
    r12_valid=~jnp.any(r12_bad)
    for r12_leaf in jax.tree_util.tree_leaves((data,training_state,state)):
      r12_valid=r12_valid & jnp.all(jnp.isfinite(r12_leaf))
    r12_valid=jax.lax.pmin(r12_valid.astype(jnp.int32),_PMAP_AXIS_NAME)==1
    def r12_update(_):
      norm=running_statistics.update(training_state.normalizer_params,
          _remove_pixels(data.observation),pmap_axis_name=_PMAP_AXIS_NAME)
      (opt,par,_),met=jax.lax.scan(
          functools.partial(sgd_step,data=data,normalizer_params=norm),
          (training_state.optimizer_state,training_state.params,key_sgd),(),
          length=num_updates_per_batch)
      return opt,par,norm,met
    def r12_reject(_):
      meta=jax.eval_shape(r12_update,None)[3]
      met=jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)
      return training_state.optimizer_state,training_state.params,training_state.normalizer_params,met
    optimizer_state,params,normalizer_params,metrics=jax.lax.cond(r12_valid,r12_update,r12_reject,None)
'''

def make_r12_held_source(raw):
    """EDIT-FIRST held generator. Requires existing pinned M12 generator.
    Generated train unconditionally raises HOLD.
    """
    base,original=make_h4m12_integrated_source(raw)
    if sha256(base.encode('utf8'))!='7f9abc070e38bc287ae1948a3f55ee625d457d0abed6fe99bebf5fdf2ed9c37a':
        raise RuntimeError('R12_M12_GENERATOR_PIN')
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS
    anchor='    metrics = {**metrics, **coverage, **m464_tail}\n'
    guard="  from m463_push_ppo_train import h4m12_generated_guard\n  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path)\n"
    hold="  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n"
    chunk=H4M8_CHUNK_HELD.replace('h4m8_','r12_').replace('h8_','r12_')
    host="      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n"
    patches=((guard,hold),
        ('    h4x_audit_fn: Optional[Callable[..., None]] = None,\n','    r12_abort_fn=None,\n    h4x_audit_fn: Optional[Callable[..., None]] = None,\n'),
        (fmt(fields),fmt(fields+R12_FIELDS)),
        ('    training_state, state, key = carry\n',"    training_state, state, key = carry\n    r12_before={k:state.info[k] for k in ('r12_active','r12_age','r12_side','r12_kind')}\n"),
        (H4M8_UPDATE_BLOCK.replace('data=learning_data','data=data'),R12_GUARD),
        ('        env_steps=training_state.env_steps + env_step_per_training_step,\n','        env_steps=jax.lax.cond(r12_valid,lambda _:training_state.env_steps+env_step_per_training_step,lambda _:training_state.env_steps,None),\n'),
        (anchor,"    coverage.update(r12_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))\n"+anchor),
        (H4M8_CHUNK_OLD,chunk),
        (host,"      if float(metrics['r12_chunk_failed']) != 0.:\n        if r12_abort_fn is not None:\n          r12_abort_fn(idx+1,carry,metrics)\n        raise RuntimeError('R12_PRE_SGD_OR_FINITE_STOP')\n"+host))
    s=base
    for a,b in patches:s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(patches):back=h4c_once(back,b,a)
    if back!=base or s.count(hold)!=1:raise RuntimeError('R12_GENERATOR_REVERSE_OR_HOLD')
    compile(s,'<R12 held generated>','exec')
    return s,original

def make_r12_integrated_source(raw):
    base,original=make_r12_held_source(raw)
    hold="  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n"
    guard="  from m463_push_ppo_train import h4m12_generated_guard\n  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12=True)\n  if not callable(r12_abort_fn):\n    raise RuntimeError('M470_R12_ABORT_CALLBACK')\n"
    s=h4c_once(base,hold,guard)
    if h4c_once(s,guard,hold)!=base:raise RuntimeError('R12_GENERATOR_INTEGRATION_PROJECTION')
    compile(s,'<R12 integrated generated>','exec')
    return s,original

# H4R12_GENERATOR_END

# H4FFE_GENERATOR_BEGIN
# Kept separate from legacy generator paths. The FFE generated entry point
# remains unconditionally HELD until the full supervisor/reader is wired.
FFE_STATE=('k','hard','band','cell','due','phase','repeat_due','block')
FFE_INTS=('hard_draw','band_draw','cell_draw','due_draw','count','after_count',
    'source_step','after_source_step','pre_coherent','post_coherent','geometry_valid',
    'mode','gap','refresh','terminal','first','repeat','block','reason','bad',
    'stratum','ordinary_event','tail_stratum','tick_stratum','tail_same','tick_same',
    'joint_excess','ctrl_excess','force_excess','foot_foot')
FFE_FLOATS=('cost','native')
FFE_FIELDS=tuple('ffe_'+k for k in tuple('before_'+k for k in FFE_STATE)+
                 tuple('after_'+k for k in FFE_STATE)+FFE_INTS+FFE_FLOATS)
FFE_CARRY=tuple('ffe_'+k for k in FFE_STATE)+('ffe_tail_stratum','ffe_tail_same',
    'm463_push_count','step','h4_first_pending','h4_repeat_pending','h4_tail_kind')

def ffe_batch_contract(xp,data,before,after,before_done,after_done,pre_fn,post_fn):
    """Actual unscaled Transition replay, before normalizer/optimizer.
    The exact fixed production shape is intentional; no silent broadcasting.
    """
    reward=data.reward;discount=data.discount;extras=data.extras['state_extras']
    shape=(8192,32);i=xp.int32;f=xp.float32
    if reward.shape!=shape or reward.dtype!=f or discount.shape!=shape or discount.dtype!=f:
        raise RuntimeError('M470_FFE_BATCH_SCHEMA')
    x=lambda k:extras['ffe_'+k]
    z=lambda k:extras[k]
    for k in FFE_FIELDS:
        a=extras[k]
        if a.shape!=shape or a.dtype!=(f if k in ('ffe_cost','ffe_native') else i):
            raise RuntimeError('M470_FFE_ROW_SCHEMA '+k)
    for k in FFE_CARRY:
        for q in (before,after):
            if q[k].shape!=(8192,) or q[k].dtype!=i:
                raise RuntimeError('M470_FFE_CARRY_SCHEMA '+k)
    for d in (before_done,after_done):
        if d.shape!=(8192,) or d.dtype!=f:raise RuntimeError('M470_FFE_DONE_SCHEMA')
    def prev(a,key):
        return xp.concatenate((before[key][:,None],a[:,:-1]),axis=1)
    bad=(x('bad')!=0)|(z('h4_bad')!=0)|(z('truncation')!=0)|(~xp.isfinite(reward))
    binary=('hard_draw','pre_coherent','post_coherent','geometry_valid','refresh',
        'terminal','first','repeat','block','bad','ordinary_event','tail_same',
        'tick_same','joint_excess','ctrl_excess','force_excess','foot_foot')
    for k in binary:bad=bad|((x(k)!=0)&(x(k)!=1))
    for k in ('m463_event','m463_repeat','m463_no_push','h4_boundary','h4_refresh',
        'h4_changed','h4_source_terminal','h4_assigned','h4_repeat_assigned',
        'h4_first_pending','h4_repeat_pending','h4_first_due','h4_repeat_due',
        'h4_first_closed','h4_repeat_closed','h4_event_terminal','h4_close_boundary'):
        a=z(k)
        if a.shape!=shape:raise RuntimeError('M470_FFE_LEGACY_SCHEMA '+k)
        bad=bad|((a!=0)&(a!=1))
    boundary=z('h4_boundary')==1;nominal=z('m463_no_push')==1
    event=z('m463_event')==1;repeat=z('m463_repeat')==1;first=event&(~repeat)
    terminal=x('terminal')==1
    bad=bad|((discount!=0)&(discount!=1))|(terminal!=(discount==0))|(
        terminal!=(z('h4_source_terminal')==1))|(repeat&(~event))|(event&nominal)
    bad=bad|((z('h4_class')!=0)&(z('h4_class')!=1))|(nominal!=(z('h4_class')==0))
    old={k:x('before_'+k) for k in FFE_STATE}
    for k in FFE_STATE:
        a=x('after_'+k)
        bad=bad|(old[k]!=prev(a,'ffe_'+k))|(a[:,-1:]!=after['ffe_'+k][:,None])
    bad=bad|(x('after_k')!=old['k']+1)|(old['k']<0)|(old['k']>=640)
    # Every lane in the synchronized continuation has exactly the same
    # absolute action index, including native terminal/reset boundaries.
    bad=bad|(old['k']!=before['ffe_k'][0]+xp.arange(32,dtype=i)[None,:])
    bad=bad|((before['ffe_k'][0]%32)!=0)
    prior_done=xp.concatenate((before_done[:,None],terminal[:,:-1]),axis=1)
    bad=bad|((prior_done!=0)&(prior_done!=1))|(boundary!=((old['k']==0)|(prior_done==1)))
    bad=bad|(after_done[:,None]!=terminal[:,-1:])
    count=x('count')
    bad=bad|(count!=xp.where(boundary,0,prev(x('after_count'),'m463_push_count')))
    bad=bad|(count<0)|(count>2)|(event&(count>=2))|(repeat&(count!=1))
    expected_count=xp.where(event,xp.where(first&(z('h4_repeat_assigned')==1),1,2),count)
    bad=bad|(x('after_count')!=expected_count)|(x('after_count')[:,-1:]!=after['m463_push_count'][:,None])
    clock=x('source_step');refresh=clock>=500
    bad=bad|(clock<0)|(clock>500)|(clock!=prev(x('after_source_step'),'step'))
    bad=bad|(x('after_source_step')!=xp.where(terminal|refresh,0,clock+1))
    bad=bad|(x('after_source_step')[:,-1:]!=after['step'][:,None])
    bad=bad|(refresh!=(x('refresh')==1))|(refresh!=(z('h4_refresh')==1))
    # Source obs is generated before the source command-refresh assignment.
    # Only compare post coherence to next_observation on nonterminal rows;
    # native AutoReset replaces terminal data/obs.
    ao=data.observation['state'];co=data.observation['privileged_state']
    na=data.next_observation['state'];nc=data.next_observation['privileged_state']
    for a in (ao,co,na,nc):
        if a.ndim!=3 or a.shape[:2]!=shape or a.shape[2]<12:
            raise RuntimeError('M470_FFE_OBS_SCHEMA')
    zero=xp.all(ao[:,:,9:12]==0,axis=-1)&xp.all(co[:,:,9:12]==0,axis=-1)
    coherent=(z('h4_motion')==0)&zero
    bad=bad|(coherent!=(x('pre_coherent')==1))
    next_zero=xp.all(na[:,:,9:12]==0,axis=-1)&xp.all(nc[:,:,9:12]==0,axis=-1)
    bad=bad|((~terminal)&(~refresh)&(((z('h4_motion')==0)&next_zero)!=(x('post_coherent')==1)))
    pre,pick=pre_fn(xp,old,hard_draw=x('hard_draw'),band_draw=x('band_draw'),
        cell_draw=x('cell_draw'),due_draw=x('due_draw'),boundary=boundary,
        nominal=nominal,count=count,coherent=coherent,source_step=clock,
        mode=x('mode'),cost=x('cost'),geometry_valid=x('geometry_valid')==1)
    nxt,res=post_fn(xp,pre,pick,gap=x('gap'),post_coherent=x('post_coherent')==1,
        terminal=terminal,refresh=refresh)
    for k in FFE_STATE:bad=bad|(nxt[k]!=x('after_'+k))
    for k in ('first','repeat','block'):bad=bad|(pick[k]!=(x(k)==1))
    bad=bad|res['bad']|(res['reason']!=x('reason'))
    block=pick['block'];hard_event=pick['first']|pick['repeat']
    bad=bad|(block&(event!=hard_event))|(block&(repeat!=pick['repeat']))
    bad=bad|(hard_event&(z('m463_direction')!=pick['direction']))
    mag=z('m463_magnitude')
    measured=xp.sqrt(z('h4_actual_dx')**2+z('h4_actual_dy')**2)
    bad=bad|(~xp.isfinite(mag))|(~xp.isfinite(measured))|(xp.abs(measured-mag)>3e-6)
    bad=bad|xp.where(event,(mag<.2)|(mag>.6),mag!=0)
    bad=bad|(~xp.isfinite(x('cost')))|(x('cost')<0)|(x('cost')>1)|(x('mode')<0)|(x('mode')>3)
    bad=bad|(x('gap')<30)|(x('gap')>32)|(x('band_draw')<0)|(x('band_draw')>3)|(x('cell_draw')<0)|(x('cell_draw')>3)
    bad=bad|(x('due_draw')<40+160*x('band_draw'))|(x('due_draw')>80+160*x('band_draw'))
    stratum=xp.where(nominal,0,xp.where(block,2,1))
    bad=bad|(x('stratum')!=stratum)|(x('ordinary_event')!=(event&(stratum==1)))
    # Legacy event and pending conservation, without claiming hard events
    # are untouched ordinary broad. Preserve original class-1 counters.
    fp=xp.where(boundary,~nominal,prev(z('h4_first_pending'),'h4_first_pending')>0)
    rp=(~boundary)&(prev(z('h4_repeat_pending'),'h4_repeat_pending')>0)
    ra=z('h4_repeat_assigned')==1
    bad=bad|(first&(~fp))|(repeat&(~rp))|(ra&(~first))|(
        block&(ra!=(pick['first']&(nxt['phase']==2))))
    for k,v in (
        ('h4_assigned',boundary&(~nominal)),('h4_first_due',fp&(z('h4_age')==z('h4_target'))),
        ('h4_repeat_due',rp&(z('h4_age')==z('h4_target'))),
        ('h4_first_pending',fp&(~first)&(~terminal)),
        ('h4_repeat_pending',((rp&(~repeat))|ra)&(~terminal)),
        ('h4_first_closed',fp&terminal&(~first)),
        ('h4_repeat_closed',terminal&((rp&(~repeat))|ra)),
        ('h4_event_terminal',event&terminal),('h4_close_boundary',xp.zeros(shape,dtype=i))):
        bad=bad|(z(k)!=v)
    for k in ('h4_first_pending','h4_repeat_pending','h4_tail_kind'):
        bad=bad|(z(k)[:,-1:]!=after[k][:,None])
    prior_tail=prev(x('tail_stratum'),'ffe_tail_stratum')
    prior_same=prev(x('tail_same'),'ffe_tail_same')>0
    tick=xp.where(z('h4_tick_kind')>0,prior_tail,0)
    tick_same=(z('h4_tick_same')>0)&prior_same&((tick!=2)|coherent)
    tail=xp.where(event&(~terminal),stratum,xp.where(z('h4_tail_kind')>0,prior_tail,0))
    tail_same=xp.where(event&(~terminal),(z('h4_actor_motion')==z('h4_motion'))&(
        (stratum!=2)|(x('post_coherent')==1)),(z('h4_tail_kind')>0)&tick_same)
    bad=bad|(x('tick_stratum')!=tick)|(x('tick_same')!=tick_same)|(x('tail_stratum')!=tail)|(x('tail_same')!=tail_same)
    for k in ('tail_stratum','tail_same'):bad=bad|(x(k)[:,-1:]!=after['ffe_'+k][:,None])
    bad=bad|(~xp.isfinite(x('native')))|(reward!=x('native'))|(xp.signbit(reward)!=xp.signbit(x('native')))
    return bad

def ffe_reduce(xp,extras,bad,valid):
    x=lambda k:extras['ffe_'+k];z=lambda k:extras[k]
    count=lambda a:xp.sum(a.astype(xp.float32))
    out=dict(bad_rows=count(bad),collected=xp.asarray(1.,xp.float32),
        batch_rejected=(~valid).astype(xp.float32),batch_committed=valid.astype(xp.float32))
    hard=x('after_hard')==1;initial=x('before_k')==0
    old_first=(x('before_phase')==1)|initial
    old_repeat=x('before_phase')==2
    first=x('first')==1;repeat=x('repeat')==1
    closed=x('after_phase')==3
    assigned=hard&initial
    first_due=hard&old_first&(x('before_k')==x('after_due'))
    first_miss=hard&old_first&closed&(~first)
    repeat_assigned=first&(x('after_phase')==2)
    repeat_due=hard&old_repeat&(x('before_k')==x('before_repeat_due'))
    repeat_miss=hard&old_repeat&closed&(~repeat)
    for cell in range(4):
        c=hard&(x('after_cell')==cell)
        for k,m in (('assigned',assigned),('first_due',first_due),('first',first),
                ('first_miss',first_miss),('repeat_assigned',repeat_assigned),
                ('repeat_due',repeat_due),('repeat',repeat),('repeat_miss',repeat_miss),
                ('first_terminal',first&(x('terminal')==1)),
                ('repeat_terminal',repeat&(x('terminal')==1))):
            out[f'cell_{cell}_{k}']=count(c&m)
        for reason in range(1,7):
            out[f'cell_{cell}_reason_{reason}']=count(c&(x('reason')==reason))
        for band in range(4):
            out[f'cell_{cell}_band_{band}_assigned']=count(c&assigned&(x('after_band')==band))
    for motion in range(6):
        out[f'ordinary_motion_{motion}']=count((x('ordinary_event')==1)&(z('h4_motion')==motion))
    for n in range(3):
        m=x('stratum')==n;t=x('tick_stratum')==n
        out[f'stratum_{n}_steps']=count(m)
        out[f'stratum_{n}_events']=count(m&(z('m463_event')==1))
        out[f'stratum_{n}_first']=count(m&(z('m463_event')==1)&(z('m463_repeat')==0))
        out[f'stratum_{n}_repeat']=count(m&(z('m463_repeat')==1))
        out[f'stratum_{n}_terminal']=count(m&(x('terminal')==1))
        for k in ('joint_excess','ctrl_excess','force_excess','foot_foot'):
            out[f'stratum_{n}_{k}']=count(m&(x(k)==1))
            out[f'tail_{n}_{k}']=count(t&(z('h4_tick_kind')>0)&(x(k)==1))
        for kind in (1,2):
            for age in (1,10,25,50,100,250):
                w=t&(z('h4_tick_kind')==kind)&(z('h4_tick_age')==age)
                out[f'tail_{n}_{kind}_{age}_executed']=count(w)
                out[f'tail_{n}_{kind}_{age}_survived']=count(w&(z('h4_tick_survived')==1))
                out[f'tail_{n}_{kind}_{age}_same']=count(w&(x('tick_same')==1))
    return {'ffe_'+k:v for k,v in out.items()}

FFE_GUARD="""    from m463_coverage_env import ffe_pre,ffe_post
    from m463_instrument_brax import ffe_batch_contract,ffe_reduce
    ffe_extra=data.extras['state_extras']
    ffe_bad=ffe_batch_contract(jnp,data,ffe_before,state.info,ffe_before_done,state.done,ffe_pre,ffe_post)
    ffe_valid=~jnp.any(ffe_bad)
    for ffe_leaf in jax.tree_util.tree_leaves((data,training_state,state)):
      ffe_valid=ffe_valid & jnp.all(jnp.isfinite(ffe_leaf))
    ffe_valid=jax.lax.pmin(ffe_valid.astype(jnp.int32),_PMAP_AXIS_NAME)==1
    def ffe_update(_):
      norm=running_statistics.update(training_state.normalizer_params,
          _remove_pixels(data.observation),pmap_axis_name=_PMAP_AXIS_NAME)
      (opt,par,_),met=jax.lax.scan(
          functools.partial(sgd_step,data=data,normalizer_params=norm),
          (training_state.optimizer_state,training_state.params,key_sgd),(),
          length=num_updates_per_batch)
      return opt,par,norm,met
    def ffe_reject(_):
      meta=jax.eval_shape(ffe_update,None)[3]
      met=jax.tree_util.tree_map(lambda x:jnp.zeros(x.shape,x.dtype),meta)
      return training_state.optimizer_state,training_state.params,training_state.normalizer_params,met
    optimizer_state,params,normalizer_params,metrics=jax.lax.cond(ffe_valid,ffe_update,ffe_reject,None)
"""

def make_ffe_held_source(raw):
    base,original=make_h4m12_integrated_source(raw)
    if sha256(base.encode('utf8'))!='7f9abc070e38bc287ae1948a3f55ee625d457d0abed6fe99bebf5fdf2ed9c37a':
        raise RuntimeError('M470_FFE_M12_GENERATOR_PIN')
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS
    guard="  from m463_push_ppo_train import h4m12_generated_guard\n  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path)\n"
    hold="  raise RuntimeError('M470_FFE_GENERATED_EXECUTION_HOLD')\n"
    chunk=H4M8_CHUNK_HELD.replace('h4m8_','ffe_').replace('h8_','ffe_')
    host="      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n"
    anchor='    metrics = {**metrics, **coverage, **m464_tail}\n'
    patches=((guard,hold),
        ('    h4x_audit_fn: Optional[Callable[..., None]] = None,\n','    ffe_abort_fn=None,\n    h4x_audit_fn: Optional[Callable[..., None]] = None,\n'),
        (fmt(fields),fmt(fields+FFE_FIELDS)),
        ('    training_state, state, key = carry\n',"    training_state, state, key = carry\n    from m463_instrument_brax import FFE_CARRY\n    ffe_before={k:state.info[k] for k in FFE_CARRY}\n    ffe_before_done=state.done\n"),
        (H4M8_UPDATE_BLOCK.replace('data=learning_data','data=data'),FFE_GUARD),
        ('        env_steps=training_state.env_steps + env_step_per_training_step,\n','        env_steps=jax.lax.cond(ffe_valid,lambda _:training_state.env_steps+env_step_per_training_step,lambda _:training_state.env_steps,None),\n'),
        (anchor,"    coverage.update(ffe_reduce(jnp,ffe_extra,ffe_bad,ffe_valid))\n"+anchor),
        (H4M8_CHUNK_OLD,chunk),
        (host,"      if float(metrics['ffe_chunk_failed']) != 0.:\n        if ffe_abort_fn is not None:\n          ffe_abort_fn(idx+1,carry,metrics)\n        raise RuntimeError('M470_FFE_PRE_SGD_OR_FINITE_STOP')\n"+host))
    s=base
    for a,b in patches:s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(patches):back=h4c_once(back,b,a)
    if back!=base or s.count(hold)!=1:raise RuntimeError('M470_FFE_GENERATOR_REVERSE')
    compile(s,'<FFE held generated>','exec')
    return s,original


def make_ffe_integrated_source(raw):
    base,original=make_ffe_held_source(raw)
    hold="  raise RuntimeError('M470_FFE_GENERATED_EXECUTION_HOLD')\n"
    guard="  from m463_push_ppo_train import h4m12_generated_guard\n  h4m12_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, ffe=True)\n  if not callable(ffe_abort_fn):\n    raise RuntimeError('M470_FFE_ABORT_CALLBACK')\n"
    s=h4c_once(base,hold,guard)
    if h4c_once(s,guard,hold)!=base:
        raise RuntimeError('M470_FFE_GENERATOR_INTEGRATION_PROJECTION')
    compile(s,'<FFE integrated generated>','exec')
    return s,original

# H4FFE_GENERATOR_END

# H4FFE2_HELD_LEDGER_BEGIN
# Host-side reference only; not wired to generated PPO or device collection.
FFE2_RISK_FLAGS=('assigned','first_due','first_risk','first_eligible',
    'first_event','first_terminal','first_miss','repeat_opened','repeat_wait',
    'repeat_risk','repeat_eligible','repeat_event','repeat_miss','repeat_terminal',
    'first_shadow','first_extended','repeat_shadow','repeat_extended')
FFE2_LANES=8192
FFE2_TICKS=32
# Fixed upper bounds for reference aggregation; full production resource
# admission must include generated/device buffers and watchdog measurement.
FFE2_LANE_BYTES=FFE2_LANES//8

def ffe2_reference_batch(xp,data,before,after,before_done,after_done,pre_fn,post_fn):
    """Reuse unchanged V1 row/legacy/observation/reward identity checks with
    V2 pure decision functions. Additional V2 shadow/carry validation is
    required before this can become the complete pre-SGD guard.
    """
    return ffe_batch_contract(xp,data,before,after,before_done,after_done,pre_fn,post_fn)

def ffe2_reference_reduce(np,labels,band,cell,*,committed):
    """One validated rollout reference reducer. No unique-count addition:
    return packed lane membership so caller can OR across rollouts. This
    helper is deliberately host-only and not an authorized PPO data path.
    """
    if committed is not True:
        raise RuntimeError('FFE2_UNCOMMITTED_REFERENCE')
    shape=(FFE2_LANES,FFE2_TICKS)
    def arr(a):
        a=np.asarray(a)
        if a.shape!=shape or a.dtype.kind not in 'biu':
            raise RuntimeError('FFE2_REFERENCE_SHAPE')
        return a
    band=arr(band);cell=arr(cell)
    if not np.all((band>=0)&(band<4)&(cell>=0)&(cell<4)):
        raise RuntimeError('FFE2_REFERENCE_ASSIGNMENT')
    flags={k:arr(labels[k]) for k in FFE2_RISK_FLAGS}
    if any(not np.isin(a,(0,1)).all() for a in flags.values()) or np.any(arr(labels['bad'])):
        raise RuntimeError('FFE2_REFERENCE_BAD')
    flags={k:a.astype(bool) for k,a in flags.items()}
    def subset(a,b):
        if np.any(flags[a]&(~flags[b])):
            raise RuntimeError('FFE2_REFERENCE_SUBSET '+a)
    for a,b in (('first_event','first_eligible'),('first_eligible','first_risk'),
                ('repeat_event','repeat_eligible'),('repeat_eligible','repeat_risk'),
                ('repeat_risk','repeat_wait'),('repeat_opened','first_event'),
                ('first_terminal','first_event'),('repeat_terminal','repeat_event')):
        subset(a,b)
    for prefix in ('first','repeat'):
        a=flags[prefix+'_shadow'];b=flags[prefix+'_extended']
        if np.any(a&b) or np.any((a|b)!=flags[prefix+'_risk']):
            raise RuntimeError('FFE2_REFERENCE_SHADOW')
        mask=arr(labels[prefix+'_mask'])
        limit=128 if prefix=='first' else 256
        risk=flags[prefix+'_risk']
        if np.any(np.where(risk,(mask<0)|(mask>=limit),mask!=-1)):
            raise RuntimeError('FFE2_REFERENCE_MASK')
        if np.any((risk&(mask==0))!=flags[prefix+'_eligible']):
            raise RuntimeError('FFE2_REFERENCE_ELIGIBILITY')
    gap=arr(labels['gap']);mc=arr(labels['mode_cost'])
    if np.any(np.where(flags['repeat_risk'],(gap<30)|(gap>40),gap!=-1)):
        raise RuntimeError('FFE2_REFERENCE_GAP')
    if np.any((mc< -1)|(mc>7)|((mc>=0)&(~flags['repeat_risk']))):
        raise RuntimeError('FFE2_REFERENCE_MODE_COST')
    def membership(m):
        return np.packbits(np.any(m,axis=1),bitorder='little').tobytes().hex()
    out={}
    for b in range(4):
        for j in range(4):
            scope=(band==b)&(cell==j)
            rows={k:int(np.count_nonzero(scope&a)) for k,a in flags.items()}
            lanes={k:membership(scope&a) for k,a in flags.items()}
            hist={}
            for name,n in (('first_mask',128),('repeat_mask',256)):
                a=arr(labels[name]); hist[name]=np.bincount(a[scope&(a>=0)],minlength=n).tolist()
            hist['gap']=np.bincount((gap[scope&(gap>=0)]-30),minlength=11).tolist()
            hist['mode_cost']=np.bincount(mc[scope&(mc>=0)],minlength=8).tolist()
            out[f'{b}:{j}']=dict(rows=rows,lanes=lanes,hist=hist)
    return out
# H4FFE2_HELD_LEDGER_END

# H4FFE2_GENERATED_HELD_BEGIN
# No native execution permitted; the generated train entry is still HOLD.
FFE2_LABEL_KEYS=('assigned','first_due','first_risk','first_eligible','first_event',
    'first_terminal','first_miss','repeat_opened','repeat_wait','repeat_risk',
    'repeat_eligible','repeat_event','repeat_miss','repeat_terminal','first_mask',
    'repeat_mask','first_shadow','first_extended','repeat_shadow','repeat_extended',
    'gap','mode_cost','pre_reason','post_reason','terminal','refresh','post_coherent','bad')
FFE2_ROW_FIELDS=tuple('ffe2_'+k for k in FFE2_LABEL_KEYS)+(
    'ffe2_shadow_before','ffe2_shadow_after')
FFE2_CARRY_FIELDS=('ffe2_shadow_gap','ffe_mode','ffe_cost','ffe_geometry_valid',
                   'h4_tick_kind','h4_tick_age','ffe_tick_stratum','h4_tail_age')

def ffe2_batch_contract(xp,data,before,after,before_done,after_done,pre_fn,post_fn,label_fn):
    """Replay exact V2 scheduler, V1 native reward/event/legacy identity,
    shadow carry and passive labels before any SGD/normalizer update."""
    bad=ffe_batch_contract(xp,data,before,after,before_done,after_done,pre_fn,post_fn)
    extras=data.extras['state_extras']; shape=(8192,32); i=xp.int32
    x=lambda k:extras['ffe_'+k]
    y=lambda k:extras['ffe2_'+k]
    z=lambda k:extras[k]
    for k in FFE2_ROW_FIELDS:
        a=extras[k]
        if a.shape!=shape or a.dtype!=i:
            raise RuntimeError('FFE2_ROW_SCHEMA '+k)
    for q in (before,after):
        for k in FFE2_CARRY_FIELDS:
            a=q[k];dtype=xp.float32 if k=='ffe_cost' else i
            if a.shape!=(8192,) or a.dtype!=dtype:
                raise RuntimeError('FFE2_EXTRA_CARRY_SCHEMA '+k)
        a=q['ffe2_shadow_gap']
        if a.shape!=(8192,) or a.dtype!=i:
            raise RuntimeError('FFE2_SHADOW_CARRY_SCHEMA')
    prev=xp.concatenate((before['ffe2_shadow_gap'][:,None],y('shadow_after')[:,:-1]),axis=1)
    shadow=y('shadow_before')
    shadow_after=xp.where(x('first')==1,x('gap'),shadow)
    bad=bad|(shadow!=prev)|(y('shadow_after')!=shadow_after)|(
        y('shadow_after')[:,-1:]!=after['ffe2_shadow_gap'][:,None])
    bad=bad|(~((shadow==-1)|((shadow>=30)&(shadow<=32))))|((x('before_k')==0)&(shadow!=-1))
    old={k:x('before_'+k) for k in FFE_STATE}
    boundary=z('h4_boundary')==1;nominal=z('m463_no_push')==1
    coherent=x('pre_coherent')==1;terminal=x('terminal')==1
    refresh=x('refresh')==1;post_coherent=x('post_coherent')==1
    pre,pick=pre_fn(xp,old,hard_draw=x('hard_draw'),band_draw=x('band_draw'),
        cell_draw=x('cell_draw'),due_draw=x('due_draw'),boundary=boundary,
        nominal=nominal,count=x('count'),coherent=coherent,source_step=x('source_step'),
        mode=x('mode'),cost=x('cost'),geometry_valid=x('geometry_valid')==1)
    nxt,result=post_fn(xp,pre,pick,gap=x('gap'),post_coherent=post_coherent,
        terminal=terminal,refresh=refresh)
    labels=label_fn(xp,old,pre,pick,nxt,result,boundary=boundary,nominal=nominal,
        count=x('count'),coherent=coherent,source_step=x('source_step'),
        mode=x('mode'),cost=x('cost'),geometry_valid=x('geometry_valid')==1,
        shadow_gap=shadow,terminal=terminal,refresh=refresh,post_coherent=post_coherent)
    for k in FFE2_LABEL_KEYS:
        bad=bad|(y(k)!=labels[k].astype(i))
    # The actual legacy target is the episode-relative view of V2's absolute
    # first/repeat clock. No invented legacy closure at hard expiry.
    phase=xp.where(old['k']==0,1,old['phase'])
    target=xp.where(phase==2,old['repeat_due'],pre['due'])
    target=xp.where(phase==3,2**30,z('h4_age')+target-old['k'])
    block=pick['block']&(~nominal)
    bad=bad|(block&(z('h4_target')!=target))
    for k in FFE2_CARRY_FIELDS[1:]:
        bad=bad|(extras[k][:,-1:]!=after[k][:,None])
    # Independently replay tail clocks, event supersession and closure from
    # native transition flags; telemetry cannot silently relabel tail age.
    def prev(k):return xp.concatenate((before[k][:,None],extras[k][:,:-1]),axis=1)
    event=z('m463_event')==1;repeat=z('m463_repeat')==1
    for key in ('h4_tail_kind','h4_tail_age','h4_tick_kind','h4_tick_age',
                'h4_tick_survived','h4_close_repeat','h4_close_terminal',
                'h4_close_complete','h4_close_boundary'):
        if z(key).shape!=shape or z(key).dtype!=i:
            raise RuntimeError('FFE2_TAIL_ROW_SCHEMA '+key)
    old_kind=prev('h4_tail_kind');old_age=prev('h4_tail_age')
    prior=(old_kind>0)&(~boundary)
    tick=prior&(~event)
    age=xp.where(tick,old_age+1,0)
    complete=tick&(age==250)
    keep=tick&(~terminal)&(~complete)
    kind=xp.where(event&(~terminal),xp.where(repeat,2,1),xp.where(keep,old_kind,0))
    bad=bad|(old_kind<0)|(old_kind>2)|(old_age<0)|(old_age>=250)|((old_kind==0)&(old_age!=0))
    for key,value in (('h4_tick_kind',xp.where(tick,old_kind,0)),('h4_tick_age',age),
        ('h4_tick_survived',tick&(~terminal)),('h4_tail_kind',kind),
        ('h4_tail_age',xp.where(keep,age,0)),('h4_close_repeat',prior&event),
        ('h4_close_terminal',tick&terminal),('h4_close_complete',complete&(~terminal)),
        ('h4_close_boundary',boundary&(old_kind>0))):
        bad=bad|(z(key)!=value)
    return bad|labels['bad']

def make_ffe2_held_source(raw):
    """Derive distinct held generated source. Never activate native entry."""
    base,original=make_ffe_held_source(raw)
    fields=EXT_FIELDS+H4_EXT_FIELDS+FFE_FIELDS
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    old_guard="  raise RuntimeError('M470_FFE_GENERATED_EXECUTION_HOLD')\n"
    hold="  raise RuntimeError('M470_FFE2_GENERATED_EXECUTION_HOLD')\n"
    patches=((old_guard,hold),
        (fmt(fields),fmt(fields+FFE2_ROW_FIELDS)),
        ("    from m463_instrument_brax import FFE_CARRY\n    ffe_before={k:state.info[k] for k in FFE_CARRY}\n",
         "    from m463_instrument_brax import FFE_CARRY, FFE2_CARRY_FIELDS\n    ffe_before={k:state.info[k] for k in FFE_CARRY+FFE2_CARRY_FIELDS}\n"),
        ("    from m463_coverage_env import ffe_pre,ffe_post\n    from m463_instrument_brax import ffe_batch_contract,ffe_reduce\n",
         "    from m463_coverage_env import ffe2_pre,ffe2_post,ffe2_risk_labels\n    from m463_instrument_brax import ffe2_batch_contract,ffe_reduce\n"),
        ("    ffe_bad=ffe_batch_contract(jnp,data,ffe_before,state.info,ffe_before_done,state.done,ffe_pre,ffe_post)\n",
         "    ffe_bad=ffe2_batch_contract(jnp,data,ffe_before,state.info,ffe_before_done,state.done,ffe2_pre,ffe2_post,ffe2_risk_labels)\n"),
        ("    ffe_abort_fn=None,\n","    ffe_abort_fn=None,\n    ffe2_chunk_fn=None,\n"),
        ("    coverage.update(ffe_reduce(jnp,ffe_extra,ffe_bad,ffe_valid))\n",
         "    coverage.update(ffe_reduce(jnp,ffe_extra,ffe_bad,ffe_valid))\n    from m463_instrument_brax import ffe2_device_reduce\n    coverage.update(ffe2_device_reduce(jnp,ffe_extra,ffe_before,ffe_valid))\n"),
        ("    reduced = jax.tree_util.tree_map(jnp.mean,metrics)\n    for k,v in metrics.items():\n      if k.startswith('ffe_'):\n        reduced[k] = jnp.sum(v,axis=0)\n",
         "    reduced = jax.tree_util.tree_map(jnp.mean,{k:v for k,v in metrics.items() if not k.startswith('ffe2_')})\n    for k,v in metrics.items():\n      if k.startswith('ffe_'):\n        reduced[k] = jnp.sum(v,axis=0)\n"),
        ("    metrics = reduced\n    metrics['ffe_chunk_failed']",
         "    reduced['ffe2_rows']=jnp.sum(metrics['ffe2_rows'],axis=0,dtype=jnp.int32)\n    reduced['ffe2_hist']=jnp.sum(metrics['ffe2_hist'],axis=0,dtype=jnp.int32)\n    reduced['ffe2_lanes']=jnp.bitwise_or.reduce(metrics['ffe2_lanes'],axis=0)\n    reduced['ffe2_shadow_last']=jnp.max(metrics['ffe2_shadow_last'],axis=0)\n    metrics = reduced\n    metrics['ffe_chunk_failed']"),
        ("      metrics = jax.tree_util.tree_map(jnp.mean, metrics)\n      jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)\n",
         "      ffe2_chunk_payload={k:metrics.pop(k)[0] for k in ('ffe2_rows','ffe2_lanes','ffe2_hist','ffe2_shadow_last')}\n      metrics = jax.tree_util.tree_map(jnp.mean, metrics)\n      jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)\n"),
        ("      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n",
         "      if not callable(ffe2_chunk_fn):\n        raise RuntimeError('FFE2_CHUNK_CALLBACK_HOLD')\n      ffe2_chunk_fn(idx+1,ffe2_chunk_payload,carry[1])\n      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n"))
    s=base
    for a,b in patches:s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(patches):back=h4c_once(back,b,a)
    if back!=base or s.count(hold)!=1:
        raise RuntimeError('FFE2_GENERATOR_PROJECTION')
    compile(s,'<FFE2 held generated>','exec')
    return s,original
# H4FFE2_GENERATED_HELD_END

# H4FFE2_DEVICE_LEDGER_HELD_BEGIN
# Exact integer totals; lane membership is packed per group and flag.
# Fixed group order band*4+cell; no statistics fed to PPO.
FFE2_DEVICE_FLAGS=FFE2_RISK_FLAGS+(
    'first_shadow_eligible','first_extended_eligible','first_shadow_event',
    'first_extended_event','repeat_shadow_eligible','repeat_extended_eligible',
    'repeat_shadow_event','repeat_extended_event')+tuple(
    f'{stage}_predicate_{i}_{kind}'
    for stage,n in (('first',7),('repeat',8))
    for i in range(n) for kind in ('pass','fail','funnel'))+tuple(
    f'repeat_gap_{i}' for i in range(30,41))+tuple(
    f'repeat_mode_cost_{i}' for i in range(8))+tuple(
    f'{stage}_close_{name}' for stage in ('first','repeat')
    for name in ('early','terminal','refresh','incoherent','boundary','nominal'))+tuple(
    f'tail_{kind}_{age}_{what}' for kind in (1,2)
    for age in (1,10,25,50,100,250) for what in ('executed','survived','same'))+tuple(
    f'tail_{kind}_{what}' for kind in (1,2) for what in
    ('ticks','joint_excess','ctrl_excess','force_excess','foot_foot',
     'close_repeat','close_terminal','close_complete','close_boundary',
     'refresh','pre_mode0','pre_mode1','pre_mode2','pre_mode3',
     'pre_mode3_cost_high','pre_geometry_valid','event_terminal','event_open','successor_geometry'))+tuple(
    f'first_nonopened_{reason}' for reason in ('any','terminal','refresh','incoherent'))
FFE2_HIST_SIZES=(128,256,11,8,7,7,7,7)+(16,3,48,5)*2

def ffe2_device_reduce(xp,extras,before,valid):
    """Single rollout candidate, JAX-compatible integer sums and packed OR.
    Invalid rollout yields zero scientific counters; abort handled separately.
    Tail windows use native tick accounting; pre-geometry is observed on valid same-episode tail rows.
    """
    y=lambda k:extras['ffe2_'+k]
    x=lambda k:extras['ffe_'+k]
    flags={k:y(k)==1 for k in FFE2_RISK_FLAGS}
    for stage in ('first','repeat'):
        for window in ('shadow','extended'):
            for what in ('eligible','event'):
                flags[stage+'_'+window+'_'+what]=flags[stage+'_'+window]&flags[stage+'_'+what]
    z=lambda k:extras[k]
    for stage,n in (('first',7),('repeat',8)):
        risk=flags[stage+'_risk'];mask=y(stage+'_mask')
        for i in range(n):
            passed=(mask&(1<<i))==0
            flags[f'{stage}_predicate_{i}_pass']=risk&passed
            flags[f'{stage}_predicate_{i}_fail']=risk&(~passed)
            flags[f'{stage}_predicate_{i}_funnel']=risk&((mask&((1<<(i+1))-1))==0)
        miss=flags[stage+'_miss']
        for name,m in (
            ('early',~risk),('terminal',y('terminal')==1),
            ('refresh',y('refresh')==1),
            ('incoherent',(x('pre_coherent')==0)|(y('post_coherent')==0)),
            ('boundary',z('h4_boundary')==1),('nominal',z('m463_no_push')==1)):
            flags[stage+'_close_'+name]=miss&m
    for i in range(30,41):flags[f'repeat_gap_{i}']=flags['repeat_risk']&(y('gap')==i)
    for i in range(8):flags[f'repeat_mode_cost_{i}']=flags['repeat_risk']&(y('mode_cost')==i)
    nonopened=flags['first_event']&(~flags['repeat_opened'])
    flags['first_nonopened_any']=nonopened
    flags['first_nonopened_terminal']=nonopened&(y('terminal')==1)
    flags['first_nonopened_refresh']=nonopened&(y('refresh')==1)
    flags['first_nonopened_incoherent']=nonopened&(y('post_coherent')==0)
    def prev(key):return xp.concatenate((before[key][:,None],z(key)[:,:-1]),axis=1)
    prior_kind=prev('h4_tail_kind')
    prior_stratum=prev('ffe_tail_stratum')
    extra_hist=[]
    for kind in (1,2):
        prefix=f'tail_{kind}_'
        tick=(x('tick_stratum')==2)&(z('h4_tick_kind')==kind)
        prior=(prior_stratum==2)&(prior_kind==kind)
        event=flags['first_event' if kind==1 else 'repeat_event']
        flags[prefix+'event_terminal']=event&(y('terminal')==1)
        flags[prefix+'event_open']=event&(y('terminal')==0)
        flags[prefix+'ticks']=tick
        for age in (1,10,25,50,100,250):
            w=tick&(z('h4_tick_age')==age)
            flags[prefix+str(age)+'_executed']=w
            flags[prefix+str(age)+'_survived']=w&(z('h4_tick_survived')==1)
            flags[prefix+str(age)+'_same']=w&(x('tick_same')==1)
        for name in ('joint_excess','ctrl_excess','force_excess','foot_foot'):
            flags[prefix+name]=tick&(x(name)==1)
        for name in ('close_repeat','close_terminal','close_complete','close_boundary'):
            flags[prefix+name]=prior&(z('h4_'+name)==1)
        flags[prefix+'refresh']=tick&(y('refresh')==1)
        geo=tick&(x('geometry_valid')==1)
        flags[prefix+'pre_geometry_valid']=geo
        for mode in range(4):flags[prefix+f'pre_mode{mode}']=geo&(x('mode')==mode)
        flags[prefix+'pre_mode3_cost_high']=geo&(x('mode')==3)&(x('cost')>=xp.asarray(.5,xp.float32))
        successor=geo&(prev('ffe_geometry_valid')==1)&(prev('ffe_tick_stratum')==2)&(prev('h4_tick_kind')==kind)&(z('h4_tick_age')==prev('h4_tick_age')+1)
        flags[prefix+'successor_geometry']=successor
        transition=4*prev('ffe_mode')+x('mode')
        trend=(x('cost')>prev('ffe_cost')).astype(xp.int32)*2+(x('cost')==prev('ffe_cost')).astype(xp.int32)
        windows=(1,10,25,50,100,250);wi=xp.full_like(x('mode'),-1)
        for j,w in enumerate(windows):wi=xp.where(z('h4_tick_age')==w,j,wi)
        mc=2*x('mode')+(x('cost')>=xp.asarray(.5,xp.float32)).astype(xp.int32)
        cb=xp.minimum((4*x('cost')).astype(xp.int32),4)
        extra_hist.extend(((transition,16,successor),(trend,3,successor),(8*wi+mc,48,geo&(wi>=0)),(cb,5,geo)))
    def group_reduce(index):
        b=index//4;j=index%4
        group=(x('after_band')==b)&(x('after_cell')==j)&valid
        masks=[group&flags[k] for k in FFE2_DEVICE_FLAGS]
        rows=xp.stack([xp.sum(m,dtype=xp.int32) for m in masks])
        lanes=xp.stack([xp.packbits(xp.any(m,axis=1).astype(xp.uint8),
                                    bitorder='little') for m in masks])
        fields=((y('first_mask'),128,flags['first_risk']),
                (y('repeat_mask'),256,flags['repeat_risk']),
                (y('gap')-30,11,flags['repeat_risk']),
                (y('mode_cost'),8,flags['repeat_risk']&(y('mode_cost')>=0)),
                (y('pre_reason'),7,flags['first_miss']),
                (y('post_reason'),7,flags['first_miss']),
                (y('pre_reason'),7,flags['repeat_miss']),
                (y('post_reason'),7,flags['repeat_miss']))+tuple(extra_hist)
        parts=[]
        for v,n,mask in fields:
            use=group&mask
            # Use bin n for excluded rows, then discard it. Static shape.
            idx=xp.where(use,v,n).reshape(-1)
            parts.append((xp.bincount(idx,minlength=n+1) if xp.__name__=='numpy' else xp.bincount(idx,length=n+1))[:n].astype(xp.int32))
        return rows,lanes,xp.concatenate(parts)
    if xp.__name__=='numpy':
        group_data=[group_reduce(i) for i in range(16)]
        rows,lanes,hist=(xp.stack(v) for v in zip(*group_data))
    else:
        # Sequential bounded map over groups, not sixteen unrolled graphs.
        import jax
        rows,lanes,hist=jax.lax.map(group_reduce,xp.arange(16,dtype=xp.int32))
    last=xp.stack([xp.max(xp.where(flags[stage+'_shadow']&valid,
                        x('before_k'),-1),axis=1).astype(xp.int32)
                   for stage in ('first','repeat')])
    return dict(ffe2_rows=rows,ffe2_lanes=lanes,
                ffe2_hist=hist,ffe2_shadow_last=last)
# H4FFE2_DEVICE_LEDGER_HELD_END

# H4FFE2_INTEGRATED_GENERATOR_HELD_BEGIN
def make_ffe2_integrated_source(raw):
    """Provenance-bound candidate; trainer guard retains unconditional HOLD."""
    base,original=make_ffe2_held_source(raw)
    hold="  raise RuntimeError('M470_FFE2_GENERATED_EXECUTION_HOLD')\n"
    guard="  from m463_push_ppo_train import h4ffe2_generated_guard\n  h4ffe2_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path)\n  if not callable(ffe_abort_fn) or not callable(ffe2_chunk_fn):\n    raise RuntimeError('M470_FFE2_CALLBACK_HOLD')\n"
    s=h4c_once(base,hold,guard)
    if h4c_once(s,guard,hold)!=base:
        raise RuntimeError('FFE2_INTEGRATION_PROJECTION')
    compile(s,'<FFE2 integrated candidate>','exec')
    return s,original
# H4FFE2_INTEGRATED_GENERATOR_HELD_END

# H4SSRPC_HELD_INSTRUMENT_BEGIN
SSRPC_LANE_FIELDS=(
    'group1','due1','first_due','first_k1','first_episode1','first_terminal',
    'repeat_opened','first_miss','first_reason','gap35_seen','mode_cost1',
    'high_mask1','eligible_high','eligible_inclusive','repeat_k1','repeat_episode1',
    'repeat_terminal','repeat_miss','repeat_reason','tail_ticks','tail_alive',
    'tail_same_alive','executed_bits','survived_bits','same_alive_bits',
    'close_terminal','close_boundary','close_repeat','close_complete',
    'tail_refresh','nonopened_reason','tail_not_same')
SSRPC_TAIL_AGES=(1,10,25,50,100,250)

def ssrpc_batch_contract(xp,data,before,after,before_done,after_done,arm):
    """Retain V2 legacy/reward/clock/tail replay plus separate predicate."""
    from m463_coverage_env import (ssrpc_pre_ctrl,ssrpc_pre_cand,ssrpc_post,
                                   ssrpc_labels_ctrl,ssrpc_labels_cand)
    return ssrpc_batch_contract_pure(xp,data,before,after,before_done,after_done,arm,
        (ssrpc_pre_ctrl,ssrpc_pre_cand,ssrpc_post,ssrpc_labels_ctrl,ssrpc_labels_cand))

def ssrpc_batch_contract_pure(xp,data,before,after,before_done,after_done,arm,scheduler):
    """Identical native checker body, explicit scheduler for host-only fixtures."""
    if type(arm) is not str or arm not in ('ctrl','cand'):
        raise RuntimeError('SSRPC_ARM')
    pre_ctrl,pre_cand,post,label_ctrl,label_cand=scheduler
    pre,label=(pre_ctrl,label_ctrl) if arm=='ctrl' else (pre_cand,label_cand)
    bad=ffe2_batch_contract(xp,data,before,after,before_done,after_done,pre,post,label)
    z=lambda k:data.extras['state_extras'][k]
    k=z('ffe_before_k')
    waiting=(z('ffe_before_phase')==2)&(z('ffe_before_hard')==1)&(z('ffe_before_block')==1)
    at35=waiting&(k==z('ffe_before_repeat_due'))
    cell=z('ffe_before_cell')
    mode=z('ffe_mode');cost=z('ffe_cost')
    common=at35&(z('h4_boundary')==0)&(z('m463_no_push')==0)&(z('ffe_pre_coherent')==1)&(
        z('ffe_source_step')<500)&(z('ffe_geometry_valid')==1)&xp.isfinite(cost)&(
        cost>=0)&(cost<=1)&(z('ffe_count')==1)&(mode==xp.where(cell<2,cell+1,3))
    expected=common&((cost>=xp.asarray(.5,xp.float32)) if arm=='ctrl' else xp.ones_like(common))
    first=z('ffe_first')==1;rep=z('ffe_repeat')==1
    opened=first&(z('ffe_after_phase')==2)
    return bad|(rep!=expected)|(at35!=(z('ffe2_repeat_risk')==1))|(
        at35&(z('ffe2_gap')!=35))|(opened&(z('ffe_after_repeat_due')!=k+35))|(
        rep&(z('m463_repeat_gap')!=35))|(waiting&(k>z('ffe_before_repeat_due')))|(
        first&(z('h4_age')>k))|(rep&(z('h4_age')>k))

def ssrpc_lane_reduce(xp,extras,before,valid):
    """32 additive lane columns, one hard assignment/repeat per continuation.
    Absolute episode-start tick = k - episode age, encoded +1.
    Tail bits use disjoint ages; host checks no duplicate age across chunks.
    """
    z=lambda k:extras[k]
    x=lambda k:z('ffe_'+k)
    y=lambda k:z('ffe2_'+k)
    k=x('before_k');episode=k-z('h4_age')+1
    assigned=y('assigned')==1;first=y('first_event')==1;rep=y('repeat_event')==1
    opened=y('repeat_opened')==1;fm=y('first_miss')==1;rm=y('repeat_miss')==1
    risk=y('repeat_risk')==1
    cost_high=x('cost')>=xp.asarray(.5,xp.float32)
    high_mask=(y('repeat_mask')&127)|((~cost_high).astype(xp.int32)<<7)
    inc=risk&((high_mask&127)==0)&(x('bad')==0)
    high=inc&cost_high
    def prev(key):
        return xp.concatenate((before[key][:,None],z(key)[:,:-1]),axis=1)
    prior=(prev('ffe_tail_stratum')==2)&(prev('h4_tail_kind')==2)
    tick=(x('tick_stratum')==2)&(z('h4_tick_kind')==2)
    alive=tick&(z('h4_tick_survived')==1)
    same=alive&(x('tick_same')==1)
    def total(mask,value=1):
        return xp.sum(xp.where(mask,value,0),axis=1,dtype=xp.int32)
    bits=xp.zeros_like(k,dtype=xp.int32)
    for i,a in enumerate(SSRPC_TAIL_AGES):
        bits=bits|xp.where(z('h4_tick_age')==a,1<<i,0)
    values=(
        total(assigned,1+4*x('after_band')+x('after_cell')),
        total(assigned,x('after_due')+1),total(y('first_due')==1),
        total(first,k+1),total(first,episode),total(first&(x('terminal')==1)),
        total(opened),total(fm),total(fm,x('reason')),total(risk),
        total(risk,xp.where(y('mode_cost')>=0,y('mode_cost')+1,9)),
        total(risk,high_mask+1),total(high),total(inc),total(rep,k+1),
        total(rep,episode),total(rep&(x('terminal')==1)),total(rm),
        total(rm,x('reason')),total(tick),total(alive),total(same),
        total(tick,bits),total(alive,bits),total(same,bits),
        total(prior&(z('h4_close_terminal')==1)),total(prior&(z('h4_close_boundary')==1)),
        total(prior&(z('h4_close_repeat')==1)),total(prior&(z('h4_close_complete')==1)),
        total(tick&(x('refresh')==1)),total(first&(~opened),x('reason')),
        total(tick&(x('tick_same')==0)))
    out=xp.stack(values,axis=1)
    return xp.where(valid,out,xp.zeros_like(out))

def make_ssrpc_held_source(raw,arm):
    """Matched generated graph candidate; unconditional HOLD retained."""
    if arm not in ('ctrl','cand'):
        raise RuntimeError('SSRPC_ARM')
    base,original=make_ffe2_held_source(raw)
    old_guard="  raise RuntimeError('M470_FFE2_GENERATED_EXECUTION_HOLD')\n"
    hold="  raise RuntimeError('M470_SSRPC_GENERATED_EXECUTION_HOLD')\n"
    patches=(
        (old_guard,hold),
        ("    ffe_bad=ffe2_batch_contract(jnp,data,ffe_before,state.info,ffe_before_done,state.done,ffe2_pre,ffe2_post,ffe2_risk_labels)\n",
         "    from m463_instrument_brax import ssrpc_batch_contract\n    ffe_bad=ssrpc_batch_contract(jnp,data,ffe_before,state.info,ffe_before_done,state.done,"+repr(arm)+")\n"),
        ("    coverage.update(ffe2_device_reduce(jnp,ffe_extra,ffe_before,ffe_valid))\n",
         "    coverage.update(ffe2_device_reduce(jnp,ffe_extra,ffe_before,ffe_valid))\n    from m463_instrument_brax import ssrpc_lane_reduce\n    coverage['ffe2_ssrpc_lane']=ssrpc_lane_reduce(jnp,ffe_extra,ffe_before,ffe_valid)\n"),
        ("    reduced['ffe2_shadow_last']=jnp.max(metrics['ffe2_shadow_last'],axis=0)\n",
         "    reduced['ffe2_shadow_last']=jnp.max(metrics['ffe2_shadow_last'],axis=0)\n    reduced['ffe2_ssrpc_lane']=jnp.sum(metrics['ffe2_ssrpc_lane'],axis=0,dtype=jnp.int32)\n"),
        ("('ffe2_rows','ffe2_lanes','ffe2_hist','ffe2_shadow_last')",
         "('ffe2_rows','ffe2_lanes','ffe2_hist','ffe2_shadow_last','ffe2_ssrpc_lane')"))
    s=base
    for a,b in patches:
        s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(patches):
        back=h4c_once(back,b,a)
    if back!=base or s.count(hold)!=1:
        raise RuntimeError('SSRPC_GENERATOR_PROJECTION')
    return s,original

# SSRPC_4B_GENERATED_BEGIN
def make_ssrpc_integrated_source(raw,arm):
    """Distinct generated entry; worker/authorization remains held."""
    base,original=make_ssrpc_held_source(raw,arm)
    hold="  raise RuntimeError('M470_SSRPC_GENERATED_EXECUTION_HOLD')\n"
    guard=("  from m463_push_ppo_train import ssrpc_generated_guard\n"
           "  ssrpc_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, "
           +repr(arm)+", ffe_abort_fn, ffe2_chunk_fn, h4_chunk_fn)\n")
    s=h4c_once(base,hold,guard)
    if h4c_once(s,guard,hold)!=base:
        raise RuntimeError('SSRPC_INTEGRATED_PROJECTION')
    return s,original
# SSRPC_4B_GENERATED_END
# H4SSRPC_HELD_INSTRUMENT_END

# H4M29_PTR_HELD_INSTRUMENT_BEGIN
# Isolated composed pre-SGD contract; existing historical R12 reader is untouched.
PTR_CARRY=('active','age','side','kind','motion')
PTR_INTS=tuple(p+k for p in ('before_','after_') for k in PTR_CARRY)+(
    'open','close','close_reason','scored','coherent','pre_live','pre_step',
    'support_pre','after_step','bad')
PTR_COMMANDS=('pre_native','pre_actor','pre_critic','post_native','post_actor','post_critic')
PTR_WITNESS=tuple(k+'_'+str(j) for k in PTR_COMMANDS for j in range(3))
PTR_FLOATS=('gx','gy','gz','tilt','risk','base','desired','delivered','delta','total_delta')+PTR_WITNESS
PTR_FIELDS=tuple('ptr_'+k for k in PTR_INTS+PTR_FLOATS)

def ptr_batch_contract(xp,reward,discount,extras,before,after,arm):
    """Validate the composed actual Transition.reward r2, separately from r1."""
    if arm not in ('ctrl','cand'):
        raise RuntimeError('PTR_BATCH_ARM')
    shape=(8192,32);f=xp.float32;i=xp.int32
    if reward.shape!=shape or reward.dtype!=f:
        raise RuntimeError('PTR_REWARD_SCHEMA')
    for k in PTR_INTS+PTR_FLOATS:
        v=extras['ptr_'+k]
        if v.shape!=shape or v.dtype!=(i if k in PTR_INTS else f):
            raise RuntimeError('PTR_FIELD_SCHEMA '+k)
    x=lambda k:extras['ptr_'+k];z=lambda k:extras[k]
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    bad=r12_batch_contract(xp,x('base'),discount,extras,before,after)
    bad=bad|(~exact(x('base'),z('r12_delivered')))|(x('bad')!=0)
    for k in PTR_FLOATS:
        bad=bad|~xp.isfinite(x(k))
    for k in ('before_active','after_active','open','close','scored','coherent','pre_live','bad'):
        bad=bad|((x(k)!=0)&(x(k)!=1))
    gravity=xp.stack([x('gx'),x('gy'),x('gz')],axis=-1)
    bad=bad|(xp.abs(xp.sum(gravity*gravity,axis=-1)-xp.asarray(1.,f))>xp.asarray(1e-4,f))|(
        xp.any(xp.abs(gravity)>xp.asarray(1.00001,f),axis=-1))
    tilt=xp.degrees(xp.arccos(xp.clip(x('gz'),xp.asarray(-1.,f),xp.asarray(1.,f)))).astype(f)
    risk=xp.square(xp.clip((tilt-xp.asarray(10.,f))/xp.asarray(15.,f),0.,1.)).astype(f)
    bad=bad|~exact(x('tilt'),tilt)|~exact(x('risk'),risk)
    was=x('before_active')==1;age=x('before_age')+1
    event=z('m463_event')==1;repeat=z('m463_repeat')==1;boundary=z('h4_boundary')==1
    terminal=z('r12_terminal')==1;timeout=z('r12_timeout')==1
    nominal=z('h4_class')==0;motion=z('h4_motion');coherent=x('coherent')==1
    bad=bad|(x('pre_step')<0)|((x('pre_step')>=500)!=(z('h4_refresh')==1))|(
        (motion<0)|(motion>=6))|(x('support_pre')<0)|(x('support_pre')>3)
    bad=bad|(coherent&((z('h4_changed')==1)|(z('h4_refresh')==1)|(motion!=z('h4_actor_motion'))))
    bad=bad|xp.where(was,(x('before_age')<0)|(x('before_age')>=100)|
        (x('before_side')<1)|(x('before_side')>6)|(x('before_kind')<1)|
        (x('before_kind')>2)|(x('before_motion')<0)|(x('before_motion')>=6),
        (x('before_age')!=0)|(x('before_side')!=0)|(x('before_kind')!=0)|(x('before_motion')!=0))
    allow=coherent&(x('pre_live')==1)&~boundary&~terminal&~timeout&~nominal&(x('pre_step')<500)
    same=motion==x('before_motion')
    op=event&allow;scored=was&~event&allow&same&(age<=100)
    keep=scored&(age<100);close=was&~keep
    reason=xp.where(close,xp.where(boundary,2,xp.where(terminal,3,xp.where(timeout,4,
        xp.where(event,1,xp.where(~allow|~same,5,7))))),0)
    wants=dict(open=op,close=close,scored=scored,close_reason=reason,
        after_active=op|keep,after_age=xp.where(keep,age,0),
        after_side=xp.where(op,z('m463_direction')+1,xp.where(keep,x('before_side'),0)),
        after_kind=xp.where(op,xp.where(repeat,2,1),xp.where(keep,x('before_kind'),0)),
        after_motion=xp.where(op,motion,xp.where(keep,x('before_motion'),0)))
    for k,v in wants.items():
        bad=bad|(x(k)!=v)
    for k in PTR_CARRY:
        initial=before['ptr_'+k];last=after['ptr_'+k]
        if initial.shape!=(8192,) or last.shape!=(8192,) or initial.dtype!=i or last.dtype!=i:
            raise RuntimeError('PTR_CARRY_SCHEMA '+k)
        prev=xp.concatenate((initial[:,None],x('after_'+k)[:,:-1]),axis=1)
        bad=bad|(x('before_'+k)!=prev)|(x('after_'+k)[:,-1:]!=last[:,None])
    desired=xp.where(scored&(arm=='cand'),-xp.asarray(.04,f)*xp.asarray(.02,f)*risk,xp.asarray(0.,f)).astype(f)
    expected=xp.where(desired<0,x('base')+desired,x('base')).astype(f)
    bad=bad|~exact(x('desired'),desired)|~exact(x('delivered'),expected)|~exact(reward,expected)
    bad=bad|~exact(x('delta'),(reward-x('base')).astype(f))|~exact(
        x('total_delta'),(reward-z('r12_native')).astype(f))|(x('delta')>0)|(x('total_delta')>0)
    bad=bad|(x('support_pre')!=z('m463_support_side'))
    return bad

def ptr_actual_batch_contract(xp,data,before,after,before_done,after_done,arm):
    """Independent actual Transition observation and cross-row clock/done evidence."""
    shape=(8192,32);f=xp.float32;i=xp.int32
    extras=data.extras['state_extras'];x=lambda k:extras['ptr_'+k];z=lambda k:extras[k]
    bad=ptr_batch_contract(xp,data.reward,data.discount,extras,before,after,arm)
    command=xp.asarray([[0.,0.,0.],[.2,0.,0.],[.6,0.,0.],[.4,0.,.8],
                        [.4,0.,-.8],[0.,.35,0.]],f)
    vec=lambda k:xp.stack([x(k+'_'+str(j)) for j in range(3)],axis=-1)
    pn,pa,pc,nn,na,nc=(vec(k) for k in PTR_COMMANDS)
    motion=z('h4_motion');terminal=z('r12_terminal')==1;refresh=z('h4_refresh')==1
    changed=xp.any(pn!=nn,axis=-1)
    coherent=xp.all(pa==pn,axis=-1)&xp.all(pc==pn,axis=-1)&xp.all(nn==pn,axis=-1)&(
        xp.all(na==pn,axis=-1))&xp.all(nc==pn,axis=-1)&xp.all(command[xp.clip(motion,0,5)]==pn,axis=-1)&(
        z('h4_actor_motion')==motion)&~refresh&~changed&(x('pre_step')<500)
    bad=bad|(coherent!=(x('coherent')==1))|(changed!=(z('h4_changed')==1))
    for obs,witness,post in ((data.observation['state'],pa,False),
        (data.observation['privileged_state'],pc,False),
        (data.next_observation['state'],na,True),
        (data.next_observation['privileged_state'],nc,True)):
        if obs.ndim!=3 or obs.shape[:2]!=shape or obs.shape[2]<12 or obs.dtype!=f:
            raise RuntimeError('PTR_ACTUAL_OBS_SCHEMA')
        mismatch=xp.any(obs[:,:,9:12]!=witness,axis=-1)
        bad=bad|(mismatch&~terminal if post else mismatch)
    # Exact source-clock progression from historical FFE checker. No new reset.
    clock=x('pre_step');nxt=x('after_step')
    for q in (before['step'],after['step']):
        if q.shape!=(8192,) or q.dtype!=i:raise RuntimeError('PTR_SOURCE_CLOCK_SCHEMA')
    prev=xp.concatenate((before['step'][:,None],nxt[:,:-1]),axis=1)
    bad=bad|(clock!=prev)|(clock<0)|(clock>500)|(
        nxt!=xp.where(terminal|refresh,0,clock+1))|(nxt[:,-1:]!=after['step'][:,None])
    for q in (before_done,after_done):
        if q.shape!=(8192,) or q.dtype!=f:raise RuntimeError('PTR_DONE_SCHEMA')
    prior=xp.concatenate((before_done[:,None],1-data.discount[:,:-1]),axis=1)
    bad=bad|((prior!=0)&(prior!=1))|((prior==0)!=(x('pre_live')==1))|(
        (1-data.discount[:,-1:])!=after_done[:,None])
    return bad

def ptr_reduce(xp,reward,extras,bad,valid):
    """Fixed scalar per-rollout metrics; never treat rejected rows as consumed."""
    x=lambda k:extras['ptr_'+k]
    count=lambda v:xp.sum(v.astype(xp.float32))
    consume=(x('delta')<0)&valid;scored=x('scored')==1;op=x('open')==1;cl=x('close')==1
    out=dict(collected=xp.asarray(1.,xp.float32),batch_committed=valid.astype(xp.float32),
        batch_rejected=(~valid).astype(xp.float32),bad_rows=count(bad),open=count(op),
        close=count(cl),scored=count(scored),nonzero_desired=count(x('desired')<0),
        nonzero_consumed=count(consume),nominal_nonzero=count(consume&(extras['h4_class']==0)),
        consumed_ptr_delta=xp.where(valid,xp.sum(reward-x('base')),0.),
        consumed_dcr_delta=xp.where(valid,xp.sum(x('base')-extras['r12_native']),0.),
        consumed_total_delta=xp.where(valid,xp.sum(reward-extras['r12_native']),0.),
        native_sum=xp.sum(extras['r12_native']),intermediate_sum=xp.sum(x('base')),
        delivered_sum=xp.sum(reward),desired_sum=xp.sum(x('desired')),
        scored_risk_sum=xp.sum(xp.where(scored,x('risk'),0.)),
        native_abs_sum=xp.sum(xp.abs(extras['r12_native'])),
        intermediate_abs_sum=xp.sum(xp.abs(x('base'))),
        delivered_abs_sum=xp.sum(xp.abs(reward)),
        desired_base_abs_sum=xp.sum(xp.where(x('desired')<0,xp.abs(x('base')),0.)))
    for kind in (1,2):out[f'open_kind_{kind}']=count(op&(x('after_kind')==kind))
    for motion in range(6):
        for kind in (1,2):
            m=(x('before_motion')==motion)&(x('before_kind')==kind)
            out[f'consumed_motion_{motion}_kind_{kind}']=count(consume&m)
            out[f'scored_motion_{motion}_kind_{kind}']=count(scored&m)
    for side in range(1,7):
        out[f'consumed_side_{side}']=count(consume&(x('before_side')==side))
    for support in range(4):
        out[f'scored_pre_support_{support}']=count(scored&(x('support_pre')==support))
    for reason in range(1,8):
        out[f'close_reason_{reason}']=count(cl&(x('close_reason')==reason))
    for kind in (1,2):
        for age in (1,10,25,50,100):
            out[f'tail_{kind}_{age}']=count(scored&(x('before_kind')==kind)&(x('before_age')+1==age))
    return {'ptr_'+k:v for k,v in out.items()}

def make_r12_ptr_held_source(raw,arm):
    """Compose into the frozen R12 pre-SGD conditional; generated train stays HOLD."""
    if arm not in ('ctrl','cand'):
        raise RuntimeError('PTR_GENERATOR_ARM')
    base,original=make_r12_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS
    capture="    r12_before={k:state.info[k] for k in ('r12_active','r12_age','r12_side','r12_kind')}\n"
    guard="    r12_bad=r12_batch_contract(jnp,data.reward,data.discount,r12_extra,r12_before,state.info)\n"
    reduction="    coverage.update(r12_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))\n"
    patches=((fmt(fields),fmt(fields+PTR_FIELDS)),
        ("      if k.startswith('r12_'):\n","      if k.startswith(('r12_','ptr_')):\n"),
        ('m470_resume_expected_steps != 10485760','m470_resume_expected_steps != 15728640'),
        ('total_steps != 15728640','total_steps != 20971520'),
        ("_m470_sha(m470_raw).hexdigest() != '9b19312da08d71513ad8fa6638c632401bec20e09399fdf4a9f6f6e2b2619c80'", "_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'"),
        (capture,capture+"    ptr_before={k:state.info[k] for k in ('ptr_active','ptr_age','ptr_side','ptr_kind','ptr_motion','step')}\n"
         "    ptr_before_done=state.done\n"),
        (guard,"    from m463_instrument_brax import ptr_actual_batch_contract,ptr_reduce\n"
         "    r12_bad=ptr_actual_batch_contract(jnp,data,{**r12_before,**ptr_before},state.info,ptr_before_done,state.done,"+repr(arm)+")\n"),
        (reduction,"    coverage.update(r12_reduce(jnp,r12_extra['ptr_base'],r12_extra,r12_bad,r12_valid))\n"
         "    coverage.update(ptr_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))\n"))
    s=base
    for a,b in patches:
        s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(patches):
        back=h4c_once(back,b,a)
    if back!=base or s.count("  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n")!=1:
        raise RuntimeError('PTR_GENERATOR_PROJECTION_OR_HOLD')
    return s,original


def make_r12_ptr_integrated_source(raw,arm):
    """Same R12/PTR loss and batch path; only the guarded entry is changed."""
    base,original=make_r12_ptr_held_source(raw,arm)
    hold="  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n"
    guard=("  from m463_push_ppo_train import ptr_generated_guard\n"
           "  ptr_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, "
           +repr(arm)+", r12_abort_fn, h4_chunk_fn)\n")
    s=h4c_once(base,hold,guard)
    if h4c_once(s,guard,hold)!=base:raise RuntimeError('PTR_INTEGRATED_REVERSE')
    compile(s,'<PTR integrated generated '+arm+'>','exec')
    return s,original

# PTR host ledger. Historical R12 functions and receipt schemas stay unchanged.
PTR_SUMS=('consumed_ptr_delta','consumed_dcr_delta','consumed_total_delta','native_sum',
          'intermediate_sum','delivered_sum','desired_sum','scored_risk_sum',
          'native_abs_sum','intermediate_abs_sum','delivered_abs_sum','desired_base_abs_sum')
PTR_COUNTS=('collected','batch_committed','batch_rejected','bad_rows','open','close','scored',
            'nonzero_desired','nonzero_consumed','nominal_nonzero','open_kind_1','open_kind_2')+tuple(
    f'{p}_motion_{m}_kind_{k}' for p in ('consumed','scored') for m in range(6) for k in (1,2))+tuple(
    f'consumed_side_{j}' for j in range(1,7))+tuple(f'scored_pre_support_{j}' for j in range(4))+tuple(
    f'close_reason_{j}' for j in range(1,8))+tuple(f'tail_{k}_{a}' for k in (1,2) for a in (1,10,25,50,100))

def ptr_check_chunk(c,before,after,arm,dcr,broad):
    import math
    def req(ok,label):
        if not ok:raise RuntimeError('PTR_CHUNK_'+label)
    req(arm in ('ctrl','cand') and set(c)==set(PTR_COUNTS+PTR_SUMS),'SCHEMA')
    for k,v in c.items():
        req(type(v) in (int,float) and math.isfinite(v),'FINITE_'+k)
        if k in PTR_COUNTS:req(0<=v<=1310720 and int(v)==v,'COUNT_'+k)
    req(c['collected']==c['batch_committed']==5 and c['batch_rejected']==c['bad_rows']==0,'BATCH')
    req(type(before) is int and type(after) is int and 0<=before<=8192 and 0<=after<=8192 and
        before+c['open']-c['close']==after,'PENDING')
    req(c['open']==c['open_kind_1']+c['open_kind_2'] and c['close']==sum(c[f'close_reason_{j}'] for j in range(1,8)),'EVENT_PARTITION')
    req(c['close_reason_4']==c['close_reason_6']==c['nominal_nonzero']==0,'FORBIDDEN')
    req(c['open_kind_1']<=broad['m463_h4_first_events_per_rollout'] and
        c['open_kind_2']<=broad['m463_h4_repeat_events_per_rollout'],'ACTUAL_EVENTS')
    req(c['nonzero_consumed']<=c['nonzero_desired']<=c['scored']<=100*(before+c['open']),'DOSE')
    for p,key in (('consumed','nonzero_consumed'),('scored','scored')):
        req(sum(c[f'{p}_motion_{m}_kind_{k}'] for m in range(6) for k in (1,2))==c[key],'MOTION_'+p)
    for m in range(6):
        for k in (1,2):
            req(c[f'consumed_motion_{m}_kind_{k}']<=c[f'scored_motion_{m}_kind_{k}'],'JOINT_CELL')
    req(sum(c[f'consumed_side_{j}'] for j in range(1,7))==c['nonzero_consumed'] and
        sum(c[f'scored_pre_support_{j}'] for j in range(4))==c['scored'],'SIDE_SUPPORT')
    for k in (1,2):
        tails=[c[f'tail_{k}_{a}'] for a in (1,10,25,50,100)]
        req(all(x<=sum(c[f'scored_motion_{m}_kind_{k}'] for m in range(6)) for x in tails),'TAIL_BOUND')
        # A later age may enter from a prior chunk; only full-run monotonicity is required.
    p,d,total=(c[k] for k in ('consumed_ptr_delta','consumed_dcr_delta','consumed_total_delta'))
    n,b,a=(c[k] for k in ('native_sum','intermediate_sum','delivered_sum'))
    na,ba,aa,da=(c[k] for k in ('native_abs_sum','intermediate_abs_sum','delivered_abs_sum','desired_base_abs_sum'))
    wanted=c['desired_sum']
    req(min(na,ba,aa,da)>=0 and max(p,d,total,wanted)<=0 and 0<=c['scored_risk_sum']<=c['scored']*(1+1e-6),'SIGNS')
    req(all(abs(v)<=s+1e-5*max(1.,s) for v,s in ((n,na),(b,ba),(a,aa))) and da<=ba+1e-5*max(1.,ba),'ABS')
    req(-wanted<=.0008*c['nonzero_desired']*(1+1e-6),'DESIRED_BOUND')
    req((p==0)==(c['nonzero_consumed']==0) and (wanted==0)==(c['nonzero_desired']==0),'ZERO')
    req(abs(p-wanted)<=2e-6*(da+abs(wanted)+1),'DELIVERED_ROUNDING')
    # Direct total delta need not equal the sum of two rounded float32 deltas bit-for-bit.
    req(abs(total-d-p)<=5e-6*(na+ba+aa+abs(total)+1) and
        abs(b-n-d)<=5e-6*(na+ba+abs(d)+1) and abs(a-b-p)<=5e-6*(ba+aa+abs(p)+1) and
        abs(a-n-total)<=5e-6*(na+aa+abs(total)+1),'COMPOSED_CONSERVATION')
    for key,expected in (('native_sum',dcr['native_sum']),('intermediate_sum',dcr['consumed_reward']),
                         ('consumed_dcr_delta',dcr['consumed_delta'])):
        req(abs(c[key]-expected)<=1e-5*max(1.,abs(c[key]),abs(expected)),'DCR_'+key)
    if arm=='ctrl':
        req(c['nonzero_desired']==c['nonzero_consumed']==0 and wanted==p==0 and
            b==a and ba==aa and d==total,'CTRL_IDENTITY')
    return True

def ptr_exposure_replay(rows,dcr_rows,broad_rows,arm,nominal,host_reset,*,complete):
    """Replay only committed chunks; incomplete prefixes never imply PASS."""
    if arm not in ('ctrl','cand') or len(rows)>4 or len(rows)!=len(dcr_rows) or len(rows)!=len(broad_rows):
        raise RuntimeError('PTR_REPLAY_LENGTH')
    pending=0;totals={k:0 for k in PTR_COUNTS+PTR_SUMS};halves=[0,0]
    for j,(row,dr,br) in enumerate(zip(rows,dcr_rows,broad_rows),1):
        if set(row)!={'index','before','after','metrics','passed'} or row['index']!=j or row['before']!=pending or row['passed'] is not True or dr['passed'] is not True or br['passed'] is not True:
            raise RuntimeError('PTR_REPLAY_ROW')
        ptr_check_chunk(row['metrics'],pending,row['after'],arm,dr['metrics'],br['counts'])
        pending=row['after']
        for k,v in row['metrics'].items():totals[k]+=v
        halves[(j-1)//2]+=row['metrics']['nonzero_consumed']
    if totals['open']-totals['close']!=pending:
        raise RuntimeError('PTR_REPLAY_PENDING')
    if not complete:
        if host_reset is not None:raise RuntimeError('PTR_PARTIAL_RESET')
        return dict(decision='INCOMPLETE',totals=totals,halves=halves,pending=pending)
    if len(rows)!=4 or host_reset!=[0,0,pending] or totals['collected']!=20:
        raise RuntimeError('PTR_REPLAY_COMPLETE')
    for k in (1,2):
        tails=[totals[f'tail_{k}_{a}'] for a in (1,10,25,50,100)]
        if any(a<b for a,b in zip([totals[f'open_kind_{k}']]+tails,tails)):
            raise RuntimeError('PTR_REPLAY_TAIL')
    checks={'nominal':type(nominal) is int and 916743<=nominal<=5242880}
    broad={f'm463_h4_broad_motion_{m}_per_rollout':sum(row['counts'][f'm463_h4_broad_motion_{m}_per_rollout'] for row in broad_rows) for m in range(1,6)}
    for m,floor in enumerate((1271,1286,1360,1309,1368),1):
        checks[f'broad_motion_{m}']=broad[f'm463_h4_broad_motion_{m}_per_rollout']>=floor
    if arm=='cand':
        checks.update(total=totals['nonzero_consumed']>=10000,first_half=halves[0]>=1000,second_half=halves[1]>=1000)
        checks.update({f'motion_{m}_kind_{k}':totals[f'consumed_motion_{m}_kind_{k}']>0 for m in range(6) for k in (1,2)})
        checks.update({f'direction_{j}':totals[f'consumed_side_{j}']>0 for j in range(1,7)})
    else:checks['ptr_off']=totals['nonzero_consumed']==0
    return dict(decision='EXPOSURE_PASS' if all(checks.values()) else 'EXPOSURE_INCONCLUSIVE',
        checks=checks,totals=totals,halves=halves,pending=pending,broad=broad)

# H4M29_R7_DIAGNOSTIC_INSTRUMENT_BEGIN
# Held diagnostic only. Frozen V1 checkers and generator are not edited.
# IDs refer to exact V1 source lines; repeated predicates retain invocation index.
PTR_R7_PREDICATES={
    'r12_1754_0':(1,True),
    'r12_1754_1':(1,True),
    'r12_1754_2':(1,True),
    'r12_1754_3':(1,False),
    'r12_1756_1':(13,False),
    'r12_1758_1':(7,False),
    'r12_1759_1':(1,False),
    'r12_1759_2':(1,False),
    'r12_1760_1':(5,False),
    'r12_1766_1':(1,True),
    'r12_1766_2':(1,False),
    'r12_1766_3':(1,False),
    'r12_1767_1':(1,True),
    'r12_1767_2':(1,False),
    'r12_1768_1':(1,False),
    'r12_1775_1':(1,False),
    'r12_1779_1':(8,True),
    'r12_1780_1':(1,False),
    'r12_1781_1':(1,False),
    'r12_1781_2':(1,False),
    'r12_1781_3':(1,False),
    'r12_1781_4':(1,False),
    'r12_1785_1':(1,True),
    'r12_1785_2':(1,True),
    'r12_1785_3':(1,True),
    'r12_1785_4':(1,True),
    'r12_1785_5':(1,False),
    'r12_1790_1':(4,True),
    'r12_1790_2':(4,True),
    'ptr_2690_1':(1,True),
    'ptr_2690_2':(1,True),
    'ptr_2692_1':(28,False),
    'ptr_2694_1':(8,False),
    'ptr_2696_1':(1,False),
    'ptr_2696_2':(1,False),
    'ptr_2700_1':(1,True),
    'ptr_2700_2':(1,True),
    'ptr_2705_1':(1,False),
    'ptr_2705_2':(1,True),
    'ptr_2705_3':(1,False),
    'ptr_2705_4':(1,False),
    'ptr_2705_5':(1,False),
    'ptr_2707_1':(1,False),
    'ptr_2708_1':(1,False),
    'ptr_2724_1':(9,True),
    'ptr_2730_1':(5,True),
    'ptr_2730_2':(5,True),
    'ptr_2733_1':(1,True),
    'ptr_2733_2':(1,True),
    'ptr_2733_3':(1,True),
    'ptr_2734_1':(1,True),
    'ptr_2734_2':(1,True),
    'ptr_2734_3':(1,False),
    'ptr_2734_4':(1,False),
    'ptr_2736_1':(1,True),
    'actual_2753_1':(1,True),
    'actual_2753_2':(1,True),
    'actual_2761_axis0':(4,True),
    'actual_2761_axis1':(4,True),
    'actual_2761_axis2':(4,True),
    'actual_2767_1':(1,True),
    'actual_2767_2':(1,False),
    'actual_2767_3':(1,False),
    'actual_2767_4':(1,True),
    'actual_2767_5':(1,True),
    'actual_2772_1':(1,False),
    'actual_2772_2':(1,True),
    'actual_2772_3':(1,True),
}
PTR_R7_SHAPE=(8192,32)
PTR_R7_N=8192*32
PTR_R7_SAMPLE=4
PTR_R7_WITNESS_FIELDS=tuple(dict.fromkeys(R12_FIELDS+PTR_FIELDS+R12_SOURCE_FLAGS+
    ('m463_support_side',)))
PTR_R7_OBS=('pre_actor','pre_critic','post_actor','post_critic')
PTR_R7_FINITE=('transition','training_state','pre_environment','post_environment')

def _ptr_r7_r12(xp,reward,discount,extras,before,after,note):
    """Actual Transition.reward (unscaled); return invalid row mask before SGD.
    Exact expected state, reward and conservation; no tolerance on row reward.
    The 0/1 source truncation rule follows M12's <640 cap.
    """
    shape=(8192,32); f=xp.float32; i=xp.int32
    if reward.shape!=shape or reward.dtype!=f or discount.shape!=shape or discount.dtype!=f:
        raise RuntimeError('R12_BATCH_SCHEMA')
    for k in R12_INTS+R12_FLOATS:
        a=extras['r12_'+k]
        if a.shape!=shape or a.dtype!=(i if k in R12_INTS else f):raise RuntimeError('R12_FIELD_SCHEMA '+k)
    for k in R12_SOURCE_FLAGS:
        a=extras[k]
        if a.shape!=shape:raise RuntimeError('R12_SOURCE_SCHEMA '+k)
    x=lambda k:extras['r12_'+k]; z=lambda k:extras[k]
    bad=note('r12_1754_0',((x('bad')!=0)),x('bad'),0)|note('r12_1754_1',((z('h4_bad')!=0)),z('h4_bad'),0)|note('r12_1754_2',((z('truncation')!=0)),z('truncation'),0)|note('r12_1754_3',((~xp.isfinite(reward))))
    binaries=('bad','before_active','after_active','open','close','scored','coherent','terminal','timeout','joint_excess','ctrl_excess','force_excess','foot_foot')
    for k in binaries:bad=bad|note('r12_1756_1',(((x(k)!=0)&(x(k)!=1))))
    for k in ('m463_event','m463_repeat','m463_no_push','h4_boundary','h4_refresh','h4_changed','h4_source_terminal'):
        bad=bad|note('r12_1758_1',(((z(k)!=0)&(z(k)!=1))))
    bad=bad|note('r12_1759_1',(((discount!=0)&(discount!=1))))|note('r12_1759_2',(((z('h4_class')!=0)&(z('h4_class')!=1))))
    for k in R12_FLOATS:bad=bad|note('r12_1760_1',((~xp.isfinite(x(k)))))
    was=x('before_active')==1; now=x('after_active')==1; age=x('before_age')+1
    event=z('m463_event')==1; repeat=z('m463_repeat')==1; boundary=z('h4_boundary')==1
    terminal=x('terminal')==1; timeout=x('timeout')==1; coherent=x('coherent')==1
    nominal=(z('m463_no_push')==1)|(z('h4_class')==0)
    moving=(z('h4_motion')!=0)|(z('h4_actor_motion')!=0)
    bad=bad|note('r12_1766_1',(((z('m463_no_push')==1)!=(z('h4_class')==0))),z('m463_no_push')==1,z('h4_class')==0)|note('r12_1766_2',((repeat&(~event))))|note('r12_1766_3',((event&nominal)))
    bad=bad|note('r12_1767_1',((terminal!=(discount==0))),terminal,discount==0)|note('r12_1767_2',(((z('h4_source_terminal')==1)&(~terminal))))
    bad=bad|note('r12_1768_1',((coherent&(moving|nominal|(z('h4_refresh')==1)|(z('h4_changed')==1)))))
    allow=coherent&(~boundary)&(~terminal)&(~timeout)&(~nominal)&(~moving)
    opened=event&allow; scored=was&(~event)&allow&(age<=100); keep=scored&(age<100); closed=was&(~keep)
    want_now=opened|keep
    want_age=xp.where(keep,age,0)
    want_reason=xp.where(closed,xp.where(boundary,2,xp.where(terminal,3,xp.where(timeout,4,xp.where(event,1,xp.where(~allow,5,7))))),0)
    # Event side is native push direction: 1..6, with zero meaning no event.
    bad=bad|note('r12_1775_1',(xp.where(event,(x('event_side')<1)|(x('event_side')>6)|(x('event_side')!=z('m463_direction')+1),x('event_side')!=0)))
    want_side=xp.where(opened,x('event_side'),xp.where(keep,x('before_side'),0))
    want_kind=xp.where(opened,xp.where(repeat,2,1),xp.where(keep,x('before_kind'),0))
    for k,want in (('open',opened),('scored',scored),('close',closed),('after_active',want_now),('after_age',want_age),('close_reason',want_reason),('after_side',want_side),('after_kind',want_kind)):
        bad=bad|note('r12_1779_1',((x(k)!=want)),x(k),want)
    bad=bad|note('r12_1780_1',(xp.where(was,(x('before_age')<0)|(x('before_age')>=100)|(x('before_side')<1)|(x('before_side')>6)|(x('before_kind')<1)|(x('before_kind')>2),(x('before_age')!=0)|(x('before_side')!=0)|(x('before_kind')!=0))))
    bad=bad|note('r12_1781_1',(((x('support_mode')<0)|(x('support_mode')>3))))|note('r12_1781_2',((x('cost')<0)))|note('r12_1781_3',((x('cost')>1)))|note('r12_1781_4',(((x('support_mode')==0)&(x('cost')!=1))))
    desired=xp.where(scored,-xp.asarray(.04,f)*xp.asarray(.02,f)*x('cost'),xp.asarray(0.,f))
    expected=xp.where(desired<0,x('native')+desired,x('native'))
    def exact(a,b):return (a==b)&(xp.signbit(a)==xp.signbit(b))
    bad=bad|note('r12_1785_1',((~exact(x('desired'),desired))),x('desired'),desired)|note('r12_1785_2',((~exact(x('delivered'),expected))),x('delivered'),expected)|note('r12_1785_3',((~exact(reward,expected))),reward,expected)|note('r12_1785_4',((x('delta')!=reward-x('native'))),x('delta'),reward-x('native'))|note('r12_1785_5',((x('delta')>0)))
    for k in R12_CARRY:
        initial=before['r12_'+k]; last=after['r12_'+k]
        if initial.shape!=(8192,) or last.shape!=(8192,) or initial.dtype!=i or last.dtype!=i:raise RuntimeError('R12_CARRY_SCHEMA '+k)
        pre=xp.concatenate((initial[:,None],x('after_'+k)[:,:-1]),axis=1)
        bad=bad|note('r12_1790_1',((x('before_'+k)!=pre)),x('before_'+k),pre)|note('r12_1790_2',((x('after_'+k)[:,-1:]!=last[:,None])),x('after_'+k)[:,-1:],last[:,None])
    return bad

def _ptr_r7_ptr(xp,reward,discount,extras,before,after,arm,note):
    """Validate the composed actual Transition.reward r2, separately from r1."""
    if arm not in ('ctrl','cand'):
        raise RuntimeError('PTR_BATCH_ARM')
    shape=(8192,32);f=xp.float32;i=xp.int32
    if reward.shape!=shape or reward.dtype!=f:
        raise RuntimeError('PTR_REWARD_SCHEMA')
    for k in PTR_INTS+PTR_FLOATS:
        v=extras['ptr_'+k]
        if v.shape!=shape or v.dtype!=(i if k in PTR_INTS else f):
            raise RuntimeError('PTR_FIELD_SCHEMA '+k)
    x=lambda k:extras['ptr_'+k];z=lambda k:extras[k]
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    bad=_ptr_r7_r12(xp,x('base'),discount,extras,before,after,note)
    bad=bad|note('ptr_2690_1',((~exact(x('base'),z('r12_delivered')))),x('base'),z('r12_delivered'))|note('ptr_2690_2',((x('bad')!=0)),x('bad'),0)
    for k in PTR_FLOATS:
        bad=bad|note('ptr_2692_1',(~xp.isfinite(x(k))))
    for k in ('before_active','after_active','open','close','scored','coherent','pre_live','bad'):
        bad=bad|note('ptr_2694_1',(((x(k)!=0)&(x(k)!=1))))
    gravity=xp.stack([x('gx'),x('gy'),x('gz')],axis=-1)
    bad=bad|note('ptr_2696_1',((xp.abs(xp.sum(gravity*gravity,axis=-1)-xp.asarray(1.,f))>xp.asarray(1e-4,f))))|note('ptr_2696_2',(( xp.any(xp.abs(gravity)>xp.asarray(1.00001,f),axis=-1))))
    tilt=xp.degrees(xp.arccos(xp.clip(x('gz'),xp.asarray(-1.,f),xp.asarray(1.,f)))).astype(f)
    risk=xp.square(xp.clip((tilt-xp.asarray(10.,f))/xp.asarray(15.,f),0.,1.)).astype(f)
    bad=bad|note('ptr_2700_1',(~exact(x('tilt'),tilt)),x('tilt'),tilt)|note('ptr_2700_2',(~exact(x('risk'),risk)),x('risk'),risk)
    was=x('before_active')==1;age=x('before_age')+1
    event=z('m463_event')==1;repeat=z('m463_repeat')==1;boundary=z('h4_boundary')==1
    terminal=z('r12_terminal')==1;timeout=z('r12_timeout')==1
    nominal=z('h4_class')==0;motion=z('h4_motion');coherent=x('coherent')==1
    bad=bad|note('ptr_2705_1',((x('pre_step')<0)))|note('ptr_2705_2',(((x('pre_step')>=500)!=(z('h4_refresh')==1))),x('pre_step')>=500,z('h4_refresh')==1)|note('ptr_2705_3',(( (motion<0)|(motion>=6))))|note('ptr_2705_4',((x('support_pre')<0)))|note('ptr_2705_5',((x('support_pre')>3)))
    bad=bad|note('ptr_2707_1',((coherent&((z('h4_changed')==1)|(z('h4_refresh')==1)|(motion!=z('h4_actor_motion'))))))
    bad=bad|note('ptr_2708_1',(xp.where(was,(x('before_age')<0)|(x('before_age')>=100)| (x('before_side')<1)|(x('before_side')>6)|(x('before_kind')<1)| (x('before_kind')>2)|(x('before_motion')<0)|(x('before_motion')>=6), (x('before_age')!=0)|(x('before_side')!=0)|(x('before_kind')!=0)|(x('before_motion')!=0))))
    allow=coherent&(x('pre_live')==1)&~boundary&~terminal&~timeout&~nominal&(x('pre_step')<500)
    same=motion==x('before_motion')
    op=event&allow;scored=was&~event&allow&same&(age<=100)
    keep=scored&(age<100);close=was&~keep
    reason=xp.where(close,xp.where(boundary,2,xp.where(terminal,3,xp.where(timeout,4,
        xp.where(event,1,xp.where(~allow|~same,5,7))))),0)
    wants=dict(open=op,close=close,scored=scored,close_reason=reason,
        after_active=op|keep,after_age=xp.where(keep,age,0),
        after_side=xp.where(op,z('m463_direction')+1,xp.where(keep,x('before_side'),0)),
        after_kind=xp.where(op,xp.where(repeat,2,1),xp.where(keep,x('before_kind'),0)),
        after_motion=xp.where(op,motion,xp.where(keep,x('before_motion'),0)))
    for k,v in wants.items():
        bad=bad|note('ptr_2724_1',((x(k)!=v)),x(k),v)
    for k in PTR_CARRY:
        initial=before['ptr_'+k];last=after['ptr_'+k]
        if initial.shape!=(8192,) or last.shape!=(8192,) or initial.dtype!=i or last.dtype!=i:
            raise RuntimeError('PTR_CARRY_SCHEMA '+k)
        prev=xp.concatenate((initial[:,None],x('after_'+k)[:,:-1]),axis=1)
        bad=bad|note('ptr_2730_1',((x('before_'+k)!=prev)),x('before_'+k),prev)|note('ptr_2730_2',((x('after_'+k)[:,-1:]!=last[:,None])),x('after_'+k)[:,-1:],last[:,None])
    desired=xp.where(scored&(arm=='cand'),-xp.asarray(.04,f)*xp.asarray(.02,f)*risk,xp.asarray(0.,f)).astype(f)
    expected=xp.where(desired<0,x('base')+desired,x('base')).astype(f)
    bad=bad|note('ptr_2733_1',(~exact(x('desired'),desired)),x('desired'),desired)|note('ptr_2733_2',(~exact(x('delivered'),expected)),x('delivered'),expected)|note('ptr_2733_3',(~exact(reward,expected)),reward,expected)
    bad=bad|note('ptr_2734_1',(~exact(x('delta'),(reward-x('base')).astype(f))),x('delta'),(reward-x('base')).astype(f))|note('ptr_2734_2',(~exact( x('total_delta'),(reward-z('r12_native')).astype(f))),x('total_delta'),(reward-z('r12_native')).astype(f))|note('ptr_2734_3',((x('delta')>0)))|note('ptr_2734_4',((x('total_delta')>0)))
    bad=bad|note('ptr_2736_1',((x('support_pre')!=z('m463_support_side'))),x('support_pre'),z('m463_support_side'))
    return bad

def _ptr_r7_actual(xp,data,before,after,before_done,after_done,arm,note):
    """Independent actual Transition observation and cross-row clock/done evidence."""
    shape=(8192,32);f=xp.float32;i=xp.int32
    extras=data.extras['state_extras'];x=lambda k:extras['ptr_'+k];z=lambda k:extras[k]
    bad=_ptr_r7_ptr(xp,data.reward,data.discount,extras,before,after,arm,note)
    command=xp.asarray([[0.,0.,0.],[.2,0.,0.],[.6,0.,0.],[.4,0.,.8],
                        [.4,0.,-.8],[0.,.35,0.]],f)
    vec=lambda k:xp.stack([x(k+'_'+str(j)) for j in range(3)],axis=-1)
    pn,pa,pc,nn,na,nc=(vec(k) for k in PTR_COMMANDS)
    motion=z('h4_motion');terminal=z('r12_terminal')==1;refresh=z('h4_refresh')==1
    changed=xp.any(pn!=nn,axis=-1)
    coherent=xp.all(pa==pn,axis=-1)&xp.all(pc==pn,axis=-1)&xp.all(nn==pn,axis=-1)&(
        xp.all(na==pn,axis=-1))&xp.all(nc==pn,axis=-1)&xp.all(command[xp.clip(motion,0,5)]==pn,axis=-1)&(
        z('h4_actor_motion')==motion)&~refresh&~changed&(x('pre_step')<500)
    bad=bad|note('actual_2753_1',((coherent!=(x('coherent')==1))),coherent,x('coherent')==1)|note('actual_2753_2',((changed!=(z('h4_changed')==1))),changed,z('h4_changed')==1)
    for obs,witness,post in ((data.observation['state'],pa,False),
        (data.observation['privileged_state'],pc,False),
        (data.next_observation['state'],na,True),
        (data.next_observation['privileged_state'],nc,True)):
        if obs.ndim!=3 or obs.shape[:2]!=shape or obs.shape[2]<12 or obs.dtype!=f:
            raise RuntimeError('PTR_ACTUAL_OBS_SCHEMA')
        mismatch=xp.any(obs[:,:,9:12]!=witness,axis=-1)
        # Same OR of three command-coordinate mismatches, preserving terminal exemption.
        for j,label in enumerate(('actual_2761_axis0','actual_2761_axis1','actual_2761_axis2')):
            observed=obs[:,:,9+j];expected=witness[:,:,j]
            differs=observed!=expected
            bad=bad|note(label,differs&~terminal if post else differs,observed,expected)
    # Exact source-clock progression from historical FFE checker. No new reset.
    clock=x('pre_step');nxt=x('after_step')
    for q in (before['step'],after['step']):
        if q.shape!=(8192,) or q.dtype!=i:raise RuntimeError('PTR_SOURCE_CLOCK_SCHEMA')
    prev=xp.concatenate((before['step'][:,None],nxt[:,:-1]),axis=1)
    bad=bad|note('actual_2767_1',((clock!=prev)),clock,prev)|note('actual_2767_2',((clock<0)))|note('actual_2767_3',((clock>500)))|note('actual_2767_4',(( nxt!=xp.where(terminal|refresh,0,clock+1))),nxt,xp.where(terminal|refresh,0,clock+1))|note('actual_2767_5',((nxt[:,-1:]!=after['step'][:,None])),nxt[:,-1:],after['step'][:,None])
    for q in (before_done,after_done):
        if q.shape!=(8192,) or q.dtype!=f:raise RuntimeError('PTR_DONE_SCHEMA')
    prior=xp.concatenate((before_done[:,None],1-data.discount[:,:-1]),axis=1)
    bad=bad|note('actual_2772_1',(((prior!=0)&(prior!=1))))|note('actual_2772_2',(((prior==0)!=(x('pre_live')==1))),prior==0,x('pre_live')==1)|note('actual_2772_3',(( (1-data.discount[:,-1:])!=after_done[:,None])),1-data.discount[:,-1:],after_done[:,None])
    return bad

def ptr_r7_first(xp,mask,n):
    """Fixed-size ascending flattened indices, N sentinel; no full mask transfer."""
    nrows=PTR_R7_N
    flat=xp.broadcast_to(mask,PTR_R7_SHAPE).reshape(-1)
    loc=xp.arange(nrows,dtype=xp.int32)
    indices=[]
    for _ in range(n):
        first=xp.min(xp.where(flat,loc,nrows)).astype(xp.int32)
        indices.append(first)
        flat=flat&(loc!=first)
    return xp.stack(indices)

def ptr_r7_gather(xp,value,indices):
    flat=xp.broadcast_to(xp.asarray(value),PTR_R7_SHAPE).reshape(-1)
    return xp.where(indices<PTR_R7_N,flat[xp.minimum(indices,PTR_R7_N-1)],0).astype(flat.dtype)

def ptr_r7_diagnose(xp,data,before,after,before_done,after_done,arm,finite):
    """Read-only exact diagnostic of the actual pre-SGD transition; no loss/update."""
    counts={}; evidence={}; union=xp.zeros(PTR_R7_SHAPE,dtype=xp.bool_)
    families={k:xp.zeros(PTR_R7_SHAPE,dtype=xp.bool_) for k in ('r12','ptr','actual')}
    def note(label,mask,actual=None,expected=None):
        nonlocal union
        if label not in PTR_R7_PREDICATES:raise RuntimeError('PTR_R7_UNKNOWN_PREDICATE')
        ordinal=counts.get(label,0);counts[label]=ordinal+1
        limit,paired=PTR_R7_PREDICATES[label]
        if ordinal>=limit or paired!=(actual is not None and expected is not None):
            raise RuntimeError('PTR_R7_PREDICATE_SCHEMA')
        rows=xp.broadcast_to(mask,PTR_R7_SHAPE)
        union=union|rows
        family=label.split('_',1)[0];families[family]=families[family]|rows
        idx=ptr_r7_first(xp,rows,2)
        entry={'count':xp.sum(rows,dtype=xp.int32),'indices':idx}
        if paired:
            entry.update(actual=ptr_r7_gather(xp,actual,idx),expected=ptr_r7_gather(xp,expected,idx))
        evidence[label+':'+str(ordinal)]=entry
        return mask
    traced=_ptr_r7_actual(xp,data,before,after,before_done,after_done,arm,note)
    if counts!={k:v[0] for k,v in PTR_R7_PREDICATES.items()}:
        raise RuntimeError('PTR_R7_MANIFEST')
    frozen=ptr_actual_batch_contract(xp,data,before,after,before_done,after_done,arm)
    idx=ptr_r7_first(xp,frozen|union,PTR_R7_SAMPLE)
    extras=data.extras['state_extras']
    witness={k:ptr_r7_gather(xp,extras[k],idx) for k in PTR_R7_WITNESS_FIELDS}
    witness.update(reward=ptr_r7_gather(xp,data.reward,idx),
        discount=ptr_r7_gather(xp,data.discount,idx))
    for key in ('r12_'+k for k in R12_CARRY):
        for name,carry in (('before',before),('after',after)):
            witness[name+'_'+key]=ptr_r7_gather(xp,carry[key][:,None],idx)
    for key in (*('ptr_'+k for k in PTR_CARRY),'step'):
        for name,carry in (('before',before),('after',after)):
            witness[name+'_'+key]=ptr_r7_gather(xp,carry[key][:,None],idx)
    for name,done in (('before_done',before_done),('after_done',after_done)):
        witness[name]=ptr_r7_gather(xp,done[:,None],idx)
    for name,obs in zip(PTR_R7_OBS,(data.observation['state'],data.observation['privileged_state'],
        data.next_observation['state'],data.next_observation['privileged_state'])):
        for j in range(3):witness['obs_'+name+'_'+str(j)]=ptr_r7_gather(xp,obs[:,:,9+j],idx)
    if set(finite)!=set(PTR_R7_FINITE):raise RuntimeError('PTR_R7_FINITE_SCHEMA')
    return dict(predicates=evidence,witness=witness,indices=idx,
        family_counts={k:xp.sum(v,dtype=xp.int32) for k,v in families.items()},
        frozen_count=xp.sum(frozen,dtype=xp.int32),traced_count=xp.sum(traced,dtype=xp.int32),
        union_count=xp.sum(union,dtype=xp.int32),
        mismatch_count=xp.sum((frozen!=traced)|(frozen!=union),dtype=xp.int32),
        finite=finite)

def make_ptr_r7_diagnostic_held_source(raw):
    """Generate a one-rollout, zero-update variant, still unconditionally HELD.
    Return inverse material so exact historical generated source can be recovered.
    """
    base,original=make_r12_ptr_held_source(raw,'ctrl')
    def section(a,b):
        if base.count(a)!=1 or base.count(b)!=1 or base.index(a)>=base.index(b):
            raise RuntimeError('PTR_R7_GENERATOR_ANCHOR')
        return base[base.index(a):base.index(b)]
    # Remove gradient/SGD definitions completely, retaining optimizer.init for restore.
    remove=section('  gradient_update_fn = gradients.gradient_update_fn(','  def training_step(')
    # Keep the exact rollout collection / RNG / Transition reshape; replace all following training.
    tail=section('    from m463_instrument_brax import r12_batch_contract,r12_reduce\n',
                 '  if (num_training_steps_per_epoch != 20 or num_evals != 2')
    rest=base[base.index("  if not eval_env:\n",base.index("  h4x_audit_fn('initial',")):]
    diagnostic="""    from m463_instrument_brax import ptr_r7_diagnose
    finite=lambda tree: functools.reduce(lambda a,b:a & jnp.all(jnp.isfinite(b)),
        jax.tree_util.tree_leaves(tree),jnp.asarray(True))
    return ptr_r7_diagnose(jnp,data,{**r12_before,**ptr_before},state.info,
        ptr_before_done,state.done,'ctrl',dict(transition=finite(data),
        training_state=finite(training_state),pre_environment=pre_environment_finite,
        post_environment=finite(state)))

  diagnostic_step=jax.pmap(training_step,axis_name=_PMAP_AXIS_NAME,in_axes=(0,None))

"""
    final="""  epoch_key, local_key = jax.random.split(local_key)
  epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
  h4x_audit_fn('epoch', keys=epoch_keys, local_key=local_key,
                training_state=training_state, env_state=env_state)
  diagnostic=diagnostic_step(_strip_weak_type((training_state,env_state,epoch_keys)),None)
  diagnostic=jax.device_get(_unpmap(diagnostic))
  h4x_audit_fn('ptr_r7_diagnostic', evidence=diagnostic,
                training_state=training_state, collected=262144,
                optimizer_updates=0, normalizer_updates=0)
  raise RuntimeError('PTR_R7_DIAGNOSTIC_TERMINAL_HOLD')
"""
    before='    training_state, state, key = carry\n'
    edits=((remove,''),(tail,diagnostic),(rest,final),
        (before,before+'    pre_environment_finite=h4x_dynamic_finite(state)\n'))
    # Empty replacement is reversed by an exact unique next-function anchor.
    s=h4c_once(base,remove+'  def training_step(', '  def training_step(')
    for a,b in edits[1:]:s=h4c_once(s,a,b)
    back=s
    for a,b in reversed(edits[1:]):back=h4c_once(back,b,a)
    back=h4c_once(back,'  def training_step(',remove+'  def training_step(')
    if back!=base or s.count("  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n")!=1:
        raise RuntimeError('PTR_R7_GENERATOR_REVERSE_OR_HOLD')
    if any(k in s for k in ('gradient_update_fn(', 'running_statistics.update(', 'evaluator.run_evaluation(', 'm470_state_checkpoint_fn(current_step')):
        raise RuntimeError('PTR_R7_FORBIDDEN_GENERATED_PATH')
    compile(s,'<PTR R7 diagnostic held generated>','exec')
    return s,original

# H4M29_R7_DIAGNOSTIC_INSTRUMENT_END
# H4M29_PTR_HELD_INSTRUMENT_END

# H4M29_R12_AUTO_RESET_HELD_BEGIN
# Distinct contract: old V1 and DIAG-V2 functions/generators remain byte-identical.
def ptr_r12_autoreset_masks(xp,prior,native_pre_live,boundary):
    """Pinned AutoReset clears done before native step; prior done implies boundary."""
    if prior.shape!=native_pre_live.shape or prior.shape!=boundary.shape:
        raise RuntimeError('PTR_R12_RESET_SHAPE')
    if prior.dtype!=xp.float32 or native_pre_live.dtype!=xp.int32 or boundary.dtype!=xp.int32:
        raise RuntimeError('PTR_R12_RESET_DTYPE')
    live_bad=native_pre_live!=1
    reset_bad=((boundary!=0)&(boundary!=1))|((prior==1)&(boundary!=1))
    return live_bad,reset_bad

def ptr_r12_actual_batch_contract(xp,data,before,after,before_done,after_done,arm):
    """Independent actual Transition observation and cross-row clock/done evidence."""
    shape=(8192,32);f=xp.float32;i=xp.int32
    extras=data.extras['state_extras'];x=lambda k:extras['ptr_'+k];z=lambda k:extras[k]
    bad=ptr_batch_contract(xp,data.reward,data.discount,extras,before,after,arm)
    command=xp.asarray([[0.,0.,0.],[.2,0.,0.],[.6,0.,0.],[.4,0.,.8],
                        [.4,0.,-.8],[0.,.35,0.]],f)
    vec=lambda k:xp.stack([x(k+'_'+str(j)) for j in range(3)],axis=-1)
    pn,pa,pc,nn,na,nc=(vec(k) for k in PTR_COMMANDS)
    motion=z('h4_motion');terminal=z('r12_terminal')==1;refresh=z('h4_refresh')==1
    changed=xp.any(pn!=nn,axis=-1)
    coherent=xp.all(pa==pn,axis=-1)&xp.all(pc==pn,axis=-1)&xp.all(nn==pn,axis=-1)&(
        xp.all(na==pn,axis=-1))&xp.all(nc==pn,axis=-1)&xp.all(command[xp.clip(motion,0,5)]==pn,axis=-1)&(
        z('h4_actor_motion')==motion)&~refresh&~changed&(x('pre_step')<500)
    bad=bad|(coherent!=(x('coherent')==1))|(changed!=(z('h4_changed')==1))
    for obs,witness,post in ((data.observation['state'],pa,False),
        (data.observation['privileged_state'],pc,False),
        (data.next_observation['state'],na,True),
        (data.next_observation['privileged_state'],nc,True)):
        if obs.ndim!=3 or obs.shape[:2]!=shape or obs.shape[2]<12 or obs.dtype!=f:
            raise RuntimeError('PTR_ACTUAL_OBS_SCHEMA')
        mismatch=xp.any(obs[:,:,9:12]!=witness,axis=-1)
        bad=bad|(mismatch&~terminal if post else mismatch)
    # Exact source-clock progression from historical FFE checker. No new reset.
    clock=x('pre_step');nxt=x('after_step')
    for q in (before['step'],after['step']):
        if q.shape!=(8192,) or q.dtype!=i:raise RuntimeError('PTR_SOURCE_CLOCK_SCHEMA')
    prev=xp.concatenate((before['step'][:,None],nxt[:,:-1]),axis=1)
    bad=bad|(clock!=prev)|(clock<0)|(clock>500)|(
        nxt!=xp.where(terminal|refresh,0,clock+1))|(nxt[:,-1:]!=after['step'][:,None])
    for q in (before_done,after_done):
        if q.shape!=(8192,) or q.dtype!=f:raise RuntimeError('PTR_DONE_SCHEMA')
    prior=xp.concatenate((before_done[:,None],1-data.discount[:,:-1]),axis=1)
    live_bad,reset_bad=ptr_r12_autoreset_masks(xp,prior,x('pre_live'),z('h4_boundary'))
    bad=bad|((prior!=0)&(prior!=1))|live_bad|reset_bad|(
        (1-data.discount[:,-1:])!=after_done[:,None])
    return bad

def _ptr_r12_actual(xp,data,before,after,before_done,after_done,arm,note):
    """Independent actual Transition observation and cross-row clock/done evidence."""
    shape=(8192,32);f=xp.float32;i=xp.int32
    extras=data.extras['state_extras'];x=lambda k:extras['ptr_'+k];z=lambda k:extras[k]
    bad=_ptr_r7_ptr(xp,data.reward,data.discount,extras,before,after,arm,note)
    command=xp.asarray([[0.,0.,0.],[.2,0.,0.],[.6,0.,0.],[.4,0.,.8],
                        [.4,0.,-.8],[0.,.35,0.]],f)
    vec=lambda k:xp.stack([x(k+'_'+str(j)) for j in range(3)],axis=-1)
    pn,pa,pc,nn,na,nc=(vec(k) for k in PTR_COMMANDS)
    motion=z('h4_motion');terminal=z('r12_terminal')==1;refresh=z('h4_refresh')==1
    changed=xp.any(pn!=nn,axis=-1)
    coherent=xp.all(pa==pn,axis=-1)&xp.all(pc==pn,axis=-1)&xp.all(nn==pn,axis=-1)&(
        xp.all(na==pn,axis=-1))&xp.all(nc==pn,axis=-1)&xp.all(command[xp.clip(motion,0,5)]==pn,axis=-1)&(
        z('h4_actor_motion')==motion)&~refresh&~changed&(x('pre_step')<500)
    bad=bad|note('actual_2753_1',((coherent!=(x('coherent')==1))),coherent,x('coherent')==1)|note('actual_2753_2',((changed!=(z('h4_changed')==1))),changed,z('h4_changed')==1)
    for obs,witness,post in ((data.observation['state'],pa,False),
        (data.observation['privileged_state'],pc,False),
        (data.next_observation['state'],na,True),
        (data.next_observation['privileged_state'],nc,True)):
        if obs.ndim!=3 or obs.shape[:2]!=shape or obs.shape[2]<12 or obs.dtype!=f:
            raise RuntimeError('PTR_ACTUAL_OBS_SCHEMA')
        mismatch=xp.any(obs[:,:,9:12]!=witness,axis=-1)
        # Same OR of three command-coordinate mismatches, preserving terminal exemption.
        for j,label in enumerate(('actual_2761_axis0','actual_2761_axis1','actual_2761_axis2')):
            observed=obs[:,:,9+j];expected=witness[:,:,j]
            differs=observed!=expected
            bad=bad|note(label,differs&~terminal if post else differs,observed,expected)
    # Exact source-clock progression from historical FFE checker. No new reset.
    clock=x('pre_step');nxt=x('after_step')
    for q in (before['step'],after['step']):
        if q.shape!=(8192,) or q.dtype!=i:raise RuntimeError('PTR_SOURCE_CLOCK_SCHEMA')
    prev=xp.concatenate((before['step'][:,None],nxt[:,:-1]),axis=1)
    bad=bad|note('actual_2767_1',((clock!=prev)),clock,prev)|note('actual_2767_2',((clock<0)))|note('actual_2767_3',((clock>500)))|note('actual_2767_4',(( nxt!=xp.where(terminal|refresh,0,clock+1))),nxt,xp.where(terminal|refresh,0,clock+1))|note('actual_2767_5',((nxt[:,-1:]!=after['step'][:,None])),nxt[:,-1:],after['step'][:,None])
    for q in (before_done,after_done):
        if q.shape!=(8192,) or q.dtype!=f:raise RuntimeError('PTR_DONE_SCHEMA')
    prior=xp.concatenate((before_done[:,None],1-data.discount[:,:-1]),axis=1)
    live_bad,reset_bad=ptr_r12_autoreset_masks(xp,prior,x('pre_live'),z('h4_boundary'))
    bad=bad|note('actual_2772_1',((prior!=0)&(prior!=1)))|note('actual_2772_2',live_bad,x('pre_live')==1,xp.ones_like(live_bad))|note('actual_r12_reset_edge',reset_bad)|note('actual_2772_3',((1-data.discount[:,-1:])!=after_done[:,None]),1-data.discount[:,-1:],after_done[:,None])
    return bad

# New traced predicate namespace is distinct; historical 68/162 contract stays frozen.
PTR_R12_PREDICATES=dict(PTR_R7_PREDICATES,actual_r12_reset_edge=(1,False))

def make_r12_ptr_ctrl_v2_held_source(raw):
    """Generate only a held CTRL variant, using the same loss/optimizer/rollout."""
    base,original=make_r12_ptr_held_source(raw,'ctrl')
    a='ptr_actual_batch_contract'
    b='ptr_r12_actual_batch_contract'
    if base.count(a)!=2 or b in base:
        raise RuntimeError('PTR_R12_GENERATOR_ANCHOR')
    result=base.replace(a,b)
    if result.replace(b,a)!=base or result.count("  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n")!=1:
        raise RuntimeError('PTR_R12_GENERATOR_REVERSE_OR_HOLD')
    return result,original

# H4M29_R12_CTRL_GENERATOR_PIN_BEGIN
PTR_R12_HELD_GENERATED_SHA='5da8c9647db8565b7a35619bf552810df0121a8b1e33f35909d33c1afe5c09f0'
PTR_R12_GUARDED_GENERATED_SHA='e1f447083a9fed0b2ae1b55109f347ecd426d5c82652c123475c147041dfe484'

def make_r12_ptr_ctrl_v2_guarded_source(raw):
    """Prospective guarded generated code; trainer guard remains unconditional HOLD."""
    import hashlib
    held,original=make_r12_ptr_ctrl_v2_held_source(raw)
    hold="  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n"
    guard=("  from m463_push_ppo_train import ptr_r12_ctrl_generated_guard\n"
           "  ptr_r12_ctrl_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, "
           "'ctrl', r12_abort_fn, h4_chunk_fn)\n")
    old,oldpin=make_r12_ptr_integrated_source(raw,'ctrl')
    result=h4c_once(held,hold,guard)
    if (h4c_once(result,guard,hold)!=held or original!=oldpin or
        result.replace('ptr_r12_ctrl_generated_guard','ptr_generated_guard').replace(
            'ptr_r12_actual_batch_contract','ptr_actual_batch_contract')!=old or
        hashlib.sha256(held.encode()).hexdigest()!=PTR_R12_HELD_GENERATED_SHA or
        hashlib.sha256(result.encode()).hexdigest()!=PTR_R12_GUARDED_GENERATED_SHA or
        hashlib.sha256(old.encode()).hexdigest()!=
        'c5cd4894838c9433b1049bb653f4df8d72263710e3ef37accb8b4054ecf5d120'):
        raise RuntimeError('PTR_R12_GENERATED_PIN')
    compile(held,'<PTR R12 CTRL V2 held>','exec')
    compile(result,'<PTR R12 CTRL V2 prospective>','exec')
    return result,original

def ptr_r12_compare_masks(xp,data,before,after,before_done,after_done):
    """Focused host-only equivalence witness, not historical report schema."""
    counts={};union=xp.zeros(PTR_R7_SHAPE,dtype=xp.bool_)
    def note(label,mask,actual=None,expected=None):
        nonlocal union
        if label not in PTR_R12_PREDICATES:raise RuntimeError('PTR_R12_UNKNOWN_PREDICATE')
        ordinal=counts.get(label,0);counts[label]=ordinal+1
        limit,paired=PTR_R12_PREDICATES[label]
        if ordinal>=limit or paired!=(actual is not None and expected is not None):
            raise RuntimeError('PTR_R12_PREDICATE_SCHEMA')
        union=union|xp.broadcast_to(mask,PTR_R7_SHAPE)
        return mask
    traced=_ptr_r12_actual(xp,data,before,after,before_done,after_done,'ctrl',note)
    if counts!={k:v[0] for k,v in PTR_R12_PREDICATES.items()}:
        raise RuntimeError('PTR_R12_MANIFEST')
    actual=ptr_r12_actual_batch_contract(xp,data,before,after,before_done,after_done,'ctrl')
    return actual,traced,union
# H4M29_R12_CTRL_GENERATOR_PIN_END
# H4M29_R12_AUTO_RESET_HELD_END

# H4M29_R18_RED_GENERATOR_BEGIN
PTR_R12_RED_CTRL_HELD_GENERATED_SHA='ac6fe6dc56fa9dc875c862e72590f7a0b935781739a9d2ca3c112d4141227bac'

def make_r12_ptr_red_ctrl_held_source(raw):
    """Source-only projection from repaired R15 CTRL; execution held."""
    import hashlib
    base,original=make_r12_ptr_ctrl_v2_held_source(raw)
    a="  raise RuntimeError('R12_GENERATED_EXECUTION_HOLD')\n"
    b="  raise RuntimeError('PTR_R12_RED_GENERATED_EXECUTION_HOLD')\n"
    if (hashlib.sha256(base.encode()).hexdigest()!=PTR_R12_HELD_GENERATED_SHA
            or base.count(a)!=1 or b in base):
        raise RuntimeError('PTR_R12_RED_GENERATOR_BASE')
    result=h4c_once(base,a,b)
    if (h4c_once(result,b,a)!=base or
            hashlib.sha256(result.encode()).hexdigest()!=PTR_R12_RED_CTRL_HELD_GENERATED_SHA):
        raise RuntimeError('PTR_R12_RED_GENERATOR_PIN')
    compile(result,'<PTR R12 RED CTRL held>','exec')
    return result,original
# H4M29_R18_RED_GENERATOR_END

# H4M29_R18B_RED_GENERATOR_BEGIN
PTR_R12_RED_CTRL_GUARDED_GENERATED_SHA='9ba23fe8bb1378d83632d803b5ea2ec4059989f8138d6ea2423b2a9aa0ccf4c6'

def make_r12_ptr_red_ctrl_guarded_source(raw):
    """Prospective guarded CTRL-only variant; trainer admission remains HELD."""
    import hashlib
    held,original=make_r12_ptr_red_ctrl_held_source(raw)
    hold="  raise RuntimeError('PTR_R12_RED_GENERATED_EXECUTION_HOLD')\n"
    guard=("  from m463_push_ppo_train import ptr_r12_red_generated_guard\n"
           "  ptr_r12_red_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, "
           "'ctrl', r12_abort_fn, h4_chunk_fn)\n")
    result=h4c_once(held,hold,guard)
    historical,original2=make_r12_ptr_ctrl_v2_guarded_source(raw)
    if (h4c_once(result,guard,hold)!=held or original!=original2 or
            result.replace('ptr_r12_red_generated_guard','ptr_r12_ctrl_generated_guard')!=historical or
            hashlib.sha256(result.encode()).hexdigest()!=PTR_R12_RED_CTRL_GUARDED_GENERATED_SHA):
        raise RuntimeError('PTR_R12_RED_GUARDED_PIN')
    compile(result,'<PTR R12 RED CTRL guarded>','exec')
    return result,original
# H4M29_R18B_RED_GENERATOR_END

# H4M30_PTR_CLEAR_HELD_INSTRUMENT_BEGIN
# New checker; do not modify historical PTR-V1 contracts or readers.
PTR_CLEAR_FLOATS = ('left_x','left_y','left_z','right_x','right_y','right_z',
                    'distance','risk','desired','delivered','delta','total_delta')
PTR_CLEAR_FIELDS = tuple('ptr_clear_'+k for k in PTR_CLEAR_FLOATS)


def ptr_clear_actual_batch_contract(xp, data, before, after, before_done, after_done):
    f = xp.float32
    shape = (8192,32)
    extras = data.extras['state_extras']
    actual = data.reward
    if actual.shape != shape or actual.dtype != f:
        raise RuntimeError('PTR_CLEAR_REWARD_SCHEMA')
    for name in PTR_CLEAR_FIELDS:
        value = extras[name]
        if value.shape != shape or value.dtype != f:
            raise RuntimeError('PTR_CLEAR_FIELD_SCHEMA '+name)
    # Replay unchanged legacy CTRL latch, observation, source clock and R12 reward.
    # Its reward is the intermediate base, NOT the delivered clearance reward.
    base = extras['ptr_base']
    legacy = data._replace(reward=base)
    bad = ptr_r12_actual_batch_contract(xp, legacy, before, after, before_done, after_done, 'ctrl')
    x = lambda k: extras['ptr_clear_'+k]
    exact = lambda a,b: (a==b)&(xp.signbit(a)==xp.signbit(b))
    for name in PTR_CLEAR_FLOATS:
        bad = bad | ~xp.isfinite(x(name))
    dx,dy,dz = (x('left_'+k)-x('right_'+k) for k in ('x','y','z'))
    distance = xp.sqrt(dx*dx+dy*dy+dz*dz).astype(f)
    risk = xp.maximum(xp.asarray(0.,f),xp.asarray(1.,f)-distance/xp.asarray(.18,f)).astype(f)
    delta = (actual-base).astype(f)
    total = (actual-extras['r12_native']).astype(f)
    bad = bad | ~exact(x('distance'),distance) | ~exact(x('risk'),risk) | ~xp.isfinite(distance) | ~xp.isfinite(risk)
    recorded_desired = xp.where(extras['ptr_scored']==1,-xp.asarray(.04,f)*xp.asarray(.02,f)*x('risk'),xp.asarray(0.,f)).astype(f)
    recorded_delivered = xp.where(recorded_desired<0,base+recorded_desired,base).astype(f)
    bad = bad | (x('risk')<0) | (x('risk')>1) | (x('distance')<0) | ~xp.isfinite(actual)
    bad = bad | ~exact(x('desired'),recorded_desired) | ~exact(x('delivered'),recorded_delivered) | ~exact(actual,recorded_delivered)
    bad = bad | ~exact(x('delta'),delta) | ~exact(x('total_delta'),total) | (delta>0) | (total>0)
    return bad


def ptr_clear_reduce(xp, reward, extras, bad, valid):
    # Preserve the existing scalar ledger meaning for the NEW reward, never count
    # historical tilt risk or an uncommitted transition as clearance consumption.
    view = dict(extras)
    for name in ('risk','desired','delivered','delta','total_delta'):
        view['ptr_'+name] = extras['ptr_clear_'+name]
    return ptr_reduce(xp, reward, view, bad, valid)

# Separate generator projection; the existing RED CTRL generator is the exact
# frozen base. No change to historical generator or its expected SHA.
def make_ptr_clear_held_source(raw):
    base, original = make_r12_ptr_red_ctrl_held_source(raw)
    fmt = lambda fields: "extra_fields=('truncation', " + ', '.join(repr(k) for k in fields) + '),'
    old_fields = EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS
    old_call = "    r12_bad=ptr_r12_actual_batch_contract(jnp,data,{**r12_before,**ptr_before},state.info,ptr_before_done,state.done,'ctrl')\n"
    new_call = "    r12_bad=ptr_clear_actual_batch_contract(jnp,data,{**r12_before,**ptr_before},state.info,ptr_before_done,state.done)\n"
    hold = "  raise RuntimeError('PTR_R12_RED_GENERATED_EXECUTION_HOLD')\n"
    new_hold = "  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n"
    # Keep 5-rollout scan for the first three chunks of each epoch;
    # compile a 4-rollout scan for the fourth chunk of each epoch. Static pmap argument is not a traced value.
    old_chunk = '  def h4_chunk(training_state, state, key):\n'
    new_chunk = '  def h4_chunk(training_state, state, key, chunk_rollouts):\n'
    old_scan = '        r12_scan, ((training_state,state,key),jnp.asarray(False)),(),length=5)\n'
    new_scan = '        r12_scan, ((training_state,state,key),jnp.asarray(False)),(),length=chunk_rollouts)\n'
    old_pmap = '  h4_chunk = jax.pmap(h4_chunk, axis_name=_PMAP_AXIS_NAME)\n'
    new_pmap = '  h4_chunk = jax.pmap(h4_chunk, axis_name=_PMAP_AXIS_NAME, static_broadcasted_argnums=(3,))\n'
    old_loop = '    for idx in range(4):\n'
    new_loop = '    for idx,chunk_rollouts in enumerate((5,5,5,4)):\n'
    old_invoke = '      carry, metrics = h4_chunk(*carry)\n'
    new_invoke = '      carry, metrics = h4_chunk(*carry,chunk_rollouts)\n'
    # For the legacy per-rollout metrics, the epoch mean must remain weighted
    # by actual rollouts (5,5,5,4), not by the number of chunks. Compact R12/PTR
    # count/sum metrics are separately checked at each host chunk boundary.
    old_epoch = '    metrics = jax.tree_util.tree_map(lambda *xs: jnp.mean(jnp.stack(xs)), *chunks)\n'
    new_epoch = ('    metrics = jax.tree_util.tree_map(lambda *xs: '
                 'jnp.sum(jnp.stack(xs)*jnp.asarray((5,5,5,4),dtype=jnp.float32))/19., *chunks)\n')
    edits = (
        (hold,new_hold), (fmt(old_fields),fmt(old_fields+PTR_CLEAR_FIELDS)),
        ('from m463_instrument_brax import ptr_r12_actual_batch_contract,ptr_reduce',
         'from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce'),
        (old_call,new_call),
        ('coverage.update(ptr_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('num_timesteps != 5242880 or num_evals != 2', 'num_timesteps != 9961472 or num_evals != 3'),
        ('num_training_steps_per_epoch != 20 or num_evals != 2', 'num_training_steps_per_epoch != 19 or num_evals != 3'),
        ('or num_training_steps_per_epoch != 20 or num_resets_per_eval != 1',
         'or num_training_steps_per_epoch != 19 or num_resets_per_eval != 1'),
        ('total_steps != 20971520', 'total_steps != 25690112'),
        (old_chunk,new_chunk),(old_scan,new_scan),(old_pmap,new_pmap),
        (old_loop,new_loop),(old_invoke,new_invoke),(old_epoch,new_epoch),
    )
    result = base
    for a,b in edits:
        result = h4c_once(result,a,b)
    a = 'or num_resets_per_eval != 1 or num_timesteps != 5242880'
    b = 'or num_resets_per_eval != 1 or num_timesteps != 9961472'
    if result.count(a) != 1 or b in result:
        raise RuntimeError('PTR_CLEAR_GENERATOR_BUDGET_ANCHOR')
    result = result.replace(a,b,1)
    back = result.replace(b,a,1)
    for a,b in reversed(edits):
        back = back.replace(b,a)
    if back != base or result.count(new_hold)!=1 or 'num_timesteps != 5242880' in result:
        raise RuntimeError('PTR_CLEAR_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR held generated>','exec')
    return result, original
# H4M30_PTR_CLEAR_HELD_INSTRUMENT_END

# H4M31_PTR_CLEAR_LAT_HELD_INSTRUMENT_BEGIN
PTR_LAT_FLOATS = ('qw','qx','qy','qz','separation','risk','desired',
                  'base','delivered','delta','total_delta')
PTR_LAT_FIELDS = tuple('ptr_lat_'+k for k in PTR_LAT_FLOATS)


def ptr_clear_lat_actual_batch_contract(xp,data,before,after,before_done,after_done):
    f=xp.float32
    shape=(8192,32)
    extras=data.extras['state_extras']
    actual=data.reward
    if actual.shape!=shape or actual.dtype!=f:
        raise RuntimeError('PTR_LAT_REWARD_SCHEMA')
    for name in PTR_LAT_FIELDS:
        if extras[name].shape!=shape or extras[name].dtype!=f:
            raise RuntimeError('PTR_LAT_FIELD_SCHEMA '+name)
    x=lambda k:extras['ptr_lat_'+k]
    c=lambda k:extras['ptr_clear_'+k]
    base=c('delivered')
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    for name in PTR_LAT_FLOATS:
        bad=bad|~xp.isfinite(x(name))
    qw,qx,qy,qz=(x(k) for k in ('qw','qx','qy','qz'))
    one,two,zero=xp.asarray(1.,f),xp.asarray(2.,f),xp.asarray(0.,f)
    yaw=xp.arctan2(two*(qw*qz+qx*qy),one-two*(qy*qy+qz*qz))
    dx,dy=(c('left_'+k)-c('right_'+k) for k in ('x','y'))
    sep=(-xp.sin(yaw)*dx+xp.cos(yaw)*dy).astype(f)
    risk=xp.clip(one-sep/xp.asarray(.15,f),zero,one).astype(f)
    desired=xp.where(extras['ptr_scored']==1,-xp.asarray(.02,f)*xp.asarray(.02,f)*risk,zero).astype(f)
    delivered=xp.where(desired<0,base+desired,base).astype(f)
    delta=(actual-base).astype(f)
    total=(actual-extras['r12_native']).astype(f)
    bad=bad|(~xp.isfinite(yaw))|(~xp.isfinite(actual))|(~xp.isfinite(sep))|(~xp.isfinite(risk))
    bad=bad|(xp.abs(qw*qw+qx*qx+qy*qy+qz*qz-one)>=xp.asarray(.001,f))
    for key,value in (('separation',sep),('risk',risk),('desired',desired),
                      ('base',base),('delivered',delivered),('delta',delta),('total_delta',total)):
        bad=bad|~exact(x(key),value)
    return bad|~exact(actual,delivered)|(delta>0)|(total>0)


def ptr_clear_lat_reduce(xp,reward,extras,bad,valid):
    # Keep historical CLEAR ledger as CLEAR-only; LAT has its own committed counts.
    clear=extras['ptr_clear_delivered']
    out=ptr_clear_reduce(xp,clear,extras,bad,valid)
    x=lambda k:extras['ptr_lat_'+k]
    count=lambda v:xp.sum(v.astype(xp.float32))
    consume=(x('delta')<0)&valid
    out.update(ptr_lat_scored=count(extras['ptr_scored']==1),
        ptr_lat_nonzero_desired=count(x('desired')<0),
        ptr_lat_nonzero_consumed=count(consume),
        ptr_lat_nominal_nonzero=count(consume&(extras['h4_class']==0)),
        ptr_lat_consumed_delta=xp.where(valid,xp.sum(reward-clear),0.),
        ptr_lat_consumed_total_delta=xp.where(valid,xp.sum(reward-extras['r12_native']),0.),
        ptr_lat_desired_sum=xp.sum(x('desired')),
        ptr_lat_delivered_sum=xp.sum(reward))
    for motion in range(6):
        for kind in (1,2):
            out[f'ptr_lat_consumed_motion_{motion}_kind_{kind}']=count(
                consume&(extras['ptr_before_motion']==motion)&(extras['ptr_before_kind']==kind))
    return out


def make_ptr_clear_lat_held_source(raw):
    base,original=make_ptr_clear_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS+PTR_CLEAR_FIELDS
    old_hold="  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n"
    new_hold="  raise RuntimeError('PTR_CLEAR_LAT_GENERATED_EXECUTION_HOLD')\n"
    edits=((old_hold,new_hold),(fmt(fields),fmt(fields+PTR_LAT_FIELDS)),
        ('from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce',
         'from m463_instrument_brax import ptr_clear_lat_actual_batch_contract,ptr_clear_lat_reduce'),
        ('r12_bad=ptr_clear_actual_batch_contract(jnp,data,','r12_bad=ptr_clear_lat_actual_batch_contract(jnp,data,'),
        ('coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_lat_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('m470_resume_expected_steps != 15728640','m470_resume_expected_steps != 25690112'),
        ("_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'",
         "_m470_sha(m470_raw).hexdigest() != '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'"),
        ('total_steps != 25690112','total_steps != 35651584'))
    result=base
    for a,b in edits:result=h4c_once(result,a,b)
    back=result
    for a,b in reversed(edits):back=h4c_once(back,b,a)
    if back!=base or result.count(new_hold)!=1:
        raise RuntimeError('PTR_CLEAR_LAT_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR LAT held generated>','exec')
    return result,original
# H4M31_PTR_CLEAR_LAT_HELD_INSTRUMENT_END

# H4M32_PTR_CLEAR_STAND_LAT_HELD_INSTRUMENT_BEGIN
def ptr_clear_stand_lat_actual_batch_contract(xp,data,before,after,before_done,after_done):
    f=xp.float32
    shape=(8192,32)
    extras=data.extras['state_extras']
    actual=data.reward
    if actual.shape!=shape or actual.dtype!=f:
        raise RuntimeError('PTR_LAT_REWARD_SCHEMA')
    for name in PTR_LAT_FIELDS:
        if extras[name].shape!=shape or extras[name].dtype!=f:
            raise RuntimeError('PTR_LAT_FIELD_SCHEMA '+name)
    x=lambda k:extras['ptr_lat_'+k]
    c=lambda k:extras['ptr_clear_'+k]
    base=c('delivered')
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    for name in PTR_LAT_FLOATS:
        bad=bad|~xp.isfinite(x(name))
    qw,qx,qy,qz=(x(k) for k in ('qw','qx','qy','qz'))
    one,two,zero=xp.asarray(1.,f),xp.asarray(2.,f),xp.asarray(0.,f)
    yaw=xp.arctan2(two*(qw*qz+qx*qy),one-two*(qy*qy+qz*qz))
    dx,dy=(c('left_'+k)-c('right_'+k) for k in ('x','y'))
    sep=(-xp.sin(yaw)*dx+xp.cos(yaw)*dy).astype(f)
    risk=xp.clip(one-sep/xp.asarray(.15,f),zero,one).astype(f)
    stand=(extras['ptr_scored']==1)&(extras['h4_motion']==0)&(extras['h4_actor_motion']==0)&(extras['ptr_before_motion']==0)
    desired=xp.where(stand,-xp.asarray(.02,f)*xp.asarray(.02,f)*risk,zero).astype(f)
    delivered=xp.where(desired<0,base+desired,base).astype(f)
    delta=(actual-base).astype(f)
    total=(actual-extras['r12_native']).astype(f)
    bad=bad|(~xp.isfinite(yaw))|(~xp.isfinite(actual))|(~xp.isfinite(sep))|(~xp.isfinite(risk))
    bad=bad|(xp.abs(qw*qw+qx*qx+qy*qy+qz*qz-one)>=xp.asarray(.001,f))
    for key,value in (('separation',sep),('risk',risk),('desired',desired),
                      ('base',base),('delivered',delivered),('delta',delta),('total_delta',total)):
        bad=bad|~exact(x(key),value)
    return bad|~exact(actual,delivered)|(delta>0)|(total>0)


def ptr_clear_stand_lat_reduce(xp,reward,extras,bad,valid):
    # Keep historical CLEAR ledger as CLEAR-only; LAT has its own committed counts.
    clear=extras['ptr_clear_delivered']
    out=ptr_clear_reduce(xp,clear,extras,bad,valid)
    x=lambda k:extras['ptr_lat_'+k]
    count=lambda v:xp.sum(v.astype(xp.float32))
    consume=(x('delta')<0)&valid
    out.update(ptr_lat_scored=count((extras['ptr_scored']==1)&(extras['h4_motion']==0)&(extras['h4_actor_motion']==0)&(extras['ptr_before_motion']==0)),
        ptr_lat_nonzero_desired=count(x('desired')<0),
        ptr_lat_nonzero_consumed=count(consume),
        ptr_lat_nominal_nonzero=count(consume&(extras['h4_class']==0)),
        ptr_lat_consumed_delta=xp.where(valid,xp.sum(reward-clear),0.),
        ptr_lat_consumed_total_delta=xp.where(valid,xp.sum(reward-extras['r12_native']),0.),
        ptr_lat_desired_sum=xp.sum(x('desired')),
        ptr_lat_delivered_sum=xp.sum(reward))
    for motion in range(6):
        for kind in (1,2):
            out[f'ptr_lat_consumed_motion_{motion}_kind_{kind}']=count(
                consume&(extras['ptr_before_motion']==motion)&(extras['ptr_before_kind']==kind))
    return out


def make_ptr_clear_stand_lat_held_source(raw):
    base,original=make_ptr_clear_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS+PTR_CLEAR_FIELDS
    old_hold="  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n"
    new_hold="  raise RuntimeError('PTR_CLEAR_STAND_LAT_GENERATED_EXECUTION_HOLD')\n"
    edits=((old_hold,new_hold),(fmt(fields),fmt(fields+PTR_LAT_FIELDS)),
        ('from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce',
         'from m463_instrument_brax import ptr_clear_stand_lat_actual_batch_contract,ptr_clear_stand_lat_reduce'),
        ('r12_bad=ptr_clear_actual_batch_contract(jnp,data,','r12_bad=ptr_clear_stand_lat_actual_batch_contract(jnp,data,'),
        ('coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_stand_lat_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('m470_resume_expected_steps != 15728640','m470_resume_expected_steps != 25690112'),
        ("_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'",
         "_m470_sha(m470_raw).hexdigest() != '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'"),
        ('total_steps != 25690112','total_steps != 35651584'))
    result=base
    for a,b in edits:result=h4c_once(result,a,b)
    back=result
    for a,b in reversed(edits):back=h4c_once(back,b,a)
    if back!=base or result.count(new_hold)!=1:
        raise RuntimeError('PTR_CLEAR_STAND_LAT_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR LAT held generated>','exec')
    return result,original
# H4M32_PTR_CLEAR_STAND_LAT_HELD_INSTRUMENT_END

# H4M33_PTR_CLEAR_DRT_Y_HELD_INSTRUMENT_BEGIN
PTR_DRT_Y_FLOATS = ('vy','cmd_y','error','risk','desired','base',
                    'delivered','delta','total_delta')
PTR_DRT_Y_FIELDS = tuple('ptr_drt_y_'+k for k in PTR_DRT_Y_FLOATS)


def ptr_clear_drt_y_actual_batch_contract(xp,data,before,after,before_done,after_done):
    f=xp.float32
    shape=(8192,32)
    extras=data.extras['state_extras']
    actual=data.reward
    if actual.shape!=shape or actual.dtype!=f:
        raise RuntimeError('PTR_DRT_Y_REWARD_SCHEMA')
    for name in PTR_DRT_Y_FIELDS:
        if extras[name].shape!=shape or extras[name].dtype!=f:
            raise RuntimeError('PTR_DRT_Y_FIELD_SCHEMA '+name)
    x=lambda k:extras['ptr_drt_y_'+k]
    base=extras['ptr_clear_delivered']
    native=extras['r12_native']
    # Preserve M30 checks on the exact intermediate M30 reward.
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),
        before,after,before_done,after_done)
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    for k in PTR_DRT_Y_FLOATS:
        bad=bad|~xp.isfinite(x(k))
    zero,one=xp.asarray(0.,f),xp.asarray(1.,f)
    cmd=extras['ptr_post_native_1']
    error=xp.abs(x('vy')-cmd).astype(f)
    risk=xp.clip((error-xp.asarray(.15,f))/xp.asarray(.60,f),zero,one).astype(f)
    desired=xp.where((extras['ptr_scored']==1)&(risk>zero),
        -xp.asarray(.02,f)*xp.asarray(.02,f)*risk,zero).astype(f)
    delivered=xp.where(desired<zero,base+desired,base).astype(f)
    delta,total=(actual-base).astype(f),(actual-native).astype(f)
    bad=bad|~xp.isfinite(error)|~xp.isfinite(risk)|~xp.isfinite(actual)
    for k,value in (('cmd_y',cmd),('error',error),('risk',risk),
        ('desired',desired),('base',base),('delivered',delivered),
        ('delta',delta),('total_delta',total)):
        bad=bad|~exact(x(k),value)
    return bad|~exact(actual,delivered)|(delta>zero)|(total>zero)


def ptr_clear_drt_y_reduce(xp,reward,extras,bad,valid):
    clear=extras['ptr_clear_delivered']
    out=ptr_clear_reduce(xp,clear,extras,bad,valid)
    x=lambda k:extras['ptr_drt_y_'+k]
    count=lambda v:xp.sum(v.astype(xp.float32))
    consume=(x('delta')<0)&valid
    out.update(ptr_drt_y_scored=count(extras['ptr_scored']==1),
        ptr_drt_y_nonzero_desired=count(x('desired')<0),
        ptr_drt_y_nonzero_consumed=count(consume),
        ptr_drt_y_nominal_nonzero=count(consume&(extras['h4_class']==0)),
        ptr_drt_y_consumed_delta=xp.where(valid,xp.sum(reward-clear),0.),
        ptr_drt_y_consumed_total_delta=xp.where(valid,xp.sum(reward-extras['r12_native']),0.),
        ptr_drt_y_desired_sum=xp.sum(x('desired')),
        ptr_drt_y_delivered_sum=xp.sum(reward))
    for motion in range(6):
        for kind in (1,2):
            out[f'ptr_drt_y_consumed_motion_{motion}_kind_{kind}']=count(
                consume&(extras['ptr_before_motion']==motion)&(extras['ptr_before_kind']==kind))
    return out


def make_ptr_clear_drt_y_held_source(raw):
    base,original=make_ptr_clear_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS+PTR_CLEAR_FIELDS
    old_hold="  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n"
    new_hold="  raise RuntimeError('PTR_CLEAR_DRT_Y_GENERATED_EXECUTION_HOLD')\n"
    edits=((old_hold,new_hold),(fmt(fields),fmt(fields+PTR_DRT_Y_FIELDS)),
        ('from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce',
         'from m463_instrument_brax import ptr_clear_drt_y_actual_batch_contract,ptr_clear_drt_y_reduce'),
        ('r12_bad=ptr_clear_actual_batch_contract(jnp,data,','r12_bad=ptr_clear_drt_y_actual_batch_contract(jnp,data,'),
        ('coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_drt_y_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('m470_resume_expected_steps != 15728640','m470_resume_expected_steps != 25690112'),
        ("_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'",
         "_m470_sha(m470_raw).hexdigest() != '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'"),
        ('total_steps != 25690112','total_steps != 35651584'))
    result=base
    for a,b in edits:result=h4c_once(result,a,b)
    back=result
    for a,b in reversed(edits):back=h4c_once(back,b,a)
    if back!=base or result.count(new_hold)!=1:
        raise RuntimeError('PTR_CLEAR_DRT_Y_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR DRT Y held generated>','exec')
    return result,original
# H4M33_PTR_CLEAR_DRT_Y_HELD_INSTRUMENT_END

# H4M34_PTR_CLEAR_DRT_Y_TRS_HELD_INSTRUMENT_BEGIN
PTR_TRS_CARRY=('count','h0','h1','h2','h3','h4')
PTR_TRS_FLOATS=PTR_TRS_CARRY+('theta','cmd_yaw','rate','pred','gate','risk','base',
                             'desired','delivered','delta','total_delta')
PTR_TRS_FIELDS=tuple('ptr_trs_'+k for k in PTR_TRS_FLOATS)

def ptr_clear_trs_actual_batch_contract(xp,data,before,after,before_done,after_done):
    """Replay old M33 on the intermediate reward, then independent TRS carry/reward."""
    f=xp.float32;shape=(8192,32);ex=data.extras['state_extras'];actual=data.reward
    if actual.shape!=shape or actual.dtype!=f:raise RuntimeError('PTR_TRS_REWARD_SCHEMA')
    for k in PTR_TRS_FIELDS:
        if ex[k].shape!=shape or ex[k].dtype!=f:raise RuntimeError('PTR_TRS_FIELD_SCHEMA '+k)
    x=lambda k:ex['ptr_trs_'+k]
    base=ex['ptr_drt_y_delivered'];native=ex['r12_native']
    bad=ptr_clear_drt_y_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    z=xp.asarray(0.,f);one=xp.asarray(1.,f);five=xp.asarray(5.,f)
    prior={}
    for k in PTR_TRS_CARRY:
        name='ptr_trs_'+k
        for v in (before[name],after[name]):
            if v.shape!=(8192,) or v.dtype!=f:raise RuntimeError('PTR_TRS_CARRY_SCHEMA '+name)
        prior[k]=xp.concatenate((before[name][:,None],x(k)[:,:-1]),axis=1)
        bad=bad|~xp.isfinite(prior[k])|~xp.isfinite(x(k))|(~exact(x(k)[:,-1:],after[name][:,None])& (xp.arange(32)==31))
    c=prior['count'];h=tuple(prior['h'+str(i)] for i in range(5))
    theta=ex['ptr_tilt'];cmd=ex['ptr_post_native_2']
    opened=ex['ptr_open']==1;scored=ex['ptr_scored']==1;active=ex['ptr_after_active']==1
    was=ex['ptr_before_active']==1;repeat=ex['m463_repeat']==1;same=ex['ptr_before_motion']==ex['h4_motion']
    bad=bad|(c!=xp.floor(c))|(c<z)|(c>five)|((c>z)!=was)|(scored&~was)|(active&~(opened|scored))|(opened&scored)
    for i,v in enumerate(h):
        bad=bad|(v<z)|(v>xp.asarray(180.,f))|((c<5-i)&(v!=z))
    ready=scored&(c==five);cont=scored|(opened&was&repeat&same)
    count=xp.where(active,xp.where(cont,xp.minimum(c+one,five),one),z).astype(f)
    hist=tuple(xp.where(active&cont,v,z).astype(f) for v in h[1:])+(xp.where(active,theta,z).astype(f),)
    rate=xp.where(ready,(theta-h[0])/xp.asarray(.10,f),z).astype(f)
    pred=(theta+xp.asarray(.20,f)*xp.maximum(rate,z)).astype(f)
    gate=xp.clip((xp.abs(cmd)-xp.asarray(.20,f))/xp.asarray(.60,f),z,one).astype(f)
    risk=xp.clip((pred-xp.asarray(15.,f))/xp.asarray(15.,f),z,one).astype(f)
    desired=xp.where(ready&(gate>z)&(risk>z),
        -xp.asarray(.02,f)*xp.asarray(.02,f)*gate*risk,z).astype(f)
    delivered=xp.where(desired<z,base+desired,base).astype(f)
    delta=(actual-base).astype(f);total=(actual-native).astype(f)
    values=(count,*hist,theta,cmd,rate,pred,gate,risk,base,desired,delivered,delta,total)
    for k,v in zip(PTR_TRS_FLOATS,values):
        bad=bad|~xp.isfinite(v)|~xp.isfinite(x(k))|~exact(x(k),v)
    return bad|~xp.isfinite(actual)|~exact(actual,delivered)|(delta>z)|(total>z)|(theta<z)|(theta>xp.asarray(180.,f))

def ptr_clear_trs_reduce(xp,reward,extras,bad,valid):
    base=extras['ptr_drt_y_delivered']
    out=ptr_clear_drt_y_reduce(xp,base,extras,bad,valid)
    x=lambda k:extras['ptr_trs_'+k]
    count=lambda v:xp.sum(v.astype(xp.float32))
    consume=(x('delta')<0)&valid
    out.update(ptr_trs_nonzero_desired=count(x('desired')<0),
        ptr_trs_nonzero_consumed=count(consume),
        ptr_trs_nominal_nonzero=count(consume&(extras['h4_class']==0)),
        ptr_trs_nonturn_nonzero=count(consume&(x('gate')==0)),
        ptr_trs_consumed_delta=xp.where(valid,xp.sum(reward-base),0.),
        ptr_trs_consumed_total_delta=xp.where(valid,xp.sum(reward-extras['r12_native']),0.),
        ptr_trs_desired_sum=xp.sum(x('desired')),ptr_trs_delivered_sum=xp.sum(reward))
    for motion in range(6):
        for kind in (1,2):
            out[f'ptr_trs_consumed_motion_{motion}_kind_{kind}']=count(
                consume&(extras['ptr_before_motion']==motion)&(extras['ptr_before_kind']==kind))
    return out

def make_ptr_clear_trs_held_source(raw):
    base,original=make_ptr_clear_drt_y_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS+PTR_CLEAR_FIELDS+PTR_DRT_Y_FIELDS
    old_hold="  raise RuntimeError('PTR_CLEAR_DRT_Y_GENERATED_EXECUTION_HOLD')\n"
    new_hold="  raise RuntimeError('PTR_CLEAR_DRT_Y_TRS_GENERATED_EXECUTION_HOLD')\n"
    cap="    ptr_before={k:state.info[k] for k in ('ptr_active','ptr_age','ptr_side','ptr_kind','ptr_motion','step')}\n"
    more=cap+"    ptr_before.update({k:state.info[k] for k in "+repr(tuple('ptr_trs_'+k for k in PTR_TRS_CARRY))+"})\n"
    edits=((old_hold,new_hold),(fmt(fields),fmt(fields+PTR_TRS_FIELDS)),(cap,more),
        ('from m463_instrument_brax import ptr_clear_drt_y_actual_batch_contract,ptr_clear_drt_y_reduce',
         'from m463_instrument_brax import ptr_clear_trs_actual_batch_contract,ptr_clear_trs_reduce'),
        ('r12_bad=ptr_clear_drt_y_actual_batch_contract(jnp,data,','r12_bad=ptr_clear_trs_actual_batch_contract(jnp,data,'),
        ('coverage.update(ptr_clear_drt_y_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_trs_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'))
    result=base
    for a,b in edits:result=h4c_once(result,a,b)
    back=result
    for a,b in reversed(edits):back=h4c_once(back,b,a)
    if back!=base or result.count(new_hold)!=1:
        raise RuntimeError('PTR_TRS_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR DRT Y TRS held generated>','exec')
    return result,original
# H4M34_PTR_CLEAR_DRT_Y_TRS_HELD_INSTRUMENT_END

# H4M35_PTR_CLEAR_RTR_HELD_INSTRUMENT_BEGIN

PTR_RTR_CARRY=('count',)+tuple('r'+str(i) for i in range(5))+tuple('t'+str(i) for i in range(5))
PTR_RTR_INPUTS=('gx','gy','wx','wy','wz','vx','vy','vz','cx','cy','cz')
PTR_RTR_FLOATS=PTR_RTR_CARRY+PTR_RTR_INPUTS+('vr','vt','pr','pt','cr','ct','desired_r','desired_t','desired','base','mid','delivered','delta_r','delta_t','delta','total_delta')
PTR_RTR_FIELDS=tuple('ptr_rtr_'+k for k in PTR_RTR_FLOATS)

def ptr_rtr_terms(xp,gx,gy,wx,wy,wz,vx,vy,vz,cx,cy,cz):
    f=xp.float32
    a=lambda x:xp.asarray(x,f)
    sat=lambda q:(q/(a(1.)+q)).astype(f)
    # Same reference/frame conventions as the pinned native G1 rewards.
    g=sat(xp.square((gx-a(.073))/a(.25))+xp.square(gy/a(.25)))
    w=sat(xp.square(wx/a(1.))+xp.square(wy/a(1.)))
    y=sat(xp.square((wz-cz)/a(.8)))
    vr=((g+w+y)/a(3.)).astype(f)
    vt=((sat(xp.square((vx-cx)/a(.6)))+sat(xp.square((vy-cy)/a(.6)))+sat(xp.square(vz/a(.5))))/a(3.)).astype(f)
    return vr,vt

def ptr_clear_rtr_actual_batch_contract(xp,data,before,after,before_done,after_done):
    f=xp.float32;shape=(8192,32)
    ex=data.extras['state_extras'];actual=data.reward
    if actual.shape!=shape or actual.dtype!=f:raise RuntimeError('PTR_RTR_REWARD_SCHEMA')
    for k in PTR_RTR_FIELDS:
        if ex[k].shape!=shape or ex[k].dtype!=f:raise RuntimeError('PTR_RTR_FIELD_SCHEMA '+k)
    x=lambda k:ex['ptr_rtr_'+k]
    base=ex['ptr_clear_delivered'];native=ex['r12_native']
    bad=ptr_clear_actual_batch_contract(xp,data._replace(reward=base),before,after,before_done,after_done)
    exact=lambda a,b:(a==b)&(xp.signbit(a)==xp.signbit(b))
    a=lambda v:xp.asarray(v,f)
    z,one,five=a(0.),a(1.),a(5.)
    prior={}
    for k in PTR_RTR_CARRY:
        name='ptr_rtr_'+k
        for v in (before[name],after[name]):
            if v.shape!=(8192,) or v.dtype!=f:raise RuntimeError('PTR_RTR_CARRY_SCHEMA '+name)
        prior[k]=xp.concatenate((before[name][:,None],x(k)[:,:-1]),axis=1)
        bad=bad|~xp.isfinite(prior[k])|(~exact(x(k)[:,-1:],after[name][:,None])&(xp.arange(32)==31))
    c=prior['count'];rh=tuple(prior['r'+str(i)] for i in range(5));th=tuple(prior['t'+str(i)] for i in range(5))
    opened=ex['ptr_open']==1;scored=ex['ptr_scored']==1;active=ex['ptr_after_active']==1
    was=ex['ptr_before_active']==1;repeat=ex['m463_repeat']==1;same=ex['ptr_before_motion']==ex['h4_motion']
    bad=bad|(c!=xp.floor(c))|(c<z)|(c>five)|((c>z)!=was)|(scored&~was)|(active&~(opened|scored))|(opened&scored)
    for h in (rh,th):
        for i,v in enumerate(h):bad=bad|(v<z)|(v>one)|((c<5-i)&(v!=z))
    gx,gy,wx,wy,wz,vx,vy,vz=(x(k) for k in PTR_RTR_INPUTS[:8])
    cx,cy,cz=(ex['ptr_post_native_'+str(i)] for i in range(3))
    inputs=(gx,gy,wx,wy,wz,vx,vy,vz,cx,cy,cz)
    vr,vt=ptr_rtr_terms(xp,*inputs)
    ready=scored&(c==five)
    pr=xp.where(ready,xp.clip((rh[0]-vr)/a(.1),z,one),z).astype(f)
    pt=xp.where(ready,xp.clip((th[0]-vt)/a(.1),z,one),z).astype(f)
    cr=(xp.clip((vr-a(.02))/a(.98),z,one)*(one-a(.5)*pr)).astype(f)
    ct=(xp.clip((vt-a(.02))/a(.98),z,one)*(one-a(.5)*pt)).astype(f)
    dr=xp.where(ready&(cr>z),-a(.01)*a(.02)*cr,z).astype(f)
    dt=xp.where(ready&(ct>z),-a(.01)*a(.02)*ct,z).astype(f)
    desired=(dr+dt).astype(f)
    mid=xp.where(dr<z,base+dr,base).astype(f)
    delivered=xp.where(dt<z,mid+dt,mid).astype(f)
    delta_r=(mid-base).astype(f);delta_t=(actual-mid).astype(f)
    delta=(actual-base).astype(f);total=(actual-native).astype(f)
    cont=scored|(opened&was&repeat&same)
    count=xp.where(active,xp.where(cont,xp.minimum(c+one,five),one),z).astype(f)
    hist=lambda h,v:tuple(xp.where(active&cont,q,z).astype(f) for q in h[1:])+(xp.where(active,v,z).astype(f),)
    values=(count,*hist(rh,vr),*hist(th,vt),*inputs,vr,vt,pr,pt,cr,ct,dr,dt,desired,base,mid,delivered,delta_r,delta_t,delta,total)
    for k,v in zip(PTR_RTR_FLOATS,values):
        bad=bad|~xp.isfinite(v)|~xp.isfinite(x(k))|~exact(x(k),v)
    return bad|~xp.isfinite(actual)|~exact(actual,delivered)|(xp.abs(gx)>a(1.001))|(xp.abs(gy)>a(1.001))|(vr<z)|(vr>one)|(vt<z)|(vt>one)|(delta_r>z)|(delta_t>z)|(delta>z)|(total>z)

def ptr_clear_rtr_reduce(xp,reward,extras,bad,valid):
    clear=extras['ptr_clear_delivered']
    out=ptr_clear_reduce(xp,clear,extras,bad,valid)
    x=lambda k:extras['ptr_rtr_'+k]
    count=lambda v:xp.sum(v.astype(xp.float32))
    consume=(x('delta')<0)&valid
    out.update(ptr_rtr_scored=count(extras['ptr_scored']==1),
        ptr_rtr_nonzero_desired=count(x('desired')<0),ptr_rtr_nonzero_consumed=count(consume),
        ptr_rtr_nominal_nonzero=count(consume&(extras['h4_class']==0)),
        ptr_rtr_consumed_delta=xp.where(valid,xp.sum(reward-clear),0.),
        ptr_rtr_consumed_total_delta=xp.where(valid,xp.sum(reward-extras['r12_native']),0.),
        ptr_rtr_desired_sum=xp.sum(x('desired')),ptr_rtr_delivered_sum=xp.sum(reward))
    for component in ('r','t'):
        used=(x('delta_'+component)<0)&valid
        out['ptr_rtr_'+component+'_consumed']=count(used)
        out['ptr_rtr_'+component+'_delta']=xp.where(valid,xp.sum(x('delta_'+component)),0.)
        for motion in range(6):
            for kind in (1,2):
                out[f'ptr_rtr_{component}_motion_{motion}_kind_{kind}']=count(used&(extras['ptr_before_motion']==motion)&(extras['ptr_before_kind']==kind))
    for motion in range(6):
        for kind in (1,2):
            out[f'ptr_rtr_consumed_motion_{motion}_kind_{kind}']=count(consume&(extras['ptr_before_motion']==motion)&(extras['ptr_before_kind']==kind))
    return out
def make_ptr_clear_rtr_held_source(raw):
    base,original=make_ptr_clear_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS+PTR_CLEAR_FIELDS
    old_hold="  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n"
    new_hold="  raise RuntimeError('PTR_CLEAR_RTR_GENERATED_EXECUTION_HOLD')\n"
    cap="    ptr_before={k:state.info[k] for k in ('ptr_active','ptr_age','ptr_side','ptr_kind','ptr_motion','step')}\n"
    more=cap+"    ptr_before.update({k:state.info[k] for k in "+repr(tuple('ptr_rtr_'+k for k in PTR_RTR_CARRY))+"})\n"
    edits=((cap,more),(old_hold,new_hold),(fmt(fields),fmt(fields+PTR_RTR_FIELDS)),
        ('from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce',
         'from m463_instrument_brax import ptr_clear_rtr_actual_batch_contract,ptr_clear_rtr_reduce'),
        ('r12_bad=ptr_clear_actual_batch_contract(jnp,data,','r12_bad=ptr_clear_rtr_actual_batch_contract(jnp,data,'),
        ('coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_rtr_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('m470_resume_expected_steps != 15728640','m470_resume_expected_steps != 25690112'),
        ("_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'",
         "_m470_sha(m470_raw).hexdigest() != '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'"),
        ('total_steps != 25690112','total_steps != 35651584'))
    result=base
    for a,b in edits:result=h4c_once(result,a,b)
    back=result
    for a,b in reversed(edits):back=h4c_once(back,b,a)
    if back!=base or result.count(new_hold)!=1:
        raise RuntimeError('PTR_CLEAR_RTR_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR RTR held generated>','exec')
    return result,original
# H4M35_PTR_CLEAR_RTR_HELD_INSTRUMENT_END

# H4M36_PTR_CLEAR_SPRE_HELD_INSTRUMENT_BEGIN
PTR_SPRE_CARRY = ('pending','due','tail_side','tail_kind','tail_support','tail_coherent')
PTR_SPRE_ROW = ('gap_base','gap_used','draw','eligible','assigned','reached','cancelled',
                'tick_side','tick_kind','tick_support','tick_coherent')
PTR_SPRE_FIELDS = tuple('ptr_spre_'+k for k in PTR_SPRE_CARRY+PTR_SPRE_ROW)
PTR_SPRE_TAIL_AGES=(10,25,50,100,250)


def ptr_clear_spre_contract(xp,ex,before,after):
    """Reconstruct target due, actual matched repeat and tail carry independently."""
    shape=(8192,32);i=xp.int32
    for k in PTR_SPRE_FIELDS:
        if ex[k].shape!=shape or ex[k].dtype!=i:raise RuntimeError('SPRE_FIELD_SCHEMA '+k)
    x=lambda k:ex['ptr_spre_'+k]
    prior={}
    bad=xp.zeros(shape,dtype=xp.bool_)
    for k in PTR_SPRE_CARRY:
        name='ptr_spre_'+k
        for v in (before[name],after[name]):
            if v.shape!=(8192,) or v.dtype!=i:raise RuntimeError('SPRE_CARRY_SCHEMA '+name)
        prior[k]=xp.concatenate((before[name][:,None],x(k)[:,:-1]),axis=1)
        bad=bad|((x(k)[:,-1:]!=after[name][:,None])&(xp.arange(32)==31))
    p=lambda k:prior[k]
    event=ex['m463_event']==1;repeat=ex['m463_repeat']==1
    boundary=ex['h4_boundary']==1;terminal=ex['r12_terminal']==1
    direction=ex['m463_direction'];support=ex['m463_support_side']
    draw=x('draw')==1
    stand=(ex['ptr_coherent']==1)&(ex['ptr_pre_live']==1)&(ex['h4_motion']==0)
    eligible=event&~repeat&draw&stand&((direction==2)|(direction==3))
    gap=xp.where(eligible,30,x('gap_base'))
    assigned=xp.where(eligible,direction-1,0)
    reached=xp.where(~boundary&repeat,p('pending'),0)
    cancelled=xp.where(boundary|(terminal&~repeat),p('pending'),0)
    cancelled=xp.where(eligible&terminal,assigned,cancelled)
    pending=xp.where(eligible&~terminal,assigned,xp.where(boundary|terminal|repeat,0,p('pending')))
    due=xp.where(event&draw,ex['h4_age']+gap,xp.where(event,2**30,ex['h4_target']))
    side=xp.where(eligible,assigned,reached)
    opened=event&(side>0)&~terminal
    tick=(ex['h4_tick_kind']>0)&~boundary&(p('tail_side')>0)
    coherent=tick&(p('tail_coherent')==1)&stand&(ex['h4_tick_same']==1)
    keep=tick&(ex['h4_tail_kind']>0)&~terminal
    values=dict(eligible=eligible,gap_used=gap,assigned=assigned,reached=reached,
        cancelled=cancelled,pending=pending,due=due,
        tail_side=xp.where(opened,side,xp.where(keep,p('tail_side'),0)),
        tail_kind=xp.where(opened,xp.where(repeat,2,1),xp.where(keep,p('tail_kind'),0)),
        tail_support=xp.where(opened,support,xp.where(keep,p('tail_support'),0)),
        tail_coherent=xp.where(opened,stand,xp.where(keep,coherent,False)),
        tick_side=xp.where(tick,p('tail_side'),0),tick_kind=xp.where(tick,p('tail_kind'),0),
        tick_support=xp.where(tick,p('tail_support'),0),tick_coherent=coherent)
    for k,v in values.items():bad=bad|(x(k)!=v)
    bad=bad|((x('draw')!=0)&(x('draw')!=1))|(x('gap_base')<15)|(x('gap_base')>30)
    bad=bad|((ex['h4_repeat_assigned']==1)!=(event&~repeat&draw))
    bad=bad|(~boundary&(p('due')!=ex['h4_target']))
    bad=bad|(p('pending')<0)|(p('pending')>2)|(p('tail_side')<0)|(p('tail_side')>2)
    bad=bad|(p('tail_kind')<0)|(p('tail_kind')>2)|(p('tail_support')<0)|(p('tail_support')>3)
    bad=bad|((p('tail_coherent')!=0)&(p('tail_coherent')!=1))|((p('tail_side')==0)&(p('tail_kind')!=0))
    bad=bad|((reached>0)&((direction!=reached+1)|(ex['h4_repeat_origin_motion']!=0)|
                         (ex['m463_repeat_gap']<30)|(ex['m463_repeat_gap']>38)))
    bad=bad|((reached>0)&((ex['m463_repeat_side_target']!=reached)|
        ((ex['m463_repeat_side_matched']==1)!=(support==reached))|
        ((ex['m463_repeat_side_fallback']==1)!=(support!=reached))))
    bad=bad|((reached>0)&(ex['h4_age']<ex['h4_target']))|((reached>0)&(support!=reached)&(ex['h4_age']!=ex['h4_target']+8))
    waiting=(p('pending')>0)&~boundary
    expected_repeat=waiting&(ex['h4_age']>=ex['h4_target'])&(
        (support==p('pending'))|(ex['h4_age']>=ex['h4_target']+8))
    bad=bad|(waiting&((event&repeat)!=expected_repeat))|(waiting&(direction!=p('pending')+1))
    bad=bad|(tick&(p('tail_kind')!=ex['h4_tick_kind']))|(eligible&(ex['h4_class']==0))
    return bad


def ptr_clear_spre_actual_batch_contract(xp,data,before,after,before_done,after_done):
    legacy=ptr_clear_actual_batch_contract(xp,data,before,after,before_done,after_done)
    return legacy|ptr_clear_spre_contract(xp,data.extras['state_extras'],before,after)


def ptr_spre_metrics(xp,extras,valid):
    """Only counts from the pre-SGD qualified batch; no desired-only exposure."""
    x=lambda k:extras['ptr_spre_'+k]
    c=lambda v:xp.sum((v&valid).astype(xp.float32))
    out={}
    support=extras['m463_support_side'];motion=extras['h4_motion']
    stand=(motion==0)&(extras['ptr_coherent']==1)&(extras['ptr_pre_live']==1)
    for side in (1,2):
        a=x('assigned')==side;r=x('reached')==side
        out[f'assigned_{side}']=c(a)
        out[f'retimed_{side}']=c(a&(x('gap_base')<30))
        out[f'reached_{side}']=c(r)
        out[f'cancelled_{side}']=c(x('cancelled')==side)
        out[f'matched_{side}']=c(r&(support==side))
        out[f'fallback_{side}']=c(r&(support!=side))
        out[f'stand_matched_{side}']=c(r&(support==side)&stand)
        out[f'stand_reached_{side}']=c(r&stand)
        for m in range(6):out[f'reached_motion_{side}_{m}']=c(r&(motion==m))
        for kind,mask in ((1,a),(2,r)):
            for s in range(4):
                out[f'event_{side}_{kind}_support_{s}']=c(mask&(support==s))
            for age in PTR_SPRE_TAIL_AGES:
                tick=(x('tick_side')==side)&(x('tick_kind')==kind)&(extras['h4_tick_age']==age)
                out[f'tail_{side}_{kind}_{age}']=c(tick)
                out[f'joint_tail_{side}_{kind}_{age}']=c(tick&(x('tick_coherent')==1)&(extras['h4_tick_survived']==1))
                out[f'matched_joint_tail_{side}_{kind}_{age}']=c(tick&(x('tick_support')==side)&(x('tick_coherent')==1)&(extras['h4_tick_survived']==1))
    return {'ptr_spre_'+k:v for k,v in out.items()}


def ptr_clear_spre_reduce(xp,reward,extras,bad,valid):
    out=ptr_clear_reduce(xp,reward,extras,bad,valid)
    out.update(ptr_spre_metrics(xp,extras,valid))
    return out


def make_ptr_clear_spre_held_source(raw):
    base,original=make_ptr_clear_held_source(raw)
    fmt=lambda fields:"extra_fields=('truncation', "+', '.join(repr(k) for k in fields)+'),'
    fields=EXT_FIELDS+H4_EXT_FIELDS+R12_FIELDS+PTR_FIELDS+PTR_CLEAR_FIELDS
    cap="    ptr_before={k:state.info[k] for k in ('ptr_active','ptr_age','ptr_side','ptr_kind','ptr_motion','step')}\n"
    old_hold="  raise RuntimeError('PTR_CLEAR_GENERATED_EXECUTION_HOLD')\n"
    new_hold="  raise RuntimeError('PTR_CLEAR_SPRE_GENERATED_EXECUTION_HOLD')\n"
    edits=((cap,cap+"    ptr_before.update({k:state.info[k] for k in "+repr(tuple('ptr_spre_'+k for k in PTR_SPRE_CARRY))+"})\n"),
        (old_hold,new_hold),(fmt(fields),fmt(fields+PTR_SPRE_FIELDS)),
        ('from m463_instrument_brax import ptr_clear_actual_batch_contract,ptr_clear_reduce',
         'from m463_instrument_brax import ptr_clear_spre_actual_batch_contract,ptr_clear_spre_reduce'),
        ('r12_bad=ptr_clear_actual_batch_contract(jnp,data,','r12_bad=ptr_clear_spre_actual_batch_contract(jnp,data,'),
        ('coverage.update(ptr_clear_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))',
         'coverage.update(ptr_clear_spre_reduce(jnp,data.reward,r12_extra,r12_bad,r12_valid))'),
        ('m470_resume_expected_steps != 15728640','m470_resume_expected_steps != 25690112'),
        ("_m470_sha(m470_raw).hexdigest() != 'b8540c6ab1b282d8605910515af4dc86065beb69417b28752f49178ba617ab1e'",
         "_m470_sha(m470_raw).hexdigest() != '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'"),
        ('total_steps != 25690112','total_steps != 35651584'))
    result=base
    for a,b in edits:result=h4c_once(result,a,b)
    back=result
    for a,b in reversed(edits):back=h4c_once(back,b,a)
    if back!=base or result.count(new_hold)!=1:raise RuntimeError('SPRE_GENERATOR_REVERSE')
    compile(result,'<PTR CLEAR SPRE held generated>','exec')
    return result,original
# H4M36_PTR_CLEAR_SPRE_HELD_INSTRUMENT_END
