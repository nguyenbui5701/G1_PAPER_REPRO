"""Reversible CAP1 projection of exact LC1 HELD generated source.

No runtime authorization. The old generator and original checkpoint ABI stay
unchanged. Native scheduler/constructor, checkpoint sidecar I/O and reader
must still be bound before the unconditional CAP1 execution HOLD is removed.
"""
import hashlib

LC_SHA='50805c2f4ad077aea94effc4467303103a9c2baea23e4f8d437d62de9aa08e75'
OLD_HOLD="  raise RuntimeError('IARL_LC_GENERATED_EXECUTION_HOLD')\n"
HOLD="  raise RuntimeError('CAP1_GENERATED_EXECUTION_HOLD')\n"
OLD_UPDATE='''    def r12_update(_):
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
UPDATE='''    cap_out,cap_sidecar_next,metrics,cap_receipt=cap1_stage(
        training_state,cap_before_env,key,cap_sidecar,data=data,derived=iarl_derived,next_env=state,
        key_sgd=key_sgd,next_key=new_key,env_step_increment=env_step_per_training_step,
        lc_valid=r12_valid,normalize=lambda norm,d:running_statistics.update(
            norm,_remove_pixels(d.observation),pmap_axis_name=_PMAP_AXIS_NAME),
        minibatch=cap1_mb)
    r12_valid=cap_receipt['cap1_rollout_commit']
    optimizer_state=cap_out.training.optimizer_state
    params=cap_out.training.params
    normalizer_params=cap_out.training.normalizer_params
    # Preserve original LC raw minibatch metrics; CAP1 scalar counts are exact.
    cap_counts={'cap1_collected_rows':jnp.int32(262144),
        'cap1_protected_rows':cap_receipt['cap1_protected_rows'],
        'cap1_scheduler_invalid':cap_receipt['cap1_scheduler_invalid'],
        'cap1_wrapper_invalid':cap_receipt['cap1_wrapper_invalid'],
        'cap1_rollout_committed':r12_valid.astype(jnp.int32),
        'cap1_attempted_updates':cap_receipt['cap1_attempted_minibatches'],
        'cap1_committed_updates':cap_receipt['cap1_committed_minibatches'],
        'cap1_head_updates':jnp.sum(metrics['cap1_head_update'],dtype=jnp.int32),
        'cap1_active_updates':jnp.sum(metrics['cap1_aux_active'],dtype=jnp.int32),
        'cap1_valid_visits':jnp.sum(metrics['cap1_valid_rows'],dtype=jnp.int32),
        'cap1_unique_valid_rows':cap_receipt['cap1_unique_valid_rows'],
        'cap1_first_failed_minibatch':cap_receipt['cap1_first_failed_minibatch'],
        'cap1_mb_valid_rows':metrics['cap1_valid_rows'].astype(jnp.int32),
        'cap1_mb_head_update':metrics['cap1_head_update'].astype(jnp.int32),
        'cap1_mb_aux_active':metrics['cap1_aux_active'].astype(jnp.int32),
        'cap1_mb_aux_loss':metrics['cap1_aux_loss'],
        'cap1_mb_ppo_norm':metrics['cap1_ppo_norm'],
        'cap1_mb_aux_norm':metrics['cap1_aux_norm'],
        'cap1_mb_alpha':metrics['cap1_alpha'],
        'cap1_mb_contribution':metrics['cap1_contribution'],
        'cap1_mb_grad_cosine':metrics['cap1_grad_cosine'],
        'cap1_mb_policy_kl':metrics['cap1_policy_kl'],
        'cap1_mb_kl_rows':metrics['cap1_kl_rows'].astype(jnp.int32)}
    metrics={k:v for k,v in metrics.items() if not k.startswith('cap1_') or k.startswith('cap1_x_')}
    metrics.update(cap_counts)
'''
SETUP='''  from brax.training import networks as cap_base_networks
  from brax.training.agents.ppo import networks as cap_ppo_networks
  from flax import linen as cap_linen
  from research.active_recovery.cap1.rollout_binding import callbacks as cap_callbacks, initial as cap_initial, stage as cap1_stage
  if augment_pixels or num_envs!=8192 or num_minibatches!=8 or num_updates_per_batch!=5 or unroll_length!=32 or local_devices_to_use!=1:
    raise RuntimeError('CAP1_CONFIG')
  cap_head_opt,cap1_mb=cap_callbacks(loss_fn=loss_fn,optimizer=optimizer,gradients=gradients,
      optax=optax,axis=_PMAP_AXIS_NAME,networks=cap_base_networks,ppo_networks=cap_ppo_networks,
      statistics=running_statistics,linen=cap_linen,normalize_observations=normalize_observations)
  from research.active_recovery.cap1.epoch_binding import enter_epoch as cap_enter_epoch, legacy_state as cap_legacy_state, legacy_carry as cap_legacy_carry, legacy_metrics as cap_legacy_metrics
  cap_host_sidecar=None

'''
EDITS=(
    (OLD_HOLD,HOLD),
    ('  reset_fn = jax.jit(jax.vmap(env.reset))\n',
     '  from research.active_recovery.cap1.rollout_binding import validate_training_wrapper\n'
     '  validate_training_wrapper(env,environment,wrap_env_fn,randomization_fn,episode_length,action_repeat,num_envs)\n'
     '  reset_fn = jax.jit(jax.vmap(env.reset))\n'),
    ('    r12_abort_fn=None,\n','    r12_abort_fn=None,\n    cap1_epoch_guard_fn=None,\n    cap1_chunk_fn=None,\n'),
    ('    training_state, state, key = carry\n','    training_state, state, key, cap_sidecar = carry\n    cap_before_env=state\n'),
    (OLD_UPDATE,UPDATE),
    ('    return (new_training_state, state, new_key), metrics\n','    return (cap_out.training, cap_out.environment, cap_out.key, cap_sidecar_next), metrics\n'),
    ('  def h4_chunk(training_state, state, key, chunk_rollouts):\n',SETUP+'  def h4_chunk(training_state, state, key, cap_sidecar, chunk_rollouts):\n'),
    ('        r12_scan, ((training_state,state,key),jnp.asarray(False)),(),length=chunk_rollouts)\n','        r12_scan, ((training_state,state,key,cap_sidecar),jnp.asarray(False)),(),length=chunk_rollouts)\n'),
    ('static_broadcasted_argnums=(3,))\n','static_broadcasted_argnums=(4,))\n'),
    ('    nonlocal training_walltime\n','    nonlocal training_walltime,cap_host_sidecar\n'),
    ('    carry = (training_state, env_state, key)\n','    if cap_host_sidecar is None:\n      cap_host_sidecar=jax.device_put_replicated(cap_initial(cap_head_opt),jax.local_devices()[:1])\n    if not callable(cap1_chunk_fn):\n      raise RuntimeError("CAP1_CHUNK_CALLBACK_MISSING")\n    env_state, cap_unreplicated, cap_mastery_report = cap_enter_epoch(env_state,_unpmap(cap_host_sidecar),cap1_epoch_guard_fn)\n    cap_host_sidecar=jax.device_put_replicated(cap_unreplicated,jax.local_devices()[:1])\n    carry = (training_state, env_state, key, cap_host_sidecar)\n'),
    ("      h4x_audit_fn('chunk_before', index=idx+1, carry=carry)\n","      if idx==0:\n        cap_raw_carry=carry\n        cap_legacy_view=cap_legacy_carry(carry)\n      elif carry is not cap_raw_carry:\n        raise RuntimeError('CAP1_CHUNK_CARRY_IDENTITY')\n      h4x_audit_fn('chunk_before', index=idx+1, carry=cap_legacy_view)\n"),
    ("      iarl_rollouts={k:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith(('iarl3_','lc_'))}\n",
     "      iarl_rollouts={k:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith(('iarl3_','lc_'))}\n      cap_experience={k[7:]:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith('cap1_x_')}\n      cap_rollouts={k:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith('cap1_')}\n"),
    ("      if float(metrics['r12_chunk_failed']) != 0.:\n        if r12_abort_fn is not None:\n          r12_abort_fn(idx+1,carry,metrics)\n",
     "      if float(metrics['r12_chunk_failed']) != 0.:\n        try:\n          cap1_chunk_fn(idx+1, _unpmap(carry[3]), carry[1], cap_rollouts, cap_mastery_report, status='STOP', experience=cap_experience)\n        finally:\n          if r12_abort_fn is not None:\n            r12_abort_fn(idx+1,cap_legacy_carry(carry),metrics)\n"),
    ("      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)\n","      cap_raw_carry=carry\n      cap_legacy_view=cap_legacy_carry(carry)\n      h4x_audit_fn('chunk_after', index=idx+1, carry=cap_legacy_view, metrics=cap_legacy_metrics(metrics))\n"),
    ("      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], {**metrics,**iarl_rollouts})\n",
     "      h4_chunk_fn(idx+1, _unpmap(carry[0]), cap_legacy_state(carry[1]), {**cap_legacy_metrics(metrics),**iarl_rollouts})\n      cap1_chunk_fn(idx+1, _unpmap(carry[3]), carry[1], cap_rollouts, cap_mastery_report, status='COMMITTED', experience=cap_experience)\n"),
    ('    training_state, env_state, _ = _strip_weak_type(carry)\n','    training_state, env_state, _, cap_host_sidecar = _strip_weak_type(carry)\n    env_state=cap_legacy_state(env_state)\n'),
    ("    reduced = jax.tree_util.tree_map(jnp.mean,metrics)\n","    reduced = jax.tree_util.tree_map(jnp.mean,{k:v for k,v in metrics.items() if not k.startswith('cap1_x_')})\n    reduced.update({k:v for k,v in metrics.items() if k.startswith('cap1_x_')})\n"),
    ("      if k.startswith(('iarl3_','lc_')):\n","      if k.startswith(('iarl3_','lc_','cap1_')):\n"),
)


def _project(source):
    out=source
    for old,new in EDITS:
        if out.count(old)!=1:
            raise ValueError('CAP1_LC_ANCHOR '+old[:90])
        out=out.replace(old,new,1)
    back=out
    for old,new in reversed(EDITS):
        if back.count(new)!=1:
            raise ValueError('CAP1_LC_REVERSE')
        back=back.replace(new,old,1)
    if back!=source or out.count(HOLD)!=1 or OLD_HOLD in out:
        raise ValueError('CAP1_LC_HOLD')
    compile(out,'<CAP1 held generated>','exec')
    return out


def generated_source(raw):
    from ..lc.production import generated_source as legacy
    source,original=legacy(raw)
    if hashlib.sha256(source.encode()).hexdigest()!=LC_SHA:
        raise ValueError('CAP1_LC_PIN')
    return _project(source),original
