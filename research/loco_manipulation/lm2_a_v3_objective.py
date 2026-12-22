"""LM2-A V3: soft policy-distribution curriculum, never an action override.

The NumPy-compatible loss arithmetic is shared with the JAX gradient probe.
The V2 physical reward is deliberately unchanged for the first V3 test.
"""
from __future__ import annotations

import functools
import numpy as np
from . import lm2_a_contract as a, lm2_a_ppo as ppo, lm2_a_binding as b, lm2, runtime as rt

need = lm2.need
ARM_WEIGHT = 1.0
RETENTION_WEIGHT = 1.0
WORST_SIDE_MIX = .5
SENSITIVITY_OFFSET = .05
INITIAL_LR = 5e-5
MIN_LR = 2.5e-5
TARGET_KL = .01
HARD_KL = .03
PASSES = 3
ROLLOUTS = 4
SEED = 2602113


def target_action(geometry):
    """Reachable 14-arm normalized IK reference; preserve R38 action map."""
    q=np.asarray(geometry["pose_target"],np.float32)
    d=np.asarray(geometry["base_default_pose"],np.float32)
    need(q.shape==d.shape==(29,) and np.isfinite(q).all() and np.isfinite(d).all(),
         "V3_REFERENCE_SHAPE")
    need(np.array_equal(q[:15],d[:15]),"V3_REFERENCE_LOWER")
    target=(q[15:]-d[15:])/np.float32(.5)
    need(np.all(np.abs(target)<1.),"V3_REFERENCE_REACHABLE")
    need(np.allclose(d[15:]+np.float32(.5)*target,q[15:],rtol=0,atol=1e-7),
         "V3_REFERENCE_ROUNDTRIP")
    return target


def arm_loss(xp, mode, target, pose_mask):
    """Balanced per-side MSE in post-tanh action units, on authentic reset obs.

    Mean plus worst-side loss avoids a good hand masking a bad hand; no
    fake state, hard control, or reward on reset itself. Zero pose rows
    produce zero objective but admission rejects that degenerate minibatch.
    """
    need(mode.ndim==2 and mode.shape[-1]==29 and target.shape==(14,)
         and pose_mask.shape==mode.shape[:-1],"V3_ARM_SHAPE")
    err=(mode[:,15:]-target).reshape((-1,2,7))
    side=xp.mean(err**2,axis=-1)
    n=xp.sum(pose_mask)
    denom=xp.maximum(n,1.)
    lr=xp.sum(side*pose_mask[:,None],axis=0)/denom
    paired=(1.-WORST_SIDE_MIX)*xp.mean(side,axis=-1)+WORST_SIDE_MIX*xp.max(side,axis=-1)
    return xp.sum(paired*pose_mask)/denom,lr


def lower_loss(xp, mode, teacher):
    """Frozen R38 deterministic mode on *identical* observations, 15 DOFs."""
    need(mode.shape==teacher.shape and mode.shape[-1]==29,"V3_RETENTION_SHAPE")
    return xp.mean((mode[...,:15]-teacher[...,:15])**2)


def next_lr(lr, mean_kl):
    """Prospective host controller for a future pilot; not used by preflight."""
    need(np.isfinite(lr) and MIN_LR<=lr<=INITIAL_LR and np.isfinite(mean_kl)
         and mean_kl>=-1e-6,"V3_LR_DOMAIN")
    scale=.5 if mean_kl>2*TARGET_KL else (1.25 if mean_kl<TARGET_KL/2 else 1.)
    return float(np.clip(lr*scale,MIN_LR,INITIAL_LR))


def pilot_contract():
    config=dict(a.ppo_kwargs(),num_timesteps=ROLLOUTS*ppo.CAP,num_evals=2,
                num_updates_per_batch=PASSES,learning_rate=INITIAL_LR,seed=a.TRAIN_SEED)
    return dict(ppo=config,training_rollouts=ROLLOUTS,
                training_transitions=ROLLOUTS*ppo.CAP,internal_eval_controls=4000,
                total_controls=ROLLOUTS*ppo.CAP+4000,
                optimizer_attempt_cap=ROLLOUTS*PASSES*ppo.M,
                checkpoint_labels=["V3_4"],checkpoint_normalizer_counts=[a.R38_NORMALIZER_COUNT+ROLLOUTS*ppo.CAP],
                checkpoint_optimizer_updates=[ROLLOUTS*PASSES*ppo.M],
                lr_policy=dict(initial=INITIAL_LR,minimum=MIN_LR,maximum=INITIAL_LR,
                    target_sample_kl=TARGET_KL,hard_pre_update_sample_kl=HARD_KL,
                    per_epoch_factor_high=.5,per_epoch_factor_low=1.25,
                    high_threshold=.02,low_threshold=.005,
                    on_hard_breach="stop_before_update_no_retry"),
                parent_policy_sha256=a.R38_POLICY_SHA256,training_authorized=False,
                runtime_authorized=False,native_controls_authorized=0,optimizer_updates_authorized=0,
                matched_eval_authorized=False,matched_eval_controls=0,
                anchor_bank="first authentic mixed reset, frozen and replayed in later rollouts",
                normalizer="student original continuation, teacher frozen R38",
                std_policy="unchanged PPO exploration; no direct std regularizer in V3 pilot")


def probe_kernel(api,nets,teacher_norm,teacher_actor):
    """One actual JAX gradient probe. No optimizer.update, no parameter write.

    Uses the pinned Brax original PPO loss plus separate actor-only gradients
    on an authentic reset bank and the same current-policy observations.
    The returned metrics diagnose gradient scale before merging components.
    """
    need(rt.NATIVE_AUTHORIZED,"V3_PROBE_NATIVE_AUTHORITY")
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    cfg=a.ppo_kwargs()
    stock=functools.partial(api["losses"].compute_ppo_loss,ppo_network=nets,
                           **{k:cfg[k] for k in ppo.LOSS_ARGS})
    dist=nets.parametric_action_distribution
    inference=api["networks"].make_inference_fn(nets)
    def mode(norm,actor,obs):
        logits=nets.policy_network.apply(norm,actor,obs)
        need(logits.shape[-1]==58,"V3_LOGITS_ABI")
        mu=dist.mode(logits)
        need(mu.shape==logits.shape[:-1]+(29,),"V3_MODE_ABI")
        return mu

    @jax.jit
    def probe(params,norm,batch,anchor_obs,pose_mask,target,key):
        (base,base_metrics),pg=jax.value_and_grad(stock,has_aux=True)(params,norm,batch,key)
        teacher=jax.lax.stop_gradient(mode(teacher_norm,teacher_actor,batch.observation))
        def ar(actor):
            loss,side=arm_loss(xp,mode(norm,actor,anchor_obs),target,pose_mask)
            return ARM_WEIGHT*loss,side
        def lo(actor):
            return RETENTION_WEIGHT*lower_loss(xp,mode(norm,actor,batch.observation),teacher)
        # Only a synthetic label offset, never sent to the environment. It
        # tests retention differentiation when student==teacher at restore.
        def sensitivity(actor):
            x=mode(norm,actor,batch.observation)
            return RETENTION_WEIGHT*xp.mean((x[...,:15]-(teacher[...,:15]+SENSITIVITY_OFFSET))**2)
        (arm,side),ag=jax.value_and_grad(ar,has_aux=True)(params.policy)
        lower,lg=jax.value_and_grad(lo)(params.policy)
        sens,sg=jax.value_and_grad(sensitivity)(params.policy)
        both=jax.tree_util.tree_map(lambda p,u,l:p+u+l,pg.policy,ag,lg)
        merged=api["losses"].PPONetworkParams(policy=both,value=pg.value)
        anchor_mode=mode(norm,params.policy,anchor_obs)
        reference,_=inference((norm,params.policy,params.value),deterministic=True)(anchor_obs,key)
        logits=nets.policy_network.apply(norm,params.policy,batch.observation)
        lp=dist.log_prob(logits,batch.extras["policy_extras"]["raw_action"])
        old=batch.extras["policy_extras"]["log_prob"]
        need(lp.shape==old.shape==batch.reward.shape,"V3_LOGPROB_ABI")
        log_ratio=lp-old
        r=xp.exp(log_ratio)
        modes=mode(norm,params.policy,batch.observation)
        metrics=dict(ppo_loss=base,arm_loss=arm,lower_loss=lower,combined_loss=base+arm+lower,
                     arm_left_mse=side[0],arm_right_mse=side[1],
                     ppo_actor_grad_norm=ox.global_norm(pg.policy),ppo_critic_grad_norm=ox.global_norm(pg.value),
                     arm_actor_grad_norm=ox.global_norm(ag),lower_actor_grad_norm=ox.global_norm(lg),
                     combined_actor_grad_norm=ox.global_norm(both),combined_grad_norm=ox.global_norm(merged),
                     retention_sensitivity_loss=sens,retention_sensitivity_grad_norm=ox.global_norm(sg),
                     deterministic_mode_error=xp.max(xp.abs(reference-anchor_mode)),
                     squash_mode_error=xp.max(xp.abs(modes-xp.tanh(logits[...,:29]))),
                     lower_teacher_max_error=xp.max(xp.abs(modes[...,:15]-teacher[...,:15])),
                     sample_approx_kl=xp.mean(xp.expm1(log_ratio)-log_ratio),
                     clip_fraction=xp.mean(xp.abs(r-1.)>cfg["clipping_epsilon"]),
                     pose_rows=xp.sum(pose_mask))
        finite=b.finite_tree(jax,xp,(base_metrics,metrics,pg,ag,lg,sg,merged,anchor_mode))
        return metrics,finite,anchor_mode
    return probe
