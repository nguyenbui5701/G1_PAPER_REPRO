"""Held LM2-A numerical contract for flat, object-free whole-body learning.

Historical and prospective kernels are shared by private bindings; the new
reward profile has no production caller or runtime authorization.
Array kernels are backend-neutral (numpy / jax.numpy supplied explicitly).
Do not treat the presence of these kernels as runtime authorization.
"""
from __future__ import annotations

import math

# Source and retained-evidence pins; future admission must verify actual bytes.
R38_POLICY_SHA256 = "360cba6a3db68c785f453091aa6d0d0a901a8d8cd27b1b71639874dbc3bde2f4"
R38_FULLSTATE_SHA256 = "2991ca3ec18dfab1f03470917ffe08950321096745651b2cbcebabb463048067"
R38_NORMALIZER_COUNT = 446693376
LM2_HOST_SHA256 = "d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731"
R1_EVALUATION_SHA256 = "0cb9517c9db52ad71f75e2469a49182dc97bf5079767400340dfb4575e7a8612"
STEADYTRAY_COMMIT = "b0db061a548e2e44730970d5c37c0ef6bbe9ae36"

DT = .02
ACTION_SIZE = 29
LOWER_WAIST = 15
POSE_RESET_PROBABILITY = .75
COMMANDS = ((0., 0., 0.), (.2, 0., 0.), (0., .15, 0.), (0., 0., .25))
COMMAND_PROBABILITIES = (.375, .375, .125, .125)
COMMAND_CDF_INNER = (.375, .75, .875)
POSITION_SIGMA_M = .15
ROTATION_LAMBDA = 2.
WEIGHTS = (.6, .4, -.05)
# Explicit version selection: historical receipts and defaults remain V1.
REWARD_PROFILE_LEGACY = "LM2_A_V1"
REWARD_PROFILE_HELD = "LM2_A_REWARD_V2_HELD"
ARM_PER_SIDE = 7
ARM_POSTURE_SIGMA_RAD = .35
POSITION_SIGMAS_V2_M = (.25, .05)
# Signed weights act on the raw terms below. All multiply dt exactly once.
REWARD_V2_WEIGHTS = (1., 1., 1., -.05, -.001, -.05)
REWARD_V2_TERM_NAMES = ("position", "orientation", "arm_posture",
                        "arm_target_rate", "arm_velocity", "torque")
MIN_PELVIS_HEIGHT_M = .4
MIN_TORSO_UP = math.cos(.7)
HORIZON = 1000
PREFLIGHT_SEED, TRAIN_SEED, EVAL_SEED = 2602110, 2602111, 2602121
EVAL_HORIZON = 500
CHECKPOINT_ROLLOUTS = (10, 20)
TRACKING_ABS_MARGIN = (.02, .02, .03)
HOLDER_RMSE_LIMIT_M = .05
HOLDER_TILT_P95_LIMIT_DEG = 10.

# Prospective production configuration, NOT callable training authority.
def ppo_kwargs():
    return dict(num_timesteps=5242880, num_envs=8192, unroll_length=32,
                batch_size=1024, num_minibatches=8, num_updates_per_batch=5,
                num_evals=3, num_resets_per_eval=1, num_eval_envs=2,
                episode_length=HORIZON, action_repeat=1, discounting=.98,
                gae_lambda=.95, learning_rate=1e-4, reward_scaling=.1,
                entropy_cost=0., max_grad_norm=1., clipping_epsilon=.2,
                normalize_advantage=True, normalize_observations=True,
                seed=TRAIN_SEED)


def budget():
    p = ppo_kwargs()
    rollout = p["num_envs"] * p["unroll_length"]
    assert rollout == p["batch_size"] * p["num_minibatches"] * p["unroll_length"]
    assert p["num_timesteps"] % rollout == 0
    n_rollouts = p["num_timesteps"] // rollout
    updates_per_rollout = p["num_minibatches"] * p["num_updates_per_batch"]
    eval_controls = len(evaluation_conditions()) * 3 * EVAL_HORIZON
    internal_eval = p["num_evals"] * p["num_eval_envs"] * HORIZON * p["num_resets_per_eval"]
    return dict(preflight_controls=rollout, preflight_optimizer_updates=0,
                rollout_controls=rollout, training_rollouts=n_rollouts,
                training_transitions=n_rollouts * rollout,
                optimizer_updates=n_rollouts * updates_per_rollout,
                checkpoint_transitions=[i * rollout for i in CHECKPOINT_ROLLOUTS],
                checkpoint_optimizer_updates=[i * updates_per_rollout for i in CHECKPOINT_ROLLOUTS],
                checkpoint_normalizer_counts=[R38_NORMALIZER_COUNT + i * rollout for i in CHECKPOINT_ROLLOUTS],
                internal_eval_controls=internal_eval, matched_eval_controls=eval_controls,
                total_controls=rollout + n_rollouts * rollout + internal_eval + eval_controls,
                runtime_authorized=False, training_authorized=False,
                native_controls_authorized=0, optimizer_updates_authorized=0)


def curriculum_command(xp, uniform):
    """One scalar U[0,1) -> one command; use independent RNG at each source sample."""
    idx = xp.sum(uniform >= xp.asarray(COMMAND_CDF_INNER))
    return xp.asarray(COMMANDS, dtype=xp.float32)[idx]


def choose_reset(xp, qpos_nominal, qvel_nominal, pose_target, uniform):
    """Post-source randomization: keep original root xy/yaw and other draws.

    Caller supplies a separate fold-in RNG draw. No modification of the
    nominal source branch or RNG streams. This is an initialization only.
    """
    is_pose = uniform < POSE_RESET_PROBABILITY
    seeded = xp.concatenate((qpos_nominal[:7], pose_target))
    return (xp.where(is_pose, seeded, qpos_nominal),
            xp.where(is_pose, xp.zeros_like(qvel_nominal), qvel_nominal),
            is_pose)


def lower_waist_raw_costs(xp, qpos, default_pose, command):
    """Replace only source raw pose and stand_still costs before their scales.

    qpos is the original 36-vector, default_pose the original 29-vector.
    Keep all other R38 terms and action mapping intact.
    """
    error = qpos[7:7 + LOWER_WAIST] - default_pose[:LOWER_WAIST]
    return dict(pose=xp.sum(error ** 2),
                stand_still=xp.sum(xp.abs(error)) * (xp.linalg.norm(command) < .01))


def holder_terms(xp, pelvis_xyz, pelvis_rotation, wrist_xyz, wrist_rotation,
                 pad_top, target_pelvis, applied_joint_torque, joint_force_ranges):
    """One physical (unbatched) state. Caller may vmap; no solver/state mutation.

    Position uses the same body-frame convention as lm2_native.native_scan.
    Orientation is full SO(3) angle to yaw-only pelvis heading, not merely tilt
    or angle relative to a possibly pitched pelvis. No fake tray/load.
    """
    holders = wrist_xyz + wrist_rotation @ pad_top
    local = (holders - pelvis_xyz) @ pelvis_rotation
    err = xp.linalg.norm(local - target_pelvis, axis=-1)
    yaw = xp.arctan2(pelvis_rotation[1, 0], pelvis_rotation[0, 0])
    c, s = xp.cos(yaw), xp.sin(yaw)
    zero, one = xp.zeros_like(c), xp.ones_like(c)
    desired = xp.stack((xp.stack((c, -s, zero)),
                        xp.stack((s, c, zero)),
                        xp.stack((zero, zero, one))))
    relative = desired.T @ wrist_rotation
    angle = xp.arccos(xp.clip((xp.trace(relative, axis1=-2, axis2=-1) - 1.) / 2., -1., 1.))
    pos = xp.mean(xp.exp(-(err / POSITION_SIGMA_M) ** 2))
    rot = xp.mean(xp.exp(-ROTATION_LAMBDA * angle))
    cap = xp.max(xp.abs(joint_force_ranges), axis=-1)
    # Never clip torque or hide invalid cap/force. Admission must reject
    # non-positive caps / nonfinite data and actual signed force bound faults.
    tau = xp.mean((applied_joint_torque / cap) ** 2)
    world_tilt = xp.arccos(xp.clip(wrist_rotation[:, 2, 2], -1., 1.))
    pelvis_tilt = xp.arccos(xp.clip((pelvis_rotation.T @ wrist_rotation)[:, 2, 2], -1., 1.))
    return dict(position_reward=pos, orientation_reward=rot, torque_cost=tau,
                holder_error_m=err, holder_angle_rad=angle,
                holder_world_tilt_rad=world_tilt, holder_pelvis_tilt_rad=pelvis_tilt)


def shaping_delta(terms):
    """Add to the delivered R38 candidate reward only once (already dt-scaled)."""
    return DT * (WEIGHTS[0] * terms["position_reward"]
                 + WEIGHTS[1] * terms["orientation_reward"]
                 + WEIGHTS[2] * terms["torque_cost"])


def reward_revision_contract():
    """Prospective reward-only profile; numerical/runtime GO is separate."""
    return dict(profile=REWARD_PROFILE_HELD, parent=R38_POLICY_SHA256,
                position_sigmas_m=POSITION_SIGMAS_V2_M,
                position_mix=(.5, .5), arm_posture_sigma_rad=ARM_POSTURE_SIGMA_RAD,
                weights=dict(zip(REWARD_V2_TERM_NAMES, REWARD_V2_WEIGHTS)),
                action_target_scale_rad=.5, dt=DT, arm_per_side=ARM_PER_SIDE,
                orientation_lambda=ROTATION_LAMBDA, lower_waist=LOWER_WAIST,
                training_authorized=False, runtime_authorized=False,
                native_controls_authorized=0, optimizer_updates_authorized=0)


def reward_revision_terms(xp, holder_error, orientation_reward, torque_cost,
                          qpos, qvel, pose_target, action, previous_action):
    """V2 raw terms from physical state and delivered action (arbitrary batch dims).

    The IK reference is a fixed 29-vector, not a control override. Position
    uses a broad + precision kernel; orientation and torque retain V1 meanings.
    Action-rate is squared *target displacement* in radians, not acceleration
    or an Isaac normalized action. Joint velocity is actual rad/s. Only arms
    enter the posture/rate/velocity terms. No clipping conceals large costs.
    """
    if (qpos.shape[-1:] != (36,) or qvel.shape[-1:] != (35,)
            or pose_target.shape != (29,) or action.shape[-1:] != (29,)
            or previous_action.shape != action.shape
            or holder_error.shape[-1:] != (2,)
            or qpos.shape[:-1] != qvel.shape[:-1]
            or qpos.shape[:-1] != action.shape[:-1]
            or qpos.shape[:-1] != holder_error.shape[:-1]
            or orientation_reward.shape != torque_cost.shape
            or qpos.shape[:-1] != orientation_reward.shape):
        raise ValueError("A_REWARD_V2_SHAPE")
    arm_error = qpos[..., 7 + LOWER_WAIST:] - pose_target[LOWER_WAIST:]
    e = arm_error.reshape(arm_error.shape[:-1] + (2, ARM_PER_SIDE))
    side = xp.exp(-xp.mean((e / ARM_POSTURE_SIGMA_RAD) ** 2, axis=-1))
    broad, precise = POSITION_SIGMAS_V2_M
    pos = xp.mean(.5 * xp.exp(-(holder_error / broad) ** 2)
                  + .5 * xp.exp(-(holder_error / precise) ** 2), axis=-1)
    target_delta = .5 * (action[..., LOWER_WAIST:] - previous_action[..., LOWER_WAIST:])
    vel = qvel[..., 6 + LOWER_WAIST:]
    raw = (pos, orientation_reward, xp.mean(side, axis=-1),
           xp.sum(target_delta ** 2, axis=-1), xp.sum(vel ** 2, axis=-1), torque_cost)
    return dict(zip(REWARD_V2_TERM_NAMES, raw)), side


def reward_revision_parts(raw):
    """Weighted per-control additions; reconstruct delivered reward by summing."""
    return {name: DT * weight * raw[name]
            for name, weight in zip(REWARD_V2_TERM_NAMES, REWARD_V2_WEIGHTS)}


def true_terminal(xp, native_done, pelvis_height, torso_up):
    """Physical terminal, NOT technical-fault detection or timeout."""
    return (xp.asarray(native_done, dtype=bool) | (pelvis_height < MIN_PELVIS_HEIGHT_M)
            | (torso_up < MIN_TORSO_UP))


def episode_masks(xp, terminal, elapsed_controls):
    """Terminal takes priority over an administrative time limit."""
    timeout = elapsed_controls >= HORIZON
    terminal = xp.asarray(terminal, dtype=bool)
    return dict(done=terminal | timeout, truncation=timeout & ~terminal,
                discount=xp.asarray(~(terminal | timeout), dtype=xp.float32))


def evaluation_conditions():
    """48 independent paired strata; evaluate R38/A10/A20 on common resets.

    Seed labels are separate from train/preflight and old R1. The native
    runner must materialize each reset once with identical actual inputs
    across modes, not assume equal seeds alone prove shared states.
    """
    rows = []
    for command_id, command in enumerate(COMMANDS):
        for reset_kind, n, settle in (("pose", 8, 50), ("nominal", 4, 100)):
            for lane in range(n):
                rows.append(dict(condition=len(rows), command_id=command_id,
                                 command=command, reset_kind=reset_kind,
                                 seed=EVAL_SEED + len(rows), lane=lane,
                                 settle_controls=settle, horizon=EVAL_HORIZON))
    return rows


def tracking_retained(xp, reference_rmse, candidate_rmse):
    valid = xp.all(xp.isfinite(reference_rmse) & xp.isfinite(candidate_rmse)
                   & (reference_rmse >= 0.) & (candidate_rmse >= 0.))
    return valid & xp.all(candidate_rmse <= reference_rmse +
                          xp.maximum(xp.asarray(TRACKING_ABS_MARGIN), .1 * reference_rmse))
