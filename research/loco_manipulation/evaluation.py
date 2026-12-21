"""Matched native evaluation for the authenticated one-use LM1 worker.

This uses the terrain constructor, historical metric channel and shared reset
pattern, but needs a separate scan to observe palms, torso and force before
terminal masking. Nominal flat/no push; zero optimizer and no AutoReset.
No training or optimizer. Native execution requires supervisor admission.
"""
from __future__ import annotations

import numpy as np

from . import interface as abi, runtime as rt


def _telemetry(jp, env, inventory, before, after):
    """Physical samples at control boundaries (not substep peaks)."""
    old, new = before.data, after.data
    palm_ids = jp.asarray(inventory["palm_site_ids"])
    torso = inventory["torso_site_id"]
    p0, p1 = old.site_xpos[palm_ids], new.site_xpos[palm_ids]
    r0, r1 = old.site_xmat[palm_ids], new.site_xmat[palm_ids]
    t0, t1 = old.site_xmat[torso], new.site_xmat[torso]
    # Relative frame: remove torso translation and rotation, not gravity.
    a0, a1 = (p0-old.site_xpos[torso]) @ t0, (p1-new.site_xpos[torso]) @ t1
    b0, b1 = t0.T @ r0, t1.T @ r1
    def angular_speed(x, y):
        delta = jp.swapaxes(x, -1, -2) @ y
        return jp.arccos(jp.clip((jp.trace(delta, axis1=-2, axis2=-1)-1.)*.5, -1., 1.))/.02
    tor_accel = (env.get_global_linvel(new, "torso") - env.get_global_linvel(old, "torso"))/.02
    gyro = env.get_gyro(new, "torso")
    fr = jp.asarray(inventory["jnt_actfrcrange"][1:], dtype=new.qpos.dtype)
    qforce = new.qfrc_actuator[6:]
    limited = jp.asarray(inventory["jnt_actfrclimited"][1:], bool)
    actual_excess = jp.maximum(jp.maximum(fr[:, 0]-qforce, qforce-fr[:, 1]), 0.)
    magcap = jp.maximum(jp.abs(fr[:, 0]), jp.abs(fr[:, 1]))
    margin = jp.maximum(.001, 1e-5*magcap)
    applied_ok = jp.all(~limited | (actual_excess <= margin))
    af = jp.asarray(inventory["actuator_forcerange"], dtype=new.qpos.dtype)
    af_limited = jp.asarray(inventory["actuator_forcelimited"], bool)
    af_excess = jp.maximum(jp.maximum(af[:, 0]-new.actuator_force, new.actuator_force-af[:, 1]), 0.)
    actuator_ok = jp.all(~af_limited | (af_excess <= jp.maximum(.001, 1e-5*jp.max(jp.abs(af), axis=-1))))
    jrange = jp.asarray(inventory["jnt_range"][1:], dtype=new.qpos.dtype)
    joint_margin = jp.minimum(new.qpos[7:]-jrange[:, 0], jrange[:, 1]-new.qpos[7:])
    return dict(
        tracking_x2=after.metrics["terrain_tracking_x2"],
        tracking_y2=after.metrics["terrain_tracking_y2"],
        tracking_yaw2=after.metrics["terrain_tracking_yaw2"],
        slip=after.metrics["terrain_slip"], height=after.metrics["terrain_height"],
        ctrl_excess=after.metrics["terrain_ctrl_excess"],
        min_plane_dist=after.metrics["terrain_min_plane_dist"],
        requested_targets=new.ctrl,
        joint_excess=after.metrics["terrain_joint_excess"],
        torso_gyro_xy=gyro[:2], torso_world_accel_z=tor_accel[2],
        palm_world_speed=jp.linalg.norm(p1-p0, axis=-1)/.02,
        palm_torso_speed=jp.linalg.norm(a1-a0, axis=-1)/.02,
        palm_world_angular_speed=angular_speed(r0, r1),
        palm_torso_angular_speed=angular_speed(b0, b1),
        actuator_force=new.actuator_force, joint_applied_force=qforce,
        joint_directional_utilization=jp.where(qforce>=0, qforce/fr[:, 1], qforce/fr[:, 0]),
        joint_margin=joint_margin, applied_excess=actual_excess,
        applied_ok=applied_ok & actuator_ok,
        world_displacement_delta=new.qpos[:2]-old.qpos[:2])


def scan(jax, jp, env, inference, params, init, inventory, *, zero,
         horizon=rt.HORIZON, diagnostic=False, dynamic_zero=False, normalize=None, confirmation=False):
    """Same reset leaves for all modes; active terminal tick included once.

    All bounded control dispatches are charged; dead lanes' computational dummy
    transitions are never included in the metrics, success or exposure.
    """
    n = init.data.qpos.shape[0]
    vstep = jax.vmap(env.step)
    telemetry = jax.vmap(lambda s, t: _telemetry(jp, env.env, inventory, s, t))
    policy = inference(params, deterministic=True)
    def choose(mask, a, b):
        return jax.tree_util.tree_map(lambda x, y: jp.where(
            mask.reshape(mask.shape+(1,)*(x.ndim-mask.ndim)), x, y), a, b)
    def one(carry, _):
        state, active, invalid = carry
        safe = choose(active, state, init)
        raw, _ = policy(safe.obs, jax.random.PRNGKey(0))
        if dynamic_zero:
            action = jax.lax.cond(zero, abi.zero_boundary, lambda x: x, raw)
        else:
            action = abi.zero_boundary(raw) if zero else raw
        # No stochastic sampling or post-add clipping. Preserve original ctrl.
        next_state = vstep(safe, action)
        vals = telemetry(safe, next_state)
        numeric_ok = ((next_state.metrics["terrain_valid"] == 1) &
                      jp.all(jp.isfinite(action), axis=-1))
        for v in vals.values():
            numeric_ok &= jp.all(jp.reshape(jp.isfinite(v), (n, -1)), axis=-1)
        command_ok = jp.all(next_state.info["command"] == safe.info["command"], axis=-1)
        command_ok &= jp.all(safe.obs["state"][:, 9:12] == safe.info["command"], axis=-1)
        command_ok &= jp.all(safe.obs["privileged_state"][:, 9:12] == safe.info["command"], axis=-1)
        command_ok &= jp.all(next_state.obs["state"][:, 9:12] == safe.info["command"], axis=-1)
        command_ok &= jp.all(next_state.obs["privileged_state"][:, 9:12] == safe.info["command"], axis=-1)
        push_ok = jp.all(next_state.info["push"] == 0, axis=-1)
        push_ok &= next_state.info["m463_event"] == 0
        # EpisodeWrapper provides the clock that M37 _r12 requires. No autoreset.
        clock_ok = (next_state.info["steps"] == safe.info["steps"] + 1) & (
                    next_state.info["truncation"] == 0)
        # Original actuator target ABI; do not reinterpret requested CTRL
        # overshoot as applied force or clamp it in the adapter.
        expected = jp.asarray(inventory["default_pose"], action.dtype) + .5 * action
        target_ok = jp.all(jp.abs(next_state.data.ctrl - expected) <= 2e-6, axis=-1)
        target_ok &= jp.all(jp.abs(next_state.info["motor_targets"] - expected) <= 2e-6, axis=-1)
        if diagnostic:
            # Passive diagnostic witnesses, never used as an extra action or reward.
            norm = normalize(safe.obs, params[0])
            def foot_contact(d):
                co = d.contact
                geom = co.geom
                floor = env.env._floor_geom_id
                pair = ((geom[:,0] == floor) | (geom[:,1] == floor)) & jp.all(geom >= 0, axis=-1)
                return jp.stack(tuple(jp.any(pair & ((geom[:,0] == foot) | (geom[:,1] == foot)) &
                    (co.dist <= co.includemargin)) for foot in env.env._feet_geom_id))
            witnesses = dict(pre_qpos=safe.data.qpos, pre_qvel=safe.data.qvel,
                pre_obs=safe.obs["state"], pre_privileged_obs=safe.obs["privileged_state"],
                normalized_obs=norm["state"], normalized_privileged_obs=norm["privileged_state"],
                raw_action=raw, effective_action=action, expected_target=expected,
                info_target=next_state.info["motor_targets"], post_qpos=next_state.data.qpos,
                post_qvel=next_state.data.qvel, post_obs=next_state.obs["state"],
                post_privileged_obs=next_state.obs["privileged_state"], post_done=next_state.done,
                feet_contact=jax.vmap(foot_contact)(next_state.data))
            for v in witnesses.values():
                numeric_ok &= jp.all(jp.reshape(jp.isfinite(v), (n,-1)), axis=-1)
            vals.update(witnesses)
        if confirmation:
            # Compact confirmation traces retain raw/effective actions for exact CPU replay.
            vals.update(raw_action=raw,effective_action=action,post_done=next_state.done)
            numeric_ok &= jp.all(jp.isfinite(raw),axis=-1)
        vals["numeric_ok"] = numeric_ok
        vals["command_ok"] = command_ok
        vals["push_ok"] = push_ok
        vals["clock_ok"] = clock_ok
        vals["target_ok"] = target_ok
        good = numeric_ok & vals["applied_ok"] & command_ok & push_ok & clock_ok & target_ok
        valid = active & good
        invalid |= active & ~good
        vals["valid"] = valid
        vals["attempted"] = active
        vals["fault"] = active & ~good
        return (choose(valid, next_state, state), valid & (next_state.done == 0), invalid), vals
    start = (init, jp.ones(n, bool), jp.zeros(n, bool))
    (end, active, invalid), ticks = jax.lax.scan(one, start, None, length=horizon)
    return dict(ticks=ticks, survived=active & ~invalid, invalid=invalid,
                initial_qpos=init.data.qpos, initial_qvel=init.data.qvel,
                initial_obs=init.obs["state"], initial_privileged_obs=init.obs["privileged_state"],
                final_qpos=end.data.qpos)


def episode_rows(output, mode, command):
    ticks = output["ticks"]
    rows = []
    for i in range(rt.REPEATS):
        mask = np.asarray(ticks["valid"][:, i], bool)
        count = int(mask.sum())
        f = bool(output["invalid"][i])
        data = {k: np.asarray(v)[mask, i] for k, v in ticks.items()
                if k not in ("valid", "attempted", "fault", "applied_ok", "numeric_ok", "command_ok", "push_ok", "clock_ok", "target_ok")}
        row = dict(policy=mode, command=list(command), seed_index=i, active_controls=count,
                   attempted_controls=int(ticks["attempted"][:, i].sum()),
                   dispatched_controls=rt.HORIZON,
                   finite=bool(np.all(np.asarray(ticks["numeric_ok"][:, i])[ticks["attempted"][:, i]])),
                   invalid=f, fault_counts={key:int(np.sum(ticks["attempted"][:, i] & ~ticks[key][:, i]))
                      for key in ("numeric_ok", "applied_ok", "command_ok", "push_ok", "clock_ok", "target_ok")},
                   survived=bool(output["survived"][i]) and count == rt.HORIZON and not f)
        if f:
            bad = int(np.flatnonzero(ticks["fault"][:, i])[0])
            row["first_fault_control"] = bad + 1
            # Preserve bounded first-fault physical witnesses, JSON-safe even if NaN.
            for key in ("requested_targets", "actuator_force", "joint_applied_force",
                        "applied_excess", "min_plane_dist"):
                v = np.asarray(ticks[key][bad, i])
                row.setdefault("fault_witness", {})[key] = np.where(np.isfinite(v), v, None).tolist()
        if count and not f:
            row.update(tracking_rmse=[float(np.sqrt(data[k].mean())) for k in
                         ("tracking_x2", "tracking_y2", "tracking_yaw2")],
                       upper_body=dict(torso_gyro_xy_rms=float(np.sqrt(np.mean(data["torso_gyro_xy"]**2))),
                        torso_world_accel_z_rms=float(np.sqrt(np.mean(data["torso_world_accel_z"]**2))),
                        torso_world_accel_z_p95=float(np.quantile(np.abs(data["torso_world_accel_z"]), .95))),
                       palm_world_speed_p95=np.quantile(data["palm_world_speed"], .95, axis=0).tolist(),
                       palm_torso_speed_p95=np.quantile(data["palm_torso_speed"], .95, axis=0).tolist(),
                       palm_world_angular_speed_p95=np.quantile(data["palm_world_angular_speed"], .95, axis=0).tolist(),
                       palm_torso_angular_speed_p95=np.quantile(data["palm_torso_angular_speed"], .95, axis=0).tolist(),
                       joint_force_reserve_p95=(1-np.quantile(data["joint_directional_utilization"], .95, axis=0)).tolist(),
                       actuator_force_abs_p95=np.quantile(np.abs(data["actuator_force"]), .95, axis=0).tolist(),
                       joint_applied_force_abs_p95=np.quantile(np.abs(data["joint_applied_force"]), .95, axis=0).tolist(),
                       joint_margin_min=np.min(data["joint_margin"], axis=0).tolist(),
                       joint_saturation_fraction=np.mean(data["joint_directional_utilization"] >= .95, axis=0).tolist(),
                       mean_requested_ctrl_excess=float(data["ctrl_excess"].mean()),
                       mean_joint_excess=float(data["joint_excess"].mean()),
                       mean_slip=float(data["slip"].mean()), minimum_pelvis_height=float(data["height"].min()),
                       minimum_plane_distance_m=float(data["min_plane_dist"].min()),
                       world_displacement=data["world_displacement_delta"].sum(axis=0).tolist())
        rows.append(row)
    return rows


def zero_comparison(rows):
    """Predeclared paired equivalence. No automatic scientific promotion."""
    def indexed(mode):
        return {(tuple(r["command"]), r["seed_index"]): r for r in rows if r["policy"] == mode}
    base, zero = indexed("R38"), indexed("R38_ZERO")
    abi.require(len(base) == len(zero) == 32 and base.keys() == zero.keys(), "PAIR_COVERAGE")
    margins = rt.contract()["margins"]
    checks = []
    for k in sorted(base):
        a, b = base[k], zero[k]
        ok = (a["finite"] and b["finite"] and not a.get("invalid", False) and not b.get("invalid", False) and a["survived"] == b["survived"]
              and a["active_controls"] == b["active_controls"])
        d = None
        if ok and a["active_controls"]:
            ref, trial = np.asarray(a["tracking_rmse"]), np.asarray(b["tracking_rmse"])
            d = np.abs(ref-trial)
            ok = bool(np.all(d <= np.maximum(.001, .01*ref)))
            physical = (
                ("palm_world_speed_p95", margins["zero_linear_speed_abs"]),
                ("palm_torso_speed_p95", margins["zero_linear_speed_abs"]),
                ("palm_world_angular_speed_p95", margins["zero_angular_speed_abs"]),
                ("palm_torso_angular_speed_p95", margins["zero_angular_speed_abs"]),
                ("joint_applied_force_abs_p95", margins["zero_force_abs"]),
                ("actuator_force_abs_p95", margins["zero_force_abs"]),
            )
            def near(x, y, eps):
                x, y = np.asarray(x), np.asarray(y)
                return bool(np.all(np.abs(x-y) <= np.maximum(eps, .01*np.abs(x))))
            ok &= all(near(a[key], b[key], eps) for key, eps in physical)
            for key, eps in (("torso_gyro_xy_rms", margins["zero_angular_speed_abs"]),
                             ("torso_world_accel_z_rms", margins["zero_torso_accel_abs"]),
                             ("torso_world_accel_z_p95", margins["zero_torso_accel_abs"])):
                ok &= near(a["upper_body"][key], b["upper_body"][key], eps)
        checks.append(dict(command=list(k[0]), seed_index=k[1], equivalent=bool(ok),
                           tracking_absolute_delta=None if d is None else d.tolist()))
    return dict(all_predeclared_metrics_equivalent=all(c["equivalent"] for c in checks),
                checks=checks, parent_selected=None, scientific_acceptance=False,
                upper_body_equivalence_requires_owner_review=True)


def parent_comparison(rows):
    """Paired descriptive comparison; no automatic choice or promotion."""
    groups = []
    for c in rt.COMMANDS:
        by_mode = {m: {r["seed_index"]:r for r in rows
                   if r["policy"] == m and tuple(r["command"]) == c}
                   for m in ("M37", "R38")}
        a, b = by_mode["M37"], by_mode["R38"]
        abi.require(set(a) == set(b) == set(range(rt.REPEATS)), "PARENT_PAIR_COVERAGE")
        pairs = []
        for seed in sorted(a):
            x, y = a[seed], b[seed]
            d = np.asarray(y["tracking_rmse"])-np.asarray(x["tracking_rmse"]) if (
                "tracking_rmse" in x and "tracking_rmse" in y) else None
            margins = rt.contract()["margins"]
            eps = np.maximum([margins["parent_tracking_linear_abs"]]*2 +
                             [margins["parent_tracking_yaw_abs"]],
                             margins["parent_tracking_relative"]*np.asarray(x.get("tracking_rmse", [0]*3)))
            pairs.append(dict(seed_index=seed, m37_survived=x["survived"], r38_survived=y["survived"],
                m37_active_controls=x["active_controls"], r38_active_controls=y["active_controls"],
                tracking_delta_r38_minus_m37=None if d is None else d.tolist(),
                tracking_within_preservation_margin=None if d is None else bool(np.all(d <= eps))))
        groups.append(dict(command=list(c), pairs=pairs,
            m37_survival=sum(r["survived"] for r in a.values()),
            r38_survival=sum(r["survived"] for r in b.values())))
    return dict(groups=groups, provisional=True, parent_selected=None, scientific_acceptance=False)


def _prepare_eval(api, plan, root, emit):
    """Shared frozen restore, original flat environment and compiled inventory."""
    abi.require(rt.NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True, "NATIVE_HOLD")
    from research.active_recovery import terrain_recovery as tr
    from brax.envs.wrappers.training import EpisodeWrapper
    abi.require(callable(emit), "NATIVE_RECEIPT")
    api = rt.typed_restore_held(api, plan)
    emit("typed_restore", dict(verified=True, normalizer_counts={
        k:float(np.asarray(v[0].count)) for k,v in api["policies"].items()}, optimizer_updates=0))
    jax, jp = api["jax"], api["jp"]
    cfg = api["locomotion"].get_default_config(api["ENV"])
    abi.require(cfg.reward_config.to_dict() == plan["checkpoints"]["parent_reward"]
                and cfg.push_config.enable and float(cfg.action_scale) == .5, "ORIGINAL_CONFIG")
    cfg.push_config.enable = False
    seen = []
    def claim(env, config):
        abi.require(config is cfg and not seen, "LM_CONSTRUCTOR")
        seen.append(env)
    env = tr.build_native_environment(root, cfg, claim, evaluation=(0., .2))
    abi.require(seen == [env] and env.action_size == 29 and env.dt == .02, "LM_ENV")
    inventory = abi.compiled_inventory(env.mj_model, plan["mechanics"])
    abi.exact_array(np.asarray(env._default_pose), np.asarray(plan["mechanics"]["default_pose"], np.float32),
                    "COMPILED_DEFAULT_POSE")
    inventory["default_pose"] = plan["mechanics"]["default_pose"]
    emit("compiled_inventory", inventory)
    # Keep original 1000-control episode clock, no AutoReset, horizon 500.
    env = EpisodeWrapper(env, episode_length=1000, action_repeat=1)
    return api, env, inventory


def evaluate_held(api, plan, root, *, emit=None):
    abi.require(rt.NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True, "NATIVE_HOLD")
    from research.active_recovery import terrain_runtime as terrain
    from m434_manual_command_viewer import patch_obs_and_info, validate_initial_observation
    api, env, inventory = _prepare_eval(api, plan, root, emit)
    jax, jp = api["jax"], api["jp"]
    reset = jax.jit(jax.vmap(env.reset))
    normal_run = jax.jit(lambda p, s: scan(jax, jp, env, api["inference"], p, s, inventory, zero=False))
    zero_run = jax.jit(lambda p, s: scan(jax, jp, env, api["inference"], p, s, inventory, zero=True))
    rows, witnesses = [], []
    for ci, command in enumerate(rt.COMMANDS):
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(rt.SEED), ci), rt.REPEATS)
        init = reset(keys)
        abi.require(np.all(np.asarray(init.info["steps"]) == 0) and
                    np.all(np.asarray(init.info["truncation"]) == 0), "RESET_CLOCK")
        one = jax.tree_util.tree_map(lambda x: x[0], init)
        validate_initial_observation(one, jp)
        cmd = jp.asarray(command, jp.float32)
        init = jax.vmap(lambda s: patch_obs_and_info(s, cmd, jp))(init)
        abi.check_observation(jax.device_get(init.obs), np.broadcast_to(np.asarray(cmd), (rt.REPEATS, 3)))
        abi.require(np.all(np.asarray(init.metrics["terrain_valid"]) == 1)
                    and np.min(np.asarray(init.metrics["terrain_min_plane_dist"])) >= -.08, "LM_RESET")
        shared = {k: np.asarray(v) for k, v in dict(initial_qpos=init.data.qpos,
                  initial_qvel=init.data.qvel, initial_obs=init.obs["state"],
                  initial_privileged_obs=init.obs["privileged_state"]).items()}
        witnesses.append(dict(command=list(command), digests={k: terrain.sha(v.tobytes()) for k, v in shared.items()}))
        for mi, mode in enumerate(rt.POLICIES):
            params = api["policies"]["M37" if mode == "M37" else "R38"]
            run = zero_run if mode == "R38_ZERO" else normal_run
            batch = "batch_%02d" % (ci*len(rt.POLICIES)+mi)
            emit(batch+"_dispatch", dict(policy=mode, command=list(command), episodes=rt.REPEATS,
                 charged_controls=rt.REPEATS*rt.HORIZON, shared_reset=witnesses[-1]))
            out = jax.device_get(run(params, init))
            for k, v in shared.items():
                abi.exact_array(v, out[k], "SHARED_" + k)
            batch_rows = episode_rows(out, mode, command)
            emit(batch+"_result", dict(rows=batch_rows, shared_reset_exact=True))
            rows.extend(batch_rows)
            if np.any(out["invalid"]):
                return dict(status="STOP_TECHNICAL", reason="NATIVE_INVALID",
                    rows=rows, shared_reset_witnesses=witnesses, inventory=inventory,
                    training_transitions=0, optimizer_updates=0, scientific_acceptance=False,
                    typed_restore_verified=True, parent_selected=None)
    abi.require(len(rows) == 96 and sum(r["dispatched_controls"] for r in rows) == 48000,
                "EVAL_BUDGET")
    return dict(status="COMPLETE_EVALUATION", rows=rows, shared_reset_witnesses=witnesses, inventory=inventory,
                zero_comparison=zero_comparison(rows), parent_comparison=parent_comparison(rows),
                training_transitions=0, optimizer_updates=0,
                typed_restore_verified=True, scientific_acceptance=False, parent_selected=None)

# Ordered control-boundary witnesses. Physics equality is descriptive, not
# a new scientific threshold. Signed zero differences are preserved.
DIAG_FIELDS = ("pre_qpos", "pre_qvel", "pre_obs", "pre_privileged_obs",
    "normalized_obs", "normalized_privileged_obs", "raw_action", "effective_action",
    "expected_target", "requested_targets", "info_target", "post_qpos", "post_qvel",
    "post_obs", "post_privileged_obs", "post_done", "feet_contact", "actuator_force",
    "joint_applied_force", "slip", "torso_gyro_xy", "torso_world_accel_z",
    "joint_margin", "applied_excess", "ctrl_excess", "joint_excess")


def bitwise_ticks(a, b):
    """Exact equality of each [time,lane] slice, including signed zero."""
    a, b = np.asarray(a), np.asarray(b)
    abi.require(a.shape == b.shape and a.dtype == b.dtype and a.ndim >= 2,
                "DIAG_COMPARE_SHAPE")
    x = np.ascontiguousarray(a).view(np.uint8).reshape(*a.shape[:2], -1)
    y = np.ascontiguousarray(b).view(np.uint8).reshape(*b.shape[:2], -1)
    return np.all(x == y, axis=-1)


def diagnostic_rows(out, mode, command):
    t = out["ticks"]
    same = bitwise_ticks(t["raw_action"], t["effective_action"])
    rows = []
    for i in range(rt.REPEATS):
        attempted = np.asarray(t["attempted"][:,i], bool)
        rows.append(dict(policy=mode, command=list(command), seed_index=i,
            dispatched_controls=rt.DIAG_HORIZON, active_controls=int(t["valid"][:,i].sum()),
            attempted_controls=int(attempted.sum()), invalid=bool(out["invalid"][i]),
            boundary_exact=bool(np.all(same[:,i][attempted])),
            survived_horizon=bool(out["survived"][i])))
    return rows


def diagnostic_pairs(a, b, command, pair):
    """Compare only jointly attempted controls and report per-field first bit divergence."""
    ta, tb = a["ticks"], b["ticks"]
    active_a, active_b = np.asarray(ta["attempted"],bool), np.asarray(tb["attempted"],bool)
    active = active_a & active_b
    masks = {k:~bitwise_ticks(ta[k],tb[k]) & active for k in DIAG_FIELDS}
    result = []
    for i in range(rt.REPEATS):
        differences = {}
        for k, mask in masks.items():
            idx = np.flatnonzero(mask[:,i])
            av,bv = (np.asarray(t[k])[:,i][active[:,i]] for t in (ta,tb))
            delta = np.abs(av.astype(np.float64)-bv.astype(np.float64))
            differences[k] = dict(first_different_control=int(idx[0])+1 if len(idx) else None,
                differing_controls=len(idx), max_abs_delta=float(np.max(delta)) if delta.size else None)
        first = min((v["first_different_control"] for v in differences.values()
                     if v["first_different_control"] is not None),default=None)
        stage = [k for k,v in differences.items() if first is not None and
                 v["first_different_control"] == first]
        mismatch = np.flatnonzero(active_a[:,i] != active_b[:,i])
        result.append(dict(command=list(command), seed_index=i, pair=pair,
            jointly_attempted_controls=int(active[:,i].sum()),
            first_different_control=first, first_different_fields=stage,
            first_exposure_mismatch_control=int(mismatch[0])+1 if len(mismatch) else None,
            fields=differences))
    return result


def evaluate_diag(api, plan, root, *, emit=None, emit_trace=None):
    """One bounded R38 diagnostic, not a parent qualification or scientific acceptance."""
    abi.require(rt.NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True, "NATIVE_HOLD")
    abi.require(all(plan[k] == v for k,v in rt.diag_contract().items()) and
        callable(emit) and callable(emit_trace), "DIAG_CONTRACT")
    from research.active_recovery import terrain_runtime as terrain
    from m434_manual_command_viewer import patch_obs_and_info, validate_initial_observation
    api, env, inv = _prepare_eval(api, plan, root, emit)
    abi.require(terrain.sha(terrain.canonical(inv)) ==
        plan["retained_lm1"]["receipts"]["compiled_inventory.json"]["sha256"], "DIAG_COMPILED_DRIFT")
    jax, jp = api["jax"], api["jp"]
    params = api["policies"]["R38"]
    norm = api["running_statistics"].normalize
    reset = jax.jit(jax.vmap(env.reset))
    def probe(p, obs):
        raw, _ = api["inference"](p, deterministic=True)(obs, jax.random.PRNGKey(0))
        z = abi.zero_boundary(raw)
        pose = jp.asarray(inv["default_pose"], raw.dtype)
        return dict(raw=raw, effective=z, base_target=pose+.5*raw, zero_target=pose+.5*z)
    actor_probe = jax.jit(probe)
    common_jit = jax.jit(lambda p,s,z:scan(jax,jp,env,api["inference"],p,s,inv,
        zero=z,horizon=rt.DIAG_HORIZON,diagnostic=True,dynamic_zero=True,normalize=norm))
    separate_jit = jax.jit(lambda p,s:scan(jax,jp,env,api["inference"],p,s,inv,
        zero=True,horizon=rt.DIAG_HORIZON,diagnostic=True,normalize=norm))
    common, separate = None, None
    rows, comparisons, resets = [], [], []
    for ci, command in enumerate(rt.COMMANDS):
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(rt.SEED),ci),rt.REPEATS)
        init = reset(keys)
        abi.require(np.all(np.asarray(init.info["steps"]) == 0) and
                    np.all(np.asarray(init.info["truncation"]) == 0), "RESET_CLOCK")
        validate_initial_observation(jax.tree_util.tree_map(lambda x:x[0],init),jp)
        cmd = jp.asarray(command,jp.float32)
        init = jax.vmap(lambda s:patch_obs_and_info(s,cmd,jp))(init)
        abi.check_observation(jax.device_get(init.obs),np.broadcast_to(np.asarray(cmd),(rt.REPEATS,3)))
        abi.require(np.all(np.asarray(init.metrics["terrain_valid"]) == 1) and
                    np.min(np.asarray(init.metrics["terrain_min_plane_dist"])) >= -.08,"LM_RESET")
        shared = {k:np.asarray(v) for k,v in dict(initial_qpos=init.data.qpos,
            initial_qvel=init.data.qvel,initial_obs=init.obs["state"],
            initial_privileged_obs=init.obs["privileged_state"]).items()}
        witness = dict(command=list(command),digests={k:terrain.sha(v.tobytes()) for k,v in shared.items()})
        resets.append(dict(**witness,historical_reset_exact=
            witness == plan["retained_lm1"]["shared_reset_witnesses"][ci]))
        observed = jax.device_get(actor_probe(params,init.obs))
        exact = all(np.isfinite(v).all() for v in observed.values()) and all(
            np.asarray(observed[a]).tobytes() == np.asarray(observed[b]).tobytes()
            for a,b in (("raw","effective"),("base_target","zero_target")))
        probe_receipt = emit_trace("actor_probe_%02d"%ci,observed)
        emit("actor_probe_%02d"%ci,dict(command=list(command),exact=bool(exact),trace=probe_receipt))
        abi.require(exact,"DIAG_ACTOR_BOUNDARY")
        if common is None:
            # Compile once, then call the very same executable on A1/A2/B1.
            # XLA can erase the identity cond; that is not an independent implementation.
            lower_a = common_jit.lower(params,init,jp.asarray(False))
            lower_b = separate_jit.lower(params,init)
            common, separate = lower_a.compile(), lower_b.compile()
            emit("executables",dict(common_lowered_sha256=terrain.sha(lower_a.as_text().encode()),
                separate_lowered_sha256=terrain.sha(lower_b.as_text().encode()),
                common_modes=["A1","A2","B1"],separate_modes=["B2"],
                same_compiled_object_common=True,diagnostic_instrumentation=True,
                legacy_executable_replay=False))
        outputs = {}
        for mi, mode in enumerate(rt.DIAG_MODES):
            name = "batch_%02d"%(ci*len(rt.DIAG_MODES)+mi)
            emit(name+"_dispatch",dict(policy=mode,command=list(command),episodes=rt.REPEATS,
                charged_controls=rt.REPEATS*rt.DIAG_HORIZON,shared_reset=witness))
            if mode == "B2":
                out = jax.device_get(separate(params,init))
            else:
                out = jax.device_get(common(params,init,jp.asarray(mode=="B1")))
            for k,v in shared.items():
                abi.exact_array(v,out[k],"DIAG_SHARED_"+k)
            batch_rows = diagnostic_rows(out,mode,command)
            receipt = emit_trace(name+"_trace",dict(out["ticks"],**shared,
                lane_invalid=out["invalid"],lane_survived=out["survived"]))
            emit(name+"_result",dict(rows=batch_rows,trace=receipt,shared_reset_exact=True))
            rows.extend(batch_rows)
            if not all(not r["invalid"] and r["boundary_exact"] for r in batch_rows):
                return dict(status="STOP_TECHNICAL",reason="DIAG_INVALID_OR_BOUNDARY",rows=rows,
                    optimizer_updates=0,training_transitions=0,scientific_acceptance=False,parent_selected=None,
                    typed_restore_verified=True)
            outputs[mode] = out
        for a,b in (("A1","A2"),("A1","B1"),("B1","B2")):
            comparisons.extend(diagnostic_pairs(outputs[a],outputs[b],command,a+"_"+b))
        emit("comparison_%02d"%ci,dict(command=list(command),comparisons=comparisons[-rt.REPEATS*3:]))
    abi.require(len(rows)==128 and sum(x["dispatched_controls"] for x in rows)==rt.DIAG_CAP,"DIAG_BUDGET")
    return dict(status="COMPLETE_DIAGNOSTIC",rows=rows,comparisons=comparisons,
        shared_reset_witnesses=resets,inventory=inv,typed_restore_verified=True,
        optimizer_updates=0,training_transitions=0,scientific_acceptance=False,parent_selected=None,
        full_horizon_equivalence_tested=False)


# LM1 confirmation: unchanged full-horizon metrics, with baseline repeatability.
RESET_FIELDS=("initial_qpos","initial_qvel","initial_obs","initial_privileged_obs")
CONFIRM_FLAGS=("numeric_ok","applied_ok","command_ok","push_ok","clock_ok","target_ok")
CONFIRM_METRICS=(
    ("tracking_rmse",(.001,.001,.001)),
    ("palm_world_speed_p95",.002),("palm_torso_speed_p95",.002),
    ("palm_world_angular_speed_p95",.005),("palm_torso_angular_speed_p95",.005),
    ("joint_applied_force_abs_p95",.01),("actuator_force_abs_p95",.01),
    ("upper_body.torso_gyro_xy_rms",.005),
    ("upper_body.torso_world_accel_z_rms",.01),("upper_body.torso_world_accel_z_p95",.01),
)
CONFIRM_TRACE_FIELDS=set(CONFIRM_FLAGS)|{
    "tracking_x2","tracking_y2","tracking_yaw2","slip","height","ctrl_excess","min_plane_dist",
    "requested_targets","joint_excess","torso_gyro_xy","torso_world_accel_z","palm_world_speed",
    "palm_torso_speed","palm_world_angular_speed","palm_torso_angular_speed","actuator_force",
    "joint_applied_force","joint_directional_utilization","joint_margin","applied_excess",
    "world_displacement_delta","raw_action","effective_action","post_done","valid","attempted","fault"}


def confirmation_rows(out,mode,cmd):
    t=out["ticks"]
    abi.require(set(t)==CONFIRM_TRACE_FIELDS and
        all(v.shape[:2]==(rt.HORIZON,rt.REPEATS) for v in t.values()) and
        t["raw_action"].shape==t["effective_action"].shape==t["requested_targets"].shape==
            (rt.HORIZON,rt.REPEATS,29) and
        t["raw_action"].dtype==t["effective_action"].dtype==np.float32,
        "CONFIRM_TRACE_SCHEMA")
    attempted,valid,fault=(t[k] for k in ("attempted","valid","fault"))
    abi.require(all(t[k].shape==(rt.HORIZON,rt.REPEATS) and t[k].dtype==bool
        for k in (*CONFIRM_FLAGS,"attempted","valid","fault")) and
        t["post_done"].shape==attempted.shape,"CONFIRM_TRACE_FLAGS")
    good=np.logical_and.reduce([t[k] for k in CONFIRM_FLAGS])
    abi.require(attempted[0].all() and np.array_equal(valid,attempted&good) and
        np.array_equal(fault,attempted&~good) and
        np.array_equal(attempted[1:],valid[:-1]&(t["post_done"][:-1]==0)) and
        np.array_equal(out["invalid"],fault.any(axis=0)) and
        np.array_equal(out["survived"],valid[-1]&(t["post_done"][-1]==0)&~fault.any(axis=0)),
        "CONFIRM_TRACE_REPLAY")
    same=bitwise_ticks(t["raw_action"],t["effective_action"])
    rr=episode_rows(out,mode,cmd)
    for i,r in enumerate(rr): r["boundary_exact"]=bool(same[:,i][attempted[:,i]].all())
    return rr


def confirmation_comparison(rows):
    """Preserve old pair gates; prospective triplet-level equivalence, not promotion.

    For each metric component, scale by max(old absolute epsilon, 1% of the
    paired baseline mean). Use signed B1-minus-baseline-mean and excess of the
    mean absolute B1-to-each-A distance over A1-to-A2 distance. Distance is the
    worst component within a metric group. Resample whole matched triplets
    within each of four command strata, never controls or individual modes.
    """
    by={(r["policy"],tuple(r["command"]),r["seed_index"]):r for r in rows}
    abi.require(len(rows)==len(by)==96 and set(by)=={
        (m,c,i) for m in rt.CONFIRM_MODES for c in rt.COMMANDS for i in range(rt.REPEATS)},
        "CONFIRM_COMPARISON_COVERAGE")
    old={}
    for a,b in (("A1","A2"),("A1","B1"),("A2","B1")):
        r=[dict(x,policy="R38" if x["policy"]==a else "R38_ZERO")
            for x in rows if x["policy"] in (a,b)]
        z=zero_comparison(r)
        old[a+"_"+b]=dict(pass_count=sum(y["equivalent"] for y in z["checks"]),
            denominator=32,all_equivalent=z["all_predeclared_metrics_equivalent"],checks=z["checks"])
    survival={m:sum(r["survived"] and r["active_controls"]==rt.HORIZON
        for r in rows if r["policy"]==m) for m in rt.CONFIRM_MODES}
    hard=all(r["finite"] and not r["invalid"] and r["boundary_exact"] and
        r["survived"] and r["active_controls"]==rt.HORIZON and r["attempted_controls"]==rt.HORIZON
        and not any(r["fault_counts"].values()) for r in rows)
    result=dict(legacy_equivalence=old,survival=survival,hard_gates_pass=hard,
        inference=rt.confirm_contract()["inference"],metrics={},
        evidence_gate="HOLD_INCOMPLETE_HORIZON_OR_TECHNICAL",scientific_acceptance=False)
    if not hard:return result
    n=len(rt.COMMANDS)*rt.REPEATS
    rng=np.random.default_rng(rt.CONFIRM_BOOTSTRAP_SEED)
    index=(rng.integers(0,rt.REPEATS,(rt.CONFIRM_BOOTSTRAP_SAMPLES,len(rt.COMMANDS),rt.REPEATS))+
        np.arange(len(rt.COMMANDS))[None,:,None]*rt.REPEATS).reshape(rt.CONFIRM_BOOTSTRAP_SAMPLES,n)
    def get(r,k):
        for part in k.split("."):r=r[part]
        return np.atleast_1d(np.asarray(r,np.float64))
    for k,eps in CONFIRM_METRICS:
        a,b,c=(np.stack([get(by[(m,cmd,i)],k) for cmd in rt.COMMANDS for i in range(rt.REPEATS)])
            for m in rt.CONFIRM_MODES)
        abi.require(np.isfinite([a,b,c]).all(),"CONFIRM_METRIC_FINITE")
        center=(a+b)*.5
        scale=np.maximum(eps,.01*np.abs(center))
        signed=(c-center)/scale
        baseline=np.max(np.abs(a-b)/scale,axis=1)
        adapter=(np.max(np.abs(c-a)/scale,axis=1)+np.max(np.abs(c-b)/scale,axis=1))*.5
        excess=adapter-baseline
        lo,hi=np.quantile(signed[index].mean(axis=1),[.05,.95],axis=0)
        upper=float(np.quantile(excess[index].mean(axis=1),.95))
        signed_pass=bool(np.all(lo>=-1.) and np.all(hi<=1.))
        excess_pass=upper<=1.
        result["metrics"][k]=dict(absolute_epsilon=np.asarray(eps).tolist(),
            signed_mean_margin_units=signed.mean(axis=0).tolist(),
            signed_ci90_lower=lo.tolist(),signed_ci90_upper=hi.tolist(),signed_pass=signed_pass,
            baseline_abs_distance_mean=float(baseline.mean()),
            adapter_abs_distance_mean=float(adapter.mean()),excess_mean=float(excess.mean()),
            excess_upper95=upper,excess_pass=excess_pass,
            by_command=[dict(command=list(cmd),baseline_mean=float(baseline[j*rt.REPEATS:(j+1)*rt.REPEATS].mean()),
                adapter_mean=float(adapter[j*rt.REPEATS:(j+1)*rt.REPEATS].mean()),
                excess_mean=float(excess[j*rt.REPEATS:(j+1)*rt.REPEATS].mean())) for j,cmd in enumerate(rt.COMMANDS)])
    result["evidence_gate"]=("REPEATABILITY_AWARE_PASS_REVIEW_REQUIRED" if
        all(v["signed_pass"] and v["excess_pass"] for v in result["metrics"].values())
        else "HOLD_REPEATABILITY_AWARE_EQUIVALENCE")
    return result


def evaluate_confirm(api,plan,root,*,emit=None,emit_trace=None):
    abi.require(rt.NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True,"NATIVE_HOLD")
    abi.require(all(plan[k]==v for k,v in rt.confirm_contract().items()) and
        callable(emit) and callable(emit_trace),"CONFIRM_CONTRACT")
    from research.active_recovery import terrain_runtime as terrain
    from m434_manual_command_viewer import patch_obs_and_info,validate_initial_observation
    api,env,inv=_prepare_eval(api,plan,root,emit)
    abi.require(terrain.sha(terrain.canonical(inv))==
        plan["retained_diag"]["receipts"]["compiled_inventory.json"]["sha256"],"CONFIRM_COMPILED_DRIFT")
    jax,jp=api["jax"],api["jp"]
    params=api["policies"]["R38"]
    reset=jax.jit(jax.vmap(env.reset))
    runner=jax.jit(lambda p,s,z:scan(jax,jp,env,api["inference"],p,s,inv,
        zero=z,horizon=rt.HORIZON,dynamic_zero=True,confirmation=True))
    executable=None
    rows,resets=[],[]
    for ci,cmd in enumerate(rt.COMMANDS):
        keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(rt.SEED),ci),rt.REPEATS)
        init=reset(keys)
        abi.require(np.all(np.asarray(init.info["steps"])==0) and
            np.all(np.asarray(init.info["truncation"])==0),"RESET_CLOCK")
        validate_initial_observation(jax.tree_util.tree_map(lambda x:x[0],init),jp)
        command=jp.asarray(cmd,jp.float32)
        init=jax.vmap(lambda s:patch_obs_and_info(s,command,jp))(init)
        abi.check_observation(jax.device_get(init.obs),np.broadcast_to(np.asarray(command),(rt.REPEATS,3)))
        abi.require(np.all(np.asarray(init.metrics["terrain_valid"])==1) and
            np.min(np.asarray(init.metrics["terrain_min_plane_dist"]))>=-.08,"LM_RESET")
        shared={k:np.asarray(v) for k,v in dict(initial_qpos=init.data.qpos,initial_qvel=init.data.qvel,
            initial_obs=init.obs["state"],initial_privileged_obs=init.obs["privileged_state"]).items()}
        witness=dict(command=list(cmd),digests={k:terrain.sha(v.tobytes()) for k,v in shared.items()})
        prior=plan["retained_diag"]["shared_reset_witnesses"][ci]
        resets.append(dict(**witness,historical_diag_reset_exact=witness==
            {k:prior[k] for k in ("command","digests")}))
        if executable is None:
            lower=runner.lower(params,init,jp.asarray(False))
            executable=lower.compile()
            emit("executables",dict(modes=list(rt.CONFIRM_MODES),same_compiled_object=True,
                lowered_sha256=terrain.sha(lower.as_text().encode()),identity_cond_may_be_elided=True))
        first=None
        for mi,mode in enumerate(rt.CONFIRM_ORDER[ci]):
            name="batch_%02d"%(ci*len(rt.CONFIRM_MODES)+mi)
            emit(name+"_dispatch",dict(policy=mode,command=list(cmd),episodes=rt.REPEATS,
                charged_controls=rt.REPEATS*rt.HORIZON,shared_reset=witness))
            out=jax.device_get(executable(params,init,jp.asarray(mode=="B1")))
            for k,v in shared.items():abi.exact_array(v,out[k],"CONFIRM_SHARED_"+k)
            batch=confirmation_rows(out,mode,cmd)
            receipt=emit_trace(name+"_trace",dict(out["ticks"],**shared,
                lane_invalid=out["invalid"],lane_survived=out["survived"]))
            emit(name+"_result",dict(rows=batch,trace=receipt,shared_reset_exact=True))
            rows.extend(batch)
            abi.require(all(not r["invalid"] and r["boundary_exact"] for r in batch),"CONFIRM_INVALID_OR_BOUNDARY")
            f={k:out["ticks"][k][0] for k in ("raw_action","effective_action","requested_targets")}
            if first is None:first=f
            else:
                for k in first:abi.exact_array(first[k],f[k],"CONFIRM_FIRST_ACTION")
    comparison=confirmation_comparison(rows)
    return dict(status="COMPLETE_CONFIRMATION",typed_restore_verified=True,inventory=inv,
        optimizer_updates=0,training_transitions=0,scientific_acceptance=False,parent_selected=None,
        full_horizon_equivalence_tested=comparison["hard_gates_pass"],rows=rows,shared_reset_witnesses=resets,
        confirmation=comparison)
