"""Held native candidate for LM1. No executable dispatch in this source GO.

This uses the terrain constructor, historical metric channel and shared reset
pattern, but needs a separate scan to observe palms, torso and force before
terminal masking. Nominal flat/no push; zero optimizer and no AutoReset.
Actual MJX compilation, typed restore and resource admission remain HOLD.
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


def scan(jax, jp, env, inference, params, init, inventory, *, zero):
    """Same reset leaves for all modes; active terminal tick included once.

    All 500 control dispatches are charged; dead lanes' computational dummy
    transitions are never included in the metrics, success or exposure.
    """
    n = init.data.qpos.shape[0]
    vstep = jax.vmap(env.step)
    telemetry = jax.vmap(lambda s, t: _telemetry(jp, env, inventory, s, t))
    policy = inference(params, deterministic=True)
    def choose(mask, a, b):
        return jax.tree_util.tree_map(lambda x, y: jp.where(
            mask.reshape(mask.shape+(1,)*(x.ndim-mask.ndim)), x, y), a, b)
    def one(carry, _):
        state, active, invalid = carry
        safe = choose(active, state, init)
        raw, _ = policy(safe.obs, jax.random.PRNGKey(0))
        action = abi.zero_boundary(raw) if zero else raw
        # No stochastic sampling or post-add clipping. Preserve original ctrl.
        next_state = vstep(safe, action)
        vals = telemetry(safe, next_state)
        numeric_ok = ((next_state.metrics["terrain_valid"] == 1) &
                      jp.all(jp.isfinite(action), axis=-1))
        for v in vals.values():
            numeric_ok &= jp.all(jp.reshape(jp.isfinite(v), (n, -1)), axis=-1)
        command_ok = jp.all(next_state.info["command"] == safe.info["command"], axis=-1)
        command_ok &= jp.all(next_state.obs["state"][:, 9:12] == safe.info["command"], axis=-1)
        command_ok &= jp.all(next_state.obs["privileged_state"][:, 9:12] == safe.info["command"], axis=-1)
        push_ok = jp.all(next_state.info["push"] == 0, axis=-1)
        vals["numeric_ok"] = numeric_ok
        vals["command_ok"] = command_ok
        vals["push_ok"] = push_ok
        good = numeric_ok & vals["applied_ok"] & command_ok & push_ok
        valid = active & good
        invalid |= active & ~good
        vals["valid"] = valid
        vals["attempted"] = active
        vals["fault"] = active & ~good
        return (choose(valid, next_state, state), valid & (next_state.done == 0), invalid), vals
    start = (init, jp.ones(n, bool), jp.zeros(n, bool))
    (end, active, invalid), ticks = jax.lax.scan(one, start, None, length=rt.HORIZON)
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
                if k not in ("valid", "attempted", "fault", "applied_ok", "numeric_ok", "command_ok", "push_ok")}
        row = dict(policy=mode, command=list(command), seed_index=i, active_controls=count,
                   attempted_controls=int(ticks["attempted"][:, i].sum()),
                   dispatched_controls=rt.HORIZON,
                   finite=bool(np.all(np.asarray(ticks["numeric_ok"][:, i])[ticks["attempted"][:, i]])),
                   invalid=f, fault_counts={key:int(np.sum(ticks["attempted"][:, i] & ~ticks[key][:, i]))
                      for key in ("numeric_ok", "applied_ok", "command_ok", "push_ok")},
                   survived=bool(output["survived"][i]) and count == rt.HORIZON and not f)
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


def evaluate_held(api, plan, root):
    """Prepared binding only; no CLI path and immutable HOLD before imports.

    A future reviewed supervisor must authenticate the plan, check idle GPU,
    enforce watchdog/VRAM and atomically persist staged receipts before this
    entry is made callable. No runtime authorization exists in LM1 source GO.
    """
    abi.require(rt.NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True, "NATIVE_HOLD")
    from research.active_recovery import terrain_recovery as tr, terrain_runtime as terrain
    from m434_manual_command_viewer import patch_obs_and_info, validate_initial_observation
    api = rt.typed_restore_held(api, plan)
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
    reset = jax.jit(jax.vmap(env.reset))
    rows, witnesses = [], []
    for ci, command in enumerate(rt.COMMANDS):
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(rt.SEED), ci), rt.REPEATS)
        init = reset(keys)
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
        for mode in rt.POLICIES:
            params = api["policies"]["M37" if mode == "M37" else "R38"]
            run = jax.jit(lambda p, s: scan(jax, jp, env, api["inference"], p, s, inventory,
                                           zero=mode == "R38_ZERO"))
            out = jax.device_get(run(params, init))
            for k, v in shared.items():
                abi.exact_array(v, out[k], "SHARED_" + k)
            rows.extend(episode_rows(out, mode, command))
            if np.any(out["invalid"]):
                return dict(status="STOP_TECHNICAL", reason="NATIVE_INVALID",
                    rows=rows, shared_reset_witnesses=witnesses, inventory=inventory,
                    training_transitions=0, optimizer_updates=0, scientific_acceptance=False,
                    parent_selected=None)
    abi.require(len(rows) == 96 and sum(r["dispatched_controls"] for r in rows) == 48000,
                "EVAL_BUDGET")
    return dict(status="COMPLETE_EVALUATION", rows=rows, shared_reset_witnesses=witnesses, inventory=inventory,
                zero_comparison=zero_comparison(rows), training_transitions=0, optimizer_updates=0,
                scientific_acceptance=False, parent_selected=None)
