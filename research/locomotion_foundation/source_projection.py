"""Held LF0 source projection; compiles text only, never executes or imports native."""
import ast
import hashlib
import json
import sys
from importlib.machinery import PathFinder
from pathlib import Path

JOYSTICK_SHA256 = '9d3b6d04fbc86c99f1ebf69bb7e3fc7ae11dbd8588ec3fd2daf4d8e28a41a5a4'
# Exact anchors from pinned Playground; no historical file is modified.
ANCHORS = (
    ("class Joystick(g1_base.G1Env):\n  \"\"\"Track a joystick command.\"\"\"",
     "class LF0Joystick(g1_base.G1Env):\n  \"\"\"HELD projection: requires a separately qualified LF0 binding.\"\"\"\n\n  def _lf0_assign(self, rng):\n    raise NotImplementedError('LF0 assignment binding is held')\n\n  def _lf0_advance(self, info, closed):\n    raise NotImplementedError('LF0 command lifecycle binding is held')\n\n  def _lf0_targets(self, action):\n    raise NotImplementedError('LF0 compiled actuator binding is held')\n\n  def _lf0_contact_slip(self, data, contact):\n    raise NotImplementedError('LF0 native contact witness binding is held')"),
    ("          enable=True,\n",
     "          enable=False,\n"),
    ("    cmd = self.sample_command(cmd_rng)\n",
     "    assignment, cmd = self._lf0_assign(cmd_rng)\n"),
    ("        \"command\": cmd,\n",
     "        \"command\": cmd,\n        \"lf0_assignment\": assignment,\n"),
    ("        \"motor_targets\": jp.zeros(self.mjx_model.nu),\n",
     "        \"motor_targets\": qpos[7:],\n"),
    ("    obs = self._get_obs(data, info, contact)\n    reward, done = jp.zeros(2)",
     "    info[\"last_contact\"] = contact\n    obs = self._get_obs(data, info, contact)\n    reward, done = jp.zeros(2)"),
    ("    motor_targets = self._default_pose + action * self._config.action_scale\n",
     "    motor_targets = self._lf0_targets(action)\n"),
    ("    obs = self._get_obs(data, state.info, contact)\n    done = self._get_termination(data)",
     "    done = self._get_termination(data)"),
    ("    state.info[\"rng\"], cmd_rng = jax.random.split(state.info[\"rng\"])\n    state.info[\"command\"] = jp.where(\n        state.info[\"step\"] > 500,\n        self.sample_command(cmd_rng),\n        state.info[\"command\"],\n    )\n    state.info[\"step\"] = jp.where(\n        done | (state.info[\"step\"] > 500),\n        0,\n        state.info[\"step\"],\n    )\n",
     "    closed = done | (state.info[\"step\"] >= self._config.episode_length)\n    state.info[\"lf0_assignment\"], state.info[\"command\"] = self._lf0_advance(\n        state.info, closed\n    )\n"),
    ("    state.info[\"swing_peak\"] *= ~contact\n    for k, v in rewards.items():",
     "    state.info[\"swing_peak\"] *= ~contact\n    obs = self._get_obs(data, state.info, contact)\n    for k, v in rewards.items():"),
    ("        cmd[1] > 0.1,",
     "        jp.abs(cmd[1]) > 0.1,"),
    ("    del info  # Unused.\n    body_vel = self.get_global_linvel(data, \"pelvis\")[:2]\n    reward = jp.sum(jp.linalg.norm(body_vel, axis=-1) * contact)\n    return reward",
     "    del info  # Unused.\n    return self._lf0_contact_slip(data, contact)"),
)


def replace_unique(source, old, new):
    if source.count(old) != 1:
        raise ValueError('projection anchor mismatch: ' + old[:80])
    return source.replace(old, new, 1)


def project_joystick(raw):
    """Check bytes, exact anchors, AST and compilation; never execute output.

    The four missing bindings deliberately raise; the new route has no
    constructor/loader/dispatcher authority. Source reward precedes next
    command, phase/last action/contact lifecycle precedes next observation.
    Closed-state command retention and fresh reset are obligations of the
    future binding/wrapper, not claimed by this projection.
    """
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != JOYSTICK_SHA256:
        raise ValueError('joystick source identity')
    source = raw.decode('utf-8')
    for old, new in ANCHORS:
        source = replace_unique(source, old, new)
    ast.parse(source)
    compile(source, '<held-lf0-projection>', 'exec')
    return source


# Additional held integration projection, separate from historical 12-anchor receipt.
BINDING_ANCHORS = (
    ("    data = mjx_env.step(\n        self.mjx_model, state.data, motor_targets, self.n_substeps\n    )", "    data, substeps = self._lf0_step_evidence(state.data, motor_targets)\n    state.info[\"lf0_substeps\"] = substeps"),
    ("    info = {\n", "    reset_slip, reset_valid, reset_load, reset_by_foot = self._lf0_slip_witness(data)\n    reset_physical = self._lf0_physical_sample(data)\n    info = {\n"),
    ("        \"lf0_assignment\": assignment,\n", "        \"lf0_assignment\": assignment,\n        \"lf0_used_command\": cmd,\n        \"lf0_slip\": reset_slip,\n        \"lf0_contact_valid\": reset_valid,\n        \"lf0_load_bw\": reset_load,\n        \"lf0_slip_by_foot\": reset_by_foot,\n        \"lf0_physical\": reset_physical,\n        \"lf0_substeps\": self._lf0_empty_substeps(reset_physical),\n"),
    ("    state.info[\"motor_targets\"] = motor_targets\n", "    integrated_data = data\n    data = self._lf0_forward_view(integrated_data)\n    state.info[\"motor_targets\"] = motor_targets\n    state.info[\"lf0_used_command\"] = state.info[\"command\"]\n"),
    ("    contact_filt = contact | state.info[\"last_contact\"]\n", "    slip, slip_valid, load_bw, slip_by_foot = self._lf0_slip_witness(data)\n    state.info[\"lf0_slip\"] = slip\n    state.info[\"lf0_contact_valid\"] = slip_valid\n    state.info[\"lf0_load_bw\"] = load_bw\n    state.info[\"lf0_slip_by_foot\"] = slip_by_foot\n    state.info[\"lf0_physical\"] = self._lf0_physical_sample(data)\n    contact_filt = contact | state.info[\"last_contact\"]\n"),
    ("        \"feet_slip\": self._cost_feet_slip(data, contact, info),", "        \"feet_slip\": info[\"lf0_slip\"],"),
    ("    state = state.replace(data=data, obs=obs, reward=reward, done=done)", "    state = state.replace(data=integrated_data, obs=obs, reward=reward, done=done)"),
)


FIXTURE_ANCHORS = (
    ("  def reset(self, rng: jax.Array) -> mjx_env.State:",
     "  def reset(self, rng: jax.Array, fixture_scale=None) -> mjx_env.State:"),
    ("    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])",
     "    if fixture_scale is not None:\n      qpos = self._init_q.at[7:].set(self._init_q[7:] * fixture_scale)\n      qvel = jp.zeros(self.mjx_model.nv)\n    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])"),
    ('        "lf0_assignment": assignment,',
     '        "lf0_assignment": assignment,\n        "lf0_fixture_terminal": jp.array(False),\n        "lf0_native_done": jp.array(False),'),
    ("    done = self._get_termination(data)",
     '    native_done = self._get_termination(data)\n    state.info["lf0_native_done"] = native_done\n    done = native_done | state.info["lf0_fixture_terminal"]'),
)


RAW_EVIDENCE_ANCHORS=(
    ("    reset_slip, reset_valid, reset_load, reset_by_foot = self._lf0_slip_witness(data)",
     "    reset_slip, reset_valid, reset_load, reset_by_foot, reset_detail = self._lf0_slip_evidence(data)"),
    ('        "lf0_slip": reset_slip,',
     '        "lf0_slip": reset_slip,\n        "lf0_contact_detail": reset_detail,\n        "lf0_reward_raw": {k: jp.zeros(()) for k in self._config.reward_config.scales.keys()},'),
    ("    slip, slip_valid, load_bw, slip_by_foot = self._lf0_slip_witness(data)",
     "    slip, slip_valid, load_bw, slip_by_foot, contact_detail = self._lf0_slip_evidence(data)\n    state.info['lf0_contact_detail'] = contact_detail"),
    ("    rewards = {\n        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()",
     "    state.info['lf0_reward_raw'] = dict(rewards)\n    rewards = {\n        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()"),
)


def project_bound_joystick(raw):
    source=project_joystick(raw)
    for old,new in BINDING_ANCHORS:
        source=replace_unique(source,old,new)
    ast.parse(source)
    compile(source,'<held-bound-lf0-projection>','exec')
    return source


def project_fixture_joystick(raw, *, canonical_control=False):
    """Exact fixture projection; explicit WP4 held host finalization only.

    The optional callback must supply independently admitted raw/evaluated Data
    and LF0 substep evidence from the same complete control. It is not a native
    authority or a JIT/vmap-compatible dynamics provider.
    """
    if type(canonical_control) is not bool:
        raise ValueError('WP4 canonical control projection scope')
    source=project_bound_joystick(raw)
    for old,new in FIXTURE_ANCHORS+RAW_EVIDENCE_ANCHORS:
        source=replace_unique(source,old,new)
    if canonical_control:
        old='  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:\n'
        source=replace_unique(source,old,
            '  def step(self, state: mjx_env.State, action: jax.Array, *, control) -> mjx_env.State:\n'
            '    if not callable(control):\n'
            '      raise ValueError("WP4 held control provider required")\n'
            '    state = state.replace(info=dict(state.info), metrics=dict(state.metrics))\n')
        old=('    data, substeps = self._lf0_step_evidence(state.data, motor_targets)\n'
             '    state.info["lf0_substeps"] = substeps\n'
             '    integrated_data = data\n'
             '    data = self._lf0_forward_view(integrated_data)\n'
             '    state.info["motor_targets"] = motor_targets\n')
        source=replace_unique(source,old,
            '    views, substeps = control(state.data, motor_targets)\n'
            '    if (type(views) is not dict or set(views) != {"raw", "evaluated"}\n'
            '        or views["raw"] is None or views["evaluated"] is None\n'
            '        or type(substeps) is not dict or not bool(substeps["count"] == self.n_substeps)\n'
            '        or self.n_substeps != 10 or not bool(substeps["finite"])):\n'
            '      raise ValueError("WP4 incomplete canonical control")\n'
            '    integrated_data, data = views["raw"], views["evaluated"]\n'
            '    if (integrated_data.ctrl.shape != motor_targets.shape\n'
            '        or integrated_data.ctrl.dtype != motor_targets.dtype\n'
            '        or integrated_data.ctrl.dtype != data.ctrl.dtype\n'
            '        or integrated_data.qvel.dtype != data.qvel.dtype\n'
            '        or not bool(jp.array_equal(integrated_data.ctrl, data.ctrl))\n'
            '        or not bool(jp.array_equal(integrated_data.qvel, data.qvel))):\n'
            '      raise ValueError("WP4 inconsistent canonical terminal views")\n'
            '    state.info["lf0_substeps"] = substeps\n'
            '    state.info["motor_targets"] = integrated_data.ctrl\n')
    ast.parse(source)
    compile(source,'<held-fixture-lf0-projection>','exec')
    return source


PPO_SHA256 = 'e20613d42bf0868a13003e0312998816cc8d3593bb5ccaf9f1d070fd09c44bd7'
PPO_AUDIT_ANCHORS = (
    "policy=ppo_network.policy_network.init(key_policy)",
    "value=ppo_network.value_network.init(key_value)",
    "optimizer_state=optimizer.init(init_params)",
    "normalizer_params=running_statistics.init_state(",
    "env_steps=0,",
    "restore_checkpoint_path is not None",
    "normalizer_params = running_statistics.update(",
    "length=num_updates_per_batch,",
    "(training_state, state, _), loss_metrics = jax.lax.scan(",
)


def audit_ppo(raw):
    """Pin and compile the unmodified upstream trainer; not a scratch route."""
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest()!=PPO_SHA256:
        raise ValueError('PPO source identity')
    source=raw.decode('utf-8')
    for anchor in PPO_AUDIT_ANCHORS:
        if source.count(anchor)!=1:
            raise ValueError('PPO audit anchor: '+anchor)
    ast.parse(source)
    compile(source,'<pinned-ppo-audit>','exec')
    return dict(source_sha256=PPO_SHA256,anchor_count=len(PPO_AUDIT_ANCHORS),
                restore_path_present=True,actual_scratch_route=False,
                normalization_before_sgd=True,epoch_inner_key_discarded=True)


def config_digest(config):
    """Canonical effective config identity (including noise and every reward)."""
    values=config.to_dict() if hasattr(config,'to_dict') else config
    if type(values) is not dict:
        raise ValueError('LF0 config schema')
    raw=json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def prepare_native_source():
    """Read-only exact installed-source preparation; no native imports or exec."""
    from .source_inventory import inventory
    receipt=inventory()
    if receipt['reasons']:
        raise ValueError('LF0 source/asset identity: '+str(receipt['reasons']))
    row=receipt['packages']['mujoco_playground']['_src/locomotion/g1/joystick.py']
    path=Path(row['path']).resolve()
    raw=path.read_bytes()
    source=project_bound_joystick(raw)
    digest=hashlib.sha256(source.encode('utf-8')).hexdigest()
    return dict(source=source,source_path=str(path),projection_sha256=digest,
                asset_root=str(path.parents[3]),inventory=receipt,
                native_verified=False,runtime_authorized=False)


def review_installed():
    spec = PathFinder.find_spec('mujoco_playground', sys.path)
    if spec is None or not spec.origin:
        raise ValueError('Playground source missing')
    path = Path(spec.origin).resolve().parent / '_src/locomotion/g1/joystick.py'
    raw = path.read_bytes()
    source = project_joystick(raw)
    bound = project_bound_joystick(raw)
    br = PathFinder.find_spec('brax', sys.path)
    if br is None or not br.origin:
        raise ValueError('Brax source missing')
    ppo = audit_ppo((Path(br.origin).resolve().parent / 'training/agents/ppo/train.py').read_bytes())
    return dict(ppo_audit=ppo,bound_projection_sha256=hashlib.sha256(bound.encode()).hexdigest(),binding_anchor_count=len(BINDING_ANCHORS),status='HELD_SOURCE_PROJECTION_ONLY', source_sha256=JOYSTICK_SHA256,
                projected_sha256=hashlib.sha256(source.encode()).hexdigest(),
                anchor_count=len(ANCHORS), candidate_bindings=['assignment','advance','targets','contact_slip','fresh_reset_wrapper'],
                missing_bindings=['authorized_loader','native_parity','independent_persisted_reader'],
                native_verified=False,numerical_approved=False,runtime_authorized=False)


if __name__ == '__main__':
    print(json.dumps(review_installed(), sort_keys=True, indent=2))


# R4 extension is applied only AFTER the frozen base projection is verified.
# It does not replace the contract's baseline projection digest.
def project_geometry_reset(source):
    if any(token in source for token in ('_lf0_align_reset', '_lf0_reset_geometry', 'lf0_reset_geometry')):
        raise ValueError('LF0 reset geometry projection already present')
    old='    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])'
    source=replace_unique(source,old,'    qpos, reset_geometry = self._lf0_align_reset(qpos)\n'+old)
    source=replace_unique(source,'    info = {\n','    reset_geometry = self._lf0_reset_geometry(data, reset_geometry, reset_load)\n    info = {\n')
    source=replace_unique(source,'        "lf0_assignment": assignment,','        "lf0_assignment": assignment,\n        "lf0_reset_geometry": reset_geometry,')
    ast.parse(source)
    compile(source,'<held-lf0-r4-reset-extension>','exec')
    return source


def project_dynamic_reset(source):
    """R6 after R4: retain original RNG draws; condition only base twist."""
    if 'lf0_sampled_qvel' in source or '["sampled_qvel"]' in source:
        raise ValueError('LF0 dynamic reset projection already present')
    old='    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])'
    source=replace_unique(source,old,
        '    lf0_sampled_qvel = qvel\n'
        '    qvel = qvel.at[:6].set(0)\n'+old)
    old='    reset_geometry = self._lf0_reset_geometry(data, reset_geometry, reset_load)'
    source=replace_unique(source,old,old+
        '\n    reset_geometry["sampled_qvel"] = lf0_sampled_qvel\n'
        '    reset_geometry["valid"] = (reset_geometry["valid"]\n'
        '        & jp.all(jp.isfinite(lf0_sampled_qvel))\n'
        '        & jp.all(jp.abs(lf0_sampled_qvel[:6]) <= .5)\n'
        '        & jp.all(lf0_sampled_qvel[6:] == 0)\n'
        '        & jp.all(data.qvel == 0))')
    ast.parse(source)
    compile(source,'<held-lf0-r6-dynamic-reset-extension>','exec')
    return source


def reset_extension_receipt(base,base_digest):
    if hashlib.sha256(base.encode()).hexdigest()!=base_digest:
        raise ValueError('LF0 R6 base projection drift')
    geometry=project_geometry_reset(base)
    effective=project_dynamic_reset(geometry)
    return dict(base_projection_sha256=base_digest,
                geometry_projection_sha256=hashlib.sha256(geometry.encode()).hexdigest(),
                effective_projection_sha256=hashlib.sha256(effective.encode()).hexdigest(),
                mode='LF0_GEOMETRY_ROOT_Z_ZERO_BASE_TWIST_V1')


def reset_extension_witness(base_digest):
    prepared=prepare_native_source()
    base=project_fixture_joystick(Path(prepared['source_path']).read_bytes())
    return reset_extension_receipt(base,base_digest)
