"""LM1 read-only host admission, no native/GPU dispatch, no optimizer.

A separately approved native source/plan is required after Lab receipts.
Existing terrain checkpoint reader and frozen network loader are reused;
legacy source files, markers and launchers are not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import interface as abi
from research.active_recovery import hard30 as h, terrain_runtime as terrain
from m462_typed_orbax_stage import checkpoint_parts

ROOT = Path(__file__).resolve().parents[2]
BASE = "555ccea21e4c00a585b46a9783191285c2ff58b1"
BRANCH = "experiment/iarl-v1-loco-manipulation"
MENAGERIE_PIN = "14ceccf557cc47240202f2354d684eca58ff8de4"
R38_POLICY = "360cba6a3db68c785f453091aa6d0d0a901a8d8cd27b1b71639874dbc3bde2f4"
R38_FULL = "2991ca3ec18dfab1f03470917ffe08950321096745651b2cbcebabb463048067"
COMMANDS = ((0., 0., 0.), (.2, 0., 0.), (0., .15, 0.), (0., 0., .25))
SEED = 2602101
HORIZON, REPEATS = 500, 8
POLICIES = ("M37", "R38", "R38_ZERO")
NATIVE_AUTHORIZED = False
ALLOWED_DIFF = {
    "AGENTS.md",
    *("docs/research_rules/" + n + ".md" for n in
      ("CORE_RULES", "CURRENT_STATE", "ACTIVE_EXPERIMENT", "TASK_LEDGER", "CHANGELOG", "EVIDENCE_INDEX")),
    *("research/loco_manipulation/" + n + ".py" for n in
      ("interface", "runtime", "evaluation", "test_lm1")),
}
LEGACY_PINS = {
    **h.SOURCE_BLOBS,
    "research/active_recovery/terrain_runtime.py": "ce5218cfcab093e4db4a3b30011bf46a502d2dd5",
    "research/active_recovery/terrain_recovery.py": "5fa0caf56ea0f3c7003592bda3f9c37c3f3a2ffa",
    "m434_manual_command_viewer.py": "1b606608d57f2a3a3ac60524f0855857ed7cdcf7",
}


def contract():
    return dict(schema="IARL_LM1_HELD_V1", branch=BRANCH, base=BASE,
        playground=abi.PLAYGROUND_PIN, menagerie=MENAGERIE_PIN,
        policy_modes=list(POLICIES), commands=[list(x) for x in COMMANDS],
        seed=SEED, repeats=REPEATS, horizon=HORIZON, eval_episodes=96,
        dispatched_controls_cap=48000, unique_reset_lanes=32,
        physics_dt=.002, ctrl_dt=.02, nominal_model=True, pushes_disabled=True,
        auto_reset=False, optimizer_updates=0, training_transitions=0,
        future_ppo_envs=8192, gpu_mib_cap=11673, watchdog_seconds=600,
        margins=dict(parent_tracking_linear_abs=.02, parent_tracking_yaw_abs=.03,
                     parent_tracking_relative=.10, zero_tracking_linear_abs=.001,
                     zero_tracking_yaw_abs=.001, zero_relative=.01,
                     zero_torso_accel_abs=.01, zero_angular_speed_abs=.005,
                     zero_linear_speed_abs=.002, zero_force_abs=.01,
                     joint_applied_force_abs_Nm=.001, joint_applied_force_rel=1e-5,
                     penetration_m=.08),
        r38_parent_provisional=True, scientific_acceptance=False,
        runtime_authorized=NATIVE_AUTHORIZED, parent_selected=None)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args],
                                   text=True, timeout=30).strip()


def assert_host():
    abi.require(not any(k in sys.modules for k in
                ("jax", "jaxlib", "mujoco", "brax", "flax", "optax")), "HOST_ONLY")


def source_check(root):
    root = Path(root).resolve(strict=True)
    abi.require(git(root, "symbolic-ref", "--short", "HEAD") == BRANCH, "WRONG_BRANCH")
    abi.require(not git(root, "status", "--porcelain", "--untracked-files=no"), "DIRTY_SOURCE")
    abi.require(git(root, "merge-base", BASE, "HEAD") == BASE, "BASE_LINEAGE")
    changed = set(git(root, "diff", "--name-only", BASE, "HEAD").splitlines())
    abi.require(changed <= ALLOWED_DIFF, "SCOPE_DIFF")
    for path, expected in LEGACY_PINS.items():
        p = root / path
        abi.require(p.is_file() and not p.is_symlink() and
                    abi.blob(p.read_bytes()) == expected, "LEGACY_BLOB_" + path)
    return dict(head=git(root, "rev-parse", "HEAD"), tree=git(root, "rev-parse", "HEAD^{tree}"))


def _unpack(raw):
    """Strict host decoder for the Flax msgpack ndarray/scalar encoding.

    No pickle, Flax/JAX import, device placement or optimizer restoration.
    Reject unrecognized extensions/chunking; the selected pins are small.
    Typed Flax restoration and exact serialization state-dict comparison are
    still mandatory in a separately authorized native worker.
    """
    import msgpack
    def ext(code, data):
        abi.require(code in (1, 3), "MSG_EXT")
        shape, dtype, buf = msgpack.unpackb(data, raw=False)
        dt = np.dtype(dtype)
        abi.require(dt.kind in "biuf" and dt.itemsize <= 8 and
                    isinstance(shape, (tuple, list)) and len(shape) <= 8 and
                    all(type(x) is int and 0 <= x <= 10000000 for x in shape) and
                    isinstance(buf, bytes), "MSG_ARRAY_SCHEMA")
        import math
        abi.require(math.prod(shape)*dt.itemsize == len(buf), "MSG_ARRAY_BYTES")
        return np.frombuffer(buf, dtype=dt).reshape(shape)
    return msgpack.unpackb(raw, raw=False, ext_hook=ext, strict_map_key=True)


def _f32(a, shape, label):
    a = np.asarray(a)
    abi.require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), label)
    return a


def _network(model, widths):
    abi.require(isinstance(model, dict) and set(model) == {"params"}, "NETWORK_PARAMS")
    params = model["params"]
    abi.require(set(params) == {f"hidden_{i}" for i in range(len(widths)-1)}, "NETWORK_LAYERS")
    for i, (n, m) in enumerate(zip(widths, widths[1:])):
        layer = params[f"hidden_{i}"]
        abi.require(set(layer) == {"kernel", "bias"}, "DENSE_SCHEMA")
        _f32(layer["kernel"], (n, m), "KERNEL")
        _f32(layer["bias"], (m,), "BIAS")


def policy_schema(raw, count):
    norm, actor, critic = checkpoint_parts(_unpack(raw))
    scalar = _f32(norm["count"], (), "NORMALIZER_COUNT_TYPE")
    abi.require(float(scalar) == count, "NORMALIZER_COUNT")
    for field in ("mean", "std", "summed_variance"):
        abi.require(set(norm[field]) == set(abi.OBS), "NORMALIZER_KEYS")
        for k, n in abi.OBS.items():
            x = _f32(norm[field][k], (n,), "NORMALIZER_" + field)
            if field == "std":
                abi.require(np.all(x > 0), "NORMALIZER_STD")
            if field == "summed_variance":
                abi.require(np.all(x >= 0), "NORMALIZER_VARIANCE")
    _network(actor, (103, 512, 256, 64, 58))
    _network(critic, (216, 256, 256, 256, 256, 1))
    return norm, actor, critic


def tree_exact(a, b, label):
    if isinstance(a, dict):
        abi.require(isinstance(b, dict) and set(a) == set(b), label + "_KEYS")
        for k in a:
            tree_exact(a[k], b[k], label + "/" + k)
    else:
        abi.exact_array(a, b, label)


def fullstate_policy(raw, parts, steps):
    obj = _unpack(raw)
    abi.require(isinstance(obj, dict) and "training_state" in obj, "FULLSTATE_SCHEMA")
    ts = obj["training_state"]
    abi.require(set(("normalizer_params", "params", "env_steps", "optimizer_state")) <= set(ts),
                "FULLSTATE_TRAINING_SCHEMA")
    n, a, c = parts
    tree_exact(n, ts["normalizer_params"], "FULLSTATE_NORMALIZER")
    tree_exact(a, ts["params"]["policy"], "FULLSTATE_ACTOR")
    tree_exact(c, ts["params"]["value"], "FULLSTATE_CRITIC")
    abi.require(int(np.asarray(ts["env_steps"])) == steps, "FULLSTATE_STEPS")
    # Intentionally no optimizer construction/restoration or resume.
    return True


def identity_fixture(parts, pose):
    """NumPy diagnostic, not a numerical Brax inference replacement."""
    norm, actor, _ = parts
    command = np.asarray(COMMANDS, np.float32)
    x = np.zeros((len(command), 103), np.float32)
    x[:, 9:12] = command
    z = (x - norm["mean"]["state"]) / norm["std"]["state"]
    abi.require(np.isfinite(z).all(), "FIXTURE_NORMALIZED")
    for i in range(4):
        layer = actor["params"][f"hidden_{i}"]
        z = z @ layer["kernel"] + layer["bias"]
        if i < 3:
            z = z / (1. + np.exp(-np.clip(z, -80, 80)))
    a = np.tanh(z[:, :29]).astype(np.float32)
    zero = abi.checked_zero_boundary(a, np.zeros_like(a))
    abi.exact_array(abi.targets(pose, a), abi.targets(pose, zero), "FIXTURE_TARGET")
    return dict(rows=len(command), exact_boundary=True, exact_target=True,
                numpy_reference_only=True, brax_inference_verified=False)


def checkpoint_inventory(m37_root, pose):
    """Authenticate prior receipts; never write to either historical slot."""
    m37_root = Path(m37_root).resolve(strict=True)
    evidence = h.parent_evidence(m37_root)
    old = terrain.retained_training()
    r38 = old["checkpoints"][1]
    abi.require(r38["policy"]["sha256"] == R38_POLICY and
                r38["fullstate"]["sha256"] == R38_FULL and
                r38["normalizer_count"] == 446693376, "R38_PINS")
    m37 = m37_root / h.PARENT
    r38_dir = Path(old["slot"])
    specs = (
        ("M37", m37/h.POLICY, m37/h.FULL, h.PINS[h.POLICY], h.PINS[h.FULL], 436731904, 35651584),
        ("R38", r38_dir/r38["policy"]["name"], r38_dir/r38["fullstate"]["name"],
         R38_POLICY, R38_FULL, 446693376, 9961472),
    )
    results = {}
    for label, p, f, ph, fh, count, steps in specs:
        raw, full = h.pin(p, ph), h.pin(f, fh)
        parts = policy_schema(raw, count)
        fullstate_policy(full, parts, steps)
        results[label] = dict(policy=dict(path=str(p), bytes=len(raw), sha256=ph),
            fullstate=dict(path=str(f), bytes=len(full), sha256=fh),
            normalizer_count=count, fullstate_policy_exact=True, checkpoint_steps=steps,
            tensor_schema_verified=True, typed_restore_verified=False,
            identity=identity_fixture(parts, pose))
    return dict(policies=results, parent_config=evidence["config"],
                parent_reward=evidence["reward"], parent_dependencies=evidence["dependencies"],
                retained_training=old, m37_root=str(m37_root))


def make_plan(root, playground, m37_root):
    assert_host()
    source = source_check(root)
    playground = Path(playground).resolve(strict=True)
    abi.require(git(playground, "rev-parse", "HEAD") == abi.PLAYGROUND_PIN and
                not git(playground, "status", "--porcelain"), "PLAYGROUND_PIN")
    menagerie = playground / "mujoco_playground/external_deps/mujoco_menagerie"
    abi.require(git(menagerie, "rev-parse", "HEAD") == MENAGERIE_PIN and
                not git(menagerie, "status", "--porcelain", "--untracked-files=no"), "MENAGERIE_PIN")
    mechanics = abi.inspect_playground(playground)
    parents = checkpoint_inventory(m37_root, np.asarray(mechanics["default_pose"], np.float32))
    plan = dict(**contract(), source=source, playground_path=str(playground),
                mechanics=mechanics, checkpoints=parents,
                host_python=sys.version, numpy_version=np.__version__,
                typed_restore_verified=False, native_evaluation_performed=False)
    assert_host()
    return plan


def typed_restore_held(api, plan):
    """Native integration seam, held before any device/network initialization."""
    abi.require(NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True, "NATIVE_HOLD")
    from m463_gate3_cp_eval import h4_shared_frozen_loader
    jax, jp = api["jax"], api["jp"]
    serialization = api["serialization"]
    abi.require(jax.__version__ == "0.4.35" and jax.default_backend() == "gpu"
                and not jax.config.x64_enabled and jax.local_device_count() == 1, "BACKEND")
    abi.require(json.loads(json.dumps(dict(api["paper"].network_factory))) ==
                plan["checkpoints"]["parent_config"]["network_factory"], "NETWORK_CONFIG")
    loader = h4_shared_frozen_loader(29, api["paper"], api["networks"],
        api["running_statistics"], serialization, jax, jp, np, typed=True)
    policies, nets = {}, None
    for label in ("M37", "R38"):
        entry = plan["checkpoints"]["policies"][label]
        p = entry["policy"]
        raw = terrain.read_pinned(Path(p["path"]), p)
        typed_nets, parts = loader(Path(p["path"]))
        decoded = checkpoint_parts(serialization.msgpack_restore(raw))
        for src, restored in zip(decoded, parts):
            terrain.exact(jax, np, src, serialization.to_state_dict(restored), "LM_TYPED_" + label)
        abi.require(float(np.asarray(parts[0].count)) == entry["normalizer_count"], "TYPED_COUNT")
        # One immutable network architecture; no optimizer or training restore.
        if nets is None:
            nets = typed_nets
        policies[label] = (parts[0], parts[1])
    return dict(**api, policies=policies, inference=api["networks"].make_inference_fn(nets),
                typed_restore_verified=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--contract", action="store_true")
    group.add_argument("--plan", action="store_true")
    parser.add_argument("--playground", type=Path)
    parser.add_argument("--m37-root", type=Path)
    parser.add_argument("--receipt", type=Path, help="optional NEW JSON path, outside source/history")
    args = parser.parse_args(argv)
    assert_host()
    if args.contract:
        result = contract()
    else:
        abi.require(args.playground is not None and args.m37_root is not None, "EXPLICIT_LAB_PATHS")
        result = make_plan(ROOT, args.playground, args.m37_root)
    raw = terrain.canonical(result)
    if args.receipt:
        target = args.receipt.resolve()
        # Only a new file in a fresh LM-specific directory outside all repos
        # and historical data. Existing files are never overwritten.
        abi.require(args.receipt.is_absolute() and target == args.receipt
                    and target.name == "host_plan.json" and target.parent.name.startswith("iarl_lm1_host_")
                    and target.parent.parent == terrain.STORAGE
                    and not target.parent.exists(), "RECEIPT_PATH")
        target.parent.mkdir(mode=0o700)
        terrain.write(target, raw)
    print(raw.decode(), end="")
    print("LM1_PLAN_SHA256=" + hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
