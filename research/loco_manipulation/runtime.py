"""LM1 host admission and one-use, matched native evaluation; no optimizer.

Native permission is restricted to the exact Owner-approved Lab receipt.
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
import shutil
import signal
import time
import csv
import secrets
from importlib import metadata
from importlib.machinery import PathFinder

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
NATIVE_AUTHORIZED = False  # only set inside the authenticated child
HOST_SHA = "91dad0f6e52d4f870de2865a67c6b0a586cc0707fcac873bcf35f2baf1803a98"
HOST_SOURCE = "029f7f8c62984de216921c53dbb3fa54747877c6"
HOST_TREE = "190143832c3e0225b013f57f98d6382753bede4c"
PRIOR_NATIVE_SOURCE = "706896a60cefe9464235a753166eafca39568888"
GPU_CAP, DEADLINE = 11673, 600
LOG_CAP, OUTPUT_CAP, FREE_RESERVE = 16*1024**2, 64*1024**2, 2*1024**3
SLOT = terrain.STORAGE / ("iarl_lm1_native_once_" + HOST_SHA)
LAB = Path("/home/labrobot/nguyenbui/humanoid")
VENV = LAB / "G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327"
NVCC = LAB / "G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1/nvcc_compat.py"
NATIVE_FILES = {"research/loco_manipulation/" + n + ".py"
                for n in ("runtime", "evaluation", "test_lm1")}

ALLOWED_DIFF = {
    "AGENTS.md",
    "research/loco_manipulation/launch.sh",  # Owner-requested reusable shell; not native authority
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
        runtime_authorized=False, parent_selected=None)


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
    """Exact frozen restore, callable only within the authenticated worker."""
    abi.require(NATIVE_AUTHORIZED and plan.get("runtime_authorized") is True, "NATIVE_HOLD")
    from m463_gate3_cp_eval import h4_shared_frozen_loader
    jax, jp = api["jax"], api["jp"]
    serialization = api["serialization"]
    abi.require(jax.__version__ == "0.4.35" and jax.default_backend() == "gpu"
                and not jax.config.x64_enabled and jax.process_count() == jax.local_device_count() == 1, "BACKEND")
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


def source_native(expected_head):
    source = source_check(ROOT)
    abi.require(source["head"] == expected_head and
                git(ROOT, "rev-parse", "HEAD^") == PRIOR_NATIVE_SOURCE and
                git(ROOT, "rev-parse", PRIOR_NATIVE_SOURCE+"^") == HOST_SOURCE and
                git(ROOT, "rev-parse", HOST_SOURCE+"^{tree}") == HOST_TREE,
                "NATIVE_SOURCE_LINEAGE")
    diff = set(git(ROOT, "diff", "--name-only", HOST_SOURCE, "HEAD").splitlines())
    abi.require(NATIVE_FILES <= diff <= (NATIVE_FILES | (ALLOWED_DIFF - {
        "research/loco_manipulation/interface.py"})), "NATIVE_DIFF")
    # Only the Owner's launch-policy correction after native source GO.
    correction = set(git(ROOT, "diff", "--name-only", PRIOR_NATIVE_SOURCE, "HEAD").splitlines())
    runtime_test = NATIVE_FILES - {"research/loco_manipulation/evaluation.py"}
    docs = ALLOWED_DIFF - NATIVE_FILES - {"research/loco_manipulation/interface.py"}
    abi.require(runtime_test <= correction <= (runtime_test | docs), "LAUNCH_POLICY_DIFF")
    # A clean tracked worktree plus exact expected HEAD, no replacement source.
    for path in NATIVE_FILES | {"research/loco_manipulation/interface.py"}:
        p = ROOT / path
        abi.require(not p.is_symlink() and p.is_file() and
                    abi.blob(p.read_bytes()) == git(ROOT, "rev-parse", "HEAD:"+path),
                    "NATIVE_SOURCE_BLOB")
    return source


def host_receipt(path):
    path = Path(path)
    abi.require(path.is_absolute() and path.resolve() == path and path.is_file() and
                path.name == "host_plan.json" and path.parent.parent == terrain.STORAGE and
                path.parent.name.startswith("iarl_lm1_host_"), "HOST_RECEIPT_PATH")
    raw = path.read_bytes()
    abi.require(terrain.sha(raw) == HOST_SHA, "HOST_RECEIPT_SHA")
    old = json.loads(raw)
    abi.require(terrain.canonical(old) == raw and
                old["source"] == {"head": HOST_SOURCE, "tree": HOST_TREE} and
                old["runtime_authorized"] is False and old["typed_restore_verified"] is False,
                "HOST_RECEIPT_SCHEMA")
    return old, raw


def bootstrap_host(plan):
    """Authenticate origins BEFORE any JAX import, using retained Lab evidence."""
    abi.require(Path(sys.executable) == VENV/"bin/python" and
                Path(sys.prefix).resolve() == VENV.resolve(), "LAB_PYTHON")
    paths = [
        LAB/"G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615",
        LAB/"G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924",
        LAB/"G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764",
        Path(plan["playground_path"]), ROOT]
    abi.require(all(p.is_dir() for p in paths), "OVERLAY_PATHS")
    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "PYTHONHOME", "JAX_PLATFORM_NAME",
              "JAX_PLATFORMS", "XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION",
              "XLA_PYTHON_CLIENT_ALLOCATOR", "JAX_COMPILATION_CACHE_DIR"):
        env.pop(k, None)
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cuda,cpu",
               JAX_DEFAULT_MATMUL_PRECISION="highest", JAX_ENABLE_X64="0",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_ENABLE_COMPILATION_CACHE="false")
    # Resolve packages from exactly the worker import search path, not ambient PYTHONPATH.
    search = [str(ROOT), *map(str, paths), *[str(p) for p in sys.path
              if p and Path(p).resolve().is_relative_to(VENV.resolve())]]
    origins = {}
    roles = dict(cloudpickle=paths[0], gym=paths[1], dm_env=paths[2],
                 mujoco_playground=paths[3])
    for name in ("cloudpickle", "gym", "dm_env", "mujoco_playground", "jax",
                 "jaxlib", "brax", "mujoco", "flax", "optax", "numpy"):
        spec = PathFinder.find_spec(name, search)
        abi.require(spec is not None and spec.origin is not None, "MODULE_"+name)
        p = Path(spec.origin).resolve()
        abi.require(p.is_relative_to(roles.get(name, VENV).resolve()), "ORIGIN_"+name)
        origins[name] = dict(path=str(p), sha256=terrain.sha(p.read_bytes()))
    for name, v in {"jax":"0.4.35", "jaxlib":"0.4.35", "mujoco":"3.2.7", "brax":"0.12.1"}.items():
        abi.require(metadata.version(name) == v, "VERSION_"+name)
    for name, pin in plan["checkpoints"]["parent_dependencies"].items():
        p = Path(pin["path"])
        abi.require(p == Path(origins["brax"]["path"]).parent.joinpath(
                    *name.split(".")[1:]).with_suffix(".py") and
                    abi.blob(p.read_bytes()) == pin["blob"], "DEPENDENCY_"+name)
    for name, rel, blob in (
        ("brax","envs/wrappers/training.py","2c09c8268a29d14c832dd07050575e4541ee98af"),
        ("mujoco_playground","_src/wrapper.py","62e2823b80b692befe29e4640d0b7a816e52271c")):
        abi.require(abi.blob((Path(origins[name]["path"]).parent/rel).read_bytes()) == blob,
                    "WRAPPER_PIN_"+name)
    retained = plan["checkpoints"]["retained_training"]
    old = json.loads(terrain.read_pinned(Path(retained["slot"])/"plan.json", retained["receipts"]["plan.json"]))
    abi.require(Path(old["nvcc"]["path"]) == NVCC, "NVCC_PATH")
    terrain.read_pinned(NVCC, old["nvcc"])
    pp = Path(origins["brax"]["path"]).parent/"training/agents/ppo/train.py"
    abi.require(terrain.sha(pp.read_bytes()) == old["brax_train_sha256"], "PPO_SOURCE")
    return env, dict(origins=origins, nvcc=old["nvcc"], brax_train_sha256=old["brax_train_sha256"])


def gpu_sample():
    def query(fields, option):
        out = subprocess.check_output(["nvidia-smi", "--query-"+option+"="+fields,
                   "--format=csv,noheader,nounits"], text=True, timeout=5)
        return [[x.strip() for x in row] for row in csv.reader(out.splitlines()) if row]
    devices = [row for row in query("index,uuid,name,memory.total,memory.used", "gpu")
               if len(row) == 5 and "RTX 3060" in row[2] and int(row[3]) == 12288]
    abi.require(len(devices) == 1, "GPU_ID")
    idx, uuid, name, total, used = devices[0]
    # Scheduling is explicitly Owner-managed: no compute-apps query or idle threshold.
    return dict(index=int(idx), uuid=uuid, name=name, total_mib=int(total), used_mib=int(used))


def check_gpu(g, uuid=None):
    """Protect device identity and sampled VRAM cap, never infer busyness."""
    abi.require(uuid is None or g["uuid"] == uuid, "GPU_CHANGED")
    abi.require(g["used_mib"] < GPU_CAP, "GPU_CAP")


def native_plan(host_path, expected_head):
    old, raw = host_receipt(host_path)
    source = source_native(expected_head)
    current = make_plan(ROOT, Path(old["playground_path"]), Path(old["checkpoints"]["m37_root"]))
    abi.require(current["source"] == source, "SOURCE_RACE")
    current["source"] = old["source"]
    abi.require(terrain.canonical(current) == raw, "HOST_PLAN_DRIFT")
    env, boot = bootstrap_host(old)
    plan = dict(old, source=source, host_plan_sha256=HOST_SHA, runtime_authorized=True,
                native_bootstrap=boot, zero_sgd=True, gpu_scheduling="owner_manual_no_process_probe")
    return plan, raw, env


def worker(slot, token):
    global NATIVE_AUTHORIZED
    assert_host()
    abi.require(slot == SLOT and slot.resolve() == slot, "WORKER_SLOT")
    claim = json.loads((slot/"claim.json").read_bytes())
    raw = (slot/"plan.json").read_bytes()
    plan = json.loads(raw)
    abi.require(claim["supervisor_pid"] == os.getppid() and
                secrets.compare_digest(claim["token"], token) and
                claim["plan_sha256"] == terrain.sha(raw) and
                plan["host_plan_sha256"] == HOST_SHA and plan["runtime_authorized"] is True and
                terrain.sha((slot/"host_plan.json").read_bytes()) == HOST_SHA and
                plan["source"] == source_native(plan["source"]["head"]), "WORKER_CLAIM")
    env, boot = bootstrap_host(plan)
    abi.require(boot == plan["native_bootstrap"] and
                all(os.environ.get(k) == env[k] for k in ("PYTHONPATH", "JAX_PLATFORMS",
                    "XLA_PYTHON_CLIENT_PREALLOCATE", "JAX_ENABLE_X64", "PYTHONNOUSERSITE")) and
                os.environ.get("CUDA_VISIBLE_DEVICES") == claim["gpu_uuid"], "WORKER_ENV")
    check_gpu(gpu_sample(), claim["gpu_uuid"])
    terrain.record(slot/"worker_claim.json", dict(pid=os.getpid(), plan_sha256=claim["plan_sha256"]))
    # Linux Lab: orphaned worker must not continue if its watchdog dies.
    import ctypes
    import resource
    libc = ctypes.CDLL(None, use_errno=True)
    abi.require(libc.prctl(1, signal.SIGTERM, 0, 0, 0) == 0 and
                os.getppid() == claim["supervisor_pid"], "PARENT_DEATH_GUARD")
    resource.setrlimit(resource.RLIMIT_FSIZE, (LOG_CAP, LOG_CAP))
    NATIVE_AUTHORIZED = True
    sys.path.insert(0, str(NVCC.parent))
    from nvcc_compat import apply
    abi.require(Path(sys.modules["nvcc_compat"].__file__).resolve() == NVCC, "NVCC_IMPORT")
    print("NVCC", apply(), flush=True)
    import jax
    import jax.numpy as jp
    import jaxlib
    import mujoco
    from flax import serialization
    from brax.training.agents.ppo import networks
    from brax.training.acme import running_statistics
    from mujoco_playground import locomotion
    from paper_config import ENV
    from train import build_paper_config
    from . import evaluation
    abi.require(jaxlib.__version__ == "0.4.35" and mujoco.__version__ == "3.2.7", "NATIVE_VERSIONS")
    for name, pin in boot["origins"].items():
        if name in sys.modules:
            p = Path(sys.modules[name].__file__).resolve()
            abi.require(str(p) == pin["path"] and terrain.sha(p.read_bytes()) == pin["sha256"],
                        "IMPORTED_ORIGIN_"+name)
    api = dict(jax=jax, jp=jp, serialization=serialization, networks=networks,
               running_statistics=running_statistics, locomotion=locomotion, ENV=ENV,
               paper=build_paper_config())
    def emit(name, data):
        terrain.record(slot/(name+".json"), data)
        print("LM1_STAGE="+name, flush=True)
    result = evaluation.evaluate_held(api, plan, ROOT, emit=emit)
    emit("evaluation", result)
    emit("worker_complete", dict(evaluation=terrain.receipt(slot/"evaluation.json"),
         status=result["status"], optimizer_updates=0, training_transitions=0))


def supervise(host_path, expected_head):
    assert_host()
    plan, oldraw, env = native_plan(host_path, expected_head)
    abi.require(terrain.STORAGE.resolve() == terrain.STORAGE and terrain.STORAGE.is_dir() and
                shutil.disk_usage(terrain.STORAGE).free >= FREE_RESERVE, "DISK_RESERVE")
    abi.require(not SLOT.exists(), "SLOT_CONSUMED")
    initial = gpu_sample()
    check_gpu(initial)  # Owner schedules the run; retain only the device/VRAM gate.
    SLOT.mkdir(mode=0o700)
    t = time.monotonic()
    process = None
    error = None
    rc = None
    peak = initial["used_mib"]
    raw = terrain.canonical(plan)
    token = secrets.token_hex(32)
    print("LM1_SLOT="+str(SLOT), flush=True)
    def stop_signal(signum, frame):
        raise InterruptedError("LM1_SUPERVISOR_SIGNAL_"+str(signum))
    previous_term = signal.signal(signal.SIGTERM, stop_signal)
    try:
        terrain.write(SLOT/"host_plan.json", oldraw)
        terrain.write(SLOT/"plan.json", raw)
        terrain.record(SLOT/"claim.json", dict(supervisor_pid=os.getpid(), token=token,
                       plan_sha256=terrain.sha(raw), gpu_uuid=initial["uuid"]))
        def resources(stream):
            nonlocal peak
            g = gpu_sample()
            peak = max(peak, g["used_mib"])
            stream.write(terrain.canonical(dict(elapsed_seconds=time.monotonic()-t, **g)))
            stream.flush()
            check_gpu(g, initial["uuid"])
            abi.require(time.monotonic()-t < DEADLINE, "WATCHDOG")
            abi.require(shutil.disk_usage(terrain.STORAGE).free >= FREE_RESERVE, "DISK_RESERVE")
            abi.require(sum(p.stat().st_size for p in SLOT.iterdir() if p.is_file()) <= OUTPUT_CAP, "OUTPUT_CAP")
            abi.require((SLOT/"worker.log").stat().st_size <= LOG_CAP, "LOG_CAP")
        env["CUDA_VISIBLE_DEVICES"] = initial["uuid"]
        with (SLOT/"worker.log").open("xb") as log, (SLOT/"gpu.jsonl").open("xb") as gpu_log:
            resources(gpu_log)
            process = subprocess.Popen([sys.executable, "-B", "-m", "research.loco_manipulation.runtime",
                "--worker", str(SLOT), "--token", token], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                resources(gpu_log)
                time.sleep(1)
            rc = process.wait()
            resources(gpu_log)
        abi.require(rc == 0 and (SLOT/"worker_complete.json").is_file(), "WORKER_FAILED")
        complete = json.loads((SLOT/"worker_complete.json").read_bytes())
        result = json.loads((SLOT/"evaluation.json").read_bytes())
        abi.require(complete["evaluation"] == terrain.receipt(SLOT/"evaluation.json") and
                    complete["status"] == result["status"] == "COMPLETE_EVALUATION" and
                    result["optimizer_updates"] == result["training_transitions"] == 0 and
                    result["typed_restore_verified"] is True and len(result["rows"]) == 96 and
                    sum(r["dispatched_controls"] for r in result["rows"]) == 48000 and
                    len(list(SLOT.glob("batch_*_dispatch.json"))) == 12 and
                    len(list(SLOT.glob("batch_*_result.json"))) == 12, "FINAL_RECEIPT")
    except BaseException as exc:
        error = repr(exc)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                try: process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            except ProcessLookupError:
                pass
        if process is not None:
            rc = process.poll()
    signal.signal(signal.SIGTERM, previous_term)
    dispatches = len(list(SLOT.glob("batch_*_dispatch.json")))
    terminal = dict(status="COMPLETE_EVALUATION" if error is None else "STOP_TECHNICAL",
        error=error, worker_rc=rc, peak_sampled_gpu_mib=peak, elapsed_seconds=time.monotonic()-t,
        charged_controls=dispatches*REPEATS*HORIZON, dispatched_batches=dispatches,
        completed_batches=len(list(SLOT.glob("batch_*_result.json"))),
        optimizer_updates=0, training_transitions=0, scientific_acceptance=False,
        parent_selected=None, plan_sha256=terrain.sha(raw))
    terrain.record(SLOT/"terminal.json", terminal)
    print(terrain.canonical(terminal).decode(), end="", flush=True)
    if error is not None:
        raise RuntimeError(error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--contract", action="store_true")
    group.add_argument("--plan", action="store_true")
    group.add_argument("--run-native", action="store_true")
    group.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--host-plan", type=Path)
    parser.add_argument("--expected-head")
    parser.add_argument("--token", help=argparse.SUPPRESS)
    parser.add_argument("--playground", type=Path)
    parser.add_argument("--m37-root", type=Path)
    parser.add_argument("--receipt", type=Path, help="optional NEW JSON path, outside source/history")
    args = parser.parse_args(argv)
    assert_host()
    if args.run_native:
        abi.require(args.host_plan is not None and args.expected_head is not None, "NATIVE_ARGS")
        return supervise(args.host_plan, args.expected_head)
    if args.worker:
        abi.require(args.token is not None, "WORKER_TOKEN")
        return worker(args.worker, args.token)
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
    # Use the single canonical module instance shared with evaluation.
    from .runtime import main as _main
    _main()
