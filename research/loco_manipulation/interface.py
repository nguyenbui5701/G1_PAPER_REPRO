"""LM1 held, host-only ABI and mechanical inventory; no native imports."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

OBS = {"state": 103, "privileged_state": 216}
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
       "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = tuple(f"{side}_{joint}_joint" for side in ("left", "right") for joint in LEG) + (
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{joint}_joint" for side in ("left", "right") for joint in ARM)
PALMS = ("left_palm", "right_palm")
FEET = ("left_foot", "right_foot")
PLAYGROUND_PIN = "9bcbe736177472ba35d60773e3030a36e37962b7"
G1_DIR = Path("mujoco_playground/_src/locomotion/g1")
SOURCE_PINS = {
    Path("mujoco_playground/_src/mjx_env.py"): "916c2f412a7a12568283f68eeb755e5d94ad9c83",
    G1_DIR / "base.py": "fd59950822eb11c4d17d970cbca8fda9de7d2a6d",
    G1_DIR / "joystick.py": "561a18948e3467ab924468eaf362150dadb9d4a6",
    G1_DIR / "g1_constants.py": "59cce8046fd9995fc9d2d87bd0c0fa713ef13c69",
    G1_DIR / "xmls/scene_mjx_feetonly_flat_terrain.xml": "99b32be5b1a951d4ae148addcbe4ad0f4501fa25",
    G1_DIR / "xmls/g1_mjx_feetonly.xml": "4a7c00cdc92e245914d39b86b69b9329a26c35f5",
}
ACTION_SCALE = np.float32(.5)


def require(ok, label):
    if not ok:
        raise RuntimeError("LM1_" + label)


def blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def exact_array(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and a.dtype == b.dtype and
            np.isfinite(a).all() and np.isfinite(b).all() and
            a.tobytes() == b.tobytes(), label)


def check_observation(obs, command):
    require(set(obs) == set(OBS), "OBS_KEYS")
    command = np.asarray(command)
    require(command.shape[-1:] == (3,) and command.dtype == np.float32
            and np.isfinite(command).all(), "COMMAND")
    for k, n in OBS.items():
        x = np.asarray(obs[k])
        require(x.shape == command.shape[:-1] + (n,) and x.dtype == np.float32
                and np.isfinite(x).all(), "OBS_" + k)
        exact_array(x[..., 9:12], command, "COMMAND_OFFSET_" + k)


def zero_boundary(action):
    """The actual disabled/zero LM1 path. No addition, clip, cast or RNG.

    JAX tracer-safe: check shape and dtype statically; validate finite values
    in the host check or native scan, not by converting a tracer to NumPy.
    There is deliberately no trainable/nonzero residual route in LM1.
    """
    require(action.shape[-1:] == (29,) and action.dtype == np.float32, "ACTION_ABI")
    return action


def checked_zero_boundary(action, residual):
    """Host fixture validates the intended zero correction before passthrough."""
    a, d = np.asarray(action), np.asarray(residual)
    require(a.shape == d.shape and a.dtype == d.dtype == np.float32
            and np.isfinite(a).all() and np.isfinite(d).all()
            and np.all(d == 0), "ZERO_CORRECTION")
    out = zero_boundary(a)
    exact_array(a, out, "ZERO_ACTION")
    return out


def targets(default_pose, action):
    p, a = np.asarray(default_pose), np.asarray(action)
    require(p.shape == (29,) and p.dtype == np.float32
            and a.shape[-1:] == (29,) and a.dtype == np.float32
            and np.isfinite(p).all() and np.isfinite(a).all(), "TARGET_ABI")
    # Same expression as pinned Joystick.step; no extra clipping.
    return p + a * ACTION_SCALE


def mapping(joints, actuators, qposadr, dofadr, trnid):
    require(tuple(joints) == JOINTS and tuple(actuators) == JOINTS, "JOINT_ORDER")
    require(tuple(qposadr) == tuple(range(7, 36)) and
            tuple(dofadr) == tuple(range(6, 35)) and
            tuple(trnid) == tuple(range(1, 30)), "JOINT_ADDRESS")
    return dict(joints=list(JOINTS), actuators=list(JOINTS),
                qposadr=list(qposadr), dofadr=list(dofadr), trnid=list(trnid))


def _default_classes(root):
    classes = {}
    def walk(node, parent):
        current = {k: dict(v) for k, v in parent.items()}
        for child in node:
            if child.tag != "default":
                current.setdefault(child.tag, {}).update(child.attrib)
        cls = node.get("class")
        if cls:
            require(cls not in classes, "DUPLICATE_DEFAULT")
            classes[cls] = current
        for child in node.findall("default"):
            walk(child, current)
    walk(root.find("default"), {})
    return classes


def _numbers(value, size):
    a = [float(v) for v in value.split()]
    require(len(a) == size and all(math.isfinite(v) for v in a), "XML_NUMBER")
    return a


def xml_inventory(scene_bytes, robot_bytes):
    """Static *declared* MJCF, not a compiled MuJoCo model or contact test."""
    scene, model = ET.fromstring(scene_bytes), ET.fromstring(robot_bytes)
    require([i.get("file") for i in scene.findall("include")] ==
            ["g1_mjx_feetonly.xml"], "SCENE_INCLUDE")
    world = model.find("worldbody")
    require([e.get("name") for e in world.iter("freejoint")] ==
            ["floating_base_joint"], "FREE_BODY")
    joints = list(world.iter("joint"))
    actuators = list(model.find("actuator"))
    result = mapping([j.get("name") for j in joints],
                     [a.get("name") for a in actuators],
                     range(7, 36), range(6, 35), range(1, 30))
    require(all(a.tag == "position" and a.get("joint") == n
                for a, n in zip(actuators, JOINTS)), "ACTUATOR_TRANSMISSION")
    defaults = _default_classes(model)
    rows = []
    for i, (j, a) in enumerate(zip(joints, actuators)):
        attrs = {**defaults[j.get("class")]["joint"], **j.attrib}
        drive = {**defaults[a.get("class")]["position"], **a.attrib}
        ranges = _numbers(attrs["range"], 2)
        caps = _numbers(attrs["actuatorfrcrange"], 2)
        require(ranges[0] < ranges[1] and caps[0] < 0 < caps[1], "JOINT_RANGE")
        rows.append(dict(name=JOINTS[i], axis=_numbers(attrs["axis"], 3),
            joint_range_rad=ranges, joint_actuator_force_range=caps,
            declared_position_kp=float(drive["kp"]), declared_position_kv=drive.get("kv"),
            joint_damping=float(attrs["damping"]), armature=float(attrs["armature"]),
            frictionloss=float(attrs["frictionloss"]),
            inheritrange=float(drive["inheritrange"]),
            declared_gear=drive.get("gear"), qposadr=7+i, dofadr=6+i,
            actuator_id=i))
    sites = {s.get("name"): dict(s.attrib) for s in world.iter("site")}
    require(set(PALMS+FEET+("imu_in_torso", "imu_in_pelvis")) <= sites.keys(), "SITES")
    key = scene.find("./keyframe/key[@name='knees_bent']")
    q = np.asarray(_numbers(key.get("qpos"), 36), np.float32)
    ctrl = np.asarray(_numbers(key.get("ctrl"), 29), np.float32)
    exact_array(q[7:], ctrl, "DEFAULT_TARGET")
    opts = dict(model.find("option").attrib)
    require(float(opts["timestep"]) == .002 and
            scene.find("./worldbody/geom[@name='floor']").get("type") == "plane", "TIMEBASE_FLOOR")
    return dict(**result, dimensions=[36, 35, 29], default_pose=ctrl.tolist(),
        physics_dt=.002, control_dt=.02, substeps=10, options=opts,
        option_flag=dict(model.find("option/flag").attrib), joints_declared=rows,
        sites={k: sites[k] for k in PALMS+FEET+("imu_in_torso", "imu_in_pelvis")},
        contact_pairs=[dict(p.attrib) for p in model.findall("./contact/pair")],
        geom_defaults=defaults["g1"]["geom"],
        mesh_files=[m.get("file") for m in model.findall("./asset/mesh")],
        compiled_model_verified=False, contact_qualified=False)


def inspect_playground(root):
    root = Path(root).resolve(strict=True)
    raw = {}
    for path, pin in SOURCE_PINS.items():
        p = root / path
        require(p.is_file() and not p.is_symlink(), "SOURCE_PATH_" + path.name)
        raw[path.name] = p.read_bytes()
        require(blob(raw[path.name]) == pin, "SOURCE_BLOB_" + path.name)
    report = xml_inventory(raw["scene_mjx_feetonly_flat_terrain.xml"],
                           raw["g1_mjx_feetonly.xml"])
    # Pinned G1Env.get_assets uses MENAGERIE_PATH, not the literal XML relative path.
    mesh_dir = root / "mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/assets"
    meshes = {}
    for relative in report["mesh_files"]:
        p = (mesh_dir / Path(relative).name).resolve(strict=True)
        require(p.is_relative_to(root) and p.is_file(), "MESH_PATH")
        data = p.read_bytes()
        require(bool(data) and not data.startswith(b"version https://git-lfs.github.com/spec"), "MESH_BYTES")
        meshes[str(p.relative_to(root))] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    report.update(source_blobs={str(k): v for k, v in SOURCE_PINS.items()}, mesh_receipts=meshes)
    return report


def compiled_inventory(model, declared):
    """Held native-model adapter. Do not call in host-only source admission."""
    n = (model.nq, model.nv, model.nu)
    require(n == (36, 35, 29) and model.njnt == 30, "MODEL_SHAPE")
    joints = tuple(model.joint(i).name for i in range(1, 30))
    acts = tuple(model.actuator(i).name for i in range(29))
    out = mapping(joints, acts, model.jnt_qposadr[1:].tolist(),
                  model.jnt_dofadr[1:].tolist(), model.actuator_trnid[:, 0].tolist())
    require(float(model.opt.timestep) == .002 and
            np.array_equal(model.jnt_limited[1:], np.ones(29)), "MODEL_TIME_LIMITS")
    for i, row in enumerate(declared["joints_declared"]):
        require(np.allclose(model.jnt_axis[i+1], row["axis"], rtol=0, atol=1e-9)
                and np.allclose(model.jnt_range[i+1], row["joint_range_rad"], rtol=0, atol=1e-9)
                and np.allclose(model.jnt_actfrcrange[i+1], row["joint_actuator_force_range"], rtol=0, atol=1e-9)
                and np.isclose(model.actuator_gainprm[i, 0], row["declared_position_kp"])
                and model.jnt_actfrclimited[i+1], "COMPILED_MECHANICAL_" + row["name"])
    for name in PALMS+FEET+("imu_in_torso", "imu_in_pelvis"):
        require(model.site(name).id >= 0, "MODEL_SITE_" + name)
    fields = ("jnt_axis", "jnt_range", "jnt_actfrclimited", "jnt_actfrcrange",
              "actuator_gear", "actuator_ctrlrange", "actuator_ctrllimited",
              "actuator_forcerange", "actuator_forcelimited", "actuator_gainprm",
              "actuator_biasprm", "actuator_trntype", "dof_damping", "dof_armature")
    for name in fields:
        a = np.asarray(getattr(model, name))
        require(np.isfinite(a).all(), "MODEL_NONFINITE_" + name)
        out[name] = a.tolist()
    return dict(**out, compiled_model_verified=True,
                palm_site_ids=[int(model.site(k).id) for k in PALMS],
                torso_site_id=int(model.site("imu_in_torso").id),
                torso_body_id=int(np.asarray(model.site("imu_in_torso").bodyid).item()))
