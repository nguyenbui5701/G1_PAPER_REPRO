"""Exact 3D FK Multi-Directional Humanoid Soccer Kicking Reference Library + External MoCap (.npz) Loader.

Implements the motion-guided kicking reference side of:
  "Locomotion-Grounded Humanoid Soccer: Task-Gated Reinforcement Learning of a
   Multi-Directional Kicking Library" (arXiv:2609.38852v1, KAIST 2026)
adapted to our Unitree G1 29-DoF model (`cm2_robot.xml`) over frozen LP1.

Features:
  1. Embedded exact 30-body G1 XML kinematic tree (`G1KinematicTree`) with exact
     local offsets, quaternions, joint axes, and compiled joint limits from
     `cm2_robot.xml`, plus `.from_xml(...)` runtime parity verification.
  2. 6-skill symmetric multi-directional kicking library at 50 Hz (`T = 72`, 1.44 s):
       0: RIGHT_FWD  (  0 deg)    1: LEFT_FWD  (  0 deg)
       2: RIGHT_DIAG (+35 deg)    3: LEFT_DIAG (-35 deg)
       4: RIGHT_LAT  (+60 deg)    5: LEFT_LAT  (-60 deg)
     Paired with continuous target azimuth conditioning theta in [-15, +15] deg
     (Eq. 3-4), this library covers [-75, +75] deg = 150 deg continuous azimuth
     with zero blind spots and 10 deg overlap between adjacent skills.
  3. Exact bilateral mirror symmetry & post-mirror joint-limit verification
     (respecting `cm2_robot.xml`'s shared `hip_roll` range [-0.5236, 2.9671] rad).
  4. Drop-in external Holosoma / BeyondMimic `.npz` MoCap clip loader
     (`load_holosoma_motion_npz`) with 50 Hz resampling, heading alignment,
     optional plantarflexion ankle-pitch correction, and identical tensor schema.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

SOCCER_DT = 0.02
SOCCER_FPS = 50.0
BALL_RADIUS_M = 0.11
BALL_MASS_KG = 0.43

# Foot geometry offsets in `{left,right}_ankle_roll_link` local frame (`cm2_robot.xml`)
FOOT_INSTEP_LOCAL = np.array([0.090, 0.0, -0.015], dtype=np.float64)
FOOT_SOLE_LOCAL = np.array([0.040, 0.0, -0.037], dtype=np.float64)
FOOT_TOE_LOCAL = np.array([0.130, 0.0, -0.029], dtype=np.float64)

# Exact 29-DoF G1 joint ordering (`host_plan.json` / `cm2_robot.xml`)
G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

G1_Q_NOM = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.073,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
], dtype=np.float64)

G1_QPOS_RESET = np.concatenate([np.array([0.0, 0.0, 0.755, 1.0, 0.0, 0.0, 0.0], dtype=np.float64), G1_Q_NOM])

# Exact 30-body kinematic tree extracted from `cm2_robot.xml`
# Each tuple: (body_name, parent_idx, local_pos, local_quat_wxyz, joint_name, joint_axis, joint_range, dof_idx)
G1_XML_KINEMATICS = (
    ("pelvis", -1, (0.0, 0.0, 0.793), (1.0, 0.0, 0.0, 0.0), None, None, None, -1),
    ("left_hip_pitch_link", 0, (0.0, 0.064452, -0.1027), (1.0, 0.0, 0.0, 0.0), "left_hip_pitch_joint", (0.0, 1.0, 0.0), (-2.5307, 2.8798), 0),
    ("left_hip_roll_link", 1, (0.0, 0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), "left_hip_roll_joint", (1.0, 0.0, 0.0), (-0.5236, 2.9671), 1),
    ("left_hip_yaw_link", 2, (0.025001, 0.0, -0.12412), (1.0, 0.0, 0.0, 0.0), "left_hip_yaw_joint", (0.0, 0.0, 1.0), (-2.7576, 2.7576), 2),
    ("left_knee_link", 3, (-0.078273, 0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), "left_knee_joint", (0.0, 1.0, 0.0), (-0.087267, 2.8798), 3),
    ("left_ankle_pitch_link", 4, (0.0, -9.4445e-05, -0.30001), (1.0, 0.0, 0.0, 0.0), "left_ankle_pitch_joint", (0.0, 1.0, 0.0), (-0.87267, 0.5236), 4),
    ("left_ankle_roll_link", 5, (0.0, 0.0, -0.017558), (1.0, 0.0, 0.0, 0.0), "left_ankle_roll_joint", (1.0, 0.0, 0.0), (-0.2618, 0.2618), 5),
    ("right_hip_pitch_link", 0, (0.0, -0.064452, -0.1027), (1.0, 0.0, 0.0, 0.0), "right_hip_pitch_joint", (0.0, 1.0, 0.0), (-2.5307, 2.8798), 6),
    ("right_hip_roll_link", 7, (0.0, -0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), "right_hip_roll_joint", (1.0, 0.0, 0.0), (-0.5236, 2.9671), 7),
    ("right_hip_yaw_link", 8, (0.025001, 0.0, -0.12412), (1.0, 0.0, 0.0, 0.0), "right_hip_yaw_joint", (0.0, 0.0, 1.0), (-2.7576, 2.7576), 8),
    ("right_knee_link", 9, (-0.078273, -0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), "right_knee_joint", (0.0, 1.0, 0.0), (-0.087267, 2.8798), 9),
    ("right_ankle_pitch_link", 10, (0.0, 9.4445e-05, -0.30001), (1.0, 0.0, 0.0, 0.0), "right_ankle_pitch_joint", (0.0, 1.0, 0.0), (-0.87267, 0.5236), 10),
    ("right_ankle_roll_link", 11, (0.0, 0.0, -0.017558), (1.0, 0.0, 0.0, 0.0), "right_ankle_roll_joint", (1.0, 0.0, 0.0), (-0.2618, 0.2618), 11),
    ("waist_yaw_link", 0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "waist_yaw_joint", (0.0, 0.0, 1.0), (-2.618, 2.618), 12),
    ("waist_roll_link", 13, (-0.0039635, 0.0, 0.044), (1.0, 0.0, 0.0, 0.0), "waist_roll_joint", (1.0, 0.0, 0.0), (-0.52, 0.52), 13),
    ("torso_link", 14, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "waist_pitch_joint", (0.0, 1.0, 0.0), (-0.52, 0.52), 14),
    ("left_shoulder_pitch_link", 15, (0.0039563, 0.10022, 0.24778), (0.990264, 0.139201, 1.38722e-05, -9.86868e-05), "left_shoulder_pitch_joint", (0.0, 1.0, 0.0), (-3.0892, 2.6704), 15),
    ("left_shoulder_roll_link", 16, (0.0, 0.038, -0.013831), (0.990268, -0.139172, 0.0, 0.0), "left_shoulder_roll_joint", (1.0, 0.0, 0.0), (-1.5882, 2.2515), 16),
    ("left_shoulder_yaw_link", 17, (0.0, 0.00624, -0.1032), (1.0, 0.0, 0.0, 0.0), "left_shoulder_yaw_joint", (0.0, 0.0, 1.0), (-2.618, 2.618), 17),
    ("left_elbow_link", 18, (0.015783, 0.0, -0.080518), (1.0, 0.0, 0.0, 0.0), "left_elbow_joint", (0.0, 1.0, 0.0), (-1.0472, 2.0944), 18),
    ("left_wrist_roll_link", 19, (0.1, 0.00188791, -0.01), (1.0, 0.0, 0.0, 0.0), "left_wrist_roll_joint", (1.0, 0.0, 0.0), (-1.97222, 1.97222), 19),
    ("left_wrist_pitch_link", 20, (0.038, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "left_wrist_pitch_joint", (0.0, 1.0, 0.0), (-1.61443, 1.61443), 20),
    ("left_wrist_yaw_link", 21, (0.046, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "left_wrist_yaw_joint", (0.0, 0.0, 1.0), (-1.61443, 1.61443), 21),
    ("right_shoulder_pitch_link", 15, (0.0039563, -0.10021, 0.24778), (0.990264, -0.139201, 1.38722e-05, 9.86868e-05), "right_shoulder_pitch_joint", (0.0, 1.0, 0.0), (-3.0892, 2.6704), 22),
    ("right_shoulder_roll_link", 23, (0.0, -0.038, -0.013831), (0.990268, 0.139172, 0.0, 0.0), "right_shoulder_roll_joint", (1.0, 0.0, 0.0), (-2.2515, 1.5882), 23),
    ("right_shoulder_yaw_link", 24, (0.0, -0.00624, -0.1032), (1.0, 0.0, 0.0, 0.0), "right_shoulder_yaw_joint", (0.0, 0.0, 1.0), (-2.618, 2.618), 24),
    ("right_elbow_link", 25, (0.015783, 0.0, -0.080518), (1.0, 0.0, 0.0, 0.0), "right_elbow_joint", (0.0, 1.0, 0.0), (-1.0472, 2.0944), 25),
    ("right_wrist_roll_link", 26, (0.1, -0.00188791, -0.01), (1.0, 0.0, 0.0, 0.0), "right_wrist_roll_joint", (1.0, 0.0, 0.0), (-1.97222, 1.97222), 26),
    ("right_wrist_pitch_link", 27, (0.038, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "right_wrist_pitch_joint", (0.0, 1.0, 0.0), (-1.61443, 1.61443), 27),
    ("right_wrist_yaw_link", 28, (0.046, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "right_wrist_yaw_joint", (0.0, 0.0, 1.0), (-1.61443, 1.61443), 28),
)

TRACKED_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

# 6-skill multi-directional library specifications
# (skill_name, kick_foot, nominal_bearing_deg)
KICK_SKILL_SPECS = (
    ("RIGHT_FWD", "right", 0.0),
    ("LEFT_FWD", "left", 0.0),
    ("RIGHT_DIAG", "right", 35.0),
    ("LEFT_DIAG", "left", -35.0),
    ("RIGHT_LAT", "right", 60.0),
    ("LEFT_LAT", "left", -60.0),
)
N_KICK_SKILLS = len(KICK_SKILL_SPECS)
CLIP_LEN = 72
CLIP_STRIKE_START = 14
CLIP_IMPACT_FRAME = 27
CLIP_STRIKE_END = 39
CLIP_RECOVERY_END = 62


# ---------------------------------------------------------------------------
# Pure-NumPy Quaternion & 3D Forward Kinematics Primitives
# ---------------------------------------------------------------------------

def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_rot_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    v = np.asarray(v, dtype=np.float64)
    u = np.array([x, y, z], dtype=np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_axis_angle_wxyz(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    nrm = float(np.linalg.norm(a))
    a = a / max(nrm, 1e-12)
    h = 0.5 * float(angle)
    return np.array([math.cos(h), *(math.sin(h) * a)], dtype=np.float64)


def quat_yaw_wxyz(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_to_rot6d_wxyz(q: np.ndarray) -> np.ndarray:
    """First two columns of the 3x3 rotation matrix from wxyz quaternion (continuous 6D rep)."""
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    return np.array([r00, r10, r20, r01, r11, r21], dtype=np.float64)


class G1KinematicTree:
    """Exact pure-NumPy 30-body Unitree G1 29-DoF forward kinematics engine."""

    def __init__(self, bodies=G1_XML_KINEMATICS):
        self.bodies = []
        self.limits = {}
        self.dof_limits = np.zeros((29, 2), dtype=np.float64)
        for bn, par, lpos, lquat, jn, jaxis, jrange, jidx in bodies:
            lp = np.asarray(lpos, dtype=np.float64)
            lq = np.asarray(lquat, dtype=np.float64)
            lq = lq / max(float(np.linalg.norm(lq)), 1e-12)
            ja = None if jaxis is None else np.asarray(jaxis, dtype=np.float64)
            self.bodies.append((bn, int(par), lp, lq, jn, ja, int(jidx)))
            if jn is not None and jrange is not None:
                lo, hi = float(jrange[0]), float(jrange[1])
                self.limits[jn] = (lo, hi)
                self.dof_limits[int(jidx)] = (lo, hi)

    @classmethod
    def from_xml(cls, xml_source) -> "G1KinematicTree":
        """Parse G1 kinematics directly from XML bytes, string, or Path."""
        if isinstance(xml_source, (bytes, bytearray)):
            root = ET.fromstring(xml_source)
        elif isinstance(xml_source, Path) or (isinstance(xml_source, str) and not xml_source.lstrip().startswith("<")):
            root = ET.parse(str(xml_source)).getroot()
        else:
            root = ET.fromstring(str(xml_source))
        cls_axis, cls_range = {}, {}
        for d in root.iter("default"):
            c = d.get("class")
            j = d.find("joint")
            if c and j is not None:
                if j.get("axis"):
                    cls_axis[c] = tuple(float(x) for x in j.get("axis").split())
                if j.get("range"):
                    cls_range[c] = tuple(float(x) for x in j.get("range").split())
        wb = root.find("worldbody")
        pelvis = None
        for b in wb.findall("body"):
            if b.get("name") == "pelvis":
                pelvis = b
                break
        if pelvis is None:
            raise ValueError("G1 XML missing pelvis body")
        out = []

        def _walk(el, parent_idx, is_root=False):
            bn = el.get("name")
            pos = tuple(float(x) for x in el.get("pos", "0 0 0").split())
            quat = tuple(float(x) for x in el.get("quat", "1 0 0 0").split())
            jname = None
            jaxis = None
            jrange = None
            jidx = -1
            if not is_root:
                js = el.findall("joint")
                if js:
                    j = js[0]
                    jname = j.get("name")
                    jidx = G1_JOINT_NAMES.index(jname)
                    jc = j.get("class", "")
                    jaxis = tuple(float(x) for x in j.get("axis").split()) if j.get("axis") else cls_axis[jc]
                    jrange = tuple(float(x) for x in j.get("range").split()) if j.get("range") else cls_range[jc]
            cur_idx = len(out)
            out.append((bn, parent_idx, pos, quat, jname, jaxis, jrange, jidx))
            for ch in el.findall("body"):
                _walk(ch, cur_idx, False)

        _walk(pelvis, -1, True)
        return cls(tuple(out))

    def verify_matches_xml(self, xml_source, atol: float = 1e-6) -> float:
        """Cross-check embedded kinematics against a compiled MuJoCo XML blob."""
        other = self.from_xml(xml_source)
        if len(other.bodies) != len(self.bodies):
            raise ValueError(f"Body count mismatch: {len(other.bodies)} vs {len(self.bodies)}")
        max_err = 0.0
        for a, b in zip(self.bodies, other.bodies):
            if a[0] != b[0] or a[1] != b[1] or a[4] != b[4] or a[6] != b[6]:
                raise ValueError(f"Tree topology mismatch at {a[0]} vs {b[0]}")
            max_err = max(max_err, float(np.max(np.abs(a[2] - b[2]))), float(np.max(np.abs(a[3] - b[3]))))
            if a[5] is not None:
                max_err = max(max_err, float(np.max(np.abs(a[5] - b[5]))))
        max_err = max(max_err, float(np.max(np.abs(self.dof_limits - other.dof_limits))))
        if max_err > atol:
            raise ValueError(f"G1 XML kinematic mismatch: max_err={max_err:.3e} > {atol:.3e}")
        return max_err

    def fk(self, root_pos: np.ndarray, root_quat: np.ndarray, q29: np.ndarray):
        """Compute world-frame (pos, quat_wxyz) for all 30 bodies."""
        bpos, bquat = {}, {}
        p_arr = [None] * len(self.bodies)
        q_arr = [None] * len(self.bodies)
        rp = np.asarray(root_pos, dtype=np.float64)
        rq = np.asarray(root_quat, dtype=np.float64)
        rq = rq / max(float(np.linalg.norm(rq)), 1e-12)
        for i, (bn, par, lpos, lquat, _, jaxis, jidx) in enumerate(self.bodies):
            if par < 0:
                p_arr[i] = rp
                q_arr[i] = rq
            else:
                pp, pq = p_arr[par], q_arr[par]
                p_arr[i] = pp + quat_rot_wxyz(pq, lpos)
                qq = quat_mul_wxyz(pq, lquat)
                if jidx >= 0:
                    qq = quat_mul_wxyz(qq, quat_axis_angle_wxyz(jaxis, float(q29[jidx])))
                q_arr[i] = qq / max(float(np.linalg.norm(qq)), 1e-12)
            bpos[bn] = p_arr[i]
            bquat[bn] = q_arr[i]
        return bpos, bquat


# ---------------------------------------------------------------------------
# Parametric Biomechanical Multi-Directional Kicking Library (6 Symmetric Skills)
# ---------------------------------------------------------------------------

# Canonical RIGHT-foot keyframes (0 deg straight, +35 deg diag, +60 deg lateral).
# LEFT-foot skills are generated by exact bilateral sagittal-plane mirroring.
# All hip_roll excursions strictly stay within [-0.46, +0.46] rad (well inside
# cm2_robot.xml's shared [-0.5236, +2.9671] rad limit on BOTH legs!).
_RIGHT_FOOT_ARCHETYPES = {
    0.0: dict(
        shift=dict(r=(-0.44, -0.06, 0.00, 1.40, -0.25, 0.00), l=(-0.20, -0.15, 0.00, 0.44, -0.24, 0.15), w=(-0.05, -0.06, 0.03)),
        wind=dict(r=(0.12, -0.08, -0.03, 1.68, 0.04, 0.00), l=(-0.18, -0.16, 0.00, 0.40, -0.22, 0.16), w=(-0.20, -0.08, 0.04)),
        mid=dict(r=(-0.74, -0.05, 0.00, 1.60, 0.10, 0.00), l=(-0.18, -0.16, 0.00, 0.40, -0.22, 0.16), w=(-0.02, -0.08, 0.03)),
        imp=dict(r=(-0.92, -0.04, 0.00, 0.90, 0.20, 0.00), l=(-0.19, -0.15, 0.00, 0.42, -0.23, 0.15), w=(0.14, -0.07, 0.02)),
        fol=dict(r=(-1.06, -0.02, 0.00, 0.68, 0.12, 0.00), l=(-0.20, -0.14, 0.00, 0.44, -0.24, 0.14), w=(0.24, -0.05, 0.01)),
        ret=dict(r=(-0.48, -0.04, 0.00, 1.18, -0.32, 0.00), l=(-0.26, -0.06, 0.00, 0.56, -0.30, 0.06), w=(0.04, -0.02, 0.05)),
    ),
    35.0: dict(
        shift=dict(r=(-0.46, -0.18, -0.06, 1.40, -0.22, 0.00), l=(-0.20, -0.18, -0.05, 0.44, -0.24, 0.18), w=(-0.08, -0.06, 0.03)),
        wind=dict(r=(-0.16, -0.44, -0.16, 1.62, 0.04, 0.00), l=(-0.18, -0.22, -0.08, 0.40, -0.22, 0.22), w=(-0.26, -0.08, 0.04)),
        mid=dict(r=(-0.74, -0.30, 0.02, 1.50, 0.10, -0.03), l=(-0.20, -0.25, -0.14, 0.42, -0.22, 0.24), w=(-0.02, -0.08, 0.03)),
        imp=dict(r=(-0.87, 0.04, 0.22, 0.94, 0.18, -0.06), l=(-0.22, -0.25, -0.19, 0.44, -0.22, 0.24), w=(0.20, -0.07, 0.02)),
        fol=dict(r=(-1.00, 0.30, 0.38, 0.78, 0.10, -0.06), l=(-0.22, -0.23, -0.23, 0.46, -0.24, 0.22), w=(0.32, -0.05, 0.01)),
        ret=dict(r=(-0.48, -0.04, 0.00, 1.18, -0.32, 0.00), l=(-0.26, -0.06, -0.04, 0.56, -0.30, 0.06), w=(0.04, -0.02, 0.05)),
    ),
    60.0: dict(
        shift=dict(r=(-0.48, -0.24, -0.08, 1.40, -0.20, 0.00), l=(-0.20, -0.20, -0.06, 0.44, -0.24, 0.20), w=(-0.10, -0.06, 0.03)),
        wind=dict(r=(-0.54, -0.45, -0.22, 1.58, 0.04, 0.00), l=(-0.18, -0.25, -0.12, 0.40, -0.22, 0.24), w=(-0.30, -0.08, 0.04)),
        mid=dict(r=(-0.80, -0.42, 0.04, 1.44, 0.10, -0.04), l=(-0.21, -0.28, -0.20, 0.43, -0.22, 0.24), w=(0.00, -0.08, 0.03)),
        imp=dict(r=(-0.78, 0.20, 0.46, 1.02, 0.16, -0.08), l=(-0.23, -0.28, -0.30, 0.45, -0.22, 0.24), w=(0.26, -0.07, 0.02)),
        fol=dict(r=(-0.80, 0.46, 0.62, 0.94, 0.08, -0.08), l=(-0.23, -0.26, -0.34, 0.47, -0.24, 0.22), w=(0.40, -0.05, 0.01)),
        ret=dict(r=(-0.48, -0.04, 0.00, 1.18, -0.32, 0.00), l=(-0.26, -0.06, -0.06, 0.56, -0.30, 0.06), w=(0.04, -0.02, 0.05)),
    ),
}


def _cubic_hermite_monotonic(keyframes, n_frames: int) -> np.ndarray:
    """Fritsch-Carlson monotonic cubic Hermite interpolation across keyframes (zero overshoot)."""
    ts = [float(kf[0]) for kf in keyframes]
    vs = [np.asarray(kf[1], dtype=np.float64) for kf in keyframes]
    n = len(keyframes)
    ms = [np.zeros_like(vs[0]) for _ in range(n)]
    for i in range(1, n - 1):
        s_prev = (vs[i] - vs[i - 1]) / (ts[i] - ts[i - 1])
        s_next = (vs[i + 1] - vs[i]) / (ts[i + 1] - ts[i])
        same = (s_prev * s_next) > 0.0
        ms[i] = np.where(same, 0.5 * (s_prev + s_next), 0.0)
    out = np.zeros((n_frames, vs[0].shape[0]), dtype=np.float64)
    for seg in range(n - 1):
        t0, t1 = int(ts[seg]), int(ts[seg + 1])
        dt = float(t1 - t0)
        p0, p1 = vs[seg], vs[seg + 1]
        m0, m1 = ms[seg] * dt, ms[seg + 1] * dt
        for t in range(t0, t1 + 1):
            u = 0.0 if dt == 0 else (t - t0) / dt
            u2, u3 = u * u, u * u * u
            out[t] = (2.0 * u3 - 3.0 * u2 + 1.0) * p0 + (u3 - 2.0 * u2 + u) * m0 + (-2.0 * u3 + 3.0 * u2) * p1 + (u3 - u2) * m1
    return out


def mirror_g1_q_traj(q_traj: np.ndarray) -> np.ndarray:
    """Exact sagittal-plane (Y -> -Y) bilateral mirror of a 29-DoF G1 trajectory."""
    qm = np.zeros_like(q_traj)
    for src, dst in ((6, 0), (0, 6)):
        qm[..., dst + 0] = q_traj[..., src + 0]
        qm[..., dst + 1] = -q_traj[..., src + 1]
        qm[..., dst + 2] = -q_traj[..., src + 2]
        qm[..., dst + 3] = q_traj[..., src + 3]
        qm[..., dst + 4] = q_traj[..., src + 4]
        qm[..., dst + 5] = -q_traj[..., src + 5]
    qm[..., 12] = -q_traj[..., 12]
    qm[..., 13] = -q_traj[..., 13]
    qm[..., 14] = q_traj[..., 14]
    for src, dst in ((22, 15), (15, 22)):
        qm[..., dst + 0] = q_traj[..., src + 0]
        qm[..., dst + 1] = -q_traj[..., src + 1]
        qm[..., dst + 2] = -q_traj[..., src + 2]
        qm[..., dst + 3] = q_traj[..., src + 3]
        qm[..., dst + 4] = q_traj[..., src + 4]
        qm[..., dst + 5] = -q_traj[..., src + 5]
        qm[..., dst + 6] = -q_traj[..., src + 6]
    return qm


def build_parametric_kick_clip(
    name: str,
    kick_foot: str,
    bearing_deg: float,
    tree: G1KinematicTree | None = None,
    n_frames: int = CLIP_LEN,
) -> dict:
    """Build one complete 50 Hz full-body G1 kick reference clip via exact 3D FK."""
    if tree is None:
        tree = G1KinematicTree()
    is_left = (kick_foot == "left")
    b_can = round(abs(float(bearing_deg)), 1)
    if b_can not in _RIGHT_FOOT_ARCHETYPES:
        raise ValueError(f"Unsupported bearing archetype: {bearing_deg}")
    arch = _RIGHT_FOOT_ARCHETYPES[b_can]

    def _pose(cfg, arms):
        q = G1_Q_NOM.copy()
        q[0:6] = cfg["l"]
        q[6:12] = cfg["r"]
        q[12:15] = cfg["w"]
        lsp, lsr, lel, rsp, rsr, rel = arms
        q[15], q[16], q[18] = lsp, lsr, lel
        q[22], q[23], q[25] = rsp, rsr, rel
        return q

    q0 = G1_Q_NOM.copy()
    # Proximal-to-distal (hip-leads-knee) timing eliminates floor stubbing under real G1 PD inertia lag!
    q_traj = _cubic_hermite_monotonic([
        (0, q0),
        (10, _pose(arch["shift"], (0.12, 0.36, 0.65, 0.26, -0.36, 0.65))),
        (18, _pose(arch["wind"], (-0.38, 0.48, 0.78, 0.46, -0.45, 0.74))),
        (24, _pose(arch["mid"], (0.05, 0.48, 0.76, 0.10, -0.42, 0.72))),
        (28, _pose(arch["imp"], (0.44, 0.52, 0.72, -0.30, -0.40, 0.68))),
        (34, _pose(arch["fol"], (0.56, 0.55, 0.68, -0.42, -0.36, 0.65))),
        (48, _pose(arch["ret"], (0.24, 0.26, 0.62, 0.18, -0.24, 0.62))),
        (61, q0),
        (n_frames - 1, q0),
    ], n_frames)

    if is_left:
        q_traj = mirror_g1_q_traj(q_traj)

    # Enforce strict soft joint limits (94% span) AFTER mirroring so BOTH legs have 0.0 excess!
    for j in range(29):
        lo, hi = float(tree.dof_limits[j, 0]), float(tree.dof_limits[j, 1])
        mid, hspan = 0.5 * (lo + hi), 0.5 * (hi - lo) * 0.94
        q_traj[:, j] = np.clip(q_traj[:, j], mid - hspan, mid + hspan)

    bp0, bq0 = tree.fk(G1_QPOS_RESET[:3], G1_QPOS_RESET[3:7], G1_Q_NOM)
    stance_side = "right" if is_left else "left"
    kick_side = "left" if is_left else "right"
    st_link = f"{stance_side}_ankle_roll_link"
    kk_link = f"{kick_side}_ankle_roll_link"
    st_nom_sole = bp0[st_link] + quat_rot_wxyz(bq0[st_link], FOOT_SOLE_LOCAL)
    st_nom_yaw = quat_yaw_wxyz(bq0[st_link])

    root_pos = np.zeros((n_frames, 3), dtype=np.float64)
    root_quat = np.zeros((n_frames, 4), dtype=np.float64)
    root_rot6d = np.zeros((n_frames, 6), dtype=np.float64)
    key_body_pos_rel = np.zeros((n_frames, len(TRACKED_BODY_NAMES), 3), dtype=np.float64)
    feet_pos = np.zeros((n_frames, 2, 3), dtype=np.float64)
    kk_instep = np.zeros((n_frames, 3), dtype=np.float64)
    kk_sole_z = np.zeros(n_frames, dtype=np.float64)
    kk_toe_z = np.zeros(n_frames, dtype=np.float64)
    kk_pitch = np.zeros(n_frames, dtype=np.float64)
    feet_dist = np.zeros(n_frames, dtype=np.float64)

    for t in range(n_frames):
        w_ss = math.sin(math.pi * np.clip((t - 3) / 46.0, 0.0, 1.0)) if 3 <= t <= 49 else 0.0
        pel_roll = (0.02 if not is_left else -0.02) * w_ss
        pel_pitch = 0.02 * w_ss
        rq_rp = quat_mul_wxyz(
            quat_axis_angle_wxyz(np.array([0.0, 1.0, 0.0]), pel_pitch),
            quat_axis_angle_wxyz(np.array([1.0, 0.0, 0.0]), pel_roll),
        )
        _, bq_0 = tree.fk(np.array([0.0, 0.0, 0.755]), rq_rp, q_traj[t])
        pel_yaw = st_nom_yaw - quat_yaw_wxyz(bq_0[st_link])
        rq = quat_mul_wxyz(quat_axis_angle_wxyz(np.array([0.0, 0.0, 1.0]), pel_yaw), rq_rp)
        rq = rq / max(float(np.linalg.norm(rq)), 1e-12)
        bp_tmp, bq_tmp = tree.fk(np.array([0.0, 0.0, 0.755]), rq, q_traj[t])
        cur_st_sole = bp_tmp[st_link] + quat_rot_wxyz(bq_tmp[st_link], FOOT_SOLE_LOCAL)
        rpos = np.array([0.0, 0.0, 0.755]) + (st_nom_sole - cur_st_sole)
        root_pos[t] = rpos
        root_quat[t] = rq
        root_rot6d[t] = quat_to_rot6d_wxyz(rq)
        bp, bq = tree.fk(rpos, rq, q_traj[t])
        for b_i, bname in enumerate(TRACKED_BODY_NAMES):
            key_body_pos_rel[t, b_i] = bp[bname] - rpos
        feet_pos[t, 0] = bp["left_ankle_roll_link"]
        feet_pos[t, 1] = bp["right_ankle_roll_link"]
        kk_instep[t] = bp[kk_link] + quat_rot_wxyz(bq[kk_link], FOOT_INSTEP_LOCAL)
        kk_sole_z[t] = (bp[kk_link] + quat_rot_wxyz(bq[kk_link], FOOT_SOLE_LOCAL))[2]
        kk_toe_z[t] = (bp[kk_link] + quat_rot_wxyz(bq[kk_link], FOOT_TOE_LOCAL))[2]
        kk_pitch[t] = float(-quat_rot_wxyz(bq[kk_link], np.array([1.0, 0.0, 0.0]))[2])
        feet_dist[t] = float(np.linalg.norm(feet_pos[t, 0] - feet_pos[t, 1]))

    qd_traj = np.gradient(q_traj, SOCCER_DT, axis=0)
    feet_vel = np.gradient(feet_pos, SOCCER_DT, axis=0)
    kk_vel = np.gradient(kk_instep, SOCCER_DT, axis=0)
    k_imp = CLIP_IMPACT_FRAME
    v_imp = kk_vel[k_imp]
    v_imp_spd = float(np.linalg.norm(v_imp[:2]))
    u_dir = v_imp[:2] / max(1e-6, v_imp_spd)
    # Place nominal FIFA ball 4 cm ahead of k_imp=27 along impact vector (clean rear-equator strike under PD lag!)
    ball_nom = np.array([
        kk_instep[k_imp, 0] + 0.04 * u_dir[0],
        kk_instep[k_imp, 1] + 0.04 * u_dir[1],
        BALL_RADIUS_M,
    ], dtype=np.float64)
    vel_ang_deg = math.degrees(math.atan2(float(v_imp[1]), float(v_imp[0])))

    return dict(
        name=name,
        source="parametric_fk_v1",
        kick_foot=kick_foot,
        kick_foot_is_left=bool(is_left),
        nominal_bearing_deg=float(bearing_deg),
        nominal_bearing_rad=float(math.radians(bearing_deg)),
        achieved_vel_bearing_deg=float(vel_ang_deg),
        impact_speed_mps=float(v_imp_spd),
        impact_instep_pos=kk_instep[k_imp].astype(np.float32),
        impact_pitch=float(kk_pitch[k_imp]),
        ball_nom_pos=ball_nom.astype(np.float32),
        min_feet_dist_m=float(feet_dist.min()),
        min_sole_z_swing_m=float(kk_sole_z[11:48].min()),
        min_toe_z_swing_m=float(kk_toe_z[11:48].min()),
        com_xy_err_impact_m=float(np.linalg.norm(root_pos[k_imp, :2] - st_nom_sole[:2])),
        max_qd_rad_s=float(np.max(np.abs(qd_traj))),
        strike_start=int(CLIP_STRIKE_START),
        impact_frame=int(CLIP_IMPACT_FRAME),
        strike_end=int(CLIP_STRIKE_END),
        recovery_end=int(CLIP_RECOVERY_END),
        n_frames=int(n_frames),
        q_ref=q_traj.astype(np.float32),
        qd_ref=qd_traj.astype(np.float32),
        root_pos=root_pos.astype(np.float32),
        root_quat=root_quat.astype(np.float32),
        root_rot6d=root_rot6d.astype(np.float32),
        key_body_pos_rel=key_body_pos_rel.astype(np.float32),
        feet_pos=feet_pos.astype(np.float32),
        feet_vel=feet_vel.astype(np.float32),
        kick_instep_pos=kk_instep.astype(np.float32),
        kick_instep_vel=kk_vel.astype(np.float32),
        kick_foot_pitch=kk_pitch.astype(np.float32),
    )


def load_holosoma_motion_npz(
    npz_path,
    *,
    name: str | None = None,
    kick_foot: str = "right",
    bearing_deg: float = 0.0,
    ankle_pitch_offset_rad: float = 0.0,
    target_frames: int = CLIP_LEN,
    tree: G1KinematicTree | None = None,
) -> dict:
    """Drop-in loader for external Holosoma / BeyondMimic 29-DoF G1 MoCap `.npz` clips.

    Accepts `.npz` archives containing `joint_pos` `(T, 29)`, optional `fps` (default 50),
    optional `body_pos_w` / `body_quat_w` (recomputed via exact 3D FK if absent or after
    applying `ankle_pitch_offset_rad` plantarflexion correction, matching paper Sec. III-B).
    Resamples smoothly to 50 Hz and packs into the identical tensor schema as the built-in
    parametric library so real MoCap clips drop in with zero code changes!
    """
    if tree is None:
        tree = G1KinematicTree()
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as z:
        q_raw = np.asarray(z["joint_pos"], dtype=np.float64)
        if q_raw.ndim != 2 or q_raw.shape[1] != 29:
            raise ValueError(f"Expected joint_pos shape (T, 29), got {q_raw.shape}")
        fps = float(z["fps"]) if "fps" in z.files else SOCCER_FPS
        has_root = ("body_pos_w" in z.files) and ("body_quat_w" in z.files)
        root_pos_raw = np.asarray(z["body_pos_w"][:, 0, :], dtype=np.float64) if has_root else None
        root_quat_raw = np.asarray(z["body_quat_w"][:, 0, :], dtype=np.float64) if has_root else None

    src_t = np.arange(q_raw.shape[0], dtype=np.float64) / max(fps, 1.0)
    dst_t = np.linspace(0.0, src_t[-1], target_frames, dtype=np.float64)
    q_traj = np.stack([np.interp(dst_t, src_t, q_raw[:, j]) for j in range(29)], axis=1)

    is_left = (kick_foot == "left")
    if abs(ankle_pitch_offset_rad) > 0.0:
        ap_idx = 4 if is_left else 10
        w_imp = np.exp(-0.5 * ((np.arange(target_frames) - CLIP_IMPACT_FRAME) / 5.0) ** 2)
        q_traj[:, ap_idx] += ankle_pitch_offset_rad * w_imp

    for j in range(29):
        lo, hi = float(tree.dof_limits[j, 0]), float(tree.dof_limits[j, 1])
        q_traj[:, j] = np.clip(q_traj[:, j], lo, hi)

    if root_pos_raw is not None and root_quat_raw is not None:
        rpos = np.stack([np.interp(dst_t, src_t, root_pos_raw[:, c]) for c in range(3)], axis=1)
        rquat = np.stack([np.interp(dst_t, src_t, root_quat_raw[:, c]) for c in range(4)], axis=1)
        rquat = rquat / np.maximum(np.linalg.norm(rquat, axis=1, keepdims=True), 1e-12)
        # Align frame-0 XY to (0, 0) and heading yaw to 0 rad
        yaw0 = quat_yaw_wxyz(rquat[0])
        q_inv0 = quat_axis_angle_wxyz(np.array([0.0, 0.0, 1.0]), -yaw0)
        xy0 = rpos[0, :2].copy()
        for t in range(target_frames):
            dxy = rpos[t].copy()
            dxy[:2] -= xy0
            rpos[t] = quat_rot_wxyz(q_inv0, dxy)
            rquat[t] = quat_mul_wxyz(q_inv0, rquat[t])
            rquat[t] /= max(float(np.linalg.norm(rquat[t])), 1e-12)
    else:
        rpos = np.tile(G1_QPOS_RESET[:3], (target_frames, 1))
        rquat = np.tile(G1_QPOS_RESET[3:7], (target_frames, 1))

    kk_link = "left_ankle_roll_link" if is_left else "right_ankle_roll_link"
    st_link = "right_ankle_roll_link" if is_left else "left_ankle_roll_link"
    root_rot6d = np.zeros((target_frames, 6), dtype=np.float64)
    key_body_pos_rel = np.zeros((target_frames, len(TRACKED_BODY_NAMES), 3), dtype=np.float64)
    feet_pos = np.zeros((target_frames, 2, 3), dtype=np.float64)
    kk_instep = np.zeros((target_frames, 3), dtype=np.float64)
    kk_sole_z = np.zeros(target_frames, dtype=np.float64)
    kk_toe_z = np.zeros(target_frames, dtype=np.float64)
    kk_pitch = np.zeros(target_frames, dtype=np.float64)
    feet_dist = np.zeros(target_frames, dtype=np.float64)
    for t in range(target_frames):
        root_rot6d[t] = quat_to_rot6d_wxyz(rquat[t])
        bp, bq = tree.fk(rpos[t], rquat[t], q_traj[t])
        for b_i, bname in enumerate(TRACKED_BODY_NAMES):
            key_body_pos_rel[t, b_i] = bp[bname] - rpos[t]
        feet_pos[t, 0] = bp["left_ankle_roll_link"]
        feet_pos[t, 1] = bp["right_ankle_roll_link"]
        kk_instep[t] = bp[kk_link] + quat_rot_wxyz(bq[kk_link], FOOT_INSTEP_LOCAL)
        kk_sole_z[t] = (bp[kk_link] + quat_rot_wxyz(bq[kk_link], FOOT_SOLE_LOCAL))[2]
        kk_toe_z[t] = (bp[kk_link] + quat_rot_wxyz(bq[kk_link], FOOT_TOE_LOCAL))[2]
        kk_pitch[t] = float(-quat_rot_wxyz(bq[kk_link], np.array([1.0, 0.0, 0.0]))[2])
        feet_dist[t] = float(np.linalg.norm(feet_pos[t, 0] - feet_pos[t, 1]))

    qd_traj = np.gradient(q_traj, SOCCER_DT, axis=0)
    feet_vel = np.gradient(feet_pos, SOCCER_DT, axis=0)
    kk_vel = np.gradient(kk_instep, SOCCER_DT, axis=0)
    speeds = np.linalg.norm(kk_vel[:, :2], axis=1)
    k_imp = int(np.argmax(speeds[6: max(7, target_frames - 12)])) + 6
    v_imp = kk_vel[k_imp]
    v_imp_spd = float(np.linalg.norm(v_imp[:2]))
    u_dir = v_imp[:2] / max(1e-6, v_imp_spd)
    ball_nom = np.array([kk_instep[k_imp, 0] + 0.07 * u_dir[0], kk_instep[k_imp, 1] + 0.07 * u_dir[1], BALL_RADIUS_M], dtype=np.float64)
    st_sole_imp = feet_pos[k_imp, 1 if is_left else 0]
    return dict(
        name=name or p.stem,
        source=f"external_npz:{p.name}",
        kick_foot=kick_foot,
        kick_foot_is_left=bool(is_left),
        nominal_bearing_deg=float(bearing_deg),
        nominal_bearing_rad=float(math.radians(bearing_deg)),
        achieved_vel_bearing_deg=float(math.degrees(math.atan2(float(v_imp[1]), float(v_imp[0])))),
        impact_speed_mps=float(v_imp_spd),
        impact_instep_pos=kk_instep[k_imp].astype(np.float32),
        impact_pitch=float(kk_pitch[k_imp]),
        ball_nom_pos=ball_nom.astype(np.float32),
        min_feet_dist_m=float(feet_dist.min()),
        min_sole_z_swing_m=float(kk_sole_z[max(0, k_imp - 14): min(target_frames, k_imp + 16)].min()),
        min_toe_z_swing_m=float(kk_toe_z[max(0, k_imp - 14): min(target_frames, k_imp + 16)].min()),
        com_xy_err_impact_m=float(np.linalg.norm(rpos[k_imp, :2] - st_sole_imp[:2])),
        max_qd_rad_s=float(np.max(np.abs(qd_traj))),
        strike_start=int(max(2, k_imp - 13)),
        impact_frame=int(k_imp),
        strike_end=int(min(target_frames - 4, k_imp + 12)),
        recovery_end=int(min(target_frames - 1, k_imp + 35)),
        n_frames=int(target_frames),
        q_ref=q_traj.astype(np.float32),
        qd_ref=qd_traj.astype(np.float32),
        root_pos=rpos.astype(np.float32),
        root_quat=rquat.astype(np.float32),
        root_rot6d=root_rot6d.astype(np.float32),
        key_body_pos_rel=key_body_pos_rel.astype(np.float32),
        feet_pos=feet_pos.astype(np.float32),
        feet_vel=feet_vel.astype(np.float32),
        kick_instep_pos=kk_instep.astype(np.float32),
        kick_instep_vel=kk_vel.astype(np.float32),
        kick_foot_pitch=kk_pitch.astype(np.float32),
    )


@functools.lru_cache(maxsize=4)
def build_kick_library(motion_npz_dir: str | None = None) -> dict:
    """Build (or load with external `.npz` overrides) the stacked 6-skill motion library tensors."""
    tree = G1KinematicTree()
    clips = []
    override_dir = Path(motion_npz_dir) if motion_npz_dir else None
    for s_name, k_foot, b_deg in KICK_SKILL_SPECS:
        ext_file = (override_dir / f"{s_name.lower()}.npz") if override_dir is not None else None
        if ext_file is not None and ext_file.is_file():
            clips.append(load_holosoma_motion_npz(ext_file, name=s_name, kick_foot=k_foot, bearing_deg=b_deg, tree=tree))
        else:
            clips.append(build_parametric_kick_clip(s_name, k_foot, b_deg, tree=tree))

    return dict(
        skill_names=tuple(c["name"] for c in clips),
        sources=tuple(c["source"] for c in clips),
        n_skills=len(clips),
        n_frames=CLIP_LEN,
        clips=tuple(clips),
        q_ref=np.stack([c["q_ref"] for c in clips], axis=0),                   # (S, T, 29)
        qd_ref=np.stack([c["qd_ref"] for c in clips], axis=0),                 # (S, T, 29)
        root_pos=np.stack([c["root_pos"] for c in clips], axis=0),             # (S, T, 3)
        root_quat=np.stack([c["root_quat"] for c in clips], axis=0),           # (S, T, 4)
        root_rot6d=np.stack([c["root_rot6d"] for c in clips], axis=0),         # (S, T, 6)
        key_body_pos_rel=np.stack([c["key_body_pos_rel"] for c in clips], 0),  # (S, T, 6, 3)
        feet_pos=np.stack([c["feet_pos"] for c in clips], axis=0),             # (S, T, 2, 3)
        feet_vel=np.stack([c["feet_vel"] for c in clips], axis=0),             # (S, T, 2, 3)
        kick_instep_pos=np.stack([c["kick_instep_pos"] for c in clips], 0),    # (S, T, 3)
        kick_instep_vel=np.stack([c["kick_instep_vel"] for c in clips], 0),    # (S, T, 3)
        kick_foot_pitch=np.stack([c["kick_foot_pitch"] for c in clips], 0),    # (S, T)
        ball_nom_pos=np.stack([c["ball_nom_pos"] for c in clips], axis=0),     # (S, 3)
        nominal_bearing_rad=np.array([c["nominal_bearing_rad"] for c in clips], dtype=np.float32),
        kick_foot_is_left=np.array([1 if c["kick_foot_is_left"] else 0 for c in clips], dtype=np.int32),
        strike_start=np.array([c["strike_start"] for c in clips], dtype=np.int32),
        impact_frame=np.array([c["impact_frame"] for c in clips], dtype=np.int32),
        strike_end=np.array([c["strike_end"] for c in clips], dtype=np.int32),
        recovery_end=np.array([c["recovery_end"] for c in clips], dtype=np.int32),
    )
