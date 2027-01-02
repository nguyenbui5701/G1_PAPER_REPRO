"""CM5-C: ContactMimic Table 1 Row 10 — Pick Up 6-DOF Box (Free-Object Bimanual Grasp & Lift).

Single proprioception-only whole-body residual PPO policy over frozen LP1 on
Unitree G1 interacting with a free 6-DOF rigid box (`<freejoint>`, `nq=43, nv=41,
nu=29`, `mass=0.75 kg`, high-grip rubber contact `condim=3, mu=1.10, solref="0.035 1.0"`)
resting on a depth-perturbable narrow support pedestal (`z_top = 0.645 m`).

Commanded by bimanual binary contact label c_bar_t in {[0,0], [1,1]} on the SAME
vertical bimanual lifting trajectory (`z: 0.710 m -> 0.860 m`, `Δz = +15 cm`; Fig. 3):
  - c_bar = [1, 1] (PICK_ON): reaches symmetrically to the ±Y faces of the box,
    clamps bimanually (~8–12 N/hand), and lifts the free 6-DOF box >= +10 cm into
    the air (`dwell >= 20` controls, `0` drops, `0` table collisions).
  - c_bar = [0, 0] (PICK_OFF): executes the EXACT SAME upward bimanual lifting
    arc (`hand_lift >= +10 cm`) hovering ~6 cm outside the box sides with 0.0 N
    contact and < 5 mm box displacement (matching ContactMimic Fig. 3 & Table 8).

Includes mandatory live MJX (iter=8/8) vs CPU (iter=50/20) 6-DOF bimanual clamp
solver parity gate before Adam step 1, 7-mode independent CPU MuJoCo evaluation
(Near/Nom/Far ON/OFF + Stance), and built-in §4.6 Linear Probe.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
from pathlib import Path
import resource
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import host_audit as h
from research.cmul import native_eval as n

CM5_PICK_PHASE = "cm5-pickup"
CM5_PICK_PERMISSION = "CM5_PICKUP_R5_7M_3584SGD"
CM5_PICK_V2_PHASE = "cm5-pickup-v2"
CM5_PICK_V2_PERMISSION = "CM5_PICKUP_V2_7M_3584SGD"
CM5_PICK_V3_PHASE = "cm5-pickup-v3"
CM5_PICK_V3_PERMISSION = "CM5_PICKUP_V3_7M_3584SGD"
CM5_PICK_V4_PHASE = "cm5-pickup-v4"
CM5_PICK_V4_PERMISSION = "CM5_PICKUP_V4_8M_4096SGD"
CM5_PICK_V4_S2_PHASE = "cm5-pickup-v4-s2"
CM5_PICK_V4_S2_PERMISSION = "CM5_PICKUP_V4_S2_7M_3584SGD"
CM5_PICK_V5_PHASE = "cm5-pickup-v5"
CM5_PICK_V5_PERMISSION = "CM5_PICKUP_V5_R3_8M_4096SGD"
CM5_PICK_V5_S2_PHASE = "cm5-pickup-v5-s2"
CM5_PICK_V5_S2_PERMISSION = "CM5_PICKUP_V5_S2_9M_4608SGD"
CM5_PICK_V5_S3_PHASE = "cm5-pickup-v5-s3"
CM5_PICK_V5_S3_PERMISSION = "CM5_PICKUP_V5_S3_9M_4608SGD"
CM5_PICK_V5_S4_PHASE = "cm5-pickup-v5-s4"
CM5_PICK_V5_S4_PERMISSION = "CM5_PICKUP_V5_S4_7M_3584SGD"
CM5_PICK_V5_S5_PHASE = "cm5-pickup-v5-s5"
CM5_PICK_V5_S5_PERMISSION = "CM5_PICKUP_V5_S5_9M_4608SGD"
CM5_PICK_V5_S6_PHASE = "cm5-pickup-v5-s6"
CM5_PICK_V5_S6_PERMISSION = "CM5_PICKUP_V5_S6_9M_4608SGD"
CM5_PICK_V5_S7_PHASE = "cm5-pickup-v5-s7"
CM5_PICK_V5_S7_PERMISSION = "CM5_PICKUP_V5_S7_7M_3584SGD"
CM4_S3_ARCHIVE_SHA = "74625fea2618ea9d68ef4fe70b2c01da7219076c10a7c6ac4ff01d446708fa4e"
CM5_PICK_R5_ARCHIVE_SHA = "275190a7c8c391d6b0238f220392e86b6dcd7c945c03be1a09f83ad554417be1"
CM5_PICK_V2_ARCHIVE_SHA = "b1f44dd1c184482846f5355eb91f8beaea741f709066a6d527f68d91f73c6834"
CM5_PICK_V3_ARCHIVE_SHA = "e52ac9b322f3e08541f1c5a8c00a122117cd81f8331351243e4429fbbf63e286"
CM5_PICK_V4_ARCHIVE_SHA = "8ce378163f0c1fc434785f4e17bf8e58c8fa8e507bad6a58fec780d34ffc47a4"
CM5_PICK_V4_S2_ARCHIVE_SHA = "f9c0774e5f17ef3918229ae827774a1628a57839f791a6b26ab1e927749cac8c"
CM5_PICK_V5_ARCHIVE_SHA = "d6b49215cc1f6b3a48f465f215b0d06ed2e0e67fed6714f12d94d9c07fdd0ed7"
CM5_PICK_V5_S2_ARCHIVE_SHA = "4d5c24c84d7fe6af4bc2352afbd53a861d2f2296dbe8c205c7184697de89e074"
CM5_PICK_V5_S3_ARCHIVE_SHA = "f9da86d5f77f54f0bf8aa6808ac86c7ab7d0647ff7842a9671bdf8918c3db4d3"
CM5_PICK_V5_S4_ARCHIVE_SHA = "7808ab237113f05f903ffe8ced79acb3ebd9551387f5bb6f7fa9c71d6fe27042"
CM5_PICK_V5_S5_ARCHIVE_SHA = "5294e7dd36da1f9cfb3a8a622513b1a9662d514709ec073298641d983e2c28a5"
CM5_PICK_V5_S6_ARCHIVE_SHA = "48dc5890d44c02ded398a568f1a219f09b1fcba97db0f1af7978e7ba1e0acdad"
CM5_PICK_V4_FINAL_PIN = dict(
    file="policy_CM5_PICKUP_V4_FINAL.npz",
    bytes=201946,
    sha256="ebe34435b4f3512ae5fabbbecede7250dd5c86a80830f82f1280508cc8eb4fbf",
    slot="iarl_cm5-pickup-v4_native_once_93376cfae5cffd899f375c31c957849d6b8fa5ec69a088799278f91b7a54afd4",
    arch="cm5_pickup_cmd_skip",
)
CM5_PICK_V5_S2_FINAL_PIN = dict(
    file="policy_CM5_PICKUP_V5_S2_FINAL.npz",
    bytes=201958,
    sha256="e2b219ae7c97f43a866bae55377316b302e98995100be8970f8b3b2c092c904c",
    slot="iarl_cm5-pickup-v5-s2_native_once_aaa5c72604b3b9dbc7f6c9a44e9509e45187910feba94b8ba3084453b073bd34",
    arch="cm5_pickup_cmd_skip",
)
CM5_PICK_V5_S3_FINAL_PIN = dict(
    file="policy_CM5_PICKUP_V5_S3_FINAL.npz",
    bytes=201958,
    sha256="305b1d55358a881ee16ede923f88d55a6614f2c58cbdbc70eda95907b4722c48",
    slot="iarl_cm5-pickup-v5-s3_native_once_7db61cef19785e42930aa3b75c9a5c54c69df5a91d98b4bc51f96ede0139d38f",
    arch="cm5_pickup_cmd_skip",
)
CM5_PICK_V5_S4_BEST_PIN = dict(
    file="policy_CM5_PICKUP_V5_S4_BEST.npz",
    bytes=202014,
    sha256="9bee089f0cc7294f08726861898730a8cb540d5eb57cc8d495da896db2740559",
    slot="iarl_cm5-pickup-v5-s4_native_once_48d56b38d437b2055a4db89843b714456d86a33eb2af36b23a015e95b444bcab",
    arch="cm5_pickup_cmd_skip",
)
CM5_PICK_V5_S5_FINAL_PIN = dict(
    file="policy_CM5_PICKUP_V5_S5_FINAL.npz",
    bytes=201958,
    sha256="34834c107e5a0478fa5670e59c67b4dc997b5d284efb26b7f306c02d961efe70",
    slot="iarl_cm5-pickup-v5-s5_native_once_da8a3d771f7eeff3664da7434620c66b11d541f543abad929772392c8243d103",
    arch="cm5_pickup_cmd_skip",
)
CM5_PICK_V5_S6_BEST_PIN = dict(
    file="policy_CM5_PICKUP_V5_S6_BEST.npz",
    bytes=202010,
    sha256="f8d95cda4c8744f8a390ba6c96afd141427675c17f3d9ea870c54230c681c4f8",
    slot="iarl_cm5-pickup-v5-s6_native_once_4fbb5cc007a2f7548b32f866775bbf0e0d8b987de6b7344318986b692f9b4986",
    arch="cm5_pickup_cmd_skip",
)

# Pedestal & Free 6-DOF Box Geometry (FK-verified zero thigh/foot/table collision across ±1.5 cm depth)
TABLE_HALF_SIZE = np.array([0.060, 0.085, 0.3225], dtype=np.float64)
TABLE_NOM_CENTER = np.array([0.280, 0.0, 0.3225], dtype=np.float64)  # top face z_top = 0.645 m, x_min = 0.220 m
# CM5-PICKUP-V4 cantilevered tabletop slab (5 cm thick z in [0.595, 0.645], same z_top=0.645 m; shin clr +0.95 -> +20.45 cm at NEAR!)
TABLE_V4_HALF_SIZE = np.array([0.060, 0.085, 0.025], dtype=np.float64)
TABLE_V4_NOM_CENTER = np.array([0.280, 0.0, 0.620], dtype=np.float64)
TABLE_Z_TOP = float(TABLE_NOM_CENTER[2] + TABLE_HALF_SIZE[2])        # 0.645 m
BOX_HALF_SIZE = np.array([0.068, 0.105, 0.065], dtype=np.float64)    # 13.6 x 21.0 x 13.0 cm
BOX_MASS_KG = 0.75                                                   # weight = 7.36 N
BOX_NOM_POS = np.array([0.280, 0.0, TABLE_Z_TOP + BOX_HALF_SIZE[2]], dtype=np.float64)  # [0.280, 0.0, 0.710]
BOX_HAND_FRICTION_MU = 1.10
BOX_HAND_SOLREF = "0.035 1.0"
BOX_ENV_FRICTION_MU = 0.60
BOX_NO_OBJECT_X = 10.0

# Bimanual grasp & lift schedule (HORIZON = 128 controls = 2.56 s @ 50 Hz)
PICK_APP_START = 12
PICK_CLAMP_START = 38
PICK_LIFT_START = 54
PICK_HOLD_START = 82
PICK_HOLD_END = 128
PICK_Z_START = float(BOX_NOM_POS[2])  # 0.710 m
PICK_Z_LIFT = 0.860                   # +15.0 cm vertical lift
HAND_RADIUS_M = 0.050
PICK_CLAMP_Y_MAG = float(BOX_HALF_SIZE[1] + HAND_RADIUS_M)  # 0.155 m (flush palm contact on ±Y box faces)
PICK_OFF_HOVER_GAP_M = 0.060                                # +6.0 cm lateral hover gap -> |y| = 0.215 m

# Network & observation dimensions
ACTION_DIM = 29
PICK_CMD_DIM = 27  # c_bar_LR(2)+intent(1)+active(1)+alpha(1)+z_ref_n(1)+p_box0(3)+hl_tgt(3)+hr_tgt(3)+bx(1)+cue(3)+drift(3)+clock(2)+hand_z_err(2)+sym_z(1)
PICK_ACTOR_OBS_DIM = 103 + PICK_CMD_DIM  # 130
PICK_PRIV_DIM = 10  # box_dz, box_dxy, f_L, f_R, f_unw, f_self, gap_yL, gap_yR, fl, fr
PICK_CRITIC_OBS_DIM = PICK_ACTOR_OBS_DIM + PICK_PRIV_DIM  # 140
PICK_HIDDEN_DIMS = (192, 96)

# Symmetric bimanual reach authority (FK-verified unsaturated across x=0.265..0.295 m, z=0.710..0.860 m)
PICK_RES_CAP_RAD = np.array([0.15] * 12 + [0.22] * 3 + [0.95] * 7 + [0.95] * 7, dtype=np.float32)
PICK_RES_EMA_BETA = 0.55
PICK_INIT_LOG_STD = np.log(np.array([0.10] * 12 + [0.12] * 3 + [0.15] * 7 + [0.15] * 7, dtype=np.float32))
PICK_LOG_STD_MIN = float(math.log(0.025))
PICK_LOG_STD_MAX = float(math.log(0.35))

# 6 balanced §3.2 decoupled training modes
PMODE_OFF = 0
PMODE_ON = 1
PMODE_PERT_ON = 2
PMODE_PERT_OFF = 3
PMODE_NO_OBJECT = 4
PMODE_STANCE = 5
PICK_MODE_NAMES = ("PICK_OFF", "PICK_ON", "PERTURBED_ON", "PERTURBED_OFF", "NO_OBJECT_LIFT", "PICK_STANCE")
PICK_MODE_FRACTIONS = (0.20, 0.30, 0.18, 0.14, 0.10, 0.08)
PICK_PERTURB_X_RANGE = (-0.015, 0.015)

# PPO budget & optimization
N_ENVS = 1024
HORIZON = 128
PICK_ROLLOUTS = 56
PICK_CRITIC_WARMUP_ROLLOUTS = 2
PICK_TRANSITIONS = N_ENVS * HORIZON * PICK_ROLLOUTS  # 7,340,032
PICK_EPOCHS = 4
PICK_MINIBATCHES = 16
PICK_MAX_ADAM = PICK_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 3,584
PICK_LR_ACTOR_INIT = 2.0e-4
PICK_LR_ACTOR_MIN = 8.0e-5
PICK_LR_ACTOR_MAX = 1.0e-3
PICK_V2_LR_ACTOR_INIT = 3.0e-4
# CM5-PICKUP-V2 ContactMimic Table 6 contact-agnostic (sp, el) reaching & lifting reference (FK-verified on real LP1)
# Leaves (sr, sy) 100% unconstrained so c_bar in {[0,0],[1,1]} solely drives clamp vs hover!
PICK_V2_Q_REST_SP_EL = (0.20, 0.60)
PICK_V2_Q_LOW_SP_EL = (-0.42, 1.18)    # L/R = [0.268, +-0.136, 0.725], g_tbl=+2.42 cm, g_fa=+2.71 cm
PICK_V2_Q_HIGH_SP_EL = (-0.06, 0.18)   # L/R = [0.284, +-0.151, 0.850], +15 cm lift
PICK_V2_HAND_Z_OFFSET = 0.015          # targets hands +1.5 cm above box center (+3.0 cm table clearance)
# CM5-PICKUP-V3 exact XML IK at live pelvis_z=0.755m (monotonic elbow, zero table/forearm collision across +-1.5 cm)
PICK_V3_CLAMP_START = 34
PICK_V3_LIFT_START = 58
PICK_V3_HOLD_START = 86
PICK_V3_Q_LOW_SP_EL = (-0.22, 0.66)    # L/R = [0.282, +-0.151, 0.727] @ sr=+-0.05 (h_tbl=+4.51 cm, fa_box=+2.13 cm)
PICK_V3_Q_HIGH_SP_EL = (-0.02, -0.16)  # L/R = [0.283, +-0.155, 0.877] (+15.0 cm straight vertical lift, h_tbl=+18.96 cm)
PICK_V3_RES_CAP_RAD = np.array([0.15] * 12 + [0.22] * 3 + [0.95] * 4 + [0.20] * 3 + [0.95] * 4 + [0.20] * 3, dtype=np.float32)
PICK_V3_INIT_LOG_STD = np.log(np.array([0.09] * 12 + [0.11] * 3 + [0.16] * 4 + [0.05] * 3 + [0.16] * 4 + [0.05] * 3, dtype=np.float32))
# CM5-PICKUP-V4: cantilevered tabletop + contact-agnostic (sp,el) + symmetric (sr,sy=0) + linear gap_y + arm-focused KL
PICK_V4_ROLLOUTS = 64
PICK_V4_CRITIC_WARMUP_ROLLOUTS = 3
PICK_V4_TRANSITIONS = N_ENVS * HORIZON * PICK_V4_ROLLOUTS  # 8,388,608
PICK_V4_MAX_ADAM = PICK_V4_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 4,096
PICK_V4_LR_ACTOR_INIT = 3.5e-4
PICK_V4_LR_ACTOR_MAX = 1.2e-3
PICK_V4_DEADLINE = 5400
PICK_V4_RES_CAP_RAD = np.array([0.10] * 12 + [0.22] * 3 + [0.95] * 4 + [0.20] * 3 + [0.95] * 4 + [0.20] * 3, dtype=np.float32)
PICK_V4_INIT_LOG_STD = np.log(np.array([0.055] * 12 + [0.10] * 3 + [0.16] * 4 + [0.05] * 3 + [0.16] * 4 + [0.05] * 3, dtype=np.float32))
# FK-verified symmetric sr_mag targets at sy=0: ON gy=-0.59..-0.56 cm clamp (~9-13 N/hand), OFF gy=+5.46..+5.08 cm hover
PICK_V4_SR_REST = 0.20
PICK_V4_SR_APP_ON = 0.14
PICK_V4_SR_CLAMP_LO = 0.045
PICK_V4_SR_CLAMP_HI = 0.015
PICK_V4_SR_OFF_LO = 0.22
PICK_V4_SR_OFF_HI = 0.40
# CM5-PICKUP-V4-S2: warm-started bilateral lift & planted-stance polish from pinned V4 FINAL (ebe34435...)
PICK_V4_S2_ROLLOUTS = 56
PICK_V4_S2_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V4_S2_TRANSITIONS = N_ENVS * HORIZON * PICK_V4_S2_ROLLOUTS  # 7,340,032
PICK_V4_S2_MAX_ADAM = PICK_V4_S2_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 3,584
PICK_V4_S2_LR_ACTOR_INIT = 2.0e-4
PICK_V4_S2_LR_ACTOR_MAX = 5.5e-4
PICK_V4_S2_ELBOW_CAP_RAD = 1.30
PICK_V4_S2_RES_CAP_RAD = np.array(
    [0.10] * 12 + [0.22] * 3 + [0.95, 0.95, 0.95, PICK_V4_S2_ELBOW_CAP_RAD] + [0.20] * 3
    + [0.95, 0.95, 0.95, PICK_V4_S2_ELBOW_CAP_RAD] + [0.20] * 3,
    dtype=np.float32,
)
PICK_V4_S2_INIT_STD_CAP = np.array(
    [0.040] * 12 + [0.065] * 3 + [0.085, 0.085, 0.085, 0.115] + [0.040] * 3
    + [0.085, 0.085, 0.085, 0.115] + [0.040] * 3,
    dtype=np.float32,
)
PICK_V4_S2_INIT_STD_FLOOR = np.array(
    [0.030] * 12 + [0.045] * 3 + [0.065, 0.065, 0.065, 0.100] + [0.030] * 3
    + [0.065, 0.065, 0.065, 0.100] + [0.030] * 3,
    dtype=np.float32,
)
# CM5-PICKUP-V5: manipulation-grade wrist PD (kp=20, kd=0.8) + low-creep box-hand solimp + strict side-flank gate
# + inward squeeze (sr,sy) reference + bilateral pose symmetry (fresh zero-init over frozen LP1)
BOX_V5_WRIST_KP = 20.0
BOX_V5_WRIST_DAMPING = 0.8
BOX_V5_HAND_CONDIM = 4
BOX_V5_HAND_FRICTION_MU = 1.20
BOX_V5_HAND_TORSIONAL_MU = 0.08
BOX_V5_HAND_SOLREF = "0.02 1.0"
BOX_V5_HAND_SOLIMP = "0.95 0.995 0.001 0.5 2"
PICK_V5_WRIST_CAP_RAD = 0.35
PICK_V5_RES_CAP_RAD = np.array(
    [0.10] * 12 + [0.20] * 3 + [0.95, 0.95, 0.95, PICK_V4_S2_ELBOW_CAP_RAD] + [PICK_V5_WRIST_CAP_RAD] * 3
    + [0.95, 0.95, 0.95, PICK_V4_S2_ELBOW_CAP_RAD] + [PICK_V5_WRIST_CAP_RAD] * 3,
    dtype=np.float32,
)
PICK_V5_INIT_LOG_STD = np.log(np.array(
    [0.045] * 12 + [0.080] * 3 + [0.150, 0.150, 0.150, 0.160] + [0.050] * 3
    + [0.150, 0.150, 0.150, 0.160] + [0.050] * 3,
    dtype=np.float32,
))
PICK_V5_LR_ACTOR_INIT = 2.2e-4
PICK_V5_LR_ACTOR_MAX = 8.0e-4
PICK_V5_TARGET_CLAMP_N = 10.5
PICK_V5_SQUEEZE_Y_MAG = 0.132
PICK_V5_FLANK_DZ_MAX = 0.055
PICK_V5_FLANK_DY_MIN = 0.115
PICK_V5_FLANK_DX_MAX = 0.072
PICK_V5_SR_ON_APP = 0.10
PICK_V5_SR_ON_LO = -0.025
PICK_V5_SR_ON_HI = -0.045
PICK_V5_SY_ON_LO = -0.085
PICK_V5_SY_ON_HI = -0.110
# CM5-PICKUP-V5-S2: warm-start from pinned V4 FINAL (ebe34435...) onto proven V5 XML (kp=20, condim=4)
# with split mean/peak force guard, single-hand flank bridge, grasp-gated ON lift, and Adam cold-start LR protection
PICK_V5_S2_ROLLOUTS = 72
PICK_V5_S2_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V5_S2_TRANSITIONS = N_ENVS * HORIZON * PICK_V5_S2_ROLLOUTS  # 9,437,184
PICK_V5_S2_MAX_ADAM = PICK_V5_S2_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 4,608
PICK_V5_S2_LR_ACTOR_INIT = 2.4e-4
PICK_V5_S2_LR_ACTOR_MAX = 6.5e-4
PICK_V5_S2_TARGET_CLAMP_N = 11.5
PICK_V5_S2_DEADLINE = 6000
PICK_V5_S2_INIT_STD_CAP = np.array(
    [0.045] * 12 + [0.070] * 3 + [0.100, 0.100, 0.100, 0.120] + [0.040] * 3
    + [0.100, 0.100, 0.100, 0.120] + [0.040] * 3,
    dtype=np.float32,
)
PICK_V5_S2_INIT_STD_FLOOR = np.array(
    [0.030] * 12 + [0.045] * 3 + [0.070, 0.070, 0.070, 0.090] + [0.030] * 3
    + [0.070, 0.070, 0.070, 0.090] + [0.030] * 3,
    dtype=np.float32,
)
# CM5-PICKUP-V5-S3: zero-shift native warm-start from pinned V5_S2_FINAL (e2b219ae..., 100% flank_both, 0% falls, +0.95 cm lift)
# with tightened 22.5/26.5 N peak cushion, boosted lift gradient + 4 cm milestone, 2-rollout Adam ramp, and wider KL [0.024, 0.040]
PICK_V5_S3_ROLLOUTS = 72
PICK_V5_S3_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V5_S3_TRANSITIONS = N_ENVS * HORIZON * PICK_V5_S3_ROLLOUTS  # 9,437,184
PICK_V5_S3_MAX_ADAM = PICK_V5_S3_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 4,608
PICK_V5_S3_LR_ACTOR_INIT = 2.6e-4
PICK_V5_S3_LR_ACTOR_MAX = 6.0e-4
PICK_V5_S3_TARGET_CLAMP_N = 12.0
PICK_V5_S3_DEADLINE = 6000
PICK_V5_S3_INIT_STD_CAP = np.array(
    [0.038] * 12 + [0.060] * 3 + [0.068, 0.068, 0.068, 0.080] + [0.032] * 3
    + [0.068, 0.068, 0.068, 0.080] + [0.032] * 3,
    dtype=np.float32,
)
PICK_V5_S3_INIT_STD_FLOOR = np.array(
    [0.025] * 12 + [0.040] * 3 + [0.050, 0.050, 0.050, 0.060] + [0.025] * 3
    + [0.050, 0.050, 0.050, 0.060] + [0.025] * 3,
    dtype=np.float32,
)
# CM5-PICKUP-V5-S4: surgical hold-closure warm-start from pinned V5_S3_FINAL (305b1d55..., +15.5-16.3 cm CPU lift, 3/3 OFF PASS)
# Zeroes inherited k=85->86 cue_hold step-shock columns (0.0000 rad k=0..85 diff, 126x shock reduction), replaces cue_hold step
# with smooth 8-step cosine ramp, adds explicit in_hold sustained-hold/drop guard, tightens 21.5/25.0 N upper peak brake, & boosts L/R mirror symmetry.
PICK_V5_S4_ROLLOUTS = 56
PICK_V5_S4_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V5_S4_TRANSITIONS = N_ENVS * HORIZON * PICK_V5_S4_ROLLOUTS  # 7,340,032
PICK_V5_S4_MAX_ADAM = PICK_V5_S4_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 3,584
PICK_V5_S4_LR_ACTOR_INIT = 2.2e-4
PICK_V5_S4_LR_ACTOR_MAX = 5.5e-4
PICK_V5_S4_HOLD_RAMP_STEPS = 8
PICK_V5_S4_DEADLINE = 5400
PICK_V5_S4_INIT_STD_CAP = np.array(
    [0.038] * 12 + [0.060] * 3 + [0.065, 0.065, 0.065, 0.065] + [0.032] * 3
    + [0.065, 0.065, 0.065, 0.065] + [0.032] * 3,
    dtype=np.float32,
)
PICK_V5_S4_INIT_STD_FLOOR = np.array(
    [0.025] * 12 + [0.040] * 3 + [0.048, 0.048, 0.048, 0.052] + [0.025] * 3
    + [0.048, 0.048, 0.048, 0.052] + [0.025] * 3,
    dtype=np.float32,
)
# CM5-PICKUP-V5-S5: zero-shift warm-start from pinned V5_S4_BEST (9bee089f..., +16.85/+17.42 cm CPU lift, dw=14, 3/3 OFF PASS)
# Fixes ALL root + latent flaws: (1) early-clamp urgency k=38..127 & boosted in_lift reward; (2) continuous super-cap peak brake
# above 24.5/26.5 N (0 phobia <=21.5 N, -62/-91 pts at 28/29 N); (3) physical box_dz<0.04 ungrasped guard (no k=86 cliff);
# (4) Z-gated sq_yL/sq_yR + ungrasped prelift guard; (5) payload-aware ON tilt tolerance (removes -8.25/step anti-early-lift tax);
# (6) per-env hand_fmax telemetry & joint CPU-pass BEST selector across 72 rollouts (9.44M transitions).
PICK_V5_S5_ROLLOUTS = 72
PICK_V5_S5_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V5_S5_TRANSITIONS = N_ENVS * HORIZON * PICK_V5_S5_ROLLOUTS  # 9,437,184
PICK_V5_S5_MAX_ADAM = PICK_V5_S5_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 4,608
PICK_V5_S5_LR_ACTOR_INIT = 2.4e-4
PICK_V5_S5_LR_ACTOR_MAX = 6.0e-4
PICK_V5_S5_DEADLINE = 6000
PICK_V5_S5_INIT_STD_CAP = np.array(
    [0.038] * 12 + [0.060] * 3 + [0.068, 0.068, 0.064, 0.072] + [0.034] * 3
    + [0.068, 0.068, 0.064, 0.072] + [0.034] * 3,
    dtype=np.float32,
)
PICK_V5_S5_INIT_STD_FLOOR = np.array(
    [0.025] * 12 + [0.040] * 3 + [0.056, 0.056, 0.052, 0.062] + [0.028] * 3
    + [0.056, 0.056, 0.052, 0.062] + [0.028] * 3,
    dtype=np.float32,
)
# CM5-PICKUP-V5-S6: seamless zero-shift PPO continuation from pinned V5_S5_FINAL (34834c10..., 7/7 CPU HORIZON,
# dw=19/19/19 across NOM/NEAR/FAR_ON, hold=7.09/7.16/7.07 cm, fpk=20.31/22.85/23.43 N << 28 N, 0% falls, 3/3 OFF PASS).
# Keeps 100% identical V5-S5 XML, obs, & reward (zero distribution shift), preserves exact learned log_std without
# artificial inflation, uses sweet-spot lr_actor_init=1.8e-4 + [0.35, 0.70] ramp + calibrated BEST selector across 72 rollouts.
PICK_V5_S6_ROLLOUTS = 72
PICK_V5_S6_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V5_S6_TRANSITIONS = N_ENVS * HORIZON * PICK_V5_S6_ROLLOUTS  # 9,437,184
PICK_V5_S6_MAX_ADAM = PICK_V5_S6_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 4,608
PICK_V5_S6_LR_ACTOR_INIT = 1.8e-4
PICK_V5_S6_LR_ACTOR_MAX = 5.0e-4
PICK_V5_S6_DEADLINE = 6000
PICK_V5_S6_INIT_STD_CAP = np.array(
    [0.045] * 12 + [0.065] * 3 + [0.065] * 4 + [0.040] * 3 + [0.065] * 4 + [0.040] * 3,
    dtype=np.float32,
)
PICK_V5_S6_INIT_STD_FLOOR = np.array(
    [0.025] * 12 + [0.040] * 3 + [0.034] * 4 + [0.026] * 3 + [0.034] * 4 + [0.026] * 3,
    dtype=np.float32,
)
# CM5-PICKUP-V5-S7: anti-tremor & early-lift smoothness polish warm-started from pinned V5_S6_BEST (f8d95cda...).
# Cuts 15-25 Hz hand tremor via low-pass EMA (beta=0.35), strong arm ddq (8.0) & arm qvel damping (0.30/0.65),
# lifted-box stillness penalty (1.5/0.35), and early-lift urgency (k>=70) for calm dwell>=30 & hold_mean>=10 cm.
PICK_V5_S7_RES_EMA_BETA = 0.35
PICK_V5_S7_ROLLOUTS = 56
PICK_V5_S7_CRITIC_WARMUP_ROLLOUTS = 4
PICK_V5_S7_TRANSITIONS = N_ENVS * HORIZON * PICK_V5_S7_ROLLOUTS  # 7,340,032
PICK_V5_S7_MAX_ADAM = PICK_V5_S7_ROLLOUTS * PICK_EPOCHS * PICK_MINIBATCHES  # 3,584
PICK_V5_S7_LR_ACTOR_INIT = 1.6e-4
PICK_V5_S7_LR_ACTOR_MAX = 4.5e-4
PICK_V5_S7_DEADLINE = 5400
PICK_V5_S7_INIT_STD_CAP = np.array(
    [0.040] * 12 + [0.055] * 3 + [0.055] * 4 + [0.035] * 3 + [0.055] * 4 + [0.035] * 3,
    dtype=np.float32,
)
PICK_V5_S7_INIT_STD_FLOOR = np.array(
    [0.025] * 12 + [0.030] * 3 + [0.030] * 4 + [0.025] * 3 + [0.030] * 4 + [0.025] * 3,
    dtype=np.float32,
)
PICK_V5_S7_GUARD = dict(
    lift_dwell_min_controls=30,
    box_lift_hold_mean_min_m=0.10,
    arm_dq_rms_max_rad=0.045,
    arm_qvel_hold_rms_max_rads=1.25,
)
PICK_LR_CRITIC = 3.0e-3
PICK_SOFT_KL = 0.06
PICK_HARD_KL = 0.35
PICK_REWARD_SCALE = 0.02
PICK_TARGET_CLAMP_N = 9.5
PICK_DEADLINE = 4800
GPU_CAP = 11264
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = 2 * 1024**3

PICK_GUARD = dict(
    root_min=0.55,
    tilt_max=35.0,
    joint_excess=0.001,
    force_excess=0.05,
    unsupported_s=0.10,
    hand_force_cap_N=28.0,
    unwanted_force_cap_N=1.5,
    self_force_cap_N=1.5,
    lift_dwell_min_controls=20,
    box_lift_min_m=0.10,
    off_box_disp_max_m=0.005,
    off_hand_lift_min_m=0.10,
)

# 7 CPU MuJoCo iter=50/20 evaluation modes
# (name, obj_present, contact_intent, lift_active, box_dx_m)
PICK_CPU_EVAL_MODES = (
    ("PICK_STANCE", False, False, False, 0.000),
    ("PICK_NOM_ON", True, True, True, 0.000),
    ("PICK_NOM_OFF", True, False, True, 0.000),
    ("PICK_NEAR_ON", True, True, True, -0.015),
    ("PICK_NEAR_OFF", True, False, True, -0.015),
    ("PICK_FAR_ON", True, True, True, 0.015),
    ("PICK_FAR_OFF", True, False, True, 0.015),
)

ROBOT_OTHER_GEOMS = (
    "left_thigh", "right_thigh", "left_shin", "right_shin",
    "left_foot", "right_foot", "lm2_torso_guard",
    "lm2_left_forearm_guard", "lm2_right_forearm_guard",
    "lm2_left_upperarm_guard", "lm2_right_upperarm_guard",
)
ROBOT_ALL_TABLE_UNW_GEOMS = ("left_hand_collision", "right_hand_collision") + ROBOT_OTHER_GEOMS


def need(ok, label):
    if not ok:
        raise RuntimeError("CM5P_" + label)


def pickup_contract():
    return dict(
        schema="IARL_CM5_PICKUP_BOX_PPO_V1",
        execution_revision="cm5_pickup_6dof_box_bimanual_v5",
        parent_cm4_s3_sha256=cm4.s3_contract_sha(),
        cm4_s3_archive_sha256=CM4_S3_ARCHIVE_SHA,
        lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm5_pickup_cmd_skip",
        actor_obs_dim=PICK_ACTOR_OBS_DIM,
        critic_obs_dim=PICK_CRITIC_OBS_DIM,
        cmd_skip_dim=PICK_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(PICK_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 4) for x in PICK_RES_CAP_RAD],
        res_ema_beta=PICK_RES_EMA_BETA,
        table_nom_center_m=[round(float(x), 6) for x in TABLE_NOM_CENTER],
        table_half_size_m=[round(float(x), 6) for x in TABLE_HALF_SIZE],
        box_nom_pos_m=[round(float(x), 6) for x in BOX_NOM_POS],
        box_half_size_m=[round(float(x), 6) for x in BOX_HALF_SIZE],
        box_mass_kg=BOX_MASS_KG,
        box_hand_friction_mu=BOX_HAND_FRICTION_MU,
        box_hand_solref=BOX_HAND_SOLREF,
        lift_schedule=[PICK_APP_START, PICK_CLAMP_START, PICK_LIFT_START, PICK_HOLD_START, PICK_HOLD_END],
        lift_z_start_end_m=[PICK_Z_START, PICK_Z_LIFT],
        off_hover_gap_m=PICK_OFF_HOVER_GAP_M,
        modes=list(PICK_MODE_NAMES),
        mode_fractions=list(PICK_MODE_FRACTIONS),
        perturb_x_range_m=list(PICK_PERTURB_X_RANGE),
        mjx_solver_iterations=12,
        mjx_solver_ls_iterations=10,
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=PICK_ROLLOUTS,
        critic_warmup_rollouts=PICK_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_LR_ACTOR_INIT,
        hard_kl=PICK_HARD_KL,
        training_transitions_cap=PICK_TRANSITIONS,
        optimizer_updates_cap=PICK_MAX_ADAM,
        target_clamp_N=PICK_TARGET_CLAMP_N,
        substep_min_force_floor_reward=True,
        global_smooth_force_guard=True,
        cpu_eval_modes=[m[0] for m in PICK_CPU_EVAL_MODES],
        guard=dict(PICK_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_contract_sha():
    return h.sha(h.canonical(pickup_contract()))


def pickup_v2_contract():
    """CM5-PICKUP-V2: ContactMimic Table 6 contact-agnostic (sp,el) qref + wide r_xz + X-gated clamping (R5 untouched)."""
    return dict(
        pickup_contract(),
        execution_revision="cm5_pickup_v2_qref_wide_xz_xgated_v1",
        parent_pickup_r5_sha256=pickup_contract_sha(),
        pickup_r5_archive_sha256=CM5_PICK_R5_ARCHIVE_SHA,
        lr_actor_init=PICK_V2_LR_ACTOR_INIT,
        adaptive_kl_band=[0.015, 0.030],
        qref_sp_el_rest_low_high=[list(PICK_V2_Q_REST_SP_EL), list(PICK_V2_Q_LOW_SP_EL), list(PICK_V2_Q_HIGH_SP_EL)],
        hand_z_offset_m=PICK_V2_HAND_Z_OFFSET,
        x_gated_clamp_reward=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v2_contract_sha():
    return h.sha(h.canonical(pickup_v2_contract()))


def _pick_cfg(v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    if v5 or v5_s2 or v5_s3 or v5_s4 or v5_s5 or v5_s6 or v5_s7:
        return dict(
            app_start=PICK_APP_START, clamp_start=PICK_V3_CLAMP_START, lift_start=PICK_V3_LIFT_START,
            hold_start=PICK_V3_HOLD_START, hold_end=PICK_HOLD_END,
            q_low=PICK_V3_Q_LOW_SP_EL, q_high=PICK_V3_Q_HIGH_SP_EL,
            res_cap=PICK_V5_RES_CAP_RAD, init_log_std=PICK_V5_INIT_LOG_STD,
            ema_beta=(PICK_V5_S7_RES_EMA_BETA if v5_s7 else PICK_RES_EMA_BETA),
            table_center=TABLE_V4_NOM_CENTER, table_half=TABLE_V4_HALF_SIZE,
        )
    if v4_s2:
        return dict(
            app_start=PICK_APP_START, clamp_start=PICK_V3_CLAMP_START, lift_start=PICK_V3_LIFT_START,
            hold_start=PICK_V3_HOLD_START, hold_end=PICK_HOLD_END,
            q_low=PICK_V3_Q_LOW_SP_EL, q_high=PICK_V3_Q_HIGH_SP_EL,
            res_cap=PICK_V4_S2_RES_CAP_RAD, init_log_std=PICK_V4_INIT_LOG_STD,
            ema_beta=PICK_RES_EMA_BETA,
            table_center=TABLE_V4_NOM_CENTER, table_half=TABLE_V4_HALF_SIZE,
        )
    if v4:
        return dict(
            app_start=PICK_APP_START, clamp_start=PICK_V3_CLAMP_START, lift_start=PICK_V3_LIFT_START,
            hold_start=PICK_V3_HOLD_START, hold_end=PICK_HOLD_END,
            q_low=PICK_V3_Q_LOW_SP_EL, q_high=PICK_V3_Q_HIGH_SP_EL,
            res_cap=PICK_V4_RES_CAP_RAD, init_log_std=PICK_V4_INIT_LOG_STD,
            ema_beta=PICK_RES_EMA_BETA,
            table_center=TABLE_V4_NOM_CENTER, table_half=TABLE_V4_HALF_SIZE,
        )
    if v3:
        return dict(
            app_start=PICK_APP_START, clamp_start=PICK_V3_CLAMP_START, lift_start=PICK_V3_LIFT_START,
            hold_start=PICK_V3_HOLD_START, hold_end=PICK_HOLD_END,
            q_low=PICK_V3_Q_LOW_SP_EL, q_high=PICK_V3_Q_HIGH_SP_EL,
            res_cap=PICK_V3_RES_CAP_RAD, init_log_std=PICK_V3_INIT_LOG_STD,
            ema_beta=PICK_RES_EMA_BETA,
            table_center=TABLE_NOM_CENTER, table_half=TABLE_HALF_SIZE,
        )
    return dict(
        app_start=PICK_APP_START, clamp_start=PICK_CLAMP_START, lift_start=PICK_LIFT_START,
        hold_start=PICK_HOLD_START, hold_end=PICK_HOLD_END,
        q_low=PICK_V2_Q_LOW_SP_EL, q_high=PICK_V2_Q_HIGH_SP_EL,
        res_cap=PICK_RES_CAP_RAD, init_log_std=PICK_INIT_LOG_STD,
        ema_beta=PICK_RES_EMA_BETA,
        table_center=TABLE_NOM_CENTER, table_half=TABLE_HALF_SIZE,
    )


def pickup_v3_contract():
    """CM5-PICKUP-V3: exact XML IK qref + grasp-gated ON lift target + anti-retreat + tight wrists (R5 & V2 untouched)."""
    return dict(
        pickup_contract(),
        execution_revision="cm5_pickup_v3_exact_ik_grasp_gated_v1",
        parent_pickup_v2_sha256=pickup_v2_contract_sha(),
        pickup_v2_archive_sha256=CM5_PICK_V2_ARCHIVE_SHA,
        res_cap_rad=[round(float(x), 4) for x in PICK_V3_RES_CAP_RAD],
        lift_schedule=[PICK_APP_START, PICK_V3_CLAMP_START, PICK_V3_LIFT_START, PICK_V3_HOLD_START, PICK_HOLD_END],
        lr_actor_init=PICK_V2_LR_ACTOR_INIT,
        adaptive_kl_band=[0.015, 0.030],
        qref_sp_el_rest_low_high=[list(PICK_V2_Q_REST_SP_EL), list(PICK_V3_Q_LOW_SP_EL), list(PICK_V3_Q_HIGH_SP_EL)],
        hand_z_offset_m=PICK_V2_HAND_Z_OFFSET,
        x_gated_clamp_reward=True,
        grasp_gated_on_lift_target=True,
        anti_retreat_penalty=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v3_contract_sha():
    return h.sha(h.canonical(pickup_v3_contract()))


def pickup_v4_contract():
    """CM5-PICKUP-V4: cantilevered tabletop + contact-agnostic (sp,el) + symmetric (sr,sy=0) + linear gap_y (R5/V2/V3 untouched)."""
    return dict(
        pickup_contract(),
        execution_revision="cm5_pickup_v4_cantilever_sym_sr_linear_y_v1",
        parent_pickup_v3_sha256=pickup_v3_contract_sha(),
        pickup_v3_archive_sha256=CM5_PICK_V3_ARCHIVE_SHA,
        table_nom_center_m=[round(float(x), 6) for x in TABLE_V4_NOM_CENTER],
        table_half_size_m=[round(float(x), 6) for x in TABLE_V4_HALF_SIZE],
        cantilevered_tabletop=True,
        res_cap_rad=[round(float(x), 4) for x in PICK_V4_RES_CAP_RAD],
        lift_schedule=[PICK_APP_START, PICK_V3_CLAMP_START, PICK_V3_LIFT_START, PICK_V3_HOLD_START, PICK_HOLD_END],
        rollouts=PICK_V4_ROLLOUTS,
        critic_warmup_rollouts=PICK_V4_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V4_LR_ACTOR_INIT,
        lr_actor_max=PICK_V4_LR_ACTOR_MAX,
        adaptive_kl_band=[0.018, 0.034],
        training_transitions_cap=PICK_V4_TRANSITIONS,
        optimizer_updates_cap=PICK_V4_MAX_ADAM,
        qref_sp_el_rest_low_high=[list(PICK_V2_Q_REST_SP_EL), list(PICK_V3_Q_LOW_SP_EL), list(PICK_V3_Q_HIGH_SP_EL)],
        sr_ref_on_off=[PICK_V4_SR_REST, PICK_V4_SR_APP_ON, PICK_V4_SR_CLAMP_LO, PICK_V4_SR_CLAMP_HI, PICK_V4_SR_OFF_LO, PICK_V4_SR_OFF_HI],
        hand_z_offset_m=PICK_V2_HAND_Z_OFFSET,
        x_gated_clamp_reward=True,
        linear_gap_y_attraction=True,
        symmetric_sy_zero_reg=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v4_contract_sha():
    return h.sha(h.canonical(pickup_v4_contract()))


def pickup_v4_s2_contract():
    """CM5-PICKUP-V4-S2: warm-started bilateral lift, elbow headroom, planted stance & force cushion from V4 FINAL."""
    return dict(
        pickup_v4_contract(),
        execution_revision="cm5_pickup_v4_s2_warmstart_lift_planted_v1",
        parent_pickup_v4_sha256=pickup_v4_contract_sha(),
        pickup_v4_archive_sha256=CM5_PICK_V4_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V4_FINAL_PIN),
        res_cap_rad=[round(float(x), 4) for x in PICK_V4_S2_RES_CAP_RAD],
        init_std_cap=[round(float(x), 4) for x in PICK_V4_S2_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V4_S2_INIT_STD_FLOOR],
        rollouts=PICK_V4_S2_ROLLOUTS,
        critic_warmup_rollouts=PICK_V4_S2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V4_S2_LR_ACTOR_INIT,
        lr_actor_max=PICK_V4_S2_LR_ACTOR_MAX,
        adaptive_kl_band=[0.014, 0.028],
        training_transitions_cap=PICK_V4_S2_TRANSITIONS,
        optimizer_updates_cap=PICK_V4_S2_MAX_ADAM,
        direct_hand_lift_and_x_keep=True,
        planted_stance_slip_suppression=True,
        smooth_force_cushion_16_21N=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v4_s2_contract_sha():
    return h.sha(h.canonical(pickup_v4_s2_contract()))


def pickup_v5_contract():
    """CM5-PICKUP-V5: wrist kp=20/kd=0.8 + low-creep solimp + strict side-flank gate + squeeze (sr,sy) + bilateral symmetry."""
    return dict(
        pickup_v4_contract(),
        execution_revision="cm5_pickup_v5_stiff_wrist_condim4_flank_v3",
        parent_pickup_v4_s2_sha256=pickup_v4_s2_contract_sha(),
        pickup_v4_s2_archive_sha256=CM5_PICK_V4_S2_ARCHIVE_SHA,
        wrist_pd_kp_damping=[BOX_V5_WRIST_KP, BOX_V5_WRIST_DAMPING],
        box_hand_condim=BOX_V5_HAND_CONDIM,
        box_hand_friction_mu=BOX_V5_HAND_FRICTION_MU,
        box_hand_torsional_mu=BOX_V5_HAND_TORSIONAL_MU,
        box_hand_solref=BOX_V5_HAND_SOLREF,
        box_hand_solimp=BOX_V5_HAND_SOLIMP,
        res_cap_rad=[round(float(x), 4) for x in PICK_V5_RES_CAP_RAD],
        lr_actor_init=PICK_V5_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_LR_ACTOR_MAX,
        adaptive_kl_band=[0.016, 0.032],
        target_clamp_N=PICK_V5_TARGET_CLAMP_N,
        squeeze_y_mag_m=PICK_V5_SQUEEZE_Y_MAG,
        flank_box_bounds_m=[PICK_V5_FLANK_DX_MAX, PICK_V5_FLANK_DY_MIN, PICK_V5_FLANK_DZ_MAX],
        srsy_ref_on=[PICK_V5_SR_ON_APP, PICK_V5_SR_ON_LO, PICK_V5_SR_ON_HI, PICK_V5_SY_ON_LO, PICK_V5_SY_ON_HI],
        strict_side_flank_clamp_gate=True,
        anti_top_lid_slam_penalty=True,
        bilateral_arm_pose_mirror_reg=True,
        bimanual_lift_solver_parity_gate=True,
        planted_stance_slip_suppression=True,
        smooth_force_cushion_17_22N=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_contract_sha():
    return h.sha(h.canonical(pickup_v5_contract()))


def pickup_v5_s2_contract():
    """CM5-PICKUP-V5-S2: warm-started from V4 FINAL onto proven V5 XML with split mean/peak force guard & grasp-gated ON lift."""
    return dict(
        pickup_v5_contract(),
        execution_revision="cm5_pickup_v5_s2_warmstart_v4_bridge_graspgate_v1",
        parent_pickup_v5_sha256=pickup_v5_contract_sha(),
        pickup_v5_archive_sha256=CM5_PICK_V5_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V4_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in PICK_V5_S2_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V5_S2_INIT_STD_FLOOR],
        rollouts=PICK_V5_S2_ROLLOUTS,
        critic_warmup_rollouts=PICK_V5_S2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V5_S2_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_S2_LR_ACTOR_MAX,
        adaptive_kl_band=[0.018, 0.036],
        actor_coldstart_half_lr_rollout=True,
        training_transitions_cap=PICK_V5_S2_TRANSITIONS,
        optimizer_updates_cap=PICK_V5_S2_MAX_ADAM,
        target_clamp_N=PICK_V5_S2_TARGET_CLAMP_N,
        smooth_force_cushion_17_22N=False,
        split_mean18_peak24_28N_force_guard=True,
        single_hand_flank_bridge_v5s2=True,
        grasp_gated_on_lift_target_v5s2=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_s2_contract_sha():
    return h.sha(h.canonical(pickup_v5_s2_contract()))


def pickup_v5_s3_contract():
    """CM5-PICKUP-V5-S3: native zero-shift warm-start from V5_S2_FINAL (e2b219ae...) with 22.5/26.5 N cushion, boosted lift, & 2-step Adam ramp."""
    return dict(
        pickup_v5_s2_contract(),
        execution_revision="cm5_pickup_v5_s3_native_lift_cushion_ramp_v1",
        parent_pickup_v5_s2_sha256=pickup_v5_s2_contract_sha(),
        pickup_v5_s2_archive_sha256=CM5_PICK_V5_S2_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V5_S2_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in PICK_V5_S3_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V5_S3_INIT_STD_FLOOR],
        rollouts=PICK_V5_S3_ROLLOUTS,
        critic_warmup_rollouts=PICK_V5_S3_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V5_S3_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_S3_LR_ACTOR_MAX,
        adaptive_kl_band=[0.024, 0.040],
        actor_coldstart_half_lr_rollout=False,
        actor_coldstart_two_rollout_ramp=[0.30, 0.65],
        training_transitions_cap=PICK_V5_S3_TRANSITIONS,
        optimizer_updates_cap=PICK_V5_S3_MAX_ADAM,
        target_clamp_N=PICK_V5_S3_TARGET_CLAMP_N,
        split_mean18_peak24_28N_force_guard=False,
        split_mean17_5_peak22_5_26_5N_force_guard=True,
        boosted_box_lift_and_4cm_milestone=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_s3_contract_sha():
    return h.sha(h.canonical(pickup_v5_s3_contract()))


def pickup_v5_s4_contract():
    """CM5-PICKUP-V5-S4: surgical cue_hold shock zero-init + 8-step hold ramp + in_hold guard + 21.5/25.0 N peak brake from V5_S3_FINAL."""
    return dict(
        pickup_v5_s3_contract(),
        execution_revision="cm5_pickup_v5_s4_hold_shock_fix_guard_polish_v1",
        parent_pickup_v5_s3_sha256=pickup_v5_s3_contract_sha(),
        pickup_v5_s3_archive_sha256=CM5_PICK_V5_S3_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V5_S3_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in PICK_V5_S4_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V5_S4_INIT_STD_FLOOR],
        rollouts=PICK_V5_S4_ROLLOUTS,
        critic_warmup_rollouts=PICK_V5_S4_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V5_S4_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_S4_LR_ACTOR_MAX,
        adaptive_kl_band=[0.020, 0.036],
        training_transitions_cap=PICK_V5_S4_TRANSITIONS,
        optimizer_updates_cap=PICK_V5_S4_MAX_ADAM,
        cue_hold_zero_init_columns=True,
        cue_hold_smooth_ramp_steps=PICK_V5_S4_HOLD_RAMP_STEPS,
        in_hold_sustained_guard_v5s4=True,
        split_mean17_5_peak22_5_26_5N_force_guard=False,
        split_mean17_5_peak21_5_25_0N_force_guard=True,
        arm_mirror_reg_weight=2.5,
        hand_sym_3d_weight=2.5,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_s4_contract_sha():
    return h.sha(h.canonical(pickup_v5_s4_contract()))


def pickup_v5_s5_contract():
    """CM5-PICKUP-V5-S5: zero-shift V5_S4_BEST warm-start + early-clamp urgency + smooth 24.5/26.5 N super-cap brake + payload tilt fix + joint-pass BEST selector."""
    return dict(
        pickup_v5_s4_contract(),
        execution_revision="cm5_pickup_v5_s5_early_clamp_supercap_brake_payload_tilt_v1",
        parent_pickup_v5_s4_sha256=pickup_v5_s4_contract_sha(),
        pickup_v5_s4_archive_sha256=CM5_PICK_V5_S4_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V5_S4_BEST_PIN),
        init_std_cap=[round(float(x), 4) for x in PICK_V5_S5_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V5_S5_INIT_STD_FLOOR],
        rollouts=PICK_V5_S5_ROLLOUTS,
        critic_warmup_rollouts=PICK_V5_S5_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V5_S5_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_S5_LR_ACTOR_MAX,
        adaptive_kl_band=[0.022, 0.040],
        training_transitions_cap=PICK_V5_S5_TRANSITIONS,
        optimizer_updates_cap=PICK_V5_S5_MAX_ADAM,
        cue_hold_zero_init_columns=False,
        physical_ungrasped_box_dz_guard_v5s5=True,
        z_gated_squeeze_and_prelift_v5s5=True,
        early_clamp_urgency_k38_v5s5=True,
        payload_aware_on_tilt_tolerance_v5s5=True,
        split_mean17_5_peak21_5_25_0N_force_guard=False,
        continuous_supercap_peak21_5_24_5_26_5N_force_guard=True,
        joint_cpu_pass_best_selector_v5s5=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_s5_contract_sha():
    return h.sha(h.canonical(pickup_v5_s5_contract()))


def pickup_v5_s6_contract():
    """CM5-PICKUP-V5-S6: seamless zero-shift PPO continuation from V5_S5_FINAL (exact V5-S5 XML/obs/reward + preserved log_std + calibrated BEST selector)."""
    return dict(
        pickup_v5_s5_contract(),
        execution_revision="cm5_pickup_v5_s6_seamless_ppo_continuation_v1",
        parent_pickup_v5_s5_sha256=pickup_v5_s5_contract_sha(),
        pickup_v5_s5_archive_sha256=CM5_PICK_V5_S5_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V5_S5_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in PICK_V5_S6_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V5_S6_INIT_STD_FLOOR],
        preserve_natural_learned_std_v5s6=True,
        rollouts=PICK_V5_S6_ROLLOUTS,
        critic_warmup_rollouts=PICK_V5_S6_CRITIC_WARMUP_ROLLOUTS,
        actor_coldstart_two_rollout_ramp=[0.35, 0.70],
        lr_actor_init=PICK_V5_S6_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_S6_LR_ACTOR_MAX,
        adaptive_kl_band=[0.024, 0.040],
        training_transitions_cap=PICK_V5_S6_TRANSITIONS,
        optimizer_updates_cap=PICK_V5_S6_MAX_ADAM,
        calibrated_dwell_hold_best_selector_v5s6=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_s6_contract_sha():
    return h.sha(h.canonical(pickup_v5_s6_contract()))


def pickup_v5_s7_contract():
    """CM5-PICKUP-V5-S7: anti-tremor & early-lift smoothness polish warm-started from pinned V5_S6_BEST (f8d95cda...)."""
    return dict(
        pickup_v5_s6_contract(),
        execution_revision="cm5_pickup_v5_s7_anti_tremor_early_lift_polish_v1",
        parent_pickup_v5_s6_sha256=pickup_v5_s6_contract_sha(),
        pickup_v5_s6_archive_sha256=CM5_PICK_V5_S6_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_PICK_V5_S6_BEST_PIN),
        init_std_cap=[round(float(x), 4) for x in PICK_V5_S7_INIT_STD_CAP],
        init_std_floor=[round(float(x), 4) for x in PICK_V5_S7_INIT_STD_FLOOR],
        res_ema_beta=PICK_V5_S7_RES_EMA_BETA,
        rollouts=PICK_V5_S7_ROLLOUTS,
        critic_warmup_rollouts=PICK_V5_S7_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=PICK_V5_S7_LR_ACTOR_INIT,
        lr_actor_max=PICK_V5_S7_LR_ACTOR_MAX,
        adaptive_kl_band=[0.020, 0.036],
        training_transitions_cap=PICK_V5_S7_TRANSITIONS,
        optimizer_updates_cap=PICK_V5_S7_MAX_ADAM,
        anti_tremor_arm_ddq_weight=8.0,
        anti_tremor_arm_qvel_weights=[0.30, 0.65],
        box_hold_stillness_weights=[1.5, 0.35],
        early_lift_urgency_k70_v5s7=True,
        guard=dict(PICK_GUARD, **PICK_V5_S7_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=1)
def pickup_v5_s7_contract_sha():
    return h.sha(h.canonical(pickup_v5_s7_contract()))


def phase_sha(phase):
    if phase == CM5_PICK_PHASE:
        return pickup_contract_sha()
    if phase == CM5_PICK_V2_PHASE:
        return pickup_v2_contract_sha()
    if phase == CM5_PICK_V3_PHASE:
        return pickup_v3_contract_sha()
    if phase == CM5_PICK_V4_PHASE:
        return pickup_v4_contract_sha()
    if phase == CM5_PICK_V4_S2_PHASE:
        return pickup_v4_s2_contract_sha()
    if phase == CM5_PICK_V5_PHASE:
        return pickup_v5_contract_sha()
    if phase == CM5_PICK_V5_S2_PHASE:
        return pickup_v5_s2_contract_sha()
    if phase == CM5_PICK_V5_S3_PHASE:
        return pickup_v5_s3_contract_sha()
    if phase == CM5_PICK_V5_S4_PHASE:
        return pickup_v5_s4_contract_sha()
    if phase == CM5_PICK_V5_S5_PHASE:
        return pickup_v5_s5_contract_sha()
    if phase == CM5_PICK_V5_S6_PHASE:
        return pickup_v5_s6_contract_sha()
    if phase == CM5_PICK_V5_S7_PHASE:
        return pickup_v5_s7_contract_sha()
    need(False, "UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == CM5_PICK_PHASE:
        return CM5_PICK_PERMISSION
    if phase == CM5_PICK_V2_PHASE:
        return CM5_PICK_V2_PERMISSION
    if phase == CM5_PICK_V3_PHASE:
        return CM5_PICK_V3_PERMISSION
    if phase == CM5_PICK_V4_PHASE:
        return CM5_PICK_V4_PERMISSION
    if phase == CM5_PICK_V4_S2_PHASE:
        return CM5_PICK_V4_S2_PERMISSION
    if phase == CM5_PICK_V5_PHASE:
        return CM5_PICK_V5_PERMISSION
    if phase == CM5_PICK_V5_S2_PHASE:
        return CM5_PICK_V5_S2_PERMISSION
    if phase == CM5_PICK_V5_S3_PHASE:
        return CM5_PICK_V5_S3_PERMISSION
    if phase == CM5_PICK_V5_S4_PHASE:
        return CM5_PICK_V5_S4_PERMISSION
    if phase == CM5_PICK_V5_S5_PHASE:
        return CM5_PICK_V5_S5_PERMISSION
    if phase == CM5_PICK_V5_S6_PHASE:
        return CM5_PICK_V5_S6_PERMISSION
    if phase == CM5_PICK_V5_S7_PHASE:
        return CM5_PICK_V5_S7_PERMISSION
    need(False, "UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm4exp.source_admission(head)
    p = Path(__file__).resolve()
    need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", "HEAD:research/cmul/cm5_pickup.py"), "SOURCE_FILE_cm5_pickup.py")


# ---------------------------------------------------------------------------
# Pure-NumPy Bimanual Lift Schedule, Obs, Actor, Contact, & Reward Kernels
# ---------------------------------------------------------------------------

def pick_lift_alpha_np(step_t, lift_active, *, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    if not bool(lift_active):
        return 0.0
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, v5_s7)
    t = float(step_t)
    if t < float(cfg["lift_start"]):
        return 0.0
    if t < float(cfg["hold_start"]):
        u = max(0.0, min(1.0, (t - float(cfg["lift_start"])) / float(cfg["hold_start"] - cfg["lift_start"])))
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


def pick_z_ref_np(step_t, lift_active, *, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    a = pick_lift_alpha_np(step_t, lift_active, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
    return float(PICK_Z_START + a * (PICK_Z_LIFT - PICK_Z_START))


def pick_v2_arm_qref_np(step_t, lift_active, *, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    """Contact-agnostic Table 6 reference (q_sp_ref, q_el_ref) identical for ON, OFF, & NO_OBJECT_LIFT."""
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    if not bool(lift_active):
        return PICK_V2_Q_REST_SP_EL
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, v5_s7)
    q_lo, q_hi = cfg["q_low"], cfg["q_high"]
    t = float(step_t)
    if t < float(cfg["app_start"]):
        return PICK_V2_Q_REST_SP_EL
    if t < float(cfg["clamp_start"]):
        u = max(0.0, min(1.0, (t - float(cfg["app_start"])) / float(cfg["clamp_start"] - cfg["app_start"])))
        w = 0.5 * (1.0 - math.cos(math.pi * u))
        return (
            float(PICK_V2_Q_REST_SP_EL[0] + w * (q_lo[0] - PICK_V2_Q_REST_SP_EL[0])),
            float(PICK_V2_Q_REST_SP_EL[1] + w * (q_lo[1] - PICK_V2_Q_REST_SP_EL[1])),
        )
    a = pick_lift_alpha_np(step_t, True, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
    return (
        float(q_lo[0] + a * (q_hi[0] - q_lo[0])),
        float(q_lo[1] + a * (q_hi[1] - q_lo[1])),
    )


def pick_v4_sr_ref_np(step_t, contact_intent, lift_active):
    """V4 symmetric lateral shoulder_roll magnitude reference (reward-only; actor remains proprioception-only)."""
    if not bool(lift_active):
        return PICK_V4_SR_REST
    cfg = _pick_cfg(v4=True)
    t = float(step_t)
    if t < float(cfg["app_start"]):
        return PICK_V4_SR_REST
    if t < float(cfg["clamp_start"]):
        u = max(0.0, min(1.0, (t - float(cfg["app_start"])) / float(cfg["clamp_start"] - cfg["app_start"])))
        w = 0.5 * (1.0 - math.cos(math.pi * u))
        tgt = PICK_V4_SR_APP_ON if bool(contact_intent) else PICK_V4_SR_OFF_LO
        return float(PICK_V4_SR_REST + w * (tgt - PICK_V4_SR_REST))
    a = pick_lift_alpha_np(step_t, True, v4=True)
    if bool(contact_intent):
        u_c = max(0.0, min(1.0, (t - float(cfg["clamp_start"])) / 10.0))
        sr_lo = PICK_V4_SR_APP_ON + u_c * (PICK_V4_SR_CLAMP_LO - PICK_V4_SR_APP_ON)
        return float(sr_lo + a * (PICK_V4_SR_CLAMP_HI - PICK_V4_SR_CLAMP_LO))
    return float(PICK_V4_SR_OFF_LO + a * (PICK_V4_SR_OFF_HI - PICK_V4_SR_OFF_LO))


def pick_v5_srsy_ref_np(step_t, contact_intent, lift_active):
    """V5 6-DOF-lift-verified bilateral squeeze (sr_ref, sy_ref) for Left arm (mirrored -sr_ref, -sy_ref on Right)."""
    if not bool(lift_active):
        return (PICK_V4_SR_REST, 0.0)
    cfg = _pick_cfg(v5=True)
    t = float(step_t)
    if t < float(cfg["app_start"]):
        return (PICK_V4_SR_REST, 0.0)
    if t < float(cfg["clamp_start"]):
        u = max(0.0, min(1.0, (t - float(cfg["app_start"])) / float(cfg["clamp_start"] - cfg["app_start"])))
        w = 0.5 * (1.0 - math.cos(math.pi * u))
        tgt = PICK_V5_SR_ON_APP if bool(contact_intent) else PICK_V4_SR_OFF_LO
        return (float(PICK_V4_SR_REST + w * (tgt - PICK_V4_SR_REST)), 0.0)
    a = pick_lift_alpha_np(step_t, True, v5=True)
    if bool(contact_intent):
        u_c = max(0.0, min(1.0, (t - float(cfg["clamp_start"])) / 12.0))
        sr_lo = PICK_V5_SR_ON_APP + u_c * (PICK_V5_SR_ON_LO - PICK_V5_SR_ON_APP)
        sy_lo = u_c * PICK_V5_SY_ON_LO
        return (
            float(sr_lo + a * (PICK_V5_SR_ON_HI - PICK_V5_SR_ON_LO)),
            float(sy_lo + a * (PICK_V5_SY_ON_HI - PICK_V5_SY_ON_LO)),
        )
    return (float(PICK_V4_SR_OFF_LO + a * (PICK_V4_SR_OFF_HI - PICK_V4_SR_OFF_LO)), 0.0)


def pick_cue_np(step_t, lift_active, *, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    if not bool(lift_active):
        return np.zeros(3, dtype=np.float32)
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, v5_s7)
    a = pick_lift_alpha_np(step_t, True, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
    in_grasp = 1.0 if (cfg["clamp_start"] <= step_t < cfg["hold_end"]) else 0.0
    if v5_s4 or v5_s5:
        if cfg["hold_start"] <= step_t < cfg["hold_end"]:
            u_h = max(0.0, min(1.0, (float(step_t) - float(cfg["hold_start"])) / float(PICK_V5_S4_HOLD_RAMP_STEPS)))
            in_hold = 0.5 * (1.0 - math.cos(math.pi * u_h))
        else:
            in_hold = 0.0
    else:
        in_hold = 1.0 if (cfg["hold_start"] <= step_t < cfg["hold_end"]) else 0.0
    return np.array([a, in_grasp, in_hold], dtype=np.float32)


def build_pickup_actor_obs_np(
    obs_103, lp1_mean, lp1_std, contact_intent, lift_active, obj_present, step_t,
    pelvis_pos, imu_mat_9, hand_l_pos, hand_r_pos, box_x_init,
    qpos_root_xy, yaw, ref_xy, ref_yaw, *, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False,
):
    """Build 130D proprioception-only actor observation (103D LP1 + 27D pickup cmd_skip)."""
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, v5_s7)
    norm_103 = (np.asarray(obs_103, dtype=np.float32) - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    R = np.asarray(imu_mat_9, dtype=np.float64).reshape(3, 3)
    pel = np.asarray(pelvis_pos, dtype=np.float64)
    hl = np.asarray(hand_l_pos, dtype=np.float64); hr = np.asarray(hand_r_pos, dtype=np.float64)
    op = bool(obj_present); ci = bool(contact_intent) and op; la = bool(lift_active)
    in_grasp = cfg["clamp_start"] <= int(step_t) < cfg["hold_end"]

    c_bar = 1.0 if (ci and in_grasp) else 0.0
    intent_f = 1.0 if ci else 0.0
    act_f = 1.0 if la else 0.0
    alpha = pick_lift_alpha_np(step_t, la, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
    z_ref = pick_z_ref_np(step_t, la, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
    z_ref_n = float((z_ref - PICK_Z_START) / (PICK_Z_LIFT - PICK_Z_START))
    x_b0 = float(box_x_init) if op else float(BOX_NOM_POS[0])
    box0_w = np.array([x_b0, 0.0, PICK_Z_START], dtype=np.float64)
    tgt_l = np.array([x_b0, PICK_CLAMP_Y_MAG, z_ref], dtype=np.float64)
    tgt_r = np.array([x_b0, -PICK_CLAMP_Y_MAG, z_ref], dtype=np.float64)
    if la:
        p_b0 = ((R.T @ (box0_w - pel)) / 0.5).astype(np.float32)
        hl_t = ((R.T @ (tgt_l - hl)) / 0.3).astype(np.float32)
        hr_t = ((R.T @ (tgt_r - hr)) / 0.3).astype(np.float32)
        hz_err = np.array([(z_ref - hl[2]) / 0.15, (z_ref - hr[2]) / 0.15], dtype=np.float32)
        sym_z = float((hl[2] - hr[2]) / 0.10)
    else:
        p_b0 = np.zeros(3, dtype=np.float32); hl_t = np.zeros(3, dtype=np.float32)
        hr_t = np.zeros(3, dtype=np.float32); hz_err = np.zeros(2, dtype=np.float32); sym_z = 0.0
    bx_obs = float(np.clip((x_b0 - float(BOX_NOM_POS[0])) / 0.05, -2.0, 2.0)) if op else 0.0
    cue = pick_cue_np(step_t, la, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)

    dx_w = float(ref_xy[0] - qpos_root_xy[0]); dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w; dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(step_t / float(HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)

    cmd_27 = np.concatenate([
        np.array([c_bar, c_bar, intent_f, act_f, alpha, z_ref_n], dtype=np.float32),
        p_b0, hl_t, hr_t, np.array([bx_obs], dtype=np.float32), cue, drift, clock, hz_err,
        np.array([sym_z], dtype=np.float32),
    ])
    return np.concatenate([norm_103, cmd_27]).astype(np.float32)


def init_pickup_params_np(seed=26022301, *, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, v5_s7)
    rng = np.random.default_rng(seed)

    def _lin(din, dout, scale):
        w = rng.normal(0.0, scale / math.sqrt(din), size=(din, dout)).astype(np.float32)
        return dict(w=w, b=np.zeros(dout, dtype=np.float32))

    pol = dict(
        layers={
            "0": _lin(PICK_ACTOR_OBS_DIM, PICK_HIDDEN_DIMS[0], math.sqrt(2.0)),
            "1": _lin(PICK_HIDDEN_DIMS[0] + PICK_CMD_DIM, PICK_HIDDEN_DIMS[1], math.sqrt(2.0)),
            "2": dict(w=np.zeros((PICK_HIDDEN_DIMS[1] + PICK_CMD_DIM, ACTION_DIM), dtype=np.float32), b=np.zeros(ACTION_DIM, dtype=np.float32)),
        },
        log_std=cfg["init_log_std"].astype(np.float32).copy(),
    )
    val = {
        "0": _lin(PICK_CRITIC_OBS_DIM, PICK_HIDDEN_DIMS[0], math.sqrt(2.0)),
        "1": _lin(PICK_HIDDEN_DIMS[0], PICK_HIDDEN_DIMS[1], math.sqrt(2.0)),
        "2": _lin(PICK_HIDDEN_DIMS[1], 1, 1.0),
    }
    return dict(policy=pol, value=val)


def pickup_actor_with_hidden_np(policy_params, actor_obs_130):
    x = np.asarray(actor_obs_130, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), PICK_LOG_STD_MIN, PICK_LOG_STD_MAX)
    return mu, ls.astype(np.float32), h0, h1


def load_pickup_checkpoint_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == "cm5_pickup_cmd_skip", "CKPT_ARCH")
        shapes = (
            (PICK_ACTOR_OBS_DIM, PICK_HIDDEN_DIMS[0]),
            (PICK_HIDDEN_DIMS[0] + PICK_CMD_DIM, PICK_HIDDEN_DIMS[1]),
            (PICK_HIDDEN_DIMS[1] + PICK_CMD_DIM, ACTION_DIM),
        )
        layers = {}
        for i, (din, dout) in enumerate(shapes):
            w = np.asarray(z[f"w_{i}"], dtype=np.float32)
            b = np.asarray(z[f"b_{i}"], dtype=np.float32)
            need(w.shape == (din, dout) and b.shape == (dout,) and np.isfinite(w).all() and np.isfinite(b).all(), f"CKPT_L{i}")
            layers[str(i)] = dict(w=w, b=b)
        log_std = np.asarray(z["log_std"], dtype=np.float32)
        need(log_std.shape == (ACTION_DIM,) and np.isfinite(log_std).all(), "CKPT_LOG_STD")
    return dict(layers=layers, log_std=log_std), meta


def load_pickup_init_policy(args, pin=CM5_PICK_V4_FINAL_PIN):
    p = getattr(args, "pickup_init_policy", None)
    need(p is not None, "MISSING_PICKUP_INIT_POLICY")
    p = Path(p)
    need(p.is_file() and not p.is_symlink(), "PICKUP_INIT_POLICY_FILE")
    b_len = int(p.stat().st_size)
    sha_v = n.raw_sha(p)
    need(b_len == int(pin["bytes"]) and sha_v == pin["sha256"], "PICKUP_INIT_POLICY_PIN")
    pol, meta = load_pickup_checkpoint_npz(p)
    need(meta.get("arch") == pin["arch"], "PICKUP_INIT_POLICY_ARCH")
    return pol, meta, dict(file=p.name, bytes=b_len, sha256=sha_v, arch=meta.get("arch"))


def adapt_pickup_v4_s2_init_policy(pol_in):
    """Adapt pinned V4 FINAL policy to V4-S2 elbow cap (1.30 rad) preserving t=0 action output & bounding log_std."""
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    el_scale = np.float32(0.95 / PICK_V4_S2_ELBOW_CAP_RAD)
    for el_idx in (18, 25):
        ly["2"]["w"][:, el_idx] *= el_scale
        ly["2"]["b"][el_idx] *= el_scale
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V4_S2_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V4_S2_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def adapt_pickup_v5_s2_init_policy(pol_in):
    """Adapt pinned V4 FINAL policy to V5 res_cap (waist 0.22->0.20, elbow 0.95->1.30, wrist 0.20->0.35) & bound log_std."""
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    cap_ratio = (PICK_V4_RES_CAP_RAD / PICK_V5_RES_CAP_RAD).astype(np.float32)
    ly["2"]["w"] *= cap_ratio[None, :]
    ly["2"]["b"] *= cap_ratio
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V5_S2_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V5_S2_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def adapt_pickup_v5_s3_init_policy(pol_in):
    """Zero-shift native V5_S2_FINAL -> V5-S3 adapter (identical V5 res_cap; exact 0.0 rad t=0 continuity, bounded log_std)."""
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V5_S3_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V5_S3_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def adapt_pickup_v5_s4_init_policy(pol_in):
    """Surgical V5_S3_FINAL -> V5-S4 adapter: zero inherited cue_hold (obs[121] / cmd[18]) columns & bound log_std.

    Preserves k=0..85 approach + clamp + +16 cm lift with 0.000000 rad diff (since cue_hold==0 for k<86)
    while instantaneously removing the inherited 0.263 rad asymmetric k=85->86 release shock!
    """
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    ly["0"]["w"][103 + 18, :] = 0.0
    ly["1"]["w"][PICK_HIDDEN_DIMS[0] + 18, :] = 0.0
    ly["2"]["w"][PICK_HIDDEN_DIMS[1] + 18, :] = 0.0
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V5_S4_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V5_S4_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def adapt_pickup_v5_s5_init_policy(pol_in):
    """Zero-shift native V5_S4_BEST -> V5-S5 adapter (0.000000 rad action diff on ALL k=0..127; refreshed arm log_std)."""
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V5_S5_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V5_S5_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def adapt_pickup_v5_s6_init_policy(pol_in):
    """Seamless zero-shift V5_S5_FINAL -> V5-S6 adapter (0.000000 diff on BOTH mu AND natural learned log_std across k=0..127)."""
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V5_S6_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V5_S6_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def adapt_pickup_v5_s7_init_policy(pol_in):
    """Zero-shift V5_S6_BEST -> V5-S7 anti-tremor polish adapter (0.000000 diff on mu, calm bounded log_std)."""
    ly = {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_in["layers"].items()}
    ls = np.clip(
        np.asarray(pol_in["log_std"], dtype=np.float32),
        np.log(PICK_V5_S7_INIT_STD_FLOOR).astype(np.float32),
        np.log(PICK_V5_S7_INIT_STD_CAP).astype(np.float32),
    )
    return dict(layers=ly, log_std=ls)


def mjx_box_contacts(
    xp, geom, address, dim, dist, margin, efc_force,
    box_gid, table_gid, hand_l_gid, hand_r_gid, floor_gid, lf_gid, rf_gid,
):
    """Exact pyramidal condim=1/3/4 contact decoder for 6-DOF box <-> left/right hands vs table/unwanted/self/feet."""
    g0 = geom[:, 0]; g1 = geom[:, 1]
    active = (address >= 0) & (dist < margin) & (g0 >= 0) & (g1 >= 0)
    efc_len = efc_force.shape[0]
    idx = xp.maximum(address, 0)
    a0 = xp.minimum(idx, efc_len - 1); a1 = xp.minimum(idx + 1, efc_len - 1)
    a2 = xp.minimum(idx + 2, efc_len - 1); a3 = xp.minimum(idx + 3, efc_len - 1)
    a4 = xp.minimum(idx + 4, efc_len - 1); a5 = xp.minimum(idx + 5, efc_len - 1)
    f1 = xp.maximum(efc_force[a0], 0.0)
    f3 = xp.maximum(efc_force[a0], 0.0) + xp.maximum(efc_force[a1], 0.0) + xp.maximum(efc_force[a2], 0.0) + xp.maximum(efc_force[a3], 0.0)
    f4 = f3 + xp.maximum(efc_force[a4], 0.0) + xp.maximum(efc_force[a5], 0.0)
    valid_dim = (dim == 1) | (dim == 3) | (dim == 4)
    normal_f = xp.where(active & (dim == 4), f4, xp.where(active & (dim == 3), f3, xp.where(active & (dim == 1), f1, 0.0)))
    ok = xp.all(xp.isfinite(efc_force)) & xp.all((~active) | valid_dim)

    is_box = (g0 == box_gid) | (g1 == box_gid)
    is_table = (g0 == table_gid) | (g1 == table_gid)
    is_hl = (g0 == hand_l_gid) | (g1 == hand_l_gid)
    is_hr = (g0 == hand_r_gid) | (g1 == hand_r_gid)
    is_floor = (g0 == floor_gid) | (g1 == floor_gid)
    is_lf = (g0 == lf_gid) | (g1 == lf_gid)
    is_rf = (g0 == rf_gid) | (g1 == rf_gid)

    m_hl = active & is_box & is_hl
    m_hr = active & is_box & is_hr
    m_box_env = active & is_box & (is_table | is_floor)
    m_unw = active & ((is_box & (~is_hl) & (~is_hr) & (~is_table) & (~is_floor)) | (is_table & (~is_box) & (~is_floor)))
    m_self = active & (~is_box) & (~is_table) & (~is_floor)
    m_fl = active & is_floor & is_lf
    m_fr = active & is_floor & is_rf

    f_l = xp.sum(xp.where(m_hl, normal_f, 0.0))
    f_r = xp.sum(xp.where(m_hr, normal_f, 0.0))
    f_benv = xp.sum(xp.where(m_box_env, normal_f, 0.0))
    f_unw = xp.sum(xp.where(m_unw, normal_f, 0.0))
    f_self = xp.sum(xp.where(m_self, normal_f, 0.0))
    f_fl = xp.sum(xp.where(m_fl, normal_f, 0.0))
    f_fr = xp.sum(xp.where(m_fr, normal_f, 0.0))
    sup = (f_fl > 1.0).astype(xp.int32) + (f_fr > 1.0).astype(xp.int32)
    return f_l, f_r, f_benv, f_unw, f_self, f_fl, f_fr, sup, ok


def make_pickup_env_specs(n_envs=N_ENVS):
    """Balanced 6-mode §3.2 assignment returning (modes, contact_intent, lift_active, obj_present)."""
    counts = [int(round(f * n_envs)) for f in PICK_MODE_FRACTIONS]
    counts[-1] = n_envs - sum(counts[:-1])
    modes = np.empty(n_envs, dtype=np.int32)
    ci = np.zeros(n_envs, dtype=np.int32)
    la = np.ones(n_envs, dtype=np.int32)
    op = np.ones(n_envs, dtype=np.int32)
    pos = 0
    for m_id, cnt in enumerate(counts):
        sl = slice(pos, pos + cnt)
        modes[sl] = m_id
        if m_id in (PMODE_ON, PMODE_PERT_ON):
            ci[sl] = 1
        elif m_id == PMODE_NO_OBJECT:
            op[sl] = 0
        elif m_id == PMODE_STANCE:
            la[sl] = 0
            op[sl] = 0
        pos += cnt
    return modes, ci, la, op


def pickup_step_reward_np(
    contact_intent, lift_active, obj_present, step_t,
    hl_pos, hr_pos, box_pos, box_x_init,
    fl_mean, fr_mean, fl_max, fr_max, n_both_ge2, dwell_cur,
    unwanted_max, self_max, foot_sup_min, foot_slip_rmse,
    root_z_min, tilt_max_deg, jnt_ex_max, fex_max, dx_l, dy_l, dyaw, delta_q, prev_delta_q,
    *, fl_min=0.0, fr_min=0.0, v2=False, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False,
    arm_spel_q=None, arm_srsy_q=None, arm_wrist_q=None,
    arm_qvel_msq=0.0, box_linvel_sq=0.0, box_angvel_sq=0.0,
):
    """Pure-NumPy CM5-C Pick Up 6-DOF Box reward (matching JAX step_single bit-for-bit)."""
    is_s7 = bool(v5_s7)
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, is_s7)
    v5_s2_or_s3 = bool(v5_s2 or v5_s3 or v5_s4 or v5_s5)
    v5_s3_or_s4 = bool(v5_s3 or v5_s4 or v5_s5)
    v5_s4_or_s5 = bool(v5_s4 or v5_s5)
    v5_any = bool(v5 or v5_s2_or_s3)
    v4_any = bool(v4 or v4_s2 or v5_any)
    v4_s2_or_v5 = bool(v4_s2 or v5_any)
    use_qref = bool(v2 or v3 or v4_any)
    ci = bool(contact_intent) and bool(obj_present)
    la = bool(lift_active); op = bool(obj_present)
    hl = np.asarray(hl_pos, dtype=np.float64); hr = np.asarray(hr_pos, dtype=np.float64)
    bp = np.asarray(box_pos, dtype=np.float64)
    dq_arr = np.asarray(delta_q, dtype=np.float64)
    prev_dq_arr = np.asarray(prev_delta_q, dtype=np.float64)
    alpha = pick_lift_alpha_np(step_t, la, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5)
    z_ref = pick_z_ref_np(step_t, la, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5)
    x_tgt = float(box_x_init) if op else float(BOX_NOM_POS[0])
    in_app = cfg["app_start"] <= step_t < cfg["clamp_start"]
    in_clamp = cfg["clamp_start"] <= step_t < cfg["lift_start"]
    in_lift = cfg["lift_start"] <= step_t < cfg["hold_end"]
    in_hold = cfg["hold_start"] <= step_t < cfg["hold_end"]
    flank_l = (abs(float(hl[2] - bp[2])) <= PICK_V5_FLANK_DZ_MAX) and (float(hl[1] - bp[1]) >= PICK_V5_FLANK_DY_MIN) and (abs(float(hl[0] - bp[0])) <= PICK_V5_FLANK_DX_MAX)
    flank_r = (abs(float(hr[2] - bp[2])) <= PICK_V5_FLANK_DZ_MAX) and (float(bp[1] - hr[1]) >= PICK_V5_FLANK_DY_MIN) and (abs(float(hr[0] - bp[0])) <= PICK_V5_FLANK_DX_MAX)
    flank_both = flank_l and flank_r
    nb_eff_v5 = int(n_both_ge2) if flank_both else 0
    box_dz = float(bp[2] - PICK_Z_START)
    if v5_s5:
        on_ungrasped_lift = bool(ci and in_lift and (nb_eff_v5 == 0) and (box_dz < 0.04))
    else:
        on_ungrasped_lift = bool(
            (v3 and (not v4_any) and ci and in_lift and (int(n_both_ge2) == 0))
            or (v5_s2_or_s3 and ci and in_lift and (not (v5_s4 and in_hold)) and (nb_eff_v5 == 0))
        )
    z_hand_ref = (float(bp[2]) + PICK_V2_HAND_Z_OFFSET) if on_ungrasped_lift else (z_ref + (PICK_V2_HAND_Z_OFFSET if use_qref else 0.0))
    box_disp = float(math.sqrt((bp[0] - x_tgt) ** 2 + bp[1] ** 2 + box_dz ** 2))
    # Distance of each hand in XZ to target lift path
    xz_err = 0.5 * (math.hypot(hl[0] - x_tgt, hl[2] - z_hand_ref) + math.hypot(hr[0] - x_tgt, hr[2] - z_hand_ref))
    x_mean_h = 0.5 * float(hl[0] + hr[0])
    l_sp_q = l_el_q = r_sp_q = r_el_q = 0.0
    if use_qref:
        r_xz = 3.5 * math.exp(-xz_err / 0.085) + 2.5 * (1.0 - float(np.clip(xz_err / 0.35, 0.0, 1.0)))
        q_sp_r, q_el_r = cfg["q_low"] if on_ungrasped_lift else pick_v2_arm_qref_np(step_t, la, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5)
        if arm_spel_q is None:
            arm_spel_q = (q_sp_r, q_el_r, q_sp_r, q_el_r)
        l_sp_q, l_el_q, r_sp_q, r_el_q = [float(v) for v in arm_spel_q]
        spel_rms = math.sqrt(0.25 * ((l_sp_q - q_sp_r) ** 2 + (l_el_q - q_el_r) ** 2 + (r_sp_q - q_sp_r) ** 2 + (r_el_q - q_el_r) ** 2))
        qref_scale = 6.0 if v4_any else (7.5 if v3 else 5.0)
        r_qref = qref_scale * math.exp(-spel_rms / 0.35) if (la and step_t >= cfg["app_start"]) else 0.0
        x_align = math.exp(-max(0.0, (x_tgt - (0.035 if v4_any else 0.030)) - x_mean_h) / 0.045)
        p_back = (-4.5 * float(np.clip(((x_tgt - 0.040) - x_mean_h) / 0.12, 0.0, 1.0))) if (v3 and (not v4_any) and la and (in_clamp or in_lift)) else 0.0
    else:
        r_xz = 3.0 * math.exp(-xz_err / 0.040) + 1.2 * (1.0 - float(np.clip(xz_err / 0.18, 0.0, 1.0)))
        r_qref = 0.0
        x_align = 1.0
        p_back = 0.0
    l_sr_q = l_sy_q = r_sr_q = r_sy_q = 0.0
    l_wr_q = l_wp_q = l_wy_q = r_wr_q = r_wp_q = r_wy_q = 0.0
    r_w0 = 0.0
    if v5_any:
        sr_r, sy_r = (PICK_V5_SR_ON_LO, PICK_V5_SY_ON_LO) if (v5_s2_or_s3 and on_ungrasped_lift) else pick_v5_srsy_ref_np(step_t, ci, la)
        if arm_srsy_q is None:
            arm_srsy_q = (sr_r, sy_r, -sr_r, -sy_r)
        l_sr_q, l_sy_q, r_sr_q, r_sy_q = [float(v) for v in arm_srsy_q]
        if arm_wrist_q is None:
            arm_wrist_q = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        l_wr_q, l_wp_q, l_wy_q, r_wr_q, r_wp_q, r_wy_q = [float(v) for v in arm_wrist_q]
        sr_rms = math.sqrt(0.5 * ((l_sr_q - sr_r) ** 2 + (r_sr_q + sr_r) ** 2))
        sy_rms = math.sqrt(0.5 * ((l_sy_q - sy_r) ** 2 + (r_sy_q + sy_r) ** 2))
        wrist_rms = math.sqrt((l_wr_q ** 2 + l_wp_q ** 2 + l_wy_q ** 2 + r_wr_q ** 2 + r_wp_q ** 2 + r_wy_q ** 2) / 6.0)
        r_sy0 = (2.0 * math.exp(-sy_rms / 0.18)) if (la and step_t >= cfg["app_start"]) else 0.0
        r_w0 = (1.2 * math.exp(-wrist_rms / 0.20)) if (la and step_t >= cfg["app_start"]) else 0.0
    elif v4_any:
        sr_r = pick_v4_sr_ref_np(step_t, ci, la)
        if arm_srsy_q is None:
            arm_srsy_q = (sr_r, 0.0, -sr_r, 0.0)
        l_sr_q, l_sy_q, r_sr_q, r_sy_q = [float(v) for v in arm_srsy_q]
        sy_rms = math.sqrt(0.5 * (l_sy_q * l_sy_q + r_sy_q * r_sy_q))
        sr_rms = math.sqrt(0.5 * ((l_sr_q - sr_r) ** 2 + (r_sr_q + sr_r) ** 2))
        r_sy0 = (1.5 * math.exp(-sy_rms / 0.22)) if (la and step_t >= cfg["app_start"]) else 0.0
    else:
        sr_rms = 0.0; r_sy0 = 0.0
    if v5_any:
        z_h_err = 0.5 * (abs(float(hl[2]) - z_hand_ref) + abs(float(hr[2]) - z_hand_ref))
        h_dz_m = 0.5 * float(hl[2] + hr[2]) - PICK_Z_START
        # Disable unconditional hand-z lift on PICK_ON (blocks top-lid slam exploit), keep active on OFF & NO_OBJECT_LIFT
        r_z_hand = (4.5 * math.exp(-z_h_err / 0.055) + 3.5 * float(np.clip(h_dz_m / 0.14, 0.0, 1.15)) * alpha) if ((not ci) and la and in_lift) else 0.0
        r_x_keep = (2.5 * math.exp(-max(0.0, (x_tgt - 0.015) - x_mean_h) / 0.035)) if (la and (in_clamp or in_lift)) else 0.0
    elif v4_s2:
        z_h_err = 0.5 * (abs(float(hl[2]) - z_hand_ref) + abs(float(hr[2]) - z_hand_ref))
        h_dz_m = 0.5 * float(hl[2] + hr[2]) - PICK_Z_START
        r_z_hand = (4.5 * math.exp(-z_h_err / 0.055) + 3.5 * float(np.clip(h_dz_m / 0.14, 0.0, 1.15)) * alpha) if (la and in_lift) else 0.0
        r_x_keep = (2.5 * math.exp(-max(0.0, (x_tgt - 0.015) - x_mean_h) / 0.035)) if (la and (in_clamp or in_lift)) else 0.0
    else:
        r_z_hand = 0.0; r_x_keep = 0.0
    r_sym_z = 1.5 * math.exp(-abs(float(hl[2] - hr[2])) / 0.025)
    f_max_both = max(float(fl_max), float(fr_max))
    f_min_both = min(float(fl_min), float(fr_min))

    r_task = 0.0
    if not la:
        r_task = 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - (2.0 if v4_s2_or_v5 else 0.2) * float(np.mean(np.square(dq_arr)))
    elif not op:
        # NO_OBJECT_LIFT: same bimanual vertical lift at hover width |y|=0.215 m
        y_err = 0.5 * (abs(hl[1] - (PICK_CLAMP_Y_MAG + PICK_OFF_HOVER_GAP_M)) + abs(hr[1] + (PICK_CLAMP_Y_MAG + PICK_OFF_HOVER_GAP_M)))
        r_sr_no = (2.0 * math.exp(-sr_rms / 0.14)) if v4_any else 0.0
        r_task = (r_xz + r_qref + r_sy0 + r_w0 + r_sr_no + r_z_hand + r_x_keep + p_back + 1.5 * math.exp(-y_err / 0.035)) if step_t >= cfg["app_start"] else 0.8 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03))
    elif ci:
        # Live box-flank alignment in XZ + lateral gap to ±Y box faces
        gap_yL = float(hl[1] - (bp[1] + PICK_CLAMP_Y_MAG))
        gap_yR = float((-hr[1]) - ((-bp[1]) + PICK_CLAMP_Y_MAG))
        all_b = 1.0 if n_both_ge2 >= 10 else 0.0
        any_b = 1.0 if n_both_ge2 > 0 else 0.0
        max_hz = max(float(hl[2]), float(hr[2]))
        p_toplid = (-8.0 * float(np.clip((max_hz - (float(bp[2]) + PICK_V5_FLANK_DZ_MAX)) / 0.040, 0.0, 1.5)) * (1.0 if f_max_both >= 0.5 else 0.0)) if v5_any else 0.0
        if in_app:
            a_app = float(np.clip((step_t - cfg["app_start"]) / float(cfg["clamp_start"] - cfg["app_start"]), 0.0, 1.0))
            g_ref = (0.055 if (v3 or v4_any) else (0.060 if v2 else 0.055)) * (1.0 - a_app) + (0.025 if v4_any else (0.010 if v3 else (0.012 if v2 else 0.008))) * a_app
            r_sr_app = (2.0 * math.exp(-sr_rms / 0.16)) if v4_any else 0.0
            r_task = (
                r_xz + r_qref + r_sy0 + r_w0 + r_sr_app + p_toplid + 1.5 * math.exp(-abs(gap_yL - g_ref) / 0.030) + 1.5 * math.exp(-abs(gap_yR - g_ref) / 0.030)
                - 2.0 * max(0.0, f_max_both - 14.0) / 10.0
                - (2.5 * float(np.clip(box_disp / 0.05, 0.0, 1.0)) if (v3 or v4_any) else 4.0 * float(np.clip(box_disp / 0.04, 0.0, 1.0)))
            )
        elif in_clamp:
            if v5_any:
                sq_yL = max(0.0, float(hl[1] - (bp[1] + PICK_V5_SQUEEZE_Y_MAG)))
                sq_yR = max(0.0, float((-hr[1]) - ((-bp[1]) + PICK_V5_SQUEEZE_Y_MAG)))
                lin_y = (1.0 - float(np.clip(sq_yL / 0.15, 0.0, 1.0))) + (1.0 - float(np.clip(sq_yR / 0.15, 0.0, 1.0)))
                exp_y = math.exp(-sq_yL / 0.025) + math.exp(-sq_yR / 0.025)
                fl_eff = float(fl_mean) if flank_l else 0.0
                fr_eff = float(fr_mean) if flank_r else 0.0
                f_min_eff = float(f_min_both) if flank_both else 0.0
                nb_eff = nb_eff_v5
                all_bv5 = 1.0 if nb_eff >= 10 else 0.0
                any_bv5 = 1.0 if nb_eff > 0 else 0.0
                box_ok = 1.0 if abs(float(bp[1])) < (0.045 if v5_s2_or_s3 else 0.025) else 0.0
                w_1h_cl = 1.5 if v5_s2_or_s3 else 0.7
                w_bxy_v5 = 4.5 if v5_s2_or_s3 else 12.0
                tgt_f_v5 = PICK_V5_S3_TARGET_CLAMP_N if v5_s3_or_s4 else (PICK_V5_S2_TARGET_CLAMP_N if v5_s2 else PICK_V5_TARGET_CLAMP_N)
                box_xy_err = float(math.hypot(bp[0] - x_tgt, bp[1]))
                h_sym = abs(float(hl[0] - hr[0])) + abs(float((hl[1] - bp[1]) + (hr[1] - bp[1]))) + abs(float(hl[2] - hr[2]))
                r_sym_3d = (2.5 if v5_s4_or_s5 else 2.0) * math.exp(-h_sym / 0.045)
                z_flank_prox = math.exp(-max(0.0, max_hz - (float(bp[2]) + 0.050)) / 0.035) if v5_s5 else 1.0
                late_u1 = float(np.clip((float(step_t) - 38.0) / 20.0, 0.0, 1.0))
                late_u2 = float(np.clip((float(step_t) - 58.0) / 28.0, 0.0, 1.0))
                p_late_clamp = (-(6.0 * late_u1 + 4.0 * late_u2) * (1.0 - any_bv5)) if v5_s5 else 0.0
                p_prelift = (
                    -8.0 * float(np.clip((max_hz - (float(bp[2]) + 0.040)) / 0.050, 0.0, 1.0)) * (1.0 - any_bv5)
                    if v5_s5 else -4.0 * float(np.clip((max_hz - (float(bp[2]) + 0.040)) / 0.050, 0.0, 1.0))
                )
                r_task = (
                    r_xz + r_qref + r_sy0 + r_w0 + r_sym_z + r_sym_3d + r_x_keep + p_toplid + p_prelift + p_late_clamp
                    + x_align * (2.5 * math.exp(-sr_rms / 0.14) + z_flank_prox * (2.2 * lin_y + 2.0 * exp_y))
                    + (w_1h_cl * float(np.clip(fl_eff / 4.0, 0.0, 1.0)) + w_1h_cl * float(np.clip(fr_eff / 4.0, 0.0, 1.0))) * box_ok
                    + 5.0 * float(np.clip(f_min_eff / 4.0, 0.0, 1.0))
                    + 2.0 * math.exp(-abs(fl_eff - fr_eff) / 3.5) * all_bv5
                    + 3.8 * (float(nb_eff) / 10.0) + 4.0 * all_bv5
                    + 2.2 * math.exp(-((0.5 * (fl_eff + fr_eff) - tgt_f_v5) / 4.5) ** 2) * any_bv5
                    - w_bxy_v5 * box_xy_err
                )
            elif v4_s2:
                lin_y = (1.0 - float(np.clip(max(0.0, gap_yL) / 0.14, 0.0, 1.0))) + (1.0 - float(np.clip(max(0.0, gap_yR) / 0.14, 0.0, 1.0)))
                exp_y = math.exp(-max(0.0, gap_yL) / 0.025) + math.exp(-max(0.0, gap_yR) / 0.025)
                box_ok = 1.0 if abs(float(bp[1])) < 0.025 else 0.0
                box_xy_err = float(math.hypot(bp[0] - x_tgt, bp[1]))
                r_task = (
                    r_xz + r_qref + r_sy0 + r_sym_z + r_x_keep
                    + x_align * (2.5 * math.exp(-sr_rms / 0.14) + 2.0 * lin_y + 1.8 * exp_y)
                    + (0.6 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 0.6 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))) * box_ok
                    + 4.5 * float(np.clip(f_min_both / 4.0, 0.0, 1.0))
                    + 1.5 * math.exp(-abs(float(fl_mean - fr_mean)) / 3.5) * all_b
                    + 3.5 * (float(n_both_ge2) / 10.0) + 3.5 * all_b
                    + 2.0 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
                    - 12.0 * box_xy_err
                )
            elif v4:
                lin_y = (1.0 - float(np.clip(max(0.0, gap_yL) / 0.14, 0.0, 1.0))) + (1.0 - float(np.clip(max(0.0, gap_yR) / 0.14, 0.0, 1.0)))
                exp_y = math.exp(-max(0.0, gap_yL) / 0.025) + math.exp(-max(0.0, gap_yR) / 0.025)
                box_ok = 1.0 if abs(float(bp[1])) < 0.045 else 0.0
                r_task = (
                    r_xz + r_qref + r_sy0 + r_sym_z
                    + x_align * (2.5 * math.exp(-sr_rms / 0.14) + 2.0 * lin_y + 1.8 * exp_y)
                    + (1.8 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 1.8 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))) * box_ok
                    + 4.0 * float(np.clip(f_min_both / 3.5, 0.0, 1.0))
                    + 3.5 * (float(n_both_ge2) / 10.0) + 3.5 * all_b
                    + 2.0 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
                    - 2.5 * float(math.hypot(bp[0] - x_tgt, bp[1]))
                )
            elif v3:
                r_task = (
                    r_xz + r_qref + r_sym_z + p_back
                    + x_align * (1.8 * math.exp(-max(0.0, gap_yL) / 0.025) + 1.8 * math.exp(-max(0.0, gap_yR) / 0.025))
                    + 1.8 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 1.8 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))
                    + 3.5 * float(np.clip(f_min_both / 3.5, 0.0, 1.0))
                    + 3.0 * (float(n_both_ge2) / 10.0) + 3.0 * all_b
                    + 1.8 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
                )
            else:
                r_task = (
                    r_xz + r_qref + r_sym_z
                    + x_align * ((1.5 if v2 else 1.2) * math.exp(-max(0.0, gap_yL) / (0.025 if v2 else 0.020)) + (1.5 if v2 else 1.2) * math.exp(-max(0.0, gap_yR) / (0.025 if v2 else 0.020)))
                    + 1.5 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 1.5 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))
                    + 3.0 * float(np.clip(f_min_both / 3.5, 0.0, 1.0))
                    + 3.0 * (float(n_both_ge2) / 10.0) + 2.5 * all_b
                    + 1.5 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
                )
        elif in_lift:
            z_box_err = abs(float(bp[2]) - z_ref)
            lifted = 1.0 if box_dz >= 0.08 else 0.0
            if v5_any:
                sq_yL = max(0.0, float(hl[1] - (bp[1] + PICK_V5_SQUEEZE_Y_MAG)))
                sq_yR = max(0.0, float((-hr[1]) - ((-bp[1]) + PICK_V5_SQUEEZE_Y_MAG)))
                lin_y = (1.0 - float(np.clip(sq_yL / 0.15, 0.0, 1.0))) + (1.0 - float(np.clip(sq_yR / 0.15, 0.0, 1.0)))
                exp_y = math.exp(-sq_yL / 0.025) + math.exp(-sq_yR / 0.025)
                fl_eff = float(fl_mean) if flank_l else 0.0
                fr_eff = float(fr_mean) if flank_r else 0.0
                f_min_eff = float(f_min_both) if flank_both else 0.0
                nb_eff = nb_eff_v5
                all_bv5 = 1.0 if nb_eff >= 10 else 0.0
                any_bv5 = 1.0 if nb_eff > 0 else 0.0
                box_ok = 1.0 if abs(float(bp[1])) < (0.045 if v5_s2_or_s3 else 0.025) else 0.0
                w_1h_li = 1.3 if v5_s2_or_s3 else 0.6
                w_bxy_v5 = 4.5 if v5_s2_or_s3 else 12.0
                tgt_f_v5 = PICK_V5_S3_TARGET_CLAMP_N if v5_s3_or_s4 else (PICK_V5_S2_TARGET_CLAMP_N if v5_s2 else PICK_V5_TARGET_CLAMP_N)
                w_zbox_v5 = 9.0 if v5_s3_or_s4 else 8.5
                tau_zbox_v5 = 0.075 if v5_s3_or_s4 else 0.055
                w_bdz_v5 = 24.0 if v5_s3_or_s4 else 18.0
                mid_lifted = (1.0 if box_dz >= 0.04 else 0.0) if v5_s3_or_s4 else 0.0
                box_xy_err = float(math.hypot(bp[0] - x_tgt, bp[1]))
                h_sym = abs(float(hl[0] - hr[0])) + abs(float((hl[1] - bp[1]) + (hr[1] - bp[1]))) + abs(float(hl[2] - hr[2]))
                r_sym_3d = (2.5 if v5_s4_or_s5 else 2.0) * math.exp(-h_sym / 0.045)
                z_flank_prox = math.exp(-max(0.0, max_hz - (float(bp[2]) + 0.050)) / 0.035) if v5_s5 else 1.0
                late_u1 = float(np.clip((float(step_t) - 38.0) / 20.0, 0.0, 1.0))
                late_u2 = float(np.clip((float(step_t) - 58.0) / 28.0, 0.0, 1.0))
                p_late_clamp = (-(6.0 * late_u1 + 4.0 * late_u2) * (1.0 - any_bv5)) if v5_s5 else 0.0
                p_prelift_li = (-8.0 * float(np.clip((max_hz - (float(bp[2]) + 0.040)) / 0.050, 0.0, 1.0)) * (1.0 - any_bv5)) if v5_s5 else 0.0
                dw_eff = int(dwell_cur) if flank_both else 0
                r_hold_v5s4 = (6.0 * lifted * all_bv5 - 6.0 * (1.0 - lifted)) if (v5_s4_or_s5 and in_hold) else 0.0
                p_late_lift_s7 = (-6.0 * float(np.clip((float(step_t) - 70.0) / 16.0, 0.0, 1.0)) * (1.0 - lifted)) if is_s7 else 0.0
                p_still_s7 = (
                    -(1.5 * float(box_linvel_sq) + 0.35 * float(box_angvel_sq)) * lifted
                    if (is_s7 and in_hold) else 0.0
                )
                w_mid_li = 3.5 if v5_s5 else 3.0
                w_lift_li = 7.0 if v5_s5 else 4.5
                w_dw_li = 0.45 if v5_s5 else 0.42
                dw_cap_li = 48 if v5_s5 else 44
                r_task = (
                    r_xz + 0.90 * r_qref + r_sy0 + r_w0 + r_sym_z + r_sym_3d + r_x_keep + p_toplid + p_prelift_li + p_late_clamp + p_late_lift_s7 + p_still_s7
                    + x_align * (2.2 * math.exp(-sr_rms / 0.14) + z_flank_prox * (1.8 * lin_y + 1.5 * exp_y))
                    + (w_1h_li * float(np.clip(fl_eff / 4.0, 0.0, 1.0)) + w_1h_li * float(np.clip(fr_eff / 4.0, 0.0, 1.0))) * box_ok
                    + 5.0 * float(np.clip(f_min_eff / 4.0, 0.0, 1.0))
                    + 2.0 * math.exp(-abs(fl_eff - fr_eff) / 3.5) * all_bv5
                    + w_zbox_v5 * math.exp(-z_box_err / tau_zbox_v5) * any_bv5
                    + w_bdz_v5 * float(np.clip(box_dz / 0.13, 0.0, 1.2)) * any_bv5
                    + w_mid_li * mid_lifted * all_bv5
                    + w_lift_li * lifted * all_bv5
                    + r_hold_v5s4
                    + 3.8 * (float(nb_eff) / 10.0) + 4.5 * all_bv5
                    + 2.4 * math.exp(-((0.5 * (fl_eff + fr_eff) - tgt_f_v5) / 5.0) ** 2) * any_bv5
                    + w_dw_li * float(min(dw_eff, dw_cap_li)) * all_bv5 * lifted
                    - w_bxy_v5 * box_xy_err
                )
            elif v4_s2:
                lin_y = (1.0 - float(np.clip(max(0.0, gap_yL) / 0.14, 0.0, 1.0))) + (1.0 - float(np.clip(max(0.0, gap_yR) / 0.14, 0.0, 1.0)))
                exp_y = math.exp(-max(0.0, gap_yL) / 0.025) + math.exp(-max(0.0, gap_yR) / 0.025)
                box_ok = 1.0 if abs(float(bp[1])) < 0.025 else 0.0
                box_xy_err = float(math.hypot(bp[0] - x_tgt, bp[1]))
                r_task = (
                    r_xz + 0.85 * r_qref + r_sy0 + r_sym_z + r_z_hand + r_x_keep
                    + x_align * (2.0 * math.exp(-sr_rms / 0.14) + 1.5 * lin_y + 1.2 * exp_y)
                    + (0.5 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 0.5 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))) * box_ok
                    + 4.5 * float(np.clip(f_min_both / 4.0, 0.0, 1.0))
                    + 1.5 * math.exp(-abs(float(fl_mean - fr_mean)) / 3.5) * all_b
                    + 7.5 * math.exp(-z_box_err / 0.055) * any_b
                    + 16.0 * float(np.clip(box_dz / 0.13, 0.0, 1.2)) * any_b
                    + 4.0 * lifted * all_b
                    + 3.5 * (float(n_both_ge2) / 10.0) + 4.5 * all_b
                    + 2.2 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                    + 0.40 * float(min(int(dwell_cur), 44)) * all_b * lifted
                    - 12.0 * box_xy_err
                )
            elif v4:
                lin_y = (1.0 - float(np.clip(max(0.0, gap_yL) / 0.14, 0.0, 1.0))) + (1.0 - float(np.clip(max(0.0, gap_yR) / 0.14, 0.0, 1.0)))
                exp_y = math.exp(-max(0.0, gap_yL) / 0.025) + math.exp(-max(0.0, gap_yR) / 0.025)
                box_ok = 1.0 if abs(float(bp[1])) < 0.045 else 0.0
                r_task = (
                    r_xz + 0.65 * r_qref + r_sy0 + r_sym_z
                    + x_align * (2.0 * math.exp(-sr_rms / 0.14) + 1.5 * lin_y + 1.2 * exp_y)
                    + (1.5 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 1.5 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))) * box_ok
                    + 4.0 * float(np.clip(f_min_both / 3.5, 0.0, 1.0))
                    + 6.0 * math.exp(-z_box_err / 0.060) * any_b
                    + 10.0 * float(np.clip(box_dz / 0.14, 0.0, 1.2)) * any_b
                    + 3.5 * (float(n_both_ge2) / 10.0) + 4.0 * all_b
                    + 2.2 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                    + 0.35 * float(min(int(dwell_cur), 44)) * all_b * lifted
                    - 3.0 * float(math.hypot(bp[0] - x_tgt, bp[1]))
                )
            elif v3:
                r_task = (
                    r_xz + 0.55 * r_qref + r_sym_z + p_back
                    + x_align * (1.2 * math.exp(-max(0.0, gap_yL) / 0.025) + 1.2 * math.exp(-max(0.0, gap_yR) / 0.025))
                    + 1.5 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 1.5 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))
                    + 3.5 * float(np.clip(f_min_both / 3.5, 0.0, 1.0))
                    + 5.5 * math.exp(-z_box_err / 0.060)
                    + 9.0 * float(np.clip(box_dz / 0.14, 0.0, 1.2)) * any_b
                    + 3.0 * (float(n_both_ge2) / 10.0) + 3.5 * all_b
                    + 2.0 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                    + 0.32 * float(min(int(dwell_cur), 44)) * all_b * lifted
                    - 3.0 * float(math.hypot(bp[0] - x_tgt, bp[1]))
                )
            else:
                r_task = (
                    r_xz + 0.5 * r_qref + r_sym_z
                    + x_align * (1.0 * math.exp(-max(0.0, gap_yL) / 0.025) + 1.0 * math.exp(-max(0.0, gap_yR) / 0.025))
                    + 1.0 * float(np.clip(fl_mean / 4.0, 0.0, 1.0)) + 1.0 * float(np.clip(fr_mean / 4.0, 0.0, 1.0))
                    + 3.0 * float(np.clip(f_min_both / 3.5, 0.0, 1.0))
                    + (5.0 if v2 else 4.5) * math.exp(-z_box_err / 0.060)
                    + (7.5 if v2 else 6.0) * float(np.clip(box_dz / 0.14, 0.0, 1.2)) * any_b
                    + 2.5 * (float(n_both_ge2) / 10.0) + 3.0 * all_b
                    + 2.0 * math.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                    + (0.30 if v2 else 0.28) * float(min(int(dwell_cur), 44)) * all_b * lifted
                    - 3.0 * float(math.hypot(bp[0] - x_tgt, bp[1]))
                )
        else:
            r_task = 0.8 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03))
    else:
        # PICK_OFF: SAME vertical hand lift z_ref hovering 6 cm outside box sides, ZERO contact, ZERO box motion!
        gap_yL = float(hl[1] - (bp[1] + PICK_CLAMP_Y_MAG))
        gap_yR = float((-hr[1]) - ((-bp[1]) + PICK_CLAMP_Y_MAG))
        f_any = max(float(fl_max), float(fr_max))
        if step_t >= cfg["app_start"]:
            if v4_any:
                r_task = (
                    r_xz + r_qref + r_sy0 + r_w0 + r_z_hand + r_x_keep + 2.0 * math.exp(-sr_rms / 0.14)
                    + 1.8 * math.exp(-abs(gap_yL - PICK_OFF_HOVER_GAP_M) / 0.025)
                    + 1.8 * math.exp(-abs(gap_yR - PICK_OFF_HOVER_GAP_M) / 0.025)
                    + 0.8 * float(np.clip(min(gap_yL, gap_yR) / 0.035, 0.0, 1.0))
                    - 4.0 * (1.0 if f_any >= 0.2 else 0.0)
                    - 8.0 * (1.0 if f_any >= 1.0 else 0.0)
                    - 12.0 * float(np.clip(box_disp / 0.02, 0.0, 1.0))
                )
            elif v3:
                r_task = (
                    r_xz + r_qref + p_back
                    + 1.8 * math.exp(-abs(gap_yL - PICK_OFF_HOVER_GAP_M) / 0.025)
                    + 1.8 * math.exp(-abs(gap_yR - PICK_OFF_HOVER_GAP_M) / 0.025)
                    + 0.8 * float(np.clip(min(gap_yL, gap_yR) / 0.035, 0.0, 1.0))
                    - 4.0 * (1.0 if f_any >= 0.2 else 0.0)
                    - 8.0 * (1.0 if f_any >= 1.0 else 0.0)
                    - 10.0 * float(np.clip(box_disp / 0.02, 0.0, 1.0))
                )
            else:
                r_task = (
                    r_xz + r_qref
                    + 1.6 * math.exp(-abs(gap_yL - PICK_OFF_HOVER_GAP_M) / 0.025)
                    + 1.6 * math.exp(-abs(gap_yR - PICK_OFF_HOVER_GAP_M) / 0.025)
                    + 0.8 * float(np.clip(min(gap_yL, gap_yR) / 0.035, 0.0, 1.0))
                    - 5.0 * (1.0 if f_any >= 0.2 else 0.0)
                    - 10.0 * (1.0 if f_any >= 1.0 else 0.0)
                    - 20.0 * float(np.clip(box_disp / 0.02, 0.0, 1.0))
                )
        else:
            r_task = 1.0 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03)) - 8.0 * (1.0 if f_any >= 0.5 else 0.0)

    drift_m = math.sqrt(dx_l * dx_l + dy_l * dy_l)
    ddq_w = 0.025 if (v3 or v4_any) else 0.035
    dq_w = 0.002 if (v3 or v4_any) else 0.004
    slip_w = 8.0 if v4_s2_or_v5 else 1.5
    on_payload_s5 = bool(v5_s5 and ci and la and (in_clamp or in_lift))
    tilt_pen = (
        (1.5 * max(0.0, float(tilt_max_deg) - 10.0) / 6.0)
        if on_payload_s5 else
        ((3.0 * max(0.0, float(tilt_max_deg) - 2.5) / 4.0) if v4_s2_or_v5 else (2.0 * max(0.0, float(tilt_max_deg) - 6.0) / 5.0))
    )
    waist_pen = (0.6 * float(np.sum(np.square(dq_arr[12:15])))) if v4_s2_or_v5 else 0.0
    if v5_any and la and step_t >= cfg["app_start"]:
        arm_mirror_msq = (
            (l_sp_q - r_sp_q) ** 2 + (l_sr_q + r_sr_q) ** 2 + (l_sy_q + r_sy_q) ** 2 + (l_el_q - r_el_q) ** 2
            + (l_wr_q + r_wr_q) ** 2 + (l_wp_q - r_wp_q) ** 2 + (l_wy_q + r_wy_q) ** 2
        ) / 7.0
        mirror_pen = (2.5 if v5_s4_or_s5 else 1.5) * arm_mirror_msq
    else:
        mirror_pen = 0.0
    if is_s7:
        ddq_diff = dq_arr - prev_dq_arr
        ddq_pen = ddq_w * float(np.sum(np.square(ddq_diff[:15]))) + 8.0 * float(np.sum(np.square(ddq_diff[15:29])))
        lifted_s7 = 1.0 if (ci and box_dz >= 0.08) else 0.0
        arm_qvel_w = 0.65 if (ci and in_hold and lifted_s7 > 0.5) else (0.30 if (la and (in_clamp or in_lift)) else 0.0)
        arm_qvel_pen = arm_qvel_w * float(arm_qvel_msq)
    else:
        ddq_pen = ddq_w * float(np.sum(np.square(dq_arr - prev_dq_arr)))
        arm_qvel_pen = 0.0
    r_stab = (
        1.2 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - slip_w * float(foot_slip_rmse)
        - tilt_pen
        - waist_pen
        - mirror_pen
        - 2.5 * max(0.0, drift_m - 0.045) / 0.05
        - ddq_pen
        - arm_qvel_pen
        - dq_w * float(np.sum(np.square(dq_arr)))
    )
    if v5_s5:
        f_mean_both = max(float(fl_mean), float(fr_mean))
        f_pen = (
            2.5 * max(0.0, f_mean_both - 17.5) / 5.0
            + 4.5 * max(0.0, f_max_both - 21.5) / 3.5
            + 16.0 * max(0.0, f_max_both - 24.5) / 2.5
            + 42.0 * max(0.0, f_max_both - 26.5) / 2.0
        )
    elif v5_s4:
        f_mean_both = max(float(fl_mean), float(fr_mean))
        f_pen = (
            2.5 * max(0.0, f_mean_both - 17.5) / 5.0
            + 4.5 * max(0.0, f_max_both - 21.5) / 3.5
            + 10.0 * max(0.0, f_max_both - 25.0) / 3.0
        )
    elif v5_s3:
        f_mean_both = max(float(fl_mean), float(fr_mean))
        f_pen = (
            2.5 * max(0.0, f_mean_both - 17.5) / 5.0
            + 3.5 * max(0.0, f_max_both - 22.5) / 4.0
            + 7.5 * max(0.0, f_max_both - 26.5) / 3.0
        )
    elif v5_s2:
        f_mean_both = max(float(fl_mean), float(fr_mean))
        f_pen = (
            2.5 * max(0.0, f_mean_both - 18.0) / 5.0
            + 3.0 * max(0.0, f_max_both - 24.0) / 4.0
            + 6.0 * max(0.0, f_max_both - 28.0) / 4.0
        )
    elif v5:
        f_pen = 4.0 * max(0.0, f_max_both - 17.0) / 4.0 + 10.0 * max(0.0, f_max_both - 22.0) / 3.5
    elif v4_s2:
        f_pen = 4.0 * max(0.0, f_max_both - 16.0) / 4.0 + 10.0 * max(0.0, f_max_both - 21.0) / 3.5
    else:
        f_pen = 2.5 * max(0.0, f_max_both - 20.0) / 8.0 + 5.0 * max(0.0, f_max_both - 26.0) / 6.0
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - f_pen
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
        - 6.0 * (1.0 if fex_max > 0.05 else 0.0)
    )
    return float(r_task + r_stab + r_safe)


def pickup_cpu_eval_disposition(rows, *, phase=CM5_PICK_PHASE):
    by = {r["mode"]: r for r in rows}
    req = tuple(m[0] for m in PICK_CPU_EVAL_MODES)
    if not all(k in by for k in req):
        return "HOLD_CM5_PICKUP"
    if not all(by[k]["survived"] for k in req):
        return "HOLD_CM5_PICKUP"
    on = by["PICK_NOM_ON"]; off = by["PICK_NOM_OFF"]
    if phase == CM5_PICK_V5_S7_PHASE:
        ok = (
            on["lift_dwell"] >= PICK_V5_S7_GUARD["lift_dwell_min_controls"]
            and on["box_lift_max_m"] >= PICK_GUARD["box_lift_min_m"]
            and on["box_lift_hold_mean_m"] >= PICK_V5_S7_GUARD["box_lift_hold_mean_min_m"]
            and on["hand_force_peak_N"] <= PICK_GUARD["hand_force_cap_N"]
            and on.get("arm_dq_rms_rad", 999.0) <= PICK_V5_S7_GUARD["arm_dq_rms_max_rad"]
            and on.get("arm_qvel_hold_rms_rads", 999.0) <= PICK_V5_S7_GUARD["arm_qvel_hold_rms_max_rads"]
            and off["fp_controls"] == 0
            and off["hand_force_peak_N"] < 1.0
            and off["box_disp_max_m"] <= PICK_GUARD["off_box_disp_max_m"]
            and off["hand_lift_max_m"] >= PICK_GUARD["off_hand_lift_min_m"]
        )
        return "CM5_PICKUP_V5_S7_PASS_REVIEW" if ok else "HOLD_CM5_PICKUP"
    ok = (
        on["lift_dwell"] >= PICK_GUARD["lift_dwell_min_controls"]
        and on["box_lift_max_m"] >= PICK_GUARD["box_lift_min_m"]
        and on["box_lift_hold_mean_m"] >= 0.08
        and on["hand_force_peak_N"] <= PICK_GUARD["hand_force_cap_N"]
        and off["fp_controls"] == 0
        and off["hand_force_peak_N"] < 1.0
        and off["box_disp_max_m"] <= PICK_GUARD["off_box_disp_max_m"]
        and off["hand_lift_max_m"] >= PICK_GUARD["off_hand_lift_min_m"]
    )
    if phase == CM5_PICK_V5_S6_PHASE:
        pass_lbl = "CM5_PICKUP_V5_S6_PASS_REVIEW"
    elif phase == CM5_PICK_V5_S5_PHASE:
        pass_lbl = "CM5_PICKUP_V5_S5_PASS_REVIEW"
    elif phase == CM5_PICK_V5_S4_PHASE:
        pass_lbl = "CM5_PICKUP_V5_S4_PASS_REVIEW"
    elif phase == CM5_PICK_V5_S3_PHASE:
        pass_lbl = "CM5_PICKUP_V5_S3_PASS_REVIEW"
    elif phase == CM5_PICK_V5_S2_PHASE:
        pass_lbl = "CM5_PICKUP_V5_S2_PASS_REVIEW"
    elif phase == CM5_PICK_V5_PHASE:
        pass_lbl = "CM5_PICKUP_V5_PASS_REVIEW"
    elif phase == CM5_PICK_V4_S2_PHASE:
        pass_lbl = "CM5_PICKUP_V4_S2_PASS_REVIEW"
    elif phase == CM5_PICK_V4_PHASE:
        pass_lbl = "CM5_PICKUP_V4_PASS_REVIEW"
    elif phase == CM5_PICK_V3_PHASE:
        pass_lbl = "CM5_PICKUP_V3_PASS_REVIEW"
    elif phase == CM5_PICK_V2_PHASE:
        pass_lbl = "CM5_PICKUP_V2_PASS_REVIEW"
    else:
        pass_lbl = "CM5_PICKUP_PASS_REVIEW"
    return pass_lbl if ok else "HOLD_CM5_PICKUP"


# ---------------------------------------------------------------------------
# MuJoCo XML Builder (Pedestal + Free 6-DOF Box, nq=43, nv=41, nu=29)
# ---------------------------------------------------------------------------

def build_cm5_pickup_xml_blobs(args, plan, *, presence=True, v4=False, v5=False):
    """Build cm5_pickup_robot.xml & cm5_pickup_scene.xml with mocap pedestal/tabletop & free 6-DOF box."""
    v4_geom = bool(v4 or v5)
    _, compiled, meshes, variants = n.cm_inputs(args, plan)
    vkey = "object" if presence else "no_object"
    rob = ET.fromstring(variants[vkey]["cm2_robot.xml"])
    scn = ET.fromstring(variants[vkey]["cm2_scene.xml"])

    for m_el in rob.findall(".//asset/mesh"):
        name = Path(m_el.get("file")).name
        need(name in meshes, "MESH_MAPPING")
        m_el.set("file", str(meshes[name]))

    if v5:
        # Manipulation-grade wrist PD (kp=20, kd=0.8; eulerdamp=disable spectral radius 0.946 < 1; actuatorfrcrange untouched)
        w_def = rob.find(".//default[@class='wrist']")
        need(w_def is not None, "WRIST_DEFAULT")
        w_pos = w_def.find("position")
        w_jnt = w_def.find("joint")
        need(w_pos is not None and w_jnt is not None, "WRIST_DEFAULT_ELS")
        w_pos.set("kp", f"{BOX_V5_WRIST_KP:g}")
        w_jnt.set("damping", f"{BOX_V5_WRIST_DAMPING:g}")

    wb = rob.find("worldbody")
    for g in list(wb.findall("geom")):
        if g.get("name") in ("cm2_part_A", "cm2_part_B"):
            wb.remove(g)
    contact = rob.find("contact")
    if contact is not None:
        for pr in list(contact.findall("pair")):
            if (pr.get("name") or "").startswith("cm2_pair_"):
                contact.remove(pr)

    if presence:
        # Extend any <keyframe><key qpos/qvel> across BOTH robot and scene XMLs by +7/+6 for the free 6-DOF box!
        box_qpos_str = f"{BOX_NOM_POS[0]:.6f} {BOX_NOM_POS[1]:.6f} {BOX_NOM_POS[2]:.6f} 1 0 0 0"
        for k_el in list(rob.findall(".//keyframe/key")) + list(scn.findall(".//keyframe/key")):
            if k_el.get("qpos"):
                k_el.set("qpos", k_el.get("qpos").strip() + " " + box_qpos_str)
            if k_el.get("qvel"):
                k_el.set("qvel", k_el.get("qvel").strip() + " 0 0 0 0 0 0")

        t_ctr = TABLE_V4_NOM_CENTER if v4_geom else TABLE_NOM_CENTER
        t_hlf = TABLE_V4_HALF_SIZE if v4_geom else TABLE_HALF_SIZE
        tpos = " ".join(f"{v:.6f}" for v in t_ctr)
        tsz = " ".join(f"{v:.6f}" for v in t_hlf)
        table_body = ET.SubElement(wb, "body", dict(name="cm5_table_body", mocap="true", pos=tpos))
        ET.SubElement(table_body, "geom", dict(
            name="cm5_table", type="box", size=tsz, contype="0", conaffinity="0",
            rgba="0.32 0.36 0.42 0.96",
        ))
        if v4_geom:
            # Visual-only recessed rear cantilever stand (x in [0.353, 0.397], z in [0, 0.595]); excluded from <contact>
            ET.SubElement(table_body, "geom", dict(
                name="cm5_table_arm_vis", type="box", pos="0.045000 0.000000 -0.040000",
                size="0.065000 0.045000 0.015000", group="2", contype="0", conaffinity="0",
                rgba="0.26 0.30 0.36 0.96",
            ))
            ET.SubElement(table_body, "geom", dict(
                name="cm5_table_leg_vis", type="box", pos="0.095000 0.000000 -0.322500",
                size="0.022000 0.050000 0.297500", group="2", contype="0", conaffinity="0",
                rgba="0.24 0.28 0.34 0.96",
            ))

        bpos = " ".join(f"{v:.6f}" for v in BOX_NOM_POS)
        bsz = " ".join(f"{v:.6f}" for v in BOX_HALF_SIZE)
        box_body = ET.SubElement(wb, "body", dict(name="cm5_box_body", pos=bpos))
        ET.SubElement(box_body, "freejoint", dict(name="cm5_box_free"))
        ET.SubElement(box_body, "geom", dict(
            name="cm5_box", type="box", size=bsz, mass=f"{BOX_MASS_KG:.4f}",
            contype="0", conaffinity="0", rgba="0.88 0.58 0.22 0.98",
        ))

        if contact is None:
            contact = ET.SubElement(rob, "contact")
        h_mu = BOX_V5_HAND_FRICTION_MU if v5 else BOX_HAND_FRICTION_MU
        h_solref = BOX_V5_HAND_SOLREF if v5 else BOX_HAND_SOLREF
        h_condim = str(BOX_V5_HAND_CONDIM) if v5 else "3"
        h_tors = f"{BOX_V5_HAND_TORSIONAL_MU:.3f}" if v5 else ".005"
        f_hand = f"{h_mu:.2f} {h_mu:.2f} {h_tors} .0001 .0001"
        f_env = f"{BOX_ENV_FRICTION_MU:.2f} {BOX_ENV_FRICTION_MU:.2f} .005 .0001 .0001"
        pair_extra = dict(solimp=BOX_V5_HAND_SOLIMP) if v5 else {}
        ET.SubElement(contact, "pair", dict(
            name="cm5_pick_pair_L", geom1="cm5_box", geom2="left_hand_collision",
            condim=h_condim, friction=f_hand, solref=h_solref, margin="0", gap="0", **pair_extra,
        ))
        ET.SubElement(contact, "pair", dict(
            name="cm5_pick_pair_R", geom1="cm5_box", geom2="right_hand_collision",
            condim=h_condim, friction=f_hand, solref=h_solref, margin="0", gap="0", **pair_extra,
        ))
        ET.SubElement(contact, "pair", dict(
            name="cm5_pick_pair_box_table", geom1="cm5_box", geom2="cm5_table",
            condim="3", friction=f_env, solref="0.02 1.0", margin="0", gap="0",
        ))
        ET.SubElement(contact, "pair", dict(
            name="cm5_pick_pair_box_floor", geom1="cm5_box", geom2="floor",
            condim="3", friction=f_env, solref="0.02 1.0", margin="0", gap="0",
        ))
        p_idx = 0
        for gname in ROBOT_OTHER_GEOMS:
            ET.SubElement(contact, "pair", dict(
                name=f"cm5_pick_pair_box_unw_{p_idx}", geom1="cm5_box", geom2=gname,
                condim="3", friction=f_env, margin="0", gap="0",
            ))
            p_idx += 1
        for gname in ROBOT_ALL_TABLE_UNW_GEOMS:
            ET.SubElement(contact, "pair", dict(
                name=f"cm5_pick_pair_tbl_unw_{p_idx}", geom1="cm5_table", geom2=gname,
                condim="3", friction=f_env, margin="0", gap="0",
            ))
            p_idx += 1

    for inc in scn.findall("include"):
        if inc.get("file") == "cm2_robot.xml":
            inc.set("file", "cm5_pickup_robot.xml")
    return ET.tostring(rob, encoding="utf-8"), ET.tostring(scn, encoding="utf-8"), compiled


def _dry_compile_pickup_xml(args, plan, *, v4=False, v5=False):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "PLAN_MUJOCO_VERSION")
    out = {}
    with tempfile.TemporaryDirectory(prefix="cm5_pick_xml_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("box" if presence else "no_box")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_cm5_pickup_xml_blobs(args, plan, presence=presence, v4=v4, v5=v5)
            (sub / "cm5_pickup_robot.xml").write_bytes(rob_b)
            (sub / "cm5_pickup_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "cm5_pickup_scene.xml"))
            exp_nq, exp_nv = (43, 41) if presence else (36, 35)
            need(int(m.nq) == exp_nq and int(m.nv) == exp_nv and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            if presence:
                tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cm5_table_body")
                need(tid >= 0 and int(m.body_mocapid[tid]) == 0, "PLAN_TABLE_MOCAP_ID")
                need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cm5_box_free") >= 0, "PLAN_BOX_FREEJOINT")
            out["box" if presence else "no_box"] = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nmocap=int(m.nmocap))
    return out


# ---------------------------------------------------------------------------
# Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Evaluation
# ---------------------------------------------------------------------------

def pickup_cpu_contacts(mj, model, data, box_gid, table_gid, hl_gid, hr_gid, feet, floor_gid):
    f_l = f_r = f_unw = f_self = 0.0
    foot_seen = set()
    has_hl = has_hr = False
    w = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if box_gid >= 0 and (g1 == box_gid or g2 == box_gid):
            other = g2 if g1 == box_gid else g1
            if other == hl_gid: has_hl = True
            elif other == hr_gid: has_hr = True
        mj.mj_contactForce(model, data, i, w)
        fn = float(max(0.0, w[0]))
        if fn <= 0.0:
            continue
        if box_gid >= 0 and (g1 == box_gid or g2 == box_gid):
            other = g2 if g1 == box_gid else g1
            if other == hl_gid: f_l += fn
            elif other == hr_gid: f_r += fn
            elif other != table_gid and other != floor_gid: f_unw += fn
        elif table_gid >= 0 and (g1 == table_gid or g2 == table_gid):
            other = g2 if g1 == table_gid else g1
            if other != box_gid and other != floor_gid: f_unw += fn
        elif g1 == floor_gid or g2 == floor_gid:
            other = g2 if g1 == floor_gid else g1
            if other in feet and fn > 1.0: foot_seen.add(other)
        else:
            f_self += fn
    return f_l, f_r, f_unw, len(foot_seen), f_self, has_hl, has_hr


def compile_pickup_cpu_eval(args, plan, ep, *, presence=True, v4=False, v5=False):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_EVAL_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_pickup_xml_blobs(args, plan, presence=presence, v4=v4, v5=v5)
    (ep / "cm5_pickup_robot.xml").write_bytes(rob_b)
    (ep / "cm5_pickup_scene.xml").write_bytes(scn_b)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm5_pickup_scene.xml"))
    model.opt.iterations = 50
    model.opt.ls_iterations = 20
    ids = dict(
        box=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_box") if presence else -1,
        table=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_table") if presence else -1,
        table_mocap=int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cm5_table_body")]) if presence else -1,
        hand_l=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_hand_collision"),
        hand_r=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_hand_collision"),
        left_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
    )
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_pickup_cpu_eval_episode(args, plan, ep, lp1_mat, pick_policy, mode_spec, *, collect_probe=False, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    is_s7 = bool(v5_s7)
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, is_s7)
    mode_name, presence, contact_intent, lift_active, box_dx = mode_spec
    mj, model, ids, lim, eff = compile_pickup_cpu_eval(args, plan, ep, presence=presence, v4=(v4 or v4_s2), v5=(v5 or v5_s2 or v5_s3 or v5_s4 or v5_s5))
    data = mj.MjData(model)
    data.qpos[:36] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    box_x_init = float(BOX_NOM_POS[0]) + float(box_dx)
    if presence:
        data.mocap_pos[ids["table_mocap"]] = cfg["table_center"] + np.array([box_dx, 0.0, 0.0])
        data.mocap_quat[ids["table_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        data.qpos[36:39] = np.array([box_x_init, 0.0, PICK_Z_START])
        data.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    box0 = np.array([box_x_init, 0.0, PICK_Z_START], dtype=np.float64)
    h0_z = 0.5 * float(data.geom_xpos[ids["hand_l"]][2] + data.geom_xpos[ids["hand_r"]][2])
    lp1_mean = lp1_mat["norm"]["mean"]["state"]; lp1_std = lp1_mat["norm"]["std"]["state"]
    default = lp1_mat["default"]
    foot_ids = (ids["left_foot"], ids["right_foot"])
    vel6 = np.zeros(6)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0; end_reason = "HORIZON"
    obs_l, h0_l, h1_l, ref_l, gt_l = [], [], [], [], []
    dw_cur = dw_max = fp_ctrls = 0
    hand_f_peak = unw_peak = self_peak = tilt_peak = 0.0
    rz_min = 10.0; slip_sq_sum = 0.0; slip_n = 0
    impulse_Ns = 0.0; box_lift_max = 0.0; box_disp_max = 0.0; hand_lift_max = 0.0
    hold_lifts = []
    arm_ddq_sq_list = []
    arm_qv_hold_sq_list = []
    ctrl_done = 0

    for k in range(HORIZON):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos[:36], data.qvel[:35], sens, default, phase_vec, history, command=None)
        base_raw = lp1_mat["act"](obs_103)
        pelvis_pos = data.site_xpos[ids["imu_site"]].copy()
        hl_pos = data.geom_xpos[ids["hand_l"]].copy(); hr_pos = data.geom_xpos[ids["hand_r"]].copy()
        yaw = n.cm_yaw(data.qpos[3:7])

        actor_obs = build_pickup_actor_obs_np(
            obs_103, lp1_mean, lp1_std, contact_intent, lift_active, presence, k,
            pelvis_pos, sens["imu_matrix"], hl_pos, hr_pos, box_x_init,
            data.qpos[:2], yaw, ref_xy, ref_yaw, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=is_s7,
        )
        mu, _, h0, h1 = pickup_actor_with_hidden_np(pick_policy, actor_obs)
        prev_dq_before = prev_dq.copy()
        target, effective, delta_q = cm3.cm3_apply_action_np(
            base_raw, mu, default, lim, res_cap=cfg["res_cap"], prev_dq=prev_dq, ema_beta=cfg["ema_beta"]
        )
        prev_dq = delta_q.copy()
        if k >= cfg["app_start"]:
            arm_ddq_sq_list.append(float(np.mean(np.square(delta_q[15:29] - prev_dq_before[15:29]))))

        sub_fl, sub_fr, sub_aqv = [], [], []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fl_c, fr_c, unw, sup, sf, _, _ = pickup_cpu_contacts(
                mj, model, data, ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], foot_ids, ids["floor"]
            )
            tilt = n.tilt_deg(data.qpos[3:7])
            reason, _, _ = n.violation("cm2", float(data.qpos[2]), tilt, data.qpos[7:36], lim, data.qfrc_actuator[6:35], eff)
            unst = 0 if sup else unst + 1
            f_max_h = max(fl_c, fr_c)
            if f_max_h > PICK_GUARD["hand_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            if unw > PICK_GUARD["unwanted_force_cap_N"] or sf > PICK_GUARD["self_force_cap_N"] or ((not contact_intent) and f_max_h > 1.0):
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= PICK_GUARD["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                if sup > 0:
                    slip_sq_sum += float(np.sum(vel6[3:5] ** 2))
                    slip_n += 1
            sub_fl.append(fl_c); sub_fr.append(fr_c)
            sub_aqv.append(float(np.mean(np.square(data.qvel[21:35]))))
            hand_f_peak = max(hand_f_peak, f_max_h); unw_peak = max(unw_peak, unw)
            self_peak = max(self_peak, sf); tilt_peak = max(tilt_peak, tilt)
            rz_min = min(rz_min, float(data.qpos[2]))
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        fl_m = float(np.mean(sub_fl)) if sub_fl else 0.0
        fr_m = float(np.mean(sub_fr)) if sub_fr else 0.0
        n_both = sum(1 for a, b in zip(sub_fl, sub_fr) if a >= 2.0 and b >= 2.0)
        hl_z = float(data.geom_xpos[ids["hand_l"]][2]); hr_z = float(data.geom_xpos[ids["hand_r"]][2])
        hand_lift_max = max(hand_lift_max, 0.5 * (hl_z + hr_z) - h0_z)
        if presence:
            bp = data.qpos[36:39].copy()
            bdz = float(bp[2] - PICK_Z_START)
            bdisp = float(np.linalg.norm(bp - box0))
        else:
            bdz = 0.0; bdisp = 0.0
        box_lift_max = max(box_lift_max, bdz)
        box_disp_max = max(box_disp_max, bdisp)

        in_grasp = cfg["clamp_start"] <= k < cfg["hold_end"]
        in_lift = cfg["lift_start"] <= k < cfg["hold_end"]
        in_hold = cfg["hold_start"] <= k < cfg["hold_end"]
        if collect_probe:
            obs_l.append(actor_obs); h0_l.append(h0); h1_l.append(h1)
            ref_l.append(1 if (contact_intent and in_grasp) else 0)
            gt_l.append(1 if (fl_m >= 1.0 or fr_m >= 1.0) else 0)

        if in_grasp:
            impulse_Ns += float(np.sum(sub_fl) + np.sum(sub_fr)) * 0.002
        if in_lift:
            dw_cur = dw_cur + 1 if (n_both == 10 and bdz >= 0.08) else 0
            dw_max = max(dw_max, dw_cur)
        if in_hold:
            hold_lifts.append(bdz)
            if sub_aqv:
                arm_qv_hold_sq_list.append(float(np.mean(sub_aqv)))
        if (not contact_intent) and any((a >= 1.0 or b >= 1.0) for a, b in zip(sub_fl, sub_fr)):
            fp_ctrls += 1

        phase_vec = np.fmod(phase_vec + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        history = effective.copy()
        if term is not None:
            end_reason = term
            break

    summary = dict(
        mode=mode_name,
        presence=bool(presence),
        contact_intent=bool(contact_intent),
        lift_active=bool(lift_active),
        box_dx_m=float(box_dx),
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=ctrl_done,
        lift_dwell=int(dw_max),
        box_lift_max_m=float(box_lift_max),
        box_lift_hold_mean_m=float(np.mean(hold_lifts)) if hold_lifts else 0.0,
        box_disp_max_m=float(box_disp_max),
        hand_lift_max_m=float(hand_lift_max),
        contact_impulse_Ns=float(impulse_Ns),
        hand_force_peak_N=float(hand_f_peak),
        arm_dq_rms_rad=float(math.sqrt(float(np.mean(arm_ddq_sq_list)))) if arm_ddq_sq_list else 0.0,
        arm_qvel_hold_rms_rads=float(math.sqrt(float(np.mean(arm_qv_hold_sq_list)))) if arm_qv_hold_sq_list else 0.0,
        fp_controls=int(fp_ctrls),
        unwanted_peak=float(unw_peak),
        self_force_peak=float(self_peak),
        root_tilt_max=float(tilt_peak),
        root_height_min=float(rz_min),
        foot_slip_rmse=float(math.sqrt(slip_sq_sum / max(1, slip_n))),
    )
    pdata = None
    if collect_probe:
        pdata = dict(
            mode=mode_name,
            obs_130=np.asarray(obs_l, dtype=np.float32),
            h0_192=np.asarray(h0_l, dtype=np.float32),
            h1_96=np.asarray(h1_l, dtype=np.float32),
            ref=np.asarray(ref_l, dtype=np.int32),
            gt=np.asarray(gt_l, dtype=np.int32),
        )
    return summary, pdata


def run_pickup_linear_probe(probe_eps):
    """§4.6 Table 4 Linear Probe on Pick Up 6-DOF Box CPU evaluation trajectories."""
    active_eps = [e for e in probe_eps if e["mode"] != "PICK_STANCE"]
    buckets = {}
    for ep in active_eps:
        buckets.setdefault(int(np.any(ep["gt"] > 0)), []).append(ep)
    tr, te = [], []
    for k in sorted(buckets.keys()):
        for j, ep in enumerate(buckets[k]):
            (tr if j % 2 == 0 else te).append(ep)
    if not tr or not te:
        return {}
    _cat = lambda eps, k: np.concatenate([e[k] for e in eps], axis=0)
    ytr, yte = _cat(tr, "gt"), _cat(te, "gt")
    ref_te = _cat(te, "ref")
    return dict(
        chance_pos_pct=float(100.0 * np.mean(yte)),
        ref_label=cm4exp.binary_f1_np(yte, ref_te),
        obs_proprio_103=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_130")[:, :103], ytr, _cat(te, "obs_130")[:, :103], yte),
        obs_130=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_130"), ytr, _cat(te, "obs_130"), yte),
        layer2_96=cm4exp.fit_eval_linear_probe_np(_cat(tr, "h1_96"), ytr, _cat(te, "h1_96"), yte),
        n_train=int(len(ytr)),
        n_test=int(len(yte)),
    )


# ---------------------------------------------------------------------------
# MJX Model Compilation, Live Solver Parity Gate, & JAX PPO Engine
# ---------------------------------------------------------------------------

def _compile_mjx_pickup_model(args, plan, work_dir, *, v4=False, v5=False):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_pickup_xml_blobs(args, plan, presence=True, v4=v4, v5=v5)
    (work_dir / "cm5_pickup_robot.xml").write_bytes(rob_b)
    (work_dir / "cm5_pickup_scene.xml").write_bytes(scn_b)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm5_pickup_scene.xml"))
    mj_model.opt.iterations = 12
    mj_model.opt.ls_iterations = 10
    mjx_model = mjx.put_model(mj_model)
    s_lin = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "local_linvel_pelvis")
    s_gyr = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro_pelvis")
    s_lf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_global_linvel")
    s_rf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_global_linvel")
    ids = dict(
        box=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_box"),
        table=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_table"),
        table_mocap=int(mj_model.body_mocapid[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cm5_table_body")]),
        hand_l=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_hand_collision"),
        hand_r=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_hand_collision"),
        left_foot=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
        linvel_adr=int(mj_model.sensor_adr[s_lin]),
        gyro_adr=int(mj_model.sensor_adr[s_gyr]),
        lf_vel_adr=int(mj_model.sensor_adr[s_lf]),
        rf_vel_adr=int(mj_model.sensor_adr[s_rf]),
    )
    return mujoco, mjx, mj_model, mjx_model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def _make_jax_pickup_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, *, v2=False, v3=False, v4=False, v4_s2=False, v5=False, v5_s2=False, v5_s3=False, v5_s4=False, v5_s5=False, v5_s6=False, v5_s7=False):
    is_s7 = bool(v5_s7)
    v5_s5 = bool(v5_s5 or v5_s6 or v5_s7)
    cfg = _pick_cfg(v3, v4, v4_s2, v5, v5_s2, v5_s3, v5_s4, v5_s5, v5_s6, is_s7)
    ema_beta = float(cfg["ema_beta"])
    v5_s2_or_s3 = bool(v5_s2 or v5_s3 or v5_s4 or v5_s5)
    v5_s3_or_s4 = bool(v5_s3 or v5_s4 or v5_s5)
    v5_s4_or_s5 = bool(v5_s4 or v5_s5)
    v5_any = bool(v5 or v5_s2_or_s3)
    v4_any = bool(v4 or v4_s2 or v5_any)
    v4_s2_or_v5 = bool(v4_s2 or v5_any)
    use_qref = bool(v2 or v3 or v4_any)
    app_s = int(cfg["app_start"]); clamp_s = int(cfg["clamp_start"])
    lift_s = int(cfg["lift_start"]); hold_s = int(cfg["hold_start"]); hold_e = int(cfg["hold_end"])
    q_lo_sp, q_lo_el = float(cfg["q_low"][0]), float(cfg["q_low"][1])
    q_hi_sp, q_hi_el = float(cfg["q_high"][0]), float(cfg["q_high"][1])
    jnames = plan["cm2"]["joint_names"]
    l_sp_q = 7 + jnames.index("left_shoulder_pitch_joint"); l_el_q = 7 + jnames.index("left_elbow_joint")
    r_sp_q = 7 + jnames.index("right_shoulder_pitch_joint"); r_el_q = 7 + jnames.index("right_elbow_joint")
    l_sr_q = 7 + jnames.index("left_shoulder_roll_joint"); l_sy_q = 7 + jnames.index("left_shoulder_yaw_joint")
    r_sr_q = 7 + jnames.index("right_shoulder_roll_joint"); r_sy_q = 7 + jnames.index("right_shoulder_yaw_joint")
    l_wr_q = 7 + jnames.index("left_wrist_roll_joint"); l_wp_q = 7 + jnames.index("left_wrist_pitch_joint"); l_wy_q = 7 + jnames.index("left_wrist_yaw_joint")
    r_wr_q = 7 + jnames.index("right_wrist_roll_joint"); r_wp_q = 7 + jnames.index("right_wrist_pitch_joint"); r_wy_q = 7 + jnames.index("right_wrist_yaw_joint")
    rob_qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    box_qpos0 = jp.asarray([BOX_NOM_POS[0], BOX_NOM_POS[1], BOX_NOM_POS[2], 1.0, 0.0, 0.0, 0.0], dtype=jp.float32)
    qpos0 = jp.concatenate([rob_qpos0, box_qpos0])
    qvel0 = jp.zeros((41,), dtype=jp.float32)
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32); lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(cfg["res_cap"], dtype=jp.float32)
    ref_xy = rob_qpos0[:2]
    ref_yaw = jp.float32(n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
    table_nom = jp.asarray(cfg["table_center"], dtype=jp.float32)
    base_data = mjx.make_data(mj_model)
    base_data = mjx.forward(mjx_model, base_data.replace(
        qpos=qpos0, qvel=qvel0, ctrl=default_pose,
        mocap_pos=table_nom.reshape(1, 3),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    ))
    h0_z_init = jp.float32(0.5) * (base_data.geom_xpos[ids["hand_l"]][2] + base_data.geom_xpos[ids["hand_r"]][2])

    def lp1_forward(obs_103):
        z = (obs_103 - lp1_mean) / lp1_std
        for idx_l, (w, b) in enumerate(lp1_layers):
            z = z @ w + b
            if idx_l < len(lp1_layers) - 1:
                z = jax.nn.silu(z)
        return jax.lax.stop_gradient(jp.tanh(z[:ACTION_DIM]))

    def actor_dist(pol, a_obs):
        ly = pol["layers"]; cmd = a_obs[..., 103:]
        h0 = jp.tanh(a_obs @ ly["0"]["w"] + ly["0"]["b"])
        h1 = jp.tanh(jp.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"])
        mu = jp.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]
        ls = jp.clip(pol["log_std"], PICK_LOG_STD_MIN, PICK_LOG_STD_MAX)
        return mu, jp.broadcast_to(ls, mu.shape)

    def critic_val(val_p, c_obs):
        z = c_obs
        for i in range(3):
            z = z @ val_p[str(i)]["w"] + val_p[str(i)]["b"]
            if i < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def _alpha_jax(step_t, la_b):
        t = step_t.astype(jp.float32)
        u = jp.clip((t - float(lift_s)) / float(hold_s - lift_s), 0.0, 1.0)
        a = 0.5 * (1.0 - jp.cos(math.pi * u))
        v = jp.where(t < float(lift_s), 0.0, jp.where(t < float(hold_s), a, 1.0))
        return jp.where(la_b, v, jp.float32(0.0))

    def _arm_qref_jax(step_t, la_b):
        t = step_t.astype(jp.float32)
        u_app = jp.clip((t - float(app_s)) / float(clamp_s - app_s), 0.0, 1.0)
        w_app = 0.5 * (1.0 - jp.cos(math.pi * u_app))
        a = _alpha_jax(step_t, la_b)
        sp_app = jp.float32(PICK_V2_Q_REST_SP_EL[0]) + w_app * jp.float32(q_lo_sp - PICK_V2_Q_REST_SP_EL[0])
        el_app = jp.float32(PICK_V2_Q_REST_SP_EL[1]) + w_app * jp.float32(q_lo_el - PICK_V2_Q_REST_SP_EL[1])
        sp_lift = jp.float32(q_lo_sp) + a * jp.float32(q_hi_sp - q_lo_sp)
        el_lift = jp.float32(q_lo_el) + a * jp.float32(q_hi_el - q_lo_el)
        q_sp = jp.where(~la_b | (step_t < app_s), jp.float32(PICK_V2_Q_REST_SP_EL[0]), jp.where(step_t < clamp_s, sp_app, sp_lift))
        q_el = jp.where(~la_b | (step_t < app_s), jp.float32(PICK_V2_Q_REST_SP_EL[1]), jp.where(step_t < clamp_s, el_app, el_lift))
        return q_sp, q_el

    def _sr_ref_jax(step_t, ci_b, la_b):
        t = step_t.astype(jp.float32)
        u_app = jp.clip((t - float(app_s)) / float(clamp_s - app_s), 0.0, 1.0)
        w_app = 0.5 * (1.0 - jp.cos(math.pi * u_app))
        a = _alpha_jax(step_t, la_b)
        sr_app_tgt = jp.where(ci_b, jp.float32(PICK_V4_SR_APP_ON), jp.float32(PICK_V4_SR_OFF_LO))
        sr_app = jp.float32(PICK_V4_SR_REST) + w_app * (sr_app_tgt - jp.float32(PICK_V4_SR_REST))
        u_c = jp.clip((t - float(clamp_s)) / 10.0, 0.0, 1.0)
        sr_on_lo = jp.float32(PICK_V4_SR_APP_ON) + u_c * jp.float32(PICK_V4_SR_CLAMP_LO - PICK_V4_SR_APP_ON)
        sr_on = sr_on_lo + a * jp.float32(PICK_V4_SR_CLAMP_HI - PICK_V4_SR_CLAMP_LO)
        sr_off = jp.float32(PICK_V4_SR_OFF_LO) + a * jp.float32(PICK_V4_SR_OFF_HI - PICK_V4_SR_OFF_LO)
        sr_post = jp.where(ci_b, sr_on, sr_off)
        return jp.where(~la_b | (step_t < app_s), jp.float32(PICK_V4_SR_REST), jp.where(step_t < clamp_s, sr_app, sr_post))

    def _srsy_ref_v5_jax(step_t, ci_b, la_b):
        t = step_t.astype(jp.float32)
        u_app = jp.clip((t - float(app_s)) / float(clamp_s - app_s), 0.0, 1.0)
        w_app = 0.5 * (1.0 - jp.cos(math.pi * u_app))
        a = _alpha_jax(step_t, la_b)
        sr_app_tgt = jp.where(ci_b, jp.float32(PICK_V5_SR_ON_APP), jp.float32(PICK_V4_SR_OFF_LO))
        sr_app = jp.float32(PICK_V4_SR_REST) + w_app * (sr_app_tgt - jp.float32(PICK_V4_SR_REST))
        u_c = jp.clip((t - float(clamp_s)) / 12.0, 0.0, 1.0)
        sr_on_lo = jp.float32(PICK_V5_SR_ON_APP) + u_c * jp.float32(PICK_V5_SR_ON_LO - PICK_V5_SR_ON_APP)
        sy_on_lo = u_c * jp.float32(PICK_V5_SY_ON_LO)
        sr_on = sr_on_lo + a * jp.float32(PICK_V5_SR_ON_HI - PICK_V5_SR_ON_LO)
        sy_on = sy_on_lo + a * jp.float32(PICK_V5_SY_ON_HI - PICK_V5_SY_ON_LO)
        sr_off = jp.float32(PICK_V4_SR_OFF_LO) + a * jp.float32(PICK_V4_SR_OFF_HI - PICK_V4_SR_OFF_LO)
        sr_post = jp.where(ci_b, sr_on, sr_off)
        sy_post = jp.where(ci_b, sy_on, jp.float32(0.0))
        sr_out = jp.where(~la_b | (step_t < app_s), jp.float32(PICK_V4_SR_REST), jp.where(step_t < clamp_s, sr_app, sr_post))
        sy_out = jp.where(~la_b | (step_t < clamp_s), jp.float32(0.0), sy_post)
        return sr_out, sy_out

    def _build_obs(d, ci, la, op, box_x_init, step_t, ph, hist, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:36] - default_pose, d.qvel[6:35], hist, jp.cos(ph), jp.sin(ph),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        op_b = op > 0; ci_b = (ci > 0) & op_b; la_b = la > 0
        in_grasp = (step_t >= clamp_s) & (step_t < hold_e)
        in_hold = (step_t >= hold_s) & (step_t < hold_e)
        if v5_s4_or_s5:
            u_h = jp.clip((step_t.astype(jp.float32) - float(hold_s)) / float(PICK_V5_S4_HOLD_RAMP_STEPS), 0.0, 1.0)
            in_hold_cue = jp.where(in_hold, jp.float32(0.5) * (1.0 - jp.cos(math.pi * u_h)), jp.float32(0.0))
        else:
            in_hold_cue = in_hold.astype(jp.float32)
        c_bar = (ci_b & in_grasp).astype(jp.float32)
        alpha = _alpha_jax(step_t, la_b)
        z_ref = jp.float32(PICK_Z_START) + alpha * jp.float32(PICK_Z_LIFT - PICK_Z_START)
        z_ref_n = (z_ref - jp.float32(PICK_Z_START)) / jp.float32(PICK_Z_LIFT - PICK_Z_START)
        x_b0 = jp.where(op_b, box_x_init, jp.float32(BOX_NOM_POS[0]))
        pel = d.site_xpos[ids["imu_site"]]
        hl = d.geom_xpos[ids["hand_l"]]; hr = d.geom_xpos[ids["hand_r"]]
        box0_w = jp.stack([x_b0, jp.float32(0.0), jp.float32(PICK_Z_START)])
        tgt_l = jp.stack([x_b0, jp.float32(PICK_CLAMP_Y_MAG), z_ref])
        tgt_r = jp.stack([x_b0, jp.float32(-PICK_CLAMP_Y_MAG), z_ref])
        p_b0 = jp.where(la_b, (R.T @ (box0_w - pel)) / 0.5, jp.zeros(3, dtype=jp.float32))
        hl_t = jp.where(la_b, (R.T @ (tgt_l - hl)) / 0.3, jp.zeros(3, dtype=jp.float32))
        hr_t = jp.where(la_b, (R.T @ (tgt_r - hr)) / 0.3, jp.zeros(3, dtype=jp.float32))
        hz_err = jp.where(la_b, jp.stack([(z_ref - hl[2]) / 0.15, (z_ref - hr[2]) / 0.15]), jp.zeros(2, dtype=jp.float32))
        sym_z = jp.where(la_b, (hl[2] - hr[2]) / 0.10, jp.float32(0.0))
        bx_obs = jp.where(op_b, jp.clip((x_b0 - float(BOX_NOM_POS[0])) / 0.05, -2.0, 2.0), jp.float32(0.0))
        cue = jp.where(la_b, jp.stack([alpha, in_grasp.astype(jp.float32), in_hold_cue]), jp.zeros(3, dtype=jp.float32))
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        drift = jp.stack([(cy * dx_w + sy * dy_w) / 0.1, (-sy * dx_w + cy * dy_w) / 0.1, jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw)) / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        a_obs = jp.concatenate([
            norm_103, jp.stack([c_bar, c_bar, ci_b.astype(jp.float32), la_b.astype(jp.float32), alpha, z_ref_n]),
            p_b0, hl_t, hr_t, jp.stack([bx_obs]), cue, drift, clock, hz_err, jp.stack([sym_z]),
        ])
        if cached_c is None:
            fl_c, fr_c, _, unw, sf, fl, fr, _, _ = mjx_box_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            fl_c, fr_c, unw, sf, fl, fr = cached_c
        bp = d.qpos[36:39]
        bdz = jp.where(op_b, bp[2] - jp.float32(PICK_Z_START), jp.float32(0.0))
        bdxy = jp.where(op_b, jp.sqrt((bp[0] - x_b0) ** 2 + bp[1] ** 2 + 1e-12), jp.float32(0.0))
        gy_l = jp.where(op_b, jp.clip((hl[1] - (bp[1] + PICK_CLAMP_Y_MAG)) / 0.1, -1.0, 3.0), jp.float32(1.0))
        gy_r = jp.where(op_b, jp.clip(((-hr[1]) - ((-bp[1]) + PICK_CLAMP_Y_MAG)) / 0.1, -1.0, 3.0), jp.float32(1.0))
        priv = jp.stack([bdz / 0.15, bdxy / 0.15, fl_c / 15.0, fr_c / 15.0, unw / 10.0, sf / 10.0, gy_l, gy_r, fl / 300.0, fr / 300.0])
        return obs_103, a_obs, jp.concatenate([a_obs, priv])

    def reset_single(key, mode_id, ci, la, op):
        pert_x = jax.random.uniform(key, (), minval=PICK_PERTURB_X_RANGE[0], maxval=PICK_PERTURB_X_RANGE[1])
        is_pert = (mode_id == PMODE_PERT_ON) | (mode_id == PMODE_PERT_OFF)
        dx = jp.where(op == 0, jp.float32(BOX_NO_OBJECT_X), jp.where(is_pert, pert_x, jp.float32(0.0)))
        tpos = (table_nom + jp.array([dx, 0.0, 0.0], dtype=jp.float32)).reshape(1, 3)
        bx_world = jp.float32(BOX_NOM_POS[0]) + dx
        box_x_init = jp.float32(BOX_NOM_POS[0]) + jp.where(op == 0, jp.float32(0.0), jp.where(is_pert, pert_x, jp.float32(0.0)))
        qp = qpos0.at[36].set(bx_world)
        d = mjx.forward(mjx_model, base_data.replace(qpos=qp, qvel=qvel0, mocap_pos=tpos))
        ph = jp.array([0.0, math.pi], dtype=jp.float32)
        hist = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        obs103, a_obs, c_obs = _build_obs(d, ci, la, op, box_x_init, jp.int32(0), ph, hist)
        return dict(
            data=d, mode_id=mode_id, ci=ci, la=la, op=op, box_x_init=box_x_init,
            step_t=jp.int32(0), phase=ph, history=hist, prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            dw_cur=jp.int32(0), dw_max=jp.int32(0), box_lift_max=jp.float32(0.0),
            box_disp_max=jp.float32(0.0), hand_lift_max=jp.float32(0.0), hold_lift_sum=jp.float32(0.0),
            hand_fmax=jp.float32(0.0), arm_ddq_sum=jp.float32(0.0), arm_qv_hold_sum=jp.float32(0.0),
            obs_103=obs103, actor_obs=a_obs, critic_obs=c_obs,
        )

    def step_single(env_st, z_act):
        base_raw = lp1_forward(env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_act)
        delta_q = jp.float32(ema_beta) * dq_raw + jp.float32(1.0 - ema_beta) * env_st["prev_dq"]
        target = jp.clip(default_pose + jp.float32(0.5) * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(0.5)
        step_t = env_st["step_t"]
        d0 = env_st["data"].replace(ctrl=target)

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur)
            fl_c, fr_c, _, unw, sf, fl, fr, sup, ok = mjx_box_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim,
                d_nxt.contact.dist, d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:36]), jp.max(d_nxt.qpos[7:36] - lim_hi)))
            fex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            aqv_msq = jp.mean(d_nxt.qvel[21:35] ** 2)
            blv_sq = jp.sum(d_nxt.qvel[35:38] ** 2)
            bav_sq = jp.sum(d_nxt.qvel[38:41] ** 2)
            fin = ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (fl_c, fr_c, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jex, fex, aqv_msq, blv_sq, bav_sq, fin)

        d_post, sub = jax.lax.scan(substep, d0, None, length=10)
        fl_s, fr_s, unw_s, sf_s, ffl_s, ffr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, aqv_s, blv_s, bav_s, fin_s = sub
        fl_mean = jp.mean(fl_s); fr_mean = jp.mean(fr_s); fl_max = jp.max(fl_s); fr_max = jp.max(fr_s)
        fl_min = jp.min(fl_s); fr_min = jp.min(fr_s)
        n_both = jp.sum(((fl_s >= 2.0) & (fr_s >= 2.0)).astype(jp.int32))
        unw_max = jp.max(unw_s); sf_max = jp.max(sf_s); sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s); fex_max = jp.max(fex_s)
        arm_qvel_msq = jp.mean(aqv_s); box_linvel_sq = jp.mean(blv_s); box_angvel_sq = jp.mean(bav_s)
        all_fin = jp.all(fin_s)

        op_b = env_st["op"] > 0; ci_b = (env_st["ci"] > 0) & op_b; la_b = env_st["la"] > 0
        x_b0 = env_st["box_x_init"]
        alpha = _alpha_jax(step_t, la_b)
        z_ref = jp.float32(PICK_Z_START) + alpha * jp.float32(PICK_Z_LIFT - PICK_Z_START)
        hl = d_post.geom_xpos[ids["hand_l"]]; hr = d_post.geom_xpos[ids["hand_r"]]
        bp = d_post.qpos[36:39]
        x_tgt = jp.where(op_b, x_b0, jp.float32(BOX_NOM_POS[0]))
        box_dz = jp.where(op_b, bp[2] - jp.float32(PICK_Z_START), jp.float32(0.0))
        box_disp = jp.where(op_b, jp.sqrt((bp[0] - x_b0) ** 2 + bp[1] ** 2 + box_dz ** 2 + 1e-12), jp.float32(0.0))
        h_lift = 0.5 * (hl[2] + hr[2]) - h0_z_init

        in_app = (step_t >= app_s) & (step_t < clamp_s)
        in_clamp = (step_t >= clamp_s) & (step_t < lift_s)
        in_lift = (step_t >= lift_s) & (step_t < hold_e)
        in_hold = (step_t >= hold_s) & (step_t < hold_e)
        flank_l = (jp.abs(hl[2] - bp[2]) <= jp.float32(PICK_V5_FLANK_DZ_MAX)) & ((hl[1] - bp[1]) >= jp.float32(PICK_V5_FLANK_DY_MIN)) & (jp.abs(hl[0] - bp[0]) <= jp.float32(PICK_V5_FLANK_DX_MAX))
        flank_r = (jp.abs(hr[2] - bp[2]) <= jp.float32(PICK_V5_FLANK_DZ_MAX)) & ((bp[1] - hr[1]) >= jp.float32(PICK_V5_FLANK_DY_MIN)) & (jp.abs(hr[0] - bp[0]) <= jp.float32(PICK_V5_FLANK_DX_MAX))
        flank_both = flank_l & flank_r
        n_both_dw = jp.where(flank_both, n_both, jp.int32(0)) if v5_any else n_both
        dw_cur = jp.where(in_lift & (n_both_dw >= 10) & (box_dz >= 0.08), env_st["dw_cur"] + 1, jp.where(in_lift, jp.int32(0), env_st["dw_cur"]))
        dw_max = jp.maximum(env_st["dw_max"], dw_cur)
        box_lift_max = jp.maximum(env_st["box_lift_max"], box_dz)
        box_disp_max = jp.maximum(env_st["box_disp_max"], box_disp)
        hand_lift_max = jp.maximum(env_st["hand_lift_max"], h_lift)
        hold_lift_sum = env_st["hold_lift_sum"] + jp.where(in_hold, box_dz, jp.float32(0.0))
        hold_lift_mean = hold_lift_sum / jp.float32(max(1, hold_e - hold_s))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w; dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift_m = jp.sqrt(dx_l * dx_l + dy_l * dy_l)

        if v5_s5:
            on_ungrasped_lift = ci_b & in_lift & (n_both_dw == 0) & (box_dz < jp.float32(0.04))
        else:
            on_ungrasped_lift = (
                (jp.bool_(v3 and (not v4_any)) & ci_b & in_lift & (n_both == 0))
                | (jp.bool_(v5_s2_or_s3) & ci_b & in_lift & (~(jp.bool_(v5_s4) & in_hold)) & (n_both_dw == 0))
            )
        z_hand_ref = jp.where(on_ungrasped_lift, bp[2] + jp.float32(PICK_V2_HAND_Z_OFFSET), z_ref + jp.float32(PICK_V2_HAND_Z_OFFSET if use_qref else 0.0))
        xz_err = 0.5 * (jp.sqrt((hl[0] - x_tgt) ** 2 + (hl[2] - z_hand_ref) ** 2 + 1e-12) + jp.sqrt((hr[0] - x_tgt) ** 2 + (hr[2] - z_hand_ref) ** 2 + 1e-12))
        x_mean_h = 0.5 * (hl[0] + hr[0])
        if use_qref:
            r_xz = 3.5 * jp.exp(-xz_err / 0.085) + 2.5 * (1.0 - jp.clip(xz_err / 0.35, 0.0, 1.0))
            q_sp_raw, q_el_raw = _arm_qref_jax(step_t, la_b)
            q_sp_r = jp.where(on_ungrasped_lift, jp.float32(q_lo_sp), q_sp_raw)
            q_el_r = jp.where(on_ungrasped_lift, jp.float32(q_lo_el), q_el_raw)
            spel_rms = jp.sqrt(
                0.25 * (
                    (d_post.qpos[l_sp_q] - q_sp_r) ** 2 + (d_post.qpos[l_el_q] - q_el_r) ** 2
                    + (d_post.qpos[r_sp_q] - q_sp_r) ** 2 + (d_post.qpos[r_el_q] - q_el_r) ** 2
                ) + 1e-12
            )
            qref_scale = 6.0 if v4_any else (7.5 if v3 else 5.0)
            r_qref = jp.where(la_b & (step_t >= app_s), jp.float32(qref_scale) * jp.exp(-spel_rms / 0.35), jp.float32(0.0))
            x_align = jp.exp(-jp.maximum(0.0, (x_tgt - (0.035 if v4_any else 0.030)) - x_mean_h) / 0.045)
            p_back = jp.where(la_b & (in_clamp | in_lift), -4.5 * jp.clip(((x_tgt - 0.040) - x_mean_h) / 0.12, 0.0, 1.0), jp.float32(0.0)) if (v3 and not v4_any) else jp.float32(0.0)
        else:
            r_xz = 3.0 * jp.exp(-xz_err / 0.040) + 1.2 * (1.0 - jp.clip(xz_err / 0.18, 0.0, 1.0))
            r_qref = jp.float32(0.0)
            x_align = jp.float32(1.0)
            p_back = jp.float32(0.0)
        if v5_any:
            sr_raw, sy_raw = _srsy_ref_v5_jax(step_t, ci_b, la_b)
            sr_r = jp.where(jp.bool_(v5_s2_or_s3) & on_ungrasped_lift, jp.float32(PICK_V5_SR_ON_LO), sr_raw)
            sy_r = jp.where(jp.bool_(v5_s2_or_s3) & on_ungrasped_lift, jp.float32(PICK_V5_SY_ON_LO), sy_raw)
            sr_rms = jp.sqrt(0.5 * ((d_post.qpos[l_sr_q] - sr_r) ** 2 + (d_post.qpos[r_sr_q] + sr_r) ** 2) + 1e-12)
            sy_rms = jp.sqrt(0.5 * ((d_post.qpos[l_sy_q] - sy_r) ** 2 + (d_post.qpos[r_sy_q] + sy_r) ** 2) + 1e-12)
            wrist_rms = jp.sqrt(
                (
                    d_post.qpos[l_wr_q] ** 2 + d_post.qpos[l_wp_q] ** 2 + d_post.qpos[l_wy_q] ** 2
                    + d_post.qpos[r_wr_q] ** 2 + d_post.qpos[r_wp_q] ** 2 + d_post.qpos[r_wy_q] ** 2
                ) / 6.0 + 1e-12
            )
            r_sy0 = jp.where(la_b & (step_t >= app_s), jp.float32(2.0) * jp.exp(-sy_rms / 0.18), jp.float32(0.0))
            r_w0 = jp.where(la_b & (step_t >= app_s), jp.float32(1.2) * jp.exp(-wrist_rms / 0.20), jp.float32(0.0))
        elif v4_any:
            sr_r = _sr_ref_jax(step_t, ci_b, la_b)
            sy_rms = jp.sqrt(0.5 * (d_post.qpos[l_sy_q] ** 2 + d_post.qpos[r_sy_q] ** 2) + 1e-12)
            sr_rms = jp.sqrt(0.5 * ((d_post.qpos[l_sr_q] - sr_r) ** 2 + (d_post.qpos[r_sr_q] + sr_r) ** 2) + 1e-12)
            r_sy0 = jp.where(la_b & (step_t >= app_s), jp.float32(1.5) * jp.exp(-sy_rms / 0.22), jp.float32(0.0))
            r_w0 = jp.float32(0.0)
        else:
            sr_rms = jp.float32(0.0); r_sy0 = jp.float32(0.0); r_w0 = jp.float32(0.0)
        if v5_any:
            z_h_err = 0.5 * (jp.abs(hl[2] - z_hand_ref) + jp.abs(hr[2] - z_hand_ref))
            h_dz_m = 0.5 * (hl[2] + hr[2]) - jp.float32(PICK_Z_START)
            r_z_hand = jp.where((~ci_b) & la_b & in_lift, 4.5 * jp.exp(-z_h_err / 0.055) + 3.5 * jp.clip(h_dz_m / 0.14, 0.0, 1.15) * alpha, jp.float32(0.0))
            r_x_keep = jp.where(la_b & (in_clamp | in_lift), 2.5 * jp.exp(-jp.maximum(0.0, (x_tgt - 0.015) - x_mean_h) / 0.035), jp.float32(0.0))
        elif v4_s2:
            z_h_err = 0.5 * (jp.abs(hl[2] - z_hand_ref) + jp.abs(hr[2] - z_hand_ref))
            h_dz_m = 0.5 * (hl[2] + hr[2]) - jp.float32(PICK_Z_START)
            r_z_hand = jp.where(la_b & in_lift, 4.5 * jp.exp(-z_h_err / 0.055) + 3.5 * jp.clip(h_dz_m / 0.14, 0.0, 1.15) * alpha, jp.float32(0.0))
            r_x_keep = jp.where(la_b & (in_clamp | in_lift), 2.5 * jp.exp(-jp.maximum(0.0, (x_tgt - 0.015) - x_mean_h) / 0.035), jp.float32(0.0))
        else:
            r_z_hand = jp.float32(0.0); r_x_keep = jp.float32(0.0)
        r_sym_z = 1.5 * jp.exp(-jp.abs(hl[2] - hr[2]) / 0.025)
        gap_yL = hl[1] - (bp[1] + PICK_CLAMP_Y_MAG)
        gap_yR = (-hr[1]) - ((-bp[1]) + PICK_CLAMP_Y_MAG)
        f_max_both = jp.maximum(fl_max, fr_max)
        hand_fmax = jp.maximum(env_st["hand_fmax"], f_max_both)
        f_min_both = jp.minimum(fl_min, fr_min)
        all_b = (n_both >= 10).astype(jp.float32); any_b = (n_both > 0).astype(jp.float32)
        max_hz = jp.maximum(hl[2], hr[2])
        p_toplid = (-8.0 * jp.clip((max_hz - (bp[2] + jp.float32(PICK_V5_FLANK_DZ_MAX))) / 0.040, 0.0, 1.5) * (f_max_both >= 0.5).astype(jp.float32)) if v5_any else jp.float32(0.0)

        a_app = jp.clip((step_t.astype(jp.float32) - float(app_s)) / float(clamp_s - app_s), 0.0, 1.0)
        g_ref = (0.055 if (v3 or v4_any) else (0.060 if v2 else 0.055)) * (1.0 - a_app) + (0.025 if v4_any else (0.010 if v3 else (0.012 if v2 else 0.008))) * a_app
        r_sr_app = (2.0 * jp.exp(-sr_rms / 0.16)) if v4_any else jp.float32(0.0)
        r_on_app = (
            r_xz + r_qref + r_sy0 + r_w0 + r_sr_app + p_toplid + 1.5 * jp.exp(-jp.abs(gap_yL - g_ref) / 0.030) + 1.5 * jp.exp(-jp.abs(gap_yR - g_ref) / 0.030)
            - 2.0 * jp.maximum(0.0, f_max_both - 14.0) / 10.0
            - (2.5 * jp.clip(box_disp / 0.05, 0.0, 1.0) if (v3 or v4_any) else 4.0 * jp.clip(box_disp / 0.04, 0.0, 1.0))
        )
        if v5_any:
            sq_yL = jp.maximum(0.0, hl[1] - (bp[1] + jp.float32(PICK_V5_SQUEEZE_Y_MAG)))
            sq_yR = jp.maximum(0.0, (-hr[1]) - ((-bp[1]) + jp.float32(PICK_V5_SQUEEZE_Y_MAG)))
            lin_y = (1.0 - jp.clip(sq_yL / 0.15, 0.0, 1.0)) + (1.0 - jp.clip(sq_yR / 0.15, 0.0, 1.0))
            exp_y = jp.exp(-sq_yL / 0.025) + jp.exp(-sq_yR / 0.025)
            fl_eff = jp.where(flank_l, fl_mean, jp.float32(0.0))
            fr_eff = jp.where(flank_r, fr_mean, jp.float32(0.0))
            f_min_eff = jp.where(flank_both, f_min_both, jp.float32(0.0))
            nb_eff = n_both_dw
            all_bv5 = (nb_eff >= 10).astype(jp.float32)
            any_bv5 = (nb_eff > 0).astype(jp.float32)
            box_ok = (jp.abs(bp[1]) < (0.045 if v5_s2_or_s3 else 0.025)).astype(jp.float32)
            w_1h_cl = 1.5 if v5_s2_or_s3 else 0.7
            w_1h_li = 1.3 if v5_s2_or_s3 else 0.6
            w_bxy_v5 = 4.5 if v5_s2_or_s3 else 12.0
            tgt_f_v5 = PICK_V5_S3_TARGET_CLAMP_N if v5_s3_or_s4 else (PICK_V5_S2_TARGET_CLAMP_N if v5_s2 else PICK_V5_TARGET_CLAMP_N)
            w_zbox_v5 = 9.0 if v5_s3_or_s4 else 8.5
            tau_zbox_v5 = 0.075 if v5_s3_or_s4 else 0.055
            w_bdz_v5 = 24.0 if v5_s3_or_s4 else 18.0
            box_xy_err = jp.sqrt((bp[0] - x_tgt) ** 2 + bp[1] ** 2 + 1e-12)
            h_sym = jp.abs(hl[0] - hr[0]) + jp.abs((hl[1] - bp[1]) + (hr[1] - bp[1])) + jp.abs(hl[2] - hr[2])
            r_sym_3d = (2.5 if v5_s4_or_s5 else 2.0) * jp.exp(-h_sym / 0.045)
            r_f_sym = 2.0 * jp.exp(-jp.abs(fl_eff - fr_eff) / 3.5) * all_bv5
            z_flank_prox = jp.exp(-jp.maximum(0.0, max_hz - (bp[2] + jp.float32(0.050))) / 0.035) if v5_s5 else jp.float32(1.0)
            late_u1 = jp.clip((step_t.astype(jp.float32) - jp.float32(38.0)) / 20.0, 0.0, 1.0)
            late_u2 = jp.clip((step_t.astype(jp.float32) - jp.float32(58.0)) / 28.0, 0.0, 1.0)
            p_late_clamp = (-(6.0 * late_u1 + 4.0 * late_u2) * (1.0 - any_bv5)) if v5_s5 else jp.float32(0.0)
            p_prelift = (
                -8.0 * jp.clip((max_hz - (bp[2] + 0.040)) / 0.050, 0.0, 1.0) * (1.0 - any_bv5)
                if v5_s5 else -4.0 * jp.clip((max_hz - (bp[2] + 0.040)) / 0.050, 0.0, 1.0)
            )
            p_prelift_li = (-8.0 * jp.clip((max_hz - (bp[2] + 0.040)) / 0.050, 0.0, 1.0) * (1.0 - any_bv5)) if v5_s5 else jp.float32(0.0)
            r_on_clamp = (
                r_xz + r_qref + r_sy0 + r_w0 + r_sym_z + r_sym_3d + r_x_keep + p_toplid + p_prelift + p_late_clamp
                + x_align * (2.5 * jp.exp(-sr_rms / 0.14) + z_flank_prox * (2.2 * lin_y + 2.0 * exp_y))
                + (w_1h_cl * jp.clip(fl_eff / 4.0, 0.0, 1.0) + w_1h_cl * jp.clip(fr_eff / 4.0, 0.0, 1.0)) * box_ok
                + 5.0 * jp.clip(f_min_eff / 4.0, 0.0, 1.0) + r_f_sym
                + 3.8 * (nb_eff.astype(jp.float32) / 10.0) + 4.0 * all_bv5
                + 2.2 * jp.exp(-((0.5 * (fl_eff + fr_eff) - tgt_f_v5) / 4.5) ** 2) * any_bv5
                - w_bxy_v5 * box_xy_err
            )
            z_box_err = jp.abs(bp[2] - z_ref)
            lifted = (box_dz >= 0.08).astype(jp.float32)
            mid_lifted = (box_dz >= 0.04).astype(jp.float32) if v5_s3_or_s4 else jp.float32(0.0)
            r_hold_v5s4 = jp.where(in_hold, 6.0 * lifted * all_bv5 - 6.0 * (1.0 - lifted), jp.float32(0.0)) if v5_s4_or_s5 else jp.float32(0.0)
            p_late_lift_s7 = (-6.0 * jp.clip((step_t.astype(jp.float32) - 70.0) / 16.0, 0.0, 1.0) * (1.0 - lifted)) if is_s7 else jp.float32(0.0)
            p_still_s7 = jp.where(in_hold, -(1.5 * box_linvel_sq + 0.35 * box_angvel_sq) * lifted, jp.float32(0.0)) if is_s7 else jp.float32(0.0)
            w_mid_li = 3.5 if v5_s5 else 3.0
            w_lift_li = 7.0 if v5_s5 else 4.5
            w_dw_li = 0.45 if v5_s5 else 0.42
            dw_cap_li = 48.0 if v5_s5 else 44.0
            r_on_lift = (
                r_xz + 0.90 * r_qref + r_sy0 + r_w0 + r_sym_z + r_sym_3d + r_x_keep + p_toplid + p_prelift_li + p_late_clamp + p_late_lift_s7 + p_still_s7
                + x_align * (2.2 * jp.exp(-sr_rms / 0.14) + z_flank_prox * (1.8 * lin_y + 1.5 * exp_y))
                + (w_1h_li * jp.clip(fl_eff / 4.0, 0.0, 1.0) + w_1h_li * jp.clip(fr_eff / 4.0, 0.0, 1.0)) * box_ok
                + 5.0 * jp.clip(f_min_eff / 4.0, 0.0, 1.0) + r_f_sym
                + w_zbox_v5 * jp.exp(-z_box_err / tau_zbox_v5) * any_bv5
                + w_bdz_v5 * jp.clip(box_dz / 0.13, 0.0, 1.2) * any_bv5
                + w_mid_li * mid_lifted * all_bv5
                + w_lift_li * lifted * all_bv5
                + r_hold_v5s4
                + 3.8 * (nb_eff.astype(jp.float32) / 10.0) + 4.5 * all_bv5
                + 2.4 * jp.exp(-((0.5 * (fl_eff + fr_eff) - tgt_f_v5) / 5.0) ** 2) * any_bv5
                + w_dw_li * jp.minimum(dw_cur.astype(jp.float32), dw_cap_li) * all_bv5 * lifted
                - w_bxy_v5 * box_xy_err
            )
        elif v4_s2:
            lin_y = (1.0 - jp.clip(jp.maximum(0.0, gap_yL) / 0.14, 0.0, 1.0)) + (1.0 - jp.clip(jp.maximum(0.0, gap_yR) / 0.14, 0.0, 1.0))
            exp_y = jp.exp(-jp.maximum(0.0, gap_yL) / 0.025) + jp.exp(-jp.maximum(0.0, gap_yR) / 0.025)
            box_ok = (jp.abs(bp[1]) < 0.025).astype(jp.float32)
            box_xy_err = jp.sqrt((bp[0] - x_tgt) ** 2 + bp[1] ** 2 + 1e-12)
            r_f_sym = 1.5 * jp.exp(-jp.abs(fl_mean - fr_mean) / 3.5) * all_b
            r_on_clamp = (
                r_xz + r_qref + r_sy0 + r_sym_z + r_x_keep
                + x_align * (2.5 * jp.exp(-sr_rms / 0.14) + 2.0 * lin_y + 1.8 * exp_y)
                + (0.6 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 0.6 * jp.clip(fr_mean / 4.0, 0.0, 1.0)) * box_ok
                + 4.5 * jp.clip(f_min_both / 4.0, 0.0, 1.0) + r_f_sym
                + 3.5 * (n_both.astype(jp.float32) / 10.0) + 3.5 * all_b
                + 2.0 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
                - 12.0 * box_xy_err
            )
            z_box_err = jp.abs(bp[2] - z_ref)
            lifted = (box_dz >= 0.08).astype(jp.float32)
            r_on_lift = (
                r_xz + 0.85 * r_qref + r_sy0 + r_sym_z + r_z_hand + r_x_keep
                + x_align * (2.0 * jp.exp(-sr_rms / 0.14) + 1.5 * lin_y + 1.2 * exp_y)
                + (0.5 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 0.5 * jp.clip(fr_mean / 4.0, 0.0, 1.0)) * box_ok
                + 4.5 * jp.clip(f_min_both / 4.0, 0.0, 1.0) + r_f_sym
                + 7.5 * jp.exp(-z_box_err / 0.055) * any_b
                + 16.0 * jp.clip(box_dz / 0.13, 0.0, 1.2) * any_b
                + 4.0 * lifted * all_b
                + 3.5 * (n_both.astype(jp.float32) / 10.0) + 4.5 * all_b
                + 2.2 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                + 0.40 * jp.minimum(dw_cur.astype(jp.float32), 44.0) * all_b * lifted
                - 12.0 * box_xy_err
            )
        elif v4:
            lin_y = (1.0 - jp.clip(jp.maximum(0.0, gap_yL) / 0.14, 0.0, 1.0)) + (1.0 - jp.clip(jp.maximum(0.0, gap_yR) / 0.14, 0.0, 1.0))
            exp_y = jp.exp(-jp.maximum(0.0, gap_yL) / 0.025) + jp.exp(-jp.maximum(0.0, gap_yR) / 0.025)
            box_ok = (jp.abs(bp[1]) < 0.045).astype(jp.float32)
            box_xy_err = jp.sqrt((bp[0] - x_tgt) ** 2 + bp[1] ** 2 + 1e-12)
            r_on_clamp = (
                r_xz + r_qref + r_sy0 + r_sym_z
                + x_align * (2.5 * jp.exp(-sr_rms / 0.14) + 2.0 * lin_y + 1.8 * exp_y)
                + (1.8 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 1.8 * jp.clip(fr_mean / 4.0, 0.0, 1.0)) * box_ok
                + 4.0 * jp.clip(f_min_both / 3.5, 0.0, 1.0)
                + 3.5 * (n_both.astype(jp.float32) / 10.0) + 3.5 * all_b
                + 2.0 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
                - 2.5 * box_xy_err
            )
            z_box_err = jp.abs(bp[2] - z_ref)
            lifted = (box_dz >= 0.08).astype(jp.float32)
            r_on_lift = (
                r_xz + 0.65 * r_qref + r_sy0 + r_sym_z
                + x_align * (2.0 * jp.exp(-sr_rms / 0.14) + 1.5 * lin_y + 1.2 * exp_y)
                + (1.5 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 1.5 * jp.clip(fr_mean / 4.0, 0.0, 1.0)) * box_ok
                + 4.0 * jp.clip(f_min_both / 3.5, 0.0, 1.0)
                + 6.0 * jp.exp(-z_box_err / 0.060) * any_b
                + 10.0 * jp.clip(box_dz / 0.14, 0.0, 1.2) * any_b
                + 3.5 * (n_both.astype(jp.float32) / 10.0) + 4.0 * all_b
                + 2.2 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                + 0.35 * jp.minimum(dw_cur.astype(jp.float32), 44.0) * all_b * lifted
                - 3.0 * box_xy_err
            )
        elif v3:
            r_on_clamp = (
                r_xz + r_qref + r_sym_z + p_back
                + x_align * (1.8 * jp.exp(-jp.maximum(0.0, gap_yL) / 0.025) + 1.8 * jp.exp(-jp.maximum(0.0, gap_yR) / 0.025))
                + 1.8 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 1.8 * jp.clip(fr_mean / 4.0, 0.0, 1.0)
                + 3.5 * jp.clip(f_min_both / 3.5, 0.0, 1.0)
                + 3.0 * (n_both.astype(jp.float32) / 10.0) + 3.0 * all_b
                + 1.8 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
            )
            z_box_err = jp.abs(bp[2] - z_ref)
            lifted = (box_dz >= 0.08).astype(jp.float32)
            r_on_lift = (
                r_xz + 0.55 * r_qref + r_sym_z + p_back
                + x_align * (1.2 * jp.exp(-jp.maximum(0.0, gap_yL) / 0.025) + 1.2 * jp.exp(-jp.maximum(0.0, gap_yR) / 0.025))
                + 1.5 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 1.5 * jp.clip(fr_mean / 4.0, 0.0, 1.0)
                + 3.5 * jp.clip(f_min_both / 3.5, 0.0, 1.0)
                + 5.5 * jp.exp(-z_box_err / 0.060)
                + 9.0 * jp.clip(box_dz / 0.14, 0.0, 1.2) * any_b
                + 3.0 * (n_both.astype(jp.float32) / 10.0) + 3.5 * all_b
                + 2.0 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                + 0.32 * jp.minimum(dw_cur.astype(jp.float32), 44.0) * all_b * lifted
                - 3.0 * jp.sqrt((bp[0] - x_tgt) ** 2 + bp[1] ** 2 + 1e-12)
            )
        else:
            r_on_clamp = (
                r_xz + r_qref + r_sym_z
                + x_align * ((1.5 if v2 else 1.2) * jp.exp(-jp.maximum(0.0, gap_yL) / (0.025 if v2 else 0.020)) + (1.5 if v2 else 1.2) * jp.exp(-jp.maximum(0.0, gap_yR) / (0.025 if v2 else 0.020)))
                + 1.5 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 1.5 * jp.clip(fr_mean / 4.0, 0.0, 1.0)
                + 3.0 * jp.clip(f_min_both / 3.5, 0.0, 1.0)
                + 3.0 * (n_both.astype(jp.float32) / 10.0) + 2.5 * all_b
                + 1.5 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 4.5) ** 2) * any_b
            )
            z_box_err = jp.abs(bp[2] - z_ref)
            lifted = (box_dz >= 0.08).astype(jp.float32)
            r_on_lift = (
                r_xz + 0.5 * r_qref + r_sym_z
                + x_align * (1.0 * jp.exp(-jp.maximum(0.0, gap_yL) / 0.025) + 1.0 * jp.exp(-jp.maximum(0.0, gap_yR) / 0.025))
                + 1.0 * jp.clip(fl_mean / 4.0, 0.0, 1.0) + 1.0 * jp.clip(fr_mean / 4.0, 0.0, 1.0)
                + 3.0 * jp.clip(f_min_both / 3.5, 0.0, 1.0)
                + (5.0 if v2 else 4.5) * jp.exp(-z_box_err / 0.060)
                + (7.5 if v2 else 6.0) * jp.clip(box_dz / 0.14, 0.0, 1.2) * any_b
                + 2.5 * (n_both.astype(jp.float32) / 10.0) + 3.0 * all_b
                + 2.0 * jp.exp(-((0.5 * (fl_mean + fr_mean) - PICK_TARGET_CLAMP_N) / 5.0) ** 2) * any_b
                + (0.30 if v2 else 0.28) * jp.minimum(dw_cur.astype(jp.float32), 44.0) * all_b * lifted
                - 3.0 * jp.sqrt((bp[0] - x_tgt) ** 2 + bp[1] ** 2 + 1e-12)
            )
        r_on_idle = 0.8 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03))
        r_on = jp.where(in_app, r_on_app, jp.where(in_clamp, r_on_clamp, jp.where(in_lift, r_on_lift, r_on_idle)))

        if v4_any:
            r_off_act = (
                r_xz + r_qref + r_sy0 + r_w0 + r_z_hand + r_x_keep + 2.0 * jp.exp(-sr_rms / 0.14)
                + 1.8 * jp.exp(-jp.abs(gap_yL - PICK_OFF_HOVER_GAP_M) / 0.025)
                + 1.8 * jp.exp(-jp.abs(gap_yR - PICK_OFF_HOVER_GAP_M) / 0.025)
                + 0.8 * jp.clip(jp.minimum(gap_yL, gap_yR) / 0.035, 0.0, 1.0)
                - 4.0 * (f_max_both >= 0.2).astype(jp.float32) - 8.0 * (f_max_both >= 1.0).astype(jp.float32)
                - 12.0 * jp.clip(box_disp / 0.02, 0.0, 1.0)
            )
        elif v3:
            r_off_act = (
                r_xz + r_qref + p_back + 1.8 * jp.exp(-jp.abs(gap_yL - PICK_OFF_HOVER_GAP_M) / 0.025)
                + 1.8 * jp.exp(-jp.abs(gap_yR - PICK_OFF_HOVER_GAP_M) / 0.025)
                + 0.8 * jp.clip(jp.minimum(gap_yL, gap_yR) / 0.035, 0.0, 1.0)
                - 4.0 * (f_max_both >= 0.2).astype(jp.float32) - 8.0 * (f_max_both >= 1.0).astype(jp.float32)
                - 10.0 * jp.clip(box_disp / 0.02, 0.0, 1.0)
            )
        else:
            r_off_act = (
                r_xz + r_qref + 1.6 * jp.exp(-jp.abs(gap_yL - PICK_OFF_HOVER_GAP_M) / 0.025)
                + 1.6 * jp.exp(-jp.abs(gap_yR - PICK_OFF_HOVER_GAP_M) / 0.025)
                + 0.8 * jp.clip(jp.minimum(gap_yL, gap_yR) / 0.035, 0.0, 1.0)
                - 5.0 * (f_max_both >= 0.2).astype(jp.float32) - 10.0 * (f_max_both >= 1.0).astype(jp.float32)
                - 20.0 * jp.clip(box_disp / 0.02, 0.0, 1.0)
            )
        r_off_pre = 1.0 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.03 * 0.03)) - 8.0 * (f_max_both >= 0.5).astype(jp.float32)
        r_off = jp.where(step_t >= app_s, r_off_act, r_off_pre)

        y_err_no = 0.5 * (jp.abs(hl[1] - (PICK_CLAMP_Y_MAG + PICK_OFF_HOVER_GAP_M)) + jp.abs(hr[1] + (PICK_CLAMP_Y_MAG + PICK_OFF_HOVER_GAP_M)))
        r_sr_no = (2.0 * jp.exp(-sr_rms / 0.14)) if v4_any else jp.float32(0.0)
        r_no_obj = jp.where(step_t >= app_s, r_xz + r_qref + r_sy0 + r_w0 + r_sr_no + r_z_hand + r_x_keep + p_back + 1.5 * jp.exp(-y_err_no / 0.035), r_on_idle)
        r_stance = 1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - jp.float32(2.0 if v4_s2_or_v5 else 0.2) * jp.mean(delta_q * delta_q)
        r_task = jp.where(~la_b, r_stance, jp.where(~op_b, r_no_obj, jp.where(ci_b, r_on, r_off)))

        tilt_pen_base = (3.0 * jp.maximum(0.0, tilt_max - 2.5) / 4.0) if v4_s2_or_v5 else (2.0 * jp.maximum(0.0, tilt_max - 6.0) / 5.0)
        if v5_s5:
            tilt_pen_j = jp.where(ci_b & la_b & (in_clamp | in_lift), 1.5 * jp.maximum(0.0, tilt_max - 10.0) / 6.0, tilt_pen_base)
        else:
            tilt_pen_j = tilt_pen_base
        waist_pen_j = (0.6 * jp.sum(delta_q[12:15] * delta_q[12:15])) if v4_s2_or_v5 else jp.float32(0.0)
        if v5_any:
            arm_mirror_msq = (
                (d_post.qpos[l_sp_q] - d_post.qpos[r_sp_q]) ** 2
                + (d_post.qpos[l_sr_q] + d_post.qpos[r_sr_q]) ** 2
                + (d_post.qpos[l_sy_q] + d_post.qpos[r_sy_q]) ** 2
                + (d_post.qpos[l_el_q] - d_post.qpos[r_el_q]) ** 2
                + (d_post.qpos[l_wr_q] + d_post.qpos[r_wr_q]) ** 2
                + (d_post.qpos[l_wp_q] - d_post.qpos[r_wp_q]) ** 2
                + (d_post.qpos[l_wy_q] + d_post.qpos[r_wy_q]) ** 2
            ) / 7.0
            mirror_pen_j = jp.where(la_b & (step_t >= app_s), (2.5 if v5_s4_or_s5 else 1.5) * arm_mirror_msq, jp.float32(0.0))
        else:
            mirror_pen_j = jp.float32(0.0)
        ddq_diff = delta_q - env_st["prev_dq"]
        arm_ddq_msq = jp.mean(ddq_diff[15:29] ** 2)
        arm_ddq_sum = env_st["arm_ddq_sum"] + jp.where(step_t >= app_s, arm_ddq_msq, jp.float32(0.0))
        arm_qv_hold_sum = env_st["arm_qv_hold_sum"] + jp.where(in_hold, arm_qvel_msq, jp.float32(0.0))
        arm_dq_rms = jp.sqrt(arm_ddq_sum / jp.float32(max(1, HORIZON - app_s)) + 1e-12)
        arm_qvel_hold_rms = jp.sqrt(arm_qv_hold_sum / jp.float32(max(1, hold_e - hold_s)) + 1e-12)
        if is_s7:
            ddq_pen_j = jp.float32(0.025) * jp.sum(ddq_diff[:15] ** 2) + jp.float32(8.0) * jp.sum(ddq_diff[15:29] ** 2)
            lifted_s7 = (ci_b & (box_dz >= 0.08)).astype(jp.float32)
            arm_qvel_w_j = jp.where(ci_b & in_hold & (lifted_s7 > 0.5), jp.float32(0.65), jp.where(la_b & (in_clamp | in_lift), jp.float32(0.30), jp.float32(0.0)))
            arm_qvel_pen_j = arm_qvel_w_j * arm_qvel_msq
        else:
            ddq_pen_j = jp.float32(0.025 if (v3 or v4_any) else 0.035) * jp.sum(ddq_diff ** 2)
            arm_qvel_pen_j = jp.float32(0.0)
        r_stab = (
            1.2 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
            + 0.8 * jp.exp(-((tilt_max / 10.0) ** 2))
            + 0.3 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.4 * (sup_min >= 2).astype(jp.float32) - jp.float32(8.0 if v4_s2_or_v5 else 1.5) * slip_rmse
            - tilt_pen_j - waist_pen_j - mirror_pen_j
            - 2.5 * jp.maximum(0.0, drift_m - 0.045) / 0.05
            - ddq_pen_j - arm_qvel_pen_j
            - jp.float32(0.002 if (v3 or v4_any) else 0.004) * jp.sum(delta_q * delta_q)
        )
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0)
        if v5_s5:
            f_mean_both = jp.maximum(fl_mean, fr_mean)
            f_pen_j = (
                2.5 * jp.maximum(0.0, f_mean_both - 17.5) / 5.0
                + 4.5 * jp.maximum(0.0, f_max_both - 21.5) / 3.5
                + 16.0 * jp.maximum(0.0, f_max_both - 24.5) / 2.5
                + 42.0 * jp.maximum(0.0, f_max_both - 26.5) / 2.0
            )
        elif v5_s4:
            f_mean_both = jp.maximum(fl_mean, fr_mean)
            f_pen_j = (
                2.5 * jp.maximum(0.0, f_mean_both - 17.5) / 5.0
                + 4.5 * jp.maximum(0.0, f_max_both - 21.5) / 3.5
                + 10.0 * jp.maximum(0.0, f_max_both - 25.0) / 3.0
            )
        elif v5_s3:
            f_mean_both = jp.maximum(fl_mean, fr_mean)
            f_pen_j = (
                2.5 * jp.maximum(0.0, f_mean_both - 17.5) / 5.0
                + 3.5 * jp.maximum(0.0, f_max_both - 22.5) / 4.0
                + 7.5 * jp.maximum(0.0, f_max_both - 26.5) / 3.0
            )
        elif v5_s2:
            f_mean_both = jp.maximum(fl_mean, fr_mean)
            f_pen_j = (
                2.5 * jp.maximum(0.0, f_mean_both - 18.0) / 5.0
                + 3.0 * jp.maximum(0.0, f_max_both - 24.0) / 4.0
                + 6.0 * jp.maximum(0.0, f_max_both - 28.0) / 4.0
            )
        elif v5:
            f_pen_j = 4.0 * jp.maximum(0.0, f_max_both - 17.0) / 4.0 + 10.0 * jp.maximum(0.0, f_max_both - 22.0) / 3.5
        elif v4_s2:
            f_pen_j = 4.0 * jp.maximum(0.0, f_max_both - 16.0) / 4.0 + 10.0 * jp.maximum(0.0, f_max_both - 21.0) / 3.5
        else:
            f_pen_j = 2.5 * jp.maximum(0.0, f_max_both - 20.0) / 8.0 + 5.0 * jp.maximum(0.0, f_max_both - 26.0) / 6.0
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32) - 8.0 * (sf_max >= 0.5).astype(jp.float32)
            - f_pen_j
            - 12.0 * hard_fail.astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32) - 6.0 * (fex_max > 0.05).astype(jp.float32)
        )
        rew = jp.where(all_fin, r_task + r_stab + r_safe, jp.float32(-50.0))

        next_t = step_t + 1
        truncated = (next_t >= HORIZON) & (~hard_fail)
        ph_next = jp.fmod(env_st["phase"] + jp.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + jp.float32(np.pi), jp.float32(2.0 * np.pi)) - jp.float32(np.pi)
        cached_c = (fl_s[-1], fr_s[-1], unw_s[-1], sf_s[-1], ffl_s[-1], ffr_s[-1])
        obs103_n, a_obs_n, c_obs_n = _build_obs(d_post, env_st["ci"], env_st["la"], env_st["op"], x_b0, next_t, ph_next, effective, cached_c=cached_c)
        nxt = dict(
            data=d_post, mode_id=env_st["mode_id"], ci=env_st["ci"], la=env_st["la"], op=env_st["op"],
            box_x_init=x_b0, step_t=next_t, phase=ph_next, history=effective, prev_dq=delta_q,
            dw_cur=dw_cur, dw_max=dw_max, box_lift_max=box_lift_max, box_disp_max=box_disp_max, hand_lift_max=hand_lift_max,
            hold_lift_sum=hold_lift_sum, hand_fmax=hand_fmax, arm_ddq_sum=arm_ddq_sum, arm_qv_hold_sum=arm_qv_hold_sum,
            obs_103=obs103_n, actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        info = dict(
            reward=rew, terminated=hard_fail.astype(jp.float32), truncated=truncated.astype(jp.float32),
            dw_max=dw_max.astype(jp.float32), box_lift_max=box_lift_max, box_disp_max=box_disp_max,
            hand_lift_max=hand_lift_max, hold_lift_mean=hold_lift_mean, hand_fmax=hand_fmax,
            arm_dq_rms=arm_dq_rms, arm_qvel_hold_rms=arm_qvel_hold_rms,
            on_clamped=(n_both_dw > 0).astype(jp.float32),
            on_l_touch=((fl_max >= 2.0) & (flank_l if v5_any else True)).astype(jp.float32),
            on_r_touch=((fr_max >= 2.0) & (flank_r if v5_any else True)).astype(jp.float32),
            off_fp=((~ci_b) & (f_max_both >= 1.0)).astype(jp.float32),
            over_cap=(f_max_both > jp.float32(PICK_GUARD["hand_force_cap_N"])).astype(jp.float32),
            tilt_max=tilt_max, all_fin=all_fin.astype(jp.float32),
        )
        return nxt, info

    reset_batch = jax.jit(jax.vmap(reset_single, in_axes=(0, 0, 0, 0, 0)))
    step_batch = jax.jit(jax.vmap(step_single, in_axes=(0, 0)))

    def make_collector(horizon):
        @jax.jit
        def collect(params, init_st, rng):
            def body(carry, _):
                st, key = carry
                key, k_act = jax.random.split(key)
                mu, ls = jax.vmap(actor_dist, in_axes=(None, 0))(params["policy"], st["actor_obs"])
                std = jp.exp(ls)
                z = mu + std * jax.random.normal(k_act, mu.shape)
                lp = jp.sum(-0.5 * (((z - mu) / std) ** 2 + 2.0 * ls + math.log(2.0 * math.pi)), axis=-1)
                val = jax.vmap(critic_val, in_axes=(None, 0))(params["value"], st["critic_obs"])
                nxt_raw, info = step_batch(st, z)
                done = (info["terminated"] > 0.5) | (info["truncated"] > 0.5)
                nxt = jax.tree_util.tree_map(lambda a, b: jp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), init_st, nxt_raw)
                return (nxt, key), dict(
                    actor_obs=st["actor_obs"], critic_obs=st["critic_obs"], z=z, old_lp=lp, value=val,
                    reward=info["reward"], terminated=info["terminated"], truncated=info["truncated"],
                    dw_max=info["dw_max"], box_lift_max=info["box_lift_max"], box_disp_max=info["box_disp_max"],
                    hand_lift_max=info["hand_lift_max"], hold_lift_mean=info["hold_lift_mean"], hand_fmax=info["hand_fmax"],
                    arm_dq_rms=info["arm_dq_rms"], arm_qvel_hold_rms=info["arm_qvel_hold_rms"], on_clamped=info["on_clamped"],
                    on_l_touch=info["on_l_touch"], on_r_touch=info["on_r_touch"],
                    off_fp=info["off_fp"], over_cap=info["over_cap"],
                    tilt_max=info["tilt_max"], all_fin=info["all_fin"],
                )
            (fin_st, _), traj = jax.lax.scan(body, (init_st, rng), None, length=horizon)
            boot_v = jax.vmap(critic_val, in_axes=(None, 0))(params["value"], fin_st["critic_obs"])
            return fin_st, traj, boot_v
        return collect

    @jax.jit
    def compute_gae(rewards, values, boot_v, terminated, truncated):
        scaled_r = rewards * jp.float32(PICK_REWARD_SCALE)
        nv_all = jp.concatenate([values[1:], boot_v[None, :]], axis=0)
        def scan_fn(gae, xs):
            r, v, nv, tm, tr = xs
            non_done = (1.0 - tm) * (1.0 - tr)
            delta = r + 0.99 * nv * non_done - v
            gae = delta + 0.99 * 0.95 * non_done * gae
            return gae, gae
        _, adv = jax.lax.scan(scan_fn, jp.zeros_like(boot_v), (scaled_r, values, nv_all, terminated, truncated), reverse=True)
        return adv + values, adv

    tx_actor = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam())
    tx_critic = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

    @jax.jit
    def grad_step(pol_p, val_p, batch):
        adv_n = (batch["adv"] - jp.mean(batch["adv"])) / (jp.std(batch["adv"]) + 1e-8)
        def a_loss_fn(pp):
            mu, ls = jax.vmap(actor_dist, in_axes=(None, 0))(pp, batch["actor_obs"])
            std = jp.exp(ls)
            lp = jp.sum(-0.5 * (((batch["z"] - mu) / std) ** 2 + 2.0 * ls + math.log(2.0 * math.pi)), axis=-1)
            lr = jp.clip(lp - batch["old_lp"], -20.0, 20.0)
            rat = jp.exp(lr)
            pl = -jp.mean(jp.minimum(rat * adv_n, jp.clip(rat, 0.8, 1.2) * adv_n))
            ent = jp.mean(jp.sum(ls + 0.5 * (1.0 + math.log(2.0 * math.pi)), axis=-1))
            kl = jp.mean(jp.expm1(lr) - lr)
            return pl - 5e-4 * ent, dict(policy_loss=pl, approx_kl=kl)
        def c_loss_fn(vp):
            v = jax.vmap(critic_val, in_axes=(None, 0))(vp, batch["critic_obs"])
            return 0.5 * jp.mean((v - batch["ret"]) ** 2)
        (_, am), ag = jax.value_and_grad(a_loss_fn, has_aux=True)(pol_p)
        vl, vg = jax.value_and_grad(c_loss_fn)(val_p)
        fin = jp.all(jp.stack([jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves((ag, vg, am["policy_loss"], vl))]))
        return ag, vg, am, vl, fin

    @jax.jit
    def apply_adam(pol_p, val_p, opt_a, opt_c, ag, vg, lr_a, lr_c):
        au, nxt_oa = tx_actor.update(ag, opt_a)
        au = jax.tree_util.tree_map(lambda u: -lr_a * u, au)
        nxt_p = optax.apply_updates(pol_p, au)
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], PICK_LOG_STD_MIN, PICK_LOG_STD_MAX))
        cu, nxt_oc = tx_critic.update(vg, opt_c)
        cu = jax.tree_util.tree_map(lambda u: -lr_c * u, cu)
        nxt_v = optax.apply_updates(val_p, cu)
        return nxt_p, nxt_v, nxt_oa, nxt_oc

    @jax.jit
    def apply_critic_only(val_p, opt_c, vg, lr_c):
        cu, nxt_oc = tx_critic.update(vg, opt_c)
        cu = jax.tree_util.tree_map(lambda u: -lr_c * u, cu)
        return optax.apply_updates(val_p, cu), nxt_oc

    @jax.jit
    def mjx_single_substep(d_in, target_ctrl):
        d1 = mjx.step(mjx_model, d_in.replace(ctrl=target_ctrl))
        fl_c, fr_c, _, _, _, _, _, _, ok = mjx_box_contacts(
            jp, d1.contact.geom, d1.contact.efc_address, d1.contact.dim,
            d1.contact.dist, d1.contact.includemargin, d1.efc_force,
            ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d1, fl_c, fr_c, ok

    @jax.jit
    def mjx_ten_substeps(d_in, target_ctrl):
        d0_c = d_in.replace(ctrl=target_ctrl)
        def _sub(dc, _):
            dn = mjx.step(mjx_model, dc)
            fl_c, fr_c, _, unw_c, _, _, _, _, ok = mjx_box_contacts(
                jp, dn.contact.geom, dn.contact.efc_address, dn.contact.dim,
                dn.contact.dist, dn.contact.includemargin, dn.efc_force,
                ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            fin = ok & jp.all(jp.isfinite(dn.qpos)) & jp.all(jp.isfinite(dn.qvel))
            return dn, (fl_c, fr_c, unw_c, fin)
        d_out, (fl_a, fr_a, unw_a, fin_a) = jax.lax.scan(_sub, d0_c, None, length=10)
        obs_m, _, _ = _build_obs(d_out, jp.int32(1), jp.int32(1), jp.int32(1), jp.float32(BOX_NOM_POS[0]), jp.int32(0), jp.array([0.0, math.pi], dtype=jp.float32), jp.zeros((ACTION_DIM,), dtype=jp.float32))
        return d_out, obs_m, jp.max(fl_a), jp.max(fr_a), jp.max(unw_a), jp.all(fin_a)

    @jax.jit
    def mjx_bimanual_ten_substeps(d_in, target_ctrl):
        d0_c = d_in.replace(ctrl=target_ctrl)
        def _sub(dc, _):
            dn = mjx.step(mjx_model, dc)
            fl_c, fr_c, _, unw_c, _, _, _, _, ok = mjx_box_contacts(
                jp, dn.contact.geom, dn.contact.efc_address, dn.contact.dim,
                dn.contact.dist, dn.contact.includemargin, dn.efc_force,
                ids["box"], ids["table"], ids["hand_l"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            fin = ok & jp.all(jp.isfinite(dn.qpos)) & jp.all(jp.isfinite(dn.qvel))
            dn = dn.replace(
                qpos=dn.qpos.at[:22].set(qpos0[:22]),
                qvel=dn.qvel.at[:21].set(0.0),
                qacc_warmstart=dn.qacc_warmstart.at[:21].set(0.0),
            )
            return dn, (fl_c, fr_c, unw_c, fin)
        d_out, (fl_a, fr_a, unw_a, fin_a) = jax.lax.scan(_sub, d0_c, None, length=10)
        return d_out, jp.mean(fl_a), jp.mean(fr_a), jp.max(unw_a), jp.all(fin_a)

    return dict(
        base_data=base_data, mjx_single_substep=mjx_single_substep, mjx_ten_substeps=mjx_ten_substeps,
        mjx_bimanual_ten_substeps=mjx_bimanual_ten_substeps,
        lp1_forward=lp1_forward, actor_dist=actor_dist, critic_val=critic_val,
        reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector,
        compute_gae=compute_gae, grad_step=grad_step, apply_adam=apply_adam,
        apply_critic_only=apply_critic_only, tx_actor=tx_actor, tx_critic=tx_critic,
    )


def _run_pickup_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, *, v4=False, v5=False):
    """Live 6-DOF box <-> left/right hand bimanual clamp (& V5 free-flight lift) solver parity gate: CPU (50/20) vs MJX (12/10)."""
    cfg = _pick_cfg(v4=v4, v5=v5)
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = compile_pickup_cpu_eval(args, plan, cpu_dir, presence=True, v4=v4, v5=v5)
    cpu_d = mj.MjData(cpu_m)
    cpu_d.qpos[:36] = plan["cm2"]["qpos_reset"]
    cpu_d.qpos[36:39] = BOX_NOM_POS
    cpu_d.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
    cpu_d.qvel[:] = 0.0
    cpu_d.mocap_pos[cids["table_mocap"]] = cfg["table_center"]
    cpu_d.mocap_quat[cids["table_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(cpu_m, cpu_d)

    d_mjx = engine["base_data"]
    box_pos_err = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["box"]], float) - np.asarray(cpu_d.geom_xpos[cids["box"]], float))))
    need(box_pos_err < 1e-5, f"PARITY_BOX_POS_{box_pos_err:.6g}")

    jnames = plan["cm2"]["joint_names"]
    l_sp = jnames.index("left_shoulder_pitch_joint"); r_sp = jnames.index("right_shoulder_pitch_joint")
    l_sr = jnames.index("left_shoulder_roll_joint"); r_sr = jnames.index("right_shoulder_roll_joint")
    l_sy = jnames.index("left_shoulder_yaw_joint"); r_sy = jnames.index("right_shoulder_yaw_joint")
    l_el = jnames.index("left_elbow_joint"); r_el = jnames.index("right_elbow_joint")
    default = lp1_mat["default"]
    foot_ids = (cids["left_foot"], cids["right_foot"])
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    cpu_act_l = cpu_act_r = mjx_act_l = mjx_act_r = cpu_zero = mjx_zero = 0
    mjx_zero_l = mjx_zero_r = 0
    diffs = []; cpu_f_max = mjx_f_max = 0.0; cpu_f_l_max = cpu_f_r_max = 0.0; box_dz_max = 0.0
    diag = {}

    # Two isolated fresh-box probes (Left -> +Y face, clean mj_resetData -> Right -> -Y face)
    # using a live closed-loop 3D (X, Y, Z) inverse-Jacobian servo targeting box_z + 0.025 m
    # (0.735 m: +4.0 cm above table, -9.0 cm below fly-over ceiling) so neither arm overshoots Z
    # despite LP1's asymmetric standing pose (L_y=+0.20 vs R_y=-0.246, R_z +1.6 cm higher).
    for side in ("L", "R"):
        sgn = 1.0 if side == "L" else -1.0
        hgid = cids["hand_l"] if side == "L" else cids["hand_r"]
        mj.mj_resetData(cpu_m, cpu_d)
        cpu_d.qpos[:36] = plan["cm2"]["qpos_reset"]
        cpu_d.qpos[36:39] = BOX_NOM_POS
        cpu_d.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
        cpu_d.qvel[:] = 0.0
        cpu_d.qacc_warmstart[:] = 0.0
        cpu_d.mocap_pos[cids["table_mocap"]] = cfg["table_center"]
        cpu_d.mocap_quat[cids["table_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(cpu_m, cpu_d)
        phase_v = np.array([0.0, np.pi], dtype=np.float32)
        hist = np.zeros(ACTION_DIM, dtype=np.float32)
        hold_int = np.zeros(3, float)
        dq_sp = dq_el = dq_sr = dq_sy = 0.0
        last_f = 0.0; side_act = 0
        min_gap = 999.0; hand_at_min = [0.0, 0.0, 0.0]; box_at_min = [0.0, 0.0, 0.0]; unw_max_s = 0.0

        for k in range(65):
            if side_act >= 30:
                break
            sens = n.cm_sensors(mj, cpu_m, cpu_d)
            cmd, hold_int = n.cm_r9_cmd(cpu_d.qpos[:36], sens, ref_xy, ref_yaw, hold_int)
            obs = n.cm_r38_observation(cpu_d.qpos[:36], cpu_d.qvel[:35], sens, default, phase_v, hist, command=cmd)
            raw = lp1_mat["act"](obs)

            hm = cpu_d.geom_xpos[hgid].copy()
            bp = cpu_d.qpos[36:39].copy()
            d_box = np.abs(hm - bp) - BOX_HALF_SIZE
            approx_gap = float(np.linalg.norm(np.maximum(d_box, 0.0))) + min(0.0, float(np.max(d_box))) - HAND_RADIUS_M
            if approx_gap < min_gap:
                min_gap = approx_gap
                hand_at_min = [round(float(v), 4) for v in hm]
                box_at_min = [round(float(v), 4) for v in bp]

            if k >= 4:
                ex = float(bp[0] - hm[0])
                ez = float((bp[2] + 0.025) - hm[2])
                aligned = (abs(ex) < 0.035) and (abs(ez) < 0.035)
                if k >= 14 and aligned:
                    y_off = 0.140 if last_f > 11.0 else 0.120
                else:
                    y_off = 0.205
                ey = float((bp[1] + sgn * y_off) - hm[1])
                d_sp = float(np.clip(-0.75 * ex + 0.35 * ez, -0.05, 0.05))
                d_el = float(np.clip(+0.65 * ex - 1.15 * ez, -0.05, 0.05))
                d_sr = float(np.clip(0.85 * ey, -0.045, 0.045))
                d_sy = float(np.clip(0.50 * ey, -0.035, 0.035))
                dq_sp = float(np.clip(dq_sp + d_sp, -0.95, 0.40))
                dq_el = float(np.clip(dq_el + d_el, -0.60, 0.85))
                dq_sr = float(np.clip(dq_sr + d_sr, -0.85, 0.85))
                dq_sy = float(np.clip(dq_sy + d_sy, -0.65, 0.65))

            dq = np.zeros(ACTION_DIM, dtype=np.float64)
            if side == "L":
                dq[l_sp] = dq_sp; dq[l_el] = dq_el; dq[l_sr] = dq_sr; dq[l_sy] = dq_sy
                dq[r_sr] = -0.18  # keep right arm clear during L probe
            else:
                dq[r_sp] = dq_sp; dq[r_el] = dq_el; dq[r_sr] = dq_sr; dq[r_sy] = dq_sy
                dq[l_sr] = +0.18  # keep left arm clear during R probe
            target = np.clip((default + 0.5 * raw).astype(np.float64) + dq, lim[:, 0], lim[:, 1])
            hist = ((target - default.astype(np.float64)) / 0.5).astype(np.float32)

            near = (k >= 12) or (approx_gap < 0.04) or (last_f > 0.0)
            c_f_max = 0.0
            for _ in range(10):
                if near:
                    d_sync = d_mjx.replace(
                        qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                        qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                        qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
                    )
                    _, fl_m, fr_m, ok_m = engine["mjx_single_substep"](d_sync, target.astype(np.float32))
                    need(bool(ok_m), "PARITY_MJX_NONFINITE")
                    fl_mv, fr_mv = float(fl_m), float(fr_m)
                else:
                    fl_mv = fr_mv = None
                cpu_d.ctrl[:] = target
                mj.mj_step(cpu_m, cpu_d)
                fl_c, fr_c, unw_c, _, _, has_l, has_r = pickup_cpu_contacts(
                    mj, cpu_m, cpu_d, cids["box"], cids["table"], cids["hand_l"], cids["hand_r"], foot_ids, cids["floor"]
                )
                unw_max_s = max(unw_max_s, unw_c)
                box_dz_max = max(box_dz_max, float(cpu_d.qpos[38] - PICK_Z_START))
                cpu_f_l_max = max(cpu_f_l_max, fl_c); cpu_f_r_max = max(cpu_f_r_max, fr_c)
                cpu_f_max = max(cpu_f_max, fl_c, fr_c)
                c_f_max = max(c_f_max, fl_c if side == "L" else fr_c)
                if fl_mv is not None:
                    mjx_f_max = max(mjx_f_max, fl_mv, fr_mv)
                if has_l:
                    cpu_act_l += 1
                    if side == "L": side_act += 1
                    if fl_c == 0.0: cpu_zero += 1
                    if fl_mv is not None:
                        mjx_act_l += 1
                        if fl_mv == 0.0: mjx_zero += 1; mjx_zero_l += 1
                        diffs.append(abs(fl_c - fl_mv))
                if has_r:
                    cpu_act_r += 1
                    if side == "R": side_act += 1
                    if fr_c == 0.0: cpu_zero += 1
                    if fr_mv is not None:
                        mjx_act_r += 1
                        if fr_mv == 0.0: mjx_zero += 1; mjx_zero_r += 1
                        diffs.append(abs(fr_c - fr_mv))
            last_f = c_f_max
            phase_v = np.fmod(phase_v + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)
        diag[side.lower()] = dict(min_gap_m=round(min_gap, 4), hand_at_min=hand_at_min, box_at_min=box_at_min, unw_max_N=round(unw_max_s, 3))

    bimanual_ok = True
    if v5:
        # Stage 3: Free-running 96-control (960-substep) closed-loop bimanual flank clamp & vertical lift proof
        # executed independently on BOTH CPU MuJoCo (50/20) and MJX (12/10) before Adam step 1!
        l_wr = jnames.index("left_wrist_roll_joint"); l_wp = jnames.index("left_wrist_pitch_joint"); l_wy = jnames.index("left_wrist_yaw_joint")
        r_wr = jnames.index("right_wrist_roll_joint"); r_wp = jnames.index("right_wrist_pitch_joint"); r_wy = jnames.index("right_wrist_yaw_joint")
        arm_l_idx = [l_sp, l_sr, l_sy, l_el, l_wr, l_wp, l_wy]
        arm_r_idx = [r_sp, r_sr, r_sy, r_el, r_wr, r_wp, r_wy]
        cap7 = cfg["res_cap"][arm_l_idx].astype(np.float64)

        def _servo_step(k, hl_p, hr_p, bp_p, q_l, q_r, lfl, lfr, latched, bx_lat):
            if lfl >= 2.5 and lfr >= 2.5 and k >= 28:
                latched = True
            if k >= 40 and latched:
                u_l = min(1.0, (k - 40) / 28.0)
                z_t = (PICK_Z_START + 0.005) + 0.5 * (1.0 - math.cos(math.pi * u_l)) * (0.875 - (PICK_Z_START + 0.005))
                x_t = bx_lat
            else:
                z_t = float(bp_p[2] + 0.005)
                x_t = float(bp_p[0] - 0.015)
                bx_lat = x_t
            if k >= 4:
                for sgn_s, hm_p, qc, lf_v in ((1.0, hl_p, q_l, lfl), (-1.0, hr_p, q_r, lfr)):
                    ex_s = x_t - float(hm_p[0]); ez_s = z_t - float(hm_p[2])
                    al_s = (abs(ex_s) < 0.038) and (abs(ez_s) < 0.038)
                    if lf_v > 0.5 and ((k >= 16 and al_s) or latched):
                        dsr_s = float(np.clip(-sgn_s * 0.0032 * (12.5 - lf_v), -0.024, 0.024))
                        dsy_s = float(np.clip(-sgn_s * 0.0022 * (12.5 - lf_v), -0.016, 0.016))
                    else:
                        y_o = 0.140 if ((k >= 16 and al_s) or latched) else 0.205
                        ey_s = float((bp_p[1] + sgn_s * y_o) - hm_p[1])
                        dsr_s = float(np.clip(0.85 * ey_s, -0.040, 0.040))
                        dsy_s = float(np.clip(0.55 * ey_s, -0.030, 0.030))
                    qc[0] = float(np.clip(qc[0] + np.clip(-0.80 * ex_s + 0.45 * ez_s, -0.055, 0.055), -0.65, 0.45))
                    qc[3] = float(np.clip(qc[3] + np.clip(+0.65 * ex_s - 1.25 * ez_s, -0.065, 0.065), -0.55, 1.15))
                    qc[1] = float(np.clip(qc[1] + dsr_s, -0.55, 0.55))
                    qc[2] = float(np.clip(qc[2] + dsy_s, -0.45, 0.45))
                    qc[4:] = 0.0
            return latched, bx_lat

        # 3a) CPU free-running 2x7-DOF arm + 6-DOF box bimanual lift (96 controls = 960 substeps; torso held at qpos_reset[:22])
        qpos_fix22 = np.asarray(plan["cm2"]["qpos_reset"][:22], dtype=np.float64)
        mj.mj_resetData(cpu_m, cpu_d)
        cpu_d.qpos[:36] = plan["cm2"]["qpos_reset"]
        cpu_d.qpos[36:39] = BOX_NOM_POS
        cpu_d.qpos[39:43] = np.array([1.0, 0.0, 0.0, 0.0])
        cpu_d.qvel[:] = 0.0
        cpu_d.qacc_warmstart[:] = 0.0
        cpu_d.mocap_pos[cids["table_mocap"]] = cfg["table_center"]
        cpu_d.mocap_quat[cids["table_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
        mj.mj_forward(cpu_m, cpu_d)
        ql_c = cpu_d.qpos[[7 + j for j in arm_l_idx]].copy(); qr_c = cpu_d.qpos[[7 + j for j in arm_r_idx]].copy()
        lfl_c = lfr_c = 0.0; lat_c = False; bxl_c = float(BOX_NOM_POS[0] - 0.015)
        bi_cpu_lift = 0.0; bi_cpu_unw = 0.0; bi_cpu_rz_min = 10.0; bi_cpu_hlz_max = 0.0; bi_cpu_pitch_max = 0.0
        base_nom = default.astype(np.float64)
        for k in range(96):
            lat_c, bxl_c = _servo_step(k, cpu_d.geom_xpos[cids["hand_l"]], cpu_d.geom_xpos[cids["hand_r"]], cpu_d.qpos[36:39], ql_c, qr_c, lfl_c, lfr_c, lat_c, bxl_c)
            dq_c = np.zeros(ACTION_DIM, dtype=np.float64)
            dq_c[arm_l_idx] = np.clip(ql_c - base_nom[arm_l_idx], -cap7, cap7)
            dq_c[arm_r_idx] = np.clip(qr_c - base_nom[arm_r_idx], -cap7, cap7)
            tgt_c = np.clip(base_nom + dq_c, lim[:, 0], lim[:, 1])
            cfl_s = 0.0; cfr_s = 0.0
            for _ in range(10):
                cpu_d.ctrl[:] = tgt_c
                mj.mj_step(cpu_m, cpu_d)
                fl_i, fr_i, unw_i, _, _, _, _ = pickup_cpu_contacts(mj, cpu_m, cpu_d, cids["box"], cids["table"], cids["hand_l"], cids["hand_r"], foot_ids, cids["floor"])
                cfl_s += fl_i; cfr_s += fr_i
                bi_cpu_unw = max(bi_cpu_unw, unw_i)
                cpu_d.qpos[:22] = qpos_fix22
                cpu_d.qvel[:21] = 0.0
                cpu_d.qacc_warmstart[:21] = 0.0
                bi_cpu_rz_min = min(bi_cpu_rz_min, float(cpu_d.qpos[2]))
            lfl_c, lfr_c = cfl_s / 10.0, cfr_s / 10.0
            bi_cpu_lift = max(bi_cpu_lift, float(cpu_d.qpos[38] - PICK_Z_START))
            bi_cpu_hlz_max = max(bi_cpu_hlz_max, float(cpu_d.geom_xpos[cids["hand_l"]][2]))
            bi_cpu_pitch_max = max(bi_cpu_pitch_max, n.tilt_deg(cpu_d.qpos[39:43]))
        bi_cpu_lift_end = float(cpu_d.qpos[38] - PICK_Z_START)

        # 3b) MJX free-running 2x7-DOF arm + 6-DOF box bimanual lift (96 controls = 960 substeps, zero state re-sync!)
        dm = d_mjx
        qp_m0 = np.asarray(dm.qpos, float)
        ql_m = qp_m0[[7 + j for j in arm_l_idx]].copy(); qr_m = qp_m0[[7 + j for j in arm_r_idx]].copy()
        lfl_m = lfr_m = 0.0; lat_m = False; bxl_m = float(BOX_NOM_POS[0] - 0.015)
        bi_mjx_lift = 0.0; bi_mjx_unw = 0.0; bi_mjx_rz_min = 10.0
        for k in range(96):
            qp_mk = np.asarray(dm.qpos, float)
            hl_mk = np.asarray(dm.geom_xpos[ids["hand_l"]], float); hr_mk = np.asarray(dm.geom_xpos[ids["hand_r"]], float)
            lat_m, bxl_m = _servo_step(k, hl_mk, hr_mk, qp_mk[36:39], ql_m, qr_m, lfl_m, lfr_m, lat_m, bxl_m)
            dq_m = np.zeros(ACTION_DIM, dtype=np.float64)
            dq_m[arm_l_idx] = np.clip(ql_m - base_nom[arm_l_idx], -cap7, cap7)
            dq_m[arm_r_idx] = np.clip(qr_m - base_nom[arm_r_idx], -cap7, cap7)
            tgt_m = np.clip(base_nom + dq_m, lim[:, 0], lim[:, 1])
            dm, fl_mx, fr_mx, unw_mx, fin_mx = engine["mjx_bimanual_ten_substeps"](dm, tgt_m.astype(np.float32))
            need(bool(fin_mx), "PARITY_BIMANUAL_MJX_NONFINITE")
            lfl_m, lfr_m = float(fl_mx), float(fr_mx)
            bi_mjx_unw = max(bi_mjx_unw, float(unw_mx))
            qp_mp = np.asarray(dm.qpos, float)
            bi_mjx_rz_min = min(bi_mjx_rz_min, float(qp_mp[2]))
            bi_mjx_lift = max(bi_mjx_lift, float(qp_mp[38] - PICK_Z_START))
        bi_mjx_lift_end = float(np.asarray(dm.qpos, float)[38] - PICK_Z_START)

        box_dz_max = max(box_dz_max, bi_cpu_lift)
        bimanual_ok = (
            bi_cpu_lift >= 0.08 and bi_mjx_lift >= 0.08
            and abs(bi_cpu_lift - bi_mjx_lift) <= 0.05
            and bi_cpu_unw <= 2.0 and bi_mjx_unw <= 2.0
            and bi_cpu_rz_min >= 0.60 and bi_mjx_rz_min >= 0.60
        )
        diag["bimanual_lift"] = dict(
            cpu_lift_max_m=round(bi_cpu_lift, 4), cpu_lift_end_m=round(bi_cpu_lift_end, 4),
            mjx_lift_max_m=round(bi_mjx_lift, 4), mjx_lift_end_m=round(bi_mjx_lift_end, 4),
            lift_diff_m=round(abs(bi_cpu_lift - bi_mjx_lift), 4),
            cpu_fl_end_N=round(lfl_c, 2), cpu_hl_z_max_m=round(bi_cpu_hlz_max, 4),
            cpu_tilt_max_deg=round(bi_cpu_pitch_max, 2),
            cpu_unw_max_N=round(bi_cpu_unw, 3), mjx_unw_max_N=round(bi_mjx_unw, 3),
            cpu_rz_min_m=round(bi_cpu_rz_min, 4), mjx_rz_min_m=round(bi_mjx_rz_min, 4),
            bimanual_pass=bool(bimanual_ok),
        )

    mean_diff = float(np.mean(diffs)) if diffs else 999.0
    cpu_tot = cpu_act_l + cpu_act_r
    mjx_tot = mjx_act_l + mjx_act_r
    cpu_zero_rate = float(cpu_zero / max(1, cpu_tot))
    mjx_zero_rate = float(mjx_zero / max(1, mjx_tot))
    passed = (
        box_pos_err < 1e-5 and cpu_act_l >= 10 and cpu_act_r >= 10
        and mjx_act_l >= 10 and mjx_act_r >= 10
        and cpu_zero_rate <= 0.15 and mjx_zero_rate <= 0.15
        and abs(mjx_zero_rate - cpu_zero_rate) <= 0.10
        and mean_diff <= 2.5 and cpu_f_l_max >= 2.0 and cpu_f_r_max >= 2.0
        and bimanual_ok
    )
    return dict(
        box_pos_err_m=box_pos_err, box_dz_max_m=box_dz_max,
        cpu_active_l=cpu_act_l, cpu_active_r=cpu_act_r, cpu_zero=cpu_zero, cpu_zero_rate=cpu_zero_rate,
        mjx_active_l=mjx_act_l, mjx_active_r=mjx_act_r, mjx_zero=mjx_zero, mjx_zero_l=mjx_zero_l,
        mjx_zero_r=mjx_zero_r, mjx_zero_rate=mjx_zero_rate,
        same_state_diff_mean_N=mean_diff, cpu_force_max_N=cpu_f_max,
        cpu_f_l_max_N=cpu_f_l_max, cpu_f_r_max_N=cpu_f_r_max, mjx_force_max_N=mjx_f_max,
        probe_diag=diag,
        parity_pass=bool(passed),
    )


def run_worker(args, plan):
    phase = args.phase
    need(phase in (CM5_PICK_PHASE, CM5_PICK_V2_PHASE, CM5_PICK_V3_PHASE, CM5_PICK_V4_PHASE, CM5_PICK_V4_S2_PHASE, CM5_PICK_V5_PHASE, CM5_PICK_V5_S2_PHASE, CM5_PICK_V5_S3_PHASE, CM5_PICK_V5_S4_PHASE, CM5_PICK_V5_S5_PHASE, CM5_PICK_V5_S6_PHASE, CM5_PICK_V5_S7_PHASE), "EXPECTED_PICKUP_PHASE")
    v2 = phase == CM5_PICK_V2_PHASE
    v3 = phase == CM5_PICK_V3_PHASE
    v4 = phase == CM5_PICK_V4_PHASE
    v4_s2 = phase == CM5_PICK_V4_S2_PHASE
    v5 = phase == CM5_PICK_V5_PHASE
    v5_s2 = phase == CM5_PICK_V5_S2_PHASE
    v5_s3 = phase == CM5_PICK_V5_S3_PHASE
    v5_s4 = phase == CM5_PICK_V5_S4_PHASE
    v5_s5 = phase == CM5_PICK_V5_S5_PHASE
    v5_s6 = phase == CM5_PICK_V5_S6_PHASE
    v5_s7 = phase == CM5_PICK_V5_S7_PHASE
    v5_any = bool(v5 or v5_s2 or v5_s3 or v5_s4 or v5_s5 or v5_s6 or v5_s7)
    v4_any = bool(v4 or v4_s2 or v5_any)
    tag = (
        "CM5_PICKUP_V5_S7" if v5_s7 else (
            "CM5_PICKUP_V5_S6" if v5_s6 else (
                "CM5_PICKUP_V5_S5" if v5_s5 else (
                    "CM5_PICKUP_V5_S4" if v5_s4 else (
                        "CM5_PICKUP_V5_S3" if v5_s3 else (
                            "CM5_PICKUP_V5_S2" if v5_s2 else (
                                "CM5_PICKUP_V5" if v5 else (
                                    "CM5_PICKUP_V4_S2" if v4_s2 else (
                                        "CM5_PICKUP_V4" if v4 else (
                                            "CM5_PICKUP_V3" if v3 else ("CM5_PICKUP_V2" if v2 else "CM5_PICKUP")
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    source_admission(args.expected_head)
    slot = slot_path(args.output_root, phase)
    claim = json.loads((slot / "claim.json").read_bytes())
    need(claim["nonce"] == os.environ.get("CMUL_CLAIM_NONCE") and claim["phase"] == phase, "CLAIM_NONCE")
    n.write_new(slot / "worker_claim.json", dict(pid=os.getpid(), phase=phase))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))

    cm3._bootstrap_nvcc()
    import jax
    import jax.numpy as jp
    import optax

    lp1_mat = cm3._load_lp1_raw(args)
    work_dir = slot / "mjx_model"
    work_dir.mkdir(mode=0o700)
    args._work_dir = work_dir
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_pickup_model(args, plan, work_dir, v4=(v4 or v4_s2), v5=v5_any)
    engine = _make_jax_pickup_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, v2=v2, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)

    seed_v = 26022312 if v5_s7 else (26022311 if v5_s6 else (26022310 if v5_s5 else (26022309 if v5_s4 else (26022308 if v5_s3 else (26022307 if v5_s2 else (26022306 if v5 else (26022305 if v4_s2 else (26022304 if v4 else (26022303 if v3 else (26022302 if v2 else 26022301))))))))))
    params_np = init_pickup_params_np(seed=seed_v, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
    init_receipt = None
    if v4_s2:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V4_FINAL_PIN)
        params_np["policy"] = adapt_pickup_v4_s2_init_policy(init_pol_np)
    elif v5_s2:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V4_FINAL_PIN)
        params_np["policy"] = adapt_pickup_v5_s2_init_policy(init_pol_np)
    elif v5_s3:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V5_S2_FINAL_PIN)
        params_np["policy"] = adapt_pickup_v5_s3_init_policy(init_pol_np)
    elif v5_s4:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V5_S3_FINAL_PIN)
        params_np["policy"] = adapt_pickup_v5_s4_init_policy(init_pol_np)
    elif v5_s5:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V5_S4_BEST_PIN)
        params_np["policy"] = adapt_pickup_v5_s5_init_policy(init_pol_np)
    elif v5_s6:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V5_S5_FINAL_PIN)
        params_np["policy"] = adapt_pickup_v5_s6_init_policy(init_pol_np)
    elif v5_s7:
        init_pol_np, _, init_receipt = load_pickup_init_policy(args, pin=CM5_PICK_V5_S6_BEST_PIN)
        params_np["policy"] = adapt_pickup_v5_s7_init_policy(init_pol_np)
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes_np, ci_np, la_np, op_np = make_pickup_env_specs(N_ENVS)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    ci_j = jp.asarray(ci_np, dtype=jp.int32); la_j = jp.asarray(la_np, dtype=jp.int32); op_j = jp.asarray(op_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes, ci_j, la_j, op_j)
    jax.block_until_ready(init_st)

    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _, _, _ = pickup_actor_with_hidden_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    if v4_s2 or v5_s2 or v5_s3 or v5_s4 or v5_s5 or v5_s6 or v5_s7:
        need(bool(np.isfinite(mu0_jx_np).all()) and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-5, "WARMSTART_PARITY")
    else:
        need(float(np.max(np.abs(mu0_jx_np))) == 0.0 and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-6, "ZERO_INIT")

    parity = _run_pickup_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, v4=(v4 or v4_s2), v5=v5_any)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    n_rollouts = PICK_V5_S7_ROLLOUTS if v5_s7 else (PICK_V5_S6_ROLLOUTS if v5_s6 else (PICK_V5_S5_ROLLOUTS if v5_s5 else (PICK_V5_S4_ROLLOUTS if v5_s4 else (PICK_V5_S3_ROLLOUTS if v5_s3 else (PICK_V5_S2_ROLLOUTS if v5_s2 else (PICK_V4_ROLLOUTS if (v4 or v5) else (PICK_V4_S2_ROLLOUTS if v4_s2 else PICK_ROLLOUTS)))))))
    n_transitions = PICK_V5_S7_TRANSITIONS if v5_s7 else (PICK_V5_S6_TRANSITIONS if v5_s6 else (PICK_V5_S5_TRANSITIONS if v5_s5 else (PICK_V5_S4_TRANSITIONS if v5_s4 else (PICK_V5_S3_TRANSITIONS if v5_s3 else (PICK_V5_S2_TRANSITIONS if v5_s2 else (PICK_V4_TRANSITIONS if (v4 or v5) else (PICK_V4_S2_TRANSITIONS if v4_s2 else PICK_TRANSITIONS)))))))
    max_adam = PICK_V5_S7_MAX_ADAM if v5_s7 else (PICK_V5_S6_MAX_ADAM if v5_s6 else (PICK_V5_S5_MAX_ADAM if v5_s5 else (PICK_V5_S4_MAX_ADAM if v5_s4 else (PICK_V5_S3_MAX_ADAM if v5_s3 else (PICK_V5_S2_MAX_ADAM if v5_s2 else (PICK_V4_MAX_ADAM if (v4 or v5) else (PICK_V4_S2_MAX_ADAM if v4_s2 else PICK_MAX_ADAM)))))))
    warmup_r = PICK_V5_S7_CRITIC_WARMUP_ROLLOUTS if v5_s7 else (PICK_V5_S6_CRITIC_WARMUP_ROLLOUTS if v5_s6 else (PICK_V5_S5_CRITIC_WARMUP_ROLLOUTS if v5_s5 else (PICK_V5_S4_CRITIC_WARMUP_ROLLOUTS if v5_s4 else (PICK_V5_S3_CRITIC_WARMUP_ROLLOUTS if v5_s3 else (PICK_V5_S2_CRITIC_WARMUP_ROLLOUTS if v5_s2 else (PICK_V4_CRITIC_WARMUP_ROLLOUTS if (v4 or v5) else (PICK_V4_S2_CRITIC_WARMUP_ROLLOUTS if v4_s2 else PICK_CRITIC_WARMUP_ROLLOUTS)))))))
    lr_actor = float(PICK_V5_S7_LR_ACTOR_INIT if v5_s7 else (PICK_V5_S6_LR_ACTOR_INIT if v5_s6 else (PICK_V5_S5_LR_ACTOR_INIT if v5_s5 else (PICK_V5_S4_LR_ACTOR_INIT if v5_s4 else (PICK_V5_S3_LR_ACTOR_INIT if v5_s3 else (PICK_V5_S2_LR_ACTOR_INIT if v5_s2 else (PICK_V5_LR_ACTOR_INIT if v5 else (PICK_V4_S2_LR_ACTOR_INIT if v4_s2 else (PICK_V4_LR_ACTOR_INIT if v4 else (PICK_V2_LR_ACTOR_INIT if (v2 or v3) else PICK_LR_ACTOR_INIT))))))))))
    lr_actor_max = float(PICK_V5_S7_LR_ACTOR_MAX if v5_s7 else (PICK_V5_S6_LR_ACTOR_MAX if v5_s6 else (PICK_V5_S5_LR_ACTOR_MAX if v5_s5 else (PICK_V5_S4_LR_ACTOR_MAX if v5_s4 else (PICK_V5_S3_LR_ACTOR_MAX if v5_s3 else (PICK_V5_S2_LR_ACTOR_MAX if v5_s2 else (PICK_V5_LR_ACTOR_MAX if v5 else (PICK_V4_S2_LR_ACTOR_MAX if v4_s2 else (PICK_V4_LR_ACTOR_MAX if v4 else PICK_LR_ACTOR_MAX)))))))))
    lr_critic = float(PICK_LR_CRITIC)
    rollout_logs = []; best_score = -1e9; best_policy_np = None; best_rollout = -1
    m_on = (modes_np == PMODE_ON) | (modes_np == PMODE_PERT_ON)
    m_off = (modes_np == PMODE_OFF) | (modes_np == PMODE_PERT_OFF)

    for r_idx in range(1, n_rollouts + 1):
        in_warmup = r_idx <= warmup_r
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes, ci_j, la_j, op_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        dw_end = np.asarray(traj["dw_max"][-1])
        lift_end = np.asarray(traj["box_lift_max"][-1])
        hold_end = np.asarray(traj["hold_lift_mean"][-1])
        fmax_ep = np.max(np.asarray(traj["hand_fmax"]), axis=0)
        ep_fell = np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5
        fall_rate = float(np.mean(ep_fell))
        disp_end = np.asarray(traj["box_disp_max"][-1])
        hlift_end = np.asarray(traj["hand_lift_max"][-1])
        on_clamped = float(np.mean(np.sum(np.asarray(traj["on_clamped"]), axis=0)[m_on] > 0.5))
        on_l_touch = float(np.mean(np.sum(np.asarray(traj["on_l_touch"]), axis=0)[m_on] > 0.5))
        on_r_touch = float(np.mean(np.sum(np.asarray(traj["on_r_touch"]), axis=0)[m_on] > 0.5))
        off_fp = float(np.mean(np.sum(np.asarray(traj["off_fp"]), axis=0)[m_off] > 0.5))
        over_cap = float(np.mean(np.sum(np.asarray(traj["over_cap"]), axis=0)[m_on] > 0.5))
        on_dw = float(np.mean(dw_end[m_on]))
        on_ge20 = float(np.mean(dw_end[m_on] >= 20.0))
        on_lift_cm = 100.0 * float(np.mean(lift_end[m_on]))
        on_hold_cm = 100.0 * float(np.mean(hold_end[m_on]))
        on_hold_ge8 = float(np.mean(hold_end[m_on] >= 0.08))
        on_fmax_mean = float(np.mean(fmax_ep[m_on]))
        on_fmax_p95 = float(np.percentile(fmax_ep[m_on], 95.0))
        on_pass_proxy = float(np.mean(
            (~ep_fell[m_on]) & (dw_end[m_on] >= 20.0) & (hold_end[m_on] >= 0.08)
            & (lift_end[m_on] >= 0.10) & (fmax_ep[m_on] <= PICK_GUARD["hand_force_cap_N"])
        ))
        arm_dq_end = np.asarray(traj["arm_dq_rms"][-1])
        arm_qvh_end = np.asarray(traj["arm_qvel_hold_rms"][-1])
        on_arm_dq_rms = float(np.mean(arm_dq_end[m_on]))
        on_arm_qvel_hold = float(np.mean(arm_qvh_end[m_on]))
        on_s7_pass_proxy = float(np.mean(
            (~ep_fell[m_on]) & (dw_end[m_on] >= 30.0) & (hold_end[m_on] >= 0.10)
            & (lift_end[m_on] >= 0.10) & (fmax_ep[m_on] <= PICK_GUARD["hand_force_cap_N"])
            & (arm_dq_end[m_on] <= PICK_V5_S7_GUARD["arm_dq_rms_max_rad"])
            & (arm_qvh_end[m_on] <= PICK_V5_S7_GUARD["arm_qvel_hold_rms_max_rads"])
        ))
        off_disp_mm = 1000.0 * float(np.mean(disp_end[m_off]))
        off_hlift_cm = 100.0 * float(np.mean(hlift_end[m_off]))
        if v5_s7:
            score = (
                30.0 * on_s7_pass_proxy + 15.0 * on_pass_proxy + 10.0 * on_ge20 + 10.0 * on_hold_ge8
                + 0.70 * min(on_dw, 42.0) + 2.20 * min(on_hold_cm, 15.0)
                + 0.30 * min(on_lift_cm, 18.0) + 1.0 * on_clamped
                + 0.20 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 180.0 * max(0.0, on_arm_dq_rms - 0.030)
                - 12.0 * max(0.0, on_arm_qvel_hold - 0.85)
                - 5.0 * off_fp - 15.0 * fall_rate
                - 8.0 * max(0.0, over_cap - 0.30)
                - 0.8 * max(0.0, on_fmax_mean - 27.0)
                - 0.5 * max(0.0, on_fmax_p95 - 35.0)
            )
        elif v5_s6:
            score = (
                25.0 * on_pass_proxy + 12.0 * on_ge20 + 12.0 * on_hold_ge8
                + 0.80 * min(on_dw, 42.0) + 2.20 * min(on_hold_cm, 15.0)
                + 0.35 * min(on_lift_cm, 18.0) + 1.0 * on_clamped
                + 0.20 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 15.0 * fall_rate
                - 8.0 * max(0.0, over_cap - 0.30)
                - 0.8 * max(0.0, on_fmax_mean - 27.0)
                - 0.5 * max(0.0, on_fmax_p95 - 35.0)
            )
        elif v5_s5:
            score = (
                16.0 * on_pass_proxy + 8.0 * on_ge20 + 6.0 * on_hold_ge8
                + 0.30 * min(on_dw, 42.0) + 1.0 * min(on_hold_cm, 15.0)
                + 0.40 * min(on_lift_cm, 18.0) + 1.0 * on_clamped
                + 0.20 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 10.0 * over_cap - 15.0 * fall_rate - 0.8 * max(0.0, on_fmax_p95 - 25.0)
            )
        elif v5_s4:
            score = (
                8.0 * on_ge20 + 0.30 * min(on_dw, 42.0) + 1.0 * min(on_hold_cm, 15.0)
                + 0.45 * min(on_lift_cm, 18.0) + 1.0 * on_clamped
                + 0.20 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 3.5 * over_cap
            )
        elif v5_s3:
            score = (
                6.0 * on_ge20 + 0.25 * on_dw + 1.2 * on_clamped + 0.75 * min(on_lift_cm, 18.0)
                + 0.20 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 1.5 * over_cap
            )
        elif v5_any:
            score = (
                5.0 * on_ge20 + 0.18 * on_dw + 1.2 * on_clamped + 0.45 * min(on_lift_cm, 18.0)
                + 0.20 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 1.5 * over_cap
            )
        elif v4_s2:
            score = (
                4.5 * on_ge20 + 0.16 * on_dw + 1.5 * on_clamped + 0.40 * min(on_lift_cm, 18.0)
                + 0.22 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 1.2 * over_cap
            )
        else:
            score = (
                4.0 * on_ge20 + 0.14 * on_dw + 0.35 * min(on_lift_cm, 18.0)
                + 0.15 * min(off_hlift_cm, 16.0) - 0.20 * min(off_disp_mm, 30.0)
                - 5.0 * off_fp - 2.5 * over_cap
            )
        pol_before = pol_p

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = HORIZON * N_ENVS; mb_size = n_total // PICK_MINIBATCHES
        kl_vals, vl_vals = [], []; soft_stopped = False
        cold_actor = bool((v5_s2 and (r_idx == warmup_r + 1)) or ((v5_s3 or v5_s4 or v5_s5 or v5_s6 or v5_s7) and (r_idx in (warmup_r + 1, warmup_r + 2))))
        if (v5_s6 or v5_s7) and r_idx == warmup_r + 1:
            lr_step = 0.35 * lr_actor
        elif (v5_s6 or v5_s7) and r_idx == warmup_r + 2:
            lr_step = 0.70 * lr_actor
        elif (v5_s3 or v5_s4 or v5_s5) and r_idx == warmup_r + 1:
            lr_step = 0.30 * lr_actor
        elif (v5_s3 or v5_s4 or v5_s5) and r_idx == warmup_r + 2:
            lr_step = 0.65 * lr_actor
        elif v5_s2 and r_idx == warmup_r + 1:
            lr_step = 0.5 * lr_actor
        else:
            lr_step = lr_actor
        for ep_i in range(PICK_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(PICK_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                ag, vg, am, vl, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                if in_warmup:
                    val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vg, jp.float32(lr_critic))
                    adam_updates += 1; kl_vals.append(0.0); vl_vals.append(float(vl))
                else:
                    kl = float(am["approx_kl"])
                    need(kl <= PICK_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                    if kl >= PICK_SOFT_KL:
                        soft_stopped = True
                        break
                    pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                        pol_p, val_p, opt_a, opt_c, ag, vg, jp.float32(lr_step), jp.float32(lr_critic)
                    )
                    adam_updates += 1; kl_vals.append(kl); vl_vals.append(float(vl))
            if soft_stopped:
                break
        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        lr_used = 0.0 if in_warmup else lr_step
        if (not in_warmup) and (not cold_actor):
            kl_hi = 0.036 if v5_s7 else (0.040 if (v5_s5 or v5_s6) else (0.036 if v5_s4 else (0.040 if v5_s3 else (0.036 if v5_s2 else (0.032 if v5 else (0.028 if v4_s2 else (0.034 if v4 else (0.030 if (v2 or v3) else 0.028))))))))
            kl_lo = 0.020 if v5_s7 else (0.024 if v5_s6 else (0.022 if v5_s5 else (0.020 if v5_s4 else (0.024 if v5_s3 else (0.018 if v5_s2 else (0.016 if v5 else (0.014 if v4_s2 else (0.018 if v4 else (0.015 if (v2 or v3) else 0.014)))))))))
            if soft_stopped or mean_kl > kl_hi:
                lr_actor = max(PICK_LR_ACTOR_MIN, lr_actor * 0.75)
            elif mean_kl < kl_lo and not soft_stopped:
                lr_actor = min(lr_actor_max, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, warmup=in_warmup, adam_updates=adam_updates, lr_actor=lr_used, mean_kl=mean_kl,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=float(np.mean(np.sum(np.asarray(traj["reward"]), axis=0))),
            on_dw=on_dw, on_ge20=on_ge20, on_lift_cm=on_lift_cm,
            off_disp_mm=off_disp_mm, off_hlift_cm=off_hlift_cm, off_fp=off_fp, over_cap=over_cap,
            tilt_max=float(np.max(np.asarray(traj["tilt_max"]))),
            fall_rate=fall_rate,
            score=score,
        )
        if v3 or v4_any:
            log_row["on_clamped"] = on_clamped
        if v4_any:
            log_row["on_l_touch"] = on_l_touch
            log_row["on_r_touch"] = on_r_touch
        if v5_s4 or v5_s5 or v5_s6 or v5_s7:
            log_row["on_hold_cm"] = on_hold_cm
        if v5_s5 or v5_s6 or v5_s7:
            log_row["on_hold_ge8"] = on_hold_ge8
            log_row["on_fmax_mean"] = on_fmax_mean
            log_row["on_fmax_p95"] = on_fmax_p95
            log_row["on_pass_proxy"] = on_pass_proxy
        if v5_s7:
            log_row["on_arm_dq_rms"] = on_arm_dq_rms
            log_row["on_arm_qvel_hold"] = on_arm_qvel_hold
            log_row["on_s7_pass_proxy"] = on_s7_pass_proxy
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)
        if (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score; best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np; best_rollout = n_rollouts
    ckpts_dir = slot / "checkpoints"; ckpts_dir.mkdir(mode=0o700)
    best_rec = cm3.save_checkpoint_npz(ckpts_dir / f"policy_{tag}_BEST.npz", best_policy_np, dict(arch="cm5_pickup_cmd_skip", phase=phase, role="BEST", rollout=best_rollout, score=best_score))
    final_rec = cm3.save_checkpoint_npz(ckpts_dir / f"policy_{tag}_FINAL.npz", final_policy_np, dict(arch="cm5_pickup_cmd_skip", phase=phase, role="FINAL", rollout=n_rollouts, adam=adam_updates))

    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / f"policy_{tag}_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / f"policy_{tag}_FINAL.npz", final_rec))
    pass_lbl = (
        "CM5_PICKUP_V5_S7_PASS_REVIEW" if v5_s7 else (
            "CM5_PICKUP_V5_S6_PASS_REVIEW" if v5_s6 else (
                "CM5_PICKUP_V5_S5_PASS_REVIEW" if v5_s5 else (
                    "CM5_PICKUP_V5_S4_PASS_REVIEW" if v5_s4 else (
                        "CM5_PICKUP_V5_S3_PASS_REVIEW" if v5_s3 else (
                            "CM5_PICKUP_V5_S2_PASS_REVIEW" if v5_s2 else (
                                "CM5_PICKUP_V5_PASS_REVIEW" if v5 else (
                                    "CM5_PICKUP_V4_S2_PASS_REVIEW" if v4_s2 else (
                                        "CM5_PICKUP_V4_PASS_REVIEW" if v4 else (
                                            "CM5_PICKUP_V3_PASS_REVIEW" if v3 else (
                                                "CM5_PICKUP_V2_PASS_REVIEW" if v2 else "CM5_PICKUP_PASS_REVIEW"
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    for role, cpath, crec in unique_ckpts:
        pol, _ = load_pickup_checkpoint_npz(cpath)
        rdir = slot / f"cpu_eval_{role.lower()}"; rdir.mkdir(mode=0o700)
        ep_rows, probe_eps = [], []
        for idx_e, spec in enumerate(PICK_CPU_EVAL_MODES):
            ep_dir = rdir / f"episode_{idx_e:02d}"; ep_dir.mkdir(mode=0o700)
            row, pdata = run_pickup_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec, collect_probe=True, v3=v3, v4=v4, v4_s2=v4_s2, v5=v5, v5_s2=v5_s2, v5_s3=v5_s3, v5_s4=v5_s4, v5_s5=v5_s5, v5_s6=v5_s6, v5_s7=v5_s7)
            ep_rows.append(row); probe_eps.append(pdata)
            print(f"{tag}_CPU_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = pickup_cpu_eval_disposition(ep_rows, phase=phase)
        lp_tab = run_pickup_linear_probe(probe_eps)
        eval_results[role] = dict(checkpoint=crec, disposition=disp, episodes=ep_rows, linear_probe=lp_tab)

    overall = pass_lbl if any(v["disposition"] == pass_lbl for v in eval_results.values()) else "HOLD_CM5_PICKUP"
    report = dict(
        phase=phase, contract_sha256=phase_sha(phase), lp1_pin=dict(n.CM_LP1_PIN),
        init_policy_receipt=init_receipt,
        lp1_jax_numpy_max_diff=lp1_parity, solver_parity=parity,
        training_transitions=n_transitions,
        optimizer_updates=adam_updates,
        optimizer_updates_cap=max_adam,
        rollouts=rollout_logs, checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results, disposition=overall, scientific_acceptance=False, continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall, adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    v4 = args.phase == CM5_PICK_V4_PHASE
    v4_s2 = args.phase == CM5_PICK_V4_S2_PHASE
    v5 = args.phase == CM5_PICK_V5_PHASE
    v5_s2 = args.phase == CM5_PICK_V5_S2_PHASE
    v5_s3 = args.phase == CM5_PICK_V5_S3_PHASE
    v5_s4 = args.phase == CM5_PICK_V5_S4_PHASE
    v5_s5 = args.phase == CM5_PICK_V5_S5_PHASE
    v5_s6 = args.phase == CM5_PICK_V5_S6_PHASE
    v5_s7 = args.phase == CM5_PICK_V5_S7_PHASE
    xml_check = _dry_compile_pickup_xml(args, plan, v4=(v4 or v4_s2), v5=(v5 or v5_s2 or v5_s3 or v5_s4 or v5_s5 or v5_s6 or v5_s7))
    init_rec = None
    if v5_s7:
        _, _, init_rec = load_pickup_init_policy(args, pin=CM5_PICK_V5_S6_BEST_PIN)
    elif v5_s6:
        _, _, init_rec = load_pickup_init_policy(args, pin=CM5_PICK_V5_S5_FINAL_PIN)
    elif v5_s5:
        _, _, init_rec = load_pickup_init_policy(args, pin=CM5_PICK_V5_S4_BEST_PIN)
    elif v5_s4:
        _, _, init_rec = load_pickup_init_policy(args, pin=CM5_PICK_V5_S3_FINAL_PIN)
    elif v5_s3:
        _, _, init_rec = load_pickup_init_policy(args, pin=CM5_PICK_V5_S2_FINAL_PIN)
    elif v4_s2 or v5_s2:
        _, _, init_rec = load_pickup_init_policy(args, pin=CM5_PICK_V4_FINAL_PIN)
    return dict(
        schema="IARL_CM5_PICKUP_ADMISSION_1", phase=args.phase, head=args.expected_head,
        host_sha256=phase_sha(args.phase), source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"], lp1_receipt=lp1_mat["receipt"],
        init_policy_receipt=init_rec,
        xml_preflight=xml_check,
        backend_contract=(
            pickup_v5_s7_contract() if v5_s7 else (
                pickup_v5_s6_contract() if v5_s6 else (
                    pickup_v5_s5_contract() if v5_s5 else (
                        pickup_v5_s4_contract() if v5_s4 else (
                            pickup_v5_s3_contract() if v5_s3 else (
                                pickup_v5_s2_contract() if v5_s2 else (
                                    pickup_v5_contract() if v5 else (
                                        pickup_v4_s2_contract() if v4_s2 else (
                                            pickup_v4_contract() if v4 else (
                                                pickup_v3_contract() if args.phase == CM5_PICK_V3_PHASE else
                                                (pickup_v2_contract() if args.phase == CM5_PICK_V2_PHASE else pickup_contract())
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        ),
        runtime_authorized=False,
    )


def supervise(args, plan):
    phase = args.phase
    need(args.approve == permission_token(phase), "EXPLICIT_OWNER_APPROVAL")
    source_admission(args.expected_head)
    material = admission(args, plan)
    root = args.output_root
    need(root.is_dir() and not root.is_symlink() and shutil.disk_usage(root).free >= FREE_RESERVE + OUTPUT_CAP, "STORAGE")
    slot = slot_path(root, phase)
    slot.mkdir(mode=0o700, exist_ok=False)
    nonce = secrets.token_hex(32)
    n.write_new(slot / "claim.json", dict(phase=phase, head=args.expected_head, nonce=nonce, host_sha256=phase_sha(phase), permission=args.approve))
    n.write_new(slot / "admission.json", material)

    deadline = PICK_V5_S7_DEADLINE if phase == CM5_PICK_V5_S7_PHASE else (PICK_V5_S6_DEADLINE if phase == CM5_PICK_V5_S6_PHASE else (PICK_V5_S5_DEADLINE if phase == CM5_PICK_V5_S5_PHASE else (PICK_V5_S4_DEADLINE if phase == CM5_PICK_V5_S4_PHASE else (PICK_V5_S3_DEADLINE if phase == CM5_PICK_V5_S3_PHASE else (PICK_V5_S2_DEADLINE if phase == CM5_PICK_V5_S2_PHASE else (PICK_V4_DEADLINE if phase in (CM5_PICK_V4_PHASE, CM5_PICK_V4_S2_PHASE, CM5_PICK_V5_PHASE) else PICK_DEADLINE))))))
    started = time.monotonic()
    peak_gpu = 0; gpu_uuid = None; proc = None; error = None
    try:
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "JAX_PLATFORMS", "JAX_PLATFORM_NAME", "XLA_FLAGS", "LD_LIBRARY_PATH"):
            env.pop(k, None)
        env.update(
            CMUL_CLAIM_NONCE=nonce, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_ENABLE_X64="0", JAX_DEFAULT_MATMUL_PRECISION="highest",
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_DISABLED="true",
        )
        cmd = [
            sys.executable, "-B", "-m", "research.cmul.cm5_pickup", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        if phase in (CM5_PICK_V4_S2_PHASE, CM5_PICK_V5_S2_PHASE, CM5_PICK_V5_S3_PHASE, CM5_PICK_V5_S4_PHASE, CM5_PICK_V5_S5_PHASE, CM5_PICK_V5_S6_PHASE, CM5_PICK_V5_S7_PHASE):
            cmd.extend(["--pickup-init-policy", str(args.pickup_init_policy)])
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < deadline, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None: gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM5P_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
                try:
                    with (slot / "worker.log").open("rb") as fl:
                        fl.seek(max(0, (slot / "worker.log").stat().st_size - 4096))
                        print(fl.read(4096).decode("utf-8", errors="replace"), file=sys.stderr, flush=True)
                except OSError:
                    pass
            need(proc.returncode == 0, "WORKER_FAILED_" + str(proc.returncode))
            proc = None
        need(n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_POST_GUARD")
        need((slot / "evaluation.json").is_file(), "MISSING_EVALUATION")
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)
        if proc is not None:
            n.kill_child(proc)

    complete = error is None
    ev = json.loads((slot / "evaluation.json").read_bytes()) if complete else {}
    term = dict(
        status="COMPLETE_EVALUATION" if complete else "STOP_TECHNICAL",
        phase=phase, complete=complete,
        optimizer_updates=int(ev.get("optimizer_updates", 0)) if complete else 0,
        training_transitions=int(ev.get("training_transitions", 0)) if complete else 0,
        disposition=ev.get("disposition", "HOLD_TECHNICAL") if complete else "HOLD_TECHNICAL",
        scientific_acceptance=False, continuation_authorized=False,
        error=error, elapsed_seconds=time.monotonic() - started, peak_sampled_gpu_mib=peak_gpu,
    )
    n.write_new(slot / "terminal.json", term)
    print(json.dumps(term, sort_keys=True), flush=True)
    need(complete, "NATIVE_STOP")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("plan", "run", "worker"))
    ap.add_argument("phase", choices=(CM5_PICK_PHASE, CM5_PICK_V2_PHASE, CM5_PICK_V3_PHASE, CM5_PICK_V4_PHASE, CM5_PICK_V4_S2_PHASE, CM5_PICK_V5_PHASE, CM5_PICK_V5_S2_PHASE, CM5_PICK_V5_S3_PHASE, CM5_PICK_V5_S4_PHASE, CM5_PICK_V5_S5_PHASE, CM5_PICK_V5_S6_PHASE, CM5_PICK_V5_S7_PHASE))
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--output-root", type=Path, default=Path("/data/nguyenbui/iarl"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--pickup-init-policy", type=Path)
    ap.add_argument("--approve")
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "output_root"):
        setattr(args, nm, getattr(args, nm).absolute())
    if args.pickup_init_policy is not None:
        args.pickup_init_policy = args.pickup_init_policy.absolute()
    plan = n.frozen_plan()
    if args.command == "plan":
        source_admission(args.expected_head)
        print(json.dumps(admission(args, plan), sort_keys=True))
    elif args.command == "run":
        supervise(args, plan)
    else:
        run_worker(args, plan)


if __name__ == "__main__":
    main()
