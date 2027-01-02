"""CM5-A: ContactMimic Table 1 Row 1 — Wipe Whiteboard (Continuous Frictional Sliding).

Single proprioception-only whole-body residual PPO policy over frozen LP1 on
Unitree G1 interacting with a vertical whiteboard (`condim=3`, Coulomb sliding
friction `mu=0.45`) mounted on a depth-perturbable mocap body (`nq=36, nv=35, nu=29`).

Commanded by binary contact label c_bar_t in {0, 1} on the SAME lateral/oval
wiping reference trajectory (arc length ~42.5 cm over 56 controls):
  - c_bar = 1 (WIPE_ON): presses right hand onto board (target 6.0 N) while
    sliding continuously across the vertical surface (>= 20 cm contact stroke).
  - c_bar = 0 (WIPE_OFF): follows the EXACT SAME wiping wave hovering 2-6 cm in
    front of the board with 0.0 N contact (proving contact/kinematic decoupling).

Includes mandatory live MJX (iter=8/8) vs CPU (iter=50/20) capsule-box solver
parity gate before Adam step 1, 7-mode independent CPU MuJoCo evaluation
(including near/far ±2 cm Fig. 4 controllability), and built-in §4.6 Linear Probe.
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

CM5_WIPE_PHASE = "cm5-wipe"
CM5_WIPE_PERMISSION = "CM5_WIPE_R5_6M_3072SGD"
CM5_WIPE_S2_PHASE = "cm5-wipe-s2"
CM5_WIPE_S2_PERMISSION = "CM5_WIPE_S2_5M_2816SGD"
CM5_WIPE_V2_PHASE = "cm5-wipe-v2"
CM5_WIPE_V2_PERMISSION = "CM5_WIPE_V2_7M_3584SGD"
CM5_WIPE_V2_S2_PHASE = "cm5-wipe-v2-s2"
CM5_WIPE_V2_S2_PERMISSION = "CM5_WIPE_V2_S2_6M_3072SGD"
CM5_WIPE_V2_S3_PHASE = "cm5-wipe-v2-s3"
CM5_WIPE_V2_S3_PERMISSION = "CM5_WIPE_V2_S3_7M_3584SGD"
CM5_WIPE_V2_S4_PHASE = "cm5-wipe-v2-s4"
CM5_WIPE_V2_S4_PERMISSION = "CM5_WIPE_V2_S4_5M_2816SGD"
CM5_WIPE_V2_S5_PHASE = "cm5-wipe-v2-s5"
CM5_WIPE_V2_S5_PERMISSION = "CM5_WIPE_V2_S5_5M_2560SGD"
CM5_WIPE_V2_S6_PHASE = "cm5-wipe-v2-s6"
CM5_WIPE_V2_S6_PERMISSION = "CM5_WIPE_V2_S6_4M_2304SGD"
CM5_WIPE_V3_PHASE = "cm5-wipe-v3"
CM5_WIPE_V3_PERMISSION = "CM5_WIPE_V3_R2_8M_4096SGD"
CM5_WIPE_V3_S2_PHASE = "cm5-wipe-v3-s2"
CM5_WIPE_V3_S2_PERMISSION = "CM5_WIPE_V3_S2_8M_4096SGD"
CM4_S3_ARCHIVE_SHA = "74625fea2618ea9d68ef4fe70b2c01da7219076c10a7c6ac4ff01d446708fa4e"
CM5_WIPE_R5_ARCHIVE_SHA = "24fdc4927793a72e83d9f8a4b8168d4a2b8597bb864a3678b7984204063f3460"
CM5_WIPE_S2_ARCHIVE_SHA = "1e10a0a13b8d613ae91de659a10bd195e9ea49efa26e6fcead619494000b1a7c"
CM5_WIPE_V2_ARCHIVE_SHA = "ea6911c064be24858a970decf1402d60b1aef23db0657143415e782549bd7a23"
CM5_WIPE_V2_S2_ARCHIVE_SHA = "1d4b588fa4ac879c2832c5acdfeedeae7d0ea4e537c4053fe2616d342019d3df"
CM5_WIPE_V2_S3_ARCHIVE_SHA = "d0bb0b78de83e9c0d50a9e4a09f424525794f2ec2329b0e66e8e61d9534f2996"
CM5_WIPE_V2_S4_ARCHIVE_SHA = "e592dfa981b85955dc23dc84c2db6d608d1fdde0934dfc6cbce22a020685dc55"
CM5_WIPE_V2_S5_ARCHIVE_SHA = "c809992e3c091ca25842dd46aec56926b5a18c70227f2b2297f31ff130f8424e"
CM5_WIPE_V2_S6_ARCHIVE_SHA = "2977b02c5ac50831be4a47a9499a3dcadfce559a37dded2461f0b8317537be2f"
CM5_WIPE_V3_ARCHIVE_SHA = "aae1351dd202554a8803a40fbd451eef3928d5ff47ae536636650541a40aea6a"
CM5_WIPE_R5_FINAL_PIN = dict(
    file="policy_CM5_WIPE_FINAL.npz",
    bytes=194310,
    sha256="35020293f829a6717e2a1a473995e5a2096597d9e0314a892aa33d558753d0c2",
    slot="iarl_cm5-wipe_native_once_a3089de8ab88b818410343a390e04e9babe97be6400fde9bb349eb9409cfc0ae",
    arch="cm5_wipe_cmd_skip",
)
CM5_WIPE_V2_FINAL_PIN = dict(
    file="policy_CM5_WIPE_V2_FINAL.npz",
    bytes=194322,
    sha256="06d405b3c0259a321fef472aeeebefef4a029a07c6fc0e802676bfb617dc50ca",
    slot="iarl_cm5-wipe-v2_native_once_00aa7bfa51e67fb4c883474bc6dbada8c339e26cbef5a5645881c0ce023e2d32",
    arch="cm5_wipe_cmd_skip",
)
CM5_WIPE_V2_S2_FINAL_PIN = dict(
    file="policy_CM5_WIPE_V2_S2_FINAL.npz",
    bytes=194334,
    sha256="4d218ef7e03ef31111ef664f4e9dc46af14242a0cc410224defa7c8af7c6ad9b",
    slot="iarl_cm5-wipe-v2-s2_native_once_05dfeefbfd72cc898f3a8d698878ff62daa21159f456e7335137b230e83da6dd",
    arch="cm5_wipe_cmd_skip",
)
CM5_WIPE_V2_S3_FINAL_PIN = dict(
    file="policy_CM5_WIPE_V2_S3_FINAL.npz",
    bytes=194334,
    sha256="f8598826471b332c34f6c347ecbae12af34538a45a76e259d40e1e55e296efd0",
    slot="iarl_cm5-wipe-v2-s3_native_once_45c320ec070932211fd2b92e91fbb7cd3506a616f0df9544c222a19e2eeb0aa8",
    arch="cm5_wipe_cmd_skip",
)
CM5_WIPE_V2_S4_FINAL_PIN = dict(
    file="policy_CM5_WIPE_V2_S4_FINAL.npz",
    bytes=194334,
    sha256="6f3dcf790fe926558def5d21e5b79b275f04c4b31720769b11ff938ab47093a4",
    slot="iarl_cm5-wipe-v2-s4_native_once_c684f043c68532ad50da71743b94bdb45422ec7a6b562ebb8361a9643647b3dd",
    arch="cm5_wipe_cmd_skip",
)
CM5_WIPE_V2_S5_FINAL_PIN = dict(
    file="policy_CM5_WIPE_V2_S5_FINAL.npz",
    bytes=194334,
    sha256="f7ba1f2366a3e649c76cf4dae64c577b0b035a0850f4b32cd7dc62cfa9ea76df",
    slot="iarl_cm5-wipe-v2-s5_native_once_5e0bce12ee31c8cd77304704621f67b1d2e15265c8db6f6a629af57c1e95c360",
    arch="cm5_wipe_cmd_skip",
)
CM5_WIPE_V3_FINAL_PIN = dict(
    file="policy_CM5_WIPE_V3_FINAL.npz",
    bytes=194322,
    sha256="b5acbbd5e2b0635342edbb56aacc2ef512942e576ff2eba1d7c117fab0ddf6c9",
    slot="iarl_cm5-wipe-v3_native_once_9333fa9f30b7494c526be7f760af0f57948d8fbd04ff30701aebb9b5e5a2da21",
    arch="cm5_wipe_cmd_skip",
)

# Whiteboard geometry (world frame at reset pelvis=[0,0,0.755], facing +X)
BOARD_HALF_SIZE = np.array([0.015, 0.30, 0.24], dtype=np.float64)
BOARD_NOM_CENTER = np.array([0.275, -0.14, 0.78], dtype=np.float64)  # front face x_surf = 0.260 m
BOARD_X_SURF_NOM = float(BOARD_NOM_CENTER[0] - BOARD_HALF_SIZE[0])  # 0.260 m
BOARD_FRICTION_MU = 0.45
BOARD_NO_OBJECT_X = 10.0

# Oval wiping stroke on vertical board surface during k in [56, 112) (56 controls = 1.12 s)
WIPE_START = 56
WIPE_END = 112
WIPE_Y_CENTER = -0.17
WIPE_Y_AMP = 0.09   # sweeps y in [-0.26, -0.08] m (18 cm across, 36 cm round-trip)
WIPE_Z_CENTER = 0.72
WIPE_Z_AMP = 0.045  # oval vertical span [0.675, 0.765] m (~42.5 cm total arc)
OFF_HOVER_GAP_M = 0.045

# Network & observation dimensions
ACTION_DIM = 29
WIPE_CMD_DIM = 21  # c_bar(1)+intent(1)+wave(1)+app(1)+pT(3)+hRT(3)+vT(2)+boardX(1)+cue(3)+drift(3)+clock(2)
WIPE_ACTOR_OBS_DIM = 103 + WIPE_CMD_DIM  # 124
WIPE_PRIV_DIM = 7  # f_board, unwanted, self, gap_x, yz_err, foot_L, foot_R
WIPE_CRITIC_OBS_DIM = WIPE_ACTOR_OBS_DIM + WIPE_PRIV_DIM  # 131
WIPE_HIDDEN_DIMS = (192, 96)

# Right-arm focused residual authority (0.60 rad right arm, 0.22 waist, 0.15 legs, 0.20 left arm)
WIPE_RES_CAP_RAD = np.array([0.15] * 12 + [0.22] * 3 + [0.20] * 7 + [0.60] * 7, dtype=np.float32)
WIPE_RES_EMA_BETA = 0.40
WIPE_INIT_LOG_STD = np.log(np.array([0.10] * 12 + [0.12] * 3 + [0.14] * 7 + [0.18] * 7, dtype=np.float32))
WIPE_LOG_STD_MIN = float(math.log(0.025))
WIPE_LOG_STD_MAX = float(math.log(0.35))

# 6 balanced §3.2 decoupled training modes (including WIPE_STANCE matching CPU eval)
WMODE_OFF = 0
WMODE_ON = 1
WMODE_PERT_ON = 2
WMODE_PERT_OFF = 3
WMODE_NO_OBJECT = 4
WMODE_STANCE = 5
WIPE_MODE_NAMES = ("WIPE_OFF", "WIPE_ON", "PERTURBED_ON", "PERTURBED_OFF", "NO_OBJECT", "WIPE_STANCE")
WIPE_MODE_FRACTIONS = (0.18, 0.28, 0.20, 0.14, 0.12, 0.08)
WIPE_PERTURB_X_RANGE = (-0.025, 0.025)

# PPO budget & optimization (proven CM3-S4 / CM4-S3 stack + 1-rollout critic warmup)
N_ENVS = 1024
HORIZON = 128
WIPE_ROLLOUTS = 48
WIPE_CRITIC_WARMUP_ROLLOUTS = 1
WIPE_TRANSITIONS = N_ENVS * HORIZON * WIPE_ROLLOUTS  # 6,291,456
WIPE_EPOCHS = 4
WIPE_MINIBATCHES = 16
WIPE_MAX_ADAM = WIPE_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 3,072
WIPE_LR_ACTOR_INIT = 3.0e-4
WIPE_LR_ACTOR_MIN = 1.0e-4
WIPE_LR_ACTOR_MAX = 1.5e-3
WIPE_LR_CRITIC = 3.0e-3
WIPE_SOFT_KL = 0.06
WIPE_HARD_KL = 0.35
WIPE_REWARD_SCALE = 0.02
WIPE_TARGET_FORCE_N = 6.0
WIPE_SOFT_FORCE_N = 13.0
WIPE_S2_ROLLOUTS = 44
WIPE_S2_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_S2_TRANSITIONS = N_ENVS * HORIZON * WIPE_S2_ROLLOUTS  # 5,767,168
WIPE_S2_MAX_ADAM = WIPE_S2_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 2,816
WIPE_S2_LR_ACTOR_INIT = 2.0e-4
WIPE_S2_LR_ACTOR_MIN = 8.0e-5
WIPE_S2_LR_ACTOR_MAX = 1.0e-3
WIPE_S2_INIT_STD_CAP = np.array([0.10] * 12 + [0.11] * 3 + [0.14] * 7 + [0.095] * 7, dtype=np.float32)
WIPE_S2_TARGET_FORCE_N = 6.5
WIPE_S2_SOFT_FORCE_N = 14.0
# CM5-WIPE-V2: FK-verified self-collision-free CAND_B geometry + compliant foam-eraser solref + low-lag EMA
WIPE_V2_BOARD_NOM_CENTER = np.array([0.295, -0.18, 0.80], dtype=np.float64)  # front face x_surf = 0.280 m
WIPE_V2_BOARD_X_SURF_NOM = round(float(WIPE_V2_BOARD_NOM_CENTER[0] - BOARD_HALF_SIZE[0]), 6)  # 0.280 m
WIPE_V2_SOLREF = "0.05 1.0"
WIPE_V2_START = 44
WIPE_V2_END = 116  # 72 controls = 1.44 s (0.28 m/s around 40.0 cm oval)
WIPE_V2_Y_CENTER = -0.20
WIPE_V2_Y_AMP = 0.08
WIPE_V2_Z_CENTER = 0.78
WIPE_V2_Z_AMP = 0.045
WIPE_V2_RES_CAP_RAD = np.array([0.15] * 12 + [0.22] * 3 + [0.20] * 7 + [0.70] * 7, dtype=np.float32)
WIPE_V2_RES_EMA_BETA = 0.55
WIPE_V2_INIT_LOG_STD = np.log(np.array([0.10] * 12 + [0.12] * 3 + [0.14] * 7 + [0.12] * 7, dtype=np.float32))
WIPE_V2_ROLLOUTS = 56
WIPE_V2_CRITIC_WARMUP_ROLLOUTS = 2
WIPE_V2_TRANSITIONS = N_ENVS * HORIZON * WIPE_V2_ROLLOUTS  # 7,340,032
WIPE_V2_MAX_ADAM = WIPE_V2_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 3,584
WIPE_V2_LR_ACTOR_INIT = 1.5e-4
WIPE_V2_LR_ACTOR_MIN = 8.0e-5
WIPE_V2_LR_ACTOR_MAX = 1.0e-3
# CM5-WIPE-V2-S2: warm-started polish from V2 FINAL (06d405b3...) with tighter r_arm std & active adaptive KL
WIPE_V2_S2_ROLLOUTS = 48
WIPE_V2_S2_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V2_S2_TRANSITIONS = N_ENVS * HORIZON * WIPE_V2_S2_ROLLOUTS  # 6,291,456
WIPE_V2_S2_MAX_ADAM = WIPE_V2_S2_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 3,072
WIPE_V2_S2_LR_ACTOR_INIT = 2.0e-4
WIPE_V2_S2_LR_ACTOR_MIN = 8.0e-5
WIPE_V2_S2_LR_ACTOR_MAX = 1.0e-3
WIPE_V2_S2_INIT_STD_CAP = np.array([0.10] * 12 + [0.11] * 3 + [0.14] * 7 + [0.080] * 7, dtype=np.float32)
# CM5-WIPE-V2-S3: warm-started polish from V2-S2 FINAL (4d218ef7...) with wide yz tracking & oval-gated sliding
WIPE_V2_S3_ROLLOUTS = 56
WIPE_V2_S3_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V2_S3_TRANSITIONS = N_ENVS * HORIZON * WIPE_V2_S3_ROLLOUTS  # 7,340,032
WIPE_V2_S3_MAX_ADAM = WIPE_V2_S3_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 3,584
WIPE_V2_S3_LR_ACTOR_INIT = 1.5e-4
WIPE_V2_S3_LR_ACTOR_MIN = 8.0e-5
WIPE_V2_S3_LR_ACTOR_MAX = 8.0e-4
WIPE_V2_S3_INIT_STD_FLOOR = np.array([0.0] * 22 + [0.065] * 7, dtype=np.float32)
WIPE_V2_S3_INIT_STD_CAP = np.array([0.10] * 12 + [0.11] * 3 + [0.14] * 7 + [0.085] * 7, dtype=np.float32)
# CM5-WIPE-V2-S4: final-closure warm-start from V2-S3 FINAL (f8598826...) adding global smooth force-cap guard (incl. k=116..119 retract)
WIPE_V2_S4_ROLLOUTS = 44
WIPE_V2_S4_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V2_S4_TRANSITIONS = N_ENVS * HORIZON * WIPE_V2_S4_ROLLOUTS  # 5,767,168
WIPE_V2_S4_MAX_ADAM = WIPE_V2_S4_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 2,816
WIPE_V2_S4_LR_ACTOR_INIT = 1.5e-4
WIPE_V2_S4_LR_ACTOR_MIN = 8.0e-5
WIPE_V2_S4_LR_ACTOR_MAX = 6.0e-4
WIPE_V2_S4_TARGET_FORCE_N = 6.0
WIPE_V2_S4_INIT_STD_FLOOR = np.array([0.0] * 22 + [0.050] * 7, dtype=np.float32)
WIPE_V2_S4_INIT_STD_CAP = np.array([0.095] * 12 + [0.10] * 3 + [0.12] * 7 + [0.070] * 7, dtype=np.float32)
# CM5-WIPE-V2-S5: surgical substep-min-force floor closure from V2-S4 FINAL (6f3dcf79...) to eliminate 1.5Hz micro-dips
WIPE_V2_S5_ROLLOUTS = 40
WIPE_V2_S5_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V2_S5_TRANSITIONS = N_ENVS * HORIZON * WIPE_V2_S5_ROLLOUTS  # 5,242,880
WIPE_V2_S5_MAX_ADAM = WIPE_V2_S5_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 2,560
WIPE_V2_S5_LR_ACTOR_INIT = 1.2e-4
WIPE_V2_S5_LR_ACTOR_MIN = 8.0e-5
WIPE_V2_S5_LR_ACTOR_MAX = 6.0e-4
WIPE_V2_S5_TARGET_FORCE_N = 7.5
WIPE_V2_S5_INIT_STD_FLOOR = np.array([0.0] * 22 + [0.045] * 7, dtype=np.float32)
WIPE_V2_S5_INIT_STD_CAP = np.array([0.095] * 12 + [0.10] * 3 + [0.115] * 7 + [0.065] * 7, dtype=np.float32)
# CM5-WIPE-V2-S6: tight force-envelope squeeze [2.2 N floor, 12/16 N smooth ceiling] from V2-S5 FINAL (f7ba1f23...)
WIPE_V2_S6_ROLLOUTS = 36
WIPE_V2_S6_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V2_S6_TRANSITIONS = N_ENVS * HORIZON * WIPE_V2_S6_ROLLOUTS  # 4,718,592
WIPE_V2_S6_MAX_ADAM = WIPE_V2_S6_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 2,304
WIPE_V2_S6_LR_ACTOR_INIT = 1.2e-4
WIPE_V2_S6_LR_ACTOR_MIN = 8.0e-5
WIPE_V2_S6_LR_ACTOR_MAX = 5.0e-4
WIPE_V2_S6_TARGET_FORCE_N = 6.2
WIPE_V2_S6_INIT_STD_FLOOR = np.array([0.0] * 22 + [0.038] * 7, dtype=np.float32)
WIPE_V2_S6_INIT_STD_CAP = np.array([0.092] * 12 + [0.095] * 3 + [0.115] * 7 + [0.055] * 7, dtype=np.float32)
# CM5-WIPE-V3: chest/shoulder-height wide flat-palm eraser wipe (x_surf=0.310 m, z=1.03+-0.070 m, y=-0.18+-0.11 m,
# 22x14 cm oval ~57 cm arc, OFF hover=7.5 cm), zero-mass eraser on right_wrist_yaw_link palm (proud +2.0..+2.36 cm
# over hand_collision across 0..20 deg tilt), wrist PD kp=16/kd=1.0, right_hand_collision & all other limbs in unwanted!
WIPE_V3_BOARD_HALF_SIZE = np.array([0.015, 0.32, 0.24], dtype=np.float64)
WIPE_V3_BOARD_NOM_CENTER = np.array([0.325, -0.18, 1.03], dtype=np.float64)  # front face x_surf = 0.310 m
WIPE_V3_BOARD_X_SURF_NOM = round(float(WIPE_V3_BOARD_NOM_CENTER[0] - WIPE_V3_BOARD_HALF_SIZE[0]), 6)  # 0.310 m
WIPE_V3_ERASER_POS = np.array([0.075, 0.048, 0.000], dtype=np.float64)
WIPE_V3_ERASER_HALF = np.array([0.048, 0.022, 0.034], dtype=np.float64)
WIPE_V3_WRIST_KP = 16.0
WIPE_V3_WRIST_DAMPING = 1.0
WIPE_V3_SOLREF = "0.05 1.0"
WIPE_V3_START = 40
WIPE_V3_END = 116  # 76 controls = 1.52 s (~57 cm oval arc)
WIPE_V3_Y_CENTER = -0.18
WIPE_V3_Y_AMP = 0.11
WIPE_V3_Z_CENTER = 1.03
WIPE_V3_Z_AMP = 0.070
WIPE_V3_OFF_HOVER_GAP_M = 0.075
WIPE_V3_QREF_R_ARM = np.array([-0.09, -0.11, -0.15, -0.56, -1.40, -0.04, -0.98], dtype=np.float32)
WIPE_V3_RES_CAP_RAD = np.array(
    [0.15] * 12 + [0.25] * 3 + [0.25] * 7 + [1.35, 0.90, 1.15, 1.45, 1.92, 1.35, 1.55],
    dtype=np.float32,
)
WIPE_V3_RES_EMA_BETA = 0.45
WIPE_V3_INIT_LOG_STD = np.log(np.array(
    [0.08] * 12 + [0.10] * 3 + [0.10] * 7 + [0.15, 0.12, 0.14, 0.15, 0.16, 0.14, 0.16],
    dtype=np.float32,
))
WIPE_V3_ROLLOUTS = 64
WIPE_V3_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V3_TRANSITIONS = N_ENVS * HORIZON * WIPE_V3_ROLLOUTS  # 8,388,608
WIPE_V3_MAX_ADAM = WIPE_V3_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 4,096
WIPE_V3_LR_ACTOR_INIT = 2.0e-4
WIPE_V3_LR_ACTOR_MIN = 8.0e-5
WIPE_V3_LR_ACTOR_MAX = 1.0e-3
WIPE_V3_TARGET_FORCE_N = 6.5
WIPE_V3_DEADLINE = 5400
# CM5-WIPE-V3-S2: warm-start from V3 FINAL (b5acbbd5...) on identical V3 R2 XML (0.395N parity, 0.0% zeros),
# breaking the SO(3) wrong-wrist local optimum via zero-conflict 48-pt IK wrist band (wr<=-0.80, |wp|<=0.40, wy<=-0.45),
# minimal-norm QREF_S2, smooth log-tail r_yz, palm_align-gated approach & contact/gap rewards, & right-arm std floor!
WIPE_V3_S2_QREF_R_ARM = np.array([-0.02, -0.32, -0.03, -0.62, -1.11, 0.07, -0.99], dtype=np.float32)
WIPE_V3_S2_ROLLOUTS = 64
WIPE_V3_S2_CRITIC_WARMUP_ROLLOUTS = 3
WIPE_V3_S2_TRANSITIONS = N_ENVS * HORIZON * WIPE_V3_S2_ROLLOUTS  # 8,388,608
WIPE_V3_S2_MAX_ADAM = WIPE_V3_S2_ROLLOUTS * WIPE_EPOCHS * WIPE_MINIBATCHES  # 4,096
WIPE_V3_S2_LR_ACTOR_INIT = 3.0e-4
WIPE_V3_S2_LR_ACTOR_MIN = 8.0e-5
WIPE_V3_S2_LR_ACTOR_MAX = 1.0e-3
WIPE_V3_S2_INIT_STD_FLOOR = np.array([0.0] * 22 + [0.13, 0.12, 0.13, 0.13, 0.16, 0.15, 0.16], dtype=np.float32)
WIPE_V3_S2_INIT_STD_CAP = np.array([0.085] * 12 + [0.10] * 3 + [0.105] * 7 + [0.18] * 7, dtype=np.float32)
WIPE_V3_GUARD = dict(
    root_min=0.55,
    tilt_max=35.0,
    joint_excess=0.001,
    force_excess=0.05,
    unsupported_s=0.10,
    board_force_cap_N=20.0,
    unwanted_force_cap_N=1.0,
    self_force_cap_N=1.0,
    wipe_dwell_min_controls=25,
    wipe_contact_dist_min_m=0.30,
    wipe_on_yz_rmse_max_m=0.055,
    wipe_on_palm_align_min=0.80,
    wipe_off_air_sweep_min_m=0.25,
    wipe_off_yz_rmse_max_m=0.065,
    wipe_off_gap_x_min_m=0.050,
)
WIPE_DEADLINE = 4800
GPU_CAP = 11264
OUTPUT_CAP = 128 * 1024**2
LOG_CAP = 16 * 1024**2
FREE_RESERVE = 2 * 1024**3

WIPE_GUARD = dict(
    root_min=0.55,
    tilt_max=35.0,
    joint_excess=0.001,
    force_excess=0.05,
    unsupported_s=0.10,
    board_force_cap_N=20.0,
    unwanted_force_cap_N=1.0,
    self_force_cap_N=1.0,
    wipe_dwell_min_controls=20,
    wipe_contact_dist_min_m=0.20,
    wipe_on_yz_rmse_max_m=0.055,
    wipe_off_air_sweep_min_m=0.15,
    wipe_off_yz_rmse_max_m=0.065,
)

# 7 independent CPU MuJoCo iter=50/20 evaluation modes (includes Fig. 4 Near/Nom/Far ON/OFF)
# (name, board_present, contact_intent, wave_active, board_dx_m)
WIPE_CPU_EVAL_MODES = (
    ("WIPE_STANCE", False, False, False, 0.000),
    ("WIPE_NOM_ON", True, True, True, 0.000),
    ("WIPE_NOM_OFF", True, False, True, 0.000),
    ("WIPE_NEAR_ON", True, True, True, -0.020),
    ("WIPE_NEAR_OFF", True, False, True, -0.020),
    ("WIPE_FAR_ON", True, True, True, 0.020),
    ("WIPE_FAR_OFF", True, False, True, 0.020),
)

ROBOT_OTHER_GEOMS = (
    "left_hand_collision",
    "left_thigh", "right_thigh", "left_shin", "right_shin",
    "left_foot", "right_foot", "lm2_torso_guard",
    "lm2_left_forearm_guard", "lm2_right_forearm_guard",
    "lm2_left_upperarm_guard", "lm2_right_upperarm_guard",
)


def need(ok, label):
    if not ok:
        raise RuntimeError("CM5W_" + label)


def wipe_contract():
    return dict(
        schema="IARL_CM5_WIPE_WHITEBOARD_PPO_V1",
        execution_revision="cm5_wipe_frictional_surface_v5",
        parent_cm4_s3_sha256=cm4.s3_contract_sha(),
        cm4_s3_archive_sha256=CM4_S3_ARCHIVE_SHA,
        lp1_pin=dict(n.CM_LP1_PIN),
        arch="cm5_wipe_cmd_skip",
        actor_obs_dim=WIPE_ACTOR_OBS_DIM,
        critic_obs_dim=WIPE_CRITIC_OBS_DIM,
        cmd_skip_dim=WIPE_CMD_DIM,
        action_dim=ACTION_DIM,
        hidden_dims=list(WIPE_HIDDEN_DIMS),
        res_cap_rad=[round(float(x), 4) for x in WIPE_RES_CAP_RAD],
        res_ema_beta=WIPE_RES_EMA_BETA,
        board_nom_center_m=[round(float(x), 6) for x in BOARD_NOM_CENTER],
        board_half_size_m=[round(float(x), 6) for x in BOARD_HALF_SIZE],
        board_x_surf_nom_m=BOARD_X_SURF_NOM,
        board_friction_mu=BOARD_FRICTION_MU,
        wipe_window=[WIPE_START, WIPE_END],
        wipe_oval_yz=[WIPE_Y_CENTER, WIPE_Y_AMP, WIPE_Z_CENTER, WIPE_Z_AMP],
        off_hover_gap_m=OFF_HOVER_GAP_M,
        modes=list(WIPE_MODE_NAMES),
        mode_fractions=list(WIPE_MODE_FRACTIONS),
        perturb_x_range_m=list(WIPE_PERTURB_X_RANGE),
        mjx_solver_iterations=8,
        mjx_solver_ls_iterations=8,
        cpu_eval_solver_iterations=50,
        cpu_eval_solver_ls_iterations=20,
        n_envs=N_ENVS,
        horizon=HORIZON,
        rollouts=WIPE_ROLLOUTS,
        critic_warmup_rollouts=WIPE_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_LR_ACTOR_INIT,
        hard_kl=WIPE_HARD_KL,
        training_transitions_cap=WIPE_TRANSITIONS,
        optimizer_updates_cap=WIPE_MAX_ADAM,
        target_force_N=WIPE_TARGET_FORCE_N,
        soft_force_N=WIPE_SOFT_FORCE_N,
        cpu_eval_modes=[m[0] for m in WIPE_CPU_EVAL_MODES],
        guard=dict(WIPE_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def wipe_contract_sha():
    return h.sha(h.canonical(wipe_contract()))


def wipe_s2_contract():
    """CM5-WIPE-S2 warm-started frictional-lock PPO contract (S1/R5 contract stays untouched)."""
    return dict(
        wipe_contract(),
        execution_revision="cm5_wipe_s2_warmstart_frictional_lock_v1",
        parent_wipe_r5_sha256=wipe_contract_sha(),
        wipe_r5_archive_sha256=CM5_WIPE_R5_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_R5_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in WIPE_S2_INIT_STD_CAP],
        rollouts=WIPE_S2_ROLLOUTS,
        critic_warmup_rollouts=WIPE_S2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_S2_LR_ACTOR_INIT,
        training_transitions_cap=WIPE_S2_TRANSITIONS,
        optimizer_updates_cap=WIPE_S2_MAX_ADAM,
        target_force_N=WIPE_S2_TARGET_FORCE_N,
        soft_force_N=WIPE_S2_SOFT_FORCE_N,
        smooth_force_regulation=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def wipe_s2_contract_sha():
    return h.sha(h.canonical(wipe_s2_contract()))


def wipe_v2_contract():
    """CM5-WIPE-V2: FK-verified CAND_B geometry + compliant foam-eraser solref + low-lag EMA (R5/S2 untouched)."""
    return dict(
        wipe_contract(),
        execution_revision="cm5_wipe_v2_compliant_eraser_candb_v1",
        parent_wipe_s2_sha256=wipe_s2_contract_sha(),
        wipe_s2_archive_sha256=CM5_WIPE_S2_ARCHIVE_SHA,
        board_nom_center_m=[round(float(x), 6) for x in WIPE_V2_BOARD_NOM_CENTER],
        board_x_surf_nom_m=WIPE_V2_BOARD_X_SURF_NOM,
        board_eraser_solref=WIPE_V2_SOLREF,
        wipe_window=[WIPE_V2_START, WIPE_V2_END],
        wipe_oval_yz=[WIPE_V2_Y_CENTER, WIPE_V2_Y_AMP, WIPE_V2_Z_CENTER, WIPE_V2_Z_AMP],
        res_cap_rad=[round(float(x), 4) for x in WIPE_V2_RES_CAP_RAD],
        res_ema_beta=WIPE_V2_RES_EMA_BETA,
        init_std=[round(float(math.exp(x)), 4) for x in WIPE_V2_INIT_LOG_STD],
        rollouts=WIPE_V2_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V2_LR_ACTOR_INIT,
        training_transitions_cap=WIPE_V2_TRANSITIONS,
        optimizer_updates_cap=WIPE_V2_MAX_ADAM,
        target_force_N=WIPE_S2_TARGET_FORCE_N,
        soft_force_N=WIPE_S2_SOFT_FORCE_N,
        smooth_force_regulation=True,
        require_all_7_modes_survive=True,
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def wipe_v2_contract_sha():
    return h.sha(h.canonical(wipe_v2_contract()))


def wipe_v2_s2_contract():
    """CM5-WIPE-V2-S2 warm-started polish from V2 FINAL (R5/S2/V2 contracts stay untouched)."""
    d = dict(
        wipe_v2_contract(),
        execution_revision="cm5_wipe_v2_s2_warmstart_polish_v1",
        parent_wipe_v2_sha256=wipe_v2_contract_sha(),
        wipe_v2_archive_sha256=CM5_WIPE_V2_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_V2_FINAL_PIN),
        init_std_cap=[round(float(x), 4) for x in WIPE_V2_S2_INIT_STD_CAP],
        rollouts=WIPE_V2_S2_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V2_S2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V2_S2_LR_ACTOR_INIT,
        adaptive_kl_band=[0.012, 0.028],
        training_transitions_cap=WIPE_V2_S2_TRANSITIONS,
        optimizer_updates_cap=WIPE_V2_S2_MAX_ADAM,
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def wipe_v2_s2_contract_sha():
    return h.sha(h.canonical(wipe_v2_s2_contract()))


def wipe_v2_s3_contract():
    """CM5-WIPE-V2-S3 warm-started oval-tracking & continuous-wipe polish from V2-S2 FINAL."""
    d = dict(
        wipe_v2_contract(),
        execution_revision="cm5_wipe_v2_s3_oval_track_wipe_polish_v1",
        parent_wipe_v2_s2_sha256=wipe_v2_s2_contract_sha(),
        wipe_v2_s2_archive_sha256=CM5_WIPE_V2_S2_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_V2_S2_FINAL_PIN),
        init_std_floor=[round(float(x), 4) for x in WIPE_V2_S3_INIT_STD_FLOOR],
        init_std_cap=[round(float(x), 4) for x in WIPE_V2_S3_INIT_STD_CAP],
        rollouts=WIPE_V2_S3_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V2_S3_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V2_S3_LR_ACTOR_INIT,
        adaptive_kl_band=[0.018, 0.032],
        training_transitions_cap=WIPE_V2_S3_TRANSITIONS,
        optimizer_updates_cap=WIPE_V2_S3_MAX_ADAM,
        oval_gated_slide_reward=True,
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def wipe_v2_s3_contract_sha():
    return h.sha(h.canonical(wipe_v2_s3_contract()))


def wipe_v2_s4_contract():
    """CM5-WIPE-V2-S4 warm-started final closure from V2-S3 FINAL with global smooth force-cap guard (incl. retract)."""
    d = dict(
        wipe_v2_contract(),
        execution_revision="cm5_wipe_v2_s4_global_force_guard_closure_v1",
        parent_wipe_v2_s3_sha256=wipe_v2_s3_contract_sha(),
        wipe_v2_s3_archive_sha256=CM5_WIPE_V2_S3_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_V2_S3_FINAL_PIN),
        init_std_floor=[round(float(x), 4) for x in WIPE_V2_S4_INIT_STD_FLOOR],
        init_std_cap=[round(float(x), 4) for x in WIPE_V2_S4_INIT_STD_CAP],
        target_force_N=WIPE_V2_S4_TARGET_FORCE_N,
        rollouts=WIPE_V2_S4_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V2_S4_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V2_S4_LR_ACTOR_INIT,
        adaptive_kl_band=[0.016, 0.030],
        training_transitions_cap=WIPE_V2_S4_TRANSITIONS,
        optimizer_updates_cap=WIPE_V2_S4_MAX_ADAM,
        oval_gated_slide_reward=True,
        global_smooth_force_guard=True,
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def wipe_v2_s4_contract_sha():
    return h.sha(h.canonical(wipe_v2_s4_contract()))


def wipe_v2_s5_contract():
    """CM5-WIPE-V2-S5 warm-started substep-min-force floor closure from V2-S4 FINAL (all 6 prior contracts untouched)."""
    d = dict(
        wipe_v2_contract(),
        execution_revision="cm5_wipe_v2_s5_substep_min_force_floor_v1",
        parent_wipe_v2_s4_sha256=wipe_v2_s4_contract_sha(),
        wipe_v2_s4_archive_sha256=CM5_WIPE_V2_S4_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_V2_S4_FINAL_PIN),
        init_std_floor=[round(float(x), 4) for x in WIPE_V2_S5_INIT_STD_FLOOR],
        init_std_cap=[round(float(x), 4) for x in WIPE_V2_S5_INIT_STD_CAP],
        target_force_N=WIPE_V2_S5_TARGET_FORCE_N,
        rollouts=WIPE_V2_S5_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V2_S5_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V2_S5_LR_ACTOR_INIT,
        adaptive_kl_band=[0.016, 0.030],
        training_transitions_cap=WIPE_V2_S5_TRANSITIONS,
        optimizer_updates_cap=WIPE_V2_S5_MAX_ADAM,
        oval_gated_slide_reward=True,
        global_smooth_force_guard=True,
        substep_min_force_floor_reward=True,
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def wipe_v2_s5_contract_sha():
    return h.sha(h.canonical(wipe_v2_s5_contract()))


def wipe_v2_s6_contract():
    """CM5-WIPE-V2-S6 tight force-envelope closure from V2-S5 FINAL (all 7 prior contracts untouched)."""
    d = dict(
        wipe_v2_contract(),
        execution_revision="cm5_wipe_v2_s6_tight_force_envelope_v1",
        parent_wipe_v2_s5_sha256=wipe_v2_s5_contract_sha(),
        wipe_v2_s5_archive_sha256=CM5_WIPE_V2_S5_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_V2_S5_FINAL_PIN),
        init_std_floor=[round(float(x), 4) for x in WIPE_V2_S6_INIT_STD_FLOOR],
        init_std_cap=[round(float(x), 4) for x in WIPE_V2_S6_INIT_STD_CAP],
        target_force_N=WIPE_V2_S6_TARGET_FORCE_N,
        rollouts=WIPE_V2_S6_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V2_S6_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V2_S6_LR_ACTOR_INIT,
        adaptive_kl_band=[0.015, 0.028],
        training_transitions_cap=WIPE_V2_S6_TRANSITIONS,
        optimizer_updates_cap=WIPE_V2_S6_MAX_ADAM,
        oval_gated_slide_reward=True,
        global_smooth_force_guard=True,
        substep_min_force_floor_reward=True,
        tight_force_ceiling_knees_N=[12.0, 16.0],
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def wipe_v2_s6_contract_sha():
    return h.sha(h.canonical(wipe_v2_s6_contract()))


def wipe_v3_contract():
    """CM5-WIPE-V3: chest-height wide 22x14cm flat-palm eraser wipe with zero fingertip/limb board clipping (all 8 prior contracts untouched)."""
    return dict(
        wipe_contract(),
        execution_revision="cm5_wipe_v3_chest_flat_palm_eraser_zero_clip_r2",
        parent_wipe_v2_s6_sha256=wipe_v2_s6_contract_sha(),
        wipe_v2_s6_archive_sha256=CM5_WIPE_V2_S6_ARCHIVE_SHA,
        board_half_size_m=[round(float(x), 6) for x in WIPE_V3_BOARD_HALF_SIZE],
        board_nom_center_m=[round(float(x), 6) for x in WIPE_V3_BOARD_NOM_CENTER],
        board_x_surf_nom_m=WIPE_V3_BOARD_X_SURF_NOM,
        board_eraser_solref=WIPE_V3_SOLREF,
        eraser_pos_m=[round(float(x), 6) for x in WIPE_V3_ERASER_POS],
        eraser_half_m=[round(float(x), 6) for x in WIPE_V3_ERASER_HALF],
        wrist_pd_kp_damping=[WIPE_V3_WRIST_KP, WIPE_V3_WRIST_DAMPING],
        right_hand_collision_classified_unwanted=True,
        wipe_window=[WIPE_V3_START, WIPE_V3_END],
        wipe_oval_yz=[WIPE_V3_Y_CENTER, WIPE_V3_Y_AMP, WIPE_V3_Z_CENTER, WIPE_V3_Z_AMP],
        off_hover_gap_m=WIPE_V3_OFF_HOVER_GAP_M,
        res_cap_rad=[round(float(x), 4) for x in WIPE_V3_RES_CAP_RAD],
        res_ema_beta=WIPE_V3_RES_EMA_BETA,
        init_std=[round(float(math.exp(x)), 4) for x in WIPE_V3_INIT_LOG_STD],
        qref_r_arm_rad=[round(float(x), 4) for x in WIPE_V3_QREF_R_ARM],
        rollouts=WIPE_V3_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V3_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V3_LR_ACTOR_INIT,
        adaptive_kl_band=[0.016, 0.032],
        training_transitions_cap=WIPE_V3_TRANSITIONS,
        optimizer_updates_cap=WIPE_V3_MAX_ADAM,
        target_force_N=WIPE_V3_TARGET_FORCE_N,
        smooth_force_regulation=True,
        oval_gated_slide_reward=True,
        global_smooth_force_guard=True,
        substep_min_force_floor_reward=True,
        tight_force_ceiling_knees_N=[13.0, 17.0],
        flat_palm_orientation_reward=True,
        require_all_7_modes_survive=True,
        guard=dict(WIPE_V3_GUARD),
        runtime_authorized=False,
    )


@functools.lru_cache(maxsize=None)
def wipe_v3_contract_sha():
    return h.sha(h.canonical(wipe_v3_contract()))


def wipe_v3_s2_contract():
    """CM5-WIPE-V3-S2 warm-started SO(3) flat-palm & contact closure from V3 FINAL (all 9 prior contracts untouched)."""
    d = dict(
        wipe_v3_contract(),
        execution_revision="cm5_wipe_v3_s2_so3_flat_palm_contact_closure_v1",
        parent_wipe_v3_sha256=wipe_v3_contract_sha(),
        wipe_v3_archive_sha256=CM5_WIPE_V3_ARCHIVE_SHA,
        init_policy_pin=dict(CM5_WIPE_V3_FINAL_PIN),
        init_std_floor=[round(float(x), 4) for x in WIPE_V3_S2_INIT_STD_FLOOR],
        init_std_cap=[round(float(x), 4) for x in WIPE_V3_S2_INIT_STD_CAP],
        qref_r_arm_rad=[round(float(x), 4) for x in WIPE_V3_S2_QREF_R_ARM],
        rollouts=WIPE_V3_S2_ROLLOUTS,
        critic_warmup_rollouts=WIPE_V3_S2_CRITIC_WARMUP_ROLLOUTS,
        lr_actor_init=WIPE_V3_S2_LR_ACTOR_INIT,
        adaptive_kl_band=[0.020, 0.038],
        training_transitions_cap=WIPE_V3_S2_TRANSITIONS,
        optimizer_updates_cap=WIPE_V3_S2_MAX_ADAM,
        wrist_flat_palm_band_rad=[-0.80, 0.40, -0.45],
        smooth_log_tail_yz_reward=True,
        palm_align_gated_approach_and_contact=True,
        runtime_authorized=False,
    )
    d.pop("init_std", None)
    return d


@functools.lru_cache(maxsize=None)
def wipe_v3_s2_contract_sha():
    return h.sha(h.canonical(wipe_v3_s2_contract()))


def phase_sha(phase):
    if phase == CM5_WIPE_PHASE:
        return wipe_contract_sha()
    if phase == CM5_WIPE_S2_PHASE:
        return wipe_s2_contract_sha()
    if phase == CM5_WIPE_V2_PHASE:
        return wipe_v2_contract_sha()
    if phase == CM5_WIPE_V2_S2_PHASE:
        return wipe_v2_s2_contract_sha()
    if phase == CM5_WIPE_V2_S3_PHASE:
        return wipe_v2_s3_contract_sha()
    if phase == CM5_WIPE_V2_S4_PHASE:
        return wipe_v2_s4_contract_sha()
    if phase == CM5_WIPE_V2_S5_PHASE:
        return wipe_v2_s5_contract_sha()
    if phase == CM5_WIPE_V2_S6_PHASE:
        return wipe_v2_s6_contract_sha()
    if phase == CM5_WIPE_V3_PHASE:
        return wipe_v3_contract_sha()
    if phase == CM5_WIPE_V3_S2_PHASE:
        return wipe_v3_s2_contract_sha()
    need(False, "UNKNOWN_PHASE_" + str(phase))


def permission_token(phase):
    if phase == CM5_WIPE_PHASE:
        return CM5_WIPE_PERMISSION
    if phase == CM5_WIPE_S2_PHASE:
        return CM5_WIPE_S2_PERMISSION
    if phase == CM5_WIPE_V2_PHASE:
        return CM5_WIPE_V2_PERMISSION
    if phase == CM5_WIPE_V2_S2_PHASE:
        return CM5_WIPE_V2_S2_PERMISSION
    if phase == CM5_WIPE_V2_S3_PHASE:
        return CM5_WIPE_V2_S3_PERMISSION
    if phase == CM5_WIPE_V2_S4_PHASE:
        return CM5_WIPE_V2_S4_PERMISSION
    if phase == CM5_WIPE_V2_S5_PHASE:
        return CM5_WIPE_V2_S5_PERMISSION
    if phase == CM5_WIPE_V2_S6_PHASE:
        return CM5_WIPE_V2_S6_PERMISSION
    if phase == CM5_WIPE_V3_PHASE:
        return CM5_WIPE_V3_PERMISSION
    if phase == CM5_WIPE_V3_S2_PHASE:
        return CM5_WIPE_V3_S2_PERMISSION
    need(False, "UNKNOWN_PHASE_" + str(phase))


def slot_path(root, phase):
    return Path(root) / f"iarl_{phase}_native_once_{phase_sha(phase)}"


def source_admission(head):
    cm4exp.source_admission(head)
    p = Path(__file__).resolve()
    need(n.git(n.ROOT, "hash-object", str(p)) == n.git(n.ROOT, "rev-parse", "HEAD:research/cmul/cm5_wipe.py"), "SOURCE_FILE_cm5_wipe.py")


# ---------------------------------------------------------------------------
# Pure-NumPy Wipe Reference Trajectory, Obs, Actor, Contact, & Reward Kernels
# ---------------------------------------------------------------------------

def _wipe_cfg(v2=False, v3=False):
    if v3:
        return dict(
            start=WIPE_V3_START, end=WIPE_V3_END, app_start=12,
            yc=WIPE_V3_Y_CENTER, ay=WIPE_V3_Y_AMP, zc=WIPE_V3_Z_CENTER, az=WIPE_V3_Z_AMP,
            board_center=WIPE_V3_BOARD_NOM_CENTER, board_half=WIPE_V3_BOARD_HALF_SIZE,
            x_surf_nom=WIPE_V3_BOARD_X_SURF_NOM, off_hover_gap_m=WIPE_V3_OFF_HOVER_GAP_M,
            res_cap=WIPE_V3_RES_CAP_RAD, ema_beta=WIPE_V3_RES_EMA_BETA,
            init_log_std=WIPE_V3_INIT_LOG_STD,
        )
    if v2:
        return dict(
            start=WIPE_V2_START, end=WIPE_V2_END, app_start=12,
            yc=WIPE_V2_Y_CENTER, ay=WIPE_V2_Y_AMP, zc=WIPE_V2_Z_CENTER, az=WIPE_V2_Z_AMP,
            board_center=WIPE_V2_BOARD_NOM_CENTER, board_half=BOARD_HALF_SIZE,
            x_surf_nom=WIPE_V2_BOARD_X_SURF_NOM, off_hover_gap_m=OFF_HOVER_GAP_M,
            res_cap=WIPE_V2_RES_CAP_RAD, ema_beta=WIPE_V2_RES_EMA_BETA,
            init_log_std=WIPE_V2_INIT_LOG_STD,
        )
    return dict(
        start=WIPE_START, end=WIPE_END, app_start=16,
        yc=WIPE_Y_CENTER, ay=WIPE_Y_AMP, zc=WIPE_Z_CENTER, az=WIPE_Z_AMP,
        board_center=BOARD_NOM_CENTER, board_half=BOARD_HALF_SIZE,
        x_surf_nom=BOARD_X_SURF_NOM, off_hover_gap_m=OFF_HOVER_GAP_M,
        res_cap=WIPE_RES_CAP_RAD, ema_beta=WIPE_RES_EMA_BETA,
        init_log_std=WIPE_INIT_LOG_STD,
    )


def wipe_target_yz_np(step_t, *, v2=False, v3=False):
    """Smooth oval wiping trajectory (y_ref, z_ref, vy_ref, vz_ref) in world frame."""
    c = _wipe_cfg(v2, v3)
    t = float(step_t)
    if t < c["start"] or t >= c["end"]:
        return c["yc"] - c["ay"], c["zc"], 0.0, 0.0
    dt_tot = float(c["end"] - c["start"]) * 0.02
    omega = 2.0 * math.pi / dt_tot
    ang = 2.0 * math.pi * (t - c["start"]) / float(c["end"] - c["start"])
    y = c["yc"] - c["ay"] * math.cos(ang)
    z = c["zc"] + c["az"] * math.sin(ang)
    vy = c["ay"] * omega * math.sin(ang)
    vz = c["az"] * omega * math.cos(ang)
    return float(y), float(z), float(vy), float(vz)


def wipe_app_alpha_np(step_t, wave_active, *, v2=False, v3=False):
    if not bool(wave_active):
        return 0.0
    c = _wipe_cfg(v2, v3)
    t = float(step_t)
    if t < float(c["app_start"]):
        return 0.0
    if t < float(c["start"]):
        u = max(0.0, min(1.0, (t - float(c["app_start"] - 1)) / float(c["start"] - c["app_start"])))
        return u * u * (3.0 - 2.0 * u)
    if t < float(c["end"]):
        return 1.0
    u = max(0.0, min(1.0, (127.0 - t) / float(HORIZON - c["end"])))
    return u * u * (3.0 - 2.0 * u)


def wipe_cue_np(step_t, wave_active, *, v2=False, v3=False):
    if not bool(wave_active):
        return np.zeros(3, dtype=np.float32)
    c = _wipe_cfg(v2, v3)
    alpha = wipe_app_alpha_np(step_t, True, v2=v2, v3=v3)
    is_wipe = 1.0 if (c["start"] <= step_t < c["end"]) else 0.0
    is_act = 1.0 if (c["app_start"] <= step_t < c["end"]) else 0.0
    return np.array([alpha, is_wipe, is_act], dtype=np.float32)


def build_wipe_actor_obs_np(
    obs_103, lp1_mean, lp1_std, contact_intent, wave_active, obj_present, step_t,
    pelvis_pos, imu_mat_9, hand_r_pos, x_surf,
    qpos_root_xy, yaw, ref_xy, ref_yaw, *, v2=False, v3=False,
):
    """Build 124D proprioception-only actor observation (103D LP1 + 21D wipe cmd_skip)."""
    c = _wipe_cfg(v2, v3)
    norm_103 = (np.asarray(obs_103, dtype=np.float32) - np.asarray(lp1_mean, dtype=np.float32)) / np.asarray(lp1_std, dtype=np.float32)
    R = np.asarray(imu_mat_9, dtype=np.float64).reshape(3, 3)
    pel = np.asarray(pelvis_pos, dtype=np.float64)
    hr = np.asarray(hand_r_pos, dtype=np.float64)
    op = bool(obj_present)
    ci = bool(contact_intent) and op
    wa = bool(wave_active)
    in_wipe = c["start"] <= int(step_t) < c["end"]

    c_bar = 1.0 if (ci and in_wipe) else 0.0
    intent_f = 1.0 if ci else 0.0
    wave_f = 1.0 if wa else 0.0
    app_f = wipe_app_alpha_np(step_t, wa, v2=v2, v3=v3)
    yr, zr, vyr, vzr = wipe_target_yz_np(step_t, v2=v2, v3=v3)
    x_tgt = float(x_surf) if op else c["x_surf_nom"]
    tgt_w = np.array([x_tgt, yr, zr], dtype=np.float64)
    if wa:
        p_t = ((R.T @ (tgt_w - pel)) / 0.5).astype(np.float32)
        h_rt = ((R.T @ (tgt_w - hr)) / 0.3).astype(np.float32)
        v_t = np.array([vyr / 0.5, vzr / 0.5], dtype=np.float32)
    else:
        p_t = np.zeros(3, dtype=np.float32)
        h_rt = np.zeros(3, dtype=np.float32)
        v_t = np.zeros(2, dtype=np.float32)
    bx_obs = float(np.clip((float(x_surf) - c["x_surf_nom"]) / 0.05, -2.0, 2.0)) if op else 0.0
    cue = wipe_cue_np(step_t, wa, v2=v2, v3=v3)
    dx_w = float(ref_xy[0] - qpos_root_xy[0])
    dy_w = float(ref_xy[1] - qpos_root_xy[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_l = cy * dx_w + sy * dy_w
    dy_l = -sy * dx_w + cy * dy_w
    dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
    drift = np.array([dx_l / 0.1, dy_l / 0.1, dyaw / 0.2], dtype=np.float32)
    t_frac = float(np.clip(step_t / float(HORIZON), 0.0, 1.0))
    clock = np.array([t_frac, 1.0 - t_frac], dtype=np.float32)
    cmd_21 = np.concatenate([
        np.array([c_bar, intent_f, wave_f, app_f], dtype=np.float32),
        p_t, h_rt, v_t, np.array([bx_obs], dtype=np.float32), cue, drift, clock,
    ])
    return np.concatenate([norm_103, cmd_21]).astype(np.float32)


def init_wipe_params_np(seed=26022101, *, v2=False, v3=False):
    rng = np.random.default_rng(seed)

    def _lin(din, dout, scale):
        w = rng.normal(0.0, scale / math.sqrt(din), size=(din, dout)).astype(np.float32)
        return dict(w=w, b=np.zeros(dout, dtype=np.float32))

    pol = dict(
        layers={
            "0": _lin(WIPE_ACTOR_OBS_DIM, WIPE_HIDDEN_DIMS[0], math.sqrt(2.0)),
            "1": _lin(WIPE_HIDDEN_DIMS[0] + WIPE_CMD_DIM, WIPE_HIDDEN_DIMS[1], math.sqrt(2.0)),
            "2": dict(w=np.zeros((WIPE_HIDDEN_DIMS[1] + WIPE_CMD_DIM, ACTION_DIM), dtype=np.float32), b=np.zeros(ACTION_DIM, dtype=np.float32)),
        },
        log_std=_wipe_cfg(v2, v3)["init_log_std"].astype(np.float32).copy(),
    )
    val = {
        "0": _lin(WIPE_CRITIC_OBS_DIM, WIPE_HIDDEN_DIMS[0], math.sqrt(2.0)),
        "1": _lin(WIPE_HIDDEN_DIMS[0], WIPE_HIDDEN_DIMS[1], math.sqrt(2.0)),
        "2": _lin(WIPE_HIDDEN_DIMS[1], 1, 1.0),
    }
    return dict(policy=pol, value=val)


def wipe_actor_with_hidden_np(policy_params, actor_obs_124):
    x = np.asarray(actor_obs_124, dtype=np.float32)
    cmd = x[..., 103:]
    ly = policy_params["layers"]
    h0 = np.tanh(x @ ly["0"]["w"] + ly["0"]["b"]).astype(np.float32)
    h1 = np.tanh(np.concatenate([h0, cmd], axis=-1) @ ly["1"]["w"] + ly["1"]["b"]).astype(np.float32)
    mu = (np.concatenate([h1, cmd], axis=-1) @ ly["2"]["w"] + ly["2"]["b"]).astype(np.float32)
    ls = np.clip(np.asarray(policy_params["log_std"], dtype=np.float32), WIPE_LOG_STD_MIN, WIPE_LOG_STD_MAX)
    return mu, ls.astype(np.float32), h0, h1


def load_wipe_checkpoint_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        need(meta.get("arch") == "cm5_wipe_cmd_skip", "CKPT_ARCH")
        shapes = (
            (WIPE_ACTOR_OBS_DIM, WIPE_HIDDEN_DIMS[0]),
            (WIPE_HIDDEN_DIMS[0] + WIPE_CMD_DIM, WIPE_HIDDEN_DIMS[1]),
            (WIPE_HIDDEN_DIMS[1] + WIPE_CMD_DIM, ACTION_DIM),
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


def load_wipe_init_policy(args, pin=CM5_WIPE_R5_FINAL_PIN):
    p = getattr(args, "wipe_init_policy", None)
    need(p is not None, "MISSING_WIPE_INIT_POLICY")
    p = Path(p)
    need(p.is_file() and not p.is_symlink(), "WIPE_INIT_POLICY_FILE")
    b_len = int(p.stat().st_size)
    sha_v = n.raw_sha(p)
    need(b_len == int(pin["bytes"]) and sha_v == pin["sha256"], "WIPE_INIT_POLICY_PIN")
    pol, meta = load_wipe_checkpoint_npz(p)
    need(meta.get("arch") == pin["arch"], "WIPE_INIT_POLICY_ARCH")
    return pol, meta, dict(file=p.name, bytes=b_len, sha256=sha_v, arch=meta.get("arch"))


def hand_board_gap_np(geom_xpos, geom_xmat, hand_gid, x_surf, *, v3=False):
    """Signed air gap (m) from right eraser box (v3) or right_hand_collision capsule (v1/v2) front surface to board x=x_surf."""
    hc = np.asarray(geom_xpos[hand_gid], dtype=np.float64)
    R = np.asarray(geom_xmat[hand_gid], dtype=np.float64).reshape(3, 3)
    if v3:
        x_front = (
            hc[0]
            + abs(R[0, 0]) * float(WIPE_V3_ERASER_HALF[0])
            + abs(R[0, 1]) * float(WIPE_V3_ERASER_HALF[1])
            + abs(R[0, 2]) * float(WIPE_V3_ERASER_HALF[2])
        )
        return float(x_surf - x_front)
    ax = R[:, 2]
    x_front = hc[0] + 0.025 * abs(ax[0]) + 0.050
    return float(x_surf - x_front)


def mjx_board_contacts(xp, geom, address, dim, dist, margin, efc_force, board_gid, hand_r_gid, floor_gid, left_foot_gid, right_foot_gid):
    """Exact pyramidal condim=1/3 contact decoder for board <-> right_hand vs unwanted/self/feet."""
    ncon = geom.shape[0]
    g0 = geom[:, 0]; g1 = geom[:, 1]
    active = (address >= 0) & (dist < margin) & (g0 >= 0) & (g1 >= 0)
    efc_len = efc_force.shape[0]
    idx = xp.maximum(address, 0)
    a0 = xp.minimum(idx, efc_len - 1)
    a1 = xp.minimum(idx + 1, efc_len - 1)
    a2 = xp.minimum(idx + 2, efc_len - 1)
    a3 = xp.minimum(idx + 3, efc_len - 1)
    f1 = xp.maximum(efc_force[a0], 0.0)
    f3 = xp.maximum(efc_force[a0], 0.0) + xp.maximum(efc_force[a1], 0.0) + xp.maximum(efc_force[a2], 0.0) + xp.maximum(efc_force[a3], 0.0)
    # Tangential friction magnitude estimate for condim=3 pyramidal facets (mu * (|f0-f1| + |f2-f3|))
    ft3 = xp.abs(efc_force[a0] - efc_force[a1]) + xp.abs(efc_force[a2] - efc_force[a3])
    valid_dim = (dim == 1) | (dim == 3)
    normal_f = xp.where(active & (dim == 3), f3, xp.where(active & (dim == 1), f1, 0.0))
    tang_f = xp.where(active & (dim == 3), BOARD_FRICTION_MU * ft3, 0.0)
    ok = xp.all(xp.isfinite(efc_force)) & xp.all((~active) | valid_dim)

    is_board = (g0 == board_gid) | (g1 == board_gid)
    is_hand_r = (g0 == hand_r_gid) | (g1 == hand_r_gid)
    is_floor = (g0 == floor_gid) | (g1 == floor_gid)
    is_lf = (g0 == left_foot_gid) | (g1 == left_foot_gid)
    is_rf = (g0 == right_foot_gid) | (g1 == right_foot_gid)

    m_intended = active & is_board & is_hand_r
    m_unw = active & is_board & (~is_hand_r)
    m_self = active & (~is_board) & (~is_floor)
    m_fl = active & is_floor & is_lf
    m_fr = active & is_floor & is_rf

    f_board = xp.sum(xp.where(m_intended, normal_f, 0.0))
    f_tang = xp.sum(xp.where(m_intended, tang_f, 0.0))
    f_unw = xp.sum(xp.where(m_unw, normal_f, 0.0))
    f_self = xp.sum(xp.where(m_self, normal_f, 0.0))
    f_fl = xp.sum(xp.where(m_fl, normal_f, 0.0))
    f_fr = xp.sum(xp.where(m_fr, normal_f, 0.0))
    sup = (f_fl > 1.0).astype(xp.int32) + (f_fr > 1.0).astype(xp.int32)
    return f_board, f_tang, f_unw, f_self, f_fl, f_fr, sup, ok


def make_wipe_env_specs(n_envs=N_ENVS):
    """Balanced 6-mode §3.2 assignment returning (modes, contact_intent, wave_active, obj_present)."""
    counts = [int(round(f * n_envs)) for f in WIPE_MODE_FRACTIONS]
    counts[-1] = n_envs - sum(counts[:-1])
    modes = np.empty(n_envs, dtype=np.int32)
    ci = np.zeros(n_envs, dtype=np.int32)
    wa = np.ones(n_envs, dtype=np.int32)
    op = np.ones(n_envs, dtype=np.int32)
    pos = 0
    for m_id, cnt in enumerate(counts):
        sl = slice(pos, pos + cnt)
        modes[sl] = m_id
        if m_id in (WMODE_ON, WMODE_PERT_ON):
            ci[sl] = 1
        elif m_id == WMODE_NO_OBJECT:
            op[sl] = 0
        elif m_id == WMODE_STANCE:
            wa[sl] = 0
            op[sl] = 0
        pos += cnt
    return modes, ci, wa, op


def wipe_step_reward_np(
    contact_intent, wave_active, obj_present, step_t,
    gap_x, yz_err, step_slide_m, f_mean, f_max, n_ge1, dwell_cur,
    unwanted_max, self_max, foot_sup_min, foot_slip_rmse,
    root_z_min, tilt_max_deg, jnt_ex_max, dx_l, dy_l, dyaw, delta_q, prev_delta_q,
    *, s2=False, v2=False, v2_s3=False, v2_s4=False, v2_s5=False, v2_s6=False, v3=False, v3_s2=False,
    fex_max=0.0, f_min=0.0, palm_align=1.0, finger_up=1.0, arm_q_rms=0.0, arm_r_qvel_msq=0.0, q_r_arm=None,
):
    """Pure-NumPy CM5-A Wipe Whiteboard reward (matching JAX step_single bit-for-bit)."""
    v3 = bool(v3 or v3_s2)
    c = _wipe_cfg(v2 or v2_s3 or v2_s4 or v2_s5 or v2_s6, v3=v3)
    smooth = bool(s2 or v2 or v2_s3 or v2_s4 or v2_s5 or v2_s6 or v3)
    wide_yz = bool(v2_s3 or v2_s4 or v2_s5 or v2_s6)
    ci = bool(contact_intent) and bool(obj_present)
    wa = bool(wave_active)
    op = bool(obj_present)
    in_app = c["app_start"] <= step_t < c["start"]
    in_wipe = c["start"] <= step_t < c["end"]
    all_ge1 = 1.0 if n_ge1 >= 10 else 0.0
    any_ge1 = 1.0 if n_ge1 > 0 else 0.0
    hover_gap = float(c["off_hover_gap_m"])
    dq_arr = np.asarray(delta_q, dtype=np.float64)
    prev_dq_arr = np.asarray(prev_delta_q, dtype=np.float64)

    if v3_s2:
        qr = WIPE_V3_S2_QREF_R_ARM if q_r_arm is None else np.asarray(q_r_arm, dtype=np.float64)
        p_wr = float(np.clip((float(qr[4]) + 0.80) / 0.80, 0.0, 2.0))
        p_wp = float(np.clip((abs(float(qr[5])) - 0.40) / 0.60, 0.0, 2.0))
        p_wy = float(np.clip((float(qr[6]) + 0.45) / 0.80, 0.0, 2.0))
        r_yz = (
            5.0 * math.exp(-float(yz_err) / 0.050)
            + 4.0 * (1.0 - float(np.clip(float(yz_err) / 0.22, 0.0, 1.0)))
            - 2.2 * math.log(1.0 + max(0.0, float(yz_err) - 0.050) / 0.050)
        )
        r_orient = (
            6.5 * float(np.clip(float(palm_align), -1.0, 1.0))
            + 3.0 * float(np.clip((float(palm_align) - 0.70) / 0.25, 0.0, 1.0))
            + 2.5 * float(np.clip(float(finger_up), -1.0, 1.0))
            + 2.4 * math.exp(-float(arm_q_rms) / 0.70)
            - 8.0 * p_wr - 6.0 * p_wp - 8.0 * p_wy
        )
    elif v3:
        r_yz = (
            5.0 * math.exp(-float(yz_err) / 0.050)
            + 4.0 * (1.0 - float(np.clip(float(yz_err) / 0.16, 0.0, 1.0)))
            - 4.0 * max(0.0, float(yz_err) - 0.050) / 0.05
        )
        r_orient = (
            4.0 * float(np.clip(float(palm_align), -1.0, 1.0))
            + 2.5 * float(np.clip(float(finger_up), -1.0, 1.0))
            + 2.8 * math.exp(-float(arm_q_rms) / 0.70)
        )
    elif wide_yz:
        r_yz = (
            5.0 * math.exp(-float(yz_err) / 0.045)
            + 4.0 * (1.0 - float(np.clip(float(yz_err) / 0.14, 0.0, 1.0)))
            - 4.0 * max(0.0, float(yz_err) - 0.045) / 0.05
        )
        r_orient = 0.0
    else:
        r_yz = (
            (3.5 * math.exp(-float(yz_err) / 0.030) + 1.5 * (1.0 - float(np.clip(float(yz_err) / 0.15, 0.0, 1.0))))
            if smooth else
            (2.5 * math.exp(-float(yz_err) / 0.035) + 1.5 * (1.0 - float(np.clip(float(yz_err) / 0.15, 0.0, 1.0))))
        )
        r_orient = 0.0
    r_task = 0.0
    if not wa:
        r_task = 1.5 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * float(np.mean(np.square(dq_arr)))
    elif not op:
        # NO_OBJECT: track the same wave cleanly in free air at nominal hover depth
        if in_app or in_wipe:
            r_task = r_yz + r_orient + (2.0 if v3 else 1.5) * math.exp(-abs(gap_x - hover_gap) / 0.030)
        else:
            r_task = 0.8 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.030 * 0.030))
    elif ci:
        if in_app:
            if v3_s2:
                u_app = float(np.clip((step_t - float(c["app_start"])) / float(c["start"] - c["app_start"]), 0.0, 1.0))
                flat_app = float(np.clip((float(palm_align) - 0.35) / 0.45, 0.0, 1.0))
                g_ref = hover_gap - (hover_gap - 0.008) * u_app * flat_app
                r_task = (
                    r_yz + r_orient
                    + 2.4 * math.exp(-abs(gap_x - g_ref) / 0.030)
                    + 2.0 * (1.0 - float(np.clip(abs(gap_x - g_ref) / 0.14, 0.0, 1.0)))
                    - 2.0 * max(0.0, f_max - 8.0) / 8.0
                )
            elif v3:
                g_ref = hover_gap - (hover_gap - 0.005) * float(np.clip((step_t - float(c["app_start"])) / float(c["start"] - c["app_start"]), 0.0, 1.0))
                r_task = r_yz + r_orient + 1.8 * math.exp(-abs(gap_x - g_ref) / 0.030) - 2.0 * max(0.0, f_max - 8.0) / 8.0
            else:
                g_ref = 0.045 - 0.040 * float(np.clip((step_t - float(c["app_start"])) / float(c["start"] - c["app_start"]), 0.0, 1.0))
                r_task = r_yz + 1.8 * math.exp(-abs(gap_x - g_ref) / 0.025) - 2.0 * max(0.0, f_max - 8.0) / 8.0
        elif in_wipe:
            if v3_s2:
                flat_pull = float(np.clip((float(palm_align) - 0.30) / 0.45, 0.05, 1.0))
                flat_con = float(np.clip((float(palm_align) - 0.50) / 0.38, 0.15, 1.0))
                yz_gate = float(np.clip(1.0 - max(0.0, float(yz_err) - 0.060) / 0.14, 0.25, 1.0))
                slide_w = 10.0 * math.exp(-float(yz_err) / 0.065)
                r_task = (
                    r_yz + r_orient
                    + (
                        3.5 * (1.0 - float(np.clip(max(0.0, gap_x) / 0.14, 0.0, 1.0)))
                        + 4.0 * math.exp(-max(0.0, gap_x) / 0.025)
                    ) * flat_pull
                    + (
                        1.0 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                        + 4.5 * float(np.clip(f_min / 2.2, 0.0, 1.0))
                        + 3.0 * (float(n_ge1) / 10.0)
                        + 3.5 * all_ge1
                        + 2.5 * math.exp(-((f_mean - WIPE_V3_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                        + 0.36 * float(min(int(dwell_cur), 56)) * all_ge1
                        + slide_w * float(np.clip(step_slide_m / 0.008, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                    ) * flat_con * yz_gate
                )
            elif v3:
                slide_w = 10.0 * math.exp(-float(yz_err) / 0.065)
                r_task = (
                    r_yz + r_orient
                    + 0.6 * math.exp(-max(0.0, gap_x) / 0.012)
                    + 1.0 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                    + 4.5 * float(np.clip(f_min / 2.2, 0.0, 1.0))
                    + 3.0 * (float(n_ge1) / 10.0)
                    + 3.5 * all_ge1
                    + 2.5 * math.exp(-((f_mean - WIPE_V3_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                    + 0.36 * float(min(int(dwell_cur), 56)) * all_ge1
                    + slide_w * float(np.clip(step_slide_m / 0.008, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                )
            elif v2_s6:
                slide_w = 9.0 * math.exp(-float(yz_err) / 0.065)
                r_task = (
                    r_yz
                    + 0.6 * math.exp(-max(0.0, gap_x) / 0.012)
                    + 1.0 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                    + 4.0 * float(np.clip(f_min / 2.2, 0.0, 1.0))
                    + 3.0 * (float(n_ge1) / 10.0)
                    + 3.5 * all_ge1
                    + 2.5 * math.exp(-((f_mean - WIPE_V2_S6_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                    + 0.36 * float(min(int(dwell_cur), 48)) * all_ge1
                    + slide_w * float(np.clip(step_slide_m / 0.006, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                )
            elif v2_s5:
                slide_w = 9.0 * math.exp(-float(yz_err) / 0.065)
                r_task = (
                    r_yz
                    + 0.6 * math.exp(-max(0.0, gap_x) / 0.012)
                    + 1.0 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                    + 4.5 * float(np.clip(f_min / 2.8, 0.0, 1.0))
                    + 3.0 * (float(n_ge1) / 10.0)
                    + 3.5 * all_ge1
                    + 2.5 * math.exp(-((f_mean - WIPE_V2_S5_TARGET_FORCE_N) / 3.0) ** 2) * any_ge1
                    + 0.36 * float(min(int(dwell_cur), 48)) * all_ge1
                    + slide_w * float(np.clip(step_slide_m / 0.006, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                )
            elif v2_s4:
                slide_w = 9.0 * math.exp(-float(yz_err) / 0.065)
                r_task = (
                    r_yz
                    + 0.6 * math.exp(-max(0.0, gap_x) / 0.012)
                    + 1.0 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                    + 3.0 * (float(n_ge1) / 10.0)
                    + 3.5 * all_ge1
                    + 2.5 * math.exp(-((f_mean - WIPE_V2_S4_TARGET_FORCE_N) / 3.0) ** 2) * any_ge1
                    + 0.32 * float(min(int(dwell_cur), 44)) * all_ge1
                    + slide_w * float(np.clip(step_slide_m / 0.006, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                )
            elif smooth:
                slide_w = 7.5 * math.exp(-float(yz_err) / 0.060) if v2_s3 else 5.5
                r_task = (
                    r_yz
                    + 0.6 * math.exp(-max(0.0, gap_x) / 0.012)
                    + 1.0 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                    + 3.0 * (float(n_ge1) / 10.0)
                    + 3.5 * all_ge1
                    + 2.5 * math.exp(-((f_mean - WIPE_S2_TARGET_FORCE_N) / 3.0) ** 2) * any_ge1
                    + 0.22 * float(min(int(dwell_cur), 32)) * all_ge1
                    + slide_w * float(np.clip(step_slide_m / 0.006 if (v2 or v2_s3) else step_slide_m / 0.008, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                    - 2.0 * max(0.0, f_max - WIPE_S2_SOFT_FORCE_N) / 6.0
                    - 2.0 * max(0.0, f_max - 20.0) / 5.0
                )
            else:
                r_task = (
                    r_yz
                    + 1.5 * math.exp(-max(0.0, gap_x) / 0.015)
                    + 0.8 * float(np.clip(f_mean / 1.5, 0.0, 1.0))
                    + 2.5 * (float(n_ge1) / 10.0)
                    + 2.5 * all_ge1
                    + 1.8 * math.exp(-((f_mean - WIPE_TARGET_FORCE_N) / 2.5) ** 2) * any_ge1
                    + 0.15 * float(min(int(dwell_cur), 24)) * all_ge1
                    + 3.0 * float(np.clip(step_slide_m / 0.008, 0.0, 1.2)) * (float(n_ge1) / 10.0)
                    - 2.5 * max(0.0, f_max - WIPE_SOFT_FORCE_N) / 5.0
                )
        elif step_t >= c["end"] + 4:
            r_task = 1.5 * float(np.clip(gap_x / (0.065 if v3 else 0.045), 0.0, 1.0)) - 8.0 * (1.0 if f_max >= 0.5 else 0.0)
        else:
            pen_pre = step_t < c["app_start"]
            r_task = 0.8 * float(np.clip(gap_x / 0.025, 0.0, 1.0)) - 2.0 * (1.0 if (pen_pre and f_max >= 0.5) else 0.0)
    else:
        # WIPE_OFF: track EXACT SAME (y_ref, z_ref) wave while hovering off board with ZERO contact!
        if in_app or in_wipe:
            if v3:
                r_task = (
                    r_yz + r_orient
                    + 2.5 * math.exp(-abs(gap_x - hover_gap) / 0.025)
                    + 1.5 * float(np.clip(gap_x / 0.055, 0.0, 1.0))
                    - 4.0 * (1.0 if f_max >= 0.2 else 0.0)
                    - 8.0 * (1.0 if f_max >= 1.0 else 0.0)
                )
            else:
                r_task = (
                    r_yz
                    + 2.0 * math.exp(-abs(gap_x - OFF_HOVER_GAP_M) / 0.025)
                    + 1.2 * float(np.clip(gap_x / 0.030, 0.0, 1.0))
                    - 4.0 * (1.0 if f_max >= 0.2 else 0.0)
                    - 8.0 * (1.0 if f_max >= 1.0 else 0.0)
                )
        else:
            r_task = (
                1.2 * float(np.clip(gap_x / (0.055 if v3 else 0.035), 0.0, 1.0))
                - 4.0 * (1.0 if f_max >= 0.2 else 0.0)
                - 8.0 * (1.0 if f_max >= 1.0 else 0.0)
            )

    drift_m = math.sqrt(dx_l * dx_l + dy_l * dy_l)
    if v3:
        ddq_d = dq_arr - prev_dq_arr
        ddq_pen = 0.04 * float(np.sum(np.square(ddq_d[:22]))) + 0.25 * float(np.sum(np.square(ddq_d[22:29]))) + 0.02 * float(arm_r_qvel_msq)
    else:
        ddq_pen = 0.04 * float(np.sum(np.square(dq_arr - prev_dq_arr)))
    r_stab = (
        1.2 * math.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
        + 0.8 * math.exp(-((tilt_max_deg / 10.0) ** 2))
        + 0.3 * math.exp(-((dyaw / 0.10) ** 2))
        + 0.4 * (1.0 if foot_sup_min >= 2 else 0.0)
        - 1.5 * float(foot_slip_rmse)
        - 2.0 * max(0.0, float(tilt_max_deg) - 5.0) / 5.0
        - 2.5 * max(0.0, drift_m - 0.045) / 0.05
        - ddq_pen
        - 0.005 * float(np.sum(np.square(dq_arr)))
    )
    r_safe = (
        -8.0 * (1.0 if unwanted_max >= 0.5 else 0.0)
        - 8.0 * (1.0 if self_max >= 0.5 else 0.0)
        - (
            (4.0 * max(0.0, f_max - 13.0) / 4.0 + 10.0 * max(0.0, f_max - 17.0) / 3.0)
            if v3 else
            (
                (4.0 * max(0.0, f_max - 12.0) / 4.0 + 10.0 * max(0.0, f_max - 16.0) / 3.0)
                if v2_s6 else
                (
                    (3.0 * max(0.0, f_max - 14.5) / 5.0 + 6.0 * max(0.0, f_max - 18.5) / 3.5)
                    if v2_s5 else
                    (
                        (3.5 * max(0.0, f_max - 13.0) / 5.0 + 6.0 * max(0.0, f_max - 18.0) / 4.0)
                        if v2_s4 else
                        (0.0 if smooth else 6.0 * (1.0 if f_max > 20.0 else 0.0))
                    )
                )
            )
        )
        - 12.0 * (1.0 if (root_z_min < 0.55 or tilt_max_deg > 35.0) else 0.0)
        - 6.0 * (1.0 if jnt_ex_max > 0.001 else 0.0)
        - 6.0 * (1.0 if fex_max > 0.05 else 0.0)
    )
    return float(r_task + r_stab + r_safe)


def wipe_cpu_eval_disposition(rows, *, phase=CM5_WIPE_PHASE):
    by = {r["mode"]: r for r in rows}
    if phase in (CM5_WIPE_V2_PHASE, CM5_WIPE_V2_S2_PHASE, CM5_WIPE_V2_S3_PHASE, CM5_WIPE_V2_S4_PHASE, CM5_WIPE_V2_S5_PHASE, CM5_WIPE_V2_S6_PHASE, CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE):
        req = tuple(m[0] for m in WIPE_CPU_EVAL_MODES)
    else:
        req = ("WIPE_STANCE", "WIPE_NOM_ON", "WIPE_NOM_OFF")
    if not all(k in by for k in req):
        return "HOLD_CM5_WIPE"
    if not all(by[k]["survived"] for k in req):
        return "HOLD_CM5_WIPE"
    on = by["WIPE_NOM_ON"]; off = by["WIPE_NOM_OFF"]
    if phase in (CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE):
        ok = (
            on["hold_dwell"] >= WIPE_V3_GUARD["wipe_dwell_min_controls"]
            and on["contact_wipe_dist_m"] >= WIPE_V3_GUARD["wipe_contact_dist_min_m"]
            and on["wipe_yz_rmse_m"] <= WIPE_V3_GUARD["wipe_on_yz_rmse_max_m"]
            and on["board_force_peak"] <= WIPE_V3_GUARD["board_force_cap_N"]
            and on.get("palm_align_mean", 0.0) >= WIPE_V3_GUARD["wipe_on_palm_align_min"]
            and off["fp_controls"] == 0
            and off["board_force_peak"] < 1.0
            and off["air_sweep_dist_m"] >= WIPE_V3_GUARD["wipe_off_air_sweep_min_m"]
            and off["wipe_yz_rmse_m"] <= WIPE_V3_GUARD["wipe_off_yz_rmse_max_m"]
            and off["wipe_gap_x_mean_m"] >= WIPE_V3_GUARD["wipe_off_gap_x_min_m"]
        )
        pass_lbl = "CM5_WIPE_V3_S2_PASS_REVIEW" if phase == CM5_WIPE_V3_S2_PHASE else "CM5_WIPE_V3_PASS_REVIEW"
        return pass_lbl if ok else "HOLD_CM5_WIPE"
    ok = (
        on["hold_dwell"] >= WIPE_GUARD["wipe_dwell_min_controls"]
        and on["contact_wipe_dist_m"] >= WIPE_GUARD["wipe_contact_dist_min_m"]
        and on["wipe_yz_rmse_m"] <= WIPE_GUARD["wipe_on_yz_rmse_max_m"]
        and on["board_force_peak"] <= WIPE_GUARD["board_force_cap_N"]
        and off["fp_controls"] == 0
        and off["board_force_peak"] < 1.0
        and off["air_sweep_dist_m"] >= WIPE_GUARD["wipe_off_air_sweep_min_m"]
        and off["wipe_yz_rmse_m"] <= WIPE_GUARD["wipe_off_yz_rmse_max_m"]
    )
    if phase == CM5_WIPE_V2_S6_PHASE:
        pass_lbl = "CM5_WIPE_V2_S6_PASS_REVIEW"
    elif phase == CM5_WIPE_V2_S5_PHASE:
        pass_lbl = "CM5_WIPE_V2_S5_PASS_REVIEW"
    elif phase == CM5_WIPE_V2_S4_PHASE:
        pass_lbl = "CM5_WIPE_V2_S4_PASS_REVIEW"
    elif phase == CM5_WIPE_V2_S3_PHASE:
        pass_lbl = "CM5_WIPE_V2_S3_PASS_REVIEW"
    elif phase == CM5_WIPE_V2_S2_PHASE:
        pass_lbl = "CM5_WIPE_V2_S2_PASS_REVIEW"
    elif phase == CM5_WIPE_V2_PHASE:
        pass_lbl = "CM5_WIPE_V2_PASS_REVIEW"
    elif phase == CM5_WIPE_S2_PHASE:
        pass_lbl = "CM5_WIPE_S2_PASS_REVIEW"
    else:
        pass_lbl = "CM5_WIPE_PASS_REVIEW"
    return pass_lbl if ok else "HOLD_CM5_WIPE"


# ---------------------------------------------------------------------------
# MuJoCo XML Builder (Vertical Mocap Whiteboard, nq=36, nv=35, nu=29)
# ---------------------------------------------------------------------------

def build_cm5_wipe_xml_blobs(args, plan, *, presence=True, v2=False, v3=False):
    """Build cm5_wipe_robot.xml & cm5_wipe_scene.xml with mocap vertical whiteboard (& v3 palm eraser)."""
    cfg = _wipe_cfg(v2, v3)
    _, compiled, meshes, variants = n.cm_inputs(args, plan)
    vkey = "object" if presence else "no_object"
    rob = ET.fromstring(variants[vkey]["cm2_robot.xml"])
    scn = ET.fromstring(variants[vkey]["cm2_scene.xml"])

    for m_el in rob.findall(".//asset/mesh"):
        name = Path(m_el.get("file")).name
        need(name in meshes, "MESH_MAPPING")
        m_el.set("file", str(meshes[name]))

    if v3:
        # Stiff, overdamped wrist PD for flat-palm wiping torque resistance (rho=0.966 < 1 under eulerdamp=disable)
        w_def = rob.find(".//default[@class='wrist']")
        need(w_def is not None, "WRIST_DEFAULT")
        w_pos = w_def.find("position")
        w_jnt = w_def.find("joint")
        need(w_pos is not None and w_jnt is not None, "WRIST_DEFAULT_ELS")
        w_pos.set("kp", f"{WIPE_V3_WRIST_KP:g}")
        w_jnt.set("damping", f"{WIPE_V3_WRIST_DAMPING:g}")
        # Zero-mass foam whiteboard eraser mounted on right_wrist_yaw_link palm (+2.0..+2.36 cm proud of hand_collision!)
        r_wy = rob.find(".//body[@name='right_wrist_yaw_link']")
        need(r_wy is not None, "MISSING_RIGHT_WRIST_YAW")
        ET.SubElement(r_wy, "geom", dict(
            name="cm5_eraser", type="box", mass="0",
            pos=" ".join(f"{v:.6f}" for v in WIPE_V3_ERASER_POS),
            size=" ".join(f"{v:.6f}" for v in WIPE_V3_ERASER_HALF),
            contype="0", conaffinity="0", rgba="0.18 0.48 0.86 1.0",
        ))
        ET.SubElement(r_wy, "geom", dict(
            name="cm5_eraser_felt", type="box", mass="0", group="2",
            pos=f"{WIPE_V3_ERASER_POS[0]:.6f} {WIPE_V3_ERASER_POS[1] + WIPE_V3_ERASER_HALF[1] - 0.002:.6f} {WIPE_V3_ERASER_POS[2]:.6f}",
            size=f"{WIPE_V3_ERASER_HALF[0] - 0.002:.6f} 0.002000 {WIPE_V3_ERASER_HALF[2] - 0.002:.6f}",
            contype="0", conaffinity="0", rgba="0.16 0.18 0.22 1.0",
        ))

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
        bcenter = cfg["board_center"]
        bhalf = cfg["board_half"]
        bpos = " ".join(f"{v:.6f}" for v in bcenter)
        bsz = " ".join(f"{v:.6f}" for v in bhalf)
        board_body = ET.SubElement(wb, "body", dict(name="cm5_board_body", mocap="true", pos=bpos))
        ET.SubElement(board_body, "geom", dict(
            name="cm5_board", type="box", size=bsz, contype="0", conaffinity="0",
            rgba="0.94 0.96 0.98 0.92",
        ))
        ET.SubElement(board_body, "geom", dict(
            name="cm5_board_frame", type="box",
            size=f"{bhalf[0]*0.8:.6f} {bhalf[1]+0.015:.6f} {bhalf[2]+0.015:.6f}",
            pos=f"{bhalf[0]*0.5:.6f} 0 0", contype="0", conaffinity="0",
            rgba="0.24 0.30 0.38 1",
        ))
        if v3:
            # Visual-only rear outer stand legs reaching floor (x_world>=0.315 m behind board, >18 cm clear of feet)
            st_hz = float(bcenter[2]) * 0.5
            for sy, nm in ((bhalf[1] - 0.005, "L"), (-(bhalf[1] - 0.005), "R")):
                ET.SubElement(board_body, "geom", dict(
                    name=f"cm5_board_stand_{nm}", type="box", group="2",
                    size=f"0.015000 0.015000 {st_hz:.6f}",
                    pos=f"0.025000 {sy:.6f} {-st_hz:.6f}",
                    contype="0", conaffinity="0", rgba="0.24 0.28 0.34 1",
                ))
        if contact is None:
            contact = ET.SubElement(rob, "contact")
        fric = f"{BOARD_FRICTION_MU:.2f} {BOARD_FRICTION_MU:.2f} .005 .0001 .0001"
        p0_attr = dict(
            name="cm5_wipe_pair_0", geom1="cm5_board",
            geom2=("cm5_eraser" if v3 else "right_hand_collision"),
            condim="3", friction=fric, margin="0", gap="0",
        )
        if v2 or v3:
            p0_attr["solref"] = WIPE_V3_SOLREF if v3 else WIPE_V2_SOLREF
        ET.SubElement(contact, "pair", p0_attr)
        unw_geoms = (("right_hand_collision",) + ROBOT_OTHER_GEOMS) if v3 else ROBOT_OTHER_GEOMS
        for idx, gname in enumerate(unw_geoms, start=1):
            ET.SubElement(contact, "pair", dict(
                name=f"cm5_wipe_pair_{idx}", geom1="cm5_board", geom2=gname,
                condim="3", friction=fric, margin="0", gap="0",
            ))

    for inc in scn.findall("include"):
        if inc.get("file") == "cm2_robot.xml":
            inc.set("file", "cm5_wipe_robot.xml")
    return ET.tostring(rob, encoding="utf-8"), ET.tostring(scn, encoding="utf-8"), compiled


def _dry_compile_wipe_xml(args, plan, *, v2=False, v3=False):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "PLAN_MUJOCO_VERSION")
    out = {}
    with tempfile.TemporaryDirectory(prefix="cm5_wipe_xml_") as td:
        td_p = Path(td)
        for presence in (True, False):
            sub = td_p / ("board" if presence else "no_board")
            sub.mkdir(mode=0o700)
            rob_b, scn_b, _ = build_cm5_wipe_xml_blobs(args, plan, presence=presence, v2=v2, v3=v3)
            (sub / "cm5_wipe_robot.xml").write_bytes(rob_b)
            (sub / "cm5_wipe_scene.xml").write_bytes(scn_b)
            m = mujoco.MjModel.from_xml_path(str(sub / "cm5_wipe_scene.xml"))
            need(int(m.nq) == 36 and int(m.nv) == 35 and int(m.nu) == ACTION_DIM, "PLAN_XML_DIMS")
            if v3:
                need(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cm5_eraser") >= 0, "PLAN_ERASER_GEOM")
            if presence:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cm5_board_body")
                need(bid >= 0 and int(m.body_mocapid[bid]) == 0, "PLAN_MOCAP_ID")
            out["board" if presence else "no_board"] = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nmocap=int(m.nmocap))
    return out


# ---------------------------------------------------------------------------
# Independent Native CPU MuJoCo 3.2.7 (iter=50/20) Evaluation
# ---------------------------------------------------------------------------

def wipe_cpu_contacts(mj, model, data, board_gid, hand_r_gid, feet, floor_gid):
    f_board = f_unw = f_self = 0.0
    foot_seen = set()
    has_board_hand = False
    w = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if board_gid >= 0 and ((g1 == board_gid and g2 == hand_r_gid) or (g2 == board_gid and g1 == hand_r_gid)):
            has_board_hand = True
        mj.mj_contactForce(model, data, i, w)
        fn = float(max(0.0, w[0]))
        if fn <= 0.0:
            continue
        if board_gid >= 0 and (g1 == board_gid or g2 == board_gid):
            other = g2 if g1 == board_gid else g1
            if other == hand_r_gid:
                f_board += fn
            else:
                f_unw += fn
        elif g1 == floor_gid or g2 == floor_gid:
            other = g2 if g1 == floor_gid else g1
            if other in feet and fn > 1.0:
                foot_seen.add(other)
        else:
            f_self += fn
    return f_board, f_unw, len(foot_seen), f_self, has_board_hand


def compile_wipe_cpu_eval(args, plan, ep, *, presence=True, v2=False, v3=False):
    import mujoco
    need(mujoco.__version__ == "3.2.7", "CPU_EVAL_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_wipe_xml_blobs(args, plan, presence=presence, v2=v2, v3=v3)
    (ep / "cm5_wipe_robot.xml").write_bytes(rob_b)
    (ep / "cm5_wipe_scene.xml").write_bytes(scn_b)
    model = mujoco.MjModel.from_xml_path(str(ep / "cm5_wipe_scene.xml"))
    model.opt.iterations = 50
    model.opt.ls_iterations = 20
    ids = dict(
        board=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_board") if presence else -1,
        board_mocap=int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cm5_board_body")]) if presence else -1,
        hand_r=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_eraser" if v3 else "right_hand_collision"),
        left_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        right_foot=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
        floor=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        imu_site=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis"),
    )
    return mujoco, model, ids, np.asarray(c["jnt_range"])[1:], np.asarray(c["jnt_actfrcrange"])[1:, 1]


def run_wipe_cpu_eval_episode(args, plan, ep, lp1_mat, wipe_policy, mode_spec, *, collect_probe=False, v2=False, v3=False):
    c = _wipe_cfg(v2, v3)
    mode_name, presence, contact_intent, wave_active, board_dx = mode_spec
    mj, model, ids, lim, eff = compile_wipe_cpu_eval(args, plan, ep, presence=presence, v2=v2, v3=v3)
    data = mj.MjData(model)
    data.qpos[:] = plan["cm2"]["qpos_reset"]
    data.qvel[:] = 0.0
    if presence:
        data.mocap_pos[ids["board_mocap"]] = c["board_center"] + np.array([board_dx, 0.0, 0.0])
        data.mocap_quat[ids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(model, data)

    x_surf = c["x_surf_nom"] + float(board_dx)
    lp1_mean = lp1_mat["norm"]["mean"]["state"]
    lp1_std = lp1_mat["norm"]["std"]["state"]
    default = lp1_mat["default"]
    foot_ids = (ids["left_foot"], ids["right_foot"])
    vel6 = np.zeros(6)
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])

    phase_vec = np.array([0.0, np.pi], dtype=np.float32)
    history = np.zeros(ACTION_DIM, dtype=np.float32)
    prev_dq = np.zeros(ACTION_DIM, dtype=np.float32)
    unst = 0
    end_reason = "HORIZON"

    obs_l, h0_l, h1_l, ref_l, gt_l = [], [], [], [], []
    dw_cur = dw_max = fp_ctrls = 0
    board_peak = unw_peak = self_peak = tilt_peak = 0.0
    rz_min = 10.0
    slip_sq_sum = 0.0
    slip_n = 0
    contact_wipe_dist = 0.0
    air_sweep_dist = 0.0
    impulse_Ns = 0.0
    yz_errs = []
    gap_xs = []
    palm_aligns = []
    prev_hr_yz = None
    ctrl_done = 0

    for k in range(HORIZON):
        sens = n.cm_sensors(mj, model, data)
        obs_103 = n.cm_r38_observation(data.qpos, data.qvel, sens, default, phase_vec, history, command=None)
        base_raw = lp1_mat["act"](obs_103)
        pelvis_pos = data.site_xpos[ids["imu_site"]].copy()
        hr_pos = data.geom_xpos[ids["hand_r"]].copy()
        yaw = n.cm_yaw(data.qpos[3:7])

        actor_obs = build_wipe_actor_obs_np(
            obs_103, lp1_mean, lp1_std, contact_intent, wave_active, presence, k,
            pelvis_pos, sens["imu_matrix"], hr_pos, x_surf,
            data.qpos[:2], yaw, ref_xy, ref_yaw, v2=v2, v3=v3,
        )
        mu, _, h0, h1 = wipe_actor_with_hidden_np(wipe_policy, actor_obs)
        target, effective, delta_q = cm3.cm3_apply_action_np(
            base_raw, mu, default, lim, res_cap=c["res_cap"], prev_dq=prev_dq, ema_beta=c["ema_beta"]
        )
        prev_dq = delta_q.copy()

        sub_fb = []
        term = None
        for _ in range(10):
            data.ctrl[:] = target
            mj.mj_step(model, data)
            fb, unw, sup, sf, _ = wipe_cpu_contacts(mj, model, data, ids["board"], ids["hand_r"], foot_ids, ids["floor"])
            tilt = n.tilt_deg(data.qpos[3:7])
            reason, _, _ = n.violation("cm2", float(data.qpos[2]), tilt, data.qpos[7:36], lim, data.qfrc_actuator[6:35], eff)
            unst = 0 if sup else unst + 1
            if fb > WIPE_GUARD["board_force_cap_N"]:
                reason = reason or "CONTACT_FORCE_CAP"
            if unw > 1.0 or sf > 1.0 or ((not contact_intent) and fb > 1.0):
                reason = reason or "UNINTENDED_CONTACT"
            if unst * 0.002 >= WIPE_GUARD["unsupported_s"]:
                reason = reason or "FOOT_SUPPORT_LOST"
            for fid in foot_ids:
                mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, fid, vel6, 0)
                if sup > 0:
                    slip_sq_sum += float(np.sum(vel6[3:5] ** 2))
                    slip_n += 1
            sub_fb.append(fb)
            board_peak = max(board_peak, fb); unw_peak = max(unw_peak, unw)
            self_peak = max(self_peak, sf); tilt_peak = max(tilt_peak, tilt)
            rz_min = min(rz_min, float(data.qpos[2]))
            if reason is not None:
                term = reason
                break

        ctrl_done += 1
        hr_now = data.geom_xpos[ids["hand_r"]].copy()
        gap_x = hand_board_gap_np(data.geom_xpos, data.geom_xmat, ids["hand_r"], x_surf, v3=v3) if presence else 0.5
        yr, zr, _, _ = wipe_target_yz_np(k, v2=v2, v3=v3)
        yz_err = math.hypot(float(hr_now[1] - yr), float(hr_now[2] - zr))
        fb_mean = float(np.mean(sub_fb)) if sub_fb else 0.0
        n_ge1 = sum(1 for v in sub_fb if v >= 1.0)
        in_wipe = c["start"] <= k < c["end"]

        if collect_probe:
            obs_l.append(actor_obs); h0_l.append(h0); h1_l.append(h1)
            ref_l.append(1 if (contact_intent and in_wipe) else 0)
            gt_l.append(1 if fb_mean >= 1.0 else 0)

        if in_wipe:
            yz_errs.append(yz_err)
            gap_xs.append(gap_x)
            palm_aligns.append(float(np.asarray(data.geom_xmat[ids["hand_r"]], dtype=np.float64).reshape(3, 3)[0, 1]))
            impulse_Ns += float(np.sum(sub_fb)) * 0.002
            dw_cur = dw_cur + 1 if n_ge1 == 10 else 0
            dw_max = max(dw_max, dw_cur)
            cur_yz = np.array([hr_now[1], hr_now[2]], dtype=np.float64)
            if prev_hr_yz is not None:
                step_d = float(np.linalg.norm(cur_yz - prev_hr_yz))
                air_sweep_dist += step_d
                if fb_mean >= 1.0:
                    contact_wipe_dist += step_d
            prev_hr_yz = cur_yz
        else:
            prev_hr_yz = None

        if (not contact_intent) and any(v >= 1.0 for v in sub_fb):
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
        wave_active=bool(wave_active),
        board_dx_m=float(board_dx),
        survived=(end_reason == "HORIZON"),
        reason=end_reason,
        actual_controls=ctrl_done,
        hold_dwell=int(dw_max),
        contact_wipe_dist_m=float(contact_wipe_dist),
        air_sweep_dist_m=float(air_sweep_dist),
        wipe_yz_rmse_m=float(math.sqrt(float(np.mean(np.square(yz_errs))))) if yz_errs else 0.0,
        wipe_gap_x_mean_m=float(np.mean(gap_xs)) if gap_xs else 0.0,
        palm_align_mean=float(np.mean(palm_aligns)) if palm_aligns else 0.0,
        contact_impulse_Ns=float(impulse_Ns),
        fp_controls=int(fp_ctrls),
        board_force_peak=float(board_peak),
        unwanted_peak=float(unw_peak),
        self_force_peak=float(self_peak),
        root_tilt_max=float(tilt_peak),
        root_height_min=float(rz_min),
        foot_slip_rmse=float(math.sqrt(slip_sq_sum / max(1, slip_n))),
    )
    pdata = None
    if collect_probe:
        gt = np.asarray(gt_l, dtype=np.int32)
        pdata = dict(
            mode=mode_name,
            obs_124=np.asarray(obs_l, dtype=np.float32),
            h0_192=np.asarray(h0_l, dtype=np.float32),
            h1_96=np.asarray(h1_l, dtype=np.float32),
            ref=np.asarray(ref_l, dtype=np.int32),
            gt=gt,
        )
    return summary, pdata


def run_wipe_linear_probe(probe_eps):
    """§4.6 Table 4 Linear Probe on Wipe Whiteboard CPU evaluation trajectories (stratified by ON/OFF)."""
    active_eps = [e for e in probe_eps if e["mode"] != "WIPE_STANCE"]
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
        obs_proprio_103=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_124")[:, :103], ytr, _cat(te, "obs_124")[:, :103], yte),
        obs_124=cm4exp.fit_eval_linear_probe_np(_cat(tr, "obs_124"), ytr, _cat(te, "obs_124"), yte),
        layer2_96=cm4exp.fit_eval_linear_probe_np(_cat(tr, "h1_96"), ytr, _cat(te, "h1_96"), yte),
        n_train=int(len(ytr)),
        n_test=int(len(yte)),
    )


# ---------------------------------------------------------------------------
# MJX Model Compilation, Live Solver Parity Gate, & JAX PPO Engine
# ---------------------------------------------------------------------------

def _compile_mjx_wipe_model(args, plan, work_dir, *, v2=False, v3=False):
    import mujoco
    from mujoco import mjx
    need(mujoco.__version__ == "3.2.7", "MJX_MUJOCO_VERSION")
    rob_b, scn_b, c = build_cm5_wipe_xml_blobs(args, plan, presence=True, v2=v2, v3=v3)
    (work_dir / "cm5_wipe_robot.xml").write_bytes(rob_b)
    (work_dir / "cm5_wipe_scene.xml").write_bytes(scn_b)
    mj_model = mujoco.MjModel.from_xml_path(str(work_dir / "cm5_wipe_scene.xml"))
    mj_model.opt.iterations = 8
    mj_model.opt.ls_iterations = 8
    mjx_model = mjx.put_model(mj_model)
    s_lin = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "local_linvel_pelvis")
    s_gyr = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro_pelvis")
    s_lf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_global_linvel")
    s_rf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_global_linvel")
    ids = dict(
        board=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_board"),
        board_mocap=int(mj_model.body_mocapid[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cm5_board_body")]),
        hand_r=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cm5_eraser" if v3 else "right_hand_collision"),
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


def _make_jax_wipe_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, *, s2=False, v2=False, v2_s3=False, v2_s4=False, v2_s5=False, v2_s6=False, v3=False, v3_s2=False):
    v3 = bool(v3 or v3_s2)
    cfg = _wipe_cfg(v2 or v2_s3 or v2_s4 or v2_s5 or v2_s6, v3=v3)
    smooth = bool(s2 or v2 or v2_s3 or v2_s4 or v2_s5 or v2_s6 or v3)
    wide_yz = bool(v2_s3 or v2_s4 or v2_s5 or v2_s6)
    w_start = int(cfg["start"])
    w_end = int(cfg["end"])
    app_start = int(cfg["app_start"])
    w_yc = float(cfg["yc"]); w_ay = float(cfg["ay"]); w_zc = float(cfg["zc"]); w_az = float(cfg["az"])
    x_surf_nom = float(cfg["x_surf_nom"])
    hover_gap = float(cfg["off_hover_gap_m"])
    ema_beta = float(cfg["ema_beta"])
    q_r_arm_ref = jp.asarray(WIPE_V3_S2_QREF_R_ARM if v3_s2 else WIPE_V3_QREF_R_ARM, dtype=jp.float32)
    qpos0 = jp.asarray(plan["cm2"]["qpos_reset"], dtype=jp.float32)
    qvel0 = jp.zeros((35,), dtype=jp.float32)
    default_pose = jp.asarray(lp1_mat["default"], dtype=jp.float32)
    lp1_mean = jp.asarray(lp1_mat["norm"]["mean"]["state"], dtype=jp.float32)
    lp1_std = jp.asarray(lp1_mat["norm"]["std"]["state"], dtype=jp.float32)
    lp1_layers = tuple((jp.asarray(w, dtype=jp.float32), jp.asarray(b, dtype=jp.float32)) for w, b in lp1_mat["layers"])
    lim_lo = jp.asarray(lim[:, 0], dtype=jp.float32)
    lim_hi = jp.asarray(lim[:, 1], dtype=jp.float32)
    eff_cap = jp.asarray(eff, dtype=jp.float32)
    res_cap = jp.asarray(cfg["res_cap"], dtype=jp.float32)
    ref_xy = qpos0[:2]
    ref_yaw = jp.float32(n.cm_yaw(plan["cm2"]["qpos_reset"][3:7]))
    board_nom = jp.asarray(cfg["board_center"], dtype=jp.float32)
    base_data = mjx.make_data(mj_model)
    base_data = mjx.forward(mjx_model, base_data.replace(
        qpos=qpos0, qvel=qvel0, ctrl=default_pose,
        mocap_pos=board_nom.reshape(1, 3),
        mocap_quat=jp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jp.float32),
    ))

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
        ls = jp.clip(pol["log_std"], WIPE_LOG_STD_MIN, WIPE_LOG_STD_MAX)
        return mu, jp.broadcast_to(ls, mu.shape)

    def critic_val(val_p, c_obs):
        z = c_obs
        for i in range(3):
            z = z @ val_p[str(i)]["w"] + val_p[str(i)]["b"]
            if i < 2:
                z = jp.tanh(z)
        return z[..., 0]

    def _wipe_tgt_jax(step_t):
        t = step_t.astype(jp.float32)
        in_w = (step_t >= w_start) & (step_t < w_end)
        ang = 2.0 * math.pi * (t - float(w_start)) / float(w_end - w_start)
        omega = 2.0 * math.pi / (float(w_end - w_start) * 0.02)
        y = jp.where(in_w, w_yc - w_ay * jp.cos(ang), w_yc - w_ay)
        z = jp.where(in_w, w_zc + w_az * jp.sin(ang), w_zc)
        vy = jp.where(in_w, w_ay * omega * jp.sin(ang), jp.float32(0.0))
        vz = jp.where(in_w, w_az * omega * jp.cos(ang), jp.float32(0.0))
        return y, z, vy, vz

    def _app_alpha_jax(step_t, wa_b):
        t = step_t.astype(jp.float32)
        u_up = jp.clip((t - float(app_start - 1)) / float(w_start - app_start), 0.0, 1.0)
        a_up = u_up * u_up * (3.0 - 2.0 * u_up)
        u_dn = jp.clip((127.0 - t) / float(HORIZON - w_end), 0.0, 1.0)
        a_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
        val = jp.where(t < float(app_start), 0.0, jp.where(t < float(w_start), a_up, jp.where(t < float(w_end), 1.0, a_dn)))
        return jp.where(wa_b, val, jp.float32(0.0))

    def _gap_x_jax(d, x_surf):
        hc = d.geom_xpos[ids["hand_r"]]
        R_h = d.geom_xmat[ids["hand_r"]].reshape(3, 3)
        if v3:
            x_front = (
                hc[0]
                + jp.abs(R_h[0, 0]) * jp.float32(WIPE_V3_ERASER_HALF[0])
                + jp.abs(R_h[0, 1]) * jp.float32(WIPE_V3_ERASER_HALF[1])
                + jp.abs(R_h[0, 2]) * jp.float32(WIPE_V3_ERASER_HALF[2])
            )
            return x_surf - x_front
        ax = R_h[:, 2]
        return x_surf - (hc[0] + 0.025 * jp.abs(ax[0]) + 0.050)

    def _build_obs(d, ci, wa, op, x_surf, step_t, ph, hist, cached_c=None):
        linvel = d.sensordata[ids["linvel_adr"] : ids["linvel_adr"] + 3]
        gyro = d.sensordata[ids["gyro_adr"] : ids["gyro_adr"] + 3]
        R = d.site_xmat[ids["imu_site"]].reshape(3, 3)
        grav = R.T @ jp.array([0.0, 0.0, -1.0], dtype=jp.float32)
        obs_103 = jp.concatenate([
            linvel, gyro, grav, jp.zeros(3, dtype=jp.float32),
            d.qpos[7:36] - default_pose, d.qvel[6:35], hist, jp.cos(ph), jp.sin(ph),
        ])
        norm_103 = (obs_103 - lp1_mean) / lp1_std
        op_b = op > 0; ci_b = (ci > 0) & op_b; wa_b = wa > 0
        in_w = (step_t >= w_start) & (step_t < w_end)
        c_bar = (ci_b & in_w).astype(jp.float32)
        app_f = _app_alpha_jax(step_t, wa_b)
        yr, zr, vyr, vzr = _wipe_tgt_jax(step_t)
        x_tgt = jp.where(op_b, x_surf, jp.float32(x_surf_nom))
        tgt_w = jp.stack([x_tgt, yr, zr])
        pel = d.site_xpos[ids["imu_site"]]; hr = d.geom_xpos[ids["hand_r"]]
        p_t = jp.where(wa_b, (R.T @ (tgt_w - pel)) / 0.5, jp.zeros(3, dtype=jp.float32))
        h_rt = jp.where(wa_b, (R.T @ (tgt_w - hr)) / 0.3, jp.zeros(3, dtype=jp.float32))
        v_t = jp.where(wa_b, jp.stack([vyr / 0.5, vzr / 0.5]), jp.zeros(2, dtype=jp.float32))
        bx_obs = jp.where(op_b, jp.clip((x_surf - x_surf_nom) / 0.05, -2.0, 2.0), jp.float32(0.0))
        cue = jp.where(wa_b, jp.stack([app_f, in_w.astype(jp.float32), ((step_t >= app_start) & (step_t < w_end)).astype(jp.float32)]), jp.zeros(3, dtype=jp.float32))
        qw, qx, qy, qz = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d.qpos[0], ref_xy[1] - d.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        drift = jp.stack([(cy * dx_w + sy * dy_w) / 0.1, (-sy * dx_w + cy * dy_w) / 0.1, jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw)) / 0.2])
        t_frac = jp.clip(step_t.astype(jp.float32) / float(HORIZON), 0.0, 1.0)
        clock = jp.stack([t_frac, 1.0 - t_frac])
        a_obs = jp.concatenate([
            norm_103, jp.stack([c_bar, ci_b.astype(jp.float32), wa_b.astype(jp.float32), app_f]),
            p_t, h_rt, v_t, jp.stack([bx_obs]), cue, drift, clock,
        ])
        if cached_c is None:
            fb, _, unw, sf, fl, fr, _, _ = mjx_board_contacts(
                jp, d.contact.geom, d.contact.efc_address, d.contact.dim, d.contact.dist,
                d.contact.includemargin, d.efc_force,
                ids["board"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
        else:
            fb, unw, sf, fl, fr = cached_c
        gx = jp.where(op_b, _gap_x_jax(d, x_surf), jp.float32(0.5))
        yze = jp.sqrt((hr[1] - yr) ** 2 + (hr[2] - zr) ** 2 + 1e-12)
        priv = jp.stack([fb / 10.0, unw / 10.0, sf / 10.0, jp.clip(gx / 0.1, -1.0, 5.0), jp.clip(yze / 0.1, 0.0, 5.0), fl / 300.0, fr / 300.0])
        return obs_103, a_obs, jp.concatenate([a_obs, priv])

    def reset_single(key, mode_id, ci, wa, op):
        pert_x = jax.random.uniform(key, (), minval=WIPE_PERTURB_X_RANGE[0], maxval=WIPE_PERTURB_X_RANGE[1])
        is_pert = (mode_id == WMODE_PERT_ON) | (mode_id == WMODE_PERT_OFF)
        dx = jp.where(op == 0, jp.float32(BOARD_NO_OBJECT_X), jp.where(is_pert, pert_x, jp.float32(0.0)))
        bpos = (board_nom + jp.array([dx, 0.0, 0.0], dtype=jp.float32)).reshape(1, 3)
        x_surf = jp.float32(x_surf_nom) + jp.where(op == 0, jp.float32(0.0), jp.where(is_pert, pert_x, jp.float32(0.0)))
        d = mjx.forward(mjx_model, base_data.replace(mocap_pos=bpos))
        ph = jp.array([0.0, math.pi], dtype=jp.float32)
        hist = jp.zeros((ACTION_DIM,), dtype=jp.float32)
        obs103, a_obs, c_obs = _build_obs(d, ci, wa, op, x_surf, jp.int32(0), ph, hist)
        hr_yz0 = d.geom_xpos[ids["hand_r"]][1:3]
        return dict(
            data=d, mode_id=mode_id, ci=ci, wa=wa, op=op, x_surf=x_surf,
            step_t=jp.int32(0), phase=ph, history=hist, prev_dq=jp.zeros((ACTION_DIM,), dtype=jp.float32),
            prev_hr_yz=hr_yz0, dw_cur=jp.int32(0), dw_max=jp.int32(0),
            wipe_dist=jp.float32(0.0), air_dist=jp.float32(0.0), palm_align_sum=jp.float32(0.0),
            obs_103=obs103, actor_obs=a_obs, critic_obs=c_obs,
        )

    def step_single(env_st, z_act):
        base_raw = lp1_forward(env_st["obs_103"])
        dq_raw = res_cap * jp.tanh(z_act)
        delta_q = ema_beta * dq_raw + (1.0 - ema_beta) * env_st["prev_dq"]
        target = jp.clip(default_pose + jp.float32(0.5) * base_raw + delta_q, lim_lo, lim_hi)
        effective = (target - default_pose) / jp.float32(0.5)
        step_t = env_st["step_t"]
        d0 = env_st["data"].replace(ctrl=target)

        def substep(d_cur, _):
            d_nxt = mjx.step(mjx_model, d_cur)
            fb, ft, unw, sf, fl, fr, sup, ok = mjx_board_contacts(
                jp, d_nxt.contact.geom, d_nxt.contact.efc_address, d_nxt.contact.dim,
                d_nxt.contact.dist, d_nxt.contact.includemargin, d_nxt.efc_force,
                ids["board"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
            )
            qx, qy = d_nxt.qpos[4], d_nxt.qpos[5]
            tilt = jp.degrees(jp.arccos(jp.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
            lf_xy = jp.linalg.norm(d_nxt.sensordata[ids["lf_vel_adr"] : ids["lf_vel_adr"] + 2])
            rf_xy = jp.linalg.norm(d_nxt.sensordata[ids["rf_vel_adr"] : ids["rf_vel_adr"] + 2])
            slip_sq = 0.5 * (lf_xy * lf_xy + rf_xy * rf_xy) * (sup > 0).astype(jp.float32)
            jex = jp.maximum(0.0, jp.maximum(jp.max(lim_lo - d_nxt.qpos[7:36]), jp.max(d_nxt.qpos[7:36] - lim_hi)))
            fex = jp.maximum(0.0, jp.max(jp.abs(d_nxt.qfrc_actuator[6:35]) - eff_cap))
            arqv_msq = jp.mean(d_nxt.qvel[28:35] ** 2)
            fin = ok & jp.all(jp.isfinite(d_nxt.qpos)) & jp.all(jp.isfinite(d_nxt.qvel))
            return d_nxt, (fb, ft, unw, sf, fl, fr, sup, slip_sq, d_nxt.qpos[2], tilt, jex, fex, arqv_msq, fin)

        d_post, sub = jax.lax.scan(substep, d0, None, length=10)
        fb_s, ft_s, unw_s, sf_s, fl_s, fr_s, sup_s, slip_s, rz_s, tilt_s, jex_s, fex_s, arqv_s, fin_s = sub
        f_mean = jp.mean(fb_s); f_max = jp.max(fb_s); f_min = jp.min(fb_s); n_ge1 = jp.sum((fb_s >= 1.0).astype(jp.int32))
        unw_max = jp.max(unw_s); sf_max = jp.max(sf_s); sup_min = jp.min(sup_s)
        slip_rmse = jp.sqrt(jp.mean(slip_s) + 1e-12)
        rz_min = jp.min(rz_s); tilt_max = jp.max(tilt_s); jex_max = jp.max(jex_s); fex_max = jp.max(fex_s)
        arm_r_qvel_msq = jp.mean(arqv_s); all_fin = jp.all(fin_s)

        op_b = env_st["op"] > 0; ci_b = (env_st["ci"] > 0) & op_b; wa_b = env_st["wa"] > 0
        x_surf = env_st["x_surf"]
        gap_x = _gap_x_jax(d_post, x_surf)
        yr, zr, _, _ = _wipe_tgt_jax(step_t)
        hr_now = d_post.geom_xpos[ids["hand_r"]]
        R_er = d_post.geom_xmat[ids["hand_r"]].reshape(3, 3)
        palm_align = R_er[0, 1]; finger_up = R_er[2, 0]
        arm_q_rms = jp.sqrt(jp.mean((d_post.qpos[29:36] - q_r_arm_ref) ** 2) + 1e-12)
        yz_err = jp.sqrt((hr_now[1] - yr) ** 2 + (hr_now[2] - zr) ** 2 + 1e-12)
        hr_yz = hr_now[1:3]
        step_slide = jp.linalg.norm(hr_yz - env_st["prev_hr_yz"] + 1e-12)
        in_app = (step_t >= app_start) & (step_t < w_start)
        in_wipe = (step_t >= w_start) & (step_t < w_end)

        dw_cur = jp.where(in_wipe & (n_ge1 >= 10), env_st["dw_cur"] + 1, jp.where(in_wipe, jp.int32(0), env_st["dw_cur"]))
        dw_max = jp.maximum(env_st["dw_max"], dw_cur)
        wipe_dist = env_st["wipe_dist"] + jp.where(in_wipe & (f_mean >= 1.0), step_slide, jp.float32(0.0))
        air_dist = env_st["air_dist"] + jp.where(in_wipe, step_slide, jp.float32(0.0))
        palm_align_sum = env_st["palm_align_sum"] + jp.where(in_wipe, palm_align, jp.float32(0.0))
        palm_align_mean = palm_align_sum / jp.float32(max(1, w_end - w_start))

        qw, qx, qy, qz = d_post.qpos[3], d_post.qpos[4], d_post.qpos[5], d_post.qpos[6]
        yaw = jp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        dx_w, dy_w = ref_xy[0] - d_post.qpos[0], ref_xy[1] - d_post.qpos[1]
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        dx_l = cy * dx_w + sy * dy_w; dy_l = -sy * dx_w + cy * dy_w
        dyaw = jp.arctan2(jp.sin(ref_yaw - yaw), jp.cos(ref_yaw - yaw))
        drift_m = jp.sqrt(dx_l * dx_l + dy_l * dy_l)

        all_ge1 = (n_ge1 >= 10).astype(jp.float32); any_ge1 = (n_ge1 > 0).astype(jp.float32)
        if v3_s2:
            q_ra = d_post.qpos[29:36]
            p_wr = jp.clip((q_ra[4] + 0.80) / 0.80, 0.0, 2.0)
            p_wp = jp.clip((jp.abs(q_ra[5]) - 0.40) / 0.60, 0.0, 2.0)
            p_wy = jp.clip((q_ra[6] + 0.45) / 0.80, 0.0, 2.0)
            r_yz = (
                5.0 * jp.exp(-yz_err / 0.050)
                + 4.0 * (1.0 - jp.clip(yz_err / 0.22, 0.0, 1.0))
                - 2.2 * jp.log(1.0 + jp.maximum(0.0, yz_err - 0.050) / 0.050)
            )
            r_orient = (
                6.5 * jp.clip(palm_align, -1.0, 1.0)
                + 3.0 * jp.clip((palm_align - 0.70) / 0.25, 0.0, 1.0)
                + 2.5 * jp.clip(finger_up, -1.0, 1.0)
                + 2.4 * jp.exp(-arm_q_rms / 0.70)
                - 8.0 * p_wr - 6.0 * p_wp - 8.0 * p_wy
            )
        elif v3:
            r_yz = (
                5.0 * jp.exp(-yz_err / 0.050)
                + 4.0 * (1.0 - jp.clip(yz_err / 0.16, 0.0, 1.0))
                - 4.0 * jp.maximum(0.0, yz_err - 0.050) / 0.05
            )
            r_orient = (
                4.0 * jp.clip(palm_align, -1.0, 1.0)
                + 2.5 * jp.clip(finger_up, -1.0, 1.0)
                + 2.8 * jp.exp(-arm_q_rms / 0.70)
            )
        elif wide_yz:
            r_yz = (
                5.0 * jp.exp(-yz_err / 0.045)
                + 4.0 * (1.0 - jp.clip(yz_err / 0.14, 0.0, 1.0))
                - 4.0 * jp.maximum(0.0, yz_err - 0.045) / 0.05
            )
            r_orient = jp.float32(0.0)
        elif smooth:
            r_yz = 3.5 * jp.exp(-yz_err / 0.030) + 1.5 * (1.0 - jp.clip(yz_err / 0.15, 0.0, 1.0))
            r_orient = jp.float32(0.0)
        else:
            r_yz = 2.5 * jp.exp(-yz_err / 0.035) + 1.5 * (1.0 - jp.clip(yz_err / 0.15, 0.0, 1.0))
            r_orient = jp.float32(0.0)
        if v3_s2:
            u_app = jp.clip((step_t.astype(jp.float32) - float(app_start)) / float(w_start - app_start), 0.0, 1.0)
            flat_app = jp.clip((palm_align - 0.35) / 0.45, 0.0, 1.0)
            g_ref = jp.float32(hover_gap) - jp.float32(hover_gap - 0.008) * u_app * flat_app
            r_on_app = (
                r_yz + r_orient
                + 2.4 * jp.exp(-jp.abs(gap_x - g_ref) / 0.030)
                + 2.0 * (1.0 - jp.clip(jp.abs(gap_x - g_ref) / 0.14, 0.0, 1.0))
                - 2.0 * jp.maximum(0.0, f_max - 8.0) / 8.0
            )
        elif v3:
            g_ref = jp.float32(hover_gap) - jp.float32(hover_gap - 0.005) * jp.clip((step_t.astype(jp.float32) - float(app_start)) / float(w_start - app_start), 0.0, 1.0)
            r_on_app = r_yz + r_orient + 1.8 * jp.exp(-jp.abs(gap_x - g_ref) / 0.030) - 2.0 * jp.maximum(0.0, f_max - 8.0) / 8.0
        else:
            g_ref = 0.045 - 0.040 * jp.clip((step_t.astype(jp.float32) - float(app_start)) / float(w_start - app_start), 0.0, 1.0)
            r_on_app = r_yz + 1.8 * jp.exp(-jp.abs(gap_x - g_ref) / 0.025) - 2.0 * jp.maximum(0.0, f_max - 8.0) / 8.0
        if v3_s2:
            flat_pull = jp.clip((palm_align - 0.30) / 0.45, 0.05, 1.0)
            flat_con = jp.clip((palm_align - 0.50) / 0.38, 0.15, 1.0)
            yz_gate = jp.clip(1.0 - jp.maximum(0.0, yz_err - 0.060) / 0.14, 0.25, 1.0)
            slide_w = 10.0 * jp.exp(-yz_err / 0.065)
            r_on_wipe = (
                r_yz + r_orient
                + (
                    3.5 * (1.0 - jp.clip(jp.maximum(0.0, gap_x) / 0.14, 0.0, 1.0))
                    + 4.0 * jp.exp(-jp.maximum(0.0, gap_x) / 0.025)
                ) * flat_pull
                + (
                    1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                    + 4.5 * jp.clip(f_min / 2.2, 0.0, 1.0)
                    + 3.0 * (n_ge1.astype(jp.float32) / 10.0) + 3.5 * all_ge1
                    + 2.5 * jp.exp(-((f_mean - WIPE_V3_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                    + 0.36 * jp.minimum(dw_cur.astype(jp.float32), 56.0) * all_ge1
                    + slide_w * jp.clip(step_slide / 0.008, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
                ) * flat_con * yz_gate
            )
        elif v3:
            slide_w = 10.0 * jp.exp(-yz_err / 0.065)
            r_on_wipe = (
                r_yz + r_orient + 0.6 * jp.exp(-jp.maximum(0.0, gap_x) / 0.012)
                + 1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 4.5 * jp.clip(f_min / 2.2, 0.0, 1.0)
                + 3.0 * (n_ge1.astype(jp.float32) / 10.0) + 3.5 * all_ge1
                + 2.5 * jp.exp(-((f_mean - WIPE_V3_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                + 0.36 * jp.minimum(dw_cur.astype(jp.float32), 56.0) * all_ge1
                + slide_w * jp.clip(step_slide / 0.008, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
            )
        elif v2_s6:
            slide_w = 9.0 * jp.exp(-yz_err / 0.065)
            r_on_wipe = (
                r_yz + 0.6 * jp.exp(-jp.maximum(0.0, gap_x) / 0.012)
                + 1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 4.0 * jp.clip(f_min / 2.2, 0.0, 1.0)
                + 3.0 * (n_ge1.astype(jp.float32) / 10.0) + 3.5 * all_ge1
                + 2.5 * jp.exp(-((f_mean - WIPE_V2_S6_TARGET_FORCE_N) / 2.8) ** 2) * any_ge1
                + 0.36 * jp.minimum(dw_cur.astype(jp.float32), 48.0) * all_ge1
                + slide_w * jp.clip(step_slide / 0.006, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
            )
        elif v2_s5:
            slide_w = 9.0 * jp.exp(-yz_err / 0.065)
            r_on_wipe = (
                r_yz + 0.6 * jp.exp(-jp.maximum(0.0, gap_x) / 0.012)
                + 1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 4.5 * jp.clip(f_min / 2.8, 0.0, 1.0)
                + 3.0 * (n_ge1.astype(jp.float32) / 10.0) + 3.5 * all_ge1
                + 2.5 * jp.exp(-((f_mean - WIPE_V2_S5_TARGET_FORCE_N) / 3.0) ** 2) * any_ge1
                + 0.36 * jp.minimum(dw_cur.astype(jp.float32), 48.0) * all_ge1
                + slide_w * jp.clip(step_slide / 0.006, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
            )
        elif v2_s4:
            slide_w = 9.0 * jp.exp(-yz_err / 0.065)
            r_on_wipe = (
                r_yz + 0.6 * jp.exp(-jp.maximum(0.0, gap_x) / 0.012)
                + 1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 3.0 * (n_ge1.astype(jp.float32) / 10.0) + 3.5 * all_ge1
                + 2.5 * jp.exp(-((f_mean - WIPE_V2_S4_TARGET_FORCE_N) / 3.0) ** 2) * any_ge1
                + 0.32 * jp.minimum(dw_cur.astype(jp.float32), 44.0) * all_ge1
                + slide_w * jp.clip(step_slide / 0.006, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
            )
        elif smooth:
            slide_ref = 0.006 if (v2 or v2_s3) else 0.008
            slide_w = (7.5 * jp.exp(-yz_err / 0.060)) if v2_s3 else jp.float32(5.5)
            r_on_wipe = (
                r_yz + 0.6 * jp.exp(-jp.maximum(0.0, gap_x) / 0.012)
                + 1.0 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 3.0 * (n_ge1.astype(jp.float32) / 10.0) + 3.5 * all_ge1
                + 2.5 * jp.exp(-((f_mean - WIPE_S2_TARGET_FORCE_N) / 3.0) ** 2) * any_ge1
                + 0.22 * jp.minimum(dw_cur.astype(jp.float32), 32.0) * all_ge1
                + slide_w * jp.clip(step_slide / slide_ref, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
                - 2.0 * jp.maximum(0.0, f_max - WIPE_S2_SOFT_FORCE_N) / 6.0
                - 2.0 * jp.maximum(0.0, f_max - 20.0) / 5.0
            )
        else:
            r_on_wipe = (
                r_yz + 1.5 * jp.exp(-jp.maximum(0.0, gap_x) / 0.015)
                + 0.8 * jp.clip(f_mean / 1.5, 0.0, 1.0)
                + 2.5 * (n_ge1.astype(jp.float32) / 10.0) + 2.5 * all_ge1
                + 1.8 * jp.exp(-((f_mean - WIPE_TARGET_FORCE_N) / 2.5) ** 2) * any_ge1
                + 0.15 * jp.minimum(dw_cur.astype(jp.float32), 24.0) * all_ge1
                + 3.0 * jp.clip(step_slide / 0.008, 0.0, 1.2) * (n_ge1.astype(jp.float32) / 10.0)
                - 2.5 * jp.maximum(0.0, f_max - WIPE_SOFT_FORCE_N) / 5.0
            )
        r_on_post = 1.5 * jp.clip(gap_x / (0.065 if v3 else 0.045), 0.0, 1.0) - 8.0 * (f_max >= 0.5).astype(jp.float32)
        r_on_pre = 0.8 * jp.clip(gap_x / 0.025, 0.0, 1.0) - 2.0 * ((step_t < app_start) & (f_max >= 0.5)).astype(jp.float32)
        r_on = jp.where(in_app, r_on_app, jp.where(in_wipe, r_on_wipe, jp.where(step_t >= w_end + 4, r_on_post, r_on_pre)))

        if v3:
            r_off_act = (
                r_yz + r_orient + 2.5 * jp.exp(-jp.abs(gap_x - jp.float32(hover_gap)) / 0.025)
                + 1.5 * jp.clip(gap_x / 0.055, 0.0, 1.0)
                - 4.0 * (f_max >= 0.2).astype(jp.float32) - 8.0 * (f_max >= 1.0).astype(jp.float32)
            )
            r_off_idle = 1.2 * jp.clip(gap_x / 0.055, 0.0, 1.0) - 4.0 * (f_max >= 0.2).astype(jp.float32) - 8.0 * (f_max >= 1.0).astype(jp.float32)
            r_no_obj = jp.where(in_app | in_wipe, r_yz + r_orient + 2.0 * jp.exp(-jp.abs(gap_x - jp.float32(hover_gap)) / 0.030), 0.8 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.030 * 0.030)))
        else:
            r_off_act = (
                r_yz + 2.0 * jp.exp(-jp.abs(gap_x - OFF_HOVER_GAP_M) / 0.025)
                + 1.2 * jp.clip(gap_x / 0.030, 0.0, 1.0)
                - 4.0 * (f_max >= 0.2).astype(jp.float32) - 8.0 * (f_max >= 1.0).astype(jp.float32)
            )
            r_off_idle = 1.2 * jp.clip(gap_x / 0.035, 0.0, 1.0) - 4.0 * (f_max >= 0.2).astype(jp.float32) - 8.0 * (f_max >= 1.0).astype(jp.float32)
            r_no_obj = jp.where(in_app | in_wipe, r_yz + 1.5 * jp.exp(-jp.abs(gap_x - OFF_HOVER_GAP_M) / 0.030), 0.8 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.030 * 0.030)))
        r_off = jp.where(in_app | in_wipe, r_off_act, r_off_idle)
        r_idle_all = 1.5 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.025 * 0.025)) - 0.2 * jp.mean(delta_q * delta_q)
        r_task = jp.where(~wa_b, r_idle_all, jp.where(~op_b, r_no_obj, jp.where(ci_b, r_on, r_off)))

        ddq_d = delta_q - env_st["prev_dq"]
        if v3:
            ddq_pen_j = jp.float32(0.04) * jp.sum(ddq_d[:22] ** 2) + jp.float32(0.25) * jp.sum(ddq_d[22:29] ** 2) + jp.float32(0.02) * arm_r_qvel_msq
        else:
            ddq_pen_j = jp.float32(0.04) * jp.sum(ddq_d ** 2)
        r_stab = (
            1.2 * jp.exp(-(dx_l * dx_l + dy_l * dy_l) / (0.035 * 0.035))
            + 0.8 * jp.exp(-((tilt_max / 10.0) ** 2))
            + 0.3 * jp.exp(-((dyaw / 0.10) ** 2))
            + 0.4 * (sup_min >= 2).astype(jp.float32) - 1.5 * slip_rmse
            - 2.0 * jp.maximum(0.0, tilt_max - 5.0) / 5.0
            - 2.5 * jp.maximum(0.0, drift_m - 0.045) / 0.05
            - ddq_pen_j - 0.005 * jp.sum(delta_q * delta_q)
        )
        hard_fail = (~all_fin) | (rz_min < 0.55) | (tilt_max > 35.0)
        r_safe = (
            -8.0 * (unw_max >= 0.5).astype(jp.float32) - 8.0 * (sf_max >= 0.5).astype(jp.float32)
            - (
                (4.0 * jp.maximum(0.0, f_max - 13.0) / 4.0 + 10.0 * jp.maximum(0.0, f_max - 17.0) / 3.0)
                if v3 else
                (
                    (4.0 * jp.maximum(0.0, f_max - 12.0) / 4.0 + 10.0 * jp.maximum(0.0, f_max - 16.0) / 3.0)
                    if v2_s6 else
                    (
                        (3.0 * jp.maximum(0.0, f_max - 14.5) / 5.0 + 6.0 * jp.maximum(0.0, f_max - 18.5) / 3.5)
                        if v2_s5 else
                        (
                            (3.5 * jp.maximum(0.0, f_max - 13.0) / 5.0 + 6.0 * jp.maximum(0.0, f_max - 18.0) / 4.0)
                            if v2_s4 else
                            (jp.float32(0.0) if smooth else 6.0 * (f_max > 20.0).astype(jp.float32))
                        )
                    )
                )
            )
            - 12.0 * hard_fail.astype(jp.float32)
            - 6.0 * (jex_max > 0.001).astype(jp.float32) - 6.0 * (fex_max > 0.05).astype(jp.float32)
        )
        rew = jp.where(all_fin, r_task + r_stab + r_safe, jp.float32(-50.0))

        next_t = step_t + 1
        truncated = (next_t >= HORIZON) & (~hard_fail)
        ph_next = jp.fmod(env_st["phase"] + jp.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + jp.float32(np.pi), jp.float32(2.0 * np.pi)) - jp.float32(np.pi)
        cached_c = (fb_s[-1], unw_s[-1], sf_s[-1], fl_s[-1], fr_s[-1])
        obs103_n, a_obs_n, c_obs_n = _build_obs(d_post, env_st["ci"], env_st["wa"], env_st["op"], x_surf, next_t, ph_next, effective, cached_c=cached_c)
        nxt = dict(
            data=d_post, mode_id=env_st["mode_id"], ci=env_st["ci"], wa=env_st["wa"], op=env_st["op"],
            x_surf=x_surf, step_t=next_t, phase=ph_next, history=effective, prev_dq=delta_q,
            prev_hr_yz=hr_yz, dw_cur=dw_cur, dw_max=dw_max, wipe_dist=wipe_dist, air_dist=air_dist,
            palm_align_sum=palm_align_sum,
            obs_103=obs103_n, actor_obs=a_obs_n, critic_obs=c_obs_n,
        )
        info = dict(
            reward=rew, terminated=hard_fail.astype(jp.float32), truncated=truncated.astype(jp.float32),
            in_wipe=in_wipe.astype(jp.float32), gap_x=gap_x, yz_err=yz_err,
            wipe_dist=wipe_dist, air_dist=air_dist, dw_max=dw_max.astype(jp.float32),
            palm_align_mean=palm_align_mean,
            off_fp=((~ci_b) & (f_max >= 1.0)).astype(jp.float32),
            over_cap=(f_max > 20.0).astype(jp.float32),
            post_recontact=((step_t >= w_end + 4) & (f_max >= 0.5)).astype(jp.float32),
            unw_hit=(unw_max >= 1.0).astype(jp.float32), self_hit=(sf_max >= 1.0).astype(jp.float32),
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
                    in_wipe=info["in_wipe"], gap_x=info["gap_x"], yz_err=info["yz_err"],
                    wipe_dist=info["wipe_dist"], air_dist=info["air_dist"], dw_max=info["dw_max"],
                    palm_align_mean=info["palm_align_mean"],
                    off_fp=info["off_fp"], over_cap=info["over_cap"], post_recontact=info["post_recontact"],
                    unw_hit=info["unw_hit"], self_hit=info["self_hit"], tilt_max=info["tilt_max"], all_fin=info["all_fin"],
                )
            (fin_st, _), traj = jax.lax.scan(body, (init_st, rng), None, length=horizon)
            boot_v = jax.vmap(critic_val, in_axes=(None, 0))(params["value"], fin_st["critic_obs"])
            return fin_st, traj, boot_v
        return collect

    @jax.jit
    def compute_gae(rewards, values, boot_v, terminated, truncated):
        scaled_r = rewards * jp.float32(WIPE_REWARD_SCALE)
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
        nxt_p = dict(nxt_p, log_std=jp.clip(nxt_p["log_std"], WIPE_LOG_STD_MIN, WIPE_LOG_STD_MAX))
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
        fb, ft, unw, sf, fl, fr, sup, ok = mjx_board_contacts(
            jp, d1.contact.geom, d1.contact.efc_address, d1.contact.dim,
            d1.contact.dist, d1.contact.includemargin, d1.efc_force,
            ids["board"], ids["hand_r"], ids["floor"], ids["left_foot"], ids["right_foot"],
        )
        return d1, fb, ft, ok

    return dict(
        base_data=base_data, mjx_single_substep=mjx_single_substep,
        lp1_forward=lp1_forward, actor_dist=actor_dist, critic_val=critic_val,
        reset_batch=reset_batch, step_batch=step_batch, make_collector=make_collector,
        compute_gae=compute_gae, grad_step=grad_step, apply_adam=apply_adam,
        apply_critic_only=apply_critic_only,
        tx_actor=tx_actor, tx_critic=tx_critic,
    )


def _run_wipe_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, *, v2=False, v3=False):
    """Live capsule/eraser-box frictional solver parity gate: CPU (50/20) vs MJX (8/8)."""
    cfg = _wipe_cfg(v2, v3)
    cpu_dir = slot / "parity_cpu_probe"
    cpu_dir.mkdir(mode=0o700)
    _, cpu_m, cids, _, _ = compile_wipe_cpu_eval(args, plan, cpu_dir, presence=True, v2=v2, v3=v3)
    cpu_d = mj.MjData(cpu_m)
    cpu_d.qpos[:] = plan["cm2"]["qpos_reset"]; cpu_d.qvel[:] = 0.0
    cpu_d.mocap_pos[cids["board_mocap"]] = cfg["board_center"]
    cpu_d.mocap_quat[cids["board_mocap"]] = np.array([1.0, 0.0, 0.0, 0.0])
    mj.mj_forward(cpu_m, cpu_d)

    d_mjx = engine["base_data"]
    board_pos_err = float(np.max(np.abs(np.asarray(d_mjx.geom_xpos[ids["board"]], float) - np.asarray(cpu_d.geom_xpos[cids["board"]], float))))
    need(board_pos_err < 1e-5, f"PARITY_BOARD_POS_{board_pos_err:.6g}")

    jnames = plan["cm2"]["joint_names"]
    r_sp = jnames.index("right_shoulder_pitch_joint")
    r_sr = jnames.index("right_shoulder_roll_joint")
    r_el = jnames.index("right_elbow_joint")
    r_arm_idx = [
        jnames.index("right_shoulder_pitch_joint"),
        jnames.index("right_shoulder_roll_joint"),
        jnames.index("right_shoulder_yaw_joint"),
        jnames.index("right_elbow_joint"),
        jnames.index("right_wrist_roll_joint"),
        jnames.index("right_wrist_pitch_joint"),
        jnames.index("right_wrist_yaw_joint"),
    ]
    q7_retract_v3 = np.array([-0.12, -0.21, -0.04, -0.54, -1.41, 0.15, -0.90], dtype=np.float64)
    q7_press_v3 = np.array([-0.33, -0.15, -0.15, -0.26, -1.47, 0.00, -1.03], dtype=np.float64)
    default = lp1_mat["default"]
    foot_ids = (cids["left_foot"], cids["right_foot"])
    ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float)
    ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
    phase_v = np.array([0.0, np.pi], dtype=np.float32)
    hist = np.zeros(ACTION_DIM, dtype=np.float32)
    hold_int = np.zeros(3, float)

    cpu_act = mjx_act = cpu_zero = mjx_zero = 0
    diffs = []
    tang_max = cpu_f_max = mjx_f_max = 0.0
    min_gx = 999.0
    reach = 0.0
    last_fb = 0.0

    for k in range(100):
        sens = n.cm_sensors(mj, cpu_m, cpu_d)
        cmd, hold_int = n.cm_r9_cmd(cpu_d.qpos, sens, ref_xy, ref_yaw, hold_int)
        obs = n.cm_r38_observation(cpu_d.qpos, cpu_d.qvel, sens, default, phase_v, hist, command=cmd)
        raw = lp1_mat["act"](obs)
        gx = hand_board_gap_np(cpu_d.geom_xpos, cpu_d.geom_xmat, cids["hand_r"], cfg["x_surf_nom"], v3=v3)
        min_gx = min(min_gx, gx)
        base_t = (default + 0.5 * raw).astype(np.float64)
        dq = np.zeros(ACTION_DIM, dtype=np.float64)
        if v3:
            u_up = float(np.clip((k - 4) / 18.0, 0.0, 1.0))
            if 22 <= k < 88:
                if last_fb < 3.0:
                    reach = min(1.0, reach + (0.035 if gx > 0.010 else 0.014))
                elif last_fb > 14.0:
                    reach = max(0.0, reach - 0.008)
            elif k >= 88:
                reach = max(0.0, reach - 0.06)
            q7_tgt = q7_retract_v3 + reach * (q7_press_v3 - q7_retract_v3)
            q7_tgt[1] += 0.10 * min(1.0, reach / 0.35) * math.sin(0.22 * max(0, k - 28))
            for j_i, j_idx in enumerate(r_arm_idx):
                dq[j_idx] = u_up * (q7_tgt[j_i] - base_t[j_idx])
        else:
            if 10 <= k < 84:
                if last_fb < 4.0:
                    reach = min(0.65, reach + (0.035 if gx > 0.005 else 0.015))
                elif last_fb > 11.0:
                    reach = max(0.0, reach - 0.012)
            else:
                reach = max(0.0, reach - 0.04)
            dq[r_sp] = -reach
            dq[r_el] = -0.50 * reach
            dq[r_sr] = 0.14 * min(1.0, reach / 0.35) * math.sin(0.25 * max(0, k - 20))
        target = np.clip(base_t + dq, lim[:, 0], lim[:, 1])
        hist = ((target - default.astype(np.float64)) / 0.5).astype(np.float32)

        near = (gx < (0.025 if v3 else 0.020)) or (last_fb > 0.0)
        ctrl_fb_max = 0.0
        for _ in range(10):
            if near:
                d_sync = d_mjx.replace(
                    qpos=d_mjx.qpos.at[:].set(cpu_d.qpos.astype(np.float32)),
                    qvel=d_mjx.qvel.at[:].set(cpu_d.qvel.astype(np.float32)),
                    qacc_warmstart=d_mjx.qacc_warmstart.at[:].set(cpu_d.qacc_warmstart.astype(np.float32)),
                )
                _, fb_m, ft_m, ok_m = engine["mjx_single_substep"](d_sync, target.astype(np.float32))
                need(bool(ok_m), "PARITY_MJX_NONFINITE")
                fb_mv, ft_mv = float(fb_m), float(ft_m)
            else:
                fb_mv = ft_mv = None

            cpu_d.ctrl[:] = target
            mj.mj_step(cpu_m, cpu_d)
            fb_c, _, _, _, has_bh = wipe_cpu_contacts(mj, cpu_m, cpu_d, cids["board"], cids["hand_r"], foot_ids, cids["floor"])
            cpu_f_max = max(cpu_f_max, fb_c)
            ctrl_fb_max = max(ctrl_fb_max, fb_c)
            if fb_mv is not None:
                mjx_f_max = max(mjx_f_max, fb_mv); tang_max = max(tang_max, ft_mv)
            if has_bh:
                cpu_act += 1
                if fb_c == 0.0: cpu_zero += 1
                if fb_mv is not None:
                    mjx_act += 1
                    if fb_mv == 0.0: mjx_zero += 1
                    diffs.append(abs(fb_c - fb_mv))
        last_fb = ctrl_fb_max
        phase_v = np.fmod(phase_v + np.float32(2.0 * np.pi * 0.02 * n.CM_R1_FREQ) + np.float32(np.pi), np.float32(2.0 * np.pi)) - np.float32(np.pi)

    mean_diff = float(np.mean(diffs)) if diffs else 999.0
    cpu_zero_rate = float(cpu_zero / max(1, cpu_act))
    mjx_zero_rate = float(mjx_zero / max(1, mjx_act))
    zero_ok = (cpu_zero_rate <= 0.10 and abs(mjx_zero_rate - cpu_zero_rate) <= 0.05) if v3 else (cpu_zero == 0)
    passed = (
        board_pos_err < 1e-5 and cpu_act >= 10 and mjx_act >= 10 and zero_ok
        and mjx_zero_rate <= 0.10 and mean_diff <= 2.5 and cpu_f_max >= 1.5
    )
    return dict(
        board_pos_err_m=board_pos_err, min_gap_x_m=min_gx, cpu_active=cpu_act, cpu_zero=cpu_zero,
        cpu_zero_rate=cpu_zero_rate, mjx_active=mjx_act, mjx_zero=mjx_zero, mjx_zero_rate=mjx_zero_rate,
        same_state_diff_mean_N=mean_diff, cpu_force_max_N=cpu_f_max,
        mjx_force_max_N=mjx_f_max, mjx_tangential_friction_max_N=tang_max,
        parity_pass=bool(passed),
    )


def run_worker(args, plan):
    phase = args.phase
    need(phase in (CM5_WIPE_PHASE, CM5_WIPE_S2_PHASE, CM5_WIPE_V2_PHASE, CM5_WIPE_V2_S2_PHASE, CM5_WIPE_V2_S3_PHASE, CM5_WIPE_V2_S4_PHASE, CM5_WIPE_V2_S5_PHASE, CM5_WIPE_V2_S6_PHASE, CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE), "EXPECTED_WIPE_PHASE")
    v3_s2 = phase == CM5_WIPE_V3_S2_PHASE
    v3 = phase in (CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE)
    v2_s6 = phase == CM5_WIPE_V2_S6_PHASE
    v2_s5 = phase == CM5_WIPE_V2_S5_PHASE
    v2_s4 = phase == CM5_WIPE_V2_S4_PHASE
    v2_s3 = phase == CM5_WIPE_V2_S3_PHASE
    v2_s2 = phase == CM5_WIPE_V2_S2_PHASE
    s2 = phase == CM5_WIPE_S2_PHASE
    v2 = phase in (CM5_WIPE_V2_PHASE, CM5_WIPE_V2_S2_PHASE, CM5_WIPE_V2_S3_PHASE, CM5_WIPE_V2_S4_PHASE, CM5_WIPE_V2_S5_PHASE, CM5_WIPE_V2_S6_PHASE)
    warm = s2 or v2_s2 or v2_s3 or v2_s4 or v2_s5 or v2_s6 or v3_s2
    tag = "CM5_WIPE_V3_S2" if v3_s2 else ("CM5_WIPE_V3" if v3 else ("CM5_WIPE_V2_S6" if v2_s6 else ("CM5_WIPE_V2_S5" if v2_s5 else ("CM5_WIPE_V2_S4" if v2_s4 else ("CM5_WIPE_V2_S3" if v2_s3 else ("CM5_WIPE_V2_S2" if v2_s2 else ("CM5_WIPE_V2" if v2 else ("CM5_WIPE_S2" if s2 else "CM5_WIPE"))))))))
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
    mj, mjx, mj_model, mjx_model, ids, lim, eff = _compile_mjx_wipe_model(args, plan, work_dir, v2=v2, v3=v3)
    engine = _make_jax_wipe_engine(jax, jp, optax, mjx, mj_model, mjx_model, ids, plan, lp1_mat, lim, eff, s2=s2, v2=v2, v2_s3=v2_s3, v2_s4=v2_s4, v2_s5=v2_s5, v2_s6=v2_s6, v3=v3, v3_s2=v3_s2)

    seed_v = 26022110 if v3_s2 else (26022109 if v3 else (26022108 if v2_s6 else (26022107 if v2_s5 else (26022106 if v2_s4 else (26022105 if v2_s3 else (26022104 if v2_s2 else (26022103 if v2 else (26022102 if s2 else 26022101))))))))
    params_np = init_wipe_params_np(seed=seed_v, v2=v2, v3=v3)
    init_receipt = None
    if warm:
        init_pin = CM5_WIPE_V3_FINAL_PIN if v3_s2 else (CM5_WIPE_V2_S5_FINAL_PIN if v2_s6 else (CM5_WIPE_V2_S4_FINAL_PIN if v2_s5 else (CM5_WIPE_V2_S3_FINAL_PIN if v2_s4 else (CM5_WIPE_V2_S2_FINAL_PIN if v2_s3 else (CM5_WIPE_V2_FINAL_PIN if v2_s2 else CM5_WIPE_R5_FINAL_PIN)))))
        std_cap = WIPE_V3_S2_INIT_STD_CAP if v3_s2 else (WIPE_V2_S6_INIT_STD_CAP if v2_s6 else (WIPE_V2_S5_INIT_STD_CAP if v2_s5 else (WIPE_V2_S4_INIT_STD_CAP if v2_s4 else (WIPE_V2_S3_INIT_STD_CAP if v2_s3 else (WIPE_V2_S2_INIT_STD_CAP if v2_s2 else WIPE_S2_INIT_STD_CAP)))))
        init_pol_np, _, init_receipt = load_wipe_init_policy(args, pin=init_pin)
        ls_init = np.minimum(
            np.asarray(init_pol_np["log_std"], dtype=np.float32),
            np.log(std_cap).astype(np.float32),
        )
        if v2_s3 or v2_s4 or v2_s5 or v2_s6 or v3_s2:
            std_floor = WIPE_V3_S2_INIT_STD_FLOOR if v3_s2 else (WIPE_V2_S6_INIT_STD_FLOOR if v2_s6 else (WIPE_V2_S5_INIT_STD_FLOOR if v2_s5 else (WIPE_V2_S4_INIT_STD_FLOOR if v2_s4 else WIPE_V2_S3_INIT_STD_FLOOR)))
            ls_floor = np.where(std_floor > 0.0, np.log(np.maximum(std_floor, 1e-6)), -1e9).astype(np.float32)
            ls_init = np.maximum(ls_init, ls_floor)
        init_pol_np["log_std"] = ls_init
        params_np["policy"] = init_pol_np
    pol_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["policy"])
    val_p = jax.tree_util.tree_map(lambda x: jp.asarray(x, dtype=jp.float32), params_np["value"])
    modes_np, ci_np, wa_np, op_np = make_wipe_env_specs(N_ENVS)
    modes = jp.asarray(modes_np, dtype=jp.int32)
    ci_j = jp.asarray(ci_np, dtype=jp.int32)
    wa_j = jp.asarray(wa_np, dtype=jp.int32)
    op_j = jp.asarray(op_np, dtype=jp.int32)

    key = jax.random.PRNGKey(seed_v)
    key, k_rst = jax.random.split(key)
    init_st = engine["reset_batch"](jax.random.split(k_rst, N_ENVS), modes, ci_j, wa_j, op_j)
    jax.block_until_ready(init_st)

    obs0_np = np.asarray(init_st["obs_103"][0])
    lp1_parity = float(np.max(np.abs(lp1_mat["act"](obs0_np) - np.asarray(engine["lp1_forward"](init_st["obs_103"][0])))))
    need(lp1_parity < 1e-5, "LP1_PARITY")
    mu0_jx, _ = engine["actor_dist"](pol_p, init_st["actor_obs"][0])
    mu0_np, _, _, _ = wipe_actor_with_hidden_np(params_np["policy"], np.asarray(init_st["actor_obs"][0]))
    mu0_jx_np = np.asarray(mu0_jx)
    if warm:
        need(bool(np.isfinite(mu0_jx_np).all()) and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-5, "WARMSTART_PARITY")
    else:
        need(float(np.max(np.abs(mu0_jx_np))) == 0.0 and float(np.max(np.abs(mu0_jx_np - mu0_np))) < 1e-6, "ZERO_INIT")

    parity = _run_wipe_solver_parity(args, plan, slot, mj, mjx, mj_model, mjx_model, ids, engine, lp1_mat, lim, v2=v2, v3=v3)
    n.write_new(slot / "solver_parity.json", parity)
    print(f"{tag}_SOLVER_PARITY", json.dumps(parity, sort_keys=True), flush=True)
    need(parity["parity_pass"], "SOLVER_PARITY_FAIL")

    n_rollouts = WIPE_V3_S2_ROLLOUTS if v3_s2 else (WIPE_V3_ROLLOUTS if v3 else (WIPE_V2_S6_ROLLOUTS if v2_s6 else (WIPE_V2_S5_ROLLOUTS if v2_s5 else (WIPE_V2_S4_ROLLOUTS if v2_s4 else (WIPE_V2_S3_ROLLOUTS if v2_s3 else (WIPE_V2_S2_ROLLOUTS if v2_s2 else (WIPE_V2_ROLLOUTS if v2 else (WIPE_S2_ROLLOUTS if s2 else WIPE_ROLLOUTS))))))))
    n_transitions = WIPE_V3_S2_TRANSITIONS if v3_s2 else (WIPE_V3_TRANSITIONS if v3 else (WIPE_V2_S6_TRANSITIONS if v2_s6 else (WIPE_V2_S5_TRANSITIONS if v2_s5 else (WIPE_V2_S4_TRANSITIONS if v2_s4 else (WIPE_V2_S3_TRANSITIONS if v2_s3 else (WIPE_V2_S2_TRANSITIONS if v2_s2 else (WIPE_V2_TRANSITIONS if v2 else (WIPE_S2_TRANSITIONS if s2 else WIPE_TRANSITIONS))))))))
    max_adam = WIPE_V3_S2_MAX_ADAM if v3_s2 else (WIPE_V3_MAX_ADAM if v3 else (WIPE_V2_S6_MAX_ADAM if v2_s6 else (WIPE_V2_S5_MAX_ADAM if v2_s5 else (WIPE_V2_S4_MAX_ADAM if v2_s4 else (WIPE_V2_S3_MAX_ADAM if v2_s3 else (WIPE_V2_S2_MAX_ADAM if v2_s2 else (WIPE_V2_MAX_ADAM if v2 else (WIPE_S2_MAX_ADAM if s2 else WIPE_MAX_ADAM))))))))
    warmup_r = WIPE_V3_S2_CRITIC_WARMUP_ROLLOUTS if v3_s2 else (WIPE_V3_CRITIC_WARMUP_ROLLOUTS if v3 else (WIPE_V2_S6_CRITIC_WARMUP_ROLLOUTS if v2_s6 else (WIPE_V2_S5_CRITIC_WARMUP_ROLLOUTS if v2_s5 else (WIPE_V2_S4_CRITIC_WARMUP_ROLLOUTS if v2_s4 else (WIPE_V2_S3_CRITIC_WARMUP_ROLLOUTS if v2_s3 else (WIPE_V2_S2_CRITIC_WARMUP_ROLLOUTS if v2_s2 else (WIPE_V2_CRITIC_WARMUP_ROLLOUTS if v2 else (WIPE_S2_CRITIC_WARMUP_ROLLOUTS if s2 else WIPE_CRITIC_WARMUP_ROLLOUTS))))))))
    lr_actor = float(WIPE_V3_S2_LR_ACTOR_INIT if v3_s2 else (WIPE_V3_LR_ACTOR_INIT if v3 else (WIPE_V2_S6_LR_ACTOR_INIT if v2_s6 else (WIPE_V2_S5_LR_ACTOR_INIT if v2_s5 else (WIPE_V2_S4_LR_ACTOR_INIT if v2_s4 else (WIPE_V2_S3_LR_ACTOR_INIT if v2_s3 else (WIPE_V2_S2_LR_ACTOR_INIT if v2_s2 else (WIPE_V2_LR_ACTOR_INIT if v2 else (WIPE_S2_LR_ACTOR_INIT if s2 else WIPE_LR_ACTOR_INIT)))))))))
    lr_min = float(WIPE_V3_S2_LR_ACTOR_MIN if v3_s2 else (WIPE_V3_LR_ACTOR_MIN if v3 else (WIPE_V2_S6_LR_ACTOR_MIN if v2_s6 else (WIPE_V2_S5_LR_ACTOR_MIN if v2_s5 else (WIPE_V2_S4_LR_ACTOR_MIN if v2_s4 else (WIPE_V2_S3_LR_ACTOR_MIN if v2_s3 else (WIPE_V2_S2_LR_ACTOR_MIN if v2_s2 else (WIPE_V2_LR_ACTOR_MIN if v2 else (WIPE_S2_LR_ACTOR_MIN if s2 else WIPE_LR_ACTOR_MIN)))))))))
    lr_max = float(WIPE_V3_S2_LR_ACTOR_MAX if v3_s2 else (WIPE_V3_LR_ACTOR_MAX if v3 else (WIPE_V2_S6_LR_ACTOR_MAX if v2_s6 else (WIPE_V2_S5_LR_ACTOR_MAX if v2_s5 else (WIPE_V2_S4_LR_ACTOR_MAX if v2_s4 else (WIPE_V2_S3_LR_ACTOR_MAX if v2_s3 else (WIPE_V2_S2_LR_ACTOR_MAX if v2_s2 else (WIPE_V2_LR_ACTOR_MAX if v2 else (WIPE_S2_LR_ACTOR_MAX if s2 else WIPE_LR_ACTOR_MAX)))))))))

    collector = engine["make_collector"](HORIZON)
    opt_a = engine["tx_actor"].init(pol_p)
    opt_c = engine["tx_critic"].init(val_p)
    adam_updates = 0
    lr_critic = float(WIPE_LR_CRITIC)
    rollout_logs = []
    best_score = -1e9
    best_policy_np = None
    best_rollout = -1

    m_on = (modes_np == WMODE_ON) | (modes_np == WMODE_PERT_ON)
    m_off = (modes_np == WMODE_OFF) | (modes_np == WMODE_PERT_OFF)

    for r_idx in range(1, n_rollouts + 1):
        in_warmup = r_idx <= warmup_r
        key, k_r, k_c = jax.random.split(key, 3)
        init_st = engine["reset_batch"](jax.random.split(k_r, N_ENVS), modes, ci_j, wa_j, op_j)
        _, traj, boot_v = collector(dict(policy=pol_p, value=val_p), init_st, k_c)
        jax.block_until_ready(traj)
        need(bool(np.all(np.asarray(traj["all_fin"]) > 0.5)), f"NONFINITE_R{r_idx}")

        ret, adv = engine["compute_gae"](traj["reward"], traj["value"], boot_v, traj["terminated"], traj["truncated"])
        ev_score = cm3.explained_variance_np(np.asarray(ret), np.asarray(traj["value"]))
        in_w_np = np.asarray(traj["in_wipe"]) > 0.5
        yz_arr = np.asarray(traj["yz_err"])
        gap_arr = np.asarray(traj["gap_x"])
        dw_end = np.asarray(traj["dw_max"][-1])
        wdist_end = np.asarray(traj["wipe_dist"][-1])
        adist_end = np.asarray(traj["air_dist"][-1])
        off_fp = float(np.mean(np.sum(np.asarray(traj["off_fp"]), axis=0)[m_off] > 0.5))
        over_cap = float(np.mean(np.sum(np.asarray(traj["over_cap"]), axis=0)[m_on] > 0.5))
        post_rec = float(np.mean(np.sum(np.asarray(traj["post_recontact"]), axis=0)[m_on] > 0.5))
        unw_rate = float(np.mean(np.sum(np.asarray(traj["unw_hit"]), axis=0) > 0.5))
        self_rate = float(np.mean(np.sum(np.asarray(traj["self_hit"]), axis=0) > 0.5))
        on_dw = float(np.mean(dw_end[m_on]))
        on_ge20 = float(np.mean(dw_end[m_on] >= 20.0))
        on_ge25 = float(np.mean(dw_end[m_on] >= 25.0))
        on_wdist = float(np.mean(wdist_end[m_on]))
        off_adist = float(np.mean(adist_end[m_off]))
        on_yz_cm = 100.0 * float(np.mean(yz_arr[:, m_on][in_w_np[:, m_on]]))
        off_yz_cm = 100.0 * float(np.mean(yz_arr[:, m_off][in_w_np[:, m_off]]))
        on_gap_cm = 100.0 * float(np.mean(gap_arr[:, m_on][in_w_np[:, m_on]]))
        off_gap_cm = 100.0 * float(np.mean(gap_arr[:, m_off][in_w_np[:, m_off]]))
        on_palm_align = float(np.mean(np.asarray(traj["palm_align_mean"][-1])[m_on]))
        off_palm_align = float(np.mean(np.asarray(traj["palm_align_mean"][-1])[m_off]))
        if v3_s2:
            score = (
                6.0 * on_ge25 + 0.22 * on_dw + 16.0 * min(on_wdist, 0.50) + 4.0 * min(off_adist, 0.45)
                + 5.0 * on_palm_align + 2.0 * off_palm_align + 0.6 * min(off_gap_cm, 7.5)
                - 0.45 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 4.0 * over_cap - 4.0 * post_rec
                - 8.0 * unw_rate - 8.0 * self_rate
            )
        elif v3:
            score = (
                6.0 * on_ge20 + 0.20 * on_dw + 15.0 * min(on_wdist, 0.50) + 4.0 * min(off_adist, 0.45)
                + 4.0 * on_palm_align - 0.45 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 4.0 * over_cap - 4.0 * post_rec
            )
        elif v2_s6:
            score = (
                5.5 * on_ge20 + 0.22 * on_dw + 15.0 * min(on_wdist, 0.35) + 4.0 * min(off_adist, 0.35)
                - 0.45 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 4.5 * over_cap - 4.0 * post_rec
            )
        elif v2_s5:
            score = (
                5.5 * on_ge20 + 0.22 * on_dw + 15.0 * min(on_wdist, 0.35) + 4.0 * min(off_adist, 0.35)
                - 0.45 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 2.0 * over_cap - 4.0 * post_rec
            )
        elif v2_s4:
            score = (
                4.5 * on_ge20 + 0.18 * on_dw + 15.0 * min(on_wdist, 0.35) + 4.0 * min(off_adist, 0.35)
                - 0.45 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 2.0 * over_cap - 4.0 * post_rec
            )
        elif v2_s3:
            score = (
                4.0 * on_ge20 + 0.16 * on_dw + 14.0 * min(on_wdist, 0.35) + 4.0 * min(off_adist, 0.35)
                - 0.45 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 0.4 * over_cap - 4.0 * post_rec
            )
        elif v2_s2:
            score = (
                4.0 * on_ge20 + 0.14 * on_dw + 12.0 * min(on_wdist, 0.35) + 4.0 * min(off_adist, 0.35)
                - 0.30 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 0.4 * over_cap - 4.0 * post_rec
            )
        elif s2 or v2:
            score = (
                4.0 * on_ge20 + 0.12 * on_dw + 10.0 * min(on_wdist, 0.35) + 4.0 * min(off_adist, 0.35)
                - 0.30 * (on_yz_cm + off_yz_cm)
                - 5.0 * off_fp - 1.5 * over_cap - 4.0 * post_rec
            )
        else:
            score = (
                3.0 * on_ge20 + 0.08 * on_dw + 6.0 * min(on_wdist, 0.35) + 3.0 * min(off_adist, 0.30)
                - 0.20 * (on_yz_cm + off_yz_cm)
                - 4.0 * off_fp - 3.0 * over_cap - 4.0 * post_rec
            )
        pol_before = pol_p

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        full_batch = dict(
            actor_obs=flat(traj["actor_obs"]), critic_obs=flat(traj["critic_obs"]),
            z=flat(traj["z"]), old_lp=flat(traj["old_lp"]), ret=flat(ret), adv=flat(adv),
        )
        n_total = HORIZON * N_ENVS
        mb_size = n_total // WIPE_MINIBATCHES
        kl_vals, vl_vals = [], []
        soft_stopped = False
        for ep_i in range(WIPE_EPOCHS):
            key, k_p = jax.random.split(key)
            perm = jax.random.permutation(k_p, n_total)
            for mb_i in range(WIPE_MINIBATCHES):
                idx_mb = perm[mb_i * mb_size : (mb_i + 1) * mb_size]
                mb = jax.tree_util.tree_map(lambda x: x[idx_mb], full_batch)
                ag, vg, am, vl, fin = engine["grad_step"](pol_p, val_p, mb)
                need(bool(fin), f"GRAD_NONFINITE_R{r_idx}_E{ep_i}_M{mb_i}")
                if in_warmup:
                    val_p, opt_c = engine["apply_critic_only"](val_p, opt_c, vg, jp.float32(lr_critic))
                    adam_updates += 1
                    kl_vals.append(0.0); vl_vals.append(float(vl))
                else:
                    kl = float(am["approx_kl"])
                    need(kl <= WIPE_HARD_KL, f"HARD_KL_R{r_idx}_E{ep_i}_M{mb_i}_{kl:.4f}")
                    if kl >= WIPE_SOFT_KL:
                        soft_stopped = True
                        break
                    pol_p, val_p, opt_a, opt_c = engine["apply_adam"](
                        pol_p, val_p, opt_a, opt_c, ag, vg, jp.float32(lr_actor), jp.float32(lr_critic)
                    )
                    adam_updates += 1
                    kl_vals.append(kl); vl_vals.append(float(vl))
            if soft_stopped:
                break
        mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        lr_used = 0.0 if in_warmup else lr_actor
        if not in_warmup:
            kl_hi = 0.038 if v3_s2 else (0.032 if v3 else (0.028 if v2_s6 else (0.030 if (v2_s4 or v2_s5) else (0.032 if v2_s3 else (0.028 if v2_s2 else 0.025)))))
            kl_lo = 0.020 if v3_s2 else (0.016 if v3 else (0.015 if v2_s6 else (0.016 if (v2_s4 or v2_s5) else (0.018 if v2_s3 else (0.012 if v2_s2 else 0.008)))))
            if soft_stopped or mean_kl > kl_hi:
                lr_actor = max(lr_min, lr_actor * 0.75)
            elif mean_kl < kl_lo and not soft_stopped:
                lr_actor = min(lr_max, lr_actor * 1.25)

        log_row = dict(
            rollout=r_idx, warmup=in_warmup, adam_updates=adam_updates, lr_actor=lr_used, mean_kl=mean_kl,
            soft_stopped=soft_stopped, explained_var=ev_score,
            value_loss=float(np.mean(vl_vals)) if vl_vals else 0.0,
            mean_return=float(np.mean(np.sum(np.asarray(traj["reward"]), axis=0))),
            on_dw=on_dw, on_ge20=on_ge20, on_wdist_cm=on_wdist * 100.0, off_adist_cm=off_adist * 100.0,
            on_yz_cm=on_yz_cm, off_yz_cm=off_yz_cm, off_fp=off_fp, over_cap=over_cap, post_rec=post_rec,
            tilt_max=float(np.max(np.asarray(traj["tilt_max"]))),
            fall_rate=float(np.mean(np.sum(np.asarray(traj["terminated"]), axis=0) > 0.5)),
            score=score,
        )
        if v3:
            log_row["on_palm_align"] = on_palm_align
        if v3_s2:
            log_row["off_palm_align"] = off_palm_align
            log_row["on_gap_cm"] = on_gap_cm
            log_row["off_gap_cm"] = off_gap_cm
            log_row["on_ge25"] = on_ge25
            log_row["unw_rate"] = unw_rate
            log_row["self_rate"] = self_rate
        rollout_logs.append(log_row)
        print(f"{tag}_ROLLOUT", json.dumps(log_row, sort_keys=True), flush=True)
        if (not in_warmup) and (score > best_score or best_policy_np is None):
            best_score = score; best_rollout = r_idx
            best_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_before)

    final_policy_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pol_p)
    if best_policy_np is None:
        best_policy_np = final_policy_np
        best_rollout = n_rollouts
    ckpts_dir = slot / "checkpoints"
    ckpts_dir.mkdir(mode=0o700)
    best_rec = cm3.save_checkpoint_npz(ckpts_dir / f"policy_{tag}_BEST.npz", best_policy_np, dict(arch="cm5_wipe_cmd_skip", phase=phase, role="BEST", rollout=best_rollout, score=best_score))
    final_rec = cm3.save_checkpoint_npz(ckpts_dir / f"policy_{tag}_FINAL.npz", final_policy_np, dict(arch="cm5_wipe_cmd_skip", phase=phase, role="FINAL", rollout=n_rollouts, adam=adam_updates))

    eval_results = {}
    unique_ckpts = [("BEST", ckpts_dir / f"policy_{tag}_BEST.npz", best_rec)]
    if final_rec["sha256"] != best_rec["sha256"]:
        unique_ckpts.append(("FINAL", ckpts_dir / f"policy_{tag}_FINAL.npz", final_rec))
    pass_lbl = "CM5_WIPE_V3_S2_PASS_REVIEW" if v3_s2 else ("CM5_WIPE_V3_PASS_REVIEW" if v3 else ("CM5_WIPE_V2_S6_PASS_REVIEW" if v2_s6 else ("CM5_WIPE_V2_S5_PASS_REVIEW" if v2_s5 else ("CM5_WIPE_V2_S4_PASS_REVIEW" if v2_s4 else ("CM5_WIPE_V2_S3_PASS_REVIEW" if v2_s3 else ("CM5_WIPE_V2_S2_PASS_REVIEW" if v2_s2 else ("CM5_WIPE_V2_PASS_REVIEW" if v2 else ("CM5_WIPE_S2_PASS_REVIEW" if s2 else "CM5_WIPE_PASS_REVIEW"))))))))
    for role, cpath, crec in unique_ckpts:
        pol, _ = load_wipe_checkpoint_npz(cpath)
        rdir = slot / f"cpu_eval_{role.lower()}"
        rdir.mkdir(mode=0o700)
        ep_rows, probe_eps = [], []
        for idx_e, spec in enumerate(WIPE_CPU_EVAL_MODES):
            ep_dir = rdir / f"episode_{idx_e:02d}"
            ep_dir.mkdir(mode=0o700)
            row, pdata = run_wipe_cpu_eval_episode(args, plan, ep_dir, lp1_mat, pol, spec, collect_probe=True, v2=v2, v3=v3)
            ep_rows.append(row); probe_eps.append(pdata)
            print(f"{tag}_CPU_{role}", json.dumps(row, sort_keys=True), flush=True)
        disp = wipe_cpu_eval_disposition(ep_rows, phase=phase)
        lp_tab = run_wipe_linear_probe(probe_eps)
        eval_results[role] = dict(checkpoint=crec, disposition=disp, episodes=ep_rows, linear_probe=lp_tab)

    overall = pass_lbl if any(v["disposition"] == pass_lbl for v in eval_results.values()) else "HOLD_CM5_WIPE"
    report = dict(
        phase=phase, contract_sha256=phase_sha(phase), lp1_pin=dict(n.CM_LP1_PIN),
        init_policy_receipt=init_receipt,
        lp1_jax_numpy_max_diff=lp1_parity, solver_parity=parity,
        training_transitions=n_transitions, optimizer_updates=adam_updates, optimizer_updates_cap=max_adam,
        rollouts=rollout_logs, checkpoints=dict(BEST=best_rec, FINAL=final_rec),
        cpu_eval=eval_results, disposition=overall, scientific_acceptance=False, continuation_authorized=False,
    )
    n.write_new(slot / "evaluation.json", report)
    print(f"{tag}_COMPLETE", json.dumps(dict(disposition=overall, adam=adam_updates), sort_keys=True), flush=True)


def admission(args, plan):
    n.cm_inputs(args, plan)
    lp1_mat = cm3._load_lp1_raw(args)
    v3_s2 = args.phase == CM5_WIPE_V3_S2_PHASE
    v3 = args.phase in (CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE)
    v2_s6 = args.phase == CM5_WIPE_V2_S6_PHASE
    v2_s5 = args.phase == CM5_WIPE_V2_S5_PHASE
    v2_s4 = args.phase == CM5_WIPE_V2_S4_PHASE
    v2_s3 = args.phase == CM5_WIPE_V2_S3_PHASE
    v2_s2 = args.phase == CM5_WIPE_V2_S2_PHASE
    s2 = args.phase == CM5_WIPE_S2_PHASE
    v2 = args.phase in (CM5_WIPE_V2_PHASE, CM5_WIPE_V2_S2_PHASE, CM5_WIPE_V2_S3_PHASE, CM5_WIPE_V2_S4_PHASE, CM5_WIPE_V2_S5_PHASE, CM5_WIPE_V2_S6_PHASE)
    warm = s2 or v2_s2 or v2_s3 or v2_s4 or v2_s5 or v2_s6 or v3_s2
    xml_check = _dry_compile_wipe_xml(args, plan, v2=v2, v3=v3)
    init_rec = None
    if warm:
        init_pin = CM5_WIPE_V3_FINAL_PIN if v3_s2 else (CM5_WIPE_V2_S5_FINAL_PIN if v2_s6 else (CM5_WIPE_V2_S4_FINAL_PIN if v2_s5 else (CM5_WIPE_V2_S3_FINAL_PIN if v2_s4 else (CM5_WIPE_V2_S2_FINAL_PIN if v2_s3 else (CM5_WIPE_V2_FINAL_PIN if v2_s2 else CM5_WIPE_R5_FINAL_PIN)))))
        _, _, init_rec = load_wipe_init_policy(args, pin=init_pin)
    return dict(
        schema="IARL_CM5_WIPE_ADMISSION_1", phase=args.phase, head=args.expected_head,
        host_sha256=phase_sha(args.phase), source_sha256=n.raw_sha(Path(__file__)),
        lp1_policy_sha256=n.CM_LP1_PIN["sha256"], lp1_receipt=lp1_mat["receipt"],
        init_policy_receipt=init_rec,
        xml_preflight=xml_check,
        backend_contract=(wipe_v3_s2_contract() if v3_s2 else (wipe_v3_contract() if v3 else (wipe_v2_s6_contract() if v2_s6 else (wipe_v2_s5_contract() if v2_s5 else (wipe_v2_s4_contract() if v2_s4 else (wipe_v2_s3_contract() if v2_s3 else (wipe_v2_s2_contract() if v2_s2 else (wipe_v2_contract() if v2 else (wipe_s2_contract() if s2 else wipe_contract()))))))))),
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

    deadline = WIPE_V3_DEADLINE if phase in (CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE) else WIPE_DEADLINE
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
            sys.executable, "-B", "-m", "research.cmul.cm5_wipe", "worker", phase,
            "--expected-head", args.expected_head, "--output-root", str(args.output_root),
            "--d1", str(args.d1), "--playground", str(args.playground), "--lp1-policy", str(args.lp1_policy),
        ]
        if phase in (CM5_WIPE_S2_PHASE, CM5_WIPE_V2_S2_PHASE, CM5_WIPE_V2_S3_PHASE, CM5_WIPE_V2_S4_PHASE, CM5_WIPE_V2_S5_PHASE, CM5_WIPE_V2_S6_PHASE, CM5_WIPE_V3_S2_PHASE):
            cmd.extend(["--wipe-init-policy", str(args.wipe_init_policy)])
        with (slot / "worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=n.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                need(time.monotonic() - started < deadline, "WATCHDOG")
                need(shutil.disk_usage(root).free >= FREE_RESERVE and n.size_tree(slot) < OUTPUT_CAP and (slot / "worker.log").stat().st_size < LOG_CAP, "OUTPUT_GUARD")
                g = n.gpu_memory()
                peak_gpu = max(peak_gpu, g["used_mib"])
                if gpu_uuid is None:
                    gpu_uuid = g["uuid"]
                need(gpu_uuid == g["uuid"] and g["used_mib"] < GPU_CAP, "GPU_MEMORY_CAP")
                n.append_event(slot / "gpu.jsonl", dict(g, elapsed_s=time.monotonic() - started))
                time.sleep(1.0)
            if proc.returncode != 0:
                print(f"CM5W_WORKER_LOG={slot / 'worker.log'}", file=sys.stderr, flush=True)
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
    ap.add_argument("phase", choices=(CM5_WIPE_PHASE, CM5_WIPE_S2_PHASE, CM5_WIPE_V2_PHASE, CM5_WIPE_V2_S2_PHASE, CM5_WIPE_V2_S3_PHASE, CM5_WIPE_V2_S4_PHASE, CM5_WIPE_V2_S5_PHASE, CM5_WIPE_V2_S6_PHASE, CM5_WIPE_V3_PHASE, CM5_WIPE_V3_S2_PHASE))
    ap.add_argument("--expected-head", required=True)
    ap.add_argument("--output-root", type=Path, default=Path("/data/nguyenbui/iarl"))
    ap.add_argument("--d1", type=Path, required=True)
    ap.add_argument("--playground", type=Path, required=True)
    ap.add_argument("--lp1-policy", type=Path, required=True)
    ap.add_argument("--wipe-init-policy", type=Path)
    ap.add_argument("--approve")
    args = ap.parse_args()
    for nm in ("d1", "playground", "lp1_policy", "output_root"):
        setattr(args, nm, getattr(args, nm).absolute())
    if args.wipe_init_policy is not None:
        args.wipe_init_policy = args.wipe_init_policy.absolute()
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
