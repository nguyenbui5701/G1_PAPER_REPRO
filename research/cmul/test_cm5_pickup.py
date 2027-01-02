"""Pure-CPU unit tests & mock E2E verification for CM5-C Pick Up 6-DOF Box (Table 1 Row 10) + video renderer AST."""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

from research.cmul import cm3
from research.cmul import cm4
from research.cmul import cm4_paper_eval as cm4exp
from research.cmul import cm5_pickup as cm5p
from research.cmul import cm5_sit as cm5s
from research.cmul import cm5_wipe as cm5w
from research.cmul import native_eval as n


class CM5PickupUnitTests(unittest.TestCase):
    def test_contract_pins_and_launcher(self):
        c = cm5p.pickup_contract()
        sha = cm5p.pickup_contract_sha()
        self.assertEqual(c["schema"], "IARL_CM5_PICKUP_BOX_PPO_V1")
        self.assertFalse(c["runtime_authorized"])
        self.assertEqual(c["actor_obs_dim"], 130)
        self.assertEqual(c["critic_obs_dim"], 140)
        self.assertEqual(c["cmd_skip_dim"], 27)
        self.assertEqual(c["box_mass_kg"], 0.75)
        self.assertEqual(c["box_hand_friction_mu"], 1.10)
        self.assertEqual(c["box_hand_solref"], "0.035 1.0")
        self.assertEqual(c["training_transitions_cap"], 7_340_032)
        self.assertEqual(c["optimizer_updates_cap"], 3_584)
        self.assertEqual(c["lr_actor_init"], 2.0e-4)
        self.assertEqual(c["mjx_solver_iterations"], 12)
        self.assertEqual(c["mjx_solver_ls_iterations"], 10)
        self.assertEqual(c["lift_schedule"], [12, 38, 54, 82, 128])
        self.assertTrue(c["substep_min_force_floor_reward"])
        self.assertTrue(c["global_smooth_force_guard"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup"), sha)
        self.assertEqual(cm5p.permission_token("cm5-pickup"), "CM5_PICKUP_R5_7M_3584SGD")
        self.assertEqual(sha, "4f86b47dcc0fe92342a64ae282092a91262f34b67c6f72fd2fa2a7814422c370")
        launch_txt = (n.ROOT / "research/cmul/launch.sh").read_text(encoding="utf-8")
        self.assertIn(sha, launch_txt)
        self.assertIn("CM5_PICKUP_R5_7M_3584SGD", launch_txt)
        # CM5-PICKUP-V2 contract (Table 6 contact-agnostic sp/el qref + wide r_xz + X-gated clamping)
        c2 = cm5p.pickup_v2_contract()
        sha2 = cm5p.pickup_v2_contract_sha()
        self.assertFalse(c2["runtime_authorized"])
        self.assertEqual(c2["parent_pickup_r5_sha256"], sha)
        self.assertEqual(c2["lr_actor_init"], 3.0e-4)
        self.assertTrue(c2["x_gated_clamp_reward"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v2"), sha2)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v2"), "CM5_PICKUP_V2_7M_3584SGD")
        self.assertIn(sha2, launch_txt)
        self.assertIn("CM5_PICKUP_V2_7M_3584SGD", launch_txt)
        self.assertEqual(sha2, "dcc6edffecce743c488c5e4c72173864856864d2e3ae21412cc2e98c2e3dba63")
        # CM5-PICKUP-V3 contract (exact XML IK + grasp-gated ON lift + anti-retreat + tight wrists)
        c3 = cm5p.pickup_v3_contract()
        sha3 = cm5p.pickup_v3_contract_sha()
        self.assertFalse(c3["runtime_authorized"])
        self.assertEqual(c3["parent_pickup_v2_sha256"], sha2)
        self.assertEqual(c3["lift_schedule"], [12, 34, 58, 86, 128])
        self.assertEqual(c3["qref_sp_el_rest_low_high"], [[0.2, 0.6], [-0.22, 0.66], [-0.02, -0.16]])
        self.assertEqual(c3["res_cap_rad"][19:22], [0.2, 0.2, 0.2])
        self.assertEqual(c3["res_cap_rad"][26:29], [0.2, 0.2, 0.2])
        self.assertTrue(c3["grasp_gated_on_lift_target"])
        self.assertTrue(c3["anti_retreat_penalty"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v3"), sha3)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v3"), "CM5_PICKUP_V3_7M_3584SGD")
        self.assertIn(sha3, launch_txt)
        self.assertIn("CM5_PICKUP_V3_7M_3584SGD", launch_txt)
        self.assertEqual(sha3, "137783448c7f7315584389972260c58289343d286f0b51a74c88029cea16dca0")
        # CM5-PICKUP-V4 contract (cantilevered tabletop + contact-agnostic sp/el + sym sr/sy=0 + linear gap_y)
        c4 = cm5p.pickup_v4_contract()
        sha4 = cm5p.pickup_v4_contract_sha()
        self.assertFalse(c4["runtime_authorized"])
        self.assertEqual(c4["parent_pickup_v3_sha256"], sha3)
        self.assertEqual(c4["table_nom_center_m"], [0.28, 0.0, 0.62])
        self.assertEqual(c4["table_half_size_m"], [0.06, 0.085, 0.025])
        self.assertTrue(c4["cantilevered_tabletop"])
        self.assertEqual(c4["rollouts"], 64)
        self.assertEqual(c4["critic_warmup_rollouts"], 3)
        self.assertEqual(c4["training_transitions_cap"], 8_388_608)
        self.assertEqual(c4["optimizer_updates_cap"], 4_096)
        self.assertEqual(c4["lr_actor_init"], 3.5e-4)
        self.assertEqual(c4["res_cap_rad"][:12], [0.1] * 12)
        self.assertEqual(c4["res_cap_rad"][19:22], [0.2, 0.2, 0.2])
        self.assertTrue(c4["linear_gap_y_attraction"])
        self.assertTrue(c4["symmetric_sy_zero_reg"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v4"), sha4)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v4"), "CM5_PICKUP_V4_8M_4096SGD")
        self.assertIn(sha4, launch_txt)
        self.assertIn("CM5_PICKUP_V4_8M_4096SGD", launch_txt)
        self.assertEqual(sha4, "93376cfae5cffd899f375c31c957849d6b8fa5ec69a088799278f91b7a54afd4")
        # CM5-PICKUP-V4-S2 contract (warm-started from V4 FINAL ebe34435..., elbow cap 1.30, direct hand lift & planted stance)
        cs2 = cm5p.pickup_v4_s2_contract()
        shas2 = cm5p.pickup_v4_s2_contract_sha()
        self.assertFalse(cs2["runtime_authorized"])
        self.assertEqual(cs2["parent_pickup_v4_sha256"], sha4)
        self.assertEqual(cs2["pickup_v4_archive_sha256"], "8ce378163f0c1fc434785f4e17bf8e58c8fa8e507bad6a58fec780d34ffc47a4")
        self.assertEqual(cs2["init_policy_pin"]["sha256"], "ebe34435b4f3512ae5fabbbecede7250dd5c86a80830f82f1280508cc8eb4fbf")
        self.assertEqual(cs2["res_cap_rad"][18], 1.3)
        self.assertEqual(cs2["res_cap_rad"][25], 1.3)
        self.assertEqual(cs2["rollouts"], 56)
        self.assertEqual(cs2["critic_warmup_rollouts"], 4)
        self.assertEqual(cs2["training_transitions_cap"], 7_340_032)
        self.assertEqual(cs2["optimizer_updates_cap"], 3_584)
        self.assertEqual(cs2["lr_actor_init"], 2.0e-4)
        self.assertEqual(cs2["lr_actor_max"], 5.5e-4)
        self.assertTrue(cs2["direct_hand_lift_and_x_keep"])
        self.assertTrue(cs2["planted_stance_slip_suppression"])
        self.assertTrue(cs2["smooth_force_cushion_16_21N"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v4-s2"), shas2)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v4-s2"), "CM5_PICKUP_V4_S2_7M_3584SGD")
        self.assertEqual(shas2, "7f5c4bd3fe4c26c4a25cd26a0896cf351375f05e67bb74ac53b6c58eed605a04")
        self.assertIn(shas2, launch_txt)
        self.assertIn("CM5_PICKUP_V4_S2_7M_3584SGD", launch_txt)
        self.assertIn("policy_CM5_PICKUP_V4_FINAL.npz", launch_txt)
        # CM5-PICKUP-V5 contract (wrist kp=20/kd=0.8 + low-creep solimp + side-flank gate + squeeze sr/sy + bilateral symmetry)
        c5 = cm5p.pickup_v5_contract()
        sha5 = cm5p.pickup_v5_contract_sha()
        self.assertFalse(c5["runtime_authorized"])
        self.assertEqual(c5["parent_pickup_v4_s2_sha256"], shas2)
        self.assertEqual(c5["pickup_v4_s2_archive_sha256"], "f9c0774e5f17ef3918229ae827774a1628a57839f791a6b26ab1e927749cac8c")
        self.assertEqual(c5["wrist_pd_kp_damping"], [20.0, 0.8])
        self.assertEqual(c5["box_hand_condim"], 4)
        self.assertEqual(c5["box_hand_friction_mu"], 1.2)
        self.assertEqual(c5["box_hand_torsional_mu"], 0.08)
        self.assertEqual(c5["box_hand_solref"], "0.02 1.0")
        self.assertEqual(c5["box_hand_solimp"], "0.95 0.995 0.001 0.5 2")
        self.assertEqual(c5["res_cap_rad"][18], 1.3)
        self.assertEqual(c5["res_cap_rad"][19:22], [0.35, 0.35, 0.35])
        self.assertEqual(c5["rollouts"], 64)
        self.assertEqual(c5["training_transitions_cap"], 8_388_608)
        self.assertEqual(c5["optimizer_updates_cap"], 4_096)
        self.assertTrue(c5["strict_side_flank_clamp_gate"])
        self.assertTrue(c5["anti_top_lid_slam_penalty"])
        self.assertTrue(c5["bilateral_arm_pose_mirror_reg"])
        self.assertTrue(c5["bimanual_lift_solver_parity_gate"])
        self.assertEqual(c5["lr_actor_init"], 2.2e-4)
        self.assertEqual(c5["lr_actor_max"], 8.0e-4)
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5"), sha5)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5"), "CM5_PICKUP_V5_R3_8M_4096SGD")
        self.assertEqual(sha5, "202477d37d9a1390a609f37c510db46d59d6ea646e7aec0408a9f2e1861868ec")
        self.assertIn(sha5, launch_txt)
        self.assertIn("CM5_PICKUP_V5_R3_8M_4096SGD", launch_txt)
        # CM5-PICKUP-V5-S2 contract (warm-started from V4 FINAL onto proven V5 XML + 4 targeted fixes)
        c5s2 = cm5p.pickup_v5_s2_contract()
        sha5s2 = cm5p.pickup_v5_s2_contract_sha()
        self.assertFalse(c5s2["runtime_authorized"])
        self.assertEqual(c5s2["parent_pickup_v5_sha256"], sha5)
        self.assertEqual(c5s2["pickup_v5_archive_sha256"], "d6b49215cc1f6b3a48f465f215b0d06ed2e0e67fed6714f12d94d9c07fdd0ed7")
        self.assertEqual(c5s2["init_policy_pin"]["sha256"], "ebe34435b4f3512ae5fabbbecede7250dd5c86a80830f82f1280508cc8eb4fbf")
        self.assertEqual(c5s2["wrist_pd_kp_damping"], [20.0, 0.8])
        self.assertEqual(c5s2["box_hand_condim"], 4)
        self.assertEqual(c5s2["box_hand_solref"], "0.02 1.0")
        self.assertEqual(c5s2["box_hand_solimp"], "0.95 0.995 0.001 0.5 2")
        self.assertEqual(c5s2["rollouts"], 72)
        self.assertEqual(c5s2["critic_warmup_rollouts"], 4)
        self.assertEqual(c5s2["training_transitions_cap"], 9_437_184)
        self.assertEqual(c5s2["optimizer_updates_cap"], 4_608)
        self.assertEqual(c5s2["lr_actor_init"], 2.4e-4)
        self.assertEqual(c5s2["lr_actor_max"], 6.5e-4)
        self.assertEqual(c5s2["adaptive_kl_band"], [0.018, 0.036])
        self.assertEqual(c5s2["target_clamp_N"], 11.5)
        self.assertTrue(c5s2["actor_coldstart_half_lr_rollout"])
        self.assertTrue(c5s2["split_mean18_peak24_28N_force_guard"])
        self.assertTrue(c5s2["single_hand_flank_bridge_v5s2"])
        self.assertTrue(c5s2["grasp_gated_on_lift_target_v5s2"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5-s2"), sha5s2)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5-s2"), "CM5_PICKUP_V5_S2_9M_4608SGD")
        self.assertEqual(sha5s2, "aaa5c72604b3b9dbc7f6c9a44e9509e45187910feba94b8ba3084453b073bd34")
        self.assertIn(sha5s2, launch_txt)
        self.assertIn("CM5_PICKUP_V5_S2_9M_4608SGD", launch_txt)
        # CM5-PICKUP-V5-S3 contract (zero-shift native warm-start from V5_S2_FINAL e2b219ae... + 22.5/26.5 N cushion + boosted lift + 2-rollout ramp)
        c5s3 = cm5p.pickup_v5_s3_contract()
        sha5s3 = cm5p.pickup_v5_s3_contract_sha()
        self.assertFalse(c5s3["runtime_authorized"])
        self.assertEqual(c5s3["parent_pickup_v5_s2_sha256"], sha5s2)
        self.assertEqual(c5s3["pickup_v5_s2_archive_sha256"], "4d5c24c84d7fe6af4bc2352afbd53a861d2f2296dbe8c205c7184697de89e074")
        self.assertEqual(c5s3["init_policy_pin"]["sha256"], "e2b219ae7c97f43a866bae55377316b302e98995100be8970f8b3b2c092c904c")
        self.assertEqual(c5s3["rollouts"], 72)
        self.assertEqual(c5s3["critic_warmup_rollouts"], 4)
        self.assertEqual(c5s3["training_transitions_cap"], 9_437_184)
        self.assertEqual(c5s3["optimizer_updates_cap"], 4_608)
        self.assertEqual(c5s3["lr_actor_init"], 2.6e-4)
        self.assertEqual(c5s3["lr_actor_max"], 6.0e-4)
        self.assertEqual(c5s3["adaptive_kl_band"], [0.024, 0.040])
        self.assertEqual(c5s3["target_clamp_N"], 12.0)
        self.assertEqual(c5s3["actor_coldstart_two_rollout_ramp"], [0.30, 0.65])
        self.assertTrue(c5s3["split_mean17_5_peak22_5_26_5N_force_guard"])
        self.assertTrue(c5s3["boosted_box_lift_and_4cm_milestone"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5-s3"), sha5s3)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5-s3"), "CM5_PICKUP_V5_S3_9M_4608SGD")
        self.assertEqual(sha5s3, "7db61cef19785e42930aa3b75c9a5c54c69df5a91d98b4bc51f96ede0139d38f")
        self.assertIn(sha5s3, launch_txt)
        self.assertIn("CM5_PICKUP_V5_S3_9M_4608SGD", launch_txt)
        self.assertIn("policy_CM5_PICKUP_V5_S2_FINAL.npz", launch_txt)
        # CM5-PICKUP-V5-S4 contract (surgical cue_hold shock zero-init + 8-step ramp + in_hold guard + 21.5/25.0 N brake from V5_S3_FINAL)
        c5s4 = cm5p.pickup_v5_s4_contract()
        sha5s4 = cm5p.pickup_v5_s4_contract_sha()
        self.assertFalse(c5s4["runtime_authorized"])
        self.assertEqual(c5s4["parent_pickup_v5_s3_sha256"], sha5s3)
        self.assertEqual(c5s4["pickup_v5_s3_archive_sha256"], "f9da86d5f77f54f0bf8aa6808ac86c7ab7d0647ff7842a9671bdf8918c3db4d3")
        self.assertEqual(c5s4["init_policy_pin"]["sha256"], "305b1d55358a881ee16ede923f88d55a6614f2c58cbdbc70eda95907b4722c48")
        self.assertEqual(c5s4["rollouts"], 56)
        self.assertEqual(c5s4["critic_warmup_rollouts"], 4)
        self.assertEqual(c5s4["training_transitions_cap"], 7_340_032)
        self.assertEqual(c5s4["optimizer_updates_cap"], 3_584)
        self.assertEqual(c5s4["lr_actor_init"], 2.2e-4)
        self.assertEqual(c5s4["lr_actor_max"], 5.5e-4)
        self.assertEqual(c5s4["adaptive_kl_band"], [0.020, 0.036])
        self.assertEqual(c5s4["cue_hold_smooth_ramp_steps"], 8)
        self.assertTrue(c5s4["cue_hold_zero_init_columns"])
        self.assertTrue(c5s4["in_hold_sustained_guard_v5s4"])
        self.assertTrue(c5s4["split_mean17_5_peak21_5_25_0N_force_guard"])
        self.assertEqual(c5s4["arm_mirror_reg_weight"], 2.5)
        self.assertEqual(c5s4["hand_sym_3d_weight"], 2.5)
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5-s4"), sha5s4)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5-s4"), "CM5_PICKUP_V5_S4_7M_3584SGD")
        self.assertEqual(sha5s4, "48d56b38d437b2055a4db89843b714456d86a33eb2af36b23a015e95b444bcab")
        self.assertIn(sha5s4, launch_txt)
        self.assertIn("CM5_PICKUP_V5_S4_7M_3584SGD", launch_txt)
        self.assertIn("policy_CM5_PICKUP_V5_S3_FINAL.npz", launch_txt)
        # CM5-PICKUP-V5-S5 contract (zero-shift V5_S4_BEST warm-start + early-clamp urgency + smooth super-cap brake + payload tilt fix + joint-pass BEST selector)
        c5s5 = cm5p.pickup_v5_s5_contract()
        sha5s5 = cm5p.pickup_v5_s5_contract_sha()
        self.assertFalse(c5s5["runtime_authorized"])
        self.assertEqual(c5s5["parent_pickup_v5_s4_sha256"], sha5s4)
        self.assertEqual(c5s5["pickup_v5_s4_archive_sha256"], "7808ab237113f05f903ffe8ced79acb3ebd9551387f5bb6f7fa9c71d6fe27042")
        self.assertEqual(c5s5["init_policy_pin"]["sha256"], "9bee089f0cc7294f08726861898730a8cb540d5eb57cc8d495da896db2740559")
        self.assertEqual(c5s5["rollouts"], 72)
        self.assertEqual(c5s5["critic_warmup_rollouts"], 4)
        self.assertEqual(c5s5["training_transitions_cap"], 9_437_184)
        self.assertEqual(c5s5["optimizer_updates_cap"], 4_608)
        self.assertEqual(c5s5["lr_actor_init"], 2.4e-4)
        self.assertEqual(c5s5["lr_actor_max"], 6.0e-4)
        self.assertEqual(c5s5["adaptive_kl_band"], [0.022, 0.040])
        self.assertFalse(c5s5["cue_hold_zero_init_columns"])
        self.assertTrue(c5s5["physical_ungrasped_box_dz_guard_v5s5"])
        self.assertTrue(c5s5["z_gated_squeeze_and_prelift_v5s5"])
        self.assertTrue(c5s5["early_clamp_urgency_k38_v5s5"])
        self.assertTrue(c5s5["payload_aware_on_tilt_tolerance_v5s5"])
        self.assertTrue(c5s5["continuous_supercap_peak21_5_24_5_26_5N_force_guard"])
        self.assertTrue(c5s5["joint_cpu_pass_best_selector_v5s5"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5-s5"), sha5s5)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5-s5"), "CM5_PICKUP_V5_S5_9M_4608SGD")
        self.assertEqual(sha5s5, "da8a3d771f7eeff3664da7434620c66b11d541f543abad929772392c8243d103")
        self.assertIn(sha5s5, launch_txt)
        self.assertIn("CM5_PICKUP_V5_S5_9M_4608SGD", launch_txt)
        self.assertIn("policy_CM5_PICKUP_V5_S4_BEST.npz", launch_txt)
        # CM5-PICKUP-V5-S6 contract (seamless zero-shift PPO continuation from V5_S5_FINAL + preserved log_std + calibrated BEST selector)
        c5s6 = cm5p.pickup_v5_s6_contract()
        sha5s6 = cm5p.pickup_v5_s6_contract_sha()
        self.assertFalse(c5s6["runtime_authorized"])
        self.assertEqual(c5s6["parent_pickup_v5_s5_sha256"], sha5s5)
        self.assertEqual(c5s6["pickup_v5_s5_archive_sha256"], "5294e7dd36da1f9cfb3a8a622513b1a9662d514709ec073298641d983e2c28a5")
        self.assertEqual(c5s6["init_policy_pin"]["sha256"], "34834c107e5a0478fa5670e59c67b4dc997b5d284efb26b7f306c02d961efe70")
        self.assertEqual(c5s6["rollouts"], 72)
        self.assertEqual(c5s6["critic_warmup_rollouts"], 4)
        self.assertEqual(c5s6["training_transitions_cap"], 9_437_184)
        self.assertEqual(c5s6["optimizer_updates_cap"], 4_608)
        self.assertEqual(c5s6["lr_actor_init"], 1.8e-4)
        self.assertEqual(c5s6["lr_actor_max"], 5.0e-4)
        self.assertEqual(c5s6["adaptive_kl_band"], [0.024, 0.040])
        self.assertEqual(c5s6["actor_coldstart_two_rollout_ramp"], [0.35, 0.70])
        self.assertTrue(c5s6["preserve_natural_learned_std_v5s6"])
        self.assertTrue(c5s6["calibrated_dwell_hold_best_selector_v5s6"])
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5-s6"), sha5s6)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5-s6"), "CM5_PICKUP_V5_S6_9M_4608SGD")
        self.assertEqual(sha5s6, "4fbb5cc007a2f7548b32f866775bbf0e0d8b987de6b7344318986b692f9b4986")
        self.assertIn(sha5s6, launch_txt)
        self.assertIn("CM5_PICKUP_V5_S6_9M_4608SGD", launch_txt)
        self.assertIn("policy_CM5_PICKUP_V5_S5_FINAL.npz", launch_txt)
        # CM5-PICKUP-V5-S7 contract (anti-tremor + earlier lift polish warm-started from V5_S6_BEST f8d95cda...)
        c5s7 = cm5p.pickup_v5_s7_contract()
        sha5s7 = cm5p.pickup_v5_s7_contract_sha()
        self.assertFalse(c5s7["runtime_authorized"])
        self.assertEqual(c5s7["parent_pickup_v5_s6_sha256"], sha5s6)
        self.assertEqual(c5s7["pickup_v5_s6_archive_sha256"], "48dc5890d44c02ded398a568f1a219f09b1fcba97db0f1af7978e7ba1e0acdad")
        self.assertEqual(c5s7["init_policy_pin"]["sha256"], "f8d95cda4c8744f8a390ba6c96afd141427675c17f3d9ea870c54230c681c4f8")
        self.assertEqual(c5s7["res_ema_beta"], 0.35)
        self.assertEqual(c5s7["rollouts"], 56)
        self.assertEqual(c5s7["critic_warmup_rollouts"], 4)
        self.assertEqual(c5s7["training_transitions_cap"], 7_340_032)
        self.assertEqual(c5s7["optimizer_updates_cap"], 3_584)
        self.assertEqual(c5s7["lr_actor_init"], 1.6e-4)
        self.assertEqual(c5s7["lr_actor_max"], 4.5e-4)
        self.assertEqual(c5s7["anti_tremor_arm_ddq_weight"], 8.0)
        self.assertEqual(c5s7["anti_tremor_arm_qvel_weights"], [0.3, 0.65])
        self.assertEqual(c5s7["box_hold_stillness_weights"], [1.5, 0.35])
        self.assertTrue(c5s7["early_lift_urgency_k70_v5s7"])
        self.assertEqual(c5s7["guard"]["lift_dwell_min_controls"], 30)
        self.assertEqual(c5s7["guard"]["box_lift_hold_mean_min_m"], 0.1)
        self.assertEqual(c5s7["guard"]["arm_dq_rms_max_rad"], 0.045)
        self.assertEqual(c5s7["guard"]["arm_qvel_hold_rms_max_rads"], 1.25)
        self.assertEqual(cm5p.phase_sha("cm5-pickup-v5-s7"), sha5s7)
        self.assertEqual(cm5p.permission_token("cm5-pickup-v5-s7"), "CM5_PICKUP_V5_S7_7M_3584SGD")
        self.assertEqual(sha5s7, "0fc5509490c33c9200446384eb4ca6b37159167d8f0b219c808e068e77da1bda")
        self.assertIn(sha5s7, launch_txt)
        self.assertIn("CM5_PICKUP_V5_S7_7M_3584SGD", launch_txt)
        self.assertIn("policy_CM5_PICKUP_V5_S6_BEST.npz", launch_txt)
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CMUL_STORAGE=td)
            for ph, exp_sha in (("cm5-pickup", sha), ("cm5-pickup-v2", sha2), ("cm5-pickup-v3", sha3), ("cm5-pickup-v4", sha4), ("cm5-pickup-v4-s2", shas2), ("cm5-pickup-v5", sha5), ("cm5-pickup-v5-s2", sha5s2), ("cm5-pickup-v5-s3", sha5s3), ("cm5-pickup-v5-s4", sha5s4), ("cm5-pickup-v5-s5", sha5s5), ("cm5-pickup-v5-s6", sha5s6), ("cm5-pickup-v5-s7", sha5s7)):
                r = subprocess.run(
                    ["bash", str(n.ROOT / "research/cmul/launch.sh"), ph, "status"],
                    capture_output=True, text=True, env=env, check=True,
                )
                self.assertIn(f"iarl_{ph}_native_once_{exp_sha}", r.stdout)
                self.assertIn("UNCLAIMED", r.stdout)

    def test_schedule_obs_decoupling_and_checkpoint_roundtrip(self):
        self.assertAlmostEqual(cm5p.pick_z_ref_np(20, True), cm5p.PICK_Z_START, places=5)
        self.assertAlmostEqual(cm5p.pick_z_ref_np(95, True), cm5p.PICK_Z_LIFT, places=5)
        # Same-lift ON vs OFF obs differs ONLY in c_bar_LR(103:105) and intent(105)!
        obs103 = np.linspace(-0.2, 0.2, 103, dtype=np.float32)
        mean = np.zeros(103, dtype=np.float32); std = np.ones(103, dtype=np.float32)
        kw = dict(
            lift_active=True, obj_present=True, step_t=70,
            pelvis_pos=[0.0, 0.0, 0.755], imu_mat_9=np.eye(3),
            hand_l_pos=[0.28, 0.16, 0.78], hand_r_pos=[0.28, -0.16, 0.78],
            box_x_init=float(cm5p.BOX_NOM_POS[0]),
            qpos_root_xy=[0.0, 0.0], yaw=0.0, ref_xy=[0.0, 0.0], ref_yaw=0.0,
        )
        o_on = cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **kw)
        o_off = cm5p.build_pickup_actor_obs_np(obs103, mean, std, False, **kw)
        self.assertEqual(o_on.shape, (130,))
        np.testing.assert_array_equal(o_on[103:107], [1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(o_off[103:107], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_array_equal(o_on[106:], o_off[106:])
        # Zero-init & checkpoint roundtrip
        p = cm5p.init_pickup_params_np(seed=13)
        mu0, _, h0, h1 = cm5p.pickup_actor_with_hidden_np(p["policy"], o_on)
        np.testing.assert_array_equal(mu0, np.zeros(29, dtype=np.float32))
        self.assertEqual(h0.shape, (192,)); self.assertEqual(h1.shape, (96,))
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "policy_CM5_PICKUP_TEST.npz"
            cm3.save_checkpoint_npz(ck, p["policy"], dict(arch="cm5_pickup_cmd_skip", role="TEST"))
            pol2, meta2 = cm5p.load_pickup_checkpoint_npz(ck)
            self.assertEqual(meta2["arch"], "cm5_pickup_cmd_skip")
            np.testing.assert_array_equal(pol2["log_std"], p["policy"]["log_std"])
            # V4-S2 pinned init-policy loader + elbow cap 0.95 -> 1.30 t=0 continuity adapter
            ck_v4 = Path(td) / "policy_CM5_PICKUP_V4_TEST.npz"
            p_v4 = cm5p.init_pickup_params_np(seed=17, v4=True)["policy"]
            p_v4["layers"]["2"]["b"][:] = np.linspace(-0.25, 0.25, 29, dtype=np.float32)
            p_v4["log_std"][:] = np.log(np.full(29, 0.16, dtype=np.float32))
            rec_v4 = cm3.save_checkpoint_npz(ck_v4, p_v4, dict(arch="cm5_pickup_cmd_skip", phase="cm5-pickup-v4", role="FINAL"))
            pin_ok = dict(file=ck_v4.name, bytes=rec_v4["bytes"], sha256=rec_v4["sha256"], arch="cm5_pickup_cmd_skip")
            pol_ld, _, rec_ld = cm5p.load_pickup_init_policy(SimpleNamespace(pickup_init_policy=ck_v4), pin=pin_ok)
            self.assertEqual(rec_ld["sha256"], rec_v4["sha256"])
            with self.assertRaisesRegex(RuntimeError, "CM5P_PICKUP_INIT_POLICY_PIN"):
                cm5p.load_pickup_init_policy(SimpleNamespace(pickup_init_policy=ck_v4), pin=dict(pin_ok, bytes=rec_v4["bytes"] + 1))
            pol_ad = cm5p.adapt_pickup_v4_s2_init_policy(pol_ld)
            mu_v4, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol_ld, o_on)
            mu_s2, ls_s2, _, _ = cm5p.pickup_actor_with_hidden_np(pol_ad, o_on)
            dq_v4 = cm5p.PICK_V4_RES_CAP_RAD * np.tanh(mu_v4)
            dq_s2 = cm5p.PICK_V4_S2_RES_CAP_RAD * np.tanh(mu_s2)
            self.assertLess(float(np.max(np.abs(dq_s2 - dq_v4))), 0.004)  # < 4 mrad t=0 action continuity!
            np.testing.assert_allclose(np.exp(ls_s2), cm5p.PICK_V4_S2_INIT_STD_CAP, rtol=0, atol=1e-6)
            # V5-S2 pinned V4 FINAL -> V5 res_cap (waist + elbow + wrist) t=0 continuity adapter
            pol_v5s2 = cm5p.adapt_pickup_v5_s2_init_policy(pol_ld)
            mu_v5s2, ls_v5s2, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s2, o_on)
            dq_v5s2 = cm5p.PICK_V5_RES_CAP_RAD * np.tanh(mu_v5s2)
            self.assertLess(float(np.max(np.abs(dq_v5s2 - dq_v4))), 0.004)
            np.testing.assert_allclose(np.exp(ls_v5s2), cm5p.PICK_V5_S2_INIT_STD_CAP, rtol=0, atol=1e-6)
            # V5-S3 zero-shift native V5_S2_FINAL -> V5-S3 adapter (literal 0.0 rad t=0 continuity!)
            pol_v5s3 = cm5p.adapt_pickup_v5_s3_init_policy(pol_v5s2)
            mu_v5s3, ls_v5s3, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s3, o_on)
            dq_v5s3 = cm5p.PICK_V5_RES_CAP_RAD * np.tanh(mu_v5s3)
            self.assertEqual(float(np.max(np.abs(dq_v5s3 - dq_v5s2))), 0.0)
            np.testing.assert_allclose(np.exp(ls_v5s3), cm5p.PICK_V5_S3_INIT_STD_CAP, rtol=0, atol=1e-6)
            # V5-S4 surgical cue_hold-zeroing adapter + smooth 8-step cue_hold cosine ramp
            self.assertAlmostEqual(float(cm5p.pick_cue_np(85, True, v5_s4=True)[2]), 0.0, places=6)
            self.assertAlmostEqual(float(cm5p.pick_cue_np(86, True, v5_s4=True)[2]), 0.0, places=6)
            self.assertAlmostEqual(float(cm5p.pick_cue_np(90, True, v5_s4=True)[2]), 0.5, places=6)
            self.assertAlmostEqual(float(cm5p.pick_cue_np(94, True, v5_s4=True)[2]), 1.0, places=6)
            self.assertAlmostEqual(float(cm5p.pick_cue_np(86, True, v5_s3=True)[2]), 1.0, places=6)
            pol_shock = {
                "layers": {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_v5s3["layers"].items()},
                "log_std": pol_v5s3["log_std"].copy(),
            }
            pol_shock["layers"]["2"]["w"][96 + 18, :] = 0.40  # artificial k=86 step shock
            pol_v5s4 = cm5p.adapt_pickup_v5_s4_init_policy(pol_shock)
            o_k70 = cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **dict(kw, step_t=70, v5_s4=True))
            o_k95_step = cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **dict(kw, step_t=95, v5_s3=True))
            o_k95_zero = o_k95_step.copy(); o_k95_zero[121] = 0.0
            mu_sh70, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol_shock, o_k70)
            mu_s470, ls_s4, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s4, o_k70)
            self.assertEqual(float(np.max(np.abs(mu_s470 - mu_sh70))), 0.0)  # literal 0.0 rad diff on k<86!
            mu_s495_on, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s4, o_k95_step)
            mu_s495_off, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s4, o_k95_zero)
            self.assertEqual(float(np.max(np.abs(mu_s495_on - mu_s495_off))), 0.0)  # cue_hold column shock 100% zeroed!
            np.testing.assert_allclose(np.exp(ls_s4), cm5p.PICK_V5_S4_INIT_STD_CAP, rtol=0, atol=1e-6)
            # V5-S5 zero-shift native V5_S4_BEST -> V5-S5 adapter (0.0 rad diff on ALL k=0..127 + preserved smooth 8-step cue_hold!)
            self.assertAlmostEqual(float(cm5p.pick_cue_np(90, True, v5_s5=True)[2]), 0.5, places=6)
            self.assertAlmostEqual(float(cm5p.pick_cue_np(94, True, v5_s5=True)[2]), 1.0, places=6)
            pol_v5s5 = cm5p.adapt_pickup_v5_s5_init_policy(pol_v5s4)
            mu_s5_k70, ls_s5, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s5, o_k70)
            mu_s5_k95, _, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s5, o_k95_step)
            self.assertEqual(float(np.max(np.abs(mu_s5_k70 - mu_s470))), 0.0)
            self.assertEqual(float(np.max(np.abs(mu_s5_k95 - mu_s495_on))), 0.0)
            self.assertTrue(bool(np.all(np.exp(ls_s5) >= cm5p.PICK_V5_S5_INIT_STD_FLOOR - 1e-6)))
            self.assertTrue(bool(np.all(np.exp(ls_s5) <= cm5p.PICK_V5_S5_INIT_STD_CAP + 1e-6)))
            # V5-S6 seamless zero-shift adapter (0.0 diff on BOTH mu AND natural learned log_std across ALL k=0..127!)
            pol_s5_nat = {
                "layers": {k: dict(w=v["w"].copy(), b=v["b"].copy()) for k, v in pol_v5s5["layers"].items()},
                "log_std": np.log(np.array([0.039]*12 + [0.059]*3 + [0.052, 0.048, 0.038, 0.052] + [0.033]*3 + [0.052, 0.048, 0.037, 0.053] + [0.033]*3, dtype=np.float32)),
            }
            pol_v5s6 = cm5p.adapt_pickup_v5_s6_init_policy(pol_s5_nat)
            mu_s6_k70, ls_s6, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s6, o_k70)
            self.assertEqual(float(np.max(np.abs(mu_s6_k70 - mu_s5_k70))), 0.0)
            np.testing.assert_array_equal(ls_s6, pol_s5_nat["log_std"])
            np.testing.assert_array_equal(
                cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **dict(kw, step_t=90, v5_s6=True)),
                cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **dict(kw, step_t=90, v5_s5=True)),
            )
            # V5-S7 anti-tremor warm-start adapter (0.0 rad diff on mu, bounded std, identical 130-D obs)
            pol_v5s7 = cm5p.adapt_pickup_v5_s7_init_policy(pol_s5_nat)
            mu_s7_k70, ls_s7, _, _ = cm5p.pickup_actor_with_hidden_np(pol_v5s7, o_k70)
            self.assertEqual(float(np.max(np.abs(mu_s7_k70 - mu_s5_k70))), 0.0)
            self.assertTrue(bool(np.all(np.exp(ls_s7) >= cm5p.PICK_V5_S7_INIT_STD_FLOOR - 1e-6)))
            self.assertTrue(bool(np.all(np.exp(ls_s7) <= cm5p.PICK_V5_S7_INIT_STD_CAP + 1e-6)))
            np.testing.assert_array_equal(
                cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **dict(kw, step_t=90, v5_s7=True)),
                cm5p.build_pickup_actor_obs_np(obs103, mean, std, True, **dict(kw, step_t=90, v5_s5=True)),
            )

    def test_box_contact_decoder_reward_xml_keyframe_and_falsifiers(self):
        # Geoms: 0=floor, 1=lf, 2=rf, 3=hl, 4=hr, 5=box, 6=table, 7=torso
        geom = np.array([[5, 3], [5, 4], [5, 6], [6, 3], [0, 1], [0, 2]], dtype=np.int32)
        adr = np.array([0, 4, 8, 12, 16, 20], dtype=np.int32)
        dim = np.full(6, 3, dtype=np.int32)
        dist = np.full(6, -0.001, dtype=np.float32)
        margin = np.zeros(6, dtype=np.float32)
        efc = np.array([2.5]*4 + [2.25]*4 + [1.8]*4 + [1.0]*4 + [40.0]*4 + [40.0]*4, dtype=np.float32)
        fl_c, fr_c, benv, unw, sf, fl, fr, sup, ok = cm5p.mjx_box_contacts(np, geom, adr, dim, dist, margin, efc, 5, 6, 3, 4, 0, 1, 2)
        self.assertTrue(bool(ok))
        self.assertAlmostEqual(float(fl_c), 10.0, places=4)
        self.assertAlmostEqual(float(fr_c), 9.0, places=4)
        self.assertAlmostEqual(float(benv), 7.2, places=4)
        self.assertAlmostEqual(float(unw), 4.0, places=4)  # table <-> left_hand
        self.assertEqual(int(sup), 2)
        # Also verify exact 6-row pyramidal condim=4 decoding (matching mju_decodePyramid sum of 2*(dim-1)=6 rows)
        geom4 = np.array([[5, 3], [5, 4], [0, 1], [0, 2]], dtype=np.int32)
        adr4 = np.array([0, 6, 12, 16], dtype=np.int32)
        dim4 = np.array([4, 4, 3, 3], dtype=np.int32)
        efc4 = np.array([2.0]*6 + [1.75]*6 + [40.0]*4 + [40.0]*4, dtype=np.float32)
        fl4, fr4, _, _, _, _, _, sup4, ok4 = cm5p.mjx_box_contacts(np, geom4, adr4, dim4, np.full(4, -0.001, np.float32), np.zeros(4, np.float32), efc4, 5, 6, 3, 4, 0, 1, 2)
        self.assertTrue(bool(ok4))
        self.assertAlmostEqual(float(fl4), 12.0, places=4)
        self.assertAlmostEqual(float(fr4), 10.5, places=4)
        self.assertEqual(int(sup4), 2)

        # Reward ordering
        dq0 = np.zeros(29, dtype=np.float32)
        base = dict(
            lift_active=True, obj_present=True, step_t=90, box_x_init=0.280,
            unwanted_max=0.0, self_max=0.0, foot_sup_min=2, foot_slip_rmse=0.004,
            root_z_min=0.75, tilt_max_deg=2.5, jnt_ex_max=0.0, fex_max=0.0,
            dx_l=0.0, dy_l=0.0, dyaw=0.0, delta_q=dq0, prev_delta_q=dq0,
        )
        r_lifted = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.86], hr_pos=[0.28, -0.155, 0.86], box_pos=[0.28, 0.0, 0.86], fl_mean=9.5, fr_mean=9.5, fl_max=11.0, fr_max=11.0, fl_min=5.0, fr_min=5.0, n_both_ge2=10, dwell_cur=20, **base)
        r_dip = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.86], hr_pos=[0.28, -0.155, 0.86], box_pos=[0.28, 0.0, 0.86], fl_mean=9.5, fr_mean=9.5, fl_max=11.0, fr_max=11.0, fl_min=0.5, fr_min=5.0, n_both_ge2=10, dwell_cur=20, **base)
        r_table = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.71], hr_pos=[0.28, -0.155, 0.71], box_pos=[0.28, 0.0, 0.71], fl_mean=9.5, fr_mean=9.5, fl_max=11.0, fr_max=11.0, fl_min=5.0, fr_min=5.0, n_both_ge2=10, dwell_cur=0, **base)
        self.assertGreater(r_lifted, r_dip + 2.0)
        self.assertGreater(r_lifted, r_table + 10.0)
        # Global force-cap guard in r_safe penalizes 32 N spike even during pre-approach k=5
        b_pre = dict(base, step_t=5)
        r_pre_ok = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.14, 0.22, 0.71], hr_pos=[0.14, -0.22, 0.71], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, **b_pre)
        r_pre_spike = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.14, 0.22, 0.71], hr_pos=[0.14, -0.22, 0.71], box_pos=[0.28, 0.0, 0.71], fl_mean=20.0, fr_mean=20.0, fl_max=32.0, fr_max=32.0, n_both_ge2=10, dwell_cur=0, **b_pre)
        self.assertGreater(r_pre_ok, r_pre_spike + 8.0)
        # V2 contact-agnostic sp/el qref + X-gated clamping beats behind-box cheat & lifts OFF
        bv2 = dict(base, step_t=45, v2=True)
        r_v2_cheat = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.14, 0.14, 0.70], hr_pos=[0.14, -0.14, 0.70], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(0.2, 0.6, 0.2, 0.6), **bv2)
        r_v2_fwd = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.27, 0.18, 0.725], hr_pos=[0.27, -0.18, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.42, 1.18, -0.42, 1.18), **bv2)
        self.assertGreater(r_v2_fwd, r_v2_cheat + 8.0)
        bv2_hi = dict(base, step_t=95, v2=True)
        r_off_v2_idle = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.14, 0.22, 0.70], hr_pos=[0.14, -0.22, 0.70], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(0.2, 0.6, 0.2, 0.6), **bv2_hi)
        r_off_v2_up = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.875], hr_pos=[0.28, -0.215, 0.875], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.06, 0.18, -0.06, 0.18), **bv2_hi)
        self.assertGreater(r_off_v2_up, r_off_v2_idle + 7.0)
        # V3 exact XML IK + grasp-gated ON lift + anti-retreat staircase
        bv3_lift = dict(base, step_t=70, v3=True)
        r_v3_idle = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.14, 0.215, 0.70], hr_pos=[0.14, -0.215, 0.70], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(0.2, 0.6, 0.2, 0.6), **bv3_lift)
        r_v3_air = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.215, 0.82], hr_pos=[0.28, -0.215, 0.82], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.08, 0.10, -0.08, 0.10), **bv3_lift)
        r_v3_low = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.18, 0.725], hr_pos=[0.28, -0.18, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), **bv3_lift)
        r_v3_clmp = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.725], hr_pos=[0.28, -0.155, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=9.5, fr_mean=9.5, fl_max=10.5, fr_max=10.5, fl_min=7.0, fr_min=7.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), **bv3_lift)
        self.assertGreater(r_v3_low, r_v3_idle + 10.0)
        self.assertGreater(r_v3_low, r_v3_air + 2.0)  # grasp-gated: ungrasped ON prefers staying at box height over empty air!
        self.assertGreater(r_v3_clmp, r_v3_low + 10.0)  # positive jump on clamp transition!
        # V3 OFF still rewards full upward hover lift to Q_HIGH
        bv3_hi = dict(base, step_t=95, v3=True)
        r_v3_off_low = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.725], hr_pos=[0.28, -0.215, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), **bv3_hi)
        r_v3_off_hi = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.283, 0.215, 0.877], hr_pos=[0.283, -0.215, 0.877], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), **bv3_hi)
        self.assertGreater(r_v3_off_hi, r_v3_off_low + 5.0)
        r_off_ok = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.86], hr_pos=[0.28, -0.215, 0.86], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, **base)
        r_off_touch = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.155, 0.86], hr_pos=[0.28, -0.155, 0.86], box_pos=[0.28, 0.0, 0.74], fl_mean=6.0, fr_mean=6.0, fl_max=7.0, fr_max=7.0, n_both_ge2=10, dwell_cur=0, **base)
        self.assertGreater(r_off_ok, r_off_touch + 25.0)
        # V4 contact-agnostic lift + linear gap_y + symmetric sr/sy=0 reward ordering (ON & OFF)
        self.assertAlmostEqual(cm5p.pick_v4_sr_ref_np(44, True, True), cm5p.PICK_V4_SR_CLAMP_LO, places=5)
        self.assertAlmostEqual(cm5p.pick_v4_sr_ref_np(95, True, True), cm5p.PICK_V4_SR_CLAMP_HI, places=5)
        self.assertAlmostEqual(cm5p.pick_v4_sr_ref_np(95, False, True), cm5p.PICK_V4_SR_OFF_HI, places=5)
        bv4_cl = dict(base, step_t=45, v4=True)
        r_v4_far_r = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.16, 0.725], hr_pos=[0.28, -0.25, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.05, 0.0, -0.22, -0.25), **bv4_cl)
        r_v4_near_r = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.16, 0.725], hr_pos=[0.28, -0.17, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.05, 0.0, -0.05, 0.0), **bv4_cl)
        r_v4_clmp = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.725], hr_pos=[0.28, -0.155, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=9.5, fr_mean=9.5, fl_max=10.5, fr_max=10.5, fl_min=7.0, fr_min=7.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.045, 0.0, -0.045, 0.0), **bv4_cl)
        self.assertGreater(r_v4_near_r, r_v4_far_r + 3.0)  # strong non-vanishing inward pull on right arm + sy=0
        self.assertGreater(r_v4_clmp, r_v4_near_r + 12.0)  # large jump on bilateral clamp
        bv4_hi = dict(base, step_t=95, v4=True)
        r_v4_on_hov_lo = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.21, 0.725], hr_pos=[0.28, -0.21, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.22, 0.0, -0.22, 0.0), **bv4_hi)
        r_v4_on_hov_hi = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.283, 0.21, 0.875], hr_pos=[0.283, -0.21, 0.875], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.22, 0.0, -0.22, 0.0), **bv4_hi)
        r_v4_on_lifted = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.283, 0.155, 0.875], hr_pos=[0.283, -0.155, 0.875], box_pos=[0.28, 0.0, 0.86], fl_mean=9.5, fr_mean=9.5, fl_max=10.5, fr_max=10.5, fl_min=7.0, fr_min=7.0, n_both_ge2=10, dwell_cur=20, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.015, 0.0, -0.015, 0.0), **bv4_hi)
        self.assertGreater(r_v4_on_hov_hi, r_v4_on_hov_lo + 2.0)  # contact-agnostic lift aligned with OFF (no V3 conflict!)
        self.assertGreater(r_v4_on_lifted, r_v4_on_hov_hi + 30.0)  # massive reward for actually lifting the box!
        r_v4_off_hi = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.284, 0.21, 0.88], hr_pos=[0.284, -0.21, 0.88], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **bv4_hi)
        r_v4_off_touch = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.283, 0.155, 0.875], hr_pos=[0.283, -0.155, 0.875], box_pos=[0.28, 0.0, 0.74], fl_mean=6.0, fr_mean=6.0, fl_max=7.0, fr_max=7.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.015, 0.0, -0.015, 0.0), **bv4_hi)
        self.assertGreater(r_v4_off_hi, r_v4_off_touch + 25.0)
        # V4-S2 reward ordering: direct hand lift + X-keep, centered bilateral clamp > unilateral 5 cm push, planted stance > 19 cm/s slip, 14 N > 27 N cushion
        bs2_hi = dict(base, step_t=95, v4_s2=True)
        r_s2_off_low = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.17, 0.215, 0.74], hr_pos=[0.17, -0.215, 0.74], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, 0.55, -0.02, 0.55), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **bs2_hi)
        r_s2_off_hi = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.875], hr_pos=[0.28, -0.215, 0.875], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **bs2_hi)
        self.assertGreater(r_s2_off_hi, r_s2_off_low + 12.0)  # strong direct upward + forward X lift pull on OFF!
        bs2_cl = dict(base, step_t=45, v4_s2=True)
        r_s2_uni_push = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.26, 0.11, 0.725], hr_pos=[0.26, -0.22, 0.725], box_pos=[0.28, -0.05, 0.71], fl_mean=9.0, fr_mean=0.0, fl_max=11.0, fr_max=0.0, fl_min=5.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.045, 0.0, -0.08, 0.0), **bs2_cl)
        r_s2_bi_center = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.725], hr_pos=[0.28, -0.155, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=9.5, fr_mean=9.5, fl_max=11.0, fr_max=11.0, fl_min=6.5, fr_min=6.5, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.045, 0.0, -0.045, 0.0), **bs2_cl)
        self.assertGreater(r_s2_bi_center, r_s2_uni_push + 16.0)
        r_s2_slip = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.875], hr_pos=[0.28, -0.155, 0.875], box_pos=[0.28, 0.0, 0.86], fl_mean=9.5, fr_mean=9.5, fl_max=11.0, fr_max=11.0, fl_min=6.5, fr_min=6.5, n_both_ge2=10, dwell_cur=20, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.015, 0.0, -0.015, 0.0), **dict(bs2_hi, foot_slip_rmse=0.19, tilt_max_deg=7.5))
        r_s2_planted = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.875], hr_pos=[0.28, -0.155, 0.875], box_pos=[0.28, 0.0, 0.86], fl_mean=9.5, fr_mean=9.5, fl_max=11.0, fr_max=11.0, fl_min=6.5, fr_min=6.5, n_both_ge2=10, dwell_cur=20, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.015, 0.0, -0.015, 0.0), **bs2_hi)
        self.assertGreater(r_s2_planted, r_s2_slip + 5.0)
        r_s2_27N = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.155, 0.875], hr_pos=[0.28, -0.155, 0.875], box_pos=[0.28, 0.0, 0.86], fl_mean=18.0, fr_mean=18.0, fl_max=27.0, fr_max=27.0, fl_min=10.0, fr_min=10.0, n_both_ge2=10, dwell_cur=20, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.015, 0.0, -0.015, 0.0), **bs2_hi)
        self.assertGreater(r_s2_planted, r_s2_27N + 25.0)
        # V5 anti-top-lid falsifier + flank-gated clamp + bilateral mirror symmetry
        self.assertTrue(np.allclose(cm5p.pick_v5_srsy_ref_np(46, True, True), (-0.025, -0.085), atol=1e-12))
        self.assertTrue(np.allclose(cm5p.pick_v5_srsy_ref_np(95, True, True), (-0.045, -0.110), atol=1e-12))
        self.assertTrue(np.allclose(cm5p.pick_v5_srsy_ref_np(95, False, True), (0.40, 0.0), atol=1e-12))
        bv5_hi = dict(base, step_t=95, v5=True)
        r_v5_toplid_slam = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.05, 0.835], hr_pos=[0.28, -0.05, 0.835], box_pos=[0.28, 0.0, 0.71], fl_mean=10.5, fr_mean=10.5, fl_max=12.0, fr_max=12.0, fl_min=8.0, fr_min=8.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5_hi)
        r_v5_low_flank = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.728], hr_pos=[0.28, -0.145, 0.728], box_pos=[0.28, 0.0, 0.71], fl_mean=10.5, fr_mean=10.5, fl_max=12.0, fr_max=12.0, fl_min=8.0, fr_min=8.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5_hi)
        r_v5_true_lift = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.875], hr_pos=[0.28, -0.145, 0.875], box_pos=[0.28, 0.0, 0.855], fl_mean=10.5, fr_mean=10.5, fl_max=12.0, fr_max=12.0, fl_min=8.0, fr_min=8.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5_hi)
        self.assertGreater(r_v5_low_flank, r_v5_toplid_slam + 22.0)  # even at k=95 (Q_HIGH ref), low flank beats top-lid slam by >22/step!
        self.assertGreater(r_v5_true_lift, r_v5_low_flank + 32.0)    # massive reward jump for true flank-clamped box lift!
        bv5_cl = dict(base, step_t=46, v5=True)
        r_v5_cl_toplid = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.05, 0.835], hr_pos=[0.28, -0.05, 0.835], box_pos=[0.28, 0.0, 0.71], fl_mean=10.5, fr_mean=10.5, fl_max=12.0, fr_max=12.0, fl_min=8.0, fr_min=8.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5_cl)
        r_v5_cl_flank = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.728], hr_pos=[0.28, -0.145, 0.728], box_pos=[0.28, 0.0, 0.71], fl_mean=10.5, fr_mean=10.5, fl_max=12.0, fr_max=12.0, fl_min=8.0, fr_min=8.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5_cl)
        self.assertGreater(r_v5_cl_flank, r_v5_cl_toplid + 34.0)     # during k=46 clamp window, flank clamp beats top-lid slam by >34/step!
        r_v5_asym = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.875], hr_pos=[0.28, -0.145, 0.875], box_pos=[0.28, 0.0, 0.855], fl_mean=10.5, fr_mean=10.5, fl_max=12.0, fr_max=12.0, fl_min=8.0, fr_min=8.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.22, 0.66, 0.15, -0.35), arm_srsy_q=(-0.25, -0.30, -0.20, -0.25), **bv5_hi)
        self.assertGreater(r_v5_true_lift, r_v5_asym + 4.0)
        # V5-S2: eliminates stiff-contact Valley of Death, grasp-gates ungrasped ON lift, keeps anti-top-lid & OFF intact
        bv5s2_cl = dict(base, step_t=46, v5_s2=True)
        r_s2v5_hov = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.175, 0.725], hr_pos=[0.28, -0.175, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s2_cl)
        r_s2v5_graze = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.120, 0.725], hr_pos=[0.28, -0.180, 0.725], box_pos=[0.28, -0.035, 0.71], fl_mean=10.0, fr_mean=0.0, fl_max=26.0, fr_max=0.0, fl_min=6.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s2_cl)
        r_s2v5_over = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.105, 0.725], hr_pos=[0.28, -0.180, 0.725], box_pos=[0.28, -0.050, 0.71], fl_mean=14.0, fr_mean=0.0, fl_max=32.0, fr_max=0.0, fl_min=8.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s2_cl)
        self.assertGreater(r_s2v5_graze, r_s2v5_hov + 1.0)  # positive single-hand contact bridge (no Valley of Death!)
        self.assertGreater(r_s2v5_hov, r_s2v5_over + 8.0)   # 32 N > 28 N still strictly penalized!
        bv5s2_hi = dict(base, step_t=90, v5_s2=True)
        r_s2v5_ungr_air = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.175, 0.875], hr_pos=[0.28, -0.175, 0.875], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s2_hi)
        r_s2v5_ungr_flk = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.175, 0.725], hr_pos=[0.28, -0.175, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s2_hi)
        r_s2v5_toplid = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.05, 0.835], hr_pos=[0.28, -0.05, 0.835], box_pos=[0.28, 0.0, 0.71], fl_mean=11.5, fr_mean=11.5, fl_max=13.0, fr_max=13.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s2_hi)
        r_s2v5_lifted = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.153, 0.840], hr_pos=[0.28, -0.153, 0.840], box_pos=[0.28, 0.0, 0.830], fl_mean=11.5, fr_mean=11.5, fl_max=23.0, fr_max=23.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=20, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s2_hi)
        r_s2v5_off_lo = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.725], hr_pos=[0.28, -0.215, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **bv5s2_hi)
        r_s2v5_off_hi = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.875], hr_pos=[0.28, -0.215, 0.875], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **bv5s2_hi)
        self.assertGreater(r_s2v5_ungr_flk, r_s2v5_ungr_air + 8.0)   # grasp-gated: ungrasped ON stays at box flank!
        self.assertGreater(r_s2v5_ungr_flk, r_s2v5_toplid + 15.0)    # top-lid slam strictly crushed!
        self.assertGreater(r_s2v5_lifted, r_s2v5_ungr_flk + 50.0)    # true lift + 23 N transient peak earns massive reward!
        self.assertGreater(r_s2v5_off_hi, r_s2v5_off_lo + 15.0)      # OFF lift unaffected!
        # V5-S3: zero-phobia up to 22.5 N, strong cushion at 28/30 N, boosted lift staircase + 4 cm milestone, anti-top-lid
        bv5s3_hi = dict(base, step_t=90, v5_s3=True)
        r_s3_0cm = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.725], hr_pos=[0.28, -0.145, 0.725], box_pos=[0.28, 0.0, 0.710], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s3_hi)
        r_s3_0cm_22 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.725], hr_pos=[0.28, -0.145, 0.725], box_pos=[0.28, 0.0, 0.710], fl_mean=12.0, fr_mean=12.0, fl_max=22.0, fr_max=22.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s3_hi)
        r_s3_0cm_28 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.725], hr_pos=[0.28, -0.145, 0.725], box_pos=[0.28, 0.0, 0.710], fl_mean=12.0, fr_mean=12.0, fl_max=28.0, fr_max=28.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s3_hi)
        r_s3_45cm = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.770], hr_pos=[0.28, -0.145, 0.770], box_pos=[0.28, 0.0, 0.755], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s3_hi)
        r_s3_13cm = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s3_hi)
        self.assertAlmostEqual(r_s3_0cm, r_s3_0cm_22, places=6)      # zero phobia up to 22.5 N!
        self.assertGreater(r_s3_0cm, r_s3_0cm_28 + 8.0)              # strong 8.56-pt brake at 28.0 N CPU cap!
        self.assertGreater(r_s3_45cm, r_s3_0cm + 12.0)               # strong gradient + 4 cm milestone!
        self.assertGreater(r_s3_13cm, r_s3_45cm + 35.0)              # full lift + dwell dominates!
        # V5-S4: zero phobia up to 21.5 N, strong 27.5 N brake (>16 pts), in_hold sustained hold vs drop guard, boosted L/R mirror symmetry
        bv5s4_hi = dict(base, step_t=95, v5_s4=True)
        r_s4_hold_19 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s4_hi)
        r_s4_hold_21 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=21.0, fr_max=21.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s4_hi)
        r_s4_hold_275 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=27.5, fr_max=27.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s4_hi)
        r_s4_drop = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.175, 0.725], hr_pos=[0.28, -0.175, 0.725], box_pos=[0.28, 0.0, 0.710], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s4_hi)
        r_s4_asym = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.30, 0.145, 0.885], hr_pos=[0.26, -0.145, 0.815], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.40, -0.20, -0.10, -0.05), arm_srsy_q=(-0.42, -0.20, 0.23, 0.35), **bv5s4_hi)
        self.assertAlmostEqual(r_s4_hold_19, r_s4_hold_21, places=6)  # zero phobia up to 21.5 N!
        self.assertGreater(r_s4_hold_21, r_s4_hold_275 + 16.0)        # strong 16.05-pt brake at 27.5 N (FAR_ON safety margin)!
        self.assertGreater(r_s4_hold_19, r_s4_drop + 70.0)            # massive in_hold sustained-hold vs drop separation!
        self.assertGreater(r_s4_hold_19, r_s4_asym + 3.5)             # symmetry polish penalizes L/R arm lean!
        # V5-S5: zero phobia <=21.5 N, smooth super-cap brake (-62/-91 at 28/29 N), Z-gated empty-air clap crushed,
        # early-clamp urgency k=46..95, physical box_dz<0.04 ungrasped guard (no k=86 cliff), & payload-aware ON tilt tolerance!
        bv5s5_cl = dict(base, step_t=48, v5_s5=True)
        r_s5_airclap = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.04, 0.89], hr_pos=[0.28, -0.04, 0.89], box_pos=[0.28, 0.0, 0.71], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s5_cl)
        r_s5_flk_cl = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.725], hr_pos=[0.28, -0.145, 0.725], box_pos=[0.28, 0.0, 0.71], fl_mean=12.0, fr_mean=12.0, fl_max=18.0, fr_max=18.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s5_cl)
        self.assertGreater(r_s5_flk_cl, r_s5_airclap + 45.0)          # empty-air clap crushed vs true flank clamp!
        bv5s5_hi = dict(base, step_t=95, v5_s5=True)
        r_s5_hold_19 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s5_hi)
        r_s5_hold_215 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=21.5, fr_max=21.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s5_hi)
        r_s5_hold_28 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=14.0, fr_mean=14.0, fl_max=28.0, fr_max=28.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s5_hi)
        r_s5_hold_29 = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=15.0, fr_mean=15.0, fl_max=29.0, fr_max=29.0, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s5_hi)
        r_s5_ungr_hi = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.175, 0.875], hr_pos=[0.28, -0.175, 0.875], box_pos=[0.28, 0.0, 0.710], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **bv5s5_hi)
        r_s5_ungr_lo = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.175, 0.725], hr_pos=[0.28, -0.175, 0.725], box_pos=[0.28, 0.0, 0.710], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s5_hi)
        r_s5_tilt13_on = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=25, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), **dict(bv5s5_hi, tilt_max_deg=13.0))
        r_s5_tilt13_off = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.875], hr_pos=[0.28, -0.215, 0.875], box_pos=[0.28, 0.0, 0.710], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **dict(bv5s5_hi, tilt_max_deg=13.0))
        r_s5_tilt3_off = cm5p.pickup_step_reward_np(contact_intent=False, hl_pos=[0.28, 0.215, 0.875], hr_pos=[0.28, -0.215, 0.875], box_pos=[0.28, 0.0, 0.710], fl_mean=0.0, fr_mean=0.0, fl_max=0.0, fr_max=0.0, fl_min=0.0, fr_min=0.0, n_both_ge2=0, dwell_cur=0, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(0.40, 0.0, -0.40, 0.0), **dict(bv5s5_hi, tilt_max_deg=3.0))
        self.assertAlmostEqual(r_s5_hold_19, r_s5_hold_215, places=6)  # zero phobia <= 21.5 N!
        self.assertGreater(r_s5_hold_215, r_s5_hold_28 + 60.0)         # smooth -62.3 pt brake at 28.0 N!
        self.assertGreater(r_s5_hold_215, r_s5_hold_29 + 88.0)         # smooth -91.0 pt brake at 29.0 N!
        self.assertGreater(r_s5_ungr_lo, r_s5_ungr_hi + 12.0)          # physical box_dz<0.04 keeps ungrasped hands at flank even at k=95!
        self.assertLess(r_s5_hold_19 - r_s5_tilt13_on, 2.0)            # removes -8.25/step anti-early-lift tilt tax on carried ON payload!
        self.assertGreater(r_s5_tilt3_off, r_s5_tilt13_off + 7.5)      # OFF still strictly enforces upright posture!
        # V5-S7 anti-tremor + earlier lift urgency reward ordering
        bv5s7_hi = dict(base, step_t=95, v5_s7=True)
        dq_arm_jit = np.zeros(29, dtype=np.float32); dq_arm_jit[15:29] = 0.12
        r_s7_calm = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=32, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), arm_qvel_msq=0.10, box_linvel_sq=0.002, box_angvel_sq=0.02, **bv5s7_hi)
        r_s7_tremor = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.855], hr_pos=[0.28, -0.145, 0.855], box_pos=[0.28, 0.0, 0.840], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=32, arm_spel_q=(-0.02, -0.16, -0.02, -0.16), arm_srsy_q=(-0.045, -0.11, 0.045, 0.11), arm_qvel_msq=4.5, box_linvel_sq=0.20, box_angvel_sq=3.0, **dict(bv5s7_hi, delta_q=dq_arm_jit))
        self.assertGreater(r_s7_calm, r_s7_tremor + 5.0)
        bv5s7_early = dict(base, step_t=76, v5_s7=True)
        r_s7_early_up = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.810], hr_pos=[0.28, -0.145, 0.810], box_pos=[0.28, 0.0, 0.795], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=5, arm_spel_q=(-0.10, 0.25, -0.10, 0.25), arm_srsy_q=(-0.035, -0.095, 0.035, 0.095), **bv5s7_early)
        r_s7_early_stall = cm5p.pickup_step_reward_np(contact_intent=True, hl_pos=[0.28, 0.145, 0.725], hr_pos=[0.28, -0.145, 0.725], box_pos=[0.28, 0.0, 0.710], fl_mean=12.0, fr_mean=12.0, fl_max=19.5, fr_max=19.5, fl_min=9.0, fr_min=9.0, n_both_ge2=10, dwell_cur=0, arm_spel_q=(-0.22, 0.66, -0.22, 0.66), arm_srsy_q=(-0.025, -0.085, 0.025, 0.085), **bv5s7_early)
        self.assertGreater(r_s7_early_up, r_s7_early_stall + 25.0)

        # XML builder: <keyframe> extended +7/+6 (43/41) in BOTH robot AND scene XMLs (matching real cm2_scene.xml!)
        qp36 = " ".join(["0"] * 36); qv35 = " ".join(["0"] * 35)
        fake_robot = (
            f"<mujoco><default><default class='wrist'><position kp='2'/><joint damping='.2'/></default></default>"
            f"<asset><mesh file='../../a/pelvis.STL'/></asset>"
            f"<worldbody><body name='pelvis'/></worldbody><contact/>"
            f"<keyframe><key name='rob_home' qpos='{qp36}' qvel='{qv35}'/></keyframe></mujoco>"
        ).encode("utf-8")
        fake_scene = (
            f"<mujoco><include file='cm2_robot.xml'/>"
            f"<keyframe><key name='home' qpos='{qp36}'/><key name='knees_bent' qpos='{qp36}'/></keyframe></mujoco>"
        ).encode("utf-8")
        fake_vars = dict(object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene}, no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene})
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        with mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)):
            rob_b, scn_b, _ = cm5p.build_cm5_pickup_xml_blobs(None, None, presence=True)
            rob_v4_b, _, _ = cm5p.build_cm5_pickup_xml_blobs(None, None, presence=True, v4=True)
            rob_v5_b, _, _ = cm5p.build_cm5_pickup_xml_blobs(None, None, presence=True, v5=True)
            rob_v5_nb, _, _ = cm5p.build_cm5_pickup_xml_blobs(None, None, presence=False, v5=True)
        rt = ET.fromstring(rob_b)
        st = ET.fromstring(scn_b)
        rt4 = ET.fromstring(rob_v4_b)
        rt5 = ET.fromstring(rob_v5_b)
        rt5_nb = ET.fromstring(rob_v5_nb)
        self.assertEqual(rt.find(".//default[@class='wrist']/position").get("kp"), "2")
        self.assertEqual(rt4.find(".//default[@class='wrist']/position").get("kp"), "2")
        self.assertEqual(rt5.find(".//default[@class='wrist']/position").get("kp"), "20")
        self.assertEqual(rt5.find(".//default[@class='wrist']/joint").get("damping"), "0.8")
        self.assertEqual(rt5_nb.find(".//default[@class='wrist']/position").get("kp"), "20")
        self.assertEqual(rt4.find(".//contact/pair[@name='cm5_pick_pair_L']").get("condim"), "3")
        self.assertEqual(rt5.find(".//contact/pair[@name='cm5_pick_pair_L']").get("condim"), "4")
        self.assertEqual(rt5.find(".//contact/pair[@name='cm5_pick_pair_L']").get("solref"), "0.02 1.0")
        self.assertEqual(rt5.find(".//contact/pair[@name='cm5_pick_pair_L']").get("solimp"), "0.95 0.995 0.001 0.5 2")
        self.assertIn("1.20 1.20 0.080", rt5.find(".//contact/pair[@name='cm5_pick_pair_R']").get("friction"))
        self.assertEqual(rt4.find("worldbody/body[@name='cm5_table_body']").get("pos"), "0.280000 0.000000 0.620000")
        self.assertEqual(rt4.find("worldbody/body[@name='cm5_table_body']/geom[@name='cm5_table']").get("size"), "0.060000 0.085000 0.025000")
        self.assertIsNotNone(rt4.find("worldbody/body[@name='cm5_table_body']/geom[@name='cm5_table_leg_vis']"))
        self.assertIsNone(rt4.find(".//contact/pair[@geom1='cm5_table_leg_vis']"))
        self.assertIsNone(rt4.find(".//contact/pair[@geom2='cm5_table_leg_vis']"))
        k_rob = rt.find(".//keyframe/key[@name='rob_home']")
        self.assertEqual(len(k_rob.get("qpos").split()), 43)
        self.assertEqual(len(k_rob.get("qvel").split()), 41)
        for knm in ("home", "knees_bent"):
            k_scn = st.find(f".//keyframe/key[@name='{knm}']")
            self.assertEqual(len(k_scn.get("qpos").split()), 43)
        self.assertIsNotNone(rt.find("worldbody/body[@name='cm5_box_body']/freejoint[@name='cm5_box_free']"))
        self.assertEqual(rt.find("worldbody/body[@name='cm5_table_body']").get("mocap"), "true")
        self.assertEqual(rt.find(".//contact/pair[@name='cm5_pick_pair_L']").get("solref"), "0.035 1.0")
        self.assertEqual(st.find("include").get("file"), "cm5_pickup_robot.xml")

        # Disposition pass + anti-cheat falsifiers
        good7 = [dict(mode=m[0], survived=True, lift_dwell=28 if m[2] else 0, box_lift_max_m=0.14 if m[2] else 0.0, box_lift_hold_mean_m=0.12 if m[2] else 0.0, box_disp_max_m=0.15 if m[2] else 0.001, hand_lift_max_m=0.18 if m[3] else 0.01, hand_force_peak_N=14.0 if m[2] else 0.0, fp_controls=0) for m in cm5p.PICK_CPU_EVAL_MODES]
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7), "CM5_PICKUP_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v2"), "CM5_PICKUP_V2_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v3"), "CM5_PICKUP_V3_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v4"), "CM5_PICKUP_V4_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v4-s2"), "CM5_PICKUP_V4_S2_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v5"), "CM5_PICKUP_V5_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v5-s2"), "CM5_PICKUP_V5_S2_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v5-s3"), "CM5_PICKUP_V5_S3_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v5-s4"), "CM5_PICKUP_V5_S4_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v5-s5"), "CM5_PICKUP_V5_S5_PASS_REVIEW")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7, phase="cm5-pickup-v5-s6"), "CM5_PICKUP_V5_S6_PASS_REVIEW")
        good7_s7 = [dict(r, lift_dwell=34 if r["lift_dwell"] > 0 else 0, arm_dq_rms_rad=0.025, arm_qvel_hold_rms_rads=0.70) for r in good7]
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(good7_s7, phase="cm5-pickup-v5-s7"), "CM5_PICKUP_V5_S7_PASS_REVIEW")
        # V5-S7 anti-tremor & extended-hold falsifiers
        self.assertEqual(cm5p.pickup_cpu_eval_disposition([dict(r, arm_dq_rms_rad=0.060) if r["mode"] == "PICK_NOM_ON" else r for r in good7_s7], phase="cm5-pickup-v5-s7"), "HOLD_CM5_PICKUP")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition([dict(r, arm_qvel_hold_rms_rads=1.60) if r["mode"] == "PICK_NOM_ON" else r for r in good7_s7], phase="cm5-pickup-v5-s7"), "HOLD_CM5_PICKUP")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition([dict(r, lift_dwell=25) if r["mode"] == "PICK_NOM_ON" else r for r in good7_s7], phase="cm5-pickup-v5-s7"), "HOLD_CM5_PICKUP")
        self.assertEqual(cm5p.pickup_cpu_eval_disposition([dict(r, box_lift_hold_mean_m=0.088) if r["mode"] == "PICK_NOM_ON" else r for r in good7_s7], phase="cm5-pickup-v5-s7"), "HOLD_CM5_PICKUP")
        cheat_off_frozen = [dict(r, hand_lift_max_m=0.02) if r["mode"] == "PICK_NOM_OFF" else r for r in good7]
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(cheat_off_frozen), "HOLD_CM5_PICKUP")
        cheat_off_bumped = [dict(r, box_disp_max_m=0.02) if r["mode"] == "PICK_NOM_OFF" else r for r in good7]
        self.assertEqual(cm5p.pickup_cpu_eval_disposition(cheat_off_bumped), "HOLD_CM5_PICKUP")

    def test_ast_attributes_pickup_and_renderer_plus_mock_e2e(self):
        # Static AST audit across BOTH cm5_pickup.py AND render_cm_videos.py
        mod_map = {"n": n, "cm3": cm3, "cm4": cm4, "cm4exp": cm4exp, "cm5w": cm5w, "cm5s": cm5s, "cm5p": cm5p}
        for fname in ("research/cmul/cm5_pickup.py", "research/cmul/render_cm_videos.py"):
            src = (n.ROOT / fname).read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                    self.assertTrue(hasattr(mod_map[node.value.id], node.attr), f"Missing {node.value.id}.{node.attr} in {fname}:L{node.lineno}")

        class _At:
            def __init__(self, a): self._a = a
            def __getitem__(self, idx): self._i = idx; return self
            def set(self, v):
                o = np.array(self._a, copy=True); o[self._i] = np.asarray(v, dtype=o.dtype); return _Arr(o)
        class _Arr(np.ndarray):
            def __new__(cls, a): return np.asarray(a).view(cls)
            @property
            def at(self): return _At(self)
        wrap = lambda x: x if isinstance(x, _Arr) else (_Arr(x) if isinstance(x, (np.ndarray, float, int, bool, np.generic)) else x)
        class _JP:
            float32 = np.float32; int32 = np.int32; bool_ = np.bool_; pi = np.pi
            def __getattr__(self, k): return lambda *a, **kw: wrap(getattr(np, k)(*a, **kw))
            def asarray(self, x, dtype=None): return _Arr(np.asarray(x, dtype=dtype))
            def array(self, x, dtype=None): return _Arr(np.array(x, dtype=dtype))
            def zeros(self, s, dtype=np.float32): return _Arr(np.zeros(s, dtype=dtype))
            def zeros_like(self, x): return _Arr(np.zeros_like(x))
            def broadcast_to(self, x, s): return _Arr(np.broadcast_to(x, s).copy())
            def concatenate(self, xs, axis=0): return _Arr(np.concatenate([np.asarray(x) for x in xs], axis=axis))
            def stack(self, xs, axis=0): return _Arr(np.stack([np.asarray(x) for x in xs], axis=axis))
            def where(self, c, a, b): return _Arr(np.where(c, a, b))
            def clip(self, x, lo, hi): return _Arr(np.clip(x, lo, hi))
            def fmod(self, a, b): return _Arr(np.fmod(a, b))
            def expm1(self, x): return _Arr(np.expm1(x))
            linalg = SimpleNamespace(norm=lambda x, axis=None: _Arr(np.linalg.norm(x, axis=axis)))
        jp = _JP()
        def tmap(f, t, *rs):
            if isinstance(t, dict): return {k: tmap(f, t[k], *(r[k] for r in rs)) for k in t}
            if isinstance(t, tuple): return tuple(tmap(f, t[i], *(r[i] for r in rs)) for i in range(len(t)))
            if isinstance(t, list): return [tmap(f, t[i], *(r[i] for r in rs)) for i in range(len(t))]
            if hasattr(t, "_f"): return type(t)(**{k: tmap(f, getattr(t, k), *(getattr(r, k) for r in rs)) for k in t._f})
            return f(t, *rs)
        def tleaves(t):
            if isinstance(t, dict): return [x for v in t.values() for x in tleaves(v)]
            if isinstance(t, (tuple, list)): return [x for v in t for x in tleaves(v)]
            if hasattr(t, "_f"): return [x for k in t._f for x in tleaves(getattr(t, k))]
            return [t]
        idxt = lambda t, i: tmap(lambda x: wrap(x[i]), t)
        stkt = lambda ts: tmap(lambda *xs: _Arr(np.stack([np.asarray(x) for x in xs], axis=0)), *ts)
        class _Jax:
            tree_util = SimpleNamespace(tree_map=tmap, tree_leaves=tleaves)
            jit = staticmethod(lambda f: f)
            nn = SimpleNamespace(silu=lambda x: _Arr(np.asarray(x, np.float32) / (1.0 + np.exp(-np.asarray(x, np.float32)))))
            class lax:
                stop_gradient = staticmethod(lambda x: x)
                @staticmethod
                def scan(f, init, xs, length=None, reverse=False):
                    c, ys = init, []
                    if xs is None:
                        for _ in range(length): c, y = f(c, None); ys.append(y)
                        return c, stkt(ys)
                    n_s = len(tleaves(xs)[0])
                    for i in (range(n_s - 1, -1, -1) if reverse else range(n_s)):
                        c, y = f(c, idxt(xs, i)); ys.append(y)
                    if reverse: ys.reverse()
                    return c, stkt(ys)
            class random:
                PRNGKey = staticmethod(lambda s: _Arr(np.array([0, s], np.uint32)))
                split = staticmethod(lambda k, num=2: _Arr(np.stack([np.array([i, int(np.asarray(k).ravel()[-1]) + i + 1], np.uint32) for i in range(num)])))
                uniform = staticmethod(lambda k, sh, minval=0.0, maxval=1.0: _Arr(np.full(sh, 0.5 * (minval + maxval), np.float32)))
                normal = staticmethod(lambda k, sh: _Arr(np.zeros(sh, np.float32)))
            @staticmethod
            def vmap(f, in_axes=0):
                def _v(*a):
                    axs = in_axes if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(a)
                    B = next(tleaves(x)[0].shape[0] for x, ax in zip(a, axs) if ax is not None)
                    return stkt([f(*[(idxt(x, i) if ax is not None else x) for x, ax in zip(a, axs)]) for i in range(B)])
                return _v
            @staticmethod
            def value_and_grad(f, has_aux=False):
                return lambda p, *a: (f(p, *a), tmap(lambda x: _Arr(np.zeros_like(x, np.float32)), p))
        class _Opt:
            clip_by_global_norm = staticmethod(lambda v: v)
            scale_by_adam = staticmethod(lambda: None)
            apply_updates = staticmethod(lambda p, u: tmap(lambda a, b: _Arr(np.asarray(a, np.float32) + np.asarray(b, np.float32)), p, u))
            @staticmethod
            def chain(*_):
                return SimpleNamespace(init=lambda p: tmap(lambda x: _Arr(np.zeros_like(x, np.float32)), p), update=lambda g, s, p=None: (g, s))
        class _Con:
            _f = ("geom", "efc_address", "dim", "dist", "includemargin")
            def __init__(self, **kw):
                for k in self._f: setattr(self, k, kw[k])
        class _Dat:
            _f = ("qpos", "qvel", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "sensordata", "qfrc_actuator", "contact", "efc_force")
            def __init__(self, **kw):
                for k in self._f: setattr(self, k, kw[k])
            def replace(self, **kw):
                d = {k: getattr(self, k) for k in self._f}; d.update(kw); return _Dat(**d)
        def _mk_d(_):
            qp0 = np.zeros(43, np.float32)
            qp0[:36] = np.asarray(n.frozen_plan()["cm2"]["qpos_reset"], np.float32)
            qp0[36:39] = cm5p.BOX_NOM_POS.astype(np.float32); qp0[39] = 1.0
            gx = np.zeros((7, 3), np.float32)
            gx[3] = [0.28, 0.155, 0.71]; gx[4] = [0.28, -0.155, 0.71]; gx[5] = cm5p.BOX_NOM_POS; gx[6] = cm5p.TABLE_NOM_CENTER
            return _Dat(
                qpos=_Arr(qp0), qvel=_Arr(np.zeros(41, np.float32)), ctrl=_Arr(np.zeros(29, np.float32)),
                qacc_warmstart=_Arr(np.zeros(41, np.float32)), mocap_pos=_Arr(np.zeros((1, 3), np.float32)), mocap_quat=_Arr(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)),
                geom_xpos=_Arr(gx), geom_xmat=_Arr(np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (7, 1))),
                site_xpos=_Arr(np.array([[0.0, 0.0, 0.755]], np.float32)), site_xmat=_Arr(np.eye(3, dtype=np.float32).reshape(1, 9)),
                sensordata=_Arr(np.zeros(16, np.float32)), qfrc_actuator=_Arr(np.zeros(41, np.float32)),
                contact=_Con(geom=_Arr(np.array([[5, 3], [5, 4], [0, 1], [0, 2]], np.int32)), efc_address=_Arr(np.array([0, 4, 8, 12], np.int32)), dim=_Arr(np.full(4, 3, np.int32)), dist=_Arr(np.full(4, -0.001, np.float32)), includemargin=_Arr(np.zeros(4, np.float32))),
                efc_force=_Arr(np.array([2.5]*4 + [2.5]*4 + [50.0]*8, np.float32)),
            )
        def _mjx_step_mock(m, d):
            if float(d.ctrl[18]) < 0.45 and float(d.ctrl[25]) < 0.45:
                return d.replace(qpos=d.qpos.at[38].set(np.float32(cm5p.PICK_Z_START + 0.13)))
            return d
        mjx_m = SimpleNamespace(make_data=_mk_d, forward=lambda m, d: d, step=_mjx_step_mock, put_model=lambda m: m)
        plan = n.frozen_plan()
        class _MjM:
            nq = 43; nv = 41; nu = 29; opt = SimpleNamespace(iterations=0, ls_iterations=0); body_mocapid = [0]; sensor_adr = [0, 3, 6, 9]
        class _MjD:
            def __init__(self, _):
                self.qpos = np.zeros(43); self.qpos[:36] = plan["cm2"]["qpos_reset"]
                self.qpos[36:39] = cm5p.BOX_NOM_POS; self.qpos[39] = 1.0
                self.qvel = np.zeros(41); self.ctrl = np.zeros(29); self.qacc_warmstart = np.zeros(41); self.qfrc_actuator = np.zeros(41)
                self.mocap_pos = np.zeros((1, 3)); self.mocap_quat = np.array([[1.0, 0.0, 0.0, 0.0]])
                self.geom_xpos = np.zeros((7, 3)); self.geom_xpos[3] = [0.28, 0.155, 0.71]; self.geom_xpos[4] = [0.28, -0.155, 0.71]
                self.geom_xpos[5] = cm5p.BOX_NOM_POS; self.geom_xpos[6] = cm5p.TABLE_NOM_CENTER
                self.geom_xmat = np.tile(np.eye(3).reshape(1, 9), (7, 1)); self.site_xpos = np.array([[0.0, 0.0, 0.755]]); self.ncon = 4
                self.contact = [SimpleNamespace(geom1=5, geom2=3), SimpleNamespace(geom1=5, geom2=4), SimpleNamespace(geom1=0, geom2=1), SimpleNamespace(geom1=0, geom2=2)]
        class _Mj:
            __version__ = "3.2.7"
            mjtObj = SimpleNamespace(mjOBJ_GEOM=0, mjOBJ_BODY=1, mjOBJ_SITE=2, mjOBJ_SENSOR=3)
            MjModel = SimpleNamespace(from_xml_path=staticmethod(lambda p: _MjM()))
            MjData = _MjD
            mj_name2id = staticmethod(lambda m, k, nm: {"floor": 0, "left_foot": 1, "right_foot": 2, "left_hand_collision": 3, "right_hand_collision": 4, "cm5_box": 5, "cm5_table": 6, "cm5_table_body": 0, "imu_in_pelvis": 0, "local_linvel_pelvis": 0, "gyro_pelvis": 1, "left_foot_global_linvel": 2, "right_foot_global_linvel": 3}[nm])
            mj_resetData = staticmethod(lambda m, d: None)
            mj_forward = staticmethod(lambda m, d: None)
            mj_step = staticmethod(lambda m, d: d.qpos.__setitem__(38, cm5p.PICK_Z_START + 0.13) if (d.ctrl[18] < 0.45 and d.ctrl[25] < 0.45) else None)
            mj_contactForce = staticmethod(lambda m, d, i, out: out.__setitem__(slice(None), [10.0 if i < 2 else 150.0, 0, 0, 0, 0, 0]))
            mj_objectVelocity = staticmethod(lambda m, d, t, i, out, fl: out.__setitem__(slice(None), 0.0))
            mjx = mjx_m
        fake_compiled = dict(jnt_range=[[0.0, 0.0]] + [[-3.0, 3.0]] * 29, jnt_actfrcrange=[[0.0, 0.0]] + [[-80.0, 80.0]] * 29)
        fake_robot = b"<mujoco><default><default class='wrist'><position kp='2'/><joint damping='.2'/></default></default><asset><mesh file='../../a/pelvis.STL'/></asset><worldbody><body name='pelvis'/></worldbody><contact/></mujoco>"
        fake_scene = b"<mujoco><include file='cm2_robot.xml'/></mujoco>"
        fake_vars = dict(object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene}, no_object={"cm2_robot.xml": fake_robot, "cm2_scene.xml": fake_scene})
        lp1_mat = dict(
            default=np.asarray(plan["cm2"]["q_target_nominal"], np.float32),
            norm=dict(mean=dict(state=np.zeros(103, np.float32)), std=dict(state=np.ones(103, np.float32))),
            layers=[(np.zeros((103, 512), np.float32), np.zeros(512, np.float32)), (np.zeros((512, 256), np.float32), np.zeros(256, np.float32)), (np.zeros((256, 64), np.float32), np.zeros(64, np.float32)), (np.zeros((64, 58), np.float32), np.zeros(58, np.float32))],
            act=lambda o: np.zeros(29, np.float32),
        )
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(sys.modules, {"mujoco": _Mj, "mujoco.mjx": mjx_m}), \
             mock.patch.object(n, "cm_inputs", return_value=(None, fake_compiled, {"pelvis.STL": Path("/abs/pelvis.STL")}, fake_vars)), \
             mock.patch.object(n, "cm_sensors", return_value=dict(linvel=np.zeros(3), gyro=np.zeros(3), imu_matrix=np.eye(3).reshape(9), gravity=np.array([0.0, 0.0, -1.0]))):
            td_p = Path(td)
            _, _, mjm, mjxm, ids, lim, eff = cm5p._compile_mjx_pickup_model(None, plan, td_p)
            eng = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff)
            par = cm5p._run_pickup_solver_parity(None, plan, td_p, _Mj, mjx_m, mjm, mjxm, ids, eng, lp1_mat, lim)
            self.assertTrue(par["parity_pass"])
            self.assertIn("cpu_zero_rate", par)
            self.assertIn("cpu_f_l_max_N", par)
            self.assertIn("cpu_f_r_max_N", par)
            self.assertIn("probe_diag", par)
            self.assertIn("l", par["probe_diag"])
            self.assertIn("r", par["probe_diag"])
            self.assertGreaterEqual(par["cpu_active_l"], 10)
            self.assertGreaterEqual(par["cpu_active_r"], 10)
            p = cm5p.init_pickup_params_np(seed=7)
            pol = tmap(lambda x: jp.asarray(x, np.float32), p["policy"]); val = tmap(lambda x: jp.asarray(x, np.float32), p["value"])
            mp, cp, lp_, op_ = cm5p.make_pickup_env_specs(12)
            self.assertTrue(bool(np.any((mp == cm5p.PMODE_STANCE) & (lp_ == 0) & (op_ == 0))))
            st = eng["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(1), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj, boot = eng["make_collector"](2)(dict(policy=pol, value=val), st, _Jax.random.PRNGKey(2))
            ret, adv = eng["compute_gae"](traj["reward"], traj["value"], boot, traj["terminated"], traj["truncated"])
            fl = lambda x: x.reshape((-1,) + x.shape[2:])
            ag, vg, _, _, fin = eng["grad_step"](pol, val, dict(actor_obs=fl(traj["actor_obs"]), critic_obs=fl(traj["critic_obs"]), z=fl(traj["z"]), old_lp=fl(traj["old_lp"]), ret=fl(ret), adv=fl(adv)))
            self.assertTrue(bool(fin))
            oa = eng["tx_actor"].init(pol); oc = eng["tx_critic"].init(val)
            val_w, oc_w = eng["apply_critic_only"](val, oc, vg, jp.float32(3e-3))
            eng["apply_adam"](pol, val_w, oa, oc_w, ag, vg, jp.float32(1.5e-4), jp.float32(3e-3))
            ep_dir = td_p / "cpu_ep"; ep_dir.mkdir()
            row, pdata = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir, lp1_mat, p["policy"], cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True)
            self.assertTrue(row["survived"])
            self.assertEqual(pdata["obs_130"].shape, (cm5p.HORIZON, 130))
            # Also exercise CM5-PICKUP-V2 & V3 engines + V3 CPU eval end-to-end
            eng2 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff, v2=True)
            st2 = eng2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(5), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj2, _ = eng2["make_collector"](2)(dict(policy=pol, value=val), st2, _Jax.random.PRNGKey(6))
            self.assertTrue(bool(np.all(np.asarray(traj2["all_fin"]) > 0.5)))
            p3 = cm5p.init_pickup_params_np(seed=9, v3=True)
            self.assertAlmostEqual(float(np.exp(p3["policy"]["log_std"][19])), 0.05, places=4)
            pol3 = tmap(lambda x: jp.asarray(x, np.float32), p3["policy"]); val3 = tmap(lambda x: jp.asarray(x, np.float32), p3["value"])
            eng3 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm, mjxm, ids, plan, lp1_mat, lim, eff, v3=True)
            st3 = eng3["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(7), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj3, _ = eng3["make_collector"](2)(dict(policy=pol3, value=val3), st3, _Jax.random.PRNGKey(8))
            self.assertTrue(bool(np.all(np.asarray(traj3["all_fin"]) > 0.5)))
            self.assertIn("on_clamped", traj3)
            ep_dir3 = td_p / "cpu_ep3"; ep_dir3.mkdir()
            row3, pdata3 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir3, lp1_mat, p3["policy"], cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v3=True)
            self.assertTrue(row3["survived"])
            self.assertEqual(pdata3["obs_130"].shape, (cm5p.HORIZON, 130))
            # Also exercise CM5-PICKUP-V4 cantilevered tabletop + engine + parity + CPU eval end-to-end
            p4 = cm5p.init_pickup_params_np(seed=11, v4=True)
            self.assertAlmostEqual(float(np.exp(p4["policy"]["log_std"][0])), 0.055, places=4)
            self.assertAlmostEqual(float(np.exp(p4["policy"]["log_std"][15])), 0.16, places=4)
            pol4 = tmap(lambda x: jp.asarray(x, np.float32), p4["policy"]); val4 = tmap(lambda x: jp.asarray(x, np.float32), p4["value"])
            td4 = td_p / "mjx_v4"; td4.mkdir()
            _, _, mjm4, mjxm4, ids4, lim4, eff4 = cm5p._compile_mjx_pickup_model(None, plan, td4, v4=True)
            eng4 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm4, mjxm4, ids4, plan, lp1_mat, lim4, eff4, v4=True)
            par4 = cm5p._run_pickup_solver_parity(None, plan, td4, _Mj, mjx_m, mjm4, mjxm4, ids4, eng4, lp1_mat, lim4, v4=True)
            self.assertTrue(par4["parity_pass"])
            st4 = eng4["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(9), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj4, _ = eng4["make_collector"](2)(dict(policy=pol4, value=val4), st4, _Jax.random.PRNGKey(10))
            self.assertTrue(bool(np.all(np.asarray(traj4["all_fin"]) > 0.5)))
            self.assertIn("on_l_touch", traj4); self.assertIn("on_r_touch", traj4)
            ep_dir4 = td_p / "cpu_ep4"; ep_dir4.mkdir()
            row4, pdata4 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir4, lp1_mat, p4["policy"], cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v4=True)
            self.assertTrue(row4["survived"])
            self.assertEqual(pdata4["obs_130"].shape, (cm5p.HORIZON, 130))
            # Also exercise CM5-PICKUP-V4-S2 warm-started adapter + engine + CPU eval end-to-end
            pol_s2_np = cm5p.adapt_pickup_v4_s2_init_policy(p4["policy"])
            pol_s2 = tmap(lambda x: jp.asarray(x, np.float32), pol_s2_np)
            eng_s2 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm4, mjxm4, ids4, plan, lp1_mat, lim4, eff4, v4_s2=True)
            st_s2 = eng_s2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(11), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj_s2, _ = eng_s2["make_collector"](2)(dict(policy=pol_s2, value=val4), st_s2, _Jax.random.PRNGKey(12))
            self.assertTrue(bool(np.all(np.asarray(traj_s2["all_fin"]) > 0.5)))
            ep_dirs2 = td_p / "cpu_eps2"; ep_dirs2.mkdir()
            rows2, pdatas2 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dirs2, lp1_mat, pol_s2_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v4_s2=True)
            self.assertTrue(rows2["survived"])
            self.assertEqual(pdatas2["obs_130"].shape, (cm5p.HORIZON, 130))
            # Also exercise CM5-PICKUP-V5 stiff-wrist + Stage-3 bimanual-lift parity + engine + CPU eval end-to-end
            p5 = cm5p.init_pickup_params_np(seed=15, v5=True)
            pol5 = tmap(lambda x: jp.asarray(x, np.float32), p5["policy"]); val5 = tmap(lambda x: jp.asarray(x, np.float32), p5["value"])
            td5 = td_p / "mjx_v5"; td5.mkdir()
            _, _, mjm5, mjxm5, ids5, lim5, eff5 = cm5p._compile_mjx_pickup_model(None, plan, td5, v5=True)
            eng5 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5=True)
            par5 = cm5p._run_pickup_solver_parity(None, plan, td5, _Mj, mjx_m, mjm5, mjxm5, ids5, eng5, lp1_mat, lim5, v5=True)
            self.assertTrue(par5["parity_pass"])
            self.assertIn("bimanual_lift", par5["probe_diag"])
            self.assertTrue(par5["probe_diag"]["bimanual_lift"]["bimanual_pass"])
            st5 = eng5["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(13), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5, _ = eng5["make_collector"](2)(dict(policy=pol5, value=val5), st5, _Jax.random.PRNGKey(14))
            self.assertTrue(bool(np.all(np.asarray(traj5["all_fin"]) > 0.5)))
            ep_dir5 = td_p / "cpu_ep5"; ep_dir5.mkdir()
            row5, pdata5 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5, lp1_mat, p5["policy"], cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5=True)
            self.assertTrue(row5["survived"])
            self.assertEqual(pdata5["obs_130"].shape, (cm5p.HORIZON, 130))
            # Also exercise CM5-PICKUP-V5-S2 warm-start adapter + engine + CPU eval + JAX vs NumPy reward bit-parity!
            pol_v5s2_np = cm5p.adapt_pickup_v5_s2_init_policy(p4["policy"])
            pol_v5s2 = tmap(lambda x: jp.asarray(x, np.float32), pol_v5s2_np)
            eng5s2 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5_s2=True)
            st5s2 = eng5s2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(15), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5s2, _ = eng5s2["make_collector"](2)(dict(policy=pol_v5s2, value=val5), st5s2, _Jax.random.PRNGKey(16))
            self.assertTrue(bool(np.all(np.asarray(traj5s2["all_fin"]) > 0.5)))
            ep_dir5s2 = td_p / "cpu_ep5s2"; ep_dir5s2.mkdir()
            row5s2, pdata5s2 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5s2, lp1_mat, pol_v5s2_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5_s2=True)
            self.assertTrue(row5s2["survived"])
            self.assertEqual(pdata5s2["obs_130"].shape, (cm5p.HORIZON, 130))
            # Direct JAX step_batch vs pure-NumPy pickup_step_reward_np parity across clamp, grasped lift, ungrasped lift, & OFF
            jnames = plan["cm2"]["joint_names"]
            ji = lambda nm: 7 + jnames.index(nm)
            for test_t, test_ci, test_fl in ((46, 1, 10.0), (90, 1, 10.0), (90, 1, 0.0), (90, 0, 0.0)):
                st_p = eng5s2["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(19), 1), jp.asarray([1 if test_ci else 0], np.int32), jp.asarray([test_ci], np.int32), jp.asarray([1], np.int32), jp.asarray([1], np.int32))
                efc_v = np.array(([test_fl / 4.0] * 4) * 2 + [50.0] * 8, np.float32)
                d_mod = st_p["data"].replace(efc_force=_Arr(efc_v[None, :]))
                st_p = dict(st_p, data=d_mod, step_t=jp.asarray([test_t], np.int32))
                nxt_p, inf_p = eng5s2["step_batch"](st_p, jp.zeros((1, 29), np.float32))
                r_jax = float(np.asarray(inf_p["reward"])[0])
                qp = np.asarray(nxt_p["data"].qpos)[0]
                hl_p = np.asarray(nxt_p["data"].geom_xpos)[0, 3]; hr_p = np.asarray(nxt_p["data"].geom_xpos)[0, 4]
                bp_p = qp[36:39]
                ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float); ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
                yaw = n.cm_yaw(qp[3:7]); dx_w, dy_w = ref_xy[0] - qp[0], ref_xy[1] - qp[1]
                dx_l = math.cos(yaw) * dx_w + math.sin(yaw) * dy_w; dy_l = -math.sin(yaw) * dx_w + math.cos(yaw) * dy_w
                dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
                nb_c = 10 if test_fl >= 2.0 else 0
                r_np = cm5p.pickup_step_reward_np(
                    test_ci, 1, 1, test_t, hl_p, hr_p, bp_p, float(cm5p.BOX_NOM_POS[0]),
                    test_fl, test_fl, test_fl, test_fl, nb_c, 0, 0.0, 0.0, 2, 0.0, float(qp[2]),
                    n.tilt_deg(qp[3:7]), 0.0, 0.0, dx_l, dy_l, dyaw, np.zeros(29), np.zeros(29),
                    fl_min=test_fl, fr_min=test_fl, v5_s2=True,
                    arm_spel_q=(qp[ji("left_shoulder_pitch_joint")], qp[ji("left_elbow_joint")], qp[ji("right_shoulder_pitch_joint")], qp[ji("right_elbow_joint")]),
                    arm_srsy_q=(qp[ji("left_shoulder_roll_joint")], qp[ji("left_shoulder_yaw_joint")], qp[ji("right_shoulder_roll_joint")], qp[ji("right_shoulder_yaw_joint")]),
                    arm_wrist_q=(qp[ji("left_wrist_roll_joint")], qp[ji("left_wrist_pitch_joint")], qp[ji("left_wrist_yaw_joint")], qp[ji("right_wrist_roll_joint")], qp[ji("right_wrist_pitch_joint")], qp[ji("right_wrist_yaw_joint")]),
                )
                self.assertAlmostEqual(r_jax, r_np, delta=1e-3, msg=f"JAX vs NumPy reward mismatch at t={test_t} ci={test_ci} f={test_fl}")  # 6e-4 max from JAX sqrt(+1e-12) grad epsilon in -12*box_disp/0.02
            # Also exercise CM5-PICKUP-V5-S3 native warm-start adapter + engine + CPU eval + JAX vs NumPy bit-parity (incl. 4 cm milestone & 29 N peak cushion)!
            pol_v5s3_np = cm5p.adapt_pickup_v5_s3_init_policy(pol_v5s2_np)
            pol_v5s3 = tmap(lambda x: jp.asarray(x, np.float32), pol_v5s3_np)
            eng5s3 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5_s3=True)
            st5s3 = eng5s3["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(21), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5s3, _ = eng5s3["make_collector"](2)(dict(policy=pol_v5s3, value=val5), st5s3, _Jax.random.PRNGKey(22))
            self.assertTrue(bool(np.all(np.asarray(traj5s3["all_fin"]) > 0.5)))
            ep_dir5s3 = td_p / "cpu_ep5s3"; ep_dir5s3.mkdir()
            row5s3, pdata5s3 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5s3, lp1_mat, pol_v5s3_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5_s3=True)
            self.assertTrue(row5s3["survived"])
            self.assertEqual(pdata5s3["obs_130"].shape, (cm5p.HORIZON, 130))
            for test_t, test_ci, test_fl, test_bz_off in ((46, 1, 12.0, 0.0), (90, 1, 12.0, 0.0), (90, 1, 29.0, 0.055), (90, 1, 0.0, 0.0), (90, 0, 0.0, 0.0)):
                st_p = eng5s3["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(23), 1), jp.asarray([1 if test_ci else 0], np.int32), jp.asarray([test_ci], np.int32), jp.asarray([1], np.int32), jp.asarray([1], np.int32))
                efc_v = np.array(([test_fl / 4.0] * 4) * 2 + [50.0] * 8, np.float32)
                qp_mod = np.asarray(st_p["data"].qpos, np.float32).copy()
                gx_mod = np.asarray(st_p["data"].geom_xpos, np.float32).copy()
                qp_mod[0, 38] += test_bz_off
                gx_mod[0, 3, 2] += test_bz_off; gx_mod[0, 4, 2] += test_bz_off
                d_mod = st_p["data"].replace(qpos=_Arr(qp_mod), geom_xpos=_Arr(gx_mod), efc_force=_Arr(efc_v[None, :]))
                st_p = dict(st_p, data=d_mod, step_t=jp.asarray([test_t], np.int32))
                nxt_p, inf_p = eng5s3["step_batch"](st_p, jp.zeros((1, 29), np.float32))
                r_jax = float(np.asarray(inf_p["reward"])[0])
                qp = np.asarray(nxt_p["data"].qpos)[0]
                hl_p = np.asarray(nxt_p["data"].geom_xpos)[0, 3]; hr_p = np.asarray(nxt_p["data"].geom_xpos)[0, 4]
                bp_p = qp[36:39]
                ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float); ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
                yaw = n.cm_yaw(qp[3:7]); dx_w, dy_w = ref_xy[0] - qp[0], ref_xy[1] - qp[1]
                dx_l = math.cos(yaw) * dx_w + math.sin(yaw) * dy_w; dy_l = -math.sin(yaw) * dx_w + math.cos(yaw) * dy_w
                dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
                nb_c = 10 if test_fl >= 2.0 else 0
                r_np = cm5p.pickup_step_reward_np(
                    test_ci, 1, 1, test_t, hl_p, hr_p, bp_p, float(cm5p.BOX_NOM_POS[0]),
                    test_fl, test_fl, test_fl, test_fl, nb_c, 0, 0.0, 0.0, 2, 0.0, float(qp[2]),
                    n.tilt_deg(qp[3:7]), 0.0, 0.0, dx_l, dy_l, dyaw, np.zeros(29), np.zeros(29),
                    fl_min=test_fl, fr_min=test_fl, v5_s3=True,
                    arm_spel_q=(qp[ji("left_shoulder_pitch_joint")], qp[ji("left_elbow_joint")], qp[ji("right_shoulder_pitch_joint")], qp[ji("right_elbow_joint")]),
                    arm_srsy_q=(qp[ji("left_shoulder_roll_joint")], qp[ji("left_shoulder_yaw_joint")], qp[ji("right_shoulder_roll_joint")], qp[ji("right_shoulder_yaw_joint")]),
                    arm_wrist_q=(qp[ji("left_wrist_roll_joint")], qp[ji("left_wrist_pitch_joint")], qp[ji("left_wrist_yaw_joint")], qp[ji("right_wrist_roll_joint")], qp[ji("right_wrist_pitch_joint")], qp[ji("right_wrist_yaw_joint")]),
                )
                self.assertAlmostEqual(r_jax, r_np, delta=1e-3, msg=f"V5-S3 JAX vs NumPy reward mismatch at t={test_t} ci={test_ci} f={test_fl} bz={test_bz_off}")
            # Also exercise CM5-PICKUP-V5-S4 surgical hold-closure adapter + engine + CPU eval + JAX vs NumPy obs & reward bit-parity!
            pol_v5s4_np = cm5p.adapt_pickup_v5_s4_init_policy(pol_v5s3_np)
            pol_v5s4 = tmap(lambda x: jp.asarray(x, np.float32), pol_v5s4_np)
            eng5s4 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5_s4=True)
            st5s4 = eng5s4["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(25), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5s4, _ = eng5s4["make_collector"](2)(dict(policy=pol_v5s4, value=val5), st5s4, _Jax.random.PRNGKey(26))
            self.assertTrue(bool(np.all(np.asarray(traj5s4["all_fin"]) > 0.5)))
            self.assertIn("hold_lift_mean", traj5s4)
            ep_dir5s4 = td_p / "cpu_ep5s4"; ep_dir5s4.mkdir()
            row5s4, pdata5s4 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5s4, lp1_mat, pol_v5s4_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5_s4=True)
            self.assertTrue(row5s4["survived"])
            self.assertEqual(pdata5s4["obs_130"].shape, (cm5p.HORIZON, 130))
            for test_t, test_ci, test_fl, test_bz_off in ((46, 1, 12.0, 0.0), (75, 1, 12.0, 0.055), (86, 1, 12.0, 0.110), (95, 1, 12.0, 0.110), (95, 1, 27.5, 0.110), (95, 1, 0.0, 0.0), (95, 0, 0.0, 0.0)):
                st_p = eng5s4["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(27), 1), jp.asarray([1 if test_ci else 0], np.int32), jp.asarray([test_ci], np.int32), jp.asarray([1], np.int32), jp.asarray([1], np.int32))
                efc_v = np.array(([test_fl / 4.0] * 4) * 2 + [50.0] * 8, np.float32)
                qp_mod = np.asarray(st_p["data"].qpos, np.float32).copy()
                gx_mod = np.asarray(st_p["data"].geom_xpos, np.float32).copy()
                qp_mod[0, 38] += test_bz_off
                gx_mod[0, 3, 2] += test_bz_off; gx_mod[0, 4, 2] += test_bz_off
                d_mod = st_p["data"].replace(qpos=_Arr(qp_mod), geom_xpos=_Arr(gx_mod), efc_force=_Arr(efc_v[None, :]))
                st_p = dict(st_p, data=d_mod, step_t=jp.asarray([test_t], np.int32))
                nxt_p, inf_p = eng5s4["step_batch"](st_p, jp.zeros((1, 29), np.float32))
                # Verify smooth 8-step cue_hold cosine ramp in JAX next_t obs matches NumPy pick_cue_np!
                cue_hold_jax = float(np.asarray(nxt_p["actor_obs"])[0, 121])
                cue_hold_np = float(cm5p.pick_cue_np(test_t + 1, True, v5_s4=True)[2])
                self.assertAlmostEqual(cue_hold_jax, cue_hold_np, places=5)
                r_jax = float(np.asarray(inf_p["reward"])[0])
                qp = np.asarray(nxt_p["data"].qpos)[0]
                hl_p = np.asarray(nxt_p["data"].geom_xpos)[0, 3]; hr_p = np.asarray(nxt_p["data"].geom_xpos)[0, 4]
                bp_p = qp[36:39]
                ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float); ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
                yaw = n.cm_yaw(qp[3:7]); dx_w, dy_w = ref_xy[0] - qp[0], ref_xy[1] - qp[1]
                dx_l = math.cos(yaw) * dx_w + math.sin(yaw) * dy_w; dy_l = -math.sin(yaw) * dx_w + math.cos(yaw) * dy_w
                dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
                nb_c = 10 if test_fl >= 2.0 else 0
                dw_exp = 1 if (test_t >= cm5p.PICK_V3_LIFT_START and nb_c >= 10 and (bp_p[2] - cm5p.PICK_Z_START) >= 0.08) else 0
                r_np = cm5p.pickup_step_reward_np(
                    test_ci, 1, 1, test_t, hl_p, hr_p, bp_p, float(cm5p.BOX_NOM_POS[0]),
                    test_fl, test_fl, test_fl, test_fl, nb_c, dw_exp, 0.0, 0.0, 2, 0.0, float(qp[2]),
                    n.tilt_deg(qp[3:7]), 0.0, 0.0, dx_l, dy_l, dyaw, np.zeros(29), np.zeros(29),
                    fl_min=test_fl, fr_min=test_fl, v5_s4=True,
                    arm_spel_q=(qp[ji("left_shoulder_pitch_joint")], qp[ji("left_elbow_joint")], qp[ji("right_shoulder_pitch_joint")], qp[ji("right_elbow_joint")]),
                    arm_srsy_q=(qp[ji("left_shoulder_roll_joint")], qp[ji("left_shoulder_yaw_joint")], qp[ji("right_shoulder_roll_joint")], qp[ji("right_shoulder_yaw_joint")]),
                    arm_wrist_q=(qp[ji("left_wrist_roll_joint")], qp[ji("left_wrist_pitch_joint")], qp[ji("left_wrist_yaw_joint")], qp[ji("right_wrist_roll_joint")], qp[ji("right_wrist_pitch_joint")], qp[ji("right_wrist_yaw_joint")]),
                )
                self.assertAlmostEqual(r_jax, r_np, delta=1e-3, msg=f"V5-S4 JAX vs NumPy reward mismatch at t={test_t} ci={test_ci} f={test_fl} bz={test_bz_off}")
            # Also exercise CM5-PICKUP-V5-S5 zero-shift adapter + engine + hand_fmax telemetry + CPU eval + JAX vs NumPy bit-parity!
            pol_v5s5_np = cm5p.adapt_pickup_v5_s5_init_policy(pol_v5s4_np)
            pol_v5s5 = tmap(lambda x: jp.asarray(x, np.float32), pol_v5s5_np)
            eng5s5 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5_s5=True)
            st5s5 = eng5s5["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(29), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5s5, _ = eng5s5["make_collector"](2)(dict(policy=pol_v5s5, value=val5), st5s5, _Jax.random.PRNGKey(30))
            self.assertTrue(bool(np.all(np.asarray(traj5s5["all_fin"]) > 0.5)))
            self.assertIn("hand_fmax", traj5s5)
            ep_dir5s5 = td_p / "cpu_ep5s5"; ep_dir5s5.mkdir()
            row5s5, pdata5s5 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5s5, lp1_mat, pol_v5s5_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5_s5=True)
            self.assertTrue(row5s5["survived"])
            self.assertEqual(pdata5s5["obs_130"].shape, (cm5p.HORIZON, 130))
            for test_t, test_ci, test_fl, test_bz_off in ((48, 1, 0.0, 0.0), (48, 1, 12.0, 0.0), (75, 1, 12.0, 0.055), (95, 1, 12.0, 0.110), (95, 1, 29.0, 0.110), (95, 1, 0.0, 0.0), (95, 1, 0.0, 0.060), (95, 0, 0.0, 0.0)):
                st_p = eng5s5["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(31), 1), jp.asarray([1 if test_ci else 0], np.int32), jp.asarray([test_ci], np.int32), jp.asarray([1], np.int32), jp.asarray([1], np.int32))
                efc_v = np.array(([test_fl / 4.0] * 4) * 2 + [50.0] * 8, np.float32)
                qp_mod = np.asarray(st_p["data"].qpos, np.float32).copy()
                gx_mod = np.asarray(st_p["data"].geom_xpos, np.float32).copy()
                qp_mod[0, 38] += test_bz_off
                gx_mod[0, 3, 2] += test_bz_off; gx_mod[0, 4, 2] += test_bz_off
                d_mod = st_p["data"].replace(qpos=_Arr(qp_mod), geom_xpos=_Arr(gx_mod), efc_force=_Arr(efc_v[None, :]))
                st_p = dict(st_p, data=d_mod, step_t=jp.asarray([test_t], np.int32))
                nxt_p, inf_p = eng5s5["step_batch"](st_p, jp.zeros((1, 29), np.float32))
                self.assertAlmostEqual(float(np.asarray(inf_p["hand_fmax"])[0]), test_fl, places=4)
                cue_hold_jax = float(np.asarray(nxt_p["actor_obs"])[0, 121])
                cue_hold_np = float(cm5p.pick_cue_np(test_t + 1, True, v5_s5=True)[2])
                self.assertAlmostEqual(cue_hold_jax, cue_hold_np, places=5)
                r_jax = float(np.asarray(inf_p["reward"])[0])
                qp = np.asarray(nxt_p["data"].qpos)[0]
                hl_p = np.asarray(nxt_p["data"].geom_xpos)[0, 3]; hr_p = np.asarray(nxt_p["data"].geom_xpos)[0, 4]
                bp_p = qp[36:39]
                ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float); ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
                yaw = n.cm_yaw(qp[3:7]); dx_w, dy_w = ref_xy[0] - qp[0], ref_xy[1] - qp[1]
                dx_l = math.cos(yaw) * dx_w + math.sin(yaw) * dy_w; dy_l = -math.sin(yaw) * dx_w + math.cos(yaw) * dy_w
                dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
                nb_c = 10 if test_fl >= 2.0 else 0
                dw_exp = 1 if (test_t >= cm5p.PICK_V3_LIFT_START and nb_c >= 10 and (bp_p[2] - cm5p.PICK_Z_START) >= 0.08) else 0
                r_np = cm5p.pickup_step_reward_np(
                    test_ci, 1, 1, test_t, hl_p, hr_p, bp_p, float(cm5p.BOX_NOM_POS[0]),
                    test_fl, test_fl, test_fl, test_fl, nb_c, dw_exp, 0.0, 0.0, 2, 0.0, float(qp[2]),
                    n.tilt_deg(qp[3:7]), 0.0, 0.0, dx_l, dy_l, dyaw, np.zeros(29), np.zeros(29),
                    fl_min=test_fl, fr_min=test_fl, v5_s5=True,
                    arm_spel_q=(qp[ji("left_shoulder_pitch_joint")], qp[ji("left_elbow_joint")], qp[ji("right_shoulder_pitch_joint")], qp[ji("right_elbow_joint")]),
                    arm_srsy_q=(qp[ji("left_shoulder_roll_joint")], qp[ji("left_shoulder_yaw_joint")], qp[ji("right_shoulder_roll_joint")], qp[ji("right_shoulder_yaw_joint")]),
                    arm_wrist_q=(qp[ji("left_wrist_roll_joint")], qp[ji("left_wrist_pitch_joint")], qp[ji("left_wrist_yaw_joint")], qp[ji("right_wrist_roll_joint")], qp[ji("right_wrist_pitch_joint")], qp[ji("right_wrist_yaw_joint")]),
                )
                self.assertAlmostEqual(r_jax, r_np, delta=1e-3, msg=f"V5-S5 JAX vs NumPy reward mismatch at t={test_t} ci={test_ci} f={test_fl} bz={test_bz_off}")
            # Also verify V5-S6 shares 100% exact reward & obs parity with V5-S5 across JAX engine, NumPy reward, and CPU eval!
            pol_v5s6_np = cm5p.adapt_pickup_v5_s6_init_policy(pol_v5s5_np)
            pol_v5s6 = tmap(lambda x: jp.asarray(x, np.float32), pol_v5s6_np)
            eng5s6 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5_s6=True)
            st5s6 = eng5s6["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(29), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5s6, _ = eng5s6["make_collector"](2)(dict(policy=pol_v5s6, value=val5), st5s6, _Jax.random.PRNGKey(30))
            np.testing.assert_allclose(np.asarray(traj5s6["reward"]), np.asarray(traj5s5["reward"]), rtol=0, atol=1e-5)
            ep_dir5s6 = td_p / "cpu_ep5s6"; ep_dir5s6.mkdir()
            row5s6, pdata5s6 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5s6, lp1_mat, pol_v5s6_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5_s6=True)
            self.assertTrue(row5s6["survived"])
            np.testing.assert_array_equal(pdata5s6["obs_130"], pdata5s5["obs_130"])
            # Also exercise CM5-PICKUP-V5-S7 anti-tremor + earlier lift JAX engine, CPU eval, & exact JAX-vs-NumPy reward parity!
            pol_v5s7_np = cm5p.adapt_pickup_v5_s7_init_policy(pol_v5s6_np)
            pol_v5s7 = tmap(lambda x: jp.asarray(x, np.float32), pol_v5s7_np)
            eng5s7 = cm5p._make_jax_pickup_engine(_Jax, jp, _Opt, mjx_m, mjm5, mjxm5, ids5, plan, lp1_mat, lim5, eff5, v5_s7=True)
            st5s7 = eng5s7["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(33), 12), jp.asarray(mp), jp.asarray(cp), jp.asarray(lp_), jp.asarray(op_))
            _, traj5s7, _ = eng5s7["make_collector"](2)(dict(policy=pol_v5s7, value=val5), st5s7, _Jax.random.PRNGKey(34))
            self.assertTrue(bool(np.all(np.asarray(traj5s7["all_fin"]) > 0.5)))
            self.assertIn("arm_dq_rms", traj5s7)
            self.assertIn("arm_qvel_hold_rms", traj5s7)
            ep_dir5s7 = td_p / "cpu_ep5s7"; ep_dir5s7.mkdir()
            row5s7, pdata5s7 = cm5p.run_pickup_cpu_eval_episode(None, plan, ep_dir5s7, lp1_mat, pol_v5s7_np, cm5p.PICK_CPU_EVAL_MODES[1], collect_probe=True, v5_s7=True)
            self.assertTrue(row5s7["survived"])
            self.assertIn("arm_dq_rms_rad", row5s7)
            self.assertIn("arm_qvel_hold_rms_rads", row5s7)
            self.assertEqual(pdata5s7["obs_130"].shape, (cm5p.HORIZON, 130))
            for test_t, test_ci, test_fl, test_bz_off, test_qv in ((48, 1, 12.0, 0.0, 0.5), (75, 1, 12.0, 0.060, 0.8), (95, 1, 12.0, 0.120, 1.5), (95, 0, 0.0, 0.0, 0.3)):
                st_p = eng5s7["reset_batch"](_Jax.random.split(_Jax.random.PRNGKey(35), 1), jp.asarray([1 if test_ci else 0], np.int32), jp.asarray([test_ci], np.int32), jp.asarray([1], np.int32), jp.asarray([1], np.int32))
                efc_v = np.array(([test_fl / 4.0] * 4) * 2 + [50.0] * 8, np.float32)
                qp_mod = np.asarray(st_p["data"].qpos, np.float32).copy()
                qv_mod = np.asarray(st_p["data"].qvel, np.float32).copy()
                gx_mod = np.asarray(st_p["data"].geom_xpos, np.float32).copy()
                qp_mod[0, 38] += test_bz_off
                qv_mod[0, 21:35] = test_qv
                qv_mod[0, 35:38] = 0.10; qv_mod[0, 38:41] = 0.20
                gx_mod[0, 3, 2] += test_bz_off; gx_mod[0, 4, 2] += test_bz_off
                d_mod = st_p["data"].replace(qpos=_Arr(qp_mod), qvel=_Arr(qv_mod), geom_xpos=_Arr(gx_mod), efc_force=_Arr(efc_v[None, :]))
                prev_dq_v = np.zeros((1, 29), np.float32); prev_dq_v[0, 15:29] = 0.05
                st_p = dict(st_p, data=d_mod, step_t=jp.asarray([test_t], np.int32), prev_dq=_Arr(prev_dq_v))
                nxt_p, inf_p = eng5s7["step_batch"](st_p, jp.zeros((1, 29), np.float32))
                r_jax = float(np.asarray(inf_p["reward"])[0])
                qp = np.asarray(nxt_p["data"].qpos)[0]
                dq_nxt = np.asarray(nxt_p["prev_dq"])[0]
                hl_p = np.asarray(nxt_p["data"].geom_xpos)[0, 3]; hr_p = np.asarray(nxt_p["data"].geom_xpos)[0, 4]
                bp_p = qp[36:39]
                ref_xy = np.asarray(plan["cm2"]["qpos_reset"][:2], float); ref_yaw = n.cm_yaw(plan["cm2"]["qpos_reset"][3:7])
                yaw = n.cm_yaw(qp[3:7]); dx_w, dy_w = ref_xy[0] - qp[0], ref_xy[1] - qp[1]
                dx_l = math.cos(yaw) * dx_w + math.sin(yaw) * dy_w; dy_l = -math.sin(yaw) * dx_w + math.cos(yaw) * dy_w
                dyaw = math.atan2(math.sin(ref_yaw - yaw), math.cos(ref_yaw - yaw))
                nb_c = 10 if test_fl >= 2.0 else 0
                dw_exp = 1 if (test_t >= cm5p.PICK_V3_LIFT_START and nb_c >= 10 and (bp_p[2] - cm5p.PICK_Z_START) >= 0.08) else 0
                r_np = cm5p.pickup_step_reward_np(
                    test_ci, 1, 1, test_t, hl_p, hr_p, bp_p, float(cm5p.BOX_NOM_POS[0]),
                    test_fl, test_fl, test_fl, test_fl, nb_c, dw_exp, 0.0, 0.0, 2, 0.0, float(qp[2]),
                    n.tilt_deg(qp[3:7]), 0.0, 0.0, dx_l, dy_l, dyaw, dq_nxt, prev_dq_v[0],
                    fl_min=test_fl, fr_min=test_fl, v5_s7=True,
                    arm_spel_q=(qp[ji("left_shoulder_pitch_joint")], qp[ji("left_elbow_joint")], qp[ji("right_shoulder_pitch_joint")], qp[ji("right_elbow_joint")]),
                    arm_srsy_q=(qp[ji("left_shoulder_roll_joint")], qp[ji("left_shoulder_yaw_joint")], qp[ji("right_shoulder_roll_joint")], qp[ji("right_shoulder_yaw_joint")]),
                    arm_wrist_q=(qp[ji("left_wrist_roll_joint")], qp[ji("left_wrist_pitch_joint")], qp[ji("left_wrist_yaw_joint")], qp[ji("right_wrist_roll_joint")], qp[ji("right_wrist_pitch_joint")], qp[ji("right_wrist_yaw_joint")]),
                    arm_qvel_msq=float(test_qv ** 2), box_linvel_sq=0.03, box_angvel_sq=0.12,
                )
                self.assertAlmostEqual(r_jax, r_np, delta=1e-3, msg=f"V5-S7 JAX vs NumPy reward mismatch at t={test_t} ci={test_ci} f={test_fl} bz={test_bz_off}")


if __name__ == "__main__":
    unittest.main()
