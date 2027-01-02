#!/usr/bin/env bash
# Single reusable owner launcher, independent CPU/GPU environments, no idle probe.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
phase=${1:-}; action=${2:-status}; head=${3:-}
store=${CMUL_STORAGE:-/data/nguyenbui/iarl}
sha=066af231e5388ebedf4bab31627aa159051c9a4bfe3cd08c2bfd30d5fe3d1094
lab=/home/labrobot/nguyenbui/humanoid/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
module=research.cmul.native_eval
case "$phase" in
  cm5-wipe-v4)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm5_wipe_direct
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       sha=1aa91723d4f2bcbf396374dbb2b5735755a38e8f3e7dc81864f1a07c53c726b0
       permission=CM5_WIPE_V4_DIRECT_8M_4096SGD
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm5-wipe|cm5-wipe-s2|cm5-wipe-v2|cm5-wipe-v2-s2|cm5-wipe-v2-s3|cm5-wipe-v2-s4|cm5-wipe-v2-s5|cm5-wipe-v2-s6|cm5-wipe-v3|cm5-wipe-v3-s2)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm5_wipe
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ "$phase" == cm5-wipe ]]; then
         sha=a3089de8ab88b818410343a390e04e9babe97be6400fde9bb349eb9409cfc0ae
         permission=CM5_WIPE_R5_6M_3072SGD
       elif [[ "$phase" == cm5-wipe-s2 ]]; then
         sha=2296b5ff88f4ccd32079ca74e5b9d05248b09947cfbdb34e22b771564e7fd703
         permission=CM5_WIPE_S2_5M_2816SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe_native_once_a3089de8ab88b818410343a390e04e9babe97be6400fde9bb349eb9409cfc0ae/checkpoints/policy_CM5_WIPE_FINAL.npz}")
       elif [[ "$phase" == cm5-wipe-v2 ]]; then
         sha=00aa7bfa51e67fb4c883474bc6dbada8c339e26cbef5a5645881c0ce023e2d32
         permission=CM5_WIPE_V2_7M_3584SGD
       elif [[ "$phase" == cm5-wipe-v2-s2 ]]; then
         sha=05dfeefbfd72cc898f3a8d698878ff62daa21159f456e7335137b230e83da6dd
         permission=CM5_WIPE_V2_S2_6M_3072SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe-v2_native_once_00aa7bfa51e67fb4c883474bc6dbada8c339e26cbef5a5645881c0ce023e2d32/checkpoints/policy_CM5_WIPE_V2_FINAL.npz}")
       elif [[ "$phase" == cm5-wipe-v2-s3 ]]; then
         sha=45c320ec070932211fd2b92e91fbb7cd3506a616f0df9544c222a19e2eeb0aa8
         permission=CM5_WIPE_V2_S3_7M_3584SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe-v2-s2_native_once_05dfeefbfd72cc898f3a8d698878ff62daa21159f456e7335137b230e83da6dd/checkpoints/policy_CM5_WIPE_V2_S2_FINAL.npz}")
       elif [[ "$phase" == cm5-wipe-v2-s4 ]]; then
         sha=c684f043c68532ad50da71743b94bdb45422ec7a6b562ebb8361a9643647b3dd
         permission=CM5_WIPE_V2_S4_5M_2816SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe-v2-s3_native_once_45c320ec070932211fd2b92e91fbb7cd3506a616f0df9544c222a19e2eeb0aa8/checkpoints/policy_CM5_WIPE_V2_S3_FINAL.npz}")
       elif [[ "$phase" == cm5-wipe-v2-s5 ]]; then
         sha=5e0bce12ee31c8cd77304704621f67b1d2e15265c8db6f6a629af57c1e95c360
         permission=CM5_WIPE_V2_S5_5M_2560SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe-v2-s4_native_once_c684f043c68532ad50da71743b94bdb45422ec7a6b562ebb8361a9643647b3dd/checkpoints/policy_CM5_WIPE_V2_S4_FINAL.npz}")
       elif [[ "$phase" == cm5-wipe-v2-s6 ]]; then
         sha=8cbc4083af702f46252403203fb3b255ee617f2a07c97733418f054c7493101b
         permission=CM5_WIPE_V2_S6_4M_2304SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe-v2-s5_native_once_5e0bce12ee31c8cd77304704621f67b1d2e15265c8db6f6a629af57c1e95c360/checkpoints/policy_CM5_WIPE_V2_S5_FINAL.npz}")
       elif [[ "$phase" == cm5-wipe-v3 ]]; then
         sha=9333fa9f30b7494c526be7f760af0f57948d8fbd04ff30701aebb9b5e5a2da21
         permission=CM5_WIPE_V3_R2_8M_4096SGD
       else
         sha=ff0773b00b723e2f27598f2e56364ef3b7ba89390331508f00ca9cd67eb6be3e
         permission=CM5_WIPE_V3_S2_8M_4096SGD
         args+=(--wipe-init-policy "${CMUL_WIPE_INIT_POLICY:-$store/iarl_cm5-wipe-v3_native_once_9333fa9f30b7494c526be7f760af0f57948d8fbd04ff30701aebb9b5e5a2da21/checkpoints/policy_CM5_WIPE_V3_FINAL.npz}")
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm5-sit-v4)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm5_sit_direct
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       sha=092570dfd1bc45d9c6e1d5485d6d86c6a751354bc4f26c210659fe93acc5cee4
       permission=CM5_SIT_V4_DIRECT_9M_4608SGD
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm5-sit|cm5-sit-v2|cm5-sit-v2-s2|cm5-sit-v3|cm5-sit-v3-s2)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm5_sit
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ "$phase" == cm5-sit ]]; then
         sha=e796284c114dd301f32066e4c95b6057d68e89c800e531fffd6ef0c242ac5eb3
         permission=CM5_SIT_R1_6M_3328SGD
       elif [[ "$phase" == cm5-sit-v2 ]]; then
         sha=390e246c009062fa32a44c24d2adbd4631c08e0324871fd879dfd37c9fb4009b
         permission=CM5_SIT_V2_7M_3584SGD
       elif [[ "$phase" == cm5-sit-v2-s2 ]]; then
         sha=2dcf1ff219aa1ab0e9deb1bfe420a1ff1072c9df0ca3181f5dda970a2a84caf8
         permission=CM5_SIT_V2_S2_5M_2816SGD
         args+=(--sit-init-policy "${CMUL_SIT_INIT_POLICY:-$store/iarl_cm5-sit-v2_native_once_390e246c009062fa32a44c24d2adbd4631c08e0324871fd879dfd37c9fb4009b/checkpoints/policy_CM5_SIT_V2_FINAL.npz}")
       elif [[ "$phase" == cm5-sit-v3 ]]; then
         sha=81eb844a5fe84a85613cde88652549a1eafa1d48f31eb0d738222771063a2d4a
         permission=CM5_SIT_V3_R3_8M_4096SGD
       else
         sha=c5a26bf9c1cdd9d4ee9fc97f4b900e756e5e32f648fbebde8eeb8b68a455acd9
         permission=CM5_SIT_V3_S2_8M_4096SGD
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm5-pickup|cm5-pickup-v2|cm5-pickup-v3|cm5-pickup-v4|cm5-pickup-v4-s2|cm5-pickup-v5|cm5-pickup-v5-s2|cm5-pickup-v5-s3|cm5-pickup-v5-s4|cm5-pickup-v5-s5|cm5-pickup-v5-s6|cm5-pickup-v5-s7)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm5_pickup
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ "$phase" == cm5-pickup ]]; then
         sha=4f86b47dcc0fe92342a64ae282092a91262f34b67c6f72fd2fa2a7814422c370
         permission=CM5_PICKUP_R5_7M_3584SGD
       elif [[ "$phase" == cm5-pickup-v2 ]]; then
         sha=dcc6edffecce743c488c5e4c72173864856864d2e3ae21412cc2e98c2e3dba63
         permission=CM5_PICKUP_V2_7M_3584SGD
       elif [[ "$phase" == cm5-pickup-v3 ]]; then
         sha=137783448c7f7315584389972260c58289343d286f0b51a74c88029cea16dca0
         permission=CM5_PICKUP_V3_7M_3584SGD
       elif [[ "$phase" == cm5-pickup-v4 ]]; then
         sha=93376cfae5cffd899f375c31c957849d6b8fa5ec69a088799278f91b7a54afd4
         permission=CM5_PICKUP_V4_8M_4096SGD
       elif [[ "$phase" == cm5-pickup-v4-s2 ]]; then
         sha=7f5c4bd3fe4c26c4a25cd26a0896cf351375f05e67bb74ac53b6c58eed605a04
         permission=CM5_PICKUP_V4_S2_7M_3584SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v4_native_once_93376cfae5cffd899f375c31c957849d6b8fa5ec69a088799278f91b7a54afd4/checkpoints/policy_CM5_PICKUP_V4_FINAL.npz}")
       elif [[ "$phase" == cm5-pickup-v5 ]]; then
         sha=202477d37d9a1390a609f37c510db46d59d6ea646e7aec0408a9f2e1861868ec
         permission=CM5_PICKUP_V5_R3_8M_4096SGD
       elif [[ "$phase" == cm5-pickup-v5-s2 ]]; then
         sha=aaa5c72604b3b9dbc7f6c9a44e9509e45187910feba94b8ba3084453b073bd34
         permission=CM5_PICKUP_V5_S2_9M_4608SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v4_native_once_93376cfae5cffd899f375c31c957849d6b8fa5ec69a088799278f91b7a54afd4/checkpoints/policy_CM5_PICKUP_V4_FINAL.npz}")
       elif [[ "$phase" == cm5-pickup-v5-s3 ]]; then
         sha=7db61cef19785e42930aa3b75c9a5c54c69df5a91d98b4bc51f96ede0139d38f
         permission=CM5_PICKUP_V5_S3_9M_4608SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v5-s2_native_once_aaa5c72604b3b9dbc7f6c9a44e9509e45187910feba94b8ba3084453b073bd34/checkpoints/policy_CM5_PICKUP_V5_S2_FINAL.npz}")
       elif [[ "$phase" == cm5-pickup-v5-s4 ]]; then
         sha=48d56b38d437b2055a4db89843b714456d86a33eb2af36b23a015e95b444bcab
         permission=CM5_PICKUP_V5_S4_7M_3584SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v5-s3_native_once_7db61cef19785e42930aa3b75c9a5c54c69df5a91d98b4bc51f96ede0139d38f/checkpoints/policy_CM5_PICKUP_V5_S3_FINAL.npz}")
       elif [[ "$phase" == cm5-pickup-v5-s5 ]]; then
         sha=da8a3d771f7eeff3664da7434620c66b11d541f543abad929772392c8243d103
         permission=CM5_PICKUP_V5_S5_9M_4608SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v5-s4_native_once_48d56b38d437b2055a4db89843b714456d86a33eb2af36b23a015e95b444bcab/checkpoints/policy_CM5_PICKUP_V5_S4_BEST.npz}")
       elif [[ "$phase" == cm5-pickup-v5-s6 ]]; then
         sha=4fbb5cc007a2f7548b32f866775bbf0e0d8b987de6b7344318986b692f9b4986
         permission=CM5_PICKUP_V5_S6_9M_4608SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v5-s5_native_once_da8a3d771f7eeff3664da7434620c66b11d541f543abad929772392c8243d103/checkpoints/policy_CM5_PICKUP_V5_S5_FINAL.npz}")
       else
         sha=0fc5509490c33c9200446384eb4ca6b37159167d8f0b219c808e068e77da1bda
         permission=CM5_PICKUP_V5_S7_7M_3584SGD
         args+=(--pickup-init-policy "${CMUL_PICKUP_INIT_POLICY:-$store/iarl_cm5-pickup-v5-s6_native_once_4fbb5cc007a2f7548b32f866775bbf0e0d8b987de6b7344318986b692f9b4986/checkpoints/policy_CM5_PICKUP_V5_S6_BEST.npz}")
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm4-probe|cm4-bm|cm4-noaug)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm4_paper_eval
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ "$phase" == cm4-probe ]]; then
         sha=cf4f0c209993b4866ad50d1df4c5f9759c36d8e48ceef95ea7b1563295ed7ea1
         permission=CM4_PROBE_0SGD
         args+=(--cm4-init-policy "${CMUL_CM4_INIT_POLICY:-$store/iarl_cm4-s3_native_once_aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389/checkpoints/policy_CM4_S3_FINAL.npz}")
         export CUDA_VISIBLE_DEVICES=""
       elif [[ "$phase" == cm4-bm ]]; then
         sha=312394e72c9cac8e62fe7646ad623b39e751c40b6b8307c3b42577595109ff85
         permission=CM4_BM_R3_5M_2560SGD
         export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
         unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       else
         sha=046f98ff20dc7642d20d6ec4cbbaffad559059673f9c2f58960e4cb267f607b2
         permission=CM4_NOAUG_5M_2560SGD
         export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
         unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       fi
       ;;
  cm4-s1|cm4-s2|cm4-s3)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm4
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ "$phase" == cm4-s1 ]]; then
         sha=d630b277bb3775bed8eecf5a966c1703024252748e3eee0520e12fda340a59fa
         permission=CM4S1_R3_8M_4096SGD
       elif [[ "$phase" == cm4-s2 ]]; then
         sha=bd947e9a986ad4580ba9910107f754e026cf61b17b2d08ff700ea7ca247e3641
         permission=CM4S2_WARM_5M_2560SGD
         args+=(--cm4-init-policy "${CMUL_CM4_INIT_POLICY:-$store/iarl_cm4-s1_native_once_d630b277bb3775bed8eecf5a966c1703024252748e3eee0520e12fda340a59fa/checkpoints/policy_CM4_S1_FINAL.npz}")
       else
         sha=aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389
         permission=CM4S3_UPRIGHT_3M_1792SGD
         args+=(--cm4-init-policy "${CMUL_CM4_INIT_POLICY:-$store/iarl_cm4-s2_native_once_bd947e9a986ad4580ba9910107f754e026cf61b17b2d08ff700ea7ca247e3641/checkpoints/policy_CM4_S2_FINAL.npz}")
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm3-s1|cm3-s2|cm3-s3|cm3-s4)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       module=research.cmul.cm3
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ "$phase" == cm3-s1 ]]; then
         sha=a73213aeb434737e5113b96c1f80aec4d3992900a03445ae3b125fa6f82ef347
         permission=CM3S1_R2_65536_0SGD
       elif [[ "$phase" == cm3-s2 ]]; then
         sha=40d95883310a2aa69e1a023f8f301647c282a1be4aa05aeb542e9782284a7e11
         permission=CM3S2_R2_4M_512SGD
       elif [[ "$phase" == cm3-s3 ]]; then
         sha=1cf0db621ee7f5cb7e59a41d1135bc9519312dc3dacf848c9d543beb21b5e65b
         permission=CM3S3_5M_2560SGD
       else
         sha=6ae03036c3449e676e102d1a8fa7040d5dd4824abd48d5c502c15da30135a05b
         permission=CM3S4_7M_3840SGD
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  cm2|cm2-r1|cm2-r2|cm2-r3|cm2-r4|cm2-r5|cm2-r6|cm2-r7|cm2-r8|cm2-r9|cm2-r10|cm2-r11) py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}")
       permission=CM2_3072_0SGD
       if [[ "$phase" == cm2-r6 || "$phase" == cm2-r7 || "$phase" == cm2-r8 || "$phase" == cm2-r9 || "$phase" == cm2-r10 || "$phase" == cm2-r11 ]]; then
         sha=b1b929fc7393575ce9856d44dcada39b9f55ccbbb0e052a362e5518778090672
         permission=CM2R6_640_0SGD
         if [[ "$phase" == cm2-r7 ]]; then
           sha=8cf1b119ac7abf951aebf5dca60e246a150148d89f7bb7b465d285c2ff1f2a7e
           permission=CM2R7_640_0SGD
         elif [[ "$phase" == cm2-r8 ]]; then
           sha=07a7a3ab980dc6fb5b682fce3bcce40172675c6b3af6e5b7896b0d744277521f
           permission=CM2R8_640_0SGD
         elif [[ "$phase" == cm2-r9 ]]; then
           sha=b1e4d90b0cd8df8c182c79a9a7b71a3da36f07c3a84e3e8a7926f11a0a975ec4
           permission=CM2R9_640_0SGD
         elif [[ "$phase" == cm2-r10 ]]; then
           sha=1c969bd6a0d8e66f19df27b3cbf9a143a4932dd6b187b4801c35deee9239a89f
           permission=CM2R10_640_0SGD
         elif [[ "$phase" == cm2-r11 ]]; then
           sha=8725a729e51d5e5e9b58d0cec5d7c55ee5cda77896e53deedeebcf079764893e
           permission=CM2R11_640_0SGD
         fi
         args+=(--lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
         export CUDA_VISIBLE_DEVICES=""
       elif [[ "$phase" == cm2-r1 || "$phase" == cm2-r2 || "$phase" == cm2-r3 || "$phase" == cm2-r4 || "$phase" == cm2-r5 ]]; then
         sha=17e2f1d450e40390a07905ec63a1ff1a1a1bd3e56f22f26ab35b70c21772204d
         permission=CM2R1_WORKER_FIX_640_0SGD
         if [[ "$phase" == cm2-r2 ]]; then
           sha=243b9a18ba026d47d46d748f3da3fecb7bbfc18df0a627f615827a24753779cd
           permission=CM2R2_512_0SGD
         elif [[ "$phase" == cm2-r3 ]]; then
           sha=d9aeaa1ef404d6a850ea0412a42ed483ea42392b7e229a0944acccff5de52a55
           permission=CM2R3_512_0SGD
         elif [[ "$phase" == cm2-r4 ]]; then
           sha=8aa1e5085b0c1d333c55417619488fe340646e23c479330e1c98aea100db8867
           permission=CM2R4_512_0SGD
         elif [[ "$phase" == cm2-r5 ]]; then
           sha=0dc191915c270ffb9ce4b0dde56dc9efae30a01df9f64253e9c0847fd71cabcf
           permission=CM2R5_512_0SGD
         fi
         # Same pinned M37 Python/overlay stack as Recovery and LM, CPU only.
         export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=0
         export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
         unset LD_LIBRARY_PATH PYTHONOPTIMIZE JAX_PLATFORM_NAME XLA_FLAGS JAX_COMPILATION_CACHE_DIR
         unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR
       fi;;
  ul2|ul2b|ul2b-r1|ul2b-r2|ul2b-r3|ul2b-r4|ul2b-r5|ul2b-r6|ul2b-r7|ul2b-r8|ul2b-r9)
       if [[ "$phase" == ul2b || "$phase" == ul2b-r1 || "$phase" == ul2b-r2 || "$phase" == ul2b-r3 || "$phase" == ul2b-r4 || "$phase" == ul2b-r5 || "$phase" == ul2b-r6 || "$phase" == ul2b-r7 || "$phase" == ul2b-r8 || "$phase" == ul2b-r9 ]]; then
         py=${CMUL_PY_ULB:-$lab/.venv_m37_jax0435_mjx327/bin/python}
         sha=b9d27343963dc483e9c1331645509098be8d29e9e9b03db06d1ad38c24cb18b1
         permission=UL2B_828_0SGD
         if [[ "$phase" == ul2b-r1 || "$phase" == ul2b-r2 || "$phase" == ul2b-r3 || "$phase" == ul2b-r4 || "$phase" == ul2b-r5 || "$phase" == ul2b-r6 || "$phase" == ul2b-r7 || "$phase" == ul2b-r8 || "$phase" == ul2b-r9 ]]; then
           py=${CMUL_PY_ULB:-$store/.venv_ul2b/bin/python}
           sha=a27ea69b9c4b74701ef25aad0110de33c4e81407407cad6965f2487757e26d73
           permission=UL2BR1_1024_0SGD
           if [[ "$phase" == ul2b-r2 ]]; then
             sha=c559ebbe9d82aff89952910c8e58f80f4bbeb9184d44d37d091c85c4ec8bf1d1
             permission=UL2BR2_128_0SGD
           elif [[ "$phase" == ul2b-r3 ]]; then
             sha=5bbb0844d190f799e989a2cf6d2660911070761a3457e342a9b914e47175acfa
             permission=UL2BR3_64_0SGD
           elif [[ "$phase" == ul2b-r4 ]]; then
             sha=a02f58fb6473e81cd65969823bd9f0855c0f0a85899a4fd2000edcd299d34eb5
             permission=UL2BR4_128_0SGD
           elif [[ "$phase" == ul2b-r5 ]]; then
             sha=c8e1c921f00bb4238fb8dd6ab3d64508bbbf87558a1219318b9fcee37bae9269
             permission=UL2BR5_128_0SGD
           elif [[ "$phase" == ul2b-r6 ]]; then
             sha=b578ece3f43d08e107eab483a511a094e35b3f4f0d9ec4e05f6daf20e1357dab
             permission=UL2BR6_128_0SGD
           elif [[ "$phase" == ul2b-r7 ]]; then
             sha=5389fce291b7630cdb427a59730461c0cc7494254d525c5b31a733fdb8f1042e
             permission=UL2BR7_128_0SGD
           elif [[ "$phase" == ul2b-r8 ]]; then
             sha=9b7ce984662e9dd1d1b9b55cf3fad3edde85d8e86780da33b2288975d56ed705
             permission=UL2BR8_128_0SGD
           elif [[ "$phase" == ul2b-r9 ]]; then
             sha=e2cccdc032fd5966e63ad1d59eb559f5e3ca031983a0777580690a7ab923b835
             permission=UL2BR9_414_0SGD
           fi
         fi
         export CUDA_VISIBLE_DEVICES=""
       else
         py=${CMUL_PY_UL:-}
         permission=UL2_828_0SGD
       fi
       src=${CMUL_UL_SOURCE:-$store/ULTRA_146ddd5}
       args=(--ul-source "$src" --clip "${CMUL_UL_CLIP:-$store/cmul_host_inputs/ul2_motion/sub10_smallbox_011_072_092_078_080_080_080.pt}" --teacher "${CMUL_UL_TEACHER:-$src/ultra/weights/teacher_ultra_inference.pth}")
       ;;
  *) echo 'Usage: launch.sh {cm2|cm2-r1..cm2-r11|cm3-s1..cm3-s4|cm4-s1..cm4-s3|cm4-probe|cm4-bm|cm4-noaug|cm5-wipe|cm5-wipe-s2|cm5-wipe-v2|cm5-wipe-v2-s2|cm5-wipe-v2-s3|cm5-wipe-v2-s4|cm5-wipe-v2-s5|cm5-wipe-v2-s6|cm5-wipe-v3|cm5-wipe-v3-s2|cm5-wipe-v4|cm5-sit|cm5-sit-v2|cm5-sit-v2-s2|cm5-sit-v3|cm5-sit-v3-s2|cm5-sit-v4|cm5-pickup|cm5-pickup-v2|cm5-pickup-v3|cm5-pickup-v4|cm5-pickup-v4-s2|cm5-pickup-v5|cm5-pickup-v5-s2|cm5-pickup-v5-s3|cm5-pickup-v5-s4|cm5-pickup-v5-s5|cm5-pickup-v5-s6|cm5-pickup-v5-s7|ul2|ul2b|ul2b-r1..ul2b-r9} {status|plan|run|read|bundle|fetch-clip} [exact HEAD] [approval]' >&2; exit 2;;
esac
slot="$store/iarl_${phase}_native_once_$sha"
case "$action" in
 status) echo "CMUL_SLOT=$slot"; if [[ -f "$slot/terminal.json" ]]; then cat "$slot/terminal.json"; elif [[ -d "$slot" ]]; then echo 'CLAIMED_NO_TERMINAL: do not retry'; else echo 'UNCLAIMED'; fi; exit 0;;
 bundle)
   [[ -f "$slot/terminal.json" ]] || { echo 'No terminal: retain partial slot, no retry.' >&2; exit 2; }
   output=$(mktemp "$store/iarl_${phase}_native_XXXXXX.tar.gz")
   shopt -s nullglob
   files=("$(basename "$slot")")
   for f in "$store"/iarl_"${phase}"_outer_"$sha"_*.log "$store"/iarl_"${phase}"_outer_"$sha"_*.log.receipt.json; do files+=("$(basename "$f")"); done
   tar -C "$store" -czf "$output" -- "${files[@]}"
   sha256sum "$output"; echo "CMUL_ARCHIVE=$output"; exit 0;;
esac
# Status/bundle above remain independent of Python or Lab overlay availability.
if [[ "$phase" == cm2-r1 || "$phase" == cm2-r2 || "$phase" == cm2-r3 || "$phase" == cm2-r4 || "$phase" == cm2-r5 ]]; then
  base=${lab%/*}
  paths=(
    "$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615"
    "$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924"
    "$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764"
    "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}"
    "$PWD"
  )
  for path in "${paths[@]}"; do
    [[ -d "$path" ]] || { echo "CMUL_CM_R38_OVERLAY_MISSING: $path" >&2; exit 2; }
  done
  export PYTHONPATH="$(IFS=:; echo "${paths[*]}")"
fi
[[ -n "$py" && -x "$py" ]] || { echo 'Set CMUL_PY_UL for Isaac Gym Python 3.8, CMUL_PY_CM for MuJoCo 3.2.7, or CMUL_PY_ULB for CPU MuJoCo 3.2.7 with trimesh 4.5.3.' >&2; exit 2; }
if [[ "$action" == fetch-clip && ( "$phase" == ul2 || "$phase" == ul2b || "$phase" == ul2b-r1 || "$phase" == ul2b-r2 || "$phase" == ul2b-r3 || "$phase" == ul2b-r4 || "$phase" == ul2b-r5 || "$phase" == ul2b-r6 || "$phase" == ul2b-r7 || "$phase" == ul2b-r8 || "$phase" == ul2b-r9 ) ]]; then
  exec "$py" -B -m research.cmul.host_audit fetch-ul-clip --output-dir "$(dirname "${args[3]}")" --confirm-noncommercial-permission
fi
[[ "$head" =~ ^[a-f0-9]{40}$ ]] || { echo 'Exact 40-character reviewed HEAD required.' >&2; exit 2; }
cmd=("$py" -B -m "$module" "$action" "$phase" --expected-head "$head" --output-root "$store" "${args[@]}")
case "$action" in
 plan|read) exec "${cmd[@]}";;
 run)
   [[ "${4:-}" == "$permission" ]] || { echo "Requires explicit $permission" >&2; exit 2; }
   [[ ! -e "$slot" ]] || { echo "Slot already exists: no retry" >&2; exit 2; }
   log=$(mktemp "$store/iarl_${phase}_outer_${sha}_XXXXXX.log")
   echo "CMUL_SLOT=$slot"
   set +e
   "${cmd[@]}" --approve "$permission" 2>&1 | (ulimit -f 16384; tee "$log")
   rcs=("${PIPESTATUS[@]}")
   set -e
   "$py" -B - "$log" "${rcs[0]}" "${rcs[1]}" <<'PY'
import hashlib,json,os,sys
p,rc,tee=sys.argv[1:]
with open(p,"rb") as f: raw=f.read()
with open(p+".receipt.json","x") as f:
    json.dump(dict(status="CAPTURE_COMPLETE" if int(rc)==int(tee)==0 else "CAPTURE_STOP",
                   producer_rc=int(rc),tee_rc=int(tee),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),f,sort_keys=True)
    f.write("\n");f.flush();os.fsync(f.fileno())
PY
   [[ "${rcs[0]}" == 0 && "${rcs[1]}" == 0 ]];;
 *) echo "Invalid action: $action" >&2; exit 2;;
esac
