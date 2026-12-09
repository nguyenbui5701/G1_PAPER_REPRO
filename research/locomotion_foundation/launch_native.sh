#!/usr/bin/env bash
# LF0 held one-use outer capture. No runtime authority from this script.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$root"
base="$(dirname "$root")"
venv="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327"
log="$root/m463_runs/lf0_integrated_native.outer.log"
receipt="$root/m463_runs/lf0_integrated_native.outer.receipt"
(set -C; : > "$log"; : > "$receipt")
set +e
(
  set -euo pipefail
  printf '===== LF0 EXACT NATIVE PRECHECK =====\n'
  git rev-parse HEAD
  export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  test -x "$venv/bin/python3"
  gpu_uuid="$("$venv/bin/python3" -B -m research.locomotion_foundation.native_qualification gpu-uuid)"
  export CUDA_VISIBLE_DEVICES="$gpu_uuid"
  "$venv/bin/python3" -B -u -m research.locomotion_foundation.native_qualification supervise
) 2>&1 | tee -a "$log"
rc=("${PIPESTATUS[@]}")
set -e
{
  printf 'BODY_RC=%s\nTEE_RC=%s\n' "${rc[0]}" "${rc[1]}"
  printf 'LOG_BYTES=%s\n' "$(wc -c < "$log")"
  printf 'LOG_SHA256=%s\n' "$(sha256sum "$log" | cut -d' ' -f1)"
  if (( rc[0] == 0 && rc[1] == 0 )); then printf 'STATUS=COMPLETE\n'; else printf 'STATUS=STOP\n'; fi
} > "$receipt"
cat "$receipt"
(( rc[0] == 0 && rc[1] == 0 ))
