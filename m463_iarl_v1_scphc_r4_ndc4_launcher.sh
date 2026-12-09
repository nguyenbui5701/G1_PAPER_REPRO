#!/usr/bin/env bash
# NDC4 distinct route: static compilation or separately sealed one-use run.
set -euo pipefail
[[ $# == 2 && ( $1 == static || $1 == run ) && $2 =~ ^[0-9a-f]{40}$ ]] || { echo 'STOP: mode static|run and exact HEAD required' >&2; exit 64; }
mode=$1; expected=$2
[[ ! -L "$0" ]] || exit 65
cd -- "$(dirname -- "$(readlink -f -- "$0")")"
root=$(pwd -P); base=$(dirname "$root")
[[ $(git rev-parse HEAD) == "$expected" && -z $(git status --porcelain --untracked-files=no) ]]
if [[ $mode == run ]]; then
    [[ $(git branch --show-current) == experiment/iarl-v1-scphc-r4-ndc4 ]]
    mode=outer
fi
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
unset LD_LIBRARY_PATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
exec "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.scphc_r4_ndc4_runtime "$mode" "$expected"
