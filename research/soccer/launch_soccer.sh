#!/usr/bin/env bash
# Dedicated reusable owner launcher for Locomotion-Grounded Multi-Directional Humanoid Soccer (Option A).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
phase=${1:-}; action=${2:-status}; head=${3:-}
store=${CMUL_STORAGE:-/data/nguyenbui/iarl}
lab=/home/labrobot/nguyenbui/humanoid/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
module=research.soccer.soccer_kick
case "$phase" in
  soccer-s1)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       sha=f3f4a1d8a7d10ac35eab8d5ee1f98d72f9f81ab838439cc44c2d0bc0bfbc8b7d
       permission=SOCCER_S1_9M_3584SGD
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}")
       if [[ -n "${SOCCER_MOTION_NPZ_DIR:-}" ]]; then
         args+=(--motion-npz-dir "$SOCCER_MOTION_NPZ_DIR")
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  soccer-s2)
       py=${CMUL_PY_CM:-$lab/.venv_m37_jax0435_mjx327/bin/python}
       sha=90eca12f1a1d3cb61c8f9d4283ba076d56db5b3b5bf407acc4064f0e32d9258a
       permission=SOCCER_S2_10M_4096SGD
       args=(--d1 "${CMUL_D1:-$store/iarl_lm2-a_v42_d1_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}" --playground "${CMUL_PLAYGROUND:-$lab/source/mujoco_playground_2025}" --lp1-policy "${CMUL_LP1_POLICY:-$store/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}" --init-policy "${SOCCER_INIT_POLICY:-$store/iarl_soccer-s1_native_once_f3f4a1d8a7d10ac35eab8d5ee1f98d72f9f81ab838439cc44c2d0bc0bfbc8b7d/checkpoints/policy_SOCCER_S1_FINAL.npz}")
       if [[ -n "${SOCCER_MOTION_NPZ_DIR:-}" ]]; then
         args+=(--motion-npz-dir "$SOCCER_MOTION_NPZ_DIR")
       fi
       export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest
       unset JAX_PLATFORMS JAX_PLATFORM_NAME XLA_FLAGS LD_LIBRARY_PATH
       ;;
  *) echo 'Usage: launch_soccer.sh {soccer-s1|soccer-s2} {status|plan|run|read|bundle} [exact HEAD] [approval]' >&2; exit 2;;
esac
slot="$store/iarl_${phase}_native_once_$sha"
case "$action" in
 status)
   echo "SOCCER_SLOT=$slot"
   if [[ -f "$slot/terminal.json" ]]; then cat "$slot/terminal.json"
   elif [[ -d "$slot" ]]; then echo 'CLAIMED_NO_TERMINAL: do not retry'
   else echo 'UNCLAIMED'
   fi
   exit 0;;
 bundle)
   [[ -f "$slot/terminal.json" ]] || { echo 'No terminal: retain partial slot, no retry.' >&2; exit 2; }
   output=$(mktemp "$store/iarl_${phase}_native_XXXXXX.tar.gz")
   shopt -s nullglob
   files=("$(basename "$slot")")
   for f in "$store"/iarl_"${phase}"_outer_"$sha"_*.log "$store"/iarl_"${phase}"_outer_"$sha"_*.log.receipt.json; do files+=("$(basename "$f")"); done
   tar -C "$store" -czf "$output" -- "${files[@]}"
   sha256sum "$output"; echo "SOCCER_ARCHIVE=$output"; exit 0;;
esac
[[ -n "$py" && -x "$py" ]] || { echo 'Set CMUL_PY_CM for MuJoCo 3.2.7 + MJX GPU Python environment.' >&2; exit 2; }
[[ "$head" =~ ^[a-f0-9]{40}$ ]] || { echo 'Exact 40-character reviewed HEAD required.' >&2; exit 2; }
cmd=("$py" -B -m "$module" "$action" "$phase" --expected-head "$head" --output-root "$store" "${args[@]}")
case "$action" in
 plan|read) exec "${cmd[@]}";;
 run)
   [[ "${4:-}" == "$permission" ]] || { echo "Requires explicit $permission" >&2; exit 2; }
   [[ ! -e "$slot" ]] || { echo "Slot already exists: no retry" >&2; exit 2; }
   log=$(mktemp "$store/iarl_${phase}_outer_${sha}_XXXXXX.log")
   echo "SOCCER_SLOT=$slot"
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
