#!/usr/bin/env bash
# HM2 arm-command walking: training.  Usage: upper_body.sh check | train [extra trainer options]
#   check : short smoke run (GPU, threads, speed).      train : full run, stops after 5 h at the latest.
set -Eeuo pipefail
umask 077
data_sha=d3189f26ca166411a2992fa5d8e6c3ed5393cfc2aeac898e0274b38819cb197a
policy_sha=878ffc141e800ecf4f7591ba3bcaf752ffd605a94c34e8e0b87274e210a45ad6   # LP1
[[ $# -ge 1 && ( $1 == check || $1 == train ) ]] || { echo "Usage: $0 check | train [options]" >&2; exit 64; }
mode=$1; shift
base="$HOME/nguyenbui/humanoid"; root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; storage="${IARL_STORAGE:-/data/nguyenbui/iarl}"
python="${IARL_PYTHON:-$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python}"
data="$storage/lateral_push_data.npz"; policy="${IARL_LATERAL_POLICY:-$storage/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}"
stop(){ echo "TECHNICAL_STOP: $1" >&2; exit 1; }
[[ -x $python ]] || stop "PYTHON $python"
[[ -d $storage && -w $storage ]] || stop "STORAGE $storage"
for f in "$data" "$policy"; do [[ -f $f ]] || stop "FILE_MISSING copy $(basename "$f") to $storage"; done
[[ $(sha256sum "$data" | cut -d' ' -f1) == "$data_sha" ]] || stop DATA_FILE_CHANGED
[[ $(sha256sum "$policy" | cut -d' ' -f1) == "$policy_sha" ]] || stop POLICY_FILE_CHANGED
cd "$root"
[[ -z $(git status --porcelain --untracked-files=no) ]] || stop UNCOMMITTED_CHANGES
work=$(mktemp -d "$storage/iarl_upper_body_${mode}_XXXXXXXX"); git rev-parse HEAD > "$work/source_head.txt"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
unset LD_LIBRARY_PATH PYTHONHOME
opts=(); [[ $mode == train ]] || opts=(--steps 1000000 --eval-every 1e12)
set +e
"$python" -u research/active_recovery/upper_body.py train --data "$data" --policy "$policy" --out "$work/run" "${opts[@]}" "$@" 2>&1 | tee "$work/runtime.log"
rc=${PIPESTATUS[0]}
set -e
echo "EXIT_CODE=$rc" | tee "$work/status.txt"
tar -C "$storage" -czf "$work.tar.gz" "$(basename "$work")"
echo "SEND_THIS_FILE $work.tar.gz"
exit "$rc"
