#!/usr/bin/env bash
# Lateral-push fine-tuning of V1_TERRAIN.  Usage: lateral_push.sh check | train [extra trainer options]
#   check : 1-minute smoke run (GPU, threads, speed).      train : full run, stops after 5 h at the latest.
set -Eeuo pipefail
umask 077
[[ $# -ge 1 && ( $1 == check || $1 == train ) ]] || { echo "Usage: $0 check | train [options]" >&2; exit 64; }
mode=$1; shift
base="$HOME/nguyenbui/humanoid"; root="${IARL_REPO:-$base/G1_PAPER_REPRO}"; storage="${IARL_STORAGE:-/data/nguyenbui/iarl}"
python="${IARL_PYTHON:-$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python}"
data="${IARL_LATERAL_DATA:-$storage/lateral_push_data.npz}"
data_sha=d3189f26ca166411a2992fa5d8e6c3ed5393cfc2aeac898e0274b38819cb197a
stop(){ echo "TECHNICAL_STOP: $1" >&2; exit 1; }
[[ -x $python ]] || stop "PYTHON $python"
[[ -d $storage && -w $storage ]] || stop "STORAGE $storage"
[[ -f $data ]] || stop "DATA_FILE_MISSING copy lateral_push_data.npz to $data"
[[ $(sha256sum "$data" | cut -d' ' -f1) == "$data_sha" ]] || stop DATA_FILE_CHANGED
cd "$root"
[[ -z $(git status --porcelain --untracked-files=no) ]] || stop UNCOMMITTED_CHANGES
work=$(mktemp -d "$storage/iarl_lateral_push_${mode}_XXXXXXXX"); git rev-parse HEAD > "$work/source_head.txt"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
unset LD_LIBRARY_PATH PYTHONHOME
opts=(); [[ $mode == train ]] || opts=(--steps 600000 --eval-every 1e12)
set +e
"$python" -u research/active_recovery/lateral_push.py train --data "$data" --out "$work/run" "${opts[@]}" "$@" 2>&1 | tee "$work/runtime.log"
rc=${PIPESTATUS[0]}
set -e
echo "EXIT_CODE=$rc" | tee "$work/status.txt"
tar -C "$storage" -czf "$work.tar.gz" "$(basename "$work")"
echo "SEND_THIS_FILE $work.tar.gz"
exit "$rc"
