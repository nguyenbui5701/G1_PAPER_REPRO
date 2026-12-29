#!/usr/bin/env bash
# HM5 step 2, Dex3 hands: pick up a can, bottle or small box with one hand and put it on another table.  CPU only.
#   dex.sh eval [--floor] [--stress all] [--seed N]   48 tasks and a video of the first three (--floor: also from the floor, low shelves, into a basket)
#   dex.sh walk                                       balance with rubber hands against Dex3
#   dex.sh list | watch | manual | record             see dex_viewer.py; writes only to ~/g1_dex_videos
set -Eeuo pipefail
umask 077
hands_sha=4019171ca17e8de09a77ea51b2948c4ac7dc307cc88508d30ca77b1729eacdc8
[[ $# -ge 1 && $1 =~ ^(eval|walk|list|watch|manual|record)$ ]] || { echo "Usage: $0 eval | walk | list | watch | manual | record [options]" >&2; exit 64; }
mode=$1; shift
base="$HOME/nguyenbui/humanoid"; root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; storage="${IARL_STORAGE:-/data/nguyenbui/iarl}"
python="${IARL_PYTHON:-$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python}"
data="$storage/lateral_push_data.npz"; hands="$storage/dex3_hands.npz"; policy="${IARL_CARRY_WALKER:-$storage/iarl_carry_train_bkXDn51J/run/policy_0100073472.npz}"
stop(){ echo "TECHNICAL_STOP: $1" >&2; exit 1; }
[[ -x $python ]] || stop "PYTHON $python"
for f in "$data" "$hands" "$policy"; do [[ -f $f ]] || stop "FILE_MISSING $f"; done
[[ $(sha256sum "$hands" | cut -d' ' -f1) == "$hands_sha" ]] || stop HANDS_FILE_CHANGED
if [[ $mode =~ ^(list|watch|manual|record)$ ]]; then
 export JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; unset LD_LIBRARY_PATH PYTHONHOME
 exec "$python" -u "$root/research/active_recovery/dex_viewer.py" "$mode" --data "$data" --policy "$policy" --hands "$hands" "$@"
fi
cd "$root"; work=$(mktemp -d "$storage/iarl_dex_${mode}_XXXXXXXX"); git rev-parse HEAD > "$work/source_head.txt"; git status --porcelain --untracked-files=no > "$work/uncommitted.txt"
export JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MUJOCO_GL="${MUJOCO_GL:-egl}"
unset LD_LIBRARY_PATH PYTHONHOME
opts=(); [[ $mode == eval ]] && opts=(--video "$work/dex.mp4")
set +e
"$python" -u research/active_recovery/dex.py "$mode" --data "$data" --policy "$policy" --hands "$hands" --threads "$(nproc)" "${opts[@]}" "$@" 2>&1 | tee "$work/runtime.log"
rc=${PIPESTATUS[0]}
set -e
echo "EXIT_CODE=$rc" | tee "$work/status.txt"
tar -C "$storage" -czf "$work.tar.gz" "$(basename "$work")"
echo "SEND_THIS_FILE $work.tar.gz"
exit "$rc"
