#!/usr/bin/env bash
# HM5 step 1, carrying a box between both hands.  Usage: carry.sh check | train | eval RUN_POLICY.npz [extra options]
#                                                       carry.sh list | watch | manual | record [viewer options]
#   check : short smoke run (GPU, threads, speed).      train : fine-tunes the HM3b walker for loads, stops after 5 h at the latest.
#   eval  : 48 fixed pick-and-place tasks with one policy, plus a video of the first four.
#   watch / manual / record : see carry_viewer.py; uses the load-trained walker (IARL_CARRY_WALKER=FILE for another one). No GPU, writes only to ~/g1_carry_videos.
set -Eeuo pipefail
umask 077
data_sha=d3189f26ca166411a2992fa5d8e6c3ed5393cfc2aeac898e0274b38819cb197a
policy_sha=a466501e1bb1558562ea995c0124b27eaa81c54f00aed0a9bde119c8e512bddb   # HM3b walker
[[ $# -ge 1 && $1 =~ ^(check|train|eval|list|watch|manual|record)$ ]] || { echo "Usage: $0 check | train | eval POLICY.npz [options] | list | watch | manual | record [options]" >&2; exit 64; }
mode=$1; shift
base="$HOME/nguyenbui/humanoid"; root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; storage="${IARL_STORAGE:-/data/nguyenbui/iarl}"
python="${IARL_PYTHON:-$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python}"
data="$storage/lateral_push_data.npz"; policy="${IARL_CARRY_POLICY:-$storage/iarl_height_precise_GkgbHMYV/run/policy_0100073472.npz}"
if [[ $mode =~ ^(list|watch|manual|record)$ ]]; then
 policy="${IARL_CARRY_WALKER:-$storage/iarl_carry_train_bkXDn51J/run/policy_0100073472.npz}"
 [[ -x $python ]] || { echo "TECHNICAL_STOP: PYTHON $python" >&2; exit 1; }
 if [[ $mode != list ]]; then for f in "$data" "$policy"; do [[ -f $f ]] || { echo "TECHNICAL_STOP: FILE_MISSING $f" >&2; exit 1; }; done; fi
 export JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; unset LD_LIBRARY_PATH PYTHONHOME
 exec "$python" -u "$root/research/active_recovery/carry_viewer.py" "$mode" --data "$data" --policy "$policy" "$@"
fi
opts=()
if [[ $mode == eval ]]; then [[ $# -ge 1 && -f $1 ]] || { echo "eval needs a policy file" >&2; exit 64; }; policy="$(readlink -f "$1")"; policy_sha=$(sha256sum "$policy" | cut -d' ' -f1); shift; fi
stop(){ echo "TECHNICAL_STOP: $1" >&2; exit 1; }
[[ -x $python ]] || stop "PYTHON $python"
[[ -d $storage && -w $storage ]] || stop "STORAGE $storage"
for f in "$data" "$policy"; do [[ -f $f ]] || stop "FILE_MISSING copy $(basename "$f") to $storage"; done
[[ $(sha256sum "$data" | cut -d' ' -f1) == "$data_sha" ]] || stop DATA_FILE_CHANGED
[[ $(sha256sum "$policy" | cut -d' ' -f1) == "$policy_sha" ]] || stop POLICY_FILE_CHANGED
cd "$root"
[[ -z $(git status --porcelain --untracked-files=no) ]] || stop UNCOMMITTED_CHANGES
work=$(mktemp -d "$storage/iarl_carry_${mode}_XXXXXXXX"); git rev-parse HEAD > "$work/source_head.txt"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
unset LD_LIBRARY_PATH PYTHONHOME
if [[ $mode == check ]]; then opts+=(--steps 1000000 --eval-every 1e12); fi
if [[ $mode == eval ]]; then
 echo "POLICY $policy $policy_sha"; export MUJOCO_GL="${MUJOCO_GL:-egl}"; command=(eval --video "$work/carry.mp4"); else command=(train --out "$work/run")
fi
set +e
"$python" -u research/active_recovery/carry.py "${command[@]}" --data "$data" --policy "$policy" "${opts[@]}" "$@" 2>&1 | tee "$work/runtime.log"
rc=${PIPESTATUS[0]}
set -e
echo "EXIT_CODE=$rc" | tee "$work/status.txt"
tar -C "$storage" -czf "$work.tar.gz" "$(basename "$work")"
echo "SEND_THIS_FILE $work.tar.gz"
exit "$rc"
