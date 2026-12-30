#!/usr/bin/env bash
# LM2-A V8.2: velocity network and PPO on the V8.1 student, then the evaluation protocol of the paper.  Usage: velocity_carry.sh check | train [extra trainer options]
#   check : short run of both programs (GPU, threads, speed).      train : full run; training stops after 6 h at the latest.
set -Eeuo pipefail
umask 077
[[ $# -ge 1 && ( $1 == check || $1 == train ) ]] || { echo "Usage: $0 check | train [options]" >&2; exit 64; }
mode=$1; shift
base="$HOME/nguyenbui/humanoid"; storage="${IARL_STORAGE:-/data/nguyenbui/iarl}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
python="${IARL_PYTHON:-$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python}"
lp1="${IARL_LP1:-$storage/iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz}"
scene="${IARL_TRAY_SCENE:-$storage/iarl_lm2-a_v51_stage2_once_d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731}"
frozen="${IARL_TRAY_BASE:-$storage/iarl_tray_carry_train_LekMCg8F/run/tray_0160038912.npz}"; frozen_sha=8478cf6cf730e08e93cb974e784e037cec23baeaea94fe1d73fa3d135c84c371
stop(){ echo "TECHNICAL_STOP: $1" >&2; exit 1; }
[[ -x $python ]] || stop "PYTHON $python"
[[ -d $storage && -w $storage ]] || stop "STORAGE $storage"
[[ -f $lp1 ]] || stop "LP1_POLICY_MISSING $lp1 (set IARL_LP1)"
[[ -f $scene/lm2_scene.xml && -f $scene/lm2_robot.xml ]] || stop "SCENE_MISSING $scene (set IARL_TRAY_SCENE)"
v80="$storage/iarl_deploy_carry_train_Fnclc2oo"
teacher="${IARL_TEACHER:-$v80/teacher/tray_0150011904.npz}"; v81="$storage/iarl_finetune_carry_train_UIm3qwlF/student"
student="${IARL_STUDENT:-$v81/tray_0130023424.npz}"; before="${IARL_BEFORE:-$v81/student.npz}"     # start: best file before calibration; before: the V8.1 result
[[ -f $teacher ]] || stop "V80_TEACHER_MISSING $teacher (set IARL_TEACHER)"
[[ -f $student ]] || stop "V81_STUDENT_MISSING $student (set IARL_STUDENT)"
[[ -f $before ]] || stop "V81_RESULT_MISSING $before (set IARL_BEFORE)"
[[ $(sha256sum "$teacher" | cut -d" " -f1) == e3fe7c95cd7b6750074ff9caa5b1a58cbfb8e60dc9a96e8ae37f9381ecb73fcf ]] || stop V80_TEACHER_CHANGED
[[ $(sha256sum "$student" | cut -d" " -f1) == 27db048313f73971ea286aeef6f7ee16f2f0a8003d737f75485bb3b8b773dbf8 ]] || stop V81_STUDENT_CHANGED
[[ $(sha256sum "$before" | cut -d" " -f1) == 0a0d0852fd5bad8569d87edf761a31647670e950ed366c9b075b6416f4e1c381 ]] || stop V81_RESULT_CHANGED
[[ -f $frozen ]] || stop "V62_POLICY_MISSING $frozen (set IARL_TRAY_BASE)"
[[ $(sha256sum "$frozen" | cut -d" " -f1) == "$frozen_sha" ]] || stop V62_POLICY_CHANGED
cd "$root"
[[ $(git branch --show-current) == experiment/iarl-v1-loco-manipulation ]] || stop WRONG_BRANCH
[[ -z $(git status --porcelain --untracked-files=no) ]] || stop UNCOMMITTED_CHANGES
work=$(mktemp -d "$storage/iarl_velocity_carry_${mode}_XXXXXXXX"); git rev-parse HEAD > "$work/source_head.txt"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
run(){ # name, program, arguments
  local name=$1 program=$2; shift 2; set +e
  "$python" -u "research/loco_manipulation/$program" "$@" --lp1 "$lp1" --scene "$scene" --base "$frozen" --teacher "$teacher" 2>&1 | tee "$work/$name.log"
  rc=${PIPESTATUS[0]}; set -e; echo "$name EXIT_CODE=$rc" | tee -a "$work/status.txt"; return 0
}
rc=0; small=(); [[ $mode == train ]] || small=(--lanes 24 --sweep-lanes 1 --quick)
run student velocity_carry.py "$mode" --policy "$student" --out "$work/student" "$@"
if [[ $rc == 0 ]]; then
  best="$work/student/$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"])' "$work/student/result.json")"
  run compare compare_carry.py --policy "$best" --before "$before" --out "$work/compare.json" ${small[@]+"${small[@]}"}
fi
echo "EXIT_CODE=$rc" | tee -a "$work/status.txt"
tar -C "$storage" -czf "$work.tar.gz" "$(basename "$work")"
echo "SEND_THIS_FILE $work.tar.gz"
exit "$rc"
