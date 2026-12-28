#!/usr/bin/env bash
# LM2-A V8.0: object carrying without measured linear velocity and with 0 to 40 ms loop delay.  Usage: deploy_carry.sh check | train [extra trainer options]
#   check : short run of the complete program (GPU, threads, speed).      train : full run, two stages, each stops after 6 h of training at the latest. IARL_SKIP_TEACHER=1 with IARL_TEACHER=file starts at the student.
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
teacher="${IARL_TEACHER:-$storage/iarl_student_carry_train_nwmbkWqw/teacher/tray_0100073472.npz}"
[[ -f $teacher ]] || stop "V71_TEACHER_MISSING $teacher (set IARL_TEACHER)"
[[ -n ${IARL_TEACHER:-} || $(sha256sum "$teacher" | cut -d" " -f1) == e253742bde0132da4d5f1d4dafd07b324d89f5e614a8bb40e198c2fab1bc50eb ]] || stop V71_TEACHER_CHANGED
student="${IARL_STUDENT:-$storage/iarl_student_carry_train_nwmbkWqw/student/student_0080019456.npz}"
[[ -f $student ]] || stop "V71_STUDENT_MISSING $student (set IARL_STUDENT)"
[[ -n ${IARL_STUDENT:-} || $(sha256sum "$student" | cut -d" " -f1) == 45111090e884fac776facdc66e991eb4a8d98711abfba204a726743f7ff39e2b ]] || stop V71_STUDENT_CHANGED
[[ -f $frozen ]] || stop "V62_POLICY_MISSING $frozen (set IARL_TRAY_BASE)"
[[ $(sha256sum "$frozen" | cut -d" " -f1) == "$frozen_sha" ]] || stop V62_POLICY_CHANGED
cd "$root"
[[ $(git branch --show-current) == experiment/iarl-v1-loco-manipulation ]] || stop WRONG_BRANCH
[[ -z $(git status --porcelain --untracked-files=no) ]] || stop UNCOMMITTED_CHANGES
work=$(mktemp -d "$storage/iarl_deploy_carry_${mode}_XXXXXXXX"); git rev-parse HEAD > "$work/source_head.txt"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}" XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
run(){ # name, program, arguments
  local name=$1 program=$2; shift 2; set +e
  "$python" -u "research/loco_manipulation/$program" "$mode" --lp1 "$lp1" --scene "$scene" --base "$frozen" --out "$work/$name" "$@" 2>&1 | tee "$work/$name.log"
  rc=${PIPESTATUS[0]}; set -e; echo "$name EXIT_CODE=$rc" | tee -a "$work/status.txt"; return 0
}
rc=0
if [[ -z ${IARL_SKIP_TEACHER:-} ]]; then
  run teacher deploy_carry.py --stage teacher --teacher "$teacher" --policy "$student" --steps 150e6
  if [[ $rc == 0 && $mode == train ]]; then teacher="$work/teacher/$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"])' "$work/teacher/result.json")"; fi
fi
if [[ $rc == 0 ]]; then echo "STUDENT_TEACHER $teacher"; run student deploy_carry.py --stage student --teacher "$teacher" --policy "$student" "$@"; fi
echo "EXIT_CODE=$rc" | tee -a "$work/status.txt"
tar -C "$storage" -czf "$work.tar.gz" "$(basename "$work")"
echo "SEND_THIS_FILE $work.tar.gz"
exit "$rc"
