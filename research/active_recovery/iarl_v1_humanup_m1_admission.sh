#!/usr/bin/env bash
# P1 — HumanUP Recovery Teacher PPO / Stage I / M1-PPO-P3 (revised B-direct with CP4 fallen prior):
# Integrated preflight (--plan/--check: Block 1 corrected B 5,120 + Block 2 8192x32, ZERO optimizer)
# and separately authorized 8192x640 pilot (--run-plan/--run, exact revised P3 preflight receipt + digest).
set -Eeuo pipefail
umask 077
preflight_archive=""
if [[ $# == 1 && $1 == --plan ]]; then mode=plan; digest=""
elif [[ $# == 2 && $1 == --check && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=check; digest="$2"
elif [[ $# == 2 && $1 == --run-plan ]]; then mode=run-plan; preflight_archive="$2"; digest=""
elif [[ $# == 3 && $1 == --run && $3 =~ ^[0-9a-f]{64}$ ]]; then mode=run; preflight_archive="$2"; digest="$3"
else echo "Usage: $0 --plan | --check SHA256 | --run-plan PREFLIGHT_ARCHIVE | --run PREFLIGHT_ARCHIVE SHA256" >&2; exit 64; fi
base="$HOME/nguyenbui/humanoid"
root="${IARL_REPO:-$base/G1_PAPER_REPRO}"
storage=/data/nguyenbui/iarl
parent=ee45f5e272d418cd785d9256124ea2ae56d66664
r2="${IARL_HUMANUP_R2_ARCHIVE:-$storage/iarl_humanup_r2_check_k4wQAW8L.tar.gz}"
if [[ ! -f "$r2" && -z ${IARL_HUMANUP_R2_ARCHIVE:-} ]]; then r2="$HOME/Downloads/iarl_humanup_r2_check_k4wQAW8L.tar.gz"; fi
r3="${IARL_HUMANUP_R3_ARCHIVE:-$storage/iarl_humanup_r3_check_QPqZ4vjh.tar.gz}"
if [[ ! -f "$r3" && -z ${IARL_HUMANUP_R3_ARCHIVE:-} ]]; then r3="$HOME/Downloads/iarl_humanup_r3_check_QPqZ4vjh.tar.gz"; fi
prior_r5="${IARL_HUMANUP_M1_R5_ARCHIVE:-$storage/iarl_humanup_m1_r5_check_wGNYiZpY.tar.gz}"
if [[ ! -f "$prior_r5" && -z ${IARL_HUMANUP_M1_R5_ARCHIVE:-} ]]; then prior_r5="$HOME/Downloads/iarl_humanup_m1_r5_check_wGNYiZpY.tar.gz"; fi
prior_p1_run="${IARL_HUMANUP_M1_P1_RUN_ARCHIVE:-$storage/iarl_humanup_m1_ppo_p1_run_MeXSBz9D.tar.gz}"
if [[ ! -f "$prior_p1_run" && -z ${IARL_HUMANUP_M1_P1_RUN_ARCHIVE:-} ]]; then prior_p1_run="$HOME/Downloads/iarl_humanup_m1_ppo_p1_run_MeXSBz9D.tar.gz"; fi
prior_p2_run="${IARL_HUMANUP_M1_P2_RUN_ARCHIVE:-$storage/iarl_humanup_m1_ppo_p2_run_JPiEYGVU.tar.gz}"
if [[ ! -f "$prior_p2_run" && -z ${IARL_HUMANUP_M1_P2_RUN_ARCHIVE:-} ]]; then prior_p2_run="$HOME/Downloads/iarl_humanup_m1_ppo_p2_run_JPiEYGVU.tar.gz"; fi
if [[ -f "$prior_p2_run" && ! -L "$prior_p2_run" ]]; then export IARL_HUMANUP_M1_P2_RUN_ARCHIVE="$prior_p2_run"; fi
prior_p3_prev_check="${IARL_HUMANUP_M1_P3_PREV_CHECK_ARCHIVE:-$storage/iarl_humanup_m1_ppo_p3_check_AlFvzL5z.tar.gz}"
if [[ ! -f "$prior_p3_prev_check" && -z ${IARL_HUMANUP_M1_P3_PREV_CHECK_ARCHIVE:-} ]]; then prior_p3_prev_check="$HOME/Downloads/iarl_humanup_m1_ppo_p3_check_AlFvzL5z.tar.gz"; fi
upstream="${IARL_HUMANUP_CHECKOUT:-$base/HumanUP}"
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$base/humanup" ]]; then upstream="$base/humanup"; fi
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$storage/HumanUP_7516e0f" ]]; then upstream="$storage/HumanUP_7516e0f"; fi
launcher=$(realpath "$0")
[[ -d "$storage" && -w "$storage" ]] || { echo TECHNICAL_STOP: STORAGE; exit 1; }
work=$(mktemp -d "$storage/iarl_humanup_m1_ppo_p3_${mode}_XXXXXXXX")
capture=0; slot=""; worker=""; reader=""
finish(){
 local rc=$?; trap - EXIT HUP INT TERM; set +e
 if [[ -n "$worker" ]] && kill -0 "$worker" 2>/dev/null; then
   kill -TERM -- "-$worker" 2>/dev/null; sleep 2; kill -KILL -- "-$worker" 2>/dev/null; wait "$worker" 2>/dev/null
 fi
 if [[ -n "$reader" ]]; then kill "$reader" 2>/dev/null; wait "$reader" 2>/dev/null; fi
 printf 'EXIT_CODE=%s\nMODE=%s\nDIGEST=%s\n' "$rc" "$mode" "$digest" > "$work/status.txt"
 local paths=("${work##*/}")
 if [[ $capture == 1 && -d "$slot" && ! -L "$slot" ]]; then paths+=("${slot##*/}"); fi
 tar --exclude="${work##*/}/tmp" -C "$storage" -czf "$work.tar.gz" -- "${paths[@]}" &&
 gzip -t "$work.tar.gz" && sha256sum "$work.tar.gz" || { echo ARCHIVE_PACK_FAILED >&2; exit 1; }
 printf 'HUMANUP_M1_RESULT_ARCHIVE=%s.tar.gz\n' "$work"
 exit "$rc"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
fail(){ echo "TECHNICAL_STOP: $*" | tee -a "$work/preflight.log" >&2; exit 1; }
cd "$root" || fail WRONG_REPO
[[ $(git symbolic-ref --short HEAD) == experiment/iarl-v1-recovery ]] || fail WRONG_BRANCH
git merge-base --is-ancestor "$parent" HEAD || fail WRONG_M1_ANCESTOR
[[ -z $(git status --porcelain --untracked-files=no) ]] || fail DIRTY_TRACKED_TREE
# Exact declaration and payload hashes inserted after source/tests/docs are frozen.
[[ $(git diff --name-only "$parent" HEAD | LC_ALL=C sort) == 'docs/research_rules/ACTIVE_EXPERIMENT.md
docs/research_rules/CHANGELOG.md
docs/research_rules/CURRENT_STATE.md
docs/research_rules/EVIDENCE_INDEX.md
docs/research_rules/TASK_LEDGER.md
research/active_recovery/iarl_v1_humanup_m1_admission.sh
research/active_recovery/stage_b_contact.py
research/active_recovery/terrain_runtime.py
research/active_recovery/test_stage_b_contact.py' ]] || fail UNREVIEWED_DIFF
[[ $(git hash-object docs/research_rules/ACTIVE_EXPERIMENT.md) == 05cc95a9957cebd76de727c7b875294fd3e75617 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/ACTIVE_EXPERIMENT.md
[[ $(git hash-object docs/research_rules/CHANGELOG.md) == d4be3ff296cba6669320b0aefee9674399c09ece ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CHANGELOG.md
[[ $(git hash-object docs/research_rules/CURRENT_STATE.md) == b27ab316ee8f99c7a2c7f4d89675b3f29341bf7b ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CURRENT_STATE.md
[[ $(git hash-object docs/research_rules/EVIDENCE_INDEX.md) == fb72d70440af7044e65a36b71b05a5321df49f53 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/EVIDENCE_INDEX.md
[[ $(git hash-object docs/research_rules/TASK_LEDGER.md) == 59fe5b50ca8db1cd95087f50b4c4c9f847beb0ea ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/TASK_LEDGER.md
[[ $(git hash-object research/active_recovery/stage_b_contact.py) == fbb169e571a04a665c97665f4c7e08aafab5c01b ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/stage_b_contact.py
[[ $(git hash-object research/active_recovery/terrain_recovery.py) == 5c943fa5d053f36c04952e9386d4756d52090238 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_recovery.py
[[ $(git hash-object research/active_recovery/terrain_runtime.py) == db88f9b2b13d305893886e0772ab06cc1a66c5d9 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_runtime.py
[[ $(git hash-object research/active_recovery/test_stage_b_contact.py) == 4777000c9c8ec2ff96dcec3127d922f415713c9b ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/test_stage_b_contact.py
[[ $(git hash-object "$launcher") == $(git rev-parse HEAD:research/active_recovery/iarl_v1_humanup_m1_admission.sh) ]] || fail LAUNCHER_BLOB_MISMATCH
git rev-parse HEAD > "$work/source_head.txt"
[[ -f "$r2" && ! -L "$r2" ]] || fail "R2 archive missing: $r2"
[[ -f "$r3" && ! -L "$r3" ]] || fail "R3 archive missing: $r3"
[[ -f "$prior_r5" && ! -L "$prior_r5" ]] || fail "M1-R5 consumed archive missing: $prior_r5"
[[ -f "$prior_p1_run" && ! -L "$prior_p1_run" ]] || fail "M1-PPO-P1 run archive missing: $prior_p1_run"
[[ -f "$prior_p3_prev_check" && ! -L "$prior_p3_prev_check" ]] || fail "M1-PPO-P3 consumed AlFvzL5z archive missing: $prior_p3_prev_check"
export IARL_HUMANUP_M1_P3_PREV_CHECK_ARCHIVE="$prior_p3_prev_check"
[[ -d "$upstream" ]] || fail "HumanUP checkout missing: $upstream (set IARL_HUMANUP_CHECKOUT)"
if [[ $mode == run-plan || $mode == run ]]; then
 [[ -f "$preflight_archive" && ! -L "$preflight_archive" ]] || fail "M1-PPO-P3 preflight archive missing: $preflight_archive"
fi
python="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
[[ -x "$python" ]] || fail PINNED_INTERPRETER_MISSING
export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_LIBRARY_PATH PYTHONHOME PYTHONOPTIMIZE JAX_PLATFORM_NAME
export IARL_HUMANUP_M1_LAUNCHER_SHA256=$(sha256sum "$launcher" | cut -d' ' -f1)
mkdir "$work/tmp"; export TMPDIR="$work/tmp"
wall_limit=1800s
if [[ $mode == plan ]]; then
 args=(--humanup-m1-ppo-p3-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_p1_run")
elif [[ $mode == check ]]; then
 slot="$storage/iarl_humanup_m1_ppo_p3_check_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-ppo-p3-check "$r3" "$r2" "$upstream" "$prior_r5" "$prior_p1_run" "$digest")
elif [[ $mode == run-plan ]]; then
 args=(--humanup-m1-ppo-p3-run-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_p1_run" "$preflight_archive")
else
 wall_limit=7200s
 slot="$storage/iarl_humanup_m1_ppo_p3_run_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail RUN_DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-ppo-p3-run "$r3" "$r2" "$upstream" "$prior_r5" "$prior_p1_run" "$preflight_archive" "$digest")
fi
exec 9>"$storage/.iarl_v1_b0b1_loaded.lock"; flock -n 9 || fail ANOTHER_LOADED_OR_PPO_LAUNCH_ACTIVE
check_resources(){
 local free size slot_size=0 avail g used total log
 g=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits) || return 1
 [[ $(printf '%s\n' "$g" | wc -l) == 1 ]] || return 1
 read -r used total <<<"$(echo "$g" | tr ',' ' ')"
 [[ $used =~ ^[0-9]+$ && $total =~ ^[0-9]+$ ]] || return 1
 log=$(stat -c%s "$work/runtime.log" 2>/dev/null || echo 0)
 free=$(df -PB1 "$storage" | awk 'END{print $4}') || return 1
 size=$(du -sb "$work" | cut -f1) || return 1
 if [[ -n "$slot" && -d "$slot" && ! -L "$slot" ]]; then slot_size=$(du -sb "$slot" | cut -f1); fi
 avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo) || return 1
 [[ $avail =~ ^[0-9]+$ ]] || return 1
 printf '%s used_mib=%s total_mib=%s available_ram_kib=%s free_bytes=%s output_bytes=%s log_bytes=%s\n' "$(date -Is)" "$used" "$total" "$avail" "$free" "$((size+slot_size))" "$log" >> "$work/resources.log"
 (( used <= 11673 && used*100 < total*95 && free >= 4294967296 && avail >= 1048576 && size+slot_size <= 536870912 && log <= 16777216 ))
}
check_resources || fail RESOURCE_INITIAL_STOP
touch "$work/runtime.log"
setsid timeout --kill-after=15s "$wall_limit" "$python" -u -m research.active_recovery.stage_b_contact "${args[@]}" > "$work/runtime.log" 2>&1 &
worker=$!
if [[ $mode == check || $mode == run ]]; then capture=1; fi
tail -n +1 -F --pid="$worker" "$work/runtime.log" &
reader=$!
while kill -0 "$worker" 2>/dev/null; do
 check_resources || fail RESOURCE_STOP
 sleep 5
done
set +e
wait "$worker"; rc=$?; worker=""
wait "$reader"; reader=""
set -e
if [[ $rc == 0 ]]; then
 grep -q '^IARL_HUMANUP_M1_NATIVE_IMPORT_OK ' "$work/runtime.log" || fail GPU_IMPORT_RECEIPT_MISSING
 grep -Eq '^IARL_HUMANUP_M1_MODEL_RECEIPT_OK [0-9a-f]{64}$' "$work/runtime.log" || fail MODEL_RECEIPT_PREFLIGHT_MISSING
 if [[ $mode == plan || $mode == check ]]; then
   grep -Eq '^IARL_HUMANUP_M1_P3_PLAN_SHA256=[0-9a-f]{64}$' "$work/runtime.log" || fail PLAN_RECEIPT_MISSING
 else
   grep -Eq '^IARL_HUMANUP_M1_P3_RUN_SHA256=[0-9a-f]{64}$' "$work/runtime.log" || fail RUN_PLAN_RECEIPT_MISSING
 fi
 if [[ $mode == check || $mode == run ]]; then
   if [[ $mode == check ]]; then
     grep -Fxq "IARL_HUMANUP_M1_P3_PLAN_SHA256=$digest" "$work/runtime.log" || fail DIGEST_RECEIPT_MISMATCH
   else
     grep -Fxq "IARL_HUMANUP_M1_P3_RUN_SHA256=$digest" "$work/runtime.log" || fail RUN_DIGEST_RECEIPT_MISMATCH
   fi
   [[ -f "$slot/complete.json" && -f "$slot/model.json" && -f "$slot/source_contract.json" ]] || fail CHECK_RECEIPT_MISSING
   model_sha=$(sha256sum "$slot/model.json" | cut -d' ' -f1)
   grep -Fxq "IARL_HUMANUP_M1_MODEL_RECEIPT_OK $model_sha" "$work/runtime.log" || fail MODEL_RECEIPT_BYTE_MISMATCH
 fi
fi
exit "$rc"
