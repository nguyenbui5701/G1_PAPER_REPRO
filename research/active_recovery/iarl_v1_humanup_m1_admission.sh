#!/usr/bin/env bash
# P1 — HumanUP Recovery Teacher PPO / Stage I — Candidate B continuation (P0/P1/P2, HELD):
# Block 1: bounded 8-lane x 18-control matched 1ms diagnostic (iter3 reference vs iter8 isolated ablation).
# Block 2: fixed 8,192-lane (6,554 fallen + 1,638 standing) x 64-control (2x32) direct Gaussian check
# (std=1.0, fresh source-compatible RMA init, FIXED iterations=3 Candidate B model, exact LF0-R8/R11
# same-state contact proof, ep1_final_reason code 9). ZERO optimizer/normalizer updates.
# Supports --plan and --check SHA256 ONLY; training code remains HOLD pending review + separate owner GO.
set -Eeuo pipefail
umask 077
if [[ $# == 1 && $1 == --plan ]]; then mode=plan; digest=""
elif [[ $# == 2 && $1 == --check && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=check; digest="$2"
elif [[ $# -ge 1 && ( $1 == --run-plan || $1 == --run ) ]]; then
  echo "TECHNICAL_STOP: TRAINING_HOLD_AWAITING_STAGE1_HF_MAP_REVIEW" >&2; exit 64
else echo "Usage: $0 --plan | --check SHA256" >&2; exit 64; fi
base="$HOME/nguyenbui/humanoid"
root="${IARL_REPO:-$base/G1_PAPER_REPRO}"
storage=/data/nguyenbui/iarl
parent=8411d9b37fd1c37da0771b6be293c7bd4937c355
r2="${IARL_HUMANUP_R2_ARCHIVE:-$storage/iarl_humanup_r2_check_k4wQAW8L.tar.gz}"
if [[ ! -f "$r2" && -z ${IARL_HUMANUP_R2_ARCHIVE:-} ]]; then r2="$HOME/Downloads/iarl_humanup_r2_check_k4wQAW8L.tar.gz"; fi
r3="${IARL_HUMANUP_R3_ARCHIVE:-$storage/iarl_humanup_r3_check_QPqZ4vjh.tar.gz}"
if [[ ! -f "$r3" && -z ${IARL_HUMANUP_R3_ARCHIVE:-} ]]; then r3="$HOME/Downloads/iarl_humanup_r3_check_QPqZ4vjh.tar.gz"; fi
prior_r5="${IARL_HUMANUP_M1_R5_ARCHIVE:-$storage/iarl_humanup_m1_r5_check_wGNYiZpY.tar.gz}"
if [[ ! -f "$prior_r5" && -z ${IARL_HUMANUP_M1_R5_ARCHIVE:-} ]]; then prior_r5="$HOME/Downloads/iarl_humanup_m1_r5_check_wGNYiZpY.tar.gz"; fi
prior_u0="${IARL_HUMANUP_M1_S1_ENV_BASE_ARCHIVE:-$storage/iarl_humanup_m1_s1_env_check_u0fBB4dq.tar.gz}"
if [[ ! -f "$prior_u0" && -z ${IARL_HUMANUP_M1_S1_ENV_BASE_ARCHIVE:-} ]]; then prior_u0="$HOME/Downloads/iarl_humanup_m1_s1_env_check_u0fBB4dq.tar.gz"; fi
prior_dhs="${IARL_HUMANUP_M1_S1_HF_PREV_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf_check_dHSmTsxu.tar.gz}"
if [[ ! -f "$prior_dhs" && -z ${IARL_HUMANUP_M1_S1_HF_PREV_ARCHIVE:-} ]]; then prior_dhs="$HOME/Downloads/iarl_humanup_m1_s1_hf_check_dHSmTsxu.tar.gz"; fi
upstream="${IARL_HUMANUP_CHECKOUT:-$base/HumanUP}"
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$base/humanup" ]]; then upstream="$base/humanup"; fi
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$storage/HumanUP_7516e0f" ]]; then upstream="$storage/HumanUP_7516e0f"; fi
launcher=$(realpath "$0")
[[ -d "$storage" && -w "$storage" ]] || { echo TECHNICAL_STOP: STORAGE; exit 1; }
work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf2_${mode}_XXXXXXXX")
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
research/active_recovery/terrain_recovery.py
research/active_recovery/terrain_runtime.py
research/active_recovery/test_stage_b_contact.py' ]] || fail UNREVIEWED_DIFF
[[ $(git hash-object docs/research_rules/ACTIVE_EXPERIMENT.md) == 1759b5cf15da853a7da64308d205528a571320b4 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/ACTIVE_EXPERIMENT.md
[[ $(git hash-object docs/research_rules/CHANGELOG.md) == 52e156c3aa85a06da2fc76f497640c690fc09821 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CHANGELOG.md
[[ $(git hash-object docs/research_rules/CURRENT_STATE.md) == 9f99735434d97648e33334468c88150dc165030e ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CURRENT_STATE.md
[[ $(git hash-object docs/research_rules/EVIDENCE_INDEX.md) == 18954d8aaf01f2c3b8261ef1cda77e48c561a740 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/EVIDENCE_INDEX.md
[[ $(git hash-object docs/research_rules/TASK_LEDGER.md) == 9db916ffb0efb033f6624e5529e9d298bb0cc3bf ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/TASK_LEDGER.md
[[ $(git hash-object research/active_recovery/stage_b_contact.py) == 4701397676ebc2dd5df519bdc9e4ff1fc7697fcd ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/stage_b_contact.py
[[ $(git hash-object research/active_recovery/terrain_recovery.py) == df54d4451dacdd1f45f63cc4c648839051600080 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_recovery.py
[[ $(git hash-object research/active_recovery/terrain_runtime.py) == a90b0e67f95f3e7b55436565e3b35e44d08526b5 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_runtime.py
[[ $(git hash-object research/active_recovery/test_stage_b_contact.py) == 41247a55708f1eedc3605be974166dffb36c1eab ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/test_stage_b_contact.py
[[ $(git hash-object "$launcher") == $(git rev-parse HEAD:research/active_recovery/iarl_v1_humanup_m1_admission.sh) ]] || fail LAUNCHER_BLOB_MISMATCH
git rev-parse HEAD > "$work/source_head.txt"
[[ -f "$r2" && ! -L "$r2" ]] || fail "R2 archive missing: $r2"
[[ -f "$r3" && ! -L "$r3" ]] || fail "R3 archive missing: $r3"
[[ -f "$prior_r5" && ! -L "$prior_r5" ]] || fail "M1-R5 consumed archive missing: $prior_r5"
[[ -f "$prior_u0" && ! -L "$prior_u0" ]] || fail "Baseline Stage I env-mapping archive missing: $prior_u0 (set IARL_HUMANUP_M1_S1_ENV_BASE_ARCHIVE)"
[[ -f "$prior_dhs" && ! -L "$prior_dhs" ]] || fail "Prior Stage I HF-check archive missing: $prior_dhs (set IARL_HUMANUP_M1_S1_HF_PREV_ARCHIVE)"
[[ -d "$upstream" ]] || fail "HumanUP checkout missing: $upstream (set IARL_HUMANUP_CHECKOUT)"
python="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
[[ -x "$python" ]] || fail PINNED_INTERPRETER_MISSING
export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_LIBRARY_PATH PYTHONHOME PYTHONOPTIMIZE JAX_PLATFORM_NAME
export IARL_HUMANUP_M1_LAUNCHER_SHA256=$(sha256sum "$launcher" | cut -d' ' -f1)
mkdir "$work/tmp"; export TMPDIR="$work/tmp"
wall_limit=1800s
if [[ $mode == plan ]]; then
 args=(--humanup-m1-s1-hf2-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_u0" "$prior_dhs")
else
 slot="$storage/iarl_humanup_m1_s1_hf2_check_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf2-check "$r3" "$r2" "$upstream" "$prior_r5" "$prior_u0" "$prior_dhs" "$digest")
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
if [[ $mode == check ]]; then capture=1; fi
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
 grep -Eq '^IARL_HUMANUP_M1_S1_HF2_PLAN_SHA256=[0-9a-f]{64}$' "$work/runtime.log" || fail PLAN_RECEIPT_MISSING
 if [[ $mode == check ]]; then
   grep -Fxq "IARL_HUMANUP_M1_S1_HF2_PLAN_SHA256=$digest" "$work/runtime.log" || fail DIGEST_RECEIPT_MISMATCH
   [[ -f "$slot/complete.json" && -f "$slot/model.json" && -f "$slot/source_contract.json" && -f "$slot/hf_matched_diag_report.json" && -f "$slot/hf_matched_diag_traces.npz" && -f "$slot/env_map_report.json" && -f "$slot/env_map_first_episode.npz" && -f "$slot/env_map_witness_traces.npz" && -f "$slot/env_map_witness_index.json" ]] || fail CHECK_RECEIPT_MISSING
   model_sha=$(sha256sum "$slot/model.json" | cut -d' ' -f1)
   grep -Fxq "IARL_HUMANUP_M1_MODEL_RECEIPT_OK $model_sha" "$work/runtime.log" || fail MODEL_RECEIPT_BYTE_MISMATCH
 fi
fi
exit "$rc"
