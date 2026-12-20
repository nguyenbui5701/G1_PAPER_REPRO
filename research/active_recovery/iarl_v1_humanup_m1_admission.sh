#!/usr/bin/env bash
# P1 — HumanUP Recovery Teacher PPO / Stage I Motion Discovery ("P1 Stage I PPO — admitted HF5"):
# Owner GO: admitted HF5 environment (hf5_self_margin, 52fe7736..., archive 65OqyM9f) -> bounded U8-max PPO.
#   --run-plan    : STRICTLY ZERO-NATIVE / ZERO-GPU / ZERO-OPTIMIZER dry plan & fresh PPO digest.
#   --run SHA256  : Authorized U8-max continuous PPO (8,192 envs x 32 ctrls x 8 = 2,097,152 transitions;
#                   160 PPO + 20 hist = 180 Adam, rma_counter 0->9, durable U2/U4/U8 checkpoints,
#                   prospective per-event monitor, independent 68-episode direct-Gaussian eval; cap 7200s).
#   --plan / --check SHA256 : Preserved historical HF5 final check route (cap 1800s; no re-run required).
set -Eeuo pipefail
umask 077
if [[ $# == 1 && $1 == --plan ]]; then mode=plan; digest=""
elif [[ $# == 2 && $1 == --check && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=check; digest="$2"
elif [[ $# == 1 && $1 == --run-plan ]]; then mode=run-plan; digest=""
elif [[ $# == 2 && $1 == --run && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=run; digest="$2"
else echo "Usage: $0 --run-plan | --run SHA256 | --plan | --check SHA256" >&2; exit 64; fi
base="$HOME/nguyenbui/humanoid"
root="${IARL_REPO:-$base/G1_PAPER_REPRO}"
storage=/data/nguyenbui/iarl
parent=31e605bd4407759f130ddd2111a33ebe2164306d
r2="${IARL_HUMANUP_R2_ARCHIVE:-$storage/iarl_humanup_r2_check_k4wQAW8L.tar.gz}"
if [[ ! -f "$r2" && -z ${IARL_HUMANUP_R2_ARCHIVE:-} ]]; then r2="$HOME/Downloads/iarl_humanup_r2_check_k4wQAW8L.tar.gz"; fi
r3="${IARL_HUMANUP_R3_ARCHIVE:-$storage/iarl_humanup_r3_check_QPqZ4vjh.tar.gz}"
if [[ ! -f "$r3" && -z ${IARL_HUMANUP_R3_ARCHIVE:-} ]]; then r3="$HOME/Downloads/iarl_humanup_r3_check_QPqZ4vjh.tar.gz"; fi
prior_r5="${IARL_HUMANUP_M1_R5_ARCHIVE:-$storage/iarl_humanup_m1_r5_check_wGNYiZpY.tar.gz}"
if [[ ! -f "$prior_r5" && -z ${IARL_HUMANUP_M1_R5_ARCHIVE:-} ]]; then prior_r5="$HOME/Downloads/iarl_humanup_m1_r5_check_wGNYiZpY.tar.gz"; fi
prior_hf5_p1="${IARL_HUMANUP_M1_S1_HF5_P1_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf5_check_sBcC0Kvu.tar.gz}"
if [[ ! -f "$prior_hf5_p1" && -z ${IARL_HUMANUP_M1_S1_HF5_P1_ARCHIVE:-} ]]; then prior_hf5_p1="$HOME/Downloads/iarl_humanup_m1_s1_hf5_check_sBcC0Kvu.tar.gz"; fi
prior_hf5_p2="${IARL_HUMANUP_M1_S1_HF5_P2_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf5_p2_check_Dhe6FtpD.tar.gz}"
if [[ ! -f "$prior_hf5_p2" && -z ${IARL_HUMANUP_M1_S1_HF5_P2_ARCHIVE:-} ]]; then prior_hf5_p2="$HOME/Downloads/iarl_humanup_m1_s1_hf5_p2_check_Dhe6FtpD.tar.gz"; fi
prior_hf5_final="${IARL_HUMANUP_M1_S1_HF5_FINAL_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf5_final_check_65OqyM9f.tar.gz}"
if [[ ! -f "$prior_hf5_final" && -z ${IARL_HUMANUP_M1_S1_HF5_FINAL_ARCHIVE:-} ]]; then prior_hf5_final="$HOME/Downloads/iarl_humanup_m1_s1_hf5_final_check_65OqyM9f.tar.gz"; fi
upstream="${IARL_HUMANUP_CHECKOUT:-$base/HumanUP}"
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$base/humanup" ]]; then upstream="$base/humanup"; fi
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$storage/HumanUP_7516e0f" ]]; then upstream="$storage/HumanUP_7516e0f"; fi
launcher=$(realpath "$0")
[[ -d "$storage" && -w "$storage" ]] || { echo TECHNICAL_STOP: STORAGE; exit 1; }
if [[ $mode == run-plan || $mode == run ]]; then
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_ppo_${mode}_XXXXXXXX")
else
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_final_${mode}_XXXXXXXX")
fi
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
[[ $(git hash-object docs/research_rules/ACTIVE_EXPERIMENT.md) == bbe8a818a9b7c0ab2db2e6ca4b88564df676040b ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/ACTIVE_EXPERIMENT.md
[[ $(git hash-object docs/research_rules/CHANGELOG.md) == 402de40641492d8a072fcc31b90a019dcd4b2269 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CHANGELOG.md
[[ $(git hash-object docs/research_rules/CURRENT_STATE.md) == a937eb20d4b0136484ea733b80094a475943906e ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CURRENT_STATE.md
[[ $(git hash-object docs/research_rules/EVIDENCE_INDEX.md) == 13e15627d980a9f2a6863e3c61f9ca413b1d18dc ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/EVIDENCE_INDEX.md
[[ $(git hash-object docs/research_rules/TASK_LEDGER.md) == 3b57e280c27fcf7dc665899beb99cb4a772ecf67 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/TASK_LEDGER.md
[[ $(git hash-object research/active_recovery/stage_b_contact.py) == 9d8398d771deb4dbd1742b71a9b434b238171639 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/stage_b_contact.py
[[ $(git hash-object research/active_recovery/terrain_recovery.py) == 64092e0e2dfd7cfb594907dae0b4254fe1821f97 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_recovery.py
[[ $(git hash-object research/active_recovery/terrain_runtime.py) == 09d85fa74f36216cc6b096bef99eaa33718d2f64 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_runtime.py
[[ $(git hash-object research/active_recovery/test_stage_b_contact.py) == b8bcbb057dd6eaf32e058c19fbaa9f767efa5e06 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/test_stage_b_contact.py
[[ $(git hash-object "$launcher") == $(git rev-parse HEAD:research/active_recovery/iarl_v1_humanup_m1_admission.sh) ]] || fail LAUNCHER_BLOB_MISMATCH
git rev-parse HEAD > "$work/source_head.txt"
[[ -f "$r2" && ! -L "$r2" ]] || fail "R2 archive missing: $r2"
[[ -f "$r3" && ! -L "$r3" ]] || fail "R3 archive missing: $r3"
[[ -f "$prior_r5" && ! -L "$prior_r5" ]] || fail "M1-R5 consumed archive missing: $prior_r5"
[[ -f "$prior_hf5_p1" && ! -L "$prior_hf5_p1" ]] || fail "Prior Stage I HF5 Phase 1 archive missing: $prior_hf5_p1 (set IARL_HUMANUP_M1_S1_HF5_P1_ARCHIVE)"
[[ -f "$prior_hf5_p2" && ! -L "$prior_hf5_p2" ]] || fail "Prior Stage I HF5 Phase 2 population archive missing: $prior_hf5_p2 (set IARL_HUMANUP_M1_S1_HF5_P2_ARCHIVE)"
if [[ $mode == run-plan || $mode == run ]]; then
  [[ -f "$prior_hf5_final" && ! -L "$prior_hf5_final" ]] || fail "Admitted Stage I HF5 final check archive missing: $prior_hf5_final (set IARL_HUMANUP_M1_S1_HF5_FINAL_ARCHIVE)"
fi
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
 args=(--humanup-m1-s1-hf5-final-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2")
elif [[ $mode == check ]]; then
 slot="$storage/iarl_humanup_m1_s1_hf5_final_check_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf5-final-check "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$digest")
elif [[ $mode == run-plan ]]; then
 args=(--humanup-m1-s1-hf5-run-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final")
else
 wall_limit=7200s
 slot="$storage/iarl_humanup_m1_s1_hf5_ppo_run_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf5-run "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$digest")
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
 if [[ $mode == plan ]]; then
   grep -Eq '^IARL_HUMANUP_M1_S1_HF5_PLAN_SHA256=[0-9a-f]{64}$' "$work/runtime.log" || fail PLAN_RECEIPT_MISSING
   grep -Fxq 'IARL_HUMANUP_M1_HF5_PLAN_ZERO_NATIVE=1' "$work/runtime.log" || fail PLAN_ZERO_NATIVE_MISSING
 elif [[ $mode == check ]]; then
   grep -q '^IARL_HUMANUP_M1_NATIVE_IMPORT_OK ' "$work/runtime.log" || fail GPU_IMPORT_RECEIPT_MISSING
   grep -Eq '^IARL_HUMANUP_M1_MODEL_RECEIPT_OK [0-9a-f]{64}$' "$work/runtime.log" || fail MODEL_RECEIPT_PREFLIGHT_MISSING
   grep -Fxq "IARL_HUMANUP_M1_S1_HF5_PLAN_SHA256=$digest" "$work/runtime.log" || fail DIGEST_RECEIPT_MISMATCH
   [[ -f "$slot/complete.json" && -f "$slot/model.json" && -f "$slot/parent_f_model.json" && -f "$slot/model_diff_vs_f.json" && -f "$slot/source_contract.json" && -f "$slot/control_treatment.json" && -f "$slot/hf5_check_report.json" && -f "$slot/hf5_population_traces.npz" && -f "$slot/teacher_reset_bank.npz" ]] || fail CHECK_RECEIPT_MISSING
   model_sha=$(sha256sum "$slot/model.json" | cut -d' ' -f1)
   grep -Fxq "IARL_HUMANUP_M1_MODEL_RECEIPT_OK $model_sha" "$work/runtime.log" || fail MODEL_RECEIPT_BYTE_MISMATCH
 elif [[ $mode == run-plan ]]; then
   grep -Eq '^IARL_HUMANUP_M1_RUN_SHA256=[0-9a-f]{64}$' "$work/runtime.log" || fail RUN_PLAN_RECEIPT_MISSING
   grep -Fxq 'IARL_HUMANUP_M1_HF5_RUN_PLAN_ZERO_NATIVE=1' "$work/runtime.log" || fail RUN_PLAN_ZERO_NATIVE_MISSING
 else
   grep -q '^IARL_HUMANUP_M1_NATIVE_IMPORT_OK ' "$work/runtime.log" || fail GPU_IMPORT_RECEIPT_MISSING
   grep -Eq '^IARL_HUMANUP_M1_MODEL_RECEIPT_OK [0-9a-f]{64}$' "$work/runtime.log" || fail MODEL_RECEIPT_PREFLIGHT_MISSING
   grep -Fxq "IARL_HUMANUP_M1_RUN_SHA256=$digest" "$work/runtime.log" || fail RUN_DIGEST_RECEIPT_MISMATCH
   grep -Eq '^IARL_HUMANUP_M1_STATUS=' "$work/runtime.log" || fail RUN_STATUS_MISSING
   [[ -f "$slot/plan.json" && -f "$slot/complete.json" && -f "$slot/model.json" && -f "$slot/parent_f_model.json" && -f "$slot/model_diff_vs_f.json" && -f "$slot/source_contract.json" && -f "$slot/control_treatment.json" && -f "$slot/training_metrics.json" && -f "$slot/teacher_reset_bank.npz" ]] || fail RUN_RECEIPT_MISSING
   model_sha=$(sha256sum "$slot/model.json" | cut -d' ' -f1)
   grep -Fxq "IARL_HUMANUP_M1_MODEL_RECEIPT_OK $model_sha" "$work/runtime.log" || fail MODEL_RECEIPT_BYTE_MISMATCH
   emitted_status=$(grep -E '^IARL_HUMANUP_M1_STATUS=' "$work/runtime.log" | tail -n 1 | cut -d'=' -f2-)
   complete_status=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$slot/complete.json") || fail COMPLETE_STATUS_PARSE_FAILED
   [[ -n "$emitted_status" && "$emitted_status" == "$complete_status" ]] || fail COMPLETE_STATUS_MISMATCH
   if [[ "$emitted_status" == RUN_COMPLETE_REVIEW_SCIENCE || "$emitted_status" == HOLD_EVAL_TECHNICAL ]]; then
     [[ -f "$slot/eval_report.json" && -f "$slot/eval_trajectories.npz" && -f "$slot/cp_u2_0064_524288.npz" && -f "$slot/cp_u2_0064_524288_collector.npz" && -f "$slot/cp_u2_receipt.json" && -f "$slot/cp_u4_0128_1048576.npz" && -f "$slot/cp_u4_0128_1048576_collector.npz" && -f "$slot/cp_u4_receipt.json" && -f "$slot/cp_u8_0256_2097152.npz" && -f "$slot/collector_state_resume.npz" && -f "$slot/cp_u8_receipt.json" ]] || fail RUN_COMPLETE_ARTIFACT_MISSING
   fi
 fi
fi
exit "$rc"
