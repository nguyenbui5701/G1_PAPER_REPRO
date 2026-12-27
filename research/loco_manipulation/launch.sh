#!/usr/bin/env bash
# Reusable LM launcher. This file is NOT a runtime authorization.
# Edit the run-specific configuration after a new Owner GO and source review.
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0   # read-only admission checks must not refresh the Git index

# --- Run-specific configuration (edit only with new authorization) ---
BRANCH=experiment/iarl-v1-loco-manipulation
PHASE=LM2-A-V51-STAGE2-PPO
EVIDENCE_PHASE=LM2-A-V51-STAGE2-PPO
RUN_STATE=GO                   # explicit Owner GO; conditional native preflight
MODULE=research.loco_manipulation.lm2_a_v42_d0
HOST_SHA=d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731
SLOT_PREFIX=iarl_lm2-a_v51_stage2_once_
RECEIPT_GLOB=iarl_lm2_host_*
# --- Stable Lab settings ---
BASE=/home/labrobot/nguyenbui/humanoid
STORAGE=/data/nguyenbui/iarl
PY="$BASE/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SLOT="$STORAGE/$SLOT_PREFIX$HOST_SHA"

fail() { printf 'STOP: %s\n' "$*" >&2; exit 1; }
usage() {
    printf '%s\n' "Usage: bash research/loco_manipulation/launch.sh [status|bundle|plan <approved-full-HEAD>|run <approved-full-HEAD>]"
    printf 'Phase: %s  Run state: %s\n' "$PHASE" "$RUN_STATE"
    printf '%s\n' 'V5.1 STAGE2: one-use preflight (0 SGD), PPO from V50_80 (100 rollouts, 2400 max Adam), 128-pair screen, BEST/FINAL matched evaluation. Manual GPU scheduling.'
}

status() {
    printf 'PHASE=%s\nRUN_STATE=%s\nLM_SLOT=%s\n' "$PHASE" "$RUN_STATE" "$SLOT"
    if [[ -f "$SLOT/terminal.json" ]]; then
        cat -- "$SLOT/terminal.json"
    elif [[ -e "$SLOT" || -L "$SLOT" ]]; then
        printf '%s\n' 'Slot exists without terminal receipt; do not reopen it.'
    else
        printf '%s\n' 'Slot not found.'
    fi
}

bundle() {
    [[ -d "$SLOT" && ! -L "$SLOT" && -f "$SLOT/terminal.json" ]] ||
        fail 'No completed terminal receipt to archive; slot is never reopened.'
    local archive p
    local -a outer=()
    shopt -s nullglob
    for p in "$STORAGE"/iarl_${EVIDENCE_PHASE,,}_outer_"${HOST_SHA}"_*.log*; do
        if [[ -f "$p" && ! -L "$p" ]]; then outer+=("$(basename -- "$p")"); fi
    done
    archive="$(mktemp "$STORAGE/iarl_${EVIDENCE_PHASE,,}_native_XXXXXX.tar.gz")"
    if ! tar -czf "$archive" -C "$STORAGE" "$(basename -- "$SLOT")" "${outer[@]}"; then
        rm -f -- "$archive"  # only the newly created failed archive
        fail 'Evidence archive failed.'
    fi
    printf 'LM_EVIDENCE=%s\n' "$archive"
}

check_head() {
    [[ $# = 1 && "$1" =~ ^[0-9a-f]{40}$ ]] || fail 'Pass the exact approved commit SHA.'
    cd -- "$ROOT"
    [[ "$(git branch --show-current)" = "$BRANCH" ]] || fail 'Wrong worktree branch.'
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || fail 'Tracked source is dirty.'
    [[ "$(git rev-parse HEAD)" = "$1" ]] || fail 'Wrong source HEAD; pull the approved commit first.'
    [[ -x "$PY" ]] || fail 'Pinned Lab Python not found.'
}
find_receipt() {
    shopt -s nullglob
    local -a matches=()
    local p digest
    for p in "$STORAGE"/$RECEIPT_GLOB/host_plan.json; do
        [[ -f "$p" ]] || continue
        digest="$(sha256sum -- "$p")"
        if [[ "${digest%% *}" = "$HOST_SHA" ]]; then matches+=("$p"); fi
    done
    [[ ${#matches[@]} = 1 ]] || fail 'Cannot uniquely identify approved LM2 host receipt.'
    printf '%s\n' "${matches[0]}"
}
plan() {
    check_head "$@"
    local receipt
    receipt="$(find_receipt)"
    env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH \
        PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" -B -m "$MODULE" --phase stage2_v51 --plan --host-plan "$receipt" --expected-head "$1"
}

run() {
    [[ "$RUN_STATE" == GO ]] || fail 'Native HOLD.'
    check_head "$@"
    [[ ! -e "$SLOT" && ! -L "$SLOT" ]] || fail 'Slot consumed; never reopen.'
    local receipt
    receipt="$(find_receipt)"
    env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH \
        PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" -B -m "$MODULE" --phase stage2_v51 --run-training --host-plan "$receipt" --expected-head "$1"
}

# Unique outer capture; no reused/truncated logs. A failed admission may
# leave a log, but never reopens a claimed simulation slot.
captured_run() {
    [[ "$RUN_STATE" == GO ]] || fail 'Native HOLD.'
    local outer digest bytes
    local -a codes
    outer="$(mktemp "$STORAGE/iarl_${PHASE,,}_outer_${HOST_SHA}_XXXXXX.log")"
    printf 'LM_OUTER_LOG=%s\n' "$outer"
    set +e
    (set -euo pipefail; run "$@") 2>&1 | (ulimit -f 16384; tee -a -- "$outer")
    codes=("${PIPESTATUS[@]}")
    set -e
    digest="$(sha256sum -- "$outer")"
    bytes="$(wc -c < "$outer")"
    (set -o noclobber; printf '{"producer_rc":%d,"tee_rc":%d,"bytes":%d,"sha256":"%s"}\n' \
         "${codes[0]}" "${codes[1]}" "$bytes" "${digest%% *}" > "$outer.receipt.json")
    printf 'LM_OUTER_RECEIPT=%s\n' "$outer.receipt.json"
    [[ "${codes[0]}" = 0 && "${codes[1]}" = 0 ]] || fail "Producer or outer capture failed."
}

case "${1:-status}" in
    status) [[ $# -le 1 ]] || fail 'Unexpected arguments.'; status ;;
    bundle) [[ $# = 1 ]] || fail 'Unexpected arguments.'; bundle ;;
    plan) shift; plan "$@" ;;
    run) shift; captured_run "$@" ;;
    -h|--help|help) usage ;;
    *) usage >&2; exit 2 ;;
esac
