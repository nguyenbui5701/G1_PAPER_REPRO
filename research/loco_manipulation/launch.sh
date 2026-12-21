#!/usr/bin/env bash
# Reusable LM launcher. This file is NOT a runtime authorization.
# Edit the run-specific configuration after a new Owner GO and source review.
set -euo pipefail

# --- Run-specific configuration (edit only with new authorization) ---
BRANCH=experiment/iarl-v1-loco-manipulation
PHASE=LM1-CONFIRM
RUN_STATE=GO                   # Owner GO: one confirmation only, 48000 controls/0 SGD
MODULE=research.loco_manipulation.runtime
HOST_SHA=91dad0f6e52d4f870de2865a67c6b0a586cc0707fcac873bcf35f2baf1803a98
SLOT_PREFIX=iarl_lm1_confirm_once_
RECEIPT_GLOB=iarl_lm1_host_*
# --- Stable Lab settings ---
BASE=/home/labrobot/nguyenbui/humanoid
STORAGE=/data/nguyenbui/iarl
PY="$BASE/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SLOT="$STORAGE/$SLOT_PREFIX$HOST_SHA"

fail() { printf 'STOP: %s\n' "$*" >&2; exit 1; }
usage() {
    printf '%s\n' "Usage: bash research/loco_manipulation/launch.sh [status|bundle|run <approved-full-HEAD>]"
    printf 'Phase: %s  Run state: %s\n' "$PHASE" "$RUN_STATE"
    printf '%s\n' 'status and bundle are read-only toward the slot. run requires separate Owner GO and an admitted runtime.'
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
    local archive
    archive="$(mktemp "$STORAGE/iarl_${PHASE,,}_native_XXXXXX.tar.gz")"
    if ! tar -czf "$archive" -C "$STORAGE" "$(basename -- "$SLOT")"; then
        rm -f -- "$archive"  # only the newly created failed archive
        fail 'Evidence archive failed.'
    fi
    printf 'LM_EVIDENCE=%s\n' "$archive"
}

run() {
    [[ "$RUN_STATE" = GO ]] || fail 'Runtime HOLD: obtain new Owner GO and reviewed source; no retry.'
    [[ $# = 1 && "$1" =~ ^[0-9a-f]{40}$ ]] || fail 'Pass the exact approved commit SHA.'
    local expected_head="$1" plan rc=0
    cd -- "$ROOT"
    [[ "$(git branch --show-current)" = "$BRANCH" ]] || fail 'Wrong worktree branch.'
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || fail 'Tracked source is dirty.'
    [[ "$(git rev-parse HEAD)" = "$expected_head" ]] || fail 'Wrong source HEAD; pull the approved commit first.'
    [[ ! -e "$SLOT" && ! -L "$SLOT" ]] || fail 'Slot consumed. Do not retry.'
    [[ -x "$PY" ]] || fail 'Pinned Lab Python not found.'
    shopt -s nullglob
    local -a matches=()
    local p digest
    for p in "$STORAGE"/$RECEIPT_GLOB/host_plan.json; do
        [[ -f "$p" ]] || continue
        digest="$(sha256sum -- "$p")"
        if [[ "${digest%% *}" = "$HOST_SHA" ]]; then
            matches+=("$p")
        fi
    done
    [[ ${#matches[@]} = 1 ]] || fail 'Cannot uniquely identify approved host receipt.'
    plan="${matches[0]}"
    # No nvidia-smi or idle/process admission here. The runtime supervisor
    # retains its device/VRAM/watchdog and exact source/receipt/slot gates.
    env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH \
        PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" -B -m "$MODULE" --run-confirm \
        --host-plan "$plan" --expected-head "$expected_head" || rc=$?
    if [[ -f "$SLOT/terminal.json" ]]; then
        status
        bundle
    fi
    return "$rc"
}

case "${1:-status}" in
    status) [[ $# -le 1 ]] || fail 'Unexpected arguments.'; status ;;
    bundle) [[ $# = 1 ]] || fail 'Unexpected arguments.'; bundle ;;
    run) shift; run "$@" ;;
    -h|--help|help) usage ;;
    *) usage >&2; exit 2 ;;
esac
