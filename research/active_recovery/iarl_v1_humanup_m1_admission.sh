#!/usr/bin/env bash
# P1 — HumanUP Recovery Teacher PPO / Stage I Motion Discovery ("P1 Stage I PPO — admitted HF5"):
# Owner GO: admitted HF5 environment (hf5_self_margin, 52fe7736..., archive 65OqyM9f) -> bounded U8-max PPO.
#   --resume-plan        : STRICTLY ZERO-NATIVE / ZERO-GPU / ZERO-OPTIMIZER dry plan & fresh U5..U8 resume digest
#                          (bound to authenticated U4 pair from iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz).
#   --resume-run SHA256  : Authorized U5..U8 continuation from authenticated U4 pair (global u=4..7; up to 1,048,576
#                          new transitions, 80 new PPO Adam, 0 new hist, RMA 5->9, paired U6/U8 CPs, lossless obs
#                          boundary save, pre-reset Cat A witness capture, 68-episode direct-Gaussian eval; cap 7200s).
#   --extend-plan        : zero-native continuation plan, reviewed U240-B endpoint, max 16 unrolls/block; U129+ exact reviewed U128 reward transition.
#   --extend-check SHA256: historical mapping checks; U176 frozen diagnostic consumed; no repeat.
#   --extend-run SHA256  : exact fresh block digest; U33 requires frozen check receipt, never auto-extends.
#   --run-plan           : STRICTLY ZERO-NATIVE / ZERO-GPU / ZERO-OPTIMIZER dry plan & fresh U1..U8 PPO digest.
#   --run SHA256         : Authorized fresh U8-max continuous PPO (8,192 envs x 32 ctrls x 8 = 2,097,152 transitions;
#                          160 PPO + 20 hist = 180 Adam, rma_counter 0->9, durable U2/U4/U8 checkpoints; cap 7200s).
#   --plan / --check SHA256 : Preserved historical HF5 final check route (cap 1800s; no re-run required).
set -Eeuo pipefail
umask 077
if [[ $# == 1 && $1 == --plan ]]; then mode=plan; digest=""
elif [[ $# == 2 && $1 == --check && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=check; digest="$2"
elif [[ $# == 1 && $1 == --run-plan ]]; then mode=run-plan; digest=""
elif [[ $# == 2 && $1 == --run && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=run; digest="$2"
elif [[ $# == 1 && $1 == --resume-plan ]]; then mode=resume-plan; digest=""
elif [[ $# == 2 && $1 == --resume-run && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=resume-run; digest="$2"
elif [[ $# == 1 && $1 == --extend-plan ]]; then mode=extend-plan; digest=""
elif [[ $# == 2 && $1 == --extend-check && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=extend-check; digest="$2"
elif [[ $# == 2 && $1 == --extend-run && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=extend-run; digest="$2"
elif [[ $# == 1 && $1 == --hm1-plan ]]; then mode=hm1-plan; digest=""
elif [[ $# == 2 && $1 == --hm1-eval && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=hm1-eval; digest="$2"
elif [[ $# == 1 && $1 == --hm2-plan ]]; then mode=handoff-plan; digest=""; hm2=1
elif [[ $# == 2 && $1 == --hm2-eval && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=handoff-eval; digest="$2"; hm2=1
elif [[ $# == 1 && $1 == --hm3-plan ]]; then mode=handoff-plan; digest=""; hm2=1; hm3=1
elif [[ $# == 2 && $1 == --hm3-eval && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=handoff-eval; digest="$2"; hm2=1; hm3=1
elif [[ $# == 1 && $1 == --handoff-plan ]]; then mode=handoff-plan; digest=""
elif [[ $# == 2 && $1 == --handoff-eval && $2 =~ ^[0-9a-f]{64}$ ]]; then mode=handoff-eval; digest="$2"
else echo "Usage: $0 --hm3-plan | --hm3-eval SHA256 | --hm2-plan | --hm2-eval SHA256 | --hm1-plan | --hm1-eval SHA256 | --handoff-plan | --handoff-eval SHA256 | --extend-plan | --extend-check SHA256 | --extend-run SHA256 | --resume-plan | --resume-run SHA256 | --run-plan | --run SHA256 | --plan | --check SHA256" >&2; exit 64; fi
base="$HOME/nguyenbui/humanoid"
root="${IARL_REPO:-$base/G1_PAPER_REPRO}"
hm1=0
if [[ $mode == hm1-plan || $mode == hm1-eval ]]; then
 hm1=1
 root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
 export IARL_HUMANUP_M1_S2_RECENTER=5
fi
# HM2: the P2 benchmark with the arm-command walker, always run from the worktree that holds this script.
if [[ ${hm2:-0} == 1 ]]; then
 root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
 export IARL_HUMANUP_M1_S2_RECENTER=7
 if [[ ${hm3:-0} == 1 ]]; then export IARL_HUMANUP_M1_S2_RECENTER=8; fi   # HM3: P2-v12, squat on command
fi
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
resume_arc="${IARL_HUMANUP_M1_HF5_RESUME_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz}"
if [[ ! -f "$resume_arc" && -z ${IARL_HUMANUP_M1_HF5_RESUME_ARCHIVE:-} ]]; then resume_arc="$HOME/Downloads/iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz"; fi
extend_arc="${IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf5_ppo_resume_0mVntVng.tar.gz}"
if [[ ! -f "$extend_arc" && -z ${IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE:-} ]]; then extend_arc="$HOME/Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_0mVntVng.tar.gz"; fi
extend_sha="${IARL_HUMANUP_M1_HF5_EXTEND_SHA256:-}"
if [[ -z "$extend_sha" ]]; then
  if [[ -z ${IARL_HUMANUP_M1_HF5_EXTEND_ARCHIVE:-} || "${extend_arc##*/}" == "iarl_humanup_m1_s1_hf5_ppo_resume_0mVntVng.tar.gz" ]]; then
    extend_sha=3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6
  elif [[ "${extend_arc##*/}" == "iarl_humanup_m1_s1_hf5_ppo_resume_cc3UB786.tar.gz" ]]; then
    extend_sha=e513d01e532ee7c1c88bb2d20d781a930ba838ed0f748da3a945d1d496077990
  elif [[ "${extend_arc##*/}" == "iarl_humanup_m1_s1_hf5_ppo_resume_c77UEzNP.tar.gz" ]]; then
    extend_sha=5f38e7e2a6b7801d399a6adb3493507b4286f4d648ded446e5ae1186d3a83302
  elif [[ "${extend_arc##*/}" == "iarl_humanup_m1_s1_hf5_ppo_resume_aSCfwbxK.tar.gz" ]]; then
    extend_sha=5e8d363b60f363289f2f772faaada793db27c4c88d3aa24776d73b59a2fc2b19
  fi
fi
handoff_arc="${IARL_HUMANUP_M1_S2_HANDOFF_ARCHIVE:-$storage/iarl_humanup_m1_s1_hf5_ppo_resume_0mVntVng.tar.gz}"
if [[ ! -f "$handoff_arc" && -z ${IARL_HUMANUP_M1_S2_HANDOFF_ARCHIVE:-} ]]; then handoff_arc="$HOME/Downloads/iarl_humanup_m1_s1_hf5_ppo_resume_0mVntVng.tar.gz"; fi
handoff_sha="${IARL_HUMANUP_M1_S2_HANDOFF_SHA256:-3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6}"
upstream="${IARL_HUMANUP_CHECKOUT:-$base/HumanUP}"
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$base/humanup" ]]; then upstream="$base/humanup"; fi
if [[ ! -d "$upstream" && -z ${IARL_HUMANUP_CHECKOUT:-} && -d "$storage/HumanUP_7516e0f" ]]; then upstream="$storage/HumanUP_7516e0f"; fi
launcher=$(realpath "$0")
[[ -d "$storage" && -w "$storage" ]] || { echo TECHNICAL_STOP: STORAGE; exit 1; }
if [[ $hm1 == 1 ]]; then
  work=$(mktemp -d "$storage/iarl_homie_${mode}_XXXXXXXX")
elif [[ $mode == run-plan || $mode == run ]]; then
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_ppo_${mode}_XXXXXXXX")
elif [[ $mode == resume-plan || $mode == extend-plan ]]; then
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_ppo_resume-plan_XXXXXXXX")
elif [[ $mode == extend-check ]]; then
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_mapping_check_XXXXXXXX")
elif [[ $mode == resume-run || $mode == extend-run ]]; then
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_ppo_resume_XXXXXXXX")
elif [[ $mode == handoff-plan || $mode == handoff-eval ]]; then
  work=$(mktemp -d "$storage/iarl_humanup_m1_s2_loco_${mode}_XXXXXXXX")
else
  work=$(mktemp -d "$storage/iarl_humanup_m1_s1_hf5_final_${mode}_XXXXXXXX")
fi
capture=0; slot=""; worker=""; reader=""; python=""
finish(){
 local rc=$?; trap - EXIT HUP INT TERM; set +e
 if [[ -n "$worker" ]] && kill -0 "$worker" 2>/dev/null; then
   kill -TERM -- "-$worker" 2>/dev/null; sleep 2; kill -KILL -- "-$worker" 2>/dev/null; wait "$worker" 2>/dev/null
 fi
 if [[ -n "$reader" ]]; then kill "$reader" 2>/dev/null; wait "$reader" 2>/dev/null; fi
 printf 'EXIT_CODE=%s\nMODE=%s\nDIGEST=%s\n' "$rc" "$mode" "$digest" > "$work/status.txt"
 local free_pkg min_pkg_free=67108864
 if [[ $capture == 1 && -d "$slot" && ! -L "$slot" ]]; then min_pkg_free=4294967296; fi
 free_pkg=$(df -PB1 "$storage" | awk 'END{print $4}') || free_pkg=0
 [[ $free_pkg =~ ^[0-9]+$ ]] && (( free_pkg >= min_pkg_free )) || { echo ARCHIVE_FREE_DISK_LOW >&2; exit 1; }
 local paths=("${work##*/}")
 if [[ $capture == 1 && -d "$slot" && ! -L "$slot" ]]; then paths+=("${slot##*/}"); fi
 local make_review=0
 if [[ ($mode == run || $mode == resume-run || $mode == extend-run || ($mode == extend-check && $extend_sha == d260a75a781f2ac08b62bf5f3acd4d85cefadeeeb1ef7a3b7f6edb17cf67e6a0)) && $capture == 1 && -d "$slot" && ! -L "$slot" && -x "$python" ]]; then
   make_review=1
   "$python" -c '
import fnmatch, hashlib, json, os, sys
from pathlib import Path
storage, work_name, slot_name, full_arc, rev_arc = sys.argv[1:6]
excl_pats = ("cp_*.npz", "collector_state_*.npz", "hold_committed_*.npz")
entries = []
for root_name in (work_name, slot_name):
    rdir = Path(storage) / root_name
    for p in sorted(rdir.rglob("*")):
        rel = p.relative_to(Path(storage)).as_posix()
        if rel == work_name + "/tmp" or rel.startswith(work_name + "/tmp/"):
            continue
        if p.is_symlink() or not p.is_file():
            continue
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        is_excl = (root_name == slot_name and any(fnmatch.fnmatch(p.name, pat) for pat in excl_pats))
        entries.append(dict(
            path=rel, bytes=len(data), sha256=sha,
            included_in_review_archive=(not is_excl),
            exclusion_reason=("heavy_checkpoint_or_collector_npz_retained_in_full_archive" if is_excl else None)))
manifest = dict(
    schema="IARL_HUMANUP_M1_STAGE1_HF5_REVIEW_MANIFEST_1",
    full_archive_path=full_arc,
    review_archive_path=(None if "mapping_check" in work_name else rev_arc),
    review_archive_usage_warning=("FROZEN_DIAGNOSTIC_NOT_FOR_RESUME" if "mapping_check" in work_name else "NOT_FOR_RESUME_MISSING_FULL_CHECKPOINT_PAIR"),
    excluded_patterns=list(excl_pats),
    included_count=sum(1 for e in entries if e["included_in_review_archive"]),
    excluded_count=sum(1 for e in entries if not e["included_in_review_archive"]),
    included_bytes_uncompressed=sum(e["bytes"] for e in entries if e["included_in_review_archive"]),
    excluded_bytes_uncompressed=sum(e["bytes"] for e in entries if not e["included_in_review_archive"]),
    members=entries)
(Path(storage) / work_name / "review_manifest.json").write_text(
    json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
' "$storage" "${work##*/}" "${slot##*/}" "$work.tar.gz" "$work.review.tar.gz" || { echo REVIEW_MANIFEST_FAILED >&2; exit 1; }
 fi
 if [[ $mode == extend-check && $extend_sha == d260a75a781f2ac08b62bf5f3acd4d85cefadeeeb1ef7a3b7f6edb17cf67e6a0 ]]; then make_review=0; fi
 tar --exclude="${work##*/}/tmp" -C "$storage" -czf "$work.tar.gz" -- "${paths[@]}" &&
 gzip -t "$work.tar.gz" && sha256sum "$work.tar.gz" || { echo ARCHIVE_PACK_FAILED >&2; exit 1; }
 printf 'HUMANUP_M1_RESULT_ARCHIVE=%s.tar.gz\n' "$work"
 if [[ $make_review == 1 ]]; then
   tar --exclude="${work##*/}/tmp" \
       --exclude="${slot##*/}/cp_*.npz" \
       --exclude="${slot##*/}/collector_state_*.npz" \
       --exclude="${slot##*/}/hold_committed_*.npz" \
       -C "$storage" -czf "$work.review.tar.gz" -- "${paths[@]}" &&
   gzip -t "$work.review.tar.gz" && sha256sum "$work.review.tar.gz" || { echo REVIEW_ARCHIVE_PACK_FAILED >&2; exit 1; }
   printf 'HUMANUP_M1_REVIEW_ARCHIVE=%s.review.tar.gz\n' "$work"
 fi
 exit "$rc"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
fail(){ echo "TECHNICAL_STOP: $*" | tee -a "$work/preflight.log" >&2; exit 1; }
cd "$root" || fail WRONG_REPO
if [[ $hm1 == 1 || ${hm2:-0} == 1 ]]; then
 [[ $(git symbolic-ref --short HEAD) == experiment/iarl-v1-homie ]] || fail WRONG_BRANCH
 git merge-base --is-ancestor 083140f147288f980fe506b5c42f2208c79c0eca HEAD || fail WRONG_HOMIE_ANCESTOR
 [[ -z $(git status --porcelain --untracked-files=no) ]] || fail DIRTY_TRACKED_TREE
 # Keep all inherited executable modules outside the reviewed opt-in surface identical.
 while IFS= read -r f; do
   case "$f" in
     AGENTS.md|docs/research_rules/*.md|research/active_recovery/lateral_push.py|research/active_recovery/lateral_push.sh|research/active_recovery/test_lateral_push.py|research/active_recovery/stage_b_contact.py|research/active_recovery/terrain_runtime.py|research/active_recovery/test_stage_b_contact.py|research/active_recovery/iarl_v1_humanup_m1_admission.sh|research/active_recovery/upper_body.py|research/active_recovery/upper_body.sh|research/active_recovery/test_upper_body.py|research/active_recovery/height.py|research/active_recovery/height.sh|research/active_recovery/test_height.py) ;;
     *) fail "HM1_UNREVIEWED_DIFF:$f";;
   esac
 done < <(git diff --name-only 083140f147288f980fe506b5c42f2208c79c0eca HEAD)
 [[ $(git hash-object research/active_recovery/terrain_recovery.py) == 64092e0e2dfd7cfb594907dae0b4254fe1821f97 ]] || fail HM1_RECOVERY_DRIFT
else
[[ $(git symbolic-ref --short HEAD) == experiment/iarl-v1-recovery ]] || fail WRONG_BRANCH
git merge-base --is-ancestor "$parent" HEAD || fail WRONG_M1_ANCESTOR
[[ -z $(git status --porcelain --untracked-files=no) ]] || fail DIRTY_TRACKED_TREE
# Exact declaration and payload hashes inserted after source/tests/docs are frozen.
[[ $(git diff --name-only "$parent" HEAD -- . ':(exclude)research/active_recovery/lateral_push.*' ':(exclude)research/active_recovery/test_lateral_push.py' ':(exclude)research/active_recovery/getup.*' ':(exclude)research/active_recovery/test_getup.py' | LC_ALL=C sort) == 'docs/research_rules/ACTIVE_EXPERIMENT.md
docs/research_rules/CHANGELOG.md
docs/research_rules/CURRENT_STATE.md
docs/research_rules/EVIDENCE_INDEX.md
docs/research_rules/TASK_LEDGER.md
research/active_recovery/iarl_v1_humanup_m1_admission.sh
research/active_recovery/stage_b_contact.py
research/active_recovery/terrain_runtime.py
research/active_recovery/test_stage_b_contact.py' ]] || fail UNREVIEWED_DIFF
[[ $(git hash-object docs/research_rules/ACTIVE_EXPERIMENT.md) == 7f61e5b918fee146e99ab81188422a611d4957e3 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/ACTIVE_EXPERIMENT.md
[[ $(git hash-object docs/research_rules/CHANGELOG.md) == 84311543c60bd5ec2c67c293090c8ec813971f47 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CHANGELOG.md
[[ $(git hash-object docs/research_rules/CURRENT_STATE.md) == a437d99530c94259cf99648334f7d8b0a0484575 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/CURRENT_STATE.md
[[ $(git hash-object docs/research_rules/EVIDENCE_INDEX.md) == f22734f8c2782cdc3ee0ee9e4121e6d3877a02d1 ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/EVIDENCE_INDEX.md
[[ $(git hash-object docs/research_rules/TASK_LEDGER.md) == 2fb61c339678bfab6ced201c9d6956271739fc5f ]] || fail SOURCE_BLOB_MISMATCH:docs/research_rules/TASK_LEDGER.md
[[ $(git hash-object research/active_recovery/stage_b_contact.py) == e96a74bba94c6601e6c24b0ee126be41eafdb046 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/stage_b_contact.py
[[ $(git hash-object research/active_recovery/terrain_recovery.py) == 64092e0e2dfd7cfb594907dae0b4254fe1821f97 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_recovery.py
[[ $(git hash-object research/active_recovery/terrain_runtime.py) == 5b241b692de92ac85651295be131a040948314ea ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/terrain_runtime.py
[[ $(git hash-object research/active_recovery/test_stage_b_contact.py) == 5a9589220c944073660e0ab04cdbfc4aada91594 ]] || fail SOURCE_BLOB_MISMATCH:research/active_recovery/test_stage_b_contact.py
fi
[[ $(git hash-object "$launcher") == $(git rev-parse HEAD:research/active_recovery/iarl_v1_humanup_m1_admission.sh) ]] || fail LAUNCHER_BLOB_MISMATCH
git rev-parse HEAD > "$work/source_head.txt"
[[ -f "$r2" && ! -L "$r2" ]] || fail "R2 archive missing: $r2"
[[ -f "$r3" && ! -L "$r3" ]] || fail "R3 archive missing: $r3"
[[ -f "$prior_r5" && ! -L "$prior_r5" ]] || fail "M1-R5 consumed archive missing: $prior_r5"
[[ -f "$prior_hf5_p1" && ! -L "$prior_hf5_p1" ]] || fail "Prior Stage I HF5 Phase 1 archive missing: $prior_hf5_p1 (set IARL_HUMANUP_M1_S1_HF5_P1_ARCHIVE)"
[[ -f "$prior_hf5_p2" && ! -L "$prior_hf5_p2" ]] || fail "Prior Stage I HF5 Phase 2 population archive missing: $prior_hf5_p2 (set IARL_HUMANUP_M1_S1_HF5_P2_ARCHIVE)"
if [[ $mode == run-plan || $mode == run || $mode == resume-plan || $mode == resume-run || $mode == extend-plan || $mode == extend-check || $mode == extend-run || $mode == handoff-plan || $mode == handoff-eval || $hm1 == 1 ]]; then
  [[ -f "$prior_hf5_final" && ! -L "$prior_hf5_final" ]] || fail "Admitted Stage I HF5 final check archive missing: $prior_hf5_final (set IARL_HUMANUP_M1_S1_HF5_FINAL_ARCHIVE)"
fi
if [[ $mode == handoff-plan || $mode == handoff-eval || $hm1 == 1 ]]; then
  [[ -f "$handoff_arc" && ! -L "$handoff_arc" ]] || fail "Frozen Stage II BEST_U622 archive missing: $handoff_arc (set IARL_HUMANUP_M1_S2_HANDOFF_ARCHIVE)"
  [[ $handoff_sha =~ ^[0-9a-f]{64}$ ]] || fail HANDOFF_PARENT_SHA_FORMAT
fi
if [[ $mode == resume-plan || $mode == resume-run ]]; then
  [[ -f "$resume_arc" && ! -L "$resume_arc" ]] || fail "Parent U4 PPO run archive missing: $resume_arc (set IARL_HUMANUP_M1_HF5_RESUME_ARCHIVE)"
fi
if [[ $mode == extend-plan || $mode == extend-check || $mode == extend-run ]]; then
  [[ -f "$extend_arc" && ! -L "$extend_arc" ]] || fail "Full reviewed parent archive missing: $extend_arc"
  [[ $extend_sha =~ ^[0-9a-f]{64}$ ]] || fail EXTEND_PARENT_SHA_FORMAT
  overnight_deadline="${IARL_HUMANUP_M1_HF5_OVERNIGHT_DEADLINE_EPOCH:-}"
  if [[ -n "$overnight_deadline" ]]; then
    if [[ $extend_sha == e513d01e532ee7c1c88bb2d20d781a930ba838ed0f748da3a945d1d496077990 || $extend_sha == 3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6 || $extend_sha == 5f38e7e2a6b7801d399a6adb3493507b4286f4d648ded446e5ae1186d3a83302 || $extend_sha == 5e8d363b60f363289f2f772faaada793db27c4c88d3aa24776d73b59a2fc2b19 || $extend_sha == c962851fc71a86512fc94a194ed1138027fab30fdaf295c96cb2c5eef6d00fb9 || $extend_sha == 9b04b8f26ee578ec7606aa271603869d64d1f7639328dc2589d0f2afef4a20e3 ]]; then
      [[ ($mode == extend-plan || $mode == extend-run) && $overnight_deadline =~ ^[0-9]{10}$ ]] || fail U430_U571_U603_U615_U622_OVERNIGHT_SCOPE
      remaining_s=$(( overnight_deadline - $(date +%s) ))
      (( remaining_s >= 1200 && remaining_s <= 46800 )) || fail U430_U571_U603_U615_U622_OVERNIGHT_DEADLINE_RANGE
    elif [[ $extend_sha == 08a8627cbd83e479db5fc42e55a52f9eaf088672075b3e6b172a7984cc19a6ae || $extend_sha == 8e050cef31afe098f149f3b0d730c852d32b026fe867e64cbb7312fddc39919f || $extend_sha == 867ca63705c2256b33432d5d5832e9b1ee45ee7a98860227475d18f5881656fe ]]; then
      [[ ($mode == extend-plan || $mode == extend-run) && $overnight_deadline =~ ^[0-9]{10}$ ]] || fail U370_U382_U425_OVERNIGHT_SCOPE
      remaining_s=$(( overnight_deadline - $(date +%s) ))
      (( remaining_s >= 1200 && remaining_s <= 36000 )) || fail U370_U382_U425_OVERNIGHT_DEADLINE_RANGE
    else
      [[ ($mode == extend-plan || $mode == extend-run) && $extend_sha == ad4ed28a7a54fdccbd2b1378482b97b98e18dc6da1aa98772a26454f097a731d && $overnight_deadline =~ ^[0-9]{10}$ ]] || fail U232_OVERNIGHT_SCOPE
      remaining_s=$(( overnight_deadline - $(date +%s) ))
      (( remaining_s >= 900 && remaining_s <= 32400 )) || fail U232_OVERNIGHT_DEADLINE_RANGE
    fi
  elif [[ $extend_sha == 08a8627cbd83e479db5fc42e55a52f9eaf088672075b3e6b172a7984cc19a6ae || $extend_sha == 8e050cef31afe098f149f3b0d730c852d32b026fe867e64cbb7312fddc39919f || $extend_sha == 867ca63705c2256b33432d5d5832e9b1ee45ee7a98860227475d18f5881656fe || $extend_sha == 9b04b8f26ee578ec7606aa271603869d64d1f7639328dc2589d0f2afef4a20e3 || $extend_sha == c962851fc71a86512fc94a194ed1138027fab30fdaf295c96cb2c5eef6d00fb9 || $extend_sha == 5e8d363b60f363289f2f772faaada793db27c4c88d3aa24776d73b59a2fc2b19 || $extend_sha == 5f38e7e2a6b7801d399a6adb3493507b4286f4d648ded446e5ae1186d3a83302 || $extend_sha == 3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6 || $extend_sha == e513d01e532ee7c1c88bb2d20d781a930ba838ed0f748da3a945d1d496077990 ]]; then
    if [[ $mode == extend-check ]]; then fail U370_U382_U425_U430_U571_U603_U615_U622_RUN_ONLY; fi
  elif [[ $mode == extend-run && $extend_sha == ad4ed28a7a54fdccbd2b1378482b97b98e18dc6da1aa98772a26454f097a731d ]]; then fail U232_EVAL_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == e513d01e532ee7c1c88bb2d20d781a930ba838ed0f748da3a945d1d496077990 ]]; then fail U631_PRONE_V2_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6 ]]; then fail U622_PRONE_STAGE1_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 5f38e7e2a6b7801d399a6adb3493507b4286f4d648ded446e5ae1186d3a83302 ]]; then fail U615_STAGE2_V5_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 5e8d363b60f363289f2f772faaada793db27c4c88d3aa24776d73b59a2fc2b19 ]]; then fail U603_STAGE2_V3_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == c962851fc71a86512fc94a194ed1138027fab30fdaf295c96cb2c5eef6d00fb9 ]]; then fail U571_STAGE2_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 9b04b8f26ee578ec7606aa271603869d64d1f7639328dc2589d0f2afef4a20e3 ]]; then fail U430_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 867ca63705c2256b33432d5d5832e9b1ee45ee7a98860227475d18f5881656fe ]]; then fail U425_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 8e050cef31afe098f149f3b0d730c852d32b026fe867e64cbb7312fddc39919f ]]; then fail U382_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 08a8627cbd83e479db5fc42e55a52f9eaf088672075b3e6b172a7984cc19a6ae ]]; then fail U370_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 23804a69a228a92989d6e2dab7637bbef1e65f93f1dabc40021838828c4d48cd ]]; then fail U352_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 98700eb3c73d172ef3e9857e89ebf83005c151569cbafb809f5b32d2ed60ec52 ]]; then fail U320_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == a0a3baf292029d49b74892c0a36c0f9c2b6b71f0c5a696ee0ec97cbcb30c7d11 ]]; then fail U280_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 1d258e3763ff1dc0695cc63e545f081cad54fcd66b684977c203c39ccfc5df0a ]]; then fail U256_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 2b8bda7a202ecd94cb4de91580089c1bcc76fba730ef542b092f22844e837ccf ]]; then fail U240_B_HOLD_RUN_ONLY; fi
  if [[ $mode == extend-check && $extend_sha == 01e58f3e1a4723763f33884daf870c45bba70dda6605c103ecf1177c25fb8de0 ]]; then fail U224_CONTINUATION_NO_FROZEN_REPLAY; fi
  if [[ $mode == extend-check && $extend_sha == b6f4078e16e9f8ec52db01996423eeeb66c7b99e790b9ab1b2750723c3fd468c ]]; then fail U208_CONTINUATION_NO_FROZEN_REPLAY; fi
  if [[ $mode == extend-check && $extend_sha == ab10f9ea24e31aaf9bd57c36e32da4c8984af6bd0278f1f0bd598a99fd5f2c15 ]]; then fail U192_CONTINUATION_NO_FROZEN_REPLAY; fi
  if [[ $mode == extend-check && $extend_sha == d260a75a781f2ac08b62bf5f3acd4d85cefadeeeb1ef7a3b7f6edb17cf67e6a0 ]]; then fail U176_DIAGNOSTIC_CONSUMED; fi
  if [[ $mode == extend-check && $extend_sha == 76c12d81cbf8b866fd132d1b48dbed8748826c120137f386f88bad2df608a57b ]]; then fail U160_TRANSFER_ALREADY_REVIEWED; fi
fi
[[ -d "$upstream" ]] || fail "HumanUP checkout missing: $upstream (set IARL_HUMANUP_CHECKOUT)"
python="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
[[ -x "$python" ]] || fail PINNED_INTERPRETER_MISSING
export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_LIBRARY_PATH PYTHONHOME PYTHONOPTIMIZE JAX_PLATFORM_NAME
if [[ $mode == extend-plan || $mode == extend-check || $mode == extend-run || $mode == handoff-plan || $mode == handoff-eval || $hm1 == 1 ]]; then
  unset JAX_CUDA_CLIENT_MEM_FRACTION JAX_MEM_FRACTION TF_FORCE_GPU_ALLOW_GROWTH TF_GPU_ALLOCATOR XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR
  if [[ -n ${XLA_FLAGS:-} ]] && printf '%s\n' "$XLA_FLAGS" | grep -Eiq '(xla_gpu_memory_limit|xla_gpu_allocator|preallocate|mem_fraction)'; then
    fail EXTEND_CONFLICTING_XLA_FLAGS
  fi
  export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 XLA_PYTHON_CLIENT_ALLOCATOR=default
fi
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
elif [[ $mode == run ]]; then
 wall_limit=7200s
 slot="$storage/iarl_humanup_m1_s1_hf5_ppo_run_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf5-run "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$digest")
elif [[ $mode == resume-plan ]]; then
 args=(--humanup-m1-s1-hf5-resume-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$resume_arc")
elif [[ $mode == resume-run ]]; then
 wall_limit=7200s
 slot="$storage/iarl_humanup_m1_s1_hf5_ppo_resume_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf5-resume-run "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$resume_arc" "$digest")
elif [[ $mode == extend-plan ]]; then
 args=(--humanup-m1-s1-hf5-extend-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$extend_arc" "$extend_sha")
elif [[ $mode == extend-check ]]; then
 slot="$storage/iarl_humanup_m1_s1_hf5_mapping_check_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf5-extend-check "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$extend_arc" "$extend_sha" "$digest")
elif [[ $mode == hm1-plan ]]; then
 args=(--homie-hm1-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$handoff_arc" "$handoff_sha")
elif [[ $mode == hm1-eval ]]; then
 wall_limit=3600s
 slot="$storage/iarl_homie_hm1_once_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--homie-hm1-eval "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$handoff_arc" "$handoff_sha" "$digest")
elif [[ $mode == handoff-plan ]]; then
 args=(--humanup-m1-s2-loco-handoff-plan "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$handoff_arc" "$handoff_sha")
elif [[ $mode == handoff-eval ]]; then
 wall_limit=3600s
 slot="$storage/iarl_humanup_m1_s2_loco_handoff_eval_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s2-loco-handoff-eval "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$handoff_arc" "$handoff_sha" "$digest")
else
 wall_limit=7200s
 if [[ $extend_sha == e513d01e532ee7c1c88bb2d20d781a930ba838ed0f748da3a945d1d496077990 ]]; then wall_limit=10800s; fi
 if [[ $extend_sha == 3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6 ]]; then wall_limit=10800s; fi
 if [[ $extend_sha == 5f38e7e2a6b7801d399a6adb3493507b4286f4d648ded446e5ae1186d3a83302 ]]; then wall_limit=10800s; fi
 if [[ $extend_sha == 5e8d363b60f363289f2f772faaada793db27c4c88d3aa24776d73b59a2fc2b19 ]]; then wall_limit=14400s; fi
 if [[ $extend_sha == c962851fc71a86512fc94a194ed1138027fab30fdaf295c96cb2c5eef6d00fb9 ]]; then wall_limit=18000s; fi
 if [[ $extend_sha == 9b04b8f26ee578ec7606aa271603869d64d1f7639328dc2589d0f2afef4a20e3 ]]; then wall_limit=21600s; fi
 if [[ $extend_sha == 867ca63705c2256b33432d5d5832e9b1ee45ee7a98860227475d18f5881656fe ]]; then wall_limit=21600s; fi
 if [[ $extend_sha == 8e050cef31afe098f149f3b0d730c852d32b026fe867e64cbb7312fddc39919f ]]; then wall_limit=21600s; fi
 if [[ $extend_sha == 08a8627cbd83e479db5fc42e55a52f9eaf088672075b3e6b172a7984cc19a6ae ]]; then wall_limit=21600s; fi
 if [[ $extend_sha == 23804a69a228a92989d6e2dab7637bbef1e65f93f1dabc40021838828c4d48cd ]]; then wall_limit=18000s; fi
 if [[ $extend_sha == 98700eb3c73d172ef3e9857e89ebf83005c151569cbafb809f5b32d2ed60ec52 ]]; then wall_limit=18000s; fi
 if [[ $extend_sha == a0a3baf292029d49b74892c0a36c0f9c2b6b71f0c5a696ee0ec97cbcb30c7d11 ]]; then wall_limit=18000s; fi
 if [[ $extend_sha == 1d258e3763ff1dc0695cc63e545f081cad54fcd66b684977c203c39ccfc5df0a ]]; then wall_limit=28000s; fi
 if [[ -n "${overnight_deadline:-}" ]]; then
   ov_pad=600
   if [[ $extend_sha == 08a8627cbd83e479db5fc42e55a52f9eaf088672075b3e6b172a7984cc19a6ae || $extend_sha == 8e050cef31afe098f149f3b0d730c852d32b026fe867e64cbb7312fddc39919f || $extend_sha == 867ca63705c2256b33432d5d5832e9b1ee45ee7a98860227475d18f5881656fe || $extend_sha == 9b04b8f26ee578ec7606aa271603869d64d1f7639328dc2589d0f2afef4a20e3 || $extend_sha == c962851fc71a86512fc94a194ed1138027fab30fdaf295c96cb2c5eef6d00fb9 || $extend_sha == 5e8d363b60f363289f2f772faaada793db27c4c88d3aa24776d73b59a2fc2b19 || $extend_sha == 5f38e7e2a6b7801d399a6adb3493507b4286f4d648ded446e5ae1186d3a83302 || $extend_sha == 3177d62142f5ef08c28d407aff1868d6551ba195a9428e999cd8266311f185d6 ]]; then ov_pad=900; fi
   wall_limit="$(( overnight_deadline - $(date +%s) + ov_pad ))s"
 fi
 slot="$storage/iarl_humanup_m1_s1_hf5_ppo_resume_$digest"
 [[ ! -e "$slot" && ! -L "$slot" ]] || fail DIGEST_ALREADY_CONSUMED
 args=(--humanup-m1-s1-hf5-extend-run "$r3" "$r2" "$upstream" "$prior_r5" "$prior_hf5_p1" "$prior_hf5_p2" "$prior_hf5_final" "$extend_arc" "$extend_sha" "$digest")
fi
exec 9>"$storage/.iarl_v1_b0b1_loaded.lock"; flock -n 9 || fail ANOTHER_LOADED_OR_PPO_LAUNCH_ACTIVE
check_resources(){
 local free size slot_size=0 avail g used total log gpu_sampled
 if [[ $hm1 == 1 && ( $mode == hm1-plan || -z "$worker" ) ]]; then
   g="SKIP"
 else
   g=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits) || return 1
 fi
 if [[ "$g" == SKIP ]]; then used=0; total=1; gpu_sampled=0
 else
   [[ $(printf '%s\n' "$g" | wc -l) == 1 ]] || return 1
   read -r used total <<<"$(echo "$g" | tr ',' ' ')"
   [[ $used =~ ^[0-9]+$ && $total =~ ^[0-9]+$ ]] || return 1
   gpu_sampled=1
 fi
 log=$(stat -c%s "$work/runtime.log" 2>/dev/null || echo 0)
 free=$(df -PB1 "$storage" | awk 'END{print $4}') || return 1
 size=$(du -sb "$work" | cut -f1) || return 1
 if [[ -n "$slot" && -d "$slot" && ! -L "$slot" ]]; then slot_size=$(du -sb "$slot" | cut -f1); fi
 avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo) || return 1
 [[ $avail =~ ^[0-9]+$ ]] || return 1
 if [[ $gpu_sampled == 1 ]]; then
   printf '%s used_mib=%s total_mib=%s available_ram_kib=%s free_bytes=%s output_bytes=%s log_bytes=%s\n' "$(date -Is)" "$used" "$total" "$avail" "$free" "$((size+slot_size))" "$log" >> "$work/resources.log"
 else
   printf '%s gpu_sample=not_requested available_ram_kib=%s free_bytes=%s output_bytes=%s log_bytes=%s\n' "$(date -Is)" "$avail" "$free" "$((size+slot_size))" "$log" >> "$work/resources.log"
 fi
 (( (gpu_sampled == 0 || (used <= 11673 && used*100 < total*95)) && free >= 4294967296 && avail >= 1048576 && size+slot_size <= 536870912 && log <= 16777216 ))
}
check_resources || fail RESOURCE_INITIAL_STOP
if [[ $mode == extend-run || $mode == extend-check || $mode == handoff-eval ]]; then
  g_init=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits) || fail EXTEND_GPU_QUERY_FAIL
  read -r u_init t_init <<<"$(echo "$g_init" | tr ',' ' ')"
  [[ $u_init =~ ^[0-9]+$ && $t_init =~ ^[0-9]+$ ]] || fail EXTEND_GPU_QUERY_PARSE
  pool_mib=$(( (t_init*85 + 99) / 100 ))
  proj_mib=$(( u_init + pool_mib + 256 ))
  (( proj_mib <= 11673 && proj_mib*100 < t_init*95 )) || fail "EXTEND_GPU_PREALLOC_HEADROOM_STOP:used=${u_init},pool=${pool_mib},reserve=256,proj=${proj_mib},total=${t_init}"
fi
touch "$work/runtime.log"
setsid timeout --kill-after=15s "$wall_limit" "$python" -u -m research.active_recovery.stage_b_contact "${args[@]}" > "$work/runtime.log" 2>&1 &
worker=$!
if [[ $mode == check || $mode == run || $mode == resume-run || $mode == extend-run || $mode == extend-check || $mode == handoff-eval || $mode == hm1-eval ]]; then capture=1; fi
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
 elif [[ $mode == resume-plan || $mode == extend-plan || $mode == handoff-plan || $mode == hm1-plan ]]; then
   grep -Eq '^IARL_HUMANUP_M1_RUN_SHA256=[0-9a-f]{64}$' "$work/runtime.log" || fail RESUME_PLAN_RECEIPT_MISSING
   grep -Fxq 'IARL_HUMANUP_M1_HF5_RESUME_PLAN_ZERO_NATIVE=1' "$work/runtime.log" || fail RESUME_PLAN_ZERO_NATIVE_MISSING
 elif [[ $mode == hm1-eval ]]; then
   grep -Fxq "IARL_HUMANUP_M1_RUN_SHA256=$digest" "$work/runtime.log" || fail HM1_DIGEST_MISMATCH
   "$python" - "$slot" "$digest" <<'PYHM'
import json, hashlib, sys
from pathlib import Path
p=Path(sys.argv[1]); digest=sys.argv[2]
def read(n):return json.loads((p/n).read_bytes())
def sha(n):return hashlib.sha256((p/n).read_bytes()).hexdigest()
c=read("complete.json");r=read("hm1_report.json");plan=read("plan.json")
assert sha("plan.json")==digest==c["plan_sha256"]==r["plan_sha256"]
assert plan["schema"]==r["schema"]=="IARL_HOMIE_HM1_P2V9_MATCHED_2"
assert r["complete_matrix"] and r["neutral_bypass_verified"] and r["actor_parity_verified"]
assert c["report"]["sha256"]==sha("hm1_report.json")
assert c["zero_sgd"] and c["optimizer_updates"]==r["optimizer_updates"]==r["normalizer_updates"]==0
assert c["charged_controls"]==r["charged_controls"]==48000 and c["completed_episodes"]==96
assert len(list(p.glob("hm1_dispatch_*.json")))==len(list(p.glob("hm1_result_*.json")))==12
assert c["status"]==r["status"] in ("HOLD_HM1_REFERENCE","HOLD_HM1_REPEATABILITY","COMPLETE_HM1_PASS_REVIEW","COMPLETE_HM1_TASK_LIMIT_REVIEW")
for i in range(12):
    d=read(f"hm1_dispatch_{i:02d}.json"); z=read(f"hm1_result_{i:02d}.json")
    assert d["batch"]==i and d["charged_controls"]==z["charged_controls"]==4000
    assert d["passes"]==2 and d["lanes_per_pass"]==4
    assert z["exact_same_state_bypass_verified"] and z["initial_controller_pair_verified"]
    assert z["trace"]["sha256"]==sha(f"hm1_trace_{i:02d}.npz")
print("HOMIE_HM1_ACCOUNTING_OK",c["status"],c["charged_controls"],c["completed_episodes"])
PYHM
 elif [[ $mode == handoff-eval ]]; then
   check_resources || fail RESOURCE_FINAL_STOP
   grep -q '^IARL_HUMANUP_M1_NATIVE_IMPORT_OK ' "$work/runtime.log" || fail GPU_IMPORT_RECEIPT_MISSING
   grep -Eq '^IARL_HUMANUP_M1_UNIFIED_29DOF_MODEL_OK [0-9a-f]{64}$' "$work/runtime.log" || fail UNIFIED_MODEL_RECEIPT_MISSING
   grep -Fxq "IARL_HUMANUP_M1_RUN_SHA256=$digest" "$work/runtime.log" || fail RUN_DIGEST_RECEIPT_MISMATCH
   [[ -f "$slot/plan.json" && -f "$slot/complete.json" && -f "$slot/unified_29dof_model.json" && -f "$slot/source_contract.json" && -f "$slot/handoff_eval_report.json" && -f "$slot/handoff_eval_trajectories.npz" ]] || fail HANDOFF_EVAL_RECEIPT_MISSING
   emitted_status=$(grep -E '^IARL_HUMANUP_M1_STATUS=' "$work/runtime.log" | tail -n 1 | cut -d'=' -f2-)
   "$python" -c '
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); exp_status=sys.argv[2]
plan=json.loads((p/"plan.json").read_bytes())
comp=json.loads((p/"complete.json").read_bytes())
rep=json.loads((p/"handoff_eval_report.json").read_bytes())
assert plan["schema"]=="IARL_HUMANUP_M1_STAGE2_LOCO_HANDOFF_EVAL_1" and plan["zero_sgd"] is True
assert comp["status"]==rep["status"]==exp_status
assert exp_status in ("COMPLETE_HANDOFF_EVAL_REVIEW_SCIENCE","HOLD_HANDOFF_EVAL_TECHNICAL")
assert comp["optimizer_updates"]==rep["optimizer_updates"]==0 and comp["normalizer_updates"]==rep["normalizer_updates"]==0
assert comp["zero_sgd"] is True and rep["zero_sgd_verified"] is True and not comp["training_authorized"]
assert comp["frozen_recovery_param_sha256"]==rep["frozen_recovery_param_sha256"]=="92d65ee01c916140ed8283297809024f1b989e2f6813a8f2e0d70cab34faf601"
if plan.get("mode") in ("P2_V2_UNIFIED_29DOF_DEPLOYMENT_BENCHMARK","P2_V3_SUPERVISOR_PERFECTION_DEPLOYMENT_BENCHMARK","P2_V4_DUAL_SPECIALIST_IMU_ROUTED_DEPLOYMENT_BENCHMARK","P2_V5_RECENTER_TO_SUPINE_DEPLOYMENT_BENCHMARK","P2_V6_FAST_CATCH_TRANSITION_DEPLOYMENT_BENCHMARK","P2_V7_PROTECTIVE_FALL_DEPLOYMENT_BENCHMARK","P2_V8_REALISTIC_ACTUATORS_DEPLOYMENT_BENCHMARK","P2_V9_LATERAL_PUSH_WALKER_DEPLOYMENT_BENCHMARK","P2_V10_SLOW_GETUP_DEPLOYMENT_BENCHMARK","P2_V11_ARM_COMMAND_DEPLOYMENT_BENCHMARK","P2_V12_SQUAT_COMMAND_DEPLOYMENT_BENCHMARK"):
    assert set(rep["arms"])=={"V1_TERRAIN"}
    arm_v1=rep["arms"]["V1_TERRAIN"]
    assert arm_v1["suite1_fallen_to_walk"]["episodes_total"]==34
    assert arm_v1["suite2_walk_knockdown_recovery_walk"]["episodes_total"]==16
    assert arm_v1["suite3_double_knockdown_endurance"]["episodes_total"]==4
    assert len(arm_v1["multipose_initial_audit"])==17
    if plan["mode"].startswith("P2_V5_"): assert arm_v1["suite4_fall_pose_recenter"]["episodes_total"]==96
    if plan["mode"].startswith("P2_V6_"): assert arm_v1["suite4_fall_pose_recenter"]["episodes_total"]==192
    if plan["mode"].startswith(("P2_V9_","P2_V10_","P2_V11_","P2_V12_")): assert arm_v1["suite4_fall_pose_recenter"]["episodes_total"]==96 and arm_v1["suite5_directional_push"]["episodes_total"]==48 and "fall_metrics" in arm_v1
    if plan["mode"].startswith(("P2_V7_","P2_V8_")): assert arm_v1["suite4_fall_pose_recenter"]["episodes_total"]==192 and arm_v1["suite5_directional_push"]["episodes_total"]==96 and "fall_metrics" in arm_v1
else:
    assert set(rep["arms"])=={"V1_TERRAIN","PROGRESSIVE_R10"}
tr_bytes=(p/"handoff_eval_trajectories.npz").read_bytes()
assert len(tr_bytes)==comp["trajectories_receipt"]["bytes"] and hashlib.sha256(tr_bytes).hexdigest()==comp["trajectories_receipt"]["sha256"]
' "$slot" "$emitted_status" || fail HANDOFF_EVAL_ARTIFACT_VALIDATION_FAILED
 elif [[ $mode == extend-check ]]; then
    check_resources || fail RESOURCE_FINAL_STOP
    grep -q '^IARL_HUMANUP_M1_NATIVE_IMPORT_OK ' "$work/runtime.log" || fail GPU_IMPORT_RECEIPT_MISSING
    grep -Fxq "IARL_HUMANUP_M1_RUN_SHA256=$digest" "$work/runtime.log" || fail RUN_DIGEST_RECEIPT_MISMATCH
    [[ -f "$slot/plan.json" && -f "$slot/complete.json" && -f "$slot/eval_report.json" && -f "$slot/eval_trajectories.npz" ]] || fail MAPPING_CHECK_RECEIPT_MISSING
    emitted_status=$(grep -E '^IARL_HUMANUP_M1_STATUS=' "$work/runtime.log" | tail -n 1 | cut -d'=' -f2-)
    complete_status=$("$python" -c 'import json,sys; c=json.load(open(sys.argv[1])); assert c["optimizer_updates"]==0 and not c["training_authorized"]; print(c["status"])' "$slot/complete.json") || fail COMPLETE_STATUS_PARSE_FAILED
    [[ "$emitted_status" == "$complete_status" ]] || fail COMPLETE_STATUS_MISMATCH
    [[ "$complete_status" == GO_REVIEW_HF5_JOINT_LIMIT_PPO || "$complete_status" == HOLD_HF5_JOINT_LIMIT_TECHNICAL || "$complete_status" == HOLD_HF5_JOINT_LIMIT_REVIEW || "$complete_status" == GO_REVIEW_HF5_U144_EVAL_REPAIR || "$complete_status" == HOLD_HF5_U144_EVAL_REPAIR_TECHNICAL || "$complete_status" == GO_REVIEW_HF5_U160_TRANSFER_SIGNAL || "$complete_status" == HOLD_HF5_U160_TRANSFER_TECHNICAL || "$complete_status" == HOLD_HF5_U160_TRANSFER_EXPOSURE || "$complete_status" == COMPLETE_HF5_U176_ROOT_CAUSE_REVIEW || "$complete_status" == HOLD_HF5_U176_ROOT_CAUSE_TECHNICAL ]] || [[ "$complete_status" == COMPLETE_HF5_U232_MATCHED_EVAL || "$complete_status" == HOLD_HF5_U232_MATCHED_EVAL_TECHNICAL ]] || fail MAPPING_CHECK_STATUS_INVALID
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
     if [[ $mode == extend-run ]]; then
       "$python" -c '
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); plan=json.loads((p/"plan.json").read_bytes()); c=json.loads((p/"complete.json").read_bytes())
budget=plan["budget"]; end=budget["max_unrolls"]; cap=plan["extension_cap_unroll"]
assert cap in (128,160,176,192,208,224,240,256,320,344,352,368,384,418,430,473,478,482,494,537,574,603,619,627,631,638,647,670,683,766,775) and end<=cap and c["extension_cap_unroll"]==cap
if cap in (638,647,670,766,775):
    is_u631 = (budget["start_unroll"]==631)
    st_u = (631 if is_u631 else 622)
    exp_sp = ("d2863b9f9dbaf4355c5e060f31f5dfe49dc049d76b921031fbbda76fefb17b2d" if is_u631 else "92d65ee01c916140ed8283297809024f1b989e2f6813a8f2e0d70cab34faf601")
    assert plan["parent_resume_ref"]["reviewed_u631_prone_v2_parent" if is_u631 else "reviewed_u622_prone_stage1_parent"]
    assert c["start_param_sha256"]==exp_sp
    if cap in (766,775):
        ov=plan["overnight_contract"]; assert ov["max_unroll"]==cap and ov["finish_reserve_s"]==900
    else:
        assert "overnight_contract" not in plan
    pba=json.loads((p/"prone_reset_bank_audit.json").read_bytes())
    assert pba["prone_reset_bank_23_verified"] and pba["standing_slot4_byte_identical"]
    assert hashlib.sha256((p/"parent_supine_teacher_reset_bank.npz").read_bytes()).hexdigest()==plan["parent_supine_bank_file_sha256"]
    assert hashlib.sha256((p/"teacher_reset_bank.npz").read_bytes()).hexdigest()==pba["teacher_reset_bank_sha256"]
    s1=plan["stage1_liftoff_treatment"]
    assert s1["prone_stage1_liftoff_gate_and_pbrs"] and s1["supine_specialist_best_u622_immutable"] and s1["lr_reset"]==1e-4 and s1["history_dagger_every"]==8 and s1["hist_offpolicy_actor_frozen"]
    actual=c["completed_unrolls"]
    if cap in (766,775) or actual<cap:
        assert st_u<actual<=end
        if actual<end:
            if (p/"early_stop_stable_getup.json").is_file():
                es=json.loads((p/"early_stop_stable_getup.json").read_bytes())
                assert es["actual_end_unroll"]==actual and es["planned_cap"]==cap and es["reason"]=="stable_getup_early_stop"
            else:
                stop=json.loads((p/"overnight_stop.json").read_bytes())
                assert stop["actual_end_unroll"]==actual and stop["planned_cap"]==cap
                assert stop["deadline_epoch"]==ov["deadline_epoch"] and stop["remaining_s"]<=900
        end=actual
        h_add=sum(1 for uu in range(st_u,end) if (uu%8==0 or uu==plan["budget"]["max_unrolls"]-1))
        base_h=(700 if is_u631 else 680); base_rma=(666 if is_u631 else 656)
        budget=dict(budget,max_transitions=end*262144,max_ppo_updates=end*20,
            max_history_updates=base_h+h_add*20,max_rma_counter=base_rma+(end-st_u)+h_add,
            expected_normalizer_update_steps=1+end*32,
            durable_checkpoints_unrolls=sorted(set(n for n in budget["durable_checkpoints_unrolls"] if n<=end)|{end}))
    else:
        assert actual==cap
    kl=plan["u240_b_kl_treatment"]; assert kl["kl_target"]==.008 and kl["per_stratum_gae_advantage_normalization"]
    v=json.loads((p/f"u{st_u+1}_stage1_liftoff_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert v["per_stratum_gae_verified"] and not any(v["row_conservation_violations"].values())
    assert v["stage1_liftoff_treatment"]==s1 and v["u240_b_kl_treatment"]==kl
    retries=c["unroll_retry_ledger"]; assert len(retries)<=6 and c["run_discarded_retry_unrolls"]==len(retries)
    assert c["run_collected_unrolls"]==c["run_completed_unrolls"]+len(retries)
    bcp=json.loads((p/"cp_best_receipt.json").read_bytes()); assert (st_u+1)<=bcp["unroll"]<=end
    for fk,rk in (("file","receipt"),("collector_file","collector_receipt")):
        bn=bcp[fk]; assert Path(bn).name==bn
        bp=p/bn; assert bp.is_file() and not bp.is_symlink()
        bd=bp.read_bytes(); assert len(bd)==bcp[rk]["bytes"] and hashlib.sha256(bd).hexdigest()==bcp[rk]["sha256"]
    er=json.loads((p/"eval_report.json").read_bytes())
    ber=json.loads((p/"best_checkpoint_eval_report.json").read_bytes())
    assert (er["stage1_liftoff_review"]["ok"] and er["stage1_liftoff_review"]["prone_stage1"] and ber["stage1_liftoff_review"]["ok"] and ber["stage1_liftoff_review"]["prone_stage1"]) or c["status"]=="HOLD_EVAL_TECHNICAL"
    assert er["best_vs_final_eval_comparison"]==ber["best_vs_final_eval_comparison"]==c["best_vs_final_eval_comparison"]
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(st_u+1,end+1))
    n_warm=(0 if is_u631 else min(4,len(unrolls)))
    assert [bool(u["critic_only_warmup"]) for u in unrolls]==([True]*n_warm+[False]*(len(unrolls)-n_warm))
    is_v3_u622=(not is_u631 and s1.get("stage2_overspeed_brake_and_stand_guard") is True)
    std_lo,std_hi=((0.08,0.40) if is_u631 else ((0.08,0.34) if is_v3_u622 else (0.15,0.65)))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert std_lo-1e-6<=u["action_std"]["min"]<=u["action_std"]["max"]<=std_hi+1e-6
if cap in (603,619,627,631,683):
    is_u615 = (budget["start_unroll"]==615)
    is_u603 = (budget["start_unroll"]==603)
    is_v5 = (is_u615 and cap in (631,683) and plan["mode"].startswith("P1_STAGE2_V5_"))
    is_v4 = (is_u603 and cap in (627,683) and plan["mode"].startswith("P1_STAGE2_V4_"))
    st_u = (615 if is_u615 else (603 if is_u603 else 571))
    exp_sp = ("3f10b7287b7e4070fbe6660e2ee5601a42234e502a4f1ca565413a1db0d1ed66" if is_u615 else ("5a10d34adcfd2fb273f7fd1b9c73dad365f546322caa75b8aeb1fe218177b2ee" if is_u603 else "cc8ff908aad510a823e92599a83cffa3a1e1101300b48b83373c7aca8a456ef4"))
    if is_v5:
        if cap==683:
            assert plan["mode"]=="P1_STAGE2_V5_HF5_U616_U683_OVERNIGHT_POSITIVE_DEADZONE_REFINEMENT" and end==683
            ov=plan["overnight_contract"]; assert ov["max_unroll"]==683 and ov["finish_reserve_s"]==900
        else:
            assert cap==631 and plan["mode"]=="P1_STAGE2_V5_HF5_U616_U631_POSITIVE_DEADZONE_REFINEMENT" and end==631
            assert "overnight_contract" not in plan and budget["durable_checkpoints_unrolls"]==[623,631]
    elif is_v4:
        if cap==683:
            assert plan["mode"]=="P1_STAGE2_V4_HF5_U604_U683_OVERNIGHT_WAIST_DEADZONE_REFINEMENT" and end==683
            ov=plan["overnight_contract"]; assert ov["max_unroll"]==683 and ov["finish_reserve_s"]==900
        else:
            assert cap==627 and plan["mode"]=="P1_STAGE2_V4_HF5_U604_U627_WAIST_DEADZONE_REFINEMENT" and end==627
            assert "overnight_contract" not in plan and budget["durable_checkpoints_unrolls"]==[615,627]
    elif is_u603:
        if cap==683:
            assert plan["mode"]=="P1_STAGE2_V3_HF5_U604_U683_OVERNIGHT_NOISE_ANNEAL_REFINEMENT" and end==683
            ov=plan["overnight_contract"]; assert ov["max_unroll"]==683 and ov["finish_reserve_s"]==900
        else:
            assert cap==619 and plan["mode"]=="P1_STAGE2_V3_HF5_U604_U619_NOISE_ANNEAL_REFINEMENT" and end==619
            assert "overnight_contract" not in plan and budget["durable_checkpoints_unrolls"]==[611,619]
    elif cap==683:
        assert plan["mode"] in ("P1_STAGE2_HF5_U572_U683_OVERNIGHT_SLOWDOWN_TRACK_REFINEMENT","P1_STAGE2_HF5_U572_U683_OVERNIGHT_MARKOV_BILATERAL_REFINEMENT") and budget["start_unroll"]==571 and end==683
        ov=plan["overnight_contract"]; assert ov["max_unroll"]==683 and ov["finish_reserve_s"]==900
    elif cap==603:
        assert plan["mode"]=="P1_STAGE2_HF5_U572_U603_MARKOV_BILATERAL_REFINEMENT" and budget["start_unroll"]==571 and end==603
        assert "overnight_contract" not in plan and budget["durable_checkpoints_unrolls"]==[587,603]
    else:
        assert plan["mode"]=="P1_STAGE2_HF5_U572_U619_SLOWDOWN_TRACK_REFINEMENT" and budget["start_unroll"]==571 and end==619
        assert "overnight_contract" not in plan and budget["durable_checkpoints_unrolls"]==[587,603,619]
    assert plan["roadmap_boundaries"]["p1_stage1_motion_discovery"]=="DONE" and plan["roadmap_boundaries"]["p1_stage2_refinement"]=="ACTIVE"
    assert plan["parent_resume_ref"]["reviewed_u615_stage2_v5_best" if is_u615 else ("reviewed_u603_stage2_v3_final" if is_u603 else "reviewed_u571_stage2_best")] and c["start_param_sha256"]==exp_sp
    for retired in ("low_head_penalty_treatment","whole_body_reward_treatment","u160_transfer_treatment","u176_coord_height_treatment","loaded_lift_potential_treatment","stage1_liftoff_treatment"):
        assert retired not in plan
    s2=plan["stage2_track_treatment"]
    if is_v5:
        exp_std_lo,exp_std_hi = 0.08,0.40
        assert s2["resume_from_exact_best_u615_stage2_v5"] and s2["critic_warmup_unrolls"]==4 and s2["lr_reset"]==1e-4
        assert s2["entropy_coef"]==0.0 and s2["history_dagger_every"]==4 and s2["history_dagger_endpoint_sync"]
        assert s2["positive_deadzone_bonus"] and s2["std_bounds_min"]==0.08
        assert len(s2["std_bounds_max_vec"])==23 and max(s2["std_bounds_max_vec"])==0.4
        assert s2["hist_offpolicy_actor_frozen"] and plan["learner_contract"]["entropy_coef"]==0.0 and plan["learner_contract"]["history_dagger_every"]==4
        assert s2["parent_best_checkpoint"]["plan_sha256"]=="0941c99362c231b0196ee6103144d01cb9ab3e54a1ec354c1b6fea3119fb88f4"
    elif is_v4:
        exp_std_lo,exp_std_hi = 0.10,0.35
        assert s2["resume_from_exact_final_u603_stage2_v3"] and s2["critic_warmup_unrolls"]==4 and s2["lr_reset"]==1e-4
        assert s2["entropy_coef"]==0.002 and s2["history_dagger_every"]==8 and s2["std_bounds"]==[0.10,0.35]
        assert s2["hist_offpolicy_actor_frozen"] and plan["learner_contract"]["entropy_coef"]==0.002 and plan["learner_contract"]["history_dagger_every"]==8
        assert s2["parent_final_checkpoint"]["plan_sha256"]=="adc00e5d3ad8f8a4357114758a4ae17dbca4f3c7570ecea7fecc6f65e2d775e2"
    elif is_u603:
        exp_std_lo,exp_std_hi = 0.08,0.40
        assert s2["resume_from_exact_final_u603_stage2_v3"] and s2["critic_warmup_unrolls"]==0 and s2["lr_reset"]==1e-4
        assert s2["entropy_coef"]==0.001 and s2["history_dagger_every"]==8 and s2["std_bounds_min"]==0.08
        assert len(s2["std_bounds_max_vec"])==23 and max(s2["std_bounds_max_vec"])==0.4
        assert plan["learner_contract"]["entropy_coef"]==0.001 and plan["learner_contract"]["history_dagger_every"]==8
        assert s2["parent_final_checkpoint"]["plan_sha256"]=="adc00e5d3ad8f8a4357114758a4ae17dbca4f3c7570ecea7fecc6f65e2d775e2"
    else:
        exp_std_lo,exp_std_hi = 0.10,(0.35 if cap==619 else 0.45)
        assert s2["resume_from_exact_best_u571_stage2"] and s2["critic_warmup_unrolls"]==4 and s2["lr_reset"]==1e-4
        assert s2["std_bounds"]==[0.10,exp_std_hi] and s2["parent_best_checkpoint"]["plan_sha256"]=="a247e67c88c1e0446b4eb7c6842444328614698ddad3059b621580d7e49c49cf"
    assert s2["reference_trajectory"]["reference_payload_sha256"]=="69f5c60d475579513e176bc8b87122e9735a58728f51b30bb0f5ed4b55e25947"
    assert s2["per_stratum_gae_advantage_normalization"] and s2["bounded_exact_negative_unroll_retry"]["enabled"] and s2["dual_matched_evaluation"]["enabled"]
    ra=json.loads((p/"stage2_reference_audit.json").read_bytes()); rnpz=p/"stage2_reference_trajectory.npz"
    assert ra["sha256"]=="69f5c60d475579513e176bc8b87122e9735a58728f51b30bb0f5ed4b55e25947" and rnpz.is_file() and not rnpz.is_symlink()
    assert hashlib.sha256(rnpz.read_bytes()).hexdigest()==ra["npz_receipt"]["sha256"]
    actual=c["completed_unrolls"]
    if cap==683 or actual<cap:
        assert st_u<actual<=end
        if actual<end:
            if (p/"early_stop_stable_getup.json").is_file():
                es=json.loads((p/"early_stop_stable_getup.json").read_bytes())
                assert es["actual_end_unroll"]==actual and es["planned_cap"]==cap and es["reason"]=="stable_getup_early_stop"
            else:
                stop=json.loads((p/"overnight_stop.json").read_bytes())
                assert stop["actual_end_unroll"]==actual and stop["planned_cap"]==cap
                assert stop["deadline_epoch"]==ov["deadline_epoch"] and stop["remaining_s"]<=900
        end=actual
        if is_v5:
            h_add=sum(1 for uu in range(615,end) if (uu%4==0 or uu==plan["budget"]["max_unrolls"]-1))
            exp_hu,exp_rma=640+h_add*20,647+(end-615)+h_add
        elif is_u603:
            h_add=sum(1 for uu in range(603,end) if uu%8==0)
            exp_hu,exp_rma=620+h_add*20,634+(end-603)+h_add
        else:
            exp_hu,exp_rma=((end+19)//20)*20,end+(end+19)//20
        budget=dict(budget,max_transitions=end*262144,max_ppo_updates=end*20,
            max_history_updates=exp_hu,max_rma_counter=exp_rma,
            expected_normalizer_update_steps=1+end*32,
            durable_checkpoints_unrolls=sorted(set(n for n in budget["durable_checkpoints_unrolls"] if n<=end)|{end}))
    else:
        assert actual==cap
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_best_u615_stage2_v5" if is_u615 else ("resume_from_exact_final_u603_stage2_v3" if is_u603 else "resume_from_exact_best_u571_stage2")] and kl["kl_target"]==.008 and kl["per_stratum_gae_advantage_normalization"]
    v=json.loads((p/f"u{st_u+1}_stage2_track_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert v["per_stratum_gae_verified"] and not any(v["row_conservation_violations"].values())
    assert v["stage2_track_treatment"]==s2 and v["u240_b_kl_treatment"]==kl
    assert v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0 and v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    retries=c["unroll_retry_ledger"]; assert len(retries)<=6 and c["run_discarded_retry_unrolls"]==len(retries)
    assert c["run_collected_unrolls"]==c["run_completed_unrolls"]+len(retries)
    bcp=json.loads((p/"cp_best_receipt.json").read_bytes()); assert (st_u+1)<=bcp["unroll"]<=end
    for fk,rk in (("file","receipt"),("collector_file","collector_receipt")):
        bn=bcp[fk]; assert Path(bn).name==bn
        bp=p/bn; assert bp.is_file() and not bp.is_symlink()
        bd=bp.read_bytes(); assert len(bd)==bcp[rk]["bytes"] and hashlib.sha256(bd).hexdigest()==bcp[rk]["sha256"]
    er=json.loads((p/"eval_report.json").read_bytes())
    ber=json.loads((p/"best_checkpoint_eval_report.json").read_bytes())
    btr_p=p/"best_checkpoint_eval_trajectories.npz"; assert btr_p.is_file() and not btr_p.is_symlink()
    assert hashlib.sha256(btr_p.read_bytes()).hexdigest()==ber["eval_trajectories_receipt"]["sha256"]
    assert (er["stage2_track_review"]["ok"] and ber["stage2_track_review"]["ok"]) or c["status"]=="HOLD_EVAL_TECHNICAL"
    assert er["best_vs_final_eval_comparison"]==ber["best_vs_final_eval_comparison"]==c["best_vs_final_eval_comparison"]
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(st_u+1,end+1))
    n_warm=(0 if (is_u603 and not is_v4) else min(4,len(unrolls)))
    assert [bool(u["critic_only_warmup"]) for u in unrolls]==([True]*n_warm+[False]*(len(unrolls)-n_warm))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert exp_std_lo-1e-6<=u["action_std"]["min"]<=u["action_std"]["max"]<=exp_std_hi+1e-6
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap in (418,430,473,478,482,494,537,574):
    is_430 = cap in (478,574)
    is_425 = cap in (473,537)
    is_382 = cap in (430,494)
    st_u = (430 if is_430 else (425 if is_425 else (382 if is_382 else 370)))
    exp_sp = ("43bfbc336a83391df2660ad0fcdf8711ae2dad73fb7f965f8d479662aad9c47e" if is_430 else ("8b9993f4095df161970b9de066dfa413a2080a8fea0eacc976c62fe32ba93ba7" if is_425 else ("4825e10f13b2afc94156473d4ed9dfb5a0b7efe58b2acae4354d634857906f36" if is_382 else "84fe3114b58f8742f4a1667822dd64d2b01d7f21a19544b3d32e4e09611d5560")))
    if cap in (482,494,537,574):
        exp_mode = ("P1_STAGE1_HF5_U431_U574_OVERNIGHT_UPRIGHT_STAGE1_LIFTOFF" if is_430 else ("P1_STAGE1_HF5_U426_U537_OVERNIGHT_UPRIGHT_STAGE1_LIFTOFF" if is_425 else ("P1_STAGE1_HF5_U383_U494_OVERNIGHT_UPRIGHT_STAGE1_LIFTOFF" if is_382 else "P1_STAGE1_HF5_U371_U482_OVERNIGHT_UPRIGHT_STAGE1_LIFTOFF")))
        assert plan["mode"]==exp_mode and budget["start_unroll"]==st_u and end==cap
        ov=plan["overnight_contract"]; assert ov["max_unroll"]==cap and ov["finish_reserve_s"]==900
    else:
        exp_mode = ("P1_STAGE1_HF5_U431_U478_UPRIGHT_STAGE1_LIFTOFF" if is_430 else ("P1_STAGE1_HF5_U426_U473_UPRIGHT_STAGE1_LIFTOFF" if is_425 else ("P1_STAGE1_HF5_U383_U430_UPRIGHT_STAGE1_LIFTOFF" if is_382 else "P1_STAGE1_HF5_U371_U418_UPRIGHT_STAGE1_LIFTOFF")))
        exp_cps = ([446,462,478] if is_430 else ([441,457,473] if is_425 else ([398,414,430] if is_382 else [386,402,418])))
        assert plan["mode"]==exp_mode and budget["start_unroll"]==st_u and end==cap
        assert "overnight_contract" not in plan and budget["durable_checkpoints_unrolls"]==exp_cps
    assert plan["parent_resume_ref"]["reviewed_u430_osj_final" if is_430 else ("reviewed_u425_best" if is_425 else ("reviewed_u382_best" if is_382 else "reviewed_u370_hold"))]
    assert c["start_param_sha256"]==exp_sp
    for retired in ("low_head_penalty_treatment","whole_body_reward_treatment","u160_transfer_treatment","u176_coord_height_treatment","loaded_lift_potential_treatment"):
        assert retired not in plan
    s1=plan["stage1_liftoff_treatment"]
    assert s1["resume_from_exact_final_u430_osj" if is_430 else ("resume_from_exact_best_u425" if is_425 else ("resume_from_exact_best_u382" if is_382 else "resume_from_exact_u370"))]
    assert s1["zeroes_soft_symmetry_body"] and s1["zeroes_soft_symmetry_waist"]
    assert s1["critic_warmup_unrolls"]==0 and s1["lr_reset"]==1e-4 and s1["std_bounds"] in ([0.15,0.65],[0.15,1.0])
    if is_430:
        assert s1["std_bounds"]==[0.15,0.65] and s1["parent_final_checkpoint"]["plan_sha256"]=="a901d583109e9beccaddb03a1c0d3cd6e99693ad894a4e9700465739e0eaf3c9"
    elif is_425:
        assert s1["std_bounds"]==[0.15,0.65] and s1["parent_best_checkpoint"]["plan_sha256"]=="f56c8cd1c9038d230d2e209354fe2f8e05a519c8bde80434fca3bfcab39e4476"
    elif is_382:
        assert s1["std_bounds"]==[0.15,0.65] and s1["parent_best_checkpoint"]["plan_sha256"]=="b736bfff301bad2aad88f7382b2f2d69998dbf19a7efc57232f64fad98a2150f"
    else:
        assert s1["consumed_prior_headstand_run"]["plan_sha256"]=="fe446775384c9867327663488c5f4c673cfea09086e6555964cb8edccd7a20cf"
    assert s1["per_stratum_gae_advantage_normalization"] and s1["bounded_exact_negative_unroll_retry"]["enabled"]
    assert s1["dual_matched_evaluation"]["enabled"]
    actual=c["completed_unrolls"]
    if cap in (482,494,537,574) or (is_430 and actual<cap):
        assert st_u<actual<=end
        if actual<end:
            if (p/"early_stop_stable_getup.json").is_file():
                es=json.loads((p/"early_stop_stable_getup.json").read_bytes())
                assert es["actual_end_unroll"]==actual and es["planned_cap"]==cap and es["reason"]=="stable_getup_early_stop"
            else:
                stop=json.loads((p/"overnight_stop.json").read_bytes())
                assert stop["actual_end_unroll"]==actual and stop["planned_cap"]==cap
                assert stop["deadline_epoch"]==ov["deadline_epoch"] and stop["remaining_s"]<=900
        end=actual
        budget=dict(budget,max_transitions=end*262144,max_ppo_updates=end*20,
            max_history_updates=((end+19)//20)*20,max_rma_counter=end+(end+19)//20,
            expected_normalizer_update_steps=1+end*32,
            durable_checkpoints_unrolls=sorted(set(n for n in budget["durable_checkpoints_unrolls"] if n<=end)|{end}))
    else:
        assert actual==cap
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_final_u430_osj" if is_430 else ("resume_from_exact_best_u425" if is_425 else ("resume_from_exact_best_u382" if is_382 else "resume_from_exact_u370"))] and kl["kl_target"]==.008 and kl["per_stratum_gae_advantage_normalization"]
    v=json.loads((p/f"u{st_u+1}_stage1_liftoff_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert v["per_stratum_gae_verified"] and not any(v["row_conservation_violations"].values())
    assert v["stage1_liftoff_treatment"]==s1 and v["u240_b_kl_treatment"]==kl
    assert v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0 and v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    retries=c["unroll_retry_ledger"]; assert len(retries)<=6 and c["run_discarded_retry_unrolls"]==len(retries)
    assert c["run_collected_unrolls"]==c["run_completed_unrolls"]+len(retries)
    bcp=json.loads((p/"cp_best_receipt.json").read_bytes()); assert (st_u+1)<=bcp["unroll"]<=end
    for fk,rk in (("file","receipt"),("collector_file","collector_receipt")):
        bn=bcp[fk]; assert Path(bn).name==bn
        bp=p/bn; assert bp.is_file() and not bp.is_symlink()
        bd=bp.read_bytes(); assert len(bd)==bcp[rk]["bytes"] and hashlib.sha256(bd).hexdigest()==bcp[rk]["sha256"]
    er=json.loads((p/"eval_report.json").read_bytes())
    ber=json.loads((p/"best_checkpoint_eval_report.json").read_bytes())
    btr_p=p/"best_checkpoint_eval_trajectories.npz"; assert btr_p.is_file() and not btr_p.is_symlink()
    assert hashlib.sha256(btr_p.read_bytes()).hexdigest()==ber["eval_trajectories_receipt"]["sha256"]
    assert (er["stage1_liftoff_review"]["ok"] and ber["stage1_liftoff_review"]["ok"]) or c["status"]=="HOLD_EVAL_TECHNICAL"
    assert er["best_vs_final_eval_comparison"]==ber["best_vs_final_eval_comparison"]==c["best_vs_final_eval_comparison"]
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(st_u+1,end+1))
    std_hi = 0.65 if (is_382 or is_425 or is_430) else 1.0
    for u in unrolls:
        assert not bool(u["critic_only_warmup"])
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert 0.15-1e-6<=u["action_std"]["min"]<=u["action_std"]["max"]<=std_hi+1e-6
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap==256:
    assert plan["mode"]=="P1_STAGE1_HF5_U241_U256_B_RESUME" and end==256 and budget["start_unroll"]==240
    assert budget["durable_checkpoints_unrolls"]==[244,248,252,256]
    assert plan["parent_resume_ref"]["reviewed_u240_b_hold"]
    assert c["start_param_sha256"]=="242149f22df3940212a5107211a4254ac11b2e963b08726a45ac403cf8da42de"
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_u240_b"] and kl["kl_target"]==.008
    v=json.loads((p/"u241_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert v["u240_b_kl_treatment"]==kl and v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0
    assert v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    assert c["run_committed_ppo_updates"]==320 and c["run_committed_history_updates"]==20
    er=json.loads((p/"eval_report.json").read_bytes())
    assert er["transfer_review"]["ok"] or c["status"]=="HOLD_EVAL_TECHNICAL"
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(241,257))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap==320 and budget["start_unroll"]!=280:
    assert plan["mode"]=="P1_STAGE1_HF5_U257_U320_B_CONTINUE" and end==320 and budget["start_unroll"]==256
    assert budget["durable_checkpoints_unrolls"]==[264,272,280,288,296,304,312,320]
    assert plan["parent_resume_ref"]["reviewed_u256_complete"]
    assert c["start_param_sha256"]=="398472917115d02836404f4381f5775562f3a6238c1b89dec7632f17479b14fb"
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_u256"] and kl["kl_target"]==.008
    v=json.loads((p/"u257_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert v["u240_b_kl_treatment"]==kl and v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0
    assert v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    assert c["run_committed_ppo_updates"]==1280 and c["run_committed_history_updates"]==60
    er=json.loads((p/"eval_report.json").read_bytes())
    assert er["transfer_review"]["ok"] or c["status"]=="HOLD_EVAL_TECHNICAL"
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(257,321))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap==320 and budget["start_unroll"]==280:
    assert plan["mode"]=="P1_STAGE1_HF5_U281_U320_B_RESUME" and end==320 and budget["start_unroll"]==280
    assert budget["durable_checkpoints_unrolls"]==[288,296,304,312,320]
    assert plan["parent_resume_ref"]["reviewed_u280_hold"]
    assert c["start_param_sha256"]=="4f5540a1e1307f415a4647a701fddaae2293aecda17525b59b39c1380bdb5c8d"
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_u280"] and kl["kl_target"]==.008
    v=json.loads((p/"u281_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert v["u240_b_kl_treatment"]==kl and v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0
    assert v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    assert c["run_committed_ppo_updates"]==800 and c["run_committed_history_updates"]==40
    er=json.loads((p/"eval_report.json").read_bytes())
    assert er["transfer_review"]["ok"] or c["status"]=="HOLD_EVAL_TECHNICAL"
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(281,321))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap==352 and budget["start_unroll"]==320:
    assert plan["mode"]=="P1_STAGE1_HF5_U321_U352_LLP" and end==352 and budget["start_unroll"]==320
    assert budget["durable_checkpoints_unrolls"]==[328,336,344,352]
    assert plan["parent_resume_ref"]["reviewed_u320_complete"]
    assert c["start_param_sha256"]=="19c61a57cf2a53316481fe7162d9cdf214890e4cd4a16c94e87da36161a7ec2e"
    llp=plan["loaded_lift_potential_treatment"]; assert llp["resume_from_exact_u320"] and llp["replaces_binary_delta_base_height"]
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_u320"] and kl["kl_target"]==.008
    v=json.loads((p/"u321_loaded_lift_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert v["loaded_lift_potential_treatment"]==llp and v["u240_b_kl_treatment"]==kl
    assert v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0 and v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    assert c["run_committed_ppo_updates"]==640 and c["run_committed_history_updates"]==40
    er=json.loads((p/"eval_report.json").read_bytes())
    assert er["transfer_review"]["ok"] or c["status"]=="HOLD_EVAL_TECHNICAL"
    assert er["transfer_review"]["loaded_lift_potential"]
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(321,353))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap==384 and budget["start_unroll"]==352:
    assert plan["mode"]=="P1_STAGE1_HF5_U353_U384_STAGE1_LIFTOFF" and end==384 and budget["start_unroll"]==352
    assert budget["durable_checkpoints_unrolls"]==[360,368,376,384]
    assert plan["parent_resume_ref"]["reviewed_u352_complete"]
    assert c["start_param_sha256"]=="800f36276b9dec1e309da9db932c93934ee3fd470755d5a08b8402438d5e97cc"
    for retired in ("low_head_penalty_treatment","whole_body_reward_treatment","u160_transfer_treatment","u176_coord_height_treatment","loaded_lift_potential_treatment"):
        assert retired not in plan
    s1=plan["stage1_liftoff_treatment"]; assert s1["resume_from_exact_u352"] and s1["zeroes_soft_symmetry_body"] and s1["zeroes_soft_symmetry_waist"]
    assert s1["critic_warmup_unrolls"]==4 and s1["std_bounds"]==[0.15,1.0]
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_u352"] and kl["kl_target"]==.008
    v=json.loads((p/"u353_stage1_liftoff_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert v["stage1_liftoff_treatment"]==s1 and v["u240_b_kl_treatment"]==kl
    assert v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0 and v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    assert c["run_committed_ppo_updates"]==640 and c["run_committed_history_updates"]==40
    er=json.loads((p/"eval_report.json").read_bytes())
    assert er["stage1_liftoff_review"]["ok"] or c["status"]=="HOLD_EVAL_TECHNICAL"
    assert er["stage1_liftoff_review"]["stage1_liftoff"] and er["stage1_liftoff_review"]["stage1_nosym"]
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(353,385))
    assert [bool(u["critic_only_warmup"]) for u in unrolls]==([True]*4+[False]*28)
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert 0.15-1e-6<=u["action_std"]["min"]<=u["action_std"]["max"]<=1.0+1e-6
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
if cap==344:
    assert plan["mode"]=="P1_STAGE1_HF5_U232_OVERNIGHT_PPO" and budget["start_unroll"]==232 and end==344
    ov=plan["overnight_contract"]; assert ov["max_unroll"]==344 and ov["finish_reserve_s"]==600
    assert plan["parent_resume_ref"]["reviewed_u232_training_parent"]
    assert c["start_param_sha256"]=="de6fea277d57a2bd0eb72f74133efe63a75d708e4904f019b752301cb02327d3"
    actual=c["completed_unrolls"]; assert 232<actual<=end
    if actual<end:
        stop=json.loads((p/"overnight_stop.json").read_bytes())
        assert stop["actual_end_unroll"]==actual and stop["planned_cap"]==344
        assert stop["deadline_epoch"]==ov["deadline_epoch"] and stop["remaining_s"]<=600
    end=actual
    budget=dict(budget,max_transitions=end*262144,max_ppo_updates=end*20,
        max_history_updates=((end+19)//20)*20,max_rma_counter=end+(end+19)//20,
        expected_normalizer_update_steps=1+end*32,
        durable_checkpoints_unrolls=sorted(set(n for n in budget["durable_checkpoints_unrolls"] if n<=end)|{end}))
    kl=plan["u240_b_kl_treatment"]; assert kl["resume_from_exact_u232"] and kl["kl_target"]==.008
    v=json.loads((p/"u233_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert v["u240_b_kl_treatment"]==kl and v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0
    er=json.loads((p/"eval_report.json").read_bytes())
    assert er["transfer_review"]["ok"] or c["status"]=="HOLD_EVAL_TECHNICAL"
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(233,end+1))
    for u in unrolls:
        pm=u["ppo_metrics"]; assert pm["updates"]==20 and u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
if cap==160:
    assert end in (144,160) and budget["start_unroll"]==end-16
    assert plan["whole_body_reward_treatment"]["scope"]=="U129_through_U160"
if cap==176:
    assert end==176 and budget["start_unroll"]==160 and budget["durable_checkpoints_unrolls"]==[168,176]
    assert plan["u160_transfer_treatment"]["actual_reward"] and plan["u160_transfer_treatment"]["no_frozen_replay"]
    v=json.loads((p/"u161_transfer_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert json.loads((p/"eval_report.json").read_bytes())["transfer_review"]["ok"]
if cap==192:
    assert end==192 and budget["start_unroll"]==176 and budget["durable_checkpoints_unrolls"]==[184,192]
    assert plan["u176_coord_height_treatment"]["alpha"]==.30 and plan["u176_coord_height_treatment"]["no_frozen_replay"]
    v=json.loads((p/"u177_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert json.loads((p/"eval_report.json").read_bytes())["transfer_review"]["ok"]
if cap==208:
    assert end==208 and budget["start_unroll"]==192 and budget["durable_checkpoints_unrolls"]==[200,208]
    assert plan["u176_coord_height_treatment"]["alpha"]==.30 and plan["u176_coord_height_treatment"]["no_frozen_replay"]
    v=json.loads((p/"u193_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert json.loads((p/"eval_report.json").read_bytes())["transfer_review"]["ok"]
if cap==224:
    assert end==224 and (budget["start_unroll"],budget["durable_checkpoints_unrolls"]) in ((208,[216,224]),(220,[224]))
    assert plan["u176_coord_height_treatment"]["alpha"]==.30 and plan["u176_coord_height_treatment"]["no_frozen_replay"]
    v=json.loads((p/("u%d_coord_height_pre_sgd_validation.json" % (budget["start_unroll"]+1))).read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert json.loads((p/"eval_report.json").read_bytes())["transfer_review"]["ok"]
if cap==240:
    assert end==240 and budget["start_unroll"]==224 and budget["durable_checkpoints_unrolls"]==[232,240]
    assert plan["u176_coord_height_treatment"]["alpha"]==.30 and plan["u176_coord_height_treatment"]["no_frozen_replay"]
    v=json.loads((p/"u225_coord_height_pre_sgd_validation.json").read_bytes())
    assert v["ok"] and v["same_training_rollout"] and v["optimizer_updates"]==0 and v["rows"]==262144
    assert not any(v["row_conservation_violations"].values())
    assert json.loads((p/"eval_report.json").read_bytes())["transfer_review"]["ok"]
    kl=plan["u240_b_kl_treatment"]
    assert plan["mode"]=="P1_STAGE1_HF5_DIRECT_GAUSSIAN_PPO_EXTEND_U225_U240_B"
    assert kl["experiment"]=="U240-B" and kl["learner_change"]=="adaptive_lr_input_only_max_valid_stratum_mean_kl"
    assert kl["reference_plan_sha256"]=="79425884a90036bcb77eea9eee11e7f03b820611a0b98647a32428cffe7f382c"
    assert kl["kl_target"]==.008 and kl["resume_from_exact_u224"] and v["u240_b_kl_treatment"]==kl
    assert v["valid_fallen_rows"]>0 and v["valid_standing_rows"]>0 and v["valid_fallen_rows"]+v["valid_standing_rows"]==262144
    unrolls=json.loads((p/"training_metrics.json").read_bytes())["unrolls"]
    assert [u["unroll"] for u in unrolls]==list(range(225,241))
    for u in unrolls:
        pm=u["ppo_metrics"]
        assert u["per_stratum_kl_clip_note"]=="valid_count_weighted_stratum_means_per_minibatch"
        assert abs(pm["kl_control_max"]-max(pm["kl_fallen_max"],pm["kl_standing_max"]))<=1e-6
        assert pm["kl_control_mean"]+1e-6>=max(pm["kl_fallen"],pm["kl_standing"])
        assert 0<=pm["kl_control_above_2target_frac"]<=1
        assert 1e-5-1e-12<=pm["lr_min_observed"]<=pm["lr_max_observed"]<=1e-2+1e-12
        assert pm["updates"]==20
assert c["completed_unrolls"]==end and c["committed_ppo_trained_rows"]==budget["max_transitions"]
assert c["committed_ppo_updates"]==budget["max_ppo_updates"] and c["committed_history_updates"]==budget["max_history_updates"]
assert c["rma_counter"]==budget["max_rma_counter"] and c["normalizer_updates"]==budget["expected_normalizer_update_steps"]
for n in budget["durable_checkpoints_unrolls"]:
    rec=json.loads((p/f"cp_u{n}_receipt.json").read_bytes()); assert rec==c["checkpoints"][f"U{n}"]
    for field, receipt in (("file","receipt"),("collector_file","collector_receipt")):
        name=rec[field]; assert Path(name).name==name
        path=p/name; assert path.is_file() and not path.is_symlink()
        data=path.read_bytes(); assert len(data)==rec[receipt]["bytes"] and hashlib.sha256(data).hexdigest()==rec[receipt]["sha256"]
    assert rec["collector_receipt"]["obs_oldest_old_history_saved"]
assert (p/"eval_report.json").is_file() and (p/"eval_trajectories.npz").is_file()
' "$slot" || fail EXTEND_COMPLETE_ARTIFACT_MISSING
     elif [[ $mode == resume-run ]]; then
       [[ -f "$slot/eval_report.json" && -f "$slot/eval_trajectories.npz" && -f "$slot/cp_u6_0192_1572864.npz" && -f "$slot/cp_u6_0192_1572864_collector.npz" && -f "$slot/cp_u6_receipt.json" && -f "$slot/cp_u8_0256_2097152.npz" && -f "$slot/collector_state_resume.npz" && -f "$slot/cp_u8_receipt.json" ]] || fail RESUME_COMPLETE_ARTIFACT_MISSING
     else
       [[ -f "$slot/eval_report.json" && -f "$slot/eval_trajectories.npz" && -f "$slot/cp_u2_0064_524288.npz" && -f "$slot/cp_u2_0064_524288_collector.npz" && -f "$slot/cp_u2_receipt.json" && -f "$slot/cp_u4_0128_1048576.npz" && -f "$slot/cp_u4_0128_1048576_collector.npz" && -f "$slot/cp_u4_receipt.json" && -f "$slot/cp_u8_0256_2097152.npz" && -f "$slot/collector_state_resume.npz" && -f "$slot/cp_u8_receipt.json" ]] || fail RUN_COMPLETE_ARTIFACT_MISSING
     fi
   fi
 fi
fi
exit "$rc"
