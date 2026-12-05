#!/usr/bin/env bash
# M42-CAP R6B.4-R1 distinct one-use paired M30 diagnostic; never PPO training.
set -u -o pipefail
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$1
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m42_cap_r6b4_r1
log=${out}_outer.log
receipt=${out}_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 71
exec 8>"$receipt" || exit 72
set +C
(
  set -e
  printf '===== CAP1 R6B4-R1 PAIRED M30 DIAGNOSTIC =====\nEXPECTED_HEAD=%s\n' "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled && -z $(git status --porcelain --untracked-files=no) ]] || exit 67
  git fetch origin experiment/b1-hardware-scaled && [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]] && git merge --ff-only "$expected" || exit 68
  [[ $(git rev-parse HEAD) == "$expected" && $(git diff --name-only HEAD^ HEAD) == G1_RESEARCH_RULES.md ]] || exit 69
  grep -q '^H4IARL_CAP1_R6B4_R1_GO: ' G1_RESEARCH_RULES.md || exit 70
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_disable_hlo_passes=scatter_determinism_expander'
  ulimit -c 0
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -m unittest research.active_recovery.cap1.test_r6b4_diagnostic research.active_recovery.cap1.test_checkpoint.Tests.test_extended_storage_persist_and_reader research.active_recovery.cap1.test_checkpoint.Tests.test_extended_storage_exact_boundary
  bash -n m463_iarl_cap1_r6b4_r1_launcher.sh
  timeout --signal=TERM --kill-after=20s 3600s "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -c 'from research.active_recovery.cap1.r6b4_diagnostic import main;main()' \
    --expected-head "$expected" \
    --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
    --restore-report m462_runs/typed_restore_20261120_162901.json \
    --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
  printf 'CAP1_R6B4_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$out" "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
out,log=map(Path,sys.argv[1:3]);head=sys.argv[3];rc,tee=map(int,sys.argv[4:])
def read(p,cap=256*1024):
    return p.read_bytes() if p.is_file() and not p.is_symlink() and p.stat().st_size<=cap else b''
def sha(x):return hashlib.sha256(x).hexdigest() if x else None
def file_sha(p,cap):
    if not p.is_file() or p.is_symlink() or p.stat().st_size>cap:return None
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
n=log.stat().st_size;data=read(log,16*1024**2)
report=read(out/'report.json');attempt=read(out/'attempt.json',65536);stop=read(out/'stop.json')
manifest=read(out/'r6b4_raw_manifest.json',65536)
trace_pin=file_sha(out/'r6b4_trace.npz',16*1024**2)
raw_pin=file_sha(out/'r6b4_raw.npy',208*1024**2)
fail_pin=file_sha(out/'r6b4_lc_failure.npz',4*1024**2)
try:
    failure=json.loads(stop).get('lc_row_replay',{}) if stop else {}
    failure_bound=bool(fail_pin and failure.get('bundle')=='r6b4_lc_failure.npz' and failure.get('bundle_sha256')==fail_pin and failure.get('bundle_bytes')==(out/'r6b4_lc_failure.npz').stat().st_size)
except (ValueError,TypeError,AttributeError,OSError):failure_bound=False
try:
    r=json.loads(report);a=json.loads(attempt);m=json.loads(manifest)
    gpu=r['gpu']['sampled'];raw=r['independent_raw'];auth=r['authorization'];scope=r['scope']
    valid=(r['status'] in ('DIRECTIONAL_EVIDENCE_ONLY','DIAGNOSTIC_HOLD','DIAGNOSTIC_INCONCLUSIVE')
        and r['status']==r['diagnostic_decision']['status']
        and r['qualification']=='DESCRIPTIVE_ONLY'
        and r['release_head']==a['release_head']==m['release_head']==head and auth==a['authorization']
        and auth['id']=='H4IARL_CAP1_R6B4_R1_GO' and auth['output']==str(out)
        and scope==auth['scope'] and scope['native_steps']==r['physical_transitions']==155648
        and scope['reset_lanes']==128 and scope['ticks']==608 and scope['arms']==2
        and scope['optimizer_updates']==scope['normalizer_updates']==r['optimizer_updates']==r['normalizer_updates']==r['production_optimizer_updates']==r['production_committed_rollouts']==0
        and r['attempt_sha256']==m['attempt_sha256']==sha(attempt)
        and r['training_authorized'] is r['promotion_authorized'] is False
        and r['typed_payload_unchanged'] is True and r['typed_parent_verified'] is True
        and r['diagnostic_decision']['learning_verified'] is r['diagnostic_decision']['production_release_ready'] is False
        and raw['native_live_flags_recomputed'] is True and raw['full_actor_replay_verified'] is False
        and m['numeric_sha256']==auth['numeric']['sha256']
        and r['raw_manifest_sha256']==sha(manifest)
        and r['trace_sha256']==m['trace_sha256']==trace_pin and trace_pin is not None
        and raw['raw_sha256']==m['raw_sha256']==raw_pin and raw_pin is not None
        and gpu['samples']>0 and gpu['total_mib']==12288 and 0<=gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors']
        and data.splitlines().count(b'CAP1_R6B4_PAIRED_TICK 608')==1)
except (ValueError,KeyError,TypeError,RuntimeError):valid=False
ok=(rc==tee==0 and valid and not (out/'r6b4_lc_failure.npz').exists() and not stop and not (out/'stop.json').exists() and bool(data)
    and data.splitlines().count(b'CAP1_R6B4_HOST_EXIT_OK')==1
    and data.splitlines().count(('CAP1_R6B4_RESULT '+str(sha(report))).encode())==1)
h=hashlib.sha256()
with log.open('rb') as f:
    for block in iter(lambda:f.read(1024**2),b''):h.update(block)
v=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',release_head=head,outer_rc=rc,tee_rc=tee,
    stored_log_bytes=n,outer_log_sha256=h.hexdigest(),report_sha256=sha(report),
    attempt_sha256=sha(attempt),stop_sha256=sha(stop),raw_manifest_sha256=sha(manifest),
    trace_sha256=trace_pin,raw_sha256=raw_pin,lc_failure_sha256=fail_pin,lc_failure_bound=bool(failure_bound),training_authorized=False,promotion_authorized=False)
print(json.dumps(v,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'CAP1_R6B4_OUTER_RC=%s\nCAP1_R6B4_TEE_RC=%s\nCAP1_R6B4_RECEIPT_RC=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
