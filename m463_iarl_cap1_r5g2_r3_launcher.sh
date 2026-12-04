#!/usr/bin/env bash
# M42-CAP1 R5G.2-R3 distinct one-use generated collection diagnostic, not PPO training.
set -u -o pipefail
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$1
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m42_cap1_r5g2_r3
log=${out}_outer.log
receipt=${out}_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 71
exec 8>"$receipt" || exit 72
set +C
(
  set -e
  printf '===== CAP1 R5G2 GENERATED COLLECTION =====\nEXPECTED_HEAD=%s\n' "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled && -z $(git status --porcelain --untracked-files=no) ]] || exit 67
  git fetch origin experiment/b1-hardware-scaled && [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]] && git merge --ff-only "$expected" || exit 68
  [[ $(git rev-parse HEAD) == "$expected" && $(git diff --name-only HEAD^ HEAD) == G1_RESEARCH_RULES.md ]] || exit 69
  grep -q '^H4IARL_CAP1_R5G2_R3_GO: ' G1_RESEARCH_RULES.md || exit 70
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_disable_hlo_passes=scatter_determinism_expander'
  ulimit -c 0
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -m unittest research.active_recovery.cap1.test_r5g2_admission research.active_recovery.cap1.test_r5g2_scan
  bash -n m463_iarl_cap1_r5g2_r3_launcher.sh
  timeout --signal=TERM --kill-after=20s 1800s "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -c 'from research.active_recovery.cap1.r5g2_scan import main;main()' \
    --expected-head "$expected" \
    --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
    --restore-report m462_runs/typed_restore_20261120_162901.json \
    --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
  printf 'CAP1_R5G2_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$out" "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
out,log=map(Path,sys.argv[1:3]);head=sys.argv[3];rc,tee=map(int,sys.argv[4:])
def read(p):
    return p.read_bytes() if p.is_file() and not p.is_symlink() and p.stat().st_size<=256*1024 else b''
def sha(x):return hashlib.sha256(x).hexdigest() if x else None
n=log.stat().st_size;data=log.read_bytes() if n<=16*1024**2 else b''
report=read(out/'report.json');attempt=read(out/'attempt.json');stop=read(out/'stop.json');precheck=read(out/'actual_precheck.json')
try:
    r=json.loads(report);a=json.loads(attempt)
    gpu=r['gpu']['sampled']; w=json.loads(precheck)
    raw=out/'cap1_experience_01.npz'
    descriptor=out/'diagnostic_raw_descriptor.json'
    def file_sha(p):
        if not p.is_file() or p.is_symlink() or p.stat().st_size>48*1024**2:return None
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024**2),b''):h.update(b)
        return h.hexdigest()
    valid=(r['status'] in ('GENERATED_COLLECTION_PASS','GENERATED_COLLECTION_COVERAGE_HOLD')
        and r['release_head']==a['release_head']==head and r['authorization']==a['authorization']
        and r['authorization']['id']=='H4-M42-CAP1-R5G2-R3' and r['authorization']['output']==str(out)
        and r['scope']==r['authorization']['scope'] and r['scope']['native_steps']==262144
        and r['scope']['optimizer_updates']==r['production_optimizer_updates']==r['production_committed_rollouts']==0
        and r['attempt_sha256']==sha(attempt) and r['physical_transitions']==262144
        and r['training_authorized'] is r['promotion_authorized'] is r['production_scan_executed'] is False
        and r['production_peak_vram_verified'] is r['production_native_scheduler_verified'] is False
        and r['generated_scan_executed'] is r['actual_transition_provenance_verified'] is True
        and r['actual_precheck_sha256']==sha(precheck) and w['valid'] is True
        and all(w['checks'].values()) and len(w['checks'])==15
        and w['training_authorized'] is False and w['optimizer_updates']==0
        and w['release_head']==head and w['attempt_sha256']==sha(attempt)
        and r['raw']['diagnostic_only'] is True and r['raw']['online_rows']==4096
        and r['raw']['sha256']==file_sha(raw) and r['raw_descriptor_sha256']==file_sha(descriptor)
        and r['protected_rows']==245760 and r['learning_rows']==16384
        and gpu['samples']>0 and gpu['total_mib']==12288 and 0<=gpu['peak_used_mib']<.95*12288 and not gpu['sampler_errors']
        and all(data.splitlines().count(x)==1 for x in (b'CAP1_R5G2_SCAN_BEGIN',b'CAP1_R5G2_SCAN_SYNC_DONE',b'CAP1_R5G2_V4_READBACK_OK')))
except (ValueError,KeyError,TypeError,RuntimeError):valid=False
ok=(rc==tee==0 and valid and not stop and not (out/'stop.json').exists() and bool(data) and data.splitlines().count(b'CAP1_R5G2_HOST_EXIT_OK')==1 and data.splitlines().count(('CAP1_R5G2_RESULT '+str(sha(report))).encode())==1)
h=hashlib.sha256()
with log.open('rb') as f:
    for block in iter(lambda:f.read(1024**2),b''):h.update(block)
v=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',release_head=head,outer_rc=rc,tee_rc=tee,stored_log_bytes=n,outer_log_sha256=h.hexdigest(),report_sha256=sha(report),attempt_sha256=sha(attempt),stop_sha256=sha(stop),actual_precheck_sha256=sha(precheck),training_authorized=False,promotion_authorized=False)
print(json.dumps(v,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'CAP1_R5G2_OUTER_RC=%s\nCAP1_R5G2_TEE_RC=%s\nCAP1_R5G2_RECEIPT_RC=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
