#!/usr/bin/env bash
# M42-CAP1 source-only preflight. No CUDA/native/restore/optimizer dispatch.
set -u -o pipefail
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$1
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m42_cap1_integrated_source_qual.json
log=m463_runs/m470_h4_m42_cap1_integrated_source_qual_outer.log
receipt=m463_runs/m470_h4_m42_cap1_integrated_source_qual_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 67
exec 8>"$receipt" || exit 68
set +C
(
  set -e
  printf '===== IARL-CAP1 INTEGRATED SOURCE QUALIFICATION =====\n'
  printf 'EXPECTED_HEAD=%s\n' "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled ]]
  [[ -z $(git status --porcelain --untracked-files=no) ]]
  git fetch origin experiment/b1-hardware-scaled
  [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]]
  git merge --ff-only "$expected"
  [[ $(git rev-parse HEAD) == "$expected" ]]
  [[ -z $(git status --porcelain --untracked-files=no) ]]
  [[ $(git rev-parse HEAD:G1_RESEARCH_RULES.md) == ca01329f01796fccf3f2960453118feef2b4a4ee ]]
  root=$(pwd -P); base=$(dirname "$root")
  python3 - "$root" <<'PY'
import shutil,sys
from pathlib import Path
p=Path(sys.argv[1])/'m463_runs'
if shutil.disk_usage(p).free < 2*1024**3+16*1024**2:
    raise SystemExit('STOP: disk reserve')
PY
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  timeout --signal=TERM --kill-after=20s 900s "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.cap1.production --qualify-integrated-source --expected-head "$expected"
  printf 'CAP1_INTEGRATED_SOURCE_QUAL_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$out" "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
p,log=map(Path,sys.argv[1:3]);head=sys.argv[3];rc,tee=map(int,sys.argv[4:])
n=log.stat().st_size
data=log.read_bytes() if n<=16*1024**2 else b''
raw=p.read_bytes() if p.is_file() and not p.is_symlink() and p.stat().st_size<=256*1024 else b''
sha=hashlib.sha256(raw).hexdigest() if raw else None
try:
    report=json.loads(raw) if raw else {}
except (ValueError,UnicodeError):
    report={}
scope=(type(report) is dict and report.get('status')=='CAP1_INTEGRATED_SOURCE_PASS'
    and report.get('source_head')==head and report.get('compile_pass')==41
    and all(report.get(k) is True for k in ('zero_native_execution','zero_physical_transitions','zero_training_optimizer_updates'))
    and all(report.get(k) is False for k in ('training_authorized','promotion_authorized','production_native_scheduler_verified','production_typed_restore_verified','production_peak_vram_verified')))
ok=(rc==tee==0 and scope and bool(raw) and bool(data) and data.splitlines().count(b'CAP1_INTEGRATED_SOURCE_QUAL_HOST_EXIT_OK')==1 and
    data.splitlines().count(('CAP1_INTEGRATED_SOURCE_PASS '+str(sha)).encode())==1)
h=hashlib.sha256()
with log.open('rb') as f:
    for block in iter(lambda:f.read(1024**2),b''):h.update(block)
v=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',source_head=head,outer_rc=rc,tee_rc=tee,
       stored_log_bytes=n,outer_log_sha256=h.hexdigest(),host_report_sha256=sha,
       zero_native_execution=True if ok else None,zero_training_optimizer_updates=True if ok else None,
       training_authorized=False,promotion_authorized=False)
print(json.dumps(v,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'CAP1_INTEGRATED_SOURCE_QUAL_OUTER_RC=%s\nCAP1_INTEGRATED_SOURCE_QUAL_TEE_RC=%s\nCAP1_INTEGRATED_SOURCE_QUAL_RECEIPT_RC=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
