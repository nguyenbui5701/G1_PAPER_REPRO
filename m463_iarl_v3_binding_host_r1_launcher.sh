#!/usr/bin/env bash
# H4-M39-R5A-R1 IARL-V3 corrected host-only outer capture. NO RUNTIME.
set -u -o pipefail
# Host-only entry uses the same pinned overlays; no runtime marker or dispatch.
if [[ ${1-} == --host ]]; then
  shift
  [[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
  expected=$1
  cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
  out=m463_runs/m470_h4_m39_iarl_v3_binding_r1.json
  log=${out%.json}_outer.log
  receipt=${out%.json}_outer.receipt.json
  [[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
  set -C
  exec 9>"$log" || exit 67
  exec 8>"$receipt" || exit 68
  set +C
  (
    set -e
    printf '===== IARL-V3 R5A FOCUSED BINDING PREFLIGHT =====\n'
    [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled ]]
    [[ -z $(git status --porcelain --untracked-files=no) ]]
    git fetch origin experiment/b1-hardware-scaled
    [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]]
    git merge --ff-only "$expected"
    [[ $(git rev-parse HEAD) == "$expected" ]]
    [[ -z $(git status --porcelain --untracked-files=no) ]]
    root=$(pwd -P); base=$(dirname "$root")
    export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
    unset LD_LIBRARY_PATH PYTHONHOME
    export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
    timeout --signal=TERM --kill-after=20s 900s "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -c 'import runpy;runpy.run_module("research.active_recovery.v3.qualify",run_name="__main__")' --expected-head "$expected" \
      --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
      --restore-report m462_runs/typed_restore_20261120_162901.json \
      --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
    printf 'IARL_V3_BINDING_HOST_EXIT_OK\n'
  ) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
  rcs=("${PIPESTATUS[@]}")
  exec 9>&-
  python3 - "$out" "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
p,log=map(Path,sys.argv[1:3]);head=sys.argv[3];rc,tee=map(int,sys.argv[4:])
data=log.read_bytes();raw=p.read_bytes() if p.is_file() and not p.is_symlink() and p.stat().st_size<=65536 else b''
sha=hashlib.sha256(raw).hexdigest() if raw else None
ok=(rc==tee==0 and bool(raw) and bool(data) and
    data.splitlines().count(b'IARL_V3_BINDING_HOST_EXIT_OK')==1 and
    data.splitlines().count(('IARL_V3_FOCUSED_BINDING_PASS '+str(sha)).encode())==1)
r=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',source_head=head,outer_rc=rc,tee_rc=tee,
       stored_log_bytes=len(data),outer_log_sha256=hashlib.sha256(data).hexdigest(),
       host_report_sha256=sha,zero_native_execution=True if ok else None,promotion_authorized=False)
print(json.dumps(r,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
  receipt_rc=$?
  exec 8>&-
  cat -- "$receipt"
  printf 'IARL_V3_BINDING_OUTER_RC=%s\nIARL_V3_BINDING_TEE_RC=%s\nIARL_V3_BINDING_RECEIPT_RC=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
  if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
  exit 0
fi
printf 'STOP: host-only launcher; no runtime route\n' >&2
exit 64
