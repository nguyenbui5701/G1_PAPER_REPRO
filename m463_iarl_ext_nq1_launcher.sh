#!/usr/bin/env bash
# NQ1 -- requires separate exact root-only Owner GO; no PPO.
set -u -o pipefail
if [[ $# == 1 && $1 == --describe ]]; then
  cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
  [[ $(git symbolic-ref --short HEAD) == experiment/iarl-v1-recovery ]] || exit 65
  [[ -z $(git status --porcelain --untracked-files=no) ]] || exit 65
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  exec "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.nq1 describe
fi
if [[ $# != 1 || ! $1 =~ ^[0-9a-f]{40}$ ]]; then
  printf 'STOP: exact authorized HEAD required\n' >&2; exit 64
fi
expected=$1
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
setup_env() {
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
}
out=m463_runs/m470_h4_iarl_v1_ext_nq1_r2
log=${out}_outer.log
receipt=${out}_outer.receipt.json
if [[ ! -d m463_runs || -L m463_runs || -e "$out" || -L "$out" || -e "$log" || -L "$log" || -e "$receipt" || -L "$receipt" ]]; then
  printf 'STOP: namespace not unused\n' >&2; exit 66
fi
set -C
exec 9>"$log" || exit 67
exec 8>"$receipt" || exit 68
set +C
(
  set -e
  finish() {
    local rc=$?
    trap - EXIT
    set +e
    printf '===== ARTIFACT INVENTORY =====\n'
    python3 - "$out" <<'PY'
import hashlib,sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.exists() and not p.is_symlink():
    print('NO_OUTPUT_DIRECTORY');raise SystemExit(0)
if not p.is_dir() or p.is_symlink():raise SystemExit(1)
total=0
for f in sorted(p.iterdir()):
    if not f.is_file() or f.is_symlink():raise SystemExit(1)
    n=f.stat().st_size;total+=n
    if total>96*1024**2:raise SystemExit(1)
    h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1024**2),b''):h.update(b)
    print('ARTIFACT_BYTES',n,h.hexdigest(),f)
for name in ('supervisor.terminal.json','supervisor.failed.json'):
    f=p/name
    if f.is_file() and not f.is_symlink():
        if f.stat().st_size>65536:raise SystemExit(1)
        print('===== '+name+' =====');print(f.read_text())
PY
    local irc=$?
    if (( rc == 0 && irc != 0 )); then rc=$irc; fi
    printf 'NQ1_OUTER_BODY_RC=%s\n' "$rc"
    exit "$rc"
  }
  trap finish EXIT
  printf '===== NQ1 PREFLIGHT =====\n'
  [[ $(git symbolic-ref --short HEAD) == experiment/iarl-v1-recovery ]]
  [[ -z $(git status --porcelain --untracked-files=no) ]]
  [[ $(git rev-parse HEAD) == "$expected" ]]
  [[ $(git diff --name-only HEAD^ HEAD) == G1_RESEARCH_RULES.md ]]
  setup_env
  "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m unittest -v research.active_recovery.test_nq1_core.TestIntegratedLegacy research.active_recovery.test_nq1_core.TestLegacyBindings research.active_recovery.test_nq1_core.TestNativeModuleBinding
  "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.nq1 supervisor \
    --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
    --restore-report m462_runs/typed_restore_20261120_162901.json \
    --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
  printf 'NQ1_SUPERVISOR_EXIT_OK_PENDING_SA_REVIEW\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
p=Path(sys.argv[1]);rc,tee=map(int,sys.argv[3:]);n=p.stat().st_size
data=p.read_bytes() if n<=16*1024**2 else b''
ok=(rc==tee==0 and n>0 and bool(data) and
    data.splitlines().count(b'NQ1_SUPERVISOR_EXIT_OK_PENDING_SA_REVIEW')==1 and
    data.splitlines().count(b'NQ1_OUTER_BODY_RC=0')==1 and
    b'NQ1_INDEPENDENT_READER_PASS' in data and b'===== supervisor.terminal.json =====' in data)
h=hashlib.sha256()
with p.open('rb') as f:
    for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
v=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',authorization_head=sys.argv[2],outer_rc=rc,tee_rc=tee,
       stored_log_bytes=n,outer_log_sha256=h.hexdigest(),promotion_authorized=False)
print(json.dumps(v,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'NQ1_OUTER_EXIT_CODE=%s\nNQ1_TEE_EXIT_CODE=%s\nNQ1_RECEIPT_EXIT_CODE=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
