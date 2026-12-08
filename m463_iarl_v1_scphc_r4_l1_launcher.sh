#!/usr/bin/env bash
# R4-L1 exact one-use candidate PPO outer capture. Distinct Owner marker required.
set -u -o pipefail
if [[ $# != 1 || ! $1 =~ ^[0-9a-f]{40}$ ]]; then
    printf 'STOP: exact authorized HEAD required\n' >&2; exit 64
fi
expected=$1
launcher_path=$(readlink -f -- "$0") || exit 65
[[ -f "$launcher_path" && ! -L "$launcher_path" ]] || exit 65
loaded_sha=$(sha256sum -- "$launcher_path") || exit 65
loaded_sha=${loaded_sha%% *}
cd -- "$(dirname -- "$launcher_path")" || exit 65
out=m463_runs/m470_h4_iarl_v1_scphc_r4_l1
log=${out}_outer.log
receipt=${out}_outer.receipt.json
if [[ ! -d m463_runs || -L m463_runs || -e "$out" || -L "$out" || -e "$log" || -L "$log" || -e "$receipt" || -L "$receipt" ]]; then
    printf 'STOP: namespace not unused\n' >&2; exit 66
fi
# Reject a stale checkout, wrong marker, missing evidence or wrong bootstrap
# before creating either irreversible one-use outer file.
(
    set -e
    [[ $(git symbolic-ref --short HEAD) == experiment/iarl-v1-recovery ]]
    [[ -z $(git status --porcelain --untracked-files=no) ]]
    git fetch origin experiment/iarl-v1-recovery
    [[ $(git rev-parse refs/remotes/origin/experiment/iarl-v1-recovery) == "$expected" ]]
    git merge --ff-only "$expected"
    [[ $(git rev-parse HEAD) == "$expected" ]]
    current_sha=$(sha256sum -- "$launcher_path")
    [[ ${current_sha%% *} == "$loaded_sha" ]]
    [[ -z $(git status --porcelain --untracked-files=no) ]]
    [[ $(git diff --name-only HEAD^ HEAD) == G1_RESEARCH_RULES.md ]]
    [[ ! -e "$out" && ! -L "$out" ]]
    python3 -I - <<'PY'
import hashlib,json,re,shutil
from pathlib import Path
root=Path.cwd();raw=(root/'G1_RESEARCH_RULES.md').read_bytes()
lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw);prefix=b'H4IARL_V1_SCPHC_R4_L1_GO: '
if len(lines)!=1 or not lines[0].startswith(prefix):raise SystemExit('STOP: exact L1 marker absent')
a=json.loads(lines[0][len(prefix):]);p=root/'m463_iarl_v1_scphc_r4_l1_launcher.sh'
if a.get('authority')!='OWNER_APPROVED_BOUNDED_CANDIDATE_ONLY_LEARNING_BEFORE_B8' or a.get('empirical_b8_exception_approved') is not True:raise SystemExit('STOP: explicit Owner exception absent')
if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=a.get('launcher_sha256'):raise SystemExit('STOP: launcher identity')
if shutil.disk_usage(root/'m463_runs').free<2*1024**3+512*1024**2+64*1024**2:raise SystemExit('STOP: disk reserve')
print('SCPHC_R4_L1_MARKER_PREFLIGHT_PASS')
PY
    root=$(pwd -P);base=$(dirname "$root")
    [[ $(git rev-parse HEAD) == "$expected" ]]
    export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
    unset LD_LIBRARY_PATH PYTHONHOME PYTHONOPTIMIZE IARL_SCPHC_R4B5_R2 IARL_SCPHC_R4B5_ROLE IARL_V1_SCPHC_R4Q_CHILD_ROLE IARL_V1_SCPHC_R4Q_BOOTSTRAP_SHA256 IARL_V1_SCPHC_R4Q_R2_CHILD_ROLE IARL_V1_SCPHC_R4Q_R2_BOOTSTRAP_SHA256 IARL_V1_SCPHC_R4Q_R3_CHILD_ROLE IARL_V1_SCPHC_R4Q_R3_BOOTSTRAP_SHA256 IARL_V1_SCPHC_R4_L1_CHILD_ROLE IARL_V1_SCPHC_R4_L1_BOOTSTRAP_SHA256
    export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
    "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.scphc_r4_l1_dispatch preflight
)
preflight_rc=$?
if (( preflight_rc != 0 )); then
    printf 'STOP: read-only preflight; namespace not reserved by this launcher\n' >&2; exit 69
fi
# Export the same pinned environment for the supervisor; preflight used a subshell.
root=$(pwd -P);base=$(dirname "$root")
[[ $(git rev-parse HEAD) == "$expected" ]] || exit 69
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
unset LD_LIBRARY_PATH PYTHONHOME PYTHONOPTIMIZE IARL_SCPHC_R4B5_R2 IARL_SCPHC_R4B5_ROLE IARL_V1_SCPHC_R4Q_CHILD_ROLE IARL_V1_SCPHC_R4Q_BOOTSTRAP_SHA256 IARL_V1_SCPHC_R4Q_R2_CHILD_ROLE IARL_V1_SCPHC_R4Q_R2_BOOTSTRAP_SHA256 IARL_V1_SCPHC_R4Q_R3_CHILD_ROLE IARL_V1_SCPHC_R4Q_R3_BOOTSTRAP_SHA256 IARL_V1_SCPHC_R4_L1_CHILD_ROLE IARL_V1_SCPHC_R4_L1_BOOTSTRAP_SHA256
export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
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
        python3 -I - "$out" <<'PY'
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
    if total>512*1024**2:raise SystemExit(1)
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
        printf 'SCPHC_R4_L1_OUTER_BODY_RC=%s\n' "$rc"
        exit "$rc"
    }
    trap finish EXIT
    [[ $(git rev-parse HEAD) == "$expected" ]]
    printf '===== SCPHC R4-L1 integrated candidate PPO =====\n'
    export R4_L1_LAUNCHER_PID="$BASHPID"
    "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.scphc_r4_l1_dispatch supervisor
    printf 'SCPHC_R4_L1_SUPERVISOR_EXIT_OK_PENDING_SA_REVIEW\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 -I - "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
p=Path(sys.argv[1]);rc,tee=map(int,sys.argv[3:]);n=p.stat().st_size
data=p.read_bytes() if n<=16*1024**2 else b''
ok=(rc==tee==0 and n>0 and bool(data) and data.splitlines().count(b'SCPHC_R4_L1_SUPERVISOR_EXIT_OK_PENDING_SA_REVIEW')==1 and
    data.splitlines().count(b'SCPHC_R4_L1_OUTER_BODY_RC=0')==1 and b'===== ARTIFACT INVENTORY =====' in data and b'===== supervisor.terminal.json =====' in data)
h=hashlib.sha256()
with p.open('rb') as f:
    for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
v=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',authorization_head=sys.argv[2],outer_rc=rc,tee_rc=tee,stored_log_bytes=n,outer_log_sha256=h.hexdigest(),promotion_authorized=False)
print(json.dumps(v,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno());raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'SCPHC_R4_L1_OUTER_EXIT_CODE=%s\nSCPHC_R4_L1_TEE_EXIT_CODE=%s\nSCPHC_R4_L1_RECEIPT_EXIT_CODE=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
