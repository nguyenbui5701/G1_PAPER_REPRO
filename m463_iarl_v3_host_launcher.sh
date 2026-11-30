#!/usr/bin/env bash
# H4-M39-R4 focused host only. No native/SGD/runtime route.
set -u -o pipefail
[[ $# == 2 && $1 == --host && $2 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$2
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m39_iarl_v3_host_v1.json
log=${out%.json}_outer.log
receipt=${out%.json}_outer.receipt.json
manifest=docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json
manifest_sha=b221edd34f8d61da353cf237c66fe387b98a3bee83da90d9fa71ab981981de32
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 67
exec 8>"$receipt" || exit 68
set +C
(
  set -e
  printf '===== IARL-V3 R4 FOCUSED HOST PREFLIGHT =====\n'
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled ]]
  [[ -z $(git status --porcelain --untracked-files=no) ]]
  git fetch origin experiment/b1-hardware-scaled
  [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]]
  git merge --ff-only "$expected"
  [[ $(git rev-parse HEAD) == "$expected" ]]
  [[ -z $(git status --porcelain --untracked-files=no) ]]
  printf 'EXPECTED_HEAD=%s\nMANIFEST_SHA256=%s\n' "$expected" "$manifest_sha"
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  py="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
  [[ -x "$py" ]]
  # Stdlib only, before importing the fixture module; exact bytes and AST.
  "$py" -I -B - "$manifest" "$manifest_sha" <<'PY'
import ast,hashlib,json,re,shutil,subprocess,sys
from pathlib import Path
def require(ok,msg):
    if not ok: raise RuntimeError('IARL3_PREFLIGHT_'+msg)
def blob(path,ref='HEAD'):
    return subprocess.check_output(['git','rev-parse',ref+':'+path],text=True).strip()
def sha(raw): return hashlib.sha256(raw).hexdigest()
p=Path(sys.argv[1]);raw=p.read_bytes()
require(not p.is_symlink() and sha(raw)==sys.argv[2],'MANIFEST')
m=json.loads(raw)
require(m['accepted_r3_head']=='95e1b57455e098433ececfcaa02ea4394fbe57a6','ACCEPTANCE_HEAD')
old='docs/research_rules/M39_IARL_V3_R3_COMPLETION_MANIFEST.json'
report='docs/research_rules/M39_IARL_V3_R3_COMPLETION.md'
require(sha(Path(old).read_bytes())==m['accepted_r3_manifest_sha256'] and blob(old)=='95c678896d4f53f0bb144b6453c9de80dd33825a','R3_MANIFEST')
require(blob(report)==m['accepted_r3_report_blob'],'R3_REPORT')
require(len(m['new_sources'])==9 and len(m['immutable_dependencies'])==25 and len(m['upstream_sources'])==4,'INVENTORY')
for row in m['new_sources']:
    q=Path(row['path']);data=q.read_bytes()
    require(not q.is_symlink() and len(data)==row['bytes'] and sha(data)==row['sha256'] and blob(row['path'])==row['blob'],'SOURCE_'+row['path'])
    ast.parse(data,filename=row['path'])
for row in m['immutable_dependencies']:
    q=Path(row['path'])
    require(q.is_file() and not q.is_symlink() and q.stat().st_size==row['bytes'] and blob(row['path'])==row['blob'],'DEPENDENCY_'+row['path'])
require(not re.search(rb'(?m)^[A-Z0-9_]+_GO:.*$',Path('G1_RESEARCH_RULES.md').read_bytes()),'ACTIVE_MARKER')
require(shutil.disk_usage('m463_runs').free>=256*1024**2,'DISK_RESERVE')
print('IARL3_PREFLIGHT_SOURCE_PASS 9/9 DEPENDENCIES 25/25 AST 9/9',flush=True)
PY
  timeout --signal=TERM --kill-after=20s 900s "$py" -B -u -c 'import runpy;runpy.run_module("research.active_recovery.v3.fixtures",run_name="__main__")' --expected-head "$expected" \
    --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
    --restore-report m462_runs/typed_restore_20261120_162901.json \
    --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json \
    --output "$out"
  printf 'IARL_V3_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 -I - "$out" "$log" "$expected" "$manifest" "$manifest_sha" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
p,log=map(Path,sys.argv[1:3]);head=sys.argv[3];manifest=Path(sys.argv[4]);md=sys.argv[5];rc,tee=map(int,sys.argv[6:])
def sha(b):return hashlib.sha256(b).hexdigest()
data=log.read_bytes()
raw=p.read_bytes() if p.is_file() and not p.is_symlink() and p.stat().st_size<=65536 else b''
ok=False;error=None
try:
    mraw=manifest.read_bytes();m=json.loads(mraw);r=json.loads(raw)
    inv=m['fixture_inventory'];batches=r['batches'];mut=m['per_batch_planned_mutations']
    ok=(rc==tee==0 and 0<len(data)<=16*1024**2 and sha(mraw)==md and
        data.splitlines().count(b'IARL_V3_HOST_EXIT_OK')==1 and
        data.splitlines().count(('IARL_V3_FOCUSED_HOST_PASS_PENDING_SA_REVIEW '+sha(raw)).encode())==1 and
        r['status']=='FOCUSED_HOST_PASS_PENDING_SA_REVIEW' and r['source_head']==head and r['source_manifest_sha256']==md and
        r['sources']=={x['path']:x['sha256'] for x in m['new_sources']} and r['dependency_count']==25 and
        all(r[k]==inv[k] for k in ('geometry','prediction','reward') if k!='reward') and r['rewards']==inv['reward'] and r['cycles']==inv['cycle'] and
        len(r['additional'])==len(inv['additional']) and set(r['additional'])==set(inv['additional']) and
        r['scalar_equivalents']==124 and r['metric_key_count']==1254 and r['total_exposure_gate_count']==86 and len(set(r['exposure_checks']))==51 and
        r['upstream_static_model']['source_pins']==4 and r['brax_sha256']=='e20613d42bf0868a13003e0312998816cc8d3593bb5ccaf9f1d070fd09c44bd7' and
        [x['motion'] for x in batches]==[0,3] and all(x['rows']==262144 and x['field_mutations']==mut['persisted'] and x['dtype_mutations']==mut['dtype'] and
        x['additional_lane_mutations']==mut['additional_lanes'] and x['ledger_mutations']==mut['ledger'] and x['legacy_projection'] is True and x['rejected_reducer'] is True for x in batches) and
        all(r[k] is True for k in ('zero_native_execution','zero_optimizer_updates','runtime_held')) and
        all(r[k] is False for k in ('actual_native_model_layout_verified','terminal_native_root_endpoint_independent','typed_runtime_restore_verified','promotion_authorized')))
except (OSError,ValueError,TypeError,KeyError) as exc:
    error=type(exc).__name__+': '+str(exc)[:200]
receipt=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',source_head=head,source_manifest_sha256=md,
    outer_rc=rc,tee_rc=tee,stored_log_bytes=len(data),outer_log_sha256=sha(data),host_report_sha256=sha(raw) if raw else None,
    report_bytes=len(raw),validation_error=error,zero_native_execution=True if ok else None,promotion_authorized=False)
print(json.dumps(receipt,sort_keys=True),flush=True);os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'IARL_V3_HOST_OUTER_RC=%s\nIARL_V3_HOST_TEE_RC=%s\nIARL_V3_HOST_RECEIPT_RC=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
exit 0
