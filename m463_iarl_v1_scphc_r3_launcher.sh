#!/usr/bin/env bash
# Single-use SCPHC R3 integrated admission + candidate-only PPO.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BASE=$(dirname "$ROOT")
PY="$BASE/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
export PYTHONPATH="$BASE/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$BASE/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$BASE/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$BASE/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$ROOT"
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset LD_LIBRARY_PATH PYTHONHOME
OUT="$ROOT/m463_runs/m470_h4_iarl_v1_scphc_r3"
LOG="${OUT}_outer.log"
RECEIPT="${OUT}_outer.receipt.json"
test $# == 0
test -x "$PY"
test "$(git branch --show-current)" = experiment/iarl-v1-recovery
test -z "$(git status --porcelain --untracked-files=no)"
# Only the root-only marker may open the one-use outer namespace; no target imports.
"$PY" -B -u -c 'from pathlib import Path;from research.active_recovery.scphc_r3_production import marker_read;marker_read(Path.cwd())'
test ! -e "$OUT" && test ! -L "$OUT"
test ! -e "$LOG" && test ! -L "$LOG"
test ! -e "$RECEIPT" && test ! -L "$RECEIPT"
(set -o noclobber; : > "$LOG"; : > "$RECEIPT")
HEAD=$(git rev-parse HEAD)
set +e
(
  set -euo pipefail
  echo "SCPHC_R3_PRODUCTION_START HEAD=$HEAD"
  # Compile exact active source bytes before project/native imports, within capture.
  "$PY" -I -B - <<'PY_SYNTAX'
from pathlib import Path
paths = (
    'research/active_recovery/hard30.py',
    'research/active_recovery/hard30_admission.py',
    'research/active_recovery/hard30_extended.py',
    'research/active_recovery/hard30_e2_binding.py',
    'research/active_recovery/hard30_e2_ledger.py',
    'research/active_recovery/scphc_r3_held.py',
    'research/active_recovery/scphc_r3_binding.py',
    'research/active_recovery/scphc_r3_production.py',
    'research/active_recovery/test_scphc_r3_binding.py',
    'research/active_recovery/test_scphc_r3_production.py',
    'm463_push_ppo_train.py',
    'm463_instrument_brax.py',
    'm463_coverage_env.py',
)
for name in paths:
    compile(Path(name).read_bytes(), name, 'exec')
print('SCPHC_R3_SYNTAX_PASS', flush=True)
PY_SYNTAX
  "$PY" -B -u -c 'import sys;from research.active_recovery.scphc_r3_production import production_main;production_main(sys.argv[1:])' \
    --checkpoint "$ROOT/m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack" \
    --restore-report "$ROOT/m462_runs/typed_restore_20261120_162901.json" \
    --reward-report "$ROOT/m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json"
) 2>&1 | (ulimit -f 16384; tee -a "$LOG")
P=("${PIPESTATUS[@]}")
python3 -I - "$OUT" "$HEAD" "${P[@]}" <<'PY'
import hashlib,json,os,pathlib,sys
out=pathlib.Path(sys.argv[1]);head=sys.argv[2];p,t=map(int,sys.argv[3:])
log=pathlib.Path(str(out)+'_outer.log');receipt=pathlib.Path(str(out)+'_outer.receipt.json')
if not log.is_file() or log.is_symlink() or not receipt.is_file() or receipt.is_symlink() or receipt.stat().st_size!=0:raise RuntimeError('SCPHC_R3_OUTER_RESERVATION')
raw=log.read_bytes()
ok=p==t==0 and 0<len(raw)<=16*1024**2 and all(raw.splitlines().count(v)==1 for v in (b'SCPHC_R3_SYNTAX_PASS',b'SCPHC_R3_FOCUSED_PASS 30/30',b'SCPHC_R3_PRODUCTION_DELTA_PASS 8/8',b'SCPHC_R3_SUPERVISOR_COMPLETE'))
r=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',head=head,outer_rc=p,tee_rc=t,
       stored_log_bytes=len(raw),outer_log_sha256=hashlib.sha256(raw).hexdigest(),promotion_authorized=False)
with receipt.open('a',encoding='utf8') as f:
    f.write(json.dumps(r,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
print(json.dumps(r,sort_keys=True));sys.exit(0 if ok else 1)
PY
exit $?
