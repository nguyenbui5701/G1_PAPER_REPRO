#!/usr/bin/env bash
# Held source-preflight or distinct Owner-authorized read-only diagnosis.
set -u -o pipefail
[[ $# -ge 1 && $# -le 2 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$1; mode=diagnosis
if [[ $# == 2 ]]; then
  [[ $2 == --source-preflight ]] || exit 64
  mode=source-preflight
fi
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m42_cap_r6b8_r1_diagnosis
[[ $mode == diagnosis ]] || out=${out}_source_preflight
log=${out}_outer.log; receipt=${out}_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 71
exec 8>"$receipt" || exit 72
set +C
(
  set -e
  printf '===== CAP1 R6B8 R1 %s =====\nEXPECTED_HEAD=%s\n' "$mode" "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled && -z $(git status --porcelain --untracked-files=no) ]] || exit 67
  git fetch origin experiment/b1-hardware-scaled
  [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]] || exit 68
  git merge --ff-only "$expected"
  [[ $(git rev-parse HEAD) == "$expected" ]] || exit 69
  root=$(pwd -P); base=$(dirname "$root")
  export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$root"
  unset PYTHONHOME LD_LIBRARY_PATH
  py="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
  bash -n m463_iarl_cap1_r6b8_r1_diagnosis_launcher.sh
  # Admit exact source and authorization before importing test dependencies.
  if [[ $mode == source-preflight ]]; then
    timeout --signal=TERM --kill-after=20s 300s "$py" -B -u -m research.active_recovery.cap1.r6b8_r1_diagnosis --expected-head "$expected" --source-preflight
  else
    timeout --signal=TERM --kill-after=20s 300s "$py" -B -u -m research.active_recovery.cap1.r6b8_r1_diagnosis --expected-head "$expected" --release-preflight
  fi
  timeout --signal=TERM --kill-after=20s 300s "$py" -B -m unittest research.active_recovery.cap1.test_r6b8_replay research.active_recovery.cap1.test_r6b8_diagnosis
  if [[ $mode == diagnosis ]]; then
    timeout --signal=TERM --kill-after=20s 3600s "$py" -B -u -m research.active_recovery.cap1.r6b8_r1_diagnosis --expected-head "$expected"
  fi
  printf 'CAP1_R6B8_R1_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$out" "$log" "$expected" "$mode" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
out,log=map(Path,sys.argv[1:3]);head,mode=sys.argv[3:5];rc,tee=map(int,sys.argv[5:])
def pin(path,cap):
    if not path.is_file() or path.is_symlink() or not 0<path.stat().st_size<=cap:return None
    return hashlib.sha256(path.read_bytes()).hexdigest()
pins={k:pin(out/k,256*1024) for k in ('attempt.json','report.json','stop.json')}
lp=pin(log,16*1024**2);valid=False;evidence=None
try:
    lines=log.read_bytes().splitlines() if lp else []
    base=rc==tee==0 and lp is not None and lines.count(b'CAP1_R6B8_R1_HOST_EXIT_OK')==1
    if base and mode=='source-preflight':
        rows=[x for x in lines if x.startswith(b'CAP1_R6B8_R1_SOURCE_PREFLIGHT ')]
        if len(rows)==1:
            evidence=json.loads(rows[0].split(b' ',1)[1]);valid=evidence['source']['source_head']==head and not out.exists() and not out.is_symlink()
    elif base and mode=='diagnosis' and pins['report.json'] and pins['attempt.json'] and pins['stop.json'] is None:
        r=json.loads((out/'report.json').read_bytes());a=json.loads((out/'attempt.json').read_bytes());evidence=r
        valid=(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}=={'attempt.json','report.json'}
               and r['status']=='MECHANISM_DIAGNOSTIC_COMPLETE_HOLD' and r['release_head']==a['release_head']==head
               and r['attempt_sha256']==pins['attempt.json'] and r['authorization']==a['authorization']
               and r['scope']==a['authorization']['scope'] and r['source']==a['source'] and r['train_rows']==1562
               and len([x for x in lines if x.startswith(b'CAP1_R6B8_R1_RELEASE_PREFLIGHT ')])==1
               and r['score_replay']['float_fields']>0 and r['score_replay']['rtol']==r['score_replay']['atol']==1e-12
               and len(r['groups'])==24 and all(r[k] is False for k in ('D01','D02','D03','D04'))
               and lines.count(('CAP1_R6B8_R1_DIAGNOSTIC_RESULT '+pins['report.json']).encode())==1)
    if valid:
        valid=(all(evidence[k] is False for k in ('fit_authorized','training_authorized','promotion_authorized','learning_verified','production_release_ready','causal_effect_verified'))
               and all(evidence['scope'][k]==0 for k in ('constructor_calls','abstract_reset_traces','actual_resets','physical_transitions','probe_optimizer_updates','ppo_optimizer_updates','normalizer_updates','production_committed_rollouts')))
except (ValueError,KeyError,TypeError,AttributeError,OSError):valid=False
result=dict(status='CAPTURE_COMPLETE' if valid else 'STOP',mode=mode,release_head=head,outer_rc=rc,tee_rc=tee,outer_log_sha256=lp,stored_log_bytes=log.stat().st_size,files=pins,evidence=evidence if mode=='source-preflight' else None,fit_authorized=False,training_authorized=False,promotion_authorized=False)
print(json.dumps(result,sort_keys=True,allow_nan=False));sys.stdout.flush();os.fsync(sys.stdout.fileno());sys.exit(0 if valid else 1)
PY
receipt_rc=$?
exec 8>&-
cat "$receipt"
sha256sum "$log" "$receipt"
exit "$receipt_rc"
