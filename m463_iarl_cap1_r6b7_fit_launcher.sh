#!/usr/bin/env bash
# R6B7 source preflight OR separately Owner-authorized diagnostic probe fit.
set -u -o pipefail
[[ $# -ge 1 && $# -le 2 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$1
mode=fit
if [[ $# == 2 ]]; then
  [[ $2 == --source-preflight ]] || exit 64
  mode=source-preflight
fi
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
fitout=m463_runs/m470_h4_m42_cap_r6b7_fit
out=$fitout
[[ $mode == fit ]] || out=${fitout}_source_preflight
log=${out}_outer.log
receipt=${out}_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 71
exec 8>"$receipt" || exit 72
set +C
(
  set -e
  printf '===== CAP1 R6B7 %s =====\nEXPECTED_HEAD=%s\n' "$mode" "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled && -z $(git status --porcelain --untracked-files=no) ]] || exit 67
  git fetch origin experiment/b1-hardware-scaled
  [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]] || exit 68
  git merge --ff-only "$expected"
  [[ $(git rev-parse HEAD) == "$expected" ]] || exit 69
  if [[ $mode == fit ]]; then
    [[ $(git diff --name-only HEAD^ HEAD) == G1_RESEARCH_RULES.md ]] || exit 70
    grep -q '^H4IARL_CAP1_R6B7_FIT_GO: ' G1_RESEARCH_RULES.md || exit 70
  fi
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_disable_hlo_passes=scatter_determinism_expander'
  ulimit -c 0
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  py="$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python"
  bash -n m463_iarl_cap1_r6b7_fit_launcher.sh
  "$py" -B -m unittest research.active_recovery.cap1.test_r6b7_predictor research.active_recovery.cap1.test_r6b7_fit
  if [[ $mode == source-preflight ]]; then
    timeout --signal=TERM --kill-after=20s 3600s "$py" -B -u -m research.active_recovery.cap1.r6b7_fit --expected-head "$expected" --source-preflight
  else
    timeout --signal=TERM --kill-after=20s 3600s "$py" -B -u -m research.active_recovery.cap1.r6b7_fit \
      --expected-head "$expected" \
      --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
      --restore-report m462_runs/typed_restore_20261120_162901.json \
      --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
  fi
  printf 'CAP1_R6B7_HOST_EXIT_OK\n'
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
caps={'attempt.json':65536,'heads.npz':2*1024**2,'report.json':256*1024,'stop.json':256*1024}
pins={name:pin(out/name,cap) for name,cap in caps.items()}
log_pin=pin(log,16*1024**2);valid=False;evidence=None
try:
    lines=log.read_bytes().splitlines() if log_pin else []
    base=(rc==tee==0 and log_pin is not None and lines.count(b'CAP1_R6B7_HOST_EXIT_OK')==1)
    if base and mode=='source-preflight':
        rows=[line for line in lines if line.startswith(b'CAP1_R6B7_SOURCE_PREFLIGHT ')]
        if len(rows)==1:
            evidence=json.loads(rows[0].split(b' ',1)[1])
            valid=(evidence['source']['source_head']==head and evidence['train_rows']==1562
                   and set(evidence['data_pins'])=={'raw','meta','split','role','scale','target'}
                   and evidence['counts']=={'train':{'ordinary':1024,'recovery':538},
                       'validation':{'ordinary':512,'recovery':267},'test':{'ordinary':512,'recovery':252}}
                   and evidence['physical_transitions']==evidence['probe_optimizer_updates']==
                   evidence['ppo_optimizer_updates']==evidence['constructor_calls']==evidence['abstract_reset_traces']==0
                   and evidence['fit_authorized'] is evidence['training_authorized'] is evidence['promotion_authorized'] is False
                   and not out.exists() and not out.is_symlink())
    elif base and mode=='fit' and pins['report.json'] and pins['attempt.json'] and pins['heads.npz']:
        r=json.loads((out/'report.json').read_bytes());a=json.loads((out/'attempt.json').read_bytes())
        auth=a['authorization'];gpu=r['gpu']['sampled'];c=r['comparison']
        valid=(r['status'] in ('DIAGNOSTIC_PAIR_USEFUL','DIAGNOSTIC_PAIR_HOLD')
            and r['status']==('DIAGNOSTIC_PAIR_USEFUL' if all(c['diagnostic_pair'].values()) else 'DIAGNOSTIC_PAIR_HOLD')
            and r['authorization']==auth and auth['id']=='H4IARL_CAP1_R6B7_FIT_GO' and auth['fit_authorized'] is True
            and auth['training_authorized'] is auth['promotion_authorized'] is False
            and auth['output']==str(out) and r['release_head']==a['release_head']==head
            and r['attempt_sha256']==pins['attempt.json'] and r['artifact_sha256']==pins['heads.npz']
            and r['scope']==auth['scope'] and r['probe_optimizer_updates']==400 and r['fit_steps_per_probe']==200
            and r['physical_transitions']==r['actual_resets']==r['ppo_optimizer_updates']==
                r['normalizer_updates']==r['production_committed_rollouts']==0
            and r['constructor_calls']==r['abstract_reset_traces']==1 and r['parent_unchanged'] is r['typed_parent_verified'] is True
            and r['training_authorized'] is r['promotion_authorized'] is r['fit_authorized'] is False
            and r['learning_verified'] is r['production_release_ready'] is False
            and all(c[k] is False for k in ('D01','D02','D03','D04','production_release_ready'))
            and gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors']
            and 0<=gpu['peak_used_mib']<.95*12288
            and lines.count(('CAP1_R6B7_FIT_RESULT '+pins['report.json']).encode())==1
            and out.is_dir() and not out.is_symlink() and pins['stop.json'] is None
            and {p.name for p in out.iterdir()}==set(caps)-{'stop.json'})
except (ValueError,KeyError,TypeError,AttributeError,OSError,RuntimeError):
    valid=False
result=dict(status='CAPTURE_COMPLETE' if valid else 'STOP',mode=mode,release_head=head,
    outer_rc=rc,tee_rc=tee,outer_log_sha256=log_pin,stored_log_bytes=log.stat().st_size,files=pins,
    evidence=evidence,training_authorized=False,promotion_authorized=False,fit_authorized=False)
print(json.dumps(result,sort_keys=True,allow_nan=False));sys.stdout.flush();os.fsync(sys.stdout.fileno())
sys.exit(0 if valid else 1)
PY
receipt_rc=$?
exec 8>&-
cat "$receipt"
sha256sum "$log" "$receipt"
exit "$receipt_rc"
