#!/usr/bin/env bash
# R6B12 held source qualification or separately authorized native diagnostic.
set -u -o pipefail
[[ $# == 2 && $1 =~ ^[0-9a-f]{40}$ && ( $2 == source || $2 == native ) ]] || exit 64
expected=$1; mode=$2
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m42_cap_r6b12_native
if [[ $mode == source ]]; then out=m463_runs/m470_h4_m42_cap_r6b12_source_$expected; fi
log=${out}_outer.log
receipt=${out}_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 71
exec 8>"$receipt" || exit 72
set +C
(
  set -e
  printf 'CAP1_R6B12_BEGIN MODE=%s HEAD=%s\n' "$mode" "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled && -z $(git status --porcelain --untracked-files=no) ]] || exit 67
  git fetch origin experiment/b1-hardware-scaled && [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]] && git merge --ff-only "$expected" || exit 68
  [[ $(git rev-parse HEAD) == "$expected" ]] || exit 69
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_disable_hlo_passes=scatter_determinism_expander'
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  ulimit -c 0
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  timeout --signal=TERM --kill-after=20s 3600s "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -m research.active_recovery.cap1.r6b12_admission \
    --expected-head "$expected" --mode "$mode" \
    --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
    --restore-report m462_runs/typed_restore_20261120_162901.json \
    --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
  printf 'CAP1_R6B12_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$out" "$log" "$expected" "$mode" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
out,log=map(Path,sys.argv[1:3]);head,mode=sys.argv[3:5];rc,tee=map(int,sys.argv[5:])
def pin(p,cap):
    if not p.is_file() or p.is_symlink() or not 0<p.stat().st_size<=cap:return None
    return hashlib.sha256(p.read_bytes()).hexdigest()
caps={'attempt.json':65536,'report.json':256*1024,'stop.json':256*1024,
      'r6b12_experience.npz':128*1024**2,'r6b12_lc_failure.npz':4*1024**2}
pins={k:pin(out/k,v) for k,v in caps.items()}
lp=pin(log,16*1024**2);valid=False
try:
    lines=log.read_bytes().splitlines() if lp else []
    valid=(rc==tee==0 and lines.count(b'CAP1_R6B12_HOST_EXIT_OK')==1 and
        sum(x.startswith(b'CAP1_R6B12_SOURCE_PASS ') for x in lines)==1)
    if mode=='source':
        valid=valid and not out.exists() and not out.is_symlink() and all(v is None for v in pins.values())
    else:
        r=json.loads((out/'report.json').read_bytes());a=json.loads((out/'attempt.json').read_bytes())
        gpu=r['gpu']['sampled']
        valid=(valid and all(pins[k] for k in ('attempt.json','report.json','r6b12_experience.npz'))
          and {p.name for p in out.iterdir()}=={'attempt.json','report.json','r6b12_experience.npz'}
          and r['authorization']==a['authorization'] and r['authorization']['id']=='H4IARL_CAP1_R6B12_NATIVE_GO'
          and r['authorization']['output']==str(out) and r['release_head']==a['release_head']==head
          and r['attempt_sha256']==pins['attempt.json'] and r['artifact_sha256']==pins['r6b12_experience.npz']
          and r['status'] in ('FEASIBLE_SUPPORT_HOLD','FEASIBLE_SUPPORT_DIRECTIONAL_ONLY')
          and r['scope']==r['authorization']['scope'] and r['physical_transitions']==77824
          and r['diagnostic_rows_not_ppo'] is True
          and r['event_chain_learning_authorized'] is False
          and 0<=r['diagnostic_positive_targets']<=r['diagnostic_known_targets']<=r['diagnostic_example_count']<=len(r['event_chain_association'])<=128
          and sum(r['chain_census'].values())==len(r['event_chain_association'])
          and all(x['causal_effect_verified'] is x['learning_credit_authorized'] is False for x in r['event_chain_association'])
          and len(r['diagnostic_examples_sha256'])==64
          and r['diagnostic_floor_met']==(r['status']=='FEASIBLE_SUPPORT_DIRECTIONAL_ONLY')
          and r['actual_resets']==r['constructor_calls']==r['abstract_reset_traces']==1
          and r['typed_parent_verified'] is r['typed_parent_unchanged'] is True
          and all(r[k] is False for k in ('fit_authorized','training_authorized','promotion_authorized','learning_verified','production_release_ready','causal_effect_verified','D01','D02','D03','D04'))
          and all(r[k]==0 for k in ('probe_optimizer_updates','ppo_optimizer_updates','normalizer_updates','production_committed_rollouts'))
          and gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors'] and 0<=gpu['peak_used_mib']<.95*12288
          and lines.count(('CAP1_R6B12_RESULT '+pins['report.json']).encode())==1)
except (ValueError,KeyError,TypeError,AttributeError,OSError,RuntimeError):valid=False
ok=bool(valid)
print(json.dumps(dict(status='CAPTURE_COMPLETE' if ok else 'STOP',release_head=head,mode=mode,
    outer_rc=rc,tee_rc=tee,outer_log_sha256=lp,stored_log_bytes=log.stat().st_size,files=pins,
    training_authorized=False,fit_authorized=False,promotion_authorized=False),sort_keys=True,allow_nan=False))
sys.stdout.flush();os.fsync(sys.stdout.fileno());sys.exit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat "$receipt"
sha256sum "$log" "$receipt"
exit "$receipt_rc"
