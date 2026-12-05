#!/usr/bin/env bash
# M42-CAP R6B.6 distinct one-use continuous fixed-policy diagnostic; never PPO training.
set -u -o pipefail
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$1
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
out=m463_runs/m470_h4_m42_cap_r6b6_support
log=${out}_outer.log
receipt=${out}_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$out" && ! -L "$out" && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 71
exec 8>"$receipt" || exit 72
set +C
(
  set -e
  printf '===== CAP1 R6B6 FIXED POLICY EXPERIENCE ZERO SGD/FIT =====\nEXPECTED_HEAD=%s\n' "$expected"
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled && -z $(git status --porcelain --untracked-files=no) ]] || exit 67
  git fetch origin experiment/b1-hardware-scaled && [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]] && git merge --ff-only "$expected" || exit 68
  [[ $(git rev-parse HEAD) == "$expected" && $(git diff --name-only HEAD^ HEAD) == G1_RESEARCH_RULES.md ]] || exit 69
  grep -q '^H4IARL_CAP1_R6B6_SUPPORT_GO: ' G1_RESEARCH_RULES.md || exit 70
  root=$(pwd -P); base=$(dirname "$root")
  export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1
  export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_disable_hlo_passes=scatter_determinism_expander'
  ulimit -c 0
  unset LD_LIBRARY_PATH PYTHONHOME
  export PYTHONPATH="$base/G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615:$base/G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924:$base/G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764:$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025:$root"
  "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -m unittest research.active_recovery.cap1.test_r6b6_qualification
  bash -n m463_iarl_cap1_r6b6_support_launcher.sh
  timeout --signal=TERM --kill-after=20s 3600s "$base/G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327/bin/python" -B -u -c 'from research.active_recovery.cap1.r6b6_qualification import main;main()' \
    --expected-head "$expected" \
    --checkpoint m430_seed1/checkpoint_pilot_20261114_120515_1722937_step_401080320.msgpack \
    --restore-report m462_runs/typed_restore_20261120_162901.json \
    --reward-report m463_runs/m470_h3_m1_2_independent_10M_20261124_183319_225465810/report.json
  printf 'CAP1_R6B6_HOST_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 16384 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 - "$out" "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
out,log=map(Path,sys.argv[1:3]);head=sys.argv[3];rc,tee=map(int,sys.argv[4:])
def pin(path,cap):
    if not path.is_file() or path.is_symlink() or not 0<path.stat().st_size<=cap:return None
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
caps={'attempt.json':65536,'transport.json':65536,'report.json':256*1024,'stop.json':256*1024}
for i in range(1,8):
    prefix=f'r6b6_block_{i:02d}'
    caps.update({prefix+'_descriptor.json':256*1024,prefix+'_experience.npz':48*1024**2,
                 prefix+'_trace.npz':4*1024**2,prefix+'_receipt.json':256*1024})
pins={name:pin(out/name,cap) for name,cap in caps.items()}
log_pin=pin(log,16*1024**2);valid=False
try:
    if rc==tee==0 and pins['report.json'] and pins['attempt.json']:
        r=json.loads((out/'report.json').read_bytes());a=json.loads((out/'attempt.json').read_bytes())
        auth=a['authorization'];gpu=r['gpu']['sampled']
        receipts=[pins[f'r6b6_block_{i:02d}_receipt.json'] for i in range(1,8)]
        valid=(r['status']=='FIXED_POLICY_DIAGNOSTIC_COMPLETE'
            and r['authorization']==auth and auth['id']=='H4IARL_CAP1_R6B6_SUPPORT_GO'
            and auth['output']==str(out) and r['release_head']==a['release_head']==head
            and r['attempt_sha256']==pins['attempt.json']
            and r['scope']==auth['scope'] and r['physical_transitions']==1835008
            and r['optimizer_updates']==r['normalizer_updates']==r['production_committed_rollouts']==0
            and r['typed_payload_unchanged'] is r['typed_parent_verified'] is True
            and r['training_authorized'] is r['promotion_authorized'] is r['fit_authorized'] is False
            and r['learning_verified'] is r['production_release_ready'] is False
            and r['experience']['block_receipt_sha256']==receipts
            and r['experience']['diagnostic_collection_complete'] is True
            and r['bindings']['transport']==pins['transport.json']
            and gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors']
            and 0<=gpu['peak_used_mib']<.95*12288
            and log_pin is not None and log.read_bytes().splitlines().count(b'CAP1_R6B6_HOST_EXIT_OK')==1
            and log.read_bytes().splitlines().count(('CAP1_R6B6_SUPPORT_RESULT '+pins['report.json']).encode())==1
            and pins['stop.json'] is None
            and out.is_dir() and not out.is_symlink()
            and {p.name for p in out.iterdir()}==set(caps)-{'stop.json'}
            and all(v is not None for k,v in pins.items() if k!='stop.json')
            and sum(p.stat().st_size for p in out.iterdir())<=336*1024**2)
except (ValueError,KeyError,TypeError,AttributeError,OSError,RuntimeError):
    valid=False
ok=rc==tee==0 and valid
result=dict(status='CAPTURE_COMPLETE' if ok else 'STOP',release_head=head,outer_rc=rc,tee_rc=tee,
            outer_log_sha256=log_pin,stored_log_bytes=log.stat().st_size,files=pins,
            training_authorized=False,promotion_authorized=False,fit_authorized=False)
print(json.dumps(result,sort_keys=True,allow_nan=False));sys.stdout.flush();os.fsync(sys.stdout.fileno())
sys.exit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat "$receipt"
sha256sum "$log" "$receipt"
exit "$receipt_rc"
