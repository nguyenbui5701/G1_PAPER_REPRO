#!/usr/bin/env bash
# H4-M39-R4B: supplemental read-only provenance ONLY; R4 host remains consumed.
set -u -o pipefail
[[ $# == 2 && $1 == --upstream-only && $2 =~ ^[0-9a-f]{40}$ ]] || exit 64
expected=$2
cd -- "$(dirname -- "$(readlink -f -- "$0")")" || exit 65
log=m463_runs/m470_h4_m39_iarl_v3_r4b_upstream_outer.log
receipt=m463_runs/m470_h4_m39_iarl_v3_r4b_upstream_outer.receipt.json
[[ -d m463_runs && ! -L m463_runs && ! -e "$log" && ! -L "$log" && ! -e "$receipt" && ! -L "$receipt" ]] || exit 66
set -C
exec 9>"$log" || exit 67
exec 8>"$receipt" || exit 68
set +C
export GIT_OPTIONAL_LOCKS=0
(
  set -e
  printf '===== IARL-V3 R4B READ-ONLY UPSTREAM PREFLIGHT =====\n'
  [[ $(git symbolic-ref --short HEAD) == experiment/b1-hardware-scaled ]]
  [[ $(git rev-parse HEAD) == "$expected" ]]
  [[ $(git rev-parse HEAD^) == 05e9c3c29441ff8233c1412e980ad767589f95d0 ]]
  [[ $(git rev-parse refs/remotes/origin/experiment/b1-hardware-scaled) == "$expected" ]]
  [[ -z $(git status --porcelain --untracked-files=no) ]]
  printf 'EXPECTED_HEAD=%s\n' "$expected"
  timeout --signal=TERM --kill-after=5s 120s python3 -I -S -B -u - "$expected" <<'PY'
import ast, datetime, hashlib, json, re, shutil, subprocess, sys
from pathlib import Path
import xml.etree.ElementTree as ET

HEAD = sys.argv[1]
R4 = '7b65fd4e2e444cd7939c9271aedbbc0d2803519f'
R4A = '05e9c3c29441ff8233c1412e980ad767589f95d0'
MD = 'b221edd34f8d61da353cf237c66fe387b98a3bee83da90d9fa71ab981981de32'
UP = '9bcbe736177472ba35d60773e3030a36e37962b7'
root = Path.cwd()
docs = root / 'docs/research_rules'
checks = []
def check(ok, name):
    if not ok:
        raise RuntimeError('IARL3_R4B_' + name)
    checks.append(name)
def git(repo, *args):
    return subprocess.check_output(['git','--no-optional-locks','-C',str(repo),*args],text=True,timeout=15).strip()
def sha(b):
    return hashlib.sha256(b).hexdigest()
def digest(p):
    return sha(p.read_bytes())
def blob(b):
    return hashlib.sha1(b'blob '+str(len(b)).encode('ascii')+b'\0'+b).hexdigest()
def identity(repo, rel, row):
    p = repo / rel
    check(p.is_file() and not p.is_symlink() and p.resolve()==p, 'REGULAR_'+rel)
    raw = p.read_bytes()
    actual = dict(path=rel,bytes=len(raw),sha256=sha(raw),blob=blob(raw))
    check(all(actual[k]==row[k] for k in ('bytes','sha256','blob')), 'BYTES_'+rel)
    check(git(repo,'rev-parse','HEAD:'+rel)==row['blob'], 'GIT_'+rel)
    return actual

check(git(root,'rev-parse','HEAD')==HEAD and git(root,'rev-parse','HEAD^')==R4A, 'HEAD')
check(git(root,'symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
      not git(root,'status','--porcelain','--untracked-files=no'), 'CLEAN_ROOT')
check(git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md')=='e09c35a82f06a97fe5406ba36bb3fd9664913583' and
      not re.search(rb'(?m)^[A-Z0-9_]+_GO:.*$',(root/'G1_RESEARCH_RULES.md').read_bytes()), 'ROOT_HOLD')
check(shutil.disk_usage(root/'m463_runs').free>=256*1024**2, 'DISK_RESERVE')
mp = docs/'M39_IARL_V3_R4_SOURCE_MANIFEST.json'
mraw=mp.read_bytes()
check(not mp.is_symlink() and sha(mraw)==MD and
      git(root,'rev-parse','HEAD:docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json')=='514db1d4ea13c708b2a58a16b31f67593889c3d0', 'R4_MANIFEST')
m=json.loads(mraw)
check(m['upstream_head']==UP and m['upstream_repository']=='google-deepmind/mujoco_playground' and len(m['upstream_sources'])==4, 'UPSTREAM_PIN')
names=('m470_h4_m39_iarl_v3_host_v1.json','m470_h4_m39_iarl_v3_host_v1_outer.log','m470_h4_m39_iarl_v3_host_v1_outer.receipt.json')
pins=(
    (4831,'5f07189c9b970952049e153e529e8ba3b5d62a8ddbc0cfa6846beb005ea5e6a4','c7090b3c3477db09520b1ad8c204ea1e87b1177c'),
    (1017,'2d265cb4c0c8dfffef9b282199dc68f0ef0f3762a6c1ba1991c9524924f68985','4537f34b5b6ae83184a286c03d8b647dbeb9e56e'),
    (531,'34bed5309677f6ef41c69d86c1a6ad10202a73ba7e8ec266cf5681786c8ffa00','eed3c60979759e6dacf89433044fa35e270dc385'))
original=[]
for name,(size,dig,bl) in zip(names,pins):
    rel='docs/research_rules/evidence/M39_R4/'+name
    original.append(identity(root,rel,dict(bytes=size,sha256=dig,blob=bl)))
old_report=json.loads((root/original[0]['path']).read_bytes())
old_receipt=json.loads((root/original[2]['path']).read_bytes())
check(old_report['source_head']==old_receipt['source_head']==R4 and
      old_report['source_manifest_sha256']==old_receipt['source_manifest_sha256']==MD and
      old_receipt['status']=='STOP' and old_receipt['validation_error']=="KeyError: 'rewards'" and
      old_receipt['outer_rc']==old_receipt['tee_rc']==0 and
      old_receipt['host_report_sha256']==original[0]['sha256'] and old_receipt['report_bytes']==original[0]['bytes'] and
      old_receipt['outer_log_sha256']==original[1]['sha256'] and old_receipt['stored_log_bytes']==original[1]['bytes'] and
      'upstream_static_model' not in old_report, 'ORIGINAL_STOP_PRESERVED')
rel='research/active_recovery/v3/fixtures.py'
row=next(x for x in m['new_sources'] if x['path']==rel)
check(row['blob']=='ec3076a1277c5ee1618552647d07a4d6ba05b3be' and
      row['sha256']=='23b18fa17c3e9849dff6f4be0e4b22de251ae1445695f398cc19fc763278c88e', 'HELPER_PIN')
helper=identity(root,rel,row)
tree=ast.parse((root/rel).read_bytes(),filename=rel)
fn=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='upstream_provenance']
check(len(fn)==1 and not fn[0].decorator_list and not fn[0].args.defaults and
      not fn[0].args.kw_defaults and [a.arg for a in fn[0].args.args]==['upstream','manifest'], 'HELPER_AST')
# Execute only the exact pinned function, not the module, main, or imports.
ns={'check':check,'git':git,'digest':digest,'ET':ET,
    '__builtins__':{'len':len,'list':list,'all':all}}
isolated=ast.Module(body=[fn[0]],type_ignores=[])
exec(compile(ast.fix_missing_locations(isolated),rel,'exec'),ns)
upstream=root.parent/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
check(upstream.is_dir() and upstream.resolve()==upstream, 'UPSTREAM_DIRECTORY')
check(git(upstream,'rev-parse','HEAD')==UP and not git(upstream,'status','--porcelain'), 'UPSTREAM_CLEAN_PIN')
actual=[identity(upstream,x['path'],x) for x in m['upstream_sources']]
check(old_report['joystick_sha256']==actual[0]['sha256'], 'R4_JOYSTICK_LINK')
model=ns['upstream_provenance'](upstream,m)
expected_model={'source_pins':4,'freejoint':1,'hinges':29,'nq_expected':36,'nv_expected':35,'root':'pelvis','native_compiled_model_verified':False}
check(model==expected_model,'STATIC_MODEL_SCHEMA')
folder=upstream/'mujoco_playground/_src/locomotion/g1'
const=(folder/'g1_constants.py').read_text()
check('"flat_terrain": FEET_ONLY_FLAT_TERRAIN_XML' in const and '"scene_mjx_feetonly_flat_terrain.xml"' in const,'FLAT_TERRAIN_MAPPING')
scene=ET.parse(folder/'xmls/scene_mjx_feetonly_flat_terrain.xml').getroot()
check(len(scene.findall('keyframe/key'))>0,'KEYFRAMES_NONEMPTY')
check(git(upstream,'rev-parse','HEAD')==UP and not git(upstream,'status','--porcelain') and
      all(digest(upstream/x['path'])==x['sha256'] for x in actual),'UPSTREAM_UNCHANGED')
check(git(root,'rev-parse','HEAD')==HEAD and all(digest(root/x['path'])==x['sha256'] for x in original),'ORIGINAL_UNCHANGED')
check(not any(k.split('.')[0] in {'numpy','jax','brax','mujoco','mujoco_playground','research'} for k in sys.modules),'NO_RUNTIME_IMPORTS')
result=dict(schema='H4-M39-R4B-v1',status='SUPPLEMENTAL_PROVENANCE_PASS_PENDING_SA_REVIEW',
    source_head=HEAD,accepted_r4a_head=R4A,original_r4_head=R4,source_manifest_sha256=MD,
    verified_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),upstream_head=UP,
    original_artifacts=original,helper_source=helper,upstream_files=actual,upstream_static_model=model,
    checks=checks,original_receipt_status='STOP',historical_full_upstream_execution_verified=False,
    zero_fixture_execution=True,zero_native_execution=True,zero_optimizer_updates=True,runtime_held=True)
print('IARL3_R4B_RESULT '+json.dumps(result,sort_keys=True,separators=(',',':')),flush=True)
PY
  printf 'IARL3_R4B_EXIT_OK\n'
) 2>&1 8>&- 9>&- | (ulimit -f 2048 && exec tee -a /proc/self/fd/9) 8>&-
rcs=("${PIPESTATUS[@]}")
exec 9>&-
python3 -I -S -B - "$log" "$expected" "${rcs[0]}" "${rcs[1]}" >&8 <<'PY'
import hashlib,json,os,sys
from pathlib import Path
log,head=Path(sys.argv[1]),sys.argv[2]
rc,tee=map(int,sys.argv[3:])
data=log.read_bytes()
result=None
error=None
ok=False
try:
    prefix=b'IARL3_R4B_RESULT '
    rows=[s[len(prefix):] for s in data.splitlines() if s.startswith(prefix)]
    if rc!=0 or tee!=0 or not 0<len(data)<=2*1024**2 or len(rows)!=1 or data.splitlines().count(b'IARL3_R4B_EXIT_OK')!=1:
        raise ValueError('pipeline_or_completion')
    r=json.loads(rows[0])
    manifest=json.loads(Path('docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json').read_bytes())
    if (r['schema']!='H4-M39-R4B-v1' or r['status']!='SUPPLEMENTAL_PROVENANCE_PASS_PENDING_SA_REVIEW' or
        r['source_head']!=head or r['accepted_r4a_head']!='05e9c3c29441ff8233c1412e980ad767589f95d0' or
        r['original_r4_head']!='7b65fd4e2e444cd7939c9271aedbbc0d2803519f' or
        r['source_manifest_sha256']!='b221edd34f8d61da353cf237c66fe387b98a3bee83da90d9fa71ab981981de32' or
        r['upstream_head']!=manifest['upstream_head'] or r['upstream_files']!=manifest['upstream_sources'] or
        len(r['original_artifacts'])!=3 or r['original_receipt_status']!='STOP' or
        r['upstream_static_model']!={'source_pins':4,'freejoint':1,'hinges':29,'nq_expected':36,'nv_expected':35,'root':'pelvis','native_compiled_model_verified':False} or
        r['historical_full_upstream_execution_verified'] is not False or
        not all(r[k] is True for k in ('zero_fixture_execution','zero_native_execution','zero_optimizer_updates','runtime_held')) or
        not {'ORIGINAL_STOP_PRESERVED','UPSTREAM_CLEAN_PIN','STATIC_MODEL_SCHEMA','UPSTREAM_UNCHANGED','ORIGINAL_UNCHANGED','NO_RUNTIME_IMPORTS'}.issubset(r['checks'])):
        raise ValueError('result_schema')
    archive=Path('docs/research_rules/evidence/M39_R4')
    expected_names={'m470_h4_m39_iarl_v3_host_v1.json','m470_h4_m39_iarl_v3_host_v1_outer.log','m470_h4_m39_iarl_v3_host_v1_outer.receipt.json'}
    if {a['path'] for a in r['original_artifacts']}!={str(archive/n) for n in expected_names}:
        raise ValueError('original_paths')
    for a in r['original_artifacts']:
        raw=Path(a['path']).read_bytes()
        if len(raw)!=a['bytes'] or hashlib.sha256(raw).hexdigest()!=a['sha256'] or hashlib.sha1(b'blob '+str(len(raw)).encode('ascii')+b'\0'+raw).hexdigest()!=a['blob']:
            raise ValueError('original_identity')
    if r['helper_source']!=next(a for a in manifest['new_sources'] if a['path']=='research/active_recovery/v3/fixtures.py'):
        raise ValueError('helper_identity')
    if len(r['checks'])!=len(set(r['checks'])):
        raise ValueError('duplicate_checks')
    result=r
    ok=True
except (OSError,ValueError,TypeError,KeyError) as exc:
    error=type(exc).__name__+': '+str(exc)[:200]
receipt=dict(schema='H4-M39-R4B-outer-v1',status='CAPTURE_COMPLETE' if ok else 'STOP',source_head=head,
    outer_rc=rc,tee_rc=tee,stored_log_bytes=len(data),outer_log_sha256=hashlib.sha256(data).hexdigest(),
    validation_error=error,supplemental_result=result,original_receipt_overwritten=False,promotion_authorized=False)
print(json.dumps(receipt,sort_keys=True),flush=True)
os.fsync(sys.stdout.fileno())
raise SystemExit(0 if ok else 1)
PY
receipt_rc=$?
exec 8>&-
cat -- "$receipt"
printf 'IARL3_R4B_OUTER_RC=%s\nIARL3_R4B_TEE_RC=%s\nIARL3_R4B_RECEIPT_RC=%s\n' "${rcs[0]}" "${rcs[1]}" "$receipt_rc"
if (( rcs[0] != 0 || rcs[1] != 0 || receipt_rc != 0 )); then exit 1; fi
exit 0
