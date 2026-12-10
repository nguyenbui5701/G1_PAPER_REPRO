"""Distinct held LF0 N1–N5 route. No native imports at module load.

Requires exact contract, independently reviewed static seal and separately
issued branch-local Owner authority. Does not modify/reuse legacy root marker.
No training entrypoint and no automatic retries.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time

from .numerical_proposal import (integrated_native_caps,check_phase_counts,
                                 lifecycle_fixtures,validate_seed_candidate)
from .source_inventory import native_bootstrap_identity,host_bootstrap_paths,file_witness
from .qualification_reader import write_gae_evidence,read_fullstate

BRANCH='research/iarl-foundation-first'
RETIRED_OUT='m463_runs/lf0_integrated_native'
RETIRED_R2_OUT='m463_runs/lf0_integrated_native_r2'
RETIRED_R3_OUT='m463_runs/lf0_integrated_native_r3'
RETIRED_R4_OUT='m463_runs/lf0_integrated_native_r4'
RETIRED_R5_OUT='m463_runs/lf0_integrated_native_r5'
RETIRED_R6_OUT='m463_runs/lf0_integrated_native_r6'
RETIRED_R7_OUT='m463_runs/lf0_integrated_native_r7'
RETIRED_R8_OUT='m463_runs/lf0_integrated_native_r8'
RETIRED_R9_OUT='m463_runs/lf0_integrated_native_r9'
RETIRED_R10_OUT='m463_runs/lf0_integrated_native_r10'
RETIRED_R11_OUT='m463_runs/lf0_integrated_native_r11'
RETIRED_R12_OUT='m463_runs/lf0_integrated_native_r12'
RETIRED_R13_OUT='m463_runs/lf0_integrated_native_r13'
RETIRED_R14_OUT='m463_runs/lf0_integrated_native_r14'
OUT='m463_runs/lf0_integrated_native_r15'
ATTEMPT_NAMESPACES=(RETIRED_OUT,RETIRED_R2_OUT,RETIRED_R3_OUT,RETIRED_R4_OUT,RETIRED_R5_OUT,RETIRED_R6_OUT,RETIRED_R7_OUT,RETIRED_R8_OUT,RETIRED_R9_OUT,RETIRED_R10_OUT,RETIRED_R11_OUT,RETIRED_R12_OUT,RETIRED_R13_OUT,RETIRED_R14_OUT,OUT)
CONTRACT='docs/research_rules/LF0_NATIVE_CONTRACT.json'
SEAL='docs/research_rules/LF0_NATIVE_STATIC_SEAL.json'
AUTH='docs/research_rules/LF0_NATIVE_OWNER_GO.json'
ROOT_BLOB='12ba866cf4b0855639b1d5ac6d06e49b7fbc04e6'
NVCC_SHA='c92cd0f79e04acc409c4d0d52c7b1cc2c5b71822aafbd1e4d957a949f5044e8f'
NVCC_REL='G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1/nvcc_compat.py'
MODULE='research.locomotion_foundation.native_qualification'
PHASES=('N1','N2','N3','N4','N5')
LIMIT_KEYS=('reset_quat_error','reset_min_height','reset_max_tilt_deg','reset_max_penetration',
            'reset_min_load_bw','contact_point','contact_distance','contact_load_bw',
            'contact_tangent','reset_qacc_abs','reset_qacc_rel','euler_abs',
            'reward_abs','action_abs','range_abs','force_abs','logprob_abs','critic_abs','gae_abs')
RESOURCE_KEYS=('deadline_seconds','sample_interval_seconds','gpu_uuid','gpu_total_mib',
               'gpu_used_mib_exclusive','log_bytes','artifact_bytes','snapshot_bytes',
               'attempt_bytes','free_reserve_bytes')
REQUIRED_EXTRA=('jax','jaxlib','numpy','optax','flax','flax.serialization',
                'optax._src.transform','mujoco.mjx._src.dataclasses',
                'mujoco.mjx._src.collision_driver','mujoco.mjx._src.smooth','dm_env')
COUNTERS=('control_transitions','resets','cpu_forwards','integrations','forwards',
          'optimizer_updates','committed_training_transitions')


def require(ok,reason):
    if not ok: raise ValueError(reason)


def canon(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def is_sha(x,n=64):
    return type(x) is str and len(x)==n and all(c in '0123456789abcdef' for c in x)


def git(root,*args):
    return subprocess.check_output(['git',*args],cwd=root,stderr=subprocess.STDOUT)


def exact_json(raw):
    obj=json.loads(raw)
    require(canon(obj)==raw,'noncanonical JSON')
    return obj


def file_bytes(path,cap):
    p=Path(path)
    require(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=cap,'file bounds '+str(p))
    raw=p.read_bytes()
    require(0<len(raw)<=cap,'file read cap')
    return raw


# Host-only historical source scan bound; not a native physics/resource cap.
SEED_REVIEW_MAX_BYTES=128*1024*1024
SEED_SCOPE_MAX_FILES=4096
SEED_SCOPE_TOTAL_BYTES=2*1024**3
SEED_REVIEW_COUNT=3802
SEED_REVIEW_MAP_SHA='6020ba357d6796cc4f27dd34f3f87e4d8370d3f2696578b837002262a6db4a0b'
SEED_REVIEW_FLOOR_SHA='0cacc5e1400c790f7036b229243fd3977df2e6b7984d16a9210495c114b92cf7'
TEXT_SEED_SOURCES=('M461_RAW_REAGGREGATED.json','m461_runs/analysis/m461_dev_5seeds.json')


# Owner-approved LF0-only availability exception, R3 exact missing inventory.
# The original 3802 pin map and numerical contract are not modified.
MISSING_HISTORICAL_ALLOWANCE=frozenset((
    "m419_ppo_batch_audit.json",
    "m428_nominal_contact_forensics.json",
    "m429_ground_support_gate.json",
    "m433_command_telemetry_train1_eval5186_deterministic.json",
    "paper_config_audit.json",
    "pilot_20261108_161356_1967160_report.json",
    "pilot_20261110_222236_1518666_report.json",
    "pilot_20261110_223711_1547738_report.json",
    "pilot_20261110_224434_1564503_report.json",
    "pilot_20261110_231232_1626055_report.json",
    "pilot_20261110_232009_1643285_report.json",
    "pilot_20261110_234211_1683301_report.json",
    "pilot_20261110_235113_1697565_report.json",
    "pilot_20261110_235801_1706001_report.json",
    "pilot_20261112_210839_134939_report.json",
    "pilot_20261112_220117_173430_report.json",
    "pilot_20261115_201702_3012145_report.json",
    "pilot_checkpoint_verification.json",
    "pilot_evaluation.json",
    "pilot_evaluation_1m.json",
    "pilot_evaluation_1m_diagnostics.json",
    "pilot_evaluation_1m_diagnostics_v2.json",
    "pilot_evaluation_1m_holdout32.json",
    "pilot_evaluation_m420a_2m_32seeds.json",
    "pilot_evaluation_m420d_7m_32seeds.json",
    "pilot_evaluation_m421c_zero_action_32seeds.json",
    "pilot_evaluation_m421d_half_action_32seeds.json",
    "pilot_evaluation_m421e_zero_command_32seeds.json",
    "pilot_evaluation_m421f_baseline_rebuilt_32seeds.json",
    "pilot_evaluation_m421f_neutral_32seeds.json",
    "pilot_evaluation_m421g_base_velocity_only_32seeds.json",
    "pilot_evaluation_m421g_joint_only_32seeds.json",
    "pilot_evaluation_m424_400m_2checkpoints_32seeds.json",
    "smoke_metrics_20261108_160529.json",
    "source_alignment.json",
))


def validate_missing_allowance(pins,required):
    allowed=MISSING_HISTORICAL_ALLOWANCE
    require(len(allowed)==35 and allowed<=set(pins),'exact R3 missing allowance')
    require(not (allowed & (set(required)|set(TEXT_SEED_SOURCES))),
            'seed-contributing source cannot be waived')
    for name in allowed:
        pin=pins[name]
        require(Path(name).name==name and pin['disposition']=='REVIEWED_NO_NEW_SEED'
                and pin['selectors']==[] and pin['normalized_sha256'] is None,
                'noncontributing R3 allowance only')
    return allowed


def verify_seed_scope(scope,pins,allowed):
    expected=set(pins)
    require(set(scope)<=expected and expected-set(scope)<=allowed,
            'historical seed scope drift')


def historical_copies(roots,name,allowed):
    # lstat distinguishes absence from a dangling link, special file or I/O error.
    copies=[]
    for root in dict.fromkeys(roots):
        path=root/name
        try:
            mode=path.lstat().st_mode
        except FileNotFoundError:
            continue
        require(stat.S_ISREG(mode),'seed source not regular '+name)
        copies.append(seed_source_path(root,name))
    require(bool(copies) or name in allowed,'missing reviewed seed source '+name)
    return copies


def seed_scope_paths(root):
    """Independently enumerate tracked, untracked and ignored JSON + local runs.

    Exclude only exact LF0 authority and reserved attempt outputs, never other historical runs.
    Scope is limited to these repository roots; external/non-JSON sources are not implied.
    """
    root=Path(root).resolve()
    reserved={CONTRACT,SEAL,AUTH}
    paths=set()
    def add(name):
        p=Path(name)
        require(not p.is_absolute() and '..' not in p.parts and p.as_posix()==name,
                'noncanonical seed scope path')
        if name in reserved or any(name==p or name.startswith(p+'/') for p in ATTEMPT_NAMESPACES):
            return
        paths.add(name)
        require(len(paths)<=SEED_SCOPE_MAX_FILES,'seed scope count cap')
    for args in (('ls-files','-z','--','*.json'),
                 ('ls-files','--others','--exclude-standard','-z','--','*.json'),
                 ('ls-files','--others','--ignored','--exclude-standard','-z','--','*.json')):
        for name in git(root,*args).decode().split('\0'):
            if name:add(name)
    scan=root/'m463_runs'
    require(not scan.is_symlink(),'seed scope root symlink')
    if scan.is_dir():
        for parent,dirs,files in os.walk(scan,followlinks=False):
            dirs[:]=sorted(d for d in dirs if (Path(parent)/d).relative_to(root).as_posix() not in ATTEMPT_NAMESPACES)
            require(not any((Path(parent)/d).is_symlink() for d in dirs),'seed scope directory symlink')
            for name in sorted(files):
                if name.lower().endswith('.json'):
                    add((Path(parent)/name).relative_to(root).as_posix())
    return sorted(paths)


def bind_seed_root(root,seed_root):
    root=Path(root).resolve()
    local=Path(seed_root)
    require(local.is_absolute() and local.is_dir() and local.resolve()==local,
            'exact historical seed root')
    def common(p):
        return (p/git(p,'rev-parse','--git-common-dir').decode().strip()).resolve()
    require(common(root)==common(local),'historical seed root repository identity')
    return local


def seed_source_path(root,name):
    root=Path(root).resolve()
    p=Path(name)
    require(not p.is_absolute() and '..' not in p.parts and p.as_posix()==name and bool(p.parts),
            'seed manifest path')
    cursor=root
    for part in p.parts:
        cursor=cursor/part
        require(not cursor.is_symlink(),'seed source symlink')
    require(cursor.is_file(),'seed source missing')
    return cursor


def reviewed_seed_digest(path,expected_bytes):
    """Stream exact reviewed redundant/noncontributing source; do not parse large JSON."""
    p=Path(path)
    require(type(expected_bytes) is int and 0<expected_bytes<=SEED_REVIEW_MAX_BYTES,
            'seed review byte cap')
    require(p.is_file() and not p.is_symlink() and p.stat().st_size==expected_bytes,'seed review size')
    h=hashlib.sha256(); total=0
    with p.open('rb') as f:
        before=os.fstat(f.fileno())
        while True:
            block=f.read(1024*1024)
            if not block:break
            total+=len(block)
            require(total<=expected_bytes,'seed review read cap')
            h.update(block)
        after=os.fstat(f.fileno())
    require(total==expected_bytes and (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'seed source changed')
    return h.hexdigest()


def verify_text_seed_rows(raw,excluded):
    """Two reviewed M461 summary files encode seed lists as text, not JSON arrays."""
    doc=json.loads(raw)
    provenance=doc['source_provenance']
    known={x['seed'] for x in provenance}
    require(len(provenance)==5 and len(known)==5 and all(type(x) is int for x in known)
            and known<=excluded,'M461 source seed provenance')
    rows=doc['rows']
    require(type(rows) is list and len(rows)==16,'M461 text seed row inventory')
    for row in rows:
        v=row['seeds']; n=row['n_valid_seeds']
        require(type(v) is str and type(n) is int and 1<=n<=5,'M461 text seed type')
        v=v.strip()
        require(re.fullmatch(r'[0-9]+(?:[\s,;|]+[0-9]+)*',v) is not None,
                'M461 text seed grammar')
        values=[int(x) for x in re.findall(r'[0-9]+',v)]
        require(len(values)==n and len(set(values))==n and set(values)<=known,
                'M461 text seed attribution')
    return len(rows)


def validate_resources(res):
    """Owner-managed disk capacity; retain bounded individual evidence reads."""
    require(type(res) is dict and set(res)==set(RESOURCE_KEYS),'resource schema')
    require(res['attempt_bytes'] is None and res['free_reserve_bytes'] is None,
            'Owner-managed disk capacity policy')
    require(all(type(res[k]) is int and res[k]>0 for k in RESOURCE_KEYS
                if k not in ('gpu_uuid','attempt_bytes','free_reserve_bytes')),'resource values')
    require(res['gpu_total_mib']==12288 and res['gpu_used_mib_exclusive']<=11674
            and res['gpu_used_mib_exclusive']<.95*12288 and res['sample_interval_seconds']<=2
            and re.fullmatch(r'GPU-[0-9a-fA-F-]+',res['gpu_uuid']) is not None,'GPU resource caps')
    return res


def validate_contract(c):
    fields={'schema','operation_caps','limits','resources','config_sha256','projection_sha256',
            'extra_modules','seed_root','seed_sources','seeds','stage','tier','optimizer_updates',
            'committed_training_transitions'}
    require(type(c) is dict and set(c)==fields and c['schema']=='LF0_NATIVE_CONTRACT_1','contract schema')
    require(canon(c['operation_caps'])==canon(integrated_native_caps()),'operation cap drift')
    require((c['stage'],c['tier'])==('LF1',0) and type(c['tier']) is int,'stage')
    require(type(c['optimizer_updates']) is int and c['optimizer_updates']==0 and
            type(c['committed_training_transitions']) is int and c['committed_training_transitions']==0,'ZERO SGD')
    require(all(is_sha(c[k]) for k in ('config_sha256','projection_sha256')),'config/projection hash')
    limits=c['limits']
    require(type(limits) is dict and set(limits)==set(LIMIT_KEYS) and
            all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in limits.values()),'numeric limits')
    require(0<limits['reset_min_height'] and 0<limits['reset_min_load_bw'] and limits['reset_max_tilt_deg']<=15
            and limits['action_abs']<=1e-6 and limits['logprob_abs']<=1e-4,'preserve action/logprob/pose guards')
    validate_resources(c['resources'])
    pins=c['extra_modules']
    require(type(pins) is dict and set(REQUIRED_EXTRA)<=set(pins),'extra dependency inventory')
    for name,row in pins.items():
        require(type(name) is str and type(row) is dict and set(row)=={'path','sha256'}
                and is_sha(row['sha256']) and type(row['path']) is str,'extra dependency row')
        p=Path(row['path'])
        require(not p.is_absolute() and '..' not in p.parts and bool(p.parts),'dependency path')
    seeds=c['seeds']
    require(type(seeds) is dict and set(seeds)=={'N1','N3','N4','N5'}
            and all(type(seeds[k]) is list and len(seeds[k])==n for k,n in [('N1',8),('N3',12),('N4',1),('N5',1)]),'seed manifest')
    all_seeds=sum((seeds[k] for k in ('N1','N3','N4','N5')),[])
    require(all(type(v) is int and 0<=v<2**32 for v in all_seeds) and len(set(all_seeds))==22,'seed disjointness')
    require(type(c['seed_root']) is str and Path(c['seed_root']).is_absolute()
            and '..' not in Path(c['seed_root']).parts,'seed root contract')
    require(type(c['seed_sources']) is dict and 0<len(c['seed_sources'])<=SEED_SCOPE_MAX_FILES,'seed source pins')
    for row in c['seed_sources'].values():
        require(type(row) is dict and set(row)=={'sha256','bytes','selectors','normalized_sha256','disposition'} and is_sha(row['sha256'])
                and type(row['bytes']) is int and 0<row['bytes']<=SEED_REVIEW_MAX_BYTES
                and type(row['selectors']) is list and all(type(x) is list and bool(x) and all(type(k) in (str,int) for k in x) for x in row['selectors']),'raw seed source selectors')
        if row['selectors']:
            require(row['disposition']=='SELECTED' and is_sha(row['normalized_sha256'])
                    and row['bytes']<=16*1024*1024,'selected seed source bound')
        else:
            require(row['disposition']=='REVIEWED_NO_NEW_SEED' and row['normalized_sha256'] is None,
                    'explicit noncontributing source disposition')
    require(len(c['seed_sources'])==SEED_REVIEW_COUNT and sha(canon(c['seed_sources']))==SEED_REVIEW_MAP_SHA,
            'exact reviewed seed source map')
    for name in c['seed_sources']:
        p=Path(name)
        require(not p.is_absolute() and '..' not in p.parts and bool(p.parts),'seed manifest path')
    return c


def authorize(root):
    """Exact three-edge branch-local admission; no authority from code or docs."""
    root=Path(root).resolve()
    require(git(root,'symbolic-ref','--short','HEAD').decode().strip()==BRANCH,'wrong branch')
    require(not git(root,'status','--porcelain','--untracked-files=no'),'dirty tracked state')
    head=git(root,'rev-parse','HEAD').decode().strip()
    seal_head=git(root,'rev-parse','HEAD^').decode().strip()
    source_head=git(root,'rev-parse','HEAD^^').decode().strip()
    require(git(root,'diff','--name-only',seal_head,head).decode().splitlines()==[AUTH],'Owner-only authority edge')
    require(git(root,'diff','--name-only',source_head,seal_head).decode().splitlines()==[SEAL],'static seal edge')
    require(git(root,'diff','--diff-filter=A','--name-only',seal_head,head).decode().splitlines()==[AUTH]
            and git(root,'diff','--diff-filter=A','--name-only',source_head,seal_head).decode().splitlines()==[SEAL],'new exclusive authority/seal files')
    for h in (head,seal_head):
        require(len(git(root,'rev-list','--parents','-n','1',h).split())==2,'linear admission edge')
    require(git(root,'rev-parse','HEAD:G1_RESEARCH_RULES.md').decode().strip()==ROOT_BLOB,'legacy root changed')
    c_raw=git(root,'show',source_head+':'+CONTRACT)
    contract=validate_contract(exact_json(c_raw))
    seal_raw=git(root,'show',seal_head+':'+SEAL)
    seal=exact_json(seal_raw)
    require(type(seal) is dict and set(seal)=={'schema','source_head','source_tree','contract_sha256',
            'focused_count','focused_passed','focused_failed','focused_skipped','static_log_sha256'} and
            seal['schema']=='LF0_STATIC_SEAL_1' and seal['source_head']==source_head and
            seal['source_tree']==git(root,'rev-parse',source_head+'^{tree}').decode().strip() and
            seal['contract_sha256']==sha(c_raw) and type(seal['focused_count']) is int and seal['focused_count']>=82
            and type(seal['focused_passed']) is int and seal['focused_passed']==seal['focused_count']
            and type(seal['focused_failed']) is int and seal['focused_failed']==0
            and type(seal['focused_skipped']) is int and seal['focused_skipped']==0
            and is_sha(seal['static_log_sha256']),'static seal')
    import ast
    test_files=git(root,'ls-tree','-r','--name-only',source_head,'research/locomotion_foundation').decode().splitlines()
    test_count=sum(sum(isinstance(n,ast.FunctionDef) and n.name.startswith('test_') for n in ast.walk(ast.parse(git(root,'show',source_head+':'+p)))) for p in test_files if Path(p).name.startswith('test_') and p.endswith('.py'))
    require(seal['focused_count']==test_count,'exact static test inventory')
    static_log=file_bytes(root/'m463_runs'/('lf0_static_'+source_head+'.log'),contract['resources']['log_bytes'])
    marker=b'LF0_STATIC_ADMISSION_PASS '+canon(dict(source_head=source_head,source_tree=seal['source_tree'],contract_sha256=seal['contract_sha256'],focused_count=test_count))
    require(sha(static_log)==seal['static_log_sha256'] and static_log.splitlines().count(marker)==1
            and len(re.findall(rb'(?m)^test_[^\n]* \.\.\. ok$',static_log))==test_count,'actual static log evidence')
    auth=exact_json(git(root,'show',head+':'+AUTH))
    expected=dict(schema='LF0_OWNER_NATIVE_ZERO_SGD_1',authority='OWNER_APPROVED_LF0_NATIVE_ONCE',
                  source_head=source_head,seal_head=seal_head,seal_sha256=sha(seal_raw),
                  contract_sha256=sha(c_raw),output=OUT)
    require(auth==expected,'held Owner authority')
    return auth,contract


def verify_seeds(root,c):
    from .numerical_proposal import HISTORICAL_ROOT_HEAD,B5_SEED_SOURCE_BLOB,MTR_SEED_SOURCE_BLOB
    raw=git(root,'show',HISTORICAL_ROOT_HEAD+':G1_RESEARCH_RULES.md')
    b5=git(root,'cat-file','blob',B5_SEED_SOURCE_BLOB)
    mtr=git(root,'cat-file','blob',MTR_SEED_SOURCE_BLOB)
    manifests={}
    from .numerical_proposal import TRACKED_SEED_FIELDS,extract_seed_manifest
    required=dict(TRACKED_SEED_FIELDS)
    require(set(required)<=set(c['seed_sources']),'tracked seed source coverage')
    local=bind_seed_root(root,c['seed_root'])
    source_scope=set(seed_scope_paths(root))
    local_scope=set(seed_scope_paths(local))
    allowed=validate_missing_allowance(c['seed_sources'],required)
    verify_seed_scope(source_scope|local_scope,c['seed_sources'],allowed)
    from .numerical_proposal import historical_seed_floor
    floor=historical_seed_floor(raw,b5,mtr)
    require(floor['sha256']==SEED_REVIEW_FLOOR_SHA and floor['count']==159,'reviewed historical floor')
    excluded=set(floor['excluded_seeds'])
    total_bytes=0; text_rows=0
    for name,fields in required.items():
        require(c['seed_sources'][name]['selectors']==[[k] for k in fields],'tracked seed selectors')
    expected={};missing=[]
    for name,pin in c['seed_sources'].items():
        # Never silently choose one copy if the same historical path has diverged.
        copies=historical_copies((Path(root).resolve(),local),name,allowed)
        if not copies:
            missing.append(name)
            continue
        p=copies[0]
        total_bytes+=len(copies)*pin['bytes']
        require(total_bytes<=SEED_SCOPE_TOTAL_BYTES,'historical aggregate byte cap')
        for duplicate in copies[1:]:
            require(reviewed_seed_digest(duplicate,pin['bytes'])==pin['sha256'],'seed source copy drift')
        if not pin['selectors']:
            require(reviewed_seed_digest(p,pin['bytes'])==pin['sha256'],'reviewed raw seed source digest')
            if name in TEXT_SEED_SOURCES:
                text_raw=file_bytes(p,16*1024*1024)
                require(sha(text_raw)==pin['sha256'],'text seed raw source drift')
                text_rows+=verify_text_seed_rows(text_raw,excluded)
            continue
        raw_manifest=file_bytes(p,16*1024*1024)
        require(len(raw_manifest)==pin['bytes'] and sha(raw_manifest)==pin['sha256'],'raw seed source digest')
        manifests[name]=extract_seed_manifest(raw_manifest,pin['selectors'])
        expected[name]=pin['normalized_sha256']
    candidates=sum((c['seeds'][k] for k in ('N1','N3','N4','N5')),[])
    result=validate_seed_candidate(raw,b5,mtr,manifests,candidates,expected_sources=expected)
    require(text_rows==32 and result['excluded_count']==159 and result['excluded_sha256']==SEED_REVIEW_FLOOR_SHA,
            'reviewed exclusion registry replay')
    return dict(result,raw_source_count=len(c['seed_sources']),selected_source_count=len(expected),
                raw_sources_sha256=sha(canon(c['seed_sources'])),text_seed_rows=text_rows,
                historical_bytes=total_bytes,verified_source_count=len(c['seed_sources'])-len(missing),
                missing_historical_sources=sorted(missing),
                missing_historical_policy='LF0_R3_EXACT_ABSENCE_ONLY_35')


def construct_native_env(cls,config,out,cap):
    """Preserve bounded model binding failure before the pre-N1 STOP."""
    from .reset_geometry import ResetModelBindingError
    try:
        return cls(config=config)
    except ResetModelBindingError as exc:
        raw=canon(exc.diagnostic)
        require(len(raw)<=min(cap,65536),'model binding failure cap')
        write_exclusive(Path(out)/'model_binding_failure.json',exc.diagnostic)
        raise


def load_native(root,c):
    """Called only by reserved worker after authority and seed verification."""
    auth,approved=authorize(root)
    require(c==approved and os.environ.get('LF0_NATIVE_ROLE')=='worker','native loader authority')
    out=root/OUT
    require(exact_json(file_bytes(out/'dispatch.json',65536))==dict(pid=os.getpid(),authorization=auth)
            and exact_json(file_bytes(out/'attempt.json',65536))==dict(authorization=auth,supervisor_pid=os.getppid()),'live native dispatch claim')
    from .source_projection import (prepare_native_source,project_fixture_joystick,project_geometry_reset,
                                    project_dynamic_reset,reset_extension_receipt,config_digest)
    from .model_binding import collision_source_witness,solver_source_witness,spatial_force_source_witness
    collision_source_witness(root,c)
    solver_source_witness(root,c)
    spatial_force_source_witness(root,c)
    from .native_binding import bound_class
    boot=native_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    require(not boot['reasons'],'native bootstrap '+str(boot['reasons']))
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==c['resources']['gpu_uuid'],'CUDA UUID environment')
    prepared=prepare_native_source()
    raw=Path(prepared['source_path']).read_bytes()
    projected=project_fixture_joystick(raw)
    require(sha(projected.encode())==c['projection_sha256'],'fixture projection digest')
    reset_projection=reset_extension_receipt(projected,c['projection_sha256'])
    projected=project_dynamic_reset(project_geometry_reset(projected))
    require(sha(projected.encode())==reset_projection['effective_projection_sha256'],'R6 effective projection')
    for name,row in c['extra_modules'].items():
        p=(root.parent/row['path']).resolve()
        require(p.is_relative_to(root.parent) and file_witness(p,row['sha256'])['status']=='MATCH','extra source '+name)
    shim=(root.parent/NVCC_REL).resolve()
    require(file_witness(shim,NVCC_SHA)['status']=='MATCH','NVCC source pin')
    sys.path.insert(0,str(shim.parent))
    from nvcc_compat import apply
    import nvcc_compat
    require(Path(nvcc_compat.__file__).resolve()==shim and 'jax' not in sys.modules,'NVCC origin/import order')
    shim_receipt=apply()
    require(shim_receipt.get('process_memory_only') is True,'NVCC process-only')
    import importlib
    import jax
    import jax.numpy as jp
    import numpy as np
    import mujoco as mj
    from mujoco import mjx
    from mujoco.mjx._src import support,forward
    from mujoco_playground._src import mjx_env
    from brax.training import types
    from brax.training.agents.ppo import networks,losses
    from brax.training.acme import running_statistics as stats,specs
    import optax
    require(jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1
            and jax.local_devices()[0].platform=='gpu','actual single CUDA device')
    require(not jax.config.jax_enable_x64,'float32 contract')
    for name,row in c['extra_modules'].items():
        mod=importlib.import_module(name)
        p=(root.parent/row['path']).resolve()
        require(Path(mod.__file__).resolve()==p and file_witness(p,row['sha256'])['status']=='MATCH','loaded extra source '+name)
    # Recheck installed file identities after imports, also bind imported origins.
    for pkg,rows in prepared['inventory']['packages'].items():
        for rel,row in rows.items():
            require(file_witness(row['path'],row['expected'])['status']=='MATCH','dependency drift '+rel)
            if rel.endswith('.py'):
                name=pkg+'.'+rel[:-3].replace('/','.')
                mod=sys.modules.get(name)
                if mod is not None:
                    require(Path(mod.__file__).resolve()==Path(row['path']).resolve(),'loaded origin '+name)
    ns={'__name__':'lf0_private_fixture_projection','__file__':prepared['source_path']}
    exec(compile(projected,'<lf0-native-exact-projection>','exec'),ns)
    config=ns['default_config']()
    require(config_digest(config)==c['config_sha256'],'effective config digest')
    cls=bound_class(ns['LF0Joystick'],jax,jp,mj,mjx,support,c['stage'],c['tier'],
                    asset_root=prepared['asset_root'],base_env_cls=mjx_env.MjxEnv,
                    mjx_forward_module=forward,expected_config_sha256=c['config_sha256'],
                    qualification_only=True,raw_trace=True,reset_limits=c['limits'])
    env=construct_native_env(cls,config,out,c['resources']['artifact_bytes'])
    from .model_binding import compare_model_copies
    model_copy=compare_model_copies(np,env.mj_model,env.mjx_model)
    return dict(model_copy=model_copy,env=env,jax=jax,jp=jp,np=np,mj=mj,mjx=mjx,support=support,forward=forward,
                types=types,networks=networks,losses=losses,stats=stats,specs=specs,optax=optax,
                projection_sha256=c['projection_sha256'],config_sha256=c['config_sha256'],
                boot=boot,nvcc=shim_receipt,reset_projection=reset_projection)


class OperationLedger:
    """Reserve logical operations BEFORE dispatch, count completion after sync."""
    def __init__(self,path):
        self.out=Path(path).open('xb')
        self.phase=None
        self.index=0
        self.pending=None
        self.counts=None
        self.caps={x['phase']:x for x in integrated_native_caps()['phases']}

    def event(self,value):
        raw=canon(value)+b'\n'
        require(self.out.write(raw)==len(raw),'operation ledger write')
        self.out.flush()
        os.fsync(self.out.fileno())

    def start(self,phase):
        require(self.pending is None and self.phase is None and self.index<len(PHASES)
                and phase==PHASES[self.index],'phase order')
        self.phase=phase
        self.counts=dict.fromkeys(COUNTERS,0)
        self.event(dict(event='phase_start',phase=phase))

    def operation(self,kind,n,edge):
        require(self.phase is not None and type(n) is int and n>0 and kind in ('reset','control','cpu_forward'),'operation schema')
        if edge=='begin':
            require(self.pending is None,'nested operation')
            delta=dict.fromkeys(COUNTERS,0)
            if kind=='reset':delta.update(resets=n,forwards=n)
            elif kind=='control':delta.update(control_transitions=n,integrations=10*n,forwards=11*n)
            else:delta.update(cpu_forwards=n)
            names=dict(control_transitions='control_transitions',resets='reset_cap',cpu_forwards='cpu_forward_cap',
                       integrations='integration_cap',forwards='forward_cap')
            cap=self.caps[self.phase]
            require(all(self.counts[k]+delta[k]<=cap[v] for k,v in names.items()),'operation cap')
            self.pending=(kind,n,delta)
        elif edge=='end':
            require(self.pending is not None and self.pending[:2]==(kind,n),'operation completion')
            for k,v in self.pending[2].items():self.counts[k]+=v
            self.pending=None
        else:raise ValueError('operation edge')
        self.event(dict(event=edge,phase=self.phase,kind=kind,n=n))

    def finish(self):
        require(self.pending is None and self.phase is not None,'incomplete operation')
        check_phase_counts(self.phase,self.counts)
        self.event(dict(event='phase_end',phase=self.phase,counts=self.counts))
        self.index+=1
        self.phase=None

    def call(self,kind,n,fn,sync):
        self.operation(kind,n,'begin')
        value=fn()
        sync(value)
        self.operation(kind,n,'end')
        return value

    def close(self):
        self.out.close()


def save_json(out,name,value,cap):
    return write_gae_evidence(out/name,value,max_bytes=cap)


def save_packet(out,name,jax,np,value,cap):
    from .fullstate import leaf_packet
    raw=leaf_packet(jax,np,value,cap)
    with (out/name).open('xb') as f:
        require(f.write(raw)==len(raw),'packet write')
        f.flush();os.fsync(f.fileno())
    return dict(bytes=len(raw),sha256=sha(raw))


def endpoint_contact_evidence(np,state):
    """Actual view measurements already computed by step; no new physics."""
    def clean(v):
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list):return [clean(x) for x in v]
        if isinstance(v,float) and not math.isfinite(v):return str(v)
        return v
    def convert(v):
        if isinstance(v,dict):return {k:convert(x) for k,x in v.items()}
        return clean(np.asarray(v).tolist())
    keys=('lf0_contact_detail','lf0_physical','lf0_load_bw','lf0_slip_by_foot','lf0_reward_raw')
    return {k:convert(state.info[k]) for k in keys}


def batch_contact_failure(jax,np,state,witness,before=None,action=None,requested=None,predicates=None):
    """Capture all invalid lanes, at most eight detailed existing observations."""
    valid=np.asarray(witness,dtype=bool)
    if valid.ndim!=1:raise ValueError('batch contact failure mask')
    n=len(valid);finite=np.ones(n,dtype=bool)
    for x in jax.tree_util.tree_leaves(state):
        a=np.asarray(x)
        if a.dtype.kind in 'fc':
            if a.ndim<1 or a.shape[0]!=n:raise ValueError('batch contact failure shape')
            finite &= np.all(np.isfinite(a).reshape(n,-1),axis=1)
    bad=np.flatnonzero(~valid|~finite)
    detail=[]
    for i in bad[:8]:
        one=jax.tree_util.tree_map(lambda x:x[int(i)],state)
        row=dict(lane=int(i),endpoint=endpoint_contact_evidence(np,one))
        if before is not None:
            def lane(x):
                a=np.asarray(x[int(i)])
                return a.tolist() if np.isfinite(a).all() else str(a)
            row.update(before_observation=jax.tree_util.tree_map(lane,before.obs),terminal_observation=jax.tree_util.tree_map(lane,state.obs),
                action=lane(action),requested_target=lane(requested),predicates={k:bool(np.asarray(v)[i]) for k,v in predicates.items()},
                substeps=jax.tree_util.tree_map(lane,state.info['lf0_substeps']))
        detail.append(row)
    return dict(invalid_lanes=bad.tolist(),nonfinite_lanes=np.flatnonzero(~finite).tolist(),
                detailed_lanes=detail,detail_limit=8)


def native_phases(api,c,out,ledger):
    from .model_binding import cpu_reset_witness,mjx_reset_witness
    from .native_binding import paired_euler_states,collector_factory,fresh_boundary
    from .foundation_contract import transition_cases,transition_numerator
    from .fullstate import TypedLeafSerializer,write_snapshot,verify_device_roundtrip,leaf_packet
    from .scratch_ppo import make_learner
    from .qualification_reader import (write_rollout_evidence,write_compact_evidence,
                                       replay_reset_pair,reset_acceleration_report,replay_reset_geometry,
                                       replay_reset_velocity)
    from .reset_geometry import reset_diagnostic,batch_reset_failure
    env,jax,jp,np,mj,mjx=(api[k] for k in ('env','jax','jp','np','mj','mjx'))
    limits,res=c['limits'],c['resources']
    cap=res['artifact_bytes']; snapcap=res['snapshot_bytes']
    artifacts={}
    model=env.lf0_model_witness
    artifacts['model.json']=save_json(out,'model.json',model,cap)
    reward_terms=tuple('reward/'+k for k in env._config.reward_config.scales.keys())
    artifacts['identity.json']=save_json(out,'identity.json',dict(config_sha256=api['config_sha256'],
            projection_sha256=api['projection_sha256'],config=env._config.to_dict(),
            reward_terms=reward_terms,boot=api['boot'],nvcc=api['nvcc'],model_copy=api['model_copy'],
            collision_adapter=api['collision_adapter'],solver_adapter=api['solver_adapter'],
            reset_projection=api['reset_projection'],spatial_force_adapter=api['spatial_force_adapter']),cap)
    ledger.start('N1')
    starts=[]; rows=[]
    for i,seed in enumerate(c['seeds']['N1']):
        scale=(1.,.5,1.5)[i] if i<3 else None
        state=ledger.call('reset',1,lambda:env.reset(jax.random.PRNGKey(seed),scale),jax.block_until_ready)
        name='N1_%02d_start.leaf'%i
        artifacts[name]=save_packet(out,name,jax,np,state.data,snapcap)
        device=mjx_reset_witness(jax,np,api['support'],env.mjx_model,state.data)
        cpu=ledger.call('cpu_forward',1,lambda:cpu_reset_witness(mj,np,env.mj_model,
                        np.asarray(state.data.qpos),np.asarray(state.data.qvel)),lambda _:None)
        row=dict(index=i,seed=seed,fixture_scale=scale,cpu=cpu,device=device,start_packet=name,
                 contact_valid=bool(state.info['lf0_contact_valid']),
                 observation_shapes=[list(state.obs[k].shape) for k in ('state','privileged_state')],
                 reset_geometry=jax.tree_util.tree_map(lambda x:np.asarray(x).tolist(),state.info['lf0_reset_geometry']))
        # Persist both raw sides before any numerical parity rejection.
        row['acceleration_report']=reset_acceleration_report(np,cpu,device,limits)
        pair_name='N1_%02d_pair.json'%i
        artifacts[pair_name]=save_json(out,pair_name,row,cap)
        require(row['observation_shapes']==[[103],[216]],'N1 observation layout')
        require(row['contact_valid'],'N1 reset contact validity')
        replay=replay_reset_pair(np,cpu,device,model,limits)
        replay['reset_geometry']=replay_reset_geometry(np,row['reset_geometry'],device['qpos'],model,limits)
        replay_reset_velocity(np,row['reset_geometry'],device['qvel'])
        replay_name='N1_%02d_replay.json'%i
        artifacts[replay_name]=save_json(out,replay_name,replay,cap)
        rows.append(row);starts.append(state.data)
    artifacts['N1.json']=save_json(out,'N1.json',rows,cap)
    ledger.finish()
    ledger.start('N2')
    index=[]
    for i,start in enumerate(starts):
        action=jp.zeros(29,dtype=jp.float32)
        if i%4==1:action=jp.full((29,),.25,dtype=jp.float32)
        elif i%4==2:action=jp.full((29,),-.25,dtype=jp.float32)
        elif i%4==3:action=jp.where(jp.arange(29)%2==0,.25,-.25).astype(jp.float32)
        target,valid=env.lf0_target(action)
        require(bool(valid),'N2 target')
        pair=ledger.call('control',2,lambda:paired_euler_states(jax,jp,mjx.step,api['forward'].forward,
                         api['forward'].euler,env.mjx_model,start,target,env._lf0_physical_sample),jax.block_until_ready)
        names={}
        from .fullstate import compare_actual_trees
        for key in ('original','instrumented','original_view','instrumented_view'):
            name='N2_%02d_%s.leaf'%(i,key)
            artifacts[name]=save_packet(out,name,jax,np,pair[key],snapcap);names[key]=name
        trace=jax.tree_util.tree_map(lambda v:np.asarray(v).tolist(),pair['substeps'])
        row=dict(index=i,start_packet='N1_%02d_start.leaf'%i,action=np.asarray(action).tolist(),target=np.asarray(target).tolist(),
                 packets=names,substeps=trace,execution_context='LF0_MATCHED_SCAN_EULER_V1')
        pair_name='N2_%02d_pair.json'%i
        artifacts[pair_name]=save_json(out,pair_name,row,cap)
        source_type=np.asarray(start.efc_type)
        require(source_type.dtype in (np.dtype('int32'),np.dtype('int64')) and source_type.ndim==1,
                'N2 source constraint metadata')
        for key in names:
            actual_type=np.asarray(pair[key].efc_type)
            require(actual_type.dtype==np.dtype('int32') and np.array_equal(source_type,actual_type),
                    'N2 constraint metadata '+key)
        for a,b in (('original','instrumented'),('original_view','instrumented_view')):
            witness=compare_actual_trees(jax,np,pair[a],pair[b])
            require(all(x['max_abs_error']<=limits['euler_abs'] for x in witness['leaves']),'N2 Euler parity')
        index.append(row)
    artifacts['N2.json']=save_json(out,'N2.json',index,cap)
    del starts,rows
    ledger.finish()
    ledger.start('N3')
    records=[]
    plan=transition_cases(c['stage'],c['tier'])[0]
    for i,(fixture,seed) in enumerate(zip(lifecycle_fixtures(),c['seeds']['N3'])):
        state=ledger.call('reset',1,lambda:env.reset(jax.random.PRNGKey(seed)),jax.block_until_ready)
        diagnostic_name='N3_%02d_start_reset.json'%i
        artifacts[diagnostic_name]=save_json(out,diagnostic_name,reset_diagnostic(np,state),cap)
        start_name='N3_%02d_start.leaf'%i
        artifacts[start_name]=save_packet(out,start_name,jax,np,state.data,snapcap)
        require(bool(state.info['lf0_reset_geometry']['valid']) and bool(state.info['lf0_contact_valid']),'N3 initial reset geometry')
        info=dict(state.info)
        ass=dict(info['lf0_assignment'],kind=jp.int32(1),slot=jp.int32(0),
                 plan=jp.asarray(plan,dtype=jp.int32),tick=jp.int32(fixture['assignment_tick']))
        command=jp.asarray(transition_numerator(plan,fixture['assignment_tick']),dtype=jp.float32)/jp.float32(25000)
        info.update(lf0_assignment=ass,command=command,step=jp.int32(fixture['episode_step']),
                    lf0_fixture_terminal=jp.asarray(fixture['terminal_injected']))
        # Only the command fields are deliberately injected; no extra native
        # forward or reset, no physical success claim from this fixture.
        obs={k:v.at[9:12].set(command) for k,v in state.obs.items()}
        state=state.replace(info=info,obs=obs)
        action=jp.zeros(29,dtype=jp.float32)
        terminal=ledger.call('control',1,lambda:env.step(state,action),jax.block_until_ready)
        actual_done=bool(terminal.info['lf0_native_done'])
        done=bool(terminal.done)
        timeout=int(terminal.info['step'])>=1000 and not done
        closed=done or timeout
        contact_name='N3_%02d_contact.json'%i
        artifacts[contact_name]=save_json(out,contact_name,endpoint_contact_evidence(np,terminal),cap)
        name='N3_%02d_terminal.leaf'%i
        artifacts[name]=save_packet(out,name,jax,np,terminal.data,snapcap)
        precheck=dict(fixture=fixture,seed=seed,actual_done=actual_done,done=done,timeout=timeout,
                      contact_valid=bool(terminal.info['lf0_contact_valid']),
                      substeps_finite=bool(terminal.info['lf0_substeps']['finite']),
                      substeps=int(terminal.info['lf0_substeps']['count']),terminal_packet=name)
        name='N3_%02d_precheck.json'%i
        artifacts[name]=save_json(out,name,precheck,cap)
        require(precheck['contact_valid'] and precheck['substeps_finite'] and precheck['substeps']==10,'N3 physical validity')
        from .qualification_reader import replay_slip
        replay_slip(np,endpoint_contact_evidence(np,terminal),model,limits)
        # An unexpected natural terminal prevents the intended live/timeout
        # test. No retry, no relabeling as intended outcome.
        require(not actual_done,'N3 unexpected natural termination')
        key=jax.random.fold_in(jax.random.PRNGKey(seed),1)
        if closed:
            successor,key_after,ep=ledger.call('reset',1,lambda:fresh_boundary(jax,jp,env.reset,terminal,key,
                                   jp.int32(0),jp.array(True)),jax.block_until_ready)
        else:successor,key_after,ep=terminal,key,jp.int32(0)
        diagnostic_name='N3_%02d_successor_reset.json'%i
        artifacts[diagnostic_name]=save_json(out,diagnostic_name,
            reset_diagnostic(np,successor) if closed else None,cap)
        successor_name='N3_%02d_successor.leaf'%i
        artifacts[successor_name]=save_packet(out,successor_name,jax,np,successor.data,snapcap)
        if closed:require(bool(successor.info['lf0_reset_geometry']['valid']) and bool(successor.info['lf0_contact_valid']),'N3 fresh reset geometry')
        def meta(s):
            return dict(command=np.asarray(s.info['command']).tolist(),
                        used_command=np.asarray(s.info['lf0_used_command']).tolist(),
                        observation={k:np.asarray(v).tolist() for k,v in s.obs.items()},
                        tick=int(s.info['lf0_assignment']['tick']),step=int(s.info['step']),
                        kind=int(s.info['lf0_assignment']['kind']),slot=int(s.info['lf0_assignment']['slot']),
                        phase=np.asarray(s.info['phase']).tolist(),phase_dt=np.asarray(s.info['phase_dt']).tolist(),
                        last_act=np.asarray(s.info['last_act']).tolist(),last_last_act=np.asarray(s.info['last_last_act']).tolist(),
                        qpos=np.asarray(s.data.qpos).tolist(),ctrl=np.asarray(s.data.ctrl).tolist(),time=float(s.data.time),
                        assignment_key=np.asarray(s.info['lf0_assignment']['key']).tolist(),
                        substeps=int(s.info['lf0_substeps']['count']))
        rec=dict(fixture=fixture,seed=seed,before=meta(state),terminal=meta(terminal),successor=meta(successor),
                 actual_done=actual_done,done=done,timeout=timeout,episode=int(ep),
                 action=np.asarray(action).tolist(),reward=float(terminal.reward),
                 reward_terms={k:float(v) for k,v in terminal.metrics.items() if k.startswith('reward/')},
                 raw_terms={k:float(v) for k,v in terminal.info['lf0_reward_raw'].items()},
                 reset_key_before=np.asarray(key).tolist(),reset_key_after=np.asarray(key_after).tolist(),
                 reset_geometry=jax.tree_util.tree_map(lambda x:np.asarray(x).tolist(),state.info['lf0_reset_geometry']),
                 successor_reset_geometry=jax.tree_util.tree_map(lambda x:np.asarray(x).tolist(),successor.info['lf0_reset_geometry']) if closed else None)
        name='N3_%02d_pair.json'%i
        artifacts[name]=save_json(out,name,rec,cap)
        from .qualification_reader import replay_lifecycle_fixture
        replay_lifecycle_fixture(rec,c['stage'],c['tier'],reward_terms,limits)
        replay_reset_geometry(np,rec['reset_geometry'],rec['before']['qpos'],model,limits)
        replay_reset_velocity(np,rec['reset_geometry'],np.asarray(state.data.qvel))
        if closed:
            replay_reset_geometry(np,rec['successor_reset_geometry'],rec['successor']['qpos'],model,limits)
            replay_reset_velocity(np,rec['successor_reset_geometry'],np.asarray(successor.data.qvel))
        from .qualification_reader import replay_raw_reward
        replay_raw_reward(rec['raw_terms'],rec['reward_terms'],env._config.reward_config.scales.to_dict(),limits)
        records.append(rec)
    artifacts['N3.json']=save_json(out,'N3.json',records,cap)
    ledger.finish()
    for phase,lanes,raw in (('N4',16,True),('N5',8192,False)):
        ledger.start(phase)
        env.lf0_raw_trace=raw
        def reset_failure(kind,tick,state,eligible,valid):
            # Called only after the actual reset ledger END and before STOP.
            name=phase+'_reset_failure.json'
            save_json(out,name,dict(phase=phase,kind=kind,tick=tick,
                       **batch_reset_failure(jax,np,state,eligible,valid,include_solver=True)),cap)
        def contact_failure(tick,state,valid,before,action,requested,predicates):
            save_json(out,phase+'_contact_failure.json',dict(phase=phase,tick=tick,
                      **batch_contact_failure(jax,np,state,valid,before,action,requested,predicates)),cap)
        init,collect=collector_factory(jax,jp,api['types'],env,lanes,32,qualification_only=True,
                                       operation=ledger.operation,reset_failure=reset_failure,contact_failure=contact_failure)
        initialize,audit=make_learner(jax,jp,api['optax'],api['networks'],api['losses'],api['stats'],
                                      api['specs'],qualification_only=True,lanes=lanes,unroll=32)
        state=initialize(c['seeds'][phase][0],init)
        serializer=TypedLeafSerializer(jax,np,snapcap)
        name=phase+'_initial.leaf'
        receipt=write_snapshot(serializer,state,out/name,snapcap)
        artifacts[name]=dict(bytes=receipt['bytes'],sha256=receipt['sha256'])
        restored,witness=verify_device_roundtrip(jax,np,serializer,state,out/name,receipt,jax.local_devices()[0])
        require(witness['exact'],'typed device roundtrip')
        del state
        def frozen(s):
            return {k:s[k] for k in ('params','optimizer','normalizer','sgd_key','env_steps','optimizer_updates','rollouts')}
        before=sha(leaf_packet(jax,np,frozen(restored),snapcap))
        def behavior_capture(data,stacked,matched,delivered_logits,stacked_logits,matched_logits):
            from .qualification_reader import replay_behavior_packet,replay_behavior_logits
            def clean(x):
                a=np.asarray(x)
                finite=np.isfinite(a)
                return np.where(finite,a,0.),finite
            s,sf=clean(stacked);m,mf=clean(matched)
            packet=dict(obs=np.asarray(data.observation['state']),raw=np.asarray(data.extras['policy_extras']['raw_action']),
                action=np.asarray(data.action),delivered=np.asarray(data.extras['policy_extras']['log_prob']),
                stacked=s,matched=m,stacked_finite=sf,matched_finite=mf)
            name=phase+'_behavior.leaf'
            artifacts[name]=save_packet(out,name,jax,np,packet,cap)
            logit_packet={}
            for key,value in (('delivered',delivered_logits),('stacked',stacked_logits),('matched',matched_logits)):
                a=np.asarray(value);finite=np.isfinite(a)
                logit_packet[key]=np.where(finite,a,np.float32(0))
                logit_packet[key+'_finite']=finite
            name=phase+'_behavior_logits.leaf'
            artifacts[name]=save_packet(out,name,jax,np,logit_packet,cap)
            diagnostic=replay_behavior_logits(np,packet,logit_packet,lanes,32)
            name=phase+'_behavior_logits.json'
            artifacts[name]=save_json(out,name,diagnostic,cap)
            del logit_packet
            name=phase+'_rollout.json'
            if raw:
                artifacts[name]=write_rollout_evidence(out/name,data,lanes=lanes,unroll=32,max_bytes=cap)
            else:
                artifacts[name]=write_compact_evidence(out/name,np,data,lanes=lanes,unroll=32,max_bytes=cap)
            ex=data.extras['state_extras']
            closed=np.asarray(ex['lf0_closed'],dtype=bool)
            clearance=np.asarray(ex['lf0_reset_clearance']);load=np.asarray(ex['lf0_reset_load']);valid=np.asarray(ex['lf0_reset_valid'])
            sampled=np.asarray(ex['lf0_reset_sampled_base_twist'])
            sampled_joint=np.asarray(ex['lf0_reset_sampled_joint_max'])
            effective=np.asarray(ex['lf0_reset_max_abs_qvel'])
            records=[]
            for t in range(32):
                lanes_reset=np.flatnonzero(closed[:,t])
                records.append(dict(tick=t,lanes=lanes_reset.tolist(),clearance=clearance[lanes_reset,t].tolist(),
                                    load_bw=load[lanes_reset,t].tolist(),valid=valid[lanes_reset,t].tolist(),
                                    sampled_base_twist=sampled[lanes_reset,t].tolist(),
                                    sampled_joint_max=sampled_joint[lanes_reset,t].tolist(),
                                    max_abs_qvel=effective[lanes_reset,t].tolist()))
            for rec in records:
                t=rec['tick'];ids=rec['lanes']
                for k in ('sampled_joints','effective_joints','pose_index','pose_gaps','support_margin'):
                    rec[k]=np.asarray(ex['lf0_reset_'+k])[ids,t].tolist()
            name=phase+'_reset_geometry.json'
            artifacts[name]=save_json(out,name,records,cap)
            pairs,_=jax.tree_util.tree_flatten_with_path(dict(params=restored['params'],normalizer=restored['normalizer']))
            weights={jax.tree_util.keystr(k):np.asarray(v) for k,v in pairs}
            report=replay_behavior_packet(np,weights,packet,lanes,32,limits)
            name=phase+'_behavior.json'
            artifacts[name]=save_json(out,name,report,cap)
            return bool(report['pass'] and all(diagnostic[key]['nonfinite_rows']==0 for key in ('delivered','stacked','matched')))
        try:
            result=audit(restored,collect,gae_lanes=tuple(range(16)) if raw else (),behavior_capture=behavior_capture)
        finally:
            # Capture frozen learning identity even when numerical audit STOPs.
            after=sha(leaf_packet(jax,np,frozen(restored),snapcap))
            require(before==after,'ZERO SGD frozen state changed')
            name=phase+'_frozen.leaf'
            artifacts[name]=save_packet(out,name,jax,np,frozen(restored),snapcap)
            require(artifacts[name]['sha256']==before,'frozen packet identity')
            name=phase+'_continuity.json'
            artifacts[name]=save_json(out,name,dict(initial_snapshot=receipt,before=before,after=after,
                            device_exact=witness['exact'],device_leaves=witness['leaves'],
                            optimizer_updates=0,committed_training_transitions=0),cap)
        if raw:
            name=phase+'_gae.json'
            artifacts[name]=save_json(out,name,result['gae'],cap)
        del result,restored,witness,init,collect,initialize,audit,serializer
        ledger.finish()
    return artifacts


def gpu_sample(resources):
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.total,memory.used',
                                 '--format=csv,noheader,nounits'],timeout=5,text=True)
    rows=[x.strip().split(',') for x in raw.splitlines() if x.strip()]
    match=[r for r in rows if len(r)==3 and r[0].strip()==resources['gpu_uuid']]
    require(len(match)==1,'GPU UUID')
    total,used=(int(x.strip()) for x in match[0][1:])
    require(total==resources['gpu_total_mib'] and 0<=used<resources['gpu_used_mib_exclusive'],'GPU memory limit')
    return dict(uuid=resources['gpu_uuid'],total_mib=total,used_mib=used)


def storage_check(out,res):
    """Check artifact integrity/read bounds only; disk capacity is Owner-managed."""
    for p in out.iterdir():
        require(p.is_file() and not p.is_symlink(),'unexpected artifact path')
        n=p.stat().st_size
        limit=res['log_bytes'] if p.suffix=='.log' else res['snapshot_bytes'] if p.suffix=='.leaf' else res['artifact_bytes']
        require(n<=limit,'artifact cap '+p.name)


def write_exclusive(path,value):
    raw=canon(value)
    with Path(path).open('xb') as f:
        require(f.write(raw)==len(raw),'receipt write')
        f.flush();os.fsync(f.fileno())


def worker(root):
    auth,c=authorize(root)
    out=root/OUT
    claim=exact_json(file_bytes(out/'attempt.json',65536))
    require(claim==dict(authorization=auth,supervisor_pid=os.getppid()),'worker parent claim')
    require(os.environ.get('LF0_NATIVE_ROLE')=='worker','worker role')
    import ctypes
    parent=os.getppid()
    require(parent>1 and ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0
            and os.getppid()==parent,'parent death guard')
    write_exclusive(out/'dispatch.json',dict(pid=os.getpid(),authorization=auth))
    seed=verify_seeds(root,c)
    write_exclusive(out/'seed_receipt.json',seed)
    ledger=OperationLedger(out/'operations.jsonl')
    try:
        api=load_native(root,c)
        from .model_binding import install_plane_box_adapter,install_cpu_style_solver_adapter,install_spatial_force_adapter
        api['collision_adapter'],restore=install_plane_box_adapter(root,c,api)
        try:
            api['solver_adapter'],restore_solver=install_cpu_style_solver_adapter(root,c,api)
            try:
                api['spatial_force_adapter'],restore_spatial=install_spatial_force_adapter(root,c,api)
                try:artifacts=native_phases(api,c,out,ledger)
                finally:restore_spatial()
            finally:restore_solver()
        finally:restore()
    finally:ledger.close()
    require(ledger.index==5 and ledger.pending is None,'phase completeness')
    artifacts['operations.jsonl']=dict(bytes=(out/'operations.jsonl').stat().st_size,
                                      sha256=sha(file_bytes(out/'operations.jsonl',c['resources']['artifact_bytes'])))
    artifacts['seed_receipt.json']=dict(bytes=(out/'seed_receipt.json').stat().st_size,
                                      sha256=sha(file_bytes(out/'seed_receipt.json',65536)))
    require(authorize(root)==(auth,c),'authority changed')
    write_exclusive(out/'producer.json',dict(authorization=auth,artifacts=artifacts,
                        optimizer_updates=0,committed_training_transitions=0))
    print('LF0_PRODUCER_COMPLETE_ZERO_SGD',flush=True)


def supervise(root):
    import selectors
    auth,c=authorize(root)
    res=c['resources']; out=root/OUT
    require(out.parent.is_dir() and out.parent.resolve()==out.parent and not out.parent.is_symlink(),'output parent')
    # Owner manages free space; real filesystem write failures remain fail-closed.
    # Fixed one-use namespace. A STOP attempt is never removed to retry.
    out.mkdir(exist_ok=False)
    write_exclusive(out/'attempt.json',dict(authorization=auth,supervisor_pid=os.getpid()))
    p=None;rc=None;error=None;decision=None;evidence_sha=None
    started=time.monotonic()
    deadline=started+res['deadline_seconds']
    try:
        with (out/'worker.log').open('xb') as log,(out/'gpu.jsonl').open('xb') as gpu:
            def sample():
                row=dict(elapsed=time.monotonic()-started,**gpu_sample(res))
                gpu.write(canon(row)+b'\n');gpu.flush();os.fsync(gpu.fileno())
                storage_check(out,res)
            sample()
            env=dict(os.environ,LF0_NATIVE_ROLE='worker')
            p=subprocess.Popen([sys.executable,'-B','-u','-m',MODULE,'worker'],cwd=root,env=env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                next_sample=time.monotonic()+res['sample_interval_seconds']
                while True:
                    now=time.monotonic()
                    require(now<deadline,'watchdog')
                    if now>=next_sample:
                        sample();next_sample=time.monotonic()+res['sample_interval_seconds']
                    if not sel.select(timeout=min(.5,max(.001,next_sample-now))):continue
                    b=os.read(p.stdout.fileno(),65536)
                    if not b:break
                    require(log.tell()+len(b)<=res['log_bytes'],'worker log cap')
                    log.write(b);log.flush()
                    sys.stdout.buffer.write(b);sys.stdout.buffer.flush()
                rc=p.wait(timeout=max(.001,deadline-time.monotonic()))
                require(rc==0,'worker rc '+str(rc))
                sample()
            log.flush();os.fsync(log.fileno())
        require(authorize(root)==(auth,c),'authority drift')
        run_reader(root,out,deadline,res)
        decision=exact_json(file_bytes(out/'reader.json',res['artifact_bytes']))
        require(decision.get('status')=='LF0_NATIVE_TECHNICAL_EVIDENCE_REPLAYED'
                and decision.get('lf1_authorized') is False,'reader result')
        storage_check(out,res)
        require(time.monotonic()<deadline,'reader watchdog')
        evidence_sha={name:sha(file_bytes(out/name,res['log_bytes'] if name.endswith('.log') else res['artifact_bytes']))
                      for name in ('worker.log','reader.log','gpu.jsonl','producer.json','reader.json')}
    except BaseException as e:
        error=type(e).__name__+': '+str(e)
        raise
    finally:
        if p is not None:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
            rc=p.returncode
            if p.stdout:p.stdout.close()
        receipt=dict(status='STOP' if error is not None or decision is None else 'NATIVE_EVIDENCE_REPLAYED',
                     authorization=auth,worker_rc=rc,error=error,elapsed_seconds=time.monotonic()-started,
                     lf1_authorized=False)
        if decision is not None and error is None:
            receipt['evidence_sha256']=evidence_sha
        write_exclusive(out/'attempt_result.json',receipt)
        print(canon(receipt).decode(),flush=True)


def reader(root):
    auth,c=authorize(root)
    out=root/OUT
    require(os.environ.get('LF0_NATIVE_ROLE')=='reader' and
            exact_json(file_bytes(out/'attempt.json',65536))==dict(authorization=auth,supervisor_pid=os.getppid()),'reader parent claim')
    import ctypes
    parent=os.getppid()
    require(parent>1 and ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0
            and os.getppid()==parent,'reader parent death guard')
    forbidden={'jax','jaxlib','mujoco','mujoco_playground','brax','optax','flax'}
    require(not any(k.split('.')[0] in forbidden for k in sys.modules),'reader native preimport')
    from .qualification_reader import read_native_attempt
    decision=read_native_attempt(root,out,auth,c)
    require(not any(k.split('.')[0] in forbidden for k in sys.modules),'reader native import')
    write_exclusive(out/'reader.json',decision)
    print('LF0_READER_COMPLETE_ZERO_SGD',flush=True)


def run_reader(root,out,deadline,res):
    import selectors
    env=dict(os.environ,LF0_NATIVE_ROLE='reader')
    with (out/'reader.log').open('xb') as log:
        p=subprocess.Popen([sys.executable,'-B','-u','-m',MODULE,'reader'],cwd=root,env=env,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                while True:
                    require(time.monotonic()<deadline,'reader watchdog')
                    storage_check(out,res)
                    if not sel.select(timeout=.5):continue
                    b=os.read(p.stdout.fileno(),65536)
                    if not b:break
                    require(log.tell()+len(b)<=res['log_bytes'],'reader log cap')
                    log.write(b);log.flush()
                    sys.stdout.buffer.write(b);sys.stdout.buffer.flush()
            require(p.wait(timeout=max(.001,deadline-time.monotonic()))==0,'reader rc')
        finally:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
            p.stdout.close();log.flush();os.fsync(log.fileno())


def read_default_config(source):
    """Read only the pinned default_config literal tree; never execute imports."""
    import ast
    fn=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='default_config']
    require(len(fn)==1 and len(fn[0].body)==1 and isinstance(fn[0].body[0],ast.Return),'default config function')
    def value(node):
        if isinstance(node,ast.Call):
            require(isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=='config_dict' and node.func.attr=='create' and not node.args
                    and all(k.arg is not None for k in node.keywords),'default config call')
            out={k.arg:value(k.value) for k in node.keywords}
            require(len(out)==len(node.keywords),'default config key collision')
            return out
        return ast.literal_eval(node)
    return value(fn[0].body[0].value)


def find_module_origin(name):
    """Resolve each component within its parent's search paths, without imports.

    A dotted fullname for an implicit namespace causes CPython's
    _NamespacePath to look up the absent parent in sys.modules. Use only
    the leaf name with explicit paths and freeze namespace locations at
    each level; this preserves search order without executing packages.
    """
    from importlib.machinery import PathFinder
    parts=name.split('.')
    if not all(p.isidentifier() for p in parts):
        raise ValueError('module name')
    paths=list(sys.path)
    for i,part in enumerate(parts):
        spec=PathFinder.find_spec(part,paths)
        if spec is None:return None
        if i==len(parts)-1:
            return Path(spec.origin).resolve() if spec.origin else None
        if spec.submodule_search_locations is None:return None
        paths=list(spec.submodule_search_locations)


def target_inventory(root,seed_root):
    """One read-only target evidence collection; ZERO native simulation/SGD."""
    from .source_inventory import host_bootstrap_identity
    from .source_projection import prepare_native_source,project_fixture_joystick,config_digest
    from .numerical_proposal import (TRACKED_SEED_FIELDS,extract_seed_manifest,historical_seed_floor,
                                    HISTORICAL_ROOT_HEAD,B5_SEED_SOURCE_BLOB,MTR_SEED_SOURCE_BLOB)
    from importlib import metadata
    root=Path(root).resolve(); seed_root=Path(seed_root).resolve()
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    require(not boot['reasons'],'inventory bootstrap '+str(boot['reasons']))
    prepared=prepare_native_source()
    projected=project_fixture_joystick(Path(prepared['source_path']).read_bytes())
    config=read_default_config(projected)
    extra={};missing=[]
    for name in REQUIRED_EXTRA:
        path=find_module_origin(name)
        if path is None or not path.is_relative_to(root.parent):
            missing.append(name);continue
        extra[name]=dict(path=str(path.relative_to(root.parent)),sha256=sha(path.read_bytes()))
    versions={}
    for name in ('numpy','optax','flax','dm-env','ml-collections','chex','etils'):
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:versions[name]=None
    floor=historical_seed_floor(git(root,'show',HISTORICAL_ROOT_HEAD+':G1_RESEARCH_RULES.md'),
                               git(root,'cat-file','blob',B5_SEED_SOURCE_BLOB),git(root,'cat-file','blob',MTR_SEED_SOURCE_BLOB))
    tracked={}
    for name,fields in TRACKED_SEED_FIELDS.items():
        path=root/name
        raw=file_bytes(path,16*1024*1024)
        normalized=extract_seed_manifest(raw,[[k] for k in fields])
        tracked[name]=dict(sha256=sha(raw),selectors=[[k] for k in fields],
                           count=len(json.loads(normalized)['seeds']))
    candidates=[];truncated=False
    scan=seed_root/'m463_runs'
    if scan.is_dir():
        for parent,dirs,files in os.walk(scan,followlinks=False):
            dirs[:]=sorted(k for k in dirs if not (Path(parent)/k).is_symlink())
            for name in sorted(files):
                if name.endswith('.json') and any(k in name.lower() for k in ('seed','manifest','registry','report','decision')):
                    p=Path(parent)/name
                    if p.is_symlink() or not p.is_file():continue
                    candidates.append(dict(path=str(p.relative_to(seed_root)),bytes=p.stat().st_size))
                    if len(candidates)>=4096:
                        truncated=True;break
            if truncated:break
    gpu=None;gpu_error=None
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total',
                       '--format=csv,noheader,nounits'],timeout=5,text=True).splitlines()
    except (OSError,subprocess.SubprocessError) as e:gpu_error=str(e)
    forbidden={'jax','jaxlib','mujoco','mujoco_playground','brax','optax','flax'}
    require(not any(k.split('.')[0] in forbidden for k in sys.modules),'inventory native import')
    return dict(status='LF0_HELD_TARGET_INVENTORY_ONLY',source_head=git(root,'rev-parse','HEAD').decode().strip(),
                source_tree=git(root,'rev-parse','HEAD^{tree}').decode().strip(),bootstrap=boot,
                source_inventory=prepared['inventory'],fixture_projection_sha256=sha(projected.encode()),
                config_sha256=config_digest(config),effective_config=config,extra_modules=extra,
                extra_modules_missing=missing,versions=versions,tracked_seed_sources=tracked,historical_seed_floor=floor,
                local_seed_root=str(seed_root),local_manifest_candidates=candidates,local_inventory_truncated=truncated,
                gpu_identity=gpu,gpu_identity_error=gpu_error,numerical_approved=False,
                runtime_authorized=False,optimizer_updates=0,committed_training_transitions=0)


def static_admission(root):
    """Final exact host-only admission after contract completion; not current GO."""
    import ast,unittest
    root=Path(root).resolve()
    require(git(root,'symbolic-ref','--short','HEAD').decode().strip()==BRANCH and
            not git(root,'status','--porcelain','--untracked-files=no'),'static clean branch')
    source_head=git(root,'rev-parse','HEAD').decode().strip()
    source_tree=git(root,'rev-parse','HEAD^{tree}').decode().strip()
    raw=git(root,'show','HEAD:'+CONTRACT)
    c=validate_contract(exact_json(raw))
    from .model_binding import collision_source_witness,solver_source_witness,spatial_force_source_witness
    print('LF0_COLLISION_SOURCE_RECEIPT '+canon(collision_source_witness(root,c)).decode(),flush=True)
    print('LF0_SOLVER_SOURCE_RECEIPT '+canon(solver_source_witness(root,c)).decode(),flush=True)
    print('LF0_SPATIAL_FORCE_SOURCE_RECEIPT '+canon(spatial_force_source_witness(root,c)).decode(),flush=True)
    inventory=target_inventory(root,bind_seed_root(root,c['seed_root']))
    require(not inventory['extra_modules_missing'] and inventory['extra_modules']==c['extra_modules']
            and inventory['config_sha256']==c['config_sha256']
            and inventory['fixture_projection_sha256']==c['projection_sha256'],'static target identity')
    from .source_projection import reset_extension_witness
    print('LF0_RESET_EXTENSION_RECEIPT '+canon(reset_extension_witness(c['projection_sha256'])).decode(),flush=True)
    seed=verify_seeds(root,c)
    print('LF0_HISTORICAL_SEED_RECEIPT '+canon(seed).decode(),flush=True)
    test_paths=sorted((root/'research'/'locomotion_foundation').glob('test_*.py'))
    expected=sum(sum(isinstance(n,ast.FunctionDef) and n.name.startswith('test_') for n in ast.walk(ast.parse(p.read_bytes()))) for p in test_paths)
    names=['research.locomotion_foundation.'+p.stem for p in test_paths]
    suite=unittest.defaultTestLoader.loadTestsFromNames(names)
    require(suite.countTestCases()==expected,'static test inventory')
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
    require(result.wasSuccessful() and result.testsRun==expected and not result.skipped
            and not result.expectedFailures and not result.unexpectedSuccesses,'static test result')
    # Emit after unittest completes so the exact 'test_ ... ok' log inventory stays intact.
    from .test_behavior_numerics import BehaviorR15Test
    reports=BehaviorR15Test.archive_reports
    require(set(reports)=={'N4','N5'} and all(r['pass'] is True and r['invalid_flat_ids']==[] for r in reports.values()),'R15 archived CPU regression receipt')
    print('LF0_R15_ARCHIVED_CPU_REPLAY '+canon(reports).decode(),flush=True)
    require(git(root,'rev-parse','HEAD').decode().strip()==source_head and not git(root,'status','--porcelain','--untracked-files=no'),'static source drift')
    print('LF0_STATIC_ADMISSION_PASS '+canon(dict(source_head=source_head,source_tree=source_tree,
          contract_sha256=sha(raw),focused_count=expected)).decode(),flush=True)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    if sys.argv[1:]==['supervise']:supervise(root)
    elif sys.argv[1:]==['worker']:worker(root)
    elif sys.argv[1:]==['reader']:reader(root)
    elif sys.argv[1:]==['gpu-uuid']:print(authorize(root)[1]['resources']['gpu_uuid'])
    elif sys.argv[1:]==['static']:static_admission(root)
    elif sys.argv[1:]==['seed-scope']:print(json.dumps(seed_scope_paths(root),indent=2))
    elif len(sys.argv)==3 and sys.argv[1]=='seed-scope':
        print(json.dumps(sorted(set(seed_scope_paths(root))|set(seed_scope_paths(bind_seed_root(root,sys.argv[2])))),indent=2))
    elif len(sys.argv)==3 and sys.argv[1]=='inventory':print(json.dumps(target_inventory(root,Path(sys.argv[2])),sort_keys=True,indent=2,allow_nan=False))
    else:raise SystemExit('LF0 HELD: exact authorized role required')
