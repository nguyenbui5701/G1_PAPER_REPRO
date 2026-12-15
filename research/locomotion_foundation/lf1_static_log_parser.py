"""Strict unittest identity parser; no runtime or admission authority."""
import json
import re

HEADER=re.compile(r'^(test_\w+) \(([\w.]+)\)(.*)$')
DIAG='LF1_SEED_SCOPE_DELTA '
SCOPE_CASE='research.locomotion_foundation.test_lf1_seed_scope.LF1SeedScopeTest'
SCOPE_TESTS={'test_lf1_scope_collision_and_missing':1,'test_lf1_scope_exact_paths_and_bytes':2}
R3_CASE='research.locomotion_foundation.test_lf1_r4_r3_runtime_held.R3RuntimeHeldTest'
R3_SEED_TEST='test_existing_seed_bridge_binds_exact_historical_plan'
R3_BOOT_TEST='test_integrated_seed_callback_preserves_fresh_array_bootstrap'
R3_MOCK=('R3_REUSED_ROLE_PROJECTIONS {}','R3_ACCEPTED_BOUNDARY {}','R3_FINAL_HELD_HOST {}')
GEOMETRY='WP5_C2_GEOMETRY_PROFILE '
R2_DIAG='LF1_R2_AVAILABILITY '
POINT_TEST='test_wp2_pinned_solver_projection'
POINT_RECHECK=re.compile(r'WP5_SCAN_POINT_HOST_RECHECK_PASS step=([0-9])')
CANDIDATE_CASE='research.locomotion_foundation.test_lf1_r4_candidate.R4CandidateTest'


def _canonical_record(raw):
    v=json.loads(raw)
    if type(v) is not dict or json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)!=raw:
        raise ValueError('static diagnostic identity')
    return v


def _geometry_record(raw):
    v=_canonical_record(raw)
    if (set(v)!={'control','elapsed_ns','forward','min_forecast_gap','risk_lanes','shard'}
        or any(type(v[k]) is not int or v[k]<0 for k in ('control','elapsed_ns','forward'))
        or type(v['min_forecast_gap']) not in (float,int)
        or type(v['risk_lanes']) is not list
        or any(type(k) is not int or k<0 for k in v['risk_lanes'])
        or type(v['shard']) is not str or not re.fullmatch(r'[\w.-]+',v['shard'])):
        raise ValueError('static geometry diagnostic identity')


def _r2_record(raw):
    v=_canonical_record(raw)
    if (set(v)!={'disposition','historical_replay_verified','missing_members','original_manifest_verified',
                 'partial_zip_present','present_members','retry_allowed','runtime_authorized','surviving_outer_files','verified_metadata'}
        or v['disposition']!='R2_BINARY_UNAVAILABLE_RETAINED_METADATA_NO_HISTORICAL_REPLAY'
        or any(v[k] is not False for k in ('historical_replay_verified','retry_allowed','runtime_authorized'))
        or v['original_manifest_verified'] is not True or v['partial_zip_present'] is not False
        or any(type(v[k]) is not int or v[k]<0 for k in ('surviving_outer_files','verified_metadata'))):
        raise ValueError('static R2 diagnostic identity')
    for k in ('missing_members','present_members'):
        a=v[k]
        if type(a) is not list or any(type(x) is not str or not re.fullmatch(r'(?:slot|outer)/[\w./-]+',x) or '..' in x.split('/') for x in a) or a!=sorted(set(a)):
            raise ValueError('static R2 diagnostic inventory')
    if set(v['missing_members'])&set(v['present_members']) or len(v['missing_members'])+len(v['present_members'])!=59:
        raise ValueError('static R2 diagnostic inventory')


def passed_tests(text):
    """Parse all test headers, requiring explicit completion of each test."""
    if not isinstance(text,str) or '\r' in text:
        raise ValueError('static log encoding')
    lines=text.splitlines(); result=[]; i=0
    while i<len(lines):
        line=lines[i]; i+=1
        if not line.startswith('test_'):
            continue
        match=HEADER.fullmatch(line)
        if match is None:raise ValueError('static test header')
        name,case,tail=match.groups()
        if tail==' ... ok':pass
        elif tail=='' and i<len(lines) and not lines[i].startswith('test_') and lines[i].endswith(' ... ok'):
            i+=1
        elif case==CANDIDATE_CASE and tail.startswith(' ... '+GEOMETRY):
            _geometry_record(tail[len(' ... '+GEOMETRY):])
            point_steps=set()
            while i<len(lines):
                row=lines[i]
                if row.startswith(GEOMETRY):
                    _geometry_record(row[len(GEOMETRY):])
                elif name==POINT_TEST and (point:=POINT_RECHECK.fullmatch(row)) is not None:
                    step=int(point.group(1))
                    if step in point_steps:raise ValueError('static duplicate point recheck')
                    point_steps.add(step)
                else:break
                i+=1
            if i>=len(lines) or lines[i]!='ok':raise ValueError('static geometry test completion')
            i+=1
        elif ((case==SCOPE_CASE and name in SCOPE_TESTS) or
              (case==R3_CASE and name==R3_SEED_TEST)) and tail.startswith(' ... '+DIAG):
            records=[tail[len(' ... '+DIAG):]]
            while i<len(lines) and lines[i].startswith(DIAG):
                records.append(lines[i][len(DIAG):]);i+=1
            if case==R3_CASE and i<len(lines) and lines[i].startswith(R2_DIAG):
                _r2_record(lines[i][len(R2_DIAG):]);i+=1
            if len(records)!=(2 if case==R3_CASE else SCOPE_TESTS[name]) or i>=len(lines) or lines[i]!='ok':
                raise ValueError('static scope test completion')
            for raw in records:
                v=json.loads(raw)
                if type(v) is not dict or json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)!=raw or v.get('runtime_authorized') is not False:
                    raise ValueError('static scope diagnostic identity')
            i+=1
        elif case==R3_CASE and name==R3_BOOT_TEST and tail==' ... '+R3_MOCK[0]:
            expected=list(R3_MOCK)*8
            if lines[i:i+len(expected)]!=expected[1:]+['ok']:
                raise ValueError('static R3 mock completion')
            i+=len(expected)
        else:raise ValueError('static test completion '+name)
        result.append((name,case))
    if len(result)!=len(set(result)):
        raise ValueError('static duplicate test identity')
    return result
