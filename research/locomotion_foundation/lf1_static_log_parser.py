"""Strict unittest identity parser; no runtime or admission authority."""
import json
import re

HEADER=re.compile(r'^(test_\w+) \(([\w.]+)\)(.*)$')
DIAG='LF1_SEED_SCOPE_DELTA '
SCOPE_CASE='research.locomotion_foundation.test_lf1_seed_scope.LF1SeedScopeTest'
SCOPE_TESTS={'test_lf1_scope_collision_and_missing':1,'test_lf1_scope_exact_paths_and_bytes':2}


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
        elif case==SCOPE_CASE and name in SCOPE_TESTS and tail.startswith(' ... '+DIAG):
            records=[tail[len(' ... '+DIAG):]]
            while i<len(lines) and lines[i].startswith(DIAG):
                records.append(lines[i][len(DIAG):]);i+=1
            if len(records)!=SCOPE_TESTS[name] or i>=len(lines) or lines[i]!='ok':
                raise ValueError('static scope test completion')
            for raw in records:
                v=json.loads(raw)
                if type(v) is not dict or json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)!=raw or v.get('runtime_authorized') is not False:
                    raise ValueError('static scope diagnostic identity')
            i+=1
        else:raise ValueError('static test completion '+name)
        result.append((name,case))
    if len(result)!=len(set(result)):
        raise ValueError('static duplicate test identity')
    return result
