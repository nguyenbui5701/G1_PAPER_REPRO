"""Held exact duplicate diagnostics; no JAX import, dispatch or runtime authority."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

MAX_DETAILS = 32
MAX_REPORT = 256 * 1024


def array_witness(expected, actual):
    a, b = np.asarray(expected), np.asarray(actual)
    if a.dtype.hasobject or b.dtype.hasobject:
        raise ValueError('OBJECT_LEAF')
    meta = lambda x: dict(shape=list(x.shape), dtype=x.dtype.str,
                          sha256=sha256(x.tobytes()).hexdigest())
    out = dict(expected=meta(a), actual=meta(b))
    same_schema = a.shape == b.shape and a.dtype == b.dtype
    out['exact'] = bool(same_schema and a.tobytes() == b.tobytes())
    if same_schema and not out['exact'] and a.size:
        raw_a = np.frombuffer(a.tobytes(), dtype=np.uint8).reshape(a.size, a.dtype.itemsize)
        raw_b = np.frombuffer(b.tobytes(), dtype=np.uint8).reshape(b.size, b.dtype.itemsize)
        out['different_elements'] = int(np.any(raw_a != raw_b, axis=1).sum())
        if a.dtype.kind == 'f':
            finite = np.isfinite(a) & np.isfinite(b)
            out['nonfinite_pairs'] = int(a.size - finite.sum())
            if finite.any():
                with np.errstate(over='ignore', invalid='ignore'):
                    d = float(np.max(np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64))))
                out['max_abs_finite'] = d if np.isfinite(d) else None
    return out


def audit_duplicate(jax, gather, digest, event, after, row, side, capture, count, chain_fields):
    """Evaluate ALL original predicates without short-circuiting; no tolerance."""
    util = jax.tree_util
    expected, structure = util.tree_flatten_with_path(event['post'])
    stamp = digest(jax, event['post'])
    report = dict(expected_post_sha=stamp, lanes=[], exact=True)
    for i in range(count):
        actual_state = gather(jax, after, [i], count)
        actual, actual_structure = util.tree_flatten_with_path(actual_state)
        actual_sha = digest(jax, actual_state)
        lane = dict(index=i, actual_post_sha=actual_sha, state_digest_exact=actual_sha == stamp,
                    structure_exact=str(structure) == str(actual_structure), groups={}, details=[])
        left = {util.keystr(p): v for p, v in expected}
        right = {util.keystr(p): v for p, v in actual}
        lane['paths_exact'] = set(left) == set(right) and len(left) == len(expected) and len(right) == len(actual)
        def check(group, path, a, b):
            w = array_witness(a, b)
            stats = lane['groups'].setdefault(group, dict(checked=0, mismatched=0))
            stats['checked'] += 1
            if not w['exact']:
                stats['mismatched'] += 1
                if len(lane['details']) < MAX_DETAILS:
                    lane['details'].append(dict(group=group, path=path[:512], **w))
        for path in sorted(set(left) & set(right)):
            check('state', path, left[path], right[path])
        for k, v in row.items():
            check('row', k, event['row'][k], v[i:i+1])
        check('action', 'action', event['action'], capture['action'][i:i+1])
        for k in ('frames', 'delta', *chain_fields):
            check('side', k, event['side'][k], side[k][i:i+1])
        lane['exact'] = bool(lane['state_digest_exact'] and lane['structure_exact'] and lane['paths_exact']
                             and not any(v['mismatched'] for v in lane['groups'].values()))
        report['exact'] = report['exact'] and lane['exact']
        report['lanes'].append(lane)
    return report


def write_failure(path, report):
    """Exclusive bounded receipt; caller must still fail the original gate."""
    if report['exact']:
        raise ValueError('DUPLICATE_NOT_FAILED')
    raw = (json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if len(raw) > MAX_REPORT:
        raise ValueError('DUPLICATE_REPORT_CAP')
    with Path(path).open('xb') as f:
        f.write(raw)
    return sha256(raw).hexdigest()
