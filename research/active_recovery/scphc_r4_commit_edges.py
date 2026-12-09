"""HELD evidence admission: bind receipt count to operational commit edges.

These checks supplement, never replace, the independent legacy reader.
No native, calibration, fit, retry, or promotion authority.
"""
import hashlib
import json
from pathlib import Path

CAP = {'training': 29884416, 'optimizer': 4560, 'evaluation': 12000,
       'train_reset_lanes': 65536, 'eval_reset_lanes': 12}


def require(ok, reason):
    if not ok:
        raise ValueError('R4_COMMIT_EDGE_' + reason)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def exact_prefix(report, link, *, minimum=0, maximum=24):
    """A report may contain a durable provisional receipt one ahead of audit.
    Such a prefix is NOT a committed snapshot or terminal prefix.
    """
    host = report['r4_records']
    learning = report['r4_learning_records']
    ops = report['operational_rows']
    n = len(host)
    require(type(host) is list and type(learning) is list and type(ops) is list,
            'SCHEMA')
    require(minimum <= n <= maximum and n == len(learning), 'COUNT')
    counts = (link['receipt_count'], link['audited_chunks'],
              link['learning']['receipt_count'])
    require(all(type(x) is int and x == n for x in counts), 'AUDITED_COUNT')
    require(sum(x['event'] == 'chunk_ledger' for x in ops) == n, 'OP_COUNT')
    if n:
        require(host[-1]['index'] == learning[-1]['index'] == n and
                host[-1]['sha256'] == link['receipt_sha256'] and
                learning[-1]['sha256'] == link['learning']['last_sha256'],
                'TIP_HASH')
    else:
        require(link['receipt_sha256'] is None and link['learning']['last_sha256'] is None,
                'EMPTY_TIP')
    require(link['production_authorized'] is False and
            link['promotion_authorized'] is False and
            link['learning']['production_authorized'] is False,
            'AUTHORITY')
    return n


def checkpoint_edge(report, step):
    ops = report['operational_rows']
    ends = [j for j, row in enumerate(ops)
            if row['event'] == 'eval_after' and row.get('step') == step]
    checkpoints = [j for j, row in enumerate(ops)
                   if row['event'] == 'checkpoint' and row.get('step') == step]
    require(len(ends) == 1 and checkpoints == [ends[0] + 1], 'CHECKPOINT_ADJACENCY')
    require(ops[checkpoints[0]] == dict(event='checkpoint', step=step, saved=False) and
            ops[checkpoints[0]]['saved'] is False,
            'CHECKPOINT_RECORD')
    require(ops[ends[0]]['finite'] is True and
            sum(x['event'] == 'chunk_ledger' for x in ops[:ends[0]+1]) == 12,
            'CHECKPOINT_PREFIX')


def read_json_bounded(path, cap=65536):
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= cap,
            'RECORD_FILE')
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, 'DUPLICATE_KEY')
            out[k] = v
        return out
    def reject(value):
        raise ValueError('R4_COMMIT_EDGE_NONFINITE_JSON')
    raw = p.read_bytes()
    require(0 < len(raw) <= cap, 'RECORD_SIZE')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def final_records(out, report, link, report_sha):
    """Bind independent decision and producer completion to exact final report."""
    out = Path(out)
    exact_prefix(report, link, minimum=24, maximum=24)
    require(report['status'] == 'TECHNICAL_PASS' and
            report['promotion_authorized'] is False and
            report['spec']['budget'] == CAP and report['budget']['complete'] is True and
            report['budget']['attempted'] == report['budget']['recorded'] == CAP,
            'FINAL_BUDGET')
    producer = read_json_bounded(out/'attempt_result.json')
    require(type(producer.get('producer_rc')) is int and
            producer == dict(status='PRODUCER_COMPLETE', authorization=report['authorization'],
                            producer_rc=0, report_sha256=report_sha), 'PRODUCER_RESULT')
    decision = read_json_bounded(out/'reader.decision.json')
    expected = dict(status='CONTROLLED_PPO_EVIDENCE_REPLAYED', report_sha256=report_sha,
                    learning_sha256=link['learning']['last_sha256'],
                    exposure=report['clear_exposure']['combined'], mastery=None,
                    promotion_authorized=False)
    require(decision == expected and decision['promotion_authorized'] is False,
            'READER_DECISION')
    return dict(report_sha256=report_sha, learning_sha256=expected['learning_sha256'],
                promotion_authorized=False)
