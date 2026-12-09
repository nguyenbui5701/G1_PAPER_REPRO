"""Prospective supervisor inventory/STOP adjudication; no runtime entrypoint."""
import json
from pathlib import Path
try:
    from . import scphc_r4_snapshot as snapshot, scphc_r4_l1_repair as repair, scphc_r4_commit_edges as edges
except ImportError:
    import scphc_r4_snapshot as snapshot
    import scphc_r4_l1_repair as repair
    import scphc_r4_commit_edges as edges

CAP = 512 * repair.MIB
RESERVE = 16 * repair.MIB
TERMINAL_BOUND = 65536
BASE = frozenset(('attempt.json','admission.json','dispatch.sources.json','worker.started.json','dispatch.started.json',
                  'attempt_result.json','focused.log','producer.log','reader.log','report.json',
                  'm463_brax_ppo_instrumented.py','reader.decision.json'))


def req(ok, label):
    if not ok:
        raise ValueError('R4_INVENTORY_'+label)


def final_inventory(out, report, *, final_names, verify_prefix):
    """Before terminal receipt; never substitutes for full typed/frozen reader."""
    out=Path(out)
    req(out.is_dir() and not out.is_symlink(), 'DIRECTORY')
    req(len(final_names)==3 and len(set(final_names))==3 and all(Path(n).name==n for n in final_names), 'FINAL_NAMES')
    req(not set(final_names)&(BASE|{snapshot.POLICY,snapshot.MANIFEST}), 'NAME_ALIAS')
    expected=BASE|set(final_names)|{snapshot.POLICY,snapshot.MANIFEST}
    files=list(out.iterdir())
    req({p.name for p in files}==expected and all(p.is_file() and not p.is_symlink() for p in files), 'EXACT_FILES')
    req(sum(p.stat().st_size for p in files)+RESERVE+TERMINAL_BOUND<=CAP, 'TOTAL_CAP')
    raw=(out/'report.json').read_bytes(); report_sha=repair.digest(raw)
    req(json.loads(raw)==report and report['status']=='TECHNICAL_PASS', 'REPORT')
    link=verify_prefix(report,complete=True)
    edges.final_records(out,report,link,report_sha)
    req(set(report['artifacts'])==set(final_names), 'ARTIFACTS')
    for name in final_names:
        req(repair.digest((out/name).read_bytes())==report['artifacts'][name], 'FINAL_SHA')
    m=snapshot.read(out,report,lambda r:link)
    req(repair.digest((out/'report.json').read_bytes())==report_sha,'REPORT_CHANGED')
    return dict(files=sorted(expected),snapshot_sha256=m['policy_sha256'],report_sha256=report_sha,production_authorized=False,promotion_authorized=False)


def stop_disposition(report, *, publication_uncertain, verify_prefix):
    """Never manufacture a committed count from a file left by a failed publish."""
    req(type(publication_uncertain) is bool, 'UNCERTAINTY_TYPE')
    if publication_uncertain:
        return dict(status='STOP_PREFIX_QUARANTINED',credited_chunks=None,snapshot_credit=False,promotion_authorized=False)
    try:
        link=verify_prefix(report)
        n=edges.exact_prefix(report,link)
    except Exception:
        return dict(status='STOP_PREFIX_UNVERIFIED',credited_chunks=None,snapshot_credit=False,promotion_authorized=False)
    return dict(status='STOP_PREFIX_VERIFIED_RESEARCH_ONLY',credited_chunks=n,snapshot_credit=False,promotion_authorized=False)
