"""Prospective supervisor inventory/STOP adjudication; no runtime entrypoint."""
import json
from pathlib import Path
try:
    from . import scphc_r4_snapshot as snapshot, scphc_r4_l1_repair as repair
except ImportError:
    import scphc_r4_snapshot as snapshot
    import scphc_r4_l1_repair as repair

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
    req(json.loads((out/'report.json').read_bytes())==report and report['status']=='TECHNICAL_PASS', 'REPORT')
    link=verify_prefix(report,complete=True)
    req(link['receipt_count']==link['audited_chunks']==link['learning']['receipt_count']==24, 'COMPLETE_PREFIX')
    req(set(report['artifacts'])==set(final_names), 'ARTIFACTS')
    for name in final_names:
        req(repair.digest((out/name).read_bytes())==report['artifacts'][name], 'FINAL_SHA')
    m=snapshot.read(out,report,lambda r:link)
    return dict(files=sorted(expected),snapshot_sha256=m['policy_sha256'],report_sha256=repair.digest((out/'report.json').read_bytes()),production_authorized=False,promotion_authorized=False)


def stop_disposition(report, *, publication_uncertain, verify_prefix):
    """Never manufacture a committed count from a file left by a failed publish."""
    req(type(publication_uncertain) is bool, 'UNCERTAINTY_TYPE')
    if publication_uncertain:
        return dict(status='STOP_PREFIX_QUARANTINED',credited_chunks=None,snapshot_credit=False,promotion_authorized=False)
    try:
        link=verify_prefix(report)
        n=link['receipt_count']
        req(type(n) is int and 0<=n<=24 and n==link['audited_chunks']==link['learning']['receipt_count'], 'AUDITED_PREFIX')
    except Exception:
        return dict(status='STOP_PREFIX_UNVERIFIED',credited_chunks=None,snapshot_credit=False,promotion_authorized=False)
    return dict(status='STOP_PREFIX_VERIFIED_RESEARCH_ONLY',credited_chunks=n,snapshot_credit=False,promotion_authorized=False)
