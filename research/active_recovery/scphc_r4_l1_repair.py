"""Source-only R4-L1 repair. Never authorizes native execution or resume."""
import hashlib
import json
import os
import warnings
import traceback
from pathlib import Path
from contextlib import contextmanager

MIB = 2**20
HOLD = "    raise RuntimeError('SCPHC_R4_L1_WORKER_EXECUTION_HELD')\n"
PERSIST = "        h4x_write_json(out/'report.json',r)\n"
REPLACEMENT = "        r4_l1_repair_write_report(out/'report.json',r,storage_guard=h4x_storage)\n"


def require(ok, why):
    if not ok:
        raise ValueError('R4L1_REPAIR_' + why)


def compact(value):
    return (json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path, raw, *, storage_guard, kind='other', replace=False):
    p = Path(path)
    require(p.parent.is_dir() and not p.parent.is_symlink() and not p.is_symlink(), 'PATH')
    require(not p.exists() or (replace and p.is_file()), 'EXISTS')
    tmp = p.with_name(p.name + '.tmp')
    require(not tmp.exists() and not tmp.is_symlink(), 'TEMP_EXISTS')
    # Charge old + new file, not merely the eventual steady-state footprint.
    storage_guard(p.parent, len(raw), kind=kind)
    owned = False
    try:
        with tmp.open('xb') as f:
            owned = True
            require(f.write(raw) == len(raw), 'SHORT_WRITE')
            f.flush(); os.fsync(f.fileno())
        require(tmp.read_bytes() == raw, 'TEMP_READBACK')
        if replace:
            os.replace(tmp, p)
        else:
            # Atomic no-overwrite publication on the same filesystem.
            os.link(tmp, p); tmp.unlink()
        owned = False
        sync_dir(p.parent)
        require(p.read_bytes() == raw, 'FINAL_READBACK')
        return digest(raw)
    finally:
        if owned:
            tmp.unlink(missing_ok=True)


def write_report(path, report, *, storage_guard):
    require(Path(path).name == 'report.json', 'REPORT_NAME')
    raw = compact(report)
    require(json.loads(raw) == report, 'ROUNDTRIP')
    return write_atomic(path, raw, storage_guard=storage_guard, replace=True)


def project_held_worker(source):
    """Exactly one edit to already-HELD worker; no execution authority."""
    require(source.count(HOLD) == source.count(PERSIST) == 1 and REPLACEMENT not in source, 'SOURCE_ANCHOR')
    new = source.replace(PERSIST, REPLACEMENT, 1)
    require(new.count(HOLD) == 1 and new.replace(REPLACEMENT, PERSIST, 1) == source, 'SOURCE_REVERSIBILITY')
    compile(new, '<R4-L1 repair held worker>', 'exec')
    return new


def capacity_projection(report, other_bytes, *, additional_receipt_bound, writes_remaining):
    """Conservative planning bound; not a native resource certification."""
    require(all(type(x) is int and x >= 0 for x in (other_bytes, additional_receipt_bound, writes_remaining)), 'CAPACITY_INPUT')
    final = len(compact(report)) + additional_receipt_bound * writes_remaining
    peak = 2 * final + other_bytes + 16*MIB
    return dict(projected_report_bytes=final, projected_other_peak_bytes=peak,
                other_cap_bytes=128*MIB, fits_other_cap=peak<=128*MIB, production_authorized=False)


def research_policy_manifest(*, epoch, report_sha256, host_sha256, learning_sha256, policy_sha256):
    # One retained intermediate policy, never fullstate/resume authority.
    require(epoch == 3, 'SNAPSHOT_EPOCH')
    for h in (report_sha256, host_sha256, learning_sha256, policy_sha256):
        require(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h), 'SNAPSHOT_SHA')
    return dict(epoch=epoch, committed_chunks=12, recorded_training=14942208,
                recorded_optimizer=2280, report_sha256=report_sha256, host_sha256=host_sha256,
                learning_sha256=learning_sha256, policy_sha256=policy_sha256,
                research_only=True, resume_authorized=False, promotion_authorized=False,
                scientific_evaluation_authorized=False)


@contextmanager
def overflow_trace_guard(emit):
    """Prospective scoped fail-closed warning capture; no global filter suppression.
    Must be bound before target imports only in a separately approved route.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'overflow encountered in cast', category=RuntimeWarning)
        try:
            yield
        except RuntimeWarning as exc:
            emit(dict(status='STOP_OVERFLOW_CAST', warning=str(exc), traceback=traceback.format_exc(),
                      promotion_authorized=False))
            raise


def held_repaired_namespace(root, joystick_source, *, learning_module=None):
    """Bind compact persistence into private source-only L1 namespace.
    Do not use with live_worker: legacy one-use marker remains consumed.
    """
    if learning_module is None:
        from . import scphc_r4_learning as learning_module
    ns, sources = learning_module.held_controlled_namespace(root, joystick_source)
    sources = dict(sources)
    source = project_held_worker(sources['ptr_clear_lat_worker'])
    ns['r4_l1_repair_write_report'] = write_report
    exec(compile(source, '<R4-L1 repair held worker>', 'exec'), ns)
    require(ns['ptr_clear_lat_worker'].__globals__ is ns, 'NAMESPACE')
    sources['ptr_clear_lat_worker'] = source
    return ns, sources
