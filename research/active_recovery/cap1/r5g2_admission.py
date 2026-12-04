"""Held R5G.2 admission: no runtime or marker authority."""
import hashlib
import json
from pathlib import Path

OUT = Path('m463_runs/m470_h4_m42_cap1_r5g1')
SOURCE = 'dc435293fe4f64afc2a0bcc1fd0a0e181c263075'
RELEASE = '549d23761f17d53fa0bd2528ee638d788e6aa765'
PINS = {
    '/attempt.json': '947f0ef6fa279fc44175db28dead5514882862fa1fc7dacdbddb3896c707bc56',
    '/report.json': '1395b7858b3e39824639434143e0fc3c1c3ac3a1a4664f4ca3f6dedf4898aaa1',
    '_outer.log': 'adc5e8a20b4baeb6fbd465020f34b3e52a88e685bed5a0168cd2627639cefd11',
    '_outer.receipt.json': '6fefe4666a9a883fd4d63f4bf21dceba6b2333daa1d1a777cd64a967a679c302',
}
COUNTS = dict(boundary=8198, done=7, learning_boundary=512, learning_events=96,
              learning_repeat=0, learning_rows=16384, protected_events=344,
              protected_repeat=1, protected_rows=245760, truncation=0)


def require(ok, label):
    if not ok:
        raise RuntimeError('CAP1_R5G2_' + label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def review_bytes(raw):
    require(type(raw) is dict and set(raw) == set(PINS), 'EVIDENCE_SET')
    for key, pin in PINS.items():
        require(type(raw[key]) is bytes and 0 < len(raw[key]) <= 256 * 1024
                and sha(raw[key]) == pin, 'PIN ' + key)
    from .production import r5g1_replay, r5g1_scope, R5F_R2E_FLAG
    from .checkpoint import PARENT_SHA
    report = json.loads(raw['/report.json'])
    attempt = json.loads(raw['/attempt.json'])
    receipt = json.loads(raw['_outer.receipt.json'])
    log = raw['_outer.log'].decode('utf8')
    auth = dict(id='H4-M42-CAP1-R5G1', source_head=SOURCE,
        launcher_sha256='c3b9ad8ce35997c2911c658a03b82ab15572616f3a3d53a1116f69da63e8c48c',
        parent_sha256=PARENT_SHA, output=str(OUT), scope=r5g1_scope(), training_authorized=False)
    require(receipt == dict(attempt_sha256=PINS['/attempt.json'], outer_log_sha256=PINS['_outer.log'],
        outer_rc=0, promotion_authorized=False, release_head=RELEASE, report_sha256=PINS['/report.json'],
        status='CAPTURE_COMPLETE', stop_sha256=None, stored_log_bytes=len(raw['_outer.log']),
        tee_rc=0, training_authorized=False), 'RECEIPT')
    require(attempt['authorization'] == report['authorization'] == auth and
        attempt['release_head'] == report['release_head'] == RELEASE and
        report['scope'] == r5g1_scope() and report['attempt_sha256'] == PINS['/attempt.json'], 'AUTH')
    require(report['status'] == 'FULL_SHAPE_SCHEDULER_PASS' and report['full_shape_scheduler_verified'] is True
        and report['typed_parent_verified'] is True and report['typed_parent_sha256'] == PARENT_SHA
        and report['constructor_calls'] == report['abstract_reset_traces'] == 1
        and report['compared_leaves'] == 522 and report['paired_native_steps'] == 524288
        and report['xla_flags'] == R5F_R2E_FLAG and report['diagnostic_policy'] == 'M30 deterministic', 'REPORT')
    for key in ('production_native_scheduler_verified', 'production_peak_vram_verified',
                'production_scan_executed', 'training_authorized', 'promotion_authorized', 'reduced_lane_diagnostic'):
        require(report[key] is False, 'HOLD ' + key)
    counts, status = r5g1_replay(report['trace'])
    require(status == report['status'] and counts == report['counts'] == COUNTS, 'REPLAY')
    ticks = [x for x in log.splitlines() if x.startswith('CAP1_R5G1_TICK_EXACT ')]
    require(ticks == ['CAP1_R5G1_TICK_EXACT ' + str(i) for i in range(1, 33)]
        and 'EXPECTED_HEAD=' + RELEASE in log and 'Ran 7 tests' in log
        and 'CAP1_R5F_RESULT ' + PINS['/report.json'] in log
        and log.count('CAP1_R5F_HOST_EXIT_OK') == 1, 'LOG')
    gpu = report['gpu']['sampled']
    require(gpu['total_mib'] == 12288 and gpu['peak_used_mib'] == 4833
        and gpu['samples'] == 108 and gpu['sampler_errors'] == [], 'GPU')
    require(log.count('overflow encountered in cast') == 5, 'WARNINGS')
    return dict(status='FULL_SHAPE_SCHEDULER_ACCEPTED', pins=dict(PINS), counts=counts,
        diagnostic_peak_mib=4833, unresolved_overflow_warnings=5,
        production_native_scheduler_verified=False, production_peak_vram_verified=False,
        production_scan_executed=False, training_authorized=False, promotion_authorized=False)


def read_evidence(root):
    root = Path(root).resolve()
    raw = {}
    for suffix in PINS:
        p = Path(str(root / OUT) + suffix)
        require(p.is_file() and not p.is_symlink() and p.resolve() == p
                and 0 < p.stat().st_size <= 256 * 1024, 'FILE ' + suffix)
        raw[suffix] = p.read_bytes()
    stop = root / OUT / 'stop.json'
    require(not stop.exists() and not stop.is_symlink(), 'STOP_PRESENT')
    return review_bytes(raw)


def prepare_generated(root):
    """Pure generation from pinned inputs; does not execute the generated scan."""
    from . import production
    import m463_push_ppo_train as t
    require(production.PRODUCTION_RELEASE_READY is False and t.ssrpc_static_no_native(), 'HELD')
    accepted = read_evidence(root)
    prior = production.r5g_r4_evidence(root)
    generated, _ = production.production_generated_source(production.production_dependency_source(root))
    compile(generated, '<CAP1 R5G2 held generated>', 'exec')
    require(t.ssrpc_static_no_native() and production.PRODUCTION_RELEASE_READY is False, 'FINAL_HOLD')
    return dict(status='CAP1_R5G2_GENERATED_SOURCE_PREPARED_ONLY', r5g1=accepted, prior_r4=prior,
        generated_sha256=sha(generated.encode('utf8')), native_execution=False,
        training_authorized=False, promotion_authorized=False)
