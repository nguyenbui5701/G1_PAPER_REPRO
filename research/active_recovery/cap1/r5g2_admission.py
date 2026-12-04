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


# R5G2-R3 diagnostic evidence; no runtime or marker authority.
R3_OUT = Path('m463_runs/m470_h4_m42_cap1_r5g2_r3')
R3_RELEASE = '9a914cb0444ea78b46d1560dad334add43021c06'
R3_SOURCE = '1c99124951f240544ce7abc64769a43ec609acc8'
R3_PINS = {
    '/attempt.json': 'a04014580cb559223e7e918cc670d87e3d1a6f497a2f9223fac5d97606ffede5',
    '/report.json': 'aadcf9272fa4b0b9f470e5550b1c41cefea96ad84310955220287b5af10879f5',
    '/actual_precheck.json': 'dcc419a6e136738e8523e15353a69e883039f7d61aa94a9b8f939635749119b1',
    '/diagnostic_raw_descriptor.json': '0f9fdc058d79ad70fe503a23d5644f533c3ee1c5a2d0c11c782d6d4cfc9b531f',
    '/cap1_experience_01.npz': 'c5efc47cc67e0338fe2f73cb4dd1dab29333b67221c58d0d209828fd1670af3e',
    '_outer.log': 'ae81077645db879b2ae3f2a890d54317d6b54bd023a1925094595968ce3b04ea',
    '_outer.receipt.json': 'b769c58235829669ee4a23de2e563189c83bf83da8db0c3027d2fa558253acfe',
}
R3_CHECKS = frozenset(('action_ok','census_ok','continuation_ok','epoch_ok',
    'experience_ok','flags_ok','identity_ok','increment_ok','lc_valid','online_ok',
    'protected_ok','rollout_ok','scale_ok','source_ok','wrapper_ok'))


def r3_check_pins(raw):
    require(type(raw) is dict and set(raw)==set(R3_PINS), 'R3_EVIDENCE_SET')
    for key,pin in R3_PINS.items():
        cap=48*1024**2 if key.endswith('.npz') else 256*1024
        require(type(raw[key]) is bytes and 0<len(raw[key])<=cap and sha(raw[key])==pin,
                'R3_PIN '+key)


def r3_review_bytes(raw):
    """Review pinned original bytes; independent V4 disk replay is separate."""
    r3_check_pins(raw)
    from . import r5g2_scan as scan
    from .checkpoint import PARENT_SHA
    report=json.loads(raw['/report.json'])
    attempt=json.loads(raw['/attempt.json'])
    witness=json.loads(raw['/actual_precheck.json'])
    desc=json.loads(raw['/diagnostic_raw_descriptor.json'])
    outer=json.loads(raw['_outer.receipt.json'])
    log=raw['_outer.log'].decode('utf8')
    auth=dict(id=scan.ID,source_head=R3_SOURCE,
        launcher_sha256='981120e75f3b1cfa4fff2a7fcb5203b796b9f7b669e3eb3937632b22cd28f2c7',
        parent_sha256=PARENT_SHA,output=str(R3_OUT),scope=scan.SCOPE,training_authorized=False)
    require(outer==dict(actual_precheck_sha256=R3_PINS['/actual_precheck.json'],
        attempt_sha256=R3_PINS['/attempt.json'],outer_log_sha256=R3_PINS['_outer.log'],
        outer_rc=0,promotion_authorized=False,release_head=R3_RELEASE,
        report_sha256=R3_PINS['/report.json'],status='CAPTURE_COMPLETE',stop_sha256=None,
        stored_log_bytes=len(raw['_outer.log']),tee_rc=0,training_authorized=False),'R3_OUTER')
    require(attempt['authorization']==report['authorization']==auth and
        all(x['release_head']==R3_RELEASE for x in (attempt,report,witness)) and
        report['scope']==scan.SCOPE and report['typed_parent_sha256']==PARENT_SHA and
        report['typed_parent_verified'] is True and report['constructor_calls']==report['abstract_reset_traces']==1,'R3_AUTH')
    require(all(x['attempt_sha256']==R3_PINS['/attempt.json'] for x in (report,witness,desc)) and
        report['actual_precheck_sha256']==R3_PINS['/actual_precheck.json'] and
        report['raw_descriptor_sha256']==R3_PINS['/diagnostic_raw_descriptor.json'] and
        report['raw']['sha256']==R3_PINS['/cap1_experience_01.npz'],'R3_LINKS')
    require(all(x['generated_sha256']==scan.GENERATED_SHA for x in (report,witness,desc)) and
        report['source_projection_sha256']==witness['source_projection_sha256']==desc['projection_sha256'] and
        report['precheck_sha256']==witness['precheck_sha256']==desc['precheck_sha256'],'R3_PROJECTIONS')
    require(report['status']=='GENERATED_COLLECTION_PASS' and
        report['generated_scan_executed'] is True and report['actual_transition_provenance_verified'] is True and
        report['physical_transitions']==desc['native_steps']==262144 and
        report['protected_rows']==witness['protected_rows']==245760 and
        report['learning_rows']==witness['learning_rows']==16384 and
        report['events']==dict(protected=343,learning=95) and
        witness['protected_events']==343 and witness['learning_events']==95,'R3_COLLECTION')
    require(set(witness['checks'])==R3_CHECKS and all(v is True for v in witness['checks'].values()) and
        witness['valid'] is True and witness['lc_bad_rows']==witness['replay_bad_rows']==0 and
        len(witness['details'])==181 and all(type(v) is int and v==0 for v in witness['details'].values()) and
        witness['counters']==dict(adam=3920,env_steps=25690112,epoch_started=1,head=0,
                                  head_adam=0,normalizer=426770432.0,rollouts=0),'R3_PRECHECK')
    require(all(report[k] is False for k in ('production_scan_executed',
        'production_native_scheduler_verified','production_peak_vram_verified',
        'training_authorized','promotion_authorized')) and
        all(x['training_authorized'] is False and x['production_committed_rollouts']==0
            for x in (report,witness,desc)) and
        report['production_optimizer_updates']==witness['optimizer_updates']==desc['optimizer_updates']==0,'R3_HOLD')
    require(report['raw']['diagnostic_only'] is True and report['raw']['online_raw'] is True and
        report['raw']['valid_rows']==witness['valid_rows']==desc['valid_rows']==3943 and
        report['raw']['online_rows']==report['raw']['dense_rows']==4096 and
        report['raw']['sparse_rows']==report['raw']['support_rows']==2130 and
        report['raw']['payload_bytes']==10525048,'R3_RAW')
    gpu=report['gpu']['sampled']
    require(gpu['total_mib']==12288 and gpu['peak_used_mib']==4823 and
        gpu['samples']==58 and gpu['sampler_errors']==[],'R3_GPU')
    for line in ('EXPECTED_HEAD='+R3_RELEASE,'Ran 12 tests','CAP1_R5G2_SCAN_BEGIN',
        'CAP1_R5G2_SCAN_SYNC_DONE','CAP1_R5G2_V4_READBACK_OK',
        'CAP1_R5G2_RESULT '+R3_PINS['/report.json'],'CAP1_R5G2_HOST_EXIT_OK'):
        require(log.count(line)==1,'R3_LOG '+line)
    require(log.count('overflow encountered in cast')==2,'R3_WARNINGS')
    return report


def read_r3_evidence(root):
    """Read-only original-byte admission plus existing independent V4 reader."""
    from . import r5g2_scan as scan
    out=Path(root).resolve()/R3_OUT
    raw={}
    for suffix in R3_PINS:
        p=Path(str(out)+suffix)
        cap=48*1024**2 if suffix.endswith('.npz') else 256*1024
        require(p.is_file() and not p.is_symlink() and p.resolve()==p and
                0<p.stat().st_size<=cap,'R3_FILE '+suffix)
        raw[suffix]=p.read_bytes()
    stop=out/'stop.json'
    require(not stop.exists() and not stop.is_symlink(),'R3_STOP_PRESENT')
    report=r3_review_bytes(raw)
    replay=scan.read_diagnostic(out,R3_PINS['/diagnostic_raw_descriptor.json'])
    require(replay==report['raw'],'R3_INDEPENDENT_REPLAY')
    require(all(sha(Path(str(out)+k).read_bytes())==v for k,v in R3_PINS.items()),'R3_REHASH')
    return dict(status='GENERATED_COLLECTION_ACCEPTED',pins=dict(R3_PINS),
        actual_transition_provenance_verified=True,physical_transitions=262144,
        valid_rows=3943,sparse_rows=2130,diagnostic_peak_mib=4823,
        generated_sha256=report['generated_sha256'],
        static_collection=report['source']['static_collection'],
        unresolved_overflow_warnings=2,production_scan_executed=False,
        production_native_scheduler_verified=False,production_peak_vram_verified=False,
        production_committed_rollouts=0,production_optimizer_updates=0,
        training_authorized=False,promotion_authorized=False)
