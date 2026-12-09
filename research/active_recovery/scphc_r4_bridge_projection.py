"""Exact source-only pure lateral Right bridge projection. Never imports native modules."""
import hashlib
from pathlib import Path

PINS = {
    'scphc_r4_treatment.py': 'b4aae0741c59d61270150e1bc0e804252a35d64b',
    'scphc_r4_variant.py': '6b6cad66dcb0ade2673cc69e874fe453dbd35451',
    'scphc_r4_learning.py': 'ebc01885c1194d82b01d39099be7caf6718f8e74',
    'scphc_r4b73.py': '8c88120a87d121a1223199578011889ec7eeaa7a',
    'scphc_r4q_r3_qualification.py': 'd4595f7797cba773ba5cd1f90a19abc28bbc2174',
    'scphc_r4_qualification.py': '153047f5045dbcae674e537759c50aa8f4bf07e1',
}
EDITS = {
    'scphc_r4_treatment.py': (
        ('RIGHT_MID', 'RIGHT_EASY', 14),
        ('RIGHT_EASY = 0, 12, 13, 14', 'RIGHT_EASY = 0, 12, 13, 15', 1),
        ('BRIDGES = ((0., .175, 0.), (0., .2625, 0.), (.15, -.275, 0.))', 'BRIDGES = ((0., .175, 0.), (0., .2625, 0.), (.15, -.275, 0.), (0., -.175, 0.))', 1),
        ('xp.clip(ids-LEFT_EASY,0,2)', 'xp.clip(ids-LEFT_EASY,0,3)', 1),
        ('xp.clip(variant-LEFT_EASY,0,2)', 'xp.clip(variant-LEFT_EASY,0,3)', 1),
        ('xp.clip(motion-LEFT_EASY,0,2)', 'xp.clip(motion-LEFT_EASY,0,3)', 1),
        ('BRIDGES[2]', 'BRIDGES[3]', 1),
        ('target=xp.where(variant==RIGHT_EASY,xp.float32(.275),xp.float32(.175))', 'target=xp.full(variant.shape,xp.float32(.175),dtype=xp.float32)', 1),
        ('kind=2,motion=14,side=6', 'kind=2,motion=15,side=6', 1),
    ),
    'scphc_r4_variant.py': (
        ('(0,12,14)', '(0,12,15)', 3), ('(3,7,14)', '(3,7,15)', 1),
        ('(ids==14)', '(ids==15)', 1),
        ('ACTUAL_MOTIONS=tuple(range(13))+(14,)', 'ACTUAL_MOTIONS=tuple(range(13))+(15,)', 1),
    ),
    'scphc_r4_learning.py': (
        ('(3, 7, 14)', '(3, 7, 15)', 1), ('(.15,-.275,0.)', '(0.,-.175,0.)', 1),
        ('WINDOW_TARGETS = (.35, .175, -.35, -.275)', 'WINDOW_TARGETS = (.35, .175, -.35, -.175)', 1),
    ),
    'scphc_r4b73.py': (
        ("('RIGHT_MID', 3, 7, (.15, -.275, 0.))", "('RIGHT_EASY', 3, 7, (0., -.175, 0.))", 1),
        ("else 'RIGHT_MID'", "else 'RIGHT_EASY'", 1),
    ),
    'scphc_r4q_r3_qualification.py': (
        ('(right&(v==14))', '(right&(v==15))', 1), ('np.where(v==14,.15,0)', 'np.zeros(n)', 1),
        ('np.where(v==14,-.275', 'np.where(v==15,-.175', 1), ('-.275 if v==14', '-.175 if v==15', 1),
    ),
    'scphc_r4_qualification.py': (
        ('(right&(v==14))', '(right&(v==15))', 1), ('np.where(v==14,.15,0)', 'np.zeros(n)', 1),
        ('np.where(v==14,-.275', 'np.where(v==15,-.175', 1), ('-.275 if v==14', '-.175 if v==15', 1),
    ),
}


def require(ok, code):
    if not ok:
        raise ValueError('R4_BRIDGE_PROJECTION_' + code)


def git_blob(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode('ascii') + b'\0' + raw).hexdigest()


def checked_edit(source, old, new, count):
    require(old != new and source.count(old) == count, 'ANCHOR')
    parts = source.split(old)
    offsets = []
    cursor = 0
    for part in parts[:-1]:
        cursor += len(part)
        offsets.append(cursor)
        cursor += len(new)
    result = new.join(parts)
    reverse = result
    for pos in reversed(offsets):
        require(reverse[pos:pos+len(new)] == new, 'REVERSE_ANCHOR')
        reverse = reverse[:pos] + old + reverse[pos+len(new):]
    require(reverse == source, 'REVERSE')
    return result


def project_sources(raw_by_name):
    """Compile-only source bundle. No sys.modules rebinding or execution."""
    require(set(raw_by_name) == set(PINS), 'INVENTORY')
    result = {}
    for name, expected in PINS.items():
        raw = raw_by_name[name]
        require(isinstance(raw, bytes) and git_blob(raw) == expected, 'PIN_' + name)
        source = raw.decode('utf-8')
        for old, new, count in EDITS[name]:
            source = checked_edit(source, old, new, count)
        compile(source, '<R4 bridge HELD ' + name + '>', 'exec')
        result[name] = source
    return result


def read_pinned_sources(root):
    base = Path(root) / 'research' / 'active_recovery'
    paths = {name: base / name for name in PINS}
    require(all(p.is_file() and not p.is_symlink() for p in paths.values()), 'SOURCE_PATH')
    return project_sources({name: p.read_bytes() for name, p in paths.items()})


def bridge_witness(profile, motion, level, variant, native, actor, critic):
    """Independent scalar witness for a LIVE bridge; original rows handled elsewhere."""
    require(all(type(v) is int for v in (profile, motion, level, variant)), 'IDENTITY_TYPE')
    require(0 <= level < 4 and (profile, motion, variant) in ((2, 5, 12), (3, 7, 15)), 'IDENTITY')
    import struct
    f32 = lambda v: struct.unpack('f', struct.pack('f', v))[0]
    expected = tuple(map(f32, (0., .175 if variant == 12 else -.175, 0.)))
    require(all(isinstance(x, (tuple, list)) and len(x) == 3 and tuple(x) == expected for x in (native, actor, critic)), 'COMMAND')
    return dict(variant=variant, command=expected, original_dose_credit=0, mastery=None, production_authorized=False)


def readiness():
    return dict(status='BRIDGE_SOURCE_PROJECTION_HELD', old_right_id=14, new_right_id=15,
                historical_command=(.15,-.275,0.), prospective_command=(0.,-.175,0.), quota_denominator=8,
                imports_rebound=False, native_binding_verified=False, production_authorized=False)
