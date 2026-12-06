"""V1-Hard30M: isolated held scheduler and continuation contract.
No production dispatch, native imports, or changes to historical V1.
"""
import ast
import hashlib
import json
from pathlib import Path

BASE = 'f177ae6d382ba45db0b29bdb624e592359551cad'
OUT = 'm463_runs/m470_h4_iarl_v1_hard30m'
PARENT = 'm463_runs/m470_h4_m37_iarl_v1_r2'
FULL = 'm470_fullstate_step_035651584.msgpack'
MANIFEST = 'm470_fullstate_step_035651584.json'
POLICY = 'm463_easy_repeat_support_longtrain_step_035651584.msgpack'
PINS = {
    FULL: 'e1d50ae82a1ace09ebc4c14767b51eae0adb7ff996e49050b23840d1fb54c7b7',
    MANIFEST: '6551da8a0667570cca7f78bfa7312fdb78c4ab4bb48a4260beea08573f6f5f46',
    POLICY: '1a24ea02572b57e61f809bb035ca84f7e4e8f45714dc34708ade80c54df61c66',
    'report.json': '04077ab7a1aaf0c29bad2e6c250aeda8e3c0975bbfcace458f788c96c1107d5e',
    'supervisor.terminal.json': '528019b02197cf9981078c7eff17de22e695f8d6992293197b9d15a97dd7dd0d',
    'attempt.json': '78d039f9128abf77b674a2c6948ed55d80e0e194827ee1bccfa60b2ed81f3618',
    'attempt_result.json': '938ea27da478d6a0bd5c3466361a0f78f202cb12c8c2b9e23f884bcc01e71f32',
    'dispatch.started.json': 'ca018b7f1dd2d12ecd79e77ace6b10fe95f79569a33ece7525ad92e984d0b64e',
    'm463_brax_ppo_instrumented.py': '20ff6283d8f898284db4fe5d69aaf065648a235da45ddf4d37a1bcfb0e7c4da0',
    'worker.log': '23c7537bfbd4bc76eb3e3b98a05d67401819508cf41abc208b8b9f291c871094',
    'worker.started.json': '42c878f445c85de2bd5667f28a0b60bb5e52eb834467ad45dae0bfa6143d8b39',
}
OUTER = {'_outer.log': '52a260612d201570354b6b6888c9d85b0309d52e4269d3d03884d9a91e5d2ed3',
         '_outer.receipt.json': 'fe61e9923e5a7322db094626d773fdadbd316e2690c03d0617c18f8d2ed155c5'}
SOURCE_BLOBS = {'m463_coverage_env.py': 'fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b',
                'research/active_recovery/env.py': '6bcae8e126cad624e890e646e52decbdd10a6ecc',
                'research/active_recovery/reward.py': 'c447a4026c4d93eeab42a22333962d6795c6ee65',
                'research/active_recovery/config.py': 'd920b6faf451f53644afccd700c0309460b53e0f',
                'research/active_recovery/stability.py': '6407c0e7261362f760d2ffe0e2d7bebeb3b2a18e',
                'research/active_recovery/stepping.py': '3765ace50f10fd88bf1708524b7eca646ab1c24b',
                'research/active_recovery/state.py': '914773fae5b9801bc9627e26f8074e902b4385cf'}
ROLLOUTS = (5, 5, 5, 4) * 6
INITIAL = dict(steps=35651584, adam=5440, normalizer=436731904)
FIELD = 'hard30_stratum'


def require(ok, label):
    if not ok:
        raise RuntimeError('HARD30_' + label)


def counters(chunks):
    require(type(chunks) is int and 0 <= chunks <= len(ROLLOUTS), 'CHUNKS')
    n = sum(ROLLOUTS[:chunks])
    return dict(steps=INITIAL['steps'] + n * 262144,
                adam=INITIAL['adam'] + n * 40,
                normalizer=INITIAL['normalizer'] + n * 262144)


def contract():
    return dict(parent=PARENT, parent_sha256=PINS[FULL], output=OUT,
                seed=1, shape=(8192, 32), rollouts=ROLLOUTS,
                training=29884416, optimizer=4560, initial=dict(INITIAL), final=counters(24),
                nominal=.20, ordinary=.48, hard=.32, hard_given_push=.40,
                hard_first_ticks=(240, 300), first_mag=(.45, .60), repeat_mag=(.35, .60),
                repeat_gap=(15, 30), hard_directions=(2, 3), max_pushes=2,
                runtime_authorized=False, promotion_authorized=False)


def stratum(xp, boundary, disabled, old, draw):
    """Existing nominal draw is unchanged; independent hard draw on push lanes."""
    selected = xp.where(disabled, 0, xp.where(draw < .40, 2, 1))
    return xp.where(boundary, selected, old).astype(xp.int32)


def schedule(xp, group, boundary, next_step, direction, late, lateral):
    change = (group == 2) & boundary
    return xp.where(change, late, next_step), xp.where(change, lateral, direction)


def magnitude(xp, group, count, ordinary, hard_first, hard_repeat):
    # Float32 exclusive upper bound; never alter the ordinary draw.
    upper = xp.nextafter(xp.asarray(.60,xp.float32),xp.asarray(0.,xp.float32))
    selected = xp.minimum(xp.where(count == 0, hard_first, hard_repeat),upper).astype(xp.float32)
    return xp.where(group == 2, selected, ordinary)


def repeat_allowed(xp, group, ordinary):
    return xp.where(group == 2, True, ordinary)


def pin(path, expected):
    require(path.is_file() and not path.is_symlink(), 'PATH ' + str(path))
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, 'SHA ' + str(path))
    return raw


def parent_evidence(root):
    """Byte and reset-edge admission only; typed restoration is a later gate."""
    p = Path(root) / PARENT
    require(p.is_dir() and not p.is_symlink() and not p.parent.is_symlink(), 'PARENT_PATH')
    require({x.name for x in p.iterdir()} == set(PINS), 'PARENT_INVENTORY')
    raw = {k: pin(p / k, v) for k, v in PINS.items()}
    outer = {k: pin(Path(str(p) + k), v) for k, v in OUTER.items()}
    r = json.loads(raw['report.json']); t = json.loads(raw['supervisor.terminal.json'])
    a = r['authorization']; o = json.loads(outer['_outer.receipt.json'])
    require(a['id'] == 'H4-M37-IARL-V1-R2' and a['output'] == PARENT, 'PARENT_ID')
    require(t['status'] == 'COMPLETE' and t['authorization'] == a and
            t['report_sha256'] == PINS['report.json'] and t['producer_rc'] == t['reader_rc'] == 0, 'PARENT_TERMINAL')
    require(o['status'] == 'CAPTURE_COMPLETE' and o['outer_rc'] == o['tee_rc'] == 0 and
            o['outer_log_sha256'] == OUTER['_outer.log'] and
            o['stored_log_bytes'] == len(outer['_outer.log']), 'PARENT_OUTER')
    last = r['operational_rows'][-1]
    require(last['event'] == 'finish' and all(last[k] == v for k, v in INITIAL.items()), 'PARENT_EDGE')
    resets = [v for v in r['operational_rows'] if v['event'] == 'reset_before']
    evals = [v for v in r['operational_rows'] if v['event'] == 'eval_after']
    require(len(resets) == len(evals) == 2, 'PARENT_RNG_EDGES')
    return dict(pins=dict(PINS), edge=last, manifest=json.loads(raw[MANIFEST]),
                config=r['hardware_scaled_config'], reward=r['reward'], dependencies=r['dependencies'],
                rng=dict(local_key=resets[-1]['local_key'], reset_sha256=resets[-1]['keys_sha256'],
                         eval_key=evals[-1]['key']), typed_restore_verified=False)


def once(src, old, new):
    require(src.count(old) == 1, 'ANCHOR ' + old[:80])
    return src.replace(old, new, 1)


def method(src, cls, name):
    classes = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == cls]
    require(len(classes) == 1, 'CLASS ' + cls)
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == name]
    require(len(methods) == 1, 'METHOD ' + cls + '.' + name)
    n = methods[0]
    # Legacy source contains tab-prefixed continuation lines inside parentheses.
    lines = src.splitlines()[n.lineno-1:n.end_lineno]
    return '\n'.join(line[4:] if line.startswith('    ') else line for line in lines) + '\n'


def project_coverage(src):
    """Compile-only projection. Old h4_class semantics stay 0/1, not mature H4."""
    edits = (
        ('    # 0 = any, 1 = one foot contact, 2 = both foot contacts.\n',
         '    hard30_group = hard30.stratum(jp, boundary, disabled, info[hard30.FIELD],\n'
         '        jax.random.uniform(jax.random.fold_in(k_start, 30001), (), dtype=jp.float32))\n'
         '    next_step, direction = hard30.schedule(jp, hard30_group, boundary, next_step, direction,\n'
         '        jax.random.randint(jax.random.fold_in(k_time, 30002), (), 240, 301, dtype=jp.int32),\n'
         '        jax.random.randint(jax.random.fold_in(k_dir, 30003), (), 2, 4, dtype=jp.int32))\n'
         '    # 0 = any, 1 = one foot contact, 2 = both foot contacts.\n'),
        ('    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n',
         '    magnitude = hard30.magnitude(jp, hard30_group, count, magnitude,\n'
         '        jax.random.uniform(jax.random.fold_in(k_mag, 30004), (), dtype=jp.float32, minval=.45, maxval=.60),\n'
         '        jax.random.uniform(jax.random.fold_in(k_mag, 30005), (), dtype=jp.float32, minval=.35, maxval=.60))\n'
         '    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n'),
        ('    # H4M36_SPRE_REPEAT_HOOK_BEGIN\n',
         '    repeat_allowed = hard30.repeat_allowed(jp, hard30_group, repeat_allowed)\n'
         '    # H4M36_SPRE_REPEAT_HOOK_BEGIN\n'),
        ('    return after.replace(info=out)\n',
         '    out[hard30.FIELD] = hard30_group\n    return after.replace(info=out)\n'),
        ('    after = super().step(state, action)\n',
         '    after = super(CoverageJoystick, self).step(state, action)\n'),
        ('def step(self, state, action):\n', 'def hard30_coverage_step(self, state, action):\n'),
    )
    projected = src
    for old, new in edits:
        projected = once(projected, old, new)
    back = projected
    for old, new in reversed(edits):
        back = once(back, new, old)
    require(back == src, 'COVERAGE_REVERSE')
    compile(projected, '<hard30 coverage held>', 'exec')
    return projected


def projected_sources(root):
    """Exact original file pins, then compile all four isolated step functions.
    This does not construct an environment or bind a PPO worker.
    """
    sources = {}
    for name, expected in SOURCE_BLOBS.items():
        p = Path(root) / name
        require(p.is_file() and not p.is_symlink(), 'SOURCE_PATH ' + name)
        raw = p.read_bytes()
        blob = hashlib.sha1(('blob %d\0' % len(raw)).encode() + raw).hexdigest()
        require(blob == expected, 'SOURCE_BLOB ' + name)
        sources[name] = raw.decode('utf8')
    legacy = sources['m463_coverage_env.py']; v1 = sources['research/active_recovery/env.py']
    result = {'coverage': project_coverage(method(legacy, 'CoverageJoystick', 'step'))}
    for label, source, cls, child in (
        ('ptr', legacy, 'PTRHeldCoverageJoystick', 'coverage'),
        ('clear', legacy, 'PTRClearHeldCoverageJoystick', 'ptr'),
        ('v1', v1, 'IARLHeldCoverageJoystick', 'clear'),
    ):
        original = method(source, cls, 'step')
        call = 'super().step(state, action)' if label == 'clear' else 'super().step(state,action)'
        newcall = 'hard30_' + child + '_step(self,state,action)'
        patched = once(original, call, newcall)
        patched = once(patched, 'def step(', 'def hard30_' + label + '_step(')
        require(once(once(patched, 'def hard30_' + label + '_step(', 'def step('), newcall, call) == original,
                'STEP_REVERSE ' + label)
        compile(patched, '<hard30 ' + label + ' held>', 'exec')
        result[label] = patched
    return result
