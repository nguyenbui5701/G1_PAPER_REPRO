#!/usr/bin/env python3
"""LM2-A V7.0: keep a free cylinder upright on the free tray. Frozen V6.2 base plus a residual teacher (SteadyTray stage 3).

The V6.2 leg and arm networks are frozen. A new encoder reads proprioception and the object/tray state and produces a 64-value
code; the code scales and shifts the hidden layers of both frozen networks (FiLM) and adds a small action correction. Both
start at zero, so training starts exactly at V6.2 behind a state estimator.

The estimator is a linear map from the last 6 sensor frames and 4 actions to the present state, fitted at the start of a run.
Without it V6.2 passes sensor noise straight to the joints and the tray shakes at 15-25 Hz. It uses on-board data only.

 This is the teacher: it sees the true object state. A student that uses a
delayed, noisy camera pose follows only after the teacher passes.

Environment, PPO and evaluation come from tray_carry.py.

  python object_carry.py check | train | eval --lp1 P.npz --scene DIR --base V62.npz [--policy Q.npz] --out DIR
"""
from __future__ import annotations
import argparse, json, math, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tray_carry as T
from tray_carry import DT, need, sha

SCHEMA = 'IARL_LM2_A_V70_OBJECT_TEACHER_1'
BASE_SHA = '8478cf6cf730e08e93cb974e784e037cec23baeaea94fe1d73fa3d135c84c371'     # V6.2 best policy
OBJ, CODE = 20, 64
RADIUS, HEIGHT, MASS, FRICTION = (.021, .045), (.075, .20), (.05, 1.), (.5, 1.)     # SteadyTray ranges
CONTACTS, BEAD = 8, .002
FROZEN = ('base', 'arm', 'estimator')
GONE = dict(tilt=40., x=.127, y=.176)
FULL = dict(push=.7, kick=.3, spin=.3)
SUITES = dict(stand=dict(cmd=(0, 0, 0), push=0.), stand_push=dict(cmd=(0, 0, 0), push=.5), walk02=dict(cmd=(.2, 0, 0), push=0.), walk04=dict(cmd=(.4, 0, 0), push=0.),
              walk04_push=dict(cmd=(.4, 0, 0), push=.5), turn=dict(cmd=(.2, 0, .4), push=0.), side=dict(cmd=(0, .2, 0), push=0.), kick=dict(cmd=(.2, 0, 0), push=0., kick=.3))


def objects(n, seed):
    """n cylinders spread over the whole range, sorted from squat to slender."""
    r = np.random.default_rng(seed); u = np.stack([(r.permutation(n) + r.random(n)) / n for _ in range(4)], 1); g = lambda i, a: a[0] + u[:, i] * (a[1] - a[0])
    x = np.c_[g(0, RADIUS), g(1, HEIGHT), np.exp(g(2, np.log(MASS))), g(3, FRICTION), r.uniform(-.01, .01, (n, 2)), r.uniform(-.02, .02, n)]
    return x[np.argsort(x[:, 1] / x[:, 0])]


def add_object(spec):
    """MuJoCo 3.2.7 gives a cylinder on a box a single contact point, on which it cannot stand. Beads on the rim replace it."""
    r, h, m, mu, cx, cy, cz = (float(x) for x in spec)
    def f(root):
        b = ET.SubElement(root.find('worldbody'), 'body', name='object', pos=f'6 0 {h / 2}'); ET.SubElement(b, 'freejoint'); i = m * (3 * r * r + h * h) / 12
        ET.SubElement(b, 'inertial', pos=f'{cx} {cy} {cz}', mass=str(m), diaginertia=f'{i} {i} {m * r * r / 2}')
        ET.SubElement(b, 'geom', name='object', type='cylinder', size=f'{r} {h / 2}', contype='0', conaffinity='0'); c = root.find('contact')
        for k in range(CONTACTS):
            a = T.PI2 * k / CONTACTS; ET.SubElement(b, 'geom', name=f'object_{k}', type='sphere', size=str(BEAD), contype='0', conaffinity='0', pos=f'{(r - BEAD) * math.cos(a)} {(r - BEAD) * math.sin(a)} {BEAD - h / 2}')
            for g in ('lm2_empty_tray_geom', 'floor'): ET.SubElement(c, 'pair', geom1=f'object_{k}', geom2=g, condim='3', friction=f'{mu} {mu}', solref='.008 1')
    return f


STABLE = 15.     # degrees; slimmer objects than this tip at accelerations that ordinary steps already cause


def tip_angle(spec): return np.degrees(np.arctan((spec[:, 0] - np.hypot(spec[:, 4], spec[:, 5])) / (spec[:, 1] / 2 + spec[:, 6])))


def up_vector(q): w, x, y, z = q.T; return np.c_[2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]


# ---- state estimator --------------------------------------------------------------------------------------------
SEEN = np.r_[0:9, 12:70]      # everything measured: velocities, gravity, joints; not the command, last action and phase
FRAMES, ACTIONS = 6, 4
ESTIMATOR = None              # (FRAMES * 67 + ACTIONS * 29 + 1, 67), set by start_params


class History:
    """Last sensor frames and actions of every robot, newest first."""
    def __init__(self, n): self.x, self.a, self.age = np.zeros((n, FRAMES, len(SEEN)), np.float32), np.zeros((n, ACTIONS, T.ACT), np.float32), np.zeros(n, int)

    def see(self, o):
        self.x = np.roll(self.x, 1, 1); self.x[:, 0] = o[:, SEEN]; new = self.age == 0; self.x[new] = self.x[new, :1]; self.age += 1
        return np.concatenate([self.x.reshape(len(o), -1), self.a.reshape(len(o), -1), np.ones((len(o), 1), np.float32)], 1)

    def acted(self, a): self.a = np.roll(self.a, 1, 1); self.a[:, 0] = a
    def forget(self, m): self.a[m] = 0; self.age[m] = 0


def estimate(W, h, o):
    x = h.see(o)
    if W is None: return o, x
    o = o.copy(); m = h.age >= FRAMES; o[np.ix_(m, SEEN)] = x[m] @ W; return o, x


def fit_estimator(files, policy, threads, seed=0, n=160, steps=500, rounds=3):
    """Ridge regression on the frozen base standing, walking and being pushed; later rounds run with the estimate in the loop."""
    G = C = 0.; W = None; errors = []
    for i in range(rounds):
        E = T.Carry(files, n, threads, seed + 100 + i, reset_vel=.05); E.level = .8; E.reset(np.ones(n, bool)); h = History(n); X, Y = [], []
        for _ in range(steps):
            f = E.features(); o, x = estimate(W, h, E.observe(f)[0]); m = h.age >= FRAMES; X.append(x[m]); Y.append(f['o'][m][:, SEEN]); a = policy(o); h.acted(a); _, lost, fall, late, _ = E.step(a); d = lost | fall | late
            if d.any(): E.reset(d); h.forget(d)
        X, Y = np.concatenate(X).astype(np.float64), np.concatenate(Y).astype(np.float64); G, C = .5 * G + X.T @ X, .5 * C + X.T @ Y
        W = np.linalg.solve(G + 1e-5 * len(X) * np.eye(len(G)), C).astype(np.float32); e = X @ W - Y; b = X[:, :len(SEEN)] - Y
        errors.append({k: [round(float(b[:, v].std()), 4), round(float(e[:, v].std()), 4)] for k, v in dict(linvel=slice(0, 3), gyro=slice(3, 6), gravity=slice(6, 9), q=slice(9, 38), qd=slice(38, 67)).items()})
    need(np.isfinite(W).all() and errors[-1]['qd'][1] < .5 * errors[-1]['qd'][0], 'ESTIMATOR_FIT'); print('OBJECT_ESTIMATOR [sensor error, estimate error]', json.dumps(errors[-1]), flush=True); return W


class Carry(T.Carry):
    """tray_carry.Carry with one cylinder per robot. The observation gets 20 object/tray values at its end."""
    push_every = 100, 200

    def __init__(self, files, n, threads, seed=0, objects_=64, **kw):
        spec = objects(objects_, seed + 77); it = iter(spec); kw.setdefault('reset_vel', .1); kw['reset_vel'] = min(kw['reset_vel'], .1); self.ready, self.age, self.h, self.before = False, np.zeros(n, int), History(n), np.zeros((n, 3))
        super().__init__(files, n, threads, seed, variants=objects_, build=lambda f, **k: T.build_model(f, extra=add_object(next(it)), **k), **kw)
        first = {}; [first.setdefault(int(w), m) for w, m in zip(self.which, self.models)]; self.bank, self.spec = first, spec; self.pool62 = self.settle(files, threads, seed); self.ready = True; self.reset(np.ones(n, bool))

    @staticmethod
    def settle(files, threads, seed, n=128):
        """The object is put down on a robot that already stands with its tray: states of the frozen base after 2 to 3 s."""
        need(SETTLE is not None, 'BASE_POLICY_NOT_SET'); E = T.Carry(files, n, threads, seed + 5, reset_vel=.1); E.fixed = np.zeros((n, 3)); E.reset(np.ones(n, bool)); keep, ok = [], np.ones(n, bool); h = History(n)
        for t in range(150):
            a = SETTLE(estimate(ESTIMATOR, h, E.observe()[0])[0]); h.acted(a); _, lost, fall, _, k = E.step(a); ok &= ~(lost | fall)
            if t >= 100 and t % 7 == 0: keep.append(({x: getattr(E, x).copy() for x in ('q', 'v', 'w', 's', 'seen', 'last', 'err', 't', 'dphase')} | dict(hx=h.x.copy(), ha=h.a.copy()), k['tilt'] < 6))
        good = np.concatenate([ok & g for _, g in keep]); need(good.sum() >= 100, 'SETTLE'); return {x: np.concatenate([d[x] for d, _ in keep])[good] for x in keep[0][0]}

    def reset(self, m):
        super().reset(m); k = int(m.sum())
        if not k or not self.ready: return
        r, ids, P = self.rng, np.flatnonzero(m), self.pool62; j = r.integers(0, len(P['t']), k); self.picked = j
        self.q[ids, :43], self.v[ids, :41], self.w[ids, :41], self.w[ids, 41:] = P['q'][j], P['v'][j], P['w'][j], 0
        for x in ('s', 'seen', 'last', 'err', 'dphase'): getattr(self, x)[ids] = P[x][j]
        self.h.x[ids], self.h.a[ids], self.h.age[ids], self.before[ids] = P['hx'][j], P['ha'][j], FRAMES, self.v[ids, 35:38]
        self.age[ids] = P['t'][j]     # gait phase goes on from the settled state
        if self.fixed is None and len(self.bank) == len(self.spec):     # easier shapes first
            self.which[ids] = r.integers(0, max(8, math.ceil(len(self.spec) * (.3 + .7 * self.level))), k)
            for i in ids: self.models[i] = self.bank[int(self.which[i])]
        up = up_vector(self.q[ids, 39:43]); h = self.spec[self.which[ids], 1]; off = r.uniform(-.03, .03, (k, 2))
        self.q[ids, 43:46] = self.q[ids, 36:39] + up * (.009 + h / 2 + .0005)[:, None] + np.c_[off, -(off * up[:, :2]).sum(1) / up[:, 2]]
        self.q[ids, 46:50] = self.q[ids, 39:43]; self.v[ids, 41:44] = self.v[ids, 35:38]; self.v[ids, 44:47] = self.v[ids, 38:41]; self.next_kick = getattr(self, 'next_kick', np.zeros(self.n, int)); self.next_kick[ids] = r.integers(50, 200, k)

    def phase(self): return np.maximum(self.t + self.age - 1, 0) * self.dphase

    def kick(self, size, lanes):
        a = self.rng.uniform(0, T.PI2, len(lanes)); self.v[lanes, 41] += size * np.cos(a); self.v[lanes, 42] += size * np.sin(a)
        self.v[lanes, 44:47] += np.asarray(size)[..., None] / FULL['kick'] * FULL['spin'] * self.rng.uniform(-1, 1, (len(lanes), 3))

    def features(self):
        f = super().features(); q, v = self.q, self.v; w, x, y, z = q[:, 3:7].T; yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); c, s = np.cos(yaw), np.sin(yaw)
        rot = lambda p: np.c_[c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]]
        # self.local: object centre along the tray axes; orel: its bottom face in the heading frame
        tw, tq = q[:, 39], q[:, 40:43]; d = q[:, 43:46] - q[:, 36:39]; t = np.cross(-tq, d) * 2; self.local = d + tw[:, None] * t + np.cross(-tq, t); ou = up_vector(q[:, 46:50])
        height = self.spec[self.which, 1] if self.ready else np.zeros(self.n)
        f.update(orel=rot(d - ou * height[:, None] / 2), oup=rot(ou), ov=rot(v[:, 41:44] - v[:, 35:38]), ow=v[:, 44:47]); return f

    def observe(self, f=None):
        f = self.features() if f is None else f; o, p = self.estimated(f)     # call once per control
        x = self.object_view(f); return np.concatenate([o, x], 1), np.concatenate([p, x], 1)

    def estimated(self, f): o, p = T.Carry.observe(self, f); return estimate(ESTIMATOR, self.h, o)[0], p

    def privileged(self): f = self.features(); return np.concatenate([T.Carry.observe(self, f)[1], self.object_view(f)], 1)

    def object_view(self, f):
        x = np.c_[10 * f['orel'], 5 * f['oup'][:, :2], 3 * f['ov'], .3 * f['ow'], 5 * f['up'][:, :2], 10 * (f['rel'][:, :2] - T.REL0), f['tw'][:, :2], f['o'][:, :3]]
        return np.clip(np.nan_to_num(x), -5, 5).astype(np.float32)

    def step(self, action):
        due = np.flatnonzero(self.t == self.next_kick)
        if self.fixed is None and len(due): self.kick(FULL['kick'] * self.level * self.rng.uniform(.3, 1., len(due)), due); self.next_kick[due] += self.rng.integers(100, 200, len(due))
        self.h.acted(action); r, lost, fall, late, k = super().step(action); jerk = ((self.v[:, 35:37] - self.before[:, :2]) ** 2).sum(1) / DT ** 2; self.before = self.v[:, 35:38].copy(); f = self.features(); tilt = np.degrees(np.arccos(np.clip(f['oup'][:, 2], -1, 1))); slide = np.linalg.norm(self.local[:, :2], axis=1)
        gone = ((tilt > GONE['tilt']) | (np.abs(self.local[:, 0]) > GONE['x']) | (np.abs(self.local[:, 1]) > GONE['y']) | (self.local[:, 2] < 0)) & ~lost & ~fall
        g2 = (f['oup'][:, :2] ** 2).sum(1); hub = lambda x: np.where(x <= 1, x, 2 * np.sqrt(np.maximum(x, 1)) - 1)
        extra = np.exp(-4 * g2) + 1.5 * np.exp(-(tilt / 5) ** 2) + np.exp(-(slide / .04) ** 2) - .5 * hub((slide / .05) ** 2) - .3 * hub((f['ov'] ** 2).sum(1) / .15 ** 2) - .2 * hub((f['ow'][:, :2] ** 2).sum(1)) - .7 * np.exp(-(k['tilt'] / 10) ** 2) - .3 * hub(jerk)     # tray acceleration, 1 m/s2
        r = np.where(gone, -1.5, np.where(lost | fall, r, r + DT * extra)).astype(np.float32); k.update(otilt=tilt, oslide=slide, gone=gone)
        return r, lost | gone, fall, late & ~gone, k


# ---- residual policy --------------------------------------------------------------------------------------------
SETTLE = None     # numpy policy of the frozen base, set by start_params
UNITS = (512, 256, 64, 256, 128)     # hidden layers of the frozen leg network, then of the frozen arm network


def init_params(base, seed=0):
    """`base` is the V6.2 policy dictionary."""
    r = np.random.default_rng(seed); w = lambda a, b, g=1.: ((r.normal(size=(a, b)) * g / math.sqrt(a)).astype(np.float32), np.zeros(b, np.float32)); v = [tuple(x) for x in base['value']]
    v[0] = (np.r_[v[0][0], np.zeros((OBJ, v[0][0].shape[1]), np.float32)], v[0][1])
    return dict(base=base['base'], arm=base['arm'], estimator=[(ESTIMATOR, np.zeros(len(SEEN), np.float32))], encoder=[w(T.OBS + OBJ, 256), w(256, 128), w(128, CODE)], film=[w(CODE, 128), w(128, 2 * sum(UNITS), 0.)], residual=[w(CODE, 128), w(128, T.ACT, 0.)], value=v,
                log_std=np.log(np.r_[np.full(15, .06), np.full(14, .06)]).astype(np.float32))


def swish(xp, x): return x / (1 + xp.exp(-xp.clip(x, -60, 60)))


def encode(xp, p, o, mean, std):
    return xp.tanh(T.mlp(lambda x: swish(xp, x), p['encoder'], xp.concatenate([xp.clip((o[:, :T.OBS] - mean) / std, -5, 5), o[:, T.OBS:]], 1)))


def decode(xp, p, own, code, mean, std):
    """Frozen base with FiLM on every hidden layer and an additive correction, both driven by the code. `own`: 103 values."""
    act = lambda x: swish(xp, x); film = 3 * xp.tanh(T.mlp(act, p['film'], code) / 3); at = 0
    def run(act, layers, x):
        nonlocal at
        for i, (w, b) in enumerate(layers):
            x = x @ w + b
            if i < len(layers) - 1:
                n = w.shape[1]; x = act(x * (1 + film[:, at:at + n]) + film[:, at + n:at + 2 * n]); at += 2 * n
        return x
    legs = run(act, p['base'], (T.leg_view(xp, own) - mean) / std)[:, :15]; arms = run(xp.tanh, p['arm'], (own - mean) / std)
    return xp.concatenate([legs, arms], 1) + T.mlp(act, p['residual'], code)


def latent(xp, p, o, mean, std): return decode(xp, p, o[:, :T.OBS], encode(xp, p, o, mean, std), mean, std)


def keep_loss(jp, stop, p, mu, parent, o, mean, std):
    """Small corrections only."""
    ref = stop(T.latent(jp, p, o[:, :T.OBS], mean, std)); return ((jp.tanh(mu) - jp.tanh(ref)) ** 2).sum(1).mean()


def numpy_policy(p, mean, std): return lambda o: np.tanh(latent(np, p, o, mean, std))


def save_policy(path, params, mean, std, meta):
    with open(path, 'xb') as f: np.savez_compressed(f, **T.flatten(params), mean=mean, std=std, meta=json.dumps(dict(meta, schema=SCHEMA, base=BASE_SHA)))


def load_policy(path):
    z = np.load(path, allow_pickle=False); need(json.loads(str(z['meta']))['schema'] == SCHEMA, 'OBJECT_SCHEMA')
    n = lambda k: 1 + max(int(x.split('__')[1]) for x in z.files if x.startswith(k + '__')); return dict({k: [(z[f'{k}__{i}__w'], z[f'{k}__{i}__b']) for i in range(n(k))] for k in ('base', 'arm', 'estimator', 'encoder', 'film', 'residual', 'value')}, log_std=z['log_std'])


def load_base(path): need(sha(path) == BASE_SHA, 'BASE_CHANGED'); return T.load_policy(path)


def set_base(path, mean, std):
    global SETTLE; b = load_base(path); SETTLE = T.numpy_policy(b, mean, std); return b


def start_params(a, lp1):
    global ESTIMATOR; b = set_base(a.base, *T.load_lp1(a.lp1)[1:])
    if a.policy: q = load_policy(a.policy); ESTIMATOR = q['estimator'][0][0]; return q, sha(a.policy)
    ESTIMATOR = fit_estimator(T.load_scene(a.scene), SETTLE, a.threads, a.seed); return init_params(b, a.seed), BASE_SHA


def evaluate(files, policy, threads, lanes=32, **k):
    """Adds the result for stable objects (tip angle of at least 15 degrees) and for slender ones."""
    k.setdefault('suites', SUITES); k.setdefault('make', Carry); d = {}; ev = T.evaluate(files, policy, threads, lanes, detail=d, **k); easy = tip_angle(d['robots'].spec)[d['robots'].which] >= STABLE
    for i, r in enumerate(ev.values()):
        s = slice(i * lanes, (i + 1) * lanes); ok, e = d['why'][s] == 0, easy[s]; r.update(stable=[int((ok & e).sum()), int(e.sum())], slender=[int((ok & ~e).sum()), int((~e).sum())])
    return ev


def score(ev): return T.score(ev)


def hard_tests(files, policy, a): return {f'{k}_varied': evaluate(files, policy, a.threads, a.final_lanes // 2, seed=9101, tray=(.3, .7), suites={k: SUITES[k]}, vary=True)[k] for k in ('walk04', 'walk04_push')}


# Fixed before the Lab run. The three tasks of the paper are walking, robot pushes and object pushes.
LIMITS = dict(stand=.95, walk02=.90, walk04=.90, turn=.90, side=.90, stand_push=.80, kick=.80, walk04_push=.60)     # stable objects
WHOLE = dict(stand=.85, walk02=.70, walk04=.70)     # all objects of the paper's range


def accept(ev):
    c = {f'{k}_stable': ev[k]['stable'][0] >= v * ev[k]['stable'][1] for k, v in LIMITS.items()}; c.update({f'{k}_all': ev[k]['held'] >= v * ev[k]['lanes'] for k, v in WHOLE.items()})
    c.update({f'{k}_falls': ev[k]['falls'] <= (.10 if SUITES[k]['push'] else .03) * ev[k]['lanes'] for k in LIMITS})
    c.update({f'{k}_tracking': abs(ev[k].get('mean_error', [9, 9, 9])[i]) <= v for k, (i, v) in T.TRACK.items()}); return dict(checks=c, passed=bool(all(c.values())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('check', 'train', 'eval'))
    for k in ('lp1', 'scene', 'base'): p.add_argument('--' + k, required=True)
    p.add_argument('--policy'); p.add_argument('--out'); f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('threads', int, os.cpu_count()); f('seed', int, 0); f('steps', float, 200e6); f('envs', int, 4096); f('unroll', int, 48); f('epochs', int, 4); f('minibatches', int, 16); f('gamma', float, .99); f('lam', float, .95)
    f('entropy', float, 1e-3); f('keep', float, .02); f('critic-warmup', int, 5); f('level', float, .1); f('raise-below', float, 4.); f('eval-every', float, 10e6); f('eval-lanes', int, 64); f('final-lanes', int, 256); f('max-hours', float, 8.); a = p.parse_args()
    if a.command == 'check': a.steps, a.envs, a.unroll, a.eval_lanes, a.final_lanes, a.critic_warmup, a.eval_every = 3 * 256 * 8, 256, 8, 4, 8, 1, 1e12
    if a.command == 'eval':
        files = T.load_scene(a.scene); base, mean, std = T.load_lp1(a.lp1); q = start_params(a, base)[0]
        for k, v in evaluate(files, numpy_policy(q, mean, std), a.threads, a.eval_lanes).items(): print('OBJECT_SUITE', k, json.dumps(v), flush=True)
        return
    if not a.out: p.error('train and check need --out')
    T.train(a, sys.modules[__name__])


if __name__ == '__main__': main()
