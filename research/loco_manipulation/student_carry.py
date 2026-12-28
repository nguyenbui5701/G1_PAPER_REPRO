#!/usr/bin/env python3
"""LM2-A V7.1: student that sees the object only through a camera-like measurement (SteadyTray distillation stage).

The V7.0 teacher knows the true object and tray state. The student gets, for the last 32 controls, a delayed, noisy, sometimes
missing object pose in the torso frame, plus the robot's own estimated sensor values. It outputs the teacher's 64-value code;
the frozen teacher heads (FiLM, residual) and the frozen base turn the code into joint commands. Training is DAgger: the
student drives most robots, the teacher labels every state it visits.

The tray pose, the object velocity, its size, mass and friction are never given to the student.

  python student_carry.py check | train | eval --lp1 P.npz --scene DIR --base V62.npz --teacher V70.npz [--policy S.npz] --out DIR
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import object_carry as O
T = O.T
from tray_carry import need, sha

SCHEMA = 'IARL_LM2_A_V71_OBJECT_STUDENT_1'
FRAMES, OWN = 32, np.r_[0:9, 24:41]     # own values per frame: velocities, gravity, waist and arm angles
SEE = 7                                 # object centre (3), up axis (3), frame is new (1)
WIDTH, EMBED = FRAMES * (SEE + len(OWN)), 64
CENTER = np.array([.26, 0., .13])       # typical object centre in the torso frame, set from the settled robot (see test)
# Camera model. Assumptions for a head camera with a tag on the object, not measurements of the real one.
EVERY, DELAY = 2, (2, 5)                # a frame every 40 ms, 40 to 100 ms old
POS_NOISE, POS_BIAS, UP_NOISE, UP_BIAS, MISSING = .004, .005, .03, .02, .05
WAIST = ((-.0039635, 0., .044), (0., 0., 0.), (0., 0., 0.))     # overwritten from the scene file by set_waist


def set_waist(files):
    import xml.etree.ElementTree as ET
    global WAIST; b = {x.get('name'): np.array([float(v) for v in x.get('pos', '0 0 0').split()]) for x in ET.fromstring(files['lm2_robot.xml']).iter('body')}
    WAIST = tuple(b[k] for k in ('waist_yaw_link', 'waist_roll_link', 'torso_link'))


def rotation(q):
    w, x, y, z = q.T; return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def torso(q):
    """Torso position and rotation from the pelvis pose and the waist yaw, roll and pitch angles."""
    R, p = rotation(q[:, 3:7]), q[:, :3].copy()
    for i, axis in enumerate((2, 0, 1)):
        p += R @ WAIST[i]; a = q[:, 19 + i]; h = np.zeros((len(q), 4)); h[:, 0], h[:, 1 + axis] = np.cos(a / 2), np.sin(a / 2); R = R @ rotation(h)
    return p, R


class Carry(O.Carry):
    """object_carry.Carry whose observation ends with the student's 32-frame history."""

    def __init__(self, files, n, threads, seed=0, **kw):
        set_waist(files); self.hist = np.zeros((n, FRAMES, SEE + len(OWN)), np.float32); self.queue = np.zeros((n, DELAY[1] + 1, 6), np.float32); self.delay = np.zeros(n, int); self.bias = np.zeros((n, 6)); self.shown = np.zeros((n, 6), np.float32); self.fresh = np.zeros(n, bool)
        super().__init__(files, n, threads, seed, **kw)

    def truth(self, m=slice(None)):
        p, R = torso(self.q[m]); return np.c_[np.einsum('nji,nj->ni', R, self.q[m, 43:46] - p), np.einsum('nji,nj->ni', R, O.up_vector(self.q[m, 46:50]))]

    def reset(self, m):
        super().reset(m)
        if not m.any() or not self.ready: return
        r, k = self.rng, int(m.sum()); self.delay[m] = r.integers(DELAY[0], DELAY[1] + 1, k); self.bias[m] = np.c_[r.uniform(-1, 1, (k, 3)) * POS_BIAS, r.uniform(-1, 1, (k, 3)) * UP_BIAS]
        x = self.truth(m); self.queue[m] = x[:, None]; self.shown[m] = x + self.bias[m]; self.fresh[m] = True     # the object was watched while it was put down

    def step(self, action):
        out = super().step(action); r, n = self.rng, self.n; self.queue = np.roll(self.queue, 1, 1); self.queue[:, 0] = self.truth()
        new = ((self.t + self.delay) % EVERY == 0) & (r.random(n) > MISSING); lag = np.clip(self.delay + r.integers(-1, 2, n), DELAY[0], DELAY[1])
        x = self.queue[np.arange(n), lag] + self.bias + np.c_[r.uniform(-1, 1, (n, 3)) * POS_NOISE, r.uniform(-1, 1, (n, 3)) * UP_NOISE] * self.noise; self.shown[new] = x[new]; self.fresh = new; return out

    def observe(self, f=None):
        o, p = super().observe(f); s = np.nan_to_num(np.c_[5 * (self.shown[:, :3] - CENTER), 5 * self.shown[:, 3:5], self.shown[:, 5], self.fresh, o[:, OWN]]).clip(-10, 10).astype(np.float32)
        self.hist = np.roll(self.hist, 1, 1); self.hist[:, 0] = s; first = self.t == 0; self.hist[first] = s[first, None]
        return np.concatenate([o, self.hist.reshape(self.n, -1)], 1), p


# ---- networks ---------------------------------------------------------------------------------------------------
def init_student(seed=0):
    r = np.random.default_rng(seed); w = lambda a, b: ((r.normal(size=(a, b)) / math.sqrt(a)).astype(np.float32), np.zeros(b, np.float32))
    return dict(frame=[w(SEE + len(OWN), EMBED)], student=[w(FRAMES * EMBED + T.OBS, 512), w(512, 256), w(256, O.CODE)])


def swish(xp, x): return x / (1 + xp.exp(-xp.clip(x, -60, 60)))


def student_code(xp, s, o, mean, std):
    n = o.shape[0]; own = xp.clip((o[:, :T.OBS] - mean) / std, -5, 5); h = o[:, T.OBS + O.OBJ:].reshape(n, FRAMES, SEE + len(OWN)); scale = xp.asarray(np.r_[np.ones(SEE), 1 / np.maximum(np.asarray(STD_OWN), .05)], o.dtype)
    e = swish(xp, h * scale @ s['frame'][0][0] + s['frame'][0][1]).reshape(n, -1); return xp.tanh(T.mlp(lambda x: swish(xp, x), s['student'], xp.concatenate([e, own], 1)))


STD_OWN = np.ones(len(OWN))     # set with the normaliser


def configure(a):
    """Load everything that stays frozen."""
    global STD_OWN; files = T.load_scene(a.scene); lp1, mean, std = T.load_lp1(a.lp1); STD_OWN = std[OWN]; O.set_base(a.base, mean, std); t = O.load_policy(a.teacher); O.ESTIMATOR = t['estimator'][0][0]
    return files, mean, std, {k: t[k] for k in ('base', 'arm', 'estimator', 'encoder', 'film', 'residual', 'log_std')}


def student_policy(s, t, mean, std): return lambda o: np.tanh(O.decode(np, t, o[:, :T.OBS], student_code(np, s, o, mean, std), mean, std))


def teacher_policy(t, mean, std): return lambda o: np.tanh(O.latent(np, t, o[:, :T.OBS + O.OBJ], mean, std))


def save_policy(path, s, t, mean, std, meta):
    with open(path, 'xb') as f: np.savez_compressed(f, **{k: v for k, v in T.flatten(dict(t, **s)).items()}, mean=mean, std=std, meta=json.dumps(dict(meta, schema=SCHEMA)))


def load_policy(path):
    z = np.load(path, allow_pickle=False); need(json.loads(str(z['meta']))['schema'] in (SCHEMA, 'IARL_LM2_A_V71_OBJECT_STUDENT_1'), 'STUDENT_SCHEMA'); n = lambda k: 1 + max(int(x.split('__')[1]) for x in z.files if x.startswith(k + '__'))
    g = lambda k: [(z[f'{k}__{i}__w'], z[f'{k}__{i}__b']) for i in range(n(k))]; return {k: g(k) for k in ('frame', 'student')}, dict({k: g(k) for k in ('base', 'arm', 'estimator', 'encoder', 'film', 'residual')}, log_std=z['log_std'])


ENV = Carry     # deploy_carry.py replaces this


def evaluate(files, policy, threads, lanes=32, **k): k.setdefault('make', ENV); return O.evaluate(files, policy, threads, lanes, **k)


# Fixed before the Lab run; shares of stable objects, then of all objects.
LIMITS = dict(stand=.95, walk02=.90, walk04=.90, turn=.90, side=.90, kick=.80, stand_push=.65, walk04_push=.45)
WHOLE = dict(stand=.85, walk02=.70, walk04=.70)


def accept(ev):
    c = {f'{k}_stable': ev[k]['stable'][0] >= v * ev[k]['stable'][1] for k, v in LIMITS.items()}; c.update({f'{k}_all': ev[k]['held'] >= v * ev[k]['lanes'] for k, v in WHOLE.items()})
    c.update({f'{k}_falls': ev[k]['falls'] <= (.10 if O.SUITES[k]['push'] else .03) * ev[k]['lanes'] for k in LIMITS}); c.update({f'{k}_tracking': abs(ev[k].get('mean_error', [9, 9, 9])[i]) <= v for k, (i, v) in T.TRACK.items()})
    return dict(checks=c, passed=bool(all(c.values())))


# ---- DAgger -----------------------------------------------------------------------------------------------------
def train(a, setup=None):
    jax = T.import_jax(); import jax.numpy as jp, optax
    files, mean, std, teacher = (setup or configure)(a); s = load_policy(a.policy)[0] if a.policy else init_student(a.seed); out = Path(a.out); out.mkdir(parents=True); log = open(out / 'train.jsonl', 'x')
    def emit(tag, row): log.write(json.dumps({tag: row}) + '\n'); log.flush(); print('STUDENT_' + tag.upper(), json.dumps(row), flush=True)
    to = lambda t: jax.tree_util.tree_map(jp.asarray, t); s, tt = to(s), to(teacher); M, S = jp.asarray(mean), jp.asarray(std); size = a.envs * a.unroll; total = max(1, int(a.steps // size)) * a.minibatches * a.epochs
    act_s = jax.jit(lambda s, t, o: jp.tanh(O.decode(jp, t, o[:, :T.OBS], student_code(jp, s, o, M, S), M, S)))
    @jax.jit
    def label(t, o): c = O.encode(jp, t, o[:, :T.OBS + O.OBJ], M, S); return c, jp.tanh(O.decode(jp, t, o[:, :T.OBS], c, M, S))
    def loss(s, t, o, c, u):
        q = student_code(jp, s, o, M, S); v = jp.tanh(O.decode(jp, t, o[:, :T.OBS], q, M, S)); lc, la = ((q - c) ** 2).sum(1).mean(), ((v - u) ** 2).sum(1).mean(); return lc / O.CODE + a.action_weight * la, (lc / O.CODE, la)
    opt = optax.chain(optax.clip_by_global_norm(.5), optax.adam(optax.cosine_decay_schedule(a.lr, total, .05))); state = opt.init(s)
    @jax.jit
    def update(s, state, t, o, c, u): (_, i), g = jax.value_and_grad(loss, has_aux=True)(s, t, o, c, u); d, state = opt.update(g, state); return optax.apply_updates(s, d), state, i, jp.isfinite(optax.global_norm(g))
    E = ENV(files, a.envs, a.threads, a.seed + 1); E.level = 1.; E.reset(np.ones(a.envs, bool)); o = E.observe()[0]; rng = np.random.default_rng(a.seed); steps = it = 0; t0 = time.time(); best = None; next_eval = a.eval_every
    ref = evaluate(files, lambda o: np.asarray(label(tt, o)[1]), a.threads, a.eval_lanes); emit('teacher', dict(score=round(O.score(ref), 2), suites=ref))
    def check(steps):
        nonlocal best
        ev = evaluate(files, lambda o: np.asarray(act_s(s, tt, o)), a.threads, a.eval_lanes); v = O.score(ev); f = out / f'student_{steps:010d}.npz'; save_policy(f, jax.tree_util.tree_map(np.asarray, s), teacher, mean, std, dict(steps=steps, teacher=sha(a.teacher))); emit('eval', dict(policy=f.name, score=round(v, 2), suites=ev))
        if best is None or v > best[0]: best = (v, f.name, ev)
        (out / 'result.json').write_text(json.dumps(dict(schema=SCHEMA, best=best[1], best_sha256=sha(out / best[1]), teacher_sha256=sha(a.teacher), eval=best[2], teacher_eval=ref, steps=steps, wall_s=round(time.time() - t0), args={k: str(v) for k, v in vars(a).items()}), indent=2))
    while steps < a.steps and time.time() - t0 < 3600 * a.max_hours:
        lead = np.arange(a.envs) < a.envs * (.1 if a.policy else max(.1, 1 - steps / (.15 * a.steps))); B = [[], [], []]; lost = falls = 0     # teacher drives all robots at first, 10% later
        for _ in range(a.unroll):
            c, u = (np.asarray(x) for x in label(tt, o)); v = np.asarray(act_s(s, tt, o)); [b.append(x) for b, x in zip(B, (o, c, u))]; _, l, f, late, _ = E.step(np.where(lead[:, None], u, v)); lost += int((l & ~lead).sum()); falls += int((f & ~lead).sum()); d = l | f | late; E.reset(d); o = E.observe()[0]
        X = [np.concatenate(b) for b in B]; steps += size; it += 1; info = []
        for _ in range(a.epochs):
            p = rng.permutation(size)
            for ii in np.array_split(p, a.minibatches): s, state, i, ok = update(s, state, tt, *(jp.asarray(x[ii]) for x in X)); info.append([float(z) for z in i]); need(bool(ok), 'STUDENT_NONFINITE')
        if it % 10 == 0: emit('train', dict(steps=steps, sps=round(steps / (time.time() - t0)), code_error=round(float(np.mean(info, 0)[0]), 5), action_error=round(float(np.mean(info, 0)[1]), 5), teacher_share=round(float(lead.mean()), 2), fail_per_1000=round(1000 * (lost + falls) / max(1, (~lead).sum() * a.unroll), 2)))
        if steps >= next_eval: check(steps); next_eval += a.eval_every
    if best is None or not (out / f'student_{steps:010d}.npz').exists(): check(steps)
    q = load_policy(out / best[1]); pol = student_policy(*q, mean, std); kw = dict(seed=9001); final = evaluate(files, pol, a.threads, a.final_lanes, trace=out / 'final_trace.npz', **kw); same = evaluate(files, teacher_policy(teacher, mean, std), a.threads, a.final_lanes, **kw)
    r = json.loads((out / 'result.json').read_text()); r.update(final=final, teacher_final=same, acceptance=accept(final)); (out / 'result.json').write_text(json.dumps(r, indent=2)); emit('final', dict(policy=best[1], suites=final, teacher=same, acceptance=r['acceptance']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('check', 'train', 'eval'))
    for k in ('lp1', 'scene', 'base', 'teacher'): p.add_argument('--' + k, required=True)
    p.add_argument('--policy'); p.add_argument('--out'); f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('threads', int, os.cpu_count()); f('seed', int, 0); f('steps', float, 80e6); f('envs', int, 4096); f('unroll', int, 24); f('epochs', int, 1); f('minibatches', int, 16); f('lr', float, 5e-4); f('action-weight', float, 1.)
    f('eval-every', float, 10e6); f('eval-lanes', int, 64); f('final-lanes', int, 256); f('max-hours', float, 5.); a = p.parse_args()
    if a.command == 'check': a.steps, a.envs, a.unroll, a.minibatches, a.eval_lanes, a.final_lanes, a.eval_every = 2 * 256 * 8, 256, 8, 4, 4, 8, 1e12
    if a.command == 'eval':
        files, mean, std, t = configure(a); q = load_policy(a.policy)
        for k, v in evaluate(files, student_policy(*q, mean, std), a.threads, a.eval_lanes).items(): print('STUDENT_SUITE', k, json.dumps(v), flush=True)
        return
    if not a.out: p.error('train and check need --out')
    train(a)


if __name__ == '__main__': main()
