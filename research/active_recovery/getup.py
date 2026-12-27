#!/usr/bin/env python3
"""Slow get-up policy GU1: tracks a time-stretched clean get-up of BEST_U622 (side -> kneel -> stand, 5 s).

Physics and data file are those of lateral_push.py; the motion file holds the reference and real lying states.
The policy adds a correction to the reference joint angles. It needs only the IMU, the encoders and its own clock.

  python getup.py eval  --data D.npz --motion M.npz --policy P.npz
  python getup.py train --data D.npz --motion M.npz --out DIR --steps 100e6
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
try: from research.active_recovery import lateral_push as lp
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import lateral_push as lp

DT, ACT, OBS, PRIV = .02, 29, 131, 146
PRE, HOLD = 50, 75          # controls before the clock starts (reach the first pose) and after it ends (stand still)
EASE = 35                   # controls to move from the lying pose to the first reference pose
SCALE = .5                  # rad per unit of action


def gains(names):
    """Softer than the U622 gains; each row: name fragments, position gain, velocity gain."""
    rows = ((('hip', 'knee'), 150., 5.), (('waist',), 150., 5.), (('ankle',), 40., 2.), (('shoulder', 'elbow'), 40., 2.), (('wrist',), 20., .5))
    g = [next(r[1:] for r in rows if any(k in n for k in r[0])) for n in names]
    return np.array([x[0] for x in g], np.float32), np.array([x[1] for x in g], np.float32)


class Bodies(lp.Walkers):
    def __init__(self, z, meta, n, threads, variants=1, seed=0):
        super().__init__(z, meta, n, threads, variants, seed); m0 = self.m
        import mujoco as mj
        self.kp, self.kd = gains(self.names); old = np.asarray(meta['kp'], np.float32)
        for m in {id(m): m for m in self.models}.values():
            r = m.actuator_gainprm[:, 0] / old
            m.actuator_gainprm[:, 0] = self.kp * r; m.actuator_biasprm[:, 1] = -self.kp * r; m.actuator_biasprm[:, 2] = -self.kd
            m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
            s = m.sensor('local_linvel_torso').id   # unused -> head position
            m.sensor_type[s] = mj.mjtSensor.mjSENS_FRAMEPOS; m.sensor_objtype[s] = mj.mjtObj.mjOBJ_SITE
            m.sensor_objid[s] = m.site('m1_head_com').id; m.sensor_needstage[s] = mj.mjtStage.mjSTAGE_POS
        self.head0 = 0.


class GetupEnv:
    def __init__(self, W, M, seed=0, train=True):
        self.W, self.n, self.rng, self.train = W, W.n, np.random.default_rng(seed), train
        self.rq, self.rz, self.rg, self.rquat, self.S = (M[k] for k in ('q', 'z', 'g', 'quat', 'starts')); self.T = len(self.rz) - 1
        # after the clock ends the reference blends into the walker's default pose
        self.rv = np.gradient(self.rq, DT, axis=0); n = self.n
        self.t = np.zeros(n, int); self.a = np.zeros((n, ACT), np.float32); self.head = np.zeros(n); self.bank = np.zeros(n, bool)
        self.q0 = np.zeros((n, ACT)); self.phase0 = np.zeros(n, int); self.stats = []; self.w_track = 1.; self.reset(np.ones(n, bool))

    def ref(self):
        k = np.clip(self.t - PRE, 0, self.T); e = np.clip((self.t - PRE - self.T) / 40., 0, 1)[:, None]
        rq = self.rq[k] * (1 - e) + self.W.qdef * e
        u = np.clip(self.t / EASE, 0, 1)[:, None]; u = u * u * (3 - 2 * u); rq = np.where((self.t < PRE)[:, None], self.q0 * (1 - u) + rq * u, rq)   # ease from the lying pose
        return rq, self.rz[k], self.rg[k], k

    def reset(self, m):
        k = int(m.sum())
        if not k: return
        r = self.rng; W = self.W; q = np.zeros((k, 36)); v = np.zeros((k, 35)); b = r.random(k) < (.5 if self.train else 1.)
        s = self.S[r.integers(0, len(self.S), k)]; c = r.integers(0, self.T, k)
        q[:] = s[:, :36]; v[:] = s[:, 36:]; q[:, 7:] += r.uniform(-.1, .1, (k, ACT)) * self.train
        i = ~b; q[i, 2] = self.rz[c[i]] + .015; q[i, 3:7] = self.rquat[c[i]]; q[i, 7:] = self.rq[c[i]] + r.uniform(-.08, .08, (i.sum(), ACT))
        v[i, 6:] = self.rv[c[i]]; q[:, :2] = 0
        W.q[m], W.v[m] = q, v; self.q0[m] = q[:, 7:]; self.t[m] = np.where(b, 0, PRE + c); self.phase0[m] = self.t[m]; self.bank[m] = b
        self.a[m] = 0; self.head[m] = np.nan

    def observe(self, noise=1.):
        W = self.W; R = W.rot(); g = -R[:, 2]; gy = W.sensor('gyro_pelvis'); q, v = W.q[:, 7:], W.v[:, 6:]; rq, rz, rg, k = self.ref(); r = self.rng
        s = np.clip((self.t - PRE) / self.T, -1, 1.5)[:, None]
        n = lambda a, x: x + noise * a * r.uniform(-1, 1, x.shape) if noise else x
        o = np.concatenate([n(.2, gy) * .25, n(.05, g), n(.02, q), n(1.0, v) * .05, self.a, rq, rg, s, np.sin(np.pi * s), np.cos(np.pi * s),
                            np.sin(4 * np.pi * s), np.cos(4 * np.pi * s), (self.t < PRE)[:, None]], 1).astype(np.float32)
        p = np.concatenate([o, W.sensor('local_linvel_pelvis'), W.q[:, 2:3], rz[:, None], W.sensor('local_linvel_torso')[:, 2:], W.sensor('upvector_torso'),
                            np.linalg.norm(W.sensor('left_foot_force'), axis=1)[:, None] / W.weight, np.linalg.norm(W.sensor('right_foot_force'), axis=1)[:, None] / W.weight,
                            W.sensor('accelerometer_torso')[:, 2:], W.sensor('gyro_torso')[:, 2:], (np.linalg.norm(self.a, axis=1) / 5)[:, None], self.bank[:, None]], 1).astype(np.float32)
        return o, p

    def step(self, act):
        W = self.W; act = np.clip(act, -4, 4).astype(np.float32); rq, _, _, _ = self.ref(); target = np.clip(rq + SCALE * act, W.jr[:, 0], W.jr[:, 1])
        bad = W.step(target); self.t += 1; rq, rz, rg, k = self.ref(); q, v = W.q[:, 7:], W.v[:, 6:]; z = W.q[:, 2]; g = -W.rot()[:, 2]
        W.force = np.clip(W.kp * (target - q) - W.kd * v, -W.peak, W.peak)
        h = W.sensor('local_linvel_torso')[:, 2]; hv = np.nan_to_num((self.head - h) / DT); self.head = h.copy()   # head falling speed
        pre = self.t < PRE; hold = self.t > PRE + self.T; dg = (g * rg).sum(1); dz = z - rz
        r = (.40 * np.exp(-((q - rq) ** 2).mean(1) / .08) + .30 * np.exp(-2.5 * (1 - dg)) + .20 * np.exp(-(dz / .10) ** 2)
             + hold * (.3 * np.exp(-(v ** 2).mean(1) / .5) + .3 * np.exp(-8 * (1 - g @ np.array([0, 0, -1.])))))
        slow = np.maximum(np.abs(v) - 4., 0); hit = np.maximum(hv - .4, 0) * (h < .35)
        r = r - .015 * slow.sum(1).clip(0, 40) - .35 * hit.clip(0, 4) - .4 * np.clip((.13 - h) / .05, 0, 1) * (self.t > EASE) - .004 * ((act - self.a) ** 2).sum(1).clip(0, 60) - .0015 * (act ** 2).sum(1) \
            - .10 * np.maximum(np.maximum(W.jr[:, 0] + .05 - q, q - W.jr[:, 1] + .05), 0).sum(1) * 10 - .06 * (np.abs(W.force / W.peak) > .95).sum(1).clip(0, 8) / 8
        self.a = act; late = self.t > np.where(self.bank, PRE + 40, 0)
        fall = bad | (late & ((dg < .35) | (np.abs(dz) > .28))) | (hold & (g[:, 2] > -.8))
        done = self.t >= PRE + self.T + HOLD
        e = fall | done
        if e.any(): self.stats += list(zip(self.phase0[e], fall[e], self.bank[e], self.t[e]))
        return (r * DT * 2 - .5 * fall).astype(np.float32), fall, done & ~fall


def policy_fn(params, norm):
    return lambda o: lp.mlp(np, lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))), params['policy'], np.clip((o - norm['mean_state']) / norm['std_state'], -6, 6))


def evaluate(z, meta, M, params, norm, threads, n=None, fn=None):
    """Deterministic get-ups from the recorded lying states (each used twice), without noise."""
    n = n or 2 * len(M['starts'])
    W = Bodies(z, meta, n, threads); E = GetupEnv(W, M, 5, train=False); s = M['starts'][np.arange(n) % len(M['starts'])]
    W.q[:], W.v[:] = s[:, :36], s[:, 36:]; W.q[:, :2] = 0; W.q[n // 2:, 7:] += np.random.default_rng(1).uniform(-.1, .1, (n - n // 2, ACT)); E.t[:] = 0; E.a[:] = 0; E.head[:] = np.nan; E.q0[:] = W.q[:, 7:]
    fn = fn or policy_fn(params, norm); W.step(W.q[:, 7:], 1); up_t = np.full(n, np.nan); fell = np.zeros(n, bool); head = np.zeros(n, bool); run = np.zeros(n, int); stood = np.zeros(n, bool); vmax = []; hv = []; sat = []; zv = []; z0 = W.q[:, 2].copy()
    for t in range(PRE + E.T + HOLD):
        _, f, _ = E.step(fn(E.observe(0.)[0])); fell |= f; h = E.head.copy(); g = -W.rot()[:, 2]
        up = (W.q[:, 2] > .65) & (g[:, 2] < -.9); head |= (t > PRE) & (W.sensor('local_linvel_torso')[:, 2] < .085); run = np.where(up, run + 1, 0); stood |= run >= 25; up_t = np.where(up & np.isnan(up_t), t * DT, up_t); vmax.append(np.abs(W.v[:, 6:]).max(1)); sat.append((np.abs(W.force / W.peak) > .95).mean(1))
        hv.append(np.where(h < .35, np.nan_to_num((hv_prev - h) / DT) if t else 0., 0.)); hv_prev = h; zv.append((W.q[:, 2] - z0) / DT); z0 = W.q[:, 2].copy()
    end = (W.q[:, 2] > .65) & (g[:, 2] < -.9); ok = stood; V = np.array(vmax)[5:, ok] if ok.any() else np.zeros((1, 1))
    return dict(total=n, stood_half_second=int(stood.sum()), standing_at_end=int(end.sum()), tracked=int((~fell).sum()), head_touched=int(head.sum()), up_time_s=round(float(np.nanmedian(up_t)), 2) if ok.any() else None,
                joint_speed_p50_p95_max=[round(float(np.percentile(V.max(0), p)), 1) for p in (50, 95, 100)], head_down_speed_p90=round(float(np.percentile(np.max(hv[5:], 0), 90)), 2),
                pelvis_rise_p90=round(float(np.percentile(np.max(zv, 0), 90)), 2), torque_saturated=round(float(np.mean(sat)), 4))


def train(a):
    lp.import_jax()
    import jax, jax.numpy as jp, optax
    z, meta = lp.load_data(a.data); M = np.load(a.motion); out = Path(a.out); out.mkdir(parents=True); log = open(out / 'train.jsonl', 'x')
    W = Bodies(z, meta, a.envs, a.threads, variants=16, seed=a.seed); W.step(W.q[:, 7:], 1); E = GetupEnv(W, M, a.seed); rng = np.random.default_rng(a.seed)
    if a.policy: params, norm = load(a.policy)
    else:
        def init(d):
            L = []
            for i, (x, y) in enumerate(zip(d[:-1], d[1:])):
                u, _, v = np.linalg.svd(rng.normal(size=(x, y)), full_matrices=False); last = i == len(d) - 2
                L.append(((u @ v * (.01 if last else 1.4)).astype(np.float32), np.zeros(y, np.float32)))
            return L
        params = dict(policy=init([OBS, 512, 256, 128, ACT]), value=init([PRIV, 512, 256, 128, 1]), logstd=[(np.full(ACT, math.log(a.std), np.float32),)])
        O = []; P = []
        for _ in range(60):
            o, p = E.observe(); O.append(o); P.append(p); _, f, d = E.step(rng.normal(size=(a.envs, ACT)) * a.std); E.reset(f | d)
        O, P = np.concatenate(O), np.concatenate(P); norm = dict(mean_state=O.mean(0), std_state=np.maximum(O.std(0), .05), mean_privileged_state=P.mean(0), std_privileged_state=np.maximum(P.std(0), .05))
        E.stats = []
    params = jax.tree_util.tree_map(jp.asarray, params); nm = {k: jp.asarray(v) for k, v in norm.items()}
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.inject_hyperparams(optax.adam)(learning_rate=a.lr)); state = opt.init(params)
    N = lambda o, k: jp.clip((o - nm['mean_' + k]) / nm['std_' + k], -6, 6)
    mean = lambda p, o: lp.mlp(jp, jax.nn.elu, p['policy'], N(o, 'state')); value = lambda p, o: lp.mlp(jp, jax.nn.elu, p['value'], N(o, 'privileged_state'))[..., 0]
    lpf = lambda mu, ls, u: (-.5 * ((u - mu) / jp.exp(ls)) ** 2 - ls - .919).sum(-1)

    @jax.jit
    def act(p, o, pr, k):
        mu = mean(p, o); ls = p['logstd'][0][0]; u = mu + jp.exp(ls) * jax.random.normal(k, mu.shape); return u, lpf(mu, ls, u), value(p, pr), mu
    vj = jax.jit(value)

    def loss(p, b):
        mu = mean(p, b['o']); ls = p['logstd'][0][0]; ra = jp.exp(lpf(mu, ls, b['u']) - b['lp']); pg = -jp.minimum(ra * b['adv'], jp.clip(ra, .8, 1.2) * b['adv']).mean()
        vl = ((value(p, b['pr']) - b['ret']) ** 2).mean() / b['rv']; kl = (ls - b['ls'] + (jp.exp(2 * b['ls']) + (b['mu'] - mu) ** 2) / (2 * jp.exp(2 * ls)) - .5).sum(-1).mean()
        return pg + .5 * vl - a.entropy * ls.sum(), dict(kl=kl, vl=vl)

    @jax.jit
    def update(p, s, b):
        (_, i), g = jax.value_and_grad(loss, has_aux=True)(p, b); u, s = opt.update(g, s, p); p = optax.apply_updates(p, u)
        p['logstd'] = [(jp.clip(p['logstd'][0][0], math.log(.05), math.log(1.)),)]; return p, s, i

    key = jax.random.PRNGKey(a.seed); o, pr = E.observe(); steps = it = 0; t0 = time.time(); best = None; rate = a.lr; nxt = a.eval_every; mb = a.envs * a.unroll // a.minibatches
    stop = lambda: steps >= a.steps or time.time() - t0 > 3600 * a.max_hours
    while not stop():
        B = {k: [] for k in ('o', 'pr', 'u', 'lp', 'v', 'mu', 'r', 'd')}
        for _ in range(a.unroll):
            key, k = jax.random.split(key); u, l, v, mu = (np.asarray(x) for x in act(params, o, pr, k)); r, fall, tout = E.step(u); d = fall | tout
            if tout.any(): r = r + a.gamma * tout * np.asarray(vj(params, E.observe()[1]))
            for n_, x in zip(B, (o, pr, u, l, v, mu, r, d)): B[n_].append(x)
            E.reset(d); o, pr = E.observe()
        B = {k: np.stack(v) for k, v in B.items()}; last = np.asarray(vj(params, pr)); adv = np.zeros_like(B['r']); g = 0.
        for t in reversed(range(a.unroll)):
            nv = last if t == a.unroll - 1 else B['v'][t + 1]; nd = 1. - B['d'][t]; g = B['r'][t] + a.gamma * nv * nd - B['v'][t] + a.gamma * a.lam * nd * g; adv[t] = g
        ret = adv + B['v']; steps += a.envs * a.unroll; it += 1; F = {k: jp.asarray(B[k].reshape((-1,) + B[k].shape[2:])) for k in ('o', 'pr', 'u', 'lp', 'mu')}
        F['adv'] = jp.asarray(((adv - adv.mean()) / (adv.std() + 1e-6)).ravel()); F['ret'] = jp.asarray(ret.ravel()); X = dict(rv=jp.asarray(max(float(ret.var()), 1e-3)), ls=params['logstd'][0][0]); kls = []
        for _ in range(a.epochs):
            pm = rng.permutation(a.envs * a.unroll)
            for j in range(a.minibatches):
                ii = jp.asarray(pm[j * mb:(j + 1) * mb]); params, state, i = update(params, state, dict({k: v[ii] for k, v in F.items()}, **X)); kls.append(float(i['kl']))
        k = np.mean(kls); rate = float(np.clip(rate * (.8 if k > 1.8 * a.kl else 1.15 if k < .6 * a.kl else 1.), 2e-5, 1e-3)); state[1].hyperparams['learning_rate'] = jp.asarray(rate)
        if it % 10 == 0 or stop():
            s = np.array(E.stats[-3000:], float).reshape(-1, 4); b = s[s[:, 2] > 0] if len(s) else s; E.stats = E.stats[-3000:]
            row = dict(steps=steps, sps=round(steps / (time.time() - t0)), reward=round(float(B['r'].mean() / DT), 3), fail=round(float(s[:, 1].mean()), 3) if len(s) else None, fail_lying=round(float(b[:, 1].mean()), 3) if len(b) else None,
                       end_lying_s=round(float(b[:, 3].mean() * DT), 2) if len(b) else None, lr=round(rate, 6), kl=round(float(k), 4), std=round(float(jp.exp(params['logstd'][0][0]).mean()), 3), vl=round(float(i['vl']), 3))
            log.write(json.dumps(row) + '\n'); log.flush(); print('GETUP_TRAIN', json.dumps(row), flush=True)
        if steps >= nxt or stop():
            nxt += a.eval_every; pn = jax.tree_util.tree_map(np.asarray, params); ev = evaluate(z, meta, M, pn, norm, a.threads); f = out / f'getup_{steps:010d}.npz'; save(f, pn, norm)
            log.write(json.dumps(dict(eval=ev, policy=f.name)) + '\n'); log.flush(); print('GETUP_EVAL', f.name, json.dumps(ev), flush=True); score = (-min(ev['stood_half_second'], int(.985 * ev['total'])), max(ev['head_touched'], int(.03 * ev['total'])), -min(ev['standing_at_end'], int(.95 * ev['total'])), ev['joint_speed_p50_p95_max'][1])
            if best is None or score < best[0]: best = (score, f.name, ev)
            (out / 'result.json').write_text(json.dumps(dict(best=best[1], eval=best[2], steps=steps, wall_s=round(time.time() - t0), args={k: str(v) for k, v in vars(a).items()}), indent=2))
    print('GETUP_BEST', best[1], json.dumps(best[2]), flush=True)


def save(path, params, norm):
    d = {f'{net}__hidden_{i}__{a}': np.asarray(v) for net in ('policy', 'value') for i, l in enumerate(params[net]) for a, v in zip(('kernel', 'bias'), l)}
    with open(path, 'xb') as f: np.savez_compressed(f, logstd=np.asarray(params['logstd'][0][0]), **d, **norm)


def load(path):
    z = np.load(path, allow_pickle=False); p, n = lp.parent_params(z); p['logstd'] = [(z['logstd'],)]; return p, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('train', 'eval'))
    p.add_argument('--data', required=True); p.add_argument('--motion', required=True); p.add_argument('--policy'); p.add_argument('--out'); p.add_argument('--threads', type=int, default=os.cpu_count()); p.add_argument('--seed', type=int, default=0)
    f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('steps', float, 100e6); f('envs', int, 4096); f('unroll', int, 24); f('epochs', int, 5); f('minibatches', int, 8); f('lr', float, 5e-4); f('kl', float, .012); f('std', float, .35)
    f('gamma', float, .985); f('lam', float, .95); f('entropy', float, 2e-4); f('eval-every', float, 5e6); f('max-hours', float, 5.); a = p.parse_args()
    if a.command == 'train':
        if not a.out: p.error('train needs --out')
        return train(a)
    z, meta = lp.load_data(a.data); params, norm = load(a.policy); print('GETUP_EVAL', json.dumps(evaluate(z, meta, np.load(a.motion), params, norm, a.threads)), flush=True)


if __name__ == '__main__': main()
