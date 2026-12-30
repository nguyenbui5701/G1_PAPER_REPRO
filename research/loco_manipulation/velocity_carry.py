#!/usr/bin/env python3
"""LM2-A V8.2: the V8.1 student with a better estimate of the robot's own linear velocity, trained further by PPO.

V8.1 passes 22 of 23 gates; it still loses the object when pushed while standing. After a push of 0.5 m/s the linear estimator
of V8.0 is wrong by almost the whole push for 100 ms. The teacher reads the true velocity from its object view: with the
estimate in its place it keeps 20 instead of 52 of 63 stable objects. So the student reacts late because it notices the push late.

Here a small network estimates the three linear velocities from the same 16 late sensor frames and 16 actions. It sees nothing
new. All other values stay with the linear maps, which this policy was trained on. The network is fitted at the start of a run
with the robot driven by its own estimates, half of the robots with the exploration noise of PPO, then fixed and stored in the
policy file. Then PPO (smaller batches, more updates) and calibration as in V8.1; environment, reward, camera, delays and gates are unchanged.

  python velocity_carry.py check | train | eval --lp1 P --scene DIR --base V62 --teacher V80T --policy V81S --out DIR
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_carry as F
D, O, T, C = F.D, F.O, F.T, F.C
from tray_carry import need

AFTER = (0, 1, 2, 4, 6, 9, 14)      # controls after a push, for the report


class Maps(list):
    """The linear maps of V8.0 with the velocity network attached."""
    def __init__(self, linear, net): super().__init__(linear); self.net = net


def swish(xp, x): return x / (1 + xp.exp(-xp.clip(x, -60, 60)))


def velocity(xp, net, rows, late): return T.mlp(lambda x: swish(xp, x), net, xp.concatenate([rows, late], 1))


class Carry(D.Carry):
    def own(self, o, f):
        o = super().own(o, f); net = getattr(D.LINEAR, 'net', None)
        if net is not None: o[:, :3] = velocity(np, net, self.rows, np.eye(D.DELAYS, dtype=np.float32)[self.late])
        return o


def collect(files, policy, noise, n, steps, threads, seed):
    """On-policy data: sensor rows, delay, true velocity, controls since the last push, the estimate used."""
    E = Carry(files, n, threads, seed); E.level = 1.; E.reset(np.ones(n, bool)); rng = np.random.default_rng(seed); since = np.full(n, 999); B = [[] for _ in range(5)]; failed = 0; loud = (np.arange(n) % 2 == 0)[:, None] * noise
    for _ in range(steps):
        o = E.observe()[0]; [b.append(x) for b, x in zip(B, (E.rows.astype(np.float16), E.late.copy(), E.true[:, :3].copy(), since.copy(), o[:, :3].copy()))]
        due = E.t == E.next_push; u = np.arctanh(np.clip(policy(o), -.999999, .999999)); _, l, f, late, _ = E.step(np.tanh(u + loud * rng.normal(size=u.shape)).astype(np.float32)); d = l | f | late; failed += int((l | f).sum()); since = np.where(due, 0, since + 1); E.reset(d); since[d] = 999
    return [np.concatenate(b) for b in B], 1000 * failed / n / steps


def errors(guess, true, since):
    e = ((guess[:, :2] - true[:, :2]) ** 2).sum(1); r = lambda m: round(float(np.sqrt(e[m].mean())), 3) if m.any() else None
    return dict(all=r(since >= 0), calm=r(since > 60), **{f'{20 * (k + 1)}ms': r(since == k) for k in AFTER})


def fit(files, policy, noise, threads, seed=0, n=768, steps=400, rounds=3, updates=15000, batch=2048):
    jax = T.import_jax(); import jax.numpy as jp, optax
    r = np.random.default_rng(seed); w = lambda a, b: ((r.normal(size=(a, b)) / np.sqrt(a)).astype(np.float32), np.zeros(b, np.float32)); net = [w(D.FRAMES * D.ROW + D.DELAYS, 512), w(512, 256), w(256, 3)]; linear = list(D.LINEAR); data = None; one = np.eye(D.DELAYS, dtype=np.float32)
    def loss(p, x, d, y, k): return (((velocity(jp, p, x, d) - y) ** 2).sum(1) * k).mean()
    for i in range(rounds):
        x, rate = collect(files, policy, noise, n, steps, threads, seed + 400 + i); data = x if data is None else [np.concatenate(z) for z in zip(data, x)]; X, L, Y, S, _ = data
        opt = optax.adamw(optax.cosine_decay_schedule(1e-3 if i == 0 else 5e-4, updates, .02), weight_decay=1e-3); p = jax.tree_util.tree_map(jp.asarray, net); state = opt.init(p)
        @jax.jit
        def update(p, state, x, d, y, k): v, g = jax.value_and_grad(loss)(p, x.astype(jp.float32), d, y, k); u, state = opt.update(g, state, p); return optax.apply_updates(p, u), state, v
        for _ in range(updates): j = r.integers(0, len(X), batch); p, state, v = update(p, state, X[j], one[L[j]], Y[j], np.where(S[j] < 25, 3., 1.).astype(np.float32))
        need(np.isfinite(float(v)), 'VELOCITY_FIT'); net = jax.tree_util.tree_map(np.asarray, p); D.LINEAR = Maps(linear, net); print('VELOCITY_FIT', json.dumps(dict(round=i, rows=len(X), loss=round(float(v), 5), fail_per_1000=round(rate, 2))), flush=True)
    (X, L, Y, S, used), rate = collect(files, policy, 0 * noise, max(64, n // 2), steps, threads, seed + 450); X = X.astype(np.float32); old = np.zeros_like(Y)
    for k in range(D.DELAYS): m = L == k; old[m] = (X[m] @ linear[k][0] + linear[k][1])[:, :3]
    report = dict(linear=errors(old, Y, S), network=errors(used, Y, S), fail_per_1000=round(rate, 2)); print('VELOCITY_TEST', json.dumps(report), flush=True); return report


def attach(path):
    """Use this environment, and the network stored in the file if there is one."""
    D.Carry = C.ENV = Carry; z = np.load(path, allow_pickle=False); n = sum(k.startswith('velocity__') and k.endswith('__w') for k in z.files)
    if n: D.LINEAR = Maps(D.LINEAR, [(z[f'velocity__{i}__w'], z[f'velocity__{i}__b']) for i in range(n)])
    return bool(n)


def configure(a):
    out = _configure(a)
    if not attach(a.policy):
        p = F.load(a.policy); noise = np.exp(np.clip(p['log_std'], *np.log(T.STD_RANGE))); small = dict(n=64, steps=40, rounds=2, updates=20, batch=256) if a.command == 'check' else {}
        a.velocity_report = fit(out[0], F.bind(p, out[1], out[2]), noise, a.threads, a.seed, **{**small, **getattr(a, 'fit', {})})
    return out


_configure = D.configure


def main(): D.configure = configure; F.main(envs=1024, minibatches=8, critic_warmup=20, steps=120e6)     # 3600 updates of 33 k steps; V8.1 made 1100 of 131 k


if __name__ == '__main__': main()
