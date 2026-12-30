#!/usr/bin/env python3
"""Evaluate finished policies with the protocol of SteadyTray (arXiv 2603.10306), Table II and the push and shape sweeps.

20 s episodes; the command is zero for 1 s and drawn again every 10 s. Tasks: command tracking, robot pushes, object pushes, a
push every 5 s. Success: the object is upright on the tray and the robot stands for the whole episode. The paper pushes with
forces of unstated size; here the speed jumps by its training ranges (robot +-0.5 m/s per axis, object +-0.3 m/s and rad/s).
All policies run in the environment of V8.0: late sensors (0 to 40 ms), no measured linear velocity.

  python compare_carry.py --lp1 P --scene DIR --base V62 --teacher V80T --policy V81S --before V80S --out result.json
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import velocity_carry as V
F = V.F
D, O, T, C = F.D, F.O, F.T, F.C

TASKS = ('command', 'push_robot', 'push_object')


def run(files, policy, linear, n, threads, task, seed=9301, steps=1000, shove=None):
    """`shove`: (speed, angle) arrays for a single robot push at 5 s instead of the task's pushes, walking at 0.3 m/s."""
    D.LINEAR = linear; E = D.Carry(files, n, threads, seed, tray=(.2, .4), grip=(.8, .8), vary=False); E.level = 1.; r = np.random.default_rng(seed); draw = lambda: E.command(n) if shove is None else np.tile((.3, 0., 0.), (n, 1))
    E.fixed = np.zeros((n, 3)); E.reset(np.ones(n, bool)); E.start[:] = 0; why = np.zeros(n, int); end = np.full(n, steps); K = dict(lin=np.zeros(n), ang=np.zeros(n), grav=np.zeros(n)); late = E.late.copy()
    for t in range(steps):
        if t == 50 or (t == 500 and shove is None): E.want = draw(); E.start[:] = -100      # step change, no ramp
        if shove is not None and t == 250: E.v[:, 0] += shove[0] * np.cos(shove[1]); E.v[:, 1] += shove[0] * np.sin(shove[1])
        elif shove is None and t % 250 == 249:
            if task == 'push_robot': E.v[:, :2] += r.uniform(-.5, .5, (n, 2))
            if task == 'push_object': E.v[:, 41:43] += r.uniform(-.3, .3, (n, 2)); E.v[:, 44:46] += r.uniform(-.3, .3, (n, 2))
        _, lost, fall, _, k = E.step(policy(E.observe()[0])); new = (why == 0) & (lost | fall); why[new] = np.where(fall[new], 2, 1); end[new] = t; ok = why == 0
        K['lin'] += ok * np.linalg.norm(k['err'][:, :2], axis=1); K['ang'] += ok * np.abs(k['err'][:, 2]); K['grav'] += ok * np.sin(np.radians(np.minimum(k['otilt'], 90)))
        if (~ok).any(): E.q[~ok], E.v[~ok], E.w[~ok] = E.q0, 0, 0
    m = np.maximum(end, 1); return why, {k: v / m for k, v in K.items()}, E.spec[E.which], late


def table(files, policies, n, threads, emit, steps=1000):
    out = {}
    for name, (policy, linear) in policies.items():
        out[name] = {}; shape = []
        for task in TASKS:
            why, K, spec, late = run(files, policy, linear, n, threads, task, steps=steps); ok = why == 0; h = int(ok.sum()); shape.append((task, ok, spec[:, 0] / spec[:, 1]))
            out[name][task] = dict(success=round(100 * h / n, 1), wilson=[round(100 * x, 1) for x in T.wilson(h, n)], falls=int((why == 2).sum()), n=n, lin=round(float(K['lin'].mean()), 3), ang=round(float(K['ang'].mean()), 3), grav_xy=round(float(K['grav'].mean()), 3),
                                    by_delay=[round(100 * float(ok[late == d].mean()), 1) for d in range(D.DELAYS)]); emit(name, task, out[name][task])
        ok, x = shape[0][1], shape[0][2]; out[name]['success_by_radius_over_height'] = {f'{a:.2f}-{b:.2f}': [int(ok[(x >= a) & (x < b)].sum()), int(((x >= a) & (x < b)).sum())] for a, b in ((.1, .15), (.15, .2), (.2, .3), (.3, .45), (.45, .61))}; emit(name, 'shape', out[name]['success_by_radius_over_height'])
    return out


def sweep(files, policies, threads, emit, speeds=(.2, .4, .6, .8), lanes=16, steps=500):
    out = {}; a, s, _ = np.meshgrid(np.arange(8) * math.pi / 4, speeds, np.arange(lanes), indexing='ij')
    for name, (policy, linear) in policies.items():
        why = run(files, policy, linear, a.size, threads, None, steps=steps, shove=(s.ravel(), a.ravel()))[0].reshape(a.shape); out[name] = {f'{v} m/s': dict(success=[int((why[i, j] == 0).sum()) for i in range(8)], falls=int((why[:, j] == 2).sum()), lanes_per_direction=lanes) for j, v in enumerate(speeds)}; emit(name, 'sweep', out[name])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('lp1', 'scene', 'base', 'teacher', 'policy', 'out'): p.add_argument('--' + k, required=True)
    p.add_argument('--before', help='an older student to compare with'); p.add_argument('--quick', action='store_true', help='test run'); p.add_argument('--threads', type=int, default=os.cpu_count()); p.add_argument('--lanes', type=int, default=256); p.add_argument('--sweep-lanes', type=int, default=16); a = p.parse_args(); a.command, a.seed, a.envs = 'eval', 0, 0
    files, m, s, t = D.configure(a); fitted = D.LINEAR; V.attach(a.policy); student = F.policy(a.policy, m, s); own = D.LINEAR; b = T.load_policy(a.base); base = lambda o: np.tanh(T.latent(np, b, o[:, :T.OBS], m, s)); t0 = time.time()
    quick = dict(n=48, steps=60, rounds=2) if a.quick else dict(n=960); P = dict(base=(base, D.fit_linear(files, base, a.threads, 3, **quick)), teacher=(C.teacher_policy(t, m, s), fitted), student=(student, own))
    if a.before: P['student_before'] = (F.policy(a.before, m, s), fitted)
    def emit(*x): print('COMPARE', *x[:2], json.dumps(x[2]), f'{time.time() - t0:.0f}s', flush=True)
    r = dict(files={k: T.sha(getattr(a, k)) for k in ('base', 'teacher', 'policy')}, table=table(files, P, a.lanes, a.threads, emit, 100 if a.quick else 1000), sweep=sweep(files, {k: P[k] for k in ('base', 'teacher', 'student')}, a.threads, emit, lanes=a.sweep_lanes, steps=300 if a.quick else 500)); Path(a.out).write_text(json.dumps(r, indent=2))


if __name__ == '__main__': main()
