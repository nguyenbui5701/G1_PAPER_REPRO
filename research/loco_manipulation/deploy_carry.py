#!/usr/bin/env python3
"""LM2-A V8.0: the V7.1 task without the robot's linear velocity and with 0 to 40 ms of loop delay.

V7.1 fails when the linear velocity input is removed or commands act 40 ms late. A real G1 measures no linear velocity and
always has some delay. Here sensor frames are 0, 1 or 2 controls old when the policy gets them and hold no linear velocity. The
actions already sent are known, so delaying the sensors or the commands is the same problem. The delay is fixed per episode and
told to the estimator: on the robot it is measured once and set.

The estimator is one linear map per delay from 16 sensor frames and 16 actions to the present state. It is fitted at the start of
a run with the robot driven by its own estimates, then fixed.

Stage `teacher`: the V7.1 teacher (true object) is trained further by PPO on these estimates; it never met delay before.
Stage `student`: the V7.1 student (camera) is trained further by DAgger from the new teacher. student_carry.py does the training.

  python deploy_carry.py check | train | eval --stage teacher | student --lp1 P.npz --scene DIR --base V62.npz --teacher V71T.npz --policy V71S.npz --out DIR
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import student_carry as C
O, T = C.O, C.T
from tray_carry import need

SCHEMA = 'IARL_LM2_A_V80_DEPLOYABLE_1'
SEEN = O.SEEN                                   # estimated: linear velocity, gyro, gravity, joint angles and speeds
SENSED = np.r_[3:9, 12:70]                      # measured: the same without linear velocity
FRAMES, LATE, DELAYS = 16, (0, 2), 3            # controls
ROW = len(SENSED) + T.ACT                       # sensors and the action of one control
LINEAR = None                                   # [(weights, offset)] per delay
MEAN = STD = None
LIMITS = dict(stand=.95, walk02=.90, walk04=.90, turn=.85, side=.85, kick=.70, stand_push=.55, walk04_push=.35)     # stable objects
WHOLE = dict(stand=.80, walk02=.65, walk04=.65)                                                                    # all objects


class Carry(C.Carry):
    """student_carry.Carry whose 103 own values are estimates from late sensors. Without LINEAR they are the true state."""

    def __init__(self, files, n, threads, seed=0, **kw):
        self.late = np.zeros(n, int); self.raw = np.zeros((n, FRAMES + LATE[1], len(SENSED)), np.float32); self.sent = np.zeros((n, FRAMES, T.ACT), np.float32); super().__init__(files, n, threads, seed, **kw)

    @staticmethod
    def settle(files, threads, seed, n=128):
        """As in object_carry, but keeps this estimator's sensor and action history."""
        E = T.Carry(files, n, threads, seed + 5, reset_vel=.1); E.fixed = np.zeros((n, 3)); E.reset(np.ones(n, bool)); keep, ok, h = [], np.ones(n, bool), O.History(n); x, a_ = np.zeros((n, FRAMES + LATE[1], len(SENSED)), np.float32), np.zeros((n, FRAMES, T.ACT), np.float32)
        for t in range(150):
            o = E.observe()[0]; x = np.roll(x, 1, 1); x[:, 0] = o[:, SENSED]; a = O.SETTLE(O.estimate(O.ESTIMATOR, h, o)[0]); h.acted(a); a_ = np.roll(a_, 1, 1); a_[:, 0] = a; _, lost, fall, _, k = E.step(a); ok &= ~(lost | fall)
            if t >= 100 and t % 7 == 0: keep.append(({z: getattr(E, z).copy() for z in ('q', 'v', 'w', 's', 'seen', 'last', 'err', 't', 'dphase')} | dict(hx=h.x.copy(), ha=h.a.copy(), sx=x.copy(), sa=a_.copy()), k['tilt'] < 6))
        good = np.concatenate([ok & g for _, g in keep]); need(good.sum() >= 100, 'SETTLE'); return {z: np.concatenate([d[z] for d, _ in keep])[good] for z in keep[0][0]}

    def reset(self, m):
        super().reset(m)
        if m.any() and self.ready: P, j = self.pool62, self.picked; self.raw[m], self.sent[m] = P['sx'][j], P['sa'][j]; self.late[m] = self.rng.integers(LATE[0], LATE[1] + 1, int(m.sum()))

    def step(self, action):
        out = super().step(action); self.sent = np.roll(self.sent, 1, 1); self.sent[:, 0] = action; return out

    def own(self, o, f):
        """Replace everything measurable in `o` by the estimate; call once per control."""
        n = self.n; self.raw = np.roll(self.raw, 1, 1); self.raw[:, 0] = o[:, SENSED]; x = self.raw[np.arange(n)[:, None], self.late[:, None] + np.arange(FRAMES)]
        self.rows = np.concatenate([(x - MEAN[SENSED]) / STD[SENSED], self.sent], 2).clip(-8, 8).reshape(n, -1).astype(np.float32); self.true = f['o'][:, SEEN].astype(np.float32); o = o.copy()
        if LINEAR is None: o[:, SEEN] = self.true
        else:
            for k, (w, b) in enumerate(LINEAR): m = np.flatnonzero(self.late == k); o[np.ix_(m, SEEN)] = self.rows[m] @ w + b
        return o

    def estimated(self, f): o, p = T.Carry.observe(self, f); return self.own(o, f), p


def fit_linear(files, drive, threads, seed=0, n=480, steps=350, rounds=4):
    """Ridge regression to the true state, one per delay. After the first round the estimate itself drives the robot through the
    teacher: an estimator fitted only on states of an ideal controller fails in the loop."""
    global LINEAR; LINEAR = None; G = [0.] * DELAYS; H = [0.] * DELAYS; names = dict(linvel=slice(0, 3), gyro=slice(3, 6), gravity=slice(6, 9), q=slice(9, 38), qd=slice(38, 67))
    for r in range(rounds):
        E = Carry(files, n, threads, seed + 200 + r); E.level = 1.; E.reset(np.ones(n, bool)); X = [[] for _ in range(DELAYS)]; Y = [[] for _ in range(DELAYS)]; err = []; failed = 0
        for i in range(steps):
            o = E.observe()[0]; err.append(((o[:, SEEN] - E.true) ** 2).mean(0))
            for k in range(DELAYS): m = E.late == k; X[k].append(E.rows[m]); Y[k].append(E.true[m])
            _, l, f, late, _ = E.step(drive(o)); failed += int((l | f).sum()); E.reset(l | f | late)
        W = []
        for k in range(DELAYS):
            x = np.concatenate(X[k]).astype(np.float64); x = np.c_[x, np.ones(len(x))]; G[k] = .5 * G[k] + x.T @ x / len(x); H[k] = .5 * H[k] + x.T @ np.concatenate(Y[k]) / len(x); w = np.linalg.solve(G[k] + 1e-4 * np.eye(len(G[k])), H[k]); W.append((w[:-1].astype(np.float32), w[-1].astype(np.float32)))
        LINEAR = W; e = np.sqrt(np.mean(err, 0)); print('DEPLOY_LINEAR', json.dumps(dict(round=r, fail_per_1000=round(1000 * failed / n / steps, 2), error={k: round(float(np.sqrt((e[v] ** 2).mean())), 4) for k, v in names.items()})), flush=True)
    need(all(np.isfinite(w).all() for w, _ in LINEAR), 'LINEAR_FIT'); return LINEAR


def configure(a):
    """V7.1 configuration, longer camera delays, this environment, and the fitted estimator (stored with the teacher's frozen parts)."""
    global MEAN, STD, LINEAR; files, mean, std, t = C.configure(a); MEAN, STD = mean, std; C.ENV, C.SCHEMA, C.LIMITS, C.WHOLE = Carry, SCHEMA, LIMITS, WHOLE; C.DELAY = (2, 5 + LATE[1])
    z = np.load(a.policy, allow_pickle=False)
    if 'linear__0__w' in z.files: LINEAR = [(z[f'linear__{k}__w'], z[f'linear__{k}__b']) for k in range(DELAYS)]
    else: fit_linear(files, C.teacher_policy(t, mean, std), a.threads, a.seed, **(dict(steps=60, rounds=2, n=240) if a.command == 'check' else dict(n=1536 if a.envs >= 2048 else 480)))
    return files, mean, std, dict(t, linear=LINEAR)


class TeacherCarry(Carry):
    def observe(self, f=None): o, p = super().observe(f); return o[:, :T.OBS + O.OBJ], p


def teacher_task(a):
    """object_carry as a PPO task with the late, estimated own state."""
    configure(a); X = SimpleNamespace(**vars(O)); X.Carry = TeacherCarry; X.evaluate = lambda *q, **k: O.evaluate(*q, **dict(dict(make=TeacherCarry), **k)); X.start_params = lambda a, lp1: (O.load_policy(a.teacher), T.sha(a.teacher))
    X.hard_tests = lambda files, policy, a: {f'{k}_varied': X.evaluate(files, policy, a.threads, a.final_lanes // 2, seed=9101, tray=(.3, .7), suites={k: O.SUITES[k]}, vary=True)[k] for k in ('walk04', 'walk04_push')}; return X


def by_delay(files, policy, a, lanes):
    global LATE; keep, out = LATE, {}
    for k in range(DELAYS): LATE = (k, k); out[f'{20 * k}ms'] = C.evaluate(files, policy, a.threads, lanes, seed=9201, suites={q: O.SUITES[q] for q in ('stand', 'walk04')})
    LATE = keep; return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('check', 'train', 'eval'))
    for k in ('lp1', 'scene', 'base', 'teacher', 'policy'): p.add_argument('--' + k, required=True)
    p.add_argument('--stage', choices=('teacher', 'student'), required=True); p.add_argument('--out'); f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('threads', int, os.cpu_count()); f('seed', int, 0); f('steps', float, 100e6); f('envs', int, 4096); f('unroll', int, None); f('epochs', int, None); f('minibatches', int, 16); f('lr', float, 3e-4); f('action-weight', float, 1.)
    f('eval-every', float, 10e6); f('eval-lanes', int, 64); f('final-lanes', int, 256); f('max-hours', float, 6.);
    f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('keep', float, .02); f('critic-warmup', int, 5); f('level', float, 1.); f('raise-below', float, 4.); a = p.parse_args(); ppo = a.stage == 'teacher'
    a.unroll, a.epochs = a.unroll or (48 if ppo else 24), a.epochs or (4 if ppo else 1)
    if a.command == 'check': a.steps, a.envs, a.unroll, a.minibatches, a.eval_lanes, a.final_lanes, a.eval_every, a.critic_warmup = 2 * 256 * 8, 256, 8, 4, 4, 8, 1e12, 1
    if a.command == 'eval':
        files, mean, std, t = configure(a)
        for k, v in C.evaluate(files, C.student_policy(C.load_policy(a.policy)[0], t, mean, std), a.threads, a.eval_lanes).items(): print('DEPLOY_SUITE', k, json.dumps(v), flush=True)
        return
    if not a.out: p.error('train and check need --out')
    if ppo: T.train(a, teacher_task(a)); np.savez(Path(a.out) / 'estimator.npz', **{f'{k}_{q}': x for k, l in enumerate(LINEAR) for q, x in zip('wb', l)}); return
    C.train(a, configure); out = Path(a.out); r = json.loads((out / 'result.json').read_text()); s, t = C.load_policy(out / r['best']); z = np.load(out / r['best'])
    r['by_delay'] = by_delay(T.load_scene(a.scene), C.student_policy(s, t, z['mean'], z['std']), a, max(4, a.final_lanes // 4)); (out / 'result.json').write_text(json.dumps(r, indent=2)); print('DEPLOY_BY_DELAY', json.dumps(r['by_delay']), flush=True)


if __name__ == '__main__': main()
