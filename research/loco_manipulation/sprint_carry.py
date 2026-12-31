#!/usr/bin/env python3
"""LM2-A V8.3: average the V8.1 and V8.2 checkpoints, then short PPO trials that must earn their continuation.

V8.2 trained 120 M steps and was best at 10 M: the reward stayed flat and the checkpoints moved around at random. Two changes.
1. Blend. The mean of the weights of such checkpoints removes part of the random movement and needs no training. Several means
   are compared on a selection seed and the best one is the start. The results of V8.1 and V8.2 are measured on the same seed.
2. Sprints. Every training variant gets 10 M steps and a report of what happens after a push. The best one continues only if it
   beats the start by MARGIN points; it stops after PATIENCE blocks without a new best.
Every policy that is evaluated or saved in a sprint is an average over the recent updates. Selection uses seed 8301 with 256
robots per suite; the gates of V8.0 are judged once at the end on seed 9001.

  python sprint_carry.py check | train --lp1 P --scene DIR --base V62 --teacher V80T --policy V82_START --v81 DIR --v82 DIR --out DIR
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import velocity_carry as V
F, D, O, T, C = V.F, V.D, V.O, V.T, V.C
from tray_carry import need, sha

SEED, MARGIN, PATIENCE = 8301, 30, 2          # 2048 robots: two equal policies differ by about 20
NOISE = np.r_[np.full(15, .3), np.full(14, .02)]
VARIANTS = dict(large=dict(), reward=dict(reward=True), pushes=dict(push=(50, 100)), quiet=dict(quiet=True))     # all with batches of 131 k as in V8.1, which did improve


def points(ev):
    """Stable objects kept, minus 2 per fall, minus the robots of a suite in proportion to its speed error, as in tray_carry.score."""
    return sum(r['stable'][0] - 2 * r['falls'] - r['stable'][1] * min(1., float(np.abs(r.get('mean_error', [1, 1, 1])).sum())) for r in ev.values())


class Pushed(V.Carry):
    """Training only: robot pushes every 1 to 2 s instead of 2 to 4 s."""
    def __init__(self, *a, **k): super().__init__(*a, **k); self.push_every = (50, 100)


def hub(x): return np.where(x <= 1, x, 2 * np.sqrt(np.maximum(x, 1)) - 1)


class FreeTray(V.Carry):
    """Training only: no price for moving the tray, as in the last stage of the paper, which switches off its tray speed terms. A tray that
    follows a tipping object must accelerate; our acceleration price is then about as large as the reward for the object."""
    def free(self, action):
        before = self.before[:, :2].copy(); r, lost, fall, late, k = D.Carry.step(self, action); f = self.features(); jerk = ((self.v[:, 35:37] - before) ** 2).sum(1) / T.DT ** 2
        free = .3 * hub(jerk) + .2 * hub((f['tv'][:, :2] ** 2).sum(1) / .15 ** 2) - .3 * np.exp(-(f['tw'][:, :2] ** 2).sum(1)); return np.where(lost | fall, r, r + T.DT * free).astype(np.float32), lost, fall, late, k

    step = free


def push_report(files, policy, threads, n=512, seed=8401, speed=.5):
    """One push of a standing robot: how many stable objects stay, why the others are lost, how far they lean on average."""
    E = V.Carry(files, n, threads, seed, tray=(.2, .4), grip=(.8, .8), vary=False); E.level = 1.; E.fixed = np.zeros((n, 3)); E.reset(np.ones(n, bool)); a = np.random.default_rng(seed).uniform(0, 2 * np.pi, n); why = np.zeros(n, int); when = np.zeros(n); tilt = []; keep = O.tip_angle(E.spec)[E.which] >= O.STABLE
    for t in range(200):
        if t == 100: E.v[:, 0] += speed * np.cos(a); E.v[:, 1] += speed * np.sin(a); keep &= why == 0
        _, lost, fall, _, k = E.step(policy(E.observe()[0])); c = np.where(fall, 1, np.where(k['gone'] & (k['otilt'] > O.GONE['tilt']), 2, np.where(lost, 3, 0))); new = (why == 0) & (c > 0); why[new] = c[new]; when[new] = 20 * (t - 99); tilt.append(np.where(why == 0, k['otilt'], np.nan))
    tilt = np.array(tilt)[:, keep]; count = lambda i: int((keep & (why == i)).sum()); lean = lambda i, j: round(float(np.nanmean(tilt[100 + i:100 + j])), 2); gone = keep & (why > 0)
    return dict(stable=int(keep.sum()), kept=count(0), fell=count(1), tipped=count(2), other=count(3), lost_after_ms=float(np.median(when[gone])) if gone.any() else None, lean_deg={'0-60ms': lean(0, 3), '60-120ms': lean(3, 6), '120-220ms': lean(6, 11), '220-420ms': lean(11, 21)})


def blend(paths):
    q = [F.load(p) for p in paths]; o = dict(q[0])
    for k in ('frame', 'student', 'film', 'residual'): o[k] = [tuple(np.mean([x[k][i][j] for x in q], 0).astype(np.float32) for j in (0, 1)) for i in range(len(q[0][k]))]
    return o


def candidates(a):
    step = lambda p: int(p.stem.split('_')[1]) / 1e6; new = sorted(Path(a.v82).glob('tray_*.npz'), key=step); old = [p for p in sorted(Path(a.v81).glob('tray_*.npz'), key=step) if step(p) >= 89]
    need(len(new) == 13 and len(old) == 7, 'CHECKPOINTS'); return dict(v82_start=new[:1], v82_best=[new[1]], v82_mean=new, v82_early=new[:4], v81_mean=old, both=old + new[:7])


def sprint(a, start, name, limit, base, folder=None, trial=True):
    """One variant. A trial ends after one block. Returns the best file and the points of all blocks."""
    v = VARIANTS[name]; b = copy.copy(a); b.policy = str(start); b.out = str(Path(a.out) / (folder or name)); b.average = .97; b.seed = a.seed + 10 + list(VARIANTS).index(name); X = F.task(b); seen = []
    if v.get('push'): X.Carry = Pushed
    if v.get('reward'): X.Carry = FreeTray
    if v.get('quiet'):
        X.STD_RANGE = np.minimum(T.STD_RANGE[0], NOISE), np.minimum(T.STD_RANGE[1], NOISE); b.lr_min, b.lr_start = 1e-6, 1e-5
    X.score = points; judge = X.evaluate; X.evaluate = lambda *q, **k: judge(*q, **dict(dict(seed=SEED), **k))
    def evaluate(*q, **k):
        if not seen: seen.append(base['points']); return base['ev']          # step 0 is the start itself, already measured
        ev = X_eval(*q, **k); seen.append(points(ev)); return ev
    X_eval, X.evaluate = X.evaluate, evaluate
    def stop(steps):
        if len(seen) == 1: return False
        gain = seen[-1] - seen[0]; late = len(seen) - 1 - int(np.argmax(seen)); done = trial or late >= PATIENCE; print('SPRINT_BLOCK', json.dumps(dict(variant=name, steps=steps, points=round(seen[-1], 1), gain=round(gain, 1), decision='stop' if done else 'continue')), flush=True); return done
    X.stop = stop; b.steps = limit; best = T.train(b, X); return best, max(seen), seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('check', 'train'))
    for k in ('lp1', 'scene', 'base', 'teacher', 'policy', 'v81', 'v82', 'out'): p.add_argument('--' + k, required=True)
    f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d); f('threads', int, os.cpu_count()); f('seed', int, 0); f('steps', float, 50e6); f('envs', int, 4096); f('unroll', int, 32); f('epochs', int, 4); f('minibatches', int, 16); f('eval-every', float, 10e6); f('eval-lanes', int, 256); f('final-lanes', int, 256); f('max-hours', float, 2.); f('margin', float, MARGIN)
    f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('keep', float, .02); f('critic-warmup', int, 10); f('level', float, 1.); f('raise-below', float, 4.); a = p.parse_args(); size = a.envs * a.unroll
    if a.command == 'check': a.envs, a.unroll, a.minibatches, a.eval_lanes, a.final_lanes, a.critic_warmup, a.margin = 256, 8, 4, 4, 8, 1, -1e9; size = 2048; a.eval_every, a.steps = 2 * size, 4 * size
    need('velocity__0__w' in np.load(a.policy, allow_pickle=False).files, 'V82_START_NEEDED'); D.configure = V.configure; out = Path(a.out); out.mkdir(parents=True); files, mean, std, _ = D.configure(a); table = {}; t0 = time.time(); meta = dict(steps=0, level=1., start=sha(a.policy), teacher=sha(a.teacher))
    net, reference = D.LINEAR, {}
    for name, d in (('V8.1', a.v81), ('V8.2', a.v82)):      # the finished results on the same seed, to compare with; never chosen
        f = Path(d) / 'student.npz'; D.LINEAR = net if 'velocity__0__w' in np.load(f, allow_pickle=False).files else list(net); ev = C.evaluate(files, F.policy(f, mean, std), a.threads, a.eval_lanes, seed=SEED); reference[name] = dict(points=round(points(ev), 1), file=sha(f), suites=ev)
        print('REFERENCE', name, round(points(ev), 1), json.dumps({k: (v['stable'], v['falls']) for k, v in ev.items()}), flush=True)
    D.LINEAR = net; todo = candidates(a); todo = {k: todo[k] for k in ('v82_start', 'both')} if a.command == 'check' else todo
    for name, paths in todo.items():
        q = blend(paths); ev = C.evaluate(files, F.bind(q, mean, std), a.threads, a.eval_lanes, seed=SEED); table[name] = dict(points=round(points(ev), 1), files=[sha(x) for x in paths], ev=ev)
        print('BLEND', name, len(paths), round(points(ev), 1), json.dumps({k: (v['stable'], v['falls']) for k, v in ev.items()}), f'{time.time() - t0:.0f}s', flush=True)
    name = max(table, key=lambda k: table[k]['points']); start = best = out / f'blend_{name}.npz'; base = table[name]; F.save(start, blend(todo[name]), mean, std, dict(meta, blend=base['files'])); top = base['points']; runs = {}; print('BLEND_CHOSEN', name, top, flush=True)
    def report(who, f): z = push_report(files, F.policy(f, mean, std), a.threads, 64 if a.command == 'check' else 512); print('AFTER_PUSH', who, json.dumps(z), flush=True); return z
    pushed = dict(start=report('start', start)); trials = {}
    for v in VARIANTS:
        _, _, seen = sprint(a, start, v, a.steps, base); last = sorted((out / v).glob('tray_*.npz'))[-1]; trials[v] = (seen[-1], last); runs[v] = [round(x, 1) for x in seen]; pushed[v] = report(v, last)
        print('SPRINT_RESULT', v, runs[v], f'{time.time() - t0:.0f}s', flush=True)
    v = max(trials, key=lambda k: trials[k][0]); score, f = trials[v]; print('SPRINT_WINNER', v, round(score - top, 1), 'continues' if score - top >= a.margin else 'not enough, no more training', flush=True)
    if score - top >= a.margin:
        ev = json.loads((out / v / 'result.json').read_text())['eval']; best, top = f, score; g, more, seen = sprint(a, f, v, a.steps, dict(points=score, ev=ev), folder=v + '_more', trial=False); runs[v + '_more'] = [round(x, 1) for x in seen]
        if more > top: best, top = g, more
        pushed[v + '_more'] = report(v + '_more', best)
    print('AGAINST_REFERENCE', json.dumps({k: round(top - x['points'], 1) for k, x in reference.items()}), flush=True)
    import shutil; shutil.copyfile(best, out / 'chosen.npz'); final = C.evaluate(files, F.policy(best, mean, std), a.threads, a.final_lanes, seed=9001)
    (out / 'result.json').write_text(json.dumps(dict(schema=D.SCHEMA, start=sha(a.policy), chosen=str(best.relative_to(out)), blend={k: dict(points=x['points'], files=x['files'], suites=x['ev']) for k, x in table.items()}, runs=runs, reference=reference, after_push=pushed, points=top, best='chosen.npz', best_sha256=sha(out / 'chosen.npz'), final=final, hard={}, acceptance=C.accept(final), wall_s=round(time.time() - t0), args={k: str(v) for k, v in vars(a).items()}), indent=2)); F.finish(a)


if __name__ == '__main__': main()
