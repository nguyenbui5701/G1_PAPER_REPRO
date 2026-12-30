#!/usr/bin/env python3
"""LM2-A V8.1: the V8.0 student trained further by PPO on the task itself.

The V8.0 student copies its teacher and stopped improving at 20 M steps, at 45 % of the stable objects after a push where the
teacher holds 85 %. Perfect camera data does not help it (CURRENT_STATE.md). Copying asks for the reaction of somebody who sees
the object now; with late camera frames another behaviour may be better, and only the task reward can find it.

The policy still gets only what V8.0 gives it: late own sensors, camera history. The critic, used in training only, sees the
true state and starts from the teacher's critic. Trained: student network, FiLM and residual heads. Frozen: LP1 legs, V6.2 arms,
the state estimator stored in the V8.0 student file. Environment, reward, camera, delays and gates are
those of V8.0. After training the shown sideways command is calibrated (see calibrate).

  python finetune_carry.py check | train | eval --lp1 P --scene DIR --base V62 --teacher V80T --policy V80S --out DIR
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deploy_carry as D
O, T, C = D.O, D.T, D.C
from tray_carry import need, sha

HEADS = ('base', 'arm', 'estimator', 'encoder', 'film', 'residual')


def shown(xp, p, o):
    """The sideways command the policy sees. `side` is set after training by calibrate; without it the true command is shown."""
    if 'side' not in p: return o
    c = o[:, 10:11]; left, right = p['side'][0][0]; return xp.concatenate([o[:, :10], c + xp.where(c > 0, left, right) * xp.tanh(c / .03), o[:, 11:]], 1).astype(o.dtype)


def latent(xp, p, o, mean, std): o = shown(xp, p, o); return O.decode(xp, p, o[:, :T.OBS], C.student_code(xp, p, o, mean, std), mean, std)


def load(path):
    s, heads = C.load_policy(path); z = np.load(path, allow_pickle=False); return dict(heads, **s, **({'side': [(z['side__0__w'], z['side__0__b'])]} if 'side__0__w' in z.files else {}))


def bind(p, mean, std): return lambda o: np.tanh(latent(np, p, o, mean, std))


def policy(path, mean, std): return bind(load(path), mean, std)


def save(path, p, mean, std, meta):
    C.save_policy(path, {k: p[k] for k in ('frame', 'student')}, dict({k: p[k] for k in HEADS + (('side',) if 'side' in p else ())}, log_std=p['log_std'], linear=D.LINEAR, **({'velocity': D.LINEAR.net} if hasattr(D.LINEAR, 'net') else {})), mean, std, meta)


def calibrate(files, p, mean, std, threads, lanes=128, target=.065, offsets=(0., .03, .06, .09, .12, .15, .18, .21, .24)):
    """Smallest offsets that bring the sideways speed error at +-0.2 m/s within `target`. PPO trains with exploration noise, and
    the noisy policy walks sideways about twice as fast as the same policy without noise: training cannot see this error."""
    best, rows = [], []
    for sign in (1, -1):
        found = []
        for x in offsets:
            q = dict(p, side=[(np.full(2, x, np.float32), np.zeros(2, np.float32))]); v = C.evaluate(files, bind(q, mean, std), threads, lanes, seed=8401, suites=dict(side=dict(O.SUITES['side'], cmd=(0, .2 * sign, 0))))['side']; e = abs(v.get('mean_error', [9, 9, 9])[1]); rows.append([.2 * sign, x, v['held'], round(float(e), 4)]); found.append((e, x))
            if e <= target: break
        if found[-1][0] > target: best.append(min(found)[1])
        elif len(found) == 1: best.append(x)
        else: (e0, x0), (e1, x1) = found[-2:]; best.append(x0 + (x1 - x0) * (e0 - target) / (e0 - e1))     # between the last two: a full step more would drop more objects
    return dict(p, side=[(np.array(best, np.float32), np.zeros(2, np.float32))]), rows


def task(a):
    """The student as a PPO task for tray_carry.train."""
    files, mean, std, t = D.configure(a); X = SimpleNamespace(**vars(O)); X.SCHEMA, X.Carry, X.evaluate, X.accept, X.latent = D.SCHEMA, D.Carry, C.evaluate, C.accept, latent; X.FROZEN = ('base', 'arm', 'estimator', 'encoder')
    def start(a, lp1): return dict(load(a.policy), value=O.load_policy(a.teacher)['value']), sha(a.policy)
    X.start_params = start; X.load_policy = load; X.numpy_policy = bind
    X.save_policy = lambda path, p, mean, std, meta: save(path, p, mean, std, dict(meta, teacher=sha(a.teacher)))
    X.hard_tests = lambda files, policy, a: D.by_delay(files, policy, a, max(4, a.final_lanes // 4)); return X


def finish(a):
    """Calibrate the best checkpoint, save it as student.npz and judge that file. The uncalibrated result is kept."""
    out = Path(a.out); r = json.loads((out / 'result.json').read_text()); f = out / r['best']; z = np.load(f, allow_pickle=False); mean, std = z['mean'], z['std']; files = T.load_scene(a.scene)
    p, rows = calibrate(files, load(f), mean, std, a.threads, a.final_lanes // 2, **(dict(offsets=(.06,)) if a.command == 'check' else {})); g = out / 'student.npz'; save(g, p, mean, std, dict(json.loads(str(z['meta'])), calibrated_from=r['best_sha256'])); pol = policy(g, mean, std)
    ev = C.evaluate(files, pol, a.threads, a.final_lanes, seed=9001); r.update(uncalibrated={k: r[k] for k in ('best', 'best_sha256', 'final', 'hard', 'acceptance')}, best=g.name, best_sha256=sha(g), side=[float(x) for x in p['side'][0][0]], calibration=rows, final=ev, by_delay=D.by_delay(files, pol, a, max(4, a.final_lanes // 4)), acceptance=C.accept(ev)); del r['hard']
    (out / 'result.json').write_text(json.dumps(r, indent=2)); print('FINETUNE_FINAL', json.dumps({k: r[k] for k in ('side', 'calibration', 'final', 'acceptance')}), flush=True)


def main(**defaults):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('check', 'train', 'eval'))
    for k in ('lp1', 'scene', 'base', 'teacher', 'policy'): p.add_argument('--' + k, required=True)
    p.add_argument('--out'); f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d); f('threads', int, os.cpu_count()); f('seed', int, 0); f('steps', float, 150e6); f('envs', int, 4096); f('unroll', int, 32); f('epochs', int, 4); f('minibatches', int, 16)
    f('eval-every', float, 10e6); f('eval-lanes', int, 64); f('final-lanes', int, 256); f('max-hours', float, 6.); f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('keep', float, .02); f('critic-warmup', int, 10); f('level', float, 1.); f('raise-below', float, 4.); p.set_defaults(**defaults); a = p.parse_args()
    need('linear__0__w' in np.load(a.policy, allow_pickle=False).files, 'V80_STUDENT_NEEDED')
    if a.command == 'check': a.steps, a.envs, a.unroll, a.minibatches, a.eval_lanes, a.final_lanes, a.eval_every, a.critic_warmup = 2 * 256 * 8, 256, 8, 4, 4, 8, 1e12, 1
    if a.command == 'eval':
        files, mean, std, _ = D.configure(a)
        for k, v in C.evaluate(files, policy(a.policy, mean, std), a.threads, a.eval_lanes).items(): print('FINETUNE_SUITE', k, json.dumps(v), flush=True)
        return
    if not a.out: p.error('train and check need --out')
    T.train(a, task(a)); finish(a)


if __name__ == '__main__': main()
