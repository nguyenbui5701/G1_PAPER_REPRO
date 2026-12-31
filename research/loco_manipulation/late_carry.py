#!/usr/bin/env python3
"""LM2-A V9.0: a teacher that sees the object as late as the student does, then plain DAgger.

SteadyTray delays the object data of its teacher too. Our teacher saw object, tray and its own velocity at once; the V8 student
had to copy reactions to things it had not seen yet. Here the teacher gets these 20 values with the age of the student's camera
(40 to 100 ms, one value per episode), seven older frames of them, its own recent motion and the age. The critic keeps the true
state. The V8.0 teacher fails at once on late data, so training starts from the V8.0 teacher behind a linear prediction of the
present values; the prediction is folded into its first layer (`foresee`), which PPO then trains.

Ages. The paper gives none. 40 to 100 ms covers a D435 with a tag detector at 60 to 30 Hz; the lean of a 10 cm cup grows by a
factor of about 1.7 in 100 ms and 2.5 in 140 ms. Robot sensors are 0 to 20 ms late (V8: 0 to 40), the camera 40 to 100 (V8: 40 to 140).

Steps of `train`, all in one run:
1. curve   the V8.0 teacher with object data of fixed ages, no training
2. foresee the start, then teacher `late` (delay only) and `free` (delay, and no price for moving the tray): blocks of 10 M steps while they improve
3. student DAgger from scratch, the same number of steps, for the old teacher and both new ones
4. compare the students on the tasks of the paper. A new teacher has won if its student keeps the object GAIN points more often
   when the robot is pushed, and is not worse on average. Only then its student trains on, and is judged on seed 9001.

  python late_carry.py check | train --lp1 P --scene DIR --base V62 --teacher V80T --policy V80S --before V81S --out DIR
"""
from __future__ import annotations
import argparse, copy, json, os, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sprint_carry as S
import compare_carry as Q
V, F, D, O, T, C = S.V, S.F, S.D, S.O, S.T, S.C
from tray_carry import need, sha

VIEW, OLDER, MOTION = 20, 7, 8                       # values of the teacher's view; older frames of it; frames of own motion
EXTRA = VIEW * OLDER + 9 * MOTION + 1
CAMERA, SENSOR = (2, 5), (0, 1)                       # controls of 20 ms
SEED, TREND, GAIN = 8301, 15, 5.                      # points a teacher block must add; percent a new student must add
FIXED = None                                          # age of the teacher's view for the curve; None: the camera's
_Base = V.Carry


class Carry(_Base):
    """Observation: 103 own values, the late view with its history (VIEW + EXTRA), the student's camera history."""
    def __init__(self, files, n, threads, seed=0, **k): self.views = np.zeros((n, 8 + OLDER + 1, VIEW), np.float32); super().__init__(files, n, threads, seed, **k)

    def observe(self, f=None):
        o, p = super().observe(f); now = o[:, T.OBS:T.OBS + VIEW]; self.views = np.roll(self.views, 1, 1); self.views[:, 0] = now; first = self.t == 0; self.views[first] = now[first, None]
        age = self.delay if FIXED is None else np.full(self.n, FIXED); seen = self.views[np.arange(self.n)[:, None], age[:, None] + np.arange(OLDER + 1)].reshape(self.n, -1)
        own = self.hist[:, :MOTION, C.SEE:C.SEE + 9] / np.maximum(D.STD[:9], .05); return np.concatenate([o[:, :T.OBS], seen, own.reshape(self.n, -1).clip(-5, 5), .2 * age[:, None], o[:, T.OBS + VIEW:]], 1).astype(np.float32), p


class Teacher(Carry):
    def observe(self, f=None): o, p = super().observe(f); return o[:, :T.OBS + O.OBJ], p


class FreeTeacher(Teacher):
    """Training only: no price for moving the tray, as in the object stage of the paper."""
    step = S.FreeTray.free


def use(on=True):
    """The other modules read these names when they run."""
    O.OBJ = VIEW + EXTRA if on else VIEW; D.LATE = SENSOR if on else (0, 2); V.Carry = Carry if on else _Base; D.Carry = V.Carry; C.ENV = V.Carry; C.DELAY = CAMERA if on else (2, 7)


def configure(a, teacher=None):
    b = copy.copy(a); use(False); files, mean, std, _ = V._configure(b); use(); t = load(teacher or a.teacher); return files, mean, std, dict({k: t[k] for k in ('base', 'arm', 'estimator', 'encoder', 'film', 'residual', 'log_std')}, linear=list(D.LINEAR))


def load(path):
    """A teacher; one with the old 20 values gets zero weights for the new ones."""
    p = O.load_policy(path); w, b = p['encoder'][0]; more = T.OBS + VIEW + EXTRA - w.shape[0]; need(more in (0, EXTRA), 'TEACHER_SHAPE')
    if more: p['encoder'] = [(np.r_[w, np.zeros((more, w.shape[1]), np.float32)], b)] + list(p['encoder'][1:])
    return p


def foresee(files, a, mean, std, rounds=8, n=512, steps=300):
    """Ridge regression from the late input to the present view, on-policy after the first round, written into the first layer."""
    global FIXED; p = load(a.teacher); w0, b0 = p['encoder'][0]; own, view = w0[:T.OBS], w0[T.OBS:T.OBS + VIEW]; G = H = 0.; q = p
    if a.command == 'check': rounds, n, steps = 2, 64, 60
    for i in range(rounds):
        FIXED = 0 if i == 0 else None; E = Carry(files, n, a.threads, a.seed + 600 + i); E.level = 1.; E.reset(np.ones(n, bool)); rows = []; Y = []; failed = 0; pol = C.teacher_policy(q, mean, std); old = []
        for _ in range(steps):
            o = E.observe()[0]; age = E.delay; seen = E.views[np.arange(n)[:, None], age[:, None] + np.arange(OLDER + 1)].reshape(n, -1); x = o[:, :T.OBS + O.OBJ].copy(); x[:, T.OBS:T.OBS + VIEW * (OLDER + 1)] = seen; x[:, T.OBS + O.OBJ - 1] = .2 * age      # late input, also while the true view drives
            x[:, :T.OBS] = np.clip((x[:, :T.OBS] - mean) / std, -5, 5); rows.append(x); Y.append(E.views[:, 0].copy()); old.append(((seen[:, :VIEW] - E.views[:, 0]) ** 2).mean()); _, l, f, late, _ = E.step(pol(o)); d = l | f | late; failed += int((l | f).sum()); E.reset(d)
        x = np.concatenate(rows).astype(np.float64); x = np.c_[x, np.ones(len(x))]; y = np.concatenate(Y); G = .5 * G + x.T @ x / len(x); H = .5 * H + x.T @ y / len(x); P = np.linalg.solve(G + 1e-3 * np.eye(len(G)), H); left = float(((x @ P - y) ** 2).mean())
        w = P[:-1] @ view; w[:T.OBS] += own; q = dict(p, encoder=[(w.astype(np.float32), (b0 + P[-1] @ view).astype(np.float32))] + list(p['encoder'][1:])); print('FORESEE', json.dumps(dict(round=i, fail_per_1000=round(1000 * failed / n / steps, 2), error_late=round(float(np.sqrt(np.mean(old))), 3), error_foreseen=round(left ** .5, 3))), flush=True)
    FIXED = None; g = Path(a.out) / 'teacher_start.npz'; O.save_policy(g, q, mean, std, dict(steps=0, teacher=sha(a.teacher))); return g


def train_teacher(a, name, carry, start):
    files, mean, std, _ = configure(a); X = SimpleNamespace(**vars(O)); X.Carry = carry; X.score = S.points; seen = []; b = copy.copy(a); b.out = str(Path(a.out) / name); b.steps = a.teacher_steps; b.eval_lanes = a.lanes // 2; b.eval_every = a.block; b.unroll, b.epochs = a.teacher_unroll, 4; b.average = .97; b.seed = a.seed + 20 + len(name)
    X.start_params = lambda a, lp1: (load(start), sha(start))
    def evaluate(*q, **k): ev = O.evaluate(*q, **dict(dict(make=Teacher, seed=SEED), **k)); seen.append(S.points(ev)); return ev
    X.evaluate = evaluate
    def stop(steps):
        if len(seen) == 1: print('TEACHER_BLOCK', name, json.dumps(dict(steps=steps, points=round(seen[0], 1))), flush=True); return False
        gain = seen[-1] - max(seen[:-1]); done = gain < TREND * a.lanes / 256; print('TEACHER_BLOCK', name, json.dumps(dict(steps=steps, points=round(seen[-1], 1), gain=round(gain, 1), decision='stop' if done else 'continue')), flush=True); return done
    X.stop = stop; best = T.train(b, X); return best, [round(x, 1) for x in seen]


def train_student(a, name, teacher, steps, start=None):
    b = copy.copy(a); b.out = str(Path(a.out) / name); b.policy = str(start) if start else None; b.teacher = str(teacher); b.steps = steps; b.unroll, b.epochs, b.lr, b.action_weight = a.student_unroll, 1, 3e-4 if not start else 1e-4, 1.; b.eval_lanes = a.lanes // 4; b.eval_every = a.block / 2 if not start else a.block; b.final_lanes = 4; b.seed = a.seed + 40
    judge = C.evaluate; C.evaluate = lambda *q, **k: judge(*q, **dict(k, seed=SEED + 1))      # C.train ends with a look at seed 9001; not here
    try: C.train(b, lambda c: configure(a, teacher))
    finally: C.evaluate = judge
    out = Path(b.out); return out / json.loads((out / 'result.json').read_text())['best']


def split(spec, ok):
    easy = O.tip_angle(spec) >= O.STABLE; return dict(stable=[int((ok & easy).sum()), int(easy.sum())], slender=[int((ok & ~easy).sum()), int((~easy).sum())])


def tasks(files, policy, a, lanes, names=Q.TASKS):
    out = {}
    for k in names:
        why, K, spec, _ = Q.run(files, policy, list(D.LINEAR), lanes, a.threads, k, seed=9401, steps=a.steps_per_episode); h = int((why == 0).sum()); out[k] = dict(success=round(100 * h / lanes, 1), wilson=[round(100 * x, 1) for x in T.wilson(h, lanes)], falls=int((why == 2).sum()), n=lanes, **split(spec, why == 0))
    return out


def main():
    global FIXED
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('check', 'train'))
    for k in ('lp1', 'scene', 'base', 'teacher', 'policy', 'before', 'out'): p.add_argument('--' + k, required=True)
    f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d); f('threads', int, os.cpu_count()); f('seed', int, 0); f('envs', int, 4096); f('minibatches', int, 16); f('block', float, 10e6); f('teacher-steps', float, 30e6); f('student-steps', float, 15e6); f('more-steps', float, 40e6); f('lanes', int, 256); f('teacher-unroll', int, 48); f('student-unroll', int, 24); f('steps-per-episode', int, 1000); f('max-hours', float, 2.)
    f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('keep', float, .02); f('critic-warmup', int, 5); f('level', float, 1.); f('raise-below', float, 4.); a = p.parse_args(); ages = (0, 2, 3, 4, 5, 7)
    if a.command == 'check': a.envs, a.minibatches, a.teacher_unroll, a.student_unroll, a.block, a.teacher_steps, a.student_steps, a.more_steps, a.lanes, a.critic_warmup, a.steps_per_episode, ages = 256, 4, 8, 8, 4096, 4096, 4096, 4096, 16, 1, 120, (0, 5)
    out = Path(a.out); out.mkdir(parents=True); t0 = time.time(); R = dict(files={k: sha(getattr(a, k)) for k in ('teacher', 'policy', 'before', 'base')}, args={k: str(v) for k, v in vars(a).items()})
    def note(key, *x):
        d = R
        for k in (key, *x[:-2]): d = d.setdefault(k, {})
        d[x[-2]] = x[-1]; (out / 'result.json').write_text(json.dumps(R, indent=2)); print(key.upper(), *x[:-1], json.dumps(x[-1]), f'{time.time() - t0:.0f}s', flush=True)
    files, mean, std, t = configure(a); old = C.teacher_policy(t, mean, std)
    for k in ages: FIXED = k; note('curve', f'{20 * k}ms', tasks(files, old, a, a.lanes, ('command', 'push_robot')))
    FIXED = None; note('before', 'V8.1_student', tasks(files, F.policy(a.before, mean, std), a, 2 * a.lanes)); teachers = dict(old=(Path(a.teacher), []))
    start = foresee(files, a, mean, std); note('teacher', 'start', dict(file=start.name, sha256=sha(start), tasks=tasks(files, C.teacher_policy(load(start), mean, std), a, a.lanes)))
    for name, carry in (('late', Teacher), ('free', FreeTeacher)): teachers[name] = train_teacher(a, f'teacher_{name}', carry, start)
    result = {}
    for name, (path, seen) in teachers.items():
        FIXED = 0 if name == 'old' else None; *_, t = configure(a, path); note('teacher', name,     # the old teacher sees the present, as in V8.0
             dict(file=path.name, sha256=sha(path), blocks=seen, tasks=tasks(files, C.teacher_policy(t, mean, std), a, 2 * a.lanes), after_push=S.push_report(files, C.teacher_policy(t, mean, std), a.threads, 2 * a.lanes)))
    for name, (path, _) in teachers.items():
        FIXED = 0 if name == 'old' else None; g = train_student(a, f'student_{name}', path, a.student_steps); pol = C.student_policy(*C.load_policy(g), mean, std); result[name] = tasks(files, pol, a, 2 * a.lanes); note('student', name, dict(file=g.name, sha256=sha(g), tasks=result[name], after_push=S.push_report(files, pol, a.threads, 2 * a.lanes))); teachers[name] = (path, g)
    FIXED = None
    average = lambda k: float(np.mean([v['success'] for v in result[k].values()])); push = lambda k: result[k]['push_robot']['success']; new = max(('late', 'free'), key=average); won = push(new) - push('old') >= GAIN and average(new) >= average('old')
    note('decision', 'student', dict(best_new=new, push_robot_gain=round(push(new) - push('old'), 1), average_gain=round(average(new) - average('old'), 1), decision='train on' if won else 'stop and review'))
    if won or a.command == 'check':
        path, g = teachers[new]; g = train_student(a, f'student_{new}_more', path, a.more_steps, g); pol = C.student_policy(*C.load_policy(g), mean, std); shutil.copyfile(g, out / 'student.npz'); final = C.evaluate(files, pol, a.threads, a.lanes, seed=9001)
        note('final', 'student', dict(file=g.name, sha256=sha(g), tasks=tasks(files, pol, a, 2 * a.lanes), suites=final, acceptance=C.accept(final)))
    print('LATE_DONE', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__': main()
