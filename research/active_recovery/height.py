#!/usr/bin/env python3
"""HM3: squatting on command (HOMIE sec. III-C, adapted) on top of the HM2 walker.

A pelvis-height command moves the *reference pose* of legs and waist along a table of statically balanced squats
(feet flat, trunk leaning so that the centre of mass is over mid-foot, 0.76 down to 0.24 m as in HOMIE); the policy keeps correcting around that
pose. HOMIE lets the network find the squat itself, but our action is bounded to +-0.5 rad, too little for a 2 rad knee
bend, and with the moving reference the HM2 weights stay valid. The height reference is the only new input (number 104);
its weights start at zero, so the starting policy is HM2 exactly.

Small commands: with the usual exp(-error^2) reward, ignoring a 0.2 m/s or 0.4 rad/s command costs almost nothing and the
first HM3 policy did ignore them. `--precise` (fine-tuning stage HM3b) adds a penalty on the error relative to the size of
the command, a penalty for keeping the swing foot down, and trains many small single-axis commands, which is what lining up with an object needs.

  python height.py eval  --data D.npz --policy P.npz
  python height.py train --data D.npz --policy HM2.npz --out DIR
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
if __package__:
    from . import lateral_push as L, upper_body as U
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import lateral_push as L, upper_body as U

DT, ACT, LOW, ARM = L.DT, L.ACT, U.LOW, U.ARM
H0, H_MIN, RATE = .76, .24, .3   # standing and lowest pelvis height (m), speed of the height reference (m/s)
#        height, hip pitch, knee, ankle pitch, waist pitch, the four joint offsets that carry the body weight at our gains, pelvis lean
SQUAT = np.array([
         (0.76, -0.2774, 0.6685, -0.3534, 0.073, 0.005628, -0.1445, 0.2377, -0.03034, -0.03773),
         (0.72, -0.4549, 0.9823, -0.4992, 0.073, 0.008341, -0.2236, 0.2377, -0.03289, -0.02821),
         (0.68, -0.5989, 1.221, -0.6026, 0.1197, 0.01706, -0.276, 0.2377, -0.04765, -0.01938),
         (0.64, -0.7253, 1.423, -0.6871, 0.1663, 0.02571, -0.3163, 0.2377, -0.06227, -0.01054),
         (0.6, -0.8421, 1.603, -0.7589, 0.213, 0.03431, -0.3484, 0.2377, -0.07674, -0.001538),
         (0.56, -1.108, 1.752, -0.77, 0.2597, 0.07523, -0.3532, 0.2375, -0.1201, 0.1254),
         (0.52, -1.351, 1.882, -0.77, 0.3063, 0.1106, -0.3533, 0.2373, -0.157, 0.2388),
         (0.48, -1.557, 2.004, -0.77, 0.353, 0.1366, -0.3533, 0.2371, -0.1842, 0.3231),
         (0.44, -1.733, 2.121, -0.77, 0.3997, 0.1549, -0.3534, 0.237, -0.2038, 0.382),
         (0.4, -1.889, 2.236, -0.77, 0.423, 0.1661, -0.3534, 0.2368, -0.2147, 0.4229),
         (0.36, -2.025, 2.353, -0.77, 0.423, 0.1704, -0.3534, 0.2368, -0.2178, 0.4425),
         (0.32, -2.132, 2.474, -0.77, 0.423, 0.1674, -0.3534, 0.2368, -0.2156, 0.4286),
         (0.28, -2.209, 2.601, -0.77, 0.423, 0.156, -0.3534, 0.2369, -0.2071, 0.3778),
         (0.24, -2.255, 2.736, -0.77, 0.423, 0.1349, -0.3533, 0.2371, -0.1909, 0.2881)])[::-1]
JOINTS = ('hip_pitch', 'knee', 'ankle_pitch')


def pose_table(names):
    """(heights, joint offsets, offsets incl. weight compensation, pelvis lean), all zero at standing height."""
    q = np.zeros((len(SQUAT), ACT)); ff = np.zeros_like(q)
    for k, j in enumerate(JOINTS):
        for s in ('left_', 'right_'): i = names.index(s + j + '_joint'); q[:, i] = SQUAT[:, 1 + k]; ff[:, i] = SQUAT[:, 5 + k]
    i = names.index('waist_pitch_joint'); q[:, i] = SQUAT[:, 4]; ff[:, i] = SQUAT[:, 8]
    q -= q[-1]; ff -= ff[-1]; return SQUAT[:, 0], q, q + ff, SQUAT[:, 9] - SQUAT[-1, 9]


def lookup(table, h):
    H, q, t, lean = table; x = np.clip((np.asarray(h) - H[0]) / (H[1] - H[0]), 0, len(H) - 1 - 1e-6); i = x.astype(int); f = (x - i)[:, None]
    return ((1 - f) * q[i] + f * q[i + 1]).astype(np.float32), ((1 - f) * t[i] + f * t[i + 1]).astype(np.float32), ((1 - f[:, 0]) * lean[i] + f[:, 0] * lean[i + 1]).astype(np.float32)


def height_input(h): return ((np.asarray(h, np.float32) - H0) / .26)[:, None]


def view(o, dq, lean, w, mean, h):
    """103 or 216 observation -> network input: joint errors and gravity direction relative to the squat pose, HM2 arm view, height appended."""
    x = np.array(o, np.float32); g = np.stack([np.sin(lean), 0 * lean, 1 - np.cos(lean)], 1)
    for k in (6,) + ((L.OBS + 6,) if x.shape[1] == L.PRIV else ()): x[:, k:k + 3] -= g
    for k in (12,) + ((L.OBS + 15,) if x.shape[1] == L.PRIV else ()): x[:, k:k + ACT] -= dq
    return np.concatenate([U.arm_view(x, w, mean), height_input(h)], 1)


def extend(params, norm):
    """HM2 -> HM3 network: one more input with zero weights. Nothing changes if it is already there."""
    if params['policy'][0][0].shape[0] == L.OBS + 1: return params, norm
    add = lambda ls: [(np.concatenate([ls[0][0], np.zeros((1, ls[0][0].shape[1]), np.float32)]), ls[0][1])] + list(ls[1:])
    return {k: add(v) for k, v in params.items()}, {k: np.append(v, np.float32(k.startswith('std'))) for k, v in norm.items()}


def standing(params, norm):
    """The same policy at standing height, where the new input is zero: a 103-input network for the HM2 tests."""
    cut = lambda ls: [(ls[0][0][:-1], ls[0][1])] + list(ls[1:]); return {k: cut(v) for k, v in params.items()}, {k: v[:-1] for k, v in norm.items()}


def torso_up(dq, lean, names):
    a = .073 + dq[:, names.index('waist_pitch_joint')] + lean; return np.stack([np.sin(a), 0 * a, np.cos(a)], 1)


class HeightEnv(U.UpperEnv):
    """35% of the commands are squats at zero speed, 12% slow walks at 0.5-0.76 m, the rest is HM2. The deepest squat is a curriculum."""

    def __init__(self, W, norm, seed=0, precise=False):
        self.precise = precise; self.table = pose_table(W.names); n = W.n; self.h = np.full(n, H0); self.goal_h = np.full(n, H0); self.goal_cmd = np.zeros((n, 3), np.float32); self.depth = .3
        super().__init__(W, norm, seed); self.arms.ratio = 1.; self.follow()

    def level(self): return self.depth
    def advance(self): self.depth = min(1., self.depth + .05)

    def resample(self, m, k):
        r = self.rng; u = r.random(k); c = self.sample_cmd(k); g = np.full(k, H0)
        low = u < (.25 if self.precise else .35); slow = ~low & (u < (.4 if self.precise else .47))
        c[low] = 0.; g[low] = H0 - (H0 - H_MIN) * self.depth * r.random(int(low.sum())) ** .7   # deep squats a little more often
        c[slow] = r.uniform(-1, 1, (int(slow.sum()), 3)) * (.4, .2, .4); g[slow] = r.uniform(max(.5, H0 - (H0 - H_MIN) * self.depth), H0, int(slow.sum()))
        if self.precise:
            one = ~low & (r.random(k) < .5); j = int(one.sum()); x = np.zeros((j, 3)); x[np.arange(j), r.integers(0, 3, j)] = r.uniform(.1, .5, j) * r.choice([-1, 1], j); c[one] = x
        self.goal_cmd[m], self.goal_h[m] = c, g

    def follow(self):
        """Move the reference; walking waits until the robot is back above 0.45-0.55 m."""
        self.h += np.clip(self.goal_h - self.h, -RATE * DT, RATE * DT); self.cmd[:] = self.goal_cmd * np.clip((self.h - .45) / .1, 0, 1)[:, None]
        self.dq, t, self.lean = lookup(self.table, self.h); self.ref = self.W.qdef + self.dq; self.base = self.W.qdef + t
        self.torso_up = torso_up(self.dq, self.lean, self.W.names); self.z_min = np.minimum(.42, self.h - .12)

    def reset(self, m):
        super().reset(m); k = int(m.sum())
        if k: self.h[m] = H0; self.resample(m, k); self.cmd[m] = self.goal_cmd[m]; self.ema[m] = self.cmd[m]; self.follow()

    def push(self):
        v = self.W.v[:, :2].copy(); super().push(); s = np.clip((self.h - .2) / .5, .2, 1); self.W.v[:, :2] = v + s[:, None] * (self.W.v[:, :2] - v); hit = self.since == 0; self.mag[hit] *= s[hit]

    def extra_reward(self, z):
        r = 2. * np.exp(-10. * np.abs(z - self.h))
        if self.precise:   # error of the 0.5 s average velocity relative to the command; zero commands are covered by the HM2 drift penalty
            e, c = self.ema - self.cmd, self.cmd; a, b = np.linalg.norm(c[:, :2], axis=1), np.abs(c[:, 2])
            r = r - (self.since >= self.window) * 1.5 * ((a > .01) * np.minimum(np.linalg.norm(e[:, :2], axis=1) / (a + .1), 1.) + (b > .01) * np.minimum(np.abs(e[:, 2]) / (b + .1), 1.))
            # Standing still is a trap: it already earns half of the gait reward. The foot whose turn it is to swing must leave the ground.
            x = np.fmod(self.ph + np.pi, L.TWO_PI) / L.TWO_PI; swing = (x > .3) & (x < .7); r = r - 1.5 * (swing & self.con).any(1) * (np.maximum(a, b) > .01)
        return r

    def observe(self, noise=1.):
        o, p = L.PushEnv.observe(self, noise); return view(o, self.dq, self.lean, self.w, self.mean[0], self.h), view(p, self.dq, self.lean, self.w, self.mean[1], self.h)

    def step(self, act): out = super().step(act); self.follow(); return out


# ---- fixed evaluation -------------------------------------------------------------------------------------------
HEIGHTS = (.68, .6, .5, .4, .3, .24)
ARMS = ('default', 'carry', 'reach_left', 'low_reach', 'random_0.6')


def evaluate(z, meta, params, norm, threads, reps=6, seed=11):
    """Stand 1 s, go down, hold until second 7, stand up, walk 0.4 m/s from second 10 to 13; and walking 0.3 m/s at 0.6 and 0.5 m."""
    pol = L.np_policy(params, norm); names = meta['joint_names']; J = [(h, a, 0.) for h in HEIGHTS for a in ARMS] + [(h, a, .3) for h in (.6, .5) for a in ARMS]
    n = len(J) * reps; W = L.Walkers(z, meta, n, threads); E = L.PushEnv(W, 1); r = np.random.default_rng(seed); T = pose_table(names); lane = np.repeat(np.arange(len(J)), reps)
    key = W.m.key('knees_bent').qpos; q = np.tile(key, (n, 1)); q[:, 7:] += r.uniform(-.03, .03, (n, ACT)); W.q[:], W.v[:] = q, 0
    ph = np.tile(np.arange(reps) / reps * L.TWO_PI, len(J)); wrap = lambda x: np.fmod(x + np.pi, L.TWO_PI) - np.pi; E.last[:] = 0; E.ph[:] = wrap(ph[:, None] + (0., np.pi)); E.dph[:] = meta['phase_dt']
    goal = np.array([J[i][0] for i in lane]); walk = np.array([J[i][2] for i in lane]); mode = np.array([J[i][1] for i in lane]); d = W.qdef[ARM]; rnd = np.array([m.startswith('random') for m in mode])
    fix = np.stack([np.zeros(14) if m.startswith('random') else U.pose(m, names) for m in mode]); A = U.ArmCommand(W, n, 3); A.ratio = .6
    W.step(np.tile(W.qdef, (n, 1)), 1); h = np.full(n, H0); dead = np.zeros(n, bool); when = np.full(n, 9999); Z, V, X = [], [], []
    for t in range(650):
        up = t >= 350; g = np.where((t < 50) | (up & (walk == 0)), H0, goal); h += np.clip(g - h, -RATE * DT, RATE * DT); dq, tgt, lean = lookup(T, h)
        E.cmd[:] = 0; E.cmd[:, 0] = np.where(walk > 0, walk * (t >= 150), .4 * (t >= 500)); w = np.full(n, min(1., t / 50))
        a = pol(view(E.observe(0.)[0], dq, lean, w, norm['mean_state'], h)); x = np.where(rnd[:, None], A.step(), np.clip(d + fix * min(1., t / 50), W.lo[ARM], W.hi[ARM])); a[:, ARM] = (x - d) / .5
        bad = W.step(np.clip(W.qdef + tgt + .5 * a, W.lo, W.hi)); E.last = a.astype(np.float32); bad |= (W.rot()[:, 2, 2] < .45) | (W.q[:, 2] < np.minimum(.42, h - .12))
        when[bad & ~dead] = t; dead |= bad; W.q[dead], W.v[dead] = key, 0; E.ph = wrap(E.ph + E.dph); Z.append(W.q[:, 2].copy()); V.append(W.sensor('local_linvel_pelvis')[:, 0].copy()); X.append(W.q[:, :2].copy())
    Z, V, X = np.array(Z), np.array(V), np.array(X); f = lambda v: round(float(v), 3); out = {}
    for i, (hh, a, v) in enumerate(J):
        g = lane == i; ok = g & ~dead; row = dict(falls=int((g & dead).sum()), trials=reps, first_fall=int(when[g].min()) if (g & dead).any() else None)
        if ok.any():
            row.update(height=f(Z[250:350][:, ok].mean()), height_error=f(np.abs(Z[250:350][:, ok].mean(0) - hh).mean()))
            row.update(dict(speed=f(V[250:][:, ok].mean())) if v else dict(moved=f(np.linalg.norm(X[349, ok] - X[50, ok], axis=1).mean()), speed_after=f(V[550:][:, ok].mean())))
        out[('walk' if v else 'squat') + f'_{hh}|{a}'] = row
    return out


TRACK = [(.2, 0, 0), (.4, 0, 0), (.8, 0, 0), (-.3, 0, 0), (0, .2, 0), (0, -.2, 0), (0, .4, 0), (0, -.4, 0), (0, 0, .2), (0, 0, -.2), (0, 0, .4), (0, 0, -.4), (0, 0, .8)]


def evaluate_tracking(z, meta, params, norm, threads, reps=4):
    """Reached / commanded velocity (1 = exact, 0 = command ignored) for single-axis commands, seconds 4-10."""
    pol = L.np_policy(params, norm); J = [(m, h) for m, h in (('own', H0), ('carry', H0), ('carry', .6))]; n = len(J) * len(TRACK) * reps; W = L.Walkers(z, meta, n, threads); E = L.PushEnv(W, 1); T = pose_table(W.names)
    key = W.m.key('knees_bent').qpos; W.q[:], W.v[:] = key, 0; wrap = lambda x: np.fmod(x + np.pi, L.TWO_PI) - np.pi; E.last[:] = 0; E.dph[:] = meta['phase_dt']; E.ph[:] = wrap(np.tile(np.arange(reps) / reps * L.TWO_PI, n // reps)[:, None] + (0., np.pi))
    ji = np.repeat(np.arange(len(J)), len(TRACK) * reps); c = np.tile(np.repeat(np.array(TRACK, np.float32), reps, 0), (len(J), 1)); arm = np.array([J[i][0] != 'own' for i in ji]); goal = np.array([J[i][1] for i in ji]); h = np.full(n, H0)
    W.step(np.tile(W.qdef, (n, 1)), 1); dead = np.zeros(n, bool); S = []; carry = U.pose('carry', W.names)
    for t in range(500):
        h += np.clip(goal - h, -RATE * DT, RATE * DT); dq, tgt, lean = lookup(T, h); E.cmd[:] = c * (t > 50); w = arm * min(1., t / 50); a = pol(view(E.observe(0.)[0], dq, lean, w, norm['mean_state'], h)); a[arm, ARM] = carry * min(1., t / 50) / .5
        dead |= W.step(np.clip(W.qdef + tgt + .5 * a, W.lo, W.hi)) | (W.rot()[:, 2, 2] < .45) | (W.q[:, 2] < .42); W.q[dead], W.v[dead] = key, 0; E.last = a.astype(np.float32); E.ph = wrap(E.ph + E.dph)
        if t >= 200: S.append(np.concatenate([W.sensor('local_linvel_pelvis')[:, :2], W.sensor('gyro_pelvis')[:, 2:]], 1))
    ratio = (np.mean(S, 0) * c).sum(1) / (c ** 2).sum(1); ratio[dead] = 0.; r = ratio.reshape(len(J), len(TRACK), reps).mean(2)
    return dict(commands=TRACK, falls=int(dead.sum()), **{f'{m}_{x}': [round(float(v), 2) for v in r[i]] for i, (m, x) in enumerate(J)}, error=round(float(np.minimum(np.abs(1 - r), 1.).mean()), 3))


# ---- P2 deployment suites (numpy only, except policy_fn) ---------------------------------------------------------
def policy_fn(jp, params, norm):
    """Deterministic policy with the interface of the P2 rollout. A 103-number state means: standing height."""
    ls = [(jp.asarray(w), jp.asarray(b)) for w, b in params['policy']]; m, s = jp.asarray(norm['mean_state']), jp.asarray(norm['std_state'])
    def act(obs, key):
        x = obs['state']
        if x.shape[-1] == L.OBS: x = jp.concatenate([x, jp.zeros(x.shape[:-1] + (1,), x.dtype)], -1)
        x = (x - m) / s
        for w, b in ls[:-1]: x = x @ w + b; x = x / (1 + jp.exp(-x))
        return jp.tanh((x @ ls[-1][0] + ls[-1][1])[..., :ACT]), {}
    return act


SUITE_HEIGHTS = (.6, .45, .3, .24)
SUITE_RESETS = ((0., 0.), (.05, 0.), (0., .05), (-.05, 0.))


def suite_contract():
    return dict(s8=dict(heights=SUITE_HEIGHTS, arms=ARMS, resets=SUITE_RESETS, horizon=650, squat=[50, 350], walk_from=500, episodes=80),
                s9=dict(heights=[.5, .3], arms='carry', directions=8, magnitudes_mps=[.6, 1., 1.5], push_tick=200, stand_from=800, horizon=1000, episodes=48),
                gate='s8: no fall or false fall alarm, height error <= 0.03 m; s9: every robot standing at the end')


def suite_parts(binding):
    """s8: go down, hold, stand up, walk. s9: pushed while squatting with the arms in the carry pose, squat stays commanded until second 16."""
    J = [(h, a, r) for h in SUITE_HEIGHTS for a in ARMS for r in SUITE_RESETS]; n = len(J); T = 650; goal = np.full((T, n), H0, np.float32); goal[50:350] = [j[0] for j in J]
    want = np.zeros((T, n), bool); want[50:] = True; k = len(SUITE_RESETS)
    p8 = np.concatenate([U._poses(binding, a, T, k, 80 + i) for i, (h, a) in enumerate((h, a) for h in SUITE_HEIGHTS for a in ARMS)], 1); cmd = np.zeros((T, n, 3), np.float32); cmd[500:, :, 0] = .4
    a = dict(name='s8', seed=800, cmd=np.zeros((n, 3), np.float32), walk=cmd, dv=np.array([j[2] for j in J], np.float32), pose=p8, want=want, height=goal, pushes=[])
    C = [(h, d, g) for h in (.5, .3) for d in range(8) for g in (.6, 1., 1.5)]; n = len(C); T = 1000; goal = np.full((T, n), H0, np.float32); goal[50:800] = [c[0] for c in C]
    push = np.array([[g * np.cos(np.pi / 4 * d), g * np.sin(np.pi / 4 * d)] for _, d, g in C], np.float32)
    b = dict(name='s9', seed=900, cmd=np.zeros((n, 3), np.float32), walk=np.zeros((T, n, 3), np.float32), dv=np.zeros((n, 2), np.float32), pose=U._poses(binding, 'carry', T, n, 90), want=np.ones((T, n), bool), height=goal, pushes=[(200, push)])
    return [a, b]


def suite_summary(traces, fall_metrics):
    f = lambda v: round(float(v), 4); t = traces['s8']; k = len(SUITE_RESETS); rows = {}
    alarm = (t['trig_fall'] | t['trig_abort'] | t['fatal'] | ~t['alive_after'].astype(bool)).any(0)
    for i, (h, a) in enumerate((h, a) for h in SUITE_HEIGHTS for a in ARMS):
        g = np.arange(i * k, (i + 1) * k); z = t['root_z'][250:350, g].mean(0)
        rows[f'{h}|{a}'] = dict(failed=int(alarm[g].sum()), trials=k, height=f(z.mean()), height_error=f(np.abs(z - h).max()), speed_after=f(t['vx_local'][550:, g].mean()),
                                joint_excess=f(t['joint_excess_rad'][:, g].max()), self_gap_mm=f(1e3 * t['min_ms_gap_m'][:, g].min()), arm_error=f(t['arm_error'][150:350, g].mean()))
    u = traces['s9']; fm = fall_metrics(np, u, first_tick=210, allowed_falls=1); push = {}
    for i, h in enumerate((.5, .3)):
        s = slice(24 * i, 24 * (i + 1)); fell = fm['falls'][s] > 0; mag = np.tile([.6, 1., 1.5], 8)
        push[str(h)] = dict(total=24, fell=int(fell.sum()), standing=int(fm['standing_at_end'][s].sum()), squat_again=int((np.abs(u['root_z'][780:800, s].mean(0) - h) < .05).sum()),
                            fell_by_magnitude={str(m): int(fell[mag == m].sum()) for m in (.6, 1., 1.5)})
    v = list(rows.values()); return dict(cells=rows, push=push, technical_fault_episodes=int(t['tech_fault'].any(0).sum() + u['tech_fault'].any(0).sum()),
        gate=dict(no_fall=all(x['failed'] == 0 for x in v), height=all(x['height_error'] <= .03 for x in v), standing=all(x['standing'] == x['total'] for x in push.values())))


def suite_lines(s):
    for h in SUITE_HEIGHTS:
        v = [s['cells'][f'{h}|{a}'] for a in ARMS]; yield f'height {h} (' + '/'.join(ARMS) + ') ' + ' '.join(f"{k}={'/'.join(str(x[k]) for x in v)}" for k in ('failed', 'height', 'height_error', 'speed_after', 'joint_excess', 'self_gap_mm', 'arm_error'))
    for k, v in s['push'].items(): yield f'push at {k} ' + ' '.join(f'{a}={b}' for a, b in v.items())
    yield 'gate ' + json.dumps(s['gate']) + f" technical={s['technical_fault_episodes']}"


class HeightTask(U.ArmTask):
    name = 'HEIGHT'
    def load(self, a, z):
        params, norm = extend(*L.load_policy(a.policy)); return params, norm, extend(*L.load_policy(a.parent or a.policy))[0]
    def env(self, W, norm, a): E = HeightEnv(W, norm, a.seed, a.precise); E.depth = max(.3, a.start_ratio); return E
    def mirror(self, o, idx, sign, xp): return xp.concatenate([L.mirror_obs(o[..., :L.OBS], idx, sign, xp), o[..., L.OBS:]], -1)
    def evaluate(self, z, meta, p, norm, threads):
        """Score: HM2 score (walking and arms at full height) + squat fall rate + 5 x height error (m) + 0.5 x distance crept while squatting (m)
        + mean relative error of single-axis commands."""
        old, bad = super().evaluate(z, meta, *standing(p, norm), threads); hs = evaluate(z, meta, p, norm, threads); v = list(hs.values())
        s = bad[1] + sum(x['falls'] for x in v) / sum(x['trials'] for x in v) + np.mean([5 * x.get('height_error', .2) + .5 * x.get('moved', 0. if 'speed' in x else 1.) for x in v])
        tr = evaluate_tracking(z, meta, p, norm, threads); return dict(height=hs, track=tr, **old), (bad[0], round(float(s) + tr['error'], 4))


def main():
    p = U.parser(); p.description = __doc__; p.add_argument('--precise', action='store_true'); p.set_defaults(explore=0., keep=.1, start_push=1.2, fall_rate=.04); a = p.parse_args(); t = HeightTask()
    if a.command == 'train':
        if not a.out: p.error('train needs --out')
        U.train(a, t)
    else:
        z, meta = L.load_data(a.data); params, norm = extend(*L.load_policy(a.policy)); ev, sc = t.evaluate(z, meta, params, norm, a.threads); print('HEIGHT_EVAL', json.dumps(dict(score=sc, **ev)), flush=True)


if __name__ == '__main__': main()
