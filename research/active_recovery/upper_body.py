#!/usr/bin/env python3
"""HM2: walking and standing while the arms follow an outside command (HOMIE, RSS 2025, sec. III-B, adapted).

LP1 is fine-tuned so that its legs and waist keep balance and track velocity under any commanded arm pose. The 14 arm
joints are driven by the command; in 20% of the time they are left to the policy, so ordinary walking is kept.
Observation (103), action (29), network sizes and gait clock are those of LP1. The applied arm target, not the
overwritten network output, is what the action history contains.

LP1 has only seen arms within about 0.1 rad of the default pose, so one radian is a 10-sigma input and by itself makes
it stagger. While the arms are commanded their position and target therefore enter the network with a ten times smaller
deviation from LP1's average (`arm_view`); every controller that uses this policy must apply the same function.

  python upper_body.py eval  --data D.npz --policy P.npz
  python upper_body.py train --data D.npz --policy LP1.npz --out DIR
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
if __package__:   # inside the P2 evaluation: never touch sys.path, this folder has its own train.py and config.py
    from . import lateral_push as L
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import lateral_push as L

DT, ACT, TWO_PI = L.DT, L.ACT, L.TWO_PI
LOW = 15                       # 12 leg + 3 waist joints stay with the policy
ARM = slice(LOW, ACT)
BLEND = DT / 1.                # arm authority moves between command and policy in 1 s


ARM_GAIN = .1


def arm_view(x, w, mean):
    """Network input for arm authority w (1 = commanded, 0 = policy: input unchanged). `mean` is the normaliser mean of the same 103 or 216 vector."""
    x = np.array(x, np.float32); g = (1 - (1 - ARM_GAIN) * np.asarray(w, np.float32)).reshape(-1, 1)
    for k in (12, 70) + ((L.OBS + 15,) if x.shape[1] == L.PRIV else ()):
        s = slice(k + LOW, k + ACT); x[:, s] = mean[s] + g * (x[:, s] - mean[s])   # position error, last target, (critic) true position
    return x


def homie_amplitude(ratio, u):
    """HOMIE eq. 3 before the last uniform draw: almost always small at ratio 0, uniform on [0, 1] as ratio -> 1."""
    c = 20 * (1 - .99 * ratio); return -np.log(1 - u + u * np.exp(-c)) / c


class ArmCommand:
    """Simulated operator. A new pose is reached by linear interpolation in 1 s (HOMIE); 40% are then held for 2-6 s and
    30% are left/right mirrored, because long holds and two arms forward are what moves the balance point. Half of the
    poses move only some joints: with all 14 random at once, plain reaching or carrying would hardly ever occur."""

    def __init__(self, W, n, seed):
        self.r = np.random.default_rng(seed); self.lo, self.hi, self.d = W.lo[ARM], W.hi[ARM], W.qdef[ARM]
        self.sign = L.mirror_maps(W.names)[1][LOW:LOW + 7]; self.ratio = 0.
        self.cur = np.tile(self.d, (n, 1)); self.inc = np.zeros((n, 14)); self.move = np.zeros(n, int); self.hold = np.zeros(n, int)

    def sample(self, k):
        r = self.r; span = np.where(r.random((k, 14)) < .5, self.lo, self.hi) - self.d
        t = self.d + span * homie_amplitude(self.ratio, r.random((k, 1))) * r.random((k, 14))
        t = np.where((r.random((k, 1)) < .5) & (r.random((k, 14)) < .6), self.d, t)
        m = r.random(k) < .3; t[m, 7:] = t[m, :7] * self.sign
        return np.clip(t, self.lo, self.hi)

    def reset(self, m):
        k = int(m.sum()); self.cur[m] = self.d; self.inc[m] = 0; self.move[m] = 0; self.hold[m] = self.r.integers(0, 50, k)

    def step(self):
        new = (self.move <= 0) & (self.hold <= 0); k = int(new.sum())
        if k:
            self.inc[new] = (self.sample(k) - self.cur[new]) / 50; self.move[new] = 50
            self.hold[new] = np.where(self.r.random(k) < .4, self.r.integers(100, 300, k), 0)
        go = self.move > 0; self.cur[go] += self.inc[go]; self.move[go] -= 1; self.hold[~go] -= 1
        return self.cur


class UpperEnv(L.PushEnv):
    def __init__(self, W, norm, seed=0, own=.2, payload=.5):
        self.mean = norm['mean_state'], norm['mean_privileged_state']
        self.arms = ArmCommand(W, W.n, seed + 1); self.own_share = own
        self.want = np.ones(W.n); self.w = np.ones(W.n); self.ema = np.zeros((W.n, 3))
        self.base = self.ref = W.qdef; self.torso_up = np.array([.073, 0., 1.]); self.z_min = .42   # height.py moves these with the commanded height
        super().__init__(W, seed)
        if payload:   # HOMIE randomises the hand load; model 0 stays nominal and is the one used for evaluation
            import mujoco as mj
            hand = [i for i in range(W.m.nbody) if W.m.body(i).name.endswith('wrist_yaw_link')]; assert len(hand) == 2
            for m in {id(m): m for m in W.models}.values():
                if m is not W.m: m.body_mass[hand] += self.rng.uniform(0, payload, 2); mj.mj_setConst(m, mj.MjData(m))

    def sample_cmd(self, k):
        c = super().sample_cmd(k); c[self.rng.random(k) < .2] = 0.; return c   # manipulation is mostly done standing

    def resample(self, m, k): self.cmd[m] = self.sample_cmd(k)
    def extra_reward(self, z): return 0.
    def level(self): return self.arms.ratio
    def advance(self): self.arms.ratio = min(1., self.arms.ratio + .05)

    def reset(self, m):
        super().reset(m); k = int(m.sum())
        if not k: return
        self.arms.reset(m); self.want[m] = self.rng.random(k) >= self.own_share; self.w[m] = self.want[m]; self.ema[m] = self.cmd[m]
        self.next[np.flatnonzero(m)[np.flatnonzero(m) % 2 == 1]] = 10 ** 9   # odd robots are never pushed: they drive the arm curriculum

    def observe(self, noise=1.):
        o, p = super().observe(noise); return arm_view(o, self.w, self.mean[0]), arm_view(p, self.w, self.mean[1])

    def apply(self, act):
        """Action after the arm command; also returns which robots had their arms fully under policy control."""
        arm = (self.arms.step() - self.W.qdef[ARM]) / .5; own = (self.w == 0) & (self.want == 0)
        self.w = np.clip(self.w + np.where(self.want > 0, BLEND, -BLEND), 0, 1); out = act.copy(); w = self.w[:, None]
        # taking over and handing back are gradual, so neither end has a jump
        out[:, ARM] = w * arm + (1 - w) * act[:, ARM]; return out.astype(np.float32), own

    def step(self, act):
        W = self.W; self.push(); act, own = self.apply(act); bad = W.step(np.clip(self.base + .5 * act, W.lo, W.hi))
        z, up = W.q[:, 2], W.rot()[:, 2, 2]; fall = bad | (up < .45) | (z < self.z_min)
        load = np.linalg.norm(np.stack([W.sensor('left_foot_force'), W.sensor('right_foot_force')], 1), axis=2); con = load > .04 * W.weight
        first = (self.air > 0) & (con | self.con); self.air += DT; free = self.since < self.window
        lin, gy = W.sensor('local_linvel_pelvis'), W.sensor('gyro_pelvis'); tz = W.sensor('upvector_torso'); wt = W.sensor('global_angvel_torso')
        q = W.q[:, 7:]; e = np.abs(q - self.ref); e[~own, ARM] = 0.; c = self.cmd; still = np.linalg.norm(c, axis=1) < .01
        hw = np.ones((self.n, 4)); hw[np.abs(c[:, 1]) > .1] = (0., 1., 0., 1.)
        x = np.clip((np.fmod(self.ph + np.pi, TWO_PI)) / TWO_PI, 0, 1); bez = lambda s: s ** 3 + 3 * s * s * (1 - s)
        rz = .15 * np.where(x <= .5, bez(2 * x), 1 - bez(2 * x - 1))
        fz = np.stack([W.sensor('accelerometer_torso')[:, 2], W.sensor('gyro_torso')[:, 2]], 1)
        speed = np.linalg.norm(W.sensor('global_linvel_pelvis')[:, :2], axis=1)
        moving = (speed > .1) | (np.abs(W.sensor('global_angvel_pelvis')[:, 2]) > .1) | ~still
        # Drift is a slow error hidden under the sway of every step, so it is penalised on a 0.5 s average.
        self.ema += DT / .5 * (np.concatenate([lin[:, :2], gy[:, 2:]], 1) - self.ema); drift = np.abs(self.ema - c)
        r = (1.5 * np.exp(-((c[:, :2] - lin[:, :2]) ** 2).sum(1) / .25) + 1.5 * np.exp(-(c[:, 2] - gy[:, 2]) ** 2 / .25)
             - ~free * (1. * np.minimum(drift[:, :2].sum(1), 1.) + .7 * np.minimum(drift[:, 2], 1.))
             - .15 * (wt[:, :2] ** 2).sum(1) - 2. * ((tz - self.torso_up) ** 2).sum(1)
             + 2. * (np.minimum(self.air - .2, .3) * first).sum(1) - .01 * np.maximum(load - 500, 0).sum(1)
             - 1. * (np.maximum(self.slo - q, 0) + np.maximum(q - self.shi, 0))[:, :LOW].sum(1)
             - .1 * e[:, self.knee].sum(1) * ~free
             - np.where(own, 1., .4) * e.sum(1) * still * ~free   # legs and waist may lean against the arms
             + ~free * (np.exp(-((fz - rz) ** 2).sum(1) / .01) * moving - .1 * (e ** 2).sum(1) - .25 * (e[:, self.hip] * hw).sum(1)
                        - .25 * (speed[:, None] * con).sum(1)))
        qa, lim = q[:, self.ankle], W.jr[self.ankle]
        r = r - 1. * (np.maximum(lim[:, 0] + .1 - qa, 0) + np.maximum(qa - lim[:, 1] + .1, 0)).sum(1)
        r = r + self.extra_reward(z)
        da = (act - self.last) ** 2; da[~own, ARM] = 0.
        r = np.clip(r + free * .35 - .01 * da.sum(1), -8, 8) * DT - 4. * fall
        self.air *= ~con; self.con = con; self.last = act
        self.ph = np.fmod(self.ph + self.dph + np.pi, TWO_PI) - np.pi; self.t += 1; self.cmd_t += 1; self.since += 1
        end = (self.since == 100) | (fall & (self.since < 100)); self.stats += list(zip(self.mag[end], fall[end]))
        timeout = (self.t >= 1000) & ~fall
        m = self.cmd_t > 500; k = int(m.sum())
        if k: self.resample(m, k); self.cmd_t[m] = 0; self.want[m] = self.rng.random(k) >= self.own_share; self.ema[m] = self.cmd[m]
        return r.astype(np.float32), fall, timeout, free, own


# ---- fixed evaluation -------------------------------------------------------------------------------------------
COMMANDS = [(0, 0, 0), (.25, 0, 0), (.5, 0, 0), (0, 0, .4), (0, 0, -.4), (-.4, 0, 0), (0, .3, 0), (0, -.3, 0)]
MODES = ('own', 'default', 'hm1_sym', 'hm1_asym', 'carry', 'reach_left', 'reach_right', 'low_reach', 'random_0.3', 'random_0.6', 'random_1.0')


def pose(mode, names):
    """Arm offsets from the default pose (rad)."""
    p = {'default': (0, 0, 0, 0), 'hm1_sym': (-.2, .2, -.2, .2), 'hm1_asym': (-.25, .25, 0, 0), 'carry': (-.6, .3, -.6, .3),
         'reach_left': (-1.4, .4, 0, 0), 'reach_right': (0, 0, -1.4, .4), 'low_reach': (-.7, -.5, -.7, -.5)}[mode]
    a = np.zeros(14)
    for k, j in enumerate(('left_shoulder_pitch', 'left_elbow', 'right_shoulder_pitch', 'right_elbow')): a[names.index(j + '_joint') - LOW] = p[k]
    return a


def evaluate(z, meta, params, norm, threads, modes=MODES, reps=6, T=600, seed=5):
    """Deterministic and noise-free, 12 s, no push. Arms ramp to the pose in 1 s and stay (random_*: keep moving).
    Drift is the mean velocity error from second 3 on, over the robots that did not fall. Every row has its own gait phase."""
    pol = L.np_policy(params, norm); n = len(modes) * len(COMMANDS) * reps; W = L.Walkers(z, meta, n, threads); E = L.PushEnv(W, 1); r = np.random.default_rng(seed)
    key = W.m.key('knees_bent').qpos; q = np.tile(key, (n, 1)); q[:, 7:] += r.uniform(-.03, .03, (n, ACT)); W.q[:], W.v[:] = q, 0; W.v[:, :2] = r.uniform(-.05, .05, (n, 2))
    mi = np.repeat(np.arange(len(modes)), len(COMMANDS) * reps); ci = np.tile(np.repeat(np.arange(len(COMMANDS)), reps), len(modes)); C = np.array(COMMANDS, np.float32)[ci]
    ph = np.tile(np.arange(reps) / reps * TWO_PI, len(modes) * len(COMMANDS)); wrap = lambda x: np.fmod(x + np.pi, TWO_PI) - np.pi
    E.last[:] = 0; E.ph[:] = wrap(ph[:, None] + (0., np.pi)); E.dph[:] = meta['phase_dt']; E.next[:] = 10 ** 9; E.t[:] = 0
    goal = np.zeros((n, 14)); own = np.zeros(n, bool); rnd = {}
    for i, m in enumerate(modes):
        if m == 'own': own |= mi == i
        elif m.startswith('random'): rnd[i] = ArmCommand(W, n, 3); rnd[i].ratio = float(m.split('_')[1])
        else: goal[mi == i] = pose(m, W.names)
    d = W.qdef[ARM]; lo, hi = W.lo[ARM], W.hi[ARM]; W.step(np.tile(W.qdef, (n, 1)), 1); dead = np.zeros(n, bool); S = []
    for t in range(T):
        E.cmd[:] = C; a = pol(arm_view(E.observe(0.)[0], ~own * min(1., t / 50), norm['mean_state'])); x = np.clip(d + goal * min(1., t / 50), lo, hi)
        for i, A in rnd.items(): x = np.where((mi == i)[:, None], A.step(), x)
        a[~own, ARM] = ((x - d) / .5)[~own]; dead |= W.step(np.clip(W.qdef + .5 * a, W.lo, W.hi)); E.last = a.astype(np.float32)
        dead |= (W.rot()[:, 2, 2] < .45) | (W.q[:, 2] < .42); W.q[dead], W.v[dead] = key, 0; E.ph = wrap(E.ph + E.dph)
        if t >= 150: S.append(np.concatenate([W.sensor('local_linvel_pelvis')[:, :2], W.sensor('gyro_pelvis')[:, 2:]], 1))
    S = np.array(S, np.float32); e = S.mean(0) - C; rms = np.sqrt(((S - C) ** 2).mean(0)); out = {}
    f = lambda v: round(float(v), 3)
    for i, m in enumerate(modes):
        g = mi == i; ok = g & ~dead; row = dict(falls=int((g & dead).sum()), trials=int(g.sum()))
        if ok.any(): row.update(xy_drift=f(np.linalg.norm(e[ok, :2], axis=1).mean()), yaw_drift=f(np.abs(e[ok, 2]).mean()), yaw_rmse=f(np.sqrt((rms[ok, 2] ** 2).mean())))
        row['by_command'] = [[int((g & dead & (ci == j)).sum())] + ([f(x) for x in e[ok & (ci == j)].mean(0)] if (ok & (ci == j)).any() else []) for j in range(len(COMMANDS))]
        out[m] = row
    return out


def score(ev, push):
    """Lower is better: fall rate + drift, averaged over the arm modes. Losing LP1's push recovery or own-arm walking disqualifies."""
    s = np.mean([v['falls'] / v['trials'] + .5 * v.get('xy_drift', 1.) + .5 * v.get('yaw_drift', 1.) for v in ev.values()])
    return (ev['own']['falls'] > 0 or push['total_falls'] > .06 * push['total_trials'], round(float(s), 4))


# ---- P2 deployment suites: the same arm commands in the full walking / falling / get-up system (numpy only) -------
HM1_COMMANDS = [(0, 0, 0), (.25, 0, 0), (.5, 0, 0), (0, 0, .4)]
SUITE_MODES = ('own', 'hm1_sym', 'hm1_asym', 'carry', 'reach_left', 'reach_right', 'low_reach', 'random_0.6')
SUITE_RESETS = ((0., 0.), (.02, 0.), (-.02, 0.), (0., .02), (0., -.02), (.04, 0.), (-.04, 0.), (0., .04))   # the first four are HM1's
# HM1-R1 lab run bCSBOgGx, P2-v9 with LP1, 4 resets per cell: failed episodes, xy RMSE, yaw RMSE. Rows: HM1_COMMANDS.
HM1_STORED = {'own': [(0, .0483, .1309), (0, .0971, .1918), (0, .1390, .2524), (0, .0822, .2468)],
              'hm1_sym': [(0, .0528, .1805), (1, .2586, .5675), (0, .1321, .2334), (0, .0728, .3057)],
              'hm1_asym': [(0, .0610, .2743), (0, .1110, .3788), (0, .1459, .3764), (0, .0825, .3447)]}


def suite_contract():
    return dict(modes=SUITE_MODES, commands=HM1_COMMANDS, resets=SUITE_RESETS, horizon=500, arm_window=[50, 400], episodes=256,
                push=dict(modes=['carry', 'random_0.6'], directions=8, magnitudes_mps=[.6, 1., 1.5], ticks=[100, 117], horizon=900, episodes=96),
                gate='no failure in HM1 cells; yaw rmse <= stored own + max(10%, .03); xy rmse <= stored own + max(10%, .02)')


def _poses(binding, mode, T, n, seed):
    from types import SimpleNamespace as NS
    d = np.asarray(binding['default_pose_29'], np.float32); r, c = (np.asarray(binding[k], np.float32) for k in ('jnt_range_29', 'ctrl_range_29'))
    W = NS(lo=np.maximum(r[:, 0], c[:, 0]), hi=np.minimum(r[:, 1], c[:, 1]), qdef=d, names=binding['joint_names'])
    if not mode.startswith('random'): return np.tile(np.clip(d[ARM] + (0 if mode == 'own' else pose(mode, W.names)), W.lo[ARM], W.hi[ARM]), (T, n, 1)).astype(np.float32)
    A = ArmCommand(W, n, seed); A.ratio = float(mode.split('_')[1]); return np.stack([A.step().copy() for _ in range(T)]).astype(np.float32)


def suite_parts(binding):
    """Suite 6: 8 arm modes x 4 commands x 8 resets, two modes per batch. Suite 7: 48 pushes with the arms commanded, twice."""
    out = []; k = len(SUITE_RESETS); m = 4 * k
    for i in range(0, len(SUITE_MODES), 2):
        pair = SUITE_MODES[i:i + 2]; want = np.zeros((500, 2 * m), bool)
        for j, x in enumerate(pair): want[50:400, j * m:(j + 1) * m] = x != 'own'
        out.append(dict(name=f's6{i // 2}', seed=600 + i, cmd=np.tile(np.repeat(np.array(HM1_COMMANDS, np.float32), k, 0), (2, 1)), dv=np.tile(np.array(SUITE_RESETS, np.float32), (8, 1)),
                        pose=np.concatenate([_poses(binding, x, 500, m, 60 + i) for x in pair], 1), want=want, pushes=[]))
    cells = [(d, g, t) for d in range(8) for g in (.6, 1., 1.5) for t in (100, 117)] * 2
    dv = lambda tick: np.array([[g * math.cos(math.pi / 4 * d), g * math.sin(math.pi / 4 * d)] if t == tick else [0., 0.] for d, g, t in cells], np.float32)
    out.append(dict(name='s7', seed=700, cmd=np.tile(np.array([[.4, 0, 0]], np.float32), (96, 1)), dv=np.zeros((96, 2), np.float32), want=np.ones((900, 96), bool),
                    pose=np.concatenate([_poses(binding, x, 900, 48, 70) for x in ('carry', 'random_0.6')], 1), pushes=[(t, dv(t)) for t in (100, 117)]))
    return out


def suite_summary(binding, traces, fall_metrics):
    f = lambda v: round(float(v), 4); cells = {}; tech = 0; m = 4 * len(SUITE_RESETS)
    for i in range(0, len(SUITE_MODES), 2):
        t = traces[f's6{i // 2}']; vel = np.stack([t['vx_local'], t['vy_local'], t['yaw_rate']], -1); tech += int(t['tech_fault'].any(0).sum())
        failed = (t['fatal'] | t['trig_fall'] | t['trig_abort'] | ~t['alive_after'].astype(bool)).any(0)
        for j, mode in enumerate(SUITE_MODES[i:i + 2]):
            for c, cmd in enumerate(HM1_COMMANDS):
                g = np.arange(j * m + c * len(SUITE_RESETS), j * m + (c + 1) * len(SUITE_RESETS)); e = vel[:, g] - np.array(cmd); ok = ~failed[g]; row = dict(failed=int(failed[g].sum()), trials=len(g))
                if ok.any():
                    e = e[:, ok]; mean = e[150:400].mean(0); rms = lambda x: float(np.sqrt((x ** 2).mean(0)).mean())   # RMSE per episode, then averaged, as in HM1
                    row.update(xy_rmse=f(np.sqrt((e[..., :2] ** 2).mean((0, 2))).mean()), yaw_rmse=f(rms(e[..., 2])), xy_drift=f(np.linalg.norm(mean[:, :2], axis=1).mean()), yaw_drift=f(np.abs(mean[:, 2]).mean()),
                               slip=f(t['slip'][:, g][:, ok].mean()), arm_error=f(t['arm_error'][110:400][:, g][:, ok].mean()) if mode != 'own' else None, joint_excess=f(t['joint_excess_rad'][:, g].max()))
                cells[f'{mode}|{c}'] = row
    gate = {}
    for mode, rows in HM1_STORED.items():
        for c in range(4):
            v, (_, xy, yaw) = cells[f'{mode}|{c}'], HM1_STORED['own'][c]
            gate[f'{mode}|{c}'] = bool(v['failed'] == 0 and v['yaw_rmse'] <= yaw + max(.1 * yaw, .03) and v['xy_rmse'] <= xy + max(.1 * xy, .02))
    t = traces['s7']; tech += int(t['tech_fault'].any(0).sum()); fm = fall_metrics(np, t, first_tick=110, allowed_falls=1); push = {}
    for i, mode in enumerate(('carry', 'random_0.6')):
        g = slice(48 * i, 48 * (i + 1)); push[mode] = dict(total=48, fell=int((fm['falls'][g] > 0).sum()), standing=int(fm['standing_at_end'][g].sum()), arms_back=int((t['arm_w'][-1, g] > .99).sum()),
                                                         fell_by_magnitude={str(x): int((fm['falls'][g][np.tile(np.repeat([.6, 1., 1.5], 2), 8) == x] > 0).sum()) for x in (.6, 1., 1.5)})
    return dict(cells=cells, hm1_gate=gate, hm1_cells_passed=sum(gate.values()), push=push, technical_fault_episodes=tech)


def suite_lines(s):
    for mode in SUITE_MODES:
        v = [s['cells'][f'{mode}|{c}'] for c in range(4)]; g = lambda k: '/'.join('-' if x.get(k) is None else f'{x[k]:.3f}' for x in v); o = HM1_STORED.get(mode)
        yield f"{mode} failed={'/'.join(str(x['failed']) for x in v)}of{v[0]['trials']} yaw_rmse={g('yaw_rmse')}" + (f" hm1={'/'.join(f'{x[2]:.3f}' for x in o)}" if o else '') + \
            f" xy_rmse={g('xy_rmse')}" + (f" hm1={'/'.join(f'{x[1]:.3f}' for x in o)}" if o else '') + f" yaw_drift={g('yaw_drift')} xy_drift={g('xy_drift')} arm_error={g('arm_error')}"
    yield f"hm1_cells_passed={s['hm1_cells_passed']}/12"
    for k, v in s['push'].items(): yield f"push {k} " + ' '.join(f'{a}={b}' for a, b in v.items())


class ArmTask:
    """What `train` needs to know about HM2; height.py supplies the HM3 version."""
    name = 'UPPER'
    def load(self, a, z): params, norm = L.load_policy(a.policy); return params, norm, L.load_policy(a.parent or a.policy)[0]
    def env(self, W, norm, a): E = UpperEnv(W, norm, a.seed); E.arms.ratio = a.start_ratio; return E
    def mirror(self, o, idx, sign, xp): return L.mirror_obs(o, idx, sign, xp)
    def evaluate(self, z, meta, p, norm, threads):
        ev = evaluate(z, meta, p, norm, threads); push = L.evaluate(z, meta, p, norm, threads); return dict(upper=ev, push=push), score(ev, push)


# ---- PPO --------------------------------------------------------------------------------------------------------
def train(a, task=None):
    task = task or ArmTask()
    L.import_jax()
    import jax, jax.numpy as jp, optax
    z, meta = L.load_data(a.data); params, norm, parent = task.load(a, z); out = Path(a.out); out.mkdir(parents=True); log = open(out / 'train.jsonl', 'x')
    emit = lambda tag, row: (log.write(json.dumps({tag: row}) + '\n'), log.flush(), print(task.name + '_' + tag.upper(), json.dumps(row), flush=True))
    parent = jax.tree_util.tree_map(jp.asarray, parent['policy'])
    b = params['policy'][-1][1].copy(); b[ACT:] += a.explore; params['policy'][-1] = (params['policy'][-1][0], b); params = jax.tree_util.tree_map(jp.asarray, params)
    W = L.Walkers(z, meta, a.envs, a.threads, variants=16, seed=a.seed); E = task.env(W, norm, a); E.limit = a.start_push; W.step(np.tile(W.qdef, (a.envs, 1)), 1)
    idx, sign = L.mirror_maps(meta['joint_names']); nm = {k: jp.asarray(v) for k, v in norm.items()}; sw = jax.nn.swish
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.inject_hyperparams(optax.adam)(learning_rate=a.lr)); state = opt.init(params)

    def dist(p, o):
        x = L.mlp(jp, sw, p, (o - nm['mean_state']) / nm['std_state']); return x[..., :ACT], jax.nn.softplus(x[..., ACT:]) + .001
    def value(p, o): return L.mlp(jp, sw, p, (o - nm['mean_privileged_state']) / nm['std_privileged_state'])[..., 0]
    def mask(own): return jp.concatenate([jp.ones(own.shape + (LOW,)), jp.repeat(own[..., None], ACT - LOW, -1)], -1)   # commanded arms are not the policy's actions
    def logp(mu, sd, u, m): return ((-.5 * ((u - mu) / sd) ** 2 - jp.log(sd) - .5 * math.log(TWO_PI) - 2 * (math.log(2) - u - jax.nn.softplus(-2 * u))) * m).sum(-1)

    @jax.jit
    def act(p, o, pr, k):
        mu, sd = dist(p['policy'], o); u = mu + sd * jax.random.normal(k, mu.shape); return u, jp.tanh(u), value(p['value'], pr), mu, sd
    value_j = jax.jit(lambda p, o: value(p['value'], o))

    def loss(p, b, freeze):
        m = mask(b['own']); mu, sd = dist(p['policy'], b['o']); ratio = jp.exp(logp(mu, sd, b['u'], m) - logp(b['mu'], b['sd'], b['u'], m))
        pg = -jp.minimum(ratio * b['adv'], jp.clip(ratio, .8, 1.2) * b['adv']).mean()
        v = value(p['value'], b['pr']); vl = .5 * ((v - b['ret']) ** 2).mean() / b['rv']
        mm, _ = dist(p['policy'], task.mirror(b['o'], idx, sign, jp)); sym = (((jp.tanh(mm)[..., idx] * sign - jp.tanh(mu)) ** 2) * m).sum(-1).mean()
        pm, _ = dist(parent, b['o']); keep = (((jp.tanh(pm) - jp.tanh(mu)) ** 2).sum(-1) * b['own']).mean()   # with its own arms the policy stays close to LP1, pushes included
        kl = jp.minimum(((jp.log(sd / b['sd']) + (b['sd'] ** 2 + (b['mu'] - mu) ** 2) / (2 * sd ** 2) - .5) * m).sum(-1), 1.).mean(); ent = (jp.log(sd) * m).sum(-1).mean()
        return jp.where(freeze, 0., pg + a.mirror * sym + a.keep * keep - a.entropy * ent) + vl, dict(kl=kl, vl=vl, sym=sym, keep=keep, sd=(sd * m).sum() / m.sum())

    @jax.jit
    def update(p, s, b, freeze):
        (_, i), g = jax.value_and_grad(loss, has_aux=True)(p, b, freeze); u, s = opt.update(g, s, p); return optax.apply_updates(p, u), s, i

    key = jax.random.PRNGKey(a.seed); rng = np.random.default_rng(a.seed); o, pr = E.observe(); steps = it = 0; t0 = time.time(); best = None; rate = a.lr
    mb = a.envs * a.unroll // a.minibatches; next_eval = a.eval_every; steady = np.arange(a.envs) % 2 == 1; hist = []
    while steps < a.steps and time.time() - t0 < 3600 * a.max_hours:
        B = {k: [] for k in ('o', 'pr', 'u', 'v', 'mu', 'sd', 'r', 'd', 'own')}
        for _ in range(a.unroll):
            key, k = jax.random.split(key); u, ac, v, mu, sd = (np.asarray(x) for x in act(params, o, pr, k))
            r, fall, tout, free, own = E.step(ac); done = fall | tout; hist.append(fall[steady & ~own].sum() / max(1, (steady & ~own).sum()) / DT)
            if tout.any(): r = r + a.gamma * tout * np.asarray(value_j(params, E.observe()[1]))
            for n_, x in zip(B, (o, pr, u, v, mu, sd, r, done, own)): B[n_].append(x)
            E.reset(done); o, pr = E.observe()
        B = {k: np.stack(v) for k, v in B.items()}; last = np.asarray(value_j(params, pr)); adv = np.zeros_like(B['r']); g = 0.
        for t in reversed(range(a.unroll)):
            nv = last if t == a.unroll - 1 else B['v'][t + 1]; nd = 1. - B['d'][t]
            g = B['r'][t] + a.gamma * nv * nd - B['v'][t] + a.gamma * a.lam * nd * g; adv[t] = g
        ret = adv + B['v']; steps += a.envs * a.unroll; it += 1
        F = {k: jp.asarray(B[k].reshape((-1,) + B[k].shape[2:]).astype(np.float32)) for k in ('o', 'pr', 'u', 'mu', 'sd', 'own')}
        F['adv'] = jp.asarray(((adv - adv.mean()) / (adv.std() + 1e-6)).ravel()); F['ret'] = jp.asarray(ret.ravel()); rv = jp.asarray(max(float(ret.var()), 1e-3)); kls = []
        for _ in range(a.epochs):
            perm = rng.permutation(a.envs * a.unroll)
            for j in range(a.minibatches):
                ii = jp.asarray(perm[j * mb:(j + 1) * mb]); params, state, info = update(params, state, dict({k: v[ii] for k, v in F.items()}, rv=rv), it <= a.critic_warmup)
                if it > a.critic_warmup: kls.append(float(info['kl']))
        if kls:
            k = np.mean(kls); rate = float(np.clip(rate * (.7 if k > 2 * a.kl else 1.2 if k < .5 * a.kl else 1.), 2e-5, 1e-3)); state[1].hyperparams['learning_rate'] = jp.asarray(rate)
        # Arm range and push size have separate curricula; the arm one looks only at robots that are never pushed.
        fps = float(np.mean(hist[-120:]))
        if len(hist) >= 120 and fps < a.fall_rate and E.level() < 1: E.advance(); hist.clear()
        if len(E.stats) > 1500:
            s = np.array(E.stats[-3000:]); top = s[s[:, 0] > .75 * E.limit]; fr = top[:, 1].mean() if len(top) else 1.
            if fr < .25: E.limit = min(a.max_push, E.limit + .05)
            E.stats = E.stats[-500:] if fr < .25 else E.stats[-3000:]
        stop = steps >= a.steps or time.time() - t0 >= 3600 * a.max_hours
        if it % 5 == 0 or stop:
            emit('train', dict(steps=steps, sps=round(steps / (time.time() - t0)), level=round(E.level(), 2), falls_per_s=round(fps, 3), push_limit=round(E.limit, 2),
                               reward=round(float(B['r'].mean() / DT), 3), lr=round(rate, 7), **{k: round(float(v), 4) for k, v in info.items()}))
        if steps >= next_eval or stop:
            next_eval += a.eval_every; pn = jax.tree_util.tree_map(np.asarray, params); f = out / f'policy_{steps:010d}.npz'; L.save_policy(f, pn, norm)
            ev, sc = task.evaluate(z, meta, pn, norm, a.threads)
            emit('eval', dict(policy=f.name, score=sc, **ev))
            if best is None or sc < best[0]: best = (sc, f.name, ev)
            (out / 'result.json').write_text(json.dumps(dict(best=best[1], score=best[0], **best[2], final=f.name, final_score=sc, steps=steps,
                wall_s=round(time.time() - t0), args={k: str(v) for k, v in vars(a).items()}), indent=2))   # kept current, so an interrupted run is still usable
    print(task.name + '_BEST', best[1], best[0], 'FINAL', f.name, sc, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('train', 'eval')); p.add_argument('--data', required=True); p.add_argument('--policy', required=True); p.add_argument('--parent'); p.add_argument('--out')
    p.add_argument('--threads', type=int, default=os.cpu_count()); p.add_argument('--seed', type=int, default=0); f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('steps', float, 100e6); f('envs', int, 4096); f('unroll', int, 24); f('epochs', int, 3); f('minibatches', int, 8); f('lr', float, 3e-4); f('kl', float, .02)
    f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('mirror', float, .02); f('keep', float, .2); f('critic-warmup', int, 10); f('explore', float, .3)
    f('start-ratio', float, 0.); f('fall-rate', float, .05); f('start-push', float, .8); f('max-push', float, 1.5); f('eval-every', float, 5e6); f('max-hours', float, 5.)
    return p


def main():
    p = parser(); a = p.parse_args()
    if a.command == 'train':
        if not a.out: p.error('train needs --out')
        train(a)
    else:
        z, meta = L.load_data(a.data); params, norm = L.load_policy(a.policy); ev = evaluate(z, meta, params, norm, a.threads); push = L.evaluate(z, meta, params, norm, a.threads)
        print('UPPER_EVAL', json.dumps(dict(score=score(ev, push), upper=ev, push=push)), flush=True)


if __name__ == '__main__': main()
