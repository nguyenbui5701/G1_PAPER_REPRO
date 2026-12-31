#!/usr/bin/env python3
"""LM2-A V6.2: carry a real free tray while standing, walking and being pushed. Base: LP1, continued from V6.1.

LP1 (iarl-v1-recovery, lateral_push.py) replaces R38 as the locomotion base. Its leg and waist outputs keep driving the
robot; its arm outputs are replaced by a level tray posture plus a small arm network. Everything is then trained together
with a tray that is held by contact and friction only. The actor uses the usual 103 proprioceptive values; the tray state
is seen by the critic and the reward only (SteadyTray base stage, before the frozen object residual).

V6.1 held the tray but hardly followed commands (sideways 0.3 m/s gave 0.01). Its speed reward was too easy to earn while
standing. V6.2 rewards the average velocity error over about half a second, which body sway does not hide.

Physics runs on CPU MuJoCo threads, the networks on JAX, as in lateral_push.py. The same code path is used by the tests,
the rehearsal and the Lab run.

  python tray_carry.py check --lp1 P.npz --scene DIR
  python tray_carry.py train --lp1 P.npz --scene DIR --out DIR [--policy V61.npz] --steps 160e6
  python tray_carry.py eval  --lp1 P.npz --scene DIR [--policy Q.npz]
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

DT, SUBSTEPS, ACT, OBS, PRIV = .02, 10, 29, 103, 125
PI2 = 2 * np.pi
SCHEMA = 'IARL_LM2_A_V62_TRAY_CARRY_1'
SCHEMA_V61 = 'IARL_LM2_A_V61_TRAY_CARRY_1'   # same actor; its critic lacks the three average-error inputs
LP1_SHA = '878ffc141e800ecf4f7591ba3bcaf752ffd605a94c34e8e0b87274e210a45ad6'
SCENE_SHA = {'lm2_scene.xml': '12a3d477eebe756b40e28cf8a1f7b6edfeceb2dbf38a08a5b7eca2ae4dfa04b5',
             'lm2_robot.xml': '9d379a9044f591c64ef5fc17e1f4c722691e9be8792fb1222e117e1f3e63995a'}
DEFAULT = np.array([-.312, 0, 0, .669, -.363, 0] * 2 + [0, 0, .073] + [.2, .2, 0, .6, 0, 0, 0] + [.2, -.2, 0, .6, 0, 0, 0])
PEAK = np.array([88, 139, 88, 139, 35, 35] * 2 + [88, 35, 35] + [25, 25, 25, 25, 25, 5, 5] * 2, float)   # G1 rev 1.0 [Nm]
# Arms and tray in front move the centre of mass forward; LP1 then falls forward when it walks. The torso leans back by
# this waist-pitch offset to compensate. The leg network is shown the waist angle without the offset.
WAIST = -.18
# Arm joint angles with both holder tops level, close in front of the torso (wrist pitch compensates the waist offset).
ARM_POSE = np.array([.10153, -.02507, -.29684, .11252, .07263, -.317 - WAIST, .28061, .10153, .02507, .29684, .11252, -.07263, -.317 - WAIST, -.28061])
# Joint targets that reach that posture under the tray load with LP1 walking on the spot (offline calibration).
ARM_TARGET = np.array([.08436, -.0333, -.29924, .08375, .09722, -.62878 - WAIST, .28651, .08454, .03199, .29861, .08389, -.09427, -.62621 - WAIST, -.2889])
# LP1's own mean arm angle offsets and arm actions. Its leg network is always shown these, never the tray posture.
LP1_ARM_Q = np.array([.01872, -.02883, -.00468, .0106, .01796, -.0017, .02809, .00559, -.00772, -.00264, -.00279, .00285, -.03305, .02342])
LP1_ARM_A = np.array([.03035, -.02944, -.00153, -.00841, .03783, -.25875, .09077, .00082, -.0512, -.01567, -.03669, .01393, -.34088, .01186])
ARM_SCALE = .5
# The leg network under-reacts to small commands (measured on V6.1). It is shown gain * c + offset * tanh(c / .03), limited.
CMD_GAIN, CMD_OFFSET, CMD_MAX = np.array([1.7, 1.5, 1.4]), np.array([0., .35, .35]), np.array([1., 1., 1.5])
AVERAGE = .04     # per control: about 0.5 s
BODY = DEFAULT[:15] + np.r_[np.zeros(14), WAIST]
REL0 = np.array([.010, 0.])
NOISE = np.r_[np.full(3, .1), np.full(3, .2), np.full(3, .05), np.zeros(3), np.full(29, .03), np.full(29, 1.5), np.zeros(33)]
STD, STD_RANGE = (.10, .06), (.05, .30)
FULL = dict(push=.8, vx=(-.3, .6), vy=.3, wz=.6)     # task limits at level 1
DROP = dict(tilt=45., slide=.12, below=.08)
SUITES = dict(stand=dict(cmd=(0, 0, 0), push=0.), stand_push=dict(cmd=(0, 0, 0), push=.5), walk02=dict(cmd=(.2, 0, 0), push=0.),
              walk04=dict(cmd=(.4, 0, 0), push=0.), walk04_push=dict(cmd=(.4, 0, 0), push=.5), turn=dict(cmd=(.2, 0, .4), push=0.),
              side=dict(cmd=(0, .2, 0), push=0.), back=dict(cmd=(-.2, 0, 0), push=0.))


def need(ok, what):
    if not ok: raise RuntimeError('TRAY_CARRY_' + what)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- parent and policy files ------------------------------------------------------------------------------------
def load_lp1(path):
    need(sha(path) == LP1_SHA, 'LP1_FILE_CHANGED'); z = np.load(path, allow_pickle=False)
    base = [(z[f'policy__hidden_{i}__kernel'].astype(np.float32), z[f'policy__hidden_{i}__bias'].astype(np.float32)) for i in range(4)]
    need(base[0][0].shape == (OBS, 512) and base[3][0].shape[1] == 2 * ACT, 'LP1_SHAPE')
    return base, z['mean_state'].astype(np.float32), z['std_state'].astype(np.float32)


def init_params(base, seed=0):
    r = np.random.default_rng(seed)
    def net(w): return [((r.normal(size=(a, b)) / math.sqrt(a) * (i < len(w) - 2)).astype(np.float32), np.zeros(b, np.float32)) for i, (a, b) in enumerate(zip(w, w[1:]))]
    return dict(base=[tuple(np.array(x) for x in l) for l in base], arm=net((OBS, 256, 128, 14)), value=net((PRIV, 256, 256, 1)),
                log_std=np.log(np.r_[np.full(15, STD[0]), np.full(14, STD[1])]).astype(np.float32))


def flatten(p): return {**{f'{n}__{i}__{k}': np.asarray(x) for n in p if n != 'log_std' for i, l in enumerate(p[n]) for k, x in zip('wb', l)}, 'log_std': np.asarray(p['log_std'])}


def save_policy(path, params, mean, std, meta):
    with open(path, 'xb') as f: np.savez_compressed(f, **flatten(params), mean=mean, std=std, meta=json.dumps(dict(meta, schema=SCHEMA, parent=LP1_SHA)))


def load_policy(path):
    z = np.load(path, allow_pickle=False); schema = json.loads(str(z['meta']))['schema']; need(schema in (SCHEMA, SCHEMA_V61), 'POLICY_SCHEMA')
    get = lambda n, k: [(z[f'{n}__{i}__w'], z[f'{n}__{i}__b']) for i in range(k)]
    p = dict(base=get('base', 4), arm=get('arm', 3), value=get('value', 3), log_std=z['log_std'])
    if schema == SCHEMA_V61: w, b = p['value'][0]; p['value'][0] = (np.r_[w, np.zeros((3, w.shape[1]), w.dtype)], b)
    return p


# ---- networks (xp = numpy or jax.numpy) -------------------------------------------------------------------------
def mlp(act, layers, x):
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1: x = act(x)
    return x


def leg_view(xp, o):
    """What the leg network is shown: calibrated commands, waist without its offset, LP1's own mean arm state."""
    n = o.shape[0]; moved = (xp.abs(o[:, 70:99]).sum(1, keepdims=True) > 0).astype(o.dtype); row = lambda v: xp.broadcast_to(xp.asarray(v, o.dtype), (n, 14))
    v = lambda a: xp.asarray(a, o.dtype); c = o[:, 9:12]; c = xp.clip(v(CMD_GAIN) * c + v(CMD_OFFSET) * xp.tanh(c / v(.03)), -v(CMD_MAX), v(CMD_MAX))
    return xp.concatenate([o[:, :9], c, o[:, 12:26], o[:, 26:27] - WAIST, row(LP1_ARM_Q), o[:, 41:56], row(np.zeros(14)), o[:, 70:85], row(LP1_ARM_A) * moved, o[:, 99:]], 1)


def latent(xp, p, o, mean, std):
    """15 leg/waist latents from the LP1 network, 14 arm latents from the arm network."""
    swish = lambda x: x / (1 + xp.exp(-xp.clip(x, -60, 60)))
    return xp.concatenate([mlp(swish, p['base'], (leg_view(xp, o) - mean) / std)[:, :15], mlp(xp.tanh, p['arm'], (o - mean) / std)], 1)


def joint_target(action):
    """Legs and waist keep LP1's mapping; arms move around the calibrated tray command."""
    return np.concatenate([BODY + .5 * action[:, :15], ARM_TARGET + ARM_SCALE * action[:, 15:]], 1)


# ---- robot, tray, task ------------------------------------------------------------------------------------------
def build_model(files, tray=.3, grip=.8, ground=1., body=None, gain=None, extra=None):
    """`extra(root)` may add bodies after the tray (object stage); robot and tray keep their state addresses."""
    import mujoco as mj
    r = ET.fromstring(files['lm2_robot.xml'])
    for x in list(r.iter()):
        for y in list(x):
            if (x.tag == 'asset' and y.tag == 'mesh') or (y.tag == 'geom' and y.get('mesh')): x.remove(y)   # visuals only
    c = r.find('contact')
    for a in ('thigh', 'shin', 'foot'):   # legs may not pass through each other
        for b in ('thigh', 'shin', 'foot'):
            if (a, b) != ('foot', 'foot'): ET.SubElement(c, 'pair', name=f'leg_{a}_{b}', geom1='left_' + a, geom2='right_' + b, condim='1')
    s = r.find('sensor'); s = ET.SubElement(r, 'sensor') if s is None else s
    for q in ('left', 'right'):
        ET.SubElement(s, 'framepos', name='px_' + q, objtype='site', objname=f'lm2_{q}_holder_top')
        ET.SubElement(s, 'framezaxis', name='pz_' + q, objtype='site', objname=f'lm2_{q}_holder_top')
    ET.SubElement(s, 'framezaxis', name='torso_z', objtype='body', objname='torso_link')
    if extra is not None: extra(r)
    m = mj.MjModel.from_xml_string(re.sub(r'<keyframe>.*?</keyframe>', '', files['lm2_scene.xml'].decode(), flags=re.S), {'lm2_robot.xml': ET.tostring(r)})
    need((m.nq, m.nv, m.nu, m.neq) == ((43, 41, 29, 0) if extra is None else (50, 47, 29, 0)) and m.opt.timestep == DT / SUBSTEPS and m.body('lm2_empty_tray').id == 31, 'MODEL')
    m.opt.iterations = m.opt.ls_iterations = 10
    m.jnt_actfrcrange[1:30] = np.stack([-PEAK, PEAK], 1)
    for i in range(m.npair):
        n = mj.mj_id2name(m, mj.mjtObj.mjOBJ_PAIR, i) or ''
        if n.startswith('lm2_tray_contact_'): m.pair_friction[i, :2] = grip
        elif n.endswith('foot_floor'): m.pair_friction[i, :2] *= ground
    if body is not None: m.body_mass[:31] *= body; m.body_inertia[:31] *= body[:, None]
    if gain is not None: m.actuator_gainprm[:, 0] *= gain; m.actuator_biasprm[:, 1] *= gain
    k = tray / m.body_mass[31]; m.body_mass[31] *= k; m.body_inertia[31] *= k
    mj.mj_setConst(m, mj.MjData(m)); return m


def load_scene(folder):
    files = {k: (Path(folder) / k).read_bytes() for k in SCENE_SHA}
    for k, v in files.items(): need(hashlib.sha256(v).hexdigest() == SCENE_SHA[k], 'SCENE_CHANGED_' + k)
    return files


class Carry:
    """N robots, each with its own free tray, stepped by mujoco.rollout threads."""
    push_every = 150, 300     # controls

    def __init__(self, files, n, threads, seed=0, tray=(.15, .5), grip=(.6, 1.), vary=True, variants=16, reset_vel=.3, noise=1., build=build_model):
        import mujoco as mj
        from mujoco import rollout
        need(mj.__version__ == '3.2.7', 'MUJOCO_VERSION'); self.mj, self.roll, self.n, self.noise = mj, rollout, n, noise
        r = self.rng = np.random.default_rng(seed); models = []
        for i in range(variants if vary or tray[0] != tray[1] else 1):
            f = (i + .5) / variants; kw = dict(tray=tray[0] + f * (tray[1] - tray[0]), grip=r.uniform(*grip))
            if vary: kw.update(ground=r.uniform(.6, 1.3), body=r.uniform(.93, 1.07, 31), gain=r.uniform(.92, 1.08, ACT))
            models.append(build(files, **kw))
        self.which = np.arange(n) % len(models); self.models = [models[i] for i in self.which]; m = self.m = models[0]
        self.data = [mj.MjData(m) for _ in range(threads)]; adr = lambda s: slice(int(m.sensor(s).adr[0]), int(m.sensor(s).adr[0]) + 3)
        self.a = {k: adr(v) for k, v in dict(lv='local_linvel_pelvis', gy='gyro_pelvis', pl='px_left', pr='px_right', zl='pz_left', zr='pz_right', tz='torso_z').items()}
        lim = m.jnt_range[1:30]; self.lo, self.hi = lim[:, 0].copy(), lim[:, 1].copy()
        # Reset: standing, holders level, tray 1 mm above both pads.
        d = self.data[0]; d.qpos[:36] = np.r_[0, 0, .755, 1, 0, 0, 0, BODY, ARM_POSE]; d.qpos[36:43] = [5, 0, .02, 1, 0, 0, 0]; mj.mj_forward(m, d); extra = d.qpos[43:].copy()
        ids = [m.site(f'lm2_{s}_holder_top').id for s in ('left', 'right')]; p = d.site_xpos[ids].copy(); z = sum(d.site_xmat[i].reshape(3, 3)[:, 2] for i in ids)
        y = p[0] - p[1]; y /= np.linalg.norm(y); z -= z @ y * y; z /= np.linalg.norm(z); x = np.cross(y, z); quat = np.zeros(4); mj.mju_mat2Quat(quat, np.c_[x, y, z].ravel())
        self.q0 = np.r_[d.qpos[:36], p.mean(0) + x * REL0[0] + z * .010, quat, extra]
        u = r.uniform(-1, 1, (256, 3)) * reset_vel; V = np.zeros((256, m.nv)); S = np.zeros((256, m.nsensordata))
        V[:, :2], V[:, 5] = u[:, :2], u[:, 2]; V[:, 35] = u[:, 0] - u[:, 2] * self.q0[37]; V[:, 36] = u[:, 1] + u[:, 2] * self.q0[36]; V[:, 40] = u[:, 2]
        for i in range(256): d.qpos[:], d.qvel[:] = self.q0, V[i]; mj.mj_forward(m, d); S[i] = d.sensordata
        self.pool = V, S; self.level = 1.; self.nq, self.nv = m.nq, m.nv; k = dict(q=m.nq, v=m.nv, w=m.nv, s=m.nsensordata, seen=ACT, last=ACT, cmd=3, want=3, err=3)
        for a_, b in k.items(): setattr(self, a_, np.zeros((n, b)))
        self.t = np.zeros(n, int); self.start = np.zeros(n, int); self.next_push = np.zeros(n, int); self.dphase = np.zeros(n); self.fixed = None
        self.reset(np.ones(n, bool))

    def reset(self, m):
        k = int(m.sum())
        if not k: return
        r, L = self.rng, self.level; i = r.integers(0, 256, k); self.q[m] = self.q0; self.v[m] = self.pool[0][i]; self.s[m] = self.pool[1][i]; self.w[m] = 0
        self.seen[m] = self.last[m] = self.cmd[m] = self.err[m] = 0; self.t[m] = 0; self.dphase[m] = PI2 * DT * r.uniform(1.25, 1.5, k)
        self.start[m] = r.integers(25, 100, k); self.next_push[m] = r.integers(50, 250, k)
        self.want[m] = self.command(k) if self.fixed is None else self.fixed[m]

    def command(self, k):
        r, L = self.rng, self.level; lo, hi = FULL['vx']
        c = np.stack([r.uniform(lo, hi, k), r.uniform(-1, 1, k) * FULL['vy'], r.uniform(-1, 1, k) * FULL['wz']], 1) * L
        u = r.random(k)   # 20% stand, 30% straight, 15% sideways, 15% turn on the spot, 20% mixed
        c[u < .5, 1:] = 0; c[u < .2] = 0; c[(u >= .5) & (u < .65)] *= [0, 1, 0]; c[(u >= .65) & (u < .8)] *= [0, 0, 1]; return c

    def push(self, size, lanes, angle=None):
        a = self.rng.uniform(0, PI2, len(lanes)) if angle is None else angle; self.v[lanes, 0] += size * np.cos(a); self.v[lanes, 1] += size * np.sin(a)

    def features(self):
        q, v, S, a = self.q, self.v, self.s, self.a; w, x, y, z = q[:, 3:7].T
        g = -np.c_[2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); c, s = np.cos(yaw), np.sin(yaw)
        rot = lambda p: np.c_[c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]]
        pad = (S[:, a['pl']] + S[:, a['pr']]) / 2; tw, tx, ty, tz = q[:, 39:43].T
        up = np.c_[2 * (tx * tz + tw * ty), 2 * (ty * tz - tw * tx), 1 - 2 * (tx * tx + ty * ty)]
        return dict(o=np.c_[S[:, a['lv']], S[:, a['gy']], g, self.cmd, q[:, 7:36] - DEFAULT, v[:, 6:35]], rel=rot(q[:, 36:39] - pad), up=rot(up),
                    tv=rot(v[:, 35:38] - v[:, :3]), tw=v[:, 38:41], pads=np.c_[S[:, a['zl']], S[:, a['zr']]], torso=S[:, a['tz']][:, 2],
                    h=q[:, 2], below=pad[:, 2] - q[:, 38], err=self.err)

    def phase(self): return np.maximum(self.t - 1, 0) * self.dphase

    def observe(self, f=None):
        f = self.features() if f is None else f; ph = self.phase()
        ph = np.c_[np.cos(ph), np.cos(ph + np.pi), np.sin(ph), np.sin(ph + np.pi)]; o = np.c_[f['o'], self.seen, ph]
        p = np.c_[o, 10 * f['rel'], f['up'], f['tv'], f['tw'], f['pads'], f['h'], 5 * f['err']]
        return (o + self.noise * NOISE * self.rng.uniform(-1, 1, o.shape)).astype(np.float32), p.astype(np.float32)

    def privileged(self): return Carry.observe(self)[1]

    def step(self, action):
        """One 20 ms control. Pushes come first; returns reward, tray lost, robot fallen, time-out, measures."""
        due = np.flatnonzero(self.t == self.next_push)
        if self.fixed is None and len(due):
            self.push(FULL['push'] * self.level * self.rng.uniform(.3, 1., len(due)), due); self.next_push[due] += self.rng.integers(*self.push_every, len(due))
        go = np.minimum(np.maximum(self.t - self.start, 0) / 50, 1)[:, None]; self.cmd = self.want * go
        prev = np.where((np.abs(self.last).sum(1) == 0)[:, None], action, self.last); self.seen = self.last.copy(); self.last = action.copy()
        u = np.clip(joint_target(action), self.lo, self.hi); st = np.concatenate([np.zeros((self.n, 1)), self.q, self.v], 1)
        out, sen = self.roll.rollout(self.models, self.data, st, u[:, None], nstep=SUBSTEPS, skip_checks=False, initial_warmstart=self.w, persistent_pool=True)
        x = out[:, -1]; bad = ~np.isfinite(x).all(1) | (np.abs(np.nan_to_num(x[:, 1 + self.nq:])).max(1) > 200)
        if bad.any(): x = x.copy(); x[bad] = np.r_[0, self.q0, np.zeros(self.nv)]
        self.q, self.v, self.s = x[:, 1:1 + self.nq].copy(), x[:, 1 + self.nq:].copy(), np.nan_to_num(sen[:, -1]); self.t += 1; f = self.features()
        self.err += AVERAGE * (f['o'][:, [0, 1, 5]] - self.cmd - self.err)   # f['err'] is this array
        r, lost, fall, k = reward(f, action, prev); fall |= bad; lost &= ~fall
        r = np.where(fall, -3., np.where(lost, -1.5, r)); return r.astype(np.float32), lost, fall, (self.t >= 1000) & ~fall & ~lost, k


def reward(f, action, previous):
    o = f['o']; e = o[:, :2] - o[:, 9:11]; v2 = (e ** 2).sum(1); w2 = (o[:, 5] - o[:, 11]) ** 2; deg = 180 / np.pi
    tilt = deg * np.arccos(np.clip(f['up'][:, 2], -1, 1)); pads = deg * np.arccos(np.clip(f['pads'][:, [2, 5]], -1, 1)).max(1)
    slide = np.linalg.norm(f['rel'][:, :2] - REL0, axis=1); hub = lambda x: np.where(x <= 1, x, 2 * np.sqrt(np.maximum(x, 1)) - 1)
    m = np.abs(f['err']); track = 1.5 * np.exp(-(m[:, 0] ** 2 + m[:, 1] ** 2) / .08 ** 2) + .75 * np.exp(-(m[:, 2] / .12) ** 2) - 3. * (m[:, 0] + m[:, 1]) - 1.5 * m[:, 2]
    r = (2. + track + .5 * np.exp(-v2 / .2 ** 2) + .25 * np.exp(-w2 / .35 ** 2) + .5 * np.exp(-(1 - f['torso']) / .02) + 1.5 * np.exp(-(tilt / 10) ** 2)
         + 1. * np.exp(-(slide / .03) ** 2) + .5 * np.exp(-(pads / 12) ** 2) + .3 * np.exp(-(f['tw'][:, :2] ** 2).sum(1)) - .5 * hub((slide / .03) ** 2)
         - .2 * hub((f['tv'][:, :2] ** 2).sum(1) / .15 ** 2) - .05 * ((action - previous) ** 2).sum(1) - .6 * hub(v2 / .25 ** 2) - .15 * hub(w2 / .35 ** 2))
    lost = (tilt > DROP['tilt']) | (slide > DROP['slide']) | (f['below'] > DROP['below']); fall = (f['h'] < .5) | (f['torso'] < .5)
    return DT * r, lost, fall, dict(tilt=tilt, slide=slide, err=np.c_[e, o[:, 5] - o[:, 11]])


# ---- evaluation -------------------------------------------------------------------------------------------------
def wilson(k, n):
    z = 1.96; p = k / n; d = 1 + z * z / n; c = p + z * z / 2 / n; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return [round((c - h) / d, 4), round((c + h) / d, 4)]


def evaluate(files, policy, threads, lanes=32, T=1000, seed=7001, tray=(.2, .4), suites=SUITES, vary=False, trace=None, make=None, detail=None):
    """Deterministic policy with sensor noise. All suites run side by side; pushes hit every 4 s in random directions."""
    names = list(suites); n = lanes * len(names); E = (make or Carry)(files, n, threads, seed, tray=tray, grip=(.8, .8), vary=vary, reset_vel=.2)
    E.fixed = np.repeat([suites[k]['cmd'] for k in names], lanes, 0).astype(float); size = np.repeat([suites[k]['push'] for k in names], lanes)
    E.reset(np.ones(n, bool)); E.start[:] = 50; end = np.full(n, T); why = np.zeros(n, np.int8); K = {}; kick = np.repeat([suites[k].get('kick', 0.) for k in names], lanes)
    for t in range(T):
        if t % 200 == 199:
            E.push(size, np.arange(n))
            if kick.any(): E.kick(kick, np.arange(n))
        _, lost, fall, _, k = E.step(policy(E.observe()[0])); new = (why == 0) & (lost | fall); end[new] = t; why[new] = np.where(fall[new], 2, np.where(k['gone'][new], 3, 1) if 'gone' in k else 1)
        for q, x in k.items(): K.setdefault(q, np.zeros((T,) + x.shape, np.float32))[t] = x
        if why.any():   # park failed lanes, they are finished
            m = why > 0; E.q[m], E.v[m], E.w[m] = E.q0, 0, 0
    out = {}
    for i, name in enumerate(names):
        s = slice(i * lanes, (i + 1) * lanes); ok = why[s] == 0; h = int(ok.sum()); r = dict(lanes=lanes, held=h, wilson=wilson(h, lanes), lost=int((why[s] == 1).sum()), falls=int((why[s] == 2).sum()), median_s=float(np.median(end[s]) * DT))
        if 'gone' in K: r['object_lost'] = int((why[s] == 3).sum())
        if h:
            q = lambda k: K[k][100:, s][:, ok]
            r.update(tilt_mean=round(float(q('tilt').mean()), 2), tilt_p95=round(float(np.percentile(q('tilt'), 95)), 2), slide_cm=round(float(q('slide').mean() * 100), 2),
                     mean_error=q('err').astype(float).mean((0, 1)).round(3).tolist(), rms_error=np.sqrt((q('err').astype(float) ** 2).mean((0, 1))).round(3).tolist())
            if 'gone' in K: r.update(object_tilt_mean=round(float(q('otilt').mean()), 2), object_tilt_p95=round(float(np.percentile(q('otilt'), 95)), 2), object_slide_cm=round(float(q('oslide').mean() * 100), 2))
        out[name] = r
    if detail is not None: detail.update(why=why, robots=E)
    if trace: np.savez_compressed(trace, names=names, end=end, why=why, **{k: v[::5].astype(np.float16) for k, v in K.items()})
    return out


def score(ev):
    """Tray held, no falls, and commands followed: 0.1 m/s or 0.1 rad/s of mean error costs 10% of a suite."""
    miss = sum(r['lanes'] * min(1., float(np.abs(r.get('mean_error', [1, 1, 1])).sum())) for r in ev.values())
    return sum(r['held'] - 2 * r['falls'] for r in ev.values()) - miss - .01 * sum(r.get('tilt_mean', 45.) for r in ev.values())


def numpy_policy(p, mean, std): return lambda o: np.tanh(latent(np, p, o, mean, std))


# ---- PPO --------------------------------------------------------------------------------------------------------
def import_jax():
    shim = Path(os.environ.get('IARL_NVCC_COMPAT', Path.home() / 'nguyenbui/humanoid/G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'))
    if (shim / 'nvcc_compat.py').is_file() and 'jax' not in sys.modules:
        sys.path.insert(0, str(shim)); import nvcc_compat; print('NVCC_COMPAT', nvcc_compat.apply(), flush=True)
    import jax; print('TRAY_DEVICE', jax.default_backend(), jax.devices(), flush=True); return jax


FROZEN = ()     # parameter groups that are not trained


def keep_loss(jp, stop, p, mu, parent, o, mean, std):
    """Stay near LP1's gait."""
    ref = latent(jp, dict(base=parent, arm=stop(p['arm'])), o, mean, std)[:, :15]; return ((jp.tanh(mu[:, :15]) - jp.tanh(ref)) ** 2).sum(1).mean()


def start_params(a, base): return (load_policy(a.policy), sha(a.policy)) if a.policy else (init_params(base, a.seed), LP1_SHA)


def hard_tests(files, policy, a):
    return {f'{k}_{q}': evaluate(files, policy, a.threads, a.final_lanes // 2, seed=9101, tray=w, suites={k: SUITES[k]}, vary=q == 'varied')[k]
            for q, w in (('heavy', (.7, .7)), ('varied', (.15, .5))) for k in ('stand', 'walk04')}


def train(a, task=None):
    """PPO. `task` is a module with the same names as this one (object stage); default: this module."""
    X = task or sys.modules[__name__]
    jax = import_jax(); import jax.numpy as jp, optax
    files = load_scene(a.scene); base, mean, std = load_lp1(a.lp1); params, start = X.start_params(a, base)
    out = Path(a.out); out.mkdir(parents=True); log = open(out / 'train.jsonl', 'x')
    def emit(tag, row): log.write(json.dumps({tag: row}) + '\n'); log.flush(); print('TRAY_' + tag.upper(), json.dumps(row), flush=True)
    to = lambda t: jax.tree_util.tree_map(jp.asarray, t); params = to(params); parent = to([tuple(l) for l in base]); M, S = jp.asarray(mean), jp.asarray(std)
    LO, HI = (jp.log(jp.asarray(x, jp.float32)) for x in getattr(X, 'STD_RANGE', STD_RANGE)); logstd = lambda p: jp.clip(p['log_std'], LO, HI); value = lambda p, s: mlp(jp.tanh, p['value'], s)[:, 0]
    logp = lambda z, mu, ls: (-.5 * ((z - mu) * jp.exp(-ls)) ** 2 - ls).sum(-1)

    @jax.jit
    def act(p, o, s, k):
        mu = X.latent(jp, p, o, M, S); ls = logstd(p); z = mu + jp.exp(ls) * jax.random.normal(k, mu.shape); return z, jp.tanh(z), logp(z, mu, ls), value(p, s)
    value_j = jax.jit(value); mean_j = jax.jit(lambda p, o: jp.tanh(X.latent(jp, p, o, M, S)))

    def loss(p, b, learn):
        mu = X.latent(jp, p, b['o'], M, S); ls = logstd(p); lr_ = logp(b['z'], mu, ls) - b['lp']; ratio = jp.exp(lr_)
        pg = -jp.minimum(ratio * b['adv'], jp.clip(ratio, .8, 1.2) * b['adv']).mean(); vl = ((value(p, b['s']) - b['ret']) ** 2).mean(); kl = (ratio - 1 - lr_).mean()
        keep = X.keep_loss(jp, jax.lax.stop_gradient, p, mu, parent, b['o'], M, S)
        return learn * (pg + a.keep * keep - a.entropy * ls.sum()) + .5 * vl, dict(kl=kl, value_loss=vl, keep=keep)

    opt = optax.chain(optax.clip_by_global_norm(1.), optax.scale_by_adam()); state = opt.init(params)

    @jax.jit
    def update(p, s, b, lr, learn):
        (_, i), g = jax.value_and_grad(loss, has_aux=True)(p, b, learn); g = {k: jax.tree_util.tree_map(jp.zeros_like, v) if k in X.FROZEN else v for k, v in g.items()}; u, s = opt.update(g, s); q = jax.tree_util.tree_map(lambda x, d: x - lr * d, p, u)
        return q, s, dict(i, finite=jp.isfinite(optax.global_norm(g)))

    E = X.Carry(files, a.envs, a.threads, a.seed); E.level = a.level; key = jax.random.PRNGKey(a.seed); rng = np.random.default_rng(a.seed)
    E.reset(np.ones(a.envs, bool)); E.t[:] = 0; o, s = E.observe(); steps = it = 0; t0 = time.time(); best = None; lr = 3e-4; size = a.envs * a.unroll; mb = size // a.minibatches; next_eval = 0; mean_p, keep_p, done_at = None, getattr(a, 'average', 0.), -1     # average > 0: evaluate and save an average of the recent policies

    def check(steps):
        nonlocal best, done_at
        done_at = steps; q = params if mean_p is None else mean_p; pn = jax.tree_util.tree_map(np.asarray, q); f = out / f'tray_{steps:010d}.npz'; ev = X.evaluate(files, lambda x: np.asarray(mean_j(q, x)), a.threads, a.eval_lanes)
        X.save_policy(f, pn, mean, std, dict(steps=steps, level=E.level, start=start)); v = X.score(ev); emit('eval', dict(policy=f.name, score=round(v, 2), level=round(E.level, 2), suites=ev))
        if best is None or v > best[0]: best = (v, f.name, ev)
        (out / 'result.json').write_text(json.dumps(dict(schema=X.SCHEMA, start=start, best=best[1], best_sha256=sha(out / best[1]), eval=best[2], steps=steps, wall_s=round(time.time() - t0),
                                                         args={k: str(v) for k, v in vars(a).items()}), indent=2))
    while steps < a.steps and time.time() - t0 < 3600 * a.max_hours:
        if steps >= next_eval:
            check(steps); next_eval += a.eval_every
            if getattr(X, 'stop', None) and X.stop(steps): break
        learn = it >= a.critic_warmup
        if it == a.critic_warmup: state = opt.init(params); lr = getattr(a, 'lr_start', 3e-5)
        B = {k: [] for k in ('o', 's', 'z', 'lp', 'v', 'r', 'd')}; nl = nf = mv = mf = 0; tl = 0.
        for _ in range(a.unroll):
            key, k = jax.random.split(key); z, ac, lp, v = (np.asarray(x) for x in act(params, o, s, k)); r, lost, fall, late, m = E.step(ac)
            if late.any(): r = r + a.gamma * late * np.asarray(value_j(params, E.privileged()))
            done = lost | fall | late; go = np.abs(E.want).sum(1) > 0; mv += int(go.sum()); mf += int(((lost | fall) & go).sum()); nl += int(lost.sum()); nf += int(fall.sum()); tl += float(np.median(m['tilt']))
            for n_, x in zip(B, (o, s, z, lp, v, r, done)): B[n_].append(x)
            E.reset(done); o, s = E.observe()
        B = {k: np.stack(v) for k, v in B.items()}; nv = np.concatenate([B['v'][1:], np.asarray(value_j(params, s))[None]]); adv = np.zeros_like(B['r']); g = 0.
        for t in reversed(range(a.unroll)):
            c = 1. - B['d'][t]; g = B['r'][t] + a.gamma * nv[t] * c - B['v'][t] + a.gamma * a.lam * c * g; adv[t] = g
        need(np.isfinite(adv).all(), 'NONFINITE_ADVANTAGE'); F = {k: jp.asarray(B[k].reshape((-1,) + B[k].shape[2:])) for k in ('o', 's', 'z', 'lp')}
        F['ret'] = jp.asarray((adv + B['v']).ravel()); F['adv'] = jp.asarray(((adv - adv.mean()) / (adv.std() + 1e-6)).ravel()); steps += size; it += 1; kls = []
        for _ in range(a.epochs):
            perm = rng.permutation(size)
            for j in range(a.minibatches):
                ii = jp.asarray(perm[j * mb:(j + 1) * mb]); params, state, info = update(params, state, {k: v[ii] for k, v in F.items()}, lr, float(learn)); kls.append(float(info['kl']))
                if kls[-1] > .02: break
            if kls[-1] > .02: break
        need(bool(info['finite']), 'NONFINITE_GRADIENT')
        if learn: k = max(kls); lr = float(np.clip(lr * (.8 if k > .016 else 1.1 if k < .008 else 1.), getattr(a, 'lr_min', 1e-5), 5e-4))
        if learn and keep_p: mean_p = params if mean_p is None else jax.tree_util.tree_map(lambda x, y: keep_p * x + (1 - keep_p) * y, mean_p, params)
        fail = 1000 * mf / max(mv, 1)   # walking robots only, standing ones would hide them
        if learn and fail < a.raise_below: E.level = min(1., E.level + .01)   # harder pushes and faster commands
        if it % 5 == 0: emit('train', dict(steps=steps, sps=round(steps / (time.time() - t0)), level=round(E.level, 2), lost=nl, falls=nf, fail_per_1000=round(fail, 2), reward=round(float(B['r'].mean() / DT), 3),
                                           tilt=round(tl / a.unroll, 2), kl=round(max(kls), 4), lr=lr, keep=round(float(info['keep']), 4), value=round(float(info['value_loss']), 4)))
    if done_at != steps: check(steps)
    if getattr(X, 'stop', None): return out / best[1]     # a sprint: the caller judges the result
    policy = X.numpy_policy(X.load_policy(out / best[1]), mean, std); final = X.evaluate(files, policy, a.threads, a.final_lanes, seed=9001, trace=out / 'final_trace.npz')
    hard = X.hard_tests(files, policy, a)
    verdict = X.accept(final); r = json.loads((out / 'result.json').read_text()); r.update(final=final, hard=hard, acceptance=verdict); (out / 'result.json').write_text(json.dumps(r, indent=2))
    emit('final', dict(policy=best[1], suites=final, hard=hard, acceptance=verdict))


LIMITS = dict(stand=.95, stand_push=.90, walk02=.95, walk04=.95, walk04_push=.80, turn=.95, side=.95)
TRACK = dict(walk02=(0, .07), walk04=(0, .10), turn=(2, .15), side=(1, .08))     # largest mean error on the commanded axis


def accept(ev):
    """Fixed before the Lab run. Other suites are reported only."""
    c = {f'{k}_held': ev[k]['held'] >= v * ev[k]['lanes'] for k, v in LIMITS.items()}; c.update({f'{k}_falls': ev[k]['falls'] <= (LIMITS[k] < .95 and 1 - LIMITS[k] or .03) * ev[k]['lanes'] for k in LIMITS})
    c.update({f'{k}_tracking': abs(ev[k].get('mean_error', [9, 9, 9])[i]) <= v for k, (i, v) in TRACK.items()})
    c['tilt'] = all(ev[k].get('tilt_p95', 90.) <= 15. for k in LIMITS); return dict(checks=c, passed=bool(all(c.values())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('check', 'train', 'eval')); p.add_argument('--lp1', required=True); p.add_argument('--scene', required=True); p.add_argument('--policy'); p.add_argument('--out')
    f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('threads', int, os.cpu_count()); f('seed', int, 0); f('steps', float, 160e6); f('envs', int, 4096); f('unroll', int, 48); f('epochs', int, 4); f('minibatches', int, 16)
    f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('keep', float, .05); f('critic-warmup', int, 5); f('level', float, .7); f('raise-below', float, 4.)
    f('eval-every', float, 8e6); f('eval-lanes', int, 64); f('final-lanes', int, 256); f('max-hours', float, 6.)
    a = p.parse_args()
    if a.command == 'check': a.steps, a.envs, a.unroll, a.eval_lanes, a.final_lanes, a.critic_warmup, a.eval_every = 3 * 256 * 8, 256, 8, 4, 8, 1, 1e12
    if a.command == 'eval':
        files = load_scene(a.scene); base, mean, std = load_lp1(a.lp1); q = load_policy(a.policy) if a.policy else init_params(base)
        for k, v in evaluate(files, numpy_policy(q, mean, std), a.threads, a.eval_lanes).items(): print('TRAY_SUITE', k, json.dumps(v), flush=True)
        return
    if not a.out: p.error('train and check need --out')
    train(a)


if __name__ == '__main__': main()
