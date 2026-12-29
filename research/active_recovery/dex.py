#!/usr/bin/env python3
"""HM5 step 2: Unitree Dex3-1 hands (three fingers, 7 joints each) on the G1, and picking up small things with one hand.

The rubber hands of the training model are replaced by the Dex3 link tree of MuJoCo Menagerie (file dex3_hands.npz, Unitree, BSD-3).
The walker is the one trained for carrying (carry.py); it never sees the fingers, only the 0.53 kg more per wrist. The arm is moved by
inverse kinematics, the fingers close until their torque limit for the grip is reached. Object poses are taken from the simulation.

  python dex.py eval --data D.npz --policy P.npz --hands dex3_hands.npz [--episodes 48] [--video FILE.mp4] [--floor]
  python dex.py walk --data D.npz --policy P.npz --hands dex3_hands.npz        (balance with rubber hands against Dex3)
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
if __package__: from . import lateral_push as L, height as H, carry as C
else: sys.path.insert(0, str(Path(__file__).resolve().parent)); import lateral_push as L, height as H, carry as C

DT = L.DT
SIDES = ('left', 'right')
WALL = .12                                        # height of the basket (m); inside it is 26 x 32 cm
FKP, FKD, FARM, FFRIC = 2., .06, .002, .05        # finger position gain (N m/rad), damping, rotor inertia, dry friction
GRASP = np.array([.112, -.052, 0.])               # centre of a held object in the left wrist frame: between thumb, palm and fingers
OPEN = np.array([0., -.6, 0., 0., 0., 0., 0.])    # thumb 0-2, middle 0-1, index 0-1 of the left hand; the right hand is the mirror image
SHUT = np.array([0., 1.0, 1.4, -1.5, -1.6, -1.5, -1.6])
SIGN = np.array([1., -1, -1, -1, -1, -1, -1])
quat = lambda a: np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])


def load_hands(path):
    z = np.load(path, allow_pickle=False); info = json.loads(str(z['info'])); order = ('thumb_0', 'thumb_1', 'thumb_2', 'middle_0', 'middle_1', 'index_0', 'index_1')
    return dict(info=info, joints=[f'{s}_hand_{k}_joint' for s in SIDES for k in order], mesh={k[2:]: (z[k], z['f_' + k[2:]]) for k in z.files if k.startswith('v_')})


def lump(m, hands):
    """The same robot without fingers but with the weight of the Dex3 at its wrists; used for kinematics and gravity compensation."""
    import mujoco as mj
    for side in SIDES:
        P, M, S, I = {}, 0., np.zeros(3), np.zeros((3, 3)); parts = []
        for r in hands['info'][side]:
            wrist = 'joint' in r; p0, R0 = P.get(r['parent'], (np.zeros(3), np.eye(3))) if wrist else (np.zeros(3), np.eye(3)); R = np.zeros(9); mj.mju_quat2Mat(R, np.array(r['quat'])); R = R0 @ R.reshape(3, 3) if wrist else np.eye(3); p = p0 + R0 @ np.array(r['pos']) if wrist else np.zeros(3); P[r['name']] = (p, R)
            Q = np.zeros(9); mj.mju_quat2Mat(Q, np.array(r['iquat'])); Q = R @ Q.reshape(3, 3); parts.append((r['mass'], p + R @ np.array(r['ipos']), Q @ np.diag(r['inertia']) @ Q.T))
        M = sum(a for a, _, _ in parts); c = sum(a * b for a, b, _ in parts) / M; I = sum(J + a * ((b - c) @ (b - c) * np.eye(3) - np.outer(b - c, b - c)) for a, b, J in parts)
        w, V = np.linalg.eigh(I); V[:, 0] *= np.sign(np.linalg.det(V)); q = np.zeros(4); mj.mju_mat2Quat(q, V.ravel()); i = m.body(side + '_wrist_yaw_link').id; m.body_mass[i], m.body_ipos[i], m.body_iquat[i], m.body_inertia[i] = M, c, q, w
    mj.mj_setConst(m, mj.MjData(m))


def add_hands(s, B, pair, world, body, hands, thing=None, mu=.8, show=False):
    """Fingers under both wrists. Contact shapes are capsules and one plate per hand; they touch the object, the furniture and each other."""
    import mujoco as mj
    si = [.9, .95, .001, .5, 2]; by = {b.name: b for b in B}; G = mj.mjtGeom; free = [w for w in world]
    for k, side in enumerate(SIDES):
        sg = 1 - 2 * k; names = []
        for r in hands['info'][side]:
            if 'joint' not in r:
                b = by[r['name']]; b.mass, b.ipos, b.iquat, b.inertia = r['mass'], r['ipos'], r['iquat'], r['inertia']; shapes = [('palm', G.mjGEOM_BOX, [.045, .018, .040], [.086, .003 * sg, 0], None)]
            else:
                b = by[r['parent']].add_body(); by[r['name']] = b; b.name = r['name']; b.pos, b.quat, b.explicitinertial = r['pos'], r['quat'], True; b.mass, b.ipos, b.iquat, b.inertia = r['mass'], r['ipos'], r['iquat'], r['inertia']
                j = b.add_joint(); j.name = r['joint']; j.axis = r['axis']; j.range = r['range']; j.limited = 1; j.armature, j.damping, j.frictionloss = FARM, FKD, FFRIC; t = r['torque']
                a = s.add_actuator(); a.name = r['joint']; a.trntype = mj.mjtTrn.mjTRN_JOINT; a.target = r['joint']; a.gaintype, a.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE; a.gainprm = [FKP] + [0] * 9; a.biasprm = [0, -FKP] + [0] * 8; a.ctrllimited = 0; a.forcelimited = 1; a.forcerange = [-t, t]
                n = r['name'].split('hand_')[1]; tip = n in ('thumb_2_link', 'middle_1_link', 'index_1_link'); u = np.array([0, -sg, 0]) if 'thumb' in n else np.array([1., 0, 0]); rad = .0085 if tip else .0115
                if n == 'thumb_0_link': continue
                shapes = [(n + str(e), G.mjGEOM_CAPSULE, [rad, 0, 0], None, [*(u * .004 + [0, 0, e * (.0128 - rad)]), *(u * (.043 if tip else .042) + [0, 0, e * (.0128 - rad)])]) for e in ((-1, 1) if tip else (0,))]
            for nm, ty, size, pos, ft in shapes:
                g = b.add_geom(); g.name = f'dex_{side}_{nm}'; g.type = ty; g.size = size; g.contype = g.conaffinity = 0; g.mass = 0.; g.group = 3 if show else 0; g.rgba = [.25, .25, .27, 1]; names.append((g.name, nm))
                if pos is not None: g.pos = pos
                if ft is not None: g.fromto = ft
        for g, nm in names:
            for w in free: pair(g, w, 3, [.7, .7, .005, 0, 0], [.01, 1], si)
            if thing: pair(g, thing, 4, [mu, mu, .01, 0, 0], [.01, 1], si)
        for a, na in names:
            for b_, nb in names:
                if 'thumb' in na and nb[:3] in ('mid', 'ind'): pair(a, b_, 1, [0, 0, 0, 0, 0], [.02, 1], si)
    for k in list(s.keys): k.delete()


def build(base, scene, hands, show=False):
    """(engine model with fingers, plain model for kinematics)."""
    import mujoco as mj
    kind, size, mass, mu = scene['thing']; half = np.array(size, float)

    def thing(s, B, pair, world, body):
        si = [.9, .95, .001, .5, 2]; b = s.worldbody.add_body(); b.name = 'box'; b.pos = [0, 0, 5]; b.explicitinertial = True; b.ipos = [0, 0, 0]; b.iquat = [1, 0, 0, 0]; b.mass = mass; x, y, z = half; b.inertia = [mass / 3 * (y * y + z * z), mass / 3 * (x * x + z * z), mass / 3 * (x * x + y * y)] if kind == 'box' else [mass * (x * x / 4 + z * z / 3)] * 2 + [mass * x * x / 2]
        q = b.add_joint(); q.name = 'box'; q.type = mj.mjtJoint.mjJNT_FREE; q.damping = 1e-4; g = b.add_geom(); g.name = 'thing'; g.type = mj.mjtGeom.mjGEOM_BOX if kind == 'box' else mj.mjtGeom.mjGEOM_CYLINDER; g.size = half if kind == 'box' else [half[0], half[2], 0]; g.contype = g.conaffinity = 0; g.rgba = [.85, .3, .2, 1]
        for w in world: pair(w, 'thing', 4, [.6, .6, .01, 0, 0], [.01, 1], si)

    def full(s, B, pair, world, body):
        o = s.option; o.iterations, o.ls_iterations, o.impratio, o.cone, o.noslip_iterations = 30, 20, 10., 1, 4; o.enableflags |= int(mj.mjtEnableBit.mjENBL_NATIVECCD); thing(s, B, pair, world, body); add_hands(s, B, pair, world, body, hands, 'thing', mu, show)

    def plain(s, B, pair, world, body):
        thing(s, B, pair, world, body)
        for k in s.keys: k.qpos = np.concatenate([k.qpos, [0, 0, 5, 1, 0, 0, 0]])
    m = C.rebuild(base, None, scene['tables'], full); r = C.rebuild(base, None, scene['tables'], plain); lump(r, hands); return m, r


class World(C.World):
    """Same layout as carry.World (robot, then object); the finger joints are kept apart in `f`, `fv`, wherever the engine puts them."""

    def __init__(self, z, meta, scenes, threads, hands):
        L.Walkers.__init__(self, z, meta, 1, threads); mj = self.mj; base = self.m; self.n = n = len(scenes); w = [i for i, k in enumerate(self.names) if 'wrist' in k]
        base.actuator_gainprm[w, 0] = C.WRIST_KP; base.actuator_biasprm[w, 1] = -C.WRIST_KP; base.dof_damping[np.array(w) + 6] = C.WRIST_KD; self.kp = self.kp.copy(); self.kp[w] = C.WRIST_KP
        both = [build(base, s, hands) for s in scenes]; self.engine = [a for a, _ in both]; self.models = [b for _, b in both]; self.m = self.models[0]; e = self.engine[0]; self.data = [mj.MjData(e) for _ in range(threads)]
        names = [base.joint(i).name for i in range(base.njnt)] + ['box'] + hands['joints']; self.iq, self.iv = [], []
        for k in names: j = e.joint(k).id; f = e.jnt_type[j] == 0; a, b = e.jnt_qposadr[j], e.jnt_dofadr[j]; self.iq += list(range(a, a + (7 if f else 1))); self.iv += list(range(b, b + (6 if f else 1)))
        assert len(self.iq) == e.nq and len(self.iv) == e.nv and e.sensor_adr.tolist() == base.sensor_adr.tolist() and [e.actuator(29 + i).name for i in range(14)] == [e.actuator(i).name for i in range(29, 43)]
        assert len({(x.ngeom, x.npair, x.nbody, x.nv) for x in self.engine}) == 1, 'scenes of different size cannot share the simulation memory'
        self.ia = [e.actuator(k).id for k in [base.actuator(i).name for i in range(29)] + hands['joints']]; self.ft = np.zeros((n, 14)); self.ft[:, :7], self.ft[:, 7:] = OPEN, OPEN * SIGN
        self.force = np.zeros((n, L.ACT), np.float32); self.x = np.zeros((n, 43)); self.x[:, 3] = self.x[:, 39] = 1; self.xv = np.zeros((n, 41)); self.f = self.ft.copy(); self.fv = np.zeros((n, 14)); self.acc = np.zeros((n, e.nv)); self.s = np.zeros((n, e.nsensordata)); self.q, self.v = self.x[:, :36], self.xv[:, :35]; self.box = self.x[:, 36:]

    def step(self, target, nstep=L.SUBSTEPS):
        e = self.engine[0]; st = np.zeros((self.n, 1 + e.nq + e.nv)); st[:, 1 + np.array(self.iq)] = np.concatenate([self.x, self.f], 1); st[:, 1 + e.nq + np.array(self.iv)] = np.concatenate([self.xv, self.fv], 1); u = np.zeros((self.n, 1, e.nu)); u[:, 0, self.ia] = np.concatenate([target, self.ft], 1)
        out, sd = self.ro.rollout(self.engine, self.data, st, u, nstep=nstep, skip_checks=False, persistent_pool=True, initial_warmstart=self.acc); y = out[:, -1]; bad = ~np.isfinite(y).all(1) | (np.abs(y[:, 1 + e.nq:1 + e.nq + 35]).max(1) > 200)
        q, v = y[:, 1 + np.array(self.iq)], y[:, 1 + e.nq + np.array(self.iv)]; self.x[:], self.f[:] = q[:, :43], q[:, 43:]; self.xv[:], self.fv[:] = v[:, :41], v[:, 41:]; self.s = sd[:, -1].copy(); self.target = np.array(target); self.acc = np.nan_to_num((y - (out[:, -2] if nstep > 1 else st))[:, 1 + e.nq:] / e.opt.timestep)   # start of the next solve; otherwise it would come from whichever scene used the thread before
        return bad

    def grip(self, i, k): return np.clip(FKP * (self.ft[i] - self.f[i]), -1.4, 1.4)[7 * k:7 * k + 7]


class Picker(C.Operator):
    """One hand: approach -> align -> squat -> reach -> close -> lift -> rise -> back -> carry -> place -> lower -> open -> leave -> done."""
    SIDE = .16                            # object this far to the side of the pelvis (m)
    OUT = .10                             # the open hand comes in from this far outside (m)
    HOLD = (.38, .16, .05)                # held object relative to the pelvis: forward, sideways, up
    LIFT = .10
    TOES = .28                            # upright pelvis to table edge at least (m)

    def __init__(self, W, i, scene):
        kind, size, mass, mu = scene['thing']; super().__init__(W, i, dict(scene, box=(size, mass, mu))); self.k = scene.get('hand', 0); self.sg = 1 - 2 * self.k; self.gr = GRASP * (1, self.sg, 1); self.half = float(size[2]); self.close = 0.; self.slip = self.seed = None; self.level = 0.; self.queue = []; self.f0, self.fu = None, 0.; self.basket = bool(scene.get('basket')); self.gone = 0
        g = self.arms.g[self.k]; self.off = W.models[i].geom_pos[g] - self.gr; self.rel = None; self.want_drop = 0; self.fell_out = 0; self.pitch = 0.; self.tries = 0; self.corr = np.zeros(3); self.err = np.full(3, .1); self.hand_ready = self._ready(.12)

    def _ready(self, up):
        """Arm posture with the open hand beside the body, `up` above the pelvis."""
        A = self.arms; x = A.nominal(0., 0., H.H0); keep = A.cmd.copy(); A.cmd = A.rest.copy(); p = np.array([.22, .30 * self.sg, H.H0 + up])
        for _ in range(60): self._solve(x, p, np.eye(3), 0., rate=20.)
        r = A.cmd.copy(); A.cmd = keep; return r

    def frame(self, yaw):
        c, s, a, b = math.cos(yaw), math.sin(yaw), math.cos(self.pitch), math.sin(self.pitch); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.array([[a, 0, b], [0, 1, 0], [-b, 0, a]])

    def turned(self, R):
        a = float(np.linalg.norm(self.rv)); u = self.rv / (a + 1e-9); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]); return (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ R

    def drive(self, *a, **k):
        self.LEAST = C.Operator.LEAST / float(np.clip((self.h - .45) / .1, .4, 1)); return super().drive(*a, **k)   # the task scales commands down in a crouch

    def _solve(self, x, p, R, load, rate=2.):
        """Arm k brings its grasp point to p with hand frame R; the other arm stays at rest."""
        A, k = self.arms, self.k; o = 1 - k; so = slice(7 * o, 7 * o + 7); mine = p + R @ self.off; hold = A.cmd[so].copy(); d = A.where(x); f = [np.zeros(3), np.zeros(3)]; f[k] = np.array([0, 0, load]); pos = [None, None]; pos[k], pos[o] = mine, d[o]; ax = [None, None]; ax[k] = R; ax[o] = A.d.xmat[A.b[o]].reshape(3, 3).copy()
        A.solve(x, pos, ax, f, rate=rate)
        if rate < 5. and A.error[k] > .04 and self.t % 10 == 0:   # stuck in a bad elbow posture? start again from the ready posture and go there if that is better
            q, e, c = A.cmd.copy(), A.error[k], A.out.copy(); A.cmd = self.hand_ready.copy()
            for _ in range(20): A.solve(x, pos, ax, f, rate=20.)
            self.seed = A.cmd[7 * k:7 * k + 7].copy() if A.error[k] < .5 * e else None; A.cmd, A.error[k], A.out = q, e, c
        if self.seed is not None:
            m = slice(7 * k, 7 * k + 7); st = np.clip(self.seed - A.cmd[m], -3. * DT, 3. * DT); A.cmd[m] += st; A.out[m] += st
            if np.abs(self.seed - A.cmd[m]).max() < .05: self.seed = None
        A.cmd[so] = hold + np.clip(A.rest[so] - hold, -DT, DT); A.out[so] = A.cmd[so]; self.miss = float(A.error[k]); return A.out

    def at(self):
        """Measured grasp point and hand frame."""
        A = self.arms; g = A.actual(self.W.x[self.i])[self.k]; R = A.d.xmat[A.b[self.k]].reshape(3, 3).copy(); return g - R @ self.off, R

    @staticmethod
    def crouch_for(z): return float(np.interp(z, (.12, .30, .42, .56, .70, .82), (.30, .36, .52, .54, .64, H.H0)))

    def stand(self, z): return float(np.interp(self.crouch_for(z), (.3, .5, .56, .64, H.H0), (.40, .43, .42, .39, .37)))   # knees stay clear of the table edge

    def spot(self, p, yaw, z, extra=0., up=False):
        """Pelvis position for an object at p; up: where to stand before squatting, which moves the pelvis back."""
        d = self.stand(z) - extra
        if up: d = max(d - self.back(self.crouch_for(z)), .34 if self.basket and z == self.scene['goal'][2] + WALL + .015 else max(self.TOES + self.size[0] + .03, float(np.interp(self.crouch_for(z), (.5, .64), (.345, .375)))) if z - self.half > .05 else .28)
        return np.asarray(p[:2]) + C.rot2(yaw) @ np.array([-d, -self.sg * self.SIDE])

    def step(self):
        W, i = self.W, self.i; self.follow(); q = W.q[i]; bx = self.see(W.box[i]); obj = bx[:3].copy(); s = self.scene; T = (self.t - self.t0) * DT; ph = self.phase; a = C.yaw_of(q[3:7]); self.v = np.zeros(3); goal, gy = np.array(s['goal'][:3]), s['goal'][3]; goal[2] += (WALL + .015) * self.basket; fwd = lambda y: np.array([math.cos(y), math.sin(y)])
        want, p, R, load, rate, measured = 1., None, None, 0., 2., True; here, Rh = self.at(); up = 1 - 2 * (bx[4] ** 2 + bx[5] ** 2)
        if ph in ('lift', 'rise', 'back', 'carry', 'place', 'lower'):
            self.fell_out = self.fell_out + 1 if np.linalg.norm(obj - here) > self.half + .06 else 0
            if self.fell_out > 10: self.losses += 1; self.close = 0.; self.go('leave'); ph = 'leave'; T = 0.; self.lostit = True
        if ph in ('approach', 'align', 'squat'): self.pick, self.pz, self.py = obj.copy(), obj[2], s['box_pose'][3]
        if ph in ('approach', 'align', 'squat', 'reach'):
            self.gone = self.gone + 1 if up < .7 or abs(obj[2] - s['box_pose'][2]) > .05 else 0
            if self.gone > 25: self.go('leave'); ph = 'leave'; T = 0.; self.close = 0.   # it fell over; this hand can only take standing things
        y0 = self.py; tilt = float(np.interp(self.pz - self.half, (0., .1, .35, .5), (.5, .45, .3, .12)))   # near the floor the arm cannot bring the hand level
        gz = max(self.pz, self.pz - self.half + min(.1 * math.sin(tilt) + .04 * math.cos(tilt) + .008, 2 * self.half - .02)); self.g_up = gz - self.pz   # low things are held above their middle: fingertips clear of the table
        if ph in ('lift', 'rise', 'back', 'carry', 'place', 'lower'):   # the fingers align the thing with the hand: turn the hand until the thing is upright
            w_, x_, y_, z_ = bx[3:7]; ax = Rh.T @ np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), up]); self.level += .02 * (math.atan2(-ax[0], max(ax[2], .3)) - self.level); tilt = float(np.clip(self.level, -.1, .6)) if ph != 'lift' else self.pitch
        else: self.level = self.pitch
        if ph == 'approach':
            want = 0.
            if self.drive(self.spot(self.pick, y0, self.pz, -.35), y0, (.10, .12)): self.go('align')
        elif ph == 'align':
            if T < DT / 2 or self.t == self.t0 + 1: self.hand_ready = self._ready(float(np.clip(gz + .15 - self.crouch_for(gz), .05, .22)))   # above the table edge all the way down
            if T > .8 and self.drive(self.spot(self.pick, y0, self.pz, up=True) + C.rot2(y0) @ self.bias, y0, (.025 + .003 * min(T, 8), .05)): self.settle += 1
            else: self.settle = 0
            if self.settle > 15: self.settle = 0; self.go('squat')
        elif ph == 'squat':
            self.goal_h = self.crouch_for(gz); self.corr[:] = 0; self.err[:] = .1; self.pre = None
            if T > abs(H.H0 - self.goal_h) / H.RATE + .5: self.go('reach')
        elif ph in ('reach', 'close'):
            self.goal_h = self.crouch_for(gz); self.pitch = tilt; R = self.frame(y0); near = max(0., self.size[1] + .028 - abs(GRASP[1])); side = float(np.interp(T, (2.2, 3.5), (self.OUT, near))) if ph == 'reach' else near; high = .14 * float(np.interp(T, (1.2, 2.), (1, 0))) if ph == 'reach' else 0.; tgt = obj if ph == 'reach' else self.pick
            p = np.array([tgt[0], tgt[1], gz]) + R @ np.array([0, self.sg * side, 0]) + [0, 0, high]
            if ph == 'reach' and T > 1.2: e = p - here; self.corr = np.clip(self.corr + DT * (1.5 * e if self.miss < .03 else -2. * self.corr), -.08, .08); self.err += .1 * (e - self.err)   # out of reach: let go of the correction instead of winding it up
            if ph == 'reach' and self.pre is None: self.pre = (C.rot2(-a) @ (here[:2] - q[:2]), here[2])
            if ph == 'reach' and T < 1.2: u = T / 1.2; u = u * u * (3 - 2 * u); p0 = np.array([*(q[:2] + C.rot2(a) @ self.pre[0]), max(self.pre[1], gz + .14)]); p = p0 + u * (p - p0)   # over the table edge, not into it
            ok = np.abs(self.err).max() < .02; self.pick[:2] = obj[:2] if ph == 'reach' else self.pick[:2]; p = p + self.corr
            if ph == 'reach' and T > 3.7 and ok: self.go('close')
            elif ph == 'reach' and T > 6.: self.tries += 1; self.bias = np.clip(self.bias + (C.rot2(-y0) @ self.err[:2]), -.12, .12); self.go('again' if self.tries < 4 else 'done')
            if ph == 'close':
                self.close = min(1., T / .7)
                if T > 1.3: b = self.arms.where(self.body())[self.k]; self.held = obj - here; self.rel = b - self.frame(0.) @ self.off; self.go('lift')
        elif ph == 'again':
            p = None; self.goal_h = H.H0 if T > .6 else self.h
            if T > 1.5 and self.h > H.H0 - .01: self.go('align')
        elif ph in ('lift', 'rise', 'back', 'carry', 'place', 'lower'):
            measured = False; load = self.mass * 9.81; self.close = 1.; tgt = np.array(self.HOLD) * (1, self.sg, 1); mv = lambda t, r: np.clip(t - self.rel, -r * DT, r * DT)
            if ph == 'lift':
                self.rel[2] += .15 * DT
                if T > self.LIFT / .15: self.go('rise')
            elif ph == 'rise':
                self.goal_h = H.H0; self.rel += mv(tgt + [0, 0, self.h], .30) * (.4, .4, 1); self.rel[2] = max(self.rel[2], 0.)
                if self.h > H.H0 - .01 and T > 1.2: self.go('back')
            elif ph == 'back':
                self.rel += mv(tgt + [0, 0, self.h], .2)
                if self.drive(self.spot(self.pick, y0, self.pz, -.35), y0, (.10, .15), (.3, .2, .4)) or T > 7: self.go('carry')
            elif ph == 'carry':
                self.rel += mv(tgt + [0, 0, self.h], .2)
                if self.drive(self.spot(goal, gy, goal[2], -.35), gy, (.10, .10), (.4, .2, .5)): self.go('place')
            elif ph == 'place':
                self.rel += mv(np.array([tgt[0], tgt[1], max(self.h + self.HOLD[2], goal[2] + self.g_up + .10)]), .2)
                if self.drive(self.spot(goal, gy, goal[2], up=True) + C.rot2(gy) @ self.shift, gy, (.03 + .003 * min(T, 6), .05 + .008 * min(T, 6)), (.3, .2, .4)): self.settle += 1
                else: self.settle = 0
                if self.h < H.H0 - .02: self.v = np.zeros(3); self.settle = 0; self.rel[2] += (.5 * H.RATE + .1) * DT * (self.rel[2] < self.h + self.HOLD[2])   # up first, then step
                if self.settle > 15 and self.h > H.H0 - .01: self.settle = 0; self.go('lower'); self.low = 0; self.pw = None; self.zs[:] = np.inf
            elif self.pw is None:   # squat with the hand kept in front of the body, above the surface
                self.goal_h = self.crouch_for(goal[2] + self.g_up); z = max(goal[2] + self.g_up + .07, self.h + self.HOLD[2] - .1); self.rel += np.clip(np.array([self.stand(goal[2] + self.g_up) - .01, tgt[1], z]) - self.rel, -.25 * DT, .25 * DT)
                if abs(self.h - self.goal_h) < .01 and self.rel[2] < z + .02: self.pw = here.copy(); self.yw = C.yaw_of(q[3:7]); self.corr[:] = 0; self.rv = np.zeros(3); self.over = False; self.exy = np.array([.1, .1]); self.t0 = self.t; self.zs[:] = np.inf
            else:   # hand steered in the room, not relative to the swaying body; the thing is turned upright and set down slowly
                off = obj - here; self.exy += .04 * (obj[:2] - goal[:2] - self.exy); free = not self.over; self.over |= T > .8 and np.linalg.norm(self.exy) < (.015 if T < 2 else .06 if self.basket else .03 if T < 5 else .04) or T > (5. if self.basket else 12.)   # not over its place: do not let go, it would tip over the edge
                d = goal[:2] - off[:2] - self.pw[:2]; self.pw[:2] += d * min(1., .15 * DT / (np.linalg.norm(d) + 1e-9)); z = goal[2] - off[2] + (.04 if not self.over else 0. if self.basket else -.03); self.pw[2] += np.clip(z - self.pw[2], -(.06 if self.over else .2) * DT, .2 * DT)
                self.corr = np.clip(self.corr + DT * (1.5 * (self.pw - here) if self.miss < .03 else -2. * self.corr), -.08, .08); self.yw += float(np.clip(C.wrap(gy - self.yw), -.2 * DT, .2 * DT))
                w_, x_, y_, z_ = bx[3:7]; self.rv = np.clip(self.rv + 1. * DT * np.cross([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), up], [0, 0, 1.]), -.35, .35)
                if free: self.corr0 = self.corr.copy()
                miss = C.rot2(-gy) @ (self.spot(goal, gy, goal[2]) - q[:2]); far = np.abs(miss).max() > .06 and self.miss > .03
                self.zs = np.roll(self.zs, 1); self.zs[0] = obj[2]; down = obj[2] < goal[2] + .03 if self.basket else obj[2] < goal[2] + .02 and self.pw[2] < here[2] - .01   # it no longer follows the hand
                self.low = self.low + 1 if self.over and down and abs(self.zs[:5].mean() - self.zs[5:].mean()) < .002 else 0
                if (T > 2.5 and far and not self.over or T > (9. if self.over else 5.5)) and self.again < 5 and not self.basket: self.again += 1; self.shift = np.clip(.5 * self.shift + miss, -.12, .12); self.go('place'); self.rel = np.array([*(C.rot2(-a) @ (here[:2] - q[:2])), here[2]])   # too far away: stand up, step, try again
                elif self.low > 10 or T > 16: self.fix = here + self.corr0; self.fR = self.turned(self.frame(self.yw)); self.go('open')
            world = ph == 'lower' and self.pw is not None; measured = world
            if not world: self.pitch += float(np.clip(tilt - self.pitch, -.25 * DT, .25 * DT))
            p, R = (self.rel, self.frame(0.)) if not world else (self.pw + self.corr, self.turned(self.frame(self.yw)))
        elif ph in ('open', 'leave'):
            self.close = max(0., 1 - T / .25) if ph == 'open' else 0.; self.goal_h = self.h
            if ph == 'open': R = self.fR; p = self.fix.copy()
            if ph == 'open' and T > .5 and not self.basket: p = p + R @ np.array([-.03 * min(1., (T - .5) / .4), self.sg * self.OUT * float(np.clip((T - .7) / .8, 0, 1)), 0])   # thumb away from the thing first, then sideways
            if ph == 'open' and T > (.5 if self.basket else 1.5): p = p + [0, 0, .16 * min(1., (T - (.5 if self.basket else 1.5)) / .8)]
            if ph == 'open' and T > 2.4: self.go('leave')
            if ph == 'leave':
                self.goal_h = H.H0; want = float(T < 3.); self.v = np.array([-.3 if self.basket else -.25, 0, 0]) if (0. if self.basket else 1.) < T < 3.5 and self.h > .5 else np.zeros(3)   # rising carries the body forwards: away from the basket at once
                if T > 4.5: self.go('done')
        if ph == 'done':
            want = 0.; self.goal_h = H.H0
            if self.post is None: self.post = (q[:2].copy(), a)
            if self.h > H.H0 - .01: self.away = self.drive(*self.post, (.05, .1) if self.away else (.15, .25), (.3, .2, .3)) is False
        if self.phase in ('approach', 'align', 'back', 'carry', 'place'): self.goal_h = H.H0
        r = H.RATE * (.5 if ph in ('rise', 'lower') else 1.) * DT; self.h += float(np.clip(self.goal_h - self.h, -r, r)); self.w = float(np.clip(self.w + (C.U.BLEND if want else -C.U.BLEND), 0, 1)); A = self.arms
        if p is None: tgt = A.cmd if ph == 'leave' and T < 2.8 and not self.basket else self.hand_ready if ph in ('align', 'squat', 'again', 'leave') else A.rest; A.cmd = A.cmd + np.clip(tgt - A.cmd, -1.5 * DT, 1.5 * DT); A.out = A.cmd.copy()
        else: self._solve(W.x[i] if measured else self.body(), p, R, load)
        self._fingers(); self._balance(ph in ('lift', 'rise', 'back', 'carry', 'place', 'lower'), ph in ('squat', 'reach', 'close', 'lower')); c = slice(7 * self.k, 7 * self.k + 7)
        late = s.get('delay', 0)
        if late: self.queue.append((A.out.copy(), W.ft[i, c].copy())); o_, W.ft[i, c] = self.queue[0]; self.queue = self.queue[-late:]; return o_
        return A.out

    def _fingers(self):
        W, i, c = self.W, self.i, slice(7 * self.k, 7 * self.k + 7); side = np.ones(7) if self.k == 0 else SIGN; now = W.f[i, c]
        if self.phase in ('open', 'leave'):   # straight outwards from where they are, the thumb first: otherwise the thing leans on it when the others let go
            if self.f0 is None: self.f0 = now.copy()
            self.fu += DT; u = np.clip((self.fu - np.array([0, 0, 0, .2, .2, .2, .2])) / .25, 0, 1); W.ft[i, c] = self.f0 + u * (OPEN * side - self.f0); return
        self.f0, self.fu = None, 0.; f = (OPEN + (SHUT - OPEN) * self.close) * side; g = self.scene.get('grip', .8) / FKP; W.ft[i, c] = np.clip(f, now - g, now + g) if self.close > 0 else f   # never more than the grip torque

    def _balance(self, holding, bow):
        if self.t % 5 == 0: self.goal_lean = C.lean_for(*C.arm_shift(self.arms, self.table, self.h), self.mass * holding * .5)
        self.lean += float(np.clip(self.goal_lean - self.lean, -.15 * DT, .15 * DT)); self.bend += float(np.clip((.08 * np.clip((.55 - self.h) / .15, 0, 1) + .12 * np.clip((.66 - self.h) / .1, 0, 1)) * bow - self.bend, -.25 * DT, .25 * DT)); self.t += 1


class Task(C.Task):
    STILL, PILOT = True, None

    def __init__(self, z, meta, params, norm, scenes, hands, threads=1):
        keep = C.World, C.Operator; C.World = lambda a, b, c, d: World(a, b, c, d, hands); C.Operator = self.PILOT or Picker
        try: super().__init__(z, meta, params, norm, scenes, threads)
        finally: C.World, C.Operator = keep
        pol = self.pol; self.pol = lambda o: np.concatenate([pol(o[i:i + 1]) for i in range(len(o))])   # one by one: the rounding of a batched product depends on the batch, and a task must not depend on its neighbours


def scene(pick=.5, place=.5, kind='can', size=(.033, .033, .06), mass=.35, mu=.8, hand=0, start=(0., 0., 0.), xy=(1.6, 0.), yaw=0., goal_xy=(1.6, 2.2), goal_yaw=0.):
    """An upright thing 6 cm behind the front edge of a table, or on the floor when the height is 0."""
    t = []
    for (x, y), a, top in ((xy, yaw, pick), (goal_xy, goal_yaw, place)): k = .15 - size[0] - .03; t.append((x + k * math.cos(a), y + k * math.sin(a), .15, .25, top, a) if top > 0 else (60. + len(t), 0., .1, .1, .1, 0.))
    if place == 0:
        c, n = math.cos(goal_yaw), math.sin(goal_yaw); t.pop()
        for u, v, hx, hy in ((-.135, 0, .005, .17), (.135, 0, .005, .17), (0, -.165, .13, .005), (0, .165, .13, .005)): t.append((goal_xy[0] + c * u - n * v, goal_xy[1] + n * u + c * v, hx, hy, WALL, goal_yaw))
    while len(t) < 5: t.append((70. + len(t), 0., .1, .1, .1, 0.))   # all scenes need the same number of shapes: the engine lends them the same memory
    return dict(thing=(kind, size, mass, mu), hand=hand, tables=t, start=start, box_pose=(*xy, pick + size[2] + .001, yaw), goal=(*goal_xy, place + size[2], goal_yaw), basket=place == 0)


def scenes(n, seed=2026, floor=False):
    """Cans, bottles and small boxes of 0.1-0.8 kg on 0.4-0.65 m tables, left and right hand in turn.
    floor: of every four, one stands on the floor, one on a low shelf (0.15-0.4 m), one goes into a basket on the floor."""
    r = np.random.default_rng(seed); out = []
    for i in range(n):
        kind = ('can', 'bottle', 'box')[i % 3]; rad = r.uniform(.028, .036); size = (rad, rad, r.uniform(.055, .065)) if kind == 'can' else (rad, rad, r.uniform(.09, .11)) if kind == 'bottle' else (r.uniform(.025, .032), r.uniform(.025, .032), r.uniform(.06, .09))
        a = r.uniform(-.5, .5); d = r.uniform(1.3, 2.); ga = a + r.uniform(1.2, 2.4) * r.choice([-1, 1]); g = r.uniform(1.8, 2.6); p = np.array([d * math.cos(a), d * math.sin(a)]); q = p + g * np.array([math.cos(ga), math.sin(ga)]); top = [r.uniform(.4, .65), r.uniform(.4, .65)]
        if floor and i % 4: top = [(0., top[1]), (r.uniform(.15, .4), top[1]), (top[0], 0.)][i % 4 - 1]
        out.append(scene(*top, kind, size, float(r.uniform(.1, .8)), r.uniform(.6, 1.), i % 2, (0., 0., float(r.uniform(-.3, .3))), tuple(p), a + r.uniform(-.2, .2), tuple(q), ga + r.uniform(-.3, .3)))
    return out


STRESS = ('none', 'sense', 'mass', 'slippery', 'push', 'delay')


def stressed(S, kind, seed=5):
    """The same tasks with one assumption broken: position seen 1 cm wrong with 3 mm jitter, weight guessed 35% wrong, friction 0.35-0.5,
    a 0.5 m/s shove while carrying, or arm and finger targets arriving 40 ms late."""
    r = np.random.default_rng(seed); out = []
    for s in S:
        s = dict(s); a = r.uniform(-math.pi, math.pi)
        if kind == 'sense': s['sense'] = (.01 * math.cos(a), .01 * math.sin(a), r.uniform(-.005, .005), 0., .003)
        if kind == 'mass': s['mass_guess'] = r.choice([.65, 1.35])
        if kind == 'slippery': s['thing'] = (*s['thing'][:3], r.uniform(.35, .5))
        if kind == 'push': s['push'] = (.5 * math.cos(a), .5 * math.sin(a))
        if kind == 'delay': s['delay'] = 2
        out.append(s)
    return out


def evaluate(z, meta, params, norm, hands, threads, S, ticks=4500, watch=None):
    """Success = thing within 6 cm of its place and upright (or anywhere inside the basket), let go, robot stepped back and never fell."""
    T = Task(z, meta, params, norm, S, hands, threads); n = len(S); lifted = np.zeros(n, bool); z0 = np.array([s['box_pose'][2] for s in S])
    for t in range(ticks):
        T.step(); lifted |= np.array([o.phase in ('back', 'carry') and o.fell_out == 0 for o in T.op]) & (np.abs(T.W.box[:, 2] - z0) > .04)
        if watch: watch(t, T)
        for o in T.op:
            if o.t - o.t0 > 900 and o.phase != 'done': o.go('done')
        if all(o.phase == 'done' or d for o, d in zip(T.op, T.dead)): break
    G = np.array([s['goal'] for s in S]); b = T.W.box; e = np.linalg.norm(b[:, :2] - G[:, :2], axis=1); flat = 1 - 2 * (b[:, 4] ** 2 + b[:, 5] ** 2) > .95; bk = np.array([s['basket'] for s in S]); d = b[:, :2] - G[:, :2]; c, h = np.cos(G[:, 3]), np.sin(G[:, 3]); inside = (np.abs(c * d[:, 0] + h * d[:, 1]) < .13) & (np.abs(c * d[:, 1] - h * d[:, 0]) < .16) & (b[:, 2] < .13)
    ok = lifted & ~T.dead & np.where(bk, inside, (e < .06) & (np.abs(b[:, 2] - G[:, 2]) < .02) & flat) & np.array([o.phase == 'done' and 'leave' in o.log for o in T.op])
    return dict(episodes=n, success=int(ok.sum()), lifted=int(lifted.sum()), dropped=int(sum(o.losses > 0 for o in T.op)), falls=int(T.dead.sum()), place_error=round(float(np.median(e[ok & ~bk])), 3) if (ok & ~bk).any() else None,
                rows=[dict(kind=S[i]['thing'][0], mass=round(S[i]['thing'][2], 2), hand=SIDES[S[i]['hand']], pick=round(z0[i] - S[i]['thing'][1][2], 2), place=round(G[i, 2] - S[i]['thing'][1][2], 2), ok=bool(ok[i]), lifted=bool(lifted[i]), dropped=T.op[i].losses > 0, upright=bool(flat[i]), fell=bool(T.dead[i]), error=round(float(min(e[i], 9.99)), 3), tries=T.op[i].tries) for i in range(n)])


def walk(z, meta, params, norm, hands, threads, n=32, seconds=16):
    """The same walking, turning and squatting commands and shoves with rubber hands and with Dex3: does the extra weight at the wrists matter?"""
    out = {}
    for name in ('rubber', 'dex3'):
        r = np.random.default_rng(7); cmd = np.stack([r.uniform(-.3, .6, (n, 4)), r.uniform(-.25, .25, (n, 4)), r.uniform(-.6, .6, (n, 4))], 2); hs = r.uniform(.3, H.H0, (n, 4)) * (r.random((n, 4)) < .5); shove = r.uniform(-math.pi, math.pi, (n, 4))
        S = [scene(0., 0., xy=(50., 0.), goal_xy=(52., 0.)) if name == 'dex3' else C.scene(0., 0., box_xy=(50., 0.), goal_xy=(52., 0.)) for _ in range(n)]; T = Task(z, meta, params, norm, S, hands, threads) if name == 'dex3' else C.Task(z, meta, params, norm, S, threads); ev, eh = [], []
        for i, o in enumerate(T.op):
            def step(o=o, i=i):
                k = min(3, int(o.t * DT / (seconds / 4))); low = hs[i, k] > 0; g = hs[i, k] if low else H.H0; o.h += float(np.clip(g - o.h, -H.RATE * DT, H.RATE * DT)); o.v = np.zeros(3) if low or o.h < H.H0 - .02 else cmd[i, k]; o.w = 0.; o.t += 1; return o.arms.rest
            o.step = step
        for t in range(int(seconds / DT)):
            if t % 200 == 100:
                for i in range(n): a = shove[i, t // 200 % 4]; T.W.xv[i, :2] += .5 * np.array([math.cos(a), math.sin(a)])
            T.step(); u = ~T.dead; yaw = np.array([C.yaw_of(q[3:7]) for q in T.W.q]); v = np.stack([np.cos(yaw) * T.W.v[:, 0] + np.sin(yaw) * T.W.v[:, 1], -np.sin(yaw) * T.W.v[:, 0] + np.cos(yaw) * T.W.v[:, 1]], 1)
            if t % 200 > 60: vc = np.array([o.v for o in T.op]); ev.append(np.where(u[:, None], v - vc[:, :2], np.nan)); eh.append(np.where(u, T.W.q[:, 2] - [o.h for o in T.op], np.nan))
        E = np.stack(ev); E = np.stack([np.nanmean(E[k:k + 35], 0) for k in range(0, len(E) - 34, 35)]); out[name] = dict(falls=int(T.dead.sum()), of=n, speed_error=round(float(np.nanmean(np.linalg.norm(E, axis=2))), 3), height_error=round(float(np.nanmean(np.abs(np.stack(eh)))), 3))
    return out


def video(path, z, meta, params, norm, hands, threads, S, mjb=None, size=(960, 540), fast=False, ticks=3200):
    """Offscreen film of whole tasks (MUJOCO_GL=egl). mjb: compiled G1 whose meshes are drawn; its rubber hands are left out and the Dex3 meshes drawn in their place."""
    import mujoco as mj, subprocess
    Q, P = [[] for _ in S], [[] for _ in S]

    def watch(t, T):
        if t % 2 == 0:
            for i, o in enumerate(T.op): Q[i].append(np.concatenate([T.W.x[i], T.W.f[i]])); P[i].append(o.phase)
    r = evaluate(z, meta, params, norm, hands, threads, S, ticks, watch); w, h = size; gl = mj.GLContext(w, h); gl.make_current(); body = mj.MjModel.from_binary_path(mjb) if isinstance(mjb, str) else mjb; base = L.Walkers(z, meta, 1, 1).m
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '25', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    for i, s in enumerate(S):
        m = picture(base, s, hands, body); m.vis.global_.offwidth, m.vis.global_.offheight = w, h; m.vis.quality.offsamples, m.vis.quality.shadowsize = (0, 512) if fast else (4, 2048); m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .6; d = mj.MjData(m); ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100); mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx); iq = order(m, base, hands)
        scn = mj.MjvScene(m, 3000); scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = not fast; opt = mj.MjvOption(); opt.geomgroup[3] = 0; cam = mj.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 60, -14, 2.8; img = np.empty((h, w, 3), np.uint8); view = mj.MjrRect(0, 0, w, h); last = next((k for k, p in enumerate(P[i]) if p == 'done'), len(P[i])) + 25
        for x, p in list(zip(Q[i], P[i]))[:last]:
            d.qpos[iq] = x; mj.mj_kinematics(m, d); mj.mj_comPos(m, d); mj.mj_camlight(m, d); near = p in ('reach', 'close', 'lift', 'lower', 'open'); look = x[36:39] if near else np.array([*(.5 * (x[:2] + x[36:38]) if np.linalg.norm(x[:2] - x[36:38]) < 2 else x[:2]), .6])
            first = not cam.lookat.any(); cam.lookat[:] += (look - cam.lookat) * (1 if first else .06); cam.distance += ((1.15 if near else 2.8) - cam.distance) * .04; mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scn); mj.mjr_render(view, scn, ctx); mj.mjr_overlay(mj.mjtFont.mjFONT_BIG, mj.mjtGridPos.mjGRID_TOPLEFT, view, p, '', ctx)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, view, f"{s['thing'][0]} {s['thing'][2]:.2f} kg, {SIDES[s['hand']]} hand", '', ctx); mj.mjr_readPixels(img, None, view, ctx); ff.stdin.write(img[::-1].tobytes())
        ctx.free()
    ff.stdin.close(); ff.wait(); gl.free(); return r


def order(m, base, hands):
    out = []
    for k in [base.joint(i).name for i in range(base.njnt)] + ['box'] + hands['joints']: j = m.joint(k).id; a = m.jnt_qposadr[j]; out += list(range(a, a + (7 if m.jnt_type[j] == 0 else 1)))
    return np.array(out)


def picture(base, scene, hands, body=None):
    """Model for drawing only: contact shapes hidden where there are meshes to show."""
    import mujoco as mj
    kind, size, mass, mu = scene['thing']

    def edit(s, B, pair, world, names):
        b = s.worldbody.add_body(); b.name = 'box'; b.explicitinertial = True; b.mass = mass; b.inertia = [1e-3] * 3; q = b.add_joint(); q.name = 'box'; q.type = mj.mjtJoint.mjJNT_FREE; g = b.add_geom(); g.type = mj.mjtGeom.mjGEOM_BOX if kind == 'box' else mj.mjtGeom.mjGEOM_CYLINDER; g.size = size if kind == 'box' else [size[0], size[2], 0]; g.rgba = [.85, .3, .2, 1]; g.contype = g.conaffinity = 0; world = []
        add_hands(s, B, lambda *a, **k: None, [], names, hands, show=True); by = {x.name: x for x in B}
        for side in SIDES:
            for r in hands['info'][side]: by.setdefault(r['name'], s.find_body(r['name']) if hasattr(s, 'find_body') else s.body(r['name']))

        def draw(b, v, f, name, rgba, pos=(0, 0, 0), qu=(1, 0, 0, 0)):
            a = s.add_mesh(); a.name = name; a.uservert = np.asarray(v, float).ravel(); a.userface = np.asarray(f, int).ravel(); g = b.add_geom(); g.type = mj.mjtGeom.mjGEOM_MESH; g.meshname = name; g.pos, g.quat = pos, qu; g.rgba = rgba; g.contype = g.conaffinity = 0; g.group = 2; g.mass = 0.
        if body is not None:
            for x in B[1:]:
                for g in x.geoms: g.group = 3
        for k, (v, f) in hands['mesh'].items(): draw(by[k], v, f, 'dex_' + k, [.22, .22, .24, 1])
        if body is not None:
            for i in range(body.ngeom):
                k = body.geom_dataid[i]
                if body.geom_type[i] == mj.mjtGeom.mjGEOM_MESH and body.geom_group[i] != 3 and k >= 0 and 'rubber_hand' not in body.mesh(k).name:
                    a, n, c, e = body.mesh_vertadr[k], body.mesh_vertnum[k], body.mesh_faceadr[k], body.mesh_facenum[k]; draw(by[body.body(body.geom_bodyid[i]).name], body.mesh_vert[a:a + n], body.mesh_face[c:c + e], f'g{i}', body.geom_rgba[i] if body.geom_matid[i] < 0 else body.mat_rgba[body.geom_matid[i]], body.geom_pos[i], body.geom_quat[i])
    return C.rebuild(base, None, scene['tables'], edit)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('eval', 'walk')); p.add_argument('--data', required=True); p.add_argument('--policy', required=True); p.add_argument('--hands', required=True); p.add_argument('--episodes', type=int, default=48); p.add_argument('--seed', type=int, default=2026); p.add_argument('--floor', action='store_true', help='also from the floor, from low shelves and into a basket'); p.add_argument('--stress', default='none', help='comma list of ' + ', '.join(STRESS) + ', or all'); p.add_argument('--threads', type=int, default=8); p.add_argument('--video'); p.add_argument('--bundle', help='recovery_viewer_data.npz with the robot meshes; searched for when not given'); a = p.parse_args()
    z, meta = L.load_data(a.data); params, norm = L.load_policy(a.policy); hands = load_hands(a.hands)
    if a.command == 'walk': print('DEX_WALK', json.dumps(walk(z, meta, params, norm, hands, a.threads))); return
    S = scenes(a.episodes, a.seed, a.floor)
    for k in STRESS if a.stress == 'all' else a.stress.split(','): print('DEX_EVAL' + ('_FLOOR' if a.floor else '') + ('' if k == 'none' else '_' + k.upper()), json.dumps(evaluate(z, meta, params, norm, hands, a.threads, stressed(S, k)), default=float), flush=True)
    if a.video:
        try:
            import carry_viewer; video(a.video, z, meta, params, norm, hands, a.threads, S[:3], carry_viewer.mesh_model(a.bundle, None))
            print('DEX_VIDEO', a.video, flush=True)
        except Exception as e: print('DEX_VIDEO_FAILED', repr(e), flush=True)   # no graphics here; the numbers above stand


if __name__ == '__main__': main()
